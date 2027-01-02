#import <AVFoundation/AVFoundation.h>
#import <AudioToolbox/AudioToolbox.h>
#import <CoreMedia/CoreMedia.h>
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>
#import <dispatch/dispatch.h>

#include "quench.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <unistd.h>

namespace {

static constexpr int32_t kVideoTimescale = 90000;
static constexpr uint32_t kAudioChunkFrames = 4096;
static constexpr int64_t kMuxStallTimeoutSec = 60;
static constexpr int64_t kMuxPollIntervalSec = 1;
static constexpr int64_t kCancelDrainTimeoutSec = 5;

static std::atomic<uint64_t> g_tmp_counter{0};

struct CfReleaseGuard {
    CFTypeRef ref = nullptr;
    explicit CfReleaseGuard(CFTypeRef r = nullptr) : ref(r) {}
    ~CfReleaseGuard() {
        if (ref != nullptr) {
            CFRelease(ref);
        }
    }
    CfReleaseGuard(const CfReleaseGuard&) = delete;
    CfReleaseGuard& operator=(const CfReleaseGuard&) = delete;
};

static void write_err(char* buf, size_t cap, const std::string& msg) {
    if (buf == nullptr || cap == 0) {
        return;
    }
    const size_t n = std::min(msg.size(), cap - 1);
    if (n > 0) {
        std::memcpy(buf, msg.data(), n);
    }
    buf[n] = '\0';
}

static std::string format_ns_error(const char* op, NSError* err) {
    std::ostringstream oss;
    oss << op;
    if (err != nil) {
        const char* domain = err.domain ? err.domain.UTF8String : "unknown";
        const char* desc = err.localizedDescription ? err.localizedDescription.UTF8String : "unknown";
        oss << ": [" << domain << ":" << static_cast<long>(err.code) << "] " << desc;
        if (err.localizedFailureReason != nil && err.localizedFailureReason.UTF8String != nullptr) {
            oss << " (" << err.localizedFailureReason.UTF8String << ")";
        }
    } else {
        oss << ": unknown AVFoundation error";
    }
    return oss.str();
}

static void convert_rgb8_to_bgra32(
    const uint8_t* src_rgb,
    uint8_t* dst_bgra,
    uint32_t width,
    uint32_t height,
    size_t dst_bytes_per_row) {
    const size_t src_row_bytes = static_cast<size_t>(width) * 3;
    for (uint32_t y = 0; y < height; ++y) {
        const uint8_t* s = src_rgb + static_cast<size_t>(y) * src_row_bytes;
        uint8_t* d = dst_bgra + static_cast<size_t>(y) * dst_bytes_per_row;
        for (uint32_t x = 0; x < width; ++x) {
            const size_t si = static_cast<size_t>(x) * 3;
            const size_t di = static_cast<size_t>(x) * 4;
            d[di + 0] = s[si + 2]; // B
            d[di + 1] = s[si + 1]; // G
            d[di + 2] = s[si + 0]; // R
            d[di + 3] = 255;       // A
        }
    }
}

struct MuxState {
    std::atomic<uint32_t> video_cursor{0};
    std::atomic<uint32_t> audio_cursor{0};
    std::atomic<bool> cancelled{false};
    bool video_done = false;
    bool audio_done = false;
    bool failed = false;
    QuenchStatus fail_status = QUENCH_OK;
    std::string fail_msg;

    void record_failure(QuenchStatus st, std::string msg) {
        if (!failed) {
            failed = true;
            fail_status = st;
            fail_msg = std::move(msg);
        }
    }
};

} // namespace

extern "C" QuenchStatus quench_mux_mp4_h264_aac(
    const char* out_path,
    const uint8_t* rgb_frames,
    uint32_t num_frames,
    uint32_t width,
    uint32_t height,
    double fps,
    uint32_t video_bitrate,
    const float* audio_pcm,
    uint32_t audio_num_frames,
    uint32_t audio_sample_rate,
    uint32_t audio_bitrate,
    char* err_buf,
    size_t err_buf_cap) {
    if (err_buf != nullptr && err_buf_cap > 0) {
        err_buf[0] = '\0';
    }

    if (out_path == nullptr || out_path[0] == '\0') {
        write_err(err_buf, err_buf_cap, "out_path must be a non-empty path");
        return QUENCH_ERR_INVALID_ARG;
    }
    if (rgb_frames == nullptr || num_frames == 0) {
        write_err(err_buf, err_buf_cap, "rgb_frames must be non-null with num_frames >= 1");
        return QUENCH_ERR_INVALID_ARG;
    }
    if (width < 16 || (width % 2) != 0 || height < 16 || (height % 2) != 0) {
        write_err(err_buf, err_buf_cap, "width and height must be even and >= 16");
        return QUENCH_ERR_INVALID_ARG;
    }
    if (!std::isfinite(fps) || fps <= 0.0) {
        write_err(err_buf, err_buf_cap, "fps must be finite and > 0");
        return QUENCH_ERR_INVALID_ARG;
    }
    if (video_bitrate == 0) {
        write_err(err_buf, err_buf_cap, "video_bitrate must be > 0");
        return QUENCH_ERR_INVALID_ARG;
    }

    const bool has_audio = (audio_pcm != nullptr && audio_num_frames > 0);
    if (audio_pcm != nullptr && audio_num_frames == 0) {
        write_err(err_buf, err_buf_cap, "audio_num_frames must be > 0 when audio_pcm is non-null");
        return QUENCH_ERR_INVALID_ARG;
    }
    if (audio_pcm == nullptr && audio_num_frames > 0) {
        write_err(err_buf, err_buf_cap, "audio_pcm is null while audio_num_frames > 0");
        return QUENCH_ERR_INVALID_ARG;
    }
    if (has_audio) {
        if (audio_sample_rate == 0) {
            write_err(err_buf, err_buf_cap, "audio_sample_rate must be > 0 when audio is present");
            return QUENCH_ERR_INVALID_ARG;
        }
        if (audio_bitrate == 0) {
            write_err(err_buf, err_buf_cap, "audio_bitrate must be > 0 when audio is present");
            return QUENCH_ERR_INVALID_ARG;
        }
    }

    const size_t frame_rgb_bytes =
        static_cast<size_t>(width) * static_cast<size_t>(height) * 3;
    std::filesystem::path target_fs(out_path);
    std::filesystem::path parent_fs =
        target_fs.has_parent_path() ? target_fs.parent_path() : std::filesystem::path(".");
    std::error_code fs_ec;
    if (!std::filesystem::exists(parent_fs, fs_ec) ||
        !std::filesystem::is_directory(parent_fs, fs_ec)) {
        write_err(
            err_buf,
            err_buf_cap,
            "output parent directory does not exist: " + parent_fs.string());
        return QUENCH_ERR_INVALID_ARG;
    }

    const uint64_t seq = g_tmp_counter.fetch_add(1, std::memory_order_relaxed);
    std::string tmp_filename = "." + target_fs.filename().string() + ".superalloy_tmp_" +
                               std::to_string(static_cast<long>(getpid())) + "_" +
                               std::to_string(seq) + ".mp4";
    std::filesystem::path tmp_fs = parent_fs / tmp_filename;
    std::filesystem::remove(tmp_fs, fs_ec);

    auto cleanup_tmp = [&tmp_fs]() {
        std::error_code ec;
        std::filesystem::remove(tmp_fs, ec);
    };

    QuenchStatus final_status = QUENCH_OK;
    std::string final_err;

    @autoreleasepool {
        NSString* tmpPathStr = [NSString stringWithUTF8String:tmp_fs.c_str()];
        if (tmpPathStr == nil) {
            cleanup_tmp();
            write_err(err_buf, err_buf_cap, "failed to construct UTF-8 output path");
            return QUENCH_ERR_INVALID_ARG;
        }
        NSURL* tmpUrl = [NSURL fileURLWithPath:tmpPathStr];

        NSError* writerErr = nil;
        AVAssetWriter* writer = [AVAssetWriter assetWriterWithURL:tmpUrl
                                                         fileType:AVFileTypeMPEG4
                                                            error:&writerErr];
        if (writer == nil) {
            cleanup_tmp();
            write_err(err_buf, err_buf_cap, format_ns_error("AVAssetWriter init failed", writerErr));
            return QUENCH_ERR_INTERNAL;
        }
        writer.shouldOptimizeForNetworkUse = YES;

        // 1. Configure H.264 video track with explicit BT.709 color tags.
        NSDictionary<NSString*, id>* videoSettings = @{
            AVVideoCodecKey : AVVideoCodecTypeH264,
            AVVideoWidthKey : @(width),
            AVVideoHeightKey : @(height),
            AVVideoColorPropertiesKey : @{
                AVVideoColorPrimariesKey : AVVideoColorPrimaries_ITU_R_709_2,
                AVVideoTransferFunctionKey : AVVideoTransferFunction_ITU_R_709_2,
                AVVideoYCbCrMatrixKey : AVVideoYCbCrMatrix_ITU_R_709_2,
            },
            AVVideoCompressionPropertiesKey : @{
                AVVideoAverageBitRateKey : @(video_bitrate),
                AVVideoProfileLevelKey : AVVideoProfileLevelH264HighAutoLevel,
                AVVideoExpectedSourceFrameRateKey : @(fps),
            },
        };

        if (![writer canApplyOutputSettings:videoSettings forMediaType:AVMediaTypeVideo]) {
            cleanup_tmp();
            write_err(
                err_buf,
                err_buf_cap,
                "AVAssetWriter rejected H.264 video output settings");
            return QUENCH_ERR_INVALID_ARG;
        }

        AVAssetWriterInput* videoInput =
            [AVAssetWriterInput assetWriterInputWithMediaType:AVMediaTypeVideo
                                               outputSettings:videoSettings];
        videoInput.expectsMediaDataInRealTime = NO;
        if (![writer canAddInput:videoInput]) {
            cleanup_tmp();
            write_err(err_buf, err_buf_cap, "AVAssetWriter cannot add H.264 video input");
            return QUENCH_ERR_INTERNAL;
        }
        [writer addInput:videoInput];

        NSDictionary<NSString*, id>* pixelBufAttrs = @{
            (id)kCVPixelBufferPixelFormatTypeKey : @(kCVPixelFormatType_32BGRA),
            (id)kCVPixelBufferWidthKey : @(width),
            (id)kCVPixelBufferHeightKey : @(height),
            (id)kCVPixelBufferIOSurfacePropertiesKey : @{},
        };
        AVAssetWriterInputPixelBufferAdaptor* adaptor =
            [AVAssetWriterInputPixelBufferAdaptor
                assetWriterInputPixelBufferAdaptorWithAssetWriterInput:videoInput
                                           sourcePixelBufferAttributes:pixelBufAttrs];

        // 2. Configure optional AAC stereo audio track (float32 linear PCM source -> AAC).
        // Hold CMAudioFormatDescriptionRef in a shared_ptr with CFRelease deleter so its
        // lifetime matches any escaping GCD audio readiness block.
        AVAssetWriterInput* audioInput = nil;
        std::shared_ptr<const void> audioFmtOwner;
        if (has_audio) {
            AudioChannelLayout acl = {};
            acl.mChannelLayoutTag = kAudioChannelLayoutTag_Stereo;
            NSData* aclData = [NSData dataWithBytes:&acl length:sizeof(acl)];

            AudioStreamBasicDescription srcAsbd = {};
            srcAsbd.mSampleRate = static_cast<Float64>(audio_sample_rate);
            srcAsbd.mFormatID = kAudioFormatLinearPCM;
            srcAsbd.mFormatFlags = kAudioFormatFlagIsFloat | kAudioFormatFlagIsPacked;
            srcAsbd.mBytesPerPacket = 2 * sizeof(float);
            srcAsbd.mFramesPerPacket = 1;
            srcAsbd.mBytesPerFrame = 2 * sizeof(float);
            srcAsbd.mChannelsPerFrame = 2;
            srcAsbd.mBitsPerChannel = 32;

            CMAudioFormatDescriptionRef rawFmtDesc = nullptr;
            OSStatus fmtStatus = CMAudioFormatDescriptionCreate(
                kCFAllocatorDefault,
                &srcAsbd,
                sizeof(acl),
                &acl,
                0,
                nullptr,
                nullptr,
                &rawFmtDesc);
            if (fmtStatus != noErr || rawFmtDesc == nullptr) {
                cleanup_tmp();
                write_err(
                    err_buf,
                    err_buf_cap,
                    "CMAudioFormatDescriptionCreate failed with OSStatus " +
                        std::to_string(static_cast<long>(fmtStatus)));
                return QUENCH_ERR_INTERNAL;
            }
            audioFmtOwner = std::shared_ptr<const void>(rawFmtDesc, [](const void* p) {
                if (p != nullptr) {
                    CFRelease(static_cast<CFTypeRef>(p));
                }
            });

            NSDictionary<NSString*, id>* audioSettings = @{
                AVFormatIDKey : @(kAudioFormatMPEG4AAC),
                AVSampleRateKey : @(audio_sample_rate),
                AVNumberOfChannelsKey : @(2),
                AVChannelLayoutKey : aclData,
                AVEncoderBitRateKey : @(audio_bitrate),
            };
            if (![writer canApplyOutputSettings:audioSettings forMediaType:AVMediaTypeAudio]) {
                cleanup_tmp();
                write_err(
                    err_buf,
                    err_buf_cap,
                    "AVAssetWriter rejected AAC audio output settings (check sample_rate/bitrate)");
                return QUENCH_ERR_INVALID_ARG;
            }

            audioInput = [AVAssetWriterInput
                assetWriterInputWithMediaType:AVMediaTypeAudio
                               outputSettings:audioSettings
                             sourceFormatHint:static_cast<CMAudioFormatDescriptionRef>(
                                                  audioFmtOwner.get())];
            audioInput.expectsMediaDataInRealTime = NO;
            if (![writer canAddInput:audioInput]) {
                cleanup_tmp();
                write_err(err_buf, err_buf_cap, "AVAssetWriter cannot add AAC audio input");
                return QUENCH_ERR_INTERNAL;
            }
            [writer addInput:audioInput];
        }

        // 3. Start writing session at t = 0.
        if (![writer startWriting]) {
            cleanup_tmp();
            write_err(
                err_buf,
                err_buf_cap,
                format_ns_error("AVAssetWriter startWriting failed", writer.error));
            return QUENCH_ERR_INTERNAL;
        }
        [writer startSessionAtSourceTime:kCMTimeZero];

        // 4. Interleaved pull-driven encoding on a dedicated serial GCD queue.
        // Heap-allocate MuxState via shared_ptr so GCD callbacks never touch a freed stack
        // frame even if AVFoundation invokes a trailing callback after markAsFinished.
        dispatch_queue_t mediaQueue =
            dispatch_queue_create("com.superalloy.quench.media_mux", DISPATCH_QUEUE_SERIAL);
        dispatch_group_t group = dispatch_group_create();
        auto state = std::make_shared<MuxState>();

        // Runs strictly on serial `mediaQueue`: aborts both tracks symmetrically and cancels
        // `writer` so `dispatch_group_wait` can never deadlock if one track fails while the
        // other track is waiting on readiness callbacks.
        void (^abortAll)(QuenchStatus, std::string) = ^(QuenchStatus st, std::string msg) {
            state->record_failure(st, std::move(msg));
            if (!state->video_done) {
                state->video_done = true;
                if (writer.status == AVAssetWriterStatusWriting) {
                    [videoInput markAsFinished];
                }
                dispatch_group_leave(group);
            }
            if (has_audio && !state->audio_done) {
                state->audio_done = true;
                if (writer.status == AVAssetWriterStatusWriting) {
                    [audioInput markAsFinished];
                }
                dispatch_group_leave(group);
            }
            if (writer.status == AVAssetWriterStatusWriting) {
                [writer cancelWriting];
            }
        };

        dispatch_group_enter(group);
        if (has_audio) {
            dispatch_group_enter(group);
        }

        [videoInput requestMediaDataWhenReadyOnQueue:mediaQueue
                                          usingBlock:^{
            if (state->video_done || state->cancelled.load(std::memory_order_acquire)) {
                return;
            }
            while (videoInput.readyForMoreMediaData) {
                if (state->cancelled.load(std::memory_order_acquire)) {
                    abortAll(QUENCH_ERR_INTERNAL, "AVAssetWriter mux cancelled");
                    return;
                }
                if (state->failed || writer.status != AVAssetWriterStatusWriting) {
                    if (writer.status == AVAssetWriterStatusFailed) {
                        abortAll(
                            QUENCH_ERR_INTERNAL,
                            format_ns_error("AVAssetWriter video write failed", writer.error));
                    } else {
                        abortAll(
                            QUENCH_ERR_INTERNAL,
                            "AVAssetWriter stopped writing during video encode");
                    }
                    return;
                }
                const uint32_t vcur = state->video_cursor.load(std::memory_order_relaxed);
                if (vcur >= num_frames) {
                    state->video_done = true;
                    [videoInput markAsFinished];
                    dispatch_group_leave(group);
                    return;
                }

                CVPixelBufferRef pxBuf = nullptr;
                CVReturn cvRet = kCVReturnError;
                CVPixelBufferPoolRef pool = adaptor.pixelBufferPool;
                if (pool != nullptr) {
                    cvRet = CVPixelBufferPoolCreatePixelBuffer(
                        kCFAllocatorDefault, pool, &pxBuf);
                } else {
                    cvRet = CVPixelBufferCreate(
                        kCFAllocatorDefault,
                        width,
                        height,
                        kCVPixelFormatType_32BGRA,
                        (__bridge CFDictionaryRef)pixelBufAttrs,
                        &pxBuf);
                }
                if (cvRet != kCVReturnSuccess || pxBuf == nullptr) {
                    abortAll(
                        QUENCH_ERR_INTERNAL,
                        "CVPixelBuffer allocation failed (CVReturn=" +
                            std::to_string(static_cast<long>(cvRet)) + ")");
                    return;
                }
                CfReleaseGuard pxGuard(pxBuf);

                CVReturn lockRet = CVPixelBufferLockBaseAddress(pxBuf, 0);
                if (lockRet != kCVReturnSuccess) {
                    abortAll(
                        QUENCH_ERR_INTERNAL,
                        "CVPixelBufferLockBaseAddress failed (CVReturn=" +
                            std::to_string(static_cast<long>(lockRet)) + ")");
                    return;
                }

                if (state->cancelled.load(std::memory_order_acquire)) {
                    CVPixelBufferUnlockBaseAddress(pxBuf, 0);
                    abortAll(QUENCH_ERR_INTERNAL, "AVAssetWriter mux cancelled");
                    return;
                }
                const uint8_t* srcRgb =
                    rgb_frames + static_cast<size_t>(vcur) * frame_rgb_bytes;
                uint8_t* dstBgra = static_cast<uint8_t*>(CVPixelBufferGetBaseAddress(pxBuf));
                const size_t bytesPerRow = CVPixelBufferGetBytesPerRow(pxBuf);
                convert_rgb8_to_bgra32(srcRgb, dstBgra, width, height, bytesPerRow);
                CVPixelBufferUnlockBaseAddress(pxBuf, 0);

                const int64_t ptsVal = static_cast<int64_t>(std::llround(
                    static_cast<double>(vcur) *
                    static_cast<double>(kVideoTimescale) / fps));
                const CMTime pts = CMTimeMake(ptsVal, kVideoTimescale);

                if (![adaptor appendPixelBuffer:pxBuf withPresentationTime:pts]) {
                    abortAll(
                        QUENCH_ERR_INTERNAL,
                        format_ns_error("appendPixelBuffer failed", writer.error));
                    return;
                }
                state->video_cursor.store(vcur + 1, std::memory_order_relaxed);
            }
        }];

        if (has_audio) {
            [audioInput requestMediaDataWhenReadyOnQueue:mediaQueue
                                              usingBlock:^{
                if (state->audio_done || state->cancelled.load(std::memory_order_acquire)) {
                    return;
                }
                while (audioInput.readyForMoreMediaData) {
                    if (state->cancelled.load(std::memory_order_acquire)) {
                        abortAll(QUENCH_ERR_INTERNAL, "AVAssetWriter mux cancelled");
                        return;
                    }
                    if (state->failed || writer.status != AVAssetWriterStatusWriting) {
                        if (writer.status == AVAssetWriterStatusFailed) {
                            abortAll(
                                QUENCH_ERR_INTERNAL,
                                format_ns_error("AVAssetWriter audio write failed", writer.error));
                        } else {
                            abortAll(
                                QUENCH_ERR_INTERNAL,
                                "AVAssetWriter stopped writing during audio encode");
                        }
                        return;
                    }
                    const uint32_t acur = state->audio_cursor.load(std::memory_order_relaxed);
                    if (acur >= audio_num_frames) {
                        state->audio_done = true;
                        [audioInput markAsFinished];
                        dispatch_group_leave(group);
                        return;
                    }

                    const uint32_t remaining = audio_num_frames - acur;
                    const uint32_t chunkFrames = std::min(remaining, kAudioChunkFrames);
                    const size_t chunkBytes =
                        static_cast<size_t>(chunkFrames) * 2 * sizeof(float);
                    const float* srcPcm =
                        audio_pcm + static_cast<size_t>(acur) * 2;

                    CMBlockBufferRef blockBuf = nullptr;
                    OSStatus bbSt = CMBlockBufferCreateWithMemoryBlock(
                        kCFAllocatorDefault,
                        nullptr,
                        chunkBytes,
                        kCFAllocatorDefault,
                        nullptr,
                        0,
                        chunkBytes,
                        0,
                        &blockBuf);
                    if (bbSt != noErr || blockBuf == nullptr) {
                        abortAll(
                            QUENCH_ERR_INTERNAL,
                            "CMBlockBufferCreateWithMemoryBlock failed (OSStatus=" +
                                std::to_string(static_cast<long>(bbSt)) + ")");
                        return;
                    }
                    CfReleaseGuard bbGuard(blockBuf);

                    if (state->cancelled.load(std::memory_order_acquire)) {
                        abortAll(QUENCH_ERR_INTERNAL, "AVAssetWriter mux cancelled");
                        return;
                    }
                    OSStatus copySt =
                        CMBlockBufferReplaceDataBytes(srcPcm, blockBuf, 0, chunkBytes);
                    if (copySt != noErr) {
                        abortAll(
                            QUENCH_ERR_INTERNAL,
                            "CMBlockBufferReplaceDataBytes failed (OSStatus=" +
                                std::to_string(static_cast<long>(copySt)) + ")");
                        return;
                    }

                    const CMTime pts = CMTimeMake(
                        static_cast<int64_t>(acur),
                        static_cast<int32_t>(audio_sample_rate));

                    CMSampleBufferRef sampleBuf = nullptr;
                    OSStatus sbSt = CMAudioSampleBufferCreateReadyWithPacketDescriptions(
                        kCFAllocatorDefault,
                        blockBuf,
                        static_cast<CMAudioFormatDescriptionRef>(audioFmtOwner.get()),
                        static_cast<CMItemCount>(chunkFrames),
                        pts,
                        nullptr,
                        &sampleBuf);
                    if (sbSt != noErr || sampleBuf == nullptr) {
                        abortAll(
                            QUENCH_ERR_INTERNAL,
                            "CMAudioSampleBufferCreateReadyWithPacketDescriptions failed (OSStatus=" +
                                std::to_string(static_cast<long>(sbSt)) + ")");
                        return;
                    }
                    CfReleaseGuard sbGuard(sampleBuf);

                    if (![audioInput appendSampleBuffer:sampleBuf]) {
                        abortAll(
                            QUENCH_ERR_INTERNAL,
                            format_ns_error("appendSampleBuffer (audio) failed", writer.error));
                        return;
                    }
                    state->audio_cursor.store(acur + chunkFrames, std::memory_order_relaxed);
                }
            }];
        }

        // Progress-based stall timeout: long actively encoding clips keep running as long as
        // video_cursor or audio_cursor advances; only kMuxStallTimeoutSec of zero progress aborts.
        bool mux_stalled = false;
        uint32_t last_video_cur = 0;
        uint32_t last_audio_cur = 0;
        int64_t stalled_secs = 0;
        while (true) {
            const long poll = dispatch_group_wait(
                group,
                dispatch_time(DISPATCH_TIME_NOW, kMuxPollIntervalSec * NSEC_PER_SEC));
            if (poll == 0) {
                break;
            }
            const uint32_t cur_v = state->video_cursor.load(std::memory_order_relaxed);
            const uint32_t cur_a = state->audio_cursor.load(std::memory_order_relaxed);
            if (cur_v != last_video_cur || cur_a != last_audio_cur) {
                last_video_cur = cur_v;
                last_audio_cur = cur_a;
                stalled_secs = 0;
            } else {
                stalled_secs += kMuxPollIntervalSec;
                if (stalled_secs >= kMuxStallTimeoutSec) {
                    mux_stalled = true;
                    break;
                }
            }
        }

        if (mux_stalled) {
            // Signal atomic cancel so any queued/trailing readiness block exits immediately,
            // and bound cleanup drain with dispatch_block_wait instead of unbounded dispatch_sync.
            state->cancelled.store(true, std::memory_order_release);
            dispatch_block_t cancelBlock = dispatch_block_create(
                DISPATCH_BLOCK_INHERIT_QOS_CLASS,
                ^{
                    if (writer.status == AVAssetWriterStatusFailed) {
                        abortAll(
                            QUENCH_ERR_INTERNAL,
                            format_ns_error(
                                "AVAssetWriter stalled after async failure", writer.error));
                    } else {
                        abortAll(
                            QUENCH_ERR_INTERNAL,
                            "AVAssetWriter mux stalled for 60s with no frame/audio progress");
                    }
                });
            dispatch_async(mediaQueue, cancelBlock);
            const long drainWait = dispatch_block_wait(
                cancelBlock,
                dispatch_time(DISPATCH_TIME_NOW, kCancelDrainTimeoutSec * NSEC_PER_SEC));
            if (drainWait != 0) {
                // mediaQueue itself is hung inside AVFoundation: cancel writer directly and
                // avoid reading non-atomic MuxState fields to stay data-race-free.
                [writer cancelWriting];
                final_status = QUENCH_ERR_INTERNAL;
                final_err = "AVAssetWriter mux stalled for 60s with no frame/audio progress";
            } else {
                final_status = state->failed ? state->fail_status : QUENCH_ERR_INTERNAL;
                final_err = state->failed
                    ? std::move(state->fail_msg)
                    : std::string("AVAssetWriter mux stalled for 60s with no frame/audio progress");
            }
        } else if (state->failed) {
            if (writer.status == AVAssetWriterStatusWriting) {
                [writer cancelWriting];
            }
            final_status = state->fail_status;
            final_err = std::move(state->fail_msg);
        } else {
            const int64_t videoEndVal = static_cast<int64_t>(std::llround(
                static_cast<double>(num_frames) * static_cast<double>(kVideoTimescale) / fps));
            CMTime endTime = CMTimeMake(videoEndVal, kVideoTimescale);
            if (has_audio) {
                CMTime audioEnd = CMTimeMake(
                    static_cast<int64_t>(audio_num_frames),
                    static_cast<int32_t>(audio_sample_rate));
                if (CMTimeCompare(audioEnd, endTime) > 0) {
                    endTime = audioEnd;
                }
            }
            [writer endSessionAtSourceTime:endTime];

            dispatch_semaphore_t doneSem = dispatch_semaphore_create(0);
            [writer finishWritingWithCompletionHandler:^{
                dispatch_semaphore_signal(doneSem);
            }];
            // Scale finalize deadline proportionally with clip frame count (minimum 60s).
            const int64_t finishTimeoutSec =
                kMuxStallTimeoutSec + static_cast<int64_t>(num_frames / 30);
            const long finishWait = dispatch_semaphore_wait(
                doneSem,
                dispatch_time(DISPATCH_TIME_NOW, finishTimeoutSec * NSEC_PER_SEC));

            if (finishWait != 0) {
                if (writer.status == AVAssetWriterStatusWriting) {
                    [writer cancelWriting];
                }
                final_status = QUENCH_ERR_INTERNAL;
                final_err = "AVAssetWriter finishWriting timed out after " +
                    std::to_string(finishTimeoutSec) + "s";
            } else if (writer.status != AVAssetWriterStatusCompleted) {
                final_status = QUENCH_ERR_INTERNAL;
                final_err = format_ns_error("AVAssetWriter finishWriting failed", writer.error);
            }
        }
    }

    if (final_status != QUENCH_OK) {
        cleanup_tmp();
        write_err(err_buf, err_buf_cap, final_err);
        return final_status;
    }

    // 5. Atomically rename completed temp MP4 into target path.
    std::error_code rename_ec;
    std::filesystem::rename(tmp_fs, target_fs, rename_ec);
    if (rename_ec) {
        cleanup_tmp();
        write_err(
            err_buf,
            err_buf_cap,
            "failed to rename muxed MP4 into `" + target_fs.string() +
                "`: " + rename_ec.message());
        return QUENCH_ERR_INTERNAL;
    }

    return QUENCH_OK;
}
