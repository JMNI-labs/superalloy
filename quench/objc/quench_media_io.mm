#import <AVFoundation/AVFoundation.h>
#import <AudioToolbox/AudioToolbox.h>
#import <CoreGraphics/CoreGraphics.h>
#import <CoreMedia/CoreMedia.h>
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>
#import <dispatch/dispatch.h>

#include "quench.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <sstream>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

static std::atomic<uint64_t> g_media_io_tmp_counter{0};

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

struct CvPixelBufferUnlockGuard {
    CVPixelBufferRef buf = nullptr;
    CVPixelBufferLockFlags flags = 0;
    CvPixelBufferUnlockGuard(CVPixelBufferRef b, CVPixelBufferLockFlags f)
        : buf(b), flags(f) {}
    ~CvPixelBufferUnlockGuard() {
        if (buf != nullptr) {
            CVPixelBufferUnlockBaseAddress(buf, flags);
        }
    }
    CvPixelBufferUnlockGuard(const CvPixelBufferUnlockGuard&) = delete;
    CvPixelBufferUnlockGuard& operator=(const CvPixelBufferUnlockGuard&) = delete;
};

struct AvAssetReaderCancelGuard {
    AVAssetReader* __strong reader = nil;
    bool active = true;
    explicit AvAssetReaderCancelGuard(AVAssetReader* r) : reader(r) {}
    void disarm() { active = false; }
    ~AvAssetReaderCancelGuard() {
        if (active && reader != nil && reader.status == AVAssetReaderStatusReading) {
            [reader cancelReading];
        }
    }
    AvAssetReaderCancelGuard(const AvAssetReaderCancelGuard&) = delete;
    AvAssetReaderCancelGuard& operator=(const AvAssetReaderCancelGuard&) = delete;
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
        oss << ": unknown Apple media framework error";
    }
    return oss.str();
}

static bool checked_mul_size(size_t a, size_t b, size_t* out) {
    if (a != 0 && b > std::numeric_limits<size_t>::max() / a) {
        return false;
    }
    *out = a * b;
    return true;
}

static bool checked_add_size(size_t a, size_t b, size_t* out) {
    if (b > std::numeric_limits<size_t>::max() - a) {
        return false;
    }
    *out = a + b;
    return true;
}

static std::string lowercase_ascii(std::string s) {
    for (char& ch : s) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    return s;
}

static void convert_bgra32_to_rgb8(
    const uint8_t* src_bgra,
    size_t src_bytes_per_row,
    uint8_t* dst_rgb,
    uint32_t width,
    uint32_t height) {
    const size_t dst_row_bytes = static_cast<size_t>(width) * 3;
    for (uint32_t y = 0; y < height; ++y) {
        const uint8_t* s = src_bgra + static_cast<size_t>(y) * src_bytes_per_row;
        uint8_t* d = dst_rgb + static_cast<size_t>(y) * dst_row_bytes;
        for (uint32_t x = 0; x < width; ++x) {
            const size_t si = static_cast<size_t>(x) * 4;
            const size_t di = static_cast<size_t>(x) * 3;
            d[di + 0] = s[si + 2]; // R
            d[di + 1] = s[si + 1]; // G
            d[di + 2] = s[si + 0]; // B
        }
    }
}

} // namespace

extern "C" void quench_free_media_buf(void* ptr) {
    if (ptr != nullptr) {
        std::free(ptr);
    }
}

extern "C" QuenchStatus quench_read_image_rgb8(
    const char* in_path,
    uint8_t** out_rgb,
    uint32_t* out_w,
    uint32_t* out_h,
    char* err_buf,
    size_t err_cap) {
    if (err_buf != nullptr && err_cap > 0) {
        err_buf[0] = '\0';
    }
    if (out_rgb != nullptr) {
        *out_rgb = nullptr;
    }
    if (out_w != nullptr) {
        *out_w = 0;
    }
    if (out_h != nullptr) {
        *out_h = 0;
    }

    if (in_path == nullptr || in_path[0] == '\0') {
        write_err(err_buf, err_cap, "in_path must be a non-empty path");
        return QUENCH_ERR_INVALID_ARG;
    }
    if (out_rgb == nullptr || out_w == nullptr || out_h == nullptr) {
        write_err(err_buf, err_cap, "out_rgb, out_w, and out_h must be non-null");
        return QUENCH_ERR_INVALID_ARG;
    }

    std::error_code fs_ec;
    std::filesystem::path src_fs(in_path);
    if (!std::filesystem::exists(src_fs, fs_ec) ||
        !std::filesystem::is_regular_file(src_fs, fs_ec)) {
        write_err(err_buf, err_cap, "input image file does not exist: " + src_fs.string());
        return QUENCH_ERR_INVALID_ARG;
    }

    @autoreleasepool {
        NSString* pathStr = [NSString stringWithUTF8String:in_path];
        if (pathStr == nil) {
            write_err(err_buf, err_cap, "in_path is not valid UTF-8");
            return QUENCH_ERR_INVALID_ARG;
        }
        NSURL* url = [NSURL fileURLWithPath:pathStr];

        CGImageSourceRef imgSrc = CGImageSourceCreateWithURL((__bridge CFURLRef)url, nullptr);
        if (imgSrc == nullptr) {
            write_err(err_buf, err_cap, "CGImageSourceCreateWithURL failed for: " + src_fs.string());
            return QUENCH_ERR_INTERNAL;
        }
        CfReleaseGuard srcGuard(imgSrc);

        if (CGImageSourceGetCount(imgSrc) == 0) {
            write_err(err_buf, err_cap, "image file contains zero readable images: " + src_fs.string());
            return QUENCH_ERR_INVALID_ARG;
        }

        CGImageRef cgImg = CGImageSourceCreateImageAtIndex(imgSrc, 0, nullptr);
        if (cgImg == nullptr) {
            write_err(err_buf, err_cap, "CGImageSourceCreateImageAtIndex failed for: " + src_fs.string());
            return QUENCH_ERR_INTERNAL;
        }
        CfReleaseGuard imgGuard(cgImg);

        const size_t w = CGImageGetWidth(cgImg);
        const size_t h = CGImageGetHeight(cgImg);
        if (w == 0 || h == 0 ||
            w > std::numeric_limits<uint32_t>::max() ||
            h > std::numeric_limits<uint32_t>::max()) {
            write_err(err_buf, err_cap, "decoded image has invalid dimensions");
            return QUENCH_ERR_INVALID_ARG;
        }

        size_t pixel_count = 0;
        size_t rgba_row_bytes = 0;
        size_t rgba_bytes = 0;
        size_t rgb_bytes = 0;
        if (!checked_mul_size(w, h, &pixel_count) ||
            !checked_mul_size(w, 4, &rgba_row_bytes) ||
            !checked_mul_size(pixel_count, 4, &rgba_bytes) ||
            !checked_mul_size(pixel_count, 3, &rgb_bytes)) {
            write_err(err_buf, err_cap, "decoded image dimensions overflow byte size");
            return QUENCH_ERR_INVALID_ARG;
        }

        std::vector<uint8_t> rgba(rgba_bytes, 0);

        CGColorSpaceRef colorSpace = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
        if (colorSpace == nullptr) {
            write_err(err_buf, err_cap, "CGColorSpaceCreateWithName(kCGColorSpaceSRGB) failed");
            return QUENCH_ERR_INTERNAL;
        }
        CfReleaseGuard csGuard(colorSpace);

        const CGBitmapInfo bitmapInfo =
            static_cast<CGBitmapInfo>(kCGImageAlphaNoneSkipLast) | kCGBitmapByteOrder32Big;
        CGContextRef ctx = CGBitmapContextCreate(
            rgba.data(),
            w,
            h,
            8,
            rgba_row_bytes,
            colorSpace,
            bitmapInfo);
        if (ctx == nullptr) {
            write_err(err_buf, err_cap, "CGBitmapContextCreate failed for RGB8 decode");
            return QUENCH_ERR_INTERNAL;
        }
        CfReleaseGuard ctxGuard(ctx);

        CGContextSetBlendMode(ctx, kCGBlendModeCopy);
        CGContextDrawImage(
            ctx,
            CGRectMake(0.0, 0.0, static_cast<CGFloat>(w), static_cast<CGFloat>(h)),
            cgImg);

        uint8_t* rgb_buf = static_cast<uint8_t*>(std::malloc(rgb_bytes));
        if (rgb_buf == nullptr) {
            write_err(err_buf, err_cap, "failed to allocate RGB8 output buffer");
            return QUENCH_ERR_OOM;
        }

        const uint8_t* src = rgba.data();
        for (size_t i = 0; i < pixel_count; ++i) {
            rgb_buf[i * 3 + 0] = src[i * 4 + 0];
            rgb_buf[i * 3 + 1] = src[i * 4 + 1];
            rgb_buf[i * 3 + 2] = src[i * 4 + 2];
        }

        *out_rgb = rgb_buf;
        *out_w = static_cast<uint32_t>(w);
        *out_h = static_cast<uint32_t>(h);
    }

    return QUENCH_OK;
}

extern "C" QuenchStatus quench_write_image_rgb8(
    const char* out_path,
    const uint8_t* rgb,
    uint32_t w,
    uint32_t h,
    char* err_buf,
    size_t err_cap) {
    if (err_buf != nullptr && err_cap > 0) {
        err_buf[0] = '\0';
    }

    if (out_path == nullptr || out_path[0] == '\0') {
        write_err(err_buf, err_cap, "out_path must be a non-empty path");
        return QUENCH_ERR_INVALID_ARG;
    }
    if (rgb == nullptr || w == 0 || h == 0) {
        write_err(err_buf, err_cap, "rgb must be non-null with w > 0 and h > 0");
        return QUENCH_ERR_INVALID_ARG;
    }

    size_t pixel_count = 0;
    size_t row_bytes = 0;
    size_t rgb_bytes = 0;
    if (!checked_mul_size(static_cast<size_t>(w), static_cast<size_t>(h), &pixel_count) ||
        !checked_mul_size(static_cast<size_t>(w), 3, &row_bytes) ||
        !checked_mul_size(pixel_count, 3, &rgb_bytes)) {
        write_err(err_buf, err_cap, "image dimensions overflow byte size");
        return QUENCH_ERR_INVALID_ARG;
    }

    std::filesystem::path target_fs(out_path);
    const std::string ext = lowercase_ascii(target_fs.extension().string());
    CFStringRef uti = nullptr;
    bool is_jpeg = false;
    if (ext == ".png") {
        uti = CFSTR("public.png");
    } else if (ext == ".jpg" || ext == ".jpeg") {
        uti = CFSTR("public.jpeg");
        is_jpeg = true;
    } else {
        write_err(
            err_buf,
            err_cap,
            "unsupported output image extension `" + ext + "` (expected .png, .jpg, or .jpeg)");
        return QUENCH_ERR_INVALID_ARG;
    }

    std::filesystem::path parent_fs =
        target_fs.has_parent_path() ? target_fs.parent_path() : std::filesystem::path(".");
    std::error_code fs_ec;
    if (!std::filesystem::exists(parent_fs, fs_ec) ||
        !std::filesystem::is_directory(parent_fs, fs_ec)) {
        write_err(
            err_buf,
            err_cap,
            "output parent directory does not exist: " + parent_fs.string());
        return QUENCH_ERR_INVALID_ARG;
    }

    const uint64_t seq = g_media_io_tmp_counter.fetch_add(1, std::memory_order_relaxed);
    std::string tmp_filename = "." + target_fs.filename().string() + ".superalloy_tmp_" +
                               std::to_string(static_cast<long>(getpid())) + "_" +
                               std::to_string(seq) + ext;
    std::filesystem::path tmp_fs = parent_fs / tmp_filename;
    std::filesystem::remove(tmp_fs, fs_ec);

    auto cleanup_tmp = [&tmp_fs]() {
        std::error_code ec;
        std::filesystem::remove(tmp_fs, ec);
    };

    QuenchStatus status = QUENCH_OK;
    std::string err_msg;

    @autoreleasepool {
        NSString* tmpPathStr = [NSString stringWithUTF8String:tmp_fs.c_str()];
        if (tmpPathStr == nil) {
            cleanup_tmp();
            write_err(err_buf, err_cap, "failed to construct UTF-8 output image path");
            return QUENCH_ERR_INVALID_ARG;
        }
        NSURL* tmpUrl = [NSURL fileURLWithPath:tmpPathStr];

        CGColorSpaceRef colorSpace = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
        if (colorSpace == nullptr) {
            status = QUENCH_ERR_INTERNAL;
            err_msg = "CGColorSpaceCreateWithName(kCGColorSpaceSRGB) failed";
        } else {
            CfReleaseGuard csGuard(colorSpace);
            CGDataProviderRef provider =
                CGDataProviderCreateWithData(nullptr, rgb, rgb_bytes, nullptr);
            if (provider == nullptr) {
                status = QUENCH_ERR_INTERNAL;
                err_msg = "CGDataProviderCreateWithData failed";
            } else {
                CfReleaseGuard provGuard(provider);
                const CGBitmapInfo bitmapInfo =
                    static_cast<CGBitmapInfo>(kCGImageAlphaNone) | kCGBitmapByteOrderDefault;
                CGImageRef cgImg = CGImageCreate(
                    static_cast<size_t>(w),
                    static_cast<size_t>(h),
                    8,
                    24,
                    row_bytes,
                    colorSpace,
                    bitmapInfo,
                    provider,
                    nullptr,
                    false,
                    kCGRenderingIntentDefault);
                if (cgImg == nullptr) {
                    status = QUENCH_ERR_INTERNAL;
                    err_msg = "CGImageCreate failed for 24-bit RGB8 image";
                } else {
                    CfReleaseGuard imgGuard(cgImg);
                    CGImageDestinationRef dest =
                        CGImageDestinationCreateWithURL((__bridge CFURLRef)tmpUrl, uti, 1, nullptr);
                    if (dest == nullptr) {
                        status = QUENCH_ERR_INTERNAL;
                        err_msg = "CGImageDestinationCreateWithURL failed";
                    } else {
                        CfReleaseGuard destGuard(dest);
                        NSDictionary<NSString*, id>* props = nil;
                        if (is_jpeg) {
                            props = @{
                                (__bridge NSString*)kCGImageDestinationLossyCompressionQuality :
                                    @(0.95),
                            };
                        }
                        CGImageDestinationAddImage(dest, cgImg, (__bridge CFDictionaryRef)props);
                        if (!CGImageDestinationFinalize(dest)) {
                            status = QUENCH_ERR_INTERNAL;
                            err_msg = "CGImageDestinationFinalize failed";
                        }
                    }
                }
            }
        }
    }

    if (status != QUENCH_OK) {
        cleanup_tmp();
        write_err(err_buf, err_cap, err_msg);
        return status;
    }

    std::error_code rename_ec;
    std::filesystem::rename(tmp_fs, target_fs, rename_ec);
    if (rename_ec) {
        cleanup_tmp();
        write_err(
            err_buf,
            err_cap,
            "failed to rename output image into `" + target_fs.string() +
                "`: " + rename_ec.message());
        return QUENCH_ERR_INTERNAL;
    }

    return QUENCH_OK;
}

extern "C" QuenchStatus quench_read_mp4_rgb8_audio(
    const char* in_path,
    uint8_t** out_rgb,
    uint32_t* out_num_frames,
    uint32_t* out_w,
    uint32_t* out_h,
    double* out_fps,
    float** out_audio_f32,
    uint32_t* out_audio_frames,
    uint32_t* out_audio_sr,
    char* err_buf,
    size_t err_cap) {
    if (err_buf != nullptr && err_cap > 0) {
        err_buf[0] = '\0';
    }
    if (out_rgb != nullptr) *out_rgb = nullptr;
    if (out_num_frames != nullptr) *out_num_frames = 0;
    if (out_w != nullptr) *out_w = 0;
    if (out_h != nullptr) *out_h = 0;
    if (out_fps != nullptr) *out_fps = 0.0;
    if (out_audio_f32 != nullptr) *out_audio_f32 = nullptr;
    if (out_audio_frames != nullptr) *out_audio_frames = 0;
    if (out_audio_sr != nullptr) *out_audio_sr = 0;

    if (in_path == nullptr || in_path[0] == '\0') {
        write_err(err_buf, err_cap, "in_path must be a non-empty path");
        return QUENCH_ERR_INVALID_ARG;
    }
    if (out_rgb == nullptr || out_num_frames == nullptr || out_w == nullptr || out_h == nullptr ||
        out_fps == nullptr || out_audio_f32 == nullptr || out_audio_frames == nullptr ||
        out_audio_sr == nullptr) {
        write_err(err_buf, err_cap, "all output pointers must be non-null");
        return QUENCH_ERR_INVALID_ARG;
    }

    std::error_code fs_ec;
    std::filesystem::path src_fs(in_path);
    if (!std::filesystem::exists(src_fs, fs_ec) ||
        !std::filesystem::is_regular_file(src_fs, fs_ec)) {
        write_err(err_buf, err_cap, "input video file does not exist: " + src_fs.string());
        return QUENCH_ERR_INVALID_ARG;
    }

    std::vector<uint8_t> rgb_frames;
    std::vector<float> audio_pcm;
    uint32_t video_w = 0;
    uint32_t video_h = 0;
    uint32_t num_frames = 0;
    double fps = 0.0;
    uint32_t audio_sr = 0;

    @autoreleasepool {
        NSString* pathStr = [NSString stringWithUTF8String:in_path];
        if (pathStr == nil) {
            write_err(err_buf, err_cap, "in_path is not valid UTF-8");
            return QUENCH_ERR_INVALID_ARG;
        }
        NSURL* url = [NSURL fileURLWithPath:pathStr];
        AVURLAsset* asset = [AVURLAsset
            URLAssetWithURL:url
                    options:@{AVURLAssetPreferPreciseDurationAndTimingKey : @YES}];
        if (asset == nil) {
            write_err(err_buf, err_cap, "failed to open AVURLAsset for: " + src_fs.string());
            return QUENCH_ERR_INTERNAL;
        }

        // Load video tracks via non-deprecated async API.
        __block NSArray<AVAssetTrack*>* videoTracks = nil;
        __block NSError* videoTrackErr = nil;
        dispatch_semaphore_t vSem = dispatch_semaphore_create(0);
        [asset loadTracksWithMediaType:AVMediaTypeVideo
                     completionHandler:^(NSArray<AVAssetTrack*>* tracks, NSError* err) {
                         videoTracks = tracks;
                         videoTrackErr = err;
                         dispatch_semaphore_signal(vSem);
                     }];
        dispatch_semaphore_wait(vSem, DISPATCH_TIME_FOREVER);

        if (videoTrackErr != nil) {
            write_err(
                err_buf,
                err_cap,
                format_ns_error("loadTracksWithMediaType(video) failed", videoTrackErr));
            return QUENCH_ERR_INTERNAL;
        }
        if (videoTracks == nil || videoTracks.count == 0) {
            write_err(err_buf, err_cap, "input media contains no video track: " + src_fs.string());
            return QUENCH_ERR_INVALID_ARG;
        }
        AVAssetTrack* videoTrack = videoTracks[0];

        // Load optional audio tracks via non-deprecated async API.
        __block NSArray<AVAssetTrack*>* audioTracks = nil;
        __block NSError* audioTrackErr = nil;
        dispatch_semaphore_t aSem = dispatch_semaphore_create(0);
        [asset loadTracksWithMediaType:AVMediaTypeAudio
                     completionHandler:^(NSArray<AVAssetTrack*>* tracks, NSError* err) {
                         audioTracks = tracks;
                         audioTrackErr = err;
                         dispatch_semaphore_signal(aSem);
                     }];
        dispatch_semaphore_wait(aSem, DISPATCH_TIME_FOREVER);

        AVAssetTrack* audioTrack = nil;
        if (audioTrackErr == nil && audioTracks != nil && audioTracks.count > 0) {
            audioTrack = audioTracks[0];
        }

        NSError* readerErr = nil;
        AVAssetReader* reader = [AVAssetReader assetReaderWithAsset:asset error:&readerErr];
        if (reader == nil) {
            write_err(err_buf, err_cap, format_ns_error("AVAssetReader init failed", readerErr));
            return QUENCH_ERR_INTERNAL;
        }

        NSDictionary<NSString*, id>* videoOutSettings = @{
            (id)kCVPixelBufferPixelFormatTypeKey : @(kCVPixelFormatType_32BGRA),
        };
        AVAssetReaderTrackOutput* videoOutput =
            [AVAssetReaderTrackOutput assetReaderTrackOutputWithTrack:videoTrack
                                                       outputSettings:videoOutSettings];
        videoOutput.alwaysCopiesSampleData = NO;
        if (![reader canAddOutput:videoOutput]) {
            write_err(err_buf, err_cap, "AVAssetReader cannot add BGRA32 video output");
            return QUENCH_ERR_INTERNAL;
        }
        [reader addOutput:videoOutput];

        AVAssetReaderTrackOutput* audioOutput = nil;
        if (audioTrack != nil) {
            uint32_t detected_sr = 44100;
            NSArray* fmtDescs = audioTrack.formatDescriptions;
            for (id descObj in fmtDescs) {
                CMAudioFormatDescriptionRef afd = (__bridge CMAudioFormatDescriptionRef)descObj;
                if (afd != nullptr) {
                    const AudioStreamBasicDescription* asbd =
                        CMAudioFormatDescriptionGetStreamBasicDescription(afd);
                    if (asbd != nullptr && std::isfinite(asbd->mSampleRate) &&
                        asbd->mSampleRate > 0.0 &&
                        asbd->mSampleRate <= static_cast<double>(std::numeric_limits<uint32_t>::max())) {
                        detected_sr = static_cast<uint32_t>(std::llround(asbd->mSampleRate));
                        break;
                    }
                }
            }
            audio_sr = detected_sr;

            NSDictionary<NSString*, id>* audioOutSettings = @{
                AVFormatIDKey : @(kAudioFormatLinearPCM),
                AVLinearPCMBitDepthKey : @(32),
                AVLinearPCMIsFloatKey : @YES,
                AVLinearPCMIsBigEndianKey : @NO,
                AVLinearPCMIsNonInterleaved : @NO,
                AVNumberOfChannelsKey : @(2),
                AVSampleRateKey : @(audio_sr),
            };
            audioOutput = [AVAssetReaderTrackOutput
                assetReaderTrackOutputWithTrack:audioTrack
                                 outputSettings:audioOutSettings];
            audioOutput.alwaysCopiesSampleData = NO;
            if (![reader canAddOutput:audioOutput]) {
                write_err(err_buf, err_cap, "AVAssetReader cannot add stereo float32 PCM audio output");
                return QUENCH_ERR_INTERNAL;
            }
            [reader addOutput:audioOutput];
        }

        if (![reader startReading]) {
            write_err(
                err_buf,
                err_cap,
                format_ns_error("AVAssetReader startReading failed", reader.error));
            return QUENCH_ERR_INTERNAL;
        }
        AvAssetReaderCancelGuard readerGuard(reader);

        const float nominalFps = videoTrack.nominalFrameRate;
        double firstPtsSec = std::numeric_limits<double>::quiet_NaN();
        double lastPtsSec = std::numeric_limits<double>::quiet_NaN();
        size_t frame_rgb_bytes = 0;

        while (CMSampleBufferRef sb = [videoOutput copyNextSampleBuffer]) {
            CfReleaseGuard sbGuard(sb);
            CVImageBufferRef imgBuf = CMSampleBufferGetImageBuffer(sb);
            if (imgBuf == nullptr) {
                continue;
            }
            const CVReturn lockRet =
                CVPixelBufferLockBaseAddress(imgBuf, kCVPixelBufferLock_ReadOnly);
            if (lockRet != kCVReturnSuccess) {
                [reader cancelReading];
                write_err(
                    err_buf,
                    err_cap,
                    "CVPixelBufferLockBaseAddress(ReadOnly) failed (CVReturn=" +
                        std::to_string(static_cast<long>(lockRet)) + ")");
                return QUENCH_ERR_INTERNAL;
            }
            CvPixelBufferUnlockGuard unlockGuard(imgBuf, kCVPixelBufferLock_ReadOnly);

            const size_t w = CVPixelBufferGetWidth(imgBuf);
            const size_t h = CVPixelBufferGetHeight(imgBuf);
            const size_t bpr = CVPixelBufferGetBytesPerRow(imgBuf);
            const uint8_t* srcBgra =
                static_cast<const uint8_t*>(CVPixelBufferGetBaseAddress(imgBuf));

            if (srcBgra == nullptr || w == 0 || h == 0 ||
                w > std::numeric_limits<uint32_t>::max() ||
                h > std::numeric_limits<uint32_t>::max()) {
                [reader cancelReading];
                write_err(err_buf, err_cap, "decoded video frame has invalid pixel buffer");
                return QUENCH_ERR_INTERNAL;
            }
            size_t min_src_row = 0;
            if (!checked_mul_size(w, 4, &min_src_row) || bpr < min_src_row) {
                [reader cancelReading];
                write_err(err_buf, err_cap, "decoded video frame bytesPerRow smaller than width*4");
                return QUENCH_ERR_INTERNAL;
            }

            if (num_frames == 0) {
                video_w = static_cast<uint32_t>(w);
                video_h = static_cast<uint32_t>(h);
                size_t px = 0;
                if (!checked_mul_size(w, h, &px) || !checked_mul_size(px, 3, &frame_rgb_bytes)) {
                    [reader cancelReading];
                    write_err(err_buf, err_cap, "video frame dimensions overflow RGB8 byte size");
                    return QUENCH_ERR_INVALID_ARG;
                }
            } else if (w != static_cast<size_t>(video_w) || h != static_cast<size_t>(video_h)) {
                [reader cancelReading];
                write_err(err_buf, err_cap, "variable video frame dimensions are not supported");
                return QUENCH_ERR_INVALID_ARG;
            }

            if (num_frames == std::numeric_limits<uint32_t>::max()) {
                [reader cancelReading];
                write_err(err_buf, err_cap, "video frame count exceeds u32::MAX");
                return QUENCH_ERR_INVALID_ARG;
            }

            const size_t old_size = rgb_frames.size();
            size_t new_size = 0;
            if (!checked_add_size(old_size, frame_rgb_bytes, &new_size)) {
                [reader cancelReading];
                write_err(err_buf, err_cap, "video RGB8 frame buffer size overflow");
                return QUENCH_ERR_OOM;
            }
            rgb_frames.resize(new_size);
            convert_bgra32_to_rgb8(
                srcBgra, bpr, rgb_frames.data() + old_size, video_w, video_h);

            const CMTime pts = CMSampleBufferGetPresentationTimeStamp(sb);
            if (CMTIME_IS_NUMERIC(pts)) {
                const double ptsSec = CMTimeGetSeconds(pts);
                if (std::isfinite(ptsSec)) {
                    if (std::isnan(firstPtsSec)) {
                        firstPtsSec = ptsSec;
                    }
                    lastPtsSec = ptsSec;
                }
            }

            num_frames += 1;
        }

        if (audioOutput != nil) {
            while (CMSampleBufferRef sb = [audioOutput copyNextSampleBuffer]) {
                CfReleaseGuard sbGuard(sb);
                CMBlockBufferRef blockBuf = CMSampleBufferGetDataBuffer(sb);
                if (blockBuf == nullptr) {
                    continue;
                }
                const size_t dataLen = CMBlockBufferGetDataLength(blockBuf);
                if (dataLen == 0) {
                    continue;
                }
                if ((dataLen % (2 * sizeof(float))) != 0) {
                    [reader cancelReading];
                    write_err(
                        err_buf,
                        err_cap,
                        "decoded stereo float32 PCM chunk size is not a multiple of 8 bytes");
                    return QUENCH_ERR_INTERNAL;
                }
                const size_t addFloats = dataLen / sizeof(float);
                const size_t oldFloats = audio_pcm.size();
                size_t newFloats = 0;
                if (!checked_add_size(oldFloats, addFloats, &newFloats)) {
                    [reader cancelReading];
                    write_err(err_buf, err_cap, "audio PCM buffer size overflow");
                    return QUENCH_ERR_OOM;
                }
                if ((newFloats / 2) > std::numeric_limits<uint32_t>::max()) {
                    [reader cancelReading];
                    write_err(err_buf, err_cap, "audio frame count exceeds u32::MAX");
                    return QUENCH_ERR_INVALID_ARG;
                }
                audio_pcm.resize(newFloats);
                const OSStatus copySt = CMBlockBufferCopyDataBytes(
                    blockBuf, 0, dataLen, audio_pcm.data() + oldFloats);
                if (copySt != kCMBlockBufferNoErr) {
                    [reader cancelReading];
                    write_err(
                        err_buf,
                        err_cap,
                        "CMBlockBufferCopyDataBytes failed (OSStatus=" +
                            std::to_string(static_cast<long>(copySt)) + ")");
                    return QUENCH_ERR_INTERNAL;
                }
            }
        }

        if (reader.status == AVAssetReaderStatusFailed) {
            write_err(
                err_buf,
                err_cap,
                format_ns_error("AVAssetReader failed while reading media", reader.error));
            return QUENCH_ERR_INTERNAL;
        }
        if (num_frames == 0 || rgb_frames.empty()) {
            write_err(err_buf, err_cap, "decoded zero video frames from: " + src_fs.string());
            return QUENCH_ERR_INVALID_ARG;
        }
        readerGuard.disarm();

        if (std::isfinite(nominalFps) && nominalFps > 0.0f) {
            fps = static_cast<double>(nominalFps);
        } else if (num_frames >= 2 && std::isfinite(firstPtsSec) && std::isfinite(lastPtsSec) &&
                   lastPtsSec > firstPtsSec) {
            fps = static_cast<double>(num_frames - 1) / (lastPtsSec - firstPtsSec);
        } else {
            fps = 30.0;
        }
    }

    uint8_t* rgb_out = static_cast<uint8_t*>(std::malloc(rgb_frames.size()));
    if (rgb_out == nullptr) {
        write_err(err_buf, err_cap, "failed to allocate output video RGB8 buffer");
        return QUENCH_ERR_OOM;
    }
    std::memcpy(rgb_out, rgb_frames.data(), rgb_frames.size());

    float* aud_out = nullptr;
    uint32_t aud_frames = 0;
    if (!audio_pcm.empty()) {
        size_t aud_bytes = 0;
        if (!checked_mul_size(audio_pcm.size(), sizeof(float), &aud_bytes)) {
            std::free(rgb_out);
            write_err(err_buf, err_cap, "audio PCM byte allocation overflow");
            return QUENCH_ERR_OOM;
        }
        aud_out = static_cast<float*>(std::malloc(aud_bytes));
        if (aud_out == nullptr) {
            std::free(rgb_out);
            write_err(err_buf, err_cap, "failed to allocate output audio PCM buffer");
            return QUENCH_ERR_OOM;
        }
        std::memcpy(aud_out, audio_pcm.data(), aud_bytes);
        aud_frames = static_cast<uint32_t>(audio_pcm.size() / 2);
    }

    *out_rgb = rgb_out;
    *out_num_frames = num_frames;
    *out_w = video_w;
    *out_h = video_h;
    *out_fps = fps;
    *out_audio_f32 = aud_out;
    *out_audio_frames = aud_frames;
    *out_audio_sr = aud_out != nullptr ? audio_sr : 0;

    return QUENCH_OK;
}
