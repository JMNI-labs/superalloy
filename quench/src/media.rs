//! Native macOS `AVAssetWriter`, `AVAssetReader`, and `ImageIO` media I/O (zero `ffmpeg`, zero Python).
//!
//! Provides:
//! - Hardware H.264 + AAC MP4 muxing via `AVAssetWriter` (`write_mp4_h264_aac`)
//! - Native H.264/HEVC MP4/MOV decoding + optional stereo float32 PCM audio via `AVAssetReader` (`read_mp4_rgb8_audio`)
//! - Native PNG/JPEG/TIFF/HEIC image reading and atomic PNG/JPEG writing via `ImageIO` (`read_image_rgb8`, `write_image_rgb8`)

use std::ffi::{c_char, c_void, CStr, CString};
use std::path::Path;
use std::ptr;
use std::slice;

use crate::error::QuenchError;
use crate::ffi::{self, QuenchStatus};

/// Default H.264 target average bitrate (8 Mbps).
pub const DEFAULT_VIDEO_BITRATE: u32 = 8_000_000;
/// Default stereo AAC sample rate (44.1 kHz).
pub const DEFAULT_AUDIO_SAMPLE_RATE: u32 = 44_100;
/// Default stereo AAC bitrate (192 kbps).
pub const DEFAULT_AUDIO_BITRATE: u32 = 192_000;

/// Configuration for [`write_mp4_h264_aac`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Mp4MuxConfig {
    /// Video frame width in pixels (must be even and `>= 16`).
    pub width: u32,
    /// Video frame height in pixels (must be even and `>= 16`).
    pub height: u32,
    /// Video frame rate in frames per second (must be finite and `> 0.0`).
    pub fps: f64,
    /// Target H.264 average video bitrate in bits per second (default `8_000_000`).
    pub video_bitrate: u32,
    /// Stereo PCM / AAC audio sample rate in Hz (default `44_100`).
    pub audio_sample_rate: u32,
    /// Target stereo AAC audio bitrate in bits per second (default `192_000`).
    pub audio_bitrate: u32,
}

impl Mp4MuxConfig {
    /// Construct a new [`Mp4MuxConfig`] with default bitrates (`8 Mbps` H.264, `192 kbps` AAC @ `44.1 kHz`).
    pub fn new(width: u32, height: u32, fps: f64) -> Self {
        Self {
            width,
            height,
            fps,
            video_bitrate: DEFAULT_VIDEO_BITRATE,
            audio_sample_rate: DEFAULT_AUDIO_SAMPLE_RATE,
            audio_bitrate: DEFAULT_AUDIO_BITRATE,
        }
    }
}

/// Encode packed RGB8 video frames (and optional stereo interleaved float32 PCM audio) into an
/// H.264 + AAC `.mp4` file using macOS native `AVAssetWriter`.
///
/// Writes to a sibling temporary `.mp4` file and atomically renames into `out_path` on success,
/// removing the temporary file if encoding fails.
pub fn write_mp4_h264_aac(
    out_path: &Path,
    rgb_frames: &[u8],
    audio_pcm: Option<&[f32]>,
    config: &Mp4MuxConfig,
) -> Result<(), QuenchError> {
    let path_str = out_path.to_str().ok_or_else(|| {
        QuenchError::InvalidArg("out_path is not valid UTF-8".to_string())
    })?;
    if path_str.trim().is_empty() {
        return Err(QuenchError::InvalidArg(
            "out_path must not be empty".to_string(),
        ));
    }
    let c_path = CString::new(path_str)
        .map_err(|_| QuenchError::InvalidArg("out_path contains interior NUL byte".to_string()))?;

    if config.width < 16 || config.width % 2 != 0 {
        return Err(QuenchError::InvalidArg(format!(
            "width must be even and >= 16 (got {})",
            config.width
        )));
    }
    if config.height < 16 || config.height % 2 != 0 {
        return Err(QuenchError::InvalidArg(format!(
            "height must be even and >= 16 (got {})",
            config.height
        )));
    }
    if !config.fps.is_finite() || config.fps <= 0.0 {
        return Err(QuenchError::InvalidArg(format!(
            "fps must be finite and > 0 (got {})",
            config.fps
        )));
    }
    if config.video_bitrate == 0 {
        return Err(QuenchError::InvalidArg(
            "video_bitrate must be > 0".to_string(),
        ));
    }

    let frame_bytes = (config.width as usize)
        .checked_mul(config.height as usize)
        .and_then(|px| px.checked_mul(3))
        .ok_or_else(|| QuenchError::InvalidArg("video frame dimensions overflow".to_string()))?;
    if rgb_frames.is_empty() {
        return Err(QuenchError::InvalidArg(
            "rgb_frames must contain at least one frame".to_string(),
        ));
    }
    if rgb_frames.len() % frame_bytes != 0 {
        return Err(QuenchError::InvalidArg(format!(
            "rgb_frames byte length ({}) is not an exact multiple of frame size ({}x{}x3 = {frame_bytes})",
            rgb_frames.len(),
            config.width,
            config.height
        )));
    }
    let num_frames = u32::try_from(rgb_frames.len() / frame_bytes).map_err(|_| {
        QuenchError::InvalidArg("rgb_frames frame count exceeds u32::MAX".to_string())
    })?;

    let (audio_ptr, audio_num_frames) = match audio_pcm {
        None => (ptr::null(), 0u32),
        Some(pcm) => {
            if pcm.is_empty() {
                return Err(QuenchError::InvalidArg(
                    "audio_pcm must not be empty when Some".to_string(),
                ));
            }
            if pcm.len() % 2 != 0 {
                return Err(QuenchError::InvalidArg(format!(
                    "audio_pcm float count ({}) must be even (interleaved stereo)",
                    pcm.len()
                )));
            }
            if config.audio_sample_rate == 0 {
                return Err(QuenchError::InvalidArg(
                    "audio_sample_rate must be > 0 when audio is provided".to_string(),
                ));
            }
            if config.audio_bitrate == 0 {
                return Err(QuenchError::InvalidArg(
                    "audio_bitrate must be > 0 when audio is provided".to_string(),
                ));
            }
            let frames = u32::try_from(pcm.len() / 2).map_err(|_| {
                QuenchError::InvalidArg("audio_pcm frame count exceeds u32::MAX".to_string())
            })?;
            (pcm.as_ptr(), frames)
        }
    };

    let mut err_buf = [0 as c_char; 1024];
    // SAFETY: All slices and pointers are validated above and live for the duration of the FFI call.
    let status = unsafe {
        ffi::quench_mux_mp4_h264_aac(
            c_path.as_ptr(),
            rgb_frames.as_ptr(),
            num_frames,
            config.width,
            config.height,
            config.fps,
            config.video_bitrate,
            audio_ptr,
            audio_num_frames,
            config.audio_sample_rate,
            config.audio_bitrate,
            err_buf.as_mut_ptr(),
            err_buf.len(),
        )
    };
    if status == QuenchStatus::Ok {
        return Ok(());
    }
    // SAFETY: quench_mux_mp4_h264_aac always NUL-terminates `err_buf`.
    let msg = unsafe { CStr::from_ptr(err_buf.as_ptr()) }
        .to_string_lossy()
        .into_owned();
    Err(QuenchError::from_status_with_msg(status, msg))
}

/// Decoded packed RGB8 still image (`rgb.len() == width * height * 3`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImageRgb8 {
    pub width: u32,
    pub height: u32,
    pub rgb: Vec<u8>,
}

/// Decoded packed RGB8 video frames with optional interleaved stereo float32 PCM audio.
#[derive(Debug, Clone, PartialEq)]
pub struct VideoMediaRgb8 {
    pub width: u32,
    pub height: u32,
    pub fps: f64,
    pub num_frames: u32,
    pub rgb_frames: Vec<u8>,
    pub audio_pcm: Option<Vec<f32>>,
    pub audio_sample_rate: u32,
}

/// RAII guard ensuring `malloc`-allocated buffers returned from `quench_media_io.mm` are
/// always released via `quench_free_media_buf`, even on early error returns or panics.
struct CMediaBufGuard(*mut c_void);

impl Drop for CMediaBufGuard {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // SAFETY: Pointer was allocated by `quench_media_io.mm` via `std::malloc`.
            unsafe {
                ffi::quench_free_media_buf(self.0);
            }
        }
    }
}

fn validate_path_cstr(path: &Path, label: &str) -> Result<CString, QuenchError> {
    let path_str = path
        .to_str()
        .ok_or_else(|| QuenchError::InvalidArg(format!("{label} is not valid UTF-8")))?;
    if path_str.trim().is_empty() {
        return Err(QuenchError::InvalidArg(format!(
            "{label} must not be empty"
        )));
    }
    CString::new(path_str)
        .map_err(|_| QuenchError::InvalidArg(format!("{label} contains interior NUL byte")))
}

/// Read an image file (`.png`, `.jpg`, `.jpeg`, `.tif`, `.tiff`, `.heic`, etc.) via macOS
/// native `ImageIO` into a packed sRGB `RGB8` buffer.
pub fn read_image_rgb8(path: &Path) -> Result<ImageRgb8, QuenchError> {
    let c_path = validate_path_cstr(path, "in_path")?;

    let mut out_rgb: *mut u8 = ptr::null_mut();
    let mut out_w: u32 = 0;
    let mut out_h: u32 = 0;
    let mut err_buf = [0 as c_char; 1024];

    // SAFETY: All out-pointers are valid stack variables; `c_path` is NUL-terminated.
    let status = unsafe {
        ffi::quench_read_image_rgb8(
            c_path.as_ptr(),
            &mut out_rgb,
            &mut out_w,
            &mut out_h,
            err_buf.as_mut_ptr(),
            err_buf.len(),
        )
    };
    let _rgb_guard = CMediaBufGuard(out_rgb.cast::<c_void>());

    if status != QuenchStatus::Ok {
        // SAFETY: `quench_read_image_rgb8` always NUL-terminates `err_buf`.
        let msg = unsafe { CStr::from_ptr(err_buf.as_ptr()) }
            .to_string_lossy()
            .into_owned();
        return Err(QuenchError::from_status_with_msg(status, msg));
    }

    let expected_bytes = (out_w as usize)
        .checked_mul(out_h as usize)
        .and_then(|px| px.checked_mul(3))
        .ok_or_else(|| QuenchError::Internal("decoded image byte length overflow".to_string()))?;
    if out_rgb.is_null() || expected_bytes == 0 {
        return Err(QuenchError::Internal(
            "quench_read_image_rgb8 returned empty buffer with QUENCH_OK".to_string(),
        ));
    }

    // SAFETY: `out_rgb` is non-null and holds `expected_bytes` initialized bytes until `_rgb_guard` drops.
    let rgb = unsafe { slice::from_raw_parts(out_rgb, expected_bytes) }.to_vec();
    Ok(ImageRgb8 {
        width: out_w,
        height: out_h,
        rgb,
    })
}

/// Write a packed `RGB8` image atomically (via sibling temp file + `rename`) as PNG or JPEG
/// based on the destination file extension using macOS native `ImageIO`.
pub fn write_image_rgb8(path: &Path, img: &ImageRgb8) -> Result<(), QuenchError> {
    let c_path = validate_path_cstr(path, "out_path")?;

    if img.width == 0 || img.height == 0 {
        return Err(QuenchError::InvalidArg(format!(
            "image dimensions must be positive (got {}x{})",
            img.width, img.height
        )));
    }
    let expected_bytes = (img.width as usize)
        .checked_mul(img.height as usize)
        .and_then(|px| px.checked_mul(3))
        .ok_or_else(|| QuenchError::InvalidArg("image dimensions overflow".to_string()))?;
    if img.rgb.len() != expected_bytes {
        return Err(QuenchError::InvalidArg(format!(
            "image RGB8 byte length ({}) != {}x{}x3 ({expected_bytes})",
            img.rgb.len(),
            img.width,
            img.height
        )));
    }

    let mut err_buf = [0 as c_char; 1024];
    // SAFETY: `img.rgb` has exact validated length `expected_bytes` and lives across the FFI call.
    let status = unsafe {
        ffi::quench_write_image_rgb8(
            c_path.as_ptr(),
            img.rgb.as_ptr(),
            img.width,
            img.height,
            err_buf.as_mut_ptr(),
            err_buf.len(),
        )
    };
    if status == QuenchStatus::Ok {
        return Ok(());
    }
    // SAFETY: `quench_write_image_rgb8` always NUL-terminates `err_buf`.
    let msg = unsafe { CStr::from_ptr(err_buf.as_ptr()) }
        .to_string_lossy()
        .into_owned();
    Err(QuenchError::from_status_with_msg(status, msg))
}

/// Read an H.264/HEVC `.mp4` or `.mov` file into packed `RGB8` frames and optional interleaved
/// stereo float32 PCM audio via macOS native `AVAssetReader`.
pub fn read_mp4_rgb8_audio(path: &Path) -> Result<VideoMediaRgb8, QuenchError> {
    let c_path = validate_path_cstr(path, "in_path")?;

    let mut out_rgb: *mut u8 = ptr::null_mut();
    let mut out_num_frames: u32 = 0;
    let mut out_w: u32 = 0;
    let mut out_h: u32 = 0;
    let mut out_fps: f64 = 0.0;
    let mut out_audio_f32: *mut f32 = ptr::null_mut();
    let mut out_audio_frames: u32 = 0;
    let mut out_audio_sr: u32 = 0;
    let mut err_buf = [0 as c_char; 1024];

    // SAFETY: All out-pointers are valid stack variables; `c_path` is NUL-terminated.
    let status = unsafe {
        ffi::quench_read_mp4_rgb8_audio(
            c_path.as_ptr(),
            &mut out_rgb,
            &mut out_num_frames,
            &mut out_w,
            &mut out_h,
            &mut out_fps,
            &mut out_audio_f32,
            &mut out_audio_frames,
            &mut out_audio_sr,
            err_buf.as_mut_ptr(),
            err_buf.len(),
        )
    };
    let _rgb_guard = CMediaBufGuard(out_rgb.cast::<c_void>());
    let _audio_guard = CMediaBufGuard(out_audio_f32.cast::<c_void>());

    if status != QuenchStatus::Ok {
        // SAFETY: `quench_read_mp4_rgb8_audio` always NUL-terminates `err_buf`.
        let msg = unsafe { CStr::from_ptr(err_buf.as_ptr()) }
            .to_string_lossy()
            .into_owned();
        return Err(QuenchError::from_status_with_msg(status, msg));
    }

    let expected_rgb_bytes = (out_num_frames as usize)
        .checked_mul(out_w as usize)
        .and_then(|v| v.checked_mul(out_h as usize))
        .and_then(|v| v.checked_mul(3))
        .ok_or_else(|| QuenchError::Internal("decoded video RGB8 byte size overflow".to_string()))?;
    if out_rgb.is_null() || expected_rgb_bytes == 0 || !out_fps.is_finite() || out_fps <= 0.0 {
        return Err(QuenchError::Internal(
            "quench_read_mp4_rgb8_audio returned invalid video metadata".to_string(),
        ));
    }

    // SAFETY: `out_rgb` holds `expected_rgb_bytes` initialized bytes until `_rgb_guard` drops.
    let rgb_frames = unsafe { slice::from_raw_parts(out_rgb, expected_rgb_bytes) }.to_vec();

    let (audio_pcm, audio_sample_rate) = if !out_audio_f32.is_null() && out_audio_frames > 0 {
        let total_floats = (out_audio_frames as usize)
            .checked_mul(2)
            .ok_or_else(|| QuenchError::Internal("decoded audio PCM length overflow".to_string()))?;
        // SAFETY: `out_audio_f32` holds `total_floats` initialized floats until `_audio_guard` drops.
        let samples = unsafe { slice::from_raw_parts(out_audio_f32, total_floats) }.to_vec();
        (Some(samples), out_audio_sr)
    } else {
        (None, 0)
    };

    Ok(VideoMediaRgb8 {
        width: out_w,
        height: out_h,
        fps: out_fps,
        num_frames: out_num_frames,
        rgb_frames,
        audio_pcm,
        audio_sample_rate,
    })
}
