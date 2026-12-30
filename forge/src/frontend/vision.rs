//! CPU-packed EXIF-aware Multi-Format Vision Frontend for `superalloy-forge`.
//!
//! Decodes RFC 2397 `data:image/<format>;base64,...` multimodal inputs across common web,
//! desktop, and mobile formats:
//! - Pure-Rust bounded decoders (via `image-rs`, zero C dependencies): JPEG (baseline &
//!   progressive), PNG (8/16-bit, interlaced, alpha-over-white), WebP (VP8/VP8L/alpha),
//!   GIF, BMP, TIFF, ICO, QOI, and PNM (PPM/PGM/PBM).
//! - Native macOS ImageIO decoding for ISO-BMFF containers (HEIC, HEIF, AVIF) with pre-decode
//!   dimension validation before pixel allocation.
//! - Full EXIF orientation handling (`1..=8`) across JPEG, WebP, TIFF, PNG, and HEIC/AVIF.
//! - Contract-driven resize & patch packing for `IMAGE_PREPROCESSOR_STANDARD_RGB_RESIZE`,
//!   `DYNAMIC_PATCH_GRID`, `PATCH_MERGE`, `ROW_MAJOR_GRID`, and `PADDED_GRID`, feeding
//!   `VALUE_SOURCE_IMAGE_TENSOR = 20`.
//! - Strict fail-closed DoS bounds (`MAX_RAW_IMAGE_BYTES`, `MAX_IMAGE_DIMENSION`,
//!   `MAX_IMAGE_PIXELS`, `VisionCapacity.max_images`, `VisionCapacity.patch_capacities`).

use superalloy_ingot::proto::{ImageLayoutKind, ImagePreprocessorKind, VisionCapacity};

use crate::error::ForgeError;
use crate::frontend::template::MessageCut;

/// Maximum decoded raw byte size of a single input image payload (16 MiB).
pub const MAX_RAW_IMAGE_BYTES: usize = 16 * 1024 * 1024;
/// Maximum permitted width or height of a decoded image (DoS cap).
pub const MAX_IMAGE_DIMENSION: u32 = 8192;
/// Maximum permitted pixel count (`width * height`) of a single decoded image (DoS cap).
pub const MAX_IMAGE_PIXELS: u64 = 16_777_216;
/// Maximum internal decoder scratch/pixel allocation per image (128 MiB DoS cap).
const MAX_DECODE_ALLOC_BYTES: u64 = 128 * 1024 * 1024;
/// Default ViT spatial patch size in pixels (`14x14`).
pub const DEFAULT_PATCH_SIZE: u32 = 14;

/// Decoded 8-bit sRGB image buffer (`width * height * 3` interleaved RGB bytes).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RgbImage {
    pub width: u32,
    pub height: u32,
    pub rgb: Vec<u8>,
}

impl RgbImage {
    pub fn new(width: u32, height: u32, rgb: Vec<u8>) -> Result<Self, ForgeError> {
        validate_dimensions(width, height)?;
        let expected = (width as usize)
            .checked_mul(height as usize)
            .and_then(|n| n.checked_mul(3))
            .ok_or_else(|| ForgeError::InvalidRequest("image buffer size overflow".to_string()))?;
        if rgb.len() != expected {
            return Err(ForgeError::InvalidRequest(format!(
                "RGB buffer length {} != expected {} ({width}x{height}x3)",
                rgb.len(),
                expected
            )));
        }
        Ok(Self { width, height, rgb })
    }

    #[inline]
    pub fn pixel(&self, x: u32, y: u32) -> [u8; 3] {
        let idx = ((y as usize) * (self.width as usize) + (x as usize)) * 3;
        [self.rgb[idx], self.rgb[idx + 1], self.rgb[idx + 2]]
    }
}

/// CPU-packed vision tensor payload ready to stage into `VALUE_SOURCE_IMAGE_TENSOR = 20`.
#[derive(Debug, Clone)]
pub struct PackedVisionInput {
    pub image_count: usize,
    pub patch_counts: Vec<usize>,
    /// Per-image `[temporal=1, grid_h, grid_w]` geometry.
    pub grid_thw: Vec<[u32; 3]>,
    /// Packed normalized `f32` (`[-1.0, 1.0]`) little-endian bytes for GPU staging.
    pub packed_bytes: Vec<u8>,
}

fn validate_dimensions(width: u32, height: u32) -> Result<(), ForgeError> {
    if width == 0 || height == 0 {
        return Err(ForgeError::InvalidRequest(
            "image dimensions must be > 0".to_string(),
        ));
    }
    if width > MAX_IMAGE_DIMENSION || height > MAX_IMAGE_DIMENSION {
        return Err(ForgeError::InvalidRequest(format!(
            "image dimensions {width}x{height} exceed DoS cap {MAX_IMAGE_DIMENSION}"
        )));
    }
    let pixels = u64::from(width) * u64::from(height);
    if pixels > MAX_IMAGE_PIXELS {
        return Err(ForgeError::InvalidRequest(format!(
            "image pixel count {pixels} exceeds DoS cap {MAX_IMAGE_PIXELS}"
        )));
    }
    Ok(())
}

// ============================================================================
// Base64 & Data URI Parser
// ============================================================================

/// Parse and decode an RFC 2397 `data:image/<mime>[;param=val...];base64,<payload>` URL
/// with case-insensitive scheme/MIME, `;charset=...` parameters, `image/jpg` alias,
/// line-wrapped base64 whitespace, and strict size caps (M5 + `#1289`).
pub fn parse_image_data_uri(url: &str) -> Result<(String, Vec<u8>), ForgeError> {
    let trimmed = url.trim();
    if !trimmed
        .get(..5)
        .is_some_and(|p| p.eq_ignore_ascii_case("data:"))
    {
        return Err(ForgeError::InvalidRequest(
            "image_url must use `data:image/<format>;base64,...` URI (remote URLs are disabled)"
                .to_string(),
        ));
    }
    let rest = &trimmed[5..];
    let (meta, b64) = rest.split_once(',').ok_or_else(|| {
        ForgeError::InvalidRequest("malformed image data URI: missing comma separator".to_string())
    })?;
    let mut parts = meta.split(';').map(|s| s.trim());
    let mime_raw = parts.next().unwrap_or("").to_ascii_lowercase();
    let mime = match mime_raw.as_str() {
        "image/jpg" => "image/jpeg".to_string(),
        "image/tif" => "image/tiff".to_string(),
        "image/jpeg"
        | "image/png"
        | "image/webp"
        | "image/gif"
        | "image/bmp"
        | "image/x-ms-bmp"
        | "image/tiff"
        | "image/x-icon"
        | "image/vnd.microsoft.icon"
        | "image/qoi"
        | "image/x-portable-anymap"
        | "image/x-portable-pixmap"
        | "image/x-portable-graymap"
        | "image/x-portable-bitmap"
        | "image/heic"
        | "image/heif"
        | "image/heic-sequence"
        | "image/heif-sequence"
        | "image/avif" => mime_raw,
        other => {
            return Err(ForgeError::InvalidRequest(format!(
                "unsupported image MIME type `{other}`"
            )));
        }
    };
    let mut saw_base64 = false;
    for param in parts {
        if param.is_empty() {
            continue;
        }
        if param.eq_ignore_ascii_case("base64") {
            saw_base64 = true;
        } else if param.contains('=') {
            // Accept RFC 2397 media-type parameters such as `charset=utf-8`.
            continue;
        } else {
            return Err(ForgeError::InvalidRequest(format!(
                "unsupported data URI parameter `{param}`"
            )));
        }
    }
    if !saw_base64 {
        return Err(ForgeError::InvalidRequest(
            "image data URI must specify `;base64` encoding".to_string(),
        ));
    }
    let bytes = decode_base64_bounded(b64, MAX_RAW_IMAGE_BYTES)?;
    if bytes.is_empty() {
        return Err(ForgeError::InvalidRequest(
            "image data URI decoded to 0 bytes".to_string(),
        ));
    }
    Ok((mime, bytes))
}

/// Strict pure-Rust RFC 4648 base64 decoder enforcing `max_decoded_bytes` upfront.
pub fn decode_base64_bounded(input: &str, max_decoded_bytes: usize) -> Result<Vec<u8>, ForgeError> {
    let mut vals = Vec::with_capacity(input.len().min(max_decoded_bytes * 2));
    let mut pad = 0usize;
    for b in input.bytes() {
        if b.is_ascii_whitespace() {
            continue;
        }
        if b == b'=' {
            pad += 1;
            if pad > 2 {
                return Err(ForgeError::InvalidRequest(
                    "malformed base64 padding".to_string(),
                ));
            }
            vals.push(0u8);
            continue;
        }
        if pad > 0 {
            return Err(ForgeError::InvalidRequest(
                "unexpected base64 data after padding".to_string(),
            ));
        }
        let v = match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ => {
                return Err(ForgeError::InvalidRequest(format!(
                    "invalid base64 character byte 0x{b:02X}"
                )));
            }
        };
        vals.push(v);
        // Check decoded size bound early to prevent DoS allocations.
        if (vals.len() / 4) * 3 > max_decoded_bytes + 3 {
            return Err(ForgeError::InvalidRequest(format!(
                "base64 image payload exceeds max raw byte cap ({max_decoded_bytes} B)"
            )));
        }
    }
    if vals.len() % 4 != 0 {
        return Err(ForgeError::InvalidRequest(
            "base64 payload length must be a multiple of 4".to_string(),
        ));
    }
    let mut out = Vec::with_capacity((vals.len() / 4) * 3);
    let chunks = vals.len() / 4;
    for (ci, chunk) in vals.chunks_exact(4).enumerate() {
        let is_last = ci + 1 == chunks;
        let b0 = (chunk[0] << 2) | (chunk[1] >> 4);
        let b1 = (chunk[1] << 4) | (chunk[2] >> 2);
        let b2 = (chunk[2] << 6) | chunk[3];
        out.push(b0);
        if !is_last || pad < 2 {
            out.push(b1);
        }
        if !is_last || pad < 1 {
            out.push(b2);
        }
    }
    if out.len() > max_decoded_bytes {
        return Err(ForgeError::InvalidRequest(format!(
            "decoded image size {} B exceeds cap {max_decoded_bytes} B",
            out.len()
        )));
    }
    Ok(out)
}

// ============================================================================
// EXIF Orientation Parser (JPEG APP1, Tags 1..=8) & Exact Transforms
// ============================================================================

/// Parse EXIF Orientation tag (`0x0112`, values `1..=8`) from JPEG `APP1` segment.
///
/// Returns `Ok(1)` when no EXIF segment or no orientation tag is present; fails closed on
/// malformed EXIF orientation values outside `1..=8`.
pub fn parse_jpeg_exif_orientation(bytes: &[u8]) -> Result<u16, ForgeError> {
    if bytes.len() < 4 || bytes[0] != 0xFF || bytes[1] != 0xD8 {
        return Err(ForgeError::InvalidRequest(
            "invalid JPEG SOI header while reading EXIF".to_string(),
        ));
    }
    let mut pos = 2usize;
    while pos + 4 <= bytes.len() {
        if bytes[pos] != 0xFF {
            break;
        }
        while pos < bytes.len() && bytes[pos] == 0xFF {
            pos += 1;
        }
        if pos >= bytes.len() {
            break;
        }
        let marker = bytes[pos];
        pos += 1;
        // Stop at SOS (0xDA) or EOI (0xD9).
        if marker == 0xDA || marker == 0xD9 {
            break;
        }
        // Standalone markers (RST0..7, TEM).
        if (0xD0..=0xD7).contains(&marker) || marker == 0x01 {
            continue;
        }
        if pos + 2 > bytes.len() {
            return Err(ForgeError::InvalidRequest(
                "truncated JPEG marker segment length".to_string(),
            ));
        }
        let seg_len = u16::from_be_bytes([bytes[pos], bytes[pos + 1]]) as usize;
        if seg_len < 2 || pos + seg_len > bytes.len() {
            return Err(ForgeError::InvalidRequest(
                "JPEG marker segment length out of bounds".to_string(),
            ));
        }
        let payload = &bytes[pos + 2..pos + seg_len];
        pos += seg_len;

        if marker == 0xE1 && payload.len() >= 14 && &payload[0..6] == b"Exif\0\0" {
            let tiff = &payload[6..];
            if let Some(orient) = parse_tiff_orientation(tiff)? {
                return Ok(orient);
            }
        }
    }
    Ok(1)
}

fn parse_tiff_orientation(tiff: &[u8]) -> Result<Option<u16>, ForgeError> {
    if tiff.len() < 8 {
        return Ok(None);
    }
    let little_endian = match &tiff[0..2] {
        b"II" => true,
        b"MM" => false,
        _ => return Ok(None),
    };
    let read_u16 = |off: usize| -> Option<u16> {
        let s = tiff.get(off..off + 2)?;
        Some(if little_endian {
            u16::from_le_bytes([s[0], s[1]])
        } else {
            u16::from_be_bytes([s[0], s[1]])
        })
    };
    let read_u32 = |off: usize| -> Option<u32> {
        let s = tiff.get(off..off + 4)?;
        Some(if little_endian {
            u32::from_le_bytes([s[0], s[1], s[2], s[3]])
        } else {
            u32::from_be_bytes([s[0], s[1], s[2], s[3]])
        })
    };

    if read_u16(2) != Some(42) {
        return Ok(None);
    }
    let ifd0_off = match read_u32(4) {
        Some(o) => o as usize,
        None => return Ok(None),
    };
    let entry_count = match read_u16(ifd0_off) {
        Some(c) => c as usize,
        None => return Ok(None),
    };
    let entries_start = ifd0_off + 2;
    for i in 0..entry_count {
        let base = entries_start + i * 12;
        if base + 12 > tiff.len() {
            break;
        }
        let tag = read_u16(base).unwrap_or(0);
        if tag == 0x0112 {
            let field_type = read_u16(base + 2).unwrap_or(0);
            let count = read_u32(base + 4).unwrap_or(0);
            if count != 1 {
                return Ok(None);
            }
            // `#1151`: accept both TIFF SHORT (3) and TIFF LONG (4) EXIF orientation tags,
            // and ignore out-of-range values (defaulting to orientation 1).
            let orient_u32 = match field_type {
                3 => u32::from(read_u16(base + 8).unwrap_or(0)),
                4 => read_u32(base + 8).unwrap_or(0),
                _ => return Ok(None),
            };
            if !(1..=8).contains(&orient_u32) {
                return Ok(None);
            }
            return Ok(Some(orient_u32 as u16));
        }
    }
    Ok(None)
}

/// Apply an exact pixel-preserving EXIF orientation transform (`1..=8`) to an [`RgbImage`].
pub fn apply_exif_orientation(img: RgbImage, orientation: u16) -> Result<RgbImage, ForgeError> {
    let w = img.width as usize;
    let h = img.height as usize;
    match orientation {
        1 => Ok(img),
        2 => {
            // Mirror horizontal: dst(x, y) = src(W - 1 - x, y)
            let mut out = vec![0u8; img.rgb.len()];
            for y in 0..h {
                for x in 0..w {
                    let src = (y * w + (w - 1 - x)) * 3;
                    let dst = (y * w + x) * 3;
                    out[dst..dst + 3].copy_from_slice(&img.rgb[src..src + 3]);
                }
            }
            RgbImage::new(img.width, img.height, out)
        }
        3 => {
            // Rotate 180 deg: dst(x, y) = src(W - 1 - x, H - 1 - y)
            let mut out = vec![0u8; img.rgb.len()];
            for y in 0..h {
                for x in 0..w {
                    let src = ((h - 1 - y) * w + (w - 1 - x)) * 3;
                    let dst = (y * w + x) * 3;
                    out[dst..dst + 3].copy_from_slice(&img.rgb[src..src + 3]);
                }
            }
            RgbImage::new(img.width, img.height, out)
        }
        4 => {
            // Mirror vertical: dst(x, y) = src(x, H - 1 - y)
            let mut out = vec![0u8; img.rgb.len()];
            for y in 0..h {
                for x in 0..w {
                    let src = ((h - 1 - y) * w + x) * 3;
                    let dst = (y * w + x) * 3;
                    out[dst..dst + 3].copy_from_slice(&img.rgb[src..src + 3]);
                }
            }
            RgbImage::new(img.width, img.height, out)
        }
        5 => {
            // Transpose (mirror H + rotate 270 CW): new dims H x W, dst(dx, dy) = src(dy, dx)
            let mut out = vec![0u8; img.rgb.len()];
            let nw = h;
            for sy in 0..h {
                for sx in 0..w {
                    let dx = sy;
                    let dy = sx;
                    let src = (sy * w + sx) * 3;
                    let dst = (dy * nw + dx) * 3;
                    out[dst..dst + 3].copy_from_slice(&img.rgb[src..src + 3]);
                }
            }
            RgbImage::new(img.height, img.width, out)
        }
        6 => {
            // Rotate 90 deg CW: new dims H x W, src(sx, sy) -> dst(H - 1 - sy, sx)
            let mut out = vec![0u8; img.rgb.len()];
            let nw = h;
            for sy in 0..h {
                for sx in 0..w {
                    let dx = h - 1 - sy;
                    let dy = sx;
                    let src = (sy * w + sx) * 3;
                    let dst = (dy * nw + dx) * 3;
                    out[dst..dst + 3].copy_from_slice(&img.rgb[src..src + 3]);
                }
            }
            RgbImage::new(img.height, img.width, out)
        }
        7 => {
            // Transverse (mirror H + rotate 90 CW): new dims H x W, src(sx, sy) -> dst(H - 1 - sy, W - 1 - sx)
            let mut out = vec![0u8; img.rgb.len()];
            let nw = h;
            for sy in 0..h {
                for sx in 0..w {
                    let dx = h - 1 - sy;
                    let dy = w - 1 - sx;
                    let src = (sy * w + sx) * 3;
                    let dst = (dy * nw + dx) * 3;
                    out[dst..dst + 3].copy_from_slice(&img.rgb[src..src + 3]);
                }
            }
            RgbImage::new(img.height, img.width, out)
        }
        8 => {
            // Rotate 270 deg CW (90 deg CCW): new dims H x W, src(sx, sy) -> dst(sy, W - 1 - sx)
            let mut out = vec![0u8; img.rgb.len()];
            let nw = h;
            for sy in 0..h {
                for sx in 0..w {
                    let dx = sy;
                    let dy = w - 1 - sx;
                    let src = (sy * w + sx) * 3;
                    let dst = (dy * nw + dx) * 3;
                    out[dst..dst + 3].copy_from_slice(&img.rgb[src..src + 3]);
                }
            }
            RgbImage::new(img.height, img.width, out)
        }
        other => Err(ForgeError::InvalidRequest(format!(
            "unsupported EXIF orientation {other} (expected 1..=8)"
        ))),
    }
}

// ============================================================================
// Unified Auto-Detecting Multi-Format Image Decoder
// ============================================================================

fn build_image_limits() -> image::Limits {
    let mut limits = image::Limits::default();
    limits.max_image_width = Some(MAX_IMAGE_DIMENSION);
    limits.max_image_height = Some(MAX_IMAGE_DIMENSION);
    limits.max_alloc = Some(MAX_DECODE_ALLOC_BYTES);
    limits
}

fn image_orientation_to_exif(o: image::metadata::Orientation) -> u16 {
    use image::metadata::Orientation;
    match o {
        Orientation::NoTransforms => 1,
        Orientation::FlipHorizontal => 2,
        Orientation::Rotate180 => 3,
        Orientation::FlipVertical => 4,
        Orientation::Rotate90FlipH => 5,
        Orientation::Rotate90 => 6,
        Orientation::Rotate270FlipH => 7,
        Orientation::Rotate270 => 8,
    }
}

/// Convert a decoded [`image::DynamicImage`] to opaque 8-bit sRGB, compositing any alpha
/// channel cleanly over a white `(255, 255, 255)` background.
fn dynamic_image_to_rgb_over_white(img: &image::DynamicImage) -> Result<RgbImage, ForgeError> {
    let width = img.width();
    let height = img.height();
    validate_dimensions(width, height)?;
    if img.color().has_alpha() {
        let rgba = img.to_rgba8();
        let mut rgb = Vec::with_capacity((width as usize) * (height as usize) * 3);
        for px in rgba.pixels() {
            let a = u16::from(px[3]);
            if a == 255 {
                rgb.push(px[0]);
                rgb.push(px[1]);
                rgb.push(px[2]);
            } else {
                let inv_a = 255u16 - a;
                rgb.push(((u16::from(px[0]) * a + 255u16 * inv_a + 127) / 255) as u8);
                rgb.push(((u16::from(px[1]) * a + 255u16 * inv_a + 127) / 255) as u8);
                rgb.push(((u16::from(px[2]) * a + 255u16 * inv_a + 127) / 255) as u8);
            }
        }
        RgbImage::new(width, height, rgb)
    } else {
        RgbImage::new(width, height, img.to_rgb8().into_raw())
    }
}

/// Returns true if `bytes` is an ISO-BMFF container carrying HEIC, HEIF, or AVIF image data.
fn is_isobmff_heif_or_avif(bytes: &[u8]) -> bool {
    if bytes.len() < 12 || &bytes[4..8] != b"ftyp" {
        return false;
    }
    let box_size = u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize;
    let end = if box_size >= 12 {
        box_size.min(bytes.len()).min(128)
    } else {
        bytes.len().min(64)
    };
    let is_brand = |b: &[u8]| {
        matches!(
            b,
            b"heic"
                | b"heix"
                | b"hevc"
                | b"hevx"
                | b"heim"
                | b"heis"
                | b"mif1"
                | b"msf1"
                | b"avif"
                | b"avis"
        )
    };
    if is_brand(&bytes[8..12]) {
        return true;
    }
    // Compatible brands start at offset 16 (after 4B major_brand + 4B minor_version).
    let mut pos = 16;
    while pos + 4 <= end {
        if is_brand(&bytes[pos..pos + 4]) {
            return true;
        }
        pos += 4;
    }
    false
}

fn open_image_decoder(
    bytes: &[u8],
    format: image::ImageFormat,
) -> Result<(impl image::ImageDecoder + '_, u32, u32, u16), ForgeError> {
    use image::ImageDecoder;
    use std::io::Cursor;

    let mut reader = image::ImageReader::with_format(Cursor::new(bytes), format);
    reader.limits(build_image_limits());
    let mut decoder = reader
        .into_decoder()
        .map_err(|e| ForgeError::InvalidRequest(format!("image decode header failed: {e}")))?;
    let (w, h) = decoder.dimensions();
    validate_dimensions(w, h)?;
    let orientation = if format == image::ImageFormat::Jpeg {
        parse_jpeg_exif_orientation(bytes)?
    } else {
        decoder
            .orientation()
            .map(image_orientation_to_exif)
            .unwrap_or(1)
    };
    Ok((decoder, w, h, orientation))
}

fn decode_with_image_format(
    bytes: &[u8],
    format: image::ImageFormat,
) -> Result<RgbImage, ForgeError> {
    let (decoder, _w, _h, orientation) = open_image_decoder(bytes, format)?;
    let dyn_img = image::DynamicImage::from_decoder(decoder)
        .map_err(|e| ForgeError::InvalidRequest(format!("image decode failed: {e}")))?;
    let rgb = dynamic_image_to_rgb_over_white(&dyn_img)?;
    apply_exif_orientation(rgb, orientation)
}

/// Probe post-EXIF `(width, height)` directly from image headers without allocating pixel buffers.
fn probe_image_dimensions(bytes: &[u8]) -> Result<(u32, u32), ForgeError> {
    if bytes.is_empty() || bytes.len() > MAX_RAW_IMAGE_BYTES {
        return Err(ForgeError::InvalidRequest(format!(
            "image byte length {} outside (0, {MAX_RAW_IMAGE_BYTES}]",
            bytes.len()
        )));
    }
    if is_isobmff_heif_or_avif(bytes) {
        let (w, h, orientation) = probe_heif_or_avif_dimensions(bytes)?;
        validate_dimensions(w, h)?;
        return Ok(if matches!(orientation, 5..=8) {
            (h, w)
        } else {
            (w, h)
        });
    }
    let format = image::guess_format(bytes).map_err(|_| {
        ForgeError::InvalidRequest(
            "unrecognized or unsupported image format (expected JPEG, PNG, WebP, GIF, BMP, TIFF, ICO, QOI, PNM, HEIC/HEIF, or AVIF)".to_string(),
        )
    })?;
    let (_decoder, w, h, orientation) = open_image_decoder(bytes, format)?;
    Ok(if matches!(orientation, 5..=8) {
        (h, w)
    } else {
        (w, h)
    })
}

/// Auto-detect and decode JPEG (baseline & progressive + EXIF), PNG, WebP, GIF, BMP, TIFF,
/// ICO, QOI, PNM, or (on macOS) HEIC/HEIF/AVIF bytes into an opaque 8-bit sRGB [`RgbImage`].
pub fn decode_image_bytes(bytes: &[u8]) -> Result<RgbImage, ForgeError> {
    if bytes.is_empty() || bytes.len() > MAX_RAW_IMAGE_BYTES {
        return Err(ForgeError::InvalidRequest(format!(
            "image byte length {} outside (0, {MAX_RAW_IMAGE_BYTES}]",
            bytes.len()
        )));
    }
    if is_isobmff_heif_or_avif(bytes) {
        return decode_heif_or_avif(bytes);
    }
    let format = image::guess_format(bytes).map_err(|_| {
        ForgeError::InvalidRequest(
            "unrecognized or unsupported image format (expected JPEG, PNG, WebP, GIF, BMP, TIFF, ICO, QOI, PNM, HEIC/HEIF, or AVIF)".to_string(),
        )
    })?;
    decode_with_image_format(bytes, format)
}

/// Decode BMP image bytes into an opaque 8-bit sRGB [`RgbImage`].
pub fn decode_bmp(bytes: &[u8]) -> Result<RgbImage, ForgeError> {
    if bytes.len() < 26 || &bytes[0..2] != b"BM" {
        return Err(ForgeError::InvalidRequest("invalid BMP header".to_string()));
    }
    decode_with_image_format(bytes, image::ImageFormat::Bmp)
}

/// Decode PNG image bytes into an opaque 8-bit sRGB [`RgbImage`].
pub fn decode_png(bytes: &[u8]) -> Result<RgbImage, ForgeError> {
    if bytes.len() < 8 || &bytes[0..8] != b"\x89PNG\r\n\x1a\n" {
        return Err(ForgeError::InvalidRequest("invalid PNG signature".to_string()));
    }
    decode_with_image_format(bytes, image::ImageFormat::Png)
}

/// Decode JPEG (baseline or progressive) image bytes with EXIF orientation applied.
pub fn decode_jpeg(bytes: &[u8]) -> Result<RgbImage, ForgeError> {
    if bytes.len() < 4 || bytes[0] != 0xFF || bytes[1] != 0xD8 {
        return Err(ForgeError::InvalidRequest("invalid JPEG SOI marker".to_string()));
    }
    decode_with_image_format(bytes, image::ImageFormat::Jpeg)
}

#[cfg(target_os = "macos")]
mod macos_imageio {
    use std::ffi::c_void;
    use std::ptr;

    use super::{apply_exif_orientation, validate_dimensions, RgbImage};
    use crate::error::ForgeError;

    type CFTypeRef = *const c_void;
    type CFDataRef = *const c_void;
    type CFDictionaryRef = *const c_void;
    type CFNumberRef = *const c_void;
    type CFStringRef = *const c_void;
    type CFAllocatorRef = *const c_void;
    type CGImageSourceRef = *const c_void;
    type CGImageRef = *const c_void;
    type CGColorSpaceRef = *const c_void;
    type CGContextRef = *const c_void;

    const K_CF_NUMBER_SINT64_TYPE: i32 = 4;
    // kCGImageAlphaPremultipliedLast (1) | kCGBitmapByteOrder32Big (4 << 12)
    const K_CG_BITMAP_RGBA_PREMUL_LAST: u32 = 1 | (4 << 12);

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct CGPoint {
        x: f64,
        y: f64,
    }
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct CGSize {
        width: f64,
        height: f64,
    }
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct CGRect {
        origin: CGPoint,
        size: CGSize,
    }

    #[link(name = "CoreFoundation", kind = "framework")]
    unsafe extern "C" {
        fn CFDataCreate(allocator: CFAllocatorRef, bytes: *const u8, length: isize) -> CFDataRef;
        fn CFDictionaryGetValue(dict: CFDictionaryRef, key: *const c_void) -> *const c_void;
        fn CFNumberGetValue(number: CFNumberRef, the_type: i32, value_ptr: *mut c_void) -> bool;
        fn CFRelease(cf: CFTypeRef);
    }

    #[link(name = "ImageIO", kind = "framework")]
    unsafe extern "C" {
        static kCGImagePropertyPixelWidth: CFStringRef;
        static kCGImagePropertyPixelHeight: CFStringRef;
        static kCGImagePropertyOrientation: CFStringRef;
        fn CGImageSourceCreateWithData(
            data: CFDataRef,
            options: CFDictionaryRef,
        ) -> CGImageSourceRef;
        fn CGImageSourceCopyPropertiesAtIndex(
            isrc: CGImageSourceRef,
            index: usize,
            options: CFDictionaryRef,
        ) -> CFDictionaryRef;
        fn CGImageSourceCreateImageAtIndex(
            isrc: CGImageSourceRef,
            index: usize,
            options: CFDictionaryRef,
        ) -> CGImageRef;
    }

    #[link(name = "CoreGraphics", kind = "framework")]
    unsafe extern "C" {
        fn CGColorSpaceCreateDeviceRGB() -> CGColorSpaceRef;
        fn CGColorSpaceRelease(space: CGColorSpaceRef);
        fn CGImageGetWidth(image: CGImageRef) -> usize;
        fn CGImageGetHeight(image: CGImageRef) -> usize;
        fn CGBitmapContextCreate(
            data: *mut c_void,
            width: usize,
            height: usize,
            bits_per_component: usize,
            bytes_per_row: usize,
            space: CGColorSpaceRef,
            bitmap_info: u32,
        ) -> CGContextRef;
        fn CGContextDrawImage(c: CGContextRef, rect: CGRect, image: CGImageRef);
        fn CGContextRelease(c: CGContextRef);
        fn CGImageRelease(image: CGImageRef);
    }

    struct CfGuard(CFTypeRef);
    impl Drop for CfGuard {
        fn drop(&mut self) {
            if !self.0.is_null() {
                unsafe { CFRelease(self.0) };
            }
        }
    }

    struct CgImageGuard(CGImageRef);
    impl Drop for CgImageGuard {
        fn drop(&mut self) {
            if !self.0.is_null() {
                unsafe { CGImageRelease(self.0) };
            }
        }
    }

    struct CgColorSpaceGuard(CGColorSpaceRef);
    impl Drop for CgColorSpaceGuard {
        fn drop(&mut self) {
            if !self.0.is_null() {
                unsafe { CGColorSpaceRelease(self.0) };
            }
        }
    }

    struct CgContextGuard(CGContextRef);
    impl Drop for CgContextGuard {
        fn drop(&mut self) {
            if !self.0.is_null() {
                unsafe { CGContextRelease(self.0) };
            }
        }
    }

    fn dict_get_i64(dict: CFDictionaryRef, key: CFStringRef) -> Option<i64> {
        let val = unsafe { CFDictionaryGetValue(dict, key.cast()) };
        if val.is_null() {
            return None;
        }
        let mut out: i64 = 0;
        let ok = unsafe {
            CFNumberGetValue(
                val.cast(),
                K_CF_NUMBER_SINT64_TYPE,
                (&mut out as *mut i64).cast(),
            )
        };
        if ok { Some(out) } else { None }
    }

    fn open_source_and_props(bytes: &[u8]) -> Result<(CfGuard, CfGuard, u32, u32, u16), ForgeError> {
        let cf_data = unsafe { CFDataCreate(ptr::null(), bytes.as_ptr(), bytes.len() as isize) };
        if cf_data.is_null() {
            return Err(ForgeError::InvalidRequest(
                "failed to wrap image bytes for ImageIO".to_string(),
            ));
        }
        let _data_guard = CfGuard(cf_data);

        let src = unsafe { CGImageSourceCreateWithData(cf_data, ptr::null()) };
        if src.is_null() {
            return Err(ForgeError::InvalidRequest(
                "ImageIO failed to parse HEIF/HEIC/AVIF container".to_string(),
            ));
        }
        let src_guard = CfGuard(src);

        let props = unsafe { CGImageSourceCopyPropertiesAtIndex(src, 0, ptr::null()) };
        if props.is_null() {
            return Err(ForgeError::InvalidRequest(
                "ImageIO failed to read HEIF/HEIC/AVIF image properties".to_string(),
            ));
        }
        let props_guard = CfGuard(props);

        let w_i64 = dict_get_i64(props, unsafe { kCGImagePropertyPixelWidth }).ok_or_else(|| {
            ForgeError::InvalidRequest("HEIF/HEIC/AVIF image missing pixel width".to_string())
        })?;
        let h_i64 =
            dict_get_i64(props, unsafe { kCGImagePropertyPixelHeight }).ok_or_else(|| {
                ForgeError::InvalidRequest("HEIF/HEIC/AVIF image missing pixel height".to_string())
            })?;
        if w_i64 <= 0 || h_i64 <= 0 || w_i64 > i64::from(u32::MAX) || h_i64 > i64::from(u32::MAX) {
            return Err(ForgeError::InvalidRequest(format!(
                "invalid HEIF/HEIC/AVIF image dimensions {w_i64}x{h_i64}"
            )));
        }
        let w = w_i64 as u32;
        let h = h_i64 as u32;
        validate_dimensions(w, h)?;

        let orientation = dict_get_i64(props, unsafe { kCGImagePropertyOrientation })
            .and_then(|v| if (1..=8).contains(&v) { Some(v as u16) } else { None })
            .unwrap_or(1);

        Ok((src_guard, props_guard, w, h, orientation))
    }

    pub(super) fn probe_dimensions(bytes: &[u8]) -> Result<(u32, u32, u16), ForgeError> {
        let (_src, _props, w, h, orientation) = open_source_and_props(bytes)?;
        Ok((w, h, orientation))
    }

    pub(super) fn decode(bytes: &[u8]) -> Result<RgbImage, ForgeError> {
        let (src_guard, _props, prop_w, prop_h, orientation) = open_source_and_props(bytes)?;

        // Container header dimensions were already validated BEFORE decoding pixels.
        let cg_img = unsafe { CGImageSourceCreateImageAtIndex(src_guard.0, 0, ptr::null()) };
        if cg_img.is_null() {
            return Err(ForgeError::InvalidRequest(
                "ImageIO failed to decode HEIF/HEIC/AVIF frame".to_string(),
            ));
        }
        let img_guard = CgImageGuard(cg_img);

        // Size the RGBA render target from the actual decoded CGImage dimensions (re-validated
        // against DoS bounds) rather than trusting container metadata alone.
        let width = unsafe { CGImageGetWidth(img_guard.0) };
        let height = unsafe { CGImageGetHeight(img_guard.0) };
        let w = u32::try_from(width).map_err(|_| {
            ForgeError::InvalidRequest(format!(
                "decoded HEIF/HEIC/AVIF width {width} exceeds u32::MAX"
            ))
        })?;
        let h = u32::try_from(height).map_err(|_| {
            ForgeError::InvalidRequest(format!(
                "decoded HEIF/HEIC/AVIF height {height} exceeds u32::MAX"
            ))
        })?;
        validate_dimensions(w, h)?;
        let effective_orientation = if matches!(orientation, 5..=8)
            && prop_w != prop_h
            && w == prop_h
            && h == prop_w
        {
            1
        } else {
            orientation
        };

        let color_space = unsafe { CGColorSpaceCreateDeviceRGB() };
        if color_space.is_null() {
            return Err(ForgeError::InvalidRequest(
                "CoreGraphics failed to create RGB color space".to_string(),
            ));
        }
        let cs_guard = CgColorSpaceGuard(color_space);

        let bytes_per_row = width
            .checked_mul(4)
            .ok_or_else(|| ForgeError::InvalidRequest("image row stride overflow".to_string()))?;
        let rgba_len = bytes_per_row
            .checked_mul(height)
            .ok_or_else(|| ForgeError::InvalidRequest("image buffer size overflow".to_string()))?;
        // Pre-fill with opaque white so transparent HEIF/AVIF pixels composite onto white.
        let mut rgba = vec![255u8; rgba_len];

        let ctx = unsafe {
            CGBitmapContextCreate(
                rgba.as_mut_ptr().cast(),
                width,
                height,
                8,
                bytes_per_row,
                cs_guard.0,
                K_CG_BITMAP_RGBA_PREMUL_LAST,
            )
        };
        if ctx.is_null() {
            return Err(ForgeError::InvalidRequest(
                "CoreGraphics failed to create RGBA bitmap context".to_string(),
            ));
        }
        let ctx_guard = CgContextGuard(ctx);

        let rect = CGRect {
            origin: CGPoint { x: 0.0, y: 0.0 },
            size: CGSize {
                width: f64::from(w),
                height: f64::from(h),
            },
        };
        unsafe { CGContextDrawImage(ctx_guard.0, rect, img_guard.0) };
        drop(ctx_guard);

        let mut rgb = Vec::with_capacity(width * height * 3);
        for px in rgba.chunks_exact(4) {
            rgb.push(px[0]);
            rgb.push(px[1]);
            rgb.push(px[2]);
        }
        let raw_img = RgbImage::new(w, h, rgb)?;
        apply_exif_orientation(raw_img, effective_orientation)
    }
}

#[cfg(target_os = "macos")]
fn probe_heif_or_avif_dimensions(bytes: &[u8]) -> Result<(u32, u32, u16), ForgeError> {
    macos_imageio::probe_dimensions(bytes)
}

#[cfg(not(target_os = "macos"))]
fn probe_heif_or_avif_dimensions(_bytes: &[u8]) -> Result<(u32, u32, u16), ForgeError> {
    Err(ForgeError::InvalidRequest(
        "HEIF/HEIC/AVIF image decoding requires macOS ImageIO".to_string(),
    ))
}

#[cfg(target_os = "macos")]
fn decode_heif_or_avif(bytes: &[u8]) -> Result<RgbImage, ForgeError> {
    macos_imageio::decode(bytes)
}

#[cfg(not(target_os = "macos"))]
fn decode_heif_or_avif(_bytes: &[u8]) -> Result<RgbImage, ForgeError> {
    Err(ForgeError::InvalidRequest(
        "HEIF/HEIC/AVIF image decoding requires macOS ImageIO".to_string(),
    ))
}

#[inline]
fn clamp_u8(v: f64) -> u8 {
    v.round().clamp(0.0, 255.0) as u8
}

// ============================================================================
// Bilinear RGB Resize & Contract-Driven Patch Packing
// ============================================================================

/// Exact bilinear RGB resize.
pub fn resize_rgb_bilinear(img: &RgbImage, dst_w: u32, dst_h: u32) -> Result<RgbImage, ForgeError> {
    validate_dimensions(dst_w, dst_h)?;
    if img.width == dst_w && img.height == dst_h {
        return Ok(img.clone());
    }
    let sw = img.width as usize;
    let sh = img.height as usize;
    let dw = dst_w as usize;
    let dh = dst_h as usize;
    let mut out = vec![0u8; dw * dh * 3];

    let scale_x = (sw as f64) / (dw as f64);
    let scale_y = (sh as f64) / (dh as f64);

    for dy in 0..dh {
        let fy = ((dy as f64 + 0.5) * scale_y - 0.5).clamp(0.0, (sh - 1) as f64);
        let y0 = fy.floor() as usize;
        let y1 = (y0 + 1).min(sh - 1);
        let wy = fy - (y0 as f64);
        for dx in 0..dw {
            let fx = ((dx as f64 + 0.5) * scale_x - 0.5).clamp(0.0, (sw - 1) as f64);
            let x0 = fx.floor() as usize;
            let x1 = (x0 + 1).min(sw - 1);
            let wx = fx - (x0 as f64);

            let p00 = (y0 * sw + x0) * 3;
            let p01 = (y0 * sw + x1) * 3;
            let p10 = (y1 * sw + x0) * 3;
            let p11 = (y1 * sw + x1) * 3;
            let dst = (dy * dw + dx) * 3;
            for c in 0..3 {
                let top = f64::from(img.rgb[p00 + c]) * (1.0 - wx)
                    + f64::from(img.rgb[p01 + c]) * wx;
                let bot = f64::from(img.rgb[p10 + c]) * (1.0 - wx)
                    + f64::from(img.rgb[p11 + c]) * wx;
                let v = top * (1.0 - wy) + bot * wy;
                out[dst + c] = clamp_u8(v);
            }
        }
    }
    RgbImage::new(dst_w, dst_h, out)
}

/// Select the target `(grid_h, grid_w)` patch dimensions respecting `max_patches`
/// and `ImagePreprocessorKind` / `ImageLayoutKind`.
fn compute_patch_grid_dims_for_budget(
    width: u32,
    height: u32,
    max_patches: u64,
    preprocessor: ImagePreprocessorKind,
    layout: ImageLayoutKind,
    patch_size: u32,
) -> Result<(u32, u32), ForgeError> {
    let merge_mult: u32 = if matches!(preprocessor, ImagePreprocessorKind::PatchMerge)
        || matches!(layout, ImageLayoutKind::MergedSpatial2x2)
    {
        2
    } else {
        1
    };
    let min_grid_patches = u64::from(merge_mult) * u64::from(merge_mult);
    if max_patches < min_grid_patches {
        return Err(ForgeError::InvalidRequest(format!(
            "patch budget {max_patches} is smaller than minimum {merge_mult}x{merge_mult} grid ({min_grid_patches} patches)"
        )));
    }

    let (mut gh, mut gw) = match preprocessor {
        ImagePreprocessorKind::StandardRgbResize => {
            // Square grid whose patch count fits `max_patches` (closest square <= max_patches).
            let side = ((max_patches as f64).sqrt().floor() as u32).max(merge_mult);
            let aligned = (side / merge_mult).max(1) * merge_mult;
            (aligned, aligned)
        }
        ImagePreprocessorKind::DynamicPatchGrid
        | ImagePreprocessorKind::PatchMerge
        | ImagePreprocessorKind::RowMajorGrid
        | ImagePreprocessorKind::PaddedGrid => {
            let nat_h = height.div_ceil(patch_size).max(merge_mult);
            let nat_w = width.div_ceil(patch_size).max(merge_mult);
            let mut h_p = nat_h.div_ceil(merge_mult) * merge_mult;
            let mut w_p = nat_w.div_ceil(merge_mult) * merge_mult;
            if u64::from(h_p) * u64::from(w_p) > max_patches {
                let scale = ((max_patches as f64) / ((h_p as f64) * (w_p as f64))).sqrt();
                h_p = (((h_p as f64 * scale).floor() as u32) / merge_mult).max(1) * merge_mult;
                w_p = (((w_p as f64 * scale).floor() as u32) / merge_mult).max(1) * merge_mult;
                while u64::from(h_p) * u64::from(w_p) > max_patches {
                    if h_p >= w_p && h_p > merge_mult {
                        h_p -= merge_mult;
                    } else if w_p > merge_mult {
                        w_p -= merge_mult;
                    } else {
                        break;
                    }
                }
            }
            (h_p, w_p)
        }
        ImagePreprocessorKind::Unspecified => {
            return Err(ForgeError::InvalidRequest(
                "ImagePreprocessorKind::Unspecified is rejected".to_string(),
            ));
        }
    };

    gh = gh.max(merge_mult);
    gw = gw.max(merge_mult);
    if u64::from(gh) * u64::from(gw) > max_patches {
        return Err(ForgeError::InvalidRequest(format!(
            "computed patch grid {gh}x{gw} exceeds max patch capacity {max_patches}"
        )));
    }
    Ok((gh, gw))
}

/// Decode, EXIF-orient, resize, and CPU-pack multimodal image URIs for `VALUE_SOURCE_IMAGE_TENSOR = 20`.
pub fn pack_image_data_uris(
    image_urls: &[String],
    capacity: &VisionCapacity,
    preprocessor: ImagePreprocessorKind,
    layout: ImageLayoutKind,
) -> Result<PackedVisionInput, ForgeError> {
    if image_urls.is_empty() {
        return Ok(PackedVisionInput {
            image_count: 0,
            patch_counts: Vec::new(),
            grid_thw: Vec::new(),
            packed_bytes: Vec::new(),
        });
    }
    if !capacity.is_vision_enabled() {
        return Err(ForgeError::InvalidRequest(
            "this model core does not accept image inputs (vision.max_images == 0)".to_string(),
        ));
    }
    if (image_urls.len() as u64) > capacity.max_images {
        return Err(ForgeError::InvalidRequest(format!(
            "request supplied {} images, exceeding max_images={}",
            image_urls.len(),
            capacity.max_images
        )));
    }
    if preprocessor == ImagePreprocessorKind::Unspecified
        || layout == ImageLayoutKind::Unspecified
    {
        return Err(ForgeError::InvalidRequest(
            "vision contract missing image_preprocessor or image_layout".to_string(),
        ));
    }

    let mut raw_images = Vec::with_capacity(image_urls.len());
    for url in image_urls {
        let (_mime, raw) = parse_image_data_uri(url)?;
        raw_images.push(raw);
    }
    let patch_size = if capacity.patch_size > 0 {
        capacity.patch_size
    } else {
        DEFAULT_PATCH_SIZE
    };
    pack_raw_images(&raw_images, capacity, preprocessor, layout, patch_size)
}

/// Expand single-token image placeholders (`capacity.image_token_id`) into the exact merged
/// vision feature token sequence for each packed image, optionally appending
/// `capacity.image_newline_token_id` at the end of every 2x2-merged spatial row.
pub fn expand_vision_placeholder_tokens(
    tokens: &[u32],
    packed: &PackedVisionInput,
    capacity: &VisionCapacity,
) -> Result<Vec<u32>, ForgeError> {
    Ok(expand_vision_placeholder_tokens_with_cuts(tokens, &[], packed, capacity)?.0)
}

/// Expand vision placeholder tokens and remap every [`MessageCut::token_offset`] so
/// prefix-cache message boundaries remain aligned after expansion.
pub fn expand_vision_placeholder_tokens_with_cuts(
    tokens: &[u32],
    cuts: &[MessageCut],
    packed: &PackedVisionInput,
    capacity: &VisionCapacity,
) -> Result<(Vec<u32>, Vec<MessageCut>), ForgeError> {
    if capacity.image_token_id == 0 || packed.image_count == 0 {
        return Ok((tokens.to_vec(), cuts.to_vec()));
    }
    let img_tok = capacity.image_token_id;
    let nl_tok = capacity.image_newline_token_id;
    let end_tok = capacity.image_end_token_id;
    let ppf = (capacity.patches_per_feature as usize).max(1);
    let image_limit = packed
        .image_count
        .min(packed.grid_thw.len())
        .min(packed.patch_counts.len());

    let mut out = Vec::with_capacity(tokens.len());
    let mut pos_map = if cuts.is_empty() {
        Vec::new()
    } else {
        Vec::with_capacity(tokens.len() + 1)
    };
    let mut img_idx = 0usize;

    for &tok in tokens {
        if !cuts.is_empty() {
            pos_map.push(out.len());
        }
        if tok == img_tok && img_idx < image_limit {
            let [t, gh, gw] = packed.grid_thw[img_idx];
            if (nl_tok > 0 || end_tok > 0) && ppf == 4 {
                if gh % 2 != 0 || gw % 2 != 0 {
                    return Err(ForgeError::Contract(format!(
                        "vision image {img_idx} grid_thw=[{t}, {gh}, {gw}] must have even height and width for 2x2 patch merge with newline tokens"
                    )));
                }
                let frames = (t as usize).max(1);
                let rows = (gh as usize) / 2;
                let cols = (gw as usize) / 2;
                for f in 0..frames {
                    for r in 0..rows {
                        for _ in 0..cols {
                            out.push(img_tok);
                        }
                        let is_last = (f + 1 == frames) && (r + 1 == rows);
                        if is_last && end_tok > 0 {
                            out.push(end_tok);
                        } else if nl_tok > 0 {
                            out.push(nl_tok);
                        }
                    }
                }
            } else {
                let feat_count = packed.patch_counts[img_idx] / ppf;
                for _ in 0..feat_count {
                    out.push(img_tok);
                }
                if end_tok > 0 {
                    out.push(end_tok);
                }
            }
            img_idx += 1;
        } else {
            out.push(tok);
        }
    }
    if !cuts.is_empty() {
        pos_map.push(out.len());
    }

    let adjusted_cuts = if cuts.is_empty() {
        Vec::new()
    } else {
        cuts.iter()
            .map(|c| MessageCut {
                token_offset: pos_map[c.token_offset.min(tokens.len())],
                role: c.role,
            })
            .collect()
    };

    Ok((out, adjusted_cuts))
}

/// Resize a single decoded image to `(gw * patch_size, gh * patch_size)` and append its
/// normalized `f32` patch bytes, patch count, and `[1, gh, gw]` geometry.
#[allow(clippy::too_many_arguments)]
fn pack_resized_image(
    img: &RgbImage,
    gh: u32,
    gw: u32,
    patch_size: u32,
    merge_2x2: bool,
    packed_bytes: &mut Vec<u8>,
    patch_counts: &mut Vec<usize>,
    grid_thw: &mut Vec<[u32; 3]>,
) -> Result<(), ForgeError> {
    let resized = resize_rgb_bilinear(img, gw * patch_size, gh * patch_size)?;
    let ps = patch_size as usize;
    let rw = resized.width as usize;

    let push_patch = |py: usize, px: usize, out: &mut Vec<u8>| {
        for dy in 0..ps {
            let y = py * ps + dy;
            for dx in 0..ps {
                let x = px * ps + dx;
                let idx = (y * rw + x) * 3;
                for c in 0..3 {
                    let norm = (f32::from(resized.rgb[idx + c]) / 255.0) * 2.0 - 1.0;
                    out.extend_from_slice(&norm.to_le_bytes());
                }
            }
        }
    };

    if merge_2x2 {
        // 2x2 spatial-merge block ordering: (2*by, 2*bx), (2*by, 2*bx+1), (2*by+1, 2*bx), (2*by+1, 2*bx+1)
        for by in 0..(gh as usize / 2) {
            for bx in 0..(gw as usize / 2) {
                push_patch(by * 2, bx * 2, packed_bytes);
                push_patch(by * 2, bx * 2 + 1, packed_bytes);
                push_patch(by * 2 + 1, bx * 2, packed_bytes);
                push_patch(by * 2 + 1, bx * 2 + 1, packed_bytes);
            }
        }
    } else {
        for py in 0..gh as usize {
            for px in 0..gw as usize {
                push_patch(py, px, packed_bytes);
            }
        }
    }

    patch_counts.push((gh as usize) * (gw as usize));
    grid_thw.push([1, gh, gw]);
    Ok(())
}

/// Decode raw JPEG/PNG/BMP image buffers, apply EXIF orientation, resize, and pack patches.
pub fn pack_raw_images(
    raw_images: &[Vec<u8>],
    capacity: &VisionCapacity,
    preprocessor: ImagePreprocessorKind,
    layout: ImageLayoutKind,
    patch_size: u32,
) -> Result<PackedVisionInput, ForgeError> {
    if raw_images.is_empty() {
        return Ok(PackedVisionInput {
            image_count: 0,
            patch_counts: Vec::new(),
            grid_thw: Vec::new(),
            packed_bytes: Vec::new(),
        });
    }
    if !capacity.is_vision_enabled() {
        return Err(ForgeError::InvalidRequest(
            "vision disabled in contract (max_images == 0)".to_string(),
        ));
    }
    if (raw_images.len() as u64) > capacity.max_images {
        return Err(ForgeError::InvalidRequest(format!(
            "image count {} exceeds max_images {}",
            raw_images.len(),
            capacity.max_images
        )));
    }
    if patch_size == 0 || patch_size > 64 {
        return Err(ForgeError::InvalidRequest(format!(
            "invalid patch_size {patch_size}"
        )));
    }

    let mut patch_counts = Vec::with_capacity(raw_images.len());
    let mut grid_thw = Vec::with_capacity(raw_images.len());
    let mut packed_bytes = Vec::new();
    let merge_2x2 = matches!(preprocessor, ImagePreprocessorKind::PatchMerge)
        || matches!(layout, ImageLayoutKind::MergedSpatial2x2);
    let max_per_image_cap = *capacity.patch_capacities.last().ok_or_else(|| {
        ForgeError::InvalidRequest("vision contract has empty patch_capacities".to_string())
    })?;
    let ppf = capacity.patches_per_feature;
    if ppf == 0 {
        return Err(ForgeError::InvalidRequest(
            "vision contract patches_per_feature must be > 0".to_string(),
        ));
    }
    // Option B multi-image micro-batching separates per-image resolution capacity
    // (`patch_capacities.last()`, e.g. 4096) from total per-request patch capacity
    // (`features_per_request * patches_per_feature`, e.g. 16384 * 4 = 65536).
    // Legacy contracts with `features_per_request == 0` fall back to `max_per_image_cap`.
    let max_total_patches = if capacity.features_per_request > 0 {
        capacity.features_per_request.saturating_mul(ppf)
    } else {
        max_per_image_cap
    };
    let max_single_image_patches = max_per_image_cap.min(max_total_patches);

    if raw_images.len() == 1 {
        // Single-image fast path: single-pass decode -> resize -> pack.
        let img = decode_image_bytes(&raw_images[0])?;
        let (gh, gw) = compute_patch_grid_dims_for_budget(
            img.width,
            img.height,
            max_single_image_patches,
            preprocessor,
            layout,
            patch_size,
        )?;
        let patches = u64::from(gh) * u64::from(gw);
        if patches % ppf != 0 {
            return Err(ForgeError::InvalidRequest(format!(
                "computed patch grid {gh}x{gw} ({patches} patches) is not divisible by patches_per_feature ({ppf})"
            )));
        }
        pack_resized_image(
            &img,
            gh,
            gw,
            patch_size,
            merge_2x2,
            &mut packed_bytes,
            &mut patch_counts,
            &mut grid_thw,
        )?;
        return Ok(PackedVisionInput {
            image_count: 1,
            patch_counts,
            grid_thw,
            packed_bytes,
        });
    }

    // Multi-image pass 1: probe post-EXIF `(width, height)` from headers only (zero pixel
    // decode / allocation!) to plan each image's `(gh, gw)` before streaming pass 2.
    let mut image_dims = Vec::with_capacity(raw_images.len());
    let mut planned_grids = Vec::with_capacity(raw_images.len());
    let mut total_planned: u64 = 0;
    for raw in raw_images {
        let dims = probe_image_dimensions(raw)?;
        let (gh, gw) = compute_patch_grid_dims_for_budget(
            dims.0,
            dims.1,
            max_single_image_patches,
            preprocessor,
            layout,
            patch_size,
        )?;
        total_planned = total_planned
            .checked_add(u64::from(gh) * u64::from(gw))
            .ok_or_else(|| ForgeError::InvalidRequest("total patch count overflow".to_string()))?;
        image_dims.push(dims);
        planned_grids.push((gh, gw));
    }

    // When multiple images collectively exceed `max_total_patches`, water-fill the combined
    // request patch budget across all images: smaller images keep their natural patch grid
    // while larger images share the remaining budget so `sum(gh_i * gw_i) <= max_total_patches`
    // and every individual image stays within `max_single_image_patches`.
    if total_planned > max_total_patches {
        let merge_mult: u64 = if merge_2x2 { 2 } else { 1 };
        let min_per_image = (merge_mult * merge_mult).max(ppf);
        let n_images = raw_images.len() as u64;
        if n_images
            .checked_mul(min_per_image)
            .is_none_or(|need| need > max_total_patches)
        {
            return Err(ForgeError::InvalidRequest(format!(
                "multi-image request ({n_images} images, {total_planned} planned patches) requires at least {} patches (min {min_per_image}/image), exceeding max patch capacity {max_total_patches}",
                n_images.saturating_mul(min_per_image)
            )));
        }

        let mut order: Vec<usize> = (0..raw_images.len()).collect();
        order.sort_by_key(|&i| u64::from(planned_grids[i].0) * u64::from(planned_grids[i].1));

        let mut rem_budget = max_total_patches;
        let mut rem_count = n_images;
        let mut replanned_total: u64 = 0;
        for idx in order {
            let share = rem_budget / rem_count;
            let (cur_gh, cur_gw) = planned_grids[idx];
            let nat_patches = u64::from(cur_gh) * u64::from(cur_gw);
            let (gh, gw) = if nat_patches <= share {
                (cur_gh, cur_gw)
            } else {
                let (w, h) = image_dims[idx];
                compute_patch_grid_dims_for_budget(w, h, share, preprocessor, layout, patch_size)?
            };
            let patches = u64::from(gh) * u64::from(gw);
            if patches % ppf != 0 {
                return Err(ForgeError::InvalidRequest(format!(
                    "rescaled image {idx} patch grid {gh}x{gw} ({patches} patches) is not divisible by patches_per_feature ({ppf})"
                )));
            }
            rem_budget = rem_budget.checked_sub(patches).ok_or_else(|| {
                ForgeError::InvalidRequest(format!(
                    "rescaled multi-image total patches exceeds max patch capacity ({max_total_patches})"
                ))
            })?;
            rem_count -= 1;
            replanned_total = replanned_total.checked_add(patches).ok_or_else(|| {
                ForgeError::InvalidRequest("rescaled total patch count overflow".to_string())
            })?;
            planned_grids[idx] = (gh, gw);
        }
        if replanned_total > max_total_patches {
            return Err(ForgeError::InvalidRequest(format!(
                "rescaled multi-image total patches ({replanned_total}) exceeds max patch capacity ({max_total_patches})"
            )));
        }
    } else {
        for (idx, &(gh, gw)) in planned_grids.iter().enumerate() {
            let patches = u64::from(gh) * u64::from(gw);
            if patches % ppf != 0 {
                return Err(ForgeError::InvalidRequest(format!(
                    "image {idx} patch grid {gh}x{gw} ({patches} patches) is not divisible by patches_per_feature ({ppf})"
                )));
            }
        }
    }

    // Multi-image pass 2: stream decode -> resize -> pack one image at a time.
    for (raw, (gh, gw)) in raw_images.iter().zip(planned_grids.into_iter()) {
        let img = decode_image_bytes(raw)?;
        pack_resized_image(
            &img,
            gh,
            gw,
            patch_size,
            merge_2x2,
            &mut packed_bytes,
            &mut patch_counts,
            &mut grid_thw,
        )?;
    }

    Ok(PackedVisionInput {
        image_count: raw_images.len(),
        patch_counts,
        grid_thw,
        packed_bytes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a minimal valid uncompressed 24-bit BMP image for unit tests.
    fn encode_test_bmp(img: &RgbImage) -> Vec<u8> {
        let w = img.width as usize;
        let h = img.height as usize;
        let row_stride = (w * 3 + 3) & !3;
        let pixel_bytes = row_stride * h;
        let file_size = 54 + pixel_bytes;
        let mut out = vec![0u8; file_size];
        out[0..2].copy_from_slice(b"BM");
        out[2..6].copy_from_slice(&(file_size as u32).to_le_bytes());
        out[10..14].copy_from_slice(&54u32.to_le_bytes());
        out[14..18].copy_from_slice(&40u32.to_le_bytes());
        out[18..22].copy_from_slice(&(img.width as i32).to_le_bytes());
        out[22..26].copy_from_slice(&(img.height as i32).to_le_bytes()); // bottom-up
        out[26..28].copy_from_slice(&1u16.to_le_bytes());
        out[28..30].copy_from_slice(&24u16.to_le_bytes());
        for y in 0..h {
            let dst_row = h - 1 - y;
            for x in 0..w {
                let s = (y * w + x) * 3;
                let d = 54 + dst_row * row_stride + x * 3;
                out[d] = img.rgb[s + 2];
                out[d + 1] = img.rgb[s + 1];
                out[d + 2] = img.rgb[s];
            }
        }
        out
    }

    /// Build a minimal valid PNG (8-bit RGB, filter 0/1, stored zlib block) for unit tests.
    fn encode_test_png(img: &RgbImage) -> Vec<u8> {
        let w = img.width as usize;
        let h = img.height as usize;
        let mut scanlines = Vec::with_capacity(h * (1 + w * 3));
        for y in 0..h {
            // Exercise PNG Sub filter (type 1) on odd rows and None (type 0) on even rows!
            if y % 2 == 0 {
                scanlines.push(0u8);
                scanlines.extend_from_slice(&img.rgb[y * w * 3..(y + 1) * w * 3]);
            } else {
                scanlines.push(1u8);
                let row = &img.rgb[y * w * 3..(y + 1) * w * 3];
                for i in 0..row.len() {
                    let left = if i >= 3 { row[i - 3] } else { 0 };
                    scanlines.push(row[i].wrapping_sub(left));
                }
            }
        }
        // Wrap in RFC 1950 zlib (stored DEFLATE block).
        fn adler32(data: &[u8]) -> u32 {
            let (mut s1, mut s2) = (1u32, 0u32);
            for &b in data {
                s1 = (s1 + u32::from(b)) % 65521;
                s2 = (s2 + s1) % 65521;
            }
            (s2 << 16) | s1
        }
        let mut zlib = Vec::new();
        zlib.push(0x78);
        zlib.push(0x01);
        zlib.push(0x01); // BFINAL=1, BTYPE=00
        let len = scanlines.len() as u16;
        zlib.extend_from_slice(&len.to_le_bytes());
        zlib.extend_from_slice(&(!len).to_le_bytes());
        zlib.extend_from_slice(&scanlines);
        zlib.extend_from_slice(&adler32(&scanlines).to_be_bytes());

        let mut out = Vec::new();
        out.extend_from_slice(b"\x89PNG\r\n\x1a\n");
        fn crc32_ieee(tag: &[u8; 4], body: &[u8]) -> u32 {
            let mut crc = 0xFFFF_FFFFu32;
            for &b in tag.iter().chain(body.iter()) {
                crc ^= u32::from(b);
                for _ in 0..8 {
                    let mask = (crc & 1).wrapping_neg();
                    crc = (crc >> 1) ^ (0xEDB8_8320u32 & mask);
                }
            }
            !crc
        }
        let push_chunk = |out: &mut Vec<u8>, tag: &[u8; 4], body: &[u8]| {
            out.extend_from_slice(&(body.len() as u32).to_be_bytes());
            out.extend_from_slice(tag);
            out.extend_from_slice(body);
            out.extend_from_slice(&crc32_ieee(tag, body).to_be_bytes());
        };
        let mut ihdr = [0u8; 13];
        ihdr[0..4].copy_from_slice(&img.width.to_be_bytes());
        ihdr[4..8].copy_from_slice(&img.height.to_be_bytes());
        ihdr[8] = 8;
        ihdr[9] = 2; // RGB
        push_chunk(&mut out, b"IHDR", &ihdr);
        push_chunk(&mut out, b"IDAT", &zlib);
        push_chunk(&mut out, b"IEND", &[]);
        out
    }

    /// Build a minimal valid spec-compliant 16x8 JPEG where left 8x8 has bright value ~240
    /// and right 8x8 has dark value ~20, carrying an exact APP1 EXIF orientation segment.
    fn encode_test_jpeg_with_exif(orientation: u16, little_endian: bool) -> Vec<u8> {
        use std::io::Cursor;

        let mut rgb = Vec::with_capacity(16 * 8 * 3);
        for _y in 0..8 {
            for x in 0..16 {
                let v = if x < 8 { 240u8 } else { 20u8 };
                rgb.extend_from_slice(&[v, v, v]);
            }
        }
        let dyn_img =
            image::DynamicImage::ImageRgb8(image::RgbImage::from_raw(16, 8, rgb).unwrap());
        let mut jpeg_buf = Cursor::new(Vec::new());
        dyn_img
            .write_to(&mut jpeg_buf, image::ImageFormat::Jpeg)
            .expect("encode test JPEG");
        let jpeg = jpeg_buf.into_inner();
        assert_eq!(&jpeg[0..2], &[0xFF, 0xD8]);

        // Build exact APP1 EXIF segment (II little-endian or MM big-endian) and splice after SOI.
        let mut tiff = Vec::new();
        if little_endian {
            tiff.extend_from_slice(b"II");
            tiff.extend_from_slice(&42u16.to_le_bytes());
            tiff.extend_from_slice(&8u32.to_le_bytes()); // IFD0 offset
            tiff.extend_from_slice(&1u16.to_le_bytes()); // 1 entry
            tiff.extend_from_slice(&0x0112u16.to_le_bytes()); // Orientation tag
            tiff.extend_from_slice(&3u16.to_le_bytes()); // SHORT
            tiff.extend_from_slice(&1u32.to_le_bytes()); // count = 1
            tiff.extend_from_slice(&orientation.to_le_bytes());
            tiff.extend_from_slice(&0u16.to_le_bytes());
            tiff.extend_from_slice(&0u32.to_le_bytes()); // next IFD = 0
        } else {
            tiff.extend_from_slice(b"MM");
            tiff.extend_from_slice(&42u16.to_be_bytes());
            tiff.extend_from_slice(&8u32.to_be_bytes());
            tiff.extend_from_slice(&1u16.to_be_bytes());
            tiff.extend_from_slice(&0x0112u16.to_be_bytes());
            tiff.extend_from_slice(&3u16.to_be_bytes());
            tiff.extend_from_slice(&1u32.to_be_bytes());
            tiff.extend_from_slice(&orientation.to_be_bytes());
            tiff.extend_from_slice(&0u16.to_be_bytes());
            tiff.extend_from_slice(&0u32.to_be_bytes());
        }
        let mut app1 = b"Exif\0\0".to_vec();
        app1.extend_from_slice(&tiff);

        let mut out = Vec::with_capacity(jpeg.len() + app1.len() + 4);
        out.extend_from_slice(&[0xFF, 0xD8, 0xFF, 0xE1]);
        out.extend_from_slice(&((app1.len() + 2) as u16).to_be_bytes());
        out.extend_from_slice(&app1);
        out.extend_from_slice(&jpeg[2..]);
        out
    }

    fn encode_base64(bytes: &[u8]) -> String {
        const TABLE: &[u8; 64] =
            b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
        for chunk in bytes.chunks(3) {
            let b0 = chunk[0];
            let b1 = if chunk.len() > 1 { chunk[1] } else { 0 };
            let b2 = if chunk.len() > 2 { chunk[2] } else { 0 };
            out.push(TABLE[(b0 >> 2) as usize] as char);
            out.push(TABLE[(((b0 & 0x03) << 4) | (b1 >> 4)) as usize] as char);
            if chunk.len() > 1 {
                out.push(TABLE[(((b1 & 0x0F) << 2) | (b2 >> 6)) as usize] as char);
            } else {
                out.push('=');
            }
            if chunk.len() > 2 {
                out.push(TABLE[(b2 & 0x3F) as usize] as char);
            } else {
                out.push('=');
            }
        }
        out
    }

    #[test]
    fn exif_orientations_1_3_6_8_pixel_exact_transforms() {
        // 3x2 image with unique RGB values at every coordinate (x, y):
        //   (0,0)=A  (1,0)=B  (2,0)=C
        //   (0,1)=D  (1,1)=E  (2,1)=F
        let a = [10, 0, 0];
        let b = [20, 0, 0];
        let c = [30, 0, 0];
        let d = [40, 0, 0];
        let e = [50, 0, 0];
        let f = [60, 0, 0];
        let mut rgb = Vec::new();
        for p in [a, b, c, d, e, f] {
            rgb.extend_from_slice(&p);
        }
        let img = RgbImage::new(3, 2, rgb).unwrap();

        // Orientation 1: identity (3x2)
        let o1 = apply_exif_orientation(img.clone(), 1).unwrap();
        assert_eq!((o1.width, o1.height), (3, 2));
        assert_eq!(o1.pixel(0, 0), a);
        assert_eq!(o1.pixel(2, 1), f);

        // Orientation 3: 180 deg rotation (3x2):
        //   F E D
        //   C B A
        let o3 = apply_exif_orientation(img.clone(), 3).unwrap();
        assert_eq!((o3.width, o3.height), (3, 2));
        assert_eq!(o3.pixel(0, 0), f);
        assert_eq!(o3.pixel(1, 0), e);
        assert_eq!(o3.pixel(2, 0), d);
        assert_eq!(o3.pixel(0, 1), c);
        assert_eq!(o3.pixel(1, 1), b);
        assert_eq!(o3.pixel(2, 1), a);

        // Orientation 6: 90 deg CW (2x3):
        //   D A
        //   E B
        //   F C
        let o6 = apply_exif_orientation(img.clone(), 6).unwrap();
        assert_eq!((o6.width, o6.height), (2, 3));
        assert_eq!(o6.pixel(0, 0), d);
        assert_eq!(o6.pixel(1, 0), a);
        assert_eq!(o6.pixel(0, 1), e);
        assert_eq!(o6.pixel(1, 1), b);
        assert_eq!(o6.pixel(0, 2), f);
        assert_eq!(o6.pixel(1, 2), c);

        // Orientation 8: 270 deg CW / 90 deg CCW (2x3):
        //   C F
        //   B E
        //   A D
        let o8 = apply_exif_orientation(img, 8).unwrap();
        assert_eq!((o8.width, o8.height), (2, 3));
        assert_eq!(o8.pixel(0, 0), c);
        assert_eq!(o8.pixel(1, 0), f);
        assert_eq!(o8.pixel(0, 1), b);
        assert_eq!(o8.pixel(1, 1), e);
        assert_eq!(o8.pixel(0, 2), a);
        assert_eq!(o8.pixel(1, 2), d);
    }

    #[test]
    fn jpeg_app1_exif_decode_honors_orientations_1_3_6_8_both_endiannesses() {
        // Raw 16x8 JPEG has bright (~240) on left 8x8 and dark (~20) on right 8x8.
        for little_endian in [true, false] {
            // Orientation 1: 16x8, bright at (2,2), dark at (12,2)
            let j1 = encode_test_jpeg_with_exif(1, little_endian);
            assert_eq!(parse_jpeg_exif_orientation(&j1).unwrap(), 1);
            let i1 = decode_image_bytes(&j1).unwrap();
            assert_eq!((i1.width, i1.height), (16, 8));
            assert!(i1.pixel(2, 2)[0] > 200);
            assert!(i1.pixel(12, 2)[0] < 50);

            // Orientation 3 (180 deg): 16x8, dark at (2,2), bright at (12,2)
            let j3 = encode_test_jpeg_with_exif(3, little_endian);
            assert_eq!(parse_jpeg_exif_orientation(&j3).unwrap(), 3);
            let i3 = decode_image_bytes(&j3).unwrap();
            assert_eq!((i3.width, i3.height), (16, 8));
            assert!(i3.pixel(2, 2)[0] < 50);
            assert!(i3.pixel(12, 2)[0] > 200);

            // Orientation 6 (90 CW): 8x16, bright at top (2,2), dark at bottom (2,12)
            let j6 = encode_test_jpeg_with_exif(6, little_endian);
            assert_eq!(parse_jpeg_exif_orientation(&j6).unwrap(), 6);
            let i6 = decode_image_bytes(&j6).unwrap();
            assert_eq!((i6.width, i6.height), (8, 16));
            assert!(i6.pixel(2, 2)[0] > 200);
            assert!(i6.pixel(2, 12)[0] < 50);

            // Orientation 8 (270 CW): 8x16, dark at top (2,2), bright at bottom (2,12)
            let j8 = encode_test_jpeg_with_exif(8, little_endian);
            assert_eq!(parse_jpeg_exif_orientation(&j8).unwrap(), 8);
            let i8 = decode_image_bytes(&j8).unwrap();
            assert_eq!((i8.width, i8.height), (8, 16));
            assert!(i8.pixel(2, 2)[0] < 50);
            assert!(i8.pixel(2, 12)[0] > 200);
        }
    }

    #[test]
    fn png_bmp_decode_patch_packing_and_fail_closed_dos_caps() {
        let mut rgb = Vec::with_capacity(28 * 28 * 3);
        for y in 0..28u32 {
            for x in 0..28u32 {
                rgb.push((x * 9) as u8);
                rgb.push((y * 9) as u8);
                rgb.push(((x + y) * 4) as u8);
            }
        }
        let img = RgbImage::new(28, 28, rgb).unwrap();
        let png = encode_test_png(&img);
        let bmp = encode_test_bmp(&img);

        assert_eq!(decode_image_bytes(&png).unwrap(), img);
        assert_eq!(decode_image_bytes(&bmp).unwrap(), img);

        let png_uri = format!("data:image/png;base64,{}", encode_base64(&png));
        let bmp_uri = format!("data:image/bmp;base64,{}", encode_base64(&bmp));

        let cap = VisionCapacity {
            feature_slots: 16,
            features_per_request: 8,
            max_images: 2,
            patches_per_feature: 4,
            patch_capacities: vec![4, 16],
            patch_size: 0,
            image_token_id: 0,
            image_newline_token_id: 0,
            image_end_token_id: 0,
        };

        // DynamicPatchGrid + PatchMerge packing of 28x28 (2x2 patches of 14x14 = 4 patches)
        for prep in [
            ImagePreprocessorKind::StandardRgbResize,
            ImagePreprocessorKind::DynamicPatchGrid,
            ImagePreprocessorKind::PatchMerge,
        ] {
            let packed = pack_image_data_uris(
                &[png_uri.clone(), bmp_uri.clone()],
                &cap,
                prep,
                ImageLayoutKind::MergedSpatial2x2,
            )
            .expect("pack valid images");
            assert_eq!(packed.image_count, 2);
            let total_patches: usize = packed.patch_counts.iter().sum();
            assert_eq!(
                packed.packed_bytes.len(),
                total_patches * 14 * 14 * 3 * 4,
                "f32 patch byte count must match exact geometry"
            );
        }

        // Fail-closed: exceeding max_images rejected.
        assert!(
            pack_image_data_uris(
                &[png_uri.clone(), bmp_uri.clone(), png_uri.clone()],
                &cap,
                ImagePreprocessorKind::DynamicPatchGrid,
                ImageLayoutKind::PatchFlatNhwc,
            )
            .is_err()
        );

        // Fail-closed: text-only contract rejects images.
        assert!(
            pack_image_data_uris(
                &[png_uri],
                &VisionCapacity::text_only(),
                ImagePreprocessorKind::StandardRgbResize,
                ImageLayoutKind::PatchFlatNhwc,
            )
            .is_err()
        );

        // Fail-closed: malformed data URI, corrupt PNG, oversized dimensions.
        assert!(parse_image_data_uri("https://example.com/cat.jpg").is_err());
        assert!(parse_image_data_uri("data:image/png;base64,!!!not-base64!!!").is_err());
        assert!(decode_image_bytes(b"not an image").is_err());
        assert!(decode_image_bytes(b"\x89PNG\r\n\x1a\ntruncated").is_err());
        assert!(validate_dimensions(MAX_IMAGE_DIMENSION + 1, 16).is_err());
        assert!(validate_dimensions(4097, 4097).is_err());

        // `#1151`: out-of-range EXIF orientation (9) is ignored (defaults to orientation 1).
        let oor_exif_jpeg = encode_test_jpeg_with_exif(9, true);
        assert_eq!(parse_jpeg_exif_orientation(&oor_exif_jpeg).unwrap(), 1);
        assert!(decode_image_bytes(&oor_exif_jpeg).is_ok());

        // `#1151`: LONG (type=4) EXIF orientation tag is accepted!
        let mut long_exif_jpeg = encode_test_jpeg_with_exif(6, true);
        // Patch tag 0x0112 field_type from SHORT (3) to LONG (4) and 32-bit value 6.
        let pos = long_exif_jpeg
            .windows(4)
            .position(|w| w == [0x12, 0x01, 0x03, 0x00])
            .expect("find orientation tag");
        long_exif_jpeg[pos + 2] = 4; // LONG
        long_exif_jpeg[pos + 8..pos + 12].copy_from_slice(&6u32.to_le_bytes());
        assert_eq!(parse_jpeg_exif_orientation(&long_exif_jpeg).unwrap(), 6);
        let rot6 = decode_image_bytes(&long_exif_jpeg).unwrap();
        assert_eq!((rot6.width, rot6.height), (8, 16));

        // `#1289`: RFC 2397 case-insensitive scheme/MIME, `;charset=...`, `image/jpg`, line-wrapped base64.
        let b64_wrapped = format!("{}\r\n{}", &encode_base64(&png)[..8], &encode_base64(&png)[8..]);
        let rfc_uri = format!("DATA:IMAGE/JPG;CHARSET=UTF-8;BASE64,{b64_wrapped}");
        let (mime, decoded_bytes) = parse_image_data_uri(&rfc_uri).expect("RFC 2397 data URI");
        assert_eq!(mime, "image/jpeg");
        assert_eq!(decoded_bytes, png);
    }

    #[test]
    fn patch_size_16_packing_and_placeholder_token_expansion_with_and_without_newlines() {
        use superalloy_temper::RetentionRole;

        // 96x64 image (W=96, H=64) with patch_size=16 => gh=4, gw=6, patch_count=24.
        let mut rgb = Vec::with_capacity(96 * 64 * 3);
        for y in 0..64u32 {
            for x in 0..96u32 {
                rgb.push((x * 2) as u8);
                rgb.push((y * 3) as u8);
                rgb.push(((x + y) % 256) as u8);
            }
        }
        let img = RgbImage::new(96, 64, rgb).unwrap();
        let png = encode_test_png(&img);
        let uri = format!("data:image/png;base64,{}", encode_base64(&png));

        let cap_with_nl = VisionCapacity {
            feature_slots: 16,
            features_per_request: 16,
            max_images: 2,
            patches_per_feature: 4,
            patch_capacities: vec![16, 64],
            patch_size: 16,
            image_token_id: 10,
            image_newline_token_id: 12,
            image_end_token_id: 0,
        };

        let packed = pack_image_data_uris(
            &[uri.clone()],
            &cap_with_nl,
            ImagePreprocessorKind::PatchMerge,
            ImageLayoutKind::MergedSpatial2x2,
        )
        .expect("pack patch_size=16 image");
        assert_eq!(packed.image_count, 1);
        assert_eq!(packed.grid_thw, vec![[1, 4, 6]]);
        assert_eq!(packed.patch_counts, vec![24]);
        assert_eq!(
            packed.packed_bytes.len(),
            24 * 16 * 16 * 3 * 4,
            "patch_size=16 f32 byte count must match 24 * 16 * 16 * 3 * 4"
        );

        // 1. With image_newline_token_id=12 and ppf=4 (2x2 merge):
        //    gh/2 = 2 rows, each with gw/2 = 3 copies of image_token_id (10) + 1 newline (12).
        let prompt = vec![1, 2, 10, 3, 4];
        let cuts = vec![
            MessageCut {
                token_offset: 2,
                role: RetentionRole::Anchor,
            },
            MessageCut {
                token_offset: 3,
                role: RetentionRole::Message,
            },
            MessageCut {
                token_offset: 5,
                role: RetentionRole::Endpoint,
            },
        ];
        let (expanded_nl, cuts_nl) =
            expand_vision_placeholder_tokens_with_cuts(&prompt, &cuts, &packed, &cap_with_nl)
                .expect("even grid expansion");
        assert_eq!(
            expanded_nl,
            vec![1, 2, 10, 10, 10, 12, 10, 10, 10, 12, 3, 4]
        );
        assert_eq!(
            expand_vision_placeholder_tokens(&prompt, &packed, &cap_with_nl)
                .expect("even grid expansion"),
            expanded_nl
        );
        assert_eq!(cuts_nl[0].token_offset, 2);
        assert_eq!(cuts_nl[1].token_offset, 10);
        assert_eq!(cuts_nl[2].token_offset, 12);

        // 2. Without image_newline_token_id (0): emit patch_counts[k] / ppf = 24 / 4 = 6 copies of 10.
        let mut cap_no_nl = cap_with_nl.clone();
        cap_no_nl.image_newline_token_id = 0;
        let (expanded_flat, cuts_flat) =
            expand_vision_placeholder_tokens_with_cuts(&prompt, &cuts, &packed, &cap_no_nl)
                .expect("flat expansion");
        assert_eq!(expanded_flat, vec![1, 2, 10, 10, 10, 10, 10, 10, 3, 4]);
        assert_eq!(cuts_flat[0].token_offset, 2);
        assert_eq!(cuts_flat[1].token_offset, 8);
        assert_eq!(cuts_flat[2].token_offset, 10);

        // 3. When image_token_id == 0: returns tokens and cuts unchanged.
        let mut cap_disabled = cap_with_nl.clone();
        cap_disabled.image_token_id = 0;
        let (unchanged, unchanged_cuts) =
            expand_vision_placeholder_tokens_with_cuts(&prompt, &cuts, &packed, &cap_disabled)
                .expect("disabled expansion");
        assert_eq!(unchanged, prompt);
        assert_eq!(unchanged_cuts, cuts);

        // 4. Multi-image expansion with two different aspect ratios.
        let img2 = RgbImage::new(32, 32, vec![128u8; 32 * 32 * 3]).unwrap();
        let uri2 = format!("data:image/png;base64,{}", encode_base64(&encode_test_png(&img2)));
        let packed_two = pack_image_data_uris(
            &[uri, uri2],
            &cap_with_nl,
            ImagePreprocessorKind::PatchMerge,
            ImageLayoutKind::MergedSpatial2x2,
        )
        .expect("pack 2 images");
        assert_eq!(packed_two.grid_thw, vec![[1, 4, 6], [1, 2, 2]]);
        assert_eq!(packed_two.patch_counts, vec![24, 4]);
        let multi_prompt = vec![100, 10, 200, 10, 300];
        let multi_exp = expand_vision_placeholder_tokens(&multi_prompt, &packed_two, &cap_with_nl)
            .expect("multi-image expansion");
        assert_eq!(
            multi_exp,
            vec![100, 10, 10, 10, 12, 10, 10, 10, 12, 200, 10, 12, 300]
        );

        // 4b. With image_end_token_id=13: rows 0..rows-2 terminate with nl_tok (12),
        //     final row terminates with end_tok (13) (bracketed image layout).
        let mut cap_with_end = cap_with_nl.clone();
        cap_with_end.image_end_token_id = 13;
        let (expanded_end, cuts_end) =
            expand_vision_placeholder_tokens_with_cuts(&prompt, &cuts, &packed, &cap_with_end)
                .expect("bracketed expansion with end token");
        assert_eq!(
            expanded_end,
            vec![1, 2, 10, 10, 10, 12, 10, 10, 10, 13, 3, 4]
        );
        assert_eq!(cuts_end[0].token_offset, 2);
        assert_eq!(cuts_end[1].token_offset, 10);
        assert_eq!(cuts_end[2].token_offset, 12);

        let multi_exp_end =
            expand_vision_placeholder_tokens(&multi_prompt, &packed_two, &cap_with_end)
                .expect("multi-image bracketed expansion");
        assert_eq!(
            multi_exp_end,
            vec![100, 10, 10, 10, 12, 10, 10, 10, 13, 200, 10, 13, 300]
        );

        // 4c. Multi-image total-patch budget water-filling works for both multi-bucket and
        //     single-bucket contracts, keeping `sum(patches) <= max_patches` and every image
        //     aligned to `patches_per_feature`.
        let big_img = RgbImage::new(128, 128, vec![64u8; 128 * 128 * 3]).unwrap();
        let big_uri = format!(
            "data:image/png;base64,{}",
            encode_base64(&encode_test_png(&big_img))
        );
        let mut cap_multi_buckets = cap_with_end.clone();
        cap_multi_buckets.patch_capacities = vec![16, 32, 64];
        // 128x96 (6x8 = 48 patches each; 96 > 64) rescales cleanly into 32/image -> 4x6 = 24 patches each.
        let wide_big = RgbImage::new(128, 96, vec![64u8; 128 * 96 * 3]).unwrap();
        let wide_big_uri = format!(
            "data:image/png;base64,{}",
            encode_base64(&encode_test_png(&wide_big))
        );
        let packed_wide_pair = pack_image_data_uris(
            &[wide_big_uri.clone(), wide_big_uri],
            &cap_multi_buckets,
            ImagePreprocessorKind::PatchMerge,
            ImageLayoutKind::BracketedTokens,
        )
        .expect("pack 2 large images within combined budget");
        assert_eq!(packed_wide_pair.image_count, 2);
        assert!(
            packed_wide_pair.patch_counts.iter().all(|&p| p <= 32 && p % 4 == 0),
            "each image must fit its share <= 32 and be divisible by ppf=4: {:?}",
            packed_wide_pair.patch_counts
        );
        assert_eq!(packed_wide_pair.patch_counts, vec![24, 24]);
        let total_wide: usize = packed_wide_pair.patch_counts.iter().sum();
        assert!(
            total_wide <= 64,
            "multi-image total patches ({total_wide}) must fit within max_patches=64"
        );
        assert_eq!(
            packed_wide_pair.packed_bytes.len(),
            total_wide * 16 * 16 * 3 * 4
        );

        // Single-bucket contract (e.g. patch_capacities = [64]) also rescales 4 large images
        // cleanly into <= 64 combined patches (16 patches each) without requiring a per-image bucket.
        let mut cap_single_bucket = cap_with_end.clone();
        cap_single_bucket.max_images = 4;
        cap_single_bucket.patch_capacities = vec![64];
        let packed_four_single_bucket = pack_image_data_uris(
            &[
                big_uri.clone(),
                big_uri.clone(),
                big_uri.clone(),
                big_uri.clone(),
            ],
            &cap_single_bucket,
            ImagePreprocessorKind::PatchMerge,
            ImageLayoutKind::BracketedTokens,
        )
        .expect("pack 4 large images against single-bucket [64] contract");
        assert_eq!(packed_four_single_bucket.image_count, 4);
        assert_eq!(packed_four_single_bucket.patch_counts, vec![16, 16, 16, 16]);
        let total_four: usize = packed_four_single_bucket.patch_counts.iter().sum();
        assert!(total_four <= 64);

        // 4d. Mixed-size water-filling preserves small images at full natural resolution and gives
        //     all leftover budget to larger images (32x32=4 patches kept, 128x128 gets <= 60 -> 36).
        let small_img = RgbImage::new(32, 32, vec![128u8; 32 * 32 * 3]).unwrap();
        let small_uri = format!(
            "data:image/png;base64,{}",
            encode_base64(&encode_test_png(&small_img))
        );
        let packed_mixed = pack_image_data_uris(
            &[big_uri.clone(), small_uri],
            &cap_single_bucket,
            ImagePreprocessorKind::PatchMerge,
            ImageLayoutKind::BracketedTokens,
        )
        .expect("water-fill mixed small + large images");
        assert_eq!(packed_mixed.patch_counts[1], 4, "small image keeps full 2x2=4 patches");
        assert!(
            packed_mixed.patch_counts[0] >= 36 && packed_mixed.patch_counts[0] <= 60,
            "large image receives leftover budget instead of being crushed to 32: {:?}",
            packed_mixed.patch_counts
        );
        assert!(packed_mixed.patch_counts.iter().sum::<usize>() <= 64);

        // 4e. Multi-image fail-closed when `n * min_per_image > max_total_patches`.
        let mut cap_too_small = cap_with_end.clone();
        cap_too_small.feature_slots = 1;
        cap_too_small.features_per_request = 1;
        cap_too_small.patch_capacities = vec![4];
        let err = pack_image_data_uris(
            &[big_uri.clone(), big_uri],
            &cap_too_small,
            ImagePreprocessorKind::PatchMerge,
            ImageLayoutKind::BracketedTokens,
        )
        .expect_err("must fail closed when n * min_per_image exceeds max_patches");
        assert!(
            matches!(err, ForgeError::InvalidRequest(_)),
            "expected ForgeError::InvalidRequest, got {err:?}"
        );

        // 4f. Option B micro-batched contract: per-image cap (`patch_capacities.last() = 64`)
        //     stays separate from total-request budget (`features_per_request * ppf = 256`).
        let mut cap_microbatch = cap_with_end.clone();
        cap_microbatch.max_images = 64;
        cap_microbatch.feature_slots = 64;
        cap_microbatch.features_per_request = 64; // 64 * 4 = 256 total patches
        cap_microbatch.patch_capacities = vec![64]; // 64 max patches per individual image
        // 1 oversized 256x256 image (natural 16x16 = 256 patches) must still cap at 64/image!
        let huge_img = RgbImage::new(256, 256, vec![96u8; 256 * 256 * 3]).unwrap();
        let huge_uri = format!(
            "data:image/bmp;base64,{}",
            encode_base64(&encode_test_bmp(&huge_img))
        );
        let packed_one_huge = pack_image_data_uris(
            &[huge_uri.clone()],
            &cap_microbatch,
            ImagePreprocessorKind::PatchMerge,
            ImageLayoutKind::BracketedTokens,
        )
        .expect("single oversized image respects per-image cap");
        assert_eq!(packed_one_huge.patch_counts, vec![64]);

        // 4 oversized images each keep full 64 patches (sum = 256 <= features_per_request * 4).
        let packed_four_huge = pack_image_data_uris(
            &[
                huge_uri.clone(),
                huge_uri.clone(),
                huge_uri.clone(),
                huge_uri.clone(),
            ],
            &cap_microbatch,
            ImagePreprocessorKind::PatchMerge,
            ImageLayoutKind::BracketedTokens,
        )
        .expect("4 images pack up to features_per_request * ppf = 256 total patches");
        assert_eq!(packed_four_huge.patch_counts, vec![64, 64, 64, 64]);

        // 8 oversized images water-fill cleanly into <= 256 total patches (each <= 64 & aligned).
        let eight_huge: Vec<String> = (0..8).map(|_| huge_uri.clone()).collect();
        let packed_eight_huge = pack_image_data_uris(
            &eight_huge,
            &cap_microbatch,
            ImagePreprocessorKind::PatchMerge,
            ImageLayoutKind::BracketedTokens,
        )
        .expect("8 images water-fill into 256 total patches");
        assert_eq!(packed_eight_huge.image_count, 8);
        assert!(packed_eight_huge.patch_counts.iter().all(|&p| p <= 64 && p % 4 == 0));
        assert!(packed_eight_huge.patch_counts.iter().sum::<usize>() <= 256);

        // 5. Odd gh or odd gw with nl_tok > 0 and ppf == 4 must fail closed with ForgeError::Contract.
        for bad_grid in [[1, 3, 4], [1, 4, 5], [1, 3, 5]] {
            let bad_packed = PackedVisionInput {
                image_count: 1,
                patch_counts: vec![(bad_grid[1] * bad_grid[2]) as usize],
                grid_thw: vec![bad_grid],
                packed_bytes: Vec::new(),
            };
            assert!(
                matches!(
                    expand_vision_placeholder_tokens(&prompt, &bad_packed, &cap_with_nl),
                    Err(ForgeError::Contract(_))
                ),
                "expected ForgeError::Contract for odd grid_thw {bad_grid:?}"
            );
            assert!(
                matches!(
                    expand_vision_placeholder_tokens_with_cuts(
                        &prompt,
                        &cuts,
                        &bad_packed,
                        &cap_with_nl
                    ),
                    Err(ForgeError::Contract(_))
                ),
                "expected ForgeError::Contract for odd grid_thw {bad_grid:?} with cuts"
            );
        }
    }

    #[test]
    fn multi_format_webp_gif_tiff_ico_qoi_pnm_and_alpha_over_white_decoding() {
        use std::io::Cursor;

        // Build a 28x28 RGB image with deterministic distinct quadrants.
        let (w, h) = (28u32, 28u32);
        let mut rgb_raw = Vec::with_capacity((w * h * 3) as usize);
        for y in 0..h {
            for x in 0..w {
                let (r, g, b) = match (x < 14, y < 14) {
                    (true, true) => (220u8, 30u8, 40u8),
                    (false, true) => (30u8, 200u8, 60u8),
                    (true, false) => (40u8, 80u8, 230u8),
                    (false, false) => (240u8, 210u8, 30u8),
                };
                rgb_raw.extend_from_slice(&[r, g, b]);
            }
        }
        let expected = RgbImage::new(w, h, rgb_raw.clone()).unwrap();
        let dyn_rgb =
            image::DynamicImage::ImageRgb8(image::RgbImage::from_raw(w, h, rgb_raw).unwrap());

        let cap = VisionCapacity {
            feature_slots: 64,
            features_per_request: 64,
            max_images: 4,
            patches_per_feature: 4,
            patch_capacities: vec![4, 16, 64],
            patch_size: 14,
            image_token_id: 10,
            image_newline_token_id: 12,
            image_end_token_id: 13,
        };

        // 1. Round-trip lossless formats through data URI -> decode -> patch pack.
        for (mime, fmt, exact_pixels) in [
            ("image/webp", image::ImageFormat::WebP, true),
            ("image/tiff", image::ImageFormat::Tiff, true),
            ("image/tif", image::ImageFormat::Tiff, true),
            ("image/x-icon", image::ImageFormat::Ico, true),
            ("image/vnd.microsoft.icon", image::ImageFormat::Ico, true),
            ("image/qoi", image::ImageFormat::Qoi, true),
            ("image/x-portable-pixmap", image::ImageFormat::Pnm, true),
            ("image/gif", image::ImageFormat::Gif, false),
        ] {
            let mut buf = Cursor::new(Vec::new());
            let src_img = if fmt == image::ImageFormat::Ico {
                image::DynamicImage::ImageRgba8(dyn_rgb.to_rgba8())
            } else {
                dyn_rgb.clone()
            };
            src_img
                .write_to(&mut buf, fmt)
                .unwrap_or_else(|e| panic!("encode {mime} failed: {e}"));
            let encoded = buf.into_inner();
            let uri = format!("data:{mime};base64,{}", encode_base64(&encoded));

            let (norm_mime, raw) =
                parse_image_data_uri(&uri).unwrap_or_else(|e| panic!("parse {mime} failed: {e}"));
            assert!(!norm_mime.is_empty());
            let decoded =
                decode_image_bytes(&raw).unwrap_or_else(|e| panic!("decode {mime} failed: {e}"));
            assert_eq!((decoded.width, decoded.height), (w, h), "dims for {mime}");
            assert_eq!(probe_image_dimensions(&raw).unwrap(), (w, h));
            if exact_pixels {
                assert_eq!(decoded, expected, "pixel mismatch for {mime}");
            }

            let packed = pack_image_data_uris(
                &[uri],
                &cap,
                ImagePreprocessorKind::PatchMerge,
                ImageLayoutKind::BracketedTokens,
            )
            .unwrap_or_else(|e| panic!("pack {mime} failed: {e}"));
            assert_eq!(packed.image_count, 1);
            assert_eq!(packed.grid_thw, vec![[1, 2, 2]]);
            assert_eq!(packed.patch_counts, vec![4]);
        }

        // 2. RGBA alpha compositing over white (WebP + PNG):
        //    (0,0,0,0) -> (255,255,255), (255,0,0,128) -> (255,127,127), (10,20,30,255) -> (10,20,30).
        let rgba_pixels: Vec<u8> = vec![
            0, 0, 0, 0, // fully transparent black -> white
            255, 0, 0, 128, // ~50% red -> light red over white
            10, 20, 30, 255, // opaque
            0, 255, 0, 0, // fully transparent green -> white
        ];
        let dyn_rgba = image::DynamicImage::ImageRgba8(
            image::RgbaImage::from_raw(2, 2, rgba_pixels).unwrap(),
        );
        for fmt in [image::ImageFormat::WebP, image::ImageFormat::Png] {
            let mut buf = Cursor::new(Vec::new());
            dyn_rgba.write_to(&mut buf, fmt).unwrap();
            let dec = decode_image_bytes(&buf.into_inner()).unwrap();
            assert_eq!(dec.pixel(0, 0), [255, 255, 255]);
            assert_eq!(dec.pixel(1, 0), [255, 127, 127]);
            assert_eq!(dec.pixel(0, 1), [10, 20, 30]);
            assert_eq!(dec.pixel(1, 1), [255, 255, 255]);
        }

        // 3. Fail-closed on unsupported/unsafe MIME types (e.g. SVG) and corrupt WebP/HEIC payloads.
        assert!(parse_image_data_uri("data:image/svg+xml;base64,PHN2Zz48L3N2Zz4=").is_err());
        assert!(decode_image_bytes(b"RIFF\x00\x00\x00\x00WEBPtruncated").is_err());
        assert!(is_isobmff_heif_or_avif(b"\x00\x00\x00\x18ftypheic\x00\x00\x00\x00mif1heic"));
        assert!(is_isobmff_heif_or_avif(b"\x00\x00\x00\x1cftypavif\x00\x00\x00\x00avifmif1"));
        assert!(!is_isobmff_heif_or_avif(b"\x00\x00\x00\x14ftypmp42\x00\x00\x00\x00mp42"));
        assert!(decode_image_bytes(b"\x00\x00\x00\x18ftypheic\x00\x00\x00\x00mif1heic").is_err());

        // 4. HEIC / HEIF / AVIF data URI MIME acceptance check.
        for mime in ["image/heic", "image/heif", "image/avif"] {
            let uri = format!("data:{mime};base64,AAAA");
            let (parsed_mime, _) = parse_image_data_uri(&uri).expect("accept modern MIME");
            assert_eq!(parsed_mime, mime);
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn macos_imageio_decodes_real_heic_roundtrip() {
        use std::io::Cursor;

        // Encode a 28x28 PNG, convert to real HEIC via macOS built-in `sips`, and decode via ImageIO.
        let mut rgb = Vec::with_capacity(28 * 28 * 3);
        for y in 0..28u32 {
            for x in 0..28u32 {
                rgb.extend_from_slice(if x < 14 { &[230, 20, 20] } else { &[20, 40, 230] });
                let _ = y;
            }
        }
        let dyn_rgb =
            image::DynamicImage::ImageRgb8(image::RgbImage::from_raw(28, 28, rgb).unwrap());
        let mut png_buf = Cursor::new(Vec::new());
        dyn_rgb.write_to(&mut png_buf, image::ImageFormat::Png).unwrap();

        let tmp_dir = std::env::temp_dir().join(format!(
            "superalloy_heic_test_{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&tmp_dir).unwrap();
        let png_path = tmp_dir.join("in.png");
        let heic_path = tmp_dir.join("out.heic");
        std::fs::write(&png_path, png_buf.into_inner()).unwrap();

        let status = std::process::Command::new("/usr/bin/sips")
            .args([
                "-s",
                "format",
                "heic",
                png_path.to_str().unwrap(),
                "--out",
                heic_path.to_str().unwrap(),
            ])
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            .expect("invoke macOS sips");
        assert!(status.success(), "sips heic conversion failed");

        let heic_bytes = std::fs::read(&heic_path).unwrap();
        let _ = std::fs::remove_dir_all(&tmp_dir);

        assert!(is_isobmff_heif_or_avif(&heic_bytes));
        assert_eq!(probe_image_dimensions(&heic_bytes).unwrap(), (28, 28));
        let decoded = decode_image_bytes(&heic_bytes).expect("decode real HEIC via ImageIO");
        assert_eq!((decoded.width, decoded.height), (28, 28));
        // Left half should remain strongly red; right half strongly blue after lossy HEIC compression.
        let left = decoded.pixel(6, 14);
        let right = decoded.pixel(22, 14);
        assert!(left[0] > 180 && left[2] < 80, "expected red left pixel, got {left:?}");
        assert!(right[2] > 180 && right[0] < 80, "expected blue right pixel, got {right:?}");
    }
}
