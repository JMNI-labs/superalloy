//! Hardware E2E test for native macOS `AVAssetWriter` H.264 + AAC MP4 muxing (`superalloy-quench`).

use std::f32::consts::TAU;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use superalloy_quench::media::{
    read_image_rgb8, read_mp4_rgb8_audio, write_image_rgb8, write_mp4_h264_aac, ImageRgb8,
    Mp4MuxConfig,
};
use superalloy_quench::QuenchError;

fn make_temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "superalloy_e2e_media_mux_{tag}_{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn generate_gradient_rgb8(num_frames: usize, width: usize, height: usize) -> Vec<u8> {
    let mut rgb = Vec::with_capacity(num_frames * width * height * 3);
    for f in 0..num_frames {
        let phase = (f * 10) as u8;
        for y in 0..height {
            let g = ((y * 255) / height.max(1)) as u8;
            for x in 0..width {
                let r = (((x * 255) / width.max(1)) as u8).wrapping_add(phase);
                let b = ((x ^ y).wrapping_add(f * 7) & 0xFF) as u8;
                rgb.push(r);
                rgb.push(g);
                rgb.push(b);
            }
        }
    }
    rgb
}

fn generate_stereo_sine_pcm(num_samples: usize, sample_rate: u32, freq_hz: f32) -> Vec<f32> {
    let mut pcm = Vec::with_capacity(num_samples * 2);
    let sr = sample_rate as f32;
    for i in 0..num_samples {
        let t = (i as f32) / sr;
        let sample = 0.25 * (TAU * freq_hz * t).sin();
        pcm.push(sample);
        pcm.push(sample);
    }
    pcm
}

fn find_ffprobe() -> Option<PathBuf> {
    for candidate in [
        Path::new("ffprobe"),
        Path::new("/opt/homebrew/bin/ffprobe"),
        Path::new("/usr/local/bin/ffprobe"),
    ] {
        if let Ok(out) = Command::new(candidate).arg("-version").output()
            && out.status.success()
        {
            return Some(candidate.to_path_buf());
        }
    }
    None
}

#[test]
fn e2e_avassetwriter_h264_aac_mp4_mux_and_verify() {
    let tmp = make_temp_dir("h264_aac");
    let out_mp4 = tmp.join("synthetic_av.mp4");

    const WIDTH: u32 = 160;
    const HEIGHT: u32 = 96;
    const NUM_FRAMES: usize = 25;
    const FPS: f64 = 25.0;
    const SAMPLE_RATE: u32 = 44_100;

    let rgb = generate_gradient_rgb8(NUM_FRAMES, WIDTH as usize, HEIGHT as usize);
    let pcm = generate_stereo_sine_pcm(SAMPLE_RATE as usize, SAMPLE_RATE, 440.0);

    let cfg = Mp4MuxConfig::new(WIDTH, HEIGHT, FPS);
    write_mp4_h264_aac(&out_mp4, &rgb, Some(&pcm), &cfg)
        .expect("AVAssetWriter H.264 + AAC mux must succeed");

    let bytes = fs::read(&out_mp4).expect("read muxed mp4");
    assert!(
        bytes.len() > 10 * 1024,
        "expected muxed MP4 > 10 KB, got {} bytes",
        bytes.len()
    );
    // ISO BMFF starts with 4-byte box size followed by `ftyp`.
    assert!(bytes.len() >= 12);
    assert_eq!(
        &bytes[4..8],
        b"ftyp",
        "expected ISO BMFF ftyp box at offset 4, got {:?}",
        &bytes[4..8]
    );

    // Overwriting an existing target MP4 must succeed atomically.
    write_mp4_h264_aac(&out_mp4, &rgb, Some(&pcm), &cfg)
        .expect("atomic overwrite of existing MP4 must succeed");

    // Verify streams with ffprobe when installed.
    if let Some(ffprobe) = find_ffprobe() {
        let output = Command::new(&ffprobe)
            .args([
                "-v",
                "error",
                "-show_streams",
                "-of",
                "json",
                out_mp4.to_str().unwrap(),
            ])
            .output()
            .expect("invoke ffprobe");
        assert!(
            output.status.success(),
            "ffprobe failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let probe: serde_json::Value =
            serde_json::from_slice(&output.stdout).expect("parse ffprobe json");
        let streams = probe["streams"].as_array().expect("streams array");
        assert_eq!(
            streams.len(),
            2,
            "expected 2 streams (video + audio), got {}",
            streams.len()
        );

        let video = streams
            .iter()
            .find(|s| s["codec_type"] == "video")
            .expect("video stream");
        assert_eq!(video["codec_name"], "h264");
        assert_eq!(video["width"], WIDTH);
        assert_eq!(video["height"], HEIGHT);
        assert_eq!(video["r_frame_rate"], "25/1");

        let audio = streams
            .iter()
            .find(|s| s["codec_type"] == "audio")
            .expect("audio stream");
        assert_eq!(audio["codec_name"], "aac");
        assert_eq!(audio["channels"], 2);
        assert_eq!(audio["sample_rate"], "44100");
    }

    // Video-only mux (audio_pcm = None) must also succeed cleanly.
    let video_only_mp4 = tmp.join("video_only.mp4");
    write_mp4_h264_aac(&video_only_mp4, &rgb, None, &cfg)
        .expect("video-only MP4 mux must succeed");
    let vo_bytes = fs::read(&video_only_mp4).expect("read video-only mp4");
    assert!(vo_bytes.len() >= 12 && &vo_bytes[4..8] == b"ftyp");

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn e2e_media_mux_rejects_invalid_inputs() {
    let tmp = make_temp_dir("validation");
    let out_mp4 = tmp.join("bad.mp4");
    let valid_rgb = vec![0u8; 32 * 32 * 3];
    let valid_cfg = Mp4MuxConfig::new(32, 32, 24.0);

    // Empty path
    assert!(matches!(
        write_mp4_h264_aac(Path::new(""), &valid_rgb, None, &valid_cfg),
        Err(QuenchError::InvalidArg(_))
    ));
    // Odd width
    let odd_w = Mp4MuxConfig::new(33, 32, 24.0);
    assert!(matches!(
        write_mp4_h264_aac(&out_mp4, &vec![0u8; 33 * 32 * 3], None, &odd_w),
        Err(QuenchError::InvalidArg(_))
    ));
    // Dimension < 16
    let tiny = Mp4MuxConfig::new(8, 16, 24.0);
    assert!(matches!(
        write_mp4_h264_aac(&out_mp4, &vec![0u8; 8 * 16 * 3], None, &tiny),
        Err(QuenchError::InvalidArg(_))
    ));
    // Non-positive or NaN fps
    let bad_fps = Mp4MuxConfig::new(32, 32, f64::NAN);
    assert!(matches!(
        write_mp4_h264_aac(&out_mp4, &valid_rgb, None, &bad_fps),
        Err(QuenchError::InvalidArg(_))
    ));
    // Misaligned rgb buffer length
    assert!(matches!(
        write_mp4_h264_aac(&out_mp4, &valid_rgb[..valid_rgb.len() - 1], None, &valid_cfg),
        Err(QuenchError::InvalidArg(_))
    ));
    // Odd stereo PCM length
    assert!(matches!(
        write_mp4_h264_aac(&out_mp4, &valid_rgb, Some(&[0.0f32; 3]), &valid_cfg),
        Err(QuenchError::InvalidArg(_))
    ));
    // Empty Some(audio)
    assert!(matches!(
        write_mp4_h264_aac(&out_mp4, &valid_rgb, Some(&[]), &valid_cfg),
        Err(QuenchError::InvalidArg(_))
    ));
    // Non-existent parent directory
    let missing_dir = tmp.join("does_not_exist").join("out.mp4");
    assert!(matches!(
        write_mp4_h264_aac(&missing_dir, &valid_rgb, None, &valid_cfg),
        Err(QuenchError::InvalidArg(_))
    ));

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn e2e_imageio_png_bit_exact_and_jpeg_roundtrip() {
    let tmp = make_temp_dir("imageio_roundtrip");
    const W: u32 = 137;
    const H: u32 = 89;

    // Non-multiple-of-16 dimensions with rich per-channel variation to catch stride/swap bugs.
    let mut rgb = Vec::with_capacity((W as usize) * (H as usize) * 3);
    for y in 0..H {
        for x in 0..W {
            let r = ((x * 5 + y * 3) & 0xFF) as u8;
            let g = ((x * 7 ^ y * 11) & 0xFF) as u8;
            let b = ((255u32.wrapping_sub(x * 2).wrapping_add(y * 13)) & 0xFF) as u8;
            rgb.push(r);
            rgb.push(g);
            rgb.push(b);
        }
    }
    let src_img = ImageRgb8 {
        width: W,
        height: H,
        rgb: rgb.clone(),
    };

    // 1. PNG write -> read must be 100% bit-exact.
    let png_path = tmp.join("exact.png");
    write_image_rgb8(&png_path, &src_img).expect("write PNG");
    let png_bytes = fs::read(&png_path).expect("read png bytes");
    assert!(
        png_bytes.starts_with(b"\x89PNG\r\n\x1a\n"),
        "expected PNG signature"
    );
    let decoded_png = read_image_rgb8(&png_path).expect("read PNG");
    assert_eq!(decoded_png.width, W);
    assert_eq!(decoded_png.height, H);
    assert_eq!(
        decoded_png.rgb, src_img.rgb,
        "PNG round-trip through ImageIO must be bit-exact"
    );

    // Atomic overwrite of existing PNG must succeed.
    write_image_rgb8(&png_path, &src_img).expect("atomic overwrite PNG");

    // 2. JPEG write -> read must preserve dimensions and stay numerically close.
    let jpg_path = tmp.join("lossy.jpg");
    write_image_rgb8(&jpg_path, &src_img).expect("write JPEG");
    let jpg_bytes = fs::read(&jpg_path).expect("read jpg bytes");
    assert!(
        jpg_bytes.len() >= 2 && jpg_bytes[0] == 0xFF && jpg_bytes[1] == 0xD8,
        "expected JPEG SOI marker"
    );
    let decoded_jpg = read_image_rgb8(&jpg_path).expect("read JPEG");
    assert_eq!(decoded_jpg.width, W);
    assert_eq!(decoded_jpg.height, H);
    assert_eq!(decoded_jpg.rgb.len(), src_img.rgb.len());
    let mean_abs_err: f64 = src_img
        .rgb
        .iter()
        .zip(decoded_jpg.rgb.iter())
        .map(|(&a, &b)| (a as f64 - b as f64).abs())
        .sum::<f64>()
        / (src_img.rgb.len() as f64);
    assert!(
        mean_abs_err < 25.0,
        "JPEG round-trip mean abs error unexpectedly high: {mean_abs_err:.2}"
    );

    // 3. Invalid inputs fail closed cleanly.
    assert!(matches!(
        read_image_rgb8(&tmp.join("does_not_exist.png")),
        Err(QuenchError::InvalidArg(_))
    ));
    assert!(matches!(
        write_image_rgb8(&tmp.join("bad.bmp"), &src_img),
        Err(QuenchError::InvalidArg(_))
    ));
    assert!(matches!(
        write_image_rgb8(
            &png_path,
            &ImageRgb8 {
                width: W,
                height: H,
                rgb: vec![0u8; 10],
            }
        ),
        Err(QuenchError::InvalidArg(_))
    ));

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn e2e_avassetwriter_to_avassetreader_mp4_roundtrip() {
    let tmp = make_temp_dir("mp4_roundtrip");
    let mp4_with_audio = tmp.join("av_roundtrip.mp4");
    let mp4_video_only = tmp.join("video_only_roundtrip.mp4");

    const WIDTH: u32 = 160;
    const HEIGHT: u32 = 96;
    const NUM_FRAMES: u32 = 25;
    const FPS: f64 = 25.0;
    const SAMPLE_RATE: u32 = 44_100;

    let rgb = generate_gradient_rgb8(NUM_FRAMES as usize, WIDTH as usize, HEIGHT as usize);
    let pcm = generate_stereo_sine_pcm(SAMPLE_RATE as usize, SAMPLE_RATE, 440.0);

    let cfg = Mp4MuxConfig::new(WIDTH, HEIGHT, FPS);
    write_mp4_h264_aac(&mp4_with_audio, &rgb, Some(&pcm), &cfg)
        .expect("write MP4 with audio");

    let decoded = read_mp4_rgb8_audio(&mp4_with_audio).expect("read MP4 with audio");
    assert_eq!(decoded.width, WIDTH);
    assert_eq!(decoded.height, HEIGHT);
    assert_eq!(decoded.num_frames, NUM_FRAMES);
    assert!(
        (decoded.fps - FPS).abs() < 0.5,
        "expected fps ~{FPS}, got {}",
        decoded.fps
    );
    assert_eq!(
        decoded.rgb_frames.len(),
        (NUM_FRAMES as usize) * (WIDTH as usize) * (HEIGHT as usize) * 3
    );

    // Verify stereo audio track was recovered with non-zero energy.
    let audio = decoded
        .audio_pcm
        .as_ref()
        .expect("expected audio_pcm to be recovered");
    assert_eq!(decoded.audio_sample_rate, SAMPLE_RATE);
    assert_eq!(audio.len() % 2, 0);
    let audio_frames = audio.len() / 2;
    assert!(
        audio_frames >= (SAMPLE_RATE as usize * 8) / 10,
        "expected at least 80% of 1s audio frames, got {audio_frames}"
    );
    let rms = (audio.iter().map(|&s| (s as f64) * (s as f64)).sum::<f64>()
        / (audio.len() as f64))
        .sqrt();
    assert!(
        rms > 0.05 && rms < 0.5,
        "expected recovered 440Hz sine RMS in (0.05, 0.5), got {rms:.4}"
    );

    // Video-only MP4 must decode with audio_pcm == None.
    write_mp4_h264_aac(&mp4_video_only, &rgb, None, &cfg).expect("write video-only MP4");
    let decoded_vo = read_mp4_rgb8_audio(&mp4_video_only).expect("read video-only MP4");
    assert_eq!(decoded_vo.width, WIDTH);
    assert_eq!(decoded_vo.height, HEIGHT);
    assert_eq!(decoded_vo.num_frames, NUM_FRAMES);
    assert!(decoded_vo.audio_pcm.is_none());
    assert_eq!(decoded_vo.audio_sample_rate, 0);

    // Missing video file fails closed cleanly.
    assert!(matches!(
        read_mp4_rgb8_audio(&tmp.join("missing.mp4")),
        Err(QuenchError::InvalidArg(_))
    ));

    let _ = fs::remove_dir_all(&tmp);
}
