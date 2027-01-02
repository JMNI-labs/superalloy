//! Zero-Python, zero-`ffmpeg` native macOS media muxing CLI subcommand (`mux-media`).
//!
//! Strictly ZERO Python, ZERO `ffmpeg`, ZERO model-family names, and ZERO env-var toggles.

use std::fmt::Write as _;
use std::fs;
use std::path::PathBuf;
use std::time::Instant;

use clap::Args;
use serde::Serialize;
use superalloy::{format_byte_count, SuperalloyError};
use superalloy_quench::media::{
    write_mp4_h264_aac, Mp4MuxConfig, DEFAULT_AUDIO_BITRATE, DEFAULT_AUDIO_SAMPLE_RATE,
    DEFAULT_VIDEO_BITRATE,
};

#[derive(Debug, Args)]
pub struct MuxMediaArgs {
    /// Path to raw packed RGB8 frame bytes (`num_frames * width * height * 3`).
    #[arg(long, value_name = "PATH")]
    pub rgb_file: PathBuf,

    /// Video frame width in pixels (even, `>= 16`).
    #[arg(long, value_name = "W")]
    pub width: u32,

    /// Video frame height in pixels (even, `>= 16`).
    #[arg(long, value_name = "H")]
    pub height: u32,

    /// Video frame rate in frames per second (`> 0`).
    #[arg(long, value_name = "F")]
    pub fps: f64,

    /// Destination `.mp4` path (written atomically via temp file + rename).
    #[arg(long, value_name = "MP4")]
    pub out: PathBuf,

    /// Optional path to raw little-endian interleaved stereo float32 PCM audio (`num_samples * 2 * 4` bytes).
    #[arg(long, value_name = "PATH")]
    pub audio_f32_file: Option<PathBuf>,

    /// Stereo PCM / AAC audio sample rate in Hz.
    #[arg(long, default_value_t = DEFAULT_AUDIO_SAMPLE_RATE, value_name = "HZ")]
    pub sample_rate: u32,

    /// Target H.264 average video bitrate in bits per second.
    #[arg(long, default_value_t = DEFAULT_VIDEO_BITRATE, value_name = "BPS")]
    pub video_bitrate: u32,

    /// Target AAC stereo audio bitrate in bits per second.
    #[arg(long, default_value_t = DEFAULT_AUDIO_BITRATE, value_name = "BPS")]
    pub audio_bitrate: u32,

    /// Emit machine-readable JSON output.
    #[arg(long, default_value_t = false)]
    pub json: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct MuxMediaReport {
    pub out_path: String,
    pub width: u32,
    pub height: u32,
    pub fps: f64,
    pub num_frames: u32,
    pub video_bitrate: u32,
    pub has_audio: bool,
    pub audio_frames: u32,
    pub audio_sample_rate: u32,
    pub audio_bitrate: u32,
    pub output_bytes: u64,
    pub elapsed_ms: f64,
}

/// Execute `superalloy mux-media`, encoding raw packed RGB8 frames and optional stereo f32 PCM
/// into an H.264 + AAC MP4 file via Apple Silicon native `AVAssetWriter`.
pub fn execute_mux_media(args: &MuxMediaArgs) -> Result<MuxMediaReport, SuperalloyError> {
    let t0 = Instant::now();

    let rgb_bytes = fs::read(&args.rgb_file).map_err(|e| {
        SuperalloyError::Config(format!(
            "failed to read --rgb-file `{}`: {e}",
            args.rgb_file.display()
        ))
    })?;

    let frame_bytes = (args.width as usize)
        .checked_mul(args.height as usize)
        .and_then(|px| px.checked_mul(3))
        .ok_or_else(|| SuperalloyError::Config("video dimensions overflow".to_string()))?;
    if frame_bytes == 0 {
        return Err(SuperalloyError::Config(
            "width and height must be positive".to_string(),
        ));
    }
    if rgb_bytes.is_empty() || rgb_bytes.len() % frame_bytes != 0 {
        return Err(SuperalloyError::Config(format!(
            "--rgb-file `{}` size ({} B) must be a positive multiple of {}x{}x3 ({frame_bytes} B)",
            args.rgb_file.display(),
            rgb_bytes.len(),
            args.width,
            args.height
        )));
    }
    let num_frames = u32::try_from(rgb_bytes.len() / frame_bytes)
        .map_err(|_| SuperalloyError::Config("frame count exceeds u32::MAX".to_string()))?;

    let audio_pcm: Option<Vec<f32>> = match &args.audio_f32_file {
        None => None,
        Some(audio_path) => {
            let raw = fs::read(audio_path).map_err(|e| {
                SuperalloyError::Config(format!(
                    "failed to read --audio-f32-file `{}`: {e}",
                    audio_path.display()
                ))
            })?;
            if raw.is_empty() || raw.len() % 8 != 0 {
                return Err(SuperalloyError::Config(format!(
                    "--audio-f32-file `{}` size ({} B) must be a positive multiple of 8 bytes (interleaved stereo f32)",
                    audio_path.display(),
                    raw.len()
                )));
            }
            let samples: Vec<f32> = raw
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            Some(samples)
        }
    };
    let audio_frames = match audio_pcm.as_ref() {
        Some(v) => u32::try_from(v.len() / 2)
            .map_err(|_| SuperalloyError::Config("audio frame count exceeds u32::MAX".to_string()))?,
        None => 0,
    };

    let cfg = Mp4MuxConfig {
        width: args.width,
        height: args.height,
        fps: args.fps,
        video_bitrate: args.video_bitrate,
        audio_sample_rate: args.sample_rate,
        audio_bitrate: args.audio_bitrate,
    };
    write_mp4_h264_aac(&args.out, &rgb_bytes, audio_pcm.as_deref(), &cfg)?;

    let output_bytes = fs::metadata(&args.out)
        .map_err(|e| {
            SuperalloyError::Config(format!(
                "failed to stat muxed MP4 `{}`: {e}",
                args.out.display()
            ))
        })?
        .len();

    Ok(MuxMediaReport {
        out_path: args.out.display().to_string(),
        width: args.width,
        height: args.height,
        fps: args.fps,
        num_frames,
        video_bitrate: args.video_bitrate,
        has_audio: audio_pcm.is_some(),
        audio_frames,
        audio_sample_rate: if audio_pcm.is_some() {
            args.sample_rate
        } else {
            0
        },
        audio_bitrate: if audio_pcm.is_some() {
            args.audio_bitrate
        } else {
            0
        },
        output_bytes,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1e3,
    })
}

pub fn format_mux_media_text(report: &MuxMediaReport) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "Muxed MP4:     {}", report.out_path);
    let _ = writeln!(
        out,
        "Video:         {}x{} @ {:.3} fps, {} frames, H.264 ({} bps, BT.709)",
        report.width, report.height, report.fps, report.num_frames, report.video_bitrate
    );
    if report.has_audio {
        let _ = writeln!(
            out,
            "Audio:         AAC stereo @ {} Hz, {} frames ({} bps)",
            report.audio_sample_rate, report.audio_frames, report.audio_bitrate
        );
    } else {
        let _ = writeln!(out, "Audio:         none");
    }
    let _ = writeln!(
        out,
        "Output size:   {} ({} bytes) in {:.1} ms",
        format_byte_count(report.output_bytes),
        report.output_bytes,
        report.elapsed_ms
    );
    out
}

pub fn run_mux_media(args: &MuxMediaArgs) -> Result<(), SuperalloyError> {
    let report = execute_mux_media(args)?;
    if args.json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        print!("{}", format_mux_media_text(&report));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Cli, Command};
    use clap::Parser;
    use std::f32::consts::TAU;
    use superalloy_quench::media::read_mp4_rgb8_audio;

    fn temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "superalloy_cli_media_test_{tag}_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    #[test]
    fn cli_parses_mux_media_flags() {
        let mux_cli = Cli::try_parse_from([
            "superalloy",
            "mux-media",
            "--rgb-file",
            "/tmp/frames.rgb",
            "--width",
            "320",
            "--height",
            "192",
            "--fps",
            "25",
            "--out",
            "/tmp/out.mp4",
            "--audio-f32-file",
            "/tmp/audio.f32",
            "--sample-rate",
            "44100",
            "--video-bitrate",
            "4000000",
            "--audio-bitrate",
            "128000",
            "--json",
        ])
        .expect("parse mux-media");
        let Command::MuxMedia(margs) = mux_cli.command else {
            panic!("expected Command::MuxMedia");
        };
        assert_eq!(margs.rgb_file, PathBuf::from("/tmp/frames.rgb"));
        assert_eq!(margs.width, 320);
        assert_eq!(margs.height, 192);
        assert_eq!(margs.fps, 25.0);
        assert_eq!(margs.out, PathBuf::from("/tmp/out.mp4"));
        assert_eq!(margs.audio_f32_file, Some(PathBuf::from("/tmp/audio.f32")));
        assert_eq!(margs.sample_rate, 44_100);
        assert_eq!(margs.video_bitrate, 4_000_000);
        assert_eq!(margs.audio_bitrate, 128_000);
        assert!(margs.json);
    }

    #[test]
    fn cli_mux_media_end_to_end_roundtrip_and_validation() {
        let tmp = temp_dir("mux_media");
        let rgb_path = tmp.join("frames.rgb");
        let audio_path = tmp.join("audio.f32");
        let out_mp4 = tmp.join("cli_muxed.mp4");

        const W: u32 = 160;
        const H: u32 = 96;
        const N_FRAMES: usize = 25;
        const SR: u32 = 44_100;

        let mut rgb = Vec::with_capacity(N_FRAMES * (W as usize) * (H as usize) * 3);
        for f in 0..N_FRAMES {
            for y in 0..H as usize {
                for x in 0..W as usize {
                    rgb.push(((x * 2 + f * 9) & 0xFF) as u8);
                    rgb.push(((y * 2) & 0xFF) as u8);
                    rgb.push(((x ^ y) & 0xFF) as u8);
                }
            }
        }
        fs::write(&rgb_path, &rgb).expect("write rgb");

        let mut audio_bytes = Vec::with_capacity((SR as usize) * 8);
        for i in 0..SR as usize {
            let s = 0.2 * (TAU * 440.0 * (i as f32) / (SR as f32)).sin();
            audio_bytes.extend_from_slice(&s.to_le_bytes());
            audio_bytes.extend_from_slice(&s.to_le_bytes());
        }
        fs::write(&audio_path, &audio_bytes).expect("write audio");

        let args = MuxMediaArgs {
            rgb_file: rgb_path.clone(),
            width: W,
            height: H,
            fps: 25.0,
            out: out_mp4.clone(),
            audio_f32_file: Some(audio_path),
            sample_rate: SR,
            video_bitrate: DEFAULT_VIDEO_BITRATE,
            audio_bitrate: DEFAULT_AUDIO_BITRATE,
            json: true,
        };
        let report = execute_mux_media(&args).expect("execute_mux_media");
        assert_eq!(report.num_frames, 25);
        assert!(report.has_audio);
        assert_eq!(report.audio_frames, SR);
        assert!(report.output_bytes > 10 * 1024);

        let mp4_bytes = fs::read(&out_mp4).expect("read out mp4");
        assert_eq!(&mp4_bytes[4..8], b"ftyp");
        let text = format_mux_media_text(&report);
        assert!(text.contains("H.264"));
        assert!(text.contains("AAC stereo"));

        // Verify native AVAssetReader decodes the CLI-muxed MP4 back cleanly.
        let decoded = read_mp4_rgb8_audio(&out_mp4).expect("decode muxed mp4");
        assert_eq!(decoded.width, W);
        assert_eq!(decoded.height, H);
        assert_eq!(decoded.num_frames, N_FRAMES as u32);
        assert!(decoded.audio_pcm.is_some());
        assert_eq!(decoded.audio_sample_rate, SR);

        // Video-only mux succeeds cleanly.
        let vo_mp4 = tmp.join("video_only.mp4");
        let vo_args = MuxMediaArgs {
            rgb_file: rgb_path,
            width: W,
            height: H,
            fps: 25.0,
            out: vo_mp4.clone(),
            audio_f32_file: None,
            sample_rate: SR,
            video_bitrate: DEFAULT_VIDEO_BITRATE,
            audio_bitrate: DEFAULT_AUDIO_BITRATE,
            json: false,
        };
        let vo_report = execute_mux_media(&vo_args).expect("video-only execute_mux_media");
        assert!(!vo_report.has_audio);
        assert_eq!(vo_report.audio_frames, 0);
        assert!(format_mux_media_text(&vo_report).contains("Audio:         none"));

        // Truncated RGB file must be rejected.
        let bad_rgb = tmp.join("bad.rgb");
        fs::write(&bad_rgb, &rgb[..100]).expect("write bad rgb");
        let bad_args = MuxMediaArgs {
            rgb_file: bad_rgb,
            width: W,
            height: H,
            fps: 25.0,
            out: tmp.join("should_not_exist.mp4"),
            audio_f32_file: None,
            sample_rate: SR,
            video_bitrate: DEFAULT_VIDEO_BITRATE,
            audio_bitrate: DEFAULT_AUDIO_BITRATE,
            json: false,
        };
        assert!(execute_mux_media(&bad_args).is_err());

        // Misaligned audio file must be rejected.
        let bad_audio = tmp.join("bad.f32");
        fs::write(&bad_audio, [0u8; 6]).expect("write bad audio");
        let bad_audio_args = MuxMediaArgs {
            rgb_file: tmp.join("frames.rgb"),
            width: W,
            height: H,
            fps: 25.0,
            out: tmp.join("should_not_exist_audio.mp4"),
            audio_f32_file: Some(bad_audio),
            sample_rate: SR,
            video_bitrate: DEFAULT_VIDEO_BITRATE,
            audio_bitrate: DEFAULT_AUDIO_BITRATE,
            json: false,
        };
        assert!(execute_mux_media(&bad_audio_args).is_err());

        let _ = fs::remove_dir_all(&tmp);
    }
}
