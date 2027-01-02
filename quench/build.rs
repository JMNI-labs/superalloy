use std::path::PathBuf;
use std::process::Command;

fn parse_major_minor(version: &str) -> Option<(u32, u32)> {
    let mut parts = version.trim().split('.');
    let major = parts.next()?.parse::<u32>().ok()?;
    let minor = parts
        .next()
        .and_then(|s| s.parse::<u32>().ok())
        .unwrap_or(0);
    Some((major, minor))
}

fn check_darwin_metal4_toolchain() {
    let output = Command::new("xcrun")
        .args(["--sdk", "macosx", "--show-sdk-version"])
        .output()
        .or_else(|_| Command::new("xcrun").args(["--show-sdk-version"]).output());

    let sdk_version = match output {
        Ok(out) if out.status.success() => String::from_utf8_lossy(&out.stdout).trim().to_string(),
        Ok(out) => {
            let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
            let msg = format!(
                "superalloy-quench requires Apple Command Line Tools with macOS SDK 27.0+ \
                 (Metal 4 / MSL 4.1). `xcrun --show-sdk-version` failed: {stderr}. \
                 Install or select CLT with `xcode-select --install`."
            );
            println!("cargo:warning={msg}");
            panic!("{msg}");
        }
        Err(err) => {
            let msg = format!(
                "superalloy-quench requires Apple Command Line Tools with macOS SDK 27.0+ \
                 (Metal 4 / MSL 4.1). Failed to run `xcrun --show-sdk-version`: {err}. \
                 Install CLT with `xcode-select --install`."
            );
            println!("cargo:warning={msg}");
            panic!("{msg}");
        }
    };

    match parse_major_minor(&sdk_version) {
        Some((major, _minor)) if major >= 27 => {}
        Some(_) => {
            let msg = format!(
                "superalloy-quench requires macOS SDK 27.0+ (Metal 4 / MSL 4.1), \
                 but `xcrun --show-sdk-version` reported `{sdk_version}`. \
                 Update macOS and Command Line Tools (macOS 27.2+ recommended; \
                 run `xcode-select --install` or `softwareupdate --list`)."
            );
            println!("cargo:warning={msg}");
            panic!("{msg}");
        }
        None => {
            println!(
                "cargo:warning=Could not parse macOS SDK version `{sdk_version}` from \
                 `xcrun --show-sdk-version`; proceeding with Metal 4 compilation."
            );
        }
    }

    if let Ok(out) = Command::new("sw_vers").args(["-productVersion"]).output()
        && out.status.success()
    {
        let macos = String::from_utf8_lossy(&out.stdout).trim().to_string();
        if let Some((major, minor)) = parse_major_minor(&macos)
            && (major, minor) < (27, 2)
        {
            println!(
                "cargo:warning=Detected macOS {macos}; superalloy requires macOS 27.2+ \
                 at runtime for full Metal 4 / MSL 4.1 support."
            );
        }
    }
}

fn main() {
    let manifest_dir = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    let include_dir = manifest_dir.join("include");
    let src_mm = manifest_dir.join("csrc/quench.mm");
    let media_mm = manifest_dir.join("objc/quench_media_mux.mm");
    let media_io_mm = manifest_dir.join("objc/quench_media_io.mm");
    let hdr_h = include_dir.join("quench.h");
    let enable_media_io = std::env::var_os("CARGO_FEATURE_MEDIA_IO").is_some();

    println!("cargo:rerun-if-changed={}", src_mm.display());
    println!("cargo:rerun-if-changed={}", hdr_h.display());
    if enable_media_io {
        println!("cargo:rerun-if-changed={}", media_mm.display());
        println!("cargo:rerun-if-changed={}", media_io_mm.display());
    }

    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos") {
        check_darwin_metal4_toolchain();
    } else {
        println!(
            "cargo:warning=superalloy-quench targets Apple Silicon macOS 27.2+ (Metal 4); \
             non-macOS targets are unsupported."
        );
    }

    let mut build = cc::Build::new();
    build
        .cpp(true)
        .compiler("clang++")
        .file(&src_mm);
    if enable_media_io {
        build.file(&media_mm).file(&media_io_mm);
    }
    build
        .include(&include_dir)
        .flag("-std=c++20")
        .flag("-fobjc-arc")
        .flag("-Wall")
        .flag("-Wextra")
        .flag("-Werror")
        .flag("-O3")
        .compile("quench_metal4");

    println!("cargo:rustc-link-lib=framework=Metal");
    println!("cargo:rustc-link-lib=framework=Foundation");
    if enable_media_io {
        println!("cargo:rustc-link-lib=framework=AVFoundation");
        println!("cargo:rustc-link-lib=framework=CoreMedia");
        println!("cargo:rustc-link-lib=framework=CoreVideo");
        println!("cargo:rustc-link-lib=framework=AudioToolbox");
        println!("cargo:rustc-link-lib=framework=ImageIO");
        println!("cargo:rustc-link-lib=framework=CoreGraphics");
    }
}
