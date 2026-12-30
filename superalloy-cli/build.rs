//! Build script for `superalloy-cli`.
//!
//! Embeds git provenance without adding any crate dependencies:
//! * `SUPERALLOY_GIT_SHA`      — 7-character short SHA of `HEAD` (or `unknown`).
//! * `SUPERALLOY_FULL_VERSION` — `"<pkg-version> (<short-sha>)"`, e.g. `0.1.0 (26367c5)`.
//!
//! Falls back gracefully to `unknown` when `git` is unavailable or when building
//! from a source tarball with no `.git` directory.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn main() {
    let manifest_dir = env::var_os("CARGO_MANIFEST_DIR")
        .map(PathBuf::from)
        .or_else(|| env::current_dir().ok())
        .unwrap_or_else(|| PathBuf::from("."));

    emit_git_rerun_hints(&manifest_dir);

    let sha = git_short_sha(&manifest_dir).unwrap_or_else(|| "unknown".to_string());
    let version = env::var("CARGO_PKG_VERSION").unwrap_or_else(|_| "0.0.0".to_string());

    println!("cargo:rustc-env=SUPERALLOY_GIT_SHA={sha}");
    println!("cargo:rustc-env=SUPERALLOY_FULL_VERSION={version} ({sha})");
}

/// Ask Cargo to re-run this script whenever `HEAD` or the branch it points at moves.
///
/// Paths are relative to `CARGO_MANIFEST_DIR` (`superalloy-cli/`), hence `../.git/...`.
fn emit_git_rerun_hints(manifest_dir: &Path) {
    // Always rebuild the script if the script itself changes.
    println!("cargo:rerun-if-changed=build.rs");

    let git_dir = manifest_dir.join("..").join(".git");
    let head_path = git_dir.join("HEAD");
    if head_path.is_file() {
        println!("cargo:rerun-if-changed=../.git/HEAD");
        if let Ok(head) = fs::read_to_string(&head_path) {
            let head = head.trim();
            if let Some(ref_name) = head.strip_prefix("ref: ") {
                let ref_name = ref_name.trim();
                let ref_path = git_dir.join(ref_name);
                if ref_path.is_file() {
                    // `../../..` normalization is unnecessary: Cargo accepts `..` segments.
                    println!("cargo:rerun-if-changed=../.git/{ref_name}");
                } else {
                    // Ref may be packed in `packed-refs` instead of a loose file.
                    let packed = git_dir.join("packed-refs");
                    if packed.is_file() {
                        println!("cargo:rerun-if-changed=../.git/packed-refs");
                    }
                }
            }
        }
    }

    // A worktree/submodule checkouts may use a `.git` file rather than directory.
    let git_file = manifest_dir.join("..").join(".git");
    if git_file.is_file() {
        println!("cargo:rerun-if-changed=../.git");
    }
}

/// Run `git rev-parse --short=7 HEAD` from the crate manifest directory.
///
/// Returns `None` if git is missing, `.git` is absent, or output is not a valid SHA.
fn git_short_sha(manifest_dir: &Path) -> Option<String> {
    let output = Command::new("git")
        .args(["rev-parse", "--short=7", "HEAD"])
        .current_dir(manifest_dir)
        .output()
        .ok()?;

    if !output.status.success() {
        return None;
    }

    let sha = String::from_utf8(output.stdout).ok()?;
    let sha = sha.trim();
    if sha.len() < 7 || sha.len() > 40 || !sha.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    Some(sha.to_string())
}
