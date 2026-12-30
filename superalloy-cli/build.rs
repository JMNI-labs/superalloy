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
/// Paths are resolved through `git rev-parse --git-path`, which handles both
/// ordinary repositories (`.git/` directory) and linked worktrees (where `.git`
/// is a pointer file and `HEAD` lives in the common git dir under `worktrees/`).
/// If git is unavailable or the directory is not a git checkout, no rerun hints
/// are emitted beyond `build.rs` itself.
fn emit_git_rerun_hints(manifest_dir: &Path) {
    // Always rebuild the script if the script itself changes.
    println!("cargo:rerun-if-changed=build.rs");

    // In a linked worktree `.git` is a file pointing at the real git dir; watch
    // it too so repairs or pointer changes invalidate the build.
    let dot_git = manifest_dir.join("..").join(".git");
    if dot_git.is_file() {
        let dot_git = fs::canonicalize(&dot_git).unwrap_or(dot_git);
        println!("cargo:rerun-if-changed={}", dot_git.display());
    }

    let Some(head_path) = git_path(manifest_dir, "HEAD") else {
        return;
    };
    if head_path.is_file() {
        println!("cargo:rerun-if-changed={}", head_path.display());
    } else {
        return;
    }

    if let Some(ref_name) = git_output(
        manifest_dir,
        &["rev-parse", "--symbolic-full-name", "HEAD"],
    ) {
        if ref_name.starts_with("refs/") {
            if let Some(ref_path) = git_path(manifest_dir, &ref_name) {
                if ref_path.is_file() {
                    println!("cargo:rerun-if-changed={}", ref_path.display());
                }
            }
        }
    }

    // A branch ref may be packed in `packed-refs` instead of a loose file, so
    // watch the packed-refs file whenever it exists.
    if let Some(packed_refs) = git_path(manifest_dir, "packed-refs") {
        if packed_refs.is_file() {
            println!("cargo:rerun-if-changed={}", packed_refs.display());
        }
    }
}

/// Resolve a path inside the git dir (e.g. `HEAD`, `packed-refs`, or a ref)
/// using `git rev-parse --git-path <path>` run from the crate manifest dir.
///
/// Relative results are resolved against the manifest directory and normalized
/// when possible. Returns `None` if git is unavailable, the command fails, or
/// the output is empty.
fn git_path(manifest_dir: &Path, path: &str) -> Option<PathBuf> {
    let output = git_output(manifest_dir, &["rev-parse", "--git-path", path])?;
    if output.is_empty() {
        return None;
    }
    let resolved = PathBuf::from(output);
    let resolved = if resolved.is_absolute() {
        resolved
    } else {
        manifest_dir.join(resolved)
    };
    Some(fs::canonicalize(&resolved).unwrap_or(resolved))
}

/// Run a git command from the crate manifest directory and return trimmed,
/// non-empty stdout on success.
fn git_output(manifest_dir: &Path, args: &[&str]) -> Option<String> {
    let output = Command::new("git")
        .args(args)
        .current_dir(manifest_dir)
        .output()
        .ok()?;

    if !output.status.success() {
        return None;
    }

    let stdout = String::from_utf8(output.stdout).ok()?;
    let trimmed = stdout.trim();
    if trimmed.is_empty() {
        return None;
    }
    Some(trimmed.to_string())
}

/// Run `git rev-parse --short=7 HEAD` from the crate manifest directory.
///
/// Returns `None` if git is missing, `.git` is absent, or output is not a valid SHA.
fn git_short_sha(manifest_dir: &Path) -> Option<String> {
    let sha = git_output(manifest_dir, &["rev-parse", "--short=7", "HEAD"])?;
    if sha.len() < 7 || sha.len() > 40 || !sha.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    Some(sha)
}
