//! macOS APFS copy-on-write file cloning (`clonefile(2)`) with atomic-copy fallback.

use std::fs::{self, File};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::error::FluxError;
#[cfg(target_os = "macos")]
use crate::path_to_cstring;

#[cfg(target_os = "macos")]
const CLONE_NOFOLLOW: u32 = 0x0001;

#[cfg(target_os = "macos")]
unsafe extern "C" {
    fn clonefile(
        src: *const libc::c_char,
        dst: *const libc::c_char,
        flags: u32,
    ) -> libc::c_int;
}

/// Result of attempting a copy-on-write clone.
#[derive(Debug)]
pub enum CloneOutcome {
    /// The destination was created as a byte-identical CoW clone.
    Cloned,
    /// The filesystem or platform cannot clone; the error is returned so callers can
    /// fall back to a streaming copy.
    Unsupported(io::Error),
}

/// Clone the regular file at `src` to `dst` using APFS `clonefile(2)`.
///
/// Rejects symlinks, directories, and other non-regular sources. Returns
/// `Ok(CloneOutcome::Unsupported(_))` when the filesystem/kernel does not support cloning
/// (for example across volumes), and `Err(FluxError::Io { op: "clonefile", .. })` for other
/// failures such as `EEXIST`, `ENOENT`, or `EACCES`.
pub fn clone_file_cow(src: &Path, dst: &Path) -> Result<CloneOutcome, FluxError> {
    let meta = fs::symlink_metadata(src).map_err(|source| FluxError::Io {
        op: "clonefile",
        source,
    })?;
    if !meta.file_type().is_file() {
        return Err(FluxError::InvalidArg {
            op: "clonefile",
            detail: format!("source path {} is not a regular file", src.display()),
        });
    }

    #[cfg(target_os = "macos")]
    {
        let csrc = path_to_cstring(src, "clonefile")?;
        let cdst = path_to_cstring(dst, "clonefile")?;
        // SAFETY: both pointers are valid NUL-terminated strings for the duration of the call.
        let rc = unsafe { clonefile(csrc.as_ptr(), cdst.as_ptr(), CLONE_NOFOLLOW) };
        if rc == 0 {
            return Ok(CloneOutcome::Cloned);
        }
        let err = io::Error::last_os_error();
        if is_unsupported(&err) {
            return Ok(CloneOutcome::Unsupported(err));
        }
        Err(FluxError::Io {
            op: "clonefile",
            source: err,
        })
    }

    #[cfg(not(target_os = "macos"))]
    {
        let _ = dst;
        Ok(CloneOutcome::Unsupported(io::Error::new(
            io::ErrorKind::Unsupported,
            "clonefile(2) is only available on macOS",
        )))
    }
}

/// Adopt `src` at `dst`, preferring a CoW clone and falling back to an atomic temp-file
/// copy plus hard-link publication when cloning is unsupported.
///
/// Returns `Ok(true)` if `dst` was CoW-cloned, `Ok(false)` if it was copied. The fallback
/// guarantees `dst` is never observed partially written and never overwrites an existing
/// destination (TOCTOU-free `EEXIST` via `link(2)`).
pub fn adopt_file_cow_or_copy(src: &Path, dst: &Path) -> Result<bool, FluxError> {
    match clone_file_cow(src, dst)? {
        CloneOutcome::Cloned => return Ok(true),
        CloneOutcome::Unsupported(_) => {}
    }
    copy_atomically(src, dst).map_err(|source| FluxError::Io {
        op: "adopt_copy",
        source,
    })?;
    Ok(false)
}

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn copy_atomically(src: &Path, dst: &Path) -> io::Result<()> {
    let parent = dst.parent().unwrap_or_else(|| Path::new("."));
    let name = dst
        .file_name()
        .unwrap_or_else(|| std::ffi::OsStr::new("flux-copy"));
    let tmp_name = format!(
        ".{}.tmp.{}.{}",
        name.to_string_lossy(),
        std::process::id(),
        TEMP_SEQ.fetch_add(1, Ordering::Relaxed)
    );
    let tmp_path: PathBuf = parent.join(tmp_name);

    let result = (|| -> io::Result<()> {
        let mut src_file = File::open(src)?;
        let mut dst_file = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_path)?;
        io::copy(&mut src_file, &mut dst_file)?;
        dst_file.sync_all()?;
        drop(dst_file);
        // `link(2)` publishes `dst` atomically and fails with `EEXIST` if any concurrent
        // process created `dst` first, eliminating the TOCTOU overwrite window of `rename(2)`.
        fs::hard_link(&tmp_path, dst)
    })();

    // Always remove the temp link (both on publish success and on every error path).
    let _ = fs::remove_file(&tmp_path);
    result
}

#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
fn is_unsupported(err: &io::Error) -> bool {
    matches!(
        err.raw_os_error(),
        Some(code)
            if code == libc::EXDEV
                || code == libc::ENOTSUP
                || code == libc::EOPNOTSUPP
                || code == libc::ENOSYS
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::os::unix::fs::symlink;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_SEQ: AtomicU64 = AtomicU64::new(0);

    fn temp_path(tag: &str) -> PathBuf {
        let id = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "superalloy_flux_clonefile_test_{}_{}_{}",
            std::process::id(),
            tag,
            id
        ))
    }

    struct Cleanup(PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    const PAYLOAD_LEN: usize = 64 * 1024;

    fn payload() -> Vec<u8> {
        (0..PAYLOAD_LEN)
            .map(|i| ((i * 197 + 31) & 0xFF) as u8)
            .collect()
    }

    #[test]
    #[cfg(target_os = "macos")]
    fn clone_file_cow_produces_independent_clone() {
        let src = temp_path("src");
        let dst = temp_path("dst");
        let _cleanup_src = Cleanup(src.clone());
        let _cleanup_dst = Cleanup(dst.clone());
        let data = payload();
        std::fs::write(&src, &data).expect("write src");

        let outcome = clone_file_cow(&src, &dst).expect("clone_file_cow");
        assert!(
            matches!(outcome, CloneOutcome::Cloned),
            "expected CoW clone on APFS, got {outcome:?}"
        );
        assert_eq!(std::fs::read(&dst).expect("read dst"), data);
        assert_eq!(std::fs::read(&src).expect("read src"), data);

        // Mutating dst must not mutate src.
        let mut f = fs::OpenOptions::new()
            .write(true)
            .open(&dst)
            .expect("open dst for write");
        f.write_all(&[0xA5; 16]).expect("overwrite dst");
        f.sync_all().expect("sync dst");
        drop(f);

        assert_eq!(std::fs::read(&src).expect("read src after"), data);
        let dst_after = std::fs::read(&dst).expect("read dst after");
        assert_eq!(&dst_after[..16], &[0xA5; 16]);
        assert_eq!(&dst_after[16..], &data[16..]);
    }

    #[test]
    fn clone_file_cow_rejects_symlink_source() {
        let target = temp_path("sym_target");
        let link = temp_path("sym_link");
        let dst = temp_path("sym_dst");
        let _cleanup_target = Cleanup(target.clone());
        let _cleanup_link = Cleanup(link.clone());
        let _cleanup_dst = Cleanup(dst.clone());
        std::fs::write(&target, b"payload").expect("write target");
        symlink(&target, &link).expect("symlink");

        let res = clone_file_cow(&link, &dst);
        assert!(res.is_err(), "symlink source must be rejected");
        assert!(!dst.exists(), "dst must not be created on rejected source");
    }

    #[test]
    fn clone_file_cow_rejects_directory_source() {
        let dir = temp_path("src_dir");
        let dst = temp_path("dir_dst");
        let _cleanup = Cleanup(dir.clone());
        let _cleanup_dst = Cleanup(dst.clone());
        std::fs::create_dir_all(&dir).expect("create dir");

        assert!(clone_file_cow(&dir, &dst).is_err());
        assert!(!dst.exists());
    }

    #[test]
    fn clone_file_cow_errors_when_destination_exists() {
        let src = temp_path("exists_src");
        let dst = temp_path("exists_dst");
        let _cleanup_src = Cleanup(src.clone());
        let _cleanup_dst = Cleanup(dst.clone());
        std::fs::write(&src, b"source").expect("write src");
        std::fs::write(&dst, b"existing").expect("write dst");

        let err = clone_file_cow(&src, &dst).expect_err("existing dst must error");
        match err {
            FluxError::Io { source, .. } => {
                assert_eq!(source.raw_os_error(), Some(libc::EEXIST));
            }
            other => panic!("expected Io(EEXIST), got {other:?}"),
        }
        assert_eq!(std::fs::read(&dst).expect("read dst"), b"existing");
    }

    #[test]
    fn adopt_file_cow_or_copy_materializes_source() {
        let src = temp_path("adopt_src");
        let dst = temp_path("adopt_dst");
        let _cleanup_src = Cleanup(src.clone());
        let _cleanup_dst = Cleanup(dst.clone());
        let data = payload();
        std::fs::write(&src, &data).expect("write src");

        let cloned = adopt_file_cow_or_copy(&src, &dst).expect("adopt");
        assert_eq!(std::fs::read(&dst).expect("read dst"), data);
        assert_eq!(cloned, cfg!(target_os = "macos"));

        // Destination is independent regardless of whether cloning succeeded.
        let mut f = fs::OpenOptions::new()
            .write(true)
            .open(&dst)
            .expect("open dst");
        f.write_all(&[0x5A; 8]).expect("mutate dst");
        drop(f);
        assert_eq!(std::fs::read(&src).expect("read src"), data);
    }

    #[test]
    fn copy_atomically_fallback_writes_complete_file() {
        let src = temp_path("copy_src");
        let dst = temp_path("copy_dst");
        let _cleanup_src = Cleanup(src.clone());
        let _cleanup_dst = Cleanup(dst.clone());
        let data = payload();
        std::fs::write(&src, &data).expect("write src");

        copy_atomically(&src, &dst).expect("copy_atomically");
        assert_eq!(std::fs::read(&dst).expect("read dst"), data);

        // Existing destination is rejected without clobbering.
        let err = copy_atomically(&src, &dst).expect_err("existing dst must error");
        assert_eq!(err.raw_os_error(), Some(libc::EEXIST));
        assert_eq!(std::fs::read(&dst).expect("read dst"), data);
    }
}
