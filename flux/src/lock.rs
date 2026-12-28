use std::ffi::CString;
use std::fs::File;
use std::io;
use std::os::fd::{AsRawFd, FromRawFd, RawFd};
use std::path::{Path, PathBuf};

use crate::error::FluxError;
use crate::path_to_cstring;

/// Lock mode for advisory `flock(2)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FlockMode {
    Shared,
    Exclusive,
}

/// RAII guard for a BSD advisory file lock (`flock(2)`).
///
/// Automatically unlocks (`LOCK_UN`) when dropped. Borrows the underlying `File` so the
/// file descriptor is guaranteed to outlive the lock guard.
#[derive(Debug)]
pub struct FlockGuard<'a> {
    file: &'a File,
    mode: FlockMode,
}

impl<'a> FlockGuard<'a> {
    /// Acquire a blocking advisory lock on `file`.
    pub fn lock(file: &'a File, mode: FlockMode) -> Result<Self, FluxError> {
        let op = match mode {
            FlockMode::Shared => libc::LOCK_SH,
            FlockMode::Exclusive => libc::LOCK_EX,
        };
        flock_retry(file.as_raw_fd(), op, "flock(blocking)")?;
        Ok(Self { file, mode })
    }

    /// Attempt to acquire a non-blocking advisory lock on `file`.
    /// Returns `Ok(None)` if the lock is currently held by another open file description.
    pub fn try_lock(file: &'a File, mode: FlockMode) -> Result<Option<Self>, FluxError> {
        let op = match mode {
            FlockMode::Shared => libc::LOCK_SH | libc::LOCK_NB,
            FlockMode::Exclusive => libc::LOCK_EX | libc::LOCK_NB,
        };
        match flock_retry(file.as_raw_fd(), op, "flock(nonblocking)") {
            Ok(()) => Ok(Some(Self { file, mode })),
            Err(FluxError::Io { ref source, .. })
                if source.kind() == io::ErrorKind::WouldBlock =>
            {
                Ok(None)
            }
            Err(e) => Err(e),
        }
    }

    #[inline]
    pub fn mode(&self) -> FlockMode {
        self.mode
    }
}

impl Drop for FlockGuard<'_> {
    fn drop(&mut self) {
        let _ = flock_retry(self.file.as_raw_fd(), libc::LOCK_UN, "flock(unlock)");
    }
}

fn flock_retry(fd: RawFd, op: libc::c_int, label: &'static str) -> Result<(), FluxError> {
    loop {
        // SAFETY: fd is a valid open file descriptor.
        let rc = unsafe { libc::flock(fd, op) };
        if rc == 0 {
            return Ok(());
        }
        let err = io::Error::last_os_error();
        if err.kind() == io::ErrorKind::Interrupted {
            continue;
        }
        return Err(FluxError::Io {
            op: label,
            source: err,
        });
    }
}

/// Maximum number of open/lock attempts when racing an unlink or replacement.
const MAX_LOCK_PATH_ATTEMPTS: usize = 16;

/// RAII guard for a hardened, path-opened advisory `flock(2)` lock.
///
/// Unlike [`FlockGuard`], `FileLock` owns the file descriptor opened from a path.
/// Opening rejects symlinks (`O_NOFOLLOW`), non-regular files (directories, FIFOs,
/// sockets, devices), and verifies after locking that the path still names the same
/// inode that was locked (retrying if the path was unlinked or replaced while waiting).
#[derive(Debug)]
pub struct FileLock {
    file: File,
    path: PathBuf,
    mode: FlockMode,
}

impl FileLock {
    /// Open `path` (creating it with mode `0o600` if needed) and acquire a blocking
    /// advisory lock, validating the opened inode against the current path.
    pub fn lock_path(path: impl AsRef<Path>, mode: FlockMode) -> Result<Self, FluxError> {
        let path = path.as_ref();
        match Self::acquire(path, mode, true)? {
            Some(lock) => Ok(lock),
            None => Err(FluxError::Io {
                op: "lock_path",
                source: io::Error::new(io::ErrorKind::Other, "blocking lock did not complete"),
            }),
        }
    }

    /// Open `path` (creating it with mode `0o600` if needed) and attempt to acquire a
    /// non-blocking advisory lock. Returns `Ok(None)` when another open file description
    /// currently holds a conflicting lock.
    pub fn try_lock_path(
        path: impl AsRef<Path>,
        mode: FlockMode,
    ) -> Result<Option<Self>, FluxError> {
        Self::acquire(path.as_ref(), mode, false)
    }

    /// The path this lock was opened from.
    #[inline]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// The advisory lock mode held by this guard.
    #[inline]
    pub fn mode(&self) -> FlockMode {
        self.mode
    }

    /// Borrow the underlying locked file descriptor.
    #[inline]
    pub fn as_file(&self) -> &File {
        &self.file
    }

    fn acquire(
        path: &Path,
        mode: FlockMode,
        blocking: bool,
    ) -> Result<Option<Self>, FluxError> {
        let cpath = path_to_cstring(path, "open(lock)")?;
        let access = match mode {
            FlockMode::Shared => libc::O_RDONLY | libc::O_CREAT,
            FlockMode::Exclusive => libc::O_RDWR | libc::O_CREAT,
        };
        let flags = access | libc::O_NOFOLLOW | libc::O_NONBLOCK;
        let lock_op = match (mode, blocking) {
            (FlockMode::Shared, true) => libc::LOCK_SH,
            (FlockMode::Shared, false) => libc::LOCK_SH | libc::LOCK_NB,
            (FlockMode::Exclusive, true) => libc::LOCK_EX,
            (FlockMode::Exclusive, false) => libc::LOCK_EX | libc::LOCK_NB,
        };

        for _ in 0..MAX_LOCK_PATH_ATTEMPTS {
            let fd = open_lock_fd(&cpath, flags)?;

            let fd_stat = match fstat_fd(fd) {
                Ok(st) => st,
                Err(e) => {
                    close_fd(fd);
                    return Err(e);
                }
            };
            if (fd_stat.st_mode & libc::S_IFMT) != libc::S_IFREG {
                close_fd(fd);
                return Err(FluxError::InvalidArg {
                    op: "open(lock)",
                    detail: format!("lock path {} is not a regular file", path.display()),
                });
            }

            match flock_retry(fd, lock_op, if blocking { "flock(lock_path)" } else { "flock(try_lock_path)" }) {
                Ok(()) => {}
                Err(FluxError::Io { ref source, .. })
                    if !blocking && source.kind() == io::ErrorKind::WouldBlock =>
                {
                    close_fd(fd);
                    return Ok(None);
                }
                Err(e) => {
                    close_fd(fd);
                    return Err(e);
                }
            }

            // The path may have been unlinked or replaced while this fd waited for the lock.
            let path_stat = match lstat_path(&cpath) {
                Ok(Some(st)) => st,
                Ok(None) => {
                    close_fd(fd);
                    continue;
                }
                Err(e) => {
                    close_fd(fd);
                    return Err(e);
                }
            };
            if path_stat.st_dev != fd_stat.st_dev || path_stat.st_ino != fd_stat.st_ino {
                close_fd(fd);
                continue;
            }

            // SAFETY: `fd` is a valid open descriptor whose ownership transfers to `File`.
            let file = unsafe { File::from_raw_fd(fd) };
            return Ok(Some(Self {
                file,
                path: path.to_path_buf(),
                mode,
            }));
        }

        Err(FluxError::Io {
            op: "lock_path",
            source: io::Error::from_raw_os_error(libc::EAGAIN),
        })
    }
}

impl Drop for FileLock {
    fn drop(&mut self) {
        let _ = flock_retry(self.file.as_raw_fd(), libc::LOCK_UN, "flock(unlock)");
    }
}

fn open_lock_fd(cpath: &CString, flags: libc::c_int) -> Result<RawFd, FluxError> {
    loop {
        // SAFETY: `cpath` is a valid NUL-terminated path string.
        let fd = unsafe { libc::open(cpath.as_ptr(), flags, 0o600 as libc::c_uint) };
        if fd >= 0 {
            return Ok(fd);
        }
        let err = io::Error::last_os_error();
        if err.kind() == io::ErrorKind::Interrupted {
            continue;
        }
        return Err(FluxError::Io {
            op: "open(lock)",
            source: err,
        });
    }
}

fn fstat_fd(fd: RawFd) -> Result<libc::stat, FluxError> {
    // SAFETY: an all-zero `stat` is a valid initialization before fstat fills it.
    let mut st: libc::stat = unsafe { std::mem::zeroed() };
    loop {
        // SAFETY: `fd` is a valid open descriptor and `st` is writable.
        let rc = unsafe { libc::fstat(fd, &mut st) };
        if rc == 0 {
            return Ok(st);
        }
        let err = io::Error::last_os_error();
        if err.kind() == io::ErrorKind::Interrupted {
            continue;
        }
        return Err(FluxError::Io {
            op: "fstat(lock)",
            source: err,
        });
    }
}

fn lstat_path(cpath: &CString) -> Result<Option<libc::stat>, FluxError> {
    // SAFETY: an all-zero `stat` is a valid initialization before lstat fills it.
    let mut st: libc::stat = unsafe { std::mem::zeroed() };
    loop {
        // SAFETY: `cpath` is a valid NUL-terminated path string and `st` is writable.
        let rc = unsafe { libc::lstat(cpath.as_ptr(), &mut st) };
        if rc == 0 {
            return Ok(Some(st));
        }
        let err = io::Error::last_os_error();
        if err.kind() == io::ErrorKind::Interrupted {
            continue;
        }
        if err.raw_os_error() == Some(libc::ENOENT) {
            return Ok(None);
        }
        return Err(FluxError::Io {
            op: "lstat(lock)",
            source: err,
        });
    }
}

fn close_fd(fd: RawFd) {
    // SAFETY: `fd` is an open descriptor owned by this call path.
    unsafe {
        let _ = libc::close(fd);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::symlink;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{Duration, Instant};

    static TEST_SEQ: AtomicU64 = AtomicU64::new(0);

    fn temp_path(tag: &str) -> PathBuf {
        let id = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "superalloy_flux_lock_test_{}_{}_{}",
            std::process::id(),
            tag,
            id
        ))
    }

    fn stat_inode(path: &Path) -> (libc::dev_t, libc::ino_t) {
        let cpath = path_to_cstring(path, "test").expect("cstring");
        // SAFETY: zeroed stat is valid for lstat to fill.
        let mut st: libc::stat = unsafe { std::mem::zeroed() };
        // SAFETY: `cpath` is valid and `st` is writable.
        let rc = unsafe { libc::lstat(cpath.as_ptr(), &mut st) };
        assert_eq!(rc, 0, "lstat failed for {}", path.display());
        (st.st_dev, st.st_ino)
    }

    struct Cleanup(PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn lock_path_rejects_symlink() {
        let target = temp_path("symlink_target");
        let link = temp_path("symlink_link");
        let _cleanup_target = Cleanup(target.clone());
        let _cleanup_link = Cleanup(link.clone());
        std::fs::write(&target, b"target").expect("write target");
        symlink(&target, &link).expect("symlink");

        let err = FileLock::try_lock_path(&link, FlockMode::Exclusive)
            .expect_err("symlink lock path must be rejected");
        match err {
            FluxError::Io { source, .. } => {
                assert_eq!(source.raw_os_error(), Some(libc::ELOOP));
            }
            other => panic!("expected Io(ELOOP), got {other:?}"),
        }
    }

    #[test]
    fn lock_path_rejects_directory() {
        let dir = temp_path("dir");
        let _cleanup = Cleanup(dir.clone());
        std::fs::create_dir_all(&dir).expect("create dir");

        let res = FileLock::try_lock_path(&dir, FlockMode::Exclusive);
        assert!(res.is_err(), "directory lock path must be rejected");
        let res_shared = FileLock::lock_path(&dir, FlockMode::Shared);
        assert!(res_shared.is_err(), "directory lock path must be rejected");
    }

    #[test]
    fn lock_path_rejects_fifo_without_blocking() {
        let fifo = temp_path("fifo");
        let _cleanup = Cleanup(fifo.clone());
        let cfifo = path_to_cstring(&fifo, "test").expect("cstring");
        // SAFETY: `cfifo` is a valid NUL-terminated path.
        let rc = unsafe { libc::mkfifo(cfifo.as_ptr(), 0o600) };
        assert_eq!(rc, 0, "mkfifo failed: {}", io::Error::last_os_error());

        let start = Instant::now();
        let res = FileLock::try_lock_path(&fifo, FlockMode::Exclusive);
        assert!(res.is_err(), "FIFO lock path must be rejected");
        assert!(res.expect_err("fifo rejected").to_string().contains("regular file"));
        assert!(
            start.elapsed() < Duration::from_secs(2),
            "FIFO lock attempt must not block"
        );
    }

    #[test]
    fn lock_path_recovers_from_unlinked_replacement() {
        let path = temp_path("race");
        let _cleanup = Cleanup(path.clone());
        std::fs::write(&path, b"old").expect("write old");

        let first = FileLock::try_lock_path(&path, FlockMode::Exclusive)
            .expect("try_lock_path")
            .expect("first lock should succeed");

        let waiter_path = path.clone();
        let handle = std::thread::spawn(move || FileLock::lock_path(&waiter_path, FlockMode::Exclusive));
        // Give the waiter time to open the old inode and block on flock.
        std::thread::sleep(Duration::from_millis(150));

        // Replace the path with a brand-new inode while the waiter is blocked.
        std::fs::remove_file(&path).expect("unlink old");
        std::fs::write(&path, b"new").expect("write new");
        let new_inode = stat_inode(&path);

        drop(first);
        let waiter = handle.join().expect("thread join").expect("lock_path retry");

        let (dev, ino) = stat_inode(waiter.path());
        assert_eq!((dev, ino), new_inode, "recovered lock must be on the new inode");
        let fd_meta = waiter.as_file().metadata().expect("metadata");
        use std::os::unix::fs::MetadataExt;
        assert_eq!(
            (fd_meta.dev() as libc::dev_t, fd_meta.ino() as libc::ino_t),
            new_inode
        );
        assert_eq!(waiter.mode(), FlockMode::Exclusive);

        // The waiter still holds the lock on the current path.
        let contended = FileLock::try_lock_path(&path, FlockMode::Exclusive).expect("try_lock");
        assert!(contended.is_none(), "lock must be held after recovery");
        drop(waiter);
        let reacquired = FileLock::try_lock_path(&path, FlockMode::Exclusive)
            .expect("try_lock")
            .expect("lock should be available after drop");
        assert_eq!(reacquired.mode(), FlockMode::Exclusive);
    }

    #[test]
    fn lock_path_mutual_exclusion_and_reacquire() {
        let path = temp_path("mutex");
        let _cleanup = Cleanup(path.clone());

        let a = FileLock::try_lock_path(&path, FlockMode::Exclusive)
            .expect("a")
            .expect("a lock");
        assert_eq!(a.path(), path.as_path());
        assert!(FileLock::try_lock_path(&path, FlockMode::Exclusive)
            .expect("b")
            .is_none());
        drop(a);

        let shared_1 = FileLock::try_lock_path(&path, FlockMode::Shared)
            .expect("shared_1")
            .expect("shared lock 1");
        let shared_2 = FileLock::try_lock_path(&path, FlockMode::Shared)
            .expect("shared_2")
            .expect("shared lock 2");
        assert_eq!(shared_1.mode(), FlockMode::Shared);
        assert!(FileLock::try_lock_path(&path, FlockMode::Exclusive)
            .expect("excl blocked")
            .is_none());
        drop(shared_1);
        drop(shared_2);

        let exclusive = FileLock::try_lock_path(&path, FlockMode::Exclusive)
            .expect("exclusive reacquire")
            .expect("exclusive should succeed after shared guards drop");
        assert_eq!(exclusive.mode(), FlockMode::Exclusive);
    }
}
