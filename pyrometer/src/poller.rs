//! Local and agentless-SSH polling for `superalloy top`.

use std::io::{Read, Write};
use std::process::{Command, ExitStatus, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::Sender;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Context, anyhow, bail};

use crate::config::NodeConfig;
use crate::parse::{build_macos_probe_script, parse_macos_probe_output};
use crate::sample::Sample;

/// Hard timeout for one local or remote probe invocation, in seconds.
pub const POLL_TIMEOUT_SECS: u64 = 12;
/// Minimum poll interval accepted by the pool, in milliseconds.
const MIN_INTERVAL_MS: u64 = 100;

/// Event emitted by the poller threads.
#[derive(Debug, Clone)]
pub enum PollEvent {
    Sample { node: String, sample: Sample },
    Error { node: String, error: String },
}

/// Polls a single node once: local via `sh -c`, remote via SSH `sh -s`.
///
/// `start_instant` is the shared epoch used to stamp `Sample::monotonic_ms`;
/// pass a fixed instant captured when the monitor started.
pub fn poll_node_once(node: &NodeConfig, start_instant: Instant) -> anyhow::Result<Sample> {
    let script = build_macos_probe_script(node.metrics_url.as_deref());
    let captured = if node.is_local() {
        let mut cmd = Command::new("sh");
        cmd.arg("-c").arg(&script);
        run_command(cmd, None)?
    } else {
        let host = node
            .host
            .as_deref()
            .ok_or_else(|| anyhow!("remote node {:?} has no host", node.name))?;
        let mut cmd = Command::new("ssh");
        cmd.args(["-o", "BatchMode=yes"]);
        cmd.args(["-o", "ConnectTimeout=5"]);
        cmd.args(["-o", "ServerAliveInterval=5"]);
        cmd.args(["-o", "ControlMaster=auto"]);
        cmd.args(["-o", "ControlPersist=60"]);
        cmd.arg("-o")
            .arg(format!("ControlPath={}", control_path()));
        if let Some(port) = node.port {
            cmd.arg("-p").arg(port.to_string());
        }
        if let Some(identity) = &node.identity {
            cmd.args(["-o", "IdentitiesOnly=yes"]);
            cmd.arg("-i").arg(identity);
        }
        let target = match node.user.as_deref() {
            Some(user) if !user.is_empty() => format!("{user}@{host}"),
            _ => host.to_string(),
        };
        cmd.arg(target);
        // The compound probe runs on the remote host and curls its own
        // metrics_url, so the URL never needs to be reachable from this machine.
        cmd.arg("sh").arg("-s");
        run_command(cmd, Some(&script))?
    };

    if !captured.status.success() {
        let stderr = String::from_utf8_lossy(&captured.stderr);
        let detail = stderr.trim();
        if detail.is_empty() {
            bail!("{} probe exited with status {}", node.name, captured.status);
        }
        bail!("{} probe failed: {detail}", node.name);
    }

    let timestamp_unix = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .context("system clock is before the unix epoch")?
        .as_secs();
    let monotonic_ms = start_instant.elapsed().as_millis().min(u64::MAX as u128) as u64;
    let raw = String::from_utf8_lossy(&captured.stdout);
    Ok(parse_macos_probe_output(&raw, timestamp_unix, monotonic_ms))
}

/// Maximum safe `sun_path` length on macOS (`sizeof(sockaddr_un.sun_path) - 1`).
const MAX_UNIX_SOCKET_PATH: usize = 103;
/// OpenSSH expands `%C` (2 chars) to a 40-char SHA-1 hex digest (+38) and
/// appends a `.XXXXXXXXXXXXXXXX` (17-char) temp suffix while binding.
const SSH_CONTROL_PATH_EXPANSION_BYTES: usize = 38 + 17;

fn fits_unix_socket_limit(candidate: &str) -> bool {
    candidate.len() + SSH_CONTROL_PATH_EXPANSION_BYTES <= MAX_UNIX_SOCKET_PATH
}

#[cfg(unix)]
fn is_private_owned_dir(dir: &std::path::Path, expected_uid: Option<u32>) -> bool {
    use std::os::unix::fs::MetadataExt;
    let Ok(meta) = std::fs::symlink_metadata(dir) else {
        return false;
    };
    if meta.file_type().is_symlink() || !meta.is_dir() {
        return false;
    }
    if let Some(uid) = expected_uid
        && meta.uid() != uid
    {
        return false;
    }
    (meta.mode() & 0o077) == 0
}

#[cfg(not(unix))]
fn is_private_owned_dir(dir: &std::path::Path, _expected_uid: Option<u32>) -> bool {
    dir.is_dir()
}

#[cfg(unix)]
fn ensure_private_dir(dir: &std::path::Path, expected_uid: Option<u32>) -> bool {
    use std::os::unix::fs::{MetadataExt, PermissionsExt};
    if std::fs::symlink_metadata(dir).is_err() {
        if std::fs::create_dir_all(dir).is_err() {
            return false;
        }
        let _ = std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o700));
    }
    let Ok(meta) = std::fs::symlink_metadata(dir) else {
        return false;
    };
    if meta.file_type().is_symlink() || !meta.is_dir() {
        return false;
    }
    if let Some(uid) = expected_uid
        && meta.uid() != uid
    {
        return false;
    }
    if (meta.mode() & 0o077) != 0 {
        let _ = std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o700));
    }
    is_private_owned_dir(dir, expected_uid)
}

#[cfg(not(unix))]
fn ensure_private_dir(dir: &std::path::Path, _expected_uid: Option<u32>) -> bool {
    std::fs::create_dir_all(dir).is_ok()
}

#[cfg(unix)]
fn infer_current_uid(home_dir: Option<&std::path::Path>, temp_dir: &std::path::Path) -> Option<u32> {
    use std::os::unix::fs::MetadataExt;
    if let Some(home) = home_dir
        && let Ok(meta) = std::fs::metadata(home)
    {
        return Some(meta.uid());
    }
    if temp_dir != std::path::Path::new("/tmp")
        && let Ok(meta) = std::fs::metadata(temp_dir)
        && (meta.mode() & 0o077) == 0
    {
        return Some(meta.uid());
    }
    None
}

#[cfg(not(unix))]
fn infer_current_uid(_home_dir: Option<&std::path::Path>, _temp_dir: &std::path::Path) -> Option<u32> {
    None
}

fn control_path_for_dirs(
    temp_dir: &std::path::Path,
    home_dir: Option<&std::path::Path>,
    uid: Option<u32>,
) -> String {
    let temp_candidate = temp_dir.join("pyro-%C").to_string_lossy().into_owned();
    if fits_unix_socket_limit(&temp_candidate) && is_private_owned_dir(temp_dir, uid) {
        return temp_candidate;
    }
    if let Some(home) = home_dir {
        let ssh_dir = home.join(".ssh");
        let ssh_candidate = ssh_dir.join("pyro-%C").to_string_lossy().into_owned();
        if fits_unix_socket_limit(&ssh_candidate) && ensure_private_dir(&ssh_dir, uid) {
            return ssh_candidate;
        }
    }
    if let Some(u) = uid {
        let private_tmp = std::path::PathBuf::from(format!("/tmp/sp-{u}"));
        let private_candidate = private_tmp.join("pyro-%C").to_string_lossy().into_owned();
        if fits_unix_socket_limit(&private_candidate) && ensure_private_dir(&private_tmp, Some(u)) {
            return private_candidate;
        }
    }
    "/tmp/pyro-%C".to_string()
}

fn control_path() -> String {
    // `%C` is an ssh ControlPath token hashing local host, remote host, port,
    // and user, keeping the socket name short and unique per target.
    let temp_dir = std::env::temp_dir();
    let home_dir = std::env::var_os("HOME").map(std::path::PathBuf::from);
    let uid = infer_current_uid(home_dir.as_deref(), &temp_dir);
    control_path_for_dirs(&temp_dir, home_dir.as_deref(), uid)
}

struct Captured {
    status: ExitStatus,
    stdout: Vec<u8>,
    stderr: Vec<u8>,
}

fn run_command(mut cmd: Command, stdin_data: Option<&str>) -> anyhow::Result<Captured> {
    cmd.stdin(if stdin_data.is_some() {
        Stdio::piped()
    } else {
        Stdio::null()
    });
    cmd.stdout(Stdio::piped());
    cmd.stderr(Stdio::piped());

    let mut child = cmd.spawn().context("failed to spawn poll command")?;
    if let Some(data) = stdin_data {
        if let Some(mut stdin) = child.stdin.take() {
            // Ignore write errors here: an ssh failure is reported through the
            // exit status and stderr below.
            let _ = stdin.write_all(data.as_bytes());
            // Dropping stdin closes the pipe so `sh -s` sees EOF.
        }
    }

    let mut stdout_pipe = child
        .stdout
        .take()
        .ok_or_else(|| anyhow!("poll command has no stdout pipe"))?;
    let mut stderr_pipe = child
        .stderr
        .take()
        .ok_or_else(|| anyhow!("poll command has no stderr pipe"))?;
    let stdout_thread = thread::spawn(move || {
        let mut buf = Vec::new();
        let _ = stdout_pipe.read_to_end(&mut buf);
        buf
    });
    let stderr_thread = thread::spawn(move || {
        let mut buf = Vec::new();
        let _ = stderr_pipe.read_to_end(&mut buf);
        buf
    });

    let deadline = Instant::now() + Duration::from_secs(POLL_TIMEOUT_SECS);
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    bail!("poll command timed out after {POLL_TIMEOUT_SECS}s");
                }
                thread::sleep(Duration::from_millis(10));
            }
            Err(err) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(err).context("failed to wait for poll command");
            }
        }
    };
    let stdout = stdout_thread.join().unwrap_or_default();
    let stderr = stderr_thread.join().unwrap_or_default();
    Ok(Captured {
        status,
        stdout,
        stderr,
    })
}

/// Converts a poll interval in seconds to clamped milliseconds.
pub fn interval_to_ms(interval_secs: f64) -> u64 {
    if !interval_secs.is_finite() || interval_secs <= 0.0 {
        return MIN_INTERVAL_MS;
    }
    let ms = (interval_secs * 1000.0).round();
    if ms >= u64::MAX as f64 {
        u64::MAX
    } else {
        (ms as u64).max(MIN_INTERVAL_MS)
    }
}

struct Worker {
    stop: Arc<AtomicBool>,
    handle: JoinHandle<()>,
}

/// Background thread pool polling every configured node and emitting [`PollEvent`]s.
///
/// The interval, pause state, and stop flag are shared atomics so the UI can
/// adjust them without restarting the pool; [`PollerPool::reconfigure`] swaps
/// the node list for live config hot-reload.
pub struct PollerPool {
    tx: Sender<PollEvent>,
    pub interval_ms: Arc<AtomicU64>,
    pub paused: Arc<AtomicBool>,
    pub stop: Arc<AtomicBool>,
    workers: Vec<Worker>,
}

impl PollerPool {
    /// Spawns one background poller thread per node.
    pub fn new(nodes: Vec<NodeConfig>, tx: Sender<PollEvent>, interval_secs: f64) -> Self {
        let mut pool = Self {
            tx,
            interval_ms: Arc::new(AtomicU64::new(interval_to_ms(interval_secs))),
            paused: Arc::new(AtomicBool::new(false)),
            stop: Arc::new(AtomicBool::new(false)),
            workers: Vec::new(),
        };
        pool.spawn_nodes(&nodes);
        pool
    }

    fn spawn_nodes(&mut self, nodes: &[NodeConfig]) {
        for node in nodes {
            let worker_stop = Arc::new(AtomicBool::new(false));
            let tx = self.tx.clone();
            let interval_ms = Arc::clone(&self.interval_ms);
            let paused = Arc::clone(&self.paused);
            let pool_stop = Arc::clone(&self.stop);
            let stop = Arc::clone(&worker_stop);
            let node = node.clone();
            let handle = thread::Builder::new()
                .name(format!("poller-{}", node.name))
                .spawn(move || worker_loop(node, tx, interval_ms, paused, pool_stop, stop));
            if let Ok(handle) = handle {
                self.workers.push(Worker {
                    stop: worker_stop,
                    handle,
                });
            }
        }
    }

    /// A clone of the event sender for additional consumers.
    pub fn sender(&self) -> Sender<PollEvent> {
        self.tx.clone()
    }

    /// Updates the poll interval for every running worker.
    pub fn set_interval_secs(&self, interval_secs: f64) {
        self.interval_ms
            .store(interval_to_ms(interval_secs), Ordering::Relaxed);
    }

    /// Current poll interval in seconds.
    pub fn interval_secs(&self) -> f64 {
        self.interval_ms.load(Ordering::Relaxed) as f64 / 1000.0
    }

    /// Pauses or resumes polling without stopping the worker threads.
    pub fn set_paused(&self, paused: bool) {
        self.paused.store(paused, Ordering::Relaxed);
    }

    /// Pauses polling.
    pub fn pause(&self) {
        self.set_paused(true);
    }

    /// Resumes polling.
    pub fn resume(&self) {
        self.set_paused(false);
    }

    /// Whether polling is currently paused.
    pub fn is_paused(&self) -> bool {
        self.paused.load(Ordering::Relaxed)
    }

    /// Stops every worker thread without waiting for in-flight probes.
    ///
    /// Detached workers exit as soon as their current probe finishes and never
    /// emit late events, so the UI thread cannot block for up to
    /// [`POLL_TIMEOUT_SECS`] during quit.
    pub fn stop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        self.detach_workers();
    }

    fn detach_workers(&mut self) {
        for worker in self.workers.drain(..) {
            worker.stop.store(true, Ordering::Relaxed);
            drop(worker.handle);
        }
    }

    /// Replaces the polled node set for live config hot-reload.
    ///
    /// Stale workers are detached rather than joined so reconfigure returns
    /// immediately even while a probe is in flight.
    pub fn reconfigure(&mut self, nodes: Vec<NodeConfig>) {
        self.detach_workers();
        if self.stop.load(Ordering::Relaxed) {
            return;
        }
        self.spawn_nodes(&nodes);
    }
}

impl Drop for PollerPool {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        for worker in &self.workers {
            worker.stop.store(true, Ordering::Relaxed);
        }
    }
}

fn worker_loop(
    node: NodeConfig,
    tx: Sender<PollEvent>,
    interval_ms: Arc<AtomicU64>,
    paused: Arc<AtomicBool>,
    pool_stop: Arc<AtomicBool>,
    stop: Arc<AtomicBool>,
) {
    let start = Instant::now();
    loop {
        if is_stopped(&pool_stop, &stop) {
            break;
        }
        if !paused.load(Ordering::Relaxed) {
            let cycle_start = Instant::now();
            let result = poll_node_once(&node, start);
            if is_stopped(&pool_stop, &stop) {
                break;
            }
            let event = match result {
                Ok(sample) => PollEvent::Sample {
                    node: node.name.clone(),
                    sample,
                },
                Err(err) => PollEvent::Error {
                    node: node.name.clone(),
                    error: format!("{err:#}"),
                },
            };
            if tx.send(event).is_err() {
                break;
            }
            if !wait_for_cycle(
                cycle_start,
                &pool_stop,
                &stop,
                &paused,
                &interval_ms,
            ) {
                break;
            }
        } else {
            thread::sleep(Duration::from_millis(50));
        }
    }
}

fn is_stopped(pool_stop: &AtomicBool, worker_stop: &AtomicBool) -> bool {
    pool_stop.load(Ordering::Relaxed) || worker_stop.load(Ordering::Relaxed)
}

fn wait_for_cycle(
    cycle_start: Instant,
    pool_stop: &AtomicBool,
    worker_stop: &AtomicBool,
    paused: &AtomicBool,
    interval_ms: &AtomicU64,
) -> bool {
    loop {
        if is_stopped(pool_stop, worker_stop) {
            return false;
        }
        if paused.load(Ordering::Relaxed) {
            // Hold off until resumed; an immediate poll follows on resume.
            thread::sleep(Duration::from_millis(50));
            continue;
        }
        let interval = Duration::from_millis(interval_ms.load(Ordering::Relaxed).max(MIN_INTERVAL_MS));
        let elapsed = cycle_start.elapsed();
        if elapsed >= interval {
            return true;
        }
        let remaining = interval - elapsed;
        thread::sleep(remaining.min(Duration::from_millis(50)));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc::channel;

    #[test]
    fn interval_conversion_clamps() {
        assert_eq!(interval_to_ms(0.0), MIN_INTERVAL_MS);
        assert_eq!(interval_to_ms(-2.0), MIN_INTERVAL_MS);
        assert_eq!(interval_to_ms(f64::NAN), MIN_INTERVAL_MS);
        assert_eq!(interval_to_ms(f64::INFINITY), MIN_INTERVAL_MS);
        assert_eq!(interval_to_ms(0.5), 500);
        assert_eq!(interval_to_ms(1.0), 1000);
        assert_eq!(interval_to_ms(2.5), 2500);
    }

    #[test]
    fn control_path_fits_macos_unix_socket_limit() {
        let path = control_path();
        assert!(path.contains("%C"));
        assert!(
            fits_unix_socket_limit(&path),
            "control path {path:?} would exceed macOS sun_path limit after SSH %C expansion"
        );

        let long_macos_tmpdir =
            std::path::Path::new("/var/folders/zz/zyxvpxvq6csfxvn_n0000000000000/T");
        let test_home = std::path::PathBuf::from(format!("/tmp/ph-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&test_home);
        #[cfg(unix)]
        let uid = {
            use std::os::unix::fs::MetadataExt;
            std::fs::metadata(&test_home).ok().map(|m| m.uid())
        };
        #[cfg(not(unix))]
        let uid = None;

        // Long $TMPDIR + short $HOME prefers private 0700 $HOME/.ssh/pyro-%C over shared /tmp.
        let home_pick = control_path_for_dirs(long_macos_tmpdir, Some(&test_home), uid);
        assert_eq!(
            home_pick,
            test_home.join(".ssh").join("pyro-%C").to_string_lossy()
        );
        assert!(fits_unix_socket_limit(&home_pick));
        assert!(is_private_owned_dir(&test_home.join(".ssh"), uid));
        let _ = std::fs::remove_dir_all(&test_home);

        // Long $TMPDIR + long $HOME falls back to private 0700 /tmp/sp-<uid>/pyro-%C (not bare /tmp).
        let long_home = std::path::Path::new(
            "/Users/very-long-username-exceeding-macos-sun-path-limit",
        );
        let uid_pick = control_path_for_dirs(long_macos_tmpdir, Some(long_home), uid);
        assert!(fits_unix_socket_limit(&uid_pick));
        if let Some(u) = uid {
            assert_eq!(uid_pick, format!("/tmp/sp-{u}/pyro-%C"));
            assert!(is_private_owned_dir(
                std::path::Path::new(&format!("/tmp/sp-{u}")),
                Some(u)
            ));
        }
    }

    #[test]
    fn pool_reconfigure_pause_and_stop_are_clean() {
        let (tx, rx) = channel();
        let mut pool = PollerPool::new(Vec::new(), tx, 1.0);
        assert_eq!(pool.interval_ms.load(Ordering::Relaxed), 1000);
        pool.set_interval_secs(2.5);
        assert_eq!(pool.interval_ms.load(Ordering::Relaxed), 2500);
        assert!((pool.interval_secs() - 2.5).abs() < 1e-9);

        pool.pause();
        assert!(pool.is_paused());
        pool.resume();
        assert!(!pool.is_paused());

        pool.reconfigure(Vec::new());
        let _events = pool.sender();
        pool.stop();
        assert!(pool.stop.load(Ordering::Relaxed));
        drop(rx);
    }
}
