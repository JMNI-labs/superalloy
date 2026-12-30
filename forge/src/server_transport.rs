//! HTTP server transport hardening (`#1285`, `#1299`, `#1326`, `#1451`).
//!
//! Provides:
//! - [`ServerTransportConfig`]: production defaults for write-progress, keepalive, connection
//!   caps, WebSocket caps/idle timeout, and bounded shutdown drain.
//! - [`TrackedStream`]: `TcpStream` wrapper with `TCP_NODELAY`, OS TCP keepalive, a connection
//!   admission permit, and a write-progress deadline so a dead peer that stops reading cannot
//!   pin a response stream (and its request admission/generation handles) forever.
//! - [`TrackedListener`]: `axum::serve::Listener` implementation bounding concurrent TCP
//!   connections and configuring each accepted stream.
//! - [`ServerState`]: shared server state holding the retained shutdown `watch` channel, the
//!   WebSocket admission semaphore, and CSPRNG ID helpers.

use std::io;
use std::net::SocketAddr;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::Duration;

use axum::serve::Listener;
use tokio::io::{AsyncRead, AsyncWrite, ReadBuf};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::{OwnedSemaphorePermit, Semaphore, watch};
use tokio::time::Sleep;

/// Transport-level resilience configuration for the HTTP server.
#[derive(Debug, Clone)]
pub struct ServerTransportConfig {
    /// Maximum time a response write may make zero progress before the stream is torn down.
    pub write_progress_timeout: Duration,
    /// TCP keepalive idle time before probing a silent peer.
    pub tcp_keepalive_idle: Duration,
    /// TCP keepalive probe interval.
    pub tcp_keepalive_interval: Duration,
    /// Number of unacknowledged keepalive probes before the kernel drops the peer.
    pub tcp_keepalive_retries: u32,
    /// Maximum concurrent accepted TCP connections.
    pub max_connections: usize,
    /// Maximum concurrent `GET /v1/responses` WebSocket connections.
    pub max_ws_connections: usize,
    /// Maximum idle time between client WebSocket frames before the socket is closed.
    pub ws_idle_timeout: Duration,
    /// Maximum time to wait for in-flight HTTP connections to drain on shutdown.
    pub shutdown_grace: Duration,
    /// Explicit browser-origin allowlist (in addition to loopback origins).
    pub allowed_origins: Vec<String>,
    /// Maximum time a generation request may wait for admission / first token before it is
    /// cancelled and rejected with `504 Gateway Timeout` (`queue_timeout`).
    pub queue_timeout: Option<Duration>,
    /// Maximum wall-clock duration for a single HTTP generation request before it is
    /// cancelled and rejected with `504 Gateway Timeout` (`request_timeout`).
    pub request_timeout: Option<Duration>,
}

impl Default for ServerTransportConfig {
    fn default() -> Self {
        Self {
            write_progress_timeout: Duration::from_secs(30),
            tcp_keepalive_idle: Duration::from_secs(30),
            tcp_keepalive_interval: Duration::from_secs(10),
            tcp_keepalive_retries: 3,
            max_connections: 1024,
            max_ws_connections: 64,
            ws_idle_timeout: Duration::from_secs(300),
            shutdown_grace: Duration::from_secs(15),
            allowed_origins: Vec::new(),
            queue_timeout: None,
            request_timeout: None,
        }
    }
}

/// Shared server-wide state: transport config, retained shutdown watch, and WS admission cap.
pub struct ServerState {
    pub config: ServerTransportConfig,
    shutdown_tx: watch::Sender<bool>,
    /// Retained receiver kept alive for the lifetime of the server state so the watch value
    /// (and `send(true)`) is never lost when no route handler is currently subscribed.
    _shutdown_keepalive: watch::Receiver<bool>,
    ws_semaphore: Arc<Semaphore>,
    connection_semaphore: Arc<Semaphore>,
}

impl ServerState {
    pub fn new(config: ServerTransportConfig) -> Self {
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let ws_semaphore = Arc::new(Semaphore::new(config.max_ws_connections));
        let connection_semaphore = Arc::new(Semaphore::new(config.max_connections.max(1)));
        Self {
            config,
            shutdown_tx,
            _shutdown_keepalive: shutdown_rx,
            ws_semaphore,
            connection_semaphore,
        }
    }

    /// Broadcast shutdown to all current and future subscribers. Idempotent.
    pub fn trigger_shutdown(&self) {
        let _was = self.shutdown_tx.send_replace(true);
    }

    /// Subscribe to shutdown notifications. Late subscribers immediately observe `true` once
    /// shutdown has been triggered (retained watch value).
    pub fn subscribe_shutdown(&self) -> watch::Receiver<bool> {
        self.shutdown_tx.subscribe()
    }

    #[inline]
    pub fn is_shutdown(&self) -> bool {
        *self.shutdown_tx.borrow()
    }

    /// Attempt to reserve a WebSocket connection slot (`503` at the handler when exhausted).
    pub fn try_acquire_ws(&self) -> Result<OwnedSemaphorePermit, ()> {
        Arc::clone(&self.ws_semaphore)
            .try_acquire_owned()
            .map_err(|_| ())
    }

    #[cfg(test)]
    #[inline]
    pub fn ws_available_permits(&self) -> usize {
        self.ws_semaphore.available_permits()
    }

    #[inline]
    pub fn connection_semaphore(&self) -> Arc<Semaphore> {
        Arc::clone(&self.connection_semaphore)
    }
}

// ============================================================================
// OS socket options (zero external dependencies)
// ============================================================================

#[cfg(unix)]
mod sys {
    use std::os::raw::{c_int, c_void};

    pub type SockLen = u32;

    unsafe extern "C" {
        pub fn setsockopt(
            fd: c_int,
            level: c_int,
            optname: c_int,
            optval: *const c_void,
            optlen: SockLen,
        ) -> c_int;
    }

    #[cfg(target_os = "macos")]
    pub const SOL_SOCKET: c_int = 0xffff;
    #[cfg(target_os = "macos")]
    pub const SO_KEEPALIVE: c_int = 0x0008;
    #[cfg(target_os = "macos")]
    pub const IPPROTO_TCP: c_int = 6;
    #[cfg(target_os = "macos")]
    pub const TCP_KEEPALIVE: c_int = 0x10;
    #[cfg(target_os = "macos")]
    pub const TCP_KEEPINTVL: c_int = 0x101;
    #[cfg(target_os = "macos")]
    pub const TCP_KEEPCNT: c_int = 0x102;

    #[cfg(not(target_os = "macos"))]
    pub const SOL_SOCKET: c_int = 1;
    #[cfg(not(target_os = "macos"))]
    pub const SO_KEEPALIVE: c_int = 9;
    #[cfg(not(target_os = "macos"))]
    pub const IPPROTO_TCP: c_int = 6;
    #[cfg(not(target_os = "macos"))]
    pub const TCP_KEEPIDLE: c_int = 4;
    #[cfg(not(target_os = "macos"))]
    pub const TCP_KEEPINTVL: c_int = 5;
    #[cfg(not(target_os = "macos"))]
    pub const TCP_KEEPCNT: c_int = 6;
}

#[cfg(unix)]
fn set_sockopt_int(fd: std::os::raw::c_int, level: std::os::raw::c_int, opt: std::os::raw::c_int, val: std::os::raw::c_int) {
    unsafe {
        let _ = sys::setsockopt(
            fd,
            level,
            opt,
            (&val as *const std::os::raw::c_int).cast(),
            std::mem::size_of::<std::os::raw::c_int>() as sys::SockLen,
        );
    }
}

#[cfg(unix)]
fn duration_secs_c_int(d: Duration) -> std::os::raw::c_int {
    let secs = d.as_secs();
    if secs == 0 {
        1
    } else {
        secs.min(std::os::raw::c_int::MAX as u64) as std::os::raw::c_int
    }
}

#[cfg(unix)]
fn configure_socket_options(stream: &TcpStream, cfg: &ServerTransportConfig) {
    use std::os::unix::io::AsRawFd;
    let fd = stream.as_raw_fd();
    set_sockopt_int(fd, sys::SOL_SOCKET, sys::SO_KEEPALIVE, 1);
    #[cfg(target_os = "macos")]
    {
        set_sockopt_int(fd, sys::IPPROTO_TCP, sys::TCP_KEEPALIVE, duration_secs_c_int(cfg.tcp_keepalive_idle));
        set_sockopt_int(fd, sys::IPPROTO_TCP, sys::TCP_KEEPINTVL, duration_secs_c_int(cfg.tcp_keepalive_interval));
        set_sockopt_int(fd, sys::IPPROTO_TCP, sys::TCP_KEEPCNT, cfg.tcp_keepalive_retries.max(1).min(std::os::raw::c_int::MAX as u32) as std::os::raw::c_int);
    }
    #[cfg(not(target_os = "macos"))]
    {
        set_sockopt_int(fd, sys::IPPROTO_TCP, sys::TCP_KEEPIDLE, duration_secs_c_int(cfg.tcp_keepalive_idle));
        set_sockopt_int(fd, sys::IPPROTO_TCP, sys::TCP_KEEPINTVL, duration_secs_c_int(cfg.tcp_keepalive_interval));
        set_sockopt_int(fd, sys::IPPROTO_TCP, sys::TCP_KEEPCNT, cfg.tcp_keepalive_retries.max(1).min(std::os::raw::c_int::MAX as u32) as std::os::raw::c_int);
    }
}

#[cfg(not(unix))]
fn configure_socket_options(_stream: &TcpStream, _cfg: &ServerTransportConfig) {}

// ============================================================================
// TrackedStream
// ============================================================================

/// `TcpStream` wrapper with connection admission permit, keepalive, and a write-progress
/// deadline that terminates response writes when a dead peer stops reading.
pub struct TrackedStream {
    inner: TcpStream,
    _permit: OwnedSemaphorePermit,
    write_progress_timeout: Duration,
    write_deadline: Option<Pin<Box<Sleep>>>,
}

impl TrackedStream {
    pub fn new(stream: TcpStream, permit: OwnedSemaphorePermit, cfg: &ServerTransportConfig) -> Self {
        let _ = stream.set_nodelay(true);
        configure_socket_options(&stream, cfg);
        Self {
            inner: stream,
            _permit: permit,
            write_progress_timeout: cfg.write_progress_timeout,
            write_deadline: None,
        }
    }

    #[cfg(test)]
    pub fn write_progress_timeout(&self) -> Duration {
        self.write_progress_timeout
    }
}

impl AsyncRead for TrackedStream {
    fn poll_read(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        Pin::new(&mut self.inner).poll_read(cx, buf)
    }
}

impl AsyncWrite for TrackedStream {
    fn poll_write(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<io::Result<usize>> {
        let this = self.get_mut();
        match Pin::new(&mut this.inner).poll_write(cx, buf) {
            Poll::Ready(Ok(n)) => {
                if n > 0 {
                    this.write_deadline = None;
                }
                Poll::Ready(Ok(n))
            }
            Poll::Ready(Err(e)) => {
                this.write_deadline = None;
                Poll::Ready(Err(e))
            }
            Poll::Pending => {
                let timeout = this.write_progress_timeout;
                let deadline = this
                    .write_deadline
                    .get_or_insert_with(|| Box::pin(tokio::time::sleep(timeout)));
                match deadline.as_mut().poll(cx) {
                    Poll::Ready(()) => {
                        this.write_deadline = None;
                        Poll::Ready(Err(io::Error::new(
                            io::ErrorKind::TimedOut,
                            "HTTP response write progress timeout",
                        )))
                    }
                    Poll::Pending => Poll::Pending,
                }
            }
        }
    }

    fn poll_flush(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        let this = self.get_mut();
        Pin::new(&mut this.inner).poll_flush(cx)
    }

    fn poll_shutdown(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        let this = self.get_mut();
        Pin::new(&mut this.inner).poll_shutdown(cx)
    }
}

impl std::fmt::Debug for TrackedStream {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TrackedStream")
            .field("write_progress_timeout", &self.write_progress_timeout)
            .finish_non_exhaustive()
    }
}

// ============================================================================
// TrackedListener
// ============================================================================

/// `TcpListener` wrapper enforcing `max_connections` and producing [`TrackedStream`]s.
pub struct TrackedListener {
    listener: TcpListener,
    semaphore: Arc<Semaphore>,
    config: ServerTransportConfig,
}

impl TrackedListener {
    pub fn new(
        listener: TcpListener,
        semaphore: Arc<Semaphore>,
        config: ServerTransportConfig,
    ) -> Self {
        Self {
            listener,
            semaphore,
            config,
        }
    }
}

impl Listener for TrackedListener {
    type Io = TrackedStream;
    type Addr = SocketAddr;

    async fn accept(&mut self) -> (Self::Io, Self::Addr) {
        loop {
            match self.listener.accept().await {
                Ok((stream, addr)) => {
                    let permit = match Arc::clone(&self.semaphore).acquire_owned().await {
                        Ok(p) => p,
                        Err(_) => {
                            tokio::time::sleep(Duration::from_millis(50)).await;
                            continue;
                        }
                    };
                    let io = TrackedStream::new(stream, permit, &self.config);
                    return (io, addr);
                }
                Err(_) => {
                    tokio::time::sleep(Duration::from_millis(10)).await;
                }
            }
        }
    }

    fn local_addr(&self) -> io::Result<Self::Addr> {
        self.listener.local_addr()
    }
}

// ============================================================================
// CSPRNG helpers
// ============================================================================

/// Fill `out` with OS cryptographic random bytes.
pub fn fill_random_bytes(out: &mut [u8]) {
    #[cfg(target_os = "macos")]
    {
        unsafe extern "C" {
            fn arc4random_buf(buf: *mut std::ffi::c_void, nbytes: usize);
        }
        unsafe {
            arc4random_buf(out.as_mut_ptr().cast(), out.len());
        }
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        use std::io::Read;
        if let Ok(mut f) = std::fs::File::open("/dev/urandom") {
            let _ = f.read_exact(out);
        }
    }
    #[cfg(not(unix))]
    {
        // Non-Unix fallback: mix a monotonic counter and clock through a hasher.
        use std::collections::hash_map::RandomState;
        use std::hash::{BuildHasher, Hasher};
        use std::sync::atomic::{AtomicU64, Ordering};
        static FALLBACK_COUNTER: AtomicU64 = AtomicU64::new(1);
        for chunk in out.chunks_mut(8) {
            let mut h = RandomState::new().build_hasher();
            h.write_u64(FALLBACK_COUNTER.fetch_add(1, Ordering::Relaxed));
            if let Ok(d) = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH) {
                h.write_u128(d.as_nanos());
            }
            let bytes = h.finish().to_le_bytes();
            chunk.copy_from_slice(&bytes[..chunk.len()]);
        }
    }
}

/// CSPRNG random bytes encoded as lowercase hex.
pub fn random_hex(nbytes: usize) -> String {
    let mut buf = vec![0u8; nbytes];
    fill_random_bytes(&mut buf);
    hex::encode(buf)
}

/// Generate an opaque CSPRNG ID with the given prefix (e.g. `"chatcmpl-"`, `"resp_"`).
pub fn generated_id(prefix: &str) -> String {
    format!("{prefix}{}", random_hex(16))
}

/// Generate a hyphen-delimited CSPRNG ID (e.g. `"req-..."` for HTTP `x-request-id`).
pub fn generate_csprng_id(prefix: &str) -> String {
    format!("{prefix}-{}", random_hex(16))
}

/// CSPRNG-derived 64-bit seed for requests that omit `seed`.
pub fn random_u64() -> u64 {
    let mut buf = [0u8; 8];
    fill_random_bytes(&mut buf);
    u64::from_le_bytes(buf)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::AsyncWriteExt;
    use tokio::sync::Semaphore;

    #[test]
    fn server_transport_config_defaults_are_production_sane() {
        let cfg = ServerTransportConfig::default();
        assert_eq!(cfg.write_progress_timeout, Duration::from_secs(30));
        assert_eq!(cfg.tcp_keepalive_idle, Duration::from_secs(30));
        assert_eq!(cfg.tcp_keepalive_interval, Duration::from_secs(10));
        assert_eq!(cfg.tcp_keepalive_retries, 3);
        assert_eq!(cfg.max_connections, 1024);
        assert_eq!(cfg.max_ws_connections, 64);
        assert_eq!(cfg.ws_idle_timeout, Duration::from_secs(300));
        assert_eq!(cfg.shutdown_grace, Duration::from_secs(15));
        assert!(cfg.allowed_origins.is_empty());
        assert_eq!(cfg.queue_timeout, None);
        assert_eq!(cfg.request_timeout, None);
    }

    #[test]
    fn server_csprng_ids_are_unique_high_entropy_hex() {
        let mut seen = std::collections::HashSet::new();
        for _ in 0..512 {
            let id = generated_id("chatcmpl-");
            assert!(id.starts_with("chatcmpl-"));
            let suffix = &id["chatcmpl-".len()..];
            assert_eq!(suffix.len(), 32);
            assert!(suffix.chars().all(|c| c.is_ascii_hexdigit()));
            assert!(seen.insert(id));
        }
        for prefix in ["cmpl-", "resp_", "msg_", "call_"] {
            let id = generated_id(prefix);
            assert!(id.starts_with(prefix));
            assert!(id.len() >= prefix.len() + 32);
        }
        // Distinct random seeds.
        let seeds: std::collections::HashSet<u64> = (0..64).map(|_| random_u64()).collect();
        assert_eq!(seeds.len(), 64);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn server_tracked_stream_write_progress_timeout_fires_on_stalled_peer() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let client = tokio::net::TcpStream::connect(addr).await.unwrap();
        let (server_stream, _peer) = listener.accept().await.unwrap();
        // Keep `client` alive without reading so the server-side send buffer fills.
        let _client = client;

        let mut cfg = ServerTransportConfig::default();
        cfg.write_progress_timeout = Duration::from_millis(150);
        let sem = Arc::new(Semaphore::new(4));
        let permit = Arc::clone(&sem).acquire_owned().await.unwrap();
        let mut tracked = TrackedStream::new(server_stream, permit, &cfg);
        assert_eq!(tracked.write_progress_timeout(), Duration::from_millis(150));

        // Write until kernel buffers fill, then the pending write must time out.
        let payload = vec![0x5au8; 1 << 20];
        let start = std::time::Instant::now();
        let result = tokio::time::timeout(Duration::from_secs(10), async {
            let mut total = 0usize;
            loop {
                match tracked.write_all(&payload).await {
                    Ok(()) => {
                        total += payload.len();
                        if total > 256 * 1024 * 1024 {
                            return Ok::<(), io::Error>(());
                        }
                    }
                    Err(e) => return Err(e),
                }
            }
        })
        .await
        .expect("write should not hang beyond outer timeout");
        let err = result.expect_err("stalled peer write must fail with timeout");
        assert_eq!(err.kind(), io::ErrorKind::TimedOut);
        assert!(
            err.to_string().contains("write progress timeout"),
            "unexpected error: {err}"
        );
        assert!(start.elapsed() >= Duration::from_millis(120));
    }
}
