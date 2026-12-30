//! Authenticated TCP rendezvous, downward capacity convergence, and multi-rank `RankCoordinator`.

use std::io::{Read, Write};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, Shutdown, SocketAddr, TcpListener, TcpStream, UdpSocket};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use ed25519_dalek::VerifyingKey;
use serde::{Deserialize, Serialize};

use crate::coordinator::{RankConsensus, RankCoordinator};
use crate::error::LatticeError;
use crate::grant::{ControllerSet, GrantScope, SignedGrant};
use crate::rdma::RdmaDestination;
use crate::topology::{RankId, WorldTopology};

/// Protocol magic prefix for length-prefixed control frames.
pub const WIRE_MAGIC: [u8; 8] = *b"SALLAT01";
/// Maximum control-channel frame payload size (64 MiB).
pub const MAX_CONTROL_FRAME_BYTES: usize = 64 * 1024 * 1024;
/// Default control-channel I/O timeout.
pub const DEFAULT_CONTROL_TIMEOUT: Duration = Duration::from_secs(30);

/// Initial registration message sent from each rank to rank 0 at rendezvous.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RendezvousHello {
    pub rank: u32,
    pub world_size: u32,
    pub topology_fingerprint: [u8; 32],
    pub proposed_capacity_bytes: u64,
    /// Optional signed capability grant authenticating this launch.
    pub grant: Option<SignedGrant>,
    /// Data-plane TCP rail listen addresses advertised by this rank (ordered by rail index).
    pub rail_addrs: Vec<String>,
    /// Optional UC RDMA destinations advertised by this rank (flattened `[peer * rails + rail]`).
    pub rdma_destinations: Vec<RdmaDestination>,
}

/// Agreed rendezvous metadata broadcast by rank 0 to all participating ranks.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RendezvousWelcome {
    pub world_size: u32,
    pub topology_fingerprint: [u8; 32],
    /// Downward-converged KV/state capacity (`min` across all ranks).
    pub agreed_capacity_bytes: u64,
    /// Per-rank data-plane rail listen addresses (`all_rail_addrs[rank][rail]`).
    pub all_rail_addrs: Vec<Vec<String>>,
    /// Per-rank UC RDMA destinations (`all_rdma_destinations[rank]`).
    pub all_rdma_destinations: Vec<Vec<RdmaDestination>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
enum ControlMessage {
    Barrier {
        sequence: u64,
        rank: u32,
    },
    BarrierAck {
        sequence: u64,
    },
    ConsensusVote {
        rank: u32,
        sequence: u64,
        status_code: i32,
        completion_digest: [u8; 32],
    },
    ConsensusAgreed {
        sequence: u64,
        status_code: i32,
        completion_digest: [u8; 32],
    },
    Poison {
        sequence: u64,
        detail: String,
    },
    ControlPayload {
        len: u32,
    },
    Shutdown,
}

/// Optional cryptographic admission policy enforced during rendezvous.
#[derive(Debug, Clone)]
pub enum GrantPolicy {
    /// No grant required (useful for local/LAN microbenchmarks).
    Disabled,
    /// Require a valid [`SignedGrant`] signed by this controller verifying key.
    VerifyingKey {
        key: VerifyingKey,
        required_scope: GrantScope,
    },
    /// Require a valid [`SignedGrant`] signed by any key in this [`ControllerSet`].
    ControllerSet {
        controllers: ControllerSet,
        required_scope: GrantScope,
    },
}

/// Configuration for bootstrapping a multi-rank TCP rendezvous.
#[derive(Debug, Clone)]
pub struct RendezvousConfig {
    pub bind_or_connect: SocketAddr,
    pub timeout: Duration,
    pub grant_policy: GrantPolicy,
}

impl RendezvousConfig {
    pub fn new(bind_or_connect: SocketAddr) -> Self {
        Self {
            bind_or_connect,
            timeout: DEFAULT_CONTROL_TIMEOUT,
            grant_policy: GrantPolicy::Disabled,
        }
    }
}

/// Probe the local non-wildcard IP address the OS routes toward `target` via an ephemeral UDP
/// socket (zero network packets sent).
pub fn detect_routable_local_ip(target: SocketAddr) -> Result<IpAddr, LatticeError> {
    let bind_addr = match target {
        SocketAddr::V4(_) => SocketAddr::new(IpAddr::V4(Ipv4Addr::UNSPECIFIED), 0),
        SocketAddr::V6(_) => SocketAddr::new(IpAddr::V6(Ipv6Addr::UNSPECIFIED), 0),
    };
    let sock = UdpSocket::bind(bind_addr).map_err(|e| {
        LatticeError::Transport(format!("failed probing local IP for {target}: {e}"))
    })?;
    sock.connect(target).map_err(|e| {
        LatticeError::Transport(format!("failed routing probe to {target}: {e}"))
    })?;
    let local_ip = sock
        .local_addr()
        .map_err(|e| LatticeError::Transport(format!("failed reading probed local IP: {e}")))?
        .ip();
    if local_ip.is_unspecified() {
        return Err(LatticeError::Transport(
            "cannot determine non-wildcard local IP for lattice data plane".to_string(),
        ));
    }
    Ok(local_ip)
}

pub(crate) fn configure_control_stream(
    stream: &TcpStream,
    timeout: Duration,
) -> Result<(), LatticeError> {
    stream.set_nodelay(true)?;
    stream.set_read_timeout(Some(timeout))?;
    stream.set_write_timeout(Some(timeout))?;
    Ok(())
}

pub(crate) fn send_frame<T: Serialize>(stream: &mut TcpStream, msg: &T) -> Result<(), LatticeError> {
    let payload = serde_json::to_vec(msg)?;
    if payload.len() > MAX_CONTROL_FRAME_BYTES {
        return Err(LatticeError::Protocol(format!(
            "control frame length {} exceeds max {}",
            payload.len(),
            MAX_CONTROL_FRAME_BYTES
        )));
    }
    let mut header = [0u8; 12];
    header[..8].copy_from_slice(&WIRE_MAGIC);
    header[8..12].copy_from_slice(&(payload.len() as u32).to_le_bytes());
    stream.write_all(&header)?;
    stream.write_all(&payload)?;
    stream.flush()?;
    Ok(())
}

pub(crate) fn recv_frame<T: for<'de> Deserialize<'de>>(
    stream: &mut TcpStream,
) -> Result<T, LatticeError> {
    let mut header = [0u8; 12];
    stream.read_exact(&mut header)?;
    if header[..8] != WIRE_MAGIC {
        return Err(LatticeError::Protocol(
            "invalid lattice control wire magic".to_string(),
        ));
    }
    let len = u32::from_le_bytes([header[8], header[9], header[10], header[11]]) as usize;
    if len == 0 || len > MAX_CONTROL_FRAME_BYTES {
        return Err(LatticeError::Protocol(format!(
            "invalid control frame length {len}"
        )));
    }
    let mut buf = vec![0u8; len];
    stream.read_exact(&mut buf)?;
    Ok(serde_json::from_slice(&buf)?)
}

fn now_unix_s() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn verify_hello_grant(
    policy: &GrantPolicy,
    hello: &RendezvousHello,
    expected_world: u32,
) -> Result<(), LatticeError> {
    let (claims, required_scope) = match policy {
        GrantPolicy::Disabled => return Ok(()),
        GrantPolicy::VerifyingKey {
            key,
            required_scope,
        } => {
            let grant = hello.grant.as_ref().ok_or_else(|| {
                LatticeError::GrantVerification(format!(
                    "rank {} omitted required SignedGrant",
                    hello.rank
                ))
            })?;
            (grant.verify(key, now_unix_s())?, *required_scope)
        }
        GrantPolicy::ControllerSet {
            controllers,
            required_scope,
        } => {
            let grant = hello.grant.as_ref().ok_or_else(|| {
                LatticeError::GrantVerification(format!(
                    "rank {} omitted required SignedGrant",
                    hello.rank
                ))
            })?;
            (
                grant.verify_with_controllers(controllers, now_unix_s())?,
                *required_scope,
            )
        }
    };
    if claims.world_size != expected_world {
        return Err(LatticeError::GrantVerification(format!(
            "rank {} grant world_size {} != expected {expected_world}",
            hello.rank, claims.world_size
        )));
    }
    if !claims.allows_rank(RankId(hello.rank)) {
        return Err(LatticeError::GrantVerification(format!(
            "grant does not authorize rank {}",
            hello.rank
        )));
    }
    if !claims.allows_scope(required_scope) {
        return Err(LatticeError::GrantVerification(format!(
            "grant does not authorize scope {required_scope:?}"
        )));
    }
    Ok(())
}

/// Connect to `addr` with exponential backoff until `timeout` expires.
pub fn connect_with_retry(addr: SocketAddr, timeout: Duration) -> Result<TcpStream, LatticeError> {
    connect_with_retry_from(addr, None, timeout)
}

/// Connect to `addr`, optionally pinning the outgoing socket to `local_ip` (and its owning macOS
/// interface via `IP_BOUND_IF` so parallel `169.254.0.0/16` TB5 rails never collapse onto one link).
pub fn connect_with_retry_from(
    addr: SocketAddr,
    local_ip: Option<std::net::IpAddr>,
    timeout: Duration,
) -> Result<TcpStream, LatticeError> {
    let deadline = Instant::now() + timeout;
    let mut backoff = Duration::from_millis(25);
    let pin_v4 = match (addr, local_ip) {
        (SocketAddr::V4(remote_v4), Some(std::net::IpAddr::V4(src_v4)))
            if !src_v4.is_unspecified() && !src_v4.is_loopback() =>
        {
            Some((remote_v4, src_v4))
        }
        _ => None,
    };
    loop {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Err(LatticeError::Timeout {
                operation: format!("tcp_connect({addr})"),
                elapsed_ms: timeout.as_millis() as u64,
            });
        }
        let attempt_res = if let Some((remote_v4, src_v4)) = pin_v4 {
            connect_bound_v4(remote_v4, src_v4, remaining.min(Duration::from_secs(2)))
        } else {
            TcpStream::connect_timeout(&addr, remaining.min(Duration::from_secs(2)))
        };
        match attempt_res {
            Ok(stream) => return Ok(stream),
            Err(e) => {
                if Instant::now() >= deadline {
                    return Err(LatticeError::Io(e));
                }
                std::thread::sleep(backoff.min(remaining));
                backoff = (backoff * 2).min(Duration::from_millis(500));
            }
        }
    }
}

#[cfg(unix)]
fn ipv4_interface_index(target: std::net::Ipv4Addr) -> Option<u32> {
    let target_be = u32::from(target).to_be();
    let mut head: *mut libc::ifaddrs = std::ptr::null_mut();
    if unsafe { libc::getifaddrs(&mut head) } != 0 {
        return None;
    }
    let mut found = None;
    let mut cur = head;
    while !cur.is_null() {
        let ifa = unsafe { &*cur };
        if !ifa.ifa_addr.is_null() && i32::from(unsafe { (*ifa.ifa_addr).sa_family }) == libc::AF_INET
        {
            let sin = unsafe { &*(ifa.ifa_addr as *const libc::sockaddr_in) };
            if sin.sin_addr.s_addr == target_be && !ifa.ifa_name.is_null() {
                let idx = unsafe { libc::if_nametoindex(ifa.ifa_name) };
                if idx != 0 {
                    found = Some(idx);
                    break;
                }
            }
        }
        cur = ifa.ifa_next;
    }
    unsafe { libc::freeifaddrs(head) };
    found
}

#[cfg(unix)]
fn connect_bound_v4(
    remote: std::net::SocketAddrV4,
    local_ip: std::net::Ipv4Addr,
    timeout: Duration,
) -> std::io::Result<TcpStream> {
    use std::os::fd::FromRawFd;

    let fd = unsafe { libc::socket(libc::AF_INET, libc::SOCK_STREAM, 0) };
    if fd < 0 {
        return Err(std::io::Error::last_os_error());
    }
    // Wrap in OwnedFd-like TcpStream immediately only after connect, or close on error.
    let close_err = |fd: libc::c_int, err: std::io::Error| -> std::io::Result<TcpStream> {
        unsafe { libc::close(fd) };
        Err(err)
    };

    #[cfg(target_os = "macos")]
    if let Some(if_idx) = ipv4_interface_index(local_ip) {
        let idx_val: libc::c_uint = if_idx;
        let rc = unsafe {
            libc::setsockopt(
                fd,
                libc::IPPROTO_IP,
                libc::IP_BOUND_IF,
                (&idx_val as *const libc::c_uint).cast(),
                std::mem::size_of::<libc::c_uint>() as libc::socklen_t,
            )
        };
        if rc != 0 {
            return close_err(fd, std::io::Error::last_os_error());
        }
    }

    let mut local_sa: libc::sockaddr_in = unsafe { std::mem::zeroed() };
    #[cfg(target_os = "macos")]
    {
        local_sa.sin_len = std::mem::size_of::<libc::sockaddr_in>() as u8;
    }
    local_sa.sin_family = libc::AF_INET as libc::sa_family_t;
    local_sa.sin_port = 0;
    local_sa.sin_addr = libc::in_addr {
        s_addr: u32::from(local_ip).to_be(),
    };
    if unsafe {
        libc::bind(
            fd,
            (&local_sa as *const libc::sockaddr_in).cast(),
            std::mem::size_of::<libc::sockaddr_in>() as libc::socklen_t,
        )
    } != 0
    {
        return close_err(fd, std::io::Error::last_os_error());
    }

    let flags = unsafe { libc::fcntl(fd, libc::F_GETFL, 0) };
    if flags < 0 || unsafe { libc::fcntl(fd, libc::F_SETFL, flags | libc::O_NONBLOCK) } != 0 {
        return close_err(fd, std::io::Error::last_os_error());
    }

    let mut remote_sa: libc::sockaddr_in = unsafe { std::mem::zeroed() };
    #[cfg(target_os = "macos")]
    {
        remote_sa.sin_len = std::mem::size_of::<libc::sockaddr_in>() as u8;
    }
    remote_sa.sin_family = libc::AF_INET as libc::sa_family_t;
    remote_sa.sin_port = remote.port().to_be();
    remote_sa.sin_addr = libc::in_addr {
        s_addr: u32::from(*remote.ip()).to_be(),
    };
    let rc = unsafe {
        libc::connect(
            fd,
            (&remote_sa as *const libc::sockaddr_in).cast(),
            std::mem::size_of::<libc::sockaddr_in>() as libc::socklen_t,
        )
    };
    if rc != 0 {
        let err = std::io::Error::last_os_error();
        if err.raw_os_error() != Some(libc::EINPROGRESS) {
            return close_err(fd, err);
        }
        let mut pfd = libc::pollfd {
            fd,
            events: libc::POLLOUT,
            revents: 0,
        };
        let ms = timeout.as_millis().min(i32::MAX as u128) as libc::c_int;
        let prc = unsafe { libc::poll(&mut pfd, 1, ms) };
        if prc == 0 {
            return close_err(
                fd,
                std::io::Error::new(std::io::ErrorKind::TimedOut, "bound TCP connect timed out"),
            );
        }
        if prc < 0 {
            return close_err(fd, std::io::Error::last_os_error());
        }
        let mut so_err: libc::c_int = 0;
        let mut len = std::mem::size_of::<libc::c_int>() as libc::socklen_t;
        if unsafe {
            libc::getsockopt(
                fd,
                libc::SOL_SOCKET,
                libc::SO_ERROR,
                (&mut so_err as *mut libc::c_int).cast(),
                &mut len,
            )
        } != 0
        {
            return close_err(fd, std::io::Error::last_os_error());
        }
        if so_err != 0 {
            return close_err(fd, std::io::Error::from_raw_os_error(so_err));
        }
    }

    if unsafe { libc::fcntl(fd, libc::F_SETFL, flags) } != 0 {
        return close_err(fd, std::io::Error::last_os_error());
    }
    Ok(unsafe { TcpStream::from_raw_fd(fd) })
}

#[cfg(unix)]
fn poll_stream_readable(stream: &TcpStream, timeout: Duration) -> Result<bool, LatticeError> {
    use std::os::fd::AsRawFd;

    let mut pfd = libc::pollfd {
        fd: stream.as_raw_fd(),
        events: libc::POLLIN,
        revents: 0,
    };
    let ms = timeout.as_millis().min(i32::MAX as u128) as libc::c_int;
    let rc = unsafe { libc::poll(&mut pfd, 1, ms) };
    if rc < 0 {
        let err = std::io::Error::last_os_error();
        if err.kind() == std::io::ErrorKind::Interrupted {
            return Ok(false);
        }
        return Err(LatticeError::Io(err));
    }
    Ok(rc > 0)
}

#[cfg(unix)]
fn check_peer_alive_nonblocking(
    stream: &mut TcpStream,
    peer_rank: u32,
) -> Result<(), LatticeError> {
    use std::os::fd::AsRawFd;

    let mut pfd = libc::pollfd {
        fd: stream.as_raw_fd(),
        events: libc::POLLIN,
        revents: 0,
    };
    let rc = unsafe { libc::poll(&mut pfd, 1, 0) };
    if rc < 0 {
        let err = std::io::Error::last_os_error();
        if err.kind() != std::io::ErrorKind::Interrupted {
            return Err(LatticeError::Io(err));
        }
        return Ok(());
    }
    if rc == 0 {
        return Ok(());
    }
    if (pfd.revents & (libc::POLLERR | libc::POLLNVAL)) != 0 {
        return Err(LatticeError::PeerFailed {
            rank: peer_rank,
            detail: "peer control socket error".to_string(),
        });
    }
    let mut peek = [0u8; 1];
    let n = unsafe {
        libc::recv(
            stream.as_raw_fd(),
            peek.as_mut_ptr().cast(),
            1,
            libc::MSG_PEEK | libc::MSG_DONTWAIT,
        )
    };
    if n == 0 {
        return Err(LatticeError::PeerFailed {
            rank: peer_rank,
            detail: "peer control connection closed (EOF)".to_string(),
        });
    }
    if n < 0 {
        let err = std::io::Error::last_os_error();
        if err.kind() != std::io::ErrorKind::WouldBlock
            && err.kind() != std::io::ErrorKind::Interrupted
        {
            return Err(LatticeError::PeerFailed {
                rank: peer_rank,
                detail: format!("peer control socket failed: {err}"),
            });
        }
        return Ok(());
    }
    // Unsolicited message arrived from follower (expected on Poison or graceful Shutdown).
    match recv_frame::<ControlMessage>(stream) {
        Ok(ControlMessage::Shutdown) => Err(LatticeError::ShutDown),
        Ok(ControlMessage::Poison { detail, .. }) => Err(LatticeError::PeerFailed {
            rank: peer_rank,
            detail,
        }),
        Ok(other) => Err(LatticeError::Protocol(format!(
            "unexpected unsolicited message from rank {peer_rank}: {other:?}"
        ))),
        Err(e) => Err(LatticeError::PeerFailed {
            rank: peer_rank,
            detail: format!("peer control channel failed: {e}"),
        }),
    }
}

#[cfg(not(unix))]
fn check_peer_alive_nonblocking(
    _stream: &mut TcpStream,
    _peer_rank: u32,
) -> Result<(), LatticeError> {
    Ok(())
}

#[cfg(not(unix))]
fn poll_stream_readable(_stream: &TcpStream, _timeout: Duration) -> Result<bool, LatticeError> {
    Ok(true)
}

#[cfg(not(unix))]
fn connect_bound_v4(
    remote: std::net::SocketAddrV4,
    _local_ip: std::net::Ipv4Addr,
    timeout: Duration,
) -> std::io::Result<TcpStream> {
    TcpStream::connect_timeout(&SocketAddr::V4(remote), timeout)
}

enum CoordinatorRole {
    /// Rank 0 holds one TCP control socket per peer rank (`peer_idx = rank - 1`).
    Leader { peers: Vec<Mutex<TcpStream>> },
    /// Follower ranks (`1..world`) hold one TCP control socket to rank 0.
    Follower { leader: Mutex<TcpStream> },
}

/// Multi-rank TCP coordinator implementing [`RankCoordinator`] with downward capacity convergence
/// and fail-closed rank consensus poisoning.
pub struct TcpRankCoordinator {
    topology: WorldTopology,
    welcome: RendezvousWelcome,
    role: CoordinatorRole,
    last_sequence: AtomicU64,
    poisoned: AtomicBool,
    shut_down: AtomicBool,
}

impl TcpRankCoordinator {
    /// Run multi-rank TCP rendezvous for `topology`, returning the live coordinator and agreed
    /// [`RendezvousWelcome`] metadata.
    pub fn bootstrap(
        topology: WorldTopology,
        config: &RendezvousConfig,
        local_hello: RendezvousHello,
    ) -> Result<Self, LatticeError> {
        let world = topology.world_size();
        let rank = topology.local_rank().0;
        if world < 2 {
            return Err(LatticeError::InvalidTopology(
                "TcpRankCoordinator requires world_size >= 2".to_string(),
            ));
        }
        if local_hello.rank != rank || local_hello.world_size != world {
            return Err(LatticeError::Protocol(
                "local RendezvousHello does not match WorldTopology".to_string(),
            ));
        }
        let expected_fp = topology.fingerprint();
        if local_hello.topology_fingerprint != expected_fp {
            return Err(LatticeError::Protocol(
                "local RendezvousHello topology fingerprint mismatch".to_string(),
            ));
        }
        verify_hello_grant(&config.grant_policy, &local_hello, world)?;

        if rank == 0 {
            let listener = TcpListener::bind(config.bind_or_connect)?;
            listener.set_nonblocking(true)?;
            let deadline = Instant::now() + config.timeout;

            let mut hellos: Vec<Option<RendezvousHello>> = vec![None; world as usize];
            let mut peer_streams: Vec<Option<TcpStream>> = (0..world - 1).map(|_| None).collect();
            hellos[0] = Some(local_hello);

            let mut connected = 0usize;
            let expected_peers = (world - 1) as usize;
            while connected < expected_peers {
                if Instant::now() >= deadline {
                    return Err(LatticeError::Timeout {
                        operation: "rendezvous_accept".to_string(),
                        elapsed_ms: config.timeout.as_millis() as u64,
                    });
                }
                match listener.accept() {
                    Ok((mut stream, _peer_addr)) => {
                        stream.set_nonblocking(false)?;
                        configure_control_stream(&stream, config.timeout)?;
                        let hello: RendezvousHello = recv_frame(&mut stream)?;
                        if hello.world_size != world
                            || hello.rank == 0
                            || hello.rank >= world
                            || hello.topology_fingerprint != expected_fp
                        {
                            return Err(LatticeError::Protocol(format!(
                                "peer rank {} sent incompatible rendezvous hello",
                                hello.rank
                            )));
                        }
                        verify_hello_grant(&config.grant_policy, &hello, world)?;
                        let slot = (hello.rank - 1) as usize;
                        if peer_streams[slot].is_some() {
                            return Err(LatticeError::Protocol(format!(
                                "duplicate connection for rank {}",
                                hello.rank
                            )));
                        }
                        let peer_rank = hello.rank as usize;
                        hellos[peer_rank] = Some(hello);
                        peer_streams[slot] = Some(stream);
                        connected += 1;
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        std::thread::sleep(Duration::from_millis(5));
                    }
                    Err(e) => return Err(LatticeError::Io(e)),
                }
            }

            let mut agreed_capacity = u64::MAX;
            let mut all_rail_addrs = Vec::with_capacity(world as usize);
            let mut all_rdma_destinations = Vec::with_capacity(world as usize);
            for h in hellos.into_iter().flatten() {
                agreed_capacity = agreed_capacity.min(h.proposed_capacity_bytes);
                all_rail_addrs.push(h.rail_addrs);
                all_rdma_destinations.push(h.rdma_destinations);
            }
            let welcome = RendezvousWelcome {
                world_size: world,
                topology_fingerprint: expected_fp,
                agreed_capacity_bytes: agreed_capacity,
                all_rail_addrs,
                all_rdma_destinations,
            };

            let mut locked_peers = Vec::with_capacity(expected_peers);
            for mut stream in peer_streams.into_iter().flatten() {
                send_frame(&mut stream, &welcome)?;
                locked_peers.push(Mutex::new(stream));
            }

            Ok(Self {
                topology,
                welcome,
                role: CoordinatorRole::Leader {
                    peers: locked_peers,
                },
                last_sequence: AtomicU64::new(0),
                poisoned: AtomicBool::new(false),
                shut_down: AtomicBool::new(false),
            })
        } else {
            let mut stream = connect_with_retry(config.bind_or_connect, config.timeout)?;
            configure_control_stream(&stream, config.timeout)?;
            let proposed = local_hello.proposed_capacity_bytes;
            send_frame(&mut stream, &local_hello)?;
            let welcome: RendezvousWelcome = recv_frame(&mut stream)?;
            if welcome.world_size != world || welcome.topology_fingerprint != expected_fp {
                return Err(LatticeError::Protocol(
                    "leader rendezvous welcome mismatch".to_string(),
                ));
            }
            if welcome.agreed_capacity_bytes > proposed {
                return Err(LatticeError::Protocol(format!(
                    "leader agreed capacity {} exceeds local proposed capacity {proposed}",
                    welcome.agreed_capacity_bytes
                )));
            }
            Ok(Self {
                topology,
                welcome,
                role: CoordinatorRole::Follower {
                    leader: Mutex::new(stream),
                },
                last_sequence: AtomicU64::new(0),
                poisoned: AtomicBool::new(false),
                shut_down: AtomicBool::new(false),
            })
        }
    }

    pub fn welcome(&self) -> &RendezvousWelcome {
        &self.welcome
    }

    pub fn is_poisoned(&self) -> bool {
        self.poisoned.load(Ordering::Acquire)
    }

    fn check_state(&self) -> Result<(), LatticeError> {
        if self.shut_down.load(Ordering::Acquire) {
            return Err(LatticeError::ShutDown);
        }
        if self.poisoned.load(Ordering::Acquire) {
            return Err(LatticeError::Transport(
                "rank coordinator is permanently poisoned".to_string(),
            ));
        }
        Ok(())
    }

    fn poison_with(&self, err: LatticeError) -> LatticeError {
        self.poisoned.store(true, Ordering::Release);
        err
    }
}

impl RankCoordinator for TcpRankCoordinator {
    fn topology(&self) -> &WorldTopology {
        &self.topology
    }

    fn barrier(&self, sequence: u64) -> Result<(), LatticeError> {
        self.check_state()?;
        let res = match &self.role {
            CoordinatorRole::Leader { peers } => {
                for (idx, peer_mutex) in peers.iter().enumerate() {
                    let expected_rank = (idx + 1) as u32;
                    let mut stream = peer_mutex
                        .lock()
                        .map_err(|_| LatticeError::Transport("peer mutex poisoned".into()))?;
                    match recv_frame::<ControlMessage>(&mut stream)? {
                        ControlMessage::Barrier {
                            sequence: s,
                            rank: r,
                        } if s == sequence && r == expected_rank => {}
                        ControlMessage::Shutdown => {
                            self.shut_down.store(true, Ordering::Release);
                            return Err(LatticeError::ShutDown);
                        }
                        ControlMessage::Poison { detail, .. } => {
                            return Err(self.poison_with(LatticeError::PeerFailed {
                                rank: expected_rank,
                                detail,
                            }));
                        }
                        other => {
                            return Err(self.poison_with(LatticeError::Protocol(format!(
                                "unexpected barrier message from rank {expected_rank}: {other:?}"
                            ))));
                        }
                    }
                }
                let ack = ControlMessage::BarrierAck { sequence };
                for peer_mutex in peers {
                    let mut stream = peer_mutex
                        .lock()
                        .map_err(|_| LatticeError::Transport("peer mutex poisoned".into()))?;
                    send_frame(&mut stream, &ack)?;
                }
                Ok(())
            }
            CoordinatorRole::Follower { leader } => {
                let mut stream = leader
                    .lock()
                    .map_err(|_| LatticeError::Transport("leader mutex poisoned".into()))?;
                send_frame(
                    &mut stream,
                    &ControlMessage::Barrier {
                        sequence,
                        rank: self.topology.local_rank().0,
                    },
                )?;
                match recv_frame::<ControlMessage>(&mut stream)? {
                    ControlMessage::BarrierAck { sequence: s } if s == sequence => Ok(()),
                    ControlMessage::Shutdown => {
                        self.shut_down.store(true, Ordering::Release);
                        return Err(LatticeError::ShutDown);
                    }
                    ControlMessage::Poison { detail, .. } => {
                        Err(LatticeError::PeerFailed { rank: 0, detail })
                    }
                    other => Err(LatticeError::Protocol(format!(
                        "unexpected barrier ack: {other:?}"
                    ))),
                }
            }
        };
        match res {
            Ok(()) => {
                self.last_sequence.fetch_max(sequence, Ordering::AcqRel);
                Ok(())
            }
            Err(e) => Err(self.poison_with(e)),
        }
    }

    fn exchange_consensus(&self, local: RankConsensus) -> Result<RankConsensus, LatticeError> {
        self.check_state()?;
        let res = match &self.role {
            CoordinatorRole::Leader { peers } => {
                let mut mismatch: Option<String> = None;
                for (idx, peer_mutex) in peers.iter().enumerate() {
                    let expected_rank = (idx + 1) as u32;
                    let mut stream = peer_mutex
                        .lock()
                        .map_err(|_| LatticeError::Transport("peer mutex poisoned".into()))?;
                    match recv_frame::<ControlMessage>(&mut stream)? {
                        ControlMessage::ConsensusVote {
                            rank,
                            sequence,
                            status_code,
                            completion_digest,
                        } => {
                            if rank != expected_rank
                                || sequence != local.sequence
                                || status_code != local.status_code
                                || completion_digest != local.completion_digest
                            {
                                mismatch = Some(format!(
                                    "rank {expected_rank} diverged (seq={sequence} vs {}, \
                                     status={status_code} vs {}, digest={} vs {})",
                                    local.sequence,
                                    local.status_code,
                                    hex::encode(completion_digest),
                                    hex::encode(local.completion_digest),
                                ));
                            }
                        }
                        ControlMessage::Shutdown => {
                            self.shut_down.store(true, Ordering::Release);
                            return Err(LatticeError::ShutDown);
                        }
                        ControlMessage::Poison { detail, .. } => {
                            mismatch = Some(format!("rank {expected_rank} poisoned: {detail}"));
                        }
                        other => {
                            mismatch = Some(format!(
                                "unexpected consensus frame from rank {expected_rank}: {other:?}"
                            ));
                        }
                    }
                }
                if let Some(detail) = mismatch {
                    let poison = ControlMessage::Poison {
                        sequence: local.sequence,
                        detail: detail.clone(),
                    };
                    for peer_mutex in peers {
                        if let Ok(mut stream) = peer_mutex.lock() {
                            let _ = send_frame(&mut stream, &poison);
                        }
                    }
                    Err(LatticeError::ConsensusMismatch {
                        sequence: local.sequence,
                        detail,
                    })
                } else {
                    let agreed = ControlMessage::ConsensusAgreed {
                        sequence: local.sequence,
                        status_code: local.status_code,
                        completion_digest: local.completion_digest,
                    };
                    for peer_mutex in peers {
                        let mut stream = peer_mutex
                            .lock()
                            .map_err(|_| LatticeError::Transport("peer mutex poisoned".into()))?;
                        send_frame(&mut stream, &agreed)?;
                    }
                    Ok(local)
                }
            }
            CoordinatorRole::Follower { leader } => {
                let mut stream = leader
                    .lock()
                    .map_err(|_| LatticeError::Transport("leader mutex poisoned".into()))?;
                send_frame(
                    &mut stream,
                    &ControlMessage::ConsensusVote {
                        rank: self.topology.local_rank().0,
                        sequence: local.sequence,
                        status_code: local.status_code,
                        completion_digest: local.completion_digest,
                    },
                )?;
                match recv_frame::<ControlMessage>(&mut stream)? {
                    ControlMessage::ConsensusAgreed {
                        sequence,
                        status_code,
                        completion_digest,
                    } => Ok(RankConsensus {
                        sequence,
                        status_code,
                        completion_digest,
                    }),
                    ControlMessage::Shutdown => {
                        self.shut_down.store(true, Ordering::Release);
                        return Err(LatticeError::ShutDown);
                    }
                    ControlMessage::Poison { sequence, detail } => {
                        Err(LatticeError::ConsensusMismatch { sequence, detail })
                    }
                    other => Err(LatticeError::Protocol(format!(
                        "unexpected consensus response: {other:?}"
                    ))),
                }
            }
        };
        match res {
            Ok(agreed) => {
                self.last_sequence
                    .fetch_max(agreed.sequence, Ordering::AcqRel);
                Ok(agreed)
            }
            Err(e) => Err(self.poison_with(e)),
        }
    }

    fn broadcast_control(&self, payload: &[u8]) -> Result<(), LatticeError> {
        self.check_state()?;
        if payload.len() > MAX_CONTROL_FRAME_BYTES {
            return Err(self.poison_with(LatticeError::Protocol(format!(
                "control payload length {} exceeds max {}",
                payload.len(),
                MAX_CONTROL_FRAME_BYTES
            ))));
        }
        let CoordinatorRole::Leader { peers } = &self.role else {
            return Err(self.poison_with(LatticeError::Protocol(
                "broadcast_control called on follower coordinator".to_string(),
            )));
        };
        let hdr = ControlMessage::ControlPayload {
            len: payload.len() as u32,
        };
        for (idx, peer_mutex) in peers.iter().enumerate() {
            let peer_rank = (idx + 1) as u32;
            let mut stream = peer_mutex
                .lock()
                .map_err(|_| LatticeError::Transport("peer mutex poisoned".into()))?;
            if let Err(e) = check_peer_alive_nonblocking(&mut stream, peer_rank) {
                if matches!(e, LatticeError::ShutDown) {
                    self.shut_down.store(true, Ordering::Release);
                    return Err(LatticeError::ShutDown);
                }
                return Err(self.poison_with(e));
            }
            if let Err(e) = send_frame(&mut stream, &hdr) {
                return Err(self.poison_with(e));
            }
            if !payload.is_empty() {
                if let Err(e) = stream.write_all(payload).and_then(|()| stream.flush()) {
                    return Err(self.poison_with(LatticeError::Io(e)));
                }
            }
        }
        Ok(())
    }

    fn recv_control(&self) -> Result<Option<Vec<u8>>, LatticeError> {
        let CoordinatorRole::Follower { leader } = &self.role else {
            return Err(LatticeError::Protocol(
                "recv_control called on leader coordinator".to_string(),
            ));
        };
        loop {
            if self.shut_down.load(Ordering::Acquire) {
                return Ok(None);
            }
            if self.poisoned.load(Ordering::Acquire) {
                return Err(LatticeError::Transport(
                    "rank coordinator is permanently poisoned".to_string(),
                ));
            }
            let mut stream = leader
                .lock()
                .map_err(|_| LatticeError::Transport("leader mutex poisoned".into()))?;
            match poll_stream_readable(&stream, Duration::from_millis(100)) {
                Ok(false) => {
                    drop(stream);
                    continue;
                }
                Ok(true) => {}
                Err(e) => {
                    if self.shut_down.load(Ordering::Acquire) {
                        return Ok(None);
                    }
                    return Err(self.poison_with(e));
                }
            }
            if self.shut_down.load(Ordering::Acquire) {
                return Ok(None);
            }
            match recv_frame::<ControlMessage>(&mut stream) {
                Ok(ControlMessage::ControlPayload { len }) => {
                    let n = len as usize;
                    if n > MAX_CONTROL_FRAME_BYTES {
                        return Err(self.poison_with(LatticeError::Protocol(format!(
                            "control payload length {n} exceeds max {MAX_CONTROL_FRAME_BYTES}"
                        ))));
                    }
                    let mut buf = vec![0u8; n];
                    if n > 0 {
                        if let Err(e) = stream.read_exact(&mut buf) {
                            return Err(self.poison_with(LatticeError::Io(e)));
                        }
                    }
                    return Ok(Some(buf));
                }
                Ok(ControlMessage::Shutdown) => {
                    self.shut_down.store(true, Ordering::Release);
                    return Ok(None);
                }
                Ok(ControlMessage::Poison { detail, .. }) => {
                    return Err(self.poison_with(LatticeError::PeerFailed { rank: 0, detail }));
                }
                Ok(other) => {
                    return Err(self.poison_with(LatticeError::Protocol(format!(
                        "unexpected control message from leader: {other:?}"
                    ))));
                }
                Err(e) => {
                    if self.shut_down.load(Ordering::Acquire) {
                        return Ok(None);
                    }
                    return Err(self.poison_with(e));
                }
            }
        }
    }

    fn shutdown(&self) {
        if self.shut_down.swap(true, Ordering::AcqRel) {
            return;
        }
        if !self.poisoned.load(Ordering::Acquire) {
            match &self.role {
                CoordinatorRole::Leader { peers } => {
                    for peer_mutex in peers {
                        if let Ok(mut stream) = peer_mutex.lock() {
                            let _ = send_frame(&mut stream, &ControlMessage::Shutdown);
                            let _ = stream.shutdown(Shutdown::Both);
                        }
                    }
                }
                CoordinatorRole::Follower { leader } => {
                    if let Ok(mut stream) = leader.lock() {
                        let _ = send_frame(&mut stream, &ControlMessage::Shutdown);
                        let _ = stream.shutdown(Shutdown::Both);
                    }
                }
            }
        }
    }

    fn poison(&self, detail: &str) {
        self.poisoned.store(true, Ordering::Release);
        self.shut_down.store(true, Ordering::Release);
        let msg = ControlMessage::Poison {
            sequence: self.last_sequence.load(Ordering::Acquire),
            detail: detail.to_string(),
        };
        match &self.role {
            CoordinatorRole::Leader { peers } => {
                for peer_mutex in peers {
                    if let Ok(mut stream) = peer_mutex.lock() {
                        let _ = send_frame(&mut stream, &msg);
                        let _ = stream.shutdown(Shutdown::Both);
                    }
                }
            }
            CoordinatorRole::Follower { leader } => {
                if let Ok(mut stream) = leader.lock() {
                    let _ = send_frame(&mut stream, &msg);
                    let _ = stream.shutdown(Shutdown::Both);
                }
            }
        }
    }
}
