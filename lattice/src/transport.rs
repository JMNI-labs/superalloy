//! Multi-rail collective transport trait, full-duplex persistent-pool TCP transport with
//! zero-alloc scratch & fused per-rail ARM64 NEON reduction, and UC RDMA collective adapter.

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use crate::error::LatticeError;
use crate::fabric::MAX_RAILS;
use crate::pool::RailThreadPool;
use crate::rdma::{RdmaBackend, UcCollectiveTransport, fill_fabric_probe_payload};
use crate::reduce::{reduce_sum_pair, reduce_sum_rank_order};
use crate::rendezvous::connect_with_retry_from;

/// Maximum logical TCP data channels per peer (`MAX_RAILS` physical cables * up to 4 streams/cable).
pub const MAX_TCP_CHANNELS: usize = MAX_RAILS * 4;

/// Default payload byte threshold at which striping activates across all parallel rails.
pub const DEFAULT_MULTI_RAIL_MIN_BYTES: usize = 8 * 1024;

/// Payload threshold above which `world > 2` switches from direct all-reduce to reduce-scatter + all-gather.
pub const DEFAULT_RSAG_MIN_BYTES: usize = 64 * 1024;

/// Default socket send/receive buffer size per data rail (4 MiB).
const RAIL_SOCKET_BUF_BYTES: libc::c_int = 4 * 1024 * 1024;

/// Threshold above which a single rail uses its persistent TX worker for simultaneous full-duplex I/O.
const FULL_DUPLEX_MIN_BYTES: usize = 16 * 1024;

/// Element data types supported by host-side collective reductions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CollectiveDtype {
    F32,
    Bf16,
    F16,
    U8,
}

impl CollectiveDtype {
    #[inline]
    pub const fn element_bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::Bf16 | Self::F16 => 2,
            Self::U8 => 1,
        }
    }
}

/// Cumulative runtime telemetry for a [`CollectiveTransport`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CollectiveStats {
    pub ops_completed: u64,
    pub bytes_transferred: u64,
    pub rails_per_peer: usize,
    pub poisoned: bool,
}

/// Lock-free rich runtime telemetry snapshot for a [`CollectiveTransport`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct CollectiveTelemetrySnapshot {
    pub backend_name: &'static str,
    pub world_size: u32,
    pub rank: u32,
    pub active_rails: u32,
    pub active_qps: u32,
    pub ops_completed: u64,
    pub bytes_transferred: u64,
    pub collective_time_us_total: u64,
    pub last_op_us: u64,
    pub max_op_us: u64,
    pub registered_external_regions: u64,
    pub poisoned: bool,
}

impl Default for CollectiveTelemetrySnapshot {
    fn default() -> Self {
        Self {
            backend_name: "loopback",
            world_size: 1,
            rank: 0,
            active_rails: 0,
            active_qps: 0,
            ops_completed: 0,
            bytes_transferred: 0,
            collective_time_us_total: 0,
            last_op_us: 0,
            max_op_us: 0,
            registered_external_regions: 0,
            poisoned: false,
        }
    }
}

/// Opaque identifier for a caller-owned memory region pinned across a transport's RDMA
/// protection domains (e.g. a Metal `MTLStorageModeShared` buffer registered for zero-copy DMA).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RegisteredRegionId(pub u64);

/// Transport-agnostic multi-rank collective communication surface.
pub trait CollectiveTransport: Send + Sync {
    fn world_size(&self) -> u32;
    fn local_rank(&self) -> u32;
    fn rail_count(&self) -> usize;

    /// Verify every physical rail to every peer via an authenticated 4 KiB round-trip check.
    fn fabric_check(&self) -> Result<(), LatticeError>;

    /// Synchronize all ranks over the data plane.
    fn barrier(&self, sequence: u64) -> Result<(), LatticeError>;

    /// Deterministic rank-order elementwise sum (`src.len() == dst.len()`).
    fn all_reduce_sum(
        &self,
        dtype: CollectiveDtype,
        src: &[u8],
        dst: &mut [u8],
    ) -> Result<(), LatticeError>;

    /// Gather each rank's `src` slice into `dst[rank * src.len() .. (rank + 1) * src.len()]`.
    fn all_gather(&self, src: &[u8], dst: &mut [u8]) -> Result<(), LatticeError>;

    /// Reduce-scatter: `src` holds `world_size` equal chunks; `dst` receives the reduced chunk for `local_rank`.
    fn reduce_scatter_sum(
        &self,
        dtype: CollectiveDtype,
        src: &[u8],
        dst: &mut [u8],
    ) -> Result<(), LatticeError>;

    /// All-to-all personalized exchange (`src.len() == dst.len() == chunk * world_size`):
    /// rank `i` sends `src[j * chunk .. (j + 1) * chunk]` to rank `j` and receives rank `j`'s
    /// slice into `dst[j * chunk .. (j + 1) * chunk]` (MoE expert-parallel routing).
    fn all_to_all(&self, src: &[u8], dst: &mut [u8]) -> Result<(), LatticeError>;

    /// Broadcast `buf` from `root` (`0..world_size`) to all ranks in-place.
    fn broadcast(&self, root: u32, buf: &mut [u8]) -> Result<(), LatticeError>;

    /// Register a caller-owned 4 KiB-aligned memory region (such as a Metal `MTLStorageModeShared`
    /// buffer) across every active RDMA protection domain for zero-copy NIC DMA.
    ///
    /// Returns `Ok(None)` for transports that do not use hardware memory registration (e.g. TCP).
    ///
    /// # Safety
    /// `ptr..ptr+len` must remain live, pinned, and unmoved until
    /// [`Self::deregister_external_region`] is called with the returned handle.
    unsafe fn register_external_region(
        &self,
        _ptr: *mut u8,
        _len: usize,
    ) -> Result<Option<RegisteredRegionId>, LatticeError> {
        Ok(None)
    }

    /// Deregister a region previously returned by [`Self::register_external_region`].
    fn deregister_external_region(&self, _region: RegisteredRegionId) {}

    /// Zero-copy send + pipelined in-slot NEON AllReduce on a pre-registered `src` region.
    ///
    /// # Safety
    /// `src` must lie strictly within the memory range registered under `src_region`.
    unsafe fn all_reduce_sum_registered_raw(
        &self,
        dtype: CollectiveDtype,
        _src_region: RegisteredRegionId,
        src: &[u8],
        dst: &mut [u8],
    ) -> Result<(), LatticeError> {
        self.all_reduce_sum(dtype, src, dst)
    }

    /// Zero-copy AllGather between pre-registered `src` and `dst` regions (zero CPU staging copy).
    ///
    /// # Safety
    /// `src` and `dst` must lie strictly within `src_region` and `dst_region` and must not alias.
    unsafe fn all_gather_registered_raw(
        &self,
        _src_region: RegisteredRegionId,
        src: &[u8],
        _dst_region: RegisteredRegionId,
        dst: &mut [u8],
    ) -> Result<(), LatticeError> {
        self.all_gather(src, dst)
    }

    /// Zero-copy send + pipelined in-slot NEON ReduceScatter on a pre-registered `src` region.
    ///
    /// # Safety
    /// `src` must lie strictly within `src_region`.
    unsafe fn reduce_scatter_sum_registered_raw(
        &self,
        dtype: CollectiveDtype,
        _src_region: RegisteredRegionId,
        src: &[u8],
        dst: &mut [u8],
    ) -> Result<(), LatticeError> {
        self.reduce_scatter_sum(dtype, src, dst)
    }

    /// Zero-copy AllToAll between pre-registered `src` and `dst` regions (zero CPU staging copy).
    ///
    /// # Safety
    /// `src` and `dst` must lie strictly within `src_region` and `dst_region` and must not alias.
    unsafe fn all_to_all_registered_raw(
        &self,
        _src_region: RegisteredRegionId,
        src: &[u8],
        _dst_region: RegisteredRegionId,
        dst: &mut [u8],
    ) -> Result<(), LatticeError> {
        self.all_to_all(src, dst)
    }

    /// Zero-copy Broadcast in-place on a pre-registered region from `root` to all ranks.
    ///
    /// # Safety
    /// `buf` must lie strictly within the memory range registered under `region`.
    unsafe fn broadcast_registered_raw(
        &self,
        root: u32,
        _region: RegisteredRegionId,
        buf: &mut [u8],
    ) -> Result<(), LatticeError> {
        self.broadcast(root, buf)
    }

    fn stats(&self) -> CollectiveStats;

    /// Lock-free snapshot of transport geometry, op/byte counters, wall latency, and pinned MRs.
    fn telemetry(&self) -> CollectiveTelemetrySnapshot {
        let stats = self.stats();
        let world_size = self.world_size();
        CollectiveTelemetrySnapshot {
            backend_name: if world_size <= 1 { "loopback" } else { "unknown" },
            world_size,
            rank: self.local_rank(),
            active_rails: self.rail_count() as u32,
            active_qps: 0,
            ops_completed: stats.ops_completed,
            bytes_transferred: stats.bytes_transferred,
            collective_time_us_total: 0,
            last_op_us: 0,
            max_op_us: 0,
            registered_external_regions: 0,
            poisoned: stats.poisoned,
        }
    }
}

/// Compute element-aligned `(offset, len)` stripe bounds for rail `r` out of `rails`.
#[inline]
fn stripe_bounds(total_bytes: usize, elem_bytes: usize, r: usize, rails: usize) -> (usize, usize) {
    let elems = total_bytes / elem_bytes;
    let base = elems / rails;
    let rem = elems % rails;
    let start_elem = r * base + r.min(rem);
    let count_elem = base + usize::from(r < rem);
    (start_elem * elem_bytes, count_elem * elem_bytes)
}

// ============================================================================
// Multi-Rail Full-Duplex TCP Collective Transport (Zero-Alloc + Persistent Pool)
// ============================================================================

struct TcpRailLink {
    tx: Mutex<TcpStream>,
    rx: Mutex<TcpStream>,
    /// Persistent 1-worker helper so simultaneous full-duplex TX+RX never spawns an OS thread.
    duplex_pool: RailThreadPool,
}

impl TcpRailLink {
    fn from_stream(stream: TcpStream, timeout: Duration) -> Result<Self, LatticeError> {
        configure_data_socket(&stream, timeout)?;
        let rx = stream.try_clone()?;
        Ok(Self {
            tx: Mutex::new(stream),
            rx: Mutex::new(rx),
            duplex_pool: RailThreadPool::new(1),
        })
    }

    fn send_only(&self, send_buf: &[u8]) -> Result<(), LatticeError> {
        if send_buf.is_empty() {
            return Ok(());
        }
        let mut tx = self
            .tx
            .lock()
            .map_err(|_| LatticeError::Transport("rail tx mutex poisoned".into()))?;
        tx.write_all(send_buf)?;
        Ok(())
    }

    fn recv_only(&self, recv_buf: &mut [u8]) -> Result<(), LatticeError> {
        if recv_buf.is_empty() {
            return Ok(());
        }
        let mut rx = self
            .rx
            .lock()
            .map_err(|_| LatticeError::Transport("rail rx mutex poisoned".into()))?;
        rx.read_exact(recv_buf)?;
        Ok(())
    }

    /// Simultaneous full-duplex send + recv on this single TCP rail with zero thread spawning.
    fn exchange(&self, send_buf: &[u8], recv_buf: &mut [u8]) -> Result<(), LatticeError> {
        if send_buf.is_empty() && recv_buf.is_empty() {
            return Ok(());
        }
        if send_buf.len() < FULL_DUPLEX_MIN_BYTES && recv_buf.len() < FULL_DUPLEX_MIN_BYTES {
            {
                let mut tx = self
                    .tx
                    .lock()
                    .map_err(|_| LatticeError::Transport("rail tx mutex poisoned".into()))?;
                if !send_buf.is_empty() {
                    tx.write_all(send_buf)?;
                }
            }
            {
                let mut rx = self
                    .rx
                    .lock()
                    .map_err(|_| LatticeError::Transport("rail rx mutex poisoned".into()))?;
                if !recv_buf.is_empty() {
                    rx.read_exact(recv_buf)?;
                }
            }
            return Ok(());
        }

        let tx_err: Mutex<Option<LatticeError>> = Mutex::new(None);
        let rx_err: Mutex<Option<LatticeError>> = Mutex::new(None);
        let recv_ptr = recv_buf.as_mut_ptr() as usize;
        let recv_len = recv_buf.len();

        self.duplex_pool.run(2, |lane| {
            if lane == 0 {
                // Calling thread reads directly into `recv_buf`.
                let res: Result<(), LatticeError> = (|| {
                    let mut rx = self
                        .rx
                        .lock()
                        .map_err(|_| LatticeError::Transport("rail rx mutex poisoned".into()))?;
                    if recv_len > 0 {
                        let slice =
                            unsafe { std::slice::from_raw_parts_mut(recv_ptr as *mut u8, recv_len) };
                        rx.read_exact(slice)?;
                    }
                    Ok(())
                })();
                if let Err(e) = res {
                    *rx_err.lock().unwrap() = Some(e);
                }
            } else {
                // Persistent helper thread writes `send_buf` concurrently.
                let res: Result<(), LatticeError> = (|| {
                    let mut tx = self
                        .tx
                        .lock()
                        .map_err(|_| LatticeError::Transport("rail tx mutex poisoned".into()))?;
                    if !send_buf.is_empty() {
                        tx.write_all(send_buf)?;
                    }
                    Ok(())
                })();
                if let Err(e) = res {
                    *tx_err.lock().unwrap() = Some(e);
                }
            }
        });

        if let Some(e) = tx_err.into_inner().unwrap() {
            return Err(e);
        }
        if let Some(e) = rx_err.into_inner().unwrap() {
            return Err(e);
        }
        Ok(())
    }
}

fn configure_data_socket(stream: &TcpStream, timeout: Duration) -> Result<(), LatticeError> {
    stream.set_nodelay(true)?;
    stream.set_read_timeout(Some(timeout))?;
    stream.set_write_timeout(Some(timeout))?;
    #[cfg(unix)]
    {
        use std::os::fd::AsRawFd;
        let fd = stream.as_raw_fd();
        let val = RAIL_SOCKET_BUF_BYTES;
        unsafe {
            let _ = libc::setsockopt(
                fd,
                libc::SOL_SOCKET,
                libc::SO_SNDBUF,
                (&val as *const libc::c_int).cast(),
                std::mem::size_of::<libc::c_int>() as libc::socklen_t,
            );
            let _ = libc::setsockopt(
                fd,
                libc::SOL_SOCKET,
                libc::SO_RCVBUF,
                (&val as *const libc::c_int).cast(),
                std::mem::size_of::<libc::c_int>() as libc::socklen_t,
            );
        }
    }
    Ok(())
}

/// Multi-rail full-duplex TCP transport supporting `1..=6` parallel cables per peer with
/// persistent worker threads, reusable scratch buffers, and fused per-rail NEON reductions.
pub struct TcpRailTransport {
    world_size: u32,
    local_rank: u32,
    rails_per_peer: usize,
    multi_rail_min_bytes: usize,
    poisoned: AtomicBool,
    ops_completed: AtomicU64,
    bytes_transferred: AtomicU64,
    collective_time_us_total: AtomicU64,
    last_op_us: AtomicU64,
    max_op_us: AtomicU64,
    /// `peer_rails[peer][rail]` — empty for `peer == local_rank`.
    peer_rails: Vec<Vec<TcpRailLink>>,
    /// Persistent rail dispatch pool (`rails_per_peer - 1` background threads + caller thread).
    rail_pool: RailThreadPool,
    /// Reusable per-peer receive scratch buffers (zero steady-state heap allocation).
    recv_scratch: Mutex<Vec<Vec<u8>>>,
}

/// Pre-bound per-rail TCP listeners created before rendezvous so actual OS-assigned ports
/// can be advertised in [`crate::rendezvous::RendezvousHello::rail_addrs`].
pub struct TcpRailListeners {
    listeners: Vec<TcpListener>,
    addrs: Vec<String>,
}

impl TcpRailListeners {
    /// Bind one listener per requested rail channel (use port `0` for OS-assigned ephemeral ports).
    pub fn bind(bind_addrs: &[SocketAddr]) -> Result<Self, LatticeError> {
        if bind_addrs.is_empty() || bind_addrs.len() > MAX_TCP_CHANNELS {
            return Err(LatticeError::InvalidTopology(format!(
                "rail listener count {} must be in 1..={MAX_TCP_CHANNELS}",
                bind_addrs.len()
            )));
        }
        let mut listeners = Vec::with_capacity(bind_addrs.len());
        let mut addrs = Vec::with_capacity(bind_addrs.len());
        for &addr in bind_addrs {
            let listener = TcpListener::bind(addr)?;
            addrs.push(listener.local_addr()?.to_string());
            listeners.push(listener);
        }
        Ok(Self { listeners, addrs })
    }

    pub fn advertised_addrs(&self) -> &[String] {
        &self.addrs
    }
}

impl TcpRailTransport {
    /// Establish full-mesh multi-rail TCP connections from rendezvous-advertised rail addresses.
    pub fn connect_mesh(
        world_size: u32,
        local_rank: u32,
        listeners: TcpRailListeners,
        all_rail_addrs: &[Vec<String>],
        multi_rail_min_bytes: usize,
        timeout: Duration,
    ) -> Result<Self, LatticeError> {
        if world_size < 2
            || !world_size.is_power_of_two()
            || all_rail_addrs.len() != world_size as usize
        {
            return Err(LatticeError::InvalidTopology(format!(
                "invalid TCP mesh world_size={world_size} addr_rows={}",
                all_rail_addrs.len()
            )));
        }
        let rails = listeners.listeners.len();
        for (r, addrs) in all_rail_addrs.iter().enumerate() {
            if addrs.len() != rails {
                return Err(LatticeError::InvalidTopology(format!(
                    "rank {r} advertised {} rails, expected {rails}",
                    addrs.len()
                )));
            }
        }

        let mut peer_slots: Vec<Vec<Option<TcpRailLink>>> = (0..world_size as usize)
            .map(|p| {
                if p as u32 == local_rank {
                    Vec::new()
                } else {
                    (0..rails).map(|_| None).collect()
                }
            })
            .collect();

        let outgoing_peers: Vec<usize> = (0..local_rank as usize).collect();
        let incoming_count = (world_size - 1 - local_rank) as usize;

        let (accepted, connected) = std::thread::scope(|scope| {
            let accept_handle =
                scope.spawn(|| -> Result<Vec<(usize, usize, TcpRailLink)>, LatticeError> {
                    let mut out = Vec::with_capacity(incoming_count * rails);
                    if incoming_count == 0 {
                        return Ok(out);
                    }
                    let deadline = Instant::now() + timeout;
                    for (rail_idx, listener) in listeners.listeners.iter().enumerate() {
                        listener.set_nonblocking(true)?;
                        let mut got = 0usize;
                        while got < incoming_count {
                            if Instant::now() >= deadline {
                                return Err(LatticeError::Timeout {
                                    operation: format!("tcp_rail_accept(rail={rail_idx})"),
                                    elapsed_ms: timeout.as_millis() as u64,
                                });
                            }
                            match listener.accept() {
                                Ok((mut stream, _)) => {
                                    stream.set_nonblocking(false)?;
                                    configure_data_socket(&stream, timeout)?;
                                    let mut hdr = [0u8; 8];
                                    stream.read_exact(&mut hdr)?;
                                    let peer_rank =
                                        u32::from_le_bytes([hdr[0], hdr[1], hdr[2], hdr[3]])
                                            as usize;
                                    let wire_rail =
                                        u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]])
                                            as usize;
                                    if peer_rank <= local_rank as usize
                                        || peer_rank >= world_size as usize
                                        || wire_rail != rail_idx
                                    {
                                        return Err(LatticeError::Protocol(format!(
                                            "invalid rail handshake peer={peer_rank} rail={wire_rail}"
                                        )));
                                    }
                                    out.push((
                                        peer_rank,
                                        rail_idx,
                                        TcpRailLink::from_stream(stream, timeout)?,
                                    ));
                                    got += 1;
                                }
                                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                                    std::thread::sleep(Duration::from_millis(2));
                                }
                                Err(e) => return Err(LatticeError::Io(e)),
                            }
                        }
                    }
                    Ok(out)
                });

            let connect_res: Result<Vec<(usize, usize, TcpRailLink)>, LatticeError> = (|| {
                let mut out = Vec::with_capacity(outgoing_peers.len() * rails);
                for &peer in &outgoing_peers {
                    for rail_idx in 0..rails {
                        let addr: SocketAddr =
                            all_rail_addrs[peer][rail_idx].parse().map_err(|e| {
                                LatticeError::InvalidTopology(format!(
                                    "invalid rail address '{}' for rank {peer}: {e}",
                                    all_rail_addrs[peer][rail_idx]
                                ))
                            })?;
                        let local_ip = all_rail_addrs[local_rank as usize][rail_idx]
                            .parse::<SocketAddr>()
                            .ok()
                            .map(|sa| sa.ip());
                        let mut stream = connect_with_retry_from(addr, local_ip, timeout)?;
                        configure_data_socket(&stream, timeout)?;
                        let mut hdr = [0u8; 8];
                        hdr[..4].copy_from_slice(&local_rank.to_le_bytes());
                        hdr[4..8].copy_from_slice(&(rail_idx as u32).to_le_bytes());
                        stream.write_all(&hdr)?;
                        out.push((peer, rail_idx, TcpRailLink::from_stream(stream, timeout)?));
                    }
                }
                Ok(out)
            })();

            let accept_res = accept_handle
                .join()
                .map_err(|_| LatticeError::Transport("rail accept thread panicked".into()))?;
            Ok::<_, LatticeError>((accept_res?, connect_res?))
        })?;

        for (peer, rail, link) in accepted.into_iter().chain(connected.into_iter()) {
            peer_slots[peer][rail] = Some(link);
        }
        let mut peer_rails = Vec::with_capacity(world_size as usize);
        for (p, slots) in peer_slots.into_iter().enumerate() {
            if p as u32 == local_rank {
                peer_rails.push(Vec::new());
            } else {
                let mut resolved = Vec::with_capacity(rails);
                for (r, item) in slots.into_iter().enumerate() {
                    let link = item.ok_or_else(|| {
                        LatticeError::Transport(format!("missing rail {r} to peer rank {p}"))
                    })?;
                    resolved.push(link);
                }
                peer_rails.push(resolved);
            }
        }

        let pool_workers = ((world_size as usize - 1) * rails).saturating_sub(1);
        let scratch = (0..world_size as usize).map(|_| Vec::new()).collect();

        Ok(Self {
            world_size,
            local_rank,
            rails_per_peer: rails,
            multi_rail_min_bytes: multi_rail_min_bytes.max(16),
            poisoned: AtomicBool::new(false),
            ops_completed: AtomicU64::new(0),
            bytes_transferred: AtomicU64::new(0),
            collective_time_us_total: AtomicU64::new(0),
            last_op_us: AtomicU64::new(0),
            max_op_us: AtomicU64::new(0),
            peer_rails,
            rail_pool: RailThreadPool::new(pool_workers),
            recv_scratch: Mutex::new(scratch),
        })
    }

    fn ensure_healthy(&self) -> Result<(), LatticeError> {
        if self.poisoned.load(Ordering::Acquire) {
            return Err(LatticeError::Transport(
                "TCP collective transport is poisoned".to_string(),
            ));
        }
        Ok(())
    }

    #[inline]
    fn record_completed_op(&self, elapsed: Duration) {
        let us = elapsed.as_micros().min(u64::MAX as u128) as u64;
        self.ops_completed.fetch_add(1, Ordering::Relaxed);
        self.collective_time_us_total
            .fetch_add(us, Ordering::Relaxed);
        self.last_op_us.store(us, Ordering::Relaxed);
        self.max_op_us.fetch_max(us, Ordering::Relaxed);
    }

    fn all_gather_unmeasured(&self, src: &[u8], dst: &mut [u8]) -> Result<(), LatticeError> {
        self.ensure_healthy()?;
        let world = self.world_size as usize;
        let local = self.local_rank as usize;
        let chunk = src.len();
        if dst.len() != chunk * world {
            return Err(LatticeError::Protocol(format!(
                "all_gather output length {} != {} * {world}",
                dst.len(),
                chunk
            )));
        }
        if world == 2 {
            let peer = 1 - local;
            let (first, second) = dst.split_at_mut(chunk);
            let (local_out, peer_out) = if local == 0 {
                (first, second)
            } else {
                (second, first)
            };
            let links = &self.peer_rails[peer];
            let active_rails = if chunk >= self.multi_rail_min_bytes {
                self.rails_per_peer
            } else {
                1
            };
            let res = if active_rails == 1 {
                local_out.copy_from_slice(src);
                links[0].exchange(src, peer_out)
            } else {
                let first_err: Mutex<Option<LatticeError>> = Mutex::new(None);
                let peer_base = peer_out.as_mut_ptr() as usize;
                let local_base = local_out.as_mut_ptr() as usize;
                self.rail_pool.run(active_rails, |r| {
                    let (off, len) = stripe_bounds(chunk, 1, r, active_rails);
                    if len == 0 {
                        return;
                    }
                    let s_slice = &src[off..off + len];
                    let p_slice = unsafe {
                        std::slice::from_raw_parts_mut((peer_base as *mut u8).add(off), len)
                    };
                    let l_slice = unsafe {
                        std::slice::from_raw_parts_mut((local_base as *mut u8).add(off), len)
                    };
                    l_slice.copy_from_slice(s_slice);
                    if let Err(e) = links[r].exchange(s_slice, p_slice) {
                        let mut g = first_err.lock().unwrap();
                        if g.is_none() {
                            *g = Some(e);
                        }
                    }
                });
                match first_err.into_inner().unwrap() {
                    Some(e) => Err(e),
                    None => Ok(()),
                }
            };
            if res.is_err() {
                self.poisoned.store(true, Ordering::Release);
            } else {
                self.bytes_transferred
                    .fetch_add((chunk * 2) as u64, Ordering::Relaxed);
            }
            return res;
        }

        let mut scratch = self
            .recv_scratch
            .lock()
            .map_err(|_| LatticeError::Transport("scratch mutex poisoned".into()))?;
        self.exchange_all_peers_into(1, |_| src, &mut scratch, chunk)?;

        for p in 0..world {
            let out_slice = &mut dst[p * chunk..(p + 1) * chunk];
            if p == local {
                out_slice.copy_from_slice(src);
            } else {
                out_slice.copy_from_slice(&scratch[p][..chunk]);
            }
        }
        Ok(())
    }

    /// Fused TP2 fast path: each persistent rail worker exchanges its stripe AND immediately runs
    /// L2-hot ARM64 NEON reduction into `dst` with zero extra barriers and zero heap allocations.
    fn tp2_fused_exchange_reduce(
        &self,
        peer: usize,
        dtype: CollectiveDtype,
        send_slice: &[u8],
        local_reduce_slice: &[u8],
        dst: &mut [u8],
    ) -> Result<(), LatticeError> {
        self.ensure_healthy()?;
        let total = dst.len();
        let elem = dtype.element_bytes();
        let mut scratch_guard = self
            .recv_scratch
            .lock()
            .map_err(|_| LatticeError::Transport("scratch mutex poisoned".into()))?;
        let scratch = &mut scratch_guard[peer];
        if scratch.len() < total {
            scratch.resize(total, 0);
        }
        let recv_buf = &mut scratch[..total];
        let links = &self.peer_rails[peer];
        let active_rails = if total >= self.multi_rail_min_bytes {
            self.rails_per_peer
        } else {
            1
        };
        let local_first = self.local_rank == 0;

        let res = if active_rails == 1 {
            links[0].exchange(send_slice, recv_buf).and_then(|()| {
                if local_first {
                    reduce_sum_pair(dtype, local_reduce_slice, recv_buf, dst)
                } else {
                    reduce_sum_pair(dtype, recv_buf, local_reduce_slice, dst)
                }
            })
        } else {
            let first_err: Mutex<Option<LatticeError>> = Mutex::new(None);
            let recv_base = recv_buf.as_mut_ptr() as usize;
            let dst_base = dst.as_mut_ptr() as usize;
            self.rail_pool.run(active_rails, |r| {
                let (off, len) = stripe_bounds(total, elem, r, active_rails);
                if len == 0 {
                    return;
                }
                let s_stripe = &send_slice[off..off + len];
                let l_stripe = &local_reduce_slice[off..off + len];
                let r_stripe = unsafe {
                    std::slice::from_raw_parts_mut((recv_base as *mut u8).add(off), len)
                };
                let d_stripe = unsafe {
                    std::slice::from_raw_parts_mut((dst_base as *mut u8).add(off), len)
                };
                let step = links[r].exchange(s_stripe, r_stripe).and_then(|()| {
                    if local_first {
                        reduce_sum_pair(dtype, l_stripe, r_stripe, d_stripe)
                    } else {
                        reduce_sum_pair(dtype, r_stripe, l_stripe, d_stripe)
                    }
                });
                if let Err(e) = step {
                    let mut g = first_err.lock().unwrap();
                    if g.is_none() {
                        *g = Some(e);
                    }
                }
            });
            match first_err.into_inner().unwrap() {
                Some(e) => Err(e),
                None => Ok(()),
            }
        };

        if res.is_err() {
            self.poisoned.store(true, Ordering::Release);
        } else {
            self.bytes_transferred
                .fetch_add((total * 2) as u64, Ordering::Relaxed);
        }
        res
    }

    /// Exchange pairwise slices with all peers in parallel in a single `RailThreadPool` epoch
    /// (zero OS thread spawns and deadlock-free across all `world` ranks).
    fn exchange_all_peers_into<'a, F>(
        &self,
        elem_bytes: usize,
        send_for_peer: F,
        recv_bufs: &mut [Vec<u8>],
        chunk_bytes: usize,
    ) -> Result<(), LatticeError>
    where
        F: Fn(usize) -> &'a [u8] + Sync,
    {
        let world = self.world_size as usize;
        let local = self.local_rank as usize;
        for (p, buf) in recv_bufs.iter_mut().enumerate() {
            if p != local && buf.len() < chunk_bytes {
                buf.resize(chunk_bytes, 0);
            }
        }
        if chunk_bytes == 0 {
            return Ok(());
        }
        let peers: Vec<usize> = (0..world).filter(|&p| p != local).collect();
        let recv_ptrs: Vec<usize> = recv_bufs
            .iter_mut()
            .map(|b| b.as_mut_ptr() as usize)
            .collect();
        let active_rails = if chunk_bytes >= self.multi_rail_min_bytes {
            self.rails_per_peer
        } else {
            1
        };
        let first_err: Mutex<Option<LatticeError>> = Mutex::new(None);
        self.rail_pool.run(peers.len() * active_rails, |lane| {
            let peer = peers[lane / active_rails];
            let r = lane % active_rails;
            let (off, len) = stripe_bounds(chunk_bytes, elem_bytes, r, active_rails);
            if len == 0 {
                return;
            }
            let s_all = send_for_peer(peer);
            let s_slice = &s_all[off..off + len];
            let r_slice = unsafe {
                std::slice::from_raw_parts_mut((recv_ptrs[peer] as *mut u8).add(off), len)
            };
            if let Err(e) = self.peer_rails[peer][r].exchange(s_slice, r_slice) {
                let mut g = first_err.lock().unwrap();
                if g.is_none() {
                    *g = Some(e);
                }
            }
        });
        let res = match first_err.into_inner().unwrap() {
            Some(e) => Err(e),
            None => Ok(()),
        };
        if res.is_err() {
            self.poisoned.store(true, Ordering::Release);
        } else {
            self.bytes_transferred
                .fetch_add((chunk_bytes * 2 * peers.len()) as u64, Ordering::Relaxed);
        }
        res
    }
}

impl CollectiveTransport for TcpRailTransport {
    fn world_size(&self) -> u32 {
        self.world_size
    }

    fn local_rank(&self) -> u32 {
        self.local_rank
    }

    fn rail_count(&self) -> usize {
        self.rails_per_peer
    }

    fn fabric_check(&self) -> Result<(), LatticeError> {
        self.ensure_healthy()?;
        let res = (|| {
            for (peer, links) in self.peer_rails.iter().enumerate() {
                if peer as u32 == self.local_rank {
                    continue;
                }
                let mut tx = [0u8; 4096];
                let mut expected = [0u8; 4096];
                fill_fabric_probe_payload(self.local_rank, peer as u32, &mut tx);
                fill_fabric_probe_payload(peer as u32, self.local_rank, &mut expected);
                for (rail_idx, link) in links.iter().enumerate() {
                    let mut rx = [0u8; 4096];
                    link.exchange(&tx, &mut rx)?;
                    if rx != expected {
                        return Err(LatticeError::Transport(format!(
                            "TCP FABRIC_CHECK payload mismatch from rank {peer} on rail {rail_idx}"
                        )));
                    }
                }
            }
            Ok(())
        })();
        if res.is_err() {
            self.poisoned.store(true, Ordering::Release);
        }
        res
    }

    fn barrier(&self, sequence: u64) -> Result<(), LatticeError> {
        let tx = sequence.to_le_bytes();
        let mut rx = [0u8; 8];
        self.all_reduce_sum(CollectiveDtype::U8, &tx, &mut rx)
    }

    fn all_reduce_sum(
        &self,
        dtype: CollectiveDtype,
        src: &[u8],
        dst: &mut [u8],
    ) -> Result<(), LatticeError> {
        self.ensure_healthy()?;
        let elem = dtype.element_bytes();
        if src.len() != dst.len() || !src.len().is_multiple_of(elem) {
            return Err(LatticeError::Protocol(format!(
                "all_reduce_sum invalid buffer sizes: src={} dst={} dtype={dtype:?}",
                src.len(),
                dst.len()
            )));
        }
        let world = self.world_size as usize;
        let local = self.local_rank as usize;

        // Zero-alloc fused per-rail stripe exchange + L2-hot ARM64 NEON reduction for TP2!
        if world == 2 {
            let op_start = Instant::now();
            let peer = 1 - local;
            self.tp2_fused_exchange_reduce(peer, dtype, src, src, dst)?;
            self.record_completed_op(op_start.elapsed());
            return Ok(());
        }

        // Bandwidth-optimal ReduceScatter + AllGather for world > 2 on large payloads.
        if src.len() >= DEFAULT_RSAG_MIN_BYTES && (src.len() / elem).is_multiple_of(world) {
            let shard_bytes = src.len() / world;
            let mut reduced_shard = vec![0u8; shard_bytes];
            self.reduce_scatter_sum(dtype, src, &mut reduced_shard)?;
            self.all_gather(&reduced_shard, dst)?;
            return Ok(());
        }

        let op_start = Instant::now();
        let mut scratch = self
            .recv_scratch
            .lock()
            .map_err(|_| LatticeError::Transport("scratch mutex poisoned".into()))?;
        self.exchange_all_peers_into(elem, |_| src, &mut scratch, src.len())?;

        let contribs: Vec<&[u8]> = (0..world)
            .map(|p| {
                if p == local {
                    src
                } else {
                    &scratch[p][..src.len()]
                }
            })
            .collect();
        reduce_sum_rank_order(dtype, &contribs, dst)?;
        self.record_completed_op(op_start.elapsed());
        Ok(())
    }

    fn all_gather(&self, src: &[u8], dst: &mut [u8]) -> Result<(), LatticeError> {
        let op_start = Instant::now();
        self.all_gather_unmeasured(src, dst)?;
        self.record_completed_op(op_start.elapsed());
        Ok(())
    }

    fn reduce_scatter_sum(
        &self,
        dtype: CollectiveDtype,
        src: &[u8],
        dst: &mut [u8],
    ) -> Result<(), LatticeError> {
        self.ensure_healthy()?;
        let op_start = Instant::now();
        let world = self.world_size as usize;
        let local = self.local_rank as usize;
        let shard = dst.len();
        let elem = dtype.element_bytes();
        if src.len() != shard * world || !shard.is_multiple_of(elem) {
            return Err(LatticeError::Protocol(format!(
                "reduce_scatter_sum invalid sizes: src={} dst={} world={world} dtype={dtype:?}",
                src.len(),
                shard
            )));
        }
        // Zero-alloc fused per-rail TP2 fast path!
        if world == 2 {
            let peer = 1 - local;
            let send_shard = &src[peer * shard..(peer + 1) * shard];
            let local_shard = &src[local * shard..(local + 1) * shard];
            self.tp2_fused_exchange_reduce(peer, dtype, send_shard, local_shard, dst)?;
            self.record_completed_op(op_start.elapsed());
            return Ok(());
        }

        let mut scratch = self
            .recv_scratch
            .lock()
            .map_err(|_| LatticeError::Transport("scratch mutex poisoned".into()))?;
        self.exchange_all_peers_into(
            elem,
            |peer| &src[peer * shard..(peer + 1) * shard],
            &mut scratch,
            shard,
        )?;
        let local_shard = &src[local * shard..(local + 1) * shard];
        let contribs: Vec<&[u8]> = (0..world)
            .map(|p| {
                if p == local {
                    local_shard
                } else {
                    &scratch[p][..shard]
                }
            })
            .collect();
        reduce_sum_rank_order(dtype, &contribs, dst)?;
        self.record_completed_op(op_start.elapsed());
        Ok(())
    }

    fn all_to_all(&self, src: &[u8], dst: &mut [u8]) -> Result<(), LatticeError> {
        self.ensure_healthy()?;
        let op_start = Instant::now();
        let world = self.world_size as usize;
        let local = self.local_rank as usize;
        if src.len() != dst.len() || !src.len().is_multiple_of(world) {
            return Err(LatticeError::Protocol(format!(
                "TCP all_to_all invalid sizes: src={} dst={} world={world}",
                src.len(),
                dst.len()
            )));
        }
        let chunk = src.len() / world;
        if chunk == 0 {
            self.record_completed_op(op_start.elapsed());
            return Ok(());
        }
        dst[local * chunk..(local + 1) * chunk]
            .copy_from_slice(&src[local * chunk..(local + 1) * chunk]);
        let peers: Vec<usize> = (0..world).filter(|&p| p != local).collect();
        let active_rails = if chunk >= self.multi_rail_min_bytes {
            self.rails_per_peer
        } else {
            1
        };
        let dst_base = dst.as_mut_ptr() as usize;
        let first_err: Mutex<Option<LatticeError>> = Mutex::new(None);
        self.rail_pool.run(peers.len() * active_rails, |lane| {
            let peer = peers[lane / active_rails];
            let r = lane % active_rails;
            let (off, len) = stripe_bounds(chunk, 1, r, active_rails);
            if len == 0 {
                return;
            }
            let s_slice = &src[peer * chunk + off..peer * chunk + off + len];
            let r_slice = unsafe {
                std::slice::from_raw_parts_mut((dst_base as *mut u8).add(peer * chunk + off), len)
            };
            if let Err(e) = self.peer_rails[peer][r].exchange(s_slice, r_slice) {
                let mut g = first_err.lock().unwrap();
                if g.is_none() {
                    *g = Some(e);
                }
            }
        });
        let res = match first_err.into_inner().unwrap() {
            Some(e) => Err(e),
            None => Ok(()),
        };
        if res.is_err() {
            self.poisoned.store(true, Ordering::Release);
            return res;
        }
        self.bytes_transferred
            .fetch_add((chunk * 2 * peers.len()) as u64, Ordering::Relaxed);
        self.record_completed_op(op_start.elapsed());
        Ok(())
    }

    fn broadcast(&self, root: u32, buf: &mut [u8]) -> Result<(), LatticeError> {
        self.ensure_healthy()?;
        let op_start = Instant::now();
        let world = self.world_size as usize;
        let local = self.local_rank as usize;
        let root_u = root as usize;
        if root_u >= world {
            return Err(LatticeError::InvalidTopology(format!(
                "TCP broadcast root {root} >= world_size {world}"
            )));
        }
        let total = buf.len();
        if total == 0 {
            self.record_completed_op(op_start.elapsed());
            return Ok(());
        }
        // Bandwidth-optimal Scatter + AllGather for world > 2 on large messages.
        if world > 2 && total >= DEFAULT_RSAG_MIN_BYTES && total.is_multiple_of(world) {
            let shard = total / world;
            let active_rails = if shard >= self.multi_rail_min_bytes {
                self.rails_per_peer
            } else {
                1
            };
            let my_shard = if local == root_u {
                let peers: Vec<usize> = (0..world).filter(|&p| p != local).collect();
                let first_err: Mutex<Option<LatticeError>> = Mutex::new(None);
                self.rail_pool.run(peers.len() * active_rails, |lane| {
                    let peer = peers[lane / active_rails];
                    let r = lane % active_rails;
                    let (off, len) = stripe_bounds(shard, 1, r, active_rails);
                    if len == 0 {
                        return;
                    }
                    let s_slice = &buf[peer * shard + off..peer * shard + off + len];
                    if let Err(e) = self.peer_rails[peer][r].send_only(s_slice) {
                        let mut g = first_err.lock().unwrap();
                        if g.is_none() {
                            *g = Some(e);
                        }
                    }
                });
                if let Some(e) = first_err.into_inner().unwrap() {
                    self.poisoned.store(true, Ordering::Release);
                    return Err(e);
                }
                self.bytes_transferred
                    .fetch_add((shard * peers.len()) as u64, Ordering::Relaxed);
                buf[local * shard..(local + 1) * shard].to_vec()
            } else {
                let mut rx = vec![0u8; shard];
                let rx_base = rx.as_mut_ptr() as usize;
                let first_err: Mutex<Option<LatticeError>> = Mutex::new(None);
                self.rail_pool.run(active_rails, |r| {
                    let (off, len) = stripe_bounds(shard, 1, r, active_rails);
                    if len == 0 {
                        return;
                    }
                    let r_slice = unsafe {
                        std::slice::from_raw_parts_mut((rx_base as *mut u8).add(off), len)
                    };
                    if let Err(e) = self.peer_rails[root_u][r].recv_only(r_slice) {
                        let mut g = first_err.lock().unwrap();
                        if g.is_none() {
                            *g = Some(e);
                        }
                    }
                });
                if let Some(e) = first_err.into_inner().unwrap() {
                    self.poisoned.store(true, Ordering::Release);
                    return Err(e);
                }
                self.bytes_transferred
                    .fetch_add(shard as u64, Ordering::Relaxed);
                rx
            };
            self.all_gather_unmeasured(&my_shard, buf)?;
            self.record_completed_op(op_start.elapsed());
            return Ok(());
        }

        // Direct 1-hop fanout from `root` to all peers simultaneously.
        let active_rails = if total >= self.multi_rail_min_bytes {
            self.rails_per_peer
        } else {
            1
        };
        let first_err: Mutex<Option<LatticeError>> = Mutex::new(None);
        if local == root_u {
            let peers: Vec<usize> = (0..world).filter(|&p| p != local).collect();
            self.rail_pool.run(peers.len() * active_rails, |lane| {
                let peer = peers[lane / active_rails];
                let r = lane % active_rails;
                let (off, len) = stripe_bounds(total, 1, r, active_rails);
                if len == 0 {
                    return;
                }
                if let Err(e) = self.peer_rails[peer][r].send_only(&buf[off..off + len]) {
                    let mut g = first_err.lock().unwrap();
                    if g.is_none() {
                        *g = Some(e);
                    }
                }
            });
            if let Some(e) = first_err.into_inner().unwrap() {
                self.poisoned.store(true, Ordering::Release);
                return Err(e);
            }
            self.bytes_transferred
                .fetch_add((total * peers.len()) as u64, Ordering::Relaxed);
        } else {
            let buf_base = buf.as_mut_ptr() as usize;
            self.rail_pool.run(active_rails, |r| {
                let (off, len) = stripe_bounds(total, 1, r, active_rails);
                if len == 0 {
                    return;
                }
                let r_slice = unsafe {
                    std::slice::from_raw_parts_mut((buf_base as *mut u8).add(off), len)
                };
                if let Err(e) = self.peer_rails[root_u][r].recv_only(r_slice) {
                    let mut g = first_err.lock().unwrap();
                    if g.is_none() {
                        *g = Some(e);
                    }
                }
            });
            if let Some(e) = first_err.into_inner().unwrap() {
                self.poisoned.store(true, Ordering::Release);
                return Err(e);
            }
            self.bytes_transferred
                .fetch_add(total as u64, Ordering::Relaxed);
        }
        self.record_completed_op(op_start.elapsed());
        Ok(())
    }

    fn stats(&self) -> CollectiveStats {
        CollectiveStats {
            ops_completed: self.ops_completed.load(Ordering::Acquire),
            bytes_transferred: self.bytes_transferred.load(Ordering::Acquire),
            rails_per_peer: self.rails_per_peer,
            poisoned: self.poisoned.load(Ordering::Acquire),
        }
    }

    fn telemetry(&self) -> CollectiveTelemetrySnapshot {
        CollectiveTelemetrySnapshot {
            backend_name: "tcp-rails",
            world_size: self.world_size,
            rank: self.local_rank,
            active_rails: self.rails_per_peer as u32,
            active_qps: 0,
            ops_completed: self.ops_completed.load(Ordering::Acquire),
            bytes_transferred: self.bytes_transferred.load(Ordering::Acquire),
            collective_time_us_total: self.collective_time_us_total.load(Ordering::Acquire),
            last_op_us: self.last_op_us.load(Ordering::Acquire),
            max_op_us: self.max_op_us.load(Ordering::Acquire),
            registered_external_regions: 0,
            poisoned: self.poisoned.load(Ordering::Acquire),
        }
    }
}

// ============================================================================
// CollectiveTransport impl for UC RDMA Transport
// ============================================================================

fn uc_all_gather_unmeasured<B: RdmaBackend>(
    uc: &UcCollectiveTransport<B>,
    src: &[u8],
    dst: &mut [u8],
) -> Result<(), LatticeError> {
    let world = uc.world_size() as usize;
    let local = uc.local_rank() as usize;
    let chunk = src.len();
    if dst.len() != chunk * world {
        return Err(LatticeError::Protocol(format!(
            "UC all_gather output length {} != {} * {world}",
            dst.len(),
            chunk
        )));
    }
    if world == 2 {
        let peer = 1 - local;
        let (first, second) = dst.split_at_mut(chunk);
        let (local_out, peer_out) = if local == 0 {
            (first, second)
        } else {
            (second, first)
        };
        uc.tp2_all_gather(peer, src, local_out, peer_out)?;
        return Ok(());
    }
    if uc.shape() == crate::fabric::FabricShape::Ring {
        uc.ring_all_gather(src, dst)?;
        return Ok(());
    }
    dst[local * chunk..(local + 1) * chunk].copy_from_slice(src);
    uc.exchange_all_peers_direct(|_| src, dst, chunk)?;
    Ok(())
}

impl<B: RdmaBackend> CollectiveTransport for UcCollectiveTransport<B> {
    fn world_size(&self) -> u32 {
        UcCollectiveTransport::world_size(self)
    }

    fn local_rank(&self) -> u32 {
        UcCollectiveTransport::local_rank(self)
    }

    fn rail_count(&self) -> usize {
        UcCollectiveTransport::rails_per_peer(self)
    }

    fn fabric_check(&self) -> Result<(), LatticeError> {
        self.run_fabric_check()
    }

    fn barrier(&self, sequence: u64) -> Result<(), LatticeError> {
        let tx = sequence.to_le_bytes();
        let mut rx = [0u8; 8];
        self.all_reduce_sum(CollectiveDtype::U8, &tx, &mut rx)
    }

    fn all_reduce_sum(
        &self,
        dtype: CollectiveDtype,
        src: &[u8],
        dst: &mut [u8],
    ) -> Result<(), LatticeError> {
        let world = self.world_size() as usize;
        let local = self.local_rank() as usize;
        let elem = dtype.element_bytes();
        if src.len() != dst.len() || !src.len().is_multiple_of(elem) {
            return Err(LatticeError::Protocol(format!(
                "UC all_reduce_sum invalid sizes: src={} dst={} dtype={dtype:?}",
                src.len(),
                dst.len()
            )));
        }
        if world == 2 {
            let op_start = Instant::now();
            let peer = 1 - local;
            self.tp2_fused_exchange_reduce(peer, dtype, src, src, dst)?;
            self.record_completed_op(op_start.elapsed());
            return Ok(());
        }
        if self.shape() == crate::fabric::FabricShape::Ring {
            let op_start = Instant::now();
            if (src.len() / elem).is_multiple_of(world) && src.len() >= world * elem * 64 {
                let shard_bytes = src.len() / world;
                let mut reduced_shard = vec![0u8; shard_bytes];
                self.ring_reduce_scatter_sum(dtype, src, &mut reduced_shard)?;
                self.ring_all_gather(&reduced_shard, dst)?;
            } else {
                // Small or non-divisible payload (e.g. 8-byte barrier): ring AllGather + rank-order reduce.
                let mut gathered = vec![0u8; src.len() * world];
                self.ring_all_gather(src, &mut gathered)?;
                let contribs: Vec<&[u8]> = (0..world)
                    .map(|p| &gathered[p * src.len()..(p + 1) * src.len()])
                    .collect();
                reduce_sum_rank_order(dtype, &contribs, dst)?;
            }
            self.record_completed_op(op_start.elapsed());
            return Ok(());
        }
        if src.len() >= DEFAULT_RSAG_MIN_BYTES && (src.len() / elem).is_multiple_of(world) {
            let shard_bytes = src.len() / world;
            let mut reduced_shard = vec![0u8; shard_bytes];
            self.reduce_scatter_sum(dtype, src, &mut reduced_shard)?;
            self.all_gather(&reduced_shard, dst)?;
            return Ok(());
        }

        let op_start = Instant::now();
        let mut recv_bufs: Vec<Vec<u8>> = (0..world)
            .map(|p| if p == local { Vec::new() } else { vec![0u8; src.len()] })
            .collect();
        self.exchange_all_peers(|_| src, &mut recv_bufs, src.len())?;

        let contribs: Vec<&[u8]> = (0..world)
            .map(|p| if p == local { src } else { recv_bufs[p].as_slice() })
            .collect();
        reduce_sum_rank_order(dtype, &contribs, dst)?;
        self.record_completed_op(op_start.elapsed());
        Ok(())
    }

    fn all_gather(&self, src: &[u8], dst: &mut [u8]) -> Result<(), LatticeError> {
        let op_start = Instant::now();
        uc_all_gather_unmeasured(self, src, dst)?;
        self.record_completed_op(op_start.elapsed());
        Ok(())
    }

    fn reduce_scatter_sum(
        &self,
        dtype: CollectiveDtype,
        src: &[u8],
        dst: &mut [u8],
    ) -> Result<(), LatticeError> {
        let op_start = Instant::now();
        let world = self.world_size() as usize;
        let local = self.local_rank() as usize;
        let shard = dst.len();
        if src.len() != shard * world || !shard.is_multiple_of(dtype.element_bytes()) {
            return Err(LatticeError::Protocol(format!(
                "UC reduce_scatter_sum invalid sizes: src={} dst={} world={world}",
                src.len(),
                shard
            )));
        }
        if world == 2 {
            let peer = 1 - local;
            let send_shard = &src[peer * shard..(peer + 1) * shard];
            let local_shard = &src[local * shard..(local + 1) * shard];
            self.tp2_fused_exchange_reduce(peer, dtype, send_shard, local_shard, dst)?;
            self.record_completed_op(op_start.elapsed());
            return Ok(());
        }
        if self.shape() == crate::fabric::FabricShape::Ring {
            self.ring_reduce_scatter_sum(dtype, src, dst)?;
            self.record_completed_op(op_start.elapsed());
            return Ok(());
        }
        let mut recv_bufs: Vec<Vec<u8>> = (0..world)
            .map(|p| if p == local { Vec::new() } else { vec![0u8; shard] })
            .collect();
        self.exchange_all_peers(
            |peer| &src[peer * shard..(peer + 1) * shard],
            &mut recv_bufs,
            shard,
        )?;
        let local_shard = &src[local * shard..(local + 1) * shard];
        let contribs: Vec<&[u8]> = (0..world)
            .map(|p| {
                if p == local {
                    local_shard
                } else {
                    recv_bufs[p].as_slice()
                }
            })
            .collect();
        reduce_sum_rank_order(dtype, &contribs, dst)?;
        self.record_completed_op(op_start.elapsed());
        Ok(())
    }

    fn all_to_all(&self, src: &[u8], dst: &mut [u8]) -> Result<(), LatticeError> {
        let op_start = Instant::now();
        let world = self.world_size() as usize;
        let local = self.local_rank() as usize;
        if src.len() != dst.len() || !src.len().is_multiple_of(world) {
            return Err(LatticeError::Protocol(format!(
                "UC all_to_all invalid sizes: src={} dst={} world={world}",
                src.len(),
                dst.len()
            )));
        }
        let chunk = src.len() / world;
        if chunk == 0 {
            self.record_completed_op(op_start.elapsed());
            return Ok(());
        }
        if world == 2 {
            let peer = 1 - local;
            let src_for_peer = &src[peer * chunk..(peer + 1) * chunk];
            let src_for_local = &src[local * chunk..(local + 1) * chunk];
            let (first, second) = dst.split_at_mut(chunk);
            let (local_out, peer_out) = if local == 0 {
                (first, second)
            } else {
                (second, first)
            };
            self.tp2_exchange_with_local_copy(peer, src_for_peer, src_for_local, local_out, peer_out)?;
            self.record_completed_op(op_start.elapsed());
            return Ok(());
        }
        if self.shape() == crate::fabric::FabricShape::Ring {
            self.ring_all_to_all(src, dst)?;
            self.record_completed_op(op_start.elapsed());
            return Ok(());
        }
        dst[local * chunk..(local + 1) * chunk]
            .copy_from_slice(&src[local * chunk..(local + 1) * chunk]);
        self.exchange_all_peers_direct(|p| &src[p * chunk..(p + 1) * chunk], dst, chunk)?;
        self.record_completed_op(op_start.elapsed());
        Ok(())
    }

    fn broadcast(&self, root: u32, buf: &mut [u8]) -> Result<(), LatticeError> {
        let op_start = Instant::now();
        let world = self.world_size() as usize;
        let local = self.local_rank() as usize;
        let root_u = root as usize;
        if root_u >= world {
            return Err(LatticeError::InvalidTopology(format!(
                "UC broadcast root {root} >= world_size {world}"
            )));
        }
        let total = buf.len();
        if total == 0 {
            self.record_completed_op(op_start.elapsed());
            return Ok(());
        }
        if world == 2 {
            let peer = 1 - local;
            // Align multi-rail UC broadcast entry before blasting parallel QPs.
            if total >= self.multi_rail_min_bytes() {
                self.broadcast_ready_sync(root)?;
            }
            if local == root_u {
                self.send_to_peer(peer, buf)?;
            } else {
                self.recv_from_peer(peer, buf)?;
            }
            self.record_completed_op(op_start.elapsed());
            return Ok(());
        }
        if self.shape() == crate::fabric::FabricShape::Ring {
            self.ring_broadcast(root, buf)?;
            self.record_completed_op(op_start.elapsed());
            return Ok(());
        }
        // Align FullMesh ranks before root initiates one-way UC fanout / scatter.
        self.broadcast_ready_sync(root)?;
        // FullMesh: bandwidth-optimal Scatter + AllGather for large messages, 1-hop fanout for small.
        if total >= DEFAULT_RSAG_MIN_BYTES && total.is_multiple_of(world) {
            let shard = total / world;
            let my_shard = if local == root_u {
                self.send_all_peers(|p| &buf[p * shard..(p + 1) * shard], shard)?;
                buf[local * shard..(local + 1) * shard].to_vec()
            } else {
                let mut rx = vec![0u8; shard];
                self.recv_from_peer(root_u, &mut rx)?;
                rx
            };
            uc_all_gather_unmeasured(self, &my_shard, buf)?;
            self.record_completed_op(op_start.elapsed());
            return Ok(());
        }
        if local == root_u {
            self.send_all_peers(|_| buf, total)?;
        } else {
            self.recv_from_peer(root_u, buf)?;
        }
        self.record_completed_op(op_start.elapsed());
        Ok(())
    }

    unsafe fn register_external_region(
        &self,
        ptr: *mut u8,
        len: usize,
    ) -> Result<Option<RegisteredRegionId>, LatticeError> {
        let id = unsafe { self.register_external_raw_id(ptr, len)? };
        Ok(Some(RegisteredRegionId(id)))
    }

    fn deregister_external_region(&self, region: RegisteredRegionId) {
        self.deregister_external_raw_id(region.0);
    }

    unsafe fn all_reduce_sum_registered_raw(
        &self,
        dtype: CollectiveDtype,
        src_region: RegisteredRegionId,
        src: &[u8],
        dst: &mut [u8],
    ) -> Result<(), LatticeError> {
        unsafe { self.all_reduce_sum_registered_slices(dtype, src_region.0, src, dst) }
    }

    unsafe fn all_gather_registered_raw(
        &self,
        src_region: RegisteredRegionId,
        src: &[u8],
        dst_region: RegisteredRegionId,
        dst: &mut [u8],
    ) -> Result<(), LatticeError> {
        unsafe { self.all_gather_registered_slices(src_region.0, src, dst_region.0, dst) }
    }

    unsafe fn reduce_scatter_sum_registered_raw(
        &self,
        dtype: CollectiveDtype,
        src_region: RegisteredRegionId,
        src: &[u8],
        dst: &mut [u8],
    ) -> Result<(), LatticeError> {
        unsafe { self.reduce_scatter_sum_registered_slices(dtype, src_region.0, src, dst) }
    }

    unsafe fn all_to_all_registered_raw(
        &self,
        src_region: RegisteredRegionId,
        src: &[u8],
        dst_region: RegisteredRegionId,
        dst: &mut [u8],
    ) -> Result<(), LatticeError> {
        unsafe { self.all_to_all_registered_slices(src_region.0, src, dst_region.0, dst) }
    }

    unsafe fn broadcast_registered_raw(
        &self,
        root: u32,
        region: RegisteredRegionId,
        buf: &mut [u8],
    ) -> Result<(), LatticeError> {
        unsafe { self.broadcast_registered_slices(root, region.0, buf) }
    }

    fn stats(&self) -> CollectiveStats {
        CollectiveStats {
            ops_completed: self.ops_completed(),
            bytes_transferred: self.bytes_transferred(),
            rails_per_peer: self.rails_per_peer(),
            poisoned: self.is_poisoned(),
        }
    }

    fn telemetry(&self) -> CollectiveTelemetrySnapshot {
        CollectiveTelemetrySnapshot {
            backend_name: "tb5-rdma-uc",
            world_size: self.world_size(),
            rank: self.local_rank(),
            active_rails: self.physical_rails() as u32,
            active_qps: self.active_qps(),
            ops_completed: self.ops_completed(),
            bytes_transferred: self.bytes_transferred(),
            collective_time_us_total: self.collective_time_us_total(),
            last_op_us: self.last_op_us(),
            max_op_us: self.max_op_us(),
            registered_external_regions: self.registered_external_regions(),
            poisoned: self.is_poisoned(),
        }
    }
}
