//! Multi-rail collective transport trait, FP32-accumulated BF16/F16/F32 reductions,
//! full-duplex striped TCP transport, and UC RDMA collective adapter.

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use crate::error::LatticeError;
use crate::fabric::MAX_RAILS;
use crate::rdma::{RdmaBackend, UcCollectiveTransport, fill_fabric_probe_payload};
use crate::rendezvous::connect_with_retry_from;

/// Default payload byte threshold at which striping activates across all parallel rails.
///
/// Set far below JACCL's 256 KiB threshold so 2–3× 80 Gb/s TB5 cables overlap even on mid-sized
/// decode/verify activations while keeping tiny control/decode payloads on rail 0.
pub const DEFAULT_MULTI_RAIL_MIN_BYTES: usize = 8 * 1024;

/// Payload threshold above which `world > 2` switches from direct all-reduce to reduce-scatter + all-gather.
pub const DEFAULT_RSAG_MIN_BYTES: usize = 64 * 1024;

/// Default socket send/receive buffer size per data rail (4 MiB).
const RAIL_SOCKET_BUF_BYTES: libc::c_int = 4 * 1024 * 1024;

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

    fn stats(&self) -> CollectiveStats;
}

/// Convert IEEE-754 binary16 bits to `f32`.
#[inline]
fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let frac = (bits & 0x03ff) as u32;
    if exp == 0 {
        if frac == 0 {
            f32::from_bits(sign)
        } else {
            let val = (frac as f32) * (2.0_f32).powi(-24);
            if sign != 0 { -val } else { val }
        }
    } else if exp == 31 {
        f32::from_bits(sign | 0x7f80_0000 | (frac << 13))
    } else {
        f32::from_bits(sign | ((exp + 112) << 23) | (frac << 13))
    }
}

/// Convert `f32` to IEEE-754 binary16 bits (round-to-nearest-even).
#[inline]
fn f32_to_f16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x007f_ffff;
    if exp == 255 {
        return sign | 0x7c00 | if frac != 0 { 0x0200 } else { 0 };
    }
    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7c00;
    }
    if unbiased < -24 {
        return sign;
    }
    if unbiased < -14 {
        let shift = (-14 - unbiased) as u32;
        let mant = (frac | 0x0080_0000) >> (shift + 13);
        return sign | (mant as u16);
    }
    let h_exp = ((unbiased + 15) as u16) << 10;
    let rounded = frac + 0x0000_0fff + ((frac >> 13) & 1);
    if (rounded & 0x0080_0000) != 0 {
        sign | (h_exp + 0x0400)
    } else {
        sign | h_exp | ((rounded >> 13) as u16)
    }
}

#[inline]
fn bf16_bits_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

#[inline]
fn f32_to_bf16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    if val.is_nan() {
        return ((bits >> 16) as u16) | 0x0040;
    }
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7fff + lsb);
    (rounded >> 16) as u16
}

/// Elementwise in-place sum `dst[i] += src[i]` using FP32 accumulation for BF16/F16/F32.
pub fn reduce_sum_in_place(
    dtype: CollectiveDtype,
    dst: &mut [u8],
    src: &[u8],
) -> Result<(), LatticeError> {
    if dst.len() != src.len() || !dst.len().is_multiple_of(dtype.element_bytes()) {
        return Err(LatticeError::Protocol(format!(
            "reduce_sum_in_place invalid lengths: dst={} src={} dtype={dtype:?}",
            dst.len(),
            src.len()
        )));
    }
    match dtype {
        CollectiveDtype::F32 => {
            for (d, s) in dst.chunks_exact_mut(4).zip(src.chunks_exact(4)) {
                let a = f32::from_le_bytes([d[0], d[1], d[2], d[3]]);
                let b = f32::from_le_bytes([s[0], s[1], s[2], s[3]]);
                d.copy_from_slice(&(a + b).to_le_bytes());
            }
        }
        CollectiveDtype::Bf16 => {
            for (d, s) in dst.chunks_exact_mut(2).zip(src.chunks_exact(2)) {
                let a = bf16_bits_to_f32(u16::from_le_bytes([d[0], d[1]]));
                let b = bf16_bits_to_f32(u16::from_le_bytes([s[0], s[1]]));
                d.copy_from_slice(&f32_to_bf16_bits(a + b).to_le_bytes());
            }
        }
        CollectiveDtype::F16 => {
            for (d, s) in dst.chunks_exact_mut(2).zip(src.chunks_exact(2)) {
                let a = f16_bits_to_f32(u16::from_le_bytes([d[0], d[1]]));
                let b = f16_bits_to_f32(u16::from_le_bytes([s[0], s[1]]));
                d.copy_from_slice(&f32_to_f16_bits(a + b).to_le_bytes());
            }
        }
        CollectiveDtype::U8 => {
            for (d, s) in dst.iter_mut().zip(src.iter()) {
                *d = d.wrapping_add(*s);
            }
        }
    }
    Ok(())
}

/// Deterministic rank-order reduction across `contributions[0..world]` into `dst`.
pub fn reduce_sum_rank_order(
    dtype: CollectiveDtype,
    contributions: &[&[u8]],
    dst: &mut [u8],
) -> Result<(), LatticeError> {
    if contributions.is_empty() {
        return Ok(());
    }
    let elem = dtype.element_bytes();
    if !dst.len().is_multiple_of(elem) {
        return Err(LatticeError::Protocol(format!(
            "output byte length {} not divisible by dtype size {elem}",
            dst.len()
        )));
    }
    for c in contributions {
        if c.len() != dst.len() {
            return Err(LatticeError::Protocol(format!(
                "contribution length {} != output length {}",
                c.len(),
                dst.len()
            )));
        }
    }
    match dtype {
        CollectiveDtype::F32 => {
            let count = dst.len() / 4;
            for i in 0..count {
                let off = i * 4;
                let mut acc = 0.0_f32;
                for c in contributions {
                    acc += f32::from_le_bytes([c[off], c[off + 1], c[off + 2], c[off + 3]]);
                }
                dst[off..off + 4].copy_from_slice(&acc.to_le_bytes());
            }
        }
        CollectiveDtype::Bf16 => {
            let count = dst.len() / 2;
            for i in 0..count {
                let off = i * 2;
                let mut acc = 0.0_f32;
                for c in contributions {
                    acc += bf16_bits_to_f32(u16::from_le_bytes([c[off], c[off + 1]]));
                }
                dst[off..off + 2].copy_from_slice(&f32_to_bf16_bits(acc).to_le_bytes());
            }
        }
        CollectiveDtype::F16 => {
            let count = dst.len() / 2;
            for i in 0..count {
                let off = i * 2;
                let mut acc = 0.0_f32;
                for c in contributions {
                    acc += f16_bits_to_f32(u16::from_le_bytes([c[off], c[off + 1]]));
                }
                dst[off..off + 2].copy_from_slice(&f32_to_f16_bits(acc).to_le_bytes());
            }
        }
        CollectiveDtype::U8 => {
            dst.copy_from_slice(contributions[0]);
            for c in &contributions[1..] {
                for (d, s) in dst.iter_mut().zip(c.iter()) {
                    *d = d.wrapping_add(*s);
                }
            }
        }
    }
    Ok(())
}

// ============================================================================
// Multi-Rail Full-Duplex TCP Collective Transport
// ============================================================================

struct TcpRailLink {
    tx: Mutex<TcpStream>,
    rx: Mutex<TcpStream>,
}

impl TcpRailLink {
    fn from_stream(stream: TcpStream, timeout: Duration) -> Result<Self, LatticeError> {
        configure_data_socket(&stream, timeout)?;
        let rx = stream.try_clone()?;
        Ok(Self {
            tx: Mutex::new(stream),
            rx: Mutex::new(rx),
        })
    }

    /// Simultaneous full-duplex send + recv on this single TCP rail.
    fn exchange(&self, send_buf: &[u8], recv_buf: &mut [u8]) -> Result<(), LatticeError> {
        if send_buf.is_empty() && recv_buf.is_empty() {
            return Ok(());
        }
        // For tiny payloads (< 16 KiB) avoid spawning a thread; write first (fits in socket buffer) then read.
        if send_buf.len() < 16 * 1024 && recv_buf.len() < 16 * 1024 {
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
        std::thread::scope(|scope| {
            let tx_handle = scope.spawn(|| -> Result<(), LatticeError> {
                let mut tx = self
                    .tx
                    .lock()
                    .map_err(|_| LatticeError::Transport("rail tx mutex poisoned".into()))?;
                if !send_buf.is_empty() {
                    tx.write_all(send_buf)?;
                }
                Ok(())
            });
            let rx_res: Result<(), LatticeError> = (|| {
                let mut rx = self
                    .rx
                    .lock()
                    .map_err(|_| LatticeError::Transport("rail rx mutex poisoned".into()))?;
                if !recv_buf.is_empty() {
                    rx.read_exact(recv_buf)?;
                }
                Ok(())
            })();
            let tx_res = tx_handle
                .join()
                .map_err(|_| LatticeError::Transport("rail tx thread panicked".into()))?;
            tx_res?;
            rx_res
        })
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

/// Multi-rail full-duplex TCP transport supporting `1..=6` parallel cables per peer.
pub struct TcpRailTransport {
    world_size: u32,
    local_rank: u32,
    rails_per_peer: usize,
    multi_rail_min_bytes: usize,
    poisoned: AtomicBool,
    ops_completed: AtomicU64,
    bytes_transferred: AtomicU64,
    /// `peer_rails[peer][rail]` — empty for `peer == local_rank`.
    peer_rails: Vec<Vec<TcpRailLink>>,
}

/// Pre-bound per-rail TCP listeners created before rendezvous so actual OS-assigned ports
/// can be advertised in [`crate::rendezvous::RendezvousHello::rail_addrs`].
pub struct TcpRailListeners {
    listeners: Vec<TcpListener>,
    addrs: Vec<String>,
}

impl TcpRailListeners {
    /// Bind one listener per requested rail address (use port `0` for OS-assigned ephemeral ports).
    pub fn bind(bind_addrs: &[SocketAddr]) -> Result<Self, LatticeError> {
        if bind_addrs.is_empty() || bind_addrs.len() > MAX_RAILS {
            return Err(LatticeError::InvalidTopology(format!(
                "rail listener count {} must be in 1..={MAX_RAILS}",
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
    ///
    /// For every unordered pair `(a, b)` with `a < b`: rank `a` accepts `rails` connections from
    /// rank `b`, and rank `b` connects to rank `a`'s advertised rail listeners.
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

        // Outgoing connections to all lower-ranked peers (`peer < local_rank`), in parallel per rail.
        let outgoing_peers: Vec<usize> = (0..local_rank as usize).collect();
        // Incoming connections from all higher-ranked peers (`peer > local_rank`).
        let incoming_count = (world_size - 1 - local_rank) as usize;

        let (accepted, connected) = std::thread::scope(|scope| {
            let accept_handle = scope.spawn(|| -> Result<Vec<(usize, usize, TcpRailLink)>, LatticeError> {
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
                                    u32::from_le_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]) as usize;
                                let wire_rail =
                                    u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]) as usize;
                                if peer_rank <= local_rank as usize
                                    || peer_rank >= world_size as usize
                                    || wire_rail != rail_idx
                                {
                                    return Err(LatticeError::Protocol(format!(
                                        "invalid rail handshake peer={peer_rank} rail={wire_rail}"
                                    )));
                                }
                                out.push((peer_rank, rail_idx, TcpRailLink::from_stream(stream, timeout)?));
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
                        let addr: SocketAddr = all_rail_addrs[peer][rail_idx].parse().map_err(|e| {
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

        Ok(Self {
            world_size,
            local_rank,
            rails_per_peer: rails,
            multi_rail_min_bytes: multi_rail_min_bytes.max(16),
            poisoned: AtomicBool::new(false),
            ops_completed: AtomicU64::new(0),
            bytes_transferred: AtomicU64::new(0),
            peer_rails,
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

    fn exchange_with_peer(
        &self,
        peer: usize,
        send_buf: &[u8],
        recv_buf: &mut [u8],
    ) -> Result<(), LatticeError> {
        self.ensure_healthy()?;
        let links = &self.peer_rails[peer];
        let active_rails = if send_buf.len() >= self.multi_rail_min_bytes {
            self.rails_per_peer
        } else {
            1
        };
        let recv_len = recv_buf.len();
        let res = if active_rails == 1 {
            links[0].exchange(send_buf, recv_buf)
        } else {
            let total = send_buf.len();
            let base = total / active_rails;
            let rem = total % active_rails;
            std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(active_rails);
                let mut offset = 0usize;
                let mut recv_rest = recv_buf;
                for (r, link) in links.iter().take(active_rails).enumerate() {
                    let len = base + usize::from(r < rem);
                    let s_slice = &send_buf[offset..offset + len];
                    let (r_slice, next_rest) = recv_rest.split_at_mut(len);
                    recv_rest = next_rest;
                    offset += len;
                    handles.push(scope.spawn(move || link.exchange(s_slice, r_slice)));
                }
                for h in handles {
                    h.join().map_err(|_| {
                        LatticeError::Transport("TCP rail stripe thread panicked".into())
                    })??;
                }
                Ok(())
            })
        };
        if res.is_err() {
            self.poisoned.store(true, Ordering::Release);
        } else {
            self.bytes_transferred
                .fetch_add((send_buf.len() + recv_len) as u64, Ordering::Relaxed);
        }
        res
    }

    /// Exchange pairwise payloads with all peers in parallel.
    fn exchange_all_peers<F>(
        &self,
        mut send_for_peer: F,
        recv_bufs: &mut [Vec<u8>],
    ) -> Result<(), LatticeError>
    where
        F: FnMut(usize) -> Vec<u8>,
    {
        let world = self.world_size as usize;
        let local = self.local_rank as usize;
        let send_slices: Vec<Vec<u8>> = (0..world)
            .map(|p| if p == local { Vec::new() } else { send_for_peer(p) })
            .collect();

        let res = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(world - 1);
            for (peer, (s_buf, r_buf)) in send_slices.iter().zip(recv_bufs.iter_mut()).enumerate() {
                if peer == local {
                    continue;
                }
                handles.push(scope.spawn(move || self.exchange_with_peer(peer, s_buf, r_buf)));
            }
            for h in handles {
                h.join().map_err(|_| {
                    LatticeError::Transport("peer exchange worker thread panicked".into())
                })??;
            }
            Ok(())
        });
        if res.is_err() {
            self.poisoned.store(true, Ordering::Release);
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
        if src.len() != dst.len() || !src.len().is_multiple_of(dtype.element_bytes()) {
            return Err(LatticeError::Protocol(format!(
                "all_reduce_sum invalid buffer sizes: src={} dst={} dtype={dtype:?}",
                src.len(),
                dst.len()
            )));
        }
        let world = self.world_size as usize;
        let local = self.local_rank as usize;
        let elem = dtype.element_bytes();

        // Large-message bandwidth-optimal ReduceScatter + AllGather for world > 2.
        if world > 2
            && src.len() >= DEFAULT_RSAG_MIN_BYTES
            && (src.len() / elem).is_multiple_of(world)
        {
            let shard_bytes = src.len() / world;
            let mut reduced_shard = vec![0u8; shard_bytes];
            self.reduce_scatter_sum(dtype, src, &mut reduced_shard)?;
            self.all_gather(&reduced_shard, dst)?;
            return Ok(());
        }

        // Direct fully-connected exchange (optimal latency for world == 2 and small decode payloads).
        let mut recv_bufs: Vec<Vec<u8>> = (0..world)
            .map(|p| if p == local { Vec::new() } else { vec![0u8; src.len()] })
            .collect();
        self.exchange_all_peers(|_| src.to_vec(), &mut recv_bufs)?;

        let contribs: Vec<&[u8]> = (0..world)
            .map(|p| if p == local { src } else { recv_bufs[p].as_slice() })
            .collect();
        reduce_sum_rank_order(dtype, &contribs, dst)?;
        self.ops_completed.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    fn all_gather(&self, src: &[u8], dst: &mut [u8]) -> Result<(), LatticeError> {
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
        let mut recv_bufs: Vec<Vec<u8>> = (0..world)
            .map(|p| if p == local { Vec::new() } else { vec![0u8; chunk] })
            .collect();
        self.exchange_all_peers(|_| src.to_vec(), &mut recv_bufs)?;

        for (p, r_buf) in recv_bufs.iter().enumerate() {
            let out_slice = &mut dst[p * chunk..(p + 1) * chunk];
            if p == local {
                out_slice.copy_from_slice(src);
            } else {
                out_slice.copy_from_slice(r_buf);
            }
        }
        self.ops_completed.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    fn reduce_scatter_sum(
        &self,
        dtype: CollectiveDtype,
        src: &[u8],
        dst: &mut [u8],
    ) -> Result<(), LatticeError> {
        self.ensure_healthy()?;
        let world = self.world_size as usize;
        let local = self.local_rank as usize;
        let shard = dst.len();
        if src.len() != shard * world || !shard.is_multiple_of(dtype.element_bytes()) {
            return Err(LatticeError::Protocol(format!(
                "reduce_scatter_sum invalid sizes: src={} dst={} world={world} dtype={dtype:?}",
                src.len(),
                shard
            )));
        }
        let mut recv_bufs: Vec<Vec<u8>> = (0..world)
            .map(|p| if p == local { Vec::new() } else { vec![0u8; shard] })
            .collect();
        self.exchange_all_peers(
            |peer| src[peer * shard..(peer + 1) * shard].to_vec(),
            &mut recv_bufs,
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
        self.ops_completed.fetch_add(1, Ordering::Relaxed);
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
}

// ============================================================================
// CollectiveTransport impl for UC RDMA Transport
// ============================================================================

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
        if world > 2
            && src.len() >= DEFAULT_RSAG_MIN_BYTES
            && (src.len() / elem).is_multiple_of(world)
        {
            let shard_bytes = src.len() / world;
            let mut reduced_shard = vec![0u8; shard_bytes];
            self.reduce_scatter_sum(dtype, src, &mut reduced_shard)?;
            self.all_gather(&reduced_shard, dst)?;
            return Ok(());
        }

        let mut recv_bufs: Vec<Vec<u8>> = (0..world)
            .map(|p| if p == local { Vec::new() } else { vec![0u8; src.len()] })
            .collect();
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(world - 1);
            for (peer, r_buf) in recv_bufs.iter_mut().enumerate() {
                if peer == local {
                    continue;
                }
                handles.push(scope.spawn(move || self.exchange_with_peer(peer, src, r_buf)));
            }
            for h in handles {
                h.join()
                    .map_err(|_| LatticeError::Transport("UC peer worker panicked".into()))??;
            }
            Ok::<_, LatticeError>(())
        })?;

        let contribs: Vec<&[u8]> = (0..world)
            .map(|p| if p == local { src } else { recv_bufs[p].as_slice() })
            .collect();
        reduce_sum_rank_order(dtype, &contribs, dst)?;
        self.bump_ops();
        Ok(())
    }

    fn all_gather(&self, src: &[u8], dst: &mut [u8]) -> Result<(), LatticeError> {
        let world = self.world_size() as usize;
        let local = self.local_rank() as usize;
        let chunk = src.len();
        if dst.len() != chunk * world {
            return Err(LatticeError::Protocol(format!(
                "UC all_gather output length {} != {} * {world}",
                dst.len(),
                chunk
            )));
        }
        let mut recv_bufs: Vec<Vec<u8>> = (0..world)
            .map(|p| if p == local { Vec::new() } else { vec![0u8; chunk] })
            .collect();
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(world - 1);
            for (peer, r_buf) in recv_bufs.iter_mut().enumerate() {
                if peer == local {
                    continue;
                }
                handles.push(scope.spawn(move || self.exchange_with_peer(peer, src, r_buf)));
            }
            for h in handles {
                h.join()
                    .map_err(|_| LatticeError::Transport("UC peer worker panicked".into()))??;
            }
            Ok::<_, LatticeError>(())
        })?;
        for (p, r_buf) in recv_bufs.iter().enumerate() {
            let out_slice = &mut dst[p * chunk..(p + 1) * chunk];
            if p == local {
                out_slice.copy_from_slice(src);
            } else {
                out_slice.copy_from_slice(r_buf);
            }
        }
        self.bump_ops();
        Ok(())
    }

    fn reduce_scatter_sum(
        &self,
        dtype: CollectiveDtype,
        src: &[u8],
        dst: &mut [u8],
    ) -> Result<(), LatticeError> {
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
        let mut recv_bufs: Vec<Vec<u8>> = (0..world)
            .map(|p| if p == local { Vec::new() } else { vec![0u8; shard] })
            .collect();
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(world - 1);
            for (peer, r_buf) in recv_bufs.iter_mut().enumerate() {
                if peer == local {
                    continue;
                }
                let s_slice = &src[peer * shard..(peer + 1) * shard];
                handles.push(scope.spawn(move || self.exchange_with_peer(peer, s_slice, r_buf)));
            }
            for h in handles {
                h.join()
                    .map_err(|_| LatticeError::Transport("UC peer worker panicked".into()))??;
            }
            Ok::<_, LatticeError>(())
        })?;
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
        self.bump_ops();
        Ok(())
    }

    fn stats(&self) -> CollectiveStats {
        CollectiveStats {
            ops_completed: self.ops_completed(),
            bytes_transferred: self.bytes_transferred(),
            rails_per_peer: self.rails_per_peer(),
            poisoned: self.is_poisoned(),
        }
    }
}
