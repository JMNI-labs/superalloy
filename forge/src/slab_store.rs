//! Zero-copy, multi-threaded `F_NOCACHE` NVMe `TieredSlabStore` for streaming 16 KiB-aligned
//! per-layer weight slabs directly into pinned or double-buffered Metal 4 `MTLBuffer`s.
//!
//! Orthogonal weight-streaming primitive usable by both diffusion cores and large autoregressive
//! cores (strictly recipe-free, zero model-family names, zero page-cache bloat on Apple Silicon):
//! - Opens each slab shard via `superalloy_flux::DirectFile` (`F_NOCACHE=1`, `F_RDAHEAD=0`).
//! - Enforces safe relative paths, 16 KiB alignment on `data_offset` and `byte_length`, and
//!   exact `fstat` bounds checks on `open()` (sub-millisecond startup, zero eager disk reads by
//!   default).
//! - Supports opt-in startup verification (`TieredSlabConfig::verify_on_open`), explicit
//!   on-demand verification (`TieredSlabStore::verify_all_slabs`), and opt-in on-stream
//!   verification (`TieredSlabConfig::verify_on_stream`).
//! - By default (`config.resident_slab_count == None`), honors every slab's contract
//!   `pin_resident == true` declaration; when `config.resident_slab_count == Some(cap)` is set,
//!   strictly caps pinned resident slabs at `min(cap, descs.len())`, prioritizing
//!   `desc.pin_resident == true` slabs first while preserving declaration order.
//! - Allocates 2 ping-pong 16 KiB-aligned `MTLStorageModeShared` staging `quench::Buffer`s
//!   whenever any slab is non-resident or `min_staging_slot_bytes > 0` (declared
//!   `slab_staging_allocation_ids`), and streams non-resident slabs asynchronously on a persistent
//!   N-thread `pread` worker pool (default 4 threads, 16 MiB chunks, zero per-slab thread spawn)
//!   directly into GPU-visible unified memory, guarded by RAII [`SlabBufferView`] slot leases.

use std::collections::{HashMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::Instant;

use sha2::{Digest, Sha256};
use superalloy_flux::{
    align_up, set_current_thread_qos, DirectFile, MappedRegion, ThreadQosClass, PAGE_SIZE_BYTES,
};
use superalloy_ingot::proto::{TieredSlabDesc, ValueBinding, ValueSource};
use superalloy_quench::{Buffer, Device};

use crate::error::ForgeError;

/// Default multi-threaded `F_NOCACHE` `pread` chunk size (16 MiB — optimal on Apple NVMe).
pub const SLAB_IO_CHUNK_BYTES: usize = 16 * 1024 * 1024;
/// Default worker count for parallel `F_NOCACHE` slab streaming.
pub const DEFAULT_SLAB_IO_WORKERS: usize = 4;
/// Number of double-buffered ping-pong staging slots (`slot 0` and `slot 1`).
pub const SLAB_PING_PONG_SLOTS: usize = 2;
/// Streaming SHA-256 verification chunk size (4 MiB, 16 KiB-aligned).
const SHA256_VERIFY_CHUNK_BYTES: usize = 4 * 1024 * 1024;

/// Runtime configuration for [`TieredSlabStore`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TieredSlabConfig {
    /// Optional runtime UMA cap on slabs pinned permanently in unified memory.
    ///
    /// - `None` (default): honors every slab's contract `pin_resident == true` declaration.
    /// - `Some(cap)`: strictly caps pinned slabs at `min(cap, tiered_slabs.len())`, prioritizing
    ///   `pin_resident == true` slabs first (in declaration order), followed by remaining slabs.
    ///   Setting `Some(0)` pins **0 slabs** even if `pin_resident == true`.
    pub resident_slab_count: Option<usize>,
    /// Number of persistent parallel `F_NOCACHE` `pread` workers (`1..=16`; default `4`).
    pub io_workers: usize,
    /// Read chunk granularity in bytes (aligned to 16 KiB; default `16 MiB`).
    pub chunk_bytes: usize,
    /// Eagerly SHA-256-verify every slab during [`TieredSlabStore::open`].
    ///
    /// Defaults to `false` for sub-millisecond startup (only `fstat` existence and exact
    /// byte-length bounds are checked on open); call [`TieredSlabStore::verify_all_slabs`] for
    /// explicit opt-in verification.
    pub verify_on_open: bool,
    /// Verify `shard_sha256` on each non-resident slab as it is streamed into a ping-pong
    /// staging slot. Defaults to `false` for maximum NVMe streaming throughput.
    pub verify_on_stream: bool,
}

impl Default for TieredSlabConfig {
    fn default() -> Self {
        Self {
            resident_slab_count: None,
            io_workers: DEFAULT_SLAB_IO_WORKERS,
            chunk_bytes: SLAB_IO_CHUNK_BYTES,
            verify_on_open: false,
            verify_on_stream: false,
        }
    }
}

/// Select which slab indices to pin permanently in unified memory.
///
/// - `resident_slab_count == None` (default): honors every slab's contract `pin_resident == true`
///   declaration cleanly.
/// - `resident_slab_count == Some(cap)`: strictly enforces `selected.len() == min(cap, descs.len())`:
///   - `Some(0)` ALWAYS returns an empty set (even when `pin_resident == true`).
///   - Slabs with `pin_resident == true` are prioritized first (preserving original order),
///     followed by remaining slabs (preserving original order), truncated to the exact cap.
pub fn select_resident_slab_indices(
    descs: &[TieredSlabDesc],
    resident_slab_count: Option<usize>,
) -> HashSet<usize> {
    match resident_slab_count {
        None => descs
            .iter()
            .enumerate()
            .filter_map(|(idx, d)| d.pin_resident.then_some(idx))
            .collect(),
        Some(cap) => {
            let cap = cap.min(descs.len());
            if cap == 0 {
                return HashSet::new();
            }
            let mut order: Vec<usize> = (0..descs.len()).collect();
            order.sort_by_key(|&idx| (!descs[idx].pin_resident, idx));
            order.truncate(cap);
            order.into_iter().collect()
        }
    }
}

/// Estimate total GPU unified-memory bytes committed by [`TieredSlabStore::open`] /
/// `open_with_min_staging` for a given slab catalog, [`TieredSlabConfig`], and minimum
/// declared staging slot size (`min_staging_slot_bytes`, derived from the contract's
/// `slab_staging_allocation_ids`).
///
/// Allocates 2 ping-pong staging slots whenever either at least one slab is non-resident
/// OR `min_staging_slot_bytes > 0` (matching `open_with_min_staging` byte-for-byte).
pub fn estimate_tiered_slab_gpu_bytes(
    descs: &[TieredSlabDesc],
    config: &TieredSlabConfig,
    min_staging_slot_bytes: u64,
) -> u64 {
    if descs.is_empty() {
        return 0;
    }
    let pinned = select_resident_slab_indices(descs, config.resident_slab_count);
    let mut resident_bytes: u64 = 0;
    let mut max_streamed_bytes: u64 = 0;
    for (idx, desc) in descs.iter().enumerate() {
        if pinned.contains(&idx) {
            resident_bytes = resident_bytes.saturating_add(desc.byte_length);
        } else {
            max_streamed_bytes = max_streamed_bytes.max(desc.byte_length);
        }
    }
    let page = PAGE_SIZE_BYTES as u64;
    let min_aligned = if min_staging_slot_bytes > 0 {
        min_staging_slot_bytes.div_ceil(page).saturating_mul(page)
    } else {
        0
    };
    let staging_slot_bytes = max_streamed_bytes.max(min_aligned);
    let staging_bytes = staging_slot_bytes.saturating_mul(SLAB_PING_PONG_SLOTS as u64);
    resident_bytes.saturating_add(staging_bytes)
}

/// Live telemetry snapshot from [`TieredSlabStore`].
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct TieredSlabStats {
    pub total_slabs: usize,
    pub resident_slabs: usize,
    pub streamed_slabs: usize,
    pub resident_bytes: u64,
    pub staging_bytes: u64,
    pub total_bytes_streamed: u64,
    pub total_stream_us: u64,
    pub prefetch_hits: u64,
}

impl TieredSlabStats {
    /// Effective sustained NVMe streaming bandwidth in GB/s (decimal 1e9 bytes/s).
    pub fn effective_gbps(&self) -> f64 {
        if self.total_stream_us == 0 {
            0.0
        } else {
            (self.total_bytes_streamed as f64) / ((self.total_stream_us as f64) * 1e3)
        }
    }
}

/// Resolved `ValueSource::TieredSlabSlot` binding validated against a contract's
/// `slab_staging_allocation_ids` and `tiered_slabs`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResolvedSlabSlotBinding {
    pub allocation_id: u32,
    pub slot: usize,
    pub slab_idx: usize,
    pub byte_length: u64,
}

/// Resolve and strictly validate every `ValueSource::TieredSlabSlot` binding on a program's
/// `inputs` slice against the contract's `slab_staging_allocation_ids`, `tiered_slabs`, and
/// live `staging_slot_bytes` capacity.
///
/// Fails closed with `ForgeError::Contract` on:
/// - missing `tiered_slabs` or `slab_staging_allocation_ids`,
/// - more than `SLAB_PING_PONG_SLOTS` (2) staging allocation IDs,
/// - `allocation_id` not listed in `slab_staging_allocation_ids`,
/// - non-zero `byte_offset`,
/// - negative or out-of-bounds `value_offset` (`slab_idx >= tiered_slabs.len()`),
/// - `tiered_slabs[slab_idx].byte_length > staging_slot_bytes` (when `staging_slot_bytes > 0`),
/// - conflicting `slab_idx` targeting the same ping-pong staging `slot`.
///
/// Identical `(slot, slab_idx)` bindings are deduplicated cleanly.
pub fn resolve_tiered_slab_slot_bindings(
    inputs: &[ValueBinding],
    slab_staging_allocation_ids: &[u32],
    tiered_slabs: &[TieredSlabDesc],
    staging_slot_bytes: usize,
) -> Result<Vec<ResolvedSlabSlotBinding>, ForgeError> {
    let mut resolved: Vec<ResolvedSlabSlotBinding> = Vec::new();
    let mut slot_assignment: [Option<usize>; SLAB_PING_PONG_SLOTS] = [None; SLAB_PING_PONG_SLOTS];

    for b in inputs {
        if ValueSource::try_from(b.source).unwrap_or(ValueSource::Unspecified)
            != ValueSource::TieredSlabSlot
        {
            continue;
        }
        if tiered_slabs.is_empty() {
            return Err(ForgeError::Contract(
                "ValueSource::TieredSlabSlot bound on a core with zero tiered_slabs".to_string(),
            ));
        }
        if slab_staging_allocation_ids.is_empty() {
            return Err(ForgeError::Contract(
                "ValueSource::TieredSlabSlot bound on a core with empty slab_staging_allocation_ids"
                    .to_string(),
            ));
        }
        if slab_staging_allocation_ids.len() > SLAB_PING_PONG_SLOTS {
            return Err(ForgeError::Contract(format!(
                "slab_staging_allocation_ids length {} exceeds ping-pong slot count {SLAB_PING_PONG_SLOTS}",
                slab_staging_allocation_ids.len()
            )));
        }
        let slot = slab_staging_allocation_ids
            .iter()
            .position(|&id| id == b.allocation_id)
            .ok_or_else(|| {
                ForgeError::Contract(format!(
                    "ValueSource::TieredSlabSlot allocation {} is not listed in slab_staging_allocation_ids {:?}",
                    b.allocation_id, slab_staging_allocation_ids
                ))
            })?;
        if b.byte_offset != 0 {
            return Err(ForgeError::Contract(format!(
                "ValueSource::TieredSlabSlot allocation {} must have byte_offset == 0 (got {})",
                b.allocation_id, b.byte_offset
            )));
        }
        let slab_idx = usize::try_from(b.value_offset).map_err(|_| {
            ForgeError::Contract(format!(
                "ValueSource::TieredSlabSlot value_offset {} must be a non-negative slab index",
                b.value_offset
            ))
        })?;
        let desc = tiered_slabs.get(slab_idx).ok_or_else(|| {
            ForgeError::Contract(format!(
                "ValueSource::TieredSlabSlot slab index {slab_idx} out of bounds (tiered_slabs len {})",
                tiered_slabs.len()
            ))
        })?;
        if staging_slot_bytes > 0 && desc.byte_length > staging_slot_bytes as u64 {
            return Err(ForgeError::Contract(format!(
                "tiered slab `{}` (index {slab_idx}) byte_length ({}) exceeds staging slot capacity ({staging_slot_bytes})",
                desc.name, desc.byte_length
            )));
        }
        if let Some(prev_slab) = slot_assignment[slot] {
            if prev_slab != slab_idx {
                return Err(ForgeError::Contract(format!(
                    "conflicting ValueSource::TieredSlabSlot bindings on staging slot {slot} (allocation {}): slab {prev_slab} vs slab {slab_idx}",
                    b.allocation_id
                )));
            }
            continue;
        }
        slot_assignment[slot] = Some(slab_idx);
        resolved.push(ResolvedSlabSlotBinding {
            allocation_id: b.allocation_id,
            slot,
            slab_idx,
            byte_length: desc.byte_length,
        });
    }

    Ok(resolved)
}

struct SlotLease {
    shared: Arc<(Mutex<PrefetchShared>, Condvar)>,
    slot: usize,
}

impl Drop for SlotLease {
    fn drop(&mut self) {
        let (lock, cv) = &*self.shared;
        let mut guard = lock.lock().unwrap_or_else(|p| p.into_inner());
        if let SlotState::Ready { readers, .. } = &mut guard.slots[self.slot] {
            *readers = readers.saturating_sub(1);
            if *readers == 0 {
                cv.notify_all();
            }
        }
    }
}

/// Owned `'static` RAII lease for an acquired tiered weight slab.
///
/// Detached from `&TieredSlabStore` so [`crate::ProgramExecutor`] can hold active slot leases
/// across `&mut self` GPU command submission and fence completion without borrow-checker
/// conflicts, while preserving the exact same pin-until-drop safety guarantee as
/// [`SlabBufferView`].
pub struct OwnedSlabLease {
    pub slab_id: u32,
    pub layer_index: u32,
    pub byte_length: u64,
    pub is_resident: bool,
    pub slot: Option<usize>,
    pub gpu_address: u64,
    pub staging_gpu_address: Option<u64>,
    pub staging_slot_bytes: usize,
    _lease: Option<SlotLease>,
}

impl std::fmt::Debug for OwnedSlabLease {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OwnedSlabLease")
            .field("slab_id", &self.slab_id)
            .field("layer_index", &self.layer_index)
            .field("byte_length", &self.byte_length)
            .field("is_resident", &self.is_resident)
            .field("slot", &self.slot)
            .field("gpu_address", &self.gpu_address)
            .field("staging_gpu_address", &self.staging_gpu_address)
            .field("staging_slot_bytes", &self.staging_slot_bytes)
            .finish()
    }
}

impl OwnedSlabLease {
    /// Returns `Some((staging_gpu_address, staging_slot_bytes, resident_gpu_address))` when this
    /// lease resolved to a pinned resident slab whose live `MTLBuffer` address differs from the
    /// statically rebased ping-pong staging slot address (enabling zero-copy GPU address remapping).
    #[inline]
    pub fn needs_address_remap(&self) -> Option<(u64, u64, u64)> {
        if !self.is_resident || self.staging_slot_bytes == 0 {
            return None;
        }
        let stg_addr = self.staging_gpu_address?;
        if stg_addr == self.gpu_address {
            return None;
        }
        Some((stg_addr, self.staging_slot_bytes as u64, self.gpu_address))
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn for_test(
        slab_id: u32,
        layer_index: u32,
        byte_length: u64,
        is_resident: bool,
        slot: Option<usize>,
        gpu_address: u64,
        staging_gpu_address: Option<u64>,
        staging_slot_bytes: usize,
    ) -> Self {
        Self {
            slab_id,
            layer_index,
            byte_length,
            is_resident,
            slot,
            gpu_address,
            staging_gpu_address,
            staging_slot_bytes,
            _lease: None,
        }
    }
}

/// Resolved live Metal 4 buffer view for one slab (either pinned resident or a leased ping-pong
/// staging slot).
///
/// For streamed slabs, holding this view pins the backing staging slot so concurrent
/// [`TieredSlabStore::prefetch_slab`] or [`TieredSlabStore::acquire_slab`] calls for a different
/// slab cannot overwrite the buffer while the GPU or caller is still using it. Dropping the view
/// releases the slot lease.
pub struct SlabBufferView<'a> {
    pub slab_id: u32,
    pub layer_index: u32,
    pub byte_length: u64,
    pub is_resident: bool,
    pub slot: Option<usize>,
    pub buffer: &'a Buffer,
    _lease: Option<SlotLease>,
}

impl<'a> SlabBufferView<'a> {
    /// Detach the RAII slot lease into an owned `'static` [`OwnedSlabLease`] preserving the
    /// live `MTLBuffer` GPU address and slot residency lock until dropped.
    pub fn into_owned_lease(
        self,
        staging_gpu_address: Option<u64>,
        staging_slot_bytes: usize,
    ) -> OwnedSlabLease {
        OwnedSlabLease {
            slab_id: self.slab_id,
            layer_index: self.layer_index,
            byte_length: self.byte_length,
            is_resident: self.is_resident,
            slot: self.slot,
            gpu_address: self.buffer.gpu_address(),
            staging_gpu_address,
            staging_slot_bytes,
            _lease: self._lease,
        }
    }
}

struct OpenedSlab {
    desc: TieredSlabDesc,
    file: Arc<DirectFile>,
    aligned_len: usize,
    resident_buf: Option<Buffer>,
}

struct PrefetchJob {
    slab_idx: usize,
    slab_name: String,
    file: Arc<DirectFile>,
    data_offset: u64,
    byte_length: usize,
    dst_ptr_addr: usize,
    expected_sha256: Option<Vec<u8>>,
    slot: usize,
}

enum SlotState {
    Idle,
    InFlight {
        slab_idx: usize,
    },
    Ready {
        slab_idx: usize,
        elapsed_us: u64,
        counted: bool,
        readers: usize,
    },
    Failed {
        slab_idx: usize,
        is_contract_err: bool,
        message: String,
    },
}

struct PrefetchShared {
    queue: VecDeque<PrefetchJob>,
    slots: [SlotState; SLAB_PING_PONG_SLOTS],
    shutdown: bool,
}

/// Persistent worker thread pool for high-QD `F_NOCACHE` `pread` streaming without per-slab OS
/// thread-spawn overhead (mirroring `ple_store::GatherWorkerPool`).
struct SlabReadWork {
    file: Arc<DirectFile>,
    data_offset: u64,
    dst_ptr_addr: usize,
    byte_length: usize,
    chunk: usize,
    next_off: AtomicUsize,
    first_err: Mutex<Option<String>>,
    done: (Mutex<usize>, Condvar),
}

struct SlabPoolQueue {
    jobs: VecDeque<(Arc<SlabReadWork>, usize)>,
    shutdown: bool,
}

struct SlabIoPool {
    num_workers: usize,
    shared: Arc<(Mutex<SlabPoolQueue>, Condvar)>,
    workers: Vec<thread::JoinHandle<()>>,
}

impl SlabIoPool {
    fn new(num_workers: usize) -> Result<Self, ForgeError> {
        let num_workers = num_workers.clamp(1, 16);
        let shared = Arc::new((
            Mutex::new(SlabPoolQueue {
                jobs: VecDeque::with_capacity(8),
                shutdown: false,
            }),
            Condvar::new(),
        ));

        let mut workers = Vec::with_capacity(num_workers);
        for idx in 0..num_workers {
            let shared_bg = Arc::clone(&shared);
            let handle = thread::Builder::new()
                .name(format!("superalloy-slab-io-{idx}"))
                .spawn(move || {
                    let _ = set_current_thread_qos(ThreadQosClass::UserInitiated, 0);
                    loop {
                        let work = {
                            let (lock, cv) = &*shared_bg;
                            let mut q = lock.lock().unwrap_or_else(|p| p.into_inner());
                            while q.jobs.is_empty() && !q.shutdown {
                                q = cv.wait(q).unwrap_or_else(|p| p.into_inner());
                            }
                            if q.shutdown && q.jobs.is_empty() {
                                break;
                            }
                            let Some((work_arc, rem)) = q.jobs.front_mut() else {
                                continue;
                            };
                            let work = Arc::clone(work_arc);
                            *rem -= 1;
                            if *rem == 0 {
                                q.jobs.pop_front();
                            }
                            work
                        };

                        execute_slab_read_work(&work);

                        let (done_lock, done_cv) = &work.done;
                        let mut active = done_lock.lock().unwrap_or_else(|p| p.into_inner());
                        *active = active.saturating_sub(1);
                        if *active == 0 {
                            done_cv.notify_all();
                        }
                    }
                })
                .map_err(|e| {
                    ForgeError::Io(std::io::Error::other(format!(
                        "spawn slab I/O pool worker {idx}: {e}"
                    )))
                })?;
            workers.push(handle);
        }

        Ok(Self {
            num_workers,
            shared,
            workers,
        })
    }

    /// Perform a parallel `F_NOCACHE` `pread` directly into a caller-owned UMA destination slice
    /// using persistent `USER_INITIATED` workers (zero per-slab thread spawn).
    ///
    /// # Safety
    /// `dst_ptr_addr..dst_ptr_addr+byte_length` must remain valid, exclusively owned for writes
    /// during this call, and reside inside an allocated `MTLStorageModeShared` buffer.
    unsafe fn parallel_pread_into(
        &self,
        file: &Arc<DirectFile>,
        data_offset: u64,
        dst_ptr_addr: usize,
        byte_length: usize,
        chunk_bytes: usize,
    ) -> Result<(), ForgeError> {
        if byte_length == 0 {
            return Ok(());
        }
        let chunk = align_up(chunk_bytes.max(PAGE_SIZE_BYTES), PAGE_SIZE_BYTES);
        if self.num_workers <= 1 || byte_length <= chunk {
            let slice =
                unsafe { std::slice::from_raw_parts_mut(dst_ptr_addr as *mut u8, byte_length) };
            file.pread_exact(data_offset, slice).map_err(|e| {
                ForgeError::Io(std::io::Error::other(format!(
                    "tiered slab pread failed: {e}"
                )))
            })?;
            return Ok(());
        }

        let num_chunks = byte_length.div_ceil(chunk);
        let dispatch_workers = self.num_workers.min(num_chunks);
        let work = Arc::new(SlabReadWork {
            file: Arc::clone(file),
            data_offset,
            dst_ptr_addr,
            byte_length,
            chunk,
            next_off: AtomicUsize::new(0),
            first_err: Mutex::new(None),
            done: (Mutex::new(dispatch_workers), Condvar::new()),
        });

        {
            let (lock, cv) = &*self.shared;
            let mut q = lock.lock().unwrap_or_else(|p| p.into_inner());
            q.jobs.push_back((Arc::clone(&work), dispatch_workers));
            cv.notify_all();
        }

        {
            let (done_lock, done_cv) = &work.done;
            let mut active = done_lock.lock().unwrap_or_else(|p| p.into_inner());
            while *active > 0 {
                active = done_cv.wait(active).unwrap_or_else(|p| p.into_inner());
            }
        }

        let err_msg = work
            .first_err
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .take();
        if let Some(msg) = err_msg {
            return Err(ForgeError::Io(std::io::Error::other(msg)));
        }
        Ok(())
    }
}

impl Drop for SlabIoPool {
    fn drop(&mut self) {
        {
            let (lock, cv) = &*self.shared;
            let mut q = lock.lock().unwrap_or_else(|p| p.into_inner());
            q.shutdown = true;
            cv.notify_all();
        }
        for handle in self.workers.drain(..) {
            let _ = handle.join();
        }
    }
}

fn execute_slab_read_work(work: &SlabReadWork) {
    loop {
        if work
            .first_err
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .is_some()
        {
            break;
        }
        let off = work.next_off.fetch_add(work.chunk, Ordering::Relaxed);
        if off >= work.byte_length {
            break;
        }
        let len = (work.byte_length - off).min(work.chunk);
        let dst =
            unsafe { std::slice::from_raw_parts_mut((work.dst_ptr_addr + off) as *mut u8, len) };
        if let Err(e) = work.file.pread_exact(work.data_offset + off as u64, dst) {
            let mut guard = work.first_err.lock().unwrap_or_else(|p| p.into_inner());
            if guard.is_none() {
                *guard = Some(format!("tiered slab parallel pread at +{off}: {e}"));
            }
            break;
        }
    }
}

fn verify_slab_sha256_bytes(
    slab_name: &str,
    expected: &[u8],
    bytes: &[u8],
) -> Result<(), ForgeError> {
    if expected.is_empty() {
        return Ok(());
    }
    if expected.len() != 32 {
        return Err(ForgeError::Contract(format!(
            "tiered slab `{slab_name}` contract shard_sha256 must be 32 bytes (got {})",
            expected.len()
        )));
    }
    let digest = Sha256::digest(bytes);
    if digest.as_slice() != expected {
        return Err(ForgeError::Contract(format!(
            "tiered slab `{slab_name}` SHA-256 does not match signed contract shard_sha256"
        )));
    }
    Ok(())
}

fn verify_slab_sha256_direct_file(
    slab_name: &str,
    file: &DirectFile,
    data_offset: u64,
    byte_length: u64,
    expected: &[u8],
    scratch: &mut [u8],
) -> Result<(), ForgeError> {
    if expected.is_empty() {
        return Ok(());
    }
    if expected.len() != 32 {
        return Err(ForgeError::Contract(format!(
            "tiered slab `{slab_name}` contract shard_sha256 must be 32 bytes (got {})",
            expected.len()
        )));
    }
    let chunk_cap = scratch.len().min(SHA256_VERIFY_CHUNK_BYTES);
    debug_assert!(chunk_cap >= PAGE_SIZE_BYTES && chunk_cap % PAGE_SIZE_BYTES == 0);
    let mut hasher = Sha256::new();
    let mut offset: u64 = 0;
    while offset < byte_length {
        let len = ((byte_length - offset) as usize).min(chunk_cap);
        let dst = &mut scratch[..len];
        file.pread_exact(data_offset + offset, dst).map_err(|e| {
            ForgeError::Io(std::io::Error::other(format!(
                "tiered slab `{slab_name}` SHA-256 verify pread at +{offset}: {e}"
            )))
        })?;
        hasher.update(dst);
        offset += len as u64;
    }
    let digest = hasher.finalize();
    if digest.as_slice() != expected {
        return Err(ForgeError::Contract(format!(
            "tiered slab `{slab_name}` SHA-256 does not match signed contract shard_sha256"
        )));
    }
    Ok(())
}

fn resolve_safe_shard_path(
    shard_dir: &Path,
    slab_name: &str,
    filename: &str,
) -> Result<PathBuf, ForgeError> {
    superalloy_ingot::validate_safe_relative_slab_path(slab_name, filename)
        .map_err(|e| ForgeError::Contract(e.to_string()))?;
    Ok(shard_dir.join(Path::new(filename)))
}

/// RAII rollback guard so a synchronous fallback error/panic never leaves a slot stuck `InFlight`.
struct SyncSlotGuard<'a> {
    shared: &'a (Mutex<PrefetchShared>, Condvar),
    slot: usize,
    slab_idx: usize,
    armed: bool,
}

impl<'a> SyncSlotGuard<'a> {
    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for SyncSlotGuard<'_> {
    fn drop(&mut self) {
        if self.armed {
            let (lock, cv) = self.shared;
            let mut guard = lock.lock().unwrap_or_else(|p| p.into_inner());
            if matches!(guard.slots[self.slot], SlotState::InFlight { slab_idx } if slab_idx == self.slab_idx)
            {
                guard.slots[self.slot] = SlotState::Idle;
                cv.notify_all();
            }
        }
    }
}

/// Zero-copy, multi-threaded `F_NOCACHE` tiered per-layer slab store with double-buffered
/// Metal 4 staging slots for overlapping NVMe prefetch with GPU compute.
pub struct TieredSlabStore {
    slabs: Vec<OpenedSlab>,
    layer_to_slab: HashMap<u32, usize>,
    ordered_layers: Vec<u32>,
    staging_buffers: Option<[Buffer; SLAB_PING_PONG_SLOTS]>,
    staging_slot_bytes: usize,
    chunk_bytes: usize,
    verify_on_stream: bool,
    io_pool: Arc<SlabIoPool>,
    shared: Arc<(Mutex<PrefetchShared>, Condvar)>,
    worker_thread: Option<thread::JoinHandle<()>>,
    resident_bytes: u64,
    total_bytes_streamed: AtomicU64,
    total_stream_us: AtomicU64,
    prefetch_hits: AtomicU64,
}

impl TieredSlabStore {
    /// Open all declared [`TieredSlabDesc`] shards under `shard_dir`, validate safe relative
    /// paths, 16 KiB alignment, and exact `fstat` byte spans, pin at most
    /// `min(config.resident_slab_count, descs.len())` slabs into Metal 4 `quench::Buffer`s,
    /// and allocate 2 ping-pong staging buffers + persistent `F_NOCACHE` worker pool for streamed
    /// slabs.
    ///
    /// By default (`config.verify_on_open == false`), `open()` does NOT eagerly hash every byte
    /// of non-resident slabs on startup; call [`Self::verify_all_slabs`] for explicit opt-in
    /// verification or set `config.verify_on_open = true` / `config.verify_on_stream = true`.
    pub fn open(
        device: &Device,
        shard_dir: &Path,
        descs: &[TieredSlabDesc],
        config: TieredSlabConfig,
    ) -> Result<Self, ForgeError> {
        Self::open_with_min_staging(device, shard_dir, descs, config, 0)
    }

    /// Internal constructor allowing [`crate::model::NativeModel`] to ensure ping-pong staging
    /// slots cover declared `slab_staging_allocation_ids` when streamed slabs exist.
    pub(crate) fn open_with_min_staging(
        device: &Device,
        shard_dir: &Path,
        descs: &[TieredSlabDesc],
        config: TieredSlabConfig,
        min_staging_slot_bytes: usize,
    ) -> Result<Self, ForgeError> {
        let io_workers = config.io_workers.clamp(1, 16);
        let chunk_bytes = align_up(config.chunk_bytes.max(PAGE_SIZE_BYTES), PAGE_SIZE_BYTES);
        let io_pool = Arc::new(SlabIoPool::new(io_workers)?);
        let pinned_indices = select_resident_slab_indices(descs, config.resident_slab_count);

        let mut slabs = Vec::with_capacity(descs.len());
        let mut layer_to_slab = HashMap::with_capacity(descs.len());
        let mut ordered_layers = Vec::with_capacity(descs.len());
        let mut resident_bytes: u64 = 0;
        let mut max_streamed_bytes: usize = 0;

        for (idx, desc) in descs.iter().enumerate() {
            if desc.byte_length == 0 {
                return Err(ForgeError::Contract(format!(
                    "tiered slab `{}` byte_length must be > 0",
                    desc.name
                )));
            }
            if desc.byte_length % PAGE_SIZE_BYTES as u64 != 0 {
                return Err(ForgeError::Contract(format!(
                    "tiered slab `{}` byte_length ({}) must be 16 KiB aligned for F_NOCACHE reads",
                    desc.name, desc.byte_length
                )));
            }
            if desc.data_offset % PAGE_SIZE_BYTES as u64 != 0 {
                return Err(ForgeError::Contract(format!(
                    "tiered slab `{}` data_offset ({}) must be 16 KiB aligned for F_NOCACHE reads",
                    desc.name, desc.data_offset
                )));
            }
            if !desc.shard_sha256.is_empty() && desc.shard_sha256.len() != 32 {
                return Err(ForgeError::Contract(format!(
                    "tiered slab `{}` shard_sha256 must be empty or 32 bytes (got {})",
                    desc.name,
                    desc.shard_sha256.len()
                )));
            }

            let shard_path = resolve_safe_shard_path(shard_dir, &desc.name, &desc.shard_filename)?;
            let file = Arc::new(DirectFile::open_readonly(&shard_path).map_err(|e| {
                ForgeError::Io(std::io::Error::other(format!(
                    "failed to open tiered slab `{}` ({}): {e}",
                    desc.name,
                    shard_path.display()
                )))
            })?);
            let _ = file.set_readahead(false);
            let file_len = file
                .as_file()
                .metadata()
                .map_err(|e| {
                    ForgeError::Io(std::io::Error::other(format!(
                        "stat slab `{}`: {e}",
                        desc.name
                    )))
                })?
                .len();
            let end = desc.data_offset.checked_add(desc.byte_length).ok_or_else(|| {
                ForgeError::Contract(format!("tiered slab `{}` offset+length overflow", desc.name))
            })?;
            if end > file_len {
                return Err(ForgeError::Contract(format!(
                    "tiered slab `{}` span [{}..{}) exceeds file size {}",
                    desc.name, desc.data_offset, end, file_len
                )));
            }

            let aligned_len = desc.byte_length as usize;
            let should_pin = pinned_indices.contains(&idx);

            let resident_buf = if should_pin {
                let buf = device.alloc_buffer(aligned_len)?;
                let dst_addr = buf.contents_ptr() as usize;
                unsafe {
                    io_pool.parallel_pread_into(
                        &file,
                        desc.data_offset,
                        dst_addr,
                        aligned_len,
                        chunk_bytes,
                    )?;
                }
                if config.verify_on_open && !desc.shard_sha256.is_empty() {
                    let loaded_slice =
                        unsafe { std::slice::from_raw_parts(buf.contents_ptr(), aligned_len) };
                    verify_slab_sha256_bytes(&desc.name, &desc.shard_sha256, loaded_slice)?;
                }
                resident_bytes = resident_bytes.saturating_add(aligned_len as u64);
                Some(buf)
            } else {
                max_streamed_bytes = max_streamed_bytes.max(aligned_len);
                None
            };

            if layer_to_slab.insert(desc.layer_index, idx).is_some() {
                return Err(ForgeError::Contract(format!(
                    "duplicate tiered slab layer_index {}",
                    desc.layer_index
                )));
            }
            ordered_layers.push(desc.layer_index);
            slabs.push(OpenedSlab {
                desc: desc.clone(),
                file,
                aligned_len,
                resident_buf,
            });
        }
        ordered_layers.sort_unstable();

        let min_aligned = if min_staging_slot_bytes > 0 {
            align_up(min_staging_slot_bytes, PAGE_SIZE_BYTES)
        } else {
            0
        };
        let staging_slot_bytes = max_streamed_bytes.max(min_aligned);

        let staging_buffers = if staging_slot_bytes > 0 {
            let b0 = device.alloc_buffer(staging_slot_bytes)?;
            let b1 = device.alloc_buffer(staging_slot_bytes)?;
            Some([b0, b1])
        } else {
            None
        };

        let shared = Arc::new((
            Mutex::new(PrefetchShared {
                queue: VecDeque::new(),
                slots: [SlotState::Idle, SlotState::Idle],
                shutdown: false,
            }),
            Condvar::new(),
        ));

        let worker_thread = if max_streamed_bytes > 0 && staging_buffers.is_some() {
            let shared_bg = Arc::clone(&shared);
            let pool_bg = Arc::clone(&io_pool);
            let bg_chunk = chunk_bytes;
            let handle = thread::Builder::new()
                .name("superalloy-slab-dispatch".to_string())
                .spawn(move || {
                    let _ = set_current_thread_qos(ThreadQosClass::UserInitiated, 0);
                    loop {
                        let job = {
                            let (lock, cv) = &*shared_bg;
                            let mut guard = lock.lock().unwrap_or_else(|p| p.into_inner());
                            while guard.queue.is_empty() && !guard.shutdown {
                                guard = cv.wait(guard).unwrap_or_else(|p| p.into_inner());
                            }
                            if guard.shutdown {
                                break;
                            }
                            let Some(job) = guard.queue.pop_front() else {
                                continue;
                            };
                            job
                        };

                        let t0 = Instant::now();
                        let res = unsafe {
                            pool_bg.parallel_pread_into(
                                &job.file,
                                job.data_offset,
                                job.dst_ptr_addr,
                                job.byte_length,
                                bg_chunk,
                            )
                        };
                        let res = match res {
                            Ok(()) => {
                                if let Some(ref expected) = job.expected_sha256 {
                                    let streamed = unsafe {
                                        std::slice::from_raw_parts(
                                            job.dst_ptr_addr as *const u8,
                                            job.byte_length,
                                        )
                                    };
                                    verify_slab_sha256_bytes(&job.slab_name, expected, streamed)
                                } else {
                                    Ok(())
                                }
                            }
                            Err(e) => Err(e),
                        };
                        let elapsed_us = t0.elapsed().as_micros() as u64;

                        let (lock, cv) = &*shared_bg;
                        let mut guard = lock.lock().unwrap_or_else(|p| p.into_inner());
                        guard.slots[job.slot] = match res {
                            Ok(()) => SlotState::Ready {
                                slab_idx: job.slab_idx,
                                elapsed_us,
                                counted: false,
                                readers: 0,
                            },
                            Err(ForgeError::Contract(msg)) => SlotState::Failed {
                                slab_idx: job.slab_idx,
                                is_contract_err: true,
                                message: msg,
                            },
                            Err(e) => SlotState::Failed {
                                slab_idx: job.slab_idx,
                                is_contract_err: false,
                                message: e.to_string(),
                            },
                        };
                        cv.notify_all();
                    }
                })
                .map_err(|e| {
                    ForgeError::Io(std::io::Error::other(format!(
                        "spawn slab prefetch dispatcher: {e}"
                    )))
                })?;
            Some(handle)
        } else {
            None
        };

        let store = Self {
            slabs,
            layer_to_slab,
            ordered_layers,
            staging_buffers,
            staging_slot_bytes,
            chunk_bytes,
            verify_on_stream: config.verify_on_stream,
            io_pool,
            shared,
            worker_thread,
            resident_bytes,
            total_bytes_streamed: AtomicU64::new(0),
            total_stream_us: AtomicU64::new(0),
            prefetch_hits: AtomicU64::new(0),
        };

        if config.verify_on_open {
            // Resident slabs were already verified immediately after load; stream-verify
            // all non-resident slabs via chunked F_NOCACHE pread.
            store.verify_slabs(false)?;
        }

        Ok(store)
    }

    /// Explicitly SHA-256-verify every declared slab (both resident and non-resident) with a
    /// non-empty `shard_sha256` digest.
    ///
    /// Uses a dedicated 16 KiB-aligned anonymous scratch buffer (`F_NOCACHE`, zero page-cache
    /// bloat, zero contention with active ping-pong staging buffers).
    pub fn verify_all_slabs(&self) -> Result<(), ForgeError> {
        self.verify_slabs(true)
    }

    fn verify_slabs(&self, include_resident: bool) -> Result<(), ForgeError> {
        let mut scratch: Option<MappedRegion> = None;
        for slab in &self.slabs {
            if slab.desc.shard_sha256.is_empty() {
                continue;
            }
            if let Some(ref buf) = slab.resident_buf {
                if !include_resident {
                    continue;
                }
                let slice =
                    unsafe { std::slice::from_raw_parts(buf.contents_ptr(), slab.aligned_len) };
                verify_slab_sha256_bytes(&slab.desc.name, &slab.desc.shard_sha256, slice)?;
            } else {
                let region = match scratch.as_mut() {
                    Some(r) => r,
                    None => {
                        let cap = self
                            .staging_slot_bytes
                            .clamp(PAGE_SIZE_BYTES, SHA256_VERIFY_CHUNK_BYTES);
                        let cap = align_up(cap, PAGE_SIZE_BYTES);
                        let r = MappedRegion::map_anonymous(cap).map_err(|e| {
                            ForgeError::Io(std::io::Error::other(format!(
                                "alloc slab verify scratch ({cap} B): {e}"
                            )))
                        })?;
                        scratch.insert(r)
                    }
                };
                let buf = region.as_mut_slice().map_err(|e| {
                    ForgeError::Io(std::io::Error::other(format!(
                        "slab verify scratch region is not writable: {e}"
                    )))
                })?;
                verify_slab_sha256_direct_file(
                    &slab.desc.name,
                    &slab.file,
                    slab.desc.data_offset,
                    slab.desc.byte_length,
                    &slab.desc.shard_sha256,
                    buf,
                )?;
            }
        }
        Ok(())
    }

    /// Number of declared slabs in this store.
    #[inline]
    pub fn len(&self) -> usize {
        self.slabs.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.slabs.is_empty()
    }

    /// Ascending sorted `layer_index` sequence declared by this store.
    #[inline]
    pub fn layer_indices(&self) -> &[u32] {
        &self.ordered_layers
    }

    /// Look up the positional slab index for a logical `layer_index`.
    #[inline]
    pub fn slab_index_for_layer(&self, layer_index: u32) -> Option<usize> {
        self.layer_to_slab.get(&layer_index).copied()
    }

    /// Returns `true` if `slab_idx` is permanently pinned in unified memory.
    #[inline]
    pub fn is_resident(&self, slab_idx: usize) -> bool {
        self.slabs
            .get(slab_idx)
            .is_some_and(|s| s.resident_buf.is_some())
    }

    /// Borrow the pinned resident Metal 4 buffer for `slab_idx`, if resident.
    #[inline]
    pub fn resident_buffer(&self, slab_idx: usize) -> Option<&Buffer> {
        self.slabs
            .get(slab_idx)
            .and_then(|s| s.resident_buf.as_ref())
    }

    /// Borrow the 2 ping-pong staging buffers owned by this store (if any slab is streamed).
    #[inline]
    pub fn staging_buffers(&self) -> Option<&[Buffer; SLAB_PING_PONG_SLOTS]> {
        self.staging_buffers.as_ref()
    }

    /// Size in bytes of each ping-pong staging slot (`0` if all slabs are resident).
    #[inline]
    pub fn staging_slot_bytes(&self) -> usize {
        self.staging_slot_bytes
    }

    /// Total GPU unified-memory bytes pinned for resident slabs.
    #[inline]
    pub fn resident_bytes(&self) -> u64 {
        self.resident_bytes
    }

    /// Total GPU unified-memory bytes owned by this store (resident slabs + 2 ping-pong slots).
    #[inline]
    pub fn total_gpu_bytes(&self) -> u64 {
        let staging_bytes = if self.staging_buffers.is_some() {
            (self.staging_slot_bytes as u64).saturating_mul(SLAB_PING_PONG_SLOTS as u64)
        } else {
            0
        };
        self.resident_bytes.saturating_add(staging_bytes)
    }

    /// All live `quench::Buffer` references owned by this store (for `MTLResidencySet` registration).
    pub fn all_buffers(&self) -> Vec<&Buffer> {
        let mut out = Vec::new();
        for s in &self.slabs {
            if let Some(ref b) = s.resident_buf {
                out.push(b);
            }
        }
        if let Some(ref pair) = self.staging_buffers {
            out.push(&pair[0]);
            out.push(&pair[1]);
        }
        out
    }

    /// Kick off an asynchronous multi-threaded `F_NOCACHE` prefetch of `slab_idx` into ping-pong
    /// `slot` (`0` or `1`). No-op if `slab_idx` is already resident in unified memory or already
    /// ready/in-flight in `slot`. Refuses with `ForgeError::InvalidRequest` if `slot` currently
    /// has an active [`SlabBufferView`] lease for a different slab.
    pub fn prefetch_slab(&self, slab_idx: usize, slot: usize) -> Result<(), ForgeError> {
        let slab = self.slabs.get(slab_idx).ok_or_else(|| {
            ForgeError::InvalidRequest(format!(
                "slab_idx {slab_idx} out of bounds (len={})",
                self.slabs.len()
            ))
        })?;
        if slab.resident_buf.is_some() {
            return Ok(());
        }
        let slot = slot % SLAB_PING_PONG_SLOTS;
        let staging = self.staging_buffers.as_ref().ok_or_else(|| {
            ForgeError::Capacity("no staging buffers allocated for streamed slab".to_string())
        })?;
        debug_assert!(slab.aligned_len <= self.staging_slot_bytes);

        let (lock, cv) = &*self.shared;
        let mut guard = lock.lock().unwrap_or_else(|p| p.into_inner());
        loop {
            match &guard.slots[slot] {
                SlotState::Ready { slab_idx: s, .. } | SlotState::InFlight { slab_idx: s }
                    if *s == slab_idx =>
                {
                    return Ok(());
                }
                SlotState::Ready {
                    slab_idx: active_slab,
                    readers,
                    ..
                } if *readers > 0 => {
                    return Err(ForgeError::InvalidRequest(format!(
                        "cannot prefetch slab {slab_idx} into staging slot {slot}: \
                         {readers} active SlabBufferView lease(s) still reference slab {active_slab}"
                    )));
                }
                SlotState::InFlight { .. } => {
                    // Wait for any previous in-flight transfer on this slot before reusing it.
                    guard = cv.wait(guard).unwrap_or_else(|p| p.into_inner());
                }
                _ => break,
            }
        }

        let expected_sha256 = if self.verify_on_stream && !slab.desc.shard_sha256.is_empty() {
            Some(slab.desc.shard_sha256.clone())
        } else {
            None
        };

        guard.slots[slot] = SlotState::InFlight { slab_idx };
        guard.queue.push_back(PrefetchJob {
            slab_idx,
            slab_name: slab.desc.name.clone(),
            file: Arc::clone(&slab.file),
            data_offset: slab.desc.data_offset,
            byte_length: slab.aligned_len,
            dst_ptr_addr: staging[slot].contents_ptr() as usize,
            expected_sha256,
            slot,
        });
        cv.notify_one();
        Ok(())
    }

    /// Acquire a GPU-ready [`SlabBufferView`] for `slab_idx` (returning the pinned resident
    /// buffer immediately if resident, waiting for an in-flight prefetch on `slot` if queued,
    /// or streaming synchronously under an exclusive `InFlight` slot lock otherwise).
    ///
    /// Refuses with `ForgeError::InvalidRequest` if `slot` currently holds an active
    /// [`SlabBufferView`] lease for a different slab.
    pub fn acquire_slab(
        &self,
        slab_idx: usize,
        slot: usize,
    ) -> Result<SlabBufferView<'_>, ForgeError> {
        let slab = self.slabs.get(slab_idx).ok_or_else(|| {
            ForgeError::InvalidRequest(format!(
                "slab_idx {slab_idx} out of bounds (len={})",
                self.slabs.len()
            ))
        })?;
        if let Some(ref resident) = slab.resident_buf {
            return Ok(SlabBufferView {
                slab_id: slab.desc.id,
                layer_index: slab.desc.layer_index,
                byte_length: slab.desc.byte_length,
                is_resident: true,
                slot: None,
                buffer: resident,
                _lease: None,
            });
        }

        let slot = slot % SLAB_PING_PONG_SLOTS;
        let staging = self.staging_buffers.as_ref().ok_or_else(|| {
            ForgeError::Capacity("no staging buffers allocated for streamed slab".to_string())
        })?;

        let (lock, cv) = &*self.shared;
        let mut guard = lock.lock().unwrap_or_else(|p| p.into_inner());

        // Wait for any in-flight background or synchronous read targeting this slot.
        while matches!(guard.slots[slot], SlotState::InFlight { .. }) {
            guard = cv.wait(guard).unwrap_or_else(|p| p.into_inner());
        }

        match &mut guard.slots[slot] {
            SlotState::Ready {
                slab_idx: ready_idx,
                elapsed_us,
                counted,
                readers,
            } if *ready_idx == slab_idx => {
                let us = *elapsed_us;
                let was_counted = *counted;
                *elapsed_us = 0;
                *counted = true;
                *readers += 1;
                if !was_counted {
                    self.total_bytes_streamed
                        .fetch_add(slab.desc.byte_length, Ordering::Relaxed);
                    self.total_stream_us.fetch_add(us, Ordering::Relaxed);
                    self.prefetch_hits.fetch_add(1, Ordering::Relaxed);
                }
                return Ok(SlabBufferView {
                    slab_id: slab.desc.id,
                    layer_index: slab.desc.layer_index,
                    byte_length: slab.desc.byte_length,
                    is_resident: false,
                    slot: Some(slot),
                    buffer: &staging[slot],
                    _lease: Some(SlotLease {
                        shared: Arc::clone(&self.shared),
                        slot,
                    }),
                });
            }
            SlotState::Ready {
                slab_idx: active_slab,
                readers,
                ..
            } if *readers > 0 => {
                return Err(ForgeError::InvalidRequest(format!(
                    "cannot acquire slab {slab_idx} into staging slot {slot}: \
                     {readers} active SlabBufferView lease(s) still reference slab {active_slab}"
                )));
            }
            SlotState::Failed {
                slab_idx: failed_idx,
                is_contract_err,
                message,
            } if *failed_idx == slab_idx => {
                let is_contract = *is_contract_err;
                let msg = message.clone();
                guard.slots[slot] = SlotState::Idle;
                cv.notify_all();
                return if is_contract {
                    Err(ForgeError::Contract(msg))
                } else {
                    Err(ForgeError::Io(std::io::Error::other(msg)))
                };
            }
            _ => {}
        }

        // Synchronous fallback: transition the slot to `InFlight` WHILE STILL HOLDING THE LOCK
        // so no concurrent `prefetch_slab` or `acquire_slab` can race on the same staging buffer.
        guard.slots[slot] = SlotState::InFlight { slab_idx };
        let mut sync_guard = SyncSlotGuard {
            shared: &self.shared,
            slot,
            slab_idx,
            armed: true,
        };
        drop(guard);

        let t0 = Instant::now();
        unsafe {
            self.io_pool.parallel_pread_into(
                &slab.file,
                slab.desc.data_offset,
                staging[slot].contents_ptr() as usize,
                slab.aligned_len,
                self.chunk_bytes,
            )?;
        }
        if self.verify_on_stream && !slab.desc.shard_sha256.is_empty() {
            let streamed =
                unsafe { std::slice::from_raw_parts(staging[slot].contents_ptr(), slab.aligned_len) };
            verify_slab_sha256_bytes(&slab.desc.name, &slab.desc.shard_sha256, streamed)?;
        }
        let us = t0.elapsed().as_micros() as u64;
        self.total_bytes_streamed
            .fetch_add(slab.desc.byte_length, Ordering::Relaxed);
        self.total_stream_us.fetch_add(us, Ordering::Relaxed);

        let mut guard = lock.lock().unwrap_or_else(|p| p.into_inner());
        sync_guard.disarm();
        guard.slots[slot] = SlotState::Ready {
            slab_idx,
            elapsed_us: 0,
            counted: true,
            readers: 1,
        };
        cv.notify_all();

        Ok(SlabBufferView {
            slab_id: slab.desc.id,
            layer_index: slab.desc.layer_index,
            byte_length: slab.desc.byte_length,
            is_resident: false,
            slot: Some(slot),
            buffer: &staging[slot],
            _lease: Some(SlotLease {
                shared: Arc::clone(&self.shared),
                slot,
            }),
        })
    }

    /// Acquire a GPU-ready owned [`OwnedSlabLease`] for `slab_idx` targeting staging `slot`.
    ///
    /// - If `slab_idx` is pinned resident, returns an owned lease referencing the pinned resident
    ///   buffer's GPU address together with `staging_gpu_address` so `ProgramExecutor` can remap
    ///   buffer bindings zero-copy without occupying `slot`.
    /// - If `slab_idx` is streamed, acquires the RAII slot lease on `staging_buffers[slot]` so
    ///   concurrent prefetch/acquire cannot overwrite it until the lease is dropped after GPU
    ///   completion.
    pub fn acquire_slab_lease(
        &self,
        slab_idx: usize,
        slot: usize,
    ) -> Result<OwnedSlabLease, ForgeError> {
        let slot_mod = slot % SLAB_PING_PONG_SLOTS;
        let staging_gpu_address = self
            .staging_buffers
            .as_ref()
            .map(|pair| pair[slot_mod].gpu_address());
        let view = self.acquire_slab(slab_idx, slot_mod)?;
        Ok(view.into_owned_lease(staging_gpu_address, self.staging_slot_bytes))
    }

    /// Acquire an [`OwnedSlabLease`] whose bytes are guaranteed to reside physically inside
    /// `staging_buffers[slot]` (required when a `TensorDescriptor`, `TypedRelocation`, or
    /// `BufferCopy`/`BufferFill` references the staging allocation directly).
    ///
    /// For streamed slabs this delegates directly to [`Self::acquire_slab_lease`]. For pinned
    /// resident slabs, this reuses `staging_buffers[slot]` with zero copy if `slab_idx` is already
    /// materialized there, or copies from the resident UMA buffer into `staging_buffers[slot]`
    /// under an exclusive `InFlight` transition and pins it with a [`SlotLease`].
    pub fn acquire_slab_in_staging_slot(
        &self,
        slab_idx: usize,
        slot: usize,
    ) -> Result<OwnedSlabLease, ForgeError> {
        let slab = self.slabs.get(slab_idx).ok_or_else(|| {
            ForgeError::InvalidRequest(format!(
                "slab_idx {slab_idx} out of bounds (len={})",
                self.slabs.len()
            ))
        })?;
        let Some(ref resident) = slab.resident_buf else {
            return self.acquire_slab_lease(slab_idx, slot);
        };

        let slot = slot % SLAB_PING_PONG_SLOTS;
        let staging = self.staging_buffers.as_ref().ok_or_else(|| {
            ForgeError::Capacity("no staging buffers allocated for tiered slab slot".to_string())
        })?;
        if slab.aligned_len > self.staging_slot_bytes {
            return Err(ForgeError::Contract(format!(
                "resident slab `{}` byte_length ({}) exceeds staging slot capacity ({})",
                slab.desc.name, slab.aligned_len, self.staging_slot_bytes
            )));
        }

        let (lock, cv) = &*self.shared;
        let mut guard = lock.lock().unwrap_or_else(|p| p.into_inner());
        while matches!(guard.slots[slot], SlotState::InFlight { .. }) {
            guard = cv.wait(guard).unwrap_or_else(|p| p.into_inner());
        }

        match &mut guard.slots[slot] {
            SlotState::Ready {
                slab_idx: ready_idx,
                readers,
                ..
            } if *ready_idx == slab_idx => {
                *readers += 1;
                let stg_addr = staging[slot].gpu_address();
                return Ok(OwnedSlabLease {
                    slab_id: slab.desc.id,
                    layer_index: slab.desc.layer_index,
                    byte_length: slab.desc.byte_length,
                    is_resident: false,
                    slot: Some(slot),
                    gpu_address: stg_addr,
                    staging_gpu_address: Some(stg_addr),
                    staging_slot_bytes: self.staging_slot_bytes,
                    _lease: Some(SlotLease {
                        shared: Arc::clone(&self.shared),
                        slot,
                    }),
                });
            }
            SlotState::Ready {
                slab_idx: active_slab,
                readers,
                ..
            } if *readers > 0 => {
                return Err(ForgeError::InvalidRequest(format!(
                    "cannot materialize resident slab {slab_idx} into staging slot {slot}: \
                     {readers} active SlabBufferView lease(s) still reference slab {active_slab}"
                )));
            }
            _ => {}
        }

        guard.slots[slot] = SlotState::InFlight { slab_idx };
        let mut sync_guard = SyncSlotGuard {
            shared: &self.shared,
            slot,
            slab_idx,
            armed: true,
        };
        drop(guard);

        // SAFETY: `resident` is an immutable pinned UMA buffer of length >= `slab.aligned_len`,
        // `staging[slot]` is exclusively owned under `SlotState::InFlight` with length >=
        // `slab.aligned_len`, and both are distinct Metal shared buffers.
        unsafe {
            std::ptr::copy_nonoverlapping(
                resident.contents_ptr(),
                staging[slot].contents_ptr(),
                slab.aligned_len,
            );
        }

        let mut guard = lock.lock().unwrap_or_else(|p| p.into_inner());
        sync_guard.disarm();
        guard.slots[slot] = SlotState::Ready {
            slab_idx,
            elapsed_us: 0,
            counted: true,
            readers: 1,
        };
        cv.notify_all();

        let stg_addr = staging[slot].gpu_address();
        Ok(OwnedSlabLease {
            slab_id: slab.desc.id,
            layer_index: slab.desc.layer_index,
            byte_length: slab.desc.byte_length,
            is_resident: false,
            slot: Some(slot),
            gpu_address: stg_addr,
            staging_gpu_address: Some(stg_addr),
            staging_slot_bytes: self.staging_slot_bytes,
            _lease: Some(SlotLease {
                shared: Arc::clone(&self.shared),
                slot,
            }),
        })
    }

    /// Snapshot current memory residency and NVMe streaming telemetry.
    pub fn stats(&self) -> TieredSlabStats {
        let resident_slabs = self
            .slabs
            .iter()
            .filter(|s| s.resident_buf.is_some())
            .count();
        let streamed_slabs = self.slabs.len().saturating_sub(resident_slabs);
        let staging_bytes = if self.staging_buffers.is_some() {
            (self.staging_slot_bytes as u64).saturating_mul(SLAB_PING_PONG_SLOTS as u64)
        } else {
            0
        };
        TieredSlabStats {
            total_slabs: self.slabs.len(),
            resident_slabs,
            streamed_slabs,
            resident_bytes: self.resident_bytes,
            staging_bytes,
            total_bytes_streamed: self.total_bytes_streamed.load(Ordering::Relaxed),
            total_stream_us: self.total_stream_us.load(Ordering::Relaxed),
            prefetch_hits: self.prefetch_hits.load(Ordering::Relaxed),
        }
    }
}

impl Drop for TieredSlabStore {
    fn drop(&mut self) {
        {
            let (lock, cv) = &*self.shared;
            let mut guard = lock.lock().unwrap_or_else(|p| p.into_inner());
            guard.shutdown = true;
            cv.notify_all();
        }
        if let Some(handle) = self.worker_thread.take() {
            let _ = handle.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_slab(id: u32, byte_length: u64, pin_resident: bool) -> TieredSlabDesc {
        TieredSlabDesc {
            id,
            name: format!("layer_{id:02}"),
            layer_index: id,
            byte_length,
            data_offset: 0,
            shard_filename: format!("slabs/layer_{id:02}.bin"),
            shard_sha256: Vec::new(),
            pin_resident,
        }
    }

    #[test]
    fn default_config_honors_pin_resident_and_disables_eager_hashing() {
        let cfg = TieredSlabConfig::default();
        assert_eq!(cfg.resident_slab_count, None);
        assert_eq!(cfg.io_workers, DEFAULT_SLAB_IO_WORKERS);
        assert_eq!(cfg.chunk_bytes, SLAB_IO_CHUNK_BYTES);
        assert!(!cfg.verify_on_open);
        assert!(!cfg.verify_on_stream);
    }

    #[test]
    fn none_honors_pin_resident_while_some_zero_forces_all_streamed() {
        let descs = vec![
            mk_slab(0, 65_536, true),
            mk_slab(1, 65_536, false),
            mk_slab(2, 65_536, true),
        ];
        // None (default) -> honors every contract pin_resident=true slab!
        assert_eq!(
            select_resident_slab_indices(&descs, None),
            HashSet::from([0, 2])
        );
        assert_eq!(
            estimate_tiered_slab_gpu_bytes(&descs, &TieredSlabConfig::default(), 0),
            65_536 * 2 + 65_536 * SLAB_PING_PONG_SLOTS as u64
        );

        // Some(0) -> strictly pins 0 slabs even when pin_resident=true!
        let pinned = select_resident_slab_indices(&descs, Some(0));
        assert!(
            pinned.is_empty(),
            "Some(0) must pin 0 slabs even when pin_resident=true (got {pinned:?})"
        );
        let zero_cfg = TieredSlabConfig {
            resident_slab_count: Some(0),
            ..TieredSlabConfig::default()
        };
        assert_eq!(
            estimate_tiered_slab_gpu_bytes(&descs, &zero_cfg, 0),
            65_536 * SLAB_PING_PONG_SLOTS as u64
        );
    }

    #[test]
    fn mixed_pin_resident_ordering_strictly_respects_cap_and_priority() {
        // Mixed order: pin_resident is true on indices 1 and 3, false on 0, 2, 4.
        let descs = vec![
            mk_slab(0, 32_768, false),
            mk_slab(1, 65_536, true),
            mk_slab(2, 32_768, false),
            mk_slab(3, 65_536, true),
            mk_slab(4, 32_768, false),
        ];

        // None -> honors pin_resident=true slabs (indices 1, 3)
        assert_eq!(
            select_resident_slab_indices(&descs, None),
            HashSet::from([1, 3])
        );

        // Some(0) -> empty
        assert_eq!(select_resident_slab_indices(&descs, Some(0)), HashSet::new());

        // Some(1) -> strictly 1 slab: first pin_resident=true slab (index 1)
        assert_eq!(
            select_resident_slab_indices(&descs, Some(1)),
            HashSet::from([1])
        );

        // Some(2) -> strictly 2 slabs: both pin_resident=true slabs (indices 1, 3)
        assert_eq!(
            select_resident_slab_indices(&descs, Some(2)),
            HashSet::from([1, 3])
        );

        // Some(3) -> pin_resident=true slabs (1, 3) + first non-pinned slab (0)
        assert_eq!(
            select_resident_slab_indices(&descs, Some(3)),
            HashSet::from([0, 1, 3])
        );

        // Some(99) >= len -> all 5 slabs; 0 staging bytes when min_staging_slot_bytes == 0,
        // or 2 * align_up(min_staging_slot_bytes, 16 KiB) when staging IDs are declared!
        let all = select_resident_slab_indices(&descs, Some(99));
        assert_eq!(all, HashSet::from([0, 1, 2, 3, 4]));
        let all_cfg = TieredSlabConfig {
            resident_slab_count: Some(99),
            ..TieredSlabConfig::default()
        };
        assert_eq!(
            estimate_tiered_slab_gpu_bytes(&descs, &all_cfg, 0),
            32_768 * 3 + 65_536 * 2
        );
        assert_eq!(
            estimate_tiered_slab_gpu_bytes(&descs, &all_cfg, 20_000),
            32_768 * 3 + 65_536 * 2 + 32_768 * SLAB_PING_PONG_SLOTS as u64
        );

        // Cap 2 -> resident 2*64K + staging 2*32K (max streamed slab is 32K)
        let cap2_cfg = TieredSlabConfig {
            resident_slab_count: Some(2),
            ..TieredSlabConfig::default()
        };
        assert_eq!(
            estimate_tiered_slab_gpu_bytes(&descs, &cap2_cfg, 0),
            65_536 * 2 + 32_768 * SLAB_PING_PONG_SLOTS as u64
        );
        // When min_staging_slot_bytes exceeds max_streamed_bytes (32K), staging uses min_aligned (64K).
        assert_eq!(
            estimate_tiered_slab_gpu_bytes(&descs, &cap2_cfg, 65_536),
            65_536 * 2 + 65_536 * SLAB_PING_PONG_SLOTS as u64
        );
    }

    #[test]
    fn safe_relative_shard_path_rejects_traversal_absolute_and_nul() {
        let root = Path::new("/tmp/superalloy_slabs");
        assert!(resolve_safe_shard_path(root, "s", "slabs/layer00.bin").is_ok());
        assert!(resolve_safe_shard_path(root, "s", "layer00.bin").is_ok());
        for bad in [
            "",
            "   ",
            "/etc/passwd",
            "../escape.bin",
            "slabs/../../escape.bin",
            "slabs\\layer00.bin",
            "slabs/layer\0.bin",
        ] {
            assert!(
                resolve_safe_shard_path(root, "s", bad).is_err(),
                "expected `{bad}` to be rejected"
            );
        }
    }

    #[test]
    fn direct_file_chunked_sha256_verify_accepts_valid_and_rejects_tamper() {
        let dir = std::env::temp_dir().join(format!(
            "superalloy_slab_sha_cpu_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir");
        let path = dir.join("slab0.bin");

        let len = PAGE_SIZE_BYTES * 3;
        let mut payload: Vec<u8> = (0..len).map(|i| ((i * 37 + 11) & 0xFF) as u8).collect();
        std::fs::write(&path, &payload).expect("write");
        let digest = Sha256::digest(&payload).to_vec();

        let mut region = MappedRegion::map_anonymous(PAGE_SIZE_BYTES * 2).expect("anon mmap");
        let scratch = region.as_mut_slice().expect("writable");
        let df = DirectFile::open_readonly(&path).expect("open direct");
        verify_slab_sha256_direct_file("slab0", &df, 0, len as u64, &digest, scratch)
            .expect("valid slab must verify");

        // Flip 1 byte in the final page and ensure verification fails with ForgeError::Contract.
        payload[len - 5] ^= 0x01;
        std::fs::write(&path, &payload).expect("write tampered");
        let df2 = DirectFile::open_readonly(&path).expect("reopen direct");
        let err = verify_slab_sha256_direct_file("slab0", &df2, 0, len as u64, &digest, scratch)
            .expect_err("tampered slab must fail");
        assert!(matches!(err, ForgeError::Contract(_)), "got {err:?}");

        let _ = std::fs::remove_dir_all(&dir);
    }

    fn mk_slab_binding(alloc_id: u32, byte_offset: u64, value_offset: i64) -> ValueBinding {
        use superalloy_ingot::proto::InputIndexing;
        ValueBinding {
            allocation_id: alloc_id,
            byte_offset,
            source: ValueSource::TieredSlabSlot as i32,
            indexing: InputIndexing::Scalar as i32,
            value_offset,
            padding: 0,
            core_parameter_index: 0,
            embedding_table_id: 0,
        }
    }

    #[test]
    fn resolve_tiered_slab_slot_bindings_validates_slots_bounds_dedup_and_conflicts() {
        let slabs = vec![
            mk_slab(0, 32_768, true),
            mk_slab(1, 65_536, false),
            mk_slab(2, 65_536, false),
        ];
        let staging_ids = [20u32, 21u32];

        // Non-slab inputs resolve cleanly to empty vec even without tiered slabs.
        let other = ValueBinding {
            allocation_id: 1,
            byte_offset: 0,
            source: ValueSource::DiffusionStepIndex as i32,
            indexing: 1,
            value_offset: 0,
            padding: 0,
            core_parameter_index: 0,
            embedding_table_id: 0,
        };
        assert!(
            resolve_tiered_slab_slot_bindings(&[other], &[], &[], 0)
                .unwrap()
                .is_empty()
        );

        // Dual ping-pong bindings + duplicate identical binding deduplicate cleanly.
        let inputs = vec![
            other,
            mk_slab_binding(20, 0, 0),
            mk_slab_binding(21, 0, 2),
            mk_slab_binding(20, 0, 0),
        ];
        let resolved =
            resolve_tiered_slab_slot_bindings(&inputs, &staging_ids, &slabs, 65_536).unwrap();
        assert_eq!(
            resolved,
            vec![
                ResolvedSlabSlotBinding {
                    allocation_id: 20,
                    slot: 0,
                    slab_idx: 0,
                    byte_length: 32_768,
                },
                ResolvedSlabSlotBinding {
                    allocation_id: 21,
                    slot: 1,
                    slab_idx: 2,
                    byte_length: 65_536,
                },
            ]
        );

        // Fail closed: empty tiered_slabs.
        let err = resolve_tiered_slab_slot_bindings(
            &[mk_slab_binding(20, 0, 0)],
            &staging_ids,
            &[],
            65_536,
        )
        .expect_err("empty tiered_slabs must fail");
        assert!(matches!(err, ForgeError::Contract(_)), "got {err:?}");

        // Fail closed: empty staging IDs.
        let err =
            resolve_tiered_slab_slot_bindings(&[mk_slab_binding(20, 0, 0)], &[], &slabs, 65_536)
                .expect_err("empty staging IDs must fail");
        assert!(matches!(err, ForgeError::Contract(_)), "got {err:?}");

        // Fail closed: > SLAB_PING_PONG_SLOTS staging IDs.
        let err = resolve_tiered_slab_slot_bindings(
            &[mk_slab_binding(20, 0, 0)],
            &[20, 21, 22],
            &slabs,
            65_536,
        )
        .expect_err(">2 staging IDs must fail");
        assert!(matches!(err, ForgeError::Contract(_)), "got {err:?}");

        // Fail closed: unlisted allocation ID.
        let err = resolve_tiered_slab_slot_bindings(
            &[mk_slab_binding(99, 0, 0)],
            &staging_ids,
            &slabs,
            65_536,
        )
        .expect_err("unlisted allocation ID must fail");
        assert!(matches!(err, ForgeError::Contract(_)), "got {err:?}");

        // Fail closed: non-zero byte_offset.
        let err = resolve_tiered_slab_slot_bindings(
            &[mk_slab_binding(20, 16, 0)],
            &staging_ids,
            &slabs,
            65_536,
        )
        .expect_err("non-zero byte_offset must fail");
        assert!(matches!(err, ForgeError::Contract(_)), "got {err:?}");

        // Fail closed: negative value_offset.
        let err = resolve_tiered_slab_slot_bindings(
            &[mk_slab_binding(20, 0, -1)],
            &staging_ids,
            &slabs,
            65_536,
        )
        .expect_err("negative value_offset must fail");
        assert!(matches!(err, ForgeError::Contract(_)), "got {err:?}");

        // Fail closed: out-of-bounds slab index.
        let err = resolve_tiered_slab_slot_bindings(
            &[mk_slab_binding(20, 0, 3)],
            &staging_ids,
            &slabs,
            65_536,
        )
        .expect_err("slab_idx >= len must fail");
        assert!(matches!(err, ForgeError::Contract(_)), "got {err:?}");

        // Fail closed: slab byte_length exceeds staging slot capacity.
        let err = resolve_tiered_slab_slot_bindings(
            &[mk_slab_binding(20, 0, 1)],
            &staging_ids,
            &slabs,
            32_768,
        )
        .expect_err("oversized slab must fail");
        assert!(matches!(err, ForgeError::Contract(_)), "got {err:?}");

        // Fail closed: conflicting slab indices on the same staging slot.
        let err = resolve_tiered_slab_slot_bindings(
            &[mk_slab_binding(20, 0, 0), mk_slab_binding(20, 0, 1)],
            &staging_ids,
            &slabs,
            65_536,
        )
        .expect_err("conflicting slab indices on same slot must fail");
        assert!(matches!(err, ForgeError::Contract(_)), "got {err:?}");
    }

    #[test]
    fn owned_slab_lease_residency_handoff_and_address_remap() {
        // 1. Resident lease reports exact zero-copy remap tuple; streamed lease reports None.
        let resident_lease = OwnedSlabLease {
            slab_id: 0,
            layer_index: 0,
            byte_length: 65_536,
            is_resident: true,
            slot: None,
            gpu_address: 0x1000_0000,
            staging_gpu_address: Some(0x8000_0000),
            staging_slot_bytes: 65_536,
            _lease: None,
        };
        assert_eq!(
            resident_lease.needs_address_remap(),
            Some((0x8000_0000, 65_536, 0x1000_0000))
        );

        let streamed_lease = OwnedSlabLease {
            slab_id: 2,
            layer_index: 2,
            byte_length: 65_536,
            is_resident: false,
            slot: Some(0),
            gpu_address: 0x8000_0000,
            staging_gpu_address: Some(0x8000_0000),
            staging_slot_bytes: 65_536,
            _lease: None,
        };
        assert_eq!(streamed_lease.needs_address_remap(), None);

        // 2. CPU state-machine verification of RAII SlotLease pinning and handoff on drop.
        let shared = Arc::new((
            Mutex::new(PrefetchShared {
                queue: VecDeque::new(),
                slots: [
                    SlotState::Ready {
                        slab_idx: 2,
                        elapsed_us: 0,
                        counted: true,
                        readers: 2,
                    },
                    SlotState::Idle,
                ],
                shutdown: false,
            }),
            Condvar::new(),
        ));

        let lease_a = OwnedSlabLease {
            slab_id: 2,
            layer_index: 2,
            byte_length: 65_536,
            is_resident: false,
            slot: Some(0),
            gpu_address: 0x8000_0000,
            staging_gpu_address: Some(0x8000_0000),
            staging_slot_bytes: 65_536,
            _lease: Some(SlotLease {
                shared: Arc::clone(&shared),
                slot: 0,
            }),
        };
        let lease_b = OwnedSlabLease {
            slab_id: 2,
            layer_index: 2,
            byte_length: 65_536,
            is_resident: false,
            slot: Some(0),
            gpu_address: 0x8000_0000,
            staging_gpu_address: Some(0x8000_0000),
            staging_slot_bytes: 65_536,
            _lease: Some(SlotLease {
                shared: Arc::clone(&shared),
                slot: 0,
            }),
        };

        // While two leases are alive, readers == 2 so slot 0 cannot be handed off.
        {
            let guard = shared.0.lock().unwrap();
            assert!(matches!(
                guard.slots[0],
                SlotState::Ready {
                    slab_idx: 2,
                    readers: 2,
                    ..
                }
            ));
        }

        drop(lease_a);
        {
            let guard = shared.0.lock().unwrap();
            assert!(matches!(
                guard.slots[0],
                SlotState::Ready {
                    slab_idx: 2,
                    readers: 1,
                    ..
                }
            ));
        }

        // Dropping the final lease drops readers -> 0, enabling clean handoff to slab 3.
        drop(lease_b);
        {
            let mut guard = shared.0.lock().unwrap();
            assert!(matches!(
                guard.slots[0],
                SlotState::Ready {
                    slab_idx: 2,
                    readers: 0,
                    ..
                }
            ));
            guard.slots[0] = SlotState::Ready {
                slab_idx: 3,
                elapsed_us: 0,
                counted: true,
                readers: 1,
            };
        }
        let handoff_lease = OwnedSlabLease {
            slab_id: 3,
            layer_index: 3,
            byte_length: 65_536,
            is_resident: false,
            slot: Some(0),
            gpu_address: 0x8000_0000,
            staging_gpu_address: Some(0x8000_0000),
            staging_slot_bytes: 65_536,
            _lease: Some(SlotLease {
                shared: Arc::clone(&shared),
                slot: 0,
            }),
        };
        drop(handoff_lease);
        let guard = shared.0.lock().unwrap();
        assert!(matches!(
            guard.slots[0],
            SlotState::Ready {
                slab_idx: 3,
                readers: 0,
                ..
            }
        ));
    }
}
