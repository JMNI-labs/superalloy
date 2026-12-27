//! `F_NOCACHE` NVMe `EmbeddingTableStore` for zero-UMA-growth SSD Per-Layer Embedding (PLE)
//! and multi-head n-gram embedding table streaming.
//!
//! Opens 16 KiB-aligned `.ple` (`SUPLE001`) or `.safetensors` embedding table shards declared in
//! `ServingContract.embedding_tables` via `superalloy_flux::DirectFile` (`F_NOCACHE` +
//! `F_RDAHEAD=0`), validates bounds/alignment/signed `shard_sha256`, supports `Disk` (with
//! 3-phase parallel deduped `RowCache` and optional `resident_scales`) and `Ram` storage modes,
//! provides recipe-free host unigram / multi-head XOR n-gram `compute_row_ids`, and reports
//! exact committed `host_ram_bytes()` for UMA budget accounting.

use std::collections::{HashMap, VecDeque};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock};
use std::thread;

use sha2::{Digest, Sha256};
use superalloy_flux::DirectFile;
use superalloy_ingot::proto::EmbeddingTableDesc;
use superalloy_ingot::SafetensorsFile;

pub use superalloy_ingot::ple::{
    write_ple_shard, PleHeader, PleShardWriter, PLE_ALIGNMENT_BYTES, PLE_FORMAT_VERSION, PLE_MAGIC,
};

use crate::error::ForgeError;
use crate::limits::EmbeddingTableStorage;

/// Runtime configuration for auxiliary embedding tables (PLE / n-gram lookup tables).
///
/// Configured via the Tier 2 `--embedding-table-*` options.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EmbeddingTableRuntimeConfig {
    pub storage: EmbeddingTableStorage,
    /// Per-host RAM budget for disk-backed row caching (`0` disables; default `1 GiB` on Apple Silicon UMA).
    pub cache_size_bytes: u64,
    /// Retain embedding scales in host RAM while weights remain on disk (default `false` on UMA).
    pub resident_scales: bool,
    /// Disk gather workers per embedding table (`1 | 2 | 4 | 8 | 16`; default `8` on macOS/Linux).
    pub worker_threads: usize,
}

impl Default for EmbeddingTableRuntimeConfig {
    fn default() -> Self {
        Self {
            storage: EmbeddingTableStorage::Disk,
            cache_size_bytes: 1024 * 1024 * 1024, // 1 GiB UMA default
            resident_scales: false,               // UMA default
            worker_threads: DEFAULT_PLE_WORKERS,
        }
    }
}

impl EmbeddingTableRuntimeConfig {
    pub fn validate(&self) -> Result<(), ForgeError> {
        if !matches!(self.worker_threads, 1 | 2 | 4 | 8 | 16) {
            return Err(ForgeError::InvalidRequest(format!(
                "embedding table workers must be 1, 2, 4, 8, or 16 (got {})",
                self.worker_threads
            )));
        }
        Ok(())
    }
}

/// Hard ceiling on the pre-allocated PLE staging buffer (`8 MiB`), enforcing zero UMA growth.
pub const MAX_PLE_STAGING_BYTES: usize = 8 * 1024 * 1024;
/// Default worker thread count for parallel `F_NOCACHE` scattered row gathers.
pub const DEFAULT_PLE_WORKERS: usize = 8;
/// Maximum adjacent-offset read coalescing window (`16 KiB`, Apple Silicon NVMe / APFS page size).
const COALESCE_WINDOW_BYTES: usize = 16 * 1024;
/// Upper bound on persistent background gather threads owned by a single [`EmbeddingTableStore`].
const MAX_GATHER_POOL_THREADS: usize = 64;
/// Maximum transient host buffer size (`16 MiB`) per `prefetch_rows` batch to keep async
/// next-chunk prefetching strictly bounded in host RAM.
const MAX_PREFETCH_BATCH_BYTES: usize = 16 * 1024 * 1024;

/// Opened, validated `F_NOCACHE` NVMe shard backing one `EmbeddingTableDesc`.
#[derive(Debug)]
pub struct EmbeddingTableShard {
    pub desc: EmbeddingTableDesc,
    pub path: PathBuf,
    pub row_bytes: usize,
    pub scale_row_bytes: usize,
    pub data_offset: u64,
    pub file_len: u64,
    pub sha256: Option<[u8; 32]>,
    file: DirectFile,
}

impl EmbeddingTableShard {
    /// Open and validate a `.ple` or `.safetensors` embedding shard with `F_NOCACHE` + `F_RDAHEAD=0`.
    pub fn open(
        desc: EmbeddingTableDesc,
        path: impl AsRef<Path>,
        verify_checksum: bool,
    ) -> Result<Self, ForgeError> {
        let path_buf = path.as_ref().to_path_buf();
        let is_safetensors = path_buf
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.eq_ignore_ascii_case("safetensors"))
            .unwrap_or(false);

        if is_safetensors {
            Self::open_safetensors(desc, path_buf, verify_checksum)
        } else {
            Self::open_ple(desc, path_buf, verify_checksum)
        }
    }

    fn open_ple(
        desc: EmbeddingTableDesc,
        path: PathBuf,
        verify_checksum: bool,
    ) -> Result<Self, ForgeError> {
        let file = DirectFile::open_readonly(&path)?;
        let _ = file.set_readahead(false);
        let file_len = file.len()?;
        if file_len < PLE_ALIGNMENT_BYTES as u64 {
            return Err(ForgeError::Contract(format!(
                "PLE shard `{}` truncated ({file_len} < {PLE_ALIGNMENT_BYTES} B)",
                path.display()
            )));
        }

        let mut hdr_buf = vec![0u8; PLE_ALIGNMENT_BYTES];
        file.pread_exact(0, &mut hdr_buf)?;
        let hdr = PleHeader::decode(&hdr_buf)?;
        if hdr.rows != desc.rows {
            return Err(ForgeError::Contract(format!(
                "PLE shard `{}` rows {} != contract rows {}",
                desc.name, hdr.rows, desc.rows
            )));
        }
        if desc.row_bytes > 0 {
            if hdr.row_bytes != u64::from(desc.row_bytes) {
                return Err(ForgeError::Contract(format!(
                    "PLE shard `{}` row_bytes {} != contract row_bytes {}",
                    desc.name, hdr.row_bytes, desc.row_bytes
                )));
            }
        } else {
            let min_row_bytes = u64::from(desc.embedding_width);
            if hdr.row_bytes < min_row_bytes {
                return Err(ForgeError::Contract(format!(
                    "PLE shard `{}` row_bytes {} < embedding_width {}",
                    desc.name, hdr.row_bytes, desc.embedding_width
                )));
            }
        }
        let scale_row_bytes = desc.scale_row_bytes as usize;
        if scale_row_bytes > 0 && (scale_row_bytes as u64) >= hdr.row_bytes {
            return Err(ForgeError::Contract(format!(
                "PLE shard `{}` scale_row_bytes {scale_row_bytes} >= row_bytes {}",
                desc.name, hdr.row_bytes
            )));
        }

        // Verify signed contract `shard_sha256` against header digest immediately on open.
        if !desc.shard_sha256.is_empty() {
            if desc.shard_sha256.len() != 32 {
                return Err(ForgeError::Contract(format!(
                    "PLE shard `{}` contract shard_sha256 must be 32 bytes (got {})",
                    desc.name,
                    desc.shard_sha256.len()
                )));
            }
            if hdr.sha256.as_slice() != desc.shard_sha256.as_slice() {
                return Err(ForgeError::Contract(format!(
                    "PLE shard `{}` header SHA-256 does not match signed contract shard_sha256",
                    desc.name
                )));
            }
        }

        let payload_bytes = hdr
            .rows
            .checked_mul(hdr.row_bytes)
            .ok_or_else(|| ForgeError::Capacity("PLE table byte size overflow".to_string()))?;
        let required_end = hdr
            .data_offset
            .checked_add(payload_bytes)
            .ok_or_else(|| ForgeError::Capacity("PLE end offset overflow".to_string()))?;
        if required_end > file_len {
            return Err(ForgeError::Contract(format!(
                "PLE shard `{}` data span [{}, {}) exceeds file length {file_len}",
                desc.name, hdr.data_offset, required_end
            )));
        }

        if verify_checksum {
            verify_file_sha256(&file, hdr.data_offset, payload_bytes, &hdr.sha256, &desc.name)?;
        }

        Ok(Self {
            desc,
            path,
            row_bytes: hdr.row_bytes as usize,
            scale_row_bytes,
            data_offset: hdr.data_offset,
            file_len,
            sha256: Some(hdr.sha256),
            file,
        })
    }

    fn open_safetensors(
        desc: EmbeddingTableDesc,
        path: PathBuf,
        verify_checksum: bool,
    ) -> Result<Self, ForgeError> {
        let st = SafetensorsFile::open(&path)?;
        let entry = st
            .header()
            .tensors
            .get(&desc.name)
            .or_else(|| {
                if st.header().tensors.len() == 1 {
                    st.header().tensors.values().next()
                } else {
                    None
                }
            })
            .ok_or_else(|| {
                ForgeError::Contract(format!(
                    "safetensors PLE shard `{}` missing tensor `{}`",
                    path.display(),
                    desc.name
                ))
            })?;

        let abs_offset = st
            .header()
            .data_start
            .checked_add(entry.offset)
            .ok_or_else(|| ForgeError::Capacity("PLE safetensors offset overflow".to_string()))?;
        if (abs_offset as usize) % PLE_ALIGNMENT_BYTES != 0 {
            return Err(ForgeError::Contract(format!(
                "safetensors PLE tensor `{}` offset {abs_offset} is not {PLE_ALIGNMENT_BYTES}-byte aligned",
                desc.name
            )));
        }

        let nbytes = entry.len;
        if desc.rows == 0 || nbytes % desc.rows != 0 {
            return Err(ForgeError::Contract(format!(
                "safetensors PLE tensor `{}` byte length {nbytes} not divisible by rows {}",
                desc.name, desc.rows
            )));
        }
        let row_bytes = (nbytes / desc.rows) as usize;
        if desc.row_bytes > 0 {
            if row_bytes != desc.row_bytes as usize {
                return Err(ForgeError::Contract(format!(
                    "safetensors PLE tensor `{}` row_bytes {row_bytes} != contract row_bytes {}",
                    desc.name, desc.row_bytes
                )));
            }
        } else if row_bytes < desc.embedding_width as usize {
            return Err(ForgeError::Contract(format!(
                "safetensors PLE tensor `{}` row_bytes {row_bytes} < embedding_width {}",
                desc.name, desc.embedding_width
            )));
        }
        let scale_row_bytes = desc.scale_row_bytes as usize;
        if scale_row_bytes > 0 && scale_row_bytes >= row_bytes {
            return Err(ForgeError::Contract(format!(
                "safetensors PLE tensor `{}` scale_row_bytes {scale_row_bytes} >= row_bytes {row_bytes}",
                desc.name
            )));
        }

        let file = DirectFile::open_readonly(&path)?;
        let _ = file.set_readahead(false);
        let file_len = file.len()?;
        let required_end = abs_offset
            .checked_add(nbytes)
            .ok_or_else(|| ForgeError::Capacity("PLE safetensors end overflow".to_string()))?;
        if required_end > file_len {
            return Err(ForgeError::Contract(format!(
                "safetensors PLE tensor `{}` exceeds file size",
                desc.name
            )));
        }

        let expected_sha: Option<[u8; 32]> = if !desc.shard_sha256.is_empty() {
            let arr: [u8; 32] = desc.shard_sha256.as_slice().try_into().map_err(|_| {
                ForgeError::Contract(format!(
                    "safetensors PLE tensor `{}` contract shard_sha256 must be 32 bytes",
                    desc.name
                ))
            })?;
            if verify_checksum {
                verify_file_sha256(&file, abs_offset, nbytes, &arr, &desc.name)?;
            }
            Some(arr)
        } else {
            None
        };

        Ok(Self {
            desc,
            path,
            row_bytes,
            scale_row_bytes,
            data_offset: abs_offset,
            file_len,
            sha256: expected_sha,
            file,
        })
    }

    #[inline]
    pub fn is_nocache(&self) -> bool {
        self.file.is_nocache()
    }

    #[inline]
    pub fn payload_bytes(&self) -> Result<u64, ForgeError> {
        self.desc
            .rows
            .checked_mul(self.row_bytes as u64)
            .ok_or_else(|| ForgeError::Capacity("PLE payload size overflow".to_string()))
    }

    #[inline]
    pub fn row_offset(&self, row_id: u64) -> Result<u64, ForgeError> {
        if row_id >= self.desc.rows {
            return Err(ForgeError::InvalidRequest(format!(
                "PLE row_id {row_id} out of bounds for table `{}` (rows={})",
                self.desc.name, self.desc.rows
            )));
        }
        let rel = row_id
            .checked_mul(self.row_bytes as u64)
            .ok_or_else(|| ForgeError::Capacity("PLE row offset overflow".to_string()))?;
        self.data_offset
            .checked_add(rel)
            .ok_or_else(|| ForgeError::Capacity("PLE absolute offset overflow".to_string()))
    }

    #[inline]
    pub fn scale_offset(&self, row_id: u64) -> Result<u64, ForgeError> {
        if self.scale_row_bytes == 0 {
            return Err(ForgeError::Contract(format!(
                "table `{}` does not declare scale_row_bytes",
                self.desc.name
            )));
        }
        let base = self.row_offset(row_id)?;
        let data_bytes = (self.row_bytes - self.scale_row_bytes) as u64;
        base.checked_add(data_bytes)
            .ok_or_else(|| ForgeError::Capacity("PLE scale offset overflow".to_string()))
    }
}

fn verify_file_sha256(
    file: &DirectFile,
    mut offset: u64,
    mut remaining: u64,
    expected: &[u8; 32],
    name: &str,
) -> Result<(), ForgeError> {
    let mut hasher = Sha256::new();
    let mut chunk = vec![0u8; 256 * 1024];
    while remaining > 0 {
        let take = (remaining as usize).min(chunk.len());
        file.pread_exact(offset, &mut chunk[..take])?;
        hasher.update(&chunk[..take]);
        offset += take as u64;
        remaining -= take as u64;
    }
    let actual: [u8; 32] = hasher.finalize().into();
    if &actual != expected {
        return Err(ForgeError::Contract(format!(
            "PLE shard `{name}` SHA-256 checksum mismatch"
        )));
    }
    Ok(())
}

fn is_safe_relative_filename(name: &str) -> bool {
    !name.is_empty()
        && !name.starts_with('/')
        && !name.contains('\\')
        && !name.contains('\0')
        && !Path::new(name).components().any(|c| {
            matches!(
                c,
                Component::ParentDir | Component::RootDir | Component::Prefix(_)
            )
        })
}

/// Number of ways per cache-line-aligned set in [`RowCache`] (upstream `#1201`).
pub const ROW_CACHE_SET_WAYS: usize = 4;

/// Divide-free Lemire fast-range index mapping `hash` into `0..sets` (`#1201`).
#[inline]
pub fn fast_range_index(hash: u64, sets: usize) -> usize {
    debug_assert!(sets > 0);
    ((u128::from(hash) * (sets as u128)) >> 64) as usize
}

#[inline]
fn row_cache_hash(table_id: u32, row_id: u64) -> u64 {
    let mut x = row_id ^ (u64::from(table_id).wrapping_mul(0x9e37_79b9_7f4a_7c15));
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// Apple-Silicon 128-byte cache-line-aligned 4-way set metadata (`#1201`).
#[repr(C, align(128))]
#[derive(Debug, Clone, Copy)]
struct RowCacheSet {
    keys: [u64; ROW_CACHE_SET_WAYS],
    table_ids: [u32; ROW_CACHE_SET_WAYS],
    lrus: [u32; ROW_CACHE_SET_WAYS],
    valid_mask: u8,
    _pad: [u8; 63],
}

impl Default for RowCacheSet {
    fn default() -> Self {
        Self {
            keys: [0; ROW_CACHE_SET_WAYS],
            table_ids: [0; ROW_CACHE_SET_WAYS],
            lrus: [0; ROW_CACHE_SET_WAYS],
            valid_mask: 0,
            _pad: [0; 63],
        }
    }
}

/// Set-associative RAM row cache for SSD-backed embedding tables (`#1201`),
/// using 128-byte Apple-Silicon-cache-line-aligned sets and divide-free fast-range indexing.
pub struct RowCache {
    sets: Vec<RowCacheSet>,
    data: Vec<u8>,
    row_bytes: usize,
    clock: u32,
    hits: u64,
    misses: u64,
}

impl RowCache {
    /// Create a pre-allocated [`RowCache`] bounded to `budget_bytes` for fixed-width `row_bytes`.
    pub fn new(budget_bytes: usize, row_bytes: usize) -> Option<Self> {
        if budget_bytes == 0 || row_bytes == 0 {
            return None;
        }
        let max_rows = budget_bytes / row_bytes;
        let num_sets = max_rows / ROW_CACHE_SET_WAYS;
        if num_sets == 0 {
            return None;
        }
        let total_slots = num_sets.checked_mul(ROW_CACHE_SET_WAYS)?;
        let data_bytes = total_slots.checked_mul(row_bytes)?;
        Some(Self {
            sets: vec![RowCacheSet::default(); num_sets],
            data: vec![0u8; data_bytes],
            row_bytes,
            clock: 1,
            hits: 0,
            misses: 0,
        })
    }

    #[inline]
    pub fn set_count(&self) -> usize {
        self.sets.len()
    }

    #[inline]
    pub fn capacity_rows(&self) -> usize {
        self.sets.len() * ROW_CACHE_SET_WAYS
    }

    /// Exact committed host RAM bytes occupied by this cache (set metadata + row storage).
    #[inline]
    pub fn memory_bytes(&self) -> usize {
        self.sets
            .len()
            .saturating_mul(std::mem::size_of::<RowCacheSet>())
            .saturating_add(self.data.len())
    }

    #[inline]
    pub fn hits(&self) -> u64 {
        self.hits
    }

    #[inline]
    pub fn misses(&self) -> u64 {
        self.misses
    }

    /// Look up `(table_id, row_id)` and copy into `dst` on hit.
    pub fn get(&mut self, table_id: u32, row_id: u64, dst: &mut [u8]) -> bool {
        debug_assert_eq!(dst.len(), self.row_bytes);
        let hash = row_cache_hash(table_id, row_id);
        let set_idx = fast_range_index(hash, self.sets.len());
        let set = &mut self.sets[set_idx];
        for way in 0..ROW_CACHE_SET_WAYS {
            if (set.valid_mask & (1u8 << way)) != 0
                && set.table_ids[way] == table_id
                && set.keys[way] == row_id
            {
                self.clock = self.clock.wrapping_add(1);
                set.lrus[way] = self.clock;
                let slot = set_idx * ROW_CACHE_SET_WAYS + way;
                let off = slot * self.row_bytes;
                dst.copy_from_slice(&self.data[off..off + self.row_bytes]);
                self.hits += 1;
                return true;
            }
        }
        self.misses += 1;
        false
    }

    /// Check whether `(table_id, row_id)` is already resident in the cache without copying
    /// payload bytes or altering demand `hits`/`misses` counters, refreshing LRU recency so
    /// concurrently prefetched rows do not evict upcoming hits.
    pub fn contains_and_touch(&mut self, table_id: u32, row_id: u64) -> bool {
        let hash = row_cache_hash(table_id, row_id);
        let set_idx = fast_range_index(hash, self.sets.len());
        let set = &mut self.sets[set_idx];
        for way in 0..ROW_CACHE_SET_WAYS {
            if (set.valid_mask & (1u8 << way)) != 0
                && set.table_ids[way] == table_id
                && set.keys[way] == row_id
            {
                self.clock = self.clock.wrapping_add(1);
                set.lrus[way] = self.clock;
                return true;
            }
        }
        false
    }

    /// Insert or update `(table_id, row_id)` into its cache-line-aligned set using LRU replacement.
    pub fn insert(&mut self, table_id: u32, row_id: u64, src: &[u8]) {
        debug_assert_eq!(src.len(), self.row_bytes);
        let hash = row_cache_hash(table_id, row_id);
        let set_idx = fast_range_index(hash, self.sets.len());
        let set = &mut self.sets[set_idx];
        let mut target_way = None;
        for way in 0..ROW_CACHE_SET_WAYS {
            if (set.valid_mask & (1u8 << way)) != 0
                && set.table_ids[way] == table_id
                && set.keys[way] == row_id
            {
                target_way = Some(way);
                break;
            }
        }
        let way = match target_way {
            Some(w) => w,
            None => {
                let mut empty = None;
                for w in 0..ROW_CACHE_SET_WAYS {
                    if (set.valid_mask & (1u8 << w)) == 0 {
                        empty = Some(w);
                        break;
                    }
                }
                empty.unwrap_or_else(|| {
                    let mut victim = 0usize;
                    let mut oldest = u32::MAX;
                    for w in 0..ROW_CACHE_SET_WAYS {
                        let age = self.clock.wrapping_sub(set.lrus[w]);
                        if age >= oldest || w == 0 {
                            oldest = age;
                            victim = w;
                        }
                    }
                    victim
                })
            }
        };
        self.clock = self.clock.wrapping_add(1);
        set.keys[way] = row_id;
        set.table_ids[way] = table_id;
        set.lrus[way] = self.clock;
        set.valid_mask |= 1u8 << way;
        let slot = set_idx * ROW_CACHE_SET_WAYS + way;
        let off = slot * self.row_bytes;
        self.data[off..off + self.row_bytes].copy_from_slice(src);
    }
}

/// Inline stack capacity for hot decode gather scratch buffers (avoids heap allocations up to
/// 64 rows per table, covering single- and small-batch multi-head n-gram decode steps).
const SMALL_GATHER_INLINE_CAP: usize = 64;

/// Inline-backed scratch list that avoids heap allocations on small decode batches while spilling
/// cleanly to a pre-sized `Vec` for larger prefill chunks.
enum InlineOrVec<T: Copy, const N: usize> {
    Inline { buf: [T; N], len: usize },
    Heap(Vec<T>),
}

impl<T: Copy + Default, const N: usize> InlineOrVec<T, N> {
    #[inline]
    fn with_expected_capacity(cap: usize) -> Self {
        if cap <= N {
            Self::Inline {
                buf: [T::default(); N],
                len: 0,
            }
        } else {
            Self::Heap(Vec::with_capacity(cap))
        }
    }

    #[inline]
    fn push(&mut self, value: T) {
        match self {
            Self::Inline { buf, len } => {
                if *len < N {
                    buf[*len] = value;
                    *len += 1;
                } else {
                    let mut v = Vec::with_capacity(N * 2);
                    v.extend_from_slice(&buf[..*len]);
                    v.push(value);
                    *self = Self::Heap(v);
                }
            }
            Self::Heap(v) => v.push(value),
        }
    }

    #[inline]
    fn as_slice(&self) -> &[T] {
        match self {
            Self::Inline { buf, len } => &buf[..*len],
            Self::Heap(v) => v.as_slice(),
        }
    }

    #[inline]
    fn as_mut_slice(&mut self) -> &mut [T] {
        match self {
            Self::Inline { buf, len } => &mut buf[..*len],
            Self::Heap(v) => v.as_mut_slice(),
        }
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.as_slice().is_empty()
    }
}

/// Send+Sync destination slice writer for parallel disjoint-slot scatters.
///
/// Safety invariant: before dispatching any work, callers must prove that every
/// `(row_id, file_offset, dst_slot_idx)` entry has a pairwise-distinct `dst_slot_idx` and that
/// `(dst_slot_idx + 1) * elem_bytes <= len`.
#[derive(Clone, Copy)]
struct DisjointSlotWriter {
    base: *mut u8,
    len: usize,
}

// SAFETY: Each worker operates exclusively on its own disjoint subset of verified pairwise-distinct
// and in-bounds destination slots.
unsafe impl Send for DisjointSlotWriter {}
unsafe impl Sync for DisjointSlotWriter {}

impl DisjointSlotWriter {
    #[inline]
    fn from_slice(dst: &mut [u8]) -> Self {
        Self {
            base: dst.as_mut_ptr(),
            len: dst.len(),
        }
    }

    /// Return a mutable slice for `slot_idx` (`elem_bytes` wide).
    ///
    /// # Safety
    /// Caller must guarantee exclusive ownership of `slot_idx` among all concurrent workers and
    /// that `(slot_idx + 1) * elem_bytes <= self.len`.
    #[inline]
    unsafe fn slot_mut(&self, slot_idx: usize, elem_bytes: usize) -> &mut [u8] {
        let byte_off = slot_idx * elem_bytes;
        debug_assert!(byte_off + elem_bytes <= self.len);
        unsafe { std::slice::from_raw_parts_mut(self.base.add(byte_off), elem_bytes) }
    }
}

/// Execute `F_NOCACHE` `pread_exact` reads for a chunk of `(row_id, file_offset, dst_slot_idx)`.
///
/// For chunks of 2+ entries sorted by ascending file offset with `elem_bytes <= 16 KiB`,
/// consecutive misses whose byte span fits within [`COALESCE_WINDOW_BYTES`] are coalesced into
/// one `pread_exact` into a 16 KiB stack buffer and scattered into their destination slots.
///
/// # Safety
/// Every `slot_idx` in `chunk` must be exclusively owned by this call and satisfy
/// `(slot_idx + 1) * elem_bytes <= dst.len`.
unsafe fn read_miss_chunk(
    file: &DirectFile,
    chunk: &[(u64, u64, usize)],
    elem_bytes: usize,
    dst: DisjointSlotWriter,
) -> Result<(), ForgeError> {
    if chunk.is_empty() {
        return Ok(());
    }
    if chunk.len() == 1 || elem_bytes > COALESCE_WINDOW_BYTES {
        for &(_rid, off, slot) in chunk {
            // SAFETY: Caller guarantees exclusive ownership and bounds for `slot`.
            let dst_slice = unsafe { dst.slot_mut(slot, elem_bytes) };
            file.pread_exact(off, dst_slice)?;
        }
        return Ok(());
    }
    // SAFETY: Forwarded from caller's exclusive-slot and bounds contract.
    unsafe { read_miss_chunk_coalesced(file, chunk, elem_bytes, dst) }
}

#[inline(never)]
unsafe fn read_miss_chunk_coalesced(
    file: &DirectFile,
    chunk: &[(u64, u64, usize)],
    elem_bytes: usize,
    dst: DisjointSlotWriter,
) -> Result<(), ForgeError> {
    let mut stack_buf = [0u8; COALESCE_WINDOW_BYTES];
    let mut i = 0usize;
    while i < chunk.len() {
        let (_rid, start_off, first_slot) = chunk[i];
        let mut end_i = i + 1;
        let mut span_end = start_off + elem_bytes as u64;
        while end_i < chunk.len() {
            let next_off = chunk[end_i].1;
            if next_off < start_off {
                break;
            }
            let next_end = next_off + elem_bytes as u64;
            if next_end.saturating_sub(start_off) <= COALESCE_WINDOW_BYTES as u64 {
                if next_end > span_end {
                    span_end = next_end;
                }
                end_i += 1;
            } else {
                break;
            }
        }

        if end_i == i + 1 {
            // Single isolated miss: read directly into destination slot (zero extra copy).
            // SAFETY: Caller guarantees exclusive ownership and bounds for `first_slot`.
            let dst_slice = unsafe { dst.slot_mut(first_slot, elem_bytes) };
            file.pread_exact(start_off, dst_slice)?;
        } else {
            // Coalesced multi-miss read: one `pread_exact` into 16 KiB stack buffer.
            let read_len = (span_end - start_off) as usize;
            file.pread_exact(start_off, &mut stack_buf[..read_len])?;
            for &(_rid, off, slot) in &chunk[i..end_i] {
                let rel = (off - start_off) as usize;
                // SAFETY: Caller guarantees exclusive ownership and bounds for `slot`.
                let dst_slice = unsafe { dst.slot_mut(slot, elem_bytes) };
                dst_slice.copy_from_slice(&stack_buf[rel..rel + elem_bytes]);
            }
        }
        i = end_i;
    }
    Ok(())
}

struct BatchCompletion {
    remaining: AtomicUsize,
    state: Mutex<(bool, Option<ForgeError>)>,
    cvar: Condvar,
}

impl BatchCompletion {
    fn new(worker_jobs: usize) -> Self {
        Self {
            remaining: AtomicUsize::new(worker_jobs),
            state: Mutex::new((worker_jobs == 0, None)),
            cvar: Condvar::new(),
        }
    }

    fn record_error(&self, err: ForgeError) {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if guard.1.is_none() {
            guard.1 = Some(err);
        }
    }

    fn finish_one(&self) {
        if self.remaining.fetch_sub(1, Ordering::AcqRel) == 1 {
            let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            guard.0 = true;
            self.cvar.notify_one();
        }
    }

    fn wait(&self) {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        while !guard.0 {
            guard = self.cvar.wait(guard).unwrap_or_else(|e| e.into_inner());
        }
    }

    fn take_error(&self) -> Option<ForgeError> {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.1.take()
    }
}

/// Ensures every dispatched pool worker finishes before the caller's stack frame (holding
/// `BatchCompletion`, `unique_misses`, and `dst` borrow) can exit or unwind.
struct BatchWaitGuard<'a> {
    completion: &'a BatchCompletion,
    waited: bool,
}

impl<'a> BatchWaitGuard<'a> {
    fn new(completion: &'a BatchCompletion) -> Self {
        Self {
            completion,
            waited: false,
        }
    }

    fn wait_now(&mut self) {
        if !self.waited {
            self.completion.wait();
            self.waited = true;
        }
    }
}

impl Drop for BatchWaitGuard<'_> {
    fn drop(&mut self) {
        self.wait_now();
    }
}

#[derive(Clone, Copy)]
struct GatherChunkJob {
    file: *const DirectFile,
    chunk_ptr: *const (u64, u64, usize),
    chunk_len: usize,
    elem_bytes: usize,
    dst: DisjointSlotWriter,
    completion: *const BatchCompletion,
}

// SAFETY: `file` (`&DirectFile`) and `completion` (`&BatchCompletion`) are `Sync`,
// `chunk_ptr..chunk_ptr+chunk_len` is immutable and kept alive by `BatchWaitGuard` until
// completion, and `dst` writes only to verified disjoint in-bounds destination slots.
unsafe impl Send for GatherChunkJob {}

fn execute_gather_chunk_job(job: GatherChunkJob) {
    // SAFETY: Caller keeps `completion`, `file`, `chunk`, and `dst` alive until `finish_one()`
    // signals completion via `BatchCompletion::wait`.
    let completion = unsafe { &*job.completion };
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
        let file = &*job.file;
        let chunk = std::slice::from_raw_parts(job.chunk_ptr, job.chunk_len);
        read_miss_chunk(file, chunk, job.elem_bytes, job.dst)
    }));
    match res {
        Ok(Ok(())) => {}
        Ok(Err(e)) => completion.record_error(e),
        Err(_) => completion.record_error(ForgeError::Io(std::io::Error::other(
            "PLE gather worker panicked",
        ))),
    }
    completion.finish_one();
}

struct PoolQueue {
    jobs: VecDeque<GatherChunkJob>,
    shutdown: bool,
}

struct PoolShared {
    queue: Mutex<PoolQueue>,
    cvar: Condvar,
}

/// Persistent worker thread pool for high-QD `F_NOCACHE` `pread` streaming without per-step
/// OS thread-spawn overhead. Lazily initialized on the first multi-worker disk gather and
/// cleanly joined on `Drop`.
struct GatherWorkerPool {
    shared: Arc<PoolShared>,
    workers: Vec<thread::JoinHandle<()>>,
}

impl GatherWorkerPool {
    fn new(num_threads: usize) -> Self {
        let num_threads = num_threads.clamp(1, MAX_GATHER_POOL_THREADS);
        let shared = Arc::new(PoolShared {
            queue: Mutex::new(PoolQueue {
                jobs: VecDeque::with_capacity(num_threads * 2),
                shutdown: false,
            }),
            cvar: Condvar::new(),
        });
        let mut workers = Vec::with_capacity(num_threads);
        for idx in 0..num_threads {
            let shared_clone = Arc::clone(&shared);
            let Ok(handle) = thread::Builder::new()
                .name(format!("ple-io-{idx}"))
                .spawn(move || loop {
                    let job = {
                        let mut q = shared_clone
                            .queue
                            .lock()
                            .unwrap_or_else(|e| e.into_inner());
                        while q.jobs.is_empty() && !q.shutdown {
                            q = shared_clone
                                .cvar
                                .wait(q)
                                .unwrap_or_else(|e| e.into_inner());
                        }
                        if q.shutdown && q.jobs.is_empty() {
                            break;
                        }
                        q.jobs.pop_front()
                    };
                    if let Some(job) = job {
                        execute_gather_chunk_job(job);
                    }
                })
            else {
                break;
            };
            workers.push(handle);
        }
        Self { shared, workers }
    }

    fn dispatch_batch(&self, jobs: &[GatherChunkJob]) {
        if jobs.is_empty() {
            return;
        }
        let mut q = self.shared.queue.lock().unwrap_or_else(|e| e.into_inner());
        q.jobs.extend(jobs.iter().copied());
        if jobs.len() == 1 {
            self.shared.cvar.notify_one();
        } else {
            self.shared.cvar.notify_all();
        }
    }
}

impl Drop for GatherWorkerPool {
    fn drop(&mut self) {
        {
            let mut q = self.shared.queue.lock().unwrap_or_else(|e| e.into_inner());
            q.shutdown = true;
            self.shared.cvar.notify_all();
        }
        for h in self.workers.drain(..) {
            let _ = h.join();
        }
    }
}

/// Shared, thread-safe (`Sync`) table storage backing [`EmbeddingTableStore`] so multiple tables
/// can be indexed, gathered, and asynchronously prefetched concurrently via `&self` / `Arc<Self>`
/// without blocking disk I/O behind locks.
pub struct StoreTables {
    shards: HashMap<u32, EmbeddingTableShard>,
    row_caches: HashMap<u32, Mutex<RowCache>>,
    ram_tables: HashMap<u32, Vec<u8>>,
    resident_scales: HashMap<u32, Vec<u8>>,
    canonical_luts: HashMap<u32, Vec<i32>>,
    disk_reads: AtomicU64,
    worker_threads: usize,
    worker_pool: OnceLock<GatherWorkerPool>,
}

impl StoreTables {
    /// Returns `true` if at least one opened table has an active [`RowCache`].
    #[inline]
    pub fn has_row_cache(&self) -> bool {
        !self.row_caches.is_empty()
    }

    /// Returns `true` if `table_id` has an active [`RowCache`].
    #[inline]
    pub fn has_row_cache_for(&self, table_id: u32) -> bool {
        self.row_caches.contains_key(&table_id)
    }

    /// Total number of unique row reads issued to disk across gathers and prefetches.
    #[inline]
    pub fn disk_reads(&self) -> u64 {
        self.disk_reads.load(Ordering::Relaxed)
    }

    fn get_or_init_worker_pool(&self) -> &GatherWorkerPool {
        self.worker_pool.get_or_init(|| {
            let num_tables = self.shards.len().max(1);
            let per_table_helpers = self.worker_threads.saturating_sub(1).max(1);
            let pool_threads = num_tables
                .saturating_mul(per_table_helpers)
                .clamp(per_table_helpers, MAX_GATHER_POOL_THREADS);
            GatherWorkerPool::new(pool_threads)
        })
    }

    /// Read unique `(row_id, file_offset, dst_slot_idx)` entries (strictly ascending
    /// `dst_slot_idx` on entry) directly into their disjoint destination slots in `dst` via
    /// `F_NOCACHE` `pread(2)`.
    ///
    /// - `0` entries: no-op.
    /// - `1` entry: inline `pread_exact` (zero pool wake / thread spawn).
    /// - Contiguous file offsets and destination slots: single coalesced `pread_exact`.
    /// - Multi-row batches (`len > n_workers`): sorted in-place by ascending file offset (LBA
    ///   order) for flash-channel locality and 16 KiB adjacent-page coalescing.
    /// - `worker_threads <= 1`: inline coalesced loop (zero background threads ever spawned).
    /// - `worker_threads >= 2`: calling thread runs chunk 0 while `n_workers - 1` persistent
    ///   worker-pool threads execute concurrent `pread_exact` chunks with zero thread creation.
    fn parallel_direct_read_miss_slots(
        &self,
        file: &DirectFile,
        unique_misses: &mut [(u64, u64, usize)],
        elem_bytes: usize,
        dst: &mut [u8],
    ) -> Result<(), ForgeError> {
        if unique_misses.is_empty() {
            return Ok(());
        }
        if unique_misses.len() == 1 {
            let (_rid, off, slot) = unique_misses[0];
            let dst_off = slot * elem_bytes;
            file.pread_exact(off, &mut dst[dst_off..dst_off + elem_bytes])?;
            return Ok(());
        }

        // Single pass before sorting: prove strictly ascending (hence pairwise-distinct) and
        // in-bounds destination slots, and detect contiguous file/slot fast paths.
        let mut is_contiguous = true;
        for w in unique_misses.windows(2) {
            assert!(
                w[1].2 > w[0].2,
                "PLE unique_misses must have strictly increasing dst slot indices"
            );
            if w[1].1 != w[0].1 + elem_bytes as u64 || w[1].2 != w[0].2 + 1 {
                is_contiguous = false;
            }
        }
        let last_end = unique_misses
            .last()
            .unwrap()
            .2
            .checked_add(1)
            .and_then(|n| n.checked_mul(elem_bytes))
            .expect("PLE destination slot byte offset overflow");
        assert!(
            last_end <= dst.len(),
            "PLE destination slot range ({last_end} B) exceeds dst capacity ({} B)",
            dst.len()
        );

        if is_contiguous {
            let start_byte = unique_misses[0].2 * elem_bytes;
            let total_bytes = unique_misses.len() * elem_bytes;
            file.pread_exact(
                unique_misses[0].1,
                &mut dst[start_byte..start_byte + total_bytes],
            )?;
            return Ok(());
        }

        let n_workers = self.worker_threads.min(unique_misses.len());

        // Sort in-place by ascending file offset whenever any worker will issue >= 2 reads
        // (covers all prefill batches >= 32 and multi-row single-worker batches).
        if unique_misses.len() > n_workers {
            unique_misses.sort_unstable_by_key(|m| m.1);
        }

        let writer = DisjointSlotWriter::from_slice(dst);

        if n_workers <= 1 {
            // SAFETY: `unique_misses` slots were verified pairwise-distinct and in-bounds above.
            return unsafe { read_miss_chunk(file, unique_misses, elem_bytes, writer) };
        }

        let pool = self.get_or_init_worker_pool();
        if pool.workers.is_empty() {
            // SAFETY: `unique_misses` slots were verified pairwise-distinct and in-bounds above.
            return unsafe { read_miss_chunk(file, unique_misses, elem_bytes, writer) };
        }

        let base = unique_misses.len() / n_workers;
        let rem = unique_misses.len() % n_workers;
        let first_end = base + usize::from(0 < rem);
        let first_chunk = &unique_misses[..first_end];

        // Stack-allocated job array (n_workers <= 16 -> at most 15 helper jobs, zero heap alloc).
        let mut jobs_buf = [GatherChunkJob {
            file: std::ptr::null(),
            chunk_ptr: std::ptr::null(),
            chunk_len: 0,
            elem_bytes: 0,
            dst: writer,
            completion: std::ptr::null(),
        }; 16];
        let job_count = n_workers - 1;
        debug_assert!(job_count <= jobs_buf.len());

        let completion = BatchCompletion::new(job_count);
        let completion_ptr: *const BatchCompletion = &completion;

        let mut cursor = first_end;
        for (slot_idx, job_slot) in jobs_buf[..job_count].iter_mut().enumerate() {
            let chunk_idx = slot_idx + 1;
            let chunk_len = base + usize::from(chunk_idx < rem);
            let chunk = &unique_misses[cursor..cursor + chunk_len];
            *job_slot = GatherChunkJob {
                file: file as *const DirectFile,
                chunk_ptr: chunk.as_ptr(),
                chunk_len: chunk.len(),
                elem_bytes,
                dst: writer,
                completion: completion_ptr,
            };
            cursor += chunk_len;
        }
        debug_assert_eq!(cursor, unique_misses.len());

        let mut guard = BatchWaitGuard::new(&completion);
        pool.dispatch_batch(&jobs_buf[..job_count]);

        // Execute chunk 0 on the calling thread while persistent pool workers are in-flight.
        // SAFETY: `first_chunk` is disjoint from every dispatched worker chunk, and every slot
        // was verified pairwise-distinct and in-bounds above.
        let local_res = unsafe { read_miss_chunk(file, first_chunk, elem_bytes, writer) };

        guard.wait_now();

        if let Err(e) = local_res {
            return Err(e);
        }
        if let Some(e) = completion.take_error() {
            return Err(e);
        }
        Ok(())
    }
    pub fn row_ids_per_token(&self, table_id: u32) -> Result<usize, ForgeError> {
        let shard = self.shards.get(&table_id).ok_or_else(|| {
            ForgeError::Contract(format!("unknown PLE embedding table id {table_id}"))
        })?;
        let desc = &shard.desc;
        if desc.ngram_max_order <= 1 && desc.head_vocab_sizes.is_empty() {
            return Ok(1);
        }
        let max_order = desc.ngram_max_order as usize;
        if max_order < 2
            || desc.hash_multipliers.len() < max_order
            || desc.head_vocab_sizes.is_empty()
            || desc.head_vocab_sizes.len() != desc.head_offsets.len()
        {
            return Err(ForgeError::Contract(format!(
                "invalid n-gram metadata on embedding table `{}` (order={}, mults={}, heads={})",
                desc.name,
                desc.ngram_max_order,
                desc.hash_multipliers.len(),
                desc.head_vocab_sizes.len()
            )));
        }
        let num_orders = max_order - 1;
        let total_heads = desc.head_vocab_sizes.len();
        if total_heads % num_orders != 0 {
            return Err(ForgeError::Contract(format!(
                "embedding table `{}` head count {total_heads} not divisible by (ngram_max_order - 1) = {num_orders}",
                desc.name
            )));
        }
        Ok(total_heads)
    }

    fn gather_row_bytes(&self, table_id: u32, is_scales: bool) -> Result<usize, ForgeError> {
        let shard = self.shards.get(&table_id).ok_or_else(|| {
            ForgeError::Contract(format!("unknown PLE embedding table id {table_id}"))
        })?;
        if is_scales {
            if shard.scale_row_bytes == 0 {
                return Err(ForgeError::Contract(format!(
                    "embedding table `{}` has scale_row_bytes == 0",
                    shard.desc.name
                )));
            }
            Ok(shard.scale_row_bytes)
        } else {
            Ok(shard.row_bytes)
        }
    }

    pub fn compute_row_ids_into_slice(
        &self,
        table_id: u32,
        tokens: &[u32],
        trailing_prefix: &[u32],
        pad_token_id: u32,
        masked_token_ids: &[u32],
        dst: &mut [u64],
    ) -> Result<usize, ForgeError> {
        let shard = self.shards.get(&table_id).ok_or_else(|| {
            ForgeError::Contract(format!("unknown PLE embedding table id {table_id}"))
        })?;
        let desc = &shard.desc;
        let lut = self.canonical_luts.get(&table_id).map(Vec::as_slice);
        let has_masked = !masked_token_ids.is_empty();

        let canonicalize = |tok: u32, fallback: u64| -> u64 {
            match lut {
                Some(table) => table
                    .get(tok as usize)
                    .copied()
                    .map(|v| v.max(0) as u64)
                    .unwrap_or(fallback),
                None => u64::from(tok),
            }
        };

        let pad_canon = canonicalize(pad_token_id, 0);

        if desc.ngram_max_order <= 1 && desc.head_vocab_sizes.is_empty() {
            let needed = tokens.len();
            if dst.len() < needed {
                return Err(ForgeError::Capacity(format!(
                    "row_id output slice ({}) smaller than required ({needed})",
                    dst.len()
                )));
            }
            for (i, &tok) in tokens.iter().enumerate() {
                if has_masked && masked_token_ids.contains(&tok) {
                    dst[i] = 0;
                } else {
                    let rid = canonicalize(tok, pad_canon);
                    if rid >= desc.rows {
                        return Err(ForgeError::InvalidRequest(format!(
                            "unigram row_id {rid} (from token {tok}) out of bounds for table `{}` (rows={})",
                            desc.name, desc.rows
                        )));
                    }
                    dst[i] = rid;
                }
            }
            return Ok(needed);
        }

        let total_heads = self.row_ids_per_token(table_id)?;
        let needed = tokens
            .len()
            .checked_mul(total_heads)
            .ok_or_else(|| ForgeError::Capacity("n-gram row_id count overflow".to_string()))?;
        if dst.len() < needed {
            return Err(ForgeError::Capacity(format!(
                "row_id output slice ({}) smaller than required ({needed})",
                dst.len()
            )));
        }
        if needed == 0 {
            return Ok(0);
        }

        let max_order = desc.ngram_max_order as usize;
        let num_orders = max_order - 1;
        let heads_per_order = total_heads / num_orders;
        let keep_prefix = trailing_prefix.len().min(max_order - 1);
        let prefix_tail = &trailing_prefix[trailing_prefix.len() - keep_prefix..];

        let mut cursor = 0usize;
        for (t, &raw_tok) in tokens.iter().enumerate() {
            if has_masked && masked_token_ids.contains(&raw_tok) {
                dst[cursor..cursor + total_heads].copy_from_slice(&desc.head_offsets);
                cursor += total_heads;
                continue;
            }
            let pos = prefix_tail.len() + t;
            let token_at_lag = |lag: usize| -> u64 {
                if pos < lag {
                    pad_canon
                } else {
                    let idx = pos - lag;
                    let raw = if idx < prefix_tail.len() {
                        prefix_tail[idx]
                    } else {
                        tokens[idx - prefix_tail.len()]
                    };
                    canonicalize(raw, pad_canon)
                }
            };

            let mut h = token_at_lag(0).wrapping_mul(desc.hash_multipliers[0]);
            for order_idx in 0..num_orders {
                let lag = order_idx + 1;
                h ^= token_at_lag(lag).wrapping_mul(desc.hash_multipliers[lag]);
                let head_base = order_idx * heads_per_order;
                for k in 0..heads_per_order {
                    let hi = head_base + k;
                    let vocab = desc.head_vocab_sizes[hi];
                    let offset = desc.head_offsets[hi];
                    dst[cursor] = (h % vocab) + offset;
                    cursor += 1;
                }
            }
        }
        Ok(needed)
    }

    /// Asynchronously or synchronously warm `RowCache` for `table_id` with `row_ids`, returning
    /// the number of unique rows newly read from NVMe and inserted into `RowCache`.
    ///
    /// - Returns `Ok(0)` immediately with zero I/O or allocation when `table_id` has no `RowCache`
    ///   (e.g. `cache_size_bytes == 0` or `EmbeddingTableStorage::Ram`) or when `row_ids` is empty.
    /// - Phase 1: probe `RowCache` (`contains_and_touch`), dedup unique misses, and cap strictly
    ///   to `RowCache::capacity_rows()` so prefetching never thrashes itself.
    /// - Phase 2: lock-free LBA-sorted coalesced parallel `F_NOCACHE` `pread` via
    ///   [`GatherWorkerPool`] into a bounded temporary buffer (`<= MAX_PREFETCH_BATCH_BYTES`).
    /// - Phase 3a: insert unique rows into `RowCache` (no destination slice or duplicate scatter).
    pub fn prefetch_rows(&self, table_id: u32, row_ids: &[u64]) -> Result<usize, ForgeError> {
        let shard = self.shards.get(&table_id).ok_or_else(|| {
            ForgeError::Contract(format!("unknown PLE embedding table id {table_id}"))
        })?;
        let Some(rc_mutex) = self.row_caches.get(&table_id) else {
            return Ok(0);
        };
        if row_ids.is_empty() {
            return Ok(0);
        }

        for &rid in row_ids {
            let _ = shard.row_offset(rid)?;
        }

        let row_bytes = shard.row_bytes;
        let mut unique_misses: Vec<(u64, u64, usize)> = Vec::new();

        // Phase 1: probe RowCache without copying bytes, dedup unique misses, and cap to capacity.
        {
            let mut rc = rc_mutex.lock().unwrap_or_else(|e| e.into_inner());
            let max_prefetch_rows = rc.capacity_rows();
            if max_prefetch_rows == 0 {
                return Ok(0);
            }
            let cap_hint = row_ids.len().min(max_prefetch_rows);
            let use_hash_dedup = row_ids.len() > SMALL_GATHER_INLINE_CAP;
            let mut seen: HashMap<u64, ()> = if use_hash_dedup {
                HashMap::with_capacity(cap_hint)
            } else {
                HashMap::new()
            };
            unique_misses.reserve(cap_hint);

            for &rid in row_ids {
                if rc.contains_and_touch(table_id, rid) {
                    continue;
                }
                let already_queued = if use_hash_dedup {
                    seen.insert(rid, ()).is_some()
                } else {
                    unique_misses.iter().any(|&(u_rid, _, _)| u_rid == rid)
                };
                if !already_queued {
                    let slot_idx = unique_misses.len();
                    let off = shard.data_offset + rid * (row_bytes as u64);
                    unique_misses.push((rid, off, slot_idx));
                    if unique_misses.len() >= max_prefetch_rows {
                        break;
                    }
                }
            }
        }

        if unique_misses.is_empty() {
            return Ok(0);
        }

        // Phase 2 + 3a: lock-free LBA-sorted coalesced parallel F_NOCACHE pread into a bounded
        // temporary buffer, then brief lock to insert unique rows into RowCache.
        let max_batch_rows = (MAX_PREFETCH_BATCH_BYTES / row_bytes).max(1);
        let batch_rows = unique_misses.len().min(max_batch_rows);
        let mut temp_buf = vec![0u8; batch_rows * row_bytes];
        let mut total_cached = 0usize;

        for chunk in unique_misses.chunks_mut(max_batch_rows) {
            for (local_slot, entry) in chunk.iter_mut().enumerate() {
                entry.2 = local_slot;
            }
            let buf_slice = &mut temp_buf[..chunk.len() * row_bytes];
            self.parallel_direct_read_miss_slots(&shard.file, chunk, row_bytes, buf_slice)?;
            self.disk_reads
                .fetch_add(chunk.len() as u64, Ordering::Relaxed);

            {
                let mut rc = rc_mutex.lock().unwrap_or_else(|e| e.into_inner());
                for &(rid, _off, local_slot) in chunk.iter() {
                    let src_off = local_slot * row_bytes;
                    rc.insert(table_id, rid, &buf_slice[src_off..src_off + row_bytes]);
                }
            }
            total_cached += chunk.len();
        }

        Ok(total_cached)
    }

    fn gather_rows_into(
        &self,
        table_id: u32,
        row_ids: &[u64],
        dst: &mut [u8],
    ) -> Result<usize, ForgeError> {
        let shard = self.shards.get(&table_id).ok_or_else(|| {
            ForgeError::Contract(format!("unknown PLE embedding table id {table_id}"))
        })?;
        let row_bytes = shard.row_bytes;
        let total_bytes = row_ids
            .len()
            .checked_mul(row_bytes)
            .ok_or_else(|| ForgeError::Capacity("PLE gather byte count overflow".to_string()))?;
        if total_bytes > dst.len() {
            return Err(ForgeError::Capacity(format!(
                "PLE gather requires {total_bytes} B > destination capacity {} B",
                dst.len()
            )));
        }
        if row_ids.is_empty() {
            return Ok(0);
        }

        // Validate every row_id upfront before issuing any memory copy or I/O.
        for &rid in row_ids {
            let _ = shard.row_offset(rid)?;
        }

        let dst = &mut dst[..total_bytes];

        // Fast path 1: full RAM-resident table (`EmbeddingTableStorage::Ram`).
        if let Some(ram) = self.ram_tables.get(&table_id) {
            for (idx, &rid) in row_ids.iter().enumerate() {
                let src_off = (rid as usize) * row_bytes;
                let dst_off = idx * row_bytes;
                dst[dst_off..dst_off + row_bytes]
                    .copy_from_slice(&ram[src_off..src_off + row_bytes]);
            }
            return Ok(total_bytes);
        }

        // Fast path 2: 3-phase parallel deduped `RowCache` gather.
        // Locks `Mutex<RowCache>` strictly during Phase 1 (probe) and Phase 3a (insert),
        // NEVER during Phase 2 (`F_NOCACHE` disk `pread`s) or Phase 3b (duplicate scatter).
        if let Some(rc_mutex) = self.row_caches.get(&table_id) {
            let mut unique_misses =
                InlineOrVec::<(u64, u64, usize), SMALL_GATHER_INLINE_CAP>::with_expected_capacity(
                    row_ids.len(),
                );
            let mut dup_scatter =
                InlineOrVec::<(usize, usize), SMALL_GATHER_INLINE_CAP>::with_expected_capacity(
                    row_ids.len(),
                );
            let use_hash_dedup = row_ids.len() > SMALL_GATHER_INLINE_CAP;
            let mut miss_dedup: HashMap<u64, usize> = if use_hash_dedup {
                HashMap::with_capacity(row_ids.len())
            } else {
                HashMap::new()
            };

            // Phase 1: probe RowCache into `dst` and dedup in-batch misses.
            {
                let mut rc = rc_mutex.lock().unwrap_or_else(|e| e.into_inner());
                for (idx, &rid) in row_ids.iter().enumerate() {
                    let slot = &mut dst[idx * row_bytes..(idx + 1) * row_bytes];
                    if !rc.get(table_id, rid, slot) {
                        let dup_first_slot = if use_hash_dedup {
                            miss_dedup.get(&rid).copied()
                        } else {
                            unique_misses
                                .as_slice()
                                .iter()
                                .find(|&&(u_rid, _, _)| u_rid == rid)
                                .map(|&(_, _, first_slot)| first_slot)
                        };
                        if let Some(first_slot) = dup_first_slot {
                            dup_scatter.push((idx, first_slot));
                        } else {
                            let off = shard.data_offset + rid * (row_bytes as u64);
                            if use_hash_dedup {
                                miss_dedup.insert(rid, idx);
                            }
                            unique_misses.push((rid, off, idx));
                        }
                    }
                }
            }

            // Phase 2: lock-free parallel F_NOCACHE pread directly into first-occurrence dst slots.
            if !unique_misses.is_empty() {
                let unique_slice = unique_misses.as_mut_slice();
                self.parallel_direct_read_miss_slots(&shard.file, unique_slice, row_bytes, dst)?;
                self.disk_reads
                    .fetch_add(unique_slice.len() as u64, Ordering::Relaxed);

                // Phase 3a: lock briefly to insert fetched unique rows into RowCache.
                {
                    let mut rc = rc_mutex.lock().unwrap_or_else(|e| e.into_inner());
                    for &(rid, _off, first_slot_idx) in unique_slice.iter() {
                        let src_off = first_slot_idx * row_bytes;
                        rc.insert(table_id, rid, &dst[src_off..src_off + row_bytes]);
                    }
                }

                // Phase 3b: lock-free scatter from first-occurrence slots to duplicate slots.
                for &(dst_slot_idx, src_slot_idx) in dup_scatter.as_slice() {
                    let src_off = src_slot_idx * row_bytes;
                    let dst_off = dst_slot_idx * row_bytes;
                    dst.copy_within(src_off..src_off + row_bytes, dst_off);
                }
            }
            return Ok(total_bytes);
        }

        // Fast path 3: no RowCache; single coalesced `pread_exact` for strictly contiguous runs.
        let is_contiguous = row_ids.windows(2).all(|w| w[1] == w[0] + 1);
        if is_contiguous {
            let start_off = shard.data_offset + row_ids[0] * (row_bytes as u64);
            shard.file.pread_exact(start_off, dst)?;
            self.disk_reads
                .fetch_add(row_ids.len() as u64, Ordering::Relaxed);
            return Ok(total_bytes);
        }

        // Non-contiguous without RowCache: dedup in-batch rows, read unique rows directly into
        // their first-occurrence slots, then scatter duplicates.
        let mut unique_misses =
            InlineOrVec::<(u64, u64, usize), SMALL_GATHER_INLINE_CAP>::with_expected_capacity(
                row_ids.len(),
            );
        let mut dup_scatter =
            InlineOrVec::<(usize, usize), SMALL_GATHER_INLINE_CAP>::with_expected_capacity(
                row_ids.len(),
            );
        let use_hash_dedup = row_ids.len() > SMALL_GATHER_INLINE_CAP;
        let mut miss_dedup: HashMap<u64, usize> = if use_hash_dedup {
            HashMap::with_capacity(row_ids.len())
        } else {
            HashMap::new()
        };

        for (idx, &rid) in row_ids.iter().enumerate() {
            let dup_first_slot = if use_hash_dedup {
                miss_dedup.get(&rid).copied()
            } else {
                unique_misses
                    .as_slice()
                    .iter()
                    .find(|&&(u_rid, _, _)| u_rid == rid)
                    .map(|&(_, _, first_slot)| first_slot)
            };
            if let Some(first_slot) = dup_first_slot {
                dup_scatter.push((idx, first_slot));
            } else {
                let off = shard.data_offset + rid * (row_bytes as u64);
                if use_hash_dedup {
                    miss_dedup.insert(rid, idx);
                }
                unique_misses.push((rid, off, idx));
            }
        }

        let unique_slice = unique_misses.as_mut_slice();
        self.parallel_direct_read_miss_slots(&shard.file, unique_slice, row_bytes, dst)?;
        self.disk_reads
            .fetch_add(unique_slice.len() as u64, Ordering::Relaxed);

        for &(dst_slot_idx, src_slot_idx) in dup_scatter.as_slice() {
            let src_off = src_slot_idx * row_bytes;
            let dst_off = dst_slot_idx * row_bytes;
            dst.copy_within(src_off..src_off + row_bytes, dst_off);
        }

        Ok(total_bytes)
    }

    fn gather_scales_into(
        &self,
        table_id: u32,
        row_ids: &[u64],
        dst: &mut [u8],
    ) -> Result<usize, ForgeError> {
        let shard = self.shards.get(&table_id).ok_or_else(|| {
            ForgeError::Contract(format!("unknown PLE embedding table id {table_id}"))
        })?;
        let scale_bytes = shard.scale_row_bytes;
        if scale_bytes == 0 {
            return Err(ForgeError::Contract(format!(
                "embedding table `{}` has scale_row_bytes == 0",
                shard.desc.name
            )));
        }
        let row_bytes = shard.row_bytes;
        let data_part = row_bytes - scale_bytes;
        let total_bytes = row_ids
            .len()
            .checked_mul(scale_bytes)
            .ok_or_else(|| ForgeError::Capacity("PLE scale gather overflow".to_string()))?;
        if total_bytes > dst.len() {
            return Err(ForgeError::Capacity(format!(
                "PLE scale gather requires {total_bytes} B > destination capacity {} B",
                dst.len()
            )));
        }
        if row_ids.is_empty() {
            return Ok(0);
        }

        for &rid in row_ids {
            let _ = shard.scale_offset(rid)?;
        }

        let dst = &mut dst[..total_bytes];

        if let Some(scales) = self.resident_scales.get(&table_id) {
            for (idx, &rid) in row_ids.iter().enumerate() {
                let src_off = (rid as usize) * scale_bytes;
                let dst_off = idx * scale_bytes;
                dst[dst_off..dst_off + scale_bytes]
                    .copy_from_slice(&scales[src_off..src_off + scale_bytes]);
            }
            return Ok(total_bytes);
        }

        if let Some(ram) = self.ram_tables.get(&table_id) {
            for (idx, &rid) in row_ids.iter().enumerate() {
                let src_off = (rid as usize) * row_bytes + data_part;
                let dst_off = idx * scale_bytes;
                dst[dst_off..dst_off + scale_bytes]
                    .copy_from_slice(&ram[src_off..src_off + scale_bytes]);
            }
            return Ok(total_bytes);
        }

        // Disk fallback: deduped parallel direct reads of trailing scale slices directly into dst.
        let mut unique_misses =
            InlineOrVec::<(u64, u64, usize), SMALL_GATHER_INLINE_CAP>::with_expected_capacity(
                row_ids.len(),
            );
        let mut dup_scatter =
            InlineOrVec::<(usize, usize), SMALL_GATHER_INLINE_CAP>::with_expected_capacity(
                row_ids.len(),
            );
        let use_hash_dedup = row_ids.len() > SMALL_GATHER_INLINE_CAP;
        let mut miss_dedup: HashMap<u64, usize> = if use_hash_dedup {
            HashMap::with_capacity(row_ids.len())
        } else {
            HashMap::new()
        };

        for (idx, &rid) in row_ids.iter().enumerate() {
            let dup_first_slot = if use_hash_dedup {
                miss_dedup.get(&rid).copied()
            } else {
                unique_misses
                    .as_slice()
                    .iter()
                    .find(|&&(u_rid, _, _)| u_rid == rid)
                    .map(|&(_, _, first_slot)| first_slot)
            };
            if let Some(first_slot) = dup_first_slot {
                dup_scatter.push((idx, first_slot));
            } else {
                let off = shard.data_offset + rid * (row_bytes as u64) + data_part as u64;
                if use_hash_dedup {
                    miss_dedup.insert(rid, idx);
                }
                unique_misses.push((rid, off, idx));
            }
        }

        let unique_slice = unique_misses.as_mut_slice();
        self.parallel_direct_read_miss_slots(&shard.file, unique_slice, scale_bytes, dst)?;
        self.disk_reads
            .fetch_add(unique_slice.len() as u64, Ordering::Relaxed);

        for &(dst_slot_idx, src_slot_idx) in dup_scatter.as_slice() {
            let src_off = src_slot_idx * scale_bytes;
            let dst_off = dst_slot_idx * scale_bytes;
            dst.copy_within(src_off..src_off + scale_bytes, dst_off);
        }
        Ok(total_bytes)
    }
}

/// Zero-UMA-growth `F_NOCACHE` NVMe embedding table store with bounded pre-allocated staging
/// (`<= 8 MiB`), parallel deduped 3-phase [`RowCache`], optional `resident_scales`, optional
/// `EmbeddingTableStorage::Ram` residency, and recipe-free host n-gram row indexing.
pub struct EmbeddingTableStore {
    tables: Arc<StoreTables>,
    staging: Vec<u8>,
    runtime_config: EmbeddingTableRuntimeConfig,
}

impl EmbeddingTableStore {
    /// Open all declared `ServingContract.embedding_tables` sidecar shards under `shard_dir`.
    ///
    /// Resolves `desc.shard_filename` (under `shard_dir` or `shard_dir/embeddings/`), then
    /// `{name}.ple`, `embeddings/{name}.ple`, `{name}.safetensors`, `embeddings/{name}.safetensors`,
    /// `table_{id}.ple`, `embeddings/table_{id}.ple`, `table_{id}.safetensors`, and
    /// `embeddings/table_{id}.safetensors`.
    pub fn open_from_dir(
        tables: &[EmbeddingTableDesc],
        shard_dir: impl AsRef<Path>,
        staging_bytes: usize,
        verify_checksum: bool,
    ) -> Result<Self, ForgeError> {
        let dir = shard_dir.as_ref();
        let emb_dir = dir.join("embeddings");
        let mut entries = Vec::with_capacity(tables.len());
        for desc in tables {
            let mut candidates: Vec<PathBuf> = Vec::with_capacity(10);
            if !desc.shard_filename.is_empty() {
                if !is_safe_relative_filename(&desc.shard_filename) {
                    return Err(ForgeError::Contract(format!(
                        "unsafe shard_filename `{}` for embedding table `{}`",
                        desc.shard_filename, desc.name
                    )));
                }
                candidates.push(dir.join(&desc.shard_filename));
                candidates.push(emb_dir.join(&desc.shard_filename));
            }
            candidates.push(dir.join(format!("{}.ple", desc.name)));
            candidates.push(emb_dir.join(format!("{}.ple", desc.name)));
            candidates.push(dir.join(format!("{}.safetensors", desc.name)));
            candidates.push(emb_dir.join(format!("{}.safetensors", desc.name)));
            candidates.push(dir.join(format!("table_{}.ple", desc.id)));
            candidates.push(emb_dir.join(format!("table_{}.ple", desc.id)));
            candidates.push(dir.join(format!("table_{}.safetensors", desc.id)));
            candidates.push(emb_dir.join(format!("table_{}.safetensors", desc.id)));

            let found = candidates
                .into_iter()
                .find(|p| p.is_file())
                .ok_or_else(|| {
                    ForgeError::Contract(format!(
                        "missing SSD PLE shard for table `{}` (id={}) in `{}`",
                        desc.name,
                        desc.id,
                        dir.display()
                    ))
                })?;
            entries.push((desc.clone(), found));
        }
        Self::open_explicit(entries, staging_bytes, verify_checksum)
    }

    /// Open explicit `(EmbeddingTableDesc, PathBuf)` pairs into a bounded staging store.
    pub fn open_explicit(
        entries: Vec<(EmbeddingTableDesc, PathBuf)>,
        staging_bytes: usize,
        verify_checksum: bool,
    ) -> Result<Self, ForgeError> {
        if staging_bytes == 0 || staging_bytes > MAX_PLE_STAGING_BYTES {
            return Err(ForgeError::Capacity(format!(
                "PLE staging buffer size {staging_bytes} must be in 1..={MAX_PLE_STAGING_BYTES}"
            )));
        }
        let mut shards = HashMap::with_capacity(entries.len());
        for (desc, path) in entries {
            let id = desc.id;
            if shards.contains_key(&id) {
                return Err(ForgeError::Contract(format!(
                    "duplicate PLE embedding table id {id}"
                )));
            }
            let shard = EmbeddingTableShard::open(desc, path, verify_checksum)?;
            shards.insert(id, shard);
        }
        Ok(Self {
            tables: Arc::new(StoreTables {
                shards,
                row_caches: HashMap::new(),
                ram_tables: HashMap::new(),
                resident_scales: HashMap::new(),
                canonical_luts: HashMap::new(),
                disk_reads: AtomicU64::new(0),
                worker_threads: DEFAULT_PLE_WORKERS,
                worker_pool: OnceLock::new(),
            }),
            staging: vec![0u8; staging_bytes],
            runtime_config: EmbeddingTableRuntimeConfig::default(),
        })
    }

    pub fn with_worker_threads(mut self, threads: usize) -> Self {
        let clamped = threads.clamp(1, 16);
        let tables = Arc::get_mut(&mut self.tables)
            .expect("EmbeddingTableStore tables cannot be mutated while shared");
        if tables.worker_threads != clamped {
            tables.worker_threads = clamped;
            tables.worker_pool = OnceLock::new();
        }
        self.runtime_config.worker_threads = clamped;
        self
    }

    /// Apply validated [`EmbeddingTableRuntimeConfig`] (storage mode, row cache budget,
    /// resident-scales toggle, and worker count).
    pub fn with_runtime_config(
        mut self,
        cfg: EmbeddingTableRuntimeConfig,
    ) -> Result<Self, ForgeError> {
        cfg.validate()?;
        let tables = Arc::get_mut(&mut self.tables).ok_or_else(|| {
            ForgeError::Contract(
                "cannot reconfigure EmbeddingTableStore while shared table handles exist"
                    .to_string(),
            )
        })?;
        if tables.worker_threads != cfg.worker_threads
            || cfg.storage == EmbeddingTableStorage::Ram
        {
            tables.worker_pool = OnceLock::new();
        }
        tables.worker_threads = cfg.worker_threads;
        self.runtime_config = cfg;
        tables.row_caches.clear();
        tables.ram_tables.clear();
        tables.resident_scales.clear();

        if tables.shards.is_empty() {
            return Ok(self);
        }

        match cfg.storage {
            EmbeddingTableStorage::Ram => {
                // Load entire table payloads into host RAM via F_NOCACHE pread.
                for (&id, shard) in &tables.shards {
                    let payload_bytes = usize::try_from(shard.payload_bytes()?).map_err(|_| {
                        ForgeError::Capacity(format!(
                            "table `{}` exceeds host addressable RAM",
                            shard.desc.name
                        ))
                    })?;
                    let mut buf = vec![0u8; payload_bytes];
                    if payload_bytes > 0 {
                        shard.file.pread_exact(shard.data_offset, &mut buf)?;
                    }
                    tables.ram_tables.insert(id, buf);
                }
            }
            EmbeddingTableStorage::Disk => {
                if cfg.cache_size_bytes > 0 {
                    let per_table_budget =
                        (cfg.cache_size_bytes as usize) / tables.shards.len();
                    for (&id, shard) in &tables.shards {
                        let table_bytes =
                            (shard.desc.rows as usize).saturating_mul(shard.row_bytes);
                        let budget = per_table_budget.min(table_bytes);
                        if let Some(rc) = RowCache::new(budget, shard.row_bytes) {
                            tables.row_caches.insert(id, Mutex::new(rc));
                        }
                    }
                }
                if cfg.resident_scales {
                    for (&id, shard) in &tables.shards {
                        if shard.scale_row_bytes == 0 {
                            continue;
                        }
                        let total_scale_bytes = usize::try_from(
                            shard
                                .desc
                                .rows
                                .checked_mul(shard.scale_row_bytes as u64)
                                .ok_or_else(|| {
                                    ForgeError::Capacity(
                                        "resident_scales size overflow".to_string(),
                                    )
                                })?,
                        )
                        .map_err(|_| {
                            ForgeError::Capacity("resident_scales exceeds host usize".to_string())
                        })?;
                        let mut scales = vec![0u8; total_scale_bytes];
                        let rows_per_chunk = (4 * 1024 * 1024 / shard.row_bytes).max(1);
                        let mut chunk_buf = vec![0u8; rows_per_chunk * shard.row_bytes];
                        let data_part = shard.row_bytes - shard.scale_row_bytes;
                        let total_rows = shard.desc.rows as usize;
                        let mut row_cursor = 0usize;
                        while row_cursor < total_rows {
                            let take = (total_rows - row_cursor).min(rows_per_chunk);
                            let byte_len = take * shard.row_bytes;
                            let off = shard.data_offset
                                + (row_cursor as u64) * (shard.row_bytes as u64);
                            shard.file.pread_exact(off, &mut chunk_buf[..byte_len])?;
                            for r in 0..take {
                                let src_off = r * shard.row_bytes + data_part;
                                let dst_off = (row_cursor + r) * shard.scale_row_bytes;
                                scales[dst_off..dst_off + shard.scale_row_bytes].copy_from_slice(
                                    &chunk_buf[src_off..src_off + shard.scale_row_bytes],
                                );
                            }
                            row_cursor += take;
                        }
                        tables.resident_scales.insert(id, scales);
                    }
                }
            }
        }
        Ok(self)
    }

    /// Register a canonical token lookup table (`raw_token_id -> canonical_id`) for `table_id`.
    pub fn set_canonical_lut(&mut self, table_id: u32, lut: Vec<i32>) {
        Arc::get_mut(&mut self.tables)
            .expect("EmbeddingTableStore tables cannot be mutated while shared")
            .canonical_luts
            .insert(table_id, lut);
    }

    /// Decode a little-endian `i32` byte blob (from a signed `FrontendAsset`) and register it
    /// as the canonical token lookup table for `table_id`.
    pub fn set_canonical_lut_from_bytes(
        &mut self,
        table_id: u32,
        bytes: &[u8],
    ) -> Result<(), ForgeError> {
        if bytes.len() % 4 != 0 {
            return Err(ForgeError::Contract(format!(
                "canonical_map_asset byte length {} is not a multiple of 4 (i32)",
                bytes.len()
            )));
        }
        let lut: Vec<i32> = bytes
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let tables = Arc::get_mut(&mut self.tables).ok_or_else(|| {
            ForgeError::Contract(
                "cannot set canonical LUT while shared table handles exist".to_string(),
            )
        })?;
        tables.canonical_luts.insert(table_id, lut);
        Ok(())
    }

    pub fn canonical_lut(&self, table_id: u32) -> Option<&[i32]> {
        self.tables.canonical_luts.get(&table_id).map(Vec::as_slice)
    }

    /// Maximum n-gram order across all opened embedding tables (`1` for pure unigram / empty).
    pub fn max_ngram_order(&self) -> usize {
        self.tables
            .shards
            .values()
            .map(|s| s.desc.ngram_max_order.max(1) as usize)
            .max()
            .unwrap_or(1)
    }

    /// Exact committed host RAM bytes across `RowCache`, `resident_scales`, `Ram` tables,
    /// `canonical_luts`, and pre-allocated staging buffers.
    pub fn host_ram_bytes(&self) -> u64 {
        let rc_bytes: u64 = self
            .tables
            .row_caches
            .values()
            .map(|rc| rc.lock().unwrap_or_else(|e| e.into_inner()).memory_bytes() as u64)
            .sum();
        let scales_bytes: u64 = self
            .tables
            .resident_scales
            .values()
            .map(|v| v.len() as u64)
            .sum();
        let ram_table_bytes: u64 = self
            .tables
            .ram_tables
            .values()
            .map(|v| v.len() as u64)
            .sum();
        let lut_bytes: u64 = self
            .tables
            .canonical_luts
            .values()
            .map(|v| (v.len() * std::mem::size_of::<i32>()) as u64)
            .sum();
        let staging_bytes = self.staging.len() as u64;
        rc_bytes
            .saturating_add(scales_bytes)
            .saturating_add(ram_table_bytes)
            .saturating_add(lut_bytes)
            .saturating_add(staging_bytes)
    }

    /// Total number of unique row reads issued to disk (for diagnostics & dedup verification).
    #[inline]
    pub fn disk_reads(&self) -> u64 {
        self.tables.disk_reads.load(Ordering::Relaxed)
    }

    pub fn row_cache(&self, table_id: u32) -> Option<MutexGuard<'_, RowCache>> {
        self.tables
            .row_caches
            .get(&table_id)
            .map(|rc| rc.lock().unwrap_or_else(|e| e.into_inner()))
    }

    #[inline]
    pub fn runtime_config(&self) -> EmbeddingTableRuntimeConfig {
        self.runtime_config
    }

    #[inline]
    pub fn staging_capacity(&self) -> usize {
        self.staging.len()
    }

    #[inline]
    pub fn staging_ptr(&self) -> *const u8 {
        self.staging.as_ptr()
    }

    pub fn shard(&self, table_id: u32) -> Option<&EmbeddingTableShard> {
        self.tables.shards.get(&table_id)
    }

    /// Number of row IDs emitted per input token for `table_id` (`1` for unigram tables,
    /// `desc.head_vocab_sizes.len()` for multi-head n-gram tables).
    #[inline]
    pub fn row_ids_per_token(&self, table_id: u32) -> Result<usize, ForgeError> {
        self.tables.row_ids_per_token(table_id)
    }

    /// Byte width per gathered row (`row_bytes`) or scale slice (`scale_row_bytes`) for `table_id`.
    #[inline]
    pub fn gather_row_bytes(&self, table_id: u32, is_scales: bool) -> Result<usize, ForgeError> {
        self.tables.gather_row_bytes(table_id, is_scales)
    }

    /// Write computed row IDs directly into caller-provided `dst` (zero heap allocations on hot
    /// decode steps), returning the exact number of row IDs written.
    pub fn compute_row_ids_into_slice(
        &self,
        table_id: u32,
        tokens: &[u32],
        trailing_prefix: &[u32],
        pad_token_id: u32,
        masked_token_ids: &[u32],
        dst: &mut [u64],
    ) -> Result<usize, ForgeError> {
        self.tables.compute_row_ids_into_slice(
            table_id,
            tokens,
            trailing_prefix,
            pad_token_id,
            masked_token_ids,
            dst,
        )
    }

    /// Append computed row IDs to `out` (reusing existing capacity across lanes/steps), returning
    /// the number of row IDs appended.
    pub fn compute_row_ids_into(
        &self,
        table_id: u32,
        tokens: &[u32],
        trailing_prefix: &[u32],
        pad_token_id: u32,
        masked_token_ids: &[u32],
        out: &mut Vec<u64>,
    ) -> Result<usize, ForgeError> {
        let per_token = self.tables.row_ids_per_token(table_id)?;
        let needed = tokens
            .len()
            .checked_mul(per_token)
            .ok_or_else(|| ForgeError::Capacity("n-gram row_id count overflow".to_string()))?;
        let base = out.len();
        out.resize(base + needed, 0);
        match self.tables.compute_row_ids_into_slice(
            table_id,
            tokens,
            trailing_prefix,
            pad_token_id,
            masked_token_ids,
            &mut out[base..base + needed],
        ) {
            Ok(written) => {
                out.truncate(base + written);
                Ok(written)
            }
            Err(e) => {
                out.truncate(base);
                Err(e)
            }
        }
    }

    /// Recipe-free host row-ID indexer supporting both direct unigram lookup and multi-head
    /// XOR n-gram hashing (`ngram_max_order >= 2`) with optional `canonical_lut`, left-context
    /// `trailing_prefix`, `pad_token_id`, and `masked_token_ids`.
    ///
    /// - For unigram tables (`ngram_max_order <= 1` and empty `head_vocab_sizes`):
    ///   emits `tokens.len()` row IDs (1 per token).
    /// - For multi-head n-gram tables (`ngram_max_order >= 2`):
    ///   emits `tokens.len() * desc.head_vocab_sizes.len()` row IDs in `[token, head]` order.
    ///   Orders `2..=ngram_max_order` use rolling XOR hash `h = (c_0 * m_0) ^ (c_1 * m_1) ...`
    ///   modulo `head_vocab_sizes[k]` plus `head_offsets[k]`.
    pub fn compute_row_ids(
        &self,
        table_id: u32,
        tokens: &[u32],
        trailing_prefix: &[u32],
        pad_token_id: u32,
        masked_token_ids: &[u32],
    ) -> Result<Vec<u64>, ForgeError> {
        let per_token = self.tables.row_ids_per_token(table_id)?;
        let needed = tokens
            .len()
            .checked_mul(per_token)
            .ok_or_else(|| ForgeError::Capacity("n-gram row_id count overflow".to_string()))?;
        let mut out = vec![0u64; needed];
        self.tables.compute_row_ids_into_slice(
            table_id,
            tokens,
            trailing_prefix,
            pad_token_id,
            masked_token_ids,
            &mut out,
        )?;
        Ok(out)
    }

    /// Clone a zero-copy shared handle to the underlying `Sync` table storage for background
    /// next-chunk prefetching while GPU executes the current chunk.
    #[inline]
    pub fn clone_shared_tables(&self) -> Arc<StoreTables> {
        Arc::clone(&self.tables)
    }

    /// Returns `true` if at least one opened table has an active [`RowCache`].
    #[inline]
    pub fn has_row_cache(&self) -> bool {
        self.tables.has_row_cache()
    }

    /// Returns `true` if `table_id` has an active [`RowCache`].
    #[inline]
    pub fn has_row_cache_for(&self, table_id: u32) -> bool {
        self.tables.has_row_cache_for(table_id)
    }

    /// Warm `RowCache` for `table_id` with `row_ids`, returning the count of newly cached rows.
    ///
    /// Safe no-op (`Ok(0)`) when `RowCache` is disabled (`cache_size_bytes == 0`) or storage is `Ram`.
    pub fn prefetch_rows(&self, table_id: u32, row_ids: &[u64]) -> Result<usize, ForgeError> {
        self.tables.prefetch_rows(table_id, row_ids)
    }

    /// Concurrent-safe (`&self`) gather of full rows for `row_ids` directly into caller-provided
    /// `dst`, returning the exact byte count written (`row_ids.len() * row_bytes`).
    ///
    /// Safe to invoke concurrently across distinct or identical `table_id`s from `thread::scope`:
    /// `Mutex<RowCache>` is held only during Phase 1 probe and Phase 3 insert, never during disk
    /// `pread(2)` I/O.
    pub fn gather_rows_into(
        &self,
        table_id: u32,
        row_ids: &[u64],
        dst: &mut [u8],
    ) -> Result<usize, ForgeError> {
        self.tables.gather_rows_into(table_id, row_ids, dst)
    }

    /// Gather full rows for `row_ids` into the pre-allocated staging buffer.
    ///
    /// - `EmbeddingTableStorage::Ram`: zero-I/O copy from resident host table.
    /// - `EmbeddingTableStorage::Disk` with `RowCache`: 3-phase gather:
    ///   (1) cache probe + in-batch miss dedup,
    ///   (2) lock-free parallel `F_NOCACHE` `pread` across `worker_threads` for unique misses only,
    ///   (3) `RowCache` insert + scatter to duplicate output slots.
    /// - `EmbeddingTableStorage::Disk` without `RowCache`: contiguous `pread` fast path,
    ///   else in-batch dedup + parallel `F_NOCACHE` `pread` across `worker_threads`.
    pub fn gather_rows(&mut self, table_id: u32, row_ids: &[u64]) -> Result<&[u8], ForgeError> {
        let row_bytes = self.tables.gather_row_bytes(table_id, false)?;
        let total_bytes = row_ids
            .len()
            .checked_mul(row_bytes)
            .ok_or_else(|| ForgeError::Capacity("PLE gather byte count overflow".to_string()))?;
        if total_bytes > self.staging.len() {
            return Err(ForgeError::Capacity(format!(
                "PLE gather requires {total_bytes} B > staging capacity {} B",
                self.staging.len()
            )));
        }
        let written = self
            .tables
            .gather_rows_into(table_id, row_ids, &mut self.staging[..total_bytes])?;
        Ok(&self.staging[..written])
    }

    /// Concurrent-safe (`&self`) gather of per-row scale slices (`scale_row_bytes`) for `row_ids`
    /// directly into caller-provided `dst`, returning the exact byte count written.
    pub fn gather_scales_into(
        &self,
        table_id: u32,
        row_ids: &[u64],
        dst: &mut [u8],
    ) -> Result<usize, ForgeError> {
        self.tables.gather_scales_into(table_id, row_ids, dst)
    }

    /// Gather per-row scale slices (`scale_row_bytes`) for `row_ids` into `self.staging`.
    ///
    /// Serves directly from host RAM with zero disk I/O when `resident_scales` or
    /// `EmbeddingTableStorage::Ram` is active; otherwise issues deduped parallel `F_NOCACHE` reads.
    pub fn gather_scales(&mut self, table_id: u32, row_ids: &[u64]) -> Result<&[u8], ForgeError> {
        let scale_bytes = self.tables.gather_row_bytes(table_id, true)?;
        let total_bytes = row_ids
            .len()
            .checked_mul(scale_bytes)
            .ok_or_else(|| ForgeError::Capacity("PLE scale gather overflow".to_string()))?;
        if total_bytes > self.staging.len() {
            return Err(ForgeError::Capacity(format!(
                "PLE scale gather requires {total_bytes} B > staging capacity {} B",
                self.staging.len()
            )));
        }
        let written =
            self.tables
                .gather_scales_into(table_id, row_ids, &mut self.staging[..total_bytes])?;
        Ok(&self.staging[..written])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;
    use std::fs;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::Instant;
    use superalloy_ingot::write_aligned_safetensors;

    static SEQ: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(tag: &str) -> PathBuf {
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "superalloy_ple_test_{}_{}_{}",
            std::process::id(),
            tag,
            id
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    struct Cleanup(PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn make_reference_table(rows: usize, row_bytes: usize) -> Vec<u8> {
        let mut data = vec![0u8; rows * row_bytes];
        for r in 0..rows {
            let base = r * row_bytes;
            for c in 0..row_bytes {
                data[base + c] = (((r * 131 + c * 17 + 7) ^ (r >> 3)) & 0xFF) as u8;
            }
        }
        data
    }

    fn simple_desc(id: u32, name: &str, rows: u64, width: u32) -> EmbeddingTableDesc {
        EmbeddingTableDesc {
            id,
            name: name.to_string(),
            rows,
            embedding_width: width,
            ..EmbeddingTableDesc::default()
        }
    }

    #[test]
    fn ple_store_fnocache_nvme_gather_parity_and_sub_millisecond_latency() {
        let dir = temp_dir("parity_latency");
        let _c = Cleanup(dir.clone());

        let rows = 4096usize;
        let row_bytes = 512usize; // 256 BF16 elements
        let ref_data = make_reference_table(rows, row_bytes);

        // 1. Write 16 KiB-aligned `.ple` shard.
        let ple_path = dir.join("ple.layer0.ple");
        write_ple_shard(&ple_path, rows as u64, row_bytes, &ref_data).expect("write_ple_shard");

        // 2. Also write a 16 KiB-aligned `.safetensors` PLE shard.
        let st_path = dir.join("ple.layer1.safetensors");
        let mut meta = BTreeMap::new();
        meta.insert("format".to_string(), "superalloy-ple-v1".to_string());
        write_aligned_safetensors(&st_path, &meta, &[("ple.layer1", ref_data.as_slice())])
            .expect("write_aligned_safetensors");

        let tables = vec![
            simple_desc(0, "ple.layer0", rows as u64, 256),
            simple_desc(1, "ple.layer1", rows as u64, 256),
        ];

        let mut store = EmbeddingTableStore::open_from_dir(&tables, &dir, 256 * 1024, true)
            .expect("open_from_dir");
        assert!(store.shard(0).unwrap().is_nocache());
        assert!(store.shard(1).unwrap().is_nocache());
        assert_eq!(store.staging_capacity(), 256 * 1024);
        let ptr_before = store.staging_ptr();

        // 3. Scattered parallel F_NOCACHE gather on `.ple` shard (bit-exact parity).
        let scattered_ids: Vec<u64> = vec![
            4095, 0, 1234, 7, 2048, 511, 3333, 99, 17, 4000, 256, 1024, 15, 2999, 777, 42,
        ];
        let gathered = store.gather_rows(0, &scattered_ids).expect("gather scattered");
        assert_eq!(gathered.len(), scattered_ids.len() * row_bytes);
        for (i, &rid) in scattered_ids.iter().enumerate() {
            let expected = &ref_data[(rid as usize) * row_bytes..(rid as usize + 1) * row_bytes];
            assert_eq!(
                &gathered[i * row_bytes..(i + 1) * row_bytes],
                expected,
                "row {rid} parity mismatch"
            );
        }

        // 4. Contiguous preadv gather on `.safetensors` shard (bit-exact parity).
        let contiguous_ids: Vec<u64> = (100..116).collect();
        let gathered_st = store
            .gather_rows(1, &contiguous_ids)
            .expect("gather safetensors contiguous");
        assert_eq!(
            gathered_st,
            &ref_data[100 * row_bytes..116 * row_bytes],
            "safetensors PLE gather mismatch"
        );

        // Zero staging buffer reallocation (exact pointer stability).
        assert_eq!(store.staging_ptr(), ptr_before);

        // 5. Measure steady-state F_NOCACHE gather latency on Apple Silicon NVMe.
        let probe_ids: Vec<u64> = vec![3, 199, 1021, 2047, 3001, 4090, 512, 88];
        let _ = store.gather_rows(0, &probe_ids).unwrap(); // warmup
        let mut samples_us = Vec::with_capacity(20);
        for _ in 0..20 {
            let t0 = Instant::now();
            let out = store.gather_rows(0, &probe_ids).unwrap();
            assert_eq!(out.len(), probe_ids.len() * row_bytes);
            samples_us.push(t0.elapsed().as_micros() as u64);
        }
        samples_us.sort_unstable();
        let median_us = samples_us[samples_us.len() / 2];
        assert!(
            median_us < 1_000,
            "expected < 1 ms F_NOCACHE NVMe gather latency, got median {median_us} us (samples={samples_us:?})"
        );
    }

    #[test]
    fn ple_store_rejects_oversized_staging_oob_rows_and_tampered_checksum() {
        let dir = temp_dir("errors");
        let _c = Cleanup(dir.clone());

        let rows = 64usize;
        let row_bytes = 256usize;
        let ref_data = make_reference_table(rows, row_bytes);
        let ple_path = dir.join("ple.bad.ple");
        let hdr = write_ple_shard(&ple_path, rows as u64, row_bytes, &ref_data).unwrap();

        let desc = simple_desc(0, "ple.bad", rows as u64, 128);

        // Staging > 8 MiB rejected.
        assert!(
            EmbeddingTableStore::open_explicit(
                vec![(desc.clone(), ple_path.clone())],
                MAX_PLE_STAGING_BYTES + 1,
                true,
            )
            .is_err()
        );

        // Signed shard_sha256 mismatch rejected immediately even when verify_checksum == false.
        let mut bad_sha_desc = desc.clone();
        bad_sha_desc.shard_sha256 = vec![hdr.sha256[0] ^ 0xFF; 32];
        assert!(
            EmbeddingTableStore::open_explicit(vec![(bad_sha_desc, ple_path.clone())], 4096, false)
                .is_err()
        );

        // OOB row_id rejected.
        let mut store =
            EmbeddingTableStore::open_explicit(vec![(desc.clone(), ple_path.clone())], 4096, true)
                .unwrap();
        assert!(store.gather_rows(0, &[64]).is_err());

        // Gather exceeding staging capacity rejected.
        let too_many: Vec<u64> = (0..20).collect(); // 20 * 256 = 5120 > 4096
        assert!(store.gather_rows(0, &too_many).is_err());

        // Tampered payload fails SHA-256 verification.
        let mut raw = fs::read(&ple_path).unwrap();
        raw[PLE_ALIGNMENT_BYTES + 10] ^= 0xFF;
        fs::write(&ple_path, &raw).unwrap();
        assert!(
            EmbeddingTableStore::open_explicit(vec![(desc, ple_path)], 4096, true).is_err()
        );
    }

    #[test]
    fn row_cache_parallel_deduped_miss_gather_and_fast_range_parity() {
        assert_eq!(std::mem::align_of::<RowCacheSet>(), 128);
        assert_eq!(std::mem::size_of::<RowCacheSet>(), 128);

        for sets in [1usize, 3, 7, 16, 100, 1023] {
            for h in [0u64, 1, 0x1234_5678_9ABC_DEF0, u64::MAX] {
                let idx = fast_range_index(h, sets);
                assert!(idx < sets, "fast_range_index({h}, {sets}) = {idx} >= {sets}");
            }
        }

        let dir = temp_dir("row_cache_parallel_dedup");
        let _c = Cleanup(dir.clone());
        let rows = 256usize;
        let row_bytes = 256usize;
        let ref_data = make_reference_table(rows, row_bytes);
        let ple_path = dir.join("embeddings").join("table.cached.ple");
        let hdr = write_ple_shard(&ple_path, rows as u64, row_bytes, &ref_data).unwrap();

        let desc = EmbeddingTableDesc {
            id: 0,
            name: "table.cached".to_string(),
            rows: rows as u64,
            embedding_width: 128,
            row_bytes: row_bytes as u32,
            shard_filename: "embeddings/table.cached.ple".to_string(),
            shard_sha256: hdr.sha256.to_vec(),
            ..EmbeddingTableDesc::default()
        };
        let cfg = EmbeddingTableRuntimeConfig {
            storage: EmbeddingTableStorage::Disk,
            cache_size_bytes: 32 * 1024, // 128 rows = 32 sets of 4 ways
            resident_scales: false,
            worker_threads: 4,
        };
        let mut store = EmbeddingTableStore::open_from_dir(&[desc], &dir, 16 * 1024, true)
            .unwrap()
            .with_runtime_config(cfg)
            .unwrap();
        let ptr_before = store.staging_ptr();

        // Batch with heavy in-batch duplicates: 12 requested slots, only 5 unique row IDs!
        let ids = [0u64, 5, 17, 5, 63, 127, 0, 17, 63, 5, 127, 0];
        let pass1 = store.gather_rows(0, &ids).unwrap().to_vec();
        // Strictly 5 unique disk reads issued across 4 parallel workers (zero duplicate NVMe reads).
        assert_eq!(store.disk_reads(), 5);
        assert_eq!(store.staging_ptr(), ptr_before);
        for (i, &rid) in ids.iter().enumerate() {
            assert_eq!(
                &pass1[i * row_bytes..(i + 1) * row_bytes],
                &ref_data[rid as usize * row_bytes..(rid as usize + 1) * row_bytes]
            );
        }

        // Second pass hits RowCache 100% -> 0 additional disk reads!
        let pass2 = store.gather_rows(0, &ids).unwrap().to_vec();
        assert_eq!(pass1, pass2);
        assert_eq!(store.disk_reads(), 5);
        assert_eq!(store.row_cache(0).unwrap().hits(), ids.len() as u64);
    }

    #[test]
    fn row_cache_disambiguates_same_row_id_across_distinct_table_ids() {
        let mut rc = RowCache::new(ROW_CACHE_SET_WAYS * 16, 16).expect("single-set row cache");
        assert_eq!(rc.set_count(), 1);

        let data_t0 = [0xAAu8; 16];
        let data_t1 = [0x55u8; 16];
        rc.insert(0, 42, &data_t0);
        rc.insert(1, 42, &data_t1);

        let mut out = [0u8; 16];
        assert!(rc.get(0, 42, &mut out));
        assert_eq!(out, data_t0);
        assert!(rc.get(1, 42, &mut out));
        assert_eq!(out, data_t1);
        assert!(!rc.get(2, 42, &mut out));
    }

    #[test]
    fn ram_storage_resident_scales_and_host_ram_bytes_accounting() {
        let dir = temp_dir("ram_and_scales");
        let _c = Cleanup(dir.clone());

        let rows = 64usize;
        let row_bytes = 160usize; // 128 B quantized weights + 32 B trailing scales
        let scale_row_bytes = 32usize;
        let ref_data = make_reference_table(rows, row_bytes);
        let ple_path = dir.join("quant.table.ple");
        write_ple_shard(&ple_path, rows as u64, row_bytes, &ref_data).unwrap();

        let desc = EmbeddingTableDesc {
            id: 0,
            name: "quant.table".to_string(),
            rows: rows as u64,
            embedding_width: 256,
            scale_block: 32,
            row_bytes: row_bytes as u32,
            scale_row_bytes: scale_row_bytes as u32,
            ..EmbeddingTableDesc::default()
        };

        // 1. Disk + resident_scales: gather_scales issues ZERO disk reads!
        let mut store_scales =
            EmbeddingTableStore::open_explicit(vec![(desc.clone(), ple_path.clone())], 4096, true)
                .unwrap()
                .with_runtime_config(EmbeddingTableRuntimeConfig {
                    storage: EmbeddingTableStorage::Disk,
                    cache_size_bytes: 0,
                    resident_scales: true,
                    worker_threads: 2,
                })
                .unwrap();
        assert_eq!(
            store_scales.host_ram_bytes(),
            (rows * scale_row_bytes + 4096) as u64
        );
        let scale_ids = [3u64, 15, 63, 0];
        let gathered_scales = store_scales.gather_scales(0, &scale_ids).unwrap().to_vec();
        assert_eq!(store_scales.disk_reads(), 0);
        for (i, &rid) in scale_ids.iter().enumerate() {
            let expected = &ref_data[(rid as usize) * row_bytes + (row_bytes - scale_row_bytes)
                ..(rid as usize + 1) * row_bytes];
            assert_eq!(
                &gathered_scales[i * scale_row_bytes..(i + 1) * scale_row_bytes],
                expected
            );
        }

        // 2. Ram storage mode: full table in host RAM, zero disk reads on gather_rows!
        let mut store_ram =
            EmbeddingTableStore::open_explicit(vec![(desc, ple_path)], 4096, true)
                .unwrap()
                .with_runtime_config(EmbeddingTableRuntimeConfig {
                    storage: EmbeddingTableStorage::Ram,
                    cache_size_bytes: 0,
                    resident_scales: false,
                    worker_threads: 1,
                })
                .unwrap();
        assert_eq!(
            store_ram.host_ram_bytes(),
            (rows * row_bytes + 4096) as u64
        );
        let gathered_rows = store_ram.gather_rows(0, &[10, 20, 30]).unwrap().to_vec();
        assert_eq!(store_ram.disk_reads(), 0);
        for (i, &rid) in [10u64, 20, 30].iter().enumerate() {
            assert_eq!(
                &gathered_rows[i * row_bytes..(i + 1) * row_bytes],
                &ref_data[rid as usize * row_bytes..(rid as usize + 1) * row_bytes]
            );
        }
    }

    #[test]
    fn ngram_host_indexer_matches_xor_formula_with_canonical_lut_and_trailing_prefix() {
        let dir = temp_dir("ngram_indexer");
        let _c = Cleanup(dir.clone());

        // 4 heads: 2 bigram + 2 trigram (order = 3), total rows = 40.
        let rows = 40u64;
        let row_bytes = 64usize;
        let ref_data = make_reference_table(rows as usize, row_bytes);
        let ple_path = dir.join("ngram.layer1.ple");
        write_ple_shard(&ple_path, rows, row_bytes, &ref_data).unwrap();

        let desc = EmbeddingTableDesc {
            id: 0,
            name: "ngram.layer1".to_string(),
            rows,
            embedding_width: 32,
            row_bytes: row_bytes as u32,
            ngram_max_order: 3,
            hash_multipliers: vec![101, 211, 307],
            head_vocab_sizes: vec![7, 11, 13, 9],
            head_offsets: vec![0, 7, 18, 31],
            ..EmbeddingTableDesc::default()
        };

        let mut store =
            EmbeddingTableStore::open_explicit(vec![(desc, ple_path)], 4096, true).unwrap();
        // Canonical LUT maps raw tokens [0..=7] -> [5, 1, 2, 3, 4, 5, 6, 7], pad=0 -> canon 5.
        let lut: Vec<i32> = vec![5, 1, 2, 3, 4, 5, 6, 7];
        store.set_canonical_lut(0, lut.clone());

        // Prefill chunk [1, 2, 3] with empty trailing_prefix:
        let ids_full = store.compute_row_ids(0, &[1, 2, 3], &[], 0, &[7]).unwrap();
        assert_eq!(ids_full.len(), 3 * 4);

        // Verify token 0 (t=0, raw=1 -> c0=1, c1=pad=5, c2=pad=5):
        let h2_t0 = (1u64 * 101) ^ (5u64 * 211);
        let h3_t0 = h2_t0 ^ (5u64 * 307);
        assert_eq!(
            &ids_full[0..4],
            &[(h2_t0 % 7), (h2_t0 % 11) + 7, (h3_t0 % 13) + 18, (h3_t0 % 9) + 31]
        );

        // Decode step for token 4 with trailing_prefix = [2, 3] must match continuous sequence [1, 2, 3, 4]!
        let ids_cont = store.compute_row_ids(0, &[1, 2, 3, 4], &[], 0, &[7]).unwrap();
        let ids_step = store.compute_row_ids(0, &[4], &[2, 3], 0, &[7]).unwrap();
        assert_eq!(ids_step, ids_cont[12..16]);

        // Masked token (7) maps to safe head offsets [0, 7, 18, 31].
        let ids_masked = store.compute_row_ids(0, &[7], &[2, 3], 0, &[7]).unwrap();
        assert_eq!(ids_masked, vec![0, 7, 18, 31]);

        // Zero-alloc `compute_row_ids_into_slice` & `compute_row_ids_into` match `compute_row_ids` bit-for-bit.
        let mut slice_buf = [0u64; 16];
        let written = store
            .compute_row_ids_into_slice(0, &[4], &[2, 3], 0, &[7], &mut slice_buf)
            .unwrap();
        assert_eq!(written, 4);
        assert_eq!(&slice_buf[..written], ids_step.as_slice());

        let mut vec_buf = vec![999u64];
        let appended = store
            .compute_row_ids_into(0, &[1, 2, 3], &[], 0, &[7], &mut vec_buf)
            .unwrap();
        assert_eq!(appended, 12);
        assert_eq!(vec_buf[0], 999);
        assert_eq!(&vec_buf[1..], ids_full.as_slice());
    }

    #[test]
    fn concurrent_four_table_gather_rows_and_scales_parity_with_row_cache_hits_misses_and_duplicates(
    ) {
        let dir = temp_dir("concurrent_4table_parity");
        let _c = Cleanup(dir.clone());

        let rows = 512usize;
        let row_bytes = 160usize; // 128 B quantized payload + 32 B trailing scales
        let scale_row_bytes = 32usize;
        let mut descs = Vec::with_capacity(4);
        let mut ref_tables: Vec<Vec<u8>> = Vec::with_capacity(4);

        for t in 0..4u32 {
            let mut data = make_reference_table(rows, row_bytes);
            // Salt each table distinctly so cross-table corruption would fail immediately.
            for (i, b) in data.iter_mut().enumerate() {
                *b ^= ((t as usize * 53 + i) & 0xFF) as u8;
            }
            let name = format!("ngram.shard{t}");
            let path = dir.join("embeddings").join(format!("{name}.ple"));
            let hdr = write_ple_shard(&path, rows as u64, row_bytes, &data).unwrap();
            descs.push(EmbeddingTableDesc {
                id: t,
                name: name.clone(),
                rows: rows as u64,
                embedding_width: 256,
                scale_block: 32,
                row_bytes: row_bytes as u32,
                scale_row_bytes: scale_row_bytes as u32,
                shard_filename: format!("embeddings/{name}.ple"),
                shard_sha256: hdr.sha256.to_vec(),
                ngram_max_order: 3,
                hash_multipliers: vec![101 + u64::from(t) * 17, 211 + u64::from(t) * 19, 307],
                head_vocab_sizes: vec![32; 16],
                head_offsets: (0..16u64).map(|k| k * 32).collect(),
                ..EmbeddingTableDesc::default()
            });
            ref_tables.push(data);
        }

        for worker_threads in [1usize, 4usize, 8usize, 16usize] {
            let cfg = EmbeddingTableRuntimeConfig {
                storage: EmbeddingTableStorage::Disk,
                cache_size_bytes: 4 * 64 * row_bytes as u64, // 64 cached rows per table (16 sets)
                resident_scales: false,
                worker_threads,
            };
            let mut seq_store = EmbeddingTableStore::open_from_dir(&descs, &dir, 256 * 1024, true)
                .unwrap()
                .with_runtime_config(cfg)
                .unwrap();
            let par_store = EmbeddingTableStore::open_from_dir(&descs, &dir, 256 * 1024, true)
                .unwrap()
                .with_runtime_config(cfg)
                .unwrap();

            // Round 1: Cold cache + heavy in-batch duplicates across all 4 tables (16 rows/table).
            let round1_ids: [Vec<u64>; 4] = [
                vec![0, 5, 17, 5, 63, 127, 0, 17, 200, 5, 127, 0, 300, 200, 400, 300],
                vec![11, 22, 33, 44, 11, 55, 66, 22, 77, 88, 33, 99, 100, 44, 111, 55],
                vec![511, 0, 511, 1, 510, 2, 509, 3, 508, 4, 507, 5, 506, 6, 505, 7],
                vec![42, 42, 42, 100, 100, 200, 200, 300, 300, 400, 400, 500, 42, 100, 200, 500],
            ];
            let expected_unique_r1: u64 = round1_ids
                .iter()
                .map(|ids| {
                    let mut s = ids.clone();
                    s.sort_unstable();
                    s.dedup();
                    s.len() as u64
                })
                .sum();

            let mut par_out = vec![0u8; 4 * 16 * row_bytes];
            thread::scope(|scope| {
                let mut rem = par_out.as_mut_slice();
                let mut handles = Vec::with_capacity(4);
                for t in 0..4usize {
                    let (slot, rest) = rem.split_at_mut(16 * row_bytes);
                    rem = rest;
                    let ids = &round1_ids[t];
                    let store_ref = &par_store;
                    handles.push(scope.spawn(move || {
                        store_ref.gather_rows_into(t as u32, ids, slot)
                    }));
                }
                for h in handles {
                    assert_eq!(h.join().unwrap().unwrap(), 16 * row_bytes);
                }
            });

            for t in 0..4usize {
                let seq = seq_store.gather_rows(t as u32, &round1_ids[t]).unwrap();
                let par = &par_out[t * 16 * row_bytes..(t + 1) * 16 * row_bytes];
                assert_eq!(par, seq, "round1 table {t} (workers={worker_threads}) parity mismatch");
            }
            assert_eq!(par_store.disk_reads(), expected_unique_r1);
            assert_eq!(seq_store.disk_reads(), expected_unique_r1);

            // Round 2: Mixed hits + misses + single-miss fast path + duplicates.
            // - Table 0: 100% cache hit (0 misses)
            // - Table 1: exactly 1 unique miss (row 250, duplicated 3x) + 13 cache hits!
            // - Table 2: partial hits + 4 new scattered misses + duplicates
            // - Table 3: all misses with duplicates
            let round2_ids: [Vec<u64>; 4] = [
                vec![0, 5, 17, 63, 127, 200, 300, 400, 0, 5, 17, 63, 127, 200, 300, 400],
                vec![11, 250, 22, 33, 250, 44, 55, 66, 77, 88, 99, 100, 111, 250, 11, 22],
                vec![511, 150, 0, 151, 1, 150, 510, 152, 2, 153, 509, 151, 3, 152, 508, 153],
                vec![10, 20, 30, 10, 40, 50, 60, 20, 70, 80, 30, 90, 10, 40, 70, 90],
            ];
            let reads_before_r2 = par_store.disk_reads();
            thread::scope(|scope| {
                let mut rem = par_out.as_mut_slice();
                let mut handles = Vec::with_capacity(4);
                for t in 0..4usize {
                    let (slot, rest) = rem.split_at_mut(16 * row_bytes);
                    rem = rest;
                    let ids = &round2_ids[t];
                    let store_ref = &par_store;
                    handles.push(scope.spawn(move || {
                        store_ref.gather_rows_into(t as u32, ids, slot)
                    }));
                }
                for h in handles {
                    assert_eq!(h.join().unwrap().unwrap(), 16 * row_bytes);
                }
            });
            for t in 0..4usize {
                let seq = seq_store.gather_rows(t as u32, &round2_ids[t]).unwrap();
                let par = &par_out[t * 16 * row_bytes..(t + 1) * 16 * row_bytes];
                assert_eq!(par, seq, "round2 table {t} (workers={worker_threads}) parity mismatch");
            }
            assert_eq!(par_store.disk_reads(), seq_store.disk_reads());
            // Table 0: 0, Table 1: 1, Table 2: 4, Table 3: 9 -> at least 14 new reads (exact if no LRU eviction).
            assert!(par_store.disk_reads() >= reads_before_r2 + 14);

            // Round 3: Repeat Round 2 -> 100% RowCache hit across all 4 tables (0 new disk reads!).
            let reads_before_r3 = par_store.disk_reads();
            thread::scope(|scope| {
                let mut rem = par_out.as_mut_slice();
                let mut handles = Vec::with_capacity(4);
                for t in 0..4usize {
                    let (slot, rest) = rem.split_at_mut(16 * row_bytes);
                    rem = rest;
                    let ids = &round2_ids[t];
                    let store_ref = &par_store;
                    handles.push(scope.spawn(move || {
                        store_ref.gather_rows_into(t as u32, ids, slot)
                    }));
                }
                for h in handles {
                    assert_eq!(h.join().unwrap().unwrap(), 16 * row_bytes);
                }
            });
            assert_eq!(par_store.disk_reads(), reads_before_r3);
            for t in 0..4usize {
                let seq = seq_store.gather_rows(t as u32, &round2_ids[t]).unwrap();
                let par = &par_out[t * 16 * row_bytes..(t + 1) * 16 * row_bytes];
                assert_eq!(par, seq, "round3 warm table {t} parity mismatch");
            }

            // Round 4: Concurrent 4-table `gather_scales_into` parity vs sequential `gather_scales`.
            let mut par_scales = vec![0u8; 4 * 16 * scale_row_bytes];
            thread::scope(|scope| {
                let mut rem = par_scales.as_mut_slice();
                let mut handles = Vec::with_capacity(4);
                for t in 0..4usize {
                    let (slot, rest) = rem.split_at_mut(16 * scale_row_bytes);
                    rem = rest;
                    let ids = &round1_ids[t];
                    let store_ref = &par_store;
                    handles.push(scope.spawn(move || {
                        store_ref.gather_scales_into(t as u32, ids, slot)
                    }));
                }
                for h in handles {
                    assert_eq!(h.join().unwrap().unwrap(), 16 * scale_row_bytes);
                }
            });
            for t in 0..4usize {
                let seq_sc = seq_store.gather_scales(t as u32, &round1_ids[t]).unwrap();
                let par_sc = &par_scales[t * 16 * scale_row_bytes..(t + 1) * 16 * scale_row_bytes];
                assert_eq!(par_sc, seq_sc, "round4 scales table {t} parity mismatch");
            }
        }
    }

    #[test]
    fn default_config_allows_sixteen_workers_and_preserves_cache_default() {
        assert_eq!(DEFAULT_PLE_WORKERS, 8);
        let def = EmbeddingTableRuntimeConfig::default();
        assert_eq!(def.storage, EmbeddingTableStorage::Disk);
        assert_eq!(def.cache_size_bytes, 1024 * 1024 * 1024);
        assert!(!def.resident_scales);
        assert_eq!(def.worker_threads, 8);
        assert!(def.validate().is_ok());

        for valid in [1usize, 2, 4, 8, 16] {
            let cfg = EmbeddingTableRuntimeConfig {
                worker_threads: valid,
                ..EmbeddingTableRuntimeConfig::default()
            };
            assert!(cfg.validate().is_ok(), "worker_threads={valid} must be valid");
        }
        for invalid in [0usize, 3, 5, 12, 32] {
            let cfg = EmbeddingTableRuntimeConfig {
                worker_threads: invalid,
                ..EmbeddingTableRuntimeConfig::default()
            };
            assert!(
                cfg.validate().is_err(),
                "worker_threads={invalid} must be rejected"
            );
        }
    }

    #[test]
    fn persistent_worker_pool_lazy_reuse_zero_thread_modes_and_clean_drop() {
        let dir = temp_dir("persistent_pool");
        let _c = Cleanup(dir.clone());

        let rows = 1024usize;
        let row_bytes = 192usize;
        let ref_data = make_reference_table(rows, row_bytes);
        let ple_path = dir.join("pool.table.ple");
        write_ple_shard(&ple_path, rows as u64, row_bytes, &ref_data).unwrap();
        let desc = simple_desc(0, "pool.table", rows as u64, 96);

        // 1. worker_threads == 1 must NEVER spawn background worker threads.
        let mut store_w1 =
            EmbeddingTableStore::open_explicit(vec![(desc.clone(), ple_path.clone())], 64 * 1024, true)
                .unwrap()
                .with_runtime_config(EmbeddingTableRuntimeConfig {
                    storage: EmbeddingTableStorage::Disk,
                    cache_size_bytes: 0,
                    resident_scales: false,
                    worker_threads: 1,
                })
                .unwrap();
        let _ = store_w1
            .gather_rows(0, &[900, 10, 500, 2, 800, 100, 300, 700])
            .unwrap();
        assert!(
            store_w1.tables.worker_pool.get().is_none(),
            "worker_threads == 1 must not spawn persistent worker pool"
        );

        // 2. Ram storage must NEVER spawn background worker threads even when worker_threads == 16.
        let mut store_ram =
            EmbeddingTableStore::open_explicit(vec![(desc.clone(), ple_path.clone())], 64 * 1024, true)
                .unwrap()
                .with_runtime_config(EmbeddingTableRuntimeConfig {
                    storage: EmbeddingTableStorage::Ram,
                    cache_size_bytes: 0,
                    resident_scales: false,
                    worker_threads: 16,
                })
                .unwrap();
        let _ = store_ram
            .gather_rows(0, &[900, 10, 500, 2, 800, 100, 300, 700])
            .unwrap();
        assert!(
            store_ram.tables.worker_pool.get().is_none(),
            "Ram storage must not spawn persistent worker pool"
        );

        // 3. Disk + worker_threads == 16 lazily initializes pool on first multi-miss gather,
        // reuses the exact same pool instance across subsequent steps, and drops cleanly.
        for _ in 0..3 {
            let mut store_w16 = EmbeddingTableStore::open_explicit(
                vec![(desc.clone(), ple_path.clone())],
                64 * 1024,
                true,
            )
            .unwrap()
            .with_runtime_config(EmbeddingTableRuntimeConfig {
                storage: EmbeddingTableStorage::Disk,
                cache_size_bytes: 0,
                resident_scales: false,
                worker_threads: 16,
            })
            .unwrap();
            assert!(
                store_w16.tables.worker_pool.get().is_none(),
                "worker pool must initialize lazily"
            );

            // Small decode-like batch (8 misses).
            let _ = store_w16
                .gather_rows(0, &[900, 10, 500, 2, 800, 100, 300, 700])
                .unwrap();
            let pool_ptr_1 = store_w16
                .tables
                .worker_pool
                .get()
                .expect("pool initialized") as *const GatherWorkerPool;
            assert_eq!(
                store_w16.tables.worker_pool.get().unwrap().workers.len(),
                15
            );

            // Second gather must reuse the exact same pool without respawning threads.
            let _ = store_w16
                .gather_rows(0, &[1023, 1, 777, 3, 555, 5, 333, 7, 111, 9, 444, 11])
                .unwrap();
            let pool_ptr_2 = store_w16
                .tables
                .worker_pool
                .get()
                .expect("pool still initialized") as *const GatherWorkerPool;
            assert_eq!(pool_ptr_1, pool_ptr_2);

            // Reconfiguring back to 1 worker cleanly tears down the pool.
            let store_reset = store_w16.with_worker_threads(1);
            assert!(store_reset.tables.worker_pool.get().is_none());
            drop(store_reset);
        }
    }

    #[test]
    fn sorted_coalesced_multi_worker_gather_matches_single_worker_bit_for_bit() {
        let dir = temp_dir("sorted_coalesced_parity");
        let _c = Cleanup(dir.clone());

        // Table 0: 4096 rows * 192 B (160 B payload + 32 B trailing scales), ~768 KiB.
        let rows = 4096usize;
        let row_bytes = 192usize;
        let scale_row_bytes = 32usize;
        let ref_data = make_reference_table(rows, row_bytes);
        let ple_path = dir.join("clustered.table.ple");
        write_ple_shard(&ple_path, rows as u64, row_bytes, &ref_data).unwrap();
        let desc = EmbeddingTableDesc {
            id: 0,
            name: "clustered.table".to_string(),
            rows: rows as u64,
            embedding_width: 160,
            scale_block: 32,
            row_bytes: row_bytes as u32,
            scale_row_bytes: scale_row_bytes as u32,
            ..EmbeddingTableDesc::default()
        };

        // Table 1: wide rows > COALESCE_WINDOW_BYTES (20 KiB) to test bypass path.
        let wide_rows = 32usize;
        let wide_row_bytes = 20 * 1024;
        let wide_ref = make_reference_table(wide_rows, wide_row_bytes);
        let wide_path = dir.join("wide.table.ple");
        write_ple_shard(&wide_path, wide_rows as u64, wide_row_bytes, &wide_ref).unwrap();
        let wide_desc = EmbeddingTableDesc {
            id: 1,
            name: "wide.table".to_string(),
            rows: wide_rows as u64,
            embedding_width: (wide_row_bytes / 2) as u32,
            row_bytes: wide_row_bytes as u32,
            ..EmbeddingTableDesc::default()
        };

        // Unsorted batch combining:
        // - dense 16 KiB clusters (e.g. offsets within 16384 B -> coalesced single pread)
        // - widely scattered rows across the full 4096-row table
        // - repeated row IDs (in-batch dedup + scatter)
        let mut mixed_ids = Vec::with_capacity(512);
        let mut x: u64 = 0x9E37_79B9_7F4A_7C15;
        for i in 0..512usize {
            let rid = match i % 8 {
                // Tight clusters inside same 16 KiB blocks (out of order!)
                0 => 4000 + ((i / 8) % 12) as u64,
                1 => 200 + ((15 - ((i / 8) % 16)) as u64) * 2,
                2 => 1500 + ((i / 8) % 20) as u64 * 3,
                // Intentional duplicates
                3 => 4000 + ((i / 16) % 4) as u64,
                // Pseudo-random full-range scattered misses
                _ => {
                    x ^= x << 13;
                    x ^= x >> 7;
                    x ^= x << 17;
                    x % (rows as u64)
                }
            };
            mixed_ids.push(rid);
        }
        let small_decode_ids: Vec<u64> = vec![4095, 3, 2048, 4, 1024, 2049, 512, 0];
        let wide_ids: Vec<u64> = vec![31, 0, 17, 3, 28, 17, 12, 5];

        let mut expected_rows = vec![0u8; mixed_ids.len() * row_bytes];
        let mut expected_scales = vec![0u8; mixed_ids.len() * scale_row_bytes];
        let mut expected_small = vec![0u8; small_decode_ids.len() * row_bytes];
        let mut expected_wide = vec![0u8; wide_ids.len() * wide_row_bytes];

        let baseline_store = EmbeddingTableStore::open_explicit(
            vec![
                (desc.clone(), ple_path.clone()),
                (wide_desc.clone(), wide_path.clone()),
            ],
            1024 * 1024,
            true,
        )
        .unwrap()
        .with_runtime_config(EmbeddingTableRuntimeConfig {
            storage: EmbeddingTableStorage::Disk,
            cache_size_bytes: 0,
            resident_scales: false,
            worker_threads: 1,
        })
        .unwrap();
        baseline_store
            .gather_rows_into(0, &mixed_ids, &mut expected_rows)
            .unwrap();
        baseline_store
            .gather_scales_into(0, &mixed_ids, &mut expected_scales)
            .unwrap();
        baseline_store
            .gather_rows_into(0, &small_decode_ids, &mut expected_small)
            .unwrap();
        baseline_store
            .gather_rows_into(1, &wide_ids, &mut expected_wide)
            .unwrap();

        // Cross-check baseline against in-memory reference table too.
        for (i, &rid) in mixed_ids.iter().enumerate() {
            let r = rid as usize;
            assert_eq!(
                &expected_rows[i * row_bytes..(i + 1) * row_bytes],
                &ref_data[r * row_bytes..(r + 1) * row_bytes]
            );
            assert_eq!(
                &expected_scales[i * scale_row_bytes..(i + 1) * scale_row_bytes],
                &ref_data[r * row_bytes + (row_bytes - scale_row_bytes)..(r + 1) * row_bytes]
            );
        }

        for workers in [2usize, 4, 8, 16] {
            for cache_bytes in [0u64, 64 * 1024] {
                let store = EmbeddingTableStore::open_explicit(
                    vec![
                        (desc.clone(), ple_path.clone()),
                        (wide_desc.clone(), wide_path.clone()),
                    ],
                    1024 * 1024,
                    true,
                )
                .unwrap()
                .with_runtime_config(EmbeddingTableRuntimeConfig {
                    storage: EmbeddingTableStorage::Disk,
                    cache_size_bytes: cache_bytes,
                    resident_scales: false,
                    worker_threads: workers,
                })
                .unwrap();

                let mut got_rows = vec![0u8; expected_rows.len()];
                let mut got_scales = vec![0u8; expected_scales.len()];
                let mut got_small = vec![0u8; expected_small.len()];
                let mut got_wide = vec![0u8; expected_wide.len()];

                store.gather_rows_into(0, &mixed_ids, &mut got_rows).unwrap();
                store
                    .gather_scales_into(0, &mixed_ids, &mut got_scales)
                    .unwrap();
                store
                    .gather_rows_into(0, &small_decode_ids, &mut got_small)
                    .unwrap();
                store.gather_rows_into(1, &wide_ids, &mut got_wide).unwrap();

                assert_eq!(
                    got_rows, expected_rows,
                    "rows parity mismatch (workers={workers}, cache={cache_bytes})"
                );
                assert_eq!(
                    got_scales, expected_scales,
                    "scales parity mismatch (workers={workers}, cache={cache_bytes})"
                );
                assert_eq!(
                    got_small, expected_small,
                    "small decode batch parity mismatch (workers={workers}, cache={cache_bytes})"
                );
                assert_eq!(
                    got_wide, expected_wide,
                    "wide row parity mismatch (workers={workers}, cache={cache_bytes})"
                );

                // Second pass verifies warm RowCache hits produce identical bytes.
                got_rows.fill(0);
                store.gather_rows_into(0, &mixed_ids, &mut got_rows).unwrap();
                assert_eq!(
                    got_rows, expected_rows,
                    "second-pass rows parity mismatch (workers={workers}, cache={cache_bytes})"
                );
            }
        }
    }

    #[test]
    fn ssd_high_qd_scattered_gather_microbench_and_parity() {
        let dir = temp_dir("ssd_high_qd_microbench");
        let _c = Cleanup(dir.clone());

        // 16,384 rows * 192 B = 3 MiB `.ple` shard (~192 distinct 16 KiB NVMe pages).
        let rows = 16_384usize;
        let row_bytes = 192usize;
        let ref_data = make_reference_table(rows, row_bytes);
        let ple_path = dir.join("bench.table.ple");
        write_ple_shard(&ple_path, rows as u64, row_bytes, &ref_data).unwrap();
        let desc = EmbeddingTableDesc {
            id: 0,
            name: "bench.table".to_string(),
            rows: rows as u64,
            embedding_width: 192,
            row_bytes: row_bytes as u32,
            ..EmbeddingTableDesc::default()
        };

        // 2,048 unsorted pseudo-random misses (simulates chunked prefill gather).
        let mut ids = Vec::with_capacity(2048);
        let mut rng: u64 = 0xD1B5_4A32_D192_ED03;
        for _ in 0..2048 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ids.push((rng >> 33) % (rows as u64));
        }

        let mut outputs: Vec<(usize, u128, Vec<u8>)> = Vec::new();
        for workers in [1usize, 8, 16] {
            let store = EmbeddingTableStore::open_explicit(
                vec![(desc.clone(), ple_path.clone())],
                1024 * 1024,
                false,
            )
            .unwrap()
            .with_runtime_config(EmbeddingTableRuntimeConfig {
                storage: EmbeddingTableStorage::Disk,
                cache_size_bytes: 0,
                resident_scales: false,
                worker_threads: workers,
            })
            .unwrap();

            let mut out = vec![0u8; ids.len() * row_bytes];
            // Warm up persistent worker pool on first call.
            store.gather_rows_into(0, &ids, &mut out).unwrap();

            let t0 = Instant::now();
            for _ in 0..3 {
                store.gather_rows_into(0, &ids, &mut out).unwrap();
            }
            let avg_us = t0.elapsed().as_micros() / 3;
            assert!(
                avg_us < 500_000,
                "expected < 500 ms for 2048-row F_NOCACHE gather (workers={workers}), got {avg_us} us"
            );
            outputs.push((workers, avg_us, out));
        }

        for &(workers, _us, ref out) in &outputs[1..] {
            assert_eq!(
                out, &outputs[0].2,
                "high-QD microbench parity mismatch for workers={workers}"
            );
        }
    }

    #[test]
    fn prefetch_rows_populates_row_cache_for_zero_disk_read_gather_and_respects_capacity() {
        let dir = temp_dir("prefetch_rows_cache");
        let _c = Cleanup(dir.clone());

        let rows = 512usize;
        let row_bytes = 192usize;
        let ref_data = make_reference_table(rows, row_bytes);
        let ple_path = dir.join("prefetch.table.ple");
        write_ple_shard(&ple_path, rows as u64, row_bytes, &ref_data).unwrap();
        let desc = EmbeddingTableDesc {
            id: 0,
            name: "prefetch.table".to_string(),
            rows: rows as u64,
            embedding_width: 192,
            row_bytes: row_bytes as u32,
            ..EmbeddingTableDesc::default()
        };

        // Cache holds 64 rows (16 sets * 4 ways).
        let cfg = EmbeddingTableRuntimeConfig {
            storage: EmbeddingTableStorage::Disk,
            cache_size_bytes: 64 * row_bytes as u64,
            resident_scales: false,
            worker_threads: 4,
        };
        let store = EmbeddingTableStore::open_explicit(
            vec![(desc.clone(), ple_path.clone())],
            64 * 1024,
            true,
        )
        .unwrap()
        .with_runtime_config(cfg)
        .unwrap();
        assert!(store.has_row_cache());
        assert!(store.has_row_cache_for(0));

        // 24 requested slots with heavy duplicates -> 10 unique rows.
        let ids: Vec<u64> = vec![
            400, 12, 511, 12, 0, 255, 77, 400, 199, 88, 3, 255, 199, 511, 400, 77, 1, 88, 3, 1, 0,
            12, 255, 77,
        ];
        // Prefetch from a background thread via zero-copy `clone_shared_tables()`.
        let shared = store.clone_shared_tables();
        let ids_bg = ids.clone();
        let prefetched = thread::spawn(move || shared.prefetch_rows(0, &ids_bg))
            .join()
            .unwrap()
            .unwrap();
        assert_eq!(prefetched, 10);
        let reads_after_prefetch = store.disk_reads();
        assert_eq!(reads_after_prefetch, 10);

        // Repeat prefetch on already-warm rows -> 0 newly cached, 0 disk reads.
        assert_eq!(store.prefetch_rows(0, &ids).unwrap(), 0);
        assert_eq!(store.disk_reads(), reads_after_prefetch);

        // Subsequent foreground `gather_rows_into` executes ZERO disk reads and returns exact bytes!
        let mut gathered = vec![0u8; ids.len() * row_bytes];
        let written = store.gather_rows_into(0, &ids, &mut gathered).unwrap();
        assert_eq!(written, ids.len() * row_bytes);
        assert_eq!(
            store.disk_reads(),
            reads_after_prefetch,
            "gather_rows_into after prefetch must issue 0 disk reads"
        );
        assert_eq!(store.row_cache(0).unwrap().hits(), ids.len() as u64);
        assert_eq!(store.row_cache(0).unwrap().misses(), 0);
        for (i, &rid) in ids.iter().enumerate() {
            assert_eq!(
                &gathered[i * row_bytes..(i + 1) * row_bytes],
                &ref_data[rid as usize * row_bytes..(rid as usize + 1) * row_bytes],
                "prefetched row {rid} parity mismatch"
            );
        }

        // Capacity cap: requesting 200 unique rows on a 16-row RowCache caps cleanly to 16 reads!
        let tiny_cfg = EmbeddingTableRuntimeConfig {
            storage: EmbeddingTableStorage::Disk,
            cache_size_bytes: 16 * row_bytes as u64, // 4 sets * 4 ways = 16 rows
            resident_scales: false,
            worker_threads: 4,
        };
        let tiny_store = EmbeddingTableStore::open_explicit(
            vec![(desc, ple_path)],
            64 * 1024,
            true,
        )
        .unwrap()
        .with_runtime_config(tiny_cfg)
        .unwrap();
        let many_ids: Vec<u64> = (0..200).collect();
        let capped = tiny_store.prefetch_rows(0, &many_ids).unwrap();
        assert_eq!(capped, 16);
        assert_eq!(tiny_store.disk_reads(), 16);
        // OOB row_id still fails closed.
        assert!(tiny_store.prefetch_rows(0, &[512]).is_err());
        // Unknown table_id fails closed.
        assert!(tiny_store.prefetch_rows(99, &[0]).is_err());
    }

    #[test]
    fn prefetch_rows_is_noop_when_row_cache_disabled_or_ram_storage() {
        let dir = temp_dir("prefetch_rows_noop");
        let _c = Cleanup(dir.clone());

        let rows = 64usize;
        let row_bytes = 128usize;
        let ref_data = make_reference_table(rows, row_bytes);
        let ple_path = dir.join("noop.table.ple");
        write_ple_shard(&ple_path, rows as u64, row_bytes, &ref_data).unwrap();
        let desc = simple_desc(0, "noop.table", rows as u64, 64);

        // 1. Disk storage with cache_size_bytes == 0 -> no-op (Ok(0), 0 disk reads).
        let store_nocache = EmbeddingTableStore::open_explicit(
            vec![(desc.clone(), ple_path.clone())],
            16 * 1024,
            true,
        )
        .unwrap()
        .with_runtime_config(EmbeddingTableRuntimeConfig {
            storage: EmbeddingTableStorage::Disk,
            cache_size_bytes: 0,
            resident_scales: false,
            worker_threads: 4,
        })
        .unwrap();
        assert!(!store_nocache.has_row_cache());
        assert_eq!(store_nocache.prefetch_rows(0, &[0, 5, 17, 63]).unwrap(), 0);
        assert_eq!(store_nocache.disk_reads(), 0);

        // 2. Ram storage -> no-op (Ok(0), 0 disk reads).
        let store_ram = EmbeddingTableStore::open_explicit(vec![(desc, ple_path)], 16 * 1024, true)
            .unwrap()
            .with_runtime_config(EmbeddingTableRuntimeConfig {
                storage: EmbeddingTableStorage::Ram,
                cache_size_bytes: 64 * 1024,
                resident_scales: false,
                worker_threads: 4,
            })
            .unwrap();
        assert!(!store_ram.has_row_cache());
        assert_eq!(store_ram.prefetch_rows(0, &[0, 5, 17, 63]).unwrap(), 0);
        assert_eq!(store_ram.disk_reads(), 0);
    }
}
