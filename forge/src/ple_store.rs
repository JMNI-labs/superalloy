//! `F_NOCACHE` NVMe `EmbeddingTableStore` for zero-UMA-growth SSD Per-Layer Embedding (PLE)
//! and multi-head n-gram embedding table streaming.
//!
//! Opens 16 KiB-aligned `.ple` (`SUPLE001`) or `.safetensors` embedding table shards declared in
//! `ServingContract.embedding_tables` via `superalloy_flux::DirectFile` (`F_NOCACHE` +
//! `F_RDAHEAD=0`), validates bounds/alignment/signed `shard_sha256`, supports `Disk` (with
//! 3-phase parallel deduped `RowCache` and optional `resident_scales`) and `Ram` storage modes,
//! provides recipe-free host unigram / multi-head XOR n-gram `compute_row_ids`, and reports
//! exact committed `host_ram_bytes()` for UMA budget accounting.

use std::collections::HashMap;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard};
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
    /// Disk gather workers per embedding table (`1 | 2 | 4 | 8`; default `1` on macOS/Linux).
    pub worker_threads: usize,
}

impl Default for EmbeddingTableRuntimeConfig {
    fn default() -> Self {
        Self {
            storage: EmbeddingTableStorage::Disk,
            cache_size_bytes: 1024 * 1024 * 1024, // 1 GiB UMA default
            resident_scales: false,               // UMA default
            worker_threads: 1,
        }
    }
}

impl EmbeddingTableRuntimeConfig {
    pub fn validate(&self) -> Result<(), ForgeError> {
        if !matches!(self.worker_threads, 1 | 2 | 4 | 8) {
            return Err(ForgeError::InvalidRequest(format!(
                "embedding table workers must be 1, 2, 4, or 8 (got {})",
                self.worker_threads
            )));
        }
        Ok(())
    }
}

/// Hard ceiling on the pre-allocated PLE staging buffer (`8 MiB`), enforcing zero UMA growth.
pub const MAX_PLE_STAGING_BYTES: usize = 8 * 1024 * 1024;
/// Default worker thread count for parallel `F_NOCACHE` scattered row gathers.
pub const DEFAULT_PLE_WORKERS: usize = 4;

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
    fn is_empty(&self) -> bool {
        self.as_slice().is_empty()
    }
}

/// Read unique `(row_id, file_offset, dst_slot_idx)` entries (strictly ascending `dst_slot_idx`)
/// directly into their disjoint destination slots in `dst` via `F_NOCACHE` `pread(2)`.
///
/// - `0` entries: no-op.
/// - `1` entry: inline `pread_exact` (zero thread spawn).
/// - Contiguous file offsets and destination slots: single coalesced `pread_exact`.
/// - Scattered with `worker_threads <= 1`: inline loop (zero thread spawn).
/// - Scattered with `worker_threads >= 2`: calling thread runs chunk 0 while `n_workers - 1`
///   scoped workers execute concurrent `pread_exact` calls on disjoint slices of `dst`.
fn parallel_direct_read_miss_slots(
    file: &DirectFile,
    unique_misses: &[(u64, u64, usize)],
    row_bytes: usize,
    dst: &mut [u8],
    worker_threads: usize,
) -> Result<(), ForgeError> {
    if unique_misses.is_empty() {
        return Ok(());
    }
    if unique_misses.len() == 1 {
        let (_rid, off, slot) = unique_misses[0];
        let dst_off = slot * row_bytes;
        file.pread_exact(off, &mut dst[dst_off..dst_off + row_bytes])?;
        return Ok(());
    }

    let is_contiguous = unique_misses
        .windows(2)
        .all(|w| w[1].1 == w[0].1 + row_bytes as u64 && w[1].2 == w[0].2 + 1);
    if is_contiguous {
        let start_byte = unique_misses[0].2 * row_bytes;
        let total_bytes = unique_misses.len() * row_bytes;
        file.pread_exact(
            unique_misses[0].1,
            &mut dst[start_byte..start_byte + total_bytes],
        )?;
        return Ok(());
    }

    let n_workers = worker_threads.min(unique_misses.len());
    if n_workers <= 1 {
        for &(_rid, off, slot) in unique_misses {
            let dst_off = slot * row_bytes;
            file.pread_exact(off, &mut dst[dst_off..dst_off + row_bytes])?;
        }
        return Ok(());
    }

    fn read_miss_chunk(
        file: &DirectFile,
        chunk: &[(u64, u64, usize)],
        base_slot: usize,
        row_bytes: usize,
        part_dst: &mut [u8],
    ) -> Result<(), ForgeError> {
        for &(_rid, off, slot) in chunk {
            let local_off = (slot - base_slot) * row_bytes;
            file.pread_exact(off, &mut part_dst[local_off..local_off + row_bytes])?;
        }
        Ok(())
    }

    let rows_per_worker = unique_misses.len().div_ceil(n_workers);
    let mut first_err: Option<ForgeError> = None;

    let first_base_slot = unique_misses[0].2;
    let first_end = rows_per_worker.min(unique_misses.len());
    let first_chunk = &unique_misses[..first_end];

    let (_, tail_dst) = dst.split_at_mut(first_base_slot * row_bytes);
    let (first_dst, mut rem_dst) = if first_end < unique_misses.len() {
        let next_base = unique_misses[first_end].2;
        tail_dst.split_at_mut((next_base - first_base_slot) * row_bytes)
    } else {
        (tail_dst, &mut [][..])
    };

    thread::scope(|scope| {
        let mut handles = Vec::with_capacity(n_workers.saturating_sub(1));
        let mut cursor = first_end;
        while cursor < unique_misses.len() {
            let chunk_end = (cursor + rows_per_worker).min(unique_misses.len());
            let chunk = &unique_misses[cursor..chunk_end];
            let base_slot = chunk[0].2;
            let part_dst = if chunk_end < unique_misses.len() {
                let next_base = unique_misses[chunk_end].2;
                let (part, rest) = rem_dst.split_at_mut((next_base - base_slot) * row_bytes);
                rem_dst = rest;
                part
            } else {
                std::mem::take(&mut rem_dst)
            };
            cursor = chunk_end;

            handles.push(scope.spawn(move || -> Result<(), ForgeError> {
                read_miss_chunk(file, chunk, base_slot, row_bytes, part_dst)
            }));
        }

        // Execute chunk 0 on the calling thread while worker threads are already in-flight.
        if let Err(e) = read_miss_chunk(file, first_chunk, first_base_slot, row_bytes, first_dst) {
            first_err = Some(e);
        }

        for h in handles {
            match h.join() {
                Ok(Ok(())) => {}
                Ok(Err(e)) => {
                    if first_err.is_none() {
                        first_err = Some(e);
                    }
                }
                Err(_) => {
                    if first_err.is_none() {
                        first_err = Some(ForgeError::Io(std::io::Error::other(
                            "PLE gather worker panicked",
                        )));
                    }
                }
            }
        }
    });

    if let Some(e) = first_err {
        return Err(e);
    }
    Ok(())
}

/// Shared, thread-safe (`Sync`) table storage backing [`EmbeddingTableStore`] so multiple tables
/// can be indexed and gathered concurrently via `&self` without blocking disk I/O behind locks.
struct StoreTables {
    shards: HashMap<u32, EmbeddingTableShard>,
    row_caches: HashMap<u32, Mutex<RowCache>>,
    ram_tables: HashMap<u32, Vec<u8>>,
    resident_scales: HashMap<u32, Vec<u8>>,
    canonical_luts: HashMap<u32, Vec<i32>>,
    disk_reads: AtomicU64,
    worker_threads: usize,
}

impl StoreTables {
    fn row_ids_per_token(&self, table_id: u32) -> Result<usize, ForgeError> {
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

    fn compute_row_ids_into_slice(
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
                let unique_slice = unique_misses.as_slice();
                parallel_direct_read_miss_slots(
                    &shard.file,
                    unique_slice,
                    row_bytes,
                    dst,
                    self.worker_threads,
                )?;
                self.disk_reads
                    .fetch_add(unique_slice.len() as u64, Ordering::Relaxed);

                // Phase 3a: lock briefly to insert fetched unique rows into RowCache.
                {
                    let mut rc = rc_mutex.lock().unwrap_or_else(|e| e.into_inner());
                    for &(rid, _off, first_slot_idx) in unique_slice {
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

        let unique_slice = unique_misses.as_slice();
        parallel_direct_read_miss_slots(
            &shard.file,
            unique_slice,
            row_bytes,
            dst,
            self.worker_threads,
        )?;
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

        let unique_slice = unique_misses.as_slice();
        parallel_direct_read_miss_slots(
            &shard.file,
            unique_slice,
            scale_bytes,
            dst,
            self.worker_threads,
        )?;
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
    tables: StoreTables,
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
            tables: StoreTables {
                shards,
                row_caches: HashMap::new(),
                ram_tables: HashMap::new(),
                resident_scales: HashMap::new(),
                canonical_luts: HashMap::new(),
                disk_reads: AtomicU64::new(0),
                worker_threads: DEFAULT_PLE_WORKERS,
            },
            staging: vec![0u8; staging_bytes],
            runtime_config: EmbeddingTableRuntimeConfig {
                worker_threads: DEFAULT_PLE_WORKERS,
                ..EmbeddingTableRuntimeConfig::default()
            },
        })
    }

    pub fn with_worker_threads(mut self, threads: usize) -> Self {
        let clamped = threads.clamp(1, 16);
        self.tables.worker_threads = clamped;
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
        self.tables.worker_threads = cfg.worker_threads;
        self.runtime_config = cfg;
        self.tables.row_caches.clear();
        self.tables.ram_tables.clear();
        self.tables.resident_scales.clear();

        if self.tables.shards.is_empty() {
            return Ok(self);
        }

        match cfg.storage {
            EmbeddingTableStorage::Ram => {
                // Load entire table payloads into host RAM via F_NOCACHE pread.
                for (&id, shard) in &self.tables.shards {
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
                    self.tables.ram_tables.insert(id, buf);
                }
            }
            EmbeddingTableStorage::Disk => {
                if cfg.cache_size_bytes > 0 {
                    let per_table_budget =
                        (cfg.cache_size_bytes as usize) / self.tables.shards.len();
                    for (&id, shard) in &self.tables.shards {
                        let table_bytes =
                            (shard.desc.rows as usize).saturating_mul(shard.row_bytes);
                        let budget = per_table_budget.min(table_bytes);
                        if let Some(rc) = RowCache::new(budget, shard.row_bytes) {
                            self.tables.row_caches.insert(id, Mutex::new(rc));
                        }
                    }
                }
                if cfg.resident_scales {
                    for (&id, shard) in &self.tables.shards {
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
                        self.tables.resident_scales.insert(id, scales);
                    }
                }
            }
        }
        Ok(self)
    }

    /// Register a canonical token lookup table (`raw_token_id -> canonical_id`) for `table_id`.
    pub fn set_canonical_lut(&mut self, table_id: u32, lut: Vec<i32>) {
        self.tables.canonical_luts.insert(table_id, lut);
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
        self.tables.canonical_luts.insert(table_id, lut);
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

        for worker_threads in [1usize, 4usize] {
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
}
