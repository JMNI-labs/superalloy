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

/// Read `(offset, slot_len)` entries in parallel across `worker_threads` into contiguous `dst`,
/// coalescing strictly contiguous runs into a single `pread` / `preadv`.
fn parallel_direct_read_rows(
    file: &DirectFile,
    offsets: &[u64],
    row_bytes: usize,
    dst: &mut [u8],
    worker_threads: usize,
) -> Result<(), ForgeError> {
    if offsets.is_empty() {
        return Ok(());
    }
    debug_assert_eq!(dst.len(), offsets.len() * row_bytes);

    let is_contiguous = offsets
        .windows(2)
        .all(|w| w[1] == w[0] + row_bytes as u64);

    if is_contiguous {
        if offsets.len() == 1 {
            file.pread_exact(offsets[0], dst)?;
        } else {
            let mut slices: Vec<&mut [u8]> = dst.chunks_exact_mut(row_bytes).collect();
            file.preadv_exact(offsets[0], &mut slices)?;
        }
        return Ok(());
    }

    let n_workers = worker_threads.min(offsets.len());
    if n_workers <= 1 {
        for (chunk, &off) in dst.chunks_exact_mut(row_bytes).zip(offsets.iter()) {
            file.pread_exact(off, chunk)?;
        }
        return Ok(());
    }

    let rows_per_worker = offsets.len().div_ceil(n_workers);
    let bytes_per_worker = rows_per_worker * row_bytes;
    let mut first_err: Option<ForgeError> = None;

    thread::scope(|scope| {
        let mut handles = Vec::with_capacity(n_workers);
        let mut rem_dst = dst;
        let mut off_start = 0usize;
        while !rem_dst.is_empty() && off_start < offsets.len() {
            let take_rows = rows_per_worker.min(offsets.len() - off_start);
            let take_bytes = (take_rows * row_bytes).min(bytes_per_worker);
            let (part_dst, rest_dst) = rem_dst.split_at_mut(take_bytes);
            rem_dst = rest_dst;
            let part_offs = &offsets[off_start..off_start + take_rows];
            off_start += take_rows;

            handles.push(scope.spawn(move || -> Result<(), ForgeError> {
                for (slot, &off) in part_dst.chunks_exact_mut(row_bytes).zip(part_offs.iter()) {
                    file.pread_exact(off, slot)?;
                }
                Ok(())
            }));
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

/// Zero-UMA-growth `F_NOCACHE` NVMe embedding table store with bounded pre-allocated staging
/// (`<= 8 MiB`), parallel deduped 3-phase [`RowCache`], optional `resident_scales`, optional
/// `EmbeddingTableStorage::Ram` residency, and recipe-free host n-gram row indexing.
pub struct EmbeddingTableStore {
    shards: HashMap<u32, EmbeddingTableShard>,
    row_caches: HashMap<u32, RowCache>,
    ram_tables: HashMap<u32, Vec<u8>>,
    resident_scales: HashMap<u32, Vec<u8>>,
    canonical_luts: HashMap<u32, Vec<i32>>,
    staging: Vec<u8>,
    miss_staging: Vec<u8>,
    /// Pre-allocated scratch for 3-phase deduped gather (zero steady-state allocations).
    offsets_scratch: Vec<u64>,
    miss_offsets_scratch: Vec<u64>,
    miss_dedup: HashMap<u64, usize>,
    unique_misses: Vec<(u64, u64, usize)>,
    dup_scatter: Vec<(usize, usize)>,
    disk_reads: u64,
    worker_threads: usize,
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
            shards,
            row_caches: HashMap::new(),
            ram_tables: HashMap::new(),
            resident_scales: HashMap::new(),
            canonical_luts: HashMap::new(),
            staging: vec![0u8; staging_bytes],
            miss_staging: vec![0u8; staging_bytes],
            offsets_scratch: Vec::with_capacity(256),
            miss_offsets_scratch: Vec::with_capacity(256),
            miss_dedup: HashMap::with_capacity(256),
            unique_misses: Vec::with_capacity(256),
            dup_scatter: Vec::with_capacity(256),
            disk_reads: 0,
            worker_threads: DEFAULT_PLE_WORKERS,
            runtime_config: EmbeddingTableRuntimeConfig {
                worker_threads: DEFAULT_PLE_WORKERS,
                ..EmbeddingTableRuntimeConfig::default()
            },
        })
    }

    pub fn with_worker_threads(mut self, threads: usize) -> Self {
        let clamped = threads.clamp(1, 16);
        self.worker_threads = clamped;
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
        self.worker_threads = cfg.worker_threads;
        self.runtime_config = cfg;
        self.row_caches.clear();
        self.ram_tables.clear();
        self.resident_scales.clear();

        if self.shards.is_empty() {
            return Ok(self);
        }

        match cfg.storage {
            EmbeddingTableStorage::Ram => {
                // Load entire table payloads into host RAM via F_NOCACHE pread.
                for (&id, shard) in &self.shards {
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
                    self.ram_tables.insert(id, buf);
                }
            }
            EmbeddingTableStorage::Disk => {
                if cfg.cache_size_bytes > 0 {
                    let per_table_budget = (cfg.cache_size_bytes as usize) / self.shards.len();
                    for (&id, shard) in &self.shards {
                        let table_bytes = (shard.desc.rows as usize).saturating_mul(shard.row_bytes);
                        let budget = per_table_budget.min(table_bytes);
                        if let Some(rc) = RowCache::new(budget, shard.row_bytes) {
                            self.row_caches.insert(id, rc);
                        }
                    }
                }
                if cfg.resident_scales {
                    for (&id, shard) in &self.shards {
                        if shard.scale_row_bytes == 0 {
                            continue;
                        }
                        let total_scale_bytes = usize::try_from(
                            shard
                                .desc
                                .rows
                                .checked_mul(shard.scale_row_bytes as u64)
                                .ok_or_else(|| {
                                    ForgeError::Capacity("resident_scales size overflow".to_string())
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
                            let off = shard.data_offset + (row_cursor as u64) * (shard.row_bytes as u64);
                            shard.file.pread_exact(off, &mut chunk_buf[..byte_len])?;
                            for r in 0..take {
                                let src_off = r * shard.row_bytes + data_part;
                                let dst_off = (row_cursor + r) * shard.scale_row_bytes;
                                scales[dst_off..dst_off + shard.scale_row_bytes]
                                    .copy_from_slice(&chunk_buf[src_off..src_off + shard.scale_row_bytes]);
                            }
                            row_cursor += take;
                        }
                        self.resident_scales.insert(id, scales);
                    }
                }
            }
        }
        Ok(self)
    }

    /// Register a canonical token lookup table (`raw_token_id -> canonical_id`) for `table_id`.
    pub fn set_canonical_lut(&mut self, table_id: u32, lut: Vec<i32>) {
        self.canonical_luts.insert(table_id, lut);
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
        self.canonical_luts.insert(table_id, lut);
        Ok(())
    }

    pub fn canonical_lut(&self, table_id: u32) -> Option<&[i32]> {
        self.canonical_luts.get(&table_id).map(Vec::as_slice)
    }

    /// Maximum n-gram order across all opened embedding tables (`1` for pure unigram / empty).
    pub fn max_ngram_order(&self) -> usize {
        self.shards
            .values()
            .map(|s| s.desc.ngram_max_order.max(1) as usize)
            .max()
            .unwrap_or(1)
    }

    /// Exact committed host RAM bytes across `RowCache`, `resident_scales`, `Ram` tables,
    /// `canonical_luts`, and pre-allocated staging buffers.
    pub fn host_ram_bytes(&self) -> u64 {
        let rc_bytes: u64 = self
            .row_caches
            .values()
            .map(|rc| rc.memory_bytes() as u64)
            .sum();
        let scales_bytes: u64 = self
            .resident_scales
            .values()
            .map(|v| v.len() as u64)
            .sum();
        let ram_table_bytes: u64 = self.ram_tables.values().map(|v| v.len() as u64).sum();
        let lut_bytes: u64 = self
            .canonical_luts
            .values()
            .map(|v| (v.len() * std::mem::size_of::<i32>()) as u64)
            .sum();
        let staging_bytes = (self.staging.len() + self.miss_staging.len()) as u64;
        rc_bytes
            .saturating_add(scales_bytes)
            .saturating_add(ram_table_bytes)
            .saturating_add(lut_bytes)
            .saturating_add(staging_bytes)
    }

    /// Total number of unique row reads issued to disk (for diagnostics & dedup verification).
    #[inline]
    pub fn disk_reads(&self) -> u64 {
        self.disk_reads
    }

    pub fn row_cache(&self, table_id: u32) -> Option<&RowCache> {
        self.row_caches.get(&table_id)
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
        self.shards.get(&table_id)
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
        let shard = self.shards.get(&table_id).ok_or_else(|| {
            ForgeError::Contract(format!("unknown PLE embedding table id {table_id}"))
        })?;
        let desc = &shard.desc;
        let lut = self.canonical_luts.get(&table_id).map(Vec::as_slice);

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
            let mut out = Vec::with_capacity(tokens.len());
            for &tok in tokens {
                if masked_token_ids.contains(&tok) {
                    out.push(0);
                } else {
                    let rid = canonicalize(tok, pad_canon);
                    if rid >= desc.rows {
                        return Err(ForgeError::InvalidRequest(format!(
                            "unigram row_id {rid} (from token {tok}) out of bounds for table `{}` (rows={})",
                            desc.name, desc.rows
                        )));
                    }
                    out.push(rid);
                }
            }
            return Ok(out);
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
        let heads_per_order = total_heads / num_orders;
        let keep_prefix = trailing_prefix.len().min(max_order - 1);
        let prefix_tail = &trailing_prefix[trailing_prefix.len() - keep_prefix..];

        let mut out = Vec::with_capacity(tokens.len() * total_heads);
        for (t, &raw_tok) in tokens.iter().enumerate() {
            if masked_token_ids.contains(&raw_tok) {
                for &off in &desc.head_offsets {
                    out.push(off);
                }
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
                    out.push((h % vocab) + offset);
                }
            }
        }
        Ok(out)
    }

    /// Gather full rows for `row_ids` into the pre-allocated staging buffer.
    ///
    /// - `EmbeddingTableStorage::Ram`: zero-I/O copy from resident host table.
    /// - `EmbeddingTableStorage::Disk` with `RowCache`: 3-phase pre-allocated gather:
    ///   (1) cache probe + in-batch miss dedup,
    ///   (2) parallel `F_NOCACHE` `pread`/`preadv` across `worker_threads` for unique misses only,
    ///   (3) `RowCache` insert + scatter to first & duplicate output slots.
    /// - `EmbeddingTableStorage::Disk` without `RowCache`: contiguous `pread`/`preadv` fast path,
    ///   else in-batch dedup + parallel `F_NOCACHE` `pread` across `worker_threads`.
    pub fn gather_rows(&mut self, table_id: u32, row_ids: &[u64]) -> Result<&[u8], ForgeError> {
        let shard = self.shards.get(&table_id).ok_or_else(|| {
            ForgeError::Contract(format!("unknown PLE embedding table id {table_id}"))
        })?;
        let row_bytes = shard.row_bytes;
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
        if row_ids.is_empty() {
            return Ok(&self.staging[..0]);
        }

        // Validate every row_id upfront before issuing any memory copy or I/O.
        self.offsets_scratch.clear();
        for &rid in row_ids {
            self.offsets_scratch.push(shard.row_offset(rid)?);
        }

        // Fast path 1: full RAM-resident table (`EmbeddingTableStorage::Ram`).
        if let Some(ram) = self.ram_tables.get(&table_id) {
            let dst = &mut self.staging[..total_bytes];
            for (idx, &rid) in row_ids.iter().enumerate() {
                let src_off = (rid as usize) * row_bytes;
                let dst_off = idx * row_bytes;
                dst[dst_off..dst_off + row_bytes].copy_from_slice(&ram[src_off..src_off + row_bytes]);
            }
            return Ok(&self.staging[..total_bytes]);
        }

        // Fast path 2: 3-phase parallel deduped `RowCache` gather.
        if self.row_caches.contains_key(&table_id) {
            self.miss_dedup.clear();
            self.unique_misses.clear();
            self.dup_scatter.clear();
            self.miss_offsets_scratch.clear();

            // Phase 1: probe RowCache into `self.staging` and dedup in-batch misses.
            {
                let rc = self.row_caches.get_mut(&table_id).expect("checked");
                let dst = &mut self.staging[..total_bytes];
                for (idx, (&rid, &off)) in row_ids
                    .iter()
                    .zip(self.offsets_scratch.iter())
                    .enumerate()
                {
                    let slot = &mut dst[idx * row_bytes..(idx + 1) * row_bytes];
                    if !rc.get(table_id, rid, slot) {
                        if let Some(&miss_idx) = self.miss_dedup.get(&rid) {
                            self.dup_scatter.push((idx, miss_idx));
                        } else {
                            let miss_idx = self.unique_misses.len();
                            self.miss_dedup.insert(rid, miss_idx);
                            self.unique_misses.push((rid, off, idx));
                            self.miss_offsets_scratch.push(off);
                        }
                    }
                }
            }

            // Phase 2: parallel F_NOCACHE pread/preadv for unique misses only into `miss_staging`.
            let unique_count = self.unique_misses.len();
            if unique_count > 0 {
                let miss_total = unique_count * row_bytes;
                let file_ref = &self.shards[&table_id].file;
                parallel_direct_read_rows(
                    file_ref,
                    &self.miss_offsets_scratch,
                    row_bytes,
                    &mut self.miss_staging[..miss_total],
                    self.worker_threads,
                )?;
                self.disk_reads = self.disk_reads.saturating_add(unique_count as u64);

                // Phase 3: insert unique misses into RowCache and scatter to first + duplicate slots.
                let rc = self.row_caches.get_mut(&table_id).expect("checked");
                let dst = &mut self.staging[..total_bytes];
                let miss_src = &self.miss_staging[..miss_total];
                for (miss_idx, &(rid, _off, first_slot_idx)) in
                    self.unique_misses.iter().enumerate()
                {
                    let src = &miss_src[miss_idx * row_bytes..(miss_idx + 1) * row_bytes];
                    rc.insert(table_id, rid, src);
                    dst[first_slot_idx * row_bytes..(first_slot_idx + 1) * row_bytes]
                        .copy_from_slice(src);
                }
                for &(dst_slot_idx, miss_idx) in &self.dup_scatter {
                    let src = &miss_src[miss_idx * row_bytes..(miss_idx + 1) * row_bytes];
                    dst[dst_slot_idx * row_bytes..(dst_slot_idx + 1) * row_bytes]
                        .copy_from_slice(src);
                }
            }
            return Ok(&self.staging[..total_bytes]);
        }

        // Fast path 3: no RowCache; check contiguous run first for single pread/preadv.
        let is_contiguous = self
            .offsets_scratch
            .windows(2)
            .all(|w| w[1] == w[0] + row_bytes as u64);
        if is_contiguous {
            let file_ref = &self.shards[&table_id].file;
            parallel_direct_read_rows(
                file_ref,
                &self.offsets_scratch,
                row_bytes,
                &mut self.staging[..total_bytes],
                1,
            )?;
            self.disk_reads = self.disk_reads.saturating_add(row_ids.len() as u64);
            return Ok(&self.staging[..total_bytes]);
        }

        // Non-contiguous without RowCache: dedup in-batch rows, parallel read unique rows, scatter.
        self.miss_dedup.clear();
        self.unique_misses.clear();
        self.dup_scatter.clear();
        self.miss_offsets_scratch.clear();

        for (idx, (&rid, &off)) in row_ids
            .iter()
            .zip(self.offsets_scratch.iter())
            .enumerate()
        {
            if let Some(&miss_idx) = self.miss_dedup.get(&rid) {
                self.dup_scatter.push((idx, miss_idx));
            } else {
                let miss_idx = self.unique_misses.len();
                self.miss_dedup.insert(rid, miss_idx);
                self.unique_misses.push((rid, off, idx));
                self.miss_offsets_scratch.push(off);
            }
        }

        let unique_count = self.unique_misses.len();
        let miss_total = unique_count * row_bytes;
        let file_ref = &self.shards[&table_id].file;
        parallel_direct_read_rows(
            file_ref,
            &self.miss_offsets_scratch,
            row_bytes,
            &mut self.miss_staging[..miss_total],
            self.worker_threads,
        )?;
        self.disk_reads = self.disk_reads.saturating_add(unique_count as u64);

        let dst = &mut self.staging[..total_bytes];
        let miss_src = &self.miss_staging[..miss_total];
        for (miss_idx, &(_rid, _off, first_slot_idx)) in self.unique_misses.iter().enumerate() {
            let src = &miss_src[miss_idx * row_bytes..(miss_idx + 1) * row_bytes];
            dst[first_slot_idx * row_bytes..(first_slot_idx + 1) * row_bytes].copy_from_slice(src);
        }
        for &(dst_slot_idx, miss_idx) in &self.dup_scatter {
            let src = &miss_src[miss_idx * row_bytes..(miss_idx + 1) * row_bytes];
            dst[dst_slot_idx * row_bytes..(dst_slot_idx + 1) * row_bytes].copy_from_slice(src);
        }

        Ok(&self.staging[..total_bytes])
    }

    /// Gather per-row scale slices (`scale_row_bytes`) for `row_ids` into `self.staging`.
    ///
    /// Serves directly from host RAM with zero disk I/O when `resident_scales` or
    /// `EmbeddingTableStorage::Ram` is active; otherwise issues deduped parallel `F_NOCACHE` reads.
    pub fn gather_scales(&mut self, table_id: u32, row_ids: &[u64]) -> Result<&[u8], ForgeError> {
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
        if total_bytes > self.staging.len() {
            return Err(ForgeError::Capacity(format!(
                "PLE scale gather requires {total_bytes} B > staging capacity {} B",
                self.staging.len()
            )));
        }
        if row_ids.is_empty() {
            return Ok(&self.staging[..0]);
        }

        self.offsets_scratch.clear();
        for &rid in row_ids {
            self.offsets_scratch.push(shard.scale_offset(rid)?);
        }

        if let Some(scales) = self.resident_scales.get(&table_id) {
            let dst = &mut self.staging[..total_bytes];
            for (idx, &rid) in row_ids.iter().enumerate() {
                let src_off = (rid as usize) * scale_bytes;
                let dst_off = idx * scale_bytes;
                dst[dst_off..dst_off + scale_bytes]
                    .copy_from_slice(&scales[src_off..src_off + scale_bytes]);
            }
            return Ok(&self.staging[..total_bytes]);
        }

        if let Some(ram) = self.ram_tables.get(&table_id) {
            let dst = &mut self.staging[..total_bytes];
            for (idx, &rid) in row_ids.iter().enumerate() {
                let src_off = (rid as usize) * row_bytes + data_part;
                let dst_off = idx * scale_bytes;
                dst[dst_off..dst_off + scale_bytes]
                    .copy_from_slice(&ram[src_off..src_off + scale_bytes]);
            }
            return Ok(&self.staging[..total_bytes]);
        }

        // Disk fallback: deduped parallel direct reads of trailing scale slices.
        self.miss_dedup.clear();
        self.unique_misses.clear();
        self.dup_scatter.clear();
        self.miss_offsets_scratch.clear();
        for (idx, (&rid, &off)) in row_ids
            .iter()
            .zip(self.offsets_scratch.iter())
            .enumerate()
        {
            if let Some(&miss_idx) = self.miss_dedup.get(&rid) {
                self.dup_scatter.push((idx, miss_idx));
            } else {
                let miss_idx = self.unique_misses.len();
                self.miss_dedup.insert(rid, miss_idx);
                self.unique_misses.push((rid, off, idx));
                self.miss_offsets_scratch.push(off);
            }
        }
        let unique_count = self.unique_misses.len();
        let miss_total = unique_count * scale_bytes;
        let file_ref = &self.shards[&table_id].file;
        parallel_direct_read_rows(
            file_ref,
            &self.miss_offsets_scratch,
            scale_bytes,
            &mut self.miss_staging[..miss_total],
            self.worker_threads,
        )?;
        self.disk_reads = self.disk_reads.saturating_add(unique_count as u64);

        let dst = &mut self.staging[..total_bytes];
        let miss_src = &self.miss_staging[..miss_total];
        for (miss_idx, &(_rid, _off, first_slot_idx)) in self.unique_misses.iter().enumerate() {
            let src = &miss_src[miss_idx * scale_bytes..(miss_idx + 1) * scale_bytes];
            dst[first_slot_idx * scale_bytes..(first_slot_idx + 1) * scale_bytes]
                .copy_from_slice(src);
        }
        for &(dst_slot_idx, miss_idx) in &self.dup_scatter {
            let src = &miss_src[miss_idx * scale_bytes..(miss_idx + 1) * scale_bytes];
            dst[dst_slot_idx * scale_bytes..(dst_slot_idx + 1) * scale_bytes].copy_from_slice(src);
        }
        Ok(&self.staging[..total_bytes])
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
            (rows * scale_row_bytes + 2 * 4096) as u64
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
            (rows * row_bytes + 2 * 4096) as u64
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
    }
}
