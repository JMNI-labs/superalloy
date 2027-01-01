//! `F_NOCACHE` NVMe `EmbeddingTableStore` for zero-UMA-growth SSD Per-Layer Embedding (PLE)
//! and multi-head n-gram embedding table streaming.
//!
//! Opens 16 KiB-aligned `.ple` (`SUPLE001` uncompressed or `SUPLE002` bit-exact lossless
//! compressed) or `.safetensors` embedding table shards declared in
//! `ServingContract.embedding_tables` via `superalloy_flux::DirectFile` (`F_NOCACHE` +
//! `F_RDAHEAD=0`), validates bounds/alignment/signed `shard_sha256`, supports `Disk` (with
//! 3-phase parallel deduped `RowCache`, optional `resident_scales`, and optional zero-JIT
//! Metal 4 GPU `ple_lossless_decode` dispatch with bit-exact CPU fallback) and `Ram` storage
//! modes, provides recipe-free host unigram / multi-head XOR n-gram `compute_row_ids`, and
//! reports exact committed `host_ram_bytes()` for UMA budget accounting.

use std::cell::RefCell;
use std::collections::{HashMap, VecDeque};
use std::hash::{BuildHasherDefault, Hasher};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock};
use std::thread;

use sha2::{Digest, Sha256};
use superalloy_flux::{align_up, set_current_thread_qos, DirectFile, ThreadQosClass, PAGE_SIZE_BYTES};
use superalloy_ingot::proto::{
    Allocation, EmbeddingTableDesc, FrontendAsset, ServingContract, ValueSource,
};
use superalloy_ingot::SafetensorsFile;
use superalloy_quench::{
    Archive, ArgBinding, BarrierMode, Buffer, CommandAllocator, CommandBuffer, Device, Pipeline,
    Program, Queue, ResidencySet, SharedEvent,
};

/// Fast non-cryptographic 64-bit hasher for `u64` row-ID deduplication (zero extra crate deps).
#[derive(Default)]
struct FxHasher(u64);

impl Hasher for FxHasher {
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0.rotate_left(5) ^ u64::from(b)).wrapping_mul(0x517c_c1b7_2722_0a95);
        }
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.0 = (self.0.rotate_left(5) ^ i).wrapping_mul(0x517c_c1b7_2722_0a95);
    }

    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
}

type FxHashMap<K, V> = HashMap<K, V, BuildHasherDefault<FxHasher>>;

/// Precomputed exact divide-free modulo (`h % d`) for `u64` using 128-bit `umulh` + shift.
///
/// Provably exact for all `h in 0..=u64::MAX` and all `d >= 1`:
/// - `d == 1`: always `0`
/// - `d` power-of-two: single bitmask `h & (d - 1)`
/// - general `d >= 2`: `sh = 63 - d.leading_zeros()`, `m = floor(2^(64 + sh) / d) < 2^64`,
///   `q_lo = ((u128::from(h) * u128::from(m)) >> (64 + sh)) as u64` satisfies
///   `floor(h / d) - 1 <= q_lo <= floor(h / d)`, so `r = h - q_lo * d` lies in `[0, 2*d - 1]`
///   and one conditional subtract yields exact `h % d`.
#[derive(Debug, Clone, Copy)]
enum FastModU64 {
    Zero,
    One,
    Pow2Mask(u64),
    General { d: u64, mult: u64, shift: u32 },
}

impl FastModU64 {
    #[inline]
    fn new(d: u64) -> Self {
        if d == 0 {
            Self::Zero
        } else if d == 1 {
            Self::One
        } else if d.is_power_of_two() {
            Self::Pow2Mask(d - 1)
        } else {
            let sh = 63 - d.leading_zeros();
            let shift = 64 + sh;
            let mult = ((1u128 << shift) / u128::from(d)) as u64;
            Self::General { d, mult, shift }
        }
    }

    #[inline]
    fn rem(self, h: u64) -> u64 {
        match self {
            Self::Zero => 0,
            Self::One => 0,
            Self::Pow2Mask(mask) => h & mask,
            Self::General { d, mult, shift } => {
                let q_lo = ((u128::from(h) * u128::from(mult)) >> shift) as u64;
                let r = h.wrapping_sub(q_lo.wrapping_mul(d));
                if r >= d {
                    r - d
                } else {
                    r
                }
            }
        }
    }
}

pub use superalloy_ingot::ple::{
    verify_suple002_sha256, write_ple_shard, write_suple002_compressed,
    write_suple002_from_encoded, PleFile, PleFileHeader, PleHeader, PleShardWriter, Suple002Codec,
    Suple002Header, Suple002Lut, Suple002TableMeta, Suple002Writer, PLE_ALIGNMENT_BYTES,
    PLE_FORMAT_VERSION, PLE_MAGIC, SUPLE002_FORMAT_VERSION, SUPLE002_GUARD_BYTES, SUPLE002_MAGIC,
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
    /// Disk gather workers per embedding table (`1 | 2 | 4 | 8 | 16 | 32 | 64`; default `8`).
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
        if !matches!(self.worker_threads, 1 | 2 | 4 | 8 | 16 | 32 | 64) {
            return Err(ForgeError::InvalidRequest(format!(
                "embedding table workers must be 1, 2, 4, 8, 16, 32, or 64 (got {})",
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
/// Apple APFS / NVMe block size (`4 KiB`) for zero-bounce `F_NOCACHE` direct DMA `pread(2)`.
const APFS_BLOCK_BYTES: usize = 4096;
/// Upper bound on persistent background gather threads owned by a single [`EmbeddingTableStore`].
const MAX_GATHER_POOL_THREADS: usize = 128;
/// Maximum transient host buffer size (`8 MiB`) per interleaved `prefetch_multi` / `prefetch_rows`
/// wave to keep async next-chunk prefetching strictly bounded in host RAM without truncating
/// any table's misses.
const PREFETCH_WAVE_BYTES: usize = 8 * 1024 * 1024;
/// Maximum LBA-sorted misses stolen per atomic work-stealing micro-batch in [`GatherWorkerPool`].
const WORK_STEAL_MICRO_BATCH: usize = 64;
/// Minimum total rows across multiple tables to fan out CPU Phase 1 / LBA Sort / Phase 3 across
/// parallel scoped threads (avoids thread-scope overhead on tiny decode batches).
const PAR_TABLE_MIN_ROWS: usize = 512;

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
    head_fast_mods: Vec<FastModU64>,
    suple002: Option<Arc<Suple002TableMeta>>,
    file: DirectFile,
}

impl EmbeddingTableShard {
    /// Open and validate a `.ple` (`SUPLE001` or `SUPLE002`) or `.safetensors` embedding shard
    /// with `F_NOCACHE` + `F_RDAHEAD=0`.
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
        let parsed_hdr = PleFileHeader::decode(&hdr_buf)?;
        let hdr_rows = parsed_hdr.rows();
        let hdr_row_bytes = parsed_hdr.row_bytes();
        let hdr_sha256 = parsed_hdr.sha256();

        if hdr_rows != desc.rows {
            return Err(ForgeError::Contract(format!(
                "PLE shard `{}` rows {hdr_rows} != contract rows {}",
                desc.name, desc.rows
            )));
        }
        if desc.row_bytes > 0 {
            if hdr_row_bytes != u64::from(desc.row_bytes) {
                return Err(ForgeError::Contract(format!(
                    "PLE shard `{}` row_bytes {hdr_row_bytes} != contract row_bytes {}",
                    desc.name, desc.row_bytes
                )));
            }
        } else {
            let min_row_bytes = u64::from(desc.embedding_width);
            if hdr_row_bytes < min_row_bytes {
                return Err(ForgeError::Contract(format!(
                    "PLE shard `{}` row_bytes {hdr_row_bytes} < embedding_width {}",
                    desc.name, desc.embedding_width
                )));
            }
        }
        let scale_row_bytes = desc.scale_row_bytes as usize;
        if scale_row_bytes > 0 && (scale_row_bytes as u64) >= hdr_row_bytes {
            return Err(ForgeError::Contract(format!(
                "PLE shard `{}` scale_row_bytes {scale_row_bytes} >= row_bytes {hdr_row_bytes}",
                desc.name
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
            if hdr_sha256.as_slice() != desc.shard_sha256.as_slice() {
                return Err(ForgeError::Contract(format!(
                    "PLE shard `{}` header SHA-256 does not match signed contract shard_sha256",
                    desc.name
                )));
            }
        }

        let head_fast_mods: Vec<FastModU64> = desc
            .head_vocab_sizes
            .iter()
            .map(|&v| FastModU64::new(v))
            .collect();

        match parsed_hdr {
            PleFileHeader::V1(hdr) => {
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
                    verify_file_sha256(
                        &file,
                        hdr.data_offset,
                        payload_bytes,
                        &hdr.sha256,
                        &desc.name,
                    )?;
                }
                Ok(Self {
                    desc,
                    path,
                    row_bytes: hdr.row_bytes as usize,
                    scale_row_bytes,
                    data_offset: hdr.data_offset,
                    file_len,
                    sha256: Some(hdr.sha256),
                    head_fast_mods,
                    suple002: None,
                    file,
                })
            }
            PleFileHeader::V2(hdr) => {
                let meta = Suple002TableMeta::read_from_file(&file, file_len, hdr)?;
                if verify_checksum {
                    verify_suple002_sha256(&file, &meta)?;
                }
                Ok(Self {
                    desc,
                    path,
                    row_bytes: hdr.row_bytes as usize,
                    scale_row_bytes,
                    data_offset: hdr.data_offset,
                    file_len,
                    sha256: Some(hdr.sha256),
                    head_fast_mods,
                    suple002: Some(Arc::new(meta)),
                    file,
                })
            }
        }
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

        let head_fast_mods: Vec<FastModU64> = desc
            .head_vocab_sizes
            .iter()
            .map(|&v| FastModU64::new(v))
            .collect();

        Ok(Self {
            desc,
            path,
            row_bytes,
            scale_row_bytes,
            data_offset: abs_offset,
            file_len,
            sha256: expected_sha,
            head_fast_mods,
            suple002: None,
            file,
        })
    }

    #[inline]
    pub fn is_nocache(&self) -> bool {
        self.file.is_nocache()
    }

    #[inline]
    pub fn is_suple002(&self) -> bool {
        self.suple002.is_some()
    }

    #[inline]
    pub fn suple002_meta(&self) -> Option<&Suple002TableMeta> {
        self.suple002.as_deref()
    }

    #[inline]
    pub fn metadata_ram_bytes(&self) -> usize {
        self.suple002
            .as_ref()
            .map(|m| m.metadata_ram_bytes())
            .unwrap_or(0)
    }

    #[inline]
    pub fn payload_bytes(&self) -> Result<u64, ForgeError> {
        if let Some(meta) = &self.suple002 {
            return Ok(meta.header.payload_bytes);
        }
        self.desc
            .rows
            .checked_mul(self.row_bytes as u64)
            .ok_or_else(|| ForgeError::Capacity("PLE payload size overflow".to_string()))
    }

    /// Validate that `row_id` is within bounds for this shard (`SUPLE001`, `SUPLE002`, or `.safetensors`).
    #[inline]
    pub fn validate_row_id(&self, row_id: u64) -> Result<(), ForgeError> {
        if row_id >= self.desc.rows {
            return Err(ForgeError::InvalidRequest(format!(
                "PLE row_id {row_id} out of bounds for table `{}` (rows={})",
                self.desc.name, self.desc.rows
            )));
        }
        Ok(())
    }

    /// Validate that `row_id` is within bounds and that this shard declares `scale_row_bytes > 0`.
    #[inline]
    pub fn validate_scale_row_id(&self, row_id: u64) -> Result<(), ForgeError> {
        if self.scale_row_bytes == 0 {
            return Err(ForgeError::Contract(format!(
                "table `{}` does not declare scale_row_bytes",
                self.desc.name
            )));
        }
        self.validate_row_id(row_id)
    }

    /// Byte offset of fixed-stride row `row_id` (`SUPLE001` / `.safetensors` only).
    ///
    /// Returns `Err(ForgeError::Contract)` for `SUPLE002` compressed shards, which are
    /// block-addressed via [`Suple002TableMeta::resolve_row`] + [`Suple002TableMeta::block_file_span`].
    #[inline]
    pub fn row_offset(&self, row_id: u64) -> Result<u64, ForgeError> {
        self.validate_row_id(row_id)?;
        if self.suple002.is_some() {
            return Err(ForgeError::Contract(format!(
                "SUPLE002 compressed table `{}` is block-addressed and has no fixed-stride row_offset",
                self.desc.name
            )));
        }
        let rel = row_id
            .checked_mul(self.row_bytes as u64)
            .ok_or_else(|| ForgeError::Capacity("PLE row offset overflow".to_string()))?;
        self.data_offset
            .checked_add(rel)
            .ok_or_else(|| ForgeError::Capacity("PLE absolute offset overflow".to_string()))
    }

    /// Byte offset of fixed-stride trailing scales for `row_id` (`SUPLE001` / `.safetensors` only).
    ///
    /// Returns `Err(ForgeError::Contract)` for `SUPLE002` compressed shards.
    #[inline]
    pub fn scale_offset(&self, row_id: u64) -> Result<u64, ForgeError> {
        self.validate_scale_row_id(row_id)?;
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

/// 4-bit saturating frequency mask packed into `RowCacheSet::meta[way]`.
const ROW_CACHE_FREQ_MASK: u8 = 0x0F;
/// 1-bit `prefetch_pending` flag packed into `RowCacheSet::meta[way]` (bit 4).
const ROW_CACHE_PREFETCH_PENDING_BIT: u8 = 0x10;

/// Apple-Silicon 128-byte cache-line-aligned 4-way set metadata (`#1201`) with packed 4-bit
/// saturating frequency counter + 1-bit `prefetch_pending` protection per way (zero extra RAM).
#[repr(C, align(128))]
#[derive(Debug, Clone, Copy)]
struct RowCacheSet {
    keys: [u64; ROW_CACHE_SET_WAYS],
    table_ids: [u32; ROW_CACHE_SET_WAYS],
    lrus: [u32; ROW_CACHE_SET_WAYS],
    valid_mask: u8,
    /// Per-way metadata: bits `0..=3` = 4-bit saturating frequency (`0..=15`),
    /// bit `4` = `prefetch_pending` (1 when prefetched and not yet consumed by demand `get`).
    meta: [u8; ROW_CACHE_SET_WAYS],
    _pad: [u8; 59],
}

impl Default for RowCacheSet {
    fn default() -> Self {
        Self {
            keys: [0; ROW_CACHE_SET_WAYS],
            table_ids: [0; ROW_CACHE_SET_WAYS],
            lrus: [0; ROW_CACHE_SET_WAYS],
            valid_mask: 0,
            meta: [0; ROW_CACHE_SET_WAYS],
            _pad: [0; 59],
        }
    }
}

/// Set-associative RAM row cache for SSD-backed embedding tables (`#1201`),
/// using 128-byte Apple-Silicon-cache-line-aligned sets, divide-free fast-range indexing,
/// exact metadata+payload UMA budgeting, and HyperFlare frequency + prefetch-pending eviction.
pub struct RowCache {
    sets: Vec<RowCacheSet>,
    data: Vec<u8>,
    row_bytes: usize,
    clock: u32,
    last_decay_clock: u32,
    decay_interval: u32,
    hits: u64,
    misses: u64,
}

impl RowCache {
    /// Create a pre-allocated [`RowCache`] strictly bounded to `budget_bytes` (counting both row
    /// payload bytes and `size_of::<RowCacheSet>() / 4` per-row metadata bytes).
    pub fn new(budget_bytes: usize, row_bytes: usize) -> Option<Self> {
        if budget_bytes == 0 || row_bytes == 0 {
            return None;
        }
        let set_overhead_per_row = std::mem::size_of::<RowCacheSet>() / ROW_CACHE_SET_WAYS;
        let bytes_per_row_total = row_bytes.checked_add(set_overhead_per_row)?;
        let max_rows = budget_bytes / bytes_per_row_total;
        let num_sets = max_rows / ROW_CACHE_SET_WAYS;
        if num_sets == 0 {
            return None;
        }
        let total_slots = num_sets.checked_mul(ROW_CACHE_SET_WAYS)?;
        let data_bytes = total_slots.checked_mul(row_bytes)?;
        let decay_interval = total_slots
            .saturating_mul(16)
            .clamp(256, u32::MAX as usize) as u32;
        Some(Self {
            sets: vec![RowCacheSet::default(); num_sets],
            data: vec![0u8; data_bytes],
            row_bytes,
            clock: 1,
            last_decay_clock: 1,
            decay_interval,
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

    /// Halve all 4-bit frequency counters while preserving `prefetch_pending` so stale hot rows
    /// decay gracefully across workload shifts.
    #[cold]
    fn decay_frequencies(&mut self) {
        for set in &mut self.sets {
            for m in &mut set.meta {
                let pending = *m & ROW_CACHE_PREFETCH_PENDING_BIT;
                let freq = (*m & ROW_CACHE_FREQ_MASK) >> 1;
                *m = pending | freq;
            }
        }
        self.last_decay_clock = self.clock;
    }

    #[inline]
    fn advance_clock(&mut self) -> u32 {
        self.clock = self.clock.wrapping_add(1);
        if self.clock == 0 || self.clock.wrapping_sub(self.last_decay_clock) >= self.decay_interval {
            self.decay_frequencies();
        }
        self.clock
    }

    /// Look up `(table_id, row_id)` and copy into `dst` on hit.
    pub fn get(&mut self, table_id: u32, row_id: u64, dst: &mut [u8]) -> bool {
        debug_assert_eq!(dst.len(), self.row_bytes);
        let hash = row_cache_hash(table_id, row_id);
        let set_idx = fast_range_index(hash, self.sets.len());
        let mut hit_way = None;
        {
            let set = &self.sets[set_idx];
            for way in 0..ROW_CACHE_SET_WAYS {
                if (set.valid_mask & (1u8 << way)) != 0
                    && set.table_ids[way] == table_id
                    && set.keys[way] == row_id
                {
                    hit_way = Some(way);
                    break;
                }
            }
        }
        if let Some(way) = hit_way {
            let now = self.advance_clock();
            let set = &mut self.sets[set_idx];
            set.lrus[way] = now;
            // Increment 4-bit saturating frequency counter and clear `prefetch_pending`.
            let next_freq = ((set.meta[way] & ROW_CACHE_FREQ_MASK) + 1).min(ROW_CACHE_FREQ_MASK);
            set.meta[way] = next_freq;
            let slot = set_idx * ROW_CACHE_SET_WAYS + way;
            let off = slot * self.row_bytes;
            dst.copy_from_slice(&self.data[off..off + self.row_bytes]);
            self.hits += 1;
            return true;
        }
        self.misses += 1;
        false
    }

    /// Check whether `(table_id, row_id)` is already resident in the cache without copying
    /// payload bytes or altering demand `hits`/`misses` counters, refreshing LRU recency and
    /// marking `prefetch_pending` so concurrently prefetched rows do not evict upcoming hits.
    pub fn contains_and_touch(&mut self, table_id: u32, row_id: u64) -> bool {
        let hash = row_cache_hash(table_id, row_id);
        let set_idx = fast_range_index(hash, self.sets.len());
        let mut hit_way = None;
        {
            let set = &self.sets[set_idx];
            for way in 0..ROW_CACHE_SET_WAYS {
                if (set.valid_mask & (1u8 << way)) != 0
                    && set.table_ids[way] == table_id
                    && set.keys[way] == row_id
                {
                    hit_way = Some(way);
                    break;
                }
            }
        }
        if let Some(way) = hit_way {
            let now = self.advance_clock();
            let set = &mut self.sets[set_idx];
            set.lrus[way] = now;
            set.meta[way] |= ROW_CACHE_PREFETCH_PENDING_BIT;
            return true;
        }
        false
    }

    /// Insert or update `(table_id, row_id)` from a foreground demand miss.
    pub fn insert(&mut self, table_id: u32, row_id: u64, src: &[u8]) {
        self.insert_impl(table_id, row_id, src, false);
    }

    /// Insert or update `(table_id, row_id)` from a prefetch wave, setting `prefetch_pending = 1`
    /// so it is protected from eviction until consumed by a foreground demand `get`.
    pub fn insert_prefetch(&mut self, table_id: u32, row_id: u64, src: &[u8]) {
        self.insert_impl(table_id, row_id, src, true);
    }

    fn insert_impl(&mut self, table_id: u32, row_id: u64, src: &[u8], is_prefetch: bool) {
        debug_assert_eq!(src.len(), self.row_bytes);
        let hash = row_cache_hash(table_id, row_id);
        let set_idx = fast_range_index(hash, self.sets.len());
        let now = self.advance_clock();
        let set = &mut self.sets[set_idx];
        let mut existing_way = None;
        for way in 0..ROW_CACHE_SET_WAYS {
            if (set.valid_mask & (1u8 << way)) != 0
                && set.table_ids[way] == table_id
                && set.keys[way] == row_id
            {
                existing_way = Some(way);
                break;
            }
        }
        let (way, next_meta) = match existing_way {
            Some(w) => {
                let cur_freq = set.meta[w] & ROW_CACHE_FREQ_MASK;
                let meta = if is_prefetch {
                    cur_freq | ROW_CACHE_PREFETCH_PENDING_BIT
                } else {
                    (cur_freq + 1).min(ROW_CACHE_FREQ_MASK)
                };
                (w, meta)
            }
            None => {
                let mut empty = None;
                for w in 0..ROW_CACHE_SET_WAYS {
                    if (set.valid_mask & (1u8 << w)) == 0 {
                        empty = Some(w);
                        break;
                    }
                }
                let victim = empty.unwrap_or_else(|| {
                    // Prefer evicting ways with `!prefetch_pending` and lowest `(freq, oldest_lru)`.
                    let mut best_w = 0usize;
                    let mut best_key = (true, u8::MAX, 0u32);
                    for w in 0..ROW_CACHE_SET_WAYS {
                        let m = set.meta[w];
                        let pending = (m & ROW_CACHE_PREFETCH_PENDING_BIT) != 0;
                        let freq = m & ROW_CACHE_FREQ_MASK;
                        let age = now.wrapping_sub(set.lrus[w]);
                        // Compare `(pending, freq, Reverse(age))`: smaller is better to evict.
                        let key = (pending, freq, u32::MAX - age);
                        if w == 0 || key < best_key {
                            best_key = key;
                            best_w = w;
                        }
                    }
                    best_w
                });
                let meta = if is_prefetch {
                    ROW_CACHE_PREFETCH_PENDING_BIT
                } else {
                    0
                };
                (victim, meta)
            }
        };
        set.keys[way] = row_id;
        set.table_ids[way] = table_id;
        set.lrus[way] = now;
        set.meta[way] = next_meta;
        set.valid_mask |= 1u8 << way;
        let slot = set_idx * ROW_CACHE_SET_WAYS + way;
        let off = slot * self.row_bytes;
        self.data[off..off + self.row_bytes].copy_from_slice(src);
    }
}

/// Inline stack capacity for hot decode & speculative-verify gather scratch buffers (avoids heap
/// allocations up to 128 rows per table, covering 8-token speculative verification = 128 rows/table).
const SMALL_GATHER_INLINE_CAP: usize = 128;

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

    /// Return a mutable slice at an arbitrary verified-disjoint `[byte_off..byte_off + byte_len)`.
    ///
    /// # Safety
    /// Caller must guarantee exclusive ownership of `[byte_off..byte_off + byte_len)` among all
    /// concurrent workers and that `byte_off + byte_len <= self.len`.
    #[inline]
    #[allow(clippy::mut_from_ref)]
    unsafe fn slice_mut(&self, byte_off: usize, byte_len: usize) -> &mut [u8] {
        debug_assert!(byte_off + byte_len <= self.len);
        unsafe { std::slice::from_raw_parts_mut(self.base.add(byte_off), byte_len) }
    }
}

/// Persistent 16 KiB-aligned (`#[repr(align(16384))]`) reusable DMA scratch buffer enabling
/// Apple Silicon ARM64 zero-page-split `F_NOCACHE` direct `pread(2)` with zero per-miss `memset`.
#[repr(align(16384))]
struct AlignedIoBuf([u8; COALESCE_WINDOW_BYTES]);

struct AlignedIoScratch {
    ptr: std::ptr::NonNull<AlignedIoBuf>,
}

impl AlignedIoScratch {
    fn new() -> Self {
        let layout = std::alloc::Layout::new::<AlignedIoBuf>();
        // SAFETY: `AlignedIoBuf` has non-zero size (16384) and 16384-byte alignment; zeroed once
        // per worker/caller thread lifetime so `&mut [u8]` is always initialized with 0 per-miss cost.
        let raw = unsafe { std::alloc::alloc_zeroed(layout) }.cast::<AlignedIoBuf>();
        let ptr = std::ptr::NonNull::new(raw)
            .unwrap_or_else(|| std::alloc::handle_alloc_error(layout));
        debug_assert_eq!((ptr.as_ptr() as usize) % 16384, 0);
        Self { ptr }
    }

    #[inline]
    fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: exclusively owned by this thread for `COALESCE_WINDOW_BYTES` bytes.
        unsafe { &mut self.ptr.as_mut().0 }
    }
}

impl Drop for AlignedIoScratch {
    fn drop(&mut self) {
        // SAFETY: allocated with `Layout::new::<AlignedIoBuf>()`.
        unsafe {
            std::alloc::dealloc(
                self.ptr.as_ptr().cast::<u8>(),
                std::alloc::Layout::new::<AlignedIoBuf>(),
            );
        }
    }
}

thread_local! {
    static CALLER_IO_SCRATCH: RefCell<AlignedIoScratch> = RefCell::new(AlignedIoScratch::new());
}

#[inline]
fn with_caller_io_scratch<R>(f: impl FnOnce(&mut [u8]) -> R) -> R {
    CALLER_IO_SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        f(scratch.as_mut_slice())
    })
}

/// Read a single row or contiguous span using 4 KiB-aligned `F_NOCACHE` direct DMA into a
/// persistent 16 KiB-aligned scratch buffer when `[aligned_start, aligned_end)` fits within
/// `file_len` and [`COALESCE_WINDOW_BYTES`], falling back cleanly to exact `pread_exact` otherwise.
#[inline]
fn read_span_aligned_or_direct(
    file: &DirectFile,
    file_len: u64,
    off: u64,
    dst: &mut [u8],
    io_buf: &mut [u8],
) -> Result<(), ForgeError> {
    let len = dst.len();
    if len == 0 {
        return Ok(());
    }
    if len <= APFS_BLOCK_BYTES {
        let mask = (APFS_BLOCK_BYTES as u64) - 1;
        let aligned_start = off & !mask;
        let aligned_end = (off + (len as u64) + mask) & !mask;
        let aligned_len = (aligned_end - aligned_start) as usize;
        if aligned_end <= file_len && aligned_len <= io_buf.len() {
            file.pread_exact(aligned_start, &mut io_buf[..aligned_len])?;
            let rel = (off - aligned_start) as usize;
            dst.copy_from_slice(&io_buf[rel..rel + len]);
            return Ok(());
        }
    }
    file.pread_exact(off, dst)?;
    Ok(())
}

/// Execute `F_NOCACHE` `pread_exact` reads for a chunk of `(row_id, file_offset, dst_slot_idx)`.
///
/// - For single-entry chunks with `elem_bytes <= 4 KiB`: issues a 4 KiB-aligned direct DMA read
///   into the worker's persistent 16 KiB-aligned scratch buffer when the aligned span fits within
///   `file_len`.
/// - For chunks of 2+ entries sorted by ascending file offset with `elem_bytes <= 16 KiB`:
///   coalesces consecutive misses whose 4 KiB-aligned span fits within [`COALESCE_WINDOW_BYTES`]
///   into one 4 KiB-aligned `pread_exact` and scatters into their destination slots.
///
/// # Safety
/// Every `slot_idx` in `chunk` must be exclusively owned by this call and satisfy
/// `(slot_idx + 1) * elem_bytes <= dst.len`.
unsafe fn read_miss_chunk(
    file: &DirectFile,
    file_len: u64,
    chunk: &[(u64, u64, usize)],
    elem_bytes: usize,
    dst: DisjointSlotWriter,
    io_buf: &mut [u8],
) -> Result<(), ForgeError> {
    if chunk.is_empty() {
        return Ok(());
    }
    if chunk.len() == 1 {
        let (_rid, off, slot) = chunk[0];
        // SAFETY: Caller guarantees exclusive ownership and bounds for `slot`.
        let dst_slice = unsafe { dst.slot_mut(slot, elem_bytes) };
        return read_span_aligned_or_direct(file, file_len, off, dst_slice, io_buf);
    }
    if elem_bytes > COALESCE_WINDOW_BYTES {
        for &(_rid, off, slot) in chunk {
            // SAFETY: Caller guarantees exclusive ownership and bounds for `slot`.
            let dst_slice = unsafe { dst.slot_mut(slot, elem_bytes) };
            file.pread_exact(off, dst_slice)?;
        }
        return Ok(());
    }
    // SAFETY: Forwarded from caller's exclusive-slot and bounds contract.
    unsafe { read_miss_chunk_coalesced(file, file_len, chunk, elem_bytes, dst, io_buf) }
}

#[inline(never)]
unsafe fn read_miss_chunk_coalesced(
    file: &DirectFile,
    file_len: u64,
    chunk: &[(u64, u64, usize)],
    elem_bytes: usize,
    dst: DisjointSlotWriter,
    io_buf: &mut [u8],
) -> Result<(), ForgeError> {
    let block_mask = (APFS_BLOCK_BYTES as u64) - 1;
    let mut i = 0usize;
    while i < chunk.len() {
        let (_rid, start_off, first_slot) = chunk[i];
        let aligned_start = start_off & !block_mask;
        let mut end_i = i + 1;
        let mut span_end = start_off + elem_bytes as u64;
        while end_i < chunk.len() {
            let next_off = chunk[end_i].1;
            if next_off < start_off {
                break;
            }
            let cand_end = (next_off + elem_bytes as u64).max(span_end);
            let cand_aligned_end = (cand_end + block_mask) & !block_mask;
            let fits_aligned = cand_aligned_end <= file_len
                && cand_aligned_end.saturating_sub(aligned_start) <= COALESCE_WINDOW_BYTES as u64;
            let fits_unaligned_tail = cand_aligned_end > file_len
                && cand_end.saturating_sub(start_off) <= COALESCE_WINDOW_BYTES as u64;
            if fits_aligned || fits_unaligned_tail {
                span_end = cand_end;
                end_i += 1;
            } else {
                break;
            }
        }

        let aligned_end = (span_end + block_mask) & !block_mask;
        let aligned_len = (aligned_end - aligned_start) as usize;
        let use_aligned = aligned_end <= file_len
            && aligned_len <= io_buf.len()
            && (end_i > i + 1 || elem_bytes <= APFS_BLOCK_BYTES);

        if use_aligned {
            file.pread_exact(aligned_start, &mut io_buf[..aligned_len])?;
            for &(_rid, off, slot) in &chunk[i..end_i] {
                let rel = (off - aligned_start) as usize;
                // SAFETY: Caller guarantees exclusive ownership and bounds for `slot`.
                let dst_slice = unsafe { dst.slot_mut(slot, elem_bytes) };
                dst_slice.copy_from_slice(&io_buf[rel..rel + elem_bytes]);
            }
        } else if end_i == i + 1 {
            // Single isolated wide miss (or unpadded file tail): read directly into destination slot.
            // SAFETY: Caller guarantees exclusive ownership and bounds for `first_slot`.
            let dst_slice = unsafe { dst.slot_mut(first_slot, elem_bytes) };
            file.pread_exact(start_off, dst_slice)?;
        } else {
            // Unpadded file tail coalesced multi-miss read.
            let read_len = (span_end - start_off) as usize;
            file.pread_exact(start_off, &mut io_buf[..read_len])?;
            for &(_rid, off, slot) in &chunk[i..end_i] {
                let rel = (off - start_off) as usize;
                // SAFETY: Caller guarantees exclusive ownership and bounds for `slot`.
                let dst_slice = unsafe { dst.slot_mut(slot, elem_bytes) };
                dst_slice.copy_from_slice(&io_buf[rel..rel + elem_bytes]);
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

/// One file's immutable LBA-sorted miss slice and tile range inside a lock-free work-stealing batch.
#[derive(Clone, Copy)]
struct StealFileDesc {
    file: *const DirectFile,
    file_len: u64,
    misses_ptr: *const (u64, u64, usize),
    misses_len: usize,
    elem_bytes: usize,
    dst: DisjointSlotWriter,
    tile_start: usize,
    tile_end: usize,
}

/// Shared lock-free work-stealing batch state owned on the caller's stack and kept alive until
/// [`BatchWaitGuard`] confirms every dispatched pool worker has finished.
struct StealBatchContext {
    files_ptr: *const StealFileDesc,
    files_len: usize,
    stride: usize,
    total_tiles: usize,
    next_tile: AtomicUsize,
    completion: BatchCompletion,
}

// SAFETY: `files_ptr..files_ptr+files_len` and each file's `misses_ptr` are immutable and kept
// alive until `BatchWaitGuard` joins all helper threads; each tile maps to a disjoint sub-slice
// of unique misses with pairwise-distinct destination slots.
unsafe impl Sync for StealBatchContext {}

#[inline]
fn find_steal_file(files: &[StealFileDesc], tile: usize) -> &StealFileDesc {
    if files.len() <= 8 {
        for f in files {
            if tile < f.tile_end {
                return f;
            }
        }
        return &files[files.len() - 1];
    }
    let idx = files.partition_point(|f| f.tile_end <= tile);
    &files[idx.min(files.len() - 1)]
}

fn run_steal_loop(ctx: &StealBatchContext, io_buf: &mut [u8]) -> Result<(), ForgeError> {
    // SAFETY: Caller keeps `files` alive until all workers complete.
    let files = unsafe { std::slice::from_raw_parts(ctx.files_ptr, ctx.files_len) };
    loop {
        let tile = ctx.next_tile.fetch_add(1, Ordering::Relaxed);
        if tile >= ctx.total_tiles {
            break;
        }
        let f = find_steal_file(files, tile);
        let local_tile = tile - f.tile_start;
        let start = local_tile * ctx.stride;
        let end = (start + ctx.stride).min(f.misses_len);
        // SAFETY: `f.file` is `&DirectFile` (`Sync`), `f.misses_ptr[start..end]` is immutable and
        // disjoint from every other tile, and destination slots are verified pairwise-distinct.
        unsafe {
            let file = &*f.file;
            let chunk = std::slice::from_raw_parts(f.misses_ptr.add(start), end - start);
            read_miss_chunk(file, f.file_len, chunk, f.elem_bytes, f.dst, io_buf)?;
        }
    }
    Ok(())
}

/// Source of compressed `SUPLE002` block bytes for a [`Suple002StealContext`] pool batch.
#[derive(Clone, Copy)]
enum Suple002BlockSource {
    /// Read compressed block spans from disk (`abs_off`, `comp_len`) via `DirectFile`.
    Disk {
        file: *const DirectFile,
        file_len: u64,
    },
    /// Slice compressed block spans directly from an in-memory compressed slab (`rel_off`, `comp_len`).
    RamSlab {
        ptr: *const u8,
        len: usize,
    },
}

/// Shared lock-free work-stealing batch state for `SUPLE002` compressed block reads/decodes
/// (either reading raw compressed blocks into a packed GPU slab, or reading/slicing + CPU-decoding
/// directly into disjoint uncompressed block slots on the persistent [`GatherWorkerPool`]).
struct Suple002StealContext {
    source: Suple002BlockSource,
    meta: *const Suple002TableMeta,
    jobs_ptr: *const (u64, u64, usize, usize),
    jobs_len: usize,
    stride: usize,
    total_tiles: usize,
    next_tile: AtomicUsize,
    completion: BatchCompletion,
    dst: DisjointSlotWriter,
    /// When non-null, workers place raw compressed block bytes into `dst.slice_mut(slab_offsets[out_slot], comp_len)`.
    /// When null, workers decode directly into `dst.slot_mut(out_slot, block_uncompressed_bytes)`.
    slab_offsets_ptr: *const u64,
}

// SAFETY: All pointers reference immutable stack/shard/RAM-slab memory kept alive by
// `BatchWaitGuard` until every dispatched pool worker finishes; every `out_slot` is
// pairwise-distinct and in-bounds.
unsafe impl Sync for Suple002StealContext {}

fn run_suple002_steal_loop(
    ctx: &Suple002StealContext,
    io_buf: &mut [u8],
) -> Result<(), ForgeError> {
    // SAFETY: Caller keeps `source`, `meta`, `jobs`, and optional `slab_offsets` alive until join.
    let meta = unsafe { &*ctx.meta };
    let jobs = unsafe { std::slice::from_raw_parts(ctx.jobs_ptr, ctx.jobs_len) };
    let raw_into_slab = !ctx.slab_offsets_ptr.is_null();
    let block_uncomp = meta.header.block_uncompressed_bytes();
    let mut comp_buf = match ctx.source {
        Suple002BlockSource::Disk { .. } if !raw_into_slab => {
            vec![0u8; meta.header.max_block_bytes as usize]
        }
        _ => Vec::new(),
    };

    loop {
        let tile = ctx.next_tile.fetch_add(1, Ordering::Relaxed);
        if tile >= ctx.total_tiles {
            break;
        }
        let start = tile * ctx.stride;
        let end = (start + ctx.stride).min(jobs.len());
        match ctx.source {
            Suple002BlockSource::Disk { file, file_len } => {
                // SAFETY: Caller keeps `DirectFile` alive until all workers complete.
                let file = unsafe { &*file };
                for &(_bid, abs_off, comp_len, out_slot) in &jobs[start..end] {
                    if raw_into_slab {
                        // SAFETY: `slab_offsets_ptr` has `>= jobs.len() + 1` entries and each
                        // `out_slot` maps to a disjoint `[dst_off..dst_off + comp_len)` range.
                        let dst_off = unsafe { *ctx.slab_offsets_ptr.add(out_slot) } as usize;
                        let dst_slice = unsafe { ctx.dst.slice_mut(dst_off, comp_len) };
                        read_span_aligned_or_direct(file, file_len, abs_off, dst_slice, io_buf)?;
                    } else {
                        read_span_aligned_or_direct(
                            file,
                            file_len,
                            abs_off,
                            &mut comp_buf[..comp_len],
                            io_buf,
                        )?;
                        // SAFETY: `out_slot` is pairwise-distinct and in-bounds for `block_uncomp`.
                        let dst_slot = unsafe { ctx.dst.slot_mut(out_slot, block_uncomp) };
                        meta.decode_block(&comp_buf[..comp_len], dst_slot)?;
                    }
                }
            }
            Suple002BlockSource::RamSlab { ptr, len } => {
                // SAFETY: Caller keeps `ram_slab` alive until all workers complete.
                let ram_slab = unsafe { std::slice::from_raw_parts(ptr, len) };
                for &(_bid, rel_off, comp_len, out_slot) in &jobs[start..end] {
                    let s = rel_off as usize;
                    let src = &ram_slab[s..s + comp_len];
                    if raw_into_slab {
                        let dst_off = unsafe { *ctx.slab_offsets_ptr.add(out_slot) } as usize;
                        let dst_slice = unsafe { ctx.dst.slice_mut(dst_off, comp_len) };
                        dst_slice.copy_from_slice(src);
                    } else {
                        // SAFETY: `out_slot` is pairwise-distinct and in-bounds for `block_uncomp`.
                        let dst_slot = unsafe { ctx.dst.slot_mut(out_slot, block_uncomp) };
                        meta.decode_block(src, dst_slot)?;
                    }
                }
            }
        }
    }
    Ok(())
}

#[derive(Clone, Copy)]
enum GatherStealJob {
    RawFixed(*const StealBatchContext),
    Suple002(*const Suple002StealContext),
}

impl GatherStealJob {
    #[cfg(test)]
    #[inline]
    fn ctx_addr(self) -> usize {
        match self {
            Self::RawFixed(p) => p as usize,
            Self::Suple002(p) => p as usize,
        }
    }
}

// SAFETY: Both batch contexts are `Sync` and kept alive by `BatchWaitGuard` until `finish_one()`.
unsafe impl Send for GatherStealJob {}

fn execute_gather_steal_job(job: GatherStealJob, io_buf: &mut [u8]) {
    match job {
        GatherStealJob::RawFixed(ctx_ptr) => {
            // SAFETY: Caller keeps `StealBatchContext` alive until `BatchCompletion::wait` returns.
            let ctx = unsafe { &*ctx_ptr };
            let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                run_steal_loop(ctx, io_buf)
            }));
            match res {
                Ok(Ok(())) => {}
                Ok(Err(e)) => ctx.completion.record_error(e),
                Err(_) => ctx.completion.record_error(ForgeError::Io(std::io::Error::other(
                    "PLE gather worker panicked",
                ))),
            }
            ctx.completion.finish_one();
        }
        GatherStealJob::Suple002(ctx_ptr) => {
            // SAFETY: Caller keeps `Suple002StealContext` alive until `BatchCompletion::wait` returns.
            let ctx = unsafe { &*ctx_ptr };
            let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                run_suple002_steal_loop(ctx, io_buf)
            }));
            match res {
                Ok(Ok(())) => {}
                Ok(Err(e)) => ctx.completion.record_error(e),
                Err(_) => ctx.completion.record_error(ForgeError::Io(std::io::Error::other(
                    "SUPLE002 gather worker panicked",
                ))),
            }
            ctx.completion.finish_one();
        }
    }
}

struct PoolQueue {
    jobs: VecDeque<GatherStealJob>,
    shutdown: bool,
}

struct PoolShared {
    queue: Mutex<PoolQueue>,
    cvar: Condvar,
}

/// Persistent worker thread pool for high-QD `F_NOCACHE` `pread` streaming without per-step
/// OS thread-spawn overhead. Each worker elevates to Apple Silicon P-core `USER_INITIATED` QoS,
/// owns a persistent 16 KiB-aligned DMA scratch buffer, and dynamically steals LBA-sorted
/// micro-batches via an atomic cursor.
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
                .spawn(move || {
                    let _ = set_current_thread_qos(ThreadQosClass::UserInitiated, 0);
                    let mut io_scratch = AlignedIoScratch::new();
                    loop {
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
                            execute_gather_steal_job(job, io_scratch.as_mut_slice());
                        }
                    }
                })
            else {
                break;
            };
            workers.push(handle);
        }
        Self { shared, workers }
    }

    fn dispatch_helpers(
        &self,
        ctx: *const StealBatchContext,
        helper_count: usize,
        high_priority: bool,
    ) {
        self.dispatch_job(GatherStealJob::RawFixed(ctx), helper_count, high_priority);
    }

    fn dispatch_suple002_helpers(
        &self,
        ctx: *const Suple002StealContext,
        helper_count: usize,
        high_priority: bool,
    ) {
        self.dispatch_job(GatherStealJob::Suple002(ctx), helper_count, high_priority);
    }

    fn dispatch_job(&self, job: GatherStealJob, helper_count: usize, high_priority: bool) {
        if helper_count == 0 {
            return;
        }
        {
            let mut q = self.shared.queue.lock().unwrap_or_else(|e| e.into_inner());
            for _ in 0..helper_count {
                if high_priority {
                    q.jobs.push_front(job);
                } else {
                    q.jobs.push_back(job);
                }
            }
        }
        if helper_count >= self.workers.len() {
            self.shared.cvar.notify_all();
        } else {
            for _ in 0..helper_count {
                self.shared.cvar.notify_one();
            }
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

/// Single table entry passed into [`EmbeddingTableStore::gather_multi_into`] /
/// [`StoreTables::gather_multi_into`] for zero-spawn unified cross-table NVMe gather.
pub struct MultiTableGatherRequest<'a> {
    pub table_id: u32,
    pub row_ids: &'a [u64],
    pub is_scales: bool,
    pub dst: &'a mut [u8],
}

/// One validated table's prepared miss list for unified cross-file pool dispatch.
struct MultiFileMissBatch<'a> {
    file: &'a DirectFile,
    file_len: u64,
    elem_bytes: usize,
    unique_misses: &'a mut [(u64, u64, usize)],
    dst: DisjointSlotWriter,
}

/// Packed 32-byte `GrainPleLosslessParams` ABI struct matching `include/grain/abi/hybrid_sidecar.h`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct GrainPleLosslessParamsRaw {
    b: u32,
    k: u32,
    out_stride: u32,
    rows_per_sg: u32,
    table_num_rows: u32,
    flags: u32,
    _pad0: u32,
    _pad1: u32,
}

const _: () = assert!(std::mem::size_of::<GrainPleLosslessParamsRaw>() == 32);

/// Flag bit 0 matching `GRAIN_PLE_LOSSLESS_FLAG_IDENTITY_IDS` (`decode contiguous blocks [0, B)`).
const PLE_LOSSLESS_FLAG_IDENTITY_IDS: u32 = 0x1;
/// Threadgroup size (4 simdgroups = 128 threads, multiple of 32) matching `ple_lossless_decode.metal`.
const SUPLE002_GPU_TG_SIZE: u32 = 128;

/// Maximum number of distinct `(table_id, shard_sha256)` LUT Metal buffers retained inside a
/// single [`Suple002GpuDecoder`] (bounded wired UMA; LRU-evicted with residency rebuild on overflow).
pub const MAX_GPU_DECODER_CACHED_LUTS: usize = 64;

struct Suple002GpuDecoderInner {
    device: Arc<Device>,
    queue: Queue,
    allocator: CommandAllocator,
    cmd_buf: CommandBuffer,
    fence_event: SharedEvent,
    residency: ResidencySet,
    next_fence: u64,
    pipelines: HashMap<Suple002Codec, Pipeline>,
    /// Keyed by `(table_id, shard_sha256)` so a shared `Arc<Suple002GpuDecoder>` never aliases
    /// LUTs across distinct stores that reuse `table_id = 0`. Bounded by `max_cached_luts`.
    lut_buffers: HashMap<(u32, [u8; 32]), (Buffer, u64)>,
    lut_access_seq: u64,
    max_cached_luts: usize,
    slab_buf: Option<Buffer>,
    offsets_buf: Option<Buffer>,
    row_ids_buf: Buffer,
    params_buf: Buffer,
    out_buf: Option<Buffer>,
}

impl Drop for Suple002GpuDecoderInner {
    fn drop(&mut self) {
        let _ = self.queue.remove_residency_set(&self.residency);
    }
}

impl Suple002GpuDecoderInner {
    /// Rebuild `residency` with ONLY currently live buffers, attach it to `queue`, and detach
    /// the previous set so replaced scratch/evicted LUT buffers are released from wired UMA memory.
    fn rebuild_residency(&mut self) -> Result<(), ForgeError> {
        let mut live: Vec<&Buffer> = Vec::with_capacity(5 + self.lut_buffers.len());
        live.push(&self.row_ids_buf);
        live.push(&self.params_buf);
        for (lut, _) in self.lut_buffers.values() {
            live.push(lut);
        }
        if let Some(ref b) = self.slab_buf {
            live.push(b);
        }
        if let Some(ref b) = self.offsets_buf {
            live.push(b);
        }
        if let Some(ref b) = self.out_buf {
            live.push(b);
        }
        let new_res = self
            .device
            .create_residency_set(live.len().max(16) as u32, "suple002.residency")?;
        new_res.add_buffers(&live)?;
        new_res.commit()?;
        self.queue.add_residency_set(&new_res)?;
        let old_res = std::mem::replace(&mut self.residency, new_res);
        let _ = self.queue.remove_residency_set(&old_res);
        Ok(())
    }

    fn allocated_bytes(&self) -> u64 {
        let mut total = (self.row_ids_buf.len() as u64).saturating_add(self.params_buf.len() as u64);
        for (lut, _) in self.lut_buffers.values() {
            total = total.saturating_add(lut.len() as u64);
        }
        if let Some(ref b) = self.slab_buf {
            total = total.saturating_add(b.len() as u64);
        }
        if let Some(ref b) = self.offsets_buf {
            total = total.saturating_add(b.len() as u64);
        }
        if let Some(ref b) = self.out_buf {
            total = total.saturating_add(b.len() as u64);
        }
        total
    }
}

#[inline]
fn geometric_gpu_scratch_len(min_bytes: usize) -> Result<usize, ForgeError> {
    let aligned = align_up(min_bytes.max(256), 256);
    aligned.checked_next_power_of_two().ok_or_else(|| {
        ForgeError::Capacity("SUPLE002 GPU scratch buffer size overflow".to_string())
    })
}

/// Zero-JIT Metal 4 GPU decoder for `SUPLE002` compressed `.ple` blocks.
///
/// Loads precompiled `ple_decode_*` PSOs from a `.mtl4archive` via `Archive::load_pipeline`
/// (zero runtime shader compilation) and dispatches the 6-buffer `GrainPleLosslessParams` ABI.
/// Any codec whose PSO is absent from the archive falls back seamlessly to the bit-exact CPU
/// decoder inside [`StoreTables`].
pub struct Suple002GpuDecoder {
    inner: Mutex<Suple002GpuDecoderInner>,
    supported_mask: u32,
}

impl Suple002GpuDecoder {
    fn load_pipelines_from_archive(archive: &Archive) -> (HashMap<Suple002Codec, Pipeline>, u32) {
        let mut pipelines = HashMap::new();
        let mut supported_mask = 0u32;
        for codec in Suple002Codec::ALL_COMPRESSED {
            if let Some(kernel_name) = codec.gpu_kernel_name() {
                if let Ok(pso) = archive.load_pipeline(kernel_name, kernel_name, 0, false) {
                    supported_mask |= 1u32 << (codec as u32);
                    pipelines.insert(codec, pso);
                }
            }
        }
        (pipelines, supported_mask)
    }

    fn from_pipelines(
        device: Arc<Device>,
        pipelines: HashMap<Suple002Codec, Pipeline>,
        supported_mask: u32,
        max_cached_luts: usize,
    ) -> Result<Self, ForgeError> {
        let max_cached_luts = max_cached_luts.max(1);
        let queue = device.create_queue("suple002.decode")?;
        let allocator = device.create_allocator("suple002.alloc")?;
        let cmd_buf = device.create_command_buffer("suple002.cb")?;
        let fence_event = device.create_shared_event(0)?;
        let residency = device.create_residency_set(16, "suple002.residency")?;
        let row_ids_buf = device.alloc_buffer(256)?;
        let params_buf = device.alloc_buffer(256)?;
        residency.add_buffers(&[&row_ids_buf, &params_buf])?;
        residency.commit()?;
        queue.add_residency_set(&residency)?;

        Ok(Self {
            inner: Mutex::new(Suple002GpuDecoderInner {
                device,
                queue,
                allocator,
                cmd_buf,
                fence_event,
                residency,
                next_fence: 1,
                pipelines,
                lut_buffers: HashMap::new(),
                lut_access_seq: 0,
                max_cached_luts,
                slab_buf: None,
                offsets_buf: None,
                row_ids_buf,
                params_buf,
                out_buf: None,
            }),
            supported_mask,
        })
    }

    /// Load any available `ple_decode_*` PSOs from `archive` on `device`.
    pub fn from_archive(device: Arc<Device>, archive: &Archive) -> Result<Self, ForgeError> {
        Self::from_archive_with_lut_cap(device, archive, MAX_GPU_DECODER_CACHED_LUTS)
    }

    /// Load any available `ple_decode_*` PSOs from `archive` on `device` with an explicit upper
    /// bound (`>= 1`) on cached LUT Metal buffers (LRU-evicted with residency rebuild).
    pub fn from_archive_with_lut_cap(
        device: Arc<Device>,
        archive: &Archive,
        max_cached_luts: usize,
    ) -> Result<Self, ForgeError> {
        let (pipelines, supported_mask) = Self::load_pipelines_from_archive(archive);
        Self::from_pipelines(device, pipelines, supported_mask, max_cached_luts)
    }

    /// Probe `archive` for precompiled `ple_decode_*` PSOs and build a decoder only when at least
    /// one matching PSO is present; returns `Ok(None)` without allocating Metal resources when
    /// none exist.
    pub fn try_from_archive(
        device: Arc<Device>,
        archive: &Archive,
    ) -> Result<Option<Self>, ForgeError> {
        Self::try_from_archive_with_lut_cap(device, archive, MAX_GPU_DECODER_CACHED_LUTS)
    }

    /// Probe `archive` for precompiled `ple_decode_*` PSOs with an explicit LUT cache cap (`>= 1`),
    /// returning `Ok(None)` without allocating Metal resources when zero PSOs are present.
    pub fn try_from_archive_with_lut_cap(
        device: Arc<Device>,
        archive: &Archive,
        max_cached_luts: usize,
    ) -> Result<Option<Self>, ForgeError> {
        let (pipelines, supported_mask) = Self::load_pipelines_from_archive(archive);
        if supported_mask == 0 {
            return Ok(None);
        }
        Self::from_pipelines(device, pipelines, supported_mask, max_cached_luts).map(Some)
    }

    /// Total wired UMA Metal buffer bytes currently owned by this GPU decoder (scratch + LUTs).
    pub fn memory_bytes(&self) -> u64 {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .allocated_bytes()
    }

    /// Current number of cached LUT Metal buffers retained by this GPU decoder.
    pub fn cached_lut_count(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .lut_buffers
            .len()
    }

    /// Returns `true` if a precompiled Metal 4 PSO is bound for `codec`.
    #[inline]
    pub fn supports_codec(&self, codec: Suple002Codec) -> bool {
        (self.supported_mask & (1u32 << (codec as u32))) != 0
    }

    /// Return all codecs bound to precompiled Metal 4 PSOs in this decoder.
    pub fn bound_codecs(&self) -> Vec<Suple002Codec> {
        Suple002Codec::ALL_COMPRESSED
            .into_iter()
            .filter(|&c| self.supports_codec(c))
            .collect()
    }

    /// Decode `num_blocks` packed compressed blocks from `slab_bytes` (with `block_offsets`)
    /// into `out_blocks` using the precompiled Metal 4 `ple_decode_*` PSO.
    ///
    /// Returns `Ok(true)` if decoded on GPU, or `Ok(false)` if `meta.header.codec` has no bound
    /// PSO (signaling the caller to use the bit-exact CPU fallback).
    pub fn decode_blocks(
        &self,
        table_id: u32,
        meta: &Suple002TableMeta,
        slab_bytes: &[u8],
        block_offsets: &[u64],
        out_blocks: &mut [u8],
    ) -> Result<bool, ForgeError> {
        let codec = meta.header.codec;
        if !self.supports_codec(codec) {
            return Ok(false);
        }
        if block_offsets.is_empty() {
            return Err(ForgeError::Contract(
                "SUPLE002 GPU decode block_offsets must be non-empty".to_string(),
            ));
        }
        if block_offsets[0] != 0 {
            return Err(ForgeError::Contract(format!(
                "SUPLE002 GPU decode block_offsets[0] must be 0 (got {})",
                block_offsets[0]
            )));
        }
        let num_blocks = block_offsets.len() - 1;
        if num_blocks == 0 {
            return Ok(true);
        }
        let num_blocks_u32 = u32::try_from(num_blocks).map_err(|_| {
            ForgeError::Capacity("SUPLE002 GPU decode block count exceeds u32::MAX".to_string())
        })?;
        let expected_lut = codec.lut_bytes() as usize;
        if meta.lut_raw.len() != expected_lut {
            return Err(ForgeError::Contract(format!(
                "SUPLE002 GPU decode LUT length {} != expected {expected_lut}",
                meta.lut_raw.len()
            )));
        }
        let block_align = u64::from(codec.block_align());
        let slab_len_u64 = slab_bytes.len() as u64;
        for (b, w) in block_offsets.windows(2).enumerate() {
            let (s, e) = (w[0], w[1]);
            if s % block_align != 0 {
                return Err(ForgeError::Contract(format!(
                    "SUPLE002 GPU decode block_offsets[{b}]={s} not {block_align}-byte aligned"
                )));
            }
            if e < s {
                return Err(ForgeError::Contract(format!(
                    "SUPLE002 GPU decode non-monotonic block_offsets at block {b}: {e} < {s}"
                )));
            }
            if e > slab_len_u64 {
                return Err(ForgeError::Contract(format!(
                    "SUPLE002 GPU decode block_offsets[{}]={e} exceeds slab_bytes len {slab_len_u64}",
                    b + 1
                )));
            }
        }
        let block_uncomp = meta.header.block_uncompressed_bytes();
        let expected_out = num_blocks.checked_mul(block_uncomp).ok_or_else(|| {
            ForgeError::Capacity("SUPLE002 GPU decode output size overflow".to_string())
        })?;
        if out_blocks.len() != expected_out {
            return Err(ForgeError::Contract(format!(
                "SUPLE002 GPU decode out_blocks len {} != expected {expected_out}",
                out_blocks.len()
            )));
        }

        let mut st = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let mut residency_dirty = false;
        let mut residency_replaced = false;
        let lut_key = (table_id, meta.header.sha256);
        st.lut_access_seq = st.lut_access_seq.wrapping_add(1);
        let access_seq = st.lut_access_seq;

        if let Some((_, last_used)) = st.lut_buffers.get_mut(&lut_key) {
            *last_used = access_seq;
        } else {
            while st.lut_buffers.len() >= st.max_cached_luts {
                let victim_key = st
                    .lut_buffers
                    .iter()
                    .min_by_key(|(_, (_, seq))| *seq)
                    .map(|(&k, _)| k);
                if let Some(vk) = victim_key {
                    st.lut_buffers.remove(&vk);
                    residency_replaced = true;
                } else {
                    break;
                }
            }
            let lut_alloc_len = align_up(meta.lut_raw.len().max(256), 256);
            let mut lut_buf = st.device.alloc_buffer(lut_alloc_len)?;
            lut_buf.as_bytes_mut()[..meta.lut_raw.len()].copy_from_slice(&meta.lut_raw);
            if !residency_replaced {
                st.residency.add_buffers(&[&lut_buf])?;
                residency_dirty = true;
            }
            st.lut_buffers.insert(lut_key, (lut_buf, access_seq));
        }

        let need_slab = slab_bytes
            .len()
            .checked_add(SUPLE002_GUARD_BYTES)
            .ok_or_else(|| {
                ForgeError::Capacity("SUPLE002 GPU decode slab buffer size overflow".to_string())
            })?;
        if st.slab_buf.as_ref().is_none_or(|b| b.len() < need_slab) {
            let alloc_len = geometric_gpu_scratch_len(need_slab)?;
            let buf = st.device.alloc_buffer(alloc_len)?;
            let had_prev = st.slab_buf.replace(buf).is_some();
            if had_prev {
                residency_replaced = true;
            } else {
                st.residency
                    .add_buffers(&[st.slab_buf.as_ref().unwrap()])?;
                residency_dirty = true;
            }
        }

        let need_offsets = block_offsets.len().checked_mul(8).ok_or_else(|| {
            ForgeError::Capacity("SUPLE002 GPU decode offsets buffer size overflow".to_string())
        })?;
        if st
            .offsets_buf
            .as_ref()
            .is_none_or(|b| b.len() < need_offsets)
        {
            let alloc_len = geometric_gpu_scratch_len(need_offsets)?;
            let buf = st.device.alloc_buffer(alloc_len)?;
            let had_prev = st.offsets_buf.replace(buf).is_some();
            if had_prev {
                residency_replaced = true;
            } else {
                st.residency
                    .add_buffers(&[st.offsets_buf.as_ref().unwrap()])?;
                residency_dirty = true;
            }
        }

        let need_out = expected_out.max(256);
        if st.out_buf.as_ref().is_none_or(|b| b.len() < need_out) {
            let alloc_len = geometric_gpu_scratch_len(need_out)?;
            let buf = st.device.alloc_buffer(alloc_len)?;
            let had_prev = st.out_buf.replace(buf).is_some();
            if had_prev {
                residency_replaced = true;
            } else {
                st.residency
                    .add_buffers(&[st.out_buf.as_ref().unwrap()])?;
                residency_dirty = true;
            }
        }

        if residency_replaced {
            st.rebuild_residency()?;
        } else if residency_dirty {
            st.residency.commit()?;
        }

        // Upload compressed slab + trailing guard zeros, block offsets, and params.
        {
            let slab_buf = st.slab_buf.as_mut().unwrap();
            let dst = slab_buf.as_bytes_mut();
            dst[..slab_bytes.len()].copy_from_slice(slab_bytes);
            dst[slab_bytes.len()..slab_bytes.len() + SUPLE002_GUARD_BYTES].fill(0);
        }
        st.offsets_buf.as_mut().unwrap().write_slice(block_offsets)?;
        let params = GrainPleLosslessParamsRaw {
            b: num_blocks_u32,
            k: meta.header.block_elems(),
            out_stride: meta.header.block_elems(),
            rows_per_sg: 0,
            table_num_rows: num_blocks_u32,
            flags: PLE_LOSSLESS_FLAG_IDENTITY_IDS,
            _pad0: 0,
            _pad1: 0,
        };
        st.params_buf.write_slice(&[params])?;

        let nl = codec.num_lanes();
        let rps = 32 / nl;
        let sgs_per_tg = SUPLE002_GPU_TG_SIZE / 32;
        let rows_per_tg = sgs_per_tg * rps;
        let grid_x = num_blocks_u32.div_ceil(rows_per_tg);

        let fence = st.next_fence;
        st.next_fence += 1;

        let slab_buf = st.slab_buf.as_ref().unwrap();
        let offsets_buf = st.offsets_buf.as_ref().unwrap();
        let (lut_buf, _) = st.lut_buffers.get(&lut_key).unwrap();
        let out_buf = st.out_buf.as_ref().unwrap();
        let pso = st.pipelines.get(&codec).unwrap();

        let mut prog = Program::with_capacity(1, 6);
        let args = [
            ArgBinding::buffer(0, slab_buf, 0),
            ArgBinding::buffer(1, offsets_buf, 0),
            ArgBinding::buffer(2, &st.row_ids_buf, 0),
            ArgBinding::buffer(3, lut_buf, 0),
            ArgBinding::buffer(4, out_buf, 0),
            ArgBinding::buffer(5, &st.params_buf, 0),
        ];
        prog.push_dispatch(
            0,
            [grid_x, 1, 1],
            [SUPLE002_GPU_TG_SIZE, 1, 1],
            0,
            BarrierMode::None,
            &args,
        );

        st.allocator.reset()?;
        st.queue.submit_program(
            &st.allocator,
            &[&st.cmd_buf],
            0,
            &[pso],
            &prog,
            None,
            Some((&st.fence_event, fence)),
            None,
        )?;
        st.fence_event.wait(fence, 30_000)?;

        let gpu_out = &st.out_buf.as_ref().unwrap().as_bytes()[..expected_out];
        out_blocks.copy_from_slice(gpu_out);
        Ok(true)
    }
}

/// Shared, thread-safe (`Sync`) table storage backing [`EmbeddingTableStore`] so multiple tables
/// can be indexed, gathered, and asynchronously prefetched concurrently via `&self` / `Arc<Self>`
/// without blocking disk I/O behind locks.
pub struct StoreTables {
    shards: HashMap<u32, EmbeddingTableShard>,
    row_caches: HashMap<u32, Mutex<RowCache>>,
    ram_tables: HashMap<u32, Vec<u8>>,
    ram_compressed_slabs: HashMap<u32, Vec<u8>>,
    resident_scales: HashMap<u32, Vec<u8>>,
    canonical_luts: HashMap<u32, Vec<i32>>,
    disk_reads: AtomicU64,
    compressed_bytes_read: AtomicU64,
    gpu_decoder: Option<Arc<Suple002GpuDecoder>>,
    gpu_blocks_decoded: AtomicU64,
    cpu_blocks_decoded: AtomicU64,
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

    /// Total number of unique row/block reads issued to disk across gathers and prefetches.
    #[inline]
    pub fn disk_reads(&self) -> u64 {
        self.disk_reads.load(Ordering::Relaxed)
    }

    /// Total compressed bytes read from NVMe for `SUPLE002` blocks across gathers and prefetches.
    #[inline]
    pub fn compressed_bytes_read(&self) -> u64 {
        self.compressed_bytes_read.load(Ordering::Relaxed)
    }

    /// Total `SUPLE002` blocks decoded via a bound Metal 4 GPU PSO.
    #[inline]
    pub fn gpu_blocks_decoded(&self) -> u64 {
        self.gpu_blocks_decoded.load(Ordering::Relaxed)
    }

    /// Total `SUPLE002` blocks decoded via the bit-exact CPU fallback.
    #[inline]
    pub fn cpu_blocks_decoded(&self) -> u64 {
        self.cpu_blocks_decoded.load(Ordering::Relaxed)
    }

    /// Execute `SUPLE002` disk or RAM-slab read/decode jobs on the persistent [`GatherWorkerPool`]
    /// (zero per-step OS thread spawns). When `slab_offsets` is `Some`, workers write raw
    /// compressed block bytes into disjoint `packed_slab` slices via `DisjointSlotWriter::slice_mut`;
    /// when `None`, workers decode directly into disjoint uncompressed block slots.
    fn dispatch_suple002_pool_jobs(
        &self,
        source: Suple002BlockSource,
        meta: &Suple002TableMeta,
        jobs: &[(u64, u64, usize, usize)],
        dst: DisjointSlotWriter,
        slab_offsets: Option<&[u64]>,
        high_priority: bool,
    ) -> Result<(), ForgeError> {
        if jobs.is_empty() {
            return Ok(());
        }
        let slab_offsets_ptr = slab_offsets.map_or(std::ptr::null(), |s| s.as_ptr());

        // Single-worker or single-job fast path: execute strictly inline with zero pool wake.
        if self.worker_threads <= 1 || jobs.len() == 1 {
            let ctx = Suple002StealContext {
                source,
                meta: meta as *const Suple002TableMeta,
                jobs_ptr: jobs.as_ptr(),
                jobs_len: jobs.len(),
                stride: jobs.len(),
                total_tiles: 1,
                next_tile: AtomicUsize::new(0),
                completion: BatchCompletion::new(0),
                dst,
                slab_offsets_ptr,
            };
            return with_caller_io_scratch(|io_buf| run_suple002_steal_loop(&ctx, io_buf));
        }

        let pool = self.get_or_init_worker_pool();
        let max_helpers = if pool.workers.is_empty() {
            0
        } else if high_priority {
            pool.workers.len()
        } else {
            (pool.workers.len() / 2).max(1)
        };
        let n_threads = (max_helpers + 1)
            .min(jobs.len())
            .min(self.worker_threads.max(1))
            .min(MAX_GATHER_POOL_THREADS + 1);
        let stride = (jobs.len() / (n_threads * 4)).clamp(1, WORK_STEAL_MICRO_BATCH);
        let total_tiles = jobs.len().div_ceil(stride);
        let helper_count = n_threads.saturating_sub(1).min(total_tiles.saturating_sub(1));

        let ctx = Suple002StealContext {
            source,
            meta: meta as *const Suple002TableMeta,
            jobs_ptr: jobs.as_ptr(),
            jobs_len: jobs.len(),
            stride,
            total_tiles,
            next_tile: AtomicUsize::new(0),
            completion: BatchCompletion::new(helper_count),
            dst,
            slab_offsets_ptr,
        };
        let ctx_ptr: *const Suple002StealContext = &ctx;
        let mut guard = BatchWaitGuard::new(&ctx.completion);
        if helper_count > 0 {
            pool.dispatch_suple002_helpers(ctx_ptr, helper_count, high_priority);
        }
        let local_res = with_caller_io_scratch(|io_buf| run_suple002_steal_loop(&ctx, io_buf));
        guard.wait_now();
        local_res?;
        if let Some(e) = ctx.completion.take_error() {
            return Err(e);
        }
        Ok(())
    }

    /// Decode a deduplicated list of `SUPLE002` `unique_blocks` for `table_id` into `block_out`
    /// (`unique_blocks.len() * meta.header.block_uncompressed_bytes()`).
    ///
    /// Serves directly from `ram_compressed_slabs` when in `Ram` mode, or issues LBA-sorted
    /// `F_NOCACHE` exact-span `pread`s in `Disk` mode, dispatching to [`Suple002GpuDecoder`]
    /// when a matching Metal 4 PSO is bound and falling back cleanly to parallel CPU decode.
    fn decode_suple002_blocks_into(
        &self,
        table_id: u32,
        shard: &EmbeddingTableShard,
        meta: &Suple002TableMeta,
        unique_blocks: &[u64],
        block_out: &mut [u8],
    ) -> Result<(), ForgeError> {
        if unique_blocks.is_empty() {
            return Ok(());
        }
        let block_uncomp = meta.header.block_uncompressed_bytes();
        let total_out = unique_blocks
            .len()
            .checked_mul(block_uncomp)
            .ok_or_else(|| ForgeError::Capacity("SUPLE002 block output overflow".to_string()))?;
        if block_out.len() < total_out {
            return Err(ForgeError::Capacity(format!(
                "SUPLE002 block_out ({} B) < required ({total_out} B)",
                block_out.len()
            )));
        }
        let block_out = &mut block_out[..total_out];
        let codec = meta.header.codec;
        let use_gpu = self
            .gpu_decoder
            .as_ref()
            .is_some_and(|g| g.supports_codec(codec));

        // Fast path A: compressed slab resident in RAM (`EmbeddingTableStorage::Ram`).
        if let Some(ram_slab) = self.ram_compressed_slabs.get(&table_id) {
            if use_gpu {
                let align = codec.block_align() as usize;
                let mut slab_offsets = Vec::with_capacity(unique_blocks.len() + 1);
                let mut cur = 0usize;
                for &bid in unique_blocks {
                    slab_offsets.push(cur as u64);
                    let bi = bid as usize;
                    let len = (meta.block_offsets[bi + 1] - meta.block_offsets[bi]) as usize;
                    cur += align_up(len, align);
                }
                slab_offsets.push(cur as u64);
                let mut packed_slab = vec![0u8; cur];
                for (i, &bid) in unique_blocks.iter().enumerate() {
                    let bi = bid as usize;
                    let src_s = meta.block_offsets[bi] as usize;
                    let src_e = meta.block_offsets[bi + 1] as usize;
                    let dst_s = slab_offsets[i] as usize;
                    packed_slab[dst_s..dst_s + (src_e - src_s)]
                        .copy_from_slice(&ram_slab[src_s..src_e]);
                }
                if self.gpu_decoder.as_ref().unwrap().decode_blocks(
                    table_id,
                    meta,
                    &packed_slab,
                    &slab_offsets,
                    block_out,
                )? {
                    self.gpu_blocks_decoded
                        .fetch_add(unique_blocks.len() as u64, Ordering::Relaxed);
                    return Ok(());
                }
            }

            // Decode directly from RAM compressed slab: inline for small batches or single worker,
            // or across the persistent GatherWorkerPool (zero per-step OS thread spawns).
            if self.worker_threads > 1 && unique_blocks.len() >= 8 {
                let mut jobs: Vec<(u64, u64, usize, usize)> = Vec::with_capacity(unique_blocks.len());
                for (out_slot, &bid) in unique_blocks.iter().enumerate() {
                    let bi = bid as usize;
                    let rel_off = meta.block_offsets[bi];
                    let comp_len = (meta.block_offsets[bi + 1] - rel_off) as usize;
                    jobs.push((bid, rel_off, comp_len, out_slot));
                }
                let writer = DisjointSlotWriter::from_slice(block_out);
                self.dispatch_suple002_pool_jobs(
                    Suple002BlockSource::RamSlab {
                        ptr: ram_slab.as_ptr(),
                        len: ram_slab.len(),
                    },
                    meta,
                    &jobs,
                    writer,
                    None,
                    true,
                )?;
            } else {
                for (i, &bid) in unique_blocks.iter().enumerate() {
                    let bi = bid as usize;
                    let s = meta.block_offsets[bi] as usize;
                    let e = meta.block_offsets[bi + 1] as usize;
                    meta.decode_block(
                        &ram_slab[s..e],
                        &mut block_out[i * block_uncomp..(i + 1) * block_uncomp],
                    )?;
                }
            }
            self.cpu_blocks_decoded
                .fetch_add(unique_blocks.len() as u64, Ordering::Relaxed);
            return Ok(());
        }

        // Disk path (`F_NOCACHE` exact-block `pread`, LBA-sorted for NVMe efficiency).
        let mut jobs: Vec<(u64, u64, usize, usize)> = Vec::with_capacity(unique_blocks.len());
        let mut total_comp_bytes = 0u64;
        for (out_slot, &bid) in unique_blocks.iter().enumerate() {
            let (abs_off, comp_len) = meta.block_file_span(bid)?;
            total_comp_bytes += comp_len as u64;
            jobs.push((bid, abs_off, comp_len, out_slot));
        }
        if jobs.len() > 1 {
            jobs.sort_unstable_by_key(|j| j.1);
        }
        self.disk_reads
            .fetch_add(jobs.len() as u64, Ordering::Relaxed);
        self.compressed_bytes_read
            .fetch_add(total_comp_bytes, Ordering::Relaxed);

        let disk_source = Suple002BlockSource::Disk {
            file: &shard.file as *const DirectFile,
            file_len: shard.file_len,
        };

        // Sub-path B1: GPU decode via precompiled Metal 4 PSO (persistent GatherWorkerPool reads).
        if use_gpu {
            let align = codec.block_align() as usize;
            let mut slab_offsets = Vec::with_capacity(unique_blocks.len() + 1);
            let mut cur = 0usize;
            for &bid in unique_blocks {
                slab_offsets.push(cur as u64);
                let (_, comp_len) = meta.block_file_span(bid)?;
                cur += align_up(comp_len, align);
            }
            slab_offsets.push(cur as u64);
            let mut packed_slab = vec![0u8; cur];
            let slab_writer = DisjointSlotWriter::from_slice(&mut packed_slab);
            self.dispatch_suple002_pool_jobs(
                disk_source,
                meta,
                &jobs,
                slab_writer,
                Some(&slab_offsets),
                true,
            )?;

            if self.gpu_decoder.as_ref().unwrap().decode_blocks(
                table_id,
                meta,
                &packed_slab,
                &slab_offsets,
                block_out,
            )? {
                self.gpu_blocks_decoded
                    .fetch_add(unique_blocks.len() as u64, Ordering::Relaxed);
                return Ok(());
            }
        }

        // Sub-path B2: Bit-exact CPU decode on persistent GatherWorkerPool (zero OS thread spawns).
        let writer = DisjointSlotWriter::from_slice(block_out);
        self.dispatch_suple002_pool_jobs(disk_source, meta, &jobs, writer, None, true)?;
        self.cpu_blocks_decoded
            .fetch_add(unique_blocks.len() as u64, Ordering::Relaxed);
        Ok(())
    }

    /// Phase 1 + Phase 2 gather for a `SUPLE002` shard: probes `RowCache`, decodes unique block
    /// misses via `GatherWorkerPool` / GPU PSO, and scatters all rows into `dst` WITHOUT yet
    /// inserting misses into `RowCache`. Returns `(total_bytes, deferred_cache_inserts)` so
    /// [`Self::gather_multi_into_with_ready_hook`] can fire `on_ready()` BEFORE cache insertion.
    fn gather_suple002_rows_deferred_cache(
        &self,
        table_id: u32,
        shard: &EmbeddingTableShard,
        meta: &Suple002TableMeta,
        row_ids: &[u64],
        dst: &mut [u8],
    ) -> Result<(usize, Vec<(usize, u64)>), ForgeError> {
        let row_bytes = shard.row_bytes;
        let total_bytes = row_ids
            .len()
            .checked_mul(row_bytes)
            .ok_or_else(|| ForgeError::Capacity("PLE gather byte count overflow".to_string()))?;
        let dst = &mut dst[..total_bytes];

        let mut unique_blocks: Vec<u64> = Vec::new();
        let mut block_map: FxHashMap<u64, usize> = FxHashMap::default();
        // (dst_row_slot, unique_block_idx, local_row_in_block, row_id)
        let mut misses: Vec<(usize, usize, usize, u64)> = Vec::new();
        let has_cache = self.row_caches.contains_key(&table_id);

        if let Some(rc_mutex) = self.row_caches.get(&table_id) {
            let mut rc = rc_mutex.lock().unwrap_or_else(|e| e.into_inner());
            for (idx, &rid) in row_ids.iter().enumerate() {
                let slot = &mut dst[idx * row_bytes..(idx + 1) * row_bytes];
                if !rc.get(table_id, rid, slot) {
                    let (bid, local_row) = meta.resolve_row(rid)?;
                    let u_idx = *block_map.entry(bid).or_insert_with(|| {
                        let next = unique_blocks.len();
                        unique_blocks.push(bid);
                        next
                    });
                    misses.push((idx, u_idx, local_row, rid));
                }
            }
        } else {
            for (idx, &rid) in row_ids.iter().enumerate() {
                let (bid, local_row) = meta.resolve_row(rid)?;
                let u_idx = *block_map.entry(bid).or_insert_with(|| {
                    let next = unique_blocks.len();
                    unique_blocks.push(bid);
                    next
                });
                misses.push((idx, u_idx, local_row, rid));
            }
        }

        if misses.is_empty() {
            return Ok((total_bytes, Vec::new()));
        }

        let block_uncomp = meta.header.block_uncompressed_bytes();
        let block_buf_len = unique_blocks
            .len()
            .checked_mul(block_uncomp)
            .ok_or_else(|| {
                ForgeError::Capacity("SUPLE002 decoded block buffer size overflow".to_string())
            })?;
        let mut block_buf = vec![0u8; block_buf_len];
        self.decode_suple002_blocks_into(table_id, shard, meta, &unique_blocks, &mut block_buf)?;

        let mut deferred = if has_cache {
            Vec::with_capacity(misses.len())
        } else {
            Vec::new()
        };
        for &(dst_idx, u_idx, local_row, rid) in &misses {
            let src_off = u_idx * block_uncomp + local_row * row_bytes;
            let dst_off = dst_idx * row_bytes;
            dst[dst_off..dst_off + row_bytes]
                .copy_from_slice(&block_buf[src_off..src_off + row_bytes]);
            if has_cache {
                deferred.push((dst_idx, rid));
            }
        }
        Ok((total_bytes, deferred))
    }

    /// Gather rows from a `SUPLE002` shard into `dst` (with `RowCache`, block dedup, and GPU/CPU decode).
    fn gather_suple002_rows_into(
        &self,
        table_id: u32,
        shard: &EmbeddingTableShard,
        meta: &Suple002TableMeta,
        row_ids: &[u64],
        dst: &mut [u8],
    ) -> Result<usize, ForgeError> {
        let (total_bytes, deferred) =
            self.gather_suple002_rows_deferred_cache(table_id, shard, meta, row_ids, dst)?;
        if !deferred.is_empty() {
            let row_bytes = shard.row_bytes;
            if let Some(rc_mutex) = self.row_caches.get(&table_id) {
                let mut rc = rc_mutex.lock().unwrap_or_else(|e| e.into_inner());
                for (dst_idx, rid) in deferred {
                    let src_off = dst_idx * row_bytes;
                    rc.insert(table_id, rid, &dst[src_off..src_off + row_bytes]);
                }
            }
        }
        Ok(total_bytes)
    }

    /// Gather trailing per-row scales from a `SUPLE002` shard into `dst`.
    fn gather_suple002_scales_into(
        &self,
        table_id: u32,
        shard: &EmbeddingTableShard,
        meta: &Suple002TableMeta,
        row_ids: &[u64],
        dst: &mut [u8],
    ) -> Result<usize, ForgeError> {
        let scale_bytes = shard.scale_row_bytes;
        let row_bytes = shard.row_bytes;
        let data_part = row_bytes - scale_bytes;
        let total_bytes = row_ids.len() * scale_bytes;
        let dst = &mut dst[..total_bytes];

        let mut unique_blocks: Vec<u64> = Vec::new();
        let mut block_map: FxHashMap<u64, usize> = FxHashMap::default();
        let mut entries: Vec<(usize, usize, usize)> = Vec::with_capacity(row_ids.len());
        for (idx, &rid) in row_ids.iter().enumerate() {
            let (bid, local_row) = meta.resolve_row(rid)?;
            let u_idx = *block_map.entry(bid).or_insert_with(|| {
                let next = unique_blocks.len();
                unique_blocks.push(bid);
                next
            });
            entries.push((idx, u_idx, local_row));
        }

        let block_uncomp = meta.header.block_uncompressed_bytes();
        let block_buf_len = unique_blocks
            .len()
            .checked_mul(block_uncomp)
            .ok_or_else(|| {
                ForgeError::Capacity("SUPLE002 decoded block buffer size overflow".to_string())
            })?;
        let mut block_buf = vec![0u8; block_buf_len];
        self.decode_suple002_blocks_into(table_id, shard, meta, &unique_blocks, &mut block_buf)?;

        for &(dst_idx, u_idx, local_row) in &entries {
            let src_off = u_idx * block_uncomp + local_row * row_bytes + data_part;
            let dst_off = dst_idx * scale_bytes;
            dst[dst_off..dst_off + scale_bytes]
                .copy_from_slice(&block_buf[src_off..src_off + scale_bytes]);
        }
        Ok(total_bytes)
    }

    /// Prefetch rows for a `SUPLE002` table into `RowCache` in bounded `PREFETCH_WAVE_BYTES` waves.
    fn prefetch_suple002_rows(
        &self,
        table_id: u32,
        shard: &EmbeddingTableShard,
        meta: &Suple002TableMeta,
        row_ids: &[u64],
    ) -> Result<usize, ForgeError> {
        let Some(rc_mutex) = self.row_caches.get(&table_id) else {
            return Ok(0);
        };
        let mut miss_rids: Vec<u64> = Vec::new();
        {
            let mut rc = rc_mutex.lock().unwrap_or_else(|e| e.into_inner());
            let max_rows = rc.capacity_rows();
            if max_rows == 0 {
                return Ok(0);
            }
            let mut seen: FxHashMap<u64, ()> = FxHashMap::default();
            for &rid in row_ids {
                if rc.contains_and_touch(table_id, rid) {
                    continue;
                }
                if seen.insert(rid, ()).is_none() {
                    miss_rids.push(rid);
                    if miss_rids.len() >= max_rows {
                        break;
                    }
                }
            }
        }
        if miss_rids.is_empty() {
            return Ok(0);
        }

        let row_bytes = shard.row_bytes;
        let block_uncomp = meta.header.block_uncompressed_bytes();
        let max_blocks_per_wave = (PREFETCH_WAVE_BYTES / block_uncomp).max(1);

        // Group missed rows by unique block_id so each block is read & decoded at most once.
        let mut unique_blocks: Vec<u64> = Vec::new();
        let mut block_to_rows: Vec<Vec<(u64, usize)>> = Vec::new();
        let mut bmap: FxHashMap<u64, usize> = FxHashMap::default();
        for &rid in &miss_rids {
            let (bid, local_row) = meta.resolve_row(rid)?;
            let bi = *bmap.entry(bid).or_insert_with(|| {
                let idx = unique_blocks.len();
                unique_blocks.push(bid);
                block_to_rows.push(Vec::new());
                idx
            });
            block_to_rows[bi].push((rid, local_row));
        }

        let mut wave_buf = vec![0u8; unique_blocks.len().min(max_blocks_per_wave) * block_uncomp];
        let mut total_cached = 0usize;
        let mut cursor = 0usize;
        while cursor < unique_blocks.len() {
            let take = (unique_blocks.len() - cursor).min(max_blocks_per_wave);
            let blk_slice = &unique_blocks[cursor..cursor + take];
            let out_slice = &mut wave_buf[..take * block_uncomp];
            self.decode_suple002_blocks_into(table_id, shard, meta, blk_slice, out_slice)?;

            {
                let mut rc = rc_mutex.lock().unwrap_or_else(|e| e.into_inner());
                for local_b in 0..take {
                    let b_off = local_b * block_uncomp;
                    for &(rid, local_row) in &block_to_rows[cursor + local_b] {
                        let r_off = b_off + local_row * row_bytes;
                        rc.insert_prefetch(table_id, rid, &out_slice[r_off..r_off + row_bytes]);
                        total_cached += 1;
                    }
                }
            }
            cursor += take;
        }
        Ok(total_cached)
    }

    fn get_or_init_worker_pool(&self) -> &GatherWorkerPool {
        self.worker_pool.get_or_init(|| {
            let num_tables = self.shards.len().max(1);
            let per_table_helpers = self.worker_threads.saturating_sub(1).max(1);
            let pool_threads = num_tables
                .saturating_mul(self.worker_threads)
                .saturating_sub(1)
                .clamp(per_table_helpers, MAX_GATHER_POOL_THREADS);
            GatherWorkerPool::new(pool_threads)
        })
    }

    /// Execute `unique_misses` across one or more shards in a single unified lock-free
    /// work-stealing `GatherWorkerPool` batch (zero per-step OS thread spawns, 16 KiB-aligned
    /// persistent DMA scratch, parallel LBA sorting, and adaptive <= 64-miss micro-batch stealing).
    ///
    /// # Safety invariant
    /// Every batch's `unique_misses` must have pairwise-distinct, in-bounds `dst_slot_idx` entries
    /// relative to its disjoint `dst` slice.
    fn dispatch_multi_file_misses(
        &self,
        batches: &mut [MultiFileMissBatch<'_>],
        high_priority: bool,
    ) -> Result<(), ForgeError> {
        let mut total_misses = 0usize;
        let mut active_count = 0usize;
        for b in batches.iter() {
            if !b.unique_misses.is_empty() {
                total_misses += b.unique_misses.len();
                active_count += 1;
            }
        }
        if total_misses == 0 {
            return Ok(());
        }

        // Single-worker mode or single total miss: execute strictly inline (zero pool init/wake).
        if self.worker_threads <= 1 || total_misses == 1 {
            return with_caller_io_scratch(|io_buf| {
                for b in batches.iter_mut() {
                    if b.unique_misses.is_empty() {
                        continue;
                    }
                    if b.unique_misses.len() > 1 {
                        b.unique_misses.sort_unstable_by_key(|m| m.1);
                    }
                    // SAFETY: Caller verified pairwise-distinct in-bounds destination slots.
                    unsafe {
                        read_miss_chunk(
                            b.file,
                            b.file_len,
                            b.unique_misses,
                            b.elem_bytes,
                            b.dst,
                            io_buf,
                        )?;
                    }
                }
                Ok(())
            });
        }

        let pool = self.get_or_init_worker_pool();
        if pool.workers.is_empty() {
            return with_caller_io_scratch(|io_buf| {
                for b in batches.iter_mut() {
                    if b.unique_misses.is_empty() {
                        continue;
                    }
                    if b.unique_misses.len() > 1 {
                        b.unique_misses.sort_unstable_by_key(|m| m.1);
                    }
                    // SAFETY: Caller verified pairwise-distinct in-bounds destination slots.
                    unsafe {
                        read_miss_chunk(
                            b.file,
                            b.file_len,
                            b.unique_misses,
                            b.elem_bytes,
                            b.dst,
                            io_buf,
                        )?;
                    }
                }
                Ok(())
            });
        }

        // Full GatherWorkerPool concurrency for foreground gathers; background prefetch uses at
        // most half the helper workers so foreground Decode gathers are never queued behind it.
        let max_helpers = if high_priority {
            pool.workers.len()
        } else {
            (pool.workers.len() / 2).max(1)
        };
        let n_threads = (max_helpers + 1)
            .min(total_misses)
            .min(MAX_GATHER_POOL_THREADS + 1);
        // Adaptive micro-batch size: 1 miss/tile on small decode/spec batches for maximum QD,
        // up to 64 LBA-sorted misses/tile on large prefill batches to eliminate flash-die tails.
        let stride = (total_misses / (n_threads * 4)).clamp(1, WORK_STEAL_MICRO_BATCH);

        // LBA-sort batches with > 1 miss whenever micro-batches read >= 2 misses (parallelized
        // across tables when total_misses >= PAR_TABLE_MIN_ROWS).
        if stride > 1 {
            if active_count > 1 && total_misses >= PAR_TABLE_MIN_ROWS {
                thread::scope(|scope| {
                    for b in batches.iter_mut() {
                        if b.unique_misses.len() > 1 {
                            let slice = &mut *b.unique_misses;
                            scope.spawn(move || {
                                slice.sort_unstable_by_key(|m| m.1);
                            });
                        }
                    }
                });
            } else {
                for b in batches.iter_mut() {
                    if b.unique_misses.len() > 1 {
                        b.unique_misses.sort_unstable_by_key(|m| m.1);
                    }
                }
            }
        }

        let mut stack_files = [StealFileDesc {
            file: std::ptr::null(),
            file_len: 0,
            misses_ptr: std::ptr::null(),
            misses_len: 0,
            elem_bytes: 0,
            dst: DisjointSlotWriter {
                base: std::ptr::null_mut(),
                len: 0,
            },
            tile_start: 0,
            tile_end: 0,
        }; 16];
        let mut heap_files: Vec<StealFileDesc>;
        let files_slice: &mut [StealFileDesc] = if active_count <= stack_files.len() {
            &mut stack_files[..active_count]
        } else {
            heap_files = Vec::with_capacity(active_count);
            heap_files.resize(active_count, stack_files[0]);
            &mut heap_files[..]
        };

        let mut total_tiles = 0usize;
        let mut fi = 0usize;
        for b in batches.iter() {
            if b.unique_misses.is_empty() {
                continue;
            }
            let n_tiles = b.unique_misses.len().div_ceil(stride);
            files_slice[fi] = StealFileDesc {
                file: b.file as *const DirectFile,
                file_len: b.file_len,
                misses_ptr: b.unique_misses.as_ptr(),
                misses_len: b.unique_misses.len(),
                elem_bytes: b.elem_bytes,
                dst: b.dst,
                tile_start: total_tiles,
                tile_end: total_tiles + n_tiles,
            };
            total_tiles += n_tiles;
            fi += 1;
        }
        debug_assert_eq!(fi, active_count);

        let helper_count = n_threads.saturating_sub(1).min(total_tiles.saturating_sub(1));
        let ctx = StealBatchContext {
            files_ptr: files_slice.as_ptr(),
            files_len: files_slice.len(),
            stride,
            total_tiles,
            next_tile: AtomicUsize::new(0),
            completion: BatchCompletion::new(helper_count),
        };
        let ctx_ptr: *const StealBatchContext = &ctx;

        let mut guard = BatchWaitGuard::new(&ctx.completion);
        if helper_count > 0 {
            pool.dispatch_helpers(ctx_ptr, helper_count, high_priority);
        }

        let local_res = with_caller_io_scratch(|io_buf| run_steal_loop(&ctx, io_buf));

        guard.wait_now();

        if let Err(e) = local_res {
            return Err(e);
        }
        if let Some(e) = ctx.completion.take_error() {
            return Err(e);
        }
        Ok(())
    }

    /// Read unique `(row_id, file_offset, dst_slot_idx)` entries (strictly ascending
    /// `dst_slot_idx` on entry) directly into their disjoint destination slots in `dst` via
    /// `F_NOCACHE` `pread(2)`.
    ///
    /// - `0` entries: no-op.
    /// - `1` entry: inline 4 KiB-aligned `pread_exact` into persistent 16 KiB-aligned scratch.
    /// - Contiguous file offsets and destination slots: single coalesced `pread_exact`.
    /// - Non-contiguous multi-row batches: dispatches across the FULL [`GatherWorkerPool`]
    ///   (not capped at `self.worker_threads`) via dynamic 64-miss work-stealing.
    fn parallel_direct_read_miss_slots(
        &self,
        file: &DirectFile,
        file_len: u64,
        unique_misses: &mut [(u64, u64, usize)],
        elem_bytes: usize,
        dst: &mut [u8],
        high_priority: bool,
    ) -> Result<(), ForgeError> {
        if unique_misses.is_empty() {
            return Ok(());
        }
        if unique_misses.len() == 1 {
            let (_rid, off, slot) = unique_misses[0];
            let dst_off = slot * elem_bytes;
            return with_caller_io_scratch(|io_buf| {
                read_span_aligned_or_direct(
                    file,
                    file_len,
                    off,
                    &mut dst[dst_off..dst_off + elem_bytes],
                    io_buf,
                )
            });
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
            return with_caller_io_scratch(|io_buf| {
                read_span_aligned_or_direct(
                    file,
                    file_len,
                    unique_misses[0].1,
                    &mut dst[start_byte..start_byte + total_bytes],
                    io_buf,
                )
            });
        }

        let writer = DisjointSlotWriter::from_slice(dst);
        let mut single_batch = [MultiFileMissBatch {
            file,
            file_len,
            elem_bytes,
            unique_misses,
            dst: writer,
        }];
        self.dispatch_multi_file_misses(&mut single_batch, high_priority)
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
                    let rem = shard.head_fast_mods[hi].rem(h);
                    let offset = desc.head_offsets[hi];
                    dst[cursor] = rem + offset;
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
    ///   [`GatherWorkerPool`] into a bounded reusable wave buffer (`<= PREFETCH_WAVE_BYTES`).
    /// - Phase 3a: insert unique rows into `RowCache` via `insert_prefetch` (`prefetch_pending = 1`).
    pub fn prefetch_rows(&self, table_id: u32, row_ids: &[u64]) -> Result<usize, ForgeError> {
        self.prefetch_rows_with_priority(table_id, row_ids, true)
    }

    fn prefetch_rows_with_priority(
        &self,
        table_id: u32,
        row_ids: &[u64],
        high_priority: bool,
    ) -> Result<usize, ForgeError> {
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
            shard.validate_row_id(rid)?;
        }

        if let Some(meta) = shard.suple002_meta() {
            return self.prefetch_suple002_rows(table_id, shard, meta, row_ids);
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
            let mut seen: FxHashMap<u64, ()> = if use_hash_dedup {
                FxHashMap::with_capacity_and_hasher(cap_hint, Default::default())
            } else {
                FxHashMap::default()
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
        // reusable temporary buffer, then brief lock to insert unique rows into RowCache.
        let max_batch_rows = (PREFETCH_WAVE_BYTES / row_bytes).max(1);
        let batch_rows = unique_misses.len().min(max_batch_rows);
        let mut temp_buf = vec![0u8; batch_rows * row_bytes];
        let mut total_cached = 0usize;

        for chunk in unique_misses.chunks_mut(max_batch_rows) {
            for (local_slot, entry) in chunk.iter_mut().enumerate() {
                entry.2 = local_slot;
            }
            let buf_slice = &mut temp_buf[..chunk.len() * row_bytes];
            self.parallel_direct_read_miss_slots(
                &shard.file,
                shard.file_len,
                chunk,
                row_bytes,
                buf_slice,
                high_priority,
            )?;
            self.disk_reads
                .fetch_add(chunk.len() as u64, Ordering::Relaxed);

            {
                let mut rc = rc_mutex.lock().unwrap_or_else(|e| e.into_inner());
                for &(rid, _off, local_slot) in chunk.iter() {
                    let src_off = local_slot * row_bytes;
                    rc.insert_prefetch(table_id, rid, &buf_slice[src_off..src_off + row_bytes]);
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
            shard.validate_row_id(rid)?;
        }

        if let Some(meta) = shard.suple002_meta() {
            return self.gather_suple002_rows_into(table_id, shard, meta, row_ids, dst);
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
            let mut miss_dedup: FxHashMap<u64, usize> = if use_hash_dedup {
                FxHashMap::with_capacity_and_hasher(row_ids.len(), Default::default())
            } else {
                FxHashMap::default()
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
                self.parallel_direct_read_miss_slots(
                    &shard.file,
                    shard.file_len,
                    unique_slice,
                    row_bytes,
                    dst,
                    true,
                )?;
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
            with_caller_io_scratch(|io_buf| {
                read_span_aligned_or_direct(&shard.file, shard.file_len, start_off, dst, io_buf)
            })?;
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
        let mut miss_dedup: FxHashMap<u64, usize> = if use_hash_dedup {
            FxHashMap::with_capacity_and_hasher(row_ids.len(), Default::default())
        } else {
            FxHashMap::default()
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
        self.parallel_direct_read_miss_slots(
            &shard.file,
            shard.file_len,
            unique_slice,
            row_bytes,
            dst,
            true,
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
            shard.validate_scale_row_id(rid)?;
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

        if let Some(meta) = shard.suple002_meta() {
            return self.gather_suple002_scales_into(table_id, shard, meta, row_ids, dst);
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
        let mut miss_dedup: FxHashMap<u64, usize> = if use_hash_dedup {
            FxHashMap::with_capacity_and_hasher(row_ids.len(), Default::default())
        } else {
            FxHashMap::default()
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
        self.parallel_direct_read_miss_slots(
            &shard.file,
            shard.file_len,
            unique_slice,
            scale_bytes,
            dst,
            true,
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

    /// Unified cross-table parallel `F_NOCACHE` gather across multiple tables in a single
    /// [`GatherWorkerPool`] batch (zero per-step OS thread spawns, 16 KiB-aligned direct DMA,
    /// parallel per-table Phase 1 / LBA Sort / Phase 3 on large batches, and dynamic work-stealing).
    pub fn gather_multi_into(
        &self,
        reqs: &mut [MultiTableGatherRequest<'_>],
    ) -> Result<(), ForgeError> {
        self.gather_multi_into_with_ready_hook(reqs, || Ok(()))
    }

    /// Unified cross-table parallel `F_NOCACHE` gather that invokes `on_ready` IMMEDIATELY once
    /// every destination slice `req.dst` is fully populated (after `RowCache` hit copy, parallel
    /// `pread`, and duplicate-miss scatter), and ONLY THEN inserts missed rows from `dst` into
    /// `RowCache` off the GPU critical path.
    pub fn gather_multi_into_with_ready_hook<F>(
        &self,
        reqs: &mut [MultiTableGatherRequest<'_>],
        on_ready: F,
    ) -> Result<(), ForgeError>
    where
        F: FnOnce() -> Result<(), ForgeError>,
    {
        if reqs.is_empty() {
            on_ready()?;
            return Ok(());
        }

        // If any requested table is backed by `SUPLE002`, run all tables through the persistent
        // `GatherWorkerPool` (zero per-table OS thread spawns), fire `on_ready()` IMMEDIATELY once
        // every `req.dst` is populated, and ONLY THEN insert missed rows into `RowCache` (Phase 3).
        let any_suple002 = reqs.iter().any(|r| {
            self.shards
                .get(&r.table_id)
                .is_some_and(EmbeddingTableShard::is_suple002)
        });
        if any_suple002 {
            struct DeferredCacheBatch {
                req_idx: usize,
                table_id: u32,
                row_bytes: usize,
                inserts: Vec<(usize, u64)>,
            }
            let mut deferred_caches: Vec<DeferredCacheBatch> = Vec::new();
            for (req_idx, req) in reqs.iter_mut().enumerate() {
                let table_id = req.table_id;
                let shard = self.shards.get(&table_id).ok_or_else(|| {
                    ForgeError::Contract(format!("unknown PLE embedding table id {table_id}"))
                })?;
                if let Some(meta) = shard.suple002_meta() {
                    if req.is_scales {
                        let scale_bytes = shard.scale_row_bytes;
                        if scale_bytes == 0 {
                            return Err(ForgeError::Contract(format!(
                                "embedding table `{}` has scale_row_bytes == 0",
                                shard.desc.name
                            )));
                        }
                        let total_bytes = req
                            .row_ids
                            .len()
                            .checked_mul(scale_bytes)
                            .ok_or_else(|| ForgeError::Capacity("PLE scale gather overflow".to_string()))?;
                        if total_bytes > req.dst.len() {
                            return Err(ForgeError::Capacity(format!(
                                "PLE scale gather requires {total_bytes} B > destination capacity {} B",
                                req.dst.len()
                            )));
                        }
                        if !req.row_ids.is_empty() {
                            for &rid in req.row_ids {
                                shard.validate_scale_row_id(rid)?;
                            }
                            if let Some(scales) = self.resident_scales.get(&table_id) {
                                let dst = &mut req.dst[..total_bytes];
                                for (idx, &rid) in req.row_ids.iter().enumerate() {
                                    let src_off = (rid as usize) * scale_bytes;
                                    let dst_off = idx * scale_bytes;
                                    dst[dst_off..dst_off + scale_bytes]
                                        .copy_from_slice(&scales[src_off..src_off + scale_bytes]);
                                }
                            } else {
                                self.gather_suple002_scales_into(
                                    table_id,
                                    shard,
                                    meta,
                                    req.row_ids,
                                    req.dst,
                                )?;
                            }
                        }
                    } else {
                        let row_bytes = shard.row_bytes;
                        let total_bytes = req
                            .row_ids
                            .len()
                            .checked_mul(row_bytes)
                            .ok_or_else(|| {
                                ForgeError::Capacity("PLE gather byte count overflow".to_string())
                            })?;
                        if total_bytes > req.dst.len() {
                            return Err(ForgeError::Capacity(format!(
                                "PLE gather requires {total_bytes} B > destination capacity {} B",
                                req.dst.len()
                            )));
                        }
                        if !req.row_ids.is_empty() {
                            for &rid in req.row_ids {
                                shard.validate_row_id(rid)?;
                            }
                            let (_written, deferred) = self.gather_suple002_rows_deferred_cache(
                                table_id,
                                shard,
                                meta,
                                req.row_ids,
                                req.dst,
                            )?;
                            if !deferred.is_empty() {
                                deferred_caches.push(DeferredCacheBatch {
                                    req_idx,
                                    table_id,
                                    row_bytes,
                                    inserts: deferred,
                                });
                            }
                        }
                    }
                } else if req.is_scales {
                    self.gather_scales_into(table_id, req.row_ids, req.dst)?;
                } else {
                    // V1 table mixed with SUPLE002: populate `req.dst` and defer RowCache insert
                    // until after `on_ready()` using the same deferred-insert path.
                    let row_bytes = shard.row_bytes;
                    let total_bytes = req
                        .row_ids
                        .len()
                        .checked_mul(row_bytes)
                        .ok_or_else(|| {
                            ForgeError::Capacity("PLE gather byte count overflow".to_string())
                        })?;
                    if total_bytes > req.dst.len() {
                        return Err(ForgeError::Capacity(format!(
                            "PLE gather requires {total_bytes} B > destination capacity {} B",
                            req.dst.len()
                        )));
                    }
                    if !req.row_ids.is_empty() {
                        for &rid in req.row_ids {
                            shard.validate_row_id(rid)?;
                        }
                        if let Some(ram) = self.ram_tables.get(&table_id) {
                            let dst = &mut req.dst[..total_bytes];
                            for (idx, &rid) in req.row_ids.iter().enumerate() {
                                let src_off = (rid as usize) * row_bytes;
                                let dst_off = idx * row_bytes;
                                dst[dst_off..dst_off + row_bytes]
                                    .copy_from_slice(&ram[src_off..src_off + row_bytes]);
                            }
                        } else {
                            let dst = &mut req.dst[..total_bytes];
                            let mut unique_misses: Vec<(u64, u64, usize)> = Vec::new();
                            let mut dup_scatter: Vec<(usize, usize)> = Vec::new();
                            let mut miss_dedup: FxHashMap<u64, usize> = FxHashMap::default();
                            let has_cache = self.row_caches.contains_key(&table_id);
                            if let Some(rc_mutex) = self.row_caches.get(&table_id) {
                                let mut rc = rc_mutex.lock().unwrap_or_else(|e| e.into_inner());
                                for (idx, &rid) in req.row_ids.iter().enumerate() {
                                    let slot = &mut dst[idx * row_bytes..(idx + 1) * row_bytes];
                                    if !rc.get(table_id, rid, slot) {
                                        if let Some(&first_slot) = miss_dedup.get(&rid) {
                                            dup_scatter.push((idx, first_slot));
                                        } else {
                                            let off = shard.data_offset + rid * (row_bytes as u64);
                                            miss_dedup.insert(rid, idx);
                                            unique_misses.push((rid, off, idx));
                                        }
                                    }
                                }
                            } else {
                                for (idx, &rid) in req.row_ids.iter().enumerate() {
                                    if let Some(&first_slot) = miss_dedup.get(&rid) {
                                        dup_scatter.push((idx, first_slot));
                                    } else {
                                        let off = shard.data_offset + rid * (row_bytes as u64);
                                        miss_dedup.insert(rid, idx);
                                        unique_misses.push((rid, off, idx));
                                    }
                                }
                            }
                            if !unique_misses.is_empty() {
                                self.parallel_direct_read_miss_slots(
                                    &shard.file,
                                    shard.file_len,
                                    &mut unique_misses,
                                    row_bytes,
                                    dst,
                                    true,
                                )?;
                                self.disk_reads
                                    .fetch_add(unique_misses.len() as u64, Ordering::Relaxed);
                                for &(dst_slot, src_slot) in &dup_scatter {
                                    let src_off = src_slot * row_bytes;
                                    let dst_off = dst_slot * row_bytes;
                                    dst.copy_within(src_off..src_off + row_bytes, dst_off);
                                }
                                if has_cache {
                                    let inserts: Vec<(usize, u64)> = unique_misses
                                        .iter()
                                        .map(|&(rid, _off, first_slot)| (first_slot, rid))
                                        .collect();
                                    deferred_caches.push(DeferredCacheBatch {
                                        req_idx,
                                        table_id,
                                        row_bytes,
                                        inserts,
                                    });
                                }
                            }
                        }
                    }
                }
            }

            // Fire `on_ready()` IMMEDIATELY once all destinations are populated, BEFORE RowCache puts!
            on_ready()?;

            // Phase 3 (deferred off GPU critical path): insert missed rows into RowCache.
            for batch in deferred_caches {
                if let Some(rc_mutex) = self.row_caches.get(&batch.table_id) {
                    let dst = &reqs[batch.req_idx].dst;
                    let mut rc = rc_mutex.lock().unwrap_or_else(|e| e.into_inner());
                    for (dst_idx, rid) in batch.inserts {
                        let src_off = dst_idx * batch.row_bytes;
                        rc.insert(batch.table_id, rid, &dst[src_off..src_off + batch.row_bytes]);
                    }
                }
            }
            return Ok(());
        }

        struct PreparedTableState<'a> {
            table_id: u32,
            is_scales: bool,
            shard: &'a EmbeddingTableShard,
            elem_bytes: usize,
            total_bytes: usize,
            unique_misses: InlineOrVec<(u64, u64, usize), SMALL_GATHER_INLINE_CAP>,
            dup_scatter: InlineOrVec<(usize, usize), SMALL_GATHER_INLINE_CAP>,
            insert_cache: bool,
        }

        let prepare_one = |req: &mut MultiTableGatherRequest<'_>| -> Result<PreparedTableState<'_>, ForgeError> {
            let table_id = req.table_id;
            let shard = self.shards.get(&table_id).ok_or_else(|| {
                ForgeError::Contract(format!("unknown PLE embedding table id {table_id}"))
            })?;
            let elem_bytes = if req.is_scales {
                if shard.scale_row_bytes == 0 {
                    return Err(ForgeError::Contract(format!(
                        "embedding table `{}` has scale_row_bytes == 0",
                        shard.desc.name
                    )));
                }
                shard.scale_row_bytes
            } else {
                shard.row_bytes
            };
            let total_bytes = req
                .row_ids
                .len()
                .checked_mul(elem_bytes)
                .ok_or_else(|| ForgeError::Capacity("PLE gather byte count overflow".to_string()))?;
            if total_bytes > req.dst.len() {
                return Err(ForgeError::Capacity(format!(
                    "PLE gather requires {total_bytes} B > destination capacity {} B",
                    req.dst.len()
                )));
            }
            if req.row_ids.is_empty() {
                return Ok(PreparedTableState {
                    table_id,
                    is_scales: req.is_scales,
                    shard,
                    elem_bytes,
                    total_bytes: 0,
                    unique_misses: InlineOrVec::with_expected_capacity(0),
                    dup_scatter: InlineOrVec::with_expected_capacity(0),
                    insert_cache: false,
                });
            }

            if req.is_scales {
                for &rid in req.row_ids {
                    let _ = shard.scale_offset(rid)?;
                }
            } else {
                for &rid in req.row_ids {
                    let _ = shard.row_offset(rid)?;
                }
            }

            let dst = &mut req.dst[..total_bytes];

            // Fast path: RAM-resident table or resident_scales.
            if req.is_scales {
                if let Some(scales) = self.resident_scales.get(&table_id) {
                    for (idx, &rid) in req.row_ids.iter().enumerate() {
                        let src_off = (rid as usize) * elem_bytes;
                        let dst_off = idx * elem_bytes;
                        dst[dst_off..dst_off + elem_bytes]
                            .copy_from_slice(&scales[src_off..src_off + elem_bytes]);
                    }
                    return Ok(PreparedTableState {
                        table_id,
                        is_scales: true,
                        shard,
                        elem_bytes,
                        total_bytes,
                        unique_misses: InlineOrVec::with_expected_capacity(0),
                        dup_scatter: InlineOrVec::with_expected_capacity(0),
                        insert_cache: false,
                    });
                }
                if let Some(ram) = self.ram_tables.get(&table_id) {
                    let data_part = shard.row_bytes - elem_bytes;
                    for (idx, &rid) in req.row_ids.iter().enumerate() {
                        let src_off = (rid as usize) * shard.row_bytes + data_part;
                        let dst_off = idx * elem_bytes;
                        dst[dst_off..dst_off + elem_bytes]
                            .copy_from_slice(&ram[src_off..src_off + elem_bytes]);
                    }
                    return Ok(PreparedTableState {
                        table_id,
                        is_scales: true,
                        shard,
                        elem_bytes,
                        total_bytes,
                        unique_misses: InlineOrVec::with_expected_capacity(0),
                        dup_scatter: InlineOrVec::with_expected_capacity(0),
                        insert_cache: false,
                    });
                }
            } else if let Some(ram) = self.ram_tables.get(&table_id) {
                for (idx, &rid) in req.row_ids.iter().enumerate() {
                    let src_off = (rid as usize) * elem_bytes;
                    let dst_off = idx * elem_bytes;
                    dst[dst_off..dst_off + elem_bytes]
                        .copy_from_slice(&ram[src_off..src_off + elem_bytes]);
                }
                return Ok(PreparedTableState {
                    table_id,
                    is_scales: false,
                    shard,
                    elem_bytes,
                    total_bytes,
                    unique_misses: InlineOrVec::with_expected_capacity(0),
                    dup_scatter: InlineOrVec::with_expected_capacity(0),
                    insert_cache: false,
                });
            }

            let mut unique_misses =
                InlineOrVec::<(u64, u64, usize), SMALL_GATHER_INLINE_CAP>::with_expected_capacity(
                    req.row_ids.len(),
                );
            let mut dup_scatter =
                InlineOrVec::<(usize, usize), SMALL_GATHER_INLINE_CAP>::with_expected_capacity(
                    req.row_ids.len(),
                );
            let use_hash_dedup = req.row_ids.len() > SMALL_GATHER_INLINE_CAP;
            let mut miss_dedup: FxHashMap<u64, usize> = if use_hash_dedup {
                FxHashMap::with_capacity_and_hasher(req.row_ids.len(), Default::default())
            } else {
                FxHashMap::default()
            };
            let base_row_extra = if req.is_scales {
                (shard.row_bytes - elem_bytes) as u64
            } else {
                0
            };

            let insert_cache = if !req.is_scales {
                if let Some(rc_mutex) = self.row_caches.get(&table_id) {
                    let mut rc = rc_mutex.lock().unwrap_or_else(|e| e.into_inner());
                    for (idx, &rid) in req.row_ids.iter().enumerate() {
                        let slot = &mut dst[idx * elem_bytes..(idx + 1) * elem_bytes];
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
                                let off = shard.data_offset + rid * (shard.row_bytes as u64);
                                if use_hash_dedup {
                                    miss_dedup.insert(rid, idx);
                                }
                                unique_misses.push((rid, off, idx));
                            }
                        }
                    }
                    true
                } else {
                    for (idx, &rid) in req.row_ids.iter().enumerate() {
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
                            let off = shard.data_offset + rid * (shard.row_bytes as u64);
                            if use_hash_dedup {
                                miss_dedup.insert(rid, idx);
                            }
                            unique_misses.push((rid, off, idx));
                        }
                    }
                    false
                }
            } else {
                for (idx, &rid) in req.row_ids.iter().enumerate() {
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
                        let off =
                            shard.data_offset + rid * (shard.row_bytes as u64) + base_row_extra;
                        if use_hash_dedup {
                            miss_dedup.insert(rid, idx);
                        }
                        unique_misses.push((rid, off, idx));
                    }
                }
                false
            };

            Ok(PreparedTableState {
                table_id,
                is_scales: req.is_scales,
                shard,
                elem_bytes,
                total_bytes,
                unique_misses,
                dup_scatter,
                insert_cache,
            })
        };

        let total_rows: usize = reqs.iter().map(|r| r.row_ids.len()).sum();
        let parallelize_tables = reqs.len() > 1 && total_rows >= PAR_TABLE_MIN_ROWS;

        // Phase 1: validate every table, serve RAM/resident_scales/RowCache hits, and collect
        // deduped unique misses per table (parallelized across tables on prefill batches).
        let mut states: Vec<PreparedTableState<'_>> = if parallelize_tables {
            let mut results: Vec<Result<PreparedTableState<'_>, ForgeError>> =
                Vec::with_capacity(reqs.len());
            thread::scope(|scope| {
                let mut handles = Vec::with_capacity(reqs.len());
                for req in reqs.iter_mut() {
                    handles.push(scope.spawn(move || prepare_one(req)));
                }
                for h in handles {
                    results.push(h.join().unwrap_or_else(|_| {
                        Err(ForgeError::Io(std::io::Error::other(
                            "PLE Phase 1 worker panicked",
                        )))
                    }));
                }
            });
            let mut ok_states = Vec::with_capacity(results.len());
            for r in results {
                ok_states.push(r?);
            }
            ok_states
        } else {
            let mut ok_states = Vec::with_capacity(reqs.len());
            for req in reqs.iter_mut() {
                ok_states.push(prepare_one(req)?);
            }
            ok_states
        };

        // Phase 2: single unified lock-free parallel F_NOCACHE pread batch directly into `dst`.
        if states.len() == 1 {
            let st = &mut states[0];
            if !st.unique_misses.is_empty() {
                self.parallel_direct_read_miss_slots(
                    &st.shard.file,
                    st.shard.file_len,
                    st.unique_misses.as_mut_slice(),
                    st.elem_bytes,
                    &mut reqs[0].dst[..st.total_bytes],
                    true,
                )?;
            }
        } else {
            let mut batches: Vec<MultiFileMissBatch<'_>> = Vec::with_capacity(states.len());
            for (st, req) in states.iter_mut().zip(reqs.iter_mut()) {
                if st.unique_misses.is_empty() {
                    continue;
                }
                let writer = DisjointSlotWriter::from_slice(&mut req.dst[..st.total_bytes]);
                batches.push(MultiFileMissBatch {
                    file: &st.shard.file,
                    file_len: st.shard.file_len,
                    elem_bytes: st.elem_bytes,
                    unique_misses: st.unique_misses.as_mut_slice(),
                    dst: writer,
                });
            }
            self.dispatch_multi_file_misses(&mut batches, true)?;
        }

        let total_disk_reads: u64 = states
            .iter()
            .map(|st| st.unique_misses.as_slice().len() as u64)
            .sum();
        if total_disk_reads > 0 {
            self.disk_reads
                .fetch_add(total_disk_reads, Ordering::Relaxed);

            // Phase 2b: scatter duplicate misses inside `dst` BEFORE `on_ready()` so every byte
            // in every destination slice is ready for immediate GPU consumption.
            let scatter_one = |st: &PreparedTableState<'_>, req: &mut MultiTableGatherRequest<'_>| {
                if st.dup_scatter.is_empty() {
                    return;
                }
                let dst = &mut req.dst[..st.total_bytes];
                for &(dst_slot_idx, src_slot_idx) in st.dup_scatter.as_slice() {
                    let src_off = src_slot_idx * st.elem_bytes;
                    let dst_off = dst_slot_idx * st.elem_bytes;
                    dst.copy_within(src_off..src_off + st.elem_bytes, dst_off);
                }
            };
            if parallelize_tables {
                thread::scope(|scope| {
                    for (st, req) in states.iter().zip(reqs.iter_mut()) {
                        if !st.dup_scatter.is_empty() {
                            scope.spawn(move || scatter_one(st, req));
                        }
                    }
                });
            } else {
                for (st, req) in states.iter().zip(reqs.iter_mut()) {
                    scatter_one(st, req);
                }
            }
        }

        // Notify caller (e.g. `stage_guard.signal_next()`) IMMEDIATELY before deferred RowCache
        // insertion/eviction so the GPU starts computing the layer concurrently with cache puts!
        on_ready()?;

        // Phase 3 (deferred off GPU critical path): insert unique missed rows from `dst` into
        // `RowCache` while GPU is already executing the unblocked layer.
        if total_disk_reads > 0 {
            let insert_one = |st: &PreparedTableState<'_>, req: &MultiTableGatherRequest<'_>| {
                let miss_slice = st.unique_misses.as_slice();
                if miss_slice.is_empty() || !st.insert_cache || st.is_scales {
                    return;
                }
                let dst = &req.dst[..st.total_bytes];
                if let Some(rc_mutex) = self.row_caches.get(&st.table_id) {
                    let mut rc = rc_mutex.lock().unwrap_or_else(|e| e.into_inner());
                    for &(rid, _off, first_slot_idx) in miss_slice {
                        let src_off = first_slot_idx * st.elem_bytes;
                        rc.insert(st.table_id, rid, &dst[src_off..src_off + st.elem_bytes]);
                    }
                }
            };
            if parallelize_tables {
                thread::scope(|scope| {
                    for (st, req) in states.iter().zip(reqs.iter()) {
                        if st.insert_cache && !st.is_scales && !st.unique_misses.is_empty() {
                            scope.spawn(move || insert_one(st, req));
                        }
                    }
                });
            } else {
                for (st, req) in states.iter().zip(reqs.iter()) {
                    insert_one(st, req);
                }
            }
        }

        Ok(())
    }

    /// Unified cross-table parallel `RowCache` prefetch across multiple `(table_id, row_ids)`
    /// entries streamed in interleaved bounded waves (`<= PREFETCH_WAVE_BYTES` = 8 MiB per wave)
    /// reusing a single temporary buffer.
    ///
    /// Collects ALL unique misses per table up to each table's `RowCache::capacity_rows()` (zero
    /// 16 MiB truncation across tables!), dispatches all active tables together per wave via
    /// [`Self::dispatch_multi_file_misses`], and inserts into `RowCache` with `prefetch_pending = 1`.
    /// Returns the total number of unique rows newly read from NVMe and inserted into `RowCache`.
    pub fn prefetch_multi(&self, reqs: &[(u32, &[u64])]) -> Result<usize, ForgeError> {
        self.prefetch_multi_with_priority(reqs, true)
    }

    /// Background-priority variant of [`Self::prefetch_multi`]: queues pool helpers behind
    /// foreground gathers and caps them at half the pool so interactive decode never stalls.
    /// Intended only for asynchronous background next-chunk prefill prefetch.
    pub fn prefetch_multi_background(
        &self,
        reqs: &[(u32, &[u64])],
    ) -> Result<usize, ForgeError> {
        self.prefetch_multi_with_priority(reqs, false)
    }

    fn prefetch_multi_with_priority(
        &self,
        reqs: &[(u32, &[u64])],
        high_priority: bool,
    ) -> Result<usize, ForgeError> {
        if reqs.is_empty() {
            return Ok(0);
        }
        if reqs.len() == 1 {
            return self.prefetch_rows_with_priority(reqs[0].0, reqs[0].1, high_priority);
        }

        let any_suple002 = reqs.iter().any(|&(tid, _)| {
            self.shards
                .get(&tid)
                .is_some_and(EmbeddingTableShard::is_suple002)
        });
        if any_suple002 {
            let mut total = 0usize;
            for &(tid, row_ids) in reqs {
                total += self.prefetch_rows_with_priority(tid, row_ids, high_priority)?;
            }
            return Ok(total);
        }

        struct PrefetchTablePlan<'a> {
            table_id: u32,
            shard: &'a EmbeddingTableShard,
            unique_misses: Vec<(u64, u64, usize)>,
            cursor: usize,
        }

        let collect_one = |table_id: u32,
                           row_ids: &[u64]|
         -> Result<Option<PrefetchTablePlan<'_>>, ForgeError> {
            let shard = self.shards.get(&table_id).ok_or_else(|| {
                ForgeError::Contract(format!("unknown PLE embedding table id {table_id}"))
            })?;
            let Some(rc_mutex) = self.row_caches.get(&table_id) else {
                return Ok(None);
            };
            if row_ids.is_empty() {
                return Ok(None);
            }
            for &rid in row_ids {
                let _ = shard.row_offset(rid)?;
            }

            let row_bytes = shard.row_bytes;
            let mut unique_misses: Vec<(u64, u64, usize)> = Vec::new();
            {
                let mut rc = rc_mutex.lock().unwrap_or_else(|e| e.into_inner());
                let max_rows = rc.capacity_rows();
                if max_rows == 0 {
                    return Ok(None);
                }
                let cap_hint = row_ids.len().min(max_rows);
                let use_hash_dedup = row_ids.len() > SMALL_GATHER_INLINE_CAP;
                let mut seen: FxHashMap<u64, ()> = if use_hash_dedup {
                    FxHashMap::with_capacity_and_hasher(cap_hint, Default::default())
                } else {
                    FxHashMap::default()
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
                        if unique_misses.len() >= max_rows {
                            break;
                        }
                    }
                }
            }

            if unique_misses.is_empty() {
                Ok(None)
            } else {
                Ok(Some(PrefetchTablePlan {
                    table_id,
                    shard,
                    unique_misses,
                    cursor: 0,
                }))
            }
        };

        let total_req_rows: usize = reqs.iter().map(|(_, ids)| ids.len()).sum();
        let parallelize_tables = reqs.len() > 1 && total_req_rows >= PAR_TABLE_MIN_ROWS;

        let mut plans: Vec<PrefetchTablePlan<'_>> = if parallelize_tables {
            let mut results: Vec<Result<Option<PrefetchTablePlan<'_>>, ForgeError>> =
                Vec::with_capacity(reqs.len());
            thread::scope(|scope| {
                let mut handles = Vec::with_capacity(reqs.len());
                for &(table_id, row_ids) in reqs {
                    handles.push(scope.spawn(move || collect_one(table_id, row_ids)));
                }
                for h in handles {
                    results.push(h.join().unwrap_or_else(|_| {
                        Err(ForgeError::Io(std::io::Error::other(
                            "PLE prefetch Phase 1 worker panicked",
                        )))
                    }));
                }
            });
            let mut out = Vec::with_capacity(results.len());
            for r in results {
                if let Some(p) = r? {
                    out.push(p);
                }
            }
            out
        } else {
            let mut out = Vec::with_capacity(reqs.len());
            for &(table_id, row_ids) in reqs {
                if let Some(p) = collect_one(table_id, row_ids)? {
                    out.push(p);
                }
            }
            out
        };

        if plans.is_empty() {
            return Ok(0);
        }

        let mut total_all_bytes = 0usize;
        let mut max_row_bytes = 0usize;
        for p in &plans {
            let rb = p.shard.row_bytes;
            max_row_bytes = max_row_bytes.max(rb);
            total_all_bytes = total_all_bytes.saturating_add(p.unique_misses.len().saturating_mul(rb));
        }

        // Single reusable temp buffer bounded to <= PREFETCH_WAVE_BYTES (8 MiB), or exact total
        // when smaller (at least max_row_bytes so a single oversized row can still advance).
        let wave_buf_len = total_all_bytes.min(PREFETCH_WAVE_BYTES).max(max_row_bytes);
        let mut temp_buf = vec![0u8; wave_buf_len];
        let mut wave_takes = vec![0usize; plans.len()];
        let mut wave_offsets = vec![0usize; plans.len()];
        let mut total_cached = 0usize;

        loop {
            let active_tables = plans
                .iter()
                .filter(|p| p.cursor < p.unique_misses.len())
                .count();
            if active_tables == 0 {
                break;
            }

            wave_takes.fill(0);
            wave_offsets.fill(0);
            let mut used_bytes = 0usize;
            let fair_bytes = (wave_buf_len / active_tables).max(1);

            // Pass 1: allocate fair interleaved share to every active table so all tables share
            // NVMe QD together in every wave.
            for (idx, p) in plans.iter().enumerate() {
                let rem_rows = p.unique_misses.len() - p.cursor;
                if rem_rows == 0 {
                    continue;
                }
                let rb = p.shard.row_bytes;
                let mut take = (fair_bytes / rb).min(rem_rows);
                if take == 0 && used_bytes + rb <= wave_buf_len {
                    take = 1;
                }
                let max_fit = (wave_buf_len - used_bytes) / rb;
                take = take.min(max_fit);
                if take > 0 {
                    wave_takes[idx] = take;
                    used_bytes += take * rb;
                }
            }

            // Pass 2: distribute remaining wave buffer slack across tables that still have misses.
            for (idx, p) in plans.iter().enumerate() {
                let rem_rows = (p.unique_misses.len() - p.cursor).saturating_sub(wave_takes[idx]);
                if rem_rows == 0 {
                    continue;
                }
                let rb = p.shard.row_bytes;
                let extra = ((wave_buf_len - used_bytes) / rb).min(rem_rows);
                if extra > 0 {
                    wave_takes[idx] += extra;
                    used_bytes += extra * rb;
                }
            }

            // Assign disjoint slices inside `temp_buf` and dispatch all active wave tables together.
            let mut wave_rows = 0usize;
            let mut wave_active_tables = 0usize;
            {
                let mut batches: Vec<MultiFileMissBatch<'_>> = Vec::with_capacity(active_tables);
                let mut rem_buf = &mut temp_buf[..used_bytes];
                let mut buf_cursor = 0usize;
                for (idx, p) in plans.iter_mut().enumerate() {
                    let take = wave_takes[idx];
                    if take == 0 {
                        continue;
                    }
                    let slice_len = take * p.shard.row_bytes;
                    wave_offsets[idx] = buf_cursor;
                    buf_cursor += slice_len;
                    let (part, rest) = rem_buf.split_at_mut(slice_len);
                    rem_buf = rest;

                    let chunk = &mut p.unique_misses[p.cursor..p.cursor + take];
                    for (local_slot, entry) in chunk.iter_mut().enumerate() {
                        entry.2 = local_slot;
                    }
                    batches.push(MultiFileMissBatch {
                        file: &p.shard.file,
                        file_len: p.shard.file_len,
                        elem_bytes: p.shard.row_bytes,
                        unique_misses: chunk,
                        dst: DisjointSlotWriter::from_slice(part),
                    });
                    wave_rows += take;
                    wave_active_tables += 1;
                }
                debug_assert!(wave_rows > 0, "prefetch_multi wave must advance >= 1 row");
                self.dispatch_multi_file_misses(&mut batches, high_priority)?;
            }

            // Insert wave rows into each table's RowCache with `prefetch_pending = 1`.
            let insert_wave_table = |p: &PrefetchTablePlan<'_>, take: usize, buf_off: usize| {
                let rb = p.shard.row_bytes;
                let slice = &temp_buf[buf_off..buf_off + take * rb];
                let chunk = &p.unique_misses[p.cursor..p.cursor + take];
                if let Some(rc_mutex) = self.row_caches.get(&p.table_id) {
                    let mut rc = rc_mutex.lock().unwrap_or_else(|e| e.into_inner());
                    for &(rid, _off, local_slot) in chunk {
                        let src_off = local_slot * rb;
                        rc.insert_prefetch(p.table_id, rid, &slice[src_off..src_off + rb]);
                    }
                }
            };

            if wave_active_tables > 1 && wave_rows >= PAR_TABLE_MIN_ROWS {
                thread::scope(|scope| {
                    for idx in 0..plans.len() {
                        let take = wave_takes[idx];
                        if take > 0 {
                            let p = &plans[idx];
                            let off = wave_offsets[idx];
                            scope.spawn(move || insert_wave_table(p, take, off));
                        }
                    }
                });
            } else {
                for idx in 0..plans.len() {
                    let take = wave_takes[idx];
                    if take > 0 {
                        insert_wave_table(&plans[idx], take, wave_offsets[idx]);
                    }
                }
            }

            for (idx, p) in plans.iter_mut().enumerate() {
                p.cursor += wave_takes[idx];
            }
            total_cached += wave_rows;
            self.disk_reads
                .fetch_add(wave_rows as u64, Ordering::Relaxed);
        }

        Ok(total_cached)
    }
}

/// Estimate committed UMA host RAM bytes for declared embedding tables without opening shards:
/// staging buffer + `canonical_luts` + [`RowCache`] (set metadata + payload) or `Ram`
/// table residency + `resident_scales`, matching [`EmbeddingTableStore::host_ram_bytes`].
///
/// When `assets` contains the signed [`FrontendAsset`] referenced by a table's
/// `canonical_map_asset`, its exact payload byte length (`slice.nbytes`) is used so the total
/// matches [`EmbeddingTableStore::host_ram_bytes`] byte-for-byte. When `assets` is empty or does
/// not contain the named asset (e.g. offline previews without `CoreBody.assets`), canonical LUT
/// bytes fall back to `vocab_entries * size_of::<i32>()` using `vocab.input_vocabulary` when
/// non-zero and otherwise `vocab.vocabulary`.
pub fn estimate_embedding_host_ram_bytes_with_assets(
    serving: &ServingContract,
    allocations: &[Allocation],
    assets: &[FrontendAsset],
    cfg: &EmbeddingTableRuntimeConfig,
) -> u64 {
    if serving.embedding_tables.is_empty() {
        return 0;
    }

    // Size per-gather staging to cover the largest declared EmbeddingRows/EmbeddingScales
    // binding (clamped to [64 KiB, MAX_PLE_STAGING_BYTES]) exactly as model load does.
    let mut staging = 64 * 1024usize;
    for graph in &serving.graphs {
        for binding in &graph.inputs {
            let source = ValueSource::try_from(binding.source).unwrap_or(ValueSource::Unspecified);
            if matches!(source, ValueSource::EmbeddingRows | ValueSource::EmbeddingScales) {
                if let Some(alloc) = allocations.iter().find(|a| a.id == binding.allocation_id) {
                    let len = align_up(
                        alloc.nbytes.max(1) as usize,
                        (alloc.alignment as usize).max(256),
                    );
                    let avail = len.saturating_sub(binding.byte_offset as usize);
                    staging = staging.max(avail);
                }
            }
        }
    }
    staging = align_up(staging, PAGE_SIZE_BYTES).min(MAX_PLE_STAGING_BYTES);

    let mut host = staging as u64;
    let tables = &serving.embedding_tables;

    // Signed canonical token LUTs (`Vec<i32>`) loaded for tables declaring a canonical map asset.
    // Prefer exact signed `FrontendAsset.payload.slice.nbytes` when available; fall back to
    // `vocab_entries * size_of::<i32>()` when called without asset metadata.
    let canonical_entries = serving
        .vocab
        .as_ref()
        .map(|v| {
            if v.input_vocabulary > 0 {
                v.input_vocabulary as usize
            } else {
                v.vocabulary as usize
            }
        })
        .unwrap_or(0);
    let fallback_lut_bytes_per_table =
        canonical_entries.saturating_mul(std::mem::size_of::<i32>()) as u64;
    for table in tables {
        if !table.canonical_map_asset.is_empty() {
            let exact_asset_bytes = assets
                .iter()
                .find(|a| a.name == table.canonical_map_asset)
                .and_then(|a| a.payload.as_ref())
                .and_then(|p| p.slice.as_ref())
                .map(|s| s.nbytes);
            host = host.saturating_add(exact_asset_bytes.unwrap_or(fallback_lut_bytes_per_table));
        }
    }

    let set_overhead_per_row = std::mem::size_of::<RowCacheSet>() / ROW_CACHE_SET_WAYS;
    match cfg.storage {
        EmbeddingTableStorage::Ram => {
            for table in tables {
                host = host.saturating_add(table.rows.saturating_mul(u64::from(table.row_bytes)));
            }
        }
        EmbeddingTableStorage::Disk => {
            if cfg.cache_size_bytes > 0 {
                let per_table_budget = (cfg.cache_size_bytes as usize) / tables.len().max(1);
                for table in tables {
                    let row_bytes = table.row_bytes as usize;
                    let table_cache_bytes = (table.rows as usize)
                        .saturating_mul(row_bytes.saturating_add(set_overhead_per_row));
                    let budget = per_table_budget.min(table_cache_bytes);
                    let bytes_per_row_total = row_bytes.saturating_add(set_overhead_per_row);
                    if budget > 0 && bytes_per_row_total > 0 {
                        let max_rows = budget / bytes_per_row_total;
                        let num_sets = max_rows / ROW_CACHE_SET_WAYS;
                        if let Some(total_slots) = num_sets.checked_mul(ROW_CACHE_SET_WAYS) {
                            if let Some(data_bytes) = total_slots.checked_mul(row_bytes) {
                                let set_bytes = num_sets
                                    .saturating_mul(std::mem::size_of::<RowCacheSet>());
                                host = host.saturating_add(
                                    set_bytes.saturating_add(data_bytes) as u64
                                );
                            }
                        }
                    }
                }
            }
            if cfg.resident_scales {
                for table in tables {
                    if table.scale_row_bytes > 0 {
                        host = host.saturating_add(
                            table.rows.saturating_mul(u64::from(table.scale_row_bytes)),
                        );
                    }
                }
            }
        }
    }
    host
}

/// Offline convenience wrapper around [`estimate_embedding_host_ram_bytes_with_assets`] without
/// `CoreBody.assets` metadata (approximates canonical LUT lengths via `vocab` size).
pub fn estimate_embedding_host_ram_bytes(
    serving: &ServingContract,
    allocations: &[Allocation],
    cfg: &EmbeddingTableRuntimeConfig,
) -> u64 {
    estimate_embedding_host_ram_bytes_with_assets(serving, allocations, &[], cfg)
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
                ram_compressed_slabs: HashMap::new(),
                resident_scales: HashMap::new(),
                canonical_luts: HashMap::new(),
                disk_reads: AtomicU64::new(0),
                compressed_bytes_read: AtomicU64::new(0),
                gpu_decoder: None,
                gpu_blocks_decoded: AtomicU64::new(0),
                cpu_blocks_decoded: AtomicU64::new(0),
                worker_threads: DEFAULT_PLE_WORKERS,
                worker_pool: OnceLock::new(),
            }),
            staging: vec![0u8; staging_bytes],
            runtime_config: EmbeddingTableRuntimeConfig::default(),
        })
    }

    /// Returns `true` if at least one opened embedding table uses the `SUPLE002` compressed format.
    #[inline]
    pub fn has_suple002_tables(&self) -> bool {
        self.tables
            .shards
            .values()
            .any(|s| s.suple002_meta().is_some())
    }

    /// Return the bound Metal 4 [`Suple002GpuDecoder`], if any.
    #[inline]
    pub fn suple002_gpu_decoder(&self) -> Option<&Arc<Suple002GpuDecoder>> {
        self.tables.gpu_decoder.as_ref()
    }

    /// Bind a pre-built zero-JIT Metal 4 [`Suple002GpuDecoder`] to accelerate `SUPLE002` block
    /// decoding whenever a matching `ple_decode_*` PSO is present in the bound archive.
    pub fn with_suple002_gpu_decoder(mut self, decoder: Arc<Suple002GpuDecoder>) -> Self {
        let tables = Arc::get_mut(&mut self.tables)
            .expect("EmbeddingTableStore tables cannot be mutated while shared");
        tables.gpu_decoder = Some(decoder);
        self
    }

    /// Convenience helper loading any precompiled `ple_decode_*` PSOs from `archive` (zero JIT)
    /// and binding them to this store for `SUPLE002` GPU decoding.
    ///
    /// Leaves `gpu_decoder` unset (`None`) without allocating Metal resources when `archive`
    /// contains no `ple_decode_*` PSOs.
    pub fn with_suple002_gpu_archive(
        self,
        device: Arc<Device>,
        archive: &Archive,
    ) -> Result<Self, ForgeError> {
        match Suple002GpuDecoder::try_from_archive(device, archive)? {
            Some(decoder) => Ok(self.with_suple002_gpu_decoder(Arc::new(decoder))),
            None => Ok(self),
        }
    }

    pub fn with_worker_threads(mut self, threads: usize) -> Self {
        let clamped = threads.clamp(1, 64);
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
        tables.ram_compressed_slabs.clear();
        tables.resident_scales.clear();

        if tables.shards.is_empty() {
            return Ok(self);
        }

        match cfg.storage {
            EmbeddingTableStorage::Ram => {
                // Load entire table payloads into host RAM via F_NOCACHE pread.
                // For `SUPLE002` shards, retain the compact compressed slab in RAM (1.2x-1.5x
                // less UMA) and decode on gather.
                for (&id, shard) in &tables.shards {
                    if let Some(meta) = shard.suple002_meta() {
                        let comp_bytes = usize::try_from(meta.header.payload_bytes).map_err(|_| {
                            ForgeError::Capacity(format!(
                                "SUPLE002 table `{}` exceeds host addressable RAM",
                                shard.desc.name
                            ))
                        })?;
                        let mut slab = vec![0u8; comp_bytes + SUPLE002_GUARD_BYTES];
                        if comp_bytes > 0 {
                            shard
                                .file
                                .pread_exact(meta.header.data_offset, &mut slab[..comp_bytes])?;
                        }
                        tables.ram_compressed_slabs.insert(id, slab);
                    } else {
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
            }
            EmbeddingTableStorage::Disk => {
                if cfg.cache_size_bytes > 0 {
                    let per_table_budget =
                        (cfg.cache_size_bytes as usize) / tables.shards.len();
                    let set_overhead_per_row =
                        std::mem::size_of::<RowCacheSet>() / ROW_CACHE_SET_WAYS;
                    for (&id, shard) in &tables.shards {
                        let table_cache_bytes = (shard.desc.rows as usize)
                            .saturating_mul(shard.row_bytes.saturating_add(set_overhead_per_row));
                        let budget = per_table_budget.min(table_cache_bytes);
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
                        let data_part = shard.row_bytes - shard.scale_row_bytes;
                        let total_rows = shard.desc.rows as usize;
                        if let Some(meta) = shard.suple002_meta() {
                            let block_uncomp = meta.header.block_uncompressed_bytes();
                            let rpb = meta.header.rows_per_block as usize;
                            let mut comp_buf = vec![0u8; meta.header.max_block_bytes as usize];
                            let mut block_buf = vec![0u8; block_uncomp];
                            for bid in 0..meta.header.num_blocks {
                                let (abs_off, comp_len) = meta.block_file_span(bid)?;
                                shard.file.pread_exact(abs_off, &mut comp_buf[..comp_len])?;
                                meta.decode_block(&comp_buf[..comp_len], &mut block_buf)?;
                                let base_row = (bid as usize) * rpb;
                                let take = rpb.min(total_rows.saturating_sub(base_row));
                                for lr in 0..take {
                                    let src_off = lr * shard.row_bytes + data_part;
                                    let dst_off = (base_row + lr) * shard.scale_row_bytes;
                                    scales[dst_off..dst_off + shard.scale_row_bytes]
                                        .copy_from_slice(
                                            &block_buf[src_off..src_off + shard.scale_row_bytes],
                                        );
                                }
                            }
                        } else {
                            let rows_per_chunk = (4 * 1024 * 1024 / shard.row_bytes).max(1);
                            let mut chunk_buf = vec![0u8; rows_per_chunk * shard.row_bytes];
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
                                    scales[dst_off..dst_off + shard.scale_row_bytes]
                                        .copy_from_slice(
                                            &chunk_buf[src_off..src_off + shard.scale_row_bytes],
                                        );
                                }
                                row_cursor += take;
                            }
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
        let ram_compressed_bytes: u64 = self
            .tables
            .ram_compressed_slabs
            .values()
            .map(|v| v.len() as u64)
            .sum();
        let shard_meta_bytes: u64 = self
            .tables
            .shards
            .values()
            .map(|s| s.metadata_ram_bytes() as u64)
            .sum();
        let gpu_decoder_bytes: u64 = self
            .tables
            .gpu_decoder
            .as_ref()
            .map_or(0, |g| g.memory_bytes());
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
            .saturating_add(ram_compressed_bytes)
            .saturating_add(shard_meta_bytes)
            .saturating_add(gpu_decoder_bytes)
            .saturating_add(lut_bytes)
            .saturating_add(staging_bytes)
    }

    /// Total number of unique row/block reads issued to disk (for diagnostics & dedup verification).
    #[inline]
    pub fn disk_reads(&self) -> u64 {
        self.tables.disk_reads.load(Ordering::Relaxed)
    }

    /// Total compressed bytes read from NVMe for `SUPLE002` blocks.
    #[inline]
    pub fn compressed_bytes_read(&self) -> u64 {
        self.tables.compressed_bytes_read()
    }

    /// Total `SUPLE002` blocks decoded via a bound Metal 4 GPU PSO.
    #[inline]
    pub fn gpu_blocks_decoded(&self) -> u64 {
        self.tables.gpu_blocks_decoded()
    }

    /// Total `SUPLE002` blocks decoded via the bit-exact CPU fallback.
    #[inline]
    pub fn cpu_blocks_decoded(&self) -> u64 {
        self.tables.cpu_blocks_decoded()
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

    /// Unified cross-table parallel `RowCache` prefetch across multiple `(table_id, row_ids)`
    /// entries in a single [`GatherWorkerPool`] batch (zero OS thread spawns), run at foreground
    /// priority (full pool, ahead of background work).
    pub fn prefetch_multi(&self, reqs: &[(u32, &[u64])]) -> Result<usize, ForgeError> {
        self.tables.prefetch_multi(reqs)
    }

    /// Unified cross-table parallel gather across multiple tables in a single [`GatherWorkerPool`]
    /// batch (zero per-step OS thread spawns, 4 KiB-aligned direct DMA, and cross-table QD sharing).
    pub fn gather_multi_into(
        &self,
        reqs: &mut [MultiTableGatherRequest<'_>],
    ) -> Result<(), ForgeError> {
        self.tables.gather_multi_into(reqs)
    }

    /// Unified cross-table parallel gather that invokes `on_ready` immediately once every
    /// destination slice is populated (after `RowCache` hits, parallel `pread`, and duplicate
    /// scatter), deferring `RowCache` insertion/eviction until after `on_ready` returns.
    pub fn gather_multi_into_with_ready_hook<F>(
        &self,
        reqs: &mut [MultiTableGatherRequest<'_>],
        on_ready: F,
    ) -> Result<(), ForgeError>
    where
        F: FnOnce() -> Result<(), ForgeError>,
    {
        self.tables.gather_multi_into_with_ready_hook(reqs, on_ready)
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
        let single_set_budget = ROW_CACHE_SET_WAYS * 16 + std::mem::size_of::<RowCacheSet>();
        let mut rc = RowCache::new(single_set_budget, 16).expect("single-set row cache");
        assert_eq!(rc.set_count(), 1);
        assert!(rc.memory_bytes() <= single_set_budget);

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
    fn estimate_embedding_host_ram_bytes_matches_actual_store_accounting() {
        use superalloy_ingot::proto::{GraphContract, ProgramKind, ValueBinding, VocabContract};

        let dir = temp_dir("estimate_host_ram");
        let _c = Cleanup(dir.clone());

        let rows = 64usize;
        let row_bytes = 160usize;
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
            canonical_map_asset: "canonical.i32".to_string(),
            ..EmbeddingTableDesc::default()
        };
        let vocab_tokens = 16usize;
        let mut graph = GraphContract {
            name: "decode".to_string(),
            kind: ProgramKind::Decode as i32,
            ..GraphContract::default()
        };
        graph.inputs.push(ValueBinding {
            allocation_id: 7,
            byte_offset: 0,
            source: ValueSource::EmbeddingRows as i32,
            ..ValueBinding::default()
        });
        let serving = ServingContract {
            model_id: "org/test".to_string(),
            identity: "test".to_string(),
            vocab: Some(VocabContract {
                vocabulary: vocab_tokens as u64,
                input_vocabulary: vocab_tokens as u64,
                eos_token_ids: vec![],
                rejected_tokens: vec![],
            }),
            embedding_tables: vec![desc.clone()],
            graphs: vec![graph],
            ..ServingContract::default()
        };
        let allocations = vec![Allocation {
            id: 7,
            name: "embedding.staging".to_string(),
            nbytes: 4096,
            alignment: 16_384,
            ..Allocation::default()
        }];
        let lut_bytes = vec![0u8; vocab_tokens * std::mem::size_of::<i32>()];
        let staging_bytes = 64 * 1024usize;

        // 1. Disk mode: staging + RowCache (metadata sets via size_of::<RowCacheSet>() + payload)
        //    + resident_scales + canonical LUT.
        let cfg_disk = EmbeddingTableRuntimeConfig {
            storage: EmbeddingTableStorage::Disk,
            cache_size_bytes: 4096,
            resident_scales: true,
            worker_threads: 4,
        };
        let mut store_disk = EmbeddingTableStore::open_explicit(
            vec![(desc.clone(), ple_path.clone())],
            staging_bytes,
            true,
        )
        .unwrap()
        .with_runtime_config(cfg_disk)
        .unwrap();
        store_disk
            .set_canonical_lut_from_bytes(0, &lut_bytes)
            .unwrap();
        assert!(store_disk.row_cache(0).is_some());
        assert_eq!(
            estimate_embedding_host_ram_bytes(&serving, &allocations, &cfg_disk),
            store_disk.host_ram_bytes()
        );

        // 2. Ram mode: staging + full table payload + canonical LUT.
        let cfg_ram = EmbeddingTableRuntimeConfig {
            storage: EmbeddingTableStorage::Ram,
            cache_size_bytes: 0,
            resident_scales: false,
            worker_threads: 2,
        };
        let mut store_ram =
            EmbeddingTableStore::open_explicit(vec![(desc.clone(), ple_path.clone())], staging_bytes, true)
                .unwrap()
                .with_runtime_config(cfg_ram)
                .unwrap();
        store_ram
            .set_canonical_lut_from_bytes(0, &lut_bytes)
            .unwrap();
        assert_eq!(
            estimate_embedding_host_ram_bytes(&serving, &allocations, &cfg_ram),
            store_ram.host_ram_bytes()
        );

        // 3. Exact FrontendAsset length parity when canonical LUT asset length differs from the
        //    `vocab_tokens * 4` heuristic (e.g., 1,024 entries = 4,096 B vs 16 * 4 = 64 B).
        use superalloy_ingot::proto::{PayloadSlice, PayloadUse};
        let non_vocab_lut_bytes = vec![0u8; 1024 * std::mem::size_of::<i32>()];
        let assets = vec![FrontendAsset {
            name: "canonical.i32".to_string(),
            payload: Some(PayloadUse {
                slice: Some(PayloadSlice {
                    payload_id: vec![0u8; 32],
                    offset: 0,
                    nbytes: non_vocab_lut_bytes.len() as u64,
                }),
                ..PayloadUse::default()
            }),
            sha256: vec![0u8; 32],
        }];

        let mut store_disk_exact = EmbeddingTableStore::open_explicit(
            vec![(desc.clone(), ple_path.clone())],
            staging_bytes,
            true,
        )
        .unwrap()
        .with_runtime_config(cfg_disk)
        .unwrap();
        store_disk_exact
            .set_canonical_lut_from_bytes(0, &non_vocab_lut_bytes)
            .unwrap();
        assert_ne!(
            estimate_embedding_host_ram_bytes(&serving, &allocations, &cfg_disk),
            store_disk_exact.host_ram_bytes(),
            "vocab heuristic alone diverges when asset length differs from vocab_size"
        );
        assert_eq!(
            estimate_embedding_host_ram_bytes_with_assets(
                &serving,
                &allocations,
                &assets,
                &cfg_disk
            ),
            store_disk_exact.host_ram_bytes()
        );

        let mut store_ram_exact =
            EmbeddingTableStore::open_explicit(vec![(desc, ple_path)], staging_bytes, true)
                .unwrap()
                .with_runtime_config(cfg_ram)
                .unwrap();
        store_ram_exact
            .set_canonical_lut_from_bytes(0, &non_vocab_lut_bytes)
            .unwrap();
        assert_eq!(
            estimate_embedding_host_ram_bytes_with_assets(
                &serving,
                &allocations,
                &assets,
                &cfg_ram
            ),
            store_ram_exact.host_ram_bytes()
        );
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

        for valid in [1usize, 2, 4, 8, 16, 32, 64] {
            let cfg = EmbeddingTableRuntimeConfig {
                worker_threads: valid,
                ..EmbeddingTableRuntimeConfig::default()
            };
            assert!(cfg.validate().is_ok(), "worker_threads={valid} must be valid");
        }
        for invalid in [0usize, 3, 5, 12, 48, 128] {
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
        // Include exact per-set metadata overhead (4 sets * 128 B) in the budget.
        let tiny_budget =
            (16 * row_bytes + 4 * std::mem::size_of::<RowCacheSet>()) as u64;
        let tiny_cfg = EmbeddingTableRuntimeConfig {
            storage: EmbeddingTableStorage::Disk,
            cache_size_bytes: tiny_budget, // 4 sets * 4 ways = 16 rows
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

    #[test]
    fn unified_gather_multi_and_prefetch_multi_four_tables_parity_and_boundary_alignment() {
        let dir = temp_dir("gather_multi_4t");
        let _c = Cleanup(dir.clone());

        // 192 B rows straddle 4 KiB boundaries (4096 % 192 == 64 -> row 21 straddles 4096 B!).
        let rows = 1024usize;
        let row_bytes = 192usize;
        let scale_row_bytes = 32usize;
        let mut descs = Vec::with_capacity(4);
        let mut ref_tables = Vec::with_capacity(4);
        for t in 0..4u32 {
            let mut data = make_reference_table(rows, row_bytes);
            for (i, b) in data.iter_mut().enumerate() {
                *b ^= ((t as usize * 41 + i * 3) & 0xFF) as u8;
            }
            let name = format!("multi.shard{t}");
            let path = dir.join(format!("{name}.ple"));
            let hdr = write_ple_shard(&path, rows as u64, row_bytes, &data).unwrap();
            descs.push(EmbeddingTableDesc {
                id: t,
                name: name.clone(),
                rows: rows as u64,
                embedding_width: 160,
                scale_block: 32,
                row_bytes: row_bytes as u32,
                scale_row_bytes: scale_row_bytes as u32,
                shard_filename: format!("{name}.ple"),
                shard_sha256: hdr.sha256.to_vec(),
                ..EmbeddingTableDesc::default()
            });
            ref_tables.push(data);
        }

        // 1. M=1 single-token decode (4 tables * 1 miss, including 4 KiB-boundary straddler row 21).
        for workers in [1usize, 8usize] {
            let cfg = EmbeddingTableRuntimeConfig {
                storage: EmbeddingTableStorage::Disk,
                cache_size_bytes: 4 * 64 * row_bytes as u64,
                resident_scales: false,
                worker_threads: workers,
            };
            let store = EmbeddingTableStore::open_from_dir(&descs, &dir, 64 * 1024, true)
                .unwrap()
                .with_runtime_config(cfg)
                .unwrap();

            let m1_ids: [[u64; 1]; 4] = [[21], [42], [63], [1023]];
            let mut bufs: Vec<Vec<u8>> = (0..4).map(|_| vec![0u8; row_bytes]).collect();
            {
                let mut reqs: Vec<MultiTableGatherRequest<'_>> = bufs
                    .iter_mut()
                    .enumerate()
                    .map(|(t, b)| MultiTableGatherRequest {
                        table_id: t as u32,
                        row_ids: &m1_ids[t],
                        is_scales: false,
                        dst: b.as_mut_slice(),
                    })
                    .collect();
                store.gather_multi_into(&mut reqs).unwrap();
            }
            for t in 0..4usize {
                let rid = m1_ids[t][0] as usize;
                assert_eq!(
                    bufs[t].as_slice(),
                    &ref_tables[t][rid * row_bytes..(rid + 1) * row_bytes],
                    "M=1 gather_multi_into mismatch on table {t} (workers={workers})"
                );
            }
            assert_eq!(store.disk_reads(), 4);
            if workers == 1 {
                assert!(
                    store.tables.worker_pool.get().is_none(),
                    "worker_threads == 1 must never initialize pool in gather_multi_into"
                );
            } else {
                // 4 tables * 8 workers - 1 = 31 helpers (+ 1 caller = QD=32).
                assert_eq!(store.tables.worker_pool.get().unwrap().workers.len(), 31);
            }

            // 2. M=8 speculative batch across 4 tables (32 rows total, with slot 0 already cached!).
            let m8_ids: [Vec<u64>; 4] = [
                vec![21, 100, 200, 21, 300, 400, 500, 600],
                vec![42, 101, 201, 301, 401, 401, 501, 601],
                vec![63, 21, 22, 23, 700, 800, 900, 1000],
                vec![1023, 0, 1, 2, 511, 512, 513, 1022],
            ];
            let reads_before_m8 = store.disk_reads();
            let mut m8_bufs: Vec<Vec<u8>> = (0..4).map(|_| vec![0u8; 8 * row_bytes]).collect();
            {
                let mut reqs: Vec<MultiTableGatherRequest<'_>> = m8_bufs
                    .iter_mut()
                    .enumerate()
                    .map(|(t, b)| MultiTableGatherRequest {
                        table_id: t as u32,
                        row_ids: &m8_ids[t],
                        is_scales: false,
                        dst: b.as_mut_slice(),
                    })
                    .collect();
                store.gather_multi_into(&mut reqs).unwrap();
            }
            for t in 0..4usize {
                for (i, &rid) in m8_ids[t].iter().enumerate() {
                    let r = rid as usize;
                    assert_eq!(
                        &m8_bufs[t][i * row_bytes..(i + 1) * row_bytes],
                        &ref_tables[t][r * row_bytes..(r + 1) * row_bytes],
                        "M=8 gather_multi_into mismatch table {t} slot {i} (workers={workers})"
                    );
                }
            }
            // Slot 0 of every table hit RowCache + in-batch duplicates deduped:
            // table 0: 6 new, table 1: 6 new, table 2: 7 new, table 3: 7 new => 26 disk reads!
            assert_eq!(store.disk_reads(), reads_before_m8 + 26);

            // 3. Repeat M=8 -> 100% RowCache hit (0 new disk reads!).
            let reads_warm = store.disk_reads();
            for b in &mut m8_bufs {
                b.fill(0);
            }
            {
                let mut reqs: Vec<MultiTableGatherRequest<'_>> = m8_bufs
                    .iter_mut()
                    .enumerate()
                    .map(|(t, b)| MultiTableGatherRequest {
                        table_id: t as u32,
                        row_ids: &m8_ids[t],
                        is_scales: false,
                        dst: b.as_mut_slice(),
                    })
                    .collect();
                store.gather_multi_into(&mut reqs).unwrap();
            }
            assert_eq!(store.disk_reads(), reads_warm);

            // 4. Unified `prefetch_multi` across all 4 tables warms new rows with 0 foreground reads.
            let pf_ids: [Vec<u64>; 4] = [
                vec![777, 778],
                vec![779, 780],
                vec![781, 782],
                vec![783, 784],
            ];
            let pf_reqs: Vec<(u32, &[u64])> = (0..4)
                .map(|t| (t as u32, pf_ids[t].as_slice()))
                .collect();
            let cached = store.prefetch_multi(&pf_reqs).unwrap();
            assert_eq!(cached, 8);
            let reads_after_pf = store.disk_reads();
            let mut pf_out: Vec<Vec<u8>> = (0..4).map(|_| vec![0u8; 2 * row_bytes]).collect();
            {
                let mut reqs: Vec<MultiTableGatherRequest<'_>> = pf_out
                    .iter_mut()
                    .enumerate()
                    .map(|(t, b)| MultiTableGatherRequest {
                        table_id: t as u32,
                        row_ids: &pf_ids[t],
                        is_scales: false,
                        dst: b.as_mut_slice(),
                    })
                    .collect();
                store.gather_multi_into(&mut reqs).unwrap();
            }
            assert_eq!(store.disk_reads(), reads_after_pf);
            for t in 0..4usize {
                for (i, &rid) in pf_ids[t].iter().enumerate() {
                    let r = rid as usize;
                    assert_eq!(
                        &pf_out[t][i * row_bytes..(i + 1) * row_bytes],
                        &ref_tables[t][r * row_bytes..(r + 1) * row_bytes]
                    );
                }
            }

            // 5. Scales via `gather_multi_into`.
            let mut sc_bufs: Vec<Vec<u8>> = (0..4).map(|_| vec![0u8; 2 * scale_row_bytes]).collect();
            {
                let mut reqs: Vec<MultiTableGatherRequest<'_>> = sc_bufs
                    .iter_mut()
                    .enumerate()
                    .map(|(t, b)| MultiTableGatherRequest {
                        table_id: t as u32,
                        row_ids: &pf_ids[t],
                        is_scales: true,
                        dst: b.as_mut_slice(),
                    })
                    .collect();
                store.gather_multi_into(&mut reqs).unwrap();
            }
            for t in 0..4usize {
                for (i, &rid) in pf_ids[t].iter().enumerate() {
                    let r = rid as usize;
                    assert_eq!(
                        &sc_bufs[t][i * scale_row_bytes..(i + 1) * scale_row_bytes],
                        &ref_tables[t][r * row_bytes + (row_bytes - scale_row_bytes)..(r + 1) * row_bytes]
                    );
                }
            }
        }
    }

    #[test]
    fn prefetch_multi_streams_above_16mib_across_four_tables_without_truncation() {
        let dir = temp_dir("prefetch_multi_20mib");
        let _c = Cleanup(dir.clone());

        // 4 tables * 2560 requested rows * 2048 B = 20 MiB total unique misses (> 16 MiB old
        // truncation cap and > 8 MiB per-wave temp buffer -> exercises 3 interleaved waves across
        // all 4 tables!). Backing shards have 12,800 rows each so each table's RowCache allocates
        // >= 12,800 slots (load factor <= 0.20 -> near-zero 4-way set-associative conflict misses).
        let shard_rows = 12_800usize;
        let prefetch_rows = 2560usize;
        let row_bytes = 2048usize;
        let mut descs = Vec::with_capacity(4);
        let mut ref_tables = Vec::with_capacity(4);
        for t in 0..4u32 {
            let mut data = vec![0u8; shard_rows * row_bytes];
            for r in 0..shard_rows {
                let base = r * row_bytes;
                let tag = ((t as u64) << 32) | (r as u64);
                data[base..base + 8].copy_from_slice(&tag.to_le_bytes());
                data[base + row_bytes - 8..base + row_bytes]
                    .copy_from_slice(&(!tag).to_le_bytes());
            }
            let name = format!("pf20m.t{t}");
            let path = dir.join(format!("{name}.ple"));
            let hdr = write_ple_shard(&path, shard_rows as u64, row_bytes, &data).unwrap();
            descs.push(EmbeddingTableDesc {
                id: t,
                name: name.clone(),
                rows: shard_rows as u64,
                embedding_width: 1024,
                row_bytes: row_bytes as u32,
                shard_filename: format!("{name}.ple"),
                shard_sha256: hdr.sha256.to_vec(),
                ..EmbeddingTableDesc::default()
            });
            ref_tables.push(data);
        }

        let cfg = EmbeddingTableRuntimeConfig {
            storage: EmbeddingTableStorage::Disk,
            cache_size_bytes: 128 * 1024 * 1024,
            resident_scales: false,
            worker_threads: 8,
        };
        let store = EmbeddingTableStore::open_from_dir(&descs, &dir, 64 * 1024, true)
            .unwrap()
            .with_runtime_config(cfg)
            .unwrap();

        let pf_ids: Vec<u64> = (0..prefetch_rows as u64).map(|i| i * 5).collect();
        let reqs: Vec<(u32, &[u64])> = (0..4u32).map(|t| (t, pf_ids.as_slice())).collect();
        let cached = store.prefetch_multi(&reqs).unwrap();
        assert_eq!(
            cached,
            4 * prefetch_rows,
            "prefetch_multi MUST NOT truncate at 16 MiB across 4 tables (expected {}, got {cached})",
            4 * prefetch_rows
        );
        assert_eq!(store.disk_reads(), (4 * prefetch_rows) as u64);

        // Verify ALL 4 tables (including Tables 2 & 3 which previously suffered 100% truncation)
        // are hot in RowCache and return bit-exact bytes!
        let reads_after_pf = store.disk_reads();
        let mut out_bufs: Vec<Vec<u8>> = (0..4)
            .map(|_| vec![0u8; prefetch_rows * row_bytes])
            .collect();
        {
            let mut greqs: Vec<MultiTableGatherRequest<'_>> = out_bufs
                .iter_mut()
                .enumerate()
                .map(|(t, b)| MultiTableGatherRequest {
                    table_id: t as u32,
                    row_ids: pf_ids.as_slice(),
                    is_scales: false,
                    dst: b.as_mut_slice(),
                })
                .collect();
            store.gather_multi_into(&mut greqs).unwrap();
        }
        let extra_reads = store.disk_reads() - reads_after_pf;
        assert!(
            extra_reads < 64,
            "all 4 tables must be populated in RowCache after 20 MiB prefetch_multi (extra_reads={extra_reads})"
        );
        for t in 0..4usize {
            for (i, &rid) in pf_ids.iter().enumerate() {
                let r = rid as usize;
                assert_eq!(
                    &out_bufs[t][i * row_bytes..(i + 1) * row_bytes],
                    &ref_tables[t][r * row_bytes..(r + 1) * row_bytes],
                    "table {t} row {rid} byte mismatch"
                );
            }
            let rc = store.row_cache(t as u32).unwrap();
            assert!(
                rc.hits() > (prefetch_rows as u64 * 99) / 100,
                "table {t} RowCache hits {} too low (truncated?)",
                rc.hits()
            );
        }
    }

    #[test]
    fn row_cache_budget_adherence_frequency_scan_resistance_prefetch_protection_and_decay() {
        assert_eq!(std::mem::size_of::<RowCacheSet>(), 128);
        assert_eq!(std::mem::align_of::<RowCacheSet>(), 128);

        // 1. Strict UMA memory budget adherence (fixes +16.7% metadata over-allocation bug).
        for (budget, row_bytes) in [
            (256 * 1024 * 1024usize, 192usize),
            (1024 * 1024, 192),
            (64 * 1024, 160),
            (4096, 256),
            (192, 16),
        ] {
            let rc = RowCache::new(budget, row_bytes).expect("valid RowCache");
            assert!(
                rc.memory_bytes() <= budget,
                "RowCache over-allocated: memory_bytes {} > budget {budget} (row_bytes={row_bytes})",
                rc.memory_bytes()
            );
        }
        // Budget smaller than 1 set (4*192 + 128 = 896 B) must return None rather than over-allocate.
        assert!(RowCache::new(895, 192).is_none());
        assert!(RowCache::new(896, 192).is_some());

        // 2. Single-set cache (4 ways): frequency protection resists a 64-row cold scan!
        let single_set_budget = ROW_CACHE_SET_WAYS * 16 + std::mem::size_of::<RowCacheSet>();
        let mut rc = RowCache::new(single_set_budget, 16).unwrap();
        assert_eq!(rc.set_count(), 1);
        let hot_a = [0xAAu8; 16];
        let hot_b = [0xBBu8; 16];
        rc.insert(0, 1, &hot_a);
        rc.insert(0, 2, &hot_b);
        let mut tmp = [0u8; 16];
        // Hit hot rows multiple times to build saturating frequency.
        for _ in 0..6 {
            assert!(rc.get(0, 1, &mut tmp));
            assert!(rc.get(0, 2, &mut tmp));
        }
        // Stream 64 one-shot cold rows through the exact same set!
        for cold_id in 100u64..164 {
            let payload = [cold_id as u8; 16];
            rc.insert(0, cold_id, &payload);
        }
        // Both hot rows MUST survive the entire cold scan untouched!
        assert!(rc.get(0, 1, &mut tmp), "hot row 1 must resist cold scan");
        assert_eq!(tmp, hot_a);
        assert!(rc.get(0, 2, &mut tmp), "hot row 2 must resist cold scan");
        assert_eq!(tmp, hot_b);

        // 3. `prefetch_pending` protection: prefetched row survives eviction until consumed by `get`.
        let mut rc2 = RowCache::new(single_set_budget, 16).unwrap();
        let pf_payload = [0x77u8; 16];
        rc2.insert(0, 10, &[0x10; 16]);
        rc2.insert(0, 11, &[0x11; 16]);
        rc2.insert(0, 12, &[0x12; 16]);
        // Warm 10, 11, 12 with high frequency.
        for _ in 0..8 {
            assert!(rc2.get(0, 10, &mut tmp));
            assert!(rc2.get(0, 11, &mut tmp));
            assert!(rc2.get(0, 12, &mut tmp));
        }
        // Prefetch row 99 into the 4th way (`prefetch_pending = 1`, `freq = 0`).
        rc2.insert_prefetch(0, 99, &pf_payload);
        // Demand-insert a new cold row 200 -> must NOT evict `prefetch_pending` row 99!
        rc2.insert(0, 200, &[0xCC; 16]);
        assert!(
            rc2.get(0, 99, &mut tmp),
            "prefetch_pending row 99 must be protected until consumed by demand get"
        );
        assert_eq!(tmp, pf_payload);

        // 4. Periodic decay gracefully halves stale hot frequencies on clock progression.
        let mut rc3 = RowCache::new(single_set_budget, 16).unwrap();
        rc3.insert(0, 1, &[0x11; 16]);
        for _ in 0..15 {
            assert!(rc3.get(0, 1, &mut tmp));
        }
        assert_eq!(rc3.sets[0].meta[0] & ROW_CACHE_FREQ_MASK, 15);
        // Trigger decay via enough lookups (> decay_interval = 256) on another key.
        rc3.insert(0, 2, &[0x22; 16]);
        for _ in 0..300 {
            assert!(rc3.get(0, 2, &mut tmp));
        }
        let decayed_freq = rc3.sets[0].meta[0] & ROW_CACHE_FREQ_MASK;
        assert!(
            decayed_freq < 15,
            "stale hot row frequency should decay gracefully (still {decayed_freq})"
        );
    }

    #[test]
    fn fast_mod_u64_matches_exact_remainder_across_boundaries() {
        let divisors = [
            1u64,
            2,
            3,
            4,
            5,
            7,
            8,
            11,
            13,
            16,
            31,
            32,
            127,
            128,
            1000,
            65537,
            131_071,
            1_000_003,
            12_345_679,
            (1u64 << 32) - 1,
            (1u64 << 32) + 1,
            (1u64 << 63) - 1,
            1u64 << 63,
            (1u64 << 63) + 1,
            u64::MAX - 1,
            u64::MAX,
        ];
        let dividends = [
            0u64,
            1,
            2,
            3,
            7,
            15,
            16,
            17,
            127,
            128,
            1000,
            65535,
            65536,
            65537,
            0x1234_5678_9ABC_DEF0,
            0xDEAD_BEEF_CAFE_BABE,
            (1u64 << 63) - 1,
            1u64 << 63,
            (1u64 << 63) + 1,
            u64::MAX - 2,
            u64::MAX - 1,
            u64::MAX,
        ];
        for &d in &divisors {
            let fm = FastModU64::new(d);
            for &h in &dividends {
                assert_eq!(fm.rem(h), h % d, "FastModU64 mismatch for {h} % {d}");
            }
            for delta in [d.saturating_sub(1), d, d.saturating_add(1)] {
                assert_eq!(
                    fm.rem(delta),
                    delta % d,
                    "FastModU64 boundary mismatch for {delta} % {d}"
                );
            }
        }
    }

    #[test]
    fn gather_multi_into_with_ready_hook_fires_before_row_cache_insert() {
        let dir = std::env::temp_dir().join(format!(
            "superalloy_ple_ready_hook_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        struct Cleanup(PathBuf);
        impl Drop for Cleanup {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        let _cleanup = Cleanup(dir.clone());

        let rows = 128usize;
        let row_bytes = 128usize;
        let mut ref_data = Vec::new();
        let mut descs = Vec::new();
        for t in 0..2u32 {
            let mut data = vec![0u8; rows * row_bytes];
            for r in 0..rows {
                for b in 0..row_bytes {
                    data[r * row_bytes + b] = ((r * 31 + b * 7 + t as usize * 53) & 0xFF) as u8;
                }
            }
            let shard_name = format!("hook_t{t}.ple");
            let hdr = write_ple_shard(&dir.join(&shard_name), rows as u64, row_bytes, &data).unwrap();
            ref_data.push(data);
            descs.push(EmbeddingTableDesc {
                id: t,
                name: format!("hook_t{t}"),
                rows: rows as u64,
                embedding_width: 64,
                row_bytes: row_bytes as u32,
                shard_filename: shard_name,
                shard_sha256: hdr.sha256.to_vec(),
                ..EmbeddingTableDesc::default()
            });
        }

        let store = EmbeddingTableStore::open_from_dir(&descs, &dir, 64 * 1024, true)
            .unwrap()
            .with_runtime_config(EmbeddingTableRuntimeConfig {
                storage: EmbeddingTableStorage::Disk,
                cache_size_bytes: 2 * 64 * (row_bytes as u64 + 64),
                resident_scales: false,
                worker_threads: 4,
            })
            .unwrap();

        // 0. Empty request slice must still invoke on_ready exactly once.
        let mut empty_fired = 0usize;
        store
            .gather_multi_into_with_ready_hook(&mut [], || {
                empty_fired += 1;
                Ok(())
            })
            .unwrap();
        assert_eq!(empty_fired, 1);

        // 1. Single-table stage (reqs.len() == 1, with duplicate row IDs):
        //    on_ready MUST fire AFTER pread + dup scatter and BEFORE RowCache::insert!
        let ids_t0 = [5u64, 17, 5, 42, 17, 99];
        let mut dst_t0 = vec![0xAAu8; ids_t0.len() * row_bytes];
        let mut hook_fired = 0usize;
        let mut cache_misses_observed_in_hook = false;
        {
            let mut reqs = [MultiTableGatherRequest {
                table_id: 0,
                row_ids: &ids_t0,
                is_scales: false,
                dst: &mut dst_t0,
            }];
            store
                .gather_multi_into_with_ready_hook(&mut reqs, || {
                    hook_fired += 1;
                    // RowCache lock MUST NOT be held during on_ready, and missed rows MUST NOT
                    // be inserted yet (deferred until after on_ready returns!).
                    let mut rc = store.row_cache(0).expect("row cache present");
                    let mut probe = vec![0u8; row_bytes];
                    assert!(
                        !rc.get(0, 5, &mut probe),
                        "row 5 must NOT be in RowCache before on_ready finishes"
                    );
                    assert!(
                        !rc.get(0, 99, &mut probe),
                        "row 99 must NOT be in RowCache before on_ready finishes"
                    );
                    cache_misses_observed_in_hook = true;
                    // Disk reads are already complete when on_ready fires.
                    assert_eq!(store.disk_reads(), 4);
                    Ok(())
                })
                .unwrap();
        }
        assert_eq!(hook_fired, 1);
        assert!(cache_misses_observed_in_hook);
        for (i, &rid) in ids_t0.iter().enumerate() {
            let r = rid as usize;
            assert_eq!(
                &dst_t0[i * row_bytes..(i + 1) * row_bytes],
                &ref_data[0][r * row_bytes..(r + 1) * row_bytes],
                "single-table ready-hook mismatch at slot {i} (row {rid})"
            );
        }

        // Immediately after gather returns, all 4 unique rows MUST now reside in RowCache!
        let reads_after_first = store.disk_reads();
        let mut dst_t0_hit = vec![0u8; ids_t0.len() * row_bytes];
        let mut second_fired = 0usize;
        {
            let mut reqs = [MultiTableGatherRequest {
                table_id: 0,
                row_ids: &ids_t0,
                is_scales: false,
                dst: &mut dst_t0_hit,
            }];
            store
                .gather_multi_into_with_ready_hook(&mut reqs, || {
                    second_fired += 1;
                    Ok(())
                })
                .unwrap();
        }
        assert_eq!(second_fired, 1);
        assert_eq!(
            store.disk_reads(),
            reads_after_first,
            "second gather must hit deferred RowCache with 0 extra disk reads"
        );
        assert_eq!(dst_t0_hit, dst_t0);

        // 2. Multi-table batch (reqs.len() == 2, with duplicates on table 1):
        let ids_t1 = [3u64, 11, 3, 27];
        let mut dst_t0_m = vec![0u8; ids_t0.len() * row_bytes];
        let mut dst_t1_m = vec![0u8; ids_t1.len() * row_bytes];
        let mut multi_fired = 0usize;
        {
            let mut reqs = [
                MultiTableGatherRequest {
                    table_id: 0,
                    row_ids: &ids_t0,
                    is_scales: false,
                    dst: &mut dst_t0_m,
                },
                MultiTableGatherRequest {
                    table_id: 1,
                    row_ids: &ids_t1,
                    is_scales: false,
                    dst: &mut dst_t1_m,
                },
            ];
            store
                .gather_multi_into_with_ready_hook(&mut reqs, || {
                    multi_fired += 1;
                    let mut rc1 = store.row_cache(1).expect("table 1 cache");
                    let mut probe = vec![0u8; row_bytes];
                    assert!(
                        !rc1.get(1, 3, &mut probe),
                        "table 1 row 3 must not be inserted into RowCache before on_ready"
                    );
                    Ok(())
                })
                .unwrap();
        }
        assert_eq!(multi_fired, 1);
        assert_eq!(dst_t0_m, dst_t0);
        for (i, &rid) in ids_t1.iter().enumerate() {
            let r = rid as usize;
            assert_eq!(
                &dst_t1_m[i * row_bytes..(i + 1) * row_bytes],
                &ref_data[1][r * row_bytes..(r + 1) * row_bytes]
            );
        }
        // Now table 1's rows MUST be cached!
        let mut rc1 = store.row_cache(1).unwrap();
        let mut probe = vec![0u8; row_bytes];
        assert!(rc1.get(1, 3, &mut probe));
        assert!(rc1.get(1, 11, &mut probe));
        assert!(rc1.get(1, 27, &mut probe));
    }

    #[test]
    fn concurrent_prefetch_multi_and_gather_multi_into_priority_and_bit_exact() {
        use std::sync::Barrier;

        // 1. `dispatch_helpers` must enqueue `high_priority` foreground jobs ahead of background jobs.
        let shared = Arc::new(PoolShared {
            queue: Mutex::new(PoolQueue {
                jobs: VecDeque::with_capacity(8),
                shutdown: false,
            }),
            cvar: Condvar::new(),
        });
        let pool = GatherWorkerPool {
            shared: Arc::clone(&shared),
            workers: Vec::new(),
        };
        let bg_marker = 0u8;
        let fg_marker = 0u8;
        let bg_ctx = (&bg_marker as *const u8) as *const StealBatchContext;
        let fg_ctx = (&fg_marker as *const u8) as *const StealBatchContext;
        pool.dispatch_helpers(bg_ctx, 3, false);
        pool.dispatch_helpers(fg_ctx, 2, true);
        {
            let q = shared.queue.lock().unwrap();
            let order: Vec<usize> = q.jobs.iter().map(|j| j.ctx_addr()).collect();
            let expected = vec![
                fg_ctx as usize,
                fg_ctx as usize,
                bg_ctx as usize,
                bg_ctx as usize,
                bg_ctx as usize,
            ];
            assert_eq!(
                order, expected,
                "high_priority jobs must enqueue ahead of background jobs"
            );
        }
        drop(pool);

        // 2. Concurrent background `prefetch_multi_background` + foreground `gather_multi_into`
        // on the same `StoreTables` must complete cleanly and produce bit-exact rows.
        let dir = temp_dir("concurrent_prefetch_gather");
        let _c = Cleanup(dir.clone());
        let rows = 4096usize;
        let row_bytes = 192usize;
        let mut descs = Vec::with_capacity(2);
        let mut ref_tables = Vec::with_capacity(2);
        for t in 0..2u32 {
            let mut data = make_reference_table(rows, row_bytes);
            for (i, b) in data.iter_mut().enumerate() {
                *b ^= ((t as usize * 67 + i * 5) & 0xFF) as u8;
            }
            let name = format!("conc.shard{t}");
            let hdr = write_ple_shard(
                &dir.join(format!("{name}.ple")),
                rows as u64,
                row_bytes,
                &data,
            )
            .unwrap();
            descs.push(EmbeddingTableDesc {
                id: t,
                name: name.clone(),
                rows: rows as u64,
                embedding_width: 160,
                scale_block: 32,
                row_bytes: row_bytes as u32,
                scale_row_bytes: 0,
                shard_filename: format!("{name}.ple"),
                shard_sha256: hdr.sha256.to_vec(),
                ..EmbeddingTableDesc::default()
            });
            ref_tables.push(data);
        }
        let cfg = EmbeddingTableRuntimeConfig {
            storage: EmbeddingTableStorage::Disk,
            cache_size_bytes: 2 * 2048 * row_bytes as u64,
            resident_scales: false,
            worker_threads: 8,
        };
        let store = EmbeddingTableStore::open_from_dir(&descs, &dir, 64 * 1024, true)
            .unwrap()
            .with_runtime_config(cfg)
            .unwrap();
        let tables = store.clone_shared_tables();
        let barrier = Arc::new(Barrier::new(2));

        let prefetch_tables = Arc::clone(&tables);
        let prefetch_barrier = Arc::clone(&barrier);
        let prefetch_handle = thread::spawn(move || {
            prefetch_barrier.wait();
            for iter in 0..4usize {
                let base = 1024 + iter * 512;
                let ids_t0: Vec<u64> = (0..512).map(|i| (base + i) as u64).collect();
                let ids_t1: Vec<u64> = (0..512).map(|i| (base + i + 37) as u64).collect();
                let reqs: Vec<(u32, &[u64])> = vec![
                    (0, ids_t0.as_slice()),
                    (1, ids_t1.as_slice()),
                ];
                let cached = prefetch_tables
                    .prefetch_multi_background(&reqs)
                    .expect("concurrent prefetch_multi_background");
                assert!(
                    cached > 0,
                    "prefetch_multi_background must warm rows on iteration {iter}"
                );
            }
        });

        barrier.wait();
        let mut gathered = 0usize;
        for _ in 0..4 {
            let ids_t0: Vec<u64> = (0..48).map(|i| (i * 7 + 3) as u64).collect();
            let ids_t1: Vec<u64> = (0..48).map(|i| (i * 5 + 11) as u64).collect();
            let mut buf_t0 = vec![0u8; ids_t0.len() * row_bytes];
            let mut buf_t1 = vec![0u8; ids_t1.len() * row_bytes];
            {
                let mut reqs = [
                    MultiTableGatherRequest {
                        table_id: 0,
                        row_ids: &ids_t0,
                        is_scales: false,
                        dst: buf_t0.as_mut_slice(),
                    },
                    MultiTableGatherRequest {
                        table_id: 1,
                        row_ids: &ids_t1,
                        is_scales: false,
                        dst: buf_t1.as_mut_slice(),
                    },
                ];
                tables
                    .gather_multi_into(&mut reqs)
                    .expect("concurrent gather_multi_into");
            }
            for (i, &rid) in ids_t0.iter().enumerate() {
                let r = rid as usize;
                assert_eq!(
                    &buf_t0[i * row_bytes..(i + 1) * row_bytes],
                    &ref_tables[0][r * row_bytes..(r + 1) * row_bytes]
                );
            }
            for (i, &rid) in ids_t1.iter().enumerate() {
                let r = rid as usize;
                assert_eq!(
                    &buf_t1[i * row_bytes..(i + 1) * row_bytes],
                    &ref_tables[1][r * row_bytes..(r + 1) * row_bytes]
                );
            }
            gathered += ids_t0.len() + ids_t1.len();
        }
        prefetch_handle
            .join()
            .expect("prefetch thread must not panic/deadlock");
        assert_eq!(gathered, 4 * (48 + 48));
    }

    #[test]
    fn suple002_ple_store_disk_rowcache_ram_and_block_packing_parity() {
        use superalloy_ingot::ple_test_support::{make_skewed_bf16, make_skewed_fp8};

        let dir = temp_dir("suple002_parity");
        let _c = Cleanup(dir.clone());

        // Table 0: Wide BF16 K=3072 (rows_per_block=1, bf16_tans_4l -> 1-sector NVMe cliff)
        let t0_rows = 32usize;
        let t0_k = 3072usize;
        let t0_rb = t0_k * 2;
        let t0_ref = make_skewed_bf16(t0_rows, t0_k, 0x0F1E_2D3C_4B5A_6978);
        let t0_path = dir.join("wide_bf16.ple");
        let t0_hdr = write_suple002_compressed(
            &t0_path,
            Suple002Codec::Bf16Tans4L,
            t0_rows as u64,
            t0_k as u32,
            1,
            t0_rb,
            &t0_ref,
        )
        .unwrap();
        let t0_desc = EmbeddingTableDesc {
            id: 0,
            name: "wide_bf16".to_string(),
            rows: t0_rows as u64,
            embedding_width: t0_k as u32,
            row_bytes: t0_rb as u32,
            shard_filename: "wide_bf16.ple".to_string(),
            shard_sha256: t0_hdr.sha256.to_vec(),
            ..EmbeddingTableDesc::default()
        };

        // Table 1: Narrow BF16 head-rows K=96 packed rows_per_block=32 -> K_block=3072 (non-divisible 75 rows)
        let t1_rows = 75usize;
        let t1_k = 96usize;
        let t1_rb = t1_k * 2;
        let t1_ref = make_skewed_bf16(t1_rows, t1_k, 0x0F1E_2D3C_4B5A_6978);
        let t1_path = dir.join("narrow_heads.ple");
        let t1_hdr = write_suple002_compressed(
            &t1_path,
            Suple002Codec::Bf16PairHuff32L,
            t1_rows as u64,
            t1_k as u32,
            32,
            t1_rb,
            &t1_ref,
        )
        .unwrap();
        let t1_desc = EmbeddingTableDesc {
            id: 1,
            name: "narrow_heads".to_string(),
            rows: t1_rows as u64,
            embedding_width: t1_k as u32,
            row_bytes: t1_rb as u32,
            shard_filename: "narrow_heads.ple".to_string(),
            shard_sha256: t1_hdr.sha256.to_vec(),
            ..EmbeddingTableDesc::default()
        };

        // Table 2: FP8 K=2048 (fp8_pairhuff_4l, rows_per_block=1)
        let t2_rows = 40usize;
        let t2_k = 2048usize;
        let t2_rb = t2_k;
        let t2_ref = make_skewed_fp8(t2_rows, t2_k, 0xA5A5_5A5A_1357_2468);
        let t2_path = dir.join("fp8_ple.ple");
        let t2_hdr = write_suple002_compressed(
            &t2_path,
            Suple002Codec::Fp8PairHuff4L,
            t2_rows as u64,
            t2_k as u32,
            1,
            t2_rb,
            &t2_ref,
        )
        .unwrap();
        let t2_desc = EmbeddingTableDesc {
            id: 2,
            name: "fp8_ple".to_string(),
            rows: t2_rows as u64,
            embedding_width: t2_k as u32,
            row_bytes: t2_rb as u32,
            shard_filename: "fp8_ple.ple".to_string(),
            shard_sha256: t2_hdr.sha256.to_vec(),
            ..EmbeddingTableDesc::default()
        };

        // Table 3: Legacy SUPLE001 table mixed in the exact same store!
        let t3_rows = 32usize;
        let t3_rb = 256usize;
        let t3_ref = make_reference_table(t3_rows, t3_rb);
        let t3_path = dir.join("legacy_v1.ple");
        let t3_hdr = write_ple_shard(&t3_path, t3_rows as u64, t3_rb, &t3_ref).unwrap();
        let t3_desc = EmbeddingTableDesc {
            id: 3,
            name: "legacy_v1".to_string(),
            rows: t3_rows as u64,
            embedding_width: 128,
            row_bytes: t3_rb as u32,
            shard_filename: "legacy_v1.ple".to_string(),
            shard_sha256: t3_hdr.sha256.to_vec(),
            ..EmbeddingTableDesc::default()
        };

        let descs = vec![t0_desc, t1_desc, t2_desc, t3_desc];

        // 1. Disk mode with RowCache + prefetch_multi + mixed SUPLE001/SUPLE002 gather_multi_into
        let mut store = EmbeddingTableStore::open_from_dir(&descs, &dir, 512 * 1024, true)
            .expect("open_from_dir mixed SUPLE001/SUPLE002")
            .with_runtime_config(EmbeddingTableRuntimeConfig {
                storage: EmbeddingTableStorage::Disk,
                cache_size_bytes: 2 * 1024 * 1024,
                resident_scales: false,
                worker_threads: 4,
            })
            .expect("apply disk config");

        assert!(store.shard(0).unwrap().is_suple002());
        assert!(store.shard(1).unwrap().is_suple002());
        assert!(store.shard(2).unwrap().is_suple002());
        assert!(!store.shard(3).unwrap().is_suple002());

        // Gather Table 0 with duplicates -> verifies block dedup & compressed bytes < uncompressed bytes!
        let ids0 = vec![31u64, 0, 15, 0, 31, 7];
        let got0 = store.gather_rows(0, &ids0).unwrap();
        for (i, &rid) in ids0.iter().enumerate() {
            assert_eq!(
                &got0[i * t0_rb..(i + 1) * t0_rb],
                &t0_ref[(rid as usize) * t0_rb..(rid as usize + 1) * t0_rb]
            );
        }
        // Only 4 unique blocks read, and compressed bytes read < 4 * 6144 B (and avg <= 4096 B)!
        assert_eq!(store.disk_reads(), 4);
        assert!(store.compressed_bytes_read() < (4 * t0_rb) as u64);
        assert!(store.compressed_bytes_read() <= 4 * 4096);
        assert_eq!(store.cpu_blocks_decoded(), 4);
        assert_eq!(store.gpu_blocks_decoded(), 0);

        // Repeat gather hits RowCache with ZERO additional disk reads!
        let got0_cached = store.gather_rows(0, &ids0).unwrap();
        assert_eq!(got0_cached.len(), ids0.len() * t0_rb);
        assert_eq!(store.disk_reads(), 4);

        // Gather Table 1 (rows_per_block=32): rows 0, 5, 31 share block 0; rows 64, 74 share tail block 2!
        let reads_before = store.disk_reads();
        let ids1 = vec![0u64, 5, 31, 64, 74, 32];
        let got1 = store.gather_rows(1, &ids1).unwrap();
        for (i, &rid) in ids1.iter().enumerate() {
            assert_eq!(
                &got1[i * t1_rb..(i + 1) * t1_rb],
                &t1_ref[(rid as usize) * t1_rb..(rid as usize + 1) * t1_rb]
            );
        }
        // 6 rows spanning only 3 blocks -> exactly 3 block reads!
        assert_eq!(store.disk_reads() - reads_before, 3);

        // Mixed multi-table gather (SUPLE002 + SUPLE001) + ready hook!
        let m_ids0 = vec![1u64, 2, 3, 4];
        let m_ids1 = vec![10u64, 40, 70];
        let m_ids2 = vec![0u64, 19, 39, 19];
        let m_ids3 = vec![5u64, 12, 31];
        let mut b0 = vec![0u8; m_ids0.len() * t0_rb];
        let mut b1 = vec![0u8; m_ids1.len() * t1_rb];
        let mut b2 = vec![0u8; m_ids2.len() * t2_rb];
        let mut b3 = vec![0u8; m_ids3.len() * t3_rb];
        let mut hook_called = false;
        {
            let mut reqs = [
                MultiTableGatherRequest {
                    table_id: 0,
                    row_ids: &m_ids0,
                    is_scales: false,
                    dst: &mut b0,
                },
                MultiTableGatherRequest {
                    table_id: 1,
                    row_ids: &m_ids1,
                    is_scales: false,
                    dst: &mut b1,
                },
                MultiTableGatherRequest {
                    table_id: 2,
                    row_ids: &m_ids2,
                    is_scales: false,
                    dst: &mut b2,
                },
                MultiTableGatherRequest {
                    table_id: 3,
                    row_ids: &m_ids3,
                    is_scales: false,
                    dst: &mut b3,
                },
            ];
            store
                .gather_multi_into_with_ready_hook(&mut reqs, || {
                    hook_called = true;
                    Ok(())
                })
                .unwrap();
        }
        assert!(hook_called);
        for (i, &r) in m_ids0.iter().enumerate() {
            assert_eq!(&b0[i * t0_rb..(i + 1) * t0_rb], &t0_ref[(r as usize) * t0_rb..(r as usize + 1) * t0_rb]);
        }
        for (i, &r) in m_ids1.iter().enumerate() {
            assert_eq!(&b1[i * t1_rb..(i + 1) * t1_rb], &t1_ref[(r as usize) * t1_rb..(r as usize + 1) * t1_rb]);
        }
        for (i, &r) in m_ids2.iter().enumerate() {
            assert_eq!(&b2[i * t2_rb..(i + 1) * t2_rb], &t2_ref[(r as usize) * t2_rb..(r as usize + 1) * t2_rb]);
        }
        for (i, &r) in m_ids3.iter().enumerate() {
            assert_eq!(&b3[i * t3_rb..(i + 1) * t3_rb], &t3_ref[(r as usize) * t3_rb..(r as usize + 1) * t3_rb]);
        }

        // Prefetch multi across SUPLE002 + SUPLE001 warms RowCache with 0 misses afterward.
        let pf_ids0 = vec![20u64, 21, 22];
        let pf_ids2 = vec![10u64, 11, 12];
        let pf_ids3 = vec![2u64, 3];
        let prefetched = store
            .prefetch_multi(&[(0, &pf_ids0), (2, &pf_ids2), (3, &pf_ids3)])
            .unwrap();
        assert_eq!(prefetched, 8);
        let reads_after_pf = store.disk_reads();
        let _ = store.gather_rows(0, &pf_ids0).unwrap();
        let _ = store.gather_rows(2, &pf_ids2).unwrap();
        let _ = store.gather_rows(3, &pf_ids3).unwrap();
        assert_eq!(store.disk_reads(), reads_after_pf);

        // 2. RAM mode retains compact compressed slabs (less RAM than uncompressed) with 0 disk reads!
        let mut ram_store = EmbeddingTableStore::open_from_dir(&descs, &dir, 256 * 1024, true)
            .unwrap()
            .with_runtime_config(EmbeddingTableRuntimeConfig {
                storage: EmbeddingTableStorage::Ram,
                cache_size_bytes: 0,
                resident_scales: false,
                worker_threads: 4,
            })
            .unwrap();
        let uncomp_total = (t0_ref.len() + t1_ref.len() + t2_ref.len() + t3_ref.len()) as u64;
        assert!(
            ram_store.host_ram_bytes() < uncomp_total + 256 * 1024,
            "compressed RAM store should occupy less RAM than uncompressed + staging"
        );
        let ram_got0 = ram_store.gather_rows(0, &[0, 15, 31]).unwrap();
        assert_eq!(&ram_got0[0..t0_rb], &t0_ref[0..t0_rb]);
        assert_eq!(&ram_got0[t0_rb..2 * t0_rb], &t0_ref[15 * t0_rb..16 * t0_rb]);
        assert_eq!(&ram_got0[2 * t0_rb..3 * t0_rb], &t0_ref[31 * t0_rb..32 * t0_rb]);
        assert_eq!(ram_store.disk_reads(), 0);

        // Parallel RAM-mode CPU decode (>= 8 unique blocks, worker_threads=4) runs on the
        // persistent GatherWorkerPool with zero per-step OS thread spawns.
        let ram_ids_many: Vec<u64> = (0..16).collect();
        let ram_many_1 = ram_store.gather_rows(0, &ram_ids_many).unwrap().to_vec();
        for (i, &rid) in ram_ids_many.iter().enumerate() {
            assert_eq!(
                &ram_many_1[i * t0_rb..(i + 1) * t0_rb],
                &t0_ref[(rid as usize) * t0_rb..(rid as usize + 1) * t0_rb]
            );
        }
        let pool_ptr_1 = ram_store
            .tables
            .worker_pool
            .get()
            .expect("parallel RAM-mode decode initializes persistent GatherWorkerPool")
            as *const GatherWorkerPool;
        let ram_many_2 = ram_store.gather_rows(0, &ram_ids_many).unwrap().to_vec();
        assert_eq!(ram_many_2, ram_many_1);
        let pool_ptr_2 = ram_store
            .tables
            .worker_pool
            .get()
            .expect("persistent GatherWorkerPool reused across steps")
            as *const GatherWorkerPool;
        assert_eq!(pool_ptr_1, pool_ptr_2);
        assert_eq!(ram_store.disk_reads(), 0);
    }

    #[test]
    fn suple002_ple_store_rejects_tampered_sha_and_oob_rows() {
        let dir = temp_dir("suple002_errors");
        let _c = Cleanup(dir.clone());

        let rows = 16usize;
        let k = 128usize;
        let raw = superalloy_ingot::ple_test_support::make_skewed_fp8(
            rows,
            k,
            0xA5A5_5A5A_1357_2468,
        );
        let path = dir.join("bad_fp8.ple");
        let hdr = write_suple002_compressed(
            &path,
            Suple002Codec::Fp8Tans4L,
            rows as u64,
            k as u32,
            1,
            k,
            &raw,
        )
        .unwrap();

        let bad_sha_desc = EmbeddingTableDesc {
            id: 0,
            name: "bad_fp8".to_string(),
            rows: rows as u64,
            embedding_width: k as u32,
            row_bytes: k as u32,
            shard_filename: "bad_fp8.ple".to_string(),
            shard_sha256: vec![0xEE; 32],
            ..EmbeddingTableDesc::default()
        };
        assert!(EmbeddingTableStore::open_explicit(vec![(bad_sha_desc, path.clone())], 4096, false).is_err());

        let good_desc = EmbeddingTableDesc {
            id: 0,
            name: "bad_fp8".to_string(),
            rows: rows as u64,
            embedding_width: k as u32,
            row_bytes: k as u32,
            shard_filename: "bad_fp8.ple".to_string(),
            shard_sha256: hdr.sha256.to_vec(),
            ..EmbeddingTableDesc::default()
        };
        let mut store =
            EmbeddingTableStore::open_explicit(vec![(good_desc.clone(), path.clone())], 4096, true)
                .unwrap();
        assert!(store.gather_rows(0, &[rows as u64]).is_err());

        // Corrupt 1 payload byte -> verify_checksum=true must reject!
        let mut bytes = fs::read(&path).unwrap();
        bytes[hdr.data_offset as usize] ^= 0x40;
        fs::write(&path, &bytes).unwrap();
        assert!(EmbeddingTableStore::open_explicit(vec![(good_desc, path)], 4096, true).is_err());
    }

    #[test]
    fn suple002_row_offset_explicitly_rejected_and_ready_hook_fires_before_cache_insert() {
        let dir = temp_dir("suple002_ready_hook");
        let _c = Cleanup(dir.clone());

        let rows = 32usize;
        let k = 256usize;
        let rb = k * 2;
        let raw = superalloy_ingot::ple_test_support::make_skewed_bf16(
            rows,
            k,
            0x0F1E_2D3C_4B5A_6978,
        );
        let path = dir.join("hook_bf16.ple");
        let hdr = write_suple002_compressed(
            &path,
            Suple002Codec::Bf16Tans4L,
            rows as u64,
            k as u32,
            1,
            rb,
            &raw,
        )
        .unwrap();
        let desc = EmbeddingTableDesc {
            id: 0,
            name: "hook_bf16".to_string(),
            rows: rows as u64,
            embedding_width: k as u32,
            row_bytes: rb as u32,
            shard_filename: "hook_bf16.ple".to_string(),
            shard_sha256: hdr.sha256.to_vec(),
            ..EmbeddingTableDesc::default()
        };

        let store = EmbeddingTableStore::open_from_dir(&[desc], &dir, 64 * 1024, true)
            .unwrap()
            .with_runtime_config(EmbeddingTableRuntimeConfig {
                storage: EmbeddingTableStorage::Disk,
                cache_size_bytes: 256 * 1024,
                resident_scales: false,
                worker_threads: 4,
            })
            .unwrap();

        // R1-SF4: SUPLE002 shards explicitly reject fixed-stride row_offset/scale_offset while
        // `validate_row_id` enforces bounds cleanly.
        let shard = store.shard(0).unwrap();
        assert!(shard.validate_row_id(0).is_ok());
        assert!(shard.validate_row_id(rows as u64).is_err());
        assert!(shard.row_offset(0).is_err());
        assert!(shard.scale_offset(0).is_err());

        // R1-SF1: `on_ready()` MUST fire BEFORE missed SUPLE002 rows are inserted into RowCache!
        let ids = vec![1u64, 5, 11, 23];
        let mut dst = vec![0u8; ids.len() * rb];
        let mut probe_scratch = vec![0u8; rb];
        let mut saw_uncached_in_hook = false;
        {
            let mut reqs = [MultiTableGatherRequest {
                table_id: 0,
                row_ids: &ids,
                is_scales: false,
                dst: &mut dst,
            }];
            store
                .gather_multi_into_with_ready_hook(&mut reqs, || {
                    let mut rc = store.row_cache(0).unwrap();
                    let hit = rc.get(0, 5, &mut probe_scratch);
                    saw_uncached_in_hook = !hit;
                    Ok(())
                })
                .unwrap();
        }
        assert!(
            saw_uncached_in_hook,
            "on_ready() must fire BEFORE SUPLE002 misses are inserted into RowCache"
        );
        for (i, &r) in ids.iter().enumerate() {
            assert_eq!(
                &dst[i * rb..(i + 1) * rb],
                &raw[(r as usize) * rb..(r as usize + 1) * rb]
            );
        }
        // After gather returns, Phase 3 has inserted all misses -> 0 additional disk reads!
        let reads_after = store.disk_reads();
        let mut dst2 = vec![0u8; ids.len() * rb];
        store.gather_rows_into(0, &ids, &mut dst2).unwrap();
        assert_eq!(store.disk_reads(), reads_after);
        assert_eq!(dst2, dst);
    }
}
