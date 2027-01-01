//! 16 KiB-aligned `.ple` binary embedding shard formats (`SUPLE001` uncompressed and
//! `SUPLE002` bit-exact lossless compressed) for Per-Layer Embedding (PLE) and external
//! n-gram lookup tables.
//!
//! - **`SUPLE001`** (v1): Fixed-stride uncompressed 16 KiB-aligned shards (`write_ple_shard`,
//!   [`PleShardWriter`], [`PleHeader`]). 100% backward-compatible.
//! - **`SUPLE002`** (v2): Self-describing block-compressed 16 KiB-aligned shards supporting
//!   `Raw` and all 8 row-granular lossless BF16/FP8 codecs (`tANS` & `PairHuff`), with
//!   configurable `rows_per_block >= 1`, shared per-table decode LUT, `u64` prefix-sum block
//!   byte offsets, fail-closed validation, O(1)-RAM streaming [`Suple002Writer`], one-shot
//!   [`write_suple002_from_encoded`] / [`write_suple002_compressed`], and unified [`PleFile`]
//!   reader.

use std::fs;
use std::path::Path;

use sha2::{Digest, Sha256};
use superalloy_flux::{align_up, DirectFile, PAGE_SIZE_BYTES};

use crate::error::IngotError;
pub use crate::ple_codec::{
    decode_suple002_block, encode_suple002_blocks, EncodedSuple002Blocks, Suple002Codec,
    Suple002Lut, PLE_PAIRHUFF_LUT_MASK, PLE_PAIRHUFF_LUT_SIZE, PLE_PAIRHUFF_MAX_LEN, PLE_TANS_L,
    PLE_TANS_LOG_L, PLE_TANS_MASK, SUPLE002_GUARD_BYTES,
};

/// Magic header for native 16 KiB-aligned `SUPLE001` uncompressed `.ple` shards.
pub const PLE_MAGIC: &[u8; 8] = b"SUPLE001";
/// Supported `SUPLE001` binary format version.
pub const PLE_FORMAT_VERSION: u32 = 1;
/// Required NVMe direct-I/O alignment (Apple Silicon 16 KiB page size).
pub const PLE_ALIGNMENT_BYTES: usize = PAGE_SIZE_BYTES;

/// Magic header for native 16 KiB-aligned `SUPLE002` compressed `.ple` shards.
pub const SUPLE002_MAGIC: &[u8; 8] = b"SUPLE002";
/// Supported `SUPLE002` binary format version.
pub const SUPLE002_FORMAT_VERSION: u32 = 2;
/// Fixed structured header byte size at the start of a `SUPLE002` 16 KiB header page.
pub const SUPLE002_HEADER_BYTES: usize = 128;
/// Required alignment for `SUPLE002` metadata blobs (`lut_offset`, `offsets_offset`).
pub const SUPLE002_META_ALIGN_BYTES: u64 = 16;
/// Hard safety cap on a single compressed block length (`64 MiB`).
pub const MAX_SUPLE002_BLOCK_BYTES: u32 = 64 * 1024 * 1024;
/// Hard safety cap on the in-memory `u64` block-offset table length (`256 MiB`, 33.5M blocks).
pub const MAX_SUPLE002_OFFSETS_BYTES: u64 = 256 * 1024 * 1024;

// ============================================================================
// SUPLE001 (v1 Uncompressed Fixed-Stride)
// ============================================================================

/// Metadata header encoded in the first 68 bytes of a 16 KiB-aligned `SUPLE001` `.ple` shard.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PleHeader {
    pub version: u32,
    pub rows: u64,
    pub row_bytes: u64,
    pub data_offset: u64,
    pub sha256: [u8; 32],
}

impl PleHeader {
    /// Encode header into a zero-padded 16 KiB block.
    pub fn encode_page(&self) -> Vec<u8> {
        let mut page = vec![0u8; PLE_ALIGNMENT_BYTES];
        page[0..8].copy_from_slice(PLE_MAGIC);
        page[8..12].copy_from_slice(&self.version.to_le_bytes());
        page[12..20].copy_from_slice(&self.rows.to_le_bytes());
        page[20..28].copy_from_slice(&self.row_bytes.to_le_bytes());
        page[28..36].copy_from_slice(&self.data_offset.to_le_bytes());
        page[36..68].copy_from_slice(&self.sha256);
        page
    }

    /// Decode and validate a `SUPLE001` `.ple` header from a 68+ byte slice.
    pub fn decode(raw: &[u8]) -> Result<Self, IngotError> {
        if raw.len() < 68 {
            return Err(IngotError::ContractValidation(
                "PLE header truncated (< 68 bytes)".to_string(),
            ));
        }
        if &raw[0..8] != PLE_MAGIC {
            return Err(IngotError::ContractValidation(
                "invalid PLE shard magic".to_string(),
            ));
        }
        let version = u32::from_le_bytes(raw[8..12].try_into().unwrap());
        if version != PLE_FORMAT_VERSION {
            return Err(IngotError::ContractValidation(format!(
                "unsupported PLE shard version {version} (expected {PLE_FORMAT_VERSION})"
            )));
        }
        let rows = u64::from_le_bytes(raw[12..20].try_into().unwrap());
        let row_bytes = u64::from_le_bytes(raw[20..28].try_into().unwrap());
        let data_offset = u64::from_le_bytes(raw[28..36].try_into().unwrap());
        let mut sha256 = [0u8; 32];
        sha256.copy_from_slice(&raw[36..68]);

        if rows == 0 || row_bytes == 0 {
            return Err(IngotError::ContractValidation(
                "PLE header rows and row_bytes must be > 0".to_string(),
            ));
        }
        if data_offset == 0 || (data_offset as usize) % PLE_ALIGNMENT_BYTES != 0 {
            return Err(IngotError::ContractValidation(format!(
                "PLE data_offset {data_offset} is not {PLE_ALIGNMENT_BYTES}-byte aligned"
            )));
        }
        Ok(Self {
            version,
            rows,
            row_bytes,
            data_offset,
            sha256,
        })
    }
}

/// Chunked O(1)-RAM streaming writer for 16 KiB-aligned `SUPLE001` `.ple` shards.
///
/// Writes directly via `DirectFile` (`F_NOCACHE`), hashes payload bytes incrementally with
/// SHA-256, pads payload tail to a 16 KiB boundary, and commits the finalized 16 KiB header
/// page + `sync_data()` on [`PleShardWriter::finish`].
#[derive(Debug)]
pub struct PleShardWriter {
    file: DirectFile,
    rows: u64,
    row_bytes: u64,
    expected_bytes: u64,
    written_bytes: u64,
    data_offset: u64,
    hasher: Sha256,
}

impl PleShardWriter {
    /// Create a new streaming `.ple` shard writer at `path` for `rows` x `row_bytes`.
    pub fn create(
        path: impl AsRef<Path>,
        rows: u64,
        row_bytes: u64,
    ) -> Result<Self, IngotError> {
        if rows == 0 || row_bytes == 0 {
            return Err(IngotError::ContractValidation(
                "PLE shard rows and row_bytes must be > 0".to_string(),
            ));
        }
        let expected_bytes = rows.checked_mul(row_bytes).ok_or_else(|| {
            IngotError::ContractValidation("PLE shard byte size overflow".to_string())
        })?;
        let path_ref = path.as_ref();
        if let Some(parent) = path_ref.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|e| IngotError::io("create ple dir", e))?;
            }
        }
        let file = DirectFile::create_readwrite(path_ref)?;
        // Reserve the 16 KiB header page upfront; finalized header is written on `finish()`.
        let placeholder = vec![0u8; PLE_ALIGNMENT_BYTES];
        file.pwrite_exact(0, &placeholder)?;
        Ok(Self {
            file,
            rows,
            row_bytes,
            expected_bytes,
            written_bytes: 0,
            data_offset: PLE_ALIGNMENT_BYTES as u64,
            hasher: Sha256::new(),
        })
    }

    #[inline]
    pub fn rows(&self) -> u64 {
        self.rows
    }

    #[inline]
    pub fn row_bytes(&self) -> u64 {
        self.row_bytes
    }

    #[inline]
    pub fn bytes_written(&self) -> u64 {
        self.written_bytes
    }

    #[inline]
    pub fn expected_bytes(&self) -> u64 {
        self.expected_bytes
    }

    /// Append a payload chunk directly to NVMe (`F_NOCACHE`) and update the incremental SHA-256.
    pub fn write_chunk(&mut self, bytes: &[u8]) -> Result<(), IngotError> {
        if bytes.is_empty() {
            return Ok(());
        }
        let next_written = self
            .written_bytes
            .checked_add(bytes.len() as u64)
            .ok_or_else(|| {
                IngotError::ContractValidation("PLE written byte count overflow".to_string())
            })?;
        if next_written > self.expected_bytes {
            return Err(IngotError::ContractValidation(format!(
                "PLE write_chunk overflow: {next_written} > expected {} bytes",
                self.expected_bytes
            )));
        }
        let offset = self.data_offset.checked_add(self.written_bytes).ok_or_else(|| {
            IngotError::ContractValidation("PLE file offset overflow".to_string())
        })?;
        self.file.pwrite_exact(offset, bytes)?;
        self.hasher.update(bytes);
        self.written_bytes = next_written;
        Ok(())
    }

    /// Finalize tail 16 KiB padding, write the committed [`PleHeader`] page, and `sync_data()`.
    pub fn finish(self) -> Result<PleHeader, IngotError> {
        if self.written_bytes != self.expected_bytes {
            return Err(IngotError::ContractValidation(format!(
                "PLE shard incomplete: wrote {} bytes != expected {} bytes",
                self.written_bytes, self.expected_bytes
            )));
        }
        let rem = (self.written_bytes % (PLE_ALIGNMENT_BYTES as u64)) as usize;
        if rem > 0 {
            let pad_len = PLE_ALIGNMENT_BYTES - rem;
            let zeros = vec![0u8; pad_len];
            self.file
                .pwrite_exact(self.data_offset + self.written_bytes, &zeros)?;
        }
        let digest: [u8; 32] = self.hasher.finalize().into();
        let header = PleHeader {
            version: PLE_FORMAT_VERSION,
            rows: self.rows,
            row_bytes: self.row_bytes,
            data_offset: self.data_offset,
            sha256: digest,
        };
        let header_page = header.encode_page();
        self.file.pwrite_exact(0, &header_page)?;
        self.file.sync_data()?;
        Ok(header)
    }
}

/// Write a 16 KiB-aligned `SUPLE001` `.ple` sidecar shard using `DirectFile` (`F_NOCACHE`) with SHA-256.
pub fn write_ple_shard(
    path: impl AsRef<Path>,
    rows: u64,
    row_bytes: usize,
    payload: &[u8],
) -> Result<PleHeader, IngotError> {
    let expected = (rows as usize)
        .checked_mul(row_bytes)
        .ok_or_else(|| IngotError::ContractValidation("PLE shard size overflow".to_string()))?;
    if payload.len() != expected {
        return Err(IngotError::ContractValidation(format!(
            "PLE payload length {} != rows({rows}) * row_bytes({row_bytes}) = {expected}",
            payload.len()
        )));
    }
    let mut writer = PleShardWriter::create(path, rows, row_bytes as u64)?;
    writer.write_chunk(payload)?;
    writer.finish()
}

// ============================================================================
// SUPLE002 (v2 Bit-Exact Lossless Compressed Container)
// ============================================================================

/// Metadata header encoded in the first 128 bytes of a 16 KiB-aligned `SUPLE002` `.ple` shard.
///
/// Binary layout (little-endian):
/// - `0..8`:   `magic` (`b"SUPLE002"`)
/// - `8..12`:  `version` (`2`)
/// - `12..16`: `codec_id` (`Suple002Codec as u32`, `0..=8`)
/// - `16..24`: `num_rows` (`u64`, `> 0`)
/// - `24..28`: `row_elems` (`u32`, `> 0`)
/// - `28..32`: `rows_per_block` (`u32`, `>= 1`)
/// - `32..40`: `row_bytes` (`u64`, `> 0`)
/// - `40..48`: `num_blocks` (`u64`, `== ceil(num_rows / rows_per_block)`)
/// - `48..56`: `lut_offset` (`u64`, 16-byte aligned; `0` iff `lut_bytes == 0`)
/// - `56..64`: `lut_bytes` (`u64`, `== codec.lut_bytes()`)
/// - `64..72`: `offsets_offset` (`u64`, 16-byte aligned)
/// - `72..80`: `data_offset` (`u64`, 16 KiB aligned)
/// - `80..88`: `payload_bytes` (`u64`, `== block_offsets[num_blocks]`)
/// - `88..92`: `flags` (`u32`, must be `0`)
/// - `92..96`: `max_block_bytes` (`u32`, `> 0`)
/// - `96..128`: `sha256` (`[u8; 32]`, `SHA256(lut || payload || offsets_le)`)
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Suple002Header {
    pub version: u32,
    pub codec: Suple002Codec,
    pub num_rows: u64,
    pub row_elems: u32,
    pub rows_per_block: u32,
    pub row_bytes: u64,
    pub num_blocks: u64,
    pub lut_offset: u64,
    pub lut_bytes: u64,
    pub offsets_offset: u64,
    pub data_offset: u64,
    pub payload_bytes: u64,
    pub flags: u32,
    pub max_block_bytes: u32,
    pub sha256: [u8; 32],
}

impl Suple002Header {
    /// Logical elements per compressed block (`rows_per_block * row_elems`).
    #[inline]
    pub fn block_elems(&self) -> u32 {
        self.rows_per_block * self.row_elems
    }

    /// Uncompressed bytes per full compressed block (`rows_per_block * row_bytes`).
    #[inline]
    pub fn block_uncompressed_bytes(&self) -> usize {
        (self.rows_per_block as usize) * (self.row_bytes as usize)
    }

    /// Total logical uncompressed payload bytes (`num_rows * row_bytes`).
    #[inline]
    pub fn uncompressed_bytes(&self) -> Option<u64> {
        self.num_rows.checked_mul(self.row_bytes)
    }

    /// Byte length of the `[u64; num_blocks + 1]` offset table.
    #[inline]
    pub fn offsets_table_bytes(&self) -> Option<u64> {
        self.num_blocks.checked_add(1)?.checked_mul(8)
    }

    /// Encode header into a zero-padded 16 KiB header page.
    pub fn encode_page(&self) -> Vec<u8> {
        let mut page = vec![0u8; PLE_ALIGNMENT_BYTES];
        page[0..8].copy_from_slice(SUPLE002_MAGIC);
        page[8..12].copy_from_slice(&self.version.to_le_bytes());
        page[12..16].copy_from_slice(&(self.codec as u32).to_le_bytes());
        page[16..24].copy_from_slice(&self.num_rows.to_le_bytes());
        page[24..28].copy_from_slice(&self.row_elems.to_le_bytes());
        page[28..32].copy_from_slice(&self.rows_per_block.to_le_bytes());
        page[32..40].copy_from_slice(&self.row_bytes.to_le_bytes());
        page[40..48].copy_from_slice(&self.num_blocks.to_le_bytes());
        page[48..56].copy_from_slice(&self.lut_offset.to_le_bytes());
        page[56..64].copy_from_slice(&self.lut_bytes.to_le_bytes());
        page[64..72].copy_from_slice(&self.offsets_offset.to_le_bytes());
        page[72..80].copy_from_slice(&self.data_offset.to_le_bytes());
        page[80..88].copy_from_slice(&self.payload_bytes.to_le_bytes());
        page[88..92].copy_from_slice(&self.flags.to_le_bytes());
        page[92..96].copy_from_slice(&self.max_block_bytes.to_le_bytes());
        page[96..128].copy_from_slice(&self.sha256);
        page
    }

    /// Decode and strictly validate a `SUPLE002` header from a 128+ byte slice.
    pub fn decode(raw: &[u8]) -> Result<Self, IngotError> {
        if raw.len() < SUPLE002_HEADER_BYTES {
            return Err(IngotError::ContractValidation(format!(
                "SUPLE002 header truncated ({} < {SUPLE002_HEADER_BYTES} bytes)",
                raw.len()
            )));
        }
        if &raw[0..8] != SUPLE002_MAGIC {
            return Err(IngotError::ContractValidation(
                "invalid SUPLE002 shard magic".to_string(),
            ));
        }
        let version = u32::from_le_bytes(raw[8..12].try_into().unwrap());
        if version != SUPLE002_FORMAT_VERSION {
            return Err(IngotError::ContractValidation(format!(
                "unsupported SUPLE002 version {version} (expected {SUPLE002_FORMAT_VERSION})"
            )));
        }
        let codec_raw = u32::from_le_bytes(raw[12..16].try_into().unwrap());
        let codec = Suple002Codec::from_u32(codec_raw)?;
        let num_rows = u64::from_le_bytes(raw[16..24].try_into().unwrap());
        let row_elems = u32::from_le_bytes(raw[24..28].try_into().unwrap());
        let rows_per_block = u32::from_le_bytes(raw[28..32].try_into().unwrap());
        let row_bytes = u64::from_le_bytes(raw[32..40].try_into().unwrap());
        let num_blocks = u64::from_le_bytes(raw[40..48].try_into().unwrap());
        let lut_offset = u64::from_le_bytes(raw[48..56].try_into().unwrap());
        let lut_bytes = u64::from_le_bytes(raw[56..64].try_into().unwrap());
        let offsets_offset = u64::from_le_bytes(raw[64..72].try_into().unwrap());
        let data_offset = u64::from_le_bytes(raw[72..80].try_into().unwrap());
        let payload_bytes = u64::from_le_bytes(raw[80..88].try_into().unwrap());
        let flags = u32::from_le_bytes(raw[88..92].try_into().unwrap());
        let max_block_bytes = u32::from_le_bytes(raw[92..96].try_into().unwrap());
        let mut sha256 = [0u8; 32];
        sha256.copy_from_slice(&raw[96..128]);

        let hdr = Self {
            version,
            codec,
            num_rows,
            row_elems,
            rows_per_block,
            row_bytes,
            num_blocks,
            lut_offset,
            lut_bytes,
            offsets_offset,
            data_offset,
            payload_bytes,
            flags,
            max_block_bytes,
            sha256,
        };
        hdr.validate_invariants()?;
        Ok(hdr)
    }

    /// Validate all structural invariants fail-closed (bounds, alignment, overflow, codec rules).
    pub fn validate_invariants(&self) -> Result<(), IngotError> {
        if self.version != SUPLE002_FORMAT_VERSION {
            return Err(IngotError::ContractValidation(format!(
                "unsupported SUPLE002 version {}",
                self.version
            )));
        }
        if self.flags != 0 {
            return Err(IngotError::ContractValidation(format!(
                "unsupported SUPLE002 header flags 0x{:08x} (expected 0)",
                self.flags
            )));
        }
        if self.num_rows == 0 || self.row_elems == 0 || self.rows_per_block == 0 || self.row_bytes == 0
        {
            return Err(IngotError::ContractValidation(
                "SUPLE002 num_rows, row_elems, rows_per_block, and row_bytes must all be > 0"
                    .to_string(),
            ));
        }
        let block_elems = self.rows_per_block.checked_mul(self.row_elems).ok_or_else(|| {
            IngotError::ContractValidation(
                "SUPLE002 block_elems (rows_per_block * row_elems) overflow".to_string(),
            )
        })?;
        if block_elems == 0 {
            return Err(IngotError::ContractValidation(
                "SUPLE002 block_elems must be > 0".to_string(),
            ));
        }
        if let Some(eb) = self.codec.elem_bytes() {
            let expected_row_bytes = u64::from(self.row_elems)
                .checked_mul(u64::from(eb))
                .ok_or_else(|| {
                    IngotError::ContractValidation("SUPLE002 row_bytes overflow".to_string())
                })?;
            if self.row_bytes != expected_row_bytes {
                return Err(IngotError::ContractValidation(format!(
                    "SUPLE002 {} row_bytes {} != row_elems({}) * {eb} ({expected_row_bytes})",
                    self.codec.as_str(),
                    self.row_bytes,
                    self.row_elems
                )));
            }
        }
        let block_uncomp = u64::from(self.rows_per_block)
            .checked_mul(self.row_bytes)
            .ok_or_else(|| {
                IngotError::ContractValidation(
                    "SUPLE002 block uncompressed byte size overflow".to_string(),
                )
            })?;
        if usize::try_from(block_uncomp).is_err() {
            return Err(IngotError::ContractValidation(
                "SUPLE002 block uncompressed byte size exceeds host usize".to_string(),
            ));
        }
        if self.num_rows.checked_mul(self.row_bytes).is_none() {
            return Err(IngotError::ContractValidation(
                "SUPLE002 total uncompressed byte size overflow".to_string(),
            ));
        }

        let expected_blocks = self.num_rows.div_ceil(u64::from(self.rows_per_block));
        if self.num_blocks != expected_blocks {
            return Err(IngotError::ContractValidation(format!(
                "SUPLE002 num_blocks {} != ceil({} / {}) = {expected_blocks}",
                self.num_blocks, self.num_rows, self.rows_per_block
            )));
        }

        let expected_lut = self.codec.lut_bytes();
        if self.lut_bytes != expected_lut {
            return Err(IngotError::ContractValidation(format!(
                "SUPLE002 {} lut_bytes {} != expected {expected_lut}",
                self.codec.as_str(),
                self.lut_bytes
            )));
        }
        if self.lut_bytes == 0 {
            if self.lut_offset != 0 {
                return Err(IngotError::ContractValidation(format!(
                    "SUPLE002 lut_offset {} must be 0 when lut_bytes == 0",
                    self.lut_offset
                )));
            }
        } else {
            if self.lut_offset < PLE_ALIGNMENT_BYTES as u64
                || self.lut_offset % SUPLE002_META_ALIGN_BYTES != 0
            {
                return Err(IngotError::ContractValidation(format!(
                    "SUPLE002 lut_offset {} must be >= {PLE_ALIGNMENT_BYTES} and {SUPLE002_META_ALIGN_BYTES}-byte aligned",
                    self.lut_offset
                )));
            }
            let lut_end = self.lut_offset.checked_add(self.lut_bytes).ok_or_else(|| {
                IngotError::ContractValidation("SUPLE002 lut_offset + lut_bytes overflow".to_string())
            })?;
            if lut_end > self.offsets_offset {
                return Err(IngotError::ContractValidation(format!(
                    "SUPLE002 LUT span [{}, {lut_end}) overlaps offsets_offset {}",
                    self.lut_offset, self.offsets_offset
                )));
            }
        }

        if self.offsets_offset < PLE_ALIGNMENT_BYTES as u64
            || self.offsets_offset % SUPLE002_META_ALIGN_BYTES != 0
        {
            return Err(IngotError::ContractValidation(format!(
                "SUPLE002 offsets_offset {} must be >= {PLE_ALIGNMENT_BYTES} and {SUPLE002_META_ALIGN_BYTES}-byte aligned",
                self.offsets_offset
            )));
        }
        let offsets_bytes = self.offsets_table_bytes().ok_or_else(|| {
            IngotError::ContractValidation("SUPLE002 offsets table size overflow".to_string())
        })?;
        if offsets_bytes > MAX_SUPLE002_OFFSETS_BYTES {
            return Err(IngotError::ContractValidation(format!(
                "SUPLE002 offsets table {offsets_bytes} B exceeds safety cap {MAX_SUPLE002_OFFSETS_BYTES} B"
            )));
        }
        let offsets_end = self
            .offsets_offset
            .checked_add(offsets_bytes)
            .ok_or_else(|| {
                IngotError::ContractValidation("SUPLE002 offsets end offset overflow".to_string())
            })?;

        if self.data_offset < PLE_ALIGNMENT_BYTES as u64
            || (self.data_offset as usize) % PLE_ALIGNMENT_BYTES != 0
        {
            return Err(IngotError::ContractValidation(format!(
                "SUPLE002 data_offset {} is not {PLE_ALIGNMENT_BYTES}-byte aligned",
                self.data_offset
            )));
        }
        if offsets_end > self.data_offset {
            return Err(IngotError::ContractValidation(format!(
                "SUPLE002 offsets span [{}, {offsets_end}) overlaps data_offset {}",
                self.offsets_offset, self.data_offset
            )));
        }
        if self.payload_bytes == 0 {
            return Err(IngotError::ContractValidation(
                "SUPLE002 payload_bytes must be > 0".to_string(),
            ));
        }
        if self.max_block_bytes == 0 || self.max_block_bytes > MAX_SUPLE002_BLOCK_BYTES {
            return Err(IngotError::ContractValidation(format!(
                "SUPLE002 max_block_bytes {} out of valid range 1..={MAX_SUPLE002_BLOCK_BYTES}",
                self.max_block_bytes
            )));
        }
        Ok(())
    }

    /// Validate all header spans against an opened file length.
    pub fn validate_file_bounds(&self, file_len: u64) -> Result<(), IngotError> {
        self.validate_invariants()?;
        let guard = if self.codec.is_compressed() {
            SUPLE002_GUARD_BYTES as u64
        } else {
            0
        };
        let required_end = self
            .data_offset
            .checked_add(self.payload_bytes)
            .and_then(|v| v.checked_add(guard))
            .ok_or_else(|| {
                IngotError::ContractValidation("SUPLE002 payload end offset overflow".to_string())
            })?;
        if required_end > file_len {
            return Err(IngotError::ContractValidation(format!(
                "SUPLE002 payload span [{}, {required_end}) exceeds file length {file_len}",
                self.data_offset
            )));
        }
        Ok(())
    }
}

/// Validated in-memory metadata for an open `SUPLE002` table (header + LUT + block offsets).
#[derive(Debug, Clone)]
pub struct Suple002TableMeta {
    pub header: Suple002Header,
    pub lut_raw: Vec<u8>,
    pub lut: Suple002Lut,
    pub block_offsets: Vec<u64>,
}

impl Suple002TableMeta {
    /// Load and fail-closed validate LUT and `[u64; num_blocks + 1]` block offsets from `file`.
    pub fn read_from_file(
        file: &DirectFile,
        file_len: u64,
        header: Suple002Header,
    ) -> Result<Self, IngotError> {
        header.validate_file_bounds(file_len)?;

        let mut lut_raw = vec![0u8; header.lut_bytes as usize];
        if !lut_raw.is_empty() {
            file.pread_exact(header.lut_offset, &mut lut_raw)?;
        }
        let lut = Suple002Lut::from_bytes(header.codec, &lut_raw)?;

        let offsets_bytes = header.offsets_table_bytes().unwrap() as usize;
        let mut offsets_raw = vec![0u8; offsets_bytes];
        file.pread_exact(header.offsets_offset, &mut offsets_raw)?;

        let num_entries = (header.num_blocks as usize) + 1;
        let mut block_offsets = Vec::with_capacity(num_entries);
        for chunk in offsets_raw.chunks_exact(8) {
            block_offsets.push(u64::from_le_bytes(chunk.try_into().unwrap()));
        }

        validate_suple002_block_offsets(&header, &block_offsets)?;
        Ok(Self {
            header,
            lut_raw,
            lut,
            block_offsets,
        })
    }

    /// Exact heap bytes occupied by this table's resident metadata (LUT + block offsets).
    #[inline]
    pub fn metadata_ram_bytes(&self) -> usize {
        let lut_parsed = match &self.lut {
            Suple002Lut::None => 0,
            Suple002Lut::TansU32(v) | Suple002Lut::Bf16PairHuffU32(v) => v.len() * 4,
            Suple002Lut::Fp8PairHuffU16(v) => v.len() * 2,
        };
        self.lut_raw
            .len()
            .saturating_add(lut_parsed)
            .saturating_add(self.block_offsets.len().saturating_mul(8))
    }

    /// Resolve logical `row_id` into `(block_id, local_row_in_block)`.
    #[inline]
    pub fn resolve_row(&self, row_id: u64) -> Result<(u64, usize), IngotError> {
        if row_id >= self.header.num_rows {
            return Err(IngotError::ContractValidation(format!(
                "SUPLE002 row_id {row_id} out of bounds (num_rows={})",
                self.header.num_rows
            )));
        }
        let rpb = u64::from(self.header.rows_per_block);
        Ok((row_id / rpb, (row_id % rpb) as usize))
    }

    /// Return `(absolute_file_offset, compressed_byte_len)` for `block_id`.
    #[inline]
    pub fn block_file_span(&self, block_id: u64) -> Result<(u64, usize), IngotError> {
        if block_id >= self.header.num_blocks {
            return Err(IngotError::ContractValidation(format!(
                "SUPLE002 block_id {block_id} out of bounds (num_blocks={})",
                self.header.num_blocks
            )));
        }
        let bi = block_id as usize;
        let rel_start = self.block_offsets[bi];
        let rel_end = self.block_offsets[bi + 1];
        let len = (rel_end - rel_start) as usize;
        let abs_off = self.header.data_offset.checked_add(rel_start).ok_or_else(|| {
            IngotError::ContractValidation("SUPLE002 block absolute offset overflow".to_string())
        })?;
        Ok((abs_off, len))
    }

    /// Decode compressed block bytes into `block_dst` (`block_uncompressed_bytes`).
    #[inline]
    pub fn decode_block(&self, compressed: &[u8], block_dst: &mut [u8]) -> Result<(), IngotError> {
        decode_suple002_block(
            self.header.codec,
            &self.lut,
            self.header.block_elems(),
            compressed,
            block_dst,
        )
    }
}

/// Fail-closed validation of `[u64; num_blocks + 1]` block byte offsets against `header`.
pub fn validate_suple002_block_offsets(
    header: &Suple002Header,
    offsets: &[u64],
) -> Result<(), IngotError> {
    let expected_len = (header.num_blocks as usize) + 1;
    if offsets.len() != expected_len {
        return Err(IngotError::ContractValidation(format!(
            "SUPLE002 block_offsets len {} != num_blocks + 1 ({expected_len})",
            offsets.len()
        )));
    }
    if offsets[0] != 0 {
        return Err(IngotError::ContractValidation(format!(
            "SUPLE002 block_offsets[0] must be 0 (got {})",
            offsets[0]
        )));
    }
    let block_elems = header.block_elems();
    let block_uncomp = u64::from(header.rows_per_block) * header.row_bytes;
    let min_blk = header.codec.min_block_bytes(block_elems, block_uncomp);
    let max_blk = u64::from(header.max_block_bytes);
    let align = u64::from(header.codec.block_align());

    for b in 0..(header.num_blocks as usize) {
        let start = offsets[b];
        let end = offsets[b + 1];
        if start % align != 0 {
            return Err(IngotError::ContractValidation(format!(
                "SUPLE002 block_offsets[{b}]={start} is not {align}-byte aligned for {}",
                header.codec.as_str()
            )));
        }
        if end < start {
            return Err(IngotError::ContractValidation(format!(
                "SUPLE002 block_offsets non-monotonic at block {b}: {end} < {start}"
            )));
        }
        let len = end - start;
        if len < min_blk {
            return Err(IngotError::ContractValidation(format!(
                "SUPLE002 block {b} length {len} < minimum {min_blk} B for {}",
                header.codec.as_str()
            )));
        }
        if len > max_blk {
            return Err(IngotError::ContractValidation(format!(
                "SUPLE002 block {b} length {len} > declared max_block_bytes {max_blk}"
            )));
        }
        if header.codec == Suple002Codec::Raw && len != block_uncomp {
            return Err(IngotError::ContractValidation(format!(
                "SUPLE002 Raw block {b} length {len} != block_uncompressed_bytes {block_uncomp}"
            )));
        }
    }

    let last = *offsets.last().unwrap();
    if last != header.payload_bytes {
        return Err(IngotError::ContractValidation(format!(
            "SUPLE002 block_offsets[num_blocks]={last} != header payload_bytes {}",
            header.payload_bytes
        )));
    }
    Ok(())
}

/// Stream-verify a `SUPLE002` file's SHA-256 (`SHA256(lut || payload || offsets_le)`).
pub fn verify_suple002_sha256(
    file: &DirectFile,
    meta: &Suple002TableMeta,
) -> Result<(), IngotError> {
    let mut hasher = Sha256::new();
    if !meta.lut_raw.is_empty() {
        hasher.update(&meta.lut_raw);
    }
    let mut remaining = meta.header.payload_bytes;
    let mut off = meta.header.data_offset;
    let mut chunk = vec![0u8; 256 * 1024];
    while remaining > 0 {
        let take = (remaining as usize).min(chunk.len());
        file.pread_exact(off, &mut chunk[..take])?;
        hasher.update(&chunk[..take]);
        off += take as u64;
        remaining -= take as u64;
    }
    for &boff in &meta.block_offsets {
        hasher.update(boff.to_le_bytes());
    }
    let actual: [u8; 32] = hasher.finalize().into();
    if actual != meta.header.sha256 {
        return Err(IngotError::ContractValidation(
            "SUPLE002 SHA-256 checksum mismatch".to_string(),
        ));
    }
    Ok(())
}

#[inline]
fn checked_align_up_u64(v: u64, align: u64) -> Result<u64, IngotError> {
    debug_assert!(align.is_power_of_two());
    let mask = align - 1;
    v.checked_add(mask)
        .map(|s| s & !mask)
        .ok_or_else(|| IngotError::ContractValidation("SUPLE002 u64 alignment overflow".to_string()))
}

/// Compute layout offsets `(lut_offset, offsets_offset, data_offset)` for a `SUPLE002` file.
pub fn compute_suple002_layout(
    codec: Suple002Codec,
    num_blocks: u64,
) -> Result<(u64, u64, u64), IngotError> {
    let lut_bytes = codec.lut_bytes();
    let offsets_bytes = num_blocks
        .checked_add(1)
        .and_then(|n| n.checked_mul(8))
        .ok_or_else(|| {
            IngotError::ContractValidation("SUPLE002 offsets table size overflow".to_string())
        })?;
    if offsets_bytes > MAX_SUPLE002_OFFSETS_BYTES {
        return Err(IngotError::ContractValidation(format!(
            "SUPLE002 offsets table {offsets_bytes} B exceeds safety cap {MAX_SUPLE002_OFFSETS_BYTES} B"
        )));
    }
    let page = PLE_ALIGNMENT_BYTES as u64;
    let (lut_offset, offsets_offset) = if lut_bytes > 0 {
        let lut_off = page;
        let lut_end = lut_off.checked_add(lut_bytes).ok_or_else(|| {
            IngotError::ContractValidation("SUPLE002 lut_end overflow".to_string())
        })?;
        let off_off = checked_align_up_u64(lut_end, SUPLE002_META_ALIGN_BYTES)?;
        (lut_off, off_off)
    } else {
        (0u64, page)
    };
    let offsets_end = offsets_offset.checked_add(offsets_bytes).ok_or_else(|| {
        IngotError::ContractValidation("SUPLE002 offsets_end overflow".to_string())
    })?;
    let data_offset = checked_align_up_u64(offsets_end, page)?;
    Ok((lut_offset, offsets_offset, data_offset))
}

/// Streaming O(1)-RAM block-by-block writer for 16 KiB-aligned `SUPLE002` `.ple` shards.
///
/// Writes directly via `DirectFile` (`F_NOCACHE`), hashes `lut || payload || offsets_le` in a
/// single pass with zero re-reads, appends `SUPLE002_GUARD_BYTES` trailing zeros + 16 KiB tail
/// padding, and commits the finalized header + `sync_data()` on [`Suple002Writer::finish`].
#[derive(Debug)]
pub struct Suple002Writer {
    file: DirectFile,
    codec: Suple002Codec,
    num_rows: u64,
    row_elems: u32,
    rows_per_block: u32,
    row_bytes: u64,
    num_blocks: u64,
    lut_offset: u64,
    offsets_offset: u64,
    data_offset: u64,
    lut_raw: Vec<u8>,
    block_offsets: Vec<u64>,
    payload_written: u64,
    max_block_bytes: u32,
    hasher: Sha256,
}

impl Suple002Writer {
    /// Create a new streaming `SUPLE002` shard writer.
    pub fn create(
        path: impl AsRef<Path>,
        codec: Suple002Codec,
        num_rows: u64,
        row_elems: u32,
        rows_per_block: u32,
        row_bytes: u64,
        lut_raw: &[u8],
    ) -> Result<Self, IngotError> {
        if num_rows == 0 || row_elems == 0 || rows_per_block == 0 || row_bytes == 0 {
            return Err(IngotError::ContractValidation(
                "SUPLE002 writer requires num_rows, row_elems, rows_per_block, row_bytes > 0"
                    .to_string(),
            ));
        }
        let block_elems = rows_per_block.checked_mul(row_elems).ok_or_else(|| {
            IngotError::ContractValidation("SUPLE002 block_elems overflow".to_string())
        })?;
        if block_elems == 0 {
            return Err(IngotError::ContractValidation(
                "SUPLE002 block_elems must be > 0".to_string(),
            ));
        }
        if let Some(eb) = codec.elem_bytes() {
            let expected_rb = u64::from(row_elems)
                .checked_mul(u64::from(eb))
                .ok_or_else(|| {
                    IngotError::ContractValidation("SUPLE002 row_bytes overflow".to_string())
                })?;
            if row_bytes != expected_rb {
                return Err(IngotError::ContractValidation(format!(
                    "SUPLE002 {} row_bytes {row_bytes} != expected {expected_rb}",
                    codec.as_str()
                )));
            }
        }
        // Fail-closed validate LUT bytes before creating the file.
        let _ = Suple002Lut::from_bytes(codec, lut_raw)?;

        let num_blocks = num_rows.div_ceil(u64::from(rows_per_block));
        let (lut_offset, offsets_offset, data_offset) =
            compute_suple002_layout(codec, num_blocks)?;

        let path_ref = path.as_ref();
        if let Some(parent) = path_ref.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|e| IngotError::io("create ple dir", e))?;
            }
        }
        let file = DirectFile::create_readwrite(path_ref)?;
        // Reserve header + metadata area upfront so block writes stream sequentially at data_offset.
        let zeros = vec![0u8; PLE_ALIGNMENT_BYTES];
        let mut cursor = 0u64;
        while cursor < data_offset {
            let take = ((data_offset - cursor) as usize).min(zeros.len());
            file.pwrite_exact(cursor, &zeros[..take])?;
            cursor += take as u64;
        }
        if !lut_raw.is_empty() {
            file.pwrite_exact(lut_offset, lut_raw)?;
        }

        let mut hasher = Sha256::new();
        if !lut_raw.is_empty() {
            hasher.update(lut_raw);
        }

        let mut block_offsets = Vec::with_capacity((num_blocks as usize) + 1);
        block_offsets.push(0u64);

        Ok(Self {
            file,
            codec,
            num_rows,
            row_elems,
            rows_per_block,
            row_bytes,
            num_blocks,
            lut_offset,
            offsets_offset,
            data_offset,
            lut_raw: lut_raw.to_vec(),
            block_offsets,
            payload_written: 0,
            max_block_bytes: 0,
            hasher,
        })
    }

    #[inline]
    pub fn blocks_written(&self) -> u64 {
        (self.block_offsets.len() as u64).saturating_sub(1)
    }

    #[inline]
    pub fn num_blocks(&self) -> u64 {
        self.num_blocks
    }

    #[inline]
    pub fn payload_bytes_written(&self) -> u64 {
        self.payload_written
    }

    /// Append one encoded block (automatically zero-padding to `codec.block_align()`).
    pub fn write_block(&mut self, block_bytes: &[u8]) -> Result<(), IngotError> {
        if self.blocks_written() >= self.num_blocks {
            return Err(IngotError::ContractValidation(format!(
                "SUPLE002 write_block overflow: already wrote {} blocks",
                self.num_blocks
            )));
        }
        let block_elems = self.rows_per_block * self.row_elems;
        let block_uncomp = u64::from(self.rows_per_block) * self.row_bytes;
        let min_blk = self.codec.min_block_bytes(block_elems, block_uncomp);
        if (block_bytes.len() as u64) < min_blk {
            return Err(IngotError::ContractValidation(format!(
                "SUPLE002 block length {} < minimum {min_blk} B for {}",
                block_bytes.len(),
                self.codec.as_str()
            )));
        }
        if self.codec == Suple002Codec::Raw && (block_bytes.len() as u64) != block_uncomp {
            return Err(IngotError::ContractValidation(format!(
                "SUPLE002 Raw block length {} != expected {block_uncomp}",
                block_bytes.len()
            )));
        }
        let align = self.codec.block_align() as usize;
        let aligned_len = align_up(block_bytes.len(), align);
        if aligned_len > MAX_SUPLE002_BLOCK_BYTES as usize {
            return Err(IngotError::ContractValidation(format!(
                "SUPLE002 block aligned length {aligned_len} > cap {MAX_SUPLE002_BLOCK_BYTES}"
            )));
        }
        let file_off = self
            .data_offset
            .checked_add(self.payload_written)
            .ok_or_else(|| {
                IngotError::ContractValidation("SUPLE002 payload offset overflow".to_string())
            })?;
        self.file.pwrite_exact(file_off, block_bytes)?;
        self.hasher.update(block_bytes);
        let pad_len = aligned_len - block_bytes.len();
        if pad_len > 0 {
            let pad = [0u8; 8];
            self.file
                .pwrite_exact(file_off + (block_bytes.len() as u64), &pad[..pad_len])?;
            self.hasher.update(&pad[..pad_len]);
        }
        self.payload_written = self
            .payload_written
            .checked_add(aligned_len as u64)
            .ok_or_else(|| {
                IngotError::ContractValidation("SUPLE002 payload byte count overflow".to_string())
            })?;
        self.max_block_bytes = self.max_block_bytes.max(aligned_len as u32);
        self.block_offsets.push(self.payload_written);
        Ok(())
    }

    /// Finalize guard + 16 KiB tail padding, write the offsets table and 16 KiB header page,
    /// and `sync_data()`.
    pub fn finish(mut self) -> Result<Suple002Header, IngotError> {
        if self.blocks_written() != self.num_blocks {
            return Err(IngotError::ContractValidation(format!(
                "SUPLE002 shard incomplete: wrote {} blocks != expected {}",
                self.blocks_written(),
                self.num_blocks
            )));
        }
        let guard = if self.codec.is_compressed() {
            SUPLE002_GUARD_BYTES as u64
        } else {
            0
        };
        let payload_end = self
            .data_offset
            .checked_add(self.payload_written)
            .ok_or_else(|| {
                IngotError::ContractValidation("SUPLE002 payload_end overflow".to_string())
            })?;
        let end_with_guard = payload_end.checked_add(guard).ok_or_else(|| {
            IngotError::ContractValidation("SUPLE002 end_with_guard overflow".to_string())
        })?;
        let aligned_file_end = checked_align_up_u64(end_with_guard, PLE_ALIGNMENT_BYTES as u64)?;
        let tail_pad = usize::try_from(aligned_file_end - payload_end).map_err(|_| {
            IngotError::ContractValidation("SUPLE002 tail_pad overflow".to_string())
        })?;
        if tail_pad > 0 {
            let zeros = vec![0u8; tail_pad];
            self.file.pwrite_exact(payload_end, &zeros)?;
        }

        let mut offsets_raw = Vec::with_capacity(self.block_offsets.len() * 8);
        for &off in &self.block_offsets {
            let le = off.to_le_bytes();
            offsets_raw.extend_from_slice(&le);
            self.hasher.update(le);
        }
        self.file.pwrite_exact(self.offsets_offset, &offsets_raw)?;

        let digest: [u8; 32] = self.hasher.finalize().into();
        let header = Suple002Header {
            version: SUPLE002_FORMAT_VERSION,
            codec: self.codec,
            num_rows: self.num_rows,
            row_elems: self.row_elems,
            rows_per_block: self.rows_per_block,
            row_bytes: self.row_bytes,
            num_blocks: self.num_blocks,
            lut_offset: self.lut_offset,
            lut_bytes: self.lut_raw.len() as u64,
            offsets_offset: self.offsets_offset,
            data_offset: self.data_offset,
            payload_bytes: self.payload_written,
            flags: 0,
            max_block_bytes: self.max_block_bytes,
            sha256: digest,
        };
        header.validate_invariants()?;
        let header_page = header.encode_page();
        self.file.pwrite_exact(0, &header_page)?;
        self.file.sync_data()?;
        Ok(header)
    }
}

/// Write a `SUPLE002` `.ple` shard from pre-encoded LUT + block offsets + payload slab
/// (e.g. directly emitted by `grain::ple_lossless`), validating all invariants fail-closed.
#[allow(clippy::too_many_arguments)]
pub fn write_suple002_from_encoded(
    path: impl AsRef<Path>,
    codec: Suple002Codec,
    num_rows: u64,
    row_elems: u32,
    rows_per_block: u32,
    row_bytes: u64,
    lut_raw: &[u8],
    block_offsets: &[u64],
    payload: &[u8],
) -> Result<Suple002Header, IngotError> {
    if num_rows == 0 || row_elems == 0 || rows_per_block == 0 || row_bytes == 0 {
        return Err(IngotError::ContractValidation(
            "SUPLE002 write requires num_rows, row_elems, rows_per_block, row_bytes > 0".to_string(),
        ));
    }
    let num_blocks = num_rows.div_ceil(u64::from(rows_per_block));
    if block_offsets.len() != (num_blocks as usize) + 1 {
        return Err(IngotError::ContractValidation(format!(
            "SUPLE002 block_offsets len {} != num_blocks + 1 ({})",
            block_offsets.len(),
            num_blocks + 1
        )));
    }
    if block_offsets[0] != 0 {
        return Err(IngotError::ContractValidation(format!(
            "SUPLE002 block_offsets[0] must be 0 (got {})",
            block_offsets[0]
        )));
    }
    let payload_bytes = *block_offsets.last().unwrap();
    if payload_bytes > payload.len() as u64 {
        return Err(IngotError::ContractValidation(format!(
            "SUPLE002 block_offsets[num_blocks]={payload_bytes} > payload length {}",
            payload.len()
        )));
    }
    let mut max_blk = 0u64;
    for w in block_offsets.windows(2) {
        if w[1] < w[0] {
            return Err(IngotError::ContractValidation(format!(
                "SUPLE002 non-monotonic block_offsets ({} < {})",
                w[1], w[0]
            )));
        }
        max_blk = max_blk.max(w[1] - w[0]);
    }
    let max_block_bytes = u32::try_from(max_blk).map_err(|_| {
        IngotError::ContractValidation("SUPLE002 max_block_bytes exceeds u32::MAX".to_string())
    })?;

    let _ = Suple002Lut::from_bytes(codec, lut_raw)?;
    let (lut_offset, offsets_offset, data_offset) = compute_suple002_layout(codec, num_blocks)?;

    let active_payload = &payload[..payload_bytes as usize];
    let mut hasher = Sha256::new();
    if !lut_raw.is_empty() {
        hasher.update(lut_raw);
    }
    hasher.update(active_payload);
    let mut offsets_raw = Vec::with_capacity(block_offsets.len() * 8);
    for &off in block_offsets {
        let le = off.to_le_bytes();
        offsets_raw.extend_from_slice(&le);
        hasher.update(le);
    }
    let digest: [u8; 32] = hasher.finalize().into();

    let header = Suple002Header {
        version: SUPLE002_FORMAT_VERSION,
        codec,
        num_rows,
        row_elems,
        rows_per_block,
        row_bytes,
        num_blocks,
        lut_offset,
        lut_bytes: lut_raw.len() as u64,
        offsets_offset,
        data_offset,
        payload_bytes,
        flags: 0,
        max_block_bytes,
        sha256: digest,
    };
    header.validate_invariants()?;
    validate_suple002_block_offsets(&header, block_offsets)?;

    let path_ref = path.as_ref();
    if let Some(parent) = path_ref.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| IngotError::io("create ple dir", e))?;
        }
    }
    let file = DirectFile::create_readwrite(path_ref)?;

    let header_page = header.encode_page();
    file.pwrite_exact(0, &header_page)?;
    // Zero-fill any padding between metadata sections up to data_offset.
    let zeros = vec![0u8; PLE_ALIGNMENT_BYTES];
    let mut cursor = PLE_ALIGNMENT_BYTES as u64;
    while cursor < data_offset {
        let take = ((data_offset - cursor) as usize).min(zeros.len());
        file.pwrite_exact(cursor, &zeros[..take])?;
        cursor += take as u64;
    }
    if !lut_raw.is_empty() {
        file.pwrite_exact(lut_offset, lut_raw)?;
    }
    file.pwrite_exact(offsets_offset, &offsets_raw)?;
    file.pwrite_exact(data_offset, active_payload)?;

    let guard = if codec.is_compressed() {
        SUPLE002_GUARD_BYTES as u64
    } else {
        0
    };
    let payload_end = data_offset.checked_add(payload_bytes).ok_or_else(|| {
        IngotError::ContractValidation("SUPLE002 payload_end overflow".to_string())
    })?;
    let end_with_guard = payload_end.checked_add(guard).ok_or_else(|| {
        IngotError::ContractValidation("SUPLE002 end_with_guard overflow".to_string())
    })?;
    let aligned_end = checked_align_up_u64(end_with_guard, PLE_ALIGNMENT_BYTES as u64)?;
    let tail_pad = usize::try_from(aligned_end - payload_end).map_err(|_| {
        IngotError::ContractValidation("SUPLE002 tail_pad overflow".to_string())
    })?;
    if tail_pad > 0 {
        let pad_buf = vec![0u8; tail_pad];
        file.pwrite_exact(payload_end, &pad_buf)?;
    }
    file.sync_data()?;
    Ok(header)
}

/// Encode raw logical rows (`num_rows * row_bytes`) using `codec` (packing `rows_per_block` rows
/// per compressed block, zero-padding any partial trailing block) and write a `SUPLE002` `.ple` shard.
pub fn write_suple002_compressed(
    path: impl AsRef<Path>,
    codec: Suple002Codec,
    num_rows: u64,
    row_elems: u32,
    rows_per_block: u32,
    row_bytes: usize,
    raw_rows: &[u8],
) -> Result<Suple002Header, IngotError> {
    if num_rows == 0 || row_elems == 0 || rows_per_block == 0 || row_bytes == 0 {
        return Err(IngotError::ContractValidation(
            "SUPLE002 compress requires num_rows, row_elems, rows_per_block, row_bytes > 0"
                .to_string(),
        ));
    }
    let expected_raw = (num_rows as usize)
        .checked_mul(row_bytes)
        .ok_or_else(|| IngotError::ContractValidation("SUPLE002 raw size overflow".to_string()))?;
    if raw_rows.len() != expected_raw {
        return Err(IngotError::ContractValidation(format!(
            "SUPLE002 raw_rows len {} != expected {expected_raw}",
            raw_rows.len()
        )));
    }
    let num_blocks = num_rows.div_ceil(u64::from(rows_per_block));
    let block_elems = rows_per_block.checked_mul(row_elems).ok_or_else(|| {
        IngotError::ContractValidation("SUPLE002 block_elems overflow".to_string())
    })?;
    let block_uncomp = (rows_per_block as usize)
        .checked_mul(row_bytes)
        .ok_or_else(|| {
            IngotError::ContractValidation("SUPLE002 block_uncompressed_bytes overflow".to_string())
        })?;
    let padded_len = (num_blocks as usize)
        .checked_mul(block_uncomp)
        .ok_or_else(|| {
            IngotError::ContractValidation("SUPLE002 padded block size overflow".to_string())
        })?;

    let encoded = if padded_len == raw_rows.len() {
        encode_suple002_blocks(codec, num_blocks, block_elems, block_uncomp, raw_rows)?
    } else {
        let mut padded = vec![0u8; padded_len];
        padded[..raw_rows.len()].copy_from_slice(raw_rows);
        encode_suple002_blocks(codec, num_blocks, block_elems, block_uncomp, &padded)?
    };

    write_suple002_from_encoded(
        path,
        codec,
        num_rows,
        row_elems,
        rows_per_block,
        row_bytes as u64,
        &encoded.lut_bytes,
        &encoded.block_offsets,
        &encoded.payload,
    )
}

// ============================================================================
// Unified PleFile Reader (Supports BOTH SUPLE001 and SUPLE002 Transparently)
// ============================================================================

/// Decoded header for any supported `.ple` shard (`SUPLE001` or `SUPLE002`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PleFileHeader {
    V1(PleHeader),
    V2(Suple002Header),
}

impl PleFileHeader {
    /// Decode either a `SUPLE001` or `SUPLE002` header from a header buffer.
    pub fn decode(raw: &[u8]) -> Result<Self, IngotError> {
        if raw.len() < 8 {
            return Err(IngotError::ContractValidation(
                "PLE header truncated (< 8 bytes)".to_string(),
            ));
        }
        match &raw[0..8] {
            b"SUPLE001" => Ok(Self::V1(PleHeader::decode(raw)?)),
            b"SUPLE002" => Ok(Self::V2(Suple002Header::decode(raw)?)),
            _ => Err(IngotError::ContractValidation(
                "invalid PLE shard magic (expected SUPLE001 or SUPLE002)".to_string(),
            )),
        }
    }

    #[inline]
    pub fn rows(&self) -> u64 {
        match self {
            Self::V1(h) => h.rows,
            Self::V2(h) => h.num_rows,
        }
    }

    #[inline]
    pub fn row_bytes(&self) -> u64 {
        match self {
            Self::V1(h) => h.row_bytes,
            Self::V2(h) => h.row_bytes,
        }
    }

    #[inline]
    pub fn sha256(&self) -> [u8; 32] {
        match self {
            Self::V1(h) => h.sha256,
            Self::V2(h) => h.sha256,
        }
    }
}

#[derive(Debug)]
enum PleFileInner {
    V1(PleHeader),
    V2(Suple002TableMeta),
}

/// Unified `F_NOCACHE` `.ple` reader supporting both `SUPLE001` (uncompressed) and
/// `SUPLE002` (lossless compressed) shards with fail-closed validation.
#[derive(Debug)]
pub struct PleFile {
    file: DirectFile,
    file_len: u64,
    inner: PleFileInner,
}

impl PleFile {
    /// Open and validate a `SUPLE001` or `SUPLE002` `.ple` shard.
    pub fn open(path: impl AsRef<Path>, verify_checksum: bool) -> Result<Self, IngotError> {
        let file = DirectFile::open_readonly(path.as_ref())?;
        let _ = file.set_readahead(false);
        let file_len = file.len()?;
        if file_len < PLE_ALIGNMENT_BYTES as u64 {
            return Err(IngotError::ContractValidation(format!(
                "PLE shard truncated ({file_len} < {PLE_ALIGNMENT_BYTES} B)"
            )));
        }
        let mut hdr_buf = vec![0u8; PLE_ALIGNMENT_BYTES];
        file.pread_exact(0, &mut hdr_buf)?;
        match PleFileHeader::decode(&hdr_buf)? {
            PleFileHeader::V1(hdr) => {
                let payload_bytes = hdr.rows.checked_mul(hdr.row_bytes).ok_or_else(|| {
                    IngotError::ContractValidation("PLE v1 payload size overflow".to_string())
                })?;
                let req_end = hdr.data_offset.checked_add(payload_bytes).ok_or_else(|| {
                    IngotError::ContractValidation("PLE v1 end offset overflow".to_string())
                })?;
                if req_end > file_len {
                    return Err(IngotError::ContractValidation(format!(
                        "PLE v1 data span [{}, {req_end}) exceeds file length {file_len}",
                        hdr.data_offset
                    )));
                }
                if verify_checksum {
                    let mut hasher = Sha256::new();
                    let mut rem = payload_bytes;
                    let mut off = hdr.data_offset;
                    let mut chunk = vec![0u8; 256 * 1024];
                    while rem > 0 {
                        let take = (rem as usize).min(chunk.len());
                        file.pread_exact(off, &mut chunk[..take])?;
                        hasher.update(&chunk[..take]);
                        off += take as u64;
                        rem -= take as u64;
                    }
                    let actual: [u8; 32] = hasher.finalize().into();
                    if actual != hdr.sha256 {
                        return Err(IngotError::ContractValidation(
                            "PLE v1 SHA-256 checksum mismatch".to_string(),
                        ));
                    }
                }
                Ok(Self {
                    file,
                    file_len,
                    inner: PleFileInner::V1(hdr),
                })
            }
            PleFileHeader::V2(hdr) => {
                let meta = Suple002TableMeta::read_from_file(&file, file_len, hdr)?;
                if verify_checksum {
                    verify_suple002_sha256(&file, &meta)?;
                }
                Ok(Self {
                    file,
                    file_len,
                    inner: PleFileInner::V2(meta),
                })
            }
        }
    }

    #[inline]
    pub fn header(&self) -> PleFileHeader {
        match &self.inner {
            PleFileInner::V1(h) => PleFileHeader::V1(*h),
            PleFileInner::V2(m) => PleFileHeader::V2(m.header),
        }
    }

    #[inline]
    pub fn suple002_meta(&self) -> Option<&Suple002TableMeta> {
        match &self.inner {
            PleFileInner::V1(_) => None,
            PleFileInner::V2(m) => Some(m),
        }
    }

    #[inline]
    pub fn file_len(&self) -> u64 {
        self.file_len
    }

    #[inline]
    pub fn rows(&self) -> u64 {
        self.header().rows()
    }

    #[inline]
    pub fn row_bytes(&self) -> usize {
        self.header().row_bytes() as usize
    }

    /// Read raw compressed bytes for `block_id` (`SUPLE002` only) into `dst`, returning exact bytes read.
    pub fn read_compressed_block(
        &self,
        block_id: u64,
        dst: &mut [u8],
    ) -> Result<usize, IngotError> {
        let PleFileInner::V2(meta) = &self.inner else {
            return Err(IngotError::ContractValidation(
                "read_compressed_block requires a SUPLE002 shard".to_string(),
            ));
        };
        let (abs_off, len) = meta.block_file_span(block_id)?;
        if dst.len() < len {
            return Err(IngotError::ContractValidation(format!(
                "compressed block buffer ({} B) smaller than block {block_id} ({len} B)",
                dst.len()
            )));
        }
        self.file.pread_exact(abs_off, &mut dst[..len])?;
        Ok(len)
    }

    /// Read and decode a single logical row `row_id` into `dst` (length must equal `row_bytes()`).
    pub fn read_row(&self, row_id: u64, dst: &mut [u8]) -> Result<(), IngotError> {
        let rb = self.row_bytes();
        if dst.len() != rb {
            return Err(IngotError::ContractValidation(format!(
                "PLE read_row dst len {} != row_bytes {rb}",
                dst.len()
            )));
        }
        match &self.inner {
            PleFileInner::V1(hdr) => {
                if row_id >= hdr.rows {
                    return Err(IngotError::ContractValidation(format!(
                        "PLE v1 row_id {row_id} out of bounds (rows={})",
                        hdr.rows
                    )));
                }
                let off = hdr.data_offset + row_id * hdr.row_bytes;
                self.file.pread_exact(off, dst)?;
                Ok(())
            }
            PleFileInner::V2(meta) => {
                let (block_id, local_row) = meta.resolve_row(row_id)?;
                let (abs_off, comp_len) = meta.block_file_span(block_id)?;
                let mut comp_buf = vec![0u8; comp_len];
                self.file.pread_exact(abs_off, &mut comp_buf)?;
                if meta.header.rows_per_block == 1 {
                    meta.decode_block(&comp_buf, dst)
                } else {
                    let mut block_buf = vec![0u8; meta.header.block_uncompressed_bytes()];
                    meta.decode_block(&comp_buf, &mut block_buf)?;
                    let start = local_row * rb;
                    dst.copy_from_slice(&block_buf[start..start + rb]);
                    Ok(())
                }
            }
        }
    }

    /// Read and decode multiple logical rows `row_ids` into `dst` (`row_ids.len() * row_bytes()`).
    pub fn read_rows(&self, row_ids: &[u64], dst: &mut [u8]) -> Result<(), IngotError> {
        let rb = self.row_bytes();
        let need = row_ids.len().checked_mul(rb).ok_or_else(|| {
            IngotError::ContractValidation("PLE read_rows byte count overflow".to_string())
        })?;
        if dst.len() != need {
            return Err(IngotError::ContractValidation(format!(
                "PLE read_rows dst len {} != expected {need}",
                dst.len()
            )));
        }
        for (i, &rid) in row_ids.iter().enumerate() {
            self.read_row(rid, &mut dst[i * rb..(i + 1) * rb])?;
        }
        Ok(())
    }
}

#[doc(hidden)]
pub mod ple_test_support {
    /// Deterministic skewed BF16 weights mimicking real LLM exponent concentration
    /// (top-7 exponents + rare outlier tail exercising escape paths in BF16 tANS & PairHuff).
    pub fn make_skewed_bf16(rows: usize, k: usize, seed: u64) -> Vec<u8> {
        let mut out = Vec::with_capacity(rows * k * 2);
        let mut state = seed;
        for r in 0..rows {
            for c in 0..k {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let u = ((state >> 32) & 0xFFFF) as u32;
                let exp: u16 = if u < 20000 {
                    122
                } else if u < 38000 {
                    123
                } else if u < 51000 {
                    121
                } else if u < 58000 {
                    124
                } else if u < 62000 {
                    120
                } else if u < 64500 {
                    119
                } else if u < 65200 {
                    118
                } else {
                    // Rare outlier exponent (exercises escape paths in BF16 tANS & PairHuff)
                    ((u + r as u32 + c as u32) & 0xFF) as u16
                };
                let sign = ((state >> 63) & 1) as u16;
                let mant = ((state >> 16) & 0x7F) as u16;
                let bf16 = (sign << 15) | (exp << 7) | mant;
                out.extend_from_slice(&bf16.to_le_bytes());
            }
        }
        out
    }

    /// Deterministic skewed FP8 E4M3 weights covering all 16 exponents.
    pub fn make_skewed_fp8(rows: usize, k: usize, seed: u64) -> Vec<u8> {
        let mut out = Vec::with_capacity(rows * k);
        let mut state = seed;
        for r in 0..rows {
            for c in 0..k {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                let u = ((state >> 32) & 0xFFFF) as u32;
                let exp: u8 = if u < 24000 {
                    5
                } else if u < 43000 {
                    6
                } else if u < 54000 {
                    4
                } else if u < 60000 {
                    7
                } else if u < 63000 {
                    3
                } else {
                    ((u + r as u32 + c as u32) & 0x0F) as u8
                };
                let sign = ((state >> 63) & 1) as u8;
                let mant = ((state >> 20) & 0x07) as u8;
                out.push((sign << 7) | (exp << 3) | mant);
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::ple_test_support::{make_skewed_bf16, make_skewed_fp8};
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static SEQ: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(tag: &str) -> std::path::PathBuf {
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "superalloy_ingot_ple_test_{}_{}_{}",
            std::process::id(),
            tag,
            id
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn ple_shard_writer_chunked_matches_oneshot_bit_exact() {
        let dir = temp_dir("v1_parity");

        let rows = 37u64;
        let row_bytes = 192usize;
        let payload: Vec<u8> = (0..(rows as usize * row_bytes))
            .map(|i| ((i * 73 + 19) & 0xFF) as u8)
            .collect();

        let p_one = dir.join("oneshot.ple");
        let p_chunked = dir.join("chunked.ple");

        let h_one = write_ple_shard(&p_one, rows, row_bytes, &payload).unwrap();

        let mut writer = PleShardWriter::create(&p_chunked, rows, row_bytes as u64).unwrap();
        for chunk in payload.chunks(777) {
            writer.write_chunk(chunk).unwrap();
        }
        assert_eq!(writer.bytes_written(), payload.len() as u64);
        let h_chunked = writer.finish().unwrap();

        assert_eq!(h_one, h_chunked);
        let b_one = fs::read(&p_one).unwrap();
        let b_chunked = fs::read(&p_chunked).unwrap();
        assert_eq!(b_one, b_chunked);
        assert_eq!(b_one.len() % PLE_ALIGNMENT_BYTES, 0);

        let decoded = PleHeader::decode(&b_chunked).unwrap();
        assert_eq!(decoded, h_chunked);

        // Unified PleFile opens SUPLE001 seamlessly.
        let pf = PleFile::open(&p_one, true).unwrap();
        assert_eq!(pf.header(), PleFileHeader::V1(h_one));
        let mut row_out = vec![0u8; row_bytes];
        for r in [0u64, 17, 36] {
            pf.read_row(r, &mut row_out).unwrap();
            assert_eq!(
                row_out.as_slice(),
                &payload[(r as usize) * row_bytes..(r as usize + 1) * row_bytes]
            );
        }

        // Incomplete and overflow writes are rejected cleanly.
        let p_bad = dir.join("bad.ple");
        let mut w_bad = PleShardWriter::create(&p_bad, 4, 16).unwrap();
        w_bad.write_chunk(&[1u8; 32]).unwrap();
        assert!(w_bad.write_chunk(&[2u8; 33]).is_err());
        assert!(w_bad.finish().is_err());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn suple002_all_bf16_codecs_bit_exact_roundtrip_wide_and_packed_blocks() {
        let dir = temp_dir("v2_bf16");

        // 1. Wide rows_per_block=1 (K=3072 -> <= 4 KiB 1-sector cliff for bf16_tans_4l!)
        let wide_rows = 16usize;
        let wide_k = 3072usize;
        let wide_raw = make_skewed_bf16(wide_rows, wide_k, 0x1234_5678_9ABC_DEF0);
        let wide_rb = wide_k * 2;

        for codec in [
            Suple002Codec::Raw,
            Suple002Codec::Bf16Tans4L,
            Suple002Codec::Bf16Tans8L,
            Suple002Codec::Bf16PairHuff4L,
            Suple002Codec::Bf16PairHuff32L,
        ] {
            let p = dir.join(format!("wide_{}.ple", codec.as_str()));
            let hdr = write_suple002_compressed(
                &p,
                codec,
                wide_rows as u64,
                wide_k as u32,
                1,
                wide_rb,
                &wide_raw,
            )
            .unwrap();
            assert_eq!(hdr.codec, codec);
            assert_eq!(hdr.num_rows, wide_rows as u64);
            assert_eq!(hdr.rows_per_block, 1);
            assert_eq!(hdr.num_blocks, wide_rows as u64);
            let file_bytes = fs::read(&p).unwrap();
            assert_eq!(file_bytes.len() % PLE_ALIGNMENT_BYTES, 0);

            if codec == Suple002Codec::Bf16Tans4L {
                // Verify real compression (< 4096 B per K=3072 block on skewed BF16!)
                assert!(
                    hdr.max_block_bytes <= 4200,
                    "expected tight BF16 tANS 4L block size, got {}",
                    hdr.max_block_bytes
                );
                assert!(hdr.payload_bytes < wide_raw.len() as u64);
            }

            let pf = PleFile::open(&p, true).unwrap();
            assert_eq!(pf.header(), PleFileHeader::V2(hdr));
            let mut got = vec![0u8; wide_raw.len()];
            let ids: Vec<u64> = (0..wide_rows as u64).collect();
            pf.read_rows(&ids, &mut got).unwrap();
            assert_eq!(got, wide_raw, "bit mismatch for wide {}", codec.as_str());
        }

        // 2. Narrow head-rows (K=96, rows_per_block=32 -> K_block=3072) with NON-divisible num_rows=75!
        let narrow_rows = 75usize;
        let narrow_k = 96usize;
        let narrow_raw = make_skewed_bf16(narrow_rows, narrow_k, 0x1234_5678_9ABC_DEF0);
        let narrow_rb = narrow_k * 2;
        for codec in [
            Suple002Codec::Raw,
            Suple002Codec::Bf16Tans4L,
            Suple002Codec::Bf16PairHuff4L,
            Suple002Codec::Bf16PairHuff32L,
        ] {
            let p = dir.join(format!("narrow_{}.ple", codec.as_str()));
            let hdr = write_suple002_compressed(
                &p,
                codec,
                narrow_rows as u64,
                narrow_k as u32,
                32,
                narrow_rb,
                &narrow_raw,
            )
            .unwrap();
            assert_eq!(hdr.num_blocks, 3); // ceil(75 / 32) == 3
            assert_eq!(hdr.block_elems(), 3072);

            let pf = PleFile::open(&p, true).unwrap();
            let mut row_out = vec![0u8; narrow_rb];
            for r in 0..narrow_rows {
                pf.read_row(r as u64, &mut row_out).unwrap();
                assert_eq!(
                    row_out.as_slice(),
                    &narrow_raw[r * narrow_rb..(r + 1) * narrow_rb],
                    "narrow row {r} mismatch for {}",
                    codec.as_str()
                );
            }
            // Out-of-bounds logical row inside padded tail block must fail closed!
            assert!(pf.read_row(narrow_rows as u64, &mut row_out).is_err());
        }

        // 3. Odd/non-multiple-of-4 K edge cases (K=13, K=1, K=65)
        for &odd_k in &[1usize, 13, 65] {
            let rows = 5usize;
            let raw = make_skewed_bf16(rows, odd_k, 0x1234_5678_9ABC_DEF0);
            for codec in [
                Suple002Codec::Bf16Tans4L,
                Suple002Codec::Bf16Tans8L,
                Suple002Codec::Bf16PairHuff4L,
                Suple002Codec::Bf16PairHuff32L,
            ] {
                let p = dir.join(format!("odd_{odd_k}_{}.ple", codec.as_str()));
                write_suple002_compressed(&p, codec, rows as u64, odd_k as u32, 1, odd_k * 2, &raw)
                    .unwrap();
                let pf = PleFile::open(&p, true).unwrap();
                let mut got = vec![0u8; raw.len()];
                pf.read_rows(&(0..rows as u64).collect::<Vec<_>>(), &mut got)
                    .unwrap();
                assert_eq!(got, raw, "odd K={odd_k} mismatch for {}", codec.as_str());
            }
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn suple002_all_fp8_codecs_bit_exact_roundtrip_and_streaming_writer_parity() {
        let dir = temp_dir("v2_fp8");

        for &(rows, k, rpb) in &[(12usize, 2048usize, 1u32), (25, 128, 1), (50, 128, 16), (7, 13, 1)]
        {
            let raw = make_skewed_fp8(rows, k, 0xCAFE_BABE_DEAD_BEEF);
            for codec in [
                Suple002Codec::Fp8Tans4L,
                Suple002Codec::Fp8PairHuff1L,
                Suple002Codec::Fp8PairHuff4L,
                Suple002Codec::Fp8PairHuff32L,
            ] {
                let p_one = dir.join(format!("fp8_{rows}_{k}_{rpb}_{}.ple", codec.as_str()));
                let hdr_one =
                    write_suple002_compressed(&p_one, codec, rows as u64, k as u32, rpb, k, &raw)
                        .unwrap();

                let pf = PleFile::open(&p_one, true).unwrap();
                let mut got = vec![0u8; raw.len()];
                pf.read_rows(&(0..rows as u64).collect::<Vec<_>>(), &mut got)
                    .unwrap();
                assert_eq!(
                    got, raw,
                    "FP8 bit mismatch rows={rows} k={k} rpb={rpb} {}",
                    codec.as_str()
                );

                // Verify streaming Suple002Writer emits byte-for-byte identical file!
                let meta = pf.suple002_meta().unwrap();
                let p_stream = dir.join(format!("fp8_stream_{rows}_{k}_{rpb}_{}.ple", codec.as_str()));
                let mut writer = Suple002Writer::create(
                    &p_stream,
                    codec,
                    rows as u64,
                    k as u32,
                    rpb,
                    k as u64,
                    &meta.lut_raw,
                )
                .unwrap();
                let mut blk_buf = vec![0u8; meta.header.max_block_bytes as usize];
                for b in 0..meta.header.num_blocks {
                    let n = pf.read_compressed_block(b, &mut blk_buf).unwrap();
                    writer.write_block(&blk_buf[..n]).unwrap();
                }
                let hdr_stream = writer.finish().unwrap();
                assert_eq!(hdr_one, hdr_stream);
                assert_eq!(fs::read(&p_one).unwrap(), fs::read(&p_stream).unwrap());
            }
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn suple002_fail_closed_corruption_rejection() {
        let dir = temp_dir("v2_corrupt");
        let rows = 8usize;
        let k = 256usize;
        let raw = make_skewed_bf16(rows, k, 0x1234_5678_9ABC_DEF0);
        let good_path = dir.join("good.ple");
        let hdr = write_suple002_compressed(
            &good_path,
            Suple002Codec::Bf16Tans4L,
            rows as u64,
            k as u32,
            1,
            k * 2,
            &raw,
        )
        .unwrap();
        let good_bytes = fs::read(&good_path).unwrap();

        let write_mutated = |name: &str, bytes: &[u8]| -> std::path::PathBuf {
            let p = dir.join(name);
            fs::write(&p, bytes).unwrap();
            p
        };

        // 1. Bad magic
        let mut bad_magic = good_bytes.clone();
        bad_magic[0..8].copy_from_slice(b"SUPLE999");
        assert!(PleFile::open(write_mutated("bad_magic.ple", &bad_magic), false).is_err());

        // 2. Truncated file (< 16 KiB)
        assert!(PleFile::open(write_mutated("trunc_hdr.ple", &good_bytes[..100]), false).is_err());

        // 3. Truncated payload
        let trunc_len = (hdr.data_offset + hdr.payload_bytes - 4) as usize;
        assert!(PleFile::open(write_mutated("trunc_pay.ple", &good_bytes[..trunc_len]), false).is_err());

        // 4. Unknown codec_id
        let mut bad_codec = good_bytes.clone();
        bad_codec[12..16].copy_from_slice(&99u32.to_le_bytes());
        assert!(PleFile::open(write_mutated("bad_codec.ple", &bad_codec), false).is_err());

        // 5. rows_per_block == 0
        let mut zero_rpb = good_bytes.clone();
        zero_rpb[28..32].copy_from_slice(&0u32.to_le_bytes());
        assert!(PleFile::open(write_mutated("zero_rpb.ple", &zero_rpb), false).is_err());

        // 6. Non-zero reserved flags
        let mut bad_flags = good_bytes.clone();
        bad_flags[88..92].copy_from_slice(&1u32.to_le_bytes());
        assert!(PleFile::open(write_mutated("bad_flags.ple", &bad_flags), false).is_err());

        // 7. Non-monotonic offsets (swap offsets[2] and offsets[3])
        let mut non_mono = good_bytes.clone();
        let o2_pos = (hdr.offsets_offset + 2 * 8) as usize;
        let o3_pos = (hdr.offsets_offset + 3 * 8) as usize;
        let o2 = non_mono[o2_pos..o2_pos + 8].to_vec();
        let o3 = non_mono[o3_pos..o3_pos + 8].to_vec();
        non_mono[o2_pos..o2_pos + 8].copy_from_slice(&o3);
        non_mono[o3_pos..o3_pos + 8].copy_from_slice(&o2);
        assert!(PleFile::open(write_mutated("non_mono.ple", &non_mono), false).is_err());

        // 8. OOB final offset (> payload_bytes)
        let mut oob_off = good_bytes.clone();
        let last_pos = (hdr.offsets_offset + hdr.num_blocks * 8) as usize;
        oob_off[last_pos..last_pos + 8].copy_from_slice(&(hdr.payload_bytes + 4).to_le_bytes());
        assert!(PleFile::open(write_mutated("oob_off.ple", &oob_off), false).is_err());

        // 9. Corrupt LUT entry (invalid tANS nb > 10)
        let mut bad_lut = good_bytes.clone();
        let lut0 = hdr.lut_offset as usize;
        bad_lut[lut0..lut0 + 4].copy_from_slice(&(15u32 << 10).to_le_bytes());
        assert!(PleFile::open(write_mutated("bad_lut.ple", &bad_lut), false).is_err());

        // 10. Tampered payload byte caught by verify_checksum=true
        let mut tampered = good_bytes.clone();
        tampered[hdr.data_offset as usize] ^= 0xFF;
        assert!(PleFile::open(write_mutated("tampered.ple", &tampered), true).is_err());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn suple002_matches_grain_ple_lossless_golden_sha256_byte_for_byte() {
        let dir = temp_dir("v2_grain_golden");

        let make_bf16 = |rows: usize, k: usize| -> Vec<u8> {
            let mut out = Vec::with_capacity(rows * k * 2);
            let mut s = 0x1234_5678_9ABC_DEF0u64;
            for r in 0..rows {
                for c in 0..k {
                    s = s
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    let u = ((s >> 32) & 0xFFFF) as u32;
                    let e: u16 = if u < 20000 {
                        122
                    } else if u < 38000 {
                        123
                    } else if u < 51000 {
                        121
                    } else if u < 58000 {
                        124
                    } else if u < 62000 {
                        120
                    } else if u < 64500 {
                        119
                    } else {
                        ((u + r as u32 + c as u32) & 0xFF) as u16
                    };
                    let w = ((((s >> 63) & 1) as u16) << 15) | (e << 7) | (((s >> 16) & 0x7F) as u16);
                    out.extend_from_slice(&w.to_le_bytes());
                }
            }
            out
        };

        let make_fp8 = |rows: usize, k: usize| -> Vec<u8> {
            let mut out = Vec::with_capacity(rows * k);
            let mut s = 0xCAFE_BABE_DEAD_BEEFu64;
            for r in 0..rows {
                for c in 0..k {
                    s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
                    let u = ((s >> 32) & 0xFFFF) as u32;
                    let e: u8 = if u < 24000 {
                        5
                    } else if u < 43000 {
                        6
                    } else if u < 54000 {
                        4
                    } else if u < 60000 {
                        7
                    } else {
                        ((u + r as u32 + c as u32) & 0x0F) as u8
                    };
                    out.push(((((s >> 63) & 1) as u8) << 7) | (e << 3) | (((s >> 20) & 0x07) as u8));
                }
            }
            out
        };

        // Golden full-file SHA-256 digests produced by `grain` (`ple_lossless_encode.h` /
        // `ple_lossless.py`) + `smelt.preparation.ple.write_suple002_from_grain`:
        let bf16_raw = make_bf16(4, 3072);
        let bf16_cases = [
            (
                Suple002Codec::Bf16Tans4L,
                "d48597cd3eb92d723550308eeba3cedf6f9d98a473da9272b89ba74787804079",
            ),
            (
                Suple002Codec::Bf16Tans8L,
                "670cb815f664cc6c93dee4ad9354d0cd6471c471c77ac2b42d8cf77c18bc33cb",
            ),
            (
                Suple002Codec::Bf16PairHuff4L,
                "b58b121ba50bd0bc28ae662b7f9e0eaf81de7554174f28cbc4aa7b80bcc95e4d",
            ),
            (
                Suple002Codec::Bf16PairHuff32L,
                "b4fd316f2b7814e897a464e148d34820f5dee66e7f1b29ccd2d0f542bca7f6de",
            ),
        ];
        for (codec, expected_file_sha) in bf16_cases {
            let p = dir.join(format!("golden_{}.ple", codec.as_str()));
            write_suple002_compressed(&p, codec, 4, 3072, 1, 6144, &bf16_raw).unwrap();
            let actual_sha = hex::encode(Sha256::digest(fs::read(&p).unwrap()));
            assert_eq!(
                actual_sha, expected_file_sha,
                "golden file SHA-256 mismatch for {}",
                codec.as_str()
            );
            let pf = PleFile::open(&p, true).unwrap();
            let mut decoded = vec![0u8; bf16_raw.len()];
            pf.read_rows(&[0, 1, 2, 3], &mut decoded).unwrap();
            assert_eq!(decoded, bf16_raw);
        }

        // Packed rows_per_block=32 (75 rows x K=96 -> 3 blocks x K=3072)
        let narrow_raw = make_bf16(75, 96);
        let p_packed = dir.join("golden_bf16_tans_4l_rpb32.ple");
        write_suple002_compressed(&p_packed, Suple002Codec::Bf16Tans4L, 75, 96, 32, 192, &narrow_raw)
            .unwrap();
        assert_eq!(
            hex::encode(Sha256::digest(fs::read(&p_packed).unwrap())),
            "a6f6dd81b30cff063a287f300e6b27af655879c5126740897affc7671667634c"
        );

        let fp8_raw = make_fp8(6, 2048);
        let fp8_cases = [
            (
                Suple002Codec::Fp8Tans4L,
                "24a2a728b3faab8ee4159239e04afef37fb8003d4a3cddc1f365b935c2ecf697",
            ),
            (
                Suple002Codec::Fp8PairHuff1L,
                "5e21fe91cd9a911124bcc5b5f1610f963028db851e731757db5a08e3c6b90d1f",
            ),
            (
                Suple002Codec::Fp8PairHuff4L,
                "d9650fb470e247632e494b334113e6ac4877dfe309a12cd37eebbfffb1e81e89",
            ),
            (
                Suple002Codec::Fp8PairHuff32L,
                "bb4d7f369b3961de23cb843f3866d799492cd84551e7fc940eca20774ed87e3e",
            ),
        ];
        for (codec, expected_file_sha) in fp8_cases {
            let p = dir.join(format!("golden_{}.ple", codec.as_str()));
            write_suple002_compressed(&p, codec, 6, 2048, 1, 2048, &fp8_raw).unwrap();
            let actual_sha = hex::encode(Sha256::digest(fs::read(&p).unwrap()));
            assert_eq!(
                actual_sha, expected_file_sha,
                "golden file SHA-256 mismatch for {}",
                codec.as_str()
            );
            let pf = PleFile::open(&p, true).unwrap();
            let mut decoded = vec![0u8; fp8_raw.len()];
            pf.read_rows(&[0, 1, 2, 3, 4, 5], &mut decoded).unwrap();
            assert_eq!(decoded, fp8_raw);
        }

        let _ = fs::remove_dir_all(&dir);
    }
}
