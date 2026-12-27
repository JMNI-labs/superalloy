//! 16 KiB-aligned `SUPLE001` binary embedding shard format (`.ple`) for Per-Layer Embedding
//! (PLE) and external n-gram lookup tables.
//!
//! Provides both one-shot [`write_ple_shard`] and chunked O(1)-RAM streaming [`PleShardWriter`]
//! built on `superalloy_flux::DirectFile` (`F_NOCACHE`) with incremental SHA-256 so multi-100 GiB
//! external embedding tables can be emitted without unified-memory bloat.

use std::fs;
use std::path::Path;

use sha2::{Digest, Sha256};
use superalloy_flux::{align_up, DirectFile, PAGE_SIZE_BYTES};

use crate::error::IngotError;

/// Magic header for native 16 KiB-aligned `.ple` binary embedding shards.
pub const PLE_MAGIC: &[u8; 8] = b"SUPLE001";
/// Supported `.ple` binary format version.
pub const PLE_FORMAT_VERSION: u32 = 1;
/// Required NVMe direct-I/O alignment (Apple Silicon 16 KiB page size).
pub const PLE_ALIGNMENT_BYTES: usize = PAGE_SIZE_BYTES;

/// Metadata header encoded in the first 68 bytes of a 16 KiB-aligned `.ple` shard.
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

    /// Decode and validate a `.ple` header from a 68+ byte slice.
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
    finished: bool,
}

impl PleShardWriter {
    /// Create a new streaming `.ple` shard writer at `path` for `rows` × `row_bytes`.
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
            finished: false,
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
        if self.finished {
            return Err(IngotError::ContractValidation(
                "PleShardWriter already finished".to_string(),
            ));
        }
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
    pub fn finish(mut self) -> Result<PleHeader, IngotError> {
        if self.finished {
            return Err(IngotError::ContractValidation(
                "PleShardWriter already finished".to_string(),
            ));
        }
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
        self.finished = true;
        Ok(header)
    }
}

/// Write a 16 KiB-aligned `.ple` sidecar shard using `DirectFile` (`F_NOCACHE`) with SHA-256.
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
    let hdr = writer.finish()?;
    debug_assert_eq!(
        align_up(payload.len(), PLE_ALIGNMENT_BYTES) + PLE_ALIGNMENT_BYTES,
        align_up(expected, PLE_ALIGNMENT_BYTES) + PLE_ALIGNMENT_BYTES
    );
    Ok(hdr)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static SEQ: AtomicU64 = AtomicU64::new(0);

    #[test]
    fn ple_shard_writer_chunked_matches_oneshot_bit_exact() {
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "superalloy_ingot_ple_test_{}_{}",
            std::process::id(),
            id
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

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

        // Incomplete and overflow writes are rejected cleanly.
        let p_bad = dir.join("bad.ple");
        let mut w_bad = PleShardWriter::create(&p_bad, 4, 16).unwrap();
        w_bad.write_chunk(&[1u8; 32]).unwrap();
        assert!(w_bad.write_chunk(&[2u8; 33]).is_err());
        assert!(w_bad.finish().is_err());

        let _ = fs::remove_dir_all(&dir);
    }
}
