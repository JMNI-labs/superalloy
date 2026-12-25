//! Content-addressed hardlinked `.verified` blob cache (`flock`-pinned via `superalloy-flux`).
//!
//! Guarantees:
//! - Blobs are installed atomically (staging write -> SHA-256 verification -> `sync_data` -> rename)
//!   into `<root>/blobs/<sha256>.safetensors` and hardlinked into `<root>/models/<key>/<entry>/`.
//! - The `.verified` marker file is written ONLY after all Ed25519 signature, trust, contract,
//!   and payload SHA-256 checks succeed.
//! - Authenticated `.mtl4archive` executables are materialized into `<root>/archives/<sha256>.mtl4archive`
//!   so `quench_archive_open` can open the verified URL via both `newLibraryWithURL:` and
//!   `newArchiveWithURL:` with zero runtime shader JIT.

use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};

use prost::Message;
use sha2::{Digest, Sha256};
use superalloy_flux::{align_up, DirectFile, FlockGuard, FlockMode};

use crate::error::IngotError;
use crate::proto::{LocationSet, PayloadLocation};
use crate::safetensors::{
    write_aligned_safetensors, IngotContainer, ALIGN_TENSOR_PREFIX, FORMAT_METADATA_VALUE,
    INGOT_ALIGNMENT, MAX_HEADER_BYTES, TENSOR_COMPANION_PAYLOAD, TENSOR_LOCATIONS, TENSOR_MANIFEST,
};
use crate::signing::{sha256_bytes, AuthorizedCore, PublisherTrustStore, VerifiedCore};

/// Streaming chunk size (8 MiB) for `F_NOCACHE` blob installation so multi-GiB payloads never
/// allocate full-payload `Vec<u8>` buffers in unified memory.
const BLOB_STREAM_CHUNK_BYTES: usize = 8 * 1024 * 1024;

pub const VERIFIED_MARKER_FILENAME: &str = ".verified";

/// Content-addressed local ingot cache directory.
#[derive(Debug, Clone)]
pub struct VerifiedBlobCache {
    root: PathBuf,
}

/// Handle to an installed, `.verified` model entry inside [`VerifiedBlobCache`].
#[derive(Debug, Clone)]
pub struct CachedIngotEntry {
    pub entry_dir: PathBuf,
    pub primary_path: PathBuf,
    pub verified_marker: PathBuf,
}

impl VerifiedBlobCache {
    pub fn open(root: impl AsRef<Path>) -> Result<Self, IngotError> {
        let root = root.as_ref().to_path_buf();
        for sub in ["blobs", "archives", "models", "locks", "staging"] {
            fs::create_dir_all(root.join(sub))
                .map_err(|e| IngotError::io("create cache subdir", e))?;
        }
        Ok(Self { root })
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn blobs_dir(&self) -> PathBuf {
        self.root.join("blobs")
    }

    pub fn archives_dir(&self) -> PathBuf {
        self.root.join("archives")
    }

    pub fn models_dir(&self) -> PathBuf {
        self.root.join("models")
    }

    fn acquire_lock<'a>(
        &self,
        lock_file: &'a File,
        mode: FlockMode,
    ) -> Result<FlockGuard<'a>, IngotError> {
        Ok(FlockGuard::lock(lock_file, mode)?)
    }

    fn open_lock_file(&self, lock_name: &str) -> Result<File, IngotError> {
        let lock_path = self.root.join("locks").join(format!("{lock_name}.lock"));
        OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&lock_path)
            .map_err(|e| IngotError::io("open cache lockfile", e))
    }

    /// Install an authorized ingot into the content-addressed cache under `model_key/entry_id`.
    ///
    /// Every payload is SHA-256 verified before blob installation, hardlinked into the model
    /// entry directory, and `.verified` is written ONLY as the final atomic step.
    pub fn install_authorized(
        &self,
        model_key: &str,
        entry_id: &str,
        authorized: &AuthorizedCore,
    ) -> Result<CachedIngotEntry, IngotError> {
        validate_cache_segment(model_key)?;
        validate_cache_segment(entry_id)?;

        let lock_file = self.open_lock_file("publish")?;
        let _guard = self.acquire_lock(&lock_file, FlockMode::Exclusive)?;

        let entry_dir = self.models_dir().join(model_key).join(entry_id);
        let verified_marker = entry_dir.join(VERIFIED_MARKER_FILENAME);
        let primary_path = entry_dir.join("model.safetensors");

        if verified_marker.is_file() && primary_path.is_file() {
            return Ok(CachedIngotEntry {
                entry_dir,
                primary_path,
                verified_marker,
            });
        }

        // Build into an isolated staging directory; never write `.verified` until everything passes.
        let staging_dir = self
            .root
            .join("staging")
            .join(format!("{}_{}_{}", model_key, entry_id, std::process::id()));
        if staging_dir.exists() {
            fs::remove_dir_all(&staging_dir)
                .map_err(|e| IngotError::io("clean stale staging dir", e))?;
        }
        fs::create_dir_all(&staging_dir)
            .map_err(|e| IngotError::io("create staging dir", e))?;

        let container = authorized.container();
        let loc_set = container.location_set();
        let mut new_locations = Vec::with_capacity(loc_set.locations.len());

        for loc in &loc_set.locations {
            let pid: [u8; 32] = loc.payload_id.as_slice().try_into().map_err(|_| {
                IngotError::Safetensors("invalid payload_id length".to_string())
            })?;
            let blob_path = match self.install_blob_streaming_locked(container, &pid) {
                Ok(p) => p,
                Err(e) => {
                    let _ = fs::remove_dir_all(&staging_dir);
                    return Err(e);
                }
            };
            let rel_path = if !loc.file.is_empty() {
                loc.file.clone()
            } else {
                format!("payloads/{}.safetensors", hex::encode(pid))
            };
            let dest_link = crate::safetensors::resolve_safe_relative_path(&staging_dir, &rel_path)?;
            if let Some(parent) = dest_link.parent() {
                fs::create_dir_all(parent)
                    .map_err(|e| IngotError::io("create companion parent dir", e))?;
            }
            fs::hard_link(&blob_path, &dest_link)
                .map_err(|e| IngotError::io("hardlink blob into entry", e))?;

            new_locations.push(PayloadLocation {
                payload_id: pid.to_vec(),
                file: rel_path,
                tensor: TENSOR_COMPANION_PAYLOAD.to_string(),
            });
        }

        let manifest_bytes = container.protected_core().encode_to_vec();
        let new_loc_set = LocationSet {
            version: 2,
            locations: new_locations,
            available_deployments: loc_set.available_deployments.clone(),
        };
        let loc_bytes = new_loc_set.encode_to_vec();

        let mut meta = BTreeMap::new();
        meta.insert("format".to_string(), FORMAT_METADATA_VALUE.to_string());
        meta.insert("form".to_string(), "directory".to_string());

        write_aligned_safetensors(
            staging_dir.join("model.safetensors"),
            &meta,
            &[(TENSOR_MANIFEST, &manifest_bytes), (TENSOR_LOCATIONS, &loc_bytes)],
        )?;

        if let Some(parent) = entry_dir.parent() {
            fs::create_dir_all(parent)
                .map_err(|e| IngotError::io("create model key dir", e))?;
        }
        if entry_dir.exists() {
            fs::remove_dir_all(&entry_dir)
                .map_err(|e| IngotError::io("remove unverified entry dir", e))?;
        }
        fs::rename(&staging_dir, &entry_dir)
            .map_err(|e| IngotError::io("publish entry dir", e))?;

        // Write `.verified` marker ONLY after all payloads and primary have been verified & published.
        let core_id_hex = hex::encode(&container.protected_core().core_id);
        let mut marker = File::create(&verified_marker)
            .map_err(|e| IngotError::io("create .verified marker", e))?;
        writeln!(marker, "verified_core_id={core_id_hex}")
            .map_err(|e| IngotError::io("write .verified marker", e))?;
        marker
            .sync_data()
            .map_err(|e| IngotError::io("sync .verified marker", e))?;

        Ok(CachedIngotEntry {
            entry_dir,
            primary_path,
            verified_marker,
        })
    }

    /// Stream-install a single verified payload as a deterministic 16 KiB-aligned companion
    /// `.safetensors` blob in `<root>/blobs/<sha256>.safetensors` using 8 MiB `F_NOCACHE` chunks
    /// (O(1) RAM regardless of multi-GiB payload size). Caller must hold the publish lock.
    fn install_blob_streaming_locked(
        &self,
        container: &IngotContainer,
        pid: &[u8; 32],
    ) -> Result<PathBuf, IngotError> {
        let blob_path = self
            .blobs_dir()
            .join(format!("{}.safetensors", hex::encode(pid)));
        if blob_path.is_file() {
            // Confirm incoming container payload matches the declared SHA-256 via streaming hash.
            let actual_hash = container.hash_payload(pid)?;
            if actual_hash != *pid {
                return Err(IngotError::Signature(format!(
                    "payload {} failed SHA-256 verification during cache installation",
                    hex::encode(pid)
                )));
            }
            return Ok(blob_path);
        }

        let payload_len = container.payload_len(pid)?;
        let align_u64 = INGOT_ALIGNMENT as u64;
        let final_aligned = (payload_len.max(1) + (align_u64 - 1)) & !(align_u64 - 1);
        let pad_len = (final_aligned - payload_len) as usize;

        let mut header_map: serde_json::Map<String, serde_json::Value> = serde_json::Map::new();
        let mut meta_obj = serde_json::Map::new();
        meta_obj.insert(
            "format".to_string(),
            serde_json::Value::String(FORMAT_METADATA_VALUE.to_string()),
        );
        meta_obj.insert(
            "form".to_string(),
            serde_json::Value::String("companion".to_string()),
        );
        header_map.insert(
            "__metadata__".to_string(),
            serde_json::Value::Object(meta_obj),
        );
        let insert_meta =
            |map: &mut serde_json::Map<String, serde_json::Value>, name: &str, begin: u64, end: u64| {
                let mut entry = serde_json::Map::new();
                entry.insert("dtype".to_string(), serde_json::Value::String("U8".to_string()));
                entry.insert(
                    "shape".to_string(),
                    serde_json::Value::Array(vec![serde_json::Value::from(end - begin)]),
                );
                entry.insert(
                    "data_offsets".to_string(),
                    serde_json::Value::Array(vec![
                        serde_json::Value::from(begin),
                        serde_json::Value::from(end),
                    ]),
                );
                map.insert(name.to_string(), serde_json::Value::Object(entry));
            };
        insert_meta(&mut header_map, TENSOR_COMPANION_PAYLOAD, 0, payload_len);
        if pad_len > 0 {
            insert_meta(
                &mut header_map,
                &format!("{ALIGN_TENSOR_PREFIX}0"),
                payload_len,
                final_aligned,
            );
        }

        let mut header_bytes = serde_json::to_vec(&serde_json::Value::Object(header_map))?;
        let total_header_span = align_up(8 + header_bytes.len(), INGOT_ALIGNMENT);
        let padded_header_len = total_header_span - 8;
        if padded_header_len > MAX_HEADER_BYTES {
            return Err(IngotError::Safetensors(format!(
                "companion header length {padded_header_len} exceeds 128 MiB cap ({MAX_HEADER_BYTES})"
            )));
        }
        header_bytes.resize(padded_header_len, b' ');

        let tmp_path = self.root.join("staging").join(format!(
            "blob_{}_{}.tmp",
            hex::encode(pid),
            std::process::id()
        ));
        let mut tmp_guard = TempFileGuard::new(tmp_path.clone());

        let df = DirectFile::create_readwrite(&tmp_path)?;
        let header_len_le = (padded_header_len as u64).to_le_bytes();
        let mut write_off: u64 = 0;
        df.pwrite_exact(write_off, &header_len_le)?;
        write_off += header_len_le.len() as u64;
        df.pwrite_exact(write_off, &header_bytes)?;
        write_off += header_bytes.len() as u64;

        let buf_len = (payload_len as usize).min(BLOB_STREAM_CHUNK_BYTES);
        let mut chunk_buf = vec![0u8; buf_len];
        let mut hasher = Sha256::new();
        let mut read_off: u64 = 0;
        while read_off < payload_len {
            let take = ((payload_len - read_off) as usize).min(chunk_buf.len());
            container.read_payload_slice_into(pid, read_off, &mut chunk_buf[..take])?;
            hasher.update(&chunk_buf[..take]);
            df.pwrite_exact(write_off, &chunk_buf[..take])?;
            read_off += take as u64;
            write_off += take as u64;
        }

        let mut actual_hash = [0u8; 32];
        actual_hash.copy_from_slice(&hasher.finalize());
        if actual_hash != *pid {
            drop(df);
            return Err(IngotError::Signature(format!(
                "payload {} failed SHA-256 verification during cache installation",
                hex::encode(pid)
            )));
        }

        if pad_len > 0 {
            let zero_block = [0u8; INGOT_ALIGNMENT];
            let mut rem = pad_len;
            while rem > 0 {
                let take = rem.min(zero_block.len());
                df.pwrite_exact(write_off, &zero_block[..take])?;
                write_off += take as u64;
                rem -= take;
            }
        }
        df.sync_data()?;
        drop(df);

        fs::rename(&tmp_path, &blob_path).map_err(|e| IngotError::io("publish blob", e))?;
        tmp_guard.disarm();
        Ok(blob_path)
    }

    /// Verify and open an installed cache entry under a shared `flock`, requiring `.verified`
    /// marker presence and re-authenticating signatures against `trust`.
    pub fn open_verified_entry(
        &self,
        model_key: &str,
        entry_id: &str,
        trust: &PublisherTrustStore,
    ) -> Result<VerifiedCore, IngotError> {
        validate_cache_segment(model_key)?;
        validate_cache_segment(entry_id)?;

        let lock_file = self.open_lock_file("publish")?;
        let _guard = self.acquire_lock(&lock_file, FlockMode::Shared)?;

        let entry_dir = self.models_dir().join(model_key).join(entry_id);
        let marker = entry_dir.join(VERIFIED_MARKER_FILENAME);
        if !marker.is_file() {
            return Err(IngotError::Signature(format!(
                "cache entry `{}` is missing `{VERIFIED_MARKER_FILENAME}` marker",
                entry_dir.display()
            )));
        }
        VerifiedCore::open(&entry_dir, trust)
    }

    /// Authenticate, decompress, and materialize the fat `.mtl4archive` binary for
    /// `(deployment_id, rank)` into `<root>/archives/<sha256>.mtl4archive`, returning
    /// the verified filesystem path ready to pass to `quench_archive_open`.
    pub fn materialize_verified_archive(
        &self,
        authorized: &AuthorizedCore,
        deployment_id: &str,
        rank: u32,
    ) -> Result<PathBuf, IngotError> {
        let resource = authorized.find_mtl4_archive_resource(deployment_id, rank)?;
        let decoded = authorized.decode_executable(resource)?;
        let decoded_hash = sha256_bytes(&decoded);
        let archive_path = self
            .archives_dir()
            .join(format!("{}.mtl4archive", hex::encode(decoded_hash)));

        let lock_file = self.open_lock_file("archives")?;
        let _guard = self.acquire_lock(&lock_file, FlockMode::Exclusive)?;

        if archive_path.is_file() {
            // Confirm existing cached archive still matches expected content hash.
            let existing = fs::read(&archive_path)
                .map_err(|e| IngotError::io("read cached archive", e))?;
            if sha256_bytes(&existing) == decoded_hash {
                return Ok(archive_path);
            }
        }

        let tmp_path = self.root.join("staging").join(format!(
            "archive_{}_{}.tmp",
            hex::encode(decoded_hash),
            std::process::id()
        ));
        let mut tmp_guard = TempFileGuard::new(tmp_path.clone());
        {
            let mut f = File::create(&tmp_path)
                .map_err(|e| IngotError::io("create archive temp file", e))?;
            f.write_all(&decoded)
                .map_err(|e| IngotError::io("write decoded archive", e))?;
            f.sync_data()
                .map_err(|e| IngotError::io("sync decoded archive", e))?;
        }
        fs::rename(&tmp_path, &archive_path)
            .map_err(|e| IngotError::io("publish verified archive", e))?;
        tmp_guard.disarm();
        Ok(archive_path)
    }
}

/// RAII guard that removes a staging temporary file on drop unless disarmed after atomic rename.
struct TempFileGuard {
    path: PathBuf,
    armed: bool,
}

impl TempFileGuard {
    fn new(path: PathBuf) -> Self {
        Self { path, armed: true }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        if self.armed {
            let _ = fs::remove_file(&self.path);
        }
    }
}

fn validate_cache_segment(seg: &str) -> Result<(), IngotError> {
    if seg.is_empty()
        || seg == "."
        || seg == ".."
        || seg.contains('/')
        || seg.contains('\\')
        || seg.contains('\0')
    {
        return Err(IngotError::PathSecurity {
            path: PathBuf::from(seg),
            detail: "invalid cache path segment".to_string(),
        });
    }
    Ok(())
}
