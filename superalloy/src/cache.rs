//! `.verified` hardlinked core cache inspection, verification, and garbage collection.

use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};

use serde::Serialize;
use superalloy_ingot::{
    AuthorizedCore, CachedIngotEntry, IngotContainer, PublisherTrustStore, VerifiedBlobCache,
    VERIFIED_MARKER_FILENAME,
};

use crate::error::SuperalloyError;
use crate::hub::{
    adopt_cached_blob, find_hf_cache_blob, normalize_sha256_hex, AdoptedBlobReport,
    HubReuseProgress,
};

#[derive(Debug, Clone, Serialize)]
pub struct CachedModelSummary {
    pub model_key: String,
    pub entry_id: String,
    pub entry_dir: PathBuf,
    pub verified_marker_present: bool,
    pub core_id_hex: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct CacheVerificationResult {
    pub model_key: String,
    pub entry_id: String,
    pub ok: bool,
    pub error: Option<String>,
}

#[derive(Debug, Clone, Copy, Default, Serialize)]
pub struct GcReport {
    pub removed_blobs: usize,
    pub removed_staging_entries: usize,
    pub reclaimed_bytes: u64,
}

/// High-level manager over [`VerifiedBlobCache`].
#[derive(Debug, Clone)]
pub struct ModelCacheManager {
    cache: VerifiedBlobCache,
}

impl ModelCacheManager {
    pub fn open(root: impl AsRef<Path>) -> Result<Self, SuperalloyError> {
        Ok(Self {
            cache: VerifiedBlobCache::open(root)?,
        })
    }

    pub fn cache(&self) -> &VerifiedBlobCache {
        &self.cache
    }

    pub fn install(
        &self,
        model_key: &str,
        entry_id: &str,
        authorized: &AuthorizedCore,
    ) -> Result<CachedIngotEntry, SuperalloyError> {
        Ok(self.cache.install_authorized(model_key, entry_id, authorized)?)
    }

    /// List all model entries stored in `<cache>/models/<model_key>/<entry_id>`.
    pub fn list_models(&self) -> Result<Vec<CachedModelSummary>, SuperalloyError> {
        let mut out = Vec::new();
        let models_dir = self.cache.models_dir();
        if !models_dir.is_dir() {
            return Ok(out);
        }
        for model_ent in fs::read_dir(&models_dir)? {
            let model_ent = model_ent?;
            if !model_ent.file_type()?.is_dir() {
                continue;
            }
            let model_key = model_ent.file_name().to_string_lossy().into_owned();
            for entry_ent in fs::read_dir(model_ent.path())? {
                let entry_ent = entry_ent?;
                if !entry_ent.file_type()?.is_dir() {
                    continue;
                }
                let entry_id = entry_ent.file_name().to_string_lossy().into_owned();
                let entry_dir = entry_ent.path();
                let marker = entry_dir.join(VERIFIED_MARKER_FILENAME);
                let verified_marker_present = marker.is_file();
                let core_id_hex = if verified_marker_present {
                    fs::read_to_string(&marker)
                        .ok()
                        .and_then(|s| s.trim().strip_prefix("verified_core_id=").map(str::to_string))
                } else {
                    None
                };
                out.push(CachedModelSummary {
                    model_key: model_key.clone(),
                    entry_id,
                    entry_dir,
                    verified_marker_present,
                    core_id_hex,
                });
            }
        }
        out.sort_by(|a, b| (&a.model_key, &a.entry_id).cmp(&(&b.model_key, &b.entry_id)));
        Ok(out)
    }

    /// Re-verify every cached entry against `trust` (signatures + `.verified` marker + contracts).
    pub fn verify_all(
        &self,
        trust: &PublisherTrustStore,
    ) -> Result<Vec<CacheVerificationResult>, SuperalloyError> {
        let entries = self.list_models()?;
        let mut results = Vec::with_capacity(entries.len());
        for ent in entries {
            match self
                .cache
                .open_verified_entry(&ent.model_key, &ent.entry_id, trust)
            {
                Ok(_) => results.push(CacheVerificationResult {
                    model_key: ent.model_key,
                    entry_id: ent.entry_id,
                    ok: true,
                    error: None,
                }),
                Err(e) => results.push(CacheVerificationResult {
                    model_key: ent.model_key,
                    entry_id: ent.entry_id,
                    ok: false,
                    error: Some(e.to_string()),
                }),
            }
        }
        Ok(results)
    }

    /// Garbage-collect unreferenced blobs in `<cache>/blobs/` and stale entries in `<cache>/staging/`.
    pub fn gc(&self) -> Result<GcReport, SuperalloyError> {
        let mut report = GcReport::default();

        // 1. Collect all payload SHA-256 hex IDs referenced by any verified entry.
        let mut referenced_blobs: HashSet<String> = HashSet::new();
        for ent in self.list_models()? {
            if !ent.verified_marker_present {
                continue;
            }
            if let Ok(container) = IngotContainer::open(&ent.entry_dir) {
                for loc in &container.location_set().locations {
                    if loc.payload_id.len() == 32 {
                        referenced_blobs.insert(format!("{}.safetensors", hex::encode(&loc.payload_id)));
                    }
                }
            }
        }

        // 2. Remove unreferenced blob files.
        let blobs_dir = self.cache.blobs_dir();
        if blobs_dir.is_dir() {
            for ent in fs::read_dir(&blobs_dir)? {
                let ent = ent?;
                let name = ent.file_name().to_string_lossy().into_owned();
                if !referenced_blobs.contains(&name) && ent.file_type()?.is_file() {
                    let len = ent.metadata().map(|m| m.len()).unwrap_or(0);
                    if fs::remove_file(ent.path()).is_ok() {
                        report.removed_blobs += 1;
                        report.reclaimed_bytes += len;
                    }
                }
            }
        }

        // 3. Clean stale staging files/dirs.
        let staging_dir = self.cache.root().join("staging");
        if staging_dir.is_dir() {
            for ent in fs::read_dir(&staging_dir)? {
                let ent = ent?;
                let path = ent.path();
                let res = if ent.file_type()?.is_dir() {
                    fs::remove_dir_all(&path)
                } else {
                    fs::remove_file(&path)
                };
                if res.is_ok() {
                    report.removed_staging_entries += 1;
                }
            }
        }

        Ok(report)
    }

    /// Content-addressed blob destination (`<cache>/blobs/<sha256>.safetensors`) for a payload.
    pub fn blob_path_for_sha256(&self, sha256_hex: &str) -> Result<PathBuf, SuperalloyError> {
        let sha = normalize_sha256_hex(sha256_hex).ok_or_else(|| {
            SuperalloyError::Hub(format!(
                "SHA-256 `{sha256_hex}` must be exactly 64 hexadecimal characters"
            ))
        })?;
        Ok(self.cache.blobs_dir().join(format!("{sha}.safetensors")))
    }

    /// Adopt a shard from an existing Hugging Face cache into this cache's `blobs/` directory,
    /// preferring an APFS CoW `clonefile(2)` clone with atomic-copy fallback and streaming
    /// SHA-256 verification before publication. When `progress` is provided, reuse accounting
    /// for an adopted shard is accumulated into it.
    ///
    /// Returns `Ok(None)` when no matching blob exists in `hf_cache_root`.
    pub fn adopt_hf_cached_shard(
        &self,
        hf_cache_root: &Path,
        repo_id: &str,
        sha256_hex: &str,
        progress: Option<&mut HubReuseProgress>,
    ) -> Result<Option<AdoptedBlobReport>, SuperalloyError> {
        let Some(blob_path) = find_hf_cache_blob(hf_cache_root, repo_id, sha256_hex) else {
            return Ok(None);
        };
        let dest = self.blob_path_for_sha256(sha256_hex)?;
        let report = adopt_cached_blob(&blob_path, &dest, sha256_hex)?;
        if let Some(progress) = progress {
            progress.record_adopted(report.bytes, report.cow_cloned);
        }
        Ok(Some(report))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static SEQ: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(tag: &str) -> PathBuf {
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "superalloy_cache_test_{}_{}_{}",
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

    fn sha_hex(bytes: &[u8]) -> String {
        hex::encode(superalloy_ingot::sha256_bytes(bytes))
    }

    #[test]
    fn cache_manager_adopts_hf_cached_shards_with_cow_and_progress() {
        let root = temp_dir("hf_adopt");
        let _c = Cleanup(root.clone());
        let hf_root = root.join("hf_cache");
        let cache_root = root.join("verified_cache");

        let shard_a: Vec<u8> = (0..(4 * 1024 * 1024 + 19))
            .map(|i| ((i * 41 + 7) & 0xFF) as u8)
            .collect();
        let shard_b = b"second unchanged shard payload".to_vec();
        let sha_a = sha_hex(&shard_a);
        let sha_b = sha_hex(&shard_b);

        // Shard A lives under <hf_root>/hub/models--org--repo/blobs/<sha>;
        // shard B lives under <hf_root>/models--org--repo/blobs/<sha>.
        let blob_a = hf_root
            .join("hub")
            .join("models--org--repo")
            .join("blobs")
            .join(&sha_a);
        fs::create_dir_all(blob_a.parent().unwrap()).unwrap();
        fs::write(&blob_a, &shard_a).unwrap();
        let blob_b = hf_root
            .join("models--org--repo")
            .join("blobs")
            .join(&sha_b);
        fs::create_dir_all(blob_b.parent().unwrap()).unwrap();
        fs::write(&blob_b, &shard_b).unwrap();

        let mgr = ModelCacheManager::open(&cache_root).expect("open cache");
        assert_eq!(
            mgr.blob_path_for_sha256(&sha_a).unwrap(),
            cache_root.join("blobs").join(format!("{sha_a}.safetensors"))
        );
        assert!(mgr.blob_path_for_sha256("not-a-digest").is_err());

        let mut progress = HubReuseProgress::new();
        let report_a = mgr
            .adopt_hf_cached_shard(&hf_root, "org/repo", &sha_a, Some(&mut progress))
            .expect("adopt shard a")
            .expect("shard a cached");
        assert_eq!(report_a.bytes, shard_a.len() as u64);
        assert_eq!(report_a.cow_cloned, cfg!(target_os = "macos"));
        let dest_a = mgr.blob_path_for_sha256(&sha_a).unwrap();
        assert_eq!(fs::read(&dest_a).unwrap(), shard_a);

        // Second revision reuses shard B from the flat layout; re-adopting shard A with the
        // hub/ directory itself as cache root exercises that layout too.
        let report_b = mgr
            .adopt_hf_cached_shard(&hf_root, "org/repo", &sha_b, Some(&mut progress))
            .expect("adopt shard b")
            .expect("shard b cached");
        assert_eq!(report_b.bytes, shard_b.len() as u64);
        let dest_b = mgr.blob_path_for_sha256(&sha_b).unwrap();
        assert_eq!(fs::read(&dest_b).unwrap(), shard_b);

        // Re-adopting the same blob (another commit/revision) accumulates progress.
        let report_a2 = mgr
            .adopt_hf_cached_shard(
                &hf_root.join("hub"),
                "org/repo",
                &sha_a,
                Some(&mut progress),
            )
            .expect("re-adopt shard a")
            .expect("shard a cached");
        assert_eq!(report_a2.bytes, report_a.bytes);

        let expected_total = (shard_a.len() + shard_b.len() + shard_a.len()) as u64;
        assert_eq!(progress.reused_bytes, expected_total);
        assert_eq!(progress.downloaded_bytes, 0);
        assert_eq!(progress.total_bytes, expected_total);
        let cow_files = [report_a.cow_cloned, report_b.cow_cloned, report_a2.cow_cloned]
            .iter()
            .filter(|&&c| c)
            .count();
        assert_eq!(progress.cloned_files, cow_files);
        assert_eq!(progress.copied_files, 3 - cow_files);
        let summary = progress.summary();
        assert!(summary.contains("from local cache"), "{summary}");
        assert!(summary.contains("downloaded 0 B"), "{summary}");
        assert!(!mgr.list_models().unwrap().iter().any(|m| m.model_key == "org/repo"));

        // Missing blob returns None and does not alter progress.
        let before = progress;
        let absent = mgr
            .adopt_hf_cached_shard(&hf_root, "org/repo", &sha_hex(b"missing"), Some(&mut progress))
            .expect("missing is not an error");
        assert!(absent.is_none());
        assert_eq!(progress, before);

        // Without progress, adoption still succeeds and reports bytes.
        let report_no_progress = mgr
            .adopt_hf_cached_shard(&hf_root, "org/repo", &sha_b, None)
            .expect("adopt without progress")
            .expect("shard b cached");
        assert_eq!(report_no_progress.bytes, shard_b.len() as u64);

        // Invalid repo IDs never escape the cache root.
        assert!(mgr
            .adopt_hf_cached_shard(&hf_root, "../escape", &sha_a, None)
            .unwrap()
            .is_none());
    }
}
