//! Authenticated `PreparedWeightCatalog` inspection for `smelt rebuild`.
//!
//! Opens an existing signed `ingot` container (directory or packed), verifies its Ed25519
//! `ProtectedCore` envelope against an offline `publisher.json` trust store, verifies
//! payload SHA-256 digests via `superalloy-ingot`'s streaming `F_NOCACHE` hasher when
//! requested, and extracts lazy weight-slice descriptors for every `PersistentWeights`
//! allocation of the primary deployment rank.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

use prost::Message;
use serde::Serialize;
use sha2::{Digest, Sha256};
use superalloy_ingot::proto::{
    CoreBody, DeploymentBody, Initializer, PayloadDescriptor, RankBody, StorageClass,
};
use superalloy_ingot::safetensors::resolve_safe_relative_path;
use superalloy_ingot::{
    sha256_bytes, AuthorizedCore, CoreClaim, IngotContainer, PreparedContract,
    PublisherTrustStore, SafetensorsFile, VerifiedCore, VerifiedDeployment, INGOT_ALIGNMENT,
    SUPPORTED_PAYLOAD_FORMAT_VERSION,
};

use crate::error::CrucibleError;

/// Lazy descriptor of one verified `PersistentWeights` allocation backed by a safetensors slice.
#[derive(Debug, Clone, Serialize)]
pub struct VerifiedWeightEntry {
    pub allocation_id: u32,
    pub name: String,
    pub shard_path: PathBuf,
    pub byte_offset: u64,
    pub nbytes: u64,
    pub sha256_hex: String,
    pub storage_class: String,
    pub alignment: u64,
}

/// Verified deployment-scoped serving profile and weight catalog for weight reuse.
#[derive(Debug, Clone, Serialize)]
pub struct VerifiedCoreCatalog {
    pub core_id_hex: String,
    pub signer_fingerprint_hex: Option<String>,
    pub deployment_id: String,
    pub rank_index: u32,
    pub max_active_requests: u32,
    pub max_sequence_tokens: u64,
    pub prefill_chunk_size: u64,
    pub page_tokens: u64,
    pub weights: Vec<VerifiedWeightEntry>,
}

/// Open an exported `ingot`, authenticate its manifest (Ed25519 trust store when supplied,
/// or explicit `allow_untrusted_dev` structural-only dev mode), optionally verify every
/// declared payload's streaming SHA-256 digest, and extract weight slice descriptors.
pub fn inspect_authenticated_weights(
    ingot_dir: &Path,
    trust_store_path: Option<&Path>,
    verify_payload_hashes: bool,
    allow_untrusted_dev: bool,
) -> Result<VerifiedCoreCatalog, CrucibleError> {
    let container = IngotContainer::open(ingot_dir)?;
    let primary_data_start = container.primary().header().data_start;
    if (primary_data_start as usize) % INGOT_ALIGNMENT != 0 {
        return Err(CrucibleError::Contract(format!(
            "primary data_start {primary_data_start} is not {INGOT_ALIGNMENT}-byte aligned"
        )));
    }

    if let Some(trust_path) = trust_store_path {
        if !trust_path.is_file() {
            return Err(CrucibleError::InvalidArg(format!(
                "publisher trust store not found: `{}`",
                trust_path.display()
            )));
        }
        let trust = PublisherTrustStore::from_json_file(trust_path)?;
        let claim = CoreClaim::read(container.protected_core())?;
        let verified = VerifiedCore::verify_container(container, &trust)?;
        let authorized: AuthorizedCore =
            verified.authorize(&claim.namespace, verify_payload_hashes)?;
        build_catalog(
            authorized.container(),
            authorized.core_body(),
            authorized.deployments(),
            Some(claim.signer_fingerprint_hex),
        )
    } else if allow_untrusted_dev {
        let (core_body, deployments) =
            collect_untrusted_deployments(&container, verify_payload_hashes)?;
        build_catalog(&container, &core_body, &deployments, None)
    } else {
        Err(CrucibleError::InvalidArg(
            "trust_store_path is required unless allow_untrusted_dev is true".to_string(),
        ))
    }
}

fn collect_untrusted_deployments(
    container: &IngotContainer,
    verify_payload_hashes: bool,
) -> Result<(CoreBody, Vec<VerifiedDeployment>), CrucibleError> {
    let protected = container.protected_core();
    if protected.version != SUPPORTED_PAYLOAD_FORMAT_VERSION {
        return Err(CrucibleError::Contract(format!(
            "unsupported ProtectedCore version {} (expected {SUPPORTED_PAYLOAD_FORMAT_VERSION})",
            protected.version
        )));
    }
    if protected.signer.len() != 32 || protected.core_id.len() != 32 {
        return Err(CrucibleError::Contract(
            "ProtectedCore signer and core_id must be 32 bytes".to_string(),
        ));
    }
    let core_body =
        CoreBody::decode(protected.core_body.as_slice()).map_err(superalloy_ingot::IngotError::from)?;
    if core_body.format_version != SUPPORTED_PAYLOAD_FORMAT_VERSION {
        return Err(CrucibleError::Contract(format!(
            "unsupported CoreBody.format_version {}",
            core_body.format_version
        )));
    }
    if core_body.core_id.as_slice() != protected.core_id.as_slice() {
        return Err(CrucibleError::Contract(
            "CoreBody.core_id does not match ProtectedCore.core_id".to_string(),
        ));
    }

    let mut payload_lengths: HashMap<[u8; 32], u64> = HashMap::new();
    register_payloads(&mut payload_lengths, &core_body.payloads)?;

    if protected.deployments.len() != core_body.deployments.len() {
        return Err(CrucibleError::Contract(format!(
            "SignedDeployment count {} does not match CoreBody commitment count {}",
            protected.deployments.len(),
            core_body.deployments.len()
        )));
    }

    let mut seen_deployments: HashSet<u32> = HashSet::new();
    let mut deployments: Vec<VerifiedDeployment> = Vec::with_capacity(protected.deployments.len());
    let mut total_committed_ranks = 0usize;

    for signed_dep in &protected.deployments {
        if !seen_deployments.insert(signed_dep.index) {
            return Err(CrucibleError::Contract(format!(
                "duplicate SignedDeployment index {}",
                signed_dep.index
            )));
        }
        let commitment = core_body
            .deployments
            .get(signed_dep.index as usize)
            .ok_or_else(|| {
                CrucibleError::Contract(format!(
                    "SignedDeployment index {} out of bounds",
                    signed_dep.index
                ))
            })?;
        if sha256_bytes(&signed_dep.body).as_slice() != commitment.body_digest.as_slice() {
            return Err(CrucibleError::Contract(format!(
                "DeploymentBody `{}` digest mismatch",
                commitment.deployment_id
            )));
        }
        let dep_body = DeploymentBody::decode(signed_dep.body.as_slice())
            .map_err(superalloy_ingot::IngotError::from)?;
        if dep_body.deployment_id != commitment.deployment_id {
            return Err(CrucibleError::Contract(format!(
                "DeploymentBody id `{}` mismatches CoreBody commitment `{}`",
                dep_body.deployment_id, commitment.deployment_id
            )));
        }
        let serving = dep_body.contract.clone().ok_or_else(|| {
            CrucibleError::Contract(format!(
                "deployment `{}` missing ServingContract",
                dep_body.deployment_id
            ))
        })?;
        register_payloads(&mut payload_lengths, &dep_body.payloads)?;

        let mut seen_ranks: HashSet<u32> = HashSet::new();
        let mut ranks: Vec<RankBody> = Vec::new();
        for signed_rank in protected
            .ranks
            .iter()
            .filter(|r| r.deployment == signed_dep.index)
        {
            if !seen_ranks.insert(signed_rank.rank) {
                return Err(CrucibleError::Contract(format!(
                    "duplicate SignedRank {} in deployment `{}`",
                    signed_rank.rank, dep_body.deployment_id
                )));
            }
            let rank_commit = dep_body
                .ranks
                .iter()
                .find(|rc| rc.rank == signed_rank.rank)
                .ok_or_else(|| {
                    CrucibleError::Contract(format!(
                        "SignedRank {} has no commitment in deployment `{}`",
                        signed_rank.rank, dep_body.deployment_id
                    ))
                })?;
            if sha256_bytes(&signed_rank.body).as_slice() != rank_commit.body_digest.as_slice() {
                return Err(CrucibleError::Contract(format!(
                    "RankBody {} digest mismatch",
                    signed_rank.rank
                )));
            }
            let rank_body = RankBody::decode(signed_rank.body.as_slice())
                .map_err(superalloy_ingot::IngotError::from)?;
            if rank_body.rank != signed_rank.rank
                || rank_body.deployment_id != dep_body.deployment_id
            {
                return Err(CrucibleError::Contract(format!(
                    "RankBody header mismatch for rank {} in deployment `{}`",
                    signed_rank.rank, dep_body.deployment_id
                )));
            }
            register_payloads(&mut payload_lengths, &rank_body.payloads)?;
            let prepared = PreparedContract::new(
                serving.clone(),
                rank_body.allocations.clone(),
                rank_body.initializers.clone(),
            );
            prepared.validate()?;
            ranks.push(rank_body);
        }
        if ranks.len() != dep_body.ranks.len() {
            return Err(CrucibleError::Contract(format!(
                "deployment `{}` missing signed ranks ({} present, {} committed)",
                dep_body.deployment_id,
                ranks.len(),
                dep_body.ranks.len()
            )));
        }
        total_committed_ranks += dep_body.ranks.len();
        deployments.push(VerifiedDeployment {
            deployment: dep_body,
            ranks,
        });
    }

    if protected.ranks.len() != total_committed_ranks {
        return Err(CrucibleError::Contract(format!(
            "SignedRank count {} does not match total committed ranks {}",
            protected.ranks.len(),
            total_committed_ranks
        )));
    }

    for (pid, expected_len) in &payload_lengths {
        let actual_len = container.payload_len(pid)?;
        if actual_len != *expected_len {
            return Err(CrucibleError::Contract(format!(
                "payload {} length mismatch: container has {actual_len}, expected {expected_len}",
                hex::encode(pid)
            )));
        }
        if verify_payload_hashes {
            let actual_hash = container.hash_payload(pid)?;
            if actual_hash != *pid {
                return Err(CrucibleError::Contract(format!(
                    "payload {} SHA-256 mismatch (tampered bytes)",
                    hex::encode(pid)
                )));
            }
        }
    }

    Ok((core_body, deployments))
}

fn register_payloads(
    map: &mut HashMap<[u8; 32], u64>,
    descs: &[PayloadDescriptor],
) -> Result<(), CrucibleError> {
    for desc in descs {
        let id: [u8; 32] = desc.id.as_slice().try_into().map_err(|_| {
            CrucibleError::Contract("PayloadDescriptor.id must be 32 bytes".to_string())
        })?;
        if let Some(prev) = map.get(&id) {
            if *prev != desc.nbytes {
                return Err(CrucibleError::Contract(format!(
                    "conflicting lengths for payload {}: {prev} vs {}",
                    hex::encode(id),
                    desc.nbytes
                )));
            }
        } else {
            map.insert(id, desc.nbytes);
        }
    }
    Ok(())
}

fn build_catalog(
    container: &IngotContainer,
    core_body: &CoreBody,
    deployments: &[VerifiedDeployment],
    signer_fingerprint_hex: Option<String>,
) -> Result<VerifiedCoreCatalog, CrucibleError> {
    let deployment = deployments.first().ok_or_else(|| {
        CrucibleError::Contract("ingot contains no deployments".to_string())
    })?;
    let serving = deployment.deployment.contract.as_ref().ok_or_else(|| {
        CrucibleError::Contract(format!(
            "deployment `{}` missing ServingContract",
            deployment.deployment.deployment_id
        ))
    })?;
    let rank_body = deployment
        .ranks
        .iter()
        .min_by_key(|r| r.rank)
        .ok_or_else(|| {
            CrucibleError::Contract(format!(
                "deployment `{}` contains no rank bodies",
                deployment.deployment.deployment_id
            ))
        })?;
    let max_active_requests = u32::try_from(serving.max_active).map_err(|_| {
        CrucibleError::Contract(format!(
            "ServingContract.max_active {} exceeds u32",
            serving.max_active
        ))
    })?;

    let location_map = build_location_map(container)?;
    let mut weights: Vec<VerifiedWeightEntry> = Vec::new();

    for alloc in &rank_body.allocations {
        if StorageClass::try_from(alloc.storage_class) != Ok(StorageClass::PersistentWeights) {
            continue;
        }
        let initializer = primary_initializer(rank_body, alloc.id, &alloc.name)?;
        let slice = initializer
            .source
            .as_ref()
            .and_then(|use_| use_.slice.as_ref())
            .ok_or_else(|| {
                CrucibleError::Contract(format!(
                    "persistent weight allocation `{}` initializer missing source slice",
                    alloc.name
                ))
            })?;
        let pid: [u8; 32] = slice.payload_id.as_slice().try_into().map_err(|_| {
            CrucibleError::Contract(format!(
                "persistent weight allocation `{}` payload_id must be 32 bytes",
                alloc.name
            ))
        })?;
        let (file, tensor) = location_map.get(&pid).ok_or_else(|| {
            CrucibleError::Contract(format!(
                "missing payload location for {} (allocation `{}`)",
                hex::encode(pid),
                alloc.name
            ))
        })?;
        let (shard_path, data_start, entry_offset, entry_len) =
            resolve_shard_tensor(container, file, tensor)?;
        let slice_end = slice.offset.checked_add(slice.nbytes).ok_or_else(|| {
            CrucibleError::Contract(format!(
                "payload slice offset overflow in allocation `{}`",
                alloc.name
            ))
        })?;
        if slice_end > entry_len {
            return Err(CrucibleError::Contract(format!(
                "payload slice [{}, {slice_end}) exceeds tensor `{tensor}` length {entry_len}",
                slice.offset
            )));
        }
        let byte_offset = data_start
            .checked_add(entry_offset)
            .and_then(|v| v.checked_add(slice.offset))
            .ok_or_else(|| {
                CrucibleError::Contract(format!(
                    "shard byte offset overflow in allocation `{}`",
                    alloc.name
                ))
            })?;
        let sha256_hex = if slice.offset == 0 && slice.nbytes == entry_len {
            hex::encode(pid)
        } else {
            hash_shard_slice(&shard_path, tensor, slice.offset, slice.nbytes)?
        };
        weights.push(VerifiedWeightEntry {
            allocation_id: alloc.id,
            name: alloc.name.clone(),
            shard_path,
            byte_offset,
            nbytes: slice.nbytes,
            sha256_hex,
            storage_class: "persistent_weights".to_string(),
            alignment: alloc.alignment,
        });
    }

    Ok(VerifiedCoreCatalog {
        core_id_hex: hex::encode(&core_body.core_id),
        signer_fingerprint_hex,
        deployment_id: deployment.deployment.deployment_id.clone(),
        rank_index: rank_body.rank,
        max_active_requests,
        max_sequence_tokens: serving.max_sequence_tokens,
        prefill_chunk_size: serving.prefill_chunk_size,
        page_tokens: serving.page_tokens,
        weights,
    })
}

fn primary_initializer<'a>(
    rank_body: &'a RankBody,
    allocation_id: u32,
    allocation_name: &str,
) -> Result<&'a Initializer, CrucibleError> {
    rank_body
        .initializers
        .iter()
        .filter(|init| init.allocation_id == allocation_id)
        .min_by_key(|init| init.destination_offset)
        .ok_or_else(|| {
            CrucibleError::Contract(format!(
                "persistent weight allocation `{allocation_name}` (id {allocation_id}) has no initializer backing payload"
            ))
        })
}

fn build_location_map(
    container: &IngotContainer,
) -> Result<HashMap<[u8; 32], (String, String)>, CrucibleError> {
    let mut map = HashMap::new();
    for loc in &container.location_set().locations {
        let id: [u8; 32] = loc.payload_id.as_slice().try_into().map_err(|_| {
            CrucibleError::Contract("PayloadLocation.payload_id must be 32 bytes".to_string())
        })?;
        if map
            .insert(id, (loc.file.clone(), loc.tensor.clone()))
            .is_some()
        {
            return Err(CrucibleError::Contract(format!(
                "duplicate payload location for {}",
                hex::encode(id)
            )));
        }
    }
    Ok(map)
}

fn resolve_shard_tensor(
    container: &IngotContainer,
    file: &str,
    tensor: &str,
) -> Result<(PathBuf, u64, u64, u64), CrucibleError> {
    if file.is_empty() {
        let primary = container.primary();
        let entry = primary.header().tensor(tensor).ok_or_else(|| {
            CrucibleError::Contract(format!(
                "primary container missing declared tensor `{tensor}`"
            ))
        })?;
        Ok((
            primary.path().to_path_buf(),
            primary.header().data_start,
            entry.offset,
            entry.len,
        ))
    } else {
        let path = resolve_safe_relative_path(container.root_dir(), file)?;
        let sf = SafetensorsFile::open(&path)?;
        let entry = sf.header().tensor(tensor).ok_or_else(|| {
            CrucibleError::Contract(format!(
                "companion `{file}` missing declared tensor `{tensor}`"
            ))
        })?;
        Ok((
            path,
            sf.header().data_start,
            entry.offset,
            entry.len,
        ))
    }
}

fn hash_shard_slice(
    shard_path: &Path,
    tensor: &str,
    offset: u64,
    nbytes: u64,
) -> Result<String, CrucibleError> {
    let sf = SafetensorsFile::open(shard_path)?;
    const CHUNK: usize = 4 * 1024 * 1024;
    let cap = usize::try_from(nbytes)
        .map_err(|_| CrucibleError::Contract("weight slice length exceeds usize".to_string()))?
        .min(CHUNK)
        .max(1);
    let mut buf = vec![0u8; cap];
    let mut hasher = Sha256::new();
    let mut consumed: u64 = 0;
    while consumed < nbytes {
        let take = ((nbytes - consumed) as usize).min(buf.len());
        sf.read_tensor_slice_into(tensor, offset + consumed, &mut buf[..take])?;
        hasher.update(&buf[..take]);
        consumed += take as u64;
    }
    Ok(hex::encode(hasher.finalize()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::export::{export_ingot_native, generate_ed25519_keypair_native};
    use serde_json::json;
    use std::collections::BTreeMap;
    use std::fs;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_SEQ: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(tag: &str) -> PathBuf {
        let id = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "superalloy_crucible_rebuild_test_{}_{}_{}",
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

    fn sample_contract_json() -> String {
        json!({
            "model_id": "org/test-dense-unit",
            "identity": "test-dense-unit-v1",
            "execution_abi": 6,
            "model_contract_version": 3,
            "payload_format_version": 2,
            "vocab": {
                "vocabulary": 1024,
                "input_vocabulary": 1024,
                "rejected_tokens": []
            },
            "sampling_defaults": {
                "temperature": 0.7,
                "top_k": 40,
                "top_p": 0.95,
                "min_p": 0.0,
                "repetition_penalty": 1.0,
                "presence_penalty": 0.0,
                "frequency_penalty": 0.0,
                "temperature_bounds": {"min": 0.1, "max": 2.0}
            },
            "vision": {
                "feature_slots": 0,
                "features_per_request": 0,
                "max_images": 0,
                "patches_per_feature": 0,
                "patch_capacities": []
            },
            "frontend": {
                "tools": {"kind": 1, "wrapping_newlines": 1, "tag_separator": "\n"},
                "reasoning": {"kind": 1, "open": "<think>", "close": "</think>", "wrapping_newlines": 0, "terminal_markers": []},
                "position_dimensions": 1,
                "assistant_marker": "<|assistant|>",
                "message_end_markers": ["<|im_end|>"]
            },
            "cache_geometry": {
                "page_tokens": 64,
                "planes": [
                    {"name": "kv.layer0.k", "unit_bytes": 4096},
                    {"name": "kv.layer0.v", "unit_bytes": 4096}
                ],
                "row_plane_name": "state.continuation_pool",
                "row_bytes": 512
            },
            "continuation": {
                "row_bytes": 512,
                "state_rows_per_request": 1,
                "regions": [
                    {"name": "final_hidden", "offset_bytes": 0, "size_bytes": 256}
                ]
            },
            "max_active": 4,
            "max_sequence_tokens": 8192,
            "prefill_chunk_size": 128,
            "page_tokens": 64,
            "completion_token_capacity": 0,
            "allocations": [
                {
                    "id": 1,
                    "name": "w.scale",
                    "storage_class": "persistent_weights",
                    "nbytes": 16384,
                    "alignment": 16384,
                    "payload_name": "w.scale"
                },
                {
                    "id": 2,
                    "name": "retained.input",
                    "storage_class": "retained_storage",
                    "nbytes": 4096,
                    "alignment": 256
                },
                {
                    "id": 3,
                    "name": "scratch.arena",
                    "storage_class": "scratch_arena",
                    "nbytes": 4096,
                    "alignment": 256
                },
                {
                    "id": 4,
                    "name": "retained.output",
                    "storage_class": "retained_storage",
                    "nbytes": 4096,
                    "alignment": 256
                },
                {
                    "id": 5,
                    "name": "state.continuation_pool",
                    "storage_class": "retained_storage",
                    "nbytes": 0,
                    "alignment": 256,
                    "sizing": {"group": "state_rows", "unit_bytes": 512, "maximum": 32}
                },
                {
                    "id": 6,
                    "name": "kv.layer0.k",
                    "storage_class": "retained_storage",
                    "nbytes": 0,
                    "alignment": 16384,
                    "sizing": {"group": "kv_pages", "unit_bytes": 4096, "maximum": 64}
                }
            ],
            "graphs": [
                {
                    "name": "decode_b1",
                    "kind": "decode",
                    "batch_capacity": 1,
                    "token_capacity": 1,
                    "prefill_capacity": 0,
                    "state_rows_per_request": 1,
                    "arg_bindings": [
                        {"slot": 0, "allocation_id": 1, "byte_offset": 0},
                        {"slot": 1, "allocation_id": 2, "byte_offset": 0},
                        {"slot": 2, "allocation_id": 3, "byte_offset": 0},
                        {"slot": 3, "allocation_id": 4, "byte_offset": 0}
                    ]
                }
            ]
        })
        .to_string()
    }

    fn write_trust_store(path: &Path, namespace: &str, pk_hex: &str) {
        let doc = json!([{
            "name": "Test Publisher",
            "namespace": namespace,
            "public_key": pk_hex,
            "development": false
        }]);
        fs::write(path, serde_json::to_vec_pretty(&doc).unwrap()).expect("write trust store");
    }

    fn export_test_ingot(dir: &Path, sk_hex: &str) -> Vec<u8> {
        let payload: Vec<u8> = (0..16_384)
            .map(|i| ((i * 29 + 7) & 0xFF) as u8)
            .collect();
        let mut payloads = BTreeMap::new();
        payloads.insert("w.scale".to_string(), payload.clone());
        let out_dir = dir.join("signed_ingot");
        export_ingot_native(
            &sample_contract_json(),
            &payloads,
            None,
            &out_dir,
            "directory",
            Some(sk_hex),
            Some("superalloy-test"),
            None,
            None,
        )
        .expect("export signed directory ingot");
        payload
    }

    #[test]
    fn inspect_verifies_signed_ingot_and_rejects_untrusted_or_tampered() {
        let dir = temp_dir("authenticated");
        let _cleanup = Cleanup(dir.clone());

        let (sk_hex, pk_hex) = generate_ed25519_keypair_native().expect("keypair");
        let (_, other_pk_hex) = generate_ed25519_keypair_native().expect("other keypair");
        let payload = export_test_ingot(&dir, &sk_hex);
        let ingot_dir = dir.join("signed_ingot");
        let trust_path = dir.join("publisher.json");
        write_trust_store(&trust_path, "superalloy-test", &pk_hex);

        let catalog = inspect_authenticated_weights(&ingot_dir, Some(&trust_path), true, false)
            .expect("authenticated inspection must pass");
        assert_eq!(catalog.deployment_id, "apple10-metal4-tp1");
        assert_eq!(catalog.rank_index, 0);
        assert_eq!(catalog.max_active_requests, 4);
        assert_eq!(catalog.max_sequence_tokens, 8192);
        assert_eq!(catalog.prefill_chunk_size, 128);
        assert_eq!(catalog.page_tokens, 64);
        assert_eq!(catalog.core_id_hex.len(), 64);
        assert_eq!(
            catalog.signer_fingerprint_hex.as_deref().map(str::len),
            Some(64)
        );
        assert_eq!(catalog.weights.len(), 1);
        let entry = &catalog.weights[0];
        assert_eq!(entry.allocation_id, 1);
        assert_eq!(entry.name, "w.scale");
        assert_eq!(entry.nbytes, 16_384);
        assert_eq!(entry.alignment, 16_384);
        assert_eq!(entry.storage_class, "persistent_weights");
        assert!(entry.shard_path.is_file());
        assert_ne!(entry.byte_offset, 0);
        assert_eq!(entry.sha256_hex, hex::encode(sha256_bytes(&payload)));

        // Missing trust store is rejected unless explicit dev mode is requested.
        assert!(inspect_authenticated_weights(&ingot_dir, None, true, false).is_err());
        let dev_catalog = inspect_authenticated_weights(&ingot_dir, None, true, true)
            .expect("explicit dev mode must verify structure and payload hashes");
        assert!(dev_catalog.signer_fingerprint_hex.is_none());
        assert_eq!(dev_catalog.weights.len(), 1);

        // Supplied but missing trust store path fails closed.
        let missing_trust = dir.join("does_not_exist.json");
        assert!(inspect_authenticated_weights(&ingot_dir, Some(&missing_trust), true, false).is_err());
        assert!(inspect_authenticated_weights(&ingot_dir, Some(&missing_trust), true, true).is_err());

        // Wrong publisher key in trust store is rejected.
        let wrong_trust = dir.join("wrong_publisher.json");
        write_trust_store(&wrong_trust, "superalloy-test", &other_pk_hex);
        assert!(inspect_authenticated_weights(&ingot_dir, Some(&wrong_trust), true, false).is_err());

        // Tampering a weight payload byte fails SHA-256 verification.
        let mut raw = fs::read(&entry.shard_path).expect("read shard");
        let off = usize::try_from(entry.byte_offset).unwrap();
        raw[off] ^= 0xFF;
        fs::write(&entry.shard_path, &raw).expect("write tampered shard");
        let err = inspect_authenticated_weights(&ingot_dir, Some(&trust_path), true, false)
            .expect_err("tampered weight payload must be rejected");
        assert!(
            err.to_string().contains("tampered") || err.to_string().contains("SHA-256"),
            "unexpected error: {err}"
        );
        let err_dev = inspect_authenticated_weights(&ingot_dir, None, true, true)
            .expect_err("tampered payload must fail in dev mode too");
        assert!(
            err_dev.to_string().contains("tampered") || err_dev.to_string().contains("SHA-256"),
            "unexpected error: {err_dev}"
        );
    }
}
