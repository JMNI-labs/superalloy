//! Contract JSON -> Protobuf `PreparedContract` translation, 16 KiB-aligned `.safetensors`
//! `ingot` export (directory & packed forms) with embedded zstd-chunked `MTL4Archive` and
//! Ed25519 `ProtectedCore` signing, plus strict Rust `superalloy-ingot` verification.

use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

use ed25519_dalek::{SigningKey, VerifyingKey};
use prost::Message;
use serde::Serialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use superalloy_ingot::proto::{
    AdapterBaseSpan, AdapterInfo, Allocation, AllocationOffset, ArgBinding, ArgBindingTarget,
    AudioPcmFormat, CacheGeometry, CompletionCursor, ContinuationLayout, CoreBody,
    CoreParameterSpec, DefaultSamplingParameters, DeploymentBody, DiffusionContract,
    DynamicCapacityGroup, DynamicSizing, EmbeddingTableDesc, ExecutableKind, FrontendAsset,
    FrontendContract, GraphContract, ImageLayoutKind, ImagePreprocessorKind, Initializer,
    InputIndexing, IterationBounds, MediaBucketSpec, MediaModality, MediaPixelFormat, PagePlane,
    PayloadDescriptor, PayloadRole, PayloadSlice, PayloadUse, ProgramKind, PublisherMetadata,
    RankBody, ReasoningParser, ReasoningParserKind, RelocationKind, SamplingFloatRange,
    SamplingIntRange, SamplingRanges, ScalePlaneDescriptor, ServingContract, SpeculativeContract,
    StartupTuningProgram, StateAccess, StateAccessKind, StateRegion, StorageClass, TensorDType,
    TensorDescriptor, TieredSlabDesc, ToolParser, ToolParserKind, TunedBinding, TypedRelocation,
    ValueBinding, ValueSource, VisionCapacity, VocabContract,
};
use superalloy_ingot::{
    build_inspect_report, cache_geometry_fingerprint, collective_dtype_element_bytes,
    compute_base_span_metadata_commitment, encode_executable, key_fingerprint,
    resolve_completion_token_capacity, sha256_bytes, sign_protected_core,
    verify_and_decode_executable, write_directory_ingot, write_packed_ingot, AdapterInspect,
    ContainerForm, CoreClaim, EncodedExecutable, IngotContainer, NamedPayload, PreparedContract,
    PublisherProfile, PublisherTrustStore, SpeculativeInspect, VerifiedCore, COLLECTIVE_OP_KINDS,
    INGOT_ALIGNMENT, SUPPORTED_PAYLOAD_FORMAT_VERSION,
};

use crate::error::CrucibleError;

/// Generate a fresh Ed25519 keypair using OS CSPRNG (`arc4random_buf` on macOS).
/// Returns `(signing_key_hex, verifying_key_hex)` (each 64 lowercase hex chars = 32 bytes).
pub fn generate_ed25519_keypair_native() -> Result<(String, String), CrucibleError> {
    let mut seed = [0u8; 32];
    fill_os_random(&mut seed)?;
    let signing_key = SigningKey::from_bytes(&seed);
    let verifying_key = signing_key.verifying_key();
    Ok((
        hex::encode(signing_key.to_bytes()),
        hex::encode(verifying_key.to_bytes()),
    ))
}

fn fill_os_random(buf: &mut [u8]) -> Result<(), CrucibleError> {
    #[cfg(target_os = "macos")]
    {
        unsafe extern "C" {
            fn arc4random_buf(buf: *mut libc::c_void, nbytes: libc::size_t);
        }
        // SAFETY: `buf` is a valid mutable byte slice of length `buf.len()`.
        unsafe {
            arc4random_buf(buf.as_mut_ptr().cast::<libc::c_void>(), buf.len());
        }
        Ok(())
    }
    #[cfg(not(target_os = "macos"))]
    {
        use std::io::Read;
        let mut f = fs::File::open("/dev/urandom")
            .map_err(|e| CrucibleError::io("open /dev/urandom", e))?;
        f.read_exact(buf)
            .map_err(|e| CrucibleError::io("read /dev/urandom", e))?;
        Ok(())
    }
}

/// Summary returned by `export_ingot`.
#[derive(Debug, Clone, Serialize)]
pub struct ExportIngotReport {
    pub output_path: String,
    pub output_format: String,
    pub core_id_hex: String,
    pub contract_sha256: String,
    pub deployment_id: String,
    pub publisher_namespace: String,
    pub public_key_hex: String,
    pub signer_fingerprint_hex: String,
    pub ephemeral_dev_key: bool,
    pub payload_count: usize,
    pub payload_ids: BTreeMap<String, String>,
    pub has_mtl4_archive: bool,
    pub archive_raw_nbytes: u64,
    pub archive_compressed_nbytes: u64,
    pub archive_chunk_count: usize,
    pub has_program_bundle: bool,
    pub program_bundle_raw_nbytes: u64,
    pub program_bundle_compressed_nbytes: u64,
    pub program_bundle_chunk_count: usize,
    pub asset_count: usize,
    pub alignment_bytes: usize,
}

/// Validate that `program_bundle_json` conforms to `SerializedProgramBundle` (`version == 1`).
fn validate_program_bundle_json(raw_json: &str) -> Result<Vec<u8>, CrucibleError> {
    let val: Value = serde_json::from_str(raw_json)?;
    let obj = val.as_object().ok_or_else(|| {
        CrucibleError::Contract("program_bundle_json root must be a JSON object".to_string())
    })?;
    let version = obj.get("version").and_then(Value::as_u64).ok_or_else(|| {
        CrucibleError::Contract("program_bundle_json missing uint `version`".to_string())
    })?;
    if version != 1 {
        return Err(CrucibleError::Contract(format!(
            "unsupported program_bundle_json version {version} (expected 1)"
        )));
    }
    let pipelines = obj.get("pipelines").and_then(Value::as_array).ok_or_else(|| {
        CrucibleError::Contract("program_bundle_json missing array `pipelines`".to_string())
    })?;
    for (idx, p) in pipelines.iter().enumerate() {
        let pobj = p.as_object().ok_or_else(|| {
            CrucibleError::Contract(format!("program_bundle.pipelines[{idx}] must be an object"))
        })?;
        if pobj.get("fn_name").and_then(Value::as_str).is_none_or(str::is_empty) {
            return Err(CrucibleError::Contract(format!(
                "program_bundle.pipelines[{idx}] missing non-empty `fn_name`"
            )));
        }
        if pobj.get("archive_label").and_then(Value::as_str).is_none() {
            return Err(CrucibleError::Contract(format!(
                "program_bundle.pipelines[{idx}] missing string `archive_label`"
            )));
        }
    }
    let programs = obj.get("programs").and_then(Value::as_array).ok_or_else(|| {
        CrucibleError::Contract("program_bundle_json missing array `programs`".to_string())
    })?;
    for (idx, prog) in programs.iter().enumerate() {
        let pobj = prog.as_object().ok_or_else(|| {
            CrucibleError::Contract(format!("program_bundle.programs[{idx}] must be an object"))
        })?;
        if pobj.get("name").and_then(Value::as_str).is_none_or(str::is_empty) {
            return Err(CrucibleError::Contract(format!(
                "program_bundle.programs[{idx}] missing non-empty `name`"
            )));
        }
        let ops = pobj.get("ops").and_then(Value::as_array).ok_or_else(|| {
            CrucibleError::Contract(format!("program_bundle.programs[{idx}] missing array `ops`"))
        })?;
        for (op_idx, op) in ops.iter().enumerate() {
            let tag = op
                .as_object()
                .and_then(|m| m.get("op"))
                .and_then(Value::as_str)
                .ok_or_else(|| {
                    CrucibleError::Contract(format!(
                        "program_bundle.programs[{idx}].ops[{op_idx}] missing `op` tag"
                    ))
                })?;
            match tag {
                "compute_dispatch" | "buffer_copy" | "buffer_fill" => {}
                "compute_dispatch_indirect" => {
                    let op_obj = op.as_object().unwrap();
                    if op_obj
                        .get("indirect_allocation_id")
                        .and_then(Value::as_u64)
                        .is_none()
                    {
                        return Err(CrucibleError::Contract(format!(
                            "program_bundle.programs[{idx}].ops[{op_idx}] compute_dispatch_indirect missing uint `indirect_allocation_id`"
                        )));
                    }
                    if let Some(off) = op_obj.get("indirect_offset").and_then(Value::as_u64) {
                        if off % 4 != 0 {
                            return Err(CrucibleError::Contract(format!(
                                "program_bundle.programs[{idx}].ops[{op_idx}] indirect_offset {off} must be 4-byte aligned"
                            )));
                        }
                    }
                }
                "collective" => {
                    let op_obj = op.as_object().unwrap();
                    let kind = op_obj.get("kind").and_then(Value::as_str).ok_or_else(|| {
                        CrucibleError::Contract(format!(
                            "program_bundle.programs[{idx}].ops[{op_idx}] collective missing string `kind`"
                        ))
                    })?;
                    if !COLLECTIVE_OP_KINDS.contains(&kind) {
                        return Err(CrucibleError::Contract(format!(
                            "program_bundle.programs[{idx}].ops[{op_idx}] unknown collective kind `{kind}`"
                        )));
                    }
                    let dtype = op_obj.get("dtype").and_then(Value::as_str).ok_or_else(|| {
                        CrucibleError::Contract(format!(
                            "program_bundle.programs[{idx}].ops[{op_idx}] collective missing string `dtype`"
                        ))
                    })?;
                    let elem_bytes = collective_dtype_element_bytes(dtype).ok_or_else(|| {
                        CrucibleError::Contract(format!(
                            "program_bundle.programs[{idx}].ops[{op_idx}] unknown collective dtype `{dtype}`"
                        ))
                    })? as u64;
                    if op_obj.get("src_allocation_id").and_then(Value::as_u64).is_none()
                        || op_obj.get("dst_allocation_id").and_then(Value::as_u64).is_none()
                    {
                        return Err(CrucibleError::Contract(format!(
                            "program_bundle.programs[{idx}].ops[{op_idx}] collective missing `src_allocation_id` or `dst_allocation_id`"
                        )));
                    }
                    let src_offset = match op_obj.get("src_offset") {
                        None => 0u64,
                        Some(v) => v.as_u64().ok_or_else(|| {
                            CrucibleError::Contract(format!(
                                "program_bundle.programs[{idx}].ops[{op_idx}] collective `src_offset` must be a non-negative integer"
                            ))
                        })?,
                    };
                    let dst_offset = match op_obj.get("dst_offset") {
                        None => 0u64,
                        Some(v) => v.as_u64().ok_or_else(|| {
                            CrucibleError::Contract(format!(
                                "program_bundle.programs[{idx}].ops[{op_idx}] collective `dst_offset` must be a non-negative integer"
                            ))
                        })?,
                    };
                    let byte_len = op_obj.get("byte_len").and_then(Value::as_u64).ok_or_else(|| {
                        CrucibleError::Contract(format!(
                            "program_bundle.programs[{idx}].ops[{op_idx}] collective missing uint `byte_len`"
                        ))
                    })?;
                    if byte_len == 0 || (byte_len % elem_bytes) != 0 {
                        return Err(CrucibleError::Contract(format!(
                            "program_bundle.programs[{idx}].ops[{op_idx}] collective byte_len {byte_len} must be positive and a multiple of {elem_bytes}"
                        )));
                    }
                    let effective_dst_bytes = match op_obj.get("dst_byte_len") {
                        None => byte_len,
                        Some(v) => {
                            let d = v.as_u64().ok_or_else(|| {
                                CrucibleError::Contract(format!(
                                    "program_bundle.programs[{idx}].ops[{op_idx}] collective `dst_byte_len` must be a non-negative integer"
                                ))
                            })?;
                            if d == 0 { byte_len } else { d }
                        }
                    };
                    if (effective_dst_bytes % elem_bytes) != 0 {
                        return Err(CrucibleError::Contract(format!(
                            "program_bundle.programs[{idx}].ops[{op_idx}] collective dst_byte_len {effective_dst_bytes} must be a multiple of {elem_bytes}"
                        )));
                    }
                    if src_offset.checked_add(byte_len).is_none()
                        || dst_offset.checked_add(effective_dst_bytes).is_none()
                    {
                        return Err(CrucibleError::Contract(format!(
                            "program_bundle.programs[{idx}].ops[{op_idx}] collective offset + length overflows u64"
                        )));
                    }
                    let barrier_before = match op_obj.get("barrier_before") {
                        None => 0u64,
                        Some(v) => v.as_u64().ok_or_else(|| {
                            CrucibleError::Contract(format!(
                                "program_bundle.programs[{idx}].ops[{op_idx}] collective `barrier_before` must be 0"
                            ))
                        })?,
                    };
                    if barrier_before != 0 {
                        return Err(CrucibleError::Contract(format!(
                            "program_bundle.programs[{idx}].ops[{op_idx}] collective must set barrier_before=0 (got {barrier_before})"
                        )));
                    }
                }
                other => {
                    return Err(CrucibleError::Contract(format!(
                        "program_bundle.programs[{idx}].ops[{op_idx}] unknown op `{other}`"
                    )));
                }
            }
        }
    }
    Ok(serde_json::to_vec(&val)?)
}

/// Export a validated, signed 16 KiB-aligned `ingot` container (`directory` or `packed` form).
#[allow(clippy::too_many_arguments)]
pub fn export_ingot_native(
    contract_json: &str,
    payloads: &BTreeMap<String, Vec<u8>>,
    archive_path: Option<&Path>,
    output_path: &Path,
    output_format: &str,
    signing_key_hex: Option<&str>,
    publisher_id: Option<&str>,
    program_bundle_json: Option<&str>,
    frontend_assets: Option<&BTreeMap<String, Vec<u8>>>,
) -> Result<ExportIngotReport, CrucibleError> {
    export_ingot_native_with_speculative(
        contract_json,
        payloads,
        archive_path,
        output_path,
        output_format,
        signing_key_hex,
        publisher_id,
        program_bundle_json,
        frontend_assets,
        None,
    )
}

/// Export a validated, signed 16 KiB-aligned `ingot` container with an optional explicit
/// [`SpeculativeContract`] JSON override (backward-compatible extension of `export_ingot_native`).
#[allow(clippy::too_many_arguments)]
pub fn export_ingot_native_with_speculative(
    contract_json: &str,
    payloads: &BTreeMap<String, Vec<u8>>,
    archive_path: Option<&Path>,
    output_path: &Path,
    output_format: &str,
    signing_key_hex: Option<&str>,
    publisher_id: Option<&str>,
    program_bundle_json: Option<&str>,
    frontend_assets: Option<&BTreeMap<String, Vec<u8>>>,
    speculative_json: Option<&str>,
) -> Result<ExportIngotReport, CrucibleError> {
    let payload_slices: BTreeMap<String, &[u8]> = payloads
        .iter()
        .map(|(k, v)| (k.clone(), v.as_slice()))
        .collect();
    let asset_slices: Option<BTreeMap<String, &[u8]>> = frontend_assets.map(|m| {
        m.iter()
            .map(|(k, v)| (k.clone(), v.as_slice()))
            .collect()
    });
    export_ingot_native_slices(
        contract_json,
        &payload_slices,
        archive_path,
        output_path,
        output_format,
        signing_key_hex,
        publisher_id,
        program_bundle_json,
        asset_slices.as_ref(),
        speculative_json,
    )
}

/// Per-rank payload, archive, and program specification for multi-rank TP ingot export.
pub struct RankExportInput<'a> {
    pub rank: u32,
    pub contract_json: Option<&'a str>,
    pub payloads: BTreeMap<String, &'a [u8]>,
    pub archive_path: Option<&'a Path>,
    pub program_bundle_json: Option<&'a str>,
}

/// Borrowed per-rank view avoiding `BTreeMap` cloning in the single-rank wrapper.
struct RankExportRef<'r, 'a> {
    rank: u32,
    contract_json: Option<&'a str>,
    payloads: &'r BTreeMap<String, &'a [u8]>,
    archive_path: Option<&'a Path>,
    program_bundle_json: Option<&'a str>,
}

/// Zero-copy slice-based ingot exporter: hashes and streams weight payloads directly from
/// caller-pinned slices (e.g. Python `PyBuffer<u8>`) without cloning multi-10 GiB buffers.
#[allow(clippy::too_many_arguments)]
pub fn export_ingot_native_slices<'a>(
    contract_json: &str,
    payloads: &BTreeMap<String, &'a [u8]>,
    archive_path: Option<&Path>,
    output_path: &Path,
    output_format: &str,
    signing_key_hex: Option<&str>,
    publisher_id: Option<&str>,
    program_bundle_json: Option<&str>,
    frontend_assets: Option<&BTreeMap<String, &'a [u8]>>,
    speculative_json: Option<&str>,
) -> Result<ExportIngotReport, CrucibleError> {
    let root: Value = serde_json::from_str(contract_json)?;
    let root_obj = root.as_object().ok_or_else(|| {
        CrucibleError::Contract("contract_json root must be a JSON object".to_string())
    })?;
    let rank = root_obj
        .get("rank")
        .and_then(Value::as_u64)
        .unwrap_or(0) as u32;
    let single = [RankExportRef {
        rank,
        contract_json: None,
        payloads,
        archive_path,
        program_bundle_json,
    }];
    export_multi_rank_ingot_inner(
        root_obj,
        &single,
        output_path,
        output_format,
        signing_key_hex,
        publisher_id,
        frontend_assets,
        speculative_json,
    )
}

/// Zero-copy multi-rank TP ingot exporter: packs `N` ranks (`0..N-1`) under one deployment with
/// `tensor_parallel = N`, automatically deduplicating replicated payloads across ranks by SHA-256
/// while storing rank-specific sharded payloads under `weights/rank-{r}/...`.
#[allow(clippy::too_many_arguments)]
pub fn export_multi_rank_ingot_native_slices<'a>(
    contract_json: &str,
    ranks: &[RankExportInput<'a>],
    output_path: &Path,
    output_format: &str,
    signing_key_hex: Option<&str>,
    publisher_id: Option<&str>,
    frontend_assets: Option<&BTreeMap<String, &'a [u8]>>,
    speculative_json: Option<&str>,
) -> Result<ExportIngotReport, CrucibleError> {
    let root: Value = serde_json::from_str(contract_json)?;
    let root_obj = root.as_object().ok_or_else(|| {
        CrucibleError::Contract("contract_json root must be a JSON object".to_string())
    })?;
    let rank_refs: Vec<RankExportRef<'_, 'a>> = ranks
        .iter()
        .map(|r| RankExportRef {
            rank: r.rank,
            contract_json: r.contract_json,
            payloads: &r.payloads,
            archive_path: r.archive_path,
            program_bundle_json: r.program_bundle_json,
        })
        .collect();
    export_multi_rank_ingot_inner(
        root_obj,
        &rank_refs,
        output_path,
        output_format,
        signing_key_hex,
        publisher_id,
        frontend_assets,
        speculative_json,
    )
}

#[allow(clippy::too_many_arguments)]
fn export_multi_rank_ingot_inner<'r, 'a>(
    root_obj: &serde_json::Map<String, Value>,
    ranks: &[RankExportRef<'r, 'a>],
    output_path: &Path,
    output_format: &str,
    signing_key_hex: Option<&str>,
    publisher_id: Option<&str>,
    frontend_assets: Option<&BTreeMap<String, &'a [u8]>>,
    speculative_json: Option<&str>,
) -> Result<ExportIngotReport, CrucibleError> {
    if ranks.is_empty() {
        return Err(CrucibleError::InvalidArg(
            "ranks must contain at least one rank".to_string(),
        ));
    }
    let is_multi_rank = ranks.len() > 1;
    if is_multi_rank {
        let mut seen_ranks: HashSet<u32> = HashSet::with_capacity(ranks.len());
        for (idx, r) in ranks.iter().enumerate() {
            if r.rank as usize != idx || !seen_ranks.insert(r.rank) {
                return Err(CrucibleError::InvalidArg(format!(
                    "multi-rank export expects contiguous ranks 0..{} in order (got rank {} at index {idx})",
                    ranks.len(),
                    r.rank
                )));
            }
        }
    }

    let form = match output_format.trim().to_ascii_lowercase().as_str() {
        "directory" | "dir" => ContainerForm::Directory,
        "packed" | "file" => ContainerForm::Packed,
        other => {
            return Err(CrucibleError::InvalidArg(format!(
                "unsupported output_format `{other}` (expected `directory` or `packed`)"
            )))
        }
    };

    // Pass 1: hash all weight payloads across all ranks so replicated weights (identical SHA-256
    // across ranks) deduplicate to one shared `weights/{safe}.safetensors` file while sharded
    // weights with distinct digests per rank land cleanly in `weights/rank-{r}/{safe}.safetensors`.
    let mut per_rank_pids: Vec<BTreeMap<String, [u8; 32]>> = Vec::with_capacity(ranks.len());
    let mut name_distinct_pids: HashMap<String, HashSet<[u8; 32]>> = HashMap::new();
    for r in ranks {
        let mut m = BTreeMap::new();
        for (name, &raw) in r.payloads {
            let pid = sha256_bytes(raw);
            name_distinct_pids.entry(name.clone()).or_default().insert(pid);
            m.insert(name.clone(), pid);
        }
        per_rank_pids.push(m);
    }

    let mut unique_payloads: Vec<([u8; 32], String, String, Cow<'a, [u8]>)> = Vec::new();
    let mut global_seen_pids: HashSet<[u8; 32]> = HashSet::new();
    let mut payload_ids_hex: BTreeMap<String, String> = BTreeMap::new();

    // Optional explicit SpeculativeContract override shared across the deployment.
    let parsed_spec_override: Option<SpeculativeContract> =
        if let Some(spec_str) = speculative_json.map(str::trim).filter(|s| !s.is_empty()) {
            let parsed = if spec_str.starts_with('{') {
                let val: Value = serde_json::from_str(spec_str)?;
                let sobj = val.as_object().ok_or_else(|| {
                    CrucibleError::Contract("speculative JSON must be an object".to_string())
                })?;
                parse_speculative(sobj)?
            } else {
                SpeculativeContract {
                    method: spec_str.to_string(),
                    draft_tokens: 0,
                    ring_entries: 0,
                    target_layer_ids: Vec::new(),
                    ple_storage: "none".to_string(),
                    valid_vocabulary: 0,
                }
            };
            Some(parsed)
        } else {
            None
        };

    let mut serving_opt: Option<ServingContract> = None;
    let mut contract_pb_opt: Option<Vec<u8>> = None;
    let mut meta_opt: Option<ExportMeta> = None;
    let mut rank_bodies: Vec<RankBody> = Vec::with_capacity(ranks.len());

    let mut has_mtl4_archive = false;
    let mut archive_raw_nbytes = 0u64;
    let mut archive_compressed_nbytes = 0u64;
    let mut archive_chunk_count = 0usize;
    let mut has_program_bundle = false;
    let mut program_bundle_raw_nbytes = 0u64;
    let mut program_bundle_compressed_nbytes = 0u64;
    let mut program_bundle_chunk_count = 0usize;

    // Cache encoded MTL4Archive and canonical program-bundle bytes so identical shared artifacts
    // are only zstd-compressed once across all ranks.
    let mut encoded_archives: HashMap<PathBuf, EncodedExecutable> = HashMap::new();
    let mut encoded_bundles: HashMap<[u8; 32], EncodedExecutable> = HashMap::new();

    for (idx, r) in ranks.iter().enumerate() {
        let name_to_pid = &per_rank_pids[idx];
        let rank_root_val: Option<Value> = match r.contract_json {
            Some(s) => Some(serde_json::from_str(s)?),
            None => None,
        };
        let rank_obj = match &rank_root_val {
            Some(v) => v.as_object().ok_or_else(|| {
                CrucibleError::Contract(format!(
                    "rank {} contract_json root must be a JSON object",
                    r.rank
                ))
            })?,
            None => root_obj,
        };

        let (mut serving, allocations, initializers, mut meta) =
            parse_contract_and_rank(rank_obj, r.payloads, name_to_pid)?;
        if is_multi_rank {
            let expected_tp = ranks.len() as u32;
            if meta.tensor_parallel <= 1 {
                meta.tensor_parallel = expected_tp;
                if !meta.deployment_id_explicit {
                    meta.deployment_id = format!("{}-tp{expected_tp}", meta.hardware_identity);
                }
            } else if meta.tensor_parallel != expected_tp {
                return Err(CrucibleError::Contract(format!(
                    "rank {} contract tensor_parallel={} does not match rank count {expected_tp}",
                    r.rank, meta.tensor_parallel
                )));
            }
            meta.rank = r.rank;
        }
        if let Some(ref spec_ov) = parsed_spec_override {
            serving.speculative = Some(spec_ov.clone());
        }

        // Strictly validate every rank's contract + allocations + initializers via `superalloy-ingot`.
        let prepared =
            PreparedContract::new(serving.clone(), allocations.clone(), initializers.clone());
        prepared.validate()?;

        let this_contract_pb = serving.encode_to_vec();
        let dep_id = if let (Some(m0), Some(pb0)) = (&meta_opt, &contract_pb_opt) {
            if meta.deployment_id != m0.deployment_id {
                return Err(CrucibleError::Contract(format!(
                    "rank {} deployment_id `{}` differs from rank 0 `{}`",
                    r.rank, meta.deployment_id, m0.deployment_id
                )));
            }
            if &this_contract_pb != pb0 {
                return Err(CrucibleError::Contract(format!(
                    "rank {} ServingContract diverges from rank 0 (all ranks in one deployment must share an identical ServingContract)",
                    r.rank
                )));
            }
            m0.deployment_id.clone()
        } else {
            let id = meta.deployment_id.clone();
            serving_opt = Some(serving);
            contract_pb_opt = Some(this_contract_pb);
            meta_opt = Some(meta);
            id
        };

        let mut rank_seen_pids: HashSet<[u8; 32]> = HashSet::new();
        let mut rank_payload_descs: Vec<PayloadDescriptor> = Vec::new();
        for (name, &raw) in r.payloads {
            let pid = name_to_pid[name];
            let sharded = is_multi_rank
                && name_distinct_pids
                    .get(name)
                    .is_some_and(|s| s.len() > 1);
            let pid_key = if sharded {
                format!("rank-{}:{name}", r.rank)
            } else {
                name.clone()
            };
            payload_ids_hex.insert(pid_key, hex::encode(pid));

            if rank_seen_pids.insert(pid) {
                rank_payload_descs.push(PayloadDescriptor {
                    id: pid.to_vec(),
                    nbytes: raw.len() as u64,
                });
            }
            if global_seen_pids.insert(pid) {
                let safe = sanitize_payload_name(name);
                let (dir_rel, packed_name) = if sharded {
                    (
                        format!("weights/rank-{}/{safe}.safetensors", r.rank),
                        format!("weights.rank-{}.{safe}", r.rank),
                    )
                } else {
                    (
                        format!("weights/{safe}.safetensors"),
                        format!("weights.{safe}"),
                    )
                };
                unique_payloads.push((pid, dir_rel, packed_name, Cow::Borrowed(raw)));
            }
        }

        let mut rank_resources = Vec::new();
        if let Some(arch_path) = r.archive_path {
            let arch_key = arch_path.to_path_buf();
            let encoded = if let Some(cached) = encoded_archives.get(&arch_key) {
                cached.clone()
            } else {
                let raw_archive = fs::read(arch_path)
                    .map_err(|e| CrucibleError::io("read mtl4archive for export", e))?;
                if raw_archive.is_empty() {
                    return Err(CrucibleError::InvalidArg(format!(
                        "archive file `{}` is empty",
                        arch_path.display()
                    )));
                }
                if !has_mtl4_archive {
                    archive_raw_nbytes = raw_archive.len() as u64;
                }
                let enc = encode_executable(1, ExecutableKind::Mtl4Archive, &raw_archive)?;
                encoded_archives.insert(arch_key, enc.clone());
                enc
            };
            if !has_mtl4_archive {
                has_mtl4_archive = true;
                archive_compressed_nbytes = encoded.compressed_bytes.len() as u64;
                archive_chunk_count = encoded.resource.chunk_sha256.len();
            }
            let arch_pid = encoded.payload_id;
            let arch_id_key = if is_multi_rank {
                format!("rank-{}:mtl4_archive", r.rank)
            } else {
                "mtl4_archive".to_string()
            };
            payload_ids_hex.insert(arch_id_key, hex::encode(arch_pid));
            if rank_seen_pids.insert(arch_pid) {
                rank_payload_descs.push(PayloadDescriptor {
                    id: arch_pid.to_vec(),
                    nbytes: encoded.compressed_bytes.len() as u64,
                });
            }
            if global_seen_pids.insert(arch_pid) {
                let safe_dep = sanitize_payload_name(&dep_id);
                let dir_rel = format!("deployments/{safe_dep}/rank-{}/archive.safetensors", r.rank);
                let packed_name = format!("deployments.{safe_dep}.rank-{}.archive", r.rank);
                unique_payloads.push((
                    arch_pid,
                    dir_rel,
                    packed_name,
                    Cow::Owned(encoded.compressed_bytes),
                ));
            }
            rank_resources.push(encoded.resource);
        }

        if let Some(bundle_str) = r.program_bundle_json.map(str::trim).filter(|s| !s.is_empty()) {
            let canonical_bundle = validate_program_bundle_json(bundle_str)?;
            let bundle_key = sha256_bytes(&canonical_bundle);
            let encoded = if let Some(cached) = encoded_bundles.get(&bundle_key) {
                cached.clone()
            } else {
                let enc = encode_executable(2, ExecutableKind::Program, &canonical_bundle)?;
                encoded_bundles.insert(bundle_key, enc.clone());
                enc
            };
            if !has_program_bundle {
                has_program_bundle = true;
                program_bundle_raw_nbytes = canonical_bundle.len() as u64;
                program_bundle_compressed_nbytes = encoded.compressed_bytes.len() as u64;
                program_bundle_chunk_count = encoded.resource.chunk_sha256.len();
            }
            let prog_pid = encoded.payload_id;
            let prog_id_key = if is_multi_rank {
                format!("rank-{}:program_bundle", r.rank)
            } else {
                "program_bundle".to_string()
            };
            payload_ids_hex.insert(prog_id_key, hex::encode(prog_pid));
            if rank_seen_pids.insert(prog_pid) {
                rank_payload_descs.push(PayloadDescriptor {
                    id: prog_pid.to_vec(),
                    nbytes: encoded.compressed_bytes.len() as u64,
                });
            }
            if global_seen_pids.insert(prog_pid) {
                let safe_dep = sanitize_payload_name(&dep_id);
                let dir_rel = format!(
                    "deployments/{safe_dep}/rank-{}/programs.safetensors",
                    r.rank
                );
                let packed_name = format!("deployments.{safe_dep}.rank-{}.programs", r.rank);
                unique_payloads.push((
                    prog_pid,
                    dir_rel,
                    packed_name,
                    Cow::Owned(encoded.compressed_bytes),
                ));
            }
            rank_resources.push(encoded.resource);
        }

        rank_bodies.push(RankBody {
            rank: r.rank,
            deployment_id: dep_id,
            allocations,
            initializers,
            payloads: rank_payload_descs,
            resources: rank_resources,
        });
    }

    let serving = serving_opt.expect("ranks is non-empty");
    let contract_pb = contract_pb_opt.expect("ranks is non-empty");
    let meta = meta_opt.expect("ranks is non-empty");
    let contract_sha256 = hex::encode(sha256_bytes(&contract_pb));

    // Optional SHA-256 authenticated FrontendAssets (`tokenizer.json`, `chat_template.jinja`, etc.).
    let mut core_payload_descs: Vec<PayloadDescriptor> = Vec::new();
    let mut core_assets: Vec<FrontendAsset> = Vec::new();
    if let Some(assets) = frontend_assets {
        for (asset_name, &asset_bytes) in assets {
            if asset_name.trim().is_empty() {
                return Err(CrucibleError::InvalidArg(
                    "frontend asset name must be non-empty".to_string(),
                ));
            }
            let pid = sha256_bytes(asset_bytes);
            payload_ids_hex.insert(format!("asset:{asset_name}"), hex::encode(pid));
            if global_seen_pids.insert(pid) {
                let safe = sanitize_payload_name(asset_name);
                let dir_rel = format!("assets/{safe}.safetensors");
                let packed_name = format!("assets.{safe}");
                unique_payloads.push((pid, dir_rel, packed_name, Cow::Borrowed(asset_bytes)));
            }
            core_payload_descs.push(PayloadDescriptor {
                id: pid.to_vec(),
                nbytes: asset_bytes.len() as u64,
            });
            core_assets.push(FrontendAsset {
                name: asset_name.clone(),
                payload: Some(PayloadUse {
                    slice: Some(PayloadSlice {
                        payload_id: pid.to_vec(),
                        offset: 0,
                        nbytes: asset_bytes.len() as u64,
                    }),
                    role: PayloadRole::Frontend as i32,
                }),
                sha256: pid.to_vec(),
            });
        }
    }
    let asset_count = core_assets.len();

    // Resolve Ed25519 signing key (explicit or ephemeral dev key).
    let (signing_key, ephemeral_dev_key) = match signing_key_hex {
        Some(hex_str) if !hex_str.trim().is_empty() => {
            let raw = hex::decode(hex_str.trim()).map_err(|e| {
                CrucibleError::InvalidArg(format!("invalid signing_key_hex: {e}"))
            })?;
            let arr: [u8; 32] = raw.as_slice().try_into().map_err(|_| {
                CrucibleError::InvalidArg(format!(
                    "signing_key_hex must decode to 32 bytes (got {})",
                    raw.len()
                ))
            })?;
            (SigningKey::from_bytes(&arr), false)
        }
        _ => {
            let mut seed = [0u8; 32];
            fill_os_random(&mut seed)?;
            (SigningKey::from_bytes(&seed), true)
        }
    };
    let verifying_key = signing_key.verifying_key();
    let public_key_hex = hex::encode(verifying_key.to_bytes());
    let signer_fingerprint_hex = hex::encode(key_fingerprint(&verifying_key));

    let publisher_namespace = publisher_id
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string)
        .or(meta.publisher_namespace)
        .unwrap_or_else(|| {
            if ephemeral_dev_key {
                "superalloy-dev".to_string()
            } else {
                "superalloy-local".to_string()
            }
        });
    let development_flag = meta.publisher_development.unwrap_or(ephemeral_dev_key);

    // Deterministic 32-byte core_id over contract + deployment + payload IDs.
    let mut id_hasher = Sha256::new();
    id_hasher.update(b"superalloy-core-id-v2");
    id_hasher.update(serving.model_id.as_bytes());
    id_hasher.update(serving.identity.as_bytes());
    id_hasher.update(meta.deployment_id.as_bytes());
    id_hasher.update(&contract_pb);
    for (pid, _, _, _) in &unique_payloads {
        id_hasher.update(pid);
    }
    let core_id: [u8; 32] = id_hasher.finalize().into();

    let dep_body = DeploymentBody {
        deployment_id: meta.deployment_id.clone(),
        tensor_parallel: meta.tensor_parallel,
        contract: Some(serving.clone()),
        payloads: vec![],
        ranks: vec![],
    };

    let core_body = CoreBody {
        format_version: SUPPORTED_PAYLOAD_FORMAT_VERSION,
        core_id: core_id.to_vec(),
        model_identity: serving.identity.clone(),
        hardware_identity: meta.hardware_identity,
        publisher: Some(PublisherMetadata {
            namespace: publisher_namespace.clone(),
            official_source: meta.official_source,
            development: development_flag,
            license_name: meta.license_name,
            license_link: meta.license_link,
            ranks: meta.tensor_parallel.max(1),
        }),
        payloads: core_payload_descs,
        assets: core_assets,
        deployments: vec![],
    };

    let protected =
        sign_protected_core(&signing_key, core_body, vec![(dep_body, rank_bodies)])?;

    let named: Vec<NamedPayload<'_>> = unique_payloads
        .iter()
        .map(|(pid, rel, tname, bytes)| NamedPayload {
            payload_id: *pid,
            directory_rel_path: rel.clone(),
            packed_tensor_name: tname.clone(),
            bytes: bytes.as_ref(),
        })
        .collect();

    let final_path: PathBuf = match form {
        ContainerForm::Directory => {
            write_directory_ingot(
                output_path,
                &protected,
                vec![meta.deployment_id.clone()],
                &named,
            )?;
            output_path.to_path_buf()
        }
        ContainerForm::Packed => {
            let p = if output_path.extension().and_then(|s| s.to_str()) == Some("safetensors") {
                output_path.to_path_buf()
            } else {
                output_path.with_extension("safetensors")
            };
            write_packed_ingot(
                &p,
                &protected,
                vec![meta.deployment_id.clone()],
                &named,
            )?;
            p
        }
    };

    Ok(ExportIngotReport {
        output_path: final_path.display().to_string(),
        output_format: match form {
            ContainerForm::Directory => "directory".to_string(),
            ContainerForm::Packed => "packed".to_string(),
        },
        core_id_hex: hex::encode(core_id),
        contract_sha256,
        deployment_id: meta.deployment_id,
        publisher_namespace,
        public_key_hex,
        signer_fingerprint_hex,
        ephemeral_dev_key,
        payload_count: unique_payloads.len(),
        payload_ids: payload_ids_hex,
        has_mtl4_archive,
        archive_raw_nbytes,
        archive_compressed_nbytes,
        archive_chunk_count,
        has_program_bundle,
        program_bundle_raw_nbytes,
        program_bundle_compressed_nbytes,
        program_bundle_chunk_count,
        asset_count,
        alignment_bytes: INGOT_ALIGNMENT,
    })
}

/// Strictly open, validate 16 KiB safetensors alignment, validate `PreparedContract`,
/// verify payload SHA-256 digests and executable resources, and (when `public_key_hex` is
/// supplied) cryptographically verify Ed25519 `ProtectedCore` signatures via `superalloy-ingot`.
pub fn verify_ingot_native(
    ingot_path: &Path,
    public_key_hex: Option<&str>,
) -> Result<Value, CrucibleError> {
    let container = IngotContainer::open(ingot_path)?;

    // Verify 16 KiB alignment explicitly on primary container header.
    let primary_data_start = container.primary().header().data_start;
    if (primary_data_start as usize) % INGOT_ALIGNMENT != 0 {
        return Err(CrucibleError::Contract(format!(
            "primary data_start {primary_data_start} is not {INGOT_ALIGNMENT}-byte aligned"
        )));
    }

    let claim = CoreClaim::read(container.protected_core())?;

    if let Some(pk_hex) = public_key_hex.map(str::trim).filter(|s| !s.is_empty()) {
        let pk_bytes = hex::decode(pk_hex)
            .map_err(|e| CrucibleError::InvalidArg(format!("invalid public_key_hex: {e}")))?;
        let pk_arr: [u8; 32] = pk_bytes.as_slice().try_into().map_err(|_| {
            CrucibleError::InvalidArg(format!(
                "public_key_hex must decode to 32 bytes (got {})",
                pk_bytes.len()
            ))
        })?;
        // Validate curve point early.
        let _ = VerifyingKey::from_bytes(&pk_arr)
            .map_err(|e| CrucibleError::InvalidArg(format!("invalid Ed25519 public key: {e}")))?;

        let mut trust = PublisherTrustStore::new();
        trust.add_profile(PublisherProfile {
            name: claim.namespace.clone(),
            namespace: claim.namespace.clone(),
            public_key: pk_arr,
            development: claim.development,
        })?;

        let verified = VerifiedCore::verify_container(container, &trust)?;
        let report = build_inspect_report(&verified)?;
        let authorized = verified.authorize(&claim.namespace, true)?;

        // Also authenticate and decode every ExecutableResource (e.g., MTL4Archive).
        let mut decoded_executables = Vec::new();
        for dep in authorized.deployments() {
            for rb in &dep.ranks {
                for res in &rb.resources {
                    let decoded = authorized.decode_executable(res)?;
                    decoded_executables.push(json!({
                        "deployment_id": dep.deployment.deployment_id,
                        "rank": rb.rank,
                        "resource_id": res.resource_id,
                        "decoded_nbytes": decoded.len(),
                        "decoded_sha256": hex::encode(sha256_bytes(&decoded)),
                        "chunk_count": res.chunk_sha256.len(),
                    }));
                }
            }
        }

        let mut val = serde_json::to_value(&report)?;
        if let Some(map) = val.as_object_mut() {
            map.insert("signature_verified".to_string(), Value::Bool(true));
            map.insert("alignment_verified".to_string(), Value::Bool(true));
            map.insert("contract_verified".to_string(), Value::Bool(true));
            map.insert("payloads_verified".to_string(), Value::Bool(true));
            map.insert("alignment_bytes".to_string(), json!(INGOT_ALIGNMENT));
            map.insert(
                "decoded_executables".to_string(),
                Value::Array(decoded_executables),
            );
        }
        return Ok(val);
    }

    // Structural + commitment + PreparedContract + payload SHA-256 verification without a trusted key.
    let protected = container.protected_core();
    let core_body = CoreBody::decode(protected.core_body.as_slice())
        .map_err(superalloy_ingot::IngotError::from)?;
    if core_body.format_version != SUPPORTED_PAYLOAD_FORMAT_VERSION {
        return Err(CrucibleError::Contract(format!(
            "unsupported CoreBody.format_version {}",
            core_body.format_version
        )));
    }

    let mut payload_ids_to_check: HashSet<[u8; 32]> = HashSet::new();
    for p in &core_body.payloads {
        let pid: [u8; 32] = p.id.as_slice().try_into().map_err(|_| {
            CrucibleError::Contract("PayloadDescriptor.id must be 32 bytes".to_string())
        })?;
        payload_ids_to_check.insert(pid);
    }

    let mut deployments_json = Vec::new();
    let mut decoded_executables = Vec::new();

    for (dep_pos, signed_dep) in protected.deployments.iter().enumerate() {
        let commit = core_body
            .deployments
            .get(signed_dep.index as usize)
            .ok_or_else(|| {
                CrucibleError::Contract(format!(
                    "SignedDeployment index {} out of bounds",
                    signed_dep.index
                ))
            })?;
        if sha256_bytes(&signed_dep.body).as_slice() != commit.body_digest.as_slice() {
            return Err(CrucibleError::Contract(format!(
                "DeploymentBody `{}` digest mismatch",
                commit.deployment_id
            )));
        }
        let dep_body = DeploymentBody::decode(signed_dep.body.as_slice())
            .map_err(superalloy_ingot::IngotError::from)?;
        let serving = dep_body.contract.as_ref().ok_or_else(|| {
            CrucibleError::Contract(format!(
                "deployment `{}` missing ServingContract",
                dep_body.deployment_id
            ))
        })?;

        let mut ranks_json = Vec::new();
        for signed_rank in protected
            .ranks
            .iter()
            .filter(|r| r.deployment == dep_pos as u32)
        {
            let rank_commit = dep_body
                .ranks
                .iter()
                .find(|rc| rc.rank == signed_rank.rank)
                .ok_or_else(|| {
                    CrucibleError::Contract(format!(
                        "SignedRank {} missing commitment",
                        signed_rank.rank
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

            let prepared = PreparedContract::new(
                serving.clone(),
                rank_body.allocations.clone(),
                rank_body.initializers.clone(),
            );
            prepared.validate()?;

            for p in &rank_body.payloads {
                let pid: [u8; 32] = p.id.as_slice().try_into().map_err(|_| {
                    CrucibleError::Contract("PayloadDescriptor.id must be 32 bytes".to_string())
                })?;
                let actual_len = container.payload_len(&pid)?;
                if actual_len != p.nbytes {
                    return Err(CrucibleError::Contract(format!(
                        "payload {} length mismatch: container has {actual_len}, expected {}",
                        hex::encode(pid),
                        p.nbytes
                    )));
                }
                payload_ids_to_check.insert(pid);
            }

            for res in &rank_body.resources {
                let slice = res.stored.as_ref().ok_or_else(|| {
                    CrucibleError::Contract("ExecutableResource missing stored slice".to_string())
                })?;
                let pid: [u8; 32] = slice.payload_id.as_slice().try_into().map_err(|_| {
                    CrucibleError::Contract("ExecutableResource payload_id != 32 B".to_string())
                })?;
                let stored = container.read_payload_slice(&pid, slice.offset, slice.nbytes)?;
                let decoded = verify_and_decode_executable(res, &stored)?;
                decoded_executables.push(json!({
                    "deployment_id": dep_body.deployment_id,
                    "rank": rank_body.rank,
                    "resource_id": res.resource_id,
                    "decoded_nbytes": decoded.len(),
                    "decoded_sha256": hex::encode(sha256_bytes(&decoded)),
                    "chunk_count": res.chunk_sha256.len(),
                }));
            }

            let mut by_class: BTreeMap<String, u64> = BTreeMap::new();
            for alloc in &rank_body.allocations {
                let cname = StorageClass::try_from(alloc.storage_class)
                    .map(|c| format!("{c:?}"))
                    .unwrap_or_else(|_| "Unknown".to_string());
                *by_class.entry(cname).or_insert(0) += alloc.nbytes;
            }
            ranks_json.push(json!({
                "rank": rank_body.rank,
                "allocation_count": rank_body.allocations.len(),
                "initializer_count": rank_body.initializers.len(),
                "executable_resource_count": rank_body.resources.len(),
                "bytes_by_storage_class": by_class,
            }));
        }

        let geo = serving
            .cache_geometry
            .as_ref()
            .expect("validated CacheGeometry");
        let cont = serving
            .continuation
            .as_ref()
            .expect("validated ContinuationLayout");
        let vision = serving.vision.as_ref().expect("validated VisionCapacity");
        let mut program_counts: BTreeMap<String, usize> = BTreeMap::new();
        for g in &serving.graphs {
            let kname = ProgramKind::try_from(g.kind)
                .map(|k| format!("{k:?}"))
                .unwrap_or_else(|_| "Unknown".to_string());
            *program_counts.entry(kname).or_insert(0) += 1;
        }

        deployments_json.push(json!({
            "deployment_id": dep_body.deployment_id,
            "tensor_parallel": dep_body.tensor_parallel,
            "model_id": serving.model_id,
            "identity": serving.identity,
            "execution_abi": serving.execution_abi,
            "model_contract_version": serving.model_contract_version,
            "payload_format_version": serving.payload_format_version,
            "max_active": serving.max_active,
            "max_sequence_tokens": serving.max_sequence_tokens,
            "prefill_chunk_size": serving.prefill_chunk_size,
            "page_tokens": serving.page_tokens,
            "resolved_completion_token_capacity": resolve_completion_token_capacity(serving.completion_token_capacity),
            "vision_enabled": vision.is_vision_enabled(),
            "is_encode_only": serving.is_encode_only(),
            "is_diffusion_only": serving.is_diffusion_only(),
            "is_adapter_core": serving.is_adapter_core(),
            "adapter": serving.adapter.as_ref().map(|info| {
                AdapterInspect::from_contract(info, &serving.adapter_base_spans, &serving.graphs)
            }),
            "cache_geometry_fingerprint": hex::encode(cache_geometry_fingerprint(geo)),
            "continuation_row_bytes": cont.row_bytes,
            "state_rows_per_request": cont.state_rows_per_request,
            "program_counts_by_kind": program_counts,
            "speculative": SpeculativeInspect::from_contract(serving.speculative.as_ref()),
            "ranks": ranks_json,
        }));
    }

    for pid in payload_ids_to_check {
        let actual = container.hash_payload(&pid)?;
        if actual != pid {
            return Err(CrucibleError::Contract(format!(
                "payload {} SHA-256 mismatch (tampered bytes)",
                hex::encode(pid)
            )));
        }
    }

    let form_str = match container.form() {
        ContainerForm::Packed => "packed",
        ContainerForm::Directory => "directory",
    };

    Ok(json!({
        "verified": false,
        "signature_verified": false,
        "alignment_verified": true,
        "contract_verified": true,
        "payloads_verified": true,
        "alignment_bytes": INGOT_ALIGNMENT,
        "container_form": form_str,
        "claim": claim,
        "deployments": deployments_json,
        "decoded_executables": decoded_executables,
    }))
}

// ============================================================================
// JSON -> Protobuf contract translation
// ============================================================================

struct ExportMeta {
    deployment_id: String,
    deployment_id_explicit: bool,
    tensor_parallel: u32,
    rank: u32,
    hardware_identity: String,
    publisher_namespace: Option<String>,
    publisher_development: Option<bool>,
    official_source: String,
    license_name: String,
    license_link: String,
}

fn parse_contract_and_rank(
    obj: &serde_json::Map<String, Value>,
    payloads: &BTreeMap<String, &[u8]>,
    name_to_pid: &BTreeMap<String, [u8; 32]>,
) -> Result<(ServingContract, Vec<Allocation>, Vec<Initializer>, ExportMeta), CrucibleError> {
    let model_id = req_str(obj, "model_id")?;
    let identity = req_str(obj, "identity")?;
    let execution_abi = opt_u64(obj, "execution_abi")?.unwrap_or(6) as u32;
    let model_contract_version = opt_u64(obj, "model_contract_version")?.unwrap_or(3) as u32;
    let payload_format_version =
        opt_u64(obj, "payload_format_version")?.unwrap_or(u64::from(SUPPORTED_PAYLOAD_FORMAT_VERSION))
            as u32;

    let max_active = req_u64(obj, "max_active")?;
    let max_sequence_tokens = req_u64(obj, "max_sequence_tokens")?;
    let prefill_chunk_size = req_u64(obj, "prefill_chunk_size")?;
    let page_tokens = req_u64(obj, "page_tokens")?;
    let completion_token_capacity = opt_u64(obj, "completion_token_capacity")?.unwrap_or(0) as u32;
    let reserve_bytes = opt_u64(obj, "reserve_bytes")?;

    let vocab = obj.get("vocab").and_then(Value::as_object).map(parse_vocab).transpose()?;
    let sampling_defaults = obj
        .get("sampling_defaults")
        .and_then(Value::as_object)
        .map(parse_sampling)
        .transpose()?;

    // VisionCapacity: if absent or null, leave None so PreparedContract::validate rejects it!
    let vision = match obj.get("vision") {
        Some(Value::Object(vobj)) => Some(parse_vision(vobj)?),
        Some(Value::Null) | None => None,
        Some(_) => {
            return Err(CrucibleError::Contract(
                "vision field must be an object".to_string(),
            ))
        }
    };

    let frontend = obj
        .get("frontend")
        .and_then(Value::as_object)
        .map(parse_frontend)
        .transpose()?;

    let cache_geometry = obj
        .get("cache_geometry")
        .and_then(Value::as_object)
        .map(parse_cache_geometry)
        .transpose()?;

    let continuation = obj
        .get("continuation")
        .and_then(Value::as_object)
        .map(parse_continuation)
        .transpose()?;

    let embedding_tables = parse_vec_opt(obj, "embedding_tables", parse_embedding_table)?;
    let graphs = parse_vec_opt(obj, "graphs", parse_graph)?;
    let startup_tuning = parse_vec_opt(obj, "startup_tuning", parse_startup_tuning)?;
    let tensors = parse_vec_opt(obj, "tensors", parse_tensor_descriptor)?;
    let core_parameters = parse_vec_opt(obj, "core_parameters", parse_core_parameter)?;
    let speculative = match obj.get("speculative") {
        None | Some(Value::Null) => None,
        Some(Value::Object(sobj)) => Some(parse_speculative(sobj)?),
        Some(Value::String(method)) => Some(SpeculativeContract {
            method: method.clone(),
            draft_tokens: 0,
            ring_entries: 0,
            target_layer_ids: Vec::new(),
            ple_storage: "none".to_string(),
            valid_vocabulary: 0,
        }),
        Some(_) => {
            return Err(CrucibleError::Contract(
                "speculative field must be a JSON object or method string".to_string(),
            ));
        }
    };

    // Parse allocations (if supplied) or synthesize canonical allocations from payloads + cache geometry.
    let mut allocations = Vec::new();
    let mut alloc_payload_map: HashMap<u32, String> = HashMap::new();
    if let Some(arr) = obj.get("allocations").and_then(Value::as_array) {
        for item in arr {
            let aobj = item.as_object().ok_or_else(|| {
                CrucibleError::Contract("allocation entry must be a JSON object".to_string())
            })?;
            let (alloc, payload_hint) = parse_allocation(aobj)?;
            if let Some(pname) = payload_hint {
                alloc_payload_map.insert(alloc.id, pname);
            }
            allocations.push(alloc);
        }
    } else {
        let mut next_id = 1u32;
        for (name, bytes) in payloads {
            allocations.push(Allocation {
                id: next_id,
                name: name.clone(),
                storage_class: StorageClass::PersistentWeights as i32,
                nbytes: (bytes.len() as u64).max(16_384),
                alignment: INGOT_ALIGNMENT as u64,
                sizing: None,
                relocations: vec![],
            });
            alloc_payload_map.insert(next_id, name.clone());
            next_id += 1;
        }
        if let Some(cont) = &continuation {
            if cont.row_bytes > 0 {
                allocations.push(Allocation {
                    id: next_id,
                    name: cache_geometry
                        .as_ref()
                        .map(|g| g.row_plane_name.clone())
                        .unwrap_or_else(|| "continuation.rows".to_string()),
                    storage_class: StorageClass::RetainedStorage as i32,
                    nbytes: 0,
                    alignment: 256,
                    sizing: Some(DynamicSizing {
                        group: DynamicCapacityGroup::StateRows as i32,
                        unit_bytes: cont.row_bytes,
                        maximum: 0,
                    }),
                    relocations: vec![],
                });
                next_id += 1;
            }
        }
        if let Some(cg) = &cache_geometry {
            for plane in &cg.planes {
                allocations.push(Allocation {
                    id: next_id,
                    name: plane.name.clone(),
                    storage_class: StorageClass::RetainedStorage as i32,
                    nbytes: 0,
                    alignment: INGOT_ALIGNMENT as u64,
                    sizing: Some(DynamicSizing {
                        group: DynamicCapacityGroup::KvPages as i32,
                        unit_bytes: plane.unit_bytes,
                        maximum: 0,
                    }),
                    relocations: vec![],
                });
                next_id += 1;
            }
        }
    }

    // Parse explicit initializers, or auto-generate from matching PersistentWeights payloads.
    let initializers = if let Some(arr) = obj.get("initializers").and_then(Value::as_array) {
        let mut out = Vec::with_capacity(arr.len());
        for item in arr {
            let iobj = item.as_object().ok_or_else(|| {
                CrucibleError::Contract("initializer entry must be a JSON object".to_string())
            })?;
            out.push(parse_initializer(iobj, name_to_pid)?);
        }
        out
    } else {
        let mut out = Vec::new();
        for alloc in &allocations {
            if alloc.sizing.is_some() {
                continue;
            }
            if StorageClass::try_from(alloc.storage_class) != Ok(StorageClass::PersistentWeights) {
                continue;
            }
            let key = alloc_payload_map
                .get(&alloc.id)
                .map(String::as_str)
                .unwrap_or(alloc.name.as_str());
            if let (Some(pid), Some(raw)) = (name_to_pid.get(key), payloads.get(key)) {
                let copy_len = (raw.len() as u64).min(alloc.nbytes);
                if copy_len > 0 {
                    out.push(Initializer {
                        allocation_id: alloc.id,
                        destination_offset: 0,
                        source: Some(PayloadUse {
                            slice: Some(PayloadSlice {
                                payload_id: pid.to_vec(),
                                offset: 0,
                                nbytes: copy_len,
                            }),
                            role: PayloadRole::Weights as i32,
                        }),
                    });
                }
            }
        }
        out
    };

    let rebuild_hw = obj
        .get("rebuild_manifest")
        .and_then(Value::as_object)
        .and_then(|m| m.get("hardware_identity"))
        .and_then(Value::as_str)
        .map(ToString::to_string);
    let hardware_identity = opt_str(obj, "hardware_identity")
        .or(rebuild_hw)
        .unwrap_or_else(|| "apple10-metal4".to_string());
    let tensor_parallel = opt_u64(obj, "tensor_parallel")?.unwrap_or(1) as u32;
    let rank = opt_u64(obj, "rank")?.unwrap_or(0) as u32;
    let explicit_dep = opt_str(obj, "deployment_id");
    let deployment_id_explicit = explicit_dep.is_some();
    let deployment_id =
        explicit_dep.unwrap_or_else(|| format!("{hardware_identity}-tp{tensor_parallel}"));

    let pub_obj = obj.get("publisher").and_then(Value::as_object);
    let meta = ExportMeta {
        deployment_id,
        deployment_id_explicit,
        tensor_parallel,
        rank,
        hardware_identity,
        publisher_namespace: pub_obj.and_then(|p| opt_str(p, "namespace")),
        publisher_development: pub_obj
            .and_then(|p| p.get("development"))
            .and_then(Value::as_bool),
        official_source: pub_obj
            .and_then(|p| opt_str(p, "official_source"))
            .unwrap_or_default(),
        license_name: pub_obj
            .and_then(|p| opt_str(p, "license_name"))
            .unwrap_or_else(|| "Apache-2.0".to_string()),
        license_link: pub_obj
            .and_then(|p| opt_str(p, "license_link"))
            .unwrap_or_default(),
    };

    let diffusion = match obj.get("diffusion") {
        Some(Value::Object(d_obj)) => Some(parse_diffusion_contract(d_obj)?),
        Some(Value::Null) | None => None,
        Some(_) => {
            return Err(CrucibleError::Contract(
                "ServingContract.diffusion must be an object or null".to_string(),
            ))
        }
    };

    let serving = ServingContract {
        model_id,
        identity,
        execution_abi,
        model_contract_version,
        payload_format_version,
        vocab,
        sampling_defaults,
        vision,
        frontend,
        cache_geometry,
        continuation,
        max_active,
        max_sequence_tokens,
        prefill_chunk_size,
        page_tokens,
        completion_token_capacity,
        reserve_bytes,
        embedding_tables,
        graphs,
        startup_tuning,
        tensors,
        core_parameters,
        speculative,
        diffusion,
        adapter: match obj.get("adapter") {
            None | Some(Value::Null) => None,
            Some(Value::Object(m)) => Some(parse_adapter_info(m)?),
            Some(_) => {
                return Err(CrucibleError::Contract(
                    "adapter must be a JSON object".to_string(),
                ))
            }
        },
        adapter_base_spans: parse_vec_opt(obj, "adapter_base_spans", parse_adapter_base_span)?,
        tiered_slabs: parse_vec_opt(obj, "tiered_slabs", parse_tiered_slab)?,
        slab_staging_allocation_ids: parse_u32_vec(obj, "slab_staging_allocation_ids")?,
    };

    Ok((serving, allocations, initializers, meta))
}

fn sanitize_payload_name(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
    for ch in name.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' || ch == '-' || ch == '.' {
            out.push(ch);
        } else {
            out.push('_');
        }
    }
    let trimmed = out.trim_matches('.');
    let safe = if trimmed.is_empty() || trimmed.starts_with("align.") {
        format!("blob_{trimmed}")
    } else {
        trimmed.to_string()
    };
    safe.replace("..", "_")
}

fn req_str(obj: &serde_json::Map<String, Value>, key: &str) -> Result<String, CrucibleError> {
    obj.get(key)
        .and_then(Value::as_str)
        .map(ToString::to_string)
        .ok_or_else(|| CrucibleError::Contract(format!("missing string field `{key}`")))
}

fn opt_str(obj: &serde_json::Map<String, Value>, key: &str) -> Option<String> {
    obj.get(key).and_then(Value::as_str).map(ToString::to_string)
}

fn req_u64(obj: &serde_json::Map<String, Value>, key: &str) -> Result<u64, CrucibleError> {
    obj.get(key)
        .and_then(Value::as_u64)
        .ok_or_else(|| CrucibleError::Contract(format!("missing uint field `{key}`")))
}

fn opt_u64(obj: &serde_json::Map<String, Value>, key: &str) -> Result<Option<u64>, CrucibleError> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v
            .as_u64()
            .map(Some)
            .ok_or_else(|| CrucibleError::Contract(format!("field `{key}` must be uint"))),
    }
}

fn checked_u32(val: u64, key: &str) -> Result<u32, CrucibleError> {
    u32::try_from(val).map_err(|_| {
        CrucibleError::Contract(format!(
            "field `{key}` value {val} overflows u32 (max {})",
            u32::MAX
        ))
    })
}

fn opt_i64(obj: &serde_json::Map<String, Value>, key: &str) -> Result<Option<i64>, CrucibleError> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v
            .as_i64()
            .map(Some)
            .ok_or_else(|| CrucibleError::Contract(format!("field `{key}` must be int"))),
    }
}

fn opt_f32(obj: &serde_json::Map<String, Value>, key: &str) -> Result<Option<f32>, CrucibleError> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v
            .as_f64()
            .map(|x| Some(x as f32))
            .ok_or_else(|| CrucibleError::Contract(format!("field `{key}` must be float"))),
    }
}

fn parse_u32_vec(obj: &serde_json::Map<String, Value>, key: &str) -> Result<Vec<u32>, CrucibleError> {
    let Some(arr) = obj.get(key).and_then(Value::as_array) else {
        return Ok(Vec::new());
    };
    arr.iter()
        .map(|v| {
            let n = v
                .as_u64()
                .ok_or_else(|| CrucibleError::Contract(format!("`{key}` element must be uint")))?;
            u32::try_from(n)
                .map_err(|_| CrucibleError::Contract(format!("`{key}` element ({n}) overflows u32")))
        })
        .collect()
}

fn parse_u64_vec(obj: &serde_json::Map<String, Value>, key: &str) -> Result<Vec<u64>, CrucibleError> {
    let Some(arr) = obj.get(key).and_then(Value::as_array) else {
        return Ok(Vec::new());
    };
    arr.iter()
        .map(|v| {
            v.as_u64()
                .ok_or_else(|| CrucibleError::Contract(format!("`{key}` element must be uint")))
        })
        .collect()
}

fn parse_str_vec(
    obj: &serde_json::Map<String, Value>,
    key: &str,
) -> Result<Vec<String>, CrucibleError> {
    let Some(arr) = obj.get(key).and_then(Value::as_array) else {
        return Ok(Vec::new());
    };
    arr.iter()
        .map(|v| {
            v.as_str()
                .map(ToString::to_string)
                .ok_or_else(|| CrucibleError::Contract(format!("`{key}` element must be string")))
        })
        .collect()
}

fn parse_vec_opt<T>(
    obj: &serde_json::Map<String, Value>,
    key: &str,
    f: impl Fn(&serde_json::Map<String, Value>) -> Result<T, CrucibleError>,
) -> Result<Vec<T>, CrucibleError> {
    let Some(arr) = obj.get(key).and_then(Value::as_array) else {
        return Ok(Vec::new());
    };
    arr.iter()
        .map(|v| {
            let m = v.as_object().ok_or_else(|| {
                CrucibleError::Contract(format!("`{key}` element must be JSON object"))
            })?;
            f(m)
        })
        .collect()
}

fn parse_vocab(obj: &serde_json::Map<String, Value>) -> Result<VocabContract, CrucibleError> {
    Ok(VocabContract {
        vocabulary: req_u64(obj, "vocabulary")?,
        input_vocabulary: req_u64(obj, "input_vocabulary")?,
        eos_token_ids: parse_u32_vec(obj, "eos_token_ids")?,
        rejected_tokens: parse_u32_vec(obj, "rejected_tokens")?,
    })
}

fn parse_float_range(
    obj: &serde_json::Map<String, Value>,
) -> Result<SamplingFloatRange, CrucibleError> {
    Ok(SamplingFloatRange {
        min: opt_f32(obj, "min")?,
        max: opt_f32(obj, "max")?,
    })
}

fn parse_int_range(obj: &serde_json::Map<String, Value>) -> Result<SamplingIntRange, CrucibleError> {
    Ok(SamplingIntRange {
        min: opt_i64(obj, "min")?.map(|x| x as i32),
        max: opt_i64(obj, "max")?.map(|x| x as i32),
    })
}

fn parse_sampling(
    obj: &serde_json::Map<String, Value>,
) -> Result<DefaultSamplingParameters, CrucibleError> {
    let mut ranges = if let Some(robj) = obj.get("ranges").and_then(Value::as_object) {
        Some(SamplingRanges {
            temperature: robj
                .get("temperature")
                .and_then(Value::as_object)
                .map(parse_float_range)
                .transpose()?,
            top_k: robj
                .get("top_k")
                .and_then(Value::as_object)
                .map(parse_int_range)
                .transpose()?,
            top_p: robj
                .get("top_p")
                .and_then(Value::as_object)
                .map(parse_float_range)
                .transpose()?,
            min_p: robj
                .get("min_p")
                .and_then(Value::as_object)
                .map(parse_float_range)
                .transpose()?,
            repetition_penalty: robj
                .get("repetition_penalty")
                .and_then(Value::as_object)
                .map(parse_float_range)
                .transpose()?,
            presence_penalty: robj
                .get("presence_penalty")
                .and_then(Value::as_object)
                .map(parse_float_range)
                .transpose()?,
            frequency_penalty: robj
                .get("frequency_penalty")
                .and_then(Value::as_object)
                .map(parse_float_range)
                .transpose()?,
        })
    } else {
        None
    };

    if ranges.is_none() {
        if let Some(tb) = obj.get("temperature_bounds").and_then(Value::as_object) {
            ranges = Some(SamplingRanges {
                temperature: Some(parse_float_range(tb)?),
                top_k: None,
                top_p: None,
                min_p: None,
                repetition_penalty: None,
                presence_penalty: None,
                frequency_penalty: None,
            });
        }
    }

    Ok(DefaultSamplingParameters {
        seed: opt_u64(obj, "seed")?,
        temperature: opt_f32(obj, "temperature")?.unwrap_or(0.0),
        top_k: opt_i64(obj, "top_k")?.unwrap_or(0) as i32,
        top_p: opt_f32(obj, "top_p")?.unwrap_or(1.0),
        min_p: opt_f32(obj, "min_p")?.unwrap_or(0.0),
        repetition_penalty: opt_f32(obj, "repetition_penalty")?.unwrap_or(1.0),
        presence_penalty: opt_f32(obj, "presence_penalty")?.unwrap_or(0.0),
        frequency_penalty: opt_f32(obj, "frequency_penalty")?.unwrap_or(0.0),
        ranges,
    })
}

fn parse_vision(obj: &serde_json::Map<String, Value>) -> Result<VisionCapacity, CrucibleError> {
    Ok(VisionCapacity {
        feature_slots: opt_u64(obj, "feature_slots")?.unwrap_or(0),
        features_per_request: opt_u64(obj, "features_per_request")?.unwrap_or(0),
        max_images: opt_u64(obj, "max_images")?
            .or(opt_u64(obj, "max_images_per_request")?)
            .unwrap_or(0),
        patches_per_feature: opt_u64(obj, "patches_per_feature")?.unwrap_or(0),
        patch_capacities: parse_u64_vec(obj, "patch_capacities")?,
        patch_size: opt_u64(obj, "patch_size")?.unwrap_or(0) as u32,
        image_token_id: opt_u64(obj, "image_token_id")?.unwrap_or(0) as u32,
        image_newline_token_id: opt_u64(obj, "image_newline_token_id")?.unwrap_or(0) as u32,
        image_end_token_id: opt_u64(obj, "image_end_token_id")?.unwrap_or(0) as u32,
    })
}

fn parse_tool_kind(val: &Value) -> Result<i32, CrucibleError> {
    if let Some(n) = val.as_i64() {
        return Ok(n as i32);
    }
    if let Some(s) = val.as_str() {
        let k = match s.trim().to_ascii_lowercase().as_str() {
            "unspecified" => ToolParserKind::Unspecified,
            "xml_function_call" => ToolParserKind::XmlFunctionCall,
            "argument_tags" => ToolParserKind::ArgumentTags,
            "dsml" => ToolParserKind::Dsml,
            "xtml" => ToolParserKind::Xtml,
            "minimax_xml" => ToolParserKind::MinimaxXml,
            "call_block" => ToolParserKind::CallBlock,
            "atem" => ToolParserKind::Atem,
            "tml_json" => ToolParserKind::TmlJson,
            "delimited_args_json" => ToolParserKind::DelimitedArgsJson,
            "tagged_call_brace" => ToolParserKind::TaggedCallBrace,
            other => {
                return Err(CrucibleError::Contract(format!(
                    "unknown ToolParserKind `{other}`"
                )))
            }
        };
        return Ok(k as i32);
    }
    Err(CrucibleError::Contract("invalid ToolParserKind".to_string()))
}

fn parse_reasoning_kind(val: &Value) -> Result<i32, CrucibleError> {
    if let Some(n) = val.as_i64() {
        return Ok(n as i32);
    }
    if let Some(s) = val.as_str() {
        let k = match s.trim().to_ascii_lowercase().as_str() {
            "unspecified" => ReasoningParserKind::Unspecified,
            "think_tags" => ReasoningParserKind::ThinkTags,
            "xtml_think" => ReasoningParserKind::XtmlThink,
            "mm_think" => ReasoningParserKind::MmThink,
            "channel_thought" => ReasoningParserKind::ChannelThought,
            "recipient_headers" => ReasoningParserKind::RecipientHeaders,
            "content_headers" => ReasoningParserKind::ContentHeaders,
            other => {
                return Err(CrucibleError::Contract(format!(
                    "unknown ReasoningParserKind `{other}`"
                )))
            }
        };
        return Ok(k as i32);
    }
    Err(CrucibleError::Contract(
        "invalid ReasoningParserKind".to_string(),
    ))
}

fn parse_image_preprocessor_kind(val: &Value) -> Result<i32, CrucibleError> {
    if let Some(n) = val.as_i64() {
        return Ok(n as i32);
    }
    if let Some(s) = val.as_str() {
        let k = match s.trim().to_ascii_lowercase().as_str() {
            "unspecified" => ImagePreprocessorKind::Unspecified,
            "standard_rgb_resize" => ImagePreprocessorKind::StandardRgbResize,
            "dynamic_patch_grid" => ImagePreprocessorKind::DynamicPatchGrid,
            "row_major_grid" => ImagePreprocessorKind::RowMajorGrid,
            "patch_merge" => ImagePreprocessorKind::PatchMerge,
            "padded_grid" => ImagePreprocessorKind::PaddedGrid,
            other => {
                return Err(CrucibleError::Contract(format!(
                    "unknown ImagePreprocessorKind `{other}`"
                )))
            }
        };
        return Ok(k as i32);
    }
    Err(CrucibleError::Contract(
        "invalid ImagePreprocessorKind".to_string(),
    ))
}

fn parse_image_layout_kind(val: &Value) -> Result<i32, CrucibleError> {
    if let Some(n) = val.as_i64() {
        return Ok(n as i32);
    }
    if let Some(s) = val.as_str() {
        let k = match s.trim().to_ascii_lowercase().as_str() {
            "unspecified" => ImageLayoutKind::Unspecified,
            "patch_flat_nhwc" => ImageLayoutKind::PatchFlatNhwc,
            "merged_spatial_2x2" => ImageLayoutKind::MergedSpatial2x2,
            "bracketed_tokens" => ImageLayoutKind::BracketedTokens,
            "class_token" => ImageLayoutKind::ClassToken,
            other => {
                return Err(CrucibleError::Contract(format!(
                    "unknown ImageLayoutKind `{other}`"
                )))
            }
        };
        return Ok(k as i32);
    }
    Err(CrucibleError::Contract(
        "invalid ImageLayoutKind".to_string(),
    ))
}

fn parse_frontend(obj: &serde_json::Map<String, Value>) -> Result<FrontendContract, CrucibleError> {
    let tools = match obj.get("tools") {
        Some(Value::Object(t)) => Some(ToolParser {
            kind: t
                .get("kind")
                .map(parse_tool_kind)
                .transpose()?
                .unwrap_or(0),
            wrapping_newlines: opt_u64(t, "wrapping_newlines")?.unwrap_or(0) as u32,
            tag_separator: opt_str(t, "tag_separator").unwrap_or_default(),
            call_open: opt_str(t, "call_open").unwrap_or_default(),
            call_close: opt_str(t, "call_close").unwrap_or_default(),
            block_open: opt_str(t, "block_open").unwrap_or_default(),
            block_close: opt_str(t, "block_close").unwrap_or_default(),
            key_open: opt_str(t, "key_open").unwrap_or_default(),
            key_close: opt_str(t, "key_close").unwrap_or_default(),
            value_open: opt_str(t, "value_open").unwrap_or_default(),
            value_close: opt_str(t, "value_close").unwrap_or_default(),
        }),
        _ => None,
    };
    let reasoning = match obj.get("reasoning") {
        Some(Value::Object(r)) => Some(ReasoningParser {
            kind: r
                .get("kind")
                .map(parse_reasoning_kind)
                .transpose()?
                .unwrap_or(0),
            open: opt_str(r, "open")
                .or_else(|| opt_str(r, "open_tag"))
                .unwrap_or_default(),
            close: opt_str(r, "close")
                .or_else(|| opt_str(r, "close_tag"))
                .unwrap_or_default(),
            wrapping_newlines: opt_u64(r, "wrapping_newlines")?.unwrap_or(0) as u32,
            terminal_markers: parse_str_vec(r, "terminal_markers")?,
        }),
        _ => None,
    };
    let image_preprocessor = match obj.get("image_preprocessor") {
        None | Some(Value::Null) => None,
        Some(v) => Some(parse_image_preprocessor_kind(v)?),
    };
    let image_layout = match obj.get("image_layout") {
        None | Some(Value::Null) => None,
        Some(v) => Some(parse_image_layout_kind(v)?),
    };
    Ok(FrontendContract {
        tools,
        reasoning,
        image_preprocessor,
        image_layout,
        position_dimensions: opt_u64(obj, "position_dimensions")?.unwrap_or(1) as u32,
        assistant_marker: opt_str(obj, "assistant_marker").unwrap_or_default(),
        message_end_markers: parse_str_vec(obj, "message_end_markers")?,
        supported_reasoning_efforts: parse_str_vec(obj, "supported_reasoning_efforts")?,
        default_reasoning_effort: opt_str(obj, "default_reasoning_effort").unwrap_or_default(),
    })
}

fn parse_cache_geometry(
    obj: &serde_json::Map<String, Value>,
) -> Result<CacheGeometry, CrucibleError> {
    let planes = parse_vec_opt(obj, "planes", |p| {
        Ok(PagePlane {
            name: req_str(p, "name")?,
            unit_bytes: req_u64(p, "unit_bytes")?,
        })
    })?;
    Ok(CacheGeometry {
        page_tokens: req_u64(obj, "page_tokens")?,
        planes,
        row_plane_name: req_str(obj, "row_plane_name")?,
        row_bytes: req_u64(obj, "row_bytes")?,
    })
}

fn parse_continuation(
    obj: &serde_json::Map<String, Value>,
) -> Result<ContinuationLayout, CrucibleError> {
    let regions = parse_vec_opt(obj, "regions", |r| {
        Ok(StateRegion {
            name: req_str(r, "name")?,
            offset_bytes: req_u64(r, "offset_bytes")?,
            size_bytes: req_u64(r, "size_bytes")?,
        })
    })?;
    Ok(ContinuationLayout {
        row_bytes: req_u64(obj, "row_bytes")?,
        regions,
        state_rows_per_request: opt_u64(obj, "state_rows_per_request")?.unwrap_or(1),
    })
}

fn parse_tiered_slab(obj: &serde_json::Map<String, Value>) -> Result<TieredSlabDesc, CrucibleError> {
    let sha_bytes = match obj.get("shard_sha256") {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::String(hex_str)) if hex_str.is_empty() => Vec::new(),
        Some(Value::String(hex_str)) => {
            if hex_str.len() != 64 {
                return Err(CrucibleError::Contract(format!(
                    "tiered_slab `shard_sha256` must be 64 hex chars (got len {})",
                    hex_str.len()
                )));
            }
            hex::decode(hex_str).map_err(|e| {
                CrucibleError::Contract(format!("invalid tiered_slab shard_sha256: {e}"))
            })?
        }
        Some(other) => {
            return Err(CrucibleError::Contract(format!(
                "tiered_slab `shard_sha256` must be a hex string, got {other}"
            )))
        }
    };
    let id_u64 = req_u64(obj, "id")?;
    let id = u32::try_from(id_u64).map_err(|_| {
        CrucibleError::Contract(format!("tiered_slab `id` ({id_u64}) overflows u32"))
    })?;
    let layer_index_u64 = opt_u64(obj, "layer_index")?.unwrap_or(0);
    let layer_index = u32::try_from(layer_index_u64).map_err(|_| {
        CrucibleError::Contract(format!(
            "tiered_slab `layer_index` ({layer_index_u64}) overflows u32"
        ))
    })?;
    let pin_resident = match obj.get("pin_resident") {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(other) => {
            return Err(CrucibleError::Contract(format!(
                "tiered_slab `pin_resident` must be a boolean, got {other}"
            )))
        }
    };
    Ok(TieredSlabDesc {
        id,
        name: req_str(obj, "name")?,
        layer_index,
        byte_length: req_u64(obj, "byte_length")?,
        data_offset: opt_u64(obj, "data_offset")?.unwrap_or(0),
        shard_filename: req_str(obj, "shard_filename")?,
        shard_sha256: sha_bytes,
        pin_resident,
    })
}

fn parse_embedding_table(
    obj: &serde_json::Map<String, Value>,
) -> Result<EmbeddingTableDesc, CrucibleError> {
    let shard_sha256 = match obj.get("shard_sha256") {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::String(s)) => {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                Vec::new()
            } else {
                hex::decode(trimmed).map_err(|e| {
                    CrucibleError::Contract(format!("invalid embedding table shard_sha256 hex: {e}"))
                })?
            }
        }
        Some(Value::Array(arr)) => arr
            .iter()
            .map(|v| {
                v.as_u64()
                    .and_then(|n| u8::try_from(n).ok())
                    .ok_or_else(|| {
                        CrucibleError::Contract(
                            "shard_sha256 array elements must be bytes (0..=255)".to_string(),
                        )
                    })
            })
            .collect::<Result<Vec<u8>, _>>()?,
        Some(_) => {
            return Err(CrucibleError::Contract(
                "embedding table shard_sha256 must be a hex string or byte array".to_string(),
            ))
        }
    };
    Ok(EmbeddingTableDesc {
        id: req_u64(obj, "id")? as u32,
        name: req_str(obj, "name")?,
        rows: req_u64(obj, "rows")?,
        embedding_width: req_u64(obj, "embedding_width")? as u32,
        scale_block: opt_u64(obj, "scale_block")?.unwrap_or(0) as u32,
        row_bytes: opt_u64(obj, "row_bytes")?.unwrap_or(0) as u32,
        scale_row_bytes: opt_u64(obj, "scale_row_bytes")?.unwrap_or(0) as u32,
        ngram_max_order: opt_u64(obj, "ngram_max_order")?.unwrap_or(0) as u32,
        hash_multipliers: parse_u64_vec(obj, "hash_multipliers")?,
        head_vocab_sizes: parse_u64_vec(obj, "head_vocab_sizes")?,
        head_offsets: parse_u64_vec(obj, "head_offsets")?,
        canonical_map_asset: opt_str(obj, "canonical_map_asset").unwrap_or_default(),
        shard_filename: opt_str(obj, "shard_filename").unwrap_or_default(),
        shard_sha256,
    })
}

fn parse_program_kind(val: &Value) -> Result<i32, CrucibleError> {
    if let Some(n) = val.as_i64() {
        return Ok(n as i32);
    }
    if let Some(s) = val.as_str() {
        let k = match s.trim().to_ascii_lowercase().as_str() {
            "init" => ProgramKind::Init,
            "restore" => ProgramKind::Restore,
            "snapshot" => ProgramKind::Snapshot,
            "prefill" => ProgramKind::Prefill,
            "terminal_prefill" => ProgramKind::TerminalPrefill,
            "scored_prefill" => ProgramKind::ScoredPrefill,
            "decode" => ProgramKind::Decode,
            "speculative" => ProgramKind::Speculative,
            "mixed" => ProgramKind::Mixed,
            "resume" => ProgramKind::Resume,
            "vision" => ProgramKind::Vision,
            "startup_tuning" => ProgramKind::StartupTuning,
            "speculative_draft" => ProgramKind::SpeculativeDraft,
            "encode" => ProgramKind::Encode,
            "diffusion_encode" => ProgramKind::DiffusionEncode,
            "diffusion_denoise" => ProgramKind::DiffusionDenoise,
            "diffusion_decode" => ProgramKind::DiffusionDecode,
            "patch_begin" => ProgramKind::PatchBegin,
            "patch_accumulate" => ProgramKind::PatchAccumulate,
            "patch_commit" => ProgramKind::PatchCommit,
            other => {
                return Err(CrucibleError::Contract(format!(
                    "unknown ProgramKind `{other}`"
                )))
            }
        };
        return Ok(k as i32);
    }
    Err(CrucibleError::Contract("invalid ProgramKind".to_string()))
}

fn parse_arg_binding(obj: &serde_json::Map<String, Value>) -> Result<ArgBinding, CrucibleError> {
    let slot = req_u64(obj, "slot")? as u32;
    let target = if let Some(bo) = obj.get("buffer_offset").and_then(Value::as_object) {
        Some(ArgBindingTarget::BufferOffset(AllocationOffset {
            allocation_id: req_u64(bo, "allocation_id")? as u32,
            byte_offset: opt_u64(bo, "byte_offset")?.unwrap_or(0),
        }))
    } else if let Some(tid) = opt_u64(obj, "tensor_desc_id")? {
        Some(ArgBindingTarget::TensorDescId(tid as u32))
    } else if let Some(aid) = opt_u64(obj, "allocation_id")? {
        Some(ArgBindingTarget::BufferOffset(AllocationOffset {
            allocation_id: aid as u32,
            byte_offset: opt_u64(obj, "byte_offset")?.unwrap_or(0),
        }))
    } else {
        None
    };
    Ok(ArgBinding { slot, target })
}

fn parse_value_source(val: &Value) -> Result<i32, CrucibleError> {
    if let Some(n) = val.as_i64() {
        return Ok(n as i32);
    }
    if let Some(s) = val.as_str() {
        let norm = s.trim().to_ascii_lowercase();
        let stripped = norm.strip_prefix("value_source_").unwrap_or(&norm);
        let src = match stripped {
            "unspecified" => ValueSource::Unspecified,
            "constant" => ValueSource::Constant,
            "request_slot" => ValueSource::RequestSlot,
            "request_generation" => ValueSource::RequestGeneration,
            "live_rows" => ValueSource::LiveRows,
            "query_length" => ValueSource::QueryLength,
            "sample_enabled" => ValueSource::SampleEnabled,
            "prompt_token" => ValueSource::PromptToken,
            "pending_token" => ValueSource::PendingToken,
            "prompt_position" => ValueSource::PromptPosition,
            "page_table" => ValueSource::PageTable,
            "live_state_rows" => ValueSource::LiveStateRows,
            "prefix_state_row" => ValueSource::PrefixStateRow,
            "snapshot_state_row" => ValueSource::SnapshotStateRow,
            "consumed_tokens" => ValueSource::ConsumedTokens,
            "prefill_row" => ValueSource::PrefillRow,
            "sampling_seed" => ValueSource::SamplingSeed,
            "sampling_parameters" => ValueSource::SamplingParameters,
            "grammar_mask" => ValueSource::GrammarMask,
            "speculative_prefix_limit" => ValueSource::SpeculativePrefixLimit,
            "image_tensor" => ValueSource::ImageTensor,
            "frame_index" => ValueSource::FrameIndex,
            "submission_sequence" => ValueSource::SubmissionSequence,
            "embedding_rows" => ValueSource::EmbeddingRows,
            "embedding_scales" => ValueSource::EmbeddingScales,
            "core_parameter" => ValueSource::CoreParameter,
            "draft_tokens" => ValueSource::DraftTokens,
            "vision_grid_thw" => ValueSource::VisionGridThw,
            "shared_prefix_length" => ValueSource::SharedPrefixLength,
            "embedding_f32" => ValueSource::EmbeddingF32,
            "score_f32" => ValueSource::ScoreF32,
            "diffusion_step_index" => ValueSource::DiffusionStepIndex,
            "diffusion_step_count" => ValueSource::DiffusionStepCount,
            "diffusion_seed" => ValueSource::DiffusionSeed,
            "diffusion_bucket_index" => ValueSource::DiffusionBucketIndex,
            "diffusion_dims" => ValueSource::DiffusionDims,
            "image_feature_slot" => ValueSource::ImageFeatureSlot,
            "media_output_bytes" => ValueSource::MediaOutputBytes,
            "audio_output_bytes" => ValueSource::AudioOutputBytes,
            "reference_media_meta" => ValueSource::ReferenceMediaMeta,
            "negative_prompt_token" => ValueSource::NegativePromptToken,
            "negative_query_length" => ValueSource::NegativeQueryLength,
            "adapter_scale" => ValueSource::AdapterScale,
            "tiered_slab_slot" => ValueSource::TieredSlabSlot,
            other => {
                return Err(CrucibleError::Contract(format!(
                    "unknown ValueSource `{other}`"
                )))
            }
        };
        return Ok(src as i32);
    }
    Err(CrucibleError::Contract("invalid ValueSource".to_string()))
}

fn parse_input_indexing(val: &Value) -> Result<i32, CrucibleError> {
    if let Some(n) = val.as_i64() {
        return Ok(n as i32);
    }
    if let Some(s) = val.as_str() {
        let norm = s.trim().to_ascii_lowercase();
        let stripped = norm.strip_prefix("input_indexing_").unwrap_or(&norm);
        let idx = match stripped {
            "unspecified" => InputIndexing::Unspecified,
            "scalar" => InputIndexing::Scalar,
            "submission_row" => InputIndexing::SubmissionRow,
            "request_row" => InputIndexing::RequestRow,
            "packed_token" => InputIndexing::PackedToken,
            "active_row" => InputIndexing::ActiveRow,
            other => {
                return Err(CrucibleError::Contract(format!(
                    "unknown InputIndexing `{other}`"
                )))
            }
        };
        return Ok(idx as i32);
    }
    Err(CrucibleError::Contract("invalid InputIndexing".to_string()))
}

fn parse_core_parameter(
    obj: &serde_json::Map<String, Value>,
) -> Result<CoreParameterSpec, CrucibleError> {
    let name = req_str(obj, "name")?;
    let default_value = opt_f32(obj, "default_value")?.unwrap_or(0.0);
    let min_value = opt_f32(obj, "min_value")?.unwrap_or(0.0);
    let max_value = opt_f32(obj, "max_value")?.unwrap_or(1.0);
    let affects_prefix_cache = match obj.get("affects_prefix_cache") {
        None | Some(Value::Null) => false,
        Some(v) => v.as_bool().ok_or_else(|| {
            CrucibleError::Contract("field `affects_prefix_cache` must be bool".to_string())
        })?,
    };
    let parameter_index = opt_u64(obj, "parameter_index")?.unwrap_or(0) as u32;
    Ok(CoreParameterSpec {
        name,
        default_value,
        min_value,
        max_value,
        affects_prefix_cache,
        parameter_index,
    })
}

fn parse_speculative(
    obj: &serde_json::Map<String, Value>,
) -> Result<SpeculativeContract, CrucibleError> {
    let method = opt_str(obj, "method").unwrap_or_else(|| "none".to_string());
    let draft_tokens = opt_u64(obj, "draft_tokens")?.unwrap_or(0) as u32;
    let ring_entries = opt_u64(obj, "ring_entries")?.unwrap_or(0) as u32;
    let target_layer_ids = parse_u32_vec(obj, "target_layer_ids")?;
    let ple_storage = opt_str(obj, "ple_storage").unwrap_or_else(|| "none".to_string());
    let valid_vocabulary = opt_u64(obj, "valid_vocabulary")?.unwrap_or(0) as u32;
    Ok(SpeculativeContract {
        method,
        draft_tokens,
        ring_entries,
        target_layer_ids,
        ple_storage,
        valid_vocabulary,
    })
}

fn parse_graph(obj: &serde_json::Map<String, Value>) -> Result<GraphContract, CrucibleError> {
    let kind = obj
        .get("kind")
        .ok_or_else(|| CrucibleError::Contract("graph missing `kind`".to_string()))
        .and_then(parse_program_kind)?;

    let inputs = parse_vec_opt(obj, "inputs", |i| {
        let source = match i.get("source") {
            None | Some(Value::Null) => ValueSource::Unspecified as i32,
            Some(v) => parse_value_source(v)?,
        };
        let indexing = match i.get("indexing") {
            None | Some(Value::Null) => InputIndexing::Unspecified as i32,
            Some(v) => parse_input_indexing(v)?,
        };
        Ok(ValueBinding {
            allocation_id: req_u64(i, "allocation_id")? as u32,
            byte_offset: opt_u64(i, "byte_offset")?.unwrap_or(0),
            source,
            indexing,
            value_offset: opt_i64(i, "value_offset")?.unwrap_or(0),
            padding: opt_i64(i, "padding")?.unwrap_or(0),
            core_parameter_index: opt_u64(i, "core_parameter_index")?.unwrap_or(0) as u32,
            embedding_table_id: opt_u64(i, "embedding_table_id")?.unwrap_or(0) as u32,
        })
    })?;

    let state_key = if obj.contains_key("state") {
        "state"
    } else {
        "state_accesses"
    };
    let state = parse_vec_opt(obj, state_key, |s| {
        Ok(StateAccess {
            allocation_id: req_u64(s, "allocation_id")? as u32,
            offset_bytes: opt_u64(s, "offset_bytes")?.unwrap_or(0),
            stride_bytes: opt_u64(s, "stride_bytes")?.unwrap_or(0),
            nbytes: opt_u64(s, "nbytes")?.unwrap_or(0),
            access: opt_i64(s, "access")?.unwrap_or(StateAccessKind::Unspecified as i64) as i32,
        })
    })?;

    let draft_cursor = obj
        .get("draft_cursor")
        .and_then(Value::as_object)
        .map(|dc| {
            Ok::<_, CrucibleError>(CompletionCursor {
                allocation_id: req_u64(dc, "allocation_id")? as u32,
                offset_bytes: opt_u64(dc, "offset_bytes")?.unwrap_or(0),
                lag_tokens: opt_u64(dc, "lag_tokens")?.unwrap_or(0),
            })
        })
        .transpose()?;

    let tuned_bindings = parse_vec_opt(obj, "tuned_bindings", |tb| {
        Ok(TunedBinding {
            allocation_id: req_u64(tb, "allocation_id")? as u32,
            tuning_program: req_str(tb, "tuning_program")?,
        })
    })?;

    let mut arg_bindings = parse_vec_opt(obj, "arg_bindings", parse_arg_binding)?;
    if arg_bindings.is_empty() {
        if let Some(ops) = obj.get("ops").and_then(Value::as_array) {
            for op in ops {
                if let Some(op_obj) = op.as_object() {
                    let op_bindings = parse_vec_opt(op_obj, "bindings", parse_arg_binding)?;
                    for b in op_bindings {
                        if !arg_bindings.contains(&b) {
                            arg_bindings.push(b);
                        }
                    }
                }
            }
        }
    }

    Ok(GraphContract {
        name: req_str(obj, "name")?,
        kind,
        batch_capacity: opt_u64(obj, "batch_capacity")?.unwrap_or(1),
        token_capacity: opt_u64(obj, "token_capacity")?.unwrap_or(0),
        prefill_capacity: opt_u64(obj, "prefill_capacity")?.unwrap_or(0),
        draft_tokens: opt_u64(obj, "draft_tokens")?.map(|v| v as u32),
        verify_tokens: opt_u64(obj, "verify_tokens")?.map(|v| v as u32),
        packed_token_capacity: opt_u64(obj, "packed_token_capacity")?.unwrap_or(0),
        state_rows_per_request: opt_u64(obj, "state_rows_per_request")?.unwrap_or(1),
        inputs,
        state,
        draft_cursor,
        embedding_tables: parse_u32_vec(obj, "embedding_tables")?,
        tuned_bindings,
        arg_bindings,
        media_bucket_index: opt_u64(obj, "media_bucket_index")?
            .map(|v| {
                u32::try_from(v).map_err(|_| {
                    CrucibleError::Contract(format!(
                        "graph `media_bucket_index` ({v}) overflows u32"
                    ))
                })
            })
            .transpose()?,
        patch_target: opt_str(obj, "patch_target").unwrap_or_default(),
    })
}

fn parse_bytes_field(
    obj: &serde_json::Map<String, Value>,
    key: &str,
) -> Result<Vec<u8>, CrucibleError> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(Vec::new()),
        Some(Value::String(s)) => {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                Ok(Vec::new())
            } else {
                hex::decode(trimmed)
                    .map_err(|e| CrucibleError::Contract(format!("invalid `{key}` hex: {e}")))
            }
        }
        Some(Value::Array(arr)) => arr
            .iter()
            .map(|v| {
                v.as_u64()
                    .and_then(|n| u8::try_from(n).ok())
                    .ok_or_else(|| {
                        CrucibleError::Contract(format!(
                            "`{key}` array elements must be bytes (0..=255)"
                        ))
                    })
            })
            .collect(),
        Some(_) => Err(CrucibleError::Contract(format!(
            "`{key}` must be a hex string or byte array"
        ))),
    }
}

fn parse_adapter_info(obj: &serde_json::Map<String, Value>) -> Result<AdapterInfo, CrucibleError> {
    let staging_allocation_id = match opt_u64(obj, "staging_allocation_id")? {
        Some(v) => checked_u32(v, "staging_allocation_id")?,
        None => 0,
    };
    Ok(AdapterInfo {
        base_model_identity: req_str(obj, "base_model_identity")?,
        adapter_name: req_str(obj, "adapter_name")?,
        source_base_core_id: parse_bytes_field(obj, "source_base_core_id")?,
        default_scale: opt_f32(obj, "default_scale")?.unwrap_or(1.0),
        staging_allocation_id,
        staging_nbytes: opt_u64(obj, "staging_nbytes")?.unwrap_or(0),
    })
}

fn parse_adapter_base_span(
    obj: &serde_json::Map<String, Value>,
) -> Result<AdapterBaseSpan, CrucibleError> {
    let base_allocation_id = checked_u32(req_u64(obj, "base_allocation_id")?, "base_allocation_id")?;
    Ok(AdapterBaseSpan {
        base_allocation_id,
        byte_offset: opt_u64(obj, "byte_offset")?.unwrap_or(0),
        byte_length: req_u64(obj, "byte_length")?,
        base_payload_sha256: parse_bytes_field(obj, "base_payload_sha256")?,
    })
}

/// Compute the zero-I/O 32-byte SHA-256 base-span metadata commitment for a base ingot's
/// allocation span `[byte_offset, byte_offset + byte_length)` using `superalloy-ingot`.
pub fn compute_base_span_metadata_commitment_native(
    base_ingot_path: &Path,
    base_allocation_id: u32,
    byte_offset: u64,
    byte_length: u64,
    deployment_id: Option<&str>,
    rank: u32,
) -> Result<String, CrucibleError> {
    let container = IngotContainer::open(base_ingot_path)?;
    let protected = container.protected_core();
    let mut selected: Option<(usize, DeploymentBody)> = None;
    for (dep_pos, signed_dep) in protected.deployments.iter().enumerate() {
        let dep_body = DeploymentBody::decode(signed_dep.body.as_slice())
            .map_err(superalloy_ingot::IngotError::from)?;
        if deployment_id.is_none_or(|wanted| dep_body.deployment_id == wanted) {
            selected = Some((dep_pos, dep_body));
            break;
        }
    }
    let (dep_pos, dep_body) = selected.ok_or_else(|| {
        CrucibleError::Contract(format!(
            "deployment {:?} not found in base ingot `{}`",
            deployment_id,
            base_ingot_path.display()
        ))
    })?;
    let dep_index = u32::try_from(dep_pos).map_err(|_| {
        CrucibleError::Contract(format!("deployment index {dep_pos} overflows u32"))
    })?;
    let serving = dep_body.contract.ok_or_else(|| {
        CrucibleError::Contract("base deployment missing ServingContract".to_string())
    })?;
    let signed_rank = protected
        .ranks
        .iter()
        .find(|r| r.deployment == dep_index && r.rank == rank)
        .ok_or_else(|| {
            CrucibleError::Contract(format!(
                "rank {rank} not found in deployment `{}`",
                dep_body.deployment_id
            ))
        })?;
    let rank_body = RankBody::decode(signed_rank.body.as_slice())
        .map_err(superalloy_ingot::IngotError::from)?;
    let prepared = PreparedContract::new(serving, rank_body.allocations, rank_body.initializers);
    let digest = compute_base_span_metadata_commitment(
        &prepared,
        base_allocation_id,
        byte_offset,
        byte_length,
    )?;
    Ok(hex::encode(digest))
}

fn parse_diffusion_contract(
    obj: &serde_json::Map<String, Value>,
) -> Result<DiffusionContract, CrucibleError> {
    let req_u32_field = |m: &serde_json::Map<String, Value>, key: &str| -> Result<u32, CrucibleError> {
        let v = opt_u64(m, key)?.ok_or_else(|| {
            CrucibleError::Contract(format!("diffusion contract missing required integer `{key}`"))
        })?;
        u32::try_from(v)
            .map_err(|_| CrucibleError::Contract(format!("diffusion `{key}` ({v}) overflows u32")))
    };
    let opt_u32_field =
        |m: &serde_json::Map<String, Value>, key: &str, default: u32| -> Result<u32, CrucibleError> {
            match opt_u64(m, key)? {
                Some(v) => u32::try_from(v).map_err(|_| {
                    CrucibleError::Contract(format!("diffusion `{key}` ({v}) overflows u32"))
                }),
                None => Ok(default),
            }
        };
    let opt_bool_field =
        |m: &serde_json::Map<String, Value>, key: &str, default: bool| -> Result<bool, CrucibleError> {
            match m.get(key) {
                None | Some(Value::Null) => Ok(default),
                Some(Value::Bool(b)) => Ok(*b),
                Some(other) => Err(CrucibleError::Contract(format!(
                    "diffusion `{key}` must be a boolean, got {other}"
                ))),
            }
        };

    let modality = match obj.get("modality") {
        Some(Value::Number(n)) => {
            let v = n.as_i64().ok_or_else(|| {
                CrucibleError::Contract(format!("invalid integer MediaModality `{n}`"))
            })?;
            let iv = i32::try_from(v).map_err(|_| {
                CrucibleError::Contract(format!("MediaModality `{v}` overflows i32"))
            })?;
            match MediaModality::try_from(iv) {
                Ok(m) if m != MediaModality::Unspecified => m as i32,
                _ => {
                    return Err(CrucibleError::Contract(format!(
                        "invalid or unspecified MediaModality `{v}`"
                    )))
                }
            }
        }
        Some(Value::String(s)) => match s.trim().to_ascii_lowercase().as_str() {
            "image" => MediaModality::Image as i32,
            "video" => MediaModality::Video as i32,
            "audio" => MediaModality::Audio as i32,
            "audio_video" => MediaModality::AudioVideo as i32,
            other => {
                return Err(CrucibleError::Contract(format!(
                    "unknown MediaModality `{other}`"
                )))
            }
        },
        other => {
            return Err(CrucibleError::Contract(format!(
                "diffusion `modality` must be a valid MediaModality int or string, got {other:?}"
            )))
        }
    };

    let pixel_format = match obj.get("pixel_format") {
        None | Some(Value::Null) => MediaPixelFormat::Unspecified as i32,
        Some(Value::Number(n)) => {
            let v = n.as_i64().ok_or_else(|| {
                CrucibleError::Contract(format!("invalid integer MediaPixelFormat `{n}`"))
            })?;
            let iv = i32::try_from(v).map_err(|_| {
                CrucibleError::Contract(format!("MediaPixelFormat `{v}` overflows i32"))
            })?;
            MediaPixelFormat::try_from(iv).map_err(|_| {
                CrucibleError::Contract(format!("unknown MediaPixelFormat `{v}`"))
            })? as i32
        }
        Some(Value::String(s)) => match s.trim().to_ascii_lowercase().as_str() {
            "rgb8" => MediaPixelFormat::Rgb8 as i32,
            "rgba8" => MediaPixelFormat::Rgba8 as i32,
            "nv12" => MediaPixelFormat::Nv12 as i32,
            "unspecified" | "" => MediaPixelFormat::Unspecified as i32,
            other => {
                return Err(CrucibleError::Contract(format!(
                    "unknown MediaPixelFormat `{other}`"
                )))
            }
        },
        Some(other) => {
            return Err(CrucibleError::Contract(format!(
                "diffusion `pixel_format` must be int or string, got {other}"
            )))
        }
    };

    let audio_format = match obj.get("audio_format") {
        None | Some(Value::Null) => AudioPcmFormat::Unspecified as i32,
        Some(Value::Number(n)) => {
            let v = n.as_i64().ok_or_else(|| {
                CrucibleError::Contract(format!("invalid integer AudioPcmFormat `{n}`"))
            })?;
            let iv = i32::try_from(v).map_err(|_| {
                CrucibleError::Contract(format!("AudioPcmFormat `{v}` overflows i32"))
            })?;
            AudioPcmFormat::try_from(iv).map_err(|_| {
                CrucibleError::Contract(format!("unknown AudioPcmFormat `{v}`"))
            })? as i32
        }
        Some(Value::String(s)) => match s.trim().to_ascii_lowercase().as_str() {
            "pcm_s16le" => AudioPcmFormat::PcmS16le as i32,
            "pcm_f32le" => AudioPcmFormat::PcmF32le as i32,
            "unspecified" | "" => AudioPcmFormat::Unspecified as i32,
            other => {
                return Err(CrucibleError::Contract(format!(
                    "unknown AudioPcmFormat `{other}`"
                )))
            }
        },
        Some(other) => {
            return Err(CrucibleError::Contract(format!(
                "diffusion `audio_format` must be int or string, got {other}"
            )))
        }
    };

    let it = obj
        .get("iterations")
        .and_then(Value::as_object)
        .ok_or_else(|| {
            CrucibleError::Contract("diffusion `iterations` must be an object".to_string())
        })?;
    let iterations = Some(IterationBounds {
        min_steps: req_u32_field(it, "min_steps")?,
        default_steps: req_u32_field(it, "default_steps")?,
        max_steps: req_u32_field(it, "max_steps")?,
    });

    let arr = obj
        .get("buckets")
        .and_then(Value::as_array)
        .ok_or_else(|| {
            CrucibleError::Contract("diffusion `buckets` must be a non-empty array".to_string())
        })?;
    let mut buckets = Vec::with_capacity(arr.len());
    for item in arr {
        let bo = item.as_object().ok_or_else(|| {
            CrucibleError::Contract("MediaBucketSpec entry must be an object".to_string())
        })?;
        let label = bo
            .get("label")
            .and_then(Value::as_str)
            .ok_or_else(|| {
                CrucibleError::Contract("MediaBucketSpec missing string `label`".to_string())
            })?
            .to_string();
        buckets.push(MediaBucketSpec {
            bucket_index: req_u32_field(bo, "bucket_index")?,
            label,
            width: opt_u32_field(bo, "width", 0)?,
            height: opt_u32_field(bo, "height", 0)?,
            frames: opt_u32_field(bo, "frames", 1)?,
            fps_numerator: opt_u32_field(bo, "fps_numerator", 0)?,
            fps_denominator: opt_u32_field(bo, "fps_denominator", 0)?,
            audio_sample_rate_hz: opt_u32_field(bo, "audio_sample_rate_hz", 0)?,
            audio_channels: opt_u32_field(bo, "audio_channels", 0)?,
            audio_samples: opt_u64(bo, "audio_samples")?.unwrap_or(0),
            visual_output_bytes: opt_u64(bo, "visual_output_bytes")?.unwrap_or(0),
            audio_output_bytes: opt_u64(bo, "audio_output_bytes")?.unwrap_or(0),
            required_state_row_bytes: opt_u64(bo, "required_state_row_bytes")?.unwrap_or(0),
        });
    }

    let fmt_arr = obj
        .get("supported_output_formats")
        .and_then(Value::as_array)
        .ok_or_else(|| {
            CrucibleError::Contract(
                "diffusion `supported_output_formats` must be an array of strings".to_string(),
            )
        })?;
    let mut supported_output_formats = Vec::with_capacity(fmt_arr.len());
    for v in fmt_arr {
        let s = v.as_str().ok_or_else(|| {
            CrucibleError::Contract(format!(
                "diffusion `supported_output_formats` entry must be string, got {v}"
            ))
        })?;
        supported_output_formats.push(s.to_string());
    }

    let default_output_format = obj
        .get("default_output_format")
        .and_then(Value::as_str)
        .ok_or_else(|| {
            CrucibleError::Contract(
                "diffusion `default_output_format` must be a string".to_string(),
            )
        })?
        .to_string();

    Ok(DiffusionContract {
        modality,
        iterations,
        pixel_format,
        audio_format,
        default_bucket_index: opt_u32_field(obj, "default_bucket_index", 0)?,
        buckets,
        max_batch_outputs: opt_u32_field(obj, "max_batch_outputs", 1)?,
        supports_edits: opt_bool_field(obj, "supports_edits", false)?,
        supports_mask: opt_bool_field(obj, "supports_mask", false)?,
        supports_negative_prompt: opt_bool_field(obj, "supports_negative_prompt", false)?,
        max_reference_media: opt_u32_field(obj, "max_reference_media", 0)?,
        max_reference_media_bytes: opt_u64(obj, "max_reference_media_bytes")?.unwrap_or(0),
        requires_text_encoder: opt_bool_field(obj, "requires_text_encoder", true)?,
        supported_output_formats,
        default_output_format,
    })
}

fn parse_startup_tuning(
    obj: &serde_json::Map<String, Value>,
) -> Result<StartupTuningProgram, CrucibleError> {
    Ok(StartupTuningProgram {
        name: req_str(obj, "name")?,
        output_allocations: parse_u32_vec(obj, "output_allocations")?,
        status_allocation_id: req_u64(obj, "status_allocation_id")? as u32,
        status_offset: opt_u64(obj, "status_offset")?.unwrap_or(0),
    })
}

fn parse_tensor_dtype(val: &Value) -> Result<i32, CrucibleError> {
    if let Some(n) = val.as_i64() {
        return Ok(n as i32);
    }
    if let Some(s) = val.as_str() {
        let d = match s.trim().to_ascii_lowercase().as_str() {
            "bf16" => TensorDType::Bf16,
            "fp16" | "f16" => TensorDType::Fp16,
            "fp32" | "f32" => TensorDType::Fp32,
            "fp8_e4m3" => TensorDType::Fp8E4m3,
            "fp4_e2m1" => TensorDType::Fp4E2m1,
            "int8" | "i8" => TensorDType::Int8,
            "int4" => TensorDType::Int4,
            "int2" => TensorDType::Int2,
            "ue8m0" => TensorDType::Ue8m0,
            "int32" | "i32" => TensorDType::Int32,
            "int64" | "i64" => TensorDType::Int64,
            "uint32" | "u32" => TensorDType::Uint32,
            "uint8" | "u8" => TensorDType::Uint8,
            "int16" | "i16" => TensorDType::Int16,
            other => {
                return Err(CrucibleError::Contract(format!(
                    "unknown TensorDType `{other}`"
                )))
            }
        };
        return Ok(d as i32);
    }
    Err(CrucibleError::Contract("invalid TensorDType".to_string()))
}

fn parse_tensor_descriptor(
    obj: &serde_json::Map<String, Value>,
) -> Result<TensorDescriptor, CrucibleError> {
    let dimensions = parse_u64_vec(obj, "dimensions")?;
    let strides = parse_u64_vec(obj, "strides")?;
    let rank = opt_u64(obj, "rank")?.unwrap_or(dimensions.len() as u64) as u32;
    let dtype = obj
        .get("dtype")
        .ok_or_else(|| CrucibleError::Contract("tensor descriptor missing dtype".to_string()))
        .and_then(parse_tensor_dtype)?;
    let scale_plane = obj
        .get("scale_plane")
        .and_then(Value::as_object)
        .map(|sp| {
            Ok::<_, CrucibleError>(ScalePlaneDescriptor {
                scale_allocation_id: req_u64(sp, "scale_allocation_id")? as u32,
                scale_byte_offset: opt_u64(sp, "scale_byte_offset")?.unwrap_or(0),
                scale_row_stride_bytes: req_u64(sp, "scale_row_stride_bytes")?,
                block_size: opt_u64(sp, "block_size")?.unwrap_or(32) as u32,
            })
        })
        .transpose()?;
    Ok(TensorDescriptor {
        id: req_u64(obj, "id")? as u32,
        name: req_str(obj, "name")?,
        dtype,
        rank,
        dimensions,
        strides,
        data_allocation_id: req_u64(obj, "data_allocation_id")? as u32,
        data_byte_offset: opt_u64(obj, "data_byte_offset")?.unwrap_or(0),
        scale_plane,
    })
}

fn parse_storage_class(val: &Value) -> Result<i32, CrucibleError> {
    if let Some(n) = val.as_i64() {
        return Ok(n as i32);
    }
    if let Some(s) = val.as_str() {
        let c = match s.trim().to_ascii_lowercase().as_str() {
            "persistent_weights" => StorageClass::PersistentWeights,
            "retained_storage" => StorageClass::RetainedStorage,
            "scratch_arena" => StorageClass::ScratchArena,
            "transient" => StorageClass::Transient,
            other => {
                return Err(CrucibleError::Contract(format!(
                    "unknown StorageClass `{other}`"
                )))
            }
        };
        return Ok(c as i32);
    }
    Err(CrucibleError::Contract("invalid StorageClass".to_string()))
}

fn parse_dynamic_group(val: &Value) -> Result<i32, CrucibleError> {
    if let Some(n) = val.as_i64() {
        return Ok(n as i32);
    }
    if let Some(s) = val.as_str() {
        let g = match s.trim().to_ascii_lowercase().as_str() {
            "state_rows" => DynamicCapacityGroup::StateRows,
            "kv_pages" => DynamicCapacityGroup::KvPages,
            other => {
                return Err(CrucibleError::Contract(format!(
                    "unknown DynamicCapacityGroup `{other}`"
                )))
            }
        };
        return Ok(g as i32);
    }
    Err(CrucibleError::Contract(
        "invalid DynamicCapacityGroup".to_string(),
    ))
}

fn parse_allocation(
    obj: &serde_json::Map<String, Value>,
) -> Result<(Allocation, Option<String>), CrucibleError> {
    let storage_class = obj
        .get("storage_class")
        .ok_or_else(|| CrucibleError::Contract("allocation missing storage_class".to_string()))
        .and_then(parse_storage_class)?;
    let alignment = opt_u64(obj, "alignment")?.unwrap_or(256);
    let sizing = obj
        .get("sizing")
        .and_then(Value::as_object)
        .map(|s| {
            let group = s
                .get("group")
                .ok_or_else(|| CrucibleError::Contract("sizing missing group".to_string()))
                .and_then(parse_dynamic_group)?;
            Ok::<_, CrucibleError>(DynamicSizing {
                group,
                unit_bytes: req_u64(s, "unit_bytes")?,
                maximum: opt_u64(s, "maximum")?.unwrap_or(0),
            })
        })
        .transpose()?;
    let mut nbytes = opt_u64(obj, "nbytes")?.unwrap_or(0);
    if sizing.is_none()
        && nbytes == 0
        && StorageClass::try_from(storage_class) == Ok(StorageClass::ScratchArena)
    {
        nbytes = alignment.max(256);
    }
    let relocations = parse_vec_opt(obj, "relocations", |r| {
        let kind = match r.get("kind") {
            Some(v) if v.is_i64() => v.as_i64().unwrap() as i32,
            Some(Value::String(s)) => match s.trim().to_ascii_lowercase().as_str() {
                "gpu_address_64" => RelocationKind::GpuAddress64 as i32,
                "tensor_resource_id_64" => RelocationKind::TensorResourceId64 as i32,
                other => {
                    return Err(CrucibleError::Contract(format!(
                        "unknown RelocationKind `{other}`"
                    )))
                }
            },
            _ => RelocationKind::GpuAddress64 as i32,
        };
        Ok(TypedRelocation {
            offset: req_u64(r, "offset")?,
            target_allocation_id: req_u64(r, "target_allocation_id")? as u32,
            target_offset: opt_u64(r, "target_offset")?.unwrap_or(0),
            kind,
        })
    })?;

    let payload_hint = opt_str(obj, "payload_name");
    let alloc = Allocation {
        id: req_u64(obj, "id")? as u32,
        name: req_str(obj, "name")?,
        storage_class,
        nbytes,
        alignment,
        sizing,
        relocations,
    };
    Ok((alloc, payload_hint))
}

fn parse_initializer(
    obj: &serde_json::Map<String, Value>,
    name_to_pid: &BTreeMap<String, [u8; 32]>,
) -> Result<Initializer, CrucibleError> {
    let payload_id = if let Some(hex_id) = opt_str(obj, "payload_id_hex") {
        let raw = hex::decode(&hex_id)
            .map_err(|e| CrucibleError::Contract(format!("invalid payload_id_hex: {e}")))?;
        if raw.len() != 32 {
            return Err(CrucibleError::Contract(
                "payload_id_hex must decode to 32 bytes".to_string(),
            ));
        }
        raw
    } else if let Some(pname) = opt_str(obj, "payload_name") {
        name_to_pid
            .get(&pname)
            .ok_or_else(|| {
                CrucibleError::Contract(format!("initializer references unknown payload `{pname}`"))
            })?
            .to_vec()
    } else {
        return Err(CrucibleError::Contract(
            "initializer requires `payload_name` or `payload_id_hex`".to_string(),
        ));
    };
    let role = opt_i64(obj, "role")?.unwrap_or(PayloadRole::Weights as i64) as i32;
    Ok(Initializer {
        allocation_id: req_u64(obj, "allocation_id")? as u32,
        destination_offset: opt_u64(obj, "destination_offset")?.unwrap_or(0),
        source: Some(PayloadUse {
            slice: Some(PayloadSlice {
                payload_id,
                offset: opt_u64(obj, "offset")?.unwrap_or(0),
                nbytes: req_u64(obj, "nbytes")?,
            }),
            role,
        }),
    })
}

#[cfg(test)]
mod diffusion_parse_tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn parse_graph_rejects_u32_overflow_media_bucket_index() {
        let g = json!({
            "name": "diff_denoise",
            "kind": "diffusion_denoise",
            "batch_capacity": 1,
            "media_bucket_index": 4294967297u64
        });
        let err = parse_graph(g.as_object().unwrap()).expect_err("must reject u32 overflow");
        assert!(err.to_string().contains("media_bucket_index"));
    }

    #[test]
    fn parse_diffusion_contract_validates_and_fails_closed() {
        let good = json!({
            "modality": "image",
            "pixel_format": "rgba8",
            "audio_format": "unspecified",
            "iterations": {"min_steps": 4, "default_steps": 8, "max_steps": 16},
            "default_bucket_index": 0,
            "buckets": [{
                "bucket_index": 0,
                "label": "1024x1024",
                "width": 1024,
                "height": 1024,
                "frames": 1,
                "visual_output_bytes": 4194304,
                "required_state_row_bytes": 4096
            }],
            "max_batch_outputs": 1,
            "supports_edits": false,
            "supported_output_formats": ["png", "webp"],
            "default_output_format": "png"
        });
        let parsed = parse_diffusion_contract(good.as_object().unwrap()).expect("valid contract");
        assert_eq!(parsed.modality, MediaModality::Image as i32);
        assert_eq!(parsed.pixel_format, MediaPixelFormat::Rgba8 as i32);
        assert_eq!(parsed.buckets.len(), 1);

        // Wrong-typed iterations must fail closed.
        let mut bad_iter = good.clone();
        bad_iter["iterations"] = json!("not-an-object");
        assert!(parse_diffusion_contract(bad_iter.as_object().unwrap()).is_err());

        // Wrong-typed boolean must fail closed.
        let mut bad_bool = good.clone();
        bad_bool["supports_edits"] = json!("yes");
        assert!(parse_diffusion_contract(bad_bool.as_object().unwrap()).is_err());

        // Unknown enum value must fail closed.
        let mut bad_mod = good.clone();
        bad_mod["modality"] = json!(99);
        assert!(parse_diffusion_contract(bad_mod.as_object().unwrap()).is_err());
    }

    #[test]
    fn parse_tiered_slab_and_u32_vec_fail_closed_on_overflow_and_bad_types() {
        let valid_sha = "ab".repeat(32);
        let good = json!({
            "id": 0,
            "name": "layer00.slab",
            "layer_index": 0,
            "byte_length": 32768,
            "data_offset": 16384,
            "shard_filename": "slabs/layer00.bin",
            "shard_sha256": valid_sha,
            "pin_resident": true
        });
        let parsed = parse_tiered_slab(good.as_object().unwrap()).expect("valid tiered slab");
        assert_eq!(parsed.id, 0);
        assert_eq!(parsed.layer_index, 0);
        assert_eq!(parsed.byte_length, 32_768);
        assert_eq!(parsed.data_offset, 16_384);
        assert_eq!(parsed.shard_sha256, vec![0xAB; 32]);
        assert!(parsed.pin_resident);

        // id overflow fails closed
        let mut bad_id = good.clone();
        bad_id["id"] = json!(4294967296u64);
        assert!(parse_tiered_slab(bad_id.as_object().unwrap()).is_err());

        // layer_index overflow fails closed
        let mut bad_layer = good.clone();
        bad_layer["layer_index"] = json!(4294967296u64);
        assert!(parse_tiered_slab(bad_layer.as_object().unwrap()).is_err());

        // non-bool pin_resident fails closed
        let mut bad_pin = good.clone();
        bad_pin["pin_resident"] = json!("true");
        assert!(parse_tiered_slab(bad_pin.as_object().unwrap()).is_err());

        // wrong-length sha256 fails closed
        let mut bad_sha = good.clone();
        bad_sha["shard_sha256"] = json!("abcd");
        assert!(parse_tiered_slab(bad_sha.as_object().unwrap()).is_err());

        // parse_u32_vec fails closed on u32 overflow (preserving 7e6c5ce fix)
        let overflow_staging = json!({
            "slab_staging_allocation_ids": [4294967296u64]
        });
        let err = parse_u32_vec(
            overflow_staging.as_object().unwrap(),
            "slab_staging_allocation_ids",
        )
        .expect_err("slab_staging_allocation_ids u32 overflow must fail closed");
        assert!(err.to_string().contains("overflows u32"));

        // ValueSource::TieredSlabSlot string parsing
        let vs = parse_value_source(&json!("tiered_slab_slot")).expect("parse tiered_slab_slot");
        assert_eq!(vs, ValueSource::TieredSlabSlot as i32);
    }

    #[test]
    fn parse_adapter_info_and_base_span_reject_u32_overflow() {
        let valid_info = json!({
            "base_model_identity": "base-v1",
            "adapter_name": "style-a",
            "default_scale": 0.5,
            "staging_allocation_id": u32::MAX,
            "staging_nbytes": 4096
        });
        let parsed = parse_adapter_info(valid_info.as_object().unwrap()).expect("u32::MAX valid");
        assert_eq!(parsed.staging_allocation_id, u32::MAX);

        let overflow_info = json!({
            "base_model_identity": "base-v1",
            "adapter_name": "style-a",
            "staging_allocation_id": 4_294_967_296u64,
            "staging_nbytes": 4096
        });
        let err = parse_adapter_info(overflow_info.as_object().unwrap())
            .expect_err("staging_allocation_id > u32::MAX must fail closed");
        assert!(
            matches!(err, CrucibleError::Contract(_))
                && err.to_string().contains("staging_allocation_id"),
            "unexpected error: {err}"
        );

        let valid_span = json!({
            "base_allocation_id": u32::MAX,
            "byte_offset": 0,
            "byte_length": 4096,
            "base_payload_sha256": "aa".repeat(32)
        });
        let parsed_span =
            parse_adapter_base_span(valid_span.as_object().unwrap()).expect("u32::MAX span valid");
        assert_eq!(parsed_span.base_allocation_id, u32::MAX);

        let overflow_span = json!({
            "base_allocation_id": 4_294_967_296u64,
            "byte_offset": 0,
            "byte_length": 4096,
            "base_payload_sha256": "aa".repeat(32)
        });
        let err = parse_adapter_base_span(overflow_span.as_object().unwrap())
            .expect_err("base_allocation_id > u32::MAX must fail closed");
        assert!(
            matches!(err, CrucibleError::Contract(_))
                && err.to_string().contains("base_allocation_id"),
            "unexpected error: {err}"
        );
    }
}
