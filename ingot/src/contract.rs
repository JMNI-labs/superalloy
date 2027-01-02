//! Structural `PreparedContract` validator enforcing all three independent version domains,
//! mandatory `VisionCapacity`, `CompletionTokenCapacity` (0 -> 8), 256-byte continuation
//! alignment, 128-byte blockwise tensor strides, disjoint initializer spans, embedding-table
//! index bounds, and startup-tuning isolation.

use std::collections::{HashMap, HashSet};
use std::path::{Component, Path};

use blake2::digest::{Update, VariableOutput};
use blake2::Blake2bVar;
use sha2::{Digest, Sha256};

use crate::error::IngotError;
use crate::proto::{
    Allocation, ArgBindingTarget, AudioPcmFormat, CacheGeometry, ContinuationLayout,
    CoreParameterSpec, DefaultSamplingParameters, DiffusionContract, DynamicCapacityGroup,
    EmbeddingTableDesc, FrontendContract, GraphContract, ImageLayoutKind, ImagePreprocessorKind,
    Initializer, InputIndexing, MediaModality, MediaPixelFormat, ProgramKind, ReasoningParserKind,
    RelocationKind, SamplingFloatRange, SamplingIntRange, ServingContract, SpeculativeContract,
    StateAccessKind, StorageClass, TensorDType, TensorDescriptor, TieredSlabDesc, ToolParserKind,
    ValueSource, VisionCapacity, VocabContract,
};

pub const MIN_MODEL_CONTRACT_VERSION: u32 = 1;
pub const MAX_MODEL_CONTRACT_VERSION: u32 = 4;
pub const SUPPORTED_PAYLOAD_FORMAT_VERSION: u32 = 2;
pub const DEFAULT_COMPLETION_TOKEN_CAPACITY: u32 = 8;
pub const STATE_ALIGNMENT_BYTES: u64 = 256;
pub const METAL_ARG_TABLE_MAX_SLOT: u32 = 30;
pub const TENSOR_STRIDE_ALIGN_BYTES: u64 = 128;

/// Canonical `SymbolicOp::Collective` operation kinds shared by `crucible` (export validation)
/// and `forge` (runtime loading).
pub const COLLECTIVE_OP_KINDS: &[&str] = &[
    "all_reduce_sum",
    "reduce_scatter_sum",
    "all_gather",
    "all_to_all",
];

/// Canonical element byte width for `SymbolicOp::Collective` dtypes shared by `crucible` and `forge`.
#[inline]
pub const fn collective_dtype_element_bytes(dtype: &str) -> Option<usize> {
    match dtype.as_bytes() {
        b"bf16" | b"f16" => Some(2),
        b"f32" => Some(4),
        b"u8" => Some(1),
        _ => None,
    }
}

/// Clamped numeric request sampling parameters derived from `DefaultSamplingParameters`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ResolvedSamplingRequest {
    pub temperature: f32,
    pub top_k: i32,
    pub top_p: f32,
    pub min_p: f32,
    pub repetition_penalty: f32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
}

/// A validated serving contract paired with its rank allocations and initializers.
#[derive(Debug, Clone)]
pub struct PreparedContract {
    pub serving: ServingContract,
    pub allocations: Vec<Allocation>,
    pub initializers: Vec<Initializer>,
}

impl PreparedContract {
    pub fn new(
        serving: ServingContract,
        allocations: Vec<Allocation>,
        initializers: Vec<Initializer>,
    ) -> Self {
        Self {
            serving,
            allocations,
            initializers,
        }
    }

    /// Construct and validate a [`PreparedContract`] from a [`ServingContract`], rank
    /// allocations, and initializers.
    pub fn from_serving_contract(
        serving: ServingContract,
        allocations: Vec<Allocation>,
        initializers: Vec<Initializer>,
    ) -> Result<Self, IngotError> {
        let contract = Self::new(serving, allocations, initializers);
        contract.validate()?;
        Ok(contract)
    }

    /// Resolve `completion_token_capacity`: absent or `0` resolves to `8`.
    pub fn resolved_completion_token_capacity(&self) -> u32 {
        resolve_completion_token_capacity(self.serving.completion_token_capacity)
    }

    /// Validate all structural invariants of the prepared contract, allocations, and initializers.
    pub fn validate(&self) -> Result<(), IngotError> {
        let s = &self.serving;
        let encode_only = s.is_encode_only();
        let has_diffusion_graphs = s.has_diffusion_graphs();
        let diffusion_only = s.is_diffusion_only();
        let adapter_core = s.is_adapter_core();
        let allow_zero_kv = encode_only || diffusion_only || adapter_core;

        // 1. Independent version domains:
        //    - execution_abi is strictly descriptive and NEVER gates loading.
        //    - model_contract_version must be in 1..=4.
        //    - payload_format_version must be 2.
        if !(MIN_MODEL_CONTRACT_VERSION..=MAX_MODEL_CONTRACT_VERSION)
            .contains(&s.model_contract_version)
        {
            return Err(IngotError::ContractValidation(format!(
                "unsupported model_contract_version {} (supported: {}..={})",
                s.model_contract_version, MIN_MODEL_CONTRACT_VERSION, MAX_MODEL_CONTRACT_VERSION
            )));
        }
        if s.diffusion.is_some() || has_diffusion_graphs {
            if s.model_contract_version < 4 {
                return Err(IngotError::ContractValidation(format!(
                    "diffusion contracts and Diffusion* graphs require model_contract_version >= 4 (got {})",
                    s.model_contract_version
                )));
            }
            if s.diffusion.is_none() || !has_diffusion_graphs {
                return Err(IngotError::ContractValidation(
                    "ServingContract.diffusion and Diffusion* graphs must either both be present or both be absent"
                        .to_string(),
                ));
            }
        }
        if s.payload_format_version != SUPPORTED_PAYLOAD_FORMAT_VERSION {
            return Err(IngotError::ContractValidation(format!(
                "unsupported payload_format_version {} (supported: {})",
                s.payload_format_version, SUPPORTED_PAYLOAD_FORMAT_VERSION
            )));
        }
        if s.model_id.is_empty() {
            return Err(IngotError::ContractValidation(
                "model_id must be non-empty".to_string(),
            ));
        }
        if s.identity.is_empty() {
            return Err(IngotError::ContractValidation(
                "identity must be non-empty".to_string(),
            ));
        }
        if s.max_active == 0 {
            return Err(IngotError::ContractValidation(
                "max_active must be > 0".to_string(),
            ));
        }
        if s.max_sequence_tokens == 0 {
            return Err(IngotError::ContractValidation(
                "max_sequence_tokens must be > 0".to_string(),
            ));
        }
        if !(allow_zero_kv && s.page_tokens == 0)
            && !matches!(s.page_tokens, 16 | 32 | 64 | 128 | 256)
        {
            return Err(IngotError::ContractValidation(format!(
                "invalid page_tokens {} (must be one of 16, 32, 64, 128, 256{})",
                s.page_tokens,
                if allow_zero_kv {
                    ", or 0 for encode-only/diffusion-only"
                } else {
                    ""
                }
            )));
        }

        // 2. Vocab contract (autoregressive / omni / text-conditioned diffusion contracts require it;
        //    encode-only, adapter cores, and non-text-conditioned diffusion-only contracts do not).
        let requires_vocab = if encode_only || adapter_core {
            false
        } else if diffusion_only {
            s.diffusion
                .as_ref()
                .is_some_and(|d| d.requires_text_encoder)
        } else {
            true
        };
        let vocab = match s.vocab.as_ref() {
            Some(vocab) => {
                validate_vocab(vocab)?;
                Some(vocab)
            }
            None if !requires_vocab => None,
            None => {
                return Err(IngotError::ContractValidation(
                    "missing required VocabContract".to_string(),
                ))
            }
        };

        // 3. Sampling defaults and optional clamp ranges (not required for encode-only or diffusion-only).
        if let Some(sampling) = s.sampling_defaults.as_ref() {
            validate_sampling_defaults(sampling)?;
        } else if !allow_zero_kv {
            return Err(IngotError::ContractValidation(
                "missing required DefaultSamplingParameters".to_string(),
            ));
        }

        // 4. Mandatory non-null VisionCapacity (text-only encodes explicit all-zeros).
        let vision = s.vision.as_ref().ok_or_else(|| {
            IngotError::ContractValidation(
                "invalid type: null, expected struct VisionCapacity".to_string(),
            )
        })?;
        validate_vision_capacity(vision)?;

        // 5. Frontend contract & 4 independent typed enum selectors (0 = Unspecified rejected).
        if let Some(frontend) = s.frontend.as_ref() {
            validate_frontend_contract(frontend, vision.is_vision_enabled())?;
        } else if vision.is_vision_enabled() {
            return Err(IngotError::ContractValidation(
                "vision-enabled core requires FrontendContract with image_preprocessor and image_layout"
                    .to_string(),
            ));
        }

        // 6. CacheGeometry & ContinuationLayout consistency.
        let cache_geo = s.cache_geometry.as_ref().ok_or_else(|| {
            IngotError::ContractValidation("missing required CacheGeometry".to_string())
        })?;
        validate_cache_geometry(
            cache_geo,
            s.page_tokens,
            encode_only || adapter_core,
            diffusion_only,
        )?;

        let continuation = s.continuation.as_ref().ok_or_else(|| {
            IngotError::ContractValidation("missing required ContinuationLayout".to_string())
        })?;
        validate_continuation_layout(continuation, cache_geo.row_bytes, encode_only || adapter_core)?;

        // 7. Allocations (4 storage classes + 2 dynamic groups + unique IDs/names).
        let mut alloc_by_id: HashMap<u32, &Allocation> = HashMap::new();
        let mut alloc_names: HashSet<&str> = HashSet::new();
        let mut state_row_allocs: HashSet<u32> = HashSet::new();
        let mut kv_page_allocs: HashSet<u32> = HashSet::new();

        for alloc in &self.allocations {
            if alloc.name.is_empty() {
                return Err(IngotError::ContractValidation(format!(
                    "allocation id {} has empty name",
                    alloc.id
                )));
            }
            if !alloc_names.insert(alloc.name.as_str()) {
                return Err(IngotError::ContractValidation(format!(
                    "duplicate allocation name `{}`",
                    alloc.name
                )));
            }
            if alloc_by_id.insert(alloc.id, alloc).is_some() {
                return Err(IngotError::ContractValidation(format!(
                    "duplicate allocation id {}",
                    alloc.id
                )));
            }
            let storage_class = StorageClass::try_from(alloc.storage_class).map_err(|_| {
                IngotError::ContractValidation(format!(
                    "allocation `{}` has unknown storage_class {}",
                    alloc.name, alloc.storage_class
                ))
            })?;
            if storage_class == StorageClass::Unspecified {
                return Err(IngotError::ContractValidation(format!(
                    "allocation `{}` cannot use StorageClass::Unspecified",
                    alloc.name
                )));
            }
            if alloc.alignment == 0 || !alloc.alignment.is_power_of_two() {
                return Err(IngotError::ContractValidation(format!(
                    "allocation `{}` alignment {} must be a power of two",
                    alloc.name, alloc.alignment
                )));
            }
            if let Some(sizing) = alloc.sizing {
                let group = DynamicCapacityGroup::try_from(sizing.group).map_err(|_| {
                    IngotError::ContractValidation(format!(
                        "allocation `{}` has unknown dynamic sizing group {}",
                        alloc.name, sizing.group
                    ))
                })?;
                if group == DynamicCapacityGroup::Unspecified {
                    return Err(IngotError::ContractValidation(format!(
                        "allocation `{}` cannot use DynamicCapacityGroup::Unspecified",
                        alloc.name
                    )));
                }
                if sizing.unit_bytes == 0 {
                    return Err(IngotError::ContractValidation(format!(
                        "allocation `{}` dynamic sizing unit_bytes must be > 0",
                        alloc.name
                    )));
                }
                match group {
                    DynamicCapacityGroup::StateRows => {
                        state_row_allocs.insert(alloc.id);
                    }
                    DynamicCapacityGroup::KvPages => {
                        kv_page_allocs.insert(alloc.id);
                    }
                    DynamicCapacityGroup::Unspecified => unreachable!(),
                }
            } else if alloc.nbytes == 0 {
                return Err(IngotError::ContractValidation(format!(
                    "static allocation `{}` must have nbytes > 0",
                    alloc.name
                )));
            }
        }

        // 8. Validate initializer spans: valid allocation, non-dynamic, in-bounds, disjoint.
        let mut init_spans_by_alloc: HashMap<u32, Vec<(u64, u64)>> = HashMap::new();
        for init in &self.initializers {
            let alloc = alloc_by_id.get(&init.allocation_id).ok_or_else(|| {
                IngotError::ContractValidation(format!(
                    "initializer references unknown allocation id {}",
                    init.allocation_id
                ))
            })?;
            if alloc.sizing.is_some() {
                return Err(IngotError::ContractValidation(format!(
                    "runtime-sized dynamic allocation `{}` cannot carry static initializers",
                    alloc.name
                )));
            }
            let src = init
                .source
                .as_ref()
                .and_then(|u| u.slice.as_ref())
                .ok_or_else(|| {
                    IngotError::ContractValidation(format!(
                        "initializer for allocation `{}` missing source PayloadSlice",
                        alloc.name
                    ))
                })?;
            let end = init
                .destination_offset
                .checked_add(src.nbytes)
                .ok_or_else(|| {
                    IngotError::ContractValidation("initializer destination overflow".to_string())
                })?;
            if end > alloc.nbytes {
                return Err(IngotError::ContractValidation(format!(
                    "initializer span [{}, {}) exceeds allocation `{}` length {}",
                    init.destination_offset, end, alloc.name, alloc.nbytes
                )));
            }
            init_spans_by_alloc
                .entry(init.allocation_id)
                .or_default()
                .push((init.destination_offset, end));
        }
        for (alloc_id, mut spans) in init_spans_by_alloc {
            spans.sort_unstable_by_key(|&(start, end)| (start, end));
            for w in spans.windows(2) {
                let (s0, e0) = w[0];
                let (s1, _e1) = w[1];
                if s1 < e0 {
                    let name = alloc_by_id[&alloc_id].name.as_str();
                    return Err(IngotError::ContractValidation(format!(
                        "overlapping initializer spans in allocation `{name}`: [{s0}, {e0}) overlaps with start {s1}"
                    )));
                }
            }
        }

        // 9. Validate TensorDescriptors (unique IDs, valid allocations, 128 B stride & scale law).
        let mut tensor_ids: HashSet<u32> = HashSet::new();
        for td in &s.tensors {
            if !tensor_ids.insert(td.id) {
                return Err(IngotError::ContractValidation(format!(
                    "duplicate TensorDescriptor id {}",
                    td.id
                )));
            }
            validate_tensor_descriptor(td, &alloc_by_id)?;
        }

        // 9a. Validate TypedRelocations now that both `alloc_by_id` and `tensor_ids` are populated.
        for alloc in &self.allocations {
            for reloc in &alloc.relocations {
                let kind = RelocationKind::try_from(reloc.kind).map_err(|_| {
                    IngotError::ContractValidation(format!(
                        "allocation `{}` has unknown relocation kind {}",
                        alloc.name, reloc.kind
                    ))
                })?;
                if kind == RelocationKind::Unspecified {
                    return Err(IngotError::ContractValidation(format!(
                        "allocation `{}` has RelocationKind::Unspecified",
                        alloc.name
                    )));
                }
                let patch_end = reloc.offset.checked_add(8).ok_or_else(|| {
                    IngotError::ContractValidation("relocation offset overflow".to_string())
                })?;
                if alloc.sizing.is_none() && patch_end > alloc.nbytes {
                    return Err(IngotError::ContractValidation(format!(
                        "relocation at offset {} exceeds allocation `{}` size {}",
                        reloc.offset, alloc.name, alloc.nbytes
                    )));
                }
                match kind {
                    RelocationKind::GpuAddress64 => {
                        let target = alloc_by_id.get(&reloc.target_allocation_id).ok_or_else(|| {
                            IngotError::ContractValidation(format!(
                                "relocation in `{}` targets unknown allocation id {}",
                                alloc.name, reloc.target_allocation_id
                            ))
                        })?;
                        if target.sizing.is_none() && reloc.target_offset > target.nbytes {
                            return Err(IngotError::ContractValidation(format!(
                                "relocation target offset {} exceeds allocation `{}` size {}",
                                reloc.target_offset, target.name, target.nbytes
                            )));
                        }
                    }
                    RelocationKind::TensorResourceId64 => {
                        if !tensor_ids.contains(&reloc.target_allocation_id) {
                            return Err(IngotError::ContractValidation(format!(
                                "TensorResourceId64 relocation in `{}` targets unknown TensorDescriptor id {}",
                                alloc.name, reloc.target_allocation_id
                            )));
                        }
                        if reloc.target_offset != 0 {
                            return Err(IngotError::ContractValidation(format!(
                                "TensorResourceId64 relocation in `{}` requires target_offset == 0 (got {})",
                                alloc.name, reloc.target_offset
                            )));
                        }
                    }
                    RelocationKind::Unspecified => unreachable!(),
                }
            }
        }

        // 9b. Validate declared CoreParameterSpecs (unique non-empty names, finite ordered bounds,
        //     unique parameter_index).
        let core_param_indices = validate_core_parameters(&s.core_parameters)?;

        // 9c. Validate optional SpeculativeContract (tag 23).
        if let Some(spec) = s.speculative.as_ref() {
            let vocabulary = vocab.map(|v| v.vocabulary).unwrap_or(0);
            validate_speculative_contract(
                spec,
                self.resolved_completion_token_capacity(),
                vocabulary,
            )?;
        }

        // 9d. Validate declared EmbeddingTableDescs (positional id == index, heads, hashes, sha256).
        validate_embedding_tables(&s.embedding_tables)?;

        // 9e. Validate orthogonal tiered weight slabs and ping-pong slab staging allocation IDs.
        let initialized_allocs: HashSet<u32> =
            self.initializers.iter().map(|i| i.allocation_id).collect();
        let slab_staging_ids = validate_tiered_slabs(
            &s.tiered_slabs,
            &s.slab_staging_allocation_ids,
            &alloc_by_id,
            &initialized_allocs,
        )?;

        // 9f. Validate adapter-core invariants (or forbid adapter-only fields on non-adapter cores)
        //     and collect external base/staging allocation IDs permitted in patch graph arg_bindings.
        let mut extra_arg_alloc_ids: HashSet<u32> = HashSet::new();
        if let Some(adapter) = s.adapter.as_ref() {
            if adapter.base_model_identity.trim().is_empty() {
                return Err(IngotError::ContractValidation(
                    "AdapterInfo.base_model_identity must be non-empty".to_string(),
                ));
            }
            if adapter.adapter_name.trim().is_empty() {
                return Err(IngotError::ContractValidation(
                    "AdapterInfo.adapter_name must be non-empty".to_string(),
                ));
            }
            if !adapter.source_base_core_id.is_empty() && adapter.source_base_core_id.len() != 32 {
                return Err(IngotError::ContractValidation(format!(
                    "AdapterInfo.source_base_core_id must be empty or 32 bytes (got {})",
                    adapter.source_base_core_id.len()
                )));
            }
            if !adapter.default_scale.is_finite() {
                return Err(IngotError::ContractValidation(format!(
                    "AdapterInfo.default_scale must be finite (got {})",
                    adapter.default_scale
                )));
            }
            if (adapter.staging_allocation_id == 0) != (adapter.staging_nbytes == 0) {
                return Err(IngotError::ContractValidation(format!(
                    "AdapterInfo staging_allocation_id ({}) and staging_nbytes ({}) must both be 0 or both be non-zero",
                    adapter.staging_allocation_id, adapter.staging_nbytes
                )));
            }
            if s.diffusion.is_some() {
                return Err(IngotError::ContractValidation(
                    "adapter core cannot declare DiffusionContract".to_string(),
                ));
            }
            if !s.tensors.is_empty() {
                return Err(IngotError::ContractValidation(format!(
                    "adapter core cannot declare TensorDescriptors (got {})",
                    s.tensors.len()
                )));
            }
            if s.adapter_base_spans.is_empty() {
                return Err(IngotError::ContractValidation(
                    "adapter core must declare at least one AdapterBaseSpan".to_string(),
                ));
            }
            if s.graphs.is_empty() {
                return Err(IngotError::ContractValidation(
                    "adapter core must declare at least one patch graph".to_string(),
                ));
            }
            let mut spans_by_base_alloc: HashMap<u32, Vec<(u64, u64)>> = HashMap::new();
            for (idx, span) in s.adapter_base_spans.iter().enumerate() {
                if span.byte_length == 0 {
                    return Err(IngotError::ContractValidation(format!(
                        "adapter_base_spans[{idx}] byte_length must be > 0"
                    )));
                }
                let end = span.byte_offset.checked_add(span.byte_length).ok_or_else(|| {
                    IngotError::ContractValidation(format!(
                        "adapter_base_spans[{idx}] byte_offset + byte_length overflows u64"
                    ))
                })?;
                if span.base_payload_sha256.len() != 32 {
                    return Err(IngotError::ContractValidation(format!(
                        "adapter_base_spans[{idx}] base_payload_sha256 must be 32 bytes (got {})",
                        span.base_payload_sha256.len()
                    )));
                }
                extra_arg_alloc_ids.insert(span.base_allocation_id);
                spans_by_base_alloc
                    .entry(span.base_allocation_id)
                    .or_default()
                    .push((span.byte_offset, end));
            }
            for (base_alloc_id, mut spans) in spans_by_base_alloc {
                spans.sort_unstable_by_key(|&(start, end)| (start, end));
                for w in spans.windows(2) {
                    let (s0, e0) = w[0];
                    let (s1, _e1) = w[1];
                    if s1 < e0 {
                        return Err(IngotError::ContractValidation(format!(
                            "overlapping or duplicate AdapterBaseSpan on base_allocation_id {base_alloc_id}: [{s0}, {e0}) overlaps start {s1}"
                        )));
                    }
                }
            }
            if adapter.staging_allocation_id != 0 {
                if extra_arg_alloc_ids.contains(&adapter.staging_allocation_id) {
                    return Err(IngotError::ContractValidation(format!(
                        "AdapterInfo.staging_allocation_id ({}) collides with a base_allocation_id in adapter_base_spans",
                        adapter.staging_allocation_id
                    )));
                }
                extra_arg_alloc_ids.insert(adapter.staging_allocation_id);
            }
            for alloc in &self.allocations {
                if !alloc.relocations.is_empty() {
                    return Err(IngotError::ContractValidation(format!(
                        "adapter local allocation `{}` (id={}) cannot declare relocations (got {})",
                        alloc.name,
                        alloc.id,
                        alloc.relocations.len()
                    )));
                }
                if extra_arg_alloc_ids.contains(&alloc.id) {
                    return Err(IngotError::ContractValidation(format!(
                        "adapter local allocation `{}` (id={}) collides with a base_allocation_id or staging_allocation_id",
                        alloc.name, alloc.id
                    )));
                }
            }
            for init in &self.initializers {
                if extra_arg_alloc_ids.contains(&init.allocation_id) {
                    return Err(IngotError::ContractValidation(format!(
                        "adapter initializer cannot target base or staging allocation_id {}",
                        init.allocation_id
                    )));
                }
            }
            // Group patch graphs by patch_target (or "" when ungrouped) and validate
            // Begin -> Accumulate* -> Commit pairing & order per target so a Commit-only
            // adapter can never write an uninitialized staging buffer into base weights.
            let mut target_phases: HashMap<&str, Vec<ProgramKind>> = HashMap::new();
            for g in &s.graphs {
                let kind = ProgramKind::try_from(g.kind).map_err(|_| {
                    IngotError::ContractValidation(format!(
                        "graph `{}` has unknown ProgramKind {}",
                        g.name, g.kind
                    ))
                })?;
                if !kind.is_patch_op() {
                    return Err(IngotError::ContractValidation(format!(
                        "adapter core graph `{}` must have a patch ProgramKind (got {kind:?})",
                        g.name
                    )));
                }
                target_phases
                    .entry(g.patch_target.as_str())
                    .or_default()
                    .push(kind);
            }
            for (target, phases) in &target_phases {
                let label = if target.is_empty() {
                    "<ungrouped>"
                } else {
                    *target
                };
                let mut saw_begin = false;
                let mut saw_commit = false;
                for &kind in phases {
                    match kind {
                        ProgramKind::PatchBegin => {
                            if saw_begin {
                                return Err(IngotError::ContractValidation(format!(
                                    "adapter patch_target `{label}` declares duplicate PatchBegin"
                                )));
                            }
                            if saw_commit {
                                return Err(IngotError::ContractValidation(format!(
                                    "adapter patch_target `{label}` declares PatchBegin after PatchCommit"
                                )));
                            }
                            saw_begin = true;
                        }
                        ProgramKind::PatchAccumulate => {
                            if !saw_begin {
                                return Err(IngotError::ContractValidation(format!(
                                    "adapter patch_target `{label}` declares PatchAccumulate without a preceding PatchBegin"
                                )));
                            }
                            if saw_commit {
                                return Err(IngotError::ContractValidation(format!(
                                    "adapter patch_target `{label}` declares PatchAccumulate after PatchCommit"
                                )));
                            }
                        }
                        ProgramKind::PatchCommit => {
                            if !saw_begin {
                                return Err(IngotError::ContractValidation(format!(
                                    "adapter patch_target `{label}` declares PatchCommit without a matching PatchBegin"
                                )));
                            }
                            if saw_commit {
                                return Err(IngotError::ContractValidation(format!(
                                    "adapter patch_target `{label}` declares duplicate PatchCommit"
                                )));
                            }
                            saw_commit = true;
                        }
                        _ => {}
                    }
                }
                if !saw_begin || !saw_commit {
                    return Err(IngotError::ContractValidation(format!(
                        "adapter patch_target `{label}` must pair PatchBegin and PatchCommit (saw_begin={saw_begin}, saw_commit={saw_commit})"
                    )));
                }
            }
        } else {
            if !s.adapter_base_spans.is_empty() {
                return Err(IngotError::ContractValidation(
                    "non-adapter core cannot declare adapter_base_spans".to_string(),
                ));
            }
            for g in &s.graphs {
                if ProgramKind::try_from(g.kind).is_ok_and(ProgramKind::is_patch_op) {
                    return Err(IngotError::ContractValidation(format!(
                        "non-adapter core cannot declare patch graph `{}`",
                        g.name
                    )));
                }
            }
        }

        // 10. Validate graphs & collect request input/state allocation IDs for startup-tuning isolation.
        let mut graphs_by_name: HashMap<&str, &GraphContract> = HashMap::new();
        let mut request_input_or_state_allocs: HashSet<u32> = HashSet::new();
        request_input_or_state_allocs.extend(state_row_allocs.iter().copied());
        request_input_or_state_allocs.extend(kv_page_allocs.iter().copied());
        request_input_or_state_allocs.extend(slab_staging_ids.iter().copied());

        let mut tuning_names: HashSet<&str> = HashSet::new();
        for tp in &s.startup_tuning {
            if tp.name.is_empty() {
                return Err(IngotError::ContractValidation(
                    "StartupTuningProgram name must be non-empty".to_string(),
                ));
            }
            if !tuning_names.insert(tp.name.as_str()) {
                return Err(IngotError::ContractValidation(format!(
                    "duplicate StartupTuningProgram name `{}`",
                    tp.name
                )));
            }
        }

        let resolved_t = self.resolved_completion_token_capacity() as u64;
        for graph in &s.graphs {
            if graph.name.is_empty() {
                return Err(IngotError::ContractValidation(
                    "graph name must be non-empty".to_string(),
                ));
            }
            if graphs_by_name.insert(graph.name.as_str(), graph).is_some() {
                return Err(IngotError::ContractValidation(format!(
                    "duplicate graph name `{}`",
                    graph.name
                )));
            }
            validate_graph_contract(
                graph,
                &s.embedding_tables,
                resolved_t,
                &alloc_by_id,
                &extra_arg_alloc_ids,
                &tensor_ids,
                &tuning_names,
                &core_param_indices,
                !s.tiered_slabs.is_empty(),
                &slab_staging_ids,
                diffusion_only,
            )?;
            for inp in &graph.inputs {
                request_input_or_state_allocs.insert(inp.allocation_id);
            }
            for st in &graph.state {
                request_input_or_state_allocs.insert(st.allocation_id);
            }
        }

        // 10b. Validate split-speculative `SpeculativeDraft` -> `Speculative` graph pairing and
        //      `ValueSource::DraftTokens` output buffer sizing.
        for graph in &s.graphs {
            if ProgramKind::try_from(graph.kind) != Ok(ProgramKind::SpeculativeDraft) {
                continue;
            }
            let base_name = graph
                .name
                .strip_suffix("__draft")
                .filter(|b| !b.is_empty())
                .ok_or_else(|| {
                    IngotError::ContractValidation(format!(
                        "SpeculativeDraft graph `{}` name must end with \"__draft\" with a non-empty base name",
                        graph.name
                    ))
                })?;
            let base_graph = graphs_by_name.get(base_name).copied().ok_or_else(|| {
                IngotError::ContractValidation(format!(
                    "SpeculativeDraft graph `{}` has no matching Speculative graph `{base_name}`",
                    graph.name
                ))
            })?;
            if ProgramKind::try_from(base_graph.kind) != Ok(ProgramKind::Speculative) {
                return Err(IngotError::ContractValidation(format!(
                    "SpeculativeDraft graph `{}` base graph `{base_name}` must have ProgramKind::Speculative",
                    graph.name
                )));
            }
            if graph.batch_capacity != base_graph.batch_capacity {
                return Err(IngotError::ContractValidation(format!(
                    "SpeculativeDraft graph `{}` batch_capacity ({}) != paired Speculative graph `{base_name}` batch_capacity ({})",
                    graph.name, graph.batch_capacity, base_graph.batch_capacity
                )));
            }
            let verify_tokens = u64::from(base_graph.verify_tokens.unwrap_or(1));
            if verify_tokens < 2 {
                return Err(IngotError::ContractValidation(format!(
                    "SpeculativeDraft graph `{}` paired Speculative graph `{base_name}` verify_tokens ({verify_tokens}) must be >= 2",
                    graph.name
                )));
            }
            let draft_k = verify_tokens - 1;
            let required_bytes = graph
                .batch_capacity
                .checked_mul(draft_k)
                .and_then(|n| n.checked_mul(4))
                .ok_or_else(|| {
                    IngotError::ContractValidation(format!(
                        "SpeculativeDraft graph `{}` DraftTokens byte size overflow",
                        graph.name
                    ))
                })?;
            let dt_binding = graph
                .inputs
                .iter()
                .find(|inp| {
                    ValueSource::try_from(inp.source).unwrap_or(ValueSource::Unspecified)
                        == ValueSource::DraftTokens
                })
                .ok_or_else(|| {
                    IngotError::ContractValidation(format!(
                        "SpeculativeDraft graph `{}` must declare exactly one ValueSource::DraftTokens binding",
                        graph.name
                    ))
                })?;
            let alloc = alloc_by_id[&dt_binding.allocation_id];
            if alloc.sizing.is_some() {
                return Err(IngotError::ContractValidation(format!(
                    "SpeculativeDraft graph `{}` DraftTokens binding cannot target runtime-sized dynamic allocation `{}`",
                    graph.name, alloc.name
                )));
            }
            let avail = alloc
                .nbytes
                .checked_sub(dt_binding.byte_offset)
                .ok_or_else(|| {
                    IngotError::ContractValidation(format!(
                        "SpeculativeDraft graph `{}` DraftTokens byte_offset ({}) exceeds allocation `{}` size ({})",
                        graph.name, dt_binding.byte_offset, alloc.name, alloc.nbytes
                    ))
                })?;
            if avail < required_bytes {
                return Err(IngotError::ContractValidation(format!(
                    "SpeculativeDraft graph `{}` DraftTokens allocation `{}` available bytes ({avail}) < required batch_capacity*draft_tokens*4 ({required_bytes})",
                    graph.name, alloc.name
                )));
            }
        }

        // 10c. Validate DiffusionContract (Contract v4) invariants, bucket triad coverage,
        //      STATE_ROWS explicit maximum, VISION -> IMAGE_FEATURE_SLOT -> DIFFUSION_ENCODE
        //      plumbing, and MEDIA_OUTPUT_BYTES / AUDIO_OUTPUT_BYTES static buffer bounds.
        if let Some(diffusion) = s.diffusion.as_ref() {
            validate_diffusion_contract(
                s,
                diffusion,
                vision,
                continuation,
                &self.allocations,
                &alloc_by_id,
                &state_row_allocs,
            )?;
        }

        // 11. Validate StartupTuning programs do not overlap request inputs or state buffers.
        for tp in &s.startup_tuning {
            if !alloc_by_id.contains_key(&tp.status_allocation_id) {
                return Err(IngotError::ContractValidation(format!(
                    "StartupTuningProgram `{}` status_allocation_id {} does not exist",
                    tp.name, tp.status_allocation_id
                )));
            }
            if request_input_or_state_allocs.contains(&tp.status_allocation_id) {
                return Err(IngotError::ContractValidation(format!(
                    "StartupTuningProgram `{}` status buffer allocation {} overlaps request inputs or state",
                    tp.name, tp.status_allocation_id
                )));
            }
            for &out_id in &tp.output_allocations {
                if !alloc_by_id.contains_key(&out_id) {
                    return Err(IngotError::ContractValidation(format!(
                        "StartupTuningProgram `{}` output allocation {} does not exist",
                        tp.name, out_id
                    )));
                }
                if request_input_or_state_allocs.contains(&out_id) {
                    return Err(IngotError::ContractValidation(format!(
                        "StartupTuningProgram `{}` output allocation {} overlaps request inputs or state",
                        tp.name, out_id
                    )));
                }
            }
        }

        Ok(())
    }
}

/// Resolve `completion_token_capacity`: absent or `0` resolves to `8`.
#[inline]
pub const fn resolve_completion_token_capacity(raw: u32) -> u32 {
    if raw == 0 {
        DEFAULT_COMPLETION_TOKEN_CAPACITY
    } else {
        raw
    }
}

impl ServingContract {
    /// Returns `true` when this contract declares at least one graph and every graph is a
    /// stateless `ProgramKind::Encode` program.
    pub fn is_encode_only(&self) -> bool {
        !self.graphs.is_empty()
            && self
                .graphs
                .iter()
                .all(|g| ProgramKind::try_from(g.kind) == Ok(ProgramKind::Encode))
    }

    /// Returns `true` when any graph is a `DiffusionEncode`, `DiffusionDenoise`, or `DiffusionDecode` program.
    pub fn has_diffusion_graphs(&self) -> bool {
        self.graphs.iter().any(|g| {
            matches!(
                ProgramKind::try_from(g.kind),
                Ok(ProgramKind::DiffusionEncode
                    | ProgramKind::DiffusionDenoise
                    | ProgramKind::DiffusionDecode)
            )
        })
    }

    /// Returns `true` when any graph is an autoregressive text-forward program.
    pub fn has_autoregressive_graphs(&self) -> bool {
        self.graphs.iter().any(|g| {
            ProgramKind::try_from(g.kind)
                .map(is_text_forward_program)
                .unwrap_or(false)
        })
    }

    /// Returns `true` when this contract carries diffusion metadata or diffusion programs.
    pub fn has_diffusion(&self) -> bool {
        self.diffusion.is_some() || self.has_diffusion_graphs()
    }

    /// Returns `true` when this contract is a pure diffusion core (diffusion graphs without
    /// autoregressive graphs and not encode-only).
    pub fn is_diffusion_only(&self) -> bool {
        self.has_diffusion_graphs() && !self.has_autoregressive_graphs() && !self.is_encode_only()
    }

    /// Returns `true` when this contract combines both diffusion and autoregressive graphs.
    pub fn is_omni(&self) -> bool {
        self.has_diffusion_graphs() && self.has_autoregressive_graphs()
    }

    /// Returns `true` when this contract supports still image generation (`/v1/images/generations`).
    pub fn supports_image_generation(&self) -> bool {
        self.diffusion
            .as_ref()
            .is_some_and(|d| MediaModality::try_from(d.modality) == Ok(MediaModality::Image))
    }

    /// Returns `true` when this contract supports image editing (`/v1/images/edits`).
    pub fn supports_image_editing(&self) -> bool {
        self.supports_image_generation()
            && self.diffusion.as_ref().is_some_and(|d| d.supports_edits)
    }

    /// Returns `true` when this contract describes a dynamic weight-patching adapter core.
    #[inline]
    pub fn is_adapter_core(&self) -> bool {
        self.adapter.is_some()
    }
}

/// Domain separation prefix for [`compute_base_span_metadata_commitment`].
pub const ADAPTER_BASE_SPAN_COMMITMENT_DOMAIN: &[u8; 32] = b"superalloy-adapter-base-span-v1\0";

/// Compute the deterministic 32-byte SHA-256 metadata commitment for a base-model byte span
/// `[byte_offset, byte_offset + byte_length)` on `base_allocation_id` with **zero disk I/O**.
///
/// Dynamic weight-patching adapter core design (`AdapterInfo`, `AdapterBaseSpan`,
/// `PatchBegin`/`PatchAccumulate`/`PatchCommit`, selective dirty-span restore, and
/// zero-idle-VRAM transient staging) inspired by Luke Alonso (`@lukealonso`) and NVIDIA
/// Hyperflare (`NVIDIA/hyperflare-inference#1676`, `#1695`, Apache-2.0), adapted natively for
/// Apple Silicon Metal 4 symbolic `(AllocationId, byte_offset)` rebasing and `F_NOCACHE`
/// direct-I/O restore.
///
/// This helper closes the relocation-overlap safety gap from Day 1 by rejecting any span that
/// overlaps an 8-byte `TypedRelocation` slot on `base_allocation_id`.
pub fn compute_base_span_metadata_commitment(
    base: &PreparedContract,
    base_allocation_id: u32,
    byte_offset: u64,
    byte_length: u64,
) -> Result<[u8; 32], IngotError> {
    if byte_length == 0 {
        return Err(IngotError::ContractValidation(format!(
            "adapter base span on allocation {base_allocation_id} must have byte_length > 0"
        )));
    }
    let span_end = byte_offset.checked_add(byte_length).ok_or_else(|| {
        IngotError::ContractValidation(format!(
            "adapter base span [{byte_offset} + {byte_length}) overflows u64"
        ))
    })?;
    let alloc = base
        .allocations
        .iter()
        .find(|a| a.id == base_allocation_id)
        .ok_or_else(|| {
            IngotError::ContractValidation(format!(
                "adapter base span references unknown base allocation id {base_allocation_id}"
            ))
        })?;
    if alloc.sizing.is_some() {
        return Err(IngotError::ContractValidation(format!(
            "adapter base span cannot target runtime-sized dynamic allocation `{}` (id={base_allocation_id})",
            alloc.name
        )));
    }
    if StorageClass::try_from(alloc.storage_class) != Ok(StorageClass::PersistentWeights) {
        return Err(IngotError::ContractValidation(format!(
            "adapter base span can only target PersistentWeights allocations (allocation `{}` id={base_allocation_id} has storage_class={})",
            alloc.name, alloc.storage_class
        )));
    }
    if span_end > alloc.nbytes {
        return Err(IngotError::ContractValidation(format!(
            "adapter base span [{byte_offset}, {span_end}) exceeds base allocation `{}` (id={base_allocation_id}) length {}",
            alloc.name, alloc.nbytes
        )));
    }
    for reloc in &alloc.relocations {
        let reloc_end = reloc.offset.checked_add(8).ok_or_else(|| {
            IngotError::ContractValidation(format!(
                "base allocation `{}` relocation offset {} overflows u64",
                alloc.name, reloc.offset
            ))
        })?;
        if byte_offset < reloc_end && reloc.offset < span_end {
            return Err(IngotError::ContractValidation(format!(
                "adapter base span [{byte_offset}, {span_end}) on base allocation `{}` (id={base_allocation_id}) overlaps 8-byte relocation slot [{}, {reloc_end})",
                alloc.name, reloc.offset
            )));
        }
    }

    let mut overlapping: Vec<(u64, u64, [u8; 32], u64)> = Vec::new();
    for init in &base.initializers {
        if init.allocation_id != base_allocation_id {
            continue;
        }
        let slice = init
            .source
            .as_ref()
            .and_then(|u| u.slice.as_ref())
            .ok_or_else(|| {
                IngotError::ContractValidation(format!(
                    "base initializer on allocation `{}` missing PayloadSlice",
                    alloc.name
                ))
            })?;
        let pid: [u8; 32] = slice.payload_id.as_slice().try_into().map_err(|_| {
            IngotError::ContractValidation(format!(
                "base initializer on allocation `{}` has invalid payload_id length {}",
                alloc.name,
                slice.payload_id.len()
            ))
        })?;
        let init_start = init.destination_offset;
        let init_end = init_start.checked_add(slice.nbytes).ok_or_else(|| {
            IngotError::ContractValidation(format!(
                "base initializer on allocation `{}` destination overflow",
                alloc.name
            ))
        })?;
        let ov_start = init_start.max(byte_offset);
        let ov_end = init_end.min(span_end);
        if ov_start < ov_end {
            let rel_dst = ov_start - byte_offset;
            let ov_len = ov_end - ov_start;
            let src_off = slice
                .offset
                .checked_add(ov_start - init_start)
                .ok_or_else(|| {
                    IngotError::ContractValidation(format!(
                        "base initializer on allocation `{}` source offset overflow",
                        alloc.name
                    ))
                })?;
            overlapping.push((rel_dst, ov_len, pid, src_off));
        }
    }

    overlapping.sort_unstable_by(|a, b| {
        a.0.cmp(&b.0)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.3.cmp(&b.3))
            .then_with(|| a.2.cmp(&b.2))
    });

    let mut hasher = Sha256::new();
    Digest::update(&mut hasher, ADAPTER_BASE_SPAN_COMMITMENT_DOMAIN);
    Digest::update(&mut hasher, base_allocation_id.to_le_bytes());
    Digest::update(&mut hasher, byte_offset.to_le_bytes());
    Digest::update(&mut hasher, byte_length.to_le_bytes());
    Digest::update(&mut hasher, (overlapping.len() as u64).to_le_bytes());
    for (rel_dst, ov_len, pid, src_off) in overlapping {
        Digest::update(&mut hasher, rel_dst.to_le_bytes());
        Digest::update(&mut hasher, ov_len.to_le_bytes());
        Digest::update(&mut hasher, pid);
        Digest::update(&mut hasher, src_off.to_le_bytes());
    }
    let digest = hasher.finalize();
    let mut out = [0u8; 32];
    out.copy_from_slice(&digest);
    Ok(out)
}

/// Compute the deterministic 16-byte BLAKE2b-128 geometry fingerprint over
/// `(ranks, page_tokens, ordered planes [(name, unit_bytes)], row_plane_name, row_bytes)`.
///
/// Matches `superalloy_temper::CacheGeometry::layout_fingerprint()` bit-for-bit.
pub fn cache_geometry_fingerprint_for_ranks(geo: &CacheGeometry, ranks: u32) -> [u8; 16] {
    let mut hasher = Blake2bVar::new(16).expect("BLAKE2b-128 output size is valid");
    hasher.update(b"superalloy-cache-geometry-v1");
    hasher.update(&ranks.to_le_bytes());
    hasher.update(&geo.page_tokens.to_le_bytes());
    let mut ordered_planes: Vec<(&str, u64)> = geo
        .planes
        .iter()
        .map(|p| (p.name.as_str(), p.unit_bytes))
        .collect();
    ordered_planes.sort_unstable_by(|a, b| a.0.cmp(b.0));
    hasher.update(&(ordered_planes.len() as u64).to_le_bytes());
    for (name, unit_bytes) in ordered_planes {
        hasher.update(&(name.len() as u64).to_le_bytes());
        hasher.update(name.as_bytes());
        hasher.update(&unit_bytes.to_le_bytes());
    }
    hasher.update(&(geo.row_plane_name.len() as u64).to_le_bytes());
    hasher.update(geo.row_plane_name.as_bytes());
    hasher.update(&geo.row_bytes.to_le_bytes());

    let mut out = [0u8; 16];
    hasher
        .finalize_variable(&mut out)
        .expect("BLAKE2b-128 finalize");
    out
}

/// Compute the deterministic 16-byte BLAKE2b-128 geometry fingerprint for a single-rank (`ranks = 1`)
/// `CacheGeometry`, matching `superalloy_temper::CacheGeometry { ranks: 1, .. }.layout_fingerprint()`.
pub fn cache_geometry_fingerprint(geo: &CacheGeometry) -> [u8; 16] {
    cache_geometry_fingerprint_for_ranks(geo, 1)
}

impl CacheGeometry {
    pub fn geometry_fingerprint(&self) -> [u8; 16] {
        cache_geometry_fingerprint(self)
    }
}

fn validate_vocab(v: &VocabContract) -> Result<(), IngotError> {
    if v.vocabulary == 0 {
        return Err(IngotError::ContractValidation(
            "VocabContract.vocabulary must be > 0".to_string(),
        ));
    }
    if v.input_vocabulary == 0 {
        return Err(IngotError::ContractValidation(
            "VocabContract.input_vocabulary must be > 0".to_string(),
        ));
    }
    for &tok in &v.eos_token_ids {
        if u64::from(tok) >= v.vocabulary {
            return Err(IngotError::ContractValidation(format!(
                "eos_token_id {tok} out of vocabulary bounds {}",
                v.vocabulary
            )));
        }
    }
    for &tok in &v.rejected_tokens {
        if u64::from(tok) >= v.vocabulary {
            return Err(IngotError::ContractValidation(format!(
                "rejected_token {tok} out of vocabulary bounds {}",
                v.vocabulary
            )));
        }
    }
    Ok(())
}

/// Parsed `CoreBody.hardware_identity`.
///
/// Accepts legacy tags (`"apple10"`, `"apple10-metal4"`) and structured tags
/// (`"apple10:<chip>:<os_build>"`), rejecting non-Apple or malformed identities.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HardwareIdentity {
    pub family: String,
    pub chip: Option<String>,
    pub os_build: Option<String>,
}

impl HardwareIdentity {
    /// Returns `true` when this identity requires Apple10 NAX hardware features.
    #[inline]
    pub fn requires_apple10_nax(&self) -> bool {
        self.family == "apple10"
    }
}

/// Validate a `CoreBody.hardware_identity` string.
pub fn validate_hardware_identity(raw: &str) -> Result<HardwareIdentity, IngotError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(IngotError::ContractValidation(
            "hardware_identity must be non-empty (expected \"apple10\", \"apple10-metal4\", or \"apple10:<chip>:<os_build>\")"
                .to_string(),
        ));
    }
    if trimmed == "apple10" || trimmed == "apple10-metal4" {
        return Ok(HardwareIdentity {
            family: "apple10".to_string(),
            chip: None,
            os_build: None,
        });
    }
    let parts: Vec<&str> = trimmed.split(':').collect();
    if parts.len() == 3 {
        let (family, chip, os_build) = (parts[0], parts[1], parts[2]);
        if family != "apple10" {
            return Err(IngotError::ContractValidation(format!(
                "unsupported hardware_identity family `{family}` in `{raw}` (only Apple10 Metal 4 is supported)"
            )));
        }
        if chip.is_empty() || os_build.is_empty() {
            return Err(IngotError::ContractValidation(format!(
                "malformed hardware_identity `{raw}`: expected \"apple10:<chip>:<os_build>\" with non-empty chip and os_build"
            )));
        }
        return Ok(HardwareIdentity {
            family: family.to_string(),
            chip: Some(chip.to_string()),
            os_build: Some(os_build.to_string()),
        });
    }
    Err(IngotError::ContractValidation(format!(
        "unsupported or malformed hardware_identity `{raw}` (expected \"apple10\", \"apple10-metal4\", or \"apple10:<chip>:<os_build>\")"
    )))
}

pub fn validate_sampling_defaults(p: &DefaultSamplingParameters) -> Result<(), IngotError> {
    if !p.temperature.is_finite() || p.temperature <= 0.0 {
        return Err(IngotError::ContractValidation(format!(
            "DefaultSamplingParameters.temperature ({}) must be finite and > 0.0",
            p.temperature
        )));
    }
    if p.top_k < 0 {
        return Err(IngotError::ContractValidation(format!(
            "DefaultSamplingParameters.top_k ({}) must be >= 0",
            p.top_k
        )));
    }
    if !p.top_p.is_finite() || !(p.top_p > 0.0 && p.top_p <= 1.0) {
        return Err(IngotError::ContractValidation(format!(
            "DefaultSamplingParameters.top_p ({}) must be in (0.0, 1.0]",
            p.top_p
        )));
    }
    if !p.min_p.is_finite() || !(0.0..=1.0).contains(&p.min_p) {
        return Err(IngotError::ContractValidation(format!(
            "DefaultSamplingParameters.min_p ({}) must be in [0.0, 1.0]",
            p.min_p
        )));
    }
    if !p.repetition_penalty.is_finite() || p.repetition_penalty <= 0.0 {
        return Err(IngotError::ContractValidation(format!(
            "DefaultSamplingParameters.repetition_penalty ({}) must be > 0.0",
            p.repetition_penalty
        )));
    }
    if !p.presence_penalty.is_finite() {
        return Err(IngotError::ContractValidation(
            "DefaultSamplingParameters.presence_penalty must be finite".to_string(),
        ));
    }
    if !p.frequency_penalty.is_finite() {
        return Err(IngotError::ContractValidation(
            "DefaultSamplingParameters.frequency_penalty must be finite".to_string(),
        ));
    }

    if let Some(ranges) = p.ranges {
        if let Some(r) = ranges.temperature {
            validate_float_range("temperature", r, p.temperature, |v| v > 0.0)?;
        }
        if let Some(r) = ranges.top_k {
            validate_int_range("top_k", r, p.top_k, |v| v >= 0)?;
        }
        if let Some(r) = ranges.top_p {
            validate_float_range("top_p", r, p.top_p, |v| v > 0.0 && v <= 1.0)?;
        }
        if let Some(r) = ranges.min_p {
            validate_float_range("min_p", r, p.min_p, |v| (0.0..=1.0).contains(&v))?;
        }
        if let Some(r) = ranges.repetition_penalty {
            validate_float_range("repetition_penalty", r, p.repetition_penalty, |v| v > 0.0)?;
        }
        if let Some(r) = ranges.presence_penalty {
            validate_float_range("presence_penalty", r, p.presence_penalty, f32::is_finite)?;
        }
        if let Some(r) = ranges.frequency_penalty {
            validate_float_range("frequency_penalty", r, p.frequency_penalty, f32::is_finite)?;
        }
    }
    Ok(())
}

fn validate_float_range(
    name: &str,
    range: SamplingFloatRange,
    default_val: f32,
    valid: impl Fn(f32) -> bool,
) -> Result<(), IngotError> {
    let min = range.min.ok_or_else(|| {
        IngotError::ContractValidation(format!("sampling range `{name}` missing min bound"))
    })?;
    let max = range.max.ok_or_else(|| {
        IngotError::ContractValidation(format!("sampling range `{name}` missing max bound"))
    })?;
    if !min.is_finite() || !max.is_finite() || !valid(min) || !valid(max) {
        return Err(IngotError::ContractValidation(format!(
            "sampling range `{name}` [{min}, {max}] contains invalid endpoint"
        )));
    }
    if min > max {
        return Err(IngotError::ContractValidation(format!(
            "sampling range `{name}` has min {min} > max {max}"
        )));
    }
    if default_val < min || default_val > max {
        return Err(IngotError::ContractValidation(format!(
            "default `{name}` ({default_val}) falls outside declared range [{min}, {max}]"
        )));
    }
    Ok(())
}

fn validate_int_range(
    name: &str,
    range: SamplingIntRange,
    default_val: i32,
    valid: impl Fn(i32) -> bool,
) -> Result<(), IngotError> {
    let min = range.min.ok_or_else(|| {
        IngotError::ContractValidation(format!("sampling range `{name}` missing min bound"))
    })?;
    let max = range.max.ok_or_else(|| {
        IngotError::ContractValidation(format!("sampling range `{name}` missing max bound"))
    })?;
    if !valid(min) || !valid(max) || min > max {
        return Err(IngotError::ContractValidation(format!(
            "sampling range `{name}` [{min}, {max}] is invalid"
        )));
    }
    if default_val < min || default_val > max {
        return Err(IngotError::ContractValidation(format!(
            "default `{name}` ({default_val}) falls outside declared range [{min}, {max}]"
        )));
    }
    Ok(())
}

impl DefaultSamplingParameters {
    /// Validate and clamp optional caller-provided sampling values into declared ranges,
    /// rejecting non-finite (`NaN`/`Inf`) float sampling parameters with an error.
    #[allow(clippy::too_many_arguments)]
    pub fn try_resolve_request(
        &self,
        temperature: Option<f32>,
        top_k: Option<i32>,
        top_p: Option<f32>,
        min_p: Option<f32>,
        repetition_penalty: Option<f32>,
        presence_penalty: Option<f32>,
        frequency_penalty: Option<f32>,
    ) -> Result<ResolvedSamplingRequest, IngotError> {
        for (name, val) in [
            ("temperature", temperature),
            ("top_p", top_p),
            ("min_p", min_p),
            ("repetition_penalty", repetition_penalty),
            ("presence_penalty", presence_penalty),
            ("frequency_penalty", frequency_penalty),
        ] {
            if let Some(v) = val {
                if !v.is_finite() {
                    return Err(IngotError::ContractValidation(format!(
                        "sampling parameter `{name}` must be finite (got {v})"
                    )));
                }
                if name == "temperature" && v < 0.0 {
                    return Err(IngotError::ContractValidation(format!(
                        "sampling parameter `temperature` must be >= 0.0 (got {v})"
                    )));
                }
            }
        }
        Ok(self.resolve_request(
            temperature,
            top_k,
            top_p,
            min_p,
            repetition_penalty,
            presence_penalty,
            frequency_penalty,
        ))
    }

    /// Clamp optional caller-provided sampling values into declared ranges.
    /// Omitted ranges or non-finite (`NaN`/`Inf`) values fall back to their declared finite defaults.
    #[allow(clippy::too_many_arguments)]
    pub fn resolve_request(
        &self,
        temperature: Option<f32>,
        top_k: Option<i32>,
        top_p: Option<f32>,
        min_p: Option<f32>,
        repetition_penalty: Option<f32>,
        presence_penalty: Option<f32>,
        frequency_penalty: Option<f32>,
    ) -> ResolvedSamplingRequest {
        let clamp_f = |req: Option<f32>, def: f32, range: Option<SamplingFloatRange>| -> f32 {
            match (req, range) {
                (Some(v), Some(SamplingFloatRange { min: Some(lo), max: Some(hi) }))
                    if v.is_finite() =>
                {
                    v.clamp(lo, hi)
                }
                _ => def,
            }
        };
        let clamp_i = |req: Option<i32>, def: i32, range: Option<SamplingIntRange>| -> i32 {
            match (req, range) {
                (Some(v), Some(SamplingIntRange { min: Some(lo), max: Some(hi) })) => {
                    v.clamp(lo, hi)
                }
                _ => def,
            }
        };
        let r = self.ranges;
        ResolvedSamplingRequest {
            temperature: clamp_f(temperature, self.temperature, r.and_then(|x| x.temperature)),
            top_k: clamp_i(top_k, self.top_k, r.and_then(|x| x.top_k)),
            top_p: clamp_f(top_p, self.top_p, r.and_then(|x| x.top_p)),
            min_p: clamp_f(min_p, self.min_p, r.and_then(|x| x.min_p)),
            repetition_penalty: clamp_f(
                repetition_penalty,
                self.repetition_penalty,
                r.and_then(|x| x.repetition_penalty),
            ),
            presence_penalty: clamp_f(
                presence_penalty,
                self.presence_penalty,
                r.and_then(|x| x.presence_penalty),
            ),
            frequency_penalty: clamp_f(
                frequency_penalty,
                self.frequency_penalty,
                r.and_then(|x| x.frequency_penalty),
            ),
        }
    }
}

pub fn validate_vision_capacity(v: &VisionCapacity) -> Result<(), IngotError> {
    if v.max_images == 0 {
        if v.feature_slots != 0
            || v.features_per_request != 0
            || v.patches_per_feature != 0
            || !v.patch_capacities.is_empty()
            || v.patch_size != 0
            || v.image_token_id != 0
            || v.image_newline_token_id != 0
            || v.image_end_token_id != 0
        {
            return Err(IngotError::ContractValidation(
                "text-only VisionCapacity must encode all zeros with empty patch_capacities"
                    .to_string(),
            ));
        }
        return Ok(());
    }
    if v.patch_size > 0 && !(8..=64).contains(&v.patch_size) {
        return Err(IngotError::ContractValidation(format!(
            "VisionCapacity.patch_size ({}) must be 0 (default 14) or in 8..=64",
            v.patch_size
        )));
    }
    if v.patches_per_feature == 0 {
        return Err(IngotError::ContractValidation(
            "VisionCapacity.patches_per_feature must be > 0 when max_images > 0".to_string(),
        ));
    }
    if v.image_end_token_id != 0
        && (v.image_newline_token_id == 0 || v.patches_per_feature != 4)
    {
        return Err(IngotError::ContractValidation(format!(
            "VisionCapacity.image_end_token_id ({}) requires image_newline_token_id != 0 and patches_per_feature == 4 (got image_newline_token_id={}, patches_per_feature={})",
            v.image_end_token_id, v.image_newline_token_id, v.patches_per_feature
        )));
    }
    if v.patch_capacities.is_empty() {
        return Err(IngotError::ContractValidation(
            "VisionCapacity.patch_capacities must be non-empty when max_images > 0".to_string(),
        ));
    }
    let mut prev = 0u64;
    for &cap in &v.patch_capacities {
        if cap == 0 || cap % v.patches_per_feature != 0 {
            return Err(IngotError::ContractValidation(format!(
                "VisionCapacity patch_capacity {cap} must be a positive multiple of patches_per_feature ({})",
                v.patches_per_feature
            )));
        }
        if cap <= prev {
            return Err(IngotError::ContractValidation(
                "VisionCapacity.patch_capacities must be strictly sorted ascending".to_string(),
            ));
        }
        prev = cap;
    }
    Ok(())
}

pub fn validate_frontend_contract(
    f: &FrontendContract,
    vision_enabled: bool,
) -> Result<(), IngotError> {
    if let Some(tools) = &f.tools {
        let kind = ToolParserKind::try_from(tools.kind).map_err(|_| {
            IngotError::ContractValidation(format!("unknown ToolParserKind {}", tools.kind))
        })?;
        if kind == ToolParserKind::Unspecified {
            return Err(IngotError::ContractValidation(
                "ToolParserKind::Unspecified (0) is rejected".to_string(),
            ));
        }
        for (pair_name, open, close) in [
            ("call_open/call_close", &tools.call_open, &tools.call_close),
            ("block_open/block_close", &tools.block_open, &tools.block_close),
            ("key_open/key_close", &tools.key_open, &tools.key_close),
            ("value_open/value_close", &tools.value_open, &tools.value_close),
        ] {
            if open.is_empty() != close.is_empty() {
                return Err(IngotError::ContractValidation(format!(
                    "ToolParser {pair_name} must both be empty or both be non-empty"
                )));
            }
        }
    }
    if let Some(reasoning) = &f.reasoning {
        let kind = ReasoningParserKind::try_from(reasoning.kind).map_err(|_| {
            IngotError::ContractValidation(format!(
                "unknown ReasoningParserKind {}",
                reasoning.kind
            ))
        })?;
        if kind == ReasoningParserKind::Unspecified {
            return Err(IngotError::ContractValidation(
                "ReasoningParserKind::Unspecified (0) is rejected".to_string(),
            ));
        }
    }
    if let Some(raw_prep) = f.image_preprocessor {
        let kind = ImagePreprocessorKind::try_from(raw_prep).map_err(|_| {
            IngotError::ContractValidation(format!("unknown ImagePreprocessorKind {raw_prep}"))
        })?;
        if kind == ImagePreprocessorKind::Unspecified {
            return Err(IngotError::ContractValidation(
                "ImagePreprocessorKind::Unspecified (0) is rejected".to_string(),
            ));
        }
    } else if vision_enabled {
        return Err(IngotError::ContractValidation(
            "vision-enabled core must declare image_preprocessor".to_string(),
        ));
    }
    if let Some(raw_layout) = f.image_layout {
        let kind = ImageLayoutKind::try_from(raw_layout).map_err(|_| {
            IngotError::ContractValidation(format!("unknown ImageLayoutKind {raw_layout}"))
        })?;
        if kind == ImageLayoutKind::Unspecified {
            return Err(IngotError::ContractValidation(
                "ImageLayoutKind::Unspecified (0) is rejected".to_string(),
            ));
        }
    } else if vision_enabled {
        return Err(IngotError::ContractValidation(
            "vision-enabled core must declare image_layout".to_string(),
        ));
    }
    validate_reasoning_effort_vocabulary(f)?;
    Ok(())
}

impl FrontendContract {
    /// Validate and resolve a requested reasoning effort against this contract's declared
    /// vocabulary.
    ///
    /// - When `supported_reasoning_efforts` is empty (legacy/pre-declaration contract), the
    ///   requested value passes through unchanged and `None` resolves to `None`, leaving runtime
    ///   defaults in control.
    /// - When the vocabulary is declared, a requested value must be a member of
    ///   `supported_reasoning_efforts`; `None` resolves to `default_reasoning_effort` when set,
    ///   otherwise `None`.
    pub fn resolve_reasoning_effort(
        &self,
        requested: Option<&str>,
    ) -> Result<Option<String>, String> {
        let requested = requested.map(str::trim).filter(|s| !s.is_empty());
        if self.supported_reasoning_efforts.is_empty() {
            return Ok(requested.map(str::to_string));
        }
        if !self.default_reasoning_effort.is_empty()
            && !self
                .supported_reasoning_efforts
                .iter()
                .any(|e| e == &self.default_reasoning_effort)
        {
            return Err(format!(
                "default_reasoning_effort `{}` is not in supported_reasoning_efforts [{}]",
                self.default_reasoning_effort,
                self.supported_reasoning_efforts.join(", ")
            ));
        }
        match requested {
            Some(req) => {
                if !self.supported_reasoning_efforts.iter().any(|e| e == req) {
                    return Err(format!(
                        "unsupported reasoning_effort `{req}` (supported: {})",
                        self.supported_reasoning_efforts.join(", ")
                    ));
                }
                Ok(Some(req.to_string()))
            }
            None => {
                if self.default_reasoning_effort.is_empty() {
                    Ok(None)
                } else {
                    Ok(Some(self.default_reasoning_effort.clone()))
                }
            }
        }
    }
}

fn is_valid_reasoning_effort_token(entry: &str) -> bool {
    !entry.is_empty()
        && entry.trim() == entry
        && entry
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-' || b == b'_')
}

fn validate_reasoning_effort_vocabulary(f: &FrontendContract) -> Result<(), IngotError> {
    if f.supported_reasoning_efforts.is_empty() && f.default_reasoning_effort.is_empty() {
        return Ok(());
    }
    if f.supported_reasoning_efforts.is_empty() {
        return Err(IngotError::ContractValidation(
            "FrontendContract.default_reasoning_effort requires non-empty supported_reasoning_efforts"
                .to_string(),
        ));
    }
    let mut seen: HashSet<&str> = HashSet::with_capacity(f.supported_reasoning_efforts.len());
    for effort in &f.supported_reasoning_efforts {
        if !is_valid_reasoning_effort_token(effort) {
            return Err(IngotError::ContractValidation(format!(
                "supported_reasoning_efforts entry `{effort}` must be non-empty trimmed ASCII lowercase (letters, digits, `-`, `_`)"
            )));
        }
        if !seen.insert(effort.as_str()) {
            return Err(IngotError::ContractValidation(format!(
                "duplicate supported_reasoning_efforts entry `{effort}`"
            )));
        }
    }
    if !f.default_reasoning_effort.is_empty()
        && !seen.contains(f.default_reasoning_effort.as_str())
    {
        return Err(IngotError::ContractValidation(format!(
            "FrontendContract.default_reasoning_effort `{}` is not listed in supported_reasoning_efforts",
            f.default_reasoning_effort
        )));
    }
    Ok(())
}

fn validate_cache_geometry(
    geo: &CacheGeometry,
    expected_page_tokens: u64,
    encode_only: bool,
    diffusion_only: bool,
) -> Result<(), IngotError> {
    if geo.page_tokens != expected_page_tokens {
        return Err(IngotError::ContractValidation(format!(
            "CacheGeometry.page_tokens ({}) does not match ServingContract.page_tokens ({expected_page_tokens})",
            geo.page_tokens
        )));
    }
    if geo.planes.is_empty() && !encode_only && !diffusion_only {
        return Err(IngotError::ContractValidation(
            "CacheGeometry.planes must be non-empty".to_string(),
        ));
    }
    let mut seen: HashSet<&str> = HashSet::new();
    for plane in &geo.planes {
        if plane.name.is_empty() {
            return Err(IngotError::ContractValidation(
                "CacheGeometry page plane name must be non-empty".to_string(),
            ));
        }
        if !seen.insert(plane.name.as_str()) {
            return Err(IngotError::ContractValidation(format!(
                "duplicate CacheGeometry plane name `{}`",
                plane.name
            )));
        }
        if plane.unit_bytes == 0 {
            return Err(IngotError::ContractValidation(format!(
                "CacheGeometry plane `{}` unit_bytes must be > 0",
                plane.name
            )));
        }
    }
    if encode_only {
        if geo.row_bytes == 0 {
            return Ok(());
        }
        if geo.row_bytes % STATE_ALIGNMENT_BYTES != 0 {
            return Err(IngotError::ContractValidation(format!(
                "CacheGeometry.row_bytes ({}) must be a multiple of {STATE_ALIGNMENT_BYTES}",
                geo.row_bytes
            )));
        }
        if geo.row_plane_name.is_empty() {
            return Err(IngotError::ContractValidation(
                "CacheGeometry.row_plane_name must be non-empty when row_bytes > 0".to_string(),
            ));
        }
        return Ok(());
    }
    if geo.row_plane_name.is_empty() {
        return Err(IngotError::ContractValidation(
            "CacheGeometry.row_plane_name must be non-empty".to_string(),
        ));
    }
    if geo.row_bytes == 0 || geo.row_bytes % STATE_ALIGNMENT_BYTES != 0 {
        return Err(IngotError::ContractValidation(format!(
            "CacheGeometry.row_bytes ({}) must be a positive multiple of {STATE_ALIGNMENT_BYTES}",
            geo.row_bytes
        )));
    }
    Ok(())
}

fn validate_continuation_layout(
    layout: &ContinuationLayout,
    expected_row_bytes: u64,
    encode_only: bool,
) -> Result<(), IngotError> {
    if layout.state_rows_per_request == 0 && !encode_only {
        return Err(IngotError::ContractValidation(
            "ContinuationLayout.state_rows_per_request must be >= 1".to_string(),
        ));
    }
    if encode_only && layout.row_bytes == 0 {
        if !layout.regions.is_empty() {
            return Err(IngotError::ContractValidation(
                "ContinuationLayout.regions must be empty when row_bytes == 0".to_string(),
            ));
        }
        if layout.row_bytes != expected_row_bytes {
            return Err(IngotError::ContractValidation(format!(
                "ContinuationLayout.row_bytes ({}) != CacheGeometry.row_bytes ({expected_row_bytes})",
                layout.row_bytes
            )));
        }
        return Ok(());
    }
    if layout.row_bytes == 0 || layout.row_bytes % STATE_ALIGNMENT_BYTES != 0 {
        return Err(IngotError::ContractValidation(format!(
            "ContinuationLayout.row_bytes ({}) must be a positive multiple of {STATE_ALIGNMENT_BYTES}",
            layout.row_bytes
        )));
    }
    if layout.row_bytes != expected_row_bytes {
        return Err(IngotError::ContractValidation(format!(
            "ContinuationLayout.row_bytes ({}) != CacheGeometry.row_bytes ({expected_row_bytes})",
            layout.row_bytes
        )));
    }
    let mut seen: HashSet<&str> = HashSet::new();
    let mut spans: Vec<(u64, u64, &str)> = Vec::with_capacity(layout.regions.len());
    for reg in &layout.regions {
        if reg.name.is_empty() {
            return Err(IngotError::ContractValidation(
                "StateRegion.name must be non-empty".to_string(),
            ));
        }
        if !seen.insert(reg.name.as_str()) {
            return Err(IngotError::ContractValidation(format!(
                "duplicate StateRegion name `{}`",
                reg.name
            )));
        }
        if reg.offset_bytes % STATE_ALIGNMENT_BYTES != 0 {
            return Err(IngotError::ContractValidation(format!(
                "StateRegion `{}` offset {} is not {STATE_ALIGNMENT_BYTES}-byte aligned",
                reg.name, reg.offset_bytes
            )));
        }
        if reg.size_bytes == 0 {
            return Err(IngotError::ContractValidation(format!(
                "StateRegion `{}` size_bytes must be > 0",
                reg.name
            )));
        }
        let end = reg
            .offset_bytes
            .checked_add(reg.size_bytes)
            .ok_or_else(|| {
                IngotError::ContractValidation("StateRegion offset + size overflow".to_string())
            })?;
        if end > layout.row_bytes {
            return Err(IngotError::ContractValidation(format!(
                "StateRegion `{}` end {end} exceeds row_bytes {}",
                reg.name, layout.row_bytes
            )));
        }
        spans.push((reg.offset_bytes, end, reg.name.as_str()));
    }
    spans.sort_unstable_by_key(|&(s, e, _)| (s, e));
    for w in spans.windows(2) {
        if w[1].0 < w[0].1 {
            return Err(IngotError::ContractValidation(format!(
                "StateRegions `{}` [{}, {}) and `{}` [{}, {}) overlap",
                w[0].2, w[0].0, w[0].1, w[1].2, w[1].0, w[1].1
            )));
        }
    }
    Ok(())
}

fn validate_tensor_descriptor(
    td: &TensorDescriptor,
    allocs: &HashMap<u32, &Allocation>,
) -> Result<(), IngotError> {
    if td.name.is_empty() {
        return Err(IngotError::ContractValidation(format!(
            "TensorDescriptor id {} has empty name",
            td.id
        )));
    }
    let dtype = TensorDType::try_from(td.dtype).map_err(|_| {
        IngotError::ContractValidation(format!(
            "TensorDescriptor `{}` has unknown dtype {}",
            td.name, td.dtype
        ))
    })?;
    if dtype == TensorDType::Unspecified {
        return Err(IngotError::ContractValidation(format!(
            "TensorDescriptor `{}` cannot use TensorDType::Unspecified",
            td.name
        )));
    }
    if td.rank == 0 || td.dimensions.len() != td.rank as usize || td.strides.len() != td.rank as usize
    {
        return Err(IngotError::ContractValidation(format!(
            "TensorDescriptor `{}` rank/dimensions/strides length mismatch",
            td.name
        )));
    }
    if !allocs.contains_key(&td.data_allocation_id) {
        return Err(IngotError::ContractValidation(format!(
            "TensorDescriptor `{}` references unknown data_allocation_id {}",
            td.name, td.data_allocation_id
        )));
    }

    // Verify silicon-verified 128-byte outer stride & coupled UE8M0 scale-stride law for
    // sub-byte / 1-byte blockwise tensors.
    if let Some(scale) = td.scale_plane {
        if !allocs.contains_key(&scale.scale_allocation_id) {
            return Err(IngotError::ContractValidation(format!(
                "TensorDescriptor `{}` references unknown scale_allocation_id {}",
                td.name, scale.scale_allocation_id
            )));
        }
        if td.data_byte_offset % TENSOR_STRIDE_ALIGN_BYTES != 0
            || scale.scale_byte_offset % TENSOR_STRIDE_ALIGN_BYTES != 0
        {
            return Err(IngotError::ContractValidation(format!(
                "blockwise TensorDescriptor `{}` data/scale byte offsets must be {TENSOR_STRIDE_ALIGN_BYTES}-byte aligned",
                td.name
            )));
        }
        if scale.block_size == 0 {
            return Err(IngotError::ContractValidation(format!(
                "TensorDescriptor `{}` scale block_size must be > 0",
                td.name
            )));
        }
        if td.rank >= 2 {
            let k = td.dimensions[0];
            let s_elems = td.strides[1];
            if k % 32 != 0 {
                return Err(IngotError::ContractValidation(format!(
                    "blockwise TensorDescriptor `{}` K={k} must be a multiple of 32",
                    td.name
                )));
            }
            let min_stride_elems = match dtype {
                TensorDType::Fp4E2m1 | TensorDType::Int4 => 256u64,
                TensorDType::Fp8E4m3 | TensorDType::Int8 => 128u64,
                TensorDType::Int2 => 512u64,
                _ => 1u64,
            };
            if s_elems < k || s_elems % min_stride_elems != 0 {
                return Err(IngotError::ContractValidation(format!(
                    "blockwise TensorDescriptor `{}` strides[1]={s_elems} must be >= K ({k}) and a multiple of {min_stride_elems} elements (128 B)",
                    td.name
                )));
            }
            if scale.block_size == 32 && scale.scale_row_stride_bytes != s_elems / 32 {
                return Err(IngotError::ContractValidation(format!(
                    "blockwise TensorDescriptor `{}` scale_row_stride_bytes ({}) must equal strides[1]/32 ({})",
                    td.name,
                    scale.scale_row_stride_bytes,
                    s_elems / 32
                )));
            }
        }
    }
    Ok(())
}

/// Validate declared [`CoreParameterSpec`] entries: unique non-empty names, finite
/// `min_value <= default_value <= max_value`, and unique `parameter_index`.
///
/// Returns the set of declared `parameter_index` values for `ValueSource::CoreParameter` checks.
pub fn validate_core_parameters(params: &[CoreParameterSpec]) -> Result<HashSet<u32>, IngotError> {
    let mut names: HashSet<&str> = HashSet::with_capacity(params.len());
    let mut indices: HashSet<u32> = HashSet::with_capacity(params.len());
    for spec in params {
        if spec.name.is_empty() {
            return Err(IngotError::ContractValidation(
                "CoreParameterSpec.name must be non-empty".to_string(),
            ));
        }
        if !names.insert(spec.name.as_str()) {
            return Err(IngotError::ContractValidation(format!(
                "duplicate CoreParameterSpec name `{}`",
                spec.name
            )));
        }
        if !spec.min_value.is_finite()
            || !spec.default_value.is_finite()
            || !spec.max_value.is_finite()
        {
            return Err(IngotError::ContractValidation(format!(
                "CoreParameterSpec `{}` min_value/default_value/max_value must be finite",
                spec.name
            )));
        }
        if spec.min_value > spec.default_value || spec.default_value > spec.max_value {
            return Err(IngotError::ContractValidation(format!(
                "CoreParameterSpec `{}` must satisfy min_value ({}) <= default_value ({}) <= max_value ({})",
                spec.name, spec.min_value, spec.default_value, spec.max_value
            )));
        }
        if !indices.insert(spec.parameter_index) {
            return Err(IngotError::ContractValidation(format!(
                "duplicate CoreParameterSpec parameter_index {}",
                spec.parameter_index
            )));
        }
    }
    Ok(indices)
}

/// Validate [`SpeculativeContract`] (tag 23 on `ServingContract`):
/// - `method` must be in `{"", "none", "mtp", "dflash2"}`.
/// - `ple_storage` must be in `{"", "none", "uma", "ssd"}`.
/// - When `method` is enabled (`!= ""` and `!= "none"`):
///   - `draft_tokens` must be in `1..=resolved_completion_token_capacity`.
///   - When `ring_entries > 0`, `ring_entries >= draft_tokens + 2`.
/// - When `valid_vocabulary > 0`, `valid_vocabulary <= vocabulary`.
pub fn validate_speculative_contract(
    spec: &SpeculativeContract,
    resolved_completion_tokens: u32,
    vocabulary: u64,
) -> Result<(), IngotError> {
    if !matches!(spec.method.as_str(), "" | "none" | "mtp" | "dflash2") {
        return Err(IngotError::ContractValidation(format!(
            "invalid SpeculativeContract.method `{}` (expected one of \"\", \"none\", \"mtp\", \"dflash2\")",
            spec.method
        )));
    }
    if !matches!(spec.ple_storage.as_str(), "" | "none" | "uma" | "ssd") {
        return Err(IngotError::ContractValidation(format!(
            "invalid SpeculativeContract.ple_storage `{}` (expected one of \"\", \"none\", \"uma\", \"ssd\")",
            spec.ple_storage
        )));
    }
    if spec.is_enabled() {
        if spec.draft_tokens < 1 || spec.draft_tokens > resolved_completion_tokens {
            return Err(IngotError::ContractValidation(format!(
                "SpeculativeContract.draft_tokens ({}) must be in 1..={resolved_completion_tokens} when method is `{}`",
                spec.draft_tokens, spec.method
            )));
        }
        if spec.ring_entries > 0 {
            let min_ring = spec.draft_tokens.saturating_add(2);
            if spec.ring_entries < min_ring {
                return Err(IngotError::ContractValidation(format!(
                    "SpeculativeContract.ring_entries ({}) must be >= draft_tokens + 2 ({min_ring})",
                    spec.ring_entries
                )));
            }
        }
    }
    if spec.valid_vocabulary > 0 && u64::from(spec.valid_vocabulary) > vocabulary {
        return Err(IngotError::ContractValidation(format!(
            "SpeculativeContract.valid_vocabulary ({}) exceeds VocabContract.vocabulary ({vocabulary})",
            spec.valid_vocabulary
        )));
    }
    Ok(())
}

#[inline]
const fn is_text_forward_program(kind: ProgramKind) -> bool {
    matches!(
        kind,
        ProgramKind::Prefill
            | ProgramKind::TerminalPrefill
            | ProgramKind::ScoredPrefill
            | ProgramKind::Decode
            | ProgramKind::Mixed
            | ProgramKind::Speculative
            | ProgramKind::Resume
    )
}

/// Validate declared [`EmbeddingTableDesc`] entries:
/// - Positional invariant `embedding_tables[i].id == i as u32` (no ID/index drift).
/// - Unique non-empty names, positive `rows` and `embedding_width`.
/// - When `scale_row_bytes > 0` and `row_bytes > 0`, `scale_row_bytes < row_bytes`.
/// - `head_vocab_sizes` and `head_offsets` have equal length, positive sizes, and fit within `rows`.
/// - When `ngram_max_order > 1`, `hash_multipliers` has at least `ngram_max_order` non-zero entries
///   and `head_vocab_sizes` is non-empty and divisible by `ngram_max_order - 1`.
/// - `shard_sha256` is either empty or exactly 32 bytes.
/// - `shard_filename`, when non-empty, is a safe relative path without traversal.
pub fn validate_embedding_tables(tables: &[EmbeddingTableDesc]) -> Result<(), IngotError> {
    let mut names: HashSet<&str> = HashSet::with_capacity(tables.len());
    for (idx, desc) in tables.iter().enumerate() {
        let expected_id = idx as u32;
        if desc.id != expected_id {
            return Err(IngotError::ContractValidation(format!(
                "embedding_tables[{idx}].id ({}) must equal positional index {expected_id}",
                desc.id
            )));
        }
        if desc.name.is_empty() {
            return Err(IngotError::ContractValidation(format!(
                "embedding_tables[{idx}] has empty name"
            )));
        }
        if !names.insert(desc.name.as_str()) {
            return Err(IngotError::ContractValidation(format!(
                "duplicate EmbeddingTableDesc name `{}`",
                desc.name
            )));
        }
        if desc.rows == 0 {
            return Err(IngotError::ContractValidation(format!(
                "EmbeddingTableDesc `{}` rows must be > 0",
                desc.name
            )));
        }
        if desc.embedding_width == 0 {
            return Err(IngotError::ContractValidation(format!(
                "EmbeddingTableDesc `{}` embedding_width must be > 0",
                desc.name
            )));
        }
        if desc.scale_row_bytes > 0 && desc.row_bytes > 0 && desc.scale_row_bytes >= desc.row_bytes
        {
            return Err(IngotError::ContractValidation(format!(
                "EmbeddingTableDesc `{}` scale_row_bytes ({}) must be < row_bytes ({})",
                desc.name, desc.scale_row_bytes, desc.row_bytes
            )));
        }
        if desc.head_vocab_sizes.len() != desc.head_offsets.len() {
            return Err(IngotError::ContractValidation(format!(
                "EmbeddingTableDesc `{}` head_vocab_sizes len ({}) != head_offsets len ({})",
                desc.name,
                desc.head_vocab_sizes.len(),
                desc.head_offsets.len()
            )));
        }
        for (h_idx, (&sz, &off)) in desc
            .head_vocab_sizes
            .iter()
            .zip(desc.head_offsets.iter())
            .enumerate()
        {
            if sz == 0 {
                return Err(IngotError::ContractValidation(format!(
                    "EmbeddingTableDesc `{}` head_vocab_sizes[{h_idx}] must be > 0",
                    desc.name
                )));
            }
            let end = off.checked_add(sz).ok_or_else(|| {
                IngotError::ContractValidation(format!(
                    "EmbeddingTableDesc `{}` head[{h_idx}] offset + size overflow",
                    desc.name
                ))
            })?;
            if end > desc.rows {
                return Err(IngotError::ContractValidation(format!(
                    "EmbeddingTableDesc `{}` head[{h_idx}] span [{off}, {end}) exceeds rows ({})",
                    desc.name, desc.rows
                )));
            }
        }
        if desc.ngram_max_order > 1 {
            let need_mults = desc.ngram_max_order as usize;
            if desc.hash_multipliers.len() < need_mults {
                return Err(IngotError::ContractValidation(format!(
                    "EmbeddingTableDesc `{}` ngram_max_order={} requires at least {need_mults} hash_multipliers (got {})",
                    desc.name,
                    desc.ngram_max_order,
                    desc.hash_multipliers.len()
                )));
            }
            if desc.hash_multipliers.iter().any(|&m| m == 0) {
                return Err(IngotError::ContractValidation(format!(
                    "EmbeddingTableDesc `{}` hash_multipliers must all be non-zero",
                    desc.name
                )));
            }
            let num_orders = (desc.ngram_max_order - 1) as usize;
            if desc.head_vocab_sizes.is_empty() || desc.head_vocab_sizes.len() % num_orders != 0 {
                return Err(IngotError::ContractValidation(format!(
                    "EmbeddingTableDesc `{}` ngram_max_order={} requires non-empty head_vocab_sizes divisible by {num_orders} (got {})",
                    desc.name,
                    desc.ngram_max_order,
                    desc.head_vocab_sizes.len()
                )));
            }
        }
        if !desc.shard_sha256.is_empty() && desc.shard_sha256.len() != 32 {
            return Err(IngotError::ContractValidation(format!(
                "EmbeddingTableDesc `{}` shard_sha256 must be 0 or 32 bytes (got {})",
                desc.name,
                desc.shard_sha256.len()
            )));
        }
        if !desc.shard_filename.is_empty() {
            if desc.shard_filename.starts_with('/')
                || desc.shard_filename.contains('\\')
                || desc.shard_filename.contains('\0')
                || std::path::Path::new(&desc.shard_filename)
                    .components()
                    .any(|c| matches!(c, std::path::Component::ParentDir | std::path::Component::RootDir | std::path::Component::Prefix(_)))
            {
                return Err(IngotError::ContractValidation(format!(
                    "EmbeddingTableDesc `{}` shard_filename `{}` must be a safe relative path",
                    desc.name, desc.shard_filename
                )));
            }
        }
    }
    Ok(())
}

/// Maximum number of ping-pong slab staging allocation IDs supported by `TieredSlabStore`.
pub const MAX_SLAB_STAGING_ALLOCATIONS: usize = 2;

/// Validate that a tiered slab `shard_filename` is a non-empty safe relative path.
pub fn validate_safe_relative_slab_path(slab_name: &str, filename: &str) -> Result<(), IngotError> {
    if filename.is_empty() || filename.trim().is_empty() {
        return Err(IngotError::ContractValidation(format!(
            "tiered_slab `{slab_name}` shard_filename must be non-empty"
        )));
    }
    if filename.starts_with('/') || filename.contains('\\') || filename.contains('\0') {
        return Err(IngotError::ContractValidation(format!(
            "tiered_slab `{slab_name}` shard_filename `{filename}` must be a safe relative path"
        )));
    }
    let rel = Path::new(filename);
    if rel.is_absolute()
        || rel.components().any(|c| {
            matches!(
                c,
                Component::ParentDir | Component::RootDir | Component::Prefix(_)
            )
        })
    {
        return Err(IngotError::ContractValidation(format!(
            "tiered_slab `{slab_name}` shard_filename `{filename}` must be a safe relative path"
        )));
    }
    Ok(())
}

/// Validate orthogonal `tiered_slabs` descriptors and `slab_staging_allocation_ids`.
pub fn validate_tiered_slabs(
    tiered_slabs: &[TieredSlabDesc],
    slab_staging_allocation_ids: &[u32],
    alloc_by_id: &HashMap<u32, &Allocation>,
    initialized_allocs: &HashSet<u32>,
) -> Result<HashSet<u32>, IngotError> {
    if slab_staging_allocation_ids.len() > MAX_SLAB_STAGING_ALLOCATIONS {
        return Err(IngotError::ContractValidation(format!(
            "slab_staging_allocation_ids has {} entries, exceeding ping-pong maximum of {MAX_SLAB_STAGING_ALLOCATIONS}",
            slab_staging_allocation_ids.len()
        )));
    }
    let mut staging_set: HashSet<u32> = HashSet::with_capacity(slab_staging_allocation_ids.len());
    for &sid in slab_staging_allocation_ids {
        if !staging_set.insert(sid) {
            return Err(IngotError::ContractValidation(format!(
                "duplicate slab_staging_allocation_id {sid}"
            )));
        }
        let alloc = alloc_by_id.get(&sid).ok_or_else(|| {
            IngotError::ContractValidation(format!(
                "slab_staging_allocation_id {sid} does not exist in storage allocations"
            ))
        })?;
        if alloc.sizing.is_some() {
            return Err(IngotError::ContractValidation(format!(
                "slab_staging_allocation_id {sid} (`{}`) cannot reference a dynamic allocation",
                alloc.name
            )));
        }
        if initialized_allocs.contains(&sid) {
            return Err(IngotError::ContractValidation(format!(
                "slab_staging_allocation_id {sid} (`{}`) cannot carry static initializers",
                alloc.name
            )));
        }
    }
    if !slab_staging_allocation_ids.is_empty() && tiered_slabs.is_empty() {
        return Err(IngotError::ContractValidation(
            "slab_staging_allocation_ids requires at least one entry in tiered_slabs".to_string(),
        ));
    }

    let page_align = superalloy_flux::PAGE_SIZE_BYTES as u64;
    let mut slab_names: HashSet<&str> = HashSet::with_capacity(tiered_slabs.len());
    let mut layer_indices: HashSet<u32> = HashSet::with_capacity(tiered_slabs.len());
    for (idx, slab) in tiered_slabs.iter().enumerate() {
        if slab.id as usize != idx {
            return Err(IngotError::ContractValidation(format!(
                "tiered_slabs[{idx}].id ({}) must equal positional index {idx}",
                slab.id
            )));
        }
        if slab.name.is_empty() || slab.name.trim().is_empty() {
            return Err(IngotError::ContractValidation(format!(
                "tiered_slabs[{idx}] name must be non-empty"
            )));
        }
        if !slab_names.insert(slab.name.as_str()) {
            return Err(IngotError::ContractValidation(format!(
                "duplicate tiered_slab name `{}`",
                slab.name
            )));
        }
        if !layer_indices.insert(slab.layer_index) {
            return Err(IngotError::ContractValidation(format!(
                "duplicate tiered_slab layer_index {}",
                slab.layer_index
            )));
        }
        if slab.byte_length == 0 {
            return Err(IngotError::ContractValidation(format!(
                "tiered_slab `{}` byte_length must be > 0",
                slab.name
            )));
        }
        if slab.byte_length % page_align != 0 {
            return Err(IngotError::ContractValidation(format!(
                "tiered_slab `{}` byte_length ({}) must be 16 KiB aligned",
                slab.name, slab.byte_length
            )));
        }
        if slab.data_offset % page_align != 0 {
            return Err(IngotError::ContractValidation(format!(
                "tiered_slab `{}` data_offset ({}) must be 16 KiB aligned",
                slab.name, slab.data_offset
            )));
        }
        if slab.data_offset.checked_add(slab.byte_length).is_none() {
            return Err(IngotError::ContractValidation(format!(
                "tiered_slab `{}` data_offset + byte_length overflows u64",
                slab.name
            )));
        }
        validate_safe_relative_slab_path(&slab.name, &slab.shard_filename)?;
        if !slab.shard_sha256.is_empty() && slab.shard_sha256.len() != 32 {
            return Err(IngotError::ContractValidation(format!(
                "tiered_slab `{}` shard_sha256 must be empty or 32 bytes (got {})",
                slab.name,
                slab.shard_sha256.len()
            )));
        }
    }

    Ok(staging_set)
}

#[allow(clippy::too_many_arguments)]
fn validate_graph_contract(
    g: &GraphContract,
    embedding_tables: &[EmbeddingTableDesc],
    resolved_completion_tokens: u64,
    allocs: &HashMap<u32, &Allocation>,
    extra_arg_allocs: &HashSet<u32>,
    tensor_ids: &HashSet<u32>,
    tuning_names: &HashSet<&str>,
    core_param_indices: &HashSet<u32>,
    has_tiered_slabs: bool,
    slab_staging_ids: &HashSet<u32>,
    diffusion_only: bool,
) -> Result<(), IngotError> {
    let embedding_catalog_len = embedding_tables.len();
    let kind = ProgramKind::try_from(g.kind).map_err(|_| {
        IngotError::ContractValidation(format!(
            "graph `{}` has unknown ProgramKind {}",
            g.name, g.kind
        ))
    })?;
    if kind == ProgramKind::Unspecified {
        return Err(IngotError::ContractValidation(format!(
            "graph `{}` cannot use ProgramKind::Unspecified",
            g.name
        )));
    }
    if !kind.is_patch_op() && !g.patch_target.is_empty() {
        return Err(IngotError::ContractValidation(format!(
            "non-patch graph `{}` (kind={kind:?}) must not declare patch_target `{}`",
            g.name, g.patch_target
        )));
    }
    if g.state_rows_per_request == 0 && kind != ProgramKind::Encode && !kind.is_patch_op() {
        return Err(IngotError::ContractValidation(format!(
            "graph `{}` state_rows_per_request must be >= 1",
            g.name
        )));
    }
    // Embedding-table catalog bounds validation.
    for &idx in &g.embedding_tables {
        if (idx as usize) >= embedding_catalog_len {
            return Err(IngotError::ContractValidation(format!(
                "graph `{}` requires an absent embedding-table resource (index {idx}, catalog len {embedding_catalog_len})",
                g.name
            )));
        }
    }
    if kind == ProgramKind::Mixed {
        if g.batch_capacity < 2 || !g.batch_capacity.is_power_of_two() {
            return Err(IngotError::ContractValidation(format!(
                "Mixed graph `{}` requires power-of-two batch_capacity >= 2 (got {})",
                g.name, g.batch_capacity
            )));
        }
        if g.prefill_capacity == 0 || g.prefill_capacity % 64 != 0 {
            return Err(IngotError::ContractValidation(format!(
                "Mixed graph `{}` prefill_capacity ({}) must be a positive multiple of 64",
                g.name, g.prefill_capacity
            )));
        }
    }
    if kind == ProgramKind::Speculative {
        let verify = u64::from(g.verify_tokens.unwrap_or(1));
        if verify == 0 || verify > resolved_completion_tokens {
            return Err(IngotError::ContractValidation(format!(
                "Speculative graph `{}` verify_tokens ({verify}) must be in 1..={resolved_completion_tokens}",
                g.name
            )));
        }
    }
    if kind == ProgramKind::SpeculativeDraft {
        if g.name.strip_suffix("__draft").is_none_or(str::is_empty) {
            return Err(IngotError::ContractValidation(format!(
                "SpeculativeDraft graph `{}` name must end with \"__draft\"",
                g.name
            )));
        }
        if g.batch_capacity == 0 {
            return Err(IngotError::ContractValidation(format!(
                "SpeculativeDraft graph `{}` batch_capacity must be > 0",
                g.name
            )));
        }
        if !g.embedding_tables.is_empty() {
            return Err(IngotError::ContractValidation(format!(
                "SpeculativeDraft graph `{}` must not declare host embedding_tables",
                g.name
            )));
        }
    }
    let mut bound_core_params: HashSet<u32> = HashSet::new();
    let mut draft_tokens_binding_count: usize = 0;
    let mut encode_output_binding_count: usize = 0;
    for inp in &g.inputs {
        if !allocs.contains_key(&inp.allocation_id) {
            return Err(IngotError::ContractValidation(format!(
                "graph `{}` input references unknown allocation id {}",
                g.name, inp.allocation_id
            )));
        }
        let src = ValueSource::try_from(inp.source).unwrap_or(ValueSource::Unspecified);
        let idx = InputIndexing::try_from(inp.indexing).unwrap_or(InputIndexing::Unspecified);
        if src == ValueSource::Unspecified || idx == InputIndexing::Unspecified {
            return Err(IngotError::ContractValidation(format!(
                "graph `{}` input binding has unspecified ValueSource or InputIndexing",
                g.name
            )));
        }
        if src == ValueSource::DraftTokens {
            draft_tokens_binding_count += 1;
        }
        if matches!(src, ValueSource::EmbeddingF32 | ValueSource::ScoreF32) {
            encode_output_binding_count += 1;
        }
        if src == ValueSource::CoreParameter {
            if !core_param_indices.contains(&inp.core_parameter_index) {
                return Err(IngotError::ContractValidation(format!(
                    "graph `{}` CoreParameter binding references undeclared core_parameter_index {}",
                    g.name, inp.core_parameter_index
                )));
            }
            bound_core_params.insert(inp.core_parameter_index);
        }
        if src == ValueSource::TieredSlabSlot {
            if !has_tiered_slabs {
                return Err(IngotError::ContractValidation(format!(
                    "graph `{}` binds ValueSource::TieredSlabSlot without any tiered_slabs",
                    g.name
                )));
            }
            if !slab_staging_ids.contains(&inp.allocation_id) {
                return Err(IngotError::ContractValidation(format!(
                    "graph `{}` ValueSource::TieredSlabSlot allocation {} is not listed in slab_staging_allocation_ids",
                    g.name, inp.allocation_id
                )));
            }
        }
        if matches!(src, ValueSource::EmbeddingRows | ValueSource::EmbeddingScales) {
            if kind == ProgramKind::SpeculativeDraft {
                return Err(IngotError::ContractValidation(format!(
                    "SpeculativeDraft graph `{}` must not bind {:?}",
                    g.name, src
                )));
            }
            let tid = inp.embedding_table_id as usize;
            if tid >= embedding_catalog_len {
                return Err(IngotError::ContractValidation(format!(
                    "graph `{}` {src:?} binding references absent embedding_table_id {} (catalog len {embedding_catalog_len})",
                    g.name, inp.embedding_table_id
                )));
            }
            if src == ValueSource::EmbeddingScales && embedding_tables[tid].scale_row_bytes == 0 {
                return Err(IngotError::ContractValidation(format!(
                    "graph `{}` EmbeddingScales binding references table `{}` (id={}) with scale_row_bytes == 0",
                    g.name, embedding_tables[tid].name, inp.embedding_table_id
                )));
            }
        }
    }
    if kind == ProgramKind::SpeculativeDraft && draft_tokens_binding_count != 1 {
        return Err(IngotError::ContractValidation(format!(
            "SpeculativeDraft graph `{}` must declare exactly one ValueSource::DraftTokens binding (got {draft_tokens_binding_count})",
            g.name
        )));
    }
    if kind == ProgramKind::Encode && encode_output_binding_count == 0 {
        return Err(IngotError::ContractValidation(format!(
            "Encode graph `{}` must bind at least one ValueSource::EmbeddingF32 or ValueSource::ScoreF32 output",
            g.name
        )));
    }
    if !core_param_indices.is_empty()
        && (is_text_forward_program(kind) || (diffusion_only && kind == ProgramKind::DiffusionDenoise))
    {
        let mut missing: Vec<u32> = core_param_indices
            .iter()
            .copied()
            .filter(|idx| !bound_core_params.contains(idx))
            .collect();
        if !missing.is_empty() {
            missing.sort_unstable();
            return Err(IngotError::ContractValidation(format!(
                "graph `{}` (kind={kind:?}) must bind every declared core parameter (missing core_parameter_index: {missing:?})",
                g.name
            )));
        }
    }
    for st in &g.state {
        if !allocs.contains_key(&st.allocation_id) {
            return Err(IngotError::ContractValidation(format!(
                "graph `{}` state access references unknown allocation id {}",
                g.name, st.allocation_id
            )));
        }
        let acc = StateAccessKind::try_from(st.access).unwrap_or(StateAccessKind::Unspecified);
        if acc == StateAccessKind::Unspecified {
            return Err(IngotError::ContractValidation(format!(
                "graph `{}` state access has StateAccessKind::Unspecified",
                g.name
            )));
        }
    }
    for tb in &g.tuned_bindings {
        if !allocs.contains_key(&tb.allocation_id) {
            return Err(IngotError::ContractValidation(format!(
                "graph `{}` tuned binding references unknown allocation {}",
                g.name, tb.allocation_id
            )));
        }
        if !tuning_names.contains(tb.tuning_program.as_str()) {
            return Err(IngotError::ContractValidation(format!(
                "graph `{}` tuned binding references unknown startup tuning program `{}`",
                g.name, tb.tuning_program
            )));
        }
    }
    for arg in &g.arg_bindings {
        if arg.slot > METAL_ARG_TABLE_MAX_SLOT {
            return Err(IngotError::ContractValidation(format!(
                "graph `{}` arg binding slot {} exceeds Metal 4 argument table cap ({METAL_ARG_TABLE_MAX_SLOT})",
                g.name, arg.slot
            )));
        }
        match arg.target {
            Some(ArgBindingTarget::BufferOffset(ao)) => {
                if !allocs.contains_key(&ao.allocation_id)
                    && !extra_arg_allocs.contains(&ao.allocation_id)
                {
                    return Err(IngotError::ContractValidation(format!(
                        "graph `{}` arg slot {} references unknown allocation {}",
                        g.name, arg.slot, ao.allocation_id
                    )));
                }
            }
            Some(ArgBindingTarget::TensorDescId(tid)) => {
                if !tensor_ids.contains(&tid) {
                    return Err(IngotError::ContractValidation(format!(
                        "graph `{}` arg slot {} references unknown TensorDescriptor {}",
                        g.name, arg.slot, tid
                    )));
                }
            }
            None => {
                return Err(IngotError::ContractValidation(format!(
                    "graph `{}` arg slot {} missing target",
                    g.name, arg.slot
                )));
            }
        }
    }
    Ok(())
}

fn expected_visual_output_bytes(
    pixel_format: MediaPixelFormat,
    width: u32,
    height: u32,
    frames: u32,
) -> Result<u64, IngotError> {
    let w = u64::from(width);
    let h = u64::from(height);
    let f = u64::from(frames);
    let pixels = w
        .checked_mul(h)
        .and_then(|v| v.checked_mul(f))
        .ok_or_else(|| {
            IngotError::ContractValidation("MediaBucketSpec visual dimensions overflow".to_string())
        })?;
    match pixel_format {
        MediaPixelFormat::Rgb8 => pixels.checked_mul(3).ok_or_else(|| {
            IngotError::ContractValidation("MediaBucketSpec RGB8 byte size overflow".to_string())
        }),
        MediaPixelFormat::Rgba8 => pixels.checked_mul(4).ok_or_else(|| {
            IngotError::ContractValidation("MediaBucketSpec RGBA8 byte size overflow".to_string())
        }),
        MediaPixelFormat::Nv12 => {
            if width % 2 != 0 || height % 2 != 0 {
                return Err(IngotError::ContractValidation(format!(
                    "MediaPixelFormat::Nv12 requires even width and height (got {width}x{height})"
                )));
            }
            pixels
                .checked_mul(3)
                .map(|v| v / 2)
                .ok_or_else(|| {
                    IngotError::ContractValidation(
                        "MediaBucketSpec NV12 byte size overflow".to_string(),
                    )
                })
        }
        MediaPixelFormat::Unspecified => Err(IngotError::ContractValidation(
            "MediaPixelFormat::Unspecified is forbidden for visual modalities".to_string(),
        )),
    }
}

fn expected_audio_output_bytes(
    audio_format: AudioPcmFormat,
    samples: u64,
    channels: u32,
) -> Result<u64, IngotError> {
    let sample_bytes: u64 = match audio_format {
        AudioPcmFormat::PcmS16le => 2,
        AudioPcmFormat::PcmF32le => 4,
        AudioPcmFormat::Unspecified => {
            return Err(IngotError::ContractValidation(
                "AudioPcmFormat::Unspecified is forbidden for audio modalities".to_string(),
            ));
        }
    };
    samples
        .checked_mul(u64::from(channels))
        .and_then(|v| v.checked_mul(sample_bytes))
        .ok_or_else(|| {
            IngotError::ContractValidation("MediaBucketSpec audio byte size overflow".to_string())
        })
}

fn graph_has_value_source(g: &GraphContract, wanted: ValueSource) -> bool {
    g.inputs
        .iter()
        .any(|inp| ValueSource::try_from(inp.source) == Ok(wanted))
}

fn validate_diffusion_contract(
    serving: &ServingContract,
    diff: &DiffusionContract,
    vision: &VisionCapacity,
    continuation: &ContinuationLayout,
    allocations: &[Allocation],
    alloc_by_id: &HashMap<u32, &Allocation>,
    state_row_allocs: &HashSet<u32>,
) -> Result<(), IngotError> {
    // 1. Modality and pixel/audio format consistency.
    let modality = MediaModality::try_from(diff.modality).map_err(|_| {
        IngotError::ContractValidation(format!(
            "unknown DiffusionContract.modality {}",
            diff.modality
        ))
    })?;
    if modality == MediaModality::Unspecified {
        return Err(IngotError::ContractValidation(
            "DiffusionContract.modality cannot be MediaModality::Unspecified".to_string(),
        ));
    }
    let has_visual = matches!(
        modality,
        MediaModality::Image | MediaModality::Video | MediaModality::AudioVideo
    );
    let has_audio = matches!(modality, MediaModality::Audio | MediaModality::AudioVideo);

    let pixel_format = MediaPixelFormat::try_from(diff.pixel_format).map_err(|_| {
        IngotError::ContractValidation(format!(
            "unknown DiffusionContract.pixel_format {}",
            diff.pixel_format
        ))
    })?;
    let audio_format = AudioPcmFormat::try_from(diff.audio_format).map_err(|_| {
        IngotError::ContractValidation(format!(
            "unknown DiffusionContract.audio_format {}",
            diff.audio_format
        ))
    })?;
    if has_visual && pixel_format == MediaPixelFormat::Unspecified {
        return Err(IngotError::ContractValidation(
            "visual DiffusionContract requires non-Unspecified pixel_format".to_string(),
        ));
    }
    if has_audio && audio_format == AudioPcmFormat::Unspecified {
        return Err(IngotError::ContractValidation(
            "audio DiffusionContract requires non-Unspecified audio_format".to_string(),
        ));
    }

    // 2. IterationBounds invariant: 1 <= min_steps <= default_steps <= max_steps.
    let it = diff.iterations.ok_or_else(|| {
        IngotError::ContractValidation("DiffusionContract missing required IterationBounds".to_string())
    })?;
    if it.min_steps < 1 || it.min_steps > it.default_steps || it.default_steps > it.max_steps {
        return Err(IngotError::ContractValidation(format!(
            "DiffusionContract IterationBounds must satisfy 1 <= min_steps ({}) <= default_steps ({}) <= max_steps ({})",
            it.min_steps, it.default_steps, it.max_steps
        )));
    }

    // 3. Batch output cap & supported output formats.
    if diff.max_batch_outputs == 0 || u64::from(diff.max_batch_outputs) > serving.max_active {
        return Err(IngotError::ContractValidation(format!(
            "DiffusionContract.max_batch_outputs ({}) must be in 1..=max_active ({})",
            diff.max_batch_outputs, serving.max_active
        )));
    }
    if diff.supported_output_formats.is_empty() {
        return Err(IngotError::ContractValidation(
            "DiffusionContract.supported_output_formats must be non-empty".to_string(),
        ));
    }
    let mut format_set: HashSet<&str> = HashSet::with_capacity(diff.supported_output_formats.len());
    for fmt in &diff.supported_output_formats {
        if fmt.is_empty() || fmt.trim() != fmt {
            return Err(IngotError::ContractValidation(format!(
                "DiffusionContract supported_output_format `{fmt}` must be non-empty and trimmed"
            )));
        }
        if !format_set.insert(fmt.as_str()) {
            return Err(IngotError::ContractValidation(format!(
                "duplicate DiffusionContract supported_output_format `{fmt}`"
            )));
        }
    }
    if diff.default_output_format.is_empty()
        || !format_set.contains(diff.default_output_format.as_str())
    {
        return Err(IngotError::ContractValidation(format!(
            "DiffusionContract.default_output_format `{}` must appear in supported_output_formats",
            diff.default_output_format
        )));
    }

    // 4. STATE_ROWS dynamic allocation with explicit maximum > 0.
    if state_row_allocs.is_empty() {
        return Err(IngotError::ContractValidation(
            "diffusion core requires at least one DynamicCapacityGroup::StateRows allocation"
                .to_string(),
        ));
    }
    for alloc in allocations {
        if let Some(sizing) = alloc.sizing {
            if DynamicCapacityGroup::try_from(sizing.group) == Ok(DynamicCapacityGroup::StateRows)
                && sizing.maximum == 0
            {
                return Err(IngotError::ContractValidation(format!(
                    "diffusion StateRows allocation `{}` must declare an explicit maximum > 0",
                    alloc.name
                )));
            }
        }
    }

    // 5. Buckets validation & exact byte-length cross-check.
    if diff.buckets.is_empty() {
        return Err(IngotError::ContractValidation(
            "DiffusionContract.buckets must be non-empty".to_string(),
        ));
    }
    if (diff.default_bucket_index as usize) >= diff.buckets.len() {
        return Err(IngotError::ContractValidation(format!(
            "DiffusionContract.default_bucket_index ({}) out of bounds (len {})",
            diff.default_bucket_index,
            diff.buckets.len()
        )));
    }
    let mut bucket_labels: HashSet<&str> = HashSet::with_capacity(diff.buckets.len());
    for (idx, b) in diff.buckets.iter().enumerate() {
        if b.bucket_index != idx as u32 {
            return Err(IngotError::ContractValidation(format!(
                "MediaBucketSpec[{idx}].bucket_index ({}) must equal positional index {idx}",
                b.bucket_index
            )));
        }
        if b.label.is_empty() {
            return Err(IngotError::ContractValidation(format!(
                "MediaBucketSpec[{idx}] label must be non-empty"
            )));
        }
        if !bucket_labels.insert(b.label.as_str()) {
            return Err(IngotError::ContractValidation(format!(
                "duplicate MediaBucketSpec label `{}`",
                b.label
            )));
        }
        if b.fps_numerator > 0 && b.fps_denominator == 0 {
            return Err(IngotError::ContractValidation(format!(
                "MediaBucketSpec `{}` fps_denominator must be >= 1 when fps_numerator > 0",
                b.label
            )));
        }
        if has_visual {
            if b.width == 0 || b.height == 0 || b.frames == 0 {
                return Err(IngotError::ContractValidation(format!(
                    "visual MediaBucketSpec `{}` requires width > 0, height > 0, frames >= 1",
                    b.label
                )));
            }
            if modality == MediaModality::Image && b.frames != 1 {
                return Err(IngotError::ContractValidation(format!(
                    "MediaModality::Image bucket `{}` requires frames == 1 (got {})",
                    b.label, b.frames
                )));
            }
            let expected = expected_visual_output_bytes(pixel_format, b.width, b.height, b.frames)?;
            if b.visual_output_bytes != expected {
                return Err(IngotError::ContractValidation(format!(
                    "MediaBucketSpec `{}` visual_output_bytes ({}) != expected {expected} for {pixel_format:?} {}x{}x{}",
                    b.label, b.visual_output_bytes, b.width, b.height, b.frames
                )));
            }
        } else if b.visual_output_bytes != 0 {
            return Err(IngotError::ContractValidation(format!(
                "audio-only MediaBucketSpec `{}` must set visual_output_bytes == 0",
                b.label
            )));
        }
        if has_audio {
            if b.audio_sample_rate_hz == 0 || b.audio_channels == 0 || b.audio_samples == 0 {
                return Err(IngotError::ContractValidation(format!(
                    "audio MediaBucketSpec `{}` requires audio_sample_rate_hz, audio_channels, and audio_samples > 0",
                    b.label
                )));
            }
            let expected =
                expected_audio_output_bytes(audio_format, b.audio_samples, b.audio_channels)?;
            if b.audio_output_bytes != expected {
                return Err(IngotError::ContractValidation(format!(
                    "MediaBucketSpec `{}` audio_output_bytes ({}) != expected {expected}",
                    b.label, b.audio_output_bytes
                )));
            }
        } else if b.audio_output_bytes != 0 {
            return Err(IngotError::ContractValidation(format!(
                "silent MediaBucketSpec `{}` must set audio_output_bytes == 0",
                b.label
            )));
        }
        if b.required_state_row_bytes > continuation.row_bytes {
            return Err(IngotError::ContractValidation(format!(
                "MediaBucketSpec `{}` required_state_row_bytes ({}) exceeds ContinuationLayout.row_bytes ({})",
                b.label, b.required_state_row_bytes, continuation.row_bytes
            )));
        }
    }

    // 6. Edit / reference-media VISION -> IMAGE_FEATURE_SLOT -> DIFFUSION_ENCODE contract.
    let uses_ref_media = diff.supports_edits || diff.max_reference_media > 0;
    if uses_ref_media {
        let min_refs = u64::from(diff.max_reference_media.max(1));
        if !vision.is_vision_enabled() {
            return Err(IngotError::ContractValidation(
                "diffusion core with edits or reference media requires VisionCapacity with max_images > 0"
                    .to_string(),
            ));
        }
        if vision.max_images < min_refs {
            return Err(IngotError::ContractValidation(format!(
                "VisionCapacity.max_images ({}) must be >= max_reference_media ({min_refs})",
                vision.max_images
            )));
        }
        let min_feature_slots = serving.max_active.saturating_mul(min_refs);
        if vision.feature_slots < min_feature_slots {
            return Err(IngotError::ContractValidation(format!(
                "VisionCapacity.feature_slots ({}) must be >= max_active * max_reference_media ({min_feature_slots})",
                vision.feature_slots
            )));
        }
        let has_vision_graph = serving
            .graphs
            .iter()
            .any(|g| ProgramKind::try_from(g.kind) == Ok(ProgramKind::Vision));
        if !has_vision_graph {
            return Err(IngotError::ContractValidation(
                "diffusion core with edits or reference media requires at least one ProgramKind::Vision graph"
                    .to_string(),
            ));
        }
    }

    // 7. Per-graph diffusion binding rules & bucket triad coverage.
    let num_buckets = diff.buckets.len();
    let mut encode_cov = vec![false; num_buckets];
    let mut denoise_cov = vec![false; num_buckets];
    let mut decode_cov = vec![false; num_buckets];

    for g in &serving.graphs {
        let kind = ProgramKind::try_from(g.kind).unwrap_or(ProgramKind::Unspecified);
        let is_diff_graph = matches!(
            kind,
            ProgramKind::DiffusionEncode
                | ProgramKind::DiffusionDenoise
                | ProgramKind::DiffusionDecode
        );
        if let Some(b_idx) = g.media_bucket_index {
            if !is_diff_graph {
                return Err(IngotError::ContractValidation(format!(
                    "non-diffusion graph `{}` cannot set media_bucket_index",
                    g.name
                )));
            }
            if (b_idx as usize) >= num_buckets {
                return Err(IngotError::ContractValidation(format!(
                    "graph `{}` media_bucket_index ({b_idx}) out of bounds (buckets len {num_buckets})",
                    g.name
                )));
            }
        }
        if !is_diff_graph {
            continue;
        }

        let is_dynamic_bucket = g.media_bucket_index.is_none();
        if is_dynamic_bucket {
            if !graph_has_value_source(g, ValueSource::DiffusionBucketIndex)
                || !graph_has_value_source(g, ValueSource::DiffusionDims)
            {
                return Err(IngotError::ContractValidation(format!(
                    "dynamic-bucket diffusion graph `{}` (media_bucket_index=None) must bind both DiffusionBucketIndex and DiffusionDims",
                    g.name
                )));
            }
        }

        let covered_buckets: Vec<usize> = match g.media_bucket_index {
            Some(b_idx) => vec![b_idx as usize],
            None => (0..num_buckets).collect(),
        };

        match kind {
            ProgramKind::DiffusionEncode => {
                if graph_has_value_source(g, ValueSource::ImageTensor) {
                    return Err(IngotError::ContractValidation(format!(
                        "DiffusionEncode graph `{}` must not bind ValueSource::ImageTensor directly (use ProgramKind::Vision -> ValueSource::ImageFeatureSlot -> DiffusionEncode)",
                        g.name
                    )));
                }
                if !graph_has_value_source(g, ValueSource::DiffusionSeed) {
                    return Err(IngotError::ContractValidation(format!(
                        "DiffusionEncode graph `{}` must bind ValueSource::DiffusionSeed",
                        g.name
                    )));
                }
                if diff.requires_text_encoder
                    && (!graph_has_value_source(g, ValueSource::PromptToken)
                        || !graph_has_value_source(g, ValueSource::QueryLength))
                {
                    return Err(IngotError::ContractValidation(format!(
                        "DiffusionEncode graph `{}` requires PromptToken and QueryLength bindings when requires_text_encoder == true",
                        g.name
                    )));
                }
                if diff.supports_negative_prompt
                    && (!graph_has_value_source(g, ValueSource::NegativePromptToken)
                        || !graph_has_value_source(g, ValueSource::NegativeQueryLength))
                {
                    return Err(IngotError::ContractValidation(format!(
                        "DiffusionEncode graph `{}` requires NegativePromptToken and NegativeQueryLength bindings when supports_negative_prompt == true",
                        g.name
                    )));
                }
                if uses_ref_media {
                    if !graph_has_value_source(g, ValueSource::ImageFeatureSlot) {
                        return Err(IngotError::ContractValidation(format!(
                            "DiffusionEncode graph `{}` must bind ValueSource::ImageFeatureSlot when edits or reference media are enabled",
                            g.name
                        )));
                    }
                    if diff.max_reference_media > 1
                        && !graph_has_value_source(g, ValueSource::ReferenceMediaMeta)
                    {
                        return Err(IngotError::ContractValidation(format!(
                            "DiffusionEncode graph `{}` must bind ValueSource::ReferenceMediaMeta when max_reference_media > 1",
                            g.name
                        )));
                    }
                }
                for &b in &covered_buckets {
                    encode_cov[b] = true;
                }
            }
            ProgramKind::DiffusionDenoise => {
                if !graph_has_value_source(g, ValueSource::DiffusionStepIndex)
                    || !graph_has_value_source(g, ValueSource::DiffusionStepCount)
                {
                    return Err(IngotError::ContractValidation(format!(
                        "DiffusionDenoise graph `{}` must bind both DiffusionStepIndex and DiffusionStepCount",
                        g.name
                    )));
                }
                for &b in &covered_buckets {
                    denoise_cov[b] = true;
                }
            }
            ProgramKind::DiffusionDecode => {
                if has_visual {
                    let max_vis = covered_buckets
                        .iter()
                        .map(|&b| diff.buckets[b].visual_output_bytes)
                        .max()
                        .unwrap_or(0);
                    let required = max_vis.checked_mul(g.batch_capacity).ok_or_else(|| {
                        IngotError::ContractValidation(format!(
                            "DiffusionDecode graph `{}` visual output byte size overflow",
                            g.name
                        ))
                    })?;
                    let binding = g
                        .inputs
                        .iter()
                        .find(|inp| {
                            ValueSource::try_from(inp.source) == Ok(ValueSource::MediaOutputBytes)
                        })
                        .ok_or_else(|| {
                            IngotError::ContractValidation(format!(
                                "DiffusionDecode graph `{}` must bind ValueSource::MediaOutputBytes",
                                g.name
                            ))
                        })?;
                    validate_static_output_binding(
                        &g.name,
                        "MediaOutputBytes",
                        binding,
                        required,
                        alloc_by_id,
                    )?;
                }
                if has_audio {
                    let max_aud = covered_buckets
                        .iter()
                        .map(|&b| diff.buckets[b].audio_output_bytes)
                        .max()
                        .unwrap_or(0);
                    let required = max_aud.checked_mul(g.batch_capacity).ok_or_else(|| {
                        IngotError::ContractValidation(format!(
                            "DiffusionDecode graph `{}` audio output byte size overflow",
                            g.name
                        ))
                    })?;
                    let binding = g
                        .inputs
                        .iter()
                        .find(|inp| {
                            ValueSource::try_from(inp.source) == Ok(ValueSource::AudioOutputBytes)
                        })
                        .ok_or_else(|| {
                            IngotError::ContractValidation(format!(
                                "DiffusionDecode graph `{}` must bind ValueSource::AudioOutputBytes",
                                g.name
                            ))
                        })?;
                    validate_static_output_binding(
                        &g.name,
                        "AudioOutputBytes",
                        binding,
                        required,
                        alloc_by_id,
                    )?;
                }
                for &b in &covered_buckets {
                    decode_cov[b] = true;
                }
            }
            _ => unreachable!(),
        }
    }

    for (idx, b) in diff.buckets.iter().enumerate() {
        if !encode_cov[idx] {
            return Err(IngotError::ContractValidation(format!(
                "MediaBucketSpec[{idx}] `{}` has no covering ProgramKind::DiffusionEncode graph",
                b.label
            )));
        }
        if !denoise_cov[idx] {
            return Err(IngotError::ContractValidation(format!(
                "MediaBucketSpec[{idx}] `{}` has no covering ProgramKind::DiffusionDenoise graph",
                b.label
            )));
        }
        if !decode_cov[idx] {
            return Err(IngotError::ContractValidation(format!(
                "MediaBucketSpec[{idx}] `{}` has no covering ProgramKind::DiffusionDecode graph",
                b.label
            )));
        }
    }

    Ok(())
}

fn validate_static_output_binding(
    graph_name: &str,
    label: &str,
    binding: &crate::proto::ValueBinding,
    required_bytes: u64,
    alloc_by_id: &HashMap<u32, &Allocation>,
) -> Result<(), IngotError> {
    let alloc = alloc_by_id[&binding.allocation_id];
    if alloc.sizing.is_some() {
        return Err(IngotError::ContractValidation(format!(
            "DiffusionDecode graph `{graph_name}` {label} binding cannot target dynamic allocation `{}`",
            alloc.name
        )));
    }
    if StorageClass::try_from(alloc.storage_class) != Ok(StorageClass::RetainedStorage) {
        return Err(IngotError::ContractValidation(format!(
            "DiffusionDecode graph `{graph_name}` {label} binding must target StorageClass::RetainedStorage allocation `{}`",
            alloc.name
        )));
    }
    if alloc.alignment < STATE_ALIGNMENT_BYTES {
        return Err(IngotError::ContractValidation(format!(
            "DiffusionDecode graph `{graph_name}` {label} allocation `{}` alignment ({}) must be >= {STATE_ALIGNMENT_BYTES}",
            alloc.name, alloc.alignment
        )));
    }
    let avail = alloc.nbytes.checked_sub(binding.byte_offset).ok_or_else(|| {
        IngotError::ContractValidation(format!(
            "DiffusionDecode graph `{graph_name}` {label} byte_offset ({}) exceeds allocation `{}` nbytes ({})",
            binding.byte_offset, alloc.name, alloc.nbytes
        ))
    })?;
    if avail < required_bytes {
        return Err(IngotError::ContractValidation(format!(
            "DiffusionDecode graph `{graph_name}` {label} allocation `{}` available bytes ({avail}) < required ({required_bytes})",
            alloc.name
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::proto::SamplingRanges;

    fn sample_defaults(temp: f32) -> DefaultSamplingParameters {
        DefaultSamplingParameters {
            seed: None,
            temperature: temp,
            top_k: 40,
            top_p: 0.9,
            min_p: 0.0,
            repetition_penalty: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            ranges: Some(SamplingRanges {
                temperature: Some(SamplingFloatRange {
                    min: Some(0.01),
                    max: Some(2.0),
                }),
                top_k: Some(SamplingIntRange {
                    min: Some(0),
                    max: Some(128),
                }),
                top_p: None,
                min_p: None,
                repetition_penalty: None,
                presence_penalty: None,
                frequency_penalty: None,
            }),
        }
    }

    #[test]
    fn hardware_identity_accepts_legacy_and_structured_and_rejects_incompatible() {
        let legacy = validate_hardware_identity("apple10").expect("legacy apple10");
        assert_eq!(legacy.family, "apple10");
        assert!(legacy.chip.is_none());
        assert!(legacy.os_build.is_none());
        assert!(legacy.requires_apple10_nax());

        let legacy_m4 = validate_hardware_identity("apple10-metal4").expect("apple10-metal4");
        assert_eq!(legacy_m4.family, "apple10");
        assert!(legacy_m4.requires_apple10_nax());

        let structured =
            validate_hardware_identity("apple10:m5-pro:25D2128").expect("structured apple10");
        assert_eq!(structured.family, "apple10");
        assert_eq!(structured.chip.as_deref(), Some("m5-pro"));
        assert_eq!(structured.os_build.as_deref(), Some("25D2128"));
        assert!(structured.requires_apple10_nax());

        let smelt_default =
            validate_hardware_identity("apple10:m5-pro:27.2.1").expect("smelt default apple10");
        assert_eq!(smelt_default.family, "apple10");
        assert_eq!(smelt_default.chip.as_deref(), Some("m5-pro"));
        assert_eq!(smelt_default.os_build.as_deref(), Some("27.2.1"));
        assert!(smelt_default.requires_apple10_nax());

        for bad in [
            "",
            "   ",
            "cuda",
            "rocm:mi300x:rocm6",
            "apple9",
            "apple9:m4-max:24D100",
            "apple10::25D2128",
            "apple10:m5-pro:",
            "apple10:m5-pro",
            "apple10:m5-pro:25D2128:extra",
            "Apple M5 Pro|Mac17,9|apple10|27.2.1|MTLLanguageVersion4_1",
        ] {
            assert!(
                validate_hardware_identity(bad).is_err(),
                "expected hardware_identity `{bad}` to be rejected"
            );
        }
    }

    #[test]
    fn sampling_contract_requires_positive_temp_and_request_clamps_zero() {
        // Core contracts strictly enforce temperature > 0.0 (preventing greedy collapse).
        let mut greedy_default = sample_defaults(0.0);
        greedy_default.ranges.as_mut().unwrap().temperature = Some(SamplingFloatRange {
            min: Some(0.0),
            max: Some(2.0),
        });
        assert!(validate_sampling_defaults(&greedy_default).is_err());

        // Caller requesting finite temperature == 0.0 clamps into the core's inclusive min (> 0.0),
        // or falls back to default (> 0.0) when no range is declared.
        let base = sample_defaults(0.7);
        let resolved = base
            .try_resolve_request(Some(0.0), None, None, None, None, None, None)
            .expect("temperature == 0.0 must clamp cleanly");
        assert_eq!(resolved.temperature, 0.01);

        let mut rangeless = sample_defaults(0.7);
        rangeless.ranges = None;
        let resolved_rangeless = rangeless
            .try_resolve_request(Some(0.0), None, None, None, None, None, None)
            .expect("temperature == 0.0 must fall back to fixed default");
        assert_eq!(resolved_rangeless.temperature, 0.7);

        // Negative, NaN, and Inf are strictly rejected.
        for bad in [-0.1_f32, -1.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(
                base.try_resolve_request(Some(bad), None, None, None, None, None, None)
                    .is_err(),
                "temperature={bad} must be rejected"
            );
            let mut invalid_def = sample_defaults(bad);
            invalid_def.ranges = None;
            assert!(
                validate_sampling_defaults(&invalid_def).is_err(),
                "default temperature={bad} must be rejected"
            );
        }
    }

    fn minimal_split_spec_contract(
        batch_capacity: u64,
        verify_tokens: u32,
        draft_alloc_bytes: u64,
        draft_byte_offset: u64,
    ) -> PreparedContract {
        use crate::proto::{PagePlane, StateRegion, ValueBinding};

        let serving = ServingContract {
            model_id: "split-spec-test".to_string(),
            identity: "split-spec-test-v1".to_string(),
            execution_abi: 6,
            model_contract_version: 3,
            payload_format_version: 2,
            vocab: Some(VocabContract {
                vocabulary: 1024,
                input_vocabulary: 1024,
                eos_token_ids: vec![2],
                rejected_tokens: vec![],
            }),
            sampling_defaults: Some(sample_defaults(0.7)),
            vision: Some(VisionCapacity::text_only()),
            frontend: None,
            cache_geometry: Some(CacheGeometry {
                page_tokens: 64,
                planes: vec![PagePlane {
                    name: "kv".to_string(),
                    unit_bytes: 1024,
                }],
                row_plane_name: "state".to_string(),
                row_bytes: 256,
            }),
            continuation: Some(ContinuationLayout {
                row_bytes: 256,
                regions: vec![StateRegion {
                    name: "r0".to_string(),
                    offset_bytes: 0,
                    size_bytes: 256,
                }],
                state_rows_per_request: 1,
            }),
            max_active: 4,
            max_sequence_tokens: 4096,
            prefill_chunk_size: 256,
            page_tokens: 64,
            completion_token_capacity: 8,
            reserve_bytes: None,
            embedding_tables: vec![EmbeddingTableDesc {
                id: 0,
                name: "emb0".to_string(),
                rows: 1024,
                embedding_width: 64,
                scale_block: 32,
                row_bytes: 128,
                scale_row_bytes: 16,
                ngram_max_order: 1,
                hash_multipliers: vec![],
                head_vocab_sizes: vec![],
                head_offsets: vec![],
                canonical_map_asset: String::new(),
                shard_filename: "emb0.ple".to_string(),
                shard_sha256: vec![],
            }],
            graphs: vec![
                GraphContract {
                    name: "decode_b1".to_string(),
                    kind: ProgramKind::Decode as i32,
                    batch_capacity: 1,
                    token_capacity: 1,
                    prefill_capacity: 0,
                    draft_tokens: None,
                    verify_tokens: None,
                    packed_token_capacity: 1,
                    state_rows_per_request: 1,
                    inputs: vec![],
                    state: vec![],
                    draft_cursor: None,
                    embedding_tables: vec![],
                    tuned_bindings: vec![],
                    arg_bindings: vec![],
                    media_bucket_index: None,
                    patch_target: String::new(),
                },
                GraphContract {
                    name: "spec_b1_d3".to_string(),
                    kind: ProgramKind::Speculative as i32,
                    batch_capacity,
                    token_capacity: u64::from(verify_tokens),
                    prefill_capacity: 0,
                    draft_tokens: Some(verify_tokens.saturating_sub(1)),
                    verify_tokens: Some(verify_tokens),
                    packed_token_capacity: batch_capacity * u64::from(verify_tokens),
                    state_rows_per_request: 1,
                    inputs: vec![ValueBinding {
                        allocation_id: 2,
                        byte_offset: 0,
                        source: ValueSource::EmbeddingRows as i32,
                        indexing: InputIndexing::PackedToken as i32,
                        value_offset: 0,
                        padding: 0,
                        core_parameter_index: 0,
                        embedding_table_id: 0,
                    }],
                    state: vec![],
                    draft_cursor: None,
                    embedding_tables: vec![0],
                    tuned_bindings: vec![],
                    arg_bindings: vec![],
                    media_bucket_index: None,
                    patch_target: String::new(),
                },
                GraphContract {
                    name: "spec_b1_d3__draft".to_string(),
                    kind: ProgramKind::SpeculativeDraft as i32,
                    batch_capacity,
                    token_capacity: u64::from(verify_tokens.saturating_sub(1)),
                    prefill_capacity: 0,
                    draft_tokens: Some(verify_tokens.saturating_sub(1)),
                    verify_tokens: None,
                    packed_token_capacity: batch_capacity * u64::from(verify_tokens.saturating_sub(1)),
                    state_rows_per_request: 1,
                    inputs: vec![ValueBinding {
                        allocation_id: 1,
                        byte_offset: draft_byte_offset,
                        source: ValueSource::DraftTokens as i32,
                        indexing: InputIndexing::SubmissionRow as i32,
                        value_offset: 0,
                        padding: 0,
                        core_parameter_index: 0,
                        embedding_table_id: 0,
                    }],
                    state: vec![],
                    draft_cursor: None,
                    embedding_tables: vec![],
                    tuned_bindings: vec![],
                    arg_bindings: vec![],
                    media_bucket_index: None,
                    patch_target: String::new(),
                },
            ],
            startup_tuning: vec![],
            tensors: vec![],
            core_parameters: vec![],
            speculative: None,
            diffusion: None,
            adapter: None,
            adapter_base_spans: Vec::new(),
            tiered_slabs: vec![],
            slab_staging_allocation_ids: vec![],
        };
        let allocations = vec![
            Allocation {
                id: 1,
                name: "abi.draft_tokens".to_string(),
                storage_class: StorageClass::RetainedStorage as i32,
                nbytes: draft_alloc_bytes,
                alignment: 256,
                sizing: None,
                relocations: vec![],
            },
            Allocation {
                id: 2,
                name: "abi.emb_rows".to_string(),
                storage_class: StorageClass::RetainedStorage as i32,
                nbytes: 4096,
                alignment: 256,
                sizing: None,
                relocations: vec![],
            },
        ];
        PreparedContract::new(serving, allocations, vec![])
    }

    #[test]
    fn speculative_draft_pair_and_draft_tokens_validation() {
        use crate::proto::ValueBinding;

        // 1. Valid b=1, verify_tokens=4 (draft_k=3 => 12 B) passes, including EmbeddingRows on Speculative.
        let valid_b1 = minimal_split_spec_contract(1, 4, 256, 0);
        valid_b1.validate().expect("valid b=1 split-spec contract");

        // 2. Valid b=4, verify_tokens=4 (draft_k=3 => 48 B) with exact tail offset passes.
        let valid_b4 = minimal_split_spec_contract(4, 4, 64, 16);
        valid_b4.validate().expect("valid b=4 split-spec contract with offset");

        // 3. Name not ending with "__draft" rejected.
        let mut bad_suffix = minimal_split_spec_contract(1, 4, 256, 0);
        bad_suffix.serving.graphs[2].name = "spec_b1_d3_draft".to_string();
        assert!(bad_suffix.validate().is_err());

        // 4. Missing base Speculative graph rejected.
        let mut missing_base = minimal_split_spec_contract(1, 4, 256, 0);
        missing_base.serving.graphs[2].name = "nonexistent__draft".to_string();
        assert!(missing_base.validate().is_err());

        // 5. Base graph with non-Speculative kind (Decode) rejected.
        let mut decode_base = minimal_split_spec_contract(1, 4, 256, 0);
        decode_base.serving.graphs[2].name = "decode_b1__draft".to_string();
        assert!(decode_base.validate().is_err());

        // 6. Mismatched batch_capacity rejected.
        let mut bad_batch = minimal_split_spec_contract(1, 4, 256, 0);
        bad_batch.serving.graphs[2].batch_capacity = 2;
        assert!(bad_batch.validate().is_err());

        // 7. EmbeddingRows or EmbeddingScales on SpeculativeDraft rejected.
        for src in [ValueSource::EmbeddingRows, ValueSource::EmbeddingScales] {
            let mut emb_on_draft = minimal_split_spec_contract(1, 4, 256, 0);
            emb_on_draft.serving.graphs[2].inputs.push(ValueBinding {
                allocation_id: 2,
                byte_offset: 0,
                source: src as i32,
                indexing: InputIndexing::PackedToken as i32,
                value_offset: 0,
                padding: 0,
                core_parameter_index: 0,
                embedding_table_id: 0,
            });
            assert!(
                emb_on_draft.validate().is_err(),
                "{src:?} must be rejected on SpeculativeDraft"
            );
        }

        // 8. Missing DraftTokens binding rejected.
        let mut missing_dt = minimal_split_spec_contract(1, 4, 256, 0);
        missing_dt.serving.graphs[2].inputs.clear();
        assert!(missing_dt.validate().is_err());

        // 9. Duplicate DraftTokens binding rejected.
        let mut dup_dt = minimal_split_spec_contract(1, 4, 256, 0);
        let extra = dup_dt.serving.graphs[2].inputs[0];
        dup_dt.serving.graphs[2].inputs.push(extra);
        assert!(dup_dt.validate().is_err());

        // 10. Undersized DraftTokens allocation (b=4, K=3 => needs 48 B, only 44 B available) rejected.
        let undersized = minimal_split_spec_contract(4, 4, 44, 0);
        assert!(undersized.validate().is_err());

        // 11. Offset leaving fewer than required bytes (64 - 20 = 44 < 48) rejected.
        let undersized_off = minimal_split_spec_contract(4, 4, 64, 20);
        assert!(undersized_off.validate().is_err());
    }

    #[test]
    fn vision_auxiliary_program_validates_without_frame_sync_or_core_params() {
        use crate::proto::{PagePlane, StateRegion, ValueBinding};

        let serving = ServingContract {
            model_id: "vision-aux-test".to_string(),
            identity: "vision-aux-test-v1".to_string(),
            execution_abi: 6,
            model_contract_version: 3,
            payload_format_version: 2,
            vocab: Some(VocabContract {
                vocabulary: 1024,
                input_vocabulary: 1024,
                eos_token_ids: vec![2],
                rejected_tokens: vec![],
            }),
            sampling_defaults: Some(sample_defaults(0.7)),
            vision: Some(VisionCapacity {
                feature_slots: 16,
                features_per_request: 16,
                max_images: 1,
                patches_per_feature: 4,
                patch_capacities: vec![4, 16, 64],
                patch_size: 16,
                image_token_id: 10,
                image_newline_token_id: 12,
                image_end_token_id: 13,
            }),
            frontend: Some(FrontendContract {
                tools: None,
                reasoning: None,
                image_preprocessor: Some(ImagePreprocessorKind::PatchMerge as i32),
                image_layout: Some(ImageLayoutKind::MergedSpatial2x2 as i32),
                position_dimensions: 2,
                assistant_marker: String::new(),
                message_end_markers: vec![],
                supported_reasoning_efforts: vec![],
                default_reasoning_effort: String::new(),
            }),
            cache_geometry: Some(CacheGeometry {
                page_tokens: 64,
                planes: vec![PagePlane {
                    name: "kv".to_string(),
                    unit_bytes: 1024,
                }],
                row_plane_name: "state".to_string(),
                row_bytes: 256,
            }),
            continuation: Some(ContinuationLayout {
                row_bytes: 256,
                regions: vec![StateRegion {
                    name: "r0".to_string(),
                    offset_bytes: 0,
                    size_bytes: 256,
                }],
                state_rows_per_request: 1,
            }),
            max_active: 4,
            max_sequence_tokens: 4096,
            prefill_chunk_size: 256,
            page_tokens: 64,
            completion_token_capacity: 8,
            reserve_bytes: None,
            embedding_tables: vec![],
            graphs: vec![
                GraphContract {
                    name: "vision_encode".to_string(),
                    kind: ProgramKind::Vision as i32,
                    batch_capacity: 1,
                    token_capacity: 64,
                    prefill_capacity: 0,
                    draft_tokens: None,
                    verify_tokens: None,
                    packed_token_capacity: 64,
                    state_rows_per_request: 1,
                    inputs: vec![
                        ValueBinding {
                            allocation_id: 1,
                            byte_offset: 0,
                            source: ValueSource::ImageTensor as i32,
                            indexing: InputIndexing::Scalar as i32,
                            value_offset: 0,
                            padding: 0,
                            core_parameter_index: 0,
                            embedding_table_id: 0,
                        },
                        ValueBinding {
                            allocation_id: 2,
                            byte_offset: 0,
                            source: ValueSource::RequestSlot as i32,
                            indexing: InputIndexing::SubmissionRow as i32,
                            value_offset: 0,
                            padding: 0,
                            core_parameter_index: 0,
                            embedding_table_id: 0,
                        },
                        ValueBinding {
                            allocation_id: 3,
                            byte_offset: 0,
                            source: ValueSource::QueryLength as i32,
                            indexing: InputIndexing::SubmissionRow as i32,
                            value_offset: 0,
                            padding: 0,
                            core_parameter_index: 0,
                            embedding_table_id: 0,
                        },
                    ],
                    state: vec![],
                    draft_cursor: None,
                    embedding_tables: vec![],
                    tuned_bindings: vec![],
                    arg_bindings: vec![],
                    media_bucket_index: None,
                    patch_target: String::new(),
                },
                GraphContract {
                    name: "decode_b1".to_string(),
                    kind: ProgramKind::Decode as i32,
                    batch_capacity: 1,
                    token_capacity: 1,
                    prefill_capacity: 0,
                    draft_tokens: None,
                    verify_tokens: None,
                    packed_token_capacity: 1,
                    state_rows_per_request: 1,
                    inputs: vec![ValueBinding {
                        allocation_id: 4,
                        byte_offset: 0,
                        source: ValueSource::CoreParameter as i32,
                        indexing: InputIndexing::SubmissionRow as i32,
                        value_offset: 0,
                        padding: 0,
                        core_parameter_index: 0,
                        embedding_table_id: 0,
                    }],
                    state: vec![],
                    draft_cursor: None,
                    embedding_tables: vec![],
                    tuned_bindings: vec![],
                    arg_bindings: vec![],
                    media_bucket_index: None,
                    patch_target: String::new(),
                },
            ],
            startup_tuning: vec![],
            tensors: vec![],
            core_parameters: vec![CoreParameterSpec {
                name: "steer_scale".to_string(),
                parameter_index: 0,
                default_value: 0.0,
                min_value: -1.0,
                max_value: 1.0,
                affects_prefix_cache: false,
            }],
            speculative: None,
            diffusion: None,
            adapter: None,
            adapter_base_spans: Vec::new(),
            tiered_slabs: vec![],
            slab_staging_allocation_ids: vec![],
        };
        let allocations = vec![
            Allocation {
                id: 1,
                name: "abi.image_tensor".to_string(),
                storage_class: StorageClass::RetainedStorage as i32,
                nbytes: 65_536,
                alignment: 256,
                sizing: None,
                relocations: vec![],
            },
            Allocation {
                id: 2,
                name: "abi.request_slots".to_string(),
                storage_class: StorageClass::RetainedStorage as i32,
                nbytes: 256,
                alignment: 256,
                sizing: None,
                relocations: vec![],
            },
            Allocation {
                id: 3,
                name: "abi.query_lengths".to_string(),
                storage_class: StorageClass::RetainedStorage as i32,
                nbytes: 256,
                alignment: 256,
                sizing: None,
                relocations: vec![],
            },
            Allocation {
                id: 4,
                name: "abi.core_param0".to_string(),
                storage_class: StorageClass::RetainedStorage as i32,
                nbytes: 256,
                alignment: 256,
                sizing: None,
                relocations: vec![],
            },
        ];

        assert!(!is_text_forward_program(ProgramKind::Vision));
        let contract = PreparedContract::new(serving.clone(), allocations.clone(), vec![]);
        contract
            .validate()
            .expect("ProgramKind::Vision auxiliary graph must validate cleanly");

        // Verify ValueSource::VisionGridThw (47) binds cleanly on ProgramKind::Vision.
        let mut with_grid = serving.clone();
        with_grid.graphs[0].inputs.push(ValueBinding {
            allocation_id: 2,
            byte_offset: 0,
            source: ValueSource::VisionGridThw as i32,
            indexing: InputIndexing::Scalar as i32,
            value_offset: 0,
            padding: 0,
            core_parameter_index: 0,
            embedding_table_id: 0,
        });
        PreparedContract::new(with_grid, allocations.clone(), vec![])
            .validate()
            .expect("ValueSource::VisionGridThw must validate cleanly");

        // Verify VisionCapacity.patch_size validation: 0 (default 14), 8, 16, 64 allowed; 7 and 65 rejected.
        for ok_ps in [0u32, 8, 14, 16, 64] {
            let mut s = serving.clone();
            s.vision.as_mut().unwrap().patch_size = ok_ps;
            PreparedContract::new(s, allocations.clone(), vec![])
                .validate()
                .expect("valid patch_size must pass");
        }
        for bad_ps in [1u32, 7, 65, 128] {
            let mut s = serving.clone();
            s.vision.as_mut().unwrap().patch_size = bad_ps;
            assert!(
                PreparedContract::new(s, allocations.clone(), vec![])
                    .validate()
                    .is_err(),
                "patch_size={bad_ps} must be rejected"
            );
        }

        // Text-only VisionCapacity with non-zero patch_size / image_token_id / image_newline_token_id rejected.
        for mutate in [
            |v: &mut VisionCapacity| v.patch_size = 16,
            |v: &mut VisionCapacity| v.image_token_id = 10,
            |v: &mut VisionCapacity| v.image_newline_token_id = 12,
            |v: &mut VisionCapacity| v.image_end_token_id = 13,
        ] {
            let mut v = VisionCapacity::text_only();
            mutate(&mut v);
            assert!(validate_vision_capacity(&v).is_err());
        }

        // Vision-enabled VisionCapacity with image_end_token_id != 0 requires
        // image_newline_token_id != 0 and patches_per_feature == 4.
        let mut no_newline = serving.vision.clone().unwrap();
        no_newline.image_end_token_id = 13;
        no_newline.image_newline_token_id = 0;
        assert!(
            validate_vision_capacity(&no_newline).is_err(),
            "image_end_token_id=13 with image_newline_token_id=0 must be rejected"
        );

        let mut bad_ppf = serving.vision.clone().unwrap();
        bad_ppf.image_end_token_id = 13;
        bad_ppf.image_newline_token_id = 12;
        bad_ppf.patches_per_feature = 2;
        assert!(
            validate_vision_capacity(&bad_ppf).is_err(),
            "image_end_token_id=13 with patches_per_feature=2 must be rejected"
        );
    }

    fn legacy_frontend() -> FrontendContract {
        FrontendContract {
            tools: None,
            reasoning: None,
            image_preprocessor: None,
            image_layout: None,
            position_dimensions: 1,
            assistant_marker: String::new(),
            message_end_markers: vec![],
            supported_reasoning_efforts: vec![],
            default_reasoning_effort: String::new(),
        }
    }

    #[test]
    fn reasoning_effort_vocabulary_validates_resolves_and_roundtrips() {
        use prost::Message;

        // Protocol enum/tag numbers pinned by runtime_core.proto.
        assert_eq!(ProgramKind::Encode as i32, 16);
        assert_eq!(ValueSource::SharedPrefixLength as i32, 48);
        assert_eq!(ValueSource::EmbeddingF32 as i32, 49);
        assert_eq!(ValueSource::ScoreF32 as i32, 50);

        // Legacy wire payload (only tag 5 position_dimensions = 1) decodes with empty fields.
        let legacy_bytes = [0x28u8, 0x01];
        let decoded_legacy = FrontendContract::decode(&legacy_bytes[..]).expect("decode legacy");
        assert!(decoded_legacy.supported_reasoning_efforts.is_empty());
        assert!(decoded_legacy.default_reasoning_effort.is_empty());
        validate_frontend_contract(&decoded_legacy, false).expect("legacy frontend valid");
        assert_eq!(decoded_legacy.resolve_reasoning_effort(None), Ok(None));
        assert_eq!(
            decoded_legacy.resolve_reasoning_effort(Some("high")),
            Ok(Some("high".to_string()))
        );

        // Legacy frontend on an existing autoregressive contract still validates identically.
        let mut legacy_contract = minimal_split_spec_contract(1, 4, 256, 0);
        legacy_contract.serving.frontend = Some(legacy_frontend());
        legacy_contract
            .validate()
            .expect("legacy frontend must keep validating treating efforts as empty");

        // Declared vocabulary validates and resolves defaults plus explicit requests.
        let mut fc = legacy_frontend();
        fc.supported_reasoning_efforts = ["minimal", "low", "medium", "high", "max"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        fc.default_reasoning_effort = "medium".to_string();
        validate_frontend_contract(&fc, false).expect("valid reasoning effort vocabulary");
        assert_eq!(
            fc.resolve_reasoning_effort(None),
            Ok(Some("medium".to_string()))
        );
        assert_eq!(
            fc.resolve_reasoning_effort(Some("high")),
            Ok(Some("high".to_string()))
        );
        assert_eq!(
            fc.resolve_reasoning_effort(Some(" high ")),
            Ok(Some("high".to_string()))
        );
        assert!(fc.resolve_reasoning_effort(Some("extreme")).is_err());
        assert!(fc.resolve_reasoning_effort(Some("HIGH")).is_err());

        // Protobuf round-trip preserves both new tags.
        let encoded = fc.encode_to_vec();
        let decoded = FrontendContract::decode(encoded.as_slice()).expect("decode frontend");
        assert_eq!(decoded, fc);
        assert_eq!(decoded.supported_reasoning_efforts.len(), 5);
        assert_eq!(decoded.default_reasoning_effort, "medium");

        // Declared vocabulary also validates through a full encode-only ServingContract.
        let mut s = minimal_encode_only_contract();
        s.frontend = Some(fc.clone());
        PreparedContract::new(s, encode_allocations(), vec![])
            .validate()
            .expect("encode-only serving contract with reasoning vocabulary must pass");

        // Non-empty supported list with no default resolves None -> None.
        let mut no_default = legacy_frontend();
        no_default.supported_reasoning_efforts = vec!["low".to_string()];
        validate_frontend_contract(&no_default, false).expect("valid without default");
        assert_eq!(no_default.resolve_reasoning_effort(None), Ok(None));

        // Default must be a member of the supported list.
        let mut bad_default = fc.clone();
        bad_default.default_reasoning_effort = "extreme".to_string();
        assert!(validate_frontend_contract(&bad_default, false).is_err());
        assert!(bad_default.resolve_reasoning_effort(None).is_err());

        // Default cannot be declared without a supported list.
        let mut default_only = legacy_frontend();
        default_only.default_reasoning_effort = "medium".to_string();
        assert!(validate_frontend_contract(&default_only, false).is_err());

        // Invalid entries: duplicates, empty, uppercase, untrimmed, non-ASCII.
        for bad_entries in [
            vec!["low".to_string(), "low".to_string()],
            vec!["low".to_string(), String::new()],
            vec!["Low".to_string()],
            vec![" low".to_string()],
            vec!["low ".to_string()],
            vec!["low effort".to_string()],
            vec!["lowé".to_string()],
        ] {
            let mut bad = legacy_frontend();
            bad.supported_reasoning_efforts = bad_entries;
            assert!(
                validate_frontend_contract(&bad, false).is_err(),
                "expected invalid reasoning effort vocabulary to be rejected"
            );
        }
    }

    fn encode_binding(allocation_id: u32, source: ValueSource) -> crate::proto::ValueBinding {
        crate::proto::ValueBinding {
            allocation_id,
            byte_offset: 0,
            source: source as i32,
            indexing: InputIndexing::Scalar as i32,
            value_offset: 0,
            padding: 0,
            core_parameter_index: 0,
            embedding_table_id: 0,
        }
    }

    fn encode_allocations() -> Vec<Allocation> {
        vec![
            Allocation {
                id: 1,
                name: "encode.embedding_f32".to_string(),
                storage_class: StorageClass::RetainedStorage as i32,
                nbytes: 4096,
                alignment: 256,
                sizing: None,
                relocations: vec![],
            },
            Allocation {
                id: 2,
                name: "encode.score_f32".to_string(),
                storage_class: StorageClass::RetainedStorage as i32,
                nbytes: 4096,
                alignment: 256,
                sizing: None,
                relocations: vec![],
            },
            Allocation {
                id: 3,
                name: "encode.shared_prefix_length".to_string(),
                storage_class: StorageClass::RetainedStorage as i32,
                nbytes: 256,
                alignment: 256,
                sizing: None,
                relocations: vec![],
            },
        ]
    }

    fn minimal_encode_only_contract() -> ServingContract {
        ServingContract {
            model_id: "encode-only-test".to_string(),
            identity: "encode-only-test-v1".to_string(),
            execution_abi: 6,
            model_contract_version: 3,
            payload_format_version: 2,
            vocab: None,
            sampling_defaults: None,
            vision: Some(VisionCapacity::text_only()),
            frontend: None,
            cache_geometry: Some(CacheGeometry {
                page_tokens: 0,
                planes: vec![],
                row_plane_name: String::new(),
                row_bytes: 0,
            }),
            continuation: Some(ContinuationLayout {
                row_bytes: 0,
                regions: vec![],
                state_rows_per_request: 0,
            }),
            max_active: 4,
            max_sequence_tokens: 4096,
            prefill_chunk_size: 0,
            page_tokens: 0,
            completion_token_capacity: 0,
            reserve_bytes: None,
            embedding_tables: vec![],
            graphs: vec![GraphContract {
                name: "encode_b1".to_string(),
                kind: ProgramKind::Encode as i32,
                batch_capacity: 1,
                token_capacity: 1,
                prefill_capacity: 0,
                draft_tokens: None,
                verify_tokens: None,
                packed_token_capacity: 1,
                state_rows_per_request: 0,
                inputs: vec![
                    encode_binding(1, ValueSource::EmbeddingF32),
                    encode_binding(2, ValueSource::ScoreF32),
                    encode_binding(3, ValueSource::SharedPrefixLength),
                ],
                state: vec![],
                draft_cursor: None,
                embedding_tables: vec![],
                tuned_bindings: vec![],
                arg_bindings: vec![],
                media_bucket_index: None,
                patch_target: String::new(),
            }],
            startup_tuning: vec![],
            tensors: vec![],
            core_parameters: vec![],
            speculative: None,
            diffusion: None,
            adapter: None,
            adapter_base_spans: Vec::new(),
            tiered_slabs: vec![],
            slab_staging_allocation_ids: vec![],
        }
    }

    #[test]
    fn encode_only_contract_validates_and_requires_output_bindings() {
        use prost::Message;

        let base = minimal_encode_only_contract();
        assert!(base.is_encode_only());
        PreparedContract::new(base.clone(), encode_allocations(), vec![])
            .validate()
            .expect("encode-only contract with stateless zero KV/state must validate");

        // Protobuf round-trip preserves ProgramKind::Encode and new ValueSources.
        let encoded = base.encode_to_vec();
        let decoded = ServingContract::decode(encoded.as_slice()).expect("decode encode contract");
        assert!(decoded.is_encode_only());
        assert_eq!(decoded.graphs[0].kind, ProgramKind::Encode as i32);
        assert_eq!(decoded.graphs[0].inputs[0].source, 49);
        assert_eq!(decoded.graphs[0].inputs[1].source, 50);
        assert_eq!(decoded.graphs[0].inputs[2].source, 48);

        // Optional SharedPrefixLength may be dropped, but at least one EmbeddingF32/ScoreF32 is required.
        let mut only_embedding = base.clone();
        only_embedding.graphs[0].inputs =
            vec![encode_binding(1, ValueSource::EmbeddingF32)];
        PreparedContract::new(only_embedding, encode_allocations(), vec![])
            .validate()
            .expect("EmbeddingF32-only encode program must pass");

        let mut only_score = base.clone();
        only_score.graphs[0].inputs = vec![encode_binding(2, ValueSource::ScoreF32)];
        PreparedContract::new(only_score, encode_allocations(), vec![])
            .validate()
            .expect("ScoreF32-only encode program must pass");

        let mut only_prefix = base.clone();
        only_prefix.graphs[0].inputs =
            vec![encode_binding(3, ValueSource::SharedPrefixLength)];
        assert!(
            PreparedContract::new(only_prefix, encode_allocations(), vec![])
                .validate()
                .is_err(),
            "Encode program without EmbeddingF32/ScoreF32 output must be rejected"
        );

        let mut no_inputs = base.clone();
        no_inputs.graphs[0].inputs.clear();
        assert!(
            PreparedContract::new(no_inputs, encode_allocations(), vec![])
                .validate()
                .is_err(),
            "Encode program with no inputs must be rejected"
        );

        // Mixing Decode makes the contract autoregressive and restores strict KV/sampling rules.
        let mut with_decode = base.clone();
        with_decode.graphs.push(GraphContract {
            name: "decode_b1".to_string(),
            kind: ProgramKind::Decode as i32,
            batch_capacity: 1,
            token_capacity: 1,
            prefill_capacity: 0,
            draft_tokens: None,
            verify_tokens: None,
            packed_token_capacity: 1,
            state_rows_per_request: 1,
            inputs: vec![],
            state: vec![],
            draft_cursor: None,
            embedding_tables: vec![],
            tuned_bindings: vec![],
            arg_bindings: vec![],
            media_bucket_index: None,
            patch_target: String::new(),
        });
        assert!(!with_decode.is_encode_only());
        assert!(
            PreparedContract::new(with_decode, encode_allocations(), vec![])
                .validate()
                .is_err(),
            "mixed encode+decode contract must enforce autoregressive invariants"
        );

        // Empty graph list is not encode-only.
        let mut empty_graphs = base;
        empty_graphs.graphs.clear();
        assert!(!empty_graphs.is_encode_only());
    }

    fn minimal_base_for_adapter_commitment() -> PreparedContract {
        use crate::proto::{PayloadRole, PayloadSlice, PayloadUse, TypedRelocation};

        let mut serving = minimal_encode_only_contract();
        serving.identity = "base-target-model-v1".to_string();
        let mut allocs = encode_allocations();
        allocs.push(Allocation {
            id: 10,
            name: "weights.layer0".to_string(),
            storage_class: StorageClass::PersistentWeights as i32,
            nbytes: 16_384,
            alignment: 16_384,
            sizing: None,
            relocations: vec![TypedRelocation {
                offset: 8_192,
                target_allocation_id: 1,
                target_offset: 0,
                kind: RelocationKind::GpuAddress64 as i32,
            }],
        });
        let inits = vec![
            Initializer {
                allocation_id: 10,
                destination_offset: 0,
                source: Some(PayloadUse {
                    slice: Some(PayloadSlice {
                        payload_id: vec![0xAA; 32],
                        offset: 0,
                        nbytes: 4_096,
                    }),
                    role: PayloadRole::Weights as i32,
                }),
            },
            Initializer {
                allocation_id: 10,
                destination_offset: 4_096,
                source: Some(PayloadUse {
                    slice: Some(PayloadSlice {
                        payload_id: vec![0xBB; 32],
                        offset: 256,
                        nbytes: 4_096,
                    }),
                    role: PayloadRole::Weights as i32,
                }),
            },
        ];
        let prepared = PreparedContract::new(serving, allocs, inits);
        prepared.validate().expect("base contract valid");
        prepared
    }

    fn minimal_adapter_contract(base_commitment: [u8; 32]) -> PreparedContract {
        use crate::proto::{
            AdapterBaseSpan, AdapterInfo, AllocationOffset, ArgBinding, ValueBinding,
        };

        let serving = ServingContract {
            model_id: "org/test-adapter".to_string(),
            identity: "test-adapter-v1".to_string(),
            execution_abi: 6,
            model_contract_version: 3,
            payload_format_version: 2,
            vocab: None,
            sampling_defaults: None,
            vision: Some(VisionCapacity::text_only()),
            frontend: None,
            cache_geometry: Some(CacheGeometry {
                page_tokens: 0,
                planes: vec![],
                row_plane_name: String::new(),
                row_bytes: 0,
            }),
            continuation: Some(ContinuationLayout {
                row_bytes: 0,
                regions: vec![],
                state_rows_per_request: 0,
            }),
            max_active: 1,
            max_sequence_tokens: 1,
            prefill_chunk_size: 0,
            page_tokens: 0,
            completion_token_capacity: 0,
            reserve_bytes: None,
            embedding_tables: vec![],
            graphs: vec![
                GraphContract {
                    name: "patch_begin_t0".to_string(),
                    kind: ProgramKind::PatchBegin as i32,
                    batch_capacity: 1,
                    token_capacity: 0,
                    prefill_capacity: 0,
                    draft_tokens: None,
                    verify_tokens: None,
                    packed_token_capacity: 0,
                    state_rows_per_request: 0,
                    inputs: vec![],
                    state: vec![],
                    draft_cursor: None,
                    embedding_tables: vec![],
                    tuned_bindings: vec![],
                    arg_bindings: vec![
                        ArgBinding {
                            slot: 0,
                            target: Some(ArgBindingTarget::BufferOffset(AllocationOffset {
                                allocation_id: 10, // base weight allocation
                                byte_offset: 0,
                            })),
                        },
                        ArgBinding {
                            slot: 1,
                            target: Some(ArgBindingTarget::BufferOffset(AllocationOffset {
                                allocation_id: 900, // shared staging allocation
                                byte_offset: 0,
                            })),
                        },
                    ],
                    media_bucket_index: None,
                    patch_target: "layer0.qkv".to_string(),
                },
                GraphContract {
                    name: "patch_acc_t0".to_string(),
                    kind: ProgramKind::PatchAccumulate as i32,
                    batch_capacity: 1,
                    token_capacity: 0,
                    prefill_capacity: 0,
                    draft_tokens: None,
                    verify_tokens: None,
                    packed_token_capacity: 0,
                    state_rows_per_request: 0,
                    inputs: vec![ValueBinding {
                        allocation_id: 102,
                        byte_offset: 0,
                        source: ValueSource::AdapterScale as i32,
                        indexing: InputIndexing::Scalar as i32,
                        value_offset: 0,
                        padding: 0,
                        core_parameter_index: 0,
                        embedding_table_id: 0,
                    }],
                    state: vec![],
                    draft_cursor: None,
                    embedding_tables: vec![],
                    tuned_bindings: vec![],
                    arg_bindings: vec![
                        ArgBinding {
                            slot: 0,
                            target: Some(ArgBindingTarget::BufferOffset(AllocationOffset {
                                allocation_id: 900,
                                byte_offset: 0,
                            })),
                        },
                        ArgBinding {
                            slot: 1,
                            target: Some(ArgBindingTarget::BufferOffset(AllocationOffset {
                                allocation_id: 101,
                                byte_offset: 0,
                            })),
                        },
                        ArgBinding {
                            slot: 2,
                            target: Some(ArgBindingTarget::BufferOffset(AllocationOffset {
                                allocation_id: 102,
                                byte_offset: 0,
                            })),
                        },
                    ],
                    media_bucket_index: None,
                    patch_target: "layer0.qkv".to_string(),
                },
                GraphContract {
                    name: "patch_commit_t0".to_string(),
                    kind: ProgramKind::PatchCommit as i32,
                    batch_capacity: 1,
                    token_capacity: 0,
                    prefill_capacity: 0,
                    draft_tokens: None,
                    verify_tokens: None,
                    packed_token_capacity: 0,
                    state_rows_per_request: 0,
                    inputs: vec![],
                    state: vec![],
                    draft_cursor: None,
                    embedding_tables: vec![],
                    tuned_bindings: vec![],
                    arg_bindings: vec![
                        ArgBinding {
                            slot: 0,
                            target: Some(ArgBindingTarget::BufferOffset(AllocationOffset {
                                allocation_id: 900,
                                byte_offset: 0,
                            })),
                        },
                        ArgBinding {
                            slot: 1,
                            target: Some(ArgBindingTarget::BufferOffset(AllocationOffset {
                                allocation_id: 10,
                                byte_offset: 0,
                            })),
                        },
                    ],
                    media_bucket_index: None,
                    patch_target: "layer0.qkv".to_string(),
                },
            ],
            startup_tuning: vec![],
            tensors: vec![],
            core_parameters: vec![],
            speculative: None,
            diffusion: None,
            adapter: Some(AdapterInfo {
                base_model_identity: "base-target-model-v1".to_string(),
                adapter_name: "style-alpha".to_string(),
                source_base_core_id: vec![0x42; 32],
                default_scale: 0.75,
                staging_allocation_id: 900,
                staging_nbytes: 8_192,
            }),
            adapter_base_spans: vec![AdapterBaseSpan {
                base_allocation_id: 10,
                byte_offset: 0,
                byte_length: 8_192,
                base_payload_sha256: base_commitment.to_vec(),
            }],
            tiered_slabs: vec![],
            slab_staging_allocation_ids: vec![],
        };

        let allocations = vec![
            Allocation {
                id: 101,
                name: "adapter.delta".to_string(),
                storage_class: StorageClass::PersistentWeights as i32,
                nbytes: 16_384,
                alignment: 16_384,
                sizing: None,
                relocations: vec![],
            },
            Allocation {
                id: 102,
                name: "adapter.scale_uniform".to_string(),
                storage_class: StorageClass::RetainedStorage as i32,
                nbytes: 256,
                alignment: 256,
                sizing: None,
                relocations: vec![],
            },
        ];

        PreparedContract::new(serving, allocations, vec![])
    }

    #[test]
    fn adapter_core_proto_roundtrip_validation_and_commitment_relocation_guard() {
        use crate::proto::TypedRelocation;
        use prost::Message;

        // Enum tag invariants (cleanly contiguous on main after #63 Diffusion Contract v4).
        assert_eq!(ProgramKind::PatchBegin as i32, 20);
        assert_eq!(ProgramKind::PatchAccumulate as i32, 21);
        assert_eq!(ProgramKind::PatchCommit as i32, 22);
        assert_eq!(ValueSource::AdapterScale as i32, 62);
        assert!(ProgramKind::PatchBegin.is_patch_op());
        assert!(ProgramKind::PatchAccumulate.is_patch_op());
        assert!(ProgramKind::PatchCommit.is_patch_op());
        assert!(!ProgramKind::Decode.is_patch_op());
        assert!(!ProgramKind::DiffusionDenoise.is_patch_op());

        // Zero-I/O metadata commitment on [0, 8192) (strictly before relocation at [8192, 8200)).
        let base = minimal_base_for_adapter_commitment();
        let digest = compute_base_span_metadata_commitment(&base, 10, 0, 8_192)
            .expect("commitment strictly before relocation must succeed");
        // Deterministic across repeated calls and distinct for sub-span.
        assert_eq!(
            digest,
            compute_base_span_metadata_commitment(&base, 10, 0, 8_192).unwrap()
        );
        let sub_digest = compute_base_span_metadata_commitment(&base, 10, 0, 4_096).unwrap();
        assert_ne!(digest, sub_digest);
        // Span strictly after relocation [8200, 16384) also succeeds.
        compute_base_span_metadata_commitment(&base, 10, 8_200, 8_184)
            .expect("commitment strictly after relocation must succeed");

        // Relocation-overlap safety guard: ANY overlap with [8192, 8200) must be rejected!
        for (off, len) in [
            (0u64, 8_193u64),    // overlaps first byte of relocation
            (8_192, 8),          // exact relocation slot
            (8_199, 16),         // overlaps last byte of relocation
            (4_096, 8_192),      // straddles relocation
            (0, 16_384),         // full allocation containing relocation
        ] {
            let err = compute_base_span_metadata_commitment(&base, 10, off, len)
                .expect_err("span overlapping relocation must be rejected");
            assert!(
                err.to_string().contains("relocation"),
                "expected relocation error for [{off}, {}), got: {err}",
                off + len
            );
        }

        // Bounds & zero-length checks.
        assert!(compute_base_span_metadata_commitment(&base, 10, 0, 0).is_err());
        assert!(compute_base_span_metadata_commitment(&base, 10, 8_200, 8_185).is_err());
        assert!(compute_base_span_metadata_commitment(&base, 999, 0, 64).is_err());

        // Non-PersistentWeights allocation (e.g. RetainedStorage) MUST be rejected.
        let mut retained_base = base.clone();
        retained_base
            .allocations
            .iter_mut()
            .find(|a| a.id == 10)
            .unwrap()
            .storage_class = StorageClass::RetainedStorage as i32;
        let err = compute_base_span_metadata_commitment(&retained_base, 10, 0, 4_096)
            .expect_err("RetainedStorage base span must fail closed");
        assert!(
            err.to_string().contains("PersistentWeights"),
            "expected PersistentWeights error, got: {err}"
        );

        // Valid adapter contract validates & round-trips through protobuf cleanly.
        let adapter = minimal_adapter_contract(digest);
        assert!(adapter.serving.is_adapter_core());
        adapter.validate().expect("valid adapter contract");

        // Local allocation colliding with base_allocation_id or staging_allocation_id MUST fail closed.
        let mut colliding_base = adapter.clone();
        colliding_base.allocations.push(Allocation {
            id: 10,
            name: "adapter.bad_base_collision".to_string(),
            storage_class: StorageClass::PersistentWeights as i32,
            nbytes: 4_096,
            alignment: 16_384,
            sizing: None,
            relocations: vec![],
        });
        assert!(colliding_base.validate().is_err());

        let mut colliding_staging = adapter.clone();
        let stg_id = colliding_staging.serving.adapter.as_ref().unwrap().staging_allocation_id;
        colliding_staging.allocations.push(Allocation {
            id: stg_id,
            name: "adapter.bad_staging_collision".to_string(),
            storage_class: StorageClass::Transient as i32,
            nbytes: 4_096,
            alignment: 16_384,
            sizing: None,
            relocations: vec![],
        });
        assert!(colliding_staging.validate().is_err());

        // Adapter core declaring TensorDescriptors MUST fail closed up front.
        let mut with_tensors = adapter.clone();
        with_tensors.serving.tensors.push(TensorDescriptor {
            id: 1,
            name: "adapter.bad_tensor".to_string(),
            dtype: TensorDType::Fp32 as i32,
            rank: 2,
            dimensions: vec![64, 64],
            strides: vec![1, 64],
            data_allocation_id: 101,
            data_byte_offset: 0,
            scale_plane: None,
        });
        let err = with_tensors
            .validate()
            .expect_err("adapter core with tensors must fail closed");
        assert!(
            err.to_string().contains("TensorDescriptors"),
            "expected TensorDescriptors error, got: {err}"
        );

        // Adapter core declaring local alloc.relocations MUST fail closed up front.
        let mut with_relocs = adapter.clone();
        with_relocs.allocations[0].relocations.push(TypedRelocation {
            offset: 0,
            target_allocation_id: 102,
            target_offset: 0,
            kind: RelocationKind::GpuAddress64 as i32,
        });
        let err = with_relocs
            .validate()
            .expect_err("adapter core with local relocations must fail closed");
        assert!(
            err.to_string().contains("relocations"),
            "expected relocations error, got: {err}"
        );

        let encoded = adapter.serving.encode_to_vec();
        let decoded = ServingContract::decode(encoded.as_slice()).expect("decode adapter contract");
        assert_eq!(decoded, adapter.serving);
        assert!(decoded.is_adapter_core());
        assert_eq!(decoded.graphs[0].patch_target, "layer0.qkv");
        assert_eq!(
            decoded.adapter.as_ref().unwrap().adapter_name,
            "style-alpha"
        );
        assert_eq!(decoded.adapter_base_spans.len(), 1);

        // Negative validation tests on adapter cores.
        let mut empty_base_id = adapter.clone();
        empty_base_id.serving.adapter.as_mut().unwrap().base_model_identity.clear();
        assert!(empty_base_id.validate().is_err());

        let mut empty_name = adapter.clone();
        empty_name.serving.adapter.as_mut().unwrap().adapter_name.clear();
        assert!(empty_name.validate().is_err());

        let mut nan_scale = adapter.clone();
        nan_scale.serving.adapter.as_mut().unwrap().default_scale = f32::NAN;
        assert!(nan_scale.validate().is_err());

        let mut empty_spans = adapter.clone();
        empty_spans.serving.adapter_base_spans.clear();
        assert!(empty_spans.validate().is_err());

        let mut bad_sha = adapter.clone();
        bad_sha.serving.adapter_base_spans[0].base_payload_sha256 = vec![0u8; 16];
        assert!(bad_sha.validate().is_err());

        let mut overlap_spans = adapter.clone();
        let mut dup = overlap_spans.serving.adapter_base_spans[0].clone();
        dup.byte_offset = 4_096;
        dup.byte_length = 4_096;
        overlap_spans.serving.adapter_base_spans.push(dup);
        assert!(overlap_spans.validate().is_err());

        let mut non_patch_graph = adapter.clone();
        non_patch_graph.serving.graphs[0].kind = ProgramKind::Decode as i32;
        assert!(non_patch_graph.validate().is_err());

        // Commit-only, Begin-only, Accumulate-only, and misordered Begin/Commit must fail.
        let mut commit_only = adapter.clone();
        commit_only.serving.graphs.retain(|g| g.kind == ProgramKind::PatchCommit as i32);
        assert!(commit_only.validate().is_err());

        let mut begin_only = adapter.clone();
        begin_only.serving.graphs.retain(|g| g.kind == ProgramKind::PatchBegin as i32);
        assert!(begin_only.validate().is_err());

        let mut acc_only = adapter.clone();
        acc_only.serving.graphs.retain(|g| g.kind == ProgramKind::PatchAccumulate as i32);
        assert!(acc_only.validate().is_err());

        let mut wrong_order = adapter.clone();
        wrong_order.serving.graphs.reverse();
        assert!(wrong_order.validate().is_err());

        // Adapter core declaring DiffusionContract must fail closed.
        let (diff_sample, _) = minimal_diffusion_contract();
        let mut with_diffusion = adapter.clone();
        with_diffusion.serving.model_contract_version = 4;
        with_diffusion.serving.diffusion = diff_sample.diffusion;
        assert!(with_diffusion.validate().is_err());

        // Non-adapter core rejecting adapter_base_spans and patch graphs.
        let mut non_adapter_spans = minimal_encode_only_contract();
        non_adapter_spans.adapter_base_spans = adapter.serving.adapter_base_spans.clone();
        assert!(PreparedContract::new(non_adapter_spans, encode_allocations(), vec![])
            .validate()
            .is_err());

        let mut non_adapter_patch = minimal_encode_only_contract();
        non_adapter_patch.graphs[0].kind = ProgramKind::PatchAccumulate as i32;
        assert!(PreparedContract::new(non_adapter_patch, encode_allocations(), vec![])
            .validate()
            .is_err());
    }

    fn diffusion_binding(alloc_id: u32, src: ValueSource) -> crate::proto::ValueBinding {
        crate::proto::ValueBinding {
            allocation_id: alloc_id,
            byte_offset: 0,
            source: src as i32,
            indexing: InputIndexing::Scalar as i32,
            value_offset: 0,
            padding: 0,
            core_parameter_index: 0,
            embedding_table_id: 0,
        }
    }

    fn minimal_diffusion_allocations(visual_bytes: u64) -> Vec<Allocation> {
        use crate::proto::DynamicSizing;
        vec![
            Allocation {
                id: 1,
                name: "state.rows".to_string(),
                storage_class: StorageClass::RetainedStorage as i32,
                nbytes: 0,
                alignment: 256,
                sizing: Some(DynamicSizing {
                    group: DynamicCapacityGroup::StateRows as i32,
                    unit_bytes: 4096,
                    maximum: 8,
                }),
                relocations: vec![],
            },
            Allocation {
                id: 2,
                name: "abi.scalars".to_string(),
                storage_class: StorageClass::RetainedStorage as i32,
                nbytes: 4096,
                alignment: 256,
                sizing: None,
                relocations: vec![],
            },
            Allocation {
                id: 3,
                name: "abi.media_out".to_string(),
                storage_class: StorageClass::RetainedStorage as i32,
                nbytes: visual_bytes.max(256),
                alignment: 256,
                sizing: None,
                relocations: vec![],
            },
            Allocation {
                id: 4,
                name: "abi.image_tensor".to_string(),
                storage_class: StorageClass::RetainedStorage as i32,
                nbytes: 65536,
                alignment: 256,
                sizing: None,
                relocations: vec![],
            },
        ]
    }

    fn minimal_diffusion_contract() -> (ServingContract, Vec<Allocation>) {
        use crate::proto::{IterationBounds, MediaBucketSpec, StateRegion};
        let w = 64u32;
        let h = 64u32;
        let vis_bytes = u64::from(w) * u64::from(h) * 3;
        let serving = ServingContract {
            model_id: "diff-image-test".to_string(),
            identity: "diff-image-test-v1".to_string(),
            execution_abi: 6,
            model_contract_version: 4,
            payload_format_version: 2,
            vocab: Some(VocabContract {
                vocabulary: 1024,
                input_vocabulary: 1024,
                eos_token_ids: vec![2],
                rejected_tokens: vec![],
            }),
            sampling_defaults: None,
            vision: Some(VisionCapacity::text_only()),
            frontend: None,
            cache_geometry: Some(CacheGeometry {
                page_tokens: 0,
                planes: vec![],
                row_plane_name: "state.rows".to_string(),
                row_bytes: 4096,
            }),
            continuation: Some(ContinuationLayout {
                row_bytes: 4096,
                regions: vec![StateRegion {
                    name: "latent".to_string(),
                    offset_bytes: 0,
                    size_bytes: 4096,
                }],
                state_rows_per_request: 1,
            }),
            max_active: 2,
            max_sequence_tokens: 512,
            prefill_chunk_size: 512,
            page_tokens: 0,
            completion_token_capacity: 0,
            reserve_bytes: None,
            embedding_tables: vec![],
            graphs: vec![
                GraphContract {
                    name: "diff_encode_64".to_string(),
                    kind: ProgramKind::DiffusionEncode as i32,
                    batch_capacity: 1,
                    token_capacity: 512,
                    prefill_capacity: 512,
                    draft_tokens: None,
                    verify_tokens: None,
                    packed_token_capacity: 512,
                    state_rows_per_request: 1,
                    inputs: vec![
                        diffusion_binding(2, ValueSource::DiffusionSeed),
                        diffusion_binding(2, ValueSource::PromptToken),
                        diffusion_binding(2, ValueSource::QueryLength),
                    ],
                    state: vec![],
                    draft_cursor: None,
                    embedding_tables: vec![],
                    tuned_bindings: vec![],
                    arg_bindings: vec![],
                    media_bucket_index: Some(0),
                    patch_target: String::new(),
                },
                GraphContract {
                    name: "diff_denoise_64".to_string(),
                    kind: ProgramKind::DiffusionDenoise as i32,
                    batch_capacity: 1,
                    token_capacity: 64,
                    prefill_capacity: 0,
                    draft_tokens: None,
                    verify_tokens: None,
                    packed_token_capacity: 64,
                    state_rows_per_request: 1,
                    inputs: vec![
                        diffusion_binding(2, ValueSource::DiffusionStepIndex),
                        diffusion_binding(2, ValueSource::DiffusionStepCount),
                        diffusion_binding(2, ValueSource::CoreParameter),
                    ],
                    state: vec![],
                    draft_cursor: None,
                    embedding_tables: vec![],
                    tuned_bindings: vec![],
                    arg_bindings: vec![],
                    media_bucket_index: Some(0),
                    patch_target: String::new(),
                },
                GraphContract {
                    name: "diff_decode_64".to_string(),
                    kind: ProgramKind::DiffusionDecode as i32,
                    batch_capacity: 1,
                    token_capacity: 64,
                    prefill_capacity: 0,
                    draft_tokens: None,
                    verify_tokens: None,
                    packed_token_capacity: 64,
                    state_rows_per_request: 1,
                    inputs: vec![diffusion_binding(3, ValueSource::MediaOutputBytes)],
                    state: vec![],
                    draft_cursor: None,
                    embedding_tables: vec![],
                    tuned_bindings: vec![],
                    arg_bindings: vec![],
                    media_bucket_index: Some(0),
                    patch_target: String::new(),
                },
            ],
            startup_tuning: vec![],
            tensors: vec![],
            core_parameters: vec![CoreParameterSpec {
                name: "guidance_scale".to_string(),
                default_value: 3.5,
                min_value: 1.0,
                max_value: 10.0,
                affects_prefix_cache: false,
                parameter_index: 0,
            }],
            speculative: None,
            diffusion: Some(DiffusionContract {
                modality: MediaModality::Image as i32,
                iterations: Some(IterationBounds {
                    min_steps: 1,
                    default_steps: 8,
                    max_steps: 32,
                }),
                pixel_format: MediaPixelFormat::Rgb8 as i32,
                audio_format: AudioPcmFormat::Unspecified as i32,
                default_bucket_index: 0,
                buckets: vec![MediaBucketSpec {
                    bucket_index: 0,
                    label: "64x64".to_string(),
                    width: w,
                    height: h,
                    frames: 1,
                    fps_numerator: 0,
                    fps_denominator: 0,
                    audio_sample_rate_hz: 0,
                    audio_channels: 0,
                    audio_samples: 0,
                    visual_output_bytes: vis_bytes,
                    audio_output_bytes: 0,
                    required_state_row_bytes: 4096,
                }],
                max_batch_outputs: 2,
                supports_edits: false,
                supports_mask: false,
                supports_negative_prompt: false,
                max_reference_media: 0,
                max_reference_media_bytes: 0,
                requires_text_encoder: true,
                supported_output_formats: vec!["png".to_string(), "jpeg".to_string(), "webp".to_string()],
                default_output_format: "png".to_string(),
            }),
            adapter: None,
            adapter_base_spans: Vec::new(),
            tiered_slabs: vec![],
            slab_staging_allocation_ids: vec![],
        };
        (serving, minimal_diffusion_allocations(vis_bytes))
    }

    #[test]
    fn diffusion_v4_pure_image_contract_validates_and_roundtrips() {
        use prost::Message;

        assert_eq!(ProgramKind::DiffusionEncode as i32, 17);
        assert_eq!(ProgramKind::DiffusionDenoise as i32, 18);
        assert_eq!(ProgramKind::DiffusionDecode as i32, 19);
        assert_eq!(TensorDType::Uint8 as i32, 13);
        assert_eq!(TensorDType::Int16 as i32, 14);
        assert_eq!(ValueSource::DiffusionStepIndex as i32, 51);
        assert_eq!(ValueSource::NegativeQueryLength as i32, 61);

        let (serving, allocs) = minimal_diffusion_contract();
        assert!(serving.has_diffusion());
        assert!(serving.is_diffusion_only());
        assert!(!serving.is_omni());
        assert!(serving.supports_image_generation());
        assert!(!serving.supports_image_editing());
        PreparedContract::new(serving.clone(), allocs.clone(), vec![])
            .validate()
            .expect("valid v4 pure diffusion contract must pass (note: DiffusionDecode does not bind CoreParameter)");

        let wire = serving.encode_to_vec();
        let decoded = ServingContract::decode(wire.as_slice()).expect("decode v4 diffusion contract");
        assert_eq!(decoded, serving);
        assert_eq!(decoded.graphs[0].media_bucket_index, Some(0));
    }

    #[test]
    fn diffusion_v4_image_edit_and_omni_contracts_validate() {
        use crate::proto::PagePlane;

        // 1. Image editing contract: VISION -> IMAGE_FEATURE_SLOT -> DIFFUSION_ENCODE.
        let (mut edit, allocs) = minimal_diffusion_contract();
        edit.vision = Some(VisionCapacity {
            feature_slots: 4, // >= max_active(2) * max_reference_media(2)
            features_per_request: 2,
            max_images: 2,
            patches_per_feature: 4,
            patch_capacities: vec![16, 64],
            patch_size: 16,
            image_token_id: 10,
            image_newline_token_id: 0,
            image_end_token_id: 0,
        });
        edit.frontend = Some(FrontendContract {
            tools: None,
            reasoning: None,
            image_preprocessor: Some(ImagePreprocessorKind::StandardRgbResize as i32),
            image_layout: Some(ImageLayoutKind::PatchFlatNhwc as i32),
            position_dimensions: 2,
            assistant_marker: String::new(),
            message_end_markers: vec![],
            supported_reasoning_efforts: vec![],
            default_reasoning_effort: String::new(),
        });
        let diff = edit.diffusion.as_mut().unwrap();
        diff.supports_edits = true;
        diff.max_reference_media = 2;
        diff.max_reference_media_bytes = 16 * 1024 * 1024;
        edit.graphs[0]
            .inputs
            .push(diffusion_binding(2, ValueSource::ImageFeatureSlot));
        edit.graphs[0]
            .inputs
            .push(diffusion_binding(2, ValueSource::ReferenceMediaMeta));
        edit.graphs.push(GraphContract {
            name: "vision_ref".to_string(),
            kind: ProgramKind::Vision as i32,
            batch_capacity: 1,
            token_capacity: 64,
            prefill_capacity: 0,
            draft_tokens: None,
            verify_tokens: None,
            packed_token_capacity: 64,
            state_rows_per_request: 1,
            inputs: vec![diffusion_binding(4, ValueSource::ImageTensor)],
            state: vec![],
            draft_cursor: None,
            embedding_tables: vec![],
            tuned_bindings: vec![],
            arg_bindings: vec![],
            media_bucket_index: None,
            patch_target: String::new(),
        });
        assert!(edit.supports_image_editing());
        PreparedContract::new(edit.clone(), allocs.clone(), vec![])
            .validate()
            .expect("valid v4 image-edit contract must pass");

        // Reject insufficient vision.feature_slots (< max_active * max_reference_media).
        let mut bad_slots = edit.clone();
        bad_slots.vision.as_mut().unwrap().feature_slots = 3;
        assert!(PreparedContract::new(bad_slots, allocs.clone(), vec![])
            .validate()
            .is_err());

        // Reject direct ValueSource::ImageTensor on DiffusionEncode.
        let mut direct_img = edit.clone();
        direct_img.graphs[0]
            .inputs
            .push(diffusion_binding(4, ValueSource::ImageTensor));
        assert!(PreparedContract::new(direct_img, allocs.clone(), vec![])
            .validate()
            .is_err());

        // 2. Omni contract (AR Decode + Diffusion triad).
        let (mut omni, omni_allocs) = minimal_diffusion_contract();
        omni.sampling_defaults = Some(sample_defaults(0.7));
        omni.page_tokens = 64;
        omni.cache_geometry.as_mut().unwrap().page_tokens = 64;
        omni.cache_geometry.as_mut().unwrap().planes = vec![PagePlane {
            name: "kv.k".to_string(),
            unit_bytes: 4096,
        }];
        omni.graphs.push(GraphContract {
            name: "decode_b1".to_string(),
            kind: ProgramKind::Decode as i32,
            batch_capacity: 1,
            token_capacity: 1,
            prefill_capacity: 0,
            draft_tokens: None,
            verify_tokens: None,
            packed_token_capacity: 1,
            state_rows_per_request: 1,
            inputs: vec![diffusion_binding(2, ValueSource::CoreParameter)],
            state: vec![],
            draft_cursor: None,
            embedding_tables: vec![],
            tuned_bindings: vec![],
            arg_bindings: vec![],
            media_bucket_index: None,
            patch_target: String::new(),
        });
        assert!(omni.is_omni());
        assert!(!omni.is_diffusion_only());
        PreparedContract::new(omni, omni_allocs, vec![])
            .validate()
            .expect("valid v4 omni contract must pass");
    }

    #[test]
    fn diffusion_v4_fail_closed_rejections() {
        let (base, allocs) = minimal_diffusion_contract();

        // 1. Contract version 3 with diffusion rejected.
        let mut v3 = base.clone();
        v3.model_contract_version = 3;
        assert!(PreparedContract::new(v3, allocs.clone(), vec![])
            .validate()
            .is_err());

        // 2. Bad IterationBounds (min_steps == 0 or default > max).
        let mut zero_min = base.clone();
        zero_min.diffusion.as_mut().unwrap().iterations.as_mut().unwrap().min_steps = 0;
        assert!(PreparedContract::new(zero_min, allocs.clone(), vec![])
            .validate()
            .is_err());
        let mut inverted = base.clone();
        inverted.diffusion.as_mut().unwrap().iterations.as_mut().unwrap().default_steps = 64;
        assert!(PreparedContract::new(inverted, allocs.clone(), vec![])
            .validate()
            .is_err());

        // 3. Missing triad stage (drop DiffusionDecode).
        let mut missing_decode = base.clone();
        missing_decode.graphs.pop();
        assert!(PreparedContract::new(missing_decode, allocs.clone(), vec![])
            .validate()
            .is_err());

        // 4. Missing MediaOutputBytes on DiffusionDecode.
        let mut missing_out = base.clone();
        missing_out.graphs[2].inputs.clear();
        assert!(PreparedContract::new(missing_out, allocs.clone(), vec![])
            .validate()
            .is_err());

        // 5. Undersized MediaOutputBytes allocation.
        let mut small_allocs = allocs.clone();
        small_allocs[2].nbytes = 512;
        assert!(PreparedContract::new(base.clone(), small_allocs, vec![])
            .validate()
            .is_err());

        // 6. StateRows allocation with uncapped maximum == 0 rejected for diffusion.
        let mut uncapped_allocs = allocs.clone();
        uncapped_allocs[0].sizing.as_mut().unwrap().maximum = 0;
        assert!(PreparedContract::new(base.clone(), uncapped_allocs, vec![])
            .validate()
            .is_err());

        // 7. Missing CoreParameter on DiffusionDenoise rejected for diffusion-only core.
        let mut missing_cp = base.clone();
        missing_cp.graphs[1].inputs.retain(|b| {
            ValueSource::try_from(b.source) != Ok(ValueSource::CoreParameter)
        });
        assert!(PreparedContract::new(missing_cp, allocs.clone(), vec![])
            .validate()
            .is_err());

        // 8. Wrong visual_output_bytes mismatch rejected.
        let mut bad_vis = base.clone();
        bad_vis.diffusion.as_mut().unwrap().buckets[0].visual_output_bytes += 1;
        assert!(PreparedContract::new(bad_vis, allocs, vec![])
            .validate()
            .is_err());
    }

    #[test]
    fn orthogonal_tiered_slabs_validate_for_diffusion_and_autoregressive_cores() {
        use prost::Message;

        assert_eq!(ValueSource::TieredSlabSlot as i32, 63);

        let slabs = vec![
            TieredSlabDesc {
                id: 0,
                name: "layer00.weights".to_string(),
                layer_index: 0,
                byte_length: 32_768,
                data_offset: 0,
                shard_filename: "slabs/layer00.bin".to_string(),
                shard_sha256: vec![0xAB; 32],
                pin_resident: true,
            },
            TieredSlabDesc {
                id: 1,
                name: "layer01.weights".to_string(),
                layer_index: 1,
                byte_length: 32_768,
                data_offset: 16_384,
                shard_filename: "slabs/layer01.bin".to_string(),
                shard_sha256: vec![0xCD; 32],
                pin_resident: false,
            },
        ];

        // 1. Works orthogonally with #63 DiffusionContract (diffusion core + tiered_slabs).
        let (mut diff_serving, mut diff_allocs) = minimal_diffusion_contract();
        diff_allocs.push(Allocation {
            id: 20,
            name: "slab.slot0".to_string(),
            storage_class: StorageClass::ScratchArena as i32,
            nbytes: 32_768,
            alignment: 16_384,
            sizing: None,
            relocations: vec![],
        });
        diff_allocs.push(Allocation {
            id: 21,
            name: "slab.slot1".to_string(),
            storage_class: StorageClass::ScratchArena as i32,
            nbytes: 32_768,
            alignment: 16_384,
            sizing: None,
            relocations: vec![],
        });
        diff_serving.tiered_slabs = slabs.clone();
        diff_serving.slab_staging_allocation_ids = vec![20, 21];
        diff_serving.graphs[1].inputs.push(diffusion_binding(20, ValueSource::TieredSlabSlot));

        let encoded = diff_serving.encode_to_vec();
        let decoded = ServingContract::decode(encoded.as_slice()).expect("decode diffusion+slabs");
        assert_eq!(decoded, diff_serving);
        PreparedContract::new(decoded, diff_allocs.clone(), vec![])
            .validate()
            .expect("diffusion core + orthogonal tiered_slabs must validate");

        // 2. Works orthogonally with autoregressive LLM core (diffusion == None + tiered_slabs).
        let mut llm_serving = minimal_encode_only_contract();
        llm_serving.model_contract_version = 3;
        llm_serving.vocab = Some(VocabContract {
            vocabulary: 32_000,
            input_vocabulary: 32_000,
            eos_token_ids: vec![2],
            rejected_tokens: vec![],
        });
        llm_serving.sampling_defaults = Some(DefaultSamplingParameters {
            seed: None,
            temperature: 0.7,
            top_k: 40,
            top_p: 0.95,
            min_p: 0.0,
            repetition_penalty: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            ranges: None,
        });
        llm_serving.page_tokens = 16;
        llm_serving.prefill_chunk_size = 512;
        llm_serving.max_sequence_tokens = 8192;
        llm_serving.cache_geometry = Some(CacheGeometry {
            page_tokens: 16,
            planes: vec![crate::proto::PagePlane {
                name: "kv.k".to_string(),
                unit_bytes: 16_384,
            }],
            row_plane_name: "state.rows".to_string(),
            row_bytes: 256,
        });
        llm_serving.continuation = Some(ContinuationLayout {
            row_bytes: 256,
            regions: vec![crate::proto::StateRegion {
                name: "pos".to_string(),
                offset_bytes: 0,
                size_bytes: 256,
            }],
            state_rows_per_request: 1,
        });
        llm_serving.graphs = vec![GraphContract {
            name: "decode_b1".to_string(),
            kind: ProgramKind::Decode as i32,
            batch_capacity: 1,
            token_capacity: 1,
            prefill_capacity: 0,
            draft_tokens: None,
            verify_tokens: None,
            packed_token_capacity: 0,
            state_rows_per_request: 1,
            inputs: vec![diffusion_binding(20, ValueSource::TieredSlabSlot)],
            state: vec![],
            draft_cursor: None,
            embedding_tables: vec![],
            tuned_bindings: vec![],
            arg_bindings: vec![],
            media_bucket_index: None,
            patch_target: String::new(),
        }];
        llm_serving.tiered_slabs = slabs;
        llm_serving.slab_staging_allocation_ids = vec![20, 21];
        let llm_allocs = vec![
            Allocation {
                id: 20,
                name: "slab.slot0".to_string(),
                storage_class: StorageClass::Transient as i32,
                nbytes: 32_768,
                alignment: 16_384,
                sizing: None,
                relocations: vec![],
            },
            Allocation {
                id: 21,
                name: "slab.slot1".to_string(),
                storage_class: StorageClass::Transient as i32,
                nbytes: 32_768,
                alignment: 16_384,
                sizing: None,
                relocations: vec![],
            },
        ];
        assert!(llm_serving.diffusion.is_none());
        PreparedContract::new(llm_serving.clone(), llm_allocs.clone(), vec![])
            .validate()
            .expect("LLM core + orthogonal tiered_slabs must validate");

        // 3. Fail-closed rejections:
        // 3a. Dangling slab_staging_allocation_ids
        let mut dangling = llm_serving.clone();
        dangling.slab_staging_allocation_ids = vec![20, 999];
        assert!(PreparedContract::new(dangling, llm_allocs.clone(), vec![])
            .validate()
            .is_err());

        // 3b. Duplicate slab_staging_allocation_ids
        let mut dup_stage = llm_serving.clone();
        dup_stage.slab_staging_allocation_ids = vec![20, 20];
        assert!(PreparedContract::new(dup_stage, llm_allocs.clone(), vec![])
            .validate()
            .is_err());

        // 3b2. More than MAX_SLAB_STAGING_ALLOCATIONS (2) staging allocation IDs rejected.
        let mut too_many_allocs = llm_allocs.clone();
        too_many_allocs.push(Allocation {
            id: 23,
            name: "slab.slot2".to_string(),
            storage_class: StorageClass::Transient as i32,
            nbytes: 32_768,
            alignment: 16_384,
            sizing: None,
            relocations: vec![],
        });
        let mut too_many_stage = llm_serving.clone();
        too_many_stage.slab_staging_allocation_ids = vec![20, 21, 23];
        let err = PreparedContract::new(too_many_stage, too_many_allocs, vec![])
            .validate()
            .expect_err(">2 slab_staging_allocation_ids must be rejected");
        assert!(
            err.to_string().contains("exceeding ping-pong maximum"),
            "unexpected error: {err}"
        );

        // 3c. slab_staging_allocation_ids without tiered_slabs
        let mut no_slabs = llm_serving.clone();
        no_slabs.tiered_slabs.clear();
        no_slabs.graphs[0].inputs.clear();
        assert!(PreparedContract::new(no_slabs, llm_allocs.clone(), vec![])
            .validate()
            .is_err());

        // 3d. Path traversal, leading slash, NUL byte in shard_filename
        for bad_path in ["../escape.bin", "/abs/path.bin", "sub/a\0b.bin", "sub\\win.bin"] {
            let mut bad = llm_serving.clone();
            bad.tiered_slabs[0].shard_filename = bad_path.to_string();
            assert!(
                PreparedContract::new(bad, llm_allocs.clone(), vec![])
                    .validate()
                    .is_err(),
                "path `{bad_path}` must be rejected"
            );
        }

        // 3e. Zero byte_length, unaligned byte_length, unaligned data_offset
        let mut zero_len = llm_serving.clone();
        zero_len.tiered_slabs[0].byte_length = 0;
        assert!(PreparedContract::new(zero_len, llm_allocs.clone(), vec![])
            .validate()
            .is_err());

        let mut unaligned_len = llm_serving.clone();
        unaligned_len.tiered_slabs[0].byte_length = 4096;
        assert!(PreparedContract::new(unaligned_len, llm_allocs.clone(), vec![])
            .validate()
            .is_err());

        let mut unaligned_off = llm_serving.clone();
        unaligned_off.tiered_slabs[0].data_offset = 4096;
        assert!(PreparedContract::new(unaligned_off, llm_allocs.clone(), vec![])
            .validate()
            .is_err());

        // 3f. Bad sha256 length
        let mut bad_sha = llm_serving.clone();
        bad_sha.tiered_slabs[0].shard_sha256 = vec![0xAA; 16];
        assert!(PreparedContract::new(bad_sha, llm_allocs.clone(), vec![])
            .validate()
            .is_err());

        // 3g. Duplicate layer_index
        let mut dup_layer = llm_serving.clone();
        dup_layer.tiered_slabs[1].layer_index = 0;
        assert!(PreparedContract::new(dup_layer, llm_allocs.clone(), vec![])
            .validate()
            .is_err());

        // 3h. ValueSource::TieredSlabSlot targeting allocation NOT in slab_staging_allocation_ids
        let mut unlisted_allocs = llm_allocs.clone();
        unlisted_allocs.push(Allocation {
            id: 22,
            name: "other.buf".to_string(),
            storage_class: StorageClass::RetainedStorage as i32,
            nbytes: 16_384,
            alignment: 16_384,
            sizing: None,
            relocations: vec![],
        });
        let mut bad_slot_binding = llm_serving;
        bad_slot_binding.graphs[0].inputs[0].allocation_id = 22;
        assert!(PreparedContract::new(bad_slot_binding, unlisted_allocs, vec![])
            .validate()
            .is_err());
    }
}
