//! Machine-readable JSON inspection summary for `superalloy inspect --json`.

use std::collections::BTreeMap;

use serde::Serialize;

use crate::contract::{cache_geometry_fingerprint_for_ranks, resolve_completion_token_capacity};
use crate::error::IngotError;
use crate::proto::{
    AdapterBaseSpan, AdapterInfo, AudioPcmFormat, CoreParameterSpec, DefaultSamplingParameters,
    DiffusionContract, DynamicCapacityGroup, EmbeddingTableDesc, FrontendContract, MediaModality,
    MediaPixelFormat, ProgramKind, SpeculativeContract, StorageClass, TensorDType, VisionCapacity,
    VocabContract,
};
use crate::safetensors::ContainerForm;
use crate::signing::{CoreClaim, VerifiedCore};

/// Detail sections selectable for `superalloy inspect` (`--memory-map`, `--graphs`, `--frontend`, `--all`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct InspectOptions {
    pub memory_map: bool,
    pub graphs: bool,
    pub frontend: bool,
    pub all: bool,
}

impl InspectOptions {
    #[inline]
    pub fn include_memory_map(self) -> bool {
        self.all || self.memory_map
    }

    #[inline]
    pub fn include_graphs(self) -> bool {
        self.all || self.graphs
    }

    #[inline]
    pub fn include_frontend(self) -> bool {
        self.all || self.frontend
    }
}

/// Top-level JSON report emitted by `inspect_json` / `inspect_json_with_options`.
#[derive(Debug, Clone, Serialize)]
pub struct InspectReport {
    pub verified: bool,
    pub container_form: String,
    pub claim: CoreClaim,
    pub deployments: Vec<DeploymentInspect>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct SpeculativeInspect {
    pub method: String,
    pub draft_tokens: u32,
    pub ring_entries: u32,
    pub target_layer_ids: Vec<u32>,
    pub ple_storage: String,
    pub valid_vocabulary: u32,
}

impl SpeculativeInspect {
    pub fn from_contract(spec: Option<&SpeculativeContract>) -> Self {
        match spec {
            Some(s) => Self {
                method: s.normalized_method().to_string(),
                draft_tokens: s.draft_tokens,
                ring_entries: s.ring_entries,
                target_layer_ids: s.target_layer_ids.clone(),
                ple_storage: s.normalized_ple_storage().to_string(),
                valid_vocabulary: s.valid_vocabulary,
            },
            None => Self {
                method: "none".to_string(),
                draft_tokens: 0,
                ring_entries: 0,
                target_layer_ids: Vec::new(),
                ple_storage: "none".to_string(),
                valid_vocabulary: 0,
            },
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct AdapterBaseSpanInspect {
    pub base_allocation_id: u32,
    pub byte_offset: u64,
    pub byte_length: u64,
    pub base_payload_sha256_hex: String,
}

impl AdapterBaseSpanInspect {
    pub fn from_proto(span: &AdapterBaseSpan) -> Self {
        Self {
            base_allocation_id: span.base_allocation_id,
            byte_offset: span.byte_offset,
            byte_length: span.byte_length,
            base_payload_sha256_hex: hex::encode(&span.base_payload_sha256),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct AdapterInspect {
    pub base_model_identity: String,
    pub adapter_name: String,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub source_base_core_id_hex: String,
    pub default_scale: f32,
    pub staging_allocation_id: u32,
    pub staging_nbytes: u64,
    pub span_count: usize,
    pub total_span_bytes: u64,
    pub patch_targets: Vec<String>,
    pub base_spans: Vec<AdapterBaseSpanInspect>,
}

impl AdapterInspect {
    pub fn from_contract(
        info: &AdapterInfo,
        spans: &[AdapterBaseSpan],
        graphs: &[crate::proto::GraphContract],
    ) -> Self {
        let mut patch_targets = Vec::new();
        for g in graphs {
            if !g.patch_target.is_empty() && !patch_targets.contains(&g.patch_target) {
                patch_targets.push(g.patch_target.clone());
            }
        }
        let total_span_bytes = spans
            .iter()
            .fold(0u64, |acc, s| acc.saturating_add(s.byte_length));
        Self {
            base_model_identity: info.base_model_identity.clone(),
            adapter_name: info.adapter_name.clone(),
            source_base_core_id_hex: hex::encode(&info.source_base_core_id),
            default_scale: info.default_scale,
            staging_allocation_id: info.staging_allocation_id,
            staging_nbytes: info.staging_nbytes,
            span_count: spans.len(),
            total_span_bytes,
            patch_targets,
            base_spans: spans.iter().map(AdapterBaseSpanInspect::from_proto).collect(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct IterationBoundsInspect {
    pub min_steps: u32,
    pub default_steps: u32,
    pub max_steps: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct MediaBucketInspect {
    pub bucket_index: u32,
    pub label: String,
    pub width: u32,
    pub height: u32,
    pub frames: u32,
    pub fps_numerator: u32,
    pub fps_denominator: u32,
    pub audio_sample_rate_hz: u32,
    pub audio_channels: u32,
    pub audio_samples: u64,
    pub visual_output_bytes: u64,
    pub audio_output_bytes: u64,
    pub required_state_row_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct DiffusionInspect {
    pub modality: String,
    pub pixel_format: String,
    pub audio_format: String,
    pub iteration_bounds: Option<IterationBoundsInspect>,
    pub default_bucket_index: u32,
    pub buckets: Vec<MediaBucketInspect>,
    pub max_batch_outputs: u32,
    pub supports_edits: bool,
    pub supports_mask: bool,
    pub supports_negative_prompt: bool,
    pub max_reference_media: u32,
    pub max_reference_media_bytes: u64,
    pub requires_text_encoder: bool,
    pub supported_output_formats: Vec<String>,
    pub default_output_format: String,
}

impl DiffusionInspect {
    pub fn from_contract(diff: &DiffusionContract) -> Self {
        let modality = MediaModality::try_from(diff.modality)
            .map(|m| format!("{m:?}"))
            .unwrap_or_else(|_| "Unknown".to_string());
        let pixel_format = MediaPixelFormat::try_from(diff.pixel_format)
            .map(|p| format!("{p:?}"))
            .unwrap_or_else(|_| "Unknown".to_string());
        let audio_format = AudioPcmFormat::try_from(diff.audio_format)
            .map(|a| format!("{a:?}"))
            .unwrap_or_else(|_| "Unknown".to_string());
        let iteration_bounds = diff.iterations.map(|it| IterationBoundsInspect {
            min_steps: it.min_steps,
            default_steps: it.default_steps,
            max_steps: it.max_steps,
        });
        let buckets = diff
            .buckets
            .iter()
            .map(|b| MediaBucketInspect {
                bucket_index: b.bucket_index,
                label: b.label.clone(),
                width: b.width,
                height: b.height,
                frames: b.frames,
                fps_numerator: b.fps_numerator,
                fps_denominator: b.fps_denominator,
                audio_sample_rate_hz: b.audio_sample_rate_hz,
                audio_channels: b.audio_channels,
                audio_samples: b.audio_samples,
                visual_output_bytes: b.visual_output_bytes,
                audio_output_bytes: b.audio_output_bytes,
                required_state_row_bytes: b.required_state_row_bytes,
            })
            .collect();
        Self {
            modality,
            pixel_format,
            audio_format,
            iteration_bounds,
            default_bucket_index: diff.default_bucket_index,
            buckets,
            max_batch_outputs: diff.max_batch_outputs,
            supports_edits: diff.supports_edits,
            supports_mask: diff.supports_mask,
            supports_negative_prompt: diff.supports_negative_prompt,
            max_reference_media: diff.max_reference_media,
            max_reference_media_bytes: diff.max_reference_media_bytes,
            requires_text_encoder: diff.requires_text_encoder,
            supported_output_formats: diff.supported_output_formats.clone(),
            default_output_format: diff.default_output_format.clone(),
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct AllocationInspect {
    pub id: u32,
    pub name: String,
    pub storage_class: String,
    pub nbytes: u64,
    pub alignment: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dynamic_group: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dynamic_unit_bytes: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dynamic_maximum: Option<u64>,
    pub relocation_count: usize,
    pub initializer_count: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct TensorInspect {
    pub id: u32,
    pub name: String,
    pub dtype: String,
    pub dimensions: Vec<u64>,
    pub strides: Vec<u64>,
    pub data_allocation_id: u32,
    pub data_byte_offset: u64,
    pub has_scale_plane: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct GraphInspect {
    pub name: String,
    pub kind: String,
    pub batch_capacity: u64,
    pub token_capacity: u64,
    pub prefill_capacity: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub draft_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub verify_tokens: Option<u32>,
    pub packed_token_capacity: u64,
    pub state_rows_per_request: u64,
    pub input_count: usize,
    pub state_access_count: usize,
    pub arg_binding_count: usize,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub embedding_tables: Vec<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub media_bucket_index: Option<u32>,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub patch_target: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct FrontendInspect {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vocab: Option<VocabContract>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sampling_defaults: Option<DefaultSamplingParameters>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vision: Option<VisionCapacity>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub frontend_contract: Option<FrontendContract>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub embedding_tables: Vec<EmbeddingTableDesc>,
    pub asset_names: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct DeploymentInspect {
    pub deployment_id: String,
    pub tensor_parallel: u32,
    pub model_id: String,
    pub identity: String,
    pub execution_abi: u32,
    pub model_contract_version: u32,
    pub payload_format_version: u32,
    pub max_active: u64,
    pub max_sequence_tokens: u64,
    pub prefill_chunk_size: u64,
    pub page_tokens: u64,
    pub resolved_completion_token_capacity: u32,
    pub vision_enabled: bool,
    pub is_encode_only: bool,
    pub is_diffusion_only: bool,
    pub is_omni: bool,
    pub tiered_slab_count: usize,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub slab_staging_allocation_ids: Vec<u32>,
    pub is_adapter_core: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub adapter: Option<AdapterInspect>,
    pub supported_reasoning_efforts: Vec<String>,
    pub default_reasoning_effort: String,
    pub cache_geometry_fingerprint: String,
    pub continuation_row_bytes: u64,
    pub state_rows_per_request: u64,
    pub program_counts_by_kind: BTreeMap<String, usize>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub core_parameters: Vec<CoreParameterSpec>,
    pub speculative: SpeculativeInspect,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub diffusion: Option<DiffusionInspect>,
    pub ranks: Vec<RankInspect>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub graphs: Option<Vec<GraphInspect>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tensors: Option<Vec<TensorInspect>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub frontend: Option<FrontendInspect>,
}

#[derive(Debug, Clone, Serialize)]
pub struct RankInspect {
    pub rank: u32,
    pub allocation_count: usize,
    pub initializer_count: usize,
    pub executable_resource_count: usize,
    pub bytes_by_storage_class: BTreeMap<String, u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub allocations: Option<Vec<AllocationInspect>>,
}

/// Build a structured [`InspectReport`] from a cryptographically [`VerifiedCore`].
pub fn build_inspect_report(verified: &VerifiedCore) -> Result<InspectReport, IngotError> {
    build_inspect_report_with_options(verified, InspectOptions::default())
}

/// Build a structured [`InspectReport`] with optional detail sections (`--memory-map`, `--graphs`, `--frontend`, `--all`).
pub fn build_inspect_report_with_options(
    verified: &VerifiedCore,
    options: InspectOptions,
) -> Result<InspectReport, IngotError> {
    let claim = CoreClaim::read(verified.container.protected_core())?;
    let container_form = match verified.container.form() {
        ContainerForm::Packed => "packed".to_string(),
        ContainerForm::Directory => "directory".to_string(),
    };
    let asset_names: Vec<String> = verified
        .core_body
        .assets
        .iter()
        .map(|a| a.name.clone())
        .collect();

    let mut deployments = Vec::with_capacity(verified.deployments.len());
    for dep in &verified.deployments {
        let contract = dep.deployment.contract.as_ref().ok_or_else(|| {
            IngotError::ContractValidation("verified deployment missing ServingContract".to_string())
        })?;
        let geo = contract.cache_geometry.as_ref().ok_or_else(|| {
            IngotError::ContractValidation("missing CacheGeometry".to_string())
        })?;
        let cont = contract.continuation.as_ref().ok_or_else(|| {
            IngotError::ContractValidation("missing ContinuationLayout".to_string())
        })?;
        let vision = contract.vision.as_ref().ok_or_else(|| {
            IngotError::ContractValidation("missing VisionCapacity".to_string())
        })?;

        let mut program_counts: BTreeMap<String, usize> = BTreeMap::new();
        for g in &contract.graphs {
            let kind_name = ProgramKind::try_from(g.kind)
                .map(|k| format!("{k:?}"))
                .unwrap_or_else(|_| "Unknown".to_string());
            *program_counts.entry(kind_name).or_insert(0) += 1;
        }

        let mut ranks = Vec::with_capacity(dep.ranks.len());
        for rb in &dep.ranks {
            let mut by_class: BTreeMap<String, u64> = BTreeMap::new();
            for alloc in &rb.allocations {
                let class_name = StorageClass::try_from(alloc.storage_class)
                    .map(|c| format!("{c:?}"))
                    .unwrap_or_else(|_| "Unknown".to_string());
                *by_class.entry(class_name).or_insert(0) += alloc.nbytes;
            }
            let allocations = if options.include_memory_map() {
                let mut init_counts: BTreeMap<u32, usize> = BTreeMap::new();
                for init in &rb.initializers {
                    *init_counts.entry(init.allocation_id).or_insert(0) += 1;
                }
                Some(
                    rb.allocations
                        .iter()
                        .map(|alloc| {
                            let class_name = StorageClass::try_from(alloc.storage_class)
                                .map(|c| format!("{c:?}"))
                                .unwrap_or_else(|_| "Unknown".to_string());
                            let (dynamic_group, dynamic_unit_bytes, dynamic_maximum) =
                                match alloc.sizing {
                                    Some(s) => (
                                        Some(
                                            DynamicCapacityGroup::try_from(s.group)
                                                .map(|g| format!("{g:?}"))
                                                .unwrap_or_else(|_| "Unknown".to_string()),
                                        ),
                                        Some(s.unit_bytes),
                                        Some(s.maximum),
                                    ),
                                    None => (None, None, None),
                                };
                            AllocationInspect {
                                id: alloc.id,
                                name: alloc.name.clone(),
                                storage_class: class_name,
                                nbytes: alloc.nbytes,
                                alignment: alloc.alignment,
                                dynamic_group,
                                dynamic_unit_bytes,
                                dynamic_maximum,
                                relocation_count: alloc.relocations.len(),
                                initializer_count: init_counts.get(&alloc.id).copied().unwrap_or(0),
                            }
                        })
                        .collect(),
                )
            } else {
                None
            };
            ranks.push(RankInspect {
                rank: rb.rank,
                allocation_count: rb.allocations.len(),
                initializer_count: rb.initializers.len(),
                executable_resource_count: rb.resources.len(),
                bytes_by_storage_class: by_class,
                allocations,
            });
        }

        let graphs = if options.include_graphs() {
            Some(
                contract
                    .graphs
                    .iter()
                    .map(|g| GraphInspect {
                        name: g.name.clone(),
                        kind: ProgramKind::try_from(g.kind)
                            .map(|k| format!("{k:?}"))
                            .unwrap_or_else(|_| "Unknown".to_string()),
                        batch_capacity: g.batch_capacity,
                        token_capacity: g.token_capacity,
                        prefill_capacity: g.prefill_capacity,
                        draft_tokens: g.draft_tokens,
                        verify_tokens: g.verify_tokens,
                        packed_token_capacity: g.packed_token_capacity,
                        state_rows_per_request: g.state_rows_per_request,
                        input_count: g.inputs.len(),
                        state_access_count: g.state.len(),
                        arg_binding_count: g.arg_bindings.len(),
                        embedding_tables: g.embedding_tables.clone(),
                        media_bucket_index: g.media_bucket_index,
                        patch_target: g.patch_target.clone(),
                    })
                    .collect(),
            )
        } else {
            None
        };

        let tensors = if options.include_memory_map() {
            Some(
                contract
                    .tensors
                    .iter()
                    .map(|t| TensorInspect {
                        id: t.id,
                        name: t.name.clone(),
                        dtype: TensorDType::try_from(t.dtype)
                            .map(|d| format!("{d:?}"))
                            .unwrap_or_else(|_| "Unknown".to_string()),
                        dimensions: t.dimensions.clone(),
                        strides: t.strides.clone(),
                        data_allocation_id: t.data_allocation_id,
                        data_byte_offset: t.data_byte_offset,
                        has_scale_plane: t.scale_plane.is_some(),
                    })
                    .collect(),
            )
        } else {
            None
        };

        let frontend = if options.include_frontend() {
            Some(FrontendInspect {
                vocab: contract.vocab.clone(),
                sampling_defaults: contract.sampling_defaults,
                vision: contract.vision.clone(),
                frontend_contract: contract.frontend.clone(),
                embedding_tables: contract.embedding_tables.clone(),
                asset_names: asset_names.clone(),
            })
        } else {
            None
        };

        let (supported_reasoning_efforts, default_reasoning_effort) =
            contract.frontend.as_ref().map_or_else(
                || (Vec::new(), String::new()),
                |fc| {
                    (
                        fc.supported_reasoning_efforts.clone(),
                        fc.default_reasoning_effort.clone(),
                    )
                },
            );

        deployments.push(DeploymentInspect {
            deployment_id: dep.deployment.deployment_id.clone(),
            tensor_parallel: dep.deployment.tensor_parallel,
            model_id: contract.model_id.clone(),
            identity: contract.identity.clone(),
            execution_abi: contract.execution_abi,
            model_contract_version: contract.model_contract_version,
            payload_format_version: contract.payload_format_version,
            max_active: contract.max_active,
            max_sequence_tokens: contract.max_sequence_tokens,
            prefill_chunk_size: contract.prefill_chunk_size,
            page_tokens: contract.page_tokens,
            resolved_completion_token_capacity: resolve_completion_token_capacity(
                contract.completion_token_capacity,
            ),
            vision_enabled: vision.is_vision_enabled(),
            is_encode_only: contract.is_encode_only(),
            is_diffusion_only: contract.is_diffusion_only(),
            is_omni: contract.is_omni(),
            tiered_slab_count: contract.tiered_slabs.len(),
            slab_staging_allocation_ids: contract.slab_staging_allocation_ids.clone(),
            is_adapter_core: contract.is_adapter_core(),
            adapter: contract.adapter.as_ref().map(|info| {
                AdapterInspect::from_contract(
                    info,
                    &contract.adapter_base_spans,
                    &contract.graphs,
                )
            }),
            supported_reasoning_efforts,
            default_reasoning_effort,
            cache_geometry_fingerprint: hex::encode(cache_geometry_fingerprint_for_ranks(
                geo,
                dep.deployment.tensor_parallel.max(1),
            )),
            continuation_row_bytes: cont.row_bytes,
            state_rows_per_request: cont.state_rows_per_request,
            program_counts_by_kind: program_counts,
            core_parameters: contract.core_parameters.clone(),
            speculative: SpeculativeInspect::from_contract(contract.speculative.as_ref()),
            diffusion: contract.diffusion.as_ref().map(DiffusionInspect::from_contract),
            ranks,
            graphs,
            tensors,
            frontend,
        });
    }

    Ok(InspectReport {
        verified: true,
        container_form,
        claim,
        deployments,
    })
}

/// Produce pretty-printed machine-readable JSON contract summary for `superalloy inspect --json`.
pub fn inspect_json(verified: &VerifiedCore) -> Result<String, IngotError> {
    inspect_json_with_options(verified, InspectOptions::default())
}

/// Produce pretty-printed machine-readable JSON contract summary including selected detail sections.
pub fn inspect_json_with_options(
    verified: &VerifiedCore,
    options: InspectOptions,
) -> Result<String, IngotError> {
    let report = build_inspect_report_with_options(verified, options)?;
    Ok(serde_json::to_string_pretty(&report)?)
}
