//! Real Metal 4 hardware E2E tests for recipe-free `forge::AdapterController`.
//!
//! Dynamic weight-patching adapter core design (`AdapterInfo`, `AdapterBaseSpan`,
//! `PatchBegin` / `PatchAccumulate` / `PatchCommit`, selective dirty-span restore, and
//! zero-idle-VRAM transient staging) inspired by Luke Alonso (`@lukealonso`) and NVIDIA
//! Hyperflare (`NVIDIA/hyperflare-inference#1676`, `#1695`, Apache-2.0), adapted natively for
//! Apple Silicon Metal 4 symbolic `(AllocationId, byte_offset)` rebasing and `F_NOCACHE`
//! direct-I/O restore.
//!
//! Covers:
//! 1. Single adapter application on a base weight span with `ADAPTER_SCALE` uniform override.
//! 2. Stacked 2-adapter cohort `[A, B]` on a shared staged target (`PatchBegin` ONCE ->
//!    `PatchAccumulate(A)` -> `PatchAccumulate(B)` -> `PatchCommit` ONCE) plus disjoint target.
//! 3. Selective dirty-span restore on cohort switch `[A, B] -> [A]` and full bit-exact
//!    restore on unload `restore_all` (`0 B` idle adapter VRAM).
//! 4. Security guards: mismatched `base_model_identity`, tampered `base_payload_sha256`,
//!    8-byte `TypedRelocation` overlap rejection, non-finite scale rejection, fail-closed
//!    preservation of base weights, poisoned controller fail-closed rejection, and
//!    `plan_serving_capacity` adapter rejection.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

use sha2::{Digest, Sha256};
use superalloy_flux::PAGE_SIZE_BYTES;
use superalloy_forge::limits::DeviceMemoryTopology;
use superalloy_forge::model::{plan_serving_capacity, ModelLoadConfig};
use superalloy_forge::{
    AdapterController, AdapterTargetHost, ForgeError, LoadedAdapterInput, PipelineSpec,
    SerializedProgram, SerializedProgramBundle, SymbolicArg, SymbolicOp, PROGRAM_BUNDLE_VERSION,
};
use superalloy_ingot::proto::{
    AdapterBaseSpan, AdapterInfo, Allocation, CacheGeometry, ContinuationLayout, GraphContract,
    Initializer, InputIndexing, PayloadRole, PayloadSlice, PayloadUse, ProgramKind, RelocationKind,
    ServingContract, StorageClass, TypedRelocation, ValueBinding, ValueSource, VisionCapacity,
};
use superalloy_ingot::{compute_base_span_metadata_commitment, PreparedContract};
use superalloy_quench::{Buffer, Device};

const ADAPTER_PATCH_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

kernel void patch_begin_stage_f32(
    device const float* base_weights [[buffer(0)]],
    device float* staging            [[buffer(1)]],
    uint gid                         [[thread_position_in_grid]])
{
    staging[gid] = base_weights[gid];
}

kernel void patch_accumulate_f32(
    device float* staging            [[buffer(0)]],
    device const float* delta        [[buffer(1)]],
    constant float& adapter_scale    [[buffer(2)]],
    uint gid                         [[thread_position_in_grid]])
{
    staging[gid] = staging[gid] + adapter_scale * delta[gid];
}

kernel void patch_commit_f32(
    device const float* staging      [[buffer(0)]],
    device float* base_weights       [[buffer(1)]],
    uint gid                         [[thread_position_in_grid]])
{
    base_weights[gid] = staging[gid];
}
"#;

const SPAN_ELEMS: usize = 1024;
const SPAN_BYTES: u64 = (SPAN_ELEMS * std::mem::size_of::<f32>()) as u64; // 4,096 B
const BASE_ALLOC_BYTES: u64 = PAGE_SIZE_BYTES as u64; // 16,384 B
const SPAN_A_OFFSET: u64 = 0; // [0..4096)
const SPAN_B_OFFSET: u64 = 4_096; // [4096..8192)
const GUARD_OFFSET: u64 = 8_192; // [8192..12288)
const RELOC_OFFSET: u64 = 12_288; // 8-byte relocation slot [12288..12296)

const BASE_WEIGHT_ALLOC_ID: u32 = 1;
const BASE_AUX_ALLOC_ID: u32 = 2;
const ADAPTER_DELTA_A_ALLOC_ID: u32 = 101;
const ADAPTER_DELTA_B_ALLOC_ID: u32 = 102;
const ADAPTER_SCALE_ALLOC_ID: u32 = 103;
const STAGING_ALLOC_ID: u32 = 900;

fn make_temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "superalloy_e2e_dynamic_adapters_{tag}_{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn compile_patch_archive(archive_path: &Path) {
    let dev = Device::open(0).expect("open Metal 4 device");
    let comp = dev.create_compiler(true).expect("create MTL4Compiler");
    let lib = comp
        .compile_library(ADAPTER_PATCH_MSL, None)
        .expect("compile MSL 4.1");
    for name in [
        "patch_begin_stage_f32",
        "patch_accumulate_f32",
        "patch_commit_f32",
    ] {
        let _pso = comp
            .build_pipeline(&lib, name, name, 0, false)
            .expect("build PSO");
    }
    comp.flush_archive(archive_path)
        .expect("flush MTL4Archive");
}

struct InMemoryBaseHost {
    device: Device,
    contract: PreparedContract,
    buffers: HashMap<u32, Buffer>,
    clean_snapshots: HashMap<u32, Vec<u8>>,
}

impl InMemoryBaseHost {
    fn new(base_weights: Vec<u8>) -> Self {
        assert_eq!(base_weights.len() as u64, BASE_ALLOC_BYTES);
        let payload_id = Sha256::digest(&base_weights).to_vec();

        let serving = ServingContract {
            model_id: "org/synthetic-base-model".to_string(),
            identity: "synthetic-base-model-v1".to_string(),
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
            max_sequence_tokens: 256,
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
                inputs: vec![ValueBinding {
                    allocation_id: BASE_AUX_ALLOC_ID,
                    byte_offset: 0,
                    source: ValueSource::EmbeddingF32 as i32,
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
            adapter_base_spans: vec![],
            tiered_slabs: vec![],
            slab_staging_allocation_ids: vec![],
        };

        let allocations = vec![
            Allocation {
                id: BASE_WEIGHT_ALLOC_ID,
                name: "weights.base".to_string(),
                storage_class: StorageClass::PersistentWeights as i32,
                nbytes: BASE_ALLOC_BYTES,
                alignment: PAGE_SIZE_BYTES as u64,
                sizing: None,
                relocations: vec![TypedRelocation {
                    offset: RELOC_OFFSET,
                    target_allocation_id: BASE_AUX_ALLOC_ID,
                    target_offset: 0,
                    kind: RelocationKind::GpuAddress64 as i32,
                }],
            },
            Allocation {
                id: BASE_AUX_ALLOC_ID,
                name: "encode.out".to_string(),
                storage_class: StorageClass::RetainedStorage as i32,
                nbytes: 4_096,
                alignment: 256,
                sizing: None,
                relocations: vec![],
            },
        ];
        let initializers = vec![Initializer {
            allocation_id: BASE_WEIGHT_ALLOC_ID,
            destination_offset: 0,
            source: Some(PayloadUse {
                slice: Some(PayloadSlice {
                    payload_id,
                    offset: 0,
                    nbytes: BASE_ALLOC_BYTES,
                }),
                role: PayloadRole::Weights as i32,
            }),
        }];
        let contract = PreparedContract::new(serving, allocations, initializers);
        contract.validate().expect("valid base contract");

        let device = Device::open(0).expect("open Metal 4 device");
        let mut w_buf = device
            .alloc_buffer(BASE_ALLOC_BYTES as usize)
            .expect("alloc base weights");
        w_buf.as_bytes_mut()[..base_weights.len()].copy_from_slice(&base_weights);
        let mut aux_buf = device.alloc_buffer(4_096).expect("alloc aux");
        aux_buf.as_bytes_mut().fill(0);

        let mut buffers = HashMap::new();
        buffers.insert(BASE_WEIGHT_ALLOC_ID, w_buf);
        buffers.insert(BASE_AUX_ALLOC_ID, aux_buf);

        let mut clean_snapshots = HashMap::new();
        clean_snapshots.insert(BASE_WEIGHT_ALLOC_ID, base_weights);

        Self {
            device,
            contract,
            buffers,
            clean_snapshots,
        }
    }

    fn read_f32_span(&self, offset: u64, count: usize) -> Vec<f32> {
        let bytes = self.buffers[&BASE_WEIGHT_ALLOC_ID].as_bytes();
        let start = offset as usize;
        bytes[start..start + count * 4]
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }
}

impl AdapterTargetHost for InMemoryBaseHost {
    fn device(&self) -> &Device {
        &self.device
    }

    fn base_contract(&self) -> &PreparedContract {
        &self.contract
    }

    fn base_buffer(&self, alloc_id: u32) -> Option<&Buffer> {
        self.buffers.get(&alloc_id)
    }

    fn base_buffer_mut(&mut self, alloc_id: u32) -> Option<&mut Buffer> {
        self.buffers.get_mut(&alloc_id)
    }

    fn restore_base_span(
        &mut self,
        alloc_id: u32,
        byte_offset: u64,
        byte_length: u64,
    ) -> Result<(), ForgeError> {
        let snap = self.clean_snapshots.get(&alloc_id).ok_or_else(|| {
            ForgeError::Contract(format!("no snapshot for base alloc {alloc_id}"))
        })?;
        let buf = self.buffers.get_mut(&alloc_id).ok_or_else(|| {
            ForgeError::Contract(format!("missing live buffer for base alloc {alloc_id}"))
        })?;
        let start = byte_offset as usize;
        let end = start + byte_length as usize;
        buf.as_bytes_mut()[start..end].copy_from_slice(&snap[start..end]);
        Ok(())
    }
}

fn f32_vec_to_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn build_staged_adapter(
    base: &PreparedContract,
    name: &str,
    default_scale: f32,
    include_span_b: bool,
) -> (PreparedContract, SerializedProgramBundle) {
    let commit_a =
        compute_base_span_metadata_commitment(base, BASE_WEIGHT_ALLOC_ID, SPAN_A_OFFSET, SPAN_BYTES)
            .expect("commit span A");
    let mut spans = vec![AdapterBaseSpan {
        base_allocation_id: BASE_WEIGHT_ALLOC_ID,
        byte_offset: SPAN_A_OFFSET,
        byte_length: SPAN_BYTES,
        base_payload_sha256: commit_a.to_vec(),
    }];

    let mut graphs = vec![
        GraphContract {
            name: "begin_qkv".to_string(),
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
            arg_bindings: vec![],
            media_bucket_index: None,
            patch_target: "layer0.qkv".to_string(),
        },
        GraphContract {
            name: "acc_qkv".to_string(),
            kind: ProgramKind::PatchAccumulate as i32,
            batch_capacity: 1,
            token_capacity: 0,
            prefill_capacity: 0,
            draft_tokens: None,
            verify_tokens: None,
            packed_token_capacity: 0,
            state_rows_per_request: 0,
            inputs: vec![ValueBinding {
                allocation_id: ADAPTER_SCALE_ALLOC_ID,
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
            arg_bindings: vec![],
            media_bucket_index: None,
            patch_target: "layer0.qkv".to_string(),
        },
        GraphContract {
            name: "commit_qkv".to_string(),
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
            arg_bindings: vec![],
            media_bucket_index: None,
            patch_target: "layer0.qkv".to_string(),
        },
    ];

    let grid = [(SPAN_ELEMS as u32).div_ceil(256), 1, 1];
    let tg = [256, 1, 1];
    let mut programs = vec![
        SerializedProgram {
            name: "begin_qkv".to_string(),
            ops: vec![SymbolicOp::ComputeDispatch {
                pipeline_idx: 0,
                grid,
                tg,
                tg_mem_bytes: 0,
                barrier_before: 0,
                bindings: vec![
                    SymbolicArg::BufferOffset {
                        slot: 0,
                        allocation_id: BASE_WEIGHT_ALLOC_ID,
                        byte_offset: SPAN_A_OFFSET,
                    },
                    SymbolicArg::BufferOffset {
                        slot: 1,
                        allocation_id: STAGING_ALLOC_ID,
                        byte_offset: 0,
                    },
                ],
            }],
        },
        SerializedProgram {
            name: "acc_qkv".to_string(),
            ops: vec![SymbolicOp::ComputeDispatch {
                pipeline_idx: 1,
                grid,
                tg,
                tg_mem_bytes: 0,
                barrier_before: 2,
                bindings: vec![
                    SymbolicArg::BufferOffset {
                        slot: 0,
                        allocation_id: STAGING_ALLOC_ID,
                        byte_offset: 0,
                    },
                    SymbolicArg::BufferOffset {
                        slot: 1,
                        allocation_id: ADAPTER_DELTA_A_ALLOC_ID,
                        byte_offset: 0,
                    },
                    SymbolicArg::BufferOffset {
                        slot: 2,
                        allocation_id: ADAPTER_SCALE_ALLOC_ID,
                        byte_offset: 0,
                    },
                ],
            }],
        },
        SerializedProgram {
            name: "commit_qkv".to_string(),
            ops: vec![SymbolicOp::ComputeDispatch {
                pipeline_idx: 2,
                grid,
                tg,
                tg_mem_bytes: 0,
                barrier_before: 2,
                bindings: vec![
                    SymbolicArg::BufferOffset {
                        slot: 0,
                        allocation_id: STAGING_ALLOC_ID,
                        byte_offset: 0,
                    },
                    SymbolicArg::BufferOffset {
                        slot: 1,
                        allocation_id: BASE_WEIGHT_ALLOC_ID,
                        byte_offset: SPAN_A_OFFSET,
                    },
                ],
            }],
        },
    ];

    let mut allocs = vec![
        Allocation {
            id: ADAPTER_DELTA_A_ALLOC_ID,
            name: "adapter.delta_qkv".to_string(),
            storage_class: StorageClass::PersistentWeights as i32,
            nbytes: SPAN_BYTES,
            alignment: PAGE_SIZE_BYTES as u64,
            sizing: None,
            relocations: vec![],
        },
        Allocation {
            id: ADAPTER_SCALE_ALLOC_ID,
            name: "adapter.scale".to_string(),
            storage_class: StorageClass::RetainedStorage as i32,
            nbytes: 256,
            alignment: 256,
            sizing: None,
            relocations: vec![],
        },
    ];

    if include_span_b {
        let commit_b = compute_base_span_metadata_commitment(
            base,
            BASE_WEIGHT_ALLOC_ID,
            SPAN_B_OFFSET,
            SPAN_BYTES,
        )
        .expect("commit span B");
        spans.push(AdapterBaseSpan {
            base_allocation_id: BASE_WEIGHT_ALLOC_ID,
            byte_offset: SPAN_B_OFFSET,
            byte_length: SPAN_BYTES,
            base_payload_sha256: commit_b.to_vec(),
        });
        allocs.push(Allocation {
            id: ADAPTER_DELTA_B_ALLOC_ID,
            name: "adapter.delta_mlp".to_string(),
            storage_class: StorageClass::PersistentWeights as i32,
            nbytes: SPAN_BYTES,
            alignment: PAGE_SIZE_BYTES as u64,
            sizing: None,
            relocations: vec![],
        });
        graphs.extend([
            GraphContract {
                name: "begin_mlp".to_string(),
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
                arg_bindings: vec![],
                media_bucket_index: None,
                patch_target: "layer0.mlp".to_string(),
            },
            GraphContract {
                name: "acc_mlp".to_string(),
                kind: ProgramKind::PatchAccumulate as i32,
                batch_capacity: 1,
                token_capacity: 0,
                prefill_capacity: 0,
                draft_tokens: None,
                verify_tokens: None,
                packed_token_capacity: 0,
                state_rows_per_request: 0,
                inputs: vec![ValueBinding {
                    allocation_id: ADAPTER_SCALE_ALLOC_ID,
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
                arg_bindings: vec![],
                media_bucket_index: None,
                patch_target: "layer0.mlp".to_string(),
            },
            GraphContract {
                name: "commit_mlp".to_string(),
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
                arg_bindings: vec![],
                media_bucket_index: None,
                patch_target: "layer0.mlp".to_string(),
            },
        ]);
        programs.extend([
            SerializedProgram {
                name: "begin_mlp".to_string(),
                ops: vec![SymbolicOp::ComputeDispatch {
                    pipeline_idx: 0,
                    grid,
                    tg,
                    tg_mem_bytes: 0,
                    barrier_before: 2,
                    bindings: vec![
                        SymbolicArg::BufferOffset {
                            slot: 0,
                            allocation_id: BASE_WEIGHT_ALLOC_ID,
                            byte_offset: SPAN_B_OFFSET,
                        },
                        SymbolicArg::BufferOffset {
                            slot: 1,
                            allocation_id: STAGING_ALLOC_ID,
                            byte_offset: 0,
                        },
                    ],
                }],
            },
            SerializedProgram {
                name: "acc_mlp".to_string(),
                ops: vec![SymbolicOp::ComputeDispatch {
                    pipeline_idx: 1,
                    grid,
                    tg,
                    tg_mem_bytes: 0,
                    barrier_before: 2,
                    bindings: vec![
                        SymbolicArg::BufferOffset {
                            slot: 0,
                            allocation_id: STAGING_ALLOC_ID,
                            byte_offset: 0,
                        },
                        SymbolicArg::BufferOffset {
                            slot: 1,
                            allocation_id: ADAPTER_DELTA_B_ALLOC_ID,
                            byte_offset: 0,
                        },
                        SymbolicArg::BufferOffset {
                            slot: 2,
                            allocation_id: ADAPTER_SCALE_ALLOC_ID,
                            byte_offset: 0,
                        },
                    ],
                }],
            },
            SerializedProgram {
                name: "commit_mlp".to_string(),
                ops: vec![SymbolicOp::ComputeDispatch {
                    pipeline_idx: 2,
                    grid,
                    tg,
                    tg_mem_bytes: 0,
                    barrier_before: 2,
                    bindings: vec![
                        SymbolicArg::BufferOffset {
                            slot: 0,
                            allocation_id: STAGING_ALLOC_ID,
                            byte_offset: 0,
                        },
                        SymbolicArg::BufferOffset {
                            slot: 1,
                            allocation_id: BASE_WEIGHT_ALLOC_ID,
                            byte_offset: SPAN_B_OFFSET,
                        },
                    ],
                }],
            },
        ]);
    }

    let serving = ServingContract {
        model_id: format!("org/{name}"),
        identity: format!("{name}-v1"),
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
        graphs,
        startup_tuning: vec![],
        tensors: vec![],
        core_parameters: vec![],
        speculative: None,
        diffusion: None,
        adapter: Some(AdapterInfo {
            base_model_identity: base.serving.identity.clone(),
            adapter_name: name.to_string(),
            source_base_core_id: vec![],
            default_scale,
            staging_allocation_id: STAGING_ALLOC_ID,
            staging_nbytes: SPAN_BYTES,
        }),
        adapter_base_spans: spans,
        tiered_slabs: vec![],
        slab_staging_allocation_ids: vec![],
    };

    let contract = PreparedContract::new(serving, allocs, vec![]);
    contract.validate().expect("valid adapter contract");

    let bundle = SerializedProgramBundle {
        version: PROGRAM_BUNDLE_VERSION,
        pipelines: vec![
            PipelineSpec {
                fn_name: "patch_begin_stage_f32".to_string(),
                archive_label: "patch_begin_stage_f32".to_string(),
                req_threads_x: 0,
                support_icb: false,
            },
            PipelineSpec {
                fn_name: "patch_accumulate_f32".to_string(),
                archive_label: "patch_accumulate_f32".to_string(),
                req_threads_x: 0,
                support_icb: false,
            },
            PipelineSpec {
                fn_name: "patch_commit_f32".to_string(),
                archive_label: "patch_commit_f32".to_string(),
                req_threads_x: 0,
                support_icb: false,
            },
        ],
        programs,
    };

    (contract, bundle)
}

#[test]
fn e2e_dynamic_adapter_single_stacked_selective_restore_and_unload() {
    let tmp = make_temp_dir("lifecycle");
    let archive_path = tmp.join("adapter_patch.mtl4archive");
    compile_patch_archive(&archive_path);

    // Exact dyadic FP32 values so GPU FMA and CPU arithmetic agree bit-for-bit.
    let base_f32: Vec<f32> = (0..(BASE_ALLOC_BYTES as usize / 4))
        .map(|i| ((i % 32) as f32) * 0.25 + 1.0)
        .collect();
    let base_bytes = f32_vec_to_bytes(&base_f32);
    let mut host = InMemoryBaseHost::new(base_bytes.clone());

    let delta_a_qkv: Vec<f32> = (0..SPAN_ELEMS).map(|i| ((i % 16) as f32) * 0.5).collect();
    let delta_b_qkv: Vec<f32> = (0..SPAN_ELEMS)
        .map(|i| -(((i % 8) as f32) * 0.25))
        .collect();
    let delta_b_mlp: Vec<f32> = (0..SPAN_ELEMS).map(|i| ((i % 4) as f32) + 2.0).collect();

    let (contract_a, bundle_a) = build_staged_adapter(host.base_contract(), "adapter-a", 1.0, false);
    let (contract_b, bundle_b) = build_staged_adapter(host.base_contract(), "adapter-b", 0.5, true);

    let mut weights_a = HashMap::new();
    weights_a.insert(ADAPTER_DELTA_A_ALLOC_ID, f32_vec_to_bytes(&delta_a_qkv));

    let mut weights_b = HashMap::new();
    weights_b.insert(ADAPTER_DELTA_A_ALLOC_ID, f32_vec_to_bytes(&delta_b_qkv));
    weights_b.insert(ADAPTER_DELTA_B_ALLOC_ID, f32_vec_to_bytes(&delta_b_mlp));

    let mut ctrl = AdapterController::new();
    assert!(!ctrl.has_active_adapters());

    // 1. Apply single adapter [A] with scale_override = 0.5.
    let rep1 = ctrl
        .apply_cohort(
            &mut host,
            &[LoadedAdapterInput {
                contract: &contract_a,
                archive_path: &archive_path,
                program_bundle: &bundle_a,
                payload_source: &weights_a,
                scale_override: Some(0.5),
            }],
        )
        .expect("apply [A]");
    assert_eq!(rep1.adapters_applied, 1);
    assert_eq!(rep1.dirty_spans_restored, 0);
    assert_eq!(rep1.dirty_bytes_restored, 0);
    assert_eq!(rep1.targets_patched, 1);
    assert!(rep1.peak_transient_bytes > 0);
    assert_eq!(ctrl.active_adapter_names(), &["adapter-a".to_string()]);

    let got_a = host.read_f32_span(SPAN_A_OFFSET, SPAN_ELEMS);
    for i in 0..SPAN_ELEMS {
        let expected = base_f32[i] + 0.5 * delta_a_qkv[i];
        assert_eq!(got_a[i].to_bits(), expected.to_bits(), "step1 span A[{i}]");
    }
    // Span B & guard region remain completely untouched.
    assert_eq!(
        host.read_f32_span(SPAN_B_OFFSET, SPAN_ELEMS),
        base_f32[SPAN_ELEMS..2 * SPAN_ELEMS]
    );
    assert_eq!(
        host.read_f32_span(GUARD_OFFSET, SPAN_ELEMS),
        base_f32[2 * SPAN_ELEMS..3 * SPAN_ELEMS]
    );

    // 2. Apply stacked 2-adapter cohort [A (scale=1.0), B (default_scale=0.5)] sharing layer0.qkv
    //    plus B's disjoint layer0.mlp target.
    let rep2 = ctrl
        .apply_cohort(
            &mut host,
            &[
                LoadedAdapterInput {
                    contract: &contract_a,
                    archive_path: &archive_path,
                    program_bundle: &bundle_a,
                    payload_source: &weights_a,
                    scale_override: None, // default_scale = 1.0
                },
                LoadedAdapterInput {
                    contract: &contract_b,
                    archive_path: &archive_path,
                    program_bundle: &bundle_b,
                    payload_source: &weights_b,
                    scale_override: None, // default_scale = 0.5
                },
            ],
        )
        .expect("apply [A, B]");
    assert_eq!(rep2.adapters_applied, 2);
    assert_eq!(rep2.dirty_spans_restored, 1);
    assert_eq!(rep2.dirty_bytes_restored, SPAN_BYTES);
    assert_eq!(rep2.targets_patched, 2);
    assert_eq!(
        ctrl.active_adapter_names(),
        &["adapter-a".to_string(), "adapter-b".to_string()]
    );

    let got_a_stacked = host.read_f32_span(SPAN_A_OFFSET, SPAN_ELEMS);
    let got_b_stacked = host.read_f32_span(SPAN_B_OFFSET, SPAN_ELEMS);
    for i in 0..SPAN_ELEMS {
        let exp_a = base_f32[i] + 1.0 * delta_a_qkv[i] + 0.5 * delta_b_qkv[i];
        let exp_b = base_f32[SPAN_ELEMS + i] + 0.5 * delta_b_mlp[i];
        assert_eq!(
            got_a_stacked[i].to_bits(),
            exp_a.to_bits(),
            "step2 stacked span A[{i}]"
        );
        assert_eq!(
            got_b_stacked[i].to_bits(),
            exp_b.to_bits(),
            "step2 stacked span B[{i}]"
        );
    }
    assert_eq!(
        host.read_f32_span(GUARD_OFFSET, SPAN_ELEMS),
        base_f32[2 * SPAN_ELEMS..3 * SPAN_ELEMS]
    );

    // 3. Switch [A, B] -> [A]: selective dirty-span restore restores merged [0..8192), then patches A.
    let rep3 = ctrl
        .apply_cohort(
            &mut host,
            &[LoadedAdapterInput {
                contract: &contract_a,
                archive_path: &archive_path,
                program_bundle: &bundle_a,
                payload_source: &weights_a,
                scale_override: Some(0.25),
            }],
        )
        .expect("switch [A, B] -> [A]");
    assert_eq!(rep3.dirty_spans_restored, 1); // merged contiguous [0..4096) + [4096..8192) -> [0..8192)
    assert_eq!(rep3.dirty_bytes_restored, SPAN_BYTES * 2);
    assert_eq!(
        host.read_f32_span(SPAN_B_OFFSET, SPAN_ELEMS),
        base_f32[SPAN_ELEMS..2 * SPAN_ELEMS]
    );
    let got_a3 = host.read_f32_span(SPAN_A_OFFSET, SPAN_ELEMS);
    for i in 0..SPAN_ELEMS {
        let exp = base_f32[i] + 0.25 * delta_a_qkv[i];
        assert_eq!(got_a3[i].to_bits(), exp.to_bits(), "step3 span A[{i}]");
    }

    // 4. Unload via restore_all -> bit-exact restore to base with 0 B transient VRAM!
    let rep4 = ctrl.restore_all(&mut host).expect("restore_all");
    assert_eq!(rep4.adapters_applied, 0);
    assert_eq!(rep4.dirty_spans_restored, 1);
    assert_eq!(rep4.dirty_bytes_restored, SPAN_BYTES);
    assert_eq!(rep4.peak_transient_bytes, 0);
    assert!(!ctrl.has_active_adapters());
    assert!(ctrl.dirty_spans().is_empty());

    assert_eq!(
        &host.buffers[&BASE_WEIGHT_ALLOC_ID].as_bytes()[..base_bytes.len()],
        base_bytes.as_slice(),
        "unloaded base weights must be 100% bit-exact equal to original base"
    );

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn e2e_dynamic_adapter_security_guards_and_capacity_rejection() {
    let tmp = make_temp_dir("guards");
    let archive_path = tmp.join("adapter_guard.mtl4archive");
    compile_patch_archive(&archive_path);

    let base_bytes = vec![0x3Cu8; BASE_ALLOC_BYTES as usize];
    let mut host = InMemoryBaseHost::new(base_bytes.clone());
    let (good_contract, good_bundle) =
        build_staged_adapter(host.base_contract(), "guard-adapter", 1.0, false);

    let mut weights = HashMap::new();
    weights.insert(ADAPTER_DELTA_A_ALLOC_ID, vec![0u8; SPAN_BYTES as usize]);

    let mut ctrl = AdapterController::new();

    // 1. Wrong base_model_identity rejected before mutating base buffer.
    let mut wrong_id = good_contract.clone();
    wrong_id.serving.adapter.as_mut().unwrap().base_model_identity = "wrong-base-v9".to_string();
    let err = ctrl
        .apply_cohort(
            &mut host,
            &[LoadedAdapterInput {
                contract: &wrong_id,
                archive_path: &archive_path,
                program_bundle: &good_bundle,
                payload_source: &weights,
                scale_override: None,
            }],
        )
        .unwrap_err();
    assert!(err.to_string().contains("base_model_identity"));

    // 2. Tampered base_payload_sha256 rejected.
    let mut bad_sha = good_contract.clone();
    bad_sha.serving.adapter_base_spans[0].base_payload_sha256[0] ^= 0xFF;
    let err = ctrl
        .apply_cohort(
            &mut host,
            &[LoadedAdapterInput {
                contract: &bad_sha,
                archive_path: &archive_path,
                program_bundle: &good_bundle,
                payload_source: &weights,
                scale_override: None,
            }],
        )
        .unwrap_err();
    assert!(err.to_string().contains("commitment mismatch"));

    // 3. Relocation-overlapping span rejected.
    let mut reloc_overlap = good_contract.clone();
    reloc_overlap.serving.adapter_base_spans[0].byte_offset = RELOC_OFFSET - 64;
    reloc_overlap.serving.adapter_base_spans[0].byte_length = 256;
    let err = ctrl
        .apply_cohort(
            &mut host,
            &[LoadedAdapterInput {
                contract: &reloc_overlap,
                archive_path: &archive_path,
                program_bundle: &good_bundle,
                payload_source: &weights,
                scale_override: None,
            }],
        )
        .unwrap_err();
    assert!(err.to_string().contains("relocation"));

    // 4. Non-finite scale override rejected.
    let err = ctrl
        .apply_cohort(
            &mut host,
            &[LoadedAdapterInput {
                contract: &good_contract,
                archive_path: &archive_path,
                program_bundle: &good_bundle,
                payload_source: &weights,
                scale_override: Some(f32::NAN),
            }],
        )
        .unwrap_err();
    assert!(err.to_string().contains("finite"));

    // Base buffer remained 100% untouched across all rejected attempts.
    assert_eq!(
        &host.buffers[&BASE_WEIGHT_ALLOC_ID].as_bytes()[..base_bytes.len()],
        base_bytes.as_slice()
    );
    assert!(!ctrl.has_active_adapters());

    // 5. plan_serving_capacity rejects adapter cores with AdapterController guidance.
    let dev_info = host.device().info().expect("device info");
    let err = plan_serving_capacity(
        &good_contract.serving,
        &[],
        &dev_info,
        0,
        0,
        &ModelLoadConfig::default(),
        DeviceMemoryTopology::InteractiveUnified,
    )
    .unwrap_err();
    assert!(
        err.to_string().contains("AdapterController"),
        "unexpected plan_serving_capacity error: {err}"
    );

    // 6. Poisoned controller rejects subsequent apply_cohort and restore_all fail-closed.
    ctrl.inject_fault("simulated fault");
    assert!(matches!(
        ctrl.apply_cohort(&mut host, &[]),
        Err(ForgeError::Poisoned(_))
    ));
    assert!(matches!(
        ctrl.restore_all(&mut host),
        Err(ForgeError::Poisoned(_))
    ));

    let _ = fs::remove_dir_all(&tmp);
}
