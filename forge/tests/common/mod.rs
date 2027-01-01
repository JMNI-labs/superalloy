//! Shared test helpers for `superalloy-forge` Metal 4 end-to-end integration tests.
//!
//! New integration test files (`forge/tests/e2e_<feature>.rs`) can declare `mod common;`
//! and reuse these temp-directory guards, signed `.mtl4archive` ingot builders, `.ple`
//! fixture writers, and Prometheus metric parsers without appending to `e2e_metal4_runtime.rs`.

#![allow(dead_code)]

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use ed25519_dalek::SigningKey;
use superalloy_forge::frontend::{ChatTemplate, NativeTokenizer};
use superalloy_forge::program_format::{
    PipelineSpec, SerializedProgram, SerializedProgramBundle, SymbolicArg, SymbolicOp,
    PROGRAM_BUNDLE_VERSION,
};
use superalloy_forge::{
    EngineConfig, EngineHandle, ModelLoadConfig, NativeModel, ALLOC_COMPLETION_RECORDS,
    ALLOC_FRAME_INDEX, ALLOC_SUBMISSION_SEQUENCE,
};
use superalloy_ingot::proto::*;
use superalloy_ingot::{
    encode_executable, sha256_bytes, sign_protected_core, write_packed_ingot, NamedPayload,
    PublisherProfile, PublisherTrustStore, VerifiedCore, SUPPORTED_PAYLOAD_FORMAT_VERSION,
};
use superalloy_quench::Device;

#[allow(unused_imports)]
pub use wave6_test_helpers::{
    base_wave6_allocations, base_wave6_serving_contract, compile_test_mtl4_archive,
    make_retained_alloc, make_skewed_bf16, make_skewed_fp8, run_wave6_engine_prompt,
    sign_and_write_test_ingot, wave6_disk_load_config, write_test_ple_table,
};

static SEQ: AtomicU64 = AtomicU64::new(0);

pub fn temp_dir(tag: &str) -> PathBuf {
    let id = SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "superalloy_forge_test_{}_{}_{}",
        std::process::id(),
        tag,
        id
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

pub struct TempCleanup(pub PathBuf);
impl Drop for TempCleanup {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// Real MSL 4.1 test kernels compiled strictly during test-fixture creation into an `.mtl4archive`.
/// Runtime serving (`superalloy-forge`) NEVER sees this source and NEVER invokes `QuenchCompiler`.
pub const TEST_FIXTURE_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

kernel void startup_tune_probe(
    device uint* tuned_out [[buffer(0)]],
    device int* status_out [[buffer(1)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid == 0) {
        tuned_out[0] = 0x5A5A1234u;
        status_out[0] = 0;
    }
}

// Synthetic ABI 6 serving kernel writing valid `int64[2, C, 16 + T]` completion records
// directly on the M5 Pro GPU using the relocated weights table (containing our token script)
// and per-lane request metadata.
kernel void synthetic_step(
    device const uint* token_script [[buffer(0)]],
    device const int* frame_index_buf [[buffer(1)]],
    device const long* submission_seq_buf [[buffer(2)]],
    device const int* request_slots [[buffer(3)]],
    device const long* request_gens [[buffer(4)]],
    device long* completion_records [[buffer(5)]],
    device uint* scratch_buf [[buffer(6)]],
    device ulong* step_counters [[buffer(7)]],
    uint tid [[thread_position_in_grid]])
{
    // C = 4, T = 8 -> stride = 24 int64 words per lane, 96 words per frame.
    const uint C = 4u;
    const uint T = 8u;
    const uint STRIDE = 16u + T;
    if (tid >= C) return;

    // Exercise scratch writes (never reading uninitialized scratch; safe under 0x7FC0_DEAD poison).
    scratch_buf[tid] = tid + 1u;

    int frame = frame_index_buf[0] & 1;
    long seq = submission_seq_buf[0];
    int slot = request_slots[tid];
    long gen = request_gens[tid];

    uint base = (uint(frame) * C + tid) * STRIDE;
    for (uint i = 0; i < STRIDE; ++i) {
        completion_records[base + i] = 0;
    }

    if (slot <= 0) {
        completion_records[base + 5] = 0; // Inactive
        completion_records[base + 12] = -1;
        completion_records[base + 13] = -1;
        return;
    }

    // Read scripted token count & tokens from `token_script` (format: [len, tok0, tok1, ...]).
    uint script_len = token_script[0];
    ulong counter = step_counters[tid];
    // Reset counter if generation changed (stored in upper half of step_counters[C + tid]).
    if (step_counters[C + tid] != ulong(gen)) {
        counter = 0;
        step_counters[C + tid] = ulong(gen);
    }

    uint tok_idx = uint(counter % max(script_len, 1u));
    uint tok = token_script[1u + tok_idx];
    counter += 1;
    step_counters[tid] = counter;

    long status = (counter >= ulong(script_len)) ? 2 : 1; // StoppedEos when script finishes, else Running

    completion_records[base + 0] = gen;
    completion_records[base + 1] = seq;
    completion_records[base + 2] = long(counter);
    completion_records[base + 3] = long(counter);
    completion_records[base + 4] = long(tok);
    completion_records[base + 5] = status;
    completion_records[base + 6] = 0;  // error_code
    completion_records[base + 7] = 0;  // reserved_7
    completion_records[base + 8] = 1;  // emitted_count
    completion_records[base + 9] = 0;  // offered_drafts
    completion_records[base + 10] = 0; // accepted_drafts
    completion_records[base + 11] = 0; // copy_offered_mask
    completion_records[base + 12] = -1; // contract_reserved
    completion_records[base + 13] = -1; // draft_cache_consumed
    completion_records[base + 14] = 0;  // reserved_14
    completion_records[base + 15] = 1;  // verification_width
    completion_records[base + 16] = long(tok);
    for (uint k = 1; k < T; ++k) {
        completion_records[base + 16 + k] = -1;
    }
}
"#;

/// Build a real signed packed `ingot` on disk with a real compiled MSL 4.1 `.mtl4archive`.
pub fn build_real_metal4_ingot(
    dir: &Path,
    script_bytes: &[u8],
) -> (PathBuf, PublisherTrustStore, String) {
    // 1. Compile real MSL 4.1 archive via `quench::Compiler` (preparation phase ONLY).
    let dev = Device::open(0).expect("Metal 4 device required on M5 Pro");
    let comp = dev.create_compiler(true).expect("create compiler");
    let lib = comp
        .compile_library(TEST_FIXTURE_MSL, None)
        .expect("compile MSL 4.1 fixture");
    let _p0 = comp
        .build_pipeline(&lib, "startup_tune_probe", "startup_tune_probe", 0, false)
        .expect("build startup_tune_probe");
    let _p1 = comp
        .build_pipeline(&lib, "synthetic_step", "synthetic_step", 0, false)
        .expect("build synthetic_step");
    let archive_tmp = dir.join("fixture.mtl4archive");
    comp.flush_archive(&archive_tmp).expect("flush archive");
    let archive_bytes = fs::read(&archive_tmp).expect("read archive");

    // 2. Build token script payload (16 KiB-aligned weight tensor).
    // Layout: u32 script_len, followed by u32 token IDs (each byte of `script_bytes` is its byte token ID).
    let mut weight_buf = vec![0u8; 16_384];
    let len_u32 = script_bytes.len() as u32;
    weight_buf[0..4].copy_from_slice(&len_u32.to_le_bytes());
    for (i, &b) in script_bytes.iter().enumerate() {
        let off = 4 + i * 4;
        weight_buf[off..off + 4].copy_from_slice(&u32::from(b).to_le_bytes());
    }
    let weight_id = sha256_bytes(&weight_buf);

    // 3. Encode `.mtl4archive` and `SerializedProgramBundle` as signed `ExecutableResource`s.
    let enc_archive =
        encode_executable(1, ExecutableKind::Mtl4Archive, &archive_bytes).expect("encode archive");

    // Allocation IDs:
    // 1: PersistentWeights (token_script, 16 KiB)
    // 2: RetainedStorage (executor.frame_index, 256 B)
    // 3: RetainedStorage (executor.submission_sequence, 256 B)
    // 4: RetainedStorage (request_slots, 256 B)
    // 5: RetainedStorage (request_gens, 256 B)
    // 6: RetainedStorage (executor.completion_records, 2 * 4 * 24 * 8 = 1536 -> 4096 B)
    // 7: ScratchArena (scratch, 16 KiB)
    // 8: RetainedStorage (step_counters, 1024 B)
    // 9: RetainedStorage (dynamic STATE_ROWS, unit 1024 B)
    // 10: RetainedStorage (dynamic KV_PAGES K plane, unit 4096 B)
    // 11: RetainedStorage (dynamic KV_PAGES V plane, unit 4096 B)
    // 12: RetainedStorage (startup_tune output, 256 B)
    // 13: RetainedStorage (startup_tune status, 256 B)
    // 14: RetainedStorage (relocation_table, 256 B — patched via TypedRelocation to alloc 1!)
    // 15: RetainedStorage (grammar_mask, 256 B)
    let step_bindings = vec![
        SymbolicArg::BufferOffset { slot: 0, allocation_id: 1, byte_offset: 0 },
        SymbolicArg::BufferOffset { slot: 1, allocation_id: 2, byte_offset: 0 },
        SymbolicArg::BufferOffset { slot: 2, allocation_id: 3, byte_offset: 0 },
        SymbolicArg::BufferOffset { slot: 3, allocation_id: 4, byte_offset: 0 },
        SymbolicArg::BufferOffset { slot: 4, allocation_id: 5, byte_offset: 0 },
        SymbolicArg::BufferOffset { slot: 5, allocation_id: 6, byte_offset: 0 },
        SymbolicArg::BufferOffset { slot: 6, allocation_id: 7, byte_offset: 0 },
        SymbolicArg::BufferOffset { slot: 7, allocation_id: 8, byte_offset: 0 },
    ];
    let step_op = SymbolicOp::ComputeDispatch {
        pipeline_idx: 1,
        grid: [1, 1, 1],
        tg: [4, 1, 1],
        tg_mem_bytes: 0,
        barrier_before: 0,
        bindings: step_bindings,
    };

    let bundle = SerializedProgramBundle {
        version: PROGRAM_BUNDLE_VERSION,
        pipelines: vec![
            PipelineSpec {
                fn_name: "startup_tune_probe".to_string(),
                archive_label: "startup_tune_probe".to_string(),
                req_threads_x: 0,
                support_icb: false,
            },
            PipelineSpec {
                fn_name: "synthetic_step".to_string(),
                archive_label: "synthetic_step".to_string(),
                req_threads_x: 0,
                support_icb: false,
            },
        ],
        programs: vec![
            SerializedProgram {
                name: "tune_startup".to_string(),
                ops: vec![SymbolicOp::ComputeDispatch {
                    pipeline_idx: 0,
                    grid: [1, 1, 1],
                    tg: [1, 1, 1],
                    tg_mem_bytes: 0,
                    barrier_before: 0,
                    bindings: vec![
                        SymbolicArg::BufferOffset { slot: 0, allocation_id: 12, byte_offset: 0 },
                        SymbolicArg::BufferOffset { slot: 1, allocation_id: 13, byte_offset: 0 },
                    ],
                }],
            },
            SerializedProgram {
                name: "terminal_prefill_256".to_string(),
                ops: vec![step_op.clone()],
            },
            SerializedProgram {
                name: "decode_b1".to_string(),
                ops: vec![step_op.clone()],
            },
            SerializedProgram {
                name: "decode_b4".to_string(),
                ops: vec![step_op],
            },
        ],
    };
    let bundle_bytes = bundle.to_bytes().expect("serialize program bundle");
    let enc_prog =
        encode_executable(2, ExecutableKind::Program, &bundle_bytes).expect("encode program");

    let common_inputs = vec![
        ValueBinding {
            allocation_id: 2,
            byte_offset: 0,
            source: ValueSource::FrameIndex as i32,
            indexing: InputIndexing::Scalar as i32,
            value_offset: 0,
            padding: 0,
            core_parameter_index: 0,
            embedding_table_id: 0,
        },
        ValueBinding {
            allocation_id: 3,
            byte_offset: 0,
            source: ValueSource::SubmissionSequence as i32,
            indexing: InputIndexing::Scalar as i32,
            value_offset: 0,
            padding: 0,
            core_parameter_index: 0,
            embedding_table_id: 0,
        },
        ValueBinding {
            allocation_id: 4,
            byte_offset: 0,
            source: ValueSource::RequestSlot as i32,
            indexing: InputIndexing::ActiveRow as i32,
            value_offset: 0,
            padding: 0,
            core_parameter_index: 0,
            embedding_table_id: 0,
        },
        ValueBinding {
            allocation_id: 5,
            byte_offset: 0,
            source: ValueSource::RequestGeneration as i32,
            indexing: InputIndexing::ActiveRow as i32,
            value_offset: 0,
            padding: 0,
            core_parameter_index: 0,
            embedding_table_id: 0,
        },
        ValueBinding {
            allocation_id: 15,
            byte_offset: 0,
            source: ValueSource::GrammarMask as i32,
            indexing: InputIndexing::ActiveRow as i32,
            value_offset: 0,
            padding: 0,
            core_parameter_index: 0,
            embedding_table_id: 0,
        },
        ValueBinding {
            allocation_id: 16,
            byte_offset: 0,
            source: ValueSource::CoreParameter as i32,
            indexing: InputIndexing::ActiveRow as i32,
            value_offset: 0,
            padding: 0,
            core_parameter_index: 0,
            embedding_table_id: 0,
        },
    ];

    let serving = ServingContract {
        model_id: "org/synthetic-metal4-test".to_string(),
        identity: "synthetic-metal4-v1".to_string(),
        execution_abi: 6,
        model_contract_version: 3,
        payload_format_version: SUPPORTED_PAYLOAD_FORMAT_VERSION,
        vocab: Some(VocabContract {
            vocabulary: 512,
            input_vocabulary: 512,
            eos_token_ids: vec![256],
            rejected_tokens: vec![],
        }),
        sampling_defaults: Some(DefaultSamplingParameters {
            seed: Some(42),
            temperature: 0.7,
            top_k: 40,
            top_p: 0.95,
            min_p: 0.0,
            repetition_penalty: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            ranges: Some(SamplingRanges {
                temperature: Some(SamplingFloatRange {
                    min: Some(0.05),
                    max: Some(2.0),
                }),
                top_k: Some(SamplingIntRange {
                    min: Some(0),
                    max: Some(128),
                }),
                top_p: Some(SamplingFloatRange {
                    min: Some(0.1),
                    max: Some(1.0),
                }),
                min_p: None,
                repetition_penalty: None,
                presence_penalty: None,
                frequency_penalty: None,
            }),
        }),
        vision: Some(VisionCapacity::text_only()),
        frontend: Some(FrontendContract {
            tools: Some(ToolParser {
                kind: ToolParserKind::XmlFunctionCall as i32,
                wrapping_newlines: 1,
                tag_separator: "\n".to_string(),
                ..ToolParser::default()
            }),
            reasoning: Some(ReasoningParser {
                kind: ReasoningParserKind::ThinkTags as i32,
                open: "<think>".to_string(),
                close: "</think>".to_string(),
                wrapping_newlines: 1,
                terminal_markers: vec![],
            }),
            image_preprocessor: None,
            image_layout: None,
            position_dimensions: 1,
            assistant_marker: "<|im_start|>assistant\n".to_string(),
            message_end_markers: vec!["<|im_end|>".to_string()],
            supported_reasoning_efforts: Vec::new(),
            default_reasoning_effort: String::new(),
        }),
        cache_geometry: Some(CacheGeometry {
            page_tokens: 64,
            planes: vec![
                PagePlane {
                    name: "kv.layer0.k".to_string(),
                    unit_bytes: 4096,
                },
                PagePlane {
                    name: "kv.layer0.v".to_string(),
                    unit_bytes: 4096,
                },
            ],
            row_plane_name: "continuation.rows".to_string(),
            row_bytes: 1024,
        }),
        continuation: Some(ContinuationLayout {
            row_bytes: 1024,
            regions: vec![StateRegion {
                name: "final_hidden".to_string(),
                offset_bytes: 0,
                size_bytes: 1024,
            }],
            state_rows_per_request: 1,
        }),
        max_active: 4,
        max_sequence_tokens: 4096,
        prefill_chunk_size: 256,
        page_tokens: 64,
        completion_token_capacity: 0, // resolves to 8
        reserve_bytes: Some(64 * 1024 * 1024),
        embedding_tables: vec![],
        graphs: vec![
            GraphContract {
                name: "terminal_prefill_256".to_string(),
                kind: ProgramKind::TerminalPrefill as i32,
                batch_capacity: 1,
                token_capacity: 256,
                prefill_capacity: 0,
                draft_tokens: None,
                verify_tokens: None,
                packed_token_capacity: 0,
                state_rows_per_request: 1,
                inputs: common_inputs.clone(),
                state: vec![],
                draft_cursor: None,
                embedding_tables: vec![],
                tuned_bindings: vec![],
                arg_bindings: vec![],
            },
            GraphContract {
                name: "decode_b1".to_string(),
                kind: ProgramKind::Decode as i32,
                batch_capacity: 1,
                token_capacity: 1,
                prefill_capacity: 0,
                draft_tokens: None,
                verify_tokens: None,
                packed_token_capacity: 0,
                state_rows_per_request: 1,
                inputs: common_inputs.clone(),
                state: vec![],
                draft_cursor: None,
                embedding_tables: vec![],
                tuned_bindings: vec![TunedBinding {
                    allocation_id: 12,
                    tuning_program: "tune_startup".to_string(),
                }],
                arg_bindings: vec![],
            },
            GraphContract {
                name: "decode_b4".to_string(),
                kind: ProgramKind::Decode as i32,
                batch_capacity: 4,
                token_capacity: 1,
                prefill_capacity: 0,
                draft_tokens: None,
                verify_tokens: None,
                packed_token_capacity: 0,
                state_rows_per_request: 1,
                inputs: common_inputs,
                state: vec![],
                draft_cursor: None,
                embedding_tables: vec![],
                tuned_bindings: vec![],
                arg_bindings: vec![],
            },
        ],
        startup_tuning: vec![StartupTuningProgram {
            name: "tune_startup".to_string(),
            output_allocations: vec![12],
            status_allocation_id: 13,
            status_offset: 0,
        }],
        tensors: vec![],
        core_parameters: vec![CoreParameterSpec {
            name: "steering_scale".to_string(),
            default_value: 0.0,
            min_value: 0.0,
            max_value: 1.0,
            affects_prefix_cache: true,
            parameter_index: 0,
        }],
        speculative: None,
    };

    let allocations = vec![
        Allocation {
            id: 1,
            name: "weights.script".to_string(),
            storage_class: StorageClass::PersistentWeights as i32,
            nbytes: 16_384,
            alignment: 16_384,
            sizing: None,
            relocations: vec![],
        },
        Allocation {
            id: 2,
            name: ALLOC_FRAME_INDEX.to_string(),
            storage_class: StorageClass::RetainedStorage as i32,
            nbytes: 256,
            alignment: 256,
            sizing: None,
            relocations: vec![],
        },
        Allocation {
            id: 3,
            name: ALLOC_SUBMISSION_SEQUENCE.to_string(),
            storage_class: StorageClass::RetainedStorage as i32,
            nbytes: 256,
            alignment: 256,
            sizing: None,
            relocations: vec![],
        },
        Allocation {
            id: 4,
            name: "retained.request_slots".to_string(),
            storage_class: StorageClass::RetainedStorage as i32,
            nbytes: 256,
            alignment: 256,
            sizing: None,
            relocations: vec![],
        },
        Allocation {
            id: 5,
            name: "retained.request_gens".to_string(),
            storage_class: StorageClass::RetainedStorage as i32,
            nbytes: 256,
            alignment: 256,
            sizing: None,
            relocations: vec![],
        },
        Allocation {
            id: 6,
            name: ALLOC_COMPLETION_RECORDS.to_string(),
            storage_class: StorageClass::RetainedStorage as i32,
            nbytes: 4096,
            alignment: 256,
            sizing: None,
            relocations: vec![],
        },
        Allocation {
            id: 7,
            name: "scratch.arena".to_string(),
            storage_class: StorageClass::ScratchArena as i32,
            nbytes: 16_384,
            alignment: 256,
            sizing: None,
            relocations: vec![],
        },
        Allocation {
            id: 8,
            name: "retained.step_counters".to_string(),
            storage_class: StorageClass::RetainedStorage as i32,
            nbytes: 1024,
            alignment: 256,
            sizing: None,
            relocations: vec![],
        },
        Allocation {
            id: 9,
            name: "continuation.rows".to_string(),
            storage_class: StorageClass::RetainedStorage as i32,
            nbytes: 0,
            alignment: 256,
            sizing: Some(DynamicSizing {
                group: DynamicCapacityGroup::StateRows as i32,
                unit_bytes: 1024,
                maximum: 64,
            }),
            relocations: vec![],
        },
        Allocation {
            id: 10,
            name: "kv.layer0.k".to_string(),
            storage_class: StorageClass::RetainedStorage as i32,
            nbytes: 0,
            alignment: 16_384,
            sizing: Some(DynamicSizing {
                group: DynamicCapacityGroup::KvPages as i32,
                unit_bytes: 4096,
                maximum: 1024,
            }),
            relocations: vec![],
        },
        Allocation {
            id: 11,
            name: "kv.layer0.v".to_string(),
            storage_class: StorageClass::RetainedStorage as i32,
            nbytes: 0,
            alignment: 16_384,
            sizing: Some(DynamicSizing {
                group: DynamicCapacityGroup::KvPages as i32,
                unit_bytes: 4096,
                maximum: 1024,
            }),
            relocations: vec![],
        },
        Allocation {
            id: 12,
            name: "retained.tuned_out".to_string(),
            storage_class: StorageClass::RetainedStorage as i32,
            nbytes: 256,
            alignment: 256,
            sizing: None,
            relocations: vec![],
        },
        Allocation {
            id: 13,
            name: "retained.tune_status".to_string(),
            storage_class: StorageClass::RetainedStorage as i32,
            nbytes: 256,
            alignment: 256,
            sizing: None,
            relocations: vec![],
        },
        Allocation {
            id: 14,
            name: "retained.reloc_table".to_string(),
            storage_class: StorageClass::RetainedStorage as i32,
            nbytes: 256,
            alignment: 256,
            sizing: None,
            relocations: vec![TypedRelocation {
                offset: 0,
                target_allocation_id: 1,
                target_offset: 64,
                kind: RelocationKind::GpuAddress64 as i32,
            }],
        },
        Allocation {
            id: 15,
            name: "retained.grammar_mask".to_string(),
            storage_class: StorageClass::RetainedStorage as i32,
            nbytes: 256,
            alignment: 256,
            sizing: None,
            relocations: vec![],
        },
        Allocation {
            id: 16,
            name: "retained.core_parameters".to_string(),
            storage_class: StorageClass::RetainedStorage as i32,
            nbytes: 256,
            alignment: 256,
            sizing: None,
            relocations: vec![],
        },
    ];

    let rank_body = RankBody {
        rank: 0,
        deployment_id: "apple10-tp1".to_string(),
        allocations,
        initializers: vec![Initializer {
            allocation_id: 1,
            destination_offset: 0,
            source: Some(PayloadUse {
                slice: Some(PayloadSlice {
                    payload_id: weight_id.to_vec(),
                    offset: 0,
                    nbytes: 16_384,
                }),
                role: PayloadRole::Weights as i32,
            }),
        }],
        payloads: vec![
            PayloadDescriptor {
                id: weight_id.to_vec(),
                nbytes: weight_buf.len() as u64,
            },
            PayloadDescriptor {
                id: enc_archive.payload_id.to_vec(),
                nbytes: enc_archive.compressed_bytes.len() as u64,
            },
            PayloadDescriptor {
                id: enc_prog.payload_id.to_vec(),
                nbytes: enc_prog.compressed_bytes.len() as u64,
            },
        ],
        resources: vec![enc_archive.resource, enc_prog.resource],
    };

    let dep_body = DeploymentBody {
        deployment_id: "apple10-tp1".to_string(),
        tensor_parallel: 1,
        contract: Some(serving),
        payloads: vec![],
        ranks: vec![],
    };

    let namespace = "superalloy-test".to_string();
    let core_body = CoreBody {
        format_version: SUPPORTED_PAYLOAD_FORMAT_VERSION,
        core_id: vec![0x55; 32],
        model_identity: "synthetic-metal4-v1".to_string(),
        hardware_identity: "apple10".to_string(),
        publisher: Some(PublisherMetadata {
            namespace: namespace.clone(),
            official_source: "https://example.invalid/superalloy-test/synthetic".to_string(),
            development: true,
            license_name: "Apache-2.0".to_string(),
            license_link: "https://www.apache.org/licenses/LICENSE-2.0".to_string(),
            ranks: 1,
        }),
        payloads: vec![],
        assets: vec![],
        deployments: vec![],
    };

    let key = SigningKey::from_bytes(&[0x2Au8; 32]);
    let protected =
        sign_protected_core(&key, core_body, vec![(dep_body, vec![rank_body])]).expect("sign");

    let ingot_path = dir.join("synthetic.safetensors");
    write_packed_ingot(
        &ingot_path,
        &protected,
        vec!["apple10-tp1".to_string()],
        &[
            NamedPayload {
                payload_id: weight_id,
                directory_rel_path: String::new(),
                packed_tensor_name: "weights.script".to_string(),
                bytes: &weight_buf,
            },
            NamedPayload {
                payload_id: enc_archive.payload_id,
                directory_rel_path: String::new(),
                packed_tensor_name: "exec.archive".to_string(),
                bytes: &enc_archive.compressed_bytes,
            },
            NamedPayload {
                payload_id: enc_prog.payload_id,
                directory_rel_path: String::new(),
                packed_tensor_name: "exec.program".to_string(),
                bytes: &enc_prog.compressed_bytes,
            },
        ],
    )
    .expect("write_packed_ingot");

    let mut trust = PublisherTrustStore::new();
    trust
        .add_profile(PublisherProfile {
            name: "Local Test".to_string(),
            namespace: namespace.clone(),
            public_key: key.verifying_key().to_bytes(),
            development: true,
        })
        .expect("add profile");

    (ingot_path, trust, namespace)
}

pub fn parse_prometheus_metric(body: &str, name: &str) -> Option<u64> {
    for line in body.lines() {
        if let Some(rest) = line.strip_prefix(name) {
            if let Some(val_str) = rest.strip_prefix(' ') {
                if let Ok(v) = val_str.trim().parse::<u64>() {
                    return Some(v);
                }
            }
        }
    }
    None
}

/// Real MSL 4.1 kernel verifying GPU-side autoregressive state propagation AND strict monotonic
/// `decode_positions` / `consumed_tokens` validation across overlapped 2-frame Metal 4 pipelining!
///
/// If CPU ever stages a stale or duplicate position under `inflight == 2`, this kernel reports
/// ABI 6 `CompletionStatus::Error` (`error_code = 42`), permanently poisoning the executor and
/// failing the test immediately!
pub const PIPELINED_DECODE_CHECK_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

kernel void pipelined_step(
    device const uint* token_script     [[buffer(0)]],
    device const int* frame_index_buf   [[buffer(1)]],
    device const long* submission_seq   [[buffer(2)]],
    device const int* request_slots     [[buffer(3)]],
    device const long* request_gens     [[buffer(4)]],
    device const int* decode_positions  [[buffer(5)]],
    device const long* consumed_tokens  [[buffer(6)]],
    device const int* query_lengths     [[buffer(7)]],
    device long* completion_records     [[buffer(8)]],
    device uint* scratch_buf            [[buffer(9)]],
    device ulong* step_state            [[buffer(10)]],
    uint tid                            [[thread_position_in_grid]])
{
    const uint C = 4u;
    const uint T = 8u;
    const uint STRIDE = 16u + T;
    if (tid >= C) return;

    // Exercise scratch writes (safe under 0x7FC0_DEAD poison_scratch).
    scratch_buf[tid] = tid + 1u;

    int frame = frame_index_buf[0] & 1;
    long seq = submission_seq[0];
    int slot = request_slots[tid];
    long gen = request_gens[tid];

    uint base = (uint(frame) * C + tid) * STRIDE;
    for (uint i = 0; i < STRIDE; ++i) {
        completion_records[base + i] = 0;
    }
    completion_records[base + 1] = seq;
    completion_records[base + 4] = -1;
    completion_records[base + 5] = 0; // Inactive
    completion_records[base + 12] = -1;
    completion_records[base + 13] = -1;
    for (uint k = 0; k < T; ++k) {
        completion_records[base + 16 + k] = -1;
    }

    if (slot <= 0) return;

    // State per slot (`slot - 1`): [gen, emitted_count, expected_next_pos, last_tok]
    uint sidx = uint(slot - 1) % C;
    uint sb = sidx * 4u;
    bool is_new = (step_state[sb + 0u] != ulong(gen));
    ulong emitted = is_new ? 0ull : step_state[sb + 1u];
    long expected_pos = is_new ? 0l : long(step_state[sb + 2u]);

    long err_code = 0;
    if (is_new) {
        // TerminalPrefill: query_lengths[0] is prompt length P; next Decode step MUST start at pos == P.
        int qlen = max(query_lengths[tid], 1);
        expected_pos = long(qlen);
    } else {
        // Decode step: verify host-projected decode_positions[tid] and consumed_tokens[tid]
        // advance strictly monotonically (+1 per pipelined frame) without stale duplicates!
        int staged_pos = decode_positions[tid];
        long staged_cons = consumed_tokens[tid];
        if (long(staged_pos) != expected_pos || staged_cons != expected_pos) {
            err_code = 42;
        }
        expected_pos += 1;
    }

    uint script_len = max(token_script[0], 1u);
    uint tok_idx = uint(emitted % ulong(script_len));
    uint tok = token_script[1u + tok_idx];
    emitted += 1ull;

    step_state[sb + 0u] = ulong(gen);
    step_state[sb + 1u] = emitted;
    step_state[sb + 2u] = ulong(expected_pos);
    step_state[sb + 3u] = ulong(tok);

    long status = (err_code != 0)
        ? 4 // Error (poisons executor if position projection ever fails!)
        : ((emitted >= ulong(script_len)) ? 2 : 1); // StoppedEos when script finishes, else Running

    completion_records[base + 0] = gen;
    completion_records[base + 1] = seq;
    completion_records[base + 2] = expected_pos;
    completion_records[base + 3] = long(emitted);
    completion_records[base + 4] = long(tok);
    completion_records[base + 5] = status;
    completion_records[base + 6] = err_code;
    completion_records[base + 7] = 0;
    completion_records[base + 8] = 1;
    completion_records[base + 9] = 0;
    completion_records[base + 10] = 0;
    completion_records[base + 11] = 0;
    completion_records[base + 12] = -1;
    completion_records[base + 13] = -1;
    completion_records[base + 14] = 0;
    completion_records[base + 15] = 1;
    completion_records[base + 16] = long(tok);
}
"#;

pub fn build_pipelined_metal4_ingot(
    dir: &Path,
    script_bytes: &[u8],
) -> (PathBuf, PublisherTrustStore, String) {
    let dev = Device::open(0).expect("Metal 4 device required");
    let comp = dev.create_compiler(true).expect("create compiler");
    let lib = comp
        .compile_library(PIPELINED_DECODE_CHECK_MSL, None)
        .expect("compile pipelined MSL 4.1 fixture");
    let _p0 = comp
        .build_pipeline(&lib, "pipelined_step", "pipelined_step", 0, false)
        .expect("build pipelined_step");
    let archive_tmp = dir.join("pipelined.mtl4archive");
    comp.flush_archive(&archive_tmp).expect("flush archive");
    let archive_bytes = fs::read(&archive_tmp).expect("read archive");

    let mut weight_buf = vec![0u8; 16_384];
    weight_buf[0..4].copy_from_slice(&(script_bytes.len() as u32).to_le_bytes());
    for (i, &b) in script_bytes.iter().enumerate() {
        let off = 4 + i * 4;
        weight_buf[off..off + 4].copy_from_slice(&u32::from(b).to_le_bytes());
    }
    let weight_id = sha256_bytes(&weight_buf);
    let enc_archive =
        encode_executable(1, ExecutableKind::Mtl4Archive, &archive_bytes).expect("encode archive");

    let step_op = SymbolicOp::ComputeDispatch {
        pipeline_idx: 0,
        grid: [1, 1, 1],
        tg: [4, 1, 1],
        tg_mem_bytes: 0,
        barrier_before: 0,
        bindings: vec![
            SymbolicArg::BufferOffset { slot: 0, allocation_id: 1, byte_offset: 0 },
            SymbolicArg::BufferOffset { slot: 1, allocation_id: 2, byte_offset: 0 },
            SymbolicArg::BufferOffset { slot: 2, allocation_id: 3, byte_offset: 0 },
            SymbolicArg::BufferOffset { slot: 3, allocation_id: 4, byte_offset: 0 },
            SymbolicArg::BufferOffset { slot: 4, allocation_id: 5, byte_offset: 0 },
            SymbolicArg::BufferOffset { slot: 5, allocation_id: 12, byte_offset: 0 },
            SymbolicArg::BufferOffset { slot: 6, allocation_id: 13, byte_offset: 0 },
            SymbolicArg::BufferOffset { slot: 7, allocation_id: 14, byte_offset: 0 },
            SymbolicArg::BufferOffset { slot: 8, allocation_id: 6, byte_offset: 0 },
            SymbolicArg::BufferOffset { slot: 9, allocation_id: 7, byte_offset: 0 },
            SymbolicArg::BufferOffset { slot: 10, allocation_id: 8, byte_offset: 0 },
        ],
    };

    let bundle = SerializedProgramBundle {
        version: PROGRAM_BUNDLE_VERSION,
        pipelines: vec![PipelineSpec {
            fn_name: "pipelined_step".to_string(),
            archive_label: "pipelined_step".to_string(),
            req_threads_x: 0,
            support_icb: false,
        }],
        programs: vec![
            SerializedProgram {
                name: "terminal_prefill_256".to_string(),
                ops: vec![step_op.clone()],
            },
            SerializedProgram {
                name: "decode_b1".to_string(),
                ops: vec![step_op.clone()],
            },
            SerializedProgram {
                name: "decode_b4".to_string(),
                ops: vec![step_op],
            },
        ],
    };
    let enc_prog = encode_executable(
        2,
        ExecutableKind::Program,
        &bundle.to_bytes().expect("serialize bundle"),
    )
    .expect("encode program");

    let vb = |allocation_id: u32, source: ValueSource, indexing: InputIndexing| ValueBinding {
        allocation_id,
        byte_offset: 0,
        source: source as i32,
        indexing: indexing as i32,
        value_offset: 0,
        padding: 0,
        core_parameter_index: 0,
        embedding_table_id: 0,
    };

    // Note: Decode binds PromptPosition + ConsumedTokens (projected deterministically by forge),
    // and reads next token from GPU-resident `step_state` (NO PendingToken!).
    let prefill_inputs = vec![
        vb(2, ValueSource::FrameIndex, InputIndexing::Scalar),
        vb(3, ValueSource::SubmissionSequence, InputIndexing::Scalar),
        vb(4, ValueSource::RequestSlot, InputIndexing::SubmissionRow),
        vb(5, ValueSource::RequestGeneration, InputIndexing::SubmissionRow),
        vb(13, ValueSource::ConsumedTokens, InputIndexing::SubmissionRow),
        vb(14, ValueSource::QueryLength, InputIndexing::SubmissionRow),
        vb(15, ValueSource::GrammarMask, InputIndexing::SubmissionRow),
    ];
    let decode_inputs = vec![
        vb(2, ValueSource::FrameIndex, InputIndexing::Scalar),
        vb(3, ValueSource::SubmissionSequence, InputIndexing::Scalar),
        vb(4, ValueSource::RequestSlot, InputIndexing::SubmissionRow),
        vb(5, ValueSource::RequestGeneration, InputIndexing::SubmissionRow),
        vb(12, ValueSource::PromptPosition, InputIndexing::SubmissionRow),
        vb(13, ValueSource::ConsumedTokens, InputIndexing::SubmissionRow),
        vb(15, ValueSource::GrammarMask, InputIndexing::SubmissionRow),
    ];

    let serving = ServingContract {
        model_id: "org/pipelined-metal4-test".to_string(),
        identity: "pipelined-metal4-v1".to_string(),
        execution_abi: 6,
        model_contract_version: 3,
        payload_format_version: SUPPORTED_PAYLOAD_FORMAT_VERSION,
        vocab: Some(VocabContract {
            vocabulary: 512,
            input_vocabulary: 512,
            eos_token_ids: vec![256],
            rejected_tokens: vec![],
        }),
        sampling_defaults: Some(DefaultSamplingParameters {
            seed: Some(42),
            temperature: 0.7,
            top_k: 40,
            top_p: 0.95,
            min_p: 0.0,
            repetition_penalty: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            ranges: None,
        }),
        vision: Some(VisionCapacity::text_only()),
        frontend: None,
        cache_geometry: Some(CacheGeometry {
            page_tokens: 64,
            planes: vec![
                PagePlane { name: "kv.layer0.k".to_string(), unit_bytes: 4096 },
                PagePlane { name: "kv.layer0.v".to_string(), unit_bytes: 4096 },
            ],
            row_plane_name: "continuation.rows".to_string(),
            row_bytes: 1024,
        }),
        continuation: Some(ContinuationLayout {
            row_bytes: 1024,
            regions: vec![StateRegion {
                name: "final_hidden".to_string(),
                offset_bytes: 0,
                size_bytes: 1024,
            }],
            state_rows_per_request: 1,
        }),
        max_active: 4,
        max_sequence_tokens: 4096,
        prefill_chunk_size: 256,
        page_tokens: 64,
        completion_token_capacity: 8,
        reserve_bytes: Some(64 * 1024 * 1024),
        embedding_tables: vec![],
        graphs: vec![
            GraphContract {
                name: "terminal_prefill_256".to_string(),
                kind: ProgramKind::TerminalPrefill as i32,
                batch_capacity: 1,
                token_capacity: 256,
                prefill_capacity: 256,
                packed_token_capacity: 256,
                state_rows_per_request: 1,
                inputs: prefill_inputs,
                ..GraphContract::default()
            },
            GraphContract {
                name: "decode_b1".to_string(),
                kind: ProgramKind::Decode as i32,
                batch_capacity: 1,
                token_capacity: 1,
                packed_token_capacity: 1,
                state_rows_per_request: 1,
                inputs: decode_inputs.clone(),
                ..GraphContract::default()
            },
            GraphContract {
                name: "decode_b4".to_string(),
                kind: ProgramKind::Decode as i32,
                batch_capacity: 4,
                token_capacity: 1,
                packed_token_capacity: 4,
                state_rows_per_request: 1,
                inputs: decode_inputs,
                ..GraphContract::default()
            },
        ],
        startup_tuning: vec![],
        tensors: vec![],
        core_parameters: vec![],
        speculative: None,
    };

    let alloc = |id: u32, name: &str, class: StorageClass, nbytes: u64, align: u64| Allocation {
        id,
        name: name.to_string(),
        storage_class: class as i32,
        nbytes,
        alignment: align,
        sizing: None,
        relocations: vec![],
    };

    let allocations = vec![
        alloc(1, "weights.script", StorageClass::PersistentWeights, 16_384, 16_384),
        alloc(2, ALLOC_FRAME_INDEX, StorageClass::RetainedStorage, 256, 256),
        alloc(3, ALLOC_SUBMISSION_SEQUENCE, StorageClass::RetainedStorage, 256, 256),
        alloc(4, "retained.request_slots", StorageClass::RetainedStorage, 256, 256),
        alloc(5, "retained.request_gens", StorageClass::RetainedStorage, 256, 256),
        alloc(6, ALLOC_COMPLETION_RECORDS, StorageClass::RetainedStorage, 4096, 256),
        alloc(7, "scratch.arena", StorageClass::ScratchArena, 16_384, 256),
        alloc(8, "retained.step_state", StorageClass::RetainedStorage, 1024, 256),
        Allocation {
            id: 9,
            name: "continuation.rows".to_string(),
            storage_class: StorageClass::RetainedStorage as i32,
            nbytes: 0,
            alignment: 256,
            sizing: Some(DynamicSizing {
                group: DynamicCapacityGroup::StateRows as i32,
                unit_bytes: 1024,
                maximum: 64,
            }),
            relocations: vec![],
        },
        Allocation {
            id: 10,
            name: "kv.layer0.k".to_string(),
            storage_class: StorageClass::RetainedStorage as i32,
            nbytes: 0,
            alignment: 16_384,
            sizing: Some(DynamicSizing {
                group: DynamicCapacityGroup::KvPages as i32,
                unit_bytes: 4096,
                maximum: 512,
            }),
            relocations: vec![],
        },
        Allocation {
            id: 11,
            name: "kv.layer0.v".to_string(),
            storage_class: StorageClass::RetainedStorage as i32,
            nbytes: 0,
            alignment: 16_384,
            sizing: Some(DynamicSizing {
                group: DynamicCapacityGroup::KvPages as i32,
                unit_bytes: 4096,
                maximum: 512,
            }),
            relocations: vec![],
        },
        alloc(12, "retained.decode_positions", StorageClass::RetainedStorage, 256, 256),
        alloc(13, "retained.consumed_tokens", StorageClass::RetainedStorage, 256, 256),
        alloc(14, "retained.query_lengths", StorageClass::RetainedStorage, 256, 256),
        alloc(15, "retained.grammar_mask", StorageClass::RetainedStorage, 256, 256),
    ];

    let rank_body = RankBody {
        rank: 0,
        deployment_id: "apple10-tp1".to_string(),
        allocations,
        initializers: vec![Initializer {
            allocation_id: 1,
            destination_offset: 0,
            source: Some(PayloadUse {
                slice: Some(PayloadSlice {
                    payload_id: weight_id.to_vec(),
                    offset: 0,
                    nbytes: 16_384,
                }),
                role: PayloadRole::Weights as i32,
            }),
        }],
        payloads: vec![
            PayloadDescriptor { id: weight_id.to_vec(), nbytes: weight_buf.len() as u64 },
            PayloadDescriptor {
                id: enc_archive.payload_id.to_vec(),
                nbytes: enc_archive.compressed_bytes.len() as u64,
            },
            PayloadDescriptor {
                id: enc_prog.payload_id.to_vec(),
                nbytes: enc_prog.compressed_bytes.len() as u64,
            },
        ],
        resources: vec![enc_archive.resource, enc_prog.resource],
    };

    let dep_body = DeploymentBody {
        deployment_id: "apple10-tp1".to_string(),
        tensor_parallel: 1,
        contract: Some(serving),
        payloads: vec![],
        ranks: vec![],
    };
    let namespace = "superalloy-test".to_string();
    let core_body = CoreBody {
        format_version: SUPPORTED_PAYLOAD_FORMAT_VERSION,
        core_id: vec![0x66; 32],
        model_identity: "pipelined-metal4-v1".to_string(),
        hardware_identity: "apple10".to_string(),
        publisher: Some(PublisherMetadata {
            namespace: namespace.clone(),
            official_source: "https://example.invalid/superalloy-test/pipelined".to_string(),
            development: true,
            license_name: "Apache-2.0".to_string(),
            license_link: "https://www.apache.org/licenses/LICENSE-2.0".to_string(),
            ranks: 1,
        }),
        payloads: vec![],
        assets: vec![],
        deployments: vec![],
    };

    let key = SigningKey::from_bytes(&[0x3Bu8; 32]);
    let protected =
        sign_protected_core(&key, core_body, vec![(dep_body, vec![rank_body])]).expect("sign");
    let ingot_path = dir.join("pipelined.safetensors");
    write_packed_ingot(
        &ingot_path,
        &protected,
        vec!["apple10-tp1".to_string()],
        &[
            NamedPayload {
                payload_id: weight_id,
                directory_rel_path: String::new(),
                packed_tensor_name: "weights.script".to_string(),
                bytes: &weight_buf,
            },
            NamedPayload {
                payload_id: enc_archive.payload_id,
                directory_rel_path: String::new(),
                packed_tensor_name: "exec.archive".to_string(),
                bytes: &enc_archive.compressed_bytes,
            },
            NamedPayload {
                payload_id: enc_prog.payload_id,
                directory_rel_path: String::new(),
                packed_tensor_name: "exec.program".to_string(),
                bytes: &enc_prog.compressed_bytes,
            },
        ],
    )
    .expect("write_packed_ingot");

    let mut trust = PublisherTrustStore::new();
    trust
        .add_profile(PublisherProfile {
            name: "Local Test".to_string(),
            namespace: namespace.clone(),
            public_key: key.verifying_key().to_bytes(),
            development: true,
        })
        .expect("add profile");
    (ingot_path, trust, namespace)
}

/// Shared helpers for Wave-6 Metal 4 E2E tests (`.ple` shard writing, `.mtl4archive` compilation,
/// signed packed ingot packaging, and disk-backed `EngineHandle` execution).
pub mod wave6_test_helpers {
    use super::*;
    use std::path::Path;
    use superalloy_forge::ple_store::{write_ple_shard, EmbeddingTableRuntimeConfig};
    use superalloy_forge::{EmbeddingTableStorage, InferenceRequest};
    use superalloy_ingot::AuthorizedCore;

    pub fn compile_test_mtl4_archive(
        dir: &Path,
        archive_name: &str,
        msl: &str,
        fn_names: &[&str],
    ) -> Vec<u8> {
        let dev = Device::open(0).expect("Metal 4 device");
        let comp = dev.create_compiler(true).expect("compiler");
        let lib = comp.compile_library(msl, None).expect("compile MSL");
        for &fn_name in fn_names {
            let _ = comp
                .build_pipeline(&lib, fn_name, fn_name, 0, false)
                .unwrap();
        }
        let archive_tmp = dir.join(archive_name);
        comp.flush_archive(&archive_tmp).unwrap();
        fs::read(&archive_tmp).unwrap()
    }

    pub fn write_test_ple_table(
        dir: &Path,
        table_id: u32,
        name_prefix: &str,
        rows: usize,
        row_bytes: usize,
        row_shift: u32,
    ) -> (EmbeddingTableDesc, Vec<u8>) {
        let mut table_data = vec![0u8; rows * row_bytes];
        for r in 0..rows {
            for w in 0..(row_bytes / 4) {
                let val = ((table_id + 1) << 24)
                    ^ ((r as u32) << row_shift)
                    ^ ((w as u32).wrapping_mul(0x9E37_79B9));
                let off = r * row_bytes + w * 4;
                table_data[off..off + 4].copy_from_slice(&val.to_le_bytes());
            }
        }
        let shard_name = format!("{name_prefix}_t{table_id}.ple");
        let hdr = write_ple_shard(&dir.join(&shard_name), rows as u64, row_bytes, &table_data)
            .unwrap();
        let desc = EmbeddingTableDesc {
            id: table_id,
            name: format!("{name_prefix}_t{table_id}"),
            rows: rows as u64,
            embedding_width: 128,
            row_bytes: row_bytes as u32,
            shard_filename: shard_name,
            shard_sha256: hdr.sha256.to_vec(),
            ..EmbeddingTableDesc::default()
        };
        (desc, table_data)
    }

    /// Deterministic skewed BF16 weights for lossless PLE integration tests.
    pub fn make_skewed_bf16(rows: usize, k: usize, seed: u64) -> Vec<u8> {
        let mut out = Vec::with_capacity(rows * k * 2);
        let mut s = seed;
        for r in 0..rows {
            for c in 0..k {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let u = ((s >> 32) & 0xFFFF) as u32;
                let exp: u16 = if u < 21000 {
                    122
                } else if u < 39000 {
                    123
                } else if u < 52000 {
                    121
                } else if u < 59000 {
                    124
                } else if u < 63500 {
                    120
                } else if u < 65000 {
                    119
                } else {
                    ((u + r as u32 + c as u32) & 0xFF) as u16
                };
                let sign = ((s >> 63) & 1) as u16;
                let mant = ((s >> 16) & 0x7F) as u16;
                let w = (sign << 15) | (exp << 7) | mant;
                out.extend_from_slice(&w.to_le_bytes());
            }
        }
        out
    }

    /// Deterministic skewed FP8 E4M3 weights for lossless PLE integration tests.
    pub fn make_skewed_fp8(rows: usize, k: usize, seed: u64) -> Vec<u8> {
        let mut out = Vec::with_capacity(rows * k);
        let mut s = seed;
        for r in 0..rows {
            for c in 0..k {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
                let u = ((s >> 32) & 0xFFFF) as u32;
                let exp: u8 = if u < 25000 {
                    5
                } else if u < 44000 {
                    6
                } else if u < 55000 {
                    4
                } else if u < 61000 {
                    7
                } else {
                    ((u + r as u32 + c as u32) & 0x0F) as u8
                };
                let sign = ((s >> 63) & 1) as u8;
                let mant = ((s >> 20) & 0x07) as u8;
                out.push((sign << 7) | (exp << 3) | mant);
            }
        }
        out
    }

    pub fn make_retained_alloc(id: u32, name: &str, nbytes: u64) -> Allocation {
        Allocation {
            id,
            name: name.to_string(),
            storage_class: StorageClass::RetainedStorage as i32,
            nbytes,
            alignment: 256,
            sizing: None,
            relocations: vec![],
        }
    }

    pub fn base_wave6_allocations() -> Vec<Allocation> {
        vec![
            make_retained_alloc(1, ALLOC_FRAME_INDEX, 256),
            make_retained_alloc(2, ALLOC_SUBMISSION_SEQUENCE, 256),
            make_retained_alloc(3, "abi.request_slots", 256),
            make_retained_alloc(4, "abi.request_gens", 256),
            make_retained_alloc(5, "abi.pending_tokens", 256),
            make_retained_alloc(6, ALLOC_COMPLETION_RECORDS, 4096),
            make_retained_alloc(7, "work.accum", 256),
            make_retained_alloc(8, "work.checksum", 256),
            Allocation {
                id: 20,
                name: "continuation.rows".to_string(),
                storage_class: StorageClass::RetainedStorage as i32,
                nbytes: 0,
                alignment: 256,
                sizing: Some(DynamicSizing {
                    group: DynamicCapacityGroup::StateRows as i32,
                    unit_bytes: 256,
                    maximum: 8,
                }),
                relocations: vec![],
            },
            Allocation {
                id: 21,
                name: "kv.layer0.k".to_string(),
                storage_class: StorageClass::RetainedStorage as i32,
                nbytes: 0,
                alignment: 16_384,
                sizing: Some(DynamicSizing {
                    group: DynamicCapacityGroup::KvPages as i32,
                    unit_bytes: 4096,
                    maximum: 64,
                }),
                relocations: vec![],
            },
        ]
    }

    pub fn base_wave6_serving_contract(
        model_id: &str,
        identity: &str,
        speculative: Option<SpeculativeContract>,
        embedding_tables: Vec<EmbeddingTableDesc>,
        graphs: Vec<GraphContract>,
    ) -> ServingContract {
        ServingContract {
            model_id: model_id.to_string(),
            identity: identity.to_string(),
            execution_abi: 6,
            model_contract_version: 3,
            payload_format_version: SUPPORTED_PAYLOAD_FORMAT_VERSION,
            vocab: Some(VocabContract {
                vocabulary: 256,
                input_vocabulary: 256,
                eos_token_ids: vec![0],
                rejected_tokens: vec![],
            }),
            sampling_defaults: Some(DefaultSamplingParameters {
                seed: Some(1),
                temperature: 0.7,
                top_k: 40,
                top_p: 0.95,
                min_p: 0.0,
                repetition_penalty: 1.0,
                presence_penalty: 0.0,
                frequency_penalty: 0.0,
                ranges: None,
            }),
            vision: Some(VisionCapacity::text_only()),
            cache_geometry: Some(CacheGeometry {
                page_tokens: 64,
                planes: vec![PagePlane {
                    name: "kv.layer0.k".to_string(),
                    unit_bytes: 4096,
                }],
                row_plane_name: "continuation.rows".to_string(),
                row_bytes: 256,
            }),
            continuation: Some(ContinuationLayout {
                row_bytes: 256,
                state_rows_per_request: 1,
                regions: vec![],
            }),
            speculative,
            max_active: 2,
            max_sequence_tokens: 256,
            prefill_chunk_size: 4,
            page_tokens: 64,
            completion_token_capacity: 8,
            reserve_bytes: Some(64 * 1024 * 1024),
            embedding_tables,
            graphs,
            ..ServingContract::default()
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn sign_and_write_test_ingot(
        dir: &Path,
        ingot_filename: &str,
        model_identity: &str,
        official_source: &str,
        core_id_byte: u8,
        key_byte: u8,
        serving: ServingContract,
        allocs: Vec<Allocation>,
        archive_bytes: &[u8],
        prog_bytes: &[u8],
    ) -> AuthorizedCore {
        let enc_archive = encode_executable(1, ExecutableKind::Mtl4Archive, archive_bytes).unwrap();
        let enc_prog = encode_executable(2, ExecutableKind::Program, prog_bytes).unwrap();
        let rank_body = RankBody {
            rank: 0,
            deployment_id: "apple10-tp1".to_string(),
            allocations: allocs,
            initializers: vec![],
            payloads: vec![
                PayloadDescriptor {
                    id: enc_archive.payload_id.to_vec(),
                    nbytes: enc_archive.compressed_bytes.len() as u64,
                },
                PayloadDescriptor {
                    id: enc_prog.payload_id.to_vec(),
                    nbytes: enc_prog.compressed_bytes.len() as u64,
                },
            ],
            resources: vec![enc_archive.resource, enc_prog.resource],
        };
        let dep_body = DeploymentBody {
            deployment_id: "apple10-tp1".to_string(),
            tensor_parallel: 1,
            contract: Some(serving),
            payloads: vec![],
            ranks: vec![],
        };
        let namespace = "superalloy-test".to_string();
        let core_body = CoreBody {
            format_version: SUPPORTED_PAYLOAD_FORMAT_VERSION,
            core_id: vec![core_id_byte; 32],
            model_identity: model_identity.to_string(),
            hardware_identity: "apple10".to_string(),
            publisher: Some(PublisherMetadata {
                namespace: namespace.clone(),
                official_source: official_source.to_string(),
                development: true,
                license_name: "Apache-2.0".to_string(),
                license_link: "https://www.apache.org/licenses/LICENSE-2.0".to_string(),
                ranks: 1,
            }),
            payloads: vec![],
            assets: vec![],
            deployments: vec![],
        };
        let key = SigningKey::from_bytes(&[key_byte; 32]);
        let protected =
            sign_protected_core(&key, core_body, vec![(dep_body, vec![rank_body])]).unwrap();
        let ingot_path = dir.join(ingot_filename);
        write_packed_ingot(
            &ingot_path,
            &protected,
            vec!["apple10-tp1".to_string()],
            &[
                NamedPayload {
                    payload_id: enc_archive.payload_id,
                    directory_rel_path: String::new(),
                    packed_tensor_name: "exec.archive".to_string(),
                    bytes: &enc_archive.compressed_bytes,
                },
                NamedPayload {
                    payload_id: enc_prog.payload_id,
                    directory_rel_path: String::new(),
                    packed_tensor_name: "exec.program".to_string(),
                    bytes: &enc_prog.compressed_bytes,
                },
            ],
        )
        .unwrap();

        let mut trust = PublisherTrustStore::new();
        trust
            .add_profile(PublisherProfile {
                name: "Local Test".to_string(),
                namespace: namespace.clone(),
                public_key: key.verifying_key().to_bytes(),
                development: true,
            })
            .unwrap();
        let verified = VerifiedCore::open(&ingot_path, &trust).unwrap();
        verified.authorize(&namespace, true).unwrap()
    }

    pub fn wave6_disk_load_config(dir: &Path, cache_size_bytes: u64) -> ModelLoadConfig {
        ModelLoadConfig {
            cache_dir: dir.join("verified_cache"),
            min_cached_tokens_per_active: 64,
            state_rows_override: Some(4),
            kv_pages_override: Some(64),
            embedding_shard_dir: Some(dir.to_path_buf()),
            embedding_table_config: EmbeddingTableRuntimeConfig {
                storage: EmbeddingTableStorage::Disk,
                cache_size_bytes,
                resident_scales: false,
                worker_threads: 4,
            },
            ..ModelLoadConfig::default()
        }
    }

    pub async fn run_wave6_engine_prompt(
        authorized: &AuthorizedCore,
        load_cfg: ModelLoadConfig,
        max_output_tokens: usize,
        context_label: &str,
    ) -> String {
        let model = NativeModel::load(authorized, load_cfg).unwrap();
        let tok = NativeTokenizer::byte_fallback(256, vec![0]);
        let tmpl = ChatTemplate::from_authorized_core(authorized).unwrap();
        let engine = EngineHandle::start(model, tok, tmpl, None, EngineConfig::default()).unwrap();
        let sampling = engine
            .resolve_sampling(None, None, None, None, None, None, None)
            .unwrap();
        let (_id, mut rx) = engine
            .submit(InferenceRequest {
                prompt_tokens: vec![10, 20, 30, 40],
                message_cuts: Vec::new(),
                initial_start: superalloy_forge::OutputStart::Content,
                max_output_tokens,
                sampling,
                core_parameters: Vec::new(),
                cache_salt: None,
                skip_prefix_cache_write: true,
                thinking_token_budget: None,
                disable_tool_parsing: true,
                registered_tool_names: Vec::new(),
                initial_recipient: None,
                seed: 1,
                verbatim: true,
                stops: superalloy_forge::StopConfig::default(),
                grammar: None,
                image_tensor_bytes: None,
                vision_grid_thw: None,
            })
            .unwrap();
        let mut out = String::new();
        while let Some(ev) = rx.recv().await {
            match ev {
                superalloy_forge::StreamEvent::Delta { content, .. } => out.push_str(&content),
                superalloy_forge::StreamEvent::Done { .. } => break,
                superalloy_forge::StreamEvent::Error { message, .. } => {
                    panic!("{context_label} failed: {message}");
                }
            }
        }
        assert!(!engine.is_poisoned());
        engine.shutdown_drain();
        out
    }
}
