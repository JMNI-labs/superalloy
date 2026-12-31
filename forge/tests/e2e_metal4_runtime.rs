//! Comprehensive end-to-end M1 integration suite for `superalloy-forge` on real Metal 4 hardware.
//!
//! Builds a real Ed25519-signed `ingot` containing a real compiled MSL 4.1 (`MTLLanguageVersion4_1`)
//! fat `.mtl4archive` binary, loads it through `NativeModel::load` (ZERO `QuenchCompiler`!),
//! executes on the M5 Pro GPU via `ProgramExecutor` + `UsefulWorkScheduler` + P-core worker,
//! and verifies every HTTP / SSE / WebSocket / grammar / UTF-8 / fail-stop / drain gate.

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use ed25519_dalek::SigningKey;
use futures_util::{SinkExt, StreamExt};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use superalloy_forge::frontend::{
    ChatMessage, ChatTemplate, CompiledGrammar, NativeTokenizer, OutputStart, StopConfig,
    StreamingOutputParser,
};
use superalloy_forge::program_format::{
    PipelineSpec, SerializedProgram, SerializedProgramBundle, SymbolicArg, SymbolicOp,
    PROGRAM_BUNDLE_VERSION,
};
use superalloy_forge::scheduler::cost::{CostCatalog, EstimateFreshness, GraphCostKey};
use superalloy_forge::scheduler::learning::optimistic_survival;
use superalloy_forge::scheduler::policy::{PolicyConfig, PolicyPreset};
use superalloy_forge::scheduler::refresh::RefreshLedgers;
use superalloy_forge::scheduler::rounds::{allocate_causal_frontier, SpeculativeLaneInput};
use superalloy_forge::scheduler::speculation::{AcceptanceProfile, PopulationPrior};
use superalloy_forge::scheduler::{SchedulerRequest, UsefulWorkScheduler};
use superalloy_forge::{
    build_router, validate_completion_frame, CompletionRecord, CompletionStatus, EngineConfig,
    EngineHandle, ModelLoadConfig, NativeModel, PipeliningContext, PoisonState, ProgramExecutor,
    ALLOC_COMPLETION_RECORDS, ALLOC_FRAME_INDEX, ALLOC_SUBMISSION_SEQUENCE,
    COMPLETION_HEADER_WORDS,
};
use superalloy_ingot::proto::*;
use superalloy_ingot::{
    encode_executable, sha256_bytes, sign_protected_core, write_directory_ingot,
    write_packed_ingot, NamedPayload, PublisherProfile, PublisherTrustStore, VerifiedCore,
    SUPPORTED_PAYLOAD_FORMAT_VERSION,
};
use superalloy_quench::Device;
use superalloy_temper::{
    CacheGeometry as TemperCacheGeometry, DiskStoreConfig, HostStoreBuilder, PagePlaneSpec,
    StoreConfig,
};
use tokio::net::TcpListener;
use tokio_tungstenite::tungstenite::Message as TungMessage;
use tower::ServiceExt;

static SEQ: AtomicU64 = AtomicU64::new(0);

fn temp_dir(tag: &str) -> PathBuf {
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

struct TempCleanup(PathBuf);
impl Drop for TempCleanup {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// Real MSL 4.1 test kernels compiled strictly during test-fixture creation into an `.mtl4archive`.
/// Runtime serving (`superalloy-forge`) NEVER sees this source and NEVER invokes `QuenchCompiler`.
const TEST_FIXTURE_MSL: &str = r#"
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
fn build_real_metal4_ingot(
    dir: &PathBuf,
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

#[test]
fn native_model_zero_jit_relocations_poison_scratch_sleep_wake_and_zero_alloc_drift() {
    let dir = temp_dir("native_model");
    let _cleanup = TempCleanup(dir.clone());

    let (ingot_path, trust, ns) = build_real_metal4_ingot(&dir, b"Hi!");
    let verified = VerifiedCore::open(&ingot_path, &trust).expect("verify core");
    let authorized = verified.authorize(&ns, true).expect("authorize core");

    let cfg = ModelLoadConfig {
        cache_dir: dir.join("verified_cache"),
        poison_scratch: true,
        ..ModelLoadConfig::default()
    };
    let mut model = NativeModel::load(&authorized, cfg).expect("NativeModel::load zero-JIT");

    // 1. Verify zero-copy mmap was used for 16 KiB-aligned PersistentWeights!
    assert!(model.allocation(1).unwrap().zero_copy_mmap);
    // 2. Verify StartupTuning ran once on GPU and wrote 0x5A5A1234 + status 0!
    let tuned_words: Vec<u32> = model.allocation(12).unwrap().buffer.read_vec(1).unwrap();
    assert_eq!(tuned_words[0], 0x5A5A_1234);
    // 3. Verify TypedRelocation patched live 64-bit GPU address of alloc 1 + 64 into alloc 14!
    let expected_addr = model.allocation(1).unwrap().buffer.gpu_address() + 64;
    let reloc_words: Vec<u64> = model.allocation(14).unwrap().buffer.read_vec(1).unwrap();
    assert_eq!(reloc_words[0], expected_addr);
    // 4. Verify zero-recapture sleep/wake & cache reset (`#905`, `#935`).
    model.sleep().expect("sleep");
    assert!(model.is_sleeping());
    model.wake().expect("wake");
    assert!(!model.is_sleeping());
    model.reset_cache();
    model.verify_null_state_row_zero().expect("null row 0 zero");

    let res_bytes_before = model.residency_allocated_bytes();

    // 5. Execute real GPU steps with `--poison-scratch` active and verify 0 B residency drift.
    let poison = PoisonState::new();
    let constrained_max = std::sync::Arc::new(AtomicU64::new(0));
    let mut exec =
        ProgramExecutor::new(model, poison.clone(), constrained_max.clone()).expect("executor");

    // Activate lane 0 (slot 1, gen 1).
    exec.model_mut()
        .allocation_mut(4)
        .unwrap()
        .buffer
        .write_slice(&[1i32, 0, 0, 0])
        .unwrap();
    exec.model_mut()
        .allocation_mut(5)
        .unwrap()
        .buffer
        .write_slice(&[1i64, 0, 0, 0])
        .unwrap();

    let decode_idx = exec.model().program_index("decode_b1").unwrap();
    for step in 0..3 {
        let fence = exec
            .submit(
                decode_idx,
                PipeliningContext {
                    has_active_grammar: true,
                    ..Default::default()
                },
            )
            .expect("submit decode");
        let done = exec
            .wait_next_completion(5_000)
            .expect("wait")
            .expect("completed frame");
        assert_eq!(done.fence, fence);
        assert_eq!(done.records[0].emitted_count, 1);
        assert_eq!(done.records[0].tokens[0], u32::from(b"Hi!"[step]));
        if step == 2 {
            assert_eq!(done.records[0].status, CompletionStatus::StoppedEos);
        }
    }

    assert_eq!(constrained_max.load(Ordering::Acquire), 1);
    assert_eq!(
        exec.model().residency_allocated_bytes(),
        res_bytes_before,
        "steady-state residency must have 0 B drift"
    );
    assert!(exec.shutdown_drain(Duration::from_secs(5)));
}

#[test]
fn executor_pipelining_rules_and_abi6_validation() {
    // Unconstrained Decode & Speculative allow inflight = 2.
    assert_eq!(
        PipeliningContext {
            program_kind: Some(ProgramKind::Decode),
            ..Default::default()
        }
        .max_inflight(),
        2
    );
    assert_eq!(
        PipeliningContext {
            program_kind: Some(ProgramKind::Speculative),
            ..Default::default()
        }
        .max_inflight(),
        2
    );
    // Grammar constraint, host stops, Prefill, Mixed, unknown cost, phase transition enforce 1!
    assert_eq!(
        PipeliningContext {
            program_kind: Some(ProgramKind::Decode),
            has_active_grammar: true,
            ..Default::default()
        }
        .max_inflight(),
        1
    );
    assert_eq!(
        PipeliningContext {
            program_kind: Some(ProgramKind::Speculative),
            has_host_stops: true,
            ..Default::default()
        }
        .max_inflight(),
        1
    );
    assert_eq!(
        PipeliningContext {
            program_kind: Some(ProgramKind::Prefill),
            ..Default::default()
        }
        .max_inflight(),
        1
    );
    assert_eq!(
        PipeliningContext {
            program_kind: Some(ProgramKind::Prefill),
            is_phase_transition: true,
            ..Default::default()
        }
        .max_inflight(),
        1
    );
    for kind in [
        ProgramKind::TerminalPrefill,
        ProgramKind::Mixed,
        ProgramKind::Resume,
        ProgramKind::Init,
        ProgramKind::Restore,
        ProgramKind::Snapshot,
    ] {
        assert_eq!(
            PipeliningContext {
                program_kind: Some(kind),
                ..Default::default()
            }
            .max_inflight(),
            1
        );
    }

    // ABI 6 completion record validation catches bad sequence, bad reserved, and OOB token IDs.
    let stride = COMPLETION_HEADER_WORDS + 8;
    let mut words = vec![0i64; 2 * stride];
    let good = CompletionRecord {
        lane: 0,
        generation: 1,
        submission_sequence: 7,
        consumed_tokens: 10,
        generated_tokens: 1,
        token_id: 42,
        status: CompletionStatus::Running,
        error_code: 0,
        emitted_count: 1,
        offered_drafts: 0,
        accepted_drafts: 0,
        copy_offered_mask: 0,
        draft_cache_consumed: -1,
        verification_width: 1,
        tokens: vec![42],
    };
    good.encode_into(8, &mut words[0..stride]);
    words[stride + 5] = 0; // lane 1 inactive
    let parsed = validate_completion_frame(&words, 2, 8, 7, 100).expect("valid ABI 6");
    assert_eq!(parsed[0].tokens, vec![42]);

    // Wrong sequence rejected
    assert!(validate_completion_frame(&words, 2, 8, 8, 100).is_err());
    // Out-of-vocab token rejected
    let mut bad_tok = words.clone();
    bad_tok[16] = 100;
    assert!(validate_completion_frame(&bad_tok, 2, 8, 7, 100).is_err());
    // Non-zero reserved_7 rejected
    let mut bad_res = words.clone();
    bad_res[7] = 1;
    assert!(validate_completion_frame(&bad_res, 2, 8, 7, 100).is_err());
}

#[test]
fn scheduler_median9_ledgers_speculation_preemption_and_temper_integration() {
    // 1. Median-of-9 + 30 s staleness TTL
    let mut costs = CostCatalog::new(30_000_000_000);
    let key = GraphCostKey {
        kind: ProgramKind::Decode,
        batch_capacity: 1,
        token_capacity: 1,
        draft_tokens: 0,
        prefill_capacity: 0,
        packed_token_capacity: 0,
    };
    costs.register(key);
    assert_eq!(costs.freshness(&key, 0), EstimateFreshness::Unknown);
    for (i, sample) in [100u64, 500, 120, 110, 130, 900, 115, 125, 105]
        .iter()
        .enumerate()
    {
        costs.observe(key, *sample * 1_000_000, 0, (i as u64 + 1) * 1_000_000);
    }
    // Sorted: 100, 105, 110, 115, [120], 125, 130, 500, 900 -> median = 120 ms!
    assert_eq!(costs.get(&key).unwrap().estimated_duration_ns, 120_000_000);
    assert_eq!(
        costs.freshness(&key, 10_000_000_000),
        EstimateFreshness::Fresh
    );
    // Past 30 s TTL -> Stale, but measured cost is NEVER forgotten!
    assert_eq!(
        costs.freshness(&key, 40_000_000_000),
        EstimateFreshness::Stale
    );
    assert_eq!(costs.get(&key).unwrap().estimated_duration_ns, 120_000_000);

    // 2. Funded ledgers: 0.002/0.998 timing refresh & 0.01/0.99 acceptance learning
    let mut ledgers = RefreshLedgers::new();
    ledgers.record_ordinary(600_000_000, 600_000_000); // 600 ms -> acceptance reaches 5 ms cap!
    assert!(ledgers.can_probe_acceptance());
    assert!(!ledgers.can_refresh_timing());
    ledgers.record_ordinary(2_500_000_000, 2_500_000_000); // timing reaches 5 ms cap; H3: acceptance probe is NOT starved!
    assert!(ledgers.can_refresh_timing());
    assert!(ledgers.can_probe_acceptance());
    ledgers.timing.start_episode();
    assert!(!ledgers.can_probe_acceptance());
    ledgers.timing.finish_episode(12_000_000); // incurs -7 ms debt
    ledgers.on_idle(); // preserves debt, clears positive acceptance credit!
    assert!(ledgers.timing.credit_ns() < 0.0);
    assert_eq!(ledgers.acceptance.credit_ns(), 0.0);

    // 3. UCB optimistic survival & causal frontier allocation
    assert!(optimistic_survival(0.5, 2.0) > 0.5);
    let pop = PopulationPrior::new();
    let lane_a = SpeculativeLaneInput {
        request_index: 0,
        slot: 1,
        ceiling: 4,
        output_token_price: 64.0,
        delivery_and_age_value: 10.0,
        profile: AcceptanceProfile::from_population(&pop),
    };
    let lane_b = SpeculativeLaneInput {
        request_index: 1,
        slot: 2,
        ceiling: 4,
        output_token_price: 64.0,
        delivery_and_age_value: 10.0,
        profile: AcceptanceProfile::from_population(&pop),
    };
    let alloc = allocate_causal_frontier(&[&lane_a, &lane_b], 5, 1.0);
    assert_eq!(alloc.total_target_rows, 5);
    assert_eq!(alloc.lanes, vec![(0, 3), (1, 2)]);

    // 4. Head-of-line-nonblocking admission + preemption + temper NVMe DiskStore wiring
    let dir = temp_dir("sched_temper");
    let _cleanup = TempCleanup(dir.clone());
    let geo = TemperCacheGeometry {
        ranks: 1,
        page_tokens: 64,
        planes: vec![
            PagePlaneSpec {
                name: "kv.k".to_string(),
                unit_bytes: 4096,
            },
            PagePlaneSpec {
                name: "kv.v".to_string(),
                unit_bytes: 4096,
            },
        ],
        row_plane_name: "continuation.rows".to_string(),
        row_bytes: 1024,
    };
    let offload_id = superalloy_temper::OffloadIdentity::derive(
        "org/sched-test",
        superalloy_temper::StateMode::Ordinary,
    );
    let host_store = HostStoreBuilder::build(
        StoreConfig {
            memory_bytes: 0,
            allow_non_uma_memory_store: false,
            disk: Some(DiskStoreConfig {
                base_dir: dir.clone(),
                disk_limit_bytes: 32 * 1024 * 1024,
                max_wave_pages: 16,
                max_inflight_writes: 4,
            }),
        },
        offload_id,
        geo,
    )
    .expect("build temper store");

    let graphs = vec![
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
            inputs: vec![],
            state: vec![],
            draft_cursor: None,
            embedding_tables: vec![],
            tuned_bindings: vec![],
            arg_bindings: vec![],
        },
        GraphContract {
            name: "decode_b2".to_string(),
            kind: ProgramKind::Decode as i32,
            batch_capacity: 2,
            token_capacity: 1,
            prefill_capacity: 0,
            draft_tokens: None,
            verify_tokens: None,
            packed_token_capacity: 0,
            state_rows_per_request: 1,
            inputs: vec![],
            state: vec![],
            draft_cursor: None,
            embedding_tables: vec![],
            tuned_bindings: vec![],
            arg_bindings: vec![],
        },
    ];
    let mut sched = UsefulWorkScheduler::new(
        "org/sched-test",
        &graphs,
        2,
        1024,
        64,
        8192,
        1024,
        8, // Only 8 KV pages total!
        3,
        8,
        16,
        PolicyConfig::for_preset(PolicyPreset::Balanced),
        host_store,
    )
    .expect("scheduler");

    // Request 1 takes 5 pages (256 prompt -> 4 + 1 output = 5 pages).
    // Request 2 wants 5 pages (blocked!), Request 3 wants 2 pages (MUST bypass HoL block!).
    sched
        .enqueue_request(SchedulerRequest {
            id: 1,
            prompt_tokens: vec![1; 256],
            message_cuts: Vec::new(),
            max_output_tokens: 16,
            seed: 1,
            sampling: None,
            core_parameters: Vec::new(),
            cache_salt: None,
            skip_prefix_cache_write: false,
            constrained: false,
            has_host_stops: false,
            arrival_ns: 0,
        })
        .unwrap();
    sched
        .enqueue_request(SchedulerRequest {
            id: 2,
            prompt_tokens: vec![2; 256],
            message_cuts: Vec::new(),
            max_output_tokens: 16,
            seed: 2,
            sampling: None,
            core_parameters: Vec::new(),
            cache_salt: None,
            skip_prefix_cache_write: false,
            constrained: false,
            has_host_stops: false,
            arrival_ns: 1,
        })
        .unwrap();
    sched
        .enqueue_request(SchedulerRequest {
            id: 3,
            prompt_tokens: vec![3; 32],
            message_cuts: Vec::new(),
            max_output_tokens: 16,
            seed: 3,
            sampling: None,
            core_parameters: Vec::new(),
            cache_salt: None,
            skip_prefix_cache_write: false,
            constrained: false,
            has_host_stops: false,
            arrival_ns: 2,
        })
        .unwrap();

    sched.advance_to(1_000).unwrap();
    // Request 1 (5 pages) AND Request 3 (2 pages) admitted; Request 2 waits without blocking #3!
    assert_eq!(sched.active_count(), 2);
    assert_eq!(sched.queued_count(), 1);
    sched.drain_temper(Duration::from_secs(2)).unwrap();
}

#[test]
fn frontend_utf8_retraction_free_streaming_reasoning_tools_stops_and_grammar() {
    let fc = FrontendContract {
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
        assistant_marker: String::new(),
        message_end_markers: vec![],
        supported_reasoning_efforts: Vec::new(),
        default_reasoning_effort: String::new(),
    };

    // Stream byte-by-byte across multi-byte UTF-8 (`🦀` = 4 B, `你好` = 6 B), split `<think>` tags,
    // split `<tool_call>` JSON envelope, and a string stop `"STOP_HERE"`!
    let full = "<think>plan 🦀</think>Hi 你好!<tool_call>{\"name\":\"calc\",\"arguments\":{\"x\":7}}</tool_call>tailSTOP_HEREignored";
    let stops = StopConfig::new(vec![], vec!["STOP_HERE".to_string()]).unwrap();
    let mut parser = StreamingOutputParser::from_contract(
        Some(&fc),
        false,
        stops,
        OutputStart::Content,
        None,
    );

    let mut content = String::new();
    let mut reasoning = String::new();
    let mut tools = Vec::new();
    for &b in full.as_bytes() {
        let d = parser.push_token(u32::from(b), &[b]).unwrap();
        assert!(!d.content.contains('\u{FFFD}'), "UTF-8 replacement leaked!");
        assert!(
            !d.reasoning.contains('\u{FFFD}'),
            "UTF-8 replacement leaked in reasoning!"
        );
        content.push_str(&d.content);
        reasoning.push_str(&d.reasoning);
        tools.extend(d.tool_calls);
        if d.matched_stop {
            break;
        }
    }
    let tail = parser.finish().unwrap();
    content.push_str(&tail.content);
    reasoning.push_str(&tail.reasoning);
    tools.extend(tail.tool_calls);

    assert_eq!(reasoning, "plan 🦀");
    assert_eq!(content, "Hi 你好!tail");
    assert_eq!(tools.len(), 1);
    assert_eq!(tools[0].name, "calc");
    assert_eq!(tools[0].arguments, "{\"x\":7}");

    // Strict JSON-schema grammar compiler & token bitmask test
    let schema = json!({
        "type": "object",
        "properties": {
            "x": {"type": "integer", "minimum": 1, "maximum": 10}
        },
        "required": ["x"],
        "additionalProperties": false
    });
    let tok = NativeTokenizer::byte_fallback(300, vec![256]);
    let mut grammar = CompiledGrammar::from_json_schema(schema).unwrap();
    let mask0 = grammar.compute_token_mask(&tok);
    // At start of an object schema, '{' (0x7B) is allowed, '[' (0x5B) and 'a' (0x61) are forbidden!
    let is_allowed = |mask: &[u32], byte: u8| -> bool {
        let id = byte as usize;
        (mask[id / 32] & (1u32 << (id % 32))) != 0
    };
    assert!(is_allowed(&mask0, b'{'));
    assert!(!is_allowed(&mask0, b'['));
    assert!(!is_allowed(&mask0, b'a'));
    assert!(!grammar.is_complete());

    for &b in br#"{"x":7}"# {
        grammar.advance_bytes(&[b]).unwrap();
    }
    assert!(grammar.is_complete());
    // Out-of-range value rejected by schema!
    let mut bad_g = CompiledGrammar::from_json_schema(json!({
        "type": "object",
        "properties": {"x": {"type": "integer", "maximum": 5}},
        "required": ["x"]
    }))
    .unwrap();
    assert!(bad_g.advance_bytes(br#"{"x":99}"#).is_err());

    // Exact message cuts via ChatTemplate
    let tmpl = ChatTemplate::new(
        "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}".to_string(),
    )
    .unwrap();
    let rendered = tmpl
        .render_with_cuts(
            &[
                ChatMessage {
                    role: "system".into(),
                    content: "sys".into(),
                    content_parts: None,
                    reasoning_content: None,
                    name: None,
                    tool_call_id: None,
                    tool_calls: None,
                },
                ChatMessage {
                    role: "user".into(),
                    content: "hi".into(),
                    content_parts: None,
                    reasoning_content: None,
                    name: None,
                    tool_call_id: None,
                    tool_calls: None,
                },
            ],
            None,
            true,
            &tok,
        )
        .unwrap();
    assert!(rendered.message_cuts.len() >= 2);
}

#[tokio::test]
async fn e2e_real_metal4_http_sse_ws_grammar_poison_and_drain() {
    let dir = temp_dir("http_e2e");
    let _cleanup = TempCleanup(dir.clone());

    // Script valid JSON containing a 4-byte UTF-8 emoji (`🦀`) so it works for BOTH
    // UTF-8 streaming tests AND strict JSON-schema grammar tests!
    let script = r#"{"msg":"ok 🦀"}"#.as_bytes();
    let (ingot_path, trust, ns) = build_real_metal4_ingot(&dir, script);
    let verified = VerifiedCore::open(&ingot_path, &trust).expect("verify core");
    let authorized = verified.authorize(&ns, true).expect("authorize core");

    let model = NativeModel::load(
        &authorized,
        ModelLoadConfig {
            cache_dir: dir.join("verified_cache"),
            poison_scratch: true,
            ..ModelLoadConfig::default()
        },
    )
    .expect("NativeModel::load");
    let tok = NativeTokenizer::from_authorized_core(&authorized, 512, vec![256]).unwrap();
    let tmpl = ChatTemplate::from_authorized_core(&authorized).unwrap();

    let engine = EngineHandle::start(
        model,
        tok,
        tmpl,
        None,
        EngineConfig {
            queue_capacity: 16,
            policy: PolicyConfig::balanced(),
            api_key: Some("secret-token".to_string()),
            drain_timeout: Duration::from_secs(5),
            ..EngineConfig::default()
        },
    )
    .expect("EngineHandle::start");

    let app = build_router(engine.clone());

    // 1. GET /health -> 200 OK
    let resp = app
        .clone()
        .oneshot(Request::builder().uri("/health").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);

    // 2. Auth gate: missing API key -> 401 Unauthorized
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/v1/models")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);

    // 3. GET /v1/models, /v1/models/{model}, /api/tags, POST /api/show with Bearer auth -> 200
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/v1/models")
                .header("authorization", "Bearer secret-token")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let body: Value = serde_json::from_slice(&resp.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(body["data"][0]["id"], "org/synthetic-metal4-test");

    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/api/tags")
                .header("authorization", "Bearer secret-token")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);

    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/show")
                .header("authorization", "Bearer secret-token")
                .header("content-type", "application/json")
                .body(Body::from(json!({"model": "org/synthetic-metal4-test"}).to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);

    // 4. temperature == 0.0 clamps into the core's declared positive range (HTTP 200),
    //    while temperature < 0.0 is strictly rejected with 400 Bad Request.
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("authorization", "Bearer secret-token")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "messages": [{"role": "user", "content": "hi"}],
                        "temperature": 0.0,
                        "max_tokens": 4
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    assert!(engine.sampling_temperature_clamped_total() >= 1);

    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("authorization", "Bearer secret-token")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "messages": [{"role": "user", "content": "hi"}],
                        "temperature": -0.1
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);

    // 5. POST /v1/chat/completions (JSON + strict JSON-schema grammar + return_token_ids/timestamps)
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("authorization", "Bearer secret-token")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "messages": [{"role": "user", "content": "say ok"}],
                        "temperature": 0.7,
                        "return_token_ids": true,
                        "return_token_timestamps": true,
                        "response_format": {
                            "type": "json_schema",
                            "json_schema": {
                                "name": "reply",
                                "schema": {
                                    "type": "object",
                                    "properties": {"msg": {"type": "string"}},
                                    "required": ["msg"]
                                }
                            }
                        }
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let chat_json: Value =
        serde_json::from_slice(&resp.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(chat_json["choices"][0]["message"]["content"], r#"{"msg":"ok 🦀"}"#);
    assert!(!chat_json["choices"][0]["token_ids"].as_array().unwrap().is_empty());
    assert!(!chat_json["choices"][0]["token_timestamps"].as_array().unwrap().is_empty());

    // Verify `superalloy_constrained_max_inflight 1` in Prometheus `/metrics`!
    let metrics_resp = app
        .clone()
        .oneshot(Request::builder().uri("/metrics").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(metrics_resp.status(), StatusCode::OK);
    let metrics_text =
        String::from_utf8(metrics_resp.into_body().collect().await.unwrap().to_bytes().to_vec())
            .unwrap();
    assert!(
        metrics_text.contains("superalloy_constrained_max_inflight 1"),
        "expected superalloy_constrained_max_inflight 1 in metrics:\n{metrics_text}"
    );
    assert!(metrics_text.contains("superalloy_executor_poisoned 0"));

    // 6. POST /v1/chat/completions SSE (retraction-free UTF-8 + delayed role + [DONE])
    let sse_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("authorization", "Bearer secret-token")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "messages": [{"role": "user", "content": "stream"}],
                        "stream": true,
                        "temperature": 0.7
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(sse_resp.status(), StatusCode::OK);
    let sse_text =
        String::from_utf8(sse_resp.into_body().collect().await.unwrap().to_bytes().to_vec())
            .unwrap();
    assert!(sse_text.contains("\"role\":\"assistant\""));
    assert!(sse_text.contains("🦀"), "multi-byte UTF-8 emoji must stream cleanly: {sse_text}");
    assert!(!sse_text.contains('\u{FFFD}'));
    assert!(sse_text.contains("data: [DONE]"));

    // 7. POST /v1/completions
    let cmpl_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/completions")
                .header("authorization", "Bearer secret-token")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({"prompt": "hello", "temperature": 0.8}).to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(cmpl_resp.status(), StatusCode::OK);

    // 8. POST /v1/messages & POST /v1/messages/count_tokens
    let cnt_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/messages/count_tokens")
                .header("x-api-key", "secret-token")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({"messages": [{"role": "user", "content": "count me"}]}).to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(cnt_resp.status(), StatusCode::OK);
    let cnt_json: Value =
        serde_json::from_slice(&cnt_resp.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert!(cnt_json["input_tokens"].as_u64().unwrap() > 0);

    let msg_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/messages")
                .header("x-api-key", "secret-token")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 32})
                        .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(msg_resp.status(), StatusCode::OK);
    let msg_json: Value =
        serde_json::from_slice(&msg_resp.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(msg_json["content"][0]["text"], r#"{"msg":"ok 🦀"}"#);

    // 9. POST /v1/responses SSE + real WebSocket `GET /v1/responses` over live TCP listener!
    let resp_sse = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/responses")
                .header("authorization", "Bearer secret-token")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({"input": "ws test", "stream": true}).to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp_sse.status(), StatusCode::OK);
    let resp_sse_text =
        String::from_utf8(resp_sse.into_body().collect().await.unwrap().to_bytes().to_vec())
            .unwrap();
    assert!(resp_sse_text.contains("response.created"));
    assert!(resp_sse_text.contains("response.completed"));

    // Spawn real TCP listener for WebSocket `/v1/responses` test.
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let ws_app = build_router(engine.clone());
    let server_task = tokio::spawn(async move {
        let _ = axum::serve(listener, ws_app).await;
    });

    let ws_req = tokio_tungstenite::tungstenite::http::Request::builder()
        .uri(format!("ws://{addr}/v1/responses"))
        .header("host", addr.to_string())
        .header("authorization", "Bearer secret-token")
        .header("sec-websocket-key", "dGhlIHNhbXBsZSBub25jZQ==")
        .header("sec-websocket-version", "13")
        .header("connection", "Upgrade")
        .header("upgrade", "websocket")
        .body(())
        .unwrap();
    let (mut ws_stream, _) = tokio_tungstenite::connect_async(ws_req)
        .await
        .expect("connect WS /v1/responses");
    ws_stream
        .send(TungMessage::Text(
            json!({"type": "response.create", "response": {"input": "hello ws"}})
                .to_string()
                .into(),
        ))
        .await
        .unwrap();

    let mut saw_completed = false;
    while let Some(Ok(frame)) = ws_stream.next().await {
        if let TungMessage::Text(txt) = frame {
            let v: Value = serde_json::from_str(&txt).unwrap();
            if v["type"] == "response.completed" {
                assert_eq!(v["response"]["output_text"], r#"{"msg":"ok 🦀"}"#);
                saw_completed = true;
                break;
            }
        }
    }
    assert!(saw_completed, "WebSocket /v1/responses must emit response.completed");
    let _ = ws_stream.close(None).await;
    server_task.abort();

    // 9b. HTTP `core_parameters` validation across all 4 endpoints:
    //     valid 0.0 / 0.5 / 1.0 -> 200 OK; out-of-range 1.5 -> 400; unknown name -> 400.
    for val in [0.0f32, 0.5, 1.0] {
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("authorization", "Bearer secret-token")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        json!({
                            "messages": [{"role": "user", "content": "hi"}],
                            "core_parameters": {"steering_scale": val}
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK, "valid steering_scale={val} must succeed");
    }

    let bad_range_chat = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("authorization", "Bearer secret-token")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "messages": [{"role": "user", "content": "hi"}],
                        "core_parameters": {"steering_scale": 1.5}
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(bad_range_chat.status(), StatusCode::BAD_REQUEST);

    let unknown_param_chat = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("authorization", "Bearer secret-token")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "messages": [{"role": "user", "content": "hi"}],
                        "core_parameters": {"unknown_param": 0.5}
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(unknown_param_chat.status(), StatusCode::BAD_REQUEST);

    let ok_completions = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/completions")
                .header("authorization", "Bearer secret-token")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "prompt": "hello",
                        "core_parameters": {"steering_scale": 0.5}
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(ok_completions.status(), StatusCode::OK);

    let bad_completions = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/completions")
                .header("authorization", "Bearer secret-token")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "prompt": "hello",
                        "core_parameters": {"steering_scale": 1.5}
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(bad_completions.status(), StatusCode::BAD_REQUEST);

    let bad_responses = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/responses")
                .header("authorization", "Bearer secret-token")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "input": "hello",
                        "core_parameters": {"unknown_param": 0.1}
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(bad_responses.status(), StatusCode::BAD_REQUEST);

    let ok_messages = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/messages")
                .header("authorization", "Bearer secret-token")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "messages": [{"role": "user", "content": "hi"}],
                        "core_parameters": {"steering_scale": 1.0}
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(ok_messages.status(), StatusCode::OK);

    let bad_messages = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/messages")
                .header("authorization", "Bearer secret-token")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "messages": [{"role": "user", "content": "hi"}],
                        "core_parameters": {"steering_scale": 1.5}
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(bad_messages.status(), StatusCode::BAD_REQUEST);

    // 10. Gate G7: Permanent `Poisoned` fail-stop -> /health 503, inference 500, metrics poisoned=1!
    engine.inject_fault("synthetic GPU fault injection");
    let health_poisoned = app
        .clone()
        .oneshot(Request::builder().uri("/health").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(health_poisoned.status(), StatusCode::SERVICE_UNAVAILABLE);

    let chat_poisoned = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("authorization", "Bearer secret-token")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({"messages": [{"role": "user", "content": "after poison"}]}).to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(chat_poisoned.status(), StatusCode::INTERNAL_SERVER_ERROR);

    let metrics_poisoned = app
        .clone()
        .oneshot(Request::builder().uri("/metrics").body(Body::empty()).unwrap())
        .await
        .unwrap();
    let mp_text = String::from_utf8(
        metrics_poisoned
            .into_body()
            .collect()
            .await
            .unwrap()
            .to_bytes()
            .to_vec(),
    )
    .unwrap();
    assert!(mp_text.contains("superalloy_executor_poisoned 1"));

    // 11. Clean shutdown drain finishes promptly (< 5 s).
    let t0 = std::time::Instant::now();
    engine.shutdown_drain();
    assert!(
        t0.elapsed() < Duration::from_secs(5),
        "shutdown drain must complete within 5 s"
    );
}

/// Real MSL 4.1 speculative multi-token kernel fixture for M3 E2E verification.
const TEST_SPECULATIVE_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

kernel void spec_prefill_step(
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
    const uint C = 4u;
    const uint T = 8u;
    const uint STRIDE = 16u + T;
    if (tid >= C) return;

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
        completion_records[base + 5] = 0;
        completion_records[base + 12] = -1;
        completion_records[base + 13] = -1;
        return;
    }

    uint script_len = token_script[0];
    if (step_counters[C + tid] != ulong(gen)) {
        step_counters[tid] = 0;
        step_counters[C + tid] = ulong(gen);
    }
    ulong counter = step_counters[tid];
    uint tok = token_script[1u + uint(counter % max(script_len, 1u))];
    counter += 1;
    step_counters[tid] = counter;

    completion_records[base + 0] = gen;
    completion_records[base + 1] = seq;
    completion_records[base + 2] = long(counter);
    completion_records[base + 3] = long(counter);
    completion_records[base + 4] = long(tok);
    completion_records[base + 5] = 1; // Running
    completion_records[base + 6] = 0;
    completion_records[base + 7] = 0;
    completion_records[base + 8] = 1; // emitted_count
    completion_records[base + 9] = 0; // offered_drafts
    completion_records[base + 10] = 0; // accepted_drafts
    completion_records[base + 11] = 0;
    completion_records[base + 12] = -1;
    completion_records[base + 13] = -1;
    completion_records[base + 14] = 0;
    completion_records[base + 15] = 1; // verification_width
    completion_records[base + 16] = long(tok);
    for (uint k = 1; k < T; ++k) {
        completion_records[base + 16 + k] = -1;
    }
}

kernel void spec_verify_step(
    device const uint* token_script [[buffer(0)]],
    device const int* frame_index_buf [[buffer(1)]],
    device const long* submission_seq_buf [[buffer(2)]],
    device const int* request_slots [[buffer(3)]],
    device const long* request_gens [[buffer(4)]],
    device long* completion_records [[buffer(5)]],
    device uint* scratch_buf [[buffer(6)]],
    device ulong* step_counters [[buffer(7)]],
    device const int* spec_limits [[buffer(8)]],
    uint tid [[thread_position_in_grid]])
{
    const uint C = 4u;
    const uint T = 8u;
    const uint STRIDE = 16u + T;
    if (tid >= C) return;

    scratch_buf[tid] = tid + 100u;
    int frame = frame_index_buf[0] & 1;
    long seq = submission_seq_buf[0];
    int slot = request_slots[tid];
    long gen = request_gens[tid];

    uint base = (uint(frame) * C + tid) * STRIDE;
    for (uint i = 0; i < STRIDE; ++i) {
        completion_records[base + i] = 0;
    }
    if (slot <= 0) {
        completion_records[base + 5] = 0;
        completion_records[base + 12] = -1;
        completion_records[base + 13] = -1;
        return;
    }

    uint script_len = token_script[0];
    if (step_counters[C + tid] != ulong(gen)) {
        step_counters[tid] = 0;
        step_counters[C + tid] = ulong(gen);
    }
    ulong counter = step_counters[tid];

    int raw_lim = spec_limits[tid];
    uint width = uint(clamp(raw_lim, 1, 4));
    uint remaining = (ulong(script_len) > counter) ? uint(ulong(script_len) - counter) : 1u;
    // Emit up to `width` tokens (including any EOS + trailing token so host EOS-trimming is proven!).
    uint emit_n = min(width, remaining);
    uint last_tok = 0u;
    for (uint k = 0; k < T; ++k) {
        if (k < emit_n) {
            uint tok = token_script[1u + uint(counter + ulong(k))];
            completion_records[base + 16 + k] = long(tok);
            last_tok = tok;
        } else {
            completion_records[base + 16 + k] = -1;
        }
    }
    counter += ulong(emit_n);
    step_counters[tid] = counter;

    long offered = long(width > 0u ? (width - 1u) : 0u);
    long accepted = long(emit_n > 0u ? (emit_n - 1u) : 0u);
    if (accepted > offered) accepted = offered;
    long status = (counter >= ulong(script_len)) ? 2 : 1;

    completion_records[base + 0] = gen;
    completion_records[base + 1] = seq;
    completion_records[base + 2] = long(counter);
    completion_records[base + 3] = long(counter);
    completion_records[base + 4] = long(last_tok);
    completion_records[base + 5] = status;
    completion_records[base + 6] = 0;
    completion_records[base + 7] = 0;
    completion_records[base + 8] = long(emit_n);
    completion_records[base + 9] = offered;
    completion_records[base + 10] = accepted;
    completion_records[base + 11] = 0;
    completion_records[base + 12] = -1;
    completion_records[base + 13] = -1;
    completion_records[base + 14] = 0;
    completion_records[base + 15] = long(width);
}
"#;

fn parse_prometheus_metric(body: &str, name: &str) -> Option<u64> {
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

#[tokio::test]
async fn e2e_metal4_speculative_multi_token_eos_trim_and_metrics() {
    let dir = temp_dir("e2e_speculative");
    let _c = TempCleanup(dir.clone());

    // Script: "SpecOK!" followed by EOS (256) followed by trailing junk "JUNK" that MUST be trimmed!
    let mut script_tokens: Vec<u32> = b"SpecOK!".iter().map(|&b| u32::from(b)).collect();
    script_tokens.push(256); // EOS
    script_tokens.extend(b"JUNK".iter().map(|&b| u32::from(b)));

    // 1. Compile real MSL 4.1 archive.
    let dev = Device::open(0).expect("Metal 4 device required on M5 Pro");
    let comp = dev.create_compiler(true).expect("create compiler");
    let lib = comp
        .compile_library(TEST_SPECULATIVE_MSL, None)
        .expect("compile speculative MSL 4.1");
    let _p0 = comp
        .build_pipeline(&lib, "spec_prefill_step", "spec_prefill_step", 0, false)
        .expect("build spec_prefill_step");
    let _p1 = comp
        .build_pipeline(&lib, "spec_verify_step", "spec_verify_step", 0, false)
        .expect("build spec_verify_step");
    let archive_tmp = dir.join("spec.mtl4archive");
    comp.flush_archive(&archive_tmp).expect("flush archive");
    let archive_bytes = fs::read(&archive_tmp).expect("read archive");

    // 2. Pack scripted tokens into 16 KiB-aligned weight buffer.
    let mut weight_buf = vec![0u8; 16_384];
    weight_buf[0..4].copy_from_slice(&(script_tokens.len() as u32).to_le_bytes());
    for (i, &tok) in script_tokens.iter().enumerate() {
        let off = 4 + i * 4;
        weight_buf[off..off + 4].copy_from_slice(&tok.to_le_bytes());
    }
    let weight_id = sha256_bytes(&weight_buf);
    let enc_archive =
        encode_executable(1, ExecutableKind::Mtl4Archive, &archive_bytes).expect("encode archive");

    let prefill_bindings = vec![
        SymbolicArg::BufferOffset { slot: 0, allocation_id: 1, byte_offset: 0 },
        SymbolicArg::BufferOffset { slot: 1, allocation_id: 2, byte_offset: 0 },
        SymbolicArg::BufferOffset { slot: 2, allocation_id: 3, byte_offset: 0 },
        SymbolicArg::BufferOffset { slot: 3, allocation_id: 4, byte_offset: 0 },
        SymbolicArg::BufferOffset { slot: 4, allocation_id: 5, byte_offset: 0 },
        SymbolicArg::BufferOffset { slot: 5, allocation_id: 6, byte_offset: 0 },
        SymbolicArg::BufferOffset { slot: 6, allocation_id: 7, byte_offset: 0 },
        SymbolicArg::BufferOffset { slot: 7, allocation_id: 8, byte_offset: 0 },
    ];
    let mut spec_bindings = prefill_bindings.clone();
    spec_bindings.push(SymbolicArg::BufferOffset {
        slot: 8,
        allocation_id: 12,
        byte_offset: 0,
    });

    let bundle = SerializedProgramBundle {
        version: PROGRAM_BUNDLE_VERSION,
        pipelines: vec![
            PipelineSpec {
                fn_name: "spec_prefill_step".to_string(),
                archive_label: "spec_prefill_step".to_string(),
                req_threads_x: 0,
                support_icb: false,
            },
            PipelineSpec {
                fn_name: "spec_verify_step".to_string(),
                archive_label: "spec_verify_step".to_string(),
                req_threads_x: 0,
                support_icb: false,
            },
        ],
        programs: vec![
            SerializedProgram {
                name: "terminal_prefill_256".to_string(),
                ops: vec![SymbolicOp::ComputeDispatch {
                    pipeline_idx: 0,
                    grid: [1, 1, 1],
                    tg: [4, 1, 1],
                    tg_mem_bytes: 0,
                    barrier_before: 0,
                    bindings: prefill_bindings.clone(),
                }],
            },
            SerializedProgram {
                name: "decode_b4".to_string(),
                ops: vec![SymbolicOp::ComputeDispatch {
                    pipeline_idx: 0,
                    grid: [1, 1, 1],
                    tg: [4, 1, 1],
                    tg_mem_bytes: 0,
                    barrier_before: 0,
                    bindings: prefill_bindings,
                }],
            },
            SerializedProgram {
                name: "speculative_b4_k3".to_string(),
                ops: vec![SymbolicOp::ComputeDispatch {
                    pipeline_idx: 1,
                    grid: [1, 1, 1],
                    tg: [4, 1, 1],
                    tg_mem_bytes: 0,
                    barrier_before: 0,
                    bindings: spec_bindings,
                }],
            },
        ],
    };
    let enc_prog = encode_executable(2, ExecutableKind::Program, &bundle.to_bytes().unwrap())
        .expect("encode bundle");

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
    ];
    let mut spec_inputs = common_inputs.clone();
    spec_inputs.push(ValueBinding {
        allocation_id: 12,
        byte_offset: 0,
        source: ValueSource::SpeculativePrefixLimit as i32,
        indexing: InputIndexing::ActiveRow as i32,
        value_offset: 0,
        padding: 0,
        core_parameter_index: 0,
        embedding_table_id: 0,
    });

    let serving = ServingContract {
        model_id: "org/synthetic-speculative-test".to_string(),
        identity: "synthetic-speculative-v1".to_string(),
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
        frontend: Some(FrontendContract {
            tools: None,
            reasoning: None,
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
        completion_token_capacity: 8,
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
            GraphContract {
                name: "speculative_b4_k3".to_string(),
                kind: ProgramKind::Speculative as i32,
                batch_capacity: 4,
                token_capacity: 4,
                prefill_capacity: 0,
                draft_tokens: Some(3),
                verify_tokens: Some(4),
                packed_token_capacity: 16,
                state_rows_per_request: 1,
                inputs: spec_inputs,
                state: vec![],
                draft_cursor: None,
                embedding_tables: vec![],
                tuned_bindings: vec![],
                arg_bindings: vec![],
            },
        ],
        startup_tuning: vec![],
        tensors: vec![],
        core_parameters: vec![],
        speculative: Some(SpeculativeContract {
            method: "dflash2".to_string(),
            draft_tokens: 3,
            ring_entries: 10,
            target_layer_ids: vec![2, 6],
            ple_storage: "none".to_string(),
            valid_vocabulary: 512,
        }),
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
            name: "inputs.request_slots".to_string(),
            storage_class: StorageClass::RetainedStorage as i32,
            nbytes: 256,
            alignment: 256,
            sizing: None,
            relocations: vec![],
        },
        Allocation {
            id: 5,
            name: "inputs.request_gens".to_string(),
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
            name: "scratch.main".to_string(),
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
                maximum: 256,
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
                maximum: 256,
            }),
            relocations: vec![],
        },
        Allocation {
            id: 12,
            name: "inputs.spec_prefix_limit".to_string(),
            storage_class: StorageClass::RetainedStorage as i32,
            nbytes: 256,
            alignment: 256,
            sizing: None,
            relocations: vec![],
        },
    ];

    let initializers = vec![Initializer {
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
    }];

    let rank_body = RankBody {
        rank: 0,
        deployment_id: "apple10-spec-tp1".to_string(),
        allocations,
        initializers,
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
        deployment_id: "apple10-spec-tp1".to_string(),
        tensor_parallel: 1,
        contract: Some(serving),
        payloads: vec![],
        ranks: vec![],
    };

    let key = SigningKey::from_bytes(&[0x71; 32]);
    let core_body = CoreBody {
        format_version: SUPPORTED_PAYLOAD_FORMAT_VERSION,
        core_id: vec![0xD5; 32],
        model_identity: "synthetic-speculative-v1".to_string(),
        hardware_identity: "apple10".to_string(),
        publisher: Some(PublisherMetadata {
            namespace: "superalloy-test".to_string(),
            official_source: "https://example.invalid/spec".to_string(),
            development: true,
            license_name: "Apache-2.0".to_string(),
            license_link: "https://www.apache.org/licenses/LICENSE-2.0".to_string(),
            ranks: 1,
        }),
        payloads: vec![],
        assets: vec![],
        deployments: vec![],
    };
    let protected =
        sign_protected_core(&key, core_body, vec![(dep_body, vec![rank_body])]).unwrap();

    let ingot_path = dir.join("spec_core.safetensors");
    let named = vec![
        NamedPayload {
            payload_id: weight_id,
            directory_rel_path: "weights/script.safetensors".to_string(),
            packed_tensor_name: "weights.script".to_string(),
            bytes: &weight_buf,
        },
        NamedPayload {
            payload_id: enc_archive.payload_id,
            directory_rel_path: "deployments/apple10-spec-tp1/rank-0/archive.safetensors"
                .to_string(),
            packed_tensor_name: "deployments.apple10-spec-tp1.rank-0.archive".to_string(),
            bytes: &enc_archive.compressed_bytes,
        },
        NamedPayload {
            payload_id: enc_prog.payload_id,
            directory_rel_path: "deployments/apple10-spec-tp1/rank-0/programs.safetensors"
                .to_string(),
            packed_tensor_name: "deployments.apple10-spec-tp1.rank-0.programs".to_string(),
            bytes: &enc_prog.compressed_bytes,
        },
    ];
    write_packed_ingot(
        &ingot_path,
        &protected,
        vec!["apple10-spec-tp1".to_string()],
        &named,
    )
    .unwrap();

    let mut trust = PublisherTrustStore::new();
    trust
        .add_profile(PublisherProfile {
            name: "Test Spec".to_string(),
            namespace: "superalloy-test".to_string(),
            public_key: key.verifying_key().to_bytes(),
            development: true,
        })
        .unwrap();

    let verified = VerifiedCore::open(&ingot_path, &trust).unwrap();
    let authorized = verified.authorize("superalloy-test", true).unwrap();

    let mut load_cfg = ModelLoadConfig::default();
    load_cfg.cache_dir = dir.join("verified_cache");
    load_cfg.min_cached_tokens_per_active = 256;
    load_cfg.kv_pages_override = Some(32);
    load_cfg.state_rows_override = Some(16);

    let model = NativeModel::load(&authorized, load_cfg).expect("load speculative NativeModel");
    let tokenizer = NativeTokenizer::byte_fallback(512, vec![256]);
    let chat_template = ChatTemplate::from_authorized_core(&authorized).unwrap();
    let engine = EngineHandle::start(model, tokenizer, chat_template, None, EngineConfig::default())
        .expect("start speculative engine");
    let app = build_router(engine.clone());

    // 1. Verify GET /v1/models surfaces speculative_method, draft_tokens, prefill_chunk_size, page_tokens.
    let models_resp = app
        .clone()
        .oneshot(Request::builder().uri("/v1/models").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(models_resp.status(), StatusCode::OK);
    let models_json: Value = serde_json::from_slice(
        &models_resp.into_body().collect().await.unwrap().to_bytes(),
    )
    .unwrap();
    let m0 = &models_json["data"][0];
    assert_eq!(m0["speculative_method"], "dflash2");
    assert_eq!(m0["draft_tokens"], 3);
    assert_eq!(m0["prefill_chunk_size"], 256);
    assert_eq!(m0["page_tokens"], 64);
    assert!(m0["max_model_len"].as_u64().unwrap() >= 256);
    assert_eq!(m0["superalloy"]["input_modalities"], json!(["text"]));
    assert!(m0.get("input_modalities").is_none());

    // 2. Non-streaming chat completion: must emit "SpecOK!" and TRIM "JUNK" after EOS (256)!
    let chat_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "messages": [{"role": "user", "content": "run speculative"}],
                        "max_tokens": 32,
                        "return_token_ids": true
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(chat_resp.status(), StatusCode::OK);
    let chat_json: Value =
        serde_json::from_slice(&chat_resp.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(
        chat_json["choices"][0]["message"]["content"],
        "SpecOK!",
        "EOS trimming must exclude EOS and all trailing tokens after EOS"
    );
    assert_eq!(chat_json["choices"][0]["finish_reason"], "stop");
    assert_eq!(chat_json["usage"]["completion_tokens"], 7);

    // 3. SSE streaming chat completion + max_tokens cap (4 tokens -> "Spec", finish_reason=length).
    let sse_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "messages": [{"role": "user", "content": "stream speculative"}],
                        "max_tokens": 4,
                        "stream": true
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(sse_resp.status(), StatusCode::OK);
    let sse_text = String::from_utf8(
        sse_resp
            .into_body()
            .collect()
            .await
            .unwrap()
            .to_bytes()
            .to_vec(),
    )
    .unwrap();
    let mut streamed_content = String::new();
    let mut saw_length_finish = false;
    for line in sse_text.lines() {
        if let Some(data) = line.strip_prefix("data: ") {
            if data == "[DONE]" {
                continue;
            }
            if let Ok(v) = serde_json::from_str::<Value>(data) {
                if let Some(c) = v["choices"][0]["delta"]["content"].as_str() {
                    streamed_content.push_str(c);
                }
                if v["choices"][0]["finish_reason"] == "length" {
                    saw_length_finish = true;
                }
            }
        }
    }
    assert_eq!(streamed_content, "Spec");
    assert!(saw_length_finish);

    // 4. Verify Prometheus /metrics exposes all 9 M3 metrics and proves multi-token speculative acceptance!
    let metrics_resp = app
        .clone()
        .oneshot(Request::builder().uri("/metrics").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(metrics_resp.status(), StatusCode::OK);
    let metrics_text = String::from_utf8(
        metrics_resp
            .into_body()
            .collect()
            .await
            .unwrap()
            .to_bytes()
            .to_vec(),
    )
    .unwrap();

    for required in [
        "superalloy_prefill_tokens_total",
        "superalloy_decode_tokens_total",
        "superalloy_speculative_steps_total",
        "superalloy_speculative_drafted_tokens_total",
        "superalloy_speculative_accepted_tokens_total",
        "superalloy_prefix_cache_reused_tokens_total",
        "superalloy_active_requests",
        "superalloy_kv_used_bytes",
        "superalloy_constrained_max_inflight",
    ] {
        assert!(
            parse_prometheus_metric(&metrics_text, required).is_some(),
            "missing required Prometheus metric `{required}` in:\n{metrics_text}"
        );
    }

    let spec_steps = parse_prometheus_metric(&metrics_text, "superalloy_speculative_steps_total").unwrap();
    let spec_drafted = parse_prometheus_metric(&metrics_text, "superalloy_speculative_drafted_tokens_total").unwrap();
    let spec_accepted = parse_prometheus_metric(&metrics_text, "superalloy_speculative_accepted_tokens_total").unwrap();
    let prefill_toks = parse_prometheus_metric(&metrics_text, "superalloy_prefill_tokens_total").unwrap();
    let decode_toks = parse_prometheus_metric(&metrics_text, "superalloy_decode_tokens_total").unwrap();

    assert!(spec_steps >= 2, "expected >= 2 speculative steps, got {spec_steps}");
    assert!(spec_drafted >= 4, "expected >= 4 drafted tokens, got {spec_drafted}");
    assert!(
        spec_accepted > spec_steps,
        "expected multi-token speculative emission (accepted {spec_accepted} > steps {spec_steps})"
    );
    assert!(prefill_toks > 0, "expected prefill_tokens_total > 0");
    assert_eq!(decode_toks, 11, "7 tokens from first request + 4 from second");

    engine.shutdown_drain();
}

#[tokio::test]
async fn tier1_served_model_name_verify_weights_and_kv_limit_e2e() {
    use superalloy_forge::{KvCacheLimit, MemoryLimit};

    let dir = temp_dir("tier1_flags_e2e");
    let _cleanup = TempCleanup(dir.clone());

    let (ingot_path, trust, ns) = build_real_metal4_ingot(&dir, b"Alias OK!");
    let verified = VerifiedCore::open(&ingot_path, &trust).expect("verify core");
    let authorized = verified.authorize(&ns, false).expect("authorize core");

    let model = NativeModel::load(
        &authorized,
        ModelLoadConfig {
            cache_dir: dir.join("verified_cache"),
            memory_limit: Some(MemoryLimit::Fraction(0.8)),
            kv_cache_limit: KvCacheLimit::Context,
            max_concurrency_override: Some(1),
            max_context_override: Some(256),
            verify_weights: true,
            ..ModelLoadConfig::default()
        },
    )
    .expect("NativeModel::load with Tier 1 limits and verify_weights");
    assert_eq!(model.sizing.effective_max_active, 1);
    assert_eq!(model.sizing.effective_max_context, 256);
    // H5: KvCacheLimit::Context allocates +1 output headroom page so full-context prompts pass admission.
    assert_eq!(
        model.sizing.total_kv_pages,
        (256u64.div_ceil(model.sizing.page_tokens) + 1) as u32
    );

    let tok = NativeTokenizer::from_authorized_core(&authorized, 512, vec![256]).unwrap();
    let tmpl = ChatTemplate::from_authorized_core(&authorized).unwrap();
    let engine = EngineHandle::start(
        model,
        tok,
        tmpl,
        None,
        EngineConfig {
            served_model_name: Some("my-custom-alias".to_string()),
            mtp_draft_tokens: Some(0),
            ..EngineConfig::default()
        },
    )
    .expect("EngineHandle::start");
    let app = build_router(engine.clone());

    // 1. /v1/models advertises `my-custom-alias`, `max_model_len = 512`, `max_concurrency = 1`, `speculative_method = none`.
    let resp = app
        .clone()
        .oneshot(Request::builder().uri("/v1/models").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let body: Value =
        serde_json::from_slice(&resp.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(body["data"][0]["id"], "my-custom-alias");
    assert_eq!(body["data"][0]["canonical_model_id"], "org/synthetic-metal4-test");
    assert_eq!(body["data"][0]["max_model_len"], 256);
    assert_eq!(body["data"][0]["max_concurrency"], 1);
    assert_eq!(body["data"][0]["speculative_method"], "none");
    assert_eq!(body["data"][0]["draft_tokens"], 0);
    assert_eq!(body["data"][0]["superalloy"]["input_modalities"], json!(["text"]));
    assert!(body["data"][0].get("input_modalities").is_none());

    let get_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/v1/models/my-custom-alias")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(get_resp.status(), StatusCode::OK);
    let get_body: Value =
        serde_json::from_slice(&get_resp.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(get_body["superalloy"]["input_modalities"], json!(["text"]));
    assert!(get_body.get("input_modalities").is_none());

    // 2. BOTH served alias AND canonical model ID are accepted on /v1/chat/completions,
    //    /v1/completions, /v1/responses, and /v1/messages; unknown model is rejected!
    for model_name in ["my-custom-alias", "org/synthetic-metal4-test"] {
        let r_chat = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        json!({
                            "model": model_name,
                            "messages": [{"role": "user", "content": "hi"}],
                            "max_tokens": 16
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(r_chat.status(), StatusCode::OK, "chat failed for {model_name}");

        let r_cmpl = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        json!({"model": model_name, "prompt": "hi", "max_tokens": 16}).to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(r_cmpl.status(), StatusCode::OK, "completions failed for {model_name}");

        let r_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/responses")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        json!({"model": model_name, "input": "hi", "max_output_tokens": 16})
                            .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(r_resp.status(), StatusCode::OK, "responses failed for {model_name}");

        let r_msg = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/messages")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        json!({
                            "model": model_name,
                            "messages": [{"role": "user", "content": "hi"}],
                            "max_tokens": 16
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(r_msg.status(), StatusCode::OK, "messages failed for {model_name}");
    }

    let r_bad = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "nonexistent-model",
                        "messages": [{"role": "user", "content": "hi"}]
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r_bad.status(), StatusCode::BAD_REQUEST);

    // 3. H5 E2E: under `KvCacheLimit::Context` with `max_model_len = 256`, a prompt of exact
    //    length 256 tokens MUST pass admission and succeed (no off-by-one rejection!).
    let r_exact_ctx = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "my-custom-alias",
                        "prompt": "a".repeat(256),
                        "max_tokens": 8
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(
        r_exact_ctx.status(),
        StatusCode::OK,
        "H5: exact max_model_len prompt must succeed under KvCacheLimit::Context"
    );

    engine.shutdown_drain();
}

const PREFIX_CACHE_AND_THINK_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

// Non-terminal Prefill step: writes a deterministic marker into ContinuationPool[slot]
// and emits a valid Running ABI 6 completion record with 0 emitted tokens.
kernel void prefill_stamp_step(
    device const int* frame_index_buf [[buffer(0)]],
    device const long* submission_seq_buf [[buffer(1)]],
    device const int* request_slots [[buffer(2)]],
    device const long* request_gens [[buffer(3)]],
    device long* completion_records [[buffer(4)]],
    device uint* continuation_pool [[buffer(5)]],
    uint tid [[thread_position_in_grid]])
{
    const uint C = 4u;
    const uint T = 8u;
    const uint STRIDE = 16u + T;
    const uint ROW_WORDS = 256u; // 1024 B / 4 B
    if (tid >= C) return;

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

    // Stamp ContinuationPool[slot] with 0xC0FFEE42 so UMA snapshot -> restore can be verified!
    continuation_pool[uint(slot) * ROW_WORDS] = 0xC0FFEE42u;

    completion_records[base + 0] = gen;
    completion_records[base + 1] = seq;
    completion_records[base + 2] = 64;
    completion_records[base + 3] = 0;
    completion_records[base + 4] = 0;
    completion_records[base + 5] = 1; // Running
    completion_records[base + 8] = 0; // emitted_count = 0 for non-terminal Prefill
    completion_records[base + 12] = -1;
    completion_records[base + 13] = -1;
    completion_records[base + 15] = 0;
    for (uint k = 0; k < T; ++k) {
        completion_records[base + 16 + k] = -1;
    }
}

// TerminalPrefill / Decode step: verifies ContinuationPool[slot] has the 0xC0FFEE42 stamp
// (written by Prefill on Turn 1, and restored via UMA copy_state_row on Turn 2+!). If missing,
// returns status=Error (poisoning the test immediately so silent UMA restore failure is impossible).
kernel void verify_stamp_emit_step(
    device const uint* token_script [[buffer(0)]],
    device const int* frame_index_buf [[buffer(1)]],
    device const long* submission_seq_buf [[buffer(2)]],
    device const int* request_slots [[buffer(3)]],
    device const long* request_gens [[buffer(4)]],
    device long* completion_records [[buffer(5)]],
    device ulong* step_counters [[buffer(6)]],
    device uint* continuation_pool [[buffer(7)]],
    uint tid [[thread_position_in_grid]])
{
    const uint C = 4u;
    const uint T = 8u;
    const uint STRIDE = 16u + T;
    const uint ROW_WORDS = 256u;
    if (tid >= C) return;

    int frame = frame_index_buf[0] & 1;
    long seq = submission_seq_buf[0];
    int slot = request_slots[tid];
    long gen = request_gens[tid];

    uint base = (uint(frame) * C + tid) * STRIDE;
    for (uint i = 0; i < STRIDE; ++i) {
        completion_records[base + i] = 0;
    }
    if (slot <= 0) {
        completion_records[base + 5] = 0;
        completion_records[base + 12] = -1;
        completion_records[base + 13] = -1;
        return;
    }

    uint stamp = continuation_pool[uint(slot) * ROW_WORDS];
    if (stamp != 0xC0FFEE42u) {
        completion_records[base + 0] = gen;
        completion_records[base + 1] = seq;
        completion_records[base + 5] = 4; // CompletionStatus::Error!
        completion_records[base + 6] = 99;
        completion_records[base + 12] = -1;
        completion_records[base + 13] = -1;
        return;
    }

    uint script_len = token_script[0];
    ulong counter = step_counters[tid];
    if (step_counters[C + tid] != ulong(gen)) {
        counter = 0;
        step_counters[C + tid] = ulong(gen);
    }
    uint tok_idx = uint(counter % max(script_len, 1u));
    uint tok = token_script[1u + tok_idx];
    counter += 1;
    step_counters[tid] = counter;

    long status = (counter >= ulong(script_len)) ? 2 : 1;
    completion_records[base + 0] = gen;
    completion_records[base + 1] = seq;
    completion_records[base + 2] = long(counter);
    completion_records[base + 3] = long(counter);
    completion_records[base + 4] = long(tok);
    completion_records[base + 5] = status;
    completion_records[base + 8] = 1;
    completion_records[base + 12] = -1;
    completion_records[base + 13] = -1;
    completion_records[base + 15] = 1;
    completion_records[base + 16] = long(tok);
    for (uint k = 1; k < T; ++k) {
        completion_records[base + 16 + k] = -1;
    }
}
"#;

#[tokio::test]
async fn e2e_metal4_prompt_opened_think_and_multiturn_prefix_cache_hit() {
    let dir = temp_dir("prefix_cache_think_e2e");
    let _cleanup = TempCleanup(dir.clone());

    // Script simulates tagged-reasoning output when `<think>` was already opened in the prompt:
    // generates reasoning text, then `</think>\n`, then clean content!
    let script_bytes = b"step 1: add 2+2</think>\nThe answer is 4.";

    let dev = Device::open(0).expect("Metal 4 device required on M5 Pro");
    let comp = dev.create_compiler(true).expect("create compiler");
    let lib = comp
        .compile_library(PREFIX_CACHE_AND_THINK_MSL, None)
        .expect("compile prefix cache MSL");
    let _p0 = comp
        .build_pipeline(&lib, "prefill_stamp_step", "prefill_stamp_step", 0, false)
        .expect("build prefill_stamp_step");
    let _p1 = comp
        .build_pipeline(
            &lib,
            "verify_stamp_emit_step",
            "verify_stamp_emit_step",
            0,
            false,
        )
        .expect("build verify_stamp_emit_step");
    let archive_tmp = dir.join("prefix_cache.mtl4archive");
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

    let prefill_op = SymbolicOp::ComputeDispatch {
        pipeline_idx: 0,
        grid: [1, 1, 1],
        tg: [4, 1, 1],
        tg_mem_bytes: 0,
        barrier_before: 0,
        bindings: vec![
            SymbolicArg::BufferOffset { slot: 0, allocation_id: 2, byte_offset: 0 },
            SymbolicArg::BufferOffset { slot: 1, allocation_id: 3, byte_offset: 0 },
            SymbolicArg::BufferOffset { slot: 2, allocation_id: 4, byte_offset: 0 },
            SymbolicArg::BufferOffset { slot: 3, allocation_id: 5, byte_offset: 0 },
            SymbolicArg::BufferOffset { slot: 4, allocation_id: 6, byte_offset: 0 },
            SymbolicArg::BufferOffset { slot: 5, allocation_id: 9, byte_offset: 0 },
        ],
    };
    let emit_op = SymbolicOp::ComputeDispatch {
        pipeline_idx: 1,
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
            SymbolicArg::BufferOffset { slot: 5, allocation_id: 6, byte_offset: 0 },
            SymbolicArg::BufferOffset { slot: 6, allocation_id: 8, byte_offset: 0 },
            SymbolicArg::BufferOffset { slot: 7, allocation_id: 9, byte_offset: 0 },
        ],
    };

    let bundle = SerializedProgramBundle {
        version: PROGRAM_BUNDLE_VERSION,
        pipelines: vec![
            PipelineSpec {
                fn_name: "prefill_stamp_step".to_string(),
                archive_label: "prefill_stamp_step".to_string(),
                req_threads_x: 0,
                support_icb: false,
            },
            PipelineSpec {
                fn_name: "verify_stamp_emit_step".to_string(),
                archive_label: "verify_stamp_emit_step".to_string(),
                req_threads_x: 0,
                support_icb: false,
            },
        ],
        programs: vec![
            SerializedProgram {
                name: "prefill_64".to_string(),
                ops: vec![prefill_op],
            },
            SerializedProgram {
                name: "terminal_prefill_256".to_string(),
                ops: vec![emit_op.clone()],
            },
            SerializedProgram {
                name: "decode_b1".to_string(),
                ops: vec![emit_op],
            },
        ],
    };
    let bundle_bytes = bundle.to_bytes().expect("serialize bundle");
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
    ];

    let serving = ServingContract {
        model_id: "org/tagged-prefix-think-e2e".to_string(),
        identity: "tagged-prefix-think-e2e-v1".to_string(),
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
                temperature: Some(SamplingFloatRange { min: Some(0.01), max: Some(2.0) }),
                top_k: Some(SamplingIntRange { min: Some(0), max: Some(512) }),
                top_p: Some(SamplingFloatRange { min: Some(0.01), max: Some(1.0) }),
                min_p: Some(SamplingFloatRange { min: Some(0.0), max: Some(1.0) }),
                repetition_penalty: Some(SamplingFloatRange { min: Some(0.5), max: Some(2.0) }),
                presence_penalty: Some(SamplingFloatRange { min: Some(-2.0), max: Some(2.0) }),
                frequency_penalty: Some(SamplingFloatRange { min: Some(-2.0), max: Some(2.0) }),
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
                PagePlane { name: "kv.L0.k".to_string(), unit_bytes: 4096 },
                PagePlane { name: "kv.L0.v".to_string(), unit_bytes: 4096 },
            ],
            row_plane_name: "state.continuation_pool".to_string(),
            row_bytes: 1024,
        }),
        continuation: Some(ContinuationLayout {
            row_bytes: 1024,
            regions: vec![StateRegion {
                name: "stamp".to_string(),
                offset_bytes: 0,
                size_bytes: 1024,
            }],
            state_rows_per_request: 1,
        }),
        max_active: 4,
        max_sequence_tokens: 4096,
        prefill_chunk_size: 64,
        page_tokens: 64,
        completion_token_capacity: 8,
        reserve_bytes: Some(0),
        embedding_tables: vec![],
        graphs: vec![
            GraphContract {
                name: "prefill_64".to_string(),
                kind: ProgramKind::Prefill as i32,
                batch_capacity: 1,
                token_capacity: 64,
                prefill_capacity: 64,
                draft_tokens: None,
                verify_tokens: None,
                packed_token_capacity: 64,
                state_rows_per_request: 1,
                inputs: common_inputs.clone(),
                state: vec![],
                draft_cursor: None,
                embedding_tables: vec![],
                tuned_bindings: vec![],
                arg_bindings: vec![],
            },
            GraphContract {
                name: "terminal_prefill_256".to_string(),
                kind: ProgramKind::TerminalPrefill as i32,
                batch_capacity: 1,
                token_capacity: 256,
                prefill_capacity: 256,
                draft_tokens: None,
                verify_tokens: None,
                packed_token_capacity: 256,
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
                packed_token_capacity: 1,
                state_rows_per_request: 1,
                inputs: common_inputs,
                state: vec![],
                draft_cursor: None,
                embedding_tables: vec![],
                tuned_bindings: vec![],
                arg_bindings: vec![],
            },
        ],
        startup_tuning: vec![],
        tensors: vec![],
        core_parameters: vec![],
        speculative: None,
    };

    let allocations = vec![
        Allocation {
            id: 1,
            name: "weights.token_script".to_string(),
            storage_class: StorageClass::PersistentWeights as i32,
            nbytes: weight_buf.len() as u64,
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
            name: "inputs.request_slots".to_string(),
            storage_class: StorageClass::RetainedStorage as i32,
            nbytes: 256,
            alignment: 256,
            sizing: None,
            relocations: vec![],
        },
        Allocation {
            id: 5,
            name: "inputs.request_gens".to_string(),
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
            id: 8,
            name: "state.step_counters".to_string(),
            storage_class: StorageClass::RetainedStorage as i32,
            nbytes: 1024,
            alignment: 256,
            sizing: None,
            relocations: vec![],
        },
        Allocation {
            id: 9,
            name: "state.continuation_pool".to_string(),
            storage_class: StorageClass::RetainedStorage as i32,
            nbytes: 0,
            alignment: 256,
            sizing: Some(DynamicSizing {
                group: DynamicCapacityGroup::StateRows as i32,
                unit_bytes: 1024,
                maximum: 32,
            }),
            relocations: vec![],
        },
        Allocation {
            id: 10,
            name: "kv.L0.k".to_string(),
            storage_class: StorageClass::RetainedStorage as i32,
            nbytes: 0,
            alignment: 4096,
            sizing: Some(DynamicSizing {
                group: DynamicCapacityGroup::KvPages as i32,
                unit_bytes: 4096,
                maximum: 64,
            }),
            relocations: vec![],
        },
        Allocation {
            id: 11,
            name: "kv.L0.v".to_string(),
            storage_class: StorageClass::RetainedStorage as i32,
            nbytes: 0,
            alignment: 4096,
            sizing: Some(DynamicSizing {
                group: DynamicCapacityGroup::KvPages as i32,
                unit_bytes: 4096,
                maximum: 64,
            }),
            relocations: vec![],
        },
    ];

    let rank_body = RankBody {
        rank: 0,
        deployment_id: "m5pro-prefix-cache-e2e".to_string(),
        allocations,
        initializers: vec![Initializer {
            allocation_id: 1,
            destination_offset: 0,
            source: Some(PayloadUse {
                slice: Some(PayloadSlice {
                    payload_id: weight_id.to_vec(),
                    offset: 0,
                    nbytes: weight_buf.len() as u64,
                }),
                role: PayloadRole::Weights as i32,
            }),
        }],
        resources: vec![enc_archive.resource, enc_prog.resource],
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
    };

    let dep_body = DeploymentBody {
        deployment_id: "m5pro-prefix-cache-e2e".to_string(),
        tensor_parallel: 1,
        contract: Some(serving),
        payloads: vec![],
        ranks: vec![],
    };
    let core_body = CoreBody {
        format_version: SUPPORTED_PAYLOAD_FORMAT_VERSION,
        core_id: vec![0x66; 32],
        model_identity: "tagged-prefix-think-e2e-v1".to_string(),
        hardware_identity: "apple10".to_string(),
        publisher: Some(PublisherMetadata {
            namespace: "org".to_string(),
            official_source: "https://example.org/tagged-model".to_string(),
            development: true,
            license_name: "Apache-2.0".to_string(),
            license_link: "https://apache.org/licenses/LICENSE-2.0".to_string(),
            ranks: 1,
        }),
        assets: vec![],
        payloads: vec![],
        deployments: vec![],
    };

    let signing_key = SigningKey::from_bytes(&[0x55u8; 32]);
    let protected = sign_protected_core(&signing_key, core_body, vec![(dep_body, vec![rank_body])])
        .expect("sign core");
    let ingot_path = dir.join("prefix_think.ingot");
    write_packed_ingot(
        &ingot_path,
        &protected,
        vec!["m5pro-prefix-cache-e2e".to_string()],
        &[
            NamedPayload {
                payload_id: weight_id,
                directory_rel_path: String::new(),
                packed_tensor_name: "weights.token_script".to_string(),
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
    .expect("write ingot");

    let mut trust = PublisherTrustStore::new();
    trust
        .add_profile(PublisherProfile {
            name: "Local Test".to_string(),
            namespace: "org".to_string(),
            public_key: signing_key.verifying_key().to_bytes(),
            development: true,
        })
        .expect("add profile");
    let verified = VerifiedCore::open(&ingot_path, &trust).expect("verify ingot");
    let authorized = verified.authorize("org", true).expect("authorize ingot");
    let model = NativeModel::load(
        &authorized,
        ModelLoadConfig {
            cache_dir: dir.join("cache"),
            kv_pages_override: Some(32),
            state_rows_override: Some(16),
            min_cached_tokens_per_active: 64,
            ..Default::default()
        },
    )
    .expect("load model");
    assert!(!model.has_unpaged_local_kv());

    // ChatML-style chat template that appends `<think>\n` at the end of the prompt when
    // `enable_thinking` is not false, and renders prior `reasoning_content` verbatim!
    let tmpl = ChatTemplate::new(
        r#"{%- for m in messages -%}
<|im_start|>{{ m.role }}
{%- if m.role == "assistant" and m.reasoning_content %}
<think>
{{ m.reasoning_content }}
</think>
{% endif %}{{ m.content }}<|im_end|>
{% endfor -%}
{%- if add_generation_prompt -%}<|im_start|>assistant
{% if enable_thinking is defined and not enable_thinking %}<think>

</think>

{% else %}<think>
{% endif %}{%- endif -%}"#
            .to_string(),
    )
    .expect("compile tagged template");
    let tok = NativeTokenizer::byte_fallback(512, vec![256]);

    let engine = EngineHandle::start(
        model,
        tok,
        tmpl,
        None,
        EngineConfig {
            // This E2E test uses a compact ~180-token prompt with only `prefill_64` +
            // `terminal_prefill_256` to exercise page-aligned UMA snapshot/restore across turns.
            policy: PolicyConfig::balanced()
                .with_overrides(None, None, Some(1.0), None, None, None, None),
            ..EngineConfig::default()
        },
    )
    .expect("start engine");
    let app = build_router(engine.clone());

    let long_sys = "You are a careful mathematical assistant who explains every step clearly and verifies arithmetic.";

    // Turn 1 (JSON): cold prefill > 64 tokens -> pauses at page boundary, snapshots slot -> snap,
    // emits prompt-opened `<think>` reasoning into `reasoning_content` with zero `</think>` leak!
    let r1 = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "messages": [
                            {"role": "system", "content": long_sys},
                            {"role": "user", "content": "What is 2+2?"}
                        ],
                        "max_tokens": 64
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r1.status(), StatusCode::OK);
    let j1: Value = serde_json::from_slice(&r1.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(j1["choices"][0]["message"]["reasoning_content"], "step 1: add 2+2");
    assert_eq!(j1["choices"][0]["message"]["content"], "The answer is 4.");
    assert!(!j1["choices"][0]["message"]["content"].as_str().unwrap().contains("</think>"));
    assert_eq!(j1["usage"]["prompt_tokens_details"]["cached_tokens"], 0);

    // Turn 2 (JSON): shares Turn 1's 128-token system prefix on a FRESH slot (`slot = 2`, whose
    // ContinuationPool row starts all-zero!), with `< 64` uncached tail tokens so `prefill_64`
    // does NOT run at all! `verify_stamp_emit_step` ONLY succeeds if Turn 1 snapshotted
    // `slot 1 -> snap` AND Turn 2 restored `snap -> slot 2` via UMA `copy_state_row`!
    let r2 = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "messages": [
                            {"role": "system", "content": long_sys},
                            {"role": "user", "content": "3+3?"}
                        ],
                        "max_tokens": 64
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    let s2 = r2.status();
    let b2 = r2.into_body().collect().await.unwrap().to_bytes();
    assert_eq!(s2, StatusCode::OK, "Turn 2 failed: {}", String::from_utf8_lossy(&b2));
    let j2: Value = serde_json::from_slice(&b2).unwrap();
    assert_eq!(j2["choices"][0]["message"]["reasoning_content"], "step 1: add 2+2");
    assert_eq!(j2["choices"][0]["message"]["content"], "The answer is 4.");
    let cached2 = j2["usage"]["prompt_tokens_details"]["cached_tokens"]
        .as_u64()
        .expect("cached_tokens present");
    assert!(cached2 >= 64, "Turn 2 expected cached_tokens >= 64, got {cached2}");

    // Turn 3 (SSE): verifies streaming `reasoning_content` + clean `content` + SSE `cached_tokens`!
    let r3 = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "messages": [
                            {"role": "system", "content": long_sys},
                            {"role": "user", "content": "What is 2+2?"},
                            {
                                "role": "assistant",
                                "reasoning_content": "step 1: add 2+2",
                                "content": "The answer is 4."
                            },
                            {"role": "user", "content": "And 4+4?"}
                        ],
                        "stream": true,
                        "max_tokens": 64
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r3.status(), StatusCode::OK);
    let sse_text = String::from_utf8(r3.into_body().collect().await.unwrap().to_bytes().to_vec()).unwrap();
    let mut sse_reasoning = String::new();
    let mut sse_content = String::new();
    let mut sse_cached = 0u64;
    for line in sse_text.lines() {
        if let Some(payload) = line.strip_prefix("data: ") {
            if payload == "[DONE]" {
                continue;
            }
            if let Ok(v) = serde_json::from_str::<Value>(payload) {
                if let Some(r) = v["choices"][0]["delta"]["reasoning_content"].as_str() {
                    sse_reasoning.push_str(r);
                }
                if let Some(c) = v["choices"][0]["delta"]["content"].as_str() {
                    sse_content.push_str(c);
                }
                if let Some(ct) = v["usage"]["prompt_tokens_details"]["cached_tokens"].as_u64() {
                    sse_cached = ct;
                }
            }
        }
    }
    assert_eq!(sse_reasoning, "step 1: add 2+2");
    assert_eq!(sse_content, "The answer is 4.");
    assert!(sse_cached >= 64, "SSE Turn 3 expected cached_tokens >= 64, got {sse_cached}");

    // Turn 4 (/v1/messages JSON): verifies Anthropic `thinking` block + `cache_read_input_tokens`!
    let r4 = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/messages")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "system": long_sys,
                        "messages": [{"role": "user", "content": "What is 2+2? And 5+5?"}],
                        "max_tokens": 64
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r4.status(), StatusCode::OK);
    let j4: Value = serde_json::from_slice(&r4.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(j4["content"][0]["type"], "thinking");
    assert_eq!(j4["content"][0]["thinking"], "step 1: add 2+2");
    assert_eq!(j4["content"][1]["type"], "text");
    assert_eq!(j4["content"][1]["text"], "The answer is 4.");
    assert!(
        j4["usage"]["cache_read_input_tokens"].as_u64().unwrap_or(0) >= 64,
        "expected cache_read_input_tokens >= 64: {j4}"
    );

    // Turn 5 (/v1/messages SSE + array-of-blocks `system`): verifies Anthropic SSE lifecycle!
    let r5 = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/messages")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "system": [{"type": "text", "text": long_sys}],
                        "messages": [{"role": "user", "content": "Stream me the answer"}],
                        "stream": true,
                        "max_tokens": 64
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r5.status(), StatusCode::OK);
    let msg_sse = String::from_utf8(r5.into_body().collect().await.unwrap().to_bytes().to_vec()).unwrap();
    assert!(msg_sse.contains("event: message_start"), "missing message_start: {msg_sse}");
    assert!(msg_sse.contains("event: content_block_start"), "missing content_block_start: {msg_sse}");
    assert!(msg_sse.contains("event: content_block_delta"), "missing content_block_delta: {msg_sse}");
    assert!(msg_sse.contains("event: content_block_stop"), "missing content_block_stop: {msg_sse}");
    assert!(msg_sse.contains("event: message_delta"), "missing message_delta: {msg_sse}");
    assert!(msg_sse.contains("event: message_stop"), "missing message_stop: {msg_sse}");
    assert!(msg_sse.contains("\"stop_reason\""), "missing stop_reason in message_delta: {msg_sse}");

    // Turn 6 (POST /tokenize — prompt & messages): verifies #1037 endpoint!
    let r_tok_prompt = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/tokenize")
                .header("content-type", "application/json")
                .body(Body::from(json!({"prompt": "Hello"}).to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r_tok_prompt.status(), StatusCode::OK);
    let j_tok: Value = serde_json::from_slice(
        &r_tok_prompt.into_body().collect().await.unwrap().to_bytes(),
    )
    .unwrap();
    assert_eq!(j_tok["count"], 5);
    assert_eq!(j_tok["tokens"].as_array().unwrap().len(), 5);

    let r_tok_msgs = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/tokenize")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({"messages": [{"role": "user", "content": "Hi"}]}).to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r_tok_msgs.status(), StatusCode::OK);
    let j_tok_m: Value = serde_json::from_slice(
        &r_tok_msgs.into_body().collect().await.unwrap().to_bytes(),
    )
    .unwrap();
    assert!(j_tok_m["count"].as_u64().unwrap() > 2);

    // Turn 7: Cache-Control: no-store (#1198) + cache_salt (#1141) + strict tool does NOT block `<think>` (C4)
    // + invalid float sampling returns HTTP 400 (M1)!
    let r_nostore = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .header("cache-control", "no-store")
                .body(Body::from(
                    json!({
                        "messages": [
                            {"role": "system", "content": long_sys},
                            {"role": "user", "content": "Isolated salt test"}
                        ],
                        "cache_salt": "tenant-alpha",
                        "tool_choice": "auto",
                        "tools": [{
                            "type": "function",
                            "function": {
                                "name": "lookup",
                                "strict": true,
                                "parameters": {"type": "object", "properties": {"q": {"type": "string"}}}
                            }
                        }],
                        "max_tokens": 64
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r_nostore.status(), StatusCode::OK);
    let j_ns: Value = serde_json::from_slice(
        &r_nostore.into_body().collect().await.unwrap().to_bytes(),
    )
    .unwrap();
    // Strict tool did NOT compile raw JSON root grammar -> `<think>` still parsed cleanly!
    assert_eq!(j_ns["choices"][0]["message"]["reasoning_content"], "step 1: add 2+2");
    assert_eq!(j_ns["usage"]["prompt_tokens_details"]["cached_tokens"], 0);

    let r_bad_sampling = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "messages": [{"role": "user", "content": "hi"}],
                        "top_p": 1.5
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r_bad_sampling.status(), StatusCode::BAD_REQUEST);

    // Check Prometheus `/metrics` reports `superalloy_prefix_hits_total >= 3` AND all 7 vLLM-parity histograms!
    let rm = app
        .clone()
        .oneshot(Request::builder().uri("/metrics").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(rm.status(), StatusCode::OK);
    let mtext = String::from_utf8(rm.into_body().collect().await.unwrap().to_bytes().to_vec()).unwrap();
    let hits: u64 = mtext
        .lines()
        .find_map(|l| l.strip_prefix("superalloy_prefix_hits_total "))
        .and_then(|v| v.trim().parse().ok())
        .expect("superalloy_prefix_hits_total metric");
    assert!(hits >= 3, "expected prefix_hits_total >= 3, got {hits}\n{mtext}");
    for hist in [
        "superalloy_time_to_first_token_seconds_count",
        "superalloy_time_per_output_token_seconds_count",
        "superalloy_inter_token_latency_seconds_count",
        "superalloy_request_prefill_time_seconds_count",
        "superalloy_request_decode_time_seconds_count",
        "superalloy_request_prompt_tokens_count",
        "superalloy_request_generation_tokens_count",
    ] {
        assert!(mtext.contains(hist), "missing vLLM-parity histogram {hist} in /metrics");
    }

    engine.shutdown_drain();
}

/// Real MSL 4.1 kernel verifying GPU-side autoregressive state propagation AND strict monotonic
/// `decode_positions` / `consumed_tokens` validation across overlapped 2-frame Metal 4 pipelining!
///
/// If CPU ever stages a stale or duplicate position under `inflight == 2`, this kernel reports
/// ABI 6 `CompletionStatus::Error` (`error_code = 42`), permanently poisoning the executor and
/// failing the test immediately!
const PIPELINED_DECODE_CHECK_MSL: &str = r#"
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

fn build_pipelined_metal4_ingot(
    dir: &PathBuf,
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

#[tokio::test]
async fn e2e_metal4_two_frame_pipelining_overlap_eos_trim_poison_scratch_and_fallback() {
    let dir = temp_dir("pipelined_metal4");
    let _cleanup = TempCleanup(dir.clone());

    let script = b"0123456789ABCDEF";
    let (ingot_path, trust, ns) = build_pipelined_metal4_ingot(&dir, script);
    let verified = VerifiedCore::open(&ingot_path, &trust).expect("verify core");
    let authorized = verified.authorize(&ns, true).expect("authorize core");

    // Part A: Direct `ProgramExecutor` Metal 4 hardware overlap proof (`inflight == 2`) with
    // `--poison-scratch` enabled and strict exclusive/3rd-frame rejection.
    {
        let cfg = ModelLoadConfig {
            cache_dir: dir.join("verified_cache_a"),
            poison_scratch: true,
            ..ModelLoadConfig::default()
        };
        let model = NativeModel::load(&authorized, cfg).expect("load model A");
        let res_before = model.residency_allocated_bytes();
        let poison = PoisonState::new();
        let constrained_max = std::sync::Arc::new(AtomicU64::new(0));
        let mut exec =
            ProgramExecutor::new(model, poison.clone(), constrained_max.clone()).expect("executor");

        let tp_idx = exec.model().program_index("terminal_prefill_256").unwrap();
        let dec_idx = exec.model().program_index("decode_b1").unwrap();

        // Step 0: TerminalPrefill (prompt length 4) at inflight == 1.
        exec.stage_input_write(4, 0, &[1i32, 0, 0, 0].iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>()).unwrap();
        exec.stage_input_write(5, 0, &[1i64, 0, 0, 0].iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>()).unwrap();
        exec.stage_input_write(14, 0, &[4i32, 0, 0, 0].iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>()).unwrap();
        let f_tp = exec.submit(tp_idx, PipeliningContext::default()).expect("submit tp");
        let done_tp = exec.wait_next_completion(5_000).unwrap().unwrap();
        assert_eq!(done_tp.fence, f_tp);
        assert_eq!(done_tp.records[0].tokens, vec![u32::from(b'0')]);

        // Submit TWO consecutive Decode frames (frame 0 at pos 4, frame 1 at pos 5) BEFORE waiting!
        let stage_decode = |exec: &mut ProgramExecutor, pos: i32| {
            exec.stage_input_write(4, 0, &[1i32, 0, 0, 0].iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>()).unwrap();
            exec.stage_input_write(5, 0, &[1i64, 0, 0, 0].iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>()).unwrap();
            exec.stage_input_write(12, 0, &[pos, -1, -1, -1].iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>()).unwrap();
            exec.stage_input_write(13, 0, &[i64::from(pos), 0, 0, 0].iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>()).unwrap();
        };
        stage_decode(&mut exec, 4);
        let f1 = exec.submit(dec_idx, PipeliningContext::default()).expect("submit frame 0");
        assert_eq!(exec.inflight_count(), 1);

        // Exclusive/constrained submission MUST fail while 1 frame is in flight!
        assert!(exec
            .submit(
                dec_idx,
                PipeliningContext {
                    has_active_grammar: true,
                    ..Default::default()
                },
            )
            .is_err());

        stage_decode(&mut exec, 5);
        let f2 = exec.submit(dec_idx, PipeliningContext::default()).expect("submit overlapped frame 1");
        assert_eq!(exec.inflight_count(), 2);
        assert_eq!(exec.max_inflight_observed(), 2);
        assert_eq!(exec.pipelined_frames_total(), 1);

        // 3rd simultaneous frame MUST be rejected!
        assert!(exec.submit(dec_idx, PipeliningContext::default()).is_err());

        let d1 = exec.wait_next_completion(5_000).unwrap().unwrap();
        let d2 = exec.wait_next_completion(5_000).unwrap().unwrap();
        assert_eq!(d1.fence, f1);
        assert_eq!(d2.fence, f2);
        assert_eq!(d1.records[0].tokens, vec![u32::from(b'1')]);
        assert_eq!(d2.records[0].tokens, vec![u32::from(b'2')]);
        assert!(!poison.is_poisoned());
        assert_eq!(exec.model().residency_allocated_bytes(), res_before);
        assert!(exec.shutdown_drain(Duration::from_secs(5)));
    }

    // Part B: Full `EngineHandle` + P-core worker + Axum HTTP E2E verifying real `inflight == 2`
    // overlap, GPU-checked monotonic positions, exact EOS trim, exact `max_tokens` boundary,
    // poison-scratch safety, and strict `inflight == 1` fallback on grammar & host stops!
    let cfg = ModelLoadConfig {
        cache_dir: dir.join("verified_cache_b"),
        poison_scratch: true,
        ..ModelLoadConfig::default()
    };
    let model = NativeModel::load(&authorized, cfg).expect("load model B");
    let tok = NativeTokenizer::byte_fallback(512, vec![256]);
    let tpl = ChatTemplate::new(
        "{% for m in messages %}{{ m.role }}: {{ m.content }}\n{% endfor %}assistant: ".to_string(),
    )
    .expect("template");
    let engine = EngineHandle::start(model, tok, tpl, None, EngineConfig::default())
        .expect("start pipelined engine");
    let app = build_router(engine.clone());

    // 1. Unconstrained decode running through all 16 scripted tokens to EOS:
    //    MUST achieve real `inflight == 2` overlap AND produce exact token parity with zero trailing tokens!
    let r_full = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "messages": [{"role": "user", "content": "pipeline test"}],
                        "max_tokens": 32
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r_full.status(), StatusCode::OK);
    let j_full: Value =
        serde_json::from_slice(&r_full.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(j_full["choices"][0]["message"]["content"], "0123456789ABCDEF");
    assert_eq!(j_full["choices"][0]["finish_reason"], "stop");
    assert!(!engine.is_poisoned(), "GPU position assertion must never poison");
    assert_eq!(
        engine.metrics.max_inflight_observed.load(Ordering::Acquire),
        2,
        "unconstrained GPU-propagated decode MUST achieve inflight == 2 overlap"
    );
    assert!(
        engine.metrics.pipelined_frames_total.load(Ordering::Relaxed) >= 1,
        "expected >= 1 overlapped pipelined frame"
    );

    // 2. Exact `max_tokens` boundary under `inflight == 2` (6 tokens, no EOS): ZERO over-generation!
    let r_len = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "messages": [{"role": "user", "content": "length boundary"}],
                        "max_tokens": 6
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r_len.status(), StatusCode::OK);
    let j_len: Value =
        serde_json::from_slice(&r_len.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(j_len["choices"][0]["message"]["content"], "012345");
    assert_eq!(j_len["choices"][0]["finish_reason"], "length");

    // 3. Host stop-sequence request MUST fall back to `inflight == 1` and trim cleanly!
    let r_stop = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "messages": [{"role": "user", "content": "stop fallback"}],
                        "stop": ["56"],
                        "max_tokens": 32
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r_stop.status(), StatusCode::OK);
    let j_stop: Value =
        serde_json::from_slice(&r_stop.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(j_stop["choices"][0]["message"]["content"], "01234");
    assert_eq!(j_stop["choices"][0]["finish_reason"], "stop");

    // 4. Verify Prometheus `/metrics` reports BOTH `superalloy_max_inflight 2` AND
    //    `superalloy_constrained_max_inflight 1`!
    let rm = app
        .clone()
        .oneshot(Request::builder().uri("/metrics").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(rm.status(), StatusCode::OK);
    let mtext = String::from_utf8(rm.into_body().collect().await.unwrap().to_bytes().to_vec()).unwrap();
    assert!(
        mtext.contains("superalloy_max_inflight 2\n"),
        "expected superalloy_max_inflight 2 in /metrics:\n{mtext}"
    );
    assert!(
        mtext.contains("superalloy_constrained_max_inflight 1\n"),
        "expected superalloy_constrained_max_inflight 1 in /metrics:\n{mtext}"
    );
    assert!(!engine.is_poisoned());

    engine.shutdown_drain();
}

#[test]
fn compute_dispatch_indirect_e2e_on_metal4() {
    let dir = temp_dir("indirect_dispatch");
    let _cleanup = TempCleanup(dir.clone());

    const INDIRECT_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

kernel void write_indirect_grid(
    device const uint* grid_in [[buffer(0)]],
    device uint* indirect_args [[buffer(1)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid == 0) {
        indirect_args[0] = grid_in[0];
        indirect_args[1] = grid_in[1];
        indirect_args[2] = grid_in[2];
    }
}

kernel void indirect_worker(
    device uint* out_buf [[buffer(0)]],
    uint3 gid [[thread_position_in_grid]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid_in_tg [[thread_position_in_threadgroup]])
{
    // Encode (tgid.x, tid_in_tg.x, gid.x) deterministically into out_buf[gid.x].
    out_buf[gid.x] = (tgid.x + 1u) * 1000u + tid_in_tg.x * 10u + gid.x + 1u;
}
"#;

    // 1. Compile real MSL 4.1 archive with both kernels.
    let dev = Device::open(0).expect("Metal 4 device required");
    let comp = dev.create_compiler(true).expect("create compiler");
    let lib = comp
        .compile_library(INDIRECT_MSL, None)
        .expect("compile indirect MSL 4.1");
    let _p0 = comp
        .build_pipeline(&lib, "write_indirect_grid", "write_indirect_grid", 0, false)
        .expect("build write_indirect_grid");
    let _p1 = comp
        .build_pipeline(&lib, "indirect_worker", "indirect_worker", 0, false)
        .expect("build indirect_worker");
    let archive_tmp = dir.join("indirect.mtl4archive");
    comp.flush_archive(&archive_tmp).expect("flush archive");
    let archive_bytes = fs::read(&archive_tmp).expect("read archive");

    // 2. Package into a real signed ingot using SymbolicOp::ComputeDispatchIndirect at offset 16.
    let enc_archive =
        encode_executable(1, ExecutableKind::Mtl4Archive, &archive_bytes).expect("encode archive");

    let bundle = SerializedProgramBundle {
        version: PROGRAM_BUNDLE_VERSION,
        pipelines: vec![
            PipelineSpec {
                fn_name: "write_indirect_grid".to_string(),
                archive_label: "write_indirect_grid".to_string(),
                req_threads_x: 0,
                support_icb: false,
            },
            PipelineSpec {
                fn_name: "indirect_worker".to_string(),
                archive_label: "indirect_worker".to_string(),
                req_threads_x: 0,
                support_icb: false,
            },
        ],
        programs: vec![SerializedProgram {
            name: "indirect_prog".to_string(),
            ops: vec![
                // Op 1: GPU writes {x, y, z} into alloc 2 at byte_offset 16.
                SymbolicOp::ComputeDispatch {
                    pipeline_idx: 0,
                    grid: [1, 1, 1],
                    tg: [1, 1, 1],
                    tg_mem_bytes: 0,
                    barrier_before: 0,
                    bindings: vec![
                        SymbolicArg::BufferOffset {
                            slot: 0,
                            allocation_id: 1,
                            byte_offset: 0,
                        },
                        SymbolicArg::BufferOffset {
                            slot: 1,
                            allocation_id: 2,
                            byte_offset: 16,
                        },
                        SymbolicArg::BufferOffset {
                            slot: 2,
                            allocation_id: 4,
                            byte_offset: 0,
                        },
                        SymbolicArg::BufferOffset {
                            slot: 3,
                            allocation_id: 5,
                            byte_offset: 0,
                        },
                        SymbolicArg::BufferOffset {
                            slot: 4,
                            allocation_id: 2,
                            byte_offset: 64,
                        },
                    ],
                },
                // Op 2: GPU indirectly dispatches `indirect_worker` reading {x, y, z} at alloc 2 + 16.
                SymbolicOp::ComputeDispatchIndirect {
                    pipeline_idx: 1,
                    indirect_allocation_id: 2,
                    indirect_offset: 16,
                    tg: [4, 1, 1],
                    tg_mem_bytes: 0,
                    barrier_before: 2, // DeviceFlush so Op 1's indirect args write is visible
                    bindings: vec![SymbolicArg::BufferOffset {
                        slot: 0,
                        allocation_id: 3,
                        byte_offset: 0,
                    }],
                },
            ],
        }],
    };
    let bundle_bytes = bundle.to_bytes().expect("serialize indirect bundle");
    let enc_prog =
        encode_executable(2, ExecutableKind::Program, &bundle_bytes).expect("encode program");

    let serving = ServingContract {
        model_id: "org/indirect-test".to_string(),
        identity: "indirect-test-v1".to_string(),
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
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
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
            planes: vec![PagePlane {
                name: "kv.layer0.k".to_string(),
                unit_bytes: 4096,
            }],
            row_plane_name: "continuation.rows".to_string(),
            row_bytes: 256,
        }),
        continuation: Some(ContinuationLayout {
            row_bytes: 256,
            regions: vec![],
            state_rows_per_request: 1,
        }),
        max_active: 1,
        max_sequence_tokens: 64,
        prefill_chunk_size: 64,
        page_tokens: 64,
        completion_token_capacity: 8,
        reserve_bytes: Some(64 * 1024 * 1024),
        embedding_tables: vec![],
        graphs: vec![GraphContract {
            name: "indirect_prog".to_string(),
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
        }],
        startup_tuning: vec![],
        tensors: vec![],
        core_parameters: vec![],
        speculative: None,
    };

    let make_ret = |id: u32, name: &str, nbytes: u64| Allocation {
        id,
        name: name.to_string(),
        storage_class: StorageClass::RetainedStorage as i32,
        nbytes,
        alignment: 256,
        sizing: None,
        relocations: vec![],
    };
    let allocations = vec![
        make_ret(1, "retained.grid_in", 256),
        make_ret(2, "retained.indirect_args", 256),
        make_ret(3, "retained.out_buf", 256),
        make_ret(4, ALLOC_FRAME_INDEX, 256),
        make_ret(5, ALLOC_SUBMISSION_SEQUENCE, 256),
        make_ret(6, ALLOC_COMPLETION_RECORDS, 4096),
    ];

    let rank_body = RankBody {
        rank: 0,
        deployment_id: "apple10-tp1".to_string(),
        allocations,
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
        core_id: vec![0x77; 32],
        model_identity: "indirect-test-v1".to_string(),
        hardware_identity: "apple10".to_string(),
        publisher: Some(PublisherMetadata {
            namespace: namespace.clone(),
            official_source: "https://example.invalid/superalloy-test/indirect".to_string(),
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

    let ingot_path = dir.join("indirect.safetensors");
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
    .expect("write packed ingot");

    let mut trust = PublisherTrustStore::new();
    trust
        .add_profile(PublisherProfile {
            name: "Local Test".to_string(),
            namespace: namespace.clone(),
            public_key: key.verifying_key().to_bytes(),
            development: true,
        })
        .expect("add profile");

    let verified = VerifiedCore::open(&ingot_path, &trust).expect("verify core");
    let authorized = verified.authorize(&namespace, true).expect("authorize core");
    let model = NativeModel::load(
        &authorized,
        ModelLoadConfig {
            cache_dir: dir.join("verified_cache"),
            state_rows_override: Some(4),
            kv_pages_override: Some(0),
            ..ModelLoadConfig::default()
        },
    )
    .expect("NativeModel::load indirect");

    let poison = PoisonState::new();
    let constrained_max = std::sync::Arc::new(AtomicU64::new(0));
    let mut exec = ProgramExecutor::new(model, poison, constrained_max).expect("executor");

    // Case 1: GPU writes {3, 1, 1} -> indirect dispatch runs 3 threadgroups x 4 threads = 12 threads!
    const SENTINEL: u32 = 0xCAFE_BABE;
    let init_out = vec![SENTINEL; 16];
    let init_out_bytes: Vec<u8> = init_out.iter().flat_map(|v| v.to_le_bytes()).collect();
    exec.model_mut()
        .allocation_mut(3)
        .unwrap()
        .buffer
        .as_bytes_mut()[..init_out_bytes.len()]
        .copy_from_slice(&init_out_bytes);
    let grid_311: [u32; 3] = [3, 1, 1];
    let grid_311_bytes: Vec<u8> = grid_311.iter().flat_map(|v| v.to_le_bytes()).collect();
    exec.stage_input_write(1, 0, &grid_311_bytes)
        .expect("stage {3,1,1}");

    let _fence1 = exec
        .submit(0, PipeliningContext::default())
        .expect("submit indirect {3,1,1}");
    exec.wait_next_completion(10_000)
        .expect("wait indirect {3,1,1}");
    assert!(!exec.is_poisoned());

    let out1: Vec<u32> = exec
        .model()
        .allocation(3)
        .unwrap()
        .buffer
        .read_vec(16)
        .expect("read out1");
    for gid in 0..12u32 {
        let tgid = gid / 4;
        let tid_in_tg = gid % 4;
        let expected = (tgid + 1) * 1000 + tid_in_tg * 10 + gid + 1;
        assert_eq!(
            out1[gid as usize], expected,
            "mismatch at gid={gid} for {{3,1,1}} indirect dispatch"
        );
    }
    for idx in 12..16 {
        assert_eq!(
            out1[idx], SENTINEL,
            "out-of-grid element {idx} must remain untouched sentinel"
        );
    }

    // Case 2: GPU writes {0, 0, 0} -> zero-dispatch executes 0 threadgroups cleanly!
    exec.model_mut()
        .allocation_mut(3)
        .unwrap()
        .buffer
        .as_bytes_mut()[..init_out_bytes.len()]
        .copy_from_slice(&init_out_bytes);
    let grid_000: [u32; 3] = [0, 0, 0];
    let grid_000_bytes: Vec<u8> = grid_000.iter().flat_map(|v| v.to_le_bytes()).collect();
    exec.stage_input_write(1, 0, &grid_000_bytes)
        .expect("stage {0,0,0}");

    let _fence2 = exec
        .submit(0, PipeliningContext::default())
        .expect("submit indirect {0,0,0}");
    exec.wait_next_completion(10_000)
        .expect("wait indirect {0,0,0}");
    assert!(!exec.is_poisoned());

    let out2: Vec<u32> = exec
        .model()
        .allocation(3)
        .unwrap()
        .buffer
        .read_vec(16)
        .expect("read out2");
    assert!(
        out2.iter().all(|&v| v == SENTINEL),
        "zero-dispatch {{0,0,0}} must not touch output buffer, got {out2:?}"
    );

    assert!(exec.shutdown_drain(Duration::from_secs(5)));
}

#[test]
fn e2e_split_speculative_auxiliary_draft_and_timing() {
    let dir = temp_dir("e2e_split_spec_aux");
    let _cleanup = TempCleanup(dir.clone());

    const SPLIT_SPEC_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

kernel void draft_write_tokens(
    device const int* seed_token [[buffer(0)]],
    device int* draft_out [[buffer(1)]],
    device const int* frame_idx_buf [[buffer(2)]],
    device const long* seq_buf [[buffer(3)]],
    device long* aux_obs [[buffer(4)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid == 0) {
        int base = seed_token[0];
        draft_out[0] = base + 1;
        draft_out[1] = base + 2;
        draft_out[2] = base + 3;
        aux_obs[0] = long(frame_idx_buf[0]);
        aux_obs[1] = seq_buf[0];
    }
}

kernel void verify_emit_completion(
    device const int* frame_idx_buf [[buffer(0)]],
    device const long* seq_buf [[buffer(1)]],
    device const int* host_sum_in [[buffer(2)]],
    device long* completions [[buffer(3)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid == 0) {
        int frame_idx = frame_idx_buf[0];
        long seq = seq_buf[0];
        // C = 1, T = 8 => stride = 24 i64 words per frame.
        long base = long(frame_idx) * 24L;
        for (int i = 0; i < 24; ++i) completions[base + i] = 0L;
        completions[base + 0] = 1L;          // generation
        completions[base + 1] = seq;         // submission_sequence
        completions[base + 2] = 4L;          // consumed_tokens
        completions[base + 3] = 2L;          // generated_tokens
        completions[base + 4] = long(host_sum_in[0]); // token_id
        completions[base + 5] = 1L;          // status = Running
        completions[base + 6] = 0L;          // error_code
        completions[base + 8] = 1L;          // emitted_count
        completions[base + 9] = 3L;          // offered_drafts
        completions[base + 10] = 0L;         // accepted_drafts
        completions[base + 12] = -1L;        // contract_reserved
        completions[base + 13] = -1L;        // draft_cache_consumed
        completions[base + 15] = 4L;         // verification_width
        completions[base + 16] = long(host_sum_in[0]); // tokens[0]
    }
}
"#;

    let dev = Device::open(0).expect("Metal 4 device required");
    let comp = dev.create_compiler(true).expect("create compiler");
    let lib = comp
        .compile_library(SPLIT_SPEC_MSL, None)
        .expect("compile split-spec MSL 4.1");
    let _p0 = comp
        .build_pipeline(&lib, "draft_write_tokens", "draft_write_tokens", 0, false)
        .expect("build draft_write_tokens");
    let _p1 = comp
        .build_pipeline(&lib, "verify_emit_completion", "verify_emit_completion", 0, false)
        .expect("build verify_emit_completion");
    let archive_tmp = dir.join("split_spec.mtl4archive");
    comp.flush_archive(&archive_tmp).expect("flush archive");
    let archive_bytes = fs::read(&archive_tmp).expect("read archive");

    let enc_archive =
        encode_executable(1, ExecutableKind::Mtl4Archive, &archive_bytes).expect("encode archive");

    let bundle = SerializedProgramBundle {
        version: PROGRAM_BUNDLE_VERSION,
        pipelines: vec![
            PipelineSpec {
                fn_name: "draft_write_tokens".to_string(),
                archive_label: "draft_write_tokens".to_string(),
                req_threads_x: 0,
                support_icb: false,
            },
            PipelineSpec {
                fn_name: "verify_emit_completion".to_string(),
                archive_label: "verify_emit_completion".to_string(),
                req_threads_x: 0,
                support_icb: false,
            },
        ],
        programs: vec![
            SerializedProgram {
                name: "spec_b1_d3".to_string(),
                ops: vec![SymbolicOp::ComputeDispatch {
                    pipeline_idx: 1,
                    grid: [1, 1, 1],
                    tg: [1, 1, 1],
                    tg_mem_bytes: 0,
                    barrier_before: 0,
                    bindings: vec![
                        SymbolicArg::BufferOffset {
                            slot: 0,
                            allocation_id: 4,
                            byte_offset: 0,
                        },
                        SymbolicArg::BufferOffset {
                            slot: 1,
                            allocation_id: 5,
                            byte_offset: 0,
                        },
                        SymbolicArg::BufferOffset {
                            slot: 2,
                            allocation_id: 3,
                            byte_offset: 0,
                        },
                        SymbolicArg::BufferOffset {
                            slot: 3,
                            allocation_id: 6,
                            byte_offset: 0,
                        },
                    ],
                }],
            },
            SerializedProgram {
                name: "spec_b1_d3__draft".to_string(),
                ops: vec![SymbolicOp::ComputeDispatch {
                    pipeline_idx: 0,
                    grid: [1, 1, 1],
                    tg: [1, 1, 1],
                    tg_mem_bytes: 0,
                    barrier_before: 0,
                    bindings: vec![
                        SymbolicArg::BufferOffset {
                            slot: 0,
                            allocation_id: 1,
                            byte_offset: 0,
                        },
                        SymbolicArg::BufferOffset {
                            slot: 1,
                            allocation_id: 2,
                            byte_offset: 16,
                        },
                        SymbolicArg::BufferOffset {
                            slot: 2,
                            allocation_id: 4,
                            byte_offset: 0,
                        },
                        SymbolicArg::BufferOffset {
                            slot: 3,
                            allocation_id: 5,
                            byte_offset: 0,
                        },
                        SymbolicArg::BufferOffset {
                            slot: 4,
                            allocation_id: 2,
                            byte_offset: 64,
                        },
                    ],
                }],
            },
        ],
    };
    let bundle_bytes = bundle.to_bytes().expect("serialize split-spec bundle");
    let enc_prog =
        encode_executable(2, ExecutableKind::Program, &bundle_bytes).expect("encode program");

    let serving = ServingContract {
        model_id: "org/split-spec-test".to_string(),
        identity: "split-spec-test-v1".to_string(),
        execution_abi: 6,
        model_contract_version: 3,
        payload_format_version: SUPPORTED_PAYLOAD_FORMAT_VERSION,
        vocab: Some(VocabContract {
            vocabulary: 512,
            input_vocabulary: 512,
            eos_token_ids: vec![0],
            rejected_tokens: vec![],
        }),
        sampling_defaults: Some(DefaultSamplingParameters {
            seed: Some(1),
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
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
            planes: vec![PagePlane {
                name: "kv.layer0.k".to_string(),
                unit_bytes: 4096,
            }],
            row_plane_name: "continuation.rows".to_string(),
            row_bytes: 256,
        }),
        continuation: Some(ContinuationLayout {
            row_bytes: 256,
            regions: vec![],
            state_rows_per_request: 1,
        }),
        max_active: 1,
        max_sequence_tokens: 64,
        prefill_chunk_size: 64,
        page_tokens: 64,
        completion_token_capacity: 8,
        reserve_bytes: Some(64 * 1024 * 1024),
        embedding_tables: vec![],
        graphs: vec![
            GraphContract {
                name: "spec_b1_d3".to_string(),
                kind: ProgramKind::Speculative as i32,
                batch_capacity: 1,
                token_capacity: 4,
                prefill_capacity: 0,
                draft_tokens: Some(3),
                verify_tokens: Some(4),
                packed_token_capacity: 4,
                state_rows_per_request: 1,
                inputs: vec![
                    ValueBinding {
                        allocation_id: 4,
                        byte_offset: 0,
                        source: ValueSource::FrameIndex as i32,
                        indexing: InputIndexing::Scalar as i32,
                        value_offset: 0,
                        padding: 0,
                        core_parameter_index: 0,
                        embedding_table_id: 0,
                    },
                    ValueBinding {
                        allocation_id: 5,
                        byte_offset: 0,
                        source: ValueSource::SubmissionSequence as i32,
                        indexing: InputIndexing::Scalar as i32,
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
            },
            GraphContract {
                name: "spec_b1_d3__draft".to_string(),
                kind: ProgramKind::SpeculativeDraft as i32,
                batch_capacity: 1,
                token_capacity: 3,
                prefill_capacity: 0,
                draft_tokens: Some(3),
                verify_tokens: None,
                packed_token_capacity: 3,
                state_rows_per_request: 1,
                inputs: vec![ValueBinding {
                    allocation_id: 2,
                    byte_offset: 16,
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
            },
        ],
        startup_tuning: vec![],
        tensors: vec![],
        core_parameters: vec![],
        speculative: None,
    };

    let make_ret = |id: u32, name: &str, nbytes: u64| Allocation {
        id,
        name: name.to_string(),
        storage_class: StorageClass::RetainedStorage as i32,
        nbytes,
        alignment: 256,
        sizing: None,
        relocations: vec![],
    };
    let allocations = vec![
        make_ret(1, "retained.seed_token", 256),
        make_ret(2, "retained.draft_tokens", 256),
        make_ret(3, "retained.host_sum", 256),
        make_ret(4, ALLOC_FRAME_INDEX, 256),
        make_ret(5, ALLOC_SUBMISSION_SEQUENCE, 256),
        make_ret(6, ALLOC_COMPLETION_RECORDS, 4096),
    ];

    let rank_body = RankBody {
        rank: 0,
        deployment_id: "apple10-tp1".to_string(),
        allocations,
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
        core_id: vec![0x88; 32],
        model_identity: "split-spec-test-v1".to_string(),
        hardware_identity: "apple10".to_string(),
        publisher: Some(PublisherMetadata {
            namespace: namespace.clone(),
            official_source: "https://example.invalid/superalloy-test/split-spec".to_string(),
            development: true,
            license_name: "Apache-2.0".to_string(),
            license_link: "https://www.apache.org/licenses/LICENSE-2.0".to_string(),
            ranks: 1,
        }),
        payloads: vec![],
        assets: vec![],
        deployments: vec![],
    };
    let key = SigningKey::from_bytes(&[0x4Cu8; 32]);
    let protected =
        sign_protected_core(&key, core_body, vec![(dep_body, vec![rank_body])]).expect("sign");

    let ingot_path = dir.join("split_spec.safetensors");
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
    .expect("write packed ingot");

    let mut trust = PublisherTrustStore::new();
    trust
        .add_profile(PublisherProfile {
            name: "Local Test".to_string(),
            namespace: namespace.clone(),
            public_key: key.verifying_key().to_bytes(),
            development: true,
        })
        .expect("add profile");

    let verified = VerifiedCore::open(&ingot_path, &trust).expect("verify core");
    let authorized = verified.authorize(&namespace, true).expect("authorize core");
    let model = NativeModel::load(
        &authorized,
        ModelLoadConfig {
            cache_dir: dir.join("verified_cache"),
            state_rows_override: Some(4),
            kv_pages_override: Some(0),
            ..ModelLoadConfig::default()
        },
    )
    .expect("NativeModel::load split-spec");

    // 1. Verify precomputed Speculative -> SpeculativeDraft pairing.
    let verify_idx = model.program_index("spec_b1_d3").expect("verify idx");
    let draft_idx = model.program_index("spec_b1_d3__draft").expect("draft idx");
    assert_eq!(model.speculative_draft_program(verify_idx), Some(draft_idx));
    assert_eq!(model.speculative_draft_program(draft_idx), None);

    let poison = PoisonState::new();
    let constrained_max = std::sync::Arc::new(AtomicU64::new(0));
    let mut exec = ProgramExecutor::new(model, poison, constrained_max).expect("executor");

    // 2. Phase 1: Write stale sentinels into ABI 6 transport allocations (4 & 5), stage seed
    //    token 40, and execute auxiliary draft GPU program synchronously (R1-SF2 verifies
    //    execute_auxiliary_program stages fresh frame_index=0 and submission_sequence=1!).
    exec.model_mut()
        .write_allocation_bytes(4, 0, &99i32.to_le_bytes())
        .expect("write stale frame_index");
    exec.model_mut()
        .write_allocation_bytes(5, 0, &9999i64.to_le_bytes())
        .expect("write stale submission_sequence");
    exec.stage_input_write(1, 0, &40i32.to_le_bytes())
        .expect("stage seed token");
    let draft_gpu_ns = exec
        .execute_auxiliary_program(draft_idx, 10_000)
        .expect("execute_auxiliary_program");
    assert!(draft_gpu_ns > 0);
    assert_eq!(exec.inflight_count(), 0);
    assert!(!exec.is_poisoned());

    // Verify auxiliary kernel observed fresh staged ABI 6 frame_index=0 and submission_sequence=1.
    let mut aux_obs_raw = [0u8; 16];
    exec.model()
        .read_allocation_into(2, 64, &mut aux_obs_raw)
        .expect("read aux ABI 6 observation");
    let obs_frame_0 = i64::from_le_bytes(aux_obs_raw[0..8].try_into().unwrap());
    let obs_seq_0 = i64::from_le_bytes(aux_obs_raw[8..16].try_into().unwrap());
    assert_eq!(obs_frame_0, 0, "aux dispatch must stage current frame_index=0");
    assert_eq!(obs_seq_0, 1, "aux dispatch must stage fresh aux_fence=1");

    // 3. Phase 1.5: Read back [41, 42, 43] from DraftTokens allocation 2 at byte_offset 16.
    let mut raw_draft = [0u8; 12];
    exec.model()
        .read_allocation_into(2, 16, &mut raw_draft)
        .expect("read DraftTokens into stack buf");
    let draft_ids: Vec<i32> = raw_draft
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(draft_ids, vec![41, 42, 43]);
    let host_sum: i32 = draft_ids.iter().sum(); // 126 < vocab 512

    // 4. Phase 2: Stage host-computed value, attach auxiliary timing, submit verify & validate!
    let extra_wall_ns = draft_gpu_ns.saturating_add(250_000);
    exec.stage_input_write(3, 0, &host_sum.to_le_bytes())
        .expect("stage host sum");
    exec.add_pending_auxiliary_timing(draft_gpu_ns, extra_wall_ns);
    let _fence = exec
        .submit(
            verify_idx,
            PipeliningContext {
                program_kind: Some(ProgramKind::Speculative),
                has_host_pending_tokens: true,
                ..PipeliningContext::default()
            },
        )
        .expect("submit verify");

    // Executing auxiliary while a frame is in flight MUST fail closed without poisoning!
    assert!(exec.execute_auxiliary_program(draft_idx, 10_000).is_err());

    let completed = exec
        .wait_next_completion(10_000)
        .expect("wait verify")
        .expect("completed frame");
    assert!(!exec.is_poisoned());
    assert_eq!(completed.records[0].tokens, vec![126]);
    assert!(
        completed.timing.gpu_duration_ns >= draft_gpu_ns,
        "verify gpu_duration_ns ({}) must include draft_gpu_ns ({draft_gpu_ns})",
        completed.timing.gpu_duration_ns
    );
    assert!(
        completed.timing.wall_duration_ns >= extra_wall_ns,
        "verify wall_duration_ns ({}) must include extra_wall_ns ({extra_wall_ns})",
        completed.timing.wall_duration_ns
    );

    // 5. After verify advances next_frame -> 1 and next_fence -> 2, poison ABI 6 transport
    //    buffers again and verify split submit_auxiliary_program + wait_auxiliary_program stages
    //    frame_index=1 and submission_sequence=3 (and rejects concurrent submit while in flight).
    exec.model_mut()
        .write_allocation_bytes(4, 0, &77i32.to_le_bytes())
        .expect("write stale frame_index");
    exec.model_mut()
        .write_allocation_bytes(5, 0, &7777i64.to_le_bytes())
        .expect("write stale submission_sequence");
    exec.stage_input_write(1, 0, &50i32.to_le_bytes())
        .expect("stage second seed token");
    let aux_sub = exec
        .submit_auxiliary_program(draft_idx)
        .expect("submit_auxiliary_program");
    assert!(
        exec.submit(
            verify_idx,
            PipeliningContext {
                program_kind: Some(ProgramKind::Speculative),
                has_host_pending_tokens: true,
                ..PipeliningContext::default()
            }
        )
        .is_err(),
        "submit must fail closed while auxiliary submission is in flight"
    );
    let draft2_gpu_ns = exec
        .wait_auxiliary_program(aux_sub, 10_000)
        .expect("wait_auxiliary_program");
    assert!(draft2_gpu_ns > 0);
    exec.model()
        .read_allocation_into(2, 64, &mut aux_obs_raw)
        .expect("read second aux ABI 6 observation");
    let obs_frame_1 = i64::from_le_bytes(aux_obs_raw[0..8].try_into().unwrap());
    let obs_seq_1 = i64::from_le_bytes(aux_obs_raw[8..16].try_into().unwrap());
    assert_eq!(obs_frame_1, 1, "aux dispatch must stage advanced frame_index=1");
    assert_eq!(obs_seq_1, 3, "aux dispatch must stage monotonic aux_fence=3");

    assert!(exec.shutdown_drain(Duration::from_secs(5)));
}

#[tokio::test]
async fn e2e_vision_auxiliary_program_runs_once_before_prefill_and_frees_host_bytes() {
    use superalloy_forge::runtime::InferenceRequest;
    use superalloy_ingot::proto::{
        FrontendContract, ImageLayoutKind, ImagePreprocessorKind, VisionCapacity,
    };

    let dir = temp_dir("e2e_vision_aux");
    let _cleanup = TempCleanup(dir.clone());

    const VISION_AUX_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

// Auxiliary ProgramKind::Vision encoder: reads uploaded ImageTensor floats, VisionGridThw
// `[t, grid_h, grid_w, patch_count]` geometry, RequestSlot, RequestGeneration, and QueryLength,
// writes per-slot vision signature + generation into retained GPU storage, and increments
// `vision_call_count[0]`.
kernel void vision_encode_step(
    device const float* image_tensor [[buffer(0)]],
    device const int* request_slots [[buffer(1)]],
    device const long* request_gens [[buffer(2)]],
    device const int* query_lens [[buffer(3)]],
    device uint* vision_features [[buffer(4)]],
    device long* vision_feature_gens [[buffer(5)]],
    device uint* vision_call_count [[buffer(6)]],
    device const int* vision_grid_thw [[buffer(7)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid == 0) {
        int slot = request_slots[0];
        long gen = request_gens[0];
        int qlen = query_lens[0];
        if (slot > 0 && qlen > 0) {
            int t0 = vision_grid_thw[0];
            int gh0 = vision_grid_thw[1];
            int gw0 = vision_grid_thw[2];
            int pc0 = vision_grid_thw[3];
            // Slot 2 (unused in 1- and 2-image tests) must be zero-padded.
            bool pad_zero = (vision_grid_thw[8] == 0) && (vision_grid_thw[9] == 0)
                         && (vision_grid_thw[10] == 0) && (vision_grid_thw[11] == 0);
            bool grid_ok = (t0 == 1) && (gh0 > 0) && (gw0 > 0) && (gh0 * gw0 == pc0) && pad_zero;
            uint sum = uint(image_tensor[0] * 100.0f + 0.5f)
                     + uint(image_tensor[1] * 100.0f + 0.5f)
                     + uint(image_tensor[2] * 100.0f + 0.5f)
                     + uint(image_tensor[3] * 100.0f + 0.5f);
            vision_features[uint(slot)] = grid_ok ? sum : 63u; // '?' on VisionGridThw mismatch
            vision_feature_gens[uint(slot)] = gen;
            vision_call_count[0] += 1u;
        }
    }
}

// Large-bucket ProgramKind::Vision encoder (token_capacity = 64): adds +2 to `vision_call_count[0]`
// so the e2e test proves tightest-bucket routing (small <= 16 vs large <= 64).
kernel void vision_encode_large_step(
    device const float* image_tensor [[buffer(0)]],
    device const int* request_slots [[buffer(1)]],
    device const long* request_gens [[buffer(2)]],
    device const int* query_lens [[buffer(3)]],
    device uint* vision_features [[buffer(4)]],
    device long* vision_feature_gens [[buffer(5)]],
    device uint* vision_call_count [[buffer(6)]],
    device const int* vision_grid_thw [[buffer(7)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid == 0) {
        int slot = request_slots[0];
        long gen = request_gens[0];
        int qlen = query_lens[0];
        if (slot > 0 && qlen > 0) {
            int t0 = vision_grid_thw[0];
            int gh0 = vision_grid_thw[1];
            int gw0 = vision_grid_thw[2];
            int pc0 = vision_grid_thw[3];
            bool pad_zero = (vision_grid_thw[8] == 0) && (vision_grid_thw[9] == 0)
                         && (vision_grid_thw[10] == 0) && (vision_grid_thw[11] == 0);
            bool grid_ok = (t0 == 1) && (gh0 > 0) && (gw0 > 0) && (gh0 * gw0 == pc0) && pad_zero;
            uint sum = uint(image_tensor[0] * 100.0f + 0.5f)
                     + uint(image_tensor[1] * 100.0f + 0.5f)
                     + uint(image_tensor[2] * 100.0f + 0.5f)
                     + uint(image_tensor[3] * 100.0f + 0.5f);
            vision_features[uint(slot)] = grid_ok ? sum : 63u;
            vision_feature_gens[uint(slot)] = gen;
            vision_call_count[0] += 2u;
        }
    }
}

// Chunk 1 non-terminal Prefill (4 tokens): verifies retained vision feature when image ran,
// records 0 emitted tokens, status = Running.
kernel void vision_prefill_chunk_step(
    device const int* frame_idx_buf [[buffer(0)]],
    device const long* seq_buf [[buffer(1)]],
    device const int* request_slots [[buffer(2)]],
    device const long* request_gens [[buffer(3)]],
    device long* completions [[buffer(4)]],
    device ulong* decode_step_counters [[buffer(5)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid != 0) return;
    int frame = frame_idx_buf[0] & 1;
    long seq = seq_buf[0];
    int slot = request_slots[0];
    long gen = request_gens[0];
    // C = 1, T = 8 => stride = 24
    uint base = uint(frame) * 24u;
    for (uint i = 0; i < 24u; ++i) completions[base + i] = 0L;
    if (slot <= 0) {
        completions[base + 12] = -1L;
        completions[base + 13] = -1L;
        return;
    }
    decode_step_counters[0] = 0UL;
    completions[base + 0] = gen;
    completions[base + 1] = seq;
    completions[base + 2] = 4L; // consumed_tokens
    completions[base + 3] = 0L;
    completions[base + 4] = 0L;
    completions[base + 5] = 1L; // Running
    completions[base + 8] = 0L; // emitted_count = 0
    completions[base + 12] = -1L;
    completions[base + 13] = -1L;
    completions[base + 15] = 0L;
    for (uint k = 0; k < 8u; ++k) completions[base + 16u + k] = -1L;
}

// Chunk 2 TerminalPrefill (remaining 2 tokens): reads retained `vision_features[slot]` written
// by `vision_encode_step` before Chunk 1 (or fallback ASCII 'A'=65 for text-only requests).
kernel void vision_terminal_prefill_step(
    device const int* frame_idx_buf [[buffer(0)]],
    device const long* seq_buf [[buffer(1)]],
    device const int* request_slots [[buffer(2)]],
    device const long* request_gens [[buffer(3)]],
    device long* completions [[buffer(4)]],
    device const uint* vision_features [[buffer(5)]],
    device const long* vision_feature_gens [[buffer(6)]],
    device ulong* decode_step_counters [[buffer(7)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid != 0) return;
    int frame = frame_idx_buf[0] & 1;
    long seq = seq_buf[0];
    int slot = request_slots[0];
    long gen = request_gens[0];
    uint base = uint(frame) * 24u;
    for (uint i = 0; i < 24u; ++i) completions[base + i] = 0L;
    if (slot <= 0) {
        completions[base + 12] = -1L;
        completions[base + 13] = -1L;
        return;
    }
    uint tok = (vision_feature_gens[uint(slot)] == gen) ? vision_features[uint(slot)] : 65u;
    decode_step_counters[0] = 0UL;
    completions[base + 0] = gen;
    completions[base + 1] = seq;
    completions[base + 2] = 6L; // consumed_tokens
    completions[base + 3] = 1L; // generated_tokens
    completions[base + 4] = long(tok);
    completions[base + 5] = 1L; // Running
    completions[base + 8] = 1L; // emitted_count
    completions[base + 12] = -1L;
    completions[base + 13] = -1L;
    completions[base + 15] = 1L;
    for (uint k = 0; k < 8u; ++k) completions[base + 16u + k] = -1L;
    completions[base + 16] = long(tok);
}

// Decode step: step 0 emits ASCII '0' + vision_call_count[0]; step 1 emits '!' and stops.
kernel void vision_decode_step(
    device const int* frame_idx_buf [[buffer(0)]],
    device const long* seq_buf [[buffer(1)]],
    device const int* request_slots [[buffer(2)]],
    device const long* request_gens [[buffer(3)]],
    device long* completions [[buffer(4)]],
    device const uint* vision_call_count [[buffer(5)]],
    device ulong* decode_step_counters [[buffer(6)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid != 0) return;
    int frame = frame_idx_buf[0] & 1;
    long seq = seq_buf[0];
    int slot = request_slots[0];
    long gen = request_gens[0];
    uint base = uint(frame) * 24u;
    for (uint i = 0; i < 24u; ++i) completions[base + i] = 0L;
    if (slot <= 0) {
        completions[base + 12] = -1L;
        completions[base + 13] = -1L;
        return;
    }
    ulong step = decode_step_counters[0];
    decode_step_counters[0] = step + 1UL;
    uint tok = (step == 0UL) ? (48u + vision_call_count[0]) : 33u; // '0'+count, then '!'
    long status = (step == 0UL) ? 1L : 2L; // Running -> StoppedEos
    completions[base + 0] = gen;
    completions[base + 1] = seq;
    completions[base + 2] = 6L;
    completions[base + 3] = long(step + 2UL);
    completions[base + 4] = long(tok);
    completions[base + 5] = status;
    completions[base + 8] = 1L;
    completions[base + 12] = -1L;
    completions[base + 13] = -1L;
    completions[base + 15] = 1L;
    for (uint k = 0; k < 8u; ++k) completions[base + 16u + k] = -1L;
    completions[base + 16] = long(tok);
}
"#;

    let dev = Device::open(0).expect("Metal 4 device required");
    let comp = dev.create_compiler(true).expect("create compiler");
    let lib = comp
        .compile_library(VISION_AUX_MSL, None)
        .expect("compile vision aux MSL 4.1");
    for fn_name in [
        "vision_encode_step",
        "vision_prefill_chunk_step",
        "vision_terminal_prefill_step",
        "vision_decode_step",
        "vision_encode_large_step",
    ] {
        let _p = comp
            .build_pipeline(&lib, fn_name, fn_name, 0, false)
            .expect("build vision aux pipeline");
    }
    let archive_tmp = dir.join("vision_aux.mtl4archive");
    comp.flush_archive(&archive_tmp).expect("flush archive");
    let archive_bytes = fs::read(&archive_tmp).expect("read archive");
    let enc_archive =
        encode_executable(1, ExecutableKind::Mtl4Archive, &archive_bytes).expect("encode archive");

    let buf_arg = |slot: u8, allocation_id: u32| SymbolicArg::BufferOffset {
        slot,
        allocation_id,
        byte_offset: 0,
    };
    let bundle = SerializedProgramBundle {
        version: PROGRAM_BUNDLE_VERSION,
        pipelines: vec![
            PipelineSpec {
                fn_name: "vision_encode_step".to_string(),
                archive_label: "vision_encode_step".to_string(),
                req_threads_x: 0,
                support_icb: false,
            },
            PipelineSpec {
                fn_name: "vision_prefill_chunk_step".to_string(),
                archive_label: "vision_prefill_chunk_step".to_string(),
                req_threads_x: 0,
                support_icb: false,
            },
            PipelineSpec {
                fn_name: "vision_terminal_prefill_step".to_string(),
                archive_label: "vision_terminal_prefill_step".to_string(),
                req_threads_x: 0,
                support_icb: false,
            },
            PipelineSpec {
                fn_name: "vision_decode_step".to_string(),
                archive_label: "vision_decode_step".to_string(),
                req_threads_x: 0,
                support_icb: false,
            },
            PipelineSpec {
                fn_name: "vision_encode_large_step".to_string(),
                archive_label: "vision_encode_large_step".to_string(),
                req_threads_x: 0,
                support_icb: false,
            },
        ],
        programs: vec![
            SerializedProgram {
                name: "vision_encode".to_string(),
                ops: vec![SymbolicOp::ComputeDispatch {
                    pipeline_idx: 0,
                    grid: [1, 1, 1],
                    tg: [1, 1, 1],
                    tg_mem_bytes: 0,
                    barrier_before: 0,
                    bindings: vec![
                        buf_arg(0, 1),  // image_tensor
                        buf_arg(1, 4),  // request_slots
                        buf_arg(2, 5),  // request_gens
                        buf_arg(3, 6),  // query_lens
                        buf_arg(4, 7),  // vision_features
                        buf_arg(5, 8),  // vision_feature_gens
                        buf_arg(6, 9),  // vision_call_count
                        buf_arg(7, 14), // vision_grid_thw
                    ],
                }],
            },
            SerializedProgram {
                name: "vision_encode_large".to_string(),
                ops: vec![SymbolicOp::ComputeDispatch {
                    pipeline_idx: 4,
                    grid: [1, 1, 1],
                    tg: [1, 1, 1],
                    tg_mem_bytes: 0,
                    barrier_before: 0,
                    bindings: vec![
                        buf_arg(0, 1),  // image_tensor
                        buf_arg(1, 4),  // request_slots
                        buf_arg(2, 5),  // request_gens
                        buf_arg(3, 6),  // query_lens
                        buf_arg(4, 7),  // vision_features
                        buf_arg(5, 8),  // vision_feature_gens
                        buf_arg(6, 9),  // vision_call_count
                        buf_arg(7, 14), // vision_grid_thw
                    ],
                }],
            },
            SerializedProgram {
                name: "prefill_4".to_string(),
                ops: vec![SymbolicOp::ComputeDispatch {
                    pipeline_idx: 1,
                    grid: [1, 1, 1],
                    tg: [1, 1, 1],
                    tg_mem_bytes: 0,
                    barrier_before: 0,
                    bindings: vec![
                        buf_arg(0, 2),  // frame_index
                        buf_arg(1, 3),  // submission_seq
                        buf_arg(2, 4),  // request_slots
                        buf_arg(3, 5),  // request_gens
                        buf_arg(4, 10), // completions
                        buf_arg(5, 11), // decode_step_counters
                    ],
                }],
            },
            SerializedProgram {
                name: "terminal_prefill_4".to_string(),
                ops: vec![SymbolicOp::ComputeDispatch {
                    pipeline_idx: 2,
                    grid: [1, 1, 1],
                    tg: [1, 1, 1],
                    tg_mem_bytes: 0,
                    barrier_before: 0,
                    bindings: vec![
                        buf_arg(0, 2),  // frame_index
                        buf_arg(1, 3),  // submission_seq
                        buf_arg(2, 4),  // request_slots
                        buf_arg(3, 5),  // request_gens
                        buf_arg(4, 10), // completions
                        buf_arg(5, 7),  // vision_features
                        buf_arg(6, 8),  // vision_feature_gens
                        buf_arg(7, 11), // decode_step_counters
                    ],
                }],
            },
            SerializedProgram {
                name: "decode_b1".to_string(),
                ops: vec![SymbolicOp::ComputeDispatch {
                    pipeline_idx: 3,
                    grid: [1, 1, 1],
                    tg: [1, 1, 1],
                    tg_mem_bytes: 0,
                    barrier_before: 0,
                    bindings: vec![
                        buf_arg(0, 2),  // frame_index
                        buf_arg(1, 3),  // submission_seq
                        buf_arg(2, 4),  // request_slots
                        buf_arg(3, 5),  // request_gens
                        buf_arg(4, 10), // completions
                        buf_arg(5, 9),  // vision_call_count
                        buf_arg(6, 11), // decode_step_counters
                    ],
                }],
            },
        ],
    };
    let bundle_bytes = bundle.to_bytes().expect("serialize vision aux bundle");
    let enc_prog =
        encode_executable(2, ExecutableKind::Program, &bundle_bytes).expect("encode program");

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
    let text_inputs = vec![
        vb(2, ValueSource::FrameIndex, InputIndexing::Scalar),
        vb(3, ValueSource::SubmissionSequence, InputIndexing::Scalar),
        vb(4, ValueSource::RequestSlot, InputIndexing::SubmissionRow),
        vb(5, ValueSource::RequestGeneration, InputIndexing::SubmissionRow),
    ];

    let serving = ServingContract {
        model_id: "org/vision-aux-test".to_string(),
        identity: "vision-aux-test-v1".to_string(),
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
            seed: Some(1),
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            repetition_penalty: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            ranges: None,
        }),
        vision: Some(VisionCapacity {
            feature_slots: 16,
            features_per_request: 16,
            max_images: 2,
            patches_per_feature: 4,
            patch_capacities: vec![4, 16, 64],
            patch_size: 16,
            image_token_id: 10,
            image_newline_token_id: 12,
            image_end_token_id: 0,
        }),
        frontend: Some(FrontendContract {
            tools: None,
            reasoning: None,
            image_preprocessor: Some(ImagePreprocessorKind::PatchMerge as i32),
            image_layout: Some(ImageLayoutKind::MergedSpatial2x2 as i32),
            position_dimensions: 2,
            assistant_marker: String::new(),
            message_end_markers: vec![],
            supported_reasoning_efforts: Vec::new(),
            default_reasoning_effort: String::new(),
        }),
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
            regions: vec![],
            state_rows_per_request: 1,
        }),
        max_active: 1,
        max_sequence_tokens: 256,
        prefill_chunk_size: 4,
        page_tokens: 64,
        completion_token_capacity: 8,
        reserve_bytes: Some(64 * 1024 * 1024),
        embedding_tables: vec![],
        graphs: vec![
            GraphContract {
                name: "vision_encode".to_string(),
                kind: ProgramKind::Vision as i32,
                batch_capacity: 1,
                token_capacity: 16,
                prefill_capacity: 0,
                draft_tokens: None,
                verify_tokens: None,
                packed_token_capacity: 16,
                state_rows_per_request: 1,
                inputs: vec![
                    vb(1, ValueSource::ImageTensor, InputIndexing::Scalar),
                    vb(4, ValueSource::RequestSlot, InputIndexing::SubmissionRow),
                    vb(5, ValueSource::RequestGeneration, InputIndexing::SubmissionRow),
                    vb(6, ValueSource::QueryLength, InputIndexing::SubmissionRow),
                    vb(14, ValueSource::VisionGridThw, InputIndexing::Scalar),
                ],
                state: vec![],
                draft_cursor: None,
                embedding_tables: vec![],
                tuned_bindings: vec![],
                arg_bindings: vec![],
            },
            GraphContract {
                name: "vision_encode_large".to_string(),
                kind: ProgramKind::Vision as i32,
                batch_capacity: 1,
                token_capacity: 64,
                prefill_capacity: 0,
                draft_tokens: None,
                verify_tokens: None,
                packed_token_capacity: 64,
                state_rows_per_request: 1,
                inputs: vec![
                    vb(1, ValueSource::ImageTensor, InputIndexing::Scalar),
                    vb(4, ValueSource::RequestSlot, InputIndexing::SubmissionRow),
                    vb(5, ValueSource::RequestGeneration, InputIndexing::SubmissionRow),
                    vb(6, ValueSource::QueryLength, InputIndexing::SubmissionRow),
                    vb(14, ValueSource::VisionGridThw, InputIndexing::Scalar),
                ],
                state: vec![],
                draft_cursor: None,
                embedding_tables: vec![],
                tuned_bindings: vec![],
                arg_bindings: vec![],
            },
            GraphContract {
                name: "prefill_4".to_string(),
                kind: ProgramKind::Prefill as i32,
                batch_capacity: 1,
                token_capacity: 4,
                prefill_capacity: 4,
                draft_tokens: None,
                verify_tokens: None,
                packed_token_capacity: 4,
                state_rows_per_request: 1,
                inputs: text_inputs.clone(),
                state: vec![],
                draft_cursor: None,
                embedding_tables: vec![],
                tuned_bindings: vec![],
                arg_bindings: vec![],
            },
            GraphContract {
                name: "terminal_prefill_4".to_string(),
                kind: ProgramKind::TerminalPrefill as i32,
                batch_capacity: 1,
                token_capacity: 4,
                prefill_capacity: 4,
                draft_tokens: None,
                verify_tokens: None,
                packed_token_capacity: 4,
                state_rows_per_request: 1,
                inputs: text_inputs.clone(),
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
                packed_token_capacity: 1,
                state_rows_per_request: 1,
                inputs: text_inputs,
                state: vec![],
                draft_cursor: None,
                embedding_tables: vec![],
                tuned_bindings: vec![],
                arg_bindings: vec![],
            },
        ],
        startup_tuning: vec![],
        tensors: vec![],
        core_parameters: vec![],
        speculative: None,
    };

    let make_ret = |id: u32, name: &str, nbytes: u64| Allocation {
        id,
        name: name.to_string(),
        storage_class: StorageClass::RetainedStorage as i32,
        nbytes,
        alignment: 256,
        sizing: None,
        relocations: vec![],
    };
    let allocations = vec![
        make_ret(1, "abi.image_tensor", 65_536),
        make_ret(2, ALLOC_FRAME_INDEX, 256),
        make_ret(3, ALLOC_SUBMISSION_SEQUENCE, 256),
        make_ret(4, "abi.request_slots", 256),
        make_ret(5, "abi.request_gens", 256),
        make_ret(6, "abi.query_lens", 256),
        make_ret(7, "retained.vision_features", 256),
        make_ret(8, "retained.vision_feature_gens", 256),
        make_ret(9, "retained.vision_call_count", 256),
        make_ret(10, ALLOC_COMPLETION_RECORDS, 4096),
        make_ret(11, "retained.decode_step_counters", 256),
        make_ret(14, "abi.vision_grid_thw", 256),
        Allocation {
            id: 12,
            name: "continuation.rows".to_string(),
            storage_class: StorageClass::RetainedStorage as i32,
            nbytes: 0,
            alignment: 256,
            sizing: Some(DynamicSizing {
                group: DynamicCapacityGroup::StateRows as i32,
                unit_bytes: 256,
                maximum: 16,
            }),
            relocations: vec![],
        },
        Allocation {
            id: 13,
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
    ];

    let rank_body = RankBody {
        rank: 0,
        deployment_id: "apple10-tp1".to_string(),
        allocations,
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
        core_id: vec![0x91; 32],
        model_identity: "vision-aux-test-v1".to_string(),
        hardware_identity: "apple10".to_string(),
        publisher: Some(PublisherMetadata {
            namespace: namespace.clone(),
            official_source: "https://example.invalid/superalloy-test/vision-aux".to_string(),
            development: true,
            license_name: "Apache-2.0".to_string(),
            license_link: "https://www.apache.org/licenses/LICENSE-2.0".to_string(),
            ranks: 1,
        }),
        payloads: vec![],
        assets: vec![],
        deployments: vec![],
    };
    let key = SigningKey::from_bytes(&[0x5Du8; 32]);
    let protected =
        sign_protected_core(&key, core_body, vec![(dep_body, vec![rank_body])]).expect("sign");

    let ingot_path = dir.join("vision_aux.safetensors");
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
    .expect("write packed ingot");

    let mut trust = PublisherTrustStore::new();
    trust
        .add_profile(PublisherProfile {
            name: "Local Test".to_string(),
            namespace: namespace.clone(),
            public_key: key.verifying_key().to_bytes(),
            development: true,
        })
        .expect("add profile");

    let verified = VerifiedCore::open(&ingot_path, &trust).expect("verify core");
    let authorized = verified.authorize(&namespace, true).expect("authorize core");
    let model = NativeModel::load(
        &authorized,
        ModelLoadConfig {
            cache_dir: dir.join("verified_cache"),
            min_cached_tokens_per_active: 64,
            state_rows_override: Some(8),
            kv_pages_override: Some(16),
            ..ModelLoadConfig::default()
        },
    )
    .expect("NativeModel::load vision aux");

    assert_eq!(
        model.vision_program_index(),
        model.program_index("vision_encode_large")
    );
    assert_eq!(
        model.vision_program_index_for_patches(Some(8)),
        model.program_index("vision_encode")
    );
    assert_eq!(
        model.vision_program_index_for_patches(Some(24)),
        model.program_index("vision_encode_large")
    );

    let tok = NativeTokenizer::byte_fallback(512, vec![256]);
    let tmpl = ChatTemplate::from_authorized_core(&authorized).unwrap();
    let engine = EngineHandle::start(model, tok, tmpl, None, EngineConfig::default())
        .expect("EngineHandle::start vision aux");

    // 0. Verify /v1/models and /v1/models/{model} report `superalloy.input_modalities = ["text", "image"]`
    //    without a duplicated top-level `input_modalities` field.
    let vision_app = build_router(engine.clone());
    let list_resp = vision_app
        .clone()
        .oneshot(Request::builder().uri("/v1/models").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(list_resp.status(), StatusCode::OK);
    let list_json: Value = serde_json::from_slice(
        &list_resp.into_body().collect().await.unwrap().to_bytes(),
    )
    .unwrap();
    assert_eq!(
        list_json["data"][0]["superalloy"]["input_modalities"],
        json!(["text", "image"])
    );
    assert!(list_json["data"][0].get("input_modalities").is_none());

    let get_resp = vision_app
        .oneshot(
            Request::builder()
                .uri("/v1/models/vision-aux-test-v1")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(get_resp.status(), StatusCode::OK);
    let get_json: Value =
        serde_json::from_slice(&get_resp.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(
        get_json["superalloy"]["input_modalities"],
        json!(["text", "image"])
    );
    assert!(get_json.get("input_modalities").is_none());

    let run_req = |prompt: Vec<u32>, img: Option<Vec<u8>>, grid: Option<Vec<[u32; 4]>>| {
        let eng = engine.clone();
        async move {
            let sampling = eng
                .resolve_sampling(None, None, None, None, None, None, None)
                .unwrap();
            let (_id, mut rx) = eng
                .submit(InferenceRequest {
                    prompt_tokens: prompt,
                    message_cuts: Vec::new(),
                    initial_start: superalloy_forge::OutputStart::Content,
                    max_output_tokens: 8,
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
                    image_tensor_bytes: img,
                    vision_grid_thw: grid,
                })
                .expect("submit");
            let mut text = String::new();
            while let Some(ev) = rx.recv().await {
                match ev {
                    superalloy_forge::StreamEvent::Delta { content, .. } => {
                        text.push_str(&content);
                    }
                    superalloy_forge::StreamEvent::Done { .. } => break,
                    superalloy_forge::StreamEvent::Error { message, .. } => {
                        panic!("unexpected stream error: {message}");
                    }
                }
            }
            text
        }
    };

    // 1. Multimodal request #1 (6-token prompt -> Chunk 1 Prefill(4) + Chunk 2 TerminalPrefill(2) + Decode):
    //    image floats [0.50, 0.25, 0.10, 0.05] -> sum = 90 ('Z'), grid_thw=[1, 4, 6, 24],
    //    vision_call_count == 1 -> "Z1!".
    let img1: Vec<u8> = [0.50f32, 0.25, 0.10, 0.05]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let out1 = run_req(
        vec![10, 11, 12, 13, 14, 15],
        Some(img1),
        Some(vec![[1, 2, 4, 8]]),
    )
    .await;
    assert_eq!(
        out1, "Z1!",
        "8-patch request must route to small vision_encode bucket (token_capacity=16, +1) before Chunk 1 Prefill"
    );

    // 2. Text-only request #2: Vision must NOT run -> fallback 'A' and call_count stays '1' -> "A1!".
    let out2 = run_req(vec![20, 21, 22, 23, 24, 25], None, None).await;
    assert_eq!(
        out2, "A1!",
        "Text-only request must not invoke ProgramKind::Vision"
    );

    // 3. Multimodal request #3 with fresh image floats [0.40, 0.30, 0.15, 0.04] -> sum = 89 ('Y'),
    //    two-image grid_thw=[[1, 2, 4, 8], [1, 4, 4, 16]] (24 patches > 16 -> routes to
    //    vision_encode_large bucket token_capacity=64, call_count += 2 -> 3) -> "Y3!".
    let img3: Vec<u8> = [0.40f32, 0.30, 0.15, 0.04]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let out3 = run_req(
        vec![30, 31, 32, 33, 34, 35],
        Some(img3),
        Some(vec![[1, 2, 4, 8], [1, 4, 4, 16]]),
    )
    .await;
    assert_eq!(
        out3, "Y3!",
        "24-patch two-image request must route to large vision_encode_large bucket (token_capacity=64, +2)"
    );

    assert!(!engine.is_poisoned());
    engine.shutdown_drain();
}

#[tokio::test]
async fn e2e_vision_microbatch_stitches_multi_image_features_on_uma() {
    use superalloy_forge::runtime::InferenceRequest;
    use superalloy_ingot::proto::{
        DynamicCapacityGroup, DynamicSizing, ProgramKind, StorageClass, ValueSource,
        VisionCapacity,
    };

    const PATCH_SIZE: usize = 8;
    const PATCH_DIM: usize = 3 * PATCH_SIZE * PATCH_SIZE; // 192 floats
    const PATCH_BYTES: usize = PATCH_DIM * 4; // 768 B/patch
    const MAX_BATCH_PATCHES: usize = 16;
    const FEATURE_SLOTS: usize = 12;
    const FEATURE_ROW_U32S: usize = 4; // 16 B/feature row

    let msl = format!(
        r#"
#include <metal_stdlib>
using namespace metal;

static inline void encode_vision_batch(
    device const float* image_tensor,
    device const int* grid_thw,
    device uint* vision_features,
    device uint* vision_call_count,
    uint bucket_weight)
{{
    uint patch_off = 0u;
    uint feat_off = 0u;
    for (uint img = 0u; img < 64u; ++img) {{
        int pc_i = grid_thw[img * 4u + 3u];
        if (pc_i <= 0) break;
        uint pc = uint(pc_i);
        uint nf = pc / 4u;
        for (uint f = 0u; f < nf; ++f) {{
            uint p0 = patch_off + f * 4u;
            uint tag = uint(image_tensor[p0 * {PATCH_DIM}u] + 0.5f);
            for (uint d = 0u; d < {FEATURE_ROW_U32S}u; ++d) {{
                vision_features[(feat_off + f) * {FEATURE_ROW_U32S}u + d] = tag + d;
            }}
        }}
        patch_off += pc;
        feat_off += nf;
    }}
    // Deliberately zero tail inside the per-call window [feat_off..4) just like real ViT kernels.
    for (uint f = feat_off; f < 4u; ++f) {{
        for (uint d = 0u; d < {FEATURE_ROW_U32S}u; ++d) {{
            vision_features[f * {FEATURE_ROW_U32S}u + d] = 0u;
        }}
    }}
    vision_call_count[0] += bucket_weight;
}}

kernel void mb_vision_small(
    device const float* image_tensor [[buffer(0)]],
    device const int* grid_thw [[buffer(1)]],
    device uint* vision_features [[buffer(2)]],
    device uint* vision_call_count [[buffer(3)]],
    uint tid [[thread_position_in_grid]])
{{
    if (tid == 0) {{
        encode_vision_batch(image_tensor, grid_thw, vision_features, vision_call_count, 1u);
    }}
}}

kernel void mb_vision_large(
    device const float* image_tensor [[buffer(0)]],
    device const int* grid_thw [[buffer(1)]],
    device uint* vision_features [[buffer(2)]],
    device uint* vision_call_count [[buffer(3)]],
    uint tid [[thread_position_in_grid]])
{{
    if (tid == 0) {{
        encode_vision_batch(image_tensor, grid_thw, vision_features, vision_call_count, 10u);
    }}
}}

// TerminalPrefill verifies stitched `state.vision_features[0..expected_feats]` where
// `prompt_tokens[0]` encodes `expected_feats` (6 or 8) and `prompt_tokens[1]` encodes
// the expected sum of `feature_row[0]` across all stitched rows; emits 'Y' (89) if exact
// and `vision_call_count[0]` matches `prompt_tokens[2]`, else 'N' (78), plus EOS '!'.
kernel void mb_terminal_prefill(
    device const int* frame_index [[buffer(0)]],
    device const long* sub_seq [[buffer(1)]],
    device const int* request_slots [[buffer(2)]],
    device const long* request_gens [[buffer(3)]],
    device const int* prompt_tokens [[buffer(4)]],
    device const uint* vision_features [[buffer(5)]],
    device const uint* vision_call_count [[buffer(6)]],
    device long* completions [[buffer(7)]],
    uint tid [[thread_position_in_grid]])
{{
    if (tid != 0) return;
    uint fi = uint(frame_index[0] & 1);
    long seq = sub_seq[0];
    int slot = request_slots[0];
    long gen = request_gens[0];
    uint base = fi * 24u;
    for (uint i = 0; i < 24u; ++i) completions[base + i] = 0L;
    if (slot <= 0) {{
        completions[base + 12] = -1L;
        completions[base + 13] = -1L;
        return;
    }}
    uint n_feats = uint(prompt_tokens[0]);
    uint expected_sum = uint(prompt_tokens[1]);
    uint expected_calls = uint(prompt_tokens[2]);
    uint actual_sum = 0u;
    bool rows_ok = true;
    for (uint f = 0u; f < n_feats; ++f) {{
        uint base_val = vision_features[f * {FEATURE_ROW_U32S}u];
        actual_sum += base_val;
        for (uint d = 1u; d < {FEATURE_ROW_U32S}u; ++d) {{
            if (vision_features[f * {FEATURE_ROW_U32S}u + d] != base_val + d) {{
                rows_ok = false;
            }}
        }}
    }}
    bool ok = rows_ok && (actual_sum == expected_sum) && (vision_call_count[0] == expected_calls);
    completions[base + 0] = gen;
    completions[base + 1] = seq;
    completions[base + 2] = 4L; // consumed_tokens
    completions[base + 3] = 1L; // generated_tokens
    completions[base + 4] = ok ? 89L : 78L;
    completions[base + 5] = 2L; // StoppedEos
    completions[base + 8] = 1L; // emitted_count
    completions[base + 12] = -1L;
    completions[base + 13] = -1L;
    completions[base + 15] = 1L;
    for (uint k = 0; k < 8u; ++k) completions[base + 16u + k] = -1L;
    completions[base + 16] = ok ? 89L : 78L;
}}

kernel void mb_decode(
    device const int* frame_index [[buffer(0)]],
    device const long* sub_seq [[buffer(1)]],
    device const int* request_slots [[buffer(2)]],
    device const long* request_gens [[buffer(3)]],
    device long* completions [[buffer(4)]],
    uint tid [[thread_position_in_grid]])
{{
    if (tid != 0) return;
    uint fi = uint(frame_index[0] & 1);
    uint base = fi * 24u;
    for (uint i = 0; i < 24u; ++i) completions[base + i] = 0L;
    completions[base + 0] = request_gens[0];
    completions[base + 1] = sub_seq[0];
    completions[base + 2] = 4L;
    completions[base + 3] = 1L;
    completions[base + 4] = 33L;
    completions[base + 5] = 2L;
    completions[base + 8] = 1L;
    completions[base + 12] = -1L;
    completions[base + 13] = -1L;
    completions[base + 15] = 1L;
    for (uint k = 0; k < 8u; ++k) completions[base + 16u + k] = -1L;
    completions[base + 16] = 33L;
}}
"#
    );

    let dir = temp_dir("vision_microbatch");
    let dev = Device::open(0).expect("Metal 4 device required");
    let comp = dev.create_compiler(true).expect("create compiler");
    let lib = comp
        .compile_library(&msl, None)
        .expect("compile microbatch vision MSL");
    for fn_name in [
        "mb_vision_small",
        "mb_vision_large",
        "mb_terminal_prefill",
        "mb_decode",
    ] {
        let _p = comp
            .build_pipeline(&lib, fn_name, fn_name, 0, false)
            .expect("build pipeline");
    }
    let archive_path = dir.join("mb_vision.mtl4archive");
    comp.flush_archive(&archive_path).expect("flush archive");
    let archive_bytes = fs::read(&archive_path).expect("read archive");
    let enc_archive =
        encode_executable(1, ExecutableKind::Mtl4Archive, &archive_bytes).expect("encode archive");

    let buf_arg = |slot: u8, allocation_id: u32| SymbolicArg::BufferOffset {
        slot,
        allocation_id,
        byte_offset: 0,
    };
    let bundle = SerializedProgramBundle {
        version: PROGRAM_BUNDLE_VERSION,
        pipelines: vec![
            PipelineSpec {
                fn_name: "mb_vision_small".to_string(),
                archive_label: "mb_vision_small".to_string(),
                req_threads_x: 0,
                support_icb: false,
            },
            PipelineSpec {
                fn_name: "mb_vision_large".to_string(),
                archive_label: "mb_vision_large".to_string(),
                req_threads_x: 0,
                support_icb: false,
            },
            PipelineSpec {
                fn_name: "mb_terminal_prefill".to_string(),
                archive_label: "mb_terminal_prefill".to_string(),
                req_threads_x: 0,
                support_icb: false,
            },
            PipelineSpec {
                fn_name: "mb_decode".to_string(),
                archive_label: "mb_decode".to_string(),
                req_threads_x: 0,
                support_icb: false,
            },
        ],
        programs: vec![
            SerializedProgram {
                name: "vision_small".to_string(),
                ops: vec![SymbolicOp::ComputeDispatch {
                    pipeline_idx: 0,
                    grid: [1, 1, 1],
                    tg: [1, 1, 1],
                    tg_mem_bytes: 0,
                    barrier_before: 0,
                    bindings: vec![
                        buf_arg(0, 1),
                        buf_arg(1, 14),
                        buf_arg(2, 7),
                        buf_arg(3, 9),
                    ],
                }],
            },
            SerializedProgram {
                name: "vision_large".to_string(),
                ops: vec![SymbolicOp::ComputeDispatch {
                    pipeline_idx: 1,
                    grid: [1, 1, 1],
                    tg: [1, 1, 1],
                    tg_mem_bytes: 0,
                    barrier_before: 0,
                    bindings: vec![
                        buf_arg(0, 1),
                        buf_arg(1, 14),
                        buf_arg(2, 7),
                        buf_arg(3, 9),
                    ],
                }],
            },
            SerializedProgram {
                name: "terminal_prefill_4".to_string(),
                ops: vec![SymbolicOp::ComputeDispatch {
                    pipeline_idx: 2,
                    grid: [1, 1, 1],
                    tg: [1, 1, 1],
                    tg_mem_bytes: 0,
                    barrier_before: 0,
                    bindings: vec![
                        buf_arg(0, 2),
                        buf_arg(1, 3),
                        buf_arg(2, 4),
                        buf_arg(3, 5),
                        buf_arg(4, 6),
                        buf_arg(5, 7),
                        buf_arg(6, 9),
                        buf_arg(7, 10),
                    ],
                }],
            },
            SerializedProgram {
                name: "decode_b1".to_string(),
                ops: vec![SymbolicOp::ComputeDispatch {
                    pipeline_idx: 3,
                    grid: [1, 1, 1],
                    tg: [1, 1, 1],
                    tg_mem_bytes: 0,
                    barrier_before: 0,
                    bindings: vec![
                        buf_arg(0, 2),
                        buf_arg(1, 3),
                        buf_arg(2, 4),
                        buf_arg(3, 5),
                        buf_arg(4, 10),
                    ],
                }],
            },
        ],
    };
    let prog_bytes = bundle.to_bytes().expect("serialize mb vision bundle");
    let enc_prog =
        encode_executable(2, ExecutableKind::Program, &prog_bytes).expect("encode program");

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
    let text_inputs = vec![
        vb(2, ValueSource::FrameIndex, InputIndexing::Scalar),
        vb(3, ValueSource::SubmissionSequence, InputIndexing::Scalar),
        vb(4, ValueSource::RequestSlot, InputIndexing::SubmissionRow),
        vb(5, ValueSource::RequestGeneration, InputIndexing::SubmissionRow),
        vb(6, ValueSource::PromptToken, InputIndexing::PackedToken),
    ];
    let vision_inputs = vec![
        vb(1, ValueSource::ImageTensor, InputIndexing::Scalar),
        vb(14, ValueSource::VisionGridThw, InputIndexing::Scalar),
    ];

    let serving = ServingContract {
        model_id: "vision-microbatch-test-v1".to_string(),
        identity: "vision-microbatch-test-v1".to_string(),
        execution_abi: 6,
        model_contract_version: 3,
        payload_format_version: SUPPORTED_PAYLOAD_FORMAT_VERSION,
        vocab: Some(VocabContract {
            vocabulary: 512,
            input_vocabulary: 512,
            eos_token_ids: vec![33],
            rejected_tokens: vec![],
        }),
        sampling_defaults: Some(DefaultSamplingParameters {
            seed: Some(1),
            temperature: 1.0,
            top_k: 1,
            top_p: 1.0,
            min_p: 0.0,
            repetition_penalty: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            ranges: None,
        }),
        vision: Some(VisionCapacity {
            feature_slots: FEATURE_SLOTS as u64,
            features_per_request: FEATURE_SLOTS as u64, // 12 features = 48 total patches > 16 per-call!
            max_images: 64,
            patches_per_feature: 4,
            patch_capacities: vec![8, MAX_BATCH_PATCHES as u64],
            patch_size: PATCH_SIZE as u32,
            image_token_id: 10,
            image_newline_token_id: 0,
            image_end_token_id: 0,
        }),
        frontend: Some(FrontendContract {
            tools: None,
            reasoning: None,
            image_preprocessor: Some(ImagePreprocessorKind::PatchMerge as i32),
            image_layout: Some(ImageLayoutKind::MergedSpatial2x2 as i32),
            position_dimensions: 2,
            assistant_marker: String::new(),
            message_end_markers: vec![],
            supported_reasoning_efforts: Vec::new(),
            default_reasoning_effort: String::new(),
        }),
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
            regions: vec![],
            state_rows_per_request: 1,
        }),
        max_active: 1,
        max_sequence_tokens: 256,
        prefill_chunk_size: 4,
        page_tokens: 64,
        completion_token_capacity: 8,
        reserve_bytes: Some(64 * 1024 * 1024),
        embedding_tables: vec![],
        graphs: vec![
            GraphContract {
                name: "vision_small".to_string(),
                kind: ProgramKind::Vision as i32,
                batch_capacity: 1,
                token_capacity: 8,
                prefill_capacity: 0,
                draft_tokens: None,
                verify_tokens: None,
                packed_token_capacity: 8,
                state_rows_per_request: 1,
                inputs: vision_inputs.clone(),
                state: vec![],
                draft_cursor: None,
                embedding_tables: vec![],
                tuned_bindings: vec![],
                arg_bindings: vec![],
            },
            GraphContract {
                name: "vision_large".to_string(),
                kind: ProgramKind::Vision as i32,
                batch_capacity: 1,
                token_capacity: MAX_BATCH_PATCHES as u64,
                prefill_capacity: 0,
                draft_tokens: None,
                verify_tokens: None,
                packed_token_capacity: MAX_BATCH_PATCHES as u64,
                state_rows_per_request: 1,
                inputs: vision_inputs,
                state: vec![],
                draft_cursor: None,
                embedding_tables: vec![],
                tuned_bindings: vec![],
                arg_bindings: vec![],
            },
            GraphContract {
                name: "terminal_prefill_4".to_string(),
                kind: ProgramKind::TerminalPrefill as i32,
                batch_capacity: 1,
                token_capacity: 4,
                prefill_capacity: 4,
                draft_tokens: None,
                verify_tokens: None,
                packed_token_capacity: 4,
                state_rows_per_request: 1,
                inputs: text_inputs.clone(),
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
                packed_token_capacity: 1,
                state_rows_per_request: 1,
                inputs: text_inputs,
                state: vec![],
                draft_cursor: None,
                embedding_tables: vec![],
                tuned_bindings: vec![],
                arg_bindings: vec![],
            },
        ],
        startup_tuning: vec![],
        tensors: vec![],
        core_parameters: vec![],
        speculative: None,
    };

    let make_ret = |id: u32, name: &str, nbytes: u64| Allocation {
        id,
        name: name.to_string(),
        storage_class: StorageClass::RetainedStorage as i32,
        nbytes,
        alignment: 256,
        sizing: None,
        relocations: vec![],
    };
    let allocations = vec![
        make_ret(1, "abi.image_tensor", (MAX_BATCH_PATCHES * PATCH_BYTES) as u64),
        make_ret(2, ALLOC_FRAME_INDEX, 256),
        make_ret(3, ALLOC_SUBMISSION_SEQUENCE, 256),
        make_ret(4, "abi.request_slots", 256),
        make_ret(5, "abi.request_gens", 256),
        make_ret(6, "abi.prompt_tokens", 256),
        make_ret(
            7,
            "state.vision_features",
            (FEATURE_SLOTS * FEATURE_ROW_U32S * 4) as u64,
        ),
        make_ret(9, "retained.vision_call_count", 256),
        make_ret(10, ALLOC_COMPLETION_RECORDS, 4096),
        make_ret(14, "abi.vision_grid_thw", 64 * 16),
        Allocation {
            id: 12,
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
            id: 13,
            name: "kv.layer0.k".to_string(),
            storage_class: StorageClass::RetainedStorage as i32,
            nbytes: 0,
            alignment: 16_384,
            sizing: Some(DynamicSizing {
                group: DynamicCapacityGroup::KvPages as i32,
                unit_bytes: 4096,
                maximum: 32,
            }),
            relocations: vec![],
        },
    ];

    let rank_body = RankBody {
        rank: 0,
        deployment_id: "apple10-tp1".to_string(),
        allocations,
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
        core_id: vec![0x92; 32],
        model_identity: "vision-microbatch-test-v1".to_string(),
        hardware_identity: "apple10".to_string(),
        publisher: Some(PublisherMetadata {
            namespace: namespace.clone(),
            official_source: "https://example.invalid/superalloy-test/vision-mb".to_string(),
            development: true,
            license_name: "Apache-2.0".to_string(),
            license_link: "https://www.apache.org/licenses/LICENSE-2.0".to_string(),
            ranks: 1,
        }),
        payloads: vec![],
        assets: vec![],
        deployments: vec![],
    };
    let key = SigningKey::from_bytes(&[0x5Eu8; 32]);
    let protected =
        sign_protected_core(&key, core_body, vec![(dep_body, vec![rank_body])]).expect("sign");

    let ingot_path = dir.join("vision_mb.safetensors");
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
    .expect("write packed ingot");

    let mut trust = PublisherTrustStore::new();
    trust
        .add_profile(PublisherProfile {
            name: "Local Test".to_string(),
            namespace: namespace.clone(),
            public_key: key.verifying_key().to_bytes(),
            development: true,
        })
        .expect("add profile");

    let verified = VerifiedCore::open(&ingot_path, &trust).expect("verify core");
    let authorized = verified.authorize(&namespace, true).expect("authorize core");
    let model = NativeModel::load(
        &authorized,
        ModelLoadConfig {
            cache_dir: dir.join("verified_cache"),
            min_cached_tokens_per_active: 64,
            state_rows_override: Some(8),
            kv_pages_override: Some(16),
            ..ModelLoadConfig::default()
        },
    )
    .expect("NativeModel::load vision mb");

    let tok = NativeTokenizer::byte_fallback(512, vec![33]);
    let tmpl = ChatTemplate::from_authorized_core(&authorized).unwrap();
    let engine = EngineHandle::start(model, tok, tmpl, None, EngineConfig::default())
        .expect("EngineHandle::start vision mb");

    let make_packed = |specs: &[(u32, u32, u32)]| -> (Vec<u8>, Vec<[u32; 4]>, u32) {
        let mut bytes = Vec::new();
        let mut grid = Vec::new();
        let mut expected_sum = 0u32;
        for &(gh, gw, tag) in specs {
            let pc = (gh * gw) as usize;
            let nf = pc / 4;
            for f in 0..nf {
                let ftag = tag + (f as u32);
                expected_sum += ftag;
                for sub in 0..4 {
                    let mut patch = vec![0.0f32; PATCH_DIM];
                    if sub == 0 {
                        patch[0] = ftag as f32;
                    }
                    for v in patch {
                        bytes.extend_from_slice(&v.to_le_bytes());
                    }
                }
            }
            grid.push([1, gh, gw, pc as u32]);
        }
        (bytes, grid, expected_sum)
    };

    let run_req = |prompt: Vec<u32>, img: Vec<u8>, grid: Vec<[u32; 4]>| {
        let eng = engine.clone();
        async move {
            let sampling = eng
                .resolve_sampling(None, None, None, None, None, None, None)
                .unwrap();
            let (_id, mut rx) = eng
                .submit(InferenceRequest {
                    prompt_tokens: prompt,
                    message_cuts: Vec::new(),
                    initial_start: superalloy_forge::OutputStart::Content,
                    max_output_tokens: 4,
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
                    image_tensor_bytes: Some(img),
                    vision_grid_thw: Some(grid),
                })
                .expect("submit");
            let mut text = String::new();
            while let Some(ev) = rx.recv().await {
                match ev {
                    superalloy_forge::StreamEvent::Delta { content, .. } => {
                        text.push_str(&content);
                    }
                    superalloy_forge::StreamEvent::Done { .. } => break,
                    superalloy_forge::StreamEvent::Error { message, .. } => {
                        panic!("unexpected stream error: {message}");
                    }
                }
            }
            text
        }
    };

    // Request 1: 4 images [12, 4, 8, 8] = 32 patches (8 features) -> 2 micro-batches of 16 patches
    // each (both route to vision_large: +10 +10 = 20), stitched into state.vision_features[0..8].
    let (img1, grid1, sum1) = make_packed(&[(2, 6, 10), (2, 2, 20), (2, 4, 30), (2, 4, 40)]);
    assert_eq!(img1.len(), 32 * PATCH_BYTES); // 2x abi.image_tensor (16 patches)!
    let out1 = run_req(vec![8, sum1, 20, 0], img1, grid1).await;
    assert_eq!(
        out1, "Y",
        "32-patch 4-image request must micro-batch 2x16 patches and stitch all 8 feature rows on UMA"
    );

    // Request 2: 3 images [16, 4, 4] = 24 patches (6 features) -> batch 0 = 16 patches (vision_large +10)
    // + batch 1 = 8 patches (vision_small +1 -> total calls 31), stitched into [0..6].
    let (img2, grid2, sum2) = make_packed(&[(4, 4, 50), (2, 2, 70), (2, 2, 80)]);
    let out2 = run_req(vec![6, sum2, 31, 0], img2, grid2).await;
    assert_eq!(
        out2, "Y",
        "24-patch 3-image request must route batch 0 to vision_large (+10) and batch 1 to vision_small (+1)"
    );

    assert!(!engine.is_poisoned());
    engine.shutdown_drain();
}

#[tokio::test]
async fn e2e_direct_uma_embedding_write_exceeds_64mib_with_zero_staging() {
    use superalloy_forge::ple_store::{write_ple_shard, EmbeddingTableRuntimeConfig};
    use superalloy_forge::runtime::InferenceRequest;
    use superalloy_forge::{EmbeddingTableStorage, MAX_FRAME_STAGING_BYTES};
    use superalloy_ingot::proto::EmbeddingTableDesc;

    assert_eq!(MAX_FRAME_STAGING_BYTES, 128 * 1024 * 1024);

    let dir = temp_dir("e2e_direct_uma_emb_80mib");
    let _cleanup = TempCleanup(dir.clone());

    // 4-row shard x 10,240 B/row (= 40 KiB on disk) gathered across 8,192 prompt tokens
    // => 8,192 * 10,240 B = 83,886,080 B (80 MiB, strictly > old 64 MiB MAX_FRAME_STAGING_BYTES!).
    const NUM_TOKENS: usize = 8_192;
    const ROW_BYTES: usize = 10_240;
    const TOTAL_EMB_BYTES: usize = NUM_TOKENS * ROW_BYTES; // 80 MiB
    const ROWS: usize = 4;

    let mut shard_data = vec![0u8; ROWS * ROW_BYTES];
    for r in 0..ROWS {
        let tag_start: u32 = 0x1000_0000 + (r as u32) * 0x1111;
        let tag_end: u32 = 0x2000_0000 + (r as u32) * 0x2222;
        let base = r * ROW_BYTES;
        shard_data[base..base + 4].copy_from_slice(&tag_start.to_le_bytes());
        shard_data[base + ROW_BYTES - 4..base + ROW_BYTES].copy_from_slice(&tag_end.to_le_bytes());
    }
    let shard_path = dir.join("emb_big.ple");
    let hdr = write_ple_shard(&shard_path, ROWS as u64, ROW_BYTES, &shard_data).expect("write ple");

    const BIG_EMB_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

kernel void verify_80mib_emb_step(
    device const int* frame_idx_buf [[buffer(0)]],
    device const long* seq_buf [[buffer(1)]],
    device const int* request_slots [[buffer(2)]],
    device const long* request_gens [[buffer(3)]],
    device const uint* emb_rows [[buffer(4)]],
    device long* completions [[buffer(5)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid != 0) return;
    int frame = frame_idx_buf[0] & 1;
    long seq = seq_buf[0];
    int slot = request_slots[0];
    long gen = request_gens[0];
    uint base = uint(frame) * 24u;
    for (uint i = 0; i < 24u; ++i) completions[base + i] = 0L;
    if (slot <= 0) {
        completions[base + 12] = -1L;
        completions[base + 13] = -1L;
        return;
    }
    // Token 0 uses row 1 -> first u32 = 0x10001111; Token 8191 uses row 3 -> last u32 = 0x20006666.
    // 83,886,080 B / 4 B = 20,971,520 u32s -> last word index = 20,971,519.
    uint first_word = emb_rows[0];
    uint last_word = emb_rows[20971519u];
    bool ok = (first_word == 0x10001111u) && (last_word == 0x20006666u);
    completions[base + 0] = gen;
    completions[base + 1] = seq;
    completions[base + 2] = 8192L;
    completions[base + 3] = 1L;
    completions[base + 4] = ok ? 79L : 69L; // 'O' or 'E'
    completions[base + 5] = ok ? 2L : 4L;   // StoppedEos or Error
    completions[base + 6] = ok ? 0L : 77L;
    completions[base + 8] = 1L;
    completions[base + 12] = -1L;
    completions[base + 13] = -1L;
    completions[base + 15] = 1L;
    for (uint k = 0; k < 8u; ++k) completions[base + 16u + k] = -1L;
    completions[base + 16] = ok ? 79L : 69L;
}
"#;

    let dev = Device::open(0).expect("Metal 4 device required");
    let comp = dev.create_compiler(true).expect("create compiler");
    let lib = comp
        .compile_library(BIG_EMB_MSL, None)
        .expect("compile 80mib emb MSL 4.1");
    let _p = comp
        .build_pipeline(&lib, "verify_80mib_emb_step", "verify_80mib_emb_step", 0, false)
        .expect("build verify_80mib_emb_step");
    let archive_tmp = dir.join("big_emb.mtl4archive");
    comp.flush_archive(&archive_tmp).expect("flush archive");
    let archive_bytes = fs::read(&archive_tmp).expect("read archive");
    let enc_archive =
        encode_executable(1, ExecutableKind::Mtl4Archive, &archive_bytes).expect("encode archive");

    let buf_arg = |slot: u8, allocation_id: u32| SymbolicArg::BufferOffset {
        slot,
        allocation_id,
        byte_offset: 0,
    };
    let bundle = SerializedProgramBundle {
        version: PROGRAM_BUNDLE_VERSION,
        pipelines: vec![PipelineSpec {
            fn_name: "verify_80mib_emb_step".to_string(),
            archive_label: "verify_80mib_emb_step".to_string(),
            req_threads_x: 0,
            support_icb: false,
        }],
        programs: vec![SerializedProgram {
            name: "terminal_prefill_8192".to_string(),
            ops: vec![SymbolicOp::ComputeDispatch {
                pipeline_idx: 0,
                grid: [1, 1, 1],
                tg: [1, 1, 1],
                tg_mem_bytes: 0,
                barrier_before: 0,
                bindings: vec![
                    buf_arg(0, 1),
                    buf_arg(1, 2),
                    buf_arg(2, 3),
                    buf_arg(3, 4),
                    buf_arg(4, 5),
                    buf_arg(5, 6),
                ],
            }],
        }],
    };
    let bundle_bytes = bundle.to_bytes().expect("serialize 80mib bundle");
    let enc_prog =
        encode_executable(2, ExecutableKind::Program, &bundle_bytes).expect("encode program");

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

    let serving = ServingContract {
        model_id: "org/direct-uma-emb-80mib".to_string(),
        identity: "direct-uma-emb-80mib-v1".to_string(),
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
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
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
            planes: vec![PagePlane {
                name: "kv.layer0.k".to_string(),
                unit_bytes: 4096,
            }],
            row_plane_name: "continuation.rows".to_string(),
            row_bytes: 256,
        }),
        continuation: Some(ContinuationLayout {
            row_bytes: 256,
            regions: vec![],
            state_rows_per_request: 1,
        }),
        max_active: 1,
        max_sequence_tokens: 8192,
        prefill_chunk_size: 8192,
        page_tokens: 64,
        completion_token_capacity: 8,
        reserve_bytes: Some(64 * 1024 * 1024),
        embedding_tables: vec![EmbeddingTableDesc {
            id: 0,
            name: "emb_big".to_string(),
            rows: ROWS as u64,
            embedding_width: (ROW_BYTES / 2) as u32,
            scale_block: 0,
            row_bytes: ROW_BYTES as u32,
            scale_row_bytes: 0,
            ngram_max_order: 1,
            hash_multipliers: vec![],
            head_vocab_sizes: vec![],
            head_offsets: vec![],
            canonical_map_asset: String::new(),
            shard_filename: "emb_big.ple".to_string(),
            shard_sha256: hdr.sha256.to_vec(),
        }],
        graphs: vec![GraphContract {
            name: "terminal_prefill_8192".to_string(),
            kind: ProgramKind::TerminalPrefill as i32,
            batch_capacity: 1,
            token_capacity: NUM_TOKENS as u64,
            prefill_capacity: NUM_TOKENS as u64,
            draft_tokens: None,
            verify_tokens: None,
            packed_token_capacity: NUM_TOKENS as u64,
            state_rows_per_request: 1,
            inputs: vec![
                vb(1, ValueSource::FrameIndex, InputIndexing::Scalar),
                vb(2, ValueSource::SubmissionSequence, InputIndexing::Scalar),
                vb(3, ValueSource::RequestSlot, InputIndexing::SubmissionRow),
                vb(4, ValueSource::RequestGeneration, InputIndexing::SubmissionRow),
                vb(5, ValueSource::EmbeddingRows, InputIndexing::PackedToken),
            ],
            state: vec![],
            draft_cursor: None,
            embedding_tables: vec![0],
            tuned_bindings: vec![],
            arg_bindings: vec![],
        }],
        startup_tuning: vec![],
        tensors: vec![],
        core_parameters: vec![],
        speculative: None,
    };

    let make_ret = |id: u32, name: &str, nbytes: u64| Allocation {
        id,
        name: name.to_string(),
        storage_class: StorageClass::RetainedStorage as i32,
        nbytes,
        alignment: 256,
        sizing: None,
        relocations: vec![],
    };
    let allocations = vec![
        make_ret(1, ALLOC_FRAME_INDEX, 256),
        make_ret(2, ALLOC_SUBMISSION_SEQUENCE, 256),
        make_ret(3, "abi.request_slots", 256),
        make_ret(4, "abi.request_gens", 256),
        make_ret(5, "abi.emb_rows", TOTAL_EMB_BYTES as u64),
        make_ret(6, ALLOC_COMPLETION_RECORDS, 4096),
        Allocation {
            id: 7,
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
            id: 8,
            name: "kv.layer0.k".to_string(),
            storage_class: StorageClass::RetainedStorage as i32,
            nbytes: 0,
            alignment: 16_384,
            sizing: Some(DynamicSizing {
                group: DynamicCapacityGroup::KvPages as i32,
                unit_bytes: 4096,
                maximum: 256,
            }),
            relocations: vec![],
        },
    ];

    let rank_body = RankBody {
        rank: 0,
        deployment_id: "apple10-tp1".to_string(),
        allocations,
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
        core_id: vec![0x92; 32],
        model_identity: "direct-uma-emb-80mib-v1".to_string(),
        hardware_identity: "apple10".to_string(),
        publisher: Some(PublisherMetadata {
            namespace: namespace.clone(),
            official_source: "https://example.invalid/superalloy-test/direct-uma-emb".to_string(),
            development: true,
            license_name: "Apache-2.0".to_string(),
            license_link: "https://www.apache.org/licenses/LICENSE-2.0".to_string(),
            ranks: 1,
        }),
        payloads: vec![],
        assets: vec![],
        deployments: vec![],
    };
    let key = SigningKey::from_bytes(&[0x6Eu8; 32]);
    let protected =
        sign_protected_core(&key, core_body, vec![(dep_body, vec![rank_body])]).expect("sign");

    let ingot_path = dir.join("direct_uma_emb.safetensors");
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
    .expect("write packed ingot");

    let mut trust = PublisherTrustStore::new();
    trust
        .add_profile(PublisherProfile {
            name: "Local Test".to_string(),
            namespace: namespace.clone(),
            public_key: key.verifying_key().to_bytes(),
            development: true,
        })
        .expect("add profile");

    let verified = VerifiedCore::open(&ingot_path, &trust).expect("verify core");
    let authorized = verified.authorize(&namespace, true).expect("authorize core");
    let load_cfg = ModelLoadConfig {
        cache_dir: dir.join("verified_cache"),
        min_cached_tokens_per_active: 64,
        state_rows_override: Some(4),
        kv_pages_override: Some(130),
        embedding_shard_dir: Some(dir.clone()),
        embedding_table_config: EmbeddingTableRuntimeConfig {
            storage: EmbeddingTableStorage::Disk,
            cache_size_bytes: 0,
            resident_scales: false,
            worker_threads: 1,
        },
        ..ModelLoadConfig::default()
    };

    // 1. Verify ProgramExecutor stays at 1 MiB staging (does NOT pre-allocate 2x 80 MiB staging)
    //    and direct UMA write keeps staging_cursor == 0.
    {
        let mut model_check = NativeModel::load(&authorized, load_cfg.clone()).expect("load check");
        let zeros = vec![0u8; 4096];
        model_check
            .write_allocation_bytes(5, 0, &zeros)
            .expect("direct write_allocation_bytes");
        let poison = PoisonState::new();
        let constrained = std::sync::Arc::new(AtomicU64::new(0));
        let exec = ProgramExecutor::new(model_check, poison, constrained).expect("executor");
        assert_eq!(exec.frame_staging_capacity(), 1024 * 1024);
        assert_eq!(exec.staging_cursor(), 0);
        assert!(exec.shutdown_drain(Duration::from_secs(5)));
    }

    // 2. Full EngineHandle E2E: 8,192-token TerminalPrefill gathers 80 MiB directly into UMA
    //    `abi.emb_rows` with zero staging overflow and GPU verifies both ends of the 80 MiB buffer!
    let model = NativeModel::load(&authorized, load_cfg).expect("load engine model");
    let tok = NativeTokenizer::byte_fallback(256, vec![0]);
    let tmpl = ChatTemplate::from_authorized_core(&authorized).unwrap();
    let engine = EngineHandle::start(model, tok, tmpl, None, EngineConfig::default())
        .expect("EngineHandle::start");

    let mut prompt = vec![2u32; NUM_TOKENS];
    prompt[0] = 1; // row 1 -> 0x10001111
    prompt[NUM_TOKENS - 1] = 3; // row 3 -> 0x20006666
    let sampling = engine
        .resolve_sampling(None, None, None, None, None, None, None)
        .unwrap();
    let (_id, mut rx) = engine
        .submit(InferenceRequest {
            prompt_tokens: prompt,
            message_cuts: Vec::new(),
            initial_start: superalloy_forge::OutputStart::Content,
            max_output_tokens: 1,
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
        .expect("submit 80mib prefill");

    let mut out = String::new();
    while let Some(ev) = rx.recv().await {
        match ev {
            superalloy_forge::StreamEvent::Delta { content, .. } => out.push_str(&content),
            superalloy_forge::StreamEvent::Done { .. } => break,
            superalloy_forge::StreamEvent::Error { message, .. } => {
                panic!("80 MiB direct UMA embedding prefill failed: {message}");
            }
        }
    }
    assert_eq!(out, "O", "GPU must verify exact 80 MiB direct-UMA embedding bytes");
    assert!(!engine.is_poisoned());
    engine.shutdown_drain();
}

#[tokio::test]
async fn layer_pipelined_shared_event_multi_table_gather_matches_sync_and_guards_errors() {
    use superalloy_forge::ple_store::MultiTableGatherRequest;
    use superalloy_forge::runtime::InferenceRequest;
    use superalloy_forge::{
        write_ple_shard, EmbeddingTableRuntimeConfig, EmbeddingTableStage, EmbeddingTableStorage,
    };

    let dir = temp_dir("layer_pipelined_4t");
    let _cleanup = TempCleanup(dir.clone());

    // 4 tables * 1024 tokens = 4096 total rows (>= LAYER_PIPELINED_MIN_TOTAL_ROWS = 4096).
    const NUM_TABLES: usize = 4;
    const NUM_TOKENS: usize = 1024;
    const TABLE_ROWS: usize = 256;
    const ROW_BYTES: usize = 256; // 64 u32 words per row
    const TABLE_BUF_BYTES: usize = NUM_TOKENS * ROW_BYTES; // 256 KiB per table

    // Real MSL 4.1 5-op pipeline:
    //   op 0 (pre-table Layer 0): seeds `accum[0..256]` from prompt tokens (runs BEFORE Table 0!)
    //   op 1 (Table 0): hashes Table 0's `EmbeddingRows` into `accum`
    //   op 2 (Table 1): hashes Table 1's `EmbeddingRows` into `accum`
    //   op 3 (Table 2): hashes Table 2's `EmbeddingRows` into `accum`
    //   op 4 (Table 3 + finalize): hashes Table 3 into `accum`, folds final u64 checksum, and
    //                              writes ABI 6 completion record!
    let msl = r#"
#include <metal_stdlib>
using namespace metal;

kernel void layer0_seed(
    device const int* prompt_tokens [[buffer(0)]],
    device uint* accum [[buffer(1)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= 256u) return;
    // Mix 4 prompt tokens per thread so Layer 0 does real work before Table 0 arrives.
    uint h = 0x811c9dc5u ^ (tid * 2654435761u);
    for (uint k = 0u; k < 4u; ++k) {
        uint tok = uint(prompt_tokens[tid * 4u + k]);
        h = (h ^ tok) * 16777619u;
    }
    accum[tid] = h;
}

kernel void accum_table_stage(
    device const uint* emb_words [[buffer(0)]],
    device uint* accum [[buffer(1)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= 256u) return;
    // Each thread folds 4 tokens * 64 u32 words = 256 u32 words from this table.
    uint h = accum[tid];
    uint base = tid * 256u;
    for (uint i = 0u; i < 256u; ++i) {
        h = ((h << 5u) | (h >> 27u)) ^ emb_words[base + i];
        h = h * 2654435761u + 0x9e3779b9u;
    }
    accum[tid] = h;
}

kernel void finalize_stage_and_complete(
    device const uint* emb_words [[buffer(0)]],
    device uint* accum [[buffer(1)]],
    device uint* out_checksum [[buffer(2)]],
    device const int* frame_index_buf [[buffer(3)]],
    device const long* submission_seq_buf [[buffer(4)]],
    device const int* request_slots [[buffer(5)]],
    device const long* request_gens [[buffer(6)]],
    device long* completion_records [[buffer(7)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid != 0u) return;
    // Fold Table 3 + all 256 accum lanes into a deterministic 32-bit checksum.
    uint final_h = 0x12345678u;
    for (uint i = 0u; i < 256u; ++i) {
        uint h = accum[i];
        uint base = i * 256u;
        for (uint j = 0u; j < 256u; ++j) {
            h = ((h << 5u) | (h >> 27u)) ^ emb_words[base + j];
            h = h * 2654435761u + 0x9e3779b9u;
        }
        accum[i] = h;
        final_h = ((final_h << 7u) | (final_h >> 25u)) ^ h;
    }
    out_checksum[0] = final_h;

    const uint C = 2u;
    const uint T = 8u;
    const uint STRIDE = 16u + T;
    int frame = frame_index_buf[0] & 1;
    long seq = submission_seq_buf[0];

    for (uint lane = 0u; lane < C; ++lane) {
        uint base = (uint(frame) * C + lane) * STRIDE;
        for (uint i = 0u; i < STRIDE; ++i) {
            completion_records[base + i] = 0;
        }
        int slot = request_slots[lane];
        if (slot <= 0) {
            completion_records[base + 5] = 0;
            completion_records[base + 12] = -1;
            completion_records[base + 13] = -1;
            continue;
        }
        long tok = long('P');
        completion_records[base + 0] = request_gens[lane];
        completion_records[base + 1] = seq;
        completion_records[base + 2] = 1024;
        completion_records[base + 3] = 1;
        completion_records[base + 4] = tok;
        completion_records[base + 5] = 2; // StoppedEos
        completion_records[base + 8] = 1;
        completion_records[base + 12] = -1;
        completion_records[base + 13] = -1;
        completion_records[base + 15] = 1;
        completion_records[base + 16] = tok;
        for (uint k = 1u; k < T; ++k) {
            completion_records[base + 16u + k] = -1;
        }
    }
}
"#;

    let dev = Device::open(0).expect("Metal 4 device");
    let comp = dev.create_compiler(true).expect("compiler");
    let lib = comp.compile_library(msl, None).expect("compile MSL");
    let _p0 = comp
        .build_pipeline(&lib, "layer0_seed", "layer0_seed", 0, false)
        .unwrap();
    let _p1 = comp
        .build_pipeline(&lib, "accum_table_stage", "accum_table_stage", 0, false)
        .unwrap();
    let _p2 = comp
        .build_pipeline(
            &lib,
            "finalize_stage_and_complete",
            "finalize_stage_and_complete",
            0,
            false,
        )
        .unwrap();
    let archive_tmp = dir.join("pipelined_4t.mtl4archive");
    comp.flush_archive(&archive_tmp).unwrap();
    let archive_bytes = fs::read(&archive_tmp).unwrap();

    // Write 4 distinct `.ple` shards with distinct deterministic u32 patterns per table/row.
    let mut table_descs = Vec::with_capacity(NUM_TABLES);
    for t in 0..NUM_TABLES {
        let mut table_data = vec![0u8; TABLE_ROWS * ROW_BYTES];
        for r in 0..TABLE_ROWS {
            for w in 0..(ROW_BYTES / 4) {
                let val = ((t as u32 + 1) << 24)
                    ^ ((r as u32) << 12)
                    ^ ((w as u32).wrapping_mul(0x9E37_79B9));
                let off = r * ROW_BYTES + w * 4;
                table_data[off..off + 4].copy_from_slice(&val.to_le_bytes());
            }
        }
        let shard_name = format!("pipe_emb_t{t}.ple");
        let hdr = write_ple_shard(
            &dir.join(&shard_name),
            TABLE_ROWS as u64,
            ROW_BYTES,
            &table_data,
        )
        .unwrap();
        table_descs.push(EmbeddingTableDesc {
            id: t as u32,
            name: format!("pipe_emb_t{t}"),
            rows: TABLE_ROWS as u64,
            embedding_width: 128,
            row_bytes: ROW_BYTES as u32,
            shard_filename: shard_name,
            shard_sha256: hdr.sha256.to_vec(),
            ..EmbeddingTableDesc::default()
        });
    }

    // Allocations:
    // 1: frame_index, 2: submission_seq, 3: request_slots, 4: request_gens, 5: prompt_tokens
    // 6: completion_records, 7: accum (1024 B), 8: out_checksum (256 B)
    // 10..=13: emb_rows for tables 0..=3 (256 KiB each)
    // 20: continuation.rows, 21: kv.layer0.k
    let sym_bundle = SerializedProgramBundle {
        version: PROGRAM_BUNDLE_VERSION,
        pipelines: vec![
            PipelineSpec {
                fn_name: "layer0_seed".to_string(),
                archive_label: "layer0_seed".to_string(),
                req_threads_x: 0,
                support_icb: false,
            },
            PipelineSpec {
                fn_name: "accum_table_stage".to_string(),
                archive_label: "accum_table_stage".to_string(),
                req_threads_x: 0,
                support_icb: false,
            },
            PipelineSpec {
                fn_name: "finalize_stage_and_complete".to_string(),
                archive_label: "finalize_stage_and_complete".to_string(),
                req_threads_x: 0,
                support_icb: false,
            },
        ],
        programs: vec![SerializedProgram {
            name: "terminal_prefill_1024".to_string(),
            ops: vec![
                // op 0: Layer 0 (no embedding table!)
                SymbolicOp::ComputeDispatch {
                    pipeline_idx: 0,
                    grid: [4, 1, 1],
                    tg: [64, 1, 1],
                    tg_mem_bytes: 0,
                    barrier_before: 0,
                    bindings: vec![
                        SymbolicArg::BufferOffset {
                            slot: 0,
                            allocation_id: 5,
                            byte_offset: 0,
                        },
                        SymbolicArg::BufferOffset {
                            slot: 1,
                            allocation_id: 7,
                            byte_offset: 0,
                        },
                    ],
                },
                // op 1: Table 0
                SymbolicOp::ComputeDispatch {
                    pipeline_idx: 1,
                    grid: [4, 1, 1],
                    tg: [64, 1, 1],
                    tg_mem_bytes: 0,
                    barrier_before: 2,
                    bindings: vec![
                        SymbolicArg::BufferOffset {
                            slot: 0,
                            allocation_id: 10,
                            byte_offset: 0,
                        },
                        SymbolicArg::BufferOffset {
                            slot: 1,
                            allocation_id: 7,
                            byte_offset: 0,
                        },
                    ],
                },
                // op 2: Table 1
                SymbolicOp::ComputeDispatch {
                    pipeline_idx: 1,
                    grid: [4, 1, 1],
                    tg: [64, 1, 1],
                    tg_mem_bytes: 0,
                    barrier_before: 2,
                    bindings: vec![
                        SymbolicArg::BufferOffset {
                            slot: 0,
                            allocation_id: 11,
                            byte_offset: 0,
                        },
                        SymbolicArg::BufferOffset {
                            slot: 1,
                            allocation_id: 7,
                            byte_offset: 0,
                        },
                    ],
                },
                // op 3: Table 2
                SymbolicOp::ComputeDispatch {
                    pipeline_idx: 1,
                    grid: [4, 1, 1],
                    tg: [64, 1, 1],
                    tg_mem_bytes: 0,
                    barrier_before: 2,
                    bindings: vec![
                        SymbolicArg::BufferOffset {
                            slot: 0,
                            allocation_id: 12,
                            byte_offset: 0,
                        },
                        SymbolicArg::BufferOffset {
                            slot: 1,
                            allocation_id: 7,
                            byte_offset: 0,
                        },
                    ],
                },
                // op 4: Table 3 + finalize checksum + ABI 6 completion
                SymbolicOp::ComputeDispatch {
                    pipeline_idx: 2,
                    grid: [1, 1, 1],
                    tg: [1, 1, 1],
                    tg_mem_bytes: 0,
                    barrier_before: 2,
                    bindings: vec![
                        SymbolicArg::BufferOffset {
                            slot: 0,
                            allocation_id: 13,
                            byte_offset: 0,
                        },
                        SymbolicArg::BufferOffset {
                            slot: 1,
                            allocation_id: 7,
                            byte_offset: 0,
                        },
                        SymbolicArg::BufferOffset {
                            slot: 2,
                            allocation_id: 8,
                            byte_offset: 0,
                        },
                        SymbolicArg::BufferOffset {
                            slot: 3,
                            allocation_id: 1,
                            byte_offset: 0,
                        },
                        SymbolicArg::BufferOffset {
                            slot: 4,
                            allocation_id: 2,
                            byte_offset: 0,
                        },
                        SymbolicArg::BufferOffset {
                            slot: 5,
                            allocation_id: 3,
                            byte_offset: 0,
                        },
                        SymbolicArg::BufferOffset {
                            slot: 6,
                            allocation_id: 4,
                            byte_offset: 0,
                        },
                        SymbolicArg::BufferOffset {
                            slot: 7,
                            allocation_id: 6,
                            byte_offset: 0,
                        },
                    ],
                },
            ],
        }],
    };
    let prog_bytes = sym_bundle.to_bytes().unwrap();

    let enc_archive =
        encode_executable(1, ExecutableKind::Mtl4Archive, &archive_bytes).unwrap();
    let enc_prog = encode_executable(2, ExecutableKind::Program, &prog_bytes).unwrap();

    let mut graph_inputs = vec![
        ValueBinding {
            source: ValueSource::FrameIndex as i32,
            indexing: InputIndexing::Scalar as i32,
            allocation_id: 1,
            ..ValueBinding::default()
        },
        ValueBinding {
            source: ValueSource::SubmissionSequence as i32,
            indexing: InputIndexing::Scalar as i32,
            allocation_id: 2,
            ..ValueBinding::default()
        },
        ValueBinding {
            source: ValueSource::RequestSlot as i32,
            indexing: InputIndexing::SubmissionRow as i32,
            allocation_id: 3,
            ..ValueBinding::default()
        },
        ValueBinding {
            source: ValueSource::RequestGeneration as i32,
            indexing: InputIndexing::SubmissionRow as i32,
            allocation_id: 4,
            ..ValueBinding::default()
        },
        ValueBinding {
            source: ValueSource::PromptToken as i32,
            indexing: InputIndexing::PackedToken as i32,
            allocation_id: 5,
            ..ValueBinding::default()
        },
    ];
    for t in 0..NUM_TABLES {
        graph_inputs.push(ValueBinding {
            source: ValueSource::EmbeddingRows as i32,
            indexing: InputIndexing::PackedToken as i32,
            allocation_id: 10 + t as u32,
            embedding_table_id: t as u32,
            ..ValueBinding::default()
        });
    }

    let graph = GraphContract {
        name: "terminal_prefill_1024".to_string(),
        kind: ProgramKind::TerminalPrefill as i32,
        batch_capacity: 1,
        token_capacity: NUM_TOKENS as u64,
        prefill_capacity: NUM_TOKENS as u64,
        packed_token_capacity: NUM_TOKENS as u64,
        state_rows_per_request: 1,
        inputs: graph_inputs,
        embedding_tables: (0..NUM_TABLES as u32).collect(),
        ..GraphContract::default()
    };

    let serving = ServingContract {
        model_id: "superalloy-test/layer-pipelined-4t".to_string(),
        identity: "layer-pipelined-4t-v1".to_string(),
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
        max_active: 2,
        max_sequence_tokens: 2048,
        prefill_chunk_size: NUM_TOKENS as u64,
        page_tokens: 64,
        completion_token_capacity: 8,
        reserve_bytes: Some(64 * 1024 * 1024),
        embedding_tables: table_descs,
        graphs: vec![graph],
        ..ServingContract::default()
    };

    let make_ret = |id: u32, name: &str, nbytes: u64| Allocation {
        id,
        name: name.to_string(),
        storage_class: StorageClass::RetainedStorage as i32,
        nbytes,
        alignment: 256,
        sizing: None,
        relocations: vec![],
    };
    let mut allocations = vec![
        make_ret(1, ALLOC_FRAME_INDEX, 256),
        make_ret(2, ALLOC_SUBMISSION_SEQUENCE, 256),
        make_ret(3, "abi.request_slots", 256),
        make_ret(4, "abi.request_gens", 256),
        make_ret(5, "abi.prompt_tokens", (NUM_TOKENS * 4) as u64),
        make_ret(6, ALLOC_COMPLETION_RECORDS, 4096),
        make_ret(7, "state.accum", 1024),
        make_ret(8, "state.out_checksum", 256),
    ];
    for t in 0..NUM_TABLES {
        allocations.push(make_ret(
            10 + t as u32,
            &format!("abi.emb_t{t}"),
            TABLE_BUF_BYTES as u64,
        ));
    }
    allocations.push(Allocation {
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
    });
    allocations.push(Allocation {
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
    });

    let rank_body = RankBody {
        rank: 0,
        deployment_id: "apple10-tp1".to_string(),
        allocations,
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
        core_id: vec![0x93; 32],
        model_identity: "layer-pipelined-4t-v1".to_string(),
        hardware_identity: "apple10".to_string(),
        publisher: Some(PublisherMetadata {
            namespace: namespace.clone(),
            official_source: "https://example.invalid/superalloy-test/layer-pipelined-4t"
                .to_string(),
            development: true,
            license_name: "Apache-2.0".to_string(),
            license_link: "https://www.apache.org/licenses/LICENSE-2.0".to_string(),
            ranks: 1,
        }),
        payloads: vec![],
        assets: vec![],
        deployments: vec![],
    };
    let key = SigningKey::from_bytes(&[0x71u8; 32]);
    let protected =
        sign_protected_core(&key, core_body, vec![(dep_body, vec![rank_body])]).unwrap();
    let ingot_path = dir.join("layer_pipelined_4t.safetensors");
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
    let authorized = verified.authorize(&namespace, true).unwrap();
    let load_cfg = ModelLoadConfig {
        cache_dir: dir.join("verified_cache"),
        min_cached_tokens_per_active: 64,
        state_rows_override: Some(4),
        kv_pages_override: Some(64),
        embedding_shard_dir: Some(dir.clone()),
        embedding_table_config: EmbeddingTableRuntimeConfig {
            storage: EmbeddingTableStorage::Disk,
            cache_size_bytes: 0,
            resident_scales: false,
            worker_threads: 8,
        },
        ..ModelLoadConfig::default()
    };

    let prompt_tokens: Vec<u32> = (0..NUM_TOKENS)
        .map(|i| ((i * 37 + 13) % TABLE_ROWS) as u32)
        .collect();
    let prompt_bytes: Vec<u8> = prompt_tokens
        .iter()
        .flat_map(|&t| (t as i32).to_le_bytes())
        .collect();
    let row_ids: Vec<u64> = prompt_tokens.iter().map(|&t| u64::from(t)).collect();

    // 1. Direct Executor test: compare Synchronous Direct-UMA Gather vs Layer-Pipelined
    //    `MTLSharedEvent` Gather (bit-exact GPU checksum!) + verify EventStageGuard on error!
    {
        let model = NativeModel::load(&authorized, load_cfg.clone()).expect("load model");
        // Recipe-free inspection discovered exact strictly-increasing stages [(0,1),(1,2),(2,3),(3,4)]!
        assert_eq!(
            model.programs()[0].embedding_pipeline_stages,
            vec![
                EmbeddingTableStage {
                    table_id: 0,
                    first_use_op: 1,
                },
                EmbeddingTableStage {
                    table_id: 1,
                    first_use_op: 2,
                },
                EmbeddingTableStage {
                    table_id: 2,
                    first_use_op: 3,
                },
                EmbeddingTableStage {
                    table_id: 3,
                    first_use_op: 4,
                },
            ]
        );

        let poison = PoisonState::new();
        let constrained = std::sync::Arc::new(AtomicU64::new(0));
        let mut exec = ProgramExecutor::new(model, poison, constrained).expect("executor");

        let slot_bytes = [1i32, 0i32]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>();
        let gen_bytes = [10i64, 0i64]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>();

        // 1a. Synchronous direct-to-UMA baseline via `with_embedding_store_and_disjoint_alloc_slices_mut`.
        exec.stage_input_write(3, 0, &slot_bytes).unwrap();
        exec.stage_input_write(4, 0, &gen_bytes).unwrap();
        exec.stage_input_write(5, 0, &prompt_bytes).unwrap();
        let all_spans: Vec<(u32, u64, usize)> = (0..NUM_TABLES)
            .map(|t| (10 + t as u32, 0, TABLE_BUF_BYTES))
            .collect();
        exec.model_mut()
            .with_embedding_store_and_disjoint_alloc_slices_mut(&all_spans, |store, slices| {
                let mut reqs: Vec<MultiTableGatherRequest<'_>> = slices
                    .iter_mut()
                    .enumerate()
                    .map(|(t, dst)| MultiTableGatherRequest {
                        table_id: t as u32,
                        row_ids: &row_ids,
                        is_scales: false,
                        dst,
                    })
                    .collect();
                store.gather_multi_into(&mut reqs)
            })
            .unwrap();
        let sync_fence = exec.submit(0, PipeliningContext::default()).unwrap();
        let sync_frame = exec
            .wait_next_completion(5_000)
            .unwrap()
            .expect("sync frame");
        assert_eq!(sync_frame.fence, sync_fence);
        let sync_checksum = u32::from_le_bytes(
            exec.model()
                .read_allocation_bytes(8, 0, 4)
                .unwrap()
                .try_into()
                .unwrap(),
        );
        assert_ne!(sync_checksum, 0);

        // 1b. Poison all 4 UMA embedding buffers + checksum with 0xDD so any stale read fails!
        let poison_fill = vec![0xDDu8; TABLE_BUF_BYTES];
        for t in 0..NUM_TABLES {
            exec.model_mut()
                .write_allocation_bytes(10 + t as u32, 0, &poison_fill)
                .unwrap();
        }
        exec.model_mut()
            .write_allocation_bytes(8, 0, &[0xDD; 4])
            .unwrap();

        // Submit Layer-Pipelined `MTLSharedEvent` multi-table execution!
        exec.stage_input_write(3, 0, &slot_bytes).unwrap();
        exec.stage_input_write(4, 0, &gen_bytes).unwrap();
        exec.stage_input_write(5, 0, &prompt_bytes).unwrap();
        let split_ops = [1usize, 2, 3, 4];
        let pipe_fence = exec
            .submit_with_pipelined_embeddings(
                0,
                PipeliningContext::default(),
                &split_ops,
                |m, guard| {
                    for t in 0..NUM_TABLES {
                        let span = [(10 + t as u32, 0u64, TABLE_BUF_BYTES)];
                        m.with_embedding_store_and_disjoint_alloc_slices_mut(
                            &span,
                            |store, slices| {
                                store.gather_rows_into(t as u32, &row_ids, slices[0])?;
                                Ok(())
                            },
                        )?;
                        guard.signal_next()?;
                    }
                    Ok(())
                },
            )
            .expect("pipelined submit");
        assert_eq!(exec.pipelined_embed_signaled_value(), 4);
        let pipe_frame = exec
            .wait_next_completion(5_000)
            .unwrap()
            .expect("pipelined frame");
        assert_eq!(pipe_frame.fence, pipe_fence);
        let pipe_checksum = u32::from_le_bytes(
            exec.model()
                .read_allocation_bytes(8, 0, 4)
                .unwrap()
                .try_into()
                .unwrap(),
        );
        assert_eq!(
            pipe_checksum, sync_checksum,
            "layer-pipelined MTLSharedEvent GPU checksum MUST match synchronous gather bit-for-bit"
        );
        assert_eq!(exec.frame_staging_capacity(), 1024 * 1024);

        // 1c. Verify RAII EventStageGuard signals remaining stages on CPU gather error ->
        //     ZERO Metal queue deadlock and clean GPU drain!
        exec.stage_input_write(3, 0, &slot_bytes).unwrap();
        exec.stage_input_write(4, 0, &gen_bytes).unwrap();
        exec.stage_input_write(5, 0, &prompt_bytes).unwrap();
        let err_t0 = std::time::Instant::now();
        let err = exec
            .submit_with_pipelined_embeddings(
                0,
                PipeliningContext::default(),
                &split_ops,
                |_m, guard| {
                    // Signal Stage 0, then simulate an NVMe I/O error before Stage 1..3!
                    guard.signal_next()?;
                    assert_eq!(guard.remaining_stages(), 3);
                    Err(superalloy_forge::ForgeError::Io(std::io::Error::other(
                        "injected stage-1 NVMe error",
                    )))
                },
            )
            .expect_err("injected error must propagate");
        assert!(err.to_string().contains("injected stage-1 NVMe error"));
        assert!(
            err_t0.elapsed() < Duration::from_secs(2),
            "EventStageGuard must unblock Metal queue immediately without hanging"
        );
        // EventStageGuard::drop signaled final_stage (4 + 4 = 8)!
        assert_eq!(exec.pipelined_embed_signaled_value(), 8);
        assert!(exec.is_poisoned());
        assert!(
            exec.shutdown_drain(Duration::from_secs(5)),
            "Metal queue must drain cleanly after EventStageGuard unblock"
        );
    }

    // 2. Full EngineHandle E2E: runtime automatically activates Layer-Pipelined MTLSharedEvent
    //    gather on 1024 tokens * 4 tables = 4096 rows and returns exact token!
    let model = NativeModel::load(&authorized, load_cfg).unwrap();
    let tok = NativeTokenizer::byte_fallback(256, vec![0]);
    let tmpl = ChatTemplate::from_authorized_core(&authorized).unwrap();
    let engine = EngineHandle::start(model, tok, tmpl, None, EngineConfig::default()).unwrap();
    let sampling = engine
        .resolve_sampling(None, None, None, None, None, None, None)
        .unwrap();
    let (_id, mut rx) = engine
        .submit(InferenceRequest {
            prompt_tokens,
            message_cuts: Vec::new(),
            initial_start: superalloy_forge::OutputStart::Content,
            max_output_tokens: 1,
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
                panic!("layer-pipelined EngineHandle prefill failed: {message}");
            }
        }
    }
    assert_eq!(out, "P");
    assert!(!engine.is_poisoned());
    engine.shutdown_drain();
}

/// Shared helpers for Wave-6 Metal 4 E2E tests (`.ple` shard writing, `.mtl4archive` compilation,
/// signed packed ingot packaging, and disk-backed `EngineHandle` execution).
mod wave6_test_helpers {
    use super::*;
    use std::path::Path;
    use superalloy_forge::ple_store::{write_ple_shard, EmbeddingTableRuntimeConfig};
    use superalloy_forge::{EmbeddingTableStorage, InferenceRequest};
    use superalloy_ingot::AuthorizedCore;

    pub(super) fn compile_test_mtl4_archive(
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

    pub(super) fn write_test_ple_table(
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

    pub(super) fn make_retained_alloc(id: u32, name: &str, nbytes: u64) -> Allocation {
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

    pub(super) fn base_wave6_allocations() -> Vec<Allocation> {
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

    pub(super) fn base_wave6_serving_contract(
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
    pub(super) fn sign_and_write_test_ingot(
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

    pub(super) fn wave6_disk_load_config(dir: &Path, cache_size_bytes: u64) -> ModelLoadConfig {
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

    pub(super) async fn run_wave6_engine_prompt(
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

/// Wave-6 Real Metal 4 E2E Test (a) + (b):
/// - Verifies recipe-free `MTLSharedEvent` layer-pipelined multi-table SSD gather activates on
///   small (`16`-row / `4`-row << `4096`) disk-backed `Decode` steps (with `RowCache` enabled).
/// - Verifies `gather_multi_into_with_ready_hook` invokes `stage_guard.signal_next()` BEFORE
///   deferred `RowCache::insert` while still populating `RowCache` for 0-disk-read hits on the
///   next decode step and producing bit-exact Metal 4 GPU checksums!
#[tokio::test]
async fn e2e_metal4_wave6_small_disk_decode_layer_pipelining_and_deferred_row_cache() {
    use superalloy_forge::ple_store::MultiTableGatherRequest;
    use superalloy_forge::EmbeddingTableStage;
    use wave6_test_helpers::*;

    const NUM_TABLES: usize = 4;
    const TABLE_ROWS: usize = 256;
    const ROW_BYTES: usize = 256; // 64 u32 words per row

    let dir = temp_dir("wave6_small_decode");
    let _cleanup = TempCleanup(dir.clone());

    let msl = r#"
#include <metal_stdlib>
using namespace metal;

kernel void prefill_emit_a(
    device const int* frame_index_buf [[buffer(0)]],
    device const long* submission_seq_buf [[buffer(1)]],
    device const int* request_slots [[buffer(2)]],
    device const long* request_gens [[buffer(3)]],
    device long* completion_records [[buffer(4)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid != 0u) return;
    const uint C = 2u;
    const uint T = 8u;
    const uint STRIDE = 16u + T;
    int frame = frame_index_buf[0] & 1;
    long seq = submission_seq_buf[0];
    for (uint lane = 0u; lane < C; ++lane) {
        uint base = (uint(frame) * C + lane) * STRIDE;
        for (uint i = 0u; i < STRIDE; ++i) completion_records[base + i] = 0;
        if (request_slots[lane] <= 0) {
            completion_records[base + 12] = -1;
            completion_records[base + 13] = -1;
            continue;
        }
        long tok = long('A');
        completion_records[base + 0] = request_gens[lane];
        completion_records[base + 1] = seq;
        completion_records[base + 2] = 4;
        completion_records[base + 3] = 1;
        completion_records[base + 4] = tok;
        completion_records[base + 5] = 1; // Running
        completion_records[base + 8] = 1;
        completion_records[base + 12] = -1;
        completion_records[base + 13] = -1;
        completion_records[base + 15] = 1;
        completion_records[base + 16] = tok;
        for (uint k = 1u; k < T; ++k) completion_records[base + 16u + k] = -1;
    }
}

kernel void decode_layer0_seed(
    device const int* pending_tok [[buffer(0)]],
    device uint* accum [[buffer(1)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid == 0u) {
        accum[0] = (uint(pending_tok[0]) * 2654435761u) ^ 0xA5A55A5Au;
    }
}

kernel void decode_fold_table(
    device const uint* emb_words [[buffer(0)]],
    device uint* accum [[buffer(1)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid != 0u) return;
    uint h = accum[0];
    for (uint j = 0u; j < 64u; ++j) {
        h = ((h << 5u) | (h >> 27u)) ^ emb_words[j];
        h = h * 2654435761u + 0x9e3779b9u;
    }
    accum[0] = h;
}

kernel void decode_finalize(
    device const uint* emb_words [[buffer(0)]],
    device uint* accum [[buffer(1)]],
    device uint* out_checksum [[buffer(2)]],
    device const int* pending_tok [[buffer(3)]],
    device const int* frame_index_buf [[buffer(4)]],
    device const long* submission_seq_buf [[buffer(5)]],
    device const int* request_slots [[buffer(6)]],
    device const long* request_gens [[buffer(7)]],
    device long* completion_records [[buffer(8)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid != 0u) return;
    uint h = accum[0];
    for (uint j = 0u; j < 64u; ++j) {
        h = ((h << 5u) | (h >> 27u)) ^ emb_words[j];
        h = h * 2654435761u + 0x9e3779b9u;
    }
    accum[0] = h;
    out_checksum[0] = h;

    const uint C = 2u;
    const uint T = 8u;
    const uint STRIDE = 16u + T;
    int frame = frame_index_buf[0] & 1;
    long seq = submission_seq_buf[0];
    for (uint lane = 0u; lane < C; ++lane) {
        uint base = (uint(frame) * C + lane) * STRIDE;
        for (uint i = 0u; i < STRIDE; ++i) completion_records[base + i] = 0;
        if (request_slots[lane] <= 0) {
            completion_records[base + 12] = -1;
            completion_records[base + 13] = -1;
            continue;
        }
        // Emit next ASCII char deterministically ('A' -> 'B' -> 'C' -> 'D').
        long next_tok = long(pending_tok[lane] + 1);
        completion_records[base + 0] = request_gens[lane];
        completion_records[base + 1] = seq;
        completion_records[base + 2] = 0;
        completion_records[base + 3] = 1;
        completion_records[base + 4] = next_tok;
        completion_records[base + 5] = 1; // Running
        completion_records[base + 8] = 1;
        completion_records[base + 12] = -1;
        completion_records[base + 13] = -1;
        completion_records[base + 15] = 1;
        completion_records[base + 16] = next_tok;
        for (uint k = 1u; k < T; ++k) completion_records[base + 16u + k] = -1;
    }
}
"#;

    let archive_bytes = compile_test_mtl4_archive(
        &dir,
        "small_decode_4t.mtl4archive",
        msl,
        &[
            "prefill_emit_a",
            "decode_layer0_seed",
            "decode_fold_table",
            "decode_finalize",
        ],
    );

    let table_descs: Vec<EmbeddingTableDesc> = (0..NUM_TABLES)
        .map(|t| write_test_ple_table(&dir, t as u32, "dec_emb", TABLE_ROWS, ROW_BYTES, 10).0)
        .collect();

    let sym_bundle = SerializedProgramBundle {
        version: PROGRAM_BUNDLE_VERSION,
        pipelines: vec![
            PipelineSpec {
                fn_name: "prefill_emit_a".to_string(),
                archive_label: "prefill_emit_a".to_string(),
                req_threads_x: 0,
                support_icb: false,
            },
            PipelineSpec {
                fn_name: "decode_layer0_seed".to_string(),
                archive_label: "decode_layer0_seed".to_string(),
                req_threads_x: 0,
                support_icb: false,
            },
            PipelineSpec {
                fn_name: "decode_fold_table".to_string(),
                archive_label: "decode_fold_table".to_string(),
                req_threads_x: 0,
                support_icb: false,
            },
            PipelineSpec {
                fn_name: "decode_finalize".to_string(),
                archive_label: "decode_finalize".to_string(),
                req_threads_x: 0,
                support_icb: false,
            },
        ],
        programs: vec![
            SerializedProgram {
                name: "terminal_prefill_4".to_string(),
                ops: vec![SymbolicOp::ComputeDispatch {
                    pipeline_idx: 0,
                    grid: [1, 1, 1],
                    tg: [1, 1, 1],
                    tg_mem_bytes: 0,
                    barrier_before: 0,
                    bindings: vec![
                        SymbolicArg::BufferOffset {
                            slot: 0,
                            allocation_id: 1,
                            byte_offset: 0,
                        },
                        SymbolicArg::BufferOffset {
                            slot: 1,
                            allocation_id: 2,
                            byte_offset: 0,
                        },
                        SymbolicArg::BufferOffset {
                            slot: 2,
                            allocation_id: 3,
                            byte_offset: 0,
                        },
                        SymbolicArg::BufferOffset {
                            slot: 3,
                            allocation_id: 4,
                            byte_offset: 0,
                        },
                        SymbolicArg::BufferOffset {
                            slot: 4,
                            allocation_id: 6,
                            byte_offset: 0,
                        },
                    ],
                }],
            },
            SerializedProgram {
                name: "decode_b1_4t".to_string(),
                ops: vec![
                    // op 0: Layer 0 (runs immediately!)
                    SymbolicOp::ComputeDispatch {
                        pipeline_idx: 1,
                        grid: [1, 1, 1],
                        tg: [1, 1, 1],
                        tg_mem_bytes: 0,
                        barrier_before: 0,
                        bindings: vec![
                            SymbolicArg::BufferOffset {
                                slot: 0,
                                allocation_id: 5,
                                byte_offset: 0,
                            },
                            SymbolicArg::BufferOffset {
                                slot: 1,
                                allocation_id: 7,
                                byte_offset: 0,
                            },
                        ],
                    },
                    // op 1: Table 0
                    SymbolicOp::ComputeDispatch {
                        pipeline_idx: 2,
                        grid: [1, 1, 1],
                        tg: [1, 1, 1],
                        tg_mem_bytes: 0,
                        barrier_before: 1,
                        bindings: vec![
                            SymbolicArg::BufferOffset {
                                slot: 0,
                                allocation_id: 10,
                                byte_offset: 0,
                            },
                            SymbolicArg::BufferOffset {
                                slot: 1,
                                allocation_id: 7,
                                byte_offset: 0,
                            },
                        ],
                    },
                    // op 2: Table 1
                    SymbolicOp::ComputeDispatch {
                        pipeline_idx: 2,
                        grid: [1, 1, 1],
                        tg: [1, 1, 1],
                        tg_mem_bytes: 0,
                        barrier_before: 1,
                        bindings: vec![
                            SymbolicArg::BufferOffset {
                                slot: 0,
                                allocation_id: 11,
                                byte_offset: 0,
                            },
                            SymbolicArg::BufferOffset {
                                slot: 1,
                                allocation_id: 7,
                                byte_offset: 0,
                            },
                        ],
                    },
                    // op 3: Table 2
                    SymbolicOp::ComputeDispatch {
                        pipeline_idx: 2,
                        grid: [1, 1, 1],
                        tg: [1, 1, 1],
                        tg_mem_bytes: 0,
                        barrier_before: 1,
                        bindings: vec![
                            SymbolicArg::BufferOffset {
                                slot: 0,
                                allocation_id: 12,
                                byte_offset: 0,
                            },
                            SymbolicArg::BufferOffset {
                                slot: 1,
                                allocation_id: 7,
                                byte_offset: 0,
                            },
                        ],
                    },
                    // op 4: Table 3 + finalize + ABI 6 completion
                    SymbolicOp::ComputeDispatch {
                        pipeline_idx: 3,
                        grid: [1, 1, 1],
                        tg: [1, 1, 1],
                        tg_mem_bytes: 0,
                        barrier_before: 1,
                        bindings: vec![
                            SymbolicArg::BufferOffset {
                                slot: 0,
                                allocation_id: 13,
                                byte_offset: 0,
                            },
                            SymbolicArg::BufferOffset {
                                slot: 1,
                                allocation_id: 7,
                                byte_offset: 0,
                            },
                            SymbolicArg::BufferOffset {
                                slot: 2,
                                allocation_id: 8,
                                byte_offset: 0,
                            },
                            SymbolicArg::BufferOffset {
                                slot: 3,
                                allocation_id: 5,
                                byte_offset: 0,
                            },
                            SymbolicArg::BufferOffset {
                                slot: 4,
                                allocation_id: 1,
                                byte_offset: 0,
                            },
                            SymbolicArg::BufferOffset {
                                slot: 5,
                                allocation_id: 2,
                                byte_offset: 0,
                            },
                            SymbolicArg::BufferOffset {
                                slot: 6,
                                allocation_id: 3,
                                byte_offset: 0,
                            },
                            SymbolicArg::BufferOffset {
                                slot: 7,
                                allocation_id: 4,
                                byte_offset: 0,
                            },
                            SymbolicArg::BufferOffset {
                                slot: 8,
                                allocation_id: 6,
                                byte_offset: 0,
                            },
                        ],
                    },
                ],
            },
        ],
    };
    let prog_bytes = sym_bundle.to_bytes().unwrap();

    let prefill_graph = GraphContract {
        name: "terminal_prefill_4".to_string(),
        kind: ProgramKind::TerminalPrefill as i32,
        batch_capacity: 1,
        token_capacity: 4,
        prefill_capacity: 4,
        packed_token_capacity: 4,
        state_rows_per_request: 1,
        inputs: vec![
            ValueBinding {
                source: ValueSource::FrameIndex as i32,
                indexing: InputIndexing::Scalar as i32,
                allocation_id: 1,
                ..ValueBinding::default()
            },
            ValueBinding {
                source: ValueSource::SubmissionSequence as i32,
                indexing: InputIndexing::Scalar as i32,
                allocation_id: 2,
                ..ValueBinding::default()
            },
            ValueBinding {
                source: ValueSource::RequestSlot as i32,
                indexing: InputIndexing::SubmissionRow as i32,
                allocation_id: 3,
                ..ValueBinding::default()
            },
            ValueBinding {
                source: ValueSource::RequestGeneration as i32,
                indexing: InputIndexing::SubmissionRow as i32,
                allocation_id: 4,
                ..ValueBinding::default()
            },
        ],
        ..GraphContract::default()
    };

    let mut decode_inputs = vec![
        ValueBinding {
            source: ValueSource::FrameIndex as i32,
            indexing: InputIndexing::Scalar as i32,
            allocation_id: 1,
            ..ValueBinding::default()
        },
        ValueBinding {
            source: ValueSource::SubmissionSequence as i32,
            indexing: InputIndexing::Scalar as i32,
            allocation_id: 2,
            ..ValueBinding::default()
        },
        ValueBinding {
            source: ValueSource::RequestSlot as i32,
            indexing: InputIndexing::SubmissionRow as i32,
            allocation_id: 3,
            ..ValueBinding::default()
        },
        ValueBinding {
            source: ValueSource::RequestGeneration as i32,
            indexing: InputIndexing::SubmissionRow as i32,
            allocation_id: 4,
            ..ValueBinding::default()
        },
        ValueBinding {
            source: ValueSource::PendingToken as i32,
            indexing: InputIndexing::SubmissionRow as i32,
            allocation_id: 5,
            ..ValueBinding::default()
        },
    ];
    for t in 0..NUM_TABLES {
        decode_inputs.push(ValueBinding {
            source: ValueSource::EmbeddingRows as i32,
            indexing: InputIndexing::PackedToken as i32,
            allocation_id: 10 + t as u32,
            embedding_table_id: t as u32,
            ..ValueBinding::default()
        });
    }
    let decode_graph = GraphContract {
        name: "decode_b1_4t".to_string(),
        kind: ProgramKind::Decode as i32,
        batch_capacity: 1,
        token_capacity: 1,
        packed_token_capacity: 1,
        state_rows_per_request: 1,
        inputs: decode_inputs,
        embedding_tables: (0..NUM_TABLES as u32).collect(),
        ..GraphContract::default()
    };

    let serving = base_wave6_serving_contract(
        "superalloy-test/wave6-small-decode-4t",
        "wave6-small-decode-4t-v1",
        None,
        table_descs,
        vec![prefill_graph, decode_graph],
    );

    let mut allocs = base_wave6_allocations();
    for t in 0..NUM_TABLES {
        allocs.push(make_retained_alloc(
            10 + t as u32,
            &format!("emb.table{t}"),
            ROW_BYTES as u64,
        ));
    }

    let authorized = sign_and_write_test_ingot(
        &dir,
        "wave6_small_decode_4t.safetensors",
        "wave6-small-decode-4t-v1",
        "https://example.invalid/superalloy-test/wave6-small-decode-4t",
        0x94,
        0x73,
        serving,
        allocs,
        &archive_bytes,
        &prog_bytes,
    );
    let load_cfg = wave6_disk_load_config(&dir, 4 * 64 * (ROW_BYTES as u64 + 64));

    // 1. Direct executor check: small 4-row disk-backed Decode step using
    //    `gather_multi_into_with_ready_hook` signals BEFORE RowCache::put, populates RowCache,
    //    and hits RowCache with 0 extra disk reads on step 2!
    {
        let model = NativeModel::load(&authorized, load_cfg.clone()).unwrap();
        assert_eq!(
            model.programs()[1].embedding_pipeline_stages,
            vec![
                EmbeddingTableStage {
                    table_id: 0,
                    first_use_op: 1,
                },
                EmbeddingTableStage {
                    table_id: 1,
                    first_use_op: 2,
                },
                EmbeddingTableStage {
                    table_id: 2,
                    first_use_op: 3,
                },
                EmbeddingTableStage {
                    table_id: 3,
                    first_use_op: 4,
                },
            ]
        );
        let mut exec =
            ProgramExecutor::new(model, PoisonState::new(), std::sync::Arc::new(AtomicU64::new(0)))
                .unwrap();

        let slot_bytes = [1i32, 0i32]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>();
        let gen_bytes = [1i64, 0i64]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>();
        let tok_bytes = [65i32, 0i32]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>();

        // Step 1 (cold RowCache): verify `signal_next()` fires BEFORE `RowCache::insert`!
        exec.stage_input_write(3, 0, &slot_bytes).unwrap();
        exec.stage_input_write(4, 0, &gen_bytes).unwrap();
        exec.stage_input_write(5, 0, &tok_bytes).unwrap();
        let row_id = [65u64];
        let mut saw_uncached_at_signal = 0usize;
        exec.submit_with_pipelined_embeddings(
            1,
            PipeliningContext::default(),
            &[1, 2, 3, 4],
            |m, guard| {
                for t in 0..NUM_TABLES {
                    let span = [(10 + t as u32, 0u64, ROW_BYTES)];
                    m.with_embedding_store_and_disjoint_alloc_slices_mut(&span, |store, slices| {
                        let mut reqs = [MultiTableGatherRequest {
                            table_id: t as u32,
                            row_ids: &row_id,
                            is_scales: false,
                            dst: slices[0],
                        }];
                        store.gather_multi_into_with_ready_hook(&mut reqs, || {
                            let mut rc = store.row_cache(t as u32).unwrap();
                            let mut probe = [0u8; ROW_BYTES];
                            assert!(
                                !rc.get(t as u32, 65, &mut probe),
                                "table {t} row 65 must not be in RowCache until AFTER signal_next"
                            );
                            saw_uncached_at_signal += 1;
                            guard.signal_next()
                        })
                    })?;
                }
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(saw_uncached_at_signal, NUM_TABLES);
        assert_eq!(exec.pipelined_embed_signaled_value(), 4);
        let _ = exec.wait_next_completion(5_000).unwrap().expect("step 1");
        let cs1 = u32::from_le_bytes(
            exec.model()
                .read_allocation_bytes(8, 0, 4)
                .unwrap()
                .try_into()
                .unwrap(),
        );
        let reads_after_step1 = exec.model().embedding_store().unwrap().disk_reads();
        assert_eq!(reads_after_step1, 4);

        // Step 2 (warm RowCache): poison UMA buffers, gather same row 65 -> 0 disk reads, same checksum!
        for t in 0..NUM_TABLES {
            exec.model_mut()
                .write_allocation_bytes(10 + t as u32, 0, &[0xDD; ROW_BYTES])
                .unwrap();
        }
        exec.stage_input_write(3, 0, &slot_bytes).unwrap();
        exec.stage_input_write(4, 0, &gen_bytes).unwrap();
        exec.stage_input_write(5, 0, &tok_bytes).unwrap();
        exec.submit_with_pipelined_embeddings(
            1,
            PipeliningContext::default(),
            &[1, 2, 3, 4],
            |m, guard| {
                for t in 0..NUM_TABLES {
                    let span = [(10 + t as u32, 0u64, ROW_BYTES)];
                    m.with_embedding_store_and_disjoint_alloc_slices_mut(&span, |store, slices| {
                        let mut reqs = [MultiTableGatherRequest {
                            table_id: t as u32,
                            row_ids: &row_id,
                            is_scales: false,
                            dst: slices[0],
                        }];
                        store.gather_multi_into_with_ready_hook(&mut reqs, || guard.signal_next())
                    })?;
                }
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(exec.pipelined_embed_signaled_value(), 8);
        let _ = exec.wait_next_completion(5_000).unwrap().expect("step 2");
        assert_eq!(
            exec.model().embedding_store().unwrap().disk_reads(),
            reads_after_step1,
            "warm deferred RowCache must serve step 2 with 0 disk reads"
        );
        let cs2 = u32::from_le_bytes(
            exec.model()
                .read_allocation_bytes(8, 0, 4)
                .unwrap()
                .try_into()
                .unwrap(),
        );
        assert_eq!(cs2, cs1);
        assert!(exec.shutdown_drain(Duration::from_secs(5)));
    }

    // 2. Full EngineHandle E2E: TerminalPrefill ('A') + 3 disk-backed small Decode steps ('B','C','D')!
    let out = run_wave6_engine_prompt(&authorized, load_cfg, 4, "small disk-backed decode E2E")
        .await;
    assert_eq!(out, "ABCD");
}

/// Wave-6 Real Metal 4 E2E Test (c) + (d):
/// - Verifies recipe-free auto-discovery of `fused_draft_ready_op` + `fused_draft_tokens_binding`
///   on a single-program `ProgramKind::Speculative` graph (`B = 2, verify_tokens = 4, draft_k = 3`)
///   with NO paired `__draft` auxiliary program.
/// - Verifies bidirectional `MTLSharedEvent` mailbox E2E on real Metal 4 GPU:
///   Segment 0 writes `B=2 x K=3` `draft_tokens` -> signals `draft_done_event` ->
///   Segment 1 (Layer 0) runs IMMEDIATELY on GPU with ZERO wait ->
///   CPU waits on `draft_done_event`, reads `draft_tokens` from UMA, gathers Table 0 & Table 1
///   directly into UMA with deferred `RowCache::put`, signals `embed_ready` 1 & 2 ->
///   Segment 2 & 3 verify exact bit-for-bit gathered rows across all `B=2 x 4 = 8` tokens!
/// - Verifies RAII `EventStageGuard` unblocks GPU cleanly on injected CPU failure (zero deadlock).
/// - Verifies full `EngineHandle` E2E running `TerminalPrefill` -> fused `Speculative` automatically!
#[tokio::test]
async fn e2e_metal4_wave6_fused_single_cb_draft_verify_mailbox_and_b2_engine() {
    use superalloy_forge::ple_store::MultiTableGatherRequest;
    use superalloy_forge::EmbeddingTableStage;
    use wave6_test_helpers::*;

    const TABLE_ROWS: usize = 256;
    const ROW_BYTES: usize = 256; // 64 u32 words
    const BATCH_CAP: usize = 2;
    const DRAFT_K: usize = 3;
    const VERIFY_W: usize = DRAFT_K + 1; // 4
    const TOTAL_TOKS: usize = BATCH_CAP * VERIFY_W; // 8
    const TABLE_BUF_BYTES: usize = TOTAL_TOKS * ROW_BYTES;
    const DRAFT_BYTE_OFFSET: u64 = 16;

    let dir = temp_dir("wave6_fused_mailbox");
    let _cleanup = TempCleanup(dir.clone());

    let msl = r#"
#include <metal_stdlib>
using namespace metal;

kernel void prefill_emit_anchor(
    device const int* frame_index_buf [[buffer(0)]],
    device const long* submission_seq_buf [[buffer(1)]],
    device const int* request_slots [[buffer(2)]],
    device const long* request_gens [[buffer(3)]],
    device long* completion_records [[buffer(4)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid != 0u) return;
    const uint C = 2u;
    const uint T = 8u;
    const uint STRIDE = 16u + T;
    int frame = frame_index_buf[0] & 1;
    long seq = submission_seq_buf[0];
    for (uint lane = 0u; lane < C; ++lane) {
        uint base = (uint(frame) * C + lane) * STRIDE;
        for (uint i = 0u; i < STRIDE; ++i) completion_records[base + i] = 0;
        if (request_slots[lane] <= 0) {
            completion_records[base + 12] = -1;
            completion_records[base + 13] = -1;
            continue;
        }
        long tok = long('A');
        completion_records[base + 0] = request_gens[lane];
        completion_records[base + 1] = seq;
        completion_records[base + 2] = 4;
        completion_records[base + 3] = 1;
        completion_records[base + 4] = tok;
        completion_records[base + 5] = 1; // Running
        completion_records[base + 8] = 1;
        completion_records[base + 12] = -1;
        completion_records[base + 13] = -1;
        completion_records[base + 15] = 1;
        completion_records[base + 16] = tok;
        for (uint k = 1u; k < T; ++k) completion_records[base + 16u + k] = -1;
    }
}

// Segment 0: GPU drafts B=2 x K=3 tokens into UMA mailbox at byte_offset = 16 (4 int32s).
kernel void fused_draft_write(
    device int* draft_mailbox [[buffer(0)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid != 0u) return;
    // Offset by 4 int32s (16 bytes) matching ValueBinding::byte_offset = 16.
    draft_mailbox[4] = 41;
    draft_mailbox[5] = 42;
    draft_mailbox[6] = 43;
    draft_mailbox[7] = 51;
    draft_mailbox[8] = 52;
    draft_mailbox[9] = 53;
}

// Segment 1: Layer 0 runs IMMEDIATELY on GPU with ZERO wait after Segment 0!
kernel void fused_layer0_seed(
    device uint* accum [[buffer(0)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid == 0u) {
        accum[0] = 0x13579BDFu;
    }
}

// Segment 2: Table 0 verify kernel consumes 8 tokens * 64 u32 words = 512 u32 words.
kernel void fused_verify_t0(
    device const uint* emb_words [[buffer(0)]],
    device uint* accum [[buffer(1)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid != 0u) return;
    uint h = accum[0];
    for (uint j = 0u; j < 512u; ++j) {
        h = ((h << 5u) | (h >> 27u)) ^ emb_words[j];
        h = h * 2654435761u + 0x9e3779b9u;
    }
    accum[0] = h;
}

// Segment 3: Table 1 verify kernel consumes 512 u32 words, writes checksum & ABI 6 completions.
kernel void fused_verify_t1_and_complete(
    device const uint* emb_words [[buffer(0)]],
    device uint* accum [[buffer(1)]],
    device uint* out_checksum [[buffer(2)]],
    device const int* frame_index_buf [[buffer(3)]],
    device const long* submission_seq_buf [[buffer(4)]],
    device const int* request_slots [[buffer(5)]],
    device const long* request_gens [[buffer(6)]],
    device long* completion_records [[buffer(7)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid != 0u) return;
    uint h = accum[0];
    for (uint j = 0u; j < 512u; ++j) {
        h = ((h << 5u) | (h >> 27u)) ^ emb_words[j];
        h = h * 2654435761u + 0x9e3779b9u;
    }
    accum[0] = h;
    out_checksum[0] = h;

    const uint C = 2u;
    const uint T = 8u;
    const uint STRIDE = 16u + T;
    int frame = frame_index_buf[0] & 1;
    long seq = submission_seq_buf[0];
    for (uint lane = 0u; lane < C; ++lane) {
        uint base = (uint(frame) * C + lane) * STRIDE;
        for (uint i = 0u; i < STRIDE; ++i) completion_records[base + i] = 0;
        if (request_slots[lane] <= 0) {
            completion_records[base + 12] = -1;
            completion_records[base + 13] = -1;
            continue;
        }
        completion_records[base + 0] = request_gens[lane];
        completion_records[base + 1] = seq;
        completion_records[base + 2] = 0;
        completion_records[base + 3] = 4;
        completion_records[base + 4] = long('E');
        completion_records[base + 5] = 2; // StoppedEos
        completion_records[base + 8] = 4; // emitted_count
        completion_records[base + 9] = 3; // offered_drafts
        completion_records[base + 10] = 3; // accepted_drafts
        completion_records[base + 12] = -1;
        completion_records[base + 13] = -1;
        completion_records[base + 15] = 4; // verification_width
        completion_records[base + 16] = long('B');
        completion_records[base + 17] = long('C');
        completion_records[base + 18] = long('D');
        completion_records[base + 19] = long('E');
        for (uint k = 4u; k < T; ++k) completion_records[base + 16u + k] = -1;
    }
}
"#;

    let archive_bytes = compile_test_mtl4_archive(
        &dir,
        "fused_mailbox.mtl4archive",
        msl,
        &[
            "prefill_emit_anchor",
            "fused_draft_write",
            "fused_layer0_seed",
            "fused_verify_t0",
            "fused_verify_t1_and_complete",
        ],
    );

    // Write 2 distinct `.ple` tables.
    let mut table_data_all: Vec<Vec<u8>> = Vec::with_capacity(2);
    let mut table_descs = Vec::with_capacity(2);
    for t in 0..2u32 {
        let (desc, data) = write_test_ple_table(&dir, t, "fused_emb", TABLE_ROWS, ROW_BYTES, 12);
        table_descs.push(desc);
        table_data_all.push(data);
    }

    let sym_bundle = SerializedProgramBundle {
        version: PROGRAM_BUNDLE_VERSION,
        pipelines: vec![
            PipelineSpec {
                fn_name: "prefill_emit_anchor".to_string(),
                archive_label: "prefill_emit_anchor".to_string(),
                req_threads_x: 0,
                support_icb: false,
            },
            PipelineSpec {
                fn_name: "fused_draft_write".to_string(),
                archive_label: "fused_draft_write".to_string(),
                req_threads_x: 0,
                support_icb: false,
            },
            PipelineSpec {
                fn_name: "fused_layer0_seed".to_string(),
                archive_label: "fused_layer0_seed".to_string(),
                req_threads_x: 0,
                support_icb: false,
            },
            PipelineSpec {
                fn_name: "fused_verify_t0".to_string(),
                archive_label: "fused_verify_t0".to_string(),
                req_threads_x: 0,
                support_icb: false,
            },
            PipelineSpec {
                fn_name: "fused_verify_t1_and_complete".to_string(),
                archive_label: "fused_verify_t1_and_complete".to_string(),
                req_threads_x: 0,
                support_icb: false,
            },
        ],
        programs: vec![
            SerializedProgram {
                name: "terminal_prefill_4".to_string(),
                ops: vec![SymbolicOp::ComputeDispatch {
                    pipeline_idx: 0,
                    grid: [1, 1, 1],
                    tg: [1, 1, 1],
                    tg_mem_bytes: 0,
                    barrier_before: 0,
                    bindings: vec![
                        SymbolicArg::BufferOffset {
                            slot: 0,
                            allocation_id: 1,
                            byte_offset: 0,
                        },
                        SymbolicArg::BufferOffset {
                            slot: 1,
                            allocation_id: 2,
                            byte_offset: 0,
                        },
                        SymbolicArg::BufferOffset {
                            slot: 2,
                            allocation_id: 3,
                            byte_offset: 0,
                        },
                        SymbolicArg::BufferOffset {
                            slot: 3,
                            allocation_id: 4,
                            byte_offset: 0,
                        },
                        SymbolicArg::BufferOffset {
                            slot: 4,
                            allocation_id: 6,
                            byte_offset: 0,
                        },
                    ],
                }],
            },
            SerializedProgram {
                name: "spec_fused_b2_d3".to_string(),
                ops: vec![
                    // op 0: Segment 0 Draft writes DraftTokens alloc 9 -> fused_draft_ready_op = 1!
                    SymbolicOp::ComputeDispatch {
                        pipeline_idx: 1,
                        grid: [1, 1, 1],
                        tg: [1, 1, 1],
                        tg_mem_bytes: 0,
                        barrier_before: 0,
                        bindings: vec![SymbolicArg::BufferOffset {
                            slot: 0,
                            allocation_id: 9,
                            byte_offset: 0,
                        }],
                    },
                    // op 1: Segment 1 Layer 0 runs IMMEDIATELY with zero wait!
                    SymbolicOp::ComputeDispatch {
                        pipeline_idx: 2,
                        grid: [1, 1, 1],
                        tg: [1, 1, 1],
                        tg_mem_bytes: 0,
                        barrier_before: 1,
                        bindings: vec![SymbolicArg::BufferOffset {
                            slot: 0,
                            allocation_id: 7,
                            byte_offset: 0,
                        }],
                    },
                    // op 2: Segment 2 Table 0 first use (waits on embed_ready 1)
                    SymbolicOp::ComputeDispatch {
                        pipeline_idx: 3,
                        grid: [1, 1, 1],
                        tg: [1, 1, 1],
                        tg_mem_bytes: 0,
                        barrier_before: 1,
                        bindings: vec![
                            SymbolicArg::BufferOffset {
                                slot: 0,
                                allocation_id: 10,
                                byte_offset: 0,
                            },
                            SymbolicArg::BufferOffset {
                                slot: 1,
                                allocation_id: 7,
                                byte_offset: 0,
                            },
                        ],
                    },
                    // op 3: Segment 3 Table 1 first use + complete (waits on embed_ready 2)
                    SymbolicOp::ComputeDispatch {
                        pipeline_idx: 4,
                        grid: [1, 1, 1],
                        tg: [1, 1, 1],
                        tg_mem_bytes: 0,
                        barrier_before: 1,
                        bindings: vec![
                            SymbolicArg::BufferOffset {
                                slot: 0,
                                allocation_id: 11,
                                byte_offset: 0,
                            },
                            SymbolicArg::BufferOffset {
                                slot: 1,
                                allocation_id: 7,
                                byte_offset: 0,
                            },
                            SymbolicArg::BufferOffset {
                                slot: 2,
                                allocation_id: 8,
                                byte_offset: 0,
                            },
                            SymbolicArg::BufferOffset {
                                slot: 3,
                                allocation_id: 1,
                                byte_offset: 0,
                            },
                            SymbolicArg::BufferOffset {
                                slot: 4,
                                allocation_id: 2,
                                byte_offset: 0,
                            },
                            SymbolicArg::BufferOffset {
                                slot: 5,
                                allocation_id: 3,
                                byte_offset: 0,
                            },
                            SymbolicArg::BufferOffset {
                                slot: 6,
                                allocation_id: 4,
                                byte_offset: 0,
                            },
                            SymbolicArg::BufferOffset {
                                slot: 7,
                                allocation_id: 6,
                                byte_offset: 0,
                            },
                        ],
                    },
                ],
            },
        ],
    };
    let prog_bytes = sym_bundle.to_bytes().unwrap();

    let prefill_graph = GraphContract {
        name: "terminal_prefill_4".to_string(),
        kind: ProgramKind::TerminalPrefill as i32,
        batch_capacity: 1,
        token_capacity: 4,
        prefill_capacity: 4,
        packed_token_capacity: 4,
        state_rows_per_request: 1,
        inputs: vec![
            ValueBinding {
                source: ValueSource::FrameIndex as i32,
                indexing: InputIndexing::Scalar as i32,
                allocation_id: 1,
                ..ValueBinding::default()
            },
            ValueBinding {
                source: ValueSource::SubmissionSequence as i32,
                indexing: InputIndexing::Scalar as i32,
                allocation_id: 2,
                ..ValueBinding::default()
            },
            ValueBinding {
                source: ValueSource::RequestSlot as i32,
                indexing: InputIndexing::SubmissionRow as i32,
                allocation_id: 3,
                ..ValueBinding::default()
            },
            ValueBinding {
                source: ValueSource::RequestGeneration as i32,
                indexing: InputIndexing::SubmissionRow as i32,
                allocation_id: 4,
                ..ValueBinding::default()
            },
        ],
        ..GraphContract::default()
    };

    let spec_graph = GraphContract {
        name: "spec_fused_b2_d3".to_string(),
        kind: ProgramKind::Speculative as i32,
        batch_capacity: BATCH_CAP as u64,
        token_capacity: VERIFY_W as u64,
        draft_tokens: Some(DRAFT_K as u32),
        verify_tokens: Some(VERIFY_W as u32),
        packed_token_capacity: (BATCH_CAP * VERIFY_W) as u64,
        state_rows_per_request: 1,
        inputs: vec![
            ValueBinding {
                source: ValueSource::FrameIndex as i32,
                indexing: InputIndexing::Scalar as i32,
                allocation_id: 1,
                ..ValueBinding::default()
            },
            ValueBinding {
                source: ValueSource::SubmissionSequence as i32,
                indexing: InputIndexing::Scalar as i32,
                allocation_id: 2,
                ..ValueBinding::default()
            },
            ValueBinding {
                source: ValueSource::RequestSlot as i32,
                indexing: InputIndexing::SubmissionRow as i32,
                allocation_id: 3,
                ..ValueBinding::default()
            },
            ValueBinding {
                source: ValueSource::RequestGeneration as i32,
                indexing: InputIndexing::SubmissionRow as i32,
                allocation_id: 4,
                ..ValueBinding::default()
            },
            ValueBinding {
                source: ValueSource::PendingToken as i32,
                indexing: InputIndexing::SubmissionRow as i32,
                allocation_id: 5,
                ..ValueBinding::default()
            },
            ValueBinding {
                source: ValueSource::DraftTokens as i32,
                indexing: InputIndexing::SubmissionRow as i32,
                allocation_id: 9,
                byte_offset: DRAFT_BYTE_OFFSET,
                ..ValueBinding::default()
            },
            ValueBinding {
                source: ValueSource::EmbeddingRows as i32,
                indexing: InputIndexing::PackedToken as i32,
                allocation_id: 10,
                embedding_table_id: 0,
                ..ValueBinding::default()
            },
            ValueBinding {
                source: ValueSource::EmbeddingRows as i32,
                indexing: InputIndexing::PackedToken as i32,
                allocation_id: 11,
                embedding_table_id: 1,
                ..ValueBinding::default()
            },
        ],
        embedding_tables: vec![0, 1],
        ..GraphContract::default()
    };

    let serving = base_wave6_serving_contract(
        "superalloy-test/wave6-fused-mailbox",
        "wave6-fused-mailbox-v1",
        Some(SpeculativeContract {
            method: "mtp".to_string(),
            draft_tokens: DRAFT_K as u32,
            ..SpeculativeContract::default()
        }),
        table_descs,
        vec![prefill_graph, spec_graph],
    );

    let mut allocs = base_wave6_allocations();
    allocs.push(make_retained_alloc(9, "abi.draft_tokens", 256));
    allocs.push(make_retained_alloc(10, "emb.table0", TABLE_BUF_BYTES as u64));
    allocs.push(make_retained_alloc(11, "emb.table1", TABLE_BUF_BYTES as u64));

    let authorized = sign_and_write_test_ingot(
        &dir,
        "wave6_fused_mailbox.safetensors",
        "wave6-fused-mailbox-v1",
        "https://example.invalid/superalloy-test/wave6-fused-mailbox",
        0x95,
        0x75,
        serving,
        allocs,
        &archive_bytes,
        &prog_bytes,
    );
    let load_cfg = wave6_disk_load_config(&dir, 2 * 64 * (ROW_BYTES as u64 + 64));

    // Expected CPU checksum for B=2 lanes:
    // lane 0 tokens = [65, 41, 42, 43], lane 1 tokens = [75, 51, 52, 53].
    let expected_row_ids: [u64; TOTAL_TOKS] = [65, 41, 42, 43, 75, 51, 52, 53];
    let mut expected_checksum: u32 = 0x1357_9BDF;
    for t in 0..2usize {
        for &rid in &expected_row_ids {
            let base = (rid as usize) * ROW_BYTES;
            for w in 0..(ROW_BYTES / 4) {
                let word = u32::from_le_bytes(
                    table_data_all[t][base + w * 4..base + w * 4 + 4]
                        .try_into()
                        .unwrap(),
                );
                expected_checksum = expected_checksum.rotate_left(5) ^ word;
                expected_checksum = expected_checksum
                    .wrapping_mul(2654435761u32)
                    .wrapping_add(0x9e3779b9u32);
            }
        }
    }

    // 1. Direct executor E2E: auto-discovery + fused single-CB bidirectional MTLSharedEvent mailbox!
    {
        let model = NativeModel::load(&authorized, load_cfg.clone()).unwrap();
        assert_eq!(model.speculative_draft_program(1), None);
        assert_eq!(
            model.programs()[1].embedding_pipeline_stages,
            vec![
                EmbeddingTableStage {
                    table_id: 0,
                    first_use_op: 2,
                },
                EmbeddingTableStage {
                    table_id: 1,
                    first_use_op: 3,
                },
            ]
        );
        assert_eq!(model.programs()[1].fused_draft_ready_op, Some(1));
        assert_eq!(
            model.programs()[1].fused_draft_tokens_binding,
            Some((9, DRAFT_BYTE_OFFSET))
        );

        let mut exec =
            ProgramExecutor::new(model, PoisonState::new(), std::sync::Arc::new(AtomicU64::new(0)))
                .unwrap();

        // Poison mailbox, embedding buffers, accum, and checksum with 0xDD so any stale read fails!
        exec.model_mut()
            .write_allocation_bytes(9, 0, &[0xDD; 256])
            .unwrap();
        exec.model_mut()
            .write_allocation_bytes(10, 0, &[0xDD; TABLE_BUF_BYTES])
            .unwrap();
        exec.model_mut()
            .write_allocation_bytes(11, 0, &[0xDD; TABLE_BUF_BYTES])
            .unwrap();
        exec.model_mut()
            .write_allocation_bytes(7, 0, &[0xDD; 4])
            .unwrap();
        exec.model_mut()
            .write_allocation_bytes(8, 0, &[0xDD; 4])
            .unwrap();

        let slot_bytes = [1i32, 2i32]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>();
        let gen_bytes = [10i64, 20i64]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>();
        let pending_bytes = [65i32, 75i32]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>();
        exec.stage_input_write(3, 0, &slot_bytes).unwrap();
        exec.stage_input_write(4, 0, &gen_bytes).unwrap();
        exec.stage_input_write(5, 0, &pending_bytes).unwrap();

        let mut read_drafts = [0i32; BATCH_CAP * DRAFT_K];
        // 1a. Collapsed 1-stage fused Draft<->Verify (stage_split_ops = &[2]):
        //     Segment 0 [0..1) writes DraftTokens & signals draft_done_event = 1,
        //     Segment 1 [1..2) runs Layer 0 IMMEDIATELY (zero wait!),
        //     CPU gathers BOTH tables together in 1 parallel GatherWorkerPool batch and signals
        //     ONE single embed_ready = 1 BEFORE deferred RowCache::put,
        //     Segment 2 [2..4) runs Table 0 + Table 1 + commit in ONE uninterrupted CB!
        let fused_1stage_fence = exec
            .submit_with_fused_draft_and_pipelined_embeddings(
                1,
                PipeliningContext::default(),
                1,
                &[2],
                |m, draft_ev, draft_seq, guard| {
                    draft_ev.wait(draft_seq, 5_000)?;
                    std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);

                    let mut raw = [0u8; BATCH_CAP * DRAFT_K * 4];
                    m.read_allocation_into(9, DRAFT_BYTE_OFFSET, &mut raw)?;
                    for (dst, chunk) in read_drafts.iter_mut().zip(raw.chunks_exact(4)) {
                        *dst = i32::from_le_bytes(chunk.try_into().unwrap());
                    }

                    let row_ids = [
                        65u64,
                        read_drafts[0] as u64,
                        read_drafts[1] as u64,
                        read_drafts[2] as u64,
                        75u64,
                        read_drafts[3] as u64,
                        read_drafts[4] as u64,
                        read_drafts[5] as u64,
                    ];
                    let both_spans = [
                        (10u32, 0u64, TABLE_BUF_BYTES),
                        (11u32, 0u64, TABLE_BUF_BYTES),
                    ];
                    m.with_embedding_store_and_disjoint_alloc_slices_mut(
                        &both_spans,
                        |store, slices| {
                            let [dst0, dst1] = slices else {
                                unreachable!("2 disjoint slices");
                            };
                            let mut reqs = [
                                MultiTableGatherRequest {
                                    table_id: 0,
                                    row_ids: &row_ids,
                                    is_scales: false,
                                    dst: dst0,
                                },
                                MultiTableGatherRequest {
                                    table_id: 1,
                                    row_ids: &row_ids,
                                    is_scales: false,
                                    dst: dst1,
                                },
                            ];
                            store.gather_multi_into_with_ready_hook(&mut reqs, || {
                                guard.signal_next()
                            })
                        },
                    )
                },
            )
            .expect("collapsed 1-stage fused draft+verify submit");

        assert_eq!(read_drafts, [41, 42, 43, 51, 52, 53]);
        assert_eq!(exec.draft_done_signaled_value(), 1);
        assert_eq!(exec.pipelined_embed_signaled_value(), 1);
        let frame_1stage = exec
            .wait_next_completion(5_000)
            .unwrap()
            .expect("1-stage fused frame");
        assert_eq!(frame_1stage.fence, fused_1stage_fence);
        assert_eq!(frame_1stage.records[0].tokens, vec![66, 67, 68, 69]);
        assert_eq!(frame_1stage.records[1].tokens, vec![66, 67, 68, 69]);
        let gpu_checksum_1stage = u32::from_le_bytes(
            exec.model()
                .read_allocation_bytes(8, 0, 4)
                .unwrap()
                .try_into()
                .unwrap(),
        );
        assert_eq!(
            gpu_checksum_1stage, expected_checksum,
            "1-stage collapsed fused Draft<->Verify GPU checksum MUST match CPU bit-for-bit"
        );

        // 1b. Multi-stage (N=2) fused Draft<->Verify (stage_split_ops = &[2, 3]) also works cleanly!
        exec.model_mut()
            .write_allocation_bytes(10, 0, &[0xDD; TABLE_BUF_BYTES])
            .unwrap();
        exec.model_mut()
            .write_allocation_bytes(11, 0, &[0xDD; TABLE_BUF_BYTES])
            .unwrap();
        exec.model_mut()
            .write_allocation_bytes(8, 0, &[0xDD; 4])
            .unwrap();
        exec.stage_input_write(3, 0, &slot_bytes).unwrap();
        exec.stage_input_write(4, 0, &gen_bytes).unwrap();
        exec.stage_input_write(5, 0, &pending_bytes).unwrap();
        let fused_fence = exec
            .submit_with_fused_draft_and_pipelined_embeddings(
                1,
                PipeliningContext::default(),
                1,
                &[2, 3],
                |m, draft_ev, draft_seq, guard| {
                    // Wait for GPU Segment 0 Draft to signal `draft_done_event`!
                    draft_ev.wait(draft_seq, 5_000)?;
                    std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);

                    let mut raw = [0u8; BATCH_CAP * DRAFT_K * 4];
                    m.read_allocation_into(9, DRAFT_BYTE_OFFSET, &mut raw)?;
                    for (dst, chunk) in read_drafts.iter_mut().zip(raw.chunks_exact(4)) {
                        *dst = i32::from_le_bytes(chunk.try_into().unwrap());
                    }

                    // Build B=2 x 4 row IDs from anchor + GPU-written draft_tokens!
                    let row_ids = [
                        65u64,
                        read_drafts[0] as u64,
                        read_drafts[1] as u64,
                        read_drafts[2] as u64,
                        75u64,
                        read_drafts[3] as u64,
                        read_drafts[4] as u64,
                        read_drafts[5] as u64,
                    ];
                    for t in 0..2usize {
                        let span = [(10 + t as u32, 0u64, TABLE_BUF_BYTES)];
                        m.with_embedding_store_and_disjoint_alloc_slices_mut(
                            &span,
                            |store, slices| {
                                let mut reqs = [MultiTableGatherRequest {
                                    table_id: t as u32,
                                    row_ids: &row_ids,
                                    is_scales: false,
                                    dst: slices[0],
                                }];
                                store.gather_multi_into_with_ready_hook(&mut reqs, || {
                                    guard.signal_next()
                                })
                            },
                        )?;
                    }
                    Ok(())
                },
            )
            .expect("fused draft+verify submit");

        assert_eq!(read_drafts, [41, 42, 43, 51, 52, 53]);
        assert_eq!(exec.draft_done_signaled_value(), 2);
        assert_eq!(exec.pipelined_embed_signaled_value(), 3);
        let frame = exec
            .wait_next_completion(5_000)
            .unwrap()
            .expect("fused frame");
        assert_eq!(frame.fence, fused_fence);
        assert_eq!(frame.records[0].tokens, vec![66, 67, 68, 69]);
        assert_eq!(frame.records[1].tokens, vec![66, 67, 68, 69]);
        let gpu_checksum = u32::from_le_bytes(
            exec.model()
                .read_allocation_bytes(8, 0, 4)
                .unwrap()
                .try_into()
                .unwrap(),
        );
        assert_eq!(
            gpu_checksum, expected_checksum,
            "fused single-CB Draft<->Verify GPU checksum MUST match CPU bit-for-bit"
        );

        // Verify RAII EventStageGuard prevents Metal queue deadlock on 1-stage fused CPU error!
        exec.stage_input_write(3, 0, &slot_bytes).unwrap();
        exec.stage_input_write(4, 0, &gen_bytes).unwrap();
        exec.stage_input_write(5, 0, &pending_bytes).unwrap();
        let err_t0 = std::time::Instant::now();
        let err = exec
            .submit_with_fused_draft_and_pipelined_embeddings(
                1,
                PipeliningContext::default(),
                1,
                &[2],
                |_m, draft_ev, draft_seq, _guard| {
                    draft_ev.wait(draft_seq, 5_000)?;
                    Err(superalloy_forge::ForgeError::Io(std::io::Error::other(
                        "injected fused stage-0 error",
                    )))
                },
            )
            .expect_err("injected error must propagate");
        assert!(err.to_string().contains("injected fused stage-0 error"));
        assert!(err_t0.elapsed() < Duration::from_secs(2));
        assert_eq!(exec.draft_done_signaled_value(), 3);
        assert_eq!(exec.pipelined_embed_signaled_value(), 4);
        assert!(exec.is_poisoned());
        assert!(exec.shutdown_drain(Duration::from_secs(5)));
    }

    // 2. Full EngineHandle E2E: runtime automatically drives TerminalPrefill ('A') ->
    //    fused single-CB Draft<->Verify ('B','C','D','E') with zero poison!
    let out = run_wave6_engine_prompt(
        &authorized,
        load_cfg,
        5,
        "fused Draft<->Verify EngineHandle E2E",
    )
    .await;
    assert_eq!(out, "ABCDE");
}

#[test]
fn e2e_metal4_two_rank_symbolic_collective_and_completion_digest() {
    use std::sync::Arc;
    use superalloy_forge::{
        compute_completion_digest, CollectiveOpDtype, CollectiveOpKind, CompletionRecord,
        CompletionStatus,
    };
    use superalloy_lattice::{MockRdma, UcCollectiveTransport, UcLink};

    // 1. Verify compute_completion_digest determinism and 1-bit divergence detection.
    let base_rec = CompletionRecord {
        lane: 0,
        generation: 1,
        submission_sequence: 7,
        consumed_tokens: 16,
        generated_tokens: 3,
        token_id: 42,
        status: CompletionStatus::Running,
        error_code: 0,
        emitted_count: 1,
        offered_drafts: 0,
        accepted_drafts: 0,
        copy_offered_mask: 0,
        draft_cache_consumed: -1,
        verification_width: 1,
        tokens: vec![42],
    };
    let d0 = compute_completion_digest(7, std::slice::from_ref(&base_rec));
    let d1 = compute_completion_digest(7, std::slice::from_ref(&base_rec));
    assert_eq!(d0, d1);
    let mut diverged = base_rec.clone();
    diverged.tokens = vec![43];
    let d_diff = compute_completion_digest(7, &[diverged]);
    assert_ne!(d0, d_diff, "1-token divergence MUST produce distinct SHA-256 digest");
    let mut spec_diverged = base_rec.clone();
    spec_diverged.accepted_drafts = 1;
    let d_spec = compute_completion_digest(7, &[spec_diverged]);
    assert_ne!(d0, d_spec, "speculative acceptance divergence MUST produce distinct SHA-256 digest");

    // 2. Build two Metal 4 ingots (rank 0 fills 0x11, rank 1 fills 0x22), each containing:
    //    GPU Segment 0 (BufferFill) -> SymbolicOp::Collective(AllReduceSum U8) -> GPU Segment 1 (BufferCopy).
    let build_rank_ingot = |dir: &PathBuf, fill_byte: u8| -> (PathBuf, PublisherTrustStore) {
        let key = SigningKey::from_bytes(&[0x5Au8; 32]);
        let mut trust = PublisherTrustStore::new();
        trust
            .add_profile(PublisherProfile {
                name: "Test".to_string(),
                namespace: "test".to_string(),
                public_key: key.verifying_key().to_bytes(),
                development: true,
            })
            .expect("add profile");

        let bundle = SerializedProgramBundle {
            version: PROGRAM_BUNDLE_VERSION,
            pipelines: vec![],
            programs: vec![SerializedProgram {
                name: "tp2_step".to_string(),
                ops: vec![
                    SymbolicOp::BufferFill {
                        dst_allocation_id: 2,
                        dst_offset: 0,
                        size: 4096,
                        byte_value: fill_byte,
                        barrier_before: 0,
                    },
                    SymbolicOp::Collective {
                        kind: CollectiveOpKind::AllReduceSum,
                        dtype: CollectiveOpDtype::U8,
                        src_allocation_id: 2,
                        src_offset: 0,
                        dst_allocation_id: 3,
                        dst_offset: 0,
                        byte_len: 4096,
                        dst_byte_len: 4096,
                        barrier_before: 0,
                    },
                    SymbolicOp::BufferCopy {
                        src_allocation_id: 3,
                        src_offset: 0,
                        dst_allocation_id: 4,
                        dst_offset: 0,
                        size: 4096,
                        barrier_before: 2,
                    },
                ],
            }],
        };
        let enc_prog = encode_executable(
            1,
            ExecutableKind::Program,
            &bundle.to_bytes().expect("serialize tp2 bundle"),
        )
        .expect("encode tp2 program");

        let serving = ServingContract {
            model_id: "test/tp2-collective".to_string(),
            identity: "tp2-collective-v1".to_string(),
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
                page_tokens: 16,
                planes: vec![PagePlane {
                    name: "kv.layer0.k".to_string(),
                    unit_bytes: 4096,
                }],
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
            max_active: 1,
            max_sequence_tokens: 128,
            prefill_chunk_size: 16,
            page_tokens: 16,
            completion_token_capacity: 1,
            reserve_bytes: Some(32 * 1024 * 1024),
            embedding_tables: vec![],
            graphs: vec![GraphContract {
                name: "tp2_step".to_string(),
                kind: ProgramKind::Decode as i32,
                batch_capacity: 1,
                token_capacity: 1,
                packed_token_capacity: 1,
                state_rows_per_request: 1,
                ..GraphContract::default()
            }],
            startup_tuning: vec![],
            tensors: vec![],
            core_parameters: vec![],
            speculative: None,
        };

        let alloc = |id: u32, name: &str| Allocation {
            id,
            name: name.to_string(),
            storage_class: StorageClass::RetainedStorage as i32,
            nbytes: 4096,
            alignment: 256,
            sizing: None,
            relocations: vec![],
        };
        let rank_body = RankBody {
            rank: 0,
            deployment_id: "tp1".to_string(),
            allocations: vec![
                alloc(1, ALLOC_COMPLETION_RECORDS),
                alloc(2, "coll_src"),
                alloc(3, "coll_dst"),
                alloc(4, "gpu_out"),
                Allocation {
                    id: 5,
                    name: "continuation.rows".to_string(),
                    storage_class: StorageClass::RetainedStorage as i32,
                    nbytes: 0,
                    alignment: 256,
                    sizing: Some(DynamicSizing {
                        group: DynamicCapacityGroup::StateRows as i32,
                        unit_bytes: 1024,
                        maximum: 16,
                    }),
                    relocations: vec![],
                },
                Allocation {
                    id: 6,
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
            ],
            initializers: vec![],
            payloads: vec![PayloadDescriptor {
                id: enc_prog.payload_id.to_vec(),
                nbytes: enc_prog.compressed_bytes.len() as u64,
            }],
            resources: vec![enc_prog.resource],
        };
        let dep_body = DeploymentBody {
            deployment_id: "tp1".to_string(),
            tensor_parallel: 1,
            contract: Some(serving),
            payloads: vec![],
            ranks: vec![],
        };
        let core_body = CoreBody {
            format_version: SUPPORTED_PAYLOAD_FORMAT_VERSION,
            core_id: vec![fill_byte; 32],
            model_identity: "tp2-collective-v1".to_string(),
            hardware_identity: "apple10".to_string(),
            publisher: Some(PublisherMetadata {
                namespace: "test".to_string(),
                official_source: "https://example.invalid/test/tp2".to_string(),
                development: true,
                license_name: "Apache-2.0".to_string(),
                license_link: "https://www.apache.org/licenses/LICENSE-2.0".to_string(),
                ranks: 1,
            }),
            payloads: vec![],
            assets: vec![],
            deployments: vec![],
        };
        let protected =
            sign_protected_core(&key, core_body, vec![(dep_body, vec![rank_body])]).unwrap();
        let ingot_path = dir.join(format!("rank_{fill_byte}.safetensors"));
        write_packed_ingot(
            &ingot_path,
            &protected,
            vec!["tp1".to_string()],
            &[NamedPayload {
                payload_id: enc_prog.payload_id,
                directory_rel_path: String::new(),
                packed_tensor_name: "exec.program_bundle".to_string(),
                bytes: &enc_prog.compressed_bytes,
            }],
        )
        .expect("write tp2 ingot");
        (ingot_path, trust)
    };

    let tmp = std::env::temp_dir().join(format!("superalloy-tp2-coll-{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();
    let (p0, trust0) = build_rank_ingot(&tmp, 0x11);
    let (p1, trust1) = build_rank_ingot(&tmp, 0x22);

    let auth0 = VerifiedCore::open(&p0, &trust0)
        .unwrap()
        .authorize("test", false)
        .unwrap();
    let auth1 = VerifiedCore::open(&p1, &trust1)
        .unwrap()
        .authorize("test", false)
        .unwrap();

    let m0 = NativeModel::load(&auth0, ModelLoadConfig::default()).unwrap();
    let m1 = NativeModel::load(&auth1, ModelLoadConfig::default()).unwrap();
    assert_eq!(m0.programs()[0].collective_stages.len(), 1);

    // Without CollectiveTransport attached, submit MUST fail closed cleanly.
    let mut exec_no_transport = ProgramExecutor::new(
        NativeModel::load(&auth0, ModelLoadConfig::default()).unwrap(),
        PoisonState::new(),
        Arc::new(AtomicU64::new(0)),
    )
    .unwrap();
    let err = exec_no_transport
        .submit(0, PipeliningContext::default())
        .expect_err("collective without transport must fail closed");
    assert!(err.to_string().contains("CollectiveTransport"));
    let aux_err = exec_no_transport
        .submit_auxiliary_program(0)
        .expect_err("auxiliary submission must fail closed on collective programs");
    assert!(aux_err.to_string().contains("Collective"));

    // Wire paired tri-rail MockRdma UcCollectiveTransports onto both Metal 4 ProgramExecutors!
    let mock = MockRdma::new();
    let mut links0 = Vec::new();
    let mut links1 = Vec::new();
    for r in 0..3u32 {
        let l0 = UcLink::open(mock.clone(), &format!("r0_{r}"), 10 + r).unwrap();
        let l1 = UcLink::open(mock.clone(), &format!("r1_{r}"), 20 + r).unwrap();
        l0.connect(&l1.local_destination()).unwrap();
        l1.connect(&l0.local_destination()).unwrap();
        links0.push(l0);
        links1.push(l1);
    }
    let t0 = Arc::new(
        UcCollectiveTransport::new(2, 0, vec![vec![], links0], 4096, Duration::from_secs(5))
            .unwrap(),
    );
    let t1 = Arc::new(
        UcCollectiveTransport::new(2, 1, vec![links1, vec![]], 4096, Duration::from_secs(5))
            .unwrap(),
    );

    let mrs_before_pin = mock.active_mr_count();
    let t0_keep = Arc::clone(&t0);
    let t1_keep = Arc::clone(&t1);
    let mut exec0 = ProgramExecutor::new(m0, PoisonState::new(), Arc::new(AtomicU64::new(0)))
        .unwrap()
        .with_collective_transport(t0);
    let mut exec1 = ProgramExecutor::new(m1, PoisonState::new(), Arc::new(AtomicU64::new(0)))
        .unwrap()
        .with_collective_transport(t1);
    // Both Metal `MTLStorageModeShared` collective allocations (id 2 & 3) MUST be auto-pinned
    // across all 3 RDMA rails per rank (2 allocs * 3 rails * 2 ranks = 12 external MRs).
    assert_eq!(exec0.registered_collective_region_count(), 2);
    assert_eq!(exec1.registered_collective_region_count(), 2);
    assert_eq!(mock.active_mr_count(), mrs_before_pin + 12);

    // Run both Metal 4 executors concurrently: GPU Seg 0 -> MTLSharedEvent -> ZERO-COPY RDMA
    // AllReduce straight from pinned Metal UMA buffer -> MTLSharedEvent -> GPU Seg 1 ->
    // verify GPU output allocation 4 == 0x33 across all 4096 bytes!
    std::thread::scope(|s| {
        let h0 = s.spawn(|| {
            let f = exec0.submit(0, PipeliningContext::default()).unwrap();
            let frame = exec0.wait_next_completion(5_000).unwrap().unwrap();
            assert_eq!(frame.fence, f);
            exec0.model().read_allocation_bytes(4, 0, 4096).unwrap()
        });
        let h1 = s.spawn(|| {
            let f = exec1.submit(0, PipeliningContext::default()).unwrap();
            let frame = exec1.wait_next_completion(5_000).unwrap().unwrap();
            assert_eq!(frame.fence, f);
            exec1.model().read_allocation_bytes(4, 0, 4096).unwrap()
        });
        let out0 = h0.join().unwrap();
        let out1 = h1.join().unwrap();
        assert_eq!(out0, vec![0x33u8; 4096]);
        assert_eq!(out1, vec![0x33u8; 4096]);
    });

    assert!(exec0.shutdown_drain(Duration::from_secs(5)));
    assert!(exec1.shutdown_drain(Duration::from_secs(5)));
    // Dropping both executors MUST deregister all 12 external Metal MRs while transports stay live.
    assert_eq!(mock.active_mr_count(), mrs_before_pin);
    drop(t0_keep);
    drop(t1_keep);
    // Dropping the transports MUST deregister every remaining MR (zero leaks).
    assert_eq!(mock.active_mr_count(), 0);
    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn e2e_metal4_two_rank_multi_stage_interleaved_collectives() {
    use std::sync::Arc;
    use superalloy_forge::{CollectiveOpDtype, CollectiveOpKind};
    use superalloy_lattice::{MockRdma, UcCollectiveTransport, UcLink};

    // Exercise `submit_with_collectives` with 3 collective stages (4 GPU segments -> `gpu_segs.len() > 2`),
    // covering initial 2-segment pre-submit, interleaved per-stage 1-ahead submit (`k + 2`),
    // trailing segment completion, and zero-copy Metal 4 MR pinning across all stages.
    let build_rank_ingot =
        |dir: &PathBuf, fill0: u8, fill1: u8, fill2: u8| -> (PathBuf, PublisherTrustStore) {
            let key = SigningKey::from_bytes(&[0x6Bu8; 32]);
            let mut trust = PublisherTrustStore::new();
            trust
                .add_profile(PublisherProfile {
                    name: "Test".to_string(),
                    namespace: "test".to_string(),
                    public_key: key.verifying_key().to_bytes(),
                    development: true,
                })
                .expect("add profile");

            let bundle = SerializedProgramBundle {
                version: PROGRAM_BUNDLE_VERSION,
                pipelines: vec![],
                programs: vec![SerializedProgram {
                    name: "tp2_three_stage".to_string(),
                    ops: vec![
                        // Segment 0 -> Collective 0 (src=2 -> dst=3)
                        SymbolicOp::BufferFill {
                            dst_allocation_id: 2,
                            dst_offset: 0,
                            size: 4096,
                            byte_value: fill0,
                            barrier_before: 0,
                        },
                        SymbolicOp::Collective {
                            kind: CollectiveOpKind::AllReduceSum,
                            dtype: CollectiveOpDtype::U8,
                            src_allocation_id: 2,
                            src_offset: 0,
                            dst_allocation_id: 3,
                            dst_offset: 0,
                            byte_len: 4096,
                            dst_byte_len: 4096,
                            barrier_before: 0,
                        },
                        // Segment 1 (copies stage-0 result to out0=4, fills stage-1 src=2) -> Collective 1
                        SymbolicOp::BufferCopy {
                            src_allocation_id: 3,
                            src_offset: 0,
                            dst_allocation_id: 4,
                            dst_offset: 0,
                            size: 4096,
                            barrier_before: 2,
                        },
                        SymbolicOp::BufferFill {
                            dst_allocation_id: 2,
                            dst_offset: 0,
                            size: 4096,
                            byte_value: fill1,
                            barrier_before: 2,
                        },
                        SymbolicOp::Collective {
                            kind: CollectiveOpKind::AllReduceSum,
                            dtype: CollectiveOpDtype::U8,
                            src_allocation_id: 2,
                            src_offset: 0,
                            dst_allocation_id: 3,
                            dst_offset: 0,
                            byte_len: 4096,
                            dst_byte_len: 4096,
                            barrier_before: 0,
                        },
                        // Segment 2 (copies stage-1 result to out1=5, fills stage-2 src=2) -> Collective 2
                        SymbolicOp::BufferCopy {
                            src_allocation_id: 3,
                            src_offset: 0,
                            dst_allocation_id: 5,
                            dst_offset: 0,
                            size: 4096,
                            barrier_before: 2,
                        },
                        SymbolicOp::BufferFill {
                            dst_allocation_id: 2,
                            dst_offset: 0,
                            size: 4096,
                            byte_value: fill2,
                            barrier_before: 2,
                        },
                        SymbolicOp::Collective {
                            kind: CollectiveOpKind::AllReduceSum,
                            dtype: CollectiveOpDtype::U8,
                            src_allocation_id: 2,
                            src_offset: 0,
                            dst_allocation_id: 3,
                            dst_offset: 0,
                            byte_len: 4096,
                            dst_byte_len: 4096,
                            barrier_before: 0,
                        },
                        // Segment 3 (trailing GPU segment copies stage-2 result to out2=6)
                        SymbolicOp::BufferCopy {
                            src_allocation_id: 3,
                            src_offset: 0,
                            dst_allocation_id: 6,
                            dst_offset: 0,
                            size: 4096,
                            barrier_before: 2,
                        },
                    ],
                }],
            };
            let enc_prog = encode_executable(
                1,
                ExecutableKind::Program,
                &bundle.to_bytes().expect("serialize 3-stage bundle"),
            )
            .expect("encode 3-stage program");

            let serving = ServingContract {
                model_id: "test/tp2-three-stage".to_string(),
                identity: "tp2-three-stage-v1".to_string(),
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
                    page_tokens: 16,
                    planes: vec![PagePlane {
                        name: "kv.layer0.k".to_string(),
                        unit_bytes: 4096,
                    }],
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
                max_active: 1,
                max_sequence_tokens: 128,
                prefill_chunk_size: 16,
                page_tokens: 16,
                completion_token_capacity: 1,
                reserve_bytes: Some(32 * 1024 * 1024),
                embedding_tables: vec![],
                graphs: vec![GraphContract {
                    name: "tp2_three_stage".to_string(),
                    kind: ProgramKind::Decode as i32,
                    batch_capacity: 1,
                    token_capacity: 1,
                    packed_token_capacity: 1,
                    state_rows_per_request: 1,
                    ..GraphContract::default()
                }],
                startup_tuning: vec![],
                tensors: vec![],
                core_parameters: vec![],
                speculative: None,
            };

            let alloc = |id: u32, name: &str| Allocation {
                id,
                name: name.to_string(),
                storage_class: StorageClass::RetainedStorage as i32,
                nbytes: 4096,
                alignment: 256,
                sizing: None,
                relocations: vec![],
            };
            let rank_body = RankBody {
                rank: 0,
                deployment_id: "tp1".to_string(),
                allocations: vec![
                    alloc(1, ALLOC_COMPLETION_RECORDS),
                    alloc(2, "coll_src"),
                    alloc(3, "coll_dst"),
                    alloc(4, "gpu_out0"),
                    alloc(5, "gpu_out1"),
                    alloc(6, "gpu_out2"),
                    Allocation {
                        id: 7,
                        name: "continuation.rows".to_string(),
                        storage_class: StorageClass::RetainedStorage as i32,
                        nbytes: 0,
                        alignment: 256,
                        sizing: Some(DynamicSizing {
                            group: DynamicCapacityGroup::StateRows as i32,
                            unit_bytes: 1024,
                            maximum: 16,
                        }),
                        relocations: vec![],
                    },
                    Allocation {
                        id: 8,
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
                ],
                initializers: vec![],
                payloads: vec![PayloadDescriptor {
                    id: enc_prog.payload_id.to_vec(),
                    nbytes: enc_prog.compressed_bytes.len() as u64,
                }],
                resources: vec![enc_prog.resource],
            };
            let dep_body = DeploymentBody {
                deployment_id: "tp1".to_string(),
                tensor_parallel: 1,
                contract: Some(serving),
                payloads: vec![],
                ranks: vec![],
            };
            let core_body = CoreBody {
                format_version: SUPPORTED_PAYLOAD_FORMAT_VERSION,
                core_id: vec![fill0; 32],
                model_identity: "tp2-three-stage-v1".to_string(),
                hardware_identity: "apple10".to_string(),
                publisher: Some(PublisherMetadata {
                    namespace: "test".to_string(),
                    official_source: "https://example.invalid/test/tp2-3stage".to_string(),
                    development: true,
                    license_name: "Apache-2.0".to_string(),
                    license_link: "https://www.apache.org/licenses/LICENSE-2.0".to_string(),
                    ranks: 1,
                }),
                payloads: vec![],
                assets: vec![],
                deployments: vec![],
            };
            let protected =
                sign_protected_core(&key, core_body, vec![(dep_body, vec![rank_body])]).unwrap();
            let ingot_path = dir.join(format!("rank_{fill0}.safetensors"));
            write_packed_ingot(
                &ingot_path,
                &protected,
                vec!["tp1".to_string()],
                &[NamedPayload {
                    payload_id: enc_prog.payload_id,
                    directory_rel_path: String::new(),
                    packed_tensor_name: "exec.program_bundle".to_string(),
                    bytes: &enc_prog.compressed_bytes,
                }],
            )
            .expect("write 3-stage ingot");
            (ingot_path, trust)
        };

    let tmp = std::env::temp_dir().join(format!("superalloy-tp2-3stage-{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();
    let (p0, trust0) = build_rank_ingot(&tmp, 0x10, 0x20, 0x30);
    let (p1, trust1) = build_rank_ingot(&tmp, 0x01, 0x02, 0x03);

    let auth0 = VerifiedCore::open(&p0, &trust0)
        .unwrap()
        .authorize("test", false)
        .unwrap();
    let auth1 = VerifiedCore::open(&p1, &trust1)
        .unwrap()
        .authorize("test", false)
        .unwrap();

    let m0 = NativeModel::load(&auth0, ModelLoadConfig::default()).unwrap();
    let m1 = NativeModel::load(&auth1, ModelLoadConfig::default()).unwrap();
    assert_eq!(m0.programs()[0].collective_stages.len(), 3);
    assert_eq!(m1.programs()[0].collective_stages.len(), 3);

    let mock = MockRdma::new();
    let mut links0 = Vec::new();
    let mut links1 = Vec::new();
    for r in 0..2u32 {
        let l0 = UcLink::open(mock.clone(), &format!("r0_3s_{r}"), 30 + r).unwrap();
        let l1 = UcLink::open(mock.clone(), &format!("r1_3s_{r}"), 40 + r).unwrap();
        l0.connect(&l1.local_destination()).unwrap();
        l1.connect(&l0.local_destination()).unwrap();
        links0.push(l0);
        links1.push(l1);
    }
    let t0 = Arc::new(
        UcCollectiveTransport::new(2, 0, vec![vec![], links0], 4096, Duration::from_secs(5))
            .unwrap(),
    );
    let t1 = Arc::new(
        UcCollectiveTransport::new(2, 1, vec![links1, vec![]], 4096, Duration::from_secs(5))
            .unwrap(),
    );

    let mut exec0 = ProgramExecutor::new(m0, PoisonState::new(), Arc::new(AtomicU64::new(0)))
        .unwrap()
        .with_collective_transport(t0);
    let mut exec1 = ProgramExecutor::new(m1, PoisonState::new(), Arc::new(AtomicU64::new(0)))
        .unwrap()
        .with_collective_transport(t1);

    // Run 2 consecutive steps to verify cached MTL4CommitOptions + reset + interleaved 4-segment ordering.
    for step in 1..=2u64 {
        let (r0_outs, r1_outs) = std::thread::scope(|s| {
            let h0 = s.spawn(|| {
                let f = exec0.submit(0, PipeliningContext::default()).unwrap();
                assert_eq!(f, step);
                let frame = exec0.wait_next_completion(5_000).unwrap().unwrap();
                assert_eq!(frame.fence, f);
                (
                    exec0.model().read_allocation_bytes(4, 0, 4096).unwrap(),
                    exec0.model().read_allocation_bytes(5, 0, 4096).unwrap(),
                    exec0.model().read_allocation_bytes(6, 0, 4096).unwrap(),
                )
            });
            let h1 = s.spawn(|| {
                let f = exec1.submit(0, PipeliningContext::default()).unwrap();
                assert_eq!(f, step);
                let frame = exec1.wait_next_completion(5_000).unwrap().unwrap();
                assert_eq!(frame.fence, f);
                (
                    exec1.model().read_allocation_bytes(4, 0, 4096).unwrap(),
                    exec1.model().read_allocation_bytes(5, 0, 4096).unwrap(),
                    exec1.model().read_allocation_bytes(6, 0, 4096).unwrap(),
                )
            });
            (h0.join().unwrap(), h1.join().unwrap())
        });
        assert_eq!(r0_outs.0, vec![0x11u8; 4096]);
        assert_eq!(r0_outs.1, vec![0x22u8; 4096]);
        assert_eq!(r0_outs.2, vec![0x33u8; 4096]);
        assert_eq!(r1_outs, r0_outs);
    }

    assert!(exec0.shutdown_drain(Duration::from_secs(5)));
    assert!(exec1.shutdown_drain(Duration::from_secs(5)));
    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn e2e_metal4_single_tp2_directory_ingot_loads_rank0_and_rank1() {
    use superalloy_forge::{CollectiveOpDtype, CollectiveOpKind};

    let key = SigningKey::from_bytes(&[0x6Bu8; 32]);
    let mut trust = PublisherTrustStore::new();
    trust
        .add_profile(PublisherProfile {
            name: "Test".to_string(),
            namespace: "test".to_string(),
            public_key: key.verifying_key().to_bytes(),
            development: true,
        })
        .expect("add profile");

    let bundle = SerializedProgramBundle {
        version: PROGRAM_BUNDLE_VERSION,
        pipelines: vec![],
        programs: vec![SerializedProgram {
            name: "tp2_step".to_string(),
            ops: vec![SymbolicOp::Collective {
                kind: CollectiveOpKind::AllReduceSum,
                dtype: CollectiveOpDtype::Bf16,
                src_allocation_id: 2,
                src_offset: 0,
                dst_allocation_id: 3,
                dst_offset: 0,
                byte_len: 4096,
                dst_byte_len: 4096,
                barrier_before: 0,
            }],
        }],
    };
    let enc_prog = encode_executable(
        1,
        ExecutableKind::Program,
        &bundle.to_bytes().expect("serialize tp2 bundle"),
    )
    .expect("encode tp2 program");

    let shared_bytes = vec![0xAAu8; 4096];
    let shard0_bytes = vec![0x11u8; 4096];
    let shard1_bytes = vec![0x22u8; 4096];
    let shared_id = sha256_bytes(&shared_bytes);
    let shard0_id = sha256_bytes(&shard0_bytes);
    let shard1_id = sha256_bytes(&shard1_bytes);

    let serving = ServingContract {
        model_id: "test/tp2-dir".to_string(),
        identity: "tp2-dir-v1".to_string(),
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
            page_tokens: 16,
            planes: vec![PagePlane {
                name: "kv.layer0.k".to_string(),
                unit_bytes: 4096,
            }],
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
        max_active: 1,
        max_sequence_tokens: 128,
        prefill_chunk_size: 16,
        page_tokens: 16,
        completion_token_capacity: 1,
        reserve_bytes: Some(32 * 1024 * 1024),
        embedding_tables: vec![],
        graphs: vec![GraphContract {
            name: "tp2_step".to_string(),
            kind: ProgramKind::Decode as i32,
            batch_capacity: 1,
            token_capacity: 1,
            packed_token_capacity: 1,
            state_rows_per_request: 1,
            ..GraphContract::default()
        }],
        startup_tuning: vec![],
        tensors: vec![],
        core_parameters: vec![],
        speculative: None,
    };

    let alloc = |id: u32, name: &str| Allocation {
        id,
        name: name.to_string(),
        storage_class: StorageClass::RetainedStorage as i32,
        nbytes: 4096,
        alignment: 256,
        sizing: None,
        relocations: vec![],
    };
    let make_rank = |rank: u32, shard_id: [u8; 32]| RankBody {
        rank,
        deployment_id: "apple10-tp2".to_string(),
        allocations: vec![
            alloc(1, ALLOC_COMPLETION_RECORDS),
            alloc(2, "coll_src"),
            alloc(3, "coll_dst"),
            alloc(7, "w_shared"),
            alloc(8, "w_shard"),
            Allocation {
                id: 5,
                name: "continuation.rows".to_string(),
                storage_class: StorageClass::RetainedStorage as i32,
                nbytes: 0,
                alignment: 256,
                sizing: Some(DynamicSizing {
                    group: DynamicCapacityGroup::StateRows as i32,
                    unit_bytes: 1024,
                    maximum: 16,
                }),
                relocations: vec![],
            },
            Allocation {
                id: 6,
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
        ],
        initializers: vec![
            Initializer {
                allocation_id: 7,
                destination_offset: 0,
                source: Some(PayloadUse {
                    slice: Some(PayloadSlice {
                        payload_id: shared_id.to_vec(),
                        offset: 0,
                        nbytes: 4096,
                    }),
                    role: PayloadRole::Weights as i32,
                }),
            },
            Initializer {
                allocation_id: 8,
                destination_offset: 0,
                source: Some(PayloadUse {
                    slice: Some(PayloadSlice {
                        payload_id: shard_id.to_vec(),
                        offset: 0,
                        nbytes: 4096,
                    }),
                    role: PayloadRole::Weights as i32,
                }),
            },
        ],
        payloads: vec![
            PayloadDescriptor {
                id: enc_prog.payload_id.to_vec(),
                nbytes: enc_prog.compressed_bytes.len() as u64,
            },
            PayloadDescriptor {
                id: shared_id.to_vec(),
                nbytes: shared_bytes.len() as u64,
            },
            PayloadDescriptor {
                id: shard_id.to_vec(),
                nbytes: 4096,
            },
        ],
        resources: vec![enc_prog.resource.clone()],
    };

    let dep_body = DeploymentBody {
        deployment_id: "apple10-tp2".to_string(),
        tensor_parallel: 2,
        contract: Some(serving),
        payloads: vec![],
        ranks: vec![],
    };
    let core_body = CoreBody {
        format_version: SUPPORTED_PAYLOAD_FORMAT_VERSION,
        core_id: vec![0x77u8; 32],
        model_identity: "tp2-dir-v1".to_string(),
        hardware_identity: "apple10".to_string(),
        publisher: Some(PublisherMetadata {
            namespace: "test".to_string(),
            official_source: "https://example.invalid/test/tp2-dir".to_string(),
            development: true,
            license_name: "Apache-2.0".to_string(),
            license_link: "https://www.apache.org/licenses/LICENSE-2.0".to_string(),
            ranks: 2,
        }),
        payloads: vec![],
        assets: vec![],
        deployments: vec![],
    };
    let protected = sign_protected_core(
        &key,
        core_body,
        vec![(dep_body, vec![make_rank(0, shard0_id), make_rank(1, shard1_id)])],
    )
    .unwrap();

    let tmp = std::env::temp_dir().join(format!("superalloy-tp2-dir-load-{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    write_directory_ingot(
        &tmp,
        &protected,
        vec!["apple10-tp2".to_string()],
        &[
            NamedPayload {
                payload_id: enc_prog.payload_id,
                directory_rel_path: String::new(),
                packed_tensor_name: "exec.program_bundle".to_string(),
                bytes: &enc_prog.compressed_bytes,
            },
            NamedPayload {
                payload_id: shared_id,
                directory_rel_path: "weights/w_shared.safetensors".to_string(),
                packed_tensor_name: "w_shared".to_string(),
                bytes: &shared_bytes,
            },
            NamedPayload {
                payload_id: shard0_id,
                directory_rel_path: "weights/rank-0/w_shard.safetensors".to_string(),
                packed_tensor_name: "rank0.w_shard".to_string(),
                bytes: &shard0_bytes,
            },
            NamedPayload {
                payload_id: shard1_id,
                directory_rel_path: "weights/rank-1/w_shard.safetensors".to_string(),
                packed_tensor_name: "rank1.w_shard".to_string(),
                bytes: &shard1_bytes,
            },
        ],
    )
    .expect("write tp2 directory ingot");

    let auth = VerifiedCore::open(&tmp, &trust)
        .unwrap()
        .authorize("test", false)
        .unwrap();

    let mut cfg0 = ModelLoadConfig::default();
    cfg0.rank = 0;
    let m0 = NativeModel::load(&auth, cfg0).expect("NativeModel::load rank 0");
    assert_eq!(m0.programs()[0].collective_stages.len(), 1);
    assert_eq!(m0.read_allocation_bytes(7, 0, 4096).unwrap(), shared_bytes);
    assert_eq!(m0.read_allocation_bytes(8, 0, 4096).unwrap(), shard0_bytes);

    let mut cfg1 = ModelLoadConfig::default();
    cfg1.rank = 1;
    let m1 = NativeModel::load(&auth, cfg1).expect("NativeModel::load rank 1");
    assert_eq!(m1.programs()[0].collective_stages.len(), 1);
    assert_eq!(m1.read_allocation_bytes(7, 0, 4096).unwrap(), shared_bytes);
    assert_eq!(m1.read_allocation_bytes(8, 0, 4096).unwrap(), shard1_bytes);

    let mut cfg_bad = ModelLoadConfig::default();
    cfg_bad.rank = 2;
    let err = match NativeModel::load(&auth, cfg_bad) {
        Ok(_) => panic!("rank 2 must fail closed"),
        Err(e) => e,
    };
    assert!(err.to_string().contains("rank 2 not found"));

    let _ = fs::remove_dir_all(&tmp);
}

#[tokio::test]
async fn e2e_metal4_leader_follower_step_broadcast_and_clean_shutdown() {
    use std::net::SocketAddr;
    use superalloy_forge::{InferenceRequest, StreamEvent};
    use superalloy_lattice::{
        RankEndpoint, RankId, RendezvousConfig, RendezvousHello, TcpRankCoordinator, WorldTopology,
    };

    let tmp = std::env::temp_dir().join(format!(
        "superalloy-leader-follower-e2e-{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();

    let script = b"hello distributed";
    let (ingot_path, trust, ns) = build_real_metal4_ingot(&tmp, script);

    let start_pair = |tag: &str| -> (EngineHandle, EngineHandle) {
        let port = {
            let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            l.local_addr().unwrap().port()
        };
        let addr: SocketAddr = format!("127.0.0.1:{port}").parse().unwrap();
        let endpoints = vec![
            RankEndpoint {
                rank: RankId(0),
                host: "127.0.0.1".to_string(),
                port,
                device_ordinal: 0,
            },
            RankEndpoint {
                rank: RankId(1),
                host: "127.0.0.1".to_string(),
                port,
                device_ordinal: 0,
            },
        ];
        let topo0 = WorldTopology::new(2, RankId(0), endpoints.clone()).unwrap();
        let topo1 = WorldTopology::new(2, RankId(1), endpoints).unwrap();
        let fp = topo0.fingerprint();
        let rdv_cfg = RendezvousConfig::new(addr);
        let h0 = RendezvousHello {
            rank: 0,
            world_size: 2,
            topology_fingerprint: fp,
            proposed_capacity_bytes: 16 * 1024 * 1024 * 1024,
            grant: None,
            rail_addrs: vec![],
            rdma_destinations: vec![],
        };
        let h1 = RendezvousHello {
            rank: 1,
            world_size: 2,
            topology_fingerprint: fp,
            proposed_capacity_bytes: 16 * 1024 * 1024 * 1024,
            grant: None,
            rail_addrs: vec![],
            rdma_destinations: vec![],
        };
        let (coord0, coord1) = std::thread::scope(|s| {
            let t0 = s.spawn(|| TcpRankCoordinator::bootstrap(topo0, &rdv_cfg, h0).unwrap());
            std::thread::sleep(Duration::from_millis(20));
            let t1 = s.spawn(|| TcpRankCoordinator::bootstrap(topo1, &rdv_cfg, h1).unwrap());
            (t0.join().unwrap(), t1.join().unwrap())
        });

        let load_engine = |rank_tag: &str, coord: TcpRankCoordinator| -> EngineHandle {
            let verified = VerifiedCore::open(&ingot_path, &trust).unwrap();
            let authorized = verified.authorize(&ns, true).unwrap();
            let model = NativeModel::load(
                &authorized,
                ModelLoadConfig {
                    cache_dir: tmp.join(format!("cache_{tag}_{rank_tag}")),
                    ..ModelLoadConfig::default()
                },
            )
            .unwrap();
            let tok = NativeTokenizer::from_authorized_core(&authorized, 512, vec![256]).unwrap();
            let tmpl = ChatTemplate::from_authorized_core(&authorized).unwrap();
            EngineHandle::start_with_distributed(
                model,
                tok,
                tmpl,
                None,
                EngineConfig {
                    drain_timeout: Duration::from_secs(5),
                    ..EngineConfig::default()
                },
                Some(Box::new(coord)),
                None,
            )
            .unwrap()
        };

        (load_engine("r0", coord0), load_engine("r1", coord1))
    };

    // 1. Live leader->follower step broadcast, Metal 4 execution, ABI 6 SHA-256 consensus,
    //    and clean leader shutdown propagation.
    let (leader, follower) = start_pair("run");
    assert!(!leader.is_follower());
    assert!(follower.is_follower());
    assert_eq!(leader.world_size(), 2);
    assert_eq!(follower.local_rank(), 1);

    let sampling = leader
        .resolve_sampling(Some(0.0), None, None, None, None, None, None)
        .unwrap();
    let (_req_id, mut rx) = leader
        .submit(InferenceRequest {
            prompt_tokens: vec![1, 2, 3, 4],
            message_cuts: vec![],
            initial_start: OutputStart::Content,
            max_output_tokens: 32,
            sampling,
            core_parameters: vec![],
            cache_salt: None,
            skip_prefix_cache_write: false,
            thinking_token_budget: None,
            disable_tool_parsing: true,
            registered_tool_names: vec![],
            initial_recipient: None,
            seed: 42,
            verbatim: true,
            stops: StopConfig::default(),
            grammar: None,
            image_tensor_bytes: None,
            vision_grid_thw: None,
        })
        .unwrap();

    let mut out_text = String::new();
    let mut got_done = false;
    while let Some(ev) = rx.recv().await {
        match ev {
            StreamEvent::Delta { content, .. } => out_text.push_str(&content),
            StreamEvent::Done { .. } => {
                got_done = true;
                break;
            }
            StreamEvent::Error { message, .. } => panic!("unexpected stream error: {message}"),
        }
    }
    assert!(got_done, "leader->follower stream must complete cleanly");
    assert_eq!(out_text, "hello distributed");
    assert!(!leader.is_poisoned());
    assert!(!follower.is_poisoned());

    // Clean leader shutdown must stop follower cleanly without poisoning either rank.
    leader.shutdown_drain();
    follower.wait_worker_exit();
    assert!(!leader.is_poisoned());
    assert!(!follower.is_poisoned());

    // 2. Graceful follower shutdown (`SIGINT`/`SIGTERM` path) must stop follower cleanly
    //    WITHOUT permanently poisoning rank 0!
    let (leader2, follower2) = start_pair("graceful_follower_stop");
    follower2.shutdown_drain();
    assert!(
        !follower2.is_poisoned(),
        "graceful follower shutdown must not poison follower"
    );
    tokio::time::sleep(Duration::from_millis(30)).await;
    let sampling2 = leader2
        .resolve_sampling(Some(0.0), None, None, None, None, None, None)
        .unwrap();
    let (_req2, mut rx2) = leader2
        .submit(InferenceRequest {
            prompt_tokens: vec![1, 2, 3],
            message_cuts: vec![],
            initial_start: OutputStart::Content,
            max_output_tokens: 8,
            sampling: sampling2,
            core_parameters: vec![],
            cache_salt: None,
            skip_prefix_cache_write: false,
            thinking_token_budget: None,
            disable_tool_parsing: true,
            registered_tool_names: vec![],
            initial_recipient: None,
            seed: 42,
            verbatim: true,
            stops: StopConfig::default(),
            grammar: None,
            image_tensor_bytes: None,
            vision_grid_thw: None,
        })
        .unwrap();
    let ev2 = rx2.recv().await.expect("expected clean shutdown error event");
    match ev2 {
        StreamEvent::Error { poisoned, .. } => {
            assert!(
                !poisoned,
                "graceful follower shutdown must fail stream cleanly with poisoned=false"
            );
        }
        other => panic!("expected clean StreamEvent::Error(poisoned=false), got {other:?}"),
    }
    leader2.shutdown_drain();
    assert!(
        !leader2.is_poisoned(),
        "graceful follower shutdown MUST NOT permanently poison rank 0"
    );

    let _ = fs::remove_dir_all(&tmp);
}

#[tokio::test]
async fn e2e_metal4_heterogeneous_embedding_skip_and_zero_copy_rdma_broadcast() {
    use std::net::SocketAddr;
    use std::sync::Arc;
    use superalloy_forge::ple_store::{write_ple_shard, EmbeddingTableRuntimeConfig};
    use superalloy_forge::{EmbeddingTableStorage, InferenceRequest, StreamEvent};
    use superalloy_ingot::proto::EmbeddingTableDesc;
    use superalloy_lattice::{
        CollectiveTransport, MockRdma, RankEndpoint, RankId, RendezvousConfig, RendezvousHello,
        TcpRankCoordinator, UcCollectiveTransport, UcLink, WorldTopology,
    };

    let dir = temp_dir("e2e_hetero_emb_rdma_bcast");
    let _cleanup = TempCleanup(dir.clone());

    // 4-row shard x 8,192 B/row gathered across 512 prompt tokens => 4 MiB EmbeddingRows buffer
    // (above the multi-rail RDMA threshold and auto-pinned for zero-copy broadcast).
    const NUM_TOKENS: usize = 512;
    const ROW_BYTES: usize = 8_192;
    const TOTAL_EMB_BYTES: usize = NUM_TOKENS * ROW_BYTES; // 4 MiB
    const ROWS: usize = 4;

    let mut shard_data = vec![0u8; ROWS * ROW_BYTES];
    let mut row_xors = [0u32; ROWS];
    for r in 0..ROWS {
        let base = r * ROW_BYTES;
        let mut x = 0u32;
        for w in 0..(ROW_BYTES / 4) {
            let val = ((r as u32 + 1) << 24) ^ ((w as u32).wrapping_mul(0x9E37_79B9));
            shard_data[base + w * 4..base + (w + 1) * 4].copy_from_slice(&val.to_le_bytes());
            x ^= val;
        }
        row_xors[r] = x;
    }
    let shard_path = dir.join("emb_hetero.ple");
    let hdr =
        write_ple_shard(&shard_path, ROWS as u64, ROW_BYTES, &shard_data).expect("write ple");

    // Prompt tokens cycle [1, 2, 3, 0, 1, 2, 3, 0, ...] across 512 tokens: each row appears 128
    // times, so total XOR of all words is 0; token 0 maps to row 1 and token 511 maps to row 0.
    let prompt_tokens: Vec<u32> = (0..NUM_TOKENS).map(|i| ((i + 1) % ROWS) as u32).collect();
    let expected_first_word = u32::from_le_bytes(
        shard_data[ROW_BYTES..ROW_BYTES + 4].try_into().unwrap(),
    );
    let expected_last_word = u32::from_le_bytes(
        shard_data[ROW_BYTES - 4..ROW_BYTES].try_into().unwrap(),
    );
    let expected_total_xor: u32 = prompt_tokens
        .iter()
        .fold(0u32, |acc, &t| acc ^ row_xors[t as usize]);

    let msl = format!(
        r#"
#include <metal_stdlib>
using namespace metal;

kernel void verify_4mib_rdma_emb_step(
    device const int* frame_idx_buf [[buffer(0)]],
    device const long* seq_buf [[buffer(1)]],
    device const int* request_slots [[buffer(2)]],
    device const long* request_gens [[buffer(3)]],
    device const uint* emb_rows [[buffer(4)]],
    device long* completions [[buffer(5)]],
    uint tid [[thread_position_in_grid]])
{{
    if (tid != 0) return;
    int frame = frame_idx_buf[0] & 1;
    long seq = seq_buf[0];
    int slot = request_slots[0];
    long gen = request_gens[0];
    uint base = uint(frame) * 24u;
    for (uint i = 0; i < 24u; ++i) completions[base + i] = 0L;
    if (slot <= 0) {{
        completions[base + 12] = -1L;
        completions[base + 13] = -1L;
        return;
    }}
    const uint total_words = {total_words}u;
    uint acc = 0u;
    for (uint i = 0u; i < total_words; ++i) {{
        acc ^= emb_rows[i];
    }}
    bool ok = (emb_rows[0] == {first_word}u)
        && (emb_rows[total_words - 1u] == {last_word}u)
        && (acc == {total_xor}u);
    completions[base + 0] = gen;
    completions[base + 1] = seq;
    completions[base + 2] = {num_tokens}L;
    completions[base + 3] = 1L;
    completions[base + 4] = ok ? 79L : 69L;
    completions[base + 5] = ok ? 2L : 4L;
    completions[base + 6] = ok ? 0L : 88L;
    completions[base + 8] = 1L;
    completions[base + 12] = -1L;
    completions[base + 13] = -1L;
    completions[base + 15] = 1L;
    for (uint k = 0; k < 8u; ++k) completions[base + 16u + k] = -1L;
    completions[base + 16] = ok ? 79L : 69L;
}}
"#,
        total_words = TOTAL_EMB_BYTES / 4,
        first_word = expected_first_word,
        last_word = expected_last_word,
        total_xor = expected_total_xor,
        num_tokens = NUM_TOKENS,
    );

    let dev = Device::open(0).expect("Metal 4 device required");
    let comp = dev.create_compiler(true).expect("create compiler");
    let lib = comp
        .compile_library(&msl, None)
        .expect("compile 4mib rdma emb MSL 4.1");
    let _p = comp
        .build_pipeline(
            &lib,
            "verify_4mib_rdma_emb_step",
            "verify_4mib_rdma_emb_step",
            0,
            false,
        )
        .expect("build verify_4mib_rdma_emb_step");
    let archive_tmp = dir.join("hetero_emb.mtl4archive");
    comp.flush_archive(&archive_tmp).expect("flush archive");
    let archive_bytes = fs::read(&archive_tmp).expect("read archive");
    let enc_archive =
        encode_executable(1, ExecutableKind::Mtl4Archive, &archive_bytes).expect("encode archive");

    let buf_arg = |slot: u8, allocation_id: u32| SymbolicArg::BufferOffset {
        slot,
        allocation_id,
        byte_offset: 0,
    };
    let bundle = SerializedProgramBundle {
        version: PROGRAM_BUNDLE_VERSION,
        pipelines: vec![PipelineSpec {
            fn_name: "verify_4mib_rdma_emb_step".to_string(),
            archive_label: "verify_4mib_rdma_emb_step".to_string(),
            req_threads_x: 0,
            support_icb: false,
        }],
        programs: vec![SerializedProgram {
            name: "terminal_prefill_512".to_string(),
            ops: vec![SymbolicOp::ComputeDispatch {
                pipeline_idx: 0,
                grid: [1, 1, 1],
                tg: [1, 1, 1],
                tg_mem_bytes: 0,
                barrier_before: 0,
                bindings: vec![
                    buf_arg(0, 1),
                    buf_arg(1, 2),
                    buf_arg(2, 3),
                    buf_arg(3, 4),
                    buf_arg(4, 5),
                    buf_arg(5, 6),
                ],
            }],
        }],
    };
    let bundle_bytes = bundle.to_bytes().expect("serialize bundle");
    let enc_prog =
        encode_executable(2, ExecutableKind::Program, &bundle_bytes).expect("encode program");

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

    let serving = ServingContract {
        model_id: "org/hetero-emb-rdma-4mib".to_string(),
        identity: "hetero-emb-rdma-4mib-v1".to_string(),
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
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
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
            planes: vec![PagePlane {
                name: "kv.layer0.k".to_string(),
                unit_bytes: 4096,
            }],
            row_plane_name: "continuation.rows".to_string(),
            row_bytes: 256,
        }),
        continuation: Some(ContinuationLayout {
            row_bytes: 256,
            regions: vec![],
            state_rows_per_request: 1,
        }),
        max_active: 1,
        max_sequence_tokens: 1024,
        prefill_chunk_size: 512,
        page_tokens: 64,
        completion_token_capacity: 8,
        reserve_bytes: Some(64 * 1024 * 1024),
        embedding_tables: vec![EmbeddingTableDesc {
            id: 0,
            name: "emb_hetero".to_string(),
            rows: ROWS as u64,
            embedding_width: (ROW_BYTES / 2) as u32,
            scale_block: 0,
            row_bytes: ROW_BYTES as u32,
            scale_row_bytes: 0,
            ngram_max_order: 1,
            hash_multipliers: vec![],
            head_vocab_sizes: vec![],
            head_offsets: vec![],
            canonical_map_asset: String::new(),
            shard_filename: "emb_hetero.ple".to_string(),
            shard_sha256: hdr.sha256.to_vec(),
        }],
        graphs: vec![GraphContract {
            name: "terminal_prefill_512".to_string(),
            kind: ProgramKind::TerminalPrefill as i32,
            batch_capacity: 1,
            token_capacity: NUM_TOKENS as u64,
            prefill_capacity: NUM_TOKENS as u64,
            draft_tokens: None,
            verify_tokens: None,
            packed_token_capacity: NUM_TOKENS as u64,
            state_rows_per_request: 1,
            inputs: vec![
                vb(1, ValueSource::FrameIndex, InputIndexing::Scalar),
                vb(2, ValueSource::SubmissionSequence, InputIndexing::Scalar),
                vb(3, ValueSource::RequestSlot, InputIndexing::SubmissionRow),
                vb(4, ValueSource::RequestGeneration, InputIndexing::SubmissionRow),
                vb(5, ValueSource::EmbeddingRows, InputIndexing::PackedToken),
            ],
            state: vec![],
            draft_cursor: None,
            embedding_tables: vec![0],
            tuned_bindings: vec![],
            arg_bindings: vec![],
        }],
        startup_tuning: vec![],
        tensors: vec![],
        core_parameters: vec![],
        speculative: None,
    };

    let make_ret = |id: u32, name: &str, nbytes: u64| Allocation {
        id,
        name: name.to_string(),
        storage_class: StorageClass::RetainedStorage as i32,
        nbytes,
        alignment: 4096,
        sizing: None,
        relocations: vec![],
    };
    let make_allocs = || {
        vec![
            make_ret(1, ALLOC_FRAME_INDEX, 256),
            make_ret(2, ALLOC_SUBMISSION_SEQUENCE, 256),
            make_ret(3, "abi.request_slots", 256),
            make_ret(4, "abi.request_gens", 256),
            make_ret(5, "abi.emb_rows", TOTAL_EMB_BYTES as u64),
            make_ret(6, ALLOC_COMPLETION_RECORDS, 4096),
            Allocation {
                id: 7,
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
                id: 8,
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
    };

    let make_rank_body = |rank: u32| RankBody {
        rank,
        deployment_id: "apple10-tp2".to_string(),
        allocations: make_allocs(),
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
        resources: vec![enc_archive.resource.clone(), enc_prog.resource.clone()],
    };
    let dep_body = DeploymentBody {
        deployment_id: "apple10-tp2".to_string(),
        tensor_parallel: 2,
        contract: Some(serving),
        payloads: vec![],
        ranks: vec![],
    };
    let namespace = "superalloy-test".to_string();
    let core_body = CoreBody {
        format_version: SUPPORTED_PAYLOAD_FORMAT_VERSION,
        core_id: vec![0x95; 32],
        model_identity: "hetero-emb-rdma-4mib-v1".to_string(),
        hardware_identity: "apple10".to_string(),
        publisher: Some(PublisherMetadata {
            namespace: namespace.clone(),
            official_source: "https://example.invalid/superalloy-test/hetero-emb-rdma".to_string(),
            development: true,
            license_name: "Apache-2.0".to_string(),
            license_link: "https://www.apache.org/licenses/LICENSE-2.0".to_string(),
            ranks: 2,
        }),
        payloads: vec![],
        assets: vec![],
        deployments: vec![],
    };
    let key = SigningKey::from_bytes(&[0x71u8; 32]);
    let protected = sign_protected_core(
        &key,
        core_body,
        vec![(dep_body, vec![make_rank_body(0), make_rank_body(1)])],
    )
    .expect("sign");

    let ingot_path = dir.join("hetero_emb_tp2.safetensors");
    write_packed_ingot(
        &ingot_path,
        &protected,
        vec!["apple10-tp2".to_string()],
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
    .expect("write packed ingot");

    let mut trust = PublisherTrustStore::new();
    trust
        .add_profile(PublisherProfile {
            name: "Local Test".to_string(),
            namespace: namespace.clone(),
            public_key: key.verifying_key().to_bytes(),
            development: true,
        })
        .expect("add profile");

    let make_rdma_pair = || {
        let mock = MockRdma::new();
        let mut links0 = Vec::new();
        let mut links1 = Vec::new();
        for r in 0..3u32 {
            let l0 = UcLink::open(mock.clone(), &format!("r0_{r}"), 100 + r).unwrap();
            let l1 = UcLink::open(mock.clone(), &format!("r1_{r}"), 200 + r).unwrap();
            l0.connect(&l1.local_destination()).unwrap();
            l1.connect(&l0.local_destination()).unwrap();
            links0.push(l0);
            links1.push(l1);
        }
        let t0 = Arc::new(
            UcCollectiveTransport::new(2, 0, vec![vec![], links0], 4096, Duration::from_secs(5))
                .unwrap(),
        );
        let t1 = Arc::new(
            UcCollectiveTransport::new(2, 1, vec![links1, vec![]], 4096, Duration::from_secs(5))
                .unwrap(),
        );
        (mock, t0, t1)
    };

    let load_rank = |rank: u32, tag: &str| {
        let verified = VerifiedCore::open(&ingot_path, &trust).unwrap();
        let authorized = verified.authorize(&namespace, true).unwrap();
        let cfg = ModelLoadConfig {
            rank,
            cache_dir: dir.join(format!("cache_{tag}_r{rank}")),
            min_cached_tokens_per_active: 64,
            state_rows_override: Some(4),
            kv_pages_override: Some(32),
            // Follower points at a nonexistent shard directory to prove `skip_embedding_store`
            // never opens local shards or allocates embedding host RAM!
            embedding_shard_dir: Some(if rank == 0 {
                dir.clone()
            } else {
                dir.join("no_shards_on_follower")
            }),
            embedding_table_config: EmbeddingTableRuntimeConfig {
                storage: EmbeddingTableStorage::Ram,
                cache_size_bytes: 0,
                resident_scales: false,
                worker_threads: 1,
            },
            skip_embedding_store: rank > 0,
            ..ModelLoadConfig::default()
        };
        NativeModel::load(&authorized, cfg).unwrap()
    };

    // 1. Direct ProgramExecutor verification:
    //    - Rank 0 opens RAM EmbeddingTableStore; Rank 1 skips it (`embedding_store().is_none()`).
    //    - `with_collective_transport` auto-pins the 4 MiB EmbeddingRows Metal buffer on BOTH ranks.
    //    - `broadcast_allocation_slice` zero-copy DMAs 4 MiB straight into Rank 1's Metal buffer.
    {
        let m0 = load_rank(0, "direct");
        let m1 = load_rank(1, "direct");
        assert!(m0.embedding_store().is_some());
        assert!(m0.embedding_host_ram_bytes() >= (ROWS * ROW_BYTES) as u64);
        assert!(m1.embedding_store().is_none());
        assert_eq!(m1.embedding_host_ram_bytes(), 0);

        let (mock, t0, t1) = make_rdma_pair();
        let mrs_before = mock.active_mr_count();
        let mut exec0 = ProgramExecutor::new(m0, PoisonState::new(), Arc::new(AtomicU64::new(0)))
            .unwrap()
            .with_collective_transport(Arc::clone(&t0) as Arc<dyn CollectiveTransport>);
        let mut exec1 = ProgramExecutor::new(m1, PoisonState::new(), Arc::new(AtomicU64::new(0)))
            .unwrap()
            .with_collective_transport(Arc::clone(&t1) as Arc<dyn CollectiveTransport>);

        assert_eq!(exec0.registered_collective_region_count(), 1);
        assert_eq!(exec1.registered_collective_region_count(), 1);
        assert_eq!(
            mock.active_mr_count(),
            mrs_before + 6,
            "1 EmbeddingRows Metal buffer * 3 RDMA rails * 2 ranks = 6 external MRs"
        );

        let pattern: Vec<u8> = (0..TOTAL_EMB_BYTES)
            .map(|i| ((i.wrapping_mul(31) ^ (i >> 9)) & 0xFF) as u8)
            .collect();
        exec0
            .model_mut()
            .write_allocation_bytes(5, 0, &pattern)
            .unwrap();
        exec1
            .model_mut()
            .allocation_mut(5)
            .unwrap()
            .buffer
            .as_bytes_mut()
            .fill(0);

        std::thread::scope(|s| {
            let h0 = s.spawn(|| {
                exec0
                    .broadcast_allocation_slice(5, 0, TOTAL_EMB_BYTES)
                    .unwrap()
            });
            let h1 = s.spawn(|| {
                exec1
                    .broadcast_allocation_slice(5, 0, TOTAL_EMB_BYTES)
                    .unwrap()
            });
            h0.join().unwrap();
            h1.join().unwrap();
        });

        let mut received = vec![0u8; TOTAL_EMB_BYTES];
        exec1
            .model()
            .read_allocation_into(5, 0, &mut received)
            .unwrap();
        assert_eq!(
            received, pattern,
            "zero-copy RDMA broadcast must deliver bit-exact 4 MiB into Rank 1 Metal buffer"
        );
        assert!(t0.stats().bytes_transferred >= TOTAL_EMB_BYTES as u64);
        assert!(t1.stats().bytes_transferred >= TOTAL_EMB_BYTES as u64);

        assert!(exec0.shutdown_drain(Duration::from_secs(5)));
        assert!(exec1.shutdown_drain(Duration::from_secs(5)));
        assert_eq!(
            mock.active_mr_count(),
            mrs_before,
            "all externally pinned EmbeddingRows MRs must deregister cleanly on executor drop"
        );
    }

    // 2. Full 2-rank distributed EngineHandle E2E:
    //    Rank 0 gathers 4 MiB directly from its RAM EmbeddingTableStore into Metal UMA, sends the
    //    21-byte `FollowerControlOp::BroadcastAllocation`, DMAs 4 MiB over zero-copy RDMA into
    //    Rank 1's Metal buffer (zero embedding bytes on TCP control!), and both ranks verify every
    //    single word on GPU + pass ABI 6 SHA-256 consensus!
    let port = {
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        l.local_addr().unwrap().port()
    };
    let addr: SocketAddr = format!("127.0.0.1:{port}").parse().unwrap();
    let endpoints = vec![
        RankEndpoint {
            rank: RankId(0),
            host: "127.0.0.1".to_string(),
            port,
            device_ordinal: 0,
        },
        RankEndpoint {
            rank: RankId(1),
            host: "127.0.0.1".to_string(),
            port,
            device_ordinal: 0,
        },
    ];
    let topo0 = WorldTopology::new(2, RankId(0), endpoints.clone()).unwrap();
    let topo1 = WorldTopology::new(2, RankId(1), endpoints).unwrap();
    let fp = topo0.fingerprint();
    let rdv_cfg = RendezvousConfig::new(addr);
    let h0 = RendezvousHello {
        rank: 0,
        world_size: 2,
        topology_fingerprint: fp,
        proposed_capacity_bytes: 16 * 1024 * 1024 * 1024,
        grant: None,
        rail_addrs: vec![],
        rdma_destinations: vec![],
    };
    let h1 = RendezvousHello {
        rank: 1,
        world_size: 2,
        topology_fingerprint: fp,
        proposed_capacity_bytes: 16 * 1024 * 1024 * 1024,
        grant: None,
        rail_addrs: vec![],
        rdma_destinations: vec![],
    };
    let (coord0, coord1) = std::thread::scope(|s| {
        let t0 = s.spawn(|| TcpRankCoordinator::bootstrap(topo0, &rdv_cfg, h0).unwrap());
        std::thread::sleep(Duration::from_millis(20));
        let t1 = s.spawn(|| TcpRankCoordinator::bootstrap(topo1, &rdv_cfg, h1).unwrap());
        (t0.join().unwrap(), t1.join().unwrap())
    });

    let (_mock, t0, t1) = make_rdma_pair();
    let t0_obs = Arc::clone(&t0);
    let t1_obs = Arc::clone(&t1);

    let m0 = load_rank(0, "engine");
    let m1 = load_rank(1, "engine");
    assert!(m0.embedding_store().is_some());
    assert!(m1.embedding_store().is_none());

    let leader = EngineHandle::start_with_distributed(
        m0,
        NativeTokenizer::byte_fallback(256, vec![0]),
        ChatTemplate::from_authorized_core(
            &VerifiedCore::open(&ingot_path, &trust)
                .unwrap()
                .authorize(&namespace, true)
                .unwrap(),
        )
        .unwrap(),
        None,
        EngineConfig {
            drain_timeout: Duration::from_secs(5),
            ..EngineConfig::default()
        },
        Some(Box::new(coord0)),
        Some(t0 as Arc<dyn CollectiveTransport>),
    )
    .unwrap();
    let follower = EngineHandle::start_with_distributed(
        m1,
        NativeTokenizer::byte_fallback(256, vec![0]),
        ChatTemplate::from_authorized_core(
            &VerifiedCore::open(&ingot_path, &trust)
                .unwrap()
                .authorize(&namespace, true)
                .unwrap(),
        )
        .unwrap(),
        None,
        EngineConfig {
            drain_timeout: Duration::from_secs(5),
            ..EngineConfig::default()
        },
        Some(Box::new(coord1)),
        Some(t1 as Arc<dyn CollectiveTransport>),
    )
    .unwrap();

    let sampling = leader
        .resolve_sampling(Some(0.0), None, None, None, None, None, None)
        .unwrap();
    let (_req_id, mut rx) = leader
        .submit(InferenceRequest {
            prompt_tokens,
            message_cuts: vec![],
            initial_start: OutputStart::Content,
            max_output_tokens: 4,
            sampling,
            core_parameters: vec![],
            cache_salt: None,
            skip_prefix_cache_write: false,
            thinking_token_budget: None,
            disable_tool_parsing: true,
            registered_tool_names: vec![],
            initial_recipient: None,
            seed: 42,
            verbatim: true,
            stops: StopConfig::default(),
            grammar: None,
            image_tensor_bytes: None,
            vision_grid_thw: None,
        })
        .unwrap();

    let mut out_text = String::new();
    let mut got_done = false;
    while let Some(ev) = rx.recv().await {
        match ev {
            StreamEvent::Delta { content, .. } => out_text.push_str(&content),
            StreamEvent::Done { .. } => {
                got_done = true;
                break;
            }
            StreamEvent::Error { message, .. } => panic!("unexpected stream error: {message}"),
        }
    }
    assert!(got_done);
    assert_eq!(
        out_text, "O",
        "both ranks must verify bit-exact 4 MiB embedding rows on Metal 4 GPU and reach consensus"
    );
    assert_eq!(t0_obs.telemetry().registered_external_regions, 1);
    assert_eq!(t1_obs.telemetry().registered_external_regions, 1);
    assert!(
        t0_obs.stats().bytes_transferred >= TOTAL_EMB_BYTES as u64,
        "4 MiB embedding rows must traverse RDMA data plane, got {} B",
        t0_obs.stats().bytes_transferred
    );
    assert!(
        t1_obs.stats().bytes_transferred >= TOTAL_EMB_BYTES as u64,
        "follower must receive 4 MiB embedding rows over RDMA data plane, got {} B",
        t1_obs.stats().bytes_transferred
    );
    assert!(!leader.is_poisoned());
    assert!(!follower.is_poisoned());

    leader.shutdown_drain();
    follower.wait_worker_exit();
    assert!(!leader.is_poisoned());
    assert!(!follower.is_poisoned());
}
