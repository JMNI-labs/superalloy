//! Real Metal 4 end-to-end integration tests for recipe-free Diffusion Contract v4 serving:
//! - Zero-KV diffusion-only ingot (`DIFFUSION_ENCODE -> N * DIFFUSION_DENOISE -> DIFFUSION_DECODE`)
//! - `GET /v1/models` diffusion capability metadata
//! - `POST /v1/images/generations` JSON (`b64_json`) + SSE (`image_generation.progress` & `completed`)
//! - Strict `HTTP 400 unsupported_feature` rejections (unsupported fields + AR endpoints)
//! - `POST /v1/images/edits` (multipart + JSON base64 data URI) through `VISION -> IMAGE_FEATURE_SLOT -> DIFFUSION_ENCODE -> N * DIFFUSION_DENOISE -> DIFFUSION_DECODE` emitting RGBA8 PNG pixels.

mod common;

use std::fs;
use std::io::Cursor;
use std::path::Path;
use std::time::Duration;

use axum::body::Body;
use axum::http::{header, Request, StatusCode};
use ed25519_dalek::SigningKey;
use http_body_util::BodyExt as _;
use image::{ImageFormat, Rgba, RgbaImage};
use serde_json::{json, Value};
use tower::ServiceExt as _;

use superalloy_forge::frontend::{ChatTemplate, NativeTokenizer};
use superalloy_forge::program_format::{
    PipelineSpec, SerializedProgram, SerializedProgramBundle, SymbolicArg, SymbolicOp,
    PROGRAM_BUNDLE_VERSION,
};
use superalloy_forge::server::build_router;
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

use common::{temp_dir, TempCleanup};

/// Minimal MSL 4.1 diffusion test kernels compiled offline into a signed `.mtl4archive`.
const DIFFUSION_FIXTURE_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

// VISION stage for image-edit cores: hashes incoming reference image tensor bytes and stores
// a deterministic non-zero tag into `feature_slots[0]` plus `feature_store[slot]`.
kernel void diffusion_vision_probe(
    device const uchar* image_tensor [[buffer(0)]],
    device const uint* grid_thw [[buffer(1)]],
    device uint* feature_store [[buffer(2)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid != 0u) return;
    uint acc = 0x42u ^ (grid_thw[3] & 0xFFu);
    for (uint i = 0u; i < 64u; ++i) {
        acc = (acc + uint(image_tensor[i])) & 0xFFFFu;
    }
    // Always non-zero alpha seed in [128..250] so RGBA alpha channel is unmistakably GPU-authored.
    feature_store[0] = 128u + (acc % 120u);
}

// DIFFUSION_ENCODE stage: computes prompt token checksum + optional vision feature tag and
// writes conditioning state into `state_rows[slot]`.
// Layout of `state_rows` u32 words:
//   [0]: prompt_sum (& 0xFF)
//   [1]: denoise_step_acc (reset to 0 in encode, incremented by (step_idx + 1) each denoise step)
//   [2]: seed_lo (& 0xFF)
//   [3]: guidance_u8 (uint(guidance_scale * 10.0f) & 0xFF)
//   [4]: vision_alpha_tag (0 for pure T2I, [128..247] for edit)
kernel void diffusion_encode_probe(
    device const uint* prompt_tokens [[buffer(0)]],
    device const uint* query_len [[buffer(1)]],
    device const ulong* seed_buf [[buffer(2)]],
    device const uint* feature_slot_buf [[buffer(3)]],
    device const uint* feature_store [[buffer(4)]],
    device uint* state_rows [[buffer(5)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid != 0u) return;
    uint n = min(query_len[0], 64u);
    uint sum = 0u;
    for (uint i = 0u; i < n; ++i) {
        sum = (sum + prompt_tokens[i]) & 0xFFu;
    }
    state_rows[0] = sum;
    state_rows[1] = 0u;
    state_rows[2] = uint(seed_buf[0] & 0xFFull);
    state_rows[3] = 0u;
    uint fslot = feature_slot_buf[0];
    state_rows[4] = (fslot == 0u) ? feature_store[0] : feature_store[0];
}

// DIFFUSION_DENOISE stage: accumulates (step_index + 1) into `state_rows[1]` and latches
// `guidance_scale` from CoreParameter into `state_rows[3]`.
kernel void diffusion_denoise_probe(
    device const uint* step_idx_buf [[buffer(0)]],
    device const uint* step_cnt_buf [[buffer(1)]],
    device const float* guidance_buf [[buffer(2)]],
    device uint* state_rows [[buffer(3)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid != 0u) return;
    uint step = step_idx_buf[0];
    uint total = step_cnt_buf[0];
    if (step < total) {
        state_rows[1] = (state_rows[1] + (step + 1u)) & 0xFFu;
    }
    uint g_u8 = uint(clamp(guidance_buf[0] * 10.0f + 0.5f, 0.0f, 255.0f));
    state_rows[3] = g_u8;
}

// DIFFUSION_DECODE stage (RGB8, 3 channels): writes deterministic `[H, W, 3]` uint8 pixels
// directly into UMA `MEDIA_OUTPUT_BYTES` using `dims = [W, H, frames, audio_samples]`.
kernel void diffusion_decode_rgb8_probe(
    device const uint* dims_buf [[buffer(0)]],
    device const uint* step_cnt_buf [[buffer(1)]],
    device const uint* state_rows [[buffer(2)]],
    device uchar* media_out [[buffer(3)]],
    uint tid [[thread_position_in_grid]])
{
    uint w = dims_buf[0];
    uint h = dims_buf[1];
    uint npix = w * h;
    if (tid >= npix) return;
    uint x = tid % w;
    uint y = tid / w;
    uint prompt_sum = state_rows[0];
    uint step_acc = state_rows[1];
    uint seed_lo = state_rows[2];
    uint g_u8 = state_rows[3];
    uint total = step_cnt_buf[0];

    uint base = tid * 3u;
    media_out[base + 0u] = uchar((x + total + g_u8) & 0xFFu);
    media_out[base + 1u] = uchar((y + seed_lo) & 0xFFu);
    media_out[base + 2u] = uchar((prompt_sum + step_acc) & 0xFFu);
}

// DIFFUSION_DECODE stage (RGBA8, 4 channels): writes `[H, W, 4]` uint8 pixels including
// the GPU-derived alpha channel from `VISION -> IMAGE_FEATURE_SLOT -> DIFFUSION_ENCODE`.
kernel void diffusion_decode_rgba8_probe(
    device const uint* dims_buf [[buffer(0)]],
    device const uint* step_cnt_buf [[buffer(1)]],
    device const uint* state_rows [[buffer(2)]],
    device uchar* media_out [[buffer(3)]],
    uint tid [[thread_position_in_grid]])
{
    uint w = dims_buf[0];
    uint h = dims_buf[1];
    uint npix = w * h;
    if (tid >= npix) return;
    uint x = tid % w;
    uint y = tid / w;
    uint prompt_sum = state_rows[0];
    uint step_acc = state_rows[1];
    uint seed_lo = state_rows[2];
    uint alpha_tag = state_rows[4];
    uint total = step_cnt_buf[0];

    uint base = tid * 4u;
    media_out[base + 0u] = uchar((x + total) & 0xFFu);
    media_out[base + 1u] = uchar((y + seed_lo) & 0xFFu);
    media_out[base + 2u] = uchar((prompt_sum + step_acc) & 0xFFu);
    media_out[base + 3u] = uchar(alpha_tag & 0xFFu);
}
"#;

fn make_alloc(id: u32, name: &str, class: StorageClass, nbytes: u64, align: u64) -> Allocation {
    Allocation {
        id,
        name: name.to_string(),
        storage_class: class as i32,
        nbytes,
        alignment: align,
        sizing: None,
        relocations: vec![],
    }
}

fn binding(alloc_id: u32, src: ValueSource, indexing: InputIndexing) -> ValueBinding {
    ValueBinding {
        allocation_id: alloc_id,
        byte_offset: 0,
        source: src as i32,
        indexing: indexing as i32,
        value_offset: 0,
        padding: 0,
        core_parameter_index: 0,
        embedding_table_id: 0,
    }
}

fn build_diffusion_ingot(
    dir: &Path,
    supports_edits: bool,
) -> (std::path::PathBuf, PublisherTrustStore, String) {
    let dev = Device::open(0).expect("Metal 4 device required");
    let comp = dev.create_compiler(true).expect("create compiler");
    let lib = comp
        .compile_library(DIFFUSION_FIXTURE_MSL, None)
        .expect("compile diffusion MSL 4.1 fixture");

    let mut pipelines = vec![
        PipelineSpec {
            fn_name: "diffusion_encode_probe".to_string(),
            archive_label: "diffusion_encode_probe".to_string(),
            req_threads_x: 0,
            support_icb: false,
        },
        PipelineSpec {
            fn_name: "diffusion_denoise_probe".to_string(),
            archive_label: "diffusion_denoise_probe".to_string(),
            req_threads_x: 0,
            support_icb: false,
        },
        PipelineSpec {
            fn_name: if supports_edits {
                "diffusion_decode_rgba8_probe".to_string()
            } else {
                "diffusion_decode_rgb8_probe".to_string()
            },
            archive_label: if supports_edits {
                "diffusion_decode_rgba8_probe".to_string()
            } else {
                "diffusion_decode_rgb8_probe".to_string()
            },
            req_threads_x: 0,
            support_icb: false,
        },
    ];
    if supports_edits {
        pipelines.push(PipelineSpec {
            fn_name: "diffusion_vision_probe".to_string(),
            archive_label: "diffusion_vision_probe".to_string(),
            req_threads_x: 0,
            support_icb: false,
        });
    }
    for p in &pipelines {
        let _pso = comp
            .build_pipeline(&lib, &p.fn_name, &p.archive_label, p.req_threads_x, p.support_icb)
            .expect("build diffusion fixture PSO");
    }
    let archive_tmp = dir.join("diffusion.mtl4archive");
    comp.flush_archive(&archive_tmp).expect("flush archive");
    let archive_bytes = fs::read(&archive_tmp).expect("read archive");

    // Allocations:
    // 1: PersistentWeights (16 KiB dummy)
    // 2: executor.frame_index (256 B)
    // 3: executor.submission_sequence (256 B)
    // 4: executor.completion_records (4096 B)
    // 5: scratch.arena (4096 B)
    // 6: retained.prompt_tokens (1024 B)
    // 7: retained.query_length (256 B)
    // 8: retained.seed (256 B)
    // 9: retained.step_index (256 B)
    // 10: retained.step_count (256 B)
    // 11: retained.dims (256 B)
    // 12: retained.guidance_scale (256 B)
    // 13: retained.feature_slot (256 B)
    // 14: retained.feature_store (1024 B)
    // 15: retained.media_out (4096 B — fits both 16x16x4=1024 B and 32x16x3=1536 B)
    // 16: dynamic STATE_ROWS (unit 256 B, max 8)
    // 17: retained.image_tensor (65536 B, edit cores only)
    // 18: retained.vision_grid_thw (256 B, edit cores only)
    let mut allocations = vec![
        make_alloc(1, "weights.dummy", StorageClass::PersistentWeights, 16_384, 16_384),
        make_alloc(2, ALLOC_FRAME_INDEX, StorageClass::RetainedStorage, 256, 256),
        make_alloc(3, ALLOC_SUBMISSION_SEQUENCE, StorageClass::RetainedStorage, 256, 256),
        make_alloc(4, ALLOC_COMPLETION_RECORDS, StorageClass::RetainedStorage, 4096, 256),
        make_alloc(5, "scratch.arena", StorageClass::ScratchArena, 4096, 256),
        make_alloc(6, "retained.prompt_tokens", StorageClass::RetainedStorage, 1024, 256),
        make_alloc(7, "retained.query_length", StorageClass::RetainedStorage, 256, 256),
        make_alloc(8, "retained.seed", StorageClass::RetainedStorage, 256, 256),
        make_alloc(9, "retained.step_index", StorageClass::RetainedStorage, 256, 256),
        make_alloc(10, "retained.step_count", StorageClass::RetainedStorage, 256, 256),
        make_alloc(11, "retained.dims", StorageClass::RetainedStorage, 256, 256),
        make_alloc(12, "retained.guidance_scale", StorageClass::RetainedStorage, 256, 256),
        make_alloc(13, "retained.feature_slot", StorageClass::RetainedStorage, 256, 256),
        make_alloc(14, "retained.feature_store", StorageClass::RetainedStorage, 1024, 256),
        make_alloc(15, "retained.media_out", StorageClass::RetainedStorage, 4096, 256),
        Allocation {
            id: 16,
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
    ];
    if supports_edits {
        allocations.push(make_alloc(
            17,
            "retained.image_tensor",
            StorageClass::RetainedStorage,
            65_536,
            256,
        ));
        allocations.push(make_alloc(
            18,
            "retained.vision_grid_thw",
            StorageClass::RetainedStorage,
            256,
            256,
        ));
    }

    let buckets = if supports_edits {
        vec![MediaBucketSpec {
            bucket_index: 0,
            label: "16x16".to_string(),
            width: 16,
            height: 16,
            frames: 1,
            fps_numerator: 0,
            fps_denominator: 0,
            audio_sample_rate_hz: 0,
            audio_channels: 0,
            audio_samples: 0,
            visual_output_bytes: 16 * 16 * 4,
            audio_output_bytes: 0,
            required_state_row_bytes: 256,
        }]
    } else {
        vec![
            MediaBucketSpec {
                bucket_index: 0,
                label: "16x16".to_string(),
                width: 16,
                height: 16,
                frames: 1,
                fps_numerator: 0,
                fps_denominator: 0,
                audio_sample_rate_hz: 0,
                audio_channels: 0,
                audio_samples: 0,
                visual_output_bytes: 16 * 16 * 3,
                audio_output_bytes: 0,
                required_state_row_bytes: 256,
            },
            MediaBucketSpec {
                bucket_index: 1,
                label: "32x16".to_string(),
                width: 32,
                height: 16,
                frames: 1,
                fps_numerator: 0,
                fps_denominator: 0,
                audio_sample_rate_hz: 0,
                audio_channels: 0,
                audio_samples: 0,
                visual_output_bytes: 32 * 16 * 3,
                audio_output_bytes: 0,
                required_state_row_bytes: 256,
            },
        ]
    };

    let mut graphs = Vec::new();
    let mut programs = Vec::new();

    if supports_edits {
        graphs.push(GraphContract {
            name: "vision_p16".to_string(),
            kind: ProgramKind::Vision as i32,
            batch_capacity: 1,
            token_capacity: 16,
            prefill_capacity: 0,
            draft_tokens: None,
            verify_tokens: None,
            packed_token_capacity: 16,
            state_rows_per_request: 1,
            inputs: vec![
                binding(17, ValueSource::ImageTensor, InputIndexing::Scalar),
                binding(18, ValueSource::VisionGridThw, InputIndexing::Scalar),
            ],
            state: vec![],
            draft_cursor: None,
            embedding_tables: vec![],
            tuned_bindings: vec![],
            arg_bindings: vec![],
            media_bucket_index: None,
            patch_target: String::new(),
        });
        programs.push(SerializedProgram {
            name: "vision_p16".to_string(),
            ops: vec![SymbolicOp::ComputeDispatch {
                pipeline_idx: 3,
                grid: [1, 1, 1],
                tg: [1, 1, 1],
                tg_mem_bytes: 0,
                barrier_before: 0,
                bindings: vec![
                    SymbolicArg::BufferOffset {
                        slot: 0,
                        allocation_id: 17,
                        byte_offset: 0,
                    },
                    SymbolicArg::BufferOffset {
                        slot: 1,
                        allocation_id: 18,
                        byte_offset: 0,
                    },
                    SymbolicArg::BufferOffset {
                        slot: 2,
                        allocation_id: 14,
                        byte_offset: 0,
                    },
                ],
            }],
        });
    }

    for b in &buckets {
        let bi = b.bucket_index;
        let enc_name = format!("diffusion_encode_b{bi}");
        let den_name = format!("diffusion_denoise_b{bi}");
        let dec_name = format!("diffusion_decode_b{bi}");

        let mut enc_inputs = vec![
            binding(6, ValueSource::PromptToken, InputIndexing::Scalar),
            binding(7, ValueSource::QueryLength, InputIndexing::Scalar),
            binding(8, ValueSource::DiffusionSeed, InputIndexing::Scalar),
        ];
        if supports_edits {
            enc_inputs.push(binding(13, ValueSource::ImageFeatureSlot, InputIndexing::Scalar));
        }

        graphs.push(GraphContract {
            name: enc_name.clone(),
            kind: ProgramKind::DiffusionEncode as i32,
            batch_capacity: 1,
            token_capacity: 64,
            prefill_capacity: 64,
            draft_tokens: None,
            verify_tokens: None,
            packed_token_capacity: 0,
            state_rows_per_request: 1,
            inputs: enc_inputs,
            state: vec![],
            draft_cursor: None,
            embedding_tables: vec![],
            tuned_bindings: vec![],
            arg_bindings: vec![],
            media_bucket_index: Some(bi),
            patch_target: String::new(),
        });
        programs.push(SerializedProgram {
            name: enc_name,
            ops: vec![SymbolicOp::ComputeDispatch {
                pipeline_idx: 0,
                grid: [1, 1, 1],
                tg: [1, 1, 1],
                tg_mem_bytes: 0,
                barrier_before: 0,
                bindings: vec![
                    SymbolicArg::BufferOffset { slot: 0, allocation_id: 6, byte_offset: 0 },
                    SymbolicArg::BufferOffset { slot: 1, allocation_id: 7, byte_offset: 0 },
                    SymbolicArg::BufferOffset { slot: 2, allocation_id: 8, byte_offset: 0 },
                    SymbolicArg::BufferOffset { slot: 3, allocation_id: 13, byte_offset: 0 },
                    SymbolicArg::BufferOffset { slot: 4, allocation_id: 14, byte_offset: 0 },
                    SymbolicArg::BufferOffset { slot: 5, allocation_id: 16, byte_offset: 0 },
                ],
            }],
        });

        let mut guidance_binding = binding(12, ValueSource::CoreParameter, InputIndexing::Scalar);
        guidance_binding.core_parameter_index = 0;

        let latent_tokens = (b.width * b.height / 64).max(4) as u64;
        graphs.push(GraphContract {
            name: den_name.clone(),
            kind: ProgramKind::DiffusionDenoise as i32,
            batch_capacity: 1,
            token_capacity: latent_tokens,
            prefill_capacity: 0,
            draft_tokens: None,
            verify_tokens: None,
            packed_token_capacity: 0,
            state_rows_per_request: 1,
            inputs: vec![
                binding(9, ValueSource::DiffusionStepIndex, InputIndexing::Scalar),
                binding(10, ValueSource::DiffusionStepCount, InputIndexing::Scalar),
                guidance_binding,
            ],
            state: vec![],
            draft_cursor: None,
            embedding_tables: vec![],
            tuned_bindings: vec![],
            arg_bindings: vec![],
            media_bucket_index: Some(bi),
            patch_target: String::new(),
        });
        programs.push(SerializedProgram {
            name: den_name,
            ops: vec![SymbolicOp::ComputeDispatch {
                pipeline_idx: 1,
                grid: [1, 1, 1],
                tg: [1, 1, 1],
                tg_mem_bytes: 0,
                barrier_before: 0,
                bindings: vec![
                    SymbolicArg::BufferOffset { slot: 0, allocation_id: 9, byte_offset: 0 },
                    SymbolicArg::BufferOffset { slot: 1, allocation_id: 10, byte_offset: 0 },
                    SymbolicArg::BufferOffset { slot: 2, allocation_id: 12, byte_offset: 0 },
                    SymbolicArg::BufferOffset { slot: 3, allocation_id: 16, byte_offset: 0 },
                ],
            }],
        });

        let npix = b.width * b.height;
        graphs.push(GraphContract {
            name: dec_name.clone(),
            kind: ProgramKind::DiffusionDecode as i32,
            batch_capacity: 1,
            token_capacity: latent_tokens,
            prefill_capacity: 0,
            draft_tokens: None,
            verify_tokens: None,
            packed_token_capacity: 0,
            state_rows_per_request: 1,
            inputs: vec![
                binding(11, ValueSource::DiffusionDims, InputIndexing::Scalar),
                binding(10, ValueSource::DiffusionStepCount, InputIndexing::Scalar),
                binding(15, ValueSource::MediaOutputBytes, InputIndexing::Scalar),
            ],
            state: vec![],
            draft_cursor: None,
            embedding_tables: vec![],
            tuned_bindings: vec![],
            arg_bindings: vec![],
            media_bucket_index: Some(bi),
            patch_target: String::new(),
        });
        programs.push(SerializedProgram {
            name: dec_name,
            ops: vec![SymbolicOp::ComputeDispatch {
                pipeline_idx: 2,
                grid: [npix.div_ceil(32), 1, 1],
                tg: [32, 1, 1],
                tg_mem_bytes: 0,
                barrier_before: 0,
                bindings: vec![
                    SymbolicArg::BufferOffset { slot: 0, allocation_id: 11, byte_offset: 0 },
                    SymbolicArg::BufferOffset { slot: 1, allocation_id: 10, byte_offset: 0 },
                    SymbolicArg::BufferOffset { slot: 2, allocation_id: 16, byte_offset: 0 },
                    SymbolicArg::BufferOffset { slot: 3, allocation_id: 15, byte_offset: 0 },
                ],
            }],
        });
    }

    let bundle = SerializedProgramBundle {
        version: PROGRAM_BUNDLE_VERSION,
        pipelines,
        programs,
    };
    let bundle_bytes = bundle.to_bytes().expect("serialize bundle");
    let enc_archive =
        encode_executable(1, ExecutableKind::Mtl4Archive, &archive_bytes).expect("encode archive");
    let enc_prog =
        encode_executable(2, ExecutableKind::Program, &bundle_bytes).expect("encode program");

    let weight_buf = vec![0xA5u8; 16_384];
    let weight_id = sha256_bytes(&weight_buf);

    let vision = if supports_edits {
        VisionCapacity {
            feature_slots: 4,
            features_per_request: 1,
            max_images: 1,
            patches_per_feature: 16,
            patch_capacities: vec![16],
            patch_size: 8,
            image_token_id: 254,
            image_newline_token_id: 255,
            image_end_token_id: 0,
        }
    } else {
        VisionCapacity {
            feature_slots: 0,
            features_per_request: 0,
            max_images: 0,
            patches_per_feature: 0,
            patch_capacities: vec![],
            patch_size: 0,
            image_token_id: 0,
            image_newline_token_id: 0,
            image_end_token_id: 0,
        }
    };

    let frontend = FrontendContract {
        tools: None,
        reasoning: None,
        image_preprocessor: supports_edits.then_some(ImagePreprocessorKind::StandardRgbResize as i32),
        image_layout: supports_edits.then_some(ImageLayoutKind::PatchFlatNhwc as i32),
        position_dimensions: 1,
        assistant_marker: String::new(),
        message_end_markers: vec![],
        supported_reasoning_efforts: vec![],
        default_reasoning_effort: String::new(),
    };

    let model_id = if supports_edits {
        "diffusion-edit-metal4-v1"
    } else {
        "diffusion-t2i-metal4-v1"
    };

    let serving = ServingContract {
        model_id: model_id.to_string(),
        identity: model_id.to_string(),
        execution_abi: 6,
        model_contract_version: 4,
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
            top_k: 0,
            top_p: 0.95,
            min_p: 0.0,
            repetition_penalty: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            ranges: None,
        }),
        vision: Some(vision),
        frontend: Some(frontend),
        cache_geometry: Some(CacheGeometry {
            page_tokens: 0,
            planes: vec![],
            row_plane_name: "continuation.rows".to_string(),
            row_bytes: 256,
        }),
        continuation: Some(ContinuationLayout {
            row_bytes: 256,
            regions: vec![StateRegion {
                name: "diffusion.state".to_string(),
                offset_bytes: 0,
                size_bytes: 256,
            }],
            state_rows_per_request: 1,
        }),
        max_active: 2,
        max_sequence_tokens: 64,
        prefill_chunk_size: 64,
        page_tokens: 0,
        completion_token_capacity: 8,
        reserve_bytes: None,
        embedding_tables: vec![],
        graphs,
        startup_tuning: vec![],
        tensors: vec![],
        core_parameters: vec![CoreParameterSpec {
            name: "guidance_scale".to_string(),
            default_value: 3.5,
            min_value: 1.0,
            max_value: 12.0,
            affects_prefix_cache: false,
            parameter_index: 0,
        }],
        speculative: None,
        diffusion: Some(DiffusionContract {
            modality: MediaModality::Image as i32,
            iterations: Some(IterationBounds {
                min_steps: 1,
                default_steps: 4,
                max_steps: 16,
            }),
            pixel_format: if supports_edits {
                MediaPixelFormat::Rgba8 as i32
            } else {
                MediaPixelFormat::Rgb8 as i32
            },
            audio_format: AudioPcmFormat::Unspecified as i32,
            default_bucket_index: 0,
            buckets,
            max_batch_outputs: 2,
            supports_edits,
            supports_mask: false,
            supports_negative_prompt: false,
            max_reference_media: if supports_edits { 1 } else { 0 },
            max_reference_media_bytes: if supports_edits { 4 * 1024 * 1024 } else { 0 },
            requires_text_encoder: true,
            supported_output_formats: vec!["png".to_string(), "jpeg".to_string(), "webp".to_string()],
            default_output_format: "png".to_string(),
        }),
        adapter: None,
        adapter_base_spans: Vec::new(),
        tiered_slabs: Vec::new(),
        slab_staging_allocation_ids: Vec::new(),
    };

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
                    nbytes: weight_buf.len() as u64,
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
        core_id: vec![if supports_edits { 0x72 } else { 0x71 }; 32],
        model_identity: model_id.to_string(),
        hardware_identity: "apple10".to_string(),
        publisher: Some(PublisherMetadata {
            namespace: namespace.clone(),
            official_source: format!("https://example.invalid/superalloy-test/{model_id}"),
            development: true,
            license_name: "Apache-2.0".to_string(),
            license_link: "https://www.apache.org/licenses/LICENSE-2.0".to_string(),
            ranks: 1,
        }),
        payloads: vec![],
        deployments: vec![],
        assets: vec![],
    };

    let sk = SigningKey::from_bytes(&[0x53; 32]);
    let pk = sk.verifying_key().to_bytes();
    let protected =
        sign_protected_core(&sk, core_body, vec![(dep_body, vec![rank_body])])
            .expect("sign diffusion ingot");

    let ingot_path = dir.join("model.safetensors");
    write_packed_ingot(
        &ingot_path,
        &protected,
        vec!["apple10-tp1".to_string()],
        &[
            NamedPayload {
                payload_id: weight_id,
                directory_rel_path: String::new(),
                packed_tensor_name: "weights.dummy".to_string(),
                bytes: &weight_buf,
            },
            NamedPayload {
                payload_id: enc_archive.payload_id,
                directory_rel_path: String::new(),
                packed_tensor_name: "exec.mtl4archive".to_string(),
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
    .expect("write packed diffusion ingot");

    let mut trust = PublisherTrustStore::new();
    trust
        .add_profile(PublisherProfile {
            name: "Diffusion Test".to_string(),
            namespace: namespace.clone(),
            public_key: pk,
            development: true,
        })
        .expect("trust profile");

    (ingot_path, trust, namespace)
}

fn b64_decode(input: &str) -> Vec<u8> {
    fn val(b: u8) -> Option<u8> {
        match b {
            b'A'..=b'Z' => Some(b - b'A'),
            b'a'..=b'z' => Some(b - b'a' + 26),
            b'0'..=b'9' => Some(b - b'0' + 52),
            b'+' => Some(62),
            b'/' => Some(63),
            _ => None,
        }
    }
    let clean: Vec<u8> = input
        .bytes()
        .filter(|b| !b.is_ascii_whitespace())
        .collect();
    assert_eq!(clean.len() % 4, 0);
    let mut out = Vec::with_capacity((clean.len() / 4) * 3);
    for chunk in clean.chunks_exact(4) {
        let a = val(chunk[0]).unwrap();
        let b = val(chunk[1]).unwrap();
        out.push((a << 2) | (b >> 4));
        if chunk[2] != b'=' {
            let c = val(chunk[2]).unwrap();
            out.push((b << 4) | (c >> 2));
            if chunk[3] != b'=' {
                let d = val(chunk[3]).unwrap();
                out.push((c << 6) | d);
            }
        }
    }
    out
}

fn b64_encode(bytes: &[u8]) -> String {
    const LUT: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = u32::from(chunk[0]);
        let b1 = if chunk.len() > 1 { u32::from(chunk[1]) } else { 0 };
        let b2 = if chunk.len() > 2 { u32::from(chunk[2]) } else { 0 };
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(LUT[((n >> 18) & 63) as usize] as char);
        out.push(LUT[((n >> 12) & 63) as usize] as char);
        out.push(if chunk.len() > 1 { LUT[((n >> 6) & 63) as usize] as char } else { '=' });
        out.push(if chunk.len() > 2 { LUT[(n & 63) as usize] as char } else { '=' });
    }
    out
}

fn make_test_png_bytes(w: u32, h: u32) -> Vec<u8> {
    let mut img = RgbaImage::new(w, h);
    for y in 0..h {
        for x in 0..w {
            img.put_pixel(
                x,
                y,
                Rgba([
                    ((x * 11 + 3) & 0xFF) as u8,
                    ((y * 13 + 7) & 0xFF) as u8,
                    (((x + y) * 5) & 0xFF) as u8,
                    255,
                ]),
            );
        }
    }
    let mut out = Vec::new();
    img.write_to(&mut Cursor::new(&mut out), ImageFormat::Png)
        .expect("encode input PNG");
    out
}

#[tokio::test]
async fn e2e_metal4_diffusion_only_generations_json_and_sse() {
    let dir = temp_dir("diffusion_t2i");
    let _cleanup = TempCleanup(dir.clone());
    let (ingot_path, trust, namespace) = build_diffusion_ingot(&dir, false);

    let verified = VerifiedCore::open(&ingot_path, &trust).expect("open diffusion ingot");
    let auth = verified
        .authorize(&namespace, true)
        .expect("authorize diffusion ingot");
    let model = NativeModel::load(
        &auth,
        ModelLoadConfig {
            verify_weights: true,
            memory_limit: Some(superalloy_forge::MemoryLimit::Bytes(2 * 1024 * 1024 * 1024)),
            ..ModelLoadConfig::default()
        },
    )
    .expect("load zero-KV diffusion-only NativeModel on Metal 4");
    assert!(model.serving_contract().is_diffusion_only());

    let template = ChatTemplate::from_authorized_core(&auth).expect("template");
    let engine = EngineHandle::start(
        model,
        NativeTokenizer::byte_fallback(256, vec![0]),
        template,
        None,
        EngineConfig {
            drain_timeout: Duration::from_secs(5),
            ..EngineConfig::default()
        },
    )
    .expect("start diffusion EngineHandle");
    let app = build_router(engine.clone());

    // 1. GET /v1/models advertises diffusion metadata cleanly.
    let resp = app
        .clone()
        .oneshot(Request::builder().uri("/v1/models").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let models_json: Value =
        serde_json::from_slice(&resp.into_body().collect().await.unwrap().to_bytes()).unwrap();
    let sa = &models_json["data"][0]["superalloy"];
    assert_eq!(sa["image_generation"], json!(true));
    assert_eq!(sa["image_editing"], json!(false));
    assert_eq!(sa["resolutions"], json!(["16x16", "32x16"]));
    assert_eq!(sa["iteration_bounds"]["default_steps"], json!(4));

    // 2. POST /v1/images/generations JSON (`b64_json`) on real Metal 4 GPU.
    let prompt = "apple silicon";
    let prompt_sum: u32 = prompt.bytes().map(u32::from).sum::<u32>() & 0xFF;
    let req_body = json!({
        "prompt": prompt,
        "size": "16x16",
        "steps": 4,
        "seed": 1337,
        "guidance_scale": 4.2,
        "output_format": "png",
        "response_format": "b64_json"
    });
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/images/generations")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(req_body.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let gen_json: Value =
        serde_json::from_slice(&resp.into_body().collect().await.unwrap().to_bytes()).unwrap();
    let b64 = gen_json["data"][0]["b64_json"].as_str().expect("b64_json");
    let png_bytes = b64_decode(b64);
    let img = image::load_from_memory(&png_bytes).expect("decode PNG").to_rgb8();
    assert_eq!(img.dimensions(), (16, 16));

    // Verify exact GPU-computed pixel values:
    // step_acc = 1 + 2 + 3 + 4 = 10, g_u8 = round(4.2 * 10) = 42, seed_lo = 1337 & 0xFF = 57.
    let expected_step_acc = 10u32;
    let expected_g = 42u32;
    let expected_seed_lo = 1337u32 & 0xFF;

    // 2b. POST /v1/images/generations with n=2 returns 2 distinct GPU-rendered images (seed & seed+1).
    let req_n2 = json!({
        "prompt": prompt,
        "size": "16x16",
        "steps": 4,
        "seed": 1337,
        "n": 2,
        "guidance_scale": 4.2,
        "output_format": "png"
    });
    let resp_n2 = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/images/generations")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(req_n2.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp_n2.status(), StatusCode::OK);
    let gen_n2: Value =
        serde_json::from_slice(&resp_n2.into_body().collect().await.unwrap().to_bytes()).unwrap();
    let arr_n2 = gen_n2["data"].as_array().expect("data array");
    assert_eq!(arr_n2.len(), 2, "n=2 must return 2 images");
    let img0 = image::load_from_memory(&b64_decode(arr_n2[0]["b64_json"].as_str().unwrap()))
        .expect("decode img0")
        .to_rgb8();
    let img1 = image::load_from_memory(&b64_decode(arr_n2[1]["b64_json"].as_str().unwrap()))
        .expect("decode img1")
        .to_rgb8();
    assert_eq!(img0.get_pixel(0, 0).0[1], (expected_seed_lo & 0xFF) as u8);
    assert_eq!(img1.get_pixel(0, 0).0[1], ((expected_seed_lo + 1) & 0xFF) as u8);

    // 2c. SSE streaming with n=2 fails closed with HTTP 400 unsupported_feature.
    let req_n2_sse = json!({
        "prompt": prompt,
        "size": "16x16",
        "steps": 4,
        "n": 2,
        "stream": true
    });
    let resp_n2_sse = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/images/generations")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(req_n2_sse.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp_n2_sse.status(), StatusCode::BAD_REQUEST);
    for y in 0..16u32 {
        for x in 0..16u32 {
            let px = img.get_pixel(x, y);
            assert_eq!(px[0], ((x + 4 + expected_g) & 0xFF) as u8);
            assert_eq!(px[1], ((y + expected_seed_lo) & 0xFF) as u8);
            assert_eq!(px[2], ((prompt_sum + expected_step_acc) & 0xFF) as u8);
        }
    }

    // 3. POST /v1/images/generations SSE (`stream: true`) on bucket 1 (`32x16`, 3 steps).
    let sse_body = json!({
        "prompt": "hi",
        "size": "32x16",
        "steps": 3,
        "seed": 7,
        "stream": true
    });
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/images/generations")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(sse_body.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let sse_text = String::from_utf8(
        resp.into_body().collect().await.unwrap().to_bytes().to_vec(),
    )
    .unwrap();
    let mut progress_steps = Vec::new();
    let mut completed_b64: Option<String> = None;
    for block in sse_text.split("\n\n") {
        let mut ev_name = "";
        let mut data_line = "";
        for line in block.lines() {
            if let Some(v) = line.strip_prefix("event:") {
                ev_name = v.trim();
            } else if let Some(v) = line.strip_prefix("data:") {
                data_line = v.trim();
            }
        }
        if ev_name == "image_generation.progress" {
            let v: Value = serde_json::from_str(data_line).unwrap();
            if v["stage"] == "denoise" {
                progress_steps.push(v["step"].as_u64().unwrap());
            }
        } else if ev_name == "image_generation.completed" {
            let v: Value = serde_json::from_str(data_line).unwrap();
            completed_b64 = v["b64_json"].as_str().map(str::to_string);
        }
    }
    assert_eq!(progress_steps, vec![1, 2, 3], "expected 3 denoise SSE progress events");
    let sse_png = b64_decode(completed_b64.as_deref().expect("completed b64_json"));
    let sse_img = image::load_from_memory(&sse_png).expect("decode SSE PNG").to_rgb8();
    assert_eq!(sse_img.dimensions(), (32, 16));
    let hi_sum: u32 = "hi".bytes().map(u32::from).sum::<u32>() & 0xFF;
    // Default guidance_scale=3.5 -> g_u8=35; step_acc=1+2+3=6.
    let p00 = sse_img.get_pixel(5, 9);
    assert_eq!(p00[0], ((5 + 3 + 35) & 0xFF) as u8);
    assert_eq!(p00[1], ((9 + 7) & 0xFF) as u8);
    assert_eq!(p00[2], ((hi_sum + 6) & 0xFF) as u8);

    // 4. Strict HTTP 400 `unsupported_feature` checks.
    for bad_payload in [
        json!({"prompt": "x", "negative_prompt": "blurry"}),
        json!({"prompt": "x", "partial_images": 1}),
        json!({"prompt": "x", "quality": "hd"}),
    ] {
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/images/generations")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(bad_payload.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        let err_json: Value =
            serde_json::from_slice(&resp.into_body().collect().await.unwrap().to_bytes()).unwrap();
        assert_eq!(err_json["error"]["code"], json!("unsupported_feature"));
    }

    // 5. Direct-in-chat ("Nano Banana") POST /v1/chat/completions on image diffusion-only core
    //    works for both JSON (`stream: false`) and SSE (`stream: true`), returning inline PNG
    //    markdown (`![Generated image](data:image/png;base64,...)`), while `/v1/completions`
    //    still returns HTTP 400 `unsupported_feature`.
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "messages": [{"role": "user", "content": "a red apple"}],
                        "seed": 42,
                        "stream": false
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
    let chat_content = chat_json["choices"][0]["message"]["content"]
        .as_str()
        .expect("chat completion markdown image content");
    assert!(
        chat_content.starts_with("![Generated image](data:image/png;base64,"),
        "unexpected chat content: {chat_content}"
    );
    assert_eq!(chat_json["choices"][0]["finish_reason"], json!("stop"));

    // Streaming SSE `/v1/chat/completions` (`stream: true`, Open WebUI default) emits markdown chunk + [DONE].
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "messages": [{"role": "user", "content": "a red apple"}],
                        "seed": 42,
                        "stream": true
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let sse_chat = String::from_utf8(
        resp.into_body()
            .collect()
            .await
            .unwrap()
            .to_bytes()
            .to_vec(),
    )
    .unwrap();
    assert!(sse_chat.contains("![Generated image](data:image/png;base64,"));
    assert!(sse_chat.contains("\"finish_reason\":\"stop\""));
    assert!(sse_chat.contains("data: [DONE]"));

    // Text-only `/v1/completions` still returns HTTP 400 `unsupported_feature`.
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(json!({"prompt": "hi"}).to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);

    assert!(!engine.is_poisoned());
    engine.shutdown_drain();
}

#[tokio::test]
async fn e2e_metal4_diffusion_image_edits_vision_feature_slot_rgba() {
    let dir = temp_dir("diffusion_edit_rgba");
    let _cleanup = TempCleanup(dir.clone());
    let (ingot_path, trust, namespace) = build_diffusion_ingot(&dir, true);

    let verified = VerifiedCore::open(&ingot_path, &trust).expect("open diffusion edit ingot");
    let auth = verified
        .authorize(&namespace, true)
        .expect("authorize diffusion edit ingot");
    let model = NativeModel::load(
        &auth,
        ModelLoadConfig {
            verify_weights: true,
            memory_limit: Some(superalloy_forge::MemoryLimit::Bytes(2 * 1024 * 1024 * 1024)),
            ..ModelLoadConfig::default()
        },
    )
    .expect("load diffusion edit NativeModel on Metal 4");
    let template = ChatTemplate::from_authorized_core(&auth).expect("template");
    let engine = EngineHandle::start(
        model,
        NativeTokenizer::byte_fallback(256, vec![0]),
        template,
        None,
        EngineConfig {
            drain_timeout: Duration::from_secs(5),
            ..EngineConfig::default()
        },
    )
    .expect("start diffusion edit EngineHandle");
    let app = build_router(engine.clone());

    let input_png = make_test_png_bytes(32, 32);

    // 1. Multipart/form-data upload to POST /v1/images/edits.
    let boundary = "----SuperalloyDiffusionTestBoundary";
    let mut mp_body = Vec::new();
    mp_body.extend_from_slice(
        format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"prompt\"\r\n\r\nmake glass\r\n\
             --{boundary}\r\nContent-Disposition: form-data; name=\"steps\"\r\n\r\n2\r\n\
             --{boundary}\r\nContent-Disposition: form-data; name=\"seed\"\r\n\r\n19\r\n\
             --{boundary}\r\nContent-Disposition: form-data; name=\"image\"; filename=\"ref.png\"\r\nContent-Type: image/png\r\n\r\n"
        )
        .as_bytes(),
    );
    mp_body.extend_from_slice(&input_png);
    mp_body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());

    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/images/edits")
                .header(
                    header::CONTENT_TYPE,
                    format!("multipart/form-data; boundary={boundary}"),
                )
                .body(Body::from(mp_body))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let edit_json: Value =
        serde_json::from_slice(&resp.into_body().collect().await.unwrap().to_bytes()).unwrap();
    let out_png_mp = b64_decode(edit_json["data"][0]["b64_json"].as_str().unwrap());
    let img_mp = image::load_from_memory(&out_png_mp)
        .expect("decode RGBA PNG")
        .to_rgba8();
    assert_eq!(img_mp.dimensions(), (16, 16));
    let prompt_sum: u32 = "make glass".bytes().map(u32::from).sum::<u32>() & 0xFF;
    // step_acc = 1 + 2 = 3; alpha comes strictly from GPU `diffusion_vision_probe` in [128..247]!
    let alpha_mp = img_mp.get_pixel(0, 0)[3];
    assert!(
        (128..=247).contains(&alpha_mp),
        "expected VISION->IMAGE_FEATURE_SLOT alpha in [128..=247], got {alpha_mp}"
    );
    for y in 0..16u32 {
        for x in 0..16u32 {
            let px = img_mp.get_pixel(x, y);
            assert_eq!(px[0], ((x + 2) & 0xFF) as u8);
            assert_eq!(px[1], ((y + 19) & 0xFF) as u8);
            assert_eq!(px[2], ((prompt_sum + 3) & 0xFF) as u8);
            assert_eq!(px[3], alpha_mp);
        }
    }

    // 2. JSON data-URI upload to POST /v1/images/edits produces identical deterministic RGBA pixels.
    let data_uri = format!("data:image/png;base64,{}", b64_encode(&input_png));
    let json_edit = json!({
        "prompt": "make glass",
        "steps": 2,
        "seed": 19,
        "image": data_uri
    });
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/images/edits")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(json_edit.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let edit_json2: Value =
        serde_json::from_slice(&resp.into_body().collect().await.unwrap().to_bytes()).unwrap();
    let out_png_json = b64_decode(edit_json2["data"][0]["b64_json"].as_str().unwrap());
    let img_json = image::load_from_memory(&out_png_json)
        .expect("decode JSON edit RGBA PNG")
        .to_rgba8();
    assert_eq!(img_json, img_mp, "multipart and JSON edits must be bit-identical");

    // 3. Multi-turn conversational edit via POST /v1/chat/completions automatically carries forward
    //    the prior assistant turn's inline markdown image (`data:image/png;base64,...`) into the
    //    Vision edit pipeline and produces bit-identical RGBA pixels.
    let chat_edit = json!({
        "messages": [
            {"role": "user", "content": "create an object"},
            {"role": "assistant", "content": format!("![Generated image]({data_uri})")},
            {"role": "user", "content": "make glass"}
        ],
        "seed": 19,
        "stream": false
    });
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(chat_edit.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let chat_edit_json: Value =
        serde_json::from_slice(&resp.into_body().collect().await.unwrap().to_bytes()).unwrap();
    let chat_md = chat_edit_json["choices"][0]["message"]["content"]
        .as_str()
        .expect("chat edit markdown content");
    let b64_start = chat_md
        .find("base64,")
        .expect("markdown image data URI")
        + "base64,".len();
    let b64_end = chat_md[b64_start..].find(')').expect("closing paren") + b64_start;
    let out_png_chat = b64_decode(&chat_md[b64_start..b64_end]);
    let img_chat_edit = image::load_from_memory(&out_png_chat)
        .expect("decode chat edit RGBA PNG")
        .to_rgba8();
    // Chat completion uses the core's default_steps (4) while carrying forward the exact same
    // Vision reference image (`alpha == alpha_mp`, `R = x + 4`, `G = y + 19`).
    for y in 0..16u32 {
        for x in 0..16u32 {
            let px = img_chat_edit.get_pixel(x, y);
            assert_eq!(px[0], ((x + 4) & 0xFF) as u8);
            assert_eq!(px[1], ((y + 19) & 0xFF) as u8);
            assert_eq!(px[3], alpha_mp, "carried-over markdown image must match Vision alpha");
        }
    }

    assert!(!engine.is_poisoned());
    engine.shutdown_drain();
}
