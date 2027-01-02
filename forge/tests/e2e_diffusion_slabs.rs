//! Real Metal 4 hardware E2E test for orthogonal tiered-slab weight streaming:
//! 1. Validates `ServingContract` with orthogonal `tiered_slabs` (tag 27),
//!    `slab_staging_allocation_ids` (tag 28), and `ValueSource::TieredSlabSlot` (63)
//!    alongside Contract v4 `DiffusionContract` (tag 24), including Protobuf round-trip.
//! 2. Creates 5 real 16 KiB-aligned external slab files on disk and verifies:
//!    - Lazy default startup (`verify_on_open == false`) + explicit `verify_all_slabs()`
//!    - Default `resident_slab_count == None` honors `pin_resident == true`, while explicit
//!      `Some(0)` pins 0 slabs and `Some(cap)` enforces a strict UMA cap
//!    - Opt-in `verify_on_stream == true` tamper rejection (`ForgeError::Contract`)
//!    - RAII `SlabBufferView` slot lease guard + `drop`
//! 3. Compiles an MSL 4.1 kernel offline into a fat `MTL4Archive`, reloads zero-JIT via `Archive`,
//!    and streams slabs via overlapped `prefetch_slab` / `acquire_slab` / `drop` across
//!    3 iterations × 5 layers, verifying exact FP32 parity against CPU reference!

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::AtomicU64;
use std::sync::Arc;
use std::time::Duration;

use ed25519_dalek::SigningKey;
use prost::Message;
use sha2::{Digest, Sha256};
use superalloy_flux::PAGE_SIZE_BYTES;
use superalloy_forge::program_format::{
    PipelineSpec, SerializedProgram, SerializedProgramBundle, SymbolicArg, SymbolicOp,
    PROGRAM_BUNDLE_VERSION,
};
use superalloy_forge::{
    ForgeError, ModelLoadConfig, NativeModel, PipeliningContext, PoisonState, ProgramExecutor,
    TieredSlabConfig, TieredSlabStore, ALLOC_COMPLETION_RECORDS, ALLOC_FRAME_INDEX,
    ALLOC_SUBMISSION_SEQUENCE, SLAB_PING_PONG_SLOTS,
};
use superalloy_ingot::proto::{
    Allocation, AudioPcmFormat, CacheGeometry, ContinuationLayout, CoreBody,
    DefaultSamplingParameters, DeploymentBody, DiffusionContract, DynamicCapacityGroup,
    DynamicSizing, ExecutableKind, FrontendContract, GraphContract, InputIndexing, IterationBounds,
    MediaBucketSpec, MediaModality, MediaPixelFormat, PagePlane, PayloadDescriptor, ProgramKind,
    PublisherMetadata, RankBody, ServingContract, StateRegion, StorageClass, TieredSlabDesc,
    ValueBinding, ValueSource, VisionCapacity, VocabContract,
};
use superalloy_ingot::{
    encode_executable, sign_protected_core, write_packed_ingot, NamedPayload, PreparedContract,
    PublisherProfile, PublisherTrustStore, VerifiedCore, SUPPORTED_PAYLOAD_FORMAT_VERSION,
};
use superalloy_quench::{ArgBinding, BarrierMode, Buffer, Device, Program};

const LAYER_ACCUM_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

// Linear layer accumulate: out[i] = in[i] + slab_weight[i] * scale
kernel void tiered_slab_layer_f32(
    device const float* state_in    [[buffer(0)]],
    device const float* slab_weight [[buffer(1)]],
    device float* state_out         [[buffer(2)]],
    constant float4& params         [[buffer(3)]], // x = scale, y = count
    uint gid                        [[thread_position_in_grid]])
{
    uint n = (uint)params.y;
    if (gid >= n) return;
    state_out[gid] = state_in[gid] + slab_weight[gid] * params.x;
}
"#;

fn make_temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "superalloy_e2e_tiered_slabs_{tag}_{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn scalar_binding(alloc_id: u32, source: ValueSource) -> ValueBinding {
    ValueBinding {
        allocation_id: alloc_id,
        byte_offset: 0,
        source: source as i32,
        indexing: InputIndexing::Scalar as i32,
        value_offset: 0,
        padding: 0,
        core_parameter_index: 0,
        embedding_table_id: 0,
    }
}

#[test]
fn e2e_metal4_orthogonal_tiered_slabs_and_ping_pong_prefetch() {
    let tmp = make_temp_dir("ping_pong");

    // 1. Write 5 real 16 KiB-aligned external slab files (pin_resident=true on 0 and 1).
    const NUM_ELEMS: usize = 16_384;
    const SLAB_BYTES: usize = NUM_ELEMS * std::mem::size_of::<f32>(); // 65,536 B (4 pages)
    assert_eq!(SLAB_BYTES % PAGE_SIZE_BYTES, 0);

    let layer_weights: [f32; 5] = [0.25, -0.5, 1.0, 0.125, -0.375];
    let mut slab_descs = Vec::new();
    for (idx, &wval) in layer_weights.iter().enumerate() {
        let fname = format!("slab_layer_{idx:02}.bin");
        let path = tmp.join(&fname);
        let mut bytes = Vec::with_capacity(SLAB_BYTES);
        for j in 0..NUM_ELEMS {
            let v = wval * (1.0 + (j % 7) as f32 * 0.01);
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        fs::write(&path, &bytes).expect("write slab file");
        let sha256 = Sha256::digest(&bytes).to_vec();
        slab_descs.push(TieredSlabDesc {
            id: idx as u32,
            name: format!("layer_{idx:02}_slab"),
            layer_index: idx as u32,
            byte_length: SLAB_BYTES as u64,
            data_offset: 0,
            shard_filename: fname,
            shard_sha256: sha256,
            pin_resident: idx < 2,
        });
    }

    // 2. Build and validate orthogonal ServingContract (Contract v4 DiffusionContract + tiered_slabs
    //    + slab_staging_allocation_ids + ValueSource::TieredSlabSlot) and Protobuf round-trip.
    let vis_bytes: u64 = 64 * 64 * 3;
    let serving = ServingContract {
        model_id: "synthetic-orthogonal-slabs-core".to_string(),
        identity: "synthetic-orthogonal-slabs-v1".to_string(),
        execution_abi: 6,
        model_contract_version: 4,
        payload_format_version: 2,
        vocab: None,
        sampling_defaults: None,
        vision: Some(VisionCapacity::text_only()),
        frontend: Some(FrontendContract::default()),
        cache_geometry: Some(CacheGeometry {
            page_tokens: 0,
            planes: Vec::new(),
            row_plane_name: "state_rows".to_string(),
            row_bytes: 4096,
        }),
        continuation: Some(ContinuationLayout {
            row_bytes: 4096,
            regions: vec![StateRegion {
                name: "latent_meta".to_string(),
                offset_bytes: 0,
                size_bytes: 4096,
            }],
            state_rows_per_request: 1,
        }),
        max_active: 1,
        max_sequence_tokens: 256,
        prefill_chunk_size: 0,
        page_tokens: 0,
        completion_token_capacity: 8,
        reserve_bytes: None,
        embedding_tables: Vec::new(),
        graphs: vec![
            GraphContract {
                name: "diff_encode".to_string(),
                kind: ProgramKind::DiffusionEncode as i32,
                batch_capacity: 1,
                token_capacity: 256,
                prefill_capacity: 0,
                draft_tokens: None,
                verify_tokens: None,
                packed_token_capacity: 0,
                state_rows_per_request: 1,
                inputs: vec![scalar_binding(2, ValueSource::DiffusionSeed)],
                state: Vec::new(),
                draft_cursor: None,
                embedding_tables: Vec::new(),
                tuned_bindings: Vec::new(),
                arg_bindings: Vec::new(),
                media_bucket_index: Some(0),
                patch_target: String::new(),
            },
            GraphContract {
                name: "diff_denoise".to_string(),
                kind: ProgramKind::DiffusionDenoise as i32,
                batch_capacity: 1,
                token_capacity: 256,
                prefill_capacity: 0,
                draft_tokens: None,
                verify_tokens: None,
                packed_token_capacity: 0,
                state_rows_per_request: 1,
                inputs: vec![
                    scalar_binding(2, ValueSource::DiffusionStepIndex),
                    scalar_binding(2, ValueSource::DiffusionStepCount),
                    scalar_binding(4, ValueSource::TieredSlabSlot),
                ],
                state: Vec::new(),
                draft_cursor: None,
                embedding_tables: Vec::new(),
                tuned_bindings: Vec::new(),
                arg_bindings: Vec::new(),
                media_bucket_index: Some(0),
                patch_target: String::new(),
            },
            GraphContract {
                name: "diff_decode".to_string(),
                kind: ProgramKind::DiffusionDecode as i32,
                batch_capacity: 1,
                token_capacity: 256,
                prefill_capacity: 0,
                draft_tokens: None,
                verify_tokens: None,
                packed_token_capacity: 0,
                state_rows_per_request: 1,
                inputs: vec![scalar_binding(3, ValueSource::MediaOutputBytes)],
                state: Vec::new(),
                draft_cursor: None,
                embedding_tables: Vec::new(),
                tuned_bindings: Vec::new(),
                arg_bindings: Vec::new(),
                media_bucket_index: Some(0),
                patch_target: String::new(),
            },
        ],
        startup_tuning: Vec::new(),
        tensors: Vec::new(),
        core_parameters: Vec::new(),
        speculative: None,
        diffusion: Some(DiffusionContract {
            modality: MediaModality::Image as i32,
            iterations: Some(IterationBounds {
                min_steps: 1,
                default_steps: 3,
                max_steps: 16,
            }),
            pixel_format: MediaPixelFormat::Rgb8 as i32,
            audio_format: AudioPcmFormat::Unspecified as i32,
            default_bucket_index: 0,
            buckets: vec![MediaBucketSpec {
                bucket_index: 0,
                label: "64x64".to_string(),
                width: 64,
                height: 64,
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
            max_batch_outputs: 1,
            supports_edits: false,
            supports_mask: false,
            supports_negative_prompt: false,
            max_reference_media: 0,
            max_reference_media_bytes: 0,
            requires_text_encoder: false,
            supported_output_formats: vec!["png".to_string()],
            default_output_format: "png".to_string(),
        }),
        adapter: None,
        adapter_base_spans: Vec::new(),
        tiered_slabs: slab_descs.clone(),
        slab_staging_allocation_ids: vec![4, 5],
    };

    assert!(serving.is_diffusion_only());
    let encoded = serving.encode_to_vec();
    let decoded = ServingContract::decode(encoded.as_slice()).expect("decode ServingContract");
    assert_eq!(decoded, serving);

    let allocs = vec![
        Allocation {
            id: 1,
            name: "state.rows".to_string(),
            storage_class: StorageClass::RetainedStorage as i32,
            nbytes: 0,
            alignment: 256,
            sizing: Some(DynamicSizing {
                group: DynamicCapacityGroup::StateRows as i32,
                unit_bytes: 4096,
                maximum: 4,
            }),
            relocations: Vec::new(),
        },
        Allocation {
            id: 2,
            name: "abi.scalars".to_string(),
            storage_class: StorageClass::RetainedStorage as i32,
            nbytes: 4096,
            alignment: 256,
            sizing: None,
            relocations: Vec::new(),
        },
        Allocation {
            id: 3,
            name: "abi.media_out".to_string(),
            storage_class: StorageClass::RetainedStorage as i32,
            nbytes: vis_bytes,
            alignment: 256,
            sizing: None,
            relocations: Vec::new(),
        },
        Allocation {
            id: 4,
            name: "slab_slot_0".to_string(),
            storage_class: StorageClass::ScratchArena as i32,
            nbytes: SLAB_BYTES as u64,
            alignment: PAGE_SIZE_BYTES as u64,
            sizing: None,
            relocations: Vec::new(),
        },
        Allocation {
            id: 5,
            name: "slab_slot_1".to_string(),
            storage_class: StorageClass::ScratchArena as i32,
            nbytes: SLAB_BYTES as u64,
            alignment: PAGE_SIZE_BYTES as u64,
            sizing: None,
            relocations: Vec::new(),
        },
    ];
    PreparedContract::new(decoded, allocs, Vec::new())
        .validate()
        .expect("orthogonal diffusion + tiered_slabs PreparedContract must validate");

    // 3. Offline-compile MSL 4.1 -> fat MTL4Archive, then load zero-JIT via Archive!
    let dev = Device::open(0).expect("open Metal 4 device");
    let archive_path = tmp.join("tiered_slabs_test.mtlarchive");
    {
        let comp = dev.create_compiler(true).expect("create MTL4Compiler");
        let lib = comp
            .compile_library(LAYER_ACCUM_MSL, None)
            .expect("compile MSL 4.1 library");
        let _pso = comp
            .build_pipeline(&lib, "tiered_slab_layer_f32", "tiered_slab_layer_f32", 0, false)
            .expect("build PSO");
        comp.flush_archive(&archive_path)
            .expect("flush MTL4Archive");
    }
    let archive = dev.open_archive(&archive_path).expect("open MTL4Archive zero-JIT");
    let pso = archive
        .load_pipeline("tiered_slab_layer_f32", "tiered_slab_layer_f32", 0, false)
        .expect("load PSO from archive");

    // 4. Open TieredSlabStore with default lazy open (`verify_on_open = false`) and
    //    `resident_slab_count = None` (honors contract `pin_resident == true` on slabs 0 and 1),
    //    then run explicit `verify_all_slabs()`.
    let slab_cfg = TieredSlabConfig {
        resident_slab_count: None,
        io_workers: 4,
        chunk_bytes: PAGE_SIZE_BYTES,
        verify_on_open: false,
        verify_on_stream: true,
    };
    let store = TieredSlabStore::open(&dev, &tmp, &slab_descs, slab_cfg)
        .expect("open TieredSlabStore");
    store
        .verify_all_slabs()
        .expect("explicit verify_all_slabs must succeed on untampered shards");

    assert_eq!(store.len(), 5);
    assert!(store.is_resident(0));
    assert!(store.is_resident(1));
    assert!(!store.is_resident(2));
    assert!(!store.is_resident(3));
    assert!(!store.is_resident(4));

    // Allocate ping-pong state buffers & uniform params buffer
    let buf_state_a = dev.alloc_buffer(SLAB_BYTES).expect("alloc state A");
    let buf_state_b = dev.alloc_buffer(SLAB_BYTES).expect("alloc state B");
    let buf_params = dev.alloc_buffer(PAGE_SIZE_BYTES).expect("alloc params");

    let init_state: Vec<f32> = (0..NUM_ELEMS).map(|i| (i % 13) as f32 * 0.1 - 0.5).collect();
    unsafe {
        std::ptr::copy_nonoverlapping(
            init_state.as_ptr(),
            buf_state_a.contents_ptr() as *mut f32,
            NUM_ELEMS,
        );
    }

    let queue = dev.create_queue("e2e_tiered_slabs.queue").expect("queue");
    let allocator = dev.create_allocator("e2e_tiered_slabs.alloc").expect("alloc");
    let cmd_buf = dev.create_command_buffer("e2e_tiered_slabs.cb").expect("cb");
    let event = dev.create_shared_event(0).expect("shared event");

    let residency = dev.create_residency_set(16, "e2e_tiered_slabs.res").expect("residency set");
    let mut all_bufs: Vec<&Buffer> = vec![&buf_state_a, &buf_state_b, &buf_params];
    all_bufs.extend(store.all_buffers());
    residency.add_buffers(&all_bufs).expect("add buffers");
    residency.add_pipelines(&[&pso]).expect("add pipeline");
    residency.commit().expect("commit residency");
    queue.add_residency_set(&residency).expect("attach residency");

    // 5. Run 3 iterations x 5 layers with overlapped ping-pong slab prefetch (`prefetch_slab` /
    //    `acquire_slab` / `drop`).
    let step_scales: [f32; 3] = [1.0, 0.5, 0.25];
    let layers: Vec<usize> = store
        .layer_indices()
        .iter()
        .map(|&l| store.slab_index_for_layer(l).expect("slab idx"))
        .collect();
    let pso_ptrs = [pso.raw_ptr()];
    let mut cur_is_a = true;
    let mut seq: u64 = 0;

    for &scale in &step_scales {
        let mut streamed_slot = 0usize;
        if let Some(&first_streamed) = layers.iter().find(|&&s| !store.is_resident(s)) {
            store
                .prefetch_slab(first_streamed, streamed_slot)
                .expect("prefetch first streamed slab");
        }

        for (pos, &slab_idx) in layers.iter().enumerate() {
            let slot_for_this = if store.is_resident(slab_idx) {
                0
            } else {
                let s = streamed_slot;
                streamed_slot = (streamed_slot + 1) % SLAB_PING_PONG_SLOTS;
                s
            };
            let view = store
                .acquire_slab(slab_idx, slot_for_this)
                .expect("acquire_slab");

            // Overlap NVMe prefetch of the NEXT non-resident slab into the alternate slot!
            if let Some(&next_streamed) = layers[pos + 1..]
                .iter()
                .find(|&&s| !store.is_resident(s))
            {
                let next_slot = if view.is_resident {
                    streamed_slot
                } else {
                    (slot_for_this + 1) % SLAB_PING_PONG_SLOTS
                };
                if next_streamed != slab_idx {
                    store
                        .prefetch_slab(next_streamed, next_slot)
                        .expect("overlapped prefetch_slab");
                }
            }

            let p_slice = unsafe {
                std::slice::from_raw_parts_mut(buf_params.contents_ptr() as *mut f32, 4)
            };
            p_slice[0] = scale;
            p_slice[1] = NUM_ELEMS as f32;
            p_slice[2] = 0.0;
            p_slice[3] = 0.0;

            let (src_buf, dst_buf) = if cur_is_a {
                (&buf_state_a, &buf_state_b)
            } else {
                (&buf_state_b, &buf_state_a)
            };
            cur_is_a = !cur_is_a;

            let mut prog = Program::new();
            prog.push_dispatch(
                0,
                [(NUM_ELEMS as u32).div_ceil(256), 1, 1],
                [256, 1, 1],
                0,
                BarrierMode::DeviceFlush,
                &[
                    ArgBinding::gpu_address(0, src_buf.gpu_address()),
                    ArgBinding::gpu_address(1, view.buffer.gpu_address()),
                    ArgBinding::gpu_address(2, dst_buf.gpu_address()),
                    ArgBinding::gpu_address(3, buf_params.gpu_address()),
                ],
            );

            seq += 1;
            queue
                .submit_program_raw(
                    &allocator,
                    &[cmd_buf.raw_ptr()],
                    250,
                    &pso_ptrs,
                    &prog,
                    None,
                    Some((&event, seq)),
                    None,
                )
                .expect("submit layer program");
            event.wait(seq, 10_000).expect("wait GPU layer");
            allocator.reset().expect("reset allocator");
            drop(view);
        }
    }

    let stats = store.stats();
    assert_eq!(stats.resident_slabs, 2);
    assert_eq!(stats.streamed_slabs, 3);
    assert_eq!(stats.total_bytes_streamed, (SLAB_BYTES * 7) as u64);
    assert_eq!(stats.prefetch_hits, 7);
    assert!(stats.effective_gbps() > 0.0);

    // 6. Verify exact FP32 parity against CPU reference!
    let mut cpu_ref = init_state;
    for &scale in &step_scales {
        for &wval in &layer_weights {
            for (j, x) in cpu_ref.iter_mut().enumerate() {
                let w = wval * (1.0 + (j % 7) as f32 * 0.01);
                *x += w * scale;
            }
        }
    }

    let final_buf = if cur_is_a { &buf_state_a } else { &buf_state_b };
    let gpu_out =
        unsafe { std::slice::from_raw_parts(final_buf.contents_ptr() as *const f32, NUM_ELEMS) };
    let mut max_abs = 0.0f32;
    for i in 0..NUM_ELEMS {
        max_abs = max_abs.max((gpu_out[i] - cpu_ref[i]).abs());
    }
    assert!(
        max_abs < 1e-5,
        "GPU tiered-slab output drifted from CPU reference: max_abs={max_abs}"
    );

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn e2e_metal4_tiered_slab_cap_lazy_verify_and_slot_lease_guards() {
    let tmp = make_temp_dir("guards");
    let dev = Device::open(0).expect("open Metal 4 device");

    const SLAB_BYTES: usize = PAGE_SIZE_BYTES * 2;
    let bytes_0 = vec![0x11u8; SLAB_BYTES];
    let mut bytes_1 = vec![0x22u8; SLAB_BYTES];
    let bytes_2 = vec![0x33u8; SLAB_BYTES];
    let sha_0 = Sha256::digest(&bytes_0).to_vec();
    let sha_1 = Sha256::digest(&bytes_1).to_vec();
    let sha_2 = Sha256::digest(&bytes_2).to_vec();
    fs::write(tmp.join("s0.bin"), &bytes_0).expect("write s0");
    fs::write(tmp.join("s1.bin"), &bytes_1).expect("write s1");
    fs::write(tmp.join("s2.bin"), &bytes_2).expect("write s2");

    let descs = vec![
        TieredSlabDesc {
            id: 0,
            name: "slab_0".to_string(),
            layer_index: 0,
            byte_length: SLAB_BYTES as u64,
            data_offset: 0,
            shard_filename: "s0.bin".to_string(),
            shard_sha256: sha_0,
            pin_resident: true,
        },
        TieredSlabDesc {
            id: 1,
            name: "slab_1".to_string(),
            layer_index: 1,
            byte_length: SLAB_BYTES as u64,
            data_offset: 0,
            shard_filename: "s1.bin".to_string(),
            shard_sha256: sha_1,
            pin_resident: true,
        },
        TieredSlabDesc {
            id: 2,
            name: "slab_2".to_string(),
            layer_index: 2,
            byte_length: SLAB_BYTES as u64,
            data_offset: 0,
            shard_filename: "s2.bin".to_string(),
            shard_sha256: sha_2,
            pin_resident: false,
        },
    ];

    // 1a. Default (`resident_slab_count == None`) honors contract `pin_resident == true` (slabs 0, 1).
    let default_pin_store = TieredSlabStore::open(&dev, &tmp, &descs, TieredSlabConfig::default())
        .expect("open with resident_slab_count=None");
    assert_eq!(default_pin_store.stats().resident_slabs, 2);
    assert_eq!(default_pin_store.stats().streamed_slabs, 1);
    assert!(default_pin_store.is_resident(0));
    assert!(default_pin_store.is_resident(1));
    assert!(!default_pin_store.is_resident(2));
    drop(default_pin_store);

    // 1b. Strict cap: `resident_slab_count == Some(0)` pins ZERO slabs even when pin_resident == true!
    let zero_pin_store = TieredSlabStore::open(
        &dev,
        &tmp,
        &descs,
        TieredSlabConfig {
            resident_slab_count: Some(0),
            ..TieredSlabConfig::default()
        },
    )
    .expect("open with resident_slab_count=Some(0)");
    assert_eq!(zero_pin_store.stats().resident_slabs, 0);
    assert_eq!(zero_pin_store.stats().streamed_slabs, 3);
    assert!(!zero_pin_store.is_resident(0));
    assert!(!zero_pin_store.is_resident(1));
    assert!(!zero_pin_store.is_resident(2));
    drop(zero_pin_store);

    // 2. Lazy open skips eager hashing on open; explicit verify_all_slabs() and verify_on_stream
    //    catch 1-byte tampering with ForgeError::Contract!
    bytes_1[SLAB_BYTES - 3] ^= 0xFF;
    fs::write(tmp.join("s1.bin"), &bytes_1).expect("write tampered s1");

    // Default open (`verify_on_open = false`) succeeds via fast fstat without reading slab 1.
    let lazy_store = TieredSlabStore::open(
        &dev,
        &tmp,
        &descs,
        TieredSlabConfig {
            resident_slab_count: Some(1),
            io_workers: 2,
            chunk_bytes: PAGE_SIZE_BYTES,
            verify_on_open: false,
            verify_on_stream: true,
        },
    )
    .expect("lazy open should succeed via fstat");
    let verify_err = lazy_store
        .verify_all_slabs()
        .expect_err("verify_all_slabs must detect tampered non-resident slab");
    assert!(matches!(verify_err, ForgeError::Contract(_)), "got {verify_err:?}");

    // Streaming tampered slab 1 with verify_on_stream=true must also fail with ForgeError::Contract.
    let stream_err = match lazy_store.acquire_slab(1, 0) {
        Ok(_) => panic!("verify_on_stream must reject tampered slab"),
        Err(e) => e,
    };
    assert!(matches!(stream_err, ForgeError::Contract(_)), "got {stream_err:?}");
    drop(lazy_store);

    // Restore s1 and verify verify_on_open=true + verify_all_slabs() pass cleanly.
    bytes_1[SLAB_BYTES - 3] ^= 0xFF;
    fs::write(tmp.join("s1.bin"), &bytes_1).expect("restore s1");

    let store = Arc::new(
        TieredSlabStore::open(
            &dev,
            &tmp,
            &descs,
            TieredSlabConfig {
                resident_slab_count: Some(1),
                io_workers: 2,
                chunk_bytes: PAGE_SIZE_BYTES,
                verify_on_open: true,
                verify_on_stream: true,
            },
        )
        .expect("verified open must pass on clean shards"),
    );
    store.verify_all_slabs().expect("verify_all_slabs pass");

    // 3. Active SlabBufferView lease guard prevents overwriting same slot until dropped.
    let view1 = store.acquire_slab(1, 0).expect("sync acquire slab 1");
    let data1 = unsafe { std::slice::from_raw_parts(view1.buffer.contents_ptr(), SLAB_BYTES) };
    assert!(data1.iter().all(|&b| b == 0x22));

    let pf_err = store
        .prefetch_slab(2, 0)
        .expect_err("prefetch_slab must refuse overwriting an active SlabBufferView");
    assert!(matches!(pf_err, ForgeError::InvalidRequest(_)));

    drop(view1);
    store.prefetch_slab(2, 0).expect("prefetch slab 2 after release");
    let view2 = store.acquire_slab(2, 0).expect("acquire slab 2");
    let data2 = unsafe { std::slice::from_raw_parts(view2.buffer.contents_ptr(), SLAB_BYTES) };
    assert!(data2.iter().all(|&b| b == 0x33));
    drop(view2);

    let _ = fs::remove_dir_all(&tmp);
}

const EXECUTOR_SLAB_ACCUM_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

kernel void executor_slab_accum_f32(
    device const float* slab_weight [[buffer(0)]],
    device float* accum             [[buffer(1)]],
    uint gid                        [[thread_position_in_grid]])
{
    if (gid >= 4096u) return;
    accum[gid] = accum[gid] + slab_weight[gid];
}
"#;

#[test]
fn e2e_metal4_executor_tiered_slab_slot_binding_and_consecutive_frame_handoff() {
    let tmp = make_temp_dir("executor_bind_handoff");
    let dev = Device::open(0).expect("open Metal 4 device");

    // 1. Write 3 real 16 KiB-aligned external slabs:
    //    slab 0: pinned resident (1.0f32)
    //    slab 1: streamed (2.5f32)
    //    slab 2: streamed (4.25f32)
    const NUM_ELEMS: usize = 4096;
    const SLAB_BYTES: usize = NUM_ELEMS * std::mem::size_of::<f32>(); // 16,384 B (1 page)
    assert_eq!(SLAB_BYTES, PAGE_SIZE_BYTES);

    let slab_vals: [(f32, bool); 3] = [(1.0, true), (2.5, false), (4.25, false)];
    let mut slabs = Vec::new();
    for (idx, &(val, pin)) in slab_vals.iter().enumerate() {
        let fname = format!("exec_slab_{idx}.bin");
        let mut raw = Vec::with_capacity(SLAB_BYTES);
        for _ in 0..NUM_ELEMS {
            raw.extend_from_slice(&val.to_le_bytes());
        }
        fs::write(tmp.join(&fname), &raw).expect("write slab");
        slabs.push(TieredSlabDesc {
            id: idx as u32,
            name: format!("exec_slab_{idx}"),
            layer_index: idx as u32,
            byte_length: SLAB_BYTES as u64,
            data_offset: 0,
            shard_filename: fname,
            shard_sha256: Sha256::digest(&raw).to_vec(),
            pin_resident: pin,
        });
    }

    // 2. Compile MSL 4.1 -> fat MTL4Archive offline.
    let archive_path = tmp.join("exec_slab.mtlarchive");
    {
        let comp = dev.create_compiler(true).expect("create MTL4Compiler");
        let lib = comp
            .compile_library(EXECUTOR_SLAB_ACCUM_MSL, None)
            .expect("compile MSL");
        let _pso = comp
            .build_pipeline(
                &lib,
                "executor_slab_accum_f32",
                "executor_slab_accum_f32",
                0,
                false,
            )
            .expect("build PSO");
        comp.flush_archive(&archive_path).expect("flush archive");
    }
    let archive_bytes = fs::read(&archive_path).expect("read archive");

    // 3. Build 3 Decode programs ALL targeting ping-pong staging slot 0 (alloc 10) with
    //    different `value_offset` slab indices (0 = resident, 1 = streamed, 2 = streamed).
    let mk_slab_graph = |name: &str, slab_idx: i64| GraphContract {
        name: name.to_string(),
        kind: ProgramKind::Decode as i32,
        batch_capacity: 1,
        token_capacity: 1,
        prefill_capacity: 0,
        draft_tokens: None,
        verify_tokens: None,
        packed_token_capacity: 1,
        state_rows_per_request: 1,
        inputs: vec![ValueBinding {
            allocation_id: 10,
            byte_offset: 0,
            source: ValueSource::TieredSlabSlot as i32,
            indexing: InputIndexing::Scalar as i32,
            value_offset: slab_idx,
            padding: 0,
            core_parameter_index: 0,
            embedding_table_id: 0,
        }],
        state: Vec::new(),
        draft_cursor: None,
        embedding_tables: Vec::new(),
        tuned_bindings: Vec::new(),
        arg_bindings: Vec::new(),
        media_bucket_index: None,
        patch_target: String::new(),
    };
    let mk_sym_prog = |name: &str| SerializedProgram {
        name: name.to_string(),
        ops: vec![SymbolicOp::ComputeDispatch {
            pipeline_idx: 0,
            grid: [(NUM_ELEMS as u32).div_ceil(256), 1, 1],
            tg: [256, 1, 1],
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
                    allocation_id: 5,
                    byte_offset: 0,
                },
            ],
        }],
    };

    let bundle = SerializedProgramBundle {
        version: PROGRAM_BUNDLE_VERSION,
        pipelines: vec![PipelineSpec {
            fn_name: "executor_slab_accum_f32".to_string(),
            archive_label: "executor_slab_accum_f32".to_string(),
            req_threads_x: 0,
            support_icb: false,
        }],
        programs: vec![
            mk_sym_prog("decode_slab0"),
            mk_sym_prog("decode_slab1"),
            mk_sym_prog("decode_slab2"),
        ],
    };
    let bundle_bytes = bundle.to_bytes().expect("serialize bundle");
    let enc_arch =
        encode_executable(1, ExecutableKind::Mtl4Archive, &archive_bytes).expect("encode archive");
    let enc_prog =
        encode_executable(2, ExecutableKind::Program, &bundle_bytes).expect("encode program");

    let serving = ServingContract {
        model_id: "synthetic-exec-tiered-slabs".to_string(),
        identity: "synthetic-exec-tiered-slabs-v1".to_string(),
        execution_abi: 6,
        model_contract_version: 4,
        payload_format_version: SUPPORTED_PAYLOAD_FORMAT_VERSION,
        vocab: Some(VocabContract {
            vocabulary: 256,
            input_vocabulary: 256,
            eos_token_ids: vec![0],
            rejected_tokens: Vec::new(),
        }),
        sampling_defaults: Some(DefaultSamplingParameters {
            seed: None,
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
        frontend: Some(FrontendContract::default()),
        cache_geometry: Some(CacheGeometry {
            page_tokens: 16,
            planes: vec![PagePlane {
                name: "kv.k".to_string(),
                unit_bytes: 16_384,
            }],
            row_plane_name: "state.rows".to_string(),
            row_bytes: 256,
        }),
        continuation: Some(ContinuationLayout {
            row_bytes: 256,
            regions: vec![StateRegion {
                name: "meta".to_string(),
                offset_bytes: 0,
                size_bytes: 256,
            }],
            state_rows_per_request: 1,
        }),
        max_active: 1,
        max_sequence_tokens: 64,
        prefill_chunk_size: 16,
        page_tokens: 16,
        completion_token_capacity: 8,
        reserve_bytes: None,
        embedding_tables: Vec::new(),
        graphs: vec![
            mk_slab_graph("decode_slab0", 0),
            mk_slab_graph("decode_slab1", 1),
            mk_slab_graph("decode_slab2", 2),
        ],
        startup_tuning: Vec::new(),
        tensors: Vec::new(),
        core_parameters: Vec::new(),
        speculative: None,
        diffusion: None,
        adapter: None,
        adapter_base_spans: Vec::new(),
        tiered_slabs: slabs,
        slab_staging_allocation_ids: vec![10, 11],
    };

    let allocs = vec![
        Allocation {
            id: 1,
            name: "state.rows".to_string(),
            storage_class: StorageClass::RetainedStorage as i32,
            nbytes: 0,
            alignment: 256,
            sizing: Some(DynamicSizing {
                group: DynamicCapacityGroup::StateRows as i32,
                unit_bytes: 256,
                maximum: 4,
            }),
            relocations: Vec::new(),
        },
        Allocation {
            id: 2,
            name: "kv.k".to_string(),
            storage_class: StorageClass::RetainedStorage as i32,
            nbytes: 0,
            alignment: 256,
            sizing: Some(DynamicSizing {
                group: DynamicCapacityGroup::KvPages as i32,
                unit_bytes: 16_384,
                maximum: 8,
            }),
            relocations: Vec::new(),
        },
        Allocation {
            id: 3,
            name: ALLOC_FRAME_INDEX.to_string(),
            storage_class: StorageClass::RetainedStorage as i32,
            nbytes: 256,
            alignment: 256,
            sizing: None,
            relocations: Vec::new(),
        },
        Allocation {
            id: 4,
            name: ALLOC_SUBMISSION_SEQUENCE.to_string(),
            storage_class: StorageClass::RetainedStorage as i32,
            nbytes: 256,
            alignment: 256,
            sizing: None,
            relocations: Vec::new(),
        },
        Allocation {
            id: 5,
            name: "accum".to_string(),
            storage_class: StorageClass::RetainedStorage as i32,
            nbytes: SLAB_BYTES as u64,
            alignment: PAGE_SIZE_BYTES as u64,
            sizing: None,
            relocations: Vec::new(),
        },
        Allocation {
            id: 6,
            name: ALLOC_COMPLETION_RECORDS.to_string(),
            storage_class: StorageClass::RetainedStorage as i32,
            nbytes: 4096,
            alignment: 256,
            sizing: None,
            relocations: Vec::new(),
        },
        Allocation {
            id: 10,
            name: "slab.slot0".to_string(),
            storage_class: StorageClass::ScratchArena as i32,
            nbytes: SLAB_BYTES as u64,
            alignment: PAGE_SIZE_BYTES as u64,
            sizing: None,
            relocations: Vec::new(),
        },
        Allocation {
            id: 11,
            name: "slab.slot1".to_string(),
            storage_class: StorageClass::ScratchArena as i32,
            nbytes: SLAB_BYTES as u64,
            alignment: PAGE_SIZE_BYTES as u64,
            sizing: None,
            relocations: Vec::new(),
        },
    ];

    let rank_body = RankBody {
        rank: 0,
        deployment_id: "apple10-tp1".to_string(),
        allocations: allocs,
        initializers: Vec::new(),
        payloads: vec![
            PayloadDescriptor {
                id: enc_arch.payload_id.to_vec(),
                nbytes: enc_arch.compressed_bytes.len() as u64,
            },
            PayloadDescriptor {
                id: enc_prog.payload_id.to_vec(),
                nbytes: enc_prog.compressed_bytes.len() as u64,
            },
        ],
        resources: vec![enc_arch.resource, enc_prog.resource],
    };

    let dep = DeploymentBody {
        deployment_id: "apple10-tp1".to_string(),
        tensor_parallel: 1,
        contract: Some(serving),
        payloads: Vec::new(),
        ranks: Vec::new(),
    };

    let signing_key = SigningKey::from_bytes(&[0x5Au8; 32]);
    let pub_key = signing_key.verifying_key().to_bytes();
    let namespace = "superalloy-test".to_string();
    let core_body = CoreBody {
        format_version: SUPPORTED_PAYLOAD_FORMAT_VERSION,
        core_id: vec![0x11u8; 32],
        model_identity: "synthetic-exec-tiered-slabs".to_string(),
        hardware_identity: "apple10".to_string(),
        publisher: Some(PublisherMetadata {
            namespace: namespace.clone(),
            official_source: "https://example.invalid/superalloy-test/exec-tiered-slabs"
                .to_string(),
            development: true,
            license_name: "Apache-2.0".to_string(),
            license_link: "https://www.apache.org/licenses/LICENSE-2.0".to_string(),
            ranks: 1,
        }),
        payloads: Vec::new(),
        deployments: Vec::new(),
        assets: Vec::new(),
    };
    let protected =
        sign_protected_core(&signing_key, core_body, vec![(dep, vec![rank_body])]).expect("sign");

    let ingot_path = tmp.join("model.safetensors");
    write_packed_ingot(
        &ingot_path,
        &protected,
        vec!["apple10-tp1".to_string()],
        &[
            NamedPayload {
                payload_id: enc_arch.payload_id,
                directory_rel_path: String::new(),
                packed_tensor_name: "exec.mtl4archive".to_string(),
                bytes: &enc_arch.compressed_bytes,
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
            name: "Tiered Slab Test".to_string(),
            namespace: namespace.clone(),
            public_key: pub_key,
            development: true,
        })
        .expect("trust profile");
    let verified = VerifiedCore::open(&ingot_path, &trust).expect("open verified ingot");
    let authorized = verified.authorize(&namespace, true).expect("authorize ingot");

    let model = NativeModel::load(
        &authorized,
        ModelLoadConfig {
            cache_dir: tmp.join("cache"),
            tiered_slab_dir: Some(tmp.clone()),
            kv_pages_override: Some(4),
            state_rows_override: Some(2),
            ..ModelLoadConfig::default()
        },
    )
    .expect("NativeModel::load with tiered slabs");
    // Zero-init accum buffer and ABI 6 completion records (Inactive = 0).
    let mut executor = ProgramExecutor::new(model, PoisonState::new(), Arc::new(AtomicU64::new(0)))
        .expect("ProgramExecutor::new");
    executor
        .model_mut()
        .write_allocation_bytes(5, 0, &vec![0u8; SLAB_BYTES])
        .expect("zero accum");
    executor
        .model_mut()
        .completion_records_buffer_mut()
        .as_bytes_mut()
        .fill(0);

    let ctx = PipeliningContext {
        program_kind: Some(ProgramKind::Decode),
        ..PipeliningContext::default()
    };

    // Frame 0: bind streamed slab 1 (2.5) into slot 0 and submit WITHOUT draining first.
    let bound1 = executor.bind_tiered_slab_slots(1).expect("bind slab 1");
    assert_eq!(bound1, 1);
    let f0 = executor.submit(1, ctx).expect("submit frame 0 (slab 1)");
    assert_eq!(executor.inflight_count(), 1);

    // Frame 1 (R1-SF1): bind DIFFERENT streamed slab 2 (4.25) into the SAME slot 0 while
    // Frame 0 is still in `inflight`! Must wait on Frame 0's GPU fence, release Frame 0's
    // SlotLease without discarding Frame 0's InflightFrame, and bind slab 2 cleanly.
    let bound2 = executor
        .bind_tiered_slab_slots(2)
        .expect("consecutive bind slab 2 into slot 0 must succeed");
    assert_eq!(bound2, 1);
    let f1 = executor.submit(2, ctx).expect("submit frame 1 (slab 2)");
    assert_eq!(executor.inflight_count(), 2);

    // Both Frame 0 and Frame 1 must still complete cleanly via wait_next_completion().
    let c0 = executor
        .wait_next_completion(10_000)
        .expect("wait frame 0")
        .expect("frame 0 completion");
    assert_eq!(c0.fence, f0);
    let c1 = executor
        .wait_next_completion(10_000)
        .expect("wait frame 1")
        .expect("frame 1 completion");
    assert_eq!(c1.fence, f1);

    // Frame 2: bind PINNED RESIDENT slab 0 (1.0) into slot 0 -> zero-copy GPU address remap!
    let bound0 = executor.bind_tiered_slab_slots(0).expect("bind resident slab 0");
    assert_eq!(bound0, 1);
    let f2 = executor.submit(0, ctx).expect("submit frame 2 (resident slab 0)");
    let c2 = executor
        .wait_next_completion(10_000)
        .expect("wait frame 2")
        .expect("frame 2 completion");
    assert_eq!(c2.fence, f2);

    // Verify exact FP32 GPU accumulation: 2.5 + 4.25 + 1.0 == 7.75 across all 4096 elements!
    let out_bytes = executor
        .model()
        .read_allocation_bytes(5, 0, SLAB_BYTES)
        .expect("read accum");
    for (idx, chunk) in out_bytes.chunks_exact(4).enumerate() {
        let got = f32::from_le_bytes(chunk.try_into().unwrap());
        assert!(
            (got - 7.75).abs() < 1e-5,
            "accum[{idx}] = {got} (expected 7.75 = 2.5 + 4.25 + 1.0)"
        );
    }

    assert!(executor.shutdown_drain(Duration::from_secs(5)));
    let _ = fs::remove_dir_all(&tmp);
}
