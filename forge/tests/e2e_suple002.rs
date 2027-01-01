//! Standalone Metal 4 end-to-end integration tests for `SUPLE002` compressed `.ple` shards.
//!
//! Covers:
//! 1. Full `NativeModel` + `EngineHandle` Metal 4 serving parity (`SUPLE002` vs `SUPLE001`,
//!    including `rows_per_block=1` wide BF16/FP8 and `rows_per_block=32` packed head-rows).
//! 2. Zero-JIT Metal 4 [`Suple002GpuDecoder`] 6-buffer ABI dispatch mechanics, automatic CPU
//!    fallback when a codec PSO is absent, `host_ram_bytes()` accounting, shared-decoder
//!    distinct-LUT isolation, bounded LUT eviction, geometric scratch growth + residency
//!    rebuild, and fail-closed invalid `block_offsets` rejection.
//! 3. Explicit cross-check (`#[ignore]`) compiling and running all 8 production
//!    `ple_lossless_decode.metal` PSOs from a sibling `grain` checkout (`0` bit mismatches).

mod common;

use std::fs;
use std::path::PathBuf;
use std::sync::Arc;

use common::{
    base_wave6_allocations, base_wave6_serving_contract, compile_test_mtl4_archive,
    make_retained_alloc, run_wave6_engine_prompt, sign_and_write_test_ingot, temp_dir,
    wave6_disk_load_config, TempCleanup,
};
use superalloy_ingot::ple_test_support::{make_skewed_bf16, make_skewed_fp8};
use superalloy_forge::ple_store::{
    write_ple_shard, write_suple002_compressed, EmbeddingTableRuntimeConfig, EmbeddingTableStore,
    Suple002Codec, Suple002GpuDecoder,
};
use superalloy_forge::program_format::{
    PipelineSpec, SerializedProgram, SerializedProgramBundle, SymbolicArg, SymbolicOp,
    PROGRAM_BUNDLE_VERSION,
};
use superalloy_forge::{EmbeddingTableStorage, NativeModel};
use superalloy_ingot::proto::*;
use superalloy_quench::Device;

/// Minimal Metal 4 serving fixture that folds gathered bytes from all 3 embedding tables
/// (Table 0: 512 B, Table 1: 192 B, Table 2: 128 B) into an exact deterministic ASCII token
/// so any 1-bit mismatch in `SUPLE002` vs `SUPLE001` immediately diverges the emitted output.
const SUPLE002_E2E_SERVING_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

kernel void prefill_emit_seed(
    device const int* frame_index_buf [[buffer(0)]],
    device const long* submission_seq_buf [[buffer(1)]],
    device const int* request_slots [[buffer(2)]],
    device const long* request_gens [[buffer(3)]],
    device long* completion_records [[buffer(4)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid != 0) return;
    int frame = frame_index_buf[0] & 1;
    long seq = submission_seq_buf[0];
    uint base = uint(frame) * 2u * 24u;
    for (uint i = 0; i < 48u; ++i) completion_records[base + i] = 0;
    if (request_slots[0] <= 0) {
        completion_records[base + 5] = 0;
        completion_records[base + 12] = -1;
        completion_records[base + 13] = -1;
        return;
    }
    completion_records[base + 0] = request_gens[0];
    completion_records[base + 1] = seq;
    completion_records[base + 2] = 4;
    completion_records[base + 3] = 1;
    completion_records[base + 4] = 65; // 'A'
    completion_records[base + 5] = 1;  // Running
    completion_records[base + 8] = 1;
    completion_records[base + 12] = -1;
    completion_records[base + 13] = -1;
    completion_records[base + 15] = 1;
    completion_records[base + 16] = 65;
    for (uint k = 1; k < 8u; ++k) completion_records[base + 16 + k] = -1;
}

kernel void decode_fold_3tables(
    device const int* frame_index_buf [[buffer(0)]],
    device const long* submission_seq_buf [[buffer(1)]],
    device const int* request_slots [[buffer(2)]],
    device const long* request_gens [[buffer(3)]],
    device const uint* emb0 [[buffer(4)]],
    device const uint* emb1 [[buffer(5)]],
    device const uint* emb2 [[buffer(6)]],
    device long* completion_records [[buffer(7)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid != 0) return;
    int frame = frame_index_buf[0] & 1;
    long seq = submission_seq_buf[0];
    uint base = uint(frame) * 2u * 24u;
    for (uint i = 0; i < 48u; ++i) completion_records[base + i] = 0;
    if (request_slots[0] <= 0) {
        completion_records[base + 5] = 0;
        completion_records[base + 12] = -1;
        completion_records[base + 13] = -1;
        return;
    }
    uint h = 0x811C9DC5u;
    for (uint i = 0; i < 128u; ++i) h = (h ^ emb0[i]) * 16777619u; // 512 B
    for (uint i = 0; i < 48u; ++i)  h = (h ^ emb1[i]) * 16777619u; // 192 B
    for (uint i = 0; i < 32u; ++i)  h = (h ^ emb2[i]) * 16777619u; // 128 B
    long tok = long(65u + (h % 26u)); // 'A'..'Z'
    completion_records[base + 0] = request_gens[0];
    completion_records[base + 1] = seq;
    completion_records[base + 2] = 1;
    completion_records[base + 3] = 1;
    completion_records[base + 4] = tok;
    completion_records[base + 5] = 1; // Running
    completion_records[base + 8] = 1;
    completion_records[base + 12] = -1;
    completion_records[base + 13] = -1;
    completion_records[base + 15] = 1;
    completion_records[base + 16] = tok;
    for (uint k = 1; k < 8u; ++k) completion_records[base + 16 + k] = -1;
}
"#;

/// Lean ABI-only MSL 4.1 stub matching the exact 6-buffer `GrainPleLosslessParams` layout for
/// testing `Suple002GpuDecoder` dispatch, residency rebuild, LUT isolation/eviction, and CPU
/// fallback without duplicating full entropy decoders in test fixtures (full codec bit-exactness
/// is proved by the 9 golden SHA-256 vectors in `ingot` + `e2e_metal4_suple002_real_grain_all_8_psos`).
const SUPLE002_GPU_ABI_STUB_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct GrainPleLosslessParams {
    uint B;
    uint K;
    uint out_stride;
    uint rows_per_sg;
    uint table_num_rows;
    uint flags;
    uint _pad0;
    uint _pad1;
};

kernel void ple_decode_bf16_tans_4l(
    device const uchar* slab              [[buffer(0)]],
    device const ulong* row_offsets       [[buffer(1)]],
    device const uint* row_ids            [[buffer(2)]],
    device const uint* tans_lut           [[buffer(3)]],
    device ushort* out_rows               [[buffer(4)]],
    constant GrainPleLosslessParams& p    [[buffer(5)]],
    uint gid                              [[thread_position_in_grid]])
{
    if (gid >= p.B || p.K == 0u) return;
    uint row_id = ((p.flags & 1u) != 0u) ? gid : row_ids[gid];
    if (row_id >= p.table_num_rows) return;
    uint out_stride = (p.out_stride >= p.K) ? p.out_stride : p.K;
    device const uchar* row_ptr = slab + row_offsets[row_id];
    device ushort* dst = out_rows + ulong(gid) * ulong(out_stride);
    ushort lut_tag = ushort((tans_lut[0] ^ (tans_lut[0] >> 16u)) & 0xFFFFu);
    for (uint k = 0u; k < p.K; ++k) {
        dst[k] = ushort(row_ptr[k]) ^ lut_tag;
    }
}

kernel void ple_decode_fp8_pairhuff_4l(
    device const uchar* slab              [[buffer(0)]],
    device const ulong* row_offsets       [[buffer(1)]],
    device const uint* row_ids            [[buffer(2)]],
    device const ushort* pair_lut         [[buffer(3)]],
    device uchar* out_rows                [[buffer(4)]],
    constant GrainPleLosslessParams& p    [[buffer(5)]],
    uint gid                              [[thread_position_in_grid]])
{
    if (gid >= p.B || p.K == 0u) return;
    uint row_id = ((p.flags & 1u) != 0u) ? gid : row_ids[gid];
    if (row_id >= p.table_num_rows) return;
    uint out_stride = (p.out_stride >= p.K) ? p.out_stride : p.K;
    device const uchar* row_ptr = slab + row_offsets[row_id];
    device uchar* dst = out_rows + ulong(gid) * ulong(out_stride);
    uchar lut_tag = uchar((pair_lut[0] ^ (pair_lut[0] >> 8u)) & 0xFFu);
    for (uint k = 0u; k < p.K; ++k) {
        dst[k] = row_ptr[k >> 1u] ^ lut_tag;
    }
}
"#;

#[tokio::test]
async fn e2e_metal4_suple002_serving_parity_vs_suple001() {
    let dir_v1 = temp_dir("suple002_e2e_v1");
    let dir_v2 = temp_dir("suple002_e2e_v2");
    let _c1 = TempCleanup(dir_v1.clone());
    let _c2 = TempCleanup(dir_v2.clone());

    let archive_bytes = compile_test_mtl4_archive(
        &dir_v1,
        "suple002_srv.mtl4archive",
        SUPLE002_E2E_SERVING_MSL,
        &["prefill_emit_seed", "decode_fold_3tables"],
    );

    const ROWS: usize = 256;
    const K0: usize = 256; // 512 B BF16 (rows_per_block=1, bf16_tans_4l)
    const K1: usize = 96; // 192 B BF16 narrow head-rows (rows_per_block=32 -> 3072, bf16_pairhuff_32l)
    const K2: usize = 128; // 128 B FP8 (rows_per_block=1, fp8_pairhuff_4l)

    let data0 = make_skewed_bf16(ROWS, K0, 0x1111_2222_3333_4444);
    let data1 = make_skewed_bf16(ROWS, K1, 0x5555_6666_7777_8888);
    let data2 = make_skewed_fp8(ROWS, K2, 0x9999_AAAA_BBBB_CCCC);

    let v1_h0 = write_ple_shard(dir_v1.join("t0.ple"), ROWS as u64, K0 * 2, &data0).unwrap();
    let v1_h1 = write_ple_shard(dir_v1.join("t1.ple"), ROWS as u64, K1 * 2, &data1).unwrap();
    let v1_h2 = write_ple_shard(dir_v1.join("t2.ple"), ROWS as u64, K2, &data2).unwrap();

    let v2_h0 = write_suple002_compressed(
        dir_v2.join("t0.ple"),
        Suple002Codec::Bf16Tans4L,
        ROWS as u64,
        K0 as u32,
        1,
        K0 * 2,
        &data0,
    )
    .unwrap();
    let v2_h1 = write_suple002_compressed(
        dir_v2.join("t1.ple"),
        Suple002Codec::Bf16PairHuff32L,
        ROWS as u64,
        K1 as u32,
        32,
        K1 * 2,
        &data1,
    )
    .unwrap();
    let v2_h2 = write_suple002_compressed(
        dir_v2.join("t2.ple"),
        Suple002Codec::Fp8PairHuff4L,
        ROWS as u64,
        K2 as u32,
        1,
        K2,
        &data2,
    )
    .unwrap();

    let make_descs = |shas: [&[u8; 32]; 3]| -> Vec<EmbeddingTableDesc> {
        vec![
            EmbeddingTableDesc {
                id: 0,
                name: "t0".to_string(),
                rows: ROWS as u64,
                embedding_width: K0 as u32,
                row_bytes: (K0 * 2) as u32,
                shard_filename: "t0.ple".to_string(),
                shard_sha256: shas[0].to_vec(),
                ..EmbeddingTableDesc::default()
            },
            EmbeddingTableDesc {
                id: 1,
                name: "t1".to_string(),
                rows: ROWS as u64,
                embedding_width: K1 as u32,
                row_bytes: (K1 * 2) as u32,
                shard_filename: "t1.ple".to_string(),
                shard_sha256: shas[1].to_vec(),
                ..EmbeddingTableDesc::default()
            },
            EmbeddingTableDesc {
                id: 2,
                name: "t2".to_string(),
                rows: ROWS as u64,
                embedding_width: K2 as u32,
                row_bytes: K2 as u32,
                shard_filename: "t2.ple".to_string(),
                shard_sha256: shas[2].to_vec(),
                ..EmbeddingTableDesc::default()
            },
        ]
    };

    let sym_bundle = SerializedProgramBundle {
        version: PROGRAM_BUNDLE_VERSION,
        pipelines: vec![
            PipelineSpec {
                fn_name: "prefill_emit_seed".to_string(),
                archive_label: "prefill_emit_seed".to_string(),
                req_threads_x: 0,
                support_icb: false,
            },
            PipelineSpec {
                fn_name: "decode_fold_3tables".to_string(),
                archive_label: "decode_fold_3tables".to_string(),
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
                        SymbolicArg::BufferOffset { slot: 0, allocation_id: 1, byte_offset: 0 },
                        SymbolicArg::BufferOffset { slot: 1, allocation_id: 2, byte_offset: 0 },
                        SymbolicArg::BufferOffset { slot: 2, allocation_id: 3, byte_offset: 0 },
                        SymbolicArg::BufferOffset { slot: 3, allocation_id: 4, byte_offset: 0 },
                        SymbolicArg::BufferOffset { slot: 4, allocation_id: 6, byte_offset: 0 },
                    ],
                }],
            },
            SerializedProgram {
                name: "decode_b1".to_string(),
                ops: vec![SymbolicOp::ComputeDispatch {
                    pipeline_idx: 1,
                    grid: [1, 1, 1],
                    tg: [1, 1, 1],
                    tg_mem_bytes: 0,
                    barrier_before: 0,
                    bindings: vec![
                        SymbolicArg::BufferOffset { slot: 0, allocation_id: 1, byte_offset: 0 },
                        SymbolicArg::BufferOffset { slot: 1, allocation_id: 2, byte_offset: 0 },
                        SymbolicArg::BufferOffset { slot: 2, allocation_id: 3, byte_offset: 0 },
                        SymbolicArg::BufferOffset { slot: 3, allocation_id: 4, byte_offset: 0 },
                        SymbolicArg::BufferOffset { slot: 4, allocation_id: 10, byte_offset: 0 },
                        SymbolicArg::BufferOffset { slot: 5, allocation_id: 11, byte_offset: 0 },
                        SymbolicArg::BufferOffset { slot: 6, allocation_id: 12, byte_offset: 0 },
                        SymbolicArg::BufferOffset { slot: 7, allocation_id: 6, byte_offset: 0 },
                    ],
                }],
            },
        ],
    };
    let prog_bytes = serde_json::to_vec(&sym_bundle).unwrap();

    let mut allocs = base_wave6_allocations();
    allocs.push(make_retained_alloc(10, "emb.t0", 1024));
    allocs.push(make_retained_alloc(11, "emb.t1", 1024));
    allocs.push(make_retained_alloc(12, "emb.t2", 1024));

    let graphs = vec![
        GraphContract {
            name: "terminal_prefill_4".to_string(),
            kind: ProgramKind::TerminalPrefill as i32,
            batch_capacity: 1,
            token_capacity: 4,
            state_rows_per_request: 1,
            inputs: vec![
                ValueBinding { allocation_id: 1, byte_offset: 0, source: ValueSource::FrameIndex as i32, indexing: InputIndexing::Scalar as i32, ..Default::default() },
                ValueBinding { allocation_id: 2, byte_offset: 0, source: ValueSource::SubmissionSequence as i32, indexing: InputIndexing::Scalar as i32, ..Default::default() },
                ValueBinding { allocation_id: 3, byte_offset: 0, source: ValueSource::RequestSlot as i32, indexing: InputIndexing::SubmissionRow as i32, ..Default::default() },
                ValueBinding { allocation_id: 4, byte_offset: 0, source: ValueSource::RequestGeneration as i32, indexing: InputIndexing::SubmissionRow as i32, ..Default::default() },
            ],
            ..Default::default()
        },
        GraphContract {
            name: "decode_b1".to_string(),
            kind: ProgramKind::Decode as i32,
            batch_capacity: 1,
            token_capacity: 1,
            state_rows_per_request: 1,
            embedding_tables: vec![0, 1, 2],
            inputs: vec![
                ValueBinding { allocation_id: 1, byte_offset: 0, source: ValueSource::FrameIndex as i32, indexing: InputIndexing::Scalar as i32, ..Default::default() },
                ValueBinding { allocation_id: 2, byte_offset: 0, source: ValueSource::SubmissionSequence as i32, indexing: InputIndexing::Scalar as i32, ..Default::default() },
                ValueBinding { allocation_id: 3, byte_offset: 0, source: ValueSource::RequestSlot as i32, indexing: InputIndexing::SubmissionRow as i32, ..Default::default() },
                ValueBinding { allocation_id: 4, byte_offset: 0, source: ValueSource::RequestGeneration as i32, indexing: InputIndexing::SubmissionRow as i32, ..Default::default() },
                ValueBinding { allocation_id: 5, byte_offset: 0, source: ValueSource::PendingToken as i32, indexing: InputIndexing::SubmissionRow as i32, ..Default::default() },
                ValueBinding {
                    allocation_id: 10,
                    byte_offset: 0,
                    source: ValueSource::EmbeddingRows as i32,
                    indexing: InputIndexing::PackedToken as i32,
                    embedding_table_id: 0,
                    ..Default::default()
                },
                ValueBinding {
                    allocation_id: 11,
                    byte_offset: 0,
                    source: ValueSource::EmbeddingRows as i32,
                    indexing: InputIndexing::PackedToken as i32,
                    embedding_table_id: 1,
                    ..Default::default()
                },
                ValueBinding {
                    allocation_id: 12,
                    byte_offset: 0,
                    source: ValueSource::EmbeddingRows as i32,
                    indexing: InputIndexing::PackedToken as i32,
                    embedding_table_id: 2,
                    ..Default::default()
                },
            ],
            ..Default::default()
        },
    ];

    let serving_v1 = base_wave6_serving_contract(
        "test/suple001-baseline",
        "suple001-baseline-v1",
        None,
        make_descs([&v1_h0.sha256, &v1_h1.sha256, &v1_h2.sha256]),
        graphs.clone(),
    );
    let serving_v2 = base_wave6_serving_contract(
        "test/suple002-compressed",
        "suple002-compressed-v2",
        None,
        make_descs([&v2_h0.sha256, &v2_h1.sha256, &v2_h2.sha256]),
        graphs,
    );

    let auth_v1 = sign_and_write_test_ingot(
        &dir_v1,
        "suple001.safetensors",
        "suple001-baseline-v1",
        "https://example.invalid/suple001",
        0x41,
        0x51,
        serving_v1,
        allocs.clone(),
        &archive_bytes,
        &prog_bytes,
    );
    let auth_v2 = sign_and_write_test_ingot(
        &dir_v2,
        "suple002.safetensors",
        "suple002-compressed-v2",
        "https://example.invalid/suple002",
        0x42,
        0x52,
        serving_v2,
        allocs,
        &archive_bytes,
        &prog_bytes,
    );

    let out_v1 = run_wave6_engine_prompt(
        &auth_v1,
        wave6_disk_load_config(&dir_v1, 128 * 1024),
        6,
        "SUPLE001 baseline E2E",
    )
    .await;
    let out_v2 = run_wave6_engine_prompt(
        &auth_v2,
        wave6_disk_load_config(&dir_v2, 128 * 1024),
        6,
        "SUPLE002 compressed E2E",
    )
    .await;

    assert_eq!(out_v1.len(), 6);
    assert_eq!(
        out_v1, out_v2,
        "SUPLE002 serving output must match SUPLE001 bit-for-bit"
    );
}

#[test]
fn e2e_metal4_suple002_gpu_decoder_abi_fallback_accounting_luts_and_bounds() {
    let dir = temp_dir("suple002_gpu_abi");
    let _c = TempCleanup(dir.clone());

    let archive_bytes = compile_test_mtl4_archive(
        &dir,
        "ple_abi_stub.mtl4archive",
        SUPLE002_GPU_ABI_STUB_MSL,
        &["ple_decode_bf16_tans_4l", "ple_decode_fp8_pairhuff_4l"],
    );
    let archive_path = dir.join("loaded_abi.mtl4archive");
    fs::write(&archive_path, &archive_bytes).unwrap();

    let dev = Arc::new(Device::open(0).expect("Metal 4 device"));
    let archive = dev.open_archive(&archive_path).expect("open precompiled archive");
    // Cap cached LUTs at 2 so we exercise LRU eviction + residency rebuild explicitly!
    let shared_decoder =
        Arc::new(Suple002GpuDecoder::from_archive_with_lut_cap(Arc::clone(&dev), &archive, 2).unwrap());
    assert!(shared_decoder.supports_codec(Suple002Codec::Bf16Tans4L));
    assert!(shared_decoder.supports_codec(Suple002Codec::Fp8PairHuff4L));
    assert!(!shared_decoder.supports_codec(Suple002Codec::Fp8Tans4L));

    // Create 3 distinct BF16 tables (different exponent shifts => 3 distinct LUTs) all using table_id=0,
    // plus 1 FP8 tANS table (no bound PSO => CPU fallback).
    let rows = 20usize;
    let k = 256usize;
    let mut stores: Vec<EmbeddingTableStore> = Vec::new();
    let mut lut_tags: Vec<u16> = Vec::new();
    for shift in [0u16, 16, 32] {
        let mut raw = make_skewed_bf16(rows, k, 0xA000 + u64::from(shift));
        for c in raw.chunks_exact_mut(2) {
            let w = u16::from_le_bytes([c[0], c[1]]);
            let exp = (((w >> 7) & 0xFF) + shift) & 0xFF;
            c.copy_from_slice(&((w & 0x807F) | (exp << 7)).to_le_bytes());
        }
        let sub = dir.join(format!("s_{shift}"));
        let hdr = write_suple002_compressed(
            sub.join("t0.ple"),
            Suple002Codec::Bf16Tans4L,
            rows as u64,
            k as u32,
            1,
            k * 2,
            &raw,
        )
        .unwrap();
        let desc = EmbeddingTableDesc {
            id: 0,
            name: "t0".to_string(),
            rows: rows as u64,
            embedding_width: k as u32,
            row_bytes: (k * 2) as u32,
            shard_filename: "t0.ple".to_string(),
            shard_sha256: hdr.sha256.to_vec(),
            ..Default::default()
        };
        let store_no_gpu = EmbeddingTableStore::open_from_dir(&[desc.clone()], &sub, 128 * 1024, true)
            .unwrap()
            .with_runtime_config(EmbeddingTableRuntimeConfig {
                storage: EmbeddingTableStorage::Disk,
                cache_size_bytes: 0,
                resident_scales: false,
                worker_threads: 2,
            })
            .unwrap();
        let base_ram = store_no_gpu.host_ram_bytes();
        let store = store_no_gpu.with_suple002_gpu_decoder(Arc::clone(&shared_decoder));
        // R1-SF3: host_ram_bytes() includes GPU decoder wired UMA buffers!
        assert_eq!(store.host_ram_bytes(), base_ram + shared_decoder.memory_bytes());
        let lut0 = u32::from_le_bytes(store.shard(0).unwrap().suple002_meta().unwrap().lut_raw[0..4].try_into().unwrap());
        lut_tags.push(((lut0 ^ (lut0 >> 16)) & 0xFFFF) as u16);
        stores.push(store);
    }

    // Verify all 3 tables have distinct LUT tags; interleave across growing batch sizes (1 -> 4 -> 16)
    // to exercise geometric scratch growth, distinct-LUT isolation on table_id=0, and cap-2 LRU eviction!
    assert_ne!(lut_tags[0], lut_tags[1]);
    assert_ne!(lut_tags[1], lut_tags[2]);
    for batch_len in [1usize, 4, 16] {
        let ids: Vec<u64> = (0..batch_len as u64).collect();
        for (si, store) in stores.iter_mut().enumerate() {
            let actual_w0 = {
                let got = store.gather_rows(0, &ids).unwrap();
                assert_eq!(got.len(), batch_len * k * 2);
                u16::from_le_bytes([got[0], got[1]])
            };
            // Verify stub output carries this exact store's LUT tag (no cross-store aliasing!).
            let pf = superalloy_forge::PleFile::open(store.shard(0).unwrap().path.clone(), false).unwrap();
            let mut comp_blk0 = vec![0u8; store.shard(0).unwrap().suple002_meta().unwrap().header.max_block_bytes as usize];
            pf.read_compressed_block(0, &mut comp_blk0).unwrap();
            let expected_w0 = u16::from(comp_blk0[0]) ^ lut_tags[si];
            assert_eq!(actual_w0, expected_w0, "LUT mismatch on store {si} at B={batch_len}");
            // Cached LUT count stays strictly bounded <= cap (2)!
            assert!(shared_decoder.cached_lut_count() <= 2);
        }
    }
    for store in &stores {
        assert_eq!(store.gpu_blocks_decoded(), 1 + 4 + 16);
        assert_eq!(store.cpu_blocks_decoded(), 0);
    }

    // CPU fallback when codec PSO (fp8_tans_4l) is absent from bound archive:
    let fp8_raw = make_skewed_fp8(16, 128, 0x4040_5050);
    let fp8_sub = dir.join("cpu_fb");
    let fp8_hdr = write_suple002_compressed(
        fp8_sub.join("fb.ple"),
        Suple002Codec::Fp8Tans4L,
        16,
        128,
        1,
        128,
        &fp8_raw,
    )
    .unwrap();
    let fp8_desc = EmbeddingTableDesc {
        id: 0,
        name: "fb".to_string(),
        rows: 16,
        embedding_width: 128,
        row_bytes: 128,
        shard_filename: "fb.ple".to_string(),
        shard_sha256: fp8_hdr.sha256.to_vec(),
        ..Default::default()
    };
    let mut fb_store = EmbeddingTableStore::open_from_dir(&[fp8_desc], &fp8_sub, 64 * 1024, true)
        .unwrap()
        .with_suple002_gpu_decoder(Arc::clone(&shared_decoder))
        .with_runtime_config(EmbeddingTableRuntimeConfig {
            storage: EmbeddingTableStorage::Disk,
            cache_size_bytes: 0,
            resident_scales: false,
            worker_threads: 2,
        })
        .unwrap();
    let got_fb = fb_store.gather_rows(0, &[15, 0, 8]).unwrap();
    assert_eq!(&got_fb[0..128], &fp8_raw[15 * 128..16 * 128]);
    assert_eq!(&got_fb[128..256], &fp8_raw[0..128]);
    assert_eq!(&got_fb[256..384], &fp8_raw[8 * 128..9 * 128]);
    assert_eq!(fb_store.cpu_blocks_decoded(), 3);
    assert_eq!(fb_store.gpu_blocks_decoded(), 0);

    // Direct `decode_blocks` fail-closed validation on invalid `block_offsets`:
    let meta0 = stores[0].shard(0).unwrap().suple002_meta().unwrap();
    let mut out_1 = vec![0u8; k * 2];
    let mut out_2 = vec![0u8; 2 * k * 2];
    let dummy_slab = vec![0u8; 1024];
    assert!(shared_decoder.decode_blocks(0, meta0, &dummy_slab, &[], &mut []).is_err());
    assert!(shared_decoder.decode_blocks(0, meta0, &dummy_slab, &[4, 400], &mut out_1).is_err());
    assert!(shared_decoder.decode_blocks(0, meta0, &dummy_slab, &[0, 400, 300], &mut out_2).is_err());
    assert!(shared_decoder.decode_blocks(0, meta0, &dummy_slab, &[0, 399, 800], &mut out_2).is_err());
    assert!(shared_decoder.decode_blocks(0, meta0, &dummy_slab, &[0, 2048], &mut out_1).is_err());
}

/// Real bit-exact MSL 4.1 `ple_decode_fp8_pairhuff_1l` kernel + minimal serving kernels
/// proving `NativeModel::load` wires `Suple002GpuDecoder` automatically when `ple_decode_*` PSOs
/// are compiled into the ingot's `.mtl4archive` and produces bit-exact decoded rows and tokens.
const SUPLE002_NATIVE_BOOT_GPU_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct GrainPleLosslessParams {
    uint B;
    uint K;
    uint out_stride;
    uint rows_per_sg;
    uint table_num_rows;
    uint flags;
    uint _pad0;
    uint _pad1;
};

kernel void ple_decode_fp8_pairhuff_1l(
    device const uchar* slab              [[buffer(0)]],
    device const ulong* row_offsets       [[buffer(1)]],
    device const uint* row_ids            [[buffer(2)]],
    device const ushort* pair_lut         [[buffer(3)]],
    device uchar* out_rows                [[buffer(4)]],
    constant GrainPleLosslessParams& p    [[buffer(5)]],
    uint gid                              [[thread_position_in_grid]])
{
    if (gid >= p.B || p.K == 0u) return;
    uint row_id = ((p.flags & 1u) != 0u) ? gid : row_ids[gid];
    if (row_id >= p.table_num_rows) return;
    uint K = p.K;
    uint out_stride = (p.out_stride >= K) ? p.out_stride : K;
    uint num_pairs = (K + 1u) >> 1u;
    device const uchar* row_ptr = slab + row_offsets[row_id];
    device const uchar* sm_ptr = row_ptr;
    device const uchar* stream = row_ptr + num_pairs;
    device uchar* dst_row = out_rows + ulong(gid) * ulong(out_stride);
    uint b = uint(stream[0]) | (uint(stream[1]) << 8u);
    uint avail = 16u;
    uint cursor = 2u;
    for (uint pidx = 0u; pidx < num_pairs; ++pidx) {
        uint entry = uint(pair_lut[b & 0x7FFu]);
        uint clen = (entry >> 7u) & 0x0Fu;
        b >>= clen;
        avail -= clen;
        uint sm_pair = uint(sm_ptr[pidx]);
        uint sm_lo = ((sm_pair & 0x08u) << 4u) | (sm_pair & 0x07u);
        uint sm_hi = ((sm_pair & 0x80u) << 8u) | ((sm_pair & 0x70u) << 4u);
        uint fp8_pair = sm_lo | sm_hi | (entry & 0x7878u);
        uint k0 = pidx << 1u;
        dst_row[k0] = uchar(fp8_pair & 0xFFu);
        if (k0 + 1u < K) {
            dst_row[k0 + 1u] = uchar((fp8_pair >> 8u) & 0xFFu);
        }
        if (pidx + 1u < num_pairs && avail < 16u) {
            b |= uint(stream[cursor++]) << avail;
            avail += 8u;
            if (avail < 16u) {
                b |= uint(stream[cursor++]) << avail;
                avail += 8u;
            }
        }
    }
}

kernel void prefill_emit_seed_1t(
    device const int* frame_index_buf [[buffer(0)]],
    device const long* submission_seq_buf [[buffer(1)]],
    device const int* request_slots [[buffer(2)]],
    device const long* request_gens [[buffer(3)]],
    device long* completion_records [[buffer(4)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid != 0) return;
    int frame = frame_index_buf[0] & 1;
    long seq = submission_seq_buf[0];
    uint base = uint(frame) * 2u * 24u;
    for (uint i = 0; i < 48u; ++i) completion_records[base + i] = 0;
    if (request_slots[0] <= 0) {
        completion_records[base + 5] = 0;
        completion_records[base + 12] = -1;
        completion_records[base + 13] = -1;
        return;
    }
    completion_records[base + 0] = request_gens[0];
    completion_records[base + 1] = seq;
    completion_records[base + 2] = 4;
    completion_records[base + 3] = 1;
    completion_records[base + 4] = 65;
    completion_records[base + 5] = 1;
    completion_records[base + 8] = 1;
    completion_records[base + 12] = -1;
    completion_records[base + 13] = -1;
    completion_records[base + 15] = 1;
    completion_records[base + 16] = 65;
    for (uint k = 1; k < 8u; ++k) completion_records[base + 16 + k] = -1;
}

kernel void decode_fold_1table(
    device const int* frame_index_buf [[buffer(0)]],
    device const long* submission_seq_buf [[buffer(1)]],
    device const int* request_slots [[buffer(2)]],
    device const long* request_gens [[buffer(3)]],
    device const uint* emb0 [[buffer(4)]],
    device long* completion_records [[buffer(5)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid != 0) return;
    int frame = frame_index_buf[0] & 1;
    long seq = submission_seq_buf[0];
    uint base = uint(frame) * 2u * 24u;
    for (uint i = 0; i < 48u; ++i) completion_records[base + i] = 0;
    if (request_slots[0] <= 0) {
        completion_records[base + 5] = 0;
        completion_records[base + 12] = -1;
        completion_records[base + 13] = -1;
        return;
    }
    uint h = 0x811C9DC5u;
    for (uint i = 0; i < 32u; ++i) h = (h ^ emb0[i]) * 16777619u; // 128 B
    long tok = long(65u + (h % 26u));
    completion_records[base + 0] = request_gens[0];
    completion_records[base + 1] = seq;
    completion_records[base + 2] = 1;
    completion_records[base + 3] = 1;
    completion_records[base + 4] = tok;
    completion_records[base + 5] = 1;
    completion_records[base + 8] = 1;
    completion_records[base + 12] = -1;
    completion_records[base + 13] = -1;
    completion_records[base + 15] = 1;
    completion_records[base + 16] = tok;
    for (uint k = 1; k < 8u; ++k) completion_records[base + 16 + k] = -1;
}
"#;

#[tokio::test]
async fn e2e_metal4_native_model_boot_wires_suple002_gpu_decoder_gracefully() {
    let dir_gpu = temp_dir("suple002_boot_gpu");
    let dir_cpu = temp_dir("suple002_boot_cpu");
    let dir_v1 = temp_dir("suple002_boot_v1");
    let _c1 = TempCleanup(dir_gpu.clone());
    let _c2 = TempCleanup(dir_cpu.clone());
    let _c3 = TempCleanup(dir_v1.clone());

    // Archive WITH `ple_decode_fp8_pairhuff_1l` alongside serving pipelines.
    let archive_with_ple = compile_test_mtl4_archive(
        &dir_gpu,
        "boot_with_ple.mtl4archive",
        SUPLE002_NATIVE_BOOT_GPU_MSL,
        &[
            "prefill_emit_seed_1t",
            "decode_fold_1table",
            "ple_decode_fp8_pairhuff_1l",
        ],
    );
    // Archive WITHOUT any `ple_decode_*` PSO (serving pipelines only).
    let archive_no_ple = compile_test_mtl4_archive(
        &dir_cpu,
        "boot_no_ple.mtl4archive",
        SUPLE002_NATIVE_BOOT_GPU_MSL,
        &["prefill_emit_seed_1t", "decode_fold_1table"],
    );

    const ROWS: usize = 128;
    const K: usize = 128; // 128 B FP8
    let raw_fp8 = make_skewed_fp8(ROWS, K, 0xCAFE_BABE_1234_5678);

    let hdr_gpu = write_suple002_compressed(
        dir_gpu.join("t0.ple"),
        Suple002Codec::Fp8PairHuff1L,
        ROWS as u64,
        K as u32,
        1,
        K,
        &raw_fp8,
    )
    .unwrap();
    let hdr_cpu = write_suple002_compressed(
        dir_cpu.join("t0.ple"),
        Suple002Codec::Fp8PairHuff1L,
        ROWS as u64,
        K as u32,
        1,
        K,
        &raw_fp8,
    )
    .unwrap();
    let hdr_v1 = write_ple_shard(dir_v1.join("t0.ple"), ROWS as u64, K, &raw_fp8).unwrap();

    let sym_bundle = SerializedProgramBundle {
        version: PROGRAM_BUNDLE_VERSION,
        pipelines: vec![
            PipelineSpec {
                fn_name: "prefill_emit_seed_1t".to_string(),
                archive_label: "prefill_emit_seed_1t".to_string(),
                req_threads_x: 0,
                support_icb: false,
            },
            PipelineSpec {
                fn_name: "decode_fold_1table".to_string(),
                archive_label: "decode_fold_1table".to_string(),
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
                        SymbolicArg::BufferOffset { slot: 0, allocation_id: 1, byte_offset: 0 },
                        SymbolicArg::BufferOffset { slot: 1, allocation_id: 2, byte_offset: 0 },
                        SymbolicArg::BufferOffset { slot: 2, allocation_id: 3, byte_offset: 0 },
                        SymbolicArg::BufferOffset { slot: 3, allocation_id: 4, byte_offset: 0 },
                        SymbolicArg::BufferOffset { slot: 4, allocation_id: 6, byte_offset: 0 },
                    ],
                }],
            },
            SerializedProgram {
                name: "decode_b1".to_string(),
                ops: vec![SymbolicOp::ComputeDispatch {
                    pipeline_idx: 1,
                    grid: [1, 1, 1],
                    tg: [1, 1, 1],
                    tg_mem_bytes: 0,
                    barrier_before: 0,
                    bindings: vec![
                        SymbolicArg::BufferOffset { slot: 0, allocation_id: 1, byte_offset: 0 },
                        SymbolicArg::BufferOffset { slot: 1, allocation_id: 2, byte_offset: 0 },
                        SymbolicArg::BufferOffset { slot: 2, allocation_id: 3, byte_offset: 0 },
                        SymbolicArg::BufferOffset { slot: 3, allocation_id: 4, byte_offset: 0 },
                        SymbolicArg::BufferOffset { slot: 4, allocation_id: 10, byte_offset: 0 },
                        SymbolicArg::BufferOffset { slot: 5, allocation_id: 6, byte_offset: 0 },
                    ],
                }],
            },
        ],
    };
    let prog_bytes = serde_json::to_vec(&sym_bundle).unwrap();

    let mut allocs = base_wave6_allocations();
    allocs.push(make_retained_alloc(10, "emb.t0", 1024));

    let graphs = vec![
        GraphContract {
            name: "terminal_prefill_4".to_string(),
            kind: ProgramKind::TerminalPrefill as i32,
            batch_capacity: 1,
            token_capacity: 4,
            state_rows_per_request: 1,
            inputs: vec![
                ValueBinding { allocation_id: 1, byte_offset: 0, source: ValueSource::FrameIndex as i32, indexing: InputIndexing::Scalar as i32, ..Default::default() },
                ValueBinding { allocation_id: 2, byte_offset: 0, source: ValueSource::SubmissionSequence as i32, indexing: InputIndexing::Scalar as i32, ..Default::default() },
                ValueBinding { allocation_id: 3, byte_offset: 0, source: ValueSource::RequestSlot as i32, indexing: InputIndexing::SubmissionRow as i32, ..Default::default() },
                ValueBinding { allocation_id: 4, byte_offset: 0, source: ValueSource::RequestGeneration as i32, indexing: InputIndexing::SubmissionRow as i32, ..Default::default() },
            ],
            ..Default::default()
        },
        GraphContract {
            name: "decode_b1".to_string(),
            kind: ProgramKind::Decode as i32,
            batch_capacity: 1,
            token_capacity: 1,
            state_rows_per_request: 1,
            embedding_tables: vec![0],
            inputs: vec![
                ValueBinding { allocation_id: 1, byte_offset: 0, source: ValueSource::FrameIndex as i32, indexing: InputIndexing::Scalar as i32, ..Default::default() },
                ValueBinding { allocation_id: 2, byte_offset: 0, source: ValueSource::SubmissionSequence as i32, indexing: InputIndexing::Scalar as i32, ..Default::default() },
                ValueBinding { allocation_id: 3, byte_offset: 0, source: ValueSource::RequestSlot as i32, indexing: InputIndexing::SubmissionRow as i32, ..Default::default() },
                ValueBinding { allocation_id: 4, byte_offset: 0, source: ValueSource::RequestGeneration as i32, indexing: InputIndexing::SubmissionRow as i32, ..Default::default() },
                ValueBinding { allocation_id: 5, byte_offset: 0, source: ValueSource::PendingToken as i32, indexing: InputIndexing::SubmissionRow as i32, ..Default::default() },
                ValueBinding {
                    allocation_id: 10,
                    byte_offset: 0,
                    source: ValueSource::EmbeddingRows as i32,
                    indexing: InputIndexing::PackedToken as i32,
                    embedding_table_id: 0,
                    ..Default::default()
                },
            ],
            ..Default::default()
        },
    ];

    let make_desc = |sha: &[u8; 32]| -> Vec<EmbeddingTableDesc> {
        vec![EmbeddingTableDesc {
            id: 0,
            name: "t0".to_string(),
            rows: ROWS as u64,
            embedding_width: K as u32,
            row_bytes: K as u32,
            shard_filename: "t0.ple".to_string(),
            shard_sha256: sha.to_vec(),
            ..Default::default()
        }]
    };

    let auth_gpu = sign_and_write_test_ingot(
        &dir_gpu,
        "suple002_gpu.safetensors",
        "suple002-boot-gpu-v1",
        "https://example.invalid/suple002-gpu",
        0x61,
        0x71,
        base_wave6_serving_contract(
            "test/suple002-boot-gpu",
            "suple002-boot-gpu-v1",
            None,
            make_desc(&hdr_gpu.sha256),
            graphs.clone(),
        ),
        allocs.clone(),
        &archive_with_ple,
        &prog_bytes,
    );
    let auth_cpu = sign_and_write_test_ingot(
        &dir_cpu,
        "suple002_cpu.safetensors",
        "suple002-boot-cpu-v1",
        "https://example.invalid/suple002-cpu",
        0x62,
        0x72,
        base_wave6_serving_contract(
            "test/suple002-boot-cpu",
            "suple002-boot-cpu-v1",
            None,
            make_desc(&hdr_cpu.sha256),
            graphs.clone(),
        ),
        allocs.clone(),
        &archive_no_ple,
        &prog_bytes,
    );
    let auth_v1 = sign_and_write_test_ingot(
        &dir_v1,
        "suple001_with_ple_archive.safetensors",
        "suple001-boot-v1",
        "https://example.invalid/suple001-boot",
        0x63,
        0x73,
        base_wave6_serving_contract(
            "test/suple001-boot",
            "suple001-boot-v1",
            None,
            make_desc(&hdr_v1.sha256),
            graphs,
        ),
        allocs,
        &archive_with_ple,
        &prog_bytes,
    );

    // 1. SUPLE002 + archive containing `ple_decode_fp8_pairhuff_1l`:
    //    `NativeModel::load` MUST attach `Suple002GpuDecoder` and decode bit-exact on GPU!
    let mut cfg_gpu = wave6_disk_load_config(&dir_gpu, 0);
    cfg_gpu.embedding_table_config.cache_size_bytes = 0;
    let mut model_gpu = NativeModel::load(&auth_gpu, cfg_gpu).expect("load SUPLE002 GPU model");
    let store_gpu = model_gpu
        .embedding_store_mut()
        .expect("embedding store open");
    assert!(store_gpu.has_suple002_tables());
    let dec = store_gpu
        .suple002_gpu_decoder()
        .expect("NativeModel::load must attach Suple002GpuDecoder when ple_decode_* PSO is present");
    assert!(dec.supports_codec(Suple002Codec::Fp8PairHuff1L));
    assert!(!dec.supports_codec(Suple002Codec::Bf16Tans4L));

    let sample_ids = [0u64, 17, 65, 127];
    let got_gpu = store_gpu.gather_rows(0, &sample_ids).unwrap().to_vec();
    for (i, &rid) in sample_ids.iter().enumerate() {
        let off = (rid as usize) * K;
        assert_eq!(
            &got_gpu[i * K..(i + 1) * K],
            &raw_fp8[off..off + K],
            "GPU-decoded row {rid} must be bit-exact"
        );
    }
    assert_eq!(store_gpu.gpu_blocks_decoded(), sample_ids.len() as u64);
    assert_eq!(store_gpu.cpu_blocks_decoded(), 0);
    drop(model_gpu);

    // 2. SUPLE002 + archive WITHOUT `ple_decode_*` PSOs:
    //    `NativeModel::load` MUST leave `gpu_decoder = None` gracefully and decode bit-exact on CPU!
    let mut cfg_cpu = wave6_disk_load_config(&dir_cpu, 0);
    cfg_cpu.embedding_table_config.cache_size_bytes = 0;
    let mut model_cpu = NativeModel::load(&auth_cpu, cfg_cpu).expect("load SUPLE002 CPU model");
    let store_cpu = model_cpu
        .embedding_store_mut()
        .expect("embedding store open");
    assert!(store_cpu.has_suple002_tables());
    assert!(
        store_cpu.suple002_gpu_decoder().is_none(),
        "gpu_decoder must remain None when archive has no ple_decode_* PSOs"
    );
    let got_cpu = store_cpu.gather_rows(0, &sample_ids).unwrap().to_vec();
    assert_eq!(got_cpu, got_gpu);
    assert_eq!(store_cpu.gpu_blocks_decoded(), 0);
    assert_eq!(store_cpu.cpu_blocks_decoded(), sample_ids.len() as u64);
    drop(model_cpu);

    // 3. SUPLE001 + archive even WITH `ple_decode_fp8_pairhuff_1l`:
    //    `NativeModel::load` MUST leave `gpu_decoder = None` (zero unused Metal resources)!
    let mut cfg_v1 = wave6_disk_load_config(&dir_v1, 0);
    cfg_v1.embedding_table_config.cache_size_bytes = 0;
    let model_v1 = NativeModel::load(&auth_v1, cfg_v1).expect("load SUPLE001 model");
    let store_v1 = model_v1.embedding_store().expect("embedding store open");
    assert!(!store_v1.has_suple002_tables());
    assert!(
        store_v1.suple002_gpu_decoder().is_none(),
        "gpu_decoder must remain None for SUPLE001-only stores"
    );
    drop(model_v1);

    // 4. Full Metal 4 serving output parity across GPU-decoded SUPLE002, CPU-decoded SUPLE002,
    //    and uncompressed SUPLE001 baseline.
    let out_gpu = run_wave6_engine_prompt(
        &auth_gpu,
        wave6_disk_load_config(&dir_gpu, 0),
        6,
        "SUPLE002 NativeModel GPU boot",
    )
    .await;
    let out_cpu = run_wave6_engine_prompt(
        &auth_cpu,
        wave6_disk_load_config(&dir_cpu, 0),
        6,
        "SUPLE002 NativeModel CPU boot",
    )
    .await;
    let out_v1 = run_wave6_engine_prompt(
        &auth_v1,
        wave6_disk_load_config(&dir_v1, 0),
        6,
        "SUPLE001 NativeModel baseline",
    )
    .await;
    assert_eq!(out_gpu.len(), 6);
    assert_eq!(out_gpu, out_v1, "GPU-decoded SUPLE002 serving output must match SUPLE001");
    assert_eq!(out_cpu, out_v1, "CPU-decoded SUPLE002 serving output must match SUPLE001");
}

#[test]
#[ignore = "requires sibling ../grain checkout with kernels/sidecar/ple_lossless_decode.metal"]
fn e2e_metal4_suple002_real_grain_all_8_psos() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let candidates = [
        manifest_dir.join("../../grain"),
        manifest_dir.join("../../../grain"),
    ];
    let grain_root = candidates
        .into_iter()
        .find(|p| p.join("include/grain/common.h").is_file())
        .expect("sibling `grain` checkout not found relative to CARGO_MANIFEST_DIR");

    let read_grain_file = |rel: &str| -> String {
        if let Ok(out) = std::process::Command::new("git")
            .arg("-C")
            .arg(&grain_root)
            .arg("show")
            .arg(format!("origin/main:{rel}"))
            .output()
        {
            if out.status.success() {
                if let Ok(s) = String::from_utf8(out.stdout) {
                    return s;
                }
            }
        }
        fs::read_to_string(grain_root.join(rel))
            .unwrap_or_else(|e| panic!("failed reading {rel} from sibling grain checkout: {e}"))
    };

    let common_h = read_grain_file("include/grain/common.h");
    let sidecar_h = read_grain_file("include/grain/abi/hybrid_sidecar.h");
    let kernel_src = read_grain_file("kernels/sidecar/ple_lossless_decode.metal");

    let dir = temp_dir("suple002_real_grain_8pso");
    let _c = TempCleanup(dir.clone());

    let inlined_msl = format!(
        "#include <metal_stdlib>\n{common_h}\n{}\n{}",
        sidecar_h.replace("#include \"grain/common.h\"", ""),
        kernel_src
            .replace("#include <metal_stdlib>", "")
            .replace("#include \"grain/common.h\"", "")
            .replace("#include \"grain/abi/hybrid_sidecar.h\"", "")
    );

    let all_psos: Vec<&str> = Suple002Codec::ALL_COMPRESSED
        .iter()
        .map(|c| c.gpu_kernel_name().unwrap())
        .collect();
    let archive_bytes =
        compile_test_mtl4_archive(&dir, "real_grain_ple.mtl4archive", &inlined_msl, &all_psos);
    let archive_path = dir.join("real_grain_loaded.mtl4archive");
    fs::write(&archive_path, &archive_bytes).unwrap();

    let dev = Arc::new(Device::open(0).expect("Metal 4 device"));
    let archive = dev.open_archive(&archive_path).expect("open real grain archive");

    for (idx, &codec) in Suple002Codec::ALL_COMPRESSED.iter().enumerate() {
        let is_bf16 = codec.elem_bytes() == Some(2);
        let (rows, k, rpb) = if is_bf16 {
            (18usize, 3072usize, 1u32)
        } else if codec == Suple002Codec::Fp8PairHuff1L {
            (32usize, 128usize, 1u32)
        } else {
            (20usize, 2048usize, 1u32)
        };
        let rb = k * (codec.elem_bytes().unwrap() as usize);
        let raw = if is_bf16 {
            make_skewed_bf16(rows, k, 0xFACE_0000 + idx as u64)
        } else {
            make_skewed_fp8(rows, k, 0xBEEF_0000 + idx as u64)
        };
        let shard_name = format!("real_grain_{}.ple", codec.as_str());
        let hdr = write_suple002_compressed(
            dir.join(&shard_name),
            codec,
            rows as u64,
            k as u32,
            rpb,
            rb,
            &raw,
        )
        .unwrap();

        let desc = EmbeddingTableDesc {
            id: 0,
            name: codec.as_str().to_string(),
            rows: rows as u64,
            embedding_width: k as u32,
            row_bytes: rb as u32,
            shard_filename: shard_name,
            shard_sha256: hdr.sha256.to_vec(),
            ..Default::default()
        };
        let mut store = EmbeddingTableStore::open_from_dir(&[desc], &dir, 1024 * 1024, true)
            .unwrap()
            .with_suple002_gpu_archive(Arc::clone(&dev), &archive)
            .unwrap()
            .with_runtime_config(EmbeddingTableRuntimeConfig {
                storage: EmbeddingTableStorage::Disk,
                cache_size_bytes: 0,
                resident_scales: false,
                worker_threads: 4,
            })
            .unwrap();

        let ids: Vec<u64> = (0..rows as u64).rev().collect();
        let got = store.gather_rows(0, &ids).unwrap();
        for (i, &r) in ids.iter().enumerate() {
            assert_eq!(
                &got[i * rb..(i + 1) * rb],
                &raw[(r as usize) * rb..(r as usize + 1) * rb],
                "real grain Metal 4 GPU PSO mismatch for {}",
                codec.as_str()
            );
        }
        assert_eq!(
            store.gpu_blocks_decoded(),
            rows as u64,
            "GPU PSO must run for {}",
            codec.as_str()
        );
        assert_eq!(store.cpu_blocks_decoded(), 0);
    }
}
