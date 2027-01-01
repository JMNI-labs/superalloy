//! Standalone Metal 4 end-to-end integration tests for `SUPLE002` compressed `.ple` shards.
//!
//! Covers:
//! 1. Full `NativeModel` + `EngineHandle` Metal 4 serving parity (`SUPLE002` vs `SUPLE001`,
//!    including `rows_per_block=1` wide BF16/FP8 and `rows_per_block=32` packed head-rows).
//! 2. Zero-JIT Metal 4 [`Suple002GpuDecoder`] PSO dispatch parity (`0` bit mismatches vs CPU)
//!    plus automatic CPU fallback when a codec PSO is absent from the bound archive.
//! 3. Cross-check against all 8 real `ple_lossless_decode.metal` PSOs when sibling `grain`
//!    sources are present alongside the workspace.

mod common;

use std::fs;
use std::path::PathBuf;
use std::sync::Arc;

use common::{
    base_wave6_allocations, base_wave6_serving_contract, compile_test_mtl4_archive,
    make_retained_alloc, run_wave6_engine_prompt, sign_and_write_test_ingot, temp_dir,
    wave6_disk_load_config, TempCleanup,
};
use superalloy_forge::ple_store::{
    write_ple_shard, write_suple002_compressed, EmbeddingTableRuntimeConfig, EmbeddingTableStore,
    Suple002Codec,
};
use superalloy_forge::program_format::{
    PipelineSpec, SerializedProgram, SerializedProgramBundle, SymbolicArg, SymbolicOp,
    PROGRAM_BUNDLE_VERSION,
};
use superalloy_forge::EmbeddingTableStorage;
use superalloy_ingot::proto::*;
use superalloy_quench::Device;

fn make_skewed_bf16(rows: usize, k: usize, seed: u64) -> Vec<u8> {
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

fn make_skewed_fp8(rows: usize, k: usize, seed: u64) -> Vec<u8> {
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

/// Self-contained MSL 4.1 test-fixture implementing the exact 6-buffer `GrainPleLosslessParams`
/// ABI for `ple_decode_bf16_tans_4l` and `ple_decode_fp8_pairhuff_4l` (test-only fixture;
/// production serving loads precompiled archives with zero runtime JIT).
const SUPLE002_GPU_DECODE_FIXTURE_MSL: &str = r#"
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

static inline uint lane_elem_count_blk4(uint K, uint NL, uint lane) {
    uint blk_span = NL * 4u;
    uint full_blks = K / blk_span;
    uint rem = K - full_blks * blk_span;
    uint base = lane * 4u;
    uint tail = (rem > base) ? min(4u, rem - base) : 0u;
    return full_blks * 4u + tail;
}

static inline uint lane_pair_count_blk4(uint K, uint NL, uint lane) {
    uint blk_span = NL * 4u;
    uint full_blks = K / blk_span;
    uint rem = K - full_blks * blk_span;
    uint base = lane * 4u;
    uint tail = (rem > base) ? min(4u, rem - base) : 0u;
    return full_blks * 2u + ((tail + 1u) >> 1u);
}

static inline uint unpack_10bit(device const uchar* hdr, uint s) {
    uint bit_off = s * 10u;
    uint byte_off = bit_off >> 3u;
    uint sh = bit_off & 7u;
    uint v = uint(hdr[byte_off]) | (uint(hdr[byte_off + 1u]) << 8u);
    if (sh > 6u) v |= uint(hdr[byte_off + 2u]) << 16u;
    return (v >> sh) & 1023u;
}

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

    const uint NL = 4u;
    const uint K = p.K;
    const uint out_stride = (p.out_stride >= K) ? p.out_stride : K;
    const uint w_sm_bytes = (K + 3u) & ~3u;
    const uint hdr_bytes = 5u;
    const uint blk_span = 16u;
    const uint num_blks = (K + blk_span - 1u) / blk_span;
    const uint full4 = K & ~3u;

    device const uchar* row_ptr = slab + row_offsets[row_id];
    device const uchar* sm_ptr = row_ptr;
    device const uchar* hdr = row_ptr + w_sm_bytes;
    device const uchar* stream = hdr + hdr_bytes;
    device ushort* dst = out_rows + ulong(gid) * ulong(out_stride);

    uint st[4], b[4], avail[4], lc[4];
    for (uint s = 0u; s < NL; ++s) {
        st[s] = unpack_10bit(hdr, s);
        lc[s] = lane_elem_count_blk4(K, NL, s);
        uint w0 = uint(stream[s]);
        uint w1 = uint(stream[NL + s]);
        uint w2 = uint(stream[2u * NL + s]);
        uint lead = clz(w0) - 24u;
        avail[s] = 7u - lead;
        b[s] = (w0 << (24u + lead)) << 1u;
        b[s] |= w1 << (24u - avail[s]); avail[s] += 8u;
        b[s] |= w2 << (24u - avail[s]); avail[s] += 8u;
    }
    uint cursor = 3u * NL;

    for (uint blk = 0u; blk < num_blks; ++blk) {
        for (uint j = 0u; j < 4u; ++j) {
            uint uidx = blk * 4u + j;
            uint exp_v[4];
            bool is_esc[4];
            bool any_esc = false;
            for (uint s = 0u; s < NL; ++s) {
                exp_v[s] = 0u;
                is_esc[s] = false;
                if (uidx < lc[s]) {
                    uint e = tans_lut[st[s]];
                    exp_v[s] = (e >> 16u) & 0xFFu;
                    is_esc[s] = (e & 0x80000000u) != 0u;
                    if (is_esc[s]) any_esc = true;
                    if (uidx + 1u < lc[s]) {
                        uint nb = (e >> 10u) & 0x3Fu;
                        uint bits = (nb == 0u) ? 0u : (b[s] >> (32u - nb));
                        b[s] <<= nb;
                        avail[s] -= nb;
                        st[s] = (e & 1023u) + bits;
                    }
                }
            }
            if (any_esc) {
                for (uint s = 0u; s < NL; ++s) {
                    if (uidx < lc[s] && is_esc[s]) {
                        if (avail[s] < 8u) {
                            b[s] |= uint(stream[cursor++]) << (24u - avail[s]);
                            avail[s] += 8u;
                        }
                        exp_v[s] = b[s] >> 24u;
                        b[s] <<= 8u;
                        avail[s] -= 8u;
                    }
                }
            }
            for (uint s = 0u; s < NL; ++s) {
                if (uidx < lc[s]) {
                    uint k = blk * blk_span + s * 4u + j;
                    uchar sm;
                    if (k < full4) {
                        uint grp = k & ~3u;
                        uint rem = k & 3u;
                        uint sr = (rem == 1u) ? 2u : ((rem == 2u) ? 1u : rem);
                        sm = sm_ptr[grp + sr];
                    } else {
                        sm = sm_ptr[k];
                    }
                    dst[k] = ushort(((uint(sm) & 0x80u) << 8u) | (exp_v[s] << 7u) | (uint(sm) & 0x7Fu));
                }
            }
            bool any1 = false;
            for (uint s = 0u; s < NL; ++s) {
                if (uidx + 1u < lc[s] && avail[s] < 16u) any1 = true;
            }
            if (any1) {
                bool any2 = false;
                for (uint s = 0u; s < NL; ++s) {
                    if (uidx + 1u < lc[s] && avail[s] < 16u) {
                        b[s] |= uint(stream[cursor++]) << (24u - avail[s]);
                        avail[s] += 8u;
                        if (avail[s] < 16u) any2 = true;
                    }
                }
                if (any2) {
                    for (uint s = 0u; s < NL; ++s) {
                        if (uidx + 1u < lc[s] && avail[s] < 16u) {
                            b[s] |= uint(stream[cursor++]) << (24u - avail[s]);
                            avail[s] += 8u;
                        }
                    }
                }
            }
        }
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

    const uint NL = 4u;
    const uint K = p.K;
    const uint out_stride = (p.out_stride >= K) ? p.out_stride : K;
    const uint w_sm_bytes = (K + 1u) >> 1u;
    const uint blk_span = 16u;
    const uint num_blks = (K + blk_span - 1u) / blk_span;

    device const uchar* row_ptr = slab + row_offsets[row_id];
    device const uchar* sm_ptr = row_ptr;
    device const uchar* stream = row_ptr + w_sm_bytes;
    device uchar* dst = out_rows + ulong(gid) * ulong(out_stride);

    uint b[4], avail[4], lp[4];
    for (uint s = 0u; s < NL; ++s) {
        lp[s] = lane_pair_count_blk4(K, NL, s);
        b[s] = uint(stream[s]) | (uint(stream[NL + s]) << 8u);
        avail[s] = 16u;
    }
    uint cursor = 2u * NL;

    for (uint blk = 0u; blk < num_blks; ++blk) {
        for (uint p_in_blk = 0u; p_in_blk < 2u; ++p_in_blk) {
            uint pidx = blk * 2u + p_in_blk;
            bool any1 = false;
            for (uint s = 0u; s < NL; ++s) {
                if (pidx < lp[s]) {
                    uint entry = uint(pair_lut[b[s] & 2047u]);
                    uint clen = (entry >> 7u) & 0xFu;
                    b[s] >>= clen;
                    avail[s] -= clen;
                    uint k0 = blk * blk_span + s * 4u + p_in_blk * 2u;
                    uint sm_w = uint(sm_ptr[k0 >> 1u]);
                    uint sm0 = ((sm_w & 0x08u) << 4u) | (sm_w & 0x07u);
                    uint sm1 = ((sm_w & 0x80u) << 8u) | ((sm_w & 0x70u) << 4u);
                    uint fp8_pair = sm0 | sm1 | (entry & 0x7878u);
                    dst[k0] = uchar(fp8_pair & 0xFFu);
                    if (k0 + 1u < K) dst[k0 + 1u] = uchar((fp8_pair >> 8u) & 0xFFu);
                    if (pidx + 1u < lp[s] && avail[s] < 16u) any1 = true;
                }
            }
            if (any1) {
                bool any2 = false;
                for (uint s = 0u; s < NL; ++s) {
                    if (pidx + 1u < lp[s] && avail[s] < 16u) {
                        b[s] |= uint(stream[cursor++]) << avail[s];
                        avail[s] += 8u;
                        if (avail[s] < 16u) any2 = true;
                    }
                }
                if (any2) {
                    for (uint s = 0u; s < NL; ++s) {
                        if (pidx + 1u < lp[s] && avail[s] < 16u) {
                            b[s] |= uint(stream[cursor++]) << avail[s];
                            avail[s] += 8u;
                        }
                    }
                }
            }
        }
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
    const K1: usize = 96;  // 192 B BF16 narrow head-rows (rows_per_block=32 -> 3072, bf16_pairhuff_32l)
    const K2: usize = 128; // 128 B FP8 (rows_per_block=1, fp8_pairhuff_4l)

    let data0 = make_skewed_bf16(ROWS, K0, 0x1111_2222_3333_4444);
    let data1 = make_skewed_bf16(ROWS, K1, 0x5555_6666_7777_8888);
    let data2 = make_skewed_fp8(ROWS, K2, 0x9999_AAAA_BBBB_CCCC);

    // Emit SUPLE001 shards in dir_v1
    let v1_h0 = write_ple_shard(dir_v1.join("t0.ple"), ROWS as u64, K0 * 2, &data0).unwrap();
    let v1_h1 = write_ple_shard(dir_v1.join("t1.ple"), ROWS as u64, K1 * 2, &data1).unwrap();
    let v1_h2 = write_ple_shard(dir_v1.join("t2.ple"), ROWS as u64, K2, &data2).unwrap();

    // Emit SUPLE002 shards in dir_v2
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
fn e2e_metal4_suple002_gpu_decoder_pso_dispatch_and_cpu_fallback_parity() {
    let dir = temp_dir("suple002_gpu_decode");
    let _c = TempCleanup(dir.clone());

    let archive_bytes = compile_test_mtl4_archive(
        &dir,
        "ple_decode_fixture.mtl4archive",
        SUPLE002_GPU_DECODE_FIXTURE_MSL,
        &["ple_decode_bf16_tans_4l", "ple_decode_fp8_pairhuff_4l"],
    );
    let archive_path = dir.join("loaded.mtl4archive");
    fs::write(&archive_path, &archive_bytes).unwrap();

    let dev = Arc::new(Device::open(0).expect("Metal 4 device"));
    let archive = dev.open_archive(&archive_path).expect("open precompiled archive");

    // Table 0: BF16 K=3072 (bf16_tans_4l -> GPU PSO bound!)
    let t0_rows = 24usize;
    let t0_k = 3072usize;
    let t0_ref = make_skewed_bf16(t0_rows, t0_k, 0x1010_2020_3030_4040);
    let t0_hdr = write_suple002_compressed(
        dir.join("gpu_bf16.ple"),
        Suple002Codec::Bf16Tans4L,
        t0_rows as u64,
        t0_k as u32,
        1,
        t0_k * 2,
        &t0_ref,
    )
    .unwrap();

    // Table 1: BF16 K=96 rows_per_block=32 (bf16_tans_4l -> GPU PSO bound!)
    let t1_rows = 70usize;
    let t1_k = 96usize;
    let t1_ref = make_skewed_bf16(t1_rows, t1_k, 0x2020_3030_4040_5050);
    let t1_hdr = write_suple002_compressed(
        dir.join("gpu_bf16_packed.ple"),
        Suple002Codec::Bf16Tans4L,
        t1_rows as u64,
        t1_k as u32,
        32,
        t1_k * 2,
        &t1_ref,
    )
    .unwrap();

    // Table 2: FP8 K=2048 (fp8_pairhuff_4l -> GPU PSO bound!)
    let t2_rows = 20usize;
    let t2_k = 2048usize;
    let t2_ref = make_skewed_fp8(t2_rows, t2_k, 0x3030_4040_5050_6060);
    let t2_hdr = write_suple002_compressed(
        dir.join("gpu_fp8.ple"),
        Suple002Codec::Fp8PairHuff4L,
        t2_rows as u64,
        t2_k as u32,
        1,
        t2_k,
        &t2_ref,
    )
    .unwrap();

    // Table 3: FP8 K=128 (fp8_tans_4l -> NOT in fixture archive, exercises seamless CPU fallback!)
    let t3_rows = 16usize;
    let t3_k = 128usize;
    let t3_ref = make_skewed_fp8(t3_rows, t3_k, 0x4040_5050_6060_7070);
    let t3_hdr = write_suple002_compressed(
        dir.join("cpu_fallback_fp8.ple"),
        Suple002Codec::Fp8Tans4L,
        t3_rows as u64,
        t3_k as u32,
        1,
        t3_k,
        &t3_ref,
    )
    .unwrap();

    let descs = vec![
        EmbeddingTableDesc {
            id: 0,
            name: "gpu_bf16".to_string(),
            rows: t0_rows as u64,
            embedding_width: t0_k as u32,
            row_bytes: (t0_k * 2) as u32,
            shard_filename: "gpu_bf16.ple".to_string(),
            shard_sha256: t0_hdr.sha256.to_vec(),
            ..Default::default()
        },
        EmbeddingTableDesc {
            id: 1,
            name: "gpu_bf16_packed".to_string(),
            rows: t1_rows as u64,
            embedding_width: t1_k as u32,
            row_bytes: (t1_k * 2) as u32,
            shard_filename: "gpu_bf16_packed.ple".to_string(),
            shard_sha256: t1_hdr.sha256.to_vec(),
            ..Default::default()
        },
        EmbeddingTableDesc {
            id: 2,
            name: "gpu_fp8".to_string(),
            rows: t2_rows as u64,
            embedding_width: t2_k as u32,
            row_bytes: t2_k as u32,
            shard_filename: "gpu_fp8.ple".to_string(),
            shard_sha256: t2_hdr.sha256.to_vec(),
            ..Default::default()
        },
        EmbeddingTableDesc {
            id: 3,
            name: "cpu_fallback_fp8".to_string(),
            rows: t3_rows as u64,
            embedding_width: t3_k as u32,
            row_bytes: t3_k as u32,
            shard_filename: "cpu_fallback_fp8.ple".to_string(),
            shard_sha256: t3_hdr.sha256.to_vec(),
            ..Default::default()
        },
    ];

    let mut store = EmbeddingTableStore::open_from_dir(&descs, &dir, 1024 * 1024, true)
        .unwrap()
        .with_suple002_gpu_archive(dev, &archive)
        .unwrap()
        .with_runtime_config(EmbeddingTableRuntimeConfig {
            storage: EmbeddingTableStorage::Disk,
            cache_size_bytes: 0,
            resident_scales: false,
            worker_threads: 4,
        })
        .unwrap();

    // Table 0 (GPU)
    let ids0 = vec![23u64, 0, 11, 5, 19, 11];
    let got0 = store.gather_rows(0, &ids0).unwrap();
    for (i, &r) in ids0.iter().enumerate() {
        assert_eq!(&got0[i * t0_k * 2..(i + 1) * t0_k * 2], &t0_ref[(r as usize) * t0_k * 2..(r as usize + 1) * t0_k * 2]);
    }
    assert_eq!(store.gpu_blocks_decoded(), 5);
    assert_eq!(store.cpu_blocks_decoded(), 0);

    // Table 1 (GPU, packed rows_per_block=32)
    let ids1 = vec![0u64, 31, 32, 63, 64, 69];
    let got1 = store.gather_rows(1, &ids1).unwrap();
    for (i, &r) in ids1.iter().enumerate() {
        assert_eq!(&got1[i * t1_k * 2..(i + 1) * t1_k * 2], &t1_ref[(r as usize) * t1_k * 2..(r as usize + 1) * t1_k * 2]);
    }
    assert_eq!(store.gpu_blocks_decoded(), 5 + 3);
    assert_eq!(store.cpu_blocks_decoded(), 0);

    // Table 2 (GPU, FP8 PairHuff 4L)
    let ids2 = vec![19u64, 0, 7, 13];
    let got2 = store.gather_rows(2, &ids2).unwrap();
    for (i, &r) in ids2.iter().enumerate() {
        assert_eq!(&got2[i * t2_k..(i + 1) * t2_k], &t2_ref[(r as usize) * t2_k..(r as usize + 1) * t2_k]);
    }
    assert_eq!(store.gpu_blocks_decoded(), 5 + 3 + 4);
    assert_eq!(store.cpu_blocks_decoded(), 0);

    // Table 3 (CPU fallback, FP8 tANS 4L not in archive)
    let ids3 = vec![15u64, 0, 8];
    let got3 = store.gather_rows(3, &ids3).unwrap();
    for (i, &r) in ids3.iter().enumerate() {
        assert_eq!(&got3[i * t3_k..(i + 1) * t3_k], &t3_ref[(r as usize) * t3_k..(r as usize + 1) * t3_k]);
    }
    assert_eq!(store.cpu_blocks_decoded(), 3);
}

#[test]
fn e2e_metal4_suple002_real_grain_all_8_psos_if_present() {
    // Locate sibling `grain` repo when running in the local multi-repo workspace.
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let candidates = [
        manifest_dir.join("../../../grain"),
        manifest_dir.join("../../grain"),
        PathBuf::from("/Users/jg/orca/workspaces/lossless-compression/grain"),
    ];
    let Some(grain_root) = candidates
        .into_iter()
        .find(|p| p.join("include/grain/common.h").is_file())
    else {
        eprintln!("skipping real grain 8-PSO cross-check (sibling grain repo not found)");
        return;
    };

    let read_grain_file = |rel: &str| -> Option<String> {
        // Prefer `origin/main` (merged production grain#36) when available, else working tree.
        if let Ok(out) = std::process::Command::new("git")
            .arg("-C")
            .arg(&grain_root)
            .arg("show")
            .arg(format!("origin/main:{rel}"))
            .output()
        {
            if out.status.success() {
                if let Ok(s) = String::from_utf8(out.stdout) {
                    return Some(s);
                }
            }
        }
        fs::read_to_string(grain_root.join(rel)).ok()
    };

    let (Some(common_h), Some(sidecar_h), Some(kernel_src)) = (
        read_grain_file("include/grain/common.h"),
        read_grain_file("include/grain/abi/hybrid_sidecar.h"),
        read_grain_file("kernels/sidecar/ple_lossless_decode.metal"),
    ) else {
        eprintln!("skipping real grain 8-PSO cross-check (ple_lossless_decode.metal not found)");
        return;
    };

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

    // Verify all 8 production grain PSOs decode Rust-encoded SUPLE002 shards with 0 bit mismatches!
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
        assert_eq!(store.gpu_blocks_decoded(), rows as u64, "GPU PSO must run for {}", codec.as_str());
        assert_eq!(store.cpu_blocks_decoded(), 0);
    }
}

#[test]
fn e2e_metal4_suple002_shared_decoder_distinct_luts_growth_and_invalid_offsets() {
    let dir_a = temp_dir("suple002_shared_a");
    let dir_b = temp_dir("suple002_shared_b");
    let _ca = TempCleanup(dir_a.clone());
    let _cb = TempCleanup(dir_b.clone());

    let archive_bytes = compile_test_mtl4_archive(
        &dir_a,
        "shared_dec.mtl4archive",
        SUPLE002_GPU_DECODE_FIXTURE_MSL,
        &["ple_decode_bf16_tans_4l", "ple_decode_fp8_pairhuff_4l"],
    );
    let archive_path = dir_a.join("shared_dec_loaded.mtl4archive");
    fs::write(&archive_path, &archive_bytes).unwrap();

    let dev = Arc::new(Device::open(0).expect("Metal 4 device"));
    let archive = dev.open_archive(&archive_path).expect("open archive");
    let shared_decoder = Arc::new(
        superalloy_forge::Suple002GpuDecoder::from_archive(Arc::clone(&dev), &archive).unwrap(),
    );

    // Two completely distinct tables BOTH using `table_id = 0` with different exponent
    // distributions (hence distinct tANS LUTs!) sharing one `Arc<Suple002GpuDecoder>`.
    let rows = 20usize;
    let k = 256usize;
    let raw_a = make_skewed_bf16(rows, k, 0xAAAA_1111_2222_3333);
    // Shift every BF16 exponent in Table B by +16 so its tANS LUT is guaranteed distinct.
    let mut raw_b = make_skewed_bf16(rows, k, 0xBBBB_4444_5555_6666);
    for c in raw_b.chunks_exact_mut(2) {
        let w = u16::from_le_bytes([c[0], c[1]]);
        let exp = (((w >> 7) & 0xFF) + 16) & 0xFF;
        let shifted = (w & 0x807F) | (exp << 7);
        c.copy_from_slice(&shifted.to_le_bytes());
    }

    let hdr_a = write_suple002_compressed(
        dir_a.join("t0.ple"),
        Suple002Codec::Bf16Tans4L,
        rows as u64,
        k as u32,
        1,
        k * 2,
        &raw_a,
    )
    .unwrap();
    let hdr_b = write_suple002_compressed(
        dir_b.join("t0.ple"),
        Suple002Codec::Bf16Tans4L,
        rows as u64,
        k as u32,
        1,
        k * 2,
        &raw_b,
    )
    .unwrap();
    assert_ne!(hdr_a.sha256, hdr_b.sha256);

    let desc_a = EmbeddingTableDesc {
        id: 0,
        name: "t0".to_string(),
        rows: rows as u64,
        embedding_width: k as u32,
        row_bytes: (k * 2) as u32,
        shard_filename: "t0.ple".to_string(),
        shard_sha256: hdr_a.sha256.to_vec(),
        ..Default::default()
    };
    let desc_b = EmbeddingTableDesc {
        id: 0,
        name: "t0".to_string(),
        rows: rows as u64,
        embedding_width: k as u32,
        row_bytes: (k * 2) as u32,
        shard_filename: "t0.ple".to_string(),
        shard_sha256: hdr_b.sha256.to_vec(),
        ..Default::default()
    };

    let mut store_a = EmbeddingTableStore::open_from_dir(&[desc_a], &dir_a, 256 * 1024, true)
        .unwrap()
        .with_suple002_gpu_decoder(Arc::clone(&shared_decoder))
        .with_runtime_config(EmbeddingTableRuntimeConfig {
            storage: EmbeddingTableStorage::Disk,
            cache_size_bytes: 0,
            resident_scales: false,
            worker_threads: 2,
        })
        .unwrap();
    let mut store_b = EmbeddingTableStore::open_from_dir(&[desc_b], &dir_b, 256 * 1024, true)
        .unwrap()
        .with_suple002_gpu_decoder(Arc::clone(&shared_decoder))
        .with_runtime_config(EmbeddingTableRuntimeConfig {
            storage: EmbeddingTableStorage::Disk,
            cache_size_bytes: 0,
            resident_scales: false,
            worker_threads: 2,
        })
        .unwrap();

    // Exercise growing batch sizes (1 -> 4 -> 16 blocks) to trigger geometric scratch growth &
    // residency-set rebuild while interleaving store A and store B on the same `table_id = 0`.
    for batch_len in [1usize, 4, 16] {
        let ids: Vec<u64> = (0..batch_len as u64).collect();
        let got_a = store_a.gather_rows(0, &ids).unwrap();
        assert_eq!(got_a, &raw_a[..batch_len * k * 2], "store A LUT/growth mismatch at B={batch_len}");
        let got_b = store_b.gather_rows(0, &ids).unwrap();
        assert_eq!(got_b, &raw_b[..batch_len * k * 2], "store B LUT/growth mismatch at B={batch_len}");
    }
    assert_eq!(store_a.gpu_blocks_decoded(), 1 + 4 + 16);
    assert_eq!(store_b.gpu_blocks_decoded(), 1 + 4 + 16);
    assert_eq!(store_a.cpu_blocks_decoded(), 0);
    assert_eq!(store_b.cpu_blocks_decoded(), 0);

    // Direct `decode_blocks` fail-closed validation on invalid `block_offsets`:
    let meta_a = store_a.shard(0).unwrap().suple002_meta().unwrap();
    let mut out_1 = vec![0u8; k * 2];
    let dummy_slab = vec![0u8; 1024];
    // Empty offsets rejected
    assert!(shared_decoder.decode_blocks(0, meta_a, &dummy_slab, &[], &mut []).is_err());
    // Non-zero first offset rejected
    assert!(shared_decoder.decode_blocks(0, meta_a, &dummy_slab, &[4, 400], &mut out_1).is_err());
    // Non-monotonic offsets rejected
    let mut out_2 = vec![0u8; 2 * k * 2];
    assert!(shared_decoder.decode_blocks(0, meta_a, &dummy_slab, &[0, 400, 300], &mut out_2).is_err());
    // Misaligned block start (not 4-byte aligned for BF16) rejected
    assert!(shared_decoder.decode_blocks(0, meta_a, &dummy_slab, &[0, 399, 800], &mut out_2).is_err());
    // OOB end offset (> slab.len()) rejected
    assert!(shared_decoder.decode_blocks(0, meta_a, &dummy_slab, &[0, 2048], &mut out_1).is_err());
}
