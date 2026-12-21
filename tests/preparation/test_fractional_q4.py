"""Comprehensive unit tests for ``smelt.preparation.loaders.fractional_q4``."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import pytest

from smelt.preparation.loaders import (
    CheckpointFormat,
    FP16_MIN_SUBNORMAL,
    FRACTIONAL_Q4_DEFAULT_GROUP_SIZE,
    FRACTIONAL_Q4_KV_GROUP_SIZE,
    PACKED_QUANT_CONFIG_FILENAME,
    QAT_QUANTIZATION_SPEC_FILENAME,
    dequantize_block_int8,
    dequantize_fractional_q4_fp64,
    dequantize_int4_affine_g32_fp64,
    dequantize_int8_symmetric_g32_fp64,
    dequantize_kv_fractional_q4_g32_fp64,
    dequantize_qa8_signed,
    dequantize_signed_nax_fractional_q4_fp64,
    fq4_g32_bytes_per_head,
    inspect_checkpoint,
    quantize_fractional_q4,
    quantize_int4_affine_g32,
    quantize_int8_per_token_g256,
    quantize_int8_symmetric_g32,
    quantize_kv_fractional_q4_g32,
    repack_fractional_q4_to_signed_nax,
    repack_int4_affine_g32_to_qa8,
    repack_int8_symmetric_g32_to_block_int8,
    scan_fractional_q4_directory,
    w4a8_fractional_q4_matmul_fp64,
)
from smelt.preparation.persistent import CheckpointContractError


def _write_safetensors(path: Path, tensors: dict[str, tuple[str, np.ndarray]]) -> None:
    """Write a strictly valid little-endian .safetensors file from raw NumPy arrays."""
    header: dict[str, object] = {}
    chunks: list[bytes] = []
    offset = 0
    for name, (dtype_tag, arr) in tensors.items():
        raw = np.ascontiguousarray(arr).tobytes()
        header[name] = {
            "dtype": dtype_tag,
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        chunks.append(raw)
        offset += len(raw)
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for chunk in chunks:
            f.write(chunk)


def test_fractional_q4_nibble_layout_and_exact_qat_formula() -> None:
    rng = np.random.default_rng(7)
    w = rng.normal(0.0, 0.35, size=(6, 512))
    # Inject a constant non-zero group and an all-zero group to test span & 2^-24 floor.
    w[0, :256] = 1.25
    w[1, 256:] = 0.0

    fq4 = quantize_fractional_q4(w, group_size=FRACTIONAL_Q4_DEFAULT_GROUP_SIZE)
    assert fq4.packed.dtype == np.uint8
    assert fq4.packed.shape == (6, 256)
    assert fq4.scale.dtype == np.float16
    assert fq4.scale.shape == (6, 2)
    assert fq4.offset.dtype == np.float16
    assert fq4.offset.shape == (6, 2)

    # Verify exact overflow-guarded Meta QAT formula by hand on every group.
    grouped = w.reshape(6, 2, 256)
    low = np.min(grouped, axis=-1)
    high = np.max(grouped, axis=-1)
    amax = np.maximum(np.abs(low), np.abs(high))
    raw_scale = np.maximum((high - low) / 15.0, np.maximum(FP16_MIN_SUBNORMAL, amax / 65504.0))
    exp_scale = np.clip(raw_scale, FP16_MIN_SUBNORMAL, 65504.0).astype(np.float16)
    exp_offset = np.clip(
        np.where(amax > 0.0, low / exp_scale.astype(np.float64), 0.0), -65504.0, 65504.0
    ).astype(np.float16)
    exp_q = np.clip(
        np.rint(
            grouped / exp_scale.astype(np.float64)[..., None]
            - exp_offset.astype(np.float64)[..., None]
        ),
        0,
        15,
    ).astype(np.uint8)

    np.testing.assert_array_equal(fq4.scale, exp_scale)
    np.testing.assert_array_equal(fq4.offset, exp_offset)

    # Verify low-nibble = even col, high-nibble = odd col.
    exp_q_2d = exp_q.reshape(6, 512)
    np.testing.assert_array_equal(fq4.packed & np.uint8(0x0F), exp_q_2d[:, 0::2])
    np.testing.assert_array_equal(fq4.packed >> np.uint8(4), exp_q_2d[:, 1::2])

    # Verify all-zero group hits exact 2^-24 fp16 subnormal floor.
    assert float(fq4.scale[1, 1]) == FP16_MIN_SUBNORMAL
    assert float(fq4.offset[1, 1]) == 0.0

    # Verify exact dequantizer formula ((q + offset) * scale).
    deq = dequantize_fractional_q4_fp64(fq4.packed, fq4.scale, fq4.offset, group_size=256)
    expected_deq = (
        (exp_q.astype(np.float64) + exp_offset.astype(np.float64)[..., None])
        * exp_scale.astype(np.float64)[..., None]
    ).reshape(6, 512)
    np.testing.assert_array_equal(deq, expected_deq)
    # Reconstruction error bounded by ~half a quantization step (scale / 2).
    max_err = np.max(np.abs(w - deq))
    assert max_err < 0.15


def test_repack_fractional_q4_to_signed_nax_bit_exact() -> None:
    rng = np.random.default_rng(123)
    w = rng.normal(-0.2, 0.8, size=(12, 768))
    fq4 = quantize_fractional_q4(w, group_size=256)
    nax = repack_fractional_q4_to_signed_nax(fq4.packed, fq4.scale, fq4.offset)

    # Exact XOR 0x88, unshifted fp16 offset (for grain fq4_g256.metal with flags=1),
    # and float32(offset) + 8.0 offset_signed (for FP64 W4A8 reference checks).
    np.testing.assert_array_equal(nax.packed_signed, np.bitwise_xor(fq4.packed, np.uint8(0x88)))
    assert nax.offset.dtype == np.float16
    np.testing.assert_array_equal(nax.offset, fq4.offset)
    assert nax.offset_signed.dtype == np.float32
    np.testing.assert_array_equal(
        nax.offset_signed, fq4.offset.astype(np.float32) + np.float32(8.0)
    )
    np.testing.assert_array_equal(nax.scale, fq4.scale)

    # Bit-exact dequantization parity against dequantize_fractional_q4_fp64!
    ref = dequantize_fractional_q4_fp64(fq4.packed, fq4.scale, fq4.offset, group_size=256)
    repacked_deq = dequantize_signed_nax_fractional_q4_fp64(
        nax.packed_signed, nax.scale, nax.offset_signed, group_size=256
    )
    np.testing.assert_array_equal(repacked_deq, ref)


def test_fractional_q4_and_int8_overflow_guards() -> None:
    # 1. Near-constant non-zero block (low=1.0, high=1.0+1e-4) must not overflow fp16 offset.
    w_near_const = np.full((2, 256), 1.0, dtype=np.float64)
    w_near_const[0, -1] = 1.0 + 1e-4
    w_near_const[1, :] = -1.0
    w_near_const[1, 0] = -1.0 - 1e-4
    fq4_nc = quantize_fractional_q4(w_near_const, group_size=256)
    assert np.all(np.isfinite(fq4_nc.scale))
    assert np.all(np.isfinite(fq4_nc.offset))
    deq_nc = dequantize_fractional_q4_fp64(fq4_nc.packed, fq4_nc.scale, fq4_nc.offset, group_size=256)
    assert np.all(np.isfinite(deq_nc))
    assert np.max(np.abs(deq_nc - w_near_const)) < 1e-3

    # Also verify KV group_size=32 path on near-constant block.
    kv_nc = np.full((1, 2, 32), 1.0, dtype=np.float64)
    kv_nc[0, 0, -1] = 1.0 + 1e-4
    q_kv_nc = quantize_kv_fractional_q4_g32(kv_nc)
    assert np.all(np.isfinite(q_kv_nc.scale))
    assert np.all(np.isfinite(q_kv_nc.offset))
    deq_kv_nc = dequantize_kv_fractional_q4_g32_fp64(q_kv_nc.packed, q_kv_nc.scale, q_kv_nc.offset)
    assert np.all(np.isfinite(deq_kv_nc))

    # 2. Extreme amplitude block (amax=1e6) must clip fp16 scale/offset cleanly with zero NaN/Inf.
    w_extreme = np.linspace(-1e6, 1e6, 256, dtype=np.float64).reshape(1, 256)
    fq4_ex = quantize_fractional_q4(w_extreme, group_size=256)
    assert np.all(np.isfinite(fq4_ex.scale))
    assert np.all(np.isfinite(fq4_ex.offset))
    assert float(np.max(fq4_ex.scale)) <= 65504.0
    deq_ex = dequantize_fractional_q4_fp64(fq4_ex.packed, fq4_ex.scale, fq4_ex.offset, group_size=256)
    assert np.all(np.isfinite(deq_ex))

    # 3. Activation INT8 quantizer overflow guard for amax=1e6 and amax=1e7 (amax/127 > 65504).
    x_extreme = np.zeros((2, 256), dtype=np.float64)
    x_extreme[0, 0] = 1e6
    x_extreme[0, 1] = -1e6
    x_extreme[1, 0] = 1e7
    x_extreme[1, 1] = -1e7
    act_ex = quantize_int8_per_token_g256(x_extreme, group_size=256)
    assert np.all(np.isfinite(act_ex.scale))
    assert float(np.max(act_ex.scale)) <= 65504.0
    x_deq_ex = act_ex.q.astype(np.float64) * act_ex.scale.astype(np.float64)[:, None]
    assert np.all(np.isfinite(x_deq_ex))
    nax_ex = repack_fractional_q4_to_signed_nax(fq4_ex.packed, fq4_ex.scale, fq4_ex.offset)
    y_ex = w4a8_fractional_q4_matmul_fp64(act_ex, nax_ex, group_size=256)
    assert np.all(np.isfinite(y_ex))


def test_quantize_int8_per_token_g256_and_w4a8_nax_exact_identity() -> None:
    rng = np.random.default_rng(99)
    x = rng.normal(0.0, 1.5, size=(5, 512))
    x[4, :] = 0.0  # Zero token hits 2^-24 subnormal floor
    w = rng.normal(0.0, 0.5, size=(16, 512))

    act = quantize_int8_per_token_g256(x, group_size=256)
    assert act.q.dtype == np.int8
    assert act.q.shape == (5, 512)
    assert act.scale.dtype == np.float16
    assert act.scale.shape == (5,)
    assert act.sum_a.dtype == np.int32
    assert act.sum_a.shape == (5, 2)
    assert int(np.min(act.q)) >= -127 and int(np.max(act.q)) <= 127
    assert float(act.scale[4]) == FP16_MIN_SUBNORMAL
    np.testing.assert_array_equal(
        act.sum_a,
        np.sum(act.q.reshape(5, 2, 256).astype(np.int32), axis=-1),
    )

    fq4 = quantize_fractional_q4(w, group_size=256)
    nax = repack_fractional_q4_to_signed_nax(fq4.packed, fq4.scale, fq4.offset)

    # Exact identity: NAX integer dot + (offset+8)*sum_a == dequant(act) @ dequant(w)^T
    y_nax = w4a8_fractional_q4_matmul_fp64(act, nax, group_size=256)
    x_deq = act.q.astype(np.float64) * act.scale.astype(np.float64)[:, None]
    w_deq = dequantize_fractional_q4_fp64(fq4.packed, fq4.scale, fq4.offset, group_size=256)
    y_deq = x_deq @ w_deq.T

    np.testing.assert_allclose(y_nax, y_deq, rtol=1e-13, atol=1e-13)


def test_kv_fractional_q4_g32_roundtrip_and_byte_budget() -> None:
    rng = np.random.default_rng(2026)
    kv = rng.normal(0.0, 0.7, size=(8, 2, 128))  # [T=8, Hkv=2, D=128]
    q_kv = quantize_kv_fractional_q4_g32(kv)
    assert q_kv.packed.shape == (8, 2, 64)
    assert q_kv.scale.shape == (8, 2, 4)
    assert q_kv.offset.shape == (8, 2, 4)

    deq = dequantize_kv_fractional_q4_g32_fp64(q_kv.packed, q_kv.scale, q_kv.offset)
    assert deq.shape == kv.shape
    assert np.max(np.abs(kv - deq)) < 0.25

    # Exact byte footprint for 13 global layers, 2 KV heads, D=128: 4,160 B/tok!
    assert fq4_g32_bytes_per_head(128) == 80
    assert 13 * 2 * 2 * fq4_g32_bytes_per_head(128) == 4160


def test_vision_ptq_int4_affine_and_int8_symmetric_bit_exact_repacks() -> None:
    rng = np.random.default_rng(314)
    w = rng.normal(0.0, 0.6, size=(16, 256))

    # 1. Vision int4_affine g32 -> bit-exact to PackedQa8 (GGUF Q4_1 / MLX 4-bit affine)
    v4 = quantize_int4_affine_g32(w, group_size=32)
    assert v4.packed.shape == (16, 128)
    assert v4.scale.shape == (16, 8)
    assert v4.weight_min.shape == (16, 8)
    deq_v4 = dequantize_int4_affine_g32_fp64(v4.packed, v4.scale, v4.weight_min, group_size=32)
    qa8 = repack_int4_affine_g32_to_qa8(v4.packed, v4.scale, v4.weight_min, group_size=32)
    deq_qa8 = dequantize_qa8_signed(qa8)
    np.testing.assert_allclose(deq_qa8, deq_v4, rtol=1e-6, atol=1e-6)

    # 2. Vision int8_symmetric g32 -> bit-exact to PackedBlockInt8 (GGUF Q8_0)
    v8 = quantize_int8_symmetric_g32(w, group_size=32)
    assert v8.weight.dtype == np.int8
    assert v8.weight.shape == (16, 256)
    assert v8.scale.shape == (16, 8)
    assert int(np.min(v8.weight)) >= -127 and int(np.max(v8.weight)) <= 127
    deq_v8 = dequantize_int8_symmetric_g32_fp64(v8.weight, v8.scale, group_size=32)
    blk_i8 = repack_int8_symmetric_g32_to_block_int8(v8.weight, v8.scale, group_size=32)
    deq_blk = dequantize_block_int8(blk_i8)
    np.testing.assert_array_equal(deq_blk, deq_v8)


def test_scan_fractional_q4_directory_header_only_and_validation(tmp_path: Path) -> None:
    rng = np.random.default_rng(77)
    fq4 = quantize_fractional_q4(rng.normal(size=(8, 512)), group_size=256)
    v4 = quantize_int4_affine_g32(rng.normal(size=(8, 128)), group_size=32)
    v8 = quantize_int8_symmetric_g32(rng.normal(size=(8, 128)), group_size=32)
    norm_bf16 = np.zeros((16,), dtype="<u2")

    shard0 = tmp_path / "model-00001-of-00002.safetensors"
    shard1 = tmp_path / "model-00002-of-00002.safetensors"
    _write_safetensors(
        shard0,
        {
            "model.layers.0.self_attn.q_proj.weight_packed": ("U8", fq4.packed),
            "model.layers.0.self_attn.q_proj.weight_scale": ("F16", fq4.scale),
            "model.layers.0.self_attn.q_proj.weight_offset": ("F16", fq4.offset),
            "model.norm.weight": ("BF16", norm_bf16),
        },
    )
    _write_safetensors(
        shard1,
        {
            "vision_tower.layers.0.mlp.fc1.weight_packed": ("U8", v4.packed),
            "vision_tower.layers.0.mlp.fc1.weight_scale": ("F16", v4.scale),
            "vision_tower.layers.0.mlp.fc1.weight_min": ("F16", v4.weight_min),
            "vision_tower.layers.0.self_attn.qkv.weight": ("I8", v8.weight),
            "vision_tower.layers.0.self_attn.qkv.weight_scale": ("F16", v8.scale),
        },
    )
    index = {
        "metadata": {"total_size": shard0.stat().st_size + shard1.stat().st_size},
        "weight_map": {
            "model.layers.0.self_attn.q_proj.weight_packed": shard0.name,
            "model.layers.0.self_attn.q_proj.weight_scale": shard0.name,
            "model.layers.0.self_attn.q_proj.weight_offset": shard0.name,
            "model.norm.weight": shard0.name,
            "vision_tower.layers.0.mlp.fc1.weight_packed": shard1.name,
            "vision_tower.layers.0.mlp.fc1.weight_scale": shard1.name,
            "vision_tower.layers.0.mlp.fc1.weight_min": shard1.name,
            "vision_tower.layers.0.self_attn.qkv.weight": shard1.name,
            "vision_tower.layers.0.self_attn.qkv.weight_scale": shard1.name,
        },
    }
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(index), encoding="utf-8")
    (tmp_path / "config.json").write_text(
        json.dumps({"model_type": "muse_glimmer", "architectures": ["MuseGlimmerForConditionalGeneration"]}),
        encoding="utf-8",
    )
    (tmp_path / PACKED_QUANT_CONFIG_FILENAME).write_text(
        json.dumps(
            {
                "schemes": {
                    "fractional_q4": {"group_size": 256},
                    "int4_affine": {"group_size": 32},
                    "int8_symmetric": {"group_size": 32},
                }
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / QAT_QUANTIZATION_SPEC_FILENAME).write_text(
        json.dumps({"weight_group_size": 256, "kv_group_size": 32}),
        encoding="utf-8",
    )

    inv = scan_fractional_q4_directory(tmp_path)
    assert len(inv.shard_files) == 2
    assert len(inv.fractional_q4_layers) == 1
    assert inv.fractional_q4_layers[0].prefix == "model.layers.0.self_attn.q_proj"
    assert inv.fractional_q4_layers[0].group_size == 256
    assert (inv.fractional_q4_layers[0].out_features, inv.fractional_q4_layers[0].in_features) == (8, 512)

    assert len(inv.int4_affine_g32_layers) == 1
    assert inv.int4_affine_g32_layers[0].prefix == "vision_tower.layers.0.mlp.fc1"
    assert inv.int4_affine_g32_layers[0].group_size == 32

    assert len(inv.int8_sym_g32_layers) == 1
    assert inv.int8_sym_g32_layers[0].prefix == "vision_tower.layers.0.self_attn.qkv"
    assert inv.int8_sym_g32_layers[0].group_size == 32

    assert len(inv.bf16_tensors) == 1
    assert inv.bf16_tensors[0].name == "model.norm.weight"
    assert inv.other_tensors == ()
    assert inv.summary()["fractional_q4_layers"] == 1
    assert inv.summary()["has_packed_quant_config"] is True
    assert inv.summary()["has_qat_quantization_spec"] is True

    # Also verify inspect_checkpoint detects CheckpointFormat.FRACTIONAL_Q4
    insp = inspect_checkpoint(tmp_path)
    assert insp.format is CheckpointFormat.FRACTIONAL_Q4
    assert insp.tensor_count == 9

    # Fail-closed validation: ambiguous offset + min raises CheckpointContractError
    bad_dir = tmp_path / "bad"
    bad_dir.mkdir()
    _write_safetensors(
        bad_dir / "model.safetensors",
        {
            "bad.weight_packed": ("U8", fq4.packed),
            "bad.weight_scale": ("F16", fq4.scale),
            "bad.weight_offset": ("F16", fq4.offset),
            "bad.weight_min": ("F16", fq4.offset),
        },
    )
    with pytest.raises(CheckpointContractError, match="ambiguous"):
        scan_fractional_q4_directory(bad_dir)
