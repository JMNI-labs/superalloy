"""Comprehensive unit tests for ``smelt.preparation.loaders.compressed_tensors_int4``."""

from __future__ import annotations

import ast
import json
import struct
from pathlib import Path

import numpy as np
import pytest

from smelt.preparation.loaders import (
    COMPRESSED_TENSORS_QUANT_METHOD,
    FP8_BLOCK128_SIZE,
    INT4_SYM_G128_GROUP_SIZE,
    METAL4_INT4_K_ALIGN,
    CheckpointFormat,
    CompressedTensorsInt4Inventory,
    PackedInt4SymG128,
    bf16_u16_to_f32,
    convert_fp8_block128_to_w8a8_int8,
    dequantize_fp8_block128_fp64,
    dequantize_int4_sym_g128_fp64,
    dequantize_int4_sym_g128_i32_fp64,
    dequantize_w8a8_int8,
    e4m3_to_fp64,
    f32_to_bf16_u16,
    inspect_checkpoint,
    is_compressed_tensors_int4_checkpoint,
    measure_quant_parity,
    open_compressed_tensors_int4,
    pack_nibbles_even_low,
    pack_u4_nibbles_to_i32,
    quantize_fp8_e4m3,
    repack_int4_sym_g128,
    scan_compressed_tensors_int4_directory,
    view_i32_packed_as_u4_bytes,
)
from smelt.preparation.loaders.safetensors_hf import HFSafetensorsLoader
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


def _make_bf16_scales_with_exponents(
    rng: np.random.Generator, shape: tuple[int, ...], exp_lo: int, exp_hi: int
) -> np.ndarray:
    exps = rng.integers(exp_lo, exp_hi + 1, size=shape, dtype=np.uint16)
    mants = rng.integers(0, 128, size=shape, dtype=np.uint16)
    return ((exps << np.uint16(7)) | mants).astype(np.uint16)


def test_compressed_tensors_int4_module_is_pure_numpy_and_recipe_free() -> None:
    mod_path = (
        Path(__file__).resolve().parents[2]
        / "smelt"
        / "preparation"
        / "loaders"
        / "compressed_tensors_int4.py"
    )
    tree = ast.parse(mod_path.read_text(encoding="utf-8"), filename=str(mod_path))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".", 1)[0])
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            imported.add(node.module.split(".", 1)[0])
    assert not (imported & {"torch", "cuda", "triton", "mlx", "alloys", "qualify"})


def test_zero_copy_i32_nibble_view_matches_pack_nibbles_even_low() -> None:
    rng = np.random.default_rng(17)
    for shape in ((16, 256), (4, 12, 1536)):
        nibbles = rng.integers(0, 16, size=shape, dtype=np.uint8)
        packed_i32 = pack_u4_nibbles_to_i32(nibbles)
        assert packed_i32.dtype == np.dtype("<i4")
        assert packed_i32.shape == (*shape[:-1], shape[-1] // 8)

        u8_view = view_i32_packed_as_u4_bytes(packed_i32)
        assert u8_view.dtype == np.uint8
        assert u8_view.shape == (*shape[:-1], shape[-1] // 2)
        assert np.shares_memory(u8_view, packed_i32)

        expected_u8 = pack_nibbles_even_low(nibbles)
        np.testing.assert_array_equal(u8_view, expected_u8)


@pytest.mark.parametrize(
    ("shape", "expected_s_elems"),
    [
        ((16, 1536), 1536),  # 2D aligned to 256 (0 padding)
        ((3, 16, 1536), 1536),  # 3D MoE aligned to 256 (0 padding)
        ((12, 1408), 1536),  # 2D K=1408 (11*128, non-256-aligned -> 128 padded elems)
        ((2, 8, 1408), 1536),  # 3D MoE K=1408 (11*128, non-256-aligned -> 128 padded elems)
    ],
)
def test_int4_sym_g128_repack_and_0ulp_fp64_parity(
    shape: tuple[int, ...], expected_s_elems: int
) -> None:
    rng = np.random.default_rng(2026 + len(shape) * 13 + shape[-1])
    nibbles = rng.integers(0, 16, size=shape, dtype=np.uint8)
    packed_i32 = pack_u4_nibbles_to_i32(nibbles)
    k_logical = shape[-1]
    scales_bf16 = _make_bf16_scales_with_exponents(
        rng, (*shape[:-1], k_logical // INT4_SYM_G128_GROUP_SIZE), 112, 121
    )

    repacked = repack_int4_sym_g128(packed_i32, scales_bf16)
    assert isinstance(repacked, PackedInt4SymG128)
    assert repacked.k_logical == k_logical
    assert repacked.s_elems == expected_s_elems
    assert repacked.group_size == INT4_SYM_G128_GROUP_SIZE
    assert repacked.num_experts == (shape[0] if len(shape) == 3 else None)
    assert repacked.packed_signed.dtype == np.uint8
    assert repacked.packed_signed.shape == (*shape[:-1], expected_s_elems // 2)
    assert repacked.scales_bf16.dtype == np.uint16
    assert repacked.scales_bf16.shape == (*shape[:-1], expected_s_elems // INT4_SYM_G128_GROUP_SIZE)

    # Verify exact Apple10 NAX XOR 0x88 on valid bytes and strict zero-padding in tail.
    expected_valid_signed = np.bitwise_xor(pack_nibbles_even_low(nibbles), np.uint8(0x88))
    np.testing.assert_array_equal(repacked.packed_signed[..., : k_logical // 2], expected_valid_signed)
    np.testing.assert_array_equal(
        repacked.scales_bf16[..., : k_logical // INT4_SYM_G128_GROUP_SIZE], scales_bf16
    )
    if expected_s_elems > k_logical:
        assert np.all(repacked.packed_signed[..., k_logical // 2 :] == 0)
        assert np.all(repacked.scales_bf16[..., k_logical // INT4_SYM_G128_GROUP_SIZE :] == 0)

    # Exact 0-ULP FP64 parity between raw I32+BF16 dequant and signed-NAX repacked dequant!
    ref_fp64 = dequantize_int4_sym_g128_i32_fp64(packed_i32, scales_bf16)
    nax_fp64 = dequantize_int4_sym_g128_fp64(repacked)
    nax_raw_fp64 = dequantize_int4_sym_g128_fp64(
        repacked.packed_signed, repacked.scales_bf16, k_logical=k_logical
    )
    np.testing.assert_array_equal(nax_fp64, ref_fp64)
    np.testing.assert_array_equal(nax_raw_fp64, ref_fp64)

    # Verify non-zero tail guard catches corruption cleanly.
    if expected_s_elems > k_logical:
        bad_p = repacked.packed_signed.copy()
        bad_p[..., -1] = np.uint8(0x11)
        with pytest.raises(ValueError, match="Non-zero padding nibbles"):
            dequantize_int4_sym_g128_fp64(bad_p, repacked.scales_bf16, k_logical=k_logical)
        bad_s = repacked.scales_bf16.copy()
        bad_s[..., -1] = np.uint16(0x3F80)
        with pytest.raises(ValueError, match="Non-zero padding BF16 scales"):
            dequantize_int4_sym_g128_fp64(repacked.packed_signed, bad_s, k_logical=k_logical)


def test_bf16_exponent_112_and_subnormal_fp16_preservation() -> None:
    """Prove BF16 exp 112 (2^-15, FP16 subnormal) and lower exps survive bit-exact with 0-ULP loss."""
    rng = np.random.default_rng(77)
    n_rows, k_cols = 8, 512  # 4 groups per row
    nibbles = rng.integers(0, 16, size=(n_rows, k_cols), dtype=np.uint8)
    packed_i32 = pack_u4_nibbles_to_i32(nibbles)

    # Construct BF16 scales spanning exponents 104..113 (including exact exp 112 = 2^-15).
    # Note: FP16 min normal is 2^-14 (biased BF16 exp 113). Exp 112 is FP16 subnormal,
    # and exp 104..109 lose mantissa bits or underflow to zero if erroneously cast to FP16!
    exps = np.array(
        [
            [112, 112, 112, 112],  # exact 2^-15 (FP16 subnormal)
            [111, 110, 109, 108],  # deeper FP16 subnormals (109, 108 lose mantissa bits in FP16)
            [107, 106, 105, 104],  # 104 = 2^-23 -> 6 of 7 mantissa bits destroyed in FP16
            [101, 100, 96, 90],  # completely flushed to 0.0 in FP16!
            [112, 113, 114, 121],
            [112, 115, 118, 120],
            [112, 116, 119, 121],
            [112, 117, 120, 121],
        ],
        dtype=np.uint16,
    )
    mants = rng.integers(1, 128, size=(n_rows, 4), dtype=np.uint16)
    scales_bf16 = ((exps << np.uint16(7)) | mants).astype(np.uint16)

    # Confirm exp 112 values are strictly below FP16 min normal (2^-14).
    exp112_vals = bf16_u16_to_f32(scales_bf16[0]).astype(np.float64)
    assert np.all(exp112_vals < float(np.finfo(np.float16).tiny))
    assert np.all(exp112_vals > 0.0)

    # Confirm an FP16 downcast WOULD corrupt rows 1..3 (proving why BF16 preservation matters!).
    scales_f64_exact = bf16_u16_to_f32(scales_bf16).astype(np.float64)
    scales_f16_corrupted = scales_f64_exact.astype(np.float16).astype(np.float64)
    assert not np.array_equal(scales_f16_corrupted, scales_f64_exact)
    assert np.all(scales_f16_corrupted[3] == 0.0)  # total flush-to-zero in FP16

    # Native BF16 repack preserves every single uint16 bit and dequantizes with 0-ULP error.
    repacked = repack_int4_sym_g128(packed_i32, scales_bf16)
    assert repacked.scales_bf16.dtype == np.uint16
    np.testing.assert_array_equal(repacked.scales_bf16, scales_bf16)
    np.testing.assert_array_equal(
        dequantize_int4_sym_g128_fp64(repacked),
        dequantize_int4_sym_g128_i32_fp64(packed_i32, scales_bf16),
    )

    # Attempting to pass float16 scales must fail closed.
    with pytest.raises(ValueError, match="raw uint16 IEEE-754 BF16"):
        repack_int4_sym_g128(packed_i32, scales_f64_exact.astype(np.float16))


def test_fp8_block128_to_w8a8_int8_exact_decode_and_high_parity() -> None:
    rng = np.random.default_rng(31415)
    # Test both exact multiple of 128 ([256, 384]) and non-multiple ([192, 320]) shapes.
    for n_rows, k_cols in ((256, 384), (192, 320)):
        w_true = rng.normal(0.0, 0.25, size=(n_rows, k_cols))
        bn = (n_rows + FP8_BLOCK128_SIZE - 1) // FP8_BLOCK128_SIZE
        bk = (k_cols + FP8_BLOCK128_SIZE - 1) // FP8_BLOCK128_SIZE

        # Construct synthetic block-128 F8_E4M3 weights + BF16 block scales.
        scales_f32 = np.empty((bn, bk), dtype=np.float32)
        w_f8 = np.empty((n_rows, k_cols), dtype=np.uint8)
        for bi in range(bn):
            r0, r1 = bi * FP8_BLOCK128_SIZE, min((bi + 1) * FP8_BLOCK128_SIZE, n_rows)
            for bj in range(bk):
                c0, c1 = bj * FP8_BLOCK128_SIZE, min((bj + 1) * FP8_BLOCK128_SIZE, k_cols)
                blk = w_true[r0:r1, c0:c1]
                s = float(np.max(np.abs(blk)) / 448.0)
                scales_f32[bi, bj] = np.float32(max(s, 1e-6))
                s_bf16_val = float(bf16_u16_to_f32(f32_to_bf16_u16(scales_f32[bi : bi + 1, bj : bj + 1]))[0, 0])
                w_f8[r0:r1, c0:c1] = quantize_fp8_e4m3(blk / s_bf16_val)
        scales_bf16 = f32_to_bf16_u16(scales_f32)

        # Verify exact FP8 block-128 decode against manual per-block reference.
        deq_fp8 = dequantize_fp8_block128_fp64(w_f8, scales_bf16, block_size=FP8_BLOCK128_SIZE)
        manual = np.empty_like(deq_fp8)
        scales_fp64 = bf16_u16_to_f32(scales_bf16).astype(np.float64)
        for bi in range(bn):
            r0, r1 = bi * FP8_BLOCK128_SIZE, min((bi + 1) * FP8_BLOCK128_SIZE, n_rows)
            for bj in range(bk):
                c0, c1 = bj * FP8_BLOCK128_SIZE, min((bj + 1) * FP8_BLOCK128_SIZE, k_cols)
                manual[r0:r1, c0:c1] = e4m3_to_fp64(w_f8[r0:r1, c0:c1]) * scales_fp64[bi, bj]
        np.testing.assert_array_equal(deq_fp8, manual)

        # Convert to Long-K W8A8 INT8 and verify SQNR / cosine parity.
        res = convert_fp8_block128_to_w8a8_int8(w_f8, scales_bf16, block_size=FP8_BLOCK128_SIZE)
        assert res.packed.weights.dtype == np.int8
        assert res.packed.scales.dtype == np.float32
        assert res.packed.n_rows == n_rows
        assert res.packed.k_logical == k_cols
        assert res.packed.b_stride == ((k_cols + 127) // 128) * 128
        assert int(res.packed.weights.min()) >= -127
        assert int(res.packed.weights.max()) <= 127
        assert res.metrics.sqnr_db > 38.0
        assert res.metrics.cosine_similarity > 0.9999
        assert res.metrics.rmse < 5e-3

        # Re-checking measure_quant_parity matches reported metrics identically.
        recheck = measure_quant_parity(deq_fp8, dequantize_w8a8_int8(res.packed))
        assert recheck == res.metrics


def test_header_only_directory_scanner_and_lazy_loader_zero_payload_scan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rng = np.random.default_rng(999)

    # Shard 1: 3D MoE INT4 g128 (K=1536, 0 padding) + 2D INT4 g128 (K=1408, padded to 1536)
    moe_nib = rng.integers(0, 16, size=(4, 16, 1536), dtype=np.uint8)
    moe_i32 = pack_u4_nibbles_to_i32(moe_nib)
    moe_scale = _make_bf16_scales_with_exponents(rng, (4, 16, 12), 112, 121)

    dense_nib = rng.integers(0, 16, size=(16, 1408), dtype=np.uint8)
    dense_i32 = pack_u4_nibbles_to_i32(dense_nib)
    dense_scale = _make_bf16_scales_with_exponents(rng, (16, 11), 115, 121)

    # Shard 2: Companion FP8 block-128 attention linear + BF16 norm/embed
    fp8_w = quantize_fp8_e4m3(rng.normal(0.0, 20.0, size=(256, 256)))
    fp8_s = _make_bf16_scales_with_exponents(rng, (2, 2), 116, 120)
    norm_bf16 = f32_to_bf16_u16(rng.normal(1.0, 0.05, size=(256,)).astype(np.float32))

    shard1 = tmp_path / "model-00001-of-00002.safetensors"
    shard2 = tmp_path / "model-00002-of-00002.safetensors"
    _write_safetensors(
        shard1,
        {
            "model.layers.1.mlp.experts.gate_up_proj_packed": ("I32", moe_i32),
            "model.layers.1.mlp.experts.gate_up_proj_scale": ("BF16", moe_scale),
            "model.layers.0.mlp.down_proj.weight_packed": ("I32", dense_i32),
            "model.layers.0.mlp.down_proj.weight_scale": ("BF16", dense_scale),
        },
    )
    _write_safetensors(
        shard2,
        {
            "model.layers.1.self_attn.o_proj.weight": ("F8_E4M3", fp8_w),
            "model.layers.1.self_attn.o_proj.weight_scale": ("BF16", fp8_s),
            "model.layers.1.input_layernorm.weight": ("BF16", norm_bf16),
        },
    )

    index = {
        "metadata": {"total_size": shard1.stat().st_size + shard2.stat().st_size},
        "weight_map": {
            "model.layers.1.mlp.experts.gate_up_proj_packed": shard1.name,
            "model.layers.1.mlp.experts.gate_up_proj_scale": shard1.name,
            "model.layers.0.mlp.down_proj.weight_packed": shard1.name,
            "model.layers.0.mlp.down_proj.weight_scale": shard1.name,
            "model.layers.1.self_attn.o_proj.weight": shard2.name,
            "model.layers.1.self_attn.o_proj.weight_scale": shard2.name,
            "model.layers.1.input_layernorm.weight": shard2.name,
        },
    }
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(index), encoding="utf-8")
    config = {
        "quantization_config": {
            "quant_method": COMPRESSED_TENSORS_QUANT_METHOD,
            "format": "mixed-precision",
            "config_groups": {
                "group_0": {
                    "weights": {
                        "type": "int",
                        "num_bits": 4,
                        "symmetric": True,
                        "strategy": "group",
                        "group_size": INT4_SYM_G128_GROUP_SIZE,
                    }
                },
                "group_1": {
                    "weights": {
                        "type": "float",
                        "num_bits": 8,
                        "symmetric": True,
                        "strategy": "block",
                        "block_structure": [128, 128],
                    }
                },
            },
        }
    }
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")

    # Enforce ZERO payload reads during header-only scan and inspect_checkpoint!
    def _forbid_read(*args: object, **kwargs: object) -> None:
        raise AssertionError("Payload read must never occur during header-only directory scan")

    with monkeypatch.context() as mp:
        mp.setattr(HFSafetensorsLoader, "_get_mmap", _forbid_read)
        mp.setattr(HFSafetensorsLoader, "get_tensor", _forbid_read)
        mp.setattr(HFSafetensorsLoader, "get_tensor_bytes", _forbid_read)

        inv = scan_compressed_tensors_int4_directory(tmp_path)
        assert isinstance(inv, CompressedTensorsInt4Inventory)
        assert len(inv.shard_files) == 2
        assert inv.total_tensor_count == 7
        assert len(inv.int4_sym_g128_layers) == 2
        assert len(inv.fp8_block128_layers) == 1
        assert len(inv.bf16_tensors) == 1
        assert len(inv.other_tensors) == 0

        by_prefix = {layer.prefix: layer for layer in inv.int4_sym_g128_layers}
        moe_meta = by_prefix["model.layers.1.mlp.experts.gate_up_proj"]
        assert moe_meta.num_experts == 4
        assert moe_meta.out_features == 16
        assert moe_meta.in_features == 1536
        assert moe_meta.group_size == 128

        dense_meta = by_prefix["model.layers.0.mlp.down_proj.weight"]
        assert dense_meta.num_experts is None
        assert dense_meta.out_features == 16
        assert dense_meta.in_features == 1408

        fp8_meta = inv.fp8_block128_layers[0]
        assert fp8_meta.prefix == "model.layers.1.self_attn.o_proj"
        assert fp8_meta.out_features == 256
        assert fp8_meta.in_features == 256
        assert fp8_meta.block_size == 128
        assert fp8_meta.scale_dtype == "BF16"

        # inspect_checkpoint must classify cleanly as COMPRESSED_TENSORS_INT4.
        insp = inspect_checkpoint(tmp_path)
        assert insp.format == CheckpointFormat.COMPRESSED_TENSORS_INT4
        assert is_compressed_tensors_int4_checkpoint(insp.config, [m.name for m in insp.tensors])

    # Now open lazily and verify exact bit-level loading & conversion.
    with open_compressed_tensors_int4(tmp_path) as loader:
        moe_packed = loader.load_int4_sym_g128("model.layers.1.mlp.experts.gate_up_proj")
        assert moe_packed.s_elems == 1536
        np.testing.assert_array_equal(
            moe_packed.dequantize_fp64(),
            dequantize_int4_sym_g128_i32_fp64(moe_i32, moe_scale),
        )

        dense_packed = loader.load_int4_sym_g128("model.layers.0.mlp.down_proj.weight")
        assert dense_packed.s_elems == METAL4_INT4_K_ALIGN * 6  # 1536
        np.testing.assert_array_equal(
            dense_packed.dequantize_fp64(),
            dequantize_int4_sym_g128_i32_fp64(dense_i32, dense_scale),
        )

        w8a8_res = loader.load_fp8_as_w8a8("model.layers.1.self_attn.o_proj")
        assert w8a8_res.packed.n_rows == 256
        assert w8a8_res.packed.k_logical == 256
        assert w8a8_res.metrics.sqnr_db > 38.0
        assert w8a8_res.metrics.cosine_similarity > 0.9999


def test_scanner_rejects_fp16_scales_and_bad_k_alignment(tmp_path: Path) -> None:
    rng = np.random.default_rng(55)
    nib = rng.integers(0, 16, size=(8, 256), dtype=np.uint8)
    packed_i32 = pack_u4_nibbles_to_i32(nib)

    # 1. FP16 scale tensor must be rejected (must preserve native BF16).
    d1 = tmp_path / "bad_fp16_scale"
    d1.mkdir()
    _write_safetensors(
        d1 / "model.safetensors",
        {
            "layer.proj_packed": ("I32", packed_i32),
            "layer.proj_scale": ("F16", np.ones((8, 2), dtype=np.float16)),
        },
    )
    with pytest.raises(CheckpointContractError, match="native BF16"):
        scan_compressed_tensors_int4_directory(d1)

    # 2. K not divisible by 128 must be rejected.
    d2 = tmp_path / "bad_k"
    d2.mkdir()
    nib_bad_k = rng.integers(0, 16, size=(8, 64), dtype=np.uint8)
    _write_safetensors(
        d2 / "model.safetensors",
        {
            "layer.proj_packed": ("I32", pack_u4_nibbles_to_i32(nib_bad_k)),
            "layer.proj_scale": ("BF16", np.full((8, 1), 0x3F80, dtype=np.uint16)),
        },
    )
    with pytest.raises(CheckpointContractError, match="divisible by group_size=128"):
        scan_compressed_tensors_int4_directory(d2)

    # 3. Asymmetric zero-point tensor must be rejected by symmetric loader.
    d3 = tmp_path / "asymmetric_zp"
    d3.mkdir()
    _write_safetensors(
        d3 / "model.safetensors",
        {
            "layer.proj_packed": ("I32", packed_i32),
            "layer.proj_scale": ("BF16", np.full((8, 2), 0x3F80, dtype=np.uint16)),
            "layer.proj_zero_point": ("I32", np.zeros((8, 1), dtype=np.int32)),
        },
    )
    with pytest.raises(CheckpointContractError, match="zero-point"):
        scan_compressed_tensors_int4_directory(d3)
