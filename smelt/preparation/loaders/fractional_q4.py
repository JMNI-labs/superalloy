"""Native lossless ``fractional_q4`` (``group_size=256``) & Vision PTQ checkpoint loader for ``smelt``.

Implements exact bit-faithful codecs, Apple10 NAX signed-int4 repacking, QAT dynamic
per-token INT8 activation quantization, QAT ``group_size=32`` KV quantization, Vision
PTQ formats (``int4_affine`` g32 and ``int8_symmetric`` g32), and header-only
safetensors directory scanning — strictly recipe-free with zero ``alloys`` imports.

Format specifications:
- **Language Model & DFlash2 Assistant (``fractional_q4``, ``group_size=256``):**
  - ``<name>.weight_packed``: ``uint8 [N, K/2]``, ``uint4 [0..15]``, low-nibble even col
    (``q_even = b & 0x0F``, ``q_odd = b >> 4``).
  - ``<name>.weight_scale``: ``float16 [N, K/256]``.
  - ``<name>.weight_offset``: ``float16 [N, K/256]`` (fractional zero point).
  - Dequantization: ``((q + offset) * scale)``.
  - Apple10 NAX signed-int4 repack: ``packed_signed = packed ^ 0x88`` (flips every
    nibble ``q_s = q ^ 0x8`` in two's complement ``[-8..7]``). ``grain`` Metal
    kernels (``fq4_g256.metal`` with ``flags = 1``) add ``+8.0f`` internally and
    consume ``(packed_signed, scale [fp16], offset [fp16 unshifted])``, while
    ``offset_signed = offset.astype(float32) + 8.0`` is kept alongside ``offset``
    for FP64 W4A8 reference checks.
- **Vision Encoder PTQ (``packed_quant_config.json``):**
  - ``int4_affine`` (``group_size=32``): ``weight_packed`` (``uint8 [N, K/2]``),
    ``weight_scale`` (``float16 [N, K/32]``), ``weight_min`` (``float16 [N, K/32]``),
    ``dequant = q * scale + weight_min`` (bit-exact to GGUF Q4_1 / MLX 4-bit affine).
  - ``int8_symmetric`` (``group_size=32``): ``weight`` (``int8 [N, K]`` in ``[-127, 127]``),
    ``weight_scale`` (``float16 [N, K/32]``) (bit-exact to GGUF Q8_0).
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

from smelt.preparation.loaders.quant_pack import (
    PackedBlockInt8,
    PackedQa8,
    pack_block_int8,
    pack_nibbles_even_low,
    pack_qa8_from_signed_nibbles,
    unpack_nibbles_even_low,
    unsigned_to_signed_qa8,
)
from smelt.preparation.loaders.safetensors_hf import (
    HFSafetensorsLoader,
    LoadedTensorMeta,
    SAFETENSORS_STANDARD_HEADER_CAP_BYTES,
)
from smelt.preparation.persistent import CheckpointContractError

FRACTIONAL_Q4_DEFAULT_GROUP_SIZE: int = 256
FRACTIONAL_Q4_KV_GROUP_SIZE: int = 32
VISION_PTQ_GROUP_SIZE: int = 32
FP16_MIN_SUBNORMAL: float = float(np.ldexp(1.0, -24))  # exact 2^-24
PACKED_QUANT_CONFIG_FILENAME: str = "packed_quant_config.json"
QAT_QUANTIZATION_SPEC_FILENAME: str = "qat_quantization_spec.json"


# ---------------------------------------------------------------------------
# Typed return containers (NamedTuples allow both attribute & tuple unpacking)
# ---------------------------------------------------------------------------


class PackedFractionalQ4(NamedTuple):
    """Quantized ``fractional_q4`` tensor (``uint8`` packed nibbles + ``fp16`` scale/offset)."""

    packed: np.ndarray  # uint8 [..., K // 2]
    scale: np.ndarray  # float16 [..., K // group_size]
    offset: np.ndarray  # float16 [..., K // group_size]


class SignedNaxFractionalQ4(NamedTuple):
    """Zero-loss Apple10 NAX signed-int4 repacked ``fractional_q4`` tensor.

    ``grain`` Metal kernels (``fq4_g256.metal`` with ``flags = 1``) add ``+8.0f``
    internally when accumulating the per-group offset correction, so they MUST consume
    ``(packed_signed, scale [fp16], offset [fp16 unshifted])``. ``offset_signed``
    (``float32 = offset + 8.0``) is retained alongside ``offset`` for FP64 W4A8
    reference checks (``w4a8_fractional_q4_matmul_fp64`` and
    ``dequantize_signed_nax_fractional_q4_fp64``).
    """

    packed_signed: np.ndarray  # uint8 [..., K // 2], nibbles in 4-bit two's complement [-8..7]
    scale: np.ndarray  # float16 [..., K // group_size]
    offset: np.ndarray  # float16 [..., K // group_size] (unshifted W_offset for grain fq4_g256.metal with flags=1)
    offset_signed: np.ndarray  # float32 [..., K // group_size] (= offset_fp16 + 8.0 for FP64 W4A8 reference)


class QuantizedInt8ActivationG256(NamedTuple):
    """Dynamic per-token symmetric INT8 activation + per-group int32 sums for W4A8."""

    q: np.ndarray  # int8 [..., K] in [-127, 127]
    scale: np.ndarray  # float16 [...]
    sum_a: np.ndarray  # int32 [..., K // group_size]


class PackedInt4AffineG32(NamedTuple):
    """Vision PTQ ``int4_affine`` (``group_size=32``) tensor."""

    packed: np.ndarray  # uint8 [..., K // 2]
    scale: np.ndarray  # float16 [..., K // 32]
    weight_min: np.ndarray  # float16 [..., K // 32]


class PackedInt8SymmetricG32(NamedTuple):
    """Vision PTQ ``int8_symmetric`` (``group_size=32``) tensor."""

    weight: np.ndarray  # int8 [..., K] in [-127, 127]
    scale: np.ndarray  # float16 [..., K // 32]


# ---------------------------------------------------------------------------
# 1. Core fractional_q4 (group_size=256 / 32) quantize, dequantize, NAX repack
# ---------------------------------------------------------------------------


def _validate_group_size(k_dim: int, group_size: int, fn_name: str) -> int:
    if group_size <= 0 or (group_size % 2) != 0:
        raise ValueError(f"{fn_name}: group_size must be a positive even integer, got {group_size}")
    if k_dim <= 0 or (k_dim % group_size) != 0:
        raise ValueError(
            f"{fn_name}: last dimension K={k_dim} must be a positive multiple of group_size={group_size}"
        )
    return k_dim // group_size


def quantize_fractional_q4(
    w_fp64: np.ndarray,
    group_size: int = FRACTIONAL_Q4_DEFAULT_GROUP_SIZE,
) -> PackedFractionalQ4:
    """Quantize finite float tensor to Meta's exact QAT ``fractional_q4`` format.

    Formula per group of ``group_size`` along the last axis (matching the overflow guard
    in ``grain/kernels/attention/fq4_kv.metal``):
      - ``low = min(w)``, ``high = max(w)``, ``amax = max(|low|, |high|)``
      - ``raw_scale = max((high - low) / 15.0, max(2^-24, amax / 65504.0))``
      - ``scale = fp16(clip(raw_scale, 2^-24, 65504.0))``
      - ``offset = fp16(clip(where(amax > 0.0, low / scale, 0.0), -65504.0, 65504.0))``
      - ``q = rtne(w / scale - offset).clamp(0, 15)``
      - packed low-nibble even col, high-nibble odd col.
    """
    arr = np.asarray(w_fp64, dtype=np.float64)
    if arr.ndim < 1:
        raise ValueError(f"quantize_fractional_q4 expects at least 1D input, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("quantize_fractional_q4 encountered non-finite (NaN/Inf) values")

    lead = arr.shape[:-1]
    k_dim = int(arr.shape[-1])
    num_groups = _validate_group_size(k_dim, group_size, "quantize_fractional_q4")

    grouped = arr.reshape(*lead, num_groups, group_size)
    low = np.min(grouped, axis=-1)
    high = np.max(grouped, axis=-1)
    amax = np.maximum(np.abs(low), np.abs(high))

    raw_scale = np.maximum((high - low) / 15.0, np.maximum(FP16_MIN_SUBNORMAL, amax / 65504.0))
    scale_f16 = np.clip(raw_scale, FP16_MIN_SUBNORMAL, 65504.0).astype(np.float16)
    scale_f64 = scale_f16.astype(np.float64)
    offset_f16 = np.clip(
        np.where(amax > 0.0, low / scale_f64, 0.0), -65504.0, 65504.0
    ).astype(np.float16)
    offset_f64 = offset_f16.astype(np.float64)

    q = np.clip(
        np.rint(grouped / scale_f64[..., None] - offset_f64[..., None]),
        0.0,
        15.0,
    ).astype(np.uint8)
    packed = pack_nibbles_even_low(q.reshape(*lead, k_dim))
    return PackedFractionalQ4(packed=packed, scale=scale_f16, offset=offset_f16)


def dequantize_fractional_q4_fp64(
    packed: np.ndarray,
    scale: np.ndarray,
    offset: np.ndarray,
    group_size: int = FRACTIONAL_Q4_DEFAULT_GROUP_SIZE,
) -> np.ndarray:
    """Exact FP64 dequantizer for ``fractional_q4``: ``((q + offset) * scale)``."""
    p = np.asarray(packed, dtype=np.uint8)
    s = np.asarray(scale)
    o = np.asarray(offset)
    if p.ndim < 1:
        raise ValueError(f"dequantize_fractional_q4_fp64 expects at least 1D packed array, got {p.shape}")
    lead = p.shape[:-1]
    k_dim = int(p.shape[-1]) * 2
    num_groups = _validate_group_size(k_dim, group_size, "dequantize_fractional_q4_fp64")

    expected_g_shape = (*lead, num_groups)
    if s.shape != expected_g_shape:
        raise ValueError(
            f"dequantize_fractional_q4_fp64: scale shape {s.shape} != expected {expected_g_shape}"
        )
    if o.shape != expected_g_shape:
        raise ValueError(
            f"dequantize_fractional_q4_fp64: offset shape {o.shape} != expected {expected_g_shape}"
        )

    q = unpack_nibbles_even_low(p).reshape(*lead, num_groups, group_size).astype(np.float64)
    s_f64 = s.astype(np.float64)[..., None]
    o_f64 = o.astype(np.float64)[..., None]
    out = (q + o_f64) * s_f64
    return np.ascontiguousarray(out.reshape(*lead, k_dim), dtype=np.float64)


def repack_fractional_q4_to_signed_nax(
    packed: np.ndarray,
    scale: np.ndarray,
    offset: np.ndarray,
) -> SignedNaxFractionalQ4:
    """Zero-loss Apple10 NAX signed-int4 repacker.

    Flips the MSB of every 4-bit nibble (``q_s = q ^ 0x8``, i.e. ``packed ^ 0x88``) so each
    nibble directly encodes signed two's-complement ``q_s = q - 8 in [-8, 7]``.

    Retains ``offset`` (``float16``, unshifted) alongside ``offset_signed``
    (``float32 = offset + 8.0``):
      - ``grain`` Metal kernels (``fq4_g256.metal``) add ``+8.0f`` internally and MUST
        consume ``(packed_signed, scale [fp16], offset [fp16 unshifted])`` with ``flags = 1``.
      - FP64 reference helpers (``w4a8_fractional_q4_matmul_fp64``,
        ``dequantize_signed_nax_fractional_q4_fp64``) consume ``offset_signed`` so
        ``q_s + offset_signed == q + offset``.
    """
    p = np.asarray(packed, dtype=np.uint8)
    s = np.asarray(scale, dtype=np.float16)
    o = np.asarray(offset, dtype=np.float16)
    if p.ndim < 1:
        raise ValueError(f"repack_fractional_q4_to_signed_nax expects >=1D packed array, got {p.shape}")
    if s.shape != o.shape or s.shape[:-1] != p.shape[:-1]:
        raise ValueError(
            f"repack_fractional_q4_to_signed_nax shape mismatch: "
            f"packed={p.shape}, scale={s.shape}, offset={o.shape}"
        )
    packed_signed = np.bitwise_xor(p, np.uint8(0x88)).astype(np.uint8)
    offset_signed = (o.astype(np.float32) + np.float32(8.0)).astype(np.float32)
    return SignedNaxFractionalQ4(
        packed_signed=packed_signed,
        scale=s.copy(),
        offset=o.copy(),
        offset_signed=offset_signed,
    )


def unpack_signed_nibbles_even_low(packed_signed: np.ndarray) -> np.ndarray:
    """Unpack 4-bit two's-complement nibbles ``[-8, 7]`` (low nibble even col) to ``int8``."""
    raw_u = unpack_nibbles_even_low(packed_signed)
    # Sign-extend 4-bit two's complement: values >= 8 represent raw_u - 16.
    return np.where(raw_u >= 8, raw_u.astype(np.int16) - 16, raw_u.astype(np.int16)).astype(np.int8)


def dequantize_signed_nax_fractional_q4_fp64(
    packed_signed: np.ndarray,
    scale: np.ndarray,
    offset_signed: np.ndarray,
    group_size: int = FRACTIONAL_Q4_DEFAULT_GROUP_SIZE,
) -> np.ndarray:
    """Exact FP64 dequantizer for signed-NAX repacked ``fractional_q4``."""
    p = np.asarray(packed_signed, dtype=np.uint8)
    s = np.asarray(scale)
    o_s = np.asarray(offset_signed)
    lead = p.shape[:-1]
    k_dim = int(p.shape[-1]) * 2
    num_groups = _validate_group_size(k_dim, group_size, "dequantize_signed_nax_fractional_q4_fp64")
    expected_g_shape = (*lead, num_groups)
    if s.shape != expected_g_shape or o_s.shape != expected_g_shape:
        raise ValueError(
            f"dequantize_signed_nax_fractional_q4_fp64 shape mismatch: "
            f"scale={s.shape}, offset_signed={o_s.shape}, expected={expected_g_shape}"
        )
    q_s = unpack_signed_nibbles_even_low(p).reshape(*lead, num_groups, group_size).astype(np.float64)
    out = (q_s + o_s.astype(np.float64)[..., None]) * s.astype(np.float64)[..., None]
    return np.ascontiguousarray(out.reshape(*lead, k_dim), dtype=np.float64)


# ---------------------------------------------------------------------------
# 2. QAT dynamic per-token INT8 activation quantizer + W4A8 NAX matmul & KV Q4
# ---------------------------------------------------------------------------


def quantize_int8_per_token_g256(
    x_fp64: np.ndarray,
    group_size: int = FRACTIONAL_Q4_DEFAULT_GROUP_SIZE,
) -> QuantizedInt8ActivationG256:
    """Exact QAT dynamic per-token symmetric INT8 activation quantizer with per-group sums.

    Formula per token row along the last axis ``K``:
      - ``scale = fp16(max(amax / 127.0, 2^-24))``
      - ``q = rtne(x / scale).clamp(-127, 127)`` (``int8``)
      - ``sum_a[..., g] = sum(q[..., g*group_size : (g+1)*group_size], dtype=int32)``
    """
    arr = np.asarray(x_fp64, dtype=np.float64)
    if arr.ndim < 1:
        raise ValueError(f"quantize_int8_per_token_g256 expects >=1D input, got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("quantize_int8_per_token_g256 encountered non-finite (NaN/Inf) values")
    lead = arr.shape[:-1]
    k_dim = int(arr.shape[-1])
    num_groups = _validate_group_size(k_dim, group_size, "quantize_int8_per_token_g256")

    amax = np.max(np.abs(arr), axis=-1)
    scale_f16 = np.clip(
        np.maximum(amax / 127.0, FP16_MIN_SUBNORMAL), FP16_MIN_SUBNORMAL, 65504.0
    ).astype(np.float16)
    scale_f64 = scale_f16.astype(np.float64)
    q = np.clip(np.rint(arr / scale_f64[..., None]), -127.0, 127.0).astype(np.int8)
    sum_a = np.sum(
        q.reshape(*lead, num_groups, group_size).astype(np.int32),
        axis=-1,
        dtype=np.int32,
    )
    return QuantizedInt8ActivationG256(q=q, scale=scale_f16, sum_a=sum_a)


def w4a8_fractional_q4_matmul_fp64(
    act: QuantizedInt8ActivationG256,
    weight_nax: SignedNaxFractionalQ4,
    group_size: int = FRACTIONAL_Q4_DEFAULT_GROUP_SIZE,
) -> np.ndarray:
    """Exact W4A8 integer-dot + signed-offset matmul matching NAX hardware arithmetic.

    Computes for ``act.q [..., M, K]`` and ``weight_nax [N, K]``:
      ``Y[..., m, n] = s_a[..., m] * sum_g s_w[n, g] * (dot_i32(q_a, q_s) + offset_signed[n, g] * sum_a[..., m, g])``
    """
    q_a = np.asarray(act.q, dtype=np.int8)
    s_a = np.asarray(act.scale, dtype=np.float64)
    sum_a = np.asarray(act.sum_a, dtype=np.int32)
    if q_a.ndim < 1:
        raise ValueError(f"Expected >=1D activation tensor, got {q_a.shape}")
    lead = q_a.shape[:-1]
    k_dim = int(q_a.shape[-1])
    num_groups = _validate_group_size(k_dim, group_size, "w4a8_fractional_q4_matmul_fp64")

    q_w = unpack_signed_nibbles_even_low(weight_nax.packed_signed)  # int8 [N, K]
    if q_w.ndim != 2 or q_w.shape[1] != k_dim:
        raise ValueError(
            f"Weight shape {q_w.shape} incompatible with activation K={k_dim}"
        )
    n_rows = q_w.shape[0]
    s_w = np.asarray(weight_nax.scale, dtype=np.float64)  # [N, G]
    o_s = np.asarray(weight_nax.offset_signed, dtype=np.float64)  # [N, G]

    flat_m = int(np.prod(lead)) if lead else 1
    q_a_g = q_a.reshape(flat_m, num_groups, group_size).astype(np.int32)
    q_w_g = q_w.reshape(n_rows, num_groups, group_size).astype(np.int32)
    sum_a_g = sum_a.reshape(flat_m, num_groups).astype(np.float64)
    s_a_flat = s_a.reshape(flat_m)

    # Exact int32 per-group dot product: [M, N, G]
    dot_i32 = np.einsum("mgk,ngk->mng", q_a_g, q_w_g, dtype=np.int32)
    # Offset correction + group scale accumulation in FP64:
    group_terms = (dot_i32.astype(np.float64) + o_s[None, :, :] * sum_a_g[:, None, :]) * s_w[None, :, :]
    out = s_a_flat[:, None] * np.sum(group_terms, axis=-1)
    return np.ascontiguousarray(out.reshape(*lead, n_rows), dtype=np.float64)


def quantize_kv_fractional_q4_g32(kv_fp64: np.ndarray) -> PackedFractionalQ4:
    """Exact QAT ``fractional_q4`` ``group_size=32`` KV quantizer."""
    return quantize_fractional_q4(kv_fp64, group_size=FRACTIONAL_Q4_KV_GROUP_SIZE)


def dequantize_kv_fractional_q4_g32_fp64(
    packed: np.ndarray,
    scale: np.ndarray,
    offset: np.ndarray,
) -> np.ndarray:
    """Exact QAT ``fractional_q4`` ``group_size=32`` KV dequantizer."""
    return dequantize_fractional_q4_fp64(
        packed, scale, offset, group_size=FRACTIONAL_Q4_KV_GROUP_SIZE
    )


def fq4_g32_bytes_per_head(head_dim: int) -> int:
    """Exact byte footprint per KV head for ``fractional_q4`` ``group_size=32``.

    Each 32-element group stores 16 B packed uint4 + 2 B fp16 scale + 2 B fp16 offset = 20 B.
    """
    if head_dim <= 0 or (head_dim % FRACTIONAL_Q4_KV_GROUP_SIZE) != 0:
        raise ValueError(
            f"fq4_g32 requires head_dim to be a positive multiple of {FRACTIONAL_Q4_KV_GROUP_SIZE}, "
            f"got {head_dim}"
        )
    return 20 * (head_dim // FRACTIONAL_Q4_KV_GROUP_SIZE)


# ---------------------------------------------------------------------------
# 3. Vision Encoder PTQ formats: int4_affine (g32) and int8_symmetric (g32)
# ---------------------------------------------------------------------------


def quantize_int4_affine_g32(
    w_fp64: np.ndarray,
    group_size: int = VISION_PTQ_GROUP_SIZE,
) -> PackedInt4AffineG32:
    """Quantize Vision PTQ ``int4_affine`` (``group_size=32``): ``dequant = q * scale + min``."""
    arr = np.asarray(w_fp64, dtype=np.float64)
    if arr.ndim < 1:
        raise ValueError(f"quantize_int4_affine_g32 expects >=1D input, got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("quantize_int4_affine_g32 encountered non-finite (NaN/Inf) values")
    lead = arr.shape[:-1]
    k_dim = int(arr.shape[-1])
    num_groups = _validate_group_size(k_dim, group_size, "quantize_int4_affine_g32")

    grouped = arr.reshape(*lead, num_groups, group_size)
    low = np.min(grouped, axis=-1)
    high = np.max(grouped, axis=-1)
    diff = high - low
    span = np.where(diff > 0.0, diff, np.abs(high))

    scale_f16 = np.maximum(span / 15.0, FP16_MIN_SUBNORMAL).astype(np.float16)
    min_f16 = low.astype(np.float16)
    scale_f64 = scale_f16.astype(np.float64)[..., None]
    min_f64 = min_f16.astype(np.float64)[..., None]

    q = np.clip(np.rint((grouped - min_f64) / scale_f64), 0.0, 15.0).astype(np.uint8)
    packed = pack_nibbles_even_low(q.reshape(*lead, k_dim))
    return PackedInt4AffineG32(packed=packed, scale=scale_f16, weight_min=min_f16)


def dequantize_int4_affine_g32_fp64(
    packed: np.ndarray,
    scale: np.ndarray,
    weight_min: np.ndarray,
    group_size: int = VISION_PTQ_GROUP_SIZE,
) -> np.ndarray:
    """Exact FP64 dequantizer for Vision PTQ ``int4_affine`` (bit-exact to GGUF Q4_1 / MLX 4-bit)."""
    p = np.asarray(packed, dtype=np.uint8)
    s = np.asarray(scale)
    m = np.asarray(weight_min)
    lead = p.shape[:-1]
    k_dim = int(p.shape[-1]) * 2
    num_groups = _validate_group_size(k_dim, group_size, "dequantize_int4_affine_g32_fp64")
    expected_g_shape = (*lead, num_groups)
    if s.shape != expected_g_shape or m.shape != expected_g_shape:
        raise ValueError(
            f"dequantize_int4_affine_g32_fp64 shape mismatch: "
            f"scale={s.shape}, weight_min={m.shape}, expected={expected_g_shape}"
        )
    q = unpack_nibbles_even_low(p).reshape(*lead, num_groups, group_size).astype(np.float64)
    out = q * s.astype(np.float64)[..., None] + m.astype(np.float64)[..., None]
    return np.ascontiguousarray(out.reshape(*lead, k_dim), dtype=np.float64)


def repack_int4_affine_g32_to_qa8(
    packed: np.ndarray,
    scale: np.ndarray,
    weight_min: np.ndarray,
    group_size: int = VISION_PTQ_GROUP_SIZE,
) -> PackedQa8:
    """Lossless algebraic repack of Vision PTQ ``int4_affine`` g32 to canonical ``PackedQa8``."""
    p = np.asarray(packed, dtype=np.uint8)
    if p.ndim != 2:
        raise ValueError(f"repack_int4_affine_g32_to_qa8 expects 2D [N, K/2] packed, got {p.shape}")
    q_u4 = unpack_nibbles_even_low(p)
    q_s, s_f32, b_prime = unsigned_to_signed_qa8(
        q_u4,
        np.asarray(scale, dtype=np.float64),
        np.asarray(weight_min, dtype=np.float64),
    )
    return pack_qa8_from_signed_nibbles(q_s, s_f32, b_prime, group_size=group_size)


def quantize_int8_symmetric_g32(
    w_fp64: np.ndarray,
    group_size: int = VISION_PTQ_GROUP_SIZE,
) -> PackedInt8SymmetricG32:
    """Quantize Vision PTQ ``int8_symmetric`` (``group_size=32``, ``[-127, 127]``, bit-exact to Q8_0)."""
    arr = np.asarray(w_fp64, dtype=np.float64)
    if arr.ndim < 1:
        raise ValueError(f"quantize_int8_symmetric_g32 expects >=1D input, got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("quantize_int8_symmetric_g32 encountered non-finite (NaN/Inf) values")
    lead = arr.shape[:-1]
    k_dim = int(arr.shape[-1])
    num_groups = _validate_group_size(k_dim, group_size, "quantize_int8_symmetric_g32")

    grouped = arr.reshape(*lead, num_groups, group_size)
    amax = np.max(np.abs(grouped), axis=-1)
    scale_f16 = np.maximum(amax / 127.0, FP16_MIN_SUBNORMAL).astype(np.float16)
    scale_f64 = scale_f16.astype(np.float64)[..., None]

    q = np.clip(np.rint(grouped / scale_f64), -127.0, 127.0).astype(np.int8)
    return PackedInt8SymmetricG32(
        weight=np.ascontiguousarray(q.reshape(*lead, k_dim), dtype=np.int8),
        scale=scale_f16,
    )


def dequantize_int8_symmetric_g32_fp64(
    weight_i8: np.ndarray,
    scale: np.ndarray,
    group_size: int = VISION_PTQ_GROUP_SIZE,
) -> np.ndarray:
    """Exact FP64 dequantizer for Vision PTQ ``int8_symmetric`` (bit-exact to GGUF Q8_0)."""
    w = np.asarray(weight_i8, dtype=np.int8)
    s = np.asarray(scale)
    lead = w.shape[:-1]
    k_dim = int(w.shape[-1])
    num_groups = _validate_group_size(k_dim, group_size, "dequantize_int8_symmetric_g32_fp64")
    expected_g_shape = (*lead, num_groups)
    if s.shape != expected_g_shape:
        raise ValueError(
            f"dequantize_int8_symmetric_g32_fp64 shape mismatch: "
            f"scale={s.shape}, expected={expected_g_shape}"
        )
    grouped = w.reshape(*lead, num_groups, group_size).astype(np.float64)
    out = grouped * s.astype(np.float64)[..., None]
    return np.ascontiguousarray(out.reshape(*lead, k_dim), dtype=np.float64)


def repack_int8_symmetric_g32_to_block_int8(
    weight_i8: np.ndarray,
    scale: np.ndarray,
    group_size: int = VISION_PTQ_GROUP_SIZE,
) -> PackedBlockInt8:
    """Lossless repack of Vision PTQ ``int8_symmetric`` g32 to canonical ``PackedBlockInt8``."""
    w = np.asarray(weight_i8, dtype=np.int8)
    if w.ndim != 2:
        raise ValueError(
            f"repack_int8_symmetric_g32_to_block_int8 expects 2D [N, K] weight, got {w.shape}"
        )
    s_f32 = np.asarray(scale, dtype=np.float32)
    zeros_f32 = np.zeros_like(s_f32, dtype=np.float32)
    return pack_block_int8(w, s_f32, zeros_f32, group_size=group_size)


# ---------------------------------------------------------------------------
# 4. Header-only safetensors directory scanner (zero payload materialization)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class FractionalQ4LayerMeta:
    """Header-only metadata for one ``fractional_q4`` linear layer."""

    prefix: str
    weight_packed_name: str
    weight_scale_name: str
    weight_offset_name: str
    out_features: int
    in_features: int
    group_size: int
    payload_bytes: int


@dataclass(frozen=True, slots=True)
class Int4AffineLayerMeta:
    """Header-only metadata for one Vision PTQ ``int4_affine`` (g32) linear layer."""

    prefix: str
    weight_packed_name: str
    weight_scale_name: str
    weight_min_name: str
    out_features: int
    in_features: int
    group_size: int
    payload_bytes: int


@dataclass(frozen=True, slots=True)
class Int8SymLayerMeta:
    """Header-only metadata for one Vision PTQ ``int8_symmetric`` (g32) linear layer."""

    prefix: str
    weight_name: str
    weight_scale_name: str
    out_features: int
    in_features: int
    group_size: int
    payload_bytes: int


@dataclass(frozen=True, slots=True)
class FractionalQ4DirectoryInventory:
    """Complete header-only inventory of a ``fractional_q4`` / Vision PTQ safetensors directory."""

    root: Path
    shard_files: tuple[Path, ...]
    packed_quant_config: dict[str, Any] = field(default_factory=dict)
    qat_quantization_spec: dict[str, Any] = field(default_factory=dict)
    config: dict[str, Any] = field(default_factory=dict)
    fractional_q4_layers: tuple[FractionalQ4LayerMeta, ...] = ()
    int4_affine_g32_layers: tuple[Int4AffineLayerMeta, ...] = ()
    int8_sym_g32_layers: tuple[Int8SymLayerMeta, ...] = ()
    bf16_tensors: tuple[LoadedTensorMeta, ...] = ()
    other_tensors: tuple[LoadedTensorMeta, ...] = ()
    total_tensor_count: int = 0
    total_payload_bytes: int = 0

    def summary(self) -> dict[str, Any]:
        return {
            "root": str(self.root),
            "shard_count": len(self.shard_files),
            "total_tensor_count": self.total_tensor_count,
            "total_payload_bytes": self.total_payload_bytes,
            "fractional_q4_layers": len(self.fractional_q4_layers),
            "int4_affine_g32_layers": len(self.int4_affine_g32_layers),
            "int8_sym_g32_layers": len(self.int8_sym_g32_layers),
            "bf16_tensors": len(self.bf16_tensors),
            "other_tensors": len(self.other_tensors),
            "has_packed_quant_config": bool(self.packed_quant_config),
            "has_qat_quantization_spec": bool(self.qat_quantization_spec),
        }


def _read_optional_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CheckpointContractError(f"Malformed JSON metadata file {path}: {exc}") from exc
    if not isinstance(obj, dict):
        raise CheckpointContractError(f"{path} must contain a JSON object")
    return obj


def is_fractional_q4_checkpoint(
    root: str | Path,
    tensor_names: Iterable[str] = (),
) -> bool:
    """Detect a ``fractional_q4`` checkpoint from metadata JSONs or ``.weight_offset`` suffixes."""
    root_path = Path(root)
    base_dir = root_path.parent if root_path.is_file() else root_path
    if (base_dir / PACKED_QUANT_CONFIG_FILENAME).is_file():
        return True
    if (base_dir / QAT_QUANTIZATION_SPEC_FILENAME).is_file():
        return True
    name_set = set(tensor_names)
    for name in name_set:
        if name.endswith(".weight_offset"):
            prefix = name[: -len(".weight_offset")]
            if f"{prefix}.weight_packed" in name_set and f"{prefix}.weight_scale" in name_set:
                return True
    return False


def _validate_2d_scale_group_size(
    prefix: str,
    n_rows: int,
    k_cols: int,
    scale_meta: LoadedTensorMeta,
    *,
    kind: str,
    expected_group_size: int | None = None,
) -> int:
    if len(scale_meta.shape) != 2:
        raise CheckpointContractError(
            f"{kind} layer {prefix!r}: scale tensor {scale_meta.name!r} must be 2D, "
            f"got shape {scale_meta.shape}"
        )
    s_rows, s_cols = scale_meta.shape
    if s_rows != n_rows or s_cols <= 0:
        raise CheckpointContractError(
            f"{kind} layer {prefix!r}: scale shape {scale_meta.shape} incompatible with N={n_rows}"
        )
    if k_cols % s_cols != 0:
        raise CheckpointContractError(
            f"{kind} layer {prefix!r}: in_features={k_cols} not divisible by scale cols={s_cols}"
        )
    gs = k_cols // s_cols
    if expected_group_size is not None and gs != expected_group_size:
        raise CheckpointContractError(
            f"{kind} layer {prefix!r}: inferred group_size={gs} != expected {expected_group_size}"
        )
    return gs


def _lookup_configured_group_size(
    prefix: str,
    packed_quant_config: Mapping[str, Any],
    qat_spec: Mapping[str, Any],
    *,
    scheme: str,
) -> int | None:
    # Check per-layer overrides in packed_quant_config["layers"] if present
    layers_cfg = packed_quant_config.get("layers")
    if isinstance(layers_cfg, Mapping) and prefix in layers_cfg:
        entry = layers_cfg[prefix]
        if isinstance(entry, Mapping) and isinstance(entry.get("group_size"), int):
            return int(entry["group_size"])
    # Check per-scheme section in packed_quant_config
    schemes_cfg = packed_quant_config.get("schemes")
    if isinstance(schemes_cfg, Mapping) and scheme in schemes_cfg:
        entry = schemes_cfg[scheme]
        if isinstance(entry, Mapping) and isinstance(entry.get("group_size"), int):
            return int(entry["group_size"])
    if scheme == "fractional_q4":
        for key in ("weight_group_size", "group_size"):
            val = qat_spec.get(key)
            if isinstance(val, int) and not isinstance(val, bool):
                return val
        w_spec = qat_spec.get("weight")
        if isinstance(w_spec, Mapping) and isinstance(w_spec.get("group_size"), int):
            return int(w_spec["group_size"])
    return None


def scan_fractional_q4_directory(
    snapshot_dir: str | Path,
    *,
    max_header_bytes: int = SAFETENSORS_STANDARD_HEADER_CAP_BYTES,
) -> FractionalQ4DirectoryInventory:
    """Scan a safetensors checkpoint directory header-only and inventory all quantized & BF16 tensors.

    Parses ``packed_quant_config.json`` and ``qat_quantization_spec.json`` (when present) and
    validates all ``fractional_q4``, ``int4_affine_g32``, ``int8_sym_g32``, and ``bf16`` tensors
    strictly from safetensors headers without loading multi-GiB tensor payloads into RAM.
    """
    root = Path(snapshot_dir)
    if not root.exists():
        raise FileNotFoundError(f"Snapshot path does not exist: {root}")
    meta_dir = root.parent if root.is_file() else root

    packed_quant_config = _read_optional_json(meta_dir / PACKED_QUANT_CONFIG_FILENAME)
    qat_quantization_spec = _read_optional_json(meta_dir / QAT_QUANTIZATION_SPEC_FILENAME)

    with HFSafetensorsLoader(root, max_header_bytes=max_header_bytes) as loader:
        metas = tuple(loader.iter_tensor_meta())
        shard_files = loader.shard_files
        config = dict(loader.config)
        total_payload_bytes = loader.total_payload_bytes()

    by_name: dict[str, LoadedTensorMeta] = {m.name: m for m in metas}
    consumed: set[str] = set()

    fq4_layers: list[FractionalQ4LayerMeta] = []
    int4_affine_layers: list[Int4AffineLayerMeta] = []
    int8_sym_layers: list[Int8SymLayerMeta] = []

    # 1. Identify packed 4-bit layers: fractional_q4 (.weight_offset) vs int4_affine (.weight_min)
    for name in sorted(by_name.keys()):
        if not name.endswith(".weight_packed"):
            continue
        prefix = name[: -len(".weight_packed")]
        packed_meta = by_name[name]
        if packed_meta.dtype != "U8" or len(packed_meta.shape) != 2:
            raise CheckpointContractError(
                f"Packed 4-bit layer {prefix!r}: {name!r} must be 2D U8, "
                f"got {packed_meta.dtype}{list(packed_meta.shape)}"
            )
        n_rows, packed_cols = packed_meta.shape
        k_cols = packed_cols * 2

        scale_name = f"{prefix}.weight_scale"
        offset_name = f"{prefix}.weight_offset"
        min_name = f"{prefix}.weight_min"
        if scale_name not in by_name:
            raise CheckpointContractError(
                f"Packed 4-bit layer {prefix!r}: missing companion scale tensor {scale_name!r}"
            )
        scale_meta = by_name[scale_name]
        has_offset = offset_name in by_name
        has_min = min_name in by_name
        if has_offset and has_min:
            raise CheckpointContractError(
                f"Packed 4-bit layer {prefix!r}: ambiguous format with both "
                f"{offset_name!r} and {min_name!r}"
            )
        if not has_offset and not has_min:
            raise CheckpointContractError(
                f"Packed 4-bit layer {prefix!r}: missing both {offset_name!r} and {min_name!r}"
            )

        if has_offset:
            offset_meta = by_name[offset_name]
            expected_gs = _lookup_configured_group_size(
                prefix, packed_quant_config, qat_quantization_spec, scheme="fractional_q4"
            )
            gs = _validate_2d_scale_group_size(
                prefix, n_rows, k_cols, scale_meta, kind="fractional_q4", expected_group_size=expected_gs
            )
            if offset_meta.shape != scale_meta.shape:
                raise CheckpointContractError(
                    f"fractional_q4 layer {prefix!r}: offset shape {offset_meta.shape} != "
                    f"scale shape {scale_meta.shape}"
                )
            fq4_layers.append(
                FractionalQ4LayerMeta(
                    prefix=prefix,
                    weight_packed_name=name,
                    weight_scale_name=scale_name,
                    weight_offset_name=offset_name,
                    out_features=n_rows,
                    in_features=k_cols,
                    group_size=gs,
                    payload_bytes=packed_meta.nbytes + scale_meta.nbytes + offset_meta.nbytes,
                )
            )
            consumed.update((name, scale_name, offset_name))
        else:
            min_meta = by_name[min_name]
            expected_gs = (
                _lookup_configured_group_size(
                    prefix, packed_quant_config, qat_quantization_spec, scheme="int4_affine"
                )
                or VISION_PTQ_GROUP_SIZE
            )
            gs = _validate_2d_scale_group_size(
                prefix, n_rows, k_cols, scale_meta, kind="int4_affine", expected_group_size=expected_gs
            )
            if min_meta.shape != scale_meta.shape:
                raise CheckpointContractError(
                    f"int4_affine layer {prefix!r}: weight_min shape {min_meta.shape} != "
                    f"scale shape {scale_meta.shape}"
                )
            int4_affine_layers.append(
                Int4AffineLayerMeta(
                    prefix=prefix,
                    weight_packed_name=name,
                    weight_scale_name=scale_name,
                    weight_min_name=min_name,
                    out_features=n_rows,
                    in_features=k_cols,
                    group_size=gs,
                    payload_bytes=packed_meta.nbytes + scale_meta.nbytes + min_meta.nbytes,
                )
            )
            consumed.update((name, scale_name, min_name))

    # 2. Identify Vision PTQ int8_symmetric layers (<prefix>.weight I8 + <prefix>.weight_scale)
    for name in sorted(by_name.keys()):
        if name in consumed or not name.endswith(".weight_scale"):
            continue
        prefix = name[: -len(".weight_scale")]
        weight_name = f"{prefix}.weight"
        if weight_name not in by_name or weight_name in consumed:
            continue
        w_meta = by_name[weight_name]
        s_meta = by_name[name]
        if w_meta.dtype != "I8" or len(w_meta.shape) != 2:
            continue
        n_rows, k_cols = w_meta.shape
        expected_gs = (
            _lookup_configured_group_size(
                prefix, packed_quant_config, qat_quantization_spec, scheme="int8_symmetric"
            )
            or VISION_PTQ_GROUP_SIZE
        )
        gs = _validate_2d_scale_group_size(
            prefix, n_rows, k_cols, s_meta, kind="int8_symmetric", expected_group_size=expected_gs
        )
        int8_sym_layers.append(
            Int8SymLayerMeta(
                prefix=prefix,
                weight_name=weight_name,
                weight_scale_name=name,
                out_features=n_rows,
                in_features=k_cols,
                group_size=gs,
                payload_bytes=w_meta.nbytes + s_meta.nbytes,
            )
        )
        consumed.update((weight_name, name))

    # 3. Remaining unquantized tensors: split BF16 vs other (F16/F32/etc.)
    bf16_tensors: list[LoadedTensorMeta] = []
    other_tensors: list[LoadedTensorMeta] = []
    for name in sorted(by_name.keys()):
        if name in consumed:
            continue
        meta = by_name[name]
        if meta.dtype == "BF16":
            bf16_tensors.append(meta)
        else:
            other_tensors.append(meta)

    return FractionalQ4DirectoryInventory(
        root=root,
        shard_files=shard_files,
        packed_quant_config=packed_quant_config,
        qat_quantization_spec=qat_quantization_spec,
        config=config,
        fractional_q4_layers=tuple(fq4_layers),
        int4_affine_g32_layers=tuple(int4_affine_layers),
        int8_sym_g32_layers=tuple(int8_sym_layers),
        bf16_tensors=tuple(bf16_tensors),
        other_tensors=tuple(other_tensors),
        total_tensor_count=len(metas),
        total_payload_bytes=total_payload_bytes,
    )


__all__ = [
    "FP16_MIN_SUBNORMAL",
    "FRACTIONAL_Q4_DEFAULT_GROUP_SIZE",
    "FRACTIONAL_Q4_KV_GROUP_SIZE",
    "PACKED_QUANT_CONFIG_FILENAME",
    "QAT_QUANTIZATION_SPEC_FILENAME",
    "VISION_PTQ_GROUP_SIZE",
    "FractionalQ4DirectoryInventory",
    "FractionalQ4LayerMeta",
    "Int4AffineLayerMeta",
    "Int8SymLayerMeta",
    "PackedFractionalQ4",
    "PackedInt4AffineG32",
    "PackedInt8SymmetricG32",
    "QuantizedInt8ActivationG256",
    "SignedNaxFractionalQ4",
    "dequantize_fractional_q4_fp64",
    "dequantize_int4_affine_g32_fp64",
    "dequantize_int8_symmetric_g32_fp64",
    "dequantize_kv_fractional_q4_g32_fp64",
    "dequantize_signed_nax_fractional_q4_fp64",
    "fq4_g32_bytes_per_head",
    "is_fractional_q4_checkpoint",
    "quantize_fractional_q4",
    "quantize_int4_affine_g32",
    "quantize_int8_per_token_g256",
    "quantize_int8_symmetric_g32",
    "quantize_kv_fractional_q4_g32",
    "repack_fractional_q4_to_signed_nax",
    "repack_int4_affine_g32_to_qa8",
    "repack_int8_symmetric_g32_to_block_int8",
    "scan_fractional_q4_directory",
    "unpack_signed_nibbles_even_low",
    "w4a8_fractional_q4_matmul_fp64",
]
