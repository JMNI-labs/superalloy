"""Lossless ``compressed-tensors`` symmetric INT4 g128 & companion block-128 FP8 intake loader.

Pure NumPy (zero PyTorch/CUDA/MLX dependencies) with strict header-only directory scanning:
- Detects ``quant_method == "compressed-tensors"`` symmetric INT4 group-128 layers
  (``*_packed`` ``I32`` + ``*_scale`` ``BF16`` pairs) in BOTH 2D ``[N, K/8]`` and 3D MoE
  ``[E, N, K/8]`` stacked tensor layouts, plus companion block-128 FP8 (``F8_E4M3`` +
  ``BF16`` ``weight_scale``) layers, without materializing tensor payloads during scan.
- Zero-copy little-endian ``I32 [..., K/8]`` -> ``uint8 [..., K/2]`` nibble view matching
  ``pack_nibbles_even_low``, plus Apple10 NAX two's-complement signed flip (``^ 0x88`` for
  ``q_s = q - 8 in [-8..7]``) and Metal 4 ``S_elems = align_up(K, 256)`` stride alignment.
- Native IEEE-754 ``bfloat16`` scale preservation (raw ``uint16`` BF16 bits): NEVER downcasts
  to ``FP16`` (scales with biased exponent ``<= 112``, i.e. ``<= 2^-15``, are FP16 subnormal
  and lower exponents lose mantissa bits or underflow in FP16).
- Exact 0-ULP FP64 dequantizer verifying bit-exact parity between raw ``I32``+``BF16`` intake
  and repacked Apple10 signed NAX storage.
- Companion FP8 block-128 (``[128, 128]`` ``F8_E4M3`` + ``BF16`` ``weight_scale``) -> Long-K
  ``W8A8`` per-row symmetric ``INT8`` (``[-127, 127]`` + FP32 scale) converter with exact
  SQNR / cosine parity diagnostics.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from smelt.preparation.core_storage import align_up
from smelt.preparation.loaders.fractional_q4 import unpack_signed_nibbles_even_low
from smelt.preparation.loaders.nvfp4_modelopt import e4m3_to_fp64
from smelt.preparation.loaders.quant_pack import (
    PackedW8A8,
    bf16_u16_to_f32,
    dequantize_w8a8_int8,
    pack_nibbles_even_low,
    pack_w8a8_int8,
    unpack_nibbles_even_low,
)
from smelt.preparation.loaders.safetensors_hf import (
    SAFETENSORS_STANDARD_HEADER_CAP_BYTES,
    HFSafetensorsLoader,
    LoadedTensorMeta,
)
from smelt.preparation.persistent import CheckpointContractError

COMPRESSED_TENSORS_QUANT_METHOD: str = "compressed-tensors"
INT4_SYM_G128_GROUP_SIZE: int = 128
INT4_SYM_G128_ZERO_POINT: int = 8
FP8_BLOCK128_SIZE: int = 128
METAL4_INT4_K_ALIGN: int = 256


# ---------------------------------------------------------------------------
# Metadata & typed containers
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Int4SymG128LayerMeta:
    """Header-only metadata for one ``compressed-tensors`` symmetric INT4 g128 layer."""

    prefix: str
    packed_name: str
    scale_name: str
    out_features: int
    in_features: int
    group_size: int
    payload_bytes: int
    num_experts: int | None = None
    shape_name: str | None = None


@dataclass(frozen=True, slots=True)
class Fp8Block128LayerMeta:
    """Header-only metadata for one companion block-128 ``F8_E4M3`` + scale layer."""

    prefix: str
    weight_name: str
    scale_name: str
    out_features: int
    in_features: int
    block_size: int
    scale_dtype: str
    payload_bytes: int
    num_experts: int | None = None


@dataclass(frozen=True, slots=True)
class CompressedTensorsInt4Inventory:
    """Header-only directory inventory for a ``compressed-tensors`` INT4 g128 checkpoint."""

    root: Path
    shard_files: tuple[Path, ...]
    config: dict[str, Any]
    quantization_config: dict[str, Any]
    int4_sym_g128_layers: tuple[Int4SymG128LayerMeta, ...]
    fp8_block128_layers: tuple[Fp8Block128LayerMeta, ...]
    bf16_tensors: tuple[LoadedTensorMeta, ...]
    other_tensors: tuple[LoadedTensorMeta, ...]
    total_tensor_count: int
    total_payload_bytes: int


@dataclass(frozen=True, slots=True)
class PackedInt4SymG128:
    """Canonical Apple10 Metal 4 signed-NAX symmetric INT4 g128 tensor with native BF16 scales.

    Supports both 2D dense ``[N, K]`` (``num_experts=None``) and 3D MoE ``[E, N, K]``
    (``num_experts=E``):
    - ``packed_signed``: ``uint8[..., S_elems // 2]``, low-nibble even col, 4-bit two's
      complement ``q_s = q ^ 0x8 in [-8..7]``, zero-padded in ``[K..S_elems)``.
    - ``scales_bf16``: ``uint16[..., S_elems // group_size]``, raw IEEE-754 BF16 bits
      (never downcast to FP16), zero-padded in ``[K // group_size .. S_elems // group_size)``.
    """

    packed_signed: np.ndarray  # uint8 [N, S_elems // 2] or [E, N, S_elems // 2]
    scales_bf16: np.ndarray  # uint16 [N, S_elems // G] or [E, N, S_elems // G] (raw BF16 bits)
    n_rows: int
    k_logical: int
    s_elems: int
    group_size: int = INT4_SYM_G128_GROUP_SIZE
    num_experts: int | None = None

    @property
    def num_groups(self) -> int:
        """Logical number of quantization groups along ``K`` (``K // group_size``)."""
        return self.k_logical // self.group_size

    @property
    def scale_stride(self) -> int:
        """Padded scale row stride in BF16 elements (``S_elems // group_size``)."""
        return self.s_elems // self.group_size

    def dequantize_fp64(self) -> np.ndarray:
        """Exact 0-ULP FP64 dequantization: ``q_s * bf16_to_fp64(scales_bf16)``."""
        return dequantize_int4_sym_g128_fp64(self)


@dataclass(frozen=True, slots=True)
class QuantParityMetrics:
    """Numerical parity diagnostics comparing an approximate matrix against a reference."""

    sqnr_db: float
    cosine_similarity: float
    max_abs_error: float
    rmse: float


@dataclass(frozen=True, slots=True)
class Fp8Block128ToW8A8Result:
    """Result of converting a companion FP8 block-128 weight into Long-K ``W8A8`` INT8."""

    packed: PackedW8A8
    metrics: QuantParityMetrics


# ---------------------------------------------------------------------------
# Config & format detection helpers
# ---------------------------------------------------------------------------


def _extract_quantization_config(config: Mapping[str, Any]) -> dict[str, Any]:
    qcfg = config.get("quantization_config")
    if isinstance(qcfg, Mapping):
        return dict(qcfg)
    text_cfg = config.get("text_config")
    if isinstance(text_cfg, Mapping):
        nested = text_cfg.get("quantization_config")
        if isinstance(nested, Mapping):
            return dict(nested)
    return {}


def _config_has_compressed_tensors_int4(qcfg: Mapping[str, Any]) -> bool:
    method = str(qcfg.get("quant_method", "")).strip().lower()
    if method != COMPRESSED_TENSORS_QUANT_METHOD:
        return False

    groups = qcfg.get("config_groups")
    if isinstance(groups, Mapping):
        for grp in groups.values():
            if not isinstance(grp, Mapping):
                continue
            wcfg = grp.get("weights")
            if not isinstance(wcfg, Mapping):
                continue
            w_type = str(wcfg.get("type", "")).strip().lower()
            num_bits = wcfg.get("num_bits")
            sym = wcfg.get("symmetric", True)
            gs = wcfg.get("group_size")
            if (
                w_type == "int"
                and num_bits == 4
                and bool(sym) is True
                and (gs is None or gs == INT4_SYM_G128_GROUP_SIZE)
            ):
                return True

    fmt = str(qcfg.get("format", "")).strip().lower()
    if fmt == "pack-quantized" and "nvfp4" not in fmt:
        return True
    return False


def _config_expected_int4_group_size(qcfg: Mapping[str, Any]) -> int:
    groups = qcfg.get("config_groups")
    if isinstance(groups, Mapping):
        for grp in groups.values():
            if not isinstance(grp, Mapping):
                continue
            wcfg = grp.get("weights")
            if (
                isinstance(wcfg, Mapping)
                and str(wcfg.get("type", "")).strip().lower() == "int"
                and wcfg.get("num_bits") == 4
            ):
                gs = wcfg.get("group_size")
                if isinstance(gs, int) and not isinstance(gs, bool) and gs > 0:
                    return gs
    return INT4_SYM_G128_GROUP_SIZE


def _config_expected_fp8_block_size(qcfg: Mapping[str, Any]) -> int:
    groups = qcfg.get("config_groups")
    if isinstance(groups, Mapping):
        for grp in groups.values():
            if not isinstance(grp, Mapping):
                continue
            wcfg = grp.get("weights")
            if (
                isinstance(wcfg, Mapping)
                and str(wcfg.get("type", "")).strip().lower() == "float"
                and wcfg.get("num_bits") == 8
            ):
                bs = wcfg.get("block_structure")
                if (
                    isinstance(bs, list)
                    and len(bs) == 2
                    and isinstance(bs[0], int)
                    and isinstance(bs[1], int)
                    and bs[0] == bs[1]
                    and bs[0] > 0
                ):
                    return int(bs[0])
                gs = wcfg.get("group_size")
                if isinstance(gs, int) and not isinstance(gs, bool) and gs > 0:
                    return gs
    return FP8_BLOCK128_SIZE


def is_compressed_tensors_int4_checkpoint(
    config: Mapping[str, Any],
    tensor_names: Iterable[str],
    tensor_metas: Mapping[str, LoadedTensorMeta] | None = None,
) -> bool:
    """Return ``True`` if config or header metadata identifies ``compressed-tensors`` INT4 g128."""
    qcfg = _extract_quantization_config(config)
    names = tuple(tensor_names)
    name_set = set(names)

    # Check explicit tensor header signature (*_packed I32 + *_scale BF16) when metas available.
    has_i32_bf16_pair = False
    if tensor_metas is not None:
        for name in names:
            if not name.endswith("_packed"):
                continue
            stem = name[: -len("_packed")]
            scale_name = f"{stem}_scale"
            if scale_name not in tensor_metas:
                continue
            p_meta = tensor_metas[name]
            s_meta = tensor_metas[scale_name]
            if (
                p_meta.dtype == "I32"
                and s_meta.dtype == "BF16"
                and len(p_meta.shape) in (2, 3)
                and len(s_meta.shape) == len(p_meta.shape)
                and f"{stem}_offset" not in name_set
                and f"{stem}_min" not in name_set
            ):
                has_i32_bf16_pair = True
                break

    if _config_has_compressed_tensors_int4(qcfg):
        if tensor_metas is None:
            return any(
                n.endswith("_packed") and f"{n[:-len('_packed')]}_scale" in name_set
                for n in names
            )
        return has_i32_bf16_pair

    return has_i32_bf16_pair


# ---------------------------------------------------------------------------
# 1. Header-only directory scanner (zero payload materialization)
# ---------------------------------------------------------------------------


def _div_ceil(num: int, den: int) -> int:
    return (num + den - 1) // den


def scan_compressed_tensors_int4_directory(
    snapshot_dir: str | Path,
    *,
    max_header_bytes: int = SAFETENSORS_STANDARD_HEADER_CAP_BYTES,
) -> CompressedTensorsInt4Inventory:
    """Scan a safetensors checkpoint directory strictly from headers (zero payload loads).

    Identifies and validates:
    1. Symmetric INT4 g128 layers: ``*_packed`` (``I32``, 2D ``[N, K/8]`` or 3D MoE
       ``[E, N, K/8]``) paired with ``*_scale`` (``BF16``, ``[..., K/128]``).
    2. Companion block-128 FP8 layers: ``*.weight`` (``F8_E4M3``, 2D ``[N, K]`` or 3D
       ``[E, N, K]``) paired with ``*.weight_scale`` (or ``*.weight_scale_inv``)
       (``BF16``/``F32``, ``[..., ceil(N/128), ceil(K/128)]``).
    3. Remaining BF16 and other unquantized tensors.
    """
    root = Path(snapshot_dir)
    if not root.exists():
        raise FileNotFoundError(f"Snapshot path does not exist: {root}")

    with HFSafetensorsLoader(root, max_header_bytes=max_header_bytes) as loader:
        metas = tuple(loader.iter_tensor_meta())
        shard_files = loader.shard_files
        config = dict(loader.config)
        total_payload_bytes = loader.total_payload_bytes()

    qcfg = _extract_quantization_config(config)
    method = str(qcfg.get("quant_method", "")).strip().lower()
    if qcfg and method and method != COMPRESSED_TENSORS_QUANT_METHOD:
        raise CheckpointContractError(
            f"{root}: expected quant_method={COMPRESSED_TENSORS_QUANT_METHOD!r}, got {method!r}"
        )

    expected_gs = _config_expected_int4_group_size(qcfg)
    if expected_gs != INT4_SYM_G128_GROUP_SIZE:
        raise CheckpointContractError(
            f"{root}: compressed-tensors symmetric INT4 loader requires "
            f"group_size={INT4_SYM_G128_GROUP_SIZE}, got {expected_gs}"
        )
    expected_fp8_bs = _config_expected_fp8_block_size(qcfg)

    by_name: dict[str, LoadedTensorMeta] = {m.name: m for m in metas}
    consumed: set[str] = set()

    int4_layers: list[Int4SymG128LayerMeta] = []
    fp8_layers: list[Fp8Block128LayerMeta] = []

    # 1. Discover *_packed (I32) + *_scale (BF16) pairs (2D and 3D MoE)
    for name in sorted(by_name.keys()):
        if not name.endswith("_packed"):
            continue
        stem = name[: -len("_packed")]
        p_meta = by_name[name]
        if p_meta.dtype != "I32":
            raise CheckpointContractError(
                f"compressed-tensors INT4 layer {stem!r}: {name!r} must have dtype I32, "
                f"got {p_meta.dtype}{list(p_meta.shape)}"
            )
        if len(p_meta.shape) not in (2, 3):
            raise CheckpointContractError(
                f"compressed-tensors INT4 layer {stem!r}: {name!r} must be 2D [N, K/8] or "
                f"3D [E, N, K/8], got shape {p_meta.shape}"
            )

        scale_name = f"{stem}_scale"
        if scale_name not in by_name:
            raise CheckpointContractError(
                f"compressed-tensors INT4 layer {stem!r}: missing companion scale tensor {scale_name!r}"
            )
        s_meta = by_name[scale_name]
        if s_meta.dtype != "BF16":
            raise CheckpointContractError(
                f"compressed-tensors INT4 layer {stem!r}: scale tensor {scale_name!r} must be "
                f"native BF16 (never FP16), got {s_meta.dtype}"
            )

        zp_name = f"{stem}_zero_point"
        if zp_name in by_name:
            raise CheckpointContractError(
                f"compressed-tensors INT4 layer {stem!r}: unexpected asymmetric zero-point tensor "
                f"{zp_name!r}; symmetric INT4 g128 requires implicit zp=8 without zero-point tensor"
            )

        num_experts: int | None = int(p_meta.shape[0]) if len(p_meta.shape) == 3 else None
        n_rows = int(p_meta.shape[-2])
        packed_cols = int(p_meta.shape[-1])
        k_cols = packed_cols * 8

        if n_rows <= 0 or k_cols <= 0:
            raise CheckpointContractError(
                f"compressed-tensors INT4 layer {stem!r}: invalid logical dimensions "
                f"N={n_rows}, K={k_cols}"
            )
        if k_cols % INT4_SYM_G128_GROUP_SIZE != 0:
            raise CheckpointContractError(
                f"compressed-tensors INT4 layer {stem!r}: K={k_cols} must be divisible by "
                f"group_size={INT4_SYM_G128_GROUP_SIZE}"
            )

        expected_scale_shape = (*p_meta.shape[:-1], k_cols // INT4_SYM_G128_GROUP_SIZE)
        if s_meta.shape != expected_scale_shape:
            raise CheckpointContractError(
                f"compressed-tensors INT4 layer {stem!r}: scale shape {s_meta.shape} != "
                f"expected {expected_scale_shape}"
            )

        shape_name: str | None = None
        payload = p_meta.nbytes + s_meta.nbytes
        cand_shape = f"{stem}_shape"
        if cand_shape in by_name:
            shape_name = cand_shape
            payload += by_name[cand_shape].nbytes
            consumed.add(cand_shape)

        int4_layers.append(
            Int4SymG128LayerMeta(
                prefix=stem,
                packed_name=name,
                scale_name=scale_name,
                out_features=n_rows,
                in_features=k_cols,
                group_size=INT4_SYM_G128_GROUP_SIZE,
                payload_bytes=payload,
                num_experts=num_experts,
                shape_name=shape_name,
            )
        )
        consumed.update((name, scale_name))

    # 2. Discover companion block-128 FP8 (F8_E4M3 + BF16/F32 weight_scale) layers
    for name in sorted(by_name.keys()):
        if name in consumed:
            continue
        w_meta = by_name[name]
        if w_meta.dtype != "F8_E4M3":
            continue
        if len(w_meta.shape) not in (2, 3):
            raise CheckpointContractError(
                f"Companion FP8 tensor {name!r} must be 2D [N, K] or 3D [E, N, K], "
                f"got shape {w_meta.shape}"
            )

        prefix = name[: -len(".weight")] if name.endswith(".weight") else name
        scale_candidates = (
            f"{name}_scale",
            f"{name}_scale_inv",
            f"{prefix}.weight_scale",
            f"{prefix}.weight_scale_inv",
            f"{prefix}_scale",
        )
        scale_name: str | None = None
        for cand in scale_candidates:
            if cand in by_name and cand not in consumed:
                scale_name = cand
                break
        if scale_name is None:
            raise CheckpointContractError(
                f"Companion FP8 tensor {name!r} is missing its block-{expected_fp8_bs} scale tensor"
            )

        s_meta = by_name[scale_name]
        if s_meta.dtype not in ("BF16", "F32"):
            raise CheckpointContractError(
                f"Companion FP8 layer {prefix!r}: scale tensor {scale_name!r} must be BF16 or F32, "
                f"got {s_meta.dtype}"
            )

        num_experts = int(w_meta.shape[0]) if len(w_meta.shape) == 3 else None
        n_rows = int(w_meta.shape[-2])
        k_cols = int(w_meta.shape[-1])
        expected_fp8_scale_shape = (
            *w_meta.shape[:-2],
            _div_ceil(n_rows, expected_fp8_bs),
            _div_ceil(k_cols, expected_fp8_bs),
        )
        if s_meta.shape != expected_fp8_scale_shape:
            raise CheckpointContractError(
                f"Companion FP8 layer {prefix!r}: scale shape {s_meta.shape} != "
                f"expected block-{expected_fp8_bs} shape {expected_fp8_scale_shape}"
            )

        fp8_layers.append(
            Fp8Block128LayerMeta(
                prefix=prefix,
                weight_name=name,
                scale_name=scale_name,
                out_features=n_rows,
                in_features=k_cols,
                block_size=expected_fp8_bs,
                scale_dtype=s_meta.dtype,
                payload_bytes=w_meta.nbytes + s_meta.nbytes,
                num_experts=num_experts,
            )
        )
        consumed.update((name, scale_name))

    # 3. Remaining unquantized tensors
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

    return CompressedTensorsInt4Inventory(
        root=root,
        shard_files=shard_files,
        config=config,
        quantization_config=qcfg,
        int4_sym_g128_layers=tuple(int4_layers),
        fp8_block128_layers=tuple(fp8_layers),
        bf16_tensors=tuple(bf16_tensors),
        other_tensors=tuple(other_tensors),
        total_tensor_count=len(metas),
        total_payload_bytes=total_payload_bytes,
    )


# ---------------------------------------------------------------------------
# 2. Zero-copy I32 nibble repack, Apple10 signed NAX flip & 0-ULP FP64 dequant
# ---------------------------------------------------------------------------


def view_i32_packed_as_u4_bytes(packed_i32: np.ndarray) -> np.ndarray:
    """Zero-copy little-endian ``I32 [..., K/8]`` -> ``uint8 [..., K/2]`` even-low nibble view.

    In ``compressed-tensors`` ``pack-quantized`` layout, 8 unsigned 4-bit nibbles
    ``q[0..7] in [0..15]`` are stored in one little-endian 32-bit word as
    ``sum_{j=0..7} (q[j] << (4*j))``. On little-endian hosts this byte representation is
    identical to ``pack_nibbles_even_low``: ``byte[i] = q[2i] | (q[2i+1] << 4)``.

    When ``packed_i32`` is already C-contiguous little-endian ``int32``/``uint32``, the
    returned array shares memory zero-copy (``np.shares_memory(out, packed_i32) is True``).
    """
    arr = np.asarray(packed_i32)
    if arr.ndim not in (2, 3):
        raise ValueError(
            f"view_i32_packed_as_u4_bytes expects 2D [N, K/8] or 3D [E, N, K/8] array, "
            f"got shape {arr.shape}"
        )
    if arr.dtype not in (np.dtype("<i4"), np.dtype(">i4"), np.dtype("<u4"), np.dtype(">u4")):
        raise ValueError(
            f"view_i32_packed_as_u4_bytes expects int32/uint32 array, got dtype {arr.dtype}"
        )
    if any(d <= 0 for d in arr.shape):
        raise ValueError(
            f"view_i32_packed_as_u4_bytes expects positive dimensions, got shape {arr.shape}"
        )

    le_arr = arr
    if not (le_arr.flags["C_CONTIGUOUS"] and le_arr.dtype in (np.dtype("<i4"), np.dtype("<u4"))):
        le_arr = np.ascontiguousarray(le_arr, dtype=np.dtype("<i4"))
    return le_arr.view(np.uint8).reshape(*le_arr.shape[:-1], le_arr.shape[-1] * 4)


def pack_u4_nibbles_to_i32(nibbles_u4: np.ndarray) -> np.ndarray:
    """Pack unsigned 4-bit nibbles ``[..., K]`` (``0..15``, ``K % 8 == 0``) into little-endian ``int32``."""
    nib = np.asarray(nibbles_u4, dtype=np.uint8)
    if nib.ndim not in (2, 3):
        raise ValueError(
            f"pack_u4_nibbles_to_i32 expects 2D [N, K] or 3D [E, N, K] array, got {nib.shape}"
        )
    if nib.shape[-1] <= 0 or (nib.shape[-1] % 8) != 0:
        raise ValueError(
            f"pack_u4_nibbles_to_i32 requires K ({nib.shape[-1]}) to be a positive multiple of 8"
        )
    if np.any(nib > 15):
        raise ValueError("pack_u4_nibbles_to_i32 requires nibble values strictly in [0, 15]")
    packed_u8 = np.ascontiguousarray(pack_nibbles_even_low(nib), dtype=np.uint8)
    return packed_u8.view(np.dtype("<i4")).reshape(*nib.shape[:-1], nib.shape[-1] // 8)


def _validate_bf16_u16_scales(scales_bf16: np.ndarray, fn_name: str) -> np.ndarray:
    s = np.asarray(scales_bf16)
    if s.dtype != np.uint16:
        raise ValueError(
            f"{fn_name} requires raw uint16 IEEE-754 BF16 scales (never float16), got dtype {s.dtype}"
        )
    # Reject NaN/Inf BF16 bit patterns (biased exponent == 255 -> 0x7F80).
    if np.any((s & np.uint16(0x7F80)) == np.uint16(0x7F80)):
        raise ValueError(f"{fn_name} encountered non-finite (NaN/Inf) BF16 scale values")
    return np.ascontiguousarray(s, dtype=np.uint16)


def repack_int4_sym_g128(
    packed_i32: np.ndarray,
    scales_bf16: np.ndarray,
    *,
    group_size: int = INT4_SYM_G128_GROUP_SIZE,
) -> PackedInt4SymG128:
    """Repack ``compressed-tensors`` ``I32`` symmetric INT4 g128 + native ``BF16`` scales for Apple10 NAX.

    - Views ``I32 [..., K/8]`` zero-copy as even-low ``uint8 [..., K/2]``.
    - Validates ``K % group_size == 0`` (``group_size=128``) and aligns
      ``S_elems = align_up(K, 256)`` (e.g. ``K=1536`` -> 0 padding; ``K=1408`` -> 128 padded cols).
    - Flips every nibble's MSB (``^ 0x88``) to two's-complement signed ``q_s = q - 8 in [-8..7]``.
    - Zero-pads nibble tail ``[K // 2 .. S_elems // 2)`` (``q_s = 0``) and BF16 scale tail
      ``[K // 128 .. S_elems // 128)`` (``0x0000`` = ``0.0``).
    - Preserves ``scales_bf16`` strictly as raw ``uint16`` BF16 bits (zero FP16 downcasting).
    """
    if group_size != INT4_SYM_G128_GROUP_SIZE:
        raise ValueError(
            f"repack_int4_sym_g128 requires group_size={INT4_SYM_G128_GROUP_SIZE}, got {group_size}"
        )

    packed_u8_view = view_i32_packed_as_u4_bytes(packed_i32)
    s_bf16 = _validate_bf16_u16_scales(scales_bf16, "repack_int4_sym_g128")

    lead = packed_u8_view.shape[:-1]
    num_experts: int | None = int(lead[0]) if len(lead) == 2 else None
    n_rows = int(lead[-1])
    k_logical = int(packed_u8_view.shape[-1]) * 2

    if k_logical % group_size != 0:
        raise ValueError(
            f"repack_int4_sym_g128 requires K={k_logical} divisible by group_size={group_size}"
        )
    num_groups = k_logical // group_size
    expected_scale_shape = (*lead, num_groups)
    if s_bf16.shape != expected_scale_shape:
        raise ValueError(
            f"repack_int4_sym_g128: scales_bf16 shape {s_bf16.shape} != expected {expected_scale_shape}"
        )

    s_elems = align_up(k_logical, METAL4_INT4_K_ALIGN)
    scale_stride = s_elems // group_size

    if s_elems == k_logical:
        packed_signed = np.bitwise_xor(packed_u8_view, np.uint8(0x88)).astype(np.uint8)
        scales_out = s_bf16.copy()
    else:
        packed_signed = np.zeros((*lead, s_elems // 2), dtype=np.uint8)
        np.bitwise_xor(packed_u8_view, np.uint8(0x88), out=packed_signed[..., : k_logical // 2])
        scales_out = np.zeros((*lead, scale_stride), dtype=np.uint16)
        scales_out[..., :num_groups] = s_bf16

    return PackedInt4SymG128(
        packed_signed=np.ascontiguousarray(packed_signed, dtype=np.uint8),
        scales_bf16=np.ascontiguousarray(scales_out, dtype=np.uint16),
        n_rows=n_rows,
        k_logical=k_logical,
        s_elems=s_elems,
        group_size=group_size,
        num_experts=num_experts,
    )


def dequantize_int4_sym_g128_i32_fp64(
    packed_i32: np.ndarray,
    scales_bf16: np.ndarray,
    *,
    group_size: int = INT4_SYM_G128_GROUP_SIZE,
) -> np.ndarray:
    """Direct 0-ULP FP64 reference dequantizer from raw ``I32`` + ``uint16`` BF16 scales.

    Computes ``(q - 8) * bf16_to_fp64(scales_bf16)`` directly from unsigned 4-bit nibbles
    ``q in [0..15]`` extracted from little-endian ``I32`` words.
    """
    packed_u8 = view_i32_packed_as_u4_bytes(packed_i32)
    s_bf16 = _validate_bf16_u16_scales(scales_bf16, "dequantize_int4_sym_g128_i32_fp64")

    lead = packed_u8.shape[:-1]
    k_logical = int(packed_u8.shape[-1]) * 2
    if k_logical % group_size != 0:
        raise ValueError(
            f"dequantize_int4_sym_g128_i32_fp64 requires K={k_logical} divisible by {group_size}"
        )
    num_groups = k_logical // group_size
    if s_bf16.shape != (*lead, num_groups):
        raise ValueError(
            f"dequantize_int4_sym_g128_i32_fp64: scales_bf16 shape {s_bf16.shape} != "
            f"expected {(*lead, num_groups)}"
        )

    q_u4 = unpack_nibbles_even_low(packed_u8).reshape(*lead, num_groups, group_size)
    q_s = q_u4.astype(np.int16) - np.int16(INT4_SYM_G128_ZERO_POINT)
    s_fp64 = bf16_u16_to_f32(s_bf16).astype(np.float64)
    out = q_s.astype(np.float64) * s_fp64[..., None]
    return np.ascontiguousarray(out.reshape(*lead, k_logical), dtype=np.float64)


def dequantize_int4_sym_g128_fp64(
    packed: PackedInt4SymG128 | np.ndarray,
    scales_bf16: np.ndarray | None = None,
    *,
    k_logical: int | None = None,
    group_size: int = INT4_SYM_G128_GROUP_SIZE,
) -> np.ndarray:
    """Exact 0-ULP FP64 dequantizer for signed-NAX ``PackedInt4SymG128`` (or raw arrays).

    Validates stride alignment, zero-padded nibble & BF16 scale tails, and exact native
    BF16 -> FP32 -> FP64 conversion without any FP16 intermediate.
    """
    if isinstance(packed, PackedInt4SymG128):
        p = np.asarray(packed.packed_signed, dtype=np.uint8)
        s = _validate_bf16_u16_scales(packed.scales_bf16, "dequantize_int4_sym_g128_fp64")
        k_dim = packed.k_logical
        s_elems = packed.s_elems
        gs = packed.group_size
        expected_lead = (
            (packed.num_experts, packed.n_rows)
            if packed.num_experts is not None
            else (packed.n_rows,)
        )
        if s_elems != align_up(k_dim, METAL4_INT4_K_ALIGN):
            raise ValueError(
                f"PackedInt4SymG128 s_elems ({s_elems}) != align_up(K={k_dim}, {METAL4_INT4_K_ALIGN})"
            )
        if p.shape != (*expected_lead, s_elems // 2):
            raise ValueError(
                f"PackedInt4SymG128 packed_signed shape {p.shape} != {(*expected_lead, s_elems // 2)}"
            )
        if s.shape != (*expected_lead, s_elems // gs):
            raise ValueError(
                f"PackedInt4SymG128 scales_bf16 shape {s.shape} != {(*expected_lead, s_elems // gs)}"
            )
    else:
        if scales_bf16 is None:
            raise ValueError(
                "dequantize_int4_sym_g128_fp64 requires scales_bf16 when passed raw packed_signed"
            )
        p = np.asarray(packed, dtype=np.uint8)
        s = _validate_bf16_u16_scales(scales_bf16, "dequantize_int4_sym_g128_fp64")
        if p.ndim not in (2, 3):
            raise ValueError(
                f"dequantize_int4_sym_g128_fp64 expects 2D or 3D packed_signed, got {p.shape}"
            )
        gs = group_size
        s_elems = int(p.shape[-1]) * 2
        k_dim = s_elems if k_logical is None else int(k_logical)
        expected_lead = p.shape[:-1]
        if k_dim <= 0 or k_dim > s_elems or (k_dim % gs) != 0:
            raise ValueError(
                f"Invalid k_logical={k_dim} for s_elems={s_elems}, group_size={gs}"
            )
        if s.shape != (*expected_lead, s_elems // gs):
            raise ValueError(
                f"scales_bf16 shape {s.shape} != expected {(*expected_lead, s_elems // gs)}"
            )

    if k_dim % gs != 0:
        raise ValueError(f"k_logical ({k_dim}) must be divisible by group_size ({gs})")
    num_groups = k_dim // gs

    if s_elems > k_dim:
        if np.any(p[..., k_dim // 2 :] != 0):
            raise ValueError(
                "Non-zero padding nibbles found in PackedInt4SymG128 tail [K..S_elems)"
            )
        if np.any(s[..., num_groups:] != 0):
            raise ValueError(
                "Non-zero padding BF16 scales found in PackedInt4SymG128 tail [K//G..S_elems//G)"
            )

    q_s = unpack_signed_nibbles_even_low(p[..., : k_dim // 2]).reshape(
        *expected_lead, num_groups, gs
    )
    s_fp64 = bf16_u16_to_f32(s[..., :num_groups]).astype(np.float64)
    out = q_s.astype(np.float64) * s_fp64[..., None]
    return np.ascontiguousarray(out.reshape(*expected_lead, k_dim), dtype=np.float64)


# ---------------------------------------------------------------------------
# 3. Companion FP8 block-128 -> Long-K W8A8 INT8 converter & parity metrics
# ---------------------------------------------------------------------------


def _scale_array_to_fp64(weight_scale: np.ndarray, fn_name: str) -> np.ndarray:
    s = np.asarray(weight_scale)
    if s.dtype == np.uint16:
        if np.any((s & np.uint16(0x7F80)) == np.uint16(0x7F80)):
            raise ValueError(f"{fn_name} encountered non-finite BF16 scale values")
        return bf16_u16_to_f32(s).astype(np.float64)
    if np.issubdtype(s.dtype, np.floating):
        arr = s.astype(np.float64)
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"{fn_name} encountered non-finite floating scale values")
        return arr
    raise ValueError(
        f"{fn_name} expects uint16 (raw BF16) or floating scale array, got dtype {s.dtype}"
    )


def dequantize_fp8_block128_fp64(
    weight_f8: np.ndarray,
    weight_scale: np.ndarray,
    *,
    block_size: int = FP8_BLOCK128_SIZE,
) -> np.ndarray:
    """Exact pure-NumPy FP64 dequantizer for block-128 ``F8_E4M3`` weights + ``BF16``/``FP32`` scales.

    Supports 2D ``[N, K]`` (scale ``[ceil(N/B), ceil(K/B)]``) and 3D ``[E, N, K]``
    (scale ``[E, ceil(N/B), ceil(K/B)]``).
    """
    if block_size <= 0:
        raise ValueError(f"block_size must be positive, got {block_size}")
    w_u8 = np.asarray(weight_f8)
    if w_u8.dtype != np.uint8:
        raise ValueError(
            f"dequantize_fp8_block128_fp64 expects uint8 F8_E4M3 bytes, got dtype {w_u8.dtype}"
        )
    if w_u8.ndim not in (2, 3) or any(d <= 0 for d in w_u8.shape):
        raise ValueError(
            f"dequantize_fp8_block128_fp64 expects non-empty 2D or 3D array, got shape {w_u8.shape}"
        )

    s_fp64 = _scale_array_to_fp64(weight_scale, "dequantize_fp8_block128_fp64")
    n_rows = int(w_u8.shape[-2])
    k_cols = int(w_u8.shape[-1])
    expected_scale_shape = (
        *w_u8.shape[:-2],
        _div_ceil(n_rows, block_size),
        _div_ceil(k_cols, block_size),
    )
    if s_fp64.shape != expected_scale_shape:
        raise ValueError(
            f"dequantize_fp8_block128_fp64: scale shape {s_fp64.shape} != "
            f"expected {expected_scale_shape}"
        )

    w_fp64 = e4m3_to_fp64(w_u8)
    if not np.all(np.isfinite(w_fp64)):
        raise ValueError("dequantize_fp8_block128_fp64 encountered FP8 E4M3 NaN byte (0x7F/0xFF)")

    scale_expanded = np.repeat(
        np.repeat(s_fp64, block_size, axis=-2), block_size, axis=-1
    )[..., :n_rows, :k_cols]
    return np.ascontiguousarray(w_fp64 * scale_expanded, dtype=np.float64)


def measure_quant_parity(reference: np.ndarray, approx: np.ndarray) -> QuantParityMetrics:
    """Compute exact FP64 SQNR (dB), cosine similarity, max abs error, and RMSE."""
    ref = np.asarray(reference, dtype=np.float64).ravel()
    est = np.asarray(approx, dtype=np.float64).ravel()
    if ref.shape != est.shape or ref.size == 0:
        raise ValueError(
            f"measure_quant_parity requires non-empty matching shapes, got {ref.shape} vs {est.shape}"
        )
    err = ref - est
    sig_power = float(np.dot(ref, ref))
    est_power = float(np.dot(est, est))
    err_power = float(np.dot(err, err))

    if err_power == 0.0:
        sqnr_db = float("inf")
    elif sig_power == 0.0:
        sqnr_db = float("-inf")
    else:
        sqnr_db = 10.0 * math.log10(sig_power / err_power)

    if sig_power == 0.0 and est_power == 0.0:
        cosine = 1.0
    elif sig_power == 0.0 or est_power == 0.0:
        cosine = 0.0
    else:
        cosine = float(np.dot(ref, est) / (math.sqrt(sig_power) * math.sqrt(est_power)))

    max_abs = float(np.max(np.abs(err)))
    rmse = float(math.sqrt(err_power / ref.size))
    return QuantParityMetrics(
        sqnr_db=sqnr_db,
        cosine_similarity=cosine,
        max_abs_error=max_abs,
        rmse=rmse,
    )


def convert_fp8_block128_to_w8a8_int8(
    weight_f8: np.ndarray,
    weight_scale: np.ndarray,
    *,
    block_size: int = FP8_BLOCK128_SIZE,
) -> Fp8Block128ToW8A8Result:
    """Convert 2D block-128 ``F8_E4M3`` + ``BF16``/``FP32`` scale to Long-K ``W8A8`` symmetric INT8.

    Decodes exact ``F8_E4M3`` values in FP64, applies the ``[128, 128]`` block scales,
    packs to canonical Metal 4 ``PackedW8A8`` (``int8 [N, align_up(K, 128)]`` in
    ``[-127, 127]`` + per-row ``float32`` scales), and returns measured SQNR/cosine parity.
    """
    w_u8 = np.asarray(weight_f8)
    if w_u8.ndim != 2:
        raise ValueError(
            f"convert_fp8_block128_to_w8a8_int8 expects 2D [N, K] weight, got shape {w_u8.shape}"
        )
    w_fp64 = dequantize_fp8_block128_fp64(w_u8, weight_scale, block_size=block_size)
    packed = pack_w8a8_int8(w_fp64)
    w_int8_fp64 = dequantize_w8a8_int8(packed)
    metrics = measure_quant_parity(w_fp64, w_int8_fp64)
    return Fp8Block128ToW8A8Result(packed=packed, metrics=metrics)


# ---------------------------------------------------------------------------
# 4. Lazy context-manager loader
# ---------------------------------------------------------------------------


class CompressedTensorsInt4Loader:
    """Lazy pure-NumPy loader for ``compressed-tensors`` symmetric INT4 g128 + FP8 checkpoints."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        *,
        max_header_bytes: int = SAFETENSORS_STANDARD_HEADER_CAP_BYTES,
    ) -> None:
        self._inventory = scan_compressed_tensors_int4_directory(
            checkpoint_path, max_header_bytes=max_header_bytes
        )
        self._hf = HFSafetensorsLoader(checkpoint_path, max_header_bytes=max_header_bytes)
        self._int4_by_prefix: dict[str, Int4SymG128LayerMeta] = {
            layer.prefix: layer for layer in self._inventory.int4_sym_g128_layers
        }
        self._fp8_by_prefix: dict[str, Fp8Block128LayerMeta] = {
            layer.prefix: layer for layer in self._inventory.fp8_block128_layers
        }

    @property
    def inventory(self) -> CompressedTensorsInt4Inventory:
        return self._inventory

    @property
    def int4_layers(self) -> dict[str, Int4SymG128LayerMeta]:
        return dict(self._int4_by_prefix)

    @property
    def fp8_layers(self) -> dict[str, Fp8Block128LayerMeta]:
        return dict(self._fp8_by_prefix)

    def load_int4_sym_g128(self, prefix: str) -> PackedInt4SymG128:
        """Lazily load and losslessly repack one symmetric INT4 g128 layer with native BF16 scales."""
        if prefix not in self._int4_by_prefix:
            raise KeyError(f"Unknown compressed-tensors INT4 g128 layer prefix: {prefix!r}")
        meta = self._int4_by_prefix[prefix]
        packed_i32 = self._hf.get_tensor(meta.packed_name, as_float32=False)
        scales_bf16 = self._hf.get_tensor(meta.scale_name, as_float32=False)
        return repack_int4_sym_g128(packed_i32, scales_bf16, group_size=meta.group_size)

    def load_fp8_as_w8a8(self, prefix: str) -> Fp8Block128ToW8A8Result:
        """Lazily load one companion block-128 FP8 layer and convert to Long-K ``W8A8`` INT8."""
        if prefix not in self._fp8_by_prefix:
            raise KeyError(f"Unknown companion FP8 block-128 layer prefix: {prefix!r}")
        meta = self._fp8_by_prefix[prefix]
        weight_f8 = self._hf.get_tensor(meta.weight_name, as_float32=False)
        weight_scale = self._hf.get_tensor(meta.scale_name, as_float32=False)
        return convert_fp8_block128_to_w8a8_int8(
            weight_f8, weight_scale, block_size=meta.block_size
        )

    def close(self) -> None:
        self._hf.close()

    def __enter__(self) -> CompressedTensorsInt4Loader:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def open_compressed_tensors_int4(
    checkpoint_path: str | Path,
    *,
    max_header_bytes: int = SAFETENSORS_STANDARD_HEADER_CAP_BYTES,
) -> CompressedTensorsInt4Loader:
    """Open a ``compressed-tensors`` symmetric INT4 g128 checkpoint lazily."""
    return CompressedTensorsInt4Loader(checkpoint_path, max_header_bytes=max_header_bytes)


__all__ = [
    "COMPRESSED_TENSORS_QUANT_METHOD",
    "FP8_BLOCK128_SIZE",
    "INT4_SYM_G128_GROUP_SIZE",
    "INT4_SYM_G128_ZERO_POINT",
    "METAL4_INT4_K_ALIGN",
    "CompressedTensorsInt4Inventory",
    "CompressedTensorsInt4Loader",
    "Fp8Block128LayerMeta",
    "Fp8Block128ToW8A8Result",
    "Int4SymG128LayerMeta",
    "PackedInt4SymG128",
    "QuantParityMetrics",
    "convert_fp8_block128_to_w8a8_int8",
    "dequantize_fp8_block128_fp64",
    "dequantize_int4_sym_g128_fp64",
    "dequantize_int4_sym_g128_i32_fp64",
    "is_compressed_tensors_int4_checkpoint",
    "measure_quant_parity",
    "open_compressed_tensors_int4",
    "pack_u4_nibbles_to_i32",
    "repack_int4_sym_g128",
    "scan_compressed_tensors_int4_directory",
    "view_i32_packed_as_u4_bytes",
]
