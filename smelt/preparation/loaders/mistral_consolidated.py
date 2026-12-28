"""Generic consolidated safetensors + ``qscale_weight`` MXFP8 + Tekken v15 loader for ``smelt``.

Supports consolidated safetensors checkpoints storing ``params.json``, single
``consolidated.safetensors`` or sharded ``consolidated.safetensors.index.json`` +
``consolidated-*.safetensors``, optional ``tekken.json``, and BF16 + FP32 power-of-two
``qscale_weight`` MXFP8 weight pairs — using pure Python + NumPy with zero PyTorch
or ``tokenizers`` runtime dependencies.
"""

from __future__ import annotations

import base64
import json
import math
import mmap
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np

from smelt.preparation.loaders.nvfp4_modelopt import (
    FP8_E4M3_MAX,
    MXFP8_GROUP_SIZE,
    e4m3_to_fp64,
    quantize_fp8_e4m3,
)
from smelt.preparation.loaders.quant_pack import bf16_u16_to_f32, ue8m0_to_fp64
from smelt.preparation.loaders.safetensors_hf import (
    SAFETENSORS_STANDARD_HEADER_CAP_BYTES,
    LoadedTensorMeta,
    discover_auxiliary_files,
    validate_safetensors_header,
)
from smelt.preparation.persistent import CheckpointContractError

PARAMS_FILENAME: str = "params.json"
TEKKEN_FILENAME: str = "tekken.json"
CONSOLIDATED_SINGLE_FILENAME: str = "consolidated.safetensors"
CONSOLIDATED_INDEX_FILENAME: str = "consolidated.safetensors.index.json"

_SAFETENSORS_DTYPE_TO_NP: dict[str, np.dtype[Any]] = {
    "BOOL": np.dtype(np.bool_),
    "U8": np.dtype(np.uint8),
    "I8": np.dtype(np.int8),
    "F8_E4M3": np.dtype(np.uint8),
    "F8_E5M2": np.dtype(np.uint8),
    "BF16": np.dtype("<u2"),
    "F16": np.dtype("<f2"),
    "I16": np.dtype("<i2"),
    "U16": np.dtype("<u2"),
    "F32": np.dtype("<f4"),
    "I32": np.dtype("<i4"),
    "U32": np.dtype("<u4"),
    "F64": np.dtype("<f8"),
    "I64": np.dtype("<i8"),
    "U64": np.dtype("<u8"),
}

# Required Tekken v15 token IDs and their `special` flags in HF `added_tokens`.
# `[THINK]` (34) and `[/THINK]` (35) MUST have `special=False` so `decode(skip_special_tokens=True)`
# preserves reasoning delimiters while stripping control tokens.
TEKKEN_V15_REQUIRED_SPECIAL_TOKENS: dict[str, tuple[int, bool]] = {
    "<s>": (1, True),
    "</s>": (2, True),
    "[INST]": (3, True),
    "[/INST]": (4, True),
    "[TOOL_CALLS]": (9, True),
    "[IMG]": (10, True),
    "[IMG_BREAK]": (12, True),
    "[IMG_END]": (13, True),
    "[ARGS]": (32, True),
    "[CALL_ID]": (33, True),
    "[THINK]": (34, False),
    "[/THINK]": (35, False),
    "[MODEL_SETTINGS]": (36, True),
    "[/MODEL_SETTINGS]": (37, True),
}

_NON_CONTROL_DEFAULT_TOKENS: frozenset[str] = frozenset({"[THINK]", "[/THINK]"})


def _bytes_to_unicode() -> dict[int, str]:
    """Canonical GPT-2 invertible bijection from raw bytes 0..255 to Unicode code points."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    offset = 0
    for byte in range(256):
        if byte not in bs:
            bs.append(byte)
            cs.append(256 + offset)
            offset += 1
    return {byte: chr(code) for byte, code in zip(bs, cs, strict=True)}


_BYTE_ENCODER: dict[int, str] = _bytes_to_unicode()


def _encode_token_bytes(raw: bytes) -> str:
    return "".join(_BYTE_ENCODER[b] for b in raw)


def is_mistral_consolidated_checkpoint(root: str | Path) -> bool:
    """Return True when ``root`` is a consolidated checkpoint (``params.json`` + ``consolidated*.safetensors``)."""
    path = Path(root)
    if not path.exists():
        return False

    if path.is_file():
        parent = path.parent
        if not (parent / PARAMS_FILENAME).is_file():
            return False
        if path.name == CONSOLIDATED_INDEX_FILENAME:
            return True
        return path.name.startswith("consolidated") and path.suffix == ".safetensors"

    if not (path / PARAMS_FILENAME).is_file():
        return False
    if (path / CONSOLIDATED_INDEX_FILENAME).is_file():
        return True
    if (path / CONSOLIDATED_SINGLE_FILENAME).is_file():
        return True
    return any(path.glob("consolidated-*.safetensors"))


class MistralConsolidatedLoader:
    """Zero-copy header-only + lazy ``mmap`` reader for consolidated ``.safetensors`` checkpoints."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        *,
        max_header_bytes: int = SAFETENSORS_STANDARD_HEADER_CAP_BYTES,
    ) -> None:
        raw_path = Path(checkpoint_path)
        if not raw_path.exists():
            raise FileNotFoundError(f"Checkpoint path does not exist: {raw_path}")

        self._source_path = raw_path
        self.root: Path = raw_path.parent if raw_path.is_file() else raw_path
        self.max_header_bytes = max_header_bytes
        self._shard_files: list[Path] = []
        self._tensors: dict[str, LoadedTensorMeta] = {}
        self.metadata: dict[str, str] = {}
        self._mmaps: dict[Path, tuple[BinaryIO, mmap.mmap]] = {}
        self._closed: bool = False

        params_path = self.root / PARAMS_FILENAME
        if not params_path.is_file():
            raise CheckpointContractError(
                f"{self.root}: missing required {PARAMS_FILENAME} for consolidated checkpoint"
            )
        try:
            params_obj = json.loads(params_path.read_text(encoding="utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise CheckpointContractError(
                f"Malformed {PARAMS_FILENAME} at {params_path}: {exc}"
            ) from exc
        if not isinstance(params_obj, dict):
            raise CheckpointContractError(f"{params_path}: expected a JSON object")
        self.params: dict[str, Any] = params_obj

        aux: dict[str, Path] = discover_auxiliary_files(self.root)
        aux[PARAMS_FILENAME] = params_path
        tekken_candidate = self.root / TEKKEN_FILENAME
        self.tekken_path: Path | None = tekken_candidate if tekken_candidate.is_file() else None
        if self.tekken_path is not None:
            aux[TEKKEN_FILENAME] = self.tekken_path
        self.auxiliary_files: dict[str, Path] = aux

        self._index_shards()

    def _index_shards(self) -> None:
        expected_weight_map: dict[str, Path] | None = None
        declared_total_size: int | None = None

        index_path: Path | None = None
        if self._source_path.is_file():
            if self._source_path.name == CONSOLIDATED_INDEX_FILENAME:
                index_path = self._source_path
            else:
                self._shard_files = [self._source_path]
        else:
            candidate_index = self.root / CONSOLIDATED_INDEX_FILENAME
            if candidate_index.is_file():
                index_path = candidate_index
            else:
                single = self.root / CONSOLIDATED_SINGLE_FILENAME
                if single.is_file():
                    self._shard_files = [single]
                else:
                    self._shard_files = sorted(self.root.glob("consolidated-*.safetensors"))

        if index_path is not None:
            try:
                index_data = json.loads(index_path.read_text(encoding="utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise CheckpointContractError(
                    f"Malformed index file {index_path}: {exc}"
                ) from exc
            if not isinstance(index_data, dict) or not isinstance(
                index_data.get("weight_map"), dict
            ):
                raise CheckpointContractError(
                    f"{index_path}: expected JSON object with 'weight_map' mapping"
                )
            weight_map = index_data["weight_map"]
            if not weight_map:
                raise CheckpointContractError(f"{index_path}: empty weight_map")
            meta_section = index_data.get("metadata")
            if isinstance(meta_section, dict) and "total_size" in meta_section:
                raw_ts = meta_section["total_size"]
                if isinstance(raw_ts, int) and not isinstance(raw_ts, bool):
                    declared_total_size = raw_ts

            resolved_root = self.root.resolve()
            expected_weight_map = {}
            shard_set: dict[Path, None] = {}
            for tensor_name, shard_rel in weight_map.items():
                if not isinstance(tensor_name, str) or not isinstance(shard_rel, str):
                    raise CheckpointContractError(
                        f"{index_path}: invalid weight_map entry ({tensor_name!r}: {shard_rel!r})"
                    )
                shard_path = (self.root / shard_rel).resolve()
                try:
                    shard_path.relative_to(resolved_root)
                except ValueError as exc:
                    raise CheckpointContractError(
                        f"{index_path}: shard path {shard_rel!r} escapes checkpoint directory"
                    ) from exc
                if not shard_path.is_file():
                    raise FileNotFoundError(
                        f"Missing shard referenced by {index_path}: {shard_path}"
                    )
                expected_weight_map[tensor_name] = shard_path
                shard_set[shard_path] = None
            self._shard_files = sorted(shard_set.keys())

        if not self._shard_files:
            raise CheckpointContractError(
                f"No consolidated .safetensors files found under {self.root}"
            )

        for shard in self._shard_files:
            shard_tensors, shard_meta = validate_safetensors_header(
                shard, max_header_bytes=self.max_header_bytes
            )
            self.metadata.update(shard_meta)
            resolved_shard = shard.resolve()
            for name, meta in shard_tensors.items():
                if expected_weight_map is not None:
                    expected_shard = expected_weight_map.get(name)
                    if expected_shard is None:
                        raise CheckpointContractError(
                            f"{index_path}: shard {shard.name} contains unindexed tensor "
                            f"{name!r} not listed in weight_map"
                        )
                    if expected_shard != resolved_shard:
                        # Shadowed copy: the index selects a different shard for this tensor.
                        continue
                if name in self._tensors:
                    raise CheckpointContractError(
                        f"Duplicate tensor {name!r} found across shards "
                        f"({self._tensors[name].file_path} and {shard})"
                    )
                self._tensors[name] = meta

        if expected_weight_map is not None:
            for tensor_name, expected_shard in expected_weight_map.items():
                if tensor_name not in self._tensors:
                    raise CheckpointContractError(
                        f"Index references tensor {tensor_name!r} in {expected_shard.name}, "
                        f"but it is missing from the shard header"
                    )
                if self._tensors[tensor_name].file_path.resolve() != expected_shard:
                    raise CheckpointContractError(
                        f"Index maps tensor {tensor_name!r} to {expected_shard.name}, "
                        f"but it was found in {self._tensors[tensor_name].file_path.name}"
                    )
            if declared_total_size is not None and declared_total_size < self.total_payload_bytes():
                raise CheckpointContractError(
                    f"{index_path}: declared total_size {declared_total_size} is smaller than "
                    f"selected payload bytes {self.total_payload_bytes()}"
                )

    def _get_mmap(self, shard_path: Path) -> mmap.mmap:
        if self._closed:
            raise RuntimeError("MistralConsolidatedLoader is closed")
        entry = self._mmaps.get(shard_path)
        if entry is None:
            f = shard_path.open("rb")
            try:
                mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            except Exception:
                f.close()
                raise
            self._mmaps[shard_path] = (f, mm)
            return mm
        return entry[1]

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for f, mm in self._mmaps.values():
            try:
                mm.close()
            finally:
                f.close()
        self._mmaps.clear()

    def __enter__(self) -> MistralConsolidatedLoader:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()

    @property
    def shard_files(self) -> tuple[Path, ...]:
        return tuple(self._shard_files)

    def tensor_names(self) -> tuple[str, ...]:
        return tuple(sorted(self._tensors.keys()))

    def has_tensor(self, name: str) -> bool:
        return name in self._tensors

    def tensor_meta(self, name: str) -> LoadedTensorMeta:
        if name not in self._tensors:
            raise KeyError(f"Tensor {name!r} not found in checkpoint {self.root}")
        return self._tensors[name]

    def iter_tensor_meta(self) -> Iterator[LoadedTensorMeta]:
        for name in self.tensor_names():
            yield self._tensors[name]

    def total_payload_bytes(self) -> int:
        return sum(meta.nbytes for meta in self._tensors.values())

    def read_tensor_bytes(self, name: str) -> bytes:
        """Lazily read exact raw bytes for one tensor from its mmapped shard."""
        meta = self.tensor_meta(name)
        if meta.nbytes == 0:
            return b""
        mm = self._get_mmap(meta.file_path)
        start = meta.byte_offset
        end = start + meta.nbytes
        return bytes(mm[start:end])

    def read_tensor_numpy(self, name: str, *, as_float32: bool = False) -> np.ndarray:
        """Lazily read one tensor into a contiguous NumPy array.

        For ``BF16`` tensors: returns raw ``uint16`` when ``as_float32=False``,
        or exact ``float32`` when ``as_float32=True``.
        """
        meta = self.tensor_meta(name)
        np_dtype = _SAFETENSORS_DTYPE_TO_NP[meta.dtype]
        count = math.prod(meta.shape)
        if count == 0:
            base = np.empty(meta.shape, dtype=np_dtype)
        else:
            mm = self._get_mmap(meta.file_path)
            view = np.frombuffer(mm, dtype=np_dtype, count=count, offset=meta.byte_offset)
            base = view.reshape(meta.shape).copy()

        if as_float32:
            if meta.dtype == "BF16":
                return bf16_u16_to_f32(base)
            return base.astype(np.float32, copy=False)
        return base


def open_mistral_consolidated(
    path: str | Path,
    *,
    max_header_bytes: int = SAFETENSORS_STANDARD_HEADER_CAP_BYTES,
) -> MistralConsolidatedLoader:
    """Open a consolidated ``.safetensors`` checkpoint lazily with zero payload materialization."""
    return MistralConsolidatedLoader(path, max_header_bytes=max_header_bytes)


# ---------------------------------------------------------------------------
# BF16 + FP32 power-of-two `qscale_weight` -> OCP MXFP8 (E4M3FN + UE8M0 g32)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class PackedMxfp8Weight:
    """Canonical OCP ``MXFP8`` weight matrix (``E4M3FN`` ``uint8`` + ``UE8M0`` g32 scales)."""

    weights_fp8_u8: np.ndarray  # uint8 [N, K] (IEEE FP8 E4M3FN)
    scales_ue8m0_u8: np.ndarray  # uint8 [N, K // 32] (UE8M0 biased-127 exponent)
    shape: tuple[int, int]
    group_size: int = MXFP8_GROUP_SIZE

    def dequantize_fp64(self) -> np.ndarray:
        """Exact FP64 dequantization via ``e4m3_to_fp64`` and ``ue8m0_to_fp64``."""
        return dequantize_mxfp8_fp64(self)


def quantize_bf16_with_qscale_to_mxfp8(
    weight_bf16_u16: np.ndarray,
    qscale_weight_f32: np.ndarray,
) -> PackedMxfp8Weight:
    """Quantize a BF16 weight matrix with its FP32 power-of-two ``qscale_weight`` into ``PackedMxfp8Weight``.

    Validates that every non-zero entry in ``qscale_weight_f32`` is a positive finite
    normal power of two (IEEE-754 FP32 mantissa == 0, exponent in ``[1, 254]``), extracts
    ``e8m0 = uint8((f32_bits >> 23) & 0xFF)`` (``0`` for exact zero scale), divides the
    BF16->FP32 weights by ``qscale`` per 32-element group, clamps to ``[-448.0, 448.0]``,
    and quantizes to exact IEEE FP8 ``E4M3FN`` ``uint8`` via ``quantize_fp8_e4m3``.
    """
    w_u16 = np.asarray(weight_bf16_u16)
    if w_u16.dtype != np.uint16 or w_u16.ndim != 2:
        raise ValueError(
            f"Expected 2D uint16 BF16 weight [N, K], got dtype={w_u16.dtype}, shape={w_u16.shape}"
        )
    n_rows, k_cols = int(w_u16.shape[0]), int(w_u16.shape[1])
    if n_rows <= 0 or k_cols <= 0 or k_cols % MXFP8_GROUP_SIZE != 0:
        raise ValueError(
            f"MXFP8 weight shape ({n_rows}, {k_cols}) requires positive N, K and K % {MXFP8_GROUP_SIZE} == 0"
        )

    qscale = np.asarray(qscale_weight_f32)
    if qscale.dtype != np.float32 or qscale.ndim != 2:
        raise ValueError(
            f"Expected 2D float32 qscale_weight [N, K//32], got dtype={qscale.dtype}, shape={qscale.shape}"
        )
    expected_scale_shape = (n_rows, k_cols // MXFP8_GROUP_SIZE)
    if qscale.shape != expected_scale_shape:
        raise ValueError(
            f"Incompatible qscale_weight shape {qscale.shape} for weight shape ({n_rows}, {k_cols}) "
            f"(expected {expected_scale_shape})"
        )

    qscale_c = np.ascontiguousarray(qscale, dtype=np.float32)
    if not np.all(np.isfinite(qscale_c)):
        raise ValueError("qscale_weight contains non-finite (NaN/Inf) values")
    if np.any(qscale_c < 0.0):
        raise ValueError("qscale_weight contains negative scale values")

    bits = qscale_c.view(np.uint32)
    is_zero = qscale_c == np.float32(0.0)
    nonzero = ~is_zero
    if np.any(nonzero):
        nz_bits = bits[nonzero]
        if np.any((nz_bits & np.uint32(0x807F_FFFF)) != 0):
            raise ValueError(
                "qscale_weight non-zero values must be exact positive powers of two (FP32 mantissa == 0)"
            )
        nz_exp = (nz_bits >> np.uint32(23)) & np.uint32(0xFF)
        if np.any((nz_exp < np.uint32(1)) | (nz_exp > np.uint32(254))):
            raise ValueError(
                "qscale_weight non-zero exponents must lie in normal UE8M0 range [1, 254]"
            )

    scales_ue8m0 = np.where(
        is_zero,
        np.uint8(0),
        ((bits >> np.uint32(23)) & np.uint32(0xFF)).astype(np.uint8),
    )

    w_f32 = bf16_u16_to_f32(w_u16)
    if not np.all(np.isfinite(w_f32)):
        raise ValueError("BF16 weight contains non-finite (NaN/Inf) values")

    w_blocks = w_f32.reshape(n_rows, k_cols // MXFP8_GROUP_SIZE, MXFP8_GROUP_SIZE)
    safe_qscale = np.where(is_zero, np.float32(1.0), qscale_c)[..., None]
    scaled = np.where(is_zero[..., None], np.float32(0.0), w_blocks / safe_qscale)
    clamped = np.clip(scaled, -FP8_E4M3_MAX, FP8_E4M3_MAX).reshape(n_rows, k_cols)
    weights_fp8 = quantize_fp8_e4m3(clamped)

    return PackedMxfp8Weight(
        weights_fp8_u8=np.ascontiguousarray(weights_fp8, dtype=np.uint8),
        scales_ue8m0_u8=np.ascontiguousarray(scales_ue8m0, dtype=np.uint8),
        shape=(n_rows, k_cols),
        group_size=MXFP8_GROUP_SIZE,
    )


def dequantize_mxfp8_fp64(packed: PackedMxfp8Weight) -> np.ndarray:
    """Exact FP64 dequantization of ``PackedMxfp8Weight`` via ``e4m3_to_fp64`` and ``ue8m0_to_fp64``."""
    if packed.group_size != MXFP8_GROUP_SIZE:
        raise ValueError(
            f"Unsupported MXFP8 group_size {packed.group_size} (expected {MXFP8_GROUP_SIZE})"
        )
    n_rows, k_cols = packed.shape
    if n_rows <= 0 or k_cols <= 0 or k_cols % MXFP8_GROUP_SIZE != 0:
        raise ValueError(
            f"Invalid MXFP8 shape {packed.shape} (requires positive N, K and K % {MXFP8_GROUP_SIZE} == 0)"
        )
    w_u8 = np.asarray(packed.weights_fp8_u8)
    s_u8 = np.asarray(packed.scales_ue8m0_u8)
    if w_u8.dtype != np.uint8 or w_u8.shape != (n_rows, k_cols):
        raise ValueError(
            f"Invalid weights_fp8_u8: dtype={w_u8.dtype}, shape={w_u8.shape} (expected uint8 {(n_rows, k_cols)})"
        )
    expected_s_shape = (n_rows, k_cols // MXFP8_GROUP_SIZE)
    if s_u8.dtype != np.uint8 or s_u8.shape != expected_s_shape:
        raise ValueError(
            f"Invalid scales_ue8m0_u8: dtype={s_u8.dtype}, shape={s_u8.shape} (expected uint8 {expected_s_shape})"
        )

    w_blocks = e4m3_to_fp64(w_u8).reshape(n_rows, k_cols // MXFP8_GROUP_SIZE, MXFP8_GROUP_SIZE)
    s_vals = ue8m0_to_fp64(s_u8)[..., None]
    out = (w_blocks * s_vals).reshape(n_rows, k_cols)
    return np.ascontiguousarray(out, dtype=np.float64)


# ---------------------------------------------------------------------------
# Tekken v15 -> HuggingFace `tokenizer.json` converter (pure Python)
# ---------------------------------------------------------------------------


def _resolve_tekken_path(tekken_path: str | Path) -> Path:
    path = Path(tekken_path)
    return path / TEKKEN_FILENAME if path.is_dir() else path


def _parse_tekken_v15_tables(
    data: Mapping[str, Any],
) -> tuple[str, int, int, list[dict[str, Any]], dict[bytes, int]]:
    cfg = data.get("config")
    if not isinstance(cfg, Mapping):
        raise ValueError("Tekken payload missing required 'config' object")
    pattern = cfg.get("pattern")
    if not isinstance(pattern, str) or not pattern:
        raise ValueError("Tekken config requires a nonempty regex 'pattern'")

    num_special = int(cfg.get("default_num_special_tokens", 1000))
    if num_special <= 0:
        raise ValueError(f"Tekken default_num_special_tokens must be positive, got {num_special}")

    raw_specials = data.get("special_tokens")
    if not isinstance(raw_specials, list):
        raise ValueError("Tekken payload missing required 'special_tokens' list")

    raw_vocab = data.get("vocab")
    if not isinstance(raw_vocab, list):
        raise ValueError("Tekken payload missing required 'vocab' list")

    vocab_size = (
        int(cfg["default_vocab_size"])
        if "default_vocab_size" in cfg and cfg["default_vocab_size"] is not None
        else num_special + len(raw_vocab)
    )
    if vocab_size <= num_special:
        raise ValueError(
            f"Tekken default_vocab_size ({vocab_size}) must exceed default_num_special_tokens ({num_special})"
        )

    # Map explicit special token entries by rank and pad unfilled slots 0..num_special-1.
    special_by_rank: dict[int, dict[str, Any]] = {}
    seen_special_strs: set[str] = set()
    for entry in raw_specials:
        if not isinstance(entry, Mapping):
            raise ValueError(f"Tekken special_tokens entry must be an object: {entry!r}")
        rank = int(entry["rank"])
        token_str = entry.get("token_str")
        if rank < 0 or rank >= num_special or not isinstance(token_str, str) or not token_str:
            raise ValueError(f"Invalid Tekken special token entry: {entry!r}")
        if rank in special_by_rank:
            raise ValueError(f"Duplicate Tekken special token rank {rank}")
        if token_str in seen_special_strs:
            raise ValueError(f"Duplicate Tekken special token {token_str!r}")
        seen_special_strs.add(token_str)
        if "is_control" in entry and entry["is_control"] is not None:
            is_control = bool(entry["is_control"])
        else:
            is_control = token_str not in _NON_CONTROL_DEFAULT_TOKENS
        special_by_rank[rank] = {
            "rank": rank,
            "token_str": token_str,
            "is_control": is_control,
        }

    special_tokens: list[dict[str, Any]] = []
    for rank in range(num_special):
        if rank in special_by_rank:
            special_tokens.append(special_by_rank[rank])
        else:
            pad_str = f"<SPECIAL_{rank}>"
            if pad_str in seen_special_strs:
                raise ValueError(f"Tekken padded special token {pad_str!r} collides with existing entry")
            seen_special_strs.add(pad_str)
            special_tokens.append(
                {
                    "rank": rank,
                    "token_str": pad_str,
                    "is_control": True,
                }
            )

    expected_bpe = vocab_size - num_special
    if len(raw_vocab) < expected_bpe:
        raise ValueError(
            f"Tekken vocab count {len(raw_vocab)} is smaller than vocab_size - num_special ({expected_bpe})"
        )

    bpe_ranks: dict[bytes, int] = {}
    for expected_rank, entry in enumerate(raw_vocab[:expected_bpe]):
        if not isinstance(entry, Mapping):
            raise ValueError(f"Tekken vocab entry at index {expected_rank} must be an object")
        rank = int(entry["rank"])
        if rank != expected_rank:
            raise ValueError(
                f"Tekken BPE vocabulary ranks must be contiguous; expected {expected_rank}, got {rank}"
            )
        token_bytes = base64.b64decode(entry["token_bytes"], validate=True)
        if token_bytes in bpe_ranks:
            raise ValueError(f"Duplicate Tekken BPE byte sequence at rank {rank}")
        if rank < 256 and token_bytes != bytes([rank]):
            raise ValueError(f"Tekken base byte rank {rank} must map to byte 0x{rank:02x}")
        bpe_ranks[token_bytes] = rank

    return pattern, vocab_size, num_special, special_tokens, bpe_ranks


def convert_tekken_v15_to_hf_tokenizer(
    tekken_path: str | Path,
    output_path: str | Path | None = None,
    *,
    pretty: bool = False,
) -> dict[str, Any]:
    """Convert a Tekken v15 ``tekken.json`` file into a HuggingFace ``tokenizer.json`` dict.

    - Ranks ``0..default_num_special_tokens-1`` (1000 for v15) map to ``added_tokens``
      and ``model.vocab`` (unfilled slots padded as ``<SPECIAL_{rank}>``).
    - Ranks ``default_num_special_tokens..vocab_size-1`` decode base64 ``token_bytes``
      through the canonical GPT-2 ``ByteLevel`` alphabet and reconstruct the exact
      rank-ordered BPE merge table.
    - ``[THINK]`` (id 34) and ``[/THINK]`` (id 35) carry ``"special": False`` while
      control tokens carry ``"special": True`` so ``decode(skip_special_tokens=True)``
      preserves think delimiters for reasoning parsers.
    - Optionally writes compact JSON (or indented JSON when ``pretty=True``) to ``output_path``.
    """
    resolved = _resolve_tekken_path(tekken_path)
    if not resolved.is_file():
        raise FileNotFoundError(f"Tekken tokenizer file does not exist: {resolved}")
    try:
        data = json.loads(resolved.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{resolved}: malformed JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"{resolved}: expected a JSON object")

    pattern, vocab_size, num_special, special_tokens, bpe_ranks = _parse_tekken_v15_tables(data)

    vocab: dict[str, int] = {}
    added_tokens: list[dict[str, Any]] = []
    for entry in special_tokens:
        rank = int(entry["rank"])
        token_str = str(entry["token_str"])
        is_special = bool(entry["is_control"])
        vocab[token_str] = rank
        added_tokens.append(
            {
                "id": rank,
                "content": token_str,
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": is_special,
            }
        )

    merges_ranked: list[tuple[bytes, bytes, int]] = []
    for raw_bytes, rank in bpe_ranks.items():
        encoded = _encode_token_bytes(raw_bytes)
        if encoded in vocab:
            raise ValueError(
                f"Tekken BPE token {encoded!r} collides with special token ID {vocab[encoded]}"
            )
        vocab[encoded] = rank + num_special
        if len(raw_bytes) == 1:
            continue
        local_splits: list[tuple[bytes, bytes, int]] = []
        for split in range(1, len(raw_bytes)):
            left, right = raw_bytes[:split], raw_bytes[split:]
            if left in bpe_ranks and right in bpe_ranks:
                local_splits.append((left, right, rank))
        local_splits.sort(key=lambda item: (bpe_ranks[item[0]], bpe_ranks[item[1]]))
        merges_ranked.extend(local_splits)

    merges_ranked.sort(key=lambda item: item[2])
    merges: list[list[str]] = [
        [_encode_token_bytes(left), _encode_token_bytes(right)]
        for left, right, _ in merges_ranked
    ]

    if len(vocab) != vocab_size:
        raise ValueError(
            f"Converted Tekken v15 tokenizer vocab size {len(vocab)} differs from expected {vocab_size}"
        )

    tokenizer_obj: dict[str, Any] = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": added_tokens,
        "normalizer": None,
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {
                    "type": "Split",
                    "pattern": {"Regex": pattern},
                    "behavior": "Isolated",
                    "invert": False,
                },
                {
                    "type": "ByteLevel",
                    "add_prefix_space": False,
                    "trim_offsets": False,
                    "use_regex": False,
                },
            ],
        },
        "post_processor": {
            "type": "ByteLevel",
            "add_prefix_space": False,
            "trim_offsets": False,
            "use_regex": False,
        },
        "decoder": {
            "type": "ByteLevel",
            "add_prefix_space": False,
            "trim_offsets": False,
            "use_regex": False,
        },
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": None,
            "continuing_subword_prefix": None,
            "end_of_word_suffix": None,
            "fuse_unk": False,
            "byte_fallback": False,
            "ignore_merges": True,
            "vocab": vocab,
            "merges": merges,
        },
    }

    if output_path is not None:
        dest = Path(output_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        serialized = (
            json.dumps(tokenizer_obj, indent=2, ensure_ascii=False) + "\n"
            if pretty
            else json.dumps(tokenizer_obj, separators=(",", ":"), ensure_ascii=False)
        )
        dest.write_text(serialized, encoding="utf-8")

    return tokenizer_obj


def validate_tekken_v15_special_tokens(tokenizer_obj: dict[str, Any]) -> None:
    """Assert required Tekken v15 special token IDs and ``special`` flags in an HF ``tokenizer.json`` dict."""
    if not isinstance(tokenizer_obj, Mapping):
        raise ValueError("tokenizer_obj must be a JSON object mapping")

    model = tokenizer_obj.get("model")
    if not isinstance(model, Mapping) or not isinstance(model.get("vocab"), Mapping):
        raise ValueError("tokenizer_obj missing 'model.vocab' mapping")
    vocab: Mapping[str, Any] = model["vocab"]

    added = tokenizer_obj.get("added_tokens")
    if not isinstance(added, list):
        raise ValueError("tokenizer_obj missing 'added_tokens' list")

    added_by_content: dict[str, Mapping[str, Any]] = {}
    for entry in added:
        if isinstance(entry, Mapping) and isinstance(entry.get("content"), str):
            added_by_content[entry["content"]] = entry

    for token_str, (expected_id, expected_special) in TEKKEN_V15_REQUIRED_SPECIAL_TOKENS.items():
        actual_vocab_id = vocab.get(token_str)
        if actual_vocab_id != expected_id:
            raise ValueError(
                f"Tekken v15 token {token_str!r} must have model.vocab ID {expected_id}, "
                f"got {actual_vocab_id!r}"
            )
        added_entry = added_by_content.get(token_str)
        if added_entry is None:
            raise ValueError(f"Tekken v15 token {token_str!r} missing from added_tokens")
        if added_entry.get("id") != expected_id:
            raise ValueError(
                f"Tekken v15 added_token {token_str!r} must have id={expected_id}, "
                f"got {added_entry.get('id')!r}"
            )
        actual_special = added_entry.get("special")
        if actual_special is not expected_special:
            raise ValueError(
                f"Tekken v15 added_token {token_str!r} must have special={expected_special}, "
                f"got {actual_special!r}"
            )


__all__ = [
    "CONSOLIDATED_INDEX_FILENAME",
    "CONSOLIDATED_SINGLE_FILENAME",
    "MXFP8_GROUP_SIZE",
    "PARAMS_FILENAME",
    "TEKKEN_FILENAME",
    "TEKKEN_V15_REQUIRED_SPECIAL_TOKENS",
    "MistralConsolidatedLoader",
    "PackedMxfp8Weight",
    "convert_tekken_v15_to_hf_tokenizer",
    "dequantize_mxfp8_fp64",
    "is_mistral_consolidated_checkpoint",
    "open_mistral_consolidated",
    "quantize_bf16_with_qscale_to_mxfp8",
    "validate_tekken_v15_special_tokens",
]
