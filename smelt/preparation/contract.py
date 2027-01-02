"""Complete ``ServingContract`` / ``PreparedContract`` builder, validator, and wire encoder.

Produces both canonical JSON-serializable dicts and exact Protobuf wire bytes
compatible 1:1 with ``superalloy-ingot`` (``ingot/proto/runtime_core.proto``):
- 3 independent version domains: ``execution_abi`` (6, descriptive),
  ``model_contract_version`` (1..3), ``payload_format_version`` (2).
- Mandatory non-null ``VisionCapacity`` (all-zeros with empty ``patch_capacities``
  for text-only cores).
- Model-card ``DefaultSamplingParameters`` (``temperature > 0.0`` enforced).
- 4 independent typed frontend enum selectors (enum ``0`` rejected when set).
- ``ContinuationPoolLayout``, ``CacheGeometry``, ``CompletionTokenCapacity``
  (default ``8``), and ``RebuildManifest`` (``reproduction_args``).
"""

from __future__ import annotations

import hashlib
import math
import struct
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import IntEnum
from pathlib import PurePosixPath
from typing import Any

from smelt.components.capacity import (
    DEFAULT_COMPLETION_TOKEN_CAPACITY,
    MIN_CACHED_TOKENS_PER_REQUEST,
    ProgramKind,
    VisionCapacity,
)
from smelt.preparation.diffusion import (
    AudioPcmFormat,
    DiffusionDeliveryContract,
    IterationBounds,
    MediaBucketSpec,
    MediaModality,
    MediaPixelFormat,
)
from smelt.components.sampling import DefaultSamplingParameters
from smelt.components.state import ContinuationPoolLayout
from smelt.preparation.compact import DEFAULT_COMPACT_MODE, validate_compact_mode
from smelt.preparation.core_storage import (
    STATE_ALIGN_BYTES,
    CoreStorage,
    DynamicCapacityGroup,
    StorageClass,
)
from smelt.preparation.programs import (
    ArgBindingKind,
    ProgramCatalog,
    RecordedProgram,
    TensorDescRecord,
    ValueSourceKind,
)
from smelt.preparation.speculative import SpeculativeContractSpec

EXECUTION_ABI_VERSION: int = 6
MODEL_CONTRACT_VERSION: int = 3
SUPPORTED_MODEL_CONTRACT_VERSIONS: frozenset[int] = frozenset({1, 2, 3, 4})
PAYLOAD_FORMAT_VERSION: int = 2
VALID_PAGE_TOKENS: frozenset[int] = frozenset({16, 32, 64, 128, 256})
MAX_SLAB_STAGING_ALLOCATIONS: int = 2


def minimum_pages_for_request(page_tokens: int, min_request_tokens: int = 8192) -> int:
    """Return the canonical minimum KV pages for a request using ceiling division.

    Matches ``forge/src/model.rs``'s ``div_ceil`` page rounding:
    ``ceil(min_request_tokens / page_tokens)``. Never floor-divides, so a
    request of ``min_request_tokens`` always fits in the returned page count.
    """
    if page_tokens <= 0:
        raise ValueError(f"page_tokens must be > 0, got {page_tokens}")
    if min_request_tokens < 0:
        raise ValueError(f"min_request_tokens must be >= 0, got {min_request_tokens}")
    return (min_request_tokens + page_tokens - 1) // page_tokens


# ---------------------------------------------------------------------------
# Wire-parity enum extensions (#1525). The shared enum classes live in
# ``smelt.components.capacity`` / ``smelt.preparation.programs``; register the
# new proto variants here so both modules remain single-source-of-truth.
# ---------------------------------------------------------------------------


def _register_enum_member(enum_cls: type[Any], name: str, value: Any) -> None:
    if name in enum_cls._member_map_:  # type: ignore[attr-defined]
        return
    base_cls = str if issubclass(enum_cls, str) else (int if issubclass(enum_cls, int) else object)
    member = base_cls.__new__(enum_cls, value)  # type: ignore[attr-defined]
    member._name_ = name  # type: ignore[attr-defined]
    member._value_ = value  # type: ignore[attr-defined]
    setattr(enum_cls, name, member)
    enum_cls._member_map_[name] = member  # type: ignore[attr-defined]
    enum_cls._member_names_.append(name)  # type: ignore[attr-defined]
    enum_cls._value2member_map_[value] = member  # type: ignore[attr-defined]


_register_enum_member(ProgramKind, "ENCODE", "encode")
_register_enum_member(ProgramKind, "DIFFUSION_ENCODE", "diffusion_encode")
_register_enum_member(ProgramKind, "DIFFUSION_DENOISE", "diffusion_denoise")
_register_enum_member(ProgramKind, "DIFFUSION_DECODE", "diffusion_decode")
_register_enum_member(ProgramKind, "PATCH_BEGIN", "patch_begin")
_register_enum_member(ProgramKind, "PATCH_ACCUMULATE", "patch_accumulate")
_register_enum_member(ProgramKind, "PATCH_COMMIT", "patch_commit")
_register_enum_member(ValueSourceKind, "SHARED_PREFIX_LENGTH", 48)
_register_enum_member(ValueSourceKind, "EMBEDDING_F32", 49)
_register_enum_member(ValueSourceKind, "SCORE_F32", 50)
_register_enum_member(ValueSourceKind, "DIFFUSION_STEP_INDEX", 51)
_register_enum_member(ValueSourceKind, "DIFFUSION_STEP_COUNT", 52)
_register_enum_member(ValueSourceKind, "DIFFUSION_SEED", 53)
_register_enum_member(ValueSourceKind, "DIFFUSION_BUCKET_INDEX", 54)
_register_enum_member(ValueSourceKind, "DIFFUSION_DIMS", 55)
_register_enum_member(ValueSourceKind, "IMAGE_FEATURE_SLOT", 56)
_register_enum_member(ValueSourceKind, "MEDIA_OUTPUT_BYTES", 57)
_register_enum_member(ValueSourceKind, "AUDIO_OUTPUT_BYTES", 58)
_register_enum_member(ValueSourceKind, "REFERENCE_MEDIA_META", 59)
_register_enum_member(ValueSourceKind, "NEGATIVE_PROMPT_TOKEN", 60)
_register_enum_member(ValueSourceKind, "NEGATIVE_QUERY_LENGTH", 61)
_register_enum_member(ValueSourceKind, "ADAPTER_SCALE", 62)
_register_enum_member(ValueSourceKind, "TIERED_SLAB_SLOT", 63)

DIFFUSION_PROGRAM_KINDS: frozenset[ProgramKind] = frozenset(
    {
        ProgramKind.DIFFUSION_ENCODE,
        ProgramKind.DIFFUSION_DENOISE,
        ProgramKind.DIFFUSION_DECODE,
    }
)

# Canonical proto-name alias for the value-source enum.
ValueSource = ValueSourceKind

PATCH_PROGRAM_KINDS: frozenset[ProgramKind] = frozenset(
    {
        ProgramKind.PATCH_BEGIN,
        ProgramKind.PATCH_ACCUMULATE,
        ProgramKind.PATCH_COMMIT,
    }
)

TEXT_FORWARD_PROGRAM_KINDS: frozenset[ProgramKind] = frozenset(
    {
        ProgramKind.PREFILL,
        ProgramKind.TERMINAL_PREFILL,
        ProgramKind.SCORED_PREFILL,
        ProgramKind.DECODE,
        ProgramKind.MIXED,
        ProgramKind.SPECULATIVE,
        ProgramKind.RESUME,
    }
)


class ToolParserKind(IntEnum):
    UNSPECIFIED = 0
    XML_FUNCTION_CALL = 1
    ARGUMENT_TAGS = 2
    DSML = 3
    XTML = 4
    MINIMAX_XML = 5
    CALL_BLOCK = 6
    ATEM = 7
    TML_JSON = 8
    DELIMITED_ARGS_JSON = 9
    TAGGED_CALL_BRACE = 10


class ReasoningParserKind(IntEnum):
    UNSPECIFIED = 0
    THINK_TAGS = 1
    XTML_THINK = 2
    MM_THINK = 3
    CHANNEL_THOUGHT = 4
    RECIPIENT_HEADERS = 5
    CONTENT_HEADERS = 6


class ImagePreprocessorKind(IntEnum):
    UNSPECIFIED = 0
    STANDARD_RGB_RESIZE = 1
    DYNAMIC_PATCH_GRID = 2
    ROW_MAJOR_GRID = 3
    PATCH_MERGE = 4
    PADDED_GRID = 5


class ImageLayoutKind(IntEnum):
    UNSPECIFIED = 0
    PATCH_FLAT_NHWC = 1
    MERGED_SPATIAL_2X2 = 2
    BRACKETED_TOKENS = 3
    CLASS_TOKEN = 4


_PROGRAM_KIND_TO_PROTO: dict[ProgramKind, int] = {
    ProgramKind.INIT: 1,
    ProgramKind.RESTORE: 2,
    ProgramKind.SNAPSHOT: 3,
    ProgramKind.PREFILL: 4,
    ProgramKind.TERMINAL_PREFILL: 5,
    ProgramKind.SCORED_PREFILL: 6,
    ProgramKind.DECODE: 7,
    ProgramKind.SPECULATIVE: 8,
    ProgramKind.MIXED: 9,
    ProgramKind.RESUME: 10,
    ProgramKind.VISION: 11,
    ProgramKind.STARTUP_TUNING: 12,
    ProgramKind.SPECULATIVE_DRAFT: 13,
    ProgramKind.ENCODE: 16,
    ProgramKind.DIFFUSION_ENCODE: 17,
    ProgramKind.DIFFUSION_DENOISE: 18,
    ProgramKind.DIFFUSION_DECODE: 19,
    ProgramKind.PATCH_BEGIN: 20,
    ProgramKind.PATCH_ACCUMULATE: 21,
    ProgramKind.PATCH_COMMIT: 22,
}

_TENSOR_DTYPE_TO_PROTO: dict[str, int] = {
    "bf16": 1,
    "fp16": 2,
    "fp32": 3,
    "fp8_e4m3": 4,
    "fp4_e2m1": 5,
    "int8": 6,
    "i8": 6,
    "int4": 7,
    "int2": 8,
    "ue8m0": 9,
    "int32": 10,
    "i32": 10,
    "int64": 11,
    "i64": 11,
    "uint32": 12,
    "u32": 12,
    "uint8": 13,
    "u8": 13,
    "int16": 14,
    "i16": 14,
}


@dataclass(frozen=True, slots=True)
class VocabContract:
    vocabulary: int
    input_vocabulary: int
    eos_token_ids: tuple[int, ...] = ()
    rejected_tokens: tuple[int, ...] = ()

    def validate(self) -> None:
        if self.vocabulary <= 0 or self.input_vocabulary <= 0:
            raise ValueError("VocabContract vocabulary and input_vocabulary must be > 0")
        for tid in self.eos_token_ids:
            if tid < 0 or tid >= self.vocabulary:
                raise ValueError(f"eos_token_id {tid} out of range [0, {self.vocabulary})")
        for tid in self.rejected_tokens:
            if tid < 0 or tid >= self.vocabulary:
                raise ValueError(f"rejected_token {tid} out of range [0, {self.vocabulary})")

    def to_dict(self) -> dict[str, Any]:
        return {
            "vocabulary": self.vocabulary,
            "input_vocabulary": self.input_vocabulary,
            "eos_token_ids": list(self.eos_token_ids),
            "rejected_tokens": list(self.rejected_tokens),
        }


@dataclass(frozen=True, slots=True)
class ToolParserContract:
    kind: ToolParserKind
    wrapping_newlines: int = 0
    tag_separator: str = ""
    call_open: str = ""
    call_close: str = ""
    block_open: str = ""
    block_close: str = ""
    key_open: str = ""
    key_close: str = ""
    value_open: str = ""
    value_close: str = ""

    def validate(self) -> None:
        if self.kind == ToolParserKind.UNSPECIFIED:
            raise ValueError("ToolParserKind.UNSPECIFIED (0) is forbidden")
        for pair_name, open_tag, close_tag in (
            ("call_open/call_close", self.call_open, self.call_close),
            ("block_open/block_close", self.block_open, self.block_close),
            ("key_open/key_close", self.key_open, self.key_close),
            ("value_open/value_close", self.value_open, self.value_close),
        ):
            if bool(open_tag) != bool(close_tag):
                raise ValueError(
                    f"ToolParserContract {pair_name} must both be empty or both be non-empty"
                )

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": int(self.kind),
            "kind_name": self.kind.name,
            "wrapping_newlines": self.wrapping_newlines,
            "tag_separator": self.tag_separator,
            "call_open": self.call_open,
            "call_close": self.call_close,
            "block_open": self.block_open,
            "block_close": self.block_close,
            "key_open": self.key_open,
            "key_close": self.key_close,
            "value_open": self.value_open,
            "value_close": self.value_close,
        }


@dataclass(frozen=True, slots=True)
class ReasoningParserContract:
    kind: ReasoningParserKind
    open_tag: str = "<think>"
    close_tag: str = "</think>"
    wrapping_newlines: int = 0
    terminal_markers: tuple[str, ...] = ()

    def validate(self) -> None:
        if self.kind == ReasoningParserKind.UNSPECIFIED:
            raise ValueError("ReasoningParserKind.UNSPECIFIED (0) is forbidden")

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": int(self.kind),
            "kind_name": self.kind.name,
            "open": self.open_tag,
            "close": self.close_tag,
            "wrapping_newlines": self.wrapping_newlines,
            "terminal_markers": list(self.terminal_markers),
        }


def _is_valid_reasoning_effort_token(entry: object) -> bool:
    """Return True for a non-empty trimmed ASCII lowercase effort token."""
    if not isinstance(entry, str) or not entry or entry.strip() != entry:
        return False
    return all(
        ("a" <= ch <= "z") or ("0" <= ch <= "9") or ch in ("-", "_") for ch in entry
    )


@dataclass(frozen=True, slots=True)
class FrontendContract:
    """Four independent typed frontend selectors (enum 0 rejected whenever configured)."""

    tools: ToolParserContract | None = None
    reasoning: ReasoningParserContract | None = None
    image_preprocessor: ImagePreprocessorKind | None = None
    image_layout: ImageLayoutKind | None = None
    position_dimensions: int = 1
    assistant_marker: str = ""
    message_end_markers: tuple[str, ...] = ()
    supported_reasoning_efforts: tuple[str, ...] = ()
    default_reasoning_effort: str = ""

    def validate(self, *, vision_enabled: bool = False) -> None:
        if self.tools is not None:
            self.tools.validate()
        if self.reasoning is not None:
            self.reasoning.validate()
        if self.image_preprocessor is not None:
            if self.image_preprocessor == ImagePreprocessorKind.UNSPECIFIED:
                raise ValueError("ImagePreprocessorKind.UNSPECIFIED (0) is forbidden")
        if self.image_layout is not None:
            if self.image_layout == ImageLayoutKind.UNSPECIFIED:
                raise ValueError("ImageLayoutKind.UNSPECIFIED (0) is forbidden")
        if vision_enabled:
            if self.image_preprocessor is None or self.image_layout is None:
                raise ValueError(
                    "Vision-enabled cores must declare both image_preprocessor and image_layout"
                )
        if self.position_dimensions <= 0:
            raise ValueError("position_dimensions must be > 0")
        seen_efforts: set[str] = set()
        if self.supported_reasoning_efforts or self.default_reasoning_effort:
            if not self.supported_reasoning_efforts:
                raise ValueError(
                    "FrontendContract.default_reasoning_effort requires non-empty "
                    "supported_reasoning_efforts"
                )
        for effort in self.supported_reasoning_efforts:
            if not _is_valid_reasoning_effort_token(effort):
                raise ValueError(
                    "supported_reasoning_efforts entry "
                    f"{effort!r} must be non-empty trimmed ASCII lowercase "
                    "(letters, digits, '-', '_')"
                )
            if effort in seen_efforts:
                raise ValueError(f"Duplicate supported_reasoning_efforts entry {effort!r}")
            seen_efforts.add(effort)
        if self.default_reasoning_effort:
            if not _is_valid_reasoning_effort_token(self.default_reasoning_effort):
                raise ValueError(
                    "default_reasoning_effort must be a non-empty trimmed ASCII lowercase "
                    f"token, got {self.default_reasoning_effort!r}"
                )
            if self.default_reasoning_effort not in seen_efforts:
                raise ValueError(
                    f"default_reasoning_effort {self.default_reasoning_effort!r} must be one of "
                    f"supported_reasoning_efforts {list(self.supported_reasoning_efforts)!r}"
                )

    def to_dict(self) -> dict[str, Any]:
        return {
            "tools": self.tools.to_dict() if self.tools is not None else None,
            "reasoning": self.reasoning.to_dict() if self.reasoning is not None else None,
            "image_preprocessor": (
                int(self.image_preprocessor) if self.image_preprocessor is not None else None
            ),
            "image_layout": int(self.image_layout) if self.image_layout is not None else None,
            "position_dimensions": self.position_dimensions,
            "assistant_marker": self.assistant_marker,
            "message_end_markers": list(self.message_end_markers),
            "supported_reasoning_efforts": list(self.supported_reasoning_efforts),
            "default_reasoning_effort": self.default_reasoning_effort,
        }


@dataclass(frozen=True, slots=True)
class PagePlaneContract:
    name: str
    unit_bytes: int

    def validate(self) -> None:
        if not self.name:
            raise ValueError("PagePlaneContract.name must be non-empty")
        if self.unit_bytes <= 0 or (self.unit_bytes % STATE_ALIGN_BYTES) != 0:
            raise ValueError(
                f"PagePlaneContract {self.name!r} unit_bytes ({self.unit_bytes}) must be "
                f"a positive multiple of {STATE_ALIGN_BYTES}"
            )

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "unit_bytes": self.unit_bytes}


@dataclass(frozen=True, slots=True)
class CacheGeometryContract:
    page_tokens: int
    planes: tuple[PagePlaneContract, ...]
    row_plane_name: str = "continuation_pool"
    row_bytes: int = 256

    def validate(self, *, encode_only: bool = False, diffusion_only: bool = False) -> None:
        allow_zero_kv = encode_only or diffusion_only
        if self.page_tokens == 0:
            if not allow_zero_kv:
                raise ValueError(
                    f"page_tokens ({self.page_tokens}) not in {sorted(VALID_PAGE_TOKENS)}"
                )
        elif self.page_tokens not in VALID_PAGE_TOKENS:
            raise ValueError(f"page_tokens ({self.page_tokens}) not in {sorted(VALID_PAGE_TOKENS)}")
        if not self.planes and not allow_zero_kv:
            raise ValueError("CacheGeometryContract requires at least one KV page plane")
        seen: set[str] = set()
        for plane in self.planes:
            plane.validate()
            if plane.name in seen:
                raise ValueError(f"Duplicate KV page plane name: {plane.name!r}")
            seen.add(plane.name)
        if encode_only and self.row_bytes == 0:
            return
        if not self.row_plane_name:
            raise ValueError("row_plane_name must be non-empty")
        if self.row_bytes <= 0 or (self.row_bytes % STATE_ALIGN_BYTES) != 0:
            raise ValueError(f"row_bytes ({self.row_bytes}) must be a positive multiple of 256")

    @property
    def bytes_per_page_total(self) -> int:
        return sum(p.unit_bytes for p in self.planes)

    def plane_fingerprint_hex(self) -> str:
        h = hashlib.blake2b(digest_size=16)
        h.update(f"pt={self.page_tokens}|row={self.row_plane_name}:{self.row_bytes}|".encode("ascii"))
        for p in self.planes:
            h.update(f"{p.name}:{p.unit_bytes};".encode("ascii"))
        return h.hexdigest()

    def to_dict(self) -> dict[str, Any]:
        return {
            "page_tokens": self.page_tokens,
            "planes": [p.to_dict() for p in self.planes],
            "row_plane_name": self.row_plane_name,
            "row_bytes": self.row_bytes,
            "plane_fingerprint_hex": self.plane_fingerprint_hex(),
        }


@dataclass(frozen=True, slots=True)
class CoreParameterSpec:
    """#505 runtime ``CoreParameter`` descriptor (tag 22 on ``ServingContract``)."""

    name: str
    default_value: float = 0.0
    min_value: float = 0.0
    max_value: float = 1.0
    affects_prefix_cache: bool = True
    parameter_index: int = 0

    def validate(self) -> None:
        if not self.name or not self.name.strip():
            raise ValueError("CoreParameterSpec.name must be non-empty")
        if not (
            math.isfinite(self.min_value)
            and math.isfinite(self.default_value)
            and math.isfinite(self.max_value)
        ):
            raise ValueError("CoreParameterSpec bounds and default_value must be finite")
        if self.min_value > self.default_value or self.default_value > self.max_value:
            raise ValueError(
                f"CoreParameterSpec {self.name!r} requires min_value ({self.min_value}) <= "
                f"default_value ({self.default_value}) <= max_value ({self.max_value})"
            )
        if self.parameter_index < 0:
            raise ValueError(
                f"CoreParameterSpec.parameter_index must be >= 0, got {self.parameter_index}"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "default_value": float(self.default_value),
            "min_value": float(self.min_value),
            "max_value": float(self.max_value),
            "affects_prefix_cache": bool(self.affects_prefix_cache),
            "parameter_index": int(self.parameter_index),
        }


@dataclass(frozen=True, slots=True)
class EmbeddingTableDesc:
    id: int
    name: str
    rows: int
    embedding_width: int
    scale_block: int = 0
    row_bytes: int = 0
    scale_row_bytes: int = 0
    ngram_max_order: int = 0
    hash_multipliers: tuple[int, ...] = ()
    head_vocab_sizes: tuple[int, ...] = ()
    head_offsets: tuple[int, ...] = ()
    canonical_map_asset: str = ""
    shard_filename: str = ""
    shard_sha256: bytes | str = b""

    def shard_sha256_bytes(self) -> bytes:
        if not self.shard_sha256:
            return b""
        if isinstance(self.shard_sha256, bytes):
            return self.shard_sha256
        return bytes.fromhex(self.shard_sha256)

    def validate(self) -> None:
        if self.id < 0 or not self.name or self.rows <= 0 or self.embedding_width <= 0:
            raise ValueError(f"Invalid EmbeddingTableDesc: {self}")
        if self.row_bytes < 0 or self.scale_row_bytes < 0 or self.ngram_max_order < 0:
            raise ValueError(f"Negative sizing fields in EmbeddingTableDesc: {self}")
        if self.scale_row_bytes > 0 and self.row_bytes > 0 and self.scale_row_bytes >= self.row_bytes:
            raise ValueError(
                f"EmbeddingTableDesc {self.name!r} scale_row_bytes ({self.scale_row_bytes}) "
                f">= row_bytes ({self.row_bytes})"
            )
        if len(self.head_vocab_sizes) != len(self.head_offsets):
            raise ValueError(
                f"EmbeddingTableDesc {self.name!r} head_vocab_sizes len "
                f"({len(self.head_vocab_sizes)}) != head_offsets len ({len(self.head_offsets)})"
            )
        for idx, (sz, off) in enumerate(zip(self.head_vocab_sizes, self.head_offsets, strict=True)):
            if sz <= 0 or off < 0 or off + sz > self.rows:
                raise ValueError(
                    f"EmbeddingTableDesc {self.name!r} head[{idx}] span [{off}, {off + sz}) "
                    f"exceeds rows ({self.rows})"
                )
        if self.ngram_max_order > 1:
            if len(self.hash_multipliers) < self.ngram_max_order:
                raise ValueError(
                    f"EmbeddingTableDesc {self.name!r} ngram_max_order={self.ngram_max_order} "
                    f"requires >= {self.ngram_max_order} hash_multipliers"
                )
            if any(m <= 0 for m in self.hash_multipliers):
                raise ValueError(
                    f"EmbeddingTableDesc {self.name!r} hash_multipliers must all be positive"
                )
            num_orders = self.ngram_max_order - 1
            if not self.head_vocab_sizes or (len(self.head_vocab_sizes) % num_orders) != 0:
                raise ValueError(
                    f"EmbeddingTableDesc {self.name!r} head_vocab_sizes must be non-empty and "
                    f"divisible by {num_orders}"
                )
        sha_raw = self.shard_sha256_bytes()
        if sha_raw and len(sha_raw) != 32:
            raise ValueError(
                f"EmbeddingTableDesc {self.name!r} shard_sha256 must be 0 or 32 bytes (got {len(sha_raw)})"
            )
        if self.shard_filename:
            if (
                self.shard_filename.startswith("/")
                or "\\" in self.shard_filename
                or "\x00" in self.shard_filename
                or ".." in PurePosixPath(self.shard_filename).parts
            ):
                raise ValueError(
                    f"EmbeddingTableDesc {self.name!r} shard_filename {self.shard_filename!r} "
                    "must be a safe relative path"
                )

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "rows": self.rows,
            "embedding_width": self.embedding_width,
            "scale_block": self.scale_block,
            "row_bytes": self.row_bytes,
            "scale_row_bytes": self.scale_row_bytes,
            "ngram_max_order": self.ngram_max_order,
            "hash_multipliers": list(self.hash_multipliers),
            "head_vocab_sizes": list(self.head_vocab_sizes),
            "head_offsets": list(self.head_offsets),
            "canonical_map_asset": self.canonical_map_asset,
            "shard_filename": self.shard_filename,
            "shard_sha256": self.shard_sha256_bytes().hex(),
        }


@dataclass(frozen=True, slots=True)
class RebuildManifest:
    """Exact deterministic provenance for reproducing an exported ingot core (zero env toggles)."""

    reproduction_args: tuple[str, ...]
    recipe_name: str
    arm_name: str
    model_id: str
    hardware_identity: str
    smelt_version: str = "0.1.0"
    grain_version: str = "0.1.0"
    msl_version: str = "4.1"
    compact: str = DEFAULT_COMPACT_MODE.value

    def validate(self) -> None:
        if not self.recipe_name or not self.arm_name or not self.model_id:
            raise ValueError("RebuildManifest requires recipe_name, arm_name, and model_id")
        if not self.hardware_identity:
            raise ValueError("RebuildManifest requires hardware_identity")
        validate_compact_mode(self.compact)

    def to_dict(self) -> dict[str, Any]:
        return {
            "reproduction_args": list(self.reproduction_args),
            "recipe_name": self.recipe_name,
            "arm_name": self.arm_name,
            "model_id": self.model_id,
            "hardware_identity": self.hardware_identity,
            "smelt_version": self.smelt_version,
            "grain_version": self.grain_version,
            "msl_version": self.msl_version,
            "compact": validate_compact_mode(self.compact).value,
        }


@dataclass(frozen=True, slots=True)
class TieredSlabDesc:
    """Declarative descriptor for a 16 KiB-aligned external per-layer weight slab."""

    id: int
    name: str
    layer_index: int
    byte_length: int
    shard_filename: str
    data_offset: int = 0
    shard_sha256: str = ""
    pin_resident: bool = False

    def shard_sha256_bytes(self) -> bytes:
        if not self.shard_sha256:
            return b""
        if len(self.shard_sha256) != 64 or any(
            ch not in "0123456789abcdefABCDEF" for ch in self.shard_sha256
        ):
            raise ValueError(
                f"TieredSlabDesc.shard_sha256 must be 64 hex chars (got len={len(self.shard_sha256)})"
            )
        return bytes.fromhex(self.shard_sha256)

    def validate(self) -> None:
        if isinstance(self.id, bool) or self.id < 0 or self.id > 0xFFFF_FFFF:
            raise ValueError(f"TieredSlabDesc.id must be uint32, got {self.id!r}")
        if not self.name or not self.name.strip():
            raise ValueError("TieredSlabDesc.name must be non-empty")
        if (
            isinstance(self.layer_index, bool)
            or self.layer_index < 0
            or self.layer_index > 0xFFFF_FFFF
        ):
            raise ValueError(
                f"TieredSlabDesc.layer_index must be uint32, got {self.layer_index!r}"
            )
        if self.byte_length <= 0:
            raise ValueError(f"TieredSlabDesc.byte_length must be > 0, got {self.byte_length}")
        if (self.byte_length % 16_384) != 0:
            raise ValueError(
                f"TieredSlabDesc.byte_length ({self.byte_length}) must be 16 KiB aligned"
            )
        if self.data_offset < 0 or (self.data_offset % 16_384) != 0:
            raise ValueError(
                f"TieredSlabDesc.data_offset ({self.data_offset}) must be 16 KiB aligned"
            )
        if self.data_offset + self.byte_length > 0xFFFF_FFFF_FFFF_FFFF:
            raise ValueError("TieredSlabDesc data_offset + byte_length overflows uint64")
        if not self.shard_filename or not self.shard_filename.strip():
            raise ValueError("TieredSlabDesc.shard_filename must be non-empty")
        if (
            self.shard_filename.startswith("/")
            or "\\" in self.shard_filename
            or "\x00" in self.shard_filename
            or ".." in PurePosixPath(self.shard_filename).parts
        ):
            raise ValueError(
                f"TieredSlabDesc {self.name!r} shard_filename {self.shard_filename!r} "
                "must be a safe relative path"
            )
        if self.shard_sha256:
            raw = self.shard_sha256_bytes()
            if len(raw) != 32:
                raise ValueError("TieredSlabDesc.shard_sha256 must decode to 32 bytes")

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "layer_index": self.layer_index,
            "byte_length": self.byte_length,
            "data_offset": self.data_offset,
            "shard_filename": self.shard_filename,
            "shard_sha256": self.shard_sha256_bytes().hex(),
            "pin_resident": bool(self.pin_resident),
        }


ADAPTER_BASE_SPAN_COMMITMENT_DOMAIN: bytes = b"superalloy-adapter-base-span-v1\x00"


@dataclass(frozen=True, slots=True)
class AdapterInfoSpec:
    """Declarative metadata for a dynamic weight-patching adapter core.

    Dynamic weight-patching adapter core design (``AdapterInfo``, ``AdapterBaseSpan``,
    ``PatchBegin`` / ``PatchAccumulate`` / ``PatchCommit``, selective dirty-span restore,
    and zero-idle-VRAM transient staging) inspired by Luke Alonso (``@lukealonso``) and
    NVIDIA Hyperflare (``NVIDIA/hyperflare-inference#1676``, ``#1695``, Apache-2.0), adapted
    natively for Apple Silicon Metal 4 symbolic ``(AllocationId, byte_offset)`` rebasing and
    ``F_NOCACHE`` direct-I/O restore.
    """

    base_model_identity: str
    adapter_name: str
    source_base_core_id: bytes | str = b""
    default_scale: float = 1.0
    staging_allocation_id: int = 0
    staging_nbytes: int = 0

    def source_base_core_id_bytes(self) -> bytes:
        if not self.source_base_core_id:
            return b""
        if isinstance(self.source_base_core_id, bytes):
            return self.source_base_core_id
        return bytes.fromhex(self.source_base_core_id)

    def validate(self) -> None:
        if not self.base_model_identity or not self.base_model_identity.strip():
            raise ValueError("AdapterInfoSpec.base_model_identity must be non-empty")
        if not self.adapter_name or not self.adapter_name.strip():
            raise ValueError("AdapterInfoSpec.adapter_name must be non-empty")
        raw_id = self.source_base_core_id_bytes()
        if raw_id and len(raw_id) != 32:
            raise ValueError(
                f"AdapterInfoSpec.source_base_core_id must be 0 or 32 bytes (got {len(raw_id)})"
            )
        if not math.isfinite(self.default_scale):
            raise ValueError(f"AdapterInfoSpec.default_scale must be finite (got {self.default_scale})")
        if self.staging_allocation_id < 0 or self.staging_nbytes < 0:
            raise ValueError("AdapterInfoSpec staging_allocation_id and staging_nbytes must be >= 0")
        if (self.staging_allocation_id == 0) != (self.staging_nbytes == 0):
            raise ValueError(
                "AdapterInfoSpec staging_allocation_id and staging_nbytes must both be 0 or both non-zero"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "base_model_identity": self.base_model_identity,
            "adapter_name": self.adapter_name,
            "source_base_core_id": self.source_base_core_id_bytes().hex(),
            "default_scale": float(self.default_scale),
            "staging_allocation_id": int(self.staging_allocation_id),
            "staging_nbytes": int(self.staging_nbytes),
        }


@dataclass(frozen=True, slots=True)
class AdapterBaseSpanSpec:
    """Base-model weight byte span mutated by an adapter core."""

    base_allocation_id: int
    byte_offset: int
    byte_length: int
    base_payload_sha256: bytes | str

    def base_payload_sha256_bytes(self) -> bytes:
        if isinstance(self.base_payload_sha256, bytes):
            return self.base_payload_sha256
        return bytes.fromhex(self.base_payload_sha256)

    def validate(self) -> None:
        if self.base_allocation_id < 0:
            raise ValueError("AdapterBaseSpanSpec.base_allocation_id must be >= 0")
        if self.byte_offset < 0:
            raise ValueError("AdapterBaseSpanSpec.byte_offset must be >= 0")
        if self.byte_length <= 0:
            raise ValueError("AdapterBaseSpanSpec.byte_length must be > 0")
        if self.byte_offset + self.byte_length >= (1 << 64):
            raise ValueError("AdapterBaseSpanSpec byte_offset + byte_length overflows u64")
        sha = self.base_payload_sha256_bytes()
        if len(sha) != 32:
            raise ValueError(
                f"AdapterBaseSpanSpec.base_payload_sha256 must be 32 bytes (got {len(sha)})"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "base_allocation_id": int(self.base_allocation_id),
            "byte_offset": int(self.byte_offset),
            "byte_length": int(self.byte_length),
            "base_payload_sha256": self.base_payload_sha256_bytes().hex(),
        }


def compute_base_span_metadata_commitment(
    *,
    base_allocation_id: int,
    base_allocation_nbytes: int,
    byte_offset: int,
    byte_length: int,
    initializers: Sequence[Mapping[str, Any]],
    relocations: Sequence[Mapping[str, Any]] = (),
    is_dynamic: bool = False,
    storage_class: Any,
) -> bytes:
    """Compute the deterministic 32-byte SHA-256 metadata commitment matching
    ``superalloy_ingot::compute_base_span_metadata_commitment`` byte-for-byte with zero disk I/O.

    Rejects spans exceeding ``base_allocation_nbytes``, targeting dynamic or non-``PERSISTENT_WEIGHTS``
    allocations, or overlapping any 8-byte relocation slot ``[reloc.offset, reloc.offset + 8)``.
    """
    if is_dynamic:
        raise ValueError(
            f"adapter base span cannot target dynamic allocation id {base_allocation_id}"
        )
    sc_norm = storage_class.value if hasattr(storage_class, "value") else storage_class
    if sc_norm not in ("persistent_weights", 1):
        raise ValueError(
            f"adapter base span can only target PersistentWeights allocations "
            f"(allocation id {base_allocation_id} has storage_class={storage_class!r})"
        )
    if byte_length <= 0 or byte_offset < 0:
        raise ValueError("adapter base span requires byte_offset >= 0 and byte_length > 0")
    span_end = byte_offset + byte_length
    if span_end >= (1 << 64):
        raise ValueError("adapter base span byte_offset + byte_length overflows u64")
    if span_end > base_allocation_nbytes:
        raise ValueError(
            f"adapter base span [{byte_offset}, {span_end}) exceeds base allocation "
            f"{base_allocation_id} length {base_allocation_nbytes}"
        )

    for reloc in relocations:
        r_off = int(reloc["offset"])
        r_end = r_off + 8
        if byte_offset < r_end and r_off < span_end:
            raise ValueError(
                f"adapter base span [{byte_offset}, {span_end}) on base allocation "
                f"{base_allocation_id} overlaps 8-byte relocation slot [{r_off}, {r_end})"
            )

    overlapping: list[tuple[int, int, bytes, int]] = []
    for raw_init in initializers:
        init = raw_init.to_dict() if hasattr(raw_init, "to_dict") else raw_init
        if int(init["allocation_id"]) != base_allocation_id:
            continue
        # Canonical proto/contract shape nests payload slice under `source.slice`;
        # also accept flat dicts for backwards compatibility.
        source_obj = init.get("source")
        if isinstance(source_obj, Mapping):
            slice_obj = source_obj.get("slice")
            if not isinstance(slice_obj, Mapping):
                continue
        else:
            slice_obj = init
        raw_pid = slice_obj.get("payload_id")
        if raw_pid is None:
            pid_hex = slice_obj.get("payload_id_hex", "")
            pid = bytes.fromhex(str(pid_hex))
        elif isinstance(raw_pid, bytes):
            pid = raw_pid
        else:
            pid = bytes.fromhex(str(raw_pid))
        if len(pid) != 32:
            raise ValueError(f"initializer payload_id must be 32 bytes (got {len(pid)})")
        init_start = int(init.get("destination_offset", 0))
        init_nbytes = int(slice_obj["nbytes"])
        src_base_off = int(slice_obj.get("offset", 0))
        init_end = init_start + init_nbytes
        ov_start = max(init_start, byte_offset)
        ov_end = min(init_end, span_end)
        if ov_start < ov_end:
            rel_dst = ov_start - byte_offset
            ov_len = ov_end - ov_start
            src_off = src_base_off + (ov_start - init_start)
            overlapping.append((rel_dst, ov_len, pid, src_off))

    overlapping.sort(key=lambda item: (item[0], item[1], item[3], item[2]))

    h = hashlib.sha256()
    h.update(ADAPTER_BASE_SPAN_COMMITMENT_DOMAIN)
    h.update(
        struct.pack(
            "<IQQQ",
            base_allocation_id,
            byte_offset,
            byte_length,
            len(overlapping),
        )
    )
    for rel_dst, ov_len, pid, src_off in overlapping:
        h.update(struct.pack("<QQ", rel_dst, ov_len))
        h.update(pid)
        h.update(struct.pack("<Q", src_off))
    return h.digest()


@dataclass(slots=True)
class ServingContractSpec:
    """Complete validated ``ServingContract`` / ``PreparedContract``."""

    model_id: str
    identity: str
    vocab: VocabContract
    sampling_defaults: DefaultSamplingParameters
    vision: VisionCapacity
    frontend: FrontendContract
    cache_geometry: CacheGeometryContract
    continuation: ContinuationPoolLayout
    max_active: int
    max_sequence_tokens: int
    prefill_chunk_size: int
    page_tokens: int
    catalog: ProgramCatalog
    rebuild_manifest: RebuildManifest
    execution_abi: int = EXECUTION_ABI_VERSION
    model_contract_version: int = MODEL_CONTRACT_VERSION
    payload_format_version: int = PAYLOAD_FORMAT_VERSION
    completion_token_capacity: int = DEFAULT_COMPLETION_TOKEN_CAPACITY
    reserve_bytes: int | None = None
    embedding_tables: tuple[EmbeddingTableDesc, ...] = ()
    state_rows_per_request: int = 1
    vision_feature_slots: int = 0
    vision_features_per_request: int = 0
    core_parameters: tuple[CoreParameterSpec, ...] = ()
    speculative: SpeculativeContractSpec | None = None
    diffusion: DiffusionDeliveryContract | None = None
    adapter: AdapterInfoSpec | None = None
    adapter_base_spans: tuple[AdapterBaseSpanSpec, ...] = ()
    tiered_slabs: tuple[TieredSlabDesc, ...] = ()
    slab_staging_allocation_ids: tuple[int, ...] = ()

    def resolved_completion_token_capacity(self) -> int:
        return (
            DEFAULT_COMPLETION_TOKEN_CAPACITY
            if self.completion_token_capacity == 0
            else self.completion_token_capacity
        )

    def is_encode_only(self) -> bool:
        """Return True when the catalog has at least one program and every one is ENCODE."""
        programs = self.catalog.programs
        return bool(programs) and all(
            prog.signature.kind is ProgramKind.ENCODE for prog in programs
        )

    def has_diffusion_graphs(self) -> bool:
        return any(prog.signature.kind in DIFFUSION_PROGRAM_KINDS for prog in self.catalog.programs)

    def has_autoregressive_graphs(self) -> bool:
        return any(prog.signature.kind in TEXT_FORWARD_PROGRAM_KINDS for prog in self.catalog.programs)

    def is_diffusion_only(self) -> bool:
        return self.has_diffusion_graphs() and not self.has_autoregressive_graphs() and not self.is_encode_only()

    def is_omni(self) -> bool:
        return self.has_diffusion_graphs() and self.has_autoregressive_graphs()

    def is_adapter_core(self) -> bool:
        """Return True when this contract describes a dynamic weight-patching adapter core."""
        return self.adapter is not None

    def validate(self, storage: CoreStorage | None = None) -> None:
        if not self.model_id or not self.identity:
            raise ValueError("ServingContractSpec requires non-empty model_id and identity")
        if self.model_contract_version not in SUPPORTED_MODEL_CONTRACT_VERSIONS:
            raise ValueError(
                f"model_contract_version {self.model_contract_version} not in "
                f"{sorted(SUPPORTED_MODEL_CONTRACT_VERSIONS)}"
            )
        if self.payload_format_version != PAYLOAD_FORMAT_VERSION:
            raise ValueError(
                f"payload_format_version must be {PAYLOAD_FORMAT_VERSION}, "
                f"got {self.payload_format_version}"
            )
        encode_only = self.is_encode_only()
        has_diff_graphs = self.has_diffusion_graphs()
        diffusion_only = self.is_diffusion_only()
        adapter_core = self.is_adapter_core()
        allow_zero_kv = encode_only or diffusion_only or adapter_core

        if self.diffusion is not None or has_diff_graphs:
            if self.model_contract_version < 4:
                raise ValueError(
                    f"Diffusion contracts require model_contract_version >= 4, got {self.model_contract_version}"
                )
            if self.diffusion is None or not has_diff_graphs:
                raise ValueError(
                    "ServingContractSpec.diffusion and DIFFUSION_* programs must either both be present or both be absent"
                )
        if self.vision is None:  # type: ignore[comparison-overlap]
            raise ValueError("VisionCapacity must be non-null even for text-only cores")
        self.vision.validate()
        requires_vocab = (
            False
            if (encode_only or adapter_core)
            else (self.diffusion.requires_text_encoder if (diffusion_only and self.diffusion is not None) else True)
        )
        if self.vocab is not None:
            self.vocab.validate()
        elif requires_vocab:
            raise ValueError("VocabContract is required for this ServingContract")
        if self.sampling_defaults is not None:
            self.sampling_defaults.validate()
        elif not allow_zero_kv:
            raise ValueError(
                "DefaultSamplingParameters is required for autoregressive ServingContract"
            )
        self.frontend.validate(vision_enabled=self.vision.max_images_per_request > 0)
        if self.cache_geometry is None:  # type: ignore[comparison-overlap]
            raise ValueError("CacheGeometryContract must be non-null")
        self.cache_geometry.validate(
            encode_only=encode_only or adapter_core,
            diffusion_only=diffusion_only,
        )
        if encode_only or adapter_core:
            cont = self.continuation
            if cont.row_bytes == 0:
                if cont.regions:
                    raise ValueError(
                        "ContinuationPoolLayout regions must be empty when row_bytes == 0"
                    )
            else:
                if cont.row_bytes <= 0 or (cont.row_bytes % STATE_ALIGN_BYTES) != 0:
                    raise ValueError(
                        f"row_bytes ({cont.row_bytes}) must be a positive multiple of "
                        f"{STATE_ALIGN_BYTES}"
                    )
                seen_encode_regions: set[str] = set()
                spans_encode: list[tuple[int, int, str]] = []
                for region in cont.regions:
                    region.validate()
                    if region.name in seen_encode_regions:
                        raise ValueError(f"duplicate StateRegion name `{region.name}`")
                    seen_encode_regions.add(region.name)
                    end = region.offset_bytes + region.size_bytes
                    if end > cont.row_bytes:
                        raise ValueError(
                            f"StateRegion `{region.name}` end {end} exceeds row_bytes {cont.row_bytes}"
                        )
                    spans_encode.append((region.offset_bytes, end, region.name))
                spans_encode.sort()
                for idx in range(1, len(spans_encode)):
                    prev_start, prev_end, prev_name = spans_encode[idx - 1]
                    cur_start, _cur_end, cur_name = spans_encode[idx]
                    if cur_start < prev_end:
                        raise ValueError(
                            f"StateRegions `{prev_name}` [{prev_start}, {prev_end}) and "
                            f"`{cur_name}` [{cur_start}, {_cur_end}) overlap"
                        )
        else:
            self.continuation.validate()
        self.rebuild_manifest.validate()

        if self.max_active <= 0:
            raise ValueError("max_active must be > 0")
        if self.max_sequence_tokens <= 0:
            raise ValueError(
                f"max_sequence_tokens ({self.max_sequence_tokens}) must be > 0"
            )
        if not allow_zero_kv:
            required_min_pages = minimum_pages_for_request(
                self.page_tokens, MIN_CACHED_TOKENS_PER_REQUEST
            )
            capacity_pages = minimum_pages_for_request(
                self.page_tokens, self.max_sequence_tokens
            )
            if capacity_pages < required_min_pages:
                raise ValueError(
                    f"max_sequence_tokens ({self.max_sequence_tokens}) provides "
                    f"{capacity_pages} KV pages at page_tokens={self.page_tokens}, "
                    f"below the {required_min_pages}-page minimum for "
                    f"{MIN_CACHED_TOKENS_PER_REQUEST} tokens"
                )
        if allow_zero_kv:
            if self.prefill_chunk_size < 0:
                raise ValueError(
                    f"prefill_chunk_size ({self.prefill_chunk_size}) must be >= 0"
                )
        else:
            if self.prefill_chunk_size <= 0:
                raise ValueError("prefill_chunk_size must be > 0")
            if (
                self.max_sequence_tokens > 0
                and self.prefill_chunk_size > self.max_sequence_tokens
            ):
                raise ValueError(
                    f"prefill_chunk_size ({self.prefill_chunk_size}) must be <= "
                    f"max_sequence_tokens ({self.max_sequence_tokens})"
                )
        if not (allow_zero_kv and self.page_tokens == 0) and self.page_tokens not in VALID_PAGE_TOKENS:
            raise ValueError(
                f"page_tokens ({self.page_tokens}) not in {sorted(VALID_PAGE_TOKENS)}"
            )
        if self.page_tokens != self.cache_geometry.page_tokens:
            raise ValueError(
                f"page_tokens ({self.page_tokens}) != cache_geometry.page_tokens ({self.cache_geometry.page_tokens})"
            )
        if self.completion_token_capacity < 0:
            raise ValueError("completion_token_capacity must be >= 0")
        if self.reserve_bytes is not None and self.reserve_bytes < 0:
            raise ValueError("reserve_bytes must be >= 0")
        if self.continuation.row_bytes != self.cache_geometry.row_bytes:
            raise ValueError(
                f"continuation.row_bytes ({self.continuation.row_bytes}) != "
                f"cache_geometry.row_bytes ({self.cache_geometry.row_bytes})"
            )
        seen_emb_names: set[str] = set()
        for idx, tbl in enumerate(self.embedding_tables):
            tbl.validate()
            if tbl.id != idx:
                raise ValueError(
                    f"embedding_tables[{idx}].id ({tbl.id}) must equal positional index {idx}"
                )
            if tbl.name in seen_emb_names:
                raise ValueError(f"Duplicate EmbeddingTableDesc name: {tbl.name!r}")
            seen_emb_names.add(tbl.name)
        seen_param_names: set[str] = set()
        seen_param_indices: set[int] = set()
        for cp in self.core_parameters:
            cp.validate()
            if cp.name in seen_param_names:
                raise ValueError(f"Duplicate CoreParameterSpec name: {cp.name!r}")
            if cp.parameter_index in seen_param_indices:
                raise ValueError(f"Duplicate CoreParameterSpec parameter_index: {cp.parameter_index}")
            seen_param_names.add(cp.name)
            seen_param_indices.add(cp.parameter_index)
        if len(self.slab_staging_allocation_ids) > MAX_SLAB_STAGING_ALLOCATIONS:
            raise ValueError(
                f"slab_staging_allocation_ids has {len(self.slab_staging_allocation_ids)} entries, "
                f"exceeding ping-pong maximum of {MAX_SLAB_STAGING_ALLOCATIONS}"
            )
        initialized_alloc_ids: set[int] = set()
        if storage is not None:
            raw_inits = getattr(storage, "initializers", None)
            if raw_inits:
                for init in raw_inits:
                    aid = (
                        init.allocation_id
                        if hasattr(init, "allocation_id")
                        else init.get("allocation_id")
                    )
                    if aid is not None:
                        initialized_alloc_ids.add(int(aid))
        seen_staging_ids: set[int] = set()
        for sid in self.slab_staging_allocation_ids:
            if isinstance(sid, bool) or not isinstance(sid, int) or sid < 0 or sid > 0xFFFF_FFFF:
                raise ValueError(f"slab_staging_allocation_id must be uint32, got {sid!r}")
            if sid in seen_staging_ids:
                raise ValueError(f"Duplicate slab_staging_allocation_id: {sid}")
            seen_staging_ids.add(sid)
            if storage is not None:
                try:
                    rec = storage.get(sid)
                except KeyError as exc:
                    raise ValueError(
                        f"slab_staging_allocation_id {sid} does not exist in storage"
                    ) from exc
                if rec.sizing is not None:
                    raise ValueError(
                        f"slab_staging_allocation_id {sid} ({rec.name!r}) cannot reference a dynamic allocation"
                    )
                if (
                    rec.storage_class is StorageClass.PERSISTENT_WEIGHTS
                    or rec.payload_name is not None
                    or sid in initialized_alloc_ids
                ):
                    raise ValueError(
                        f"slab_staging_allocation_id {sid} ({rec.name!r}) cannot carry static initializers"
                    )
        if self.slab_staging_allocation_ids and not self.tiered_slabs:
            raise ValueError(
                "slab_staging_allocation_ids requires at least one entry in tiered_slabs"
            )
        seen_slab_names: set[str] = set()
        seen_slab_layers: set[int] = set()
        for idx, slab in enumerate(self.tiered_slabs):
            slab.validate()
            if slab.id != idx:
                raise ValueError(f"tiered_slabs[{idx}].id ({slab.id}) must equal index {idx}")
            if slab.name in seen_slab_names:
                raise ValueError(f"Duplicate TieredSlabDesc name: {slab.name!r}")
            if slab.layer_index in seen_slab_layers:
                raise ValueError(f"Duplicate TieredSlabDesc layer_index: {slab.layer_index}")
            seen_slab_names.add(slab.name)
            seen_slab_layers.add(slab.layer_index)
        for prog in self.catalog.programs:
            bound_param_indices: set[int] = set()
            for inp in prog.inputs:
                if inp.source is ValueSourceKind.TIERED_SLAB_SLOT:
                    if not self.tiered_slabs:
                        raise ValueError(
                            f"Program {prog.name!r} binds TIERED_SLAB_SLOT without any tiered_slabs"
                        )
                    if inp.allocation_id not in seen_staging_ids:
                        raise ValueError(
                            f"Program {prog.name!r} TIERED_SLAB_SLOT allocation {inp.allocation_id} "
                            "is not listed in slab_staging_allocation_ids"
                        )
                elif inp.source is ValueSourceKind.CORE_PARAMETER:
                    if inp.core_parameter_index not in seen_param_indices:
                        raise ValueError(
                            f"Program {prog.name!r} binds CORE_PARAMETER index "
                            f"{inp.core_parameter_index}, which is not declared in "
                            f"ServingContractSpec.core_parameters (declared: {sorted(seen_param_indices)})"
                        )
                    bound_param_indices.add(inp.core_parameter_index)
                elif inp.source in (
                    ValueSourceKind.EMBEDDING_ROWS,
                    ValueSourceKind.EMBEDDING_SCALES,
                ):
                    if not (0 <= inp.embedding_table_id < len(self.embedding_tables)):
                        raise ValueError(
                            f"Program {prog.name!r} binds {inp.source.name} for absent "
                            f"embedding_table_id {inp.embedding_table_id} "
                            f"(catalog len {len(self.embedding_tables)})"
                        )
                    if (
                        inp.source is ValueSourceKind.EMBEDDING_SCALES
                        and self.embedding_tables[inp.embedding_table_id].scale_row_bytes == 0
                    ):
                        raise ValueError(
                            f"Program {prog.name!r} binds EMBEDDING_SCALES for table "
                            f"{self.embedding_tables[inp.embedding_table_id].name!r} with scale_row_bytes == 0"
                        )
            if seen_param_indices and (
                prog.signature.kind in TEXT_FORWARD_PROGRAM_KINDS
                or (diffusion_only and prog.signature.kind is ProgramKind.DIFFUSION_DENOISE)
            ):
                missing_indices = sorted(seen_param_indices - bound_param_indices)
                if missing_indices:
                    raise ValueError(
                        f"Program {prog.name!r} (kind={prog.signature.kind.value!r}) "
                        f"is missing ValueSourceKind.CORE_PARAMETER bindings for declared "
                        f"core_parameter_index values {missing_indices} "
                        f"(bound: {sorted(bound_param_indices)}, declared: {sorted(seen_param_indices)})"
                    )
        prog_by_name = {p.name: p for p in self.catalog.programs}
        for prog in self.catalog.programs:
            if prog.signature.kind is not ProgramKind.SPECULATIVE_DRAFT:
                continue
            if not prog.name.endswith("__draft") or len(prog.name) <= len("__draft"):
                raise ValueError(
                    f"SPECULATIVE_DRAFT program {prog.name!r} name must end with '__draft'"
                )
            base_name = prog.name[: -len("__draft")]
            base_prog = prog_by_name.get(base_name)
            if base_prog is None or base_prog.signature.kind is not ProgramKind.SPECULATIVE:
                raise ValueError(
                    f"SPECULATIVE_DRAFT program {prog.name!r} has no matching SPECULATIVE "
                    f"program {base_name!r}"
                )
            if prog.signature.batch_capacity != base_prog.signature.batch_capacity:
                raise ValueError(
                    f"SPECULATIVE_DRAFT program {prog.name!r} batch_capacity "
                    f"({prog.signature.batch_capacity}) != paired SPECULATIVE {base_name!r} "
                    f"batch_capacity ({base_prog.signature.batch_capacity})"
                )
            if prog.embedding_tables or any(
                inp.source in (ValueSourceKind.EMBEDDING_ROWS, ValueSourceKind.EMBEDDING_SCALES)
                for inp in prog.inputs
            ):
                raise ValueError(
                    f"SPECULATIVE_DRAFT program {prog.name!r} must not bind EMBEDDING_ROWS/EMBEDDING_SCALES"
                )
            dt_bindings = [
                inp for inp in prog.inputs if inp.source is ValueSourceKind.DRAFT_TOKENS
            ]
            if len(dt_bindings) != 1:
                raise ValueError(
                    f"SPECULATIVE_DRAFT program {prog.name!r} must bind exactly one "
                    f"ValueSourceKind.DRAFT_TOKENS (got {len(dt_bindings)})"
                )
            verify_tokens = base_prog.signature.verify_tokens or 1
            if verify_tokens < 2:
                raise ValueError(
                    f"SPECULATIVE_DRAFT program {prog.name!r} paired SPECULATIVE {base_name!r} "
                    f"requires verify_tokens >= 2 (got {verify_tokens})"
                )
            if storage is not None:
                dt = dt_bindings[0]
                rec = storage.get(dt.allocation_id)
                required_bytes = prog.signature.batch_capacity * (verify_tokens - 1) * 4
                avail_bytes = rec.nbytes - dt.byte_offset
                if rec.sizing is not None or avail_bytes < required_bytes:
                    raise ValueError(
                        f"SPECULATIVE_DRAFT program {prog.name!r} DRAFT_TOKENS allocation "
                        f"{rec.name!r} available bytes ({avail_bytes}) < required ({required_bytes})"
                    )
        if self.diffusion is not None:
            self._validate_diffusion_contract(storage)
        external_alloc_ids: set[int] = set()
        if self.adapter is not None:
            self.adapter.validate()
            if self.diffusion is not None:
                raise ValueError("adapter core cannot declare DiffusionDeliveryContract")
            if self.catalog.tensor_descriptors:
                raise ValueError(
                    f"adapter core cannot declare TensorDescriptors (got {len(self.catalog.tensor_descriptors)})"
                )
            if not self.adapter_base_spans:
                raise ValueError("adapter core must declare at least one AdapterBaseSpanSpec")
            if not self.catalog.programs:
                raise ValueError("adapter core must declare at least one patch program")
            spans_by_alloc: dict[int, list[tuple[int, int]]] = {}
            for span in self.adapter_base_spans:
                span.validate()
                external_alloc_ids.add(span.base_allocation_id)
                spans_by_alloc.setdefault(span.base_allocation_id, []).append(
                    (span.byte_offset, span.byte_offset + span.byte_length)
                )
            for base_alloc_id, spans in spans_by_alloc.items():
                spans.sort()
                for idx in range(1, len(spans)):
                    if spans[idx][0] < spans[idx - 1][1]:
                        raise ValueError(
                            f"overlapping or duplicate AdapterBaseSpan on base_allocation_id "
                            f"{base_alloc_id}: {spans[idx - 1]} overlaps {spans[idx]}"
                        )
            if self.adapter.staging_allocation_id:
                if self.adapter.staging_allocation_id in external_alloc_ids:
                    raise ValueError(
                        f"AdapterInfoSpec.staging_allocation_id ({self.adapter.staging_allocation_id}) "
                        "collides with a base_allocation_id in adapter_base_spans"
                    )
                external_alloc_ids.add(self.adapter.staging_allocation_id)
            if storage is not None:
                for alloc in storage.exportable_allocations():
                    if alloc.relocations:
                        raise ValueError(
                            f"adapter local allocation {alloc.name!r} (id={alloc.id}) cannot "
                            f"declare relocations (got {len(alloc.relocations)})"
                        )
                    if alloc.id in external_alloc_ids:
                        raise ValueError(
                            f"adapter local allocation {alloc.name!r} (id={alloc.id}) collides with "
                            "a base_allocation_id or staging_allocation_id"
                        )
            target_phases: dict[str, list[ProgramKind]] = {}
            for prog in self.catalog.programs:
                if prog.signature.kind not in PATCH_PROGRAM_KINDS:
                    raise ValueError(
                        f"adapter core program {prog.name!r} must use a patch ProgramKind "
                        f"(got {prog.signature.kind.value!r})"
                    )
                target_phases.setdefault(prog.signature.patch_target, []).append(prog.signature.kind)
            for target, phases in target_phases.items():
                label = target if target else "<ungrouped>"
                saw_begin = False
                saw_commit = False
                for kind in phases:
                    if kind is ProgramKind.PATCH_BEGIN:
                        if saw_begin:
                            raise ValueError(
                                f"adapter patch_target {label!r} declares duplicate PATCH_BEGIN"
                            )
                        if saw_commit:
                            raise ValueError(
                                f"adapter patch_target {label!r} declares PATCH_BEGIN after PATCH_COMMIT"
                            )
                        saw_begin = True
                    elif kind is ProgramKind.PATCH_ACCUMULATE:
                        if not saw_begin:
                            raise ValueError(
                                f"adapter patch_target {label!r} declares PATCH_ACCUMULATE without preceding PATCH_BEGIN"
                            )
                        if saw_commit:
                            raise ValueError(
                                f"adapter patch_target {label!r} declares PATCH_ACCUMULATE after PATCH_COMMIT"
                            )
                    elif kind is ProgramKind.PATCH_COMMIT:
                        if not saw_begin:
                            raise ValueError(
                                f"adapter patch_target {label!r} declares PATCH_COMMIT without matching PATCH_BEGIN"
                            )
                        if saw_commit:
                            raise ValueError(
                                f"adapter patch_target {label!r} declares duplicate PATCH_COMMIT"
                            )
                        saw_commit = True
                if not saw_begin or not saw_commit:
                    raise ValueError(
                        f"adapter patch_target {label!r} must pair PATCH_BEGIN and PATCH_COMMIT "
                        f"(saw_begin={saw_begin}, saw_commit={saw_commit})"
                    )
        else:
            if self.adapter_base_spans:
                raise ValueError("non-adapter core cannot declare adapter_base_spans")
            for prog in self.catalog.programs:
                if prog.signature.kind in PATCH_PROGRAM_KINDS:
                    raise ValueError(
                        f"non-adapter core cannot declare patch program {prog.name!r}"
                    )
        if self.speculative is not None:
            self.speculative.validate(
                completion_token_capacity=self.resolved_completion_token_capacity(),
                vocabulary=self.vocab.vocabulary if self.vocab is not None else 0,
            )
        if storage is not None:
            self.catalog.validate(
                storage,
                embedding_table_count=len(self.embedding_tables),
                external_allocation_ids=external_alloc_ids,
            )
        else:
            for prog in self.catalog.programs:
                for tbl_idx in prog.embedding_tables:
                    if not self.embedding_tables or not (0 <= tbl_idx < len(self.embedding_tables)):
                        raise ValueError(
                            f"Program {prog.name!r} embedding_table index {tbl_idx} out of bounds"
                        )

    def _validate_diffusion_contract(self, storage: CoreStorage | None) -> None:
        diff = self.diffusion
        assert diff is not None
        diff.validate(max_active=self.max_active, row_bytes=self.continuation.row_bytes)
        has_visual = diff.modality in (
            MediaModality.IMAGE,
            MediaModality.VIDEO,
            MediaModality.AUDIO_VIDEO,
        )
        has_audio = diff.modality in (MediaModality.AUDIO, MediaModality.AUDIO_VIDEO)
        uses_ref_media = diff.supports_edits or diff.max_reference_media > 0
        if uses_ref_media:
            min_refs = max(diff.max_reference_media, 1)
            if self.vision.max_images_per_request < min_refs:
                raise ValueError(
                    f"VisionCapacity.max_images_per_request ({self.vision.max_images_per_request}) "
                    f"must be >= max_reference_media ({min_refs})"
                )
            min_slots = self.max_active * min_refs
            if self.vision_feature_slots < min_slots:
                raise ValueError(
                    f"vision_feature_slots ({self.vision_feature_slots}) must be >= "
                    f"max_active * max_reference_media ({min_slots})"
                )
            if not any(p.signature.kind is ProgramKind.VISION for p in self.catalog.programs):
                raise ValueError("Diffusion edits/reference media require at least one VISION program")

        if storage is not None:
            state_allocs = [
                a
                for a in storage.exportable_allocations()
                if a.sizing is not None and a.sizing.group is DynamicCapacityGroup.STATE_ROWS
            ]
            if not state_allocs:
                raise ValueError("Diffusion core requires at least one STATE_ROWS dynamic allocation")
            for alloc in state_allocs:
                if alloc.sizing is not None and (alloc.sizing.maximum is None or alloc.sizing.maximum <= 0):
                    raise ValueError(
                        f"Diffusion STATE_ROWS allocation {alloc.name!r} requires explicit maximum > 0"
                    )

        num_buckets = len(diff.buckets)
        encode_cov = [False] * num_buckets
        denoise_cov = [False] * num_buckets
        decode_cov = [False] * num_buckets

        for prog in self.catalog.programs:
            kind = prog.signature.kind
            b_idx = prog.signature.media_bucket_index
            if kind not in DIFFUSION_PROGRAM_KINDS:
                if b_idx is not None:
                    raise ValueError(
                        f"Non-diffusion program {prog.name!r} must not set media_bucket_index"
                    )
                continue
            if b_idx is not None and not (0 <= b_idx < num_buckets):
                raise ValueError(
                    f"Program {prog.name!r} media_bucket_index ({b_idx}) out of bounds (len {num_buckets})"
                )
            sources = {inp.source for inp in prog.inputs}
            if b_idx is None:
                if (
                    ValueSourceKind.DIFFUSION_BUCKET_INDEX not in sources
                    or ValueSourceKind.DIFFUSION_DIMS not in sources
                ):
                    raise ValueError(
                        f"Dynamic-bucket diffusion program {prog.name!r} must bind both "
                        "DIFFUSION_BUCKET_INDEX and DIFFUSION_DIMS"
                    )
                covered = list(range(num_buckets))
            else:
                covered = [b_idx]

            if kind is ProgramKind.DIFFUSION_ENCODE:
                if ValueSourceKind.IMAGE_TENSOR in sources:
                    raise ValueError(
                        f"DIFFUSION_ENCODE program {prog.name!r} must not bind IMAGE_TENSOR directly"
                    )
                if ValueSourceKind.DIFFUSION_SEED not in sources:
                    raise ValueError(f"DIFFUSION_ENCODE program {prog.name!r} must bind DIFFUSION_SEED")
                if diff.requires_text_encoder and (
                    ValueSourceKind.PROMPT_TOKEN not in sources
                    or ValueSourceKind.QUERY_LENGTH not in sources
                ):
                    raise ValueError(
                        f"DIFFUSION_ENCODE program {prog.name!r} requires PROMPT_TOKEN and QUERY_LENGTH"
                    )
                if diff.supports_negative_prompt and (
                    ValueSourceKind.NEGATIVE_PROMPT_TOKEN not in sources
                    or ValueSourceKind.NEGATIVE_QUERY_LENGTH not in sources
                ):
                    raise ValueError(
                        f"DIFFUSION_ENCODE program {prog.name!r} requires NEGATIVE_PROMPT_TOKEN and NEGATIVE_QUERY_LENGTH"
                    )
                if uses_ref_media:
                    if ValueSourceKind.IMAGE_FEATURE_SLOT not in sources:
                        raise ValueError(
                            f"DIFFUSION_ENCODE program {prog.name!r} must bind IMAGE_FEATURE_SLOT"
                        )
                    if (
                        diff.max_reference_media > 1
                        and ValueSourceKind.REFERENCE_MEDIA_META not in sources
                    ):
                        raise ValueError(
                            f"DIFFUSION_ENCODE program {prog.name!r} must bind REFERENCE_MEDIA_META"
                        )
                for c in covered:
                    encode_cov[c] = True
            elif kind is ProgramKind.DIFFUSION_DENOISE:
                if (
                    ValueSourceKind.DIFFUSION_STEP_INDEX not in sources
                    or ValueSourceKind.DIFFUSION_STEP_COUNT not in sources
                ):
                    raise ValueError(
                        f"DIFFUSION_DENOISE program {prog.name!r} must bind DIFFUSION_STEP_INDEX and DIFFUSION_STEP_COUNT"
                    )
                for c in covered:
                    denoise_cov[c] = True
            elif kind is ProgramKind.DIFFUSION_DECODE:
                if has_visual:
                    vis_bindings = [
                        inp for inp in prog.inputs if inp.source is ValueSourceKind.MEDIA_OUTPUT_BYTES
                    ]
                    if not vis_bindings:
                        raise ValueError(
                            f"DIFFUSION_DECODE program {prog.name!r} must bind MEDIA_OUTPUT_BYTES"
                        )
                    if storage is not None:
                        req_bytes = max(diff.buckets[c].visual_output_bytes for c in covered) * prog.signature.batch_capacity
                        rec = storage.get(vis_bindings[0].allocation_id)
                        if (
                            rec.sizing is not None
                            or rec.storage_class is not StorageClass.RETAINED_STORAGE
                            or rec.alignment < STATE_ALIGN_BYTES
                            or (rec.nbytes - vis_bindings[0].byte_offset) < req_bytes
                        ):
                            raise ValueError(
                                f"DIFFUSION_DECODE program {prog.name!r} MEDIA_OUTPUT_BYTES allocation "
                                f"{rec.name!r} fails static retained-storage size/alignment check"
                            )
                if has_audio:
                    aud_bindings = [
                        inp for inp in prog.inputs if inp.source is ValueSourceKind.AUDIO_OUTPUT_BYTES
                    ]
                    if not aud_bindings:
                        raise ValueError(
                            f"DIFFUSION_DECODE program {prog.name!r} must bind AUDIO_OUTPUT_BYTES"
                        )
                    if storage is not None:
                        req_bytes = max(diff.buckets[c].audio_output_bytes for c in covered) * prog.signature.batch_capacity
                        rec = storage.get(aud_bindings[0].allocation_id)
                        if (
                            rec.sizing is not None
                            or rec.storage_class is not StorageClass.RETAINED_STORAGE
                            or rec.alignment < STATE_ALIGN_BYTES
                            or (rec.nbytes - aud_bindings[0].byte_offset) < req_bytes
                        ):
                            raise ValueError(
                                f"DIFFUSION_DECODE program {prog.name!r} AUDIO_OUTPUT_BYTES allocation "
                                f"{rec.name!r} fails static retained-storage size/alignment check"
                            )
                for c in covered:
                    decode_cov[c] = True

        for idx, b in enumerate(diff.buckets):
            if not (encode_cov[idx] and denoise_cov[idx] and decode_cov[idx]):
                raise ValueError(
                    f"MediaBucketSpec[{idx}] {b.label!r} missing diffusion triad coverage "
                    f"(encode={encode_cov[idx]}, denoise={denoise_cov[idx]}, decode={decode_cov[idx]})"
                )

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "identity": self.identity,
            "execution_abi": self.execution_abi,
            "model_contract_version": self.model_contract_version,
            "payload_format_version": self.payload_format_version,
            "vocab": self.vocab.to_dict() if self.vocab is not None else None,
            "sampling_defaults": (
                {
                    "temperature": self.sampling_defaults.temperature,
                    "top_p": self.sampling_defaults.top_p,
                    "top_k": self.sampling_defaults.top_k,
                    "min_p": self.sampling_defaults.min_p,
                    "repetition_penalty": self.sampling_defaults.repetition_penalty,
                    "presence_penalty": self.sampling_defaults.presence_penalty,
                    "frequency_penalty": self.sampling_defaults.frequency_penalty,
                    "temperature_bounds": (
                        {
                            "min": self.sampling_defaults.temperature_bounds.minimum,
                            "max": self.sampling_defaults.temperature_bounds.maximum,
                        }
                        if self.sampling_defaults.temperature_bounds is not None
                        else None
                    ),
                }
                if self.sampling_defaults is not None
                else None
            ),
            "vision": {
                "feature_slots": self.vision_feature_slots,
                "features_per_request": self.vision_features_per_request,
                "max_images": self.vision.max_images_per_request,
                "patches_per_feature": self.vision.patches_per_feature,
                "patch_capacities": list(self.vision.patch_capacities),
                "patch_size": self.vision.patch_size,
                "image_token_id": self.vision.image_token_id,
                "image_newline_token_id": self.vision.image_newline_token_id,
                "image_end_token_id": self.vision.image_end_token_id,
            },
            "frontend": self.frontend.to_dict(),
            "cache_geometry": self.cache_geometry.to_dict(),
            "continuation": {
                "total_rows": self.continuation.total_rows,
                "execution_rows": self.continuation.execution_rows,
                "snapshot_rows": self.continuation.snapshot_rows,
                "row_bytes": self.continuation.row_bytes,
                "state_rows_per_request": self.state_rows_per_request,
                "regions": [
                    {
                        "name": r.name,
                        "offset_bytes": r.offset_bytes,
                        "size_bytes": r.size_bytes,
                    }
                    for r in self.continuation.regions
                ],
            },
            "max_active": self.max_active,
            "max_sequence_tokens": self.max_sequence_tokens,
            "prefill_chunk_size": self.prefill_chunk_size,
            "page_tokens": self.page_tokens,
            "completion_token_capacity": self.resolved_completion_token_capacity(),
            "reserve_bytes": self.reserve_bytes,
            "embedding_tables": [t.to_dict() for t in self.embedding_tables],
            "graphs": [p.to_dict() for p in self.catalog.programs],
            "startup_tuning": [
                {
                    "name": st.name,
                    "output_allocations": list(st.output_allocations),
                    "status_allocation_id": st.status_allocation_id,
                    "status_offset": st.status_offset,
                }
                for st in self.catalog.startup_tuning
            ],
            "tensors": [td.to_dict() for td in self.catalog.tensor_descriptors],
            "core_parameters": [cp.to_dict() for cp in self.core_parameters],
            "speculative": (
                self.speculative.to_dict() if self.speculative is not None else None
            ),
            "diffusion": (
                self.diffusion.to_dict() if self.diffusion is not None else None
            ),
            "adapter": self.adapter.to_dict() if self.adapter is not None else None,
            "adapter_base_spans": [s.to_dict() for s in self.adapter_base_spans],
            "tiered_slabs": [s.to_dict() for s in self.tiered_slabs],
            "slab_staging_allocation_ids": list(self.slab_staging_allocation_ids),
            "rebuild_manifest": self.rebuild_manifest.to_dict(),
        }

    def to_protobuf_bytes(self) -> bytes:
        """Encode deterministic Protobuf wire bytes matching ``ingot/proto/runtime_core.proto``."""
        self.validate()
        return encode_serving_contract_pb(self)


# ---------------------------------------------------------------------------
# Pure-Python deterministic Protobuf3 wire encoder (1:1 with runtime_core.proto)
# ---------------------------------------------------------------------------


def _pb_varint(val: int) -> bytes:
    if val < 0:
        val &= (1 << 64) - 1
    out = bytearray()
    while True:
        byte = val & 0x7F
        val >>= 7
        if val:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return bytes(out)


def _pb_zigzag(val: int) -> int:
    return (val << 1) ^ (val >> 63)


def _pb_tag(field_no: int, wire_type: int) -> bytes:
    return _pb_varint((field_no << 3) | wire_type)


def _pb_uint(field_no: int, val: int, *, emit_zero: bool = False) -> bytes:
    if val == 0 and not emit_zero:
        return b""
    return _pb_tag(field_no, 0) + _pb_varint(val)


def _pb_sint(field_no: int, val: int) -> bytes:
    if val == 0:
        return b""
    return _pb_tag(field_no, 0) + _pb_varint(_pb_zigzag(val))


def _pb_float(field_no: int, val: float, *, emit_zero: bool = False) -> bytes:
    if val == 0.0 and not emit_zero:
        return b""
    return _pb_tag(field_no, 5) + struct.pack("<f", float(val))


def _pb_bytes(field_no: int, payload: bytes, *, emit_empty: bool = False) -> bytes:
    if not payload and not emit_empty:
        return b""
    return _pb_tag(field_no, 2) + _pb_varint(len(payload)) + payload


def _pb_string(field_no: int, text: str) -> bytes:
    if not text:
        return b""
    return _pb_bytes(field_no, text.encode("utf-8"))


def _encode_vocab_pb(v: VocabContract) -> bytes:
    buf = bytearray()
    buf += _pb_uint(1, v.vocabulary)
    buf += _pb_uint(2, v.input_vocabulary)
    if v.eos_token_ids:
        packed = b"".join(_pb_varint(x) for x in v.eos_token_ids)
        buf += _pb_bytes(3, packed)
    if v.rejected_tokens:
        packed = b"".join(_pb_varint(x) for x in v.rejected_tokens)
        buf += _pb_bytes(4, packed)
    return bytes(buf)


def _encode_sampling_pb(s: DefaultSamplingParameters) -> bytes:
    buf = bytearray()
    buf += _pb_float(2, s.temperature)
    buf += _pb_uint(3, s.top_k)
    buf += _pb_float(4, s.top_p)
    buf += _pb_float(5, s.min_p)
    buf += _pb_float(6, s.repetition_penalty)
    buf += _pb_float(7, s.presence_penalty)
    buf += _pb_float(8, s.frequency_penalty)
    if s.temperature_bounds is not None:
        t_range = _pb_float(1, s.temperature_bounds.minimum, emit_zero=True) + _pb_float(
            2, s.temperature_bounds.maximum, emit_zero=True
        )
        ranges = _pb_bytes(1, t_range)
        buf += _pb_bytes(9, ranges)
    return bytes(buf)


def _encode_vision_pb(contract: ServingContractSpec) -> bytes:
    v = contract.vision
    buf = bytearray()
    buf += _pb_uint(1, contract.vision_feature_slots)
    buf += _pb_uint(2, contract.vision_features_per_request)
    buf += _pb_uint(3, v.max_images_per_request)
    buf += _pb_uint(4, v.patches_per_feature)
    if v.patch_capacities:
        packed = b"".join(_pb_varint(x) for x in v.patch_capacities)
        buf += _pb_bytes(5, packed)
    buf += _pb_uint(6, v.patch_size)
    buf += _pb_uint(7, v.image_token_id)
    buf += _pb_uint(8, v.image_newline_token_id)
    buf += _pb_uint(9, v.image_end_token_id)
    return bytes(buf)


def _encode_frontend_pb(fe: FrontendContract) -> bytes:
    buf = bytearray()
    if fe.tools is not None:
        tbuf = (
            _pb_uint(1, int(fe.tools.kind))
            + _pb_uint(2, fe.tools.wrapping_newlines)
            + _pb_string(3, fe.tools.tag_separator)
            + _pb_string(4, fe.tools.call_open)
            + _pb_string(5, fe.tools.call_close)
            + _pb_string(6, fe.tools.block_open)
            + _pb_string(7, fe.tools.block_close)
            + _pb_string(8, fe.tools.key_open)
            + _pb_string(9, fe.tools.key_close)
            + _pb_string(10, fe.tools.value_open)
            + _pb_string(11, fe.tools.value_close)
        )
        buf += _pb_bytes(1, tbuf)
    if fe.reasoning is not None:
        rbuf = bytearray()
        rbuf += _pb_uint(1, int(fe.reasoning.kind))
        rbuf += _pb_string(2, fe.reasoning.open_tag)
        rbuf += _pb_string(3, fe.reasoning.close_tag)
        rbuf += _pb_uint(4, fe.reasoning.wrapping_newlines)
        for marker in fe.reasoning.terminal_markers:
            rbuf += _pb_string(5, marker)
        buf += _pb_bytes(2, bytes(rbuf))
    if fe.image_preprocessor is not None:
        buf += _pb_uint(3, int(fe.image_preprocessor), emit_zero=True)
    if fe.image_layout is not None:
        buf += _pb_uint(4, int(fe.image_layout), emit_zero=True)
    buf += _pb_uint(5, fe.position_dimensions)
    buf += _pb_string(6, fe.assistant_marker)
    for marker in fe.message_end_markers:
        buf += _pb_string(7, marker)
    for effort in fe.supported_reasoning_efforts:
        buf += _pb_string(8, effort)
    buf += _pb_string(9, fe.default_reasoning_effort)
    return bytes(buf)


def _encode_cache_geometry_pb(cg: CacheGeometryContract) -> bytes:
    buf = bytearray()
    buf += _pb_uint(1, cg.page_tokens)
    for plane in cg.planes:
        pbuf = _pb_string(1, plane.name) + _pb_uint(2, plane.unit_bytes)
        buf += _pb_bytes(2, pbuf)
    buf += _pb_string(3, cg.row_plane_name)
    buf += _pb_uint(4, cg.row_bytes)
    return bytes(buf)


def _encode_continuation_pb(
    layout: ContinuationPoolLayout, state_rows_per_request: int
) -> bytes:
    buf = bytearray()
    buf += _pb_uint(1, layout.row_bytes)
    for reg in layout.regions:
        rbuf = (
            _pb_string(1, reg.name)
            + _pb_uint(2, reg.offset_bytes)
            + _pb_uint(3, reg.size_bytes)
        )
        buf += _pb_bytes(2, rbuf)
    buf += _pb_uint(3, state_rows_per_request)
    return bytes(buf)


def _encode_graph_pb(prog: RecordedProgram) -> bytes:
    sig = prog.signature
    buf = bytearray()
    buf += _pb_string(1, sig.name)
    buf += _pb_uint(2, _PROGRAM_KIND_TO_PROTO[sig.kind])
    buf += _pb_uint(3, sig.batch_capacity)
    buf += _pb_uint(4, sig.token_capacity)
    buf += _pb_uint(5, sig.prefill_capacity)
    if sig.draft_tokens is not None:
        buf += _pb_uint(6, sig.draft_tokens, emit_zero=True)
    if sig.verify_tokens is not None:
        buf += _pb_uint(7, sig.verify_tokens, emit_zero=True)
    buf += _pb_uint(8, sig.packed_token_capacity)
    buf += _pb_uint(9, sig.state_rows_per_request)
    for inp in prog.inputs:
        ibuf = (
            _pb_uint(1, inp.allocation_id)
            + _pb_uint(2, inp.byte_offset)
            + _pb_uint(3, int(inp.source))
            + _pb_uint(4, int(inp.indexing))
            + _pb_sint(5, inp.value_offset)
            + _pb_sint(6, inp.padding)
            + _pb_uint(
                7,
                inp.core_parameter_index,
                emit_zero=(inp.source is ValueSourceKind.CORE_PARAMETER),
            )
            + _pb_uint(
                8,
                inp.embedding_table_id,
                emit_zero=(
                    inp.source
                    in (ValueSourceKind.EMBEDDING_ROWS, ValueSourceKind.EMBEDDING_SCALES)
                ),
            )
        )
        buf += _pb_bytes(10, ibuf)
    for acc in prog.state_accesses:
        abuf = (
            _pb_uint(1, acc.allocation_id)
            + _pb_uint(2, acc.offset_bytes)
            + _pb_uint(3, acc.stride_bytes)
            + _pb_uint(4, acc.nbytes)
            + _pb_uint(5, int(acc.access))
        )
        buf += _pb_bytes(11, abuf)
    if prog.embedding_tables:
        packed = b"".join(_pb_varint(t) for t in prog.embedding_tables)
        buf += _pb_bytes(13, packed)
    # Emit deduplicated arg_bindings across ALL ops in the program for wire-level relocation auditing.
    seen_bindings: set[tuple[int, int, int | None, int, int | None]] = set()
    for op in prog.ops:
        for b in op.bindings:
            bkey = (b.slot, int(b.kind), b.allocation_id, b.byte_offset, b.tensor_desc_id)
            if bkey in seen_bindings:
                continue
            seen_bindings.add(bkey)
            bbuf = bytearray()
            bbuf += _pb_uint(1, b.slot)
            if b.kind is ArgBindingKind.BUFFER_OFFSET and b.allocation_id is not None:
                ao = _pb_uint(1, b.allocation_id) + _pb_uint(2, b.byte_offset)
                bbuf += _pb_bytes(2, ao, emit_empty=True)
            elif b.kind is ArgBindingKind.TENSOR_DESC and b.tensor_desc_id is not None:
                bbuf += _pb_uint(3, b.tensor_desc_id)
            buf += _pb_bytes(15, bytes(bbuf))
    if sig.media_bucket_index is not None:
        buf += _pb_uint(16, sig.media_bucket_index, emit_zero=True)
    buf += _pb_string(17, sig.patch_target)
    return bytes(buf)


def _encode_tensor_desc_pb(td: TensorDescRecord) -> bytes:
    buf = bytearray()
    buf += _pb_uint(1, td.id)
    buf += _pb_string(2, td.name)
    buf += _pb_uint(3, _TENSOR_DTYPE_TO_PROTO.get(td.dtype.lower(), 0))
    buf += _pb_uint(4, td.rank)
    if td.dimensions:
        buf += _pb_bytes(5, b"".join(_pb_varint(d) for d in td.dimensions))
    if td.strides:
        buf += _pb_bytes(6, b"".join(_pb_varint(s) for s in td.strides))
    buf += _pb_uint(7, td.data_allocation_id)
    buf += _pb_uint(8, td.data_byte_offset)
    if td.scale_plane is not None:
        sp = (
            _pb_uint(1, td.scale_plane.scale_allocation_id)
            + _pb_uint(2, td.scale_plane.scale_byte_offset)
            + _pb_uint(3, td.scale_plane.scale_row_stride_bytes)
            + _pb_uint(4, td.scale_plane.block_size)
        )
        buf += _pb_bytes(9, sp)
    return bytes(buf)


def encode_serving_contract_pb(contract: ServingContractSpec) -> bytes:
    """Serialize ``ServingContractSpec`` into Protobuf3 bytes for ``superalloy.runtime.ServingContract``."""
    buf = bytearray()
    buf += _pb_string(1, contract.model_id)
    buf += _pb_string(2, contract.identity)
    buf += _pb_uint(3, contract.execution_abi)
    buf += _pb_uint(4, contract.model_contract_version)
    buf += _pb_uint(5, contract.payload_format_version)
    if contract.vocab is not None:
        buf += _pb_bytes(6, _encode_vocab_pb(contract.vocab), emit_empty=True)
    if contract.sampling_defaults is not None:
        buf += _pb_bytes(
            7, _encode_sampling_pb(contract.sampling_defaults), emit_empty=True
        )
    # Field 8 (vision) MUST always be emitted non-null even when all zeros!
    buf += _pb_bytes(8, _encode_vision_pb(contract), emit_empty=True)
    buf += _pb_bytes(9, _encode_frontend_pb(contract.frontend), emit_empty=True)
    buf += _pb_bytes(10, _encode_cache_geometry_pb(contract.cache_geometry), emit_empty=True)
    buf += _pb_bytes(
        11,
        _encode_continuation_pb(contract.continuation, contract.state_rows_per_request),
        emit_empty=True,
    )
    buf += _pb_uint(12, contract.max_active)
    buf += _pb_uint(13, contract.max_sequence_tokens)
    buf += _pb_uint(14, contract.prefill_chunk_size)
    buf += _pb_uint(15, contract.page_tokens)
    buf += _pb_uint(16, contract.resolved_completion_token_capacity())
    if contract.reserve_bytes is not None:
        buf += _pb_uint(17, contract.reserve_bytes, emit_zero=True)
    for tbl in contract.embedding_tables:
        tbuf = bytearray()
        tbuf += _pb_uint(1, tbl.id)
        tbuf += _pb_string(2, tbl.name)
        tbuf += _pb_uint(3, tbl.rows)
        tbuf += _pb_uint(4, tbl.embedding_width)
        tbuf += _pb_uint(5, tbl.scale_block)
        tbuf += _pb_uint(6, tbl.row_bytes)
        tbuf += _pb_uint(7, tbl.scale_row_bytes)
        tbuf += _pb_uint(8, tbl.ngram_max_order)
        if tbl.hash_multipliers:
            tbuf += _pb_bytes(9, b"".join(_pb_varint(int(m)) for m in tbl.hash_multipliers))
        if tbl.head_vocab_sizes:
            tbuf += _pb_bytes(10, b"".join(_pb_varint(int(s)) for s in tbl.head_vocab_sizes))
        if tbl.head_offsets:
            tbuf += _pb_bytes(11, b"".join(_pb_varint(int(o)) for o in tbl.head_offsets))
        tbuf += _pb_string(12, tbl.canonical_map_asset)
        tbuf += _pb_string(13, tbl.shard_filename)
        sha_raw = tbl.shard_sha256_bytes()
        if sha_raw:
            tbuf += _pb_bytes(14, sha_raw)
        buf += _pb_bytes(18, bytes(tbuf))
    for prog in contract.catalog.programs:
        buf += _pb_bytes(19, _encode_graph_pb(prog))
    for st in contract.catalog.startup_tuning:
        sbuf = bytearray()
        sbuf += _pb_string(1, st.name)
        if st.output_allocations:
            sbuf += _pb_bytes(2, b"".join(_pb_varint(a) for a in st.output_allocations))
        sbuf += _pb_uint(3, st.status_allocation_id)
        sbuf += _pb_uint(4, st.status_offset)
        buf += _pb_bytes(20, bytes(sbuf))
    for td in contract.catalog.tensor_descriptors:
        buf += _pb_bytes(21, _encode_tensor_desc_pb(td))
    for cp in contract.core_parameters:
        buf += _pb_bytes(22, _encode_core_parameter_pb(cp), emit_empty=True)
    if contract.speculative is not None:
        buf += _pb_bytes(23, _encode_speculative_pb(contract.speculative), emit_empty=True)
    if contract.diffusion is not None:
        buf += _pb_bytes(24, _encode_diffusion_pb(contract.diffusion), emit_empty=True)
    if contract.adapter is not None:
        buf += _pb_bytes(25, _encode_adapter_info_pb(contract.adapter), emit_empty=True)
    for span in contract.adapter_base_spans:
        buf += _pb_bytes(26, _encode_adapter_base_span_pb(span), emit_empty=True)
    for slab in contract.tiered_slabs:
        sbuf = bytearray()
        sbuf += _pb_uint(1, slab.id)
        sbuf += _pb_string(2, slab.name)
        sbuf += _pb_uint(3, slab.layer_index)
        sbuf += _pb_uint(4, slab.byte_length)
        sbuf += _pb_uint(5, slab.data_offset)
        sbuf += _pb_string(6, slab.shard_filename)
        sha_raw = slab.shard_sha256_bytes()
        if sha_raw:
            sbuf += _pb_bytes(7, sha_raw)
        if slab.pin_resident:
            sbuf += _pb_uint(8, 1)
        buf += _pb_bytes(27, bytes(sbuf))
    if contract.slab_staging_allocation_ids:
        packed = b"".join(_pb_varint(int(x)) for x in contract.slab_staging_allocation_ids)
        buf += _pb_bytes(28, packed)
    return bytes(buf)


def _encode_adapter_info_pb(info: AdapterInfoSpec) -> bytes:
    buf = bytearray()
    buf += _pb_string(1, info.base_model_identity)
    buf += _pb_string(2, info.adapter_name)
    raw_id = info.source_base_core_id_bytes()
    if raw_id:
        buf += _pb_bytes(3, raw_id)
    buf += _pb_float(4, info.default_scale)
    buf += _pb_uint(5, info.staging_allocation_id)
    buf += _pb_uint(6, info.staging_nbytes)
    return bytes(buf)


def _encode_adapter_base_span_pb(span: AdapterBaseSpanSpec) -> bytes:
    buf = bytearray()
    buf += _pb_uint(1, span.base_allocation_id)
    buf += _pb_uint(2, span.byte_offset)
    buf += _pb_uint(3, span.byte_length)
    buf += _pb_bytes(4, span.base_payload_sha256_bytes())
    return bytes(buf)


def _encode_core_parameter_pb(cp: CoreParameterSpec) -> bytes:
    buf = bytearray()
    buf += _pb_string(1, cp.name)
    buf += _pb_float(2, cp.default_value, emit_zero=True)
    buf += _pb_float(3, cp.min_value, emit_zero=True)
    buf += _pb_float(4, cp.max_value, emit_zero=True)
    if cp.affects_prefix_cache:
        buf += _pb_uint(5, 1)
    buf += _pb_uint(6, cp.parameter_index)
    return bytes(buf)


def _encode_speculative_pb(spec: SpeculativeContractSpec) -> bytes:
    buf = bytearray()
    buf += _pb_string(1, spec.normalized_method)
    buf += _pb_uint(2, spec.draft_tokens)
    buf += _pb_uint(3, spec.ring_entries)
    if spec.target_layer_ids:
        packed = b"".join(_pb_varint(int(x)) for x in spec.target_layer_ids)
        buf += _pb_bytes(4, packed)
    buf += _pb_string(5, spec.normalized_ple_storage)
    buf += _pb_uint(6, spec.valid_vocabulary)
    return bytes(buf)


def _encode_iteration_bounds_pb(bounds: IterationBounds) -> bytes:
    return (
        _pb_uint(1, bounds.min_steps)
        + _pb_uint(2, bounds.default_steps)
        + _pb_uint(3, bounds.max_steps)
    )


def _encode_media_bucket_pb(bucket: MediaBucketSpec) -> bytes:
    buf = bytearray()
    buf += _pb_uint(1, bucket.bucket_index)
    buf += _pb_string(2, bucket.label)
    buf += _pb_uint(3, bucket.width)
    buf += _pb_uint(4, bucket.height)
    buf += _pb_uint(5, bucket.frames)
    buf += _pb_uint(6, bucket.fps_numerator)
    buf += _pb_uint(7, bucket.fps_denominator)
    buf += _pb_uint(8, bucket.audio_sample_rate_hz)
    buf += _pb_uint(9, bucket.audio_channels)
    buf += _pb_uint(10, bucket.audio_samples)
    buf += _pb_uint(11, bucket.visual_output_bytes)
    buf += _pb_uint(12, bucket.audio_output_bytes)
    buf += _pb_uint(13, bucket.required_state_row_bytes)
    return bytes(buf)


def _encode_diffusion_pb(diff: DiffusionDeliveryContract) -> bytes:
    buf = bytearray()
    buf += _pb_uint(1, int(diff.modality))
    buf += _pb_bytes(2, _encode_iteration_bounds_pb(diff.iterations), emit_empty=True)
    buf += _pb_uint(3, int(diff.pixel_format))
    buf += _pb_uint(4, int(diff.audio_format))
    buf += _pb_uint(5, diff.default_bucket_index)
    for bucket in diff.buckets:
        buf += _pb_bytes(6, _encode_media_bucket_pb(bucket), emit_empty=True)
    buf += _pb_uint(7, diff.max_batch_outputs)
    if diff.supports_edits:
        buf += _pb_uint(8, 1)
    if diff.supports_mask:
        buf += _pb_uint(9, 1)
    if diff.supports_negative_prompt:
        buf += _pb_uint(10, 1)
    buf += _pb_uint(11, diff.max_reference_media)
    buf += _pb_uint(12, diff.max_reference_media_bytes)
    if diff.requires_text_encoder:
        buf += _pb_uint(13, 1)
    for fmt in diff.supported_output_formats:
        buf += _pb_string(14, fmt)
    buf += _pb_string(15, diff.default_output_format)
    return bytes(buf)


def _pb_read_varint(data: bytes, pos: int) -> tuple[int, int]:
    shift = 0
    val = 0
    while pos < len(data):
        b = data[pos]
        pos += 1
        val |= (b & 0x7F) << shift
        if (b & 0x80) == 0:
            return val, pos
        shift += 7
    raise ValueError("Truncated protobuf varint")


def _pb_iter_fields(data: bytes) -> list[tuple[int, int, Any]]:
    pos = 0
    out: list[tuple[int, int, Any]] = []
    while pos < len(data):
        tag, pos = _pb_read_varint(data, pos)
        field_no = tag >> 3
        wire_type = tag & 0x07
        if wire_type == 0:
            val, pos = _pb_read_varint(data, pos)
            out.append((field_no, wire_type, val))
        elif wire_type == 2:
            length, pos = _pb_read_varint(data, pos)
            end = pos + length
            if end > len(data):
                raise ValueError("Truncated protobuf length-delimited field")
            out.append((field_no, wire_type, data[pos:end]))
            pos = end
        elif wire_type == 5:
            end = pos + 4
            if end > len(data):
                raise ValueError("Truncated protobuf fixed32 field")
            out.append((field_no, wire_type, data[pos:end]))
            pos = end
        elif wire_type == 1:
            end = pos + 8
            if end > len(data):
                raise ValueError("Truncated protobuf fixed64 field")
            out.append((field_no, wire_type, data[pos:end]))
            pos = end
        else:
            raise ValueError(f"Unsupported protobuf wire type {wire_type}")
    return out


def decode_diffusion_contract_pb(data: bytes) -> DiffusionDeliveryContract:
    """Decode ``runtime_core.proto::DiffusionContract`` wire bytes into ``DiffusionDeliveryContract``."""
    modality = MediaModality.UNSPECIFIED
    iterations = IterationBounds(min_steps=0, default_steps=0, max_steps=0)
    pixel_format = MediaPixelFormat.UNSPECIFIED
    audio_format = AudioPcmFormat.UNSPECIFIED
    default_bucket_index = 0
    buckets: list[MediaBucketSpec] = []
    max_batch_outputs = 0
    supports_edits = False
    supports_mask = False
    supports_negative_prompt = False
    max_reference_media = 0
    max_reference_media_bytes = 0
    requires_text_encoder = False
    supported_output_formats: list[str] = []
    default_output_format = ""

    for fno, wtype, val in _pb_iter_fields(data):
        if fno == 1 and wtype == 0:
            modality = MediaModality(val)
        elif fno == 2 and wtype == 2:
            min_s = def_s = max_s = 0
            for ifno, iwtype, ival in _pb_iter_fields(val):
                if ifno == 1 and iwtype == 0:
                    min_s = ival
                elif ifno == 2 and iwtype == 0:
                    def_s = ival
                elif ifno == 3 and iwtype == 0:
                    max_s = ival
            iterations = IterationBounds(min_steps=min_s, default_steps=def_s, max_steps=max_s)
        elif fno == 3 and wtype == 0:
            pixel_format = MediaPixelFormat(val)
        elif fno == 4 and wtype == 0:
            audio_format = AudioPcmFormat(val)
        elif fno == 5 and wtype == 0:
            default_bucket_index = val
        elif fno == 6 and wtype == 2:
            b_fields: dict[int, Any] = {bfno: bval for bfno, _, bval in _pb_iter_fields(val)}
            buckets.append(
                MediaBucketSpec(
                    bucket_index=int(b_fields.get(1, 0)),
                    label=b_fields.get(2, b"").decode("utf-8"),
                    width=int(b_fields.get(3, 0)),
                    height=int(b_fields.get(4, 0)),
                    frames=int(b_fields.get(5, 0)),
                    fps_numerator=int(b_fields.get(6, 0)),
                    fps_denominator=int(b_fields.get(7, 0)),
                    audio_sample_rate_hz=int(b_fields.get(8, 0)),
                    audio_channels=int(b_fields.get(9, 0)),
                    audio_samples=int(b_fields.get(10, 0)),
                    visual_output_bytes=int(b_fields.get(11, 0)),
                    audio_output_bytes=int(b_fields.get(12, 0)),
                    required_state_row_bytes=int(b_fields.get(13, 0)),
                )
            )
        elif fno == 7 and wtype == 0:
            max_batch_outputs = val
        elif fno == 8 and wtype == 0:
            supports_edits = bool(val)
        elif fno == 9 and wtype == 0:
            supports_mask = bool(val)
        elif fno == 10 and wtype == 0:
            supports_negative_prompt = bool(val)
        elif fno == 11 and wtype == 0:
            max_reference_media = val
        elif fno == 12 and wtype == 0:
            max_reference_media_bytes = val
        elif fno == 13 and wtype == 0:
            requires_text_encoder = bool(val)
        elif fno == 14 and wtype == 2:
            supported_output_formats.append(val.decode("utf-8"))
        elif fno == 15 and wtype == 2:
            default_output_format = val.decode("utf-8")

    return DiffusionDeliveryContract(
        modality=modality,
        iterations=iterations,
        pixel_format=pixel_format,
        audio_format=audio_format,
        default_bucket_index=default_bucket_index,
        buckets=tuple(buckets),
        max_batch_outputs=max_batch_outputs,
        supports_edits=supports_edits,
        supports_mask=supports_mask,
        supports_negative_prompt=supports_negative_prompt,
        max_reference_media=max_reference_media,
        max_reference_media_bytes=max_reference_media_bytes,
        requires_text_encoder=requires_text_encoder,
        supported_output_formats=tuple(supported_output_formats),
        default_output_format=default_output_format,
    )


__all__ = [
    "ADAPTER_BASE_SPAN_COMMITMENT_DOMAIN",
    "AdapterBaseSpanSpec",
    "AdapterInfoSpec",
    "AudioPcmFormat",
    "CacheGeometryContract",
    "CoreParameterSpec",
    "DIFFUSION_PROGRAM_KINDS",
    "DiffusionDeliveryContract",
    "EXECUTION_ABI_VERSION",
    "EmbeddingTableDesc",
    "FrontendContract",
    "ImageLayoutKind",
    "ImagePreprocessorKind",
    "IterationBounds",
    "MODEL_CONTRACT_VERSION",
    "MediaBucketSpec",
    "MediaModality",
    "MediaPixelFormat",
    "PATCH_PROGRAM_KINDS",
    "PAYLOAD_FORMAT_VERSION",
    "ProgramKind",
    "PagePlaneContract",
    "ReasoningParserContract",
    "ReasoningParserKind",
    "RebuildManifest",
    "SUPPORTED_MODEL_CONTRACT_VERSIONS",
    "ServingContractSpec",
    "TEXT_FORWARD_PROGRAM_KINDS",
    "TieredSlabDesc",
    "ToolParserContract",
    "ToolParserKind",
    "VALID_PAGE_TOKENS",
    "ValueSource",
    "ValueSourceKind",
    "VocabContract",
    "compute_base_span_metadata_commitment",
    "decode_diffusion_contract_pb",
    "encode_serving_contract_pb",
    "minimum_pages_for_request",
]
