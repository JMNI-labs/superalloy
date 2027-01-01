"""Authenticated ``PreparedWeightCatalog`` importer and ``smelt rebuild`` planner.

Reuses the immutable weight slices of an already-exported, signed ``ingot`` while
re-planning deployment-scoped serving knobs (``max_active_requests``,
``prefill_chunk_size``, ``prefill_buckets``, ``decode_buckets``,
``kv_budget_override``). Failure-closed invariants:

- Authentication, Ed25519 ``ProtectedCore`` signature verification (or explicit dev
  opt-in), payload SHA-256 verification, and weight-slice catalog extraction are
  delegated strictly to ``superalloy_crucible.inspect_ingot_weights`` (backed by the
  Rust ``ingot`` verifier and ``crucible`` rebuild catalog).
- Persistent weight allocation layout and deployment identity invariants must match
  exactly between profiles; only deployment-scoped knobs may differ.
- Weight slices are lazy and picklable: only ``(shard_path, byte_offset, nbytes)``
  are stored, never open ``mmap`` handles, so multi-100 GiB ingots never load
  wholly into RAM.
"""

from __future__ import annotations

import copy
import hashlib
import json
import mmap
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from smelt.preparation.compact import (
    DEFAULT_COMPACT_MODE,
    CompactMode,
    validate_compact_mode,
)

INGOT_ALIGNMENT_BYTES: int = 16_384
_HASH_CHUNK_BYTES: int = 4 * 1024 * 1024

MUTABLE_DEPLOYMENT_PROFILE_KEYS: frozenset[str] = frozenset(
    {
        "max_active",
        "max_active_requests",
        "prefill_chunk_size",
        "prefill_buckets",
        "decode_buckets",
        "kv_budget_override",
    }
)

_METADATA_PROFILE_KEYS: frozenset[str] = frozenset(
    {
        "source_ingot",
        "source_ingot_path",
        "ingot_path",
        "deployment_id",
        "hardware_identity",
        "reproduction_args",
        "rebuild_manifest",
        "trust_store_path",
        "allow_untrusted_dev",
        "signature_verified",
        "payload_hashes_verified",
        "used_native_inspector",
        "dry_run",
    }
)


class RebuildError(ValueError):
    """Base error for authenticated weight catalog import and rebuild planning."""


class IngotFormatError(RebuildError):
    """Structural / container format violation in a safetensors ingot."""


class IngotAuthenticationError(RebuildError):
    """Missing trust store, unknown signer, or failed Ed25519 verification."""


class IngotPayloadIntegrityError(RebuildError):
    """Payload SHA-256 digest mismatch (tampered bytes)."""


class WeightReuseCompatibilityError(RebuildError):
    """Weight reuse rejected due to model/layout/quantization/rank mismatch."""


# ============================================================================
# Native Rust catalog inspection delegation
# ============================================================================


def _classify_native_error(exc: Exception) -> RebuildError:
    message = str(exc) or exc.__class__.__name__
    lowered = message.lower()
    if "sha-256" in lowered or "tampered" in lowered or "payload integrity" in lowered:
        return IngotPayloadIntegrityError(
            f"payload verification failed: {message}"
        )
    if any(
        token in lowered
        for token in (
            "trust",
            "signature",
            "signer",
            "publisher",
            "unauthorized",
            "unknown key",
        )
    ):
        return IngotAuthenticationError(f"ingot authentication failed: {message}")
    return RebuildError(f"authenticated ingot inspection failed: {message}")


def _inspect_ingot_weights(
    ingot_path: Path,
    trust_store_path: Path | None,
    verify_payload_hashes: bool,
    allow_untrusted_dev: bool,
) -> dict[str, Any]:
    try:
        import superalloy_crucible  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "superalloy_crucible is required for authenticated ingot inspection"
        ) from exc
    inspector = getattr(superalloy_crucible, "inspect_ingot_weights", None)
    if not callable(inspector):
        raise RuntimeError(
            "superalloy_crucible.inspect_ingot_weights is required for authenticated "
            "ingot inspection; rebuild superalloy_crucible from this repository"
        )
    try:
        result = inspector(
            str(ingot_path),
            None if trust_store_path is None else str(trust_store_path),
            bool(verify_payload_hashes),
            bool(allow_untrusted_dev),
        )
    except Exception as exc:
        raise _classify_native_error(exc) from exc
    if not isinstance(result, dict):
        raise RebuildError("native inspect_ingot_weights returned a non-dict result")
    return dict(result)


# ============================================================================
# Lazy zero-copy picklable weight views
# ============================================================================


@dataclass(frozen=True, slots=True)
class PreparedWeightView:
    """Lazy reference to a verified weight slice inside a safetensors shard file.

    Stores only ``shard_path``, ``byte_offset``, and ``nbytes``; no file descriptors
    or ``mmap`` handles are retained, so instances are safely picklable and hold
    zero resident memory until ``read_bytes()`` materializes a single slice.
    """

    allocation_id: int
    name: str
    shard_path: Path
    byte_offset: int
    nbytes: int
    sha256_hex: str
    alignment: int

    def __post_init__(self) -> None:
        if not isinstance(self.shard_path, Path):
            object.__setattr__(self, "shard_path", Path(self.shard_path))
        if not isinstance(self.allocation_id, int) or isinstance(self.allocation_id, bool):
            raise ValueError("allocation_id must be an int")
        if self.allocation_id < 0:
            raise ValueError("allocation_id must be >= 0")
        if not isinstance(self.byte_offset, int) or isinstance(self.byte_offset, bool):
            raise ValueError("byte_offset must be an int")
        if not isinstance(self.nbytes, int) or isinstance(self.nbytes, bool):
            raise ValueError("nbytes must be an int")
        if self.byte_offset < 0 or self.nbytes < 0:
            raise ValueError("byte_offset and nbytes must be >= 0")
        if (
            not isinstance(self.alignment, int)
            or isinstance(self.alignment, bool)
            or self.alignment <= 0
        ):
            raise ValueError("alignment must be a positive int")
        if not isinstance(self.sha256_hex, str) or len(self.sha256_hex) != 64 or any(
            ch not in "0123456789abcdefABCDEF" for ch in self.sha256_hex
        ):
            raise ValueError("sha256_hex must be a 64-character hex digest")
        object.__setattr__(self, "sha256_hex", self.sha256_hex.lower())

    def __reduce__(self) -> tuple[Any, tuple[Any, ...]]:
        return (
            type(self),
            (
                self.allocation_id,
                self.name,
                self.shard_path,
                self.byte_offset,
                self.nbytes,
                self.sha256_hex,
                self.alignment,
            ),
        )

    def _validated_end(self) -> int:
        if self.nbytes == 0:
            return self.byte_offset
        if not self.shard_path.is_file():
            raise RebuildError(f"weight shard not found: `{self.shard_path}`")
        file_size = self.shard_path.stat().st_size
        end = self.byte_offset + self.nbytes
        if end > file_size:
            raise RebuildError(
                f"weight slice [{self.byte_offset}, {end}) exceeds shard "
                f"`{self.shard_path}` length {file_size}"
            )
        return end

    def read_bytes(self) -> bytes:
        """Materialize exactly this slice via a read-only ``mmap`` of the shard file."""
        if self.nbytes == 0:
            return b""
        end = self._validated_end()
        with self.shard_path.open("rb") as handle:
            mapped = mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ)
            try:
                return bytes(mapped[self.byte_offset:end])
            finally:
                mapped.close()

    def read_into(self, destination: bytearray | memoryview) -> None:
        """Stream exactly this slice into a preallocated destination buffer.

        Uses a read-only ``mmap`` and a ``memoryview`` source so data is copied
        directly into ``destination`` in ``<= 4 MiB`` chunks with no full-slice
        temporary ``bytes`` allocation.
        """
        view = memoryview(destination)
        if not view.c_contiguous:
            raise RebuildError("destination buffer must be C-contiguous")
        if view.nbytes < self.nbytes:
            raise RebuildError(
                f"destination buffer ({view.nbytes} B) smaller than weight slice "
                f"({self.nbytes} B)"
            )
        if self.nbytes == 0:
            return
        end = self._validated_end()
        with self.shard_path.open("rb") as handle:
            mapped = mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ)
            try:
                source = memoryview(mapped)
                try:
                    position = 0
                    while position < self.nbytes:
                        step = min(_HASH_CHUNK_BYTES, self.nbytes - position)
                        source_offset = self.byte_offset + position
                        view[position : position + step] = source[
                            source_offset : source_offset + step
                        ]
                        position += step
                finally:
                    source.release()
            finally:
                mapped.close()

    def compute_sha256(self) -> str:
        """Stream SHA-256 over this slice via a read-only ``mmap`` (O(1) RAM)."""
        if self.nbytes == 0:
            return hashlib.sha256(b"").hexdigest()
        end = self._validated_end()
        digest = hashlib.sha256()
        with self.shard_path.open("rb") as handle:
            mapped = mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ)
            try:
                slice_view = memoryview(mapped)
                try:
                    position = self.byte_offset
                    while position < end:
                        step = min(_HASH_CHUNK_BYTES, end - position)
                        digest.update(slice_view[position : position + step])
                        position += step
                finally:
                    slice_view.release()
            finally:
                mapped.close()
        return digest.hexdigest()

    def verify_sha256(self) -> bool:
        return self.compute_sha256() == self.sha256_hex

    def to_dict(self) -> dict[str, Any]:
        return {
            "allocation_id": self.allocation_id,
            "name": self.name,
            "shard_path": str(self.shard_path),
            "byte_offset": self.byte_offset,
            "nbytes": self.nbytes,
            "sha256_hex": self.sha256_hex,
            "alignment": self.alignment,
        }


# ============================================================================
# Profile compatibility and rebuild planning
# ============================================================================


def _build_source_profile(
    *,
    core_id_hex: str,
    deployment_id: str,
    signer_fingerprint_hex: str | None,
    rank_index: int,
    max_active_requests: int,
    max_sequence_tokens: int,
    prefill_chunk_size: int,
    page_tokens: int,
    weights: Sequence[PreparedWeightView],
) -> dict[str, Any]:
    weight_layout = [
        {
            "allocation_id": view.allocation_id,
            "name": view.name,
            "storage_class": "persistent_weights",
            "nbytes": view.nbytes,
            "alignment": view.alignment,
        }
        for view in sorted(weights, key=lambda item: (item.allocation_id, item.name))
    ]
    return {
        "core_id_hex": core_id_hex,
        "deployment_id": deployment_id,
        "signer_fingerprint_hex": signer_fingerprint_hex,
        "rank_index": rank_index,
        "page_tokens": page_tokens,
        "max_active_requests": max_active_requests,
        "max_sequence_tokens": max_sequence_tokens,
        "prefill_chunk_size": prefill_chunk_size,
        "weight_layout": weight_layout,
    }


def _canonicalize_profile(profile: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(profile, Mapping):
        raise TypeError(
            f"profile must be a mapping, got {type(profile).__name__}"
        )
    out = dict(profile)
    if "max_active" in out and "max_active_requests" in out:
        if out["max_active"] != out["max_active_requests"]:
            raise WeightReuseCompatibilityError(
                "conflicting `max_active` and `max_active_requests` values in profile"
            )
    if "max_active" in out and "max_active_requests" not in out:
        out["max_active_requests"] = out["max_active"]
    return out


def _validate_positive_knob(name: str, value: Any) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise WeightReuseCompatibilityError(
            f"{name} must be a positive integer, got {value!r}"
        )
    return value


def _validate_bucket_knob(name: str, value: Any) -> None:
    if not isinstance(value, (list, tuple)) or not value:
        raise WeightReuseCompatibilityError(
            f"{name} must be a non-empty sequence of positive integers, got {value!r}"
        )
    for item in value:
        _validate_positive_knob(f"{name} entry", item)


def _validate_mutable_profile_knobs(profile: Mapping[str, Any]) -> None:
    if "max_active_requests" in profile:
        _validate_positive_knob(
            "max_active_requests", profile["max_active_requests"]
        )
    if "max_active" in profile:
        _validate_positive_knob("max_active", profile["max_active"])
    if "prefill_chunk_size" in profile:
        _validate_positive_knob(
            "prefill_chunk_size", profile["prefill_chunk_size"]
        )
    if "prefill_buckets" in profile and profile["prefill_buckets"] is not None:
        _validate_bucket_knob("prefill_buckets", profile["prefill_buckets"])
    if "decode_buckets" in profile and profile["decode_buckets"] is not None:
        _validate_bucket_knob("decode_buckets", profile["decode_buckets"])
    if "kv_budget_override" in profile and profile["kv_budget_override"] is not None:
        budget = profile["kv_budget_override"]
        if not isinstance(budget, int) or isinstance(budget, bool) or budget < 0:
            raise WeightReuseCompatibilityError(
                f"kv_budget_override must be a non-negative integer, got {budget!r}"
            )
    max_sequence = profile.get("max_sequence_tokens")
    prefill = profile.get("prefill_chunk_size")
    if (
        isinstance(max_sequence, int)
        and not isinstance(max_sequence, bool)
        and isinstance(prefill, int)
        and not isinstance(prefill, bool)
        and max_sequence > 0
        and prefill > max_sequence
    ):
        raise WeightReuseCompatibilityError(
            f"prefill_chunk_size ({prefill}) must be <= max_sequence_tokens ({max_sequence})"
        )


def compatible_for_weight_reuse(
    source_profile: Mapping[str, Any],
    target_profile: Mapping[str, Any],
) -> bool:
    """Fail-closed weight reuse check between two serving profiles.

    Deployment-scoped knobs in :data:`MUTABLE_DEPLOYMENT_PROFILE_KEYS` may differ;
    every other profile invariant (core identity, persistent weight layout,
    page geometry, rank index) must match exactly.
    """
    source = _canonicalize_profile(source_profile)
    target = _canonicalize_profile(target_profile)
    for key in sorted(set(source) | set(target)):
        if key in MUTABLE_DEPLOYMENT_PROFILE_KEYS or key in _METADATA_PROFILE_KEYS:
            continue
        if key not in source:
            raise WeightReuseCompatibilityError(
                f"target profile introduces invariant `{key}` absent from source profile"
            )
        if key not in target:
            raise WeightReuseCompatibilityError(
                f"target profile omits invariant `{key}` present in source profile"
            )
        if source[key] != target[key]:
            raise WeightReuseCompatibilityError(
                f"weight reuse incompatible: `{key}` differs between source and target profiles"
            )
    _validate_mutable_profile_knobs(target)
    return True


def _strip_managed_rebuild_args(args: Sequence[str]) -> list[str]:
    managed = {
        "--max-active",
        "--prefill-chunk-size",
        "--prefill-buckets",
        "--decode-buckets",
        "--kv-budget-override",
        "--compact",
    }
    out: list[str] = []
    idx = 0
    tokens = [str(token) for token in args]
    while idx < len(tokens):
        token = tokens[idx]
        key = token.split("=", 1)[0]
        if key in managed:
            if "=" in token:
                idx += 1
            else:
                idx += 2
            continue
        out.append(token)
        idx += 1
    return out


def _build_reproduction_args(
    importer: PreparedWeightImporter,
    profile: Mapping[str, Any],
    *,
    compact: CompactMode = DEFAULT_COMPACT_MODE,
) -> tuple[str, ...]:
    base = _strip_managed_rebuild_args(importer.reproduction_args)
    if not base:
        base = ["rebuild", str(importer.ingot_path)]
        if importer.trust_store_path is not None:
            base.extend(["--trust-store", str(importer.trust_store_path)])
        elif importer.allow_untrusted_dev:
            base.append("--allow-untrusted-dev")
        if not importer.verify_payload_hashes:
            base.append("--skip-payload-hashes")
    max_active = profile.get("max_active_requests", profile.get("max_active"))
    if max_active is not None:
        base.extend(["--max-active", str(int(max_active))])
    prefill_chunk_size = profile.get("prefill_chunk_size")
    if prefill_chunk_size is not None:
        base.extend(["--prefill-chunk-size", str(int(prefill_chunk_size))])
    prefill_buckets = profile.get("prefill_buckets")
    if prefill_buckets is not None:
        base.extend(
            ["--prefill-buckets", ",".join(str(int(item)) for item in prefill_buckets)]
        )
    decode_buckets = profile.get("decode_buckets")
    if decode_buckets is not None:
        base.extend(
            ["--decode-buckets", ",".join(str(int(item)) for item in decode_buckets)]
        )
    kv_budget_override = profile.get("kv_budget_override")
    if kv_budget_override is not None:
        base.extend(["--kv-budget-override", str(int(kv_budget_override))])
    if compact is not CompactMode.OFF:
        base.extend(["--compact", compact.value])
    return tuple(base)


def _jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


@dataclass(frozen=True, slots=True)
class RebuildPlan:
    """Validated rebuild plan reusing verified weight views."""

    source_ingot: Path
    core_id_hex: str
    signer_fingerprint_hex: str | None
    deployment_id: str
    rank_index: int
    target_profile: dict[str, Any]
    weights: tuple[PreparedWeightView, ...]
    reproduction_args: tuple[str, ...]
    dry_run: bool
    signature_verified: bool
    payload_hashes_verified: bool
    compact: str = DEFAULT_COMPACT_MODE.value

    @property
    def weight_count(self) -> int:
        return len(self.weights)

    @property
    def total_weight_bytes(self) -> int:
        return sum(view.nbytes for view in self.weights)

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_ingot": str(self.source_ingot),
            "core_id_hex": self.core_id_hex,
            "signer_fingerprint_hex": self.signer_fingerprint_hex,
            "deployment_id": self.deployment_id,
            "rank_index": self.rank_index,
            "target_profile": _jsonable(self.target_profile),
            "weights": [view.to_dict() for view in self.weights],
            "weight_count": self.weight_count,
            "total_weight_bytes": self.total_weight_bytes,
            "reproduction_args": list(self.reproduction_args),
            "dry_run": self.dry_run,
            "signature_verified": self.signature_verified,
            "payload_hashes_verified": self.payload_hashes_verified,
            "compact": self.compact,
        }


def _restore_importer(state: dict[str, Any]) -> PreparedWeightImporter:
    importer = PreparedWeightImporter.__new__(PreparedWeightImporter)
    importer.__setstate__(state)
    return importer


class PreparedWeightImporter:
    """Opens a signed ingot, verifies authenticity, and exposes reusable weight views."""

    def __init__(
        self,
        ingot_path: str | Path,
        *,
        trust_store_path: str | Path | None = None,
        verify_payload_hashes: bool = True,
        allow_untrusted_dev: bool = False,
        reproduction_args: Sequence[str] = (),
    ) -> None:
        path = Path(ingot_path)
        if not path.exists():
            raise RebuildError(f"ingot path does not exist: `{path}`")
        trust_path = None if trust_store_path is None else Path(trust_store_path)
        native = _inspect_ingot_weights(
            path, trust_path, bool(verify_payload_hashes), bool(allow_untrusted_dev)
        )
        try:
            views = tuple(
                PreparedWeightView(
                    allocation_id=int(entry["allocation_id"]),
                    name=str(entry["name"]),
                    shard_path=Path(str(entry["shard_path"])).resolve(),
                    byte_offset=int(entry["byte_offset"]),
                    nbytes=int(entry["nbytes"]),
                    sha256_hex=str(entry["sha256_hex"]),
                    alignment=int(entry["alignment"]),
                )
                for entry in native["weights"]
            )
            core_id_hex = str(native["core_id_hex"])
            signer_raw = native.get("signer_fingerprint_hex")
            signer_fingerprint_hex = (
                None if signer_raw is None else str(signer_raw)
            )
            deployment_id = str(native["deployment_id"])
            rank_index = int(native["rank_index"])
            max_active_requests = int(native["max_active_requests"])
            max_sequence_tokens = int(native["max_sequence_tokens"])
            prefill_chunk_size = int(native["prefill_chunk_size"])
            page_tokens = int(native["page_tokens"])
        except (KeyError, TypeError, ValueError) as exc:
            raise RebuildError(
                f"malformed native inspect_ingot_weights catalog: {exc}"
            ) from exc
        signature_verified = bool(
            native.get("signature_verified", signer_fingerprint_hex is not None)
        )
        payload_hashes_verified = bool(
            native.get("payload_hashes_verified", bool(verify_payload_hashes))
        )

        self.ingot_path = path
        self.trust_store_path = trust_path
        self.allow_untrusted_dev = bool(allow_untrusted_dev)
        self.verify_payload_hashes = bool(verify_payload_hashes)
        self.reproduction_args = tuple(str(item) for item in reproduction_args)
        self.core_id_hex = core_id_hex
        self.signer_fingerprint_hex = signer_fingerprint_hex
        self.deployment_id = deployment_id
        self.rank_index = rank_index
        self.max_active_requests = max_active_requests
        self.max_sequence_tokens = max_sequence_tokens
        self.prefill_chunk_size = prefill_chunk_size
        self.page_tokens = page_tokens
        self.signature_verified = signature_verified
        self.payload_hashes_verified = payload_hashes_verified
        self.used_native_inspector = True
        self.weights = views
        self.source_profile = _build_source_profile(
            core_id_hex=core_id_hex,
            deployment_id=deployment_id,
            signer_fingerprint_hex=signer_fingerprint_hex,
            rank_index=rank_index,
            max_active_requests=max_active_requests,
            max_sequence_tokens=max_sequence_tokens,
            prefill_chunk_size=prefill_chunk_size,
            page_tokens=page_tokens,
            weights=views,
        )

    @classmethod
    def open(
        cls,
        ingot_path: str | Path,
        *,
        trust_store_path: str | Path | None = None,
        verify_payload_hashes: bool = True,
        allow_untrusted_dev: bool = False,
        reproduction_args: Sequence[str] = (),
    ) -> PreparedWeightImporter:
        return cls(
            ingot_path,
            trust_store_path=trust_store_path,
            verify_payload_hashes=verify_payload_hashes,
            allow_untrusted_dev=allow_untrusted_dev,
            reproduction_args=reproduction_args,
        )

    @property
    def profile(self) -> dict[str, Any]:
        return self.source_profile

    def __getstate__(self) -> dict[str, Any]:
        return {
            "ingot_path": self.ingot_path,
            "trust_store_path": self.trust_store_path,
            "allow_untrusted_dev": self.allow_untrusted_dev,
            "verify_payload_hashes": self.verify_payload_hashes,
            "reproduction_args": self.reproduction_args,
            "core_id_hex": self.core_id_hex,
            "signer_fingerprint_hex": self.signer_fingerprint_hex,
            "deployment_id": self.deployment_id,
            "rank_index": self.rank_index,
            "max_active_requests": self.max_active_requests,
            "max_sequence_tokens": self.max_sequence_tokens,
            "prefill_chunk_size": self.prefill_chunk_size,
            "page_tokens": self.page_tokens,
            "signature_verified": self.signature_verified,
            "payload_hashes_verified": self.payload_hashes_verified,
            "used_native_inspector": self.used_native_inspector,
            "weights": self.weights,
            "source_profile": self.source_profile,
        }

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)

    def __reduce__(self) -> tuple[Any, tuple[Any, ...]]:
        return (_restore_importer, (self.__getstate__(),))

    def compatible_for_weight_reuse(self, *args: Any) -> bool:
        if isinstance(self, PreparedWeightImporter):
            if len(args) == 1:
                return compatible_for_weight_reuse(self.source_profile, args[0])
            if len(args) == 2:
                return compatible_for_weight_reuse(args[0], args[1])
        elif len(args) == 1:
            return compatible_for_weight_reuse(self, args[0])  # type: ignore[arg-type]
        raise TypeError(
            "compatible_for_weight_reuse expects (target_profile) or "
            "(source_profile, target_profile)"
        )

    def verify_weights(self) -> bool:
        """Stream-verify every weight slice SHA-256 digest against the catalog."""
        for view in self.weights:
            if view.compute_sha256() != view.sha256_hex:
                raise IngotPayloadIntegrityError(
                    f"weight `{view.name}` (allocation {view.allocation_id}) "
                    "failed SHA-256 verification"
                )
        return True

    def plan_rebuild(
        self,
        *,
        target_max_active: int | None = None,
        target_prefill_chunk_size: int | None = None,
        target_prefill_buckets: Sequence[int] | None = None,
        target_decode_buckets: Sequence[int] | None = None,
        target_kv_budget_override: int | None = None,
        compact: str | CompactMode = DEFAULT_COMPACT_MODE,
        dry_run: bool = False,
        verify_weights: bool = True,
    ) -> RebuildPlan:
        compact_mode = validate_compact_mode(compact)
        profile = copy.deepcopy(self.source_profile)
        if "max_active_requests" not in profile and "max_active" in profile:
            profile["max_active_requests"] = profile["max_active"]
        if target_max_active is not None:
            value = _validate_positive_knob("target_max_active", target_max_active)
            profile["max_active_requests"] = value
            if "max_active" in profile:
                profile["max_active"] = value
        if target_prefill_chunk_size is not None:
            value = _validate_positive_knob(
                "target_prefill_chunk_size", target_prefill_chunk_size
            )
            profile["prefill_chunk_size"] = value
        if target_prefill_buckets is not None:
            buckets = [int(item) for item in target_prefill_buckets]
            _validate_bucket_knob("prefill_buckets", buckets)
            profile["prefill_buckets"] = buckets
        if target_decode_buckets is not None:
            buckets = [int(item) for item in target_decode_buckets]
            _validate_bucket_knob("decode_buckets", buckets)
            profile["decode_buckets"] = buckets
        if target_kv_budget_override is not None:
            budget = int(target_kv_budget_override)
            if budget < 0:
                raise WeightReuseCompatibilityError(
                    "target_kv_budget_override must be >= 0"
                )
            profile["kv_budget_override"] = budget

        compatible_for_weight_reuse(self.source_profile, profile)

        verified_now = bool(self.payload_hashes_verified)
        if verify_weights and not self.payload_hashes_verified:
            self.verify_weights()
            verified_now = True

        reproduction_args = _build_reproduction_args(
            self, profile, compact=compact_mode
        )
        return RebuildPlan(
            source_ingot=self.ingot_path,
            core_id_hex=self.core_id_hex,
            signer_fingerprint_hex=self.signer_fingerprint_hex,
            deployment_id=self.deployment_id,
            rank_index=self.rank_index,
            target_profile=profile,
            weights=self.weights,
            reproduction_args=reproduction_args,
            dry_run=bool(dry_run),
            signature_verified=self.signature_verified,
            payload_hashes_verified=verified_now,
            compact=compact_mode.value,
        )


__all__ = [
    "INGOT_ALIGNMENT_BYTES",
    "MUTABLE_DEPLOYMENT_PROFILE_KEYS",
    "IngotAuthenticationError",
    "IngotFormatError",
    "IngotPayloadIntegrityError",
    "PreparedWeightImporter",
    "PreparedWeightView",
    "RebuildError",
    "RebuildPlan",
    "WeightReuseCompatibilityError",
    "compatible_for_weight_reuse",
]
