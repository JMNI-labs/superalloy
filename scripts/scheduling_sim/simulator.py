"""Bucket ladder configuration and deterministic discrete-event scheduler simulation.

The simulator is strictly offline: it models prefill chunk buckets, KV page
reservation/release, decode batching, and packed speculative shapes analytically
without touching runtime or ingot formats.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable

from smelt.components.capacity import (
    MIN_CACHED_TOKENS_PER_REQUEST,
    ModelCapacity,
    SpeculativeCapacity,
)
from smelt.preparation.contract import minimum_pages_for_request

from .trace import TraceRequest

_EPS = 1e-9


@dataclass(frozen=True, slots=True)
class PackedCoverage:
    """Coverage report for the synthetic packed speculative shape catalog."""

    modeled_buckets: int
    shapes_below_width_two: int
    extra_shapes_sharing_bucket: int
    buckets_with_multiple_shapes: int
    total_shapes: int

    def to_dict(self) -> dict[str, int]:
        return {
            "modeled_buckets": int(self.modeled_buckets),
            "shapes_below_width_two": int(self.shapes_below_width_two),
            "extra_shapes_sharing_bucket": int(self.extra_shapes_sharing_bucket),
            "buckets_with_multiple_shapes": int(self.buckets_with_multiple_shapes),
            "total_shapes": int(self.total_shapes),
        }

    def format_text(self, indent: str = "  ") -> str:
        lines = [f"{indent}packed_coverage:"]
        for key, value in self.to_dict().items():
            lines.append(f"{indent}  {key}: {value}")
        return "\n".join(lines)


def _validate_shape(shape: tuple[int, int]) -> tuple[int, int]:
    if not isinstance(shape, (tuple, list)) or len(shape) != 2:
        raise ValueError(f"packed spec shape must be a (batch_size, verify_width) pair: {shape!r}")
    batch_size, verify_width = shape
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
        raise ValueError(f"packed spec batch_size must be a positive integer: {shape!r}")
    if isinstance(verify_width, bool) or not isinstance(verify_width, int) or verify_width <= 0:
        raise ValueError(f"packed spec verify_width must be a positive integer: {shape!r}")
    SpeculativeCapacity(
        batch_size=batch_size,
        draft_steps=0,
        verification_width=verify_width,
        packed_query_capacity=batch_size,
    ).validate()
    return int(batch_size), int(verify_width)


def _canonical_bucket(shape: tuple[int, int]) -> tuple[int, int]:
    """Map a raw synthetic shape to the modeled (batch, width) bucket.

    Batch sizes round up to the capacity lane ladder (via ModelCapacity) and
    verification widths round up to the next power of two with a floor of two,
    so nearby widths such as 3 and 4 share one modeled bucket.
    """

    batch_size, verify_width = _validate_shape(shape)
    canonical_batch = ModelCapacity(
        max_active=batch_size,
        context_limit=MIN_CACHED_TOKENS_PER_REQUEST,
        page_tokens=64,
        state_rows_per_request=1,
    ).lane_capacity()
    canonical_width = 1 << max(1, (verify_width - 1).bit_length())
    return int(canonical_batch), int(canonical_width)


def compute_packed_coverage(shapes: Iterable[tuple[int, int]]) -> PackedCoverage:
    """Compute modeled-bucket coverage for a packed speculative shape catalog."""

    raw_shapes = [tuple(shape) for shape in shapes]
    bucket_counts: dict[tuple[int, int], int] = {}
    below_width_two = 0
    for shape in raw_shapes:
        batch_size, verify_width = _validate_shape(shape)
        if verify_width < 2:
            below_width_two += 1
        bucket = _canonical_bucket((batch_size, verify_width))
        bucket_counts[bucket] = bucket_counts.get(bucket, 0) + 1

    total_shapes = len(raw_shapes)
    modeled_buckets = len(bucket_counts)
    return PackedCoverage(
        modeled_buckets=modeled_buckets,
        shapes_below_width_two=below_width_two,
        extra_shapes_sharing_bucket=total_shapes - modeled_buckets,
        buckets_with_multiple_shapes=sum(1 for count in bucket_counts.values() if count > 1),
        total_shapes=total_shapes,
    )


@dataclass(frozen=True, slots=True)
class LadderConfig:
    """Executable bucket ladder and capacity resource envelopes."""

    max_active: int
    prefill_buckets: tuple[int, ...]
    decode_batches: tuple[int, ...]
    packed_spec_shapes: tuple[tuple[int, int], ...]
    page_tokens: int = 64
    kv_bytes_per_page: int = 0
    state_bytes_per_slot: int = 0
    total_kv_pages: int = 4096

    def validate(self) -> None:
        if isinstance(self.max_active, bool) or not isinstance(self.max_active, int):
            raise ValueError("max_active must be an integer")
        if self.max_active <= 0:
            raise ValueError("max_active must be > 0")

        if not self.prefill_buckets:
            raise ValueError("prefill_buckets must be non-empty")
        for bucket in self.prefill_buckets:
            if isinstance(bucket, bool) or not isinstance(bucket, int) or bucket <= 0:
                raise ValueError(f"prefill bucket must be a positive integer: {bucket!r}")
        if not self.decode_batches:
            raise ValueError("decode_batches must be non-empty")
        for batch in self.decode_batches:
            if isinstance(batch, bool) or not isinstance(batch, int) or batch <= 0:
                raise ValueError(f"decode batch must be a positive integer: {batch!r}")

        for shape in self.packed_spec_shapes:
            _validate_shape(shape)

        if isinstance(self.page_tokens, bool) or not isinstance(self.page_tokens, int):
            raise ValueError("page_tokens must be an integer")
        if isinstance(self.kv_bytes_per_page, bool) or not isinstance(
            self.kv_bytes_per_page, int
        ):
            raise ValueError("kv_bytes_per_page must be an integer")
        if self.kv_bytes_per_page < 0:
            raise ValueError("kv_bytes_per_page must be >= 0")
        if isinstance(self.state_bytes_per_slot, bool) or not isinstance(
            self.state_bytes_per_slot, int
        ):
            raise ValueError("state_bytes_per_slot must be an integer")
        if self.state_bytes_per_slot < 0:
            raise ValueError("state_bytes_per_slot must be >= 0")
        if isinstance(self.total_kv_pages, bool) or not isinstance(self.total_kv_pages, int):
            raise ValueError("total_kv_pages must be an integer")
        if self.total_kv_pages <= 0:
            raise ValueError("total_kv_pages must be > 0")

        context_limit = max(MIN_CACHED_TOKENS_PER_REQUEST, max(self.prefill_buckets))
        ModelCapacity(
            max_active=self.max_active,
            context_limit=context_limit,
            page_tokens=self.page_tokens,
            state_rows_per_request=1,
        ).validate()
        min_pages_per_request = minimum_pages_for_request(
            self.page_tokens, MIN_CACHED_TOKENS_PER_REQUEST
        )
        if self.total_kv_pages < min_pages_per_request:
            raise ValueError(
                f"total_kv_pages ({self.total_kv_pages}) must be >= "
                f"{min_pages_per_request} minimum pages for a "
                f"{MIN_CACHED_TOKENS_PER_REQUEST}-token request at "
                f"page_tokens={self.page_tokens}"
            )

    def to_dict(self) -> dict[str, object]:
        return {
            "max_active": int(self.max_active),
            "prefill_buckets": [int(value) for value in self.prefill_buckets],
            "decode_batches": [int(value) for value in self.decode_batches],
            "packed_spec_shapes": [
                [int(batch_size), int(width)]
                for batch_size, width in self.packed_spec_shapes
            ],
            "page_tokens": int(self.page_tokens),
            "kv_bytes_per_page": int(self.kv_bytes_per_page),
            "state_bytes_per_slot": int(self.state_bytes_per_slot),
            "total_kv_pages": int(self.total_kv_pages),
        }


@dataclass(frozen=True, slots=True)
class HardwareProfile:
    """Analytical host latency model used by the simulator."""

    prefill_tok_per_s: float = 1200.0
    decode_base_ms: float = 14.0
    decode_per_lane_ms: float = 1.2
    spec_overhead_ms: float = 4.0
    memory_bandwidth_gbps: float = 153.0

    def validate(self) -> None:
        values = {
            "prefill_tok_per_s": self.prefill_tok_per_s,
            "decode_base_ms": self.decode_base_ms,
            "decode_per_lane_ms": self.decode_per_lane_ms,
            "spec_overhead_ms": self.spec_overhead_ms,
            "memory_bandwidth_gbps": self.memory_bandwidth_gbps,
        }
        for name, value in values.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name} must be numeric")
            if not math.isfinite(float(value)):
                raise ValueError(f"{name} must be finite")
            if value < 0:
                raise ValueError(f"{name} must be >= 0")
        if self.prefill_tok_per_s <= 0:
            raise ValueError("prefill_tok_per_s must be > 0")
        if self.memory_bandwidth_gbps <= 0:
            raise ValueError("memory_bandwidth_gbps must be > 0")

    @classmethod
    def preset(cls, name: str) -> "HardwareProfile":
        return hardware_profile(name)

    def to_dict(self) -> dict[str, float]:
        return {
            "prefill_tok_per_s": float(self.prefill_tok_per_s),
            "decode_base_ms": float(self.decode_base_ms),
            "decode_per_lane_ms": float(self.decode_per_lane_ms),
            "spec_overhead_ms": float(self.spec_overhead_ms),
            "memory_bandwidth_gbps": float(self.memory_bandwidth_gbps),
        }


HARDWARE_PRESETS: dict[str, HardwareProfile] = {
    "m5_pro_64gb": HardwareProfile(
        prefill_tok_per_s=1200.0,
        decode_base_ms=14.0,
        decode_per_lane_ms=1.2,
        spec_overhead_ms=4.0,
        memory_bandwidth_gbps=153.0,
    ),
    "m5_ultra_96gb": HardwareProfile(
        prefill_tok_per_s=2000.0,
        decode_base_ms=11.0,
        decode_per_lane_ms=0.9,
        spec_overhead_ms=3.0,
        memory_bandwidth_gbps=546.0,
    ),
    "m5_ultra_256gb": HardwareProfile(
        prefill_tok_per_s=2600.0,
        decode_base_ms=9.5,
        decode_per_lane_ms=0.7,
        spec_overhead_ms=2.5,
        memory_bandwidth_gbps=819.0,
    ),
}


def hardware_profile(name: str) -> HardwareProfile:
    """Return a validated hardware latency profile by preset name."""

    try:
        profile = HARDWARE_PRESETS[name]
    except KeyError as exc:
        raise ValueError(
            f"unknown hardware preset {name!r}; expected one of {sorted(HARDWARE_PRESETS)}"
        ) from exc
    profile.validate()
    return profile


def get_hardware_profile(name: str) -> HardwareProfile:
    """Alias for :func:`hardware_profile`."""

    return hardware_profile(name)


def default_ladder(max_active: int = 8) -> LadderConfig:
    """Return the default stock ladder used by the CLI and examples."""

    ladder = LadderConfig(
        max_active=max_active,
        prefill_buckets=(32, 128, 512, 1024, 2048, 4096),
        decode_batches=(1, 2, 4, 8, 16),
        packed_spec_shapes=((1, 4), (2, 4), (4, 4), (8, 3), (8, 4)),
        page_tokens=64,
        kv_bytes_per_page=2 * 1024 * 1024,
        state_bytes_per_slot=4 * 1024 * 1024,
        total_kv_pages=4096,
    )
    ladder.validate()
    return ladder


@dataclass(frozen=True, slots=True)
class SimulationReport:
    """Aggregated metrics from a deterministic trace replay."""

    p50_ttft_ms: float
    p95_ttft_ms: float
    p50_tpot_ms: float
    p95_tpot_ms: float
    aggregate_tok_per_s: float
    peak_active_requests: int
    peak_kv_pages: int
    slot_state_bytes: int
    packed_coverage: PackedCoverage

    def to_dict(self) -> dict[str, object]:
        return {
            "p50_ttft_ms": float(self.p50_ttft_ms),
            "p95_ttft_ms": float(self.p95_ttft_ms),
            "p50_tpot_ms": float(self.p50_tpot_ms),
            "p95_tpot_ms": float(self.p95_tpot_ms),
            "aggregate_tok_per_s": float(self.aggregate_tok_per_s),
            "peak_active_requests": int(self.peak_active_requests),
            "peak_kv_pages": int(self.peak_kv_pages),
            "slot_state_bytes": int(self.slot_state_bytes),
            "packed_coverage": self.packed_coverage.to_dict(),
        }

    def format_text(self) -> str:
        lines = [
            "Scheduling simulation:",
            f"  p50_ttft_ms: {self.p50_ttft_ms:.3f}",
            f"  p95_ttft_ms: {self.p95_ttft_ms:.3f}",
            f"  p50_tpot_ms: {self.p50_tpot_ms:.3f}",
            f"  p95_tpot_ms: {self.p95_tpot_ms:.3f}",
            f"  aggregate_tok_per_s: {self.aggregate_tok_per_s:.3f}",
            f"  peak_active_requests: {self.peak_active_requests}",
            f"  peak_kv_pages: {self.peak_kv_pages}",
            f"  slot_state_bytes: {self.slot_state_bytes}",
            self.packed_coverage.format_text(indent="  "),
        ]
        return "\n".join(lines)


@dataclass(slots=True)
class _RequestState:
    request: TraceRequest
    order: int
    effective_prefill: int
    total_pages: int
    prefill_remaining: int
    first_token_time: float | None = None
    produced_tokens: float = 0.0


@dataclass(frozen=True, slots=True)
class _SimMeta:
    used_prefill_buckets: tuple[int, ...]
    used_decode_batches: tuple[int, ...]
    used_spec_shapes: tuple[tuple[int, int], ...]


def _percentile(values: list[float], quantile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    position = (len(ordered) - 1) * quantile
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return float(ordered[lower])
    fraction = position - lower
    return float(ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction)


def _pick_prefill_bucket(remaining: int, buckets: tuple[int, ...]) -> int:
    for bucket in buckets:
        if bucket >= remaining:
            return bucket
    return buckets[-1]


def _pick_decode_bucket(count: int, batches: tuple[int, ...]) -> int:
    for batch in batches:
        if batch >= count:
            return batch
    return batches[-1]


def _simulate_with_meta(
    requests: Iterable[TraceRequest],
    ladder: LadderConfig,
    hw: HardwareProfile,
) -> tuple[SimulationReport, _SimMeta]:
    ladder.validate()
    hw.validate()
    request_list = list(requests)
    for request in request_list:
        request.validate()

    packed_coverage = compute_packed_coverage(ladder.packed_spec_shapes)
    slot_state_bytes = int(ladder.max_active) * int(ladder.state_bytes_per_slot)

    if not request_list:
        report = SimulationReport(
            p50_ttft_ms=0.0,
            p95_ttft_ms=0.0,
            p50_tpot_ms=0.0,
            p95_tpot_ms=0.0,
            aggregate_tok_per_s=0.0,
            peak_active_requests=0,
            peak_kv_pages=0,
            slot_state_bytes=slot_state_bytes,
            packed_coverage=packed_coverage,
        )
        return report, _SimMeta((), (), ())

    prefill_buckets = tuple(sorted({int(value) for value in ladder.prefill_buckets}))
    decode_batches = tuple(sorted({int(value) for value in ladder.decode_batches}))
    spec_shapes = tuple(
        sorted({(int(batch), int(width)) for batch, width in ladder.packed_spec_shapes})
    )
    assert prefill_buckets and decode_batches

    ordered = sorted(
        enumerate(request_list),
        key=lambda pair: (pair[1].arrival_ms, pair[0]),
    )
    for _, request in ordered:
        pages = max(
            1,
            minimum_pages_for_request(
                ladder.page_tokens, request.prompt_tokens + request.output_tokens
            ),
        )
        if pages > ladder.total_kv_pages:
            raise ValueError(
                f"request {request.request_id!r} needs {pages} KV pages, exceeding "
                f"total_kv_pages={ladder.total_kv_pages}"
            )

    clock = 0.0
    next_index = 0
    total_requests = len(ordered)
    completed_count = 0
    active: list[_RequestState] = []
    used_kv_pages = 0
    peak_active = 0
    peak_kv_pages = 0
    ttft_samples: list[float] = []
    tpot_samples: list[float] = []
    completion_times: list[float] = []
    first_arrival = ordered[0][1].arrival_ms
    used_prefill_buckets: set[int] = set()
    used_decode_batches: set[int] = set()
    used_spec_shapes: set[tuple[int, int]] = set()
    max_group = decode_batches[-1]

    def release_completed(timestamp: float) -> int:
        nonlocal active, used_kv_pages, completed_count
        still_active: list[_RequestState] = []
        released = 0
        for state in active:
            if (
                state.prefill_remaining == 0
                and state.produced_tokens >= state.request.output_tokens - _EPS
            ):
                produced = float(state.request.output_tokens)
                state.produced_tokens = produced
                first = state.first_token_time if state.first_token_time is not None else timestamp
                decode_steps = max(1, state.request.output_tokens - 1)
                tpot_samples.append((timestamp - first) / decode_steps)
                completion_times.append(timestamp)
                used_kv_pages -= state.total_pages
                completed_count += 1
                released += 1
            else:
                still_active.append(state)
        active = still_active
        return released

    while completed_count < total_requests:
        # Admit arrived work in FIFO order while slots and KV pages are available.
        while next_index < total_requests:
            _, request = ordered[next_index]
            if request.arrival_ms > clock + _EPS:
                break
            pages = max(
                1,
                minimum_pages_for_request(
                    ladder.page_tokens,
                    request.prompt_tokens + request.output_tokens,
                ),
            )
            if len(active) >= ladder.max_active or used_kv_pages + pages > ladder.total_kv_pages:
                break
            effective_prefill = max(1, request.prompt_tokens - request.prefix_hit_tokens)
            state = _RequestState(
                request=request,
                order=next_index,
                effective_prefill=effective_prefill,
                total_pages=pages,
                prefill_remaining=effective_prefill,
            )
            active.append(state)
            used_kv_pages += pages
            peak_active = max(peak_active, len(active))
            peak_kv_pages = max(peak_kv_pages, used_kv_pages)
            next_index += 1

        if not active:
            if next_index >= total_requests:
                break
            clock = max(clock, ordered[next_index][1].arrival_ms)
            continue

        # Prefill chunks execute in deterministic admission order.
        for state in active:
            if state.prefill_remaining <= 0:
                continue
            bucket = _pick_prefill_bucket(state.prefill_remaining, prefill_buckets)
            used_prefill_buckets.add(bucket)
            chunk = min(state.prefill_remaining, bucket)
            duration_ms = float(bucket) / hw.prefill_tok_per_s * 1000.0
            clock += duration_ms
            state.prefill_remaining -= chunk
            if state.prefill_remaining == 0:
                state.first_token_time = clock
                ttft_samples.append(clock - state.request.arrival_ms)
                state.produced_tokens = 1.0

        release_completed(clock)
        if not active or completed_count >= total_requests:
            continue

        # Decode and speculative verify batches.
        decode_ready = [
            state
            for state in active
            if state.prefill_remaining == 0
            and state.produced_tokens < state.request.output_tokens - _EPS
        ]
        for start in range(0, len(decode_ready), max_group):
            group = decode_ready[start : start + max_group]
            count = len(group)
            decode_bucket = _pick_decode_bucket(count, decode_batches)
            eligible_shapes = [shape for shape in spec_shapes if shape[0] >= count]
            spec_active = bool(eligible_shapes) and any(
                state.request.spec_accept_rate > 0 for state in group
            )
            if spec_active:
                smallest_batch = min(shape[0] for shape in eligible_shapes)
                width = max(shape[1] for shape in eligible_shapes if shape[0] == smallest_batch)
                chosen_shape = (smallest_batch, width)
                used_spec_shapes.add(chosen_shape)
                duration_ms = (
                    hw.decode_base_ms
                    + hw.decode_per_lane_ms * smallest_batch
                    + hw.spec_overhead_ms
                )
            else:
                width = 1
                chosen_shape = (decode_bucket, width)
                used_decode_batches.add(decode_bucket)
                duration_ms = hw.decode_base_ms + hw.decode_per_lane_ms * decode_bucket

            if ladder.kv_bytes_per_page > 0:
                kv_bytes = sum(state.total_pages for state in group) * ladder.kv_bytes_per_page
                duration_ms += (
                    float(kv_bytes) / (hw.memory_bandwidth_gbps * 1.0e9) * 1000.0
                )

            clock += duration_ms
            for state in group:
                if spec_active and state.request.spec_accept_rate > 0:
                    tokens = 1.0 + state.request.spec_accept_rate * (width - 1)
                else:
                    tokens = 1.0
                state.produced_tokens = min(
                    float(state.request.output_tokens),
                    state.produced_tokens + tokens,
                )

            release_completed(clock)

    total_output_tokens = sum(request.output_tokens for _, request in ordered)
    last_completion = max(completion_times) if completion_times else clock
    elapsed_s = max(0.0, last_completion - first_arrival) / 1000.0
    aggregate_tok_per_s = (
        float(total_output_tokens) / elapsed_s if elapsed_s > _EPS else 0.0
    )

    report = SimulationReport(
        p50_ttft_ms=_percentile(ttft_samples, 0.50),
        p95_ttft_ms=_percentile(ttft_samples, 0.95),
        p50_tpot_ms=_percentile(tpot_samples, 0.50),
        p95_tpot_ms=_percentile(tpot_samples, 0.95),
        aggregate_tok_per_s=aggregate_tok_per_s,
        peak_active_requests=peak_active,
        peak_kv_pages=peak_kv_pages,
        slot_state_bytes=slot_state_bytes,
        packed_coverage=packed_coverage,
    )
    meta = _SimMeta(
        used_prefill_buckets=tuple(sorted(used_prefill_buckets)),
        used_decode_batches=tuple(sorted(used_decode_batches)),
        used_spec_shapes=tuple(sorted(used_spec_shapes)),
    )
    return report, meta


def simulate_workload(
    requests: Iterable[TraceRequest],
    ladder: LadderConfig,
    hw: HardwareProfile,
) -> SimulationReport:
    """Replay a prompt-free workload trace against a bucket ladder."""

    report, _ = _simulate_with_meta(requests, ladder, hw)
    return report


__all__ = [
    "HARDWARE_PRESETS",
    "HardwareProfile",
    "LadderConfig",
    "PackedCoverage",
    "SimulationReport",
    "compute_packed_coverage",
    "default_ladder",
    "get_hardware_profile",
    "hardware_profile",
    "simulate_workload",
]
