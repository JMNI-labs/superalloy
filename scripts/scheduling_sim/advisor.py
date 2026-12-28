"""Graph ladder advisor: replay a trace and recommend a trimmed bucket ladder."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Sequence

from .simulator import (
    HardwareProfile,
    LadderConfig,
    SimulationReport,
    _SimMeta,
    _simulate_with_meta,
)
from .trace import TraceRequest


@dataclass(frozen=True, slots=True)
class AdvisorResult:
    """Structured comparison between stock and recommended ladders."""

    stock: SimulationReport
    recommended: SimulationReport
    reclaimed_state_bytes: int
    # Additional KV pages enabled by the freed continuation-slot state RAM
    # (`reclaimed_state_bytes // kv_bytes_per_page`); byte-equivalence only.
    reclaimed_state_kv_page_equivalents: int
    stock_ladder: LadderConfig
    recommended_ladder: LadderConfig
    ttft_regression_pct: float = 0.0
    tpot_regression_pct: float = 0.0

    def to_dict(self) -> dict[str, object]:
        return {
            "stock": self.stock.to_dict(),
            "recommended": self.recommended.to_dict(),
            "reclaimed_state_bytes": int(self.reclaimed_state_bytes),
            "reclaimed_state_kv_page_equivalents": int(
                self.reclaimed_state_kv_page_equivalents
            ),
            "stock_ladder": self.stock_ladder.to_dict(),
            "recommended_ladder": self.recommended_ladder.to_dict(),
            "ttft_regression_pct": float(self.ttft_regression_pct),
            "tpot_regression_pct": float(self.tpot_regression_pct),
        }

    def format_text(self) -> str:
        lines = [
            "Bucket ladder advisor:",
            f"  reclaimed_state_bytes: {self.reclaimed_state_bytes}",
            f"  reclaimed_state_kv_page_equivalents: {self.reclaimed_state_kv_page_equivalents}",
            f"  ttft_regression_pct: {self.ttft_regression_pct:.3f}",
            f"  tpot_regression_pct: {self.tpot_regression_pct:.3f}",
            "",
            "Stock ladder:",
            f"  max_active: {self.stock_ladder.max_active}",
            self.stock.format_text(),
            "",
            "Recommended ladder:",
            f"  max_active: {self.recommended_ladder.max_active}",
            self.recommended.format_text(),
        ]
        return "\n".join(lines)


def _regression_pct(base_value: float, candidate_value: float) -> float:
    if base_value <= 0.0:
        return 0.0
    return max(0.0, (candidate_value - base_value) / base_value * 100.0)


def _trimmed_ladder(
    stock_ladder: LadderConfig,
    target_max_active: int,
    meta: _SimMeta,
) -> LadderConfig:
    prefill_buckets = tuple(sorted({int(value) for value in stock_ladder.prefill_buckets}))
    if meta.used_prefill_buckets:
        max_used_prefill = max(meta.used_prefill_buckets)
        kept_prefill = tuple(
            bucket for bucket in prefill_buckets if bucket <= max_used_prefill
        )
        if not kept_prefill:
            kept_prefill = prefill_buckets[:1]
    else:
        kept_prefill = prefill_buckets[:1]

    decode_batches = tuple(sorted({int(value) for value in stock_ladder.decode_batches}))
    decode_limit = max(target_max_active, max(meta.used_decode_batches, default=0))
    kept_decode = tuple(batch for batch in decode_batches if batch <= decode_limit)
    if not kept_decode:
        kept_decode = decode_batches[:1]

    all_shapes = tuple(
        (int(batch), int(width)) for batch, width in stock_ladder.packed_spec_shapes
    )
    if meta.used_spec_shapes:
        used_shapes = set(meta.used_spec_shapes)
        kept_shapes = tuple(
            shape
            for shape in all_shapes
            if shape in used_shapes and shape[0] <= target_max_active
        )
        if not kept_shapes:
            smallest_used_batch = min(shape[0] for shape in used_shapes)
            kept_shapes = tuple(
                shape
                for shape in all_shapes
                if shape in used_shapes and shape[0] == smallest_used_batch
            )
    else:
        kept_shapes = tuple(shape for shape in all_shapes if shape[0] <= target_max_active)

    candidate = LadderConfig(
        max_active=target_max_active,
        prefill_buckets=kept_prefill,
        decode_batches=kept_decode,
        packed_spec_shapes=kept_shapes,
        page_tokens=stock_ladder.page_tokens,
        kv_bytes_per_page=stock_ladder.kv_bytes_per_page,
        state_bytes_per_slot=stock_ladder.state_bytes_per_slot,
        total_kv_pages=stock_ladder.total_kv_pages,
    )
    candidate.validate()
    return candidate


def _candidate_targets(peak_active: int, stock_max_active: int) -> Sequence[int]:
    targets: list[int] = []
    headroom = 1
    while True:
        target = min(stock_max_active, max(1, peak_active + headroom))
        if target not in targets:
            targets.append(target)
        if target >= stock_max_active:
            break
        headroom *= 2
    return tuple(targets)


def advise_ladder(
    requests: Iterable[TraceRequest],
    stock_ladder: LadderConfig,
    hw: HardwareProfile,
    max_ttft_regression_pct: float = 5.0,
    max_tpot_regression_pct: float = 5.0,
) -> AdvisorResult:
    """Replay the trace against the stock ladder and search a trimmed candidate."""

    for name, value in (
        ("max_ttft_regression_pct", max_ttft_regression_pct),
        ("max_tpot_regression_pct", max_tpot_regression_pct),
    ):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{name} must be numeric")
        if not math.isfinite(float(value)) or value < 0:
            raise ValueError(f"{name} must be finite and >= 0")

    request_list = list(requests)
    stock_report, meta = _simulate_with_meta(request_list, stock_ladder, hw)
    peak_active = stock_report.peak_active_requests

    for target in _candidate_targets(peak_active, stock_ladder.max_active):
        candidate_ladder = _trimmed_ladder(stock_ladder, target, meta)
        candidate_report, _ = _simulate_with_meta(request_list, candidate_ladder, hw)
        ttft_regression = max(
            _regression_pct(stock_report.p50_ttft_ms, candidate_report.p50_ttft_ms),
            _regression_pct(stock_report.p95_ttft_ms, candidate_report.p95_ttft_ms),
        )
        tpot_regression = max(
            _regression_pct(stock_report.p50_tpot_ms, candidate_report.p50_tpot_ms),
            _regression_pct(stock_report.p95_tpot_ms, candidate_report.p95_tpot_ms),
        )
        if (
            ttft_regression <= float(max_ttft_regression_pct) + 1e-9
            and tpot_regression <= float(max_tpot_regression_pct) + 1e-9
        ):
            reclaimed_state_bytes = max(
                0,
                (stock_ladder.max_active - candidate_ladder.max_active)
                * stock_ladder.state_bytes_per_slot,
            )
            reclaimed_state_kv_page_equivalents = 0
            if stock_ladder.kv_bytes_per_page > 0:
                reclaimed_state_kv_page_equivalents = (
                    reclaimed_state_bytes // stock_ladder.kv_bytes_per_page
                )
            return AdvisorResult(
                stock=stock_report,
                recommended=candidate_report,
                reclaimed_state_bytes=int(reclaimed_state_bytes),
                reclaimed_state_kv_page_equivalents=int(
                    reclaimed_state_kv_page_equivalents
                ),
                stock_ladder=stock_ladder,
                recommended_ladder=candidate_ladder,
                ttft_regression_pct=ttft_regression,
                tpot_regression_pct=tpot_regression,
            )

    # The stock ladder is always a valid fallback.
    return AdvisorResult(
        stock=stock_report,
        recommended=stock_report,
        reclaimed_state_bytes=0,
        reclaimed_state_kv_page_equivalents=0,
        stock_ladder=stock_ladder,
        recommended_ladder=stock_ladder,
        ttft_regression_pct=0.0,
        tpot_regression_pct=0.0,
    )


__all__ = ["AdvisorResult", "advise_ladder"]
