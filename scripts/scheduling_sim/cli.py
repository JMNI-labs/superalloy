"""Command-line entrypoint for the offline scheduling simulator and ladder advisor."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from .advisor import advise_ladder
from .simulator import HARDWARE_PRESETS, default_ladder, hardware_profile
from .trace import (
    SYNTHETIC_PROFILES,
    generate_synthetic_workload,
    load_trace_jsonl,
)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m scripts.scheduling_sim.cli",
        description=(
            "Offline workload trace replay and bucket ladder advisor. "
            "All inputs are prompt-free token metadata."
        ),
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--trace", type=Path, help="Path to a prompt-free trace JSONL file")
    source.add_argument(
        "--synthetic",
        choices=sorted(SYNTHETIC_PROFILES),
        help="Generate a deterministic synthetic workload trace",
    )
    parser.add_argument(
        "--preset",
        choices=sorted(HARDWARE_PRESETS),
        default="m5_ultra_96gb",
        help="Hardware latency profile preset",
    )
    parser.add_argument("--json", action="store_true", help="Emit JSON output")
    parser.add_argument(
        "--count",
        type=int,
        default=12,
        help="Request count for --synthetic workloads",
    )
    parser.add_argument("--seed", type=int, default=0, help="Seed for --synthetic workloads")
    parser.add_argument(
        "--max-active",
        type=int,
        default=8,
        help="Stock ladder max_active before advising",
    )
    parser.add_argument(
        "--max-ttft-regression-pct",
        type=float,
        default=5.0,
        help="Maximum allowed p50/p95 TTFT regression percentage",
    )
    parser.add_argument(
        "--max-tpot-regression-pct",
        type=float,
        default=5.0,
        help="Maximum allowed p50/p95 TPOT regression percentage",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        if args.trace is not None:
            requests = load_trace_jsonl(args.trace)
        else:
            requests = generate_synthetic_workload(args.synthetic, args.count, args.seed)
        hw = hardware_profile(args.preset)
        stock_ladder = default_ladder(max_active=args.max_active)
        result = advise_ladder(
            requests,
            stock_ladder,
            hw,
            max_ttft_regression_pct=args.max_ttft_regression_pct,
            max_tpot_regression_pct=args.max_tpot_regression_pct,
        )
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.json:
        payload = dict(result.stock.to_dict())
        payload.update(
            {
                "preset": args.preset,
                "request_count": len(requests),
                "stock": result.stock.to_dict(),
                "recommended": result.recommended.to_dict(),
                "advisor": result.to_dict(),
                "reclaimed_state_bytes": int(result.reclaimed_state_bytes),
                "reclaimed_state_kv_page_equivalents": int(
                    result.reclaimed_state_kv_page_equivalents
                ),
                "packed_coverage": result.stock.packed_coverage.to_dict(),
            }
        )
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        print(result.format_text())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
