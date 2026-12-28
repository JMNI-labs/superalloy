"""Tests for the offline scheduling simulator, trace loader, advisor, and CLI."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.scheduling_sim.advisor import advise_ladder
from scripts.scheduling_sim.simulator import (
    HARDWARE_PRESETS,
    LadderConfig,
    PackedCoverage,
    compute_packed_coverage,
    default_ladder,
    hardware_profile,
    simulate_workload,
)
from scripts.scheduling_sim.trace import (
    SYNTHETIC_PROFILES,
    TraceRequest,
    generate_synthetic_workload,
    load_trace_jsonl,
    write_trace_jsonl,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _write_jsonl(path: Path, rows: list[str]) -> Path:
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return path


def _coding_trace() -> list[TraceRequest]:
    return [
        TraceRequest(
            request_id="code-0",
            arrival_ms=0.0,
            prompt_tokens=900,
            output_tokens=40,
            prefix_hit_tokens=100,
            spec_accept_rate=0.5,
        ),
        TraceRequest(
            request_id="code-1",
            arrival_ms=5.0,
            prompt_tokens=1200,
            output_tokens=60,
            prefix_hit_tokens=200,
            spec_accept_rate=0.5,
        ),
    ]


def _stock_ladder(max_active: int = 32) -> LadderConfig:
    ladder = LadderConfig(
        max_active=max_active,
        prefill_buckets=(32, 128, 512, 1024, 2048, 4096, 8192),
        decode_batches=(1, 2, 4, 8, 16, 32),
        packed_spec_shapes=((1, 2), (1, 4), (2, 4), (4, 4), (8, 3), (8, 4)),
        page_tokens=64,
        kv_bytes_per_page=2 * 1024 * 1024,
        state_bytes_per_slot=8 * 1024 * 1024,
        total_kv_pages=4096,
    )
    ladder.validate()
    return ladder


def test_load_trace_jsonl_validates_sorts_stably_and_rejects_prompt_text(
    tmp_path: Path,
) -> None:
    trace_path = _write_jsonl(
        tmp_path / "trace.jsonl",
        [
            "",
            json.dumps(
                {
                    "request_id": "late",
                    "arrival_ms": 50.0,
                    "prompt_tokens": 200,
                    "output_tokens": 10,
                }
            ),
            "   ",
            json.dumps(
                {
                    "request_id": "early-a",
                    "arrival_ms": 10.0,
                    "prompt_tokens": 100,
                    "output_tokens": 5,
                    "prefix_hit_tokens": 20,
                    "spec_accept_rate": 0.25,
                }
            ),
            json.dumps(
                {
                    "request_id": "early-b",
                    "arrival_ms": 10.0,
                    "prompt_tokens": 100,
                    "output_tokens": 5,
                }
            ),
        ],
    )

    loaded = load_trace_jsonl(trace_path)
    assert [request.request_id for request in loaded] == ["early-a", "early-b", "late"]
    assert loaded[0].prefix_hit_tokens == 20
    assert loaded[0].spec_accept_rate == 0.25
    assert loaded[1].prefix_hit_tokens == 0
    assert loaded[1].spec_accept_rate == 0.0

    # Round trip through the writer remains prompt-free.
    round_trip = tmp_path / "round_trip.jsonl"
    write_trace_jsonl(round_trip, loaded)
    assert load_trace_jsonl(round_trip) == loaded
    for line in round_trip.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        assert "prompt" not in row
        assert "prompt_text" not in row


@pytest.mark.parametrize(
    "bad_row",
    [
        "not json",
        "[]",
        json.dumps(
            {
                "request_id": "negative-arrival",
                "arrival_ms": -1.0,
                "prompt_tokens": 10,
                "output_tokens": 1,
            }
        ),
        json.dumps(
            {
                "request_id": "zero-prompt",
                "arrival_ms": 0.0,
                "prompt_tokens": 0,
                "output_tokens": 1,
            }
        ),
        json.dumps(
            {
                "request_id": "zero-output",
                "arrival_ms": 0.0,
                "prompt_tokens": 10,
                "output_tokens": 0,
            }
        ),
        json.dumps(
            {
                "request_id": "prefix-over-prompt",
                "arrival_ms": 0.0,
                "prompt_tokens": 10,
                "output_tokens": 4,
                "prefix_hit_tokens": 11,
            }
        ),
        json.dumps(
            {
                "request_id": "negative-prefix",
                "arrival_ms": 0.0,
                "prompt_tokens": 10,
                "output_tokens": 4,
                "prefix_hit_tokens": -1,
            }
        ),
        json.dumps(
            {
                "request_id": "bad-spec-rate",
                "arrival_ms": 0.0,
                "prompt_tokens": 10,
                "output_tokens": 4,
                "spec_accept_rate": 1.5,
            }
        ),
        json.dumps(
            {
                "request_id": "with-text",
                "arrival_ms": 0.0,
                "prompt_tokens": 10,
                "output_tokens": 4,
                "prompt_text": "secret prompt text",
            }
        ),
        json.dumps({"request_id": "missing-fields", "arrival_ms": 0.0}),
    ],
)
def test_load_trace_jsonl_rejects_bad_rows(tmp_path: Path, bad_row: str) -> None:
    trace_path = _write_jsonl(tmp_path / "bad.jsonl", [bad_row])
    with pytest.raises(ValueError):
        load_trace_jsonl(trace_path)


def test_synthetic_profiles_are_deterministic_and_valid() -> None:
    for profile in sorted(SYNTHETIC_PROFILES):
        first = generate_synthetic_workload(profile, 10, seed=7)
        second = generate_synthetic_workload(profile, 10, seed=7)
        assert first == second
        assert len(first) == 10
        assert [item.arrival_ms for item in first] == sorted(
            item.arrival_ms for item in first
        )
        for request in first:
            request.validate()
            assert request.prompt_tokens > 0
            assert request.output_tokens > 0
            assert 0 <= request.prefix_hit_tokens <= request.prompt_tokens
            assert 0.0 <= request.spec_accept_rate <= 1.0

    with pytest.raises(ValueError):
        generate_synthetic_workload("unknown_profile", 4)
    with pytest.raises(ValueError):
        generate_synthetic_workload("interactive_coding", -1)


def test_simulation_is_deterministic_across_synthetic_profiles() -> None:
    hw = hardware_profile("m5_ultra_96gb")
    ladder = default_ladder(max_active=4)
    expected_coverage = {
        "modeled_buckets": 4,
        "shapes_below_width_two": 0,
        "extra_shapes_sharing_bucket": 1,
        "buckets_with_multiple_shapes": 1,
        "total_shapes": 5,
    }
    assert ladder.packed_spec_shapes == (
        (1, 4),
        (2, 4),
        (4, 4),
        (8, 3),
        (8, 4),
    )
    assert compute_packed_coverage(ladder.packed_spec_shapes).to_dict() == expected_coverage

    for profile in ("interactive_coding", "long_context_rag", "batched_throughput"):
        requests = generate_synthetic_workload(profile, 6, seed=3)
        report_a = simulate_workload(requests, ladder, hw)
        report_b = simulate_workload(requests, ladder, hw)
        assert report_a == report_b
        assert report_a.p50_ttft_ms > 0.0
        assert report_a.p95_ttft_ms >= report_a.p50_ttft_ms
        assert report_a.p50_tpot_ms > 0.0
        assert report_a.p95_tpot_ms >= report_a.p50_tpot_ms
        assert report_a.aggregate_tok_per_s > 0.0
        assert 1 <= report_a.peak_active_requests <= ladder.max_active
        assert 0 < report_a.peak_kv_pages <= ladder.total_kv_pages
        assert report_a.slot_state_bytes == (
            ladder.max_active * ladder.state_bytes_per_slot
        )
        assert report_a.packed_coverage == PackedCoverage(**expected_coverage)
        assert report_a.to_dict()["packed_coverage"] == expected_coverage
        assert "packed_coverage" in report_a.format_text()


def test_advisor_trims_oversized_ladder_on_concurrency_two_trace() -> None:
    hw = hardware_profile("m5_pro_64gb")
    stock_ladder = _stock_ladder(max_active=32)
    trace = _coding_trace()

    stock_report = simulate_workload(trace, stock_ladder, hw)
    assert stock_report.peak_active_requests == 2

    result = advise_ladder(
        trace,
        stock_ladder,
        hw,
        max_ttft_regression_pct=5.0,
        max_tpot_regression_pct=5.0,
    )

    assert result.recommended_ladder.max_active < stock_ladder.max_active
    assert result.recommended_ladder.max_active <= 3
    assert result.recommended_ladder.max_active >= stock_report.peak_active_requests
    assert result.recommended.peak_active_requests <= result.recommended_ladder.max_active

    expected_state = (
        stock_ladder.max_active - result.recommended_ladder.max_active
    ) * stock_ladder.state_bytes_per_slot
    assert result.reclaimed_state_bytes == expected_state
    assert result.reclaimed_state_bytes > 0
    assert result.reclaimed_state_kv_page_equivalents == (
        expected_state // stock_ladder.kv_bytes_per_page
    )
    assert result.reclaimed_state_kv_page_equivalents > 0

    # Unused top prefill buckets and oversized decode/spec buckets are trimmed.
    assert 8192 not in result.recommended_ladder.prefill_buckets
    assert max(result.recommended_ladder.prefill_buckets) == 1024
    assert max(result.recommended_ladder.decode_batches) <= 2
    assert (8, 4) not in result.recommended_ladder.packed_spec_shapes
    assert result.recommended_ladder.packed_spec_shapes == ((1, 4), (2, 4))

    # Metrics stay within tolerance and packed coverage is reported in both forms.
    assert result.ttft_regression_pct <= 5.0 + 1e-9
    assert result.tpot_regression_pct <= 5.0 + 1e-9
    assert result.recommended.p95_ttft_ms <= result.stock.p95_ttft_ms * 1.05 + 1e-9
    assert result.recommended.p95_tpot_ms <= result.stock.p95_tpot_ms * 1.05 + 1e-9

    payload = result.to_dict()
    assert payload["reclaimed_state_bytes"] == result.reclaimed_state_bytes
    assert payload["reclaimed_state_kv_page_equivalents"] == result.reclaimed_state_kv_page_equivalents
    assert "packed_coverage" in payload["stock"]
    assert "packed_coverage" in payload["recommended"]
    json.dumps(payload)

    text = result.format_text()
    assert "packed_coverage" in text
    assert "modeled_buckets" in text
    assert "Recommended ladder" in text


def test_packed_coverage_reports_duplicates_below_two_and_shared_buckets() -> None:
    shapes = ((1, 1), (1, 2), (8, 3), (8, 4), (8, 4))
    coverage = compute_packed_coverage(shapes)
    assert coverage == PackedCoverage(
        modeled_buckets=2,
        shapes_below_width_two=1,
        extra_shapes_sharing_bucket=3,
        buckets_with_multiple_shapes=2,
        total_shapes=5,
    )

    ladder = LadderConfig(
        max_active=2,
        prefill_buckets=(64, 256),
        decode_batches=(1, 2),
        packed_spec_shapes=shapes,
        page_tokens=64,
        kv_bytes_per_page=1024,
        state_bytes_per_slot=2048,
        total_kv_pages=128,
    )
    ladder.validate()
    hw = hardware_profile("m5_ultra_256gb")
    report = simulate_workload(
        [TraceRequest("r0", 0.0, 100, 4, spec_accept_rate=0.0)],
        ladder,
        hw,
    )
    assert report.packed_coverage == coverage

    as_dict = report.to_dict()
    assert as_dict["packed_coverage"] == coverage.to_dict()
    assert json.loads(json.dumps(as_dict))["packed_coverage"]["total_shapes"] == 5

    text = report.format_text()
    for key, value in coverage.to_dict().items():
        assert f"{key}: {value}" in text


def test_ladder_validation_rejects_invalid_configs() -> None:
    with pytest.raises(ValueError):
        LadderConfig(
            max_active=0,
            prefill_buckets=(64,),
            decode_batches=(1,),
            packed_spec_shapes=(),
        ).validate()
    with pytest.raises(ValueError):
        LadderConfig(
            max_active=2,
            prefill_buckets=(),
            decode_batches=(1,),
            packed_spec_shapes=(),
        ).validate()
    with pytest.raises(ValueError):
        LadderConfig(
            max_active=2,
            prefill_buckets=(64,),
            decode_batches=(1,),
            packed_spec_shapes=((0, 4),),
        ).validate()
    with pytest.raises(ValueError):
        hardware_profile("unknown-preset")
    assert set(HARDWARE_PRESETS) == {
        "m5_pro_64gb",
        "m5_ultra_96gb",
        "m5_ultra_256gb",
    }


def test_cli_json_smoke_with_trace_and_synthetic(tmp_path: Path) -> None:
    trace_path = tmp_path / "cli_trace.jsonl"
    write_trace_jsonl(trace_path, _coding_trace())

    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.scheduling_sim.cli",
            "--trace",
            str(trace_path),
            "--preset",
            "m5_ultra_96gb",
            "--max-active",
            "16",
            "--json",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    payload = json.loads(completed.stdout)
    assert payload["request_count"] == 2
    assert payload["preset"] == "m5_ultra_96gb"
    assert "packed_coverage" in payload
    assert set(payload["packed_coverage"]) == {
        "modeled_buckets",
        "shapes_below_width_two",
        "extra_shapes_sharing_bucket",
        "buckets_with_multiple_shapes",
        "total_shapes",
    }
    assert payload["packed_coverage"] == payload["stock"]["packed_coverage"]
    assert "packed_coverage" in payload["recommended"]
    assert payload["recommended"]["packed_coverage"]["total_shapes"] < 5
    assert payload["reclaimed_state_bytes"] > 0
    assert payload["reclaimed_state_kv_page_equivalents"] > 0

    synthetic = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.scheduling_sim.cli",
            "--synthetic",
            "interactive_coding",
            "--count",
            "4",
            "--seed",
            "2",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert synthetic.returncode == 0, synthetic.stderr
    assert "packed_coverage" in synthetic.stdout
    assert "modeled_buckets" in synthetic.stdout
