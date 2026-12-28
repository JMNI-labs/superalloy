"""Prompt-free workload trace loading and deterministic synthetic workload generation.

The trace format intentionally carries token counts and scheduling hints only; no
prompt text or model-specific metadata is accepted.
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

_TRACE_KEYS: frozenset[str] = frozenset(
    {
        "request_id",
        "arrival_ms",
        "prompt_tokens",
        "output_tokens",
        "prefix_hit_tokens",
        "spec_accept_rate",
    }
)

SYNTHETIC_PROFILES: frozenset[str] = frozenset(
    {"interactive_coding", "long_context_rag", "batched_throughput"}
)


@dataclass(frozen=True, slots=True)
class TraceRequest:
    """A prompt-free request description used by the offline simulator."""

    request_id: str
    arrival_ms: float
    prompt_tokens: int
    output_tokens: int
    prefix_hit_tokens: int = 0
    spec_accept_rate: float = 0.0

    def validate(self) -> None:
        if not isinstance(self.request_id, str) or not self.request_id.strip():
            raise ValueError("request_id must be a non-empty string")
        if isinstance(self.arrival_ms, bool) or not isinstance(self.arrival_ms, (int, float)):
            raise ValueError(f"arrival_ms must be numeric for {self.request_id!r}")
        if not math.isfinite(float(self.arrival_ms)) or self.arrival_ms < 0:
            raise ValueError(f"arrival_ms must be finite and >= 0 for {self.request_id!r}")
        if isinstance(self.prompt_tokens, bool) or not isinstance(self.prompt_tokens, int):
            raise ValueError(f"prompt_tokens must be an integer for {self.request_id!r}")
        if self.prompt_tokens <= 0:
            raise ValueError(f"prompt_tokens must be > 0 for {self.request_id!r}")
        if isinstance(self.output_tokens, bool) or not isinstance(self.output_tokens, int):
            raise ValueError(f"output_tokens must be an integer for {self.request_id!r}")
        if self.output_tokens <= 0:
            raise ValueError(f"output_tokens must be > 0 for {self.request_id!r}")
        if isinstance(self.prefix_hit_tokens, bool) or not isinstance(
            self.prefix_hit_tokens, int
        ):
            raise ValueError(f"prefix_hit_tokens must be an integer for {self.request_id!r}")
        if self.prefix_hit_tokens < 0:
            raise ValueError(f"prefix_hit_tokens must be >= 0 for {self.request_id!r}")
        if self.prefix_hit_tokens > self.prompt_tokens:
            raise ValueError(
                f"prefix_hit_tokens ({self.prefix_hit_tokens}) must be <= prompt_tokens "
                f"({self.prompt_tokens}) for {self.request_id!r}"
            )
        if isinstance(self.spec_accept_rate, bool) or not isinstance(
            self.spec_accept_rate, (int, float)
        ):
            raise ValueError(f"spec_accept_rate must be numeric for {self.request_id!r}")
        rate = float(self.spec_accept_rate)
        if not math.isfinite(rate) or not (0.0 <= rate <= 1.0):
            raise ValueError(
                f"spec_accept_rate must be in [0, 1] for {self.request_id!r}"
            )

    def to_dict(self) -> dict[str, object]:
        return {
            "request_id": self.request_id,
            "arrival_ms": float(self.arrival_ms),
            "prompt_tokens": int(self.prompt_tokens),
            "output_tokens": int(self.output_tokens),
            "prefix_hit_tokens": int(self.prefix_hit_tokens),
            "spec_accept_rate": float(self.spec_accept_rate),
        }


def _require_number(raw: object, key: str, line_no: int) -> float:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ValueError(f"line {line_no}: {key} must be a finite number")
    value = float(raw)
    if not math.isfinite(value):
        raise ValueError(f"line {line_no}: {key} must be finite")
    return value


def _require_int(raw: object, key: str, line_no: int) -> int:
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise ValueError(f"line {line_no}: {key} must be an integer")
    return int(raw)


def load_trace_jsonl(path: Path) -> list[TraceRequest]:
    """Load a strict prompt-free JSONL workload trace.

    Each non-empty line must be a JSON object containing only trace metadata
    fields. Rows are validated individually and returned stably sorted by
    ``arrival_ms``.
    """

    trace_path = Path(path)
    requests: list[TraceRequest] = []
    with trace_path.open("r", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"line {line_no}: invalid JSON ({exc.msg})") from exc
            if not isinstance(payload, dict):
                raise ValueError(f"line {line_no}: row must be a JSON object")
            unknown = set(payload) - _TRACE_KEYS
            if unknown:
                raise ValueError(
                    f"line {line_no}: unsupported keys {sorted(unknown)}; "
                    "traces must be prompt-free"
                )
            missing = sorted({"request_id", "arrival_ms", "prompt_tokens", "output_tokens"} - set(payload))
            if missing:
                raise ValueError(f"line {line_no}: missing required keys {missing}")

            request_id = payload["request_id"]
            if not isinstance(request_id, str) or not request_id.strip():
                raise ValueError(f"line {line_no}: request_id must be a non-empty string")
            arrival_ms = _require_number(payload["arrival_ms"], "arrival_ms", line_no)
            prompt_tokens = _require_int(payload["prompt_tokens"], "prompt_tokens", line_no)
            output_tokens = _require_int(payload["output_tokens"], "output_tokens", line_no)
            prefix_hit_tokens = _require_int(
                payload.get("prefix_hit_tokens", 0), "prefix_hit_tokens", line_no
            )
            spec_accept_rate = _require_number(
                payload.get("spec_accept_rate", 0.0), "spec_accept_rate", line_no
            )

            request = TraceRequest(
                request_id=request_id,
                arrival_ms=arrival_ms,
                prompt_tokens=prompt_tokens,
                output_tokens=output_tokens,
                prefix_hit_tokens=prefix_hit_tokens,
                spec_accept_rate=spec_accept_rate,
            )
            try:
                request.validate()
            except ValueError as exc:
                raise ValueError(f"line {line_no}: {exc}") from exc
            requests.append(request)

    # Python's sort is stable, preserving file order for equal arrival times.
    return sorted(requests, key=lambda item: item.arrival_ms)


def _round3(value: float) -> float:
    return round(float(value), 3)


def generate_synthetic_workload(profile: str, count: int, seed: int = 0) -> list[TraceRequest]:
    """Generate a deterministic synthetic workload trace for a named profile."""

    if profile not in SYNTHETIC_PROFILES:
        raise ValueError(
            f"unknown synthetic profile {profile!r}; expected one of "
            f"{sorted(SYNTHETIC_PROFILES)}"
        )
    if isinstance(count, bool) or not isinstance(count, int):
        raise ValueError("count must be an integer")
    if count < 0:
        raise ValueError("count must be >= 0")

    rng = random.Random(seed)
    requests: list[TraceRequest] = []
    arrival = 0.0

    for index in range(count):
        if profile == "interactive_coding":
            if index > 0:
                arrival += rng.uniform(1500.0, 3500.0)
            prompt_tokens = rng.randint(400, 3500)
            output_tokens = rng.randint(80, 600)
            prefix_ratio = rng.uniform(0.15, 0.65)
            spec_accept_rate = rng.uniform(0.35, 0.75)
        elif profile == "long_context_rag":
            if index > 0:
                arrival += rng.uniform(2000.0, 6000.0)
            prompt_tokens = rng.randint(8000, 32000)
            output_tokens = rng.randint(100, 400)
            prefix_ratio = rng.uniform(0.30, 0.80)
            spec_accept_rate = rng.uniform(0.10, 0.35)
        else:  # batched_throughput
            if index > 0:
                if index % 4 == 0:
                    arrival += rng.uniform(900.0, 2000.0)
                else:
                    arrival += rng.uniform(0.0, 60.0)
            prompt_tokens = rng.randint(1024, 4096)
            output_tokens = rng.randint(300, 900)
            prefix_ratio = rng.uniform(0.05, 0.25)
            spec_accept_rate = rng.uniform(0.60, 0.95)

        prefix_hit_tokens = int(prompt_tokens * prefix_ratio)
        prefix_hit_tokens = max(0, min(prefix_hit_tokens, prompt_tokens))
        request = TraceRequest(
            request_id=f"{profile}-{index:04d}",
            arrival_ms=_round3(arrival),
            prompt_tokens=prompt_tokens,
            output_tokens=output_tokens,
            prefix_hit_tokens=prefix_hit_tokens,
            spec_accept_rate=_round3(spec_accept_rate),
        )
        request.validate()
        requests.append(request)

    return requests


def write_trace_jsonl(path: Path, requests: Iterable[TraceRequest]) -> None:
    """Write requests in the strict prompt-free JSONL format."""

    trace_path = Path(path)
    with trace_path.open("w", encoding="utf-8") as handle:
        for request in requests:
            request.validate()
            handle.write(json.dumps(request.to_dict(), sort_keys=True) + "\n")


__all__ = [
    "SYNTHETIC_PROFILES",
    "TraceRequest",
    "generate_synthetic_workload",
    "load_trace_jsonl",
    "write_trace_jsonl",
]
