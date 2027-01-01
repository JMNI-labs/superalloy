"""Universal lossless weight/scale/table compaction policy for ``smelt``.

Defines the recipe-free :class:`CompactMode` enum, validator, CLI help text,
and backward-compatible recipe-hook signature inspection helper shared by
``smelt plan``, ``smelt export``, ``smelt rebuild``, and the preparation
pipeline.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable
from enum import StrEnum
from typing import Any


class CompactMode(StrEnum):
    """Bit-exact lossless weight/scale/table compression policy."""

    OFF = "off"
    SCALES = "scales"
    AUTO = "auto"
    MAX = "max"


DEFAULT_COMPACT_MODE: CompactMode = CompactMode.OFF
COMPACT_MODES: tuple[str, ...] = tuple(mode.value for mode in CompactMode)

COMPACT_CLI_HELP: str = (
    "Bit-exact lossless weight/scale/table compression policy: "
    "off = uncompressed, "
    "scales = zero-LUT packed block scales, "
    "auto = scales + BF16 PairHuff v2 + wide FP8 lm_head + SSD PLE, "
    "max = auto + all eligible FP8 projections "
    "(default: off)."
)


def validate_compact_mode(value: str | CompactMode) -> CompactMode:
    """Validate and normalize a compact mode string or :class:`CompactMode`."""
    if isinstance(value, CompactMode):
        return value
    if not isinstance(value, str):
        raise ValueError(
            f"compact mode must be a string or CompactMode, got {type(value).__name__}"
        )
    try:
        return CompactMode(value)
    except ValueError:
        allowed = ", ".join(COMPACT_MODES)
        raise ValueError(
            f"invalid compact mode {value!r}; expected one of: {allowed}"
        ) from None


def hook_accepts_compact(hook: Callable[..., Any]) -> bool:
    """Return True iff ``hook`` accepts a ``compact=...`` keyword argument.

    Used to preserve 100% backward compatibility with existing recipe
    ``build_prepared_artifacts`` callables that do not yet declare a
    ``compact`` parameter or ``**kwargs``.
    """
    try:
        sig = inspect.signature(hook)
    except (TypeError, ValueError):
        return False
    for param in sig.parameters.values():
        if param.kind is inspect.Parameter.VAR_KEYWORD:
            return True
        if param.name == "compact" and param.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            return True
    return False


__all__ = [
    "COMPACT_CLI_HELP",
    "COMPACT_MODES",
    "CompactMode",
    "DEFAULT_COMPACT_MODE",
    "hook_accepts_compact",
    "validate_compact_mode",
]
