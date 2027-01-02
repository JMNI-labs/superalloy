"""Molten-amber 3D cube and 16-bit SUPERALLOY ASCII banner for ``smelt export``.

Pure Python stdlib (zero external deps, zero environment-variable lookups, zero
model names). Emits exclusively to ``sys.stderr`` so ``stdout`` JSON/text output
remains machine-readable.
"""

from __future__ import annotations

import sys
from typing import TextIO

# 7-line 3x3x3 oblique 3D molten-amber lattice cube (17 cols wide per row).
CUBE_LINES: tuple[str, ...] = (
    "   ┌───┬───┬───┐ ",
    "  ╱ ░ ╱ ▒ ╱ ▓ ╱│ ",
    " ┌───┬───┬───┐█│ ",
    " │ ▒ │ ▓ │███│▓│ ",
    " │ ░ │ ▓ │▓▓▓│▒│ ",
    " │ ░ │ ▒ │▒▒▒│╱  ",
    " └───┴───┴───┘· ·",
)

# Crisp 16-bit blocky SUPERALLOY wordmark (49 cols wide).
WORDMARK_LINES: tuple[str, ...] = (
    "▄▀▀▀ █  █ █▀▀▄ █▀▀▀ █▀▀▄ ▄▀▀▄ █    █    ▄▀▀▄ █  █",
    "▀▀▀▄ █  █ █▄▄▀ █▀▀  █▄▄▀ █▄▄█ █    █    █  █ ▀▄▄▀",
    "▄▄▄▀ ▀▄▄▀ █    █▄▄▄ █  █ █  █ █▄▄▄ █▄▄▄ ▀▄▄▀  ██ ",
)

DEFAULT_SUBTITLE: str = "MAC-METAL ENGINE"

_ANSI_RESET = "\x1b[0m"
_ANSI_WHITE_HOT = "\x1b[1;38;5;229m"  # #FFF6B0
_ANSI_AMBER = "\x1b[1;38;5;214m"      # #F59E0B
_ANSI_ORANGE = "\x1b[38;5;202m"       # #E85A10
_ANSI_CRIMSON = "\x1b[38;5;124m"      # #A62408
_ANSI_EMBER = "\x1b[38;5;130m"        # #9A3412
_ANSI_OBSIDIAN = "\x1b[38;5;239m"     # #3A3D45
_ANSI_MUTED = "\x1b[38;5;245m"

_ANSI_WORDMARK_ROWS: tuple[str, ...] = (
    _ANSI_WHITE_HOT,
    _ANSI_AMBER,
    _ANSI_ORANGE,
)

_FRAME_CHARS: frozenset[str] = frozenset("┌┬┐├┼┤└┴┘│─╱╲")


def _ansi_for_cube_char(ch: str) -> str | None:
    if ch == "█":
        return _ANSI_WHITE_HOT
    if ch == "▓":
        return _ANSI_AMBER
    if ch == "▒":
        return _ANSI_ORANGE
    if ch == "░":
        return _ANSI_CRIMSON
    if ch == "·":
        return _ANSI_EMBER
    if ch in _FRAME_CHARS:
        return _ANSI_OBSIDIAN
    return None


def _colorize_cube_line(line: str, *, use_color: bool) -> str:
    if not use_color:
        return line
    out: list[str] = []
    for ch in line:
        code = _ansi_for_cube_char(ch)
        if code is not None:
            out.append(f"{code}{ch}{_ANSI_RESET}")
        else:
            out.append(ch)
    return "".join(out)


def format_export_banner(
    *,
    subtitle: str = DEFAULT_SUBTITLE,
    detail_line_1: str = "",
    detail_line_2: str = "",
    use_color: bool = False,
) -> str:
    """Format the 7-line 3D molten cube + 16-bit SUPERALLOY export banner."""
    rows: list[str] = []
    for i, cube in enumerate(CUBE_LINES):
        left = _colorize_cube_line(cube, use_color=use_color)
        right = ""
        if i == 0:
            right = f"{_ANSI_AMBER}{subtitle}{_ANSI_RESET}" if use_color else subtitle
        elif 1 <= i <= 3:
            wm = WORDMARK_LINES[i - 1]
            right = f"{_ANSI_WORDMARK_ROWS[i - 1]}{wm}{_ANSI_RESET}" if use_color else wm
        elif i == 5 and detail_line_1:
            right = f"{_ANSI_WHITE_HOT}{detail_line_1}{_ANSI_RESET}" if use_color else detail_line_1
        elif i == 6 and detail_line_2:
            right = f"{_ANSI_MUTED}{detail_line_2}{_ANSI_RESET}" if use_color else detail_line_2
        rows.append(f"{left}   {right}".rstrip())
    return "\n".join(rows)


def print_export_banner(
    *,
    subtitle: str = DEFAULT_SUBTITLE,
    detail_line_1: str = "",
    detail_line_2: str = "",
    stream: TextIO | None = None,
    use_color: bool | None = None,
) -> None:
    """Emit the SUPERALLOY export banner to ``stderr`` (never ``stdout``)."""
    target = sys.stderr if stream is None else stream
    if use_color is None:
        try:
            color = bool(target.isatty())
        except Exception:
            color = False
    else:
        color = use_color
    print(
        format_export_banner(
            subtitle=subtitle,
            detail_line_1=detail_line_1,
            detail_line_2=detail_line_2,
            use_color=color,
        ),
        file=target,
    )


__all__ = [
    "CUBE_LINES",
    "DEFAULT_SUBTITLE",
    "WORDMARK_LINES",
    "format_export_banner",
    "print_export_banner",
]
