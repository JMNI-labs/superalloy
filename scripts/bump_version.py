#!/usr/bin/env python3
"""Lockstep release version bumper for the superalloy workspace.

Keeps the ``[package]`` version in every top-level Cargo crate manifest and the
``[project]`` version in ``pyproject.toml`` at a single SemVer version. Only the
manifest's own version line is rewritten; dependency version specifiers are
never touched.

Usage:
    python3 scripts/bump_version.py --check
    python3 scripts/bump_version.py 0.2.0
    python3 scripts/bump_version.py 0.2.0 --dry-run
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

DEFAULT_ROOT = Path(__file__).resolve().parent.parent

SEMVER_PATTERN = re.compile(r"^\d+\.\d+\.\d+(?:-[0-9A-Za-z.-]+)?$")

_SECTION_HEADER = re.compile(r"^\s*\[(?P<name>[^\[\]]+)\]\s*(?:#.*)?$")
_VERSION_LINE = re.compile(
    r'^(?P<prefix>\s*version\s*=\s*)(?P<quote>["\'])(?P<version>[^"\']+)(?P=quote)(?P<suffix>\s*(?:#.*)?)$'
)

# Cargo manifests carry their own version under [package]; pyproject.toml under
# [project]. Cargo files fall back to [project] only if no [package] exists.
_CRATE_SECTIONS: tuple[str, ...] = ("package", "project")
_PYPROJECT_SECTIONS: tuple[str, ...] = ("project",)


@dataclass(frozen=True)
class VersionCheckResult:
    """Outcome of comparing every discovered manifest against the common version."""

    version: str | None
    manifests: tuple[Path, ...]
    versions: dict[Path, str]
    mismatches: list[tuple[Path, str]]

    @property
    def ok(self) -> bool:
        return bool(self.manifests) and not self.mismatches


@dataclass(frozen=True)
class ManifestChange:
    """A single manifest's before/after version for a bump operation."""

    path: Path
    old_version: str
    new_version: str
    changed: bool


def validate_semver(version: str) -> str:
    """Return ``version`` if it is a valid SemVer string, else raise ``ValueError``."""

    if not isinstance(version, str) or not SEMVER_PATTERN.fullmatch(version):
        raise ValueError(
            f"invalid SemVer version {version!r}: expected MAJOR.MINOR.PATCH[-PRERELEASE]"
        )
    return version


def _target_sections(path: Path) -> tuple[str, ...]:
    return _PYPROJECT_SECTIONS if path.name == "pyproject.toml" else _CRATE_SECTIONS


def _split_line_ending(line: str) -> tuple[str, str]:
    if line.endswith("\r\n"):
        return line[:-2], "\r\n"
    if line.endswith("\n"):
        return line[:-1], "\n"
    if line.endswith("\r"):
        return line[:-1], "\r"
    return line, ""


def _locate_version_line(path: Path) -> tuple[list[str], int, str]:
    """Locate the manifest's own version line.

    Returns ``(lines, index, version)`` where ``lines`` is the split-with-line-
    endings text and ``index`` points at the matched ``version = "..."`` line.
    Raises ``ValueError`` when the file has no version line in a target section.
    """

    text = path.read_text(encoding="utf-8")
    lines = text.splitlines(keepends=True)
    wanted = _target_sections(path)
    section: str | None = None
    for index, raw_line in enumerate(lines):
        body, _ = _split_line_ending(raw_line)
        header = _SECTION_HEADER.match(body)
        if header:
            section = header.group("name").strip()
            continue
        if section in wanted:
            match = _VERSION_LINE.match(body)
            if match:
                return lines, index, match.group("version")
    expected = " or ".join(f"[{name}]" for name in wanted)
    raise ValueError(f"{path}: no version = \"...\" line found in {expected}")


def read_manifest_version(path: Path) -> str:
    """Read the package/project version from a single manifest."""

    _, _, version = _locate_version_line(Path(path))
    return version


def rewrite_manifest_version(
    path: Path,
    new_version: str,
    *,
    dry_run: bool = False,
) -> tuple[str, str]:
    """Rewrite a manifest's own version line in place.

    Returns ``(old_version, new_version)``. When ``dry_run`` is true the file is
    left untouched. Dependency version lines are never modified.
    """

    validate_semver(new_version)
    manifest_path = Path(path)
    lines, index, old_version = _locate_version_line(manifest_path)
    if old_version == new_version:
        return old_version, new_version

    body, ending = _split_line_ending(lines[index])
    match = _VERSION_LINE.match(body)
    assert match is not None  # guaranteed by _locate_version_line
    quote = match.group("quote")
    replacement = f"{match.group('prefix')}{quote}{new_version}{quote}{match.group('suffix')}"
    lines[index] = replacement + ending
    if not dry_run:
        manifest_path.write_text("".join(lines), encoding="utf-8")
    return old_version, new_version


def find_manifests(root: Path = DEFAULT_ROOT) -> list[Path]:
    """Discover all top-level crate manifests plus ``pyproject.toml``.

    Only direct ``*/Cargo.toml`` children containing a ``[package]``-style
    version line are included, so vendored/nested research checkouts are
    ignored.
    """

    root = Path(root)
    manifests: list[Path] = []
    for cargo in sorted(root.glob("*/Cargo.toml")):
        if not cargo.is_file():
            continue
        try:
            read_manifest_version(cargo)
        except ValueError:
            continue
        manifests.append(cargo)

    pyproject = root / "pyproject.toml"
    if pyproject.is_file():
        try:
            read_manifest_version(pyproject)
        except ValueError:
            pass
        else:
            manifests.append(pyproject)
    return manifests


def check_versions(root: Path = DEFAULT_ROOT) -> VersionCheckResult:
    """Check whether every manifest shares one version."""

    manifests = find_manifests(root)
    versions = {manifest: read_manifest_version(manifest) for manifest in manifests}
    if not versions:
        return VersionCheckResult(
            version=None,
            manifests=(),
            versions={},
            mismatches=[],
        )
    canonical = Counter(versions.values()).most_common(1)[0][0]
    mismatches = [
        (manifest, version)
        for manifest, version in versions.items()
        if version != canonical
    ]
    return VersionCheckResult(
        version=canonical,
        manifests=tuple(manifests),
        versions=versions,
        mismatches=mismatches,
    )


def bump_versions(
    root: Path,
    new_version: str,
    *,
    dry_run: bool = False,
) -> list[ManifestChange]:
    """Set every discovered manifest to ``new_version``.

    Returns one ``ManifestChange`` per manifest. With ``dry_run=True`` nothing
    is written and ``changed`` reports whether the file would change.
    """

    validate_semver(new_version)
    changes: list[ManifestChange] = []
    for manifest in find_manifests(root):
        old_version = read_manifest_version(manifest)
        rewrite_manifest_version(manifest, new_version, dry_run=dry_run)
        changes.append(
            ManifestChange(
                path=manifest,
                old_version=old_version,
                new_version=new_version,
                changed=old_version != new_version,
            )
        )
    return changes


def _display_path(path: Path, root: Path) -> str:
    try:
        return str(path.relative_to(root))
    except ValueError:
        return str(path)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="bump_version.py",
        description=(
            "Bump or check the lockstep release version across all superalloy "
            "Cargo crate manifests and pyproject.toml."
        ),
    )
    parser.add_argument(
        "new_version",
        nargs="?",
        help="new SemVer version to apply to every manifest",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="print the current version and verify all manifests agree",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="report planned updates without modifying any files",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=DEFAULT_ROOT,
        help="repository root to scan (default: repo containing this script)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point. Returns a process exit code."""

    parser = _build_parser()
    args = parser.parse_args(argv)
    root: Path = args.root

    if args.check:
        if args.new_version is not None:
            parser.error("--check cannot be combined with a new version")
        if args.dry_run:
            parser.error("--dry-run is only valid when bumping to a new version")
        result = check_versions(root)
        if not result.manifests:
            print(f"error: no manifests found under {root}", file=sys.stderr)
            return 1
        if result.ok:
            print(f"{result.version} ({len(result.manifests)} manifests match)")
            return 0
        print(
            f"version mismatch: expected {result.version} "
            f"({len(result.mismatches)} of {len(result.manifests)} manifests differ)",
            file=sys.stderr,
        )
        for path, version in result.mismatches:
            print(
                f"  {_display_path(path, root)}: found {version}, expected {result.version}",
                file=sys.stderr,
            )
        return 1

    if args.new_version is None:
        parser.error("provide a NEW_VERSION or --check")

    try:
        validate_semver(args.new_version)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    changes = bump_versions(root, args.new_version, dry_run=args.dry_run)
    if not changes:
        print(f"error: no manifests found under {root}", file=sys.stderr)
        return 1

    prefix = "[dry-run] " if args.dry_run else ""
    for change in changes:
        display = _display_path(change.path, root)
        if change.changed:
            print(f"{prefix}{display}: {change.old_version} -> {change.new_version}")
        else:
            print(f"{prefix}{display}: already at {change.new_version}")

    changed_count = sum(1 for change in changes if change.changed)
    verb = "would update" if args.dry_run else "updated"
    print(
        f"{prefix}{verb} {changed_count} of {len(changes)} manifests "
        f"to {args.new_version}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
