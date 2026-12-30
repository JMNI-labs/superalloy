#!/usr/bin/env python3
"""Lockstep release version bumper for the superalloy workspace.

Keeps the ``[package]`` version in every top-level Cargo crate manifest, the
``[project]`` version in ``pyproject.toml`` (root and top-level projects such as
``crucible/pyproject.toml``), and the local ``[[package]]`` entries in every
top-level ``Cargo.lock`` at a single SemVer version. Only each manifest's own
version line and the versions of local path/workspace crates in lockfiles are
rewritten; dependency version specifiers and external (registry/git) lockfile
packages are never touched.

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
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

DEFAULT_ROOT = Path(__file__).resolve().parent.parent

SEMVER_PATTERN = re.compile(r"^\d+\.\d+\.\d+(?:-[0-9A-Za-z.-]+)?$")

# Section headers include TOML tables (``[package]``) and arrays of tables
# (``[[package]]``); the name captures the bare header text.
_SECTION_HEADER = re.compile(
    r"^\s*\[+(?P<name>[^\[\]]+)\]+(?P<rest>\s*(?:#.*)?)$"
)
_VERSION_LINE = re.compile(
    r'^(?P<prefix>\s*version\s*=\s*)(?P<quote>["\'])(?P<version>[^"\']+)(?P=quote)(?P<suffix>\s*(?:#.*)?)$'
)
_NAME_LINE = re.compile(
    r'^\s*name\s*=\s*(?P<quote>["\'])(?P<name>[^"\']+)(?P=quote)(?P<suffix>\s*(?:#.*)?)$'
)
_SOURCE_LINE = re.compile(r"^\s*source\s*=")

# Cargo manifests carry their own version under [package]; pyproject.toml under
# [project]. Cargo files fall back to [project] only if no [package] exists.
_CRATE_SECTIONS: tuple[str, ...] = ("package", "project")
_PYPROJECT_SECTIONS: tuple[str, ...] = ("project",)

# Top-level directories that hold local research checkouts, caches, or build
# output rather than workspace members.
_IGNORED_DIRS: frozenset[str] = frozenset(
    {"research", ".venv", ".git", "target", "build", "dist", "node_modules"}
)

_LOCK_PACKAGE_HEADER = re.compile(r"^\s*\[\[package\]\]\s*(?:#.*)?$")
_LOCK_SECTION_START = re.compile(r"^\s*\[")


@dataclass(frozen=True)
class VersionCheckResult:
    """Outcome of comparing every discovered manifest against the common version."""

    version: str | None
    manifests: tuple[Path, ...]
    versions: dict[Path, str]
    mismatches: list[tuple[Path, str]]
    lockfiles: tuple[Path, ...] = ()
    lockfile_versions: dict[Path, dict[str, str]] = field(default_factory=dict)
    lockfile_mismatches: list[tuple[Path, str, str]] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return (
            bool(self.manifests)
            and not self.mismatches
            and not self.lockfile_mismatches
        )


@dataclass(frozen=True)
class ManifestChange:
    """A single manifest's or lockfile's before/after version for a bump operation."""

    path: Path
    old_version: str
    new_version: str
    changed: bool


@dataclass(frozen=True)
class _LockPackage:
    """Parsed fields of a single ``[[package]]`` block in a ``Cargo.lock``."""

    name: str | None
    version: str | None
    version_line: int | None
    has_source: bool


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


def _is_ignored_child(path: Path, root: Path) -> bool:
    try:
        relative = path.relative_to(root)
    except ValueError:
        return False
    return bool(relative.parts) and relative.parts[0] in _IGNORED_DIRS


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


def _read_package_name(path: Path) -> str | None:
    """Read the ``[package]`` ``name`` field from a Cargo manifest."""

    text = Path(path).read_text(encoding="utf-8")
    section: str | None = None
    for raw_line in text.splitlines(keepends=True):
        body, _ = _split_line_ending(raw_line)
        header = _SECTION_HEADER.match(body)
        if header:
            section = header.group("name").strip()
            continue
        if section == "package":
            match = _NAME_LINE.match(body)
            if match:
                return match.group("name")
    return None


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


def _manifest_version_or_none(path: Path) -> str | None:
    try:
        return read_manifest_version(path)
    except ValueError:
        return None


def find_manifests(root: Path = DEFAULT_ROOT) -> list[Path]:
    """Discover all workspace manifests under ``root``.

    Includes top-level ``*/Cargo.toml`` manifests that carry a ``[package]``
    version, top-level ``*/pyproject.toml`` projects (for example
    ``crucible/pyproject.toml``), and the root ``pyproject.toml``. Ignored
    directories (``research``, caches, build output) and nested vendor
    checkouts are skipped.
    """

    root = Path(root)
    manifests: list[Path] = []

    for cargo in sorted(root.glob("*/Cargo.toml")):
        if not cargo.is_file() or _is_ignored_child(cargo, root):
            continue
        if _manifest_version_or_none(cargo) is None:
            continue
        manifests.append(cargo)

    for pyproject in sorted(root.glob("*/pyproject.toml")):
        if not pyproject.is_file() or _is_ignored_child(pyproject, root):
            continue
        if _manifest_version_or_none(pyproject) is None:
            continue
        manifests.append(pyproject)

    root_pyproject = root / "pyproject.toml"
    if root_pyproject.is_file() and _manifest_version_or_none(root_pyproject) is not None:
        manifests.append(root_pyproject)
    return manifests


def find_lockfiles(root: Path = DEFAULT_ROOT) -> list[Path]:
    """Discover all top-level ``*/Cargo.lock`` files under ``root``."""

    root = Path(root)
    lockfiles: list[Path] = []
    for lockfile in sorted(root.glob("*/Cargo.lock")):
        if not lockfile.is_file() or _is_ignored_child(lockfile, root):
            continue
        lockfiles.append(lockfile)
    return lockfiles


def _local_crate_names_from_manifests(manifests: Sequence[Path]) -> set[str]:
    names: set[str] = set()
    for manifest in manifests:
        if manifest.name != "Cargo.toml":
            continue
        name = _read_package_name(manifest)
        if name is not None:
            names.add(name)
    return names


def local_crate_names(root: Path = DEFAULT_ROOT) -> set[str]:
    """Return the ``[package] name`` of every discovered Cargo manifest."""

    return _local_crate_names_from_manifests(find_manifests(root))


def _lockfile_package_blocks(lines: list[str]) -> list[tuple[int, int]]:
    """Return ``(start, end)`` content slices for each ``[[package]]`` block."""

    blocks: list[tuple[int, int]] = []
    content_start: int | None = None
    for index, raw_line in enumerate(lines):
        body, _ = _split_line_ending(raw_line)
        if _LOCK_SECTION_START.match(body):
            if content_start is not None:
                blocks.append((content_start, index))
                content_start = None
            if _LOCK_PACKAGE_HEADER.match(body):
                content_start = index + 1
    if content_start is not None:
        blocks.append((content_start, len(lines)))
    return blocks


def _parse_lock_package(
    lines: list[str], start: int, end: int
) -> _LockPackage | None:
    name: str | None = None
    version: str | None = None
    version_line: int | None = None
    has_source = False
    for index in range(start, end):
        body, _ = _split_line_ending(lines[index])
        if name is None:
            name_match = _NAME_LINE.match(body)
            if name_match:
                name = name_match.group("name")
                continue
        if _SOURCE_LINE.match(body):
            has_source = True
            continue
        if version_line is None:
            version_match = _VERSION_LINE.match(body)
            if version_match:
                version = version_match.group("version")
                version_line = index
    if name is None:
        return None
    return _LockPackage(
        name=name,
        version=version,
        version_line=version_line,
        has_source=has_source,
    )


def _local_lockfile_versions(
    text: str, local_crates: set[str]
) -> dict[str, str]:
    """Return ``{package_name: version}`` for local (sourceless) packages."""

    lines = text.splitlines(keepends=True)
    versions: dict[str, str] = {}
    for start, end in _lockfile_package_blocks(lines):
        package = _parse_lock_package(lines, start, end)
        if (
            package is None
            or package.has_source
            or package.name not in local_crates
            or package.version is None
        ):
            continue
        versions[package.name] = package.version
    return versions


def read_lockfile_local_versions(
    path: Path, local_crates: set[str]
) -> dict[str, str]:
    """Read local workspace/path package versions from a ``Cargo.lock``."""

    text = Path(path).read_text(encoding="utf-8")
    return _local_lockfile_versions(text, local_crates)


def rewrite_lockfile_versions(
    text: str,
    local_crates: set[str],
    new_version: str,
) -> tuple[str, int]:
    """Rewrite local workspace/path crate versions in ``Cargo.lock`` text.

    A ``[[package]]`` block is treated as local if and only if its ``name`` is
    in ``local_crates`` and it has no ``source`` field (external registry/git
    packages are always left untouched). Returns ``(new_text, updated_count)``
    where ``updated_count`` is the number of local blocks whose version line
    changed.
    """

    validate_semver(new_version)
    lines = text.splitlines(keepends=True)
    updated = 0
    for start, end in _lockfile_package_blocks(lines):
        package = _parse_lock_package(lines, start, end)
        if (
            package is None
            or package.has_source
            or package.name not in local_crates
            or package.version_line is None
        ):
            continue
        if package.version == new_version:
            continue
        body, ending = _split_line_ending(lines[package.version_line])
        match = _VERSION_LINE.match(body)
        assert match is not None  # guaranteed by _parse_lock_package
        quote = match.group("quote")
        lines[package.version_line] = (
            f"{match.group('prefix')}{quote}{new_version}{quote}"
            f"{match.group('suffix')}{ending}"
        )
        updated += 1
    return "".join(lines), updated


def check_versions(root: Path = DEFAULT_ROOT) -> VersionCheckResult:
    """Check that every manifest and local lockfile package shares one version."""

    root = Path(root)
    manifests = find_manifests(root)
    versions = {manifest: read_manifest_version(manifest) for manifest in manifests}
    lockfiles = tuple(find_lockfiles(root))
    if not versions:
        return VersionCheckResult(
            version=None,
            manifests=(),
            versions={},
            mismatches=[],
            lockfiles=lockfiles,
        )
    canonical = Counter(versions.values()).most_common(1)[0][0]
    mismatches = [
        (manifest, version)
        for manifest, version in versions.items()
        if version != canonical
    ]
    local_crates = _local_crate_names_from_manifests(manifests)
    lockfile_versions: dict[Path, dict[str, str]] = {}
    lockfile_mismatches: list[tuple[Path, str, str]] = []
    for lockfile in lockfiles:
        entries = read_lockfile_local_versions(lockfile, local_crates)
        lockfile_versions[lockfile] = entries
        for name, version in entries.items():
            if version != canonical:
                lockfile_mismatches.append((lockfile, name, version))
    return VersionCheckResult(
        version=canonical,
        manifests=tuple(manifests),
        versions=versions,
        mismatches=mismatches,
        lockfiles=lockfiles,
        lockfile_versions=lockfile_versions,
        lockfile_mismatches=lockfile_mismatches,
    )


def bump_versions(
    root: Path,
    new_version: str,
    *,
    dry_run: bool = False,
) -> list[ManifestChange]:
    """Set every discovered manifest and local lockfile entry to ``new_version``.

    Returns one ``ManifestChange`` per manifest plus one per ``*/Cargo.lock``
    that contains local crate entries. With ``dry_run=True`` nothing is written
    and ``changed`` reports whether the file would change.
    """

    validate_semver(new_version)
    root = Path(root)
    changes: list[ManifestChange] = []
    manifests = find_manifests(root)
    for manifest in manifests:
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

    local_crates = _local_crate_names_from_manifests(manifests)
    for lockfile in find_lockfiles(root):
        text = lockfile.read_text(encoding="utf-8")
        local_versions = _local_lockfile_versions(text, local_crates)
        if not local_versions:
            continue
        new_text, updated = rewrite_lockfile_versions(text, local_crates, new_version)
        if updated and not dry_run:
            lockfile.write_text(new_text, encoding="utf-8")
        distinct = sorted(set(local_versions.values()))
        old_version = distinct[0] if len(distinct) == 1 else ",".join(distinct)
        changes.append(
            ManifestChange(
                path=lockfile,
                old_version=old_version,
                new_version=new_version,
                changed=updated > 0,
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
            "Cargo crate manifests, pyproject.toml projects, and local crates "
            "in Cargo.lock files."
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
        help="print the current version and verify all manifests and lockfiles agree",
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
            print(
                f"{result.version} ({len(result.manifests)} manifests and "
                f"{len(result.lockfiles)} lockfiles match)"
            )
            return 0
        print(
            f"version mismatch: expected {result.version} "
            f"({len(result.mismatches)} of {len(result.manifests)} manifests "
            f"differ, {len(result.lockfile_mismatches)} local package entries in "
            f"{len(result.lockfiles)} lockfiles differ)",
            file=sys.stderr,
        )
        for path, version in result.mismatches:
            print(
                f"  {_display_path(path, root)}: found {version}, expected {result.version}",
                file=sys.stderr,
            )
        for path, name, version in result.lockfile_mismatches:
            print(
                f"  {_display_path(path, root)}: local package {name} found "
                f"{version}, expected {result.version}",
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
        f"{prefix}{verb} {changed_count} of {len(changes)} manifests and "
        f"lockfiles to {args.new_version}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
