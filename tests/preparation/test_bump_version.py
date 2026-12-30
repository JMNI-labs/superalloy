"""Tests for the lockstep release version bumper in ``scripts/bump_version.py``."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from scripts.bump_version import (
    bump_versions,
    check_versions,
    find_manifests,
    main,
    read_manifest_version,
    rewrite_manifest_version,
    validate_semver,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts" / "bump_version.py"


def _cargo_manifest(name: str, version: str) -> str:
    return (
        "[package]\n"
        f'name = "{name}"\n'
        f'version = "{version}"\n'
        'edition = "2024"\n'
        'license = "AGPL-3.0-or-later"\n'
        "\n"
        "[lib]\n"
        'name = "demo"\n'
        'path = "src/lib.rs"\n'
        "\n"
        "[dependencies]\n"
        'serde = { version = "1.0", features = ["derive"] }\n'
        'libc = "0.2"\n'
        "\n"
        "[dev-dependencies]\n"
        'tempfile = "3"\n'
    )


def _pyproject(version: str) -> str:
    return (
        "[build-system]\n"
        'requires = ["setuptools>=75.0"]\n'
        'build-backend = "setuptools.build_meta"\n'
        "\n"
        "[project]\n"
        'name = "smelt"\n'
        f'version = "{version}"\n'
        'description = "demo"\n'
        "dependencies = [\n"
        '    "numpy>=2.0",\n'
        "]\n"
        "\n"
        "[project.optional-dependencies]\n"
        'dev = ["pytest>=8.0"]\n'
    )


def _make_workspace(root: Path, version: str = "0.1.0") -> Path:
    for name in ("crate-a", "crate-b"):
        crate_dir = root / name
        crate_dir.mkdir()
        (crate_dir / "Cargo.toml").write_text(
            _cargo_manifest(name, version), encoding="utf-8"
        )
    (root / "pyproject.toml").write_text(_pyproject(version), encoding="utf-8")
    return root


# ---------------------------------------------------------------------------
# SemVer validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "version",
    [
        "0.1.0",
        "1.2.3",
        "0.2.0-rc.1",
        "10.20.30-alpha.beta-1",
    ],
)
def test_validate_semver_accepts_valid_versions(version: str) -> None:
    assert validate_semver(version) == version


@pytest.mark.parametrize(
    "version",
    [
        "v0.1.0",
        "0.1",
        "abc",
        "",
        "1",
        "0.1.0.0",
        "0.1.0-",
        "1.2.3+build",
        " 0.1.0",
    ],
)
def test_validate_semver_rejects_invalid_versions(version: str) -> None:
    with pytest.raises(ValueError):
        validate_semver(version)


# ---------------------------------------------------------------------------
# Manifest discovery / reading
# ---------------------------------------------------------------------------


def test_find_manifests_discovers_top_level_crates_and_pyproject(tmp_path: Path) -> None:
    root = _make_workspace(tmp_path)

    # A virtual workspace manifest with no [package] version is ignored.
    workspace_dir = root / "virtual"
    workspace_dir.mkdir()
    (workspace_dir / "Cargo.toml").write_text(
        '[workspace]\nmembers = ["crate-a", "crate-b"]\n', encoding="utf-8"
    )
    # Nested manifests (e.g. vendored research checkouts) are not scanned.
    nested_dir = root / "nested" / "vendor"
    nested_dir.mkdir(parents=True)
    (nested_dir / "Cargo.toml").write_text(
        _cargo_manifest("vendored", "9.9.9"), encoding="utf-8"
    )

    manifests = find_manifests(root)
    assert manifests == [
        root / "crate-a" / "Cargo.toml",
        root / "crate-b" / "Cargo.toml",
        root / "pyproject.toml",
    ]
    assert read_manifest_version(root / "crate-a" / "Cargo.toml") == "0.1.0"
    assert read_manifest_version(root / "pyproject.toml") == "0.1.0"


def test_find_manifests_real_repo_has_twelve_crates_and_pyproject() -> None:
    manifests = find_manifests(REPO_ROOT)
    assert len(manifests) == 13
    cargo_manifests = [m for m in manifests if m.name == "Cargo.toml"]
    assert len(cargo_manifests) == 12
    assert [m for m in manifests if m.name == "pyproject.toml"] == [
        REPO_ROOT / "pyproject.toml"
    ]
    # Research checkouts under research/_repos are never discovered.
    assert all("research" not in m.parts for m in manifests)


# ---------------------------------------------------------------------------
# check_versions
# ---------------------------------------------------------------------------


def test_check_versions_passes_on_real_repo_root() -> None:
    result = check_versions(REPO_ROOT)
    assert result.ok
    assert result.version == "0.1.0"
    assert len(result.manifests) == 13
    assert not result.mismatches
    assert set(result.versions.values()) == {"0.1.0"}


def test_check_versions_passes_on_matching_workspace(tmp_path: Path) -> None:
    root = _make_workspace(tmp_path)
    result = check_versions(root)
    assert result.ok
    assert result.version == "0.1.0"
    assert len(result.manifests) == 3
    assert not result.mismatches


def test_check_versions_reports_drifted_manifest(tmp_path: Path) -> None:
    root = _make_workspace(tmp_path)
    drifted = root / "crate-b" / "Cargo.toml"
    drifted.write_text(_cargo_manifest("crate-b", "0.2.0"), encoding="utf-8")

    result = check_versions(root)
    assert not result.ok
    assert result.version == "0.1.0"
    assert result.mismatches == [(drifted, "0.2.0")]
    assert result.versions[drifted] == "0.2.0"
    assert result.versions[root / "pyproject.toml"] == "0.1.0"


def test_check_versions_with_no_manifests_is_not_ok(tmp_path: Path) -> None:
    result = check_versions(tmp_path)
    assert not result.ok
    assert result.version is None
    assert result.manifests == ()
    assert result.mismatches == []


# ---------------------------------------------------------------------------
# rewrite / bump
# ---------------------------------------------------------------------------


def test_rewrite_manifest_version_dry_run_leaves_file_untouched(tmp_path: Path) -> None:
    manifest = tmp_path / "Cargo.toml"
    original = _cargo_manifest("demo", "0.1.0")
    manifest.write_text(original, encoding="utf-8")

    old, new = rewrite_manifest_version(manifest, "0.3.0", dry_run=True)
    assert (old, new) == ("0.1.0", "0.3.0")
    assert manifest.read_text(encoding="utf-8") == original


def test_rewrite_manifest_version_rejects_invalid_semver(tmp_path: Path) -> None:
    manifest = tmp_path / "Cargo.toml"
    original = _cargo_manifest("demo", "0.1.0")
    manifest.write_text(original, encoding="utf-8")

    with pytest.raises(ValueError):
        rewrite_manifest_version(manifest, "v0.2.0")
    assert manifest.read_text(encoding="utf-8") == original


def test_bump_versions_updates_package_and_project_only(tmp_path: Path) -> None:
    root = _make_workspace(tmp_path)

    # Give the crate a dependency that uses the exact old version string and a
    # dedicated [dependencies.<name>] table, both of which must stay untouched.
    crate_a = root / "crate-a" / "Cargo.toml"
    crate_a_text = (
        "[package]\n"
        'name = "crate-a"\n'
        'version = "0.1.0"\n'
        'edition = "2024"\n'
        "\n"
        "[dependencies]\n"
        'serde = { version = "0.1.0", features = ["derive"] }\n'
        'libc = "0.2"\n'
        "\n"
        "[dependencies.some-dep]\n"
        'version = "0.1.0"\n'
    )
    crate_a.write_text(crate_a_text, encoding="utf-8")

    pyproject = root / "pyproject.toml"
    pyproject_text = (
        "[build-system]\n"
        'requires = ["setuptools>=75.0"]\n'
        "\n"
        "[project]\n"
        'name = "smelt"\n'
        'version = "0.1.0"\n'
        "dependencies = [\n"
        '    "numpy>=2.0",\n'
        '    "safetensors>=0.4",\n'
        "]\n"
        "\n"
        "[project.optional-dependencies]\n"
        'dev = ["pytest>=8.0"]\n'
    )
    pyproject.write_text(pyproject_text, encoding="utf-8")

    crate_b = root / "crate-b" / "Cargo.toml"
    crate_b_before = crate_b.read_text(encoding="utf-8")

    changes = bump_versions(root, "0.2.0")

    assert {c.path for c in changes} == {crate_a, crate_b, pyproject}
    assert all(c.old_version == "0.1.0" for c in changes)
    assert all(c.new_version == "0.2.0" for c in changes)
    assert all(c.changed for c in changes)

    expected_crate_a = crate_a_text.replace(
        '[package]\nname = "crate-a"\nversion = "0.1.0"\n',
        '[package]\nname = "crate-a"\nversion = "0.2.0"\n',
        1,
    )
    assert crate_a.read_text(encoding="utf-8") == expected_crate_a
    # Dependency version lines are untouched, even when equal to the old version.
    assert 'serde = { version = "0.1.0", features = ["derive"] }' in crate_a.read_text(
        encoding="utf-8"
    )
    assert '[dependencies.some-dep]\nversion = "0.1.0"\n' in crate_a.read_text(
        encoding="utf-8"
    )

    expected_pyproject = pyproject_text.replace(
        '[project]\nname = "smelt"\nversion = "0.1.0"\n',
        '[project]\nname = "smelt"\nversion = "0.2.0"\n',
        1,
    )
    assert pyproject.read_text(encoding="utf-8") == expected_pyproject
    assert '"numpy>=2.0"' in pyproject.read_text(encoding="utf-8")
    assert '"safetensors>=0.4"' in pyproject.read_text(encoding="utf-8")

    expected_crate_b = crate_b_before.replace(
        'version = "0.1.0"\n', 'version = "0.2.0"\n', 1
    )
    assert crate_b.read_text(encoding="utf-8") == expected_crate_b

    assert read_manifest_version(crate_a) == "0.2.0"
    assert read_manifest_version(crate_b) == "0.2.0"
    assert read_manifest_version(pyproject) == "0.2.0"

    result = check_versions(root)
    assert result.ok
    assert result.version == "0.2.0"
    assert set(result.versions.values()) == {"0.2.0"}


def test_bump_versions_dry_run_modifies_nothing(tmp_path: Path) -> None:
    root = _make_workspace(tmp_path)
    before = {path: path.read_text(encoding="utf-8") for path in find_manifests(root)}

    changes = bump_versions(root, "1.0.0", dry_run=True)

    assert len(changes) == 3
    assert all(c.old_version == "0.1.0" for c in changes)
    assert all(c.new_version == "1.0.0" for c in changes)
    assert all(c.changed for c in changes)
    for path, original in before.items():
        assert path.read_text(encoding="utf-8") == original
    result = check_versions(root)
    assert result.ok
    assert result.version == "0.1.0"


def test_bump_versions_to_same_version_reports_unchanged(tmp_path: Path) -> None:
    root = _make_workspace(tmp_path)
    before = {path: path.read_text(encoding="utf-8") for path in find_manifests(root)}

    changes = bump_versions(root, "0.1.0")

    assert len(changes) == 3
    assert not any(c.changed for c in changes)
    for path, original in before.items():
        assert path.read_text(encoding="utf-8") == original


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def test_cli_check_real_repo_root(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--check"]) == 0
    captured = capsys.readouterr()
    assert "0.1.0" in captured.out
    assert "13" in captured.out
    assert captured.err == ""


def test_cli_check_reports_drifted_manifest(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _make_workspace(tmp_path)
    drifted = root / "crate-b" / "Cargo.toml"
    drifted.write_text(_cargo_manifest("crate-b", "0.2.0"), encoding="utf-8")

    assert main(["--check", "--root", str(root)]) == 1
    captured = capsys.readouterr()
    assert "0.1.0" in captured.err
    assert "crate-b/Cargo.toml" in captured.err
    assert "0.2.0" in captured.err


def test_cli_bump_and_dry_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _make_workspace(tmp_path)
    before = {path: path.read_text(encoding="utf-8") for path in find_manifests(root)}

    assert main(["--root", str(root), "0.2.0", "--dry-run"]) == 0
    dry_captured = capsys.readouterr()
    assert "[dry-run]" in dry_captured.out
    assert "0.2.0" in dry_captured.out
    for path, original in before.items():
        assert path.read_text(encoding="utf-8") == original

    assert main(["--root", str(root), "0.2.0"]) == 0
    bump_captured = capsys.readouterr()
    assert "0.2.0" in bump_captured.out
    result = check_versions(root)
    assert result.ok
    assert result.version == "0.2.0"


def test_cli_rejects_invalid_version_without_writing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _make_workspace(tmp_path)
    before = {path: path.read_text(encoding="utf-8") for path in find_manifests(root)}

    assert main(["--root", str(root), "v0.2.0"]) == 2
    captured = capsys.readouterr()
    assert "invalid SemVer" in captured.err
    for path, original in before.items():
        assert path.read_text(encoding="utf-8") == original


def test_script_runs_standalone_as_subprocess() -> None:
    completed = subprocess.run(
        [sys.executable, str(SCRIPT_PATH), "--check"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0
    assert "0.1.0" in completed.stdout
    assert completed.stderr == ""
