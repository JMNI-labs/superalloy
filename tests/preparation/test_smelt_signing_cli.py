"""Unit tests for `smelt export` signing CLI flags (`--signing-key`, `--publisher-id`, `--passphrase-file`)."""

from __future__ import annotations

import base64
import importlib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

smelt_cli = importlib.import_module("smelt.cli.main")


_PKCS8_ED25519_PREFIX = bytes(
    [0x30, 0x2E, 0x02, 0x01, 0x00, 0x30, 0x05, 0x06, 0x03, 0x2B, 0x65, 0x70, 0x04, 0x22, 0x04, 0x20]
)


def _fake_recipe(name: str = "dummy_recipe") -> SimpleNamespace:
    return SimpleNamespace(name=name, is_implemented=True, build_prepared_artifacts=lambda **_: None)


def _plaintext_pem(seed: bytes) -> str:
    b64 = base64.b64encode(_PKCS8_ED25519_PREFIX + seed).decode("ascii")
    return f"-----BEGIN PRIVATE KEY-----\n{b64}\n-----END PRIVATE KEY-----\n"


def test_export_passes_raw_hex_signing_key_and_publisher_id(tmp_path: Path) -> None:
    seed = bytes(range(32))
    out_dir = tmp_path / "out_ingot"
    fake_result = SimpleNamespace(
        output_path=out_dir,
        output_format=SimpleNamespace(value="directory"),
        program_count=1,
        scratch_peak_bytes=0,
        contract_sha256="a" * 64,
        to_dict=lambda: {"ok": True},
    )

    with patch.object(smelt_cli.RuntimeCoreExporter, "export", return_value=fake_result) as mock_exp:
        rc = smelt_cli.main(
            [
                "export",
                "--recipe",
                "dummy_recipe",
                "--output",
                str(out_dir),
                "--signing-key",
                seed.hex(),
                "--publisher-id",
                "example-org",
                "--json",
            ],
            recipes=(_fake_recipe(),),
        )

    assert rc == 0
    kwargs = mock_exp.call_args.kwargs
    assert kwargs["signing_key_hex"] == seed.hex()
    assert kwargs["publisher_id"] == "example-org"


def test_export_parses_plaintext_pkcs8_pem_and_hex_seed_files(tmp_path: Path) -> None:
    seed = bytes([0x42] * 32)
    pem_path = tmp_path / "dev.pem"
    pem_path.write_text(_plaintext_pem(seed), encoding="utf-8")
    hex_path = tmp_path / "dev.hex"
    hex_path.write_text(seed.hex() + "\n", encoding="utf-8")

    fake_result = SimpleNamespace(
        output_path=tmp_path / "out",
        output_format=SimpleNamespace(value="directory"),
        program_count=1,
        scratch_peak_bytes=0,
        contract_sha256="b" * 64,
        to_dict=lambda: {"ok": True},
    )

    for key_file in (pem_path, hex_path):
        with patch.object(smelt_cli.RuntimeCoreExporter, "export", return_value=fake_result) as mock_exp:
            rc = smelt_cli.main(
                [
                    "export",
                    "--recipe",
                    "dummy_recipe",
                    "--output",
                    str(tmp_path / "out"),
                    "--signing-key",
                    str(key_file),
                    "--publisher-id",
                    "file-org",
                    "--json",
                ],
                recipes=(_fake_recipe(),),
            )
        assert rc == 0
        assert mock_exp.call_args.kwargs["signing_key_hex"] == seed.hex()
        assert mock_exp.call_args.kwargs["publisher_id"] == "file-org"


def test_export_encrypted_pem_delegates_to_superalloy_sign(tmp_path: Path) -> None:
    enc_key = tmp_path / "publisher.pem"
    enc_key.write_text(
        "-----BEGIN ENCRYPTED PRIVATE KEY-----\nAAAA\n-----END ENCRYPTED PRIVATE KEY-----\n",
        encoding="utf-8",
    )
    pass_file = tmp_path / "pass.txt"
    pass_file.write_text("correct-horse-battery-staple-42\n", encoding="utf-8")
    out_dir = tmp_path / "signed_out"

    fake_result = SimpleNamespace(
        output_path=out_dir,
        output_format=SimpleNamespace(value="directory"),
        program_count=1,
        scratch_peak_bytes=0,
        contract_sha256="c" * 64,
        to_dict=lambda: {"ok": True},
    )

    with (
        patch.object(smelt_cli.RuntimeCoreExporter, "export", return_value=fake_result) as mock_exp,
        patch("smelt.cli.main.shutil.which", return_value="/usr/local/bin/superalloy"),
        patch("smelt.cli.main.subprocess.run", return_value=MagicMock(returncode=0)) as mock_run,
    ):
        rc = smelt_cli.main(
            [
                "export",
                "--recipe",
                "dummy_recipe",
                "--output",
                str(out_dir),
                "--signing-key",
                str(enc_key),
                "--passphrase-file",
                str(pass_file),
                "--publisher-id",
                "prod-org",
                "--json",
            ],
            recipes=(_fake_recipe(),),
        )

    assert rc == 0
    assert mock_exp.call_args.kwargs["signing_key_hex"] is None
    assert mock_exp.call_args.kwargs["publisher_id"] == "prod-org"
    mock_run.assert_called_once_with(
        [
            "/usr/local/bin/superalloy",
            "sign",
            str(out_dir),
            "--key",
            str(enc_key),
            "--passphrase-file",
            str(pass_file),
            "--namespace",
            "prod-org",
        ],
        check=False,
        capture_output=True,
        text=True,
    )


def test_export_signing_rejects_invalid_combinations(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    pass_file = tmp_path / "pass.txt"
    pass_file.write_text("correct-horse-battery-staple-42\n", encoding="utf-8")
    plain_key = tmp_path / "plain.pem"
    plain_key.write_text(_plaintext_pem(bytes([0x11] * 32)), encoding="utf-8")

    # 1. --passphrase-file without --signing-key.
    rc = smelt_cli.main(
        [
            "export",
            "--recipe",
            "dummy_recipe",
            "--output",
            str(tmp_path / "out"),
            "--passphrase-file",
            str(pass_file),
        ],
        recipes=(_fake_recipe(),),
    )
    assert rc == 2
    assert "--passphrase-file requires --signing-key" in capsys.readouterr().err

    # 2. --passphrase-file with plaintext PEM.
    rc = smelt_cli.main(
        [
            "export",
            "--recipe",
            "dummy_recipe",
            "--output",
            str(tmp_path / "out"),
            "--signing-key",
            str(plain_key),
            "--passphrase-file",
            str(pass_file),
        ],
        recipes=(_fake_recipe(),),
    )
    assert rc == 2
    assert "encrypted PEM" in capsys.readouterr().err

    # 3. Missing key file.
    rc = smelt_cli.main(
        [
            "export",
            "--recipe",
            "dummy_recipe",
            "--output",
            str(tmp_path / "out"),
            "--signing-key",
            str(tmp_path / "missing.pem"),
        ],
        recipes=(_fake_recipe(),),
    )
    assert rc == 2
    assert "not found" in capsys.readouterr().err

    # 4. Encrypted PEM fails closed BEFORE export when `superalloy` binary is missing.
    enc_key = tmp_path / "enc.pem"
    enc_key.write_text(
        "-----BEGIN ENCRYPTED PRIVATE KEY-----\nAAAA\n-----END ENCRYPTED PRIVATE KEY-----\n",
        encoding="utf-8",
    )
    with (
        patch.object(smelt_cli.RuntimeCoreExporter, "export") as mock_exp_missing,
        patch("smelt.cli.main.shutil.which", return_value=None),
    ):
        rc = smelt_cli.main(
            [
                "export",
                "--recipe",
                "dummy_recipe",
                "--output",
                str(tmp_path / "out"),
                "--signing-key",
                str(enc_key),
                "--passphrase-file",
                str(pass_file),
            ],
            recipes=(_fake_recipe(),),
        )
    assert rc == 2
    mock_exp_missing.assert_not_called()
    assert "superalloy" in capsys.readouterr().err

    # 5. Failed deferred `superalloy sign` cleans up newly created unsigned output.
    new_out = tmp_path / "unsigned_out"

    def _create_out(**kwargs: object) -> SimpleNamespace:
        new_out.mkdir(parents=True, exist_ok=True)
        (new_out / "core.safetensors").write_bytes(b"unsigned")
        return SimpleNamespace(
            output_path=new_out,
            output_format=SimpleNamespace(value="directory"),
            program_count=1,
            scratch_peak_bytes=0,
            contract_sha256="e" * 64,
            to_dict=lambda: {"ok": True},
        )

    with (
        patch.object(smelt_cli.RuntimeCoreExporter, "export", side_effect=_create_out),
        patch("smelt.cli.main.shutil.which", return_value="/usr/local/bin/superalloy"),
        patch(
            "smelt.cli.main.subprocess.run",
            return_value=MagicMock(returncode=1, stderr="wrong passphrase", stdout=""),
        ),
    ):
        rc = smelt_cli.main(
            [
                "export",
                "--recipe",
                "dummy_recipe",
                "--output",
                str(new_out),
                "--signing-key",
                str(enc_key),
                "--passphrase-file",
                str(pass_file),
            ],
            recipes=(_fake_recipe(),),
        )
    assert rc == 2
    assert not new_out.exists()
    assert "wrong passphrase" in capsys.readouterr().err

    # 5b. Failed deferred `superalloy sign` preserves pre-existing suffix-rewritten packed output.
    existing_packed = tmp_path / "existing_core.safetensors"
    existing_packed.write_bytes(b"pre-existing")
    packed_res = SimpleNamespace(
        output_path=existing_packed,
        output_format=SimpleNamespace(value="packed"),
        program_count=1,
        scratch_peak_bytes=0,
        contract_sha256="f" * 64,
        to_dict=lambda: {"ok": True},
    )
    with (
        patch.object(smelt_cli.RuntimeCoreExporter, "export", return_value=packed_res),
        patch("smelt.cli.main.shutil.which", return_value="/usr/local/bin/superalloy"),
        patch(
            "smelt.cli.main.subprocess.run",
            return_value=MagicMock(returncode=1, stderr="sign failed", stdout=""),
        ),
    ):
        rc = smelt_cli.main(
            [
                "export",
                "--recipe",
                "dummy_recipe",
                "--format",
                "packed",
                "--output",
                str(tmp_path / "existing_core"),  # no .safetensors suffix!
                "--signing-key",
                str(enc_key),
                "--passphrase-file",
                str(pass_file),
            ],
            recipes=(_fake_recipe(),),
        )
    assert rc == 2
    assert existing_packed.exists()
    assert "sign failed" in capsys.readouterr().err

    # 5c. Failed deferred `superalloy sign` into an existing directory removes ONLY newly written files.
    existing_dir = tmp_path / "existing_dir"
    existing_dir.mkdir()
    keep_file = existing_dir / "keep.txt"
    keep_file.write_text("do not delete", encoding="utf-8")

    def _populate_existing_dir(**kwargs: object) -> SimpleNamespace:
        (existing_dir / "unsigned.safetensors").write_bytes(b"new unsigned")
        return SimpleNamespace(
            output_path=existing_dir,
            output_format=SimpleNamespace(value="directory"),
            program_count=1,
            scratch_peak_bytes=0,
            contract_sha256="1" * 64,
            to_dict=lambda: {"ok": True},
        )

    with (
        patch.object(smelt_cli.RuntimeCoreExporter, "export", side_effect=_populate_existing_dir),
        patch("smelt.cli.main.shutil.which", return_value="/usr/local/bin/superalloy"),
        patch(
            "smelt.cli.main.subprocess.run",
            return_value=MagicMock(returncode=1, stderr="dir sign failed", stdout=""),
        ),
    ):
        rc = smelt_cli.main(
            [
                "export",
                "--recipe",
                "dummy_recipe",
                "--format",
                "directory",
                "--output",
                str(existing_dir),
                "--signing-key",
                str(enc_key),
                "--passphrase-file",
                str(pass_file),
            ],
            recipes=(_fake_recipe(),),
        )
    assert rc == 2
    assert keep_file.exists()
    assert not (existing_dir / "unsigned.safetensors").exists()
    assert "dir sign failed" in capsys.readouterr().err

    # 6. Malformed hex seed reports invalid seed (not FileNotFoundError).
    rc = smelt_cli.main(
        [
            "export",
            "--recipe",
            "dummy_recipe",
            "--output",
            str(tmp_path / "out"),
            "--signing-key",
            "abcd" * 15,  # 60 hex chars (too short)
        ],
        recipes=(_fake_recipe(),),
    )
    assert rc == 2
    err_hex = capsys.readouterr().err
    assert "32 bytes" in err_hex
    assert "not found" not in err_hex.lower()

    # 7. Bare 32-byte blob inside BEGIN PRIVATE KEY (non-PKCS#8) is rejected.
    raw_blob_pem = tmp_path / "raw32.pem"
    raw_blob_pem.write_text(
        f"-----BEGIN PRIVATE KEY-----\n{base64.b64encode(bytes([0x55] * 32)).decode('ascii')}\n-----END PRIVATE KEY-----\n",
        encoding="utf-8",
    )
    rc = smelt_cli.main(
        [
            "export",
            "--recipe",
            "dummy_recipe",
            "--output",
            str(tmp_path / "out"),
            "--signing-key",
            str(raw_blob_pem),
        ],
        recipes=(_fake_recipe(),),
    )
    assert rc == 2
    assert "PKCS#8" in capsys.readouterr().err


def test_export_emits_mac_metal_engine_banner_to_stderr_without_polluting_json_stdout(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import json

    from smelt.cli.banner import CUBE_LINES, format_export_banner

    out_dir = tmp_path / "banner_out"
    fake_result = SimpleNamespace(
        output_path=out_dir,
        output_format=SimpleNamespace(value="directory"),
        program_count=1,
        scratch_peak_bytes=0,
        contract_sha256="d" * 64,
        to_dict=lambda: {"ok": True, "recipe": "dummy_recipe"},
    )
    with patch.object(smelt_cli.RuntimeCoreExporter, "export", return_value=fake_result):
        rc = smelt_cli.main(
            [
                "export",
                "--recipe",
                "dummy_recipe",
                "--output",
                str(out_dir),
                "--json",
            ],
            recipes=(_fake_recipe(),),
        )
    assert rc == 0
    captured = capsys.readouterr()
    # stdout must remain pure parseable JSON with zero banner lines
    payload = json.loads(captured.out)
    assert payload["ok"] is True
    assert "MAC-METAL ENGINE" not in captured.out
    # stderr carries the 7-line 3D cube + MAC-METAL ENGINE banner without ANSI on non-TTY
    assert "MAC-METAL ENGINE" in captured.err
    assert "Exporting dummy_recipe" in captured.err
    assert "\x1b[" not in captured.err

    colored = format_export_banner(use_color=True)
    assert "\x1b[" in colored
    assert len(colored.splitlines()) == len(CUBE_LINES)
