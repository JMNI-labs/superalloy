"""Unit tests for universal `--compact {off,scales,auto,max}` CLI and preparation plumbing."""

from __future__ import annotations

import functools
import hashlib
import importlib
import json
import sys
import types
from pathlib import Path
from typing import Any

import pytest

from smelt.components.capacity import ProgramKind, VisionCapacity
from smelt.components.sampling import DefaultSamplingParameters
from smelt.components.state import ContinuationPoolLayout, StateRegion
from smelt.preparation import (
    COMPACT_CLI_HELP,
    COMPACT_MODES,
    DEFAULT_COMPACT_MODE,
    CacheGeometryContract,
    CompactMode,
    CoreStorage,
    DeviceProfile,
    DynamicCapacityGroup,
    FrontendContract,
    IngotOutputFormat,
    M5_PRO_ROOFLINE_PROFILE,
    PagePlaneContract,
    PreparationStage,
    PreparedBuildArtifacts,
    ProgramCatalog,
    ProgramRecorder,
    ProgramSignature,
    RebuildManifest,
    RuntimeCoreExporter,
    ServingContractSpec,
    Sizing,
    SymbolicArgBinding,
    ValueSourceKind,
    VocabContract,
    hook_accepts_compact,
    validate_compact_mode,
)
from smelt.preparation.rebuild import PreparedWeightImporter

smelt_cli = importlib.import_module("smelt.cli.main")


def _make_toy_artifacts(
    *,
    compact: str = "off",
    reproduction_args: tuple[str, ...] = (),
) -> PreparedBuildArtifacts:
    storage = CoreStorage(rank=0)
    w_alloc = storage.allocate_persistent("w.proj", 16_384)
    in_buf = storage.allocate_retained("abi.input", 256)
    out_buf = storage.allocate_retained("abi.output", 256)
    frame_buf = storage.allocate_retained("executor.frame_index", 256)
    seq_buf = storage.allocate_retained("executor.submission_sequence", 256)
    storage.allocate_dynamic(
        "state.continuation_pool",
        Sizing(DynamicCapacityGroup.STATE_ROWS, unit_bytes=512, maximum=32),
        planned_units=8,
    )
    storage.allocate_dynamic(
        "kv.layer0.k",
        Sizing(DynamicCapacityGroup.KV_PAGES, unit_bytes=4096, maximum=256),
        planned_units=128,
    )

    rec = ProgramRecorder(
        ProgramSignature(
            name="decode_b1",
            kind=ProgramKind.DECODE,
            batch_capacity=1,
            token_capacity=1,
        )
    )
    rec.bind_input(frame_buf.id, ValueSourceKind.FRAME_INDEX)
    rec.bind_input(seq_buf.id, ValueSourceKind.SUBMISSION_SEQUENCE)
    rec.dispatch(
        "toy_k",
        "toy_entry",
        (1, 1, 1),
        (32, 1, 1),
        [
            SymbolicArgBinding.buffer(0, w_alloc.id),
            SymbolicArgBinding.buffer(1, in_buf.id),
            SymbolicArgBinding.buffer(2, out_buf.id),
        ],
    )
    catalog = ProgramCatalog()
    catalog.add_program(rec.finalize())

    contract = ServingContractSpec(
        model_id="org/toy-compact-unit",
        identity="toy-compact-unit-v1",
        vocab=VocabContract(vocabulary=1024, input_vocabulary=1024, eos_token_ids=(2,)),
        sampling_defaults=DefaultSamplingParameters(temperature=0.7),
        vision=VisionCapacity(),
        frontend=FrontendContract(),
        cache_geometry=CacheGeometryContract(
            page_tokens=64,
            planes=(PagePlaneContract("kv.layer0.k", 4096),),
            row_plane_name="state.continuation_pool",
            row_bytes=512,
        ),
        continuation=ContinuationPoolLayout(
            total_rows=8,
            execution_rows=4,
            row_bytes=512,
            regions=(StateRegion("final_hidden", 0, 256),),
        ),
        max_active=4,
        max_sequence_tokens=8192,
        prefill_chunk_size=128,
        page_tokens=64,
        catalog=catalog,
        rebuild_manifest=RebuildManifest(
            reproduction_args=reproduction_args,
            recipe_name="toy",
            arm_name="bf16",
            model_id="org/toy-compact-unit",
            hardware_identity=M5_PRO_ROOFLINE_PROFILE.hardware_identity,
            compact=compact,
        ),
    )
    contract.validate(storage)
    return PreparedBuildArtifacts(
        storage=storage,
        catalog=catalog,
        contract=contract,
        weight_payloads={"w.proj": bytes(16_384)},
        inspection_summary={"compact_requested": compact},
    )


def _make_fake_rebuild_ingot(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Path, Path]:
    ingot_dir = root / "signed_ingot"
    ingot_dir.mkdir(parents=True, exist_ok=True)
    payload = bytes((idx * 17 + 5) & 0xFF for idx in range(16_384))
    shard_path = ingot_dir / "model.safetensors"
    shard_path.write_bytes(payload)
    payload_sha = hashlib.sha256(payload).hexdigest()
    trust_path = root / "publisher.json"
    trust_path.write_text("[]\n", encoding="utf-8")

    def _fake_inspect(
        ingot_path: Path,
        trust_store_path: Path | None,
        verify_payload_hashes: bool,
        allow_untrusted_dev: bool,
    ) -> dict[str, Any]:
        return {
            "core_id_hex": "a" * 64,
            "signer_fingerprint_hex": "b" * 64 if trust_store_path is not None else None,
            "deployment_id": "apple10-metal4-tp1",
            "rank_index": 0,
            "max_active_requests": 4,
            "max_sequence_tokens": 8192,
            "prefill_chunk_size": 128,
            "page_tokens": 64,
            "signature_verified": trust_store_path is not None,
            "payload_hashes_verified": bool(verify_payload_hashes),
            "weights": [
                {
                    "allocation_id": 1,
                    "name": "w.scale",
                    "shard_path": str(shard_path),
                    "byte_offset": 0,
                    "nbytes": len(payload),
                    "sha256_hex": payload_sha,
                    "alignment": 16_384,
                }
            ],
        }

    monkeypatch.setattr("smelt.preparation.rebuild._inspect_ingot_weights", _fake_inspect)
    return ingot_dir, trust_path


def test_compact_mode_enum_and_validator() -> None:
    assert COMPACT_MODES == ("off", "scales", "auto", "max")
    assert DEFAULT_COMPACT_MODE is CompactMode.OFF
    assert CompactMode.OFF == "off"
    assert CompactMode.SCALES == "scales"
    assert CompactMode.AUTO == "auto"
    assert CompactMode.MAX == "max"
    for mode in COMPACT_MODES:
        assert validate_compact_mode(mode) is CompactMode(mode)
        assert validate_compact_mode(CompactMode(mode)) is CompactMode(mode)

    for bad in ("", "AUTO", "none", "turbo", "lossless", None, 0, True, 42):
        with pytest.raises(ValueError):
            validate_compact_mode(bad)  # type: ignore[arg-type]

    for expected_phrase in ("off", "scales", "auto", "max", "PairHuff", "FP8"):
        assert expected_phrase in COMPACT_CLI_HELP


def test_hook_accepts_compact_signature_detection() -> None:
    def legacy_hook(
        *,
        arm_name: str,
        device: DeviceProfile,
        context_limit: int | None = None,
        max_active: int | None = None,
        snapshot_rows: int | None = None,
        checkpoint_path: str | Path | None = None,
        reproduction_args: tuple[str, ...] = (),
    ) -> None:
        return None

    def kwonly_compact_hook(*, arm_name: str, compact: str = "off") -> None:
        return None

    def pos_or_kw_compact_hook(arm_name: str, compact: str = "off") -> None:
        return None

    def var_kw_hook(**kwargs: Any) -> None:
        return None

    def posonly_compact_hook(compact: str, /) -> None:
        return None

    class CallableObj:
        def __call__(self, *, compact: str = "off") -> None:
            return None

    class MethodHost:
        def legacy(self, *, arm_name: str) -> None:
            return None

        def modern(self, *, arm_name: str, compact: str = "off") -> None:
            return None

    host = MethodHost()
    assert hook_accepts_compact(legacy_hook) is False
    assert hook_accepts_compact(posonly_compact_hook) is False
    assert hook_accepts_compact(host.legacy) is False
    assert hook_accepts_compact(kwonly_compact_hook) is True
    assert hook_accepts_compact(pos_or_kw_compact_hook) is True
    assert hook_accepts_compact(var_kw_hook) is True
    assert hook_accepts_compact(CallableObj()) is True
    assert hook_accepts_compact(host.modern) is True
    assert hook_accepts_compact(functools.partial(kwonly_compact_hook, arm_name="bf16")) is True
    assert hook_accepts_compact(functools.partial(legacy_hook, arm_name="bf16")) is False


@pytest.mark.parametrize(
    "base_argv",
    [
        ["plan", "--recipe", "toy"],
        ["export", "--recipe", "toy", "--output", "/tmp/out"],
        ["rebuild", "/tmp/ingot"],
    ],
)
def test_cli_parser_compact_flag_defaults_valid_and_invalid(
    base_argv: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    parser = smelt_cli._build_parser()

    default_ns = parser.parse_args(base_argv)
    assert default_ns.compact == "off"

    for mode in COMPACT_MODES:
        ns = parser.parse_args([*base_argv, "--compact", mode])
        assert ns.compact == mode

    with pytest.raises(SystemExit) as exc_info:
        parser.parse_args([*base_argv, "--compact", "invalid_mode"])
    assert exc_info.value.code == 2
    err = capsys.readouterr().err
    assert "invalid choice" in err
    for mode in COMPACT_MODES:
        assert mode in err


@pytest.mark.parametrize("subcmd", ["plan", "export", "rebuild"])
def test_cli_subcommand_help_describes_compact(
    subcmd: str, capsys: pytest.CaptureFixture[str]
) -> None:
    parser = smelt_cli._build_parser()
    with pytest.raises(SystemExit) as exc_info:
        parser.parse_args([subcmd, "--help"])
    assert exc_info.value.code == 0
    help_text = capsys.readouterr().out
    assert "--compact" in help_text
    assert "{off,scales,auto,max}" in help_text


@pytest.mark.parametrize("mode", COMPACT_MODES)
def test_smelt_plan_and_export_compact_json_and_text_serialization(
    mode: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    received_calls: list[dict[str, Any]] = []

    class ModernRecipe:
        name = "modern_toy"
        is_implemented = True

        def build_prepared_artifacts(
            self,
            *,
            arm_name: str,
            device: DeviceProfile,
            context_limit: int | None = None,
            max_active: int | None = None,
            snapshot_rows: int | None = None,
            checkpoint_path: str | Path | None = None,
            reproduction_args: tuple[str, ...] = (),
            compact: str = "off",
        ) -> PreparedBuildArtifacts:
            assert type(compact) is str
            received_calls.append({"arm": arm_name, "compact": compact})
            return _make_toy_artifacts(
                compact=compact,
                reproduction_args=reproduction_args,
            )

    recipes = (ModernRecipe(),)

    # 1. plan --json
    rc = smelt_cli.main(
        ["plan", "--recipe", "modern_toy", "--arm", "bf16", "--compact", mode, "--json"],
        recipes=recipes,
    )
    assert rc == 0
    captured = capsys.readouterr()
    assert captured.err == ""
    plan_json = json.loads(captured.out)
    assert plan_json["compact"] == mode
    assert plan_json["compact_supported"] is True
    assert "compact_note" not in plan_json
    assert plan_json["inspection"]["compact_requested"] == mode
    assert received_calls[-1]["compact"] == mode

    # 2. plan text
    rc = smelt_cli.main(
        ["plan", "--recipe", "modern_toy", "--arm", "bf16", "--compact", mode],
        recipes=recipes,
    )
    assert rc == 0
    captured_text = capsys.readouterr()
    assert captured_text.err == ""
    plan_text = captured_text.out
    assert f"compact={mode}" in plan_text
    assert "Compact Note:" not in plan_text

    # 3. export --json (directory)
    out_dir = tmp_path / f"ingot_{mode}"
    rc = smelt_cli.main(
        [
            "export",
            "--recipe",
            "modern_toy",
            "--arm",
            "bf16",
            "--compact",
            mode,
            "--output",
            str(out_dir),
            "--json",
        ],
        recipes=recipes,
    )
    assert rc == 0
    export_json = json.loads(capsys.readouterr().out)
    assert export_json["compact"] == mode
    stage1 = export_json["stages"][0]
    assert stage1["stage"] == PreparationStage.RESOLVE_AND_PLAN.value
    assert stage1["details"]["compact"] == mode
    assert received_calls[-1]["compact"] == mode

    contract_json = json.loads((out_dir / "contract.json").read_text(encoding="utf-8"))
    assert contract_json["rebuild_manifest"]["compact"] == mode

    # 4. export text (packed)
    packed_out = tmp_path / f"ingot_{mode}.safetensors"
    rc = smelt_cli.main(
        [
            "export",
            "--recipe",
            "modern_toy",
            "--arm",
            "bf16",
            "--compact",
            mode,
            "--format",
            "packed",
            "--output",
            str(packed_out),
        ],
        recipes=recipes,
    )
    assert rc == 0
    export_text = capsys.readouterr().out
    assert f"compact={mode}" in export_text
    assert packed_out.is_file()


def test_legacy_recipe_without_compact_parameter_is_backward_compatible(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    legacy_invocations: list[str] = []

    class LegacyRecipe:
        name = "legacy_toy"
        is_implemented = True

        def build_prepared_artifacts(
            self,
            *,
            arm_name: str,
            device: DeviceProfile,
            context_limit: int | None = None,
            max_active: int | None = None,
            snapshot_rows: int | None = None,
            checkpoint_path: str | Path | None = None,
            reproduction_args: tuple[str, ...] = (),
        ) -> PreparedBuildArtifacts:
            legacy_invocations.append(arm_name)
            return _make_toy_artifacts(reproduction_args=reproduction_args)

    recipes = (LegacyRecipe(),)

    # Plan succeeds with zero breakage on non-compact recipes and reports compact honesty:
    # compact_supported=False, effective compact="off", plus warning + compact_note when != "off".
    for mode in ("off", "scales", "auto", "max"):
        rc_plan = smelt_cli.main(
            ["plan", "--recipe", "legacy_toy", "--arm", "bf16", "--compact", mode, "--json"],
            recipes=recipes,
        )
        assert rc_plan == 0
        captured = capsys.readouterr()
        plan_payload = json.loads(captured.out)
        assert plan_payload["compact"] == "off"
        assert plan_payload["compact_supported"] is False
        if mode == "off":
            assert captured.err == ""
            assert "compact_note" not in plan_payload
            assert "compact_requested" not in plan_payload
        else:
            assert "does not yet support --compact" in captured.err
            assert f"--compact {mode}" in captured.err
            assert plan_payload["compact_requested"] == mode
            assert "does not yet support --compact" in plan_payload["compact_note"]

    # Text output also reports effective compact=off + Compact Note + stderr warning for non-off.
    rc_plan_text = smelt_cli.main(
        ["plan", "--recipe", "legacy_toy", "--arm", "bf16", "--compact", "auto"],
        recipes=recipes,
    )
    assert rc_plan_text == 0
    cap_text = capsys.readouterr()
    assert "compact=off" in cap_text.out
    assert "compact=auto" not in cap_text.out
    assert "Compact Note:" in cap_text.out
    assert "does not yet support --compact" in cap_text.out
    assert "does not yet support --compact" in cap_text.err

    # Text output with --compact off emits no warning and no Compact Note.
    rc_plan_off_text = smelt_cli.main(
        ["plan", "--recipe", "legacy_toy", "--arm", "bf16", "--compact", "off"],
        recipes=recipes,
    )
    assert rc_plan_off_text == 0
    cap_off_text = capsys.readouterr()
    assert "compact=off" in cap_off_text.out
    assert "Compact Note:" not in cap_off_text.out
    assert cap_off_text.err == ""

    out_dir = tmp_path / "legacy_out"
    rc_exp = smelt_cli.main(
        [
            "export",
            "--recipe",
            "legacy_toy",
            "--arm",
            "bf16",
            "--compact",
            "max",
            "--output",
            str(out_dir),
            "--json",
        ],
        recipes=recipes,
    )
    assert rc_exp == 0
    exp_payload = json.loads(capsys.readouterr().out)
    assert exp_payload["compact"] == "max"
    assert exp_payload["stages"][0]["details"]["compact"] == "max"
    assert len(legacy_invocations) == 7

    # Module-path recipe resolution also respects hook_accepts_compact.
    mod_received: list[dict[str, Any]] = []
    fake_mod_legacy = types.ModuleType("_test_smelt_compact_legacy_mod")
    fake_mod_modern = types.ModuleType("_test_smelt_compact_modern_mod")

    def _mod_legacy_build(
        *,
        arm_name: str,
        device: DeviceProfile,
        context_limit: int | None = None,
        max_active: int | None = None,
        snapshot_rows: int | None = None,
        checkpoint_path: str | Path | None = None,
        reproduction_args: tuple[str, ...] = (),
    ) -> PreparedBuildArtifacts:
        mod_received.append({"kind": "legacy", "arm": arm_name})
        return _make_toy_artifacts()

    def _mod_modern_build(
        *,
        arm_name: str,
        device: DeviceProfile,
        context_limit: int | None = None,
        max_active: int | None = None,
        snapshot_rows: int | None = None,
        checkpoint_path: str | Path | None = None,
        reproduction_args: tuple[str, ...] = (),
        compact: str = "off",
    ) -> PreparedBuildArtifacts:
        mod_received.append({"kind": "modern", "arm": arm_name, "compact": compact})
        return _make_toy_artifacts(compact=compact)

    fake_mod_legacy.build_prepared_artifacts = _mod_legacy_build  # type: ignore[attr-defined]
    fake_mod_modern.build_prepared_artifacts = _mod_modern_build  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, fake_mod_legacy.__name__, fake_mod_legacy)
    monkeypatch.setitem(sys.modules, fake_mod_modern.__name__, fake_mod_modern)

    legacy_mod_recipe = types.SimpleNamespace(
        name="mod_legacy",
        is_implemented=True,
        implemented_module=fake_mod_legacy.__name__,
    )
    modern_mod_recipe = types.SimpleNamespace(
        name="mod_modern",
        is_implemented=True,
        implemented_module=fake_mod_modern.__name__,
    )

    assert (
        smelt_cli.main(
            ["plan", "--recipe", "mod_legacy", "--compact", "auto", "--json"],
            recipes=(legacy_mod_recipe, modern_mod_recipe),
        )
        == 0
    )
    cap_mod_legacy = capsys.readouterr()
    mod_legacy_payload = json.loads(cap_mod_legacy.out)
    assert mod_legacy_payload["compact"] == "off"
    assert mod_legacy_payload["compact_supported"] is False
    assert mod_legacy_payload["compact_requested"] == "auto"
    assert "does not yet support --compact" in mod_legacy_payload["compact_note"]
    assert "does not yet support --compact" in cap_mod_legacy.err
    assert (
        smelt_cli.main(
            ["plan", "--recipe", "mod_modern", "--compact", "scales", "--json"],
            recipes=(legacy_mod_recipe, modern_mod_recipe),
        )
        == 0
    )
    cap_mod_modern = capsys.readouterr()
    mod_modern_payload = json.loads(cap_mod_modern.out)
    assert mod_modern_payload["compact"] == "scales"
    assert mod_modern_payload["compact_supported"] is True
    assert "compact_note" not in mod_modern_payload
    assert cap_mod_modern.err == ""
    assert mod_received == [
        {"kind": "legacy", "arm": "mxfp4"},
        {"kind": "modern", "arm": "mxfp4", "compact": "scales"},
    ]

    # **kwargs recipe hooks also receive the validated compact string.
    kw_received: list[dict[str, Any]] = []

    class KwargsRecipe:
        name = "kwargs_toy"
        is_implemented = True

        def build_prepared_artifacts(self, **kwargs: Any) -> PreparedBuildArtifacts:
            kw_received.append(dict(kwargs))
            return _make_toy_artifacts(compact=kwargs["compact"])

    assert (
        smelt_cli.main(
            ["plan", "--recipe", "kwargs_toy", "--compact", "auto", "--json"],
            recipes=(KwargsRecipe(),),
        )
        == 0
    )
    capsys.readouterr()
    assert len(kw_received) == 1
    assert kw_received[0]["compact"] == "auto"
    assert type(kw_received[0]["compact"]) is str


def test_runtime_exporter_and_manifest_reject_invalid_compact(tmp_path: Path) -> None:
    exporter = RuntimeCoreExporter(device=M5_PRO_ROOFLINE_PROFILE)
    with pytest.raises(ValueError, match="invalid compact mode"):
        exporter.export(
            recipe_name="toy",
            arm_name="bf16",
            build_fn=lambda _loader, _dev: _make_toy_artifacts(),
            output_path=tmp_path / "bad_out",
            compact="not_a_mode",
        )

    bad_manifest = RebuildManifest(
        reproduction_args=(),
        recipe_name="toy",
        arm_name="bf16",
        model_id="org/toy",
        hardware_identity="apple10",
        compact="not_a_mode",
    )
    with pytest.raises(ValueError, match="invalid compact mode"):
        bad_manifest.validate()

    with pytest.raises(ValueError, match="invalid compact mode"):
        smelt_cli._resolve_recipe_artifacts(
            types.SimpleNamespace(
                name="toy",
                is_implemented=True,
                build_prepared_artifacts=lambda **_kw: _make_toy_artifacts(),
            ),
            arm_name="bf16",
            device=M5_PRO_ROOFLINE_PROFILE,
            compact="not_a_mode",
        )


@pytest.mark.parametrize("mode", COMPACT_MODES)
def test_smelt_rebuild_compact_json_text_and_reproduction_roundtrip(
    mode: str,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ingot_dir, trust_path = _make_fake_rebuild_ingot(tmp_path, monkeypatch)
    rc = smelt_cli.main(
        [
            "rebuild",
            str(ingot_dir),
            "--trust-store",
            str(trust_path),
            "--max-active",
            "6",
            "--compact",
            mode,
            "--dry-run",
            "--json",
        ],
        recipes=(),
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["compact"] == mode
    assert payload["target_profile"]["max_active_requests"] == 6

    repro = list(payload["reproduction_args"])
    if mode == "off":
        assert "--compact" not in repro
    else:
        assert repro.count("--compact") == 1
        idx = repro.index("--compact")
        assert repro[idx + 1] == mode

    parsed_repro = smelt_cli._build_parser().parse_args(repro)
    assert parsed_repro.command == "rebuild"
    assert parsed_repro.compact == mode

    # Text mode surfaces compact policy cleanly.
    rc_text = smelt_cli.main(
        [
            "rebuild",
            str(ingot_dir),
            "--trust-store",
            str(trust_path),
            f"--compact={mode}",
            "--dry-run",
        ],
        recipes=(),
    )
    assert rc_text == 0
    assert f"compact={mode}" in capsys.readouterr().out


def test_rebuild_plan_rejects_invalid_compact_and_deduplicates_repro_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ingot_dir, trust_path = _make_fake_rebuild_ingot(tmp_path, monkeypatch)
    importer = PreparedWeightImporter.open(
        ingot_dir,
        trust_store_path=trust_path,
        reproduction_args=[
            "rebuild",
            str(ingot_dir),
            "--trust-store",
            str(trust_path),
            "--compact=scales",
            "--dry-run",
        ],
    )
    with pytest.raises(ValueError, match="invalid compact mode"):
        importer.plan_rebuild(compact="bogus", dry_run=True)

    plan = importer.plan_rebuild(compact=CompactMode.MAX, dry_run=True)
    assert plan.compact == "max"
    assert plan.to_dict()["compact"] == "max"
    assert plan.reproduction_args.count("--compact") == 1
    assert "--compact=scales" not in plan.reproduction_args
    idx = plan.reproduction_args.index("--compact")
    assert plan.reproduction_args[idx + 1] == "max"
