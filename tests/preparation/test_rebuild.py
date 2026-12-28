"""Tests for authenticated `PreparedWeightCatalog` import and `smelt rebuild`."""

from __future__ import annotations

import ast
import copy
import importlib
import json
import pickle
from pathlib import Path
from typing import Any

import pytest

import superalloy_crucible
from smelt.preparation.rebuild import (
    IngotAuthenticationError,
    IngotPayloadIntegrityError,
    PreparedWeightImporter,
    PreparedWeightView,
    RebuildError,
    WeightReuseCompatibilityError,
    compatible_for_weight_reuse,
)

smelt_cli = importlib.import_module("smelt.cli.main")

REPO_ROOT = Path(__file__).resolve().parents[2]


def _sample_contract_dict() -> dict[str, Any]:
    return {
        "model_id": "org/test-dense-unit",
        "identity": "test-dense-unit-v1",
        "execution_abi": 6,
        "model_contract_version": 3,
        "payload_format_version": 2,
        "vocab": {
            "vocabulary": 1024,
            "input_vocabulary": 1024,
            "rejected_tokens": [],
        },
        "sampling_defaults": {
            "temperature": 0.7,
            "top_k": 40,
            "top_p": 0.95,
            "min_p": 0.0,
            "repetition_penalty": 1.0,
            "presence_penalty": 0.0,
            "frequency_penalty": 0.0,
            "temperature_bounds": {"min": 0.1, "max": 2.0},
        },
        "vision": {
            "feature_slots": 0,
            "features_per_request": 0,
            "max_images": 0,
            "patches_per_feature": 0,
            "patch_capacities": [],
        },
        "frontend": {
            "tools": {"kind": 1, "wrapping_newlines": 1, "tag_separator": "\n"},
            "reasoning": {
                "kind": 1,
                "open": "<think>",
                "close": "</think>",
                "wrapping_newlines": 0,
                "terminal_markers": [],
            },
            "position_dimensions": 1,
            "assistant_marker": "<|assistant|>",
            "message_end_markers": ["<|im_end|>"],
        },
        "cache_geometry": {
            "page_tokens": 64,
            "planes": [
                {"name": "kv.layer0.k", "unit_bytes": 4096},
                {"name": "kv.layer0.v", "unit_bytes": 4096},
            ],
            "row_plane_name": "state.continuation_pool",
            "row_bytes": 512,
        },
        "continuation": {
            "row_bytes": 512,
            "state_rows_per_request": 1,
            "regions": [{"name": "final_hidden", "offset_bytes": 0, "size_bytes": 256}],
        },
        "max_active": 4,
        "max_sequence_tokens": 8192,
        "prefill_chunk_size": 128,
        "page_tokens": 64,
        "completion_token_capacity": 0,
        "allocations": [
            {
                "id": 1,
                "name": "w.scale",
                "storage_class": "persistent_weights",
                "nbytes": 16384,
                "alignment": 16384,
                "payload_name": "w.scale",
            },
            {
                "id": 2,
                "name": "retained.input",
                "storage_class": "retained_storage",
                "nbytes": 4096,
                "alignment": 256,
            },
            {
                "id": 3,
                "name": "scratch.arena",
                "storage_class": "scratch_arena",
                "nbytes": 4096,
                "alignment": 256,
            },
            {
                "id": 4,
                "name": "retained.output",
                "storage_class": "retained_storage",
                "nbytes": 4096,
                "alignment": 256,
            },
            {
                "id": 5,
                "name": "state.continuation_pool",
                "storage_class": "retained_storage",
                "nbytes": 0,
                "alignment": 256,
                "sizing": {"group": "state_rows", "unit_bytes": 512, "maximum": 32},
            },
            {
                "id": 6,
                "name": "kv.layer0.k",
                "storage_class": "retained_storage",
                "nbytes": 0,
                "alignment": 16384,
                "sizing": {"group": "kv_pages", "unit_bytes": 4096, "maximum": 64},
            },
        ],
        "graphs": [
            {
                "name": "decode_b1",
                "kind": "decode",
                "batch_capacity": 1,
                "token_capacity": 1,
                "prefill_capacity": 0,
                "state_rows_per_request": 1,
                "arg_bindings": [
                    {"slot": 0, "allocation_id": 1, "byte_offset": 0},
                    {"slot": 1, "allocation_id": 2, "byte_offset": 0},
                    {"slot": 2, "allocation_id": 3, "byte_offset": 0},
                    {"slot": 3, "allocation_id": 4, "byte_offset": 0},
                ],
            }
        ],
    }


def _make_signed_directory_ingot(
    root: Path,
    *,
    name: str = "signed_ingot",
    payload: bytes | None = None,
    namespace: str = "test-publisher",
) -> tuple[Path, Path, str, bytes, str]:
    if payload is None:
        payload = bytes((index * 37 + 11) & 0xFF for index in range(16_384))
    signing_key_hex, public_key_hex = superalloy_crucible.generate_ed25519_keypair()
    contract = _sample_contract_dict()
    contract["rank"] = 0
    contract["hardware_identity"] = "apple10-metal4"
    ingot_dir = root / name
    meta = superalloy_crucible.export_ingot(
        json.dumps(contract, sort_keys=True),
        {"w.scale": payload},
        None,
        str(ingot_dir),
        "directory",
        signing_key_hex,
        namespace,
    )
    assert meta["output_format"] == "directory"
    assert (ingot_dir / "model.safetensors").is_file()
    trust_path = root / f"{name}_publisher.json"
    trust_path.write_text(
        json.dumps(
            [
                {
                    "name": "Test Publisher",
                    "namespace": namespace,
                    "public_key": public_key_hex,
                    "development": False,
                }
            ]
        ),
        encoding="utf-8",
    )
    return ingot_dir, trust_path, public_key_hex, payload, signing_key_hex


def test_prepared_weight_importer_authenticates_reads_and_pickles(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ingot_dir, trust_path, _pk_hex, payload, _sk_hex = _make_signed_directory_ingot(tmp_path)

    calls: list[tuple[Any, ...]] = []
    original_inspector = superalloy_crucible.inspect_ingot_weights

    def _spy(*args: Any, **kwargs: Any) -> Any:
        calls.append(args)
        return original_inspector(*args, **kwargs)

    monkeypatch.setattr(superalloy_crucible, "inspect_ingot_weights", _spy)
    importer = PreparedWeightImporter.open(ingot_dir, trust_store_path=trust_path)
    assert len(calls) == 1
    assert calls[0][0] == str(ingot_dir)
    assert calls[0][1] == str(trust_path)
    assert calls[0][2] is True
    assert calls[0][3] is False

    assert importer.used_native_inspector is True
    assert importer.signature_verified is True
    assert importer.payload_hashes_verified is True
    assert importer.signer_fingerprint_hex is not None
    assert len(importer.signer_fingerprint_hex) == 64
    assert len(importer.core_id_hex) == 64
    assert importer.deployment_id == "apple10-metal4-tp1"
    assert importer.rank_index == 0
    assert importer.max_active_requests == 4
    assert importer.max_sequence_tokens == 8192
    assert importer.prefill_chunk_size == 128
    assert importer.page_tokens == 64
    assert len(importer.weights) == 1
    view = importer.weights[0]
    assert isinstance(view, PreparedWeightView)
    assert view.allocation_id == 1
    assert view.name == "w.scale"
    assert view.nbytes == 16_384
    assert view.alignment == 16_384
    assert view.shard_path.is_file()
    assert view.byte_offset > 0
    assert view.read_bytes() == payload
    assert view.compute_sha256() == view.sha256_hex
    assert view.verify_sha256() is True
    assert importer.verify_weights() is True

    # Profile invariants extracted from the authenticated Rust catalog.
    profile = importer.source_profile
    assert profile["core_id_hex"] == importer.core_id_hex
    assert profile["deployment_id"] == "apple10-metal4-tp1"
    assert profile["signer_fingerprint_hex"] == importer.signer_fingerprint_hex
    assert profile["rank_index"] == 0
    assert profile["max_active_requests"] == 4
    assert profile["max_sequence_tokens"] == 8192
    assert profile["prefill_chunk_size"] == 128
    assert profile["page_tokens"] == 64
    assert profile["weight_layout"] == [
        {
            "allocation_id": 1,
            "name": "w.scale",
            "storage_class": "persistent_weights",
            "nbytes": 16_384,
            "alignment": 16_384,
        }
    ]

    # Pickling stores only paths/offsets (no open mmap handles).
    restored = pickle.loads(pickle.dumps(importer))
    assert isinstance(restored, PreparedWeightImporter)
    assert restored.core_id_hex == importer.core_id_hex
    assert restored.source_profile == importer.source_profile
    assert restored.weights == importer.weights
    assert restored.weights[0].shard_path == view.shard_path
    assert restored.weights[0].read_bytes() == payload

    restored_view = pickle.loads(pickle.dumps(view))
    assert restored_view == view
    assert restored_view.read_bytes() == payload


def test_missing_native_inspector_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ingot_dir, trust_path, _pk_hex, _payload, _sk_hex = _make_signed_directory_ingot(
        tmp_path, name="missing_inspector_ingot"
    )
    monkeypatch.setattr(superalloy_crucible, "inspect_ingot_weights", None)
    with pytest.raises(RuntimeError, match="inspect_ingot_weights"):
        PreparedWeightImporter.open(ingot_dir, trust_store_path=trust_path)


def test_read_into_streams_exact_bytes_and_validates_buffer_length(tmp_path: Path) -> None:
    payload = bytes((index * 53 + 7) & 0xFF for index in range(16_384))
    shard = tmp_path / "shard.safetensors"
    prefix = b"\xaa" * 512
    suffix = b"\xbb" * 256
    shard.write_bytes(prefix + payload + suffix)
    view = PreparedWeightView(
        allocation_id=1,
        name="w.scale",
        shard_path=shard,
        byte_offset=len(prefix),
        nbytes=len(payload),
        sha256_hex="0" * 64,
        alignment=16_384,
    )

    exact = bytearray(len(payload))
    view.read_into(exact)
    assert bytes(exact) == payload

    # A larger destination only receives the slice bytes.
    larger = bytearray(b"\xcc" * (len(payload) + 64))
    view.read_into(larger)
    assert bytes(larger[: len(payload)]) == payload
    assert bytes(larger[len(payload) :]) == b"\xcc" * 64

    # memoryview destinations are supported.
    via_view = bytearray(len(payload))
    view.read_into(memoryview(via_view))
    assert bytes(via_view) == payload

    # Short buffers fail closed before touching data.
    short = bytearray(len(payload) - 1)
    with pytest.raises(RebuildError, match="smaller than weight slice"):
        view.read_into(short)
    assert bytes(short) == b"\x00" * (len(payload) - 1)

    # Multi-chunk (> 4 MiB) streaming stays exact across chunk boundaries.
    big_payload = bytes((index * 29 + 3) & 0xFF for index in range((4 * 1024 * 1024) + 4099))
    big_shard = tmp_path / "big.safetensors"
    big_shard.write_bytes(b"\x11" * 128 + big_payload)
    big_view = PreparedWeightView(
        allocation_id=2,
        name="w.big",
        shard_path=big_shard,
        byte_offset=128,
        nbytes=len(big_payload),
        sha256_hex="0" * 64,
        alignment=16_384,
    )
    streamed = bytearray(len(big_payload))
    big_view.read_into(streamed)
    assert bytes(streamed) == big_payload


def test_compatible_for_weight_reuse_allows_serving_knobs_and_rejects_layout(
    tmp_path: Path,
) -> None:
    ingot_dir, trust_path, _pk_hex, _payload, _sk_hex = _make_signed_directory_ingot(tmp_path)
    importer = PreparedWeightImporter.open(ingot_dir, trust_store_path=trust_path)
    source = importer.source_profile

    target = copy.deepcopy(source)
    target["max_active_requests"] = 8
    target["prefill_chunk_size"] = 256
    target["prefill_buckets"] = [128, 256]
    target["decode_buckets"] = [1, 2, 4]
    target["kv_budget_override"] = 1024
    assert compatible_for_weight_reuse(source, target) is True
    assert importer.compatible_for_weight_reuse(target) is True
    assert importer.compatible_for_weight_reuse(source, target) is True
    assert PreparedWeightImporter.compatible_for_weight_reuse(source, target) is True

    # Alias form: `max_active` differs only on the mutable deployment knob.
    alias_target = copy.deepcopy(source)
    alias_target.pop("max_active_requests", None)
    alias_target["max_active"] = 16
    assert compatible_for_weight_reuse(source, alias_target) is True

    plan = importer.plan_rebuild(
        target_max_active=8,
        target_prefill_chunk_size=256,
        target_prefill_buckets=(128, 256),
        target_decode_buckets=(1, 2, 4),
        target_kv_budget_override=1024,
        dry_run=True,
    )
    assert plan.dry_run is True
    assert plan.target_profile["max_active_requests"] == 8
    assert plan.target_profile["prefill_chunk_size"] == 256
    assert plan.target_profile["prefill_buckets"] == [128, 256]
    assert plan.target_profile["decode_buckets"] == [1, 2, 4]
    assert plan.target_profile["kv_budget_override"] == 1024
    assert plan.weights == importer.weights
    assert plan.weight_count == 1
    assert plan.total_weight_bytes == 16_384
    assert "--max-active" in plan.reproduction_args
    assert "8" in plan.reproduction_args
    assert "--prefill-chunk-size" in plan.reproduction_args
    assert "256" in plan.reproduction_args
    assert "--prefill-buckets" in plan.reproduction_args
    assert "128,256" in plan.reproduction_args
    assert "--decode-buckets" in plan.reproduction_args
    assert "1,2,4" in plan.reproduction_args
    assert "--kv-budget-override" in plan.reproduction_args
    assert "1024" in plan.reproduction_args

    # Every emitted reproduction argument must round-trip through `smelt rebuild`.
    parser = smelt_cli._build_parser()
    parsed_repro = parser.parse_args(list(plan.reproduction_args))
    assert parsed_repro.command == "rebuild"
    assert parsed_repro.ingot == str(ingot_dir)
    assert parsed_repro.trust_store == str(trust_path)
    assert parsed_repro.max_active == 8
    assert parsed_repro.prefill_chunk_size == 256
    assert parsed_repro.prefill_buckets == (128, 256)
    assert parsed_repro.decode_buckets == (1, 2, 4)
    assert parsed_repro.kv_budget_override == 1024

    plan_dict = plan.to_dict()
    assert plan_dict["dry_run"] is True
    assert plan_dict["target_profile"]["max_active_requests"] == 8
    assert plan_dict["weights"][0]["name"] == "w.scale"

    # Core identity mismatch fails closed.
    core_bad = copy.deepcopy(source)
    core_bad["core_id_hex"] = "f" * 64
    with pytest.raises(WeightReuseCompatibilityError, match="core_id_hex"):
        compatible_for_weight_reuse(source, core_bad)
    with pytest.raises(ValueError):
        importer.compatible_for_weight_reuse(core_bad)

    # Rank count / rank index mismatch fails closed.
    rank_bad = copy.deepcopy(source)
    rank_bad["rank_index"] = 1
    with pytest.raises(WeightReuseCompatibilityError, match="rank_index"):
        compatible_for_weight_reuse(source, rank_bad)

    # Signer mismatch fails closed.
    signer_bad = copy.deepcopy(source)
    signer_bad["signer_fingerprint_hex"] = "0" * 64
    with pytest.raises(WeightReuseCompatibilityError, match="signer_fingerprint_hex"):
        compatible_for_weight_reuse(source, signer_bad)

    # KV page geometry mismatch fails closed.
    page_bad = copy.deepcopy(source)
    page_bad["page_tokens"] = 128
    with pytest.raises(WeightReuseCompatibilityError, match="page_tokens"):
        compatible_for_weight_reuse(source, page_bad)

    # Weight layout invariant mismatch fails closed.
    layout_bad = copy.deepcopy(source)
    layout_bad["weight_layout"][0]["nbytes"] += 1
    with pytest.raises(WeightReuseCompatibilityError, match="weight_layout"):
        compatible_for_weight_reuse(source, layout_bad)

    # Introducing an unknown invariant is rejected rather than silently ignored.
    extra_invariant = copy.deepcopy(source)
    extra_invariant["model_id"] = "org/other-model"
    with pytest.raises(WeightReuseCompatibilityError, match="model_id"):
        compatible_for_weight_reuse(source, extra_invariant)

    # Invalid target knob values are rejected.
    with pytest.raises(ValueError):
        importer.plan_rebuild(target_max_active=0)
    with pytest.raises(ValueError):
        importer.plan_rebuild(target_prefill_chunk_size=0)
    with pytest.raises(WeightReuseCompatibilityError):
        importer.plan_rebuild(target_kv_budget_override=-1)


def test_prefill_chunk_size_guard_uses_max_sequence_tokens(tmp_path: Path) -> None:
    ingot_dir, trust_path, _pk_hex, _payload, _sk_hex = _make_signed_directory_ingot(
        tmp_path, name="guard_ingot"
    )
    importer = PreparedWeightImporter.open(ingot_dir, trust_store_path=trust_path)
    assert importer.max_sequence_tokens == 8192
    assert importer.source_profile["max_sequence_tokens"] == 8192

    with pytest.raises(ValueError, match="max_sequence_tokens"):
        importer.plan_rebuild(target_prefill_chunk_size=8192 + 1)

    plan = importer.plan_rebuild(target_prefill_chunk_size=8192, dry_run=True)
    assert plan.target_profile["prefill_chunk_size"] == 8192
    assert plan.target_profile["max_sequence_tokens"] == 8192


def test_smelt_rebuild_skip_payload_hashes_skips_weight_verification(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    ingot_dir, trust_path, _pk_hex, _payload, _sk_hex = _make_signed_directory_ingot(
        tmp_path, name="skip_hashes_ingot"
    )
    inspector_calls: list[tuple[Any, ...]] = []
    original_inspector = superalloy_crucible.inspect_ingot_weights

    def _spy_inspector(*args: Any, **kwargs: Any) -> Any:
        inspector_calls.append(args)
        return original_inspector(*args, **kwargs)

    def _fail_verify_weights(self: PreparedWeightImporter) -> bool:
        raise AssertionError("verify_weights must not be called with --skip-payload-hashes")

    monkeypatch.setattr(superalloy_crucible, "inspect_ingot_weights", _spy_inspector)
    monkeypatch.setattr(PreparedWeightImporter, "verify_weights", _fail_verify_weights)

    rc = smelt_cli.main(
        [
            "rebuild",
            str(ingot_dir),
            "--trust-store",
            str(trust_path),
            "--skip-payload-hashes",
            "--dry-run",
            "--json",
        ],
        recipes=(),
    )
    assert rc == 0
    assert len(inspector_calls) == 1
    assert inspector_calls[0][2] is False
    payload = json.loads(capsys.readouterr().out)
    assert payload["payload_hashes_verified"] is False
    assert payload["signature_verified"] is True


def test_tampered_weight_shard_fails_sha256_verification(tmp_path: Path) -> None:
    ingot_dir, trust_path, _pk_hex, _payload, _sk_hex = _make_signed_directory_ingot(
        tmp_path, name="tamper_ingot"
    )
    importer = PreparedWeightImporter.open(ingot_dir, trust_store_path=trust_path)
    view = importer.weights[0]
    shard = view.shard_path
    raw = bytearray(shard.read_bytes())
    raw[view.byte_offset] ^= 0xFF
    shard.write_bytes(raw)

    assert view.verify_sha256() is False
    with pytest.raises(IngotPayloadIntegrityError):
        importer.verify_weights()
    with pytest.raises((IngotPayloadIntegrityError, ValueError), match="SHA-256|tampered"):
        PreparedWeightImporter.open(ingot_dir, trust_store_path=trust_path)
    with pytest.raises((IngotPayloadIntegrityError, ValueError), match="SHA-256|tampered"):
        PreparedWeightImporter.open(
            ingot_dir, allow_untrusted_dev=True, trust_store_path=None
        )


def test_missing_trust_store_rejected_and_dev_opt_in(tmp_path: Path) -> None:
    ingot_dir, trust_path, _pk_hex, _payload, _sk_hex = _make_signed_directory_ingot(
        tmp_path, name="trust_ingot"
    )
    with pytest.raises(IngotAuthenticationError, match="trust_store"):
        PreparedWeightImporter.open(ingot_dir)

    dev_importer = PreparedWeightImporter.open(
        ingot_dir, trust_store_path=None, allow_untrusted_dev=True
    )
    assert dev_importer.used_native_inspector is True
    assert dev_importer.signature_verified is False
    assert dev_importer.signer_fingerprint_hex is None
    assert dev_importer.payload_hashes_verified is True
    assert dev_importer.weights[0].read_bytes() == _payload

    missing_trust = tmp_path / "missing_publisher.json"
    with pytest.raises(IngotAuthenticationError, match="not found"):
        PreparedWeightImporter.open(ingot_dir, trust_store_path=missing_trust)
    with pytest.raises(IngotAuthenticationError, match="not found"):
        PreparedWeightImporter.open(
            ingot_dir, trust_store_path=missing_trust, allow_untrusted_dev=True
        )

    # Wrong publisher key is rejected.
    _, other_pk = superalloy_crucible.generate_ed25519_keypair()
    wrong_trust = tmp_path / "wrong_publisher.json"
    wrong_trust.write_text(
        json.dumps(
            [
                {
                    "name": "Wrong Publisher",
                    "namespace": "test-publisher",
                    "public_key": other_pk,
                    "development": False,
                }
            ]
        ),
        encoding="utf-8",
    )
    with pytest.raises(IngotAuthenticationError):
        PreparedWeightImporter.open(ingot_dir, trust_store_path=wrong_trust)

    with pytest.raises(RebuildError, match="does not exist"):
        PreparedWeightImporter.open(tmp_path / "absent_ingot")


def test_smelt_rebuild_cli_dry_run_json(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    ingot_dir, trust_path, _pk_hex, _payload, _sk_hex = _make_signed_directory_ingot(
        tmp_path, name="cli_ingot"
    )
    rc = smelt_cli.main(
        [
            "rebuild",
            str(ingot_dir),
            "--trust-store",
            str(trust_path),
            "--max-active",
            "6",
            "--prefill-chunk-size",
            "256",
            "--prefill-buckets",
            "64,128,256",
            "--decode-buckets",
            "1,2,4",
            "--kv-budget-override",
            "2048",
            "--dry-run",
            "--json",
        ],
        recipes=(),
    )
    assert rc == 0
    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert payload["dry_run"] is True
    assert payload["signature_verified"] is True
    assert payload["payload_hashes_verified"] is True
    assert payload["target_profile"]["max_active_requests"] == 6
    assert payload["target_profile"]["prefill_chunk_size"] == 256
    assert payload["target_profile"]["prefill_buckets"] == [64, 128, 256]
    assert payload["target_profile"]["decode_buckets"] == [1, 2, 4]
    assert payload["target_profile"]["kv_budget_override"] == 2048
    assert payload["weight_count"] == 1
    assert payload["weights"][0]["name"] == "w.scale"
    assert payload["weights"][0]["nbytes"] == 16_384
    assert payload["reproduction_args"][0] == "rebuild"
    assert "--max-active" in payload["reproduction_args"]
    assert "--prefill-chunk-size" in payload["reproduction_args"]
    assert "--prefill-buckets" in payload["reproduction_args"]
    assert "--decode-buckets" in payload["reproduction_args"]
    assert "--kv-budget-override" in payload["reproduction_args"]

    # CLI-emitted reproduction args parse cleanly again through smelt's own parser.
    parser = smelt_cli._build_parser()
    reparsed = parser.parse_args(list(payload["reproduction_args"]))
    assert reparsed.command == "rebuild"
    assert reparsed.ingot == str(ingot_dir)
    assert reparsed.trust_store == str(trust_path)
    assert reparsed.max_active == 6
    assert reparsed.prefill_chunk_size == 256
    assert reparsed.prefill_buckets == (64, 128, 256)
    assert reparsed.decode_buckets == (1, 2, 4)
    assert reparsed.kv_budget_override == 2048
    assert reparsed.dry_run is True
    assert reparsed.json is True

    # Missing trust store fails closed through CLI.
    rc_fail = smelt_cli.main(["rebuild", str(ingot_dir), "--dry-run", "--json"], recipes=())
    assert rc_fail == 2
    err = capsys.readouterr().err
    assert "smelt rebuild:" in err
    assert "trust_store" in err

    # Explicit dev opt-in works for unsigned/untrusted fixture workflows.
    rc_dev = smelt_cli.main(
        [
            "rebuild",
            str(ingot_dir),
            "--allow-untrusted-dev",
            "--max-active",
            "2",
            "--dry-run",
            "--json",
        ],
        recipes=(),
    )
    assert rc_dev == 0
    dev_payload = json.loads(capsys.readouterr().out)
    assert dev_payload["signature_verified"] is False
    assert dev_payload["target_profile"]["max_active_requests"] == 2


def test_rebuild_module_respects_core_boundary() -> None:
    source = (REPO_ROOT / "smelt" / "preparation" / "rebuild.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots.update(alias.name.split(".", 1)[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            roots.add(node.module.split(".", 1)[0])
    assert "alloys" not in roots
    assert "qualify" not in roots
