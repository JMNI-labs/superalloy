"""Recipe-free CLI runner for ``smelt`` accepting explicit ``recipes: Sequence[Any]``.

Zero plugin discovery and zero environment-variable behavior toggles.
External recipe packages pass their explicit recipe registry tuple directly to
``smelt.cli.main(argv, recipes=...)``.

Subcommands:
- ``plan``: Inspect memory plan, 33-program catalog, strip-packed scratch peak,
  and kernel dispatch breakdown without touching the GPU.
- ``export``: Run the 9-stage preparation pipeline and emit a directory or packed
  16 KiB-aligned ``.safetensors`` ``ingot``.
- ``debug-serve``: Run the diagnostic ``DirectRunner`` (``--direct [--eager]``)
  to exercise step packing, poisoned scratch, and Execution ABI 6 completion records.
"""

from __future__ import annotations

import argparse
import base64
import importlib
import json
import shutil
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from smelt.cli.banner import print_export_banner
from smelt.direct.runner import DirectRequest, DirectRunner
from smelt.preparation.compact import (
    COMPACT_CLI_HELP,
    COMPACT_MODES,
    DEFAULT_COMPACT_MODE,
    CompactMode,
    hook_accepts_compact,
    validate_compact_mode,
)
from smelt.preparation.rebuild import (
    PreparedWeightImporter,
)
from smelt.preparation.runtime_core import (
    IngotOutputFormat,
    PreparedBuildArtifacts,
    RuntimeCoreExporter,
)
from smelt.preparation.tuning import M5_PRO_ROOFLINE_PROFILE, DeviceProfile


def _gib(nbytes: int) -> float:
    return nbytes / float(1024**3)


def _mib(nbytes: int) -> float:
    return nbytes / float(1024**2)


def _find_recipe(recipes: Sequence[Any], name: str) -> Any:
    for recipe in recipes:
        if getattr(recipe, "name", None) == name:
            return recipe
    available = ", ".join(str(getattr(r, "name", r)) for r in recipes) or "<none>"
    raise KeyError(f"Unknown recipe {name!r} (registered: {available})")


def _resolve_recipe_hook(recipe: Any) -> Any:
    """Resolve the explicit ``build_prepared_artifacts`` hook for an implemented recipe."""
    is_impl = getattr(recipe, "is_implemented", True)
    if not is_impl:
        raise NotImplementedError(
            f"Recipe {getattr(recipe, 'name', recipe)!r} is a planned stub and is not yet implemented"
        )

    # Prefer direct callable hook on the recipe object if provided.
    hook = getattr(recipe, "build_prepared_artifacts", None)
    if hook is None:
        mod_path = getattr(recipe, "implemented_module", None)
        if not mod_path:
            raise RuntimeError(
                f"Recipe {getattr(recipe, 'name', recipe)!r} provides neither "
                f"`build_prepared_artifacts` nor `implemented_module`"
            )
        mod = importlib.import_module(mod_path)
        hook = getattr(mod, "build_prepared_artifacts", None)
        if hook is None:
            raise RuntimeError(
                f"Recipe module {mod_path!r} does not export `build_prepared_artifacts`"
            )
    return hook


def _resolve_recipe_artifacts(
    recipe: Any,
    *,
    arm_name: str,
    device: DeviceProfile,
    context_limit: int | None = None,
    max_active: int | None = None,
    snapshot_rows: int | None = None,
    checkpoint_path: str | Path | None = None,
    reproduction_args: tuple[str, ...] = (),
    compact: str | CompactMode = DEFAULT_COMPACT_MODE,
) -> PreparedBuildArtifacts:
    """Invoke a caller-provided recipe's explicit preparation hook (zero plugin discovery)."""
    compact_mode = validate_compact_mode(compact)
    hook = _resolve_recipe_hook(recipe)

    call_kwargs: dict[str, Any] = {
        "arm_name": arm_name,
        "device": device,
        "context_limit": context_limit,
        "max_active": max_active,
        "snapshot_rows": snapshot_rows,
        "checkpoint_path": checkpoint_path,
        "reproduction_args": reproduction_args,
    }
    if hook_accepts_compact(hook):
        call_kwargs["compact"] = compact_mode.value
    return hook(**call_kwargs)


def _format_plan_text(
    *,
    recipe_name: str,
    arm_name: str,
    artifacts: PreparedBuildArtifacts,
    device: DeviceProfile,
    compact: str = DEFAULT_COMPACT_MODE.value,
    compact_note: str | None = None,
) -> str:
    storage = artifacts.storage
    catalog = artifacts.catalog
    contract = artifacts.contract
    summary = storage.summary()
    breakdown = catalog.kernel_dispatch_breakdown()

    lines: list[str] = []
    lines.append(
        f"superalloy plan :: recipe={recipe_name}  arm={arm_name}  "
        f"compact={compact}  model={contract.model_id}"
    )
    lines.append(
        f"Hardware Profile: {device.name} ({device.hw_model}, {device.gpu_family}, "
        f"{device.msl_version}, submit={device.submission.mode})"
    )
    if compact_note:
        lines.append(f"Compact Note: {compact_note}")
    lines.append("")

    # Section 1: Memory Plan
    lines.append("=== Memory Plan (CoreStorage + Dynamic Cache Groups) ===")
    lines.append(f"  {'Class / Group':<34} {'Bytes':>16} {'MiB':>10} {'GiB':>8}")
    lines.append("  " + "-" * 72)
    rows = [
        ("PersistentWeights (raw)", summary.persistent_weights_bytes),
        ("PersistentWeights (16 KiB aligned)", summary.persistent_weights_aligned_bytes),
        ("KV_PAGES (dynamic planned)", summary.dynamic_kv_pages_bytes),
        ("STATE_ROWS (ContinuationPool)", summary.dynamic_state_rows_bytes),
        ("RetainedStorage (fixed)", summary.retained_storage_bytes),
        ("ScratchArena (strip-packed peak)", summary.scratch_arena_bytes),
        ("TOTAL SERVING RESIDENCY", summary.total_serving_bytes),
    ]
    for label, nbytes in rows:
        lines.append(
            f"  {label:<34} {nbytes:>16,d} {_mib(nbytes):>10.2f} {_gib(nbytes):>8.3f}"
        )

    ceiling = artifacts.inspection_summary.get("serving_residency_limit_bytes")
    if isinstance(ceiling, int) and ceiling > 0:
        status = "PASS" if summary.total_serving_bytes <= ceiling else "EXCEEDS"
        lines.append(
            f"  Ceiling Check: {_gib(summary.total_serving_bytes):.3f} GiB / "
            f"{_gib(ceiling):.2f} GiB [{status}]"
        )
    lines.append(
        f"  Active Transients: {summary.active_transient_bytes} B "
        f"(retired: {summary.retired_transient_count})"
    )
    lines.append("")

    # Section 2: Program Catalog
    lines.append(f"=== Prepared Program Catalog ({len(catalog)} programs) ===")
    lines.append(
        f"  {'PROGRAM':<28} {'KIND':<18} {'B':>3} {'PREFILL':>8} "
        f"{'2F':>3} {'OPS':>6} {'SCRATCH (MiB)':>14}"
    )
    lines.append("  " + "-" * 86)
    for prog in catalog.programs:
        sig = prog.signature
        scratch_mib = _mib(prog.scratch_plan.peak_bytes) if prog.scratch_plan else 0.0
        dual = "yes" if sig.allows_dual_frame_pipeline else "no"
        lines.append(
            f"  {sig.name:<28} {sig.kind.value:<18} {sig.batch_capacity:>3} "
            f"{sig.prefill_capacity:>8} {dual:>3} {prog.op_count:>6} {scratch_mib:>14.2f}"
        )
    lines.append("")

    # Section 3: Kernel Dispatch Breakdown
    unique_kernels = catalog.unique_kernels()
    total_ops = sum(p.op_count for p in catalog.programs)
    lines.append(
        f"=== Kernel Dispatch Breakdown ({len(unique_kernels)} unique entry points, "
        f"{total_ops:,d} total ops across catalog) ==="
    )
    lines.append(f"  {'ENTRY POINT / OP':<44} {'DISPATCHES':>12}")
    lines.append("  " + "-" * 58)
    for entry_pt, count in breakdown.items():
        lines.append(f"  {entry_pt:<44} {count:>12,d}")

    return "\n".join(lines)


def _looks_like_key_path(value: str) -> bool:
    return (
        "/" in value
        or "\\" in value
        or value.endswith((".pem", ".key", ".hex"))
    )


_PKCS8_ED25519_OID = bytes([0x06, 0x03, 0x2B, 0x65, 0x70])


def _extract_ed25519_seed_from_pkcs8_pem(pem_text: str) -> str:
    b64 = "".join(
        line.strip()
        for line in pem_text.strip().splitlines()
        if not line.strip().startswith("-----")
    )
    der = base64.b64decode(b64, validate=True)
    if (
        len(der) >= 48
        and der[0] == 0x30
        and _PKCS8_ED25519_OID in der[:-34]
        and der[-34] == 0x04
        and der[-33] == 0x20
    ):
        return der[-32:].hex()
    raise ValueError("unrecognized Ed25519 PKCS#8 PEM structure")


def _resolve_signing_args(
    signing_key: str | None,
    passphrase_file: str | None,
) -> tuple[str | None, Path | None]:
    """Resolve ``--signing-key`` and ``--passphrase-file`` for ``smelt export``.

    Returns ``(signing_key_hex, deferred_encrypted_key_path)``.
    """
    if signing_key is None:
        if passphrase_file is not None:
            raise ValueError("--passphrase-file requires --signing-key")
        return None, None

    stripped = signing_key.strip()
    if not stripped:
        raise ValueError("--signing-key must not be empty")

    key_path = Path(stripped)
    if key_path.is_file():
        raw = key_path.read_text(encoding="utf-8")
        if "BEGIN ENCRYPTED PRIVATE KEY" in raw:
            if passphrase_file is not None and not Path(passphrase_file).is_file():
                raise FileNotFoundError(f"Passphrase file not found: {passphrase_file}")
            return None, key_path
        if passphrase_file is not None:
            raise ValueError(
                "--passphrase-file is only valid with an encrypted PEM --signing-key file"
            )
        if "BEGIN PRIVATE KEY" in raw:
            return _extract_ed25519_seed_from_pkcs8_pem(raw), None
        hex_seed = raw.strip()
        seed_bytes = bytes.fromhex(hex_seed)
        if len(seed_bytes) != 32:
            raise ValueError(f"hex signing key must decode to 32 bytes (got {len(seed_bytes)})")
        return seed_bytes.hex(), None

    if _looks_like_key_path(stripped):
        raise FileNotFoundError(f"Signing key file not found: {stripped}")

    if passphrase_file is not None:
        raise ValueError(
            "--passphrase-file is only valid with an encrypted PEM --signing-key file"
        )
    try:
        seed_bytes = bytes.fromhex(stripped)
    except ValueError as exc:
        raise ValueError(
            "invalid --signing-key (expected 64-char hex seed or path to a signing key file)"
        ) from exc
    if len(seed_bytes) != 32:
        raise ValueError(f"hex signing key must decode to 32 bytes (got {len(seed_bytes)})")
    return seed_bytes.hex(), None


def _require_superalloy_cli() -> str:
    cli_bin = shutil.which("superalloy")
    if cli_bin is None:
        raise RuntimeError(
            "encrypted --signing-key requires the `superalloy` CLI on PATH to re-sign the exported ingot"
        )
    return cli_bin


def _sign_with_superalloy_cli(
    ingot_path: Path,
    key_path: Path,
    *,
    cli_bin: str | None = None,
    publisher_id: str | None = None,
    passphrase_file: str | None = None,
) -> None:
    resolved_bin = cli_bin or _require_superalloy_cli()
    cmd = [resolved_bin, "sign", str(ingot_path), "--key", str(key_path)]
    if passphrase_file is not None:
        cmd.extend(["--passphrase-file", str(passphrase_file)])
    if publisher_id is not None:
        cmd.extend(["--namespace", publisher_id])
    proc = subprocess.run(cmd, check=False, capture_output=True, text=True)
    if proc.returncode != 0:
        detail = proc.stderr.strip() or proc.stdout.strip() or f"exit {proc.returncode}"
        raise RuntimeError(f"`superalloy sign` failed: {detail}")


def _parse_positive_int_csv(value: str) -> tuple[int, ...]:
    """Parse a comma-separated list of positive integers for bucket CLI flags."""
    tokens = [token.strip() for token in value.split(",")]
    if not tokens or any(not token for token in tokens):
        raise argparse.ArgumentTypeError(
            f"expected comma-separated positive integers, got {value!r}"
        )
    out: list[int] = []
    for token in tokens:
        try:
            item = int(token)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(
                f"invalid positive integer {token!r} in {value!r}"
            ) from exc
        if item <= 0:
            raise argparse.ArgumentTypeError(
                f"bucket entries must be positive integers, got {item}"
            )
        out.append(item)
    return tuple(out)


def _parse_non_negative_int(value: str) -> int:
    """Parse a non-negative integer for ``--kv-budget-override``."""
    try:
        item = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid integer {value!r}") from exc
    if item < 0:
        raise argparse.ArgumentTypeError(
            f"value must be a non-negative integer, got {item}"
        )
    return item


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="smelt",
        description="superalloy recipe-free model preparation CLI (plan / export / debug-serve).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # plan
    p_plan = sub.add_parser("plan", help="Compute exact memory plan, program catalog, and kernel breakdown.")
    p_plan.add_argument("--recipe", required=True, help="Registered recipe name (e.g. qwen3_dense).")
    p_plan.add_argument("--arm", default="mxfp4", help="Quantization arm name (e.g. bf16, mxfp4, qa8).")
    p_plan.add_argument("--context-limit", type=int, default=None, help="Override context token limit.")
    p_plan.add_argument("--max-active", type=int, default=None, help="Override max concurrent requests.")
    p_plan.add_argument("--snapshot-rows", type=int, default=None, help="Override ContinuationPool snapshot rows.")
    p_plan.add_argument(
        "--compact",
        choices=COMPACT_MODES,
        default=DEFAULT_COMPACT_MODE.value,
        help=COMPACT_CLI_HELP,
    )
    p_plan.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")

    # export
    p_exp = sub.add_parser("export", help="Run the 9-stage preparation pipeline and emit an ingot.")
    p_exp.add_argument("--recipe", required=True, help="Registered recipe name.")
    p_exp.add_argument("--arm", default="mxfp4", help="Quantization arm name.")
    p_exp.add_argument("--output", required=True, help="Destination directory or .safetensors path.")
    p_exp.add_argument(
        "--format",
        choices=("directory", "packed"),
        default="directory",
        help="Ingot container output format.",
    )
    p_exp.add_argument("--checkpoint", default=None, help="Optional checkpoint directory or .safetensors path.")
    p_exp.add_argument("--context-limit", type=int, default=None, help="Override context token limit.")
    p_exp.add_argument("--max-active", type=int, default=None, help="Override max concurrent requests.")
    p_exp.add_argument("--poison-guard-bytes", type=int, default=0, help="Optional 256 B scratch poison redzone.")
    p_exp.add_argument(
        "--signing-key",
        default=None,
        help="Path to Ed25519 signing key file (encrypted PEM, legacy plaintext PEM, or 64-char hex seed) or raw 64-char hex seed.",
    )
    p_exp.add_argument(
        "--publisher-id",
        default=None,
        help="Publisher namespace / ID bound to the exported ingot signature.",
    )
    p_exp.add_argument(
        "--passphrase-file",
        default=None,
        help="Optional file containing passphrase for an encrypted --signing-key PEM.",
    )
    p_exp.add_argument(
        "--compact",
        choices=COMPACT_MODES,
        default=DEFAULT_COMPACT_MODE.value,
        help=COMPACT_CLI_HELP,
    )
    p_exp.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")

    # debug-serve
    p_dbg = sub.add_parser(
        "debug-serve",
        help="Diagnostic reference scheduler & step packer (fault isolation only).",
    )
    p_dbg.add_argument("--recipe", required=True, help="Registered recipe name.")
    p_dbg.add_argument("--arm", default="mxfp4", help="Quantization arm name.")
    p_dbg.add_argument("--direct", action="store_true", help="Use diagnostic Python DirectRunner.")
    p_dbg.add_argument("--eager", action="store_true", help="Enable op-by-op eager verification.")
    p_dbg.add_argument(
        "--poison-scratch",
        action="store_true",
        default=True,
        help="Fill ScratchArena with 0x7FC0_DEAD before every step (default: enabled).",
    )
    p_dbg.add_argument("--prompt-tokens", type=int, default=160, help="Synthetic prompt token count.")
    p_dbg.add_argument("--decode-steps", type=int, default=4, help="Max new tokens per request.")
    p_dbg.add_argument("--batch-size", type=int, default=1, help="Number of concurrent diagnostic requests.")
    p_dbg.add_argument("--seed", type=int, default=42, help="Base Philox RNG seed.")
    p_dbg.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")

    # rebuild
    p_reb = sub.add_parser(
        "rebuild",
        help="Authenticated PreparedWeightCatalog import and serving-profile rebuild plan.",
    )
    p_reb.add_argument("ingot", help="Signed ingot directory or packed .safetensors path.")
    p_reb.add_argument(
        "--trust-store",
        default=None,
        help="Path to publisher.json trust store for Ed25519 verification.",
    )
    p_reb.add_argument(
        "--allow-untrusted-dev",
        action="store_true",
        help="Allow structural-only dev fixtures without a trust store.",
    )
    p_reb.add_argument(
        "--max-active",
        type=int,
        default=None,
        help="Target deployment max_active_requests value.",
    )
    p_reb.add_argument(
        "--prefill-chunk-size",
        type=int,
        default=None,
        help="Target deployment prefill_chunk_size value.",
    )
    p_reb.add_argument(
        "--prefill-buckets",
        type=_parse_positive_int_csv,
        default=None,
        help="Target deployment prefill bucket ladder (comma-separated positive ints).",
    )
    p_reb.add_argument(
        "--decode-buckets",
        type=_parse_positive_int_csv,
        default=None,
        help="Target deployment decode batch ladder (comma-separated positive ints).",
    )
    p_reb.add_argument(
        "--kv-budget-override",
        type=_parse_non_negative_int,
        default=None,
        help="Target deployment KV budget override in bytes (non-negative int).",
    )
    p_reb.add_argument(
        "--skip-payload-hashes",
        action="store_true",
        help="Skip streaming payload SHA-256 verification during catalog inspection.",
    )
    p_reb.add_argument(
        "--compact",
        choices=COMPACT_MODES,
        default=DEFAULT_COMPACT_MODE.value,
        help=COMPACT_CLI_HELP,
    )
    p_reb.add_argument("--dry-run", action="store_true", help="Validate and plan without materializing weights.")
    p_reb.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")

    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    recipes: Sequence[Any] = (),
    device: DeviceProfile = M5_PRO_ROOFLINE_PROFILE,
) -> int:
    """Explicit entry point for ``smelt`` CLI (accepts caller-supplied ``recipes``)."""
    args_list = list(sys.argv[1:] if argv is None else argv)
    parser = _build_parser()
    parsed = parser.parse_args(args_list)

    if parsed.command == "rebuild":
        try:
            compact_mode = validate_compact_mode(parsed.compact)
            importer = PreparedWeightImporter.open(
                parsed.ingot,
                trust_store_path=parsed.trust_store,
                verify_payload_hashes=not parsed.skip_payload_hashes,
                allow_untrusted_dev=parsed.allow_untrusted_dev,
                reproduction_args=args_list,
            )
            plan = importer.plan_rebuild(
                target_max_active=parsed.max_active,
                target_prefill_chunk_size=parsed.prefill_chunk_size,
                target_prefill_buckets=parsed.prefill_buckets,
                target_decode_buckets=parsed.decode_buckets,
                target_kv_budget_override=parsed.kv_budget_override,
                compact=compact_mode.value,
                dry_run=parsed.dry_run,
                verify_weights=not parsed.skip_payload_hashes,
            )
        except Exception as exc:
            print(f"smelt rebuild: {exc}", file=sys.stderr)
            return 2
        if parsed.json:
            print(json.dumps(plan.to_dict(), indent=2, sort_keys=True))
        else:
            profile = plan.target_profile
            max_active = profile.get("max_active_requests", profile.get("max_active"))
            prefill = profile.get("prefill_chunk_size")
            print(
                f"Rebuild plan for {plan.source_ingot} -> deployment {plan.deployment_id} "
                f"rank {plan.rank_index} [core_id={plan.core_id_hex[:16]}...]"
            )
            print(
                f"  target: max_active={max_active}, prefill_chunk_size={prefill}, "
                f"compact={plan.compact}, dry_run={plan.dry_run}"
            )
            print(
                f"  reused weights: {plan.weight_count} allocations, "
                f"{_mib(plan.total_weight_bytes):.2f} MiB, "
                f"signature_verified={plan.signature_verified}, "
                f"payload_hashes_verified={plan.payload_hashes_verified}"
            )
            print(f"  reproduction_args: {' '.join(plan.reproduction_args)}")
        return 0

    try:
        recipe = _find_recipe(recipes, parsed.recipe)
    except KeyError as exc:
        print(f"smelt: {exc}", file=sys.stderr)
        return 2

    if parsed.command == "plan":
        compact_mode = validate_compact_mode(parsed.compact)
        hook = _resolve_recipe_hook(recipe)
        compact_supported = hook_accepts_compact(hook)
        effective_compact = (
            compact_mode.value if compact_supported else CompactMode.OFF.value
        )
        compact_note: str | None = None
        if not compact_supported and compact_mode != CompactMode.OFF:
            compact_note = (
                f"recipe {parsed.recipe!r} does not yet support --compact; "
                f"requested --compact {compact_mode.value} ignored (effective compact=off)"
            )
            print(f"smelt plan: warning: {compact_note}", file=sys.stderr)
        artifacts = _resolve_recipe_artifacts(
            recipe,
            arm_name=parsed.arm,
            device=device,
            context_limit=parsed.context_limit,
            max_active=parsed.max_active,
            snapshot_rows=parsed.snapshot_rows,
            reproduction_args=tuple(args_list),
            compact=effective_compact,
        )
        artifacts.contract.validate(artifacts.storage)
        if parsed.json:
            payload = {
                "recipe": parsed.recipe,
                "arm": parsed.arm,
                "compact": effective_compact,
                "compact_supported": compact_supported,
                "device": device.to_dict(),
                "storage_summary": artifacts.storage.summary().to_dict(),
                "inspection": dict(artifacts.inspection_summary),
                "program_count": len(artifacts.catalog),
                "programs": [
                    {
                        "name": p.name,
                        "kind": p.kind.value,
                        "batch_capacity": p.signature.batch_capacity,
                        "prefill_capacity": p.signature.prefill_capacity,
                        "allows_dual_frame_pipeline": p.signature.allows_dual_frame_pipeline,
                        "op_count": p.op_count,
                        "scratch_peak_bytes": p.scratch_plan.peak_bytes if p.scratch_plan else 0,
                    }
                    for p in artifacts.catalog.programs
                ],
                "kernel_dispatch_breakdown": artifacts.catalog.kernel_dispatch_breakdown(),
            }
            if compact_note is not None:
                payload["compact_requested"] = compact_mode.value
                payload["compact_note"] = compact_note
            print(json.dumps(payload, indent=2, sort_keys=True))
        else:
            print(
                _format_plan_text(
                    recipe_name=parsed.recipe,
                    arm_name=parsed.arm,
                    artifacts=artifacts,
                    device=device,
                    compact=effective_compact,
                    compact_note=compact_note,
                )
            )
        return 0

    if parsed.command == "export":
        compact_mode = validate_compact_mode(parsed.compact)
        try:
            signing_key_hex, deferred_encrypted_key = _resolve_signing_args(
                parsed.signing_key,
                parsed.passphrase_file,
            )
            deferred_cli_bin = (
                _require_superalloy_cli() if deferred_encrypted_key is not None else None
            )
        except (ValueError, FileNotFoundError, RuntimeError) as exc:
            print(f"smelt export: {exc}", file=sys.stderr)
            return 2

        raw_out = Path(parsed.output)
        out_format = IngotOutputFormat(parsed.format)
        print_export_banner(
            detail_line_1=(
                f"Exporting {parsed.recipe} · arm={parsed.arm} · "
                f"format={out_format.value} · compact={compact_mode.value}"
            ),
            detail_line_2=f"Target: {device.name} -> {raw_out}",
        )
        pre_existing_outputs: set[Path] = set()
        pre_existing_dir_entries: set[Path] = set()
        if deferred_encrypted_key is not None:
            candidate_paths = {raw_out}
            if out_format == IngotOutputFormat.PACKED and raw_out.suffix != ".safetensors":
                candidate_paths.add(raw_out.with_suffix(".safetensors"))
            pre_existing_outputs = {p.resolve() for p in candidate_paths if p.exists()}
            if raw_out.is_dir():
                pre_existing_dir_entries = {p.resolve() for p in raw_out.rglob("*")}

        exporter = RuntimeCoreExporter(
            device=device,
            poison_guard_bytes=parsed.poison_guard_bytes,
        )

        def _build_fn(loader: Any, dev: DeviceProfile) -> PreparedBuildArtifacts:
            return _resolve_recipe_artifacts(
                recipe,
                arm_name=parsed.arm,
                device=dev,
                context_limit=parsed.context_limit,
                max_active=parsed.max_active,
                checkpoint_path=parsed.checkpoint,
                reproduction_args=tuple(args_list),
                compact=compact_mode.value,
            )

        result = exporter.export(
            recipe_name=parsed.recipe,
            arm_name=parsed.arm,
            build_fn=_build_fn,
            output_path=parsed.output,
            output_format=out_format,
            checkpoint_path=parsed.checkpoint,
            signing_key_hex=signing_key_hex,
            publisher_id=parsed.publisher_id,
            compact=compact_mode.value,
        )
        if deferred_encrypted_key is not None:
            try:
                _sign_with_superalloy_cli(
                    result.output_path,
                    deferred_encrypted_key,
                    cli_bin=deferred_cli_bin,
                    publisher_id=parsed.publisher_id,
                    passphrase_file=parsed.passphrase_file,
                )
            except RuntimeError as exc:
                out_p = Path(result.output_path)
                if out_p.resolve() not in pre_existing_outputs:
                    if out_p.is_dir():
                        shutil.rmtree(out_p, ignore_errors=True)
                    elif out_p.exists():
                        out_p.unlink(missing_ok=True)
                elif out_p.is_dir():
                    # Existing directory: remove only files/subdirs newly created by this export.
                    for created in sorted(out_p.rglob("*"), key=lambda p: len(p.parts), reverse=True):
                        if created.resolve() in pre_existing_dir_entries:
                            continue
                        if created.is_dir():
                            try:
                                created.rmdir()
                            except OSError:
                                pass
                        else:
                            created.unlink(missing_ok=True)
                print(f"smelt export: {exc}", file=sys.stderr)
                return 2
        if parsed.json:
            print(json.dumps(result.to_dict(), indent=2, sort_keys=True))
        else:
            compact_val = getattr(result, "compact", compact_mode.value)
            print(
                f"Exported {parsed.recipe} ({parsed.arm}, compact={compact_val}) "
                f"-> {result.output_path} "
                f"[{result.output_format.value}, {result.program_count} programs, "
                f"scratch={_mib(result.scratch_peak_bytes):.2f} MiB, "
                f"contract_sha256={result.contract_sha256[:16]}...]"
            )
        return 0

    if parsed.command == "debug-serve":
        if not parsed.direct:
            print(
                "smelt debug-serve: pass --direct (and optional --eager) for diagnostic Python replay.",
                file=sys.stderr,
            )
            return 2
        artifacts = _resolve_recipe_artifacts(
            recipe,
            arm_name=parsed.arm,
            device=device,
            reproduction_args=tuple(args_list),
        )
        runner = DirectRunner(
            contract=artifacts.contract,
            storage=artifacts.storage,
            catalog=artifacts.catalog,
            eager=parsed.eager,
            poison_scratch=parsed.poison_scratch,
        )
        requests: list[DirectRequest] = []
        for idx in range(parsed.batch_size):
            prompt = tuple((100 + idx * 7 + t) % artifacts.contract.vocab.vocabulary for t in range(parsed.prompt_tokens))
            req = DirectRequest(
                request_id=f"diag-{idx}",
                prompt_tokens=prompt,
                max_new_tokens=parsed.decode_steps,
                seed=parsed.seed + idx,
                temperature=artifacts.contract.sampling_defaults.temperature,
            )
            runner.admit(req)
            requests.append(req)
        steps = runner.run_until_complete()
        payload = {
            "mode": "direct-eager" if parsed.eager else "direct",
            "recipe": parsed.recipe,
            "arm": parsed.arm,
            "steps_executed": len(steps),
            "all_null_rows_intact": all(s.null_row_intact for s in steps),
            "all_inactive_lanes_intact": all(s.inactive_lanes_intact for s in steps),
            "requests": {r.request_id: r.emitted_tokens for r in requests},
            "steps": [s.to_dict() for s in steps],
        }
        if parsed.json:
            print(json.dumps(payload, indent=2, sort_keys=True))
        else:
            print(
                f"debug-serve ({payload['mode']}): {len(steps)} steps, "
                f"null_row_intact={payload['all_null_rows_intact']}, "
                f"inactive_lanes_intact={payload['all_inactive_lanes_intact']}"
            )
            for req in requests:
                print(f"  {req.request_id}: emitted={req.emitted_tokens}")
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
