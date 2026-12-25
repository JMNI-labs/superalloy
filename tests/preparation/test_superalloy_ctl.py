"""Unit tests for superalloy-ctl (inventory, argv parsing, UMA telemetry, and command builder)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import pytest

CONTROL_DIR = Path(__file__).resolve().parents[2] / "control"
if str(CONTROL_DIR) not in sys.path:
    sys.path.insert(0, str(CONTROL_DIR))

import inventory as ctl_inv  # noqa: E402
import runtime as ctl_rt  # noqa: E402


def _write_inventory(tmp_path: Path) -> Path:
    bin_path = tmp_path / "superalloy"
    bin_path.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    bin_path.chmod(0o755)
    ingot_dir = tmp_path / "ingots" / "muse-glimmer-30b-int4-dflash2"
    ingot_dir.mkdir(parents=True)
    (ingot_dir / "model.safetensors").write_bytes(b"\x00" * 16)
    (ingot_dir / "publisher.json").write_text("{}", encoding="utf-8")

    inv_path = tmp_path / "inventory.toml"
    inv_path.write_text(
        f"""
[host]
name = "test-m5u"
bind_host = "127.0.0.1"
default_port = 8000
superalloy_binary = "{bin_path}"
log_dir = "{tmp_path / 'logs'}"
state_dir = "{tmp_path / 'state'}"
default_memory_limit = "-12G"
allow_concurrent_models = false

[[models]]
name = "muse-glimmer-30b"
display = "Muse Glimmer 1.5 30B INT4 + DFlash2"
port = 8000
desired = true
ingot = "{ingot_dir}"
memory_limit = "-12G"
kv_cache_limit = "memory"
steering_scale = 1.0
extra_args = ["--min-cached-tokens-per-active", "64"]
""",
        encoding="utf-8",
    )
    return inv_path


def test_inventory_desired_kv_and_core_param_overrides(tmp_path: Path) -> None:
    inv_path = _write_inventory(tmp_path)
    inv = ctl_inv.load_inventory(inv_path)
    assert inv.host.name == "test-m5u"
    m = inv.by_name("muse-glimmer-30b")
    assert m.availability() == "ready"
    assert inv.effective_core_parameters(m) == {"steering_scale": 1.0}

    inv.set_kv_override(m.name, "512k")
    assert inv.get_kv_override(m.name) == str(512 * 1024)

    inv.set_core_param_override(m.name, "steering_scale", 0.0)
    assert inv.effective_core_parameters(m) == {"steering_scale": 0.0}

    cmd, mode = ctl_rt.build_run_command(
        inv,
        m,
        core_param_overrides={"steering_scale": 1.15},
        draft_tokens_override=0,
    )
    assert mode == "local"
    assert "--trust-file" in cmd
    assert "--memory-limit" in cmd and "-12G" in cmd
    assert "--kv-cache-limit" in cmd and str(512 * 1024) in cmd
    assert "--core-parameter" in cmd and "steering_scale=1.15" in cmd
    assert "--mtp-draft-tokens" in cmd and "0" in cmd


def test_parse_superalloy_argv_swap_and_etime(tmp_path: Path) -> None:
    inv_path = _write_inventory(tmp_path)
    inv = ctl_inv.load_inventory(inv_path)
    m = inv.by_name("muse-glimmer-30b")
    cmd, _ = ctl_rt.build_run_command(inv, m, core_param_overrides={"steering_scale": 1.0})
    port, ingot_arg, served, matched, mode, cp, draft = ctl_rt.parse_superalloy_argv(cmd, inv)
    assert port == 8000
    assert ingot_arg == str(m.ingot)
    assert served == "muse-glimmer-30b"
    assert matched == "muse-glimmer-30b"
    assert mode == "local"
    assert cp == {"steering_scale": 1.0}
    assert draft is None

    used, total = ctl_rt.parse_swap_usage("total = 2048.00M  used = 128.50M  free = 1919.50M  (encrypted)")
    assert used == pytest.approx(128.5)
    assert total == pytest.approx(2048.0)

    assert ctl_rt.parse_ps_etime("02:14") == 134.0
    assert ctl_rt.parse_ps_etime("01:02:14") == 3734.0
    assert ctl_rt.parse_ps_etime("2-01:00:00") == 176400.0


def test_append_model_and_kv_validation(tmp_path: Path) -> None:
    inv_path = _write_inventory(tmp_path)
    ctl_inv.append_model(
        inv_path,
        name="gemma4-26b",
        display="Gemma 4 26B-A4B",
        ingot=str(tmp_path / "ingots" / "gemma4-26b"),
        memory_limit="-10G",
        kv_cache_limit="262144",
    )
    inv = ctl_inv.load_inventory(inv_path)
    g = inv.by_name("gemma4-26b")
    assert g.availability() == "MISSING"
    assert g.memory_limit == "-10G"
    assert ctl_inv.parse_kv_limit("1m") == str(1024 * 1024)
    assert ctl_inv.parse_kv_limit("memory") == "memory"
    with pytest.raises(ValueError):
        ctl_inv.parse_kv_limit("bogus")


def test_cli_entrypoint_loads() -> None:
    import importlib.machinery

    loader = importlib.machinery.SourceFileLoader("superalloy_ctl_main", str(CONTROL_DIR / "superalloy-ctl"))
    spec = importlib.util.spec_from_loader("superalloy_ctl_main", loader)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    parser = mod.build_parser()
    args = parser.parse_args(["switch", "muse-glimmer-30b", "--yes", "--kv", "512k", "--steering-scale", "1.0"])
    assert args.cmd == "switch"
    assert args.name == "muse-glimmer-30b"
    assert args.yes is True
    assert args.kv == "512k"
    assert args.steering_scale == 1.0
