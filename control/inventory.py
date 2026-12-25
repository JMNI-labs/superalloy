"""Inventory and operator desired-state management for superalloy-ctl."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import re
import socket
import tomllib

DEFAULT_INVENTORY = Path.home() / ".config" / "superalloy" / "inventory.toml"
FALLBACK_INVENTORY = Path(__file__).resolve().parent / "config" / "inventory.example.toml"


def _expand(raw: str | Path) -> Path:
    return Path(str(raw)).expanduser()


def parse_kv_limit(raw: str) -> str:
    """Normalize a KV cache limit value (e.g. 'memory', 'context', 'concurrency', '256k', '1m', '524288')."""
    s = raw.strip().lower()
    if s in {"memory", "context", "concurrency"}:
        return s
    m = re.fullmatch(r"(\d+)([km])?", s)
    if not m:
        raise ValueError(
            f"invalid --kv limit {raw!r}; expected memory|context|concurrency or a token count like 256k, 512k, 1m"
        )
    val = int(m.group(1))
    unit = m.group(2)
    if unit == "k":
        val *= 1024
    elif unit == "m":
        val *= 1024 * 1024
    if val <= 0:
        raise ValueError(f"--kv limit must be positive, got {raw!r}")
    return str(val)


def fmt_kv_short(val: int | str | None) -> str:
    if val is None:
        return "-"
    if isinstance(val, str):
        if not val.isdigit():
            return val
        val = int(val)
    if val >= 1024 * 1024 and val % (1024 * 1024) == 0:
        return f"{val // (1024 * 1024)}M"
    if val >= 1024:
        return f"{val // 1024}K"
    return str(val)


@dataclass(frozen=True)
class HostConfig:
    name: str
    bind_host: str
    default_port: int
    superalloy_binary: Path
    log_dir: Path
    state_dir: Path
    lan: str = ""
    tailnet: str = ""
    default_memory_limit: str = "-8G"
    boot_timeout_s: int = 180
    allow_concurrent_models: bool = False


@dataclass(frozen=True)
class ModelEntry:
    name: str
    display: str
    port: int
    desired_default: bool
    ingot: Path
    signed_ingot: Path | None = None
    trust_file: Path | None = None
    served_model_name: str | None = None
    memory_limit: str | None = None
    kv_cache_limit: str = "memory"
    mtp_draft_tokens: int | None = None
    core_parameters: dict[str, float] = field(default_factory=dict)
    hf_repo: str = ""
    extra_args: tuple[str, ...] = ()
    superalloy_binary: Path | None = None

    def resolve_ingot(self) -> tuple[Path, str]:
        """Return (ingot_path, mode) preferring signed_ingot when present on disk."""
        if self.signed_ingot is not None and _ingot_present(self.signed_ingot):
            return self.signed_ingot, "signed"
        if _ingot_present(self.ingot):
            return self.ingot, "local"
        return self.ingot, "missing"

    def resolve_trust_file(self, ingot_path: Path) -> Path | None:
        if self.trust_file is not None and self.trust_file.is_file():
            return self.trust_file
        if ingot_path.is_dir():
            cand = ingot_path / "publisher.json"
            if cand.is_file():
                return cand
        else:
            cand = ingot_path.parent / "publisher.json"
            if cand.is_file():
                return cand
        return None

    def availability(self) -> str:
        has_signed = self.signed_ingot is not None and _ingot_present(self.signed_ingot)
        has_local = _ingot_present(self.ingot)
        if has_signed and has_local:
            return "signed+local"
        if has_signed:
            return "signed"
        if has_local:
            return "ready"
        return "MISSING"


def _ingot_present(path: Path) -> bool:
    if path.is_dir():
        return (path / "model.safetensors").is_file()
    return path.is_file()


@dataclass
class Inventory:
    path: Path
    host: HostConfig
    models: list[ModelEntry] = field(default_factory=list)

    def by_name(self, name: str) -> ModelEntry:
        for m in self.models:
            if m.name == name:
                return m
        known = ", ".join(m.name for m in self.models)
        raise KeyError(f"unknown model {name!r} (known: {known})")

    def desired_file(self) -> Path:
        return self.host.state_dir / "desired.json"

    def _load_state_dict(self) -> dict:
        p = self.desired_file()
        if not p.is_file():
            return {}
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def _save_state_dict(self, data: dict) -> None:
        self.host.state_dir.mkdir(parents=True, exist_ok=True)
        self.desired_file().write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")

    def load_desired_override(self) -> dict[str, bool] | None:
        raw = self._load_state_dict().get("desired")
        if isinstance(raw, dict):
            return {str(k): bool(v) for k, v in raw.items()}
        return None

    def desired_map(self) -> dict[str, tuple[bool, str]]:
        override = self.load_desired_override()
        out: dict[str, tuple[bool, str]] = {}
        for m in self.models:
            if override is not None and m.name in override:
                out[m.name] = (override[m.name], "override")
            else:
                out[m.name] = (m.desired_default, "inventory")
        return out

    def desired_models(self) -> list[ModelEntry]:
        dm = self.desired_map()
        return [m for m in self.models if dm[m.name][0]]

    def set_desired(self, name: str, enabled: bool) -> None:
        self.by_name(name)
        data = self._load_state_dict()
        desired = {m.name: False for m in self.models}
        if not self.host.allow_concurrent_models:
            # Single-active-model host (e.g. 64 GB M5 Pro / 96 GB M5 Ultra):
            # enabling one model clears intent on all others.
            desired[name] = bool(enabled)
        else:
            existing = self.desired_map()
            for m in self.models:
                desired[m.name] = existing[m.name][0]
            desired[name] = bool(enabled)
        data["desired"] = desired
        self._save_state_dict(data)

    def kv_overrides(self) -> dict[str, str]:
        raw = self._load_state_dict().get("kv_overrides")
        if not isinstance(raw, dict):
            return {}
        return {str(k): str(v) for k, v in raw.items() if str(v).strip()}

    def get_kv_override(self, name: str) -> str | None:
        return self.kv_overrides().get(name)

    def set_kv_override(self, name: str, kv_limit: str | None) -> None:
        self.by_name(name)
        data = self._load_state_dict()
        ov = self.kv_overrides()
        if kv_limit is None:
            ov.pop(name, None)
        else:
            ov[name] = parse_kv_limit(kv_limit)
        data["kv_overrides"] = ov
        self._save_state_dict(data)

    def core_param_overrides(self) -> dict[str, dict[str, float]]:
        raw = self._load_state_dict().get("core_parameter_overrides")
        if not isinstance(raw, dict):
            return {}
        out: dict[str, dict[str, float]] = {}
        for mname, params in raw.items():
            if isinstance(params, dict):
                cleaned: dict[str, float] = {}
                for k, v in params.items():
                    try:
                        cleaned[str(k)] = float(v)
                    except (TypeError, ValueError):
                        pass
                if cleaned:
                    out[str(mname)] = cleaned
        return out

    def get_core_param_overrides(self, name: str) -> dict[str, float]:
        return dict(self.core_param_overrides().get(name, {}))

    def set_core_param_override(self, name: str, key: str, value: float | None) -> None:
        self.by_name(name)
        data = self._load_state_dict()
        all_ov = self.core_param_overrides()
        entry = all_ov.get(name, {})
        if value is None:
            entry.pop(key, None)
        else:
            entry[key] = float(value)
        if entry:
            all_ov[name] = entry
        else:
            all_ov.pop(name, None)
        data["core_parameter_overrides"] = all_ov
        self._save_state_dict(data)

    def effective_core_parameters(
        self, model: ModelEntry, cli_overrides: dict[str, float] | None = None
    ) -> dict[str, float]:
        merged = dict(model.core_parameters)
        merged.update(self.get_core_param_overrides(model.name))
        if cli_overrides:
            merged.update(cli_overrides)
        return merged


def load_inventory(path: Path | None = None) -> Inventory:
    inv_path = _expand(path) if path is not None else DEFAULT_INVENTORY
    if not inv_path.is_file():
        raise FileNotFoundError(
            f"superalloy-ctl inventory not found at {inv_path}. "
            f"Copy {FALLBACK_INVENTORY} to {inv_path} or pass --inventory <path>."
        )
    raw = tomllib.loads(inv_path.read_text(encoding="utf-8"))
    h = raw.get("host", {})
    default_port = int(h.get("default_port", 8000))
    state_dir = _expand(h.get("state_dir", "~/.config/superalloy/control"))
    log_dir = _expand(h.get("log_dir", "~/.config/superalloy/logs"))
    host = HostConfig(
        name=str(h.get("name", socket.gethostname().split(".")[0])),
        bind_host=str(h.get("bind_host", "127.0.0.1")),
        default_port=default_port,
        superalloy_binary=_expand(h.get("superalloy_binary", "~/.local/bin/superalloy")),
        log_dir=log_dir,
        state_dir=state_dir,
        lan=str(h.get("lan", "")),
        tailnet=str(h.get("tailnet", "")),
        default_memory_limit=str(h.get("default_memory_limit", "-8G")),
        boot_timeout_s=int(h.get("boot_timeout_s", 180)),
        allow_concurrent_models=bool(h.get("allow_concurrent_models", False)),
    )
    models: list[ModelEntry] = []
    seen: set[str] = set()
    for item in raw.get("models", []):
        name = str(item["name"]).strip()
        if not name or name in seen:
            raise ValueError(f"duplicate or empty model name {name!r} in {inv_path}")
        seen.add(name)
        cp_raw = item.get("core_parameters", {})
        core_params = {str(k): float(v) for k, v in cp_raw.items()} if isinstance(cp_raw, dict) else {}
        if "steering_scale" in item and item["steering_scale"] is not None:
            core_params.setdefault("steering_scale", float(item["steering_scale"]))
        models.append(
            ModelEntry(
                name=name,
                display=str(item.get("display", name)),
                port=int(item.get("port", default_port)),
                desired_default=bool(item.get("desired", False)),
                ingot=_expand(item["ingot"]),
                signed_ingot=_expand(item["signed_ingot"]) if item.get("signed_ingot") else None,
                trust_file=_expand(item["trust_file"]) if item.get("trust_file") else None,
                served_model_name=str(item["served_model_name"]) if item.get("served_model_name") else name,
                memory_limit=str(item["memory_limit"]) if item.get("memory_limit") else None,
                kv_cache_limit=str(item.get("kv_cache_limit", "memory")),
                mtp_draft_tokens=(
                    int(item["mtp_draft_tokens"]) if item.get("mtp_draft_tokens") is not None else None
                ),
                core_parameters=core_params,
                hf_repo=str(item.get("hf_repo", "")),
                extra_args=tuple(str(x) for x in item.get("extra_args", [])),
                superalloy_binary=(
                    _expand(item["superalloy_binary"]) if item.get("superalloy_binary") else None
                ),
            )
        )
    return Inventory(path=inv_path, host=host, models=models)


def _toml_quote(s: str) -> str:
    return json.dumps(s)


def append_model(
    inv_path: Path,
    *,
    name: str,
    display: str,
    ingot: str,
    signed_ingot: str | None = None,
    port: int = 8000,
    memory_limit: str | None = None,
    kv_cache_limit: str = "memory",
    mtp_draft_tokens: int | None = None,
    steering_scale: float | None = None,
    hf_repo: str = "",
    extra_args: list[str] | None = None,
) -> None:
    inv = load_inventory(inv_path)
    if any(m.name == name for m in inv.models):
        raise ValueError(f"model {name!r} already exists in {inv_path}")
    lines = [
        "",
        "[[models]]",
        f"name = {_toml_quote(name)}",
        f"display = {_toml_quote(display)}",
        f"port = {int(port)}",
        "desired = false",
        f"ingot = {_toml_quote(ingot)}",
    ]
    if signed_ingot:
        lines.append(f"signed_ingot = {_toml_quote(signed_ingot)}")
    if memory_limit:
        lines.append(f"memory_limit = {_toml_quote(memory_limit)}")
    if kv_cache_limit != "memory":
        lines.append(f"kv_cache_limit = {_toml_quote(kv_cache_limit)}")
    if mtp_draft_tokens is not None:
        lines.append(f"mtp_draft_tokens = {int(mtp_draft_tokens)}")
    if steering_scale is not None:
        lines.append(f"steering_scale = {float(steering_scale)}")
    if hf_repo:
        lines.append(f"hf_repo = {_toml_quote(hf_repo)}")
    if extra_args:
        arr = ", ".join(_toml_quote(a) for a in extra_args)
        lines.append(f"extra_args = [{arr}]")
    with inv_path.open("a", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
