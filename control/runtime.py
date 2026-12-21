"""Apple Silicon native process, UMA/GPU telemetry, and lifecycle runtime for superalloy-ctl."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
import resource
import shlex
import signal
import subprocess
import time
import urllib.error
import urllib.request

from inventory import Inventory, ModelEntry


@dataclass(frozen=True)
class AppleGpuStats:
    chip: str
    gpu_cores: int | None
    ram_total_gib: float
    uma_in_use_gib: float | None
    swap_used_mib: float
    swap_total_mib: float
    gpu_util_pct: int | None


@dataclass(frozen=True)
class LiveProcess:
    pid: int
    cmdline: list[str]
    port: int
    ingot_arg: str | None
    served_name: str | None
    matched_model: str | None
    mode: str
    uptime_s: float
    core_parameters: dict[str, float] = field(default_factory=dict)
    draft_tokens: int | None = None


@dataclass(frozen=True)
class EndpointProbe:
    health_code: int | None
    model_id: str | None = None
    max_model_len: int | None = None
    modalities: tuple[str, ...] = ()
    inflight: int | None = None


def _run_text(cmd: list[str], timeout: float = 2.0) -> str:
    try:
        return subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL, timeout=timeout).strip()
    except Exception:
        return ""


def parse_swap_usage(raw: str) -> tuple[float, float]:
    """Parse macOS `sysctl -n vm.swapusage` output into (used_mib, total_mib)."""
    def _extract(label: str) -> float:
        m = re.search(rf"{label}\s*=\s*([0-9.]+)\s*([KMGTP]?)", raw, re.IGNORECASE)
        if not m:
            return 0.0
        val = float(m.group(1))
        unit = m.group(2).upper()
        if unit == "G":
            return val * 1024.0
        if unit == "K":
            return val / 1024.0
        if unit == "T":
            return val * 1024.0 * 1024.0
        return val

    return _extract("used"), _extract("total")


def apple_gpu_stats() -> AppleGpuStats:
    chip = _run_text(["sysctl", "-n", "machdep.cpu.brand_string"]) or "Apple Silicon"
    mem_raw = _run_text(["sysctl", "-n", "hw.memsize"])
    ram_total_gib = int(mem_raw) / (1024.0 ** 3) if mem_raw.isdigit() else 0.0
    swap_used_mib, swap_total_mib = parse_swap_usage(_run_text(["sysctl", "-n", "vm.swapusage"]))

    gpu_cores: int | None = None
    gpu_util_pct: int | None = None
    uma_in_use_gib: float | None = None
    ioreg_out = _run_text(["ioreg", "-rc", "AGXAccelerator", "-d", "1"], timeout=2.0)
    if ioreg_out:
        m_cores = re.search(r'"gpu-core-count"\s*=\s*(\d+)', ioreg_out)
        if m_cores:
            gpu_cores = int(m_cores.group(1))
        m_util = re.search(r'"Device Utilization %"\s*=\s*(\d+)', ioreg_out)
        if m_util:
            gpu_util_pct = int(m_util.group(1))
        m_mem = re.search(r'"In use system memory"\s*=\s*(\d+)', ioreg_out)
        if m_mem:
            uma_in_use_gib = int(m_mem.group(1)) / (1024.0 ** 3)

    return AppleGpuStats(
        chip=chip,
        gpu_cores=gpu_cores,
        ram_total_gib=ram_total_gib,
        uma_in_use_gib=uma_in_use_gib,
        swap_used_mib=swap_used_mib,
        swap_total_mib=swap_total_mib,
        gpu_util_pct=gpu_util_pct,
    )


def parse_ps_etime(raw: str) -> float:
    """Parse macOS `ps -o etime=` strings like `02:14`, `01:02:14`, or `3-01:02:14`."""
    s = raw.strip()
    if not s:
        return 0.0
    days = 0
    if "-" in s:
        d_part, s = s.split("-", 1)
        days = int(d_part)
    parts = [int(p) for p in s.split(":")]
    if len(parts) == 2:
        hours, mins, secs = 0, parts[0], parts[1]
    elif len(parts) == 3:
        hours, mins, secs = parts
    else:
        return 0.0
    return float(days * 86400 + hours * 3600 + mins * 60 + secs)


def fmt_uptime(seconds: float | None) -> str:
    if seconds is None:
        return "-"
    s = int(max(0.0, seconds))
    if s < 60:
        return f"{s}s"
    if s < 3600:
        return f"{s // 60}m{s % 60:02d}s"
    if s < 86400:
        return f"{s // 3600}h{(s % 3600) // 60:02d}m"
    return f"{s // 86400}d{(s % 86400) // 3600:02d}h"


def parse_superalloy_argv(argv: list[str], inv: Inventory) -> tuple[int, str | None, str | None, str | None, str, dict[str, float], int | None]:
    """Parse a `superalloy run ...` argv into (port, ingot_arg, served_name, matched_model, mode, core_params, draft_tokens)."""
    port = inv.host.default_port
    ingot_arg: str | None = None
    served_name: str | None = None
    core_params: dict[str, float] = {}
    draft_tokens: int | None = None

    # Find subcommand `run`
    try:
        run_idx = argv.index("run")
    except ValueError:
        return port, None, None, None, "unknown", core_params, draft_tokens

    flags_with_value = {
        "--host",
        "--port",
        "--trust-file",
        "--served-model-name",
        "--memory-limit",
        "--kv-cache-limit",
        "--max-concurrency",
        "--mtp-draft-tokens",
        "--mtp-adaptive-verification-alpha",
        "--min-cached-tokens-per-active",
        "--prefix-cache-memory",
        "--prefix-cache-disk",
        "--prefix-cache-disk-limit",
        "--prefix-cache-max-age",
        "--prefix-cache-pool",
        "--api-key-file",
        "--config",
        "--core-parameter",
    }

    i = run_idx + 1
    while i < len(argv):
        tok = argv[i]
        if tok == "--port" and i + 1 < len(argv):
            try:
                port = int(argv[i + 1])
            except ValueError:
                pass
            i += 2
            continue
        if tok == "--served-model-name" and i + 1 < len(argv):
            served_name = argv[i + 1]
            i += 2
            continue
        if tok == "--mtp-draft-tokens" and i + 1 < len(argv):
            try:
                draft_tokens = int(argv[i + 1])
            except ValueError:
                pass
            i += 2
            continue
        if tok == "--core-parameter" and i + 1 < len(argv):
            if "=" in argv[i + 1]:
                k, v = argv[i + 1].split("=", 1)
                try:
                    core_params[k.strip()] = float(v.strip())
                except ValueError:
                    pass
            i += 2
            continue
        if tok in flags_with_value:
            i += 2
            continue
        if tok.startswith("--"):
            if "=" in tok:
                k, v = tok.split("=", 1)
                if k == "--port":
                    try:
                        port = int(v)
                    except ValueError:
                        pass
                elif k == "--served-model-name":
                    served_name = v
                elif k == "--mtp-draft-tokens":
                    try:
                        draft_tokens = int(v)
                    except ValueError:
                        pass
                elif k == "--core-parameter" and "=" in v:
                    ck, cv = v.split("=", 1)
                    try:
                        core_params[ck.strip()] = float(cv.strip())
                    except ValueError:
                        pass
            i += 1
            continue
        if ingot_arg is None:
            ingot_arg = tok
        i += 1

    matched_model: str | None = None
    mode = "local"
    if served_name:
        for m in inv.models:
            if m.name == served_name or m.served_model_name == served_name:
                matched_model = m.name
                if ingot_arg and m.signed_ingot is not None:
                    try:
                        if str(Path(ingot_arg).expanduser().resolve()).startswith(
                            str(m.signed_ingot.resolve())
                        ):
                            mode = "signed"
                    except OSError:
                        pass
                break
    if matched_model is None and ingot_arg:
        try:
            resolved = str(Path(ingot_arg).expanduser().resolve())
        except OSError:
            resolved = ingot_arg
        for m in inv.models:
            if m.signed_ingot is not None and resolved.startswith(str(m.signed_ingot.resolve())):
                matched_model = m.name
                mode = "signed"
                break
            if resolved.startswith(str(m.ingot.resolve())):
                matched_model = m.name
                mode = "local"
                break

    return port, ingot_arg, served_name, matched_model, mode, core_params, draft_tokens


def find_live_superalloy_procs(inv: Inventory) -> list[LiveProcess]:
    """Discover every live `superalloy run` process on macOS via `ps`."""
    raw = _run_text(["ps", "-axo", "pid=,etime=,command="], timeout=3.0)
    if not raw:
        return []
    procs: list[LiveProcess] = []
    for line in raw.splitlines():
        parts = line.strip().split(None, 2)
        if len(parts) < 3:
            continue
        try:
            pid = int(parts[0])
        except ValueError:
            continue
        if pid == os.getpid():
            continue
        uptime_s = parse_ps_etime(parts[1])
        cmd_str = parts[2]
        try:
            argv = shlex.split(cmd_str)
        except ValueError:
            argv = cmd_str.split()
        if len(argv) < 2:
            continue
        exe = Path(argv[0]).name
        if exe != "superalloy" or "run" not in argv[1:3]:
            continue
        port, ingot_arg, served_name, matched, mode, core_params, draft_tokens = parse_superalloy_argv(
            argv, inv
        )
        procs.append(
            LiveProcess(
                pid=pid,
                cmdline=argv,
                port=port,
                ingot_arg=ingot_arg,
                served_name=served_name,
                matched_model=matched,
                mode=mode,
                uptime_s=uptime_s,
                core_parameters=core_params,
                draft_tokens=draft_tokens,
            )
        )
    return procs


def _http_get(host: str, port: int, path: str, timeout: float = 2.0) -> tuple[int | None, bytes]:
    probe_host = "127.0.0.1" if host in ("0.0.0.0", "::", "") else host
    url = f"http://{probe_host}:{port}{path}"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return int(resp.status), resp.read()
    except urllib.error.HTTPError as exc:
        return int(exc.code), b""
    except OSError:
        return None, b""


def probe_endpoint(host: str, port: int, timeout: float = 2.0) -> EndpointProbe:
    h_code, _ = _http_get(host, port, "/health", timeout=timeout)
    if h_code != 200:
        return EndpointProbe(health_code=h_code)
    m_code, m_body = _http_get(host, port, "/v1/models", timeout=timeout)
    model_id: str | None = None
    max_model_len: int | None = None
    modalities: tuple[str, ...] = ()
    if m_code == 200 and m_body:
        try:
            payload = json.loads(m_body.decode("utf-8"))
            data = payload.get("data") or []
            if data and isinstance(data[0], dict):
                entry = data[0]
                model_id = str(entry.get("id")) if entry.get("id") else None
                if entry.get("max_model_len") is not None:
                    max_model_len = int(entry["max_model_len"])
                mods = entry.get("modalities")
                if isinstance(mods, list):
                    modalities = tuple(str(x) for x in mods)
        except Exception:
            pass
    inflight: int | None = None
    met_code, met_body = _http_get(host, port, "/metrics", timeout=min(timeout, 1.0))
    if met_code == 200 and met_body:
        m_inf = re.search(
            r"^superalloy_requests_running\s+([0-9.]+)",
            met_body.decode("utf-8", errors="ignore"),
            re.MULTILINE,
        )
        if m_inf:
            inflight = int(float(m_inf.group(1)))
    return EndpointProbe(
        health_code=h_code,
        model_id=model_id,
        max_model_len=max_model_len,
        modalities=modalities,
        inflight=inflight,
    )


def build_run_command(
    inv: Inventory,
    model: ModelEntry,
    *,
    kv_override: str | None = None,
    core_param_overrides: dict[str, float] | None = None,
    draft_tokens_override: int | None = None,
) -> tuple[list[str], str]:
    ingot_path, mode = model.resolve_ingot()
    if mode == "missing":
        raise FileNotFoundError(f"ingot for {model.name!r} not found at {ingot_path}")
    binary = model.superalloy_binary or inv.host.superalloy_binary
    if not binary.is_file():
        raise FileNotFoundError(f"superalloy binary not found at {binary}")

    cmd: list[str] = [str(binary), "run", str(ingot_path)]
    trust_file = model.resolve_trust_file(ingot_path)
    if trust_file is not None:
        cmd.extend(["--trust-file", str(trust_file)])
    cmd.extend(["--host", inv.host.bind_host, "--port", str(model.port)])
    if model.served_model_name:
        cmd.extend(["--served-model-name", model.served_model_name])

    mem_limit = model.memory_limit or inv.host.default_memory_limit
    if mem_limit:
        cmd.extend(["--memory-limit", mem_limit])

    effective_kv = kv_override or inv.get_kv_override(model.name) or model.kv_cache_limit
    if effective_kv:
        cmd.extend(["--kv-cache-limit", effective_kv])

    effective_draft = (
        draft_tokens_override if draft_tokens_override is not None else model.mtp_draft_tokens
    )
    if effective_draft is not None:
        cmd.extend(["--mtp-draft-tokens", str(effective_draft)])

    eff_params = inv.effective_core_parameters(model, core_param_overrides)
    for k in sorted(eff_params):
        cmd.extend(["--core-parameter", f"{k}={eff_params[k]}"])

    cmd.extend(model.extra_args)
    return cmd, mode


def stop_superalloy(inv: Inventory, *, target_model: str | None = None, wait_s: float = 15.0) -> list[int]:
    live = find_live_superalloy_procs(inv)
    victims = [p for p in live if target_model is None or p.matched_model == target_model]
    if not victims:
        return []
    pids = [p.pid for p in victims]
    for pid in pids:
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    deadline = time.monotonic() + wait_s
    remaining = set(pids)
    while remaining and time.monotonic() < deadline:
        for pid in list(remaining):
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                remaining.discard(pid)
        if remaining:
            time.sleep(0.15)
    for pid in list(remaining):
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    if remaining:
        time.sleep(0.25)
    return pids


def _raise_nofile() -> None:
    try:
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        target = min(10240, hard if hard != resource.RLIM_INFINITY else 10240)
        if soft < target:
            resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))
    except Exception:
        pass


def log_path_for(inv: Inventory, model_name: str) -> Path:
    inv.host.log_dir.mkdir(parents=True, exist_ok=True)
    return inv.host.log_dir / f"{model_name}.log"


def start_model(
    inv: Inventory,
    model: ModelEntry,
    *,
    kv_override: str | None = None,
    core_param_overrides: dict[str, float] | None = None,
    draft_tokens_override: int | None = None,
    wait_ready: bool = True,
) -> tuple[int, str, float, EndpointProbe]:
    live = find_live_superalloy_procs(inv)
    if not inv.host.allow_concurrent_models and live:
        others = [p for p in live if p.matched_model != model.name]
        if others:
            desc = ", ".join(f"{p.matched_model or 'external'}(pid={p.pid})" for p in others)
            raise RuntimeError(
                f"refusing to overlap heavy ingots on UMA host ({desc} is running); "
                f"use `superalloy-ctl switch {model.name}` or `superalloy-ctl down` first"
            )
    same_port = [p for p in live if p.port == model.port]
    if same_port:
        raise RuntimeError(
            f"port {model.port} already held by pid={same_port[0].pid} ({same_port[0].matched_model or 'external'})"
        )

    cmd, mode = build_run_command(
        inv,
        model,
        kv_override=kv_override,
        core_param_overrides=core_param_overrides,
        draft_tokens_override=draft_tokens_override,
    )
    log_file = log_path_for(inv, model.name)
    t0 = time.monotonic()
    with log_file.open("ab") as lf:
        lf.write(f"\n--- superalloy-ctl start {model.name} ({time.strftime('%Y-%m-%d %H:%M:%S')}) ---\n".encode())
        lf.write((shlex.join(cmd) + "\n").encode())
        lf.flush()
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=lf,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            preexec_fn=_raise_nofile,
        )

    if not wait_ready:
        return proc.pid, mode, time.monotonic() - t0, EndpointProbe(health_code=None)

    deadline = t0 + max(10, inv.host.boot_timeout_s)
    while time.monotonic() < deadline:
        rc = proc.poll()
        if rc is not None:
            tail = _tail_lines(log_file, 25)
            raise RuntimeError(
                f"{model.name} exited early (code={rc}). Recent log ({log_file}):\n{tail}"
            )
        ep = probe_endpoint(inv.host.bind_host, model.port, timeout=1.5)
        if ep.health_code == 200 and ep.model_id:
            return proc.pid, mode, time.monotonic() - t0, ep
        time.sleep(0.5)

    raise TimeoutError(
        f"{model.name} (pid={proc.pid}) did not become healthy within {inv.host.boot_timeout_s}s; check {log_file}"
    )


def _tail_lines(path: Path, n: int) -> str:
    if not path.is_file():
        return "(no log file)"
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    return "\n".join(lines[-n:])
