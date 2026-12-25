"""Interactive curses TUI for superalloy-ctl (modeled after alloy-ctl / sparkctl)."""

from __future__ import annotations

import curses
from pathlib import Path

from inventory import fmt_kv_short, load_inventory
from runtime import (
    apple_gpu_stats,
    find_live_superalloy_procs,
    fmt_uptime,
    log_path_for,
    probe_endpoint,
    start_model,
    stop_superalloy,
)


def _confirm(stdscr, prompt: str) -> bool:
    h, w = stdscr.getmaxyx()
    stdscr.attron(curses.A_BOLD)
    stdscr.addnstr(h - 2, 0, f" {prompt} [y/N] ".ljust(w - 1), w - 1)
    stdscr.attroff(curses.A_BOLD)
    stdscr.refresh()
    stdscr.timeout(-1)
    try:
        ch = stdscr.getch()
    finally:
        stdscr.timeout(1000)
    return ch in (ord("y"), ord("Y"))


def _show_logs(stdscr, log_file: Path) -> None:
    h, w = stdscr.getmaxyx()
    stdscr.erase()
    stdscr.attron(curses.A_BOLD)
    stdscr.addnstr(0, 0, f" Log tail: {log_file}  (press any key to return)", w - 1)
    stdscr.attroff(curses.A_BOLD)
    stdscr.hline(1, 0, ord("-"), w - 1)
    lines = (
        log_file.read_text(encoding="utf-8", errors="replace").splitlines()
        if log_file.is_file()
        else ["(no log file yet)"]
    )
    visible = lines[-(h - 3) :]
    for idx, line in enumerate(visible):
        stdscr.addnstr(2 + idx, 0, line, w - 1)
    stdscr.refresh()
    stdscr.timeout(-1)
    try:
        stdscr.getch()
    finally:
        stdscr.timeout(1000)


def run_tui(inv_path: Path) -> int:
    def _loop(stdscr) -> int:
        curses.curs_set(0)
        curses.use_default_colors()
        stdscr.timeout(1000)
        sel = 0
        banner = ""
        while True:
            inv = load_inventory(inv_path)
            dm = inv.desired_map()
            live = find_live_superalloy_procs(inv)
            live_by_name = {p.matched_model: p for p in live if p.matched_model}
            gpu = apple_gpu_stats()
            if inv.models:
                sel = max(0, min(sel, len(inv.models) - 1))

            stdscr.erase()
            h, w = stdscr.getmaxyx()
            cores_s = f"{gpu.gpu_cores}c" if gpu.gpu_cores else "?c"
            uma_s = f"UMA {gpu.uma_in_use_gib:.1f}/{gpu.ram_total_gib:.0f}G" if gpu.uma_in_use_gib is not None else f"{gpu.ram_total_gib:.0f}G UMA"
            util_s = f"GPU {gpu.gpu_util_pct}%" if gpu.gpu_util_pct is not None else "GPU ?"
            swap_s = f"swap {gpu.swap_used_mib:.0f}M"
            hdr = f" superalloy-ctl ({inv.host.name})  {gpu.chip} {cores_s} | {uma_s} | {util_s} | {swap_s}"
            stdscr.attron(curses.A_BOLD)
            stdscr.addnstr(0, 0, hdr, w - 1)
            stdscr.attroff(curses.A_BOLD)
            stdscr.hline(1, 0, ord("-"), w - 1)

            cols = f"  {'NAME':<20} {'AUTO':<5} {'NOW':<15} {'PORT':<6} {'KV':<8} {'STEER':<6} {'PKG':<10} {'DISPLAY'}"
            stdscr.attron(curses.A_UNDERLINE)
            stdscr.addnstr(2, 0, cols, w - 1)
            stdscr.attroff(curses.A_UNDERLINE)

            for idx, m in enumerate(inv.models):
                row = 3 + idx
                if row >= h - 3:
                    break
                want, _ = dm[m.name]
                p = live_by_name.get(m.name)
                if p:
                    ep = probe_endpoint(inv.host.bind_host, p.port or m.port, timeout=0.6)
                    now_str = (
                        f"up {fmt_uptime(p.uptime_s)}"
                        if ep.health_code == 200 and ep.model_id
                        else f"boot({p.pid})"
                    )
                    kv_str = fmt_kv_short(ep.max_model_len)
                    st = p.core_parameters.get("steering_scale")
                else:
                    now_str = "stopped"
                    kv_str = fmt_kv_short(inv.get_kv_override(m.name) or m.kv_cache_limit)
                    st = inv.effective_core_parameters(m).get("steering_scale")
                steer_str = f"{st:.2f}" if st is not None else "-"
                line = (
                    f"{'>' if idx == sel else ' '} {m.name:<20} {'yes' if want else '-':<5} "
                    f"{now_str:<15} :{m.port:<5} {kv_str:<8} {steer_str:<6} "
                    f"{m.availability():<10} {m.display}"
                )
                attr = curses.A_REVERSE if idx == sel else curses.A_NORMAL
                stdscr.addnstr(row, 0, line.ljust(w - 1), w - 1, attr)

            if banner:
                stdscr.addnstr(h - 3, 0, f" {banner}", w - 1, curses.A_BOLD)
            foot = " [up/dn] select  [u] up  [d] down  [s] switch  [r] heal  [a] auto  [l] logs  [q] quit"
            stdscr.addnstr(h - 1, 0, foot, w - 1, curses.A_DIM)
            stdscr.refresh()

            ch = stdscr.getch()
            if ch == -1:
                continue
            if ch in (ord("q"), ord("Q")):
                return 0
            if ch in (curses.KEY_UP, ord("k")):
                sel = max(0, sel - 1)
            elif ch in (curses.KEY_DOWN, ord("j")):
                sel = min(len(inv.models) - 1, sel + 1)
            elif not inv.models:
                continue
            else:
                m = inv.models[sel]
                try:
                    if ch == ord("a"):
                        want, _ = dm[m.name]
                        inv.set_desired(m.name, not want)
                        banner = f"desired {m.name} -> {'yes' if not want else 'off'}"
                    elif ch == ord("l"):
                        _show_logs(stdscr, log_path_for(inv, m.name))
                    elif ch == ord("u"):
                        banner = f"starting {m.name}..."
                        stdscr.addnstr(h - 3, 0, f" {banner}".ljust(w - 1), w - 1, curses.A_BOLD)
                        stdscr.refresh()
                        pid, mode, dt, _ = start_model(inv, m)
                        banner = f"started {m.name} ({mode}, pid={pid}) in {dt:.1f}s"
                    elif ch == ord("d"):
                        if _confirm(stdscr, "Stop active superalloy server?"):
                            pids = stop_superalloy(inv)
                            banner = f"stopped pids={pids}" if pids else "no running server"
                    elif ch == ord("s"):
                        if _confirm(stdscr, f"Switch active model to {m.name}?"):
                            inv.set_desired(m.name, True)
                            stop_superalloy(inv)
                            banner = f"starting {m.name}..."
                            stdscr.addnstr(h - 3, 0, f" {banner}".ljust(w - 1), w - 1, curses.A_BOLD)
                            stdscr.refresh()
                            pid, mode, dt, _ = start_model(inv, m)
                            banner = f"switched to {m.name} ({mode}, pid={pid}) in {dt:.1f}s"
                    elif ch == ord("r"):
                        if _confirm(stdscr, f"Restart (heal) {m.name}?"):
                            stop_superalloy(inv)
                            pid, mode, dt, _ = start_model(inv, m)
                            banner = f"healed {m.name} ({mode}, pid={pid}) in {dt:.1f}s"
                except Exception as exc:
                    banner = f"ERROR: {exc}"

    return curses.wrapper(_loop)
