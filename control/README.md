# superalloy-ctl

Single-host Apple Silicon model controller for `superalloy`, modeled directly after `alloy-ctl` and `sparkctl`. Replaces `llama-swap` with direct zero-proxy `superalloy run` process management, strict UMA single-model safety, Apple Silicon GPU/UMA/swap telemetry, and `--core-parameter` / `--kv` overrides.

## Quick Reference

```bash
superalloy-ctl                             # interactive curses TUI dashboard
superalloy-ctl status                      # Apple Silicon UMA/swap/GPU + live /v1/models status
superalloy-ctl status --json               # machine-readable status
superalloy-ctl models                      # list configured models, ingots, memory limits, availability
superalloy-ctl auto                        # show desired model intent
superalloy-ctl up [name]                   # start desired (or named) model
superalloy-ctl down [name]                 # stop active superalloy server cleanly (SIGTERM)
superalloy-ctl switch <name> [--yes]       # stop active, set intent, start new, verify /v1/models
superalloy-ctl heal [name] [--yes]         # restart desired (or named) model and verify health
superalloy-ctl use <name> [--off]          # record desired intent without touching live processes
superalloy-ctl logs [name] [-n 60] [-f]    # view or tail per-model server logs
superalloy-ctl add <name> --ingot <path>   # append a new [[models]] block to inventory.toml
```

## Runtime Overrides (`up` / `switch`)

- `--kv <memory|context|concurrency|256k|512k|1m>` — override `--kv-cache-limit` (persisted in `desired.json`).
- `--steering-scale <float>` — shorthand for `--core-parameter steering_scale=<float>` (e.g. Cobalt DUO v2 `0.0` vs `1.0`).
- `--core-parameter KEY=VALUE` — repeatable server-wide default core parameter override.
- `--draft-tokens <N>` — override `--mtp-draft-tokens N` (`0` disables speculation at runtime without a separate ingot).

## Inventory (`~/.config/superalloy/inventory.toml`)

Single source of truth for host defaults and `[[models]]` entries. Set `allow_concurrent_models = false` on 64 GB M5 Pro / 96 GB M5 Ultra so two heavy ingots never overlap and spike swap.

## Installation

Copy the example inventory and symlink both `superalloy-ctl` and `superalloy` onto `~/.local/bin`:

```bash
mkdir -p ~/.config/superalloy ~/.local/bin
cp control/config/inventory.example.toml ~/.config/superalloy/inventory.toml
ln -sf "$PWD/control/superalloy-ctl" ~/.local/bin/superalloy-ctl
ln -sf "$PWD/superalloy-cli/target/release/superalloy" ~/.local/bin/superalloy
```

Ensure `~/.local/bin` is on your `PATH`, then verify with `superalloy-ctl status`.
