# Changelog

All notable changes to **Superalloy** are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-12-30

First public release of **Superalloy**, a native Apple Silicon Metal 4 / MSL 4.1 LLM and Vision-Language inference engine with zero Python runtime dependencies (`otool -L` clean).

### Highlights
- **Native Metal 4 / MSL 4.1 Runtime (`quench`, `forge`, `ingot`, `flux`):**
  - Pre-compiled, Ed25519-signed 16 KiB-aligned model ingots bundling `[air64 + applegpu]` `MTL4Archive` pipelines for instant zero-JIT launch on matching Apple Silicon GPUs and transparent first-launch air64 compilation + disk caching on other M-series chips.
  - Continuous batching scheduler with paged KV cache, recurrent state-row snapshotting/restoration, multi-token speculative decoding, and fail-closed Apple Silicon UMA capacity planning (`--dedicated-host` / interactive workstation defaults).
  - Multi-image Vision-Language serving (up to 64 images / 65,536 patches per request with micro-batched ViT dispatch and multi-format decoding for JPEG, PNG, WebP, GIF, TIFF, ICO, QOI, PNM, HEIC/HEIF, and AVIF).
- **OpenAI, Anthropic, and Responses API Server (`forge`):**
  - Drop-in `/v1/chat/completions`, `/v1/completions`, `/v1/messages` (+ `/v1/messages/count_tokens`), `/v1/responses` (including compaction V2 and WebSocket support), `/v1/models`, and `/metrics`.
  - Structured JSON/tool-calling grammars, deferred tool activation, reasoning-effort controls, CORS `--allow-origin`, constant-time bearer auth, and graceful shutdown drain.
- **Live Terminal Telemetry (`pyrometer` / `superalloy pyro`):**
  - Built-in TUI (`superalloy pyro`) with Serve, Node, and Cluster pages, Unicode braille gradient charts, 15-minute monotonic history, `p50`/`p95` TTFT/TPOT, scheduler preemption metrics, live RDMA/collective telemetry, multiplexed SSH fleet polling, and `--once --json` scripting output.
- **Prefix Cache & Disk Offloading (`temper`, `temper-mgr`):**
  - Cross-request KV/state prefix caching with APFS CoW persistence and a hardened Unix-domain-socket broker (`superalloy temper`) for shared multi-instance cache reuse.
- **Multi-Mac Thunderbolt 5 RDMA Clustering (`lattice`):**
  - Native `librdma.dylib` zero-copy GPU-to-TB5 RDMA collectives (Ring/Mesh, AllReduce, AllToAll, Broadcast), multi-rank tensor-parallel serving, turnkey multi-Mac launch with `SignedGrant` session auth, and fleet probe/setup CLI commands (`superalloy lattice`).
- **Production Operations & Model Management (`superalloy-cli`):**
  - `superalloy models search` and `superalloy models pull <org>/<repo>` with APFS `clonefile` Hugging Face cache reuse, `--token-file` auth, paginated tree discovery, and `config.json` download tracking.
  - `superalloy plan` capacity preview before loading a model.
  - Structured `tracing` HTTP access and SSE stream-completion logs (`--log-level`, `--log-format text|json`, `x-request-id` correlation), server-side `--queue-timeout` and `--request-timeout`, and git commit provenance in `superalloy --version`.
  - Lockstep SemVer version checker and bumper (`scripts/bump_version.py`) across all 14 manifests and 12 `Cargo.lock` files.
- **Licensing:**
  - Dual-licensed under `AGPL-3.0-or-later` and a Commercial License from JMNI Labs LLC (see `LICENSE` and `COMMERCIAL_LICENSE.md`). `clink/` remains Apache-2.0.
