# Changelog

All notable changes to **Superalloy** are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.0] - 2027-01-02

Major feature and stability release adding native image generation & editing, dynamic adapters, tiered weight streaming, bit-exact lossless `.ple` compression, expanded multi-Mac Thunderbolt 5 RDMA clustering, and production scheduler/telemetry fixes.

### Added
- **Diffusion & Image Generation/Editing (`ingot`, `forge`, `smelt`):**
  - Added Diffusion Contract v4, OpenAI-compatible `POST /v1/images/generations` and `POST /v1/images/edits`, and direct-in-chat image generation mode (`#63`).
- **Dynamic Adapters & Tiered Weight Streaming (`ingot`, `crucible`, `forge`, `smelt`, `superalloy-cli`):**
  - Added dynamic weight-patching adapter cores, `AdapterController`, and `superalloy adapter` CLI commands (`#64`).
  - Added orthogonal `F_NOCACHE` tiered-slab weight streaming (`TieredSlabStore`) for large models that exceed unified memory (`#60`).
- **Native Apple Media I/O (`quench`, `superalloy-cli`):**
  - Added feature-gated native Apple media decoding/encoding and muxing (`quench_media_io`, `quench_media_mux`) with `superalloy media` CLI support (`#62`).
- **Bit-Exact Lossless `.ple` Compression (`ingot`, `forge`, `crucible`, `smelt`):**
  - Added the `SUPLE002` bit-exact compressed `.ple` container format, O(1)-RAM multi-threaded streaming encoder & `SUPLE001` transcoder, Metal 4 GPU decoder wiring on `NativeModel` boot, and universal `smelt --compact {off,scales,auto,max}` controls (`#55`, `#56`, `#57`, `#58`).
- **Multi-Mac Thunderbolt 5 RDMA Clustering (`lattice`, `forge`, `superalloy`):**
  - Added multi-node TB5 Unreliable Connected (UC) RDMA bootstrap for FullMesh and Ring topologies (`#47`).
  - Added heterogeneous RAM embedding hosting with zero-copy RDMA broadcast across cluster ranks (`#48`).
- **CLI & Ecosystem UX:**
  - Added 3D molten-cube ASCII banner to `smelt export` (`#72`), refreshed `README.md` with `diffusion-alloys` and `sinter` ecosystem docs (`#70`), and streamlined contributor governance & CLA sign-off (`#65`).

### Fixed & Improved
- **Scheduler, Prefill & Prefix Cache Stability (`forge`, `superalloy-cli`):**
  - Added automatic macOS GPU watchdog-safe prefill chunk capping with an explicit `--max-prefill-chunk` override (`#51`).
  - Fixed Balanced prefill throughput collapse and non-blocking PLE prefetch overlap so decode stays responsive during heavy multi-session prefill (`#50`).
  - Fixed GPU fence waits that exceed the host deadline without a Metal error so the runtime recovers cleanly instead of permanently poisoning (`#68`).
  - Pinned matched GPU prefix checkpoints before eviction during request admission (`#66`) and added earlier in-budget prefix checkpoint fallback (`#69`).
- **Anthropic API Compatibility (`forge`):**
  - Preserved `tool_use` and `tool_result` history turns in `/v1/messages` and `/v1/messages/count_tokens` (`#67`).
- **`superalloy pyro` Telemetry & Fleet Polling (`pyrometer`, `superalloy-cli`):**
  - Auto-discover local `superalloy` / `vllm` serving endpoints by default (`--url auto`, probing `:8080`, `:8000`, and listening `superalloy` ports while preferring active/KV-backed LLMs over idle servers), fixed `superalloy pyro --config <fleet.toml>` CLI dispatch, fixed macOS SSH `ControlPath` `sun_path` overflow using private `0700` directories, stopped `sshd-session` from matching as a served model, and preserved rate continuity across transient `/v1/models` timeouts (`#71`).
- **Remote Staging & Test Hygiene (`superalloy`, `forge`):**
  - Streamed remote staging verification over stdin and avoided GNU-only `rsync --chmod=F600` on stock macOS (`#49`).
  - Extracted shared `forge` E2E helpers into `forge/tests/common/mod.rs` and moved inline `lib.rs` test modules into `src/tests.rs` (`#54`).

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
