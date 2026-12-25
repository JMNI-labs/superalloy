<p align="center">
  <img src="docs/images/superalloy-banner.jpg" alt="superalloy — pixel wordmark beside an isometric crystalline lattice" width="912">
</p>

> **Coding agents:** skip this README and read [AGENTS.md](AGENTS.md) directly.

Superalloy is a native Metal 4 local inference engine for Apple silicon (M4/M5 MacBook Pro and Mac Studio M5 Ultra), built for long conversations, coding agents, and repeated tool use. Its goal is to make unified memory, bandwidth, and Apple10 neural accelerators go further while keeping interactive generation responsive.

**Run a prepared model:** serve an exported `ingot` directly with the zero-Python `superalloy` binary or manage a single-host Apple silicon box with [`superalloy-ctl`](control/README.md). Serving requires no Python, PyTorch, or `smelt`.

```sh
superalloy run ~/.cache/superalloy/ingots/MODEL_INGOT --memory-limit -10G
```

## Design principles

- **Prepare in Python with explicit Metal 4 kernels; serve from Rust.**
  `smelt` and [`alloys`](https://github.com/nero-/alloys) load checkpoints, pack Apple10-native weights, precompile MSL 4.1 (`MTLLanguageVersion4_1`) pipelines into fat `MTL4Archive` binaries, and serialize a signed `ingot` runtime core. `forge`, the native Rust runtime, serves that core with zero Python and zero runtime shader JIT.

- **Build for Apple silicon's actual memory and compute hierarchy.**
  Target Metal 4 (`MTL4CommandQueue`, `MTLTensor`, `MTL4Archive`, `MTLResidencySet`), unified memory residency, and verified Apple10 NAX formats (`MXFP4` W4A16, `PQA8` / `W8A8` INT8, lossless `BF12+CSR`, `NVFP4`, and `4o6kv` / `fp8_block128` KV caches) instead of treating a Mac like a generic fallback backend.

- **Make memory and state explicit.**
  Plan static allocations, KV capacities, and unified-memory headroom ahead of time. Treat conversation state—including GDN, GDP, Mamba, and sliding-window recurrent state alongside paged KV caches—as an immutable `ContinuationPool` snapshot, so prefix reuse, branching, and resuming stay exact.

- **Keep the runtime small, model-agnostic, and shared.**
  Model recipes own model math and checkpoint layouts; `forge` owns scheduling, prefix caching (`temper`), speculative verification, tokenization, and HTTP/SSE serving with zero model-family branches. Core `smelt` in this repository stays recipe-free; official model recipes live in [`nero-/alloys`](https://github.com/nero-/alloys), and native MSL 4.1 GPU kernels live in [`nero-/grain`](https://github.com/nero-/grain).

General-purpose Apple silicon runtimes cover a broader range of models, ad-hoc formats, and consumer workflows. Superalloy trades that breadth for a focused serving contract around frontier models, static `ingot` execution, and long-context agentic workloads on high-memory Macs.

## Three-repository architecture

Superalloy follows a strict acyclic dependency DAG: [`grain`](https://github.com/nero-/grain) ← **`superalloy`** ← [`alloys`](https://github.com/nero-/alloys).

- **[`nero-/superalloy`](https://github.com/nero-/superalloy)** (this repo) — Core engine:
  - `forge/` — Pure Rust, zero-Python serving runtime (`PreparedContract`, useful-work scheduler, `ContinuationPool`, streaming reasoning/tool/grammar parser, OpenAI & Anthropic HTTP/SSE APIs).
  - `quench/` — Thin ObjC++20 / C-ABI Metal 4 HAL (`MTLDevice`, `MTL4CommandQueue`, `MTL4CommandBuffer`, `MTLTensor`, `MTL4Archive`, `MTLResidencySet`).
  - `ingot/` — Signed 16 KiB-aligned `.safetensors` runtime core + Protobuf `PreparedContract` + zstd-chunked `MTL4Archive`.
  - `temper/`, `temper-mgr/`, `flux/` — Unified-memory + `F_NOCACHE` NVMe tiered prefix cache and macOS OS primitives.
  - `lattice/` — Multi-Mac signed-grant control plane and TB5 RDMA/JACCL transport.
  - `smelt/` & `crucible/` — Recipe-free Python preparation library, checkpoint loaders (HF, MLX affine, GGUF, NVFP4, Quark/CSF MXFP4, fractional Q4, consolidated `qscale_weight` MXFP8 + Tekken v15), and Rust PyO3 zero-copy exporter.
  - `control/` — [`superalloy-ctl`](control/README.md) single-host model controller and `launchd` service manager.
  - `clink/` — Standalone Rust benchmark and Apple silicon telemetry observatory ([`clink/README.md`](clink/README.md)).
- **[`nero-/grain`](https://github.com/nero-/grain)** — Native MSL 4.1 + `MetalPerformancePrimitives` GPU kernel library (241 PSOs) and 4-artifact hardware verification gate (`grain_gate`).
- **[`nero-/alloys`](https://github.com/nero-/alloys)** — Official model recipes, reusable Metal 4 operator components, FP64 references, and qualification drivers.

## Documentation and playbooks

- [PLAN.md](PLAN.md) — Architecture, Hyperflare parity contract, Apple10 quantization hierarchy, model ladder, and milestones.
- [AGENTS.md](AGENTS.md) — Contributor and coding-agent rules, invariants, build/test commands, and PR format.
- [control/README.md](control/README.md) — Single-host serving and model switching with `superalloy-ctl`.
- [clink/README.md](clink/README.md) — Benchmarking and Apple silicon hardware telemetry with `clink`.
- [research/MISTRAL5-NANO-M5U.md](research/MISTRAL5-NANO-M5U.md) — 96 GB Mac Studio M5 Ultra resident memory map and Day-1 bring-up playbook for Mistral 5 NemoChonk-Nano-95B-A7B.
- [research/MUSE-GLIMMER-M5U.md](research/MUSE-GLIMMER-M5U.md) — Muse Glimmer 1.5 30B INT4 + DFlash2 + Cobalt DUO v2 bring-up plan.
- [research/mac-quantization-strategy/report.md](research/mac-quantization-strategy/report.md) — Silicon-verified Apple10 quantization strategy and roofline analysis.

## Contributing and workflow

All work lands via focused, squash-merged pull requests targeting `main` from dedicated worktree branches (`feat/<scope>-<slug>`, `fix/<scope>-<slug>`, `perf/<scope>-<slug>`). Cross-repo changes merge bottom-up in DAG order: `nero-/grain` → `nero-/superalloy` → `nero-/alloys`. See [AGENTS.md](AGENTS.md) for the required 4-part PR description format, labels, and verification gates.
