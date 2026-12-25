<p align="center">
  <img src="docs/images/superalloy-banner.jpg" alt="superalloy — pixel wordmark beside an isometric crystalline lattice" width="912">
</p>

> **Coding agents:** skip this README and read [AGENTS.md](AGENTS.md) directly.

Superalloy is a native Metal 4 local inference engine for Apple silicon (M4 and
M5 MacBook Pro and Mac Studio M5 Ultra), built for long conversations, coding
agents, and repeated tool use. Its goal is to make unified memory, bandwidth,
and Apple10 neural accelerators go further while keeping generation responsive.

**Run a prepared model:** serve an exported `ingot` directly with the `superalloy`
binary, or manage a single Mac with [`superalloy-ctl`](control/README.md).
Serving requires no Python, PyTorch, or `smelt`.

```sh
superalloy run ~/.cache/superalloy/ingots/MODEL_INGOT --memory-limit -10G
```

## Design principles

- **Prepare in Python with explicit Metal 4 kernels; serve from Rust.**
  `smelt` and [alloys](https://github.com/nero-/alloys) load checkpoints, pack
  Apple10-native weights, compile MSL 4.1 pipelines into a fat `MTL4Archive`,
  and export a signed `ingot`. `forge`, the Rust runtime, serves that core with
  no Python and no runtime shader JIT.

- **Build for Apple silicon's memory and compute.**
  Superalloy targets Metal 4 directly—`MTL4CommandQueue`, `MTLTensor`,
  `MTL4Archive`, and `MTLResidencySet`—with unified-memory planning and
  hardware-verified quantization formats rather than treating a Mac as a
  generic fallback backend.

- **Make memory and state explicit.**
  Plan buffers, KV capacities, and memory headroom ahead of time. Treat
  conversation state—including recurrent state alongside paged KV caches—as an
  immutable `ContinuationPool` snapshot, so prefix reuse, branching, and
  resuming stay exact.

- **Keep the runtime small and shared.**
  Model recipes own model math and checkpoint layouts; `forge` owns scheduling,
  prefix caching, speculative verification, tokenization, and HTTP/SSE serving
  with no model-family branches. Core `smelt` stays recipe-free. Official
  recipes live in [nero-/alloys](https://github.com/nero-/alloys), and native
  MSL 4.1 kernels live in [nero-/grain](https://github.com/nero-/grain).

General-purpose Apple silicon runtimes cover a much broader range of models,
formats, and everyday workflows. Superalloy trades that breadth for a focused
serving contract around selected frontier models, static `ingot` cores, and
long-context agentic workloads on high-memory Macs.

Think of Superalloy as a specialized option when its hardware and model
coverage fit your machine.

## Three-repository layout

Dependencies flow strictly one way:
[grain](https://github.com/nero-/grain) ← **superalloy** ← [alloys](https://github.com/nero-/alloys).

- **superalloy** (this repo) — core engine and tooling:
  - `forge/` — pure Rust serving runtime (scheduler, `ContinuationPool`, streaming parsers, OpenAI and Anthropic HTTP/SSE APIs).
  - `quench/` — thin Objective-C++ / C-ABI Metal 4 hardware layer.
  - `ingot/` — signed `.safetensors` runtime core format, Protobuf contract, and embedded `MTL4Archive`.
  - `temper/`, `temper-mgr/`, `flux/` — tiered unified-memory and NVMe prefix cache plus macOS OS primitives.
  - `lattice/` — multi-Mac control plane and Thunderbolt 5 transport.
  - `smelt/` and `crucible/` — recipe-free Python preparation library, checkpoint loaders, and Rust PyO3 zero-copy exporter.
  - `control/` — [`superalloy-ctl`](control/README.md) single-host model controller and terminal dashboard.
  - `clink/` — standalone Rust benchmark and hardware telemetry tool ([`clink/README.md`](clink/README.md)).
- **[nero-/grain](https://github.com/nero-/grain)** — native MSL 4.1 GPU kernel library (241 PSOs) and hardware verification harness.
- **[nero-/alloys](https://github.com/nero-/alloys)** — official model recipes, reusable Metal 4 components, FP64 references, and qualification drivers.

## Documentation and playbooks

- [PLAN.md](PLAN.md) — architecture, Hyperflare parity contract, quantization hierarchy, and milestones.
- [AGENTS.md](AGENTS.md) — contributor and coding-agent rules, invariants, build commands, and PR format.
- [control/README.md](control/README.md) — single-host serving and model switching with `superalloy-ctl`.
- [clink/README.md](clink/README.md) — benchmarking and Apple silicon telemetry with `clink`.
- [research/MISTRAL5-NANO-M5U.md](research/MISTRAL5-NANO-M5U.md) — 96 GB M5 Ultra memory map and bring-up playbook for Mistral 5 NemoChonk-Nano.
- [research/MUSE-GLIMMER-M5U.md](research/MUSE-GLIMMER-M5U.md) — Muse Glimmer 1.5 30B INT4 bring-up plan.
- [research/mac-quantization-strategy/report.md](research/mac-quantization-strategy/report.md) — Apple10 quantization strategy and roofline analysis.

## Contributing

Changes land through focused, squash-merged pull requests to `main` from a
linked worktree branch. Cross-repo changes merge bottom-up: `grain` →
`superalloy` → `alloys`. See [AGENTS.md](AGENTS.md) for the required PR
format, labels, and verification gates.
