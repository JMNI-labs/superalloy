<div align="center">

<img src="docs/images/superalloy-cube-horiz.jpeg" alt="Superalloy — glowing isometric crystalline cube" width="760">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/wordmark-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/images/wordmark-light.svg">
  <img src="docs/images/wordmark-dark.svg" alt="SUPERALLOY — Native Metal 4 Inference Engine for Apple Silicon" width="680">
</picture>

<p>
  <a href="https://superalloy.dev"><img src="https://img.shields.io/badge/web-superalloy.dev-F59E0B?style=flat-square&labelColor=0F172A" alt="superalloy.dev"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-AGPL--3.0%20%2F%20Commercial-EA580C?style=flat-square&labelColor=0F172A" alt="License: AGPL-3.0 or Commercial"></a>
  <a href="COMMERCIAL_LICENSE.md"><img src="https://img.shields.io/badge/JMNI%20Labs%20LLC-Commercial%20Licensing-1E293B?style=flat-square&labelColor=0F172A" alt="Commercial Licensing"></a>
  <img src="https://img.shields.io/badge/Apple%20Silicon-Metal%204%20%C2%B7%20macOS%2027.2%2B-334155?style=flat-square&labelColor=0F172A" alt="Apple Silicon Metal 4">
</p>

</div>

> **Coding agents:** skip this README and read [AGENTS.md](AGENTS.md) directly.

Superalloy is a native Metal 4 local inference engine for Apple silicon (M4 and
M5 MacBook Pro and Mac Studio M5 Ultra), built for long conversations, coding
agents, multimodal vision, image generation/editing, and repeated tool use. Its
goal is to make unified memory, bandwidth, and Apple10 neural accelerators go
further while keeping generation responsive.

**Pull and run a prepared model:** download a signed `ingot` directly from
Hugging Face and serve it with the zero-Python `superalloy` binary, or manage
multiple models on a single Mac with [`superalloy-ctl`](control/README.md).
Serving requires no Python, PyTorch, or `smelt`.

```sh
superalloy models pull JMNI-Labs/MODEL_INGOT
superalloy run ~/.cache/superalloy/ingots/JMNI-Labs--MODEL_INGOT --memory-limit -10G
```

## Design principles

- **Prepare in Python with explicit Metal 4 kernels; serve from Rust.**
  `smelt` and recipe repositories (`alloys` and `diffusion-alloys`) load
  checkpoints, pack Apple10-native weights, compile MSL 4.1 pipelines into a
  fat `MTL4Archive`, and export a signed `ingot`. `forge`, the Rust runtime,
  serves that core with no Python and no runtime shader JIT.

- **Build for Apple silicon's memory and compute.**
  Superalloy targets Metal 4 directly—`MTL4CommandQueue`, `MTLTensor`,
  `MTL4Archive`, and `MTLResidencySet`—with unified-memory planning, native
  multi-format image decoding, and hardware-verified quantization formats
  rather than treating a Mac as a generic fallback backend.

- **Make memory and state explicit.**
  Plan buffers, KV capacities, and memory headroom ahead of time. Treat
  conversation state—including recurrent state alongside paged KV caches—as an
  immutable `ContinuationPool` snapshot, so prefix reuse, branching, and
  resuming stay exact.

- **Keep the runtime small and shared.**
  Model recipes own model math and checkpoint layouts; `forge` owns scheduling,
  prefix caching, speculative verification, tokenization, vision/diffusion
  execution, and OpenAI + Anthropic HTTP/SSE serving with no model-family
  branches. Core `smelt` stays recipe-free. LLM/VLM recipes live in `alloys`
  and native MSL 4.1 kernels live in `grain` (both private for now; pre-compiled
  kernels ship inside signed `ingot` files). Diffusion recipes live publicly in
  [`diffusion-alloys`](https://github.com/JMNI-labs/diffusion-alloys).

General-purpose Apple silicon runtimes cover a much broader range of models,
formats, and everyday workflows. Superalloy trades that breadth for a focused
serving contract around selected frontier models, static `ingot` cores, and
long-context agentic and multimodal workloads on high-memory Macs.

Think of Superalloy as a specialized option when its hardware and model
coverage fit your machine.

## Repository ecosystem

Dependencies flow strictly one way across the engine DAG:
`grain` *(private)* ← **superalloy** ← `alloys` *(private)* /
[`diffusion-alloys`](https://github.com/JMNI-labs/diffusion-alloys) *(public)*.

- **superalloy** (this repo) — core engine and tooling:
  - `forge/` — pure Rust serving runtime (scheduler, `ContinuationPool`, streaming tool/reasoning parsers, multi-image vision, Diffusion Contract v4 image generation & editing, OpenAI `/v1/chat/completions`, `/v1/responses`, `/v1/images/{generations,edits}`, and Anthropic `/v1/messages` HTTP/SSE APIs, structured access logging, and request/queue timeouts).
  - `quench/` — thin Objective-C++ / C-ABI Metal 4 hardware layer.
  - `ingot/` — signed `.safetensors` runtime core format, Protobuf contract, lossless compressed `.ple` containers, and embedded `MTL4Archive`.
  - `temper/`, `temper-mgr/`, `flux/` — tiered unified-memory and NVMe prefix cache plus macOS OS primitives.
  - `lattice/` — multi-Mac control plane and Thunderbolt 5 RDMA transport.
  - `smelt/` and `crucible/` — recipe-free Python preparation library, checkpoint loaders, compact weight packing, and Rust PyO3 zero-copy exporter.
  - `control/` — [`superalloy-ctl`](control/README.md) single-host model controller and terminal dashboard.
  - `pyrometer/` — pure-Rust live Apple silicon, serving, and RDMA telemetry TUI (`superalloy pyro`, zero-config local Mac or multi-Mac SSH fleet).
  - `clink/` — standalone Rust benchmark and hardware telemetry tool ([`clink/README.md`](clink/README.md), Apache-2.0).
- **[`diffusion-alloys`](https://github.com/JMNI-labs/diffusion-alloys)** *(public)* — image, image-edit, and audio-video diffusion model recipes, reusable offline components, and FP64 references targeting `superalloy`.
- **[`sinter`](https://github.com/JMNI-labs/sinter)** *(public, Apache-2.0)* — standalone pure-NumPy trellis quantization and checkpoint interchange toolkit.
- **`grain`** *(private for now)* — native MSL 4.1 GPU kernel library and hardware verification harness; pre-compiled kernels ship inside signed `ingot` `MTL4Archive` bundles.
- **`alloys`** *(private for now)* — official LLM/VLM model recipes, reusable Metal 4 components, FP64 references, and qualification drivers.

## Documentation and playbooks

- [QUICKSTART.md](QUICKSTART.md) — end-to-end setup: clone, build, `doctor`, trust store, download an ingot, run, and install `superalloy-ctl`.
- [CHANGELOG.md](CHANGELOG.md) — release history and notable changes.
- [PLAN.md](PLAN.md) — architecture, invariants, quantization hierarchy, and milestones.
- [AGENTS.md](AGENTS.md) — contributor and coding-agent rules, invariants, build commands, and PR format.
- [CONTRIBUTING.md](CONTRIBUTING.md) — pull request workflow, CLA sign-off, AI policy, and verification checks.
- [control/README.md](control/README.md) — single-host serving and model switching with `superalloy-ctl`.
- [clink/README.md](clink/README.md) — benchmarking and Apple silicon telemetry with `clink`.

## Contributing

Changes land through focused, squash-merged pull requests to `main` from a
linked worktree branch. Cross-repo changes merge bottom-up: `grain` →
`superalloy` → `alloys` / `diffusion-alloys`. See [CONTRIBUTING.md](CONTRIBUTING.md)
and [CLA.md](CLA.md) for contributor sign-off and policy rules, and
[AGENTS.md](AGENTS.md) for the required PR format and verification gates.

## License

Copyright © 2026–2027 **JMNI Labs LLC** (<https://superalloy.dev>).

Dual-licensed under the **GNU Affero General Public License v3.0 or later**
([`LICENSE`](LICENSE)) or a **Commercial License** from JMNI Labs LLC
([`COMMERCIAL_LICENSE.md`](COMMERCIAL_LICENSE.md)) for proprietary and
closed-source network deployments. `clink/` remains licensed under Apache-2.0
(see [`NOTICE`](NOTICE)).
