# Working on `superalloy`

`superalloy` is a native Metal 4 inference engine for Apple silicon reproducing `NVIDIA/hyperflare-inference`'s architecture, invariants, and optimization discipline under a materials-engineering taxonomy.

## Architecture (3-Repo Acyclic DAG: `grain` ← `superalloy` ← `alloys`)

- **`superalloy`** (`superalloy/`, `superalloy-cli/`) — Rust app library and `superalloy` CLI (`flare` / `flare-cli`).
- **`smelt`** (`smelt/`) — Recipe-free Python preparation, checkpoint loaders, and export (`ignition`).
- **`alloys`** ([`nero-/alloys`](https://github.com/nero-/alloys)) — Python model recipes, reusable operator compositions, FP64 references, and qualification drivers (`hyperflare-recipes`).
- **`crucible`** (`crucible/`) — Rust PyO3 zero-copy prep bridge, deterministic allocator, LCM assembler, and signer (`heliopause`).
- **`ingot`** (`ingot/`) — Signed 16 KiB-aligned `.safetensors` runtime core + Protobuf `PreparedContract` + embedded `MTL4Archive` (`runtime_core`).
- **`forge`** (`forge/`) — Pure Rust, zero-Python serving runtime: useful-work scheduler, `ContinuationPool`, GDSF-clock prefix cache, replay loop, streaming parser, HTTP/SSE frontend (`helios`).
- **`quench`** (`quench/`) — Thin ObjC++20 / C-ABI Metal 4 HAL (`MTLDevice`, `MTL4CommandQueue`, `MTL4CommandBuffer`, `MTLTensor`, `MTL4Archive`, `MTLResidencySet`).
- **`grain`** ([`nero-/grain`](https://github.com/nero-/grain)) — MSL 4.1 (`MTLLanguageVersion4_1`) + `MetalPerformancePrimitives` GPU kernel library (`flashinfer` / `b12x`).
- **`temper`** (`temper/`, `temper-mgr/`) — Unified-memory-native tiered prefix cache + `F_NOCACHE` NVMe SSD tier (`selene` / `selene-manager`).
- **`flux`** (`flux/`) — Host OS primitives: `mmap`, `F_NOCACHE`, locks, P-core pinning (`eos`).
- **`lattice`** (`lattice/`) — Multi-Mac signed-grant control plane and TB5 RDMA/JACCL transport (`orbit` + `roce`).
- **`control`** (`control/`) — `superalloy-ctl` single-host Apple silicon model controller and curses TUI (replaces `llama-swap`).
- **`clink`** (`clink/`) — Standalone Rust benchmark and Apple silicon hardware telemetry observatory.

## Worktree, PR, and `alloy-bot` workflow

- **Single trunk (`main`), PR-only:** Never commit directly to `main`. Keep clean read-only `main` checkouts in `~/Code/superalloy-inference/{grain,superalloy,alloys}` and do all work in a linked worktree folder (e.g. `~/worktrees/<task>/{grain,superalloy,alloys}`) on a focused branch (`feat/<scope>-<slug>`, `fix/<scope>-<slug>`, `perf/<scope>-<slug>`, `docs/<scope>-<slug>`).
- **Squash-merge & Conventional Commits:** All PRs target `main`, squash-merge linearly, and auto-delete their head branch. Use Conventional Commit titles (`feat(forge): ...`, `fix(smelt): ...`, `perf(temper): ...`, `docs(research): ...`).
- **Cross-repo DAG order:** When a change spans multiple repos, open one focused PR per repo, link upstream dependencies (`Depends on nero-/grain#N`, `Depends on nero-/superalloy#M`), and merge strictly bottom-up: **`nero-/grain` → `nero-/superalloy` → `nero-/alloys`**.
- **Labels (prepared for `alloy-bot`):** Apply type (`bug`, `enhancement`, `performance`, `documentation`, `experimental`), priority (`priority:P1|P2`), `area:*` (`area:forge`, `area:smelt`, `area:ingot`, `area:temper`, `area:quench`, `area:flux`, `area:lattice`, `area:control`, `area:api`, `area:clink`, `area:scheduling`, `area:caching`), `model:*` when applicable, and lifecycle `triage:*` (`investigate`, `design-review`, `review`, `validation`, `integration`, `verify-for-closure`).
- **Git identity:** Commits use `Nero <7368070+nero-@users.noreply.github.com>`. Agents never self-merge unless explicitly asked by the user.

## Required PR descriptions

Every PR description must stand on its own without the diff or conversation and answer four questions **in this exact order**:

1. **Why is this change proposed?** State the affected workflow, concrete defect/cost/missing capability, and why this design is valid under our ownership and execution constraints.
2. **What exactly changed?** Name affected components and give an explicit before/after description of behavior, numerical, compatibility, and lifetime changes.
3. **What benefit or result is claimed?** Distinguish expectations from measurements; state headline comparisons, metric direction, scope, and limitations.
4. **What evidence supports those claims?** Connect each material claim to tested behavior, baseline/reference, hardware configuration, results, skipped checks, and exact reproduction commands. Never invent evidence.

## Current state (2026-12-24 baseline on `main`)

- **`grain` (`65e2472`):** **241 MSL 4.1 PSOs**, **`1,299/1,299` `grain_gate` PASSED**, `7/7` pytest (`-W error`). Includes L2/SLC `GROUP_M=8` swizzling, lossless `qmv_bf12_csr_bm{1,4,8}`, `qmv8_mxfp8` / `qmv8_q8_0`, `fq4_g256` NAX W4A8 + v4 fused kernels, full **Mistral 5 NemoChonk-Nano** kernel suite (20 entry points: Multi-Householder GDP `H=3`, 3-stream wide residual + inline Cobalt DUO v5 steering, NoPE Sparse MQA `fp8_block128` + 2-stage planar-FP8 DSA `55.38 µs` @ `T=4, L=4096`, Shortcut Latent `clamped_relu2(16.0)` MXFP4 MoE `bm1` / split `bm4_phase0/1` `423.29 µs` / grouped NAX), and M5 Ultra 96/256 GB tuning profiles.
- **`superalloy` (`2f0c03a`):** All 11 Rust crates compiling cleanly under `RUSTFLAGS="-D warnings"` with **zero `libpython`** (`85/85` `forge` release unit + Metal 4 e2e tests; `160/160` `smelt` preparation tests including `test_core_boundary.py`). Includes `DELIMITED_ARGS_JSON` (`ToolParserKind=9`), `TAGGED_CALL_BRACE` (`10`), `RecipientHeaders` + ATEM, `THINK_TAGS` `terminal_markers`, compile-time-gated segmented templates (`{% mark %}`, `fromjson`, segmented `ChatPrefixCache`, structured multimodal `content_parts`), `NativeTokenizer` `ignore_merges` + case-aware `Split` regex, `reasoning_effort` (`none..max`), repeatable `--core-parameter`, `fractional_q4` and `mistral_consolidated` (`qscale_weight` MXFP8 + Tekken v15 → HF `tokenizer.json`) loaders, and `superalloy-ctl`.
- **`alloys`** ([`nero-/alloys`](https://github.com/nero-/alloys)): 12 registered recipes (11 implemented: `qwen3_dense`, `gpt_oss`, `qwen4_moe`, `inkling2_mini`, `mistral5`, `muse_glimmer`, `gemma4`, `qwen38_dense`, `nemotron_h`, `glm53`, `deepseek41`; 1 planned reference-only: `qwen3_5_gdn`), shared `alloys/components/{attention,embedding,linear,mlp,rmsnorm,rope,steering,stride,vocabulary,weights,window_attention}.py` (`36eb4f1`). Live-verified end-to-end on M5 Pro via zero-Python `superalloy run` + `clink` (`0 MB` swap growth):
  - `Qwen4-35B-A3B-NVFP4` (`1M` ctx, `--ple-storage uma`): cold prefill `1,975 tok/s` (`2K`), warm prefix cache `26.43×` speedup, C1 decode `59.1–60.8 tok/s` (`none`), built-in MTP `63.2–79.4 tok/s`, DFlash2 up to `159.9 tok/s` (`2.70×`).
  - `Inkling-2-Mini` (`1M` ingot, looped-core): cold prefill `1,058 tok/s` (`2K`), C1 decode `26.4–26.9 tok/s` (`none`), DSpark `42.4 tok/s` (`1.59×`), DFlash2 `44.3–63.6 tok/s` (`2.16–2.38×`).
- **Next active bring-up (Mac Studio M5 Ultra 96 GB):** **Mistral 5 NemoChonk-Nano-95B-A7B** (`54.14 GiB` resident text+MTP with BF12+CSR `lm_head`, `5.16–6.29 GiB` 1M KV, zero offload — see [research/MISTRAL5-NANO-M5U.md](research/MISTRAL5-NANO-M5U.md)).

## Choose guidance by task

| Task | Required guidance |
|---|---|
| Architecture, parity checklist, quant ladder, M0–M5 gates | [PLAN.md](PLAN.md) |
| Serve & switch models on a single Apple silicon host | [control/README.md](control/README.md) |
| Benchmark throughput, TTFT, ITL, and UMA telemetry | [clink/README.md](clink/README.md) |
| Mistral 5 NemoChonk-Nano M5 Ultra 96 GB bring-up | [research/MISTRAL5-NANO-M5U.md](research/MISTRAL5-NANO-M5U.md) |
| Muse Glimmer 1.5 30B INT4 + DFlash2 M5 Ultra bring-up | [research/MUSE-GLIMMER-M5U.md](research/MUSE-GLIMMER-M5U.md) |
| Apple10 quantization hierarchy & roofline ceilings | [research/mac-quantization-strategy/report.md](research/mac-quantization-strategy/report.md), [research/m0-m5pro-roofline.md](research/m0-m5pro-roofline.md) |
| Add or modify MSL 4.1 GPU kernels | [`nero-/grain/AGENTS.md`](https://github.com/nero-/grain/blob/main/AGENTS.md) |
| Add or qualify a model recipe | [`nero-/alloys/AGENTS.md`](https://github.com/nero-/alloys/blob/main/AGENTS.md) |

## Non-negotiable architectural invariants

- **Strict acyclic 3-repo DAG:** `grain` (leaf) ← `superalloy` (core) ← `alloys` (recipes), enforced by `tests/preparation/test_core_boundary.py`. `smelt/components/` holds strictly the 13 `forge`-ABI modules and NEVER imports `alloys`.
- **Zero Python & zero model-family names in `forge`:** `otool -L` on `superalloy` must show zero `libpython`; `forge`, `ingot`, `temper`, `flux`, `quench`, `lattice`, and `clink` must never contain model-family names (`qwen`, `gemma`, `mistral5`, `nemochonk`, `tekken`, `pixtral`, `deepseek`, `inkling`, `glimmer`, etc.). Express all model behavior through declarative `PreparedContract` data.
- **Zero runtime shader JIT in `forge`:** All kernels compile offline at `MTLLanguageVersion4_1` into fat `[air64 + applegpu]` `MTL4Archive` binaries (`MTL4PipelineDataSetSerializerConfigurationCaptureBinaries` only; works under Command Line Tools without Xcode).
- **Zero-copy / low-RAM I/O:** `crucible::export_ingot` borrows Python buffers zero-copy (`PyBuffer<u8>` + `Cow::Borrowed`); `ingot` writes with `DirectFile` (`F_NOCACHE`) and hashes in 4 MiB chunks; `flux` chunks `pread`/`pwrite` at ≤ 128 MiB (Darwin `EINVAL` guard); `forge::model` materializes directly into `MTLBuffer`; large exports call `crucible.release_page_cache(...)`.
- **No environment-variable behavior toggles** in `forge`, `smelt`, `alloys`, `grain`, or `clink`. Configuration belongs in alloy declarations, config files, or CLI flags.
- **Weight, KV & sidecar discipline:**
  - Prefer `MXFP4` W4A16 (`UE8M0` g32 + per-row $2^e$ `bfloat→half` pre-scale), `PQA8` / `W8A8` INT8, lossless `BF12+CSR`, and lossless `NVFP4`/`MLX`/`GGUF`/`CSF`/`fractional_q4`/`qscale_weight` intake. Avoid simple FP8/MXFP8 GEMM (`20.81 TF`) and W4A4 MXFP4 (`17.43 TF`) on Apple10.
  - Recurrent state (`GDN` / `GDP` `S_t`) MUST remain FP32/BF16 (never 4-bit).
  - DUO / Cobalt steering sidecars support bit-exact `scale == 0.0` bypass and compose cleanly under orthogonal rotations.
- **Do not benchmark rival engines** without following `research/weights-formats-engines/TEST-PLAN.md` once a model is qualified.
- **Research is written to disk.** Persist hardware measurements, bring-up logs, and architectural analyses under `research/`.

## Build and verification gates

```sh
# Rust build + tests (zero warnings, zero libpython)
RUSTFLAGS="-D warnings" cargo test --locked --release --manifest-path forge/Cargo.toml
RUSTFLAGS="-D warnings" cargo build --locked --release --manifest-path superalloy-cli/Cargo.toml --bin superalloy
otool -L superalloy-cli/target/release/superalloy | grep -i python && exit 1 || echo "OK: zero libpython"

# Rebuild PyO3 bridge after any edit to crucible / ingot / flux / quench
MACOSX_DEPLOYMENT_TARGET=27.0 maturin build --release --manifest-path crucible/Cargo.toml

# Python smelt preparation & core-boundary gate
uv run --python 3.12 pytest tests/preparation/ -W error
```
