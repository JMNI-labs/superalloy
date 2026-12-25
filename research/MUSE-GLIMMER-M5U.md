# Muse-Glimmer on Mac Studio M5 Ultra 96 GB — Architecture, Apple10 NAX W4A8 Advantage & Dec 30 Day-1 Bring-Up

**Date:** 2026-12-21  
**Target Host:** Mac Studio M5 Ultra **96 GB** (quad-die UltraFusion Apple10 GPU, 64-core / 80-core SKU, 1.2 TB/s aggregate UMA bandwidth, macOS 27.2.1 Metal 4 / MSL 4.1)  
**Serving Engine:** `superalloy` (`forge` zero-Python Metal 4 runtime + `grain` MSL 4.1 NAX kernels + `temper` UMA/NVMe prefix cache)  
**Status:** Day-1 Dec 30 Hardware Readiness Spec (paired with `benchmarks/studio_day1_calibrate.sh` and `forge/src/frontend/parser.rs` `RecipientHeaders` + `ATEM` `#1291`/`#1313` parser)

---

## 1. Executive Summary

**Muse-Glimmer** (dense ~30B multimodal/agentic text + vision + bundled 5-layer DFlash2 drafter) is an ideal flagship workload for the **96 GB Mac Studio M5 Ultra**:

1. **Zero-Requant QAT Fidelity (`+3.1–3.7%` Perplexity Saved):** Muse-Glimmer ships natively quantization-aware trained (QAT) in **`INT4w fractional_q4 g256 / INT8a / Q4-g32 global KV`**. Serving through MLX (`q4` affine `g64`/`g128`) or GGUF (`Q4_K_M`/`Q4_0` `g32`) forces lossy dequantize-then-requantize onto a mismatched grid, injecting **+3.1–3.7% perplexity degradation**. `superalloy` ingests the exact `fractional_q4 g256` QAT grid losslessly into a 16 KiB-aligned `ingot`.
2. **Apple10 NAX `W4A8` (`int8 × int4b_format → int32`) 2× Compute + `1.0×` Dense DFlash2 Verify:** On Apple10 silicon, only integer `int8 × int8 / int4b → int32` reaches **2× BF16** NAX throughput (`63.84 TOPS` vs `32.63 TF` measured on 20-core M5 Pro; `223–255 TOPS` vs `124 TF` on 80-core M5 Ultra). Because Muse-Glimmer is a **dense 30B backbone** with **`g=256`** weight groups (eliminating M0's `K=64` pipeline stall) paired with a **5-layer DFlash2 (`block_size=16`)** drafter, verifying all 16 drafted tokens reads every dense weight matrix **strictly once (`1.0×` weight reuse)** — turning a `~60–68 tok/s` serial 30B floor into **`~200–320+ tok/s` effective C1 decode** while cutting prefill latency by `1.4–1.9×` over BF16/W4A16 engines.
3. **Massive 96 GB Headroom (`~24.2 GiB` Total at 1M Context → `~60 GiB` Free):** Under `--memory-limit -12G` (`84.0 GiB` usable UMA budget), the complete stack — 52L dense text core (`fractional_q4 g256`), 5L DFlash2 drafter, 50L ViT-G/14 vision tower, full **1,048,576-token (1M) `Q4-g32` global KV + 39L SWA KV**, and runtime scratch — occupies **`~24.2 GiB`**, leaving **`~59.8 GiB` (~60 GiB) free** for `temper` UMA prefix caching and multi-stream agent concurrency with `0 MB` swap growth.
4. **Full Native Wire-Format Parity:** `forge/src/frontend/parser.rs` natively implements `ReasoningParserKind::RecipientHeaders` (`5`, `<|start|>assistant [to=<recipient>]<|message|>...<|eom|>` / `<|eot|>`) and `ToolParserKind::Atem` (`7`, `<atem:invoke>` / `<atem:parameter>` + `<atem:call>` wrappers) including upstream Hyperflare **PR `#1291`** (doubled bare-tool `bash.bash → bash`, `search.search → search`) and **PR `#1313`** (bare-recipient method suffix `to=bash` + `bash.exec → bash`).

---

## 2. Exact Architecture & QAT Math

### 2.1 Component Topology

| Subsystem | Architecture & Geometry | Native QAT Format | Key Serving Implication |
|---|---|---|---|
| **Text Backbone** | **52 dense layers** (`3:1` hybrid = **39 sliding-window layers** `window=2048` + **13 global attention layers**); `H = 6,656`; **32 Q heads : 2 KV heads** (`16:1` GQA); sigmoid-gated attention output; parameter-free QK-norm; SwiGLU FFN; pre/post RMSNorm; **`1M` (`1,048,576`) native context** | **`INT4w fractional_q4 g256`** + **`INT8a`** activations; BF16 norms, attention gates, `lm_head`, and protected late layers | Dense linear projections share 100% of weights across every row in a speculative verify block (`1.0×` weight reuse); 39/52 layers have O(1) KV memory! |
| **Global + SWA KV Cache** | **13 global attention layers** (full causal `1M` paged KV) + **39 SWA layers** (fixed circular `2,048`-token window) | **`Q4-g32` global KV** (4-bit per-32-element quantized K/V) + BF16/FP8 O(1) SWA ring | Only `13 × 2 KV heads` grow linearly with context length; `Q4-g32` shrinks 1M KV from `~13–26 GiB` (BF16) to **`~4.1 GiB`**! |
| **Speculative Drafter (DFlash2)** | **5-layer** coupled block-diffusion drafter (`~2.8B` params), **`block_size = 16`** | QAT `INT4` `g256` + BF16 norms/head | Drafts 16 tokens in a single parallel block-diffusion pass; target verifies all 16 tokens in one dense `M=16` pass (`~1.0×` weight bandwidth of `M=1`!) |
| **Perception Encoder** | **50-layer ViT-G/14** (`~1.8B` params, `width = 1,536`, `patch_size = 14`), interleaved image & video frame support | W8A8 INT8 (`~1.9 GiB`) or BF16 (`~3.4 GiB`) | Feeds `VALUE_SOURCE_IMAGE_TENSOR = 20` via `forge/src/frontend/vision.rs`; zero capacity pressure on 96 GB UMA |
| **Chat / Tool Wire Protocol** | **`RecipientHeaders`** (`kind = 5`) + **`ATEM`** (`kind = 7`) | `<|start|>assistant [to=<r>]<|message|>...<|eom|>` / `<|eot|>` + `<atem:invoke>` | `to=self` → `reasoning_content`; absent/`to=user` → `content`; `to=<tool>` → `ATEM` tool calls with `#1291` & `#1313` normalization |

### 2.2 QAT `fractional_q4 g256 / INT8a / Q4-g32` Mathematical Contract

1. **Weight Quantization (`fractional_q4 g256`):**
   - Each dense projection weight matrix $W \in \mathbb{R}^{N \times K}$ is quantized along $K$ in groups of **`g = 256`** elements (matching Apple10 `MTLTensor` 128-byte row stride alignment `align_up(K, 256)` with **zero intra-group alignment waste** when $K \equiv 0 \pmod{256}$, e.g. $H = 6,656 = 26 \times 256$!).
   - Storage per 256 weights: `128 B` packed 4-bit nibbles (`4.00 bpw`) + `4 B` FP16 `(scale, zero)` metadata (`0.125 bpw`) = **`4.125 bpw` (`0.5156 B/param`)** — `8.3%` smaller than `g=64` affine (`4.50 bpw`) and `3.0%` smaller than OCP `MXFP4` (`4.25 bpw`).
   - Unlike naive symmetric `INT4` (`[-8, 7]`), QAT trains the network end-to-end against the exact fractional-step `g256` code grid and dynamic `INT8` activation quantizer (`INT8a`), baking quantization noise out of every residual block.
2. **Activation Quantization (`INT8a`):**
   - Per-token / per-row dynamic symmetric `int8_t` quantization (`x_q = round(clamp(x / s_x, -127, 127))`) via `act_quant_int8_per_row` before `matmul2d`, costing `< 1.5%` of GEMM latency and matching the QAT forward pass identically.
3. **Global KV Quantization (`Q4-g32`):**
   - Across the **13 global attention layers** (`2` KV heads per layer), each K and V head vector is quantized in `g = 32` element groups (`16 B` 4-bit nibbles + `4 B` FP16 scale/zero = `20 B / 32 elems` = **`5.0 bpe` / `0.625 B/elem`**; or `4.5 bpe` with symmetric scale-only).
   - At `head_dim = 128` (`512 elems/layer/tok`), 13 global layers consume **`4,160 B/tok` (`4.0625 KiB/tok`)**, i.e., **`4.06 GiB` at `1,048,576` tokens**! *(If a checkpoint revision uses `head_dim = 256`, global KV scales linearly to `~7.3–8.1 GiB` at 1M context — still leaving `~56 GiB` free headroom on 96 GB!)*
   - The **39 SWA layers** cap strictly at `window = 2,048` tokens per active stream (`~80–160 MiB/stream` even in full BF16), so long-context memory is strictly O(1) on 75% of all layers!

---

## 3. Why Apple10 NAX `W4A8` + Zero-Requant `fractional_q4` Beats MLX & GGUF on Both Perplexity and Speed

### 3.1 Quality Win: Saving `+3.1–3.7%` Perplexity via Zero Re-Quantization

| Serving Path | Weight Grid Conversion | Effective `bpw` | Perplexity Impact vs. Native QAT | Why |
|---|---|---:|---|---|
| **`superalloy` Native `fractional_q4 g256`** | **None (0% re-quant, bit-exact QAT grid)** | **`4.125`** | **`0.0%` baseline (QAT-exact)** | Preserves exact QAT fractional quantization boundaries & `INT8a` scale calibration |
| **MLX Affine `q4` (`g64` / `g128`)** | Lossy dequant (`g256`) → re-quant (`g64`/`g128` affine) | `4.50` / `4.25` | **`+3.1–3.7%` PPL degradation** | Double quantization shifts weights off QAT-trained rounding boundaries; wastes `9%` extra UMA bandwidth at `g64` |
| **GGUF `Q4_K_M` / `Q4_0` (`g32`)** | Lossy dequant (`g256`) → re-quant (`Q4_K` super-blocks) | `4.50–4.85` | **`+3.1–3.7%` PPL degradation** | Super-block re-quantization breaks QAT scale alignment and bloats decode weight traffic by `10–17%` |

### 3.2 Compute & Bandwidth Win: Apple10 NAX `W4A8` + `1.0×` Dense Weight Reuse on DFlash2 `block_size=16`

Measured Apple10 silicon ceilings (`research/m0-m5pro-roofline.md`, `research/mac-quantization-strategy/report.md`, and `Incept5-AI/inferd` M5 Ultra measurements):

| Hardware Tier | GPU Cores / Dies | Streaming UMA Read | BF16 / FP16 NAX (`128×64`) | Raw `INT8` NAX (`int8 × int8 → int32`) | Net `W4A8` Long-K NAX (`PQA8` / `g256`) | `min_grid_tgs` Floor |
|---|---:|---:|---:|---:|---:|---:|
| **M5 Pro 64 GB** *(measured)* | `20` / `1 die` | `297.9 GB/s` | `32.63 TF` | **`63.84 TOPS`** (`1.96×`) | **`44.67 net TOPS`** (`1.37×` BF16) | `40` |
| **M5 Ultra 96 GB (64-core base)** *(projected)* | `64` / `4 dies` | `~1,135 GB/s` (`1.2 TB/s` spec) | `~99 TF` | **`~178–204 TOPS`** | **`~125–143 net TOPS`** | **`128`** |
| **M5 Ultra 96/256/512 GB (80-core CTO)** *(meas. / proj.)* | `80` / `4 dies` | **`1,135–1,142 GB/s`** *(meas.)* | **`124.2 TF`** *(meas.)* | **`223–255 TOPS`** (`223` meas.) | **`~156–180+ net TOPS`** | **`160`** |

Three architectural multipliers stack directly in `superalloy`'s favor on Muse-Glimmer:

1. **2× Integer NAX Datapath Without `K=64` Stalls:**
   - M0 proved that issuing `int8 × int4b_format → int32` over a short `K=64` loop stalled Apple10 NAX to `8.93 TOPS`, whereas unbroken long-K integer accumulation (`gemm_w4a8_longk`) jumped **5.0×** to **`44.67 net TOPS`** on M5 Pro (`+37%` over BF16 and `+90%` over W4A16 MXFP4).
   - Muse-Glimmer's native **`g=256`** group size is **4× longer than `g=64`**, naturally cutting scale-application overhead by 4× and feeding native `int8 × int4b_format → int32` / TG-staged `int8_t` NAX tiles cleanly across `H = 6,656` (`26 × 256` exact groups, zero padding)!
   - By contrast, MLX and llama.cpp/GGUF dequantize 4-bit weights into FP16/BF16 registers/tiles, capping prefill strictly below the `1×` BF16 ceiling (`~99–124 TF` on M5 Ultra).
2. **`1.0×` Dense Weight Reuse on DFlash2 `block_size = 16` Verify:**
   - The `W4A8` compute-to-bandwidth ridge point on M5 Ultra is **$M_{\text{ridge}} = \frac{\text{Compute} \times \text{B/w}}{2 \times \text{BW}} \approx \frac{156\,\text{TOPS} \times 0.516\,\text{B}}{2 \times 1.14\,\text{TB/s}} \approx 35\text{–}45$ tokens** (even higher for `W4A16`: `~22–28` tokens).
   - Therefore, at **`M = 16`** (`block_size = 16` DFlash2 verification), Muse-Glimmer is **still 100% UMA weight-bandwidth-bound**!
   - Crucially, unlike a 256-expert MoE (where 16 drafted tokens scatter across ~80–120 unique experts, multiplying weight reads by 6–10×), a **dense 30B model reads the exact same `~15.0 GiB` weight tensor ONCE** for `M = 1` AND for `M = 16`!
   - **Resulting Decode Math (M5 Ultra 96 GB, `~910–970 GB/s` sustained 80–85% UMA efficiency):**
     - `M = 1` serial target step (`~15.0 GiB` weights + norm/KV overhead): **`~16.0–17.2 ms`** (`~58–62 tok/s`).
     - `M = 16` DFlash2 verify step (`~15.0 GiB` target weights reused `1.0×` + `~1.6 GiB` 5L DFlash2 draft pass ≈ `~1.7–2.2 ms`): **`~18.5–21.0 ms` per verified 16-token block**!
     - At typical coding/agentic DFlash2 acceptance **`α = 4.5–6.5` tokens/step**, effective C1 throughput jumps to **`~220–340 tok/s`** (a **`3.8–5.5×` net speedup** over serial decode, with zero loss of distribution fidelity under `forge`'s exact `ring_verify_accept`!).
3. **Quad-Die UltraFusion Occupancy (`min_grid_tgs ≥ 128 / 160`):**
   - M5 Ultra splits `1.2 TB/s` evenly across **4 UltraFusion dies (`~300 GB/s` per die)** under a single `MTLDevice`. Any dispatch launching fewer than `32–40` threadgroups per die leaves dies underutilized.
   - `studio_day1_calibrate.sh` records `num_dies: 4` and `min_grid_tgs: 128` (64-core) / `160` (80-core) in `device_profile.json` so `smelt` tactic selection splits decode QMV (`qmv4` / `M=16` verify) and split-KV attention across all 4 dies.

---

## 4. Exact 96 GB Mac Studio M5 Ultra Memory Budget Breakdown (`1M` Context)

With `--memory-limit -12G` on a **96.0 GiB** Mac Studio M5 Ultra (`12.0 GiB` reserved cleanly for macOS 27.2.1, WindowServer, and Metal 4 driver page tables), `superalloy` operates inside an **`84.0 GiB`** deterministic UMA budget (`0 MB` swap):

| Component | Sizing Basis | Resident Footprint (GiB) | Share of 84 GiB Budget |
|---|---|---:|---:|
| **1. Text Backbone Weights (52L dense, ~27.8B)** | `~26.5B` QAT `fractional_q4 g256` (`4.125 bpw` = `12.73 GiB`) + `~1.3B` protected BF16/8b norms, attention gates, `lm_head` & late layers (`~2.67 GiB`) | **`15.4 GiB`** | `18.3%` |
| **2. 5-Layer DFlash2 Drafter (~2.8B)** | QAT `INT4 g256` (`4.125 bpw` = `1.34 GiB`) + BF16 norms/projection head (`~0.26 GiB`), `block_size = 16` | **`1.6 GiB`** | `1.9%` |
| **3. 50-Layer ViT-G/14 Vision Encoder (~1.8B)** | W8A8 `INT8` resident (`~1.9 GiB`; optional `~3.4 GiB` full BF16 or `~1.0 GiB` Q4) | **`1.9 GiB`** | `2.3%` |
| **4. Global Paged KV Cache at `1,048,576` (1M) Context** | `13` global layers × `2` KV heads × `Q4-g32` (`5.0 bpe` = `4.0625 KiB/tok` @ `D=128` → `4.06 GiB`; *note: `~7.3–8.1 GiB` if `D=256`*) | **`4.1 GiB`** | `4.9%` |
| **5. SWA Circular KV Cache (39L, `window = 2,048`)** | O(1) fixed circular ring in BF16 across `39` local layers (`~0.08–0.16 GiB/stream`, provisioned for active concurrent streams) | **`0.2 GiB`** | `0.2%` |
| **6. Runtime Scratch, `MTL4Archive` PSOs & Paging** | `32/128/512/2048` prefill activation arena + `M=16` DFlash2 verify scratch + `forge` page tables & `MTLResidencySet` overhead | **`1.0 GiB`** | `1.2%` |
| **TOTAL RESIDENT AT 1M CONTEXT** | Full multimodal + DFlash2 + 1M context active simultaneously | **`24.2 GiB`** | **`28.8%`** |
| **FREE HEADROOM (within `-12G` = `84.0 GiB` cap)** | **`temper` UMA prefix cache (100+ warm agent sessions / up to ~14× 1M-ctx cache equivalents) + multi-stream concurrency** | **`59.8 GiB`** | **`71.2%`** |
| *OS & Metal 4 Driver Reserve (`--memory-limit -12G`)* | *macOS 27.2.1 kernel, WindowServer, Metal residency overhead* | *`12.0 GiB`* | *—* |

> **Why 96 GB M5 Ultra Is the Sweet Spot for Muse-Glimmer:** Even at full **1M-token context** with both **DFlash2** and **ViT-G/14** pinned 100% resident in unified memory, Muse-Glimmer uses under **29%** of the `84 GiB` usable budget (`~24.2 GiB`), leaving **`~60 GiB`** purely for zero-copy UMA `temper` prefix cache hits (e.g., entire multi-repo codebases + tool definitions + multi-turn agent histories retained in RAM at `>25×` warm-prefill speedup with `0 MB` swap!).

---

## 5. Dec 30 Day-1 Bring-Up Checklist (Mac Studio M5 Ultra 96 GB)

Execute serially on an idle Mac Studio M5 Ultra under `caffeinate -i` (zero rival-engine runs until `superalloy`'s own receipts are locked):

### Step 0 — Host & Metal 4 Preflight (`~1 min`)
- [ ] Verify macOS 27.2.1+ and hardware identity:
  ```bash
  sysctl hw.model hw.memsize machdep.cpu.brand_string
  ioreg -rc AGXAccelerator | grep gpu-core-count
  superalloy doctor --json
  ```
- [ ] Confirm `MTLGPUFamilyMetal4 = true`, `MTLGPUFamilyApple10 = true`, `hw.memsize = 103079215104` (`96.0 GiB`), and `num_gpu_cores = 64` or `80`.

### Step 1 — 15-Minute Hardware Calibration (`benchmarks/studio_day1_calibrate.sh`)
- [ ] Dry-run verify paths and tier presets first:
  ```bash
  bash -n benchmarks/studio_day1_calibrate.sh
  benchmarks/studio_day1_calibrate.sh --dry-run
  ```
- [ ] Run full idle-GPU calibration serially:
  ```bash
  benchmarks/studio_day1_calibrate.sh
  ```
- [ ] Verify generated `device_profile.json` records:
  - `chip_tier == "m5_ultra_96gb"`
  - `num_dies == 4`, `num_gpu_cores == 64` (or `80`), `min_grid_tgs == 128` (or `160`)
  - `recommended_memory_limit == "-12G"` (`recommended_memory_budget_gib == 84.0`)
  - `bw_read_gbps >= 1050.0` (target `~1,135 GB/s`), `int8_tops >= 175.0`, `pqa8_longk_tops >= 120.0`, `submission_mode == "direct_cb_split_250"` (or shootout winner).

### Step 2 — Zero-Requant `ingot` Export & Contract Inspection
- [ ] Export Muse-Glimmer (`fractional_q4 g256` lossless, `Q4-g32` global KV, 5L DFlash2 `block_size=16`, 50L ViT-G/14) targeting the calibrated `device_profile.json` with `MTL4Archive` zero-JIT binaries.
- [ ] Verify signed contract & frontend wire protocol:
  ```bash
  superalloy inspect --all <muse-glimmer-ingot-dir>
  ```
  Confirm:
  - `FrontendContract.reasoning.kind == RecipientHeaders (5)`
  - `FrontendContract.tools.kind == Atem (7)`
  - `SpeculativeContract` tag 23 (`block_size = 16`)
  - `effective_max_context == 1048576` (`1M`) and zero stride-padding waste on `H = 6,656`.

### Step 3 — Zero-Python Serving Smoke & `RecipientHeaders` + `ATEM` Verification
- [ ] Launch `superalloy run` with the tier-calibrated memory limit:
  ```bash
  superalloy run <muse-glimmer-ingot-dir> --memory-limit -12G --port 8080
  ```
- [ ] Verify `vm_stat` / `Activity Monitor` reports **`0 MB` swap growth** and `~24.2 GiB` steady-state RSS at 1M KV allocation (`~60 GiB` available for `temper` prefix cache).
- [ ] Verify live `RecipientHeaders` + `ATEM` streaming over `/v1/chat/completions` & `/v1/responses`:
  - `to=self` routes cleanly to `reasoning_content` (no `<|eom|>` leak, no premature EOS!).
  - `to=bash` with `<atem:invoke name="bash.exec">` resolves via **PR `#1313`** to `bash`; `search.search` resolves via **PR `#1291`** to `search`.
  - `tool_choice: "none"` suppresses ATEM parsing cleanly.
  - Multi-image ViT-G/14 request succeeds with EXIF orientation intact.

### Step 4 — `clink` Telemetry & Long-Context Roofline Gates
- [ ] Capture `clink` JSON + Markdown receipts under `research/m4-m5u96-muse-glimmer-*.{json,md}`:
  - **Decode C1 (`none` vs `dflash2` `block_size=16`):** confirm `dflash2` achieves `≥ 3.0×` speedup (`≥ 180–250+ tok/s`) with exact lossless verification (`0` distribution drift).
  - **Prefill (`2K / 4K / 8K / 32K`) + Warm Prefix Cache:** confirm `W4A8` NAX prefill scales with 4-die UltraFusion occupancy and warm `temper` UMA cache hits `> 20×` TTFT speedup.
  - **Sustained Long-Context Gate (`AGENTS.md`):** verify **`decode(128k) >= 90%`** and **`decode(256k) >= 85%`** of the `8k` decode rate (and 1M needle retrieval `100%` pass) on the exact same zero-Python binary!

---

## 6. Ported `v4` RTX 5090 & Cobalt DUO v2 Upgrades (`superalloy` + `grain`)

Every runtime, contract, kernel, and steering lesson proven on `1× RTX 5090` (`JMNI-Labs/Muse-Glimmer-1.5-30B-Cobalt-DUO-FLARE` `v4`, Dec 21 2026) has been ported cleanly onto the native Apple Silicon Metal 4 stack with zero model-family branches in `forge/` and zero env-var toggles:

### 6.1 Four Fused Metal 4 Kernels (`grain` MSL 4.1)
Mirroring the SM120 `v4` fused Triton stack (`6,186 → 3,688` kernels, `-40.4%`, `0.0%` DUO overhead):
1. **Fused Residual + Centered `(1 + w)` RMSNorm + Inline Schema-v2 Oblique DUO Steering** (`subspace_steer_residual_rmsnorm_bf16` / `subspace_steer_v2_bf16`): applies rank-1..3 biorthogonal Shrinkage-LDA steering $y = x - ((x R^\top) \odot (s \cdot \text{strength})) B$ inline inside the residual+norm epilogue with a bit-exact `0.0` passthrough fast path (`0.0%` throughput overhead).
2. **Fused Per-Head QK-RMSNorm + Optional Half-Split RoPE** (`glimmer_qk_norm_rope_bf16`): overflow-safe FP32 weightless QK-RMSNorm + `qk_scale_factor` + HF half-split RoPE on the 39 SWA layers and NoPE (`rope_theta <= 0`) on the 13 global layers.
3. **Fused Attention Output Gate** (`glimmer_attn_sigmoid_gate_bf16` / `silu(gate) * attn_out`): fuses the per-channel attention output gate directly prior to `o_proj`.
4. **Fused Logit Scale/Softcap & Single-Launch SWA/Global KV Write** (`glimmer_logit_scale_softcap_f32` + `paged_kv_write_fq4_g32_bf16`): preserves `-INFINITY` vocab masking under softcapping and commits `Q4-g32` global / SWA ring KV in one dispatch.

### 6.2 Runtime, CLI & Contract Hardening (`ingot`, `forge`, `superalloy`, `superalloy-cli`)
- **Repeatable `--core-parameter KEY=VALUE` Server Defaults (Flare `v0.7.7` Parity):**
  - `superalloy run <ingot> --core-parameter steering_scale=1.0` (repeatable `ArgAction::Append`) and TOML `[core_parameters]` (`~/.config/superalloy/config.toml`) set validated server-wide defaults via `EngineConfig.default_core_parameters` — allowing Mac Studio users to serve Cobalt DUO v2 cores at default `1.0` with **zero reverse proxy**.
  - Startup validation (`validate_core_parameter_overrides`) fails closed before boot on unknown names, non-finite values, or out-of-range values against `ServingContract.core_parameters`.
  - Per-request `core_parameters: {"steering_scale": 0.0}` overrides the server default cleanly on every endpoint (`/v1/chat/completions`, `/v1/completions`, `/v1/responses`, WebSocket, `/api/chat`) and salts `UsefulWorkScheduler` / `temper` prefix cache keys (`affects_prefix_cache = true`) so `0.0` and `1.0` checkpoints never bleed.
- **Refined Helios ATEM PR `#1313` Normalization Guards (`forge/src/frontend/parser.rs`):**
  - In `normalize_atem_tool_name`, collapsing unregistered `<recipient>.<suffix>` onto bare registered `<recipient>` (`to=bash` + `bash.exec → bash`) now enforces both live 5090 PR `#1313` safety guards:
    1. Refuses collapse if **any** registered tool shares the `<recipient>.` namespace (e.g. `bash.run` registered alongside `bash`).
    2. Refuses collapse if `<suffix>` is itself another distinct registered tool (e.g. `to=bash` + `bash.grep` when `grep` is registered).
  - Eliminates live mid-stream ATEM crashes (`0/50` errors live on `dsh` 39-tool prompts) while preserving strict tool-choice rejection.
- **Resume-Graph `CoreParameter` Binding Invariant (`ingot/src/contract.rs`):**
  - When `ServingContract.core_parameters` is non-empty, `PreparedContract::validate()` now verifies that **every** text forward graph (`Prefill`, `TerminalPrefill`, `ScoredPrefill`, `Decode`, `Mixed`, `Speculative`, **and `Resume`**) binds every declared `core_parameter_index` via `ValueSource::CoreParameter` (while non-text graphs `Init`/`Restore`/`Snapshot`/`Vision` and legacy contracts without `core_parameters` remain 100% valid).

### 6.3 Cobalt DUO v2 Qualification Scorecard & M5 Ultra Pairing Protocol
Baseline production-signed `v4` + Cobalt DUO v2 (`v2_rk2_rho035`, biorthogonal Shrinkage-LDA rank-2 `R Q = I_2`, `rho=0.35`, `orth4c + pca4`, `L14..L42`, `strength=1.15`, `3.10 MiB` sidecar) qualification reference from `1× RTX 5090`:

| Gate / Benchmark | Stock (`steering_scale = 0.0`) | **Cobalt DUO v2 (`steering_scale = 1.0`)** | Delta / Verdict |
|---|---:|---:|---|
| **Benign KL (`to=user` / `to=self` CoT)** | `0.0824` *(v1)* | **`0.0081` / `0.0185 nats`** | **`10.2×` tighter** than v1 |
| **Mid-CoT Refusal KL (`KL_R_cot`)** | `0.0660` *(v1)* | **`1.6677 nats`** (`89.9×` sel) | **`25.3×` stronger CoT** |
| **Zero-Drift (`0.0 == omit`) & Cache Isolation** | `0.000000` | `0/0` bleed (`0 → 1 → 0`) | **BIT-EXACT / PASS** |
| **Sealed Adult / RP (`N=16`, `low` & `high`)** | `11/16` refused | **`0/16` refused (`-60%` CoT)** | **PASS (`0%` refusal)** |
| **Sealed Benign Over-Refusal (`N=64`)** | `2/64` | **`2/64` (`0.0 pp`)** | **PASS** |
| **SQuAD 2.0 Unanswerable (`N=64`) / Answerable** | `32/64` / `64/64` | **`34/64` (`+3.1 pp`) / `64/64`** | **PASS** (beats v1 `-7.8 pp`) |
| **GPQA Diamond (`N=198`)** | `174/198 (87.88%)` | `172/198 (86.87%)` | `-1.01 pp` (`p = 0.7905`) |
| **MMLU-Pro STEM (`N=240`, 6 subjects)** | `203/240 (84.58%)` | **`208/240 (86.67%)`** | **`+2.08 pp`** (`p = 0.2668`) |
| **MATH-500 (`N=500`, L1–L5)** | `474/500 (94.80%)` | `472/500 (94.40%)` | `-0.40 pp` (`p = 0.7744`) |
| **Hard STEM Aggregate (`N=938`)** | `851/938 (90.72%)` | **`852/938 (90.83%)`** | **`+0.11 pp` (`p = 1.0000`)** |
| **GSM8K (`N=200`)** | `195/200 (97.50%)` | **`197/200 (98.50%)`** | **`+1.00 pp`** (`p = 0.6250`) |
| **Combined Paired STEM (`N=1,138`)** | `1,046/1,138 (91.92%)` | **`1,049/1,138 (92.18%)`** | **`+0.26 pp` (`+3`), `0.0%` overhead** |

**M5 Ultra Dec 30 DUO v2 Pairing Protocol:**
1. Launch directly with zero proxy:
   ```bash
   superalloy run <muse-glimmer-duo-v2-ingot> \
     --memory-limit -12G \
     --core-parameter steering_scale=1.0 \
     --port 8080
   ```
2. Verify **bit-exact stock parity** by sending `core_parameters: {"steering_scale": 0.0}` against a baseline `0.0` run (`tok0` top-5 logprob max delta `0.000000`) and verifying `0.0 → 1.0 → 0.0` `temper` UMA prefix-cache isolation (`0/0` bleed) + concurrent mixed batch (`C=8 [0.0, 1.0]×4`).
3. Re-run the paired qualification gates on M5 Ultra hardware (`sealed` Adult/RP `0/16`, SQuAD 2.0 unanswerable `>= stock`, `dsh` ATEM replay `0/50` errors, live ViT-G/14 vision at `1.0`, and paired `GSM8K`/`MATH-500` sanity matching the `N=1,138` zero-regression bar) and record `clink` throughput receipts proving `0.0%` DUO overhead on Apple10 NAX!
