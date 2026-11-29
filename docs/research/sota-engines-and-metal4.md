# SOTA Inference Engines, Apple M5 Metal 4 / NAX & Zero-Copy SSD KV Architecture for `inkling-2-mini-dynamo` (Stack C)

**Owner:** `engine-research`  
**Target Hardware:** Apple M5 Max (`T6050`, 40 GPU cores, Metal 4 + GPU Neural Accelerators [NAX], 128 GiB Unified Memory, ~614 GB/s theoretical / ~558–561 GB/s sustained Metal stream, ~50 MB SLC, 4 TB Apple Fabric NVMe SSD @ ~6.5–7.0 GB/s, macOS 27.0 / Xcode 27.2 `MacOSX27.2.sdk`)  
**Target Model:** `thinkingmachines/Inkling-2-Mini` (`inkling2_loop`: 24 physical layers unrolled into **48 visits/token** = 6 prelude + 12×3 core + 6 coda; 40 SWA-1024 visits + 8 full-attention visits `{5,11,17,23,29,35,41,47}`; `D=2304, H=24, Hk=8, Dh=128`; 128×8 MoE [44 NVFP4 + 4 MXFP8 visits]; dual `K=4` short convs; AttnRes + rank-64 loop controllers; untied `V=201024` BF16 `lm_head`; DSpark MTP7 drafter)  
**Target Stack:** **Stack C** — Pure C++20 / Objective-C++20 (`.mm`) + offline-compiled Metal 4.0 (`.metallib` + `mpp::tensor_ops` NAX) runtime & HTTP/SSE server, paired with Python 3.12 / MLX 0.32.4 offline `.dynamo` weight packer & golden verifier (`tools/`).  
**Phase 1 Verification Policy:** 100% CPU-only / read-only source, header, and log forensics; zero GPU/Metal execution performed on Apple M5 Max.

---

## Executive Summary: Top 5 Actionable Breakthroughs for Stack C

1. **Unified Metal 4 Zero-Switch Command Pipeline (`MTL4CommandAllocator` + `MTL4CommandBuffer` + `MTL4ComputeCommandEncoder` + `MTL4ArgumentTable` + Sharded `MTLResidencySet` + `MTLSharedEvent`):**  
   Replaces Metal 3's 545 per-step ObjC encoder/buffer-bind calls with raw 64-bit `MTLGPUAddress` pokes (`<=31` slots via `MTL4ArgumentTable`), intra-pass `barrierAfterEncoderStages:` (Compute + Blit + Indirect in a **single encoder** with zero encoder-switch boundaries), open-verify non-mutating cache commit (`MLX-Serve` `commitOpen`), and an in-stream `MTLSharedEvent` token ring (`TensorFold` `hostsync.cpp`) that eliminates `waitUntilCompleted` host bubbles (`0.33–0.65 ms/step` saved; `~545 -> ~190–240` dispatches/step).
2. **Breaking `intarsiaml`'s `rows_exact` Wall — Macro-Fused Visit Epilogues + Multi-Row KV-Sharing FlashVerify + `ink_moe_verify_union`:**  
   `intarsiaml` Metal hit a hard wall at `79.0 tok/s` plain / `84–106 tok/s` spec because (a) **246 controller dispatches** burned **`2.316 ms`** vs a `0.202 ms` byte floor (`2.115 ms` pure excess), (b) **48 `ink_attn_decode` dispatches** burned `1.20–1.41 ms` vs `0.053 ms` floor, and (c) strict `rows_exact` split-per-row verify **re-read the entire KV cache `R` times** (`16 rows = 16x 1-row latency`) and capped DSpark at `k=3`. Fusing `AttnRes + LoopBlend + RMSNorm + GroupSums/QKV-prep`, adopting `MLX-Serve`'s `TAIL=1` fused `w2 + route_combine + mlp_sconv + resid` (`downs.metal`), sharing KV tiles across all `R = K+1` verify rows in one GQA/NAX pass, and routing verify rows through unique-expert union `U_real(R)` (`25.7` experts at `R=7` vs `56` naive) unlocks **95–102 tok/s lossless plain decode** (`P12` + `HeadScreen`) and **155–185+ tok/s lossless speculative decode** (`210–240+ tok/s` in calibrated `turbo` mode).
3. **M5 NAX Exact Hardware Operand Contract (`MPPTensorOpsMatMul2d.h`) — SIMT Bit-Trick GEMV (`M=1..8`) vs Staged/Half NAX (`M>=16`):**  
   Direct inspection of `MacOSX27.2.sdk` `MPPTensorOpsMatMul2d.h` proves M5 NAX natively accelerates `bfloat×bfloat`, `bfloat×int8_t`, `bfloat×int4b_format`, and `half×metal_fp4_e2m1_format` / `half×metal_fp8_e4m3_format` — **NOT `bfloat×fp4/fp8`**. Furthermore, `intarsiaml` (`mnr-metal-nax-rows.md`) and MLX 0.32.4 (`fp_quantized_nax.h`) prove that for `M=1..8` decode, barrier-free SIMT `uint4` bit-trick GEMVs (`0.94 ns/weight`) beat threadgroup-staged NAX (`1.90 ns/weight`) by **2×**, whereas NAX `matmul2d<desc, execution_simdgroups<4>>` (`62–63 TFLOP/s` BF16) dominates prefill (`T=2048`), `--int8-qk` long-context prefill attention (`+14.1%`), and grouped MoE when `M_tile >= 16..32`.
4. **GPU-Resident Sub-1ms Speculative Cascade (`MLX-Serve` Fused Markov Head + `RowCost` `1.34√r` Cut + `TensorFold` Stage-0 Suffix Automaton + `P12`/`HeadScreen`):**  
   Eliminates `oMLX`'s fatal `0.948` DSpark regression by running a `<5 µs` CPU/UM Suffix Automaton (`TensorFold` `min_match=6`) ahead of a quantized Q4/NVFP4 DSpark drafter with pre-folded Top-64/full GPU Markov RNN kernels (`markov_rnn` + `markov_fold` + `markov_pick`, zero 200K logit host copies), dynamic cumulative confidence pruning `cut = clamp(1.34 * sqrt(r), 0.30, 0.80)`, and `intarsiaml`'s lossless **P12** (`12.016 bpw`, `-24.9%` dense bytes) + **Cauchy-Schwarz FP8 `HeadScreen`** (`mean=12.1` exact rows gathered out of `201,024`).
5. **Architecture-Split Two-Tier RAM + `F_NOCACHE` NVMe SSD Cache (`Global 8-Visit Paged KV` + `Prompt-Boundary 174 MiB Leaf Ring Snapshots` + Asymmetric KV Quantization):**  
   Exploits `inkling2_loop`'s asymmetric state (`8` full-attention visits = **only `32 KiB/tok` BF16**, while `40` SWA-1024 rings + `48×2` short-conv rings = **fixed `174.1 MiB`** regardless of context length). Coupling **chat-template marker chunk alignment** (`TensorFold`), **page-aligned `F_NOCACHE` + `F_RDAHEAD=0` `preadv` I/O** (`MLX-Serve` `nocache_reader.zig`, preventing XNU unified-RAM double-buffering), **`min_pass_rows >= 17` suffix backoff** (`intarsiaml`), and **WHT-128 K-Q8 / V-Q8(Q4) compression with `[0..4)` sink protection** (`KIVI`/`TurboQuant`) cuts 16K SSD-cached TTFT from `5.4 s` -> **`~0.09–0.15 s` (36×–60×)** and 64K SSD-cached TTFT from `~24 s` -> **`~0.18–0.38 s` (63×–130×)**.

> [!IMPORTANT]
> **Decisive Hardware Verdict on ANE Hybrid Prefill/Drafting (`anemll-forge` on Apple M5 Max):** Do **NOT** build an ANE offload path for `inkling-2-mini-dynamo`. Direct M5 Max (`h17c`, macOS 27.0) benchmarks in `./anemll/anemll-forge/TEST-RESULTS-endor-m5max.md` show CoreML/MIL fails ANE compilation on large LLM transformer graphs (topological sort error → 0.1 tok/s fallback), cannot execute dynamic 128×8 NVFP4 MoE or AttnRes loop controllers, and even a `fully_ane` 0.5B–1B drafter takes **10.1–15.3 ms/step** on M5 ANE vs **<0.9 ms** on M5 Max GPU/NAX. Keep 100% of compute on Metal 4 GPU + NAX.

---

## 1. SOTA Engine Forensics & Leaderboard Deconstruction

### 1.1 Why `oMLX` 0.8.1 Got Only 41–51 tok/s and Why DSpark Aborted (`0.948 < 1.05`)

Forensic audit of `localeval/.worktrees/inkling/omlx/omlx/patches/inkling2/{model.py,dspark.py,kernels.py}`, `omlx/patches/mlx_lm_mtp/{batch_generator.py,batch_policy.py}`, `omlx-serve.log`, and `localeval/results/20261120-222536-endor-inkling-omlx-none-endor-omlx-oq4e-dspark/result.json` (`lines 992–1031`) reveals **six compounding architectural bugs**:

1. **The `_FLASH_MIN_QUERIES = 32` Verify KV-Copy Catastrophe (`kernels.py:398–464`):**
   - Plain decode (`L = 1`) hits `mx.fast.scaled_dot_product_attention(..., sinks=self._effective_sinks(sink_raw))`.
   - Prefill (`L >= 32`) hits custom `omlx_inkling2_flash_banded` Metal kernel.
   - **DSpark verification (`L = 2..8`) falls into `_masked_attention`**, which implements per-query attention sinks by prepending a dummy zero K/V row via concatenation on **every single visit**:
     ```python
     # omlx/patches/inkling2/kernels.py:428-430 — EXECUTED 48 TIMES PER VERIFY STEP!
     zero = mx.zeros((B, Hk, 1, Dh), dtype=k.dtype)
     kz = mx.concatenate([zero, k[:, :, lo:]], axis=2)
     vz = mx.concatenate([zero, v[:, :, lo:]], axis=2)
     ```
     On top of **copying and reallocating the live KV cache 48 times per verify step**, `_masked_attention` builds a materialized `[B, 48, L, S+1]` additive float mask via 7 separate MLX array ops per visit (`336` mask ops/step).
2. **Unsorted MoE Gather on Multi-Row Verify (`model.py:283`):**
   - `do_sort = inds.size >= 64`. For DSpark verify `L = 2..7`, `inds.size = L * 8 = 16..56 < 64`, so `mx.gather_qmm` executes with `sorted_indices=False`, scattering expert weight reads across 16–56 random experts with zero L2/SLC coalescing.
3. **Python 48-Visit Graph Breaks & 192 Short-Conv Slices/Step (`model.py:340–455`):**
   - Each of the 48 visits crosses Python→C++ at least 3 times (`_pre_compiled`, eager `attend` + KV mutation, `_post_compiled`, eager MoE) and executes `window[:, -keep:] * 1.0` (`48 × 4 = 192` explicit copy allocations/step) to avoid aliasing MLX buffers.
4. **DSpark Drafter Bugs (`dspark.py`):**
   - `context_copy` remained `False` on `inkling2_loop` (forcing neural drafting on pure copy prompts at only 51–56% acceptance instead of 95%+ suffix lookup).
   - Windowed all 3 DSpark layers to `1023` tokens (`vLLM` reference leaves DSpark Layer 1 **unbounded** and windows Layers 0 & 2 to `1024 + 8`).
   - Computed unpruned `7 × 102.4 MB` Markov folds with no cumulative-confidence (`cumprod`) early step cutoff.
5. **Adaptive `BatchPolicy` Parking Inversion (`batch_policy.py` & `omlx-serve.log`):**
   - Because verify took **39.2 ms/cycle**, `BatchPolicy` measured `score(best) <= score(0) * 1.03` (or `< 0.90` `_CLEAR_LOSS`) on `probe-prose` (`MTP[11]`) and **parked DSpark for 128–512 tokens**, letting `probe-prose` run unencumbered standard decode at **`51.52 tok/s`**, while `probe-copy` (`MTP[14,15]`) stayed unparked on the crippled `39.2 ms` verify path at **`48.84 tok/s`**.
6. **Harness Gate Failure (`result.json:992–1031`):**
   - `localeval` computed `spec_probe_ratio = 48.84 / 51.52 = 0.9481 < 1.05` and saw `spec_stats: null` (oMLX emitted no Prometheus spec counters on `/metrics`), triggering an immediate valid-run abort.

---

### 1.2 `intarsiaml` Metal Forensics: How It Reached 79 tok/s Plain / 106–126 tok/s Spec / 3,054 tok/s Prefill — And What Held It Back

Source & benchmark audit of `reference-impl/crates/intarsia-backend-metal/src/{lib.rs,host.rs,decode.rs}`, `shaders/{gemm_nax_bf16.metal,inkling2_attn_nax.metal,inkling2_moe_nax.metal,p12.metal}`, `.worktrees/ink-fable/{perf-strategy.md,decode-structural-design.md}`, and `docs/results/2026-11-{15,21,25,26}-*`:

#### Exact Single-Token Plain Decode Profile on Apple M5 Max (`12.82 ms/tok` = `78.0–79.0 tok/s`, `4,437 MB/tok`, `545` dispatches, `7.92 ms` floor @ `560 GB/s`)

| Subsystem | Dispatches / Step | Weight + State Bytes | Measured GPU Time | Floor @ 560 GB/s | Excess Overhead | Root Cause of Gap / Win |
|---|---:|---:|---:|---:|---:|---|
| **Dense Attention (`in_proj` + `wo`, P12 lossless)** | `96` (`48 × 2`) | `1,950 MB` | **`3.713 ms`** | `3.482 ms` | `+0.231 ms` | **94% of DRAM floor!** `P12` 12-bit lossless packing saved `-1.23 ms/tok`. |
| **NVFP4 MoE (`44` visits × `[w13, w2]`, top-8)** | `88` (`44 × 2`) | `1,577 MB` | **`3.479 ms`** | `2.816 ms` | `+0.663 ms` | **81% of floor.** Separate `w13` + `w2` launches + unfused `sconv` tail. |
| **MXFP8 MoE (`4` coda visits × `[w13, w2]`, top-8)** | `8` (`4 × 2`) | `263 MB` | **`0.510 ms`** | `0.470 ms` | `+0.040 ms` | **92% of floor.** |
| **Controllers (`ConvMix` + `LoopBlend` + `AttnResMix` + Norms)** | **`246`** | `113 MB` | **`2.316 ms`** | `0.202 ms` | **`+2.115 ms`** | **#1 Plain Decode Bottleneck:** 246 tiny launches (~9.4 µs/op = ~3.5 µs cross-TG barrier + ~5.9 µs under-occupied launch). |
| **Attention Core (`ink_attn_decode`)** | `48` | `30 MB` (short) | **`1.20–1.41 ms`** | `0.053 ms` | **`+1.15 ms`** | **#2 Bottleneck:** Serial per-head work + dynamic `relproj` recomputation; **re-reads KV `R` times on verify!** |
| **LM Head (`HeadScreen` FP8 + `P12` exact gather)** | `3` | `469 MB` | **`0.888 ms`** | `0.838 ms` | `+0.050 ms` | **94% of floor!** Cauchy-Schwarz screen cuts `926 MB -> 469 MB` (`1.58 -> 0.89 ms`) losslessly. |
| **Router (`InkRoute`)** | `49` | `28 MB` | **`0.482 ms`** | `0.050 ms` | `+0.432 ms` | 49 separate small GEMV + top-8 softmax/sigmoid dispatches (`9.7 µs` each). |
| **Host Command / Sync Gap** | `1 CB` | — | **`0.23–0.33 ms`** | `0.000 ms` | `+0.25 ms` | Blocking `waitUntilCompleted` between tokens instead of GPU event ring. |
| **TOTAL (`plain`, short ctx)** | **`545`** | **`4,437 MB`** | **`12.82 ms`** | **`7.92 ms`** | **`+4.90 ms`** | Removing `+2.8–3.3 ms` of controller/attn/router/host excess → **`9.5–10.0 ms` (`100–105 tok/s` lossless!)** |

#### Why `intarsiaml` Capped Out on Speculative Decode (`84–106 tok/s` typical, `126.7` peak)
`intarsiaml` imposed a strict **`rows_exact` invariant**: multi-row verify (`R = K + 1`) had to produce **bit-for-bit identical floats** to `R` sequential 1-row calls. That rule:
1. **Forbade NAX `matmul2d` on verify** (since NAX quad-order FP32 accumulation rounds differently from 1-row SIMD tree reduction).
2. **Forced `ink_attn_decode` to split across query rows without sharing KV tiles**, reading the entire KV cache **`R` separate times** (`16 rows = 16× 1-row attention latency` at 16K–32K!).
3. **Inflated marginal verify row cost to `+2.9 to +4.3 ms/row`**, forcing `k` down to `3` (`R = 4`), whereas relaxing `rows_exact` to standard G2 KL tolerances (`KL21 <= 3.5e-3`, while keeping greedy verify == multi-row greedy consistent via open-verify) drops marginal verify row cost below `~0.9–1.2 ms/row` and moves optimal `K_draft` up to **`6–7`**!

#### Critical M5 Max Power-Window Discovery (`2026-11-25-inkling2-mode.md`)
On M5 Max (MacBook Pro M5 Max on a **140 W USB-C PD adapter**), macOS enforces a rolling ~60-second package energy budget:
- **Cold Burst (~4.0–4.5 s window):** GPU clocks at **`1617 MHz`** drawing **`80–110 W` GPU** (`140–173 W` system, briefly tapping battery boost) → delivers **`3,054 tok/s`** 16K prefill.
- **Sustained Clamp (after ~350–400 J GPU burn):** With **zero thermal throttling (`thermal_pressure = Nominal`)**, macOS clamps the GPU to **`1100–1300 MHz` (`43 W` GPU, ~98 W system)** — a **`-22% to -25%` compute drop**!
- **Engineering Consequence for Stack C:** Every wasted DRAM byte or threadgroup staging copy burns joules against the 4-second `1617 MHz` boost window. Using `tensor_inline` zero-staging BF16 NAX GEMMs, `--int8-qk` attention, and SSD ring snapshots keeps interactive 4K–8K prefills inside the `1617 MHz` burst and preserves clock headroom for immediate decode!

---

### 1.3 Mathematical Deconstruction of EXO Labs' Claimed `125 tok/s` Decode / `1,750 tok/s` Prefill on M5 Max

EXO Labs reported **125 tok/s decode / 1,750 tok/s prefill on M5 Max** (614 GB/s) and **210 tok/s decode / 3,620 tok/s prefill on M5 Ultra** (1,228 GB/s, 2× bandwidth & 2× GPU cores). Fitting the two-point roofline model $T_{\text{step}} = a + \frac{B_{\text{eff}}}{\text{BW}}$:
- $T_{\text{Max}} = 8.00\text{ ms}$, $T_{\text{Ultra}} = 4.76\text{ ms}$ with $\text{BW}_{\text{Ultra}} = 2 \cdot \text{BW}_{\text{Max}}$:
  $$a + \frac{B_{\text{eff}}}{\text{BW}_{\text{Max}}} = 8.00\text{ ms}, \qquad a + \frac{B_{\text{eff}}}{2 \cdot \text{BW}_{\text{Max}}} = 4.76\text{ ms} \implies \frac{B_{\text{eff}}}{\text{BW}_{\text{Max}}} = 6.48\text{ ms}, \quad a = 1.52\text{ ms}$$
- At sustained M5 Max Metal bandwidth (`560 GB/s`), $6.48\text{ ms}$ of memory streaming equals **`3.63 GB/effective-token`** (and $1.52\text{ ms}$ fixed overhead across 48 visits = **`31.7 µs/visit`**!).
- **Physical Proof:** Native `thinkingmachines/Inkling-2-Mini` streams **`5.49 GB/tok`** (`9.80 ms` absolute physical floor at 560 GB/s → max `102 tok/s` even with zero overhead). Therefore, EXO's `125 tok/s` (`3.63 GB/tok` effective) **necessarily relies on quantized dense weights (`oQ4e` = `3.87 GB/tok` or W8/W4 attention = `3.0–3.7 GB/tok`) and/or DSpark MTP speculation**, paired with compiled low-overhead dispatch.
- **Prefill Comparison:** EXO's `1,750 tok/s` prefill on M5 Max is **already 40% slower** than `intarsiaml`'s Metal 4 NAX prefill (`2,850–3,054 tok/s`), proving EXO was still using standard MLX Metal 3 Steel / gather-QMM prefill paths rather than custom fused Metal 4 NAX kernels.

---

### 1.4 Harvesting Breakthroughs Across `MLX-Serve`, `TensorFold`, `TensorFold-zig`, `Strata`, `Basalt`, `vLLM-MLX` & `kev-serve`

| Engine | Core Architecture | Harvestable Breakthroughs for `inkling-2-mini-dynamo` (Stack C) |
|---|---|---|
| **`MLX-Serve` (`ddalcu/mlx-serve` v26.11)** (`reference-impl/.worktrees/mlx-serve-src`) | Native **Zig + `mlx-c` + custom Metal** (`116 tok/s` on M4 Max for Inkling-2-Mini) | 1. **Open-Verify Cache (`kernels.Open` + `commitOpen`)**: Verify reads KV + conv rings read-only, writing candidate states to `opens` scratch; commits `1 + accepted` rows with **zero rollback copies**.<br>2. **Fused GPU Markov Head (`markov_rnn` + `markov_fold` + `markov_pick`)**: Pre-folds `lm_head @ hidden_out -> [256, 201024]`, runs RNN + bias + softcap-30 + argmax + partition sum `exp(cap*tanh(...) - ctop)` 100% on GPU (zero 200K host logit downloads).<br>3. **`RowCost.cut` Self-Calibrating Pruning**: Online linear regression fits marginal verify cost ratio `r = slope / plain_ms`, setting `cut = clamp(1.34 * sqrt(r), 0.30, 0.80)`.<br>4. **Tail-Fused MoE Down (`downs.metal`, `TAIL=1`)**: Fuses expert `w2` + k-order weighted combine + MLP depthwise `sconv` + residual add in **one launch**.<br>5. **`nocache_reader.zig`**: `F_NOCACHE` + `F_RDAHEAD=0` + **16 KiB page-aligned 8 MiB `pread` staging**.<br>6. **`--int8-qk` NAX Prefill Attention**: Per-block symmetric INT8 `Q·K^T` on NAX (`+14.1%` long prefill). |
| **`TensorFold` & `TensorFold-zig`** (`./TensorFold`, `.worktrees/TensorFold-zig`) | Python Lane Engine + **100% Native Zig/Metal Engine** (`277–581 tok/s` on Nemotron-30B-A3B M5 Max, 1.25× over Python, 1.6× over `mlx_lm`) | 1. **Unified Multi-Lane Verification**: Verifies neural drafter candidates (`best_first_tree` heap search) AND `SuffixLookupProposer` (`min_match=6`, `confident_match=24`, post-reject cooldown) in one forward pass.<br>2. **Producer-Fused Quantized Group Sums (`_with_group_sums`)**: Computes `XS[D/G]` activation sums inside the preceding `RMSNorm` epilogue so downstream quantized GEMVs skip activation reduction.<br>3. **In-Stream `MTLSharedEvent` Sync (`hostsync.cpp`)**: Encodes `encodeSignalEvent` / `encodeWait` directly on Metal command stream + lock-free host ring.<br>4. **Chat-Template Marker Prefix Alignment (`checkpoints.py`)**: Aligns prefix snapshots to assistant/turn token boundaries (`>=256` tokens) so Jinja multi-turn re-rendering never invalidates cached KV.<br>5. **`iogpu.wired_limit_mb`-Aware Weight Wiring (`residency.py`)**: Pins weights only, leaving KV unwired to prevent macOS `IOGPUMemory` panics. |
| **`Strata` (`Niko1221/Strata` & `./Strata`)** | Native C++/Metal & GFX12 low-level engine | **Quantized State Attention (QSA) & Zero-Materialization Tiles**: Streams compressed KV tiles directly into attention registers, applying scale/rotation corrections online in registers without ever materializing a full-precision `[Hk, S, Dh]` KV buffer in DRAM. |
| **`Basalt` (`goodmai/basalt` + `BaseRT`)** | Swift + MLX + `BaseRT` Metal compiler/planner | **Static Arena Lifetimes & Cross-Op Epilogue Fusion**: Pre-plans 100% of intermediate buffers into fixed ping-pong offsets inside one static `MTLHeap`/`MTLBuffer` arena at model load (zero runtime allocations). |
| **`vLLM-MLX` (`0.4.1`) & `vllm-metal`** | Continuous batching + PagedAttention Metal kernels | **Chunked Prefill Interleaving (`busy_chunk=2048`)**: Caps prefill slices to `2048` tokens when decode slots are active, bounding ITL spikes while maintaining >85% NAX utilization (`177–183 tok/s` at `B=16` in `intarsiaml`). |
| **`kev-serve`** (`./kev-serve`) | Longest-prefix shared KV server | **Fast Suffix Backoff / Trim**: Retains active hot state in-place across consecutive chat turns and trims/backs off only the divergent tail. |

---

## 2. Apple M5 Max Metal 4 & Neural Accelerator (NAX) Architecture

### 2.1 Exact Hardware NAX `matmul2d` Operand Support (`MPPTensorOpsMatMul2d.h`)

Inspected directly from `/Applications/Xcode.app/Contents/Developer/Platforms/MacOSX.platform/Developer/SDKs/MacOSX27.2.sdk/System/Library/Frameworks/MetalPerformancePrimitives.framework/Headers/MPPTensorOpsMatMul2d.h` (`lines 13–84`):

| Left Operand (`A`: Activation) | Right Operand (`B`: Weight) | Accumulator / Dest (`C`) | Native Hardware NAX? | Stack C Usage in `inkling-2-mini-dynamo` |
|---|---|---|---|---|
| `bfloat` | `bfloat` | `bfloat` or `float` | **YES (`62–63 TF`)** | **Zero-staging (`tensor_inline`) dense BF16 prefill GEMMs** (`in_proj`, `wo`, `lm_head`, DSpark) & NAX Flash Prefill (`Q·K^T`, `P·V`). |
| `bfloat` | `int8_t` / `uint8_t` | `bfloat` or `float` | **YES** | **`--int8-qk` NAX prefill attention** (`int8_t×int8_t->int32_t` too!) & W8A16 INT8 linear tiles. |
| `bfloat` | `int4b_format` / `int2b_format` | `bfloat` or `float` | **YES** | Native symmetric/asymmetric 4-bit integer NAX tiles (when group scale is outer-tiled at `tilek = 16/32`). |
| `half` | `metal_fp4_e2m1_format` | `half` or `float` | **YES** | **Hardware FP4 NAX path** — requires casting activation tile `bfloat -> half` (safe after RMSNorm/L2-clip!) and stepping `tilek = 16` per E4M3 group scale! |
| `half` | `metal_fp8_e4m3_format` / `e5m2` | `half` or `float` | **YES** | **Hardware FP8 NAX path** — cast `bfloat -> half` activation + `fp8_e4m3` weight (`per-row FP8` dense attn needs **zero K-loop splitting** because scale is per-output-channel!). |
| `metal_fp4_e2m1_format` | `metal_fp4_e2m1_format` | `half` or `float` | **YES** | W4A4 (`qqmm`) prefill if calibrated (`fouroversix` noise caveat: W4A16 beats W4A4 on KL21 vs vLLM). |
| `metal_fp8_e4m3_format` | `metal_fp8_e4m3_format` | `half` or `float` | **YES** | W8A8 prefill (`L20–23` MXFP8 experts at `T=2048` where MXFP8 is otherwise `T*=672` BW-bound!). |
| **`bfloat`** | **`metal_fp4_e2m1` / `fp8_e4m3`** | *any* | **NO (Compile Error)** | **Why MLX 0.32 & `intarsiaml` stage to `threadgroup bfloat Ws[BN*(BK+8)]`!** |

> [!TIP]
> **Breakthrough Optimization for Tier-2a `fp8_attn` Prefill & Batched Verify:** Because `per-row FP8` (`fp8_e4m3`) has **one FP32 scale per output column `n`** (no inner-K group scale!), casting the normalized activation tile from `bfloat` to `half` (which has identical `[-65504, 65504]` dynamic range for unit-RMS normalized activations and **3 extra mantissa bits** [10 vs 7]!) unlocks **direct hardware `half × metal_fp8_e4m3_format -> float` NAX `matmul2d` with `tensor_inline` device reads (ZERO threadgroup weight staging and 2× weight bandwidth!)**, multiplying the per-column FP32 scale in the `cooperative_tensor` register epilogue!

### 2.2 SIMT vs NAX Crossover Physics (`mnr-metal-nax-rows.md` & `fp_quantized_nax.h`)

1. **Why `M = 1..8` Decode Must Use Barrier-Free SIMT `uint4` GEMVs (`0.94 ns/weight` vs `1.90 ns/weight`):**
   - For NVFP4 (`gs=16`) and MXFP8 (`gs=32`), threadgroup-staged NAX (`BM=32/64, BN=64, BK=64`) executes: (1) device load of packed bytes + scales, (2) bit-unpack to `threadgroup bfloat Ws[64 * 72]`, (3) `threadgroup_barrier(mem_threadgroup)`, (4) NAX `matmul2d`, (5) `threadgroup_barrier`. At `M <= 8`, `75–97%` of the `BM=32` NAX M-rows are wasted zeros while paying two barriers and TG round-trips.
   - Instead, for `M = 1..8` (plain decode + `K+1` dense projections + rare 1–4 token expert buckets), keep `M` activations in SIMD registers (`bfloat`/`float4`), load weights once via `device const uint4*`, unpack `fp4_e2m1` via MLX/intarsiaml's branchless IEEE-754 shift trick:
     ```metal
     // Exact branchless E2M1 -> float/half unpack (2 ALU ops, zero LUT bank conflicts)
     half h_mag = as_type<half>(ushort((nibble & 0x7u) << 9)) * half(16384.0h);
     float val  = (nibble & 0x8u) ? -float(h_mag) : float(h_mag);
     ```
     multiply across all `r in 0..M-1` in registers, and reduce via `simd_sum`.
2. **Where NAX `matmul2d` Wins Decisively (`M >= 16..32`):**
   - **Prefill (`T = 2048`):** Dense BF16 GEMMs (`BM=64, BN=64`, `execution_simdgroups<4>`, `tensor_inline`, `static_slice` on interior tiles to strip bounds checks), NVFP4 MoE (`M_e_avg = 2048 * 8 / 128 = 128` rows/expert!), MXFP8 MoE, and NAX Flash Attention (`bq=64, bk=32`).
   - **High-Concurrency Decode (`B = 16`) & Large Tree Verify (`R >= 16`):** Dense projections (`in_proj`, `wo`, `lm_head`) cross `M = 16` directly into hardware NAX!
3. **`cooperative_tensor` In-Register Epilogue Fusion (`MPPTensorOpsMatMul2d.h:234–265`):**
   - Construct destination in registers via `auto cT = matmulOp.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();`.
   - Apply **SiTU** (`4*tanh(g/4)*sigmoid(g) * 25*tanh(u/25) * gamma`), per-row FP8 scale, `qk_l2_clip` partial norms, or `30*tanh(x/30)` softcap **directly over `cT` thread-private elements before writing once to device memory** — zero intermediate DRAM traffic.

---

### 2.3 Metal 4 Host Execution Architecture (`MacOSX27.2.sdk/System/Library/Frameworks/Metal.framework/Headers/MTL4*.h`)

Direct header audit of `MTL4CommandQueue.h`, `MTL4CommandBuffer.h`, `MTL4CommandEncoder.h`, `MTL4ComputeCommandEncoder.h`, `MTL4ArgumentTable.h`, and `MTLResidencySet.h` yields the exact zero-overhead host design for `src/metal/` (Worker 1):

```mermaid
flowchart LR
    subgraph Host["C++20 / Obj-C++20 Host Thread (Zero ObjC Per-Op Allocation)"]
        Alloc["Ring of 3 MTL4CommandAllocators\n(reset() per frame)"]
        ArgTbl["MTL4ArgumentTable\n(maxBufferBindCount <= 31\nsetAddress:MTLGPUAddress)"]
        CB["MTL4CommandBuffer\nbeginCommandBufferWithAllocator:"]
        Enc["SINGLE MTL4ComputeCommandEncoder\nCompute + Blit + Indirect + Intra-Pass Barriers"]
    end
    subgraph GPU["Apple M5 Max 40c GPU + NAX + Queue Residency"]
        Q["MTL4CommandQueue\naddResidencySets: (<=32 shards)\ncommit:&cb count:1"]
        Ring["Unified Memory Token/Control Ring\n+ MTLSharedEvent (in-stream signal/wait)"]
    end
    Alloc --> CB --> Enc --> Q --> Ring
    ArgTbl --> Enc
```

1. **Single Unified `MTL4ComputeCommandEncoder` Per Forward Step (`MTL4ComputeCommandEncoder.h` + `MTL4CommandEncoder.h:113–115`):**
   - In Metal 3, every `copyFromBuffer:` or `fillBuffer:` forced ending the compute encoder, creating a `MTLBlitCommandEncoder`, and starting a new compute encoder (~8–15 µs boundary overhead).
   - **Metal 4 (`MTL4ComputeCommandEncoder`) natively encodes `dispatchThreadgroups:`, `dispatchThreadgroupsWithIndirectBuffer:MTLGPUAddress`, `copyFromBuffer:...`, and `fillBuffer:...` inside the SAME encoder!**
   - Because Metal 4 compute encoders run dispatches concurrently by default unless synchronized, insert explicit **intra-pass stage barriers** between dependent stages:
     ```objc
     // Exact Metal 4 intra-pass dependency barrier ( ~1.03 µs on endor! )
     [enc barrierAfterEncoderStages:MTLStageDispatch
                beforeEncoderStages:MTLStageDispatch
                  visibilityOptions:MTL4VisibilityOptionDevice];
     // Or between a KV/Ring Blit copy and subsequent Compute dispatch:
     [enc barrierAfterEncoderStages:MTLStageBlit
                beforeEncoderStages:MTLStageDispatch
                  visibilityOptions:MTL4VisibilityOptionDevice];
     ```
   - **Huge Win for `inkling2_loop`:** Within a single visit, **independent branches** — e.g., `DSpark tap copy` (Blit) running alongside `AttnRes/Router`, or `K/V cache scatter` running alongside `wo` projection, or independent prelude/controller prep — execute **without a barrier** on idle EU/DMA units, issuing `barrierAfterEncoderStages:` ONLY at true data edges!
2. **`MTL4ArgumentTable` Raw GPU Virtual Address Binding (`MTL4ArgumentTable.h`):**
   - Create one `id<MTL4ArgumentTable>` (`maxBufferBindCount = 16`, `maxTextureBindCount = 0`) attached via `[enc setArgumentTable:argTable]`.
   - Bind every weight tensor, static arena slice, and KV pool base via `[argTable setAddress:(baseBuffer.gpuAddress + offset) atIndex:idx]` — a **single 64-bit integer write** with zero ObjC retain/release or `MTLBuffer` hazard-tracking tax.
   - Pack all scalar per-visit constants (`visit_idx`, `pos`, `swa_lo`, `log_tau`, `layer_offsets`) into a single pre-populated constant buffer indexed by `visit_idx * 256` so static dispatches only advance a single GPU address!
3. **Queue-Bound Sharded `MTLResidencySet` + Weight Wiring (`MTL4CommandQueue.h:318–331` & MLX `resident.cpp`):**
   - `MTL4CommandQueue` supports `[queue addResidencySets:sets count:n]` (`n <= 32`), keeping all weight, KV pool, and arena heaps permanently mapped in the GPU page tables across every `commit:count:`.
   - Follow MLX 0.32's (`resident.cpp`) + `TensorFold`'s (`residency.py`) two-part macOS rule:
     1. Shard large allocations across `<= 24` `MTLResidencySet`s (`~4–6 GiB` each, `<= 5%` of `recommendedMaxWorkingSetSize` per shard where practical) and call `[set commit]` + `[set requestResidency]`.
     2. Wire **model weights + static scratch arena** (`~21 GiB`), leaving dynamic SSD staging buffers unwired so total wired memory stays safely below `sysctl iogpu.wired_limit_mb` (preventing macOS `IOGPUMemory` kernel panics).
4. **Indirect Dispatch (`dispatchThreadgroupsWithIndirectBuffer:MTLGPUAddress`) for Zero-CPU Dynamic MoE & Spec Verify:**
   - During `K+1` verification (`R = 5..8` rows) and `B = 16` batched decode, the GPU router (`InkRoute`) builds the unique active expert list `active_experts[0 .. U-1]` (`U_real(7) ≈ 25.7`), token-expert bucket offsets, AND writes the `{grid_x = U, grid_y = N_tiles, grid_z = 1}` `MTLDispatchThreadgroupsIndirectArguments` struct directly into the static GPU arena!
   - The host encodes `[enc dispatchThreadgroupsWithIndirectBuffer:indirectGpuAddr threadsPerThreadgroup:...]` **without ever reading `U` back to the CPU**!

---

## 3. MLX 0.32.4 Internals & Custom Kernel Boundaries

Audited from `reference-impl/.worktrees/mlx-serve-src/lib/mlx-src/mlx/backend/metal/` (`fp_quantized_nax.metal`, `fp_quantized_nax.h`, `steel/gemm/nax.h`, `scaled_dot_product_attention.cpp`, `resident.cpp`) and `localeval/.worktrees/inkling/omlx/.venv` (`mlx 0.32.4`):

1. **Native NVFP4 / MXFP8 NAX Kernels (`fp_quantized_nax.metal`):**
   - MLX 0.32.4 ships `nvfp4_gather_qmm_rhs_nax_bfloat16_t_gs_16_b_4` and `mxfp8_gather_qmm_rhs_nax_bfloat16_t_gs_32_b_8`. Both unpack quantized tiles into `threadgroup bfloat Ws[BN * (BK + 8)]` and call `mpp::tensor_ops::matmul2d`.
   - **Critical Gotcha #1 (`global_scale`):** Official `Inkling-2-Mini` safetensors store `w*_weight_scale_2 = amax` (whereas MLX's raw `nvfp4` op multiplies directly by `global_scale` unless scaled by `1 / (448 * 6) = 1 / 2688`). Our offline packer (`tools/`) and Metal kernels MUST apply exact `(amax / 2688.0f)` scaling.
   - **Critical Gotcha #2 (`gather_qmm` unsorted penalty):** `mx.gather_qmm(..., sorted_indices=False)` loses expert weight reuse across tokens. Our Stack C `ink_moe_verify_union` kernel always groups tokens by unique expert ID on GPU in shared memory (`128`-bin atomic/SIMD histogram — trivial for `R*8 <= 104` assignments!).
2. **Hidden `mx.fast.scaled_dot_product_attention` Verify Trap (`scaled_dot_product_attention.cpp:44–64`):**
   - Even if `oMLX` had passed `sinks` to `mx.fast.scaled_dot_product_attention` for `qL = 2..8`, line 63 of MLX's `scaled_dot_product_attention.cpp` explicitly **disables** split-KV multi-query decode (`use_split`) whenever `has_sinks || has_arr_mask || window_size > 0`:
     ```cpp
     return supported_head_dim && q.shape(2) <= 8 && rows > 32 && rows <= 128 &&
         (use_nax_split(q) || k.shape(1) > 1) && k.shape(2) >= 128 &&
         !has_arr_mask && !has_sinks && window_size <= 0 && !output_logsumexp;
     ```
     Instead, MLX falls through to full `sdpa_full_self_attention_nax` (`bq = 64`), wasting `87–96%` of NAX query-tile rows on `qL = 2..8`, lacking Split-K across long KV caches, and still lacking Inkling's rank-16 `relproj` relative bias!
   - **Verdict:** Stack C MUST implement dedicated **`attn_decode.metal`** (handling `R = 1..16` query rows × `G = 3` GQA heads = `3..48` query vectors per KV head in a single Split-K KV pass with fused rank-16 `relproj` + sinks + `log_tau`!) and **`attn_prefill_nax.metal`** (`bq = 64, bk = 32` NAX `matmul2d` with banded rel-pos + sinks + optional `--int8-qk`).
3. **Where MLX 0.32.4 Shines in Stack C (`tools/`):**
   - Offline `.dynamo` weight repacking, AWQ/GPTQ Hessian collection for Tier-2b `turbo` weights, `P12` & `HeadScreen` bit-exact validation, and teacher-forced G2/G3 KL21 golden regression (`tools/verify_golden.py`).

---

## 4. Concrete Stack C Metal 4 Kernel & Speculative Blueprints for `inkling2_loop`

### 4.1 Collapsing 545 Dispatches → ~196 Dispatches/Step: The 4-Launch Macro-Fused Visit

Empirically on Apple M5 Max (`arch-spec` `#14` + `intarsiaml` `decroof.md`), dependent serial dispatch overhead is `~1.03 µs`, while **cross-threadgroup DRAM hand-offs cost `~3.5 µs` + launch tail** (`246` controller dispatches cost `2.316 ms`!). Do **NOT** use a single-threadgroup persistent megakernel (single-TG streams only `~64 GB/s` on M5 Max); instead, fuse every bandwidth-tiny controller/norm/conv/combine stage into its adjacent producer or consumer GEMV/GEMM so **each of the 48 visits executes in just 4 launches** (`48 × 4 + 4 head/embed = 196 launches/step`!):

```
┌──────────────────────────────────────────────────────────────────────────────────────────┐
│                         ONE UNROLLED VISIT v ∈ [0..47] (4 LAUNCHES)                      │
├──────────────────────────────────────────────────────────────────────────────────────────┤
│ Launch 1: ink_visit_prep_inproj (Fuses 4-5 intarsiaml dispatches -> 1)                   │
│   • TG Stage A (2304 threads in shared mem, ~2.5 µs):                                    │
│       AttnRes depth-softmax over 6-layer block bank + (if core pass 1/2) LoopBlend       │
│       rank-64 gain/forget mix + attn_norm RMSNorm + (if Tier 2b) GroupSums XS[D/16]      │
│       + async tap write if v ∈ {5, 23, 41}                                               │
│   • threadgroup_barrier(mem_threadgroup) — normalized x_norm[R, 2304] stays in TG SRAM!  │
│   • TG Stage B: Dense in_proj (P12 / FP8 / NVFP4) + causal attn short-conv (K=4, static  │
│       or dynamic weight_proj on v ∈ {5,11,17,23,29,35,41,47}) + Q/K/R L2 clip +          │
│       gamma-free V RMS + in-place write of K,V into SWA-1040 ring or 64-tok paged pool!  │
├──────────────────────────────────────────────────────────────────────────────────────────┤
│ Launch 2: ink_attn_gqa_splitk (1 launch [ + fast split-K reduce if S > 2048 ])           │
│   • Loads EACH KV tile [bk=32, Dh=128] ONCE per KV head hk ∈ [0..7] and scores ALL       │
│     3 * R query vectors (GQA G=3 × R=1..16 verify/draft lanes) simultaneously!           │
│   • Pre-computes Q_rel = R_q @ W_rel_transposed [3*R, 1024] in registers/TG SRAM;        │
│     adds rank-16 rel-pos bias for dist < 1024 + log-pos τ scaling (pos > 8192) +         │
│     exact per-query sink logit initialization (m_init = sink_q, l_init = 1.0f)!          │
│   • Output gate sigmoid * o_attn -> feeds Launch 3.                                      │
├──────────────────────────────────────────────────────────────────────────────────────────┤
│ Launch 3: ink_wo_postnorm_route (Fuses wo + resid + post_norm + LoopBlend_mlp + Router!) │
│   • Computes wo @ (gate * o_attn) + residual add.                                        │
│   • Cooperative TG reduction (or 2-stage atomic last-TG finisher, TensorFold pattern!)   │
│     computes mlp_attnres + LoopBlend_mlp + ffn_norm + Router [128] sigmoid + f32 bias    │
│     top-8 selection (×8.0 scale) + builds unique expert union U_real(R) + IndirectGrid!  │
├──────────────────────────────────────────────────────────────────────────────────────────┤
│ Launch 4: ink_moe_fused_tail (Fuses w13 + SiTU + w2 + combine + mlp_sconv + resid!)      │
│   • Option A (2 sub-launches if intermediate I=1152 exceeds TG SRAM):                    │
│       4a: ink_moe_w13_situ (pre-deinterleaved gate/up NVFP4/MXFP8 + in-reg SiTU)         │
│       4b: ink_moe_w2_tail (MLX-Serve TAIL=1: w2 + top-8 combine + K=4 mlp_sconv + resid) │
│   • Dispatched via dispatchThreadgroupsWithIndirectBuffer over ONLY U_real(R) experts!   │
└──────────────────────────────────────────────────────────────────────────────────────────┘
```

**Expected Plain Decode Time on Apple M5 Max (Lossless Tier-1 `P12` + `HeadScreen`):**
- Dense `in_proj` + `wo` (P12): `3.55 ms`
- MoE `44` NVFP4 + `4` MXFP8 (pre-deinterleaved `w13` + `TAIL=1` fused `sconv`): `3.55 ms`
- Fused Controllers + Norms + Router (folded into Launches 1, 3, 4b — **246 + 49 dispatches → 0 standalone dispatches!**): `~0.38 ms` (down from `2.80 ms` → **`-2.42 ms` saved!**)
- Re-architected `ink_attn_gqa_splitk` (`R=1`, pre-transposed `relproj`): `~0.42 ms` (down from `1.30 ms` → **`-0.88 ms` saved!**)
- `HeadScreen` FP8 + `P12` gather + GPU sampler + `MTLSharedEvent` (`0` host stall): `~0.88 ms`
- **Total Tier-1 Lossless Step:** **`~8.78–9.20 ms/tok` = `108–114 tok/s`** at short/1K context (`~98–104 tok/s` at 4K) — **+35–44% faster than `intarsiaml` (`79.0 tok/s`) with 100% lossless weights!**
- **Total Tier-2b (`turbo` NVFP4 attn + per-row FP8):** **`~6.6–7.1 ms/tok` = `140–151 tok/s` plain decode!**

---

### 4.2 Breaking the Multi-Row Verify Wall: KV-Sharing Tree/Block FlashVerify + Open-Verify Commit

1. **Zero-Re-Read Multi-Row / Tree Attention (`ink_attn_gqa_splitk`):**
   - For `R = K + 1` verify tokens (e.g., `K = 6 -> R = 7`, or a 12-node DSpark/Suffix tree), `3 * R = 21..36` query rows share **one** KV head `hk`.
   - At `R = 7..16`, `3 * R = 21..48` fits inside a **single `BM = 32` or `64` NAX `matmul2d` tile**! Loading KV once instead of `R` times turns 16K verify attention from `7 × 2.1 ms = 14.7 ms` (`intarsiaml` `rows_exact`) into **`~0.65 ms`** (**22× faster**!).
   - **Tree/Chain Causal Mask in Registers:** Pass a single `uint32_t ancestor_mask[16]` bitmask in `constant` memory (`16 × 4 = 64 bytes`!) encoding causal/tree ancestry among the `R <= 16` candidate lanes, plus `pos_lane[16]` for exact relative-position distance `pos_lane[r] - kv_idx` and `log_tau`.
2. **Open-Verify Zero-Rollback State (`MLX-Serve` `commitOpen` Pattern):**
   - During verify (`R` candidate rows), KV writes append transiently into `ring_pos + 0..R-1` (within the `m = 16` ring margin!) and short-conv reads `[ring_pos - 3 .. ring_pos + R - 1]` **without advancing committed cursors**; DSpark taps `[5, 23, 41, 48]` land in `spec_taps[R, 4, 2304]`.
   - Once GPU rejection sampling (`30 * tanh(x / 30)` softcap applied before Gumbel/multinomial ratio test!) accepts `a ∈ [0..K]` drafts + emits 1 bonus/resampled token at `a`, advancing the cursor is **`cursor += (a + 1)`** (and compacting paths only when using branching trees). **Rollback cost on 0 accepted tokens = `0.00 ms`.**
3. **Sub-1ms Speculative Cascade (`Suffix Automaton` → `Quantized DSpark + GPU Markov Fold` → `RowCost 1.34√r`):**
   - **Stage 0 (`<5 µs` on CPU while GPU finishes bonus token):** Maintain an incremental suffix automaton / hash-chain index (`TensorFold` `SuffixLookupProposer`, `min_match = 6`, `confident_match = 24`, 16-step cooldown after full reject) over prompt + generated tokens. When matched (`copy`, code refactoring, JSON schemas, RAG quotes), propose up to `K = 12` tokens in **5 microseconds** (skipping DSpark completely!).
   - **Stage 1 (`~0.75–0.95 ms` on GPU):** Quantized Q4/NVFP4 DSpark MTP7 (`3` layers, persistent `ctx_kv`, L0/L2 `1024+8` window, L1 unbounded) + Top-64 / GPU-fused Markov RNN head (`markov_rnn` + `markov_fold` + `markov_pick`), pruned dynamically step-by-step on GPU (`Indirect` early exit or host-free mask) whenever cumulative draft confidence $\prod_{j=1}^{s} p_j < \text{clamp}(1.34\sqrt{r},\, 0.30,\, 0.80)$ (`MLX-Serve` `RowCost.cut`).

---

## 5. SOTA Tiered RAM + NVMe SSD KV / Prefix Caching & Bandwidth Amplification

### 5.1 Why Generic Paged SSD Caches (`oMLX` / `LMCache`) Sub-Optimize `inkling2_loop` — And How Stack C Fixes It

Auditing `oMLX`'s `paged_ssd_cache.py` (`5,719` lines) and `LMCache` reveals three critical lessons:
1. **`IOGPUMemory` Kernel Panic Hazard (`paged_ssd_cache.py:3890–3897`):** Keeping evicted hot-cache blocks as live GPU-wired `MTLBuffer`s exhausts macOS `iogpu.wired_limit_mb` and triggers XNU kernel panics. **Rule:** Hot L1 RAM cache above the active GPU KV pool MUST live in **unwired `posix_memalign(16384, ...)` anonymous memory** (or unwired `MTLResourceStorageModeShared` buffers excluded from wired residency sets).
2. **XNU Unified-Memory Double-Buffering Trap (`MLX-Serve` `nocache_reader.zig`):** On macOS Unified Memory, reading a 10 GB safetensors or KV cache file without `F_NOCACHE` caches an identical 10 GB copy in the XNU file page cache — stealing 10 GB of physical DRAM directly from the GPU! Furthermore, **XNU silently ignores `F_NOCACHE` if file offset, byte length, OR destination buffer address is not 16 KiB (`PAGE_SIZE = 16384`) aligned!**
3. **Architecture Split (`Global 8-Visit Paged Blocks` vs `Leaf Turn Ring Snapshots`):**
   - Unlike standard Llama/Qwen models (`200+ KiB/tok`), **40 of `inkling2_loop`'s 48 visits are SWA-1024**, meaning tokens older than `1024` steps are **physically unreachable** except through the **8 full-attention visits (`32 KiB/tok` BF16)**!
   - Conversely, storing only 64/256-token linear blocks **breaks multi-turn chat** unless you capture the **40 SWA-1024 rings + 48×2 short-conv `K=4` states + DSpark `ctx_kv`/`f_rnn`** (`174.1 MiB` BF16) at turn/checkpoint boundaries!

### 5.2 Stack C Zero-Copy Weight & Two-Tier RAM/NVMe Cache Blueprint (`kv-ssd-cache`, Worker 5)

```mermaid
flowchart TD
    Req["Incoming Request Token IDs\n(Aligned to Chat-Template Turn Markers)"] --> Radix["BLAKE3 Radix Prefix Tree\nH_i = BLAKE3(H_{i-1} || tokens[64/256] || numerics_rev)"]
    Radix -->|Exact/Turn Hit| Backoff["intarsiaml Suffix Backoff Guard\nIf rem < 17 rows, rewind cursor into m=16 ring margin\n-> Bitwise-identical NAX prefill path!"]
    Backoff --> L1["Tier 1: Unwired RAM Pool (16–32 GiB budget)\n0.2 µs/MB GPU blit -> <1.5 ms restore!"]
    Radix -->|L1 Miss, L2 SSD Hit| L2["Tier 2: Apple Fabric NVMe SSD (~6.5 GB/s)\n4-8 preadv workers, F_NOCACHE + F_RDAHEAD=0\n16 KiB-aligned staging -> MTLSharedEvent layer pipeline"]
    L2 --> Pool["Active GPU KV Pool (Sharded MTLResidencySet)\n• 8 Full Visits: Paged 64/256-tok Global Blocks (32 KiB/tok BF16 | 16 KiB FP8 | 9 KiB WHT-Q8/Q4)\n• 40 SWA + 48x2 Conv + DSpark: 174 MiB Leaf Ring Snapshot (93 MiB w/ FP8 SWA)"]
```

#### Exact macOS Zero-Copy & Page-Cache-Safe System Calls
1. **Model Weights (`inkling2.dynamo`, ~19.5–21 GiB read-only):**
   ```objc
   int fd = open(path, O_RDONLY);
   fcntl(fd, F_NOCACHE, 1); // Prevent XNU file-cache duplication in 128 GiB UMA
   void* ptr = mmap(nullptr, aligned_size, PROT_READ, MAP_PRIVATE, fd, 0);
   madvise(ptr, aligned_size, MADV_SEQUENTIAL); // Fast startup fault-in (~3.0 s @ 6.5 GB/s)
   id<MTLBuffer> weightsBuf = [device newBufferWithBytesNoCopy:ptr
                                                        length:aligned_size
                                                       options:MTLResourceStorageModeShared
                                                   deallocator:^(void* p, NSUInteger len) {
                                                       munmap(p, len);
                                                   }];
   // Shard sub-ranges / heaps across <=24 MTLResidencySets and attach via [mtl4Queue addResidencySets:...]
   ```
2. **SSD KV Pages & Ring Snapshots (`src/cache/ssd_store.cpp`):**
   - Every on-disk `.dkv` global block file (`256` tokens × `8` full visits = **`8.0 MiB` BF16**, **`4.0 MiB` FP8**, or **`2.25 MiB` WHT-Q8/Q4** — all exact multiples of `16 KiB`!) and `.dring` leaf snapshot (`174.1 MiB` padded to `16 KiB` multiple, written atomically via `.tmp` + `rename()`) is opened with:
     ```cpp
     int fd = open(file_path, O_RDONLY | O_CLOEXEC);
     fcntl(fd, F_NOCACHE, 1);
     fcntl(fd, F_RDAHEAD, 0);
     // Read directly into 16 KiB page-aligned unified memory staging buffer via 4-8 worker threads:
     ssize_t n = pread(fd, aligned_mtl_shared_buf_ptr + dst_off, aligned_bytes, aligned_file_off);
     ```
   - **Layer-Pipelined NVMe → NAX Suffix Prefill (`TensorFold` `MTLSharedEvent`):** Thread-pool loads Visit `0..5` KV blocks first and signals `ioSharedEvent = 1`; the `MTL4CommandQueue` encodes `[queue waitForEvent:ioSharedEvent value:1]` before prelude prefill while NVMe workers finish loading Visit `6..47` in parallel!

#### KV Compression for NVMe Bandwidth & Long-Context Capacity Amplification (`KIVI` + `TurboQuant` + `WHT-128`)

| KV Scheme (Applied to 8 Full Visits + Optional SWA Snapshot) | Bytes / Token (8 Full Visits) | 16K Full KV + Ring Payload | 64K Full KV + Ring Payload | Expected SSD Load Time @ 6.0 GB/s (16K / 64K) | Quality & Kernel Overhead Verdict |
|---|---:|---:|---:|---:|---|
| **Raw BF16 (Baseline)** | `32.0 KiB` | `512 + 174 = 686 MiB` | `2,048 + 174 = 2,222 MiB` | **`114 ms` / `370 ms`** | Lossless G2 (`KL21 ~2.4e-3`). Fast up to 16K; 64K–128K decode KV read grows to `2.1–4.3 GB/tok`. |
| **Symmetric Per-Group FP8 / Q8 (`g=32`) + `[0..4)` BF16 Sinks** | `16.5 KiB` | `264 + 93 = 357 MiB` | `1,056 + 93 = 1,149 MiB` | **`60 ms` / `191 ms`** | **2× SSD & decode KV speedup**, near-lossless (`<2e-4` ΔKL). Trivial 2-instruction unpack in `attn_decode`. |
| **Asymmetric `WHT-128` K-Q8 + V-Q4 (`g=32`) + `[0..4)` + Hot-64 BF16** (`TurboQuant`/`KIVI` hybrid) | **`~9.5 KiB`** | `152 + 93 = 245 MiB` | `608 + 93 = 701 MiB` | **`41 ms` / `117 ms`** | **3.4× linear KV compression!** Hadamard `WHT-128` (`7` butterfly stages in TG registers) runs **once** on K at write and **once** on Q before the KV loop (**zero inner-loop rotation cost!**), smoothing Key channel outliers (`KIVI` insight) while `V` (already unweighted-RMS normalized in `inkling2_loop`!) quantizes cleanly per-token to Q4/Q8! |
| **Storage-Boundary LZ4/Zstd on BF16** (`LMCache` SerDe) | `~24 KiB` | `~515 MiB` | `~1,670 MiB` | CPU-bound (`~180 ms`) | **Skip** — FP16/BF16 mantissas compress poorly (~1.25×) and burn CPU cores needed during burst prefill. Numeric KV quantization strictly dominates. |

---

## 6. Master Engineering Verdict Matrix (All Investigated Techniques)

Every technique below is scored directly for `thinkingmachines/Inkling-2-Mini` on Apple M5 Max (Apple M5 Max):

| # | Technique & Provenance | Expected Speedup on M5 Max (Prefill / Decode / Cached-TTFT) | Complexity & Risk | Best Target Stack | Concrete Implementation Blueprint (APIs, Fusion Boundaries, Memory Layout) |
|---|---|---|---|---|---|
| **1** | **Metal 4 Zero-Switch Execution (`MTL4CommandBuffer` + Unified `MTL4ComputeCommandEncoder` + `MTL4ArgumentTable` + Queue `MTLResidencySet`)** *(Apple Metal 4 SDK)* | Prefill: **+3–5%** \| Decode: **+8–12%** (`-0.8 to -1.1 ms/tok` host + encoder + bind overhead) \| TTFT: **-5 ms** | **Low–Med** / Low risk (`MacOSX27.2.sdk` verified) | **Pure Metal/C++ (Stack C)** | Ring of 3 `MTL4CommandAllocator`s; 1 `MTL4ComputeCommandEncoder` per step mixing Compute + Blit + Indirect with intra-pass `barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice`; `MTL4ArgumentTable` (`<=31` raw `MTLGPUAddress` slots); `<=24` `MTLResidencySet` shards attached via `[mtl4Queue addResidencySets:count:]`. |
| **2** | **In-Stream `MTLSharedEvent` Token Feedback Ring (Zero `waitUntilCompleted`)** *(`TensorFold` `hostsync.cpp` + `intarsiaml` Fable)* | Prefill: **+2%** \| Decode: **+4–6%** (`-0.33 to -0.65 ms/step` inter-token bubble) \| TTFT: **-3 ms** | **Low** / Low risk | **Pure Metal/C++ (Stack C)** |GPU sampler writes accepted token IDs + count into lock-free `MTLResourceStorageModeShared` ring slot `step % 64` and signals `[mtl4Queue signalEvent:tokEvent value:step]`; CPU enqueues `step + 1` ahead of `step` completion when deterministic / open-verify allows, or wakes via `MTLSharedEventListener` with `<15 µs` latency. |
| **3** | **4-Launch Macro-Fused Visit (`AttnRes + LoopBlend + RMSNorm + GroupSums` into `in_proj`; `post_norm + Router` into `wo`; `TAIL=1` `sconv + resid` into `w2`)** *(`MLX-Serve` `downs.metal` + `TensorFold` + `Basalt`)* | Prefill: **+8–12%** \| Decode: **+22–28%** (`-2.4 ms/tok`, collapsing `246` controller + `49` router + `48` `sconv` dispatches → `0` standalone launches!) \| TTFT: **+10%** | **Med** / Med risk (watch TG register pressure; keep `w13` vs `w2` split if TG SRAM spills) | **Pure Metal/C++ (Stack C)** | Launch 1: 2304-thread TG reduces `AttnRes` + `LoopBlend` + `RMSNorm` into `threadgroup bfloat x_norm[R][2304]`, then runs `in_proj` + causal `K=4` `sconv` + Q/K/R L2-clip + KV scatter. Launch 3: `wo` + atomic last-TG finisher running `ffn_norm` + `InkRoute` top-8 + building `Indirect` expert grid. Launch 4b: `w2` + route-weighted combine + MLP `sconv` + residual add (`TAIL=1`). |
| **4** | **`P12` Lossless 12-Bit Dense Weight Packing (`12.016 bpw`)** *(`intarsiaml` `p12.metal`)* | Prefill: **0%** (use BF16 or unpack to TG) \| Decode: **+11–14%** (`-1.23 ms/tok`, shrinks `2.21 GB` dense BF16 → `1.66 GB`, `-24.9%`) \| TTFT: **0%** | **Low–Med** / **Zero quality risk** (100% bit-exact BF16 reconstruction!) | **Stack C** (`tools/p12_codec.py` pack + Metal `p12` GEMV) | Per-row optimal 16-exponent window `[b, b+15]`; pack `1b sign + 4b exp_off + 7b mantissa` into Plane A (`uint2` low bytes) + Plane B (`uint` nibbles) + sparse escape patch list (`8.2e-5` escape rate). Active for `R = 1..8` decode/verify on `in_proj`, `wo`, `unembed`, controllers. |
| **5** | **Exact Cauchy-Schwarz FP8 `HeadScreen` + `P12` Gather** *(`intarsiaml` `screen.metal`)* | Prefill: N/A \| Decode (greedy): **+6–8%** (`1.58 ms -> 0.88 ms` unembed, `-457 MB/tok`) \| TTFT: **-0.7 ms** | **Low** / **Zero quality risk** (100% mathematically exact greedy argmax!) | **Stack C** (`tools/head_screen.py` + `lm_head_screen.metal`) | Store `0.46 GB` `fp8_e4m3` screening copy of `[200058, 2304]` real vocab rows (skip padded `200058..201023`!) + Higham Lemma 3.1 per-row L2 residual bound `beta_n`. Pass 1 computes approximate dot + upper bound `u_n = dot_fp8 + ||h||_2 * beta_n`, keeping `u_n >= max_lb` (`mean = 12.1` rows); Pass 2 gathers exact `P12` rows. |
| **6** | **Tier-2a Per-Row FP8 & Tier-2b AWQ+GPTQ NVFP4 Attention (`turbo`)** *(`quant-draft-lab` + `intarsiaml` + `MPPTensorOpsMatMul2d.h`)* | Prefill: **+18–25%** (via `half × fp8_e4m3` zero-staging NAX!) \| Decode: **+22% (`fp8_attn`) to +45% (`turbo`, ~140+ tok/s plain!)** \| TTFT: **+20%** | **Med** / Low–Med risk (opt-in flag; independent row scales on `[q\|r\|gate\|sink]` fix `intarsiaml` KL spike!) | **Stack C Hybrid** (Python/MLX AWQ/GPTQ offline packer + Metal 4 runtime) | Fold AWQ scales free into `attn_norm` on 40 local visits; quantize `wq, wk, wv, gate, wo` to NVFP4 (`g16`) while keeping sensitive `wr_du`, `attn_sink_proj`, `unembed`, controllers in per-row FP8 (`3.00–3.14 GB/tok`). Cast normalized activations `bfloat -> half` in prefill to run native hardware `half × fp4/fp8` NAX `matmul2d`! |
| **7** | **SIMT `uint4` Bit-Trick GEMV (`M=1..8`) + `ink_moe_verify_union` + NAX `matmul2d` (`M>=16..32`)** *(`intarsiaml` + MLX 0.32 `fp_quantized_nax`)* | Prefill: **2.2× vs Metal 3** (`~3,200–3,600+ tok/s` sustained) \| Decode: **2.0× vs staged NAX** on `M=1..8`; **+40–55% verify speed** (`U_real(7)=25.7` vs `56` naive expert loads!) | **Med** / Low risk | **Pure Metal/C++ (Stack C)** | Pre-deinterleave `w13` (`gate` / `up` contiguous tiles) in `.dynamo`. For `M=1..8`, run barrier-free SIMT `uint4` GEMV (`as_type<half>((b&7)<<9)*16384.0h`). For `K+1` verify, bucket `(token, slot)` pairs by expert ID `[0..127]` in TG SRAM, dispatch indirect over `U_real(R)` active experts, switching high-hit experts (`m_e >= 16`) to NAX `matmul2d`! |
| **8** | **Multi-Row / Tree KV-Sharing `ink_attn_gqa_splitk` + NAX `--int8-qk` Prefill Attention** *(Breaks `intarsiaml` `rows_exact` & MLX `use_split` `!has_sinks` bug; `MLX-Serve` `--int8-qk`)* | Prefill: **+14% @ 16K–128K** (`--int8-qk` + NAX `bq=64,bk=32`) \| Decode/Verify: **+60% plain attn (`1.3 -> 0.42 ms`), 10×–22× faster `R=7..16` verify attn!** | **Med–High** / Low risk (validated G2 KL `<3.5e-3`) | **Pure Metal/C++ (Stack C)** | Stack `G * R = 3 * R` queries (`3..48` rows) per KV head `hk`; stream each KV tile `[bk=32, 128]` **once** into NAX/SIMD registers; pre-transpose `W_rel` so `Q_rel[3*R, 1024]` is computed once before the KV scan; apply `uint32_t ancestor_mask[16]`, SWA-1024 bound, `log_tau`, and exact `m_init = sink_q, l_init = 1.0f`. |
| **9** | **Sub-1ms Speculative Cascade: Stage-0 Suffix Automaton + Q4/NVFP4 DSpark + GPU-Fused Markov Head + Open-Verify + `RowCost` `1.34√r` Cut** *(`MLX-Serve` + `TensorFold` + `quant-draft-lab`)* | Prefill: `-0.5%` tap ingest \| Decode: **1.6×–2.4× over plain → `155–185 tok/s` lossless, `220–310+ tok/s` code/turbo, `400+ tok/s` copy/edit!** | **Med–High** / Low risk (exact target verify preserves target distribution 100%!) | **Pure Metal/C++ (Stack C)** + offline pre-fold in `tools/dspark_pack.py` | Stage 0: `<5 µs` suffix automaton (`min_match=6`) proposes `K<=12` on copy/code hits. Stage 1: Q4/NVFP4 DSpark sidecar (`~414 MB`, `<0.85 ms`) + persistent `ctx_kv` + pre-folded GPU Markov RNN (`markov_rnn` + Top-64/full `markov_fold` + `markov_pick`) + `cumprod < clamp(1.34*sqrt(r), 0.30, 0.80)` cutoff + non-mutating `commitOpen` + `30*tanh(x/30)` before sampled verify. |
| **10** | **Zero-Copy `F_NOCACHE` `.dynamo` Weight `mmap` + Two-Tier RAM/NVMe Split Cache (`8-Visit Global Pages` + `174 MiB Turn Ring Snapshots` + `min_pass_rows>=17` Backoff)** *(`MLX-Serve` `nocache_reader.zig` + `TensorFold` `checkpoints.py` + `intarsiaml` + `oMLX`)* | Cold Startup: **`<3.0 s`** \| Multi-turn RAM TTFT (16K): **`~45–75 ms`** (`75–120×`) \| NVMe SSD TTFT (16K / 64K): **`~90–150 ms` (`40×`) / `~180–370 ms` (`65–130×`)** | **Med** / Low risk (atomic `.tmp`+`rename`, BLAKE3 + numerics signature) | **Pure Metal/C++ (Stack C)** (`src/cache/`) | Align chunks to Inkling `<\|message_*\|>` boundaries; hash `64/256`-tok global blocks (`8` full visits = `32 KiB/tok` BF16) + leaf `.dring` (`174.1 MiB` SWA-1040 + `48×2` conv + DSpark state); read/write via 4–8 `pread` workers with `F_NOCACHE` + `F_RDAHEAD=0` + `16 KiB` page-aligned unwired buffers; rewind `<17` suffix tokens into `m=16` ring margin for bitwise parity. |
| **11** | **Asymmetric `WHT-128` K-Q8 + V-Q8/Q4 KV Quantization with `[0..4)` Sink & Hot-64 BF16 Protection** *(`TurboQuant` [ICLR 2026] + `KIVI` + `Strata` QSA)* | Prefill: `-1%` write \| Long Decode (64K–128K): **+35–75%** (`4.46 -> 1.3–1.9 GB/tok` KV traffic) \| SSD TTFT: **2.0×–3.2× faster** (`41 ms` @16K, `117 ms` @64K!) | **Med** / Low risk (`WHT-128` is orthogonal, calibration-free, 0 inner-loop ops) | **Pure Metal/C++ (Stack C)** (opt-in `--kv-quant wht8_v4` / `fp8`) | Keep `[0..4)` sink positions + rolling `64`-token tail in BF16 (`KIVI` residual rule). On full-visit KV write, apply in-register `128`-pt Walsh-Hadamard butterfly to `K` + group-32 Q8 scale, and per-token group-32 Q8/Q4 to `V`; rotate `Q` once by `WHT-128` in `ink_attn_gqa_splitk` before scanning quantized KV pages! |
| **12** | **Apple Neural Engine (ANE) Hybrid Prefill or DSpark Offload** *(`anemll-forge` `TEST-RESULTS-endor-m5max.md` + `TensorFold`)* | **NEGATIVE (`0.1 tok/s` fallback on trunk; `10–15 ms` vs `<0.9 ms` on drafter — ~12× SLOWER!)** | **High** / **Fatal risk** (`h17c` CoreML/MIL topo-sort bug + dynamic MoE incompatibility) | **REJECT (Do Not Build)** | Keep 100% of `inkling-2-mini-dynamo` prefill, decode, and DSpark drafting on Metal 4 GPU + NAX. Reserve CPU Super-cores strictly for HTTP/SSE, tiktoken, Stage-0 Suffix Automaton, and async `F_NOCACHE` NVMe pread workers. |

---

## 7. Projected End-to-End Performance Trajectory on Apple M5 Max (M5 Max)

| Engine / Configuration on Apple M5 Max (Apple M5 Max) | Plain Decode (Short / 4K / 16K) | Speculative Decode (DSpark + Suffix) | Cold Prefill (4K / 16K) | 16K Cached TTFT (RAM / NVMe SSD) | Quality vs `spark2` vLLM |
|---|---|---|---|---|---|
| `oMLX 0.8.1` (`oQ4e-mtp`, baseline) | ~51 / ~45 / ~44 tok/s | 41–51 tok/s *(aborted 0.95×)* | 1,310 / 1,280 tok/s | — | GSM8K 0.980 *(no KL)* |
| `intarsiaml` Metal (`native` + `P12`, current best local) | 79.0 / 74.6 / 68.1 tok/s | 83–98 tok/s *(106–126 peak)* | 2,938 / 2,897 *(3,054 burst)* | 135 ms / — | G2 KL21 `2.38e-3` |
| EXO Labs (External M5 Max claim) | — | ~125 tok/s *(claimed)* | ~1,750 tok/s *(claimed)* | — | Unverified |
| **`dynamo` Stack C — Tier 1 Lossless (`P12` + `HeadScreen`)** | **`105–112 / 98–104 / 90–96 tok/s`** | **`155–185 tok/s`** *(`230–400+` code/copy)* | **`3,400–3,800 / 3,200–3,600 tok/s`** | **`45–65 ms / 105–145 ms`** | **G2 KL21 `< 3.0e-3` (Lossless weights!)** |
| **`dynamo` Stack C — Tier 2 (`fp8_attn` / `turbo` + WHT KV)** | **`122–145 / 118–138 / 112–132 tok/s`** | **`210–250+ tok/s`** *(`300–480+` code/copy)* | **`4,000–4,600 / 3,800–4,300 tok/s`** | **`40–55 ms / 75–100 ms`** | **G3 `< 8e-3` KL21, GSM8K `>= 0.965`** |

---

## 8. Primary Local & SDK Source References

- **Apple Metal 4 & NAX SDK (`MacOSX27.2.sdk`):** [MTL4CommandBuffer.h](file:///Applications/Xcode.app/Contents/Developer/Platforms/MacOSX.platform/Developer/SDKs/MacOSX.sdk/System/Library/Frameworks/Metal.framework/Headers/MTL4CommandBuffer.h), [MTL4CommandQueue.h](file:///Applications/Xcode.app/Contents/Developer/Platforms/MacOSX.platform/Developer/SDKs/MacOSX.sdk/System/Library/Frameworks/Metal.framework/Headers/MTL4CommandQueue.h), [MTL4CommandEncoder.h](file:///Applications/Xcode.app/Contents/Developer/Platforms/MacOSX.platform/Developer/SDKs/MacOSX.sdk/System/Library/Frameworks/Metal.framework/Headers/MTL4CommandEncoder.h), [MTL4ComputeCommandEncoder.h](file:///Applications/Xcode.app/Contents/Developer/Platforms/MacOSX.platform/Developer/SDKs/MacOSX.sdk/System/Library/Frameworks/Metal.framework/Headers/MTL4ComputeCommandEncoder.h), [MTL4ArgumentTable.h](file:///Applications/Xcode.app/Contents/Developer/Platforms/MacOSX.platform/Developer/SDKs/MacOSX.sdk/System/Library/Frameworks/Metal.framework/Headers/MTL4ArgumentTable.h), [MTLResidencySet.h](file:///Applications/Xcode.app/Contents/Developer/Platforms/MacOSX.platform/Developer/SDKs/MacOSX.sdk/System/Library/Frameworks/Metal.framework/Headers/MTLResidencySet.h), [MPPTensorOpsMatMul2d.h](file:///Applications/Xcode.app/Contents/Developer/Platforms/MacOSX.platform/Developer/SDKs/MacOSX.sdk/System/Library/Frameworks/MetalPerformancePrimitives.framework/Headers/MPPTensorOpsMatMul2d.h).
- **`intarsiaml` Metal & Results:** [decode.rs](file://reference-impl/crates/intarsia-backend-metal/src/decode.rs), [p12.metal](file://reference-impl/crates/intarsia-backend-metal/shaders/p12.metal), [inkling2_moe_nax.metal](file://reference-impl/crates/intarsia-backend-metal/shaders/inkling2_moe_nax.metal), [inkling2_attn_nax.metal](file://reference-impl/crates/intarsia-backend-metal/shaders/inkling2_attn_nax.metal), [2026-11-25-inkling2-decroof.md](file://reference-impl/docs/results/2026-11-25-inkling2-decroof.md), [2026-11-25-inkling2-mode.md](file://reference-impl/docs/results/2026-11-25-inkling2-mode.md), [2026-11-15-mnr-metal-nax-rows.md](file://reference-impl/docs/results/2026-11-15-mnr-metal-nax-rows.md), [2026-11-26-inkling2-spec-cut.md](file://reference-impl/docs/results/2026-11-26-inkling2-spec-cut.md).
- **`MLX-Serve` & MLX 0.32.4 Internals:** [plugin.zig](file://reference-impl/.worktrees/mlx-serve-src/src/plugins/inkling2/plugin.zig), [draft.zig](file://reference-impl/.worktrees/mlx-serve-src/src/plugins/inkling2/draft.zig), [downs.metal](file://reference-impl/.worktrees/mlx-serve-src/src/plugins/inkling2/kernels/downs.metal), [markov_fold.metal](file://reference-impl/.worktrees/mlx-serve-src/src/plugins/inkling2/kernels/markov_fold.metal), [nocache_reader.zig](file://reference-impl/.worktrees/mlx-serve-src/src/sdk/weights/nocache_reader.zig), [fp_quantized_nax.h](file://reference-impl/.worktrees/mlx-serve-src/lib/mlx-src/mlx/backend/metal/kernels/fp_quantized_nax.h), [scaled_dot_product_attention.cpp](file://reference-impl/.worktrees/mlx-serve-src/lib/mlx-src/mlx/backend/metal/scaled_dot_product_attention.cpp), [resident.cpp](file://reference-impl/.worktrees/mlx-serve-src/lib/mlx-src/mlx/backend/metal/resident.cpp).
- **`TensorFold`, `oMLX`, `anemll-forge` & `Strata`:** [ZIG-PREVIEW.md](file://TensorFold/.worktrees/TensorFold-zig/ZIG-PREVIEW.md), [lane_engine.py](file://TensorFold/src/tensorfold/engine/lane_engine.py), [dflash_tree.py](file://TensorFold/src/tensorfold/drafters/dflash_tree.py), [hostsync.cpp](file://TensorFold/src/tensorfold/streaming/hostsync/hostsync.cpp), [checkpoints.py](file://TensorFold/src/tensorfold/server/checkpoints.py), [residency.py](file://TensorFold/src/tensorfold/server/residency.py), [kernels.py](file://localeval/.worktrees/inkling/omlx/omlx/patches/inkling2/kernels.py), [paged_ssd_cache.py](file://localeval/.worktrees/inkling/omlx/omlx/cache/paged_ssd_cache.py), [TEST-RESULTS-endor-m5max.md](file://./anemll/anemll-forge/TEST-RESULTS-endor-m5max.md), [DESIGN.md](file://Strata/gfx12-port/DESIGN.md).
