# Custom Quantization, Packing & Speculative Decoding Architecture for `inkling-2-mini-dynamo` (Apple M5 Max)

**Author:** `quant-draft-lab`  
**Target Hardware:** Apple M5 Max (40 GPU cores with Metal 4 Neural Accelerators [NAX], 128 GB unified memory, 614 GB/s theoretical / ~560 GB/s practical Metal streaming roofline)  
**Target Model:** `thinkingmachines/Inkling-2-Mini` (`inkling2_loop`, 26.4B total / 3.4B active / 5.4B effective active across 48 layer visits) + bundled DSpark MTP7 drafter (`mtp.safetensors`)  
**Status:** Phase 1 Design Spec (CPU/read-only analysis, zero GPU runs)

---

## 1. Executive Summary & Architectural Verdict

On Apple M5 Max (`~560 GB/s` sustained streaming), **native Inkling-2-Mini decode is severely bottlenecked not by the experts (33.5% of traffic), but by BF16 dense attention projections (47.1%) and the BF16 unembed head (16.8%)**, totaling **5.487 GB/token** (102.1 tok/s practical ceiling; 111.9 tok/s @ 614 GB/s). Meanwhile, because 12 core layers loop 3 times with **temporal routing locality across adjacent verify tokens**, verifying $R=8$ speculative tokens loads only **$27.6$ unique experts/layer** on real traffic—**46% fewer than independent coupon-collector predictions ($51.6$)**.

Combining **M5-optimal dense packing/calibration** with a **3-stage lossless speculative cascade (Suffix-Automaton Prompt-Lookup $\to$ Sub-1ms Quantized DSpark MTP7)** breaks through the 100 tok/s ceiling while keeping model intelligence strictly intact:

| Stack Configuration | Quality / Fidelity Contract | Weight Traffic (`T=1`) | Plain Target Decode (M5 Max @560 GB/s, fused 7-launch) | Overall Spec Decode (`Adaptive K≤7`, overall `E[tok]=3.05–3.49`) | Code / Structured Spec (`E[tok]=5.18 @K=7`) | Verbatim / Agentic Edit (`Suffix-Automaton`, `~14.5/16` tok) |
|---|---|---:|---:|---:|---:|---:|
| **Baseline: `intarsiaml` Metal today** (P12 + HeadScreen + DSpark `cut 0.5 k3`) | **Lossless** (bit-exact vs BF16+NVFP4/MXFP8) | 4.39 GB/tok | **79.0 tok/s** *(meas., short)* | **~84–94 tok/s** *(meas. 4k/16k)* | **~100–127 tok/s** *(meas. peaks)* | — |
| **Baseline: oMLX `oQ4e` + broken DSpark** | Lossy (`Q8_g64` attn/head, `Q4_g64` L20–23, `F32` ctrl/router) | 3.87 GB/tok | **47.7–51.5 tok/s** *(meas.)* | **48.8 tok/s** *(parked / failed)* | — | — |
| **Tier 1 (Lossless):** Fused 7-launch + **P12** + pre-deinterleaved union MoE + adaptive DSpark (`K≤7`) + Suffix-Automaton | **Lossless** (bit-exact greedy; distribution-exact `T>0`) | **4.61 GB/tok** *(4.39 greedy w/ screen)* | **~96 tok/s** *(mod.; 121 floor)* | **~158–168 tok/s** *(mod.)* | **~234 tok/s** *(mod.)* | **~424 tok/s** *(mod.)* |
| **Tier 2a (Guarded FP8):** Tier 1 + **Per-Row/Subtensor FP8** (`wq/wk/wv/gate/wo/unembed`, P12 controllers) + FP8 DSpark (`~1.65 ms`) | **Near-Lossless** (`KL21 < 1e-2`, passes G3 uncalibrated) | **3.71 GB/tok** | **~116 tok/s** *(mod.; 151 floor)* | **~180–198 tok/s** *(mod.)* | **~267 tok/s** *(mod.)* | **~448 tok/s** *(mod.)* |
| **Tier 2b (Optimal High-IQ):** Tier 1 + **AWQ+GPTQ Mixed NVFP4 (`wq/wk/wv/gate/wo` + Coda L20–23) & Per-Row FP8 (`wr/sink/head/ctrl`)** + **Quantized Sub-1ms DSpark (`~0.74–0.90 ms`)** + Suffix-Automaton | **High-IQ Calibrated** (G3 `KL < 1e-2`, 0–1 misses; GSM8K/MMLU parity gate) | **3.00 GB/tok** *(3.14 w/ MXFP8 coda)* | **~140 tok/s** *(mod.; 186 floor)* | **~212–236 tok/s** *(mod.)* | **~311 tok/s** *(mod.)* | **~495 tok/s** *(mod.)* |

> *(Notation: `meas.` = directly measured on Apple M5 Max in inspected logs/results; `mod.` = modelled via verified byte counts + real-routing `U(R)` at `560 GB/s` sustained streaming + fused launch overhead; `floor` = pure zero-overhead `bytes / 560 GB/s` ceiling.)*

### Five Critical "Don't Do" Rules
1. **Do NOT train a custom drafter from scratch:** Stock DSpark already hits `72.2%` greedy position-1 and `93.3%` (`4.18/7`) on code with single-pass parallel block generation. Fix DSpark latency (`2.6+ ms` $\to$ `<1 ms`) and enable prompt-lookup + sampled rejection instead.
2. **Do NOT re-quantize Layers 0–19 NVFP4 experts to 3-bit / 3.5-bit:** No public BF16 master exists (`11.47 GB` on disk is NVFP4 only); double-quantizing 4-bit `E2M1` saves at most `~0.2–0.4 GB/tok` (`~4–8%`) while degrading Inkling-2's sparse 3.4B active reasoning capacity.
3. **Do NOT use naive RTN MXFP4 or shared multi-tensor scales on dense attention:** Coarsely scaled per-32 `E8M0` RTN collapses `wr_du`, `qk_l2_clip`, `attn_sink_proj`, and `sconv.weight_proj` (`KL21 2.05–3.75e-2`, `4–8` confident misses). Keep those tiny sensitive projections (`~47.5 MB/tok` total BF16) in per-row FP8/P12.
4. **Do NOT build multi-branch deep draft trees (`R > 8`):** Every extra verify node expands the 128-expert union `U(R)` and breaks linear `K-1=3` short-conv chaining and zero-copy linear ring buffers across 48 visits. Confidence-gated linear adaptive depth (`cut(r) = clamp(1.34√r, 0.30, 0.80)`) beats trees cleanly.
5. **Do NOT replace DSpark with Loop-Skip self-speculation:** Skipping passes 1–2 still costs `2.55–3.21 GB/tok` *per sequential draft token* (`3.6–10×` worse per token than quantized parallel DSpark) and leaves all 24 looped KV & conv caches stale.

---

## 2. Ground-Truth Checkpoint Audit & Empirical Quality Baselines

All counts below are verified directly from the local safetensors headers and configs of:
- Official release: `~/.cache/huggingface/hub/models--thinkingmachines--Inkling-2-Mini/snapshots/b85c3cfa615fc413cc9af3379f491b963f3b586a`
- `mlx-community/Inkling-2-Mini-oQ4e-mtp`: `~/.cache/huggingface/hub/models--mlx-community--Inkling-2-Mini-oQ4e-mtp/snapshots/3eea042751cd296b7266628a8342c1749242e1fe`

### 2.1 Topology & Tensor Inventory
- **Architecture (`inkling2_loop`):** `num_hidden_layers = 24`, `hidden_size = 2304`, `num_attention_heads = 24`, `num_key_value_heads = 8` (`G = 3`), `head_dim = 128`, `d_rel = 16`, `rel_extent = 1024`, `sliding_window = 1024`, `sconv_kernel = 4` (`K-1 = 3` ring history rows), `n_routed_experts = 128`, `num_experts_per_tok = 8`, `n_shared_experts = 0`, `intermediate_size = 1152`, `vocab_size = 201024` (`unpadded_vocab_size = 200058`), `final_logit_softcapping = 30.0`.
- **Loop Schedule (`48` visits/token):**
  - **Prelude (`6` visits):** Layers `0..5` (pass 0).
  - **Core (`36` visits):** Layers `6..17` $\times$ `num_passes = 3` (`gate_rank = 64`), with `controllers.{attn,k,v,mlp}` (`[64, 4608]` down + `[2304, 64]` gain & forget) active on passes `1..2` (`24` visits).
  - **Coda (`6` visits):** Layers `18..23` (pass 0).
  - **Attention Split (`40` local / `8` global visits):** `local_layer_ids = [0..4, 6..10, 12..16, 18..22]` (`40` SWA-1024 visits); global full-attention `layers = [5, 11, 17, 23]` (`5` & `23` run once, `11` & `17` run `3×` = `8` global visits).
- **Exact Release Storage Breakdown (`model-00001-of-00001.safetensors` = `19.5259 GB`, `data_base = 148416`, `mod 16 = 0`):**
  - **NVFP4 Experts (`L0..19`):** `11.4662 GB` (`10.6787 GiB`). Each expert = `w13 [2304, 1152] U8` + `w13_scale [2304, 144] F8_E4M3` + `w2 [2304, 576] U8` + `w2_scale [2304, 72] F8_E4M3` + `F32 amax` (`4.479 MB/expert`, `35.83 MB/visit`, `fouroversix_mae` calibration).
  - **MXFP8 Experts (`L20..23` coda):** `4.2043 GB` (`3.9155 GiB`). Each expert = `w13 [2304, 2304] F8_E4M3` + `w13_scale [2304, 72] U8` + `w2 [2304, 1152] F8_E4M3` + `w2_scale [2304, 36] U8` (`8.211 MB/expert`, `65.69 MB/visit`). **Note:** actual tensor scales are **`1×32`** (`72 = 2304/32`, `36 = 1152/32`) even though `hf_quant_config.json` states `[32, 32]`.
  - **Embed + Unembed (`BF16`):** `1.8526 GB` (`embed` `926.3 MB`, real `unembed` rows `200058 × 2304 × 2 = 921.87 MB`, padded `926.32 MB`).
  - **Dense Attention (`BF16`):** `1.2920 GB` (`53.785 MB/layer`: `in_proj_all [8600, 2304]` = `wq_du` 3072 + `gate_attn` 3072 + `wr_du` 384 + `attn_sink_proj` 24 + `wk_dv` 1024 + `wv_dv` 1024 = `39.629 MB`; `wo_ud [2304, 3072]` = `14.156 MB`; plus small `sconv` & `rel_logits_proj` tensors).
  - **Loop Controllers (`BF16`):** `0.0566 GB` (`4.719 MB/layer`, `113.25 MB` streamed over passes 1–2).
  - **Router (`BF16/F32`):** `0.0142 GB` (`0.590 MB/layer`, `28.31 MB` streamed over 48 visits).
  - **Vision Tower (`BF16`):** `0.6365 GB`.
  - **DSpark Draft Sidecar (`mtp.safetensors` = `635.80 MB`, `54` BF16 tensors, `data_base = 5672`, `mod 16 = 8`!):** `qkv_o` `113.25 MB` + `mlp` (`I=9216`) `382.21 MB` + `ctx_proj` `28.31 MB` + `markov_w1 [201024, 256]` `102.92 MB` + `rnn_proj/hidden_out/norms` `9.10 MB`.
- **Compare `mlx-community/Inkling-2-Mini-oQ4e-mtp` (`16.2116 GB` weights):** Keeps `L0–19` NVFP4 (`4.50 bpw`), re-quantizes `L20–23` MXFP8 $\to$ Affine 4-bit `g64` (`2.136 GiB`), quantizes BF16 attention + embed + unembed $\to$ Affine 8-bit `g64` (`1.556 GiB`, `8.50 bpw`), stores router/controllers/queries in `F32` (`0.133 GiB`), and ships `mtp.safetensors` byte-identical (`BF16`).

### 2.2 Baseline Intelligence & Numerics Authorities
Measured quality scores from `localeval/results/` & `reference-impl/docs/results/`:
- **Official NVFP4+MXFP8 (`W4A4` on vLLM `spark2`):** GSM8K **`0.967`** (`n=1319`, effort `none`) / `0.960` (`n=25`, `high`); MMLU-8x10 **`0.950`** (`none`) / `0.9375` (`high`); IFEval **`0.920`** (`n=25`).
- **oMLX `oQ4e` (Apple M5 Max):** GSM8K **`0.980`** (`n=200`).
- **llama.cpp Metal (M5 Max / `r9700`):** `Q8_0` GSM8K `0.975`, MMLU `0.9375`; `IQ4_NL` GSM8K `0.975`, MMLU `0.950`.
- **Two Numerics Families (`W4A4` vs `W4A16`):** Official `hf_quant_config.json` enables dynamic activation quantization (`fouroversix_mae` block-16 on NVFP4; block-32 on MXFP8). Running `W4A16` (dequantized to BF16/F32 before FMA, as `intarsiaml` Metal & oMLX do) agrees with vLLM's `W4A4` oracle within KL21 **`6.35e-3`** (short) / **`1.24e-2`** (long) / **`9.84e-3`** (4k), `95.9–98.2%` greedy match, and only `~1.0 pp` difference in DSpark position-1 acceptance (`72.2%` vs `71.2%`).

---

## 3. Quantization & M5-Optimal Packing Stack

### 3.1 M5 Max Metal 4 Hardware Reality (`MacOSX27.2.sdk` MPP Audit)
Inspecting `/Applications/Xcode.app/Contents/Developer/Platforms/MacOSX.platform/Developer/SDKs/MacOSX27.2.sdk/System/Library/Frameworks/MetalPerformancePrimitives.framework/Headers/MPPTensorOpsMatMul2d.h` directly on Apple M5 Max establishes two critical hardware rules for `dynamo`:
1. **`mpp::tensor_ops::matmul2d` vs Custom SIMT Decode Kernels:**
   - Metal 4 NAX supports `matmul2d` over `half`, `bfloat`, `int8_t`/`uint8_t`, `int4b`/`uint4b`, `int2b`/`uint2b`, `metal_fp4_e2m1_format`, `metal_fp8_e4m3_format`, and `metal_fp8_e5m2_format` (plus `__tensor_ops_datatype_fp8_ue8m0`).
   - **Critical operand asymmetry (`MPPTensorOpsMatMul2d.h:52-83`):** `bfloat` pairs directly with `int8`/`int4`/`int2`, **NOT** with `metal_fp4_e2m1_format` or `metal_fp8_e4m3_format` (which pair only with `half` or `fp4`/`fp8`)!
   - **Decode (`M = 1..8`) is 100% memory-bandwidth bound, NOT compute-bound:** Arithmetic intensity is `1–16 FLOPs/B` (`< 9 TFLOPS` required at `560 GB/s`), while NAX tiles (`BM=32/64`) waste 75–97% of tile lanes at small $M$. Use **custom SIMT + SIMD-shuffle 128-bit coalesced vector GEMVs** (`uint4`/`float4` loads) for `M = 1..8`, and reserve **double-buffered NAX `matmul2d` (`ink_moe_nax3` / `half × fp4` / `bf16`)** for prefill (`M >= 16–32`) and high-concurrency batched serving (`B >= 16`).
   - **Avoid MLX `f32` multi-row NAX trap:** At $M \ge 2$, generic `f32` matmul on NAX drops to TF32 (`~1e-3` error) at ~7× higher latency (`mlx-serve` `AGENTS.md:58`); keep small $f32$ dots (router `128×2304`, message gates, depth AttnRes) inside SIMT warp reductions.
2. **M5 Layout Optimizations (Zero Quality Impact):**
   - **Pre-packed zero-copy `safetensors` sidecar / remapped cache:** Official `model-00001-of-00001.safetensors` stores `w13` interleaved (`[gate; up]` pairs) and aligns `mtp.safetensors` at `data_base % 16 = 8`. Re-packing offline once into a 128-byte-aligned `safetensors` (`w13` de-interleaved into contiguous `(gate, up)` slabs, `in_proj_all [8600, 2304]` stacked per layer, DSpark `markov_head.fold` pre-computed) enables pure zero-copy `mmap` GPU buffers (`<1.5 s` cold load vs `~8 s` + `10.4 GB` redundant host copies).
   - **In-register bit-trick dequantization (zero LUTs):**
     - **NVFP4 (`E2M1 × E4M3` g16):** Map packed nibbles to `half2` scaled by $2^{-14}$ via bit-shift (`((t & 0x00070007) << 9) | ((t & 0x00080008) << 12)`), block scale byte to `half` scaled by $2^{-8}$ via `((b & 0x7F) << 7) | ((b & 0x80) << 8)`, folding $2^{22}$ into the per-expert `amax * 2688.0f / den / 2688.0f` multiplier in epilogue (`intarsiaml` `nvfp4.metal:24-35`). **Preserve exact converter ULP order (`(amax * 2688 / den) / 2688`):** `amax / den` alone shifts by 1 ULP and can flip borderline MoE top-8 picks!
     - **MXFP8 (`E4M3 × E8M0` g32):** Half-shift E4M3 to `half2 * 256.f` times `as_type<float>(e8m0 << 23)` (`inkling2_moe_nax3.metal:65-78`), preventing M-series denormal flush and overflow on raw intermediate expert values (`>65504`, so accumulate in `f32` and apply final expert scale before narrowing to `bf16`).
   - **7-Launch Fused Layer Visit (`~2.0 ms` launch floor vs `4.89 ms` excess today):** Fuse `ink_in_proj` (stacked `[8600, 2304]` on local; 3-range `[x_q, x_k, x_v]` on global) $\to$ `ink_attn` (in-kernel `k/v_sconv` + L2 clip + V-RMS + KV append + `rel_bias` + sink-init softmax + `sigmoid(gate)`) $\to$ `oGated` / `wo_ud` $\to$ `ink_mix_route` (attn `sconv` + AttnRes + passes 1–2 controllers + `router`) $\to$ `ink_exp_gu` $\to$ `ink_exp_dn` $\to$ `ink_conv_mix` (`mlp_sconv` + next visit AttnRes/norm).

### 3.2 Tier 1 (100% Lossless): P12 (`12.016 bpw`) + Greedy `HeadScreen`
**Why P12 works on Inkling-2-Mini:** BF16 dense weights concentrate within a 16-exponent window per row (`b_n..b_n+15`), leaving an observed escape rate of just **`8.21e-5`** across all `177` dense + unembed tensors (`p12.rs:1-42`, `2026-11-21-inkling2-pack12.md`).
- **Encoding:** `codes [N, 3K/2] U8` splits 8-element chunks into `W0, W1` (`plane A`, `[8c, 8c+8)`) and `W2` (`plane B`, `[K+4c, K+4c+4)`), packing 4 pairs into the unused exponent bits (`bits 11..14`, `27..30`), plus `aux [N + 1 + E] U32` holding `(start_n << 8) | b_n` and exact escape coordinates `(col << 16) | bf16`.
- **Bandwidth & Intelligence:** Cuts dense BF16 footprint `2.214 GB -> 1.663 GB` and decode reads **`5.487 -> 4.614 GB/tok` (`-15.9%`)** with **bitwise-identical outputs** to BF16 across `R = 1..16`! Note two crucial implementation fixes over `intarsiaml`:
  1. Keep P12 active up to **$R = 8$** for speculative verify (`intarsiaml` falls back to BF16 at $R \ge 5$ due to `DENSE_ROWS_MAX = 4` because its BF16 GEMM crosses over early—writing a proper tiled SIMT/NAX `R=5..8` P12 kernel eliminates that verify cliff).
  2. Pack **`controllers` (`113.2 MB/tok`)** with P12 as well (`-28 MB/tok` lossless).
- **Greedy `HeadScreen` (`-0.23 GB/tok` extra on `unembed`):** Keep a lightweight FP8 row-normalized sketch (`~0.46 GB`) for `unembed`; screen top candidates via exact Cauchy-Schwarz upper bound `score_i <= dot_fp8(x, w_i) + ||x|| * ||err_i||`, then verify only surviving candidate rows (`mean 12.1 exact rows/tok` on `intarsiaml`) using P12/BF16! **Rule:** Enable `HeadScreen` **only on greedy 1-row steps**; `verify` passes ($R \ge 2$) and `T > 0` sampled full-vocab softmax gain `<=0.4%` (`2026-11-25-inkling2-verify.md`).

### 3.3 Tier 2 (High-Intelligence Calibrated): Mixed Sensitivity Quantization
When pushing past `4.39 GB/tok` (`128 tok/s` floor), target sensitivity is starkly bimodal:

| Tensor Group | Unique Bytes (`BF16/Raw`) | Streamed / Token (`48` visits) | Observed / Analytical Sensitivity | Recommended Tier 2a (`No Calib`) | Recommended Tier 2b (`Calibrated AWQ+GPTQ`) | Byte Delta vs Native |
|---|---:|---:|---|---|---|---|
| **`wq_du`, `gate_attn`, `wo_ud`, `wk_dv`, `wv_dv`** | 1.24 GB | **2,536.7 MB** | Smooth under per-row FP8 (`KL < 1e-2` total) & AWQ+GPTQ NVFP4 (`g16`) | **Per-Row FP8 E4M3** | **Calibrated NVFP4 (`4.50 bpw`)** | `-1.82 GB/tok` |
| **`wr_du` (`[384, 2304]`)** | 42.5 MB | **42.5 MB** | **HIGH** (`rel_l2_clip`, 16-dim pos bias collapse in RTN 4-bit) | **Per-Row FP8 E4M3** | **Per-Row FP8 E4M3** (or P12) | `-21 MB/tok` |
| **`attn_sink_proj` (`[24, 2304]`)** | 2.65 MB | **2.65 MB** | **HIGH** (controls softmax denominator mass `s_h` across every head!) | **P12 or Per-Row FP8** | **P12 or Per-Row FP8** | `-0.7..-1.3 MB/tok` |
| **`sconv.weight_proj` (4 global layers)** | 1.18 MB | **2.36 MB** | **HIGH** (per-token dynamic causal conv tap shifts) | **BF16 / P12** | **Per-Row FP8 / BF16** | `-0..1 MB/tok` |
| **`unembed` (`200058 × 2304`)** | 921.9 MB | **921.9 MB** | `+1.6e-4` KL in per-row FP8 (`+6%` tok/s); higher risk in 4-bit without outlier protection | **Per-Row FP8 E4M3** | **Per-Row FP8** (opt: NVFP4 w/ top-K outlier FP8 rows) | `-460 MB/tok` |
| **`controllers` (12 core × passes 1–2)** | 56.6 MB | **113.2 MB** | Moderate (`tanh(gain)`/`tanh(forget)` feedback) | **P12 (lossless)** | **Per-Row FP8 E4M3** | `-28..-56 MB/tok` |
| **`router` (`[128, 2304]` × 48)** | 14.2 MB | **28.3 MB** | **CRITICAL** (top-8 pick boundary flips amplify into wrong experts!) | **BF16 / P12** | **BF16 / Per-Row FP8** | `-0..-14 MB/tok` |
| **`L0–19` Experts (44 visits)** | 11.47 GB | **1,576.7 MB** | Native NVFP4 `fouroversix_mae` — **DO NOT TOUCH** | **Native NVFP4** | **Native NVFP4** *(hot-expert sorted)* | `0 MB/tok` |
| **`L20–23` Coda Experts (4 visits)** | 4.20 GB | **262.8 MB** | Have near-BF16 MXFP8 masters; `oQ4e` proved Affine Q4_g64 keeps GSM8K `0.980` | **Native MXFP8** | **Calibrated NVFP4** *(opt-in; saves 1.91 GB RAM, 119 MB/tok)* | `-119 MB/tok` |

**Three Concrete Engineering Wins for `inkling-2-mini-dynamo`:**
1. **Fix Shared `[q | r | gate | sink]` Scale Bug:** Quantizing `in_proj` with one shared block scale caused `intarsiaml`'s 1 remaining Metal FP8 confident miss because `attn_sink_proj` (`24` rows) and `wr_du` (`384` rows) have completely different dynamic ranges from `wq_du` (`3072` rows). Storing **independent per-row (or per-subtensor) scales** eliminates misses cleanly.
2. **Zero-Cost AWQ Channel Smoothing on Sliding Layers:** On all `40` local visits, `wq_du`, `gate_attn`, `wr_du`, `attn_sink_proj`, `wk_dv`, and `wv_dv` share one `attn_norm` input `x`. Thus AWQ channel scales $s \in \mathbb{R}^{2304}$ ($W' = W \operatorname{diag}(s)$) fold offline into `attn_norm.weight' = attn_norm.weight / s` at **zero runtime cost**! Use **3-pass pooled Hessian** calibration (`H = sum_{p=0..2} X_p^T X_p`) for core layers `6..17` so GPTQ/AWQ weights balance across all 3 loop passes simultaneously, then promote the highest-KL layers to FP8 until `KL21 < 1e-2` with `0` confident misses.
3. **Zero-Cost Cold-Expert Contiguous Ordering:** With 128 GB unified RAM, dynamic expert pruning or SSD offloading hurts quality without solving any capacity problem (entire model is `19.5 GB`). Instead, profile expert selection frequencies per `(layer, pass)` on calibration prompts and **permute expert indices `0..127` offline (permuting `gate.weight/bias` + `w13/w2` together — mathematically exact!)** so hot experts sit contiguously in virtual memory, improving page-table TLB & SLC hit rates during batched verify/prefill.

### 3.4 Custom 3-Bit / 3.5-Bit / Hadamard-Rotated (`QuaRot`/`SpinQuant`/`EXL3`) vs Calibrated NVFP4
Should `dynamo` build custom 3-bit / 3.5-bit Hadamard-rotated (`QuaRot` / `SpinQuant` / `EXL3` trellis) kernels? **Quantitatively, No:**
- **Structural blocker against full-model `QuaRot`/`SpinQuant`:** Inkling-2-Mini is *not* an orthogonal residual Pre-LN transformer. Between layers it applies non-orthogonal **AttnRes depth softmax** over stacked blocks, **cross-pass `tanh(gain)`/`tanh(forget)` controllers**, **per-head `q_l2_clip` / `rel_l2_clip` / unweighted `V-RMS`**, and **4 `sconv` causal convolutions** (`K=4`). None of these commute with a global Hadamard matrix $H$.
- **Per-linear Randomized Hadamard (`RHT-128`, EXL3-style) vs Calibrated NVFP4 (`4.50 bpw`) on dense attention:**
  - `wq_du`/`gate_attn`/`wk_dv`/`wv_dv`/`wo_ud` = `1.29B` unique weights (`2,537 MB/tok` BF16).
  - **Calibrated NVFP4 (`4.50 bpw`)** = **`713 MB/tok`** (`nv_x2` 3-instruction bit-shift unpack, **zero LUT**, per-16 `E4M3` fine scales).
  - **RHT 3.5-bit (`3.50 bpw`)** = **`554 MB/tok`** — saves only **`159 MB/tok` (`0.28 ms` @ 560 GB/s, `~5%` of total 3.0 GB/tok step!)**, while forcing a `7`-stage runtime Walsh-Hadamard butterfly (`O(d log d)`) on every activation vector across 48 visits plus slower LUT/trellis unpack and worse outlier tolerance than per-16 `E4M3` block scales.
- **Exception:** An offline **per-linear RHT-128 paired with NVFP4** is trivial to toggle *only* on `unembed` or `wo_ud` if calibration spots a stubborn high-kurtosis column that won't fit `g16 E4M3` range—zero architectural disruption.

### 3.5 Weight Byte Floor & M5 Max Roofline Comparison (`T = 1`, `KV = 0` Floor)

| Configuration | Active GB/tok | Δ vs Native | @614 GB/s Peak | @560 GB/s Practical | @520 GB/s Conservative |
|---|---:|---:|---:|---:|---:|
| **A. Native BF16 + NVFP4/MXFP8** | **5.487** | — | 111.9 tok/s | 102.1 tok/s | 94.8 tok/s |
| **B. Tier 1 Lossless P12 (`in_proj`+`wo`+`unembed`+`ctrl`)** | **4.614** *(4.386 w/ Screen)* | -0.873 (-1.10) | 133.1 *(140.0)* | 121.4 *(127.7)* | 112.7 *(118.6)* |
| **C. Tier 2a Guarded FP8 (per-row attn + unembed, P12 ctrl)** | **3.713** | -1.774 | 165.3 tok/s | 150.8 tok/s | 140.0 tok/s |
| **Reference: `oQ4e` weights** (`Q8_g64` attn/head, `Q4_g64` L20–23, `F32` ctrl/router) | **3.866** | -1.621 | 158.8 tok/s | 144.8 tok/s | 134.5 tok/s |
| **D. Tier 2b Mixed NVFP4 (main attn) + FP8 (`wr/sink/head/ctrl`)** | **3.137** | -2.350 | 195.7 tok/s | 178.5 tok/s | 165.8 tok/s |
| **E. Tier 2b+ Mixed NVFP4 (main + coda L20–23) + FP8 (`wr/sink/head/ctrl`)** | **3.004** | -2.483 | 204.4 tok/s | 186.4 tok/s | 173.1 tok/s |
| **F. Aggressive Mixed (NVFP4 main + coda + `unembed`)** | **2.801** | -2.686 | 219.2 tok/s | 199.9 tok/s | 185.6 tok/s |

*(Insight: Notice **`oQ4e` already has a `3.87 GB/tok` weight floor** (`145 tok/s` ceiling @ 560 GB/s)! It only ran at `48–52 tok/s` in oMLX because MLX framework dispatch overhead added `~12–15 ms/step`, NOT because `8`-bit dense weights are slow. Note also this aligns cleanly with [runtime-and-bench-plan.md](../research/runtime-and-bench-plan.md) Stack C: pure C++20/Obj-C++20 + Metal 4 `.metallib` runtime fed by Python/MLX `0.32.4` offline weight packers.)*

---

## 4. KV Cache Quantization, Attention Sinks & SSD Serialization

### 4.1 Inkling-2 Cache Anatomy & The `K` vs `V` Asymmetry
1. **83% of Visits Are Bounded Rings:** `40` of `48` visits use `sliding_window = 1024`. Once context reaches `1024`, their KV read traffic saturates at **`167.77 MB/tok`** in BF16 (versus `32.77 KB/tok` growing linearly across the `8` global visits `[5, 11(×3), 17(×3), 23]`). Consequence: **at single-stream `<=4k` context, BF16 KV is only `0.302 GB/tok` (`5.5–10%` of decode bytes)**; KV quantization primarily unlocks **32k–128k+ long context**, **multi-stream concurrency (`B >= 8`)**, and **prefix SSD cache capacity/load latency**.
2. **Sinks (`attn_sink_proj`) vs Positional Anchors:** Inkling-2 does *not* rely on a static token-0 KV vector to dump attention mass; instead every query token projects a dynamic **per-head sink logit $s_h = x_q \cdot w_{\text{sink}, h}$** (`[24, 2304]`), initializing online softmax `(m = s_h, l = 1.0, acc = 0)` (`rel_logits` handles position offsets up to `rel_extent = 1024`). Still, initial prompt tokens `[0..4)` can exhibit high-norm boundary behavior; keep `[0..4)` + a recent sliding hot window (`W_hot = 64–128` tokens) uncompressed (`BF16`) to preserve prompt-anchor precision at `<1%` footprint overhead for `>=4k`.
3. **Why `V` Quantizes Cleanly While Naive `K` Fails (`2026-10-15-metal-kv-quant.md`):**
   - **`V` is unweighted-RMS normalized before cache write (`RMS(v) = 1.0`):** `v_sconv` outputs pass through parameter-free RMS normalization (`AGENTS.md:20`), stripping dynamic-range spikes! Thus **`V int8 (block=32)` achieved `KL = 4.60e-4` (lossless against `BF16` `3.70e-4`)**, and even **`V Q4_0 (block=32)`** stays tight once stabilized by unit-RMS inputs.
   - **`K` is `L2`-clipped (`||k||_2 <= qk_clip`) without per-channel flattening:** Channel outliers persist across tokens after `k_sconv`, causing `K int8 (block=32)` to fail G3 (`KL = 4.46e-3`) unless shrunk to `block=4` (`6.94e-4`). Meanwhile `FP8 E4M3` KV fails both on quality (`KL = 5.9e-3..9.8e-3`) and Metal ALU cost (no native `fp8` registers; unpack adds shifts + denormal traps).

### 4.2 Asymmetric Per-Head-Group KV + `WHT-128` Zero-Inner-Loop-Overhead Rotation
Because Inkling-2's `K` inner product uses orthogonal Euclidean dot products $q^\top k$ (while `rel_bias` reads `r · P` independently of `K`!):
$$(\mathbf{H}_{128}\mathbf{q})^\top (\mathbf{H}_{128}\mathbf{k}) = \mathbf{q}^\top \mathbf{H}_{128}^\top \mathbf{H}_{128}\mathbf{k} = \mathbf{q}^\top \mathbf{k}, \qquad \|\mathbf{H}_{128}\mathbf{k}\|_2 = \|\mathbf{k}\|_2$$
- **Design (`Asym-WHT-Q8/Q4`):**
  1. **On Cache Append (`ink_attn`):** Apply fast `7`-stage in-register Walsh-Hadamard transform $\mathbf{H}_{128}$ to **`K` once per new token** before quantizing `K` to **`Q8_0 (block=32, 1.0625 B/el)`** (Tier 1/2 near-lossless) or **`Q8_0 (block=16, 1.125 B/el)`**; quantize unit-RMS `V` directly (no WHT needed!) to **`Q8_0 (b32)`** (`Near-Lossless`) or **`Q4_0 (b32, 0.5625 B/el)`** (`Long-Ctx / High-Concurrency`).
  2. **On Decode Attention:** Apply $\mathbf{H}_{128}$ **once per step to `Q`** inside `ink_attn` before scanning keys. Inside the `0..N` inner key loop, **zero Hadamard inverse is ever computed**—just `int8`/`int4` vectorized dot product + `half` scale!
  3. **Anchor & Hot-Tail Protection:** Pin positions `[0..4)` and `[N - 64 .. N)` in a small `BF16` tail buffer (`68` rows max), flushing quantized `32`-token blocks cleanly into paged slabs once full.

| Context Length `N` | BF16 KV Read/tok | `Q8_b32` Sym Read/tok | `WHT K-Q8b16 + V-Q4b32` Read/tok | BF16 Pool Mem *(w/ 2048 slack)* | `Asym K-Q8b16+V-Q4b32` Mem *(w/ 2048 slack)* |
|---:|---:|---:|---:|---:|---:|
| **1,024** | 0.201 GB/tok | 0.107 GB/tok | **0.085 GB/tok** | 0.54 GB | **0.23 GB** |
| **4,096** | 0.302 GB/tok | 0.160 GB/tok | **0.127 GB/tok** | 0.64 GB | **0.27 GB** |
| **16,384** | 0.705 GB/tok | 0.374 GB/tok | **0.297 GB/tok** | 1.04 GB | **0.44 GB** |
| **32,768** | 1.242 GB/tok | 0.660 GB/tok | **0.524 GB/tok** | 1.58 GB | **0.67 GB** |
| **65,536** | 2.315 GB/tok | 1.230 GB/tok | **0.977 GB/tok** | 2.65 GB | **1.12 GB** |
| **131,072** | 4.463 GB/tok | 2.371 GB/tok | **1.883 GB/tok** | 4.80 GB | **2.02 GB** |

### 4.3 SSD Prefix Serialization Format (`256`-Token Global Pages + Leaf Ring Snapshots)
Storing full 48-visit KV tensors inside every SSD prefix block bloats multi-turn snapshots (`>25×` over global layers) and triggers rotating ring-index corruption (`oMLX` `_clamp_rotating_meta_states` workarounds). Design the disk store in two separated tiers:
1. **Shared Content-Addressed `256`-Token Global Pages (`<dir>/<build_fp>/pages/<hash>.ips`):**
   - Stores **only the 8 global visits** (`[5, 11(×3), 17(×3), 23]`): **`8.39 MB/page`** (BF16) or **`3.54 MB/page`** (`K-Q8b16 + V-Q4b32`).
   - Layout: Fixed `4096`-byte aligned binary header (`magic="IDKP"`, `format_ver`, `page_tokens=256`, `kv_dtype`, `build_fp` salting model/quant/chunk-schedule, `sha256_tokens`) + contiguous `(K_quant, K_scales, V_quant, V_scales)` slabs for direct `pread(..., F_NOCACHE)` or zero-copy `mmap` into unified GPU memory.
2. **Leaf Turn/Boundary Tail Snapshot (`<dir>/<build_fp>/tails/<entry_hash>.idt`, async background write):**
   - Stores **canonicalized unrolled state** (never raw ring cursors!) at turn/header boundaries (`<|im_start|>assistant\n`):
     - `40` active SWA-1024 KV tails (up to `1024` tokens: `167.77 MB` BF16 or `~70.8 MB` Asym-KV; only populated length `min(N, 1024)` stored!).
     - `48` `sconv` histories (`K-1 = 3` rows $\times$ `[K(1024), V(1024), attn(3072), mlp(2304)]` = `4.28 MB` F32 or `2.14 MB` BF16).
     - **DSpark State Tail:** `3`-layer $\times$ `min(N-1, 1023)` rotated context KV (`6.29 MB` max BF16) + `f_rnn [2304]` (`4.6 KB`), so restored turns draft immediately at full acceptance without cold-priming DSpark!

---

## 5. Speculative Decoding & Custom Drafter Stack

### 5.1 Native DSpark MTP7 Architecture & Why oMLX Failed (`probe ratio = 0.948`)
**How DSpark Works (`mtp.safetensors`, `mtp_config`):**
- Takes `4` target hidden-state taps entering visits **`[5, 23, 41, 48]`** (`target_layer_ids`: post-prelude L5 enter, end of pass 0/pass 1 core exits entering visit 23 & 41, final normed output `48`), feeding `3` dense transformer layers (`I = 9216`, `local_layer_ids = [0, 2]`, layer `1` full-attention, `rope_theta = 1e6`) over a parallel **`block_size = 8`** sequence: `[anchor (committed t1), mask_embed × 7]`.
- Each layer blends the 4 taps via `softmax(fuse_weight[i])` + `dflare_norm`, projecting `k_ctx`, `v_ctx` for context positions `[N - 1023 .. N)`.
- Post-transformer hidden states `[7, 2304]` pass through `lm_head` once in parallel to produce `base_logits [7, 200058]`, then a sequential rank-256 **RNN Markov Head** chains left-to-right across steps `j = 0..6`:
  $$\text{fed}_j = [\text{state}_{j-1}, \; W_{\text{prev}}[t_{j-1}], \; h_j, \; f_{\text{rnn}}], \quad \text{logits}_j = \text{softcap}_{30}\!\big(\text{base\_logits}_j + \text{fold}(\tanh(p_{\text{lat}, j}))\big)$$
  where $\text{fold} = W_{\text{lm\_head}} W_{\text{hidden\_out}}^\top \in \mathbb{R}^{256 \times V}$ is pre-computed at load time (`draft.zig:135-140`, `speculator.py:59-77`).
- **vLLM `dspark` (`Inkling2DSparkSpeculator`):** Fixes `num_speculative_tokens = 7` and disallows adaptive depth (`speculator.py:21`). Supports `draft_sample_method = "greedy"` (one-hot draft mass) or `"probabilistic"` (samples stochastically from `markov_logits` and stores full draft logits for exact standard rejection ratio at higher VRAM cost, `config/speculative.py:737-743`).

**Forensic Diagnosis of Why oMLX DSpark Failed (`20261120-222536-endor-inkling-omlx-none-endor-omlx-oq4e-dspark`):**
Inspecting `localeval/results/20261120-222536.../probe.json`, `summary.md`, `omlx-serve.log:179-230`, `omlx/patches/inkling2/dspark.py`, `dflash/drafter.py:152`, and `batch_generator.py` identifies **four exact bugs**:
1. **`context_copy` was left `False` for Inkling-2:** Unlike `minimax_m3_dspark.py:297`, `inkling2/dspark.py` never set `drafter.context_copy = True` (`dflash/drafter.py:152` defaults `False`). Consequently, `localeval`'s repeating `probe-copy` prompt (`378` raw / `407–412` templated tokens) bypassed zero-cost `ContextCopy` and ran neural DSpark, getting only `51.6%–56.1%` accept (`MTP[14]=56.1%`, `MTP[15]=51.6%`) and `48.84 tok/s` vs `51.52 tok/s` prose (`spec_probe_ratio = 0.948 < 1.05`, triggering arm abort!).
2. **Premature Adaptive Parking (`EXIT_STREAK = 16` against slow `1.15×` target verify):** In `MTP[11]` (one of the `probe-copy` calls!), oMLX's slow un-fused `gather_qmm` verify tripped `_MtpDepthController`'s `t[0] * 1.15` margin (`accept 79/150 = 52.7%`) and **parked MTP completely for 128 standard tokens**, dragging copy speed below prose.
3. **No Per-Step Confidence Cutoff:** oMLX adjusted depth *between cycles* via a slow EMA (`ALPHA = 0.08`) instead of pruning *within the block* using Markov probabilities `cumprod(p_1..p_k) >= cut`, wasting verify rows on low-confidence tokens (`d0=740` in `MTP[8]`).
4. **Full-Vocab Markov Head + Broken Layer-1 Windowing + Wrong Weight Precision:** Running `[V, 256]` fold and `lm_head` across all 7 rows took `mtp = 490 ms` (~2–3 ms/cycle), `inkling2/dspark.py:11-12` mistakenly applied `sliding_window` to DSpark Layer `1` (which is **full-attention** in `mtp_config`, `local_layer_ids = [0, 2]`), and quantized DSpark layers to affine 8-bit without fast fused kernels.

### 5.2 Making DSpark Run Sub-1 ms on M5 Max
A native BF16 DSpark round (`~1,225 MB` active reads even after top-64 fold) has a **`2.19 ms` pure bandwidth floor** (`~2.6–3.7 ms` with launches) — **too slow** when a Quantized Tier 2b target step is only `~7.2 ms`! Remember a fundamental theorem of speculative decoding: **under exact rejection sampling, quantizing or approximating the DRAFTER has ZERO effect on target output distribution!** We can optimize DSpark aggressively:

| DSpark Variant *(Target stays lossless/Tier-2b)* | Body Bytes (`ctx+qkv_o+mlp+rnn`) | Draft `lm_head` Reads | `markov_fold` Reads (`7` steps) | Total Draft DRAM Traffic | M5 Max Floor (`@560` / `@614 GB/s`) |
|---|---:|---:|---:|---:|---:|
| **oMLX / Naive Full-Vocab Fold** | 532.8 MB BF16 | 921.9 MB BF16 | `7 × 102.4 MB` = 717 MB | ~2,172 MB | `3.88` / `3.54 ms` |
| **Tier 1 Lossless Target: BF16 DSpark + P12 `lm_head` + Top-64 Fold** | 532.8 MB BF16 | 692.3 MB P12 | `7 × 32.8 KB` = 0.23 MB | **1,225.1 MB** | `2.19` / `2.00 ms` |
| **Tier 2a Shared FP8: Q8/FP8 DSpark + FP8 `lm_head` + Top-64 Fold** | 271.7 MB | 461.9 MB FP8 | 0.23 MB | **733.6 MB** | `1.31` / `1.19 ms` |
| **Tier 2b Sub-1ms Opt A: NVFP4/Q4 DSpark + NVFP4 Draft `lm_head` + Top-64** *(183 MB+260 MB sidecar in 128 GB RAM)* | **154.5 MB** *(Q4)* | **259.4 MB** *(NVFP4)* | 0.23 MB | **413.9 MB** | **`0.74`** / **`0.67 ms`** |
| **Tier 2b Sub-1ms Opt B: FP8 DSpark + Top-65k Freq-Shortlist `lm_head` (w/ BF16/FP8 fallback if top-64 < threshold)** | 271.7 MB | **151 MB** *(FP8 65k)* | 0.23 MB | **423 MB** *(hot path)* | **`0.76`** / **`0.69 ms`** |

**Four Essential Sub-1ms Engineering Rules:**
1. **Top-64 Candidate-Only Markov Fold (`-717 MB/round`!):** At each step `j = 0..6`, take top-64 indices of `base_logits[j]` (since `markov_fold` latent perturbations rarely elevate tokens outside base top-64; verified in `intarsiaml`!). Evaluate `dot(latent_j, fold[:, cand_64])` on only `64` rows (`32.8 KB`), reading `markov_fold` **once into SLC/L1** instead of `102.4 MB × 7`!
2. **Persistent Context K/V Cache:** Only project `k_ctx`, `v_ctx` for the `1..5` newly committed tokens per round (`draft.zig:185-230`), not all `1023` context tokens! Amortizes `ctx_proj` compute (though `28.3 MB` weights still stream when `fresh >= 1`; skip projecting Layer `1` / `ctx` entirely when `0` tokens committed, and remember Layer `1` uses full `1024`-token context while `0, 2` are `local_layer_ids`).
3. **Always Pair Draft-Head Quantization with `Top-K`/`NVFP4` Only on `mtp` (Keep `intarsia` Regressions in Mind):** Note `intarsiaml` saw `DSPARK_LAYERS=fp8` regress on BF16-optimized `MatmulFp8` `wo` GEMV (`295 GB/s`, `68.5 -> 64.0 tok/s`)! **Gate requirement:** Any Q8/FP8/NVFP4 DSpark path in `dynamo` must hit `>= 500 GB/s` kernel efficiency (`< 0.90–1.05 ms` measured draft round) *before* replacing BF16/P12! With a `~414 MB` Q4/NVFP4 DSpark + NVFP4 draft `lm_head` sidecar (leaving target `lm_head` untouched in `P12` or `FP8`!), **draft latency drops to `~0.85–1.0 ms` total with ZERO target-output change**.
4. **Compute Anchor `t1`'s Embedding Inside Verify-Commit:** Do not wait for host synchronization between commit and draft. Keep `embed(t1)` + `4` taps in GPU ring buffers so DSpark fires immediately asynchronously.

### 5.3 Cross-Loop & Batched-Verify MoE Synergy (`U(R)` Expert Sharing)
On dense models, verifying $R=8$ tokens reads weights once ($1.0\times$ traffic). On Inkling-2-Mini (`128` experts, `top-8` per visit $\times 48$ visits), verifying $R$ rows reads dense weights once + **the union $U(R)$ of distinct routed experts**. Crucially, **real consecutive tokens exhibit strong routing correlation**, yielding a massive discount vs independent coupon collector $U_{\text{ind}}(R) = 128(1 - (120/128)^R)$:

*(Verified against observed `intarsiaml` `U(R)` on 2564 greedy tokens; `1` expert across 48 visits = `229.9 MB` native [`44×4.479 + 4×8.211`] or `215.0 MB` all-NVFP4.)*

| Verify Rows `R` | `U_ind(R)` *(Coupon Collector)* | `U_real(R)` *(Observed)* | Marginal Experts `ΔU` | Native Total (`3.65 GB` dense) | Tier 1 P12 Total (`2.77 GB` dense) | Tier 2b Mixed Total (`1.20 GB` dense) | Tier 2b Ratio `T(R)/T(1)` |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **1** *(plain)* | 8.0 | **8.0** | — | 5.49 GB (`1.00×`) | 4.61 GB (`1.00×`) | **3.00 GB** (`1.00×`) | `1.00×` |
| **2** (`K=1`) | 15.5 | **12.5** | +4.5 | 6.52 GB (`1.19×`) | 5.65 GB (`1.22×`) | **3.97 GB** (`1.32×`) | `1.32×` |
| **3** (`K=2`) | 22.5 | **16.0** | +3.5 | 7.33 GB (`1.34×`) | 6.45 GB (`1.40×`) | **4.72 GB** (`1.57×`) | `1.57×` |
| **4** (`K=3`) | 29.1 | **18.9** | +2.9 | 7.99 GB (`1.46×`) | 7.12 GB (`1.54×`) | **5.35 GB** (`1.78×`) | `1.78×` |
| **6** (`K=5`) | 41.1 | **23.7** | +2.4/row | 9.10 GB (`1.66×`) | 8.22 GB (`1.78×`) | **6.38 GB** (`2.12×`) | `2.12×` |
| **8** (`K=7`) | 51.6 | **27.6** | +1.9/row | 9.99 GB (`1.82×`) | 9.12 GB (`1.98×`) | **7.22 GB** (`2.40×`) | `2.40×` |

**Two Deep Engineering Consequences:**
1. **Fused Multi-Token Union MoE Kernel (`ink_moe_verify_union`):** Notice at $R=4..8$, experts grow from `34%` of bytes ($R=1$) to **`58–62%`** (Tier 2b)! Never run `R` separate per-token expert GEMVs (which reload overlapping experts!). Instead:
   - Bucket the `R × 8` picks on-device into unique `(expert_id, bitmask_of_rows_0..7)` pairs (`popcount(bitmask)` tokens sharing each expert!).
   - Stream each unique expert **once** into registers, computing `w13` + softcap-SwiGLU + `w2` across only the active rows in `bitmask` (`R <= 8` fits natively in registers—eliminating `intarsiaml`'s `318 GB/s` un-unionized down-proj bottleneck and avoiding global `moe_group` overhead until `R >= 16`!).
2. **Why Quantizing Dense Weights Shifts the Optimal Speculative Depth Slightly Down:** Shrinking dense bytes from `3.65 GB -> 1.20 GB` raises the *relative* cost per additional verify row $r = \Delta T_v / T_v(1)$ (`~0.14` $\to$ `~0.24`), shifting optimal `cut(r)` from `0.50` toward **`~0.58–0.65`** on noisy prose while still verifying `K=5..7` whenever `cumprod` stays high (e.g. code/reasoning).

### 5.4 Adaptive Confidence Gating vs Tree Speculation vs Exact Rejection Sampling
- **Oracle Greedy Acceptance Baseline (`2564` anchors, `analysis.md`):**
  - Overall `P(accept >= j)` (`j = 1..7`): **`[0.722, 0.521, 0.384, 0.293, 0.230, 0.189, 0.152]`** (conditional `[0.722, 0.722, 0.737, 0.764, 0.785, 0.820, 0.804]`; `E[tokens/round] = 3.491` at `K=7`).
  - By domain (accepted drafts / total tokens at `K=7`): `count = 6.77` (`100% P1`), `code = 4.18` (`93.3% P1`, `5.18` tok/rnd), `chat_reasoning = 2.63–2.67` (`78–80% P1`), `prose = 0.61–0.77` (`40–43% P1`).
- **Dynamic Confidence-Gated Linear Drafting (`cut(r) = clamp(1.34 * sqrt(r), 0.30, 0.80)`):**
  - Mirror `mlx-serve`'s online estimator (`plugin.zig:290-341`): maintain rolling least-squares slope $r = (\Delta T_v / \Delta K) / T_1$ from real hardware timings.
  - Truncate the drafted block before verify at the largest $k \in [0, 7]$ where $\prod_{j=1}^k p_j \ge \text{cut}(r)$ (always stop before an EOS/stop token!).
  - Result: **Prose** verifies $R=1..2$ (zero wasted expert unions!), while **code/reasoning** automatically stretches to $K=5..7$! On Tier 2b (`Td = 0.90 ms`), adaptive gating lifts overall greedy speed **~212 $\to$ ~236 tok/s** vs fixed `K=5/7` (saving `~1.8–2.5 ms/round` on uncertain tokens).
- **Why Tree Speculation Mostly Loses Here (and the Narrow Exception):**
  - Suppose at step 1 `P1 = 0.45`, `P2 = 0.35`. A depth-3 binary tree verifying `R=8` nodes adds only ~`0.15–0.25` expected tokens on uncertain steps while paying **full `U(8) = 27.6` experts** (`+2.9..+4.2 ms` extra expert traffic) *and* forcing custom tree attention masks + arbitrary-stride parent pointers into `48` `sconv` (`K=4`) rings and SWA-1024 KV append!
  - **Only plausible Tier 3 experiment (strictly conditional):** A tiny **depth-2 "Fork-1"** (`1` root + `2` step-1 branches when `p1 in [0.40, 0.70]` and `p1 + p2 > 0.85`, capped at `R <= 4`), evaluated only *after* `ink_moe_verify_union` makes `R=3->4` cheap (`r <= 0.16`).
- **Exact Lossless Rejection Sampling (`T = 0` & `T > 0`):**
  - Apply **`final_logit_softcapping = 30.0` (`30 * tanh(logits / 30)`)** on *both* draft and target logits *after* slicing to `unpadded_vocab_size = 200058` and *before* temperature/top-p/softmax normalization (catching the `inkling2_verify_softcap` bug!).
  - **`T = 0` Greedy:** Accept longest prefix `d_j == argmax(target_j)`, emit `accepted + 1` tokens (`bonus = argmax(target_{accepted})`). Zero rollback if verify runs `Open/Commit` on scratch rows and appends only `1..accepted+1` to live KV/conv rings (`draft.zig` / `kernels.Open+Commit` pattern)!
  - **`T > 0` Probabilistic Sampling:** Store either exact top-$P$ filtered log-probs `q_j` or full draft probability scalars `q_j(d_j)` from DSpark (`draft_sample_method = "probabilistic"`). At verify position `j`, accept if $u_j < \min(1, p_j(d_j) / q_j(d_j))$; on first rejection at `j`, resample $t \sim \operatorname{norm}(\max(0, p_j - q_j))$ from pre-generated keyed device PRNG uniforms (`u_j`), keeping full distribution equivalence (**verified via chi-square & seeded parity tests**) so real `temperature = 1.0` chat gets the full `+25–45%` boost without skipping `T > 0` requests (`intarsiaml` currently skips all `T > 0` calls!).

### 5.5 Loop-Skip Self-Speculation & The 3-Stage Hybrid Cascade
Could Inkling-2's `6 + 12×3 + 6` loop enable zero-weight self-speculation (exiting after Pass 0, like *LoopSpec* / *LoopCache*)? Our exact byte audit proves **no—Loop-Skip is dominated by DSpark in every regime**:

| Metric (Native BF16+Experts / Quantized Tier 2b) | Loop-Skip Pass-0 Only (`18` visits) | Loop-Skip Pass-0 + Coda (`24` visits) | Parallel DSpark MTP7 (`Tier 1 P12` / `Tier 2b Sub-1ms`) | Suffix-Automaton Prompt-Lookup |
|---|---:|---:|---:|---:|
| **Extra Weight Footprint** | **0 MB** | **0 MB** | `636 MB` / `443 MB` *(tiny vs 19.5 GB)* | **~0 MB** *(host index)* |
| **Traffic per Draft Token** | `2.55 GB` / `~1.48 GB` *(×K sequential!)* | `3.21 GB` / `~1.85 GB` *(×K sequential!)* | **`0.17 GB`** / **`0.06 GB`** *(parallel K=7)* | **`0 B`** *(<5 µs CPU)* |
| **KV / Conv State Cleanliness** | **Stale Pass 1 & 2 KV/conv (`24` slots)!** | **Stale Pass 1 & 2 KV/conv (`24` slots)!** | **100% clean** (reads trunk taps only) | **100% clean** |
| **Verdict** | **Reject as primary drafter** | **Reject as primary drafter** | **Stage 1 Workhorse** | **Stage 0 Zero-Cost Booster** |

Even if pipelined across passes (`LoopSpec`), a 3-row core sweep reads `U(3) = 16.0` experts/layer for `1` effective token/step, whereas a `3`-token verify under quantized DSpark amortizes `U(4) = 18.9` experts across `2.6–3.0` tokens with `0.9 ms` parallel draft latency.

**Recommended 3-Stage Hybrid Cascade for `dynamo`:**
1. **Stage 0 (`<5 µs` CPU): Suffix-Automaton / `ContextCopy` Prompt-Lookup** over `[prompt_tokens || generated_tokens]`. If the current `>=3`-token suffix matches earlier context (`n-gram >= 3`, longest match wins, max draft `K_copy = 12..16`), propose `K_copy` tokens directly at **$T_d = 0$ ms** (yielding **`424–495 tok/s`** on code edits, JSON schemas, RAG quotes, and multi-turn repetition!).
2. **Stage 1 (`0.8–1.7 ms` GPU): Quantized DSpark MTP7 + Adaptive `cut(r)`** whenever Stage 0 misses (`>= 3` suffix absent), plus optional heuristic hysteresis (`if copy fails twice consecutively, require suffix >= 5`).
3. **Stage 2 (Emergency Fallback Only):** Single-pass Loop-Skip (`K=1`) *only* if serving a stripped checkpoint lacking `mtp.safetensors`.

### 5.6 End-to-End Speedup Summary on Apple M5 Max (`560 GB/s` Practical, Fused Engine)

*(Modelled from verified byte counts + observed `U(R)` + fused kernel fixed overhead `1.8–2.2 ms`; compare against `oMLX` `48.8–51.5 tok/s` and `intarsiaml` current Metal `79.0 plain / 84–94 spec`.)*

| Regime / Workload | Tier 1 Lossless (`P12` + `BF16 DSpark`) | Tier 2a (`FP8` + `FP8 DSpark`) | Tier 2b (`Mixed NVFP4/FP8` + `Sub-1ms DSpark`) |
|---|---:|---:|---:|
| **Plain Decode (`T=1`, `R=1`)** | `~96 tok/s` (`10.4 ms`) | `~116 tok/s` (`8.6 ms`) | **`~140 tok/s`** (`7.2 ms`) |
| **Overall Greedy Spec (`Fixed K=3` / `K=5`)** | `146` / `156 tok/s` | `173` / `180 tok/s` | **`200` / `206–212 tok/s`** |
| **Overall Greedy Spec (`Adaptive cut`, est `3.05 tok @ R~4.2`)** | **`~168 tok/s`** (`1.75×`) | **`~198 tok/s`** (`1.70×`) | **`~236 tok/s`** (`1.69×`) |
| **Code / Reasoning Peak (`E[tok]=5.18 @ K=7`)** | **`~234 tok/s`** (`2.44×`) | **`~267 tok/s`** (`2.31×`) | **`~311 tok/s`** (`2.23×`) |
| **Code Edit / RAG / Verbatim (`Stage 0 Suffix-Automaton`, `14.5/16` tok)** | **`~424 tok/s`** (`4.4×`) | **`~448 tok/s`** (`3.9×`) | **`~495 tok/s`** (`3.5×`) |
| **Concurrent Continuous Batching (`B=16`, plain no-spec)** | `~373 agg tok/s` (`23.3/stream`) | — | **`~420 agg tok/s`** (`26.3/stream`) |

---

## 6. Prioritized Implementation Roadmap & Quality Gates

### Tier 1: Zero-Loss / Exact Foundation *(Ship as Default)*
1. **M5 Pre-Packed Checkpoint Cache (`safetensors`):** De-interleave `w13`, stack per-layer `in_proj_all [8600, 2304]`, pack `in_proj`/`wo`/`unembed`/`controllers` in **P12 (`12.016 bpw`)**, pre-fold DSpark `markov_head.fold`, sort hot experts contiguously per layer, align `data_base % 128 = 0` for zero-copy `mmap` (`<1.5 s` cold load).
   - *Gate:* Bitwise equality vs F64/BF16 reference (`p12` R=1..16 exact; `amax * 2688 / den / 2688` exact ULP match).
2. **7-Launch Fused Layer Visit + `ink_moe_verify_union` (`R = 1..8`) + P12 `R <= 8`:** Eliminate `intarsiaml`'s `4.89 ms` excess overhead and `R=5` BF16 fallback cliff; fuse `oGated` and on-device expert union bitmasking.
   - *Gate:* Rows-exact invariance (`T=1..8` output bits match `T=1` sequentially within F32 reduction tolerance `<= 1e-5`); baseline plain decode `>= 92 tok/s` on Apple M5 Max.
3. **3-Stage Speculative Scheduler (Stage 0 Suffix-Automaton + Native DSpark `top-64` fold + `RowCost` `cut(r)` + Exact `T > 0` Keyed Rejection Sampling):**
   - *Gate:* Exact greedy token-ID match vs `--spec off` across 1k/4k/16k/code/prose; `T > 0` chi-square goodness-of-fit (`p > 0.05`) + softcap-30 unit tests; `4+4 ABBA` CI `> 1.0` across all prompt categories (never parks on `probe-copy`!).
4. **Canonical SSD Prefix Store:** `256`-token 4KB-aligned Global Pages (`8` visits) + async Leaf Snapshots (`40` SWA-1024 + `48` `sconv` + `DSpark` `ctx_kv`/`f_rnn`).
   - *Gate:* Restored multi-turn prefill matches cold prefill bit-for-bit and drafts at full acceptance from token 0.

### Tier 2: High-Intelligence Quantization & Sub-1ms Drafter *(Opt-In Speed Stack)*
5. **Tier 2a Guarded Per-Row FP8 E4M3 (`wq/wk/wv/gate/wo/unembed`):** Independent per-subtensor/per-row scale descriptors (no shared `[q|r|gate|sink]` scale), P12 `controllers`, BF16/P12 `wr_du`/`sink`/`router`, high-efficiency `>500 GB/s` SIMT+NAX Metal kernels.
   - *Gate:* Uncalibrated `G3` hard-asserted PASS (`--max-mean-kl` `KL21 <= 1.05e-2` short / `1.65e-2` long, `0` confident misses; note native-template `greedy.json` check alongside ChatML top-20 goldens); `>= +15–20%` plain & spec gain over Tier 1.
6. **Tier 2b AWQ+GPTQ Calibrated Mixed NVFP4 (`main attn` + opt-in `Coda L20–23`) + Per-Row FP8 (`wr/sink/head/ctrl`):** Zero-cost AWQ smoothing folded into `attn_norm` on local layers + 3-pass pooled Hessian GPTQ + greedy KL sensitivity promotion (`KL21 < 1e-2`, `<= 1` miss) + `localeval` **GSM8K `>= 0.96`, MMLU `>= 0.93`, IFEval `>= 0.90`** regression parity!
7. **Sub-1ms Quantized DSpark Sidecar (`Q4/NVFP4` DSpark body + `NVFP4` draft `lm_head`, `~414 MB` active reads):** Pure drafter quantization leaving target `lm_head` at Tier 1/2 fidelity; switch on only after verifying `< 1.0 ms` round time and `< 2 pp` acceptance delta (`net spec tok/s CI > 1.05` vs BF16/FP8 DSpark).
8. **Asymmetric `WHT-128` KV Cache (`K-Q8_b16/b32` + `V-Q4_b32/Q8_b32` + `[0..4)` & hot-64 BF16):** Enable automatically for `ctx >= 16k` or `batch >= 4` once `G3` `KL < 1e-3` passes on 32k/128k long-context needles.

### Tier 3 / Conditional Only
- **Depth-2 Narrow `Fork-1` Speculation (`R <= 4`):** Only test if `r <= 0.16` holds after `ink_moe_verify_union` lands.
- **Self-Distilled DSpark LoRA Fine-Tune:** Only consider if Tier 2b target calibration shifts acceptance `> 3 pp`, using a dedicated multi-GPU `GB10` offline job (never M5 Max!).
