# Inkling-2-Mini (`inkling2_loop`): Model Specification & M5 Max Roofline

Owner: `arch-spec` (`inkling-2-mini-dynamo`, Phase 1, CPU / read-only). Date: 2026-11-26.

**Scope.** Bit-exact architectural and numerical specification of `thinkingmachines/Inkling-2-Mini` (text model, DSpark MTP7 drafter,
checkpoint formats including `mlx-community/Inkling-2-Mini-oQ4e-mtp`, tokenizer / chat template / thinking format, and numerical
oracles / golden fixtures), followed by a hard M5 Max (40-core GPU + Metal 4 NAX, 614 GB/s) roofline across decode, batched verify,
and chunked prefill. Zero Metal / GPU workloads were executed.

**Primary read-only sources:**
- Official checkpoint: `~/.cache/huggingface/hub/models--thinkingmachines--Inkling-2-Mini/snapshots/b85c3cfa615fc413cc9af3379f491b963f3b586a` (`SNAP`).
- MLX oQ4e checkpoint: `~/.cache/huggingface/hub/models--mlx-community--Inkling-2-Mini-oQ4e-mtp/snapshots/3eea042751cd296b7266628a8342c1749242e1fe` (`OQ`).
- Reference port spec & op contract: `reference-impl/docs/plans/2026-11-21-inkling2-port.md` (authority: vLLM `0.1.dev25855+g7cb5dae22` from `vllm/vllm-openai:inkling-2-mini`), `crates/intarsia-core/src/inkling2/{config,ops,actq}.rs`, `crates/intarsia-core/src/model/{inkling2,dspark,dflash,mtp}.rs`, `crates/intarsia-models/src/inkling_chat.rs`, and `tools/inkling2_ref.py`.
- Empirical Apple M5 Max measurements: `reference-impl/docs/results/2026-11-2*-inkling2-*.md` and local benchmark notes (`46fa531e`, `84bf7387`, `02f042f8`, `1b42b206`, `4cc72a3f`, `491a56e1`).
- Metal 4 SDK header audit: `MacOSX27.2.sdk/.../MetalPerformancePrimitives.framework/.../__impl/MPPTensorOps{Utility,MatMul2dImpl}.h`.
- Reproducible header & roofline scripts: `.worktrees/arch-spec/{dump_st.py,roofline.py,roofline_detail.py}` (all tables below are computed directly from safetensors headers).

---

## 0. Executive Summary & Architectural Surprises

| Property | Exact Specification |
|---|---|
| **Architecture** | Looped MoE transformer (`inkling2_loop`): **24 physical layers**; prelude L0–5 (1×), looped core **L6–17 (3 passes)**, coda L18–23 (1×) = **48 effective layer visits/token**. |
| **Positional Encoding** | **No RoPE in target model.** Position comes from: (a) rank-16 per-query learned relative bias (`d_rel=16`, `rel_extent=1024`), (b) causal short convs (`K=4`) on K/V/attn/MLP, (c) per-query attention sinks, and (d) log-position scaling `τ(pos)` on full layers past `8192`. *(By contrast, the DSpark drafter DOES use NeoX RoPE `θ=1e6`.)* |
| **Residual Stream** | **Attention Residuals (AttnRes)**: learned f32 softmax depth mix over unit-RMS-normalized block outputs (6 layers/block, ≤4 blocks + running partial), NOT plain `x + f(x)`. **Loop passes 1 & 2 restart from the saved prelude state**, reading the previous pass's 2-block bank only through 4 message mixes and rank-64 gated controllers (`gain`/`forget`). |
| **Attention** | **24 Q heads, 8 KV heads (GQA G=3), `head_dim=128`** everywhere. **20 SWA layers** (window `1024`, static K/V conv) + **4 full-attention layers** (`L5, L11, L17, L23`, dynamic per-token K/V conv + 3 separate Q/K/V AttnRes inputs + `τ(pos)`). Q/K/R L2-clip (no `q_norm`/`k_norm`), V unit-RMS without gamma, per-channel sigmoid output gate. |
| **KV & Conv State** | **Strictly per-visit (NOT shared across passes).** 40 SWA rings (`1024+margin` rows, capped at **167.8 MB / 160 MiB fixed**) + 8 linear full KV caches (**32 KiB/token** growing) + 48 × 4-stream conv rings (**1.9 MB fixed**). |
| **MoE** | **128 routed experts, top-8 active, 0 shared experts**, `I=1152`. Sigmoid router + f32 selection-only bias, renormalized `× route_scale (8.0)`. **SiTU activation**: softcapped gate (`4.0`) · sigmoid(uncapped gate) · softcapped up (`25.0`) · `γ` **before `w2`**. **NVFP4 (`L0–19`, 44 visits)** + **MXFP8 (`L20–23`, 4 visits)**. |
| **Head / Vocab** | **Untied** BF16 `embed` & `unembed` `[201024, 2304]`; real `unpadded_vocab_size = 200058` (966 padded rows dropped). Final logit softcap `30.0 * tanh(x/30)`. |
| **Parameters & FLOPs** | Unique LLM weights: **18.89 GB** (15.67 GB experts, 1.29 GB dense attn, 1.85 GB embed+unembed, 0.08 GB rest). Per decode token: **4.88 B parameter visits = 9.76 GFLOP** (weights) + `0.64/0.94/2.15/6.98 GFLOP` attention at 1K/4K/16K/64K. |
| **Decode Byte Floor** | **Native layout: 5.493 GB/tok → 111.8 tok/s @ 614 GB/s** (105.6 @ 580 GB/s measured GEMV peak). With KV: **107.8 / 106.0 / 99.1 / 78.6 tok/s** at 1K / 4K / 16K / 64K. **oQ4e layout: 3.873 GB/tok → 158.5 tok/s** (KV-free) / **147.1 tok/s** @ 4K. |
| **Verify & Prefill Roofline** | **Verify (`K=4..12`)** stays **7–15× bandwidth-bound** (AI `5.2–11.1 FLOP/B` vs `81–98 FLOP/B` NAX ridge); consecutive-token expert union `U_real(R)` grows only `8→18.9→27.6` (`R=1,4,8` vs `51.6` independent), peaking realistic greedy BW-floor throughput around `K_draft=6–7` (**~197 tok/s** @ 4K). **Prefill** streams **33.1 GB/chunk** (all 128 experts × 48 visits!), crossing from BW-bound to compute-bound at **aggregate `T* ≈ 300–360`** — but per-component crossovers split wildly: dense attn at `T≈81–98`, NVFP4 MoE at **`T≈366–440` (`M_e=T/16`)**, MXFP8 MoE at **`T≈672–806`**, and rank-64 controllers **never** become compute-bound (asymptotic AI `~64`). |

**Top 6 architectural & ecosystem surprises:**
1. **Loop passes restart from prelude:** Pass 1 and Pass 2 do NOT build deeper residuals on top of Pass 0; they reset `(blocks, partial)` to the saved L5 prelude and inject the previous pass solely via 4 rank-64 gated cross-pass controllers.
2. **Zero cross-pass SLC reuse on M5 Max:** Empirical measurement on Apple M5 Max puts the M5 Max SLC at **~50 MB** (`unim 02f042f8`). One single visit's BF16 attention weights alone are **53.8 MB**, and one full 12-layer core pass touches **1.14 GB** (>22× SLC).
3. **Decode is hand-off / occupancy-bound, NOT dispatch-count-bound alone:** Dependent serial Metal dispatches cost only **~1.03 µs** on M5 Max (`unim 46fa531e`), while real cross-threadgroup hand-offs cost **~3.5 µs** whether dispatch or in-kernel (`unim 84bf7387`), and a single threadgroup streams only **~64 GB/s** (10% of chip BW). Breaking past ~90 tok/s plain requires fewer weight bytes and/or multi-row amortization (DSpark + batching).
4. **Metal 4 NAX supports `fp4_e2m1` and `fp8_e4m3` natively — ONLY paired with `half`/`fp4`/`fp8`, NOT `bfloat`:** `MacOSX27.2.sdk/MPPTensorOpsMatMul2dImpl.h` confirms no `bfloat × fp4/fp8` NAX overload exists; bf16-activation engines must either dequantize weights to bf16 scratch or cast activations to `half`/FP8/FP4.
5. **oQ4e is mixed precision & heavily restacked:** Layers 0–19 keep the **verbatim official NVFP4 bytes** (with `global_scale = amax`, requiring `/ 2688` at runtime); L20–23 MXFP8 is lossily requantized to affine 4-bit g64; attention/embed/unembed are affine 8-bit g64 with a **different row order** (`q|k|v|r|gate|sink` in local `in_proj[8600]`, vs `q|r|gate|sink|k|v` in vLLM/intarsiaml); router & controllers are upcast to **F32**; `mtp.safetensors` is **byte-identical** BF16.
6. **Golden & verify traps:** (a) All "chat" prompts in intarsiaml's top-20 goldens are plain-text ChatML (`<|im_start|>`), NOT native Inkling tokens; (b) vLLM chunked vs single-chunk prefill shifts KL21 by **~1.1e-2** (nearly all of G3's budget), so G0/G1/G2 (W4A16) are the true bug-resolving gates; (c) verify heads return **pre-softcap** logits (`30*tanh(x/30)` is monotone for greedy argmax, but mandatory before any `T>0` sampled draw).

---

## 1. Forensic Checkpoint Inspection

### 1.1 Official Checkpoint (`thinkingmachines/Inkling-2-Mini`, snapshot `b85c3cfa`)

| File | Exact Bytes | Format / Contents |
|---|---:|---|
| `model-00001-of-00001.safetensors` | 19,526,019,168 | `{"format":"pt"}` — LLM **18.890 GB** + Vision `model.visual.*` **0.636 GB** (23-layer ViT, skipped for text-only). Dtypes: U8 `10.320 GB`, F8_E4M3 `5.351 GB`, BF16 `3.854 GB`, F32 `0.001 GB`. |
| `mtp.safetensors` | 635,801,416 | `{"format":"pt"}` — DSpark MTP7 drafter, 54 tensors, **all BF16**, unprefixed. |
| `config.json` | 2,722 | `architectures: ["Inkling2LoopForConditionalGeneration"]`, `model_type: "inkling2_loop"`, `eos_token_id: 200006`, `text_config`, `vision_config`, `mtp_config`, `quantization_config: {quant_method: "modelopt", quant_algo: "NVFP4"}`. |
| `hf_quant_config.json` | 67,924 | Authoritative per-tensor precision & activation-quant specification (`quant_method: "inkling2"`, §1.3). |
| `generation_config.json` | 98 | `do_sample: true`, `temperature: 1.0`, `eos_token_id: 200006`, `pad_token_id: 199999`. |
| `tokenizer.json`, `tiktoken/tokenizer.model`, `tokenizer_config.json`, `special_tokens_map.json`, `chat_template.jinja`, `processor_config.json` | — | Byte-level BPE (200,058 real ids) + Inkling block chat template (§6). |

**`text_config` exact parameters:**
```
model_type: "inkling2_loop_text"   model_max_length: 1048576        torch_dtype: "bfloat16"
hidden_size (D): 2304              num_hidden_layers: 24            vocab_size: 201024 (unpadded: 200058)
num_attention_heads (H): 24        num_key_value_heads (Hk): 8      head_dim (Dh): 128   (swa_* identical)
d_rel: 16                          rel_extent: 1024                 sliding_window_size: 1024
local_layer_ids: [0,1,2,3,4, 6,7,8,9,10, 12,13,14,15,16, 18,19,20,21,22]   (full = {5, 11, 17, 23})
q_bias: false, o_bias: false       rms_norm_eps: 1e-6               use_value_norm_no_gamma: true
qk_l2_clip_threshold: 22.627416997969522 (= 16*sqrt(2))             rel_l2_clip_threshold: 8.0
log_scaling_n_floor: 8192          log_scaling_alpha: 0.1           sconv_kernel_size (K): 4
n_layers_per_attn_res_block: 6     attn_res_normalize_values: true  final_logit_softcapping: 30.0
n_routed_experts (E): 128          num_experts_per_tok (top_k): 8   n_shared_experts: 0
intermediate_size (I): 1152        mlp_gate_softcap: 4.0            mlp_up_softcap: 25.0
route_scale: 8.0                   use_gate_bias: true
loop_config: {core_start: 6, core_end: 18, num_passes: 3, gate_rank: 64, is_varloop: false}
```

### 1.2 Complete Official LLM Tensor Map (`model.llm.*`)

Notation: `N` = all 24 layers `0..23`; `{S}` = 20 SWA layers; `{F}` = 4 full layers `{5,11,17,23}`; `{C}` = 12 core layers `{6..17}`.

| Tensor Name (after `model.llm.`) | Shape | Dtype | Count | Total Bytes | Role (§2) |
|---|---|---|---:|---:|---|
| `embed.weight` | `[201024, 2304]` | BF16 | 1 | 926,318,592 | Token embeddings; rows `≥ 200058` unused (A1) |
| `embed_norm.weight` | `[2304]` | BF16 | 1 | 4,608 | Post-embed RMSNorm (A1) |
| `unembed.weight` | `[201024, 2304]` | BF16 | 1 | 926,318,592 | Untied LM head; `fwd_output_dtype: f32`; slice `:200058` (A16) |
| `norm.weight` | `[2304]` | BF16 | 1 | 4,608 | Final RMSNorm (A16) |
| `attn_res.attn_queries.{0..22}` | `[2304]` or **`[3,2304]`** | F32 | 23 | 285,696 | `attn_queries.{i-1}` serves layer `i≥1`; indices `4,10,16,22` are `[3,2304]` (`q,k,v`) for `{F}` (A2) |
| `attn_res.mlp_queries.{0..23}` | `[2304]` | F32 | 24 | 221,184 | MLP-input depth query for layer `i` (A2) |
| `attn_res.output_query` | `[2304]` | F32 | 1 | 9,216 | Final output depth query (A16) |
| `middle_cycle_cross_pass_queries` | `[24, 2304]` | F32 | 1 | 221,184 | Viewed `[12, 2, 2304]`: `(attn/q, mlp)` message queries for `{C}` (A12) |
| `middle_cycle_cross_pass_kv_queries` | `[24, 2304]` | F32 | 1 | 221,184 | Viewed `[12, 2, 2304]`: `(k, v)` message queries for `{C}` (A12) |
| `layers.N.attn.wq_du.weight` | `[3072, 2304]` | BF16 | 24 | 339,738,624 | Q projection, 24×128 (A4) |
| `layers.N.attn.gate_attn.weight` | `[3072, 2304]` | BF16 | 24 | 339,738,624 | Per-channel sigmoid output gate (A11) |
| `layers.N.attn.wr_du.weight` | `[384, 2304]` | BF16 | 24 | 42,467,328 | Relative-bias query `r`, 24×16 (A9) |
| `layers.N.attn.attn_sink_proj.weight` | `[24, 2304]` | BF16 | 24 | 2,654,208 | Per-token, per-head attention sink logit (A10) |
| `layers.N.attn.wk_dv.weight`, `wv_dv.weight` | `[1024, 2304]` | BF16 | 24 ea | 113,246,208 ea | K, V projections, 8×128 (A4) |
| `layers.N.attn.wo_ud.weight` | `[2304, 3072]` | BF16 | 24 | 339,738,624 | Output projection (A11) |
| `layers.N.attn.q_l2_clip.scale` | `[24, 128]` | BF16 | 24 | 147,456 | Per-head Q pre-clip scale (A7) |
| `layers.N.attn.rel_l2_clip.scale` | `[24, 16]` | BF16 | 24 | 18,432 | Per-head R pre-clip scale (A7) |
| `layers.N.attn.rel_logits_proj.proj` | `[16, 1024]` | BF16 | 24 | 786,432 | Distance bias basis `r @ proj` (A9) |
| `layers.{S}.attn.{k,v}_sconv.weight` | `[1024, 1, 4]` | BF16 | 20 ea | 163,840 ea | Static K/V conv; **tap 3 = current** (A6) |
| `layers.{F}.attn.{k,v}_sconv.static_w` | `[4, 1024]` | BF16 | 4 ea | 32,768 ea | Dynamic K/V conv static taps; **lag 0 = current** (A6) |
| `layers.{F}.attn.{k,v}_sconv.weight_proj` | `[32, 2304]` | BF16 | 4 ea | 589,824 ea | Dynamic K/V taps `[8 heads × 4 lags]` from normed `x_k`/`x_v` (A6) |
| `layers.{S}.attn_norm.weight` | `[2304]` | BF16 | 20 | 92,160 | Shared attn input norm on SWA layers (A3) |
| `layers.{F}.{q,k,v}_input_norm.weight` | `[2304]` | BF16 | 4 ea | 18,432 ea | Separate Q, K, V input norms on full layers (A3) |
| `layers.N.{attn_sconv,mlp_sconv}.weight` | `[2304, 1, 4]` | BF16 | 24 ea | 442,368 ea | Static short convs on `wo_ud` and MoE outputs (A6/A11/A15) |
| `layers.N.mlp_norm.weight` | `[2304]` | BF16 | 24 | 110,592 | Pre-MoE RMSNorm (A15) |
| `layers.N.mlp.gate.weight` / `.bias` | `[128,2304]` / `[128]` | BF16 / F32 | 24 ea | 14,155,776 / 12,288 | MoE router; bias is selection-only (A13) |
| `layers.{C}.controllers.{attn,k,v,mlp}.down_weight` | `[64, 4608]` | BF16 | 48 | 28,311,552 | Rank-64 controller down proj (`[rms(dest), rms(msg)]`) (A12) |
| `layers.{C}.controllers.{…}.{gain,forget}_weight` | `[2304, 64]` | BF16 | 48 ea | 14,155,776 ea | Controller gain & forget projections (A12) |
| `layers.0-19.mlp.experts.w13_weight` | `[128, 2304, 1152]` | U8 | 20 | 6,794,772,480 | NVFP4 packed 2×E2M1; **rows interleaved** `0::2=gate, 1::2=up` (A14) |
| `layers.0-19.mlp.experts.w13_weight_scale` | `[128, 2304, 144]` | F8_E4M3 | 20 | 849,346,560 | 1×16 block scales (`2304/16 = 144`) |
| `layers.0-19.mlp.experts.w2_weight` / `_scale` | `[128,2304,576]` / `[…,72]` | U8 / F8_E4M3 | 20 ea | 3,397,386,240 / 424,673,280 | NVFP4 down projection (`1152/2 = 576`, `1152/16 = 72`) |
| `layers.0-19.mlp.experts.{w13,w2}_weight_amax` | `[128]` | F32 | 20 ea | 10,240 ea | Per-expert amax (e.g., L0 w13 `0.12–0.20`, L10 w2 `0.35–0.57`) |
| `…{w13,w2}_weight_outer_scale_denominator` | `[1]` | F32 | 20 ea | 80 ea | **`2688.0` (`= 6 × 448`)** in every layer (byte-verified) |
| `layers.20-23.mlp.experts.w13_weight` / `_scale` | `[128,2304,2304]` / `[…,72]` | F8_E4M3 / U8 | 4 ea | 2,717,908,992 / 84,934,656 | MXFP8 gate+up (interleaved), UE8M0 1×32 scales (`113..116` on L20e0) |
| `layers.20-23.mlp.experts.w2_weight` / `_scale` | `[128,2304,1152]` / `[…,36]` | F8_E4M3 / U8 | 4 ea | 1,358,954,496 / 42,467,328 | MXFP8 down, UE8M0 1×32 scales |

**Load-time structural assertions (refuse invalid checkpoints):**
- `{F}` (`k_input_norm`, `static_w`, `weight_proj`, `[3,D]` `attn_queries`) must equal `{0..23} \ local_layer_ids`.
- `controllers.*` must exist on `core_start..core_end`; `core_start % block == 0` and `core_end - core_start == 2 * block`.
- `*_amax` / `*_outer_scale_denominator` must match the `nvfp4` group in `hf_quant_config.json`; never guess MXFP8 layers by `idx >= N-8` (oMLX bug caught by sanitizer).

### 1.3 `hf_quant_config.json` Parameter Groups (`quant_method: "inkling2"`)

| Group | Compute / Storage | Weight Block & Transform | Required Act Quant (vLLM SM100/12x) | Tensors |
|---|---|---|---|---|
| **F32** | `float32 / float32` | `cast` | `null` | `attn_res.*_queries*`, `middle_cycle_cross_pass*_queries`, `mlp.gate.bias` (74) |
| **BF16** | `bfloat16 / bfloat16` | `cast` | `null` | Dense attn, norms, convs, controllers, router weight, `embed`, `visual.*` (993) |
| **Unembed** | `bfloat16 / bfloat16`, **`fwd_output_dtype: float32`** | `cast` | `null` | `model.llm.unembed.weight` (1) |
| **NVFP4** | `nvfp4 / uint8` | `nvfp4_nearest`, `[1,16]`, `amax_denominator` | `nvfp4_e2m1`, block 16, per-token amax, `float8_e4m3fn` scales, `fouroversix_mae` | `layers.0-19.mlp.experts.{w13,w2}_weight` (40) |
| **MXFP8** | `mxfp8 / float8_e4m3fn` | `mxfp8_nearest`, declared `[32,32]` (**actually stored `1×32`**, rows differ) | `mxfp8_e4m3`, block 32, `ue8m0` scales | `layers.20-23.mlp.experts.{w13,w2}_weight` (8) |
| **MTP** | `bfloat16 / bfloat16` | `cast` | `null` | All 54 tensors in `mtp.safetensors` |

### 1.4 `mlx-community/Inkling-2-Mini-oQ4e-mtp` (snapshot `3eea0427`) vs Official

4 shards (`model-0000{1..4}-of-00004.safetensors`, `{"format":"mlx"}`), **16,211,691,939 B** (LM+vision: U32 `13.803 GB`, U8 `1.274 GB`, BF16 `0.992 GB`, F32 `0.143 GB`; 4.915 bpw LM+vision, 5.047 bpw with draft). **`mtp.safetensors` (635,801,416 B), `tokenizer.*`, `chat_template.jinja`, `generation_config.json`, `text_config`, `mtp_config` are byte-identical to Official** (oQ4e omits `tiktoken/` and `hf_quant_config.json`).

`OQ/config.json` sets default `{"bits": 4, "group_size": 64, "mode": "affine"}` (governs L20–23 experts!) plus **98 explicit overrides**:

| Component | Official (`SNAP`) | `oQ4e` (`OQ`) | Difference / Gotcha |
|---|---|---|---|
| **Experts L0–19** | NVFP4 (`[128,2304,1152]` U8 + E4M3 scales + `amax` + `denom=2688`) | **Verbatim NVFP4 bytes** packed into U32 `[128,2304,288]`/`[…,144]` + U8 `.scales` + F32 `.global_scale [128]` | **Lossless re-layout.** `.global_scale = amax` (NOT `amax/2688`): runtime dequant MUST divide by `2688` (`oq_layout.py:25-27`). Interleaved `0::2`/`1::2` gate/up preserved. |
| **Experts L20–23** | MXFP8 (8.211 MB/expert) | **Requantized affine 4-bit g64** (4.479 MB/expert: U32 + BF16 `.scales`/`.biases`, no `global_scale`) | **Lossy** vs official (~0.083 rel-err against dequantized MXFP8). |
| **Attention** | Separate BF16 matrices (53.78–54.08 MB/visit) | **Fused + affine 8-bit g64** (28.57–28.73 MB/visit; rel-err `0.0055–0.014`) | **Different row stacking order!** See rename table below. |
| **Embed & Unembed** | BF16 `[201024, 2304]` (926 MB ea) | Affine 8-bit g64 (`U32 [201024,576]` + BF16 `.scales`/`.biases [201024,36]`, 492 MB ea) | Untied (`model.embed`, `lm_head`). |
| **Router & Controllers** | BF16 weights + F32 router bias | **Upcast to F32**: `mlp.router_weight` (1.18 MB), `loop_down` + `loop_gain_forget` (9.44 MB/core layer) | **2× larger** than official BF16! |
| **MTP / DSpark** | BF16 on disk (`mtp.safetensors`) | **Byte-identical BF16 on disk** | oMLX quantizes draft `layers.*` linears to 8-bit g64 at load (`dspark.py:321-337`). |

**Byte-verified tensor rename & restack map (`OFF model.llm.*` → `OQ`):**
- `attn_res.attn_queries.{i}` → `model.layers.{i+1}.attn_input.query` (`[1,2304]` local, `[3,2304]` full); `mlp_queries.{i}` → `layers.{i}.mlp_input.query`; `output_query` → `model.final_input.query`.
- `middle_cycle_cross_pass_queries` `q[24,D]` + `..._kv_queries` `kv[24,D]` → `layers.{6+i}.loop_message.query [4,2304]` = `stack(q[2i], kv[2i], kv[2i+1], q[2i+1])` (stream order: `attn/q, k, v, mlp`).
- **Local `attn.in_proj` `[8600, 2304]`** = **`[3072 q | 1024 k | 1024 v | 384 r | 3072 gate | 24 sink]`** *(WARNING: vLLM/intarsiaml order is `q|r|gate|sink|k|v`!)*.
- **Global `attn.q_proj` `[6552, 2304]`** = `[3072 q | 384 r | 3072 gate | 24 sink]`; **`attn.{k,v}_proj` `[1056, 2304]`** = `[1024 k/v | 32 weight_proj]`.
- `attn.wo_ud` → `attn.o_proj`; `{q,rel}_l2_clip.scale` → `attn.{q,r}_scale`; `rel_logits_proj.proj` → `attn.rel_proj`; `{k,v}_sconv.weight` `[1024,1,4]` → `attn.{k,v}_conv [1024,4]`; `{k,v}_sconv.static_w` → `attn.{k,v}_static [4,1024]`; `{attn,mlp}_sconv.weight` → `{attn,mlp}_conv [2304,4]`.
- `controllers.{attn,k,v,mlp}.down_weight [64,4608]` → `loop_down F32 [4,2,2304,64]` (`reshape(64,2,2304).transpose(1,2,0)`); `{gain,forget}_weight [2304,64]` → `loop_gain_forget F32 [4,64,4608]` (`concat([gain.T, forget.T], axis=1)`).

---

## 2. Exact Mathematical Specification of `inkling2_loop`

**Conventions:**
- `rms(x, w, eps) = x * rsqrt(mean(x²) + eps) * w` over the last dim. Keep two epsilons separate even though both equal `1e-6`: **`SRC_EPS = 1e-6`** (fixed inside AttnRes, controller pair-RMS, and L2-clip denominators) vs `rms_norm_eps` (model norms).
- `clip(x, θ) = x * min(θ / (‖x‖₂ + 1e-6), 1.0)` per head row.
- Linear `y = x @ Wᵀ` (`W` stored `[out, in]`).
- `bf(·)` denotes rounding to BF16 at vLLM storage points (§2.9). All internal reductions accumulate in FP32 (CPU reference: FP64).

### 2.1 Execution Schedule (48 Visits)

```
visits = [(L, 0) for L in 0..6]                          # v00..v05 : Prelude (6 visits)
       + [(L, p) for p in 0..3 for L in 6..18]           # v06..v41 : Loop Core (12 layers × 3 passes = 36 visits)
       + [(L, 0) for L in 18..24]                        # v42..v47 : Coda (6 visits)
```
- Visit index `v ∈ 0..47` indexes **all persistent state** (KV cache slots & conv rings) and DSpark taps.
- **Full-attention visits (8 total):** `v05 (L5)`, `v11/v23/v35 (L11 p0/p1/p2)`, `v17/v29/v41 (L17 p0/p1/p2)`, `v47 (L23)`.
- **SWA visits (40 total):** all other visits.
- **Looped-controller visits (24 total):** `v18..v41` (`L6..17`, passes `p = 1, 2`). Pass 0 (`v06..v17`) runs **without** cross-pass controllers.

### 2.2 Embedding (A1) & Transient Per-Token Workspace

```
x0 = bf(rms(embed[token_id], embed_norm, rms_norm_eps))   # no BOS added
blocks = []                                               # list of ≤4 stored block tensors [T, D]
partial = x0                                              # running sum of current 6-layer block [T, D]
```
Workspace tensors (`blocks`, `partial`, `prelude` snapshot, `bank[2]`, `msgs[4]`) are **within-token transient state**, never persisted across decode steps (except the 4 DSpark taps exported from it, §5.2). At prefill `T=2048`, workspace is `≤ 7 × D × T × 4 B ≈ 132 MB` FP32.

### 2.3 Attention-Residual Depth Mix (A2): `attn_res(S, last, Q, wn)`

```
Sources:  x_0..x_{N-1} = S[0..N-1],  x_N = last           # last may be unrounded f32 (partial + attn_out)
Queries:  Q = raw_checkpoint_query * D^(-0.5)             # pre-scaled at load, f32 [nq, D]
w_n     = rsqrt(mean(x_n²) + SRC_EPS)                     # SRC_EPS = 1e-6
l[q, n] = (Q[q] · x_n) * w_n                              # f32 dot
p[q, :] = softmax_n(l[q, :])                              # over n = 0..N
mix[q]  = Σ_{n=0..N} p[q, n] * w_n * x_n                  # attn_res_normalize_values = true
out[q]  = bf(rms(mix[q], wn[q], rms_norm_eps))  if wn given  else  f32 mix[q]
```
- **Query wiring:** Attention mix for layer `i ≥ 1` uses `attn_queries.{i-1}` (`nq=1` on SWA, `nq=3` `(q,k,v)` on full). Layer 0 skips `attn_res` and norms `x0` directly. MLP mix for layer `i` uses `mlp_queries.{i}` (`nq=1`). Output mix uses `output_query` (`nq=1`).
- **Source count `N+1`:** L0 attn=none / MLP=2; L1–5=2/2; L6=2/3; L7–11=3/3; L12=3/4; L13–17=4/4; L18=4/5; L19–23=5/5; Output=5.
- *Optimization note:* Stored `blocks` are only ever read through `w_n * x_n`, so unit-RMS-normalizing a block once when pushed is mathematically equivalent up to `1e-6` eps; `partial` MUST stay unnormalized because it accumulates the block residual.

### 2.4 Loop Restart, Bank & Cross-Pass Controllers (A12)

At entry to `L = core_start = 6`:
```
if p == 0 (v06):
    prelude = (copy(blocks), partial)                     # blocks = [x0], partial = P(L0..5)
else (p ∈ {1, 2}, at v18 and v30):
    bank = blocks[len(prelude.blocks) + 1 :] + [partial]  # ALWAYS exactly 2 entries: [P(L6..11), P(L12..17)] from pass p-1
    blocks, partial = copy(prelude.blocks), prelude.partial   # RESTART from prelude!
```
For every looped visit `(L ∈ 6..17, p ∈ {1, 2})`:
1. **Message mix (4 FP32 streams: `q, k, v, mlp`):**
   ```
   MQ[L-6] = stack(cross_pass_queries[L-6, 0], kv_queries[L-6, 0], kv_queries[L-6, 1], cross_pass_queries[L-6, 1]) * D^(-0.5)
   msgs[0..3] = attn_res([bank[0]], bank[1], MQ[L-6], wn=None)   # f32 [4, T, D]
   ```
   *(Because `bank` is fixed for the entire pass, all `12 × 4 = 48` message rows for a pass can be computed in one single `AttnResMix` call at the loop restart — intarsiaml's `INTARSIA_INK_MSG_PRE`.)*
2. **Controller blend (`blend(L, s, dest, msg)` for `s ∈ {attn, k, v, mlp}`):**
   ```
   pair  = bf( concat(rms(dest, None, 1e-6), rms(msg, None, 1e-6)) )   # [T, 4608], dest half FIRST
   h     = bf( pair @ down_weight_sᵀ )                                 # [T, 64]  (gate_rank = 64)
   g     = h @ gain_weight_sᵀ ;   f = h @ forget_weight_sᵀ             # [T, 2304], f32 out
   blend = (1.0 - tanh(f)) * dest + tanh(g) * msg                      # f32, unfused
   ```
3. **Stream routing on SWA layers during `p ≥ 1`:** Even though SWA layers have only 1 `attn_res` query (`dest [1, T, D]`), `dest` is broadcast to 3 streams and blended separately against `msgs[0,1,2]` using controllers `{attn, k, v}`, then all 3 are normed with `attn_norm` → **all 24 looped visits (plus the 4 non-looped full visits = 28 visits total) have 3 distinct attention inputs `(x_q, x_k, x_v)`**!

### 2.5 Full Per-Visit Dataflow & Block Residual Update (A3, A15)

```python
local = L not in {5, 11, 17, 23};   first = (L % 6 == 0)
# 1. Attention inputs
dest = x0.expand(1 if local else 3) if L == 0 else attn_res(blocks, partial, attn_q[L], wn=None)
if p > 0:
    x_q, x_k, x_v = [bf(rms(blend(L, s, dest_s, msgs[j]), nw_s)) for j, s in enumerate(("attn","k","v"))]
else:
    ins = [bf(rms(dest[j], nw[j])) for j in range(1 if local else 3)]
    x_q, x_k, x_v = (ins[0], ins[0], ins[0]) if local else tuple(ins)

# 2. Attention + static output short conv
attn_proj = Attention(L, x_q, x_k, x_v, pos, visit_state)        # bf16 [T, D]
attn_out  = bf(sconv_static(attn_proj, layers.L.attn_sconv))     # bf16 [T, D]

# 3. Block-boundary AttnRes MLP mix + optional MLP controller
if first:  mix = attn_res(blocks + [partial], attn_out, mlp_q[L], wn=None)[0]
else:      mix = attn_res(blocks, partial + attn_out,   mlp_q[L], wn=None)[0]  # f32 sum, unrounded
mlp_in = bf(rms(blend(L, "mlp", mix, msgs[3]) if p > 0 else mix, layers.L.mlp_norm))

# 4. MoE + static MLP short conv + block partial update
moe_out = MoE(L, mlp_in)                                         # bf16 [T, D]
mc      = bf(sconv_static(moe_out, layers.L.mlp_sconv))          # bf16 [T, D]
if first:
    blocks.append(partial)
    partial = bf(attn_out + mc)
else:
    partial = bf((partial + attn_out) + mc)                      # f32 addition in EXACTLY this parenthesization
```

### 2.6 Attention & Short Convolutions (A4–A11)

1. **In-projections (all BF16 out):**
   - From `x_q`: `q = wq_du` `[T, 3072]`, `r = wr_du` `[T, 384]`, `gate = gate_attn` `[T, 3072]`, `sink = attn_sink_proj` `[T, 24]`.
   - From `x_k`: `k = wk_dv` `[T, 1024]`, plus (full layers only) `dyn_k = x_k @ k_sconv.weight_projᵀ` `[T, 32]` (`[8 heads × 4 lags]`).
   - From `x_v`: `v = wv_dv` `[T, 1024]`, plus (full layers only) `dyn_v = x_v @ v_sconv.weight_projᵀ` `[T, 32]`.
   - *Critical detail:* Dynamic conv taps `dyn_k`/`dyn_v` are projected from the **normed attention inputs `x_k`/`x_v`**, NOT from `k`/`v`.
   - Stacked `InkInProj` packs rows `[q | r | gate | sink | k | v | (k_taps) | (v_taps)]` (`8600` rows SWA / `8664` rows full) with row-range input select across `(x_q, x_k, x_v)` in one GEMM/GEMV.

2. **Causal Short Convolutions (`K = 4`, zero before position 0):**
   - **Slot-dtype rounding rule (G0 rows-exact):** Input `x` is rounded to the ring/state dtype (BF16) at the op boundary; current tap, in-chunk causal reads, and future ring reads all see that exact BF16 value. Accumulate in FP32, round output `y` to BF16. Note the internal `+ x_t` residual is separate from the block residual.
   - **Static** (`k_sconv`/`v_sconv` on SWA; `attn_sconv`/`mlp_sconv` on all 24 layers): checkpoint weight `[C, 1, 4]` has **tap `3` = current token** (`lag = 3 - k`):
     $$y_{t,c} = \mathrm{bf}\!\left(\frac{1}{\sqrt{5}}\left(x_{t,c} + \sum_{k=0}^{3} w_{c,k}\, x_{t-3+k, c}\right)\right)$$
   - **Dynamic** (`k_sconv`/`v_sconv` on full layers `{5,11,17,23}`): `static_w [4, 1024]` has **lag `0` = current token**, `dyn` reshaped `[T, 8, 4]` (`[head][lag]`):
     $$y_{t,c} = \mathrm{bf}\!\left(\frac{1}{\sqrt{9}}\left(x_{t,c} + \sum_{l=0}^{3} \bigl(\text{static\_w}_{l,c} + \text{dyn}_{t, \lfloor c/128 \rfloor, l}\bigr)\, x_{t-l, c}\right)\right)$$

3. **Q/K/V/R Post-Processing, Log-Position Scaling & Relative Bias:**
   ```
   k = bf( clip(bf(kc), 22.627417) )                                # [T, 8, 128]; NO learned scale on k
   v = bf( rms(bf(vc), w=None, eps=rms_norm_eps) )                  # [T, 8, 128]; unit RMS, NO gamma
   q = bf( clip(q_raw * q_l2_clip.scale, 22.627417) )               # [T, 24, 128]
   r = bf( clip(r_raw * rel_l2_clip.scale, 8.0) )                   # [T, 24, 16]
   # Full layers ONLY (pos = 0-indexed absolute token position; τ = 1 for pos < 8191):
   τ(pos) = 1.0 + 0.1 * ln(max((pos + 1) / 8192.0, 1.0))            # f32
   q = bf(q * τ);   r = bf(r * τ)                                   # NEVER scale k; round after clip, then round after *τ
   rel[t, h, d] = bf( Σ_{j=0..15} r[t, h, j] * rel_logits_proj[j, d] )   # d ∈ 0..1023, f32 acc
   ```

4. **GQA Relative-Bias Sink Attention & Output Gate:**
   - Q head `h` uses KV head `h // 3` (`G = 3`).
   - Visible keys `j`: `0 ≤ pos_q - pos_k` and (for SWA visits) `pos_q - pos_k < 1024` (1023 prior tokens + self).
   - Score: $s_{t,h,j} = \frac{q_{t,h}\cdot k_j}{\sqrt{128}} + \mathbb{1}_{d < 1024}\,\mathrm{rel}_{t,h,d}$, where $d = \mathrm{pos}_q - \mathrm{pos}_k$. **Bias is NOT scaled by $1/\sqrt{128}$**, and is **`0.0` for `d ≥ 1024`** on full layers.
   - Sink softmax (zero-value virtual key with per-token, per-head logit `sink[t, h]`):
     $$o_{t,h} = \frac{\sum_{j} e^{s_{t,h,j} - m} v_j}{\sum_{j} e^{s_{t,h,j} - m} + e^{\mathrm{sink}_{t,h} - m}}, \qquad m = \max\bigl(\max_j s_{t,h,j},\, \mathrm{sink}_{t,h}\bigr)$$
     *(Equivalently `o_std_softmax * sigmoid(lse - sink)`. Note vLLM rounds unnormalized probabilities `e^{s-m}` to BF16 before `P·V` while keeping `den` FP32.)*
   - Output gate & projection: `o' = bf(o * sigmoid(gate))`, `attn_proj = bf(o' @ wo_udᵀ)`.

### 2.7 MoE Routing, SiTU & Weight/Activation Quantization (A13–A14)

1. **Router (FP32 logits):**
   ```
   l   = x @ mlp.gate.weightᵀ                                       # f32 acc & f32 out, [T, 128]
   sel = sigmoid(l) + mlp.gate.bias                                 # bias is f32, SELECTION-ONLY
   ids = topk(sel, k=8, ties → lower expert id)                     # stable sort
   γ_k = route_scale * sigmoid(l[ids_k]) / Σ_{m=0..7} sigmoid(l[ids_m])   # route_scale = 8.0, no eps (softmax of logsigmoid)
   ```

2. **Expert MLP with SiTU (`e ∈ ids`):**
   ```
   h_e = bf(x @ W13_eᵀ)            # [2304]; checkpoint rows INTERLEAVED: gate = h_e[0::2], up = h_e[1::2] (de-interleave at load!)
   a_e = bf( 4.0 * tanh(gate / 4.0) * sigmoid(gate) * 25.0 * tanh(up / 25.0) * γ_e )
   y   = bf( Σ_{e ∈ ids} bf(a_e @ W2_eᵀ) )                          # f32 accumulation across 8 experts, one final bf16 round
   ```
   *Subtlety:* `sigmoid(gate)` takes the **uncapped** `gate`, and routing weight `γ_e` multiplies **before `W2`**, not after!

3. **Exact Weight Dequantization (bit-verified vs `mx.dequantize` on L0 and L20):**
   - **NVFP4 (`L0–19`, `1×16` blocks, 4.5 bpw effective):**
     $$W[n, k] = \mathrm{e2m1}(\text{nibble}[n,k]) \cdot \mathrm{e4m3fn}(\text{scale}[n, \lfloor k/16 \rfloor]) \cdot \frac{\mathrm{amax}[e]}{2688.0}$$
     - `code` packed in U8: low nibble (`byte & 0xF`) = even column `k`, high nibble (`byte >> 4`) = odd column `k+1`.
     - E2M1 table: magnitudes `{0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}`, bit 3 = sign.
     - `denom = 2688.0 = 6 × 448`; `amax[e] / 2688.0` equals ModelOpt `weight_scale_2` (shared between gate & up of `w13`).
   - **MXFP8 (`L20–23`, `1×32` blocks, 8.25 bpw effective):**
     $$W[n, k] = \mathrm{e4m3fn}(w[n, k]) \cdot 2^{\text{scale\_u8}[n, \lfloor k/32 \rfloor] - 127}$$
     - Scale is unsigned `UE8M0` (bias 127). Despite `hf_quant_config` listing `[32, 32]`, stored scales are `[128, N, K/32]` and vary row-by-row (`1×32`).

4. **Exact Activation Quantization (vLLM SM100/SM12x W4A4 vs Recommended W4A16 Default):**
   - **NVFP4 `fouroversix_mae` (per-token BF16 row):** `enc = min(1536/amax, FLT_MAX)`, `dec = 1/enc`, `outer = amax/1536`. Per 16-block compute `s6 = e4m3(min(bmax*enc/6, 448))` and `s4 = e4m3(min(bmax*enc/4, 448))`; quantize `c = e2m1_rne_satfinite(v * min(1/(s*dec), FLT_MAX))`; sum `|c*s*outer - v|` by adjacent pairwise tree; choose `s4` strictly iff `err4 < err6`.
   - **MXFP8 (per 32-block):** `raw = bmax / 448`; `e = ((bits(raw) + 0x7FFFFF) & 0x7F800000) >> 23` (0 if `≤ 2^-127`, max 254 — rounds **up** to power of two, NOT floor!); `v = e4m3(clamp(x / 2^(e-127), ±448))`.
   - **Default numerics recommendation = W4A16 (BF16 activations, matching vLLM-SM90, oMLX, intarsiaml):** Because `fouroversix_mae` is discontinuous, two exact-W4A4 engines differing by 1 ULP of upstream BF16 rounding land `1.92e-2` KL21 apart — **worse** than W4A16 vs vLLM-W4A4 (`1.24e-2`). W4A16 sits near the mean of W4A4 noise and is the G2 reference.

### 2.8 Output Head (A16) & vLLM Rounding Points

```
h      = attn_res(blocks[0..3], partial, output_query, norm.weight)   # 5 sources, bf16 [T, 2304]
logits = (h @ unembed.weightᵀ)[:, :200058]                            # f32 out, drop 966 padded cols
logits = 30.0 * tanh(logits / 30.0)                                   # final_logit_softcapping = 30.0
```
- **Greedy argmax shortcut:** `30*tanh(x/30)` is strictly monotone, so greedy decode/verify can take device argmax on raw pre-softcap logits. **Sampled (`T>0`) decode/verify MUST apply softcap before temperature/top-p** (intarsiaml `#527` trap!).
- **vLLM BF16 storage points:** `blocks`, `partial`, all linear outputs (except router & unembed), normed mixes, conv inputs/outputs, clipped `q/k/r`, `rel`, unnormalized `P`, gated `o'`, expert GEMM outputs, SiTU `a_e`, MoE `y`. Unnormed mixes into `LoopBlend` and the blend output itself stay FP32.

### 2.9 Persistent Per-Sequence State & Rollback / Prefix Semantics

| State | Visits | Shape / Slot | Dtype | Footprint per Sequence |
|---|---:|---|---|---|
| **SWA KV Rings** | 40 | `[8, 1024+M, 128]` K & V (`M ≥ 16` rollback margin) | BF16 | **Fixed 167.8 MB (160 MiB)** + 2.6 MB margin |
| **Full KV Linear** | 8 | `[8, L, 128]` K & V | BF16 | **32 KiB/token** (134 MB @ 4K, 537 MB @ 16K, 2.15 GB @ 64K, 4.30 GB @ 128K) |
| **Conv Rings** | 48 | `[3+M, 6656]` (`k 1024 + v 1024 + attn 2304 + mlp 2304`) | BF16 | **Fixed 1.9 MB** (39 KiB/visit; +10 MB with `M=16` margin) |
| **DSpark Draft KV + `f_rnn`** | 3 | Draft KV `[8, L, 128]` (L0,2 window 1024; L1 linear) + `f_rnn` 64-row ring | BF16 | **Fixed 8.4 MB** (L0,2) + **4 KiB/token** (L1) + 0.3 MB `f_rnn` |
| **Prefix Snapshot** | 40 SWA + 48 conv | Full SWA rings + conv windows (+ draft `ctx_kv`/`f_rnn`) | BF16 | **~170 MB fixed per prefix leaf**; full-visit KV truncates by length |

- **Ring addressing:** Position `p` resides at row `p % Rr`. Speculative rollback up to `M` tokens is **O(1) length truncation with zero copies**. Decode/verify read the ring **in-place** as ≤2 contiguous segments (NEVER linearize into `[W+T, D]`, which would copy 168 MB/token!). Prefill chunks longer than `M` read `[ring tail ‖ chunk]` and write back only the last `Rr` positions.
- **Rows-exact invariant (G0):** Row `t` of a `T`-row verify/batched call must equal, bit-for-bit, the 1-row decode call at `pos0 + t` (fixed per-row reduction order independent of `T`). Required for bitwise greedy-exact speculative decoding.

---

## 3. DSpark MTP7 Drafter Specification

`mtp_config` + `mtp.safetensors` (**635,801,416 B, 54 tensors, all BF16**, identical in Official and `oQ4e`). Reuses target `embed`, `embed_norm`, `unembed`, `final_logit_softcapping=30.0`, and `unpadded_vocab_size=200058`.

### 3.1 Architecture & Tensor Layout

- **3 dense pre-norm transformer layers** (`174.6 MB/layer`, `524 MB` total): `D=2304`, `H=24`, `Hk=8`, `Dh=128`, `I=9216` SiLU-GLU, `rms_norm_eps=1e-6`, **NeoX (half-split) RoPE `θ=1e6`** over all 128 dims.
- Per layer `i ∈ {0,1,2}`: `input_layernorm`, `post_attention_layernorm`, `dflare_norm [2304]`; `self_attn.{q_proj [3072,2304], k_proj/v_proj/k_proj_ctx/v_proj_ctx [1024,2304], o_proj [2304,3072]}`; `self_attn.{q_norm, k_norm, k_norm_ctx} [128]`; `mlp.{gate_proj, up_proj [9216,2304], down_proj [2304,9216]}`.
- **Globals & Markov head (`112 MB`):** `fuse_weight [4,4]`, `mask_embed [2304]`, `norm.weight [2304]`, `markov_head.{markov_w1 [201024,256] (102.9 MB), rnn_proj.weight [768,5120] + bias [768], hidden_out.weight [2304,256] + bias [2304], dflare_norm [2304]}`.

### 3.2 Target Taps & Context KV Ingest

`target_layer_ids = [5, 23, 41, 48]` are **visit indices** in the 48-visit unrolled graph:

| Tap `j` | Target ID | Physical Layer / Pass | Captured Tensor (BF16 `[T, 2304]`) |
|---:|---:|---|---|
| 0 | 5 | L5, Prelude (p0) | AttnRes input `partial` entering v05 (running sum of L0..L4) |
| 1 | 23 | L11, Core Pass 1 | AttnRes input `partial` entering v23 (running sum of L6..L10, p1) |
| 2 | 41 | L17, Core Pass 2 | AttnRes input `partial` entering v41 (running sum of L12..L16, p2) |
| 3 | 48 | Final Output | `h = rms(attn_res(blocks, partial, output_query), norm)` (post-final-norm hidden) |

For each **committed** target position `p < P` (ingested after prefill and after accepted verify rows `0..=j`):
```
alpha    = softmax(fuse_weight.float(), dim=-1)                       # [4, 4] f32
ctx_i(p) = bf( rms( Σ_{j=0..3} alpha[i, j] * tap_j(p) ; dflare_norm_i ) )    # i ∈ {0,1,2}
k_i(p)   = bf( rope_p( bf(rms_head( bf(k_proj_ctx_i(ctx_i(p))) ; k_norm_ctx_i )) ) )
v_i(p)   = bf( v_proj_ctx_i(ctx_i(p)) )                               # no V norm
f_rnn(p) = bf( rms( Σ_{j=0..3} alpha[3, j] * tap_j(p) ; markov_head.dflare_norm ) )
```
Stored in draft's own per-layer BF16 KV cache at position `p`, and `f_rnn(p)` in a 64-row ring (`p % 64`).

### 3.3 Draft Block Pass & Markov RNN Head (`block_size = 8` → `7` max proposals)

Given anchor token `a` at position `P` (last emitted token, not yet run through target):
1. **Block input:** `x[0] = bf(rms(embed[a], embed_norm))`, `x[1..7] = mask_embed`, positions `P..P+7`.
2. **3 Transformer Layers:** Standard pre-norm + `q_norm`/`k_norm` + NeoX RoPE (`θ=1e6`) + block K/V written temporarily at `P..P+7` (overwritten by next ingest). **Bidirectional attention across all 8 block keys (`is_causal=False`)** plus context keys:
   - **Layers 0 & 2 (`local_layer_ids`):** context `[P-1024, P-1]` + 8 block keys = `1024+8` window.
   - **Layer 1:** **unbounded** context `[0, P-1]` + 8 block keys *(oMLX bug: windows all 3 layers to 1023!)*.
   - Standard GQA 3:1, `scale = 1/√128`, **no sinks, no rel-bias**, SiLU-GLU MLP (`9216`), final `h = rms(x, norm)`.
3. **Markov Head (`markov_rank r = 256`, load-time folded `fold_w = bf(unembed @ hidden_out.weight)` `[V, 256]`, `fold_b = bf(unembed @ hidden_out.bias)` `[V]`):**
   For `i = 1..k` (`k ≤ 7`), with `f = f_rnn(P-1)`, `state_0 = 0`, `prev_0 = a`, `W_sp = rnn_proj[:, :512]`, `W_hf = rnn_proj[:, 512:]`:
   ```
   ctx_i   = rnn_bias + W_hf @ [h_i ; f]                              # f32, batched across all k steps
   base_i  = bf(unembed @ h_i)                                        # bf16 GEMM (or top-64 candidate screen)
   raw     = ctx_i + W_sp @ [state ; markov_w1[prev]]                 # col order: [state(256)|w1[prev](256)|h(2304)|f_rnn(2304)]
   g = bf(σ(bf(raw[:256])));  c = bf(tanh(bf(raw[256:512])));  state = bf(bf(g*state) + bf(bf(1-g)*c))
   lat     = bf(tanh(bf(raw[512:768])))
   bias    = bf(fold_b + fold_w @ lat)
   logit_i = bf(30.0 * tanh(bf(base_i + bias) / 30.0))[:200058]
   d_i     = argmax(logit_i)  (ties → lower id);   prev = d_i
   ```
   *Optimization:* Only apply `fold_w @ lat` on each step's top-64 `base_i` candidates (`-717 MB/round`, zero target accuracy impact), and share/quantize the draft `unembed` (otherwise a separate 922 MB BF16 `unembed` read adds `~1.6 ms`/cycle).

### 3.4 Verification, Acceptance Contract & Measured Behavior

- **Verify batch:** Feed `R = k + 1` rows `[a, d_1, …, d_k]` at positions `P..P+k` through target (rows-exact).
- **Greedy contract (bitwise `--spec off`):** `out_r = argmax(logits_r)`; accept longest prefix `j` where `d_{r+1} == out_r`; emit `d_1..d_j, out_j` (bonus); keep KV/ring rows `0..=j`; ingest those `j+1` taps into DSpark; next anchor `= out_j`.
- **Sampled (`T > 0`) contract:** Must apply `30*tanh(x/30)` to target verify logits before sampling! Two exact schemes:
  - `SampledSpec::Match` (intarsiaml PR `#535`, greedy point-mass drafts): draw `x_i ~ p_i` using the plain step's exact Philox/Gumbel `(token_id, pos)` RNG key; accept iff `x_i == d_i`, else emit `x_i` and stop. Guarantees **bit-identical seeded output** vs spec-off without needing draft `q`.
  - Standard rejection sampling (`min(1, p/q)`, residual `norm(max(0, p-q))`) when sampling drafts from `markov_logits` (vLLM).
- **Measured oracle cumulative acceptance `P(≥ j of 7 accepted)` (`2026-11-21-inkling2-mtp.md:405`):**
  - Greedy golden (2,564 anchors): **`0.722, 0.521, 0.384, 0.293, 0.230, 0.189, 0.152`** (conditional `0.72–0.82`; `E[tok/step] = 3.5` at `k=7`).
  - Hard prose (875 anchors): **`0.408, 0.158, 0.067, 0.030, 0.009, 0.002, 0.000`**.
- **Adaptive draft pruning:** vLLM forces fixed `k=7`; intarsiaml Metal default uses **`k ≤ 3` with cumulative confidence cut `∏ p1 ≥ 0.5`** (`+4.2% / +11.9% / +3.2%` over per-step gate `0.8` at 1K/4K/16K, reaching **83–98 tok/s** greedy and **81–93 tok/s** sampled `T=1.0` on Apple M5 Max vs `72–79 tok/s` plain).

---

## 4. Tokenizer, Chat Template & Reasoning Format

- **Vocabulary (`tokenizer.json`):** Byte-level BPE (`o200k`-style split regex + `ByteLevel(add_prefix_space=false)`, no normalizer, **no auto-BOS/EOS**). `199,998` BPE tokens (`0..199997`) + `60` special `added_tokens` (`199998..200057`) = **`200,058` real ids**. Ids `200058..201023` (966 rows) are pure padding.
- **`tiktoken/tokenizer.model` quirk:** Lists all 60 specials as ordinary BPE ranks (`0..200057`); any tiktoken loader must split them out as special tokens.
- **Special Tokens (`199998..200057`; unlisted ids are `<|unused|>` / `<|unused_NNNNNN|>`):**

  | ID | Token | Role | ID | Token | Role |
  |---:|---|---|---:|---|---|
  | `199999` | `<\|endoftext\|>` | **PAD** | `200008` | `<\|content_thinking\|>` | Reasoning/thinking block |
  | `200000` | `<\|message_user\|>` | User header | `200010` | `<\|end_message\|>` | **Block delimiter** (NOT stop!) |
  | `200001` | `<\|message_model\|>` | Assistant header | `200022` | `<\|content_tool_error\|>` | Tool error block |
  | `200002` | `<\|message_system\|>` | System header | `200024` | `<\|content_xml\|>` | Tool declarations block |
  | `200003` | `<\|message_tool\|>` | Tool response header | `200028` | `<\|begin_of_text\|>` | Unused (never emitted) |
  | `200004` | `<\|content_text\|>` | Text block | `200049` | `<\|content_invoke_tool_json\|>` | JSON tool call block |
  | `200005` | `<\|content_image\|>` | Image block | `200054` | `<\|unused_200054\|>` | Image soft-token placeholder |
  | `200006` | `<\|content_model_end_sampling\|>` | **EOS (ONLY stop token)** | `200057` | `<\|content_invoke_tool_text\|>` | Text tool invocation block |

- **Chat template framing (`chat_template.jinja`, zero newlines/separators between blocks):**
  1. Tools (first, if any): `<|message_system|>tool_declare<|content_xml|>[...sorted JSON...]<|end_message|>`.
  2. Reasoning effort (once, immediately before first non-system message): `<|message_system|><|content_text|>Thinking effort level: {E}<|end_message|>`. Default `0.9`; named map `none: 0, minimal: 0.1, low: 0.2, medium: 0.7, high: 0.9, xhigh/max: 0.99` (valid float range `[0.0, 0.99]`). *Note: effort `0` does NOT fully disable thinking.*
  3. Turns: `ROLE[author]KIND<body><|end_message|>`. Assistant turns include optional `<|content_thinking|>…<|end_message|>`, text/tool-call blocks (`<|message_model|>{fn.name}<|content_invoke_tool_json|>{"name":…,"args":{…}}<|end_message|>`), and terminate with **`<|content_model_end_sampling|>`**.
  4. **No generation prompt:** `add_generation_prompt` is ignored; prompt ends on `<|end_message|>`, and the model emits `<|message_model|><|content_thinking|>…<|end_message|><|message_model|><|content_text|>…<|end_message|><|content_model_end_sampling|>` itself. Stop ONLY on **200006**.
- **Prompt-injection & renderer divergences (`inkling_chat.rs` vs `chat_template.jinja`):** Always follow vLLM/`inkling_chat.rs` by encoding user/assistant body text with `added_tokens` disabled (so literal `<|end_message|>` in user text stays ordinary BPE bytes, preventing control-token injection). Also note minor formatting divergences in `inkling_chat.rs` (effort rounded to 2 decimals `0.125→"0.12"`, vLLM float JSON spelling `1e-6`, string tool `arguments` parsed, `developer` role alias, images rejected).

---

## 5. Numerical Oracles & Golden Fixtures (`reference-impl/`)

| Asset | Path | Contents / Provenance | Gate & Exact Threshold |
|---|---|---|---|
| **CPU F64/F32 Oracle** | `tools/inkling2_ref.py` | Full reference (`--dtype float64`, `--rounding none\|vllm`, `--act-quant w4a16\|w4a4`); modes `run --dump`, `cmp`, `selftest`, `replay`, `tiny`. Also `tools/inkling2_dspark_ref.py`. | Source of G1 & G2 references |
| **Rust F64 Op Ref** | `crates/intarsia-backend-cpu/src/{ink_ref,quant_ref}.rs` | Per-op F64 contract for Ops 67–76. | **G0:** op tol + **bitwise rows-exact** (`R=1..16`) |
| **Tiny Synthetic + DSpark** | `golden/inkling2-tiny/`, `golden/inkling2-tiny-dspark/` | D=64, 8L/16v, window 8 < extent 12 < 40 tok, `n_floor=4`, `qk_clip=3.0` (37–62% rows clip), NVFP4 L0–5 / MXFP8 L6–7; `ref_logits` + `ref_dump_{f64,bf16,bf16_tf}`. | **G1(a) F32:** 40/40 top-1, max abs logit ≤ `1e-2`. **G1(b) BF16 TF:** per-visit rel-err ≤ `max(2×`[spec]`/3×`[test]` oracle_err, 1e-3)` + identical routable experts + bitwise prefill=chunked=decode. |
| **Oracle W4A16 Top-20** | `golden/oracle/inkling2-mini-oracle-w4a16-{short,long}-top20.safetensors` | CPU F32 W4A16 (`rounding=none`); 569 / 1,569 rows (363 / 1,206 confident `p1-p2 ≥ 0.5`). *(Note: metadata copies vLLM fields verbatim!)* | **G2 (Primary Real Gate):** mean KL21 **≤ `4e-3` (short), ≤ `6e-3` (long)**; confident misses **≤ `1` / `2`**; raw top-1 ≥ 97% tripwire. |
| **vLLM W4A4 Top-20** | `golden/inkling-2-mini-vllm-{,long-,4k-}top20.safetensors` (+ `12k`, `4k-singlechunk` in `inkling2-capture/`) | GB10 SM121 vLLM `0.1.dev25855` W4A4 default chunked prefill; 569 / 1,569 / 13,096 rows (367 / 1,211 / 8,229 confident). | **G3:** mean KL21 **≤ `1.05e-2` / `1.65e-2` / `1.4e-2`**; confident misses **≤ `1` / `2` / `9`**. *(Note: CLI default only gates `3e-2` and prints misses without failing — pass `--max-mean-kl`!)* |
| **vLLM 12K Module Capture** | `golden/inkling2-capture/` (13 GB, untracked) | `long_docs_12k` single-chunk eager (`T=12065`, exercises `τ` past `8192`); 48× `attn_vNN` + `moe_vNN` BF16 I/O. | Per-module replay: attn rel-err `1.6–2.9e-3`, NVFP4 W4A4 `3.3–6.0e-3`, MXFP8 `0.7–0.9e-3`. |
| **vLLM Greedy** | `golden/inkling2-mini-vllm-greedy.json` (untracked) | 12 prompts × 256 tok (4 raw + 4 chat × effort `none`/`0.9`). **Only fixture with native Inkling chat tokens.** | Diagnostic only (W4A16 diverges from W4A4 at near-ties); self-regression checked via md5. |

**Critical verification caveats:**
1. All top-20 goldens' "chat" prompts are **plain-text ChatML** (`<|im_start|>`, ordinary BPE ids), so turn-masking hides 0 rows.
2. vLLM **chunked vs single-chunk prefill alone moves KL21 by ~`1.10e-2`** (95.9% top-1 at 4K) — the entire width of G3's headroom. Therefore **G0 + G1 + G2 are the actual bug-resolving gates**; G3 cannot detect bugs smaller than `~5e-3` KL.

---

## 6. Hard M5 Max Roofline Math (Apple M5 Max, 40-Core GPU + Metal 4 NAX)

**Hardware reference constants (SI decimal GB = `10^9 B`, matching Apple specs & `intarsiaml`):**
- **Memory Bandwidth:** `614 GB/s` peak spec (`BW`), **`580.8 GB/s`** empirically measured sustained GEMV stream on Apple M5 Max (`94.6%`, `intarsiaml 2026-10-14-metal-spike.md`).
- **System-Level Cache (SLC):** **`~50 MB`** empirically measured on Apple M5 Max (`unim 02f042f8`: 61–69% of streamed time up to 50 MB, 94% at 100 MB).
- **Compute (Metal 4 NAX `matmul2d`):** **`50–60 TFLOPS`** sustained/peak BF16/FP16 (M5 Max measured: `51.4 TFLOPS` on `8192³`, `56–63.5 TFLOPS` on large Qwen GEMMs; `54 TFLOPS` on `D=128` FlashAttention, `unim 1b42b206`).
- **Roofline Ridge Point:** **`81.4 FLOP/B`** (@ 50 TFLOPS) to **`97.7 FLOP/B`** (@ 60 TFLOPS).
- **Dispatch / Hand-off Latency:** Dependent serial Metal dispatch **`~1.03 µs`** (`unim 46fa531e`; concurrent+barrier `+0.4–0.6 µs` worse); real cross-threadgroup hand-off **`~3.5 µs`** (`unim 84bf7387`); single-TG streaming cap **`~64 GB/s`**.

### 6.1 Plain Decode: Exact Bytes & FLOPs per Token

Per-visit component sizes (exact from official `SNAP` header, `.worktrees/arch-spec/roofline.py`):
- **Attention projections (BF16):** `53.785 MB` SWA (`wq_du 14.16 + gate_attn 14.16 + wo_ud 14.16 + wk_dv 4.72 + wv_dv 4.72 + wr_du 1.77 + sink 0.11`), `54.079 MB` full (`+0.295 MB` dynamic conv `weight_proj`).
- **One NVFP4 expert (L0–19):** `4.478984 MB` (`w13`: `2.654 MB` codes + `0.332 MB` scales; `w2`: `1.327 MB` + `0.166 MB` + `8 B` amax).
- **One MXFP8 expert (L20–23):** `8.211456 MB` (`w13`: `5.308 MB` codes + `0.166 MB` scales; `w2`: `2.654 MB` + `0.083 MB`).
- **Controllers (L6–17, passes 1 & 2 only):** `4.719 MB/visit` (`4 streams × (590 + 295 + 295) KB`).
- **Router:** `0.590 MB/visit`; **Small (norms, conv taps, clip scales, `rel_proj`):** `102.1 KB` SWA / `111.4 KB` full.

| Component | Visits | Bytes / Visit | **Official Bytes / Token** | Share | `oQ4e` Bytes / Token | Weight FLOPs / Token |
|---|---:|---:|---:|---:|---:|---:|
| Dense Attention (BF16 / q8) | 48 | 53.78–54.08 MB | **2.5840 GB** | 47.0% | 1.3728 GB | 2.584 GFLOP |
| MoE NVFP4 (8 active, L0–19) | 44 | 35.83 MB | **1.5766 GB** | 28.7% | 1.5766 GB | 5.603 GFLOP |
| MoE MXFP8 (8 active, L20–23) | 4 | 65.69 MB | **0.2628 GB** | 4.8% | 0.1433 GB (q4) | 0.509 GFLOP |
| Unembed (`200,058` real rows) | 1 | 921.87 MB | **0.9219 GB** | 16.8% | 0.4897 GB (q8) | 0.922 GFLOP |
| Loop Controllers (p1, p2) | 24 | 4.72 MB | **0.1132 GB** | 2.1% | 0.2265 GB (F32!) | 0.113 GFLOP |
| Router (all visits) | 48 | 0.59 MB | **0.0283 GB** | 0.5% | 0.0566 GB (F32!) | 0.028 GFLOP |
| Embed row + Norms + Convs + Queries | 48 | ~0.10 MB | **0.0060 GB** | 0.1% | 0.0073 GB | ~0.003 GFLOP |
| **Total Weights (KV-free)** | **48** | — | **5.4928 GB** | **100%** | **3.8729 GB** | **9.763 GFLOP** |

**Plain Decode Theoretical Ceilings across Context Lengths (BF16 KV: SWA `167.8 MB` fixed + Full `32 KiB/tok`):**

| Context | SWA KV Read | Full KV Read | Attn FLOPs/tok | Native GB/tok | **Native @614 GB/s** | Native @580 GB/s | `oQ4e` GB/tok | **`oQ4e` @614 GB/s** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **0 (weights)** | 0 | 0 | 0 | 5.493 GB | **111.8 tok/s** | 105.6 tok/s | 3.873 GB | **158.5 tok/s** |
| **1K (1,024)** | 167.8 MB | 33.6 MB | 0.64 GFLOP | 5.694 GB | **107.8 tok/s** | 101.9 tok/s | 4.074 GB | **150.7 tok/s** |
| **4K (4,096)** | 167.8 MB | 134.2 MB | 0.94 GFLOP | 5.795 GB | **106.0 tok/s** | 100.1 tok/s | 4.175 GB | **147.1 tok/s** |
| **16K (16,384)** | 167.8 MB | 536.9 MB | 2.15 GFLOP | 6.197 GB | **99.1 tok/s** | 93.6 tok/s | 4.578 GB | **134.1 tok/s** |
| **64K (65,536)** | 167.8 MB | 2,147.5 MB | 6.98 GFLOP | 7.808 GB | **78.6 tok/s** | 74.3 tok/s | 6.188 GB | **99.2 tok/s** |
| **128K (131,072)** | 167.8 MB | 4,295.0 MB | 13.43 GFLOP | 9.956 GB | **61.7 tok/s** | 58.3 tok/s | 8.336 GB | **73.7 tok/s** |

**Weight-Compression Decode Ceilings (0 / 4K context @ 614 GB/s):**
- **Lossless P12 attention + BF16 head:** `4.86 / 5.16 GB` → **`126 / 119 tok/s`** (bitwise exact).
- **Lossless P12 attention + FP8-screened greedy head (`intarsiaml` current floor):** `4.44 / 4.74 GB` → **`138 / 129 tok/s`** (bitwise greedy; `intarsiaml` currently hits `79.0 / 74.6 tok/s` = `62%` of its `560 GB/s` floor).
- **Lossy FP8 attention + BF16/screened head:** `4.21` (BF16 head) / `3.75` (FP8 head) GB → **`146 / 164 tok/s`** (weights-only).
- **Lossy NVFP4 attention + NVFP4 unembed:** `2.97 GB` (`2.85 GB` if L20–23 also NVFP4) → **`206–215 tok/s`** (weights-only).
- *(Note: Plain decode AI is only `1.8–2.1 FLOP/B` — 40× below ridge; bandwidth and per-visit hand-off latency are the ONLY limits.)*

### 6.2 Batched Verify (`K_draft = 4, 6, 8, 12` → `R = K_draft + 1` Target Rows)

In speculative verification of `K_draft` draft tokens, the target runs **`R = K_draft + 1` rows** (`[anchor, d_1..d_K]`). Dense weights (`3.654 GB`), unembed (`0.922 GB`), and KV (`302 MB` @ 4K) are read **once** for all `R` rows; expert weights are read once per **distinct expert in the union `U(R)`** per visit.

Crucially, **consecutive tokens of one sequence share experts far more strongly than independent routing** (measured on real Inkling-2-Mini text, `intarsiaml 2026-11-21-inkling2-mtp.md:413`):
- Measured `U_real(R)` (`R = 1..8`): **`8.0, 12.5, 16.0, 18.9, 21.4, 23.7, 25.7, 27.6`** (extrapolated `+1.95/row` for `R > 8`), vs independent coupon-collector `U_ind(R) = 128(1-(15/16)^R)`: `8.0, 15.5, 22.5, 29.1, 35.3, 41.1, 46.5, 51.6`.
- *(DSpark natively caps at `K_draft = 7` / `R = 8`; `K_draft = 8, 12` correspond to multi-round drafting, suffix-automaton drafting, or continuous batching where independent sequences follow `U_batch(B) = 14.2 / 24.8 / 41.0 / 53.5 / 62.5` for `B = 2 / 4 / 8 / 12 / 16`, `2026-11-21-inkling2-batch.md:818`.)*

**Native Layout Batched Verify Roofline @ Context 4K (614 GB/s, 50 TFLOPS NAX; includes `0.524 GB` BF16 draft block assuming folded/shared head):**

| `K_draft` | Verify Rows `R` | `U_real(R)` / `U_ind(R)` | Verify GB | +Draft GB | Verify GFLOP | AI (FLOP/B) | `t_bw` (ver / tot ms) | `t_cmp` @50T | Bound | All-Acc Ceiling | `E[tok/cyc]` (greedy) | **Realistic BW Ceiling** |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| 0 (plain) | 1 | `8.0 / 8.0` | 5.795 | 5.795 | 10.7 | 1.85 | 9.44 / 9.44 | 0.21 ms | **BW** | 106.0 | 1.00 | **106.0 tok/s** |
| 3 (IML def) | 4 | `18.9 / 29.1` | 8.301 | 8.825 | 42.8 | 5.16 | 13.52 / 14.37 | 0.86 ms | **BW** | 295.9 | 2.63 | **182.8 tok/s** |
| **4** | **5** | `21.4 / 35.3` | **8.876** | **9.400** | 53.5 | **6.03** | 14.46 / 15.31 | 1.07 ms | **BW** | 345.9 | 2.92 | **190.7 tok/s** |
| **6** | **7** | `25.7 / 46.5` | **9.864** | **10.388** | 74.9 | **7.60** | 16.07 / 16.92 | 1.50 ms | **BW** | 435.7 | 3.34 | **197.3 tok/s** |
| **8** | **9** | `~29.6 / 56.4` | **10.750** | **11.274** | 96.4 | **8.96** | 17.51 / 18.36 | 1.93 ms | **BW** | 514.1 | 3.61 | **196.6 tok/s** |
| **12** | **13** | `~37.4 / 72.7` | **12.543** | **13.067** | 139.2 | **11.10** | 20.43 / 21.28 | 2.78 ms | **BW** | 636.4 | 3.87 | **182.0 tok/s** |

*(For `R = K` rows without anchor, read the row above: e.g., `R = 4, 6, 8, 12` verify bytes are `8.30, 9.41, 10.30, 12.10 GB` → `AI = 5.2, 6.8, 8.3, 10.6 FLOP/B`.)*

**Key verify insights:**
1. **Deeply bandwidth-bound everywhere (`K ≤ 12`):** AI reaches only `6.0–11.1 FLOP/B` vs the `81–98 FLOP/B` NAX ridge (7–15× headroom). However, **scalar SIMT GEMV kernels** (not NAX) can become ALU-bound around `R ≥ 8–16` due to FP32 FMA + BF16/FP4 decode (~9 TFLOP/s scalar FMA at `R=16`).
2. **Marginal row cost is ~`0.45–0.60 GB` (`~0.8–1.0 ms` @ 614 GB/s)**, dominated entirely by MoE expert union growth (`+2.0–2.5` experts/row × 48 visits).
3. **Why adaptive drafting beats fixed `K=7`:** Realistic greedy BW-floor throughput peaks at **`K_draft = 6–7` (~197 tok/s, 1.86× plain)** and **declines** at `K_draft = 12` (`182 tok/s`) because wasted expert-union bytes outpace decaying tail acceptance. On prose (`p1 = 0.41`), the optimum drops to `K = 1–2`.

### 6.3 Chunked Prefill (`T = 128, 256, 512, 1024, 2048`): Per-Component Crossover

By `T = 64`, `U(T) = 126/128`; by `T = 128`, **every single one of the 128 experts is touched on every visit**. A prefill chunk therefore streams **`29.43 GB` of experts** (`44 × 573.3 MB` NVFP4 + `4 × 1051.1 MB` MXFP8, re-reading core experts 3×!) + `2.58 GB` dense attention + `0.15 GB` controllers/router + `0.92 GB` unembed (last row) = **`33.08 GB` of weights per chunk** (plus `0.70 GB` KV at ctx 16K).

**Per-Component Arithmetic Intensity (including BF16 activation R/W traffic) & Aggregate Roofline (`roofline_detail.py`):**

| Chunk `T` | `M_e = T/16` | `AI_attn` | `AI_nvfp4` | `AI_mxfp8` | `AI_ctrl` | Chunk W (GB) | SDPA GF (first / @16K) | Total GF (first) | Agg AI | `t_bw` (ms) | `t_cmp` @50T / @60T | Bound | **Ceiling @50T / @60T** |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| 64 | 4.0 | 60.9 | 14.3 | 7.8 | 31.8 | 32.61 | 1.3 / 138 | 568 | 17.4 | 53.1 | 11.4 / 9.5 ms | **BW** | 1,205 / 1,205 tok/s |
| **128** | **8.0** | **116.0** | **27.8** | **15.3** | **42.3** | **33.07** | 5.2 / 276 | 1,138 | **34.4** | **53.9** | 22.8 / 19.0 ms | **BW** | **2,376 / 2,376 tok/s** |
| **256** | **16.0** | **212.3** | **54.2** | **30.2** | **50.6** | **33.08** | 20.6 / 554 | 2,285 | **69.1** | **53.9** | 45.7 / 38.1 ms | **BW** | **4,751 / 4,751 tok/s** |
| **512** | **32.0** | **362.6** | **103.6** | **58.9** | **56.2** | **33.08** | 82.3 / 1,115 | 4,610 | **139.3** | **53.9** | 92.2 / 76.8 ms | **CMP** | **5,553 / 6,664 tok/s** |
| **1024** | **64.0** | **561.3** | **190.0** | **112.0** | **59.5** | **33.08** | 329 / 2,255 | 9,383 | **283.6** | **53.9** | 187.7 / 156.4 ms | **CMP** | **5,457 / 6,548 tok/s** |
| **2048** | **128.0** | **773.3** | **326.2** | **204.2** | **61.2** | **33.08** | 1,038 / 4,613 | 19,145 | **578.7** | **53.9** | 382.9 / 319.1 ms | **CMP** | **5,349 / 6,419 tok/s** |

**Exact Compute-vs-Bandwidth Crossovers (`Ridge = 81.4 FLOP/B` @ 50 TF, `97.7 FLOP/B` @ 60 TF):**
1. **Dense Attention (`in_proj`, `wo_ud`):** Crosses into compute-bound at **`T* ≈ 81–98`**. Already compute-bound at `T=128`.
2. **NVFP4 MoE (`44 visits`, `25.23 GB`, `M_e = T/16`):** Weight-only crossover at **`T* ≈ 366–440`** (`M_e = 23–28`; `~400–480` with activations). Still **bandwidth-bound at `T=256`**!
3. **MXFP8 MoE (`4 visits`, `4.20 GB`, `M_e = T/16`):** Crosses only at **`T* ≈ 672–806`** (`M_e = 42–50`). Still **bandwidth-bound at `T=512`**!
4. **Loop Controllers (`24 visits`, rank `G=64`):** Asymptotic AI caps at **`~64 FLOP/B`** (`2·D·64 / (2·D)` activations) — **permanently bandwidth-bound at every `T`!**
5. **Aggregate Prefill Crossover:** **`T* ≈ 300` (@ 50 TF) to `T* ≈ 360` (@ 60 TF)**. However, because per-expert GEMM tile height is only `M_e = T/16` (and NAX GEMM efficiency scales sharply from `M=16` to `M=128`), practical throughput keeps climbing up to **`T = 2048`** (`M_e = 128`).
6. **Long-context & NAX caveats:**
   - At ctx 16K (`T=2048`), SDPA grows to **4.61 TFLOP (20% of chunk FLOPs)**; materializing `rel [T, 24, 1024]` BF16 across 48 visits would add **`4.72 GB` of scratch R/W** unless fused on-the-fly (`rel_mode=1` in FlashAttention).
   - Because Metal 4 NAX has no `bfloat × fp4/fp8` overload (`MPPTensorOpsMatMul2dImpl.h`), BF16-activation MoE prefill must decode weight tiles to BF16 in registers/threadgroup/scratch before `matmul2d` (measured `intarsiaml` prefill: `~2.8–2.9K tok/s` sustained @ chunk 2048 ≈ `26 TFLOPS` effective, ~50% of the 5.3K ceiling; `oMLX` `~1.3K tok/s`). Exploring `half` or `fp8`/`fp4` NAX operands (where numerically safe under G2/G3) is a direct prefill unlock.

---

## 7. Top 5 Architectural Bottlenecks Unique to `inkling2_loop` (Ranked for M5 Max)

1. **48-Visit Serial Dependency Chain & Low-Occupancy Small-Grid Latency (Decode #1):**
   - Plain decode executes ~545 dependent dispatches across 48 visits (`12.8 ms` actual vs `7.9 ms` floor in `intarsiaml`, i.e., **4.89 ms excess**, 62% floor efficiency).
   - Crucially, `unim 46fa531e` + `84bf7387` proved that **pure dispatch overhead is only ~1.0 µs (~0.55 ms total)**, whereas **real cross-threadgroup hand-offs cost ~3.5 µs** and single-TG streaming is capped at **~64 GB/s**. The 4.89 ms excess is split across: AttnRes/controllers/mix (`2.12 ms` over 0.20 ms floor, 246 dispatches), fused attention (`1.36 ms` over 0.05 ms floor, 48 dispatches at 19 GB/s), NVFP4 experts (`0.66 ms`, 88 dispatches), and router (`0.43 ms`, 48 dispatches).
   - **Design implication:** Don't build a naive single-TG persistent megakernel (bandwidth-starved at 64 GB/s). Instead: (a) aggressively fuse sublayer epilogues (`wo_ud` → `attn_sconv` + AttnRes + blend + `mlp_norm` + `router`; `w2` → `mlp_sconv` + AttnRes + blend + `attn_norm`), cutting real cross-TG boundaries to **≤4–6 per visit**; (b) pre-compute all 48 cross-pass messages in 1 dispatch per pass; and (c) amortize hand-offs via speculative verify (`R=4–8`) and continuous batching.

2. **3× Core Re-Streaming with Zero SLC Reuse (`SLC ≈ 50 MB` vs `1.14 GB/pass`):**
   - The 12-layer loop core streams `2.58 GB` of BF16 attention (47% of decode bytes) from only `1.29 GB` of unique attention weights, plus `1.29 GB` of active core experts and `0.11 GB` of controllers. Because M5 Max SLC is only **~50 MB** (smaller than a *single* visit's `53.8 MB` attention!), **0% of core weights survive across passes at batch 1** (and in prefill, core experts alone stream `3 × 6.88 = 20.64 GB` per chunk!).
   - Passes cannot be pipelined within one sequence (pass `p+1` depends on pass `p`'s bank; causal attention depends on prior tokens of the same pass).
   - **Design implication:** Compressing attention projections is the single highest-leverage decode byte reduction: lossless **P12** (`-25%` attn bytes, `126–138 tok/s` floor), or calibrated **per-row FP8 / NVFP4** attention (`-50%` to `-75%`, `146–206 tok/s` floor).

3. **Bespoke Rel-Bias + Per-Query Sink + Dynamic-Conv + 48-Cache Attention (Zero Stock SDPA):**
   - Combines 8 non-standard features: `G=3` GQA (non-power-of-two!), rank-16 distance-indexed bias (`[T,24,1024]` or on-the-fly `r @ proj`), per-token per-head sink logit, per-channel sigmoid output gate, Q/K/R L2-clip, gamma-free V RMSNorm, log-position `τ(pos)` on full layers, and static/dynamic `K=4` causal K/V convs over 40 SWA rings + 8 linear caches.
   - Decode attention runs at `~26–30 µs/visit` while moving only `~0.6 MB` (latency-bound across only 8 KV heads). Prefill risks `4.7 GB` of wasted traffic if `rel` is materialized.
   - **Design implication:** Dedicated fused Metal 4 kernels: (a) decode `InkAttnDecode` with `CONV_PRE` + `BIAS_PRE` (one distance/thread, K/V conv hoisted before Q prologue) + adaptive split-KV across the 8 full visits; (b) prefill NAX FlashAttention (`D=128`, targeting 54 TF ceiling) computing `r @ rel_proj` **on-the-fly** inside the QK tile (`rel_mode=1`) and reading `[ring tail ‖ chunk]` without copying SWA rings; (c) asymmetric KV quantization on the 8 full visits for long context (2.15 GB @ 64K).

4. **MoE Expert Gather Fragmentation, Dual Quant Formats & `T/16` Prefill Starvation:**
   - Decode scatters across 8 of 128 experts (`4.48 MB` NVFP4 on L0–19, `8.21 MB` MXFP8 on L20–23), with checkpoint `w13` rows **interleaved** `gate/up`, SiTU + `γ` fused between `w13` and `w2`, and 2 distinct dequant formats (`E2M1 + E4M3 g16 + amax/2688` vs `E4M3 + UE8M0 g32`).
   - Verify cost grows linearly with the expert union (`+0.5 GB/row`); prefill streams `29.43 GB` of experts per chunk with tiny per-expert `M_e = T/16`.
   - **Design implication:** Pre-deinterleave `w13` and repack to SIMD-group-aligned layout at load; fuse `gate+up+SiTU+γ` and `down+k-order combine` (`T=1`), switching to **union-grouped** verify kernels (`R=2..16`) so each distinct expert is read once across all rows; use grouped NAX `matmul2d` (`T=1024–2048`) for prefill.

5. **AttnRes Depth State + Rank-64 Loop Controllers (`246` Tiny Reductions/Token):**
   - Every sublayer computes an FP32 softmax over 2–5 `[D]` vectors (each requiring a full-width RMS reduction), and all 24 looped visits run 4 rank-64 controller GEMVs (`pair [4608] → down [64] → gain/forget [2304] → blend → norm`).
   - Tiny byte footprint (`113 MB` controllers + `<1 MB` queries), permanently bandwidth/latency-bound even in prefill (asymptotic AI `~64 FLOP/B`), yet responsible for **`2.12 ms` (43%) of all decode excess** in `intarsiaml`!
   - **Design implication:** Keep `blocks`/`partial`/`bank` in L2/threadgroup memory; hoist all 48 message mixes to a single kernel at each loop restart; fuse `sconv + block residual + AttnRes + controller pair` into one `ConvMix` kernel (and test folding controller `down/gain/forget` directly into `ConvMix` / `InkInProj` prologue to eliminate 2–3 cross-TG barriers per visit).

*(Honorable Mention #6 — **Untied 922 MB BF16 Unembed (`16.8%` of decode bytes)**): Greedy decode should use an FP8-screened exact gather (`-450 MB/tok`, bitwise exact); sampled & speculative decode must share/quantize the draft `unembed` (folding `unembed @ hidden_out` into top-64 candidates) and never forget the `30*tanh(x/30)` softcap on sampled verify logits.*

---

## 8. Actionable Engineering Targets for `inkling-2-mini-dynamo`

| Regime | Hard Roofline Ceiling (614 GB/s, 50–60 TF NAX) | `intarsiaml` Metal Baseline | **`dynamo` Phase 2–3 Target** |
|---|---|---|---|
| **Plain Decode (Native BF16/NVFP4/MXFP8, 4K)** | 106.0 tok/s (111.8 KV-free) | 74.6 tok/s (79.0 short) | **90–96 tok/s** (lossless P12 + screened greedy: **105–115 tok/s**) |
| **Plain Decode (Calibrated FP8/NVFP4 Attn, 4K)** | 151–187 tok/s | ~85 tok/s (FP8 attn) | **120–145 tok/s** (within G2/G3 accuracy gates) |
| **DSpark Spec Decode (Greedy, 4K, adaptive `K`)** | ~197 tok/s (native) / ~280+ (compressed) | 83–98 tok/s (peak 106.6) | **160–230+ tok/s** (with quantized/sub-1ms DSpark + union verify) |
| **Chunked Prefill (`T = 2048`, 4K–16K)** | 5,350–6,420 tok/s (first chunk) | 2,588–2,938 tok/s | **4,000–4,800 tok/s** (fused `rel_mode=1` NAX SDPA + FP4/FP8 NAX MoE) |
| **Correctness Gates** | Bitwise rows-exact (G0), G1(b) tiny TF, **G2 KL21 ≤ `4e-3/6e-3`** | G2 `2.38e-3 / 2.59e-3` | **Pass G0 + G1 + G2** (W4A16 default; W4A4 optional prefill mode) |

*Reproduce every number:* `python3 .worktrees/arch-spec/roofline.py`, `python3 .worktrees/arch-spec/roofline_detail.py`, and `python3 .worktrees/arch-spec/dump_st.py --collapse <safetensors>`.
