# Inkling-2-Mini Dynamo: Bit-Exact Metal 4 Kernel Math Contracts

Owner: `arch-spec` (`inkling-2-mini-dynamo`). Date: 2026-11-26.
Aligned with: [model-spec-and-roofline.md](../research/model-spec-and-roofline.md) (#14), [quant-and-speculation.md](../research/quant-and-speculation.md) (#12), [sota-engines-and-metal4.md](../research/sota-engines-and-metal4.md) (#20), and `include/dynamo/{types,format}.hpp`.

**Purpose.** Single authoritative shader implementation bible for Phase 2 Metal 4.0 kernel engineers on Apple M5 Max (Apple M5 Max, 40 GPU cores, Metal 4 NAX `mpp::tensor_ops`, 614 GB/s). Every bit mask, rounding boundary, reduction order, NAX conversion rule, Metal 4 encoder/barrier rule, edge case, and G0–G3 acceptance threshold below is normative.

---

## 0. Global Numerical, NAX & Metal 4 Execution Invariants

1. **Internal precision & storage rounding (`rA`):**
   - Activation dtype `A` is `bfloat` (BF16) in production (`float` supported for G1(a) CPU/f32 verification). `rA(x)` is IEEE round-to-nearest-even (`bfloat(x)` in Metal).
   - **All accumulations, reductions, softmaxes, norms, clips, conv sums, SiTU, and AttnRes mixes run in `float` (FP32).** Never accumulate dot products in `half` or `bfloat`.
   - Use `precise::sqrt`, `precise::rsqrt`, `precise::exp`, `precise::log`, `precise::tanh`, and `precise::divide` for all norms, L2 clips, `τ(pos)`, router sigmoids, softcaps, and softmax denominators (`-ffast-math` fast approximations are forbidden on these paths).
   - Keep **`SRC_EPS = 1e-6f`** (`kSrcEps`, fixed constant for AttnRes source RMS, LoopBlend pair RMS, and Q/K/R L2-clip denominators) distinct from `rms_norm_eps` (`kRmsNormEps = 1e-6f`).
2. **Two Verification Precision Modes (Strict `rows_exact` vs Fast KV-Sharing Verify):**
   - **Strict Bitwise Mode (G0 / G1 / debug flag):** Row `r` of an `R`-row call (`R = 1..16`) MUST be **bit-identical** to the `R = 1` call at `pos[r]` after rows `0..r-1` were committed (fixed per-row chunk partition, FMA chain order, and `simd_shuffle_xor` / simdgroup-index tree independent of `R` or `pos0`).
   - **Fast KV-Sharing Verify Mode (production default for `R = 2..16`):** Dense/MoE SIMT GEMVs stay bitwise rows-exact, while **`ink_attn_gqa_splitk` shares each `[bk=32, 128]` KV tile across all `3 * R` query rows** (switching to NAX `BM=32/64` at `R >= 6`, `10–22×` faster at 16K!) and `commitOpen` handles speculative state without rollback. This relaxes 1-ULP accumulation order on verify attention while staying strictly inside **G2 (`KL21 <= 3.5e-3`)** and **exact speculative target consistency**.
   - Prefill kernels (`T > 16`, NAX `matmul2d`) pass G0 tolerances and G1/G2/G3 gates.
3. **Metal 4 NAX (`mpp::tensor_ops::matmul2d`) operand rules (`MacOSX27.2.sdk/MPPTensorOpsMatMul2dImpl.h`):**
   - Supported `matmul2d` dtypes: `half`, `bfloat`, `int8_t`/`uint8_t`, `int4b`/`uint4b`, `int2b`/`uint2b`, `metal_fp4_e2m1_format`, `metal_fp8_e4m3_format`, `metal_fp8_e5m2_format`.
   - **Hard hardware asymmetry:** `bfloat` pairs with `bfloat`/`int8`/`int4`/`int2`, **NOT** with `fp4_e2m1` or `fp8_e4m3` (which pair ONLY with `half`, `fp4`, or `fp8`).
   - **Rule for `dynamo`:**
     - **Decode & Small Verify (`M = 1..8`):** Always custom **barrier-free SIMT + SIMD-shuffle coalesced GEMVs** (`uint4`/`float4` loads, `0.94 ns/wt` vs `1.90 ns/wt` TG-staged NAX).
     - **Prefill (`T > 16`) & Batched Serving (`B >= 16`):**
       - **Lossless/W4A16 BF16 NAX path (default):** Dense BF16 uses `tensor_inline` + `static_slice` zero-staging `matmul2d<bfloat, bfloat, float>`. NVFP4/MXFP8 experts decode weight tiles to `threadgroup bfloat` (100% exact: `e2m1*e4m3` has ≤5 mantissa bits, `e4m3*2^k` ≤4 bits) and invoke `matmul2d<bfloat, bfloat, float>`, applying SiTU/scales inside the `cooperative_tensor` register epilogue.
       - **Zero-Staging Native FP8/FP4 NAX path (Tier 2a/2b prefill & `B >= 16`):** Because post-RMSNorm/L2-clip activations lie safely inside `[-65504, 65504]` (with 3 extra mantissa bits in `half` vs `bfloat`!), cast normalized activations `bfloat -> half` to unlock direct hardware **`half × metal_fp8_e4m3_format -> float`** (per-row FP8 needs **zero K-loop splitting**, scaling by `row_scale[n]` once in `cooperative_tensor`!) and **`half × metal_fp4_e2m1_format -> float`** (stepping `tilek = 16` per E4M3 group scale). NEVER pass unscaled intermediate sums (`>65504`) to `half`, and always accumulate in `float`.
       - **Never use NAX for `f32 × f32` GEMMs** (drops to TF32 with `~1e-3` error at ~7× latency); keep F32 router/AttnRes/controller dots in SIMT warps.
4. **Metal 4 Unified Command Encoder, Argument Tables, Residency & Sync Contract (`MTL4*.h`):**
   - **Single `MTL4ComputeCommandEncoder` per forward step:** Mixes `dispatchThreadgroups:`, `dispatchThreadgroupsWithIndirectBuffer:MTLGPUAddress`, `copyFromBuffer:`, and `fillBuffer:` inside ONE encoder (zero Metal 3 compute↔blit encoder switch overhead!). Use a ring of 3 `MTL4CommandAllocator`s (`reset()` per frame).
   - **Explicit intra-pass barriers ONLY at true data edges** (Metal 4 compute encoders dispatch concurrently by default!):
     - Compute → Compute dependency (`~1.03 µs` on Apple M5 Max): `[enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice]`.
     - Blit → Compute dependency (KV/ring/tap copy): `[enc barrierAfterEncoderStages:MTLStageBlit beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice]`.
     - Independent work (e.g., DSpark tap Blit copy running alongside Router/AttnRes) executes **without** a barrier.
   - **`MTL4ArgumentTable` (`maxBufferBindCount <= 31`, `maxTextureBindCount = 0`):** All tensor bindings use raw 64-bit GPU addresses `[argTable setAddress:(buf.gpuAddress + off) atIndex:idx]`. Per-visit scalar params live in a pre-populated static constant ring indexed by `visit_idx * 256` bytes.
   - **Queue-bound sharded `MTLResidencySet` (`<= 24` shards attached via `[mtl4Queue addResidencySets:count:]`):** Wire **only** model weights + static scratch arena (`~21 GiB`, safely below `sysctl iogpu.wired_limit_mb`); keep dynamic L1 RAM KV cache & SSD staging buffers **unwired** (`posix_memalign(16384, ...)`) to prevent macOS `IOGPUMemory` kernel panics.
   - **In-stream `MTLSharedEvent` token ring:** GPU sampler writes `{accepted_count, tokens[]}` into lock-free shared ring slot `step % 64` and signals `[mtl4Queue signalEvent:tokEvent value:step]`, eliminating blocking `waitUntilCompleted` host bubbles (`-0.33 to -0.65 ms/step`).
5. **Alignment & Zero-Copy `F_NOCACHE` I/O Contract (`kDynamoPageAlign = 16384`, `kDynamoTensorAlign = 128`):**
   - All weight slabs, de-interleaved `w13`, P12 `codes`, and `mtp` tensors in `.dynamo` bundles are **128-byte aligned** (sections **16 KiB aligned**; fixes official `mtp.safetensors` `data_base % 16 == 8`).
   - **macOS `F_NOCACHE` + `F_RDAHEAD=0` rule:** Every `.dynamo` weight `mmap` and `.dkv`/`.dring` SSD `pread` worker MUST set `fcntl(fd, F_NOCACHE, 1)` + `fcntl(fd, F_RDAHEAD, 0)` AND align **file offset, byte length, AND destination pointer** to `16,384` bytes (`vm_page_size`), else XNU silently ignores `F_NOCACHE` and double-buffers GBs in unified RAM!
   - **Prefix-restore `min_pass_rows >= 17` suffix backoff guard:** When restoring a prefix snapshot leaves `< 17` uncached prompt tokens, rewind the restore cursor into the `m = 16` ring margin so the trailing suffix prefill runs `>= 17` tokens through the standard NAX prefill path (bitwise consistency with full prefill).
   - All kernels MUST handle arbitrary `2`-byte BF16 activation row offsets or assert 16-byte alignment with an unaligned fallback.

---

## 1. MoE Kernels: NVFP4, MXFP8, SiTU, Sigmoid Router & `ink_moe_verify_union`

Model dimensions: `D = 2304`, `I = 1152`, `E = 128`, `K_top = 8`, `route_scale = 8.0f`, `gate_cap = 4.0f`, `up_cap = 25.0f`.
Layer split: **NVFP4 on `L0..19` (44 visits)**, **MXFP8 on `L20..23` (4 visits)**.

### 1.1 Pre-Packed Expert Weight Layouts (Offline Packer → Metal)

Official checkpoint stores `w13` rows **interleaved** (`row 2j = gate[j]`, `row 2j+1 = up[j]`). Offline packer (`tools/nvfp4_repack.py`) **de-interleaves `w13` (and `w13_scale`)** into contiguous gate-then-up slabs `[E, 2I, ...]` (`rows 0..I = gate`, `rows I..2I = up`):

| Format | Tensor | Shape | Dtype | Stride / Alignment |
|---|---|---|---|---|
| **NVFP4 (`L0..19`)** | `w13_codes` | `[128, 2304, 1152]` | `uint8` | 2 E2M1 nibbles/byte (`low nibble = even col`, `high = odd`); row = `1152 B` (`16 B`-aligned) |
| | `w13_scales` | `[128, 2304, 144]` | `uint8` (`FP8 E4M3FN`) | 1 byte per `16` cols (`2304/16 = 144`); row = `144 B` (`16 B`-aligned) |
| | `w2_codes` | `[128, 2304, 576]` | `uint8` | row = `576 B` (`64 B`-aligned) |
| | `w2_scales` | `[128, 2304, 72]` | `uint8` (`FP8 E4M3FN`) | 1 byte per `16` cols (`1152/16 = 72`); row = `72 B` (`8 B`-aligned) |
| | `gscales` | `[128, 3]` | `float` | `[w13_gs, w13_gs, w2_gs]` per expert, computed with exact ULP (§1.2) |
| **MXFP8 (`L20..23`)** | `w13_codes` | `[128, 2304, 2304]` | `uint8` (`FP8 E4M3FN`) | row = `2304 B` (`256 B`-aligned) |
| | `w13_scales` | `[128, 2304, 72]` | `uint8` (`UE8M0`) | 1 byte per `32` cols (`1×32`, **NOT** `32×32`!); row = `72 B` (`8 B`-aligned) |
| | `w2_codes` | `[128, 2304, 1152]` | `uint8` (`FP8 E4M3FN`) | row = `1152 B` (`128 B`-aligned) |
| | `w2_scales` | `[128, 2304, 36]` | `uint8` (`UE8M0`) | 1 byte per `32` cols (`1152/32 = 36`); row = `36 B` (`4 B`-aligned) |

*(Optional hot-expert offline permutation: permute expert index `0..127` identically across `gate.weight`, `gate.bias`, `w13_*`, `w2_*`, `gscales` — mathematically exact, improves TLB/SLC locality.)*

### 1.2 Bit-Exact Dequantization Formulas (Zero LUTs)

**A. NVFP4 (`E2M1 × E4M3FN` g16 + Global Scale):**
Exact mathematical value:
$$W[n, k] = \mathrm{e2m1}(\text{nibble}[n,k]) \cdot \mathrm{e4m3fn}(\text{scale}[n, \lfloor k/16 \rfloor]) \cdot g_e, \qquad g_e = \frac{\mathrm{amax}[e] \cdot 2688.0 / \mathrm{denom}}{2688.0}$$
- **Exact ULP preservation rule:** Official `denom = 2688.0f` (`= 6 × 448`). Compute `g_e` in FP32 as `((amax * 2688.0f) / denom) / 2688.0f` (in `oQ4e`, `global_scale` stores `amax * 2688.0f / denom = amax`, so divide by `2688.0f` at load). Never collapse `amax / denom` differently if targeting 1-ULP parity with `oMLX`/ModelOpt.
- **In-register Metal bit-tricks (`half2` / `half`, zero LUT, exact for all 16 E2M1 codes & all 256 E4M3 bytes):**
  ```cpp
  // Two E2M1 nibbles at bits [0..3] and [16..19] -> exact value * 2^-14
  inline float2 nv_e2m1_x2(uint t) {
      const uint h = ((t & 0x00070007u) << 9) | ((t & 0x00080008u) << 12);
      return float2(as_type<half2>(h));
  }
  // E4M3FN scale byte -> exact value * 2^-8 (0x7F and 0xFF -> quiet NaN)
  inline float nv_e4m3_scale(uint b) {
      if ((b & 0x7Fu) == 0x7Fu) return as_type<float>(0x7FC00000u);
      return float(as_type<half>((ushort)(((b & 0x7Fu) << 7) | ((b & 0x80u) << 8))));
  }
  constant constexpr float NV_FOLD = 4194304.0f; // 2^22 = 2^14 * 2^8
  ```
  - **Verification of E2M1 bit-trick:** E2M1 has bias `1`, `half` has bias `15` (difference `14`), mantissa 1 bit shifted to bit 9 of 10-bit `half` mantissa:
    - `code = 0b000` (0.0) → `half(0x0000) = 0.0`.
    - `code = 0b001` (subnormal `0.5 = 2^-1`) → `half(0x0200)` = subnormal `512 * 2^-24 = 2^-15 = 0.5 * 2^-14`!
    - `code = 0b010..0b111` (`1.0, 1.5, 2.0, 3.0, 4.0, 6.0`) → `half` normal with exponent `e_fp4` (`1..3`) = `2^(e-15) * (1 + m/2) = value * 2^-14`!
    - Sign bit `0b1000` shifted `<< 12` lands in `half` sign bit 15. **Exact for all 16 values** (zero subnormal flush because M-series `half` supports subnormals natively!).
  - **Verification of E4M3FN bit-trick:** E4M3FN has bias `7`, `half` has bias `15` (difference `8`), 3 mantissa bits shifted `<< 7` into top 3 of 10 `half` mantissa bits; subnormals (`e=0, m!=0`) become `half` subnormals `(m << 7) * 2^-24 = (m/8) * 2^-14 = ((m/8)*2^-6) * 2^-8`. **Exact for all 254 finite codes; guard `0x7F/0xFF` for NaN.**
  - **Folding factor:** Multiply the finished per-row FP32 dot product once in the epilogue by `gs_folded = g_e * NV_FOLD`. (For NAX BF16 tile decode, multiply `c * (s * NV_FOLD)` before storing `bfloat` so tiles hold `e2m1 * e4m3` and `g_e` applies in the FP32 epilogue.)

**B. MXFP8 (`E4M3FN × UE8M0` 1×32):**
Exact mathematical value:
$$W[n, k] = \mathrm{e4m3fn}(w[n, k]) \cdot 2^{\text{scale\_u8}[n, \lfloor k/32 \rfloor] - 127}$$
- **In-register Metal decode:**
  ```cpp
  // UE8M0 scale byte -> exact power of 2 in FP32
  inline float mx_ue8m0_scale(uint s) {
      if (s == 0u)   return as_type<float>(0x00400000u); // 2^-127 (FP32 subnormal; check FTZ!)
      if (s == 255u) return as_type<float>(0x7FC00000u); // NaN per OCP MX spec
      return as_type<float>(s << 23);                   // exact 2^(s - 127) for s in 1..254
  }
  // Two packed E4M3FN bytes at bits [0..7] and [16..23] -> exact value * 2^-8
  inline float2 mx_e4m3_x2(uint t) {
      const uint h = ((t & 0x007F007Fu) << 7) | ((t & 0x00800080u) << 8);
      return float2(as_type<half2>(h)); // guard 0x7F/0xFF if untrusted inputs
  }
  ```
  - Fold `* 256.0f` into `sc` (`float sc = mx_ue8m0_scale(s) * 256.0f;` — exact power of 2, or `* 256.0f` on the dot if `s` could exceed `246`; real L20–23 checkpoint scales sit in `113..116`, far from overflow/underflow!).
  - **Edge case:** For `s = 0` (`2^-127`), pre-multiplying `256.0f` yields `2^-119` (`as_type<float>((s + 8u) << 23)` for `s <= 246`), which completely avoids FP32 flush-to-zero on `s = 0`!
  - Always accumulate in `float` before rounding to `bfloat` (intermediate products can exceed `half` max `65504`).

**C. Optional W4A4 Activation Quantizers (Parity / Optional FP4 Prefill Mode Only):**
Default `dynamo` numerics is **W4A16** (BF16 activations). If `act_quant = 1` (W4A4) is requested, use exact IEEE FP32 ops (NO FMA, round-to-nearest division) matching `actq.rs:35-100`:
- **NVFP4 (`fouroversix_mae`, block 16):** `amax = max_c |x_c|`, `enc = min(1536.0f / amax, FLT_MAX)`, `dec = 1.0f / enc`, `outer = amax * (1.0f / 1536.0f)`. Per 16-block: `s6 = e4m3(min(bmax * (enc * (1/6)), 448))`, `s4 = e4m3(min(bmax * (enc * 0.25f), 448))`; for each `s ∈ {s6, s4}` compute `inv = min(1.0f / (s * dec), FLT_MAX)`, `c[j] = e2m1_rne_sat(v[j] * inv)` (ties-to-even: `0.25→0, 0.75→1, 1.25→1, 1.75→2, 2.5→2, 3.5→4, 5.0→4`), `err[j] = |(c[j] * s) * outer - v[j]|`, pairwise-tree sum `err[0..15]`; pick `s4` strictly iff `e4 < e6`. Output `xq = c * s` (BF16-exact) and `outer`.
- **MXFP8 (block 32):** `raw = bmax * (1.0f / 448.0f)`, `e = ((as_type<uint>(raw) + 0x007FFFFFu) & 0x7F800000u) >> 23`; if `raw <= 2^-127` set `e = 0`; `e = min(e, 254u)`; `scale = max(2^(e-127), 2^-127)`; `inv = (e == 0) ? 2^127 : 1.0f / scale`; `xq = rA(e4m3(clamp(v * inv, -448, 448)) * scale)`.

### 1.3 MoE Sigmoid Router (`ink_route_f32`)

**Inputs:** `x [T, 2304]` (BF16), `W_gate [128, 2304]` (BF16), `bias [128]` (F32).
**Outputs:** `weights [T, 8]` (F32), `ids [T, 8]` (I32), optional `logits [T, 128]` (F32).
**Exact Math (per row `t`, one simdgroup per row or fused GEMV + route):**
1. **Logits (FP32):** `l[e] = Σ_{c=0..2303} float(x[t, c]) * float(W_gate[e, c])` in fixed chunk order (`float4` / `ushort4` loads, lane-strided `simd_sum`), strictly FP32.
2. **Selection score (bias is SELECTION-ONLY):**
   `p_e = 1.0f / (1.0f + precise::exp(-l[e]))`, `sel[e] = p_e + bias[e]`.
   *(For numerical stability at large negative `l[e]`, `log_sig(l) = -ink_log1p(exp(-l))` if `l >= 0` else `l - ink_log1p(exp(l))`.)*
3. **Top-8 Selection:** 8 rounds of `(value desc, index asc)` argmax (`v1 > v2 || (v1 == v2 && i1 < i2)`). **Ties strictly prefer the lower expert id.** NaN loses to every finite value.
4. **Renormalized Weights (`× route_scale = 8.0f`, using UNBIASED logits `l[ids_k]`):**
   $$\gamma_k = 8.0 \cdot \frac{\sigma(l_{\text{ids}_k})}{\sum_{m=0}^{7} \sigma(l_{\text{ids}_m})} = 8.0 \cdot \mathrm{softmax}\bigl(\log\sigma(l_{\text{ids}_{0..7}})\bigr)_k$$
   - Computing via `softmax(logsigmoid)` avoids `0/0` underflow when all 8 logits are strongly negative (`l < -88`); if using direct `p_k / (sum + 1e-20f)`, verify `l > -80` (identical to <1 ULP on normal logits).
5. **Edge cases:** `T = 1..16` MUST be rows-exact; duplicate/tied `sel` values deterministically pick lower id; `ids` are stored in descending `sel` order (slot `0` = highest `sel`).

### 1.4 SiTU Epilogue & `ink_moe_verify_union` Contract

**Exact SiTU formula per `(token t, slot k ∈ 0..7, expert e = ids[t, k], row r ∈ 0..1151)`:**
```cpp
// g, u are BF16-rounded gate and up matmul outputs:
float g = float(rA(dot_gate * gs_w13));
float u = float(rA(dot_up   * gs_w13));
float sig_g = 1.0f / (1.0f + precise::exp(-g));               // sigmoid of UNCAPPED g!
float g_cap = 4.0f  * precise::tanh(g * 0.25f);               // gate_cap = 4.0f
float u_cap = 25.0f * precise::tanh(u * 0.04f);               // up_cap   = 25.0f
bfloat a_r  = bfloat(g_cap * sig_g * u_cap * weights[t, k]);  // γ applied BEFORE w2!
```
**Down projection & combine:**
```cpp
bfloat y_k[c] = bfloat(dot_down_c * gs_w2);                   // rounded to BF16 per expert slot
float  sum_c  = 0.0f;
for (int k = 0; k < 8; ++k) sum_c += float(y_k[k][c]);        // STRICTLY ascending slot order k = 0..7!
out[t, c]     = bfloat(sum_c);                                // one final BF16 round
```

**`ink_moe_verify_union` Kernel Contract (Decode `R=1` & Multi-Row Verify `R=2..16`):**
At `R = 2..16`, consecutive verify tokens share experts heavily (`U_real(4) = 18.9`, `U_real(8) = 27.6` vs `51.6` independent). Never reload the same expert for multiple rows!
1. **Union bucketing (`R <= 16`, on-device, zero host sync):**
   - **Down + Tail Epilogue (`ink_moe_w2_tail`, `TAIL=1`, inspired by `MLX-Serve` `downs.metal`):**
     - For `R == 1`: Fuses `w2` + strict ascending `k = 0..7` combine (`moe_out = rA(sum_k float(y_k))`) + `K = 4` causal `mlp_sconv` (`mc`) + block residual update (`partial_new`) + optional ring write in **ONE launch**!
     - **CRITICAL EXACTNESS CORRECTIONS vs `MLX-Serve` `downs.metal`:** (1) `γ_k` MUST be multiplied **BEFORE `w2`** inside SiTU (NOT after `w2`!), and (2) `mlp_sconv` MUST accumulate `x_t + Σ_{l=0..3} taps[l,c] * x(p-l,c)` entirely in **FP32**, multiply by `5^-0.5`, and round **ONCE** to BF16 (`mc`) — do **NOT** round the conv sum to BF16 before adding `+ x_t` (that was an oMLX/MLX-Serve divergence)! Then update `partial_new = rA(float(attn_out) + float(mc))` on `first` (`L % 6 == 0`), or `rA((float(partial) + float(attn_out)) + float(mc))` otherwise.
     - For `R ∈ 2..16`: **Indirect-dispatched union-grouped `ink_moe_verify_union`**: Router (`Launch 3`) builds the unique expert table `{expert_id, uint16_t row_mask, uint8_t slot_for_row[16]}` (`u_count <= 128`) AND writes `{grid_x = u_count, grid_y = N_tiles, grid_z = 1}` (`MTLDispatchThreadgroupsIndirectArguments`) to the static arena → host dispatches via `dispatchThreadgroupsWithIndirectBuffer:MTLGPUAddress` with **zero CPU readback**!
     - **Gate+Up (`ink_moe_gu_union`):** Stream each unique expert's `w13` **once** (8 lanes/row, 32-elem chunks). Decode each 32-elem weight chunk ONCE into registers, apply the identical FMA chain (`nv_dot16d` / `mx_dot32d`) across each active `(row, slot)` in `row_mask`, reduce via `simd_shuffle_xor` `(1, 2, 4)`, apply SiTU + `weights[row, slot]`, write `a[pair, I]` BF16.
     - **Down (`ink_moe_dn_union`) + Tail Gather (`ink_moe_gather_tail`):** Stream each unique expert's `w2` **once** (4 lanes/row, 9 chunks/lane), write `y[pair, D]` BF16; then `ink_moe_gather_tail` sums `y[t*8 + k, c]` strictly in ascending `k = 0..7` order, runs `mlp_sconv` + residual update (respecting `commitOpen` scratch rows on verify!), and prepares next-visit state.
   - **Rows-exact guarantee:** Every `(t, k)` pair executes the **exact same chunk order, FMA order, xor-shuffle reduction, and BF16 roundings** whether `R = 1` (`w2_tail`) or `R = 2..16` (`dn_union + gather_tail`), so `R`-row verify MoE is **bit-identical** to `R` single-row decode calls!
   - **Prefill (`T > 16`):** Sort `(token, slot)` pairs by `expert_id` into tiles of `BM ∈ {32, 64}` (`moe_group`), decode each weight block once per tile into threadgroup `bfloat` (exact) — or `half × fp4/fp8` NAX if opt-in — accumulate via Metal 4 `mpp::tensor_ops::matmul2d` in FP32, apply SiTU in `cooperative_tensor` epilogue, then `k`-order gather.

---

## 2. P12 Lossless BF16 Packing, Per-Row FP8 & Exact FP8 `HeadScreen`

### 2.1 P12 Lossless BF16 Codec (`12.016 bpw`, Bit-Exact to BF16)

Applies to dense weights `[N, K]` (`K % 8 == 0`, `K <= 65536`): `in_proj`, `wo_ud`, `unembed`, and `controllers.{down,gain,forget}` (Tier 1 lossless mode cuts decode weight traffic `5.49 -> 4.61 GB/tok`).

**Binary Storage Layout (`codes` + `aux`):**
- `codes`: `uint8 [N, 3*K/2]` (row stride = `12 * (K/8)` bytes; 16-byte aligned when `K % 16 == 0`, true for `K ∈ {64, 2304, 3072, 4608}`).
  - Each row `n` is split into two planes across `k8 = K/8` chunks (`c = 0..k8-1`):
    - **Plane A (`bytes [0 .. K)`):** `W0, W1` (`uint2`) at byte offset `8*c`.
    - **Plane B (`bytes [K .. 3K/2)`):** `W2` (`uint`) at byte offset `K + 4*c`.
- `aux`: `uint32 [N + 1 + E]` (`E < 2^24` total escapes across matrix):
  - Header `aux[n]` (`n = 0..N-1`): `(start_n << 8) | b_n`, where `b_n ∈ 0..240` is the row's optimal 16-exponent base window `[b_n, b_n + 15]` (ties → smallest `b_n`).
  - Sentinel `aux[N]`: `(E << 8) | 0`.
  - Escapes `aux[N + 1 + start_n .. N + 1 + start_{n+1}]`: each `(col << 16) | bf16_bits`, strictly ascending `col`.

**Bit-Exact Pack Formula (8 BF16 elements `u[0..7]` in chunk `c`):**
```cpp
// For each element u: exponent e = (u >> 7) & 0xFF.
// If b_n <= e <= b_n + 15:  h = (u & 0x807F) | ((e - b_n) << 7)   // bits 11..14 are ZERO!
// Else (escape):            push (col << 16 | u) to side list; h = 0.
uint Q0 = h0 | (h1 << 16),  Q1 = h2 | (h3 << 16),  Q2 = h4 | (h5 << 16),  Q3 = h6 | (h7 << 16);
// Pack Q3's 12 active bits/half into the 4 zero-hole bits (11..14, 27..30) of W0, W1, W2:
uint W0 = Q0 | ((Q3 & 0x000F000Fu) << 11);
uint W1 = Q1 | ((Q3 & 0x00F000F0u) << 7);
uint W2 = Q2 | ((Q3 & 0x07000700u) << 3) | ((Q3 & 0x80008000u) >> 1);
```

**Bit-Exact Metal Unpack Formula (exact `uint4` = 8 BF16 elements matching raw BF16 load):**
```cpp
inline uint4 p12_load_chunk(device const uint2* planeA, device const uint* planeB,
                            uint bb /* (b_n) * 0x00800080u */,
                            device const uint* side, uint ns, uint c) {
    const uint2 a = planeA[c];
    const uint  b = planeB[c];
    const uint q3 = ((a.x >> 11) & 0x000F000Fu)
                  | ((a.y >>  7) & 0x00F000F0u)
                  | ((b   >>  3) & 0x07000700u)
                  | ((b   <<  1) & 0x80008000u);
    // No carry crosses the 16-bit half boundary because o + b_n <= 15 + 240 = 255:
    uint4 v = uint4((a.x & 0x87FF87FFu) + bb,
                    (a.y & 0x87FF87FFu) + bb,
                    (b   & 0x87FF87FFu) + bb,
                    q3 + bb);
    if (ns != 0u) {
        for (uint e = 0u; e < ns; ++e) {
            const uint ent = side[e];
            const uint col = ent >> 16;
            if ((col >> 3) == c) {
                const uint j = (col >> 1) & 3u, sh = (col & 1u) * 16u;
                v[j] = (v[j] & ~(0xFFFFu << sh)) | ((ent & 0xFFFFu) << sh);
            }
        }
    }
    return v;
}
```
- **Bitwise twin rule:** Feeding `p12_load_chunk` into the exact `dot8` FMA chain and `SG=8` (256-lane) reduction tree of the BF16 GEMV produces **0-bit difference** against BF16 for EVERY BF16 pattern (including `±0`, subnormals, `Inf`, `NaN`).
- **Verify range:** Keep P12 GEMV active up to **`R = 8`** (fixing `intarsiaml`'s `DENSE_ROWS_MAX = 4` cliff by holding `P=2, RB=4..8` register tiles so `R = 5..8` verify doesn't jump back to BF16).

### 2.2 Per-Row FP8 E4M3FN Projections (Tier 2a / Tier 2b Sensitive Tensors)

**Why per-row, NEVER shared-pack:** Stacking `[q | r | gate | sink]` under one tensor-wide scale crushed `attn_sink_proj` (24 rows) and `wr_du` (384 rows) in `intarsiaml`. Every row `n` gets its own FP32 scale `s[n] = max_k |W[n, k]| / 448.0f` (`s[n] = 1.0f` if row is all zeros).
- **Storage:** `codes [N, K]` `uint8` (`FP8 E4M3FN`), `row_scales [N]` `float` (pre-multiplied by `256.0f` at load: `s_folded[n] = s[n] * 256.0f`).
- **Decode & GEMV (`R = 1..16`):** Unpack 4 E4M3 bytes per `uint` via `mx_e4m3_x2` (`value * 2^-8`), accumulate `fma(c, x, acc)` in FP32, reduce in fixed order, multiply once by `s_folded[n]`, round to `rA` (or keep FP32 for `unembed` / `router`).
- **Prefill (`T > 16`):** Decode `E4M3 × s_folded[n]` to `bfloat` in threadgroup memory → `matmul2d<bfloat, bfloat, float>` (or `half × fp8_e4m3` NAX when input range permits).

### 2.3 Rigorous Exact FP8 `HeadScreen` (Bit-Exact Greedy `T = 1` Unembed)

Applies to **greedy `T = 1` decode ONLY** (saves `~450 MB/tok` with 100% mathematical proof of bitwise identical argmax, including ties!). Disabled on `T > 0` sampled decode and on `R ≥ 2` verify (where full P12/BF16 head is <1.2 ms).

**Offline / Load-Time Precomputation (`V = 200058`, `D = 2304`, FP64):**
1. Build FP8 screen matrix `Q [V, D]` (`E4M3FN`) with tensor scale `s = max|W| / 448.0f` (or per-row scale `s_n`; formula generalizes directly with `s -> s_n`).
2. Assert `||W_n||_2 < 2^20` and `||s Q_n||_2 < 2^20` for every row `n` (else refuse screen).
3. Assert `hn_margin_covers(D)`: `(1 + 2^-11) * sqrt(1 - g_D) * (1 - u) >= 1` (`u = 2^-24`, `g_D = D*u/(1 - D*u)`; holds for `D <= 16,000`, easily holds for `D = 2304`).
4. Compute exact per-row error bound `beta[n]` (`float [V]`) in FP64:
   ```
   u = 2^-24;   g = (D + 2) * u / (1 - (D + 2) * u)
   e_n = ||W_n - s * Q_n||_2   (f64)
   b   = (e_n + g * (||W_n||_2 + ||s * Q_n||_2)) * (1.0 + 2^-20)
   beta[n] = round_up_to_f32(b)     // if (float(b) as f64) < b: bits += 1
   ```

**3-Stage Device Pipeline (Bit-Exact to `screen.rs:14-31`):**
1. **Screen GEMV:** `a[n] = MatmulFp8(h, Q_n) * s` (`float [V]`, any valid FP32 summation tree of exact products).
2. **`HeadScreen` (`a [V]`, `h [D]`, `beta [V]` → `cand [C_cap=64]`, `cnt [1]`):**
   ```cpp
   // Exact norm bound hn >= ||h||_2 (including FTZ devices):
   // 32 lane partials p[l] = sum_{k = l, l+32, ...} fma(h[k], h[k], p[l]);
   // xor-reduce p[l] += p[l^16], ^8, ^4, ^2, ^1 -> ss = p[0];
   float hn = fma(precise::sqrt(ss), 1.0f + 1.0f / 2048.0f, 8.881784197001252e-16f); // 1+2^-11, 2^-50
   // Constants: WIDEN = 2^-20, T_ABS = 2^-96, M_MAX = 2^90 (~1.23794e27f)
   // Pass 1 (max lower bound L, finite & overflow check):
   //   If !isfinite(hn) || !isfinite(a[n]) || !(fma(hn, beta[n], fabs(a[n])) <= M_MAX) -> fallback:
   //       cnt = INT32_MAX; cand[0..C_cap-1] = -1; return;
   //   m_n  = fma(hn, beta[n], fabs(a[n]));
   //   lo_n = fma(-WIDEN, m_n, fma(-hn, beta[n], a[n])) - T_ABS;
   //   L = max_n lo_n;   if (!isfinite(L)) -> fallback (cnt = INT32_MAX).
   // Pass 2 (collect candidates in ASCENDING n order):
   //   hi_n = fma(+WIDEN, m_n, fma(+hn, beta[n], a[n])) + T_ABS;
   //   if (hi_n >= L) { if (c < C_cap) cand[c] = n; c++; }
   //   Fill cand[min(c, C_cap) .. C_cap-1] = -1;  cnt = min(c, INT32_MAX - 1);
   ```
3. **`LogitsGather` + `ScreenArgmax`:**
   - If `1 <= cnt <= C_cap`: launch the **exact same 1-row P12/BF16 head kernel** indexed by `cand[0..cnt-1]` writing `y[0..cnt-1]`; `ScreenArgmax` returns `cand[j*]` where `j*` is the lowest index achieving strict `>` maximum of `y[0..cnt-1]` (`+0 == -0`, NaN never wins).
   - Otherwise (`cnt == 0`, `cnt > C_cap`, or `cnt == INT32_MAX`): run full-vocab P12/BF16 head over `0..V-1` and standard `Argmax`. **Zero host round-trips!**

---

## 3. AttnRes Depth Mix, Loop Controllers & Causal Short Convolutions

### 3.1 `AttnResMix` (Depth Softmax over Stored Blocks)

**Inputs:** `src [N, T, D]` (`A`, `N ∈ 0..4`), `last [T, D]` (`A`), optional `addend [T, D]` (`A` or absent), `queries [Q, D]` (F32, **pre-scaled by `D^-0.5` at load**), optional `norm_w [Q, D]` (BF16 or absent).
**Output:** `out [Q, T, D]` (`A` if `norm_w` present, else **F32**).
**Exact Math (per row `t`, query `q ∈ 0..Q-1`):**
```cpp
// Sources: x_n = float(src[n, t, :]) for n < N;   x_N = float(last[t, :]) + float(addend[t, :]) (unrounded f32!)
// For each source n = 0..N:
float w_n = precise::rsqrt(mean_c(x_n[c] * x_n[c]) + 1e-6f);      // SRC_EPS = 1e-6f
float l[q][n] = dot_c(queries[q, c], x_n[c]) * w_n;               // f32 dot
// Softmax over n = 0..N:
float m_q = max_n l[q][n];
float e[n] = precise::exp(l[q][n] - m_q);
float p[q][n] = e[n] / sum_n(e[n]);
// Normalized value mix (attn_res_normalize_values = true):
float mix[q][c] = sum_{n=0..N} (p[q][n] * w_n) * x_n[c];          // f32
// Optional trailing RMSNorm:
out[q, t, c] = has_norm ? rA(mix[q][c] * precise::rsqrt(mean_c(mix[q][c]^2) + rms_norm_eps) * float(norm_w[q, c]))
                        : mix[q][c];                              // stays f32 when feeding LoopBlend!
```
- **Query mapping:** `attn_queries.{L-1}` (`Q=1` SWA, `Q=3` full `{5,11,17,23}`); `mlp_queries.{L}` (`Q=1`); `output_query` (`Q=1`). Layer `0` attention skips `AttnResMix` and norms `x0` directly.
- **Optimization:** Stored `blocks` are only read via `w_n * x_n`; `last` (`partial`) MUST remain unnormalized because it carries the block residual.

### 3.2 Loop Restart (`L = 6`), Pass-Level Message Batch & Rank-64 `LoopBlend`

- **At `(L=6, p=0)` (v06):** Save `prelude = (blocks, partial)` (`blocks = [x0]`, `partial = P(0..5)`).
- **At `(L=6, p ∈ {1, 2})` (v18, v30):**
  - `bank[0] = blocks[len(prelude.blocks) + 1]` (`= P(6..11)` of pass `p-1`), `bank[1] = partial` (`= P(12..17)` of pass `p-1`).
  - Restore `blocks, partial = prelude`.
  - **Pass-level message pre-compute (1 launch for all 12 core layers!):** Run ONE `AttnResMix` with `src = bank[0]`, `last = bank[1]`, `queries = MQ_all [48, D]` (F32, pre-scaled by `D^-0.5`), `norm_w = None` → `msgs_pass [48, T, D]` F32. Layer `L ∈ 6..17` reads slice `msgs[(L-6)*4 + 0..3]` in order **`(attn/q, k, v, mlp)`**.
- **`LoopBlend` (24 visits: `L ∈ 6..17`, `p ∈ {1, 2}`):**
  **Inputs:** `dest [Sd, T, D]` (F32; `Sd = 1` broadcasts to `S = 3` on SWA attn, else `Sd = S`), `msg [S, T, D]` (F32), `down [S, 64, 4608]` (BF16/P12), `gain [S, 2304, 64]` (BF16/P12), `forget [S, 2304, 64]` (BF16/P12), `norm_w [S, 2304]` (BF16; on SWA `attn_norm` repeats `3×`).
  **Exact Math (per stream `s ∈ 0..S-1`, row `t`):**
  ```cpp
  // 1. Pair RMSNorm (SRC_EPS = 1e-6f, NO gamma, rounded to BF16 before down proj!):
  float wd = precise::rsqrt(mean_c(dest[c]^2) + 1e-6f);
  float wm = precise::rsqrt(mean_c(msg[c]^2)  + 1e-6f);
  bfloat pair[0..2303]    = bfloat(dest[c] * wd);                 // DEST HALF FIRST!
  bfloat pair[2304..4607] = bfloat(msg[c]  * wm);                 // MSG HALF SECOND!
  // 2. Rank-64 bottleneck (rounded to BF16!):
  bfloat h[g] = bfloat(dot_{j=0..4607}(float(pair[j]), float(down[s, g, j])));   // g = 0..63
  // 3. Gain & forget (FP32 out, unfused FP32 blend):
  float gn[c] = dot_{g=0..63}(float(h[g]), float(gain[s, c, g]));
  float fg[c] = dot_{g=0..63}(float(h[g]), float(forget[s, c, g]));
  float y[c]  = (1.0f - precise::tanh(fg[c])) * dest[c] + precise::tanh(gn[c]) * msg[c];
  // 4. Trailing sublayer RMSNorm (rms_norm_eps):
  out[s, t, c] = rA(y[c] * precise::rsqrt(mean_c(y[c]^2) + rms_norm_eps) * float(norm_w[s, c]));
  ```

### 3.3 Causal Short Convolutions (`K = 4`) & Ring State Safety

- **Ring layout:** `[Rr, C]` in activation dtype `A` (BF16), with `Rr = (K - 1) + margin = 3 + 16 = 19` rows (supports up to 16-token speculative rollback with zero copies!). Position `p` lives at row `p % Rr`.
- **Slot-dtype boundary rule (critical for G0):** Input `x` is ALREADY rounded to BF16 (`A`). For causal lookup `x_at(q, c)` at position `q = pos[t] - lag`:
  - If `q < 0`: return `0.0f` (regardless of ring contents!).
  - If `q >= pos0`: return `float(x[q - pos0, c])` (in-call row).
  - If `0 <= q < pos0`: return `float(ring[q % Rr, c])` (pre-call ring state).
- **Static conv (`attn_sconv`, `mlp_sconv` on all 24 layers; `k_sconv`, `v_sconv` on 20 SWA layers):**
  - Offline packer flips checkpoint `[C, 1, 4]` (where tap 3 = current) to **lag-major `[4, C]`** (`taps[0, c] = current`, `taps[3, c] = pos-3`).
  - Formula (`scale = 5^-0.5 = 0.4472135955f`):
    $$y[t, c] = r_A\!\left(\left(x_{\text{at}}(p, c) + \sum_{l=0}^{3} \mathrm{taps}[l, c] \cdot x_{\text{at}}(p - l, c)\right) \cdot \frac{1}{\sqrt{5}}\right)$$
- **Dynamic K/V conv (`k_sconv`, `v_sconv` on full layers `{5, 11, 17, 23}`):**
  - Checkpoint `static_w [4, 1024]` is ALREADY lag-major (`lag 0 = current`).
  - Dynamic taps `dyn [T, 8, 4]` (`[head][lag]`) come from `x_k @ k_sconv.weight_proj^T` (`x_v` for V) inside `InkInProj` (BF16).
  - Formula (`scale = 9^-0.5 = 1.0f / 3.0f`, `h = c / 128`):
    $$y[t, c] = r_A\!\left(\left(x_{\text{at}}(p, c) + \sum_{l=0}^{3} (\mathrm{static\_w}[l, c] + \mathrm{dyn}[t, h, l]) \cdot x_{\text{at}}(p - l, c)\right) \cdot \frac{1}{3}\right)$$
- **Ring write hazard rule:**
  - If `T <= Rr - (K - 1)` (i.e., `T <= 16` for `Rr = 19`, ALWAYS true for decode & verify): written rows and read rows are strictly disjoint → write `ring[p % Rr, c] = x[t, c]` directly inside the kernel!
  - If `T > Rr - (K - 1)` (prefill chunks): NEVER overwrite the ring during conv reads; launch a separate `ink_ring_write` epilogue writing only positions `max(pos0, pos0 + T - Rr) .. pos0 + T`.
- **Exact block residual update order inside fused `ConvMix`:**
  - `first = (L % 6 == 0)`:
    - After attention: `mlp_mix = AttnResMix(blocks + [partial], last=attn_out, addend=None, mlp_q[L])`.
    - After MoE: `blocks.push(partial)`; `partial_new = rA(float(attn_out) + float(mc))`.
  - Non-first (`L % 6 != 0`):
    - After attention: `mlp_mix = AttnResMix(blocks, last=partial, addend=attn_out, mlp_q[L])` (passes unrounded `float(partial) + float(attn_out)`).
    - After MoE: `partial_new = rA((float(partial) + float(attn_out)) + float(mc))` (exact left-to-right parenthesization!).

### 3.4 4-Launch Macro-Fused Visit Architecture (`545 -> ~196` Dispatches/Step)

To eliminate `intarsiaml`'s `2.12 ms` controller excess (246 tiny dispatches) and `0.43 ms` standalone router excess (49 dispatches) without building a bandwidth-starved single-TG megakernel (`~64 GB/s` cap on M5 Max), fuse every small controller/norm/sconv/router op into its adjacent GEMV/GEMM inside a **single `MTL4ComputeCommandEncoder`**:

| Visit Launch | Kernel | Fused Operations & Exact Dataflow |
|---|---|---|
| **Launch 1** | `ink_visit_prep_inproj` | **Stage A (TG SRAM):** `AttnRes` depth softmax + (if `p ∈ {1,2}`) `LoopBlend` rank-64 `gain`/`forget` + `attn_norm` (or `q/k/v_input_norm`) + optional Tier-2b `GroupSums XS[D/16]` + DSpark tap export (`v ∈ {5, 23, 41}`) → `threadgroup bfloat x_norm[S][2304]`. *(For `R > 4` where TG SRAM overflows, keep standalone `ConvMix` + `InkInProj` fallback.)*<br>**Stage B (`InkInProj` + KV prologue):** Stacked `[q(3072) \| r(384) \| gate(3072) \| sink(24) \| k(1024) \| v(1024) \| (k_taps 32) \| (v_taps 32)]` (`8600` local / `8664` global; `S=1` non-looped SWA, `S=3` full & looped) in `P12` / `FP8` / `NVFP4`, optionally fusing `k/v_sconv` + Q/K/R L2-clip + gamma-free V RMS + in-place K/V ring/open-slot write. *(Warning: `oQ4e` local `in_proj` uses `q\|k\|v\|r\|gate\|sink` — unpacker must map to `q\|r\|gate\|sink\|k\|v`!)* |
| **Launch 2** | `ink_attn_gqa_splitk` | Multi-row KV-sharing GQA (`G=3 × R=1..16` queries per KV head) + fused `Q_rel = r @ W_rel^T` + sinks + `log_tau` + sigmoid output gate (+ fast split-K combine when `S > 2048`). See §4.2. |
| **Launch 3** | `ink_wo_postnorm_route` | `wo_ud @ o'` + `attn_sconv` (`K=4`, FP32 sum + `5^-0.5` → BF16 `attn_out`). An atomic last-TG finisher (`TensorFold` pattern) computes MLP `AttnRes` + (if `p > 0`) `LoopBlend_mlp` + `mlp_norm` + FP32 `InkRoute` top-8 (`×8.0`) + unique expert union `U_real(R)` + writes `MTLDispatchThreadgroupsIndirectArguments` `{U, N_tiles, 1}` into the static arena. |
| **Launch 4** | `ink_moe_w13_situ` + `ink_moe_w2_tail` | Indirect-dispatched over ONLY `U_real(R)` experts (`dispatchThreadgroupsWithIndirectBuffer`): `4a` pre-deinterleaved `w13` + in-register SiTU (`γ` before `w2`); `4b` (`TAIL=1`) `w2` + strict `k=0..7` combine + FP32 `mlp_sconv` + exact block-residual update. |

- **Pass-level message optimization:** At loop restarts (`v18`, `v30`), compute all 48 cross-pass message vectors for the upcoming 12-layer pass in ONE `AttnResMix` call (`bank[0], bank[1], MQ_all[48, D]`), removing 22 launches/token.

---

## 4. Attention Decode, NAX Flash Prefill & WHT-128 KV Quantization

Dimensions: `H = 24`, `Hk = 8`, `G = 3` (Q head `h` → KV head `h / 3`), `Dh = 128`, `d_rel = 16`, `E_rel = 1024`, `window = 1024`, `scale = 1 / sqrt(128) = 0.0883883476f`.

### 4.1 `InkKvPrologue` (Exact Rounding & Post-Processing Chain)

Inputs from `InkInProj`: `pq [T, 6552]` (`[q|r|gate|sink]`), `pk [T, 1024|1056]`, `pv [T, 1024|1056]`, static/dynamic conv taps, `q_scale [24, 128]`, `r_scale [24, 16]`, `rel_proj [16, 1024]` (pre-transposed to `[1024, 16]` for coalesced decode if beneficial).
Exact sequence per row `t` at absolute position `p`:
1. `kc = conv_k(pk)` (static on SWA, dynamic on full) → round `kc = rA(kc)` (`[8, 128]`).
2. `vc = conv_v(pv)` → round `vc = rA(vc)` (`[8, 128]`).
3. **K L2 clip (NO learned scale, `θ_qk = 22.627416997969522f`):**
   `k_norm = precise::sqrt(sum_{d=0..127} float(kc[d])^2)`; `k = rA(float(kc) * min(θ_qk / (k_norm + 1e-6f), 1.0f))`.
4. **V unit RMSNorm (NO gamma, `rms_norm_eps = 1e-6f`):**
   `v = rA(float(vc) * precise::rsqrt(mean_{d=0..127}(float(vc[d])^2) + 1e-6f))`.
5. **Q scale + L2 clip:**
   `qs = float(q_raw) * float(q_scale[h])`; `q = rA(qs * min(θ_qk / (precise::sqrt(sum qs^2) + 1e-6f), 1.0f))`.
6. **R scale + L2 clip (`θ_rel = 8.0f`):**
   `rs = float(r_raw) * float(r_scale[h])`; `r = rA(rs * min(8.0f / (precise::sqrt(sum rs^2) + 1e-6f), 1.0f))`.
7. **Log-position scaling `τ(pos)` (FULL layers `{5, 11, 17, 23}` ONLY; NEVER applied to `k`!):**
   ```cpp
   if (!is_local && tau_floor > 0) { // tau_floor = 8192, tau_alpha = 0.1f
       float ratio = float(p + 1) / float(tau_floor);
       if (ratio > 1.0f) {
           float tau = 1.0f + tau_alpha * precise::log(ratio);
           q = rA(float(q) * tau);   // rounded AFTER clip, then rounded AFTER *tau!
           r = rA(float(r) * tau);
       }
   }
   ```
8. **Relative bias projection:**
   - **Decode (`T <= 16`):** Compute `rel[t, h, d] = rA(dot_{j=0..15}(float(r[t, h, j]), float(rel_proj[j, d])))` (`d = 0..1023`), OR inside fused `InkAttnDecode` with `BIAS_PRE` (load `rel_proj` collaboratively across threadgroup, one distance per thread, zero global `rel` write!).
   - **Prefill (`T > 16`, `rel_mode = 1`):** Do **NOT** materialize `[T, 24, 1024]` (`4.72 GB` wasted across 48 visits at `T=2048`!). Keep `r [T, 24, 16]` and compute `r_tile @ rel_proj[:, d_min..d_max]` **on-the-fly** inside the NAX FlashAttention QK tile!

### 4.2 `RelSinkAttn` & Fused `InkAttnDecode` (Log2-Domain Online Softmax + Sinks)

- **Visibility mask (query pos `p`, key pos `j`):**
  - Causal: `0 <= d` where `d = p - j`.
  - SWA visits (40): `d < 1024` (1023 prior + self).
  - Full visits (8): all `j ∈ [0, p]`; relative bias = `rel[t, h, d]` for `d < 1024`, **`0.0f` for `d >= 1024`**.
- **Log2-domain fused math (`LOG2E = 1.4426950408889634f`):**
  - Pre-scale `q_s = float(q) * (0.0883883476f * LOG2E)`, `rel_s = float(rel) * LOG2E`, `sink_s = float(sink[t, h]) * LOG2E`.
  - Score `s_j = dot(q_s, k_j) + (d < 1024 ? rel_s[d] : 0.0f)` (`rel` is NOT scaled by `1/√128`!).
  - **Sink integration (exact):** Initialize online softmax state `(m = sink_s, l = 1.0f, acc = 0.0f)` OR run standard online softmax `(m_kv, l_kv, acc_kv)` and finalize once:
    ```cpp
    float m_tot = max(m_kv, sink_s);
    float s_kv  = exp2(m_kv   - m_tot);
    float s_snk = exp2(sink_s - m_tot);
    float o[d]  = (acc_kv * s_kv) / (l_kv * s_kv + s_snk);
    ```
    *(For vLLM-exact BF16 P parity: optionally round `exp2(s_j - m)` to `bfloat` before `P·V` while keeping `l` FP32 — difference vs FP32 P is `<1e-3` KL21.)*
  - **Output gate epilogue (fused into attention write):**
    `out[t, h*128 + d] = rA(o[d] * (1.0f / (1.0f + precise::exp(-float(gate[t, h*128 + d])))))`.
- **Multi-Row / Tree KV-Sharing Decode & Verify (`ink_attn_gqa_splitk`, `R = 1..16`, `CONV_PRE` + `BIAS_PRE`):**
  - **Breaking `intarsiaml`'s `R×` KV re-read wall & MLX's `!has_sinks` split-KV bug:** Stack all `3 * R` query vectors (`G = 3` GQA heads × `R = 1..16` verify/batch lanes = `3..48` queries) per KV head `hk ∈ 0..7`. Stream each `[bk = 32, Dh = 128]` KV tile **ONCE** per KV head across all `3 * R` queries simultaneously! At `R >= 6` (`3*R >= 18`), `3 * R` packs directly into a `BM = 32/64` NAX `matmul2d` tile (`10–22×` faster verify attention at 16K!).
  - **In-register chain/tree mask & distances:** Pass `constant uint32_t ancestor_mask[16]` (`64 B`, bit `j` set iff verify lane `j` is a causal ancestor of lane `r` — supports both linear chains and shallow Fork-1 trees!) plus `constant uint32_t pos_lane[16]` for exact `d = pos_lane[r] - key_pos` and `log_tau`.
  - **Fused prologue (`CONV_PRE` + `BIAS_PRE`):** Issue own-key K/V conv loads BEFORE the Q/R prologue to hide DRAM latency; pre-compute `Q_rel[3*R, 1024] = r @ W_rel_T` collaboratively across threadgroup (one distance/thread, zero global `rel` write).
  - **Strict rows-exact mode (G0/debug):** Split count `S` and assignment `key j -> (split, sg, slot, step)` depend ONLY on `(row_pos p, window)`, never on `T` or `pos0`. Combine stage merges `(m, l, acc)` in strictly ascending split index `0..S-1`, then applies sink and gate once.
  - **KV cache write & `commitOpen` hazard rule:** SWA ring has `Cr = 1024 + 16 = 1040` rows (`row = j % Cr`). Decode/verify (`T <= 17`) write new K/V directly into open ring slots `(cursor + r) % Cr` (without advancing `committed_len` until verify commit!); prefill (`T > 17`) reads `[ring tail || chunk]` in-place and writes only the last `min(T, Cr)` rows in a deferred `ink_kv_write` launch.

### 4.3 `--int8-qk` NAX Prefill Attention (Opt-In Lossy, `+14%` Long Prefill)

Opt-in fast path for long-context (`≥4K–128K`) prefill on the `8` full-attention visits (harvested from `MLX-Serve` `contract.zig:2682`, adapted with **mandatory Inkling-2 sink compensation**):
1. **Per-head channel smoothing of keys:** Compute $\mu_K[h_k, d] = \operatorname{mean}_{j} K[h_k, j, d]$ (FP32) over the active key cache/chunk, and smooth $\tilde{K}[h_k, j, d] = K[h_k, j, d] - \mu_K[h_k, d]$.
2. **MANDATORY Inkling-2 Sink Compensation (critical correctness rule!):**
   In plain attention without sinks, shifting all keys by $-\mu_K$ adds the constant $-q \cdot \mu_K / \sqrt{128}$ to every logit, which cancels inside softmax. **With Inkling-2's per-query sink `sink[t, h]`, that shift does NOT cancel against the sink!** Therefore, EVERY query head MUST compute:
   $$\mathrm{sink}_{\text{eff}}[t, h] = \mathrm{sink}[t, h] - \frac{q[t, h] \cdot \mu_K[\lfloor h/3 \rfloor]}{\sqrt{128}}$$
   *(Skipping this compensation corrupts the sink denominator mass across all 48 visits!)*
3. **Per-tile symmetric INT8 quantization (`bq = 64` for `Q`, `bk = 32` for $\tilde{K}$):**
   - `s_q = max(max|Q_tile| / 127.0f, 1e-6f)`, `q_i8 = int8_t(clamp(rint(Q / s_q), -127.0f, 127.0f))`.
   - `s_k = max(max|K_tilde_tile| / 127.0f, 1e-6f)`, `k_i8 = int8_t(clamp(rint(K_tilde / s_k), -127.0f, 127.0f))`.
4. **Hardware NAX `int8 × int8 -> int32` QK + BF16 PV:**
   - Compute `S_i32 = matmul2d<int8_t, int8_t, int32_t>(q_i8, k_i8^T)` on NAX.
   - Rescale in FP32 `cooperative_tensor`: `S[r, c] = float(S_i32[r, c]) * (s_q * s_k * 0.0883883476f) + (d < 1024 ? rel_on_the_fly(r, d) : 0.0f)`.
   - Online softmax uses `sink_eff[t, h]`; **`P` and `V` remain BF16** (`matmul2d<bfloat, bfloat, float>`). Must pass G3 (`KL21 <= 1.4e-2` at 4K) to stay enabled.

### 4.4 Asymmetric WHT-128 KV Quantization (`K-Q8` + `V-Q8/Q4` + `[0..4)` BF16 Sink Protection)

Opt-in for long context (`≥16K`) and high concurrency (`B ≥ 8`), cutting 128K KV reads `4.46 -> 1.88 GB/tok` (see #12 §4.2).

**1. Fast In-Register Walsh-Hadamard Transform `WHT-128` (Normalized Orthogonal):**
Because `H_128^T H_128 = I_128`, `(H_128 q) · (H_128 k) = q · k` identically, and `rel_bias` is completely independent of `K`!
- Mapping: 1 simdgroup (32 lanes) owns 1 head (`Dh = 128` → 4 elements `v[0..3]` per lane: `d = lane*4 + 0..3`).
- **Stage 1–2 (local 4-element WHT-4, zero shuffles):**
  ```cpp
  float a0 = v[0]+v[1], a1 = v[0]-v[1], a2 = v[2]+v[3], a3 = v[2]-v[3];
  v[0] = a0+a2; v[1] = a1+a3; v[2] = a0-a2; v[3] = a1-a3;
  ```
- **Stages 3–7 (5 SIMD xor-butterfly steps across 32 lanes: `off ∈ {1, 2, 4, 8, 16}`):**
  ```cpp
  for (uint off = 1u; off <= 16u; off <<= 1) {
      for (int i = 0; i < 4; ++i) {
          float peer = simd_shuffle_xor(v[i], off);
          v[i] = (lane & off) ? (peer - v[i]) : (v[i] + peer);
      }
  }
  ```
- **Final normalization:** Multiply all 4 elements by `1.0f / sqrt(128.0f) = 0.08838834764831845f` (for `K` at write; for `Q` at decode, fold `1/sqrt(128)` into `scale * LOG2E` → `q_scale = (1/128) * LOG2E`! Saves 1 multiply and prevents double scaling!).
- **Zero inner-loop overhead:** `WHT-128` runs ONCE on `K` when appending to cache, and ONCE on `Q` per decode step before scanning `0..ctx` keys. Never transform `V` (already unit-RMS!).

**2. Block Quantization & Anchor/Hot-Tail Slab Protection:**
- **Pinned BF16 zones (uncompressed):**
  - Initial prompt anchors: positions **`[0..4)`** stay in BF16 permanently.
  - Rolling hot tail: most recent **`W_hot = 64`** positions (`[N - 64 .. N)`) stay in a BF16 staging slab; once a 32-token page ages past `N - 64`, flush it into quantized paged slabs (`page_tokens = 256` on global visits).
- **Symmetric `Q8_0` (`block = 16` or `32` along `Dh = 128`, for rotated `K` and near-lossless `V`):**
  - Per block of `B ∈ {16, 32}`: `amax = max|v|`, `s = half(amax / 127.0f)`, `inv = (s > 0) ? 1.0f / float(s) : 0.0f`, `q[i] = int8_t(clamp(rint(v[i] * inv), -127.0f, 127.0f))`.
  - Storage: `int8 [B]` + `half scale` (`1.125 B/elem` for `b16`, `1.0625 B/elem` for `b32`).
- **Symmetric `Q4_0` (`block = 32` along `Dh = 128`, opt-in for unit-RMS `V` at ≥32K / high batch):**
  - Per block of `32`: `amax = max|v|`, `s = half(amax / 7.0f)`, `q[i] = int8_t(clamp(rint(v[i] * inv), -8.0f, 7.0f)) + 8` packed 2 nibbles/byte (`low nibble = even`), dequant `float(int(nib) - 8) * float(s)`. (`0.5625 B/elem`.)

---

## 5. DSpark MTP7 Drafter & Verification Contracts

### 5.1 Target Tap Export & Incremental Context KV Ingest

- **Target taps (`target_layer_ids = [5, 23, 41, 48]`):** Export BF16 `[T, 4, 2304]` out of target workspace:
  - `tap[0]` = `partial` entering v05 (`L5` p0); `tap[1]` = `partial` entering v23 (`L11` p1); `tap[2]` = `partial` entering v41 (`L17` p2); `tap[3]` = post-final-norm `h` (v48).
- **Incremental ingest (committed rows `0..=j` ONLY; never re-project old context!):**
  ```cpp
  // Load-time: alpha[4][4] = softmax(float(fuse_weight), dim=-1)   (FP32, NEVER pre-rounded to BF16!)
  // Per committed position p and draft layer i ∈ {0, 1, 2}:
  bfloat ctx_i[c] = bfloat(rms(sum_{t=0..3} alpha[i][t] * float(tap[p, t, c]), dflare_norm_i[c], 1e-6f));
  bfloat k_i[h,d] = bfloat(rope_neox(bfloat(rms_head(bfloat(k_proj_ctx_i(ctx_i)), k_norm_ctx_i, 1e-6f)), p));
  bfloat v_i[h,d] = bfloat(v_proj_ctx_i(ctx_i));                     // NO V norm
  // Store (k_i, v_i) at position p in draft KV cache i (BF16).
  // Markov head context (row 3 of alpha), stored in 64-row device ring at row (p % 64):
  bfloat f_rnn[c] = bfloat(rms(sum_{t=0..3} alpha[3][t] * float(tap[p, t, c]), markov_head.dflare_norm[c], 1e-6f));
  ```

### 5.2 NeoX RoPE (`θ = 1,000,000.0`, Full 128 Dims) & 3-Layer Block Pass

- **NeoX (half-split) RoPE at position `p`, `d ∈ 0..63` (FP32 trig):**
  $$\omega_d = 1000000^{-2d/128}, \quad \theta = p \cdot \omega_d, \quad \begin{pmatrix} y_d \\ y_{d+64} \end{pmatrix} = \begin{pmatrix} \cos\theta & -\sin\theta \\ \sin\theta & \cos\theta \end{pmatrix} \begin{pmatrix} x_d \\ x_{d+64} \end{pmatrix}$$
- **8-row draft block (`block_size = 8`, anchor `a` at position `P`):**
  - `x[0] = rA(rms(embed[a], embed_norm, 1e-6f))`; `x[1..7] = mask_embed [2304]`; positions `P .. P+7`.
  - For each layer `i ∈ {0, 1, 2}`:
    - `n = rA(rms(x, input_layernorm_i, 1e-6f))`.
    - `q = rope_neox(rA(rms_head(q_proj(n), q_norm_i)), pos)`; `k = rope_neox(rA(rms_head(k_proj(n), k_norm_i)), pos)`; `v = v_proj(n)`.
    - Temporarily append block `(k, v)` at cache positions `P..P+7` (overwritten by next committed ingest).
    - **Bidirectional block attention (`is_causal = false` inside `P..P+7`):**
      - **Layers `0` and `2` (`local_layer_ids`):** attend context `[max(0, P - 1024), P - 1]` ∪ `[P .. P+7]` (`≤ 1024 + 8` keys).
      - **Layer `1`:** attend **ALL context `[0, P - 1]`** ∪ `[P .. P+7]` (**unbounded!** Do NOT copy oMLX's window-1023 bug!).
      - Standard GQA 3:1 (`H=24, Hk=8, Dh=128`), `scale = 1/√128`, **no sinks, no rel-bias**.
    - `x = rA(x + o_proj(attn))`; `n2 = rA(rms(x, post_attention_layernorm_i, 1e-6f))`; `x = rA(x + down_proj(rA(silu(gate_proj(n2)) * up_proj(n2))))`.
  - Final norm: `h = rA(rms(x, norm.weight, 1e-6f))` (`[8, 2304]`; rows `1..7` generate proposals `d_1..d_7`).

### 5.3 Top-64 Folded Markov RNN Head & Sub-1ms Quantized Sidecar

- **Load-time fold (FP64/FP32 accumulate, stored BF16 `[200058, 256]` + `[200058]`):**
  `fold_w = bfloat(unembed[:200058] @ hidden_out.weight)`, `fold_b = bfloat(unembed[:200058] @ hidden_out.bias)`.
  Split `rnn_proj.weight [768, 5120]` into `W_sp = [:, 0:512]` (`[state(256) | markov_w1[prev](256)]`) and `W_hf = [:, 512:5120]` (`[h_i(2304) | f_rnn(2304)]`).
- **Exact recurrence (`i = 1..k`, `k <= 7`, `state_0 = 0`, `prev_0 = a`, `f = f_rnn[(P-1) % 64]`):**
  1. Batch precompute `ctx_i = rnn_bias + W_hf @ [h_i ; f]` (`f32 [7, 768]`) and `base_i = unembed_draft @ h_i` (`[7, 200058]`).
  2. **100% GPU-Resident 3-Kernel Markov Head (`markov_rnn` + Top-64 `markov_fold` + `markov_pick`):**
     Eliminates all 200K host logit downloads (`-717 MB/round` via Top-64 fold). For each step `i = 1..7`, extract top-64 indices `cand_64[i]` of `base_i` on device (`base_top64 [64]`), run `markov_rnn` + `markov_fold` + `markov_pick` directly on GPU, writing `{d_i, p1_i, cumprod_i}` into shared unified memory (zero CPU stall; optional early-exit when `cumprod_i < cut(r)`):
     ```cpp
     float raw[768] = ctx_i + W_sp @ [state ; markov_w1[prev]];    // FP32
     bfloat g[r]    = bfloat(1.0f / (1.0f + precise::exp(-float(bfloat(raw[r])))));
     bfloat c[r]    = bfloat(precise::tanh(float(bfloat(raw[256 + r]))));
     state[r]       = bfloat(float(bfloat(float(g[r]) * float(state[r])))
                           + float(bfloat(float(bfloat(1.0f - float(g[r]))) * float(c[r]))));
     bfloat lat[r]  = bfloat(precise::tanh(float(bfloat(raw[512 + r]))));
     // Gather ONLY 64 rows of fold_w (32.8 KB -> stays in L1!):
     for (int j = 0; j < 64; ++j) {
         int vid   = cand_64[i][j];
         float b_j = float(fold_b[vid]) + dot_{r=0..255}(float(fold_w[vid, r]), float(lat[r]));
         float z_j = float(bfloat(float(base_top64[j]) + float(bfloat(b_j))));
         logit_j   = float(bfloat(30.0f * precise::tanh(z_j / 30.0f)));
     }
     d_i = cand_64[i][argmax_j(logit_j)];  // ties -> lowest vid; compute p1_i = softmax(logit)[argmax]
     prev = d_i;
     ```
- **Quantized Sub-1ms Sidecar Rule:** Under exact verification, quantizing the **draft** layers (`Q4/NVFP4`, `154.5 MB`) + draft-only `lm_head` (`NVFP4`, `259.4 MB` → `413.9 MB` total, `0.67 ms` @ 614 GB/s) has **ZERO effect on target output distribution**. Gate requirement: quantized draft GEMVs must achieve `>= 500 GB/s` (`< 1.0 ms/round`) and keep position-1 greedy acceptance within `<= 1.5 pp` of BF16 DSpark.

### 5.4 Adaptive Draft Cutoff, Stage-0 Suffix Automaton, `commitOpen` & Exact Verification

1. **Stage-0 Suffix Automaton (`<5 µs` CPU):** Maintain suffix automaton over `[prompt || generated]`. If suffix of length `>= 3` (`min_match = 6` on high-entropy prose, `confident_match = 24`, 16-step cooldown after full reject) matches earlier context (longest match wins), propose `K_copy <= 12..16` tokens with `T_d = 0 ms`, bypassing DSpark completely.
2. **Stage-1 Adaptive DSpark Pruning (`RowCost` `cut(r)`):**
   - Online least-squares tracker fits marginal verify cost ratio $r = (\Delta T_v / \Delta K) / T_1$ from real GPU timings (`r ≈ 0.14` native/Tier 1, `r ≈ 0.24` Tier 2b).
   - Threshold: $\text{cut}(r) = \operatorname{clamp}(1.34\sqrt{r},\; 0.30,\; 0.80)$ (default static fallback: `0.50` for Tier 1, `0.60` for Tier 2b).
   - Keep largest `k ∈ [0, 7]` such that $\prod_{j=1}^k p_{1,j} \ge \text{cut}(r)$, **always truncating strictly before EOS (`200006`) or user stop tokens**. If `k == 0`, execute plain 1-row decode.
3. **Open-Verify Zero-Rollback Cursor (`commitOpen`, `MLX-Serve` Pattern):**
   - **Open phase (during verify of `R = k + 1` rows `[a, d_1..d_k]` at `P..P+k`):** Committed KV caches and conv rings `[0 .. P-1]` are read **read-only**. Candidate K/V states and `sconv` inputs write transiently into open slots `[P .. P+k]` inside the `m = 16` ring margin (and `spec_taps[R, 4, 2304]` in scratch) **without advancing `committed_len`**.
   - **Commit phase (after GPU acceptance of `a_cnt ∈ [0..k]` drafts + 1 bonus token):** Simply bump **`committed_len = P + a_cnt + 1`** and ingest taps `0..=a_cnt` into DSpark (`0.00 ms` rollback cost when `a_cnt = 0`, zero KV/ring copy!). For shallow Fork-1 trees, compact only the surviving branch's `a_cnt + 1` slots.
4. **Target Verify & Mandatory Softcap (`R = k + 1` rows `[a, d_1..d_k]` at `P..P+k`):**
   - **Greedy (`T = 0`):** `out_r = argmax(logits_r[:200058])` (softcap monotone → raw logits OK; ties → lowest id). Accept longest prefix `j` with `d_{r+1} == out_r`; emit `d_1..d_j, out_j`; commit KV/rings to `P + j + 1`; ingest taps `0..=j`. **Bitwise identical to `--spec off`!**
   - **Sampled (`T > 0`) — MANDATORY SOFTCAP BEFORE TEMPERATURE/TOP-P:**
     Apply `c(l_i) = 30.0f * precise::tanh(l_i / 30.0f)` to target verify rows `0..k` over `0..200057` BEFORE dividing by `T` or softmax!
     - **Mode A — `Philox4x32-10` Keyed Gumbel-Max (`SampledSpec::Match`, bit-identical seeded parity vs `--spec off`):**
       For row `r` at absolute position `pos = P + r` and token `i ∈ 0..200057`:
       ```cpp
       uint  x_i = philox4x32_10(counter={i, pos, 0, 0}, key={seed_lo, seed_hi})[0];
       float w_i = min((float(x_i) + 0.5f) * (1.0f / 4294967296.0f), 1.0f - 1.0f / 16777216.0f);
       float E_i = (w_i < 0.0625f)
                 ? w_i * (1.0f + w_i * (0.5f + w_i * (1.0f/3.0f + w_i * (0.25f + 0.2f * w_i))))
                 : -precise::log(1.0f - w_i);
       float g_i = -precise::log(E_i);
       int tok_r = argmax_i(c(logits[r, i]) * (1.0f / T) + logit_bias[i] + g_i); // ties -> lower i
       ```
       Accept `d_{r+1}` iff `tok_r == d_{r+1}`; on first mismatch emit `tok_r` and stop; if all accepted emit `tok_k`. Counter `(i, pos)` is independent of batch/verify row, guaranteeing exact seeded identity with plain decode!
     - **Mode B — Full Probabilistic Rejection Sampling (when sampling drafts from `markov_logits` with distribution `q_r`):**
       Draw keyed uniform `u_r ~ U(0, 1)` at position `P + r`; accept `d_{r+1}` iff `u_r < min(1.0f, p_r(d_{r+1}) / q_r(d_{r+1}))`; on first rejection resample from `norm(max(0.0f, p_r - q_r))`; if all accepted sample bonus from `p_k`. (Higher acceptance on high-entropy `T=1.0` chat.)

---

## 6. Exact Verification Protocol (G0 / G1 / G2 / G3)

All reference fixtures live read-only under `reference-impl/golden/`.

### 6.1 Gate G0: Per-Kernel Numerical & Rows-Exact Unit Tests

Pass criterion per output tensor: `rel_l2 <= tol.rel_l2` (`||a-b||_2 / ||b||_2`) AND `max_abs <= tol.max_abs * max(1.0, max|ref|)` against FP64 CPU reference, **PLUS** bitwise rows-exact check (`row r of R-row call == 1-row call`, `0` differing bits) for all `R ∈ {1, 2, 3, 4, 7, 8, 16}`:

| Kernel Family | Output Dtype | `tol.max_abs` | `tol.rel_l2` | Mandatory Edge-Case Unit Tests |
|---|---|---:|---:|---|
| `Embedding`, `Argmax`, `GumbelArgmax`, `HeadScreen`, `ScreenArgmax` | I32 / BF16 | **`0.0` (EXACT)** | **`0.0` (EXACT)** | Ties (`+0/-0`), NaN inputs, `m_n > 2^90` fallback, `cnt = 0 / C_cap / C_cap+1`, Philox cross-batch identity |
| **P12 Codec & P12 GEMVs (`in_proj`, `wo`, `unembed`, `ctrl`)** | BF16 / F32 | **`0.0` vs BF16 twin** | **`0.0` vs BF16 twin** | All 65,536 BF16 bit patterns, `±0`, subnormals, all-escape rows, K-tail escapes, `R=1..8`, unaligned `x` |
| **`InkRoute` / `MoeRoute`** | F32 weights, I32 ids | **`1e-3`** | **`2e-4`** | Exact tie-breaking (lower id), all-negative logits (`l < -90`), selection-only bias vs unbiased `γ` |
| **NVFP4 / MXFP8 SiTU Experts, `ink_moe_verify_union` & `TAIL=1`** | BF16 | **`1.5e-2`** | **`2e-3`** | `R=1..16` bitwise rows-exact across `w2_tail` vs `dn_union+gather_tail`; `TAIL=1` FP32 conv-before-round & `γ`-before-`w2` parity vs unfused; indirect grid `{U, N_tiles, 1}`; duplicate/pooled/invalid ids; `s=0/255` UE8M0; `0x7F` E4M3 NaN; exact `(amax*2688/den)/2688` ULP; W4A4 `fouroversix_mae` parity |
| **Dense BF16 / Per-Row FP8 GEMVs (`InkInProj`, `wo`, `unembed`)** | BF16 / F32 | `1.5e-2` (BF16) / **`1e-3`** (F32) | `6e-3` (BF16) / **`2e-4`** (F32) | `S=1` vs `S=3` input select, `Nq=6552` + `Nk/Nv=1024/1056`, independent `[q\|r\|gate\|sink]` row scales, zero-staging `half × fp8_e4m3` NAX parity vs BF16 |
| **`AttnResMix`, `LoopBlend`, `SconvRes`, `ConvMix`, 4-Launch Visit** | BF16 / F32 | `1.5e-2` (BF16) / **`1e-3`** (F32) | `6e-3` (BF16) / **`2e-4`** (F32) | `pos < K-1` zero padding, ring wraparound (`T <= 16` in-kernel vs `T > 16` deferred write), `first` vs non-first residual parenthesization, `Sd=1` broadcast, 4-launch fused visit == unfused op chain |
| **`ink_attn_gqa_splitk`, `RelSinkAttn`, NAX Prefill & `--int8-qk`** | BF16 | **`1.5e-2`** (`2.5e-2` int8-qk) | **`6e-3`** (`1.0e-2` int8-qk) | `G=3` GQA, KV-sharing `3*R` verify + `ancestor_mask[16]`, SWA ring wraparound past `1024`, full layer `d >= 1024` zero bias, `pos` straddling `8191→8192` (`τ`), extreme sink logits (`±30`), `--int8-qk` `sink_eff = sink - q·μ_K/√128` compensation, `rel_mode=1` bitwise vs materialized `rel`, split-KV rows-exact in strict mode |
| **WHT-128 & Asym KV (`K-Q8`, `V-Q8/Q4`) + `F_NOCACHE` I/O** | BF16 attn out | `1.5e-2` (Q8) | `6e-3` (Q8) | Orthogonality `||H(H(x)) - x|| < 1e-6`, `q·k == H(q)·H(k)`, `[0..4)` & `[N-64..N)` BF16 pinning, 32-tok page flush, 16 KiB-aligned `.dkv`/`.dring` `pread` roundtrip + `min_pass_rows >= 17` suffix backoff |
| **DSpark Block, GPU Markov Head & `commitOpen` Verify** | BF16 / F32 | `1.5e-2` (BF16) / `1e-3` (F32) | `6e-3` / `2e-4` | L0/L2 `1024+8` window vs L1 unbounded (`P > 1024`), incremental ctx KV vs full recompute, GPU `markov_rnn/fold/pick` Top-64 vs full-vocab top-1 (`≥99%`), `commitOpen` 0-accept rollback == unmodified state, `30*tanh(x/30)` softcap before `T>0` rejection |

### 6.2 Gates G1, G2 & G3: End-to-End Correctness Protocol

| Gate | Fixture (`reference-impl/golden/...`) | Protocol & Exact Pass Criteria |
|---|---|---|
| **G1(a) Tiny F32** | `inkling2-tiny/` (`D=64`, 8L/16v, `T=40`, exercises clips `37–62%`, window 8 < extent 12, `τ` past 4, 3 passes, NVFP4+MXFP8) | Free-running FP32 activations vs `ref_logits.safetensors:logits_f64`: **40/40 top-1 identical**, `max_abs <= 1e-2` (oracle: `9.2e-4`). |
| **G1(b) Tiny BF16 TF** | `inkling2-tiny/ref_dump_{f64,bf16_tf}.safetensors` + `inkling2-tiny-dspark/` | **Teacher-forced per visit** (feed `vNN.{partial_in, blocks, bank}` from `ref_dump_f64`): every dumped tensor `rel_err <= max(2.0 * oracle_tf_err, 1e-3)` (strict spec; `3.0×` hard ceiling if mixes are BF16-rounded). On routable rows (`route_margin > 5 * oracle_max_router_sel_err`): **100% identical top-4 expert sets**. Plus **prefill == chunked == decode bitwise** on rows-exact kernels, and DSpark tiny matches `tools/inkling2_dspark_ref.py`. |
| **G2 Oracle W4A16 (Primary Real-Model Gate)** | `oracle/inkling2-mini-oracle-w4a16-{short,long}-top20.safetensors` (`569` / `1,569` rows; `363` / `1,206` confident `p1-p2 >= 0.5`) | **Metric:** 21-way KL (`KL(p_ref \|\| p_test)` on `{20 ref ids, tail}`). **Pass (Tier 1 Lossless / Native):** mean KL21 **`<= 4.0e-3` (short)**, **`<= 6.0e-3` (long)**; confident misses **`<= 1` (short)**, **`<= 2` (long)**; raw top-1 `>= 97%`. *(Reference: `intarsiaml` Metal scores `2.38e-3` prefill / `2.59e-3` decode.)* |
| **G3 vLLM W4A4** | `inkling-2-mini-vllm-{,long-,4k-}top20.safetensors` (`569` / `1,569` / `13,096` rows; `367` / `1,211` / `8,229` confident) | **Pass (Tier 1 & Tier 2a/2b):** mean KL21 **`<= 1.05e-2` (short)**, **`<= 1.65e-2` (long)**, **`<= 1.40e-2` (4K)**; confident misses **`<= 1 / 2 / 9`**. **Always enforce both KL and confident-miss bounds explicitly** (`intarsia accuracy` defaults to a loose `3e-2` floor and does not fail on misses!). |
| **12K Capture Replay** | `inkling2-capture/` (`12,065` tokens, 48× `attn_vNN` + `moe_vNN`, exercises `τ` past `8192`) | Replay attention & MoE modules against captured vLLM inputs: **attention rel-err `<= 3.5e-3`** across all 48 visits (verifies `τ`, dynamic convs, and beyond-extent zero bias on real weights). |
| **Greedy & Sampled Spec Parity** | `inkling2-mini-vllm-greedy.json` (12 prompts, native Inkling chat tokens) + seeded `T=1.0` suite | **Greedy:** 100% bitwise token-ID match (`spec on == spec off`, `P12 == BF16`, `HeadScreen == full head`) over 256 tokens at 143 / 1K / 4K / 16K. **Sampled (`Match`):** 100% bitwise seeded match (`spec on == spec off`); **Sampled (`Reject`):** chi-square & mean log-prob parity over `N >= 1000` draws. **Tier 2b calibrated gate:** GSM8K `>= 0.96`, MMLU `>= 0.94` (no intelligence regression vs official `0.967 / 0.950`). |

*Critical caveat when interpreting G2/G3:* All "chat" prompts in the top-20 goldens are plain-text ChatML (`<|im_start|>`), not native Inkling turn tokens (mask hides 0 rows), and vLLM chunked vs single-chunk prefill shifts KL21 by `~1.1e-2`. Use **G0 + G1 + G2 + 12K capture** to catch implementation bugs; use **G3 + native `greedy.json` + GSM8K/MMLU** to qualify quantized Tier 2 modes.
