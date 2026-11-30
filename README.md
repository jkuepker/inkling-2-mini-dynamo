# Inkling-2-Mini Dynamo

<p align="center">
  <img src="docs/assets/dynamo-launch-card.jpg" alt="Inkling-2-Mini Dynamo — Ground-Up Metal 4 NAX Inference Engine on Apple M5 Max" width="100%" />
</p>

<p align="center">
  <strong>Ground-up pure C++20 / Objective-C++20 + Metal 4.0 NAX inference engine for <a href="https://huggingface.co/thinkingmachines/Inkling-2-Mini"><code>thinkingmachines/Inkling-2-Mini</code></a> on Apple Silicon.</strong>
</p>

Zero Python, zero MLX, and zero garbage collection in the serving hot path — engineered directly against Metal 4.0 (`MTL4ComputeCommandEncoder`, `MTL4ArgumentTable`, `mpp::tensor_ops` NAX), unified memory bandwidth, and NVMe SSD I/O on **Apple M5 Max (18-Core CPU / 40-Core GPU / 128 GB Unified Memory)**.

---

## Benchmarks (Apple M5 Max · 128 GB Unified Memory · macOS)

### Head-to-Head Engine Comparison (Nov 29, 2026 · Same Machine · 64K BF16 KV)

All five engines were benchmarked back-to-back on the **same Apple M5 Max (18-Core CPU / 40-Core GPU NAX / 128 GB Unified Memory)** with **64K BF16 KV cache** (`32 KiB/token`: `512 MiB` @ 16K, `2.0 GiB` @ 64K), 45-second idle thermal cooldowns, `macmon` clock telemetry, and identical streamed OpenAI HTTP workloads (`128..16K` nonce-prefixed cold prompts × 256 output tokens × 3 reps + warmup, `c=4` & `c=16` concurrent streams, plus pinned 25-problem `GSM8K` real-prompt decode & accuracy). Every engine ran its latest Nov 26–29 release and fastest supported native speculative decoder on `inkling2_loop`:

| Engine (Version · Weights · Spec) | Size | `GSM8K-25` Decode *(Score · TTFT)* | Sweep Decode `128 / 1K / 4K / 16K` *(Peak)* | Cold Prefill `1K / 4K / 16K` *(Marg)* | `c=4` / `c=16` Agg |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `llama.cpp b12849` *(IQ4_NL · plain)* | `17.6 GB` | `42.5 tok/s` *(`96%` · `3.07 s`)* | `48.1 / 46.8 / 43.1 / 39.0` *(`61.8`)* | `418 / 218 / 134` *(`464`)* | `19.7 / 34.9 tok/s` |
| `MTPLX v2.13.3` *(Opt Speed · DSpark)* | `17.2 GB` | `107.4 tok/s` *(`96%` · `0.43 s`)* | `78.8 / 81.1 / 88.0 / 74.9` *(`145.6`)* | `1,559 / 2,072 / 2,213` *(`2,329`)* | `66.3 / 68.3 tok/s` |
| `mlx-serve v26.11.4` *(oQ4e · DSpark)* | `16.9 GB` | `105.0 tok/s` *(`96%` · `0.45 s`)* | `98.1 / 81.2 / 60.8 / 48.4` *(`172.4`)* | `2,548 / 3,084 / 1,774` *(`4,265`)* | `82.5 / 121.4 tok/s` |
| `oMLX v0.8.4` *(oQ4e · DSpark)* | `16.9 GB` | `107.2 tok/s` *(`96%` · `0.37 s`)* | `97.4 / 77.8 / 91.3 / 77.0` *(`142.9`)* | `2,063 / 2,389 / 2,470` *(`3,068`)* | `77.5 / 131.9 tok/s` |
| **Dynamo `exl3`** *(2.49 bpw · QAT DFlash2 32K)* | **`9.69 GB`** | `109.2 tok/s` *(`96%` · `0.29 s`)* | `99.4 / 96.6 / 91.0 / 81.5` *(`177.2`)* | `2,290 / 2,146 / 1,929` *(`3,107`)* | `96.8 / 139.8 tok/s` |
| **Dynamo `p12`** *(100% Lossless · stock DFlash2)* | `19.4 GB` | `137.5 tok/s` *(`96%` · **`0.25 s`**)* | `97.1 / 101.9 / 97.4 / 87.0` *(`159.9`)* | `2,366 / 2,283 / 2,125` *(`3,071`)* | `115.3 / 171.9 tok/s` |
| **Dynamo `p12` `v0.2.0`** *(Lossless · QAT DF2 32K)*† | `19.4 GB` | `130.7 tok/s` *(`96%` · `0.28 s` · `3.96 tok/step`)* | `109.7 / 98.8 / 113.0 / 95.0` *(`175.4`)* | `2,113 / 2,039 / 2,064` *(`2,745`)*† | `111.6 / 171.0 tok/s` |
| **Dynamo `turbo-v4`** *(G3 · stock DFlash2)* | `17.7 GB` | **`144.0 tok/s`** *(`96%` · **`0.25 s`**)* | `117.3 / 109.6 / 100.0 / 89.0` *(`194.3`)* | `2,248 / 2,250 / 2,136` *(`2,781`)* | `118.2 / 175.5 tok/s` |
| **Dynamo `turbo-v4`** *(G3 · QAT DFlash2 32K, idle)* | `17.7 GB` | `136.9 tok/s` *(`96%` · `0.28 s` · `4.06 tok/step`)* | **`129.0 / 107.2 / 104.9 / 103.5`** *(**`201.3`**)* | `2,337` / **`2,687 / 2,453`** *(`3,068`)* | `124.2` / **`184.1 tok/s`** |
| **Dynamo `turbo-v4` `v0.2.0`** *(G3 · QAT DF2 · `ch=4096`)*† | `17.7 GB` | `136.9 tok/s` *(`96%` · `0.28 s` · `4.06 tok/step`)* | `121.7 / 113.9 / 101.8 / 103.0` *(`193.9`)* | **`2,549`** `/ 2,443 / 2,206` *(**`3,341`**)*† | **`125.7`** `/ 175.1 tok/s` |

- **Real-Prompt Decode (`GSM8K-25`, all `96.0%`):** Dynamo `turbo-v4` hits **`144.0 tok/s`** (**`+34%`** faster than the fastest MLX engine and **`3.4×`** faster than `llama.cpp`) with **`0.25 s`** TTFT (**32–44% lower latency**). Even **100% bit-exact lossless** Dynamo `p12` (`137.5 tok/s` stock / `130.7 tok/s` QAT DF2 at `3.96 tok/step`) outperforms every 4-bit quantized MLX engine by **`+28%`**, and the **`9.69 GB` EXL3 `2.49 bpw`** build (`109.2 tok/s`, `96.0%` GSM8K / `84.0%` IFEval / `87.5%` MMLU-80) beats every ~17 GB MLX engine at nearly half the memory footprint.
- **NVFP4 QAT `DFlash2` + `32K` Shortlist + SWA Prefill Skip:** Pairing `turbo-v4` with the ModelOpt NVFP4 QAT `DFlash2` checkpoint + `df2-vocab-32k.u32` shortlist (auto-loaded in `INT8` + lossless `75.5 MB` 32K FP8 head) and skipping DFlash2 tap ingest outside its 2048-token sliding window lifts sweep decode to **`129.0 tok/s`** at 128 (**`+10.0%`**, peak **`201.3 tok/s`**) and **`103.5 tok/s`** at 16K (**`+16.3%`**, **`+34%`** vs `oMLX`, **`2.14×`** vs `mlx-serve`), cold HTTP prefill to **`2,687 tok/s`** at 4K (**`+19.4%`**) and **`2,453 tok/s`** at 16K (**`+14.8%`**), and `c=16` concurrent throughput to **`184.1 tok/s`** (**`+40%`** vs `oMLX`, **`+52%`** vs `mlx-serve`, **`2.70×`** vs `MTPLX`, **`5.3×`** vs `llama.cpp`). On **100% lossless `p12`**, QAT `DFlash2` (`32K`) boosts sweep decode **`+12.9%`** at 128 (`97.1 → 109.7 tok/s`), **`+16.0%`** at 4K (`97.4 → 113.0 tok/s`, peak `175.4`), and **`+9.2%`** at 16K (`87.0 → 95.0 tok/s`).
- **† `v0.2.0` Metal 4 NAX Prefill Upgrades (`BN=128` MoE + `OP_FIRST` + SWA `s6` + `chunk=4096`):** Upgrading `nax_nv_moe_{gu,dn}_m64` to `BM=64, BN=128, BK=32, LD=32, OP_FIRST=true` (exact `16 KiB` `Bs` for 2 TGs/core, `uint4` 16B coalesced loads, register-fused SiTU) speeds up NVFP4 MoE NAX **`+19–28%`** (`35.5 → 45.3 TFLOP/s` gate/up, `41.8 → 45.7 TFLOP/s` down); `execution_simdgroup` `BM=64, BN=128` speeds up MXFP8 MoE **`+11.7%`**; single-pass Toeplitz SWA `s6` (`WCOLS=48`) + default `--prefill-chunk 4096` deliver **`+12.3%` burst (`2,296 → 2,577 tok/s`)** and **`+23.4%` sustained (`1,594 → 1,967 tok/s`)** in paired same-envelope 4K A/B testing, lifting `1K` cold prefill to **`2,549 tok/s`** (**`3,341 tok/s` marginal**) and `c=4` to **`125.7 tok/s`**. *(†The Nov 30 daytime `v0.2.0` `localeval` sweeps ran under `45–60%` background P-CPU load / `39–45 W` idle baseline, causing `macmon`-logged GPU clock clamping to `1,327–1,443 MHz` at `97.8 °C` on `turbo-v4` and `1,254–1,460 MHz` on `p12` during 4K/16K.)*
- **Warm NVMe SSD Prefix Cache:** Async writeback feeds Dynamo's **`12.8 GB/s` 16K NVMe SSD prefix cache** (`157–186 ms` warm TTFT from 0% RAM).

### Dynamo Weight Tiers, Speculative Modes & Quality Verification

All tiers maintain **60/60 bitwise exact parity** across plain, DSpark, DFlash2 chain, and DFlash2 tree decoding (`T=0`) and **zero-bias Plackett-Luce Mode B** rejection sampling (`T=1.0`, analytic bias `1.11e-16`):

| Dynamo Weight Tier | Size | Plain Decode | Real-Prompt `T=0` / `T=1.0` *(DFlash2)* | Accuracy (`GSM8K` / `IFEval` / `MMLU 8×10`) | Native `dynamo-bench` Prefill / `c=16` | Long Context (`32K` / `64K`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`p12`** *(100% bit-exact lossless)* | `19.4 GB` | `73.8 tok/s` | **`146.0`** / `109.9 tok/s` | `96.0%` / `88–92%` / `92.5%` | `2,934` / `245 tok/s` | `32K` BF16: `80.7`<br>`64K` WHT: **`54.0`** |
| **`fp8attn`** *(G2 KL21 `0.0040`)* | `19.1 GB` | `82.5 tok/s` | **`167.3 tok/s`** *(`252` burst)* | G2 `0/360` misses | `2,955` / `261 tok/s` | `32K` BF16: **`100.9`** |
| **`turbo-v4`** *(G3 KL21 `0.0073`)* | `17.7 GB` | `86.4 tok/s` | `151.7` / **`119.3 tok/s`** | `96.0%` / G3 `0/364` & `0/1206` misses | **`3,028`** / `261 tok/s` *(`269` dec)* | `32K` BF16: `81.4`<br>`64K` WHT: `41.7` |
| **`turbo-v5`** *(24/24 MoE NVFP4)* | `16.2 GB` | `86.4 tok/s` *(`10.33 ms`)* | `144.3–150` / `102.7 tok/s` | **`96.0%`** / **`92.0%`** / `88.8%` *(within 2·SE)* | `2,643` / **`266.1 tok/s`** | `16K` SSD reload: `157–186 ms` |
| **`exl3`** *(2.49 bpw EXL3 MoE + Block-FP8 dense)* | **`9.69 GB`** | **`87.7 tok/s`** *(plain)* | `109.2 tok/s` *(GSM8K · QAT DF2)* | **`96.0%`** / `84.0%` / `87.5%` | `2,476` *(4K plain)* / `152.8` *(HTTP `c=16`)* | `16K` BF16: `81.5` |

### Hardware Roofline Utilization (Apple M5 Max)

- **`HeadScreen` Unembed:** `564.2 GB/s` (**100%** of sustained M5 Max DRAM ceiling) — `0.80–0.83 ms` exact greedy argmax over 200,058 tokens.
- **Dense FP8 NAX Prefill:** `61.0 TFLOP/s` (**100%** of M5 Max NAX peak) via range-guarded native `half × fp8_e4m3`.
- **NVFP4 & MXFP8 MoE NAX Prefill:** `BM=64, BN=128, BK=32, LD=32, OP_FIRST` NVFP4 MoE (`16 KiB` `Bs` for 2 TGs/core, `uint4` 16B coalesced loads, register-fused SiTU: `45.3 / 45.7 TFLOP/s` sustained gate-up / down, up to `51.1 TFLOP/s` per tile) + `execution_simdgroup` `BM=64, BN=128` native `half × fp8_e4m3 + UE8M0` MXFP8 MoE + single-pass Toeplitz SWA `s6` (`--prefill-chunk 4096` default).
- **MoE Decode & Continuous Batching:** `470.6 GB/s` `R=1` (`3.91 ms`) and `504.6 GB/s` `B=16` (**93%** of DRAM ceiling).
- **16K Async NVMe SSD Prefix Cache:** **`12.8 GB/s`** BF16 / **`12.5 GB/s`** `WHT-128` L2 reload via `F_NOCACHE + F_RDAHEAD=0` (`157–186 ms` warm TTFT from 0% RAM, **`0.014–0.026%`** cold async write tax).
- **HTTP/SSE & Tokenizer Overhead:** Native C++20 `tiktoken` at **`100+ Mtok/s`** (`0.17 ms` @ 16K, `0.62 ms` @ 64K, 100% HuggingFace `AutoTokenizer` parity) + `0–1 ms` wave-coalesced TTFT spread across `c=16`.

---

## Key Architecture Highlights

1. **Bespoke `inkling2_loop` 48-Visit Runtime:** Full support for the 24-layer looped MoE architecture (6 prelude + 12 core × 3 passes + 6 coda = 48 visits), AttnRes depth mixes, rank-64 cross-pass gated controllers, rank-16 on-the-fly relative positional bias, per-query attention sinks, static & dynamic `K=4` causal short convolutions, SiTU expert gating, and final `30·tanh(x/30)` logit softcapping.
2. **Macro-Fused Metal 4.0 Shaders (`shaders/`):** 14 offline-compiled `-std=metal4.0` shaders using `MTL4ComputeCommandEncoder`, `MTL4ArgumentTable`, sharded `<= 24` `MTLResidencySet` wiring, and `mpp::tensor_ops::matmul2d` NAX — including single-pass `R=1..16` expert-union MoE (`U_real(R)`), fused `AttnRes + LoopBlend + Norm + Router` dispatches, and native `mcg` `K=2/3` EXL3 trellis + Block-128 Hadamard MoE kernels (`exl3_moe.metal`).
3. **6 Calibrated Weight Tiers (Zero-Overhead `.dynamo` v1 mmap Format):**
   - `p12`: **100% bitwise lossless** 12-bit BF16 packing (`12.016 bpw`) + exact FP8 Cauchy-Schwarz `HeadScreen`.
   - `fp8attn`: Per-row FP8 attention projections passing strict G2 Oracle KL21 (`0.0040 / 0.0048`).
   - `turbo-v2` / `turbo-v3` / `turbo-v4`: AWQ + 3–4 pass Pooled-Hessian Block-16 GPTQ NVFP4 on attention + coda experts (`turbo-v4`: `17.74 GB`, G3 KL21 `0.0073 / 0.0162` with **`0` confident misses**).
   - `turbo-v5`: All **24/24 MoE layers NVFP4** (`16.16 GB`), passing `GSM8K 96%`, `IFEval 92%`, and `MMLU 88.8%`.
   - `exl3`: Native **`2.49 bpw` EXL3** (`grant-ai/Inkling-2-Mini-EXL3`, **`9.69 GB`** packed) combining `K=2/3` `mcg` trellis MoE experts + Block-FP8 dense projections (`96.0%` GSM8K / `84.0%` IFEval / `87.5%` MMLU-80).
4. **Triple Speculative Decoding Stack (`off`, `suffix`, `dspark`, `cascade`, `dflash`, `dflash-tree`):**
   - Native single-command-buffer Metal 4 **`DFlash2`** block-diffusion drafter supporting both `incoai/Inkling-2-Mini-DFlash2` (`INT4_G32+G64`, sub-3s boot via `tools/pack_dflash.py`) and **ModelOpt NVFP4 QAT `DFlash2` + `df2-vocab-32k.u32` vocab shortlist** (auto-selecting lossless `INT8` body + `75.5 MB` 32K FP8 head at `1.65 ms/draft`, plus 2048-token sliding-window prefill ingest skip).
   - Native Metal 4 **`DSpark`** MTP7 drafter with folded Full-Vocab Q8 Markov head (`1.50 ms`).
   - **Mathematically exact zero-bias Mode B (`T>0`)** rejection sampling (`norm(max(0, p-q))` & Plackett-Luce tree verification, analytic bias `1.11e-16`), plus bit-exact 48-visit tree attention, 4-stream tree `K=4` short convs, and **`7.5 µs`** single-dispatch GPU KV/conv compaction.
5. **Two-Tier RAM + NVMe SSD Radix Prefix Cache & `WHT-128` 64K KV:**
   - 256-token paged Global KV blocks + parallel unrolled SWA ring snapshots (`66.8 GB/s`) with 3-thread bounded background SSD writeback (`< 0.03%` cold prefill overhead).
   - Asymmetric **`WHT-128`** (`Q8` keys / `Q4` values with `[0..4)` anchor + hot-64 BF16 protection) cutting 16K–64K KV footprint `2.3×` (`54 tok/s` lossless at 64K).
6. **Production OpenAI-Compatible HTTP/SSE Server (`dynamo-serve`):**
   - `/v1/chat/completions`, `/v1/completions` (including raw token-id `prompt_logprobs`), `/v1/models`, `/metrics` (Prometheus `vllm:*` + `dynamo_*`), `/server_info`, `/health`, Inkling thinking-effort reasoning parser, and constrained JSON-schema grammar.

---

## Quick Start

### Prerequisites

- **Hardware:** Apple Silicon Mac with Metal 4.0 NAX support (tested on Apple M5 Max, 128 GB; macOS with Xcode Metal 4 toolchain)
- **System Dependencies (Homebrew):**
  ```bash
  brew install cmake simdjson llhttp fmt
  ```
- **Python Tooling (for offline weight packing only):** Python 3.11+ with `numpy` and `safetensors` (plus `mlx>=0.32.4` for calibration):
  ```bash
  uv venv .venv && source .venv/bin/activate
  uv pip install -e "tools[mlx]"
  ```

### 1. Build (`dynamo-serve`, `dynamo-bench`, `dynamo.metallib`)

> **Important:** Always resolve macOS SDK / Metal tools through `xcrun --sdk macosx` (handled automatically by `cmake/Metal4.cmake`).

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(sysctl -n hw.ncpu)
```

This produces:
- `build/dynamo.metallib` — offline-compiled Metal 4.0 shader library
- `build/dynamo-serve` — OpenAI-compatible HTTP/SSE inference server
- `build/dynamo-bench` — native speed, SSD cache, and golden KL21 benchmark CLI
- `build/test_*` — CPU + Metal 4 GPU unit & G0 bit-exact test suites

### 2. Download & Pack Weights

Download `thinkingmachines/Inkling-2-Mini` (and optionally `incoai/Inkling-2-Mini-DFlash2` for speculative decoding) via HuggingFace CLI, then pack into a zero-copy `.dynamo` bundle:

```bash
# Lossless P12 tier (19.4 GB, 100% bit-exact BF16 + FP8 HeadScreen + NVFP4 DSpark sidecar)
PYTHONPATH=. python3 -m tools.pack_weights \
  --model-dir /path/to/Inkling-2-Mini \
  --output weights/inkling2-p12.dynamo \
  --tier p12 \
  --draft-tier nvfp4_sidecar

# Fast calibrated turbo tier (17.7 GB G3-clean or 16.2 GB all-24-MoE NVFP4)
PYTHONPATH=. python3 -m tools.pack_weights \
  --model-dir /path/to/Inkling-2-Mini \
  --output weights/inkling2-turbo-v4.dynamo \
  --tier turbo

# Ultra-compact EXL3 2.49 bpw tier (9.69 GB from grant-ai/Inkling-2-Mini-EXL3)
PYTHONPATH=. python3 -m tools.pack_weights \
  --model-dir /path/to/Inkling-2-Mini-EXL3 \
  --output weights/inkling2-exl3-2.5bpw.dynamo \
  --tier exl3

# Optional: pre-quantize stock DFlash2 INT4 weights for sub-3s server startup
# (Or point --dflash-model directly at grant-ai/Inkling-2-Mini-EXL3/dflash2 —
# Dynamo auto-detects ModelOpt NVFP4 QAT + df2-vocab-32k.u32 shortlist -> INT8 + 32K FP8 head)
PYTHONPATH=. python3 -m tools.pack_dflash \
  --input /path/to/Inkling-2-Mini-DFlash2 \
  --output weights/dflash2-prequant
```

### 3. Run the OpenAI-Compatible Server

```bash
# Lossless P12 + DFlash2 speculative decoding + NVMe SSD prefix cache
./build/dynamo-serve \
  --model weights/inkling2-p12.dynamo \
  --tokenizer-dir /path/to/Inkling-2-Mini \
  --metallib build/dynamo.metallib \
  --spec dflash \
  --dflash-model weights/dflash2-prequant \
  --ssd-cache-dir ./ssd_cache \
  --host 127.0.0.1 --port 8080
```

Query with any OpenAI client or `curl`:

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "inkling-2-mini",
    "messages": [{"role": "user", "content": "Explain Metal 4 NAX tensor ops in 3 bullets."}],
    "temperature": 0.0,
    "max_tokens": 256
  }'
```

For 64K long context with `2.3×` smaller KV cache, add `--kv-dtype wht_q8_q4`. For opt-in multi-branch tree verification, pass `--spec dflash-tree`.

### 4. Benchmark & Test

```bash
# Run native benchmark sweep
./build/dynamo-bench \
  --mode speed \
  --model weights/inkling2-p12.dynamo \
  --tokenizer-dir /path/to/Inkling-2-Mini \
  --metallib build/dynamo.metallib \
  --spec dflash \
  --sizes 128,1024,4096,16384 \
  --gen 128

# Run C++ unit tests
ctest --test-dir build --output-on-failure

# Run Metal 4 GPU G0 kernel & forward tests
./build/test_metal_runtime
./build/test_kernels_moe
./build/test_kernels_attn
./build/test_model_forward --gpu build/dynamo.metallib

# Run Python packer/quantizer unit tests
PYTHONPATH=. python3 -m unittest discover -s tools/tests -v
```

---

## Repository Layout

```text
include/dynamo/   Public C++20 engine, kernel, format, KV cache & tokenizer headers
shaders/          14 offline-compiled Metal 4.0 + NAX compute shaders (.metal)
src/
  metal/          MTL4CommandQueue, MTL4ArgumentTable, sharded residency sets, memory arena
  kernels/        Metal 4 dispatchers for MoE, dense NAX, attention, loop controllers & HeadScreen
  model/          48-visit Inkling-2-Mini graph, DSpark, DFlash2, tree verify & Mode B sampler
  cache/          Two-tier RAM + F_NOCACHE NVMe SSD radix tree, WHT-128 KV & continuous batching
  tokenizer/      100+ Mtok/s native tiktoken BPE, Inkling chat template, reasoning & JSON grammar
  server/         Zero-stall HTTP/1.1 + coalesced SSE OpenAI API & Prometheus /metrics
tools/            Offline Python weight packers, P12/HeadScreen/AWQ+GPTQ/DFlash2 & KL21 verifier
tests/            CPU & Metal 4 GPU G0 bit-exact kernel, cache, server & Mode B test suites
docs/             Architecture roofline specs, kernel math contracts & launch assets
```

## Technical Documentation

- [Kernel Math & Precision Contracts](docs/plans/kernel-math-contracts.md) — Bit-exact formulas for all 48-visit kernels, P12, NVFP4, MXFP8, `HeadScreen`, `WHT-128`, and Mode B sampling.
- [Model Spec & M5 Max Roofline](docs/research/model-spec-and-roofline.md) — Exact `inkling2_loop` tensor map, byte/FLOP analysis, and hardware ceilings.
- [Quantization & Speculation Architecture](docs/research/quant-and-speculation.md) — P12, AWQ+GPTQ NVFP4, DSpark/DFlash2, and expert-union verification math.
- [SOTA Engines & Metal 4 Architecture](docs/research/sota-engines-and-metal4.md) — Metal 4 unified encoders, sharded residency sets, and `F_NOCACHE` NVMe prefix caching.

## License

[MIT](LICENSE)
