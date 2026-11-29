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

All speed and accuracy metrics below were verified end-to-end on Apple M5 Max with 45-second thermal cooldowns and `macmon` power/clock telemetry, with **60/60 bitwise exact parity** across plain, DSpark, DFlash2 chain, and DFlash2 tree decoding (`T=0`) and **zero-bias Plackett-Luce Mode B** rejection sampling (`T=1.0`).

| Engine / Weight Tier | Bundle Size | Plain Decode | Real-Prompt Decode (`DFlash2`) | `GSM8K(25)` Speed (Score) | `IFEval(25)` / `MMLU 8×10` | Cold Prefill (`1K..16K`) | `c=4` / `c=16` Agg | Long Context (`32K` / `64K`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `llama.cpp` | — | `33 tok/s` | — | — | — | `124 tok/s` | — | — |
| `oMLX` | — | `41–51 tok/s` | — | — | — | `1,310 tok/s` | — | — |
| `mlx-serve` | — | `62–71 tok/s` | `74–86 tok/s` | — | baseline | `~1,800 tok/s` | `— / 138.6` | — |
| **Dynamo `p12`** *(100% lossless + SSD)* | `19.4 GB` | `73.8 tok/s` | **`146.0 tok/s`** (`109.9` @ `T=1.0`) | **`140.9 tok/s`** (`96.0%`) | `88–92%` / `92.5%` | `2,187–2,560` (`3,311` marg / `2,934` bench) | `118 / 171` (`183` DSpark, `245` bench) | `32K` BF16: `80.7`<br>`64K` WHT: **`54.0`** |
| **Dynamo `fp8attn`** *(G2 KL21 `0.0040`)* | `19.1 GB` | `82.5 tok/s` | **`167.3 tok/s`** (`252` count) | — | G2 `0/360` misses | `2,208–2,368` (`2,955` bench) | `117 / 179` (`261` bench) | `32K` BF16: **`100.9`** |
| **Dynamo `turbo-v4`** *(G3 KL21 `0.0073`)* | `17.7 GB` | `86.4 tok/s` | `151.7 tok/s` (**`119.3`** @ `T=1.0`) | **`153.9 tok/s`** (`96.0%`) | G3 `0/364` & `0/1206` misses | **`2,403–2,667`** (`3,430` marg / `3,028` bench) | **`134 / 192`** (`261` bench, `269` dec phase) | `32K` BF16: `81.4`<br>`64K` WHT: `41.7` |
| **Dynamo `turbo-v5`** *(24/24 MoE NVFP4)* | **`16.2 GB`** | **`86.4 tok/s`** (`10.33 ms` step) | `144.3–150 tok/s` (`102.7` @ `T=1.0`) | **`96.0%`** (`+8.7%` vs `p12` @ matched clock) | **`92.0%` / `88.8%`** *(within 2·SE of `p12`)* | `2,087–2,643` (warm `1.3 GHz`) | **`266.1 tok/s`** `c=16` bench (`+4.7%` vs `v4`) | `16K` SSD reload: `157–186 ms` |

### Hardware Roofline Utilization (Apple M5 Max)

- **`HeadScreen` Unembed:** `564.2 GB/s` (**100%** of sustained M5 Max DRAM ceiling) — `0.80–0.83 ms` exact greedy argmax over 200,058 tokens.
- **Dense FP8 NAX Prefill:** `61.0 TFLOP/s` (**100%** of M5 Max NAX peak) via range-guarded native `half × fp8_e4m3`.
- **NVFP4 MoE NAX Prefill:** `51.1 TFLOP/s` per tile (**93%** of dense peak) + native `half × fp8_e4m3 + UE8M0` MXFP8 MoE.
- **MoE Decode & Continuous Batching:** `470.6 GB/s` `R=1` (`3.91 ms`) and `504.6 GB/s` `B=16` (**93%** of DRAM ceiling).
- **16K Async NVMe SSD Prefix Cache:** **`12.8 GB/s`** BF16 / **`12.5 GB/s`** `WHT-128` L2 reload via `F_NOCACHE + F_RDAHEAD=0` (`157–186 ms` warm TTFT from 0% RAM, **`0.014–0.026%`** cold async write tax).
- **HTTP/SSE & Tokenizer Overhead:** Native C++20 `tiktoken` at **`100+ Mtok/s`** (`0.17 ms` @ 16K, `0.62 ms` @ 64K, 100% HuggingFace `AutoTokenizer` parity) + `0–1 ms` wave-coalesced TTFT spread across `c=16`.

---

## Key Architecture Highlights

1. **Bespoke `inkling2_loop` 48-Visit Runtime:** Full support for the 24-layer looped MoE architecture (6 prelude + 12 core × 3 passes + 6 coda = 48 visits), AttnRes depth mixes, rank-64 cross-pass gated controllers, rank-16 on-the-fly relative positional bias, per-query attention sinks, static & dynamic `K=4` causal short convolutions, SiTU expert gating, and final `30·tanh(x/30)` logit softcapping.
2. **Macro-Fused Metal 4.0 Shaders (`shaders/`):** 13 offline-compiled `-std=metal4.0` shaders using `MTL4ComputeCommandEncoder`, `MTL4ArgumentTable`, sharded `<= 24` `MTLResidencySet` wiring, and `mpp::tensor_ops::matmul2d` NAX — including single-pass `R=1..16` expert-union MoE (`U_real(R)`) and fused `AttnRes + LoopBlend + Norm + Router` dispatches.
3. **5 Calibrated Weight Tiers (Zero-Overhead `.dynamo` v1 mmap Format):**
   - `p12`: **100% bitwise lossless** 12-bit BF16 packing (`12.016 bpw`) + exact FP8 Cauchy-Schwarz `HeadScreen`.
   - `fp8attn`: Per-row FP8 attention projections passing strict G2 Oracle KL21 (`0.0040 / 0.0048`).
   - `turbo-v2` / `turbo-v3` / `turbo-v4`: AWQ + 3–4 pass Pooled-Hessian Block-16 GPTQ NVFP4 on attention + coda experts (`turbo-v4`: `17.74 GB`, G3 KL21 `0.0073 / 0.0162` with **`0` confident misses**).
   - `turbo-v5`: All **24/24 MoE layers NVFP4** (`16.16 GB`), passing `GSM8K 96%`, `IFEval 92%`, and `MMLU 88.8%`.
4. **Triple Speculative Decoding Stack (`off`, `suffix`, `dspark`, `cascade`, `dflash`, `dflash-tree`):**
   - Native single-command-buffer Metal 4 **`DFlash2`** block-diffusion drafter (`INT4_G32+G64`, **`1.76–1.80 ms` / 50 dispatches**, sub-3s server boot via `tools/pack_dflash.py`).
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

# Optional: pre-quantize DFlash2 INT4 weights for sub-3s server startup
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
shaders/          13 offline-compiled Metal 4.0 + NAX compute shaders (.metal)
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
