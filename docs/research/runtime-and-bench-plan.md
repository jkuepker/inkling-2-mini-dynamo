# Inkling-2-Mini Dynamo: Runtime Architecture, Toolchain Audit, Baseline Leaderboard & Benchmarking Plan

**Owner:** `system-architect`  
**Host:** Apple M5 Max (MacBook Pro, 18 CPU cores [6 Super + 12 Performance], 40 GPU cores, Metal 4 + GPU Neural Accelerators [NAX], 128 GiB unified memory, ~614 GB/s peak / ~558–561 GB/s measured sustained Metal stream, 4.0 TB Apple Fabric NVMe SSD [760 GiB free])  
**Target Model:** `thinkingmachines/Inkling-2-Mini` (`inkling2_loop`: 26.4B total / ~3.4B active / 24 physical layers with layers 6–17 looped 3× = 48 effective layer-passes, 40 sliding-window + 8 full-attention visits, dual short-conv states, AttnRes depth mixing, 128×8 MoE in NVFP4 + 4 MXFP8 layers, BF16 dense/attention, DSpark MTP7 drafter)  
**Phase 1 Verification Policy:** 100% CPU-only / read-only audit; zero GPU/Metal runtime execution performed on Apple M5 Max.

---

## 1. Executive Summary

1. **Toolchain is Metal 4 / NAX ready today — the `xcrun` error is a one-flag lookup bug.** M5 Max runs **macOS 27.0 (Build 26A428)** with **Xcode 27.2 (Build 27B52)**, **`MacOSX27.2.sdk`**, **MetalToolchain v27.2.47.0** (`Apple metal 32023.922`, `air64-apple-darwin27.0.0`, `applegpu25-nt/tensor.metallib`), full **`MTL4*`** host APIs, and **`MetalPerformancePrimitives.framework` (`mpp::tensor_ops`)**. Bare `xcrun --show-sdk-version` fails only because `xcrun` without `--sdk macosx` falls back to a cached CLT path (`/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk`) that `xcodebuild` refuses. Using `xcrun --sdk macosx` fixes it completely. Pure-CPU compile tests of Metal 4.0 NAX shaders (`-std=metal4.0` + `mpp::tensor_ops::matmul2d` → `.metallib`), Objective-C++20 (`MTL4CommandQueue` / `MTL4ArgumentTable`), and Swift 6.4 all **passed cleanly**.
2. **Baselines to beat are sharp and well-documented.** On Apple M5 Max, **`oMLX 0.8.1`** (MLX 0.32.4 + `oQ4e-mtp`) delivers **41–51 tok/s decode / 1,162–1,310 tok/s prefill**; **`llama.cpp` Metal Q8_0** delivers **32–33 tok/s decode / 117–124 tok/s prefill**; **`intarsiaml` Metal** (native NVFP4+MXFP8+BF16, pre-Metal-4) delivers **74.6–79.0 tok/s plain decode**, **83.2–98.1 tok/s DSpark spec decode** (`k=3, cut=0.5`), **2,588–2,938 tok/s sustained prefill** (**3,054 tok/s** cold burst at 16K), **177–183 tok/s** at 16 concurrent streams, and **0.135 s cached TTFT** at 16K via ring snapshots; **EXO Labs** claims **~125 tok/s decode / ~1,750 tok/s prefill** on M5 Max. Our targets: **>90 tok/s plain decode, >135–160 tok/s DSpark spec decode (beating EXO's 125 tok/s decisively with lossless accuracy!), >3,500 tok/s sustained prefill, <0.15 s RAM / <0.22 s SSD cached TTFT at 16K, and G2 KL21 < 3.0e-3 vs vLLM golden**.
3. **Decisive Runtime Stack Recommendation: Stack C.** Build a **pure C++20 / Objective-C++20 + Metal 4 (`.metallib` + `mpp::tensor_ops` NAX)** inference runtime and HTTP/SSE server (`dynamo-serve`, zero Python/MLX/GC in the serving hot path), paired with an **offline Python/MLX 0.32.4 toolchain (`tools/`)** for weight repacking (`.dynamo` mmap bundle), calibration/experimental quants, and vLLM golden verification. This captures 100% of Metal 4's low-overhead execution (`MTL4CommandBuffer`, `MTL4ArgumentTable`, single-CB token-feedback decode, NAX tensor ops, `F_NOCACHE` SSD radix+ring-snapshot caching) while keeping research iteration fast and enabling **7 parallel Phase 2 workers with zero file collisions**.

---

## 2. Toolchain & SDK Audit on Apple M5 Max

### 2.1 Root Cause of `xcrun --show-sdk-version` Failure & Fix

| Check | Observed Output | Meaning |
|---|---|---|
| `xcode-select -p` | `/Applications/Xcode.app/Contents/Developer` | Active developer dir is Xcode 27.2 (correct). |
| `xcodebuild -version` | `Xcode 27.2` / `Build version 27B52` | Full Xcode 27.2 installed. |
| `xcrun --verbose --show-sdk-path` | `/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk` (cached in `xcrun_db`) | Without `--sdk macosx`, `xcrun` resolves the CLT symlink (`MacOSX27.0.sdk`), **outside** `Xcode.app`. |
| `xcrun --show-sdk-version` | `xcodebuild: error: SDK "/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk" cannot be located.` | `xcodebuild` (invoked internally by `xcrun`) rejects any SDK path outside `Xcode.app/Contents/Developer/Platforms/...`. Even `env -u SDKROOT` reproduces it because the path comes from `xcrun_db` default lookup. |
| **`xcrun --sdk macosx --show-sdk-path`** | `/Applications/Xcode.app/Contents/Developer/Platforms/MacOSX.platform/Developer/SDKs/MacOSX27.2.sdk` | **CLEAN PASS** → resolves Xcode's `MacOSX27.2.sdk`. |
| **`xcrun --sdk macosx --show-sdk-version`** | **`27.2`** | **CLEAN PASS**. |

**Mandatory Build Rule:** Every CMake script, Makefile, and shell script in `inkling-2-mini-dynamo` **MUST** pass `--sdk macosx` to `xcrun` (and pass `-isysroot "$SDK"` to `metal`, `clang++`, and `-sdk "$SDK"` to `swiftc`):
```bash
SDK=$(xcrun --sdk macosx --show-sdk-path)
METAL=$(xcrun --sdk macosx -f metal)
METALLIB=$(xcrun --sdk macosx -f metallib)
```

### 2.2 Hardware, OS, SDK, Compilers & Host Libraries

| Component | Version / Path on Apple M5 Max | Notes |
|---|---|---|
| **OS / Kernel** | macOS `27.0` (`Build 26A428`), `Darwin 27.0.0` (`RELEASE_ARM64_T6050`) | M5 Max MacBook Pro (140 W adapter; power-budget constraint in §4.4) |
| **CPU / Memory / SSD** | 18 cores (`6 Super + 12 Performance`), 128 GiB unified RAM (`137,438,953,472 B`), 4.0 TB Apple Fabric NVMe SSD (760 GiB free) | Measured Metal copy/stream BW: `548–561 GB/s` (vs ~614 GB/s theoretical) |
| **Xcode / macOS SDK** | `Xcode 27.2 (27B52)`, `MacOSX27.2.sdk` | Contains `Metal.framework` (full `MTL4*.h`, `MTLTensor.h`) and `MetalPerformancePrimitives.framework` (`MPPTensorOpsMatMul2d.h`, `MPPTensorOpsConvolution2d.h`) |
| **Metal Compiler** | `/var/run/com.apple.security.cryptexd/mnt/com.apple.MobileAsset.MetalToolchain-v27.2.47.0.T0WszY/Metal.xctoolchain/usr/bin/metal` (`Apple metal 32023.922`, `metalfe-32023.922.4`, target `air64-apple-darwin27.0.0`) | Ships `metal_tensor`, `metal_cooperative_tensor`, `metal_simdgroup_matrix`, and M5 NAX runtime `applegpu25-nt/tensor.metallib` (`libapplegpu25-nt.dylib`) |
| **C / C++ / Obj-C++** | `Apple clang 21.0.0 (clang-2100.4.1.1)` (`/usr/bin/clang++`) | Full C++20 + Obj-C++20 (`-std=c++20 -fobjc-arc`) |
| **Swift** | `Apple Swift 6.4.2` (`swiftlang-6.4.2.1.9`, `/usr/bin/swiftc`) | Full Metal 4 Swift bindings |
| **Build Tools** | `cmake 4.4.3`, `make`, `git 2.54.0`, `uv 0.12.5` | `ninja` and `meson` are **not installed**; use CMake + `Unix Makefiles` (`make -j18`) |
| **Other Toolchains** | `zig 0.17.0` (`zig@0.15` also via brew), `rustc / cargo 1.99.0`, `go 1.27.1` | Available if needed, though C++/Obj-C++20 needs zero foreign FFI bridges for Metal 4 |
| **Homebrew C/C++ Libs** | `fmt`, `simdjson`, `llhttp`, `libuv`, `libnghttp2`, `libnghttp3`, `json-c` | `metal-cpp` is **not installed** — Obj-C++20 `.mm` directly accesses every `MTL4*` header with zero wrapper lag |

### 2.3 Python & MLX Venv Audit (Read-Only Metadata & Binary Header Inspection)

No GPU initialization was performed; all MLX versions and kernel capabilities were inspected via `importlib.metadata`, `.pyi` stubs, C++ headers, and `strings` on `mlx.metallib`.

| Environment | Python | `mlx` / `mlx-metal` | `mlx-lm` / Server | Key Packages |
|---|---|---|---|---|
| `localeval/.worktrees/inkling/omlx/.venv` | `3.12.15` | **`0.32.4`** | `mlx-lm 0.32.3.dev8`, `omlx 0.8.1` | `nanobind 3.1.0`, `fastapi 0.165.0`, `uvicorn 0.54.0`, `safetensors 0.8.0`, `tokenizers 0.23.3`, `transformers 5.22.2` |
| `TensorFold/.venv` | `3.13.15` | **`0.32.3`** | `mlx-lm 0.31.3` | `nanobind 3.1.0`, `safetensors 0.8.0`, `tokenizers 0.23.3`, `transformers 5.19.0` |
| `./kev-serve/.venv` | `3.13` | `0.32.2` | `mlx-lm 0.31.3` | `fastapi 0.141.1`, `uvicorn 0.53.0`, `torch 2.8.0` |
| `~/.local/share/uv/tools/mlx-lm` | `3.11.16` | `0.32.1` | `mlx-lm 0.31.3` | `safetensors 0.8.0`, `transformers 5.15.1` |
| `localeval/.venv` | `3.12` | *(none)* | `localeval` harness | `httpx 0.28.1`, `tokenizers 0.23.3` |
| `reference-impl/tools/.venv` | `3.13.15` | *(none)* | *(offline tools)* | `torch 2.14.1`, `safetensors 0.8.0`, `tokenizers 0.23.3`, `transformers 5.19.0` |
| `./Strata` | *(no venv)* | *(none)* | Native C++/switch repo | `gfx12-port`, `switch-v0.2.11` |

**MLX 0.32.4 Capability Findings:**
- **Native microscaling FP4/FP8 ops:** `quantized_matmul`, `gather_qmm`, `qqmm`, and `gather_qqmm` natively support `mode="nvfp4"` (`group_size=16, bits=4, e4m3 scales + global_scale`), `mode="mxfp8"` (`group_size=32, bits=8, e8m0 scales`), `mode="mxfp4"` (`group_size=32, bits=4, e8m0`), and `mode="affine"`.
- **Precompiled Metal 4 NAX kernels inside `mlx.metallib`:** Includes `fp_gather_qmm_rhs_nax` for `(group=16, bits=4)` (NVFP4), `(group=32, bits=4)` (MXFP4), `(group=32, bits=8)` (MXFP8), and `affine_gather_qmm_rhs_nax`, compiled against `mpp::tensor_ops::matmul2d_descriptor` (`metalfe-32023.883`).
- **`mx.fast.metal_kernel`:** Exposes `compile_options` parameter (allowing `-std=metal4.0` / custom headers), **but** MLX's runtime still schedules via lazy MLX graphs rather than exposing Metal 4 `MTL4CommandBuffer` / `MTL4ArgumentTable` / static arenas / zero-sync GPU token-feedback loops or direct SSD `F_NOCACHE` KV streaming.

### 2.4 CPU-Only Metal 4 Compilation Smoke Verification

All three native compilation paths were verified offline (compile & link only — zero binary execution) inside `.worktrees/system-architect/toolchain_probe/` (cleaned up afterward):

1. **Metal 4.0 + NAX `mpp::tensor_ops` shader → `.air` → `.metallib`:**
   ```bash
   "$METAL" -std=metal4.0 -isysroot "$SDK" -O3 -c test_metal4_nax.metal -o test_metal4_nax.air
   "$METALLIB" test_metal4_nax.air -o test_metal4_nax.metallib
   ```
   Used `#include <metal_tensor>`, `#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>`, `tensor<device half, dextents<int32_t, 2>, tensor_inline>`, and `mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>>`. **Result: PASS** (8,485 B `.metallib`, zero warnings).
2. **Objective-C++20 + Metal 4 Host API (`MTL4CommandQueue`, `MTL4CommandAllocator`, `MTL4CommandBuffer`, `MTL4ArgumentTable`):**
   ```bash
   clang++ -std=c++20 -fobjc-arc -O2 -isysroot "$SDK" test_mtl4_host.mm -framework Metal -framework Foundation -o test_mtl4_host
   ```
   **Result: PASS** (clean compile + link).
3. **Swift 6.4.2 + Metal 4 Host API (`dev.makeMTL4CommandQueue()`):**
   ```bash
   swiftc -sdk "$SDK" -parse-as-library -emit-object test_swift_mtl4.swift -o test_swift_mtl4.o
   ```
   **Result: PASS**.

**Takeaway:** There are **zero toolchain blockers** to compiling custom Metal 4.0 + NAX shaders and a pure C++20/Obj-C++20 Metal 4 host engine directly on Apple M5 Max.

---

## 3. Leaderboard of Baselines to Beat (`thinkingmachines/Inkling-2-Mini`)

All measured figures below are pulled directly from `localeval/results/*`, `./model-benchmarks/site/data/summary.json`, `reference-impl/docs/results/2026-11-*inkling2*`, and local notes records (verified as of 2026-11-26). Note: no `32K` sweep cell has been run in `deepeval` yet (`summary.json` carried 16K forward); our Phase 3 suite will establish the first native 32K/64K rows on Apple M5 Max.

### 3.1 Speed & Throughput Leaderboard

| Host / Engine / Config | Weights / Quant | Lane | Decode tok/s (143 / 1K / 4K / 16K) | Cold Prefill tok/s (1K / 4K / 16K) | Cached TTFT | Concurrency (1 / 4 / 16 streams, tok/s) | Source / Run ID |
|---|---|---|---|---|---|---|---|
| **Apple M5 Max — oMLX 0.8.1** (`mlx 0.32.4`, native kernels) | `oQ4e-mtp` (16.9 GB) | `spec:dspark` | 50.7 / 47.7 / 41.1 / 44.2 | 1,162 / 1,310 / 1,280 | — | 42.3 / 69.9 / 94.5 | `20261120-222536-endor-inkling-omlx-none-endor-omlx-oq4e-dspark` |
| **Apple M5 Max — llama.cpp b12600 Metal** | GGUF `Q8_0` | `plain` | 33.0 / 32.9 / 32.8 / 31.9 | 117 / 124 / 122 | — | 18.1 / 23.6 / 24.9 | `20261120-232156-endor-inkling-llama-none-endor-llama-metal-q8` |
| **Apple M5 Max — intarsiaml Metal (Plain, latest `ink/decroof`)** | Native NVFP4 + MXFP8 + BF16 | `plain` (`--spec off`) | **79.0 / 76.5 / 74.6 / 68.1** | **2,588 / 2,938 / 2,785–2,897** *(sustained)*; **3,054** *(16K cold burst, 5.39 s)* | **0.137 s** (4.6K), **0.135 s** (16K), **0.075 s** (cont.) | **59.2 / 101.6–118.5 / 177.1–183.1** *(busy_chunk=2048)* | `2026-11-25-inkling2-decroof.md`, `mode.md`, `chat-reuse.md`, `busy2048.md`, `20261125-154619` |
| **Apple M5 Max — intarsiaml Metal (DSpark Spec, `k=3, cut=0.5`)** | Native NVFP4 + MXFP8 + BF16 + `mtp` | `spec:dspark` (58–82% acc) | **83.9–92.7 / 86.1–89.4 / 83.2–98.1** *(peak 106.6)* **/ 84.6–94.2** | 2,468–2,622 / 2,630–2,909 / 2,633–2,780 | *(same ring snapshot)* | *(solo spec default)* | `2026-11-26-inkling2-spec-cut.md`, `20261125-145235`, `154823` |
| **Apple M5 Max — intarsiaml Metal (Opt-in FP8 Attn)** | NVFP4 + MXFP8 + **FP8 Attn** | `plain` (opt-in) | +6.7% to +8.8% over plain (~80–85 tok/s) | — | — | — | `unim b2cfe2cf` (KL 3.92e-3, opt-in only) |
| **M5 Max — EXO Labs Claim (External, unverified via localeval)** | Unknown / MLX-based | Claimed | **~125 tok/s** *(marketing claim)* | **~1,750 tok/s** *(marketing claim)* | — | — | `unim 373e44e0`, EXO launch posts |
| **`spark2` DGX Spark GB10 — vLLM** (`221 GB/s`) | Native NVFP4 + MXFP8 + BF16 | `spec:dspark-mtp7` (30.7% acc) | 36.8 / 38.4 / 42.8 / 38.7 | 2,392 / 2,670 / 2,840 | — | 33.9 / 79.0 / 173.3 | `20261120-192706-spark2-inkling-none-quick-spec-effnone` |
| **`workstation-gpu` 1× R9700 — llama.cpp HIP (gfx1201)** | GGUF `IQ4_NL` (TP1) / `Q3_K_M` / `Q8_0` (TP2) | `plain` | IQ4_NL: 34.8 / 34.5 / 32.4 / 26.1 *(nocache: 23.0–23.5)*; Q3_K_M: 24.1–24.6; TP2 Q8_0: 9.7–9.9 | IQ4_NL: 557 / 513 / 263 *(nocache: 94–107)*; TP2 Q8_0: 89–104 | — | IQ4_NL: 25.4 / 42.8 / — *(nocache: 13.5 / 21.2 / 22.5)* | `20261120-221956`, `232032`, `20261121-101751`, `142937` |
| **`workstation-gpu` 1× R9700 — intarsiaml HIP (PR #526/#527)** | Native NVFP4 + MXFP8 + BF16 | `plain` / `spec:dspark` (`cut=0.5, k=3`) | Plain: 77.4 / 75.5 / 74.1 / 69.7; **Spec: 103.5 / 89.9 / 114.7 / 91.6** | **2,380 / 3,010 / 2,857** *(~0.6% draft ingest overhead)* | — | *(batched WIP)* | `2026-11-26-inkling2-hip-spec.md` |

### 3.2 Quality & Accuracy (KL21) Reference Leaderboard

| Host / Engine / Config | GSM8K (`gsm8k_flexible`) | MMLU (`8×10`, n=80) | IFEval (n=25) | KL21 vs vLLM Golden (G2 / G3) | Source / Run ID |
|---|---|---|---|---|---|
| **`spark2` vLLM** (`reasoning_effort="none"`) | **0.9674** (n=1319; strict 0.9409) | **0.9500** (n=80) | **0.9200** (n=25) | Reference Authority (0.000) | `20261120-192706`, `223500`, `224617` |
| **`spark2` vLLM** (`reasoning_effort="high"`, 0.9) | 0.9600 (n=25; strict 0.9600) | 0.9375 (n=80) | 0.9200 (n=25) | Reference Authority | `20261120-211516`, `213641` |
| **M5 Max oMLX 0.8.1** (`oQ4e-mtp`) | **0.9800** (n=200; strict 0.975) | *(not run)* | *(smoke 2/2)* | *(no `prompt_logprobs`)* | `20261120-230525` |
| **M5 Max llama.cpp Metal** (`Q8_0` / `IQ4_NL`) | **0.9750** (n=200, Q8_0; strict 0.970) | **0.9375** (Q8_0) / **0.9500** (IQ4_NL) | *(smoke 2/2)* | *(no `prompt_logprobs`)* | `20261121-010615`, `134726`, `141933` |
| **`workstation-gpu` llama.cpp HIP** (`IQ4_NL`) | **0.9750** (n=200; strict 0.970) | *(not run)* | *(smoke 2/2)* | *(no `prompt_logprobs`)* | `20261120-224621` |
| **M5 Max intarsiaml Metal** (Native BF16/NVFP4/MXFP8) | *(smoke 2/2)* | *(not run)* | *(not run)* | **G2 short: 2.380e-3 prefill / 2.589e-3 decode** (limit 4e-3, 0/363 misses); **G2 long: 3.418e-3 prefill / 2.474e-3 decode** (limit 6e-3, 1/1206); **G3 short 8.391e-3 / long 1.248e-2** *(Opt-in FP8 attn: G2 3.92e-3)* | `2026-11-21-inkling2-metal.md`, `unim b2cfe2cf` |
| **`workstation-gpu` intarsiaml HIP** (Native) | — | — | — | **G2 short 4.491e-3** (top-1 99.47%), **G2 long 4.083e-3** (top-1 98.98%) | `2026-11-26-inkling2-hip-spec.md` |

### 3.3 `inkling-2-mini-dynamo` Target Milestones (What "Winning" Looks Like)

Why did `intarsiaml` Metal plateau at **~79 tok/s plain / ~94 tok/s spec / ~2,900 tok/s prefill**? Look directly at `2026-11-25-inkling2-decroof.md`:
- `intarsiaml` Metal spends **545–553 dispatches** and **2 command buffers per decode token**; **2.32 ms** in 246 controller/mix/blend/norm dispatches (floor: 0.20 ms → **2.12 ms pure excess!**) + **1.41 ms** in 48 attention dispatches (floor: 0.05 ms → **1.36 ms excess!**) + **0.66 ms** MoE excess + **0.51 ms** router excess = **4.90 ms of non-bandwidth overhead on a 7.92 ms bandwidth floor (only 62% of bandwidth efficiency!)**.
- Furthermore, `intarsiaml` only drafts `k=3` with DSpark (no Metal 4 NAX batched verify for `k=6..7`, no Metal 4 `MTL4CommandBuffer` + `MTL4ArgumentTable` dispatch overhead collapse, no persistent SSD radix KV+ring cache).

| Metric | Current Best on Apple M5 Max (`intarsiaml` Metal) | EXO Claim | **Dynamo Phase 2 MVP Gate** | **Dynamo Phase 3 Stretch Target** |
|---|---|---|---|---|
| **Plain Decode (short / 4K / 16K)** | 79.0 / 74.6 / 68.1 tok/s | — | **≥ 85 / 80 / 74 tok/s** | **≥ 95 / 88 / 80 tok/s** *(>75% of 560 GB/s floor via fused controllers + MTL4 single-CB)* |
| **DSpark Spec Decode (1K / 4K / 16K)** | 89.4 / 98.1 / 94.2 tok/s | ~125 tok/s | **≥ 115 / 125 / 110 tok/s** | **≥ 140 / 155 / 130 tok/s** *(NAX batched verify k=5..7 + tree/adaptive cut)* |
| **Cold Prefill (1K / 4K / 16K / 32K)** | 2,600 / 2,938 / 2,897 (3,054 burst) / — | ~1,750 tok/s | **≥ 2,900 / 3,200 / 3,100 / 2,900 tok/s** | **≥ 3,400 / 3,800 / 3,600 / 3,300 tok/s** *(NAX FP4/BF16 GEMM + fused NAX flash attn)* |
| **Cached TTFT (4K / 16K, RAM / SSD)** | 0.137 s / 0.135 s (RAM only) | — | **≤ 0.12 s RAM / ≤ 0.25 s SSD** | **≤ 0.08 s RAM / ≤ 0.18 s SSD** *(F_NOCACHE async ring-snapshot + paged KV)* |
| **Concurrency (16 streams @ 1K)** | 177–183 tok/s | — | **≥ 210 tok/s** | **≥ 260+ tok/s** *(continuous batching + NAX batched MoE)* |
| **Quality / Accuracy (Lossless Default)** | G2 KL 2.38e-3 / 2.59e-3 | Unknown | **G2 KL ≤ 3.5e-3**, GSM8K ≥ 0.96, MMLU ≥ 0.93 | **G2 KL ≤ 2.5e-3**, GSM8K ≥ 0.965, MMLU ≥ 0.94, IFEval ≥ 0.92, bitwise spec == plain |

---

## 4. `localeval` & Fleet Integration Contract

To pass `localeval probe`, `localeval speed`, `localeval quality`, `localeval suite --tier quick|deep|full`, `localeval accuracy` (KL21 gate), and `localeval agent` with **full `protocol_compliance`** and **zero edits to `./deepeval`**, `dynamo-serve` MUST implement the exact HTTP/SSE/Prometheus contract below.

### 4.1 Required HTTP Endpoints

| Method & Path | Purpose | Exact Response / Behavior Contract |
|---|---|---|
| `GET /health` | Readiness probe | `200 OK` `{"status":"ok"}` once weights & metallib are loaded and GPU warmup touch finished; `503` while loading. |
| `GET /v1/models` | Model discovery (`client.model_info`, `fleetq models`) | OpenAI list with `data[0]` containing **`id`** (served model name, e.g. `"inkling-2-mini"`), **`object`: `"model"`**, **`owned_by`: `"inkling-2-mini-dynamo"`**, **`root`** (checkpoint path/HF id), and **`max_model_len`** (integer context limit, e.g. `65536` or `131072` — **mandatory** so `localeval suite` does not fail with missing `--max-context`!). |
| `POST /v1/chat/completions` | Primary inference (streaming SSE + non-streaming JSON) | Full OpenAI chat completions contract; details in §4.2. |
| `POST /v1/completions` | Teacher-forced KL21 accuracy gate (`localeval accuracy`) & continuation | **MUST accept `prompt` as `list[int]` (raw token IDs)** as well as `str`, plus **`prompt_logprobs: int`** (top-K, default 20). Returns `choices[0].prompt_logprobs` (length `len(prompt)`, index `0` is `null`, index `j >= 1` is a JSON object mapping stringified token-id `str(tid)` → `{"logprob": float, "rank": int, "decoded_token": str}` containing the raw temperature-1.0 top-K logprobs **plus the actual prompt token `prompt[j]`**), and `choices[0].prompt_token_ids` echoing `prompt`. |
| `GET /metrics` | Prometheus scrape (`client.server_activity`, `protocol.read_counters`, `agent.py`) | **Zero-config `localeval` compatibility trick:** emit vLLM-compatible metric names so `localeval`'s hardcoded `BUSY_GAUGES`, `ENGINES`, and `agent.py` `COUNTERS` work out-of-the-box with `idle_check: "metrics"` and `lane-counters` claimed: <br>• **Always emit:** `vllm:num_requests_running`, `vllm:num_requests_waiting`, `vllm:prompt_tokens_total`, `vllm:generation_tokens_total`, `vllm:prefix_cache_hits_total`, `vllm:prefix_cache_queries_total` <br>• **Emit ONLY when speculative decoding is enabled** *(matching vLLM `absent_is_off: True` in `protocol.py:262`)*: `vllm:spec_decode_num_draft_tokens_total`, `vllm:spec_decode_num_accepted_tokens_total`, `vllm:spec_decode_num_drafts_total` <br>• **Always emit Dynamo telemetry (`dynamo_*` prefix — ignored by `ENGINES` conflict check):** `dynamo_ssd_cache_hits_total`, `dynamo_ssd_cache_read_bytes_total`, `dynamo_ssd_cache_read_seconds_total`, `dynamo_gpu_step_seconds`, `dynamo_kv_blocks_used`, `dynamo_kv_blocks_total`. |
| `GET /slots` | Backup idle check (`client.server_activity`) | JSON array `[{"id": 0, "is_processing": bool, "n_ctx": int}, ...]` (llama.cpp format). |
| `GET /server_info` & `GET /props` | Launch-arg introspection (`localeval/recipe.py` `PROBES`) | `GET /server_info` returns redacted JSON of launch flags (`model`, `quant`, `spec_method`, `spec_k`, `spec_cut`, `max_model_len`, `max_num_seqs`, `prefill_chunk`, `busy_chunk`, `ssd_cache_dir`, `kv_dtype`, `git_sha`, `metal_toolchain`). Never emit API keys or tokens. |

### 4.2 Streaming SSE, Usage, Timing, Sampling & Reasoning Contract (`POST /v1/chat/completions`)

1. **Zero-Buffering SSE Framing (Critical for TTFT & ITL):**
   - Set `TCP_NODELAY` on every accepted client socket. Flush each SSE chunk immediately (`data: {...}\n\n`) as soon as a token (or verified speculative burst) finishes, followed by `data: [DONE]\n\n`.
   - **`localeval` timing definitions (`client.py`):**
     - `t0` = client finishes sending last request byte.
     - `TTFT` = arrival of first SSE chunk with non-empty `delta.content`, `delta.reasoning_content`, or `delta.tool_calls`. (Do NOT emit empty-delta keepalive chunks that distort arrival marks; emit the first delta only when token 1 is decoded!)
     - `prefill tok/s = (prompt_tokens - cached_tokens) / TTFT`.
     - `decode tok/s = (completion_tokens - 1) / (last_chunk_t - first_chunk_t)`.
2. **Exact `usage`, `timings`, and `system_fingerprint` Fields:**
   - Honor `stream_options: {"include_usage": true}`: emit a final usage chunk (with `choices: []`) right before `[DONE]` containing:
     ```json
     {
       "id": "chatcmpl-...",
       "object": "chat.completion.chunk",
       "model": "inkling-2-mini",
       "system_fingerprint": "dynamo-<git_sha>-<quant>-<spec>",
       "choices": [],
       "usage": {
         "prompt_tokens": 4112,
         "completion_tokens": 256,
         "total_tokens": 4368,
         "prompt_tokens_details": { "cached_tokens": 0 },
         "completion_tokens_details": { "reasoning_tokens": 112 }
       },
       "timings": {
         "prompt_n": 4112,
         "prompt_ms": 1320.4,
         "prompt_per_second": 3114.2,
         "predicted_n": 256,
         "predicted_ms": 1984.5,
         "predicted_per_second": 129.0
       }
     }
     ```
   - **CRITICAL:** Always populate `usage.prompt_tokens_details.cached_tokens` (explicit `0` on cold prefill, exact cached token count on RAM/SSD prefix hit). Without explicit `0`, `localeval suite` emits a `cache_unverified` warning and strips protocol compliance!
3. **Forced-Length, Deterministic Sampling & Structured Output:**
   - **MUST accept without HTTP 400/422** (so `Client.dropped` stays empty and `sampling-pinned` + `gen-length` hold):
     - `temperature` (`0.0` = strictly deterministic greedy argmax with lowest-index tie-breaking; `> 0` = seeded Gumbel-max / multinomial on GPU with `seed`, e.g., Philox4x32-10 PRNG so `--seed 0` is 100% deterministic!)
     - `top_p`, `top_k`, `min_p`, `seed`
     - `ignore_eos: bool` and `min_tokens: int` (suppress EOS token `200006` and `<|content_model_end_sampling|>` until `generated >= min_tokens` or `max_tokens` when `ignore_eos=true`)
     - `logit_bias: dict[str, float]` (fallback EOS-ban escape; apply in logit kernel before sampling)
     - `stream_options: {"include_usage": bool}`
     - `response_format: {"type": "json_schema", "json_schema": {...}}` (constrained JSON-schema grammar mask over vocab logits for `localeval quality` GSM8K/MMLU/IFEval default mode!)
     - `chat_template_kwargs: {"reasoning_effort": "none"|"minimal"|"low"|"medium"|"high"|"xhigh"|"max"|float, "enable_thinking": bool}` AND top-level `reasoning_effort` (for `targets.toml` compatibility).
4. **Inkling-2-Mini Exact Chat Template & Streaming Reasoning/Tool Parser:**
   - Verified directly from `~/.cache/huggingface/hub/models--thinkingmachines--Inkling-2-Mini/snapshots/b85c3cfa615fc413cc9af3379f491b963f3b586a/chat_template.jinja` and `tokenizer_config.json`:
     - Effort map: `{"none": 0.0, "minimal": 0.1, "low": 0.2, "medium": 0.7, "high": 0.9, "xhigh": 0.99, "max": 0.99}`; default `0.9`. Emitted once before first non-system message as: `<|message_system|><|content_text|>Thinking effort level: <num><|end_message|>` (note `0.0` formats as `0`, not `0.0`).
     - Role headers: `user` → `<|message_user|>`, `assistant` → `<|message_model|>`, `system` → `<|message_system|>`, `tool` → `<|message_tool|>`.
     - Content channel tokens:
       - Reasoning block: `<|message_model|><|content_thinking|>...<|end_message|>` → stream delta tokens into `delta.reasoning_content` (and count toward `completion_tokens_details.reasoning_tokens`).
       - Text answer block: `<|message_model|><|content_text|>...<|end_message|>` → stream delta tokens into `delta.content`.
       - Tool invocation block: `<|message_model|><fn_name><|content_invoke_tool_json|>{"name":...,"args":{...}}<|end_message|>` → parse and emit OpenAI `delta.tool_calls`.
       - Turn stop: `<|content_model_end_sampling|>` / `eos_token_id = 200006` (`pad_token_id = 199999`).
     - **Important nuance:** Inkling-2-Mini's card warns that even at `reasoning_effort="none"` (`0`), it may still emit short `<|content_thinking|>` blocks; the streaming state machine MUST strip control tokens (`<|message_model|>`, `<|content_thinking|>`, `<|content_text|>`, `<|end_message|>`, `<|content_model_end_sampling|>`) cleanly and route characters to `reasoning_content` vs `content` accurately, AND set `finish_reason: "length"` when hitting `max_tokens` (never `"stop"`, as `localeval 0.4.0` tracks `truncated` via `finish_reason == "length"`).

### 4.3 `fleetq` Usage Discipline on Apple M5 Max (Phase 2 & Phase 3)

Live `fleetq roster` / `fleetq status` on Apple M5 Max (observed 2026-11-26):
- **Declared memory budget on Apple M5 Max:** `110 GB` total (`endor-kev` standing `18 GB` + `endor-tensorfold` standing `32 GB` = `50 GB` reserved → **`60 GB` free** for jobs). An Inkling-2-Mini server uses ~24–40 GB depending on `--max-batch` (solo ~24–33 GB, B16 ~40–46 GB), so it fits cleanly inside `--mem 32` (solo) or `--mem 48` (B16) without taking down standing services!
- **Strict rules for Phase 2 & Phase 3:**
  1. **NEVER run Metal/GPU workloads or heavy parallel compiles on Apple M5 Max outside a `fleetq` slot** — other agents (e.g., `intarsiaml` Metal jobs) hold `--exclusive` slots on Apple M5 Max, and untracked CPU/GPU activity contaminates quiet benchmarks.
  2. **Separate CPU compiles from GPU runs:**
     - **C++/Metal offline builds & unit tests (no GPU):** use `--load cpu --mem 4 --expect 5` on Apple M5 Max, OR offload macOS compile checks to CPU host (`fleetq run --host CPU host --load cpu --mem 6 --expect 5`) whenever M5 Max is held exclusively!
     - **Kernel microbenchmarks, correctness gates (G1/G2/G3), and speed sweeps:** use `--host endor --exclusive --expect <N>` (keep slots short, `<= 15–30 min`, so backfill works and no queue starvation occurs!).
     - **Interactive/multi-command benchmark runs:** `fleetq run --host endor --exclusive --expect 30 --label "dynamo: <task>" -- <script.sh>`. Inside the slot, `FLEETQ_JOB` is automatically exported so nested `uv run localeval ...` calls run inside the covering job without re-queueing!
     - **Exposing a live server during a lease:** pass `--serves http://localhost:<port>/v1 --caps text` and bind to `0.0.0.0` (not `127.0.0.1` if fleetq health-checks remotely; loopback `127.0.0.1` is fine for local `localeval` inside `--exclusive`).

### 4.4 Critical M5 Max Hardware Benchmarking Protocol (140 W Adapter Power-Budget Phenomenon)

A landmark finding from `intarsiaml`'s `ink-mode` investigation (`docs/results/2026-11-25-inkling2-mode.md`, fleetq #11922 & #12022) MUST govern every benchmark we run on Apple M5 Max:
- **Root cause:** M5 Max is a MacBook Pro M5 Max on a **140 W power adapter**. During heavy prefill, the GPU enters a battery-assisted high-power burst (**1617 MHz, 80–110 W GPU, 152–170 W system, battery discharging -26 to -50 W**). Once a ~60 s rolling energy budget is exhausted, the power controller clamps the GPU to **~1269 MHz, ~43 W GPU, ~98 W system** (with **zero thermal warning** — slow runs actually peak *cooler* at 79.8 °C vs 88.7 °C!).
- **Measured impact on 16K prefill:** Cold burst = **5.39 s (3,054 tok/s, 1.2% spread)** vs sustained clamped = **6.55 s (2,510 tok/s, ~18% slower)**. Decode draws far less power and shifts only 0–2% (64.3 vs 64.1 tok/s at 16K).
- **Additional M5 Max hazards measured:**
  - **First-use `mmap` GPU wiring stall:** First GPU access to a 19.5 GB `newBufferWithBytesNoCopy` weight file costs **160–220 ms** (solution: run a 1-token dummy warmup or `madvise(MADV_WILLNEED)` + dummy Metal read at server startup!).
  - **2s GPU idle wake stall:** First compute command buffer after ≥2 s idle costs **+30–70 ms** clock ramp.
  - **Foreign GUI GPU time:** Chrome/WindowServer can consume ~100 ms/s even inside an exclusive `fleetq` slot.
- **Mandatory `dynamo` A/B Benchmarking Rules:**
  1. **Within-process paired ABBA** (runtime flag toggling A/B/B/A per prompt inside one server/CLI process, dropping cycle 0) for every kernel/optimization A/B < 5%.
  2. **Log `macmon pipe -i 250`** alongside every speed run and record seconds with GPU power `> 65 W`; classify and compare **burst (after 45 s idle)** vs **sustained (back-to-back)** prefill separately!
  3. **Bitwise & KL21 gates before speed:** Every default-on optimization must pass (a) greedy ID equality vs baseline at 143 / 1K / 4K / 16K (spec off == spec on), (b) G2 KL21 short/long vs `reference-impl/golden/inkling*-vllm-*-top20.safetensors`, and (c) `localeval suite --tier quick` with zero rejected spread cells.

---

## 5. Decisive Runtime Stack Recommendation

### 5.1 Architectural Trade-Off Matrix

| Dimension | **Stack A:** Pure C++20/Obj-C++20 Metal 4 (runtime + offline tools in C++) | **Stack B:** MLX 0.32.4 (Python/C++) + `mx.fast.metal_kernel` + FastAPI | **Stack C (RECOMMENDED):** Native C++20/Obj-C++20 Metal 4 Core & Server + Python/MLX 0.32.4 Offline Packer/Quantizer/Verifier |
|---|---|---|---|
| **Decode Latency & Dispatch Overhead** | **Optimal.** Single `MTL4CommandBuffer` + `MTL4ArgumentTable` + GPU token feedback; <0.1 ms host gap across 48 loop passes. | **Structurally capped.** Python/MLX graph build + allocator + eager syncs cap `oMLX 0.8.1` at **41–51 tok/s** even with MLX 0.32.4 NAX kernels (~2× behind native Metal). | **Optimal.** Identical zero-Python, zero-GC hot path to Stack A. |
| **Metal 4 / NAX Control** | Full direct access to `MTL4CommandQueue`, `MTL4CommandBuffer`, `MTL4ArgumentTable`, `MTLResidencySet`, `mpp::tensor_ops` NAX, strict IEEE vs fast-math per kernel. | Limited to `mx.fast.metal_kernel` compute dispatch inside MLX's legacy Metal 3 command encoding; no `MTL4ArgumentTable`, no explicit static arena, no bitwise verify graph replay. | **Full direct Metal 4 / NAX control** via `.mm` + offline `-std=metal4.0` `.metallib`. |
| **SSD Radix KV + Conv/Ring Snapshot Cache** | Native `pread(F_NOCACHE)` / `MTLIOCommandQueue` directly into page-aligned unified memory buffers; zero unified-RAM page-cache thrash. | Awkward in Python/MLX (buffer ownership copies, GC pauses, page-cache double buffering). | **Native C++/Metal I/O** directly into static KV & ring-snapshot pools. |
| **HTTP/SSE Concurrency & `localeval` Compliance** | Native `kqueue`/thread-pool + `llhttp` + `simdjson` + `TCP_NODELAY` (<0.2 ms overhead, deterministic ITL p99, native Prometheus `/metrics`). | FastAPI/uvicorn adds GIL jitter & per-chunk async overhead at 16 streams. | **Native C++20 server** (single static-linked binary `dynamo-serve`, zero Python at runtime). |
| **Offline Quantization, Weight Swizzling & Golden Verification** | **Slow iteration** (reimplementing safetensors/FP4-NVFP4/MXFP8/calibrator/PyTorch diffs in C++). | **Fast iteration** (Python + MLX 0.32.4 + safetensors + numpy). | **Fast iteration!** Uses `uv` + Python 3.12 + MLX 0.32.4 for offline `.dynamo` weight packing, Tier 2 quant experiments, and G2/G3 KL21 diffs against vLLM goldens. |
| **Parallel Swarm Velocity (Phase 2)** | High build speed (`make -j18` ~3 s), clean header boundaries. | Tight coupling in Python model class causes merge conflicts across workers. | **Best of both worlds:** frozen C++ headers (`include/dynamo/*.hpp`) allow **7 parallel workers with zero file collisions**. |

### 5.2 Verdict: Commit to **Stack C**

**Stack C** is the decisive choice:
- **Runtime (`dynamo-serve`, `dynamo-bench`, `dynamo-cli`):** 100% native **C++20 + Objective-C++20 (`.mm` with ARC) + offline-compiled Metal 4.0 (`.metallib` with `mpp::tensor_ops` NAX)**. Zero Python, zero MLX, zero Rust FFI, zero JIT shader compilation at startup.
- **Why Obj-C++20 `.mm` over `metal-cpp` or Swift or Rust:**
  - `metal-cpp` is not installed on Apple M5 Max and lags Xcode 27.2's brand-new `MTL4*` headers; Obj-C++20 `.mm` compiles directly against `<Metal/Metal.h>` (`MacOSX27.2.sdk`) with **zero binding glue** and zero ABI overhead (hot loops stay pure C++20; only Metal API calls live in thin `.mm` translation units).
  - CMake + `clang++` incremental rebuilds take **<2 s** on 18-core M5 Max (vs Rust workspace link times), and Homebrew already provides `simdjson`, `llhttp`, and `fmt` (or header-only vendoring).
- **Offline Tooling (`tools/`, Python 3.12 via `uv` + MLX 0.32.4):**
  - **Offline Weight Packer (`tools/pack_weights.py`)** converts `thinkingmachines/Inkling-2-Mini` (safetensors + `mtp.safetensors`) into a single 16 KiB page-aligned **`inkling2.dynamo`** mmap bundle (or reads raw safetensors directly in fallback mode):
    - Swizzles NVFP4/MXFP8 expert weights & scales into NAX-aligned tile layouts for both decode GEMV and prefill/verify `mpp::tensor_ops::matmul2d`.
    - Pre-transposes `relproj` weights for coalesced decode attention bias loads.
    - Packs BF16 dense projections (`in_proj`, `wo`, `lm_head`) with optional lossless P12 (12-bit) or opt-in FP8 side-copy + builds the exact FP8 unembed screening copy (+0.46 GB, exact argmax with rigorous error bound).
    - Pre-folds DSpark MTP7 Markov projection matrices at pack time (eliminating the 2.1 s startup fold time!).
  - **Golden Verifier (`tools/verify_golden.py`)** runs teacher-forced KL21 checks against `reference-impl/golden/inkling*-vllm-*-top20.safetensors` and validates C++ tiktoken + chat-template parity 100% token-for-token against HuggingFace `AutoTokenizer`.

---

## 6. High-Level Runtime & SSD Radix Cache Architecture

### 6.1 End-to-End Hot Path (Zero-Sync GPU Execution)

```
HTTP Client (localeval / OpenAI)
  │  POST /v1/chat/completions (TCP_NODELAY)
  ▼
[C++20 HTTP/SSE Server + Inkling Chat Template + Native Tiktoken BPE]
  │  token_ids[] + sampling/schema/effort params
  ▼
[Continuous Batching Scheduler + Two-Tier Prefix Cache]
  ├─► RAM Hot Radix Tree (64-tok full-attn KV blocks + prompt-boundary Ring Snapshots)
  └─► NVMe SSD Warm Store (F_NOCACHE pread / MTLIOCommandQueue into unified staging pool)
  │  matched prefix + uncached suffix (backed off <=16 rows to satisfy min_pass_rows >= 17)
  ▼
[Metal 4 Execution Engine (MTL4CommandQueue + MTL4CommandAllocator + MTLResidencySet)]
  ├─► Prefill Path (chunk=2048, busy_chunk=2048):
  │     NAX mpp::tensor_ops GEMM (NVFP4/MXFP8 MoE + BF16 dense) + NAX Flash Attn (rel-pos + sinks)
  │     End of prompt: async 174 MiB device-to-device Ring Snapshot + async SSD writeback
  └─► Decode / DSpark Spec Path (Single MTL4CommandBuffer + MTL4ArgumentTable):
        Fused AttnRes/ConvMix/Norm/Router kernels → Fused Attn Decode (48 visits)
        → NVFP4/MXFP8 MoE (1-row decode or K+1 NAX batched verify)
        → Exact FP8-Screened Unembed + GPU Argmax/Philox-Gumbel Sampler
        → DSpark MTP7 Draft (k=3..7, adaptive cut) → Lock-free UM token ring + MTLSharedEvent
  │  accepted token IDs
  ▼
[Streaming Reasoning/Tool State Machine] ──► Immediate SSE flush (usage + timings)
```

### 6.2 Hybrid Inkling-2-Mini Two-Tier RAM + SSD Radix Cache Design

Inkling-2-Mini is **NOT** a standard uniform-KV transformer — a naive block-only KV cache breaks on multi-turn chat because of its 40 sliding-window visits and 48×2 causal short convolutions:

| State Component | Geometry (per stream, BF16 KV) | Size per Stream | Caching Granularity |
|---|---|---|---|
| **8 Full-Attention Visits** (KV) | `8 × L × 4 KiB` (`Hk*Dh=1024`, K+V BF16) | `32 KiB / token` (`512 MiB` @ 16K; `256 MiB` in FP8 KV) | **Paged 64-token blocks** (`2 MiB / block` BF16; `1 MiB` FP8) in content-addressed radix tree (`BLAKE3(parent_hash \|\| block_tokens \|\| model_salt)`) |
| **40 Sliding-Window KV Rings** (`W=1024`, margin `m=16`) | `40 × 1040 × 4 KiB` | `162.5 MiB` | **Prompt-boundary Ring Snapshot** (saved once per prompt end, ~0.3 ms GPU memcpy; enables exact multi-turn chat reuse regardless of assistant reply length!) |
| **48×2 Short-Conv Causal Rings** (taps=4, `m=16`) | `48 × 19 × 13 KiB` | `11.6 MiB` | Bundled inside the **174.1 MiB Ring Snapshot** (total snapshot: **174.1 MiB** BF16, or **~93 MiB** with FP8 SWA KV) |

**SSD Cache Economics on Apple M5 Max (4 TB Apple Fabric NVMe, ~6–7 GB/s sequential read, 760 GiB free):**
- **Total payload for a 16K prefix hit from SSD:** `174 MiB` ring snapshot + `512 MiB` full-attn blocks = **686 MiB** (BF16) or **349 MiB** (FP8 KV).
- **Expected SSD load time (`pread` with `F_NOCACHE` on 4–8 parallel I/O threads, or `MTLIOCommandQueue`):**
  - BF16 KV: `686 MiB / 6.0 GB/s ≈ 114 ms` (+ ~40 ms suffix prefill for turn-2 user prompt) → **~0.16 s SSD-cached TTFT at 16K** (vs 5.4–6.9 s cold = **35–43× speedup!**).
  - FP8 KV: `349 MiB / 6.0 GB/s ≈ 58 ms` → **~0.10 s SSD-cached TTFT at 16K**!
- **Bitwise Prefix Reuse Guard (Lesson from `intarsiaml` `chat-reuse.md`):**
  - When the uncached suffix length `rem` falls below the fast prefill kernel threshold (e.g., `rem < 17` rows when decode/verify uses row-exact kernels and prefill uses NAX tiles), back off the resume cursor by `17 - rem` tokens within the `m=16` ring margin so the suffix always runs through the exact same prefill kernels as a cold pass → **bitwise-identical multi-turn chat output**!
- **Unified Memory Hygiene:** Always open SSD cache files with `fcntl(fd, F_NOCACHE, 1)` so reading 10+ GB of cached prefixes never evicts wired 20 GB model weights or triggers macOS memory compression/swap!

---

## 7. Phase 2 Parallel Swarm Blueprint (7 Workers, Zero File Collisions)

### Step 0 (Coordinator / Architect Pre-Fan-Out Lock, ~15 min)
Before spawning Phase 2 implementation workers, freeze the minimal public C++20 interfaces in `include/dynamo/`:
- `include/dynamo/types.hpp` — `DType`, `ModelConfig`, `SamplingParams`, `SpecConfig`, `RequestMetrics`
- `include/dynamo/metal_ctx.hpp` — `MetalDevice`, `MetalBuffer`, `MetalCommandStream`, `MemoryArena`
- `include/dynamo/kernels.hpp` — typed dispatch structs & C++ entry points for every Metal kernel family
- `include/dynamo/kv_cache.hpp` — `KVPagedPool`, `RingSnapshot`, `RadixCache`, `PrefixMatch`
- `include/dynamo/engine.hpp` — `Engine` submit/step/stream interface + `PromptLogprobsResult` + `PrometheusSnapshot`
- `include/dynamo/tokenizer.hpp` — `Tokenizer`, `ChatTemplate`, `ReasoningStreamParser`, `JsonSchemaConstrainedMask`

### Parallel Worker Ownership Table (Zero Overlapping Files)

| Worker Role | Owned Directory / Files (Exclusive Write Scope) | Deliverable & Unit Test Gate |
|---|---|---|
| **1. `metal-runtime`** | `CMakeLists.txt`, `cmake/Metal4.cmake`, `src/metal/{device.mm, command_stream.mm, memory_arena.mm, residency.mm}`, `tests/test_metal_runtime.mm` | Clean CMake build with `xcrun --sdk macosx`, offline `-std=metal4.0` `.metallib` build pipeline, `MTL4CommandQueue`/`MTL4CommandBuffer`/`MTL4ArgumentTable` wrapper, `mmap` `newBufferWithBytesNoCopy` + startup wiring touch, unified-memory ring buffer + `MTLSharedEvent`. |
| **2. `kernels-moe-gemm`** | `shaders/{common.metal, nvfp4_moe.metal, mxfp8_moe.metal, nax_gemm.metal, dense_proj.metal, lm_head_screen.metal}`, `src/kernels/moe_dispatch.mm`, `tests/test_kernels_moe.mm` | Bitwise-exact 1-row NVFP4/MXFP8 decode experts, K-row NAX `mpp::tensor_ops` prefill/verify MoE + dense GEMMs, P12/BF16 `in_proj`/`wo`, exact FP8-screened `lm_head`. Verified vs FP32 CPU reference on real shapes. |
| **3. `kernels-attn-loop`** | `shaders/{attn_decode.metal, attn_prefill_nax.metal, short_conv.metal, attnres_blend.metal, router_norm.metal}`, `src/kernels/attn_dispatch.mm`, `tests/test_kernels_attn.mm` | Fused `InkRoute` (router GEMV + top-8 norm), fused `AttnRes` + `ConvMix` + `RMSNorm` controller kernels (slashing `intarsiaml`'s 246 dispatches down toward <100!), fused decode attention with preloaded `relproj` + sinks + SWA/full masks, NAX flash prefill attention. |
| **4. `model-and-dspark`** | `src/model/{config.cpp, weights_mmap.mm, inkling_graph.cpp, dspark_drafter.cpp, sampler.mm}`, `shaders/{dspark_ops.metal, sampler.metal}`, `tests/test_model_forward.cpp` | Full 48-pass `inkling2_loop` forward graph (prefill, 1-row decode, K+1 verify, batched decode, `prompt_logprobs` extraction), DSpark MTP7 drafter (`HcPre`, local/ctx attention, folded Markov head, adaptive `cut=0.5` / `k=3..7`), deterministic GPU greedy + Philox Gumbel-max sampler + `logit_bias` + `ignore_eos`. |
| **5. `kv-ssd-cache`** | `src/cache/{kv_pool.cpp, ring_snapshot.cpp, radix_tree.cpp, ssd_store.cpp, scheduler.cpp}`, `tests/test_cache.cpp` | 64-token paged full-attn KV pool, 174 MiB prompt-boundary ring snapshots (SWA + convs), BLAKE3 radix prefix tree, `F_NOCACHE` multi-threaded NVMe SSD tier with LRU eviction, `min_pass_rows >= 17` alignment backoff, continuous batching scheduler (`max_batch=16`, `busy_chunk=2048`). |
| **6. `server-and-tokenizer`** | `src/tokenizer/{tiktoken.cpp, chat_template.cpp, reasoning_parser.cpp, json_grammar.cpp}`, `src/server/{http_server.cpp, openai_api.cpp, metrics.cpp}`, `src/main_serve.cpp`, `tests/test_server_contract.cpp` | Exact C++20 Inkling tiktoken + Jinja chat template (`reasoning_effort`, tool calls), streaming `<\|content_thinking\|>`/`<\|content_text\|>`/tool parser, JSON-schema constrained decoding, `TCP_NODELAY` SSE server implementing §4 (`/v1/chat/completions`, `/v1/completions` w/ `prompt_logprobs`, `/v1/models`, `/health`, `/metrics`, `/slots`, `/server_info`). |
| **7. `packer-and-bench`** | `tools/{pyproject.toml, pack_weights.py, verify_golden.py, bench_ab.py}`, `scripts/fleetq_bench.sh`, `src/main_bench.cpp` | Python/MLX 0.32.4 offline `.dynamo` weight packer (NVFP4/MXFP8 swizzle, `relproj` transpose, P12/FP8 screen, DSpark Markov fold), G2/G3 KL21 golden comparator vs `reference-impl/golden/`, `macmon`-logged ABBA power-mode-aware benchmark driver, and `localeval` integration scripts. |

### Repository Layout

```text
./
├── CMakeLists.txt
├── cmake/Metal4.cmake
├── include/dynamo/           # Frozen Step-0 shared C++20 contracts (read-only during fan-out)
│   ├── types.hpp
│   ├── metal_ctx.hpp
│   ├── kernels.hpp
│   ├── kv_cache.hpp
│   ├── engine.hpp
│   └── tokenizer.hpp
├── shaders/                  # Offline-compiled Metal 4.0 (.metal -> .air -> dynamo.metallib)
├── src/
│   ├── metal/                # Worker 1: MTL4 device, queues, arenas, residency
│   ├── kernels/              # Workers 2 & 3: typed Obj-C++ kernel dispatch wrappers
│   ├── model/                # Worker 4: inkling2_loop graph, DSpark MTP7, GPU sampler
│   ├── cache/                # Worker 5: paged KV, ring snapshots, SSD radix store, scheduler
│   ├── tokenizer/            # Worker 6: native tiktoken, Inkling template, reasoning/JSON grammar
│   ├── server/               # Worker 6: HTTP/SSE server, OpenAI API, Prometheus /metrics
│   ├── main_serve.cpp        # Worker 6: dynamo-serve entrypoint
│   └── main_bench.cpp        # Worker 7: dynamo-bench CLI (paired ABBA + profile mode)
├── tools/                    # Worker 7: Python/uv/MLX 0.32.4 offline weight packer & golden verifier
├── scripts/                  # Worker 7: fleetq-safe build, gate, and localeval runners
├── tests/                    # Per-module unit tests (CPU + Metal tiny fixtures)
└── docs/research/            # Phase 1 architecture, model spec, SOTA Metal 4, quant/spec specs
```

---

## 8. Phase 2 → Phase 3 Verification & Launch Gates

1. **Gate 0 (CPU-only, `endor --load cpu`):** Clean CMake + Metal 4.0 `.metallib` build; C++ tokenizer matches HF `AutoTokenizer` on 100/100 chat/tool/effort fixtures; fake-engine HTTP contract tests pass `localeval` client suite (`probe`, `speed`, `accuracy`, `metrics`, `slots`).
2. **Gate 1 (Tiny Metal correctness, `endor --exclusive --expect 5`):** All kernel unit tests pass vs FP32 CPU reference; tiny `inkling2_loop` rollback & multi-turn ring-snapshot tests pass bitwise.
3. **Gate 2 (Real-Model Accuracy, `endor --exclusive --expect 15`):** G2 short & long KL21 vs `reference-impl/golden/inkling*-vllm-*-top20.safetensors` **≤ 3.5e-3** (limit 4e-3 / 6e-3); greedy IDs with DSpark spec ON == spec OFF across 143 / 1K / 4K / 16K prompts; multi-turn RAM + SSD cached output == cold prefill bitwise.
4. **Gate 3 (Full `localeval` Suite & Leaderboard Run, `endor --exclusive --expect 30`):**
   - `uv run localeval suite --url http://127.0.0.1:8098/v1 --model inkling-2-mini --tier quick --lane plain` (and `--lane spec:dspark`) with zero spread rejections, `idle_check: "metrics"`, `lane-counters` claimed, and `macmon` burst/sustained log attached.
   - `uv run localeval accuracy` against `spark2` vLLM reference (`acc-short`, `acc-long`, `acc-4k`).
   - Quality confirmation: `gsm8k` (n=200+), `mmlu` (`8×10`), `ifeval` (n=25) confirming parity with `spark2` vLLM (GSM8K ≥ 0.96, MMLU ≥ 0.93, IFEval ≥ 0.92).
