# AGENTS.md — `inkling-2-mini-dynamo`

Ground-up macOS Metal 4 / NAX inference engine for `thinkingmachines/Inkling-2-Mini` (`inkling2_loop`) on Apple Silicon (M5 Max).

## Architecture & Build Rules

1. **Pure Native Runtime (`dynamo-serve`, `dynamo-bench`):**
   - Pure C++20 / Objective-C++20 (`.mm` with ARC) + offline-compiled Metal 4.0 (`.metallib` + `mpp::tensor_ops` NAX). Zero Python, zero MLX, zero GC in the serving hot path.
   - **Offline Tooling (`tools/`):** Python 3.11+ (`numpy`, `safetensors`, optional `mlx`) for offline `.dynamo` weight repacking, P12 / HeadScreen / AWQ+GPTQ / DSpark / DFlash2 quantization, and KL21 golden verification.
2. **SDK & Metal 4 Build Rule:**
   - **ALWAYS** resolve the macOS SDK and Metal tools via `xcrun --sdk macosx` (never bare `xcrun --show-sdk-version`, which can resolve a stale CommandLineTools SDK path outside `Xcode.app`).
   - Build via CMake with Unix Makefiles (`cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j$(sysctl -n hw.ncpu)`).
   - Metal 4 NAX operand rule (`MPPTensorOpsMatMul2d.h`): `bfloat` pairs with `bfloat`/`int8`/`int4`/`int2`, **not** `fp4_e2m1`/`fp8_e4m3` (which pair only with `half`/`fp4`/`fp8` with safe range guards `<= 65504`).
3. **Thermal & Power-Budget Benchmarking:**
   - Apple M5 Max on a 140 W power adapter bursts at `~1617 MHz` after `>= 45 s` idle and clamps to `~1269–1464 MHz` under sustained heavy prefill. Always log `macmon pipe -i 250` on speed runs, use within-process paired ABBA (dropping cycle 0) for `< 5%` kernel A/Bs, and report burst vs sustained prefill separately.

## Module Layout

- **`include/dynamo/*.hpp` + `CMakeLists.txt` + `cmake/`:** Public headers and auto-discovering build definitions (`src/<module>/*.{cpp,mm,c}`, `shaders/*.metal`, `tests/test_*.{cpp,mm}`).
- **Disjoint modules:**
  1. `metal-runtime`: `src/metal/`, `tests/test_metal_runtime.mm`
  2. `kernels-moe-gemm`: `shaders/{common,nvfp4_moe,mxfp8_moe,nax_gemm,dense_proj,lm_head_screen}.metal`, `src/kernels/moe_dispatch.{hpp,mm}`, `tests/test_kernels_moe.mm`
  3. `kernels-attn-loop`: `shaders/{attn_decode,attn_prefill_nax,short_conv,attnres_blend,router_norm}.metal`, `src/kernels/attn_dispatch.{hpp,mm}`, `tests/test_kernels_attn.mm`
  4. `model-and-spec`: `src/model/`, `shaders/{dspark_ops,dflash_ops,sampler}.metal`, `tests/test_model_forward.cpp`
  5. `kv-ssd-cache`: `src/cache/`, `tests/test_cache.cpp`
  6. `server-and-tokenizer`: `src/tokenizer/`, `src/server/`, `src/main_serve.cpp`, `tests/test_server_contract.cpp`
  7. `packer-and-bench`: `tools/`, `scripts/`, `src/main_bench.cpp`

## Verification Gates

- **G0 (Rows-exact / Kernel Unit Tests):** Bitwise P12 (`R=1..8`), exact NVFP4 `(amax*2688/den)/2688` ULP, exact FP8 `HeadScreen` (`C_cap=64`), mandatory `30*tanh(x/30)` softcap before `T>0` sampling, zero-bias Mode B (`norm(max(0, p-q))`), `0`-bit-diff tree verification (`R=12`), and `min_pass_rows >= 17` bitwise prefix backoff.
- **G2/G3 Accuracy:** Validate against reference top-20 golden logits (`G2`: short `<= 4e-3`, long `<= 6e-3`; `G3`: short `<= 1.05e-2`, long `<= 1.65e-2`).
- **OpenAI & Prometheus Contract:** Emit `vllm:*` compatible `/metrics` gauges & conditional `vllm:spec_decode_*` counters (omitted when spec is off) + `dynamo_*`, explicit `cached_tokens` in `usage`, `max_model_len` in `/v1/models`, and `/v1/completions` `prompt_logprobs` on raw token-id prompts.
