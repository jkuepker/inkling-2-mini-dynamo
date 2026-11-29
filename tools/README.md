# `dynamo-tools` — Offline Weight Packing, Quantization & Verification Toolkit

CPU-only Python/NumPy/Safetensors reference and binary `.dynamo` bundle emitter matching `include/dynamo/format.hpp`.

## Modules
- `tools/dtypes.py`: IEEE BF16 (RNE), OCP FP8 E4M3fn (`f32_to_fp8_e4m3`), UE8M0, NVFP4 E2M1 + `fouroversix_mae` block-16 quantization.
- `tools/p12_codec.py`: 100% lossless 12-bit BF16 P12 packer/unpacker (`12.016 bpw` typical, plane A/B + sorted escape list).
- `tools/head_screen.py`: Exact FP8 `HeadScreen` matrix builder and rigorous `f64->ceil(f32)` Cauchy-Schwarz error bounds (`beta [V]`).
- `tools/nvfp4_repack.py`: `w13` de-interleaving (`gate | up`), `moe_repack_rows` warp-step coalescing, `(amax * 2688 / den) / 2688` exact ULP global scales, hot-expert permutation, `relproj` transpose, `sconv` lag-major conversion.
- `tools/quant_attn.py`: Tier 2a per-row FP8 E4M3 `[q|r|gate|sink]` quantizer + Tier 2b AWQ norm folding, 3-pass pooled Hessian, and mixed NVFP4+FP8 attention.
- `tools/dspark_pack.py`: DSpark Markov head folding (`unembed @ hidden_out`), RNN split, top-64 candidate-only rollout check, and Q4/NVFP4 DSpark + draft `lm_head` sidecar builder.
- `tools/pack_weights.py`: Streaming 16 KiB-aligned `.dynamo` v1 binary packer CLI (`--inspect-checkpoint`, `--tier native|p12|fp8_attn|turbo`, `--draft-tier bf16|fp8|nvfp4_sidecar`, `--head-screen/--no-head-screen`).
- `tools/verify_golden.py`: Teacher-forced KL21, top-1/top-5 overlap & confident-miss gate verifier against top-20 golden `.safetensors` (`--gate g2|g3`, supports HTTP `/v1/completions` and offline `dynamo-bench --mode golden-dump` outputs; set `DYNAMO_GOLDEN_DIR` or `--golden-dir`).
- `tools/bench_ab.py`: Within-process paired ABBA comparator (drops cycle 0 warmup, geometric mean + 95% t-CI) & `macmon pipe -i 250` 140 W power-budget telemetry parser (burst vs sustained clamped prefill).
- `tools/pack_dflash.py`: Offline pre-quantized INT8/INT4 `DFlash2` weight packer for sub-second server startup.
- `scripts/fleetq_bench.sh`: Build, G0, ABBA speed, KL21 accuracy & `localeval` runner (direct local execution by default; optional `USE_FLEETQ=1` support).
- `src/main_bench.cpp`: Native C++20 `dynamo-bench` binary (`--mode info|speed|golden-dump|ssd-bench|g0`).

## CPU-Only Unit Tests
```bash
PYTHONPATH=. python3 -m unittest discover -s tools/tests -v
```
