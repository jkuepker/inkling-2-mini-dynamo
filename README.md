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

### Head-to-Head Engine Comparison (Nov 29–Dec 2, 2026 · Same Machine · 64K BF16 KV)

All five engines were benchmarked on the **same Apple M5 Max (18-Core CPU / 40-Core GPU NAX / 128 GB Unified Memory)** with **64K BF16 KV cache** (`32 KiB/token`: `512 MiB` @ 16K, `2.0 GiB` @ 64K), 45–90s idle thermal cooldowns, `macmon` clock telemetry, and identical streamed OpenAI HTTP workloads (`128..16K` nonce-prefixed cold prompts × 256 output tokens × 3 reps + warmup, `c=4` & `c=16` concurrent streams, plus pinned 25-problem `GSM8K` real-prompt decode & accuracy). Every engine ran its latest release and fastest supported native speculative decoder on `inkling2_loop`:

| Engine (Version · Weights · Spec) | Size | `GSM8K-25` Decode *(Score · TTFT)* | Sweep Decode `128 / 1K / 4K / 16K` *(Peak)* | Cold Prefill `1K / 4K / 16K` *(Marg)* | `c=4` / `c=16` Agg |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `llama.cpp b12849` *(IQ4_NL · plain)* | `17.6 GB` | `42.5 tok/s` *(`96%` · `3.07 s`)* | `48.1 / 46.8 / 43.1 / 39.0` *(`61.8`)* | `418 / 218 / 134` *(`464`)* | `19.7 / 34.9 tok/s` |
| `MTPLX v2.13.3` *(Opt Speed · DSpark)* | `17.2 GB` | `107.4 tok/s` *(`96%` · `0.43 s`)* | `78.8 / 81.1 / 88.0 / 74.9` *(`145.6`)* | `1,559 / 2,072 / 2,213` *(`2,329`)* | `66.3 / 68.3 tok/s` |
| `mlx-serve v26.11.4` *(oQ4e · DSpark)* | `16.9 GB` | `105.0 tok/s` *(`96%` · `0.45 s`)* | `98.1 / 81.2 / 60.8 / 48.4` *(`172.4`)* | `2,548 / 3,084 / 1,774` *(`4,265`)* | `82.5 / 121.4 tok/s` |
| `oMLX v0.8.4` *(oQ4e · DSpark)* | `16.9 GB` | `107.2 tok/s` *(`96%` · `0.37 s`)* | `97.4 / 77.8 / 91.3 / 77.0` *(`142.9`)* | `2,063 / 2,389 / 2,470` *(`3,068`)* | `77.5 / 131.9 tok/s` |
| **Dynamo `exl3` `v0.6.0`** *(2.49 bpw · `R≤64` NAX + Zero-KV Attn)*¶ | **`9.69 GB`** | `118.4 tok/s` *(`96%` · `0.28 s`)* | `112.6 / 96.9 / 102.2 / 81.7` *(`163.1`)* | `2,971 / 3,210 / 2,696` *(`4,607`)*¶ | `120.7 / 208.9 tok/s`¶ |
| **Dynamo `exl3` `v0.7.0`** *(2.49 bpw · Fast-Math EXL3 NAX + Intra-TG GQA-3)*★ | **`9.69 GB`** | `132.4 tok/s` *(`96%` · `0.20 s`)* | `108.0 / 110.7 / 98.8 / 91.0` *(`171.4`)* | `3,203 / 3,865 / 3,539` *(**`5,262`**)*★ | `141.2 / 253.6 tok/s`★ |
| **Dynamo `exl3` `v0.8.0`** *(2.49 bpw · 8-SG UnionOpt + Hybrid Reg-GEMV/NAX)*✦ | **`9.69 GB`** | **`153.8 tok/s`** *(`96%` · **`0.20 s`**)* | `127.3 /` **`118.5`** `/ 108.2 / 94.6` *(`197.7`)* | `3,425 / 3,826 / 3,556` *(`4,717`)*✦ | **`201.3`** `/` **`315.1 tok/s`**✦ |
| **Dynamo `exl3` `v0.9.0`** *(2.49 bpw · FP8 Dense Static-Slice + Fast-Batch `-57d`)*◆ | **`9.69 GB`** | `150.3 tok/s` *(`96%` · `0.20 s`)* | `125.0 / 115.3 / 115.9 / 100.2` *(`179.4`)* | `3,446 / 3,893 / 3,549` *(`4,839`)*◆ | `184.6 / 311.0 tok/s`◆ |
| **Dynamo `exl3` `v0.10.0`** *(2.49 bpw · `DqBf128x128` + Fused Had `-48d` + Exact NAX Full)*❖ | **`9.69 GB`** | `145.9 tok/s` *(`96%` · `0.20 s`)* | `129.3 / 116.7 / 120.9 / 106.3` *(`180.5` / `218.5` max)* | `3,412 / 4,035 / 3,313` *(`4,737`)*❖ | `179.4 / 294.9 tok/s`❖ |
| **Dynamo `exl3` `v0.11.0`** *(2.49 bpw · `BM=128` EXL3 MoE + `4864` Packed + Exact-Rows)*✧ | **`9.69 GB`** | `160.0 tok/s` *(`96%` · **`0.18 s`**)* | `128.1 / 123.6 / 121.7 / 107.6` *(`194.0` / `249.8` max)* | `3,782 / 4,683 /` **`4,194`** *(`5,419`)*✧ | **`216.0`** `/` **`350.1 tok/s`**✧ |
| **Dynamo `exl3` `v0.12.0`** *(2.49 bpw · Fused Had128 `192d` + Exact `R=1..8` + Batch NAX)*✵ | **`9.69 GB`** | `147.8 tok/s` *(`96%` · `0.19 s`)* | `128.4 / 122.0 / 112.4 / 108.0` *(`179.9` / `199.0` max)* | `3,729 / 4,293 / 3,497` *(`5,331`)*✵ | `184.0 / 324.2 tok/s`✵ |
| **Dynamo `exl3` `v0.13.0`** *(2.49 bpw · `1.38×` B=16 MoE + `98d` R=5..8 + `1.35×` NAX Attn)*⚡ | **`9.69 GB`** | `164.1 tok/s` *(`96%` · **`0.17 s`**)* | `135.1 /` **`138.1`** `/ 116.0 / 123.0` *(**`254.8`** `/ 293.1` max)* | `3,823 / 4,426 / 3,997` *(`5,195`)*⚡ | `209.8 /` **`370.7 tok/s`**⚡ |
| **Dynamo `p12` `v0.2.0`** *(100% Lossless · stock DFlash2)* | `19.4 GB` | `137.5 tok/s` *(`96%` · `0.25 s`)* | `97.1 / 101.9 / 97.4 / 87.0` *(`159.9`)* | `2,366 / 2,283 / 2,125` *(`3,071`)* | `115.3 / 171.9 tok/s` |
| **Dynamo `p12` `v0.9.0`** *(100% Lossless · P12 NAX + 0-Bit MXFP8 UnionOpt/HybR4)*◆ | `19.4 GB` | `138.1 tok/s` *(`96%` · `0.20 s`)* | `112.9 / 101.8 / 100.3 / 94.2` *(`183.0` / `266.8` max)* | `3,494 / 4,115 / 3,727` *(`5,281`)*◆ | `164.6 / 292.3 tok/s`◆ |
| **Dynamo `p12` `v0.10.0`** *(100% Lossless · `W_o 128×128` + Exact NAX Full + Zero-Stall Snaps)*❖ | `19.4 GB` | `139.7 tok/s` *(`96%` · `0.20 s`)* | `115.7 / 99.8 / 110.8 / 98.8` *(`179.1` / `213.2` max)* | `3,443 / 4,239 / 3,667` *(`5,051`)*❖ | `165.5 / 289.9 tok/s`❖ |
| **Dynamo `p12` `v0.11.0`** *(100% Lossless · `MxDgM128` + SWA/Full NAX + `4864` Packed)*✧ | `19.4 GB` | `147.0 tok/s` *(`96%` · `0.19 s`)* | `123.3 / 110.6 / 130.4 / 113.8` *(`220.0` / `318.3` max)* | `3,706 / 4,500 / 4,107` *(`5,540`)*✧ | `194.5 / 317.2 tok/s`✧ |
| **Dynamo `p12` `v0.12.0`** *(100% Lossless · `InProj DqBf128x128` + Exact `R=1..8` + Packed Attn)*✵ | `19.4 GB` | `142.1 tok/s` *(`96%` · `0.20 s`)* | `122.3 / 110.2 /` **`137.7`** `/ 109.8` *(`184.8` / `197.9` max)* | `3,592 / 4,290 / 3,970` *(`5,275`)*✵ | `173.2 / 314.8 tok/s`✵ |
| **Dynamo `p12` `v0.13.0`** *(100% Lossless · `288→144d` MXFP8 Batch + `1.35×` BF16 NAX)*⚡ | `19.4 GB` | `150.4 tok/s` *(`96%` · `0.19 s`)* | `113.2 / 109.0 / 122.5 / 113.1` *(`200.5` / `250.7` max)* | `3,682 / 4,410 / 4,178` *(`5,494`)*⚡ | `178.0 / 325.6 tok/s`⚡ |
| **Dynamo `turbo-v4`** *(G3 · stock DFlash2)* | `17.7 GB` | `144.0 tok/s` *(`96%` · `0.25 s`)* | `117.3 / 109.6 / 100.0 / 89.0` *(`194.3`)* | `2,248 / 2,250 / 2,136` *(`2,781`)* | `118.2 / 175.5 tok/s` |
| **Dynamo `turbo-v4` `v0.2.1`** *(G3 · QAT DF2 32K)*† | `17.7 GB` | `130.4 tok/s` *(`96%` · `0.29 s`)* | `125.4 / 112.3 / 104.1 / 98.0` *(`179.8`)* | `3,141 / 3,232 / 2,779` *(`4,634`)*† | `110.4 / 172.1 tok/s` |
| **Dynamo `turbo-v5` `v0.2.1`** *(24/24 NVFP4 · QAT DF2 INT8)* | `16.2 GB` | `140.3 tok/s` *(**`100%`** · `0.27 s`)* | `125.2 / 115.0 / 103.8 / 100.4` *(`186.3`)* | `3,215 / 3,540 / 3,263` *(`4,763`)* | `133.8 / 199.2 tok/s` |
| **Dynamo `turbo-v5` `v0.5.0`** *(24/24 NVFP4 · `R≤32` Batch Spec + `mr` GQA-3)* | `16.2 GB` | `136.8 tok/s` *(**`100%`** · `0.27 s`)* | `121.6 / 114.0 / 107.9 / 97.3` *(`195.5`)* | `3,160 / 3,745 / 3,002` *(`4,620`)* | `156.2 / 231.5 tok/s` |
| **Dynamo `turbo-v5` `v0.6.0`** *(24/24 NVFP4 · `BM=128` MoE + Zero-KV Attn + `R≤64` Batch)*¶ | `16.2 GB` | `134.4 tok/s` *(`96%` · `0.22 s`)* | `126.8 / 113.6 / 110.6 / 102.1` *(`194.1`)* | `3,480 / 3,793 / 3,022` *(`5,231`)*¶ | `154.4 / 247.9 tok/s`¶ |
| **Dynamo `turbo-v5` `v0.7.0`** *(24/24 NVFP4 · Intra-TG NAX GQA-3 + Half NVFP4 MoE + Split-K Loop)*★ | `16.2 GB` | `141.2 tok/s` *(`96%` · `0.23 s`)* | `127.3 / 113.4 / 109.4 / 100.3` *(`207.7`)* | `3,404 / 3,943 / 3,353` *(`4,978`)*★ | `165.6 / 296.9 tok/s`★ |
| **Dynamo `turbo-v5` `v0.8.0`** *(24/24 NVFP4 · Fused Prefill Loop/ConvMix + `BN=64` Batch + `R=1 Ztg128`)*✦ | `16.2 GB` | `144.6 tok/s` *(`96%` · `0.20 s`)* | `128.9 / 116.8 / 115.0 / 103.7` *(`196.2` / `288.5` max)* | `3,574 / 4,098 / 3,798` *(`5,225`)*✦ | `183.5 / 308.0 tok/s`✦ |
| **Dynamo `turbo-v5` `v0.9.0`** *(24/24 NVFP4 · `M64R6v3` + FP8 Dense + Prefill/R4/DFlash2 Fusion)*◆ | `16.2 GB` | `145.8 tok/s` *(`96%` · `0.20 s`)* | `122.6 / 117.9 / 110.1 / 104.4` *(`181.8` / `252.7` max)* | `3,604 / 4,127 / 3,809` *(`5,357`)*◆ | `183.3 / 311.2 tok/s`◆ |
| **Dynamo `turbo-v5` `v0.10.0`** *(24/24 NVFP4 · `W_o 128×128` + Exact NAX Full + Zero-Stall Snaps + 4-SG Dense)*❖ | `16.2 GB` | `151.1 tok/s` *(`96%` · **`0.18 s`**)* | `132.3 / 116.3 / 117.3 / 118.3` *(`190.2` / `219.0` max)* | `3,709 / 4,644 / 3,781` *(`5,389`)*❖ | `183.9 / 316.6 tok/s`❖ |
| **Dynamo `turbo-v5` `v0.11.0`** *(24/24 NVFP4 · `BM=128` Swz + `R≥10` + SWA NAX + `4864` Packed + `ctrl_bf16`)*✧ | `16.2 GB` | **`164.7 tok/s`** *(`96%` · `0.19 s`)* | `134.5 /` **`126.5`** `/ 116.6 / 123.0` *(`204.5` / `253.6` max)* | **`3,840`** `/` **`4,846`** `/ 4,145` *(`5,596`)*✧ | `198.4 / 336.2 tok/s`✧ |
| **Dynamo `turbo-v5` `v0.12.0`** *(24/24 NVFP4 · Exact `R=1..8` Dense/MoE + Packed Attn `384→96d` + Batch NAX)*✵ | `16.2 GB` | `148.8 tok/s` *(`96%` · `0.21 s`)* | `135.3 / 122.5 / 119.6 /` **`126.3`** *(`235.0` / `264.3` max)* | `3,810 / 4,282 / 3,689` *(`5,609`)*✵ | `178.1 / 304.1 tok/s`✵ |
| **Dynamo `turbo-v5` `v0.13.0`** *(24/24 NVFP4 · `98d` R=2..8 + `V013R6Sb8Adp` + `1.35×` NAX + `-99d` Packed)*⚡ | `16.2 GB` | **`166.4 tok/s`** *(`96%` · `0.18 s`)* | **`141.7`** `/ 133.7 / 120.9 / 115.9` *(`223.0` / `246.3` max)* | **`3,854`** `/ 4,821 / 4,170` *(**`5,702`**)*⚡ | `198.7 / 343.6 tok/s`⚡ |

- **`v0.13.0` Breaking `370+ tok/s` `c=16` (`3.05×` `mlx-serve` in `9.69 GB` EXL3), `348.6 tok/s` `WHT-Q4` `c=16` (`+8.2%`), `166.4` `GSM8K-25`, `141.7` `128` Decode, `4,308` 16K & `106.5` 32K (`3da040b`):**
  - **Three Major Kernel & Graph Upgrades (`2450538`, `47f4df0`, `50ee636`, merged cleanly in `3da040b` with 0 warnings):**
    - **Lane 1 (`2450538`):** **EXL3 `B=16` `V013Bn64x2R3G8`** (36-TG/expert `BN=64` 8 KiB DB `SWZ32` + LPT + AGX `ulong` funnel decode: **`~1.38×`** `B=16`, **`~1.27×`** `B=4`, prefill `M128N64OvlGx8` **`~1.04×`** `-30 ms/wave`, `R=5..8` `145→98d` `1.054×`); **NVFP4 `B=16` `V013R6Sb8Adp`** (`8/8` wins up to `1.068×`), `R=1` `NvV013P1` (`1.044–1.084×`), `R=2..8` `V013NoSplitR4` (`145→98d`, `0`-bit-diff), `R=1` dense (`1.048–1.231×`), `B=4` 4-SG `wo/in_proj` (`16/16` wins `1.09–1.24×`), prefill NVFP4 split `in_proj` (`172→117d`, `-55d`), **MXFP8 `V013DgM32Fc`** (`288→144d`, `8/8` wins), `lm_head` `R=5..47` (`1.04–1.102×`), and `HeadScreen V013Sh` (`567 GB/s`, `0`-bit-diff).
    - **Lane 2 (`47f4df0`):** VGPR-diet `32-warp/core` **`WHT-Q4` Batch NAX** (`B=16` `1.29–1.35×`, `B=4` `1.13–1.20×`, live `B=16` `attn = 7.96 ms` = **`2.45×` faster than `v0.11.0`**!) & `c=1 32K` (`1.13–1.20×`); **14 exact-rows BF16 `c=1` NAX kernels** (`4K` `1.27–1.35×`, `16K` `1.23–1.34×`, `32K` `1.15–1.28×`, strict `0`-bit-diff `R=1==R=2..16`); BF16 batch `B=4 R=1` Split-K (`1.34×`) & `B=16 m5` (`1.06×`); and **0-bit-exact Packed Prefill Full `pos0>0` FP32** (`96→24d`, `1.42×` BF16 / `1.25×` WHT-Q4).
    - **Lane 3 (`50ee636`):** Fast-batch `R<=4` dispatch collapse (`B=2 -0.58 ms`, `B=4 -0.39 ms / -94d`, `0`-diff); `DFlash2` `nvfp4_g16` fusion (`B=1 1.31 ms`, `attn 223→116 µs`, `B=1/4/16` `-17..-44 µs`); and packed prefill `mr` fusion (`144→96d`, `-48d`, combined `-99d` per wave: `817→715d`, `911.6 ms` = `5,151 tok/s` native packed `T=4696`!).
  - **Official Cool-Chassis `v0.13.0` `localeval` Sweeps (`macmon` `1,480–1,615 MHz` med, 0 sustained regressions, 8 `faster` verdicts vs `v0.11.0`):**
    - **`9.69 GB` EXL3 (`20261202-012017`, `1,561 MHz` med):** Shatters **`c=16 = 370.7 tok/s`** (**`3.05×` `mlx-serve`**, **`10.62×` `llama.cpp`**, **`+20.6 tok/s` / `+5.9%` over `v0.11.0`** — first ever `>3×` `mlx-serve`!), **`1K` decode `138.1 tok/s` (`+11.7%` `faster`, `254.8` peak `+31.3%` `faster`, `293.1` max)**, **`16K` decode `123.0 tok/s` (`+14.3%` `faster`, `282.3` max peak)**, `128 = 135.1` (`155.8` max), `4K = 4,426` (`4,688` burst), `c=4 = 209.8`, and **`GSM8K-25` (`20261202-012116`) = `0.960 @ 164.1 tok/s` (`0.17 s` TTFT!)**.
    - **`turbo-v5` `WHT-Q4` (`20261202-012704`, `1,480 MHz` med, `3.5×` KV):** All-time records on every row — **`4K = 4,800 tok/s` (`0.08%` spread, `0.86 s` TTFT) / `120.4` dec (`+10.7%` `faster`)**, **`16K = 4,308 tok/s` (`4,378` burst, `4,165` marg, `2.43×` BF16 `mlx-serve` — new all-time 16K prefill record!) / `115.7` dec**, **`32K = 3,845 tok/s` (`8.67 s` med / `8.48 s` burst, `3,482` marg) / `106.5 tok/s` cold 32K decode (`115.6` max — new all-time 32K decode record!)**, **`c=4 = 193.0` (`+7.0%`)**, and **`c=16 = 348.6 tok/s` (`+8.2%` vs `v0.11.0`, `2.87×` BF16 `mlx-serve` — now faster than BF16 `turbo-v5`!)**.
    - **`turbo-v5` BF16 (`20261202-011654`, `1,614 MHz` med):** All-time **`128` decode = `141.7 tok/s` (`223.0` peak `+16.9%` `faster`, `246.3` max)**, **`1K` `3,854` (`5,702` marginal — all-time record!) / `133.7` dec (`140.3` max)**, `4K = 4,821` (`4,876` burst, `0.85 s` TTFT) / `120.9`, `16K = 4,170` (`4,522` burst, `3.63 s`!) / `115.9`, `c=4 = 198.7`, **`c=16 = 343.6 tok/s` (`2.83×` `mlx-serve`; live `T=1.0` Mode B `B=16 = 768.0 tok/s`!)**, and **ALL-TIME `GSM8K-25` record (`20261202-011754`) = `0.960 @ 166.4 tok/s` (`0.18 s` TTFT)**.
    - **Lossless `p12` (`20261202-012336`, `1,615 MHz` med):** New lossless **`c=16` record = `325.6 tok/s` (`2.68×` `mlx-serve`)**, **`16K` = `4,178 tok/s` (`4,105` marg)**, `4K = 4,410` (`4,807` burst) / `122.5` (`153.8` max), and **new lossless `GSM8K-25` record (`20261202-012439`) = `0.960 @ 150.4 tok/s`**. ⚡All 4 `v0.13.0` sweeps ran cool (`1,480–1,615 MHz` med) with `9/9` live `T=0` bit-exact parity (`3/3` per tier) and 100% bit-exact 3-tier `golden-dump` (`turbo-v5` KL21 `0.008685` `0/364`, `p12` KL21 `0.006762` `0/364`).

- **`v0.12.0` Exact `R=1..8` Dense/MoE, `1.98×` `WHT-Q4` Batch NAX, Packed Multi-Stream Prefill Attn (`384→96d`), & Hybrid Packed Restart — New All-Time 4K (`137.7`) & 16K (`126.3` BF16 / `125.4` `WHT-Q4`) Decode Records (`c9c1c46`):**
  - **Three Major Kernel & Pipeline Upgrades (`ade97ff`, `1a82073`, `71c4629`, `c9c1c46`):**
    - **Lane 1:** Zero-TG 1-step-prefetched exact `R=1..8` `dense_proj` (`0`-bit-diff vs `R=1`: `WoNV` `1.40–1.57×`, `WoFP8` `1.08–1.20×`, `WoP12` `1.05–1.15×`, `IPFP8 4→1d`) & exact `R=2..8` NVFP4 MoE; prefill `in_proj 128×128` (`P12` `-18.4 ms` `1.13×`, `FP8 Half128x128` `57.2 TF/s` `5→3d`); EXL3 fused Had128 prefill (`288→192d`, `T=256..512` `1.10–1.125×`) & fast-batch (`240→192d`, `1.05–1.09×`).
    - **Lane 2 + Graph Wiring:** Wired `AttnDispatcher::encode_attn_decode_batch` & `encode_attn_prefill_nax_batch` directly into `inkling_graph.cpp` — unlocking `1.98×` `WHT-Q4` batch NAX (`B=16 L=1024`: `13.86→7.01 ms`, `B=4`: `1.46×`) + `1.08×` BF16 batch NAX (`B=16`), 0-bit-exact packed multi-stream prefill attention (`384→96d`, `-6.85 ms` @ `pos0=0`, `-21..-47 ms` @ `pos0>0`), `c=1` `WHT-Q4` NAX `1.10–1.79×` (`L=32K R=4/5`: `1.33×`), `R=8` `wo_rt_loop` `1.21×`, and balanced prefill `convmix`/`mix_route` (`-4.6..-6.4 ms`).
    - **Lane 3:** Hybrid packed prefill restart (`rst` `5.53→1.88 ms` `2.94×`, `1198→1102d`, `-16.2 ms/wave`), deferred final-chunk `DFlash2` prefill ingest + overlapped `capture_prompt_snapshot` (`c=1` 4K TTFT `-25.2..-30.7 ms`, `0`-diff), `DFlash2` `B=4/16` opt (`-34..-85 µs`), and fixed `k_batch` tail-stream throttling (`min→max`).
  - **All-Time Decode Records & Clock-Matched ABBA Proof (✵Thermal Note):** All four `v0.12.0` sweeps ran during a warm `~45–47 W` chassis clamp (`macmon` med `1,394–1,559 MHz`, `96.5–98.9 °C` vs `v0.11.0`'s `~69 W / 1,525–1,617 MHz`), clamping sustained `4K/16K/32K` prefill clocks by `-8%` to `-14%`. Even under that clamp, `v0.12.0` shattered **six all-time decode/burst records**: **lossless `p12` 4K decode = `137.7 tok/s` (`149.8` max, `20261201-202603`)**, **`turbo-v5` 16K BF16 decode = `126.3 tok/s` (`2.61×` `mlx-serve`, `132.7` max, `250.3` max peak) & `128` decode = `135.3` & `1K` marginal prefill = `5,609` & `1K` peak = `235.0` (`+19.6%` `faster`, `264.3` max peak, `20261201-200620`)**, **`WHT-Q4` 16K decode = `125.4 tok/s` (`+15.8%` `faster` vs `v0.11.0`, `210.2` peak `+13.7%` `faster`, `2.59×` BF16 `mlx-serve`, `116.4` 4K dec, `4,803` 4K burst, `105.1` / `115.5` max @ 32K, `c=16 = 321.6` at `1,394 MHz`, `20261201-203010`)**, **`exl3` `128` = `128.4` (`146.9` max) & `16K` = `108.0` (`20261201-202157`)**, and live `T=1.0` Mode B **`B=4 = 373.1 tok/s` (`+10.3%` vs `v0.11.0`)** + live `WHT-Q4 B=16` **`292.1 tok/s` (`+25.2%` vs `v0.11.0` warm smoke)**. Matched-clock paired ABBA (`fleetq #14385/#14387`) confirms `v0.12.0` beats `v0.11.0` head-to-head on `4K` prefill (`-25.2 ms` vs no-L3), `turbo-v5` warm `c=16` (`-10.7%` TTFT, `+6.2%` agg), lossless `p12 c=16` (`-4.8%` TTFT, `+3.4%` agg), and `WHT-Q4` decode (`-8.5%`).

- **`v0.11.0` Every Tier Over `4,100 tok/s` @ 16K & Sub-Second @ 4K (`4,846` `turbo-v5`, `4,683` EXL3, `4,500` Lossless `p12`), `350.1 tok/s` `c=16` & `216.0` `c=4` in `9.69 GB` EXL3, `164.7` `GSM8K-25`, & `106.0 tok/s` Cold 32K `WHT-Q4` Decode — 21 Official `faster` Verdicts & Zero Regressions:**
  - **`turbo-v5` `v0.11.0` Zero-Warning All-Time Prefill, 16K Decode, & `GSM8K-25` Crown (`20261201-163919`, `macmon 1,585 MHz` med / `1,617` p90):** Combining `BM=128` XOR-swizzled NVFP4 prefill MoE (`Bf16M128Swz`, `53.9 TF/s`), `R=10..16` cliff elimination (`kNvF16MinR 17→10` + fused `nax_moe_prep_split_f16` + `M64R6v4`), dense `wo_proj DqBf128x128` (`59.2 TF/s`), SWA-1024 + 2-tier Full Exact-Chunk Direct-Device BF16 NAX (`0`-bit-diff `R=1..16`), lossless prefill attention + `LoopDown v5` (`1.51×`), `4864`-cap packed prefill (`-702` disp/wave, `c=16` `6→4` waves), init-time `ctrl_bf16_cache_` (`54 MiB`), solo `deferred_emits_` CPU/GPU overlap, and `DFlash2` `B=1`/`B=16` opt propels `16.2 GB` `turbo-v5` to **`4,846 tok/s` 4K cold HTTP prefill (`4,861` burst, `0.85 s` TTFT, `5,318` marg, `+57.1%` vs `mlx-serve`, `22.2×` `llama.cpp`)**, **`4,145 tok/s` 16K cold prefill (`4,304` burst, `3.82 s` burst / `3.97 s` med TTFT, `3,953` marg `+11.1%` `faster`, `2.34×` `mlx-serve`)**, **`3,840` (`5,596` marg) 1K prefill**, **all-time `128 / 1K / 16K` cold decode (`134.5 / 126.5 / 123.0 tok/s`; `1K` peak `196.5` `+11.5%` `faster`, `16K` peak `204.5` `+12.2%` `faster`, `2.54×` `mlx-serve` @ 16K)**, **`c=4 = 198.4 tok/s` (`+7.9%`)**, **`c=16 = 336.2 tok/s` (`+6.2%`, `2.77×` `mlx-serve`; live `T=1.0` Mode B `B=4 = 338.2`, `B=16 = 717.5 tok/s`!)**, and **ALL-TIME `GSM8K-25` record (`20261201-164020`) = `164.7 tok/s` (`96.0%`, `0.19 s` TTFT)** — with **`0` `localeval` warnings**, `3×` 100% bit-exact `golden-dump` (`top1 = 96.97%`, `0/364` misses, short KL21 `0.008381`), and `3/3` exact `T=0` parity.
  - **`9.69 GB` EXL3 `v0.11.0` Shatters `350+` `c=16`, `216` `c=4`, & `4,683 / 4,194` Prefill — 7 Official `faster` Verdicts (`20261201-164314`, `macmon 1,617 MHz` med):** Adding 0-bit-diff `BM=128` EXL3 prefill MoE (`M128N64K64`, `52.4 TF/s`, `-12.3 ms` @ 2K), `4864` packed prefill, `ctrl_bf16_cache_`, and fixing the pre-existing `R=1 == R=2..16` exact-rows parity (**`3/3` exact `T=0` `off == dflash`**, `9/9` across all 3 tiers!) launches the **`9.69 GB`** `2.49 bpw` build to **THREE ALL-TIME OVERALL RECORDS:** **`c=16 = 350.1 tok/s` (`4.04 s` TTFT, `+18.7%` vs `v0.10.0`, `2.88×` `16.9 GB` `mlx-serve`, `10.03×` `llama.cpp` — first `350+` across any tier or engine!)**, **`c=4 = 216.0 tok/s` (`0.97 s` sub-second TTFT, `+20.4%`, `2.62×` `mlx-serve`)**, and **`16K` BF16 prefill = `4,194 tok/s` (`4,286` burst, `3.92 s` med / `3.83 s` burst TTFT, `+26.6%` `faster`, `4,051` marg `+29.6%` `faster`, `2.36×` `mlx-serve`)** — alongside **`4,683 tok/s` 4K (`0.88 s` TTFT, `+16.1%` `faster`, `5,098` marg `+18.7%` `faster`)**, **`3,782` (`5,419` marg `+14.4%` `faster`) 1K**, `128.1 / 123.6 / 121.7 / 107.6` decode (`1K` peak `194.0` `+28.2%` `faster`, `249.8` max), and **`GSM8K-25` (`20261201-164414`) = `160.0 tok/s` (`96.0%`, `0.18 s` TTFT)**.
  - **100% Bit-Exact Lossless `p12` `v0.11.0` — 6 Official `faster` Verdicts, `4,500 / 4,107` Prefill, & All-Time `130.4 tok/s` 4K Decode (`20261201-164707`, `macmon 1,610 MHz` med):** Adding `BM=128` MXFP8 prefill MoE (`MxDgM128`, `1.26–1.27×`, `52.9 TF/s`, `5→4` disp/layer), SWA/Full Exact-Chunk NAX, and `4864` packed prefill propels **100% lossless `19.4 GB` `p12`** to **`4,500 tok/s` 4K (`4,674` burst, `0.92 s` med / `0.88 s` burst TTFT, `+45.9%` vs 4-bit `mlx-serve`)**, **`4,107 tok/s` 16K (`4,301` burst, `+12.0%` `faster`, `3,989` marg `+13.7%` `faster`, `2.32×` 4-bit `mlx-serve`)**, **all-time 4K cold decode `130.4 tok/s` (`+17.7%` `faster`, `220.0` peak `+22.8%` `faster`, `318.3` max peak!)**, **`110.6` 1K (`+10.8%` `faster`) & `113.8` 16K (`+15.1%` `faster`, `2.35×` 4-bit `mlx-serve`) decode**, **`c=4 = 194.5 tok/s` (`0.97 s` sub-second TTFT, `+17.5%`)**, **`c=16 = 317.2 tok/s` (`+9.4%`, `2.61×` `mlx-serve` — lossless `p12` now beats `v0.10.0` `turbo-v5`!)**, and **`GSM8K-25` (`20261201-164810`) = `147.0 tok/s` (`96.0%`, `0.19 s` TTFT)** while tightening short KL21 to **`0.006171`** (`0/364` misses).
  - **`WHT-Q4` `v0.11.0` Breaks `100+ tok/s` Cold 32K Decode (`106.0 tok/s`, `+17.1%` `faster`), Sub-9s 32K Prefill (`3,755 tok/s`), & `322.2 tok/s` `c=16` (`20261201-165104`, `macmon 1,525 MHz` med):** Adding single-stream `c=1` `WHT-Q4` NAX (`1.13–1.63×`), dedicated `IS_VQ4_ONLY` + dynamic internal split-K batch NAX (`1.21–3.10×`, 0-TG-SRAM exact L1 `q_fin` recomputation), and `4864` packed prefill pushes `turbo-v5 --kv-dtype wht-q4` (`3.5×` compressed KV) to **`4,772 tok/s` 4K (`0.86 s` TTFT, `5,269` marg) / `108.8` dec (`205.0` peak `+15.2%` `faster`)**, **`4,293 tok/s` 16K (`4,406` burst, `2.42×` BF16 `mlx-serve`) / `108.3` dec (`184.8` peak `+10.3%` `faster`)**, **first-ever `100+ tok/s` cold 32K (`33,294` tok) decode = `106.0 tok/s` (`+17.1%` `faster`, `163.8` peak `+10.2%` `faster`, `287.9` max peak!) alongside sub-9s 32K prefill (`3,755 tok/s`, `8.87 s` med / `8.64 s` burst TTFT, `3,347` marg `+15.6%` `faster`)**, and **`c=4 = 180.4` (`0.95 s` TTFT) / `c=16 = 322.2 tok/s` (`2.65×` BF16 `mlx-serve`)**. ✧21 cells across all 4 `v0.11.0` sweeps pass `localeval compare` as `faster` (`> +10%`) vs `v0.10.0` with zero `slower` cells; individual cells under ±10% are within single-run noise.

- **`v0.10.0` Sub-Second 4K Prefill (`4,644` `turbo-v5`, `4,239` Lossless `p12`, `4,035` `9.69 GB` EXL3), `118.3 tok/s` 16K Decode (`+13.3%`), `316.6 tok/s` `c=16`, & `WHT-Q4` NAX Shattering `4,425 tok/s` @ 16K (`+26.6%`) & `3,491 / 90.6` @ 32K:**
  - **`turbo-v5` `v0.10.0` Five Official `faster` (`> +10%`) Breakthroughs Over `v0.9.0` (`20261201-130819`, `macmon 1,514 MHz` med / `1,617 MHz` p90):** Combining prefill `W_o 128×128` (`1.4–1.5×`, `-35 ms`), zero-stall pre-faulted snapshot slab pooling (`24 ms → 0.3–1.4 ms`) + early `{first_tok}` emit, Exact-Chunk Direct-Device BF16 NAX Full (`pos >= 2048`, `2.1–3.7×`) + `mr4x2` SWA, `R=17..64` 4-SG `dense/in_proj` (`1.09–1.68×`, `-53/-104` disp), de-serialized 0-bit-exact packed prefill (`-430` disp, `192T 6-SG + NAX router`), and `DFlash2` `B=4/16` fusion propels `16.2 GB` `turbo-v5` to **`4,644 tok/s` 4K cold HTTP prefill (`4,725` burst, `0.89 s` med / `0.87 s` burst TTFT — `+12.5%` `faster` vs `v0.9.0`, `+50.6%` vs `mlx-serve`!; `5,081` marginal `+17.1%` `faster`)**, **`118.3 tok/s` 16K cold decode (`126.1` max — `+13.3%` `faster` vs `v0.9.0` `104.4`, `2.45×` `mlx-serve` `48.4`!; peak `182.2` `+25.7%` `faster`, `219.0` max)**, **`132.3 tok/s` `128` decode (`0.11 s` TTFT)**, **`117.3` `4K` decode (`190.2` peak `+18.1%` `faster`)**, **`3,709` (`5,389` marg) 1K prefill**, **`3,781` (`4,183` burst, `2.13×` `mlx-serve`) 16K prefill**, **all-time `c=16` record `316.6 tok/s` (`2.61×` `mlx-serve`, `2.40×` `oMLX`, `9.07×` `llama.cpp`; live `T=1.0` Mode B `B=16 = 688.2 tok/s`)**, and **`GSM8K-25` (`20261201-130923`) = `151.1 tok/s` (`96.0%` bare & flex, `0.18 s` TTFT)** — while tightening short KL21 to **`0.008075`** (`0/364` misses, `3×` 100% bit-exact).
  - **`WHT-128` (`wht-q4`) Intra-TG NAX Decode/Batch (`1.4–3.3×`) — 14/15 Cells Official `faster` & All-Time `4,425 tok/s` 16K Prefill Record (`20261201-132155`, `macmon 1,484 MHz` med / `1,617` p90):** Replacing scalar `WHT-128` attention with Intra-TG NAX decode & multi-row batch (`mr2/3/4/6`) + `W_o 128×128` + zero-stall snapshots drives `turbo-v5 --kv-dtype wht-q4` (`3.5×` compressed KV) to **`4,658 tok/s` 4K (`4,805` burst, `0.86 s` TTFT, `5,106` marg `+37.6%` `faster`)**, **`4,425 tok/s` 16K (`4,449` burst, `3.71 s` TTFT, `4,351` marg — `+26.6%` `faster` vs `v0.9.0`, `2.49×` BF16 `mlx-serve`, highest 16K prefill across all tiers & engines!)**, **`3,491 tok/s` 32K (`33,290` tok in `9.54 s`, `+11.1%` `faster`) / `90.6 tok/s` 32K decode (`97.3` max, `+18.3%` `faster`)**, **`112.8 / 103.8 / 99.2 / 90.6` sweep decode (`+10.2%` to `+19.2%` `faster`)**, and **`171.7 / 306.6 tok/s` `c=4 / c=16` (`+16.2% / +14.7%`, `2.53×` BF16 `mlx-serve`!)**. *(Thermal note: `v0.9.0` WHT ran at `1,295 MHz` med vs `v0.10.0`'s `1,484 MHz`; clock-normalized gains remain `+10–20%` across 4K/16K/32K.)*
  - **100% Lossless `p12` (`20261201-131743`, `1,579 MHz` med) & `9.69 GB` EXL3 (`20261201-131332`, `1,496 MHz` med) Both Shatter `4,000+ tok/s` 4K Prefill & New Decode Records:** Lossless `19.4 GB` `p12` breaks **sub-second 4K prefill (`0.97 s` TTFT, `4,239 tok/s` med / `4,348` burst / `4,593` marg, `+37.5%` vs 4-bit `mlx-serve`)**, jumps **`+10.5%` `faster` on 4K decode (`100.3 → 110.8 tok/s`, `213.2` max peak)**, hits `115.7` `128` dec & `98.8` (`109.2` max) `16K` dec, `c=16 = 289.9`, and **`GSM8K-25` (`20261201-131853`) = `139.7 tok/s` (`96.0%` bare & flex, `0.20 s` TTFT)**. Meanwhile `9.69 GB` `2.49 bpw` EXL3 (adding `T=4096` `DqBf128x128` + fused Hadamard `-48` disp) breaks `4,000+ tok/s` for the first time (**`4,035 tok/s` 4K prefill**, `4,141` burst, `1.02 s` TTFT) and sets an **all-time 4K decode record of `120.9 tok/s`** (`125.8` max, `218.5` max peak) alongside `129.3` `128` dec, `106.3` `16K` dec, `c=16 = 294.9`, and `GSM8K-25` (`20261201-131440`) = `145.9 tok/s` (`96.0%`, `0.20 s` TTFT). ❖Single-run deltas under ±10% on `exl3` & `p12` vs `v0.9.0` are within noise; `turbo-v5` (`+12.5%` to `+25.7%`), `p12` 4K decode (`+10.5%`), and `WHT-Q4` (14/15 cells `+10.2%` to `+49.6%`) pass `localeval compare` as `faster`.

- **`v0.9.0` Lossless `p12` Shatters `4,115 tok/s` (`+102%` vs `v0.2.0`, `292.3 tok/s` `c=16`), `turbo-v5` Hits `4,127` 4K / `3,809` 16K / `104.4` 16K Decode / `311.2` `c=16`, & `WHT-128` `wht-q4` 32K Prefill/Batch Breakthrough:**
  - **100% Bit-Exact Lossless `p12` `v0.9.0` (`20261201-065224`, `macmon` `1,557 MHz` med / `1,617 MHz` p90) — Beats 4-Bit `mlx-serve` Across EVERY Single Metric:** Adding `P12_Lossless` `M16`/`M32v2`/`DqBf64x64`/`DqBf128x64` dense NAX (`wo_proj` **`1.26–1.67×`**, `in_proj` **`1.08–1.25×`**, `-14.1 ms` @ `T=2048`), strict `0`-bit-diff `MXFP8` `UnionOptW4`/`UnionOpt` (`R=2..32`: **`1.09–1.35×`**, `-20.1 ms` @ `R=32`), `HybR4` (`R=33..64`: **`1.05–1.28×`**, `-25.3 ms` @ `R=64`), `128×128` `visit_prep P12` (`1.38×`), `R=2..8` strict 0-bit macro-fusion (`wo_route_base` `1.13×`), and fast-batch `-57` dispatches propels **100% lossless `19.4 GB` `p12`** to **`4,115 tok/s` 4K prefill (`+101.8%` = `2.02×` vs `v0.2.0` `2,039`, `4,384` marg `+117.4%`, `1.00 s` TTFT, `+33.5%` faster than 4-bit `mlx-serve`!)**, **`3,727 tok/s` 16K prefill (`+80.6%` vs `v0.2.0`, `2.10×` `mlx-serve`)**, **`3,494 tok/s` 1K (`5,281` marg `+92.4%`)**, **`112.9 / 101.8 / 100.3 / 94.2 tok/s` sweep decode (`266.8` max peak, `1.95×` `mlx-serve` @ 16K)**, **`c=4 = 164.6 tok/s` (`+42.8%`, `2.00×` `mlx-serve`)**, **`c=16 = 292.3 tok/s` (`+70.0%`, `2.41×` `mlx-serve`!)**, and **`GSM8K-25` (`20261201-065335`) = `138.1 tok/s` (`96.0%`, `0.20 s` TTFT)**.
  - **`turbo-v5` & `exl3` `v0.9.0` New Prefill, 16K Decode, & Batch Highs (`20261201-064347` `macmon` `1,523 MHz` med; `20261201-064806` `macmon` `1,496 MHz` med):** `NVFP4` `M64R6v3` (0-barrier `Q=1..6` prefetched exact-FP32 LUT + `BK=64` NAX winning 21/21 `R=17..64` cells up to `1.098×`, tightening short KL21 to **`0.008146`**, `0/364` misses), static-slice `FP8_PerRow` dense (`wo_proj` `1.10–1.20×`, `in_proj` `1.05–1.14×`), prefill loop/convmix/visit_prep fusion (`-96` disp @ `pos0=0`), `R=2..8` 0-bit-diff macro-fusion (`R=2 inproj_base` `1.32×`, `R=8 wo_route_base` `1.30×`), `-57` disp fast-batch (`831 → 774` disp, `-1.92 ms` `B=16`), and `DFlash2` `8SG-BK512` (`1.23–1.46×`, `B=1 K=7` `1.615 → 1.446 ms`, `-5` disp/step) lift `turbo-v5` to **`3,604` (`5,357` marg) / `4,127` (`4,340` marg, `1.00 s` TTFT) / `3,809` (`3,713` marg, `2.15×` `mlx-serve`) cold HTTP prefill**, **`104.4 tok/s` 16K decode (`2.16×` `mlx-serve`, all-time 16K record)**, **`c=16 = 311.2 tok/s` (`2.57×` `mlx-serve`, `4.40 s` TTFT; live Mode B `B=4 = 318.3 tok/s`)**, and **`GSM8K-25` (`20261201-064454`) = `145.8 tok/s` (`96.0%`, `0.20 s` TTFT)** — while `9.69 GB` `exl3` sets new highs at **`3,893` 4K prefill**, **`115.9` 4K decode (`+7.1%`)**, and breaks **`100.2 tok/s` at 16K (`+5.8%`)** with `311.0 tok/s` `c=16` and `150.3 tok/s` `GSM8K-25` (`96.0%`, `20261201-064914`). ◆All `v0.9.0` single-run deltas on `turbo-v5` & `exl3` vs `v0.8.0` are within ±10% thermal/noise bounds (`turbo-v5` started at `71.4 °C`, `exl3` ran at `1,496 MHz` vs `v0.8.0`'s `1,558 MHz`), while `p12` vs `v0.2.0` is `+65%` to `+117%` `faster`.
  - **`WHT-128` (`wht-q4`) Quantized Prefill Attention (`1.45–1.80×`) & Multi-Row Split-K Batch (`2.4–3.1×`) — Official 32K `localeval` Sweep (`20261201-065703`, `macmon` `1,295 MHz` med):** Unlocking `prologue_swa_bf16_quant` + concurrent `v_hist_stage` + overlapped `kv_write` (`2K` `-17.9 ms`, `4K` `-35.4 ms`, `16K` `-333 ms` live) alongside lean `<=56`-VGPR `mr{2,3,4,6}_wht_g3_batch_v090` (`2.41–3.11×` at `B=16 L=4096`) and per-visit full-visit split-K guards drives `turbo-v5 --kv-dtype wht-q4` (`3.5×` compressed KV) to **`3,317 / 3,602 / 3,496 / 3,143 tok/s` cold HTTP prefill across `1K / 4K / 16K / 32K`** (`10.60 s` TTFT at `33,315` tokens!), **`96.0 / 94.1 / 83.2 / 76.6 tok/s` decode (`151.6` peak @ 32K)**, and **`147.7 / 267.4 tok/s` `c=4 / c=16` aggregate (`2.20×` `mlx-serve` BF16 KV!)**.

- **`v0.8.0` Breaking Every Barrier (`4,098 tok/s` HTTP 4K Prefill, `3,798 tok/s` HTTP 16K Prefill, `315.1 tok/s` `c=16` & `201.3 tok/s` `c=4` & `153.8 tok/s` `GSM8K` in `9.69 GB` EXL3, + `2.46×` `WHT-128` Batch GQA-3!):**
  - **`turbo-v5` `v0.8.0` Shatters 10/10 Metrics in One Run (`20261201-035926`, `macmon` `1,530 MHz` med / `1,617 MHz` p90):** Fusing prefill `convmix` (`1.58×`, `22.03 → 13.93 ms`) + `mix_route` (`1.49–1.65×`) + `visit_prep_inproj` (`1.45–1.47×`, `4K` total `-23.1 ms`), 0-bit-exact `R=1..8` `wo_route_loop` (`1.08–1.19×`) & `R=1` zero-TG `NvZtg128` (`1.04–1.06×`), zero-idle-warp `BN=64` batch LoopBlend (`1.35–1.73×`) + fused `norm_route` (`-24` disp), tile-balanced `DFlash2` (`1.472 ms` `M=8 K=7`, `-5` disp/step), and unified `M64R4v2` (`R=17..64` exact-FP32 reg-GEMV) pushes **`4K` HTTP cold prefill past `4,000 tok/s` (`4,098 tok/s` median, `4,372` burst, `0.94 s` TTFT, `4,312` marg, `+32.9%` vs `mlx-serve`, `+71.5%` vs `oMLX`)**, **`16K` HTTP cold prefill to `3,798 tok/s` (`4,024` burst, `4.08 s` TTFT, `+13.2%` `faster` vs `v0.7.0`, `2.14×` `mlx-serve`; `3,707` marg `2.39×` `mlx-serve`!)**, **`1K` prefill `3,574`** (`5,225` marg), **sweep decode `128.9 / 116.8 / 115.0 / 103.7 tok/s`** (`288.5` max peak, **`2.14×`** `mlx-serve` @ 16K), **`c=4 = 183.5 tok/s` (`62.2`/stream, `+10.8%` vs `v0.7.0`, `2.22×` `mlx-serve`)**, **`c=16 = 308.0 tok/s` (`31.7`/stream, `2.54×` `mlx-serve`; live `T=1.0` Mode B `B=16 = 707.5 tok/s`!)**, and **`GSM8K-25` (`20261201-040033`) = `144.6 tok/s` (`96.0%`, `0.20 s` TTFT)**.
  - **`9.69 GB` EXL3 `v0.8.0` Takes the Overall Decode & Batch Crown (`20261201-040344`, `macmon` `1,558 MHz` med / `1,617 MHz` p90):** Adding 8-SG IEEE-strict `UnionOpt` (`0`-bit-diff `R=2..16`: **`1.39–1.55×`**) and fast-math `M64fHybR4` (`REG_CUT=4` `half2` FMA reg-GEMV + DB NAX `BM=64`, `R >= 10`: **`1.49–1.80×`**!) launches the **`9.69 GB` `2.49 bpw`** build to **THREE ALL-TIME RECORDS ACROSS EVERY TIER AND ENGINE:** **`c=16 = 315.1 tok/s` (`+24.3%` vs `v0.7.0`, `33.7`/stream, `2.60×` `16.9 GB` `mlx-serve`, `9.03×` `llama.cpp`)**, **`c=4 = 201.3 tok/s` (`+42.6%` vs `v0.7.0`, `66.6`/stream, `2.44×` `mlx-serve`)**, and **`GSM8K-25` (`20261201-040451`) = `153.8 tok/s` (`96.0%`, `0.20 s` TTFT, `+16.2%` vs `v0.7.0`, `+46.5%` vs `mlx-serve`!)** — alongside **`127.3` `128` dec (`+17.9%` `faster`)**, **`118.5` `1K` dec**, **`108.2` `4K` dec (`197.7` peak)**, **`3,826` (`4,213` burst) 4K prefill**, and **`3,556` (`3,693` burst) 16K prefill (`2.00×` `mlx-serve`)**!
  - **Multi-Row Batched `WHT-128` GQA-3 (`mr{2,3,4,6}_wht_g3_batch`):** 1-dispatch batched `WHT-128` (`768 → 48` disp at `B=16`) achieves **`1.62–2.46×`** faster `WHT-Q4` `L=4096` attention (`-43.3` to `-67.6 ms`) and **`1.29–1.85×`** at `L=16384` (live `B=16 R=16`: `attn 17.12 → 7.96 ms`, **`2.15×`**, `B=4` live `284.2 tok/s`).
- **`v0.7.0` Intra-TG NAX GQA-3 Batch Attention, Direct-Gather `half` NVFP4/EXL3 MoE, Split-K NAX Loop/Router, & Deterministic Pair Scatter (`296.9 tok/s` `c=16`, `3,943` HTTP / `4,589` Native 4K Prefill, `9.69 GB` EXL3 `3,865` 4K & `3,539` 16K!):**
  - **Shattering All-Time HTTP Batch, Prefill, & Peak-Decode Records on `turbo-v5` (`20261201-004646`, `macmon` `1,486 MHz` med / `1,617 MHz` p90):** Combining intra-TG NAX `mr{3,4,6}_g3_batch` GQA-3 attention (`B=16 R=64` `1.60×`, `B=4 R=20/24` `2.21–2.32×`), `BF16 QK->F32 + half P × BF16 V -> half O` unified prefill attention (`4K pos0=0` `1.55×`, `pos0=12288` `1.33×`), `NVFP4_G16` dense NAX `DqBf128x64`/`128x128` (`59.3 TF/s`, beating FP8 by `7.6%`), `R=17..64` direct-gather `half` NVFP4 MoE (`f16_m16`/`m32`/`m64_hyb`, `1.16–1.18×`) with **100% deterministic wave-ordered `ink_moe_group_pairs` scatter** (`0` bit diffs across 3× `golden-dump` and `3/3` exact `T=0` `off == dflash` parity), 0-bit-exact `R=2..8` `dense_proj`/`nvfp4_moe` (`1.37–1.94×`), split-K NAX batch router (`3.14×`) & zero-atomic LoopBlend (`2.52×`), and Direct-Device 4-SG `DFlash2` FlashAttn v2 (`1.33–2.55×`) + M-Split NVFP4 (`1.13–1.20×`) + Direct FP8 Head (`1.27–1.33×`) drives native `dynamo-bench` 4K prefill **under 900 ms (`899.0 ms` TTFT = `4,588.8 tok/s` burst, `4,478.5` sustained; `16K` `4,062.2 tok/s` burst)** and sets new official HTTP records: **`c=16 = 296.9 tok/s` (`29.9/stream`, `+19.8%` vs `v0.6.0`, `2.45×` `mlx-serve` `121.4`, `2.25×` `oMLX` `131.9`, `8.51×` `llama.cpp`)**, **`c=4 = 165.6 tok/s` (`53.1/stream`, `+7.3%` vs `v0.6.0`, `2.01×` `mlx-serve`, `2.14×` `oMLX`)**, **`4K` cold prefill = `3,943 tok/s` (`4,148` burst, `1.00 s` TTFT, `4,169` marg, `+27.9%` vs `mlx-serve`)**, **`16K` cold prefill = `3,353 tok/s` (`+10.9%` `faster` vs `v0.6.0`, `1.89×` `mlx-serve`; `3,193` marg `2.06×` `mlx-serve`)**, and **`128` decode = `127.3 tok/s` (`207.7` median peak, `221.4` max peak; `16K` peak `165.5` `+13.6%` `faster` vs `v0.6.0`)**, while `GSM8K-25` (`20261201-004756`) holds **`96.0%`** (`+0.000`) at **`141.2 tok/s`** (`0.23 s` TTFT).
  - **`9.69 GB` EXL3 `2.49 bpw` Breakthrough (`20261201-005108`, `macmon` `1,610 MHz` med / `1,617 MHz` p90, `51.6 °C` cold start):** Fast-math `exl3_moe_nax_{gu,dn}_k{2,3}_m64f` + fused `had128_fast` (`T=2048` Zipf `1.122×`) combined with `v0.7.0`'s prefill attention and intra-TG batch stack launches the **`9.69 GB`** 2.49-bpw model to **`3,865 tok/s` 4K HTTP prefill (`4,292` burst, `0.96 s` TTFT, `+20.4%` `faster` vs `v0.6.0`, `+25.3%` vs `16.9 GB` `mlx-serve`!)**, **`3,539 tok/s` 16K HTTP prefill (`+31.2%` `faster` vs `v0.6.0`, `2.00×` `mlx-serve`; `3,441` marg `2.22×` `mlx-serve`!)**, **`5,262 tok/s` 1K marginal prefill (`+14.2%` `faster`)**, **`c=4 = 141.2 tok/s` (`+17.0%`)**, **`c=16 = 253.6 tok/s` (`+21.4%` vs `v0.6.0`, `2.09×` `16.9 GB` `mlx-serve` in nearly half the RAM!)**, **`16K` decode = `91.0 tok/s` (`+11.4%` `faster`)**, and **`132.4 tok/s` `GSM8K-25`** (`20261201-005223`, **`96.0%`**, **`0.20 s` TTFT**, `+11.8%` vs `v0.6.0`). ★Thermal telemetry: `exl3` started ice-cold at `51.6 °C` (`1,610 MHz` med) after a 90s cooldown, while `turbo-v5` started at `62.1 °C` (`1,486 MHz` med) after a 60s cooldown.
- **`v0.6.0` Full M5 Max Hardware-Ceiling Push (`BM=128` Direct-Gather MoE NAX, Zero-TG Dense FP8 NAX, Zero-KV Direct Attention, `R≤64` `DFlash2` + `mr3`/`mr6` GQA-3 Batch, & `R=17..32` `NaxF16M64`):**
  - **Six Brand-New All-Time HTTP Records in One Single Zero-Warning Run (`20261130-204254`, `macmon` `1,307 MHz` med):** Adding `BM=128, BN=64, BK=64, GX=32` direct-gather NVFP4/MXFP8 MoE NAX (`T=2048` `5.84 → 5.31 ms`, peak `52.3 TF/s`), zero-TG `half × fp8_e4m3` dense NAX (`WoGate 1.15–1.18×`, `InProj 1.12–1.15×` up to `60.7 TF/s`, `LmHead 1.14–1.20×`), zero-KV-SRAM direct-device `ink_attn_prefill_nax_s6_direct` (`6,912 B <= 8 KiB`, `T=2048` attn `1.32–1.39×`), vectorized `192T` `convmix`/`attnres_pair`/`norm_y`/`msg_pre` (`-42.1%` convmix), 1-dispatch `ink_route_nax_topk_fused`, `mr3`/`mr6_g3_batch` GQA-3 attention (`1.62–1.66×`), full `R≤64` fast-batch `DFlash2` (`B=16 K=3 R=64` + `B=4 K=5 R=24`, `B=16` `2.68 ms`), and routing `R=17..64` NVFP4 (`R=25..64` EXL3) directly to NAX lifts native 4K burst prefill to **`4,342.1 tok/s`** (`953.6 ms` TTFT, **`+15.6%`** over `v0.5.0`) and sets six official HTTP records on `turbo-v5`: **`128` decode = `126.8 tok/s`** (`136.6` max), **`1K` cold prefill = `3,480 tok/s` (`+10.1%` vs `v0.5.0`) / `5,231 tok/s` marginal (`+13.2%` vs `v0.5.0`, `+22.6%` vs `mlx-serve`)**, **`4K` cold prefill = `3,793 tok/s`** (`3,959` burst, **`1.09 s`** TTFT — **`+23.0%`** vs `mlx-serve`, **`+58.8%`** vs `oMLX`, **`17.4×`** `llama.cpp`), **`4K` decode = `110.6 tok/s`** (`191.0` peak **`+16.1%`** vs `v0.5.0`, **`+81.7%`** vs `mlx-serve`), **`16K` decode = `102.1 tok/s`** (**`2.11×`** `mlx-serve` `48.4`), and **`c=16` = `247.9 tok/s`** (`24.0/stream`, `248.5` in Run 1, **`2.04×`** `mlx-serve` `121.4`, **`+87.9%`** vs `oMLX` `131.9`, **`7.10×`** `llama.cpp` — plus **`239.0 tok/s`** `B=4` / **`450.2 tok/s`** `B=16` live `T=1.0` Mode B, **`+22–24%`** over `v0.5.0`!), while `GSM8K-25` (`20261130-203218`) holds `96.0%` (`-0.040 ± 0.078` noise vs `v0.5.0`) with **`0.22 s` TTFT**. ¶Both `v0.6.0` sweeps hit the M5 Max `98 °C` thermal wall mid-sweep (`turbo-v5` `1,307 MHz` med / `1,136–1,213 MHz` on `16K`–`c=16` vs `v0.5.0`'s `1,492 MHz`; `exl3` `20261130-203648` `1,366 MHz` med vs `v0.5.0`'s `1,581 MHz`, yet `exl3` still jumped to **`2,971` / `4,607` marg (`+11.0%`)** at 1K, **`3,210 tok/s`** 4K prefill, **`112.6`** `128` decode, and **`102.2`** / **`163.1` peak (`+14.8%`)** 4K decode at `96.0%` `GSM8K-25`).
- **`v0.5.0` `B=5..16` Batched `DFlash2` (`R≤32`), 1-Dispatch Multi-Row GQA-3 Attention, Zero-Bias Batched Mode B (`T>0`), `WHT-128` (`+30%`), & `9.69 GB` EXL3 Refresh (`214.7` `c=16`, `3,162` 4K Prefill):**
  - **Four New All-Time HTTP Records on `turbo-v5` (`20261130-181437`, `macmon` `1,465 MHz` med):** Extending `use_fast_batch` and all `dspark_ops`/`MoE` (`UnionEntry32` `R=17..32`, 0-bit-diff vs `R=1`) + `BM=32, BN=32` dense NAX (`WoGate` `1.58–2.58×`, `InProj R=32` `1.49×`) + `B=5..16` batched `DFlash2` (`2.04 ms` for 16 streams = `127.6 µs/stream`) + 1-dispatch multi-row GQA-3 batched BF16 attention (`ink_attn_decode_mr2_g3_batch` `8.20 ms` `1.37×` at `B=16 R=32`; `mr4_g3_batch` `1.22–1.25×` at `B=4 R=12..16`) lifts **`4K` Cold Prefill to `3,745 tok/s`** (`3,983` burst, `3,996` marg, `1.10 s` TTFT — **`+21.4%`** vs `mlx-serve` `3,084`, **`+56.8%`** vs `oMLX` `2,389`, **`17.2×`** `llama.cpp`), **`c=4` to `156.2 tok/s`** (`50.1/stream` — **`+10.5%`** vs `v0.4.0`, **`+89.3%`** vs `mlx-serve`, **`2.02×`** `oMLX`, **`7.93×`** `llama.cpp`), **`c=16` to `231.5 tok/s`** (`21.5/stream` — **`+11.1%`** vs `v0.4.0`, **`+90.7%`** vs `mlx-serve` `121.4`, **`+75.5%`** vs `oMLX` `131.9`, **`6.63×`** `llama.cpp`), and **peak decode to `195.5 tok/s`** (`225.6` max), while holding **`100.0%` (`25/25`) `GSM8K-25`** (`20261130-181554`, `136.8 tok/s`, exact `265.6` mean tokens).
  - **`9.69 GB` EXL3 `2.49 bpw` Leap (`20261130-181844`, `macmon` `1,575 MHz` med):** Combining `v0.3.0`'s `BK=32` NAX prefill with `v0.5.0`'s `max_w=4` branch-free `Q=1..4` EXL3 MoE (`1.45×` faster `R=16` & `U32_W4` `R=32`), `mr2_g3_batch`, and `B=5..16` batched `DFlash2` propels the **`9.69 GB`** build to **`3,162 tok/s` 4K prefill** (`3,510` burst, **`+47.4%`** vs `v0.2.0`, beating `16.9 GB` `mlx-serve`), **`3,020` 16K prefill** (**`+56.6%`** vs `v0.2.0`, **`+70.3%`** vs `mlx-serve`), **`c=4 = 124.5 tok/s`** (**`+28.6%`**), **`c=16 = 214.7 tok/s`** (**`+53.6%`** vs `v0.2.0`, **`+76.9%`** vs `16.9 GB` `mlx-serve` in nearly half the RAM!), and **`125.6 tok/s` `GSM8K-25`** (`96.0%`, **`0.25 s`** TTFT, `+15.0%` vs `v0.2.0`).
  - **Zero-Bias Batched Mode B (`T>0`) & Faster `WHT-128` 32K/64K:** Batched `DFlash2` now runs mathematically exact zero-bias Mode B (`dynamo_samp_verify_mode_b_batch`, `N=4096` GPU MC `chi2 = 0.61–9.96`, `515 µs` @ `B=16 R=32`) across heterogeneous `T >= 0` requests at `B=2..16` (`195.6 tok/s` `B=4`, `362.6 tok/s` `B=16` live `T=1.0`!). `WHT-128` decode/verify (`lane<8` + warp-uniform `rs8_sum`, `1.17–1.79×` kernel speedup, 0 bit diffs) lifts lossless `p12` **`32K` WHT-128 `67.2 → 87.4 tok/s` (`+30.1%`)** and **`64K` WHT-128 `54.0 → 60.7 tok/s` (`+12.4%`, `2,104 tok/s` 64K prefill `+24.2%`)**.
- **`v0.4.0` Continuous Batching Overhaul (`c=4 = 141.3`, `c=16 = 208.4 tok/s`), 1-Dispatch GQA-3 Attention (`-28%`), `NAX M≥5` (`-52%` `in_proj`), & Vectorized `route`/`tail` (`-42%`):**
  - Lowering non-exact NAX to `M≥5`, introducing 1-dispatch `ink_attn_decode_m1_g3_batch` (`-28%` `B=16` attn), specializing `ink_attn_decode_mr2`, and vectorizing 288T `route`/`tail` kernels cut `B=4, R=9, L=1024` step latency **`-21.2%`** (`39.66 → 31.26 ms`) and `B=16, R=16` **`-10.5%`**. §`v0.4.0` sweep (`20261130-155743`) ran at `1,345 MHz` med GPU (`-16.8%` clock clamp), while Run 1 (`20261130-155338`) hit `125.1 / 118.6 / 108.6` decode and `c=4 = 139.9` (`47.6/stream`).
- **`v0.3.0` Native `NVFP4_G16` QAT `DFlash2` (`1.43 ms`) & EXL3 `BK=32` Prefill (`+40–59%`):**
  - Native zero-`s_A` ModelOpt `NVFP4_G16` QAT `DFlash2` body kernels cut drafter DRAM traffic **`-43.8%`** (`356.9 → 200.7 MB/step`) and drop `M=8 K=7` draft latency **`1.68–1.82 → 1.430 ms`**, lifting `turbo-v5` `GSM8K-25` to **`143.2 tok/s` at `100.0%` (`25/25`, `0.26 s` TTFT)** and `16K` sweep decode to **`100.6 tok/s`** (**`2.08×`** `mlx-serve` `48.4`). ‡`v0.3.0` sweep (`20261130-141108`) ran at `1,466 MHz` med GPU (`204.8` peak `c=16` in `20261130-135925`).
- **Cold Prefill Sweep Champion (Quiet `1,616 MHz` `v0.2.1` + `v0.3.0` `BM=64` Ingest):** Combining a `4224`-row chunk cap (`4K` in 1 pass, `16K` in 4 passes + `-230` dispatches/4K), `BM=96, BK=64, GX=32` direct-gather MoE NAX (skipping `151 MB` `x_sorted` SLC thrash), **2.2–2.4× faster pure-register NAX FlashAttention v2** (`s12` `BQ=64`, zero TG softmax barriers), and `v0.3.0`'s direct-DMA `BM=64, BN=128` `INT8` `DFlash2` prefill ingest (`dflash_linear_nax_int8_m64`) propels **`16.2 GB` `turbo-v5`** to **`3,215 tok/s`** at 1K (**`+26.2%`**, **`4,763` marginal** `+11.7%`), **`3,540 tok/s`** at 4K (**`3,868` burst**, **`+14.8%`** vs `mlx-serve` `3,084`, `1.17 s` TTFT), and **`3,263 tok/s`** at 16K (**`+84.0%`** vs `mlx-serve` `1,774`, **`3,180` marginal** `2.05×` faster, `5.03 s` TTFT). †Even on a thermally warm chassis (`macmon` `1,307 MHz` median GPU), G3-clean **`turbo-v4` (`v0.2.1`)** beats `mlx-serve` at every length (`3,141 / 3,232 / 2,779 tok/s`, **`+23–32%`** over `v0.2.0`).
- **Real-Prompt Decode (`GSM8K-25`, `96–100%`) & Long-Context Sweep:** Dynamo `turbo-v4` hits **`144.0 tok/s`** (`96%`, **`0.25 s`** TTFT — **`+34%`** faster than the fastest MLX engine and **`3.4×`** faster than `llama.cpp`), while `turbo-v5` `v0.3.0` + native `NVFP4_G16` QAT `DFlash2` (`32K` shortlist + `75.5 MB` 32K FP8 head) scores **`100.0%` (`25/25`)** at **`143.2 tok/s`** (`0.26 s` TTFT) and **`100.6 tok/s`** at 16K (**`2.08×`** faster than `mlx-serve` `48.4`). Even **100% bit-exact lossless** Dynamo `p12` (`137.5 tok/s`) beats every 4-bit MLX engine by **`+28%`**, and the **`9.69 GB` EXL3 `2.49 bpw`** build (`109.2 tok/s`, `96%` GSM8K / `84%` IFEval / `87.5%` MMLU-80) beats every ~17 GB MLX engine at nearly half the footprint.
- **Warm NVMe SSD Prefix Cache:** Async writeback feeds Dynamo's **`12.8 GB/s` 16K NVMe SSD prefix cache** (`157–186 ms` warm TTFT from 0% RAM).

### Dynamo Weight Tiers, Speculative Modes & Quality Verification

All tiers maintain **60/60 bitwise exact parity** across plain, DSpark, DFlash2 chain, and DFlash2 tree decoding (`T=0`) and **zero-bias Plackett-Luce Mode B** rejection sampling (`T=1.0`, analytic bias `1.11e-16`):

| Dynamo Weight Tier | Size | Plain Decode | Real-Prompt `T=0` / `T=1.0` *(DFlash2)* | Accuracy (`GSM8K` / `IFEval` / `MMLU 8×10`) | Native `dynamo-bench` 4K Prefill / `c=16` | Long Context (`32K` / `64K`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`p12`** *(100% bit-exact lossless)* | `19.4 GB` | `73.8 tok/s` | `147.0` / `109.9 tok/s` | `96.0%` / `88–92%` / `92.5%` | **`4,500`** *(HTTP 4K, **`0.92 s`**, `4,854` marg)* / **`317.2`** *(HTTP `c=16`)* | `4K/16K` BF16: **`137.7 / 113.8`** (`4,137` burst pf)<br>`32K/64K` WHT: **`87.4 / 60.7`** |
| **`fp8attn`** *(G2 KL21 `0.0040`)* | `19.1 GB` | `82.5 tok/s` | **`167.3 tok/s`** *(`252` burst)* | G2 `0/360` misses | `2,955` / `261 tok/s` | `32K` BF16: **`100.9`** |
| **`turbo-v4`** *(G3 KL21 `0.0073`)* | `17.7 GB` | `86.4 tok/s` | `151.7` / **`119.3 tok/s`** | `96.0%` / G3 `0/364` & `0/1206` misses | `3,540+` / `261 tok/s` *(`269` dec)* | `32K` BF16: `81.4`<br>`64K` WHT: `41.7` |
| **`turbo-v5`** *(24/24 MoE NVFP4 · G3 KL21 `0.0084`)* | `16.2 GB` | `86.4 tok/s` *(`10.33 ms`)* | **`164.7`** / `102.7 tok/s` | `96–100%` / **`92.0%`** / `88.8%` *(within 2·SE)* | **`4,846`** *(HTTP 4K, **`0.85 s`**, `5,609` 1K marg)* / **`336.2`** *(HTTP `c=16`)* | `16K` BF16: **`126.3`** (`4,145` pf)<br>`16K/32K` WHT: **`125.4 / 106.0` dec** (`4,293 / 3,755` pf) |
| **`exl3`** *(2.49 bpw EXL3 MoE + Block-FP8 dense)* | **`9.69 GB`** | **`87.7 tok/s`** *(plain)* | **`160.0 tok/s`** *(GSM8K · QAT DF2)* | **`96.0%`** / `84.0%` / `87.5%` | **`4,683`** *(HTTP 4K, **`0.88 s`**, `5,098` marg)* / **`350.1`** *(HTTP `c=16`)* | `4K/16K` BF16: **`121.7 / 108.0`**<br>`16K` prefill: **`4,194`** |

### Hardware Roofline Utilization (Apple M5 Max)

- **`HeadScreen` Unembed:** `564.2 GB/s` (**100%** of sustained M5 Max DRAM ceiling) — `0.80–0.83 ms` exact greedy argmax over 200,058 tokens.
- **`BM=128` All-Format MoE & `128×128` Dense NAX (`v0.6.0–v0.11.0`):** Zero-TG `half × fp8_e4m3` dense NAX hits **`60.7–61.0 TFLOP/s`** (**100%** of M5 Max NAX peak) and `DqBf128x128` `wo_proj`/`NVFP4_G16` hits **`59.2–59.3 TF/s`**; `BM=128` prefill MoE saturates all three weight formats — NVFP4 `Bf16M128Swz` (**`53.9 TF/s`**), MXFP8 `MxDgM128` (**`52.9 TF/s`**, `5→4` disp/layer), and 0-bit-diff EXL3 `M128N64K64` (**`52.4 TF/s`**) — while `kNvF16MinR=10` + XOR-swizzled `M64R6v4` eliminates the `R=10..16` cliff (`1.14×`) with **100% deterministic wave-ordered scatter** (`0` bit diffs across all tiers).
- **SWA-1024 + Full/WHT-Q4 NAX Attention, `4864` Packed Prefill, & `ctrl_bf16_cache_` (`v0.7.0–v0.11.0`):** Exact-Chunk Direct-Device BF16 NAX (`w8c256` + `w4c512`, `0`-bit-diff `R=1 == R=2..16`), dynamic internal split-K & `IS_VQ4_ONLY` `WHT-Q4` batch NAX (with 0-TG-SRAM exact L1 `q_fin`, `1.21–3.10×`), single-stream `c=1` `WHT-Q4` NAX (`1.13–1.63×`, breaking **`106.0 tok/s` at 32K**), `4864`-cap packed prefill (`-702` disp/wave, `c=16` `6→4` waves), init-time `ctrl_bf16_cache_` (`54 MiB`), and solo `deferred_emits_` CPU/GPU overlap drive cold HTTP 4K prefill to **`4,846 tok/s` (`0.85 s` TTFT, `5,318` marg)**, all 4 tiers **`> 4,100 tok/s` at 16K**, `GSM8K-25` to **`164.7 tok/s`**, and HTTP `c=16` to **`350.1 tok/s`** (`9.69 GB` EXL3; **`336.2`** `turbo-v5`; **`317.2`** lossless `p12`; live `T=1.0` Mode B `B=16 = 717.5 tok/s`!).
- **`R≤64` Batched Speculation & Native `NVFP4_G16` `DFlash2` (`v0.3.0–v0.11.0`):** `470.6 GB/s` `R=1` and `504.6 GB/s` `B=16` (**93%** of DRAM ceiling); native `NVFP4_G16` QAT `DFlash2` runs `B=1 M=8 K=7` in **`1.265 ms`** and `B=16 M=64 K=3` in **`2.147 ms`** with zero-bias batched Mode B (`T=1.0`: `338.2 tok/s` `B=4`, `717.5 tok/s` `B=16`).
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
   - Native single-command-buffer Metal 4 **`DFlash2`** block-diffusion drafter supporting both `incoai/Inkling-2-Mini-DFlash2` (`INT4_G32+G64`, sub-3s boot via `tools/pack_dflash.py`) and **ModelOpt NVFP4 QAT `DFlash2` + `df2-vocab-32k.u32` vocab shortlist** (auto-selecting native zero-`s_A` `NVFP4_G16` body kernels + `75.5 MB` 32K FP8 head at **`1.430 ms/draft`**, `-43.8%` body DRAM traffic, plus `BM=64, BN=128` `INT8` prefill ingest and 2048-token sliding-window skip; override via `--dflash-prec int8`).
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
# Dynamo auto-detects ModelOpt NVFP4 QAT + df2-vocab-32k.u32 shortlist -> native NVFP4_G16 + 32K FP8 head)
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
