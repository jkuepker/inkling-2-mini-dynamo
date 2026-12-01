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

### Head-to-Head Engine Comparison (Nov 29–30, 2026 · Same Machine · 64K BF16 KV)

All five engines were benchmarked on the **same Apple M5 Max (18-Core CPU / 40-Core GPU NAX / 128 GB Unified Memory)** with **64K BF16 KV cache** (`32 KiB/token`: `512 MiB` @ 16K, `2.0 GiB` @ 64K), 45-second idle thermal cooldowns, `macmon` clock telemetry, and identical streamed OpenAI HTTP workloads (`128..16K` nonce-prefixed cold prompts × 256 output tokens × 3 reps + warmup, `c=4` & `c=16` concurrent streams, plus pinned 25-problem `GSM8K` real-prompt decode & accuracy). Every engine ran its latest release and fastest supported native speculative decoder on `inkling2_loop`:

| Engine (Version · Weights · Spec) | Size | `GSM8K-25` Decode *(Score · TTFT)* | Sweep Decode `128 / 1K / 4K / 16K` *(Peak)* | Cold Prefill `1K / 4K / 16K` *(Marg)* | `c=4` / `c=16` Agg |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `llama.cpp b12849` *(IQ4_NL · plain)* | `17.6 GB` | `42.5 tok/s` *(`96%` · `3.07 s`)* | `48.1 / 46.8 / 43.1 / 39.0` *(`61.8`)* | `418 / 218 / 134` *(`464`)* | `19.7 / 34.9 tok/s` |
| `MTPLX v2.13.3` *(Opt Speed · DSpark)* | `17.2 GB` | `107.4 tok/s` *(`96%` · `0.43 s`)* | `78.8 / 81.1 / 88.0 / 74.9` *(`145.6`)* | `1,559 / 2,072 / 2,213` *(`2,329`)* | `66.3 / 68.3 tok/s` |
| `mlx-serve v26.11.4` *(oQ4e · DSpark)* | `16.9 GB` | `105.0 tok/s` *(`96%` · `0.45 s`)* | `98.1 / 81.2 / 60.8 / 48.4` *(`172.4`)* | `2,548 / 3,084 / 1,774` *(`4,265`)* | `82.5 / 121.4 tok/s` |
| `oMLX v0.8.4` *(oQ4e · DSpark)* | `16.9 GB` | `107.2 tok/s` *(`96%` · `0.37 s`)* | `97.4 / 77.8 / 91.3 / 77.0` *(`142.9`)* | `2,063 / 2,389 / 2,470` *(`3,068`)* | `77.5 / 131.9 tok/s` |
| **Dynamo `exl3` `v0.5.0`** *(2.49 bpw · Native NVFP4 QAT DF2)* | **`9.69 GB`** | `125.6 tok/s` *(`96%` · **`0.25 s`**)* | `105.7 / 100.5 / 94.2 / 87.6` *(`154.4`)* | `2,767 / 3,162 / 3,020` *(`4,152`)* | `124.5 / 214.7 tok/s` |
| **Dynamo `exl3` `v0.6.0`** *(2.49 bpw · `R≤64` NAX + Zero-KV Attn)*¶ | **`9.69 GB`** | `118.4 tok/s` *(`96%` · `0.28 s`)* | `112.6 / 96.9 / 102.2 / 81.7` *(`163.1`)* | `2,971 / 3,210 / 2,696` *(`4,607`)*¶ | `120.7 / 208.9 tok/s`¶ |
| **Dynamo `p12`** *(100% Lossless · stock DFlash2)* | `19.4 GB` | `137.5 tok/s` *(`96%` · **`0.25 s`**)* | `97.1 / 101.9 / 97.4 / 87.0` *(`159.9`)* | `2,366 / 2,283 / 2,125` *(`3,071`)* | `115.3 / 171.9 tok/s` |
| **Dynamo `turbo-v4`** *(G3 · stock DFlash2)* | `17.7 GB` | **`144.0 tok/s`** *(`96%` · **`0.25 s`**)* | `117.3 / 109.6 / 100.0 / 89.0` *(`194.3`)* | `2,248 / 2,250 / 2,136` *(`2,781`)* | `118.2 / 175.5 tok/s` |
| **Dynamo `turbo-v4` `v0.2.1`** *(G3 · QAT DF2 32K)*† | `17.7 GB` | `130.4 tok/s` *(`96%` · `0.29 s`)* | `125.4 / 112.3 / 104.1 / 98.0` *(`179.8`)* | `3,141 / 3,232 / 2,779` *(`4,634`)*† | `110.4 / 172.1 tok/s` |
| **Dynamo `turbo-v5` `v0.2.1`** *(24/24 NVFP4 · QAT DF2 INT8)* | `16.2 GB` | `140.3 tok/s` *(**`100%`** · `0.27 s`)* | `125.2 / 115.0 / 103.8 / 100.4` *(`186.3`)* | `3,215 / 3,540 /` **`3,263`** *(`4,763`)* | `133.8 / 199.2 tok/s` |
| **Dynamo `turbo-v5` `v0.3.0`** *(24/24 NVFP4 · Native NVFP4 QAT DF2)*‡ | `16.2 GB` | `143.2 tok/s` *(**`100%`** · `0.26 s`)* | `125.3 / 108.3 / 104.3 / 100.6` *(`193.5`)* | `2,939 / 3,179 / 3,014` *(`4,142`)*‡ | `128.6 / 202.6 tok/s` |
| **Dynamo `turbo-v5` `v0.4.0`** *(24/24 NVFP4 · GQA-3 Batch + NAX M≥5)*§ | `16.2 GB` | `130.1 tok/s` *(**`100%`** · `0.30 s`)*§ | `114.3 /` **`115.4`** `/ 103.7 / 99.1` *(`180.6`)* | `2,662 / 3,328 / 3,034` *(`3,809`)*§ | `141.3 / 208.4 tok/s` |
| **Dynamo `turbo-v5` `v0.5.0`** *(24/24 NVFP4 · `R≤32` Batch Spec + `mr` GQA-3)* | `16.2 GB` | `136.8 tok/s` *(**`100%`** · `0.27 s`)* | `121.6 / 114.0 / 107.9 / 97.3` *(**`195.5`**)* | `3,160 / 3,745 / 3,002` *(`4,620`)* | **`156.2`** `/ 231.5 tok/s` |
| **Dynamo `turbo-v5` `v0.6.0`** *(24/24 NVFP4 · `BM=128` MoE + Zero-KV Attn + `R≤64` Batch)*¶ | `16.2 GB` | `134.4 tok/s` *(`96%` · **`0.22 s`**)* | **`126.8`** `/ 113.6 /` **`110.6`** `/` **`102.1`** *(`194.1`)* | **`3,480`** `/` **`3,793`** `/ 3,022` *(**`5,231`**)*¶ | `154.4 /` **`247.9 tok/s`**¶ |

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
| **`p12`** *(100% bit-exact lossless)* | `19.4 GB` | `73.8 tok/s` | **`146.0`** / `109.9 tok/s` | `96.0%` / `88–92%` / `92.5%` | `2,934` / `245 tok/s` | `32K` WHT: **`87.4`**<br>`64K` WHT: **`60.7`** |
| **`fp8attn`** *(G2 KL21 `0.0040`)* | `19.1 GB` | `82.5 tok/s` | **`167.3 tok/s`** *(`252` burst)* | G2 `0/360` misses | `2,955` / `261 tok/s` | `32K` BF16: **`100.9`** |
| **`turbo-v4`** *(G3 KL21 `0.0073`)* | `17.7 GB` | `86.4 tok/s` | `151.7` / **`119.3 tok/s`** | `96.0%` / G3 `0/364` & `0/1206` misses | `3,540+` / `261 tok/s` *(`269` dec)* | `32K` BF16: `81.4`<br>`64K` WHT: `41.7` |
| **`turbo-v5`** *(24/24 MoE NVFP4)* | `16.2 GB` | `86.4 tok/s` *(`10.33 ms`)* | `134.4–158.8` / `102.7 tok/s` | `96–100%` / **`92.0%`** / `88.8%` *(within 2·SE)* | **`3,793`** *(HTTP 4K, `4,342` native)* / **`247.9`** *(HTTP `c=16`)* | `16K` dec: **`102.1`**<br>SSD reload: `157–186 ms` |
| **`exl3`** *(2.49 bpw EXL3 MoE + Block-FP8 dense)* | **`9.69 GB`** | **`87.7 tok/s`** *(plain)* | `118.4–125.6 tok/s` *(GSM8K · QAT DF2)* | **`96.0%`** / `84.0%` / `87.5%` | **`3,210`** *(HTTP 4K)* / `208.9–214.7` *(HTTP `c=16`)* | `16K` BF16: `87.6` |

### Hardware Roofline Utilization (Apple M5 Max)

- **`HeadScreen` Unembed:** `564.2 GB/s` (**100%** of sustained M5 Max DRAM ceiling) — `0.80–0.83 ms` exact greedy argmax over 200,058 tokens.
- **Zero-TG Dense FP8 NAX & Direct-Gather `BM=128` MoE NAX (`v0.6.0`):** Zero-threadgroup `half × fp8_e4m3` dense NAX hits **`60.7–61.0 TFLOP/s`** (**100%** of M5 Max NAX peak, `WoGate 1.15–1.18×`, `InProj 1.12–1.15×`, `LmHead 1.14–1.20×`, `rel_l2 = 0`); direct-gather `nax_nv_moe_{gu,dn}_m128` (`BM=128, BN=64, BK=64, GX=32`, 8 SGs = 256T, 16 KiB DB) reaches **`52.3 TF/s`** (`5.31 ms` @ `T=2048` Bal, `1.11×` over `BM=96`), paired with `nax_mx_moe_{gu,dn}_f16_m128` (`1.05–1.09×`) and EXL3 `BM=64, BN=128, BK=32` `32×32×32` NAX MMA (`43.70 TF/s` K2).
- **Zero-KV Direct Prefill Attention & Vectorized `192T` Loop/Conv/Router (`v0.6.0`):** Zero-KV-SRAM direct-device `ink_attn_prefill_nax_s6_direct` (`6,912 B <= 8 KiB`, **`1.32–1.39×`** faster SWA/Full prefill attn at `T=2048`, **`1.27×`** at `T=4096`), `192T` (`3×float4`) vectorized `convmix`/`attnres_pair`/`norm_y`/`msg_pre` (`-42.1%` convmix), zero-`out_pair` `ink_loop_down_nax_direct`, and 1-dispatch `ink_route_nax_topk_fused` drive native 4K burst TTFT down to **`953.6 ms` (`4,342.1 tok/s`, `+15.6%` over `v0.5.0`)**.
- **`R≤64` Batched Speculation, `mr3`/`mr6` GQA-3 Attention, & Native `NVFP4_G16` `DFlash2` (`v0.3.0–v0.6.0`):** `470.6 GB/s` `R=1` (`3.91 ms`) and `504.6 GB/s` `B=16` (**93%** of DRAM ceiling); direct-gather `nax_nv_moe_{gu,dn}_f16_m64` (`R=17..64` NVFP4) + `exl3 NaxM32` (`R=25..64`) + `mr2`/`mr3`/`mr4`/`mr6_g3_batch` GQA-3 attention (`1.62–1.66×`) + `R≤64` fast-batch `DFlash2` (`B=16 K=3 R=64` in `2.68 ms`, `B=4 K=5 R=24`; native `NVFP4_G16` `M=8 K=7` in **`1.430 ms`**) + `R≤64` zero-bias Mode B (`T=1.0`: `239.0 tok/s` `B=4`, `450.2 tok/s` `B=16`).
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
