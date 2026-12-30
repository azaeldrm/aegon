# `aegon` Benchmarks & Evolution Log

Authoritative hardware benchmarks (`--temp 0`, zero proprietary vendor SDKs) and append-only milestone log from Milestone 0 onward.

- **Primary flagship device:** **Samsung Galaxy S24 Ultra (`SM-S928U1`)** — Snapdragon 8 Gen 3 (`1× Cortex-X4 + 5× Cortex-A720 + 2× Cortex-A520`, 12 GB LPDDR5X / `10.82 GiB` `MemTotal`), Adreno 750 GPU (`V@0762.48.1`, Vulkan 1.3, DP4A), Hexagon v75 NPU (4× 128B HVX + clean-room HMX + 8 MB VTCM, UDMA mode 1, SELinux Enforcing, `libaegon_dsp_skel.so`), Android 17 SDK 37.
- **Mid-generation 8 GB device:** **Samsung Galaxy Z Flip 4 (`SM-F721U1`)** — Snapdragon 8+ Gen 1 (`SM8475`, 8 GB RAM / `7.10 GiB` `MemTotal`), Adreno 730 GPU (Vulkan 1.1, no DP4A), Hexagon v69 NPU (clean-room HMX + HVX + 8 MB VTCM, `libaegon_dsp_skel_v68.so` — `fastrpc.rs` routes `0x68 <= arch < 0x75` to `libaegon_dsp_skel_v68.so` and `arch >= 0x75` to `libaegon_dsp_skel.so`), Android 14 SDK 34.
- **Entry / older 6 GB device:** **Samsung Galaxy S21 FE 5G (`SM-G990U`)** — Snapdragon 888 (`SM8350`, 6 GB RAM / `5.24 GiB` `MemTotal`), Adreno 660 GPU (`V@0530.0`, Vulkan `1.1.128`, no DP4A), Hexagon v68 NPU (clean-room HMX + HVX + 4 MB VTCM, `libaegon_dsp_skel_v68.so`), Android 14 SDK 34.

---

## 0. Current Grounded Benchmarks (2026-12-30)

All headline tables in Sections `0.1`–`0.7` below were measured under one unified, reproducible discipline (cool-gated `<= 36.0 °C` preflight, `/proc/meminfo` `MemAvailable` settled, headless CLI `scripts/bench-phone.py`, `--temp 0`, `ctx=4096`, `AEGON_SPECULATIVE=0` unless a draft model is listed, `--max-tokens 128`, deterministic `prompt_512.txt`, `64 MiB` peak swap limit for dense runs, and `200 ms` memory sampling). Non-system user apps were force-stopped + `am kill-all` on S24 Ultra, Z Flip 4 GPU, and S21 FE GPU runs; Z Flip 4 screen-on NPU runs and S21 FE NPU runs kept `force_stop_skipped: true`. All `site/` benchmark numbers map directly to these tables.

- **Unified RAM Metric (`Honest Peak RAM`):** `max(ΔMemAvailable, Peak_PSS + SwapPss)` sampled every `200 ms` across load, prefill, and decode, paired with non-reclaimable `ΔMemAvailable` (`Settled_MemAvailable - min(MemAvailable)`) and `Post - Min` cross-check. See Section `0.5` for the controlled `mmap` vs `--no-mmap` proof.
- **Unified build verified across all three phones (`f2b78af`):**
  - `aegon-cli` (`2b7b6e657521fa7fdf70a63ea15eb3b79c8902f1be8c2ead425a0bcc8137ec17`)
  - `libaegon.so` (`67c68b7fbeb07b28ff4520c3bf566a53d5d86ce12078d62522d53583d8d43a1d`)
  - `libaegon_dsp_skel.so` (`b3fb06fadd21313365d01a04b783e34d3448bf83edcd427ad8586c0cedaeaede` — Hexagon v75+)
  - `libaegon_dsp_skel_v68.so` (`e1b20ff11b117c441a1e09e85b01c99fe06a8610120751a8329d434045504eff` — Hexagon v68/v69/v73/v74)
- **Earlier baseline binaries referenced where noted:**
  - `7d749f6` / `8acef5b` (used for S24 Ultra `Qwen4-35B-A3B` in `0.1`, `0.3`, and `mmap` forensics in `0.5`): `aegon-cli` (`6d410e344bd9f17596a1d451fab3dbf85de1bdb6c1ff3db630f312391272d16a`), `libaegon.so` (`75dde9b85c7b63db0cded92d77edf2971cbc9134108e8ca8e7391ce053b228f2`), `libaegon_dsp_skel.so` (`ac6c9ce98bb38472b03dc59c42ecc2dff5e07fe43549f40c2968d420861a7b65`).
  - `888bc19` (S21 FE PR #15 Vulkan-only baseline & default-margin refusal for `Granite 4.2 3B`): `aegon-cli` (`3d3690988638d11f070e8caa5976c1e6709dcb121ca84ca1a20aaa2569646d2d`), `libaegon.so` (`7da2c42de6b3483c12f4e017835ecabad40ca1e9db15910a5340e40f2dd2df16`), `libaegon_dsp_skel.so` (`ac6c9ce98bb38472b03dc59c42ecc2dff5e07fe43549f40c2968d420861a7b65`).
  - Upstream `llama.cpp` `7bbd213072` (`llama.cpp 1.2.0-dev` / `ggml 1.3.0`, ARMv8.2-A+fp16+dotprod+i8mm): `llama-bench` (`d09f247537b677a9b9007dc37afa7144e7344dd634b2e5f83976a681eb504dad`), `llama-cli` (`adea3bb63ed361c7a4f8f06ad7a864a40b7de03d74bd47da08ee0821b9c84354`), run in its best-foot-forward 6-core performance-pinned CPU config (`-dev none -ngl 0 -t 6 -C 0xFC --cpu-strict 1 -p 512 -n 128 -r 1`).

### 0.1 S24 Ultra Head-to-Head Headline Table (`f2b78af` Dense, `7d749f6` Qwen4, `ctx=4096`, `SPEC=0`)

`Aegon` Hexagon v75 NPU (clean-room HMX prefill + HVX/UDMA decode) vs `Aegon` Vulkan GPU (Adreno 750) vs upstream `llama.cpp` (`7bbd213072`) best-foot-forward CPU (`-dev none -t 6 -C 0xFC --cpu-strict 1 -r 1`). Dense models use published `q4` `.aegon` (`f2b78af`, `2026-12-30`, `results-s24.json`, `SwapPss = 0.0 MiB` on every dense Aegon run) vs `Q4_K_M` GGUF; `Qwen4-35B-A3B` uses flagship `L` (`fitq-t4hc-6p9`, `17.20 GiB` / `18.47 GB`, `7d749f6`, `2026-12-29`, `--prewarm-wait`) vs `Q2_K` split GGUF (`25.94 GiB`).

| Model | Engine & Backend | Start Temp / Batt | Load (s) | Prefill `~512` (tok/s) | Decode `tg128` (tok/s) | `ΔMemAvailable` (`Post-Min`) | `Peak_PSS` [`Anon` / `File` / `Shmem`] | `VmHWM` | Honest Peak (`max(ΔMA, PSS+Sw)`) | Output Sanity |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`Qwen3.5-2B`** | **`Aegon` Hexagon NPU** (`f2b78af`) | `27.4 °C / 24%` | `1.56` | **`470.63`** *(562t)* | `35.76` *(127t)* | **`1,087.6 MiB`** (`1.06 GiB`) *(`1,212.3`)* | **`1,075.6 MiB`** [`51.6` / `1,023.9` / `0.0`] | **`1,079.3 MiB`** | **`1.06 GiB`** | Bit-identical to CPU |
| `Qwen3.5-2B` | `Aegon` Vulkan GPU (`f2b78af`) | `27.8 °C / 25%` | `5.23` | `197.57` *(562t)* | **`37.64`** *(127t)* | `1,227.9 MiB` (`1.20 GiB`) *(`1,248.9`)* | `1,435.8 MiB` [`75.6` / `297.1` / `1,063.1`] | `1,455.1 MiB` | `1.40 GiB` | Bit-identical to CPU |
| `Qwen3.5-2B` | `llama.cpp` CPU *(default `mmap`, `-r 1`)* | `35.3 °C / 40%` | — | `146.10` *(512t)* | `28.82` *(128t)* | `1,304.4 MiB` (`1.27 GiB`) *(`1,367.5`)* | `2,592.5 MiB` [`1,365.9` / `1,225.9` / `0.7`] | `2,597.2 MiB` | `2.53 GiB` | Coherent (`llama-cli`) |
| **`Gemma 4 E2B`** | **`Aegon` Hexagon NPU** (`f2b78af`) | `29.8 °C / 28%` | `1.96` | **`1,054.67`** *(567t)* | **`25.21`** *(127t)* | **`1,278.0 MiB`** (`1.25 GiB`) *(`1,421.2`)* | **`1,307.8 MiB`** [`70.0` / `1,237.8` / `0.0`] | **`1,311.4 MiB`** | **`1.28 GiB`** | Bit-identical to CPU |
| `Gemma 4 E2B` | `Aegon` Vulkan GPU (`f2b78af`) | `30.0 °C / 28%` | `5.75` | `611.84` *(567t)* | `24.17` *(127t)* | `1,422.4 MiB` (`1.39 GiB`) *(`1,431.1`)* | `2,561.9 MiB` [`86.8` / `1,246.5` / `1,228.6`] | `2,674.4 MiB` | `2.50 GiB` | Bit-identical to CPU |
| `Gemma 4 E2B` | `llama.cpp` CPU *(default `mmap`, `-r 1`)* | `35.0 °C / 40%` | — | `221.61` *(512t)* | `24.05` *(128t)* | `1,180.2 MiB` (`1.15 GiB`) *(`1,440.0`)* | `4,418.2 MiB` [`1,459.1` / `2,958.5` / `0.6`] | `4,424.5 MiB` | `4.31 GiB` | Coherent (`llama-cli`) |
| **`Qwen3.5-4B`** | **`Aegon` Hexagon NPU** (`f2b78af`) | `30.3 °C / 29%` | `3.73` | **`188.38`** *(562t)* | `16.62` *(127t)* | **`2,439.2 MiB`** (`2.38 GiB`) *(`2,496.1`)* | **`2,332.7 MiB`** [`52.2` / `2,280.5` / `0.0`] | **`2,336.4 MiB`** | **`2.38 GiB`** | Bit-identical to CPU |
| `Qwen3.5-4B` | `Aegon` Vulkan GPU (`f2b78af`) | `30.8 °C / 30%` | `7.34` | `87.57` *(562t)* | **`18.92`** *(127t)* | `2,587.8 MiB` (`2.53 GiB`) *(`2,578.4`)* | `2,848.2 MiB` [`75.5` / `378.3` / `2,394.4`] | `2,864.8 MiB` | `2.78 GiB` | Bit-identical to CPU |
| `Qwen3.5-4B` | `llama.cpp` CPU *(default `mmap`, `-r 1`)* | `35.3 °C / 39%` | — | `50.43` *(512t)* | `11.62` *(128t)* | `2,763.2 MiB` (`2.70 GiB`) *(`2,809.0`)* | `5,432.9 MiB` [`2,817.2` / `2,615.0` / `0.7`] | `5,438.1 MiB` | `5.31 GiB` | Coherent (`llama-cli`) |
| **`Gemma 4 E4B`** | **`Aegon` Hexagon NPU** (`f2b78af`) | `31.5 °C / 31%` | `3.89` | **`366.23`** *(567t)* | `13.77` *(127t)* | **`2,597.1 MiB`** (`2.54 GiB`) *(`2,686.3`)* | **`2,580.0 MiB`** [`72.8` / `2,507.2` / `0.0`] | **`2,583.2 MiB`** | **`2.54 GiB`** | Coherent technical prose |
| `Gemma 4 E4B` | `Aegon` Vulkan GPU (`f2b78af`) | `31.8 °C / 32%` | `7.89` | `206.97` *(567t)* | **`15.95`** *(127t)* | `2,805.6 MiB` (`2.74 GiB`) *(`2,708.5`)* | `5,105.4 MiB` [`88.4` / `2,517.0` / `2,499.9`] | `5,171.5 MiB` | `4.99 GiB` | Coherent technical prose |
| `Gemma 4 E4B` | `llama.cpp` CPU *(default `mmap`, `-r 1`)* | `33.4 °C / 35%` | — | `57.65` *(512t)* | `10.54` *(128t)* | `2,582.6 MiB` (`2.52 GiB`) *(`2,854.0`)* | `6,549.8 MiB`¹ [`2,120.3` / `4,429.5` / `0.0`] | `6,568.5 MiB` | `6.52 GiB`¹ | Coherent (`llama-cli`) |
| **`Qwen4-35B-A3B`** *(MoE `L` `fitq-t4hc-6p9`)* | **`Aegon` Hexagon NPU** (`7d749f6`, default `1.5G` reserve, `--prewarm-wait`) | `35.7 °C / 99%` | `8.27` | **`12.79`** *(573t)* | **`15.00`** *(127t, `8,468.6 ms`)* | `5,644.4 MiB` (`5.51 GiB`) *(`5,835.3` / `5.70 GiB`)*² | **`3,030.3 MiB`** [`2,168.4` / `861.9` / `0.0`] | **`3,057.3 MiB`** | **`5.51 GiB`**² | Coherent technical prose (`minAvail 1.34 GiB`, 0 warnings) |
| `Qwen4-35B-A3B` *(MoE `L` `fitq-t4hc-6p9`)* | `Aegon` Vulkan GPU (`7d749f6`, default `1.5G` reserve, `--prewarm-wait`) | `33.8 °C / 19%` | `19.40` | `6.44` *(573t)* | `5.77` *(127t)* | `5,666.4 MiB` (`5.53 GiB`) *(`5,491.6` / `5.36 GiB`)* | `6,950.6 MiB` [`1,808.4` / `889.9` / `4,252.4`] | `7,098.5 MiB` | `6.79 GiB` | Coherent technical prose (`minAvail 1.40 GiB`) |
| `Qwen4-35B-A3B` *(`Q2_K` `25.94 GiB` split GGUF)* | `llama.cpp` CPU *(`mmap --repack 0`, `timeout 120`)* | `35.5 °C / 22%` | — | `7.01` *(pp128)* | **`< 0.16`** *(timed out before `tg16`)* | — *(25.94 GiB `mmap` file thrashing)* | — | — | `25.94 GiB` *(mapped file)* | Timed out / dropped `adb` (`offline`) |

¹ On `Gemma 4 E4B` `llama.cpp` CPU, memory pressure pushed `125.7 MiB` into zRAM (`SwapPss = 128,724 kB`), giving `Peak_PSS + SwapPss = 6,675.5 MiB` (`6.52 GiB`). Every dense `Aegon` run had `SwapPss = 0.0 MiB`.
² On `Qwen4-35B-A3B` `L` Hexagon (`hex_L_c4096_r1p5g`, default `1536 MiB` reserve matching Vulkan, `load 8,273.6 ms`, prewarm `10,764.4 ms`, `9,049/10,240 = 88.4%` experts in T1 `4,693` + T2 `4,356` = `4,439.2 MiB` @ `408.0 MiB/s`, `cap_reached`, `0` headroom warnings, `minAvail 1,374.6 MiB = 1.34 GiB`), `ΔMemAvailable` (`5.51 GiB`, `Post - Min = 5.70 GiB`) exceeds `max(PSS + SwapPss)` (`3.13 GiB`) because pinned DSP ION/DMA-buf T1 allocations (`pinned=3.69 GiB`) live in kernel non-reclaimable memory rather than userspace `Pss`. Peak compressed-memory swap across the run reached `1,358.0 MiB` (`1.33 GiB`) on Hexagon and `875.9 MiB` on Vulkan (`expert_cache_swap`, above the `64 MiB` limit used for dense models). On a clean `1G`-reserve comparison (`hex_L_c4096_r1g`, `9,570/10,240` experts), prefill rose to `16.07 tok/s` but decode fell to `13.80 tok/s` (`6.22 GiB` Honest Peak, `minAvail 0.92 GiB`) because `< 1.0 GiB` headroom kept Android `kswapd` holding `1.28–1.48 GiB` of T2 in zRAM through decode, whereas the default `1.5G` reserve kept decode-window `SwapPss` down to `103–306 MiB` (`15.00 tok/s` decode, `-0.71 GiB` RAM). Vulkan (`qwen4_L_vk_512_c4096`, default `1.5G` reserve): `load 19,399.4 ms`, prewarm `6,776.8 ms`, `9,192/10,240 = 89.8%` experts in T1 `5,882` + T2 `3,310` = `4,503.4 MiB` @ `664.5 MiB/s`, decode-window `SwapPss 1.8 MiB`, `minAvail 1,428.8 MiB = 1.40 GiB`.
³ Note on `llama.cpp` `Qwen4-35B-A3B`: `llama.cpp` ran a `Q2_K` `25.94 GiB` split GGUF on a `128`-token prompt (`7.01 tok/s`) and timed out before completing `tg16` (`< 0.16 tok/s`); its `25.94 GiB` figure is the size of the mapped file on flash, not resident RAM used.

**Speedup & RAM Advantage Summary (`Aegon` vs Cool `-r 1` `llama.cpp` CPU):**

| Model | Prefill `~512` (`HMX / llama`) | Prefill `~512` (`Vk / llama`) | Decode `tg128` (`HMX / llama`) | Decode `tg128` (`Vk / llama`) | Honest Peak RAM (`llama / HMX`) | RAM Saved (`llama - HMX`) | Non-Reclaimable `Post-Min` (`HMX` vs `llama`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen3.5-2B`** | **`3.22×`** (`470.6` vs `146.1`) | **`1.35×`** (`197.6` vs `146.1`) | **`1.24×`** (`35.8` vs `28.8`) | **`1.31×`** (`37.6` vs `28.8`) | **`2.38×` less** (`1.06` vs `2.53 GiB`) | **`1.47 GiB`** | `1.18` vs `1.34 GiB` (`1.13×` less) |
| **`Gemma 4 E2B`** | **`4.76×`** (`1,054.7` vs `221.6`) | **`2.76×`** (`611.8` vs `221.6`) | **`1.05×`** (`25.2` vs `24.1`) | `1.00×` (`24.2` vs `24.1`) | **`3.38×` less** (`1.28` vs `4.31 GiB`) | **`3.04 GiB`** | `1.39` vs `1.41 GiB` (`1.01×` less) |
| **`Qwen3.5-4B`** | **`3.74×`** (`188.4` vs `50.4`) | **`1.74×`** (`87.6` vs `50.4`) | **`1.43×`** (`16.6` vs `11.6`) | **`1.63×`** (`18.9` vs `11.6`) | **`2.23×` less** (`2.38` vs `5.31 GiB`) | **`2.92 GiB`** | `2.44` vs `2.74 GiB` (`1.13×` less) |
| **`Gemma 4 E4B`** | **`6.35×`** (`366.2` vs `57.7`) | **`3.59×`** (`207.0` vs `57.7`) | **`1.31×`** (`13.8` vs `10.5`) | **`1.51×`** (`16.0` vs `10.5`) | **`2.57×` less** (`2.54` vs `6.52 GiB`) | **`3.98 GiB`** | `2.62` vs `2.79 GiB` (`1.06×` less) |
| **`Qwen4-35B-A3B` (`L`)** | **`1.82×`** (`12.79` vs `7.01` `pp128`) | `0.92×` (`6.44` vs `7.01` `pp128`) | **`> 94×`** (`15.00` vs `< 0.16`) | **`> 36×`** (`5.77` vs `< 0.16`) | **`5.51 GiB`** vs `25.94 GiB` file | — | Hexagon `1.99×` pp / `2.60×` tg / `2.35×` load / `1.23×` less RAM vs Vk |

*(Because `llama.cpp` was benchmarked single-shot `-r 1` on a cool `33.4–35.3 °C` phone with optimal 6-core performance pinning `-dev none -t 6 -C 0xFC --cpu-strict 1` — which boosted `Qwen3.5-2B` `pp128` `13.2×` over default unpinned `-t 6` — its speeds here are 15–26% higher than warmed `-r 3` runs. Even against this peak cool CPU baseline, `Aegon` Hexagon HMX is `3.22×–6.35×` faster on dense prefill, `1.05×–1.43×` faster on decode [`1.00×–1.63×` Vulkan], and uses `2.23×–3.38×` less Peak RAM. On `Gemma 4 E2B` NPU, TTFT for the `567`-token prompt is `0.54 s` [`0.49 s` for 512 tokens]; Vulkan TTFT is `0.84 s` for 512 tokens.)*

### 0.2 S24 Ultra Remaining Models (`f2b78af`, `ctx=4096`, `SPEC=0`) & Draft-Model Runs

Measured with the unified `f2b78af` binary (`2026-12-30`, `results-s24.json` and `results-s24-granite8b.json`, `prompt_512.txt`, `ctx=4096`, `--max-tokens 128`, `200 ms` sampler; `SwapPss = 0.0 MiB` on every run):

| Model | Engine & Backend | Start Temp / Batt | Load (s) | Prefill `~512` (tok/s) | Decode `tg128` (tok/s) | `ΔMemAvailable` (`Post-Min`) | `Peak_PSS` [`Anon` / `File` / `Shmem`] | `VmHWM` | Honest Peak (`max(ΔMA, PSS)`) | Output Sanity |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`LFM3-1.7B`** (`0.98 GB`, `6 GB`) | **`Aegon` Hexagon NPU** | `24.5 °C / 20%` | `1.47` | **`639.23`** *(588t)* | **`40.40`** *(127t)* | **`949.9 MiB`** (`0.93 GiB`) *(`1,050.9`)* | **`977.9 MiB`** [`40.8` / `937.1` / `0.0`] | **`1,002.2 MiB`** | **`0.96 GiB`** | Bit-identical to CPU |
| `LFM3-1.7B` (`0.98 GB`, `6 GB`) | `Aegon` Vulkan GPU | `25.1 °C / 21%` | `5.27` | `340.22` *(588t)* | `40.13` *(127t)* | `1,053.4 MiB` (`1.03 GiB`) *(`1,283.9`)* | `1,202.5 MiB` [`64.9` / `157.4` / `980.2`] | `1,241.5 MiB` | `1.17 GiB` | Bit-identical to CPU |
| **`MiniCPM5-2B`** (`1.42 GB`, `8 GB`) | **`Aegon` Hexagon NPU** | `26.5 °C / 23%` | `1.83` | **`421.29`** *(557t)* | `27.63` *(127t)* | **`1,269.1 MiB`** (`1.24 GiB`) *(`1,376.6`)* | **`1,258.6 MiB`** [`37.4` / `1,221.2` / `0.0`] | **`1,268.9 MiB`** | **`1.24 GiB`** | Bit-identical to CPU |
| `MiniCPM5-2B` (`1.42 GB`, `8 GB`) | `Aegon` Vulkan GPU | `26.9 °C / 23%` | `5.44` | `228.48` *(557t)* | **`29.36`** *(127t)* | `1,359.3 MiB` (`1.33 GiB`) *(`1,427.7`)* | `1,384.7 MiB` [`61.7` / `23.1` / `1,299.9`] | `1,485.1 MiB` | `1.35 GiB` | Bit-identical to CPU |
| **`Granite 4.2 3B`** (`2.06 GB`, `8 GB`) | **`Aegon` Hexagon NPU** | `28.5 °C / 26%` | `2.89` | **`264.45`** *(595t)* | `18.57` *(127t)* | **`1,841.1 MiB`** (`1.80 GiB`) *(`2,097.1`)* | **`1,865.6 MiB`** [`26.4` / `1,839.1` / `0.0`] | **`1,868.7 MiB`** | **`1.82 GiB`** | Bit-identical to CPU |
| `Granite 4.2 3B` (`2.06 GB`, `8 GB`) | `Aegon` Vulkan GPU | `29.0 °C / 27%` | `6.80` | `120.99` *(595t)* | **`20.64`** *(127t)* | `2,040.5 MiB` (`1.99 GiB`) *(`2,136.8`)* | `2,074.5 MiB` [`50.1` / `25.1` / `1,999.2`] | `2,100.6 MiB` | `2.03 GiB` | Bit-identical to CPU |
| **`Nemotron-Dory2.0-4B`** (`2.28 GB`, 2 loops) | **`Aegon` Hexagon NPU** | `32.4 °C / 33%` | `2.92` | **`173.57`** *(571t)* | `12.66` *(127t)* | **`2,107.8 MiB`** (`2.06 GiB`) *(`2,138.8`)* | **`2,005.5 MiB`** [`31.8` / `1,973.7` / `0.0`] | **`2,008.1 MiB`** | **`2.06 GiB`** | Coherent technical prose |
| `Nemotron-Dory2.0-4B` (`2.28 GB`, 2 loops) | `Aegon` Vulkan GPU | `32.6 °C / 34%` | `6.70` | `99.25` *(571t)* | **`16.43`** *(127t)* | `2,259.8 MiB` (`2.21 GiB`) *(`2,280.9`)* | `2,176.0 MiB` [`60.8` / `45.4` / `2,069.8`] | `2,382.7 MiB` | `2.21 GiB` | Coherent technical prose |
| **`Granite 4.2 8B`** *(FITQ 2.5-bit, `2.96 GB`)* | **`Aegon` Hexagon NPU** | `34.7 °C / 40%` | `4.78` | **`27.45`** *(595t)* | **`5.28`** *(127t)* | **`2,996.4 MiB`** (`2.93 GiB`) *(`3,066.1`)* | **`2,644.3 MiB`** [`27.0` / `2,617.3` / `0.0`] | **`2,647.2 MiB`** | **`2.93 GiB`** | Coherent technical prose |
| `Granite 4.2 8B` *(FITQ 2.5-bit, `2.96 GB`)* | `Aegon` Vulkan GPU | `35.1 °C / 41%` | `11.29` | `7.33` *(595t)* | `0.99` *(127t)* | `3,085.1 MiB` (`3.01 GiB`) *(`3,123.4`)* | `3,028.3 MiB` [`51.3` / `28.7` / `2,948.4`] | `3,043.1 MiB` | `3.01 GiB` | Coherent technical prose |
| `Granite 4.2 8B` *(catalog `q4`, `4.95 GB`)* | `Aegon` Vulkan GPU *(Vulkan-only)* | — | — | `69` | `8.2` *(up to `9.7`)* | — | — | — | **`4.86 GiB`** | Published catalog 4-bit (see Section O) |

**S24 Ultra Draft-Model Runs (`f2b78af`, `ctx=4096`, `SwapPss = 0.0 MiB` — separated from `SPEC=0` tables above):**

| Model + Drafter | Backend | Start Temp / Batt | Load / Draft Load | Prefill `~512` (tok/s) | Decode `tg128` (tok/s) | Acceptance (`MTP` / `n-gram`) | Mean tok/step | `ΔMemAvailable` | `Peak_PSS` | `VmHWM` | Honest Peak | Parity |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`Qwen3.5-2B` + `qwen_mtp`** | **Hexagon NPU** | `28.3 °C / 26%` | `0.42 s` / `303.0 ms` | `476.05` *(562t)* | **`46.66`** (`46.7` rounded, **`1.30×`**) | `63/112` (56 rds) / `0/3` (1 rd) | `1.98` | `1,264.4 MiB` | `1,078.4 MiB` | `1,092.5 MiB` | **`1.23 GiB`** | Lossless match |
| **`LFM3-1.7B` + `lfm3_dspark`** | **Hexagon NPU** | `25.9 °C / 22%` | `0.36 s` / `1,016.2 ms` | `587.65` *(588t)* | **`41.75`** (`41.8` rounded, **`1.03×`**) | `10/10` (3 rds) / `5/11` (9 rds) | `1.13` | `1,225.6 MiB` | `1,009.5 MiB` | `1,031.0 MiB` | **`1.20 GiB`** | Lossless match |

- **Earlier Vulkan drafter note (`7d749f6`, `2026-12-29`):** `LFM3-1.7B` + official `lfm3_dspark` drafter (`Aegon` Vulkan GPU, `28.3 °C / 34%`, `ctx=4096`): prefill `588t = 356.94 tok/s`, **drafted decode `127t = 48.22 tok/s`** (`2.27 tok/step`, `71/128` MTP accepted across 51 rounds, `0/3` n-gram), `ΔMemAvailable = 1,334.8 MiB` (`1.30 GiB`), `Peak_PSS = 1,402.3 MiB` (`1.37 GiB`; `Anon 141.0` / `File 208.5` / `Shmem 1,052.9`), `VmHWM = 1,555.6 MiB` (`1.52 GiB`), Honest Peak `1.37 GiB`.

### 0.3 S24 Ultra `Qwen4-35B-A3B` `ctx=2048` 2-Turn `--prewarm-wait` Highlights (PR #12 + PR #14, `8acef5b`)

Separated from the `ctx=4096` headline table in Section `0.1`: live 2-turn `--prewarm-wait` runs on S24 Ultra (`AEGON_PROFILE=1`, `AEGON_MOE_PREWARM=1`, `AEGON_SPECULATIVE=0`, `--temp 0`, `--max-tokens 128`, `--max-ctx 2048`, unplugged `23% -> 14%`, `33.9–36.5 °C`, `8/8` `rc=0`, zero crashes, zero KGSL errors). Packs: **`M`** (`fitq-t4hc-5p7`, `17,260,485,888 B`, `5.72 GB` active RAM) and **`L`** (`fitq-t4hc-6p9`, `18,471,394,560 B`, `6.90 GB` active RAM).

| Run | Pack / Backend / Reserve | Load (ms) | Prewarm Wait (`experts`, `MiB/s`, `status`) | Prefill (tok/s) | Decode (tok/s) | Turn 1 / Turn 2 Decode | Comb. Hit / Flash MiB (`path`) | `minAvail` / `PeakRSS` (MiB) | Verification |
| :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `hex_M_r1g_needle` | `M` / **Hexagon** / `1G` | **`518.3`** | `4,791.0 ms` (`10,007/10,240`, `779.6`, `cap_reached`) | **`23.46`** *(T1 `23.87`)* | **`18.00`** | **`18.83`** / **`17.24`** | **`99.81%`** / **`110.3`** (`-96.4%`, `bounce`) | `2,333` / `3,384.7` | `ORION-9472`, bit-exact `97f80c4a` |
| `hex_M_r1p5g_prose` | `M` / **Hexagon** / `1.5G` *(default)* | `963.7` | `4,691.0 ms` (`10,007/10,240`, `796.2`, `cap_reached`) | **`18.25`** *(T1 `19.33`)* | **`17.13`** | **`17.06`** / **`17.21`** | **`99.84%`** / **`93.7`** (`-96.1%`, `bounce`) | `2,389` / `3,398.3` | Bit-exact `42aa77fd`, `load_wait 0.3 ms` T2 |
| `hex_M_r1g_prose` | `M` / Hexagon / `1G` | `4,107.0` | `4,818.6 ms` (`10,007/10,240`, `775.1`, `cap_reached`) | `19.25` | `16.12` | `17.06` / `15.29` | `99.85%` / `93.0` (`-96.1%`, `bounce`) | `2,520` / `3,202.2` | Bit-exact `42aa77fd` |
| `hex_L_r1g_needle` | `L` / **Hexagon** / `1G` | `6,413.2` | `7,054.9 ms` (`10,032/10,240`, `691.7`, `cap_reached`) | **`19.18`** *(T1 `19.82`)* | **`16.19`** | **`17.64`** / `14.97` | **`99.81%`** / **`133.3`** (`-96.7%`, `bounce`) | `1,024` / `3,692.3` | `ORION-9472`, bit-exact `3fc3a20a` |
| `hex_L_r1g_prose` | `L` / Hexagon / `1G` | `3,588.0` | `6,584.2 ms` (`10,032/10,240`, `741.2`, `cap_reached`) | `13.49` | `15.96` | `15.97` / `15.95` | `99.82%` / `129.5` (`-87.9%`, `bounce`) | `1,074` / `3,305.5` | Bit-exact `446bdeae` |
| `vk_L_r1p5g_prose` | `L` / **Vulkan** / `1.5G` *(default)* | `6,035.9` | `5,440.6 ms` (`8,984/10,240`, `810.6`, `cap_reached`) | **`9.20`** | **`5.97`** | `gpu=133.4 ms` | **`99.27%`** / `472.1` (`direct`, 0 bounce) | `1,526` / `7,242.6` | New Vk 35B record (`+11.6%` vs `5.35`), `cap_shrinks=9` |
| `vk_M_r1p5g_prose` | `M` / Vulkan / `1.5G` | `2,238.2` | `4,875.3 ms` (`10,040/10,240`, `771.4`, `cap_reached`) | `9.75` | `5.10` | `gpu=156.6 ms` | `99.84%` / `78.2` (`direct`, 0 bounce) | `2,298` / `7,205.9` | Coherent prose |
| `vk_M_r1g_needle` | `M` / Vulkan / `1G` | `1,869.5` | `4,948.3 ms` (`10,040/10,240`, `759.9`, `cap_reached`) | `8.19` | `4.46` | `gpu=139.1 ms` | `99.87%` / `94.6` (`direct`, 0 bounce) | `2,123` / `7,179.8` | Exact `ORION-9472` + verbatim Notes 3 & 4 |

- **Flash I/O reduction:** `--prewarm-wait` cut demand flash reads by **`-96.1%` to `-96.7%`** on Hexagon (`M` prose `2,417.8 -> 93.7 MiB`, `M` needle `3,101.9 -> 110.3 MiB`, `L` needle `4,027.1 -> 133.3 MiB`) with 100% bit-exact MD5 parity against prior non-waited Hexagon runs (`2836bfd`).
- **True zero-copy `O_DIRECT` on Vulkan:** All 3 Adreno 750 runs achieved `path=direct` (`bounce_reads=0`) with `99.27–99.87%` combined T1+T2 hit rates and live elastic pressure trimming (`freed_pressure=272.0 MiB` on `vk_L_r1p5g_prose`).

### 0.4 Official First-Party BF16 Quality Retention (`Qwen4-35B-A3B`)

Full **1,028-item** (`1,018` scored + `10` open-ended) native BF16 reference evaluation (`transformers 5.27.1` stock `Qwen4MoeTextDecoderLayer`, 2× RTX 3090 + pinned host RAM + L01 PLE `mmap`, `--temp 0` greedy, `70.54 min` wall time) vs `aegon` flagship `fitq_t4hc_6p9` (`L`, `17.20 GiB`):

| Benchmark / Subcategory | Official BF16 (Native HF) | `aegon` `fitq_t4hc_6p9` | Delta (pp) | % of BF16 Retained |
| :--- | :---: | :---: | :---: | :---: |
| **`Suite82` (overall)** | **79/82 (96.34%)** | **78/82 (95.12%)** | **-1.22** | **98.73%** |
| — `suite82/math` | 50/50 (100.00%) | 50/50 (100.00%) | +0.00 | 100.00% |
| — `suite82/code` | 20/20 (100.00%) | 18/20 (90.00%) | -10.00 | 90.00% |
| — `suite82/instr` | 9/10 (90.00%) | 8/10 (80.00%) | -10.00 | 88.89% |
| — `suite82/needle613` & `needle1446` | 0/2 *(safety refusal)* | 2/2 (100.00%) | +100.00 | — *(core 80: 76/79 = 96.20%)* |
| **`Battery78` (overall)** | **77/78 (98.72%)** | **73/78 (93.59%)** | **-5.13** | **94.81%** |
| — `battery78/json_tool` | 25/25 (100.00%) | 24/25 (96.00%) | -4.00 | 96.00% |
| — `battery78/math` | 25/25 (100.00%) | 24/25 (96.00%) | -4.00 | 96.00% |
| — `battery78/recall` | 16/16 (100.00%) | 16/16 (100.00%) | +0.00 | 100.00% |
| — `battery78/code` | 11/12 (91.67%) | 9/12 (75.00%) | -16.67 | 81.82% |
| **`Needle` (600–8,000 tok)** | **8/8 (100.00%)** | **8/8 (100.00%)** | **+0.00** | **100.00%** |
| **`WellKnown` / `factual` (150)** | **148/150 (98.67%)** | **143/150 (95.33%)** | **-3.33** | **96.62%** |
| — `factual/common` | 50/50 (100.00%) | 49/50 (98.00%) | -2.00 | 98.00% |
| — `factual/less-common` | 98/100 (98.00%) | 94/100 (94.00%) | -4.00 | 95.92% |
| **`MMLU400` (overall)** | **314/400 (78.50%, valid 397/400)** | **304/400 (76.00%, valid 400/400)** | **-2.50** | **96.82%** |
| — `mmlu/stem` | 101/133 (75.94%) | 94/133 (70.68%) | -5.26 | 93.07% |
| — `mmlu/humanities` | 70/92 (76.09%) | 67/92 (72.83%) | -3.26 | 95.71% |
| — `mmlu/social_sciences` | 75/84 (89.29%) | 71/84 (84.52%) | -4.76 | 94.67% |
| — `mmlu/other` | 68/91 (74.73%) | 72/91 (79.12%) | +4.40 | 105.88% |
| **`PopQA300` (long-tail trivia)** | **85/300 (28.33%)** | **59/300 (19.67%)** | **-8.67** | **69.41%** |
| — `popqa/low` / `mid` / `high` | 17 / 26 / 42 | 10 / 18 / 31 | -7 / -8 / -11 | 58.8% / 69.2% / 73.8% |
| **EX-POPQA (718 SCORED ITEMS)** | **626/718 (87.19%)** | **606/718 (84.40%)** | **-2.79** | **96.81%** |
| **ALL 1,018 SCORED ITEMS** | **711/1,018 (69.84%)** | **665/1,018 (65.32%)** | **-4.52** | **93.53%** |
| **Health (`n=1,028`)** | `clean_eos=90.3%`, `rep_loop=0.0%`, `empty=0.0%` | `clean_eos=96.2%`, `rep_loop=0.0%`, `empty=0.0%` | — | Zero loops / empty |
| **KL vs BF16 (`pq_raw` / `pq_chat`)** | `0.0000` (`ppl 4.903` / `asst 1.465`) | `0.2886` (`ppl 4.968`, `ΔNLL +0.0133`) / `0.2948` (`asst 1.696`) | — | `top1 81.21%` / `86.47%` |

*(Official BF16 refused `suite82/needle613` and `needle1446` on safety-alignment grounds while scoring `8/8` on the dedicated `needle` suite up to 8,000 tokens; `B=1` vs `B=8` parity audit on 10 items gave 8/10 exact token matches with zero net accuracy bias.)*

### 0.5 Unified Honest Peak RAM Methodology & Upstream `llama.cpp` Adreno 750 Forensics

**Controlled `mmap` vs `--no-mmap` experiment on `Qwen3.5-2B` (`1.19 GiB` GGUF vs `1.62 GiB` `.aegon`, S24 Ultra, `200 ms` sampler, earlier `7d749f6` baseline):**

| Engine & Load Mode | Prefill (tok/s) | Decode (tok/s) | `ΔMemAvailable` (non-reclaimable OS) | `Peak_PSS` (`Anon` / `File` / `Shmem`) | `VmHWM` | Mechanism |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`Aegon` Hexagon NPU** | `513.78` | `35.46` | **`1,078.7 MiB`** (`1.05 GiB`) | **`1,075.5 MiB`** (`51.6` / `1,023.9` / `0.0`) | **`1,079.3 MiB`** | Zero-copy ION/DMA-buf mapped into `Pss_File` and counted non-reclaimable in `MemAvailable` — all 3 agree within `4 MiB` (`0.4%`). |
| **`Aegon` Vulkan GPU** | `236.59` | `35.04` | `1,217.8 MiB` (`1.19 GiB`) | `1,438.8 MiB` (`75.8` / `299.7` / `1,063.4`) | `1,455.8 MiB` | KGSL GPU buffers (`Shmem 1,063.4` + `Anon 75.8` + driver overhead = `ΔMemAvail`); `File 299.7 MiB` is clean `mmap` of `.aegon` host tables. |
| **`llama.cpp` CPU (`mmap` default)** | `146.10` | `28.82` | `1,304.4 MiB` (`1.27 GiB`) | **`2,592.5 MiB`** (`1,365.9` / `1,225.9` / `0.7`) | **`2,597.2 MiB`** | Maps the full `1.19 GiB` GGUF (`File 1,225.9 MiB`) **and** repacks weights into anonymous RAM (`Anon 1,365.9 MiB`); Linux marks clean `mmap` reclaimable, so `ΔMemAvailable` hides `1.20 GiB` of resident pages. |
| **`llama.cpp` CPU (`--no-mmap` `-lm none`)** | `105.79` | `16.95` | `1,739.9 MiB` steady-state (`1.70 GiB`)¹ | **`1,781.4 MiB`** (`1,765.8` / `14.9` / `0.7`) | **`1,786.0 MiB`** | Reads weights into anonymous RAM (`File` drops to `14.9 MiB`); `ΔMemAvailable` converges to `Peak_PSS`/`VmHWM` (`~1.74 GiB`), proving `mmap` hid `~435–1,200 MiB`, at `-28%` prefill / `-41%` decode speed penalty. |

¹ Raw `ΔMemAvailable` recorded `2,320.8 MiB` (`Post-Min 1,957.0 MiB`) after an unplug event (`ac: true -> false`) triggered a `-372 MiB` Android background wake during `tg128`; steady-state `pp512` `ΔMemAvailable` was `1,739.9 MiB`, matching `Peak_PSS = 1,781.4 MiB` (`1.74 GiB`) within `2.3%`.

- **Why `Honest Peak RAM = max(ΔMemAvailable, Peak_PSS + SwapPss)` closes both blind spots:**
  1. `VmHWM` / `Peak_PSS` alone misses unmapped kernel/driver buffers (`DMA-buf`/ION/KGSL): e.g., on the earlier `7d749f6` baseline, `Granite 4.2 3B` Hexagon had `ΔMemAvailable = 2,272.4 MiB` (`2.22 GiB`) vs `Peak_PSS = 1,865.2 MiB` (`+407 MiB` unmapped DSP/kernel memory), and `Qwen4-35B-A3B` Hexagon had `ΔMemAvailable = 5.51 GiB` vs `max(PSS + SwapPss) = 3.13 GiB` (`pinned=3.69 GiB` T1 ION buffers).
  2. `ΔMemAvailable` alone undercounts clean file-backed `mmap` pages actively resident in userspace (e.g., `llama.cpp` CPU's `1.20–4.33 GiB` `Pss_File` on top of repacked `Pss_Anon` + `125.7 MiB` zRAM `SwapPss` on `Gemma 4 E4B`, or `Aegon` Vulkan's `1.22 / 2.46 GiB` Gemma 4 PLE `mmap` tables).
- **Upstream `llama.cpp` (`7bbd213072`) Adreno 750 (`V@0762.48.1`) GPU Failure Forensics:**
  - **Vulkan (`-ngl 99`, default):** Aborts out-of-the-box (`SIGABRT`, exit `134`) on every `Q4_K_M` model (`Qwen3.5-2B`, `Gemma 4 E2B`) with `ggml_vulkan: compute pipeline creation failed for mul_mat_vec_q4_k_f32_f32: vk::Device::createComputePipeline: ErrorUnknown` (`ggml-vulkan.cpp:9017` hard-disables MMVQ on `VK_VENDOR_ID_QUALCOMM`, forcing the DMMV shader rejected by Qualcomm's driver). All tested upstream workarounds (`--no-warmup`, `DISABLE_INTEGER_DOT_PRODUCT`, `DISABLE_CODEGEN`, `DISABLE_F16`, `SPIRV_OPT=0`, `AVOID_8BIT_VECTORS=0`, `DISABLE_MMVQ`, `DISABLE_FUSION`) reproduced the same crash. Only `GGML_VK_FORCE_MMVQ=1` ran without crashing, collapsing to **`11.82` pp128 / `1.34` tg16 tok/s** (`Qwen3.5-2B`) and **`22.88` pp128 / `0.90` tg16 tok/s** (`Gemma 4 E2B`).
  - **OpenCL Adreno (`-DGGML_OPENCL=ON -DGGML_OPENCL_EMBED_KERNELS=ON -DGGML_OPENCL_USE_ADRENO_KERNELS=ON`):** Detected `QUALCOMM Adreno(TM) 750` (OpenCL 3.0), then was `SIGKILL`ed (`exit 137`, `VmHWM = 1,030.9 MiB`) during on-device kernel compilation on `Qwen3.5-2B`.
  - **`Qwen4-35B-A3B` `Q2_K` (`25.94 GiB` split GGUF) Vulkan (`-ngl 99`):** Triggered a **hard kernel panic & device reboot** (`SYSTEM_LAST_KMSG_3_20261229_130818_KP`, `BootReason: 0x1C`, `PonReason.HARD_RESET = 1`, confirmed via `dumpsys dropbox`).

### 0.6 Samsung Galaxy Z Flip 4 (`SM-F721U1`, Snapdragon 8+ Gen 1, 8 GB, Hexagon v69 HMX + Adreno 730) (`f2b78af`)

Verified live on `f2b78af` (`2026-12-30`, `MemTotal = 7,442,816 kB = 7.10 GiB`, Android 14 SDK 34, Adreno 730 Vulkan 1.1 without DP4A, Hexagon v69 with clean-room HMX + 8 MB VTCM via `libaegon_dsp_skel_v68.so`). NPU runs below were measured screen-on (`results-flip4-awake-bench.json`, `force_stop_skipped: true`) because screen-off idle CPU/DSP scaling cut decode speed by **`27%–37%`** in `results-flip4.json` (`LFM3-1.7B` `24.32 vs 33.38`, `MiniCPM5-2B` `14.53 vs 22.97`, `Qwen3.5-2B` `18.60 vs 29.58`, `Gemma 4 E2B` `14.65 vs 21.67`). GPU runs used force-stopped background apps and warm pipeline cache (`r2` where measured: `results-flip4-vk-lfm3-warm.json`, `results-flip4-vk-warm.json`; remaining models from `results-flip4-vk-f2b78af.json`).

**Grounded Timed Table (`prompt_512.txt`, `ctx=4096`, `--max-tokens 128`, `--temp 0`, `64 MiB` peak swap limit):**

| Model (`Size`, `minRamGb`) | Engine & Mode | Start Temp / Batt | Load (s) | Prefill `~512` (tok/s) | Decode `tg128` (tok/s) | `ΔMemAvailable` | `Peak_PSS` (`max SwapPss`) | `VmHWM` | Honest Peak | Parity & Notes |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`LFM3-1.7B`** (`0.98 GB`, `6 GB`) | **Hexagon v69 NPU** | `28.6 °C / 91%` | `0.62` | **`460.95`** *(588t)* | **`33.38`** *(127t)* | `977.1 MiB` | `977.9 MiB` (`0.0`) | `1,001.9 MiB` | **`0.95 GiB`** | Coherent FP diff vs CPU |
| `LFM3-1.7B` + `lfm3_dspark` | Hexagon v69 NPU *(draft)* | `28.9 °C / 91%` | `0.43` *(+`0.89`)* | `400.12` *(588t)* | **`34.48`** *(127t, `1.03×`)* | `1,161.3 MiB` | `1,001.4 MiB` (`0.0`) | `1,028.9 MiB` | `1.13 GiB` | Lossless (`3/3` MTP, `10/17` n-gram, `1.11 tok/step`) |
| `LFM3-1.7B` (`0.98 GB`, `6 GB`) | Vulkan GPU *(warm `r2`)* | `30.0 °C / 80%` | `1.71` | `34.33` *(588t)* | `25.30` *(127t)* | `1,396.0 MiB` | `1,194.3 MiB` (`0.0`) | `1,218.1 MiB` | `1.36 GiB` | Bit-identical to CPU |
| `LFM3-1.7B` + `lfm3_dspark` | Vulkan GPU *(draft)* | `25.0 °C / 84%` | `2.01` | `31.36` *(588t)* | `13.77` *(127t)* | `1,596.9 MiB` | `1,488.5 MiB` (`0.0`) | `1,557.7 MiB` | `1.56 GiB` | `6/9` MTP, `2/7` n-gram (`1.07 tok/step`) |
| **`MiniCPM5-2B`** (`1.42 GB`, `8 GB`) | **Hexagon v69 NPU** | `28.9 °C / 91%` | `0.67` | **`308.05`** *(557t)* | **`22.97`** *(127t)* | `1,331.4 MiB` | `1,258.2 MiB` (`0.0`) | `1,267.6 MiB` | **`1.30 GiB`** | Coherent FP diff vs CPU |
| `MiniCPM5-2B` (`1.42 GB`, `8 GB`) | Vulkan GPU *(warm `r2`)* | `27.3 °C / 78%` | `1.60` | `25.93` *(557t)* | `18.29` *(127t)* | `1,696.4 MiB` | `1,379.2 MiB` (`0.0`) | `1,461.5 MiB` | `1.66 GiB` | Bit-identical to CPU |
| **`Qwen3.5-2B`** (`1.73 GB`, `8 GB`) | **Hexagon v69 NPU** | `29.3 °C / 90%` | `0.69` | **`353.09`** *(562t)* | **`29.58`** *(127t)* | `1,083.8 MiB` | `1,075.5 MiB` (`0.0`) | `1,078.7 MiB` | **`1.06 GiB`** | Bit-identical to CPU |
| `Qwen3.5-2B` + `qwen_mtp` | Hexagon v69 NPU *(draft)* | `30.0 °C / 90%` | `0.44` *(+`0.20`)* | `332.95` *(562t)* | **`33.13`** *(127t, `1.12×`)* | `1,282.3 MiB` | `1,078.3 MiB` (`0.0`) | `1,092.4 MiB` | `1.25 GiB` | Lossless (`49/88` MTP, `8/16` n-gram, `1.81 tok/step`) |
| `Qwen3.5-2B` (`1.73 GB`, `8 GB`) | Vulkan GPU *(warm `r2`)* | `29.4 °C / 77%` | `1.43` | `34.58` *(562t)* | `15.11` *(127t)* | `1,482.7 MiB` | `1,427.7 MiB` (`0.0`) | `1,434.1 MiB` | `1.45 GiB` | Bit-identical to CPU |
| `Qwen3.5-2B` + `qwen_mtp` | Vulkan GPU *(draft)* | `28.3 °C / 83%` | `1.74` | `32.23` *(562t)* | `9.89` *(127t)* | `1,555.8 MiB` | `1,509.3 MiB` (`0.0`) | `1,541.1 MiB` | `1.52 GiB` | `50/87` MTP, `0/2` n-gram (`1.65 tok/step`) |
| **`Granite 4.2 3B`** (`2.06 GB`, `8 GB`) | Vulkan GPU *(auto fallback)* | `28.8 °C / 82%` | `10.06` | `14.89` *(595t)* | `11.13` *(127t)* | `2,210.0 MiB` | `2,073.2 MiB` (`34.7`) | `2,096.5 MiB` | `2.16 GiB` | Bit-identical to CPU; NPU rejected (`1.83 GiB > ~1.50 GiB` VA) |
| **`Gemma 4 E2B`** (`2.95 GB`, `12 GB`) | **Hexagon v69 NPU** | `30.0 °C / 90%` | `1.21` | **`795.09`** *(567t)* | **`21.67`** *(127t)* | `1,399.7 MiB` | `1,299.7 MiB` (`0.0`) | `1,302.8 MiB` | **`1.37 GiB`** | Bit-identical to CPU |
| `Gemma 4 E2B` (`2.95 GB`, `12 GB`) | Vulkan GPU | `30.6 °C / 82%` | `11.55` | `68.29` *(567t)* | `10.12` *(127t)* | `1,588.8 MiB` | `2,583.8 MiB` (`0.0`) | `2,674.4 MiB` | `2.52 GiB` | Bit-identical to CPU *(earlier GPU run swapped `66.5 MiB`; this one `0.0`)* |
| `Qwen3.5-4B` (`3.06 GB`, `12 GB`) | Vulkan GPU *(auto fallback, **`swap_thrash`**)* | `30.7 °C / 81%` | `15.98` | `13.37` *(562t)* | `7.48` *(127t)* | `2,558.7 MiB` | `2,769.6 MiB` (`79.4`) | `2,774.5 MiB` | `2.77 GiB` | Bit-identical to CPU; NPU rejected (`2.16 GiB > ~1.50 GiB` VA); `79.4 MiB` swap > `64 MiB` limit |

- **Automatic 32-bit CDSP VA-budget gating (`results-flip4.json`):** `Granite 4.2 3B` (`1.83 GiB`: `1.65 GiB` slabs + `0.17 GiB` state + `0.02 GiB` reserve) and `Qwen3.5-4B` (`2.16 GiB`: `1.89 GiB` slabs + `0.26 GiB` state + `0.02 GiB` reserve) exceed the `~1.50 GiB` 32-bit CDSP address window on this phone; `--backend hexagon` returns a clean error (`rc=1`, 0 faults) and `--backend auto` switches automatically to Adreno 730 Vulkan.
- **Zero faults across all 6 qualified models (`48` tokens compared per check):** `gpu_vs_cpu = bit_identical` on all 6 models; `npu_vs_cpu = bit_identical` on `Qwen3.5-2B` and `Gemma 4 E2B`, `coherent_fp_diff` on `LFM3-1.7B` and `MiniCPM5-2B`; drafter checks passed `lossless_match` on `LFM3-1.7B` and `Qwen3.5-2B`.

### 0.7 Samsung Galaxy S21 FE 5G (`SM-G990U`, Snapdragon 888, 6 GB, Hexagon v68 HMX + Adreno 660) (`f2b78af`)

**Progression from PR #15 (Vulkan-only) to PR #18/#19/#20 (Hexagon v68 HMX+HVX):**
- **PR #15 (`888bc19` / `8bc264c`, Adreno 660 Vulkan `1.1.128`, no DP4A):** Achieved 4/4 Tier `S` bit-identical CPU-vs-Vulkan parity (`LFM3-1.7B` `17.09 / 12.59`, `MiniCPM5-2B` `12.34 / 11.03`, `Qwen3.5-2B` `17.21 / 14.13`, `Granite 4.2 3B` `7.43 / 6.52` at `MARGIN=256`), fixed Adreno 660 `EV031.35.01.10` bit-31 push-constant miscompilation (`vk_rmsnorm`, `vk_qknorm_rope*`), uniform `barrier()` loop exit (`vk_dory2_norm_cond`), non-DP4A 4 GMAC submit pacing, and scaled the 6 GB default memory guard margin to `965 MiB` (`clamp(MemTotal_MiB * 18 / 100, 768 MiB, 1536 MiB)`). At PR #15, Hexagon v68 (`0x8d68`) was not yet enabled.
- **PR #18/#19/#20 (`f2b78af`, `2026-12-30`):** Enabled clean-room **Hexagon v68 HMX + HVX + 4 MB VTCM** via the dedicated `libaegon_dsp_skel_v68.so` skeleton (`-mcpu=hexagonv68 -mhvx=v68 -mhvx-length=128b -mhmx`), lifting `LFM3-1.7B` prefill **`13.5×`** (`17.25 → 232.28 tok/s`) and decode **`2.5×`** (`13.56 → 34.31 tok/s`) over Adreno 660 Vulkan on the same 2021 phone.

**Grounded Timed Table (`f2b78af`, `MemTotal = 5,493,860 kB = 5.24 GiB`, Android 14 SDK 34, `prompt_512.txt`, `ctx=4096`, `--max-tokens 128`, `--temp 0`, `64 MiB` peak swap limit):**
*(NPU runs from `results-s21fe.json`, `force_stop_skipped: true`; GPU runs from `results-s21fe-vk-f2b78af.json`, apps force-stopped.)*

| Model (`Size`, `minRamGb`) | Engine & Mode | Start Temp / Batt | Load (s) | Prefill `~512` (tok/s) | Decode `tg128` (tok/s) | `ΔMemAvailable` | `Peak_PSS` (`max SwapPss`) | `VmHWM` | Honest Peak | Parity & Notes |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`LFM3-1.7B`** (`0.98 GB`, `6 GB`) | **Hexagon v68 NPU** (`4 MB` VTCM) | `31.1 °C / 100%` | `0.97` | **`232.28`** *(588t)* | **`34.31`** *(127t)* | `679.1 MiB` | `976.7 MiB` (`0.0`) | `1,000.7 MiB` | **`0.95 GiB`** | Coherent FP diff vs CPU |
| `LFM3-1.7B` + `lfm3_dspark` | Hexagon v68 NPU *(draft, **`swap_thrash`**)* | `31.8 °C / 100%` | `0.63` *(+`1.27`)* | `177.33` *(588t)* | `30.17` *(127t)* | `954.3 MiB` | `1,081.5 MiB` (`72.9`) | `1,141.6 MiB` | `1.06 GiB` | Invalid: `72.9 MiB` swap (and `156.9 MiB` on repeat) > `64 MiB` |
| `LFM3-1.7B` (`0.98 GB`, `6 GB`) | Vulkan GPU *(Adreno 660)* | `30.8 °C / 100%` | `10.22` | `17.25` *(588t)* | `13.56` *(127t)* | `1,171.3 MiB` | `1,216.7 MiB` (`0.0`) | `1,234.6 MiB` | `1.19 GiB` | Bit-identical to CPU |
| `LFM3-1.7B` + `lfm3_dspark` | Vulkan GPU *(draft)* | `32.6 °C / 100%` | `1.51` | `16.92` *(588t)* | `13.15` *(127t)* | `1,349.0 MiB` | `1,419.3 MiB` (`0.0`) | `1,544.7 MiB` | `1.39 GiB` | `3/3` MTP, `4/10` n-gram (`1.06 tok/step`) |
| **`MiniCPM5-2B`** (`1.42 GB`, `8 GB`) | **Hexagon v68 NPU** (`4 MB` VTCM) | `32.5 °C / 100%` | `1.30` | **`127.50`** *(557t)* | **`18.03`** *(127t)* | `1,175.8 MiB` | `1,137.7 MiB` (`0.0`) | `1,264.4 MiB` | **`1.15 GiB`** | Coherent FP diff vs CPU |
| `MiniCPM5-2B` (`1.42 GB`, `8 GB`) | Vulkan GPU *(Adreno 660)* | `34.1 °C / 100%` | `12.55` | `12.28` *(557t)* | `11.03` *(127t)* | `1,469.0 MiB` | `1,365.1 MiB` (`35.8`) | `1,472.4 MiB` | `1.43 GiB` | Bit-identical to CPU |
| **`Qwen3.5-2B`** (`1.73 GB`, `8 GB`) | **Hexagon v68 NPU** (`4 MB` VTCM) | `33.2 °C / 100%` | `1.51` | **`187.43`** *(562t)* | **`24.12`** *(127t)* | `923.7 MiB` | `1,040.8 MiB` (`50.2`) | `1,066.6 MiB` | **`1.04 GiB`** | Bit-identical to CPU |
| `Qwen3.5-2B` + `qwen_mtp` | Hexagon v68 NPU *(draft)* | `33.5 °C / 100%` | `0.91` *(+`0.31`)* | **`190.76`** *(562t)* | **`28.03`** *(127t, `1.16×`)* | `1,125.6 MiB` | `1,079.8 MiB` (`4.9`) | `1,088.9 MiB` | `1.10 GiB` | Lossless (`4/7` MTP, `5/8` n-gram, `1.08 tok/step`) |
| `Qwen3.5-2B` (`1.73 GB`, `8 GB`) | Vulkan GPU *(Adreno 660)* | `35.5 °C / 100%` | `11.25` | `17.19` *(562t)* | `14.13` *(127t)* | `1,116.7 MiB` | `1,383.4 MiB` (`61.0`) | `1,388.2 MiB` | `1.41 GiB` | Bit-identical to CPU |
| `Qwen3.5-2B` + `qwen_mtp` | Vulkan GPU *(draft)* | `36.0 °C / 100%` | `1.81` | `17.13` *(562t)* | `13.03` *(127t)* | `1,252.4 MiB` | `1,493.9 MiB` (`0.0`) | `1,527.5 MiB` | `1.46 GiB` | `3/6` MTP, `0/3` n-gram (`1.02 tok/step`) |
| `Granite 4.2 3B` (`2.06 GB`, `8 GB`) | Vulkan GPU *(lowered `margin=256`)* | `36.0 °C / 100%` | `19.10` | `7.25` *(595t)* | `5.26` *(127t)* | `2,145.5 MiB` | `2,060.8 MiB` (`0.0`) | `2,080.7 MiB` | `2.10 GiB` | Bit-identical to CPU; NPU rejected (`1.83 GiB > ~1.50 GiB` VA); default `965 MiB` margin refused (`888bc19`) |

- **Adreno 660 speculative drafter note (`!has_dp4a`):** Removing the miscompiled 2-group `even_groups` unroll in `vk_dspark_markov_s1.comp` and fixing the `barrier_transfer()` WAR hazard in `mtp_qwen35_vk.rs` restored lossless parity on Vulkan (`3/3` MTP on `LFM3-1.7B`, `3/6` on `Qwen3.5-2B`). Because non-DP4A FP32 4-token verify costs `~3.4–3.6×` a plain decode step on Adreno 660, `AdaptiveSpecPolicy` intentionally pauses MTP after 1–5 rounds on Vulkan to protect net decode speed.

### 0.8 Per-Model S24 Ultra Reference Scoreboard (`ctx=4096`, `SPEC=0`, Grounded)

Per-model summary views of the grounded S24 Ultra runs in Sections `0.1`–`0.3` (used directly by `scripts/publish_hf/card.py` model cards; zero retired `Hybrid`/`q3_m`/`q2_m` rows):

**Gemma 4 E2B** (`Gemma-4-E2B-M.aegon`, `2.75 GiB` / `2.95 GB`, `f2b78af`)

| Backend | Prefill `~512` (tok/s) | Plain Decode `tg128` (tok/s) | `ΔMemAvailable` | Honest Peak RAM |
| :--- | :---: | :---: | :---: | :---: |
| Hexagon v75 (HMX) | **`1,054.67`** | **`25.21`** | **`1,278.0 MiB`** (`1.25 GiB`) | **`1.28 GiB`** |
| Vulkan (Adreno 750) | `611.84` | `24.17` | `1,422.4 MiB` (`1.39 GiB`) | `2.50 GiB` |

**Qwen3.5-2B** (`Qwen3.5-2B-S.aegon`, `1.62 GiB` / `1.73 GB`, `f2b78af`)

| Backend | Prefill `~512` (tok/s) | Plain Decode `tg128` (tok/s) | `ΔMemAvailable` | Honest Peak RAM |
| :--- | :---: | :---: | :---: | :---: |
| Hexagon v75 (HMX) | **`470.63`** | `35.76` | **`1,087.6 MiB`** (`1.06 GiB`) | **`1.06 GiB`** |
| Vulkan (Adreno 750) | `197.57` | **`37.64`** | `1,227.9 MiB` (`1.20 GiB`) | `1.40 GiB` |

**Gemma 4 E4B** (`Gemma-4-E4B-L.aegon`, `4.24 GiB` / `4.55 GB`, `f2b78af`)

| Backend | Prefill `~512` (tok/s) | Plain Decode `tg128` (tok/s) | `ΔMemAvailable` | Honest Peak RAM |
| :--- | :---: | :---: | :---: | :---: |
| Hexagon v75 (HMX) | **`366.23`** | `13.77` | **`2,597.1 MiB`** (`2.54 GiB`) | **`2.54 GiB`** |
| Vulkan (Adreno 750) | `206.97` | **`15.95`** | `2,805.6 MiB` (`2.74 GiB`) | `4.99 GiB` |

**Qwen3.5-4B** (`Qwen3.5-4B-M.aegon`, `2.85 GiB` / `3.06 GB`, `f2b78af`)

| Backend | Prefill `~512` (tok/s) | Plain Decode `tg128` (tok/s) | `ΔMemAvailable` | Honest Peak RAM |
| :--- | :---: | :---: | :---: | :---: |
| Hexagon v75 (HMX) | **`188.38`** | `16.62` | **`2,439.2 MiB`** (`2.38 GiB`) | **`2.38 GiB`** |
| Vulkan (Adreno 750) | `87.57` | **`18.92`** | `2,587.8 MiB` (`2.53 GiB`) | `2.78 GiB` |

**Granite 4.2 8B (M)** (`Granite-4.2-8B-M.aegon`, `2.76 GiB` / `2.96 GB`, `f2b78af`)

| Backend | Prefill `~512` (tok/s) | Plain Decode `tg128` (tok/s) | `ΔMemAvailable` | Honest Peak RAM |
| :--- | :---: | :---: | :---: | :---: |
| Hexagon v75 (HMX) | **`27.45`** | **`5.28`** | **`2,996.4 MiB`** (`2.93 GiB`) | **`2.93 GiB`** |
| Vulkan (Adreno 750) | `7.33` | `0.99` | `3,085.1 MiB` (`3.01 GiB`) | `3.01 GiB` |

**Qwen4-35B-A3B (M)** (`Qwen4-35B-A3B-M.aegon`, `16.08 GiB` / `17.26 GB`, `8acef5b`, `ctx=2048` 2-turn `--prewarm-wait`, default `1.5G` reserve)

| Backend | Prefill (tok/s) | Plain Decode (tok/s) | `PeakRSS` |
| :--- | :---: | :---: | :---: |
| Hexagon v75 (HMX) | **`18.25`** | **`17.13`** | **`3,398.3 MiB`** |
| Vulkan (Adreno 750) | `9.75` | `5.10` | `7,205.9 MiB` |

**Qwen4-35B-A3B** (`Qwen4-35B-A3B-L.aegon`, `17.20 GiB` / `18.47 GB`, `7d749f6`)

| Backend | Prefill `~512` (tok/s) | Plain Decode `tg128` (tok/s) | `ΔMemAvailable` | Honest Peak RAM |
| :--- | :---: | :---: | :---: | :---: |
| Hexagon v75 (HMX) | **`12.79`** | **`15.00`** | **`5,644.4 MiB`** (`5.51 GiB`) | **`5.51 GiB`** |
| Vulkan (Adreno 750) | `6.44` | `5.77` | `5,666.4 MiB` (`5.53 GiB`) | `6.79 GiB` |

**Nemotron-Dory2.0-4B** (`Nemotron-Dory2.0-4B-M.aegon`, `2.13 GiB` / `2.28 GB`, `f2b78af`, 2 loops)

| Backend | Prefill `~512` (tok/s) | Plain Decode `tg128` (tok/s) | `ΔMemAvailable` | Honest Peak RAM |
| :--- | :---: | :---: | :---: | :---: |
| Hexagon v75 (HMX) | **`173.57`** | `12.66` | **`2,107.8 MiB`** (`2.06 GiB`) | **`2.06 GiB`** |
| Vulkan (Adreno 750) | `99.25` | **`16.43`** | `2,259.8 MiB` (`2.21 GiB`) | `2.21 GiB` |

---

> **Historical Evolution Log (Sections 1–2c below):** Preserved chronologically for engineering provenance. Earlier entries include superseded pack profiles (`q3_m`, `q2_m`), the retired `--backend hybrid` experiment, and pre-2026-12-29 `VmHWM`-only RSS figures; use Section `0` above for all current authoritative benchmarks.

---

## 1. Micro-Kernel & Hardware Ceilings (S24 Ultra)

| Commit | Date | Target | Kernel / Probe | Measured Result | Oracle `max_abs_diff` |
| :--- | :--- | :--- | :--- | :---: | :---: |
| `0580b85` | 2026-12-15 | S24 Ultra | Milestone 0 Probes (`adb` + retail APK sandbox) | VTCM `318.14 GB/s`, Adreno `55.6 GB/s` / `1.78 TF`, RPC `62 µs`, `1939 MHz`, ARM64 `i8mm` `1.49 TOPS` | — |
| `1939794` | 2026-12-16 | Hexagon v75 | `Q4_G32` GEMV `[10240×2560]` (early 4-HVX) | `24.83–25.81 GB/s`, FastRPC overhead `1.8–3.0 ms/tok` | `0.000180` |
| `8c702c3` | 2026-12-17 | Hexagon v75 | `Q4_G32` GEMV `[10240×2560]` (Deal-Then-Add + fixed `HAP_power` ABI) | **`25.71–26.54 GB/s`** (`0.556–0.573 ms`) | `0.000180` |
| `8c702c3` | 2026-12-17 | Hexagon v75 | `B=32` `2×4` `Q4_G32` Prefill GEMM `[10240×2560]` / `[6144×1536]` | **`283.9 GOPS`** / **`235.0 GOPS`** | `0.000180–0.000213` |
| `c2a060d` | 2026-12-17 | Hexagon v75 | Pure-HVX `Q2_G32` GEMV `[512×2048]` | **`20.26 GB/s`** (`0.016 ms`) | `0.000258` |
| `c2a060d` | 2026-12-17 | Hexagon v75 | Zero-Shuffle FP16 `Vhf` GQA Attn (`L=1024`, 5 shapes + ring wrap) | **`0.081–0.331 ms`** (`12.4–13.5 GB/s`) | `0.000066–0.000286` |
| `c84cff2` | 2026-12-17 | Hexagon v75 | SpecVerify single-pass `Q4_G32` GEMM (`B=2, 3, 4` × `cols=256..12288`) | `e4b-2560`: `0.126 / 0.139 / 0.132 ms` (18/18 pass, 0 OOB) | `0.000132–0.001004` |
| `eaa047e` | 2026-12-17 | Adreno 750 | `aegon-probe` ExternalMem (`VK_EXT_external_memory_dma_buf`) | `fd=true`, `dma_buf=false`, `ahb=true`, `host=false` | — |
| `eaa047e` | 2026-12-17 | Hexagon v75 | Pure-HVX `Q3_G32` GEMV (`B=1`, 7 shapes `cols=1536..12288`) | **`28.32–31.45 GB/s`** (`0.432 ms` vs `0.559 ms` Q4 on `[2560×10240]`) | `0.000147–0.000498` |
| `eaa047e` | 2026-12-17 | Hexagon v75 | Pure-HVX `Q3_G32` Batched GEMM (`B=32`, `[2560×10240]` / `[1536×12288]`) | **`276.3 GOPS`** / **`242.8 GOPS`** (35/35 pass, 0 OOB) | `0.000211–0.000604` |
| *Phase 2+* | 2026-12-17 | RTX 3090 Vk | SWAR + `unpackUnorm4x8` `vk_q3g32_gemv`/`glu` + `4×4` & `32×32` DP4A GEMM | All 4 SPIR-V shaders live-verified (`B=1..37`, `cols=1536..2560`) | `2.32e-6–3.05e-5` |

---

## 2. Per-Model Evolution Over Time (S24 Ultra, `--temp 0`)

### A. `Gemma 4 E2B` (`35L` SWA+Full + Double-Wide MLP + PLE; `3.11 GB` GGUF → `2.43 GB` Q4 `.aegon` → `2.27 GB` `q3_m` `.aegon`)

| Commit | Date | Milestone / Change | Backend | Format | Load | Prefill (tok/s) | Decode (tok/s) | Spec Decode | Quality / Notes |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `e5a0f51` | 2026-12-16 | Initial E2B double-wide MLP support | Hexagon v75 | `.aegon` Q4 | `1.81 s` | `13.88` | `3.59` | — | Pre-`soa_1536` baseline |
| `3b372fd` | 2026-12-16 | Zero-spill `soa_1536` HVX + 32×32 DP4A Vk | Hexagon v75 | `.aegon` Q4 | `1.38 s` | `35.42` | `10.02` | — | **2.79×** HVX decode jump |
| `3b372fd` | 2026-12-16 | 32×32 Tiled DP4A + `Q8_G32` KV | Adreno 750 | `.aegon` Q4 | `2.97 s` | `247.63` | `19.73` | — | 100% exact JSON |
| `4b6955a` | 2026-12-16 | `BK=64` DP4A + 2D-batched attn + fused GLU | Adreno 750 | `.aegon` Q4 | `2.02 s` | `310.6–315.3` | `21.74` | — | Flat 315 tok/s to 1K+ |
| `2f200eb` | 2026-12-16 | Low-LDS `BK=64` DP4A `B=128` + fused norm/PLE barriers | Adreno 750 | `.aegon` Q4 | `2.02 s` | **`600.9–626.0`** | **`22.49–22.76`** | — | Matches OpenCL GPU (`617–715`) zero-SDK; exact `ORION-9472` |
| `8c702c3` | 2026-12-17 | HVX Wave 1: Deal-Then-Add + `B=32` `2×4` + Method 13 | Hexagon v75 | `.aegon` Q4 | `0.55 s` | `117.34` (`111.8` @ 1.2K) | `13.67` (`11.11` @ 1.2K) | — | **3.31×** prefill; exact `ORION-9472` |
| `c2a060d` | 2026-12-17 | HVX Wave 2: FP16 `Vhf` GQA KV + Fused Decode | Hexagon v75 | `.aegon` Q4 | `0.61 s` | **`117.0–137.57`** | **`13.61–13.67`** (`12.93` @ 1.26K) | — | **+23%** 1.26K prefill, **+16.4%** 1.26K decode; exact `ORION-9472` |
| `c84cff2` | 2026-12-17 | HVX Phase #1: Adaptive Speculative (`B=2..4` + 1× `lm_head`) | Hexagon v75 | `.aegon` Q4 | `0.44 s` | **`150.48`** | `14.05` (`SPEC=0`) | **`26.56`** (**1.89×**) | **100% char-identical** `--temp 0` grounded; beats non-spec Vulkan! |
| *Phase 2* | 2026-12-17 | HVX Phase #2: Mixed-Precision `Q3_G32` (`q3_m`, `2.27 GB`) | Hexagon v75 | `.aegon` `q3_m` | `0.62 s` | **`139.37`** (@ 1.26K) | **`14.40`** (`18.26` @ 1.26K) | **`29.03`** (**2.02×**) | **+9.3% vs Q4 spec**, exact `ORION-9472` @ 1.26K |
| *Phase 2+* | 2026-12-17 | Vk Phase #2: SWAR `unpackUnorm4x8` `Q3_G32` + `4×4` DP4A (`39.7°C`) | Adreno 750 | `.aegon` `q3_m` | `1.42 s` | **`525.65`** (@ 1.26K) | `19.81` (@ 39.7°C) | **`32.60`** | **2.51×** vs pre-SWAR; matches OpenCL GPU (`22–33`); exact `ORION-9472` |

---

### B. `Qwen3.5-2B` (`24L` 3:1 DeltaNet + GQA; `1.28 GB` GGUF → `1.00 GB` Q4 `.aegon` → `0.91 GB` `q3_m` `.aegon`)

| Commit | Date | Milestone / Change | Backend | Format | Load | Prefill (tok/s) | Decode (tok/s) | Spec Decode | Quality / Notes |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `1939794` | 2026-12-16 | Milestone 1B: First ARM64 CPU + Hexagon v75 | ARM64 CPU | GGUF | — | — | `5.48` | — | Reference oracle (`adb shell`) |
| `1939794` | 2026-12-16 | Milestone 1B: Initial Hexagon v75 DeltaNet + GQA | Hexagon v75 | GGUF | — | `16.14` | `12.43` | — | 1-token prefill |
| `9cfc19b` | 2026-12-16 | Milestone 2: Initial Adreno 750 Vulkan 1.1 | Adreno 750 | GGUF | — | `29.27` | `26.89` | — | 128 MiB SSBO compliant |
| `1bb4f86` | 2026-12-16 | Batched prefill (`B=8` HVX Method 12 / Vk FP32) | Hexagon v75 | GGUF | — | `32.43` | `14.45–15.38` | — | **2.01×** HVX prefill |
| `1bb4f86` | 2026-12-16 | Adreno compute tuning + initial Vulkan spec | Adreno 750 | GGUF | — | `52.2–56.7` | `28.19` | `35.16` | — |
| `9a373cb` | 2026-12-16 | Hardware INT8 DP4A + live `Q8_G32` KV (`32K`) | Adreno 750 | GGUF | — | `103.12` | `28.2–32.1` | `35.16` | `32,768` ctx verified |
| `14154f3` | 2026-12-16 | Adaptive Speculative Gating + DP4A Verify (M4) | Adreno 750 | GGUF | — | `103.12` | `18.74` (grounded base) | **`45.44`** (**2.42×**) | 100% bit-exact grounded |
| `e5a0f51` | 2026-12-16 | 32×32 Tiled DP4A + `.aegon` v1 + `VkPipelineCache` | Adreno 750 | `.aegon` Q4 | `1.54 s` | `131.25` | `31.4–36.4` | **`45.44`** | `5.7–9.3 s → 1.54 s` load |
| `2f200eb` | 2026-12-16 | Low-LDS `BK=64` DP4A `B=128` + batched DeltaNet | Adreno 750 | `.aegon` Q4 | `1.54 s` | **`239.50`** | **`33.96–36.4`** | **`45.44`** | **1.78×** Vk prefill jump |
| `8c702c3` | 2026-12-17 | HVX Wave 1: Deal-Then-Add + `B=32` `2×4` + read-only DN | Hexagon v75 | `.aegon` Q4 | `0.38 s` | `76.23` (`68.93` @ 1.4K) | `18.55` (`16.65` @ 1.4K) | — | **2.35×** prefill; exact `ORION-9472` |
| `c2a060d` | 2026-12-17 | HVX Wave 2: FP16 `Vhf` GQA KV + Fused Decode | Hexagon v75 | `.aegon` Q4 | `0.49 s` | **`75.80`** (**`75.69`** @ 1.4K) | **`18.48–18.55`** (`17.34` @ 1.4K) | — | Flat prefill 24 → 1,402 tok; exact `ORION-9472` |
| `c84cff2` | 2026-12-17 | HVX Phase #1: Adaptive Speculative + Method 18 DN restore | Hexagon v75 | `.aegon` Q4 | `0.32 s` | **`77.26`** | `18.20` (`SPEC=0`) | **`29.29`** (**1.61×**) | **100% char-identical** `--temp 0` grounded |
| *Phase 2* | 2026-12-17 | HVX Phase #2: Mixed-Precision `Q3_G32` (`q3_m`, `0.91 GB`) | Hexagon v75 | `.aegon` `q3_m` | `0.45 s` | **`76.91`** (@ 1.4K) | **`19.72`** (`23.93` @ 1.4K) | **`37.07`** (**1.88×**) | **+26.6% vs Q4 spec**; exact `ORION-9472` @ 1.4K; cleaner copy than Q4 |
| *Phase 2+* | 2026-12-17 | Vk Phase #2: SWAR `unpackUnorm4x8` `Q3_G32` + `4×4` DP4A (`39.8°C`) | Adreno 750 | `.aegon` `q3_m` | `1.17 s` | **`193.97`** (@ 148 tok) | **`33.70`** | **`48.99`** | **NEW RECORD (+7.8% vs Q4 `45.44`)**; **3.05×** vs pre-fix; exact `ORION-9472` |

---

### C. `Gemma 4 E4B` (`42L` SWA+Full + PLE + KV-Share; `4.98 GB` GGUF → `3.92 GB` Q4 `.aegon` → `3.56 GB` `q3_m` / `3.50 GB` `q3_s`)

| Commit | Date | Milestone / Change | Backend | Format | Load | Prefill (tok/s) | Decode (tok/s) | Spec Decode | Quality / Notes |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `0580b85` | 2026-12-16 | Milestone 1: First ARM64 CPU + Hexagon v75 | ARM64 CPU | GGUF | `0.37 s` | `4.03` | `4.42` | — | Reference oracle (`adb shell`) |
| `0580b85` | 2026-12-16 | Milestone 1: Initial 6-slab Hexagon v75 | Hexagon v75 | GGUF | — | `8.44` | `5.14` (`4.61` steady) | — | First zero-SDK Hexagon run |
| `1939794` | 2026-12-16 | Milestone 1B: Hexagon `lm_head` offload | Hexagon v75 | GGUF | — | `10.24` | `5.86–6.45` | — | `25.81 GB/s` `lm_head` |
| `9cfc19b` | 2026-12-16 | Milestone 2: Initial Adreno 750 Vulkan 1.1 | Adreno 750 | GGUF | — | `20.60` | `11.36` | — | 128 MiB SSBO compliant |
| `1bb4f86` | 2026-12-16 | Adreno compute tuning | Adreno 750 | GGUF | — | `36.43` | `11.83–13.87` | — | — |
| `9a373cb` | 2026-12-16 | Hardware INT8 DP4A + live `Q8_G32` KV (`8K`) | Adreno 750 | GGUF | — | `75.29` | `11.40–13.87` | — | `8,192` ctx verified |
| `9c3085b` | 2026-12-16 | Adaptive Speculative + DP4A Verify (M4) | Adreno 750 | GGUF | — | `75.29` | `11.19` (grounded base) | **`20.74`** (**1.85×**) | 100% bit-exact grounded |
| `e5a0f51` | 2026-12-16 | 32×32 Tiled DP4A + `.aegon` v1 | Adreno 750 | `.aegon` Q4 | `6.51 s` | `91.25` | `11.8–14.0` | **`20.74`** | `11.2–14.6 s → 6.51 s` load |
| `2f200eb` | 2026-12-16 | Low-LDS `BK=64` DP4A `B=128` + fused norm/PLE barriers | Adreno 750 | `.aegon` Q4 | `6.51 s` | **`216.29`** | **`11.8–14.0`** | **`20.74`** | **2.20×** Vk prefill jump |
| `8c702c3` | 2026-12-17 | HVX Wave 1: Deal-Then-Add + `B=32` `2×4` + Method 13 | Hexagon v75 | `.aegon` Q4 | `3.68 s` | `44.87` (`39.26` @ 1.26K) | `7.10` (`6.11` @ 1.26K) | — | **4.38×** prefill; exact `ORION-9472` |
| `c2a060d` | 2026-12-17 | HVX Wave 2: FP16 `Vhf` GQA KV + Fused Decode | Hexagon v75 | `.aegon` Q4 | `0.96 s` | **`43.87–47.43`** | **`6.99–7.10`** (`6.61` @ 1.26K) | — | **4.63×** prefill @ 1.26K; exact `ORION-9472` |
| `c84cff2` | 2026-12-17 | HVX Phase #1: Adaptive Speculative (`B=2..4` + 1× `lm_head`) | Hexagon v75 | `.aegon` Q4 | `1.57 s` | **`48.36`** | `6.94` (`SPEC=0`) | **`16.66`** (**2.40×**) | **100% char-identical** `--temp 0` grounded; beats non-spec Vulkan! |
| *Phase 2+* | 2026-12-17 | HVX Phase #2: `Q3_G32` (`q3_m` `3.56 GB` / `q3_s` `3.50 GB`, `do_pf=1`, `rem1` split) | Hexagon v75 | `.aegon` `q3_m`/`q3_s` | `1.79 s` | **`44.02`** (`42.17` @ 1.26K) | **`7.20`** (`9.53` @ 1.26K) | **`16.72`** (**2.32×**) | **Beats Q4 `6.99`** (+10.8% vs pre-fix `6.50`); both `q3_m` & `q3_s` exact `ORION-9472` |
| `9277ce1` | 2026-12-17 | Vk Phase #2: SWAR `unpackUnorm4x8` `Q3_G32` + `4×4` DP4A (`37.0°C`, 15% bat) | Adreno 750 | `.aegon` `q3_m` | `4.01 s` | **`181.17`** (@ 1.26K) | **`11.40`** (+8.5% vs Q4 @ 40.5°C) | **`22.13`** (**NEW RECORD**) | **+6.7% vs Q4 `20.74`**; exact `ORION-9472` @ 1.26K |

---

### D. `Qwen3.5-4B` (`32L` 3:1 DeltaNet + GQA; `2.74 GB` GGUF → `1.99 GB` `q3_m` `.aegon`)

| Commit | Date | Milestone / Change | Backend | Format | Load | Prefill (tok/s) | Decode (tok/s) | Spec Decode | Quality / Notes |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `1939794` | 2026-12-16 | Milestone 1B: First ARM64 CPU + Hexagon v75 | ARM64 CPU | GGUF | — | — | `3.76` | — | Reference oracle (`adb shell`) |
| `1939794` | 2026-12-16 | Milestone 1B: Initial Hexagon v75 | Hexagon v75 | GGUF | — | `7.49` | `6.55` | — | 1-token prefill |
| `9cfc19b` | 2026-12-16 | Milestone 2: Initial Adreno 750 Vulkan 1.1 | Adreno 750 | GGUF | — | `10.67` | `14.38` | — | — |
| `1bb4f86` | 2026-12-16 | Batched prefill (`B=8` HVX / Vk FP32) | Hexagon v75 | GGUF | — | `14.35` | `6.57–6.71` | — | **1.92×** HVX prefill |
| `1bb4f86` | 2026-12-16 | Adreno compute tuning | Adreno 750 | GGUF | — | `24.22` | `15.91` | — | — |
| `9a373cb` | 2026-12-16 | Hardware INT8 DP4A + `Q8_G32` KV (`32K`) | Adreno 750 | GGUF | — | `50.63` | `15.98` | — | `32,768` ctx verified |
| `9c3085b` | 2026-12-16 | Adaptive Speculative Gating (prose check) | Adreno 750 | GGUF | — | `50.63` | `15.98–17.23` | `17.23` | Eliminated `-20%` ungated prose penalty |
| `e5a0f51` | 2026-12-16 | 32×32 Tiled DP4A | Adreno 750 | GGUF | — | `63.83` | `15.6–17.2` | — | — |
| `2f200eb` | 2026-12-16 | Low-LDS `BK=64` DP4A `B=128` + batched DeltaNet | Adreno 750 | GGUF | — | **`99.05`** | **`15.6–17.2`** | — | **1.55×** Vk prefill jump |
| `8c702c3` | 2026-12-17 | HVX Wave 1: Deal-Then-Add + `B=32` `2×4` | Hexagon v75 | GGUF | `8.20 s` | `35.36` (`28.60` @ 1.4K) | `8.36` (`7.27` @ 1.4K) | — | **2.46×** prefill; exact `ORION-9472` |
| `c2a060d` | 2026-12-17 | HVX Wave 2: FP16 `Vhf` GQA KV + Fused Decode | Hexagon v75 | GGUF | `9.59 s` | **`34.28`** (**`32.36`** @ 1.4K) | **`8.25–8.36`** (`7.89` @ 1.4K) | — | **+13.1%** 1.4K prefill, **+8.5%** 1.4K decode; exact `ORION-9472` |
| *Phase 2+* | 2026-12-17 | HVX Phase #2: `Q3_G32` (`q3_m`, `1.99 GB`, `do_pf=1`, `rem1` split) | Hexagon v75 | `.aegon` `q3_m` | `3.54 s` | `30.47` (`28.53` @ 1.4K) | **`8.25`** (`9.62` @ 1.4K) | **`16.99`** (**2.06×**) | **2.7× faster load**, exact `ORION-9472` @ 1.4K, 28% smaller disk |
| `9277ce1` | 2026-12-17 | Vk Phase #2: SWAR `Q3_G32` + `4×4` DP4A + 64-tok 4B batch (`37.4°C`, 14% bat) | Adreno 750 | `.aegon` `q3_m` | `3.18 s` | `58.84` (@ 1.4K) | `11.39` (@ 14% bat) | **`18.62`** (**NEW RECORD**) | **+8.1% vs Q4 `17.23`**; exact `ORION-9472` @ 1.4K; zero KGSL timeouts |

---

### E. `Qwen4-35B-A3B` (+20B Engram, `40L` 256×Top-8 MoE; `26.10 GB` Split-GGUF → `21.67 GB` `.aegon` `Q2_G32`)

| Commit | Date | Milestone / Change | Backend | Format | Load | Prefill (tok/s) | Decode (tok/s) | Notes |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `3415a80` | 2026-12-16 | Initial S24 Ultra live MoE (12 GB phone) | Hexagon v75 | GGUF Q2K | `~7.5 s` | `0.77` | `0.90` | Initial LRU cache |
| `3415a80` | 2026-12-16 | Initial S24 Ultra live MoE (12 GB phone) | Adreno 750 | GGUF Q2K | `~7.5 s` | `1.53–1.81` | `2.58` | Parallel 8-expert batched MoE |
| `14c3008` | 2026-12-16 | 4-row 16-lane `subgroupShuffleXor` Q2K/Q4K | Hexagon v75 | GGUF Q2K | `7.0 s` | `1.05` | `1.38` | 8 MB VTCM |
| `14c3008` | 2026-12-16 | 4-row 16-lane `subgroupShuffleXor` Q2K/Q4K | Adreno 750 | GGUF Q2K | `7.0 s` | `3.68` | `4.30` | 1.55 GB LRU |
| `e5a0f51` | 2026-12-16 | `.aegon` v1 contiguous `Q2_G32` (1 UFS seek vs 3) | Adreno 750 | `.aegon` Q2 | `3.50 s` | `4.28` | `4.53` | 1,666-slot LRU (+30.8% capacity) |
| `ab9b3c4` | 2026-12-16 | Async GPU+UFS overlap + fused `Q2_G32` GLU + `mode=5` HC | Adreno 750 | `.aegon` Q2 | `3.43 s` | **`4.86`** | **`5.09–5.23`** | Host RTX 3090: `20.62 tok/s` |
| `8c702c3` | 2026-12-17 | HVX Wave 1: Pure-HVX `Q2_G32` + 4T router/HC/UFS | Hexagon v75 | `.aegon` Q2 | `2.11 s` | `3.24` | `3.98` | **3.09×** prefill / **2.88×** decode vs baseline |
| `c2a060d` | 2026-12-17 | HVX Wave 2: Async DSP+UFS + `B=16` Grouped MoE + 2,168 LRU | Hexagon v75 | `.aegon` Q2 | **`1.70 s`** | **`5.19–5.35`** | **`4.04`** | **5.10×** prefill (**beats Vulkan `4.86`!**); exact `ORION-9472` @ 230 |
| `0c317eb` | 2026-12-17 | moe-northstar: `B=32` expert-grouped Vk prefill + TinyLFU-SLRU cache + `L+1` lookahead + MoE spec verify (54°C, 11% battery) | Adreno 750 | `.aegon` Q2 | `5.01 s` | **`10.57`** (@ 435 tok) | `3.26` (spec, @ 435) / `4.59` (`SPEC=0`, prose) | **2.17×** prefill; exact `ORION-9472`; 2,565 MiB auto cache, hit 56.0%, lookahead hit 57.7%; RSS 5.58 GB |
| `0c317eb` | 2026-12-17 | moe-northstar: Method 16 `B=32` + TinyLFU-SLRU + `L+1` lookahead + MoE spec verify (55°C) | Hexagon v75 | `.aegon` Q2 | `2.18 s` | **`8.37`** (@ 435 tok) | `2.88` (spec, @ 435) | **1.56×** prefill; exact `ORION-9472`; 1,785 MiB cache, hit 54.1%, prefetch hit 63.2%; RSS 2.16 GB |
| `6ca1b88` | 2026-12-17 | **Integrated North Star**: UDMA default + Method 16 `B=32` + TinyLFU-SLRU + `L+1` lookahead (charging, 39.6°C) | Hexagon v75 | `.aegon` Q2 | **`1.55 s`** | **`8.79`** (@ 731 tok) | **`5.40`** (prose) / `3.65` (grounded) | **NEW ALL-TIME `Qwen4-35B` RECORD (+33.7% decode, +64.3% prefill; beats Vulkan on BOTH!)**; exact `ORION-9472`; RSS `2.59 GB` (vs `6.66 GB` Vk) |
| *MoE `Q2_G64`* | 2026-12-18 | Larger cache sweep (`3,681 MiB` auto-cache, `3,927` slots = 38.3% of experts, cool 34.1°C) | Adreno 750 | `.aegon` `Q2_G32` | `4.22 s` | `6.82` (@ 35 tok) | **`5.35`** (**NEW VK RECORD**) | `80.5%` cache hit, `59.3%` lookahead hit, `miss_io=80.2 ms`, RSS `6.21 GB` |
| *MoE `Q2_G64`* | 2026-12-18 | **`Q2_G64` (`2.25 bpw`, `20.73 GB`, `9.06 GB` experts)** + `AUTO_CACHE_MAX=12 GiB` (`2,718` slots in `2.30 GiB` DSP VA, 39.0°C post-pack) | Hexagon v75 | `.aegon` `Q2_G64` | `2.55 s` | `6.50` (needle) / `5.10` | **`4.43`** (vs `4.32` `Q2_G32`) | **`+11.4%` more cached experts (`2,439 → 2,718`), `82.2%` cache hit** (`-31%` evictions); exact `ORION-9472`, char-identical prose to RTX 3090; RSS `2.45 GB` |
| *MoE `Q2_G64`* | 2026-12-18 | **`Q2_G64` (`2.25 bpw`, `20.73 GB`)** (`4,092–4,356` slots = 42.5% of experts in `3.68 GiB`, warm 39.5°C post-pack) | Adreno 750 | `.aegon` `Q2_G64` | `5.77 s` | `5.36` (needle) / `5.28` | `4.20` *(39.5°C GPU-warm)* | **`82.8%` cache hit, `88.1–97.0%` lookahead hit**, `miss_io` `80.2 → 67.8 ms/tok`; exact `ORION-9472`; host RTX 3090: **`21.70 tok/s`** |

---

### F. Hexagon v75 Hardware UDMA (`feature/hvx-udma`, 2026-12-17, S24 Ultra, unsigned PD)

`AEGON_HVX_UDMA=1` (double-buffered DDR→VTCM ping-pong, `src_bypass=1`; descriptors in DDR, since `dmstart` on a VTCM descriptor kills the unsigned PD). All outputs bit-identical to `l2fetch` (`diff_l2 = 0`), `diff_cpu ≤ 0.00058`.

| Shape (rows×cols) | Q4_G32 l2fetch → UDMA | Q3_G32 | Q2_G32 |
| :--- | :---: | :---: | :---: |
| `10240×2560` | `25.9 → 53.9 GB/s` (**2.08×**) | `20.3 → 29.1` (1.43×) | `21.0 → 25.7` (1.22×) |
| `2560×10240` | `26.6 → 48.9` (1.84×) | `26.8 → 46.0` (1.72×) | `18.8 → 37.8` (2.01×) |
| `6144×1536` | `27.8 → 44.2` (1.59×) | `13.9 → 20.8` (1.49×) | `16.2 → 17.5` (1.08×) |
| `1536×12288` | `25.9 → 56.4` (**2.18×**) | `25.5 → 47.2` (1.86×) | `13.7 → 33.5` (**2.45×**) |
| `2048×6144` | `27.1 → 52.4` (1.93×) | `29.4 → 43.0` (1.46×) | `22.3 → 32.1` (1.44×) |
| `512×2048` | `46.8 → 29.8` (0.64×) | `28.1 → 23.6` (0.84×) | `16.5 → 14.4` (0.87×) |

Fused gate+up GLU+quant: Q4 `1.73–2.11×`, Q3 `1.62–1.95×`. `src_bypass=0` is only `0.8–1.5×` (L2-allocating reads). Plain GEMVs under 1.5 M weights stay on `l2fetch`.

| Model | Decode `UDMA=0` → `UDMA=1` (tok/s) | Prefill | Greedy text |
| :--- | :---: | :---: | :---: |
| `gemma-4-E2B.aegon` (64 tok) | `13.44 → 22.80` (**1.70×**) | `102 → 119` | identical |
| `Qwen3.5-2B-q3m.aegon` (64 tok) | `18.98 → 29.02` (**1.53×**) | `72 → 73` | identical |

### G. Batched UDMA GEMM: speculative verify + Hexagon prefill (`feature/northstar-integrated`, 2026-12-18, S24 Ultra)

Batched `Q4_G32`/`Q3_G32` GEMMs (`B = 2..32`, matrices ≥ 1.5 M weights) now stream weights through the same DDR→VTCM ping-pong tiles as single-token decode. Kernel time in ms, `l2fetch → UDMA` (speedup), median of 3 runs at 32.8 °C (`AEGON_BENCH_UDMA_BATCH=1 hvx_gemv_bench`):

| Shape (rows×cols) | Format | B=2 | B=3 | B=4 | B=8 | B=16 | B=32 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `10240×2560` | Q4_G32 | `1.08 → 0.71` (1.53×) | `1.07 → 0.72` (1.48×) | `1.01 → 0.74` (1.37×) | `1.67 → 1.43` (1.17×) | `3.18 → 2.79` (1.14×) | `6.08 → 5.50` (1.10×) |
| `10240×2560` | Q3_G32 | `1.21 → 0.98` (1.23×) | `1.37 → 1.01` (1.35×) | `1.37 → 1.03` (1.33×) | `2.35 → 1.92` (1.22×) | `4.49 → 3.79` (1.19×) | `8.10 → 7.40` (1.09×) |
| `2560×10240` | Q4_G32 | `0.82 → 0.52` (1.57×) | `0.85 → 0.55` (1.54×) | `1.10 → 0.79` (1.40×) | `1.90 → 1.55` (1.23×) | `3.59 → 3.06` (1.17×) | `6.84 → 6.07` (1.13×) |
| `2560×10240` | Q3_G32 | `0.71 → 0.65` (1.10×) | `0.73 → 0.66` (1.11×) | `0.78 → 0.67` (1.16×) | `1.43 → 1.30` (1.10×) | `2.90 → 2.62` (1.11×) | `5.53 → 5.29` (1.05×) |
| `6144×1536` | Q4_G32 | `0.43 → 0.31` (1.38×) | `0.41 → 0.32` (1.30×) | `0.46 → 0.34` (1.36×) | `0.77 → 0.64` (1.20×) | `1.39 → 1.24` (1.12×) | `2.74 → 2.47` (1.11×) |
| `6144×1536` | Q3_G32 | `0.52 → 0.41` (1.26×) | `0.49 → 0.41` (1.18×) | `0.53 → 0.43` (1.24×) | `0.99 → 0.80` (1.24×) | `1.82 → 1.52` (1.20×) | `3.56 → 3.01` (1.18×) |
| `2048×6144` | Q4_G32 | `0.42 → 0.29` (1.45×) | `0.43 → 0.31` (1.41×) | `0.54 → 0.42` (1.30×) | `0.92 → 0.79` (1.17×) | `1.71 → 1.57` (1.09×) | `3.39 → 3.11` (1.09×) |
| `2048×6144` | Q3_G32 | `0.38 → 0.33` (1.14×) | `0.40 → 0.34` (1.17×) | `0.41 → 0.35` (1.17×) | `0.76 → 0.67` (1.13×) | `1.50 → 1.33` (1.13×) | `3.00 → 2.68` (1.12×) |
| `9216×2560` | Q4_G32 | `0.91 → 0.64` (1.43×) | `0.97 → 0.66` (1.47×) | `0.91 → 0.67` (1.36×) | `1.51 → 1.28` (1.18×) | `2.88 → 2.53` (1.14×) | `5.48 → 4.98` (1.10×) |
| `9216×2560` | Q3_G32 | `1.12 → 0.88` (1.27×) | `1.19 → 0.91` (1.31×) | `1.23 → 0.93` (1.33×) | `2.12 → 1.73` (1.23×) | `4.06 → 3.40` (1.19×) | `7.47 → 6.66` (1.12×) |
| `2561×2560` | Q4_G32 | `0.27 → 0.21` (1.28×) | `0.28 → 0.22` (1.29×) | `0.27 → 0.23` (1.21×) | `0.46 → 0.41` (1.11×) | `0.86 → 0.79` (1.09×) | `1.62 → 1.57` (1.04×) |
| `2561×2560` | Q3_G32 | `0.33 → 0.26` (1.26×) | `0.34 → 0.27` (1.27×) | `0.35 → 0.28` (1.27×) | `0.64 → 0.52` (1.24×) | `1.21 → 1.00` (1.20×) | `2.19 → 1.95` (1.12×) |
| `1537×1536` | Q4_G32 | `0.11 → 0.10` (1.10×) | `0.12 → 0.11` (1.10×) | `0.13 → 0.12` (1.14×) | `0.21 → 0.20` (1.08×) | `0.38 → 0.37` (1.04×) | `0.73 → 0.71` (1.03×) |
| `1537×1536` | Q3_G32 | `0.12 → 0.11` (1.11×) | `0.13 → 0.12` (1.13×) | `0.14 → 0.12` (1.13×) | `0.27 → 0.22` (1.21×) | `0.50 → 0.42` (1.18×) | `0.94 → 0.82` (1.15×) |

- Every case is bit-identical to `l2fetch` (`diff_l2 = 0`), with clean output canaries and no UDMA timeout, error or fallback. `diff_cpu ≤ 0.000564` for `B ≤ 4`. The largest is `0.000625` (Q4 `2560×10240`, `B ≥ 16`); `l2fetch` has the same error there, so it comes from the HVX kernel's rounding, not from UDMA.
- UDMA wins on every shape at every batch size, so the automatic cutoff is `UDMA_MAX_GEMM_B = 32` (the full prefill batch).

End to end, `q3_m` packs, `--temp 0 --max-tokens 64 --max-ctx 2048`, `AEGON_SPECULATIVE=1`, on battery (not charging). Grounded = ~610-token `ORION-9472` needle + copy prompt, mean of 2 passes in different arm order; prose = 1 run, 24–27-token prompt. All decode figures are tok/s:

| Model | Backend | Grounded decode: `UDMA=0` | `UDMA=1` before (`1d04725`) | `UDMA=1` now | Gain vs before | Hexagon prefill before → now | Prose decode `UDMA=0` / before / now | Battery temp (°C) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `gemma-4-E4B-q3m` | hexagon | `11.61` | `12.47` | **`14.46`** | **+16%** | `43.8 → 45.9` | `6.9` / `11.9` / `11.9` | `35.8–41.8` |
| `gemma-4-E4B-q3m` | hybrid | `11.91` | `12.57` | **`14.86`** | **+18%** | — (GPU) | `6.9` / `11.9` / `12.5` | `37.0–42.0` |
| `gemma-4-E2B-q3m` | hexagon | `15.72` | `17.48` | **`20.43`** | **+17%** | `141.7 → 145.0` | `12.0` / `22.4` / `20.8` | `35.0–40.5` |
| `gemma-4-E2B-q3m` | hybrid | `16.16` | `18.79` | **`20.41`** | **+9%** | — (GPU) | `11.8` / `19.8` / `20.4` | `35.1–40.9` |
| `Qwen3.5-2B-q3m` | hexagon | `22.84` | `26.71` | **`32.48`** | **+22%** | `75.6 → 79.7` | `17.7` / `28.8` / `29.6` | `33.3–41.4` |
| `Qwen3.5-2B-q3m` | hybrid | `22.71` | `27.80` | **`33.41`** | **+20%** | — (GPU) | `17.8` / `29.2` / `29.1` | `33.7–41.4` |
| `Qwen3.5-4B-q3m` | hexagon | `13.75` | `14.45` | **`17.83`** | **+23%** | `29.6 → 30.7` | `7.6` / `14.3` / `13.9` | `38.4–42.3` |
| `Qwen3.5-4B-q3m` | hybrid | `13.80` | `14.40` | **`17.98`** | **+25%** | — (GPU) | `7.7` / `14.0` / `14.3` | `39.5–42.3` |

- Greedy text is character-identical across all three arms and both backends for each model and prompt, and every grounded run returned `ORION-9472`.
- `UDMA=0` also turns off the older single-token UDMA path, so the change from this work is "before → now".
- Prose rarely drafts, so it mostly runs single-token decode; its before/now change was mixed (−7% to +5%) and was not repeated, so treat it as no measured gain. Hybrid prefill runs on the GPU and swung widely with heat, so it is not compared.
- One extra E4B hybrid run failed with `vkQueueSubmit` `-4` (`VK_ERROR_DEVICE_LOST`) during GPU prefill at 41.8 °C, before any Hexagon handoff. It did not recur in 4 runs with each DSP build at 40.7–41.8 °C; cause unknown. It is excluded from the table.
- `Qwen4-35B-A3B` (`Q2_G32`, Hexagon): short `ORION-9472` check, same text before and after.

---

### H. `Q3_G32` UDMA kernels + GPU KV handoff + hybrid MoE (`feature/northstar-integrated`, 2026-12-18, S24 Ultra)

**H1. `Q3_G32` kernels.** `Q3_G32` UDMA time in ms, `c50d14a → now`, median of 5 interleaved rounds at 30.0–32.1 °C, battery 6–7%:

| Shape (rows×cols) | B=1 | B=2 | B=3 | B=4 | B=8–32 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `10240×2560` | `0.395 → 0.295` (1.34×, ~39 GB/s) | 1.88× | 1.55× | 1.22× | 1.17–1.18× |
| `2560×10240` | `0.237 → 0.208` (1.14×, ~55 GB/s) | 1.93× | 1.37× | 1.08× | 1.08× |
| `6144×1536` | `0.194 → 0.136` (1.43×, ~30 GB/s) | 1.58× | 1.37× | 1.15× | 1.13–1.14× |
| `1536×12288` | `0.175 → 0.156` (1.12×) | — | — | — | — |
| `2048×6144` | `0.127 → 0.112` (1.13×) | 1.82× | 1.35× | 1.07–1.09× | 1.07–1.09× |

Fused gate+up GLU: E2B `0.395 → 0.277` (1.43×), E4B `0.831 → 0.603` (1.38×), Qwen3.5-4B `0.748 → 0.540` (1.39×), Qwen3.5-2B `0.338 → 0.304` (1.11×).

- All 140 cases pass in every round: UDMA equals `l2fetch` exactly (`diff_l2 = 0`), no overrun, timeout or fallback.
- The `45–54 GB/s` goal was **not** reached on `10240×2560` (~39) or `6144×1536` (~30). These shapes are now limited by compute.
- Tile cap 64 vs 128 vs 256 rows: ≤ 1% difference, so it stays at 64.
- `lm_head` (Q4) takes ~13% of a plain decode step on E4B (9.5 ms) and ~24% on Qwen3.5-2B (7.8 ms). It already uses UDMA; larger tiles gave 0.5–5%, so nothing changed there.

**H2. End to end.** `q3_m`, `--max-tokens 64`, ~610-token needle + copy prompt, mean of 2 passes in different arm order, charging at 7–9%, 37.7–41.2 °C. Decode in tok/s, `c50d14a → now`:

| Model | Backend | Grounded decode | `SPECULATIVE=0` decode | Hexagon prefill |
| :--- | :---: | :---: | :---: | :---: |
| Gemma 4 E2B | hexagon | `20.7 → 22.2` (+8%) | `16.1 → 19.9` (**+24%**) | `149.4 → 155.4` |
| Gemma 4 E2B | hybrid | `20.8 → 22.1` (+6%) | `18.5 → 21.1` (+14%) | — (GPU) |
| Qwen3.5-2B | hexagon | `31.5 → 33.5` (+6%) | `29.8 → 30.6` (+3%) | `79.7 → 83.5` |
| Qwen3.5-2B | hybrid (1 pass) | `33.6 → 33.9` (+1%) | `30.2 → 30.6` (+1%) | — (GPU) |
| Gemma 4 E4B | hexagon | `15.0 → 16.2` (+8%) | `11.4 → 12.7` (+11%) | `46.2 → 50.0` |
| Gemma 4 E4B | hybrid | `14.7 → 16.2` (+10%) | `11.7 → 13.4` (+14%, new: 1 pass) | — (GPU) |
| Qwen3.5-4B | hexagon | `17.6 → 19.1` (+8%) | `13.7 → 15.0` (+10%) | `30.8 → 32.5` |
| Qwen3.5-4B | hybrid | `18.0 → 19.4` (+8%) | `14.0 → 16.0` (+14%) | — (GPU) |

- Grounded text is character-identical before/after, with speculation on/off, and on both backends; every completed run returned `ORION-9472`.
- Prose decode (1 run each, Hexagon, speculation on): E2B `20.7 → 24.6`, Qwen3.5-2B `29.4 → 29.7`, E4B `12.3 → 13.5`, Qwen3.5-4B `13.1 → 15.2`.
- Prose **wording changed** on E2B and E4B with speculation on. The batched kernel now does one `qf32` accumulation per superblock instead of two, the likely cause (not proven). On E4B, speculation on and off already gave different prose before this change.
- Hybrid GPU prefill fell as the phone heated up: E2B `559–594 → 152–258` tok/s, E4B `131–187 → 64–70` tok/s.

**H3. Vulkan ↔ Hexagon KV handoff on the GPU.** Compute shaders convert Vulkan `Q8_G32` KV to and from Hexagon `Vhf`; the CPU only copies. Staging is allocated and paged in on a helper thread during prefill. ~1.44K-token prompt + follow-up turn, ms. CPU path = 2 runs; GPU path = 1 run of the final code at 39.5–40.0 °C:

| Model | First Vk→Hex: CPU → GPU | Hex→Vk resync: CPU → GPU | Second Vk→Hex: CPU → GPU | Payload |
| :--- | :---: | :---: | :---: | :---: |
| Gemma 4 E2B | `31.6–38.5 → 6.5` | `29.7–48.7 → 15.5` | `23.2–26.5 → 6.6` | `15.8 MiB` |
| Qwen3.5-2B | `37.6–89.9 → 12.7` | `44.3–79.9 → 17.7` | `54.1–70.2 → 13.1` | `37.2 MiB` |
| Gemma 4 E4B | `47.4–67.5 → 15.4` | `35.6–47.0 → 23.0` | `23.2–38.5 → 11.1` | `44.7 MiB` |
| Qwen3.5-4B | `85.4–93.9 → 26.0` | `80.0–85.3 → 33.1` | `66.6–69.7 → 29.2` | `96.4 MiB` |

- Text is identical on the CPU and GPU paths for all 4 models. On the RTX 3090, GPU and CPU transfers are bit-exact (logit diff 0).
- Goal `< 5–15 ms` (Vk→Hex) and `< 15–30 ms` (resync): met on E2B and Qwen3.5-2B, missed by 0.4 ms on E4B's first handoff, and missed on Qwen3.5-4B (copying 96 MiB dominates).
- `AEGON_HYBRID_GPU_HANDOFF=0` selects the CPU path.

**H4. `Qwen4-35B-A3B` hybrid.** Vulkan prefills, exports its state and is released before Hexagon loads. `--max-tokens 48`, speculation on, 41.1–41.5 °C, battery 9–10%:

| Prompt | Backend | Prefill (tok/s) | Decode (tok/s) | Handoff (export + import) | Peak RSS |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 613 tokens | hexagon | **`7.72`** | **`3.75`** | — | **`2777 MiB`** |
| 613 tokens | hybrid (2 runs) | `4.42` / `4.78` | `3.28` / `2.07` | `110` / `178 ms` | `6517–6588 MiB` |
| 1446 tokens | hexagon | **`8.38`** | **`3.42`** | — | **`2970 MiB`** |
| 1446 tokens | hybrid | `6.45` | `2.80` | `191 ms` | `6770 MiB` |

- **Hybrid loses to pure Hexagon here** at both lengths and uses more than twice the memory, so Hexagon stays the recommended and automatic backend for this model. Loading and releasing Vulkan plus starting Hexagon costs ~13 s, and the warm GPU prefills no faster than Hexagon. The release works: RSS falls from ~6.4 GB to 0.6–1.2 GB before Hexagon starts, with no out-of-memory kill.
- Five more Hexagon runs of the 613-token prompt (both builds, 38.5–40.7 °C): `8.27–8.56` prefill, `3.95–4.06` decode.
- **Open: the 613-token needle is unreliable on this 2-bit model.** Hexagon with the default cache misses `ORION-9472`, identically on `c50d14a` and this build, and Vulkan on the RTX 3090 misses it too. CPU, hybrid, and Hexagon with a 1000 or 2000 MiB cache find it. Repeated probes give identical logits, and every tested setup is about equally far from the CPU logits (RMS `2.08–2.20`), so the default cache is no worse than the others; why small numeric differences grow this large is not known. All 1446-token runs were correct.

**H5. GPU device loss.** Five hybrid runs at 40.7–41.2 °C failed in GPU prefill with `vkQueueSubmit` `-4` (E4B once, Qwen3.5-2B four times in a row; 2 of the 5 on `c50d14a`). They are excluded above. It did not recur in 6 later Qwen3.5-2B runs at 40.5 °C; cause unknown. Hybrid sessions on the dense models now continue on Hexagon when GPU prefill fails (unit-tested; not yet triggered on the phone).

### I. Speculative drafting for ordinary prose: MTP drafters + cheaper exact verify (`feature/northstar-integrated`, 2026-12-18, S24 Ultra)

Each step uses an n-gram match when there is one (free), otherwise the model's official MTP drafter on the phone's CPU, otherwise a plain step. An adaptive policy picks 0–3 draft tokens from measured times and acceptance. Drafters: E2B 151 MB, Qwen3.5-2B 117 MB, E4B 152 MB, Qwen3.5-4B 231 MB. The 35B has no drafter here.

**I1. End to end.** `q3_m` models, `--temp 0`, `--max-tokens 128`, `--max-ctx 2048`. Prose = 32–36-token prompt; grounded = 607–613-token `ORION-9472` prompt. tok/s = net decode including drafting. Started at ≤ 38.0 °C except E2B hybrid (up to 38.7 °C) and one Qwen3.5-4B hybrid run (38.3 °C). **One run per cell**, so differences of a few percent are noise.

| Model | Backend | Prose: off | Prose: n-gram | Prose: + drafter | Grounded: off | Grounded: n-gram | Grounded: + drafter |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Gemma 4 E2B | Vulkan | `21.76` | `21.52` | **`34.21`** | `13.80` | `27.72` | **`37.14`** |
| Gemma 4 E2B | Hexagon | **`25.56`** | `24.25` | `24.71` | `22.46` | **`28.29`** | `26.32` |
| Gemma 4 E2B | Hybrid | `23.29` | `25.00` | **`25.02`** | `23.31` | **`30.58`** | `30.52` |
| Qwen3.5-2B | Vulkan | `37.33` | `37.83` | **`38.34`** | `31.94` | **`58.05`** | `54.01` |
| Qwen3.5-2B | Hexagon | **`33.64`** | `31.34` | `32.81` | `32.02` | **`41.55`** | `39.32` |
| Qwen3.5-2B | Hybrid | **`32.95`** | `31.61` | `32.01` | `31.72` | **`40.28`** | `37.41` |
| Gemma 4 E4B | Vulkan | `12.85` | `12.33` | **`19.30`** | `8.38` † | `22.77` | **`23.07`** |
| Gemma 4 E4B | Hexagon | `13.65` | `14.09` | **`16.28`** | `12.72` | `19.83` | **`20.77`** |
| Gemma 4 E4B | Hybrid | `14.46` | `14.28` | **`15.15`** | `13.82` | **`21.36`** | `20.92` |
| Qwen3.5-4B | Vulkan | `16.70` | `16.63` | **`22.85`** | `15.72` | `34.06` | **`34.67`** |
| Qwen3.5-4B | Hexagon | `15.91` | `15.45` | **`16.14`** | `15.18` | `21.33` | **`21.48`** |
| Qwen3.5-4B | Hybrid | **`16.04`** ‡ | `15.36` | `16.00` | `15.66` | **`22.19`** | `22.17` |
| Qwen4-35B-A3B | Hexagon | `5.73` | **`6.03`** | — | **`5.04`** | `4.98` | — |

† GPU clock limited by heat in both tries, so the gain in this row is overstated. ‡ Also limited, but hybrid decodes on Hexagon. Clock limits were not recorded for the dense Hexagon runs or for Vulkan prose on E2B, E4B and Qwen3.5-4B, so heat may have slowed some of those.

- **Every run's text is identical to the same backend with `AEGON_SPECULATIVE=0`**, and every grounded run returns `ORION-9472`.
- The drafter pays for prose on Vulkan (E2B, E4B, Qwen3.5-4B) and on E4B Hexagon. Elsewhere it is within noise of off or slightly slower: "drafting never slows a step" is the policy's aim, not a guarantee. It spends a few rounds measuring before it gives up, which shows on short Qwen3.5-2B answers. Those timings are now kept across `aegon_session_reset`; this came after the runs above and is unit-tested only.
- On grounded text n-gram does nearly all the work; the drafter adds little, except on E2B Vulkan.
- 35B: n-gram drafts are often accepted (43/53 and 49/74), but a verify step costs about as much as it saves.

Drafter runs in detail (accepted / drafted tokens; ms are totals over the answer; `accepted/step` includes n-gram):

| Model | Backend | Prompt | MTP accepted | Accepted/step | Draft ms | Verify ms | Plain ms | Peak RSS | Start °C |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Gemma 4 E2B | Vulkan | prose | `63/98` | `0.98` | `626` | `2969` | `118` | `2355 MiB` | `38.0` |
| Gemma 4 E2B | Vulkan | grounded | `9/12` | `2.10` | `195` | `3028` | `195` | `2348 MiB` | `37.7` |
| Gemma 4 E2B | Hexagon | prose | `13/24` | `0.13` | `292` | `1378` | `3470` | `1268 MiB` | `37.9` |
| Gemma 4 E2B | Hexagon | grounded | `3/3` | `1.44` | `102` | `4017` | `708` | `1249 MiB` | `38.1` |
| Gemma 4 E2B | Hybrid | prose | `53/78` | `0.74` | `634` | `4138` | `303` | `2417 MiB` | `38.4` |
| Gemma 4 E2B | Hybrid | grounded | `3/3` | `1.44` | `95` | `3471` | `596` | `2407 MiB` | `38.0` |
| Qwen3.5-2B | Vulkan | prose | `36/60` | `0.43` | `611` | `1107` | `1594` | `2094 MiB` | `38.0` |
| Qwen3.5-2B | Vulkan | grounded | `4/10` | `1.31` | `158` | `1590` | `603` | `2097 MiB` | `38.0` |
| Qwen3.5-2B | Hexagon | prose | `3/8` | `0.03` | `72` | `319` | `3480` | `1119 MiB` | `38.0` |
| Qwen3.5-2B | Hexagon | grounded | `1/1` | `1.81` | `11` | `2011` | `190` | `1121 MiB` | `38.0` |
| Qwen3.5-2B | Hybrid | prose | `2/8` | `0.03` | `82` | `445` | `3440` | `2169 MiB` | `37.5` |
| Qwen3.5-2B | Hybrid | grounded | `2/6` | `1.31` | `52` | `2694` | `649` | `2180 MiB` | `33.4` |
| Gemma 4 E4B | Vulkan | prose | `62/128` | `0.95` | `912` | `5385` | `282` | `4205 MiB` | `38.0` |
| Gemma 4 E4B | Vulkan | grounded | `2/2` | `2.17` | `150` | `5250` | `104` | `3913 MiB` | `37.6` |
| Gemma 4 E4B | Hexagon | prose | `53/77` | `0.74` | `757` | `5869` | `1174` | `2327 MiB` | `37.8` |
| Gemma 4 E4B | Hexagon | grounded | `1/1` | `2.17` | `64` | `5899` | `151` | `1765 MiB` | `38.0` |
| Gemma 4 E4B | Hybrid | prose | `41/57` | `0.49` | `868` | `4239` | `3276` | `3935 MiB` | `38.0` |
| Gemma 4 E4B | Hybrid | grounded | `1/1` | `2.17` | `44` | `5876` | `149` | `3958 MiB` | `38.0` |
| Qwen3.5-4B | Vulkan | prose | `82/124` | `1.82` | `1318` | `4111` | `128` | `3812 MiB` | `38.0` |
| Qwen3.5-4B | Vulkan | grounded | `1/3` | `2.24` | `50` | `3433` | `66` | `3999 MiB` | `38.0` |
| Qwen3.5-4B | Hexagon | prose | `38/51` | `0.43` | `942` | `2914` | `4011` | `2306 MiB` | `37.9` |
| Qwen3.5-4B | Hexagon | grounded | `1/3` | `2.24` | `57` | `5604` | `65` | `2227 MiB` | `38.0` |
| Qwen3.5-4B | Hybrid | prose | `42/56` | `0.49` | `1034` | `3346` | `3558` | `4194 MiB` | `38.0` |
| Qwen3.5-4B | Hybrid | grounded | `1/3` | `2.24` | `55` | `5431` | `63` | `3716 MiB` | `37.4` |

**I2. Cost of checking drafts, bit-exact with one-token decode.** Vulkan verify now uses INT8 dot products (`dp4a`) where the device has them. `B` = tokens per step; ratio = `B=4` step / plain step:

| Model (Vulkan) | `B=4`, `dp4a` |
| :--- | :---: |
| Qwen3.5-2B | **`1.63×`** |
| Gemma 4 E2B | **`1.41×`** |
| Qwen3.5-4B | **`2.08×`** |
| Gemma 4 E4B | **`1.42×`** |

- The previous kernel needed `3.1–3.5×` on these models.
- `dp4a`: 0 of 45 checks differ on all four dense models. It rounds activations to INT8, so plain Vulkan text can differ from earlier builds. `AEGON_VK_VERIFY_KERNEL=cur` selects the old kernel.
- Two other candidates (`fp16`, `tloop`) were exact on the RTX 3090 but **wrong on Adreno**, and were removed with four slower ones.
- 35B on Hexagon: 0 of 77 checks differ (was 11 of 77). Median `264 / 419 / 559 / 676 ms` for `B=1..4`.

**I3. Bugs found on the way, all fixed.**

- *Drafter, ARM only:* an assembly register constraint corrupted half of the Gemma drafter's KV reads, so almost nothing was accepted on the phone.
- *Vulkan Gemma:* drafting stopped for good after 512 tokens. Exact past the window and the KV ring wrap on PC; past the window on the phone (E2B).
- *MoE prefetch (old):* a stale worker could fill a reused expert slot with another expert's bytes. Stress test: 8 of 200 runs failed before, 0 of 200 after.
- *Desktop Vulkan only:* after about 10 contexts in one process, the NVIDIA cards vanished from the device list. One idle instance now keeps the driver loaded.

**I4. Open.** Plain Vulkan decode of Gemma slows a lot with a ~600-token prompt (E2B `23.9 → 14.9 tok/s`). The old kernels do it too, so GPU attention cost is the next target. About 90 s of continuous GPU load halves the GPU clock limit; runs whose mean limit fell below 900 MHz are repeated once and marked.

---

### J. Where a `Qwen4-35B-A3B` token's time goes, and two fixes (`feature/wave4-moe-ufs`, 2026-12-19, S24 Ultra)

**J1. Time per decoded token.** Hexagon, drafting off, 36-token prose prompt, screen on, `AEGON_PROFILE=1`. "In memory" comes from `AEGON_MOE_REPLAY=1`: run a token, rewind the state, run it again with all its experts loaded (bit-identical logits).

| ms per token | `Q2_G32` (2439 slots) | `Q2_G64` (2718 slots) |
| :--- | :---: | :---: |
| Whole token | `184–195` | `160` |
| Waiting for experts to load | `53–58` | `31` |
| Same token, experts in memory | `97` | `102` |
| of which DSP expert maths / rest of the layers | `23 / 49` | `25 / 50` |
| Predicting the next experts | `17–19` | `16` |

So faster storage alone cannot pass ~10 tok/s on this phone; the rest is compute.

**J2. Before / after.** Predictions now use an 8-bit copy of the router (20 MB instead of reading 80 MB of `f32` per token), and the n-gram embedding rows are requested from flash when the token starts. `AEGON_MOE_CACHE_MB=2048` in every run so both sides hold the same number of experts, 38.6–42.0 °C, `--temp 0`. Prose = 127 tokens, mean of 2 runs in mirrored order; grounded = 613-token prompt, 1 run.

| | Prose: before | Prose: after | Grounded: before | Grounded: after | Prefill (613): before | Prefill: after |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Q2_G32` | `5.28` (4.77, 5.79) | **`6.00`** (5.57, 6.42) | `5.21` | **`5.87`** | `10.71` | **`12.41`** |
| `Q2_G64` | `5.74` (5.93, 5.55) | **`6.20`** (6.20, 6.20) | `5.82` | **`6.25`** | `8.50` | **`11.06`** |

- Text is identical before and after in every pair, and all grounded runs return `ORION-9472`.
- Prediction fell from 14–21 to 4–7 ms per token. Load waits did not change beyond noise.
- `AEGON_MOE_PREFETCH_TOP=5` (load only the five likeliest guesses early) gave `6.56` (6.71, 6.40) on G64 and `5.91` (5.79, 6.03) on G32 prose. Not the default: mixed result, two runs each, not tried on the long prompt.
- Compare only within this table: cache size, heat and screen state differ from section I.

**J3. Not worth building on 12 GB.** A RAM tier for evicted experts: free memory already falls to 1.4–1.8 GiB with the default cache. `O_DIRECT` reads: 1.4 ms per expert against 1.8 ms through `mmap`, but they bypass the file cache, which served about 60% of demand loads on the long prompt. Smaller slabs to fill the DSP address window: no extra slots.

### K. Less NPU overhead and faster 2-bit experts for `Qwen4-35B-A3B` (`feature/wave5-35b-compute`, 2026-12-19, S24 Ultra)

Before = `5bfb195`. Hexagon, drafting off, `AEGON_MOE_CACHE_MB=2048`, `--temp 0`. What changed: one long FastRPC call serves the per-layer steps from shared memory; new `Q2_G32` / `Q2_G64` expert kernels and short-row `Q4_G32` kernels; the 2 MB router is read with User DMA; n-gram rows are prepared on a second CPU thread.

**K1. Before / after.** Charging, 37.4–41.6 °C. Prose = 127 tokens, two runs; grounded = 613-token prompt, one run. Measured before the fix in K3.

| tok/s | Prose: before | Prose: after | Grounded: before | Grounded: after | Prefill (613): before | Prefill: after |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Q2_G32` | `5.42`, `5.47` | **`7.36`, `7.19`** | `4.39` | **`6.16`** | `10.76` | **`11.46`** |
| `Q2_G64` | `6.62`, `5.93` | **`7.98`, `7.99`** | `5.55` | **`7.23`** | `10.51` | **`10.72`** |

| ms per token, experts already in memory | Before | After |
| :--- | :---: | :---: |
| `Q2_G32` | `100.9` | **`71.6`** |
| `Q2_G64` | `105.9` | **`68.8`** |
| `Q2_G64`, with the K3 fix (phone unplugged and slower) | `131.6` | **`86.7`** |

**K2. Expert kernels, 8 experts.** `Q2_G32` 0.544 → 0.338 ms (1.61x), `Q2_G64` 0.592 → 0.309 ms (1.91x); no output bit differs.

**K3. A thread handoff bug, found and fixed.** The first version changed the scores, and often the text, in some `Q2_G64` prose runs. Merging the hyper-connection norm with quantization made all four NPU threads read the layer input right after the calling thread copied it. LLVM emits no memory barrier for release or sequentially consistent atomics on Hexagon, so one helper thread could read the input before the copy was visible. `barrier` at the handoff was not enough (1 of 4 runs still drifted); `syncht` was.

| `Q2_G64` / `Q2_G32` prose runs whose logits match the reference | |
| :--- | :---: |
| Without the fix (diagnostic builds, same session) | `0 of 18` |
| Merged step switched off | `5 of 5` |
| With the fix (8 × `Q2_G64`, 2 × `Q2_G32`) | **`10 of 10`** |

The fix has no measurable cost: expert plus layer time on the NPU was 49.9 ms per token before it and 48.8 ms after. The grounded prompt and tok/s tables were not repeated with the fix.

### L. GPU attention split + MTP drafters on the GPU (`feature/vk-speed`, `9782af4`, 2026-12-19, S24 Ultra)

Vulkan only. Three changes: long KV scans are split over several workgroups, with KV reads shared by the query heads (`a54c25f`); the MTP drafters of all four dense models run on the GPU instead of the CPU (`a4e16c3`, `e77f66e`); drafting records fewer Vulkan commands (`a7fb7ea`).

**L1. End to end.** `q3_m` models, `--temp 0`, 96 new tokens, `--max-ctx 2048`. Before = old attention kernel (`AEGON_VK_ATTN=old`) + CPU drafter (`AEGON_MTP_DEVICE=cpu`), in the same build, so it already has the cheaper command recording and the steadier draft policy. Phone on AC power, screen off, 35–38 °C at the start of each run, GPU limit about 900 MHz (not the full 1 GHz). tok/s = net decode including drafting.

| Model | Prose: off | Prose: before | Prose: after | 607 tokens: before → after | 1.4K tokens: before → after | Peak RSS before → after |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Gemma 4 E2B | `23.7` | `27.6`, `31.4` | **`36.4`, `37.8`** | `33.0` → **`50.9`** | `28.5` → **`48.1`** | `2343` → `2366 MiB` |
| Qwen3.5-2B | `38.9` | `37.6`, `35.6` | **`49.3`, `49.2`** | `44.0` → **`69.0`** † | `52.5` → **`59.4`** † | `2088` → `2068 MiB` |
| Gemma 4 E4B | `15.2`, `16.0` | `19.0`, `19.3` | **`22.1`** ‡ | `22.0` → **`32.0`** | `20.2` → `23.0` § | `4491` → `4512 MiB` |
| Qwen3.5-4B | `18.3`, `18.6` | `23.7`, `20.5` | **`28.1`, `28.6`** | `34.0` → `35.4` § | `28.2` → `32.7` § | `4436` → `4339 MiB` |

Two values are two runs. All 607- and 1.4K-token cells are **one run each**. † The two kernels word this answer differently, so acceptance differs too. ‡ The second run was slowed by heat (`17.7` at a mean of 737 MHz) and is left out. § Not settled. Both 1.4K pairs come from an earlier, noisy pass on battery (L4); the later pass lost its connection before them. For Qwen3.5-4B at 607 tokens that earlier pass gave the opposite order (`37.5` before, `33.5` after). n-gram does nearly all the drafting there, so read it as no change.

- **Text:** every run with the GPU drafter is identical to the same kernel with `AEGON_SPECULATIVE=0`, on all four models and all three prompts, and every long-prompt run returns `ORION-9472`. The new attention kernel rounds differently from the old one, so some answers are worded differently from earlier builds (Qwen3.5-2B on all three prompts, Gemma 4 E2B on prose).
- **Draft time** for the prose answer, CPU → GPU: E2B `490–607` → `165 ms`, E4B `574–722` → `173 ms`, Qwen3.5-4B `1114–1409` → `325–354 ms`. Qwen3.5-2B now gains from drafting; with the CPU drafter it did not.
- CPU and Hexagon sessions, and hybrid, keep the CPU drafter. Hybrid with the GPU drafter was not tried.

**L2. Plain decode with a long prompt, old → new attention** (`AEGON_SPECULATIVE=0`, 64 tokens, one run each, earlier turn):

| Model | 607 tokens | 1.4K tokens |
| :--- | :---: | :---: |
| Gemma 4 E2B | `14.8` → **`25.4`** | `11.1` → **`24.7`** |
| Gemma 4 E4B | `10.2` → **`15.0`** | — |
| Qwen3.5-2B | `29.6` → **`34.7`** | — |

E2B attention fell from `29.96` to `2.89 ms` per token. This closes the open point in I4. Short Qwen3.5-2B prompts measured 4% slower in that turn (`39.1` → `37.5`, two runs each), cause unknown and not re-tested as a pair.

**L3. Up to 7 drafts instead of 3** (`AEGON_SPEC_MAX_K=7`): slower in all six comparisons on AC power that were not limited by heat, for example `69.0` → `40.8` (Qwen3.5-2B, 607 tokens) and `50.9` → `40.2` (E2B, 607 tokens). These include compiling the extra kernels on first use. Default stays 3.

**L4. Found on the phone.**

- The new kernels for checking 5–7 tokens were exact on the RTX 3090 but **wrong on Adreno** from the fifth token on (90 failed checks). Keeping one running total per token loop fixed it; all checks pass on the phone. The default setting never used them.
- Single stalled steps (200 ms instead of 80) made the draft policy avoid longer drafts for the rest of the answer. It now limits how much one slow step counts.
- On battery with the screen off, identical runs varied up to 3x even with the GPU clock near 900 MHz. On AC power they agreed closely. The phone trying to sleep is the likely cause, not proven. Earlier battery numbers in this file may have been affected too.

### M. Dense models on the NPU: drafters, striped kernels, one-call steps (`feature/hex-dense-parity`, 2026-12-20, S24 Ultra)

Hexagon and Hybrid backends, all four dense models. Four changes: one DSP call per step with the argmax on the DSP (`fed3b14`); word-striped `Q4_G32`/`Q3_G32` kernels that serve 2–4 tokens per memory pass (`d7fcebf`); the MTP drafters run on the NPU instead of the CPU (`6bac0aa`, `ce84ef5`); a fix for a rare wrong result after an idle HVX unit (M4).

**M1. End to end.** `q3_m` models, `--temp 0`, `--max-ctx 2048`, final build. Each cell is plain (`AEGON_SPECULATIVE=0`) → drafted (`--draft-model`), net tok/s including draft time. Prose: 96 tokens, median of 3 runs (lowest–highest). 607 tokens: 64 new tokens, 2 runs. 1.4K tokens: 64 new tokens, 1 run. Phone on battery, screen off, **in front of a fan**, 30.7–32.6 °C at the start of each run.

| Model, backend | Prose | 607-token prompt | 1.4K-token prompt | Prefill at 607 (tok/s) | Peak RSS, plain → drafted |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Gemma 4 E2B, Hexagon | `25.8` (24.5–26.6) → **`36.6` (33.9–37.0)** | `23.8` (23.6–23.9) → **`40.2` (37.9–42.6)** | `21.8` → **`34.6`** | `194.5` | `1131` → `1258 MiB` |
| Qwen3.5-2B, Hexagon | `34.3` (34.1–37.1) → **`39.2` (35.0–46.1)** | `34.2` (33.3–35.2) → **`56.6` (53.9–59.3)** | `32.2` → **`45.2`** | `116.1` | `982` → `1000 MiB` |
| Gemma 4 E4B, Hexagon | `15.9` (15.7–16.1) → **`23.5` (22.8–23.6)** | `14.1` (13.7–14.4) → **`25.6` (25.6–25.7)** | `13.1` → **`21.2`** | `67.8` | `2204` → `2330 MiB` |
| Qwen3.5-4B, Hexagon | `16.5` (16.0–16.5) → **`23.5` (23.5–26.1)** | `15.2` (15.1–15.3) → **`28.0` (27.1–28.9)** | `14.7` → **`25.7`** | `45.1` | `2089` → `2105 MiB` |
| Gemma 4 E2B, Hybrid | `26.6` (26.0–26.7) → **`34.2` (32.2–36.2)** | `24.2` (23.5–24.8) → **`44.4` (44.2–44.5)** | `23.3` → **`38.8`** | `601.6` | `2360` → `2388 MiB` |
| Qwen3.5-2B, Hybrid | `34.5` (34.3–37.0) → **`42.8` (41.6–43.0)** | `37.0` (36.8–37.1) → **`59.9` (59.8–60.0)** | `36.1` → **`46.5`** | `215.5` | `2030` → `2034 MiB` |
| Gemma 4 E4B, Hybrid | `15.1` (15.1–15.9) → **`23.0` (22.5–23.4)** | `14.1` (14.0–14.1) → **`27.2` (27.1–27.4)** | `14.3` → **`25.1`** | `205.9` | `4489` → `4532 MiB` |
| Qwen3.5-4B, Hybrid | `16.2` (15.6–16.4) → **`23.8` (22.9–23.9)** | `16.0` (15.6–16.4) → **`30.2` (30.1–30.3)** | `16.1` → **`25.8`** | `89.5` | `4338` → `4344 MiB` |

- **Text:** every drafted run is identical to the plain run on the same backend, and every long-prompt run returns `ORION-9472`.
- On the 607- and 1.4K-token prompts most accepted drafts come from the n-gram lookup, not from the MTP model.
- Qwen3.5-2B gains least on prose and varies most; in one earlier pair of runs the drafter gave nothing (`35.4` plain, `34.9` drafted).
- `AEGON_MTP_DEVICE=cpu` keeps the CPU drafter.

**M2. Cost of one step, old layout → striped** (`spec_cost`, median ms; `AEGON_HVX_NO_STRIPE=1` is the old layout):

| Model | 1 token | 2 tokens | 3 tokens | 4 tokens |
| :--- | :---: | :---: | :---: | :---: |
| Gemma 4 E2B | `35.0` → `34.2` | `48.6` → `38.3` | `62.1` → `49.3` | `77.2` → **`53.8`** |
| Qwen3.5-2B | `27.6` → `26.6` | `45.8` → `32.7` | `55.7` → `39.0` | `70.8` → **`43.1`** |
| Gemma 4 E4B | `63.5` → `62.7` | `86.3` → `75.0` | `107.4` → `94.8` | `137.8` → **`104.1`** |
| Qwen3.5-4B | `59.0` → `58.6` | `82.2` → `68.0` | `103.6` → `86.9` | `137.0` → **`98.4`** |

Logits are bit-identical in both layouts. Loading takes 35–96 ms longer. `Qwen4-35B-A3B` keeps the old layout.

**M3. Sustained load, Hexagon vs Vulkan.** Qwen3.5-4B with its drafter, 512-token prose answers back to back, phone on battery **in front of a fan**.

| | Hexagon | Vulkan |
| :--- | :---: | :---: |
| Duration, runs | 10 min, 21 | 17 min, 29 (one short break after 7 min) |
| Mean (lowest–highest) tok/s | `23.4` (21.7–24.6) | `23.6` (21.5–26.8) |
| First five → last five runs | `23.9` → `23.2` | `22.5` → `24.5` |
| Battery temperature | `28.7` → `32.5 °C` | `29.7` → `32.2 °C` at most |
| GPU clock limit | 903 MHz | 903 MHz (one sample at 834) |
| Battery used | 7 points | 9 points |
| Tokens per battery point | about 1,530 | about 1,650 |

**No thermal or battery advantage of the NPU was measured.** Neither backend was limited by heat with the fan on, so this does not say which one lasts longer without a fan. Battery is read in whole points, so that difference is within the error.

**M4. Found on the phone.**

- **First HVX job after a pause.** On the S24 Ultra, one vector instruction on a worker thread could lose its result in the first HVX job after the unit had been idle, leaving 32 wrong floats. On `Qwen4-35B-A3B` this changed the logits in up to 1 of 50 tokens in stress tests. Waiting does not help (16 of 1,679 first jobs wrong after a 20 µs wait); a 10 µs throwaway HVX job does (0 of 1,725). Every op now does this after 100 µs idle. The fault also exists in builds before this section, at a lower rate.
- **`Qwen4-35B-A3B` is unchanged:** logits hash equal to the known-good value in 7 of 7 runs of the final build (4 × 16 and 3 × 64 tokens). Speed in three alternating pairs of 64 tokens: `945272a` `9.13`, `9.06`, `9.45`; final `9.32`, `9.07`, `9.04` tok/s.
- RMSNorm now uses `1/sqrt` instead of `powf(-0.5)`. Last bits can differ, and 1 of 24 comparison texts changed against `945272a` (Gemma 4 E2B, Hybrid, prose).
- **Open: GPU prefill failures on a hot phone.** Five Hybrid runs at about 42 °C, charging, lost the Vulkan device (`vkQueueSubmit` `-4`) and continued on Hexagon; four finished with the right text, one was cut off by its time limit. 18 of 18 runs at 30–31 °C worked, at the same speed as `945272a`. The GPU was limited to 500 MHz shortly after the failures, so heat is the likely cause, but this was not tested.

### N. Smooth screen while the GPU computes (`feature/vk-ui-smooth`, 2026-12-20, S24 Ultra)

The phone draws its screen with the GPU that runs the model. At the normal queue priority Adreno does not interrupt a running submit, so one 128-token prefill batch (about 0.57 s) froze every app. The Vulkan queue now asks for `VK_QUEUE_GLOBAL_PRIORITY_LOW` (`VK_KHR_global_priority`, or the `EXT` version). Adreno 750 accepts it and then interrupts the model for each frame. If a driver refuses, the queue falls back to normal priority. `AEGON_VK_GLOBAL_PRIORITY=low|medium|default`; default `low` on Android, unchanged elsewhere.

**N1. Scrolling in the app during a Bench run.** Qwen3.5-2B `q3_m` + drafter, 512 + 128 tokens, 120 Hz, on battery, screen recording on, one run per cell. Time between frames on screen, from the system's frame timeline.

| Backend | Phase | Frames/s before → after | p95 ms | p99 ms | Longest ms |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Vulkan | prefill | 2.8 → **118.9** | 587.0 → 13.6 | 587.0 → 15.9 | 587.0 → **21.4** |
| Vulkan | decode | 74.5 → **118.4** | 37.4 → 10.1 | 48.4 → 16.3 | 573.7 → **17.0** |
| Hybrid | prefill | 11.1 → **118.4** | 566.4 → 14.6 | 566.9 → 19.0 | 566.9 → **21.2** |
| Hybrid | decode (NPU) | 117.2 → 118.6 | 9.7 → 9.8 | 18.0 → 14.5 | 27.6 → 16.3 |
| Hexagon (no change) | prefill | 118.4 → 118.8 | 9.8 → 9.6 | 15.5 → 14.6 | 17.4 → 17.1 |

**N2. Speed, normal → low.** The model now gives way to the screen, so it costs speed only while the screen moves.

| Situation | Prefill tok/s | Decode tok/s |
| :--- | :---: | :---: |
| Screen still (CLI, 1,446 tokens, Vulkan, 2 runs each, no drafts) | 209.8 → 209.9 | 32.8 → 33.0 |
| Watching the Bench screen, no recording (Vulkan, 2 runs each) | 214.3 → 208.1 (−2.9%) | 42.7 → 42.9 |
| Scrolling without pause at 120 Hz + recording (Vulkan) | 215.5 → 180.8 (−16%) | 44.1 → 32.2 (−27%) |
| Scrolling without pause at 120 Hz + recording (Hybrid) | 211.0 → 177.9 (−16%) | 44.7 → 45.3 |

Text is identical at both priorities, with and without drafts.

**N3. Splitting a batch into many short submits was not needed.** At normal priority, submits of about 5 ms only cut the longest prefill gap from 594 to 86 ms (30 frames/s). On top of low priority they changed nothing, so the code was left out.

### O. New 2026 small models: MiniCPM5, Granite 4.2, LFM3 (`feature/model-expansion`, 2026-12-20/21, S24 Ultra)

Models packed from the labs' own Hugging Face repos (`openbmb/`, `ibm-granite/`, `LiquidAI/`). Every run uses `--temp 0`, `--max-ctx 2048`, 160 new tokens, the screen off, and the phone idle (thermal status 0–1). Prompts: **prose** = 33–39 tokens of free writing; **needle** = 558–572 tokens of notes with one secret code; **needle_long** = 1,288–1,317 tokens. "Spec" = n-gram drafting (`AEGON_SPECULATIVE=1`); "+DSpark" adds the model's DSpark drafter. Every completed drafted run gave exactly the same text as the plain run (`SPEC=1 == SPEC=0`), and every needle run recalled the code (ORION-9472), except LFM3 on the 558-token needle, which was still thinking at 160 tokens.

**O1. Decode tok/s, plain / spec** (LFM3, MiniCPM5-2B and Granite 3B: build `e1a8acb`, phone charging; Granite 8B: build `e34d0f9`, on battery).

| Model | Backend | Prose | Needle | Needle_long | Needle prefill tok/s | Peak RSS |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| LFM3-1.7B `q4` | Vulkan | 42.2 / 47.5 | 43.6 / **68.0** | 42.8 / 46.2 | 373 | 1.19 GB |
| LFM3-1.7B `q4` | Hexagon | 41.0 / 43.4 | 39.5 / 55.5 | — | 109 | 1.00 GB |
| LFM3-1.7B `q4` | Hybrid | 41.1 / 43.9 | 39.7 / 56.2 | 38.2 / 42.0 | 372 | 1.24 GB |
| MiniCPM5-2B `q4` | Vulkan | 30.1 / 31.7 | 29.7 / **67.8** | 28.3 / 52.1 | 249 | 1.63 GB |
| MiniCPM5-2B `q4` | Hexagon | 29.7 / 31.4 | 26.7 / 49.0 | 21.0 / 36.6 | 85 | 1.27 GB |
| MiniCPM5-2B `q4` | Hybrid | 29.9 / 31.6 | 26.9 / 49.8 | 22.8 / 36.3 | 239 | 1.51 GB |
| Granite 4.2 3B `q4` | Vulkan | 22.9 / 24.3 | 21.2 / **45.5** | 18.9 / 31.3 | 146 | 2.07 GB |
| Granite 4.2 3B `q4` | Hexagon | 19.3 / 20.5 | 16.8 / 30.4 | 11.6 / 17.9 | 51 | 1.87 GB |
| Granite 4.2 3B `q4` | Hybrid | 19.2 / 19.6 | 17.0 / 30.9 | 13.8 / 19.2 | 144 | 2.11 GB |
| Granite 4.2 8B `q4` | Vulkan | 8.2 / 10.6 | 8.2 / **22.3** | 9.7 / 23.1 | 69 | 4.86 GB |

Granite 3B Vulkan needle_long plain is from the six fault-retest runs on `e34d0f9` (18.7–19.3 tok/s, one 12.5 while the phone warmed). Granite 8B runs only on Vulkan here: its weights do not fit the Hexagon 32-bit address window, and it needs 4.6 GB pinned, so it loads only when at least 6.1 GB is free (see O4).

*(Superseded by section U: smaller, better pack and all three backends.)*

**O2. MiniCPM5-15B-A2.5B `q3_m` (MoE, 7.0 GB) on the NPU only** (`e34d0f9`, on battery). Vulkan and Hybrid are refused on this 12 GB phone (6.5 GB of GPU memory would be pinned).

| Prompt | Plain | Spec | +DSpark | Prefill tok/s | Peak RSS |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Prose | 3.19 | 3.53 | 3.07 | 4.8–6.7 | 3.2–3.6 GB |
| Needle | 2.73 | 2.18 | 2.29 | 4.9–6.8 | 4.4–4.7 GB |
| Needle_long | 2.30 | 3.32 ¹ | 3.25 ¹ | 4.4–7.6 | 4.6–4.8 GB |

¹ On `e34d0f9` both drafted needle_long runs failed after 0–100 tokens with `0x68` (the NPU process was reset): the step-link serve call was still running on the DSP while batched prefill/verify calls started. `a485318` stops the step link before every batched call; on that build both runs complete with the same text as plain (`d2b496b3`). Retest on `a485318` (charging), decode tok/s: needle_long plain 3.65, spec 3.32, +DSpark 3.25; needle spec 3.88, +DSpark 3.56; prose spec 4.45; prefill 7.3–8.2 tok/s. Qwen4-35B-A3B on the same build: same text as before (prose `a51180f1`, needle spec `8acdc2ec`), 7.70 / 6.04 tok/s.

Needle and needle_long text equals the PC's. The 15B is usable only on the NPU and slowly: expert reads from storage dominate, and the expert cache shrinks to the free memory.

**O3. DSpark drafters on the phone** (`e34d0f9`, on battery, MiniCPM5-2B `q4`, decode tok/s plain → +DSpark).

| Backend | Prose | Needle |
| :--- | :---: | :---: |
| Vulkan | 21.4 → 18.2 | 28.9 → **44.8** |
| Hexagon | 21.4 → 23.2 | 23.5 → **40.3** |
| Hybrid | 24.4 → 18.6 | 16.9 → **32.9** |

On grounded prompts drafting gives 1.5–1.9×, mostly from n-gram drafts (68 of 88 accepted); on free prose the drafter still does not pay for itself on the phone: one drafter round costs about as much as a plain step, and acceptance is low (7–18 of 9–39). On the PC (RTX 3090, Vulkan) the same drafters give prose 157 → 292 (2B), 145 → 193 (15B), 234 → 278 (LFM2.5-8B) and needle 156 → 428, 145 → 243, 240 → 321 tok/s, with text identical to plain.

**O4. Memory guard (`e34d0f9`).** MiniCPM5-15B `--backend hybrid` loaded the full NPU copy (2.3 GB of pinned rpcmem) and then the full GPU copy (about 6.5 GB of pinned KGSL memory) with 3.9 GB free, and the phone rebooted twice (kernel panic, `BootReason 0x1C`). Every Vulkan, Hexagon and Hybrid load now first compares the memory it will pin (Hexagon always; Vulkan only on GPUs that share system RAM) with `MemAvailable` minus 1.5 GB (`AEGON_MEM_MARGIN_MB`), and fails with a clear message instead. MoE hybrid never pins both copies (GPU prefill, release, then NPU decode), dense hybrid does so only when both fit, and MoE expert caches shrink to the budget. On the phone, Granite 8B Vulkan was refused cleanly at 5.5 GB free (needs 4.6 GB pinned) and ran when 6.4 GB was free; no existing model (Gemma 4, Qwen3.5, Qwen4-35B) is refused across the 4.2–7.4 GB the phone usually has free.

**O5. Checks.**
- Qwen4-35B-A3B on Hexagon, pre-branch `4eb8ae9` vs `e1a8acb`, alternating: identical text; decode 7.33 / 6.72 vs 6.75 / 7.00 tok/s, needle prefill 12.43 vs 12.42 tok/s: no regression.
- MiniCPM5-2B, `e1a8acb` vs `e34d0f9`, prose, 6 alternating pairs each: Vulkan 27.3/27.7, 27.8/15.6, 24.8/22.1, 29.2/29.3, 30.3/30.1, 23.2/29.1; Hexagon 33.1/33.7, 25.1/25.0, 30.2/22.2, 33.2/32.8, 33.2/33.3, 19.4/20.5 (old/new): no regression; swings come from the phone's state.
- GPU device loss: once on `e1a8acb` (Granite 3B Vulkan needle_long, `VK_ERROR_DEVICE_LOST`). Since prefill is split into submits of about 40 G multiply-adds (`1854d26`), 6/6 of the same run and 10/10 `vk_determinism` repeats were clean, with no new GPU faults. One wrong LFM3 Vulkan text on the very first build (hot phone, in use) never came back in about 60 later runs and 35 determinism repeats.
- Workspace tests on the final code: `scripts/test-all.py --full` (one Vulkan process per RTX 3090, CPU tests alongside, CPU-oracle answers stored in `.local/test-ref-cache/`, fails on any warning). `--quick` reuses the stored answers and skips the pure-CPU self-tests when the CPU-oracle source is unchanged (about 5 min instead of about 35).
- LFM2.5-8B-A1B and its drafter are PC-verified but not phone-benchmarked (user decision).

### P. Pinned-memory ceiling, 4 KiB-aligned experts, O_DIRECT and a reclaimable RAM tier for `Qwen4-35B-A3B` (`feature/moe-tiered-io`, `99caf7f`, 2026-12-21, S24 Ultra)

What changed, all lossless:
- **Pinned ceiling.** Trunk + KV + expert cache together stay under `min(4.25 GiB, MemAvailable − 2.5 GiB)` on a 12 GB phone (was up to ~5.4 GiB for the expert cache alone). A model that does not fit is refused cleanly.
- **4 KiB-aligned experts.** Experts used to start at 1920 mod 4096, so the engine could never read them with `O_DIRECT`. `aegon-pack repack` copies an existing file into the aligned layout without re-quantizing (+119 KB on 21 GB; 84–110 s on the phone itself). Old files still load.
- **O_DIRECT from one I/O thread.** `O_DIRECT` into `rpcmem` fails on the S24 Ultra (`EFAULT`), so Hexagon reads go through an aligned bounce buffer; Adreno `HOST_VISIBLE` memory accepts direct reads. `AEGON_MOE_DIRECT_IO=auto|1|0`.
- **RAM tier (T2).** Experts evicted from the pinned cache move to anonymous 128 MiB chunks the kernel can take back (`MADV_DONTNEED`), and the app frees them on `onTrimMemory`. `AEGON_MOE_RAM_TIER_MB=auto|0|<N>`.
- **Prefetch rules.** No waiting on prefetch batches, predicted experts protected from eviction, warm-up after prefill. The confidence gate (`AEGON_MOE_PREFETCH_GATE=1`) is **off by default**: it was slower on the phone (P3).

**P1. Kernel probe** (`aegon-io-probe`, `/data` is f2fs on dm-74): legacy AIO `io_setup` works for a shell process; `STATX_DIOALIGN` = 4096 / 4096; `nr_hw_queues` is not readable (SELinux); one 864 KB expert read with `O_DIRECT`: p50 0.60 ms into heap, 0.76 ms into Vulkan memory, `EFAULT` into `rpcmem`. Engine path (`moe_io_bench --engine`, G64): bounce 0.81 ms p50, buffered 1.42 ms.

**P2. Before / after, Hexagon, `--temp 0`, `--max-ctx 2048`.** Before = `4eb8ae9` on the original file. Prose = 127 tokens, mean of 2 runs in mirrored order; grounded = 613-token `ORION-9472` prompt, 1 run. AC power, 30–36 °C. "Aligned" rows use the repacked file. Every run of the new build gives the same logits hash per prompt and model (also with `AEGON_SPECULATIVE=1`), and the same text as before; every grounded run finds `ORION-9472`.

| `Qwen4-35B-A3B` | Prose prefill | Prose decode | Prose peak RSS | Grounded prefill | Grounded decode | Grounded peak RSS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| G64 before | 7.59 | 9.34 | 3,052 MiB | 6.17 | 4.28 | 3,336 MiB |
| G64 aligned, O_DIRECT | **8.63** | 10.09 | **1,418 MiB** | 8.28 | 7.50 | **1,426 MiB** |
| G64 aligned, O_DIRECT + RAM tier (**default**) | 8.45 | **10.18** (+9%) | 1,926 MiB | **9.99** (+62%) | **7.67** (+79%) | 2,176 MiB |
| G64 aligned, + gate on | 7.22 | 9.12 | 1,928 MiB | 9.89 | 7.71 | 2,165 MiB |
| G64 original file, new build, `DIRECT_IO=0` | 8.10 | 8.55* | 2,934 MiB | 10.87 | 7.69 | 3,112 MiB |
| G32 before | 7.13 | 6.09 | 3,259 MiB | — | — | — |
| G32 aligned, O_DIRECT + RAM tier (**default**) | 7.91 | 6.69 (8.00 steady) | 2,050 MiB | — | — | — |

\* with the gate on, which was the default at the time. The grounded "before" and "O_DIRECT" rows got 2,416 cache slots, the others 2,718 (more free RAM at load), so compare grounded rows within those two groups. G32 run 1 of the new build followed a 23 GB repack write-back and was slowed by it; "steady" is run 2 (before: 5.14 in run 2).

**P3. Prefetch gate on the phone** (G64 prose, RAM tier on): `MIN_P` 0.012 / 0.009 / 0.006 / off → 9.00 / 9.12 / 9.82 / **10.18** tok/s. Fewer prefetches move misses onto synchronous reads, and the single UFS queue still has room while the NPU computes. The gate stays available for A/B.

**P4. Memory safety.** No low-memory kills during the session; the RAM tier gave back 3 × 128 MiB chunks under pressure during one grounded run, with no errors. Raw logs: `.local/missions/moe-tiered-io/raw/`.

### Q. Better 2-bit `Qwen4-35B-A3B` at the same size: smarter bit allocation, GPTQ and mixed 2/3-bit experts (`feature/packer-quality`, `737e722`, 2026-12-21, RTX 3090 + S24 Ultra)

What changed (packer only, old `.aegon` files still load):
- **Stage 1, bit allocation (`q2_m`).** Spends the bits where error hurts most (attention, router, shared expert, embeddings) instead of uniform 2-bit. +0.89% size.
- **Stage 2, GPTQ (`--calib`).** Error-compensating rounding from a 30K-token calibration capture (`AEGON_CAL_DUMP`; 45% chat-formatted text: raw text alone broke end-of-answer behaviour).
- **Stage 3, mixed experts (`--moe-mixed`).** Each expert is stored as `Q2_G64` (2.25 bpw) or `Q3_G32` (3.5 bpw). The 20 "super experts" per layer are pinned to 3-bit and the rest are chosen by a knapsack on measured error. Total: 2,048 3-bit / 8,192 2-bit experts. Dedicated Vulkan and HVX kernels give the same bits as the general ones. +17 KB over Stage 1.
- **Hexagon VA fix.** A smaller trunk let the expert cache map one more 256 MiB slab and run out of the NPU's 32-bit address space during speculative verify (`method=10 ... 0x2`). The cache now keeps 64 MiB free (16 MiB without speculation; `AEGON_DSP_VA_RESERVE_MB`) and steps slab size down instead of failing.

**Q1. Quality** (RTX 3090 Vulkan, `--temp 0`; KL = teacher-forced KL against the source GGUF; suite = 82 prompts of math, code and instruction following):

| Pack | Size | KL | Top-1 match | Assistant-turn KL | Suite | Math | Code | Instr. | Answers cut off |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Base `Q2_G32` | 22.93 GB | 0.672 | 71.6% | — | 64/82 | 47 | 13 | 2 | — |
| Stage 1 | +0.89% | 0.432 | 75.8% | 0.363 | 79/82 | 49 | 20 | 8 | 13 |
| Stage 2 (GPTQ) | +0.89% | 0.374 | 78.2% | 0.336 | 78/82 | 50 | 18 | 8 | 4 |
| **Stage 3 (mixed + GPTQ)** | **+0.89%** | **0.360** | **79.1%** | **0.299** | **79/82** | 50 | 20 | 7 | 4 |

Held-out expert-layer error: Stage 3 −57% vs Stage 1.

**Q2. RTX 3090 speed** (Vulkan, idle host, fixed 255 tokens, 6×2 alternating runs, Stage 3 vs base):

| Prompt | Prefill | Decode | Cache slots | Hit rate |
| :--- | :---: | :---: | :---: | :---: |
| Short | 62.41 vs 61.54 (+1.4%) | 38.50 vs 38.79 (−0.8%) | 9,350 vs 13,090 | 95.4% (same) |
| Long | 121.76 vs 119.62 (+1.8%) | 41.20 vs 41.28 (−0.2%) | — | 96.7% (same) |

After merging the tiered-I/O work (`8cebe2a`): 62.82 / 38.71 short, 121.69 / 41.33 long.

**Q3. S24 Ultra** (Hexagon, `737e722`, default flags with speculative verify on; Stage 3 file 4 KiB-aligned, 23,129,326,592 B):
- **Crash fixed:** 22 / 22 runs finish with no `method=10` or other DSP errors.
- **Same text:** speculative on is byte-identical to speculative off and to PC Vulkan on every checked prompt (`ORION-9472` found verbatim).
- **Speed and memory** vs the phone's existing unaligned `Q2_G32` file:

| Prompt (127 decoded tokens, median of 3) | Prefill | Decode | Peak RSS | Cache slots | Hit rate |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Short (30 tokens), base | 9.40 | 9.34 | 2,903 MiB | 2,235 | 89.0% |
| Short, **Stage 3** | 8.38 (−11%) | 8.08 (−13.5%) | **1,919 MiB** (−34%) | 1,697 | 85.6% |
| 600-token prompt, base | 11.31 | 7.20 | 3,375 MiB | 1,779 | 62.0% |
| 600-token prompt, **Stage 3** | 8.84 (−22%) | 5.67 (−21%) | **1,904 MiB** (−44%) | 1,693 | 62.4% |

Not a like-for-like speed comparison: the phone had only the old unaligned file, which reads through the OS page cache (`legacy_mmap`, RAM tier off). The aligned Stage 3 file uses the bounce-buffer path and RAM tier from P, because `O_DIRECT` into `rpcmem` fails with `EFAULT`. Expert maths on the NPU costs the same (14.7–16.5 ms/token on both). With speculation off, Stage 3 short decode is 8.07 tok/s (9.78 before the tiered-I/O merge, unaligned).

**Open follow-up: one slot size for mixed experts.** The Hexagon expert cache sizes every slot for the largest expert. A 3-bit expert is 1.32 MiB, a 2-bit one 0.84 MiB, so a mixed file gets about 24% fewer slots than a uniform 2-bit file in the same memory (1,697 vs ~2,200) and reads more from flash. The fix is two slot sizes in the cache; uniform `Q2_G32` / `Q2_G64` files are not affected. A fair phone A/B (aligned `Q2_G64` vs aligned Stage 3, same path) belongs with that fix.

Raw logs: `.local/missions/packer-quality/scratch/phone2_eval/`.

### R. `Qwen4-35B-A3B` packed from the official BF16 weights, and two slot sizes in the Hexagon expert cache (`feature/wave2a-qwen4-bf16`, `db575b1`, 2026-12-22, RTX 3090 + S24 Ultra)

What changed:
- **Source weights.** `aegon-pack` now reads the official Hugging Face BF16 safetensors directly (`81dd084`). The Section Q pack started from an already quantized `Q2_K` GGUF, so it was quantized twice.
- **Same recipe as Q, Stage 3.** Mixed `Q2_G64` / `Q3_G32` experts, GPTQ and a 30K-token calibration, now captured from the BF16 model. Shared experts and `lm_head` stay 4-bit: on raw text that costs roughly 0.055 KL, and 8-bit would still cost roughly 0.029, for about 300 MiB more phone RAM.
- **Two slot sizes (`db575b1`).** On a mixed pack the Hexagon expert cache is split into a 0.85 MiB pool for 2-bit experts and a 1.32 MiB pool for 3-bit ones (`AEGON_MOE_Q3_POOL_PCT` overrides the default split). Uniform packs keep one pool. This closes the open follow-up from Q.

File: `Qwen4-35B-A3B-q2_m.aegon`, 23,129,326,336 B, SHA-256 `c06797e675d9897b4c90d71caac1cb86fa14d951e012446f36c1f6e0a03e9526`.

**R1. Quality against the official BF16 model** (RTX 3090 Vulkan, `--temp 0`, both packs on the same engine build):

| Pack | KL, raw text | Top-1, raw text | KL, assistant turns | Top-1, assistant turns | End-of-answer top-1 | Suite |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Section Q Stage 3 (from `Q2_K` GGUF) | 0.404 | 77.5% | 0.357 | 85.5% | 14/16 | 78/82 |
| **From official BF16** | **0.293** | **81.5%** | **0.271** | **87.7%** | **15/16** | **81/82** |

- These KL values use the BF16 model as reference. Q1 used the `Q2_K` GGUF, so the two tables can't be compared.
- One measure is slightly worse: loss on the reference assistant text rises by 0.083 nats over BF16, against 0.067 for the old pack.
- The old pack scored 79/82 in Q. It scores 78/82 on the current engine, and did so before this branch too (`733f51d` gives the same text on all 82 prompts).

**R2. S24 Ultra speed and memory of this file** (Hexagon v75, 12 GB phone, default flags, about 6.2–6.5 GiB RAM available at start):

| Prompt | Prefill (tok/s) | Decode (tok/s) | Peak RSS | Pinned expert cache | Cache hit rate |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 30 tokens, counting | 8.80 (8.56–8.82) | **9.45** (9.38–9.62) | 1,775 MiB | 2.2 GiB | 90.2% |
| 588 tokens, counting | 10.01 (9.97–10.28) | **6.51** (6.41–6.85) | 1,578 MiB | 2.2 GiB | 68.0% |
| 1,446 tokens, find a code in a long text (1 run) | 9.95 | 5.77 | 1,308 MiB | 2.2 GiB | 60.2% |

- The first two rows are medians of 3 runs (min–max) with 127 decoded tokens. Both ask the model to count to 800, which is repetitive and easy for the cache. Short everyday answers (43–78 decoded tokens, 1 run each) decoded at 6.2–6.7 tok/s.
- The pinned cache is not part of peak RSS. It shrinks when RAM is short: with 3.8 GiB available the model ran at 4.75 tok/s with a 0.26 GiB cache and 3.4 GiB peak RSS. With 3.5 GiB or less available, the memory guard refused to load it.

**R3. Fair A/B on the phone** (all files 4 KiB-aligned, all runs on the same `bounce_direct` + RAM tier path, runs interleaved, median of 3):

| Setup | Decode, 30 tokens | Decode, 588 tokens | Cache slots | Hit rate | Flash read |
| :--- | :---: | :---: | :---: | :---: | :---: |
| A: uniform `Q2_G64`, one pool | 9.81 (9.42–10.30) | 7.27 (7.26–7.36) | 2,491 / 2,390 | 90.7% / 69.0% | 5.6 / 34.9 GiB |
| **B: BF16 mixed, two pools** | **9.45** (9.38–9.62) | **6.51** (6.41–6.85) | 2,318 / 2,315 | 90.2% / 68.0% | 6.4 / 42.6 GiB |
| C: BF16 mixed, old single pool (`81dd084`) | 8.49 (7.32–8.63) | 6.07 (5.58–6.33) | 1,693 / 1,697 | 86.4% / 62.8% | 11.7 / 50.8 GiB |

- **Two pools vs one (B vs C):** +37% slots, decode +11% at 30 tokens and +7% at 588.
- **Mixed vs uniform 2-bit (B vs A):** still 4% slower at 30 tokens and 10% slower at 588, because 3-bit experts are 55% larger to read. That is the price of the better quality in R1.
- At 30 tokens A writes the list as `1,2,3` and B and C as `1, 2, 3`, so A decodes different tokens there. At 588 tokens all three write the same text.
- One 30-token C run shared the CPU with another app (7.32 tok/s, 1,417 slots). Without it C is 8.56 and B leads by 10%.
- The phone was on battery for the 30-token rounds and the first 588-token round, and charging for the last two. Each round kept one state.

**R4. Correctness on the phone:** `AEGON_SPECULATIVE=1` and `=0` give byte-identical text on 5 of 5 prompts, and `ORION-9472` is found in both. All 32 completed runs exited cleanly with no DSP errors.

Raw logs: `.local/missions/wave2a-qwen4-bf16/scratch/phone/`.

### S. 8-bit KV cache on the NPU, and contexts past 2,048 tokens (`feature/hvx-kv-compress`, `31a8eb0`, 2026-12-22, S24 Ultra)

What changed:
- **`Q8_G32` KV on Hexagon.** Keys and values are stored as int8 with one FP16 scale per 32 values: 1.88× smaller than FP16 (dense models), 3.76× smaller than FP32 (`Qwen4-35B-A3B`). Attention reads int8 directly in HVX. `AEGON_HEX_KV=fp` keeps the old format for A/B.
- **No fixed 2,048-token cap.** The limit now comes from the KV bytes and the DSP address space. An explicit request above the limit is an error; without a request, dense models get up to 8,192 tokens and MoE up to 4,096.
- **Measured address window.** The phone mapped 3,017 MiB for the DSP, so dense models plan against 3,084 MiB (was 2,355). MoE keeps 2,355: a larger expert cache would pin more RAM.
- **Direct hand-off.** Hybrid moves Vulkan's int8 KV to the NPU without going through floats.
- **Two DSP stack overflows found on the phone and fixed.** FastRPC gives the DSP 16 KB of stack. Inlined KV code overflowed it on `Qwen3.5-4B`, and a wide Q4 kernel overflowed it when 3 draft tokens were checked at once. `tests/dsp_stack.rs` now limits the stack use of these paths.

| Max context, Q8 KV (planned, Q4 packs) | Before | Now |
| :--- | :---: | :---: |
| `Gemma 4 E4B` | 2,048 | 65,536 |
| `Qwen3.5-4B` | 2,048 | 53,248 |
| `Granite 4.2 3B` | 2,048 | 32,000 |

**Setup.** `--temp 0`, up to 128 new tokens, `ORION-9472` prompt, a fresh process per run, `q3_m` packs (`Qwen4-35B-A3B`: G64, background apps closed before each run). "Old" is `37e19a4`; "FP" is the new build with `AEGON_HEX_KV=fp`. **The phone was warm and often throttled** (32–42 °C, thermal status 0–3, no cooling pauses, partly on battery, partly on AC). Dense 2K and hybrid 1.4K rows are means of 2 runs in mirrored order; every other number is one run. Treat gaps under about 10% as noise, and under about 40% for short hybrid prefill.

**S1. Hexagon, prefill / decode tok/s.**

| Model | Prompt | Old | New, FP KV | New, Q8 KV |
| :--- | :---: | :---: | :---: | :---: |
| `Gemma 4 E2B` | 2K | 190.1 / 20.2 | 193.7 / 22.4 | 181.8 / 20.9 |
| `Gemma 4 E2B` | 8K | refused | 122.2 / 16.5 | 118.4 / 17.2 |
| `Gemma 4 E2B` | 16K | refused | 64.0 / 11.4 | **80.2** / 11.3 |
| `Qwen3.5-2B` | 2K | 117.2 / 35.2 | 117.6 / 35.0 | 115.0 / 34.6 |
| `Qwen3.5-2B` | 8K | refused | 82.5 / 28.5 | 86.1 / 28.5 |
| `Qwen3.5-2B` | 16K | refused | 43.8 / 17.5 | **64.9** / 19.5 |
| `Qwen3.5-2B` | 32K | refused | above its limit | 44.0 / 14.5 |
| `Gemma 4 E4B` | 2K | 65.9 / 13.5 | 66.5 / 14.1 | 64.6 / 13.8 |
| `Gemma 4 E4B` | 8K | refused | 52.4 / 11.4 | 51.5 / 10.9 |
| `Gemma 4 E4B` | 16K | refused | 36.4 / 7.4 | 39.7 / 8.8* |
| `Qwen3.5-4B` | 8K | refused | — | 32.2 / 12.5 |
| `Qwen3.5-4B` | 16K | refused | — | 23.9 / 10.0 |
| `Qwen4-35B-A3B` | 2K | 10.5 / 6.8 | 10.4 / 7.0 | 11.0 / 8.8† |
| `Qwen4-35B-A3B` | 8K | refused | — | 9.4 / 6.3 |

\* The Q8 run was on a cooler phone (36 vs 42 °C), so part of the gap may be heat. Both runs gave the same text.
† The same setup with speculation on gave 11.8 / 6.7, so this is not evidence of a faster decode.

At 16K, Q8 prefill was 1.25× (`Gemma 4 E2B`) and 1.48× (`Qwen3.5-2B`) faster than FP in back-to-back runs at the same temperature. At 2K, Q8 prefill is 2–6% slower than FP.

**S2. Hybrid (Vulkan prefill, Hexagon decode).** The hand-off is the time to move the KV and recurrent state to the NPU.

| Model | Prompt | FP: prefill / decode | FP hand-off | Q8: prefill / decode | Q8 hand-off |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Gemma 4 E2B` | 1.4K | 567.0 / 24.7 | 8.2 ms | 645.4 / 24.1 | 6.8 ms |
| `Gemma 4 E2B` | 8K | 232.8 / 18.4 | 18.6 ms | 235.7 / 17.7 | **12.7 ms** |
| `Gemma 4 E2B` | 16K | 160.1 / 11.5 | 23.1 ms | 181.7 / 12.7 | **15.6 ms** |
| `Qwen3.5-2B` | 1.4K | 116.5 / 37.1 | 14.4 ms | 130.6 / 37.7 | 14.8 ms |
| `Qwen3.5-2B` | 8K | 136.8 / 29.8 | 47.8 ms | 107.0 / 30.3 | **38.7 ms** |
| `Qwen3.5-2B` | 16K | 105.9 / 18.1 | 54.4 ms | 103.4 / 24.0 | **44.4 ms** |
| `Gemma 4 E4B` | 1.4K | 83.2 / 14.3 | 59.3 ms‡ | 89.8 / 14.3 | 16.8 ms |
| `Gemma 4 E4B` | 8K | 75.3 / 12.0 | 41.5 ms | 82.2 / 11.5 | **32.4 ms** |
| `Qwen3.5-4B` | 1.4K | 47.0 / 16.6 | 35.0 ms | 43.3 / 16.5 | 24.4 ms |
| `Qwen3.5-4B` | 8K | 43.6 / 12.2 | 86.2 ms | 37.4 / 12.6 | **45.2 ms** |
| `Qwen4-35B-A3B` | 2K | — | — | 11.8 / 7.2 | 115.9 ms |

‡ 99.4 and 19.2 ms in the two runs.

**S3. Correctness.** 81 of 81 finished runs found `ORION-9472`, up to a 31,114-token prompt on `Qwen3.5-2B`. Speculation on and off gave the same text in 11 of 11 pairs. No DSP crash. One more run, `Gemma 4 E2B` with a 32K prompt, hit our own 10-minute limit and was not repeated. Q8 and FP KV round differently, so their texts can differ; old and new builds with FP KV gave the same text at 2K on all four models tested.

**S4. Not tested on the phone.** Prompts over 16K on any model except `Qwen3.5-2B`; prompts over 8K on `Qwen4-35B-A3B`; hybrid over 8K on the 4B models and over 2K on `Qwen4-35B-A3B`; `LFM3-1.7B`, `MiniCPM5-2B` and `Granite 4.2 3B` with the new cache (packs not on the phone); and the app's local API server with long prompts (covered by unit tests only). With Q4 packs, `Gemma 4 E4B` and `Qwen3.5-4B` loaded a 32K context and answered a 2K prompt. Peak RSS does not show the KV saving, because DSP memory is not counted in it. Raw logs: `.local/missions/hvx-kv-compress/phone/raw/`.

### T. `LFM3-1.7B` with the DSpark drafter on the GPU (`feature/lfm3-dflash2`, `5da396a`, 2026-12-22, S24 Ultra)

What changed:
- **`LiquidAI/LFM3-1.7B-DSpark` loads** as a drafter for LFM3 (Vulkan and CPU). It drafts up to 7 tokens in a row.
- **Exact verify kernel for 5–16 rows** (`lane`, now the default). It reads the weights once per pass and gives the same bits as plain decoding.
- **New drafting policy.** It knows that checking 5 to 8 rows costs the same, tries longer drafts, pauses when drafting loses and can start again.

**T1. Speed** (greedy, 256 new tokens, `--max-ctx 2048`, decode tok/s, `AEGON_SPECULATIVE=0` against `=1` with DSpark). Medians of 3 pairs, alternating which mode ran first:

| Prompt | Plain | DSpark | Ratio of medians | Each pair |
| :--- | :---: | :---: | :---: | :---: |
| Code: merge two lists (Python) | 35.9 | 50.5 | 1.41× | 1.56, 1.46, 1.32 |
| Code: LRU cache (Rust) | 32.3 | 37.3 | 1.15× | 0.76 ¹, 1.15, 1.20 |
| Code: AVL tree (Rust) | 33.2 | 41.3 | 1.24× | 1.23, 1.37, 1.22 |
| Maths: trains, squares | 35.9 | 56.5 | **1.57×** | 1.67, 1.57, 1.73 |
| Maths: polynomial integral | 33.1 | 65.6 | **1.98×** | 1.86, 1.98, 1.71 |
| Quoting: incident report | 29.8 | 100.6 | **3.38×** | 3.27, 3.38, 2.92 |
| Quoting: API spec | 33.8 | 74.5 | **2.21×** | 2.37, 2.59, 1.93 |
| Prose: sailing | 30.9 | 34.0 | 1.10× | 0.53 ¹, 1.11, 1.15 |
| Prose: clock | 32.8 | 40.0 | 1.22× | 1.15, 1.22, 1.17 |
| Prose: watchmaker | 33.7 | 34.6 | 1.03× | 0.96, 1.01, 1.10 |
| Spanish: photosynthesis | 31.6 | 36.4 | 1.15× | 1.08, 1.21, 1.11 |

¹ Not a fair pair: the GPU limit was down to 366 MHz when the DSpark run started, and its plain partner started at 1,000 MHz (sailing) or 500 MHz (LRU). Kept in the medians.

One pair each: needle in a long prompt 27.3 → 34.6 (1.27×, `ORION-9472` found by both), two-turn prose then code 26.2 → 38.6 (1.47×), code at temperature 0.7 30.8 → 34.8 (1.13×), prose at temperature 0.7 25.9 → 24.9 (**0.96×**).

**Against the goals:**
- **At least 1.5× on code, maths and document text:** met for maths and quoting, **missed for code** (1.15–1.41×).
- **Prose never slower than plain:** **missed, narrowly.** All three prose medians are faster, but the watchmaker prompt was 4% slower in the one pair run at the full 1,000 MHz, and so was the single prose pair at temperature 0.7.

**Conditions:** the phone was hot and charging (12–18% battery, skin sensor at 42 °C for most of the run) and did not rest between runs. The GPU limit moved between 366 and 1,000 MHz, so absolute speeds are lower than in section O. Cool, at 1,000 MHz, the first code pair ran 43.4 → 67.9 tok/s.

**T2. Ten minutes without a break**, no fan, alternating the merge-lists code prompt and the watchmaker prose prompt, DSpark first and plain right after:

| Prompt | Plain | DSpark | Ratio |
| :--- | :---: | :---: | :---: |
| Code, median | 28.1 (23 runs) | 45.1 (25 runs) | 1.60× |
| Prose, median | 27.7 (22 runs) | 31.6 (24 runs) | 1.14× |

The plain block ran second, at a lower median GPU limit (578 MHz against 629–655), so these ratios flatter DSpark a little.

**T3. Cost per pass and memory**
- Verify pass, cool phone, 1–8 rows: 24.1, 27.2, 32.5, 33.7, 47.4, 45.4, 46.2, 45.3 ms (medians from the first phone visit, 2026-12-21).
- Draft at 1,000 MHz: 16.4 ms for 3 tokens (100 rounds), 21.0 ms for 7 (14 rounds).
- A plain step while drafting is paused costs no more than with speculation off (22.6 against 23.1 ms at 1,000 MHz).
- Peak RSS 1,187 MiB plain, 1,531 MiB with DSpark (+344 MiB). The drafter is a 655 MB download.

**T4. Correctness:** text is byte-identical in all 37 plain/DSpark pairs, including the sampled and two-turn ones, and in every run of the ten-minute blocks. `lane` matches plain decoding on all 408 rows checked at 1–16 rows, both full logits and greedy picks. All 171 runs exited cleanly, with no crash or GPU fault in logcat.

**T5. Why code misses.** The drafter gets about 3.4 tokens per round on our code prompts, against 5.0 on maths and 7.0 on quoting. PyTorch with the official BF16 target and drafter gives 3.5 on the same code prompts, so the limit is the drafter, not the engine or the 4-bit weights.

**After this run** one policy bug was fixed: a single inflated timing could switch off copying from the prompt (n-gram) for good. It showed up in a CPU test, not on the phone. In simulation with the phone's timings the fix moves the average speedups by at most 0.01×. It has not been measured on the phone again.

Raw logs: `.local/missions/lfm3-dflash2/phone/raw-final/`; `phone/analyze.py` rebuilds the tables.

### U. MiniCPM5-15B on all three backends: calibrated 2/3-bit pack + bounded GPU expert cache (`feature/wave2b-minicpm15b`, `1bf3904`–`5dc9a82`, 2026-12-22 and 2026-12-23, RTX 3090 + S24 Ultra)

What changed:
- **New pack** `MiniCPM5-15B-A2.5B-q2_m.aegon` (5,988,304,000 B), made from the official BF16 weights: attention, shared experts and `lm_head` `Q4_G32` with GPTQ (Hadamard-64 except `lm_head`); routed experts GPTQ + Hadamard-64, 2,721 `Q3_G32` and 1,599 `Q2_G64`, 4 KiB-aligned. Every MoE layer gets the same number of 3-bit experts (`--moe-mixed-per-layer`, 100 or 101 of 160).
- **Vulkan streams experts** through a bounded cache with two slot sizes, `O_DIRECT` straight into GPU memory, prefetch and the RAM tier. Before, it pinned all 6.5 GB and was refused on this phone (O2, O4). Hexagon uses the same pack with two slot sizes.
- **12 of the 16 trained experts per token by default** (`2549a79`; `AEGON_MOE_TOP_K` or `aegon_engine_set_moe_top_k` changes it): less to read and compute, for a small quality cost (U1).
- **Hexagon long prompts are repeatable** (`5dc9a82`, U4).

**U1. Quality on the PC** (Vulkan, KL against BF16, 82-prompt suite):

| Pack | Size | KL raw | KL chat | KL assistant | Suite |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`q2_m`, 12 experts (default)** | **5.58 GiB** | 0.146 | 0.132 | 0.106 | **82/82** |
| `q2_m`, all 16 experts | 5.58 GiB | **0.118** | **0.085** | **0.072** | 81/82 |
| old `q4` | 7.9 GiB | 0.315 | 0.276 | 0.208 | 80/82 |
| old `q3_m` | 7.0 GB | 0.382 | 0.375 | 0.243 | — |

The 3-bit share per layer matters: ranking all experts by raw error (`--moe-mixed` alone) starves layers 1–9. In simulation at the same 5.99 GB it gives KL 0.340 raw / 0.098 chat, against 0.098 / 0.078 with equal shares.

**U2. Speed on the S24 Ultra, 12, 16 and 10 experts** (2026-12-23, build `2549a79`, `--temp 0`, `--max-ctx 2048`, 127 decoded tokens, median of 3 with min–max, order rotated each round). The short prompt has 29 tokens. The long one is 543 tokens of text followed by a writing task.

| Backend | Experts | Short prompt: decode | Long prompt: decode | Long prompt: prefill |
| :--- | :---: | :---: | :---: | :---: |
| Vulkan | **12** | 15.61 (15.48–15.95) | **15.31** (15.20–15.46) | **23.8** |
| Vulkan | 16 | 14.11 (13.51–15.01) | 14.13 (13.85–14.18) | 20.0 |
| Vulkan | 10 | 16.21 (15.94–16.37) | 16.28 (15.91–16.76) | 27.5 |
| Hexagon | **12** | 16.96 (16.89–17.04) | 13.12 (12.63–13.30) | 15.8 |
| Hexagon | 16 | 13.52 (13.34–13.90) | 9.75 (9.40–9.92) | 12.2 |
| Hexagon | 10 | 17.55 (17.51–17.80) | 14.72 (14.36–15.18) | 17.9 |
| Hybrid | **12** | **17.08** (16.04–17.26) | 11.45 (11.03–11.54) | 19.2 |
| Hybrid | 16 | 13.40 (13.36–13.45) | 8.43 (8.23–8.61) | 16.2 |
| Hybrid | 10 | 18.08 (17.42–18.15) | 12.60 (12.58–12.72) | 21.6 |

These conditions are close to the best case, not everyday use: the phone had been restarted, `am kill-all` closed cached background apps before every run, 5.8–6.6 GiB of RAM was free; 28–49% battery, mostly unplugged, 34–38 °C. Peak RSS was 4.0–4.2 GB on Vulkan, 2.4–2.6 GB on Hexagon, and 2.5 GB (short) or 4.2 GB (long) on Hybrid. Hexagon's figures here come from the build before the U4 fix, which changes prefill only.

12 instead of 16 experts gives 8–11% more decode speed on Vulkan and 25–36% on Hexagon and Hybrid. 10 adds another 3–12%, but on the PC it refused one test prompt, so the default stays at 12. A 1,288-token prompt decoded at 5.9–8.3 tok/s on all three.

**U3. Less free RAM, less speed.** The final build (`5dc9a82`) was measured the same day without a restart, with 4.7–5.3 GiB free after `am kill-all` (9–17% battery, 34–38 °C; unplugged for the long prompt, charging for the short one):

| Backend, experts | Short prompt: decode | Long prompt: decode | Long prompt: prefill |
| :--- | :---: | :---: | :---: |
| Hexagon, 12 | 12.68 (11.97–13.29) | 9.07 (8.07–9.30) | 14.9 |
| Hexagon, 16 | 9.74 (9.11–10.18) | 6.40 (6.19–7.74) | 12.1 |
| Hexagon, 10 | 14.82 (14.28–16.29) | 10.61 (10.58–11.03) | 16.5 |
| Hybrid, 12 | 12.69 (12.17–12.80) | — | — |

About 25–35% slower decode than U2. The expert cache had the same size, but the RAM tier peaked at 0–384 MiB instead of 1,408–1,920 MiB, so a short-prompt run at 12 experts read 75–88 MiB per token from flash instead of 31–33. The DSP compute time in the profile stayed close (0.96–1.30 ms against 0.93–1.17 ms per step, out of 60–110 ms per token), so nearly all of the extra time is waiting for data. Vulkan was not repeated.

The first run (2026-12-22, all 16 experts, 3.7–4.6 GiB free, 16–62% battery, 36–41 °C, other apps running) gave 5.12 (4.17–6.54) tok/s on Vulkan, 5.25 (4.52–5.67) on Hexagon and 5.68 (5.26–5.96) on Hybrid for the short prompt. The cache then held 450–1,189 of the 4,320 experts. More free RAM probably explains most of the gain since then.

**U4. Repeatable Hexagon long prompts** (`5dc9a82`). With 10 or more experts per token, a DSP work buffer was too small for a 32-token batch, so expert outputs were added in cache order. That changed rounding by about 6e-8, and the text of long prompts sometimes differed between identical runs. With the buffer grown by 1.75 MiB, all 3 rounds give identical text and logits hashes at 12, 16 and 10 experts, on short and long prompts. Qwen4-35B (8 experts) always fitted.

**U5. Correctness.** On each backend, 4 of 4 prompts give byte-identical text with `AEGON_SPECULATIVE=1` and `=0`, and `ORION-9472` is found in the 1,288-token prompt. Three of the four texts are byte-identical to the PC; the fourth splits after 62–138 characters. All 81 + 30 runs of 2026-12-23 finished without Vulkan or DSP errors (7 attempts cut off by `adbd` restarts were repeated).

**U6. Memory safety.** Below about 3.3 GiB free, Vulkan and Hybrid refuse to load, with a clear message and nothing allocated. Hexagon still loads at about 2.7 GiB with its smallest cache (32 experts). Android never killed `aegon-cli`, but it does close cached background apps while the model runs.

Raw logs: `.local/missions/wave2b-minicpm15b/scratch/phone/`, `phone2/` and `phone3/`.

### V. Open-source HMX prefill for Gemma 4 E2B (`feature/hexagon-hmx`, `c1ed2a8`, 2026-12-23, S24 Ultra)

What changed: Gemma 4 prefill on the NPU now uses HMX, the Hexagon matrix unit, for the Q4 matmuls in every layer and for attention. It is built with upstream LLVM only, with no vendor SDK. Prefill runs in chunks of 128 tokens (HVX: 32). Decode and speculative verify still run on HVX. If HMX is missing or fails, the work is redone on HVX. `AEGON_HEXAGON_HMX=0` turns it off.

**V1. Speed, cool phone** (official QAT Q4 pack `ec927488`, greedy, 64 new tokens, no drafter, one run each, prefill tok/s):

| Prompt tokens | Vulkan | HVX | HMX | HMX / Vulkan | HMX / HVX | HMX prefill time |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 242 | 496 | 265 | **1,145** | 2.3× | 4.3× | 0.21 s |
| 727 | 507 | 239 | **1,270** | 2.5× | 5.3× | 0.57 s |
| 1,861 | 421 | 207 | **1,244** | 3.0× | 6.0× | 1.50 s |
| 4,236 | 495 | — ¹ | **1,173** | 2.4× | — | 3.61 s |
| 7,637 | 318 | — ¹ | **1,143** | 3.6× | — ² | 6.68 s |
| 15,276 ³ | — | 86 | **965** | — | 11.2× | 15.8 s |

¹ Not measured: the adb connection dropped, and on the retry the memory guard refused to load the model because the phone was in use.
² On the older text-only pack, the same HVX kernels gave 127 tok/s at this length.
³ Separate run on a warmer phone (36.8–38.1 °C), 48 new tokens.

Decode on the NPU is unchanged: 27.5, 26.6, 24.1, 21.0 and 17.8 tok/s from 242 to 7,637 tokens (HVX prefill: 28.3, 26.4, 24.9 at the first three). Vulkan: 24.2, 25.6, 19.9, 23.2, 23.2.

**Conditions:** unplugged, 29–31% battery, battery sensor 29.6–32.0 °C, thermal status 0 at the start. Order: Vulkan then HMX at each length, HVX last. Vulkan is below its best earlier figure (658 tok/s, section L); against that figure HMX is 1.7–1.9× faster.

**V2. Hot phone** (41.3–42.1 °C, in a pocket, unplugged): HMX prefill was 1,164, 1,175, 1,194, 1,149 and 1,101 tok/s at the same five lengths, so it lost at most 8%. With the QAT drafter, decode was 34.2, 32.4 and 19.8 tok/s at 727, 1,861 and 7,637 tokens. Vulkan was slowed heavily by heat (113–222 tok/s) and is not used for comparison.

**V3. Where the time goes at 7,637 tokens** (old pack, DSP ms, 60 chunks × 35 layers):

| Step | HVX | HMX |
| :--- | :---: | :---: |
| Attention | 35,047 | 1,530 |
| Gate, up and GEGLU | 9,920 | 1,911 |
| Down | 4,729 | 681 |
| QKV | 2,884 | 516 |
| O | 2,490 | 387 |
| Per-layer embeddings | 1,804 | 349 |
| **Total** | **56,935** | **5,388** |

The matmul kernel alone (B=128) is 7.2–10.5× faster than the best HVX kernel on the five shapes tested, with a smaller error against exact arithmetic (relative RMS 3.5e-4 to 1.2e-3, HVX 2.5e-3 to 9.8e-3).

**V4. Memory:** peak RSS 1,310–1,317 MiB with HMX, 1,300–1,307 MiB with HVX, 2,642 MiB on Vulkan. With the drafter, 1,427 MiB.

**V5. Correctness**
- `ORION-9472` was recalled in every run up to 15,276 tokens. The 16K text is identical to HVX.
- Speculative decoding with the drafter gives the same text as without it at 242, 727 and 1,861 tokens.
- Ten sessions in a row gave the same text and left no process behind. No DSP crash and no fallback to HVX in any run.
- 139 real MurBench prompts (115 lookup plans, 24 answers): HMX text equals Vulkan on a PC on 124. The other 15 differ in wording, JSON formatting or an optional field; none is unusable. On the 11 prompts also run on HVX, HMX matched Vulkan 9 times and HVX 7 times. This compares texts; it is not a scored MurBench run.

**V6. Newer compiler:** HMX needs an LLVM newer than release 23.1.8. The new one makes HVX-only prefill about 2% slower on the DSP (1,861 tokens, two runs each), with identical text.

Power was not measured. Raw logs: `.local/missions/hexagon-hmx/phone/`.

### W. Nemotron-Dory2.0-4B, a model that loops over its middle layers (`feature/nemotron-dory2-4b`, `e020dd2`, 2026-12-24, S24 Ultra)

The model has 52 layers: 14 input, 24 that run 1 to 4 times per token (2 by default) and 14 output. More loops cost speed and state memory; the weights stay the same size.

**W1. Speed on the phone** (calibrated Q4 pack `956dd20a`, 2.28 GB, `--temp 0`, context 1,024, 740-token prompt, up to 128 new tokens, a separate attention cache per loop, `am kill-all` before every run, unplugged, 67% to 59% battery). Two runs each: first at 30.9–34.4 °C, second at 34.9–37.7 °C.

| Loops | Vulkan prefill (tok/s) | Vulkan decode (tok/s) | Hexagon prefill (tok/s) | Hexagon decode (tok/s) |
| :---: | :---: | :---: | :---: | :---: |
| 1 | `125.6` / `103.5` | `23.0` / `21.4` | `42.7` / `43.0` | `18.6` / `19.8` |
| 2 (default) | `98.0` / `73.2` | `16.6` / `15.5` | `29.4` / `29.5` | `13.1` / `14.0` |
| 3 | `64.9` / `53.0` | `12.8` / `11.1` | `22.2` / `22.3` | `10.2` / `10.7` |
| 4 | `46.0` / `42.3` | `9.6` / `8.9` | `18.0` / `18.0` | `8.3` / `8.7` |

Peak RSS was `1,978–2,005 MiB` on Hexagon and `2,352–2,383 MiB` on Vulkan. The GPU was faster at both jobs but lost speed as the phone warmed up; the NPU did not. Dory2 does not use HMX.

**W2. Same answers.** A two-turn chat gave the same text as Vulkan on a PC in all 8 cases (both backends, 1 to 4 loops). The 128-token summaries matched the PC in 3 of 8 cases; the others diverge in wording and read normally. Repeated runs gave identical text on both backends.

**W3. Memory.** Hexagon pins 2.0 GB at 2 loops and the memory guard keeps 1.5 GB free, so loading needs about 3.5 GB available. With ordinary apps open the phone had 3.1 GB and the model was refused cleanly. `am kill-all` raised that to 4.0 GB and more.

**W4. RTX 3090** (Vulkan, uncalibrated Q4 pack, medians of 3): decode `204` / `145` / `109` / `90` tok/s at 1 / 2 / 3 / 4 loops; 512-token prefill `1,678` / `1,157` / `872` / `702` tok/s.

**W5. Calibration** (`scripts/calibrate-q4.py --damp 0.05`, 40 documents not used for calibration, 15,297 predictions, 2 loops, packed weights run in PyTorch): KL to the original weights `0.171` → `0.060`, same top token `84.5%` → `90.4%`. All 40 documents improved at every loop count.

Not measured: battery use, contexts above 1,024 tokens, quality scores on the phone, and the Android app. The reference used for parity was written from NVIDIA's published model code and has not been checked against a second implementation. Raw logs: `.local/missions/nemotron-dory2-4b/scratch/phone/`.

### X. Open-source HMX prefill across all dense models and Nemotron-Dory2.0-4B (`feature/hmx-all-models`, `e1e06b8`, `835a4d1` & `7008034`, 2026-12-24, S24 Ultra)

What changed: extended the zero-SDK Hexagon v75 HMX prefill path (`B=128` chunks, upstream LLVM only) from Gemma 4 E2B (section V) to all remaining dense `qwen35`/GQA/hybrid models (`Qwen3.5-2B`, `Qwen3.5-4B`, `LFM3-1.7B`, `MiniCPM5-2B`, `Granite 4.2 3B`, `Gemma 4 E4B`) and `Nemotron-Dory2.0-4B` (`K=1..4` loops), adding fused SwiGLU / ReLU² MLP in VTCM, `Q3_G32` weight expansion, sliding-window KV ring slack for `LFM3-1.7B`, (`835a4d1`) 0-bit-exact DeltaNet VTCM state residency + fused single-pass recurrence and register-resident ShortConv, and (`7008034`) 0-bit-exact Dory2 GDP conv/recurrence speedups. Decode stays on HVX; `AEGON_HEXAGON_HMX=0` disables HMX.

**Method & conditions:** `aegon-cli <pack> <prompt> --backend hexagon --max-tokens 64 --max-ctx 2048 --temp 0 --stats` (`--loops K` for Dory2), with `AEGON_SPECULATIVE=0 AEGON_PROFILE=1` and `AEGON_HEXAGON_HMX=1` (HMX) or `0` (HVX short-prompt pair), one run each.
- Run 1 (`e1e06b8`, `results-20261224-153931`): initial `dory2` `K=1..4` + `K=2` HVX short pair — unplugged, `19% → 13%` battery, `32.0–34.7 °C`, `Thermal Status: 0`.
- Run 2 (`e1e06b8`, `results-20261224-155545`): `Gemma 4 E4B`, `MiniCPM5-2B`, `Granite 4.2 3B`, plus HVX short pairs — AC power, `16% → 32%` battery, `34.6–35.9 °C`, `Thermal Status: 0`.
- Rerun (`835a4d1`, `results-20261224-170450`): `Qwen3.5-2B`, `Qwen3.5-4B`, `LFM3-1.7B` (with DeltaNet/ShortConv speedup + `dn_sc` sub-timers) — unplugged, `51% → 48%` battery, `31.9–35.3 °C`, `Thermal Status: 0`.
- Rerun (`7008034`, `results-20261224-180532`): final `dory2` `K=1..4` (after GDP conv/recurrence optimization, `long` then `short`) — unplugged, `29% → 27%` battery, `38.3–39.4 °C`, `Thermal Status: 1` at start.

**X1. Speed on the S24 Ultra (Q4 packs, prefill & decode tok/s)**

| Model (pack) | Commit | Prompt tok (short / long) | HMX prefill short / long | HVX short pair | Baseline HVX / Vulkan (section) | HMX long / HVX base | HMX long / Vk base | HMX decode short / long | Peak RSS (MiB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `LFM3-1.7B` (`LFM3-1.7B-q4.aegon`, 0.98 GB) | `835a4d1` | `164` / `1,156` | `615.7` / **`741.3`** ¹ | `119.6` | `109` / `373` (O, `q4`) | **6.80×** | **1.99×** | `39.7` / `39.7` | `1,002` |
| `Qwen3.5-2B` (`Qwen3.5-2B-q4.aegon`, 1.73 GB) | `835a4d1` | `174` / `1,136` | `536.5` / **`613.5`** ¹ | `154.4` | `116.1` (M, `q3_m`) / `239.5` (B, `q4`) ³ | **5.28×** | **2.56×** | `36.0` / `34.8` | `1,079` |
| `MiniCPM5-2B` (`MiniCPM5-2B-q4.aegon`, 1.42 GB) | `e1e06b8` | `165` / `1,101` | `443.2` / **`451.9`** | `105.9` | `85` / `249` (O, `q4`) | **5.32×** | **1.81×** | `30.3` / `25.9` | `1,263–1,269` |
| `Gemma 4 E4B` (`gemma-4-E4B-it-q4.aegon`, 4.55 GB) | `e1e06b8` | `171` / `1,159` | `336.8` / **`419.1`** | `86.4` | `67.8` (M, `q3_m`) / `216.3` (C, `q4`) ³ | **6.18×** | **1.94×** | `14.3` / `13.5` | `1,916–2,143` |
| `Nemotron-Dory2.0-4B` `K=1` (`2.28 GB`) ² | `7008034` | `175` / `1,159` | `270.9` / **`301.9`** | — | `42.7–43.0` / `125.6` (W1, `q4`) | **7.02×** | **2.40×** | `19.0` / `17.8` | `1,551–1,981` |
| `Granite 4.2 3B` (`granite-4.2-3b-q4.aegon`, 2.06 GB) | `e1e06b8` | `172` / `1,158` | `282.6` / **`279.0`** | `67.1` | `51` / `146` (O, `q4`) | **5.47×** | **1.91×** | `19.6` / `17.2` | `1,850–1,866` |
| `Qwen3.5-4B` (`Qwen3.5-4B-q4.aegon`, 3.06 GB) | `835a4d1` | `174` / `1,136` | `199.8` / **`226.6`** ¹ | `57.8` | `45.1` (M, `q3_m`) / `99.1` (D, GGUF Q4) ³ | **5.02×** | **2.29×** | `16.6` / `15.5` | `2,100–2,315` |
| `Nemotron-Dory2.0-4B` `K=2` (default) ² | `7008034` | `175` / `1,159` | `192.1` / **`208.4`** | `41.1` | `29.4–29.5` / `98.0` (W1, `q4`) | **7.06×** | **2.13×** | `13.4` / `12.4` | `1,857–1,981` |
| `Nemotron-Dory2.0-4B` `K=3` ² | `7008034` | `175` / `1,159` | `148.1` / **`161.5`** | — | `22.2–22.3` / `64.9` (W1, `q4`) | **7.24×** | **2.49×** | `10.1` / `9.8` | `1,891–1,995` |
| `Nemotron-Dory2.0-4B` `K=4` ² | `7008034` | `175` / `1,159` | `116.4` / **`132.7`** | — | `18.0` / `46.0` (W1, `q4`) | **7.37×** | **2.89×** | `8.4` / `8.0` | `1,846–1,993` |

¹ Before the `835a4d1` DeltaNet/ShortConv pass (`e1e06b8`): `LFM3-1.7B` `590.4` / `700.2` (+5.9% long), `Qwen3.5-2B` `446.0` / `513.6` (+19.4% long), `Qwen3.5-4B` `172.2` / `201.3` (+12.6% long), with byte-identical output on all 6 short and long runs.
² Before the `7008034` GDP pass (`e1e06b8` Run 1 on `Nemotron-Dory2.0-4B-q4.aegon`): `K=1..4` short `195.5` / `130.7` / `104.0` / `83.8` and long `205.7` / `146.5` / `110.6` / `88.9` tok/s (`7008034` is `+38.6%` to `+49.3%` faster even at `38.3–39.4 °C`, and 8/8 byte-identical to Run 1). Sec. W1 baselines used a 740-token prompt at `--max-ctx 1024`.
³ Section M HVX baselines (`Qwen3.5-2B`, `Gemma 4 E4B`, `Qwen3.5-4B`) used `q3_m` packs at 607 prompt tokens (earlier `q4` HVX rows in sections B/C/D predate UDMA and striped kernels), and the section D Vulkan baseline for `Qwen3.5-4B` used GGUF Q4; same-pack `q4` HVX comparisons on the same build are in the `HVX short pair` column (`3.47×`, `3.90×`, `3.46×`).

Every measured model (7/7 models, all 4 Dory2 loop counts) beats both Hexagon HVX (`5.02×–7.37×` vs prior HVX baselines; `3.46×–5.15×` on same-prompt short pairs) and Adreno 750 Vulkan (`1.81×–2.89×`) on long prefill, with decode unchanged from HVX (`±0.4` tok/s on short pairs) and peak RSS unchanged from HVX.

**X2. Where the time goes on long prompts (`AEGON_PROFILE=1`, `B=128`, DSP ms)**

| Model (commit) | `n` (chunks) | Wall / DSP (ms) | Breakdown (ms, % of DSP) | `hmx: ran / fb` |
| :--- | :---: | :---: | :--- | :---: |
| `Qwen3.5-2B` (`835a4d1`) | `1,136` (9) | `1,830.3` / `1,736.8` | `dn_sc=856.7` (49.3%: `proj=193.7`, `ab=116.1`, `conv=140.4`, `rec=406.4`), `attn=151.4` (8.7%), `mlp=726.2` (41.8%) | `1,350 / 0` |
| `Qwen3.5-4B` (`835a4d1`) | `1,136` (9) | `4,960.9` / `4,759.8` | `dn_sc=2,529.8` (53.1%: `proj=504.4`, `ab=532.3`, `conv=409.1`, `rec=1,084.0`), `attn=437.1` (9.2%), `mlp=1,787.8` (37.6%) | `1,800 / 0` |
| `LFM3-1.7B` (`835a4d1`) | `1,156` (10) | `1,513.1` / `1,389.8` | `dn_sc=157.4` (11.3%: `proj=116.5`, `conv=41.0`), `attn=283.8` (20.4%, `sm=69.0`), `mlp=945.8` (68.1%) | `1,278 / 0` |
| `Gemma 4 E4B` (`e1e06b8`) | `1,159` (10) | `2,484.5` / `2,340.6` | `qkv=215.8`, `attn=185.4` (`sm=77.2`), `o=154.2`, `gate_up=1,118.0`, `geglu=40.3`, `down=480.6`, `ple=140.9` | `1,953 / 0` |
| `MiniCPM5-2B` (`e1e06b8`) | `1,101` (9) | `2,229.6` / `2,025.0` | `attn=740.4` (36.6%, `sm=313.8`), `mlp=1,279.8` (63.2%) | `2,646 / 0` |
| `Granite 4.2 3B` (`e1e06b8`) | `1,158` (10) | `3,951.6` / `3,713.1` | `attn=1,659.4` (44.7%, `sm=786.8`), `mlp=2,047.6` (55.1%) | `2,520 / 0` |
| `Dory2` `K=1` (`7008034`) | `1,159` (10) | `3,831.2` / `3,600.3` | `gdp=1,828.1` (50.8%: `mat=628.8`, `conv=259.4`, `recur=939.9` [`p=270.4`, `c=588.9`, `n=77.7`]), `attn=291.3`, `mlp=1,085.0`, `cond=342.6` | `1,737 / 0` |
| `Dory2` `K=2` (`7008034`) | `1,159` (10) | `5,561.0` / `5,268.5` | `gdp=2,693.0` (51.1%: `mat=930.9`, `conv=383.4`, `recur=1,378.8` [`p=397.2`, `c=862.1`, `n=115.0`]), `attn=431.8`, `mlp=1,540.7`, `cond=547.9` | `2,664 / 0` |
| `Dory2` `K=3` (`7008034`) | `1,159` (10) | `7,175.5` / `6,983.8` | `gdp=3,586.3` (51.4%: `mat=1,231.7`, `conv=507.7`, `recur=1,846.9` [`p=526.2`, `c=1,163.6`, `n=151.9`]), `attn=580.2`, `mlp=2,022.0`, `cond=740.2` | `3,591 / 0` |
| `Dory2` `K=4` (`7008034`) | `1,159` (10) | `8,730.9` / `8,656.2` | `gdp=4,442.2` (51.3%: `mat=1,531.8`, `conv=631.9`, `recur=2,278.4` [`p=654.3`, `c=1,428.5`, `n=189.1`]), `attn=721.4`, `mlp=2,483.9`, `cond=953.6` | `4,518 / 0` |

`835a4d1` cut `dn_sc` by `27.4%` on `Qwen3.5-2B` (`1,180.5 → 856.7 ms`), `20.8%` on `Qwen3.5-4B` (`3,195.5 → 2,529.8 ms`), and `35.4%` on `LFM3-1.7B` (`243.7 → 157.4 ms`). `7008034` cut Dory2 `gdp.conv` by `3.00×–3.42×` (e.g. `K=2`: `1,150.5 → 383.4 ms`) and `gdp.recur` by `2.22×–2.34×` (`K=2`: `3,070.3 → 1,378.8 ms`) vs `e1e06b8`.

**X3. Correctness & stability**
- **Fallbacks & crashes:** `hmx fallback=0` and zero `aegon-cli` DSP crashes across all runs.
- **Needle recall:** `10 / 10` long prompts recall `ORION-9472` (`LFM3-1.7B` recalls it inside `<think>` before the 64-token cap).
- **Rerun parity:** all `8 / 8` `7008034` Dory2 runs and all `6 / 6` `835a4d1` Qwen3.5 / LFM3 runs are **byte-identical** to `e1e06b8`.
- **HMX vs HVX short-prompt text parity:** `Qwen3.5-2B` (`a77e19a7`) and `Nemotron-Dory2.0-4B` `K=2` (`d549a249`) are **byte-identical** to HVX. `MiniCPM5-2B` differs by one word (`preserve` vs `maintain`). `Qwen3.5-4B`, `LFM3-1.7B`, `Gemma 4 E4B`, and `Granite 4.2 3B` show minor phrasing differences due to FP16 HMX vs INT8 HVX rounding, with coherent, factually matching answers.

Not measured in this pass: `q3_m` packs on the phone, hot-phone runs, and `Granite 4.2 8B`. Raw logs: `.local/missions/hmx-all-models/phone/results-20261224-153931/`, `results-20261224-155545/`, `results-20261224-170450/`, and `results-20261224-180532/`.

**X4. Q4 + MTP drafter on Hexagon HMX** (`7008034`, 2026-12-24, S24 Ultra, `--backend hexagon --temp 0 --max-ctx 2048 --draft-model`, unplugged `25% → 23%` battery, `36.6–37.9 °C`). Prose: 95 decoded tokens, 1 plain (`AEGON_SPECULATIVE=0`) + 3 drafted runs (median, min–max); all 9/9 drafted outputs **byte-identical** to plain. Long HMX prompt: ~1.1K tokens (`ORION-9472` needle recalled 3/3, `hmx fallback=0`), 63 decoded tokens.

| Model (Q4 pack + published HF drafter) | Prose plain → drafted (tok/s) | Speedup | Long HMX prefill (tok/s) | Long drafted decode (tok/s) | Mean tok/step (prose / long) | Peak RSS plain → drafted (MiB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen3.5-2B` (`Qwen3.5-2B-q4.aegon`, `116M` MTP) | `37.6` → **`42.4`** (`42.4–42.9`) | **1.13×** | `548.0` (`1,350/0`) | **`48.5`** | `1.73` / `2.17` | `1,078` → `1,092` |
| `Gemma 4 E2B` (`gemma-4-E2B-it-q4.aegon`, `158M` asst.) ¹ | `27.6` → **`41.0`** (`40.4–41.5`) | **1.48×** | `1,181.1` (`1,224/0`) | **`39.8`** | `1.53` / `2.42` | `1,299` → `1,428` |
| `Qwen3.5-4B` (`Qwen3.5-4B-q4.aegon`, `230M` MTP) | `16.6` → **`22.7`** (`22.6–22.9`) | **1.37×** | `222.8` (`1,800/0`) | **`22.0`** | `2.02` / `1.91` | `1,991` → `2,350` |
| `Gemma 4 E4B` (`gemma-4-E4B-it-q4.aegon`, `152M` asst.) | `14.8` → **`19.7`** (`19.4–20.3`) | **1.33×** | `408.2` (`1,953/0`) | **`23.4`** | `1.44–1.53` / `2.52` | `2,569` → `2,697` |

¹ Cool rerun on AC power (`51% → 52%`, `36.8–37.1 °C`, Thermal Status 0), replacing the hot-phone (`41.3–42.1 °C`) `34.2 tok/s` figure in section V2; 3/3 prose outputs byte-identical to plain, `ORION-9472` recalled on the 1,159-token HMX run. Raw logs: `.local/missions/q4-drafters/`.

### Y. DFlash and DFlash2 drafters on the NPU, the GPU and the CPU (`feature/dflash2`, `838d49f`, 2026-12-25, S24 Ultra)

What changed:
- **One runner for DFlash v1 and DFlash2** on Hexagon, Vulkan and CPU, tested with `LiquidAI/LFM3-1.7B-DFlash2`, `intel-ai/granite-4.2-3b-speculator.dflash` and `RadixArk/Qwen4-35B-A3B-Dflash2`.
- **Drafted text on the NPU now matches plain decoding** (`42163ee`). Before, attaching a drafter changed the prefill block sizes, HMX rounded differently, and LFM3 and Granite could write different text.
- **Faster LFM3 draft round on the NPU** (`82a6acd`): about 38 ms with the changes switched off, 22 ms with them on.

**Which drafter to use on this phone:**

| Model | Backend | Advice |
| :--- | :--- | :--- |
| Granite 4.2 3B | Hexagon | Use it: faster on all four texts, also against n-gram drafting alone |
| LFM3-1.7B | Vulkan | Clear gain on maths only; about the same as n-gram drafting alone on the other texts |
| LFM3-1.7B | Hexagon | Not recommended: n-gram drafting alone is faster on prose and grounded text |
| Qwen4-35B-A3B | Hexagon | Not recommended: expected slower than plain on prose, code and maths (Y4) |

**Y1. Speed on the NPU** (greedy, 256 new tokens, decode tok/s through the C API). Plain and drafted are medians of 3 runs in alternating order. "N-gram only" is speculative decoding without a drafter model: median of 3 for LFM3, one run at the end for Granite. The drafted runs use n-gram drafts as well.

| Model | Text | Plain | N-gram only | Drafter + n-gram | Against plain | Against n-gram only |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Granite 4.2 3B | Prose | 19.5 | 19.9 | **24.3** | **1.24×** | 1.22× |
| Granite 4.2 3B | Code | 18.7 | 19.1 | **28.8** | **1.54×** | 1.51× |
| Granite 4.2 3B | Maths | 18.6 | 20.3 | **27.6** | **1.48×** | 1.36× |
| Granite 4.2 3B | Grounded | 19.2 | 38.7 | **41.1** | **2.14×** | 1.06× |
| LFM3-1.7B | Prose | 35.8 | **38.9** | 34.8 | 0.97× | 0.89× |
| LFM3-1.7B | Code | 38.6 | 50.0 | **53.1** | 1.38× | 1.06× |
| LFM3-1.7B | Maths | 39.5 | 41.7 | **45.5** | 1.15× | 1.09× |
| LFM3-1.7B | Grounded | 39.6 | **66.8** | 59.3 | 1.50× | 0.89× |

- Tokens per drafter round (accepted drafts plus one; prose / code / maths / grounded): Granite 1.73 / 2.52 / 2.41 / 3.68, LFM3 1.20 / 2.00 / 3.67 / 5.48. On LFM3 prose and code the policy paused the drafter after 4–6 rounds.
- Why LFM3 gains little: one draft round costs 21–29 ms and a plain token about 25 ms. The drafter always computes a full block of 16 tokens. Granite's drafter needs only 8–12 ms, against about 52 ms for a plain token.

**Y2. Speed on the GPU, LFM3-1.7B.** Medians of 2 runs in alternating order, n-gram only once. The GPU read 1,000 MHz before and after every run.

| Text | Plain | N-gram only | Drafter + n-gram | Against plain | Against n-gram only |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Prose | 39.4 | 38.0 | 41.0 | 1.04× | 1.08× |
| Code | 39.7 | 49.7 | 50.0 | 1.26× | 1.01× |
| Maths | 38.3 | 41.7 | **59.2** | **1.54×** | **1.42×** |
| Grounded | 40.5 | 73.5 | 76.0 | 1.88× | 1.03× |

**Y3. LFM3 draft round on the NPU, by switch** (one run per setting, one after the other; wall ms per round on prose / code):

| Setting | Draft round |
| :--- | :---: |
| All off | 38.3 / 38.2 |
| `AEGON_DFLASH_OPT1` (vector convolution) | 22.3 / 23.0 |
| `OPT1` + `OPT2` (fused draft operations, default) | 22.1 / 21.6 |
| `OPT1` + `OPT2` + `OPT3` (UDMA weight copies for HMX) | 25.9 / 24.5 |
| HVX only (`AEGON_DFLASH_HMX=0`) | 26.2 / 26.4 |

`OPT1` gives nearly all of the gain. `OPT3` was slower, so it stays off. Tokens per second in this sweep are not comparable between settings, because phone speed drifted and the policy chose different drafts.

**Y4. Qwen4-35B-A3B: drafting is not recommended on this phone.** Checking 2 tokens in one batch costs 2.1–2.2× a plain step on the NPU (`Q2_G64` pack, mean 307 ms against 144 ms, 0 wrong tokens in 2,048 rows). With the acceptance measured on the PC, drafting is expected to reach 0.67× on prose, 0.81–0.84× on code, 0.88–0.92× on maths and 1.02–1.06× on grounded text. This is an estimate: the drafter itself was not run on the phone.

**Y5. Memory and downloads.** Peak RSS on the NPU: LFM3 971 → 1,094 MiB (plain figure from an earlier build, `5ca3ff0`), Granite 1,859 (n-gram only) → 1,909 MiB. On the GPU: LFM3 1,185 (n-gram only) → 1,512 MiB. The drafter files are 646 MiB for LFM3 and 1,434 MiB for Granite.

**Y6. Correctness.** Every comparison made on the phone matched plain decoding, token by token:
- LFM3 and Granite on the NPU: 4 texts × 256 tokens, 3 prompt lengths chosen to hit the earlier fault, a follow-up turn, and every drafted run in Y1. LFM3 also after a session reset, and its n-gram-only runs.
- LFM3 on the GPU: every drafted run in Y2.
- `LFM3-1.7B-DSpark` on the NPU, which used the same prefill path: code (128 tokens) and the 3 prompt lengths.
- No fallback from HMX to HVX. The Granite and GPU n-gram-only runs and the switch sweep in Y3 had no plain run beside them, so their text was not compared.

Conditions: on battery (77% → 57%), background apps closed. The LFM3 NPU runs were the hottest: skin 40–46 °C, battery 36–41 °C, thermal status up to 3. The other speed runs stayed at thermal status 0–1. Raw logs: `.local/missions/dflash2/phone/main/run2/results/`; `phone/main/summarize.py` rebuilds the tables.

---

### Z. Faster non-expert work for `Qwen4-35B-A3B` on the NPU (`feature/moe-trunk-fusion`, `935759a`, 2026-12-25, S24 Ultra)

Before = `d5789ad`. Hexagon, `Qwen4-35B-A3B` `Q2_G64`, `--temp 0`, `AEGON_PROFILE=1`, on battery, 29.3–36.9 °C over the session, runs in alternating order. Logits hashes are identical before and after in every pair (replay `8195af03688f1825`, prose `9f234a9546f6b5fc`, needle `9185f7280113c4c3`, needle without drafting `cd30befa529c8a89`), the text is the same, and every needle run returns `ORION-9472`.

What changed:
- **Step link works again.** Since the NPU is released at the end of model load, the one long FastRPC call that serves decode steps failed to start (`method=27 0x4e`) and every step paid separate calls. It now starts while the NPU is released. This also affects MiniCPM5-15B, which was not measured here.
- **Fewer, fused NPU passes** for the non-expert layer work, with more weights streamed by User DMA: worker barriers per token 760 → 440.
- **Host work hidden behind the NPU**: next-layer expert prediction and cache write-back no longer run on the decode thread between NPU steps; 4 prefetch readers in decode, 2 during batched prefill and verify.

**Z1. Decode, tok/s**

| | Before | After |
| :--- | :---: | :---: |
| Prose, 127 tokens (3 runs) | `7.37`, `7.39`, `6.83` | **`8.50`, `8.92`, `8.72`** |
| 613-token needle, plain (drafting off) | `6.57` | **`9.13`** |
| 613-token needle, n-gram drafting (default) | `6.94` | `6.82` |

**Z2. Prefill, tok/s**: 613 tokens `11.22`, `10.83` before, `10.99`, `10.98` after; 35-token prompt `7.65`–`7.93` before, `7.43`–`7.97` after. Peak RSS `2.2`–`2.6 GB` on both builds.

**Z3. ms per token, experts already in memory** (`AEGON_MOE_REPLAY=1`): `89.4` → **`57.8`**. Of that, non-expert NPU work `38.2` → `29.9`, call overhead `14.4` → `1.4`.

**Z4. Where a real prose token goes after the change** (107.5 ms): waiting for experts from flash `34.5`, NPU calls `60.9` (non-expert `35.5`, experts `15.2`, output layer `5.9`, call overhead `4.3`), logits on the CPU `8.2`.

- **Not adopted: a page-cache RAM tier** for evicted experts (`AEGON_MOE_RAM_TIER_BACKEND=pagecache`, off by default). The kernel reclaimed about 60% of the experts it parked; 613-token needle prefill fell to `9.70` and drafted decode to `5.52` (separate session, 34–35 °C). This `Q2_G64` pack is not 4 KiB-aligned, so it reads experts through `mmap` and the file cache already acts as the RAM tier.
- **An intermediate build was slower on prefill and drafted decode** (613-token prefill `9.85`, drafted needle `5.27`): `madvise` at prefetch submit blocked the decode thread. Removed in the final build.
- MiniCPM5-15B-A2.5B was not on the phone and was not measured.

### AA. HMX prefill, 128-token expert batches and a shorter in-memory decode step for `Qwen4-35B-A3B` (`feature/qwen4-hmx-vtcm`, `54277f0` and `88be31f`, 2026-12-27, S24 Ultra)

Before = `v0.2.0` (`f030b55`). Hexagon, `Qwen4-35B-A3B` `Q2_G64`, `--temp 0`, `--max-ctx 2048`, `AEGON_PROFILE=1`, unplugged. Session 1: battery 40% to 20%, 34–39 °C, mirrored order. Session 2 (batch sizes): battery 13% down to 4%, 26–32 °C. No Aegon crash. `ORION-9472` was found in every normal needle run.

What changed:
- **HMX on the non-expert prefill layers** (`Q4_G32`), clean-room, with HVX as the fallback (`AEGON_HEXAGON_QWEN4_TRUNK_HMX=0`).
- **Expert batches of up to 128 prompt tokens** (`AEGON_HEXAGON_PREFILL_B`): each expert that is read serves more tokens.
- **Token pick on the DSP** (`AEGON_HEX_ARGMAX=0` turns it off), **embedding projection on the DSP with its lookups on a persistent worker** (`AEGON_HEX_PLE_DSP=0` turns the DSP part off), and the router and shared expert fused into one stage: worker barriers per token 480 to 440.

**AA1. Prefill of the 624-token needle prompt, tok/s, drafting off**

| Build | Batch | Session | Runs |
| :--- | :---: | :---: | :---: |
| `v0.2.0` | 32 | 1 | `11.19`, `11.72` |
| New, HMX off | 32 | 1 | `11.70`, `11.48` |
| New, HMX on | 32 | 1 | `13.16`–`13.84` (6 runs of `50f72d2`) |
| New, HMX on | 32 | 2 | `13.75`, `13.97` |
| New, HMX on | 64 | 2 | `17.32`, `13.54` |
| **New, HMX on (default)** | **128** | 2 | **`18.19`, `17.42`** |

The slower batch-64 run had fewer expert cache slots (2,103 against 2,655). Expert bytes loaded per prompt token: about 35 MiB at batch 32 with a full cache, 26–28 MiB at batch 128. The logits hash is the same for all three batch sizes.

**AA2. Where batch-32 prefill time goes on the DSP, ms per layer and 32-token batch, HMX off → on**: non-expert layers `20.0` → `10.4` (`qkv` `5.0` → `0.8`, `hc_up` `2.5` → `0.5`, `ssm_out` `1.4` → `0.35`, `attn_qkv` `1.3` → `0.2`, shared expert `1.3` → `0.3`), routed experts `19.7` → `19.6` (still HVX), DeltaNet recurrence `0.95`. With all experts already in memory: `19.39` → `25.66` tok/s.

**AA3. Decode**

| | `v0.2.0` | DSP token pick (`50f72d2`) | All changes (`54277f0`) |
| :--- | :---: | :---: | :---: |
| ms per token, experts in memory (`AEGON_MOE_REPLAY=1`, 1 run) | `56.9` | `54.6` | **`48.6`** |
| of that, NPU calls | `48.7` | `48.2` | `47.6` |
| Prose, 127 tokens, tok/s (2 runs) | `9.18`, `9.60` | `9.41`, `9.49` | `9.51`, `9.88` |
| Needle, drafting on, tok/s (1 run) | `6.60` | `6.53` | `6.44` |

The in-memory gain is CPU work removed; the NPU part barely moved. Real prose decode still waits for flash, and its gain is within run-to-run variation. The 40 fewer barriers were worth about 0.3 ms per token.

**AA4. Output compared with `v0.2.0`**
- With HMX, the DSP token pick and the DSP embedding projection off, logits hashes equal `v0.2.0` (prose `3042c751682e8388`, needle `20ad0e56f04ecbc3`).
- The DSP token pick and the stage fusion did not change any text.
- HMX and the DSP embedding projection each change some wording: both prompts diverge from `v0.2.0` partway through, with fluent text on both sides. Answer quality on real prompts was not measured.

**Not measured or not usable**
- From 8% battery on, the phone throttled (NPU call overhead up to 18 ms per step), so the speeds of the last five runs of session 2 are not reported: batch 128 without HMX, batch 128 with drafting, and the in-memory replays.
- How the in-memory gain splits between the lookup worker and the DSP projection.
- MiniCPM5-15B was not run; it keeps batches of 32.

### AB. FITQ 2.0 (`6.73 GB` & `5.73 GB`), Elastic RAM Tier, Engram `MADV_RANDOM`, and DSP `lm_head` + HVX Prefetch for `Qwen4-35B-A3B` (`feature/fitq2-hexagon`, `544d9b4` and `5008988`, 2026-12-28, RTX 3090 + S24 Ultra)

What changed:
- **FITQ 2.0 (`DType::Fitq = 9`) across Core, CPU, Vulkan, and clean-room Hexagon v75 HVX:** canonical offline HVX-interleaved 1D 4 KiB-aligned `"FITD"` `.aegon` experts (`fq0p5..fq6` + `plain8`, `rot_out <= 2048`), 8-bucket `MultiPoolExpertCache`, and 7 specialized zero-spill HVX kernels (`dsp/aegon_dsp/fitq_hvx.inc`). Worst-case Hexagon v75 stack chain `1,096 B` (`< 2,048 B`), `0` `<unknown>` ops.
- **Elastic RAM Tier (`145c7af`, merged from `feature/elastic-ram-tier`):** `RamTierMode::Auto` dynamically shrinks under memory pressure (`cap_shrinks`) and grows `effective_max_bytes` back up (`cap_grows`) as `MemAvailable` recovers without reloading the model.
- **Qwen4 Engram `MADV_RANDOM` + packer-only `--engram-dtype q4|bf16` (`516f742`):** advises `MADV_RANDOM` on `per_layer_token_embd.weight` across Hexagon/Vulkan/CPU loaders (stopping 128 KiB sequential UFS readahead); `--engram-dtype bf16` streams exact BF16 PLE shards in `aegon-pack` and `fitq_pack` (default `q4`).
- **Hadamard `t3hc` support & DSP `lm_head` + `l2fetch_1d` + HVX transpose (`544d9b4` → `5008988`):** unrotates `t3hc`'s `Q3_G32 + had_log2=6` per-layer HC adapters, `output_hc`, and `output.weight` (`lm_head`) onto DSP `Q4_G32` at load time (`write_matrix_as_unrotated_q4_soa`), and adds bounded `l2fetch_1d` prefetching + 0B-stack HVX `Q6_W_vshuff_VVR` 16×32 transpose in `fitq_hvx.inc`.

Packs (generated from official BF16 safetensors, `+0 B` `fitq heal`, `--overlay t3hc` which beat `--fitq-trunk --trunk-dtype q3g32` on RTX 3090 GPU 1 KL: `pq_raw 0.3070 vs 0.5904`, `pq_chat 0.3363 vs 0.5301`, `non_en PPL 13.18 vs 20.95`):
- **Pack 1 (`fitq6p7`, `bpw=1.45`):** `Qwen4-35B-A3B-fitq-6p7.aegon`, `18,269,674,752 B` (`6.731 GB` active RAM = `5.351 GB` 4K-padded experts + `1.380 GB` `t3hc`, plus `11.53 GB` Engram), SHA-256 `84882e49419241fd172c1dfd45e770f5054798c17bb9d59200f53bc46753f66f`.
- **Pack 2 (`fitq5p7`, `bpw=1.20`):** `Qwen4-35B-A3B-fitq-5p7.aegon`, `17,263,631,616 B` (`5.725 GB` active RAM = `4.345 GB` 4K-padded experts + `1.380 GB` `t3hc`, plus `11.53 GB` Engram), SHA-256 `47952d02b96c42631d899bc217b479ae99a391c10653f10912a7af6da5234431`.

**Setup.** S24 Ultra, Hexagon v75, `--temp 0`, `--max-ctx 2048`, `AEGON_PROFILE=1`, exact Section AA `needle.txt` (624 tok) and `prose2.txt` (128 tok). Same-session `g64` control uses existing on-device `Qwen4-35B-A3B-g64.aegon` (`22.26 GB`) on `2149eab` (`MADV_RANDOM` + Elastic T2). Battery Saver (`lp=1`) was active during `544d9b4` Pack 2 `needle1`/`prose`/`replay_decode` and turned off (`lp=0`) before `544d9b4` `replay_prefill`, all `5008988` runs, and the 1 GB-reserve runs (phone charging, `31–44.9 °C`). Every run exited `rc=0` with zero crashes or LMK kills; every needle run returned exact `ORION-9472` (`fitq6p7` MD5 `fb23d427`, `fitq5p7` MD5 `29fd5e41` across both `544d9b4` and `5008988`).

**AB1. Real S24 Ultra end-to-end runs (`AEGON_SPECULATIVE=0` except `needle_draft`)**

| Run | Binary | `lp` | Prefill (tok/s) | Decode (tok/s) | T1 slots (MiB) | Combined T1+T2 hit | Load wait (ms) | `exp` / `trunk` / `head` / `logits` (ms) | Peak RSS |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `g64.needle` (control) | `2149eab` | — | `14.86` | `7.33` | `779` (`660`) | `28.7%` (T2 off) | `60.2` | `15.7` / `37.5` / `6.4` / `0.0` | `4,825 MiB` |
| `g64.prose1` (control) | `2149eab` | — | `9.36` | `10.62` | `2,795` (`2,369`) | `88.0%` (T2 off) | `28.9` | `15.3` / `35.6` / `6.3` / `0.0` | `2,690 MiB` |
| `fitq6p7.needle1_fullram` (`B=128`) | `544d9b4` | — | `13.19` | `5.08` | `5,605` (`2,817`) | `84.2%` | **`9.5`** (`6.3×` lower) | `34.9` / `39.1` / `0.0` / `106.2` | `2,108 MiB` |
| `fitq6p7.needle_draft` (`28/40` acc) | `544d9b4` | — | `13.37` | `3.67` | `5,381` (`2,709`) | `83.5%` | **`7.9`** | `35.7` / `39.6` / `0.0` / `106.0` | `2,151 MiB` |
| `fitq6p7.prose2` (`B=128`) | `544d9b4` | — | **`9.80`** | `5.11` | `5,116` (`2,591`) | `92.0%` (`91.7%` T1) | **`12.6`** (`2.3×` lower) | `37.4` / `37.9` / `0.0` / `98.9` | `1,950 MiB` |
| `fitq5p7.prose1` / `prose2` (before) | `544d9b4` | `1` | `7.86` / `8.69` | `4.27` / `4.30` | `2,441` / `3,329` | `94.9%` / `95.1%` | `24.5` / `21.9` | `47.3` / `53.8` / `0.0` / `133.0` | `2,492` / `1,762 MiB` |
| **`fitq5p7_opt.prose1` (after)** | **`5008988`** | `0` | `7.13` | **`12.28`** (**`2.88×`**, **`+15.6%` vs `g64`**) | `2,717` (`1,118`) | `94.8%` | `38.5` | **`19.0`** / `52.3` / **`5.9`** / **`0.1`** | `2,120 MiB` |
| **`fitq5p7_opt.prose2` (after)** | **`5008988`** | `0` | **`9.85`** | **`11.18`** (**`2.60×`**) | `3,692` (`1,519`) | `95.0%` (`92.3%` T1) | `27.8` | **`19.9`** / `55.2` / **`6.3`** / **`0.1`** | `2,027 MiB` |
| **`fitq5p7_opt.needle1`** | **`5008988`** | `0` | `11.49` | `5.37` | `3,104` (`1,277`) | `95.8%` | — | — / — / **`6.8`** / **`0.3`** | `2,031 MiB` |
| **`fitq5p7_opt_r1g.needle1`** (`1 GB` reserve) | **`5008988`** | `0` | `7.34` | **`5.80`** (`+8.0%`) | `2,715` (`1,118`) + T2 `3,064` (`peak 3,191`) | **`97.8%`** (`4.31 GB` peak T1+T2) | — | — / — / **`7.0`** / **`0.9`** | `2,498 MiB` (`minAvail 989 MiB`) |
| **`fitq5p7_opt_r1g.prose2`** (`1 GB` reserve, `44.9 °C`) | **`5008988`** | `0` | `7.03` | `7.28` | `2,050` (`845`) + T2 `2,617` (`0` evict) | `94.9%` | `76.0` | **`19.7`** / `55.9` / **`6.8`** / **`0.2`** | `2,259 MiB` (`minAvail 1,573 MiB`) |

**AB2. Pure in-memory HVX replay (`AEGON_MOE_REPLAY=1`, zero I/O)**

| Run | Binary | `lp` | Warm decode step (ms) | `experts` (ms) | `trunk` (ms) | `head` (ms) | `logits` (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `g64.replay` (`prose2`) | `2149eab` | — | `49.3` (`20.3 tok/s`) | `13.1` | `30.2` | `4.9` | `0.0` |
| `fitq6p7.replay_decode` (`prose2`) | `544d9b4` | — | `181.7` (`5.5 tok/s`) | `33.7` | `36.6` | `0.0` | `110.4` |
| `fitq5p7.replay_decode` (`prose2`) | `544d9b4` | `1` | `218.7` (`4.6 tok/s`) | `32.2` | `38.9` | `0.0` | `145.7` |
| `fitq5p7.replay_prefill` (`needle`) | `544d9b4` | `0` | `251.0` (`4.0 tok/s`) | `35.6` | `42.3` | `0.0` | `171.9` |
| **`fitq5p7_opt.replay_decode`** (`prose2`) | **`5008988`** | `0` | **`55.5`** (**`18.0 tok/s`**, **`3.94×`**) | **`12.9`** (**beats `g64` `13.1`**) | `36.3` | **`4.8`** | **`0.0`** |
| **`fitq5p7_opt.replay_prefill`** (`needle`) | **`5008988`** | `0` | **`65.7`** (`15.2 tok/s`, **`3.82×`**) | **`13.9`** | `42.5` | **`6.1`** | `3.6` |

- Moving `t3hc`'s `output.weight` and `output_hc` onto DSP `Q4_G32` cut `lm_head` from `130.7–171.9 ms/tok` (CPU FWHT) down to `4.8–6.8 ms/tok` on DSP (`logits = 0.0–0.1 ms`), and adding `l2fetch_1d` + 0B-stack HVX `Q6_W_vshuff_VVR` 16×32 transpose in `fitq_hvx.inc` cut warm HVX FITQ experts `2.50×` (`32.2 → 12.9 ms/tok`, beating `Q2_G64`'s `13.1 ms/tok`).

**AB3. Live Elastic Tier 2 grow/shrink verification on S24 Ultra (`fitq6p7`, `AEGON_MOE_RAM_TIER_MB=auto`, `544d9b4`)**

| Test | Scenario | Init `eff` → Final `eff_max` (MiB) | `cap_grows` / `cap_shrinks` | `freed_pressure` | T2 hit | `minAvail` / Peak RSS |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `fitq6p7.needle1` (organic) | Tight `3,635 MiB` start (`191` T1 slots) | `1,143.8` → **`4,448.3`** (`5,377` slots) | **`9`** / `22` | `2,732.5 MiB` (`43`) | **`85.4%`** | — / `3,219 MiB` |
| `elastic_a` (start-low → grow) | `memhold 795 MiB` released mid-Turn 1 | `953.2` → **`3,558.6`** (`4,648` slots) | **`7`** / `3` | `0.0 MiB` (`0`) | **`83.5%`** | `1,596` / `2,933 MiB` |
| `elastic_b` (shrink → grow) | 3 turns; `memhold 1,030 MiB` for 6 s at t=25 s | `1,143.8` → shrink → **`1,525.1`** (`1,992` slots) | **`3`** / **`6`** | **`254.2 MiB`** (`4`) | `41.2%` | `1,540` / `2,110 MiB` |

- **Known follow-ups noted on device:** (1) `O_DIRECT` directly into rpcmem failed `errno=14` (`EFAULT`), falling back cleanly to `bounce_direct`; (2) `choose_prefill_batch_multi` falls back from `B=128` to `B=5..8` when any `MultiPool` bucket has `cap < max_layer` under tight RAM (`~4.8–5.0 GiB` free), while full RAM (`~6.3 GiB` free) uses `B=128`; (3) `fitq6p7` was deleted before `5008988` was built, so `5008988` A/B was measured directly on `fitq5p7` (and applies identically to `fitq6p7`). Raw logs: `.local/missions/fitq2-hexagon/scratch/phone/`.

## 2b. Heterogeneous Hybrid (`--backend hybrid`: Adreno 750 Vulkan prefill → Hexagon v75 decode)

S24 Ultra, 2026-12-17, `feature/hybrid-engine`, `q3_m` `.aegon`, `--temp 0`, `--max-ctx 2048`, ~1.48K–1.55K-token `ORION-9472` needle prompt (cool start, 27.7 °C). Handoff = Vulkan `Q8_G32` KV (+ DeltaNet state) → canonical FP16 → Hexagon `Vhf` (CPU, threaded).

| Model | Hybrid prefill (tok/s) | Hybrid decode (tok/s) | Vk→Hex handoff | Payload | Pure Vk prefill / decode | Pure Hex prefill / decode | Needle | Peak RSS `KEEP_VK=1` / `0` (VmHWM → RSS after release) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| Gemma 4 E2B | **`515.7`** | **`15.53`** | `33.9–45.8 ms` | `20.5 MiB` | `543.7` / `8.42` | `135.0` / `15.41` | exact | `2354 MiB` / `2355 → 1173 MiB` (pure Vk `2298`, pure Hex `1140`) |
| Gemma 4 E4B | **`144–160`** | **`9.83`** | `90 ms` | `58.0 MiB` | `162.5` / `5.98` | `43.5` / `10.26` | exact | `2742 MiB` / `3184 → 555 MiB` (pure Vk `4071`, pure Hex `2202`) |
| Qwen3.5-2B | **`183.9–185.8`** | **`18.65–22.21`** | `58 ms` | `44.2 MiB` | `197.9` / `18.96` | — | exact | `2055 MiB` / `2047 → 1024 MiB` (pure Vk `2005`) |
| Qwen3.5-4B | **`87.7`** | **`10.34`** | `163 ms` | `115.2 MiB` | — | — | exact | `3489 MiB` / — |

- Multi-turn (3 turns, follow-ups forced through Hexagon → Vulkan resync with `AEGON_HYBRID_PREFILL_MIN_TOKENS=8`): Gemma 4 E2B and Qwen3.5-2B output is **character-identical** to pure Vulkan on all turns. Gemma 4 E4B matches on turns 1 and 3; turn 2 wording diverges mid-sentence (decode runs on Hexagon vs Vulkan numerics). Hex→Vk resync: `50–64 ms` (E2B), `92–108 ms` (Qwen3.5-2B), `230–282 ms` (E4B), dominated by host FP16→`Q8_G32` requant + upload.
- Handoff is above the `< 2 ms` goal: 20–115 MiB of state is converted on the CPU (FP16 conversion + Vulkan staging read-back). Next lever: a Vulkan compute dequant-to-`Vhf` shader writing straight into the rpcmem buffer.

---

## 2c. Unified `feature/northstar-integrated` Combined Run (`6ca1b88`, S24 Ultra, 2026-12-17)

All North Star features running together (`AEGON_HVX_UDMA=1` default + `--backend hybrid` + `q3_m` + `B=32` Zipf/Lookahead MoE + Phase #1 Speculative, `--temp 0`, charging at `37.8–40.9°C`):

| Model | Format | Mode | Load | Prefill (tok/s) | Plain Decode (tok/s) | Grounded `SPEC=1` | Peak RSS | Quality / Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`Gemma 4 E2B`** | `q3_m` (`2.27 GB`) | **Hexagon UDMA** | `0.42 s` | `132.8` | **`19.07`** (**+32%**) | `25.73` | `1.13 GB` | Clean prose + verbatim grounded copy |
| **`Gemma 4 E2B`** | `q3_m` (`2.27 GB`) | **Hybrid (Vk→UDMA)** | `2.55 s` | **`536.2`** (@ 1.26K) | **`22.28`** (@ 1.26K) | **`28.94`** | `2.36 GB` | Exact `ORION-9472`; `11.3–33.4 ms` handoff |
| **`Qwen3.5-2B`** | `q3_m` (`0.91 GB`) | **Hexagon UDMA** | `0.45 s` | `74.4` | **`30.47`** (**+55%**, **RECORD**) | **`36.75`** | `0.98 GB` | New Hexagon plain-decode record |
| **`Qwen3.5-2B`** | `q3_m` (`0.91 GB`) | **Hybrid (Vk→UDMA)** | `2.25 s` | `126.7` (@ 1.4K) | **`28.06`** (@ 1.4K) | **`36.59`** | `2.05 GB` | Exact `ORION-9472`; `18.0–58.9 ms` handoff |
| **`Gemma 4 E4B`** | `q3_m` (`3.56 GB`) | **Hexagon UDMA** | `0.71 s` | `42.0` | **`11.91`** (**+65%**, **RECORD**) | `15.78` | `2.20 GB` | Matches unthrottled Adreno Vulkan at NPU power |
| **`Gemma 4 E4B`** | `q3_m` (`3.56 GB`) | **Hybrid (Vk→UDMA)** | `8.30 s` | `109.8` (@ 1.26K) | **`12.58`** (@ 1.26K) | **`16.21`** | `3.68 GB` | Exact `ORION-9472`; `29.9–88.4 ms` handoff |
| **`Qwen3.5-4B`** | `q3_m` (`1.99 GB`) | **Hexagon UDMA** | `0.68 s` | `28.0` | **`13.81`** (**+67%**, **RECORD**) | **`16.60`** | `2.09 GB` | New Hexagon plain-decode record |
| **`Qwen3.5-4B`** | `q3_m` (`1.99 GB`) | **Hybrid (Vk→UDMA)** | `7.07 s` | `65.3` (`50.8` @ 1.4K) | **`13.09`** (@ 1.4K) | **`16.39`** | `3.91 GB` | Exact `ORION-9472`; `56.3–140.5 ms` handoff |
| **`Qwen4-35B-A3B`** | `Q2_G32` (`21.67 GB`) | **Hexagon UDMA + MoE** | **`1.55 s`** | **`8.79`** (@ 731 tok) | **`5.40`** (**ALL-TIME RECORD**) | `3.65` | `2.59 GB` | **Beats Vulkan on BOTH prefill & decode**; exact `ORION-9472` |
| **`Qwen4-35B-A3B`** | `Q2_G32` (`21.67 GB`) | **Vulkan MoE** | `4.85 s` | `6.10` (@ 731 tok, 40°C) | `3.80` (@ 40°C) | `2.33` | `6.66 GB` | Exact `ORION-9472` (GPU throttled at 40°C charging) |

---

| Reference | Hardware / Stack | Prefill | Decode | Notes |
| :--- | :--- | :---: | :---: | :--- |
| Murmur Chat — `Gemma 4 E2B` (QNN 2.52 NPU) | S24 Ultra, LiteRT-LM 0.20.1 + closed QNN HMX | `1,118–6,176` | `42–51` | SM8650-only AOT `.litertlm` (`2.30 GB`) |
| Murmur Chat — `Gemma 4 E2B` (OpenCL GPU) | S24 Ultra, LiteRT-LM 0.20.1 OpenCL FP16 | `617–715` | `22–33` | 2/12 number-copying misses |
