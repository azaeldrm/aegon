# Hardware Routing, Coexistence & Benchmarks

## Routing and Fallback

Every `Aegon` instance loads one model and runs one active job at a time. Overlapping calls to `generate` (standalone or on any attached `AegonSession`) fail immediately with `ErrorKind.ENGINE_BUSY` / `AEGON_ERR_ENGINE_BUSY` rather than queuing silently.

- **Fixed route (`Route.NPU`, `Route.GPU`, `Route.CPU` / `AEGON_ROUTE_{NPU,GPU,CPU}`):** runs strictly on that processor or fails (`NPU_BUSY` if another app holds the NPU; `HARDWARE_FAILED` if unavailable or unsupported in the build).
- **`Route.AUTO` (`AEGON_ROUTE_AUTO`):** tries `NPU → GPU → CPU`, skipping any routes listed in `skipRoutes` / `skip_routes` (a bit mask of `(1 << aegon_route)`: NPU = `2`, GPU = `4`, CPU = `8`). Including `Route.AUTO` or excluding all three routes is rejected with `ErrorKind.INVALID_USE` / `AEGON_ERR_INVALID_USE`.
  - **Qualcomm Hexagon NPU:** clean-room unsigned CDSP execution via `libcdsprpc.so` (Hexagon v68/v69/v73/v74/v75+).
  - **Vulkan GPU:** mobile Vulkan 1.1+ compute shaders (verified on Adreno 660, 730, and 750).
  - **CPU:** multi-threaded reference and fallback backend (ARM64 on phones, `x86_64` on Android emulators).
- **Transient `NPU_BUSY` contention:** when another process or in-app engine holds the NPU, Aegon waits up to `npuWaitMs` / `npu_wait_ms` (default `2000` ms) and emits `HardwareEventType.WAITING` while retrying. If the NPU remains busy past that budget, the call returns `ErrorKind.NPU_BUSY` / `AEGON_ERR_NPU_BUSY` (retryable on the next call/turn). When the NPU is unavailable or fails to initialize under `Route.AUTO`, Aegon falls back to the next allowed route (`GPU → CPU`). Only a fatal runtime NPU error or hang marks the NPU as permanently dropped (`NPU_DROPPED`) until the model is reloaded.
- **Shared DSP path hygiene:** opening FastRPC appends or prepends Aegon's skeleton directory while preserving other engines' entries in `ADSP_LIBRARY_PATH` and `DSP_LIBRARY_PATH` (along with system defaults `/vendor/dsp/cdsp` and `/system/lib/rfsa/adsp`).

## Memory Headroom and Smooth UI

- **Pinned-memory guard (`mem_guard`):** before pinning NPU or GPU memory, Aegon reads `MemTotal` and `MemAvailable` from `/proc/meminfo`. The default safety margin scales with device RAM: `clamp(MemTotal * 18%, 768 MiB, 1536 MiB)` (for example, `1536 MiB` on 12 GB phones and `965 MiB` on 6 GB phones). Loads that would starve Android are refused with `OUT_OF_MEMORY` rather than triggering an LMK kill. Override in development with `AEGON_MEM_MARGIN_MB`.
- **Context sizing & live trimming:** `Aegon.modelMaxContext(route, file)` / `aegon_model_max_context(route, model_path, &out)` reports the largest loadable context length in tokens without loading weights. `Aegon.trimMemory(level)` / `aegon_trim_memory(level)` accepts `AegonTrimLevel` / `AEGON_TRIM_LEVEL_*` (`MODERATE = 10`, `UI_HIDDEN = 20`, `BACKGROUND = 40`, `COMPLETE = 80`), shrinks or releases reclaimable RAM across active sessions, and is safe to call during inference.
- **Smooth UI Vulkan queue (`lowPriority` / `AEGON_VK_GLOBAL_PRIORITY`):** enabled by default on Android (`lowPriority = true` / `low_priority = 1`) so Vulkan compute submits run at low global queue priority and keep UI rendering responsive. The `AEGON_VK_GLOBAL_PRIORITY` environment variable overrides this with `low`, `medium`, or `default` (disables global priority).

## Multi-Engine Coexistence

Apps sharing the NPU or GPU with other on-device engines (such as speech-to-text or text-to-speech) can coordinate without unloading models via the shared engine contract:

| Concept | Kotlin (`android/aegon-sdk`) | C ABI (`include/aegon.h`) |
| --- | --- | --- |
| Route selection & exclusion | `Route`, `AegonOptions.skipRoutes` | `aegon_route`, `aegon_options.skip_routes` |
| Active route | `aegon.route` | `aegon_active_route(engine)` |
| Yield state | `aegon.isHardwareYielded` | `aegon_is_hardware_yielded(engine)` |
| Cooperative pause / resume | `aegon.yieldHardware(timeoutMs)`, `aegon.resumeHardware()` | `aegon_yield(engine, timeout_ms)`, `aegon_resume(engine)` |
| Transition listener | `aegon.hardwareListener` | `aegon_hardware_listener_set(engine, fn, user)` |

- **`skipRoutes` / `skip_routes`:** keep Aegon off a processor owned by another engine so `Route.AUTO` never probes, loads, or uses it.
- **`yieldHardware(timeoutMs)` / `resumeHardware()`:** cooperatively pause at the next safe boundary and release NPU/GPU resources until resumed. Passing `timeoutMs = 0` posts the yield request non-blockingly and is the only form allowed inside a token listener; non-zero timeouts inside a listener fail with `INVALID_USE`.
- **`hardwareListener`:** receives ordered `HardwareEvent` updates on a dedicated engine-owned thread without holding engine locks:
  - **Types (`HardwareEventType` / `aegon_hardware_event_type`):** `YIELDED`, `RESUMED`, `WAITING`, `FELL_BACK`, `RETURNED`, `NPU_DROPPED`.
  - **Reasons (`HardwareReason` / `aegon_hardware_reason`):** `NPU_BUSY`, `NPU_FAILED`, `NOT_SUPPORTED`, `APP_REQUEST` (plus `AEGON_REASON_NONE = 0` / `null` in Kotlin).

## Clean-Room Hexagon NPU

- **Zero proprietary vendor SDKs:** DSP kernels in `dsp/aegon_dsp/` are compiled with upstream Apache-2.0 LLVM/Clang (`hexagon-unknown-unknown-elf`) and invoked at run time via `dlopen("libcdsprpc.so")` in an unsigned CDSP protection domain.
- **Dual-skeleton dispatch:** `libaegon_dsp_skel.so` targets Hexagon v75+ (e.g. Snapdragon 8 Gen 3), while `libaegon_dsp_skel_v68.so` targets Hexagon v68 / v69 / v73 / v74 (e.g. Snapdragon 888, Snapdragon 8+ Gen 1, Snapdragon 8 Gen 2). Both live in `assets/dsp/`, never `jniLibs/`.
- **Execution & fallback:** clean-room HMX matrix acceleration handles prefill batches (and DFlash draft blocks), while 4-thread 128B HVX handles decode. User DMA (`AEGON_HVX_UDMA`) is enabled by default (`1`; `0` falls back to `l2fetch`). If HMX is unavailable or fails, Aegon falls back automatically to HVX; override with `AEGON_HEXAGON_HMX=0` (disable HMX) or `AEGON_HEXAGON_HMX_ATTN=0` (disable HMX attention only).

## Known Limits

- **32-bit CDSP virtual address window:** older Hexagon generations expose a `~1.50 GiB` CDSP VA window on tested v68/v69 devices. Models exceeding it (such as `Granite 4.2 3B` at `1.83 GiB` or `Qwen3.5-4B` at `2.16 GiB`) fail cleanly on fixed `Route.NPU` and fall back automatically to Vulkan GPU under `Route.AUTO`. On v75, `Granite 4.2 8B` catalog `q4` (`4.95 GB`) is Vulkan-only, while the 2.5-bit FITQ `M` pack (`2.96 GB`) runs on Hexagon NPU.
- **Emulator ABI (`x86_64`):** Android `x86_64` builds are CPU-only; `Route.AUTO` selects CPU automatically and fixed `NPU`/`GPU` requests fail with `HARDWARE_FAILED`.
- **Vision encoder placement:** multimodal vision encoding runs on Vulkan GPU for both Hexagon and Vulkan backends (falling back to CPU if Vulkan is unavailable or excluded by `skipRoutes` under `Route.AUTO`) and loads lazily on the first image.
- **Cancel and yield granularity:** `cancel()` and `yieldHardware()` take effect at safe token or prefill boundaries rather than mid-kernel.

## Reference Benchmarks

All numbers below come directly from [`BENCHMARKS.md`](../BENCHMARKS.md) Section 0 (grounded cool-gated `<= 36.0 °C` runs, `--temp 0`, `ctx=4096`, `prompt_512.txt`, `--max-tokens 128`, `Honest Peak RAM = max(ΔMemAvailable, Peak_PSS + SwapPss)`, dense runs at `f2b78af` with `AEGON_SPECULATIVE=0`, `Qwen4-35B-A3B` at `7d749f6` with `--prewarm-wait` and default `1.5 GiB` reserve).

### Galaxy S24 Ultra (Snapdragon 8 Gen 3, 12 GB, Hexagon v75 + Adreno 750)

Comparison against upstream `llama.cpp` (`7bbd213072`) in its best-foot-forward 6-core pinned CPU config (`-dev none -ngl 0 -t 6 -C 0xFC --cpu-strict 1 -p 512 -n 128 -r 1`):

| Model | Engine & Backend | Load (s) | Prefill `~512` (tok/s) | Decode `tg128` (tok/s) | Honest Peak RAM |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`Qwen3.5-2B`** | **Aegon Hexagon NPU** | `1.56` | **`470.63`** *(562t)* | `35.76` | **`1.06 GiB`** |
| `Qwen3.5-2B` | Aegon Vulkan GPU | `5.23` | `197.57` *(562t)* | **`37.64`** | `1.40 GiB` |
| `Qwen3.5-2B` | `llama.cpp` CPU | — | `146.10` *(512t)* | `28.82` | `2.53 GiB` |
| **`Gemma 4 E2B`** | **Aegon Hexagon NPU** | `1.96` | **`1,054.67`** *(567t)* | **`25.21`** | **`1.28 GiB`** |
| `Gemma 4 E2B` | Aegon Vulkan GPU | `5.75` | `611.84` *(567t)* | `24.17` | `2.50 GiB` |
| `Gemma 4 E2B` | `llama.cpp` CPU | — | `221.61` *(512t)* | `24.05` | `4.31 GiB` |
| **`Qwen3.5-4B`** | **Aegon Hexagon NPU** | `3.73` | **`188.38`** *(562t)* | `16.62` | **`2.38 GiB`** |
| `Qwen3.5-4B` | Aegon Vulkan GPU | `7.34` | `87.57` *(562t)* | **`18.92`** | `2.78 GiB` |
| `Qwen3.5-4B` | `llama.cpp` CPU | — | `50.43` *(512t)* | `11.62` | `5.31 GiB` |
| **`Gemma 4 E4B`** | **Aegon Hexagon NPU** | `3.89` | **`366.23`** *(567t)* | `13.77` | **`2.54 GiB`** |
| `Gemma 4 E4B` | Aegon Vulkan GPU | `7.89` | `206.97` *(567t)* | **`15.95`** | `4.99 GiB` |
| `Gemma 4 E4B` | `llama.cpp` CPU | — | `57.65` *(512t)* | `10.54` | `6.52 GiB`¹ |
| **`Qwen4-35B-A3B`** *(MoE `L`)* | **Aegon Hexagon NPU** | `8.27` | **`12.79`** *(573t)* | **`15.00`** | **`5.51 GiB`**² |
| `Qwen4-35B-A3B` *(MoE `L`)* | Aegon Vulkan GPU | `19.40` | `6.44` *(573t)* | `5.77` | `6.79 GiB` |
| `Qwen4-35B-A3B` *(`Q2_K`)* | `llama.cpp` CPU *(timeout 120 s)* | — | `7.01` *(pp128)* | `< 0.16` | `25.94 GiB` *(mapped file)*³ |

¹ `Gemma 4 E4B` `llama.cpp` CPU pushed `125.7 MiB` into zRAM (`SwapPss`), giving `Peak_PSS + SwapPss = 6.52 GiB`. Every dense Aegon run recorded `SwapPss = 0.0 MiB`.
² `Qwen4-35B-A3B` `L` (`fitq-t4hc-6p9`, `17.20 GiB`) Hexagon pinned T1 ION/DMA-buf allocations (`3.69 GiB`) live in kernel memory rather than userspace `Pss`, so `ΔMemAvailable` (`5.51 GiB`) exceeds `Peak_PSS` (`3,030.3 MiB`).
³ `llama.cpp` ran a `Q2_K` `25.94 GiB` split GGUF on a `128`-token prompt (`7.01 tok/s`) and timed out before completing `tg16` (`< 0.16 tok/s`); `25.94 GiB` is the mapped file size on flash, not resident RAM used.

- **Additional S24 Ultra models (`f2b78af`, `SPEC=0`) & draft-model runs:**
  - `LFM3-1.7B` (`0.98 GB`): NPU `639.23` pp / `40.40` tg (`0.96 GiB`), Vulkan `340.22` pp / `40.13` tg (`1.17 GiB`).
  - `MiniCPM5-2B` (`1.42 GB`): NPU `421.29` pp / `27.63` tg (`1.24 GiB`), Vulkan `228.48` pp / `29.36` tg (`1.35 GiB`).
  - `Granite 4.2 3B` (`2.06 GB`): NPU `264.45` pp / `18.57` tg (`1.82 GiB`), Vulkan `120.99` pp / `20.64` tg (`2.03 GiB`).
  - `Nemotron-Dory2.0-4B` (`2.28 GB`, 2 loops): NPU `173.57` pp / `12.66` tg (`2.06 GiB`), Vulkan `99.25` pp / `16.43` tg (`2.21 GiB`).
  - `Granite 4.2 8B` FITQ 2.5-bit (`M`, `2.96 GB`): NPU `27.45` pp / `5.28` tg (`2.93 GiB`), Vulkan `7.33` pp / `0.99` tg (`3.01 GiB`); catalog `q4` (`4.95 GB`, Vulkan-only) ran `69` pp / `8.2` tg (up to `9.7`, `4.86 GiB`).
  - Draft-model runs (Hexagon NPU, `f2b78af`, lossless match): `Qwen3.5-2B + qwen_mtp` `46.66 tok/s` (`1.30×`, `1.23 GiB`); `LFM3-1.7B + lfm3_dspark` `41.75 tok/s` (`1.03×`, `1.20 GiB`).

### Three-Phone Hexagon HMX + HVX (`f2b78af`, `ctx=4096`, `SPEC=0`)

| Model | S24 Ultra (v75, 12 GB, 8 MB VTCM) | Z Flip 4 (v69, 8 GB, 8 MB VTCM) | S21 FE (v68, 6 GB, 4 MB VTCM) |
| :--- | :---: | :---: | :---: |
| **`LFM3-1.7B`** | `639.23` pp / `40.40` tg (`0.96 GiB`) | `460.95` pp / `33.38` tg (`0.95 GiB`) | `232.28` pp / `34.31` tg (`0.95 GiB`) |
| **`MiniCPM5-2B`** | `421.29` pp / `27.63` tg (`1.24 GiB`) | `308.05` pp / `22.97` tg (`1.30 GiB`) | `127.50` pp / `18.03` tg (`1.15 GiB`) |
| **`Qwen3.5-2B`** | `470.63` pp / `35.76` tg (`1.06 GiB`) | `353.09` pp / `29.58` tg (`1.06 GiB`) | `187.43` pp / `24.12` tg (`1.04 GiB`) |
| **`Gemma 4 E2B`** | `1,054.67` pp / `25.21` tg (`1.28 GiB`) | `795.09` pp / `21.67` tg (`1.37 GiB`) | — *(exceeds 6 GB envelope)* |
| **`Granite 4.2 3B`** | `264.45` pp / `18.57` tg (`1.82 GiB`) | Vulkan fallback: `14.89` pp / `11.13` tg (`2.16 GiB`) | Vulkan (`margin=256`): `7.25` pp / `5.26` tg (`2.10 GiB`) |

Z Flip 4 NPU runs were measured screen-on (`force_stop_skipped: true`); S21 FE NPU runs kept `force_stop_skipped: true`. On both v69 and v68, `Granite 4.2 3B` (`1.83 GiB`) exceeds the `~1.50 GiB` 32-bit CDSP VA window and falls back to Vulkan; on S21 FE it also requires lowering `AEGON_MEM_MARGIN_MB` below the default `965 MiB` guard.

See [`BENCHMARKS.md`](../BENCHMARKS.md) and [aegoninfer.dev/benchmarks.html](https://aegoninfer.dev/benchmarks.html) for full methodology, swap limits, quality retention, and parity history.
