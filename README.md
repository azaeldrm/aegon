# `aegon`

Standalone, zero-SDK, bare-metal on-device LLM inference engine written in Rust + clean-room C Hexagon DSP kernels (HVX + HMX) + SPIR-V Vulkan Compute, exposing a stable C ABI (`libaegon.so` / [include/aegon.h](include/aegon.h)).

Website: **[https://aegoninfer.dev](https://aegoninfer.dev)** · Benchmarks: **[https://aegoninfer.dev/benchmarks.html](https://aegoninfer.dev/benchmarks.html)**

## Key Principles
- **Zero proprietary vendor SDKs**: No Qualcomm Hexagon SDK, QNN, SNPE, LiteRT, `qaic`, or vendor AARs.
  - **Hexagon NPU (v68 / v69 / v73 / v75)**: Clean-room HVX + HMX DSP skeletons compiled exclusively with upstream Apache-2.0 LLVM/Clang (`-mhvx-length=128b -mhmx -fuse-ld=lld`) and invoked via `dlopen("libcdsprpc.so")` in an unsigned CDSP PD. Dual-skeleton dispatch selects `libaegon_dsp_skel.so` on Hexagon v75+ and `libaegon_dsp_skel_v68.so` on Hexagon v68/v69/v73/v74, spanning three Snapdragon generations (Snapdragon 888, Snapdragon 8+ Gen 1, Snapdragon 8 Gen 3).
  - **Mobile GPU**: Raw `dlopen("libvulkan.so")` Vulkan 1.1/1.2/1.3 Compute + SPIR-V (`glslc`), including DP4A (`OpSDotAccSat`) fast paths and non-DP4A fallbacks for older Adreno 660 / 730 GPUs.
  - **ARM64 CPU**: Pure Rust + NEON / `dotprod` (`sdot`) / `i8mm` (`smmla`) / `fp16` (`fcvt`).
- **Direct GGUF & `.aegon` v1 loading (including FITQ 2.0)**: `aegon_model_load()` natively mmaps and executes HuggingFace `.gguf` files directly with zero conversion step, or pre-packed `.aegon` v1 archives (`Q4_G32` via `aegon-pack --profile q4`, plus **FITQ 2.0** via `fitq_pack` for **`Qwen4-35B-A3B`** `18.47 GB` / `17.20 GiB` MoE and Dense FITQ such as `Granite 4.2 8B` 2.5-bit) for fast cold loads, contiguous 4 KiB-aligned experts, and elastic RAM tiering.
- **Zero external Rust crate dependencies**: Entire workspace builds offline with `--locked`.

## Quickstart
Want to use Aegon in your own app? **[docs/quickstart.md](docs/quickstart.md)** has copy-paste examples for:
- **Android (Kotlin/Java):** `aegon-android-<ver>.aar` / `aegon-android-<ver>-maven.zip` (`dev.aegoninfer:aegon-android`, `arm64-v8a` + CPU-only `x86_64` for emulators). Extracts both Hexagon DSP skeletons for you.
- **Expo / React Native:** `expo-aegon-<ver>.tgz` ([`bindings/expo-aegon`](bindings/expo-aegon/)) — install the `.tgz`, run `npx expo prebuild`, done (no Rust or LLVM needed; supports `-PaegonPrebuiltDir` and source builds in local checkouts).
- **Flutter (Android):** [`bindings/flutter/aegon_flutter`](bindings/flutter/aegon_flutter/) — Dart + Kotlin `MethodChannel` plugin backed by `dev.aegoninfer:aegon-android` (no Rust or LLVM needed; supports `AEGON_MAVEN_REPO`).
- **C/C++:** `aegon-native-android-<ver>.tar.gz` (`arm64-v8a` + CPU-only `x86_64` `libaegon.so`, both DSP skeletons + `.sha256`, `aegon.h`, `aegon-cli`, `aegon-pack`).
- **CLI:** `aegon-cli-<ver>-arm64` / `aegon-pack` on a phone over adb, or built for Linux.

Tagged releases (`v*`) build all of these with [`.github/workflows/release-apk.yml`](.github/workflows/release-apk.yml) and `./scripts/package-release.sh`.

## Workspace Layout
- `crates/aegon-core`: Native GGUF v2/v3 parser (including multi-shard Split-GGUF), `.aegon` v1 container & packers (`aegon_pack` and `fitq_pack` for **FITQ 2.0** MoE and Dense FITQ), `Q4_G32` / `FITQ` kernels, `PagedQ8KvCache` + `QsaIndexerState`, lossless speculative decoding (`mtp.rs`, `dflash`, `lfm3_dspark`, `qwen_mtp`, `gemma_assistant`), BPE tokenizer (`AEGTOK1` & GGUF), sampler.
- `crates/aegon-cpu`: Persistent thread-pool CPU backend (bit-exact reference oracle + ARM64 `dotprod`/`i8mm`/`fp16` fast path).
- `crates/aegon-hexagon`: Zero-SDK FastRPC host + dual-skeleton dispatch (`libaegon_dsp_skel.so` for v75+, `libaegon_dsp_skel_v68.so` for v68/v69/v73/v74) + clean-room HVX/HMX runtime (Gemma 4, Qwen3.5, LFM3, MiniCPM5, Granite 4.2, Nemotron-Dory2.0, and `Qwen4-35B-A3B` FITQ 2.0 MoE with elastic RAM tier and `--prewarm-wait`).
- `crates/aegon-vulkan`: Zero-SDK `dlopen("libvulkan.so")` Vulkan 1.1/1.2/1.3 Compute runtime + 140 `spirv-val`-verified SPIR-V shaders + persistent on-disk `VkPipelineCache` (Adreno 660 / 730 / 750, Mali, and desktop GPUs) supporting DP4A (`OpSDotAccSat`) and non-DP4A paths, `Q8_G32` KV cache, FITQ 2.0 MoE (`O_DIRECT` zero-copy + elastic RAM tier) and Dense FITQ, and adaptive speculative verification.
- `dsp/aegon_dsp`: Bare-metal clean-room Hexagon HVX + HMX C kernels (4 persistent HVX threads, 4–8 MB VTCM, User DMA decode/GEMM on v75+, FITQ 2.0 HVX kernels, `MADV_RANDOM` Engram, and dual v68/v75 targets built with upstream LLVM).
- `crates/aegon-abi`: Stable C ABI (`libaegon.so`, including streaming `.gguf` → `.aegon` packing via `aegon_pack_file()`) and `aegon-cli`.
- `crates/aegon-probe`: Hardware capability & ceiling probes (Hexagon, Vulkan, CPU, Android APK sandbox).
- `bindings/expo-aegon`: Standalone Android / Expo native module (TypeScript + Kotlin + JNI) bundling `libaegon.so` and the DSP skeletons, with chat templates and zero-SDK Expo config plugin.
- `bindings/flutter/aegon_flutter`: Flutter Android plugin (Dart + Kotlin `MethodChannel`) backed by `dev.aegoninfer:aegon-android`, with streaming generation, chat templates, model catalog and minimal example app.

## Image Input
Gemma 4 E2B/E4B and Qwen3.5 2B/4B can read images. The vision encoder is packed into the same `.aegon` file as the text model:
```bash
aegon-pack gemma-4-E2B-it-Q4_K_M.gguf gemma-4-E2B.aegon --mmproj mmproj-F16.gguf
aegon-cli gemma-4-E2B.aegon "What does this say?" --image photo.ppm --backend vulkan
```
- `--image` takes a binary PPM and can be repeated; `--image-tokens N` limits the detail per image (default: 280 tokens for Gemma 4, 1024 for Qwen3.5).
- In C, put `AEGON_IMAGE_MARKER` in the prompt where each image goes and call `aegon_generate_multimodal()` with RGB pixels (see `include/aegon.h`). Files without a vision encoder keep working as text-only models.
- The encoder runs on the GPU for the Vulkan and Hexagon backends, and on the CPU for the CPU backend or if the GPU can't be used. It loads on the first image, so text-only chats don't pay for it.

## Toolchain Setup
```bash
./scripts/setup-toolchain.sh
```
Builds upstream LLVM for Hexagon from a pinned commit into `.toolchain/llvm` (gitignored). The first run takes about 10 minutes on 24 cores and needs git, a C++17 compiler and python3.

## Build for Android (ARM64 + x86_64 + Hexagon v68/v75)
```bash
./scripts/build-android.sh /tmp/aegon-android-dist
```
Produces `lib/{arm64-v8a,x86_64}/libaegon.so`, `dsp/libaegon_dsp_skel.so` (v75+), `dsp/libaegon_dsp_skel_v68.so` (v68/v69/v73/v74), SHA-256 sidecars, `aegon-cli`, `aegon-pack`, `hvx_gemv_bench`, and `aegon.h`.

## Running Workspace Tests & Checks
Run repo policy, linters, clippy, and the dual-GPU test suite:
```bash
./scripts/check.py --quick   # routine checks (reuses stored CPU-oracle cache)
./scripts/check.py --full    # pre-merge gate (full test suite, 0 warnings)
```
See [AGENTS.md](AGENTS.md) for standalone test runners (`./scripts/test-all.py`), cache flags (`--recompute`, `--no-ref-cache`), AAR/APK packaging scripts, and policy rules.

## Measured Benchmarks (Three Snapdragon Generations)
All figures below come directly from [BENCHMARKS.md](BENCHMARKS.md) Section `0` and are published at **[https://aegoninfer.dev/benchmarks.html](https://aegoninfer.dev/benchmarks.html)**. Measured under unified cool-gated discipline (`--temp 0`, `ctx=4096`, `prompt_512.txt`, `--max-tokens 128`, `200 ms` memory sampling, `Honest Peak RAM = max(ΔMemAvailable, Peak_PSS + SwapPss)`). Dense runs use build `f2b78af` (`AEGON_SPECULATIVE=0` unless a draft model is noted); `Qwen4-35B-A3B` uses `7d749f6` (`--prewarm-wait`, default `1.5 GiB` reserve).

### Galaxy S24 Ultra (`SM-S928U1` — Snapdragon 8 Gen 3, 12 GB, Hexagon v75 + Adreno 750) vs `llama.cpp` CPU
| Model | Aegon Hexagon NPU (pp / tg / RAM) | Aegon Vulkan GPU (pp / tg / RAM) | `llama.cpp` CPU (`-t 6`, pp / tg / RAM) | Prefill Speedup (NPU / `llama`) | RAM Saved (vs `llama`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Qwen3.5-2B`** (`q4`) | **`470.63`** / `35.76` / **`1.06 GiB`** | `197.57` / **`37.64`** / `1.40 GiB` | `146.10` / `28.82` / `2.53 GiB` | **`3.22×`** | **`1.47 GiB`** (`2.38×` less) |
| **`Gemma 4 E2B`** (`q4`) | **`1,054.67`** / **`25.21`** / **`1.28 GiB`** | `611.84` / `24.17` / `2.50 GiB` | `221.61` / `24.05` / `4.31 GiB` | **`4.76×`** | **`3.04 GiB`** (`3.38×` less) |
| **`Qwen3.5-4B`** (`q4`) | **`188.38`** / `16.62` / **`2.38 GiB`** | `87.57` / **`18.92`** / `2.78 GiB` | `50.43` / `11.62` / `5.31 GiB` | **`3.74×`** | **`2.92 GiB`** (`2.23×` less) |
| **`Gemma 4 E4B`** (`q4`) | **`366.23`** / `13.77` / **`2.54 GiB`** | `206.97` / **`15.95`** / `4.99 GiB` | `57.65` / `10.54` / `6.52 GiB` | **`6.35×`** | **`3.98 GiB`** (`2.57×` less) |
| **`Qwen4-35B-A3B`** (`FITQ 2.0`, `18.5 GB`) | **`12.79`** / **`15.00`** / **`5.51 GiB`** | `6.44` / `5.77` / `6.79 GiB` | `7.01` (`pp128`) / **`< 0.16`** / `25.94 GiB` file¹ | **`1.82×`** (`> 94×` tg) | — |

¹ `llama.cpp` ran a `Q2_K` `25.94 GiB` split GGUF on a `128`-token prompt and timed out before `tg16` (`< 0.16 tok/s`); `25.94 GiB` is the mapped file size, not resident RAM.

- **With draft models on S24 Ultra Hexagon NPU (`f2b78af`):** `Qwen3.5-2B + qwen_mtp` decodes at **`46.66 tok/s`** (`1.30×`, `1.23 GiB`); `LFM3-1.7B + lfm3_dspark` decodes at **`41.75 tok/s`** (`1.03×`, `1.20 GiB`).
- **Additional S24 Ultra models (`f2b78af`, `SPEC=0`):** `LFM3-1.7B` NPU **`639.23 / 40.40 / 0.96 GiB`**, `MiniCPM5-2B` NPU **`421.29 / 27.63 / 1.24 GiB`**, `Granite 4.2 3B` NPU **`264.45 / 18.57 / 1.82 GiB`**, `Nemotron-Dory2.0-4B` (2 loops) NPU **`173.57 / 12.66 / 2.06 GiB`**, `Granite 4.2 8B` FITQ 2.5-bit NPU **`27.45 / 5.28 / 2.93 GiB`** (catalog 4-bit Vulkan-only: `69 / 8.2 / 4.86 GiB`).

### Three-Phone Hexagon HMX + HVX Summary (`f2b78af`, Plain NPU `pp / tg / Honest Peak RAM`)
| Model | S24 Ultra (12 GB, SD 8 Gen 3, v75) | Z Flip 4 (8 GB, SD 8+ Gen 1, v69) | S21 FE 5G (6 GB, SD 888, v68) |
| :--- | :---: | :---: | :---: |
| **`LFM3-1.7B`** | **`639.23`** / **`40.40`** / `0.96 GiB` | **`460.95`** / **`33.38`** / `0.95 GiB` | **`232.28`** / **`34.31`** / `0.95 GiB` |
| **`MiniCPM5-2B`** | **`421.29`** / **`27.63`** / `1.24 GiB` | **`308.05`** / **`22.97`** / `1.30 GiB` | **`127.50`** / **`18.03`** / `1.15 GiB` |
| **`Qwen3.5-2B`** | **`470.63`** / **`35.76`** / `1.06 GiB` | **`353.09`** / **`29.58`** / `1.06 GiB` | **`187.43`** / **`24.12`** / `1.04 GiB` |
| **`Gemma 4 E2B`** | **`1,054.67`** / **`25.21`** / `1.28 GiB` | **`795.09`** / **`21.67`** / `1.37 GiB` | — *(not tested)* |
| **`Granite 4.2 3B`** | **`264.45`** / **`18.57`** / `1.82 GiB` | GPU fallback: `14.89 / 11.13 / 2.16 GiB`¹ | GPU `margin=256`: `7.25 / 5.26 / 2.10 GiB`¹ |

¹ Models exceeding the `~1.50 GiB` 32-bit CDSP address window fall back cleanly from Hexagon to Vulkan GPU. See [BENCHMARKS.md](BENCHMARKS.md) Sections `0.6`–`0.7` for GPU, draft-model (`Z Flip 4`: `Qwen3.5-2B + MTP` **`33.13 tok/s`**, `LFM3-1.7B + dspark` **`34.48 tok/s`**; `S21 FE`: `Qwen3.5-2B + MTP` **`28.03 tok/s`**), swap-limit, and parity details.

### Runtime Controls
- **Auto backend routing**: `Hexagon NPU → Vulkan GPU → CPU oracle`.
- **Smooth screen during GPU work (`AEGON_VK_GLOBAL_PRIORITY`)**: on Android the Vulkan queue runs at low system priority so the UI stays responsive (`default` turns this off, `medium` requests normal priority).
- **Hardware User-DMA (`AEGON_HVX_UDMA`)**: enabled by default on Hexagon v75+ (self-probed at init; `0` falls back to `l2fetch`).
- **Peak memory & multi-turn CLI**: `aegon-cli --stats` prints `VmHWM`/`VmRSS` from `/proc/self/status`; `--followup "TEXT"` (repeatable) continues the session with another user turn.
