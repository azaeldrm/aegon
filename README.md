# `aegon`

Standalone, zero-SDK, bare-metal on-edge LLM inference engine written in Rust + bare-metal C Hexagon DSP kernels + SPIR-V Vulkan Compute, exposing a tiny stable C ABI (`libaegon.so` / [include/aegon.h](include/aegon.h)).

## Key Principles
- **Zero proprietary vendor SDKs**: No Qualcomm Hexagon SDK, QNN, SNPE, LiteRT, `qaic`, or vendor AARs.
  - **Hexagon NPU**: DSP `.so` kernels compiled exclusively with upstream Apache-2.0 LLVM/Clang (`--target=hexagon-unknown-unknown-elf -mcpu=hexagonv75 -mhvx=v75 -mhvx-length=128b -fuse-ld=lld`) and invoked via `dlopen("libcdsprpc.so")` in an unsigned CDSP PD.
  - **Mobile GPU**: Raw `dlopen("libvulkan.so")` Vulkan Compute + SPIR-V (`glslc`).
  - **ARM64 CPU**: Pure Rust + NEON / `dotprod` (`sdot`) / `i8mm` (`smmla`) / `fp16` (`fcvt`).
- **Direct HuggingFace GGUF loading**: `aegon_model_load()` natively mmaps and executes `.gguf` files (e.g., `unsloth/gemma-4-E4B-it-GGUF`, `Q4_K_M`, `Q4_0`, `Q5_K`, `Q6_K`, `Q8_0`, `Q2_K`, `Q3_K`, `BF16`, `F16`, `F32`) directly with zero PC conversion step, alongside optional `.aegon` v1 archives.
- **Zero external Rust crate dependencies**: Entire workspace builds offline in ~4 seconds.

## Workspace Layout
- `crates/aegon-core`: Native GGUF v2/v3 parser & block kernels, `.aegon` v1 container & streaming packer (`aegon_pack`), `Q4_G32` SoA quantization, Gemma 4 config, BPE tokenizer (`AEGTOK1` & GGUF), sampler.
- `crates/aegon-cpu`: Persistent thread-pool CPU backend (bit-exact reference oracle + ARM64 `dotprod`/`fp16` fast path).
- `crates/aegon-hexagon`: Zero-SDK FastRPC host + 6-slab persistent 4-HVX / 8 MB VTCM Hexagon v75 runtime.
- `dsp/aegon_dsp`: Bare-metal Hexagon v75 C kernels (4 persistent HVX threads, 8 MB VTCM scratchpad, `HAP_power_set` Turbo/bus voting, multi-layer slab execution).
- `crates/aegon-abi`: Stable C ABI (`libaegon.so`) and `aegon-cli`.
- `crates/aegon-probe`: Milestone 0 hardware capability & ceiling probes (Hexagon, Vulkan, CPU, Android APK sandbox).
- `bindings/expo-aegon`: Standalone Android / Expo native module (TypeScript + Kotlin + JNI) bundling `libaegon.so` + `assets/dsp/libaegon_dsp_skel.so` with zero vendor SDK artifacts.

## Toolchain Setup
```bash
./scripts/setup-toolchain.sh
```
Installs upstream LLVM 23.1.8 (with Hexagon backend) into `.toolchain/llvm` (gitignored).

## Build for Android (ARM64 + Hexagon v75)
```bash
./scripts/build-android.sh /tmp/aegon-android-dist
```
Produces `libaegon.so` (~905 KB), `libaegon_dsp_skel.so` (~51 KB), `aegon-cli`, `hvx_gemv_bench`, and `aegon.h`.

## Measured Milestones (Samsung S24 Ultra — Snapdragon 8 Gen 3, SELinux Enforcing)
All models below run **directly from Unsloth HuggingFace `.gguf` files** with zero conversion step and zero proprietary vendor SDKs (`libaegon.so` = 993 KB, `libaegon_dsp_skel.so` = 79 KB):

| Model (Unsloth GGUF) | Size | Architecture | Hexagon v75 Prefill | Hexagon v75 Decode | ARM64 CPU Decode (`adb shell`) |
| :--- | :---: | :--- | :---: | :---: | :---: |
| `Qwen3.5-2B-Q4_K_M.gguf` | 1.28 GB | 24L 3:1 Gated DeltaNet + GQA | **`16.14 tok/s`** | **`12.43 tok/s`** (42-tok) | `5.48 tok/s` |
| `Qwen3.5-4B-Q4_K_M.gguf` | 2.74 GB | 32L 3:1 Gated DeltaNet + GQA | **`7.49 tok/s`** | **`6.55 tok/s`** (47-tok) | `3.76 tok/s` |
| `gemma-4-E4B-it-Q4_K_M.gguf` | 4.98 GB | 42L SWA+Full + PLE + KV-sharing | **`10.24 tok/s`** | **`5.86 tok/s`** (`~6.45` steady) | `4.42 tok/s` |
| `Qwen4-35B-A3B-Q2_K` (3-shard) | 26.1 GB | 40L 3:1 DeltaNet+GQA + 4-stream HC + 20B Engram + 256×Top-8 MoE | *Built (100% Hexagon v75 Q2_K + LRU)* | *Verified coherent on host CPU (`5.0–5.5 tok/s`); S24U bench pending* | — |

- **Milestone 0 (Hardware Probes & APK Sandbox Gate)**:
  - Verified unsigned CDSP PD execution from both `adb shell` and an unprivileged retail Android APK (`u:r:untrusted_app_34:s0`): 4× 128B HVX, 8 MB VTCM (`318.14 GB/s` 4T), Turbo clock `1939 MHz`, `RPC_POLL_QOS` RTT `62 µs`, Adreno 750 Vulkan 1.3 (`55.6 GB/s`, `1.78 TFLOP/s` FP32), ARM64 `i8mm` (`1.49 TOPS`).
- **Hexagon v75 Sustained Ceilings Achieved**:
  - Pure-HVX QF32 `Q4_G32` GEMV: up to **`25.81 GB/s`** sustained (`gate+up`, `lm_head`), `max_abs_diff = 0.000180` vs CPU oracle.
  - Static `remote_mem_map` DSP VAs: **`1.8–3.0 ms`** total FastRPC overhead per token across all slabs + state + `lm_head`.
  - Pure-HVX 4-thread Gated DeltaNet `[128×128]` recurrent state & 4-HVX QF32 GQA Attention (`1.3–3.7 ms`).
