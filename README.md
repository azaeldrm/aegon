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
- `crates/aegon-core`: Native GGUF v2/v3 parser (including multi-shard Split-GGUF) & block kernels, `.aegon` v1 container & streaming packer (`aegon_pack`), `Q4_G32` / `Q2_G32` SoA quantization, `PagedQ8KvCache` + `QsaIndexerState`, lossless speculative decoding (`mtp.rs`), BPE tokenizer (`AEGTOK1` & GGUF), sampler.
- `crates/aegon-cpu`: Persistent thread-pool CPU backend (bit-exact reference oracle + ARM64 `dotprod`/`fp16` fast path).
- `crates/aegon-hexagon`: Zero-SDK FastRPC host + persistent 4-HVX / 8 MB VTCM Hexagon v75 runtime (Gemma 4, Qwen3.5, and 100%-Hexagon Qwen4-35B-A3B mixed `Q2_K`/`Q4_K` MoE + LRU cache).
- `crates/aegon-vulkan`: Zero-SDK `dlopen("libvulkan.so")` Vulkan 1.1 Compute runtime + 12 `spirv-val`-verified SPIR-V shaders (Adreno 750, MediaTek Mali-G710, and desktop GPUs) supporting Gemma 4, Qwen3.5 (with batched multi-token prefill), and Qwen4-35B-A3B MoE.
- `dsp/aegon_dsp`: Bare-metal Hexagon v75 C kernels (4 persistent HVX threads, 8 MB VTCM, `Q4_G32`/`Q2_G32`/`Q2_K`/`Q4_K`, 4-token batched prefill GEMM, fused MoE + DeltaNet/GQA).
- `crates/aegon-abi`: Stable C ABI (`libaegon.so`) and `aegon-cli`.
- `crates/aegon-probe`: Milestone 0 hardware capability & ceiling probes (Hexagon, Vulkan, CPU, Android APK sandbox).
- `bindings/expo-aegon`: Standalone Android / Expo native module (TypeScript + Kotlin + JNI) bundling `libaegon.so` + `assets/dsp/libaegon_dsp_skel.so`, including a drop-in Murmur `MurmurEdgeLlm` adapter (`createMurmurAegonAdapter`), Gemma 4 / Qwen3.5 / Qwen4 chat templates, and zero-SDK Expo config plugin (`plugin/withAegonAndroid.js`).

## Toolchain Setup
```bash
./scripts/setup-toolchain.sh
```
Installs upstream LLVM 23.1.8 (with Hexagon backend) into `.toolchain/llvm` (gitignored).

## Build for Android (ARM64 + Hexagon v75)
```bash
./scripts/build-android.sh /tmp/aegon-android-dist
```
Produces `libaegon.so` (~1.5 MB), `libaegon_dsp_skel.so` (~120 KB), `aegon-cli`, `hvx_gemv_bench`, and `aegon.h`.

## Measured Benchmarks (Samsung S24 Ultra — Snapdragon 8 Gen 3, SELinux Enforcing)
All models below run **directly from HuggingFace `.gguf` files** with zero conversion step and zero proprietary vendor SDKs (`libaegon.so` = 1.5 MB, `libaegon_dsp_skel.so` = 156 KB):

### Adreno 750 Vulkan 1.3 Compute (DP4A + `Q8_G32` KV) vs Hexagon v75 4-HVX NPU (144-tok Prompt, `--temp 0`)
| Model (GGUF) | Size | Architecture | Adreno 750 Prefill (DP4A) | Adreno 750 Decode | Max Ctx Verified (`Q8_G32` KV) | Hexagon v75 Prefill | Hexagon v75 Decode |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| `Qwen3.5-2B-Q4_K_M.gguf` | 1.28 GB | 24L 3:1 Gated DeltaNet + GQA | **`103.12 tok/s`** | **`28.2–32.1 tok/s`** (**`45.44`** spec) | **`32,768`** (`34 MiB`/layer) | **`32.43 tok/s`** | **`14.45–15.38 tok/s`** |
| `Qwen3.5-4B-Q4_K_M.gguf` | 2.74 GB | 32L 3:1 Gated DeltaNet + GQA | **`50.63 tok/s`** | **`15.98–17.23 tok/s`** | **`32,768`** (`68 MiB`/layer) | **`14.35 tok/s`** | **`6.57–6.71 tok/s`** |
| `gemma-4-E4B-it-Q4_K_M.gguf` | 4.98 GB | 42L SWA+Full + PLE + KV-sharing | **`75.29 tok/s`** | **`11.19–13.87 tok/s`** (**`20.74`** spec) | **`8,192`** (`95.6 MiB` total) | **`10.24 tok/s`** | **`5.86–6.45 tok/s`** |
| `Qwen4-35B-A3B-Q2_K` (3-shard) | 26.1 GB | 40L 3:1 DeltaNet+GQA + 4-stream HC + 20B Engram + 256×Top-8 MoE (mixed `Q2_K`/`Q4_K`) + QSA Indexer + `Q8_G32` KV | **`3.68 tok/s`** | **`4.30 tok/s`** (*1.55 GB LRU, 12 GB phone*) | **`2,048–32,768`** (`Q8_G32` KV) | **`1.05 tok/s`** | **`1.38 tok/s`** (*8 MB VTCM*) |

### Bare-Metal Kernel Optimizations Verified Live
- **Adreno 750 Vulkan 1.3 Compute (16 `spirv-val`-verified shaders, `53.2 GB/s` DRAM)**:
  - All storage buffers strictly obey mobile `maxStorageBufferRange <= 128 MiB` (row-chunked `lm_head`, per-layer KV buffers, `<= 112 MiB` layer & MoE expert slabs) and `maxComputeWorkGroupCount <= 65535` (grid-stride row loops).
  - **Hardware INT8 DP4A (`vk_quant_act.comp` + `vk_q4_gemm_dp4a.comp`)**: Zero-SDK build-time SPIR-V 1.6 `OpSDotAccSat` (`PackedVectorFormat4x8Bit`) 4×4 tiled Q4×Q8 GEMM with automatic Vulkan 1.3 `shaderIntegerDotProduct` probing (graceful FP32 fallback on Vulkan 1.1 GPUs). Doubles Adreno 750 prefill across every model (`Qwen3.5-2B`: **`103.12 tok/s`** [3.52× baseline]; `Qwen3.5-4B`: **`50.63 tok/s`** [4.75×]; `Gemma 4 E4B`: **`75.29 tok/s`** [3.65×]).
  - **Live `Q8_G32` Quantized KV Cache (`vk_qknorm_rope_q8.comp` + `vk_attn_q8.comp`)**: Hardware `packSnorm4x8`/`unpackSnorm4x8` + `f16` per-32-group scales + zero-barrier `subgroupAdd` online FlashAttention. Compresses KV cache VRAM & bandwidth by **3.76×** (unlocking **32,768 context** on `Qwen3.5-2B/4B` and **8,192 context** on `Gemma 4 E4B` strictly under Adreno 750's 128 MiB SSBO cap).
  - `vk_q4_gemv.comp`: `uvec4` 128-bit coalesced loads, factored `-8*sum(x)`, zero-barrier `subgroupAdd` on 64-wide Adreno wavefronts.
  - `vk_q2k_gemv.comp` & `vk_q4k_gemv.comp`: 4-rows/WG × 16-lanes/row butterfly `subgroupShuffleXor` (zero barriers, zero shared memory on Adreno/Mali/NVIDIA, 100% lane utilization on MoE `down`) + parallel 8-expert batched MoE (`vk_hc_ops.comp` `mode=4`, cutting 34 → 4 barriers/layer) + high-QD `MADV_WILLNEED` multi-thread UFS 4.0 expert streaming (**`4.30 tok/s`** decode / **`3.68 tok/s`** prefill live on 12 GB S24 Ultra directly from 26.1 GB Split-GGUF, up from `2.58 / 1.53 tok/s`).
- **Hexagon v75 4-HVX NPU (`4× 128B HVX + 8 MB VTCM`, `1939 MHz`, zero Qualcomm SDK)**:
  - **Method 12** 8-token batched Qwen3.5 prefill with `hvx_accum_sb64_x4` / `tail2_x4` / `tail4_x4` (unpack Q4 weights & scales once across 4 tokens in HVX registers), 4-thread parallel quantization & fast-SiLU SwiGLU, in-place batched Conv1D, and L2-resident head-outer batched DeltaNet (**2.01× prefill speedup** on Qwen3.5-2B: `16.14 → 32.43 tok/s`; **1.92×** on Qwen3.5-4B: `7.49 → 14.35 tok/s`).
- **Auto backend routing**: `Hexagon NPU → Vulkan GPU → CPU oracle`.

### Milestone 4 — Lossless Adaptive Speculative Decoding (MTP / N-Gram) & Murmur Drop-In Pack
- **Deterministic Adaptive Speculative Verification (`crates/aegon-core/src/mtp.rs`, `qwen35_vk.rs`, `gemma4_vk.rs`, `aegon-abi`)**:
  - Zero-memory `< 2 µs` prompt/history `NgramDrafter` with **deterministic adaptive gating** (`draft_adaptive`): requires `n >= 3`-token matches by default (unlocking `n = 2` only when EWMA acceptance `>= 60%`), dynamically scales draft horizon `3 → 2 → 1` from integer EWMA (`α = 1/2`), and backs off with exponential cooldown (`8 → 16 → 32` normal steps) after consecutive misses so creative/open-ended prose suffers **zero regression**.
  - **Hardware DP4A Batched Verify (`forward_verify_batch`)**: Evaluates up to 4 draft tokens in a single Vulkan command buffer via INT8 DP4A `vk_q4_gemm_dp4a` (falling back to FP32 `vk_q4_gemm` on Vulkan 1.1), with O(1) zero-copy rollback on Gemma 4 and `< 1 ms` per-step DeltaNet GPU snapshot rollback on Qwen3.5 (`commit_verify`, zero layer replay).
  - Live Adreno 750 Vulkan results on S24 Ultra (`--temp 0`, 100% bit-exact identical output):
    - **`Qwen3.5-2B` grounded note extraction**: **`45.44 tok/s`** vs **`18.74 tok/s`** baseline (**2.42× decode speedup**, `61` tokens in `1.34 s` vs `3.26 s`).
    - **`Gemma 4 E4B` grounded note extraction**: **`20.74 tok/s`** vs **`11.19 tok/s`** baseline (**1.85× decode speedup**, `63` tokens in `3.04 s` vs `5.63 s`); open-ended essay `12.07` vs `12.69 tok/s` (`-4.9%`).
    - **`Qwen3.5-4B` open-ended prose**: **`17.23 tok/s`** (up from `12.75 tok/s` ungated, eliminating the `-20%` creative-prose penalty; transparent behind the unchanged C ABI, `AEGON_SPECULATIVE=0` disables for A/B testing).
- **Murmur Drop-In Integration Pack (`bindings/expo-aegon/`)**:
  - `src/murmurAdapter.ts`: Exact drop-in for Murmur's `MurmurEdgeLlmModule` (`llmLoad`, FIFO-queued `llmGenerate` with `onToken({ requestId, text })` & `firstTokenMs`, `llmCancel`, `llmRelease`, 60 s idle auto-release, `EdgeLlmErrorCode`).
  - `src/chatTemplate.ts`: Auto-detecting Gemma 4, Qwen3.5, Qwen4 MoE, and ChatML prompt formatter.
  - `plugin/withAegonAndroid.js`: Zero-SDK Expo config plugin replacing Murmur's QNN/LiteRT `.so` exclude workarounds (`libcdsprpc.so` + `expo.useLegacyPackaging=true`).

- **Milestone 0 (Hardware Probes & APK Sandbox Gate)**:
  - Verified unsigned CDSP PD execution from both `adb shell` and an unprivileged retail Android APK (`u:r:untrusted_app_34:s0`): 4× 128B HVX, 8 MB VTCM (`318.14 GB/s` 4T), Turbo clock `1939 MHz`, `RPC_POLL_QOS` RTT `62 µs`, Adreno 750 Vulkan 1.3 (`55.6 GB/s`, `1.78 TFLOP/s` FP32), ARM64 `i8mm` (`1.49 TOPS`).
- **Hexagon v75 Sustained Ceilings Achieved**:
  - Pure-HVX QF32 `Q4_G32` GEMV: up to **`25.81 GB/s`** sustained (`gate+up`, `lm_head`), `max_abs_diff = 0.000180` vs CPU oracle.
  - Static `remote_mem_map` DSP VAs: **`1.8–3.0 ms`** total FastRPC overhead per token across all slabs + state + `lm_head`.
  - Pure-HVX 4-thread Gated DeltaNet `[128×128]` recurrent state & 4-HVX QF32 GQA Attention (`1.3–3.7 ms`).
