# `aegon`

Standalone, zero-SDK, bare-metal on-edge LLM inference engine written in Rust + bare-metal C Hexagon DSP kernels + SPIR-V Vulkan Compute, exposing a tiny stable C ABI (`libaegon.so` / [include/aegon.h](include/aegon.h)).

## Key Principles
- **Zero proprietary vendor SDKs**: No Qualcomm Hexagon SDK, QNN, SNPE, LiteRT, `qaic`, or vendor AARs.
  - **Hexagon NPU**: DSP `.so` kernels compiled exclusively with upstream Apache-2.0 LLVM/Clang (`--target=hexagon-unknown-unknown-elf -mcpu=hexagonv75 -mhvx=v75 -mhvx-length=128b -fuse-ld=lld`) and invoked via `dlopen("libcdsprpc.so")` in an unsigned CDSP PD.
  - **Mobile GPU**: Raw `dlopen("libvulkan.so")` Vulkan Compute + SPIR-V (`glslc`).
  - **ARM64 CPU**: Pure Rust + NEON / `dotprod` (`sdot`) / `i8mm` (`smmla`) / `fp16` (`fcvt`).
- **Direct HuggingFace GGUF & `.aegon` v1 loading**: `aegon_model_load()` natively mmaps and executes HuggingFace `.gguf` files (`unsloth/gemma-4-E2B/E4B-it-GGUF`, `Qwen3.5-2B/4B`, `Qwen4-35B-A3B`, `Q4_K_M`, `Q4_0`, `Q5_K`, `Q6_K`, `Q8_0`, `Q2_K`, `Q3_K`, `BF16`, `F16`, `F32`) directly with zero conversion step, or optional on-device packed `.aegon` v1 archives (`aegon-pack`) for **2–6× faster cold loads**, **17–22% smaller disk footprints**, and **single-seek contiguous `Q2_G32` (2.5 bpw) MoE experts**.
- **Zero external Rust crate dependencies**: Entire workspace builds offline in ~4 seconds.

## Workspace Layout
- `crates/aegon-core`: Native GGUF v2/v3 parser (including multi-shard Split-GGUF) & block kernels, `.aegon` v1 container & streaming packer (`aegon_pack`), `Q4_G32` / `Q2_G32` SoA quantization, `PagedQ8KvCache` + `QsaIndexerState`, lossless speculative decoding (`mtp.rs`), BPE tokenizer (`AEGTOK1` & GGUF), sampler.
- `crates/aegon-cpu`: Persistent thread-pool CPU backend (bit-exact reference oracle + ARM64 `dotprod`/`fp16` fast path).
- `crates/aegon-hexagon`: Zero-SDK FastRPC host + persistent 4-HVX / 8 MB VTCM Hexagon v75 runtime (Gemma 4, Qwen3.5, and 100%-Hexagon Qwen4-35B-A3B mixed `Q2_K`/`Q4_K` MoE + LRU cache).
- `crates/aegon-vulkan`: Zero-SDK `dlopen("libvulkan.so")` Vulkan 1.1/1.2/1.3 Compute runtime + 26 `spirv-val`-verified SPIR-V shaders + persistent on-disk `VkPipelineCache` (Adreno 750, MediaTek Mali-G710, and desktop GPUs) supporting Gemma 4 (E2B double-wide MLP & E4B, zero-collision 2D-batched sliding-window KV ring), Qwen3.5 (coalesced low-LDS `BK=64` tiled DP4A `PREFILL_BATCH=128` + batched DeltaNet prefill), fused norm/residual/PLE barrier fusion + `gate+up+GeGLU/SiLU` decode, and Qwen4-35B-A3B MoE (`Q2_K`/`Q4_K` GGUF & contiguous `Q2_G32` `.aegon` with async GPU+UFS miss pipelining + fused `Q2_G32` GLU).
- `dsp/aegon_dsp`: Bare-metal Hexagon v75 C kernels (4 persistent HVX threads, 8 MB VTCM, Deal-Then-Add `Q4_G32` GEMV + `B=32` `2×4` prefill GEMM up to `283.9 GOPS`, fused `gate+up+SiLU/GeLU+quant`, pure-HVX `Q2_G32`/`Q2_K`/`Q4_K`, batched Gemma 4 & Qwen3.5 prefill, DeltaNet/GQA, 4T MoE).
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
Produces `libaegon.so` (~1.8 MB), `libaegon_dsp_skel.so` (~241 KB), `aegon-cli`, `hvx_gemv_bench`, and `aegon.h`.

## Measured Benchmarks (Samsung S24 Ultra — Snapdragon 8 Gen 3, SELinux Enforcing)
All models below run **directly from HuggingFace `.gguf` files** or on-device packed `.aegon` v1 archives with zero proprietary vendor SDKs (`libaegon.so` = 1.8 MB, `libaegon_dsp_skel.so` = 241 KB):

### Adreno 750 Vulkan 1.3 Compute (32×32 Tiled DP4A + `Q8_G32` KV + `VkPipelineCache`) vs Hexagon v75 4-HVX NPU & Speed References (`--temp 0`)
| Engine / Model | Size (GGUF → Packed) | Load | Architecture / Stack | Prefill (Encoding) | Decode (Writing) | Max Ctx | Notes |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :--- |
| **`aegon` — `Gemma 4 E2B`** (Adreno 750 / Hexagon v75) | 3.11 → **2.43 GB** | **2.02 s** / **0.55–1.38 s** | 35L SWA+Full + double-wide MLP + PLE (zero-SDK Vulkan / HVX) | **`600.9–626.0`** / **`111.8–117.3 tok/s`** | **`22.49–22.76`** / **`13.67 tok/s`** | **`8,192+`** (`Q8_G32`) | Matches OpenCL GPU (`617–715`) zero-SDK; HVX prefill **3.31×**; exact `ORION-9472` @ 1.2K |
| **`aegon` — `Qwen3.5-2B`** (Adreno 750 / Hexagon v75) | 1.28 → **1.00 GB** | 5.7–9.3 s → **0.38–1.54 s** | 24L 3:1 DeltaNet + GQA (zero-SDK Vulkan / HVX) | **`239.50`** / **`68.9–76.2 tok/s`** | **`33.96–36.4`** (`45.44` spec) / **`18.55 tok/s`** | **`32,768`** (`Q8_G32`) | HVX prefill **2.35×**, decode **+28%**; exact `ORION-9472` @ 1.4K |
| **`aegon` — `Qwen3.5-4B`** (Adreno 750 / Hexagon v75) | 2.74 GB | — | 32L 3:1 DeltaNet + GQA (zero-SDK Vulkan / HVX) | **`99.05`** / **`28.6–35.4 tok/s`** | **`15.6–17.2`** / **`8.36 tok/s`** | **`32,768`** (`Q8_G32`) | HVX prefill **2.46×**, decode **+27%**; exact `ORION-9472` @ 1.4K |
| **`aegon` — `Gemma 4 E4B`** (Adreno 750 / Hexagon v75) | 4.98 → **3.92 GB** | 11.2–14.6 s → **3.68–6.51 s** | 42L SWA+Full + PLE + KV-share (zero-SDK Vulkan / HVX) | **`216.29`** / **`39.3–44.9 tok/s`** | **`11.8–14.0`** (`20.74` spec) / **`7.10 tok/s`** | **`8,192`** (`Q8_G32`) | HVX prefill **4.38×**, decode **+21%**; exact `ORION-9472` @ 1.3K |
| **`aegon` — `Qwen4-35B-A3B`** (+20B Engram, Vulkan / HVX) | 26.10 → **21.67 GB** | 7.0–7.7 s → **2.11–3.43 s** | 40L DeltaNet+GQA + 4-HC + 20B Engram + 256×Top-8 MoE (`Q2_G32`) | **`4.86`** / **`3.24 tok/s`** | **`5.09–5.23`** / **`3.98 tok/s`** | **`2,048–32,768`** | HVX `.aegon` `Q2_G32` **3.09×** prefill / **2.88×** decode; 1.55 GiB LRU on 12 GB phone |
| *Ref: Murmur Chat — `Gemma 4 E2B` (QNN 2.52 NPU)* | *2.30 GB (`.litertlm`)* | *`0.98 s`* | *LiteRT-LM 0.20.1 + Qualcomm QNN 2.52 HTP (closed HMX)* | ***`1,118–6,176 tok/s`*** | ***`42–51 tok/s`*** | *`4,096` (`int8`)* | *Same S24 Ultra; SM8650-only AOT binary; `0.5–1.1 GB` PSS* |
| *Ref: Murmur Chat — `Gemma 4 E2B` (LiteRT-LM OpenCL GPU)* | *2.30 GB (`.litertlm`)* | *—* | *LiteRT-LM 0.20.1 OpenCL FP16 GPU* | ***`617–715 tok/s`*** | ***`22–33 tok/s`*** | *`4,096–24,576`* | *Same S24 Ultra; FP16 GPU (2/12 number-copying misses)* |
| *Ref: North Star — `Qwen4-35B-A3B` (@redp314)* | *~2.39 bpw trunk* | *—* | *Bare-metal C on Galaxy Z Fold 8 Hexagon v81 NPU (8 MB VTCM)* | ***`up to 675 tok/s`*** | ***`29–35` (`38.5–51.7` MTP)*** | *`64K–128K`* | *Hexagon v81 reference ceiling* |

### Bare-Metal Kernel Optimizations Verified Live
- **Adreno 750 Vulkan 1.3 Compute (26 `spirv-val`-verified shaders, persistent `VkPipelineCache`, `53.2 GB/s` DRAM)**:
  - All storage buffers strictly obey mobile `maxStorageBufferRange <= 128 MiB` (row-chunked `lm_head`, per-layer KV buffers, `<= 112 MiB` layer & MoE expert slabs) and `maxComputeWorkGroupCount <= 65535` (grid-stride row loops).
  - **Coalesced Low-LDS Register-Blocked `BK=64` INT8 DP4A (`vk_q4_gemm_dp4a_tiled.comp`) + Zero-LDS `vk_quant_act` + `PREFILL_BATCH=128`**: Zero-SDK SPIR-V 1.6 `OpSDotAccSat` with non-divergent 64B cache-line activation / 32B weight cooperative loads, bank-conflict-free slice-major `uvec2` shared memory (`4,864 B` LDS, **2.5× less LDS traffic**, `<= 44` regs, 8:1 DP4A-to-FP32 ratio), zero-LDS `subgroupShuffleXor` activation quantizer (`vk_quant_act.comp`), 2D strided `vk_act_mul` (`128 → 1` PLE dispatches), 2D `gy=batch` `vk_qknorm_rope_q8`/`vk_attn_q8`, and `sliding_window + 128` zero-collision ring buffers. Pushes Adreno 750 prefill to **`626.01 tok/s`** (`600.89 tok/s` at 1K context, **2.02×** faster) on `Gemma 4 E2B` — matching LiteRT-LM OpenCL GPU (`617–715 tok/s`) with zero vendor SDKs — **`239.50 tok/s`** on `Qwen3.5-2B` (**1.78×**), **`99.05 tok/s`** on `Qwen3.5-4B` (**1.55×**), and **`216.29 tok/s`** on `Gemma 4 E4B` (**2.20×**).
  - **Fused Norm/Residual/Scalar/PLE Barriers (`vk_rmsnorm_fuse.comp`) + Fused `gate+up+GeGLU/SiLU` Decode (`vk_q4_gemv_glu.comp`) + Zero-LDS `ple_proj` (`vk_q4_gemv_flat.comp`)**: Collapses post-norm + residual add + layer scalar + next pre-norm into 1 dispatch (cutting Gemma 4 decode barriers `18 → 11`/layer = **~245 fewer full-GPU barriers/token** on E2B, **~294** on E4B, and **48–64** on Qwen3.5), fuses `gelu_tanh * ple` into `vk_q4_gemv`, eliminates per-dispatch heap allocs, and boosts `ple_proj` (`cols=256`) lane utilization 8× (`12.5% → 100%`) with zero LDS/barriers (`Gemma 4 E2B` decode **`22.49–22.76 tok/s`**).
  - **Direct `.gguf` → `.aegon` v1 Packing (`aegon-pack`) + Persistent `VkPipelineCache`**: Zero-conversion on-device streaming packer for Gemma 4 (E2B double-wide MLP & E4B, stripping unused vision/audio), Qwen3.5, and Qwen4-35B-A3B (`Q2_G32` 2.5 bpw contiguous `gate+up+down` per-expert layout: **1 UFS read instead of 3 random seeks**, `+30.8%` more cached experts in the same `1.55 GiB` RAM, **`26.1 → 21.67 GB`** packed on-device in `119.8 s`, load **`7.0–7.7 s → 3.50 s`**, **`4.28 tok/s`** prefill / **`4.53 tok/s`** decode via `vk_q2g32_gemv.comp`). On-disk `VkPipelineCache` (`AEGON_VK_CACHE_PATH`) cuts Adreno 750 startup shader compilation by `1.64 s` (`Qwen3.5-2B.aegon` warm load **`1.54 s`**).
  - **Live `Q8_G32` Quantized KV Cache (`vk_qknorm_rope_q8.comp` + `vk_attn_q8.comp`)**: Hardware `packSnorm4x8`/`unpackSnorm4x8` + `f16` per-32-group scales + zero-barrier `subgroupAdd` online FlashAttention. Compresses KV cache VRAM & bandwidth by **3.76×** (unlocking **32,768 context** on `Qwen3.5-2B/4B` and **8,192 context** on `Gemma 4 E4B` strictly under Adreno 750's 128 MiB SSBO cap).
  - `vk_q4_gemv.comp`: `uvec4` 128-bit coalesced loads, factored `-8*sum(x)`, zero-barrier `subgroupAdd` on 64-wide Adreno wavefronts.
  - `vk_q2g32_gemv_glu.comp`, `vk_q2g32_gemv.comp`, `vk_q2k_gemv.comp`, & `vk_q4k_gemv.comp`: 64-lane `uvec2` fused `gate+up+SiLU` (`8×` activation reuse, eliminates 360 dispatches & 40 barriers/token), 16-row/WG `uvec2` `down` (`4×` reuse, zero barriers), fused MoE reduction + 4-stream HC injection (`vk_hc_ops.comp` `mode=5`), and async GPU+UFS miss pipelining (`submit_async` runs Shared Expert + all hit experts concurrently with multi-thread `MADV_WILLNEED` + copy of missed experts, lifting `Qwen4-35B-A3B.aegon` to **`4.86 tok/s`** prefill / **`5.23 tok/s`** decode on S24 Ultra and **`20.62 tok/s`** on RTX 3090).
- **Hexagon v75 4-HVX NPU (`4× 128B HVX + 8 MB VTCM`, `1939 MHz`, zero Qualcomm SDK — upstream Apache-2.0 LLVM 23.1.8)**:
  - **Deal-Then-Add HVX Decode + Fused `gate+up+SiLU/GeLU+quant` (`JOB_KIND_GEMV_GLU_QUANT`)**: Replaced `vror` reduction chains with `Q6_W_vdeal_VVR` (`-77% to -90% vror`, `0` inner-loop spills, `0` SimplifyCFG align-1 `valign(r)` downgrades), fixed `HAP_power_set_mips_bw` ABI (`bwBytePerSec=60 GB/s` at `+24` + `HAP_power_set_apptype`), fixed `l2fetch_1d` + added 2D `l2fetch_2d`, packed `soa_256` 4 rows/iter (`~25 pkts/4-row`), and fused `gate+up+SiLU/GeLU+quant` with 64-row cross-handoff `l2fetch` and race-free ping-pong L2 banks. Lifted decode to **`13.67 tok/s`** on `Gemma 4 E2B` (**+36.4%**), **`18.55 tok/s`** on `Qwen3.5-2B` (**+28%**), **`8.36 tok/s`** on `Qwen3.5-4B` (**+27%**), and **`7.10 tok/s`** on `Gemma 4 E4B` (**+21%**).
  - **`B=32` `2×4` Deal-Then-Add Prefill GEMM (`283.9 GOPS`) + Method 13 Gemma 4 & Method 12 Qwen3.5 Batched Prefill**: Bank-staggered interleaved VTCM (`XB_LOHI_STRIDE_BYTES=10368`), `2×4` register-blocked `Q4_G32` GEMM (halving VTCM bandwidth), 17-op transposed `hvx_reduce4_qf32_store`, pure-HVX QF32 `hvx_expf_fast`/`hvx_sigmoid_fast`/`hvx_silu_fast`/`hvx_gelu_tanh`/`hvx_rcpf_fast` (`0` libc math `@plt` calls), zero-extract `valign` VTCM quantization, 4T fused `JOB_KIND_NORM_FUSE_B` / `JOB_KIND_F32_GEMM_AB_B` / `JOB_KIND_QKV_NORM_ROPE_B` + HVX `hvx_rope_head`, 32-ch HVX `Conv1D+SiLU`, and read-only Pass 1 DeltaNet (`-50%` 64 KB state writes). Lifted prefill to **`117.34 tok/s`** (`111.83` @ 1.2K) on `Gemma 4 E2B` (**3.31×**), **`76.23 tok/s`** (`68.93` @ 1.4K) on `Qwen3.5-2B` (**2.35×**), **`35.36 tok/s`** (`28.60` @ 1.4K) on `Qwen3.5-4B` (**2.46×**), and **`44.87 tok/s`** (`39.26` @ 1.3K) on `Gemma 4 E4B` (**4.38×**).
  - **Pure-HVX `Q2_G32` MoE (`JOB_KIND_Q2G32_EXPERTS`) + 4T Qwen4 Router / HC-Mix / Parallel UFS Miss Loads**: Fixed `memmove@plt` loop-idiom trap, added 2-row interleaved `Q2_G32` HVX kernel (`18.60 GB/s`, `max_abs_diff=0.000258`), 4T `JOB_KIND_F32_GEMV` & `JOB_KIND_HC_SIGMOID_MIX` (killing `655K` libc `expf`/tok), 6-slab (`1.5 GiB`) static LRU cache, and 4-thread parallel `MADV_WILLNEED` + memcpy on misses. Lifted `Qwen4-35B-A3B.aegon` Hexagon throughput **~3×**: **`1.05 → 3.24 tok/s`** prefill and **`1.38 → 3.98 tok/s`** decode.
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
  - Pure-HVX QF32 `Q4_G32` GEMV: up to **`25.71–25.81 GB/s`** sustained (`gate+up`, `lm_head`), `max_abs_diff = 0.000180` vs CPU oracle; `B=32` `2×4` `Q4_G32` prefill GEMM: **`283.9 GOPS`** (`[10240×2560]`, `max_diff = 0.000180`); pure-HVX `Q2_G32` GEMV: **`18.60 GB/s`** (`[512×2048]`, `max_abs_diff = 0.000258`).
  - Static `remote_mem_map` DSP VAs: **`1.8–3.0 ms`** total FastRPC overhead per token across all slabs + state + `lm_head`.
  - Pure-HVX 4-thread Gated DeltaNet `[128×128]` recurrent state & 4-HVX QF32 GQA Attention (`1.3–3.7 ms`).
