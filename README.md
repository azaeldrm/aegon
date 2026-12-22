# `aegon`

Standalone, zero-SDK, bare-metal on-edge LLM inference engine written in Rust + bare-metal C Hexagon DSP kernels + SPIR-V Vulkan Compute, exposing a tiny stable C ABI (`libaegon.so` / [include/aegon.h](include/aegon.h)).

## Key Principles
- **Zero proprietary vendor SDKs**: No Qualcomm Hexagon SDK, QNN, SNPE, LiteRT, `qaic`, or vendor AARs.
  - **Hexagon NPU**: DSP `.so` kernels compiled exclusively with upstream Apache-2.0 LLVM/Clang (`--target=hexagon-unknown-unknown-elf -mcpu=hexagonv75 -mhvx=v75 -mhvx-length=128b -fuse-ld=lld`) and invoked via `dlopen("libcdsprpc.so")` in an unsigned CDSP PD.
  - **Mobile GPU**: Raw `dlopen("libvulkan.so")` Vulkan Compute + SPIR-V (`glslc`).
  - **ARM64 CPU**: Pure Rust + NEON / `dotprod` (`sdot`) / `i8mm` (`smmla`) / `fp16` (`fcvt`).
- **Direct HuggingFace GGUF & `.aegon` v1 loading**: `aegon_model_load()` natively mmaps and executes HuggingFace `.gguf` files (`unsloth/gemma-4-E2B/E4B-it-GGUF`, `Qwen3.5-2B/4B`, `Qwen4-35B-A3B`, `Q4_K_M`, `Q4_0`, `Q5_K`, `Q6_K`, `Q8_0`, `Q2_K`, `Q3_K`, `BF16`, `F16`, `F32`) directly with zero conversion step, or optional on-device packed `.aegon` v1 archives (`aegon-pack --profile q4|q3_m|q3_s`) for **2–6× faster cold loads**, **17–28% smaller disk footprints** (including MSE-clipped planar `Q3_G32` 3.5 bpw mixed-precision trunks), and **single-seek contiguous `Q2_G32` (2.5 bpw) MoE experts**.
- **Zero external Rust crate dependencies**: Entire workspace builds offline in ~4 seconds.

## Quickstart
Want to use Aegon in your own app? **[docs/quickstart.md](docs/quickstart.md)** has copy-paste examples for:
- **Android (Kotlin/Java):** the `dev.aegoninfer:aegon-android` `.aar` (`android/aegon-sdk/`, built with `./scripts/build-aar.sh`). It extracts the Hexagon DSP skeleton for you.
- **C/C++:** the `aegon-native-android-arm64-<ver>.tar.gz` bundle (`libaegon.so`, DSP skeleton, `aegon.h`, `aegon-cli`, `aegon-pack`).
- **Expo / React Native:** [`bindings/expo-aegon`](bindings/expo-aegon/).
- **CLI:** `aegon-cli` / `aegon-pack` on a phone over adb, or built for Linux.

Tagged releases (`v*`) build all of these with [`.github/workflows/release-apk.yml`](.github/workflows/release-apk.yml) and `./scripts/package-release.sh`.

## Workspace Layout
- `crates/aegon-core`: Native GGUF v2/v3 parser (including multi-shard Split-GGUF) & block kernels, `.aegon` v1 container & streaming packer (`aegon_pack`), `Q4_G32` / `Q2_G32` SoA quantization, `PagedQ8KvCache` + `QsaIndexerState`, lossless speculative decoding (`mtp.rs`), BPE tokenizer (`AEGTOK1` & GGUF), sampler.
- `crates/aegon-cpu`: Persistent thread-pool CPU backend (bit-exact reference oracle + ARM64 `dotprod`/`fp16` fast path).
- `crates/aegon-hexagon`: Zero-SDK FastRPC host + persistent 4-HVX / 8 MB VTCM Hexagon v75 runtime (Gemma 4, Qwen3.5, and 100%-Hexagon Qwen4-35B-A3B mixed `Q2_K`/`Q4_K` MoE + LRU cache).
- `crates/aegon-vulkan`: Zero-SDK `dlopen("libvulkan.so")` Vulkan 1.1/1.2/1.3 Compute runtime + 30 `spirv-val`-verified SPIR-V shaders + persistent on-disk `VkPipelineCache` (Adreno 750, MediaTek Mali-G710, and desktop GPUs) supporting Gemma 4 (E2B double-wide MLP & E4B, zero-collision 2D-batched sliding-window KV ring), Qwen3.5 (coalesced low-LDS `BK=64` tiled DP4A `PREFILL_BATCH=128` + batched DeltaNet prefill), SWAR `unpackUnorm4x8` `Q3_G32` decode/GLU + `4×4`/`32×32` INT8 DP4A GEMM, fused norm/residual/PLE barrier fusion + `gate+up+GeGLU/SiLU` decode, and Qwen4-35B-A3B MoE (`Q2_K`/`Q4_K` GGUF & contiguous `Q2_G32` `.aegon` with async GPU+UFS miss pipelining + fused `Q2_G32` GLU).
- `dsp/aegon_dsp`: Bare-metal Hexagon v75 C kernels (4 persistent HVX threads, 8 MB VTCM, Deal-Then-Add `Q4_G32` GEMV + `B=32` `2×4` prefill GEMM up to `283.9 GOPS`, zero-shuffle native FP16 `Vhf` head-major GQA KV cache + lockstep multi-head reuse, fused 4-thread decode norm/residual/quant + `gate+up+SiLU/GeLU+quant`, pure-HVX `Q2_G32`/`Q2_K`/`Q4_K`, async DSP+UFS overlap + `B=16` batched expert-grouped MoE prefill).
- `crates/aegon-abi`: Stable C ABI (`libaegon.so`, including on-device streaming `.gguf` → `.aegon` packing via `aegon_pack_file()`) and `aegon-cli`.
- `crates/aegon-probe`: Milestone 0 hardware capability & ceiling probes (Hexagon, Vulkan, CPU, Android APK sandbox).
- `bindings/expo-aegon`: Standalone Android / Expo native module (TypeScript + Kotlin + JNI) bundling `libaegon.so` + `assets/dsp/libaegon_dsp_skel.so`, including a drop-in Murmur `MurmurEdgeLlm` adapter (`createMurmurAegonAdapter`), Gemma 4 / Qwen3.5 / Qwen4 chat templates, and zero-SDK Expo config plugin (`plugin/withAegonAndroid.js`).

## Image input
Gemma 4 E2B/E4B and Qwen3.5 2B/4B can read images. The vision encoder is packed into the same `.aegon` file as the text model:
```bash
aegon-pack gemma-4-E2B-it-Q4_K_M.gguf gemma-4-E2B.aegon --mmproj mmproj-F16.gguf
aegon-cli gemma-4-E2B.aegon "What does this say?" --image photo.ppm --backend vulkan
```
- `--image` takes a binary PPM and can be repeated; `--image-tokens N` limits the detail per image (default: 280 tokens for Gemma 4, 1024 for Qwen3.5).
- In C, put `AEGON_IMAGE_MARKER` in the prompt where each image goes and call `aegon_generate_multimodal()` with RGB pixels (see `include/aegon.h`). Files without a vision encoder keep working as text-only models.
- The encoder runs on the GPU for the Vulkan, Hexagon and Hybrid backends, and on the CPU for the CPU backend or if the GPU can't be used. It loads on the first image, so text-only chats don't pay for it.
- The encoders are checked layer by layer against Hugging Face's own model code (`crates/aegon-cpu/tests/vision_reference.rs`, `crates/aegon-vulkan/tests/vision_parity.rs`).

## Toolchain Setup
```bash
./scripts/setup-toolchain.sh
```
Installs upstream LLVM 23.1.8 (with Hexagon backend) into `.toolchain/llvm` (gitignored).

## Build for Android (ARM64 + Hexagon v75)
```bash
./scripts/build-android.sh /tmp/aegon-android-dist
```
Produces `libaegon.so` (~1.9 MB), `libaegon_dsp_skel.so` (~306 KB), `aegon-cli`, `hvx_gemv_bench`, and `aegon.h`.

## Running Workspace Tests
Run the full workspace suite in parallel across available Vulkan GPUs (one test process per GPU via `AEGON_VK_DEVICE`) and CPU cores, enforcing 0 compiler warnings:
```bash
./scripts/test-all.py --full    # default; runs every test (use before commits)
./scripts/test-all.py --quick   # skips slow pure-CPU self-tests when CPU oracle sources match last --full pass
```
- **Stored CPU reference cache**: GPU and Hexagon-sim parity tests cache CPU-oracle reference outputs under `.local/test-ref-cache/` (override with `AEGON_TEST_REF_DIR`), keyed by model identity, inputs, and a build-time hash of `aegon-cpu` + `aegon-core` sources (`crates/aegon-cpu/build.rs`). Any source or input change automatically recomputes on CPU.
- **Cache controls**: `AEGON_TEST_REF=recompute` (or `--recompute`) forces fresh CPU recomputation and overwrites cached entries; `AEGON_TEST_REF=off` (or `--no-ref-cache`) disables the cache completely.
- **Options**: `--gpus 0,1`, `--cpu-cores N`, `--log-dir PATH`. Per-binary logs are written under `<target>/test-all-logs/`.

## Measured Benchmarks (Samsung S24 Ultra — Snapdragon 8 Gen 3, SELinux Enforcing)
Full commit-by-commit benchmark evolution is tracked in [BENCHMARKS.md](BENCHMARKS.md). All models below run **directly from HuggingFace `.gguf` files** or on-device packed `.aegon` v1 archives with zero proprietary vendor SDKs (`libaegon.so` = 2.1 MB, `libaegon_dsp_skel.so` = 399 KB):

### Adreno 750 Vulkan 1.3 Compute (32×32 Tiled DP4A + `Q8_G32` KV + `VkPipelineCache`) vs Hexagon v75 4-HVX NPU & Speed References (`--temp 0`)
| Engine / Model | Size (GGUF → Packed) | Load | Architecture / Stack | Prefill (Encoding) | Decode (Writing) | Max Ctx | Notes |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :--- |
| **`aegon` — `Gemma 4 E2B`** (Adreno 750 / Hexagon v75) | 3.11 → **2.43 / 2.27 GB** | **1.42 s** / **0.44–0.62 s** | 35L SWA+Full + double-wide MLP + PLE (`Q4` & `Q3_G32` `q3_m` Vulkan / HVX FP16 KV) | **`525.7–626.0`** / **`139.4–150.5 tok/s`** | **`22.76`** (**`32.60`** `q3_m` spec) / **`14.40`** (**`29.03`** `q3_m` spec) | **`8,192+`** (`Q8_G32` / `FP16`) | `q3_m` HVX spec **29.03** (+9.3% vs Q4); Vk spec **32.60** (matches OpenCL GPU!); exact `ORION-9472` |
| **`aegon` — `Qwen3.5-2B`** (Adreno 750 / Hexagon v75) | 1.28 → **1.00 / 0.91 GB** | 5.7–9.3 s → **0.32–1.17 s** | 24L 3:1 DeltaNet + GQA (`Q4` & `Q3_G32` `q3_m` Vulkan / HVX FP16 KV) | **`194.0–239.5`** / **`76.9–77.3 tok/s`** | **`33.7–36.4`** (**`48.99`** `q3_m` spec) / **`19.72`** (**`37.07`** `q3_m` spec) | **`32,768`** (`Q8_G32` / `FP16`) | `q3_m` Vk spec **48.99** (new record!); HVX spec **37.07** (+26.6% vs Q4); exact `ORION-9472` |
| **`aegon` — `Qwen3.5-4B`** (Adreno 750 / Hexagon v75) | 2.74 → **1.99 GB** (`q3_m`) | 9.59 s → **3.18–3.54 s** | 32L 3:1 DeltaNet + GQA (`Q4` & `Q3_G32` `q3_m` Vulkan / HVX FP16 KV) | **`99.05`** / **`30.5–35.4 tok/s`** | **`15.6–17.2`** (**`18.62`** `q3_m` spec) / **`8.25–8.36`** (**`16.99`** `q3_m` spec) | **`32,768`** (`Q8_G32` / `FP16`) | `q3_m` **28% smaller**, new Vk (`18.62`) & HVX (`16.99`) spec records; exact `ORION-9472` @ 1.4K |
| **`aegon` — `Gemma 4 E4B`** (Adreno 750 / Hexagon v75) | 4.98 → **3.92 / 3.56 GB** | 11.2–14.6 s → **0.96–4.01 s** | 42L SWA+Full + PLE + KV-share (`Q4` & `Q3_G32` `q3_m`/`q3_s` Vulkan / HVX FP16 KV) | **`181.2–216.3`** / **`44.0–48.4 tok/s`** | **`14.0`** (**`22.13`** `q3_m` spec) / **`7.20`** (**`16.72`** `q3_m` spec) | **`8,192`** (`Q8_G32` / `FP16`) | `q3_m` sets new Vk (**22.13**) & HVX (**16.72**) records; exact `ORION-9472` @ 1.26K |
| **`aegon` — `Qwen4-35B-A3B`** (+20B Engram, Vulkan / HVX) | 26.10 → **21.67 GB** | 7.0–7.7 s → **1.70–3.43 s** | 40L DeltaNet+GQA + 4-HC + 20B Engram + 256×Top-8 MoE (`Q2_G32` + async UFS + `B=16` grouped) | **`4.86`** / **`5.19–5.35 tok/s`** | **`5.09–5.23`** / **`4.04 tok/s`** | **`2,048–32,768`** | HVX prefill **5.10×** (**beats Vulkan `4.86`!**), decode **2.93×**; 2,168-slot LRU; exact `ORION-9472` |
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
  - **Zero-Shuffle Native FP16 (`Vhf`) Head-Major KV Cache + GQA Lockstep Reuse (`hvx_attn_gqa_fp16`) & Fused 4-Thread Decode (`JOB_KIND_NORM_RES_QUANT`)**: Stores K/V in contiguous head-major `[n_kv][cap][hd]` FP16 via `Q6_Vhf_equals_Wqf32` (halving KV RAM) and runs lockstep 2×–4× GQA Q-head reuse via `Q6_Wqf32_vmpy_VhfVhf` (`0` shuffles, `0` spills in `hd=256`/P*V, `2^14` softmax FTZ safeguard -> `max_abs_diff = 0.000066–0.000286` vs FP32, `0.173–0.326 ms` @ `L=1024`), plus 1-barrier fused decode post-norm+residual+scalar+pre-norm+quant. Lifted 1.26K–1.4K context prefill to **`137.57 tok/s`** on `Gemma 4 E2B` (**3.88×**), **`75.69 tok/s`** on `Qwen3.5-2B` (flat vs 24 tok), **`47.43 tok/s`** on `Gemma 4 E4B` (**4.63×**), and **`32.36 tok/s`** on `Qwen3.5-4B`, while boosting 1.26K–1.4K context decode by **+4–16%** (`11.11 → 12.93 tok/s` on E2B, `6.11 → 6.61` on E4B, `7.27 → 7.89` on Qwen3.5-4B).
  - **Pure-HVX `Q2_G32` MoE + Async DSP+UFS Overlap (`Method 14/15`) + `B=16` Batched Expert-Grouped Prefill (`Method 16`)**: Fixed `memmove@plt` loop-idiom trap, added 2-row interleaved `Q2_G32` HVX kernel (`20.26 GB/s`, `max_abs_diff=0.000258`), 4T `JOB_KIND_F32_GEMV` & `JOB_KIND_HC_SIGMOID_MIX` (killing `655K` libc `expf`/tok), 8-slab (`2.0 GiB`, `2,168`-slot) graceful LRU cache, concurrent Method 14 hit-expert DSP + 4-thread ARM64 UFS miss loading (for `n_misses >= 2 && n_hits >= 4`), and `B=16` batched trunk + expert-grouped `Q2_G32` prefill with double-buffered UFS chunks. Lifted `Qwen4-35B-A3B.aegon` Hexagon throughput to **`5.19–5.35 tok/s`** prefill (**5.10×**, surpassing Adreno 750 Vulkan's `4.86 tok/s`!) and **`4.04 tok/s`** decode (**2.93×**) with exact `ORION-9472` retrieval.
  - **Hardware User-DMA Decode, on by default (`AEGON_HVX_UDMA`)**: Hexagon v75 User DMA is self-probed at init and streams single-token decode weights (`Q4_G32`/`Q3_G32`/`Q2_G32` GEMV + fused `gate+up+GLU+quant`) and batched `Q4_G32`/`Q3_G32` GEMMs (speculative verify and Hexagon prefill, `B=2..32`), for matrices ≥ 1.5M weights, into VTCM ping-pong tiles via DDR-resident descriptors with `src_bypass=1`. Set `AEGON_HVX_UDMA=0` to opt out to the `l2fetch` path, or `AEGON_HVX_UDMA=2` for `src_bypass=0`; a failed probe falls back to `l2fetch` automatically.
- **Auto backend routing**: `Hexagon NPU → Vulkan GPU → CPU oracle`.
- **Smooth screen during GPU work (`AEGON_VK_GLOBAL_PRIORITY`)**: on Android the Vulkan queue runs at low system priority, so the phone keeps drawing at full rate while the model computes. `default` turns this off, `medium` asks for normal priority explicitly; other systems use `default`.
- **Hybrid Backend (`AEGON_BACKEND_HYBRID = 4` / `aegon-cli --backend hybrid`)**: Pairs Adreno Vulkan Compute batched prefill with Hexagon v75 4-HVX decode (including adaptive speculative verification on Hexagon) over the direct `Q8_G32` head-major KV / FP32 recurrent state handoff seam (`crates/aegon-core/src/handoff.rs`, with FP16 fallback when `AEGON_HEX_KV=fp`). Supported for Gemma 4, Qwen3.5 and Qwen4 MoE. Qwen4 MoE runs in stages (Vulkan is released before Hexagon loads) and is currently slower than plain `--backend hexagon`, which stays the recommended backend for it. If GPU prefill fails on a Gemma 4 or Qwen3.5 session, it continues on Hexagon; context length is capped consistently at `min(vulkan_max_ctx, hexagon_max_ctx)`, where the Hexagon limit is computed per model from the DSP address space.
  - `AEGON_HYBRID_KEEP_VK` (default `1`): `1` keeps the Vulkan model + session resident for fast multi-turn prefills (resyncing Hexagon → Vulkan before long follow-ups); `0` drops the Vulkan session, staging buffers, and Vulkan weight slabs (when unshared by other sessions) right after the first prefill + handoff to minimize RSS, running subsequent turns on Hexagon.
  - `AEGON_HYBRID_PREFILL_MIN_TOKENS` (default `32`): Prefill chunks shorter than this threshold execute directly on Hexagon without incurring a state handoff.
  - Measured on S24 Ultra (`q3_m`, ~1.5K-token needle): Gemma 4 E2B peak RSS `2.35 GB` with both backends resident, `1.17 GB` after `KEEP_VK=0` release; E4B `2.74 GB` / `0.55 GB`; Qwen3.5-2B `2.05 GB` / `1.02 GB`; Qwen3.5-4B `3.49 GB` (see `BENCHMARKS.md` §2b).
  - `aegon-cli --followup "TEXT"` (repeatable) continues the same session with another user turn, for multi-turn testing.
  - `AEGON_HYBRID_GPU_HANDOFF` (default `1`): convert KV state with Vulkan compute shaders (6–33 ms per handoff at ~1.4K tokens); `0` uses the CPU path.
  - `AEGON_HYBRID_VERBOSE` (default `0`): Set to `1` to log each handoff direction, positions, payload size (bytes / MiB), export/import latency (ms), short-prefill bypasses, and `KEEP_VK=0` releases to `stderr`.
  - Peak RSS (`VmHWM`) and current RSS (`VmRSS`) are read from `/proc/self/status` and printed in `aegon-cli` stats (`--stats`).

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
  - Pure-HVX QF32 `Q4_G32` GEMV: up to **`25.71–25.81 GB/s`** sustained (`gate+up`, `lm_head`), `max_abs_diff = 0.000180` vs CPU oracle; `B=32` `2×4` `Q4_G32` prefill GEMM: **`283.9 GOPS`** (`[10240×2560]`, `max_diff = 0.000180`); pure-HVX `Q2_G32` GEMV: **`20.26 GB/s`** (`[512×2048]`, `max_abs_diff = 0.000258`); Zero-Shuffle FP16 `Vhf` GQA Attention (`L=1024`): **`0.173–0.326 ms`** (`max_abs_diff = 0.000066–0.000286`).
  - Static `remote_mem_map` DSP VAs: **`1.8–3.0 ms`** total FastRPC overhead per token across all slabs + state + `lm_head`.
  - Pure-HVX 4-thread Gated DeltaNet `[128×128]` recurrent state & 4-HVX QF32 GQA Attention (`1.3–3.7 ms`).
