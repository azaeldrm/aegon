# Architecture map

Where things live and how they fit together. Rules and commands are in [`AGENTS.md`](../AGENTS.md); setup and usage are in [`GETTING_STARTED.md`](GETTING_STARTED.md); routing, coexistence, and reference benchmarks are in [`HARDWARE.md`](HARDWARE.md); source builds and releasing are in [`DEVELOPMENT.md`](DEVELOPMENT.md); full measurements are in [`BENCHMARKS.md`](../BENCHMARKS.md).
Hardware quirks, ordering rules, and other non-obvious invariants are in [`ENGINE_NOTES.md`](ENGINE_NOTES.md).

## How the parts connect

```
apps/aegon-bench   bindings/expo-aegon   android/aegon-sdk (AAR)   aegon-cli
        └── aegon_jni.cpp ──┴─────────────────┘                       │
                                  └── bindings/flutter/aegon_flutter  │
                    include/aegon.h  (C ABI)                          │
                              └──────────── crates/aegon-abi ─────────┘
                    ┌──────────────┬────────────────┤
              aegon-cpu      aegon-vulkan     aegon-hexagon
          (reference/oracle)      │                │
                              shaders/        dsp/aegon_dsp/
                    └──────────────┴── aegon-core ──┘
```

`build-android.sh` produces a `lib/ dsp/ include/` tree: `lib/arm64-v8a/libaegon.so` (Vulkan + Hexagon + CPU with embedded shaders), `lib/x86_64/libaegon.so` (CPU-only for Android emulators), dual Hexagon ELF32 skeletons in `dsp/` (`libaegon_dsp_skel.so` for v75+ and `libaegon_dsp_skel_v68.so` for v68/v69/v73/v74, each with a `.sha256` sidecar), `include/aegon.h`, plus arm64 CLI tools (`aegon-cli`, `aegon-pack`, `hvx_gemv_bench`). Vulkan and FastRPC are opened at run time with `dlopen`, so nothing links against a vendor SDK.

## Rust crates (`crates/`)

| Crate | Holds | Depends on |
| --- | --- | --- |
| `aegon-core` | Backend-neutral parts: `.aegon` format and GGUF readers, packer (`pack`, `gptq`, `fitq`, `quant`), configs, tokenizer, chat templates, sampler, KV cache, pinned-memory guard (`mem_guard`), MoE expert cache and prefetch, drafter policy, vision preprocessing | nothing |
| `aegon-cpu` | CPU engines and kernels. The source of truth that other backends are tested against (`test_ref`) | core |
| `aegon-vulkan` | Vulkan runtime (`vk`), shared push constants (`ops`), vision encoder (`vision`), one `*_vk` engine per model family | core, cpu |
| `aegon-hexagon` | FastRPC client (`fastrpc`), one `*_dsp` engine per model family | core, cpu |
| `aegon-abi` | The `aegon_*` C functions, backend selection, hardware coordinator (`coord`), and `aegon-cli` | all of the above |
| `aegon-probe` | Hardware probes for CPU, Vulkan, FastRPC, and storage. Not part of the engine | nothing |

File names indicate the model family: `qwen35*` also runs LFM, MiniCPM5, and Granite; `gemma4*`; `qwen4_moe*`; `dory2*` runs looped Nemotron Dory2 models (CPU, Vulkan, and Hexagon); `mtp_*`, `dspark*`, and `dflash*` (`aegon-core/src/dflash.rs`, `aegon-cpu/src/dflash.rs`, `aegon-vulkan/src/dflash_vk.rs`, `aegon-hexagon/src/dflash_dsp.rs`) are drafters. On the S24 Ultra, the DFlash drafter is recommended for Granite 4.2 3B on Hexagon; it is not recommended for Qwen4-35B-A3B on phones or for LFM3-1.7B on Hexagon (`BENCHMARKS.md`, section Y). The packer CLI is `aegon-core/src/bin/aegon_pack.rs`; benchmark tools are in each crate's `src/bin/`.

The largest modules are folders. Their `mod.rs` holds imports, shared helpers, and re-exports, so callers use the same paths as for a single file. File names indicate the topic, and unit tests are in `tests.rs`:

| Folder | Start with |
| --- | --- |
| `aegon-core/src/pack/` | `options`, then `from_weights` (GGUF), `from_safetensors` and `hf_dense` (Hugging Face), `moe` (experts), `repack` |
| `aegon-core/src/weights/` | `mod.rs` (`WeightSource`), then `gguf_source` or `hf_safetensors` and `hf_read`; `views` (tensor views, `madvise`), `soa_encode` (packed matrix writers) |
| `aegon-core/src/gptq/` | `quantize`, then `hessian` (Hessian and Cholesky math), `trunk_hess` (Hessian files), `calib` (metadata, reports), `mixed_alloc` (expert bit allocation) |
| `aegon-core/src/fitq/` | `mod.rs`, `tests.rs` (FITQ packing helpers) |
| `aegon-core/src/moe_cache/` | `single_pool` (`ExpertCache`), `two_pool`, `policy` (pinned memory budgets) |
| `aegon-core/src/moe_ram_tier/` | `options`, then `tier` (`MoeRamTier`), `state`, `page_cache` (`mmap`, `madvise`) |
| `aegon-cpu/src/qwen35/` | `session`, then `single` (one token) or `verify` (batch); `model`, `state` (per-layer state), `handoff` |
| `aegon-cpu/src/dory2/` | `model`, `session` (CPU looped Dory2 engine) |
| `aegon-cpu/src/vision/` | `ops`, `gemma4`, `qwen35` (CPU vision encoder fallback) |
| `aegon-vulkan/src/vk/` | `context` (`VkContext`), `init`, `matmul`, `verify`, `attention`, `sync` (barriers) |
| `aegon-vulkan/src/qwen35_vk/` | `session`, then `forward` (decode and verify) or `prefill`; `model`, `budget` (memory planning), `handoff` |
| `aegon-vulkan/src/qwen4_moe_vk/` | `session`, then `single` (one token) or `batch`, `batch_trunk`, `batch_moe` |
| `aegon-vulkan/src/dory2_vk/` | `model`, `session` (Vulkan looped Dory2 engine) |
| `aegon-vulkan/src/vision/` | `ops`, `gemma4`, `qwen35` (Vulkan vision encoder) |
| `aegon-hexagon/src/qwen35_dsp/` | `session`, then `step` (one token), `prefill`, or `verify`; `config` (limits, checks), `budget` (mapped memory), `model`, `state` (export and import), `moe_session` |
| `aegon-hexagon/src/gemma4_dsp/` | `session`, `model`, `state` (KV export and import) |
| `aegon-hexagon/src/qwen4_moe_dsp/` | `session`, then `step` (one token) or `prefill`; `desc` (structs shared with the DSP), `expert_cache` |
| `aegon-hexagon/src/dory2_dsp/` | `model`, `session`, `budget`, `desc` (Hexagon looped Dory2 engine) |
| `aegon-hexagon/src/bin/hvx_gemv_bench/` | `main` (options, order of the runs), then one file per kernel family |
| `aegon-abi/src/` | `lib.rs` lists the parts: `coord`, `decode`, `drafter`, `engine`, `images`, `model`, `multimodal`, `packing`, `session`, `session_inner`, `types` |

## Hexagon kernels (`dsp/`)

- `dsp/aegon_dsp/aegon_dsp_skel.c` is the single translation unit. It holds the platform declarations, the FastRPC entry point (`aegon_dsp_skel_handle_invoke`), and the list of `*.inc` files in dependency order.
- `skel_*.inc` are its parts, each belonging to that one translation unit:
  - **Shared state:** `skel_layout` (VTCM map, job structs), `skel_context` (`g_ctx`), `skel_workers`, `skel_init`.
  - **Work done on each HVX thread:** `skel_quant`, `skel_norm`, `skel_attention`, `skel_recurrent`, `skel_*_jobs`, `skel_glu_batch`.
  - **Starting that work:** `skel_dispatch` for one token, `skel_dispatch_batch` for batches.
  - **FastRPC methods:** `skel_gemma4`, `skel_qwen35`, `skel_qwen4_moe`, and `skel_dory2` for token/step execution, `skel_*_batch` for prefill and verify, `skel_dense_step`, `skel_mtp`, `dspark_hvx`, `dflash_hvx` (Method 31 DFlash/DFlash2 ingest and draft, plus Dory2 step sub-op), `skel_bench_ops`.
- The other `*_hvx.inc` files are kernels by weight format, shared with host PC tests (`hvx_udma.inc` implements User DMA).
- `hvx_*_verify.c` compile those same kernels for the PC with `hvx_host_emu.h`. The `aegon-hexagon` tests use them. The largest, `hvx_host_verify.c`, is one translation unit whose self-tests are in `host_verify/*.inc`.
- `hmx_f16.inc` and `hmx_attn.inc` run prefill (Gemma 4, Qwen3.5/LFM/Granite, Dory2) and DFlash draft rounds on the HMX matrix unit:
  - **When:** target prefill batches of 16 or more tokens (prefill uses chunks of 128), plus DFlash draft blocks (`B >= 5`, and `B * G >= 32` for attention via `dflash_hvx.inc`). Target decode and target speculative verify always use HVX.
  - **Matmuls:** HVX threads expand Q4 weights to FP16 tiles in VTCM while thread 0 drives HMX. GEGLU runs on those tiles so the MLP does not pass through main memory.
  - **Attention:** Q8 K/V rows are expanded in chunks with a running softmax maximum. No full score table is stored.
  - **Fallback:** if HMX is missing or fails, the step is redone on HVX and HMX stays off for the session. `AEGON_HEXAGON_HMX=0` turns HMX off; `AEGON_HEXAGON_HMX_ATTN=0` turns off only the attention part.
  - `hmx_host_sim_verify.c` tests this on the PC with an HMX emulator.
- `dsp/probe/` is the DSP side of `aegon-probe`. It looks up HMX symbols to report what the device offers and runs no HMX instruction.

## Shaders

All in `shaders/`, one flat folder.

| Files | Hold | Compiled by |
| --- | --- | --- |
| `vk_*.comp` | Inference kernels: matmuls, attention, verify (including bit-exact `vk_*_gemm*_exact.comp`), MoE, and drafters (including `vk_dflash_*.comp`) | `crates/aegon-vulkan/build.rs` |
| `probe_*.comp` | Hardware probes | `crates/aegon-probe/build.rs` |

A new shader needs an entry in the matching list in `build.rs`. DP4A shaders have their own lists because `build.rs` replaces the body of `aegon_sdot4_acc` with `OpSDotAccSat`.

## Android

Five separate projects. The first three package the native libraries, each with its own JNI glue (`aegon_jni.cpp`); the Flutter plugin consumes the published `aegon-android` AAR.

| Folder | What it is | Built by |
| --- | --- | --- |
| `apps/aegon-bench/` | The Aegon Bench app (`dev.aegoninfer.bench`; Kotlin package `dev.aegon.chat`, `arm64-v8a` only): chat, benchmarks, model downloads, local API server | `scripts/build-apk.sh` (verified by `scripts/verify-apk.sh`) |
| `android/aegon-sdk/` | Dual-ABI (`arm64-v8a` + `x86_64`) Gradle SDK published as an AAR + Maven zip (`aegon-android/`), and `consumer-smoke/`, a small app that verifies AAR consumption | `scripts/build-aar.sh` (verified by `scripts/verify-aar.sh`) |
| `bindings/expo-aegon/` | Dual-ABI (`arm64-v8a` + `x86_64`) Expo module. `android/` is its native half, built inside the host Expo app; `plugin/` edits that app's manifest; release tarballs bake prebuilts into `android/prebuilt/` | `bindings/expo-aegon/scripts/sync-libs.sh` fills `android/prebuilt/`, then the host app |
| `bindings/flutter/aegon_flutter/` | Flutter Android plugin (`dev.aegoninfer.aegon.flutter`, Dart + Kotlin `MethodChannel`) consuming `dev.aegoninfer:aegon-android`, plus a minimal `example/` app | `flutter analyze` / `flutter test`, and Gradle inside the host app |
| `probes/apk/` | One-activity app that runs `aegon-probe` on a phone. No Gradle project | by hand |

The SDK and bench scripts copy native libraries into `src/main/jniLibs/` and both DSP skeletons into `src/main/assets/dsp/` (with `.sha256` sidecars verified at build time in the SDK), while `bindings/expo-aegon/scripts/sync-libs.sh` fills `bindings/expo-aegon/android/prebuilt/`; all of these directories are gitignored. DSP libraries go only in `assets/dsp/`: Android rejects ELF32 files in `jniLibs/`.

## The rest

- `include/aegon.h`: the public C header. `bindings/expo-aegon/android/src/main/cpp/include/aegon.h` keeps an identical tracked copy.
- `scripts/`: checks (`check.py`, `repo_policy.py`, `test-all.py`), builds (`build-android.sh`, `build-aar.sh`, `build-apk.sh`), package verification (`verify-aar.sh`, `verify-apk.sh`, `consumer-smoke.sh`), Q4 calibration (`calibrate-q4.py`), and Hugging Face publishing. The files directly in `scripts/` are the commands; larger ones keep their code in a folder:

  | Folder | Holds |
  | --- | --- |
  | `scripts/policy/` | The checks behind `repo_policy.py`, by topic, each with its `test_*.py`. `registry.py` lists them; `test_registry.py` fails if a check has no test that makes it report a violation |
  | `scripts/lib/` | Helpers used by several scripts: `cli.sh` (shell), `elf.py`, `calibration.py`, `loader.py`, `test_artifacts.py` (fake ELF, ZIP, and AAR files). The `single-homes` check rejects copies elsewhere |
  | `scripts/bench/` | Phone benchmarking modules behind `bench-phone.py` (`adb`, `preflight`, `staging`, `modes`, `metrics`, `report`, `cli`, `prompt_512.txt`) |
  | `scripts/publish_hf/`, `scripts/gen_catalog/` | Packages behind `publish-hf.py` and `gen_catalog.py` |
  | `scripts/hf_cards/` | License template shipped with generated Hugging Face model cards |
  | `scripts/verify-aar/`, `scripts/package-release/` | Python steps and templates called by the shell scripts of the same name |

- `models.json`: the single source of truth for model download links, sizes, SHA-256s, and capabilities. `scripts/gen_catalog.py` writes `AegonCatalog.kt` (SDK), `catalog.ts` (Expo), `catalog.dart` (Flutter), and `CatalogData.kt` (bench app) from it, and checks it against `scripts/publish-hf.py`.
- `site/`: static website; see `site/README.md`.
- `.local/` (gitignored): worktrees, models, caches, and mission notes.

## Searching

`.ignore` keeps `BENCHMARKS.md`, fonts, `site/index.html`, and the chat-template fixtures out of ripgrep results. Open them by path or use `rg --no-ignore`.
