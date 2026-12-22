# Architecture map

Where things live and how they fit together. Rules and commands are in [`AGENTS.md`](../AGENTS.md); using the engine is in [`quickstart.md`](quickstart.md); measurements are in `BENCHMARKS.md`.

## How the parts connect

```
apps/aegon-bench    bindings/expo-aegon    android/aegon-sdk (AAR)    aegon-cli
        └── aegon_jni.cpp ──┴───────────────────┘                        │
                    include/aegon.h  (C ABI)                             │
                              └──────────── crates/aegon-abi ────────────┘
                    ┌──────────────┬────────────────┼─────────────────┐
              aegon-cpu      aegon-vulkan     aegon-hexagon      hybrid sessions
          (reference/oracle)      │                │         (Vulkan prefill, Hexagon decode)
                              shaders/        dsp/aegon_dsp/
                    └──────────────┴── aegon-core ──┘
```

`build-android.sh` produces two libraries: `libaegon.so` (ARM64, all Rust crates with the shaders embedded) and `libaegon_dsp_skel.so` (Hexagon ELF32, loaded over FastRPC). Vulkan and FastRPC are opened at run time with `dlopen`, so nothing links against a vendor SDK.

## Rust crates (`crates/`)

| Crate | Holds | Depends on |
|---|---|---|
| `aegon-core` | Backend-neutral parts: `.aegon` format and GGUF readers, packer (`pack`, `gptq`, `quant`), configs, tokenizer, chat templates, sampler, KV cache, backend handoff, MoE expert cache and prefetch, drafter policy | nothing |
| `aegon-cpu` | CPU engines and kernels. The source of truth that other backends are tested against (`test_ref`) | core |
| `aegon-vulkan` | Vulkan runtime (`vk`), shared push constants (`ops`), one `*_vk` engine per model family | core, cpu |
| `aegon-hexagon` | FastRPC client (`fastrpc`), one `*_dsp` engine per model family | core, cpu |
| `aegon-abi` | The `aegon_*` C functions, hybrid sessions, and `aegon-cli` | all of the above |
| `aegon-probe` | Hardware probes for CPU, Vulkan, FastRPC and storage. Not part of the engine | nothing |

File names say the model family: `qwen35*` also runs LFM, MiniCPM5 and Granite; `gemma4*`; `qwen4_moe*`; `mtp_*` and `dspark*` are drafters. The packer CLI is `aegon-core/src/bin/aegon_pack.rs`; benchmark tools are in each crate's `src/bin/`.

## Hexagon kernels (`dsp/`)

- `dsp/aegon_dsp/aegon_dsp_skel.c` is the single translation unit: FastRPC dispatch plus the kernels, with the `*.inc` files included into it. Include order matters.
- `hvx_*_verify.c` compile those same kernels for the PC with `hvx_host_emu.h`. The `aegon-hexagon` tests use them.
- `dsp/probe/` is the DSP side of `aegon-probe`. It looks up HMX symbols to report what the device offers, and runs no HMX instruction.

## Shaders

| Folder | Holds | Compiled by |
|---|---|---|
| `shaders/vk_*.comp` | Main inference kernels | `crates/aegon-vulkan/build.rs` |
| `shaders/probe_*.comp` | Hardware probes | `crates/aegon-probe/build.rs` |
| `crates/aegon-vulkan/shaders/` | KV handoff, verify, MoE and DSpark kernels | `crates/aegon-vulkan/build.rs` |

A new shader needs an entry in the matching list in `build.rs`. DP4A shaders have their own lists, because `build.rs` replaces the body of `aegon_sdot4_acc` with `OpSDotAccSat`.

## Android

Four separate projects. The first three package the same two libraries, each with its own JNI glue (`aegon_jni.cpp`).

| Folder | What it is | Built by |
|---|---|---|
| `apps/aegon-bench/` | The Aegon Bench app (`dev.aegoninfer.bench`; Kotlin package `dev.aegon.chat`): chat, benchmarks, model downloads, local API server | `scripts/build-apk.sh` |
| `android/aegon-sdk/` | Gradle SDK published as an AAR (`aegon-android/`), and `consumer-smoke/`, a small app that proves the AAR can be consumed | `scripts/build-aar.sh` |
| `bindings/expo-aegon/` | Expo module. `android/` is its native half, built inside the host Expo app; `plugin/` edits that app's manifest | `scripts/sync-libs.sh` in that folder, then the host app |
| `probes/apk/` | One-activity app that runs `aegon-probe` on a phone. No Gradle project | by hand |

The scripts copy native libraries into `src/main/jniLibs/` and `src/main/assets/dsp/`; both are gitignored. The DSP library goes only in `assets/dsp/`: Android rejects an ELF32 file in `jniLibs/`.

## The rest

- `include/aegon.h`: the public C header. `bindings/expo-aegon` keeps an identical tracked copy.
- `scripts/`: checks (`check.py`, `repo_policy.py`, `test-all.py`), builds, package verification and Hugging Face publishing.
- `site/`: static website; see `site/README.md`.
- `.local/` (gitignored): worktrees, models, caches and mission notes.

## Searching

`.ignore` keeps `BENCHMARKS.md`, fonts, `site/index.html` and the chat-template fixtures out of ripgrep results. Open them by path or use `rg --no-ignore`.
