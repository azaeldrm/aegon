<p align="center">
  <img src="site/assets/mark/favicon-b.svg" alt="Aegon logo" width="64" height="64" />
</p>

<h1 align="center">aegon</h1>

<p align="center">
  Fast, private, on-device LLM inference for Android and Linux.<br />
  <a href="https://aegoninfer.dev">Website &amp; Setup Guide</a> ·
  <a href="https://github.com/azaeldrm/aegon/releases/latest">Latest Release</a>
</p>

Aegon runs locally in a single native library (`libaegon.so`) with zero external Rust dependencies and zero proprietary Qualcomm SDKs. Prompts and generations stay private on device.

- **Hardware-accelerated:** Qualcomm Hexagon NPU (clean-room upstream LLVM HMX/HVX/UDMA), Adreno/Mali Vulkan GPU, and ARM64 CPU — with automatic fallback and cooperative NPU/GPU sharing via the Shared Engine Contract.
- **Curated on-device models + custom files:** XS / S / M / L tiers on Hugging Face (`AegonInfer`, SHA-256 verified, Q4 and FITQ 2.0 packs, including 15B and 35B sparse MoE and vision models), plus direct `.gguf` and `.aegon` loading.
- **Streaming, vision, tools & speculative decoding:** token streaming, multimodal image input (Gemma 4 and Qwen3.5), chat templates / tool calling, and lossless speculative decoding.
- **Multi-language SDKs & Aegon Bench:** Android Kotlin/Java AAR, Expo / React Native, Flutter, C / C++, CLI, plus the Aegon Bench Android app with a local OpenAI-compatible API server.

---

## Models

| Model | Tiers | License | Download | Capabilities | Best for |
| --- | --- | --- | ---: | --- | --- |
| **LFM3-1.7B** | `XS` | LFM-1.0 | 0.98 GB (`q4`) | Drafter | Smallest & fastest NPU chat (6 GB+ phones) |
| **MiniCPM5-2B** | `XS` | Apache-2.0 | 1.42 GB (`q4`) | Dense | Compact 2B general chat (6 GB+ phones) |
| **Qwen3.5-2B / 4B** | `XS`, `M` | Apache-2.0 | 1.73–3.06 GB (`q4`, FITQ) | Vision, drafter (`q4`) | Fast multimodal vision & reasoning |
| **Gemma 4 E2B / E4B** | `XS`, `S`, `M`, `L` | Apache-2.0 | 2.50–4.55 GB (`q4`, FITQ) | Vision, drafter (`q4`) | Fast prefill, vision & everyday chat |
| **Granite 4.2 3B / 8B** | `S`, `M`, `L` | Apache-2.0 | 2.06–4.95 GB (`q4`, FITQ) | Drafter (`3B`), `8B L` GPU-only | Coding, structured output & tool calling |
| **Nemotron-Dory2.0-4B** | `XS`, `M` | OpenMDW-1.1 | 1.49–2.28 GB (`q4`, FITQ) | Elastic loops (1–4×) | Configurable depth per token |
| **MiniCPM5-15B-A2.5B** | `S`, `M`, `L` | Apache-2.0 | 4.38–6.84 GB (FITQ 2.0) | 15B MoE (streamed) | 15B sparse MoE on 8–16 GB phones |
| **Qwen4-35B-A3B** | `M`, `L` | Apache-2.0 | 17.26–18.47 GB (FITQ 2.0) | 35B MoE (streamed) | Frontier 35B sparse MoE on 12 GB+ phones |

Catalog models are downloaded on demand with SHA-256 verification from [`AegonInfer` on Hugging Face](https://huggingface.co/AegonInfer); upstream model licenses are included in each repository.

---

## Documentation

| Guide | What it covers |
| --- | --- |
| **[Getting Started](docs/GETTING_STARTED.md)** | Prebuilt releases, Kotlin/Java, Expo, Flutter, C/C++, CLI, packing, and Aegon Bench local server |
| **[Hardware, Coexistence & Benchmarks](docs/HARDWARE.md)** | `Route.AUTO` fallback, cooperative `yieldHardware`/`resumeHardware`, and reference benchmarks |
| **[Development & Source Builds](docs/DEVELOPMENT.md)** | Building from source, testing, packaging, APK/AAR verification, and releasing |
| **[Architecture](docs/ARCHITECTURE.md)** | Crate, Kotlin, shader, Hexagon DSP, and binding layout |

### SDKs & Apps

- **Android SDK:** [`android/aegon-sdk`](android/aegon-sdk/)
- **Expo / React Native:** [`bindings/expo-aegon`](bindings/expo-aegon/README.md)
- **Flutter (Android):** [`bindings/flutter/aegon_flutter`](bindings/flutter/aegon_flutter/README.md)
- **Aegon Bench App:** [`apps/aegon-bench`](apps/aegon-bench/)

Supported platforms: Android (`arm64-v8a`, `x86_64` CPU-only for emulators) and Linux `x86_64`.

---

## License

MIT ([`LICENSE`](LICENSE)). Model weights are governed by their respective upstream licenses listed on [`AegonInfer`](https://huggingface.co/AegonInfer).
