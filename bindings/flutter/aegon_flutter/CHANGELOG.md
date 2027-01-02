## 0.3.2

* Sync `AegonCatalog` with the 19-model 4-tier (`XS`/`S`/`M`/`L`) catalog including `MiniCPM5-15B-A2.5B` FITQ 2.0 MoE, aligned to `dev.aegoninfer:aegon-android:0.3.2`.

## 0.3.1

* Adopt the Shared Engine Contract (`Aegon.load`, `Route`, `skipRoutes`, `ErrorKind`, `HardwareEvent`, `yieldHardware`/`resumeHardware`, and per-job cancellation) aligned to `dev.aegoninfer:aegon-android:0.3.1`.
* Sync `AegonCatalog` with the 16-model S/M/L catalog.

## 0.3.0

* Sync `AegonCatalog` with `Qwen4-35B-A3B` (`fitq`) and `Nemotron-Dory2.0-4B` (`q4`, elastic looped model), aligned to `dev.aegoninfer:aegon-android:0.3.0`.
* Document Hexagon v68/v69/v73/v75 NPU support via dual-skeleton dispatch alongside Vulkan and CPU.

## 0.2.0

* Expose `modelMaxContext`, `setMoeTopK`, `session.maxContext`, `setSampling`, and `trimMemory` (`AegonTrimLevel`).
* Add `AegonFlutter.recommendedModel()`, `AegonFlutter.downloadModel()`, `AegonDownloadTask`, `AegonFlutter.isModelDownloaded()`, and `AegonFlutter.deleteDownloadedModel()` wrapping `dev.aegoninfer:aegon-android:0.2.0` (`AegonModelStore` and `AegonEngine.recommendedModel`).
* Add `model` (`AegonModelSpec?`) and `addGenerationPrompt` (default `true`) parameters to `formatChatMessages`.
* Align chat template formatting and follow-up turns with official upstream `chat_template.jinja` rules across all families, verified against both `chat_template_vectors.json` and `chat_followup_vectors.json`.

## 0.1.1

* Sync `AegonCatalog` with Granite 4.2 3B DFlash drafter and published MiniCPM5-15B-A2.5B, aligned to `dev.aegoninfer:aegon-android:0.1.1`.

## 0.1.0

* Initial Android Flutter plugin wrapping `dev.aegoninfer:aegon-android:0.1.0` over a single `MethodChannel`.
* High-level `AegonFlutter`, `AegonEngine`, `AegonModel`, `AegonSession`, and `AegonPackTask` handles with single-subscription token streaming, cancellation, multimodal inputs, speculative decoding, loop configuration, and stats.
* Chat prompt template detection and formatting across Gemma 4, Qwen3.5, Qwen4, LFM3, MiniCPM5, Granite 4, Dory 2, and ChatML, plus the generated model catalog.
