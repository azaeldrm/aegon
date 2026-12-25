## 0.1.1

* Sync `AegonCatalog` with Granite 4.2 3B DFlash drafter and published MiniCPM5-15B-A2.5B, aligned to `dev.aegoninfer:aegon-android:0.1.1`.

## 0.1.0

* Initial Android Flutter plugin wrapping `dev.aegoninfer:aegon-android:0.1.0` over a single `MethodChannel`.
* High-level `AegonFlutter`, `AegonEngine`, `AegonModel`, `AegonSession`, and `AegonPackTask` handles with single-subscription token streaming, cancellation, multimodal inputs, speculative decoding, loop configuration, and stats.
* Chat prompt template detection and formatting across Gemma 4, Qwen3.5, Qwen4, LFM3, MiniCPM5, Granite 4, Dory 2, and ChatML, plus the generated model catalog.
