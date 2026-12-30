# Aegon developer quickstart

Four ways to use Aegon. None of them needs the Hexagon SDK, QNN or any other vendor SDK. Android releases ship both `arm64-v8a` (Hexagon v68/v69/v73/v75 NPU through the device's own `libcdsprpc.so`, Vulkan GPU, or CPU) and `x86_64` (CPU-only, for Android emulators).

Release builds come with these files (`<ver>` is the release tag):

| File | For |
|---|---|
| `aegon-android-<ver>.aar` / `aegon-android-<ver>-maven.zip` | Android apps (Kotlin/Java, `arm64-v8a` + `x86_64`) |
| `expo-aegon-<ver>.tgz` | Expo / React Native (prebuilt `arm64-v8a` + `x86_64`, no Rust/LLVM needed) |
| `aegon-native-android-<ver>.tar.gz` | C/C++ (`arm64-v8a` + `x86_64` `libaegon.so`, DSP skeleton + `.sha256`, `aegon.h`, `aegon-cli`, `aegon-pack`) |
| `aegon-bench-<ver>-arm64.apk` | Benchmark app (`arm64-v8a`) |
| `aegon-cli-<ver>-arm64` | Standalone Android arm64 CLI |
| `SHA256SUMS.txt` | Checksums (`sha256sum -c SHA256SUMS.txt`) |

A model is a Hugging Face `.gguf` file or a packed `.aegon` file. See [Packing models](#packing-models).

## Android (Kotlin, `.aar`)

Unzip `aegon-android-<ver>-maven.zip` into a folder (here `aegon-maven/`) and add it as a repository. The Maven coordinates are `dev.aegoninfer:aegon-android:<ver>`.

```kotlin
// settings.gradle.kts
dependencyResolutionManagement {
  repositories { google(); mavenCentral(); maven { url = uri("aegon-maven") } }
}

// app/build.gradle.kts
android {
  // Optional: filter to arm64-v8a for smaller phone APKs (omit to also run CPU-only on x86_64 emulators).
  defaultConfig { ndk { abiFilters += "arm64-v8a" } }
  packaging { jniLibs { useLegacyPackaging = true } } // native libs must be extracted
}
dependencies { implementation("dev.aegoninfer:aegon-android:<ver>") }
```

```kotlin
import dev.aegoninfer.aegon.*

// Off the main thread. The Hexagon DSP skeleton is extracted automatically.
// 1. Pick the model for this phone, download it (resumes if interrupted) and check its SHA-256.
val spec = AegonEngine.recommendedModel(context)
val files = AegonModelStore(context).download(spec) { Log.i("aegon", "${it.fileName} ${(it.fraction * 100).toInt()}%") }

// 2. Load it.
AegonEngine.create(context, AegonEngineOptions(backend = Backend.AUTO)).use { engine ->
  engine.loadModel(files.modelFile).use { model ->
    model.createSession(AegonSessionOptions(maxContextLen = spec.defaultMaxCtx)).use { session ->
      files.drafterDir?.let { session.setDraftModel(it.path) } // optional: speculative decoding

      // 3. Format the chat for this model and generate.
      val prompt = formatChatMessages(listOf(AegonChatMessage.user("Hello!")), spec)
      session.generate(prompt, maxNewTokens = 256) { _, piece -> print(piece); false } // true = stop
    }
  }
}
```

- `AegonModelStore` keeps models in `<filesDir>/aegon-models` (or a folder you pass). Interrupted downloads continue from their `.part` file; `isDownloaded(spec)` and `delete(spec)` manage the files. Pass an `AegonDownloadControl` and call its `cancel()` to stop. The app needs the `INTERNET` permission, and `wifiOnly = true` also needs `ACCESS_NETWORK_STATE`.
- The engine takes a finished prompt. `formatChatMessages` writes it the way each model's official chat template does; pass `enableThinking = true` for reasoning. For your own model file, pass `modelPath` instead of the spec. To continue a conversation in the same session, use `AegonChatTemplate.formatIncrementalTurn`.
- Call `session.cancel()` from any thread to stop generating. Errors are thrown as `AegonException`; its `status` holds the engine's status code and its message the engine's own error text.
- For images, write `AEGON_IMAGE_MARKER` in the prompt where each image goes, then call `session.generateWithImages(prompt, listOf(AegonImage.fromBitmap(bitmap)), 256) { _, p -> ... }`. Check `model.hasVision` first.
- For speculative decoding, call `session.setDraftModel(dir)` and read the results with `session.getSpecStats()`. `AegonPacker.packFile(input, output, AegonPackProfile.Q3_M)` packs a model on the device.
- For looped models (Dory2), call `session.getLoops()` (returns `1` and `1` for non-looped models) and `session.setLoops(loops, shareAttentionCache = false)` before prefill or after `session.reset()`.
- The library already declares `<uses-native-library android:name="libcdsprpc.so" android:required="false"/>` and ships its R8/ProGuard keep rules, so apps without a Qualcomm NPU still install.

## C / C++ (native tarball)

```bash
tar xzf aegon-native-android-<ver>.tar.gz && cd aegon-native-android-<ver>
$ANDROID_NDK_ROOT/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android34-clang \
  -O2 -Iinclude hello.c -Llib/arm64-v8a -laegon -Wl,-z,max-page-size=16384 -Wl,-rpath,'$ORIGIN' -o hello
```

```c
#include <stdio.h>
#include <string.h>
#include "aegon.h"

static int on_token(int32_t id, const char *s, size_t n, void *u) { fwrite(s, 1, n, stdout); return 0; }

int main(int argc, char **argv) {
    aegon_engine_opts_t eo = { AEGON_BACKEND_AUTO, 0, "/data/local/tmp/aegon" }; /* dir holding libaegon_dsp_skel.so */
    aegon_engine_t *e; aegon_model_t *m; aegon_session_t *s;
    if (aegon_engine_create(&eo, &e) || aegon_model_load(e, argv[1], &m)) { fprintf(stderr, "%s\n", aegon_last_error()); return 1; }
    aegon_session_opts_t so = { 4096, 0.0f, 0.95f, 64, 0 };
    aegon_session_create(m, &so, &s);
    aegon_status_t st = aegon_generate(s, argv[2], strlen(argv[2]), 128, on_token, NULL);
    if (st != AEGON_OK) fprintf(stderr, "error %d: %s\n", st, aegon_last_error());
    aegon_session_destroy(s); aegon_model_free(m); aegon_engine_destroy(e);
    return st != AEGON_OK;
}
```

- `dsp/libaegon_dsp_skel.so` is a Hexagon ELF32 file. Never put it in `jniLibs/arm64-v8a/`: copy it to a readable directory and pass that directory as `dsp_lib_dir`. In an app, ship it under `assets/` and extract it at runtime.
- Never bundle `libcdsprpc.so`, because it comes from the device. `README-native.txt` in the tarball has the full packaging rules.
- `aegon_model_max_context(engine, path, &max_ctx)` inspects model metadata without loading weights or starting the DSP/GPU. On `HEXAGON`, it writes the DSP limit (`> 0`) or returns `AEGON_ERR_BACKEND` with `0` if the model does not fit; on `VULKAN`/`CPU`/`AUTO`, `AEGON_OK` with `0` unambiguously means no known limit (`AUTO` may run contexts above the Hexagon limit on Vulkan).
- `aegon_trim_memory(level)` is thread-safe (callable from Android's UI thread during inference) and matches `ComponentCallbacks2.TRIM_MEMORY_*`: `MODERATE` (`10`) and `UI_HIDDEN` (`20`) shrink reclaimable RAM if below reserve, while `BACKGROUND` (`40`) and `COMPLETE` (`80`) immediately release all reclaimable chunks across active sessions.
- `aegon_engine_set_moe_top_k(engine, top_k)` sets active experts per token for Qwen3.5-family and MiniCPM5 MoE models loaded after the call (`0` uses read-only `AEGON_MOE_TOP_K`, else the model default, e.g. 12 of 16 for MiniCPM5-15B-A2.5B; values above the trained count make `aegon_model_load()` return `AEGON_ERR_INVALID_ARG`; Qwen4 and dense models ignore it).
- `aegon_session_set_loops(session, loops, share_attention_cache)` and `aegon_session_get_loops(session, &loops, &max_loops)` configure loop depth (`1..max`, default `2` on Dory2) and per-loop (`0`) vs shared (`1`) attention caches on looped models (Hexagon, Vulkan and CPU; `AUTO` tries Hexagon, then Vulkan, then CPU). Call before prefill or after `aegon_session_reset()` (the setting survives reset); if the larger state does not fit in memory or CDSP VA, `set_loops` returns `AEGON_ERR_OOM` with a hint and leaves the previous setting active. Non-looped models report `1` and `1` and reject `set_loops` with `AEGON_ERR_INVALID_ARG`.

## Expo / React Native (`expo-aegon`)

Install the prebuilt release tarball, add the config plugin, and prebuild — no Rust, LLVM, or `sync-libs.sh` needed:

```bash
npm install ./expo-aegon-<ver>.tgz
```

Add `"plugins": ["expo-aegon"]` to `app.json`, then run `npx expo prebuild --platform android`.

- **ABIs:** ships `arm64-v8a` (Hexagon + Vulkan + CPU) and `x86_64` (CPU-only, for Android emulators). To ship only `arm64-v8a`, set `reactNativeArchitectures=arm64-v8a` in `android/gradle.properties` (or use Play Store AAB splits).
- **Local checkout with prebuilt libs:** pass `-PaegonPrebuiltDir=/path/to/aegon-native-android-<ver>` (or `AEGON_PREBUILT_DIR`) to Gradle.
- **Source build:** inside a full Aegon checkout, Gradle builds native libs automatically when no prebuilt dir is present, or when forced with `-PaegonBuildFromSource=true` (`AEGON_BUILD_FROM_SOURCE=1`).

```ts
import * as Aegon from 'expo-aegon';

const spec = Aegon.recommendedModel();                             // best published model for this phone
const files = await Aegon.downloadModel(spec, {                    // resumes, then checks SHA-256
  onProgress: ({ fraction }) => setProgress(fraction),
});

const engine = await Aegon.createEngine({ backend: 'auto' });     // or 'vulkan' | 'hexagon' | 'cpu'
const model = await Aegon.loadModel(engine, files.modelPath);
const session = await Aegon.createSession(model, { maxContextLen: spec.defaultMaxCtx });
try {
  if (files.drafterDir) await Aegon.setDraftModel(session, files.drafterDir);
  const prompt = Aegon.formatChatMessages([{ role: 'user', content: 'Hello!' }], { model: spec });
  const res = await Aegon.generate(session, prompt, {
    maxNewTokens: 256,
    onToken: (e) => append(e.piece),
    signal: abortController.signal,                                // cancels generation
    images: (await Aegon.modelHasVision(model)) ? [photoUri] : [], // put Aegon.IMAGE_MARKER in the prompt for each image
  });
  console.log(res.text, res.stats);
} catch (e) {
  if (Aegon.getAegonErrorCode(e) === 'ERR_CONTEXT_FULL') await Aegon.resetSession(session);
}
await Aegon.destroySession(session); await Aegon.freeModel(model); await Aegon.destroyEngine(engine);
```

`isModelDownloaded`, `deleteDownloadedModel`, `setLoops`, `getLoops`, `getSpecStats`, `getVisionStats`, `packFile` and `cancelGeneration` are also available. See [`bindings/expo-aegon/README.md`](../bindings/expo-aegon/README.md).

## CLI: `aegon-cli` and `aegon-pack`

On a phone over adb, using the binaries from the native tarball:

```bash
adb push bin/aegon-cli bin/aegon-pack dsp/libaegon_dsp_skel.so dsp/libaegon_dsp_skel_v68.so /data/local/tmp/aegon/
adb push model.gguf /data/local/tmp/aegon/
adb shell 'cd /data/local/tmp/aegon && LD_LIBRARY_PATH=. ./aegon-pack --profile q4 model.gguf model.aegon'
adb shell 'cd /data/local/tmp/aegon && LD_LIBRARY_PATH=. ./aegon-cli model.aegon "Hello" --backend auto --stats'
```

On Linux (x86_64 or arm64) there are no prebuilt binaries yet. Build them from source with stable Rust; there are no external crates. Building `aegon-vulkan` needs `glslc`/`spirv-*`: set `GLSLC` and `SPIRV_*`, or install the Android NDK.

```bash
cargo build --release --locked -p aegon-abi --bin aegon-cli -p aegon-core --bin aegon_pack
./target/release/aegon_pack --profile q4 model.gguf model.aegon
./target/release/aegon-cli model.aegon "Hello" --backend vulkan --max-tokens 128   # or --backend cpu
```

Useful flags: `--backend auto|cpu|hexagon|vulkan`, `--dsp-dir DIR` (default `/data/local/tmp/aegon`), `--draft-model DIR`, `--max-tokens N`, `--max-ctx N`, `--temp F`, `--loops N`, `--share-attn-cache`, `--image photo.ppm`, `--stats`.

## Packing models

`.gguf` files load as they are. Packing to `.aegon` makes loading 2–6× faster and the files smaller:

```bash
aegon-pack --profile q4|q3_m|q3_s [--mmproj vision.gguf] <hf_model_dir | model.gguf> <out.aegon>
```

`--mmproj` adds a vision encoder for image input. Packing works the same on a PC, on the phone (`aegon-pack`), or inside an app (`AegonPacker.packFile` / `Aegon.packFile`).

### Calibrated Q4 for small models

Rounding to 4 bits can change what a small model decides. Qwen3.5-2B and MiniCPM5-2B stopped calling tools with plain rounding. `--profile q4` now picks the clipping that loses least, and `scripts/calibrate-q4.py` goes further: it runs the official weights on sample text and re-rounds the layer matrices (and a separate output head) of an existing pack to keep the outputs closest. Size, format and speed stay the same. It needs a CUDA GPU with room for the model in 32-bit floats plus 8 GB, and takes 2-10 minutes for a 2B model (about 13 minutes on a 24 GB GPU for Nemotron-Dory2-4B, which automatically uses a batched PyTorch path across loop counts `K = 1..4` and works best with `--damp 0.05`). `--bf16` halves the model's share and `--hessian-gb` lowers the rest.

```bash
./target/release/aegon_pack --profile q4 Qwen3.5-2B/ base.aegon
scripts/calibrate-q4.py Qwen3.5-2B/ base.aegon Qwen3.5-2B-q4.aegon --text calibration_texts/
```

`calibration_texts/` is any folder of varied `.txt` files (about 60 KB is enough). Don't put benchmark questions in it.

### Weights trained for 4 bits

If the model's maker publishes weights trained for 4 bits (QAT), pack those: they lose nothing in Q4. Google does for Gemma 4 (`google/gemma-4-E2B-it-qat-q4_0-unquantized`). Pass the vision file from the matching QAT repository (`google/gemma-4-E2B-it-qat-q4_0-gguf`), because its image projection differs from the original model's.

Keep the model family in the file name (`gemma-4-…`): the app and the Expo binding choose the chat format from it.
