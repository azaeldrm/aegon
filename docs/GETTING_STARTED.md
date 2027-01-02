# Getting Started

Prebuilt release artifacts are published on [GitHub Releases](https://github.com/azaeldrm/aegon/releases/latest) (Aegon is not published on npm, Maven Central, or pub.dev). Substitute the release version you are installing for `<version>` below (for example, `0.3.1`, release tag `v<version>`), or follow the interactive [Developer Docs](https://aegoninfer.dev/docs.html).

None of these integrations requires the Qualcomm Hexagon SDK, QNN, or any other vendor SDK. Android releases bundle both `arm64-v8a` (Hexagon v68/v69/v73/v75 NPU through the device's own `libcdsprpc.so`, Vulkan GPU, and CPU) and `x86_64` (CPU-only, for Android emulators).

## Release Assets

| Release file | Audience |
| --- | --- |
| `aegon-android-v<version>.aar` | Standalone Android library archive (Kotlin/Java, `arm64-v8a` + `x86_64`) |
| `aegon-android-v<version>-maven.zip` | Local Maven repository (`dev.aegoninfer:aegon-android:<version>`) |
| `expo-aegon-v<version>.tgz` | Expo / React Native package with prebuilt `arm64-v8a` + `x86_64` native libs and DSP assets |
| `aegon-native-android-v<version>.tar.gz` | C / C++ native bundle (`lib/`, `dsp/`, `include/aegon.h`, `bin/aegon-cli`, optional `bin/aegon-pack`) |
| `aegon-bench-v<version>-arm64.apk` | Aegon Bench Android app (`arm64-v8a`) with local OpenAI-compatible API server |
| `aegon-cli-v<version>-arm64` | Standalone Android `arm64-v8a` CLI binary |
| `SHA256SUMS.txt` | SHA-256 checksums for all release assets |

Verify downloaded files against `SHA256SUMS.txt` before installing:

```sh
curl -fsSLO https://github.com/azaeldrm/aegon/releases/download/v<version>/SHA256SUMS.txt
sha256sum --ignore-missing -c SHA256SUMS.txt
```

---

## Android (Kotlin and Java)

### Install via Local Maven Repository (recommended)

Unzip `aegon-android-v<version>-maven.zip` into a directory (here `aegon-maven/`). The Maven coordinate is `dev.aegoninfer:aegon-android:<version>`.

```kotlin
// settings.gradle.kts
dependencyResolutionManagement {
  repositories {
    google()
    mavenCentral()
    maven { url = uri("aegon-maven") }
  }
}

// app/build.gradle.kts
android {
  defaultConfig {
    minSdk = 29
    // Optional: keep only arm64-v8a for smaller phone APKs (omit to support x86_64 emulators).
    ndk { abiFilters += "arm64-v8a" }
  }
  packaging { jniLibs { useLegacyPackaging = true } }
}
dependencies {
  implementation("dev.aegoninfer:aegon-android:<version>")
}
```

Alternatively, place `aegon-android-v<version>.aar` in `app/libs/` and depend on `files("libs/aegon-android-v<version>.aar")`.

The AAR automatically declares `<uses-native-library android:name="libcdsprpc.so" android:required="false" />` and bundles R8/ProGuard keep rules, so devices without a Qualcomm NPU still install. Host apps need `android.permission.INTERNET` for model downloads, plus `android.permission.ACCESS_NETWORK_STATE` when using `wifiOnly = true`.

### Kotlin Quick Start

Run `download`, `load`, `generate`, and `packFile` off the main thread. The Hexagon DSP skeleton is extracted automatically on first load.

```kotlin
import android.util.Log
import dev.aegoninfer.aegon.*

val spec = AegonCatalog.recommendedModel(totalRamBytes, hasHexagon)
val files = AegonModelStore(context).download(spec) { p ->
  Log.i("aegon", "${p.fileName} ${(p.fraction * 100).toInt()}%")
}

Aegon.load(context, files.modelFile, AegonOptions(route = Route.AUTO)).use { aegon ->
  val prompt = formatChatMessages(listOf(AegonChatMessage.user("Hello!")), spec)

  // Standalone one-shot generation:
  aegon.generate(prompt, GenerateOptions(maxNewTokens = 256)) { _, piece ->
    print(piece)
    true // return false to stop early
  }

  // Or multi-turn stateful session:
  aegon.createSession(AegonSessionOptions(maxContextLen = spec.defaultMaxCtx)).use { session ->
    files.drafterDir?.let { session.setDraftModel(it.path) }
    session.generate(prompt, GenerateOptions(maxNewTokens = 256)) { _, piece ->
      print(piece)
      true
    }

    val nextPrompt = AegonChatTemplate.formatIncrementalTurn(
      userMessage = "Summarize that in one sentence.",
      modelPath = files.modelFile.name,
    )
    session.generate(nextPrompt, GenerateOptions(maxNewTokens = 128)) { _, piece ->
      print(piece)
      true
    }

    val specStats = session.getSpecStats()
    Log.i("aegon", "MTP accepted ${specStats.mtpAccepted}/${specStats.mtpDrafted}")
  }
}
```

- **Cancellation & cooperative pause:** call `aegon.cancel()` from any thread (`AegonException` with `ErrorKind.CANCELLED`). Pause/resume NPU/GPU for another engine via `aegon.yieldHardware(timeoutMs)` and `aegon.resumeHardware()`.
- **Errors:** failures throw `AegonException(kind, retryable, detail)`.
- **Vision:** check `aegon.model.hasVision`, place `AEGON_IMAGE_MARKER` in the prompt where each image goes (strip it from untrusted user text), and pass `images = listOf(AegonImage.fromBitmap(bitmap))` in `GenerateOptions`.
- **Looped models (Dory2):** call `session.getLoops()` (returns `AegonLoops(1, 1)` on non-looped models) and `session.setLoops(loops, shareAttentionCache = false)` before prefill or after `session.reset()`.
- **Metadata & memory trimming:** inspect model limits without loading weights via `Aegon.modelMaxContext(Route.AUTO, files.modelFile)`, and release reclaimable RAM during or between turns with `Aegon.trimMemory(AegonTrimLevel.BACKGROUND)`.
- **On-device packing:** convert a `.gguf` file or safetensors directory with `AegonPacker.packFile(input, output, AegonPackProfile.Q3_M)`.

---

## Expo / React Native

Install the prebuilt release tarball directly (no Rust, LLVM, or manual native sync required; only an Android development build — Expo Go cannot load native modules):

```sh
npm install https://github.com/azaeldrm/aegon/releases/download/v<version>/expo-aegon-v<version>.tgz
# Or after downloading locally:
npm install ./expo-aegon-v<version>.tgz
```

Register the Expo Config Plugin in `app.json`, then prebuild Android:

```json
{
  "expo": {
    "plugins": ["expo-aegon"]
  }
}
```

```sh
npx expo prebuild --platform android
npx expo run:android
```

```ts
import {
  Aegon,
  IMAGE_MARKER,
  downloadModel,
  formatChatMessages,
  isAegonError,
  recommendedModel,
} from 'expo-aegon';

const spec = recommendedModel();
const files = await downloadModel(spec, {
  onProgress: ({ fraction, fileName }) => {
    console.log(`${fileName}: ${Math.round(fraction * 100)}%`);
  },
});

const aegon = await Aegon.load(files.modelPath, {
  route: 'auto',
  maxContextLen: spec.defaultMaxCtx,
});
const session = await aegon.createSession({ maxContextLen: spec.defaultMaxCtx });
try {
  if (files.drafterDir) await session.setDraftModel(files.drafterDir);
  const prompt = formatChatMessages(
    [{ role: 'user', content: 'Hello!' }],
    { model: spec },
  );
  await session.generate(
    prompt,
    {
      maxNewTokens: 256,
      images: aegon.model.hasVision ? [photoUri] : [], // place IMAGE_MARKER in prompt for each image
    },
    (_tokenId, piece) => {
      append(piece);
      return true;
    },
  );
} catch (e) {
  if (isAegonError(e) && e.kind === 'inputTooLong') await session.reset();
  else throw e;
} finally {
  await session.close();
  await aegon.close();
}
```

Also available: `aegon.generate(...)`, `aegon.cancel()`, `session.setLoops`, `session.getLoops`, `session.getSpecStats`, `session.getVisionStats`, `isModelDownloaded`, `deleteDownloadedModel`, and `packFile`. To ship only `arm64-v8a`, set `reactNativeArchitectures=arm64-v8a` in `android/gradle.properties`. See [`bindings/expo-aegon/README.md`](../bindings/expo-aegon/README.md) for local overrides, ABIs, and full API reference.

---

## Flutter (Android)

`aegon_flutter` is not published on pub.dev. Add it from Git or a local checkout in `pubspec.yaml`:

```yaml
dependencies:
  aegon_flutter:
    git:
      url: https://github.com/azaeldrm/aegon.git
      ref: v<version>
      path: bindings/flutter/aegon_flutter
```

Download and unzip `aegon-android-v<version>-maven.zip`, then pass its directory via `AEGON_MAVEN_REPO` or `-PaegonMavenRepo=/path/to/aegon-maven` and add the same Maven repository to `android/build.gradle.kts`. In `android/app/build.gradle.kts`, set `minSdk = 31` and `packaging { jniLibs { useLegacyPackaging = true } }`.

```dart
import 'package:aegon_flutter/aegon_flutter.dart';

Future<String> ask() async {
  final spec = await AegonFlutter.recommendedModel();
  final task = AegonFlutter.downloadModel(spec);
  final files = await task.done;

  final engine = await Aegon.load(
    files.modelPath,
    AegonOptions(route: Route.auto, maxContextLen: spec.defaultMaxCtx),
  );
  final session = await engine.createSession(
    AegonSessionOptions(maxContextLen: spec.defaultMaxCtx),
  );
  try {
    if (files.drafterDir != null) {
      await session.setDraftModel(files.drafterDir);
    }
    final prompt = formatChatMessages(
      const [AegonChatMessage.user('Hello!')],
      model: spec,
    );
    final reply = StringBuffer();
    await session.generate(
      prompt,
      options: GenerateOptions(job: nextJob(), maxNewTokens: 256),
      listener: (int tokenId, String text) {
        reply.write(text);
        return true;
      },
    );
    return reply.toString();
  } finally {
    await session.close();
    await engine.close();
  }
}
```

See [`bindings/flutter/aegon_flutter/README.md`](../bindings/flutter/aegon_flutter/README.md) for download progress streams, cancellation, memory trimming, and on-device packing.

---

## C and C++

Extract `aegon-native-android-v<version>.tar.gz` and compile against `include/aegon.h` and `lib/arm64-v8a/libaegon.so` with Android NDK clang (16 KB page alignment):

```sh
tar xzf aegon-native-android-v<version>.tar.gz
cd aegon-native-android-v<version>
$ANDROID_NDK_ROOT/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android34-clang \
  -O2 -Iinclude hello.c -Llib/arm64-v8a -laegon \
  -Wl,-z,max-page-size=16384 -Wl,-rpath,'$ORIGIN' -o hello
```

```c
#include <stdio.h>
#include <string.h>
#include "aegon.h"

static int32_t on_token(int32_t id, const char *piece, size_t len, void *user) {
    (void)id; (void)user;
    fwrite(piece, 1, len, stdout);
    return 1; /* 1 = continue, 0 = stop cleanly */
}

int main(int argc, char **argv) {
    aegon_options opts;
    aegon_options_init(&opts, sizeof(opts));
    opts.model_path = argv[1];
    opts.route = AEGON_ROUTE_AUTO;
    opts.dsp_lib_dir = "/data/local/tmp/aegon"; /* dir holding libaegon_dsp_skel*.so */

    aegon_engine *engine = NULL;
    if (aegon_load(&opts, &engine) != AEGON_OK) {
        fprintf(stderr, "%s\n", aegon_last_error());
        return 1;
    }

    aegon_generate_params gp;
    aegon_generate_params_init(&gp, sizeof(gp));
    gp.prompt = argv[2];
    gp.prompt_len = strlen(argv[2]);
    gp.max_new_tokens = 128;
    gp.listener = on_token;

    aegon_result res = { .struct_size = sizeof(res) };
    aegon_status st = aegon_generate(engine, &gp, &res);
    if (st != AEGON_OK) {
        fprintf(stderr, "error %s: %s\n", aegon_status_name(st), aegon_last_error());
    }

    aegon_unload(engine);
    return st != AEGON_OK;
}
```

For multi-turn state, create a session with `aegon_session_create()` and call `aegon_session_generate()` (followed by `aegon_session_destroy()`).

- **Image input in C:** place `AEGON_IMAGE_MARKER` (`"<__aegon_image__>"`) in `gp.prompt` once per image in order (strip it from untrusted user text), fill an array of `aegon_image` structs (upright 8-bit RGB, `struct_size = sizeof(aegon_image)`), and assign `gp.images` and `gp.image_count` before calling `aegon_generate()` or `aegon_session_generate()`. For manual prefill, use `aegon_session_prefill_multimodal()`.
- **Packaging rules:** `dsp/libaegon_dsp_skel.so` (v75) and `dsp/libaegon_dsp_skel_v68.so` (v68/v69) are Hexagon ELF32 binaries — **never** place them in `jniLibs/arm64-v8a/`. Ship them in `assets/dsp/`, extract them at runtime, and pass that directory as `opts.dsp_lib_dir`. **Never** bundle `libcdsprpc.so`; it comes from the device.
- **Useful helpers:** `aegon_model_max_context(route, path, &max_ctx)` checks loadable context without loading weights; `aegon_trim_memory(level)` (safe from Android's UI thread during inference) releases reclaimable RAM; `aegon_options.moe_top_k` overrides active experts per token on supported MoE models; `aegon_session_set_loops()` / `aegon_session_get_loops()` configure looped models (Dory2).

See [`include/aegon.h`](../include/aegon.h) for all 37 exported `aegon_*` functions.

---

## CLI (`aegon-cli` and `aegon-pack`)

### Running on Android over `adb`

Push the CLI, both Hexagon DSP skeletons, and a model from the native tarball:

```sh
adb shell mkdir -p /data/local/tmp/aegon
adb push bin/aegon-cli bin/aegon-pack dsp/libaegon_dsp_skel.so dsp/libaegon_dsp_skel_v68.so /data/local/tmp/aegon/
adb push model.aegon /data/local/tmp/aegon/
adb shell 'cd /data/local/tmp/aegon && LD_LIBRARY_PATH=. ./aegon-cli model.aegon "Hello" --backend auto --stats'
```

### Building on Linux from source

There are no prebuilt Linux binaries yet. Build with stable Rust (zero external crates; `aegon-vulkan` needs `glslc` and `spirv-*`, via Android NDK or `GLSLC` / `SPIRV_*`):

```sh
cargo build --release --locked -p aegon-abi --bin aegon-cli -p aegon-core --bin aegon_pack
./target/release/aegon-cli model.aegon "Hello" --backend vulkan --max-tokens 128
```

### CLI Flags

| Flag | Description |
| --- | --- |
| `--backend` / `--route` | `auto\|npu\|gpu\|cpu` (also accepts aliases `hexagon`, `dsp`, `vulkan`) |
| `--dsp-dir DIR` | Directory holding Hexagon DSP skeletons (default `/data/local/tmp/aegon`) |
| `--draft-model DIR` | Companion speculative drafter directory |
| `--max-tokens N` | Maximum new tokens to generate (default `64`) |
| `--max-ctx N` | Context length cap in tokens (`0` = CLI default `8192`, clamped to model limit) |
| `--threads T` | CPU worker thread count (`0` = automatic) |
| `--temp F` | Sampling temperature (`0` = greedy) |
| `--seed N` | Sampling PRNG seed |
| `--raw` | Pass prompt verbatim without chat template formatting |
| `--think` | Enable `<think>` reasoning prefix for supported models |
| `--image photo.ppm` | Repeatable binary PPM image input |
| `--image-tokens N` | Upper limit on tokens per image (`0` = model default) |
| `--followup "TEXT"` | Repeatable multi-turn follow-up prompt |
| `--loops N` | Loop count for elastic looped models (e.g. Dory2) |
| `--share-attn-cache` | Share attention caches across loops on looped models |
| `--prewarm-wait` | Wait for background MoE expert pre-warming before turn 1 |
| `--stats` | Print extended prefill, decode, speculative, vision, and RSS stats |

### Packing Models

`.gguf` files load directly. Packing to `.aegon` reduces file size and makes loading 2–6× faster (the Android native tarball ships `bin/aegon-pack`; Linux source builds emit `./target/release/aegon_pack`):

```sh
aegon-pack --profile q4|q3_m|q3_s [--mmproj vision.gguf] <hf_model_dir | model.gguf> <out.aegon>
```

- Pass `--mmproj` to embed a vision encoder for image input.
- For small models where plain Q4 rounding hurts tool calling or quality, run `scripts/calibrate-q4.py <hf_dir> <base.aegon> <out.aegon> --text calibration_texts/` (requires a CUDA GPU; `--bf16` and `--hessian-gb` reduce VRAM).
- When upstream publishes QAT 4-bit weights (such as Google's Gemma 4 QAT repositories), pack those directly with the matching QAT vision `mmproj`.
- Keep the model family in the filename (e.g. `gemma-4-…`, `Qwen3.5-…`) so chat template auto-detection works everywhere.

---

## Sessions, Chat Templates and Model Catalog

- **One-shot vs. stateful sessions:** `Aegon.generate()` runs an independent prompt on every call. `AegonSession` retains the KV cache, sampler settings, drafter attachment, loop count, and stats across turns until `reset()` or `close()`.
- **Chat templates:** `AegonChatTemplate` (Kotlin) and `formatChatMessages` (Kotlin, Expo, Flutter) support `AUTO`, `GEMMA4`, `QWEN35`, `QWEN4`, `LFM3`, `MINICPM5`, `GRANITE4`, `DORY2`, and `CHATML`.
- **Model catalog & downloads:** `AegonCatalog.models` / `publishedModels` and `AegonCatalog.recommendedModel(totalRamBytes, hasHexagon)` pick the strongest published model that fits device RAM and backend support. `AegonModelStore` stores models under `<filesDir>/aegon-models`, resumes interrupted `.part` transfers, checks SHA-256 hashes before use, and supports `wifiOnly` downloads.

---

## Local OpenAI-Compatible Server (Aegon Bench)

Install `aegon-bench-v<version>-arm64.apk` to run a local OpenAI-compatible HTTP server directly on your phone (default port `8080`):

- **Endpoints:** `/health`, `/v1/models`, `/v1/models/{id}`, and `/v1/chat/completions` (supporting SSE streaming and tool calling), plus model control endpoints (`/models`, `/models/load`, `/models/unload`, `/models/sse`, `/props`).
- **Access modes:**
  - **Loopback** (default): binds strictly to `127.0.0.1` (and IPv6 loopback best-effort) for on-device clients.
  - **Tailscale:** accepts connections from your tailnet, authenticated with a bearer token (`aegon_…`).
  - **LAN:** accepts connections from your private local network, authenticated with a bearer token (`aegon_…`).
- **Quick Settings tile:** toggle the local server on or off directly from Android Quick Settings.
