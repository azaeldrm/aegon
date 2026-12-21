# expo-aegon

Standalone Android / Expo native module bridge for the **Aegon** on-device LLM inference engine (Qualcomm Hexagon v75 NPU + Adreno/Mali Vulkan 1.1 Compute + Hybrid Vulkan/Hexagon + ARM64 CPU oracle — zero proprietary vendor SDKs).

## Android & Hexagon DSP Packaging Architecture

Snapdragon devices running Android 14/15 (such as the Samsung Galaxy S24 Ultra) enforce strict APK validation and linker namespace rules. `expo-aegon` handles all three automatically:

1. **ARM64 Engine Library (`jniLibs/arm64-v8a/libaegon.so`)**
   The Rust-built C ABI shared library (`libaegon.so`, ELF64 AArch64) and the C++17 JNI shim (`libaegon_jni.so`) are packaged as standard `arm64-v8a` native libraries.
2. **Hexagon ELF32 DSP Skeleton (`assets/dsp/libaegon_dsp_skel.so`)**
   Android `PackageManager` rejects ELF32 binaries inside `jniLibs/arm64-v8a/`. `libaegon_dsp_skel.so` is therefore packaged under `android/src/main/assets/dsp/libaegon_dsp_skel.so` and extracted lazily at runtime by `DspAssets.kt` into `context.filesDir/aegon_dsp/` using a **size + SHA-256** content freshness check before passing `dsp_lib_dir` (and `vk_cache_path`) explicitly via `aegon_engine_opts_t` to `aegon_engine_create()`.
3. **FastRPC Native Library Declaration (`AndroidManifest.xml`)**
   `android/src/main/AndroidManifest.xml` declares:
   ```xml
   <uses-native-library
       android:name="libcdsprpc.so"
       android:required="false" />
   ```
   Gradle's manifest merger automatically merges this into the host app's `<application>` element so Snapdragon devices can access FastRPC while non-Qualcomm devices still install and fall back cleanly.

## Building & Syncing Native Binaries

Before building an Android APK/AAB, sync `libaegon.so` (ELF64 AArch64), `libaegon_dsp_skel.so` (ELF32 Hexagon), and `aegon.h` into the module using `scripts/sync-libs.sh`. The script validates ELF class/machine headers and enforces that the DSP skeleton never enters `jniLibs/`.

### Option 1: Build locally from the Aegon workspace

Uses an isolated `CARGO_TARGET_DIR` (defaults to `${CARGO_TARGET_DIR:-/tmp/aegon-target-expo-aegon}`, never the shared `/tmp/aegon-target`):

```bash
cd bindings/expo-aegon
./scripts/sync-libs.sh --target-dir /tmp/aegon-target-expo-aegon
```

### Option 2: Sync from an existing `build-android.sh` output directory

```bash
./scripts/sync-libs.sh --skip-build --dist-dir /tmp/aegon-android-dist
```

### Option 3: Sync from a prebuilt Android native release tarball

Accepts an `aegon-native-android-arm64-<ver>.tar.gz` release archive (discovering `libaegon.so`, `libaegon_dsp_skel.so`, and `aegon.h` inside the extracted tree):

```bash
./scripts/sync-libs.sh --from-tarball /path/to/aegon-native-android-arm64-0.1.0.tar.gz
```

### Build TypeScript entrypoints

```bash
npm install
npm run typecheck
npm run build
```

## Drop-In Integration into an Expo App

### 1. Add `expo-aegon` as a local dependency

In your Expo app's `package.json`:

```json
{
  "dependencies": {
    "expo-aegon": "file:../aegon/bindings/expo-aegon"
  }
}
```

### 2. Autolinking, Config Plugin & Prebuild

Because `expo-aegon` ships `expo-module.config.json` and `android/src/main/AndroidManifest.xml`, Expo Modules autolinking wires it up automatically. Add Aegon's zero-SDK config plugin in `app.config.ts` / `app.json` to ensure `expo.useLegacyPackaging=true` and `libcdsprpc.so`:

```json
{
  "expo": {
    "plugins": ["./node_modules/expo-aegon/plugin/withAegonAndroid"]
  }
}
```

Then prebuild and run a native Android development/release build (Expo Go cannot load custom native modules):

```bash
npx expo prebuild --platform android
npx expo run:android --variant release
```

## TypeScript API Usage

### Text Generation, Hybrid Backend & Speculative Decoding

```ts
import {
  createEngine,
  loadModel,
  createSession,
  setDraftModel,
  generate,
  getStats,
  getSpecStats,
  resetSession,
  destroySession,
  freeModel,
  destroyEngine,
  isAegonError,
} from 'expo-aegon';

export async function runChatTurn(
  modelPath: string,
  prompt: string,
  draftModelDir?: string
) {
  // 'auto' | 'cpu' | 'hexagon' | 'vulkan' | 'hybrid' (Vulkan prefill + Hexagon decode)
  const engine = await createEngine({ backend: 'hybrid', numThreads: 4 });
  const model = await loadModel(engine, modelPath);
  const session = await createSession(model, {
    maxContextLen: 4096,
    temperature: 0.2,
    topP: 0.95,
    topK: 64,
  });

  // Optional: attach a native MTP draft model directory before prefill (or pass null to detach)
  if (draftModelDir) {
    await setDraftModel(session, draftModelDir);
  }

  const controller = new AbortController();
  try {
    const result = await generate(session, prompt, {
      maxNewTokens: 256,
      signal: controller.signal,
      onToken: ({ piece, tokenId, index }) => {
        console.log(`[${index}] (${tokenId}): ${piece}`);
      },
    });

    const spec = await getSpecStats(session);
    console.log(
      `Backend: ${result.stats.activeBackend} | ` +
        `Prefill: ${result.stats.prefillTokensPerSec.toFixed(1)} tok/s | ` +
        `Decode: ${result.stats.decodeTokensPerSec.toFixed(1)} tok/s | ` +
        `MTP accepted: ${spec.mtpAccepted}/${spec.mtpDrafted}`
    );
  } catch (err) {
    if (isAegonError(err) && err.code === 'ERR_CONTEXT_FULL') {
      await resetSession(session);
    } else {
      throw err;
    }
  } finally {
    await destroySession(session);
    await freeModel(model);
    await destroyEngine(engine);
  }
}
```

### Multimodal Vision Inference

Models packed with a vision encoder accept image file paths, `file://` URIs, or Android `content://` URIs. Images are decoded natively via Android `Bitmap` (with EXIF uprighting, subsampling/scaling, and alpha compositing) into RGB before invoking `aegon_generate_multimodal()`.

```ts
import {
  IMAGE_MARKER,
  modelHasVision,
  generate,
  getVisionStats,
} from 'expo-aegon';

if (await modelHasVision(model)) {
  const safeUserText = userText.replaceAll(IMAGE_MARKER, '');
  const prompt = `<|turn>user\n${IMAGE_MARKER}\n${safeUserText}<turn|>\n<|turn>model\n`;

  const res = await generate(session, prompt, {
    maxNewTokens: 256,
    images: [{ uri: 'content://media/external/images/media/42', maxTokens: 280 }],
  });

  const visionStats = await getVisionStats(session);
  console.log(
    `Encoded ${visionStats.images} image(s) (${visionStats.imageTokens} tokens) ` +
      `in ${visionStats.encodeMs.toFixed(1)} ms on ${visionStats.encoderBackend}`
  );
}
```

### On-Device Model Packing (`.gguf` → `.aegon`)

```ts
import { packFile, isAegonError } from 'expo-aegon';

const controller = new AbortController();
try {
  await packFile('/path/to/model.gguf', '/path/to/model-q3_m.aegon', {
    profile: 'q3_m', // 'q4' | 'q3_m' | 'q3_s'
    visionGgufPath: '/path/to/mmproj.gguf', // optional
    signal: controller.signal,
    onProgress: ({ fraction, stage }) => {
      console.log(`${Math.round(fraction * 100)}% ${stage}`);
    },
  });
} catch (err) {
  if (isAegonError(err) && err.code === 'ERR_CANCELLED') {
    console.log('Packing cancelled');
  } else {
    throw err;
  }
}
```

### Error Codes

Native C ABI errors (`aegon_status_t`) are rejected as Expo `CodedException`s carrying the message from `aegon_last_error()` and a typed `AegonErrorCode`:

| Native `aegon_status_t` | `AegonStatusCode` | `AegonErrorCode` |
| --- | --- | --- |
| `AEGON_ERR_INVALID_ARG` | `-1` | `ERR_INVALID_ARG` |
| `AEGON_ERR_IO` | `-2` | `ERR_IO` |
| `AEGON_ERR_FORMAT` | `-3` | `ERR_FORMAT` |
| `AEGON_ERR_BACKEND` | `-4` | `ERR_BACKEND` |
| `AEGON_ERR_OOM` | `-5` | `ERR_OOM` |
| `AEGON_ERR_CONTEXT_FULL` | `-6` | `ERR_CONTEXT_FULL` |
| `AEGON_ERR_CANCELLED` | `-7` | `ERR_CANCELLED` |

Use `isAegonError(err)` or `getAegonErrorCode(err)` in TypeScript to branch cleanly on error codes.

## Murmur Drop-In Adapter (`MurmurEdgeLlm` Compatible)

`expo-aegon` also exports `createMurmurAegonAdapter()`, matching Murmur's `MurmurEdgeLlmModule` contract (`llmLoad`, `llmGenerate` with sequential FIFO queuing and `onToken({ requestId, text })`, `llmCancel`, `llmRelease`, 60 s idle auto-release, `EdgeLlmAnswer`, `EdgeLlmErrorCode`, and automatic Gemma 4 / Qwen3.5 / Qwen4 chat templates).

## Module Layout

```text
bindings/expo-aegon/
├── package.json
├── expo-module.config.json
├── tsconfig.json
├── README.md
├── scripts/
│   └── sync-libs.sh
├── src/
│   ├── AegonModule.ts
│   ├── chatTemplate.ts
│   ├── murmurAdapter.ts
│   └── index.ts
└── android/
    ├── build.gradle
    ├── consumer-rules.pro
    └── src/main/
        ├── AndroidManifest.xml
        ├── CMakeLists.txt
        ├── assets/dsp/              # libaegon_dsp_skel.so (Hexagon ELF32, gitignored)
        ├── jniLibs/arm64-v8a/       # libaegon.so (ARM64 ELF64, gitignored)
        ├── cpp/
        │   ├── include/aegon.h
        │   └── aegon_jni.cpp
        └── java/expo/modules/aegon/
            ├── AegonNative.kt
            ├── DspAssets.kt
            ├── ImageDecoder.kt
            └── AegonModule.kt
```
