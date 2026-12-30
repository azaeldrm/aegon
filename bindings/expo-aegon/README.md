# expo-aegon

Standalone Android / Expo native module bridge for the **Aegon** on-device LLM inference engine (Qualcomm Hexagon v68/v69/v73/v75 NPU + Adreno/Mali Vulkan Compute + CPU — zero proprietary vendor SDKs).

## Quick Install (Prebuilt Release Tarball)

Download `expo-aegon-<ver>.tgz` from a GitHub Release, install it, add the config plugin, and prebuild. No Rust, no upstream LLVM, and no manual `sync-libs.sh` step are required (only the Android NDK that Expo already uses to compile the small C++ JNI shim).

```bash
npm install ./expo-aegon-<ver>.tgz
```

Add the config plugin to `app.json` / `app.config.ts`:

```json
{
  "expo": {
    "plugins": ["expo-aegon"]
  }
}
```

Then prebuild and build Android (Expo Go cannot load custom native modules):

```bash
npx expo prebuild --platform android
npx expo run:android --variant release
```

## ABIs: `arm64-v8a` and `x86_64`

The release tarball bundles prebuilt `libaegon.so` for both `arm64-v8a` (Hexagon v75/v69/v68 NPU + Vulkan GPU + CPU) and `x86_64` (CPU-only, for Android emulators), plus both Hexagon DSP skeletons (`dsp/libaegon_dsp_skel.so` for v75 and `dsp/libaegon_dsp_skel_v68.so` for v68/v69, with `.sha256` sidecars).

- **Emulators (`x86_64`):** `x86_64` runs on the CPU backend only; `auto` selects CPU automatically.
- **Shipping only `arm64-v8a`:** Set `reactNativeArchitectures=arm64-v8a` in your app's `android/gradle.properties` (or pass `-PreactNativeArchitectures=arm64-v8a`, or use Play Store AAB splits) to omit `x86_64` from production APKs.

## Native Artifact Resolution (Local Checkouts & Overrides)

`android/gradle/aegon-native.gradle` resolves native artifacts in strict 4-tier priority order and fails fast on a missing directory, missing ABI, missing file, or DSP SHA-256 mismatch (never silently falling back):

1. **Explicit source build:** `-PaegonBuildFromSource=true` or `AEGON_BUILD_FROM_SOURCE=1` runs `scripts/build-android.sh` from a full Aegon checkout into the module's build directory.
2. **Explicit prebuilt directory:** `-PaegonPrebuiltDir=<dir>` or `AEGON_PREBUILT_DIR=<dir>` uses an extracted `aegon-native-android-<ver>.tar.gz` or `scripts/build-android.sh` output directory.
3. **Bundled `android/prebuilt/`:** Used automatically by installed `expo-aegon-<ver>.tgz` releases (or after running `scripts/sync-libs.sh` in a local checkout).
4. **Default source build:** Runs `scripts/build-android.sh` when inside a full Aegon checkout, or stops with setup instructions outside one.

### Using a local git checkout with prebuilt libs (no Rust/LLVM)

```bash
tar xzf aegon-native-android-<ver>.tar.gz
cd android && ./gradlew --no-daemon :app:assembleRelease -PaegonPrebuiltDir=/path/to/aegon-native-android-<ver>
```

Or sync them once into the gitignored `android/prebuilt/` folder:

```bash
cd bindings/expo-aegon
./scripts/sync-libs.sh --from-tarball /path/to/aegon-native-android-<ver>.tar.gz
# or from an existing build-android.sh output:
./scripts/sync-libs.sh --skip-build --dist-dir /tmp/aegon-android-dist
# or build from source into android/prebuilt/:
./scripts/sync-libs.sh --target-dir /tmp/aegon-target-expo-aegon
```

### TypeScript check & build (in this repo)

```bash
npm --prefix bindings/expo-aegon install --no-package-lock
npm --prefix bindings/expo-aegon run typecheck
npm --prefix bindings/expo-aegon run build
```

## Android & Hexagon DSP Packaging Architecture

1. **Engine & JNI Libraries (`libaegon.so`, `libaegon_jni.so`):** Staged per requested ABI (`arm64-v8a`, `x86_64`) with 16 KB `PT_LOAD` page alignment and static C++ STL (`c++_static` + `-Wl,--exclude-libs,ALL`) so `expo-aegon` never conflicts with React Native's `libc++_shared.so`.
2. **Hexagon ELF32 DSP Skeletons (`assets/dsp/libaegon_dsp_skel.so`, `assets/dsp/libaegon_dsp_skel_v68.so`):** Verified against their `.sha256` sidecars at Gradle time and staged under `assets/dsp/` (never `jniLibs/`) when `arm64-v8a` is enabled. `DspAssets.kt` extracts both at runtime into `context.filesDir/aegon_dsp/`.
3. **FastRPC Native Library Declaration (`AndroidManifest.xml`):** The library manifest declares `<uses-native-library android:name="libcdsprpc.so" android:required="false" />`, which Gradle merges into your app; the config plugin sets `expo.useLegacyPackaging=true`. `libcdsprpc.so` is provided by the device and never bundled.

## TypeScript API Usage

### Quick Start (3 Steps)

```ts
import {
  recommendedModel,
  downloadModel,
  createEngine,
  loadModel,
  createSession,
  setDraftModel,
  formatChatMessages,
  generate,
  destroySession,
  freeModel,
  destroyEngine,
} from 'expo-aegon';

const spec = recommendedModel();
const { modelPath, drafterDir } = await downloadModel(spec, {
  onProgress: ({ fraction, fileName }) => {
    console.log(`${fileName}: ${Math.round(fraction * 100)}%`);
  },
});

const engine = await createEngine();
const model = await loadModel(engine, modelPath);
const session = await createSession(model, { maxContextLen: spec.defaultMaxCtx });
try {
  if (drafterDir) {
    await setDraftModel(session, drafterDir);
  }
  const prompt = formatChatMessages([{ role: 'user', content: 'Hello!' }], {
    model: spec,
  });
  const result = await generate(session, prompt);
  console.log(result.text);
} finally {
  await destroySession(session);
  await freeModel(model);
  await destroyEngine(engine);
}
```

Passing `{ wifiOnly: true }` to `downloadModel()` requires `<uses-permission android:name="android.permission.ACCESS_NETWORK_STATE" />` in your app's `AndroidManifest.xml`.

### Text Generation & Speculative Decoding

```ts
import {
  createEngine,
  loadModel,
  createSession,
  setDraftModel,
  generate,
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
  // 'auto' | 'cpu' | 'hexagon' | 'vulkan'
  const engine = await createEngine({ backend: 'auto', numThreads: 4 });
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

Use `isAegonError(err)` or `getAegonErrorCode(err)` in TypeScript to branch on error codes.

## Murmur Drop-In Adapter (`MurmurEdgeLlm` Compatible)

`expo-aegon` also exports `createMurmurAegonAdapter()`, matching Murmur's `MurmurEdgeLlmModule` contract (`llmLoad`, `llmGenerate` with sequential FIFO queuing and `onToken({ requestId, text })`, `llmCancel`, `llmRelease`, 60 s idle auto-release, `EdgeLlmAnswer`, `EdgeLlmErrorCode`, and automatic Gemma 4 / Qwen3.5 / Qwen4 chat templates).

## Module Layout

```text
bindings/expo-aegon/
├── package.json
├── app.plugin.js
├── expo-module.config.json
├── tsconfig.json
├── README.md
├── plugin/
│   └── withAegonAndroid.js
├── scripts/
│   └── sync-libs.sh
├── src/
│   ├── AegonModule.ts
│   ├── catalog.ts
│   ├── chatTemplate.ts
│   ├── murmurAdapter.ts
│   └── index.ts
├── test/
│   └── expo-aegon.test.mjs
└── android/
    ├── build.gradle
    ├── consumer-rules.pro
    ├── gradle/
    │   └── aegon-native.gradle
    ├── prebuilt/                    # gitignored locally; baked into expo-aegon-<ver>.tgz
    │   ├── lib/arm64-v8a/libaegon.so
    │   ├── lib/x86_64/libaegon.so
    │   ├── dsp/libaegon_dsp_skel.so{,.sha256}
    │   ├── dsp/libaegon_dsp_skel_v68.so{,.sha256}
    │   └── include/aegon.h
    └── src/main/
        ├── AndroidManifest.xml
        ├── CMakeLists.txt
        ├── cpp/
        │   ├── include/aegon.h
        │   └── aegon_jni.cpp
        └── java/expo/modules/aegon/
            ├── AegonNative.kt
            ├── DspAssets.kt
            ├── HexagonSupport.kt
            ├── ImageDecoder.kt
            ├── ModelFileDownloader.kt
            └── AegonModule.kt
```
