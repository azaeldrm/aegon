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
  Aegon,
  recommendedModel,
  downloadModel,
  formatChatMessages,
} from 'expo-aegon';

const spec = recommendedModel();
const { modelPath, drafterDir } = await downloadModel(spec, {
  onProgress: ({ fraction, fileName }) => {
    console.log(`${fileName}: ${Math.round(fraction * 100)}%`);
  },
});

const engine = await Aegon.load(modelPath, {
  route: 'auto',
  maxContextLen: spec.defaultMaxCtx,
});
const session = await engine.createSession({ maxContextLen: spec.defaultMaxCtx });
try {
  if (drafterDir) {
    await session.setDraftModel(drafterDir);
  }
  const prompt = formatChatMessages([{ role: 'user', content: 'Hello!' }], {
    model: spec,
  });
  let text = '';
  await session.generate(prompt, { maxNewTokens: 256 }, (_tokenId, piece) => {
    text += piece;
    return true;
  });
  console.log(text);
} finally {
  await session.close();
  await engine.close();
}
```

Passing `{ wifiOnly: true }` to `downloadModel()` requires `<uses-permission android:name="android.permission.ACCESS_NETWORK_STATE" />` in your app's `AndroidManifest.xml`.

### Text Generation, Speculative Decoding & Cooperative Pause

```ts
import {
  Aegon,
  nextJob,
  isAegonException,
} from 'expo-aegon';

export async function runChatTurn(
  modelPath: string,
  prompt: string,
  draftModelDir?: string
) {
  const engine = await Aegon.load(modelPath, {
    route: 'auto',
    threads: 4,
    lowPriority: true,
    npuWaitMs: 2000,
    skipRoutes: ['gpu'],
  });
  const unsubHw = engine.addHardwareListener((event) => {
    console.log(`HW event: ${event.type} route=${event.route} reason=${event.reason}`);
  });
  const session = await engine.createSession({
    maxContextLen: 4096,
    temperature: 0.2,
    topP: 0.95,
    topK: 64,
  });

  if (draftModelDir) {
    await session.setDraftModel(draftModelDir);
  }

  try {
    const job = nextJob();
    const result = await session.generate(
      prompt,
      { job, maxNewTokens: 256 },
      (tokenId, piece) => {
        console.log(`(${tokenId}): ${piece}`);
        return true;
      }
    );

    const spec = await session.getSpecStats();
    console.log(
      `Route: ${result.route} | ` +
        `First token: ${result.firstOutputMs.toFixed(1)} ms | ` +
        `Total: ${result.totalMs.toFixed(1)} ms | ` +
        `MTP accepted: ${spec.mtpAccepted}/${spec.mtpDrafted}`
    );
  } catch (err) {
    if (isAegonException(err) && err.kind === 'inputTooLong') {
      await session.reset();
    } else {
      throw err;
    }
  } finally {
    unsubHw();
    await session.close();
    await engine.close();
  }
}
```

Use `await engine.yieldHardware(1000)` to pause at the next safe point and release the NPU/GPU for another on-device engine, and `await engine.resumeHardware()` to resume the same call seamlessly.

### Multimodal Vision Inference

Models packed with a vision encoder accept image file paths, `file://` URIs, or Android `content://` URIs. Images are decoded natively via Android `Bitmap` (with EXIF uprighting, subsampling/scaling, and alpha compositing) into RGB before invoking native multimodal generation.

```ts
import { IMAGE_MARKER } from 'expo-aegon';

if (engine.model.hasVision) {
  const safeUserText = userText.replaceAll(IMAGE_MARKER, '');
  const prompt = `<|turn>user\n${IMAGE_MARKER}\n${safeUserText}<turn|>\n<|turn>model\n`;

  await session.generate(prompt, {
    maxNewTokens: 256,
    images: [{ uri: 'content://media/external/images/media/42', maxTokens: 280 }],
  });

  const visionStats = await session.getVisionStats();
  console.log(
    `Encoded ${visionStats.images} image(s) (${visionStats.imageTokens} tokens) ` +
      `in ${visionStats.encodeMs.toFixed(1)} ms on ${visionStats.encoderRoute}`
  );
}
```

### On-Device Model Packing (`.gguf` → `.aegon`)

```ts
import { packFile, isAegonException } from 'expo-aegon';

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
  if (isAegonException(err) && err.kind === 'cancelled') {
    console.log('Packing cancelled');
  } else {
    throw err;
  }
}
```

### Error Kinds

Native C ABI errors (`aegon_status`) are rejected as `AegonException` instances carrying `kind: ErrorKind`, `retryable: boolean`, and the detail message from `aegon_last_error()`:

| Native `aegon_status` | `AegonStatusCode` | `ErrorKind` | `retryable` |
| --- | --- | --- | --- |
| `AEGON_ERR_INVALID_USE` | `1` | `invalidUse` | `false` |
| `AEGON_ERR_OUT_OF_MEMORY` | `2` | `outOfMemory` | `false` |
| `AEGON_ERR_MODEL_INVALID` | `3` | `modelInvalid` | `false` |
| `AEGON_ERR_HARDWARE_FAILED` | `4` | `hardwareFailed` | `false` |
| `AEGON_ERR_NPU_BUSY` | `5` | `npuBusy` | `true` |
| `AEGON_ERR_ENGINE_BUSY` | `6` | `engineBusy` | `true` |
| `AEGON_ERR_CANCELLED` | `7` | `cancelled` | `false` |
| `AEGON_ERR_TIMEOUT` | `8` | `timeout` | `true` |
| `AEGON_ERR_INPUT` | `9` | `input` | `false` |
| `AEGON_ERR_INPUT_TOO_LONG` | `10` | `inputTooLong` | `false` |
| `AEGON_ERR_PERMISSION` | `11` | `permission` | `false` |
| `AEGON_ERR_INTERNAL` | `12` | `internal` | `false` |

Use `isAegonException(err)` or `getErrorKind(err)` in TypeScript to branch on `ErrorKind`.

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
