# expo-aegon

Standalone Android / Expo native module bridge for the **Aegon** on-device LLM inference engine (Qualcomm Hexagon v75 NPU + Adreno/Mali Vulkan 1.1 Compute + ARM64 CPU oracle — zero proprietary vendor SDKs).

## Android & Hexagon DSP Packaging Architecture

Snapdragon devices running Android 14/15 (such as the Samsung Galaxy S24 Ultra) enforce strict APK validation and linker namespace rules. `expo-aegon` handles all three automatically:

1. **ARM64 Engine Library (`jniLibs/arm64-v8a/libaegon.so`)**
   The Rust-built C ABI shared library (`libaegon.so`) and the C++17 JNI shim (`libaegon_jni.so`) are packaged as standard `arm64-v8a` native libraries.
2. **Hexagon ELF32 DSP Skeleton (`assets/dsp/libaegon_dsp_skel.so`)**
   Android `PackageManager` rejects ELF32 binaries inside `jniLibs/arm64-v8a/`. `libaegon_dsp_skel.so` is therefore packaged under `android/src/main/assets/dsp/libaegon_dsp_skel.so` and extracted lazily at runtime by `AegonModule.kt` into `context.filesDir/aegon_dsp/` (with an app version + install timestamp + size freshness check) before passing that directory path as `dsp_lib_dir` to `aegon_engine_create()`.
3. **FastRPC Native Library Declaration (`AndroidManifest.xml`)**
   `android/src/main/AndroidManifest.xml` declares:
   ```xml
   <uses-native-library
       android:name="libcdsprpc.so"
       android:required="false" />
   ```
   Gradle's manifest merger automatically merges this into the host app's `<application>` element so Snapdragon devices can access FastRPC while non-Qualcomm devices still install and fall back to CPU cleanly.

## Building & Syncing Native Binaries

Before building an Android APK/AAB, build and sync `libaegon.so`, `aegon.h`, and `libaegon_dsp_skel.so` into the module:

```bash
cd /srv/code/aegon/bindings/expo-aegon
./scripts/sync-libs.sh
```

If you already built into `/tmp/aegon-android-dist` (e.g. via `/srv/code/aegon/scripts/build-android.sh`), you can skip recompiling:

```bash
./scripts/sync-libs.sh --skip-build --dist-dir /tmp/aegon-android-dist
```

Compile the TypeScript definitions and JS entrypoints:

```bash
npm install
npm run build
```

## Drop-In Integration into an Expo App (e.g. Murmur)

### 1. Add `expo-aegon` as a local dependency

In your Expo app's `package.json`:

```json
{
  "dependencies": {
    "expo-aegon": "file:../aegon/bindings/expo-aegon"
  }
}
```

Then install dependencies:

```bash
npm install
```

### 2. Autolinking, Config Plugin & Prebuild

Because `expo-aegon` ships `expo-module.config.json` and `android/src/main/AndroidManifest.xml` with `<uses-native-library android:name="libcdsprpc.so" android:required="false" />`, Expo Modules autolinking wires it up automatically.

If you are migrating from Murmur's `plugins/with-android-npu-packaging.js` (LiteRT/QNN), replace it with Aegon's zero-SDK config plugin in `app.config.ts` / `app.json`:

```json
{
  "expo": {
    "plugins": ["./node_modules/expo-aegon/plugin/withAegonAndroid"]
  }
}
```

This removes all Qualcomm QNN / LiteRT `.so` exclude workarounds and Java bytecode patches while ensuring `expo.useLegacyPackaging=true` and `libcdsprpc.so` are configured cleanly.

Just regenerate / build the native Android project (development build — Expo Go cannot load custom native modules):

```bash
npx expo prebuild --platform android
npx expo run:android --variant release
```

## Murmur Drop-In Adapter (`MurmurEdgeLlm` Compatible)

`expo-aegon` includes `createMurmurAegonAdapter()`, matching Murmur's `MurmurEdgeLlmModule` contract (`llmLoad`, `llmGenerate` with sequential FIFO queuing and `onToken({ requestId, text })`, `llmCancel`, `llmRelease`, 60 s idle auto-release, `EdgeLlmAnswer`, `EdgeLlmErrorCode`, and automatic Gemma 4 / Qwen3.5 / Qwen4 chat templates):

```ts
import { createMurmurAegonAdapter } from 'expo-aegon';

const edgeLlm = createMurmurAegonAdapter({
  backend: 'auto', // Hexagon v75 NPU -> Vulkan 1.1 Compute -> CPU oracle
  idleTimeoutMs: 60_000,
});

const sub = edgeLlm.addTokenListener(({ requestId, text }) => {
  process.stdout.write(text);
});

await edgeLlm.llmLoad('/data/local/tmp/Qwen3.5-2B-Q4_K_M.gguf', 4096);
const answer = await edgeLlm.llmGenerate(
  'req-1',
  [{ role: 'user', content: 'Summarize my note in one sentence.' }],
  { maxTokens: 128, temperature: 0.0 }
);
sub.remove();
await edgeLlm.llmRelease();
```

## TypeScript API Usage

```ts
import {
  createEngine,
  loadModel,
  createSession,
  generate,
  cancelGeneration,
  resetSession,
  getStats,
  freeModel,
  destroySession,
  destroyEngine,
} from 'expo-aegon';

export async function runChatTurn(modelPath: string, prompt: string) {
  // 1. Create engine (auto-extracts assets/dsp/libaegon_dsp_skel.so into filesDir/aegon_dsp)
  const engine = await createEngine({
    backend: 'auto', // 'auto' tries Hexagon v75 NPU first, then falls back to CPU
    numThreads: 4,
  });

  // 2. Load an .aegon model from device storage
  const model = await loadModel(engine, modelPath);

  // 3. Create a stateful KV-cache session
  const session = await createSession(model, {
    maxContextLen: 2048,
    temperature: 0.2,
    topP: 0.95,
    topK: 40,
  });

  // 4. Stream tokens with optional AbortController cancellation
  const controller = new AbortController();
  const result = await generate(session, prompt, {
    maxNewTokens: 256,
    signal: controller.signal,
    onToken: ({ piece, tokenId, index }) => {
      console.log(`[${index}] (${tokenId}): ${piece}`);
    },
  });

  console.log('Response:', result.text);
  console.log(
    `Backend: ${result.stats.activeBackend} | ` +
      `Prefill: ${result.stats.prefillTokensPerSec.toFixed(1)} tok/s | ` +
      `Decode: ${result.stats.decodeTokensPerSec.toFixed(1)} tok/s`
  );

  // You can also cancel an active generation imperatively:
  // await cancelGeneration(session);

  // Reset KV cache for a fresh conversation, or query stats anytime:
  await resetSession(session);
  const stats = await getStats(session);
  console.log('Reset stats:', stats);

  // 5. Release native resources in reverse order
  await destroySession(session);
  await freeModel(model);
  await destroyEngine(engine);
}
```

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
│   └── index.ts
└── android/
    ├── build.gradle
    ├── consumer-rules.pro
    └── src/main/
        ├── AndroidManifest.xml
        ├── CMakeLists.txt
        ├── assets/dsp/              # libaegon_dsp_skel.so (Hexagon ELF32)
        ├── jniLibs/arm64-v8a/       # libaegon.so (ARM64)
        ├── cpp/
        │   ├── include/aegon.h
        │   └── aegon_jni.cpp
        └── java/expo/modules/aegon/
            ├── AegonNative.kt
            └── AegonModule.kt
```
