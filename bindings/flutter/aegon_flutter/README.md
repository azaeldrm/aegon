# aegon_flutter

Android Flutter plugin for the **Aegon** on-device LLM inference engine (`dev.aegoninfer:aegon-android`), supporting Qualcomm Hexagon v68/v69/v73/v75 NPU (dual-skeleton dispatch), Vulkan Compute GPU, and ARM CPU (`arm64-v8a` plus CPU-only `x86_64` for emulators).

## Install

`aegon_flutter` is not published on pub.dev. Depend on it by path or git in `pubspec.yaml` alongside a matching `dev.aegoninfer:aegon-android` AAR built from this repository:

```yaml
dependencies:
  aegon_flutter:
    git:
      url: https://github.com/azaeldrm/aegon.git
      ref: <commit or tag that contains bindings/flutter/aegon_flutter>
      path: bindings/flutter/aegon_flutter
```

Or with a local checkout:

```yaml
dependencies:
  aegon_flutter:
    path: ../aegon/bindings/flutter/aegon_flutter
```

### Android Maven artifact & app settings

Download and unzip the Maven archive (`aegon-android-v0.3.1-maven.zip`) to a local directory:

```sh
unzip -q aegon-android-v<ver>-maven.zip -d /path/to/aegon-maven
```

To build from the same source revision locally, run `./scripts/build-aar.sh` and point `AEGON_MAVEN_REPO` at the generated Maven folder.

Point Gradle at that directory using either the `AEGON_MAVEN_REPO` environment variable or the `aegonMavenRepo` Gradle property (for example in `android/gradle.properties` or `-PaegonMavenRepo=/path/to/aegon-maven`), and add the same repository in your app's `android/build.gradle.kts` so both the app and plugin can resolve `dev.aegoninfer:aegon-android`:

```kotlin
allprojects {
    repositories {
        val aegonRepo = (findProperty("aegonMavenRepo")?.toString()
            ?: System.getenv("AEGON_MAVEN_REPO"))?.trim()
        if (!aegonRepo.isNullOrEmpty()) {
            maven { url = uri(aegonRepo) }
        }
        google()
        mavenCentral()
    }
}
```

In your app's `android/app/src/main/AndroidManifest.xml`, add `INTERNET` for release builds (and `ACCESS_NETWORK_STATE` if you pass `wifiOnly: true` to `downloadModel`):

```xml
<uses-permission android:name="android.permission.INTERNET" />
<uses-permission android:name="android.permission.ACCESS_NETWORK_STATE" />
```

In your app's `android/app/build.gradle.kts`, set `minSdk = 31` and enable legacy native library packaging so the Hexagon DSP fast-path can load extracted `.so` files:

```kotlin
android {
    defaultConfig {
        minSdk = 31
    }
    packaging {
        jniLibs {
            useLegacyPackaging = true
        }
    }
}
```

## Quickstart

Three steps: pick a model with `AegonFlutter.recommendedModel()`, download and verify it with `AegonFlutter.downloadModel(spec)`, then load it with `Aegon.load(...)`, format prompts with `formatChatMessages`, and stream with `session.generate(...)` (or standalone `engine.generate(...)`). Attach the companion drafter with `session.setDraftModel(downloaded.drafterDir)` when `downloaded.drafterDir` is set.

```dart
import 'dart:async';
import 'package:aegon_flutter/aegon_flutter.dart';

Future<void> runChat() async {
  final AegonModelSpec spec = await AegonFlutter.recommendedModel();

  final AegonDownloadTask task = AegonFlutter.downloadModel(spec);
  final StreamSubscription<AegonDownloadProgressEvent> progressSub = task
      .progress
      .listen(
        (AegonDownloadProgressEvent e) => print(
          '${e.phase.wireName} ${e.fileName}: ${(e.fraction * 100).round()}%',
        ),
      );
  final AegonDownloadedModel downloaded;
  try {
    downloaded = await task.done;
  } finally {
    await progressSub.cancel();
  }

  final Aegon engine = await Aegon.load(
    downloaded.modelPath,
    AegonOptions(
      route: Route.auto,
      maxContextLen: spec.defaultMaxCtx,
    ),
  );
  final AegonSession session = await engine.createSession(
    AegonSessionOptions(
      maxContextLen: spec.defaultMaxCtx,
      temperature: 0.2,
    ),
  );

  try {
    if (downloaded.drafterDir != null) {
      await session.setDraftModel(downloaded.drafterDir);
    }

    final String prompt = formatChatMessages(
      const <AegonChatMessage>[
        AegonChatMessage.system('Be concise.'),
        AegonChatMessage.user('Explain KV caching in one sentence.'),
      ],
      model: spec,
    );

    final StringBuffer reply = StringBuffer();
    final GenerateResult result = await session.generate(
      prompt,
      options: GenerateOptions(job: nextJob(), maxNewTokens: 256),
      listener: (int tokenId, String text) {
        reply.write(text);
        return true;
      },
    );

    final AegonStats stats = await session.getStats();
    print(
      '${result.route.wireName}: '
      '${stats.decodeTokensPerSec.toStringAsFixed(1)} tok/s',
    );
  } finally {
    await session.close();
    await engine.close();
  }
}
```

Use `AegonFlutter.isModelDownloaded(spec)` and `AegonFlutter.deleteDownloadedModel(spec)` to check or remove cached files. Pass `includeDrafter: false`, `wifiOnly: true`, or a custom `modelDir` when needed; call `await task.cancel()` to abort an active download (`task.done` fails with `ErrorKind.cancelled`). The pure catalog helper `recommendedModel(totalRamBytes, hasHexagon: true)` remains available for synchronous lookups.

Release builds need `android.permission.INTERNET` in the app's main `AndroidManifest.xml`; passing `wifiOnly: true` also requires `android.permission.ACCESS_NETWORK_STATE`.

## Streaming, cancellation & cooperative pause

`engine.generate(...)` and `session.generate(...)` accept an optional `GenerateListener` returning `true` to continue or `false` to stop early (`result.stopped == true`).

- Cancel an active generation with `await engine.cancel(job: job)` (or `await engine.cancel()` to cancel the current job).
- Pause at the next safe point and release NPU/GPU for another on-device engine with `await engine.yieldHardware(timeoutMs: 1000)`, then call `await engine.resumeHardware()` to resume the same call.
- Native failures throw `AegonException` carrying a camelCase `ErrorKind` (for example `ErrorKind.inputTooLong`, `ErrorKind.npuBusy`, `ErrorKind.engineBusy`, `ErrorKind.cancelled`) and `retryable`.

## Closing handles

Close handles when done (`session.close()`, `engine.close()`). `close()` is idempotent. Closing an engine cancels active work and closes its sessions first. Using any closed handle throws `AegonException(ErrorKind.invalidUse, ...)`.

## Runtime controls & memory trimming

- `await Aegon.modelMaxContext(Route.auto, modelPath)` queries the maximum loadable context length (in tokens) for a model without loading weights.
- `await session.maxContext()` returns the session's effective context length in tokens.
- `await session.setSampling(temperature: ..., topP: 0.95, topK: 64, seed: 0)` replaces the session sampler without resetting the KV cache or position.
- `await Aegon.trimMemory(AegonTrimLevel.background)` reclaims memory across active sessions (`moderate`, `uiHidden`, `background`, `complete`) and returns bytes released; safe to call during inference.

## Packing models on device

Use `AegonFlutter.packFile` (or `AegonFlutter.packFileWithVision`) to convert a local `.gguf` file or safetensors directory into an `.aegon` archive with live progress and cancellation:

```dart
final AegonPackTask task = AegonFlutter.packFile(
  '/path/to/model.gguf',
  '/path/to/model-q3_m.aegon',
  profile: AegonPackProfile.q3M,
);

final StreamSubscription<AegonPackProgressEvent> sub = task.progress.listen(
  (AegonPackProgressEvent e) => print('${(e.fraction * 100).round()}% ${e.stage}'),
);

try {
  await task.done;
} on AegonException catch (e) {
  if (e.kind == ErrorKind.cancelled) {
    print('Packing cancelled');
  } else {
    rethrow;
  }
} finally {
  await sub.cancel();
}
```

Call `await task.cancel()` to abort an active pack; `task.done` then fails with `ErrorKind.cancelled`.

## License

MIT
