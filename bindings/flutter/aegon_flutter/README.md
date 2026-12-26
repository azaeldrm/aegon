# aegon_flutter

Android Flutter plugin for the **Aegon** on-device LLM inference engine (`dev.aegoninfer:aegon-android:0.1.0`), supporting Qualcomm Hexagon v75 NPU, Vulkan Compute GPU, and ARM CPU (`arm64-v8a` plus CPU-only `x86_64` for emulators).

## Install

`aegon_flutter` is not published on pub.dev. The Flutter plugin was added after the `v0.1.0` tag, though it wraps the `v0.1.0` Android SDK (`dev.aegoninfer:aegon-android:0.1.0`). Depend on it by path or git in `pubspec.yaml`:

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

`dev.aegoninfer:aegon-android:0.1.0` is distributed as a local Maven zip (`aegon-android-v0.1.0-maven.zip`) rather than on Maven Central. Unzip it to a local directory:

```sh
unzip -q aegon-android-v0.1.0-maven.zip -d /path/to/aegon-maven
```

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

`aegon_flutter` provides catalog metadata (`aegonModels`, `publishedModels`, `findModel`, `recommendedModel`) with download URLs and SHA-256 checksums, but **your app downloads and stores model files itself** before passing the local path to `loadModel`.

```dart
import 'dart:async';
import 'package:aegon_flutter/aegon_flutter.dart';

Future<void> runChat(int totalRamBytes, String localModelPath) async {
  final AegonModelSpec spec = recommendedModel(totalRamBytes);

  final AegonEngine engine = await AegonFlutter.createEngine(
    AegonEngineOptions(backend: AegonBackend.auto),
  );
  final AegonModel model = await engine.loadModel(localModelPath);
  final AegonSession session = await model.createSession(
    AegonSessionOptions(
      maxContextLen: spec.defaultMaxCtx,
      temperature: 0.2,
    ),
  );

  try {
    final String prompt = formatChatMessages(
      const <AegonChatMessage>[
        AegonChatMessage.system('Be concise.'),
        AegonChatMessage.user('Explain KV caching in one sentence.'),
      ],
      template: AegonChatTemplate.fromName(spec.family),
      modelPath: localModelPath,
    );

    final StringBuffer reply = StringBuffer();
    await for (final AegonTokenEvent token in session.generate(
      prompt,
      maxNewTokens: 256,
    )) {
      reply.write(token.piece);
    }

    final AegonStats stats = await session.getStats();
    print(
      '${stats.activeBackend.wireName}: '
      '${stats.decodeTokensPerSec.toStringAsFixed(1)} tok/s',
    );
  } finally {
    await session.close();
    await model.close();
    await engine.close();
  }
}
```

## Streaming & cancellation

`session.generate(...)` and `session.generateMultimodal(...)` return a single-subscription `Stream<AegonTokenEvent>`. Native work starts when you listen to the stream.

- Cancel by cancelling the `StreamSubscription` (which signals cancellation for that request only), or call `await session.cancelGeneration()`.
- A cancelled generation ends the stream cleanly without an error. Native failures (such as `AegonErrorCode.contextFull`) arrive as `AegonException` stream errors before the stream closes.

```dart
final StreamSubscription<AegonTokenEvent> sub = session
    .generate(prompt, maxNewTokens: 512)
    .listen(
      (AegonTokenEvent event) => handlePiece(event.piece),
      onError: (Object error) => handleError(error),
    );

await sub.cancel();
```

## Closing handles

Close handles when done (`session.close()`, `model.close()`, `engine.close()`). `close()` is idempotent. Closing a model closes its sessions first; closing an engine closes its sessions, then its models. Using any closed handle (or a child whose parent was closed) throws `StateError`.

## Runtime controls & memory trimming

- `await engine.modelMaxContext(modelPath)` queries the maximum loadable context length (in tokens) for a model without loading weights.
- `await engine.setMoeTopK(topK)` sets active MoE experts per token for subsequently loaded models (`0` restores the default).
- `await session.maxContext()` returns the session's effective context length in tokens.
- `await session.setSampling(temperature: ..., topP: 0.95, topK: 40, seed: 0)` replaces the session sampler without resetting the KV cache or position.
- `await AegonEngine.trimMemory(AegonTrimLevel.background)` reclaims memory across active sessions (`moderate`, `uiHidden`, `background`, `complete`) and returns bytes released; safe to call during inference.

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
  if (e.code == AegonErrorCode.cancelled) {
    print('Packing cancelled');
  } else {
    rethrow;
  }
} finally {
  await sub.cancel();
}
```

Call `await task.cancel()` to abort an active pack; `task.done` then fails with `AegonErrorCode.cancelled`.

## License

MIT
