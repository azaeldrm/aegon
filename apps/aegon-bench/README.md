# Aegon Bench (`dev.aegoninfer.bench`)

Android arm64-v8a benchmark and chat application for the zero-SDK Aegon inference engine.

## Build & Test

Run Kotlin unit tests (without leaving a Gradle daemon running):

```bash
ANDROID_HOME=~/Android/Sdk ./apps/aegon-bench/gradlew -p apps/aegon-bench --no-daemon testDebugUnitTest
```

Build native libraries, sync them into `apps/aegon-bench/`, assemble the release APK, and run the zero-SDK verification gate:

```bash
./scripts/build-apk.sh --target-dir /tmp/aegon-target-bench --dist-dir /tmp/aegon-dist-bench
```

## Optional Local Release Signing

By default (when `AEGON_KEYSTORE_PATH` is unset or blank), `assembleRelease` signs with the debug keystore so local dev and CI builds require no secrets.

To sign release APKs locally with a release keystore, export all four environment variables before running `./scripts/build-apk.sh` or `./gradlew assembleRelease`:

- `AEGON_KEYSTORE_PATH` — path to your `.keystore` / `.jks` file
- `AEGON_KEYSTORE_PASSWORD` — keystore password
- `AEGON_KEY_ALIAS` — signing key alias
- `AEGON_KEY_PASSWORD` — signing key password

If `AEGON_KEYSTORE_PATH` is set, Gradle fails early if the keystore file does not exist or any of the remaining three variables are missing/blank. **Never commit keystore files or signing passwords to the repository.**

## Local API server

Aegon Bench includes an optional local-only OpenAI-compatible HTTP API server so other apps on the same phone (such as `pi` in Termux or local automation tools) can run prompts against your installed on-device models.

- **How to enable:** Open **Settings → Local server**, pick a port (`8080` by default, valid `1024`–`65535`), and turn **Run local server** on. A silent foreground notification keeps the server alive while you switch apps or swipe Aegon Bench from recents; tap **Stop** in the notification or on the Local server screen to shut it down.
- **Endpoints:**
  - `GET /health` — current loaded model, active backend, and generation status.
  - `GET /v1/models` and `GET /v1/models/{id}` — installed models on this device.
  - `POST /v1/chat/completions` — streaming (`"stream": true`, SSE) and non-streaming chat completions, including OpenAI `tools` / `tool_calls`.
- **Example (`curl` in Termux):**

```bash
curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"default","stream":true,"messages":[{"role":"user","content":"Hello"}]}'
```

- **Limits:**
  - **Loopback only:** binds strictly to `127.0.0.1`; nothing on Wi-Fi or LAN can connect.
  - **One model at a time:** requests are serialized through a short FIFO queue (and return `503` while a benchmark is running).
  - **Context window on Hexagon / Hybrid:** at most `2048` tokens; switch to **Vulkan** in Settings for longer prompts.
  - **Text only:** image inputs are not supported over the local HTTP API.
