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
