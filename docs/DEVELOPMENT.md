# Development, Source Builds & Releasing

This guide covers building Aegon from source, overriding prebuilt native artifacts in local checkouts, running checks and tests, and cutting releases. For normal app integration using prebuilt GitHub Release artifacts, see [`README.md`](../README.md) and [`docs/GETTING_STARTED.md`](GETTING_STARTED.md). Repository invariants live in [`AGENTS.md`](../AGENTS.md).

## Prerequisites & Toolchain Setup

- **Rust:** stable toolchain with Android targets:
  ```sh
  rustup target add aarch64-linux-android x86_64-linux-android
  ```
- **Android SDK & NDK:** JDK 17 and Android NDK (version `27.1.12297006` in CI). The NDK bundles `glslc` and `spirv-*` for compiling and validating Vulkan compute shaders in `shaders/` (override paths with `GLSLC` / `SPIRV_DIS` / `SPIRV_AS` / `SPIRV_OPT` / `SPIRV_VAL`).
- **Other tools:** Node.js 22 (for `bindings/expo-aegon` and `site/`) and Python 3 (for repo checks, policy tests, and catalog generation).
- **Upstream LLVM Hexagon toolchain (zero proprietary Qualcomm SDK):**
  ```sh
  ./scripts/setup-toolchain.sh
  ```
  Fetches and builds pinned upstream Apache-2.0 LLVM/Clang (`hexagon-unknown-unknown-elf`) into `.toolchain/llvm` (~10 min on 24 cores).
- **Linters:**
  ```sh
  ./scripts/setup-linters.sh
  ```
  Installs pinned `ruff`, `ktlint` (`.toolchain/ktlint/ktlint`), ESLint (`bindings/expo-aegon/node_modules`), and `clippy`.

## Building Native Libraries, AAR & APK

Always pass a private `CARGO_TARGET_DIR` from worktrees or parallel sessions so concurrent builds do not clobber shader outputs. Always pass `--no-daemon` to Gradle, and **never** run `./gradlew --stop` (it kills shared daemons across concurrent builds on the machine).

```sh
# Dual-ABI native libraries, DSP skeletons (v75+ and v68/v69/v73/v74), header, and arm64 CLI tools
CARGO_TARGET_DIR=/tmp/aegon-target-<name> ./scripts/build-android.sh /tmp/aegon-android-dist

# Dual-ABI Android SDK AAR + local Maven repo zip (runs verify-aar.sh)
./scripts/build-aar.sh

# arm64-v8a Aegon Bench release APK (runs verify-apk.sh)
./scripts/build-apk.sh
```

`build-aar.sh` and `build-apk.sh` accept `--version <ver>`, `--dist-dir <dir>`, `--target-dir <dir>`, `--out <dir>`, and `--skip-native` (to reuse an existing `build-android.sh` output). Both verify DSP skeleton `.sha256` sidecars and run their packaging gates automatically (`scripts/verify-aar.sh`, `scripts/verify-apk.sh`).

## Local Checkout & Prebuilt Overrides

### Expo (`bindings/expo-aegon`)

`android/gradle/aegon-native.gradle` resolves native artifacts in 4-tier priority order and fails fast on missing files or SHA-256 mismatches:

1. **Explicit source build:** `-PaegonBuildFromSource=true` or `AEGON_BUILD_FROM_SOURCE=1`.
2. **Explicit prebuilt directory:** `-PaegonPrebuiltDir=<dir>` or `AEGON_PREBUILT_DIR=<dir>` (extracted `aegon-native-android-v<version>.tar.gz` or `build-android.sh` output).
3. **Bundled `android/prebuilt/`:** included in release `expo-aegon-v<version>.tgz` tarballs, or populated in a checkout by `bindings/expo-aegon/scripts/sync-libs.sh`.
4. **Default source build:** invokes `scripts/build-android.sh` when inside a full Aegon checkout.

Install dependencies and typecheck the Expo binding:

```sh
npm --prefix bindings/expo-aegon install --no-package-lock
npm --prefix bindings/expo-aegon run typecheck
npm --prefix bindings/expo-aegon run build
```

### Flutter (`bindings/flutter/aegon_flutter`)

Point Gradle at an unzipped `aegon-android-v<version>-maven.zip` directory (or a local `build-aar.sh` Maven output) using `AEGON_MAVEN_REPO` or `-PaegonMavenRepo=/path/to/aegon-maven`.

```sh
cd bindings/flutter/aegon_flutter
flutter analyze
flutter test
```

### Model Catalog Regeneration

`models.json` is the single source of truth for model links, sizes, SHA-256 digests, and capabilities. Edit `models.json`, then regenerate all binding catalogs:

```sh
./scripts/gen_catalog.py
```

Never edit `AegonCatalog.kt`, `catalog.ts`, `catalog.dart`, or `CatalogData.kt` by hand.

## Running Checks & Tests

```sh
# Repository invariants only (23 checks, ~1-8 s)
./scripts/check.py --policy-only

# Routine check (default): policy, catalog, ruff, ktlint, eslint, script tests,
# Expo typecheck, Flutter analyze/test (when flutter is on PATH), site benchmark rows,
# clippy, and test-all.py --quick
./scripts/check.py --quick

# Pre-merge gate (runs test-all.py --full)
./scripts/check.py --full

# Include website browser check (needs Playwright, Chrome, and release APK in site/downloads/)
./scripts/check.py --full --include-site
```

- **Dual-GPU Rust test runner (`scripts/test-all.py`):** runs one Vulkan test process per discrete GPU via `AEGON_VK_DEVICE` alongside a core-budgeted CPU/Hexagon-sim pool, and fails on compiler warnings (`--allow-warnings` overrides). Check `nvidia-smi` before running.
- **CPU-oracle reference cache:** `--quick` reuses stored CPU-oracle answers in `.local/test-ref-cache/` (shared across worktrees) and skips slow pure-CPU self-tests while the CPU oracle hash matches the last full pass. Override with `--recompute` (`AEGON_TEST_REF=recompute`) or `--no-ref-cache` (`AEGON_TEST_REF=off`).
- **Website checks:**
  ```sh
  node site/tools/benchmarks.mjs --check
  node site/tools/check.mjs
  ```

## Releasing & Verification Gates (Maintainers)

1. Bump the version in:
   - `android/aegon-sdk/gradle.properties` (`VERSION_NAME`)
   - `apps/aegon-bench/app/build.gradle.kts` (`versionName` default and `versionCode`)
   - `bindings/expo-aegon/package.json` (`version`)
   - `bindings/flutter/aegon_flutter/pubspec.yaml` (`version`)
2. Run local verification and packaging gates:
   ```sh
   ./scripts/build-apk.sh --version v<version> --dist-dir /tmp/aegon-dist --out /tmp/stage-apk
   ./scripts/build-aar.sh --version v<version> --dist-dir /tmp/aegon-dist --out /tmp/stage-aar --skip-native
   ./scripts/package-release.sh \
     --version v<version> \
     --dist-dir /tmp/aegon-dist \
     --apk /tmp/stage-apk/aegon-bench-v<version>-arm64.apk \
     --aar /tmp/stage-aar/aegon-android-<version>.aar \
     --maven-zip /tmp/stage-aar/aegon-android-<version>-maven.zip \
     --out /tmp/release
   ./scripts/consumer-smoke.sh --version v<version> --release-dir /tmp/release
   ```
   `build-apk.sh` runs `scripts/verify-apk.sh`, `build-aar.sh` runs `scripts/verify-aar.sh`, and `consumer-smoke.sh` builds consumer apps against the packaged Maven, Expo, and native-tier artifacts with `--no-daemon`.
3. Create and push an annotated `v<version>` tag:
   ```sh
   git tag -a v<version> -m "Aegon v<version>"
   git push origin main v<version>
   ```
   This triggers `.github/workflows/release-apk.yml`, which builds LLVM (cached), runs tests, builds/verifies the APK, AAR, Expo tarball, native archive, and CLI binary, runs `consumer-smoke.sh`, and attaches all artifacts plus `SHA256SUMS.txt` to the GitHub Release.
4. Optionally dispatch `.github/workflows/site.yml` manually with the release tag `v<version>` to publish updated downloads and pages to `aegoninfer.dev`.
