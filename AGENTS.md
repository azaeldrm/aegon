# AGENTS.md

`aegon`: zero-SDK on-device LLM inference engine. Rust workspace (`crates/aegon-{core,cpu,hexagon,vulkan,abi,probe}`), Hexagon v75 C kernels (`dsp/`), Vulkan compute shaders (`shaders/`), C ABI (`include/aegon.h`), Android benchmark app (`apps/aegon-bench/`), Expo binding (`bindings/expo-aegon/`), Flutter binding (`bindings/flutter/aegon_flutter/`), and static site (`site/`). `docs/ARCHITECTURE.md` maps the crates, kernels, shaders and Android projects.

## Build & Verify

- **Everything: `./scripts/check.py`** (`--quick` by default) runs repo policy, ruff, ktlint, eslint, script tests, Expo typecheck, Flutter analyze/test (when `flutter` is on PATH), site benchmark rows, clippy (`cargo clippy --locked --workspace --all-targets -- -D warnings`) and `test-all.py --quick`. `--policy-only` runs repo policy alone (~1 s): run it after any change to files, packaging, shaders or the C ABI. `--full` runs the same checks with `test-all.py --full` (the pre-merge gate). `--include-site` adds the website browser check. Check `nvidia-smi` first: the Rust tests use both GPUs.
- **Linters setup:** run `./scripts/setup-linters.sh` once to install pinned `ruff`, `ktlint` (`.toolchain/ktlint/ktlint`), ESLint (`bindings/expo-aegon/node_modules`) and `clippy`. Configs live in `ruff.toml`, `.editorconfig`, `bindings/expo-aegon/eslint.config.mjs` and `[workspace.lints.clippy]` in `Cargo.toml`.
- **Host Rust tests alone (use the dual-GPU runner, not serial `cargo test`):**
  - **Routine checks (~5–7 min):** `./scripts/test-all.py --quick` — reuses stored CPU-oracle answers in `.local/test-ref-cache/` (shared across worktrees) and skips slow pure-CPU self-tests while the CPU oracle source hash matches the last full pass.
  - **Pre-commit / pre-merge gate (~29–35 min):** `./scripts/test-all.py --full` — runs all workspace tests (one Vulkan test process per RTX 3090 via `AEGON_VK_DEVICE`, plus core-budgeted CPU/Hexagon-sim pool), fails on any compiler warning, and records the CPU-oracle hash on pass.
  - **Cache overrides:** `--recompute` (`AEGON_TEST_REF=recompute`) regenerates stored CPU references; `--no-ref-cache` (`AEGON_TEST_REF=off`) bypasses the cache. Never run heavy model work on PC CPU or add tests that recompute a CPU oracle on every run; keep CPU as the source of truth (`crates/aegon-cpu/src/test_ref.rs`) and run at most one Vulkan process per GPU at a time (`AEGON_VK_DEVICE`).
  - (`crates/aegon-vulkan/build.rs` compiles and `spirv-val`-validates all shaders using NDK shader tools; override paths with `GLSLC` / `SPIRV_*` if needed.)
- **Android native libs (`lib/{arm64-v8a,x86_64}/libaegon.so`, `dsp/libaegon_dsp_skel.so{,.sha256}`, `include/aegon.h`, `aegon-cli`):** `CARGO_TARGET_DIR=/tmp/aegon-target-<name> ./scripts/build-android.sh /tmp/aegon-android-dist` (needs upstream LLVM in `.toolchain/llvm` via `./scripts/setup-toolchain.sh`; `x86_64` is CPU-only for emulators). Always pass a private `CARGO_TARGET_DIR` from worktrees or parallel sessions — the default `/tmp/aegon-target` is shared and concurrent builds clobber shader outputs.
- **Release AAR + Maven zip (`arm64-v8a` + `x86_64`):** `./scripts/build-aar.sh` (syncs `lib/`, `dsp/`, `include/` into `android/aegon-sdk/`, builds with `--no-daemon`, and runs `./scripts/verify-aar.sh`).
- **Release APK + packaging gate (`arm64-v8a` only):** `./scripts/build-apk.sh` (builds native libs, syncs into `apps/aegon-bench/`, builds APK with `--no-daemon`, and runs `./scripts/verify-apk.sh`).
- **Expo binding:** `npm --prefix bindings/expo-aegon install --no-package-lock` once, then `run typecheck` (and `build`).
- **Flutter binding (`bindings/flutter/aegon_flutter/`):** `flutter analyze` and `flutter test` inside `bindings/flutter/aegon_flutter/` (Android side consumes the `dev.aegoninfer:aegon-android` AAR via `aegonMavenRepo` or `AEGON_MAVEN_REPO`).
- **Website:** see `site/README.md` (`node site/tools/benchmarks.mjs`, `node site/tools/check.mjs`).

## Rules & Invariants

`scripts/repo_policy.py` enforces the rules marked ✓. When one of them changes, change its check and its test in `scripts/test_repo_policy.py` too.

- ✓ **Zero proprietary vendor SDKs:** never add Qualcomm Hexagon SDK, QNN, SNPE, LiteRT, `qaic`, vendor AARs, or bundled `libcdsprpc.so` (enforced by `scripts/verify-apk.sh`).
- ✓ **Clean-room HMX only:** HMX code lives in `dsp/`, compiles with upstream LLVM, and carries an `HMX provenance:` comment naming its public sources (Qualcomm's public HMX manual 80-N2040-62, LLVM, XNNPACK, `qualcomm/hexagon-mlir`, `qualcomm/fastrpc`, `oxstack/oxe`). Never read or copy Hexagon SDK headers, or ggml's `hmx-utils.h` / `haozixu/htp-ops-lib` (no licence). HVX must stay a working fallback.
- ✓ **Zero external Rust dependencies:** keep `Cargo.lock` limited to workspace crates only (`--locked`).
- ✓ **Hexagon ELF32 packaging:** `libaegon_dsp_skel.so` belongs only in `apps/aegon-bench/app/src/main/assets/dsp/`, **never** in `jniLibs/arm64-v8a/`. Keep `android:extractNativeLibs="true"` and `<uses-native-library android:name="libcdsprpc.so" ... />` in `AndroidManifest.xml`.
- ✓ **C ABI (`include/aegon.h`):** keep header signatures, enums, and structs in sync with `crates/aegon-abi`. The check compares function names, argument and return types, enum values, struct fields and header copies. The Kotlin, TypeScript, Dart and JNI mirrors of those values are compared too.
- ✓ **Vulkan shaders:** put every `.comp` shader in `shaders/` and register it in `crates/aegon-vulkan/build.rs`. DP4A shaders must keep `aegon_sdot4_acc(uint, uint, int)` so `build.rs` can patch it to `OpSDotAccSat`. Bindings, push constants (at most 128 bytes) and workgroup sizes must match the Rust side.
- **Model packing & disk hygiene:** pack from official first-party BF16 safetensors whenever available (avoid double-quantizing from GGUF); store large multi-GB raw weights under `/srv/data/models/aegon` and symlink into `.local/models/`; keep at most 1–2 scratch packs per mission and remove intermediate packs when done.
- **Phone benchmarks (S24 Ultra):** single owner at a time; for multi-GB transfers over Tailscale/remote links, pull via resumable rate-limited HTTP (`curl -C - --limit-rate 6M`) rather than unthrottled `adb push`.
- **Site numbers:** every benchmark figure on `site/` must come from `BENCHMARKS.md` (see `site/README.md`).
- ✓ **Gradle daemons:** always pass `--no-daemon` to Gradle commands; never run `./gradlew --stop` in scripts, workflows, or interactive sessions (parallel builds share the machine).
- ✓ **Portable paths:** no hardcoded home folder paths in tracked files (`BENCHMARKS.md` excepted).
- ✓ **Ignore files:** `.gitignore` covers build output; `.ignore` hides only noise from code search, never source or docs.
- ✓ **No comments in code:** code explains itself through names, types, asserts and tests. Only three comments are allowed: a shebang on line 1, `HMX provenance:` in `dsp/`, and `// SAFETY: ...` directly above an `unsafe` block, fn, impl or trait (5 lines at most). A rule worth writing down becomes an assert, a test or a policy check; a fact no machine can check goes in `docs/ENGINE_NOTES.md`.
- ✓ **Docstrings on external APIs only:** `include/aegon.h`, `android/aegon-sdk/aegon-android/src/main/`, `bindings/expo-aegon/` and `bindings/flutter/aegon_flutter/lib/` (`///` blocks). Attach each one to a public declaration, state the contract (parameters, results, errors), and keep it to 5 lines (12 for a file header). No TODOs, line numbers, dates, commit hashes or speed figures.
- ✓ **Model catalog:** model links, sizes, SHA-256s and capabilities live only in `models.json`. Edit it, then run `./scripts/gen_catalog.py`; never edit `AegonCatalog.kt`, `catalog.ts`, `catalog.dart` or `CatalogData.kt` by hand. Set `published` to `true` only once the Hugging Face repo is public.
- ✓ **Shared contracts:** `scripts/policy_contracts.py` compares values that live in more than one language: DSP descriptors and FastRPC methods, shader interfaces, the `.aegon` format, chat template names, JNI descriptors and keep rules, and native build flags.
- ✓ **Agent instructions:** `AGENTS.md` only. No `CLAUDE.md`, no symlinks.
