#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
APP_DIR="${ROOT_DIR}/apps/aegon-bench"

SKIP_NATIVE=0
SYNC_ONLY=0
DIST_DIR="${AEGON_DIST_DIR:-/tmp/aegon-dist-android-app}"
TARGET_DIR="${CARGO_TARGET_DIR:-/tmp/aegon-target-android-app}"
OUT_DIR=""
VERSION=""

usage() {
  cat <<EOF
Usage: $(basename "$0") [options]

Builds libaegon.so + libaegon_dsp_skel.so, syncs them into apps/aegon-bench/,
builds the arm64-v8a release APK (debug-signed unless AEGON_KEYSTORE_PATH is set),
verifies zero-SDK packaging, and writes SHA256SUMS.txt.

Options:
  --skip-native        Reuse existing libaegon.so and libaegon_dsp_skel.so in --dist-dir
  --sync-only          Build/sync native artifacts into apps/aegon-bench/ and exit before Gradle
  --dist-dir <dir>     Native build output directory (default: /tmp/aegon-dist-android-app)
  --target-dir <dir>   Cargo target directory (default: \$CARGO_TARGET_DIR or /tmp/aegon-target-android-app)
  --out <dir>          Output directory for APK & SHA256SUMS.txt (default: <dist-dir>/apk)
  --version <tag>      Version tag for APK filename & versionName (default: git tag or 0.1.0)
  -h, --help           Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --skip-native)
      SKIP_NATIVE=1
      shift
      ;;
    --sync-only)
      SYNC_ONLY=1
      shift
      ;;
    --dist-dir)
      DIST_DIR="$2"
      shift 2
      ;;
    --target-dir)
      TARGET_DIR="$2"
      shift 2
      ;;
    --out)
      OUT_DIR="$2"
      shift 2
      ;;
    --version)
      VERSION="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 1
      ;;
  esac
done

if [[ -z "${OUT_DIR}" ]]; then
  OUT_DIR="${DIST_DIR}/apk"
fi

if [[ -z "${VERSION}" ]]; then
  VERSION="$(git -C "${ROOT_DIR}" describe --tags --exact-match 2>/dev/null || echo "0.1.0")"
fi
# Android versionName uses version without leading 'v' when tagged like v0.2.0.
ANDROID_VERSION_NAME="${VERSION#v}"

if [[ "${SKIP_NATIVE}" -eq 0 ]]; then
  echo "=== Building native Android artifacts into ${DIST_DIR} ==="
  CARGO_TARGET_DIR="${TARGET_DIR}" nice -n 19 "${ROOT_DIR}/scripts/build-android.sh" "${DIST_DIR}"
fi

for required in libaegon.so libaegon_dsp_skel.so; do
  if [[ ! -f "${DIST_DIR}/${required}" ]]; then
    echo "ERROR: Missing ${DIST_DIR}/${required}. Run without --skip-native first." >&2
    exit 1
  fi
done

JNILIBS_DIR="${APP_DIR}/app/src/main/jniLibs/arm64-v8a"
ASSETS_DSP_DIR="${APP_DIR}/app/src/main/assets/dsp"

mkdir -p "${JNILIBS_DIR}" "${ASSETS_DSP_DIR}"
cp -f "${DIST_DIR}/libaegon.so" "${JNILIBS_DIR}/libaegon.so"
cp -f "${DIST_DIR}/libaegon_dsp_skel.so" "${ASSETS_DSP_DIR}/libaegon_dsp_skel.so"

# Guardrail: Hexagon ELF32 skeleton must NEVER exist inside jniLibs/.
rm -f "${JNILIBS_DIR}/libaegon_dsp_skel.so"

echo "=== Synced native artifacts into apps/aegon-bench/ ==="
ls -lh "${JNILIBS_DIR}/libaegon.so" "${ASSETS_DSP_DIR}/libaegon_dsp_skel.so"
if command -v file >/dev/null 2>&1; then
  file "${JNILIBS_DIR}/libaegon.so"
  file "${ASSETS_DSP_DIR}/libaegon_dsp_skel.so"
fi

if [[ "${SYNC_ONLY}" -eq 1 ]]; then
  echo "=== --sync-only set; skipping Gradle build ==="
  exit 0
fi

stop_gradle() {
  echo "=== Stopping Gradle daemon ==="
  (cd "${APP_DIR}" && ./gradlew --stop) >/dev/null 2>&1 || true
}
trap stop_gradle EXIT

echo "=== Building release APK via Gradle (versionName=${ANDROID_VERSION_NAME}) ==="
(
  cd "${APP_DIR}"
  nice -n 19 ./gradlew assembleRelease "-PaegonVersionName=${ANDROID_VERSION_NAME}"
)

RELEASE_APK="${APP_DIR}/app/build/outputs/apk/release/app-release.apk"
if [[ ! -f "${RELEASE_APK}" ]]; then
  echo "ERROR: Expected APK not found at ${RELEASE_APK}" >&2
  exit 1
fi

mkdir -p "${OUT_DIR}"
APK_FILENAME="aegon-bench-${VERSION}-arm64.apk"
TARGET_APK="${OUT_DIR}/${APK_FILENAME}"
cp -f "${RELEASE_APK}" "${TARGET_APK}"

echo "=== Verifying built APK ==="
"${ROOT_DIR}/scripts/verify-apk.sh" "${TARGET_APK}"

echo "=== Writing SHA256SUMS.txt ==="
(
  cd "${OUT_DIR}"
  sha256sum "${APK_FILENAME}" > SHA256SUMS.txt
)

ls -lh "${TARGET_APK}" "${OUT_DIR}/SHA256SUMS.txt"
cat "${OUT_DIR}/SHA256SUMS.txt"
