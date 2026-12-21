#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SDK_DIR="${ROOT_DIR}/android/aegon-sdk"
MODULE_DIR="${SDK_DIR}/aegon-android"

SKIP_NATIVE=0
DIST_DIR="${AEGON_DIST_DIR:-/tmp/aegon-android-dist}"
TARGET_DIR="${CARGO_TARGET_DIR:-/tmp/aegon-target-aar}"
OUT_DIR=""
VERSION=""

usage() {
  cat <<EOF
Usage: $(basename "$0") [options]

Builds the Aegon Android SDK library (.aar) and local Maven repository zip,
then verifies the resulting AAR with scripts/verify-aar.sh.

Options:
  --version <V>        SDK/Maven version (default: VERSION_NAME in android/aegon-sdk/gradle.properties)
  --dist-dir <D>       Native build output directory (default: /tmp/aegon-android-dist)
  --target-dir <T>     Cargo target directory (default: \$CARGO_TARGET_DIR or /tmp/aegon-target-aar)
  --out <O>            Output directory for .aar and -maven.zip (default: <dist-dir>/aar)
  --skip-native        Reuse existing libaegon.so, libaegon_dsp_skel.so, aegon.h in --dist-dir
  -h, --help           Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --version)
      VERSION="$2"
      shift 2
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
    --skip-native)
      SKIP_NATIVE=1
      shift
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

if [[ -z "${VERSION}" ]]; then
  VERSION="$(grep -E '^VERSION_NAME=' "${SDK_DIR}/gradle.properties" | head -n 1 | cut -d'=' -f2- | tr -d '[:space:]')"
fi
if [[ -z "${VERSION}" ]]; then
  echo "ERROR: Could not determine SDK version from --version or gradle.properties" >&2
  exit 1
fi
# Strip leading 'v' when given a git tag like v0.2.0.
if [[ "${VERSION}" =~ ^v[0-9] ]]; then
  VERSION="${VERSION#v}"
fi

if [[ -z "${OUT_DIR}" ]]; then
  OUT_DIR="${DIST_DIR}/aar"
fi

if [[ "${SKIP_NATIVE}" -eq 0 ]]; then
  echo "=== Building native Android artifacts into ${DIST_DIR} (target=${TARGET_DIR}) ==="
  CARGO_TARGET_DIR="${TARGET_DIR}" nice -n 19 "${ROOT_DIR}/scripts/build-android.sh" "${DIST_DIR}"
fi

for required in libaegon.so libaegon_dsp_skel.so; do
  if [[ ! -f "${DIST_DIR}/${required}" ]]; then
    echo "ERROR: Missing ${DIST_DIR}/${required}. Run without --skip-native or pass --dist-dir." >&2
    exit 1
  fi
done

HEADER_SRC="${DIST_DIR}/aegon.h"
if [[ ! -f "${HEADER_SRC}" ]]; then
  HEADER_SRC="${ROOT_DIR}/include/aegon.h"
fi
if [[ ! -f "${HEADER_SRC}" ]]; then
  echo "ERROR: Missing aegon.h in ${DIST_DIR} and ${ROOT_DIR}/include" >&2
  exit 1
fi

JNILIBS_DIR="${MODULE_DIR}/src/main/jniLibs/arm64-v8a"
ASSETS_DSP_DIR="${MODULE_DIR}/src/main/assets/dsp"
PREBUILT_INC_DIR="${MODULE_DIR}/src/main/cpp/prebuilt/include"

mkdir -p "${JNILIBS_DIR}" "${ASSETS_DSP_DIR}" "${PREBUILT_INC_DIR}"
cp -f "${DIST_DIR}/libaegon.so" "${JNILIBS_DIR}/libaegon.so"
cp -f "${DIST_DIR}/libaegon_dsp_skel.so" "${ASSETS_DSP_DIR}/libaegon_dsp_skel.so"
cp -f "${HEADER_SRC}" "${PREBUILT_INC_DIR}/aegon.h"

# Guardrail: Hexagon ELF32 skeleton must NEVER exist inside jniLibs/.
rm -f "${JNILIBS_DIR}/libaegon_dsp_skel.so"

echo "=== Synced native inputs into android/aegon-sdk/aegon-android/ ==="
ls -lh "${JNILIBS_DIR}/libaegon.so" "${ASSETS_DSP_DIR}/libaegon_dsp_skel.so" "${PREBUILT_INC_DIR}/aegon.h"

stop_gradle() {
  echo "=== Stopping Gradle daemons ==="
  (cd "${SDK_DIR}" && ./gradlew --stop) >/dev/null 2>&1 || true
}
trap stop_gradle EXIT

if [[ -z "${ANDROID_HOME:-}" ]] && [[ -z "${ANDROID_SDK_ROOT:-}" ]] && [[ -d "${HOME}/Android/Sdk" ]]; then
  export ANDROID_HOME="${HOME}/Android/Sdk"
fi

echo "=== Building release AAR & local Maven repo (version=${VERSION}) ==="
(
  cd "${SDK_DIR}"
  nice -n 19 ./gradlew --no-daemon \
    :aegon-android:assembleRelease \
    :aegon-android:publishReleasePublicationToLocalStagingRepository \
    :aegon-android:zipLocalMavenRepo \
    "-PaegonVersion=${VERSION}"
)

BUILT_AAR="${MODULE_DIR}/build/outputs/aar/aegon-android-release.aar"
BUILT_ZIP="${MODULE_DIR}/build/distributions/aegon-android-${VERSION}-maven.zip"

if [[ ! -f "${BUILT_AAR}" ]]; then
  echo "ERROR: Expected AAR not found at ${BUILT_AAR}" >&2
  exit 1
fi
if [[ ! -f "${BUILT_ZIP}" ]]; then
  echo "ERROR: Expected Maven zip not found at ${BUILT_ZIP}" >&2
  exit 1
fi

mkdir -p "${OUT_DIR}"
OUT_AAR="${OUT_DIR}/aegon-android-${VERSION}.aar"
OUT_ZIP="${OUT_DIR}/aegon-android-${VERSION}-maven.zip"
cp -f "${BUILT_AAR}" "${OUT_AAR}"
cp -f "${BUILT_ZIP}" "${OUT_ZIP}"

echo "=== Verifying built AAR ==="
"${ROOT_DIR}/scripts/verify-aar.sh" "${OUT_AAR}"

echo "=== Writing SHA256SUMS.txt ==="
(
  cd "${OUT_DIR}"
  sha256sum "$(basename "${OUT_AAR}")" "$(basename "${OUT_ZIP}")" > SHA256SUMS.txt
)

ls -lh "${OUT_AAR}" "${OUT_ZIP}" "${OUT_DIR}/SHA256SUMS.txt"
cat "${OUT_DIR}/SHA256SUMS.txt"
