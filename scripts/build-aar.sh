#!/usr/bin/env bash
set -euo pipefail

SCRIPTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPTS_DIR}/.." && pwd)"
source "${SCRIPTS_DIR}/lib/cli.sh"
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

Builds the Aegon Android SDK library (.aar) and local Maven repository zip
for arm64-v8a and x86_64, then verifies the resulting AAR with scripts/verify-aar.sh.

Options:
  --version <V>        SDK/Maven version (default: VERSION_NAME in android/aegon-sdk/gradle.properties)
  --dist-dir <D>       Native build output directory with lib/, dsp/, include/ layout
                       (default: /tmp/aegon-android-dist)
  --target-dir <T>     Cargo target directory (default: \$CARGO_TARGET_DIR or /tmp/aegon-target-aar)
  --out <O>            Output directory for .aar and -maven.zip (default: <dist-dir>/aar)
  --skip-native        Reuse existing lib/, dsp/, include/ artifacts in --dist-dir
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
VERSION="$(strip_v_prefix "${VERSION}")"

if [[ -z "${OUT_DIR}" ]]; then
  OUT_DIR="${DIST_DIR}/aar"
fi

if [[ "${SKIP_NATIVE}" -eq 0 ]]; then
  echo "=== Building native Android artifacts into ${DIST_DIR} (target=${TARGET_DIR}) ==="
  CARGO_TARGET_DIR="${TARGET_DIR}" nice -n 19 "${ROOT_DIR}/scripts/build-android.sh" "${DIST_DIR}"
fi

REQUIRED_FILES=(
  "lib/arm64-v8a/libaegon.so"
  "lib/x86_64/libaegon.so"
  "dsp/libaegon_dsp_skel.so"
  "dsp/libaegon_dsp_skel.so.sha256"
  "dsp/libaegon_dsp_skel_v68.so"
  "dsp/libaegon_dsp_skel_v68.so.sha256"
  "include/aegon.h"
)

missing=0
for rel in "${REQUIRED_FILES[@]}"; do
  if [[ ! -f "${DIST_DIR}/${rel}" ]]; then
    echo "ERROR: Missing required input ${DIST_DIR}/${rel}. Run without --skip-native or pass a complete --dist-dir." >&2
    missing=1
  fi
done
if [[ "${missing}" -ne 0 ]]; then
  exit 1
fi

DSP_SKELS=(
  "libaegon_dsp_skel.so"
  "libaegon_dsp_skel_v68.so"
)

for skel_name in "${DSP_SKELS[@]}"; do
  DSP_SRC="${DIST_DIR}/dsp/${skel_name}"
  DSP_SHA_SRC="${DIST_DIR}/dsp/${skel_name}.sha256"
  EXPECTED_DSP_SHA="$(read_sha256_sidecar "${DSP_SHA_SRC}")"
  if [[ ! "${EXPECTED_DSP_SHA}" =~ ^[0-9a-f]{64}$ ]]; then
    echo "ERROR: Malformed SHA-256 sidecar in ${DSP_SHA_SRC}: $(cat "${DSP_SHA_SRC}")" >&2
    exit 1
  fi
  ACTUAL_DSP_SHA="$(sha256_of_file "${DSP_SRC}")"
  if [[ "${ACTUAL_DSP_SHA}" != "${EXPECTED_DSP_SHA}" ]]; then
    echo "ERROR: DSP skeleton SHA-256 mismatch for ${DSP_SRC}: expected ${EXPECTED_DSP_SHA} from ${DSP_SHA_SRC}, got ${ACTUAL_DSP_SHA}" >&2
    exit 1
  fi
done

JNILIBS_ROOT="${MODULE_DIR}/src/main/jniLibs"
ASSETS_DSP_DIR="${MODULE_DIR}/src/main/assets/dsp"
PREBUILT_ROOT="${MODULE_DIR}/src/main/cpp/prebuilt"
PREBUILT_INC_DIR="${PREBUILT_ROOT}/include"

rm -rf "${JNILIBS_ROOT}" "${ASSETS_DSP_DIR}" "${PREBUILT_ROOT}"

mkdir -p \
  "${JNILIBS_ROOT}/arm64-v8a" \
  "${JNILIBS_ROOT}/x86_64" \
  "${ASSETS_DSP_DIR}" \
  "${PREBUILT_INC_DIR}"

cp -f "${DIST_DIR}/lib/arm64-v8a/libaegon.so" "${JNILIBS_ROOT}/arm64-v8a/libaegon.so"
cp -f "${DIST_DIR}/lib/x86_64/libaegon.so" "${JNILIBS_ROOT}/x86_64/libaegon.so"
for skel_name in "${DSP_SKELS[@]}"; do
  cp -f "${DIST_DIR}/dsp/${skel_name}" "${ASSETS_DSP_DIR}/${skel_name}"
  cp -f "${DIST_DIR}/dsp/${skel_name}.sha256" "${ASSETS_DSP_DIR}/${skel_name}.sha256"
done
cp -f "${DIST_DIR}/include/aegon.h" "${PREBUILT_INC_DIR}/aegon.h"

echo "=== Synced native inputs into android/aegon-sdk/aegon-android/ ==="
ls -lh \
  "${JNILIBS_ROOT}/arm64-v8a/libaegon.so" \
  "${JNILIBS_ROOT}/x86_64/libaegon.so" \
  "${ASSETS_DSP_DIR}/libaegon_dsp_skel.so" \
  "${ASSETS_DSP_DIR}/libaegon_dsp_skel.so.sha256" \
  "${ASSETS_DSP_DIR}/libaegon_dsp_skel_v68.so" \
  "${ASSETS_DSP_DIR}/libaegon_dsp_skel_v68.so.sha256" \
  "${PREBUILT_INC_DIR}/aegon.h"

if [[ -z "${ANDROID_HOME:-}" ]]; then
  RESOLVED_ANDROID_HOME="$(resolve_android_home)"
  if [[ -n "${RESOLVED_ANDROID_HOME}" ]]; then
    export ANDROID_HOME="${RESOLVED_ANDROID_HOME}"
  fi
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
