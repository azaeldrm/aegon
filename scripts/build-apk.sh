#!/usr/bin/env bash
set -euo pipefail

SCRIPTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPTS_DIR}/.." && pwd)"
source "${SCRIPTS_DIR}/lib/cli.sh"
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

Builds libaegon.so + libaegon_dsp_skel.so + libaegon_dsp_skel_v68.so, syncs them into apps/aegon-bench/,
builds the arm64-v8a release APK (debug-signed unless AEGON_KEYSTORE_PATH is set)
with ./gradlew --no-daemon, verifies packaging, and writes SHA256SUMS.txt.

Options:
  --skip-native        Reuse existing libaegon.so and DSP skeletons in --dist-dir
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
ANDROID_VERSION_NAME="${VERSION#v}"

if [[ "${SKIP_NATIVE}" -eq 0 ]]; then
  echo "=== Building native Android artifacts into ${DIST_DIR} ==="
  CARGO_TARGET_DIR="${TARGET_DIR}" nice -n 19 "${ROOT_DIR}/scripts/build-android.sh" "${DIST_DIR}"
fi

LIB_ARM64_SRC="${DIST_DIR}/lib/arm64-v8a/libaegon.so"
if [[ ! -f "${LIB_ARM64_SRC}" ]]; then
  LIB_ARM64_SRC="${DIST_DIR}/libaegon.so"
fi

if [[ ! -f "${LIB_ARM64_SRC}" ]]; then
  echo "ERROR: Missing arm64-v8a libaegon.so in ${DIST_DIR} (checked lib/arm64-v8a/libaegon.so and libaegon.so)." >&2
  exit 1
fi

DSP_SKELS=(
  "libaegon_dsp_skel.so"
  "libaegon_dsp_skel_v68.so"
)

JNILIBS_ROOT="${APP_DIR}/app/src/main/jniLibs"
JNILIBS_DIR="${JNILIBS_ROOT}/arm64-v8a"
ASSETS_DSP_DIR="${APP_DIR}/app/src/main/assets/dsp"

rm -rf "${JNILIBS_ROOT}" "${ASSETS_DSP_DIR}"
mkdir -p "${JNILIBS_DIR}" "${ASSETS_DSP_DIR}"
cp -f "${LIB_ARM64_SRC}" "${JNILIBS_DIR}/libaegon.so"

for skel_name in "${DSP_SKELS[@]}"; do
  DSP_SRC="${DIST_DIR}/dsp/${skel_name}"
  if [[ ! -f "${DSP_SRC}" ]]; then
    DSP_SRC="${DIST_DIR}/${skel_name}"
  fi
  if [[ ! -f "${DSP_SRC}" ]]; then
    echo "ERROR: Missing ${skel_name} in ${DIST_DIR} (checked dsp/${skel_name} and ${skel_name})." >&2
    exit 1
  fi

  DSP_SHA_SRC="${DIST_DIR}/dsp/${skel_name}.sha256"
  if [[ -f "${DSP_SHA_SRC}" ]]; then
    EXPECTED_DSP_SHA="$(read_sha256_sidecar "${DSP_SHA_SRC}")"
    if [[ ! "${EXPECTED_DSP_SHA}" =~ ^[0-9a-f]{64}$ ]]; then
      echo "ERROR: Malformed SHA-256 sidecar in ${DSP_SHA_SRC}" >&2
      exit 1
    fi
    ACTUAL_DSP_SHA="$(sha256_of_file "${DSP_SRC}")"
    if [[ "${ACTUAL_DSP_SHA}" != "${EXPECTED_DSP_SHA}" ]]; then
      echo "ERROR: DSP skeleton SHA-256 mismatch for ${skel_name}: expected ${EXPECTED_DSP_SHA}, got ${ACTUAL_DSP_SHA}" >&2
      exit 1
    fi
  fi

  cp -f "${DSP_SRC}" "${ASSETS_DSP_DIR}/${skel_name}"
done

echo "=== Synced native artifacts into apps/aegon-bench/ ==="
ls -lh "${JNILIBS_DIR}/libaegon.so" "${ASSETS_DSP_DIR}/libaegon_dsp_skel.so" "${ASSETS_DSP_DIR}/libaegon_dsp_skel_v68.so"
if command -v file >/dev/null 2>&1; then
  file "${JNILIBS_DIR}/libaegon.so"
  file "${ASSETS_DSP_DIR}/libaegon_dsp_skel.so"
  file "${ASSETS_DSP_DIR}/libaegon_dsp_skel_v68.so"
fi

if [[ "${SYNC_ONLY}" -eq 1 ]]; then
  echo "=== --sync-only set; skipping Gradle build ==="
  exit 0
fi

if [[ -z "${ANDROID_HOME:-}" ]]; then
  RESOLVED_ANDROID_HOME="$(resolve_android_home)"
  if [[ -n "${RESOLVED_ANDROID_HOME}" ]]; then
    export ANDROID_HOME="${RESOLVED_ANDROID_HOME}"
  fi
fi

echo "=== Building release APK via Gradle (versionName=${ANDROID_VERSION_NAME}) ==="
(
  cd "${APP_DIR}"
  nice -n 19 ./gradlew --no-daemon assembleRelease "-PaegonVersionName=${ANDROID_VERSION_NAME}"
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
