#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PKG_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
AEGON_ROOT="$(cd "${PKG_DIR}/../.." && pwd)"

DIST_DIR="/tmp/aegon-android-dist"
SKIP_BUILD=0

usage() {
  cat <<EOF
Usage: $(basename "$0") [--skip-build] [--dist-dir <dir>]

Builds Aegon's Android ARM64 library (libaegon.so) and Hexagon v75 DSP skeleton
(libaegon_dsp_skel.so) using ${AEGON_ROOT}/scripts/build-android.sh, then copies
each artifact into the required expo-aegon Android packaging locations:

  libaegon.so          -> android/src/main/jniLibs/arm64-v8a/libaegon.so
  aegon.h              -> android/src/main/cpp/include/aegon.h
  libaegon_dsp_skel.so -> android/src/main/assets/dsp/libaegon_dsp_skel.so

NOTE: libaegon_dsp_skel.so is a Hexagon ELF32 binary and MUST live under assets/dsp/
(never jniLibs/arm64-v8a/), or Android PackageManager will reject the APK.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --skip-build)
      SKIP_BUILD=1
      shift
      ;;
    --dist-dir)
      DIST_DIR="$2"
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

if [[ "${SKIP_BUILD}" -eq 0 ]]; then
  echo "=== Building Aegon Android artifacts into ${DIST_DIR} ==="
  "${AEGON_ROOT}/scripts/build-android.sh" "${DIST_DIR}"
fi

for required in libaegon.so libaegon_dsp_skel.so aegon.h; do
  if [[ ! -f "${DIST_DIR}/${required}" ]]; then
    echo "ERROR: Missing ${DIST_DIR}/${required}" >&2
    exit 1
  fi
done

JNILIBS_DIR="${PKG_DIR}/android/src/main/jniLibs/arm64-v8a"
ASSETS_DSP_DIR="${PKG_DIR}/android/src/main/assets/dsp"
CPP_INCLUDE_DIR="${PKG_DIR}/android/src/main/cpp/include"

mkdir -p "${JNILIBS_DIR}" "${ASSETS_DSP_DIR}" "${CPP_INCLUDE_DIR}"

cp -f "${DIST_DIR}/libaegon.so" "${JNILIBS_DIR}/libaegon.so"
cp -f "${DIST_DIR}/libaegon_dsp_skel.so" "${ASSETS_DSP_DIR}/libaegon_dsp_skel.so"
cp -f "${DIST_DIR}/aegon.h" "${CPP_INCLUDE_DIR}/aegon.h"

# Guardrail: never allow the Hexagon ELF32 skeleton inside jniLibs/arm64-v8a.
rm -f "${JNILIBS_DIR}/libaegon_dsp_skel.so"

echo "=== Synced Aegon artifacts into expo-aegon ==="
ls -lh \
  "${JNILIBS_DIR}/libaegon.so" \
  "${ASSETS_DSP_DIR}/libaegon_dsp_skel.so" \
  "${CPP_INCLUDE_DIR}/aegon.h"

if command -v file >/dev/null 2>&1; then
  echo "=== Verifying binary architectures ==="
  file "${JNILIBS_DIR}/libaegon.so"
  file "${ASSETS_DSP_DIR}/libaegon_dsp_skel.so"
fi
