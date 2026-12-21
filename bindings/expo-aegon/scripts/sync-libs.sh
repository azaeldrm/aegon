#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PKG_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
AEGON_ROOT="$(cd "${PKG_DIR}/../.." && pwd)"

DIST_DIR="/tmp/aegon-android-dist"
TARGET_DIR="${CARGO_TARGET_DIR:-/tmp/aegon-target-expo-aegon}"
SKIP_BUILD=0
FROM_TARBALL=""
DIST_DIR_SET=0
TARGET_DIR_SET=0

usage() {
  cat <<EOF
Usage:
  $(basename "$0") [--target-dir <dir>] [--dist-dir <dir>]
  $(basename "$0") --skip-build [--dist-dir <dir>]
  $(basename "$0") --from-tarball <aegon-native-android-arm64-<ver>.tar.gz>

Syncs Aegon's Android ARM64 library (libaegon.so), Hexagon v75 DSP skeleton
(libaegon_dsp_skel.so), and C ABI header (aegon.h) into the required expo-aegon
Android packaging locations:

  libaegon.so          -> android/src/main/jniLibs/arm64-v8a/libaegon.so
  aegon.h              -> android/src/main/cpp/include/aegon.h
  libaegon_dsp_skel.so -> android/src/main/assets/dsp/libaegon_dsp_skel.so

Options:
  --target-dir <dir>     CARGO_TARGET_DIR passed to scripts/build-android.sh
                         (default: \${CARGO_TARGET_DIR:-/tmp/aegon-target-expo-aegon})
  --dist-dir <dir>       Output/input directory for build artifacts
                         (default: /tmp/aegon-android-dist)
  --skip-build           Skip running build-android.sh; copy from --dist-dir
  --from-tarball <path>  Extract and sync from an Aegon Android native release tarball
  -h, --help             Show this help message

NOTE: libaegon_dsp_skel.so is a Hexagon ELF32 binary and MUST live under assets/dsp/
(never jniLibs/arm64-v8a/), or Android PackageManager will reject the APK.
EOF
}

require_arg() {
  if [[ $# -lt 2 || -z "$2" ]]; then
    echo "ERROR: Option $1 requires a value." >&2
    usage >&2
    exit 1
  fi
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --skip-build)
      SKIP_BUILD=1
      shift
      ;;
    --dist-dir)
      require_arg "$@"
      DIST_DIR="$2"
      DIST_DIR_SET=1
      shift 2
      ;;
    --target-dir)
      require_arg "$@"
      TARGET_DIR="$2"
      TARGET_DIR_SET=1
      shift 2
      ;;
    --from-tarball)
      require_arg "$@"
      FROM_TARBALL="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "ERROR: Unknown option: $1" >&2
      usage >&2
      exit 1
      ;;
  esac
done

if [[ -n "${FROM_TARBALL}" ]]; then
  if [[ "${DIST_DIR_SET}" -eq 1 || "${TARGET_DIR_SET}" -eq 1 ]]; then
    echo "ERROR: --from-tarball cannot be combined with --dist-dir or --target-dir." >&2
    exit 1
  fi
  if [[ ! -f "${FROM_TARBALL}" ]]; then
    echo "ERROR: Tarball not found: ${FROM_TARBALL}" >&2
    exit 1
  fi
fi

# Verify ELF header using raw ELF identification bytes (portable across Linux/macOS):
#   bytes 0..3: 7f 45 4c 46 (\x7fELF)
#   byte 4:     EI_CLASS  (01 = ELF32, 02 = ELF64)
#   byte 5:     EI_DATA   (01 = little-endian)
#   bytes 18..19: e_machine LE (b7 00 = 183 EM_AARCH64, a4 00 = 164 EM_QDSP6/Hexagon)
verify_elf() {
  local filepath="$1"
  local expected_class="$2"    # "02" (ELF64) or "01" (ELF32)
  local expected_machine="$3"  # "b7 00" (AArch64) or "a4 00" (Hexagon)
  local label="$4"

  if [[ ! -f "${filepath}" ]]; then
    echo "ERROR: Missing binary for ELF verification: ${filepath}" >&2
    return 1
  fi

  local hdr_bytes
  hdr_bytes="$(od -An -tx1 -N 20 "${filepath}" | tr -s '[:space:]' ' ' | sed 's/^ //; s/ $//')"
  # shellcheck disable=SC2206
  local b=(${hdr_bytes})
  if [[ ${#b[@]} -lt 20 ]]; then
    echo "ERROR: ${filepath} is too small to be a valid ELF binary (${#b[@]} bytes)." >&2
    return 1
  fi

  local magic="${b[0]} ${b[1]} ${b[2]} ${b[3]}"
  local ei_class="${b[4]}"
  local ei_data="${b[5]}"
  local e_machine="${b[18]} ${b[19]}"

  if [[ "${magic}" != "7f 45 4c 46" ]]; then
    echo "ERROR: ${filepath} is not an ELF binary (magic=${magic}, expected ${label})." >&2
    return 1
  fi
  if [[ "${ei_data}" != "01" ]]; then
    echo "ERROR: ${filepath} is not little-endian ELF (EI_DATA=${ei_data}, expected ${label})." >&2
    return 1
  fi
  if [[ "${ei_class}" != "${expected_class}" || "${e_machine}" != "${expected_machine}" ]]; then
    echo "ERROR: ${filepath} has wrong ELF class/machine (EI_CLASS=${ei_class}, e_machine=${e_machine}; expected ${label})." >&2
    if command -v file >/dev/null 2>&1; then
      file "${filepath}" >&2 || true
    fi
    return 1
  fi
}

find_unique_file() {
  local root_dir="$1"
  local filename="$2"
  local matches=()
  while IFS= read -r -d '' path; do
    matches+=("${path}")
  done < <(find "${root_dir}" -type f -name "${filename}" -print0)

  if [[ ${#matches[@]} -eq 0 ]]; then
    echo "ERROR: Could not find '${filename}' under ${root_dir}" >&2
    return 1
  fi
  if [[ ${#matches[@]} -gt 1 ]]; then
    echo "ERROR: Found multiple '${filename}' files under ${root_dir}:" >&2
    printf '  %s\n' "${matches[@]}" >&2
    return 1
  fi
  printf '%s\n' "${matches[0]}"
}

TEMP_EXTRACT_DIR=""
cleanup() {
  if [[ -n "${TEMP_EXTRACT_DIR}" && -d "${TEMP_EXTRACT_DIR}" ]]; then
    rm -rf "${TEMP_EXTRACT_DIR}"
  fi
}
trap cleanup EXIT

SRC_LIBAEGON=""
SRC_DSP_SKEL=""
SRC_HEADER=""

if [[ -n "${FROM_TARBALL}" ]]; then
  TEMP_EXTRACT_DIR="$(mktemp -d /tmp/aegon-tarball-XXXXXX)"
  echo "=== Extracting Aegon native tarball: ${FROM_TARBALL} ==="
  tar -xzf "${FROM_TARBALL}" -C "${TEMP_EXTRACT_DIR}"

  SRC_LIBAEGON="$(find_unique_file "${TEMP_EXTRACT_DIR}" "libaegon.so")"
  SRC_DSP_SKEL="$(find_unique_file "${TEMP_EXTRACT_DIR}" "libaegon_dsp_skel.so")"
  SRC_HEADER="$(find_unique_file "${TEMP_EXTRACT_DIR}" "aegon.h")"
else
  if [[ "${SKIP_BUILD}" -eq 0 ]]; then
    echo "=== Building Aegon Android artifacts into ${DIST_DIR} (CARGO_TARGET_DIR=${TARGET_DIR}) ==="
    CARGO_TARGET_DIR="${TARGET_DIR}" "${AEGON_ROOT}/scripts/build-android.sh" "${DIST_DIR}"
  fi

  if [[ ! -d "${DIST_DIR}" ]]; then
    echo "ERROR: Dist directory not found: ${DIST_DIR}" >&2
    exit 1
  fi

  SRC_LIBAEGON="${DIST_DIR}/libaegon.so"
  [[ -f "${SRC_LIBAEGON}" ]] || SRC_LIBAEGON="$(find_unique_file "${DIST_DIR}" "libaegon.so")"

  SRC_DSP_SKEL="${DIST_DIR}/libaegon_dsp_skel.so"
  [[ -f "${SRC_DSP_SKEL}" ]] || SRC_DSP_SKEL="$(find_unique_file "${DIST_DIR}" "libaegon_dsp_skel.so")"

  SRC_HEADER="${DIST_DIR}/aegon.h"
  [[ -f "${SRC_HEADER}" ]] || SRC_HEADER="$(find_unique_file "${DIST_DIR}" "aegon.h")"
fi

echo "=== Verifying ELF classes and target machines ==="
verify_elf "${SRC_LIBAEGON}" "02" "b7 00" "ELF64 AArch64 (libaegon.so)"
verify_elf "${SRC_DSP_SKEL}" "01" "a4 00" "ELF32 Hexagon QDSP6 (libaegon_dsp_skel.so)"

JNILIBS_ROOT="${PKG_DIR}/android/src/main/jniLibs"
JNILIBS_DIR="${JNILIBS_ROOT}/arm64-v8a"
ASSETS_DSP_DIR="${PKG_DIR}/android/src/main/assets/dsp"
CPP_INCLUDE_DIR="${PKG_DIR}/android/src/main/cpp/include"

mkdir -p "${JNILIBS_DIR}" "${ASSETS_DSP_DIR}" "${CPP_INCLUDE_DIR}"

cp -f "${SRC_LIBAEGON}" "${JNILIBS_DIR}/libaegon.so"
cp -f "${SRC_DSP_SKEL}" "${ASSETS_DSP_DIR}/libaegon_dsp_skel.so"
cp -f "${SRC_HEADER}" "${CPP_INCLUDE_DIR}/aegon.h"

# Guardrail: never allow the Hexagon ELF32 skeleton inside jniLibs/.
find "${JNILIBS_ROOT}" -type f -name '*dsp_skel*' -delete
if find "${JNILIBS_ROOT}" -type f -name '*dsp_skel*' | grep -q .; then
  echo "ERROR: Guardrail violated — DSP skeleton found inside ${JNILIBS_ROOT}" >&2
  exit 1
fi

# Re-verify synced targets on disk.
verify_elf "${JNILIBS_DIR}/libaegon.so" "02" "b7 00" "ELF64 AArch64 (libaegon.so)"
verify_elf "${ASSETS_DSP_DIR}/libaegon_dsp_skel.so" "01" "a4 00" "ELF32 Hexagon QDSP6 (libaegon_dsp_skel.so)"

echo "=== Synced Aegon artifacts into expo-aegon ==="
ls -lh \
  "${JNILIBS_DIR}/libaegon.so" \
  "${ASSETS_DSP_DIR}/libaegon_dsp_skel.so" \
  "${CPP_INCLUDE_DIR}/aegon.h"

if command -v file >/dev/null 2>&1; then
  file "${JNILIBS_DIR}/libaegon.so"
  file "${ASSETS_DSP_DIR}/libaegon_dsp_skel.so"
fi
