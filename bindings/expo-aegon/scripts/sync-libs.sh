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
  $(basename "$0") --from-tarball <aegon-native-android-<ver>.tar.gz>

Syncs Aegon's Android native libraries (arm64-v8a + x86_64), Hexagon v75 DSP
skeleton + SHA-256 sidecar, and C ABI header into expo-aegon's gitignored
android/prebuilt/ directory:

  android/prebuilt/lib/arm64-v8a/libaegon.so
  android/prebuilt/lib/x86_64/libaegon.so
  android/prebuilt/dsp/libaegon_dsp_skel.so
  android/prebuilt/dsp/libaegon_dsp_skel.so.sha256
  android/prebuilt/include/aegon.h

Options:
  --target-dir <dir>     CARGO_TARGET_DIR passed to scripts/build-android.sh
                         (default: \${CARGO_TARGET_DIR:-/tmp/aegon-target-expo-aegon})
  --dist-dir <dir>       Output/input directory for build artifacts
                         (default: /tmp/aegon-android-dist)
  --skip-build           Skip running build-android.sh; copy from --dist-dir
  --from-tarball <path>  Extract and sync from an Aegon Android native release tarball
  -h, --help             Show this help message

NOTE: libaegon_dsp_skel.so is a Hexagon ELF32 binary and stays under dsp/
(staged into assets/dsp/ by Gradle, never jniLibs/).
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
#   bytes 18..19: e_machine LE (b7 00 = 183 EM_AARCH64, 3e 00 = 62 EM_X86_64, a4 00 = 164 EM_QDSP6)
verify_elf() {
  local filepath="$1"
  local expected_class="$2"    # "02" (ELF64) or "01" (ELF32)
  local expected_machine="$3"  # "b7 00" (AArch64), "3e 00" (x86_64), or "a4 00" (Hexagon)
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

sha256_file() {
  local filepath="$1"
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "${filepath}" | awk '{print tolower($1)}'
  else
    shasum -a 256 "${filepath}" | awk '{print tolower($1)}'
  fi
}

verify_dsp_sha256() {
  local dsp_file="$1"
  local sha_file="$2"
  if [[ ! -f "${sha_file}" ]]; then
    echo "ERROR: Missing Hexagon DSP SHA-256 file: ${sha_file}" >&2
    return 1
  fi
  local expected actual
  expected="$(awk 'NR==1 {print tolower($1)}' "${sha_file}")"
  if ! [[ "${expected}" =~ ^[0-9a-f]{64}$ ]]; then
    echo "ERROR: Malformed SHA-256 in ${sha_file}: '${expected}'" >&2
    return 1
  fi
  actual="$(sha256_file "${dsp_file}")"
  if [[ "${actual}" != "${expected}" ]]; then
    echo "ERROR: SHA-256 mismatch for ${dsp_file}: expected ${expected}, got ${actual}" >&2
    return 1
  fi
}

TEMP_EXTRACT_DIR=""
cleanup() {
  if [[ -n "${TEMP_EXTRACT_DIR}" && -d "${TEMP_EXTRACT_DIR}" ]]; then
    rm -rf "${TEMP_EXTRACT_DIR}"
  fi
}
trap cleanup EXIT

SOURCE_ROOT=""
if [[ -n "${FROM_TARBALL}" ]]; then
  TEMP_EXTRACT_DIR="$(mktemp -d "${TMPDIR:-/tmp}/aegon-tarball-XXXXXX")"
  echo "=== Extracting Aegon native tarball: ${FROM_TARBALL} ==="
  tar -xzf "${FROM_TARBALL}" -C "${TEMP_EXTRACT_DIR}"

  if [[ -d "${TEMP_EXTRACT_DIR}/lib" && -d "${TEMP_EXTRACT_DIR}/dsp" ]]; then
    SOURCE_ROOT="${TEMP_EXTRACT_DIR}"
  else
    TOP_ENTRIES=("${TEMP_EXTRACT_DIR}"/*)
    if [[ ${#TOP_ENTRIES[@]} -eq 1 && -d "${TOP_ENTRIES[0]}" ]]; then
      SOURCE_ROOT="${TOP_ENTRIES[0]}"
    else
      echo "ERROR: Unexpected archive layout in ${FROM_TARBALL} (expected lib/, dsp/, include/)" >&2
      exit 1
    fi
  fi
else
  if [[ "${SKIP_BUILD}" -eq 0 ]]; then
    echo "=== Building Aegon Android artifacts into ${DIST_DIR} (CARGO_TARGET_DIR=${TARGET_DIR}) ==="
    CARGO_TARGET_DIR="${TARGET_DIR}" "${AEGON_ROOT}/scripts/build-android.sh" "${DIST_DIR}"
  fi
  if [[ ! -d "${DIST_DIR}" ]]; then
    echo "ERROR: Dist directory not found: ${DIST_DIR}" >&2
    exit 1
  fi
  SOURCE_ROOT="${DIST_DIR}"
fi

SRC_ARM64="${SOURCE_ROOT}/lib/arm64-v8a/libaegon.so"
SRC_X86_64="${SOURCE_ROOT}/lib/x86_64/libaegon.so"
SRC_DSP_SKEL="${SOURCE_ROOT}/dsp/libaegon_dsp_skel.so"
SRC_DSP_SHA="${SOURCE_ROOT}/dsp/libaegon_dsp_skel.so.sha256"
SRC_HEADER="${SOURCE_ROOT}/include/aegon.h"

for req in "${SRC_ARM64}" "${SRC_X86_64}" "${SRC_DSP_SKEL}" "${SRC_DSP_SHA}" "${SRC_HEADER}"; do
  if [[ ! -f "${req}" ]]; then
    echo "ERROR: Missing required native artifact: ${req}" >&2
    exit 1
  fi
done

echo "=== Verifying ELF headers and DSP SHA-256 ==="
verify_elf "${SRC_ARM64}" "02" "b7 00" "ELF64 AArch64 (lib/arm64-v8a/libaegon.so)"
verify_elf "${SRC_X86_64}" "02" "3e 00" "ELF64 x86-64 (lib/x86_64/libaegon.so)"
verify_elf "${SRC_DSP_SKEL}" "01" "a4 00" "ELF32 Hexagon QDSP6 (dsp/libaegon_dsp_skel.so)"
verify_dsp_sha256 "${SRC_DSP_SKEL}" "${SRC_DSP_SHA}"

PREBUILT_DIR="${PKG_DIR}/android/prebuilt"
rm -rf "${PREBUILT_DIR}"
mkdir -p \
  "${PREBUILT_DIR}/lib/arm64-v8a" \
  "${PREBUILT_DIR}/lib/x86_64" \
  "${PREBUILT_DIR}/dsp" \
  "${PREBUILT_DIR}/include"

cp -f "${SRC_ARM64}" "${PREBUILT_DIR}/lib/arm64-v8a/libaegon.so"
cp -f "${SRC_X86_64}" "${PREBUILT_DIR}/lib/x86_64/libaegon.so"
cp -f "${SRC_DSP_SKEL}" "${PREBUILT_DIR}/dsp/libaegon_dsp_skel.so"
cp -f "${SRC_DSP_SHA}" "${PREBUILT_DIR}/dsp/libaegon_dsp_skel.so.sha256"
cp -f "${SRC_HEADER}" "${PREBUILT_DIR}/include/aegon.h"

chmod 0755 \
  "${PREBUILT_DIR}/lib/arm64-v8a/libaegon.so" \
  "${PREBUILT_DIR}/lib/x86_64/libaegon.so" \
  "${PREBUILT_DIR}/dsp/libaegon_dsp_skel.so"
chmod 0644 \
  "${PREBUILT_DIR}/dsp/libaegon_dsp_skel.so.sha256" \
  "${PREBUILT_DIR}/include/aegon.h"

# Guardrail: never allow the Hexagon ELF32 skeleton under lib/.
if find "${PREBUILT_DIR}/lib" -type f -name '*dsp_skel*' | grep -q .; then
  echo "ERROR: Guardrail violated — DSP skeleton found under ${PREBUILT_DIR}/lib" >&2
  exit 1
fi

verify_elf "${PREBUILT_DIR}/lib/arm64-v8a/libaegon.so" "02" "b7 00" "ELF64 AArch64 (arm64-v8a/libaegon.so)"
verify_elf "${PREBUILT_DIR}/lib/x86_64/libaegon.so" "02" "3e 00" "ELF64 x86-64 (x86_64/libaegon.so)"
verify_elf "${PREBUILT_DIR}/dsp/libaegon_dsp_skel.so" "01" "a4 00" "ELF32 Hexagon QDSP6 (dsp/libaegon_dsp_skel.so)"
verify_dsp_sha256 "${PREBUILT_DIR}/dsp/libaegon_dsp_skel.so" "${PREBUILT_DIR}/dsp/libaegon_dsp_skel.so.sha256"

echo "=== Synced Aegon prebuilt artifacts into ${PREBUILT_DIR} ==="
ls -lh \
  "${PREBUILT_DIR}/lib/arm64-v8a/libaegon.so" \
  "${PREBUILT_DIR}/lib/x86_64/libaegon.so" \
  "${PREBUILT_DIR}/dsp/libaegon_dsp_skel.so" \
  "${PREBUILT_DIR}/dsp/libaegon_dsp_skel.so.sha256" \
  "${PREBUILT_DIR}/include/aegon.h"
