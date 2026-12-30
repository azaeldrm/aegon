#!/usr/bin/env bash
set -euo pipefail

SCRIPTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPTS_DIR}/.." && pwd)"
source "${SCRIPTS_DIR}/lib/cli.sh"
HEADER_PATH="${ROOT_DIR}/include/aegon.h"
SELF_TEST=0
AAR_PATH=""

usage() {
  cat <<EOF
Usage: $(basename "$0") [--self-test] [--header <aegon.h>] <path-to-aar>

Verifies an Aegon Android SDK AAR meets all packaging, ABI, ELF, alignment,
DT_SONAME, path-leak, DSP checksum, attribution, manifest, ProGuard, export,
and zero-SDK invariants:
  1. Zero proprietary vendor SDK traces in AAR and classes.jar
     (QNN, SNPE, Hexagon SDK, LiteRT, qaic, HMX, Qualcomm, vendor notices)
  2. No libcdsprpc.so (or other *dsprpc.so) bundled anywhere, and no
     libaegon_dsp_skel.so, libaegon_dsp_skel_v68.so, or libc++_shared.so under jni/
  3. jni/ contains ONLY supported ABIs (arm64-v8a, x86_64), allowed libraries
     (libaegon.so, libaegon_jni.so), valid ELF binaries, and ZERO ELF32 binaries
  4. Required dual-ABI ELF64 libraries present with matching e_machine:
     arm64-v8a (AArch64=183) and x86_64 (x86-64=62)
  5. Every ELF64 .so has PT_LOAD p_align >= 0x4000, clean DT_NEEDED (bare
     libaegon.so on libaegon_jni.so, no host paths or libc++_shared.so),
     DT_SONAME=libaegon.so on both libaegon.so, and zero build-machine path leaks
  6. assets/dsp/libaegon_dsp_skel.so and assets/dsp/libaegon_dsp_skel_v68.so are
     ELF32 Hexagon (e_machine=164), match their .sha256 sidecars, and have zero
     build-machine path leaks
  7. AndroidManifest.xml declares <uses-native-library android:name="libcdsprpc.so" android:required="false" />
  8. proguard.txt (consumer rules) present and keeps dev.aegoninfer.aegon.AegonNative
  9. classes.jar present with non-empty META-INF/dev.aegoninfer.aegon/LICENSE
     (and non-empty NOTICE if present)
 10. Both arm64-v8a and x86_64 libaegon.so export the exact set of aegon_*
     functions declared in include/aegon.h and zero unexpected symbols

Options:
  --self-test         Verify <path-to-aar>, then build tampered copies in a temp dir
                      and assert that each violation is rejected for the expected reason.
  --header <path>     Path to aegon.h (default: <repo>/include/aegon.h)
  -h, --help          Show this help message
EOF
}


while [[ $# -gt 0 ]]; do
  case "$1" in
    --self-test)
      SELF_TEST=1
      shift
      ;;
    --header)
      require_opt_arg "$1" "$#"
      HEADER_PATH="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    -*)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 1
      ;;
    *)
      if [[ -n "${AAR_PATH}" ]]; then
        echo "ERROR: Unexpected extra argument: $1" >&2
        usage >&2
        exit 1
      fi
      AAR_PATH="$1"
      shift
      ;;
  esac
done

if [[ -z "${AAR_PATH}" ]]; then
  echo "ERROR: Missing <path-to-aar>" >&2
  usage >&2
  exit 1
fi

if [[ ! -f "${AAR_PATH}" ]]; then
  echo "ERROR: AAR not found: ${AAR_PATH}" >&2
  exit 1
fi

if [[ ! -f "${HEADER_PATH}" ]]; then
  echo "ERROR: Header not found: ${HEADER_PATH}" >&2
  exit 1
fi

run_verify() {
  local target_aar="$1"
  PYTHONPATH="${SCRIPTS_DIR}${PYTHONPATH:+:${PYTHONPATH}}" python3 -B "${SCRIPTS_DIR}/verify-aar/verify.py" "${target_aar}" "${HEADER_PATH}"
}

run_verify "${AAR_PATH}"

if [[ "${SELF_TEST}" -eq 1 ]]; then
  echo ""
  echo "=== Running verify-aar.sh --self-test against tampered copies ==="
  TMP_DIR="$(mktemp -d)"
  trap 'rm -rf "${TMP_DIR}"' EXIT

  PYTHONPATH="${SCRIPTS_DIR}${PYTHONPATH:+:${PYTHONPATH}}" python3 -B "${SCRIPTS_DIR}/verify-aar/self_test.py" "${AAR_PATH}" "${HEADER_PATH}" "${TMP_DIR}" "$0"
fi
