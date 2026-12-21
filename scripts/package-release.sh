#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

VERSION=""
DIST_DIR=""
APK_PATH=""
AAR_PATH=""
MAVEN_ZIP_PATH=""
OUT_DIR=""
NO_VERIFY_PACKAGES=0

usage() {
  cat <<EOF
Usage: $(basename "$0") --version <ver> --dist-dir <dir> --apk <apk> --aar <aar> [--maven-zip <zip>] --out <dir> [options]

Packages prebuilt Aegon Android release artifacts (builds nothing), generates the
native C/C++ + Hexagon DSP tarball, copies canonical release files, writes
SHA256SUMS.txt, and validates checksums, tarball contents, ELF architectures,
and zero-SDK invariants.

Required options:
  --version <ver>       Release version label (e.g. v0.2.0 or dev-abc1234)
  --dist-dir <dir>      Directory with prebuilt native artifacts (libaegon.so,
                        libaegon_dsp_skel.so, aegon-cli, optional aegon-pack, aegon.h)
  --apk <path>          Path to prebuilt arm64-v8a release APK
  --aar <path>          Path to prebuilt Android SDK AAR
  --out <dir>           Output directory for packaged release artifacts & SHA256SUMS.txt

Optional options:
  --maven-zip <path>    Path to prebuilt local Maven repository zip
  --no-verify-packages  Skip scripts/verify-apk.sh and scripts/verify-aar.sh
                        (for local smoke tests with stub APK/AAR files)
  -h, --help            Show this help message

Outputs written to --out:
  aegon-bench-<ver>-arm64.apk
  aegon-android-<ver>.aar
  aegon-android-<ver>-maven.zip           (when --maven-zip is provided)
  aegon-native-android-arm64-<ver>.tar.gz
  aegon-cli-<ver>-arm64
  SHA256SUMS.txt
EOF
}

require_opt_arg() {
  local opt="$1"
  local remaining="$2"
  if [[ "${remaining}" -lt 2 ]]; then
    echo "ERROR: Option ${opt} requires a value." >&2
    usage >&2
    exit 1
  fi
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --version)
      require_opt_arg "$1" "$#"
      VERSION="$2"
      shift 2
      ;;
    --dist-dir)
      require_opt_arg "$1" "$#"
      DIST_DIR="$2"
      shift 2
      ;;
    --apk)
      require_opt_arg "$1" "$#"
      APK_PATH="$2"
      shift 2
      ;;
    --aar)
      require_opt_arg "$1" "$#"
      AAR_PATH="$2"
      shift 2
      ;;
    --maven-zip)
      require_opt_arg "$1" "$#"
      MAVEN_ZIP_PATH="$2"
      shift 2
      ;;
    --out)
      require_opt_arg "$1" "$#"
      OUT_DIR="$2"
      shift 2
      ;;
    --no-verify-packages)
      NO_VERIFY_PACKAGES=1
      shift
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

missing_args=0
for pair in \
  "--version:${VERSION}" \
  "--dist-dir:${DIST_DIR}" \
  "--apk:${APK_PATH}" \
  "--aar:${AAR_PATH}" \
  "--out:${OUT_DIR}"; do
  opt_name="${pair%%:*}"
  opt_val="${pair#*:}"
  if [[ -z "${opt_val}" ]]; then
    echo "ERROR: Missing required option ${opt_name}" >&2
    missing_args=1
  fi
done
if [[ "${missing_args}" -ne 0 ]]; then
  usage >&2
  exit 1
fi

if [[ "${VERSION}" == *"/"* ]] || [[ "${VERSION}" == *".."* ]]; then
  echo "ERROR: Invalid --version '${VERSION}' (must not contain '/' or '..')." >&2
  exit 1
fi

# Verify required inputs exist.
for required_file in \
  "${DIST_DIR}/libaegon.so" \
  "${DIST_DIR}/libaegon_dsp_skel.so" \
  "${DIST_DIR}/aegon-cli" \
  "${APK_PATH}" \
  "${AAR_PATH}" \
  "${ROOT_DIR}/LICENSE"; do
  if [[ ! -f "${required_file}" ]]; then
    echo "ERROR: Required file not found: ${required_file}" >&2
    exit 1
  fi
done

if [[ -n "${MAVEN_ZIP_PATH}" ]] && [[ ! -f "${MAVEN_ZIP_PATH}" ]]; then
  echo "ERROR: --maven-zip file not found: ${MAVEN_ZIP_PATH}" >&2
  exit 1
fi

HEADER_PATH="${DIST_DIR}/aegon.h"
if [[ ! -f "${HEADER_PATH}" ]]; then
  if [[ -f "${ROOT_DIR}/include/aegon.h" ]]; then
    HEADER_PATH="${ROOT_DIR}/include/aegon.h"
  else
    echo "ERROR: Header aegon.h not found in ${DIST_DIR} or ${ROOT_DIR}/include" >&2
    exit 1
  fi
fi

HAS_AEGON_PACK=0
if [[ -f "${DIST_DIR}/aegon-pack" ]]; then
  HAS_AEGON_PACK=1
fi

GIT_SHA="$(git -C "${ROOT_DIR}" rev-parse --short=12 HEAD 2>/dev/null || echo "unknown")"
GIT_SHA_FULL="$(git -C "${ROOT_DIR}" rev-parse HEAD 2>/dev/null || echo "unknown")"
TAR_EPOCH="${SOURCE_DATE_EPOCH:-$(git -C "${ROOT_DIR}" log -1 --format=%ct 2>/dev/null || echo "1700000000")}"

TAR_TOP="aegon-native-android-arm64-${VERSION}"
TARBALL_NAME="${TAR_TOP}.tar.gz"
APK_FILENAME="aegon-bench-${VERSION}-arm64.apk"
AAR_FILENAME="aegon-android-${VERSION}.aar"
MAVEN_ZIP_FILENAME="aegon-android-${VERSION}-maven.zip"
CLI_FILENAME="aegon-cli-${VERSION}-arm64"

STAGE_DIR="$(mktemp -d)"
cleanup() {
  rm -rf "${STAGE_DIR}"
}
trap cleanup EXIT

TAR_ROOT="${STAGE_DIR}/${TAR_TOP}"
mkdir -p \
  "${TAR_ROOT}/lib/arm64-v8a" \
  "${TAR_ROOT}/dsp" \
  "${TAR_ROOT}/bin" \
  "${TAR_ROOT}/include"

cp -f "${DIST_DIR}/libaegon.so" "${TAR_ROOT}/lib/arm64-v8a/libaegon.so"
cp -f "${DIST_DIR}/libaegon_dsp_skel.so" "${TAR_ROOT}/dsp/libaegon_dsp_skel.so"
cp -f "${DIST_DIR}/aegon-cli" "${TAR_ROOT}/bin/aegon-cli"
chmod 0755 \
  "${TAR_ROOT}/lib/arm64-v8a/libaegon.so" \
  "${TAR_ROOT}/dsp/libaegon_dsp_skel.so" \
  "${TAR_ROOT}/bin/aegon-cli"

PACK_DOC_LINE=""
if [[ "${HAS_AEGON_PACK}" -eq 1 ]]; then
  cp -f "${DIST_DIR}/aegon-pack" "${TAR_ROOT}/bin/aegon-pack"
  chmod 0755 "${TAR_ROOT}/bin/aegon-pack"
  PACK_DOC_LINE="  bin/aegon-pack                 Android arm64-v8a (ELF64 AArch64) on-device model packer CLI"
fi

cp -f "${HEADER_PATH}" "${TAR_ROOT}/include/aegon.h"
cp -f "${ROOT_DIR}/LICENSE" "${TAR_ROOT}/LICENSE"
chmod 0644 "${TAR_ROOT}/include/aegon.h" "${TAR_ROOT}/LICENSE"

{
  cat <<EOF
Aegon Native Android SDK Bundle
===============================

Version:  ${VERSION}
Git SHA:  ${GIT_SHA_FULL} (${GIT_SHA})
Target:   Android arm64-v8a (AArch64) + Qualcomm Hexagon v75 HVX/UDMA DSP

Contents
--------
  lib/arm64-v8a/libaegon.so      Android arm64-v8a (ELF64 AArch64) core inference shared library
  dsp/libaegon_dsp_skel.so       Hexagon v75 DSP skeleton (ELF32 QDSP6, HVX + UDMA, zero HMX)
  bin/aegon-cli                  Android arm64-v8a (ELF64 AArch64) standalone inference CLI
EOF
  if [[ -n "${PACK_DOC_LINE}" ]]; then
    echo "${PACK_DOC_LINE}"
  fi
  cat <<'EOF'
  include/aegon.h                C ABI header for libaegon.so
  LICENSE                        MIT license
  README-native.txt              This file

Linking Against libaegon.so (Android NDK clang)
-----------------------------------------------
Compile and link a native arm64-v8a C/C++ binary or JNI library with NDK clang:

  $ANDROID_NDK_ROOT/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android34-clang \
    -O2 -Iinclude your_app.c \
    -Llib/arm64-v8a -laegon \
    -Wl,-rpath,'$ORIGIN' \
    -o your_app

In an Android APK / CMake project:
  - Place lib/arm64-v8a/libaegon.so into jniLibs/arm64-v8a/, link your JNI
    library with target_link_directories(... "${AEGON_PREBUILT_DIR}") and
    target_link_libraries(... "-l:libaegon.so") so DT_NEEDED always records the
    bare soname "libaegon.so" (libaegon.so also embeds DT_SONAME=libaegon.so),
    and load it via System.loadLibrary("aegon").
  - Add include/ to your C/C++ include directories and #include "aegon.h".

Hexagon DSP Skeleton (dsp/libaegon_dsp_skel.so)
-----------------------------------------------
  - libaegon_dsp_skel.so is a Hexagon v75 ELF32 (QUALCOMM DSP6) shared object.
  - NEVER place libaegon_dsp_skel.so in jniLibs/arm64-v8a/: Android's
    PackageManager rejects ELF32 libraries inside arm64-v8a jniLibs.
  - Bundle it in APK assets (e.g. assets/dsp/libaegon_dsp_skel.so) and extract
    it at runtime to a readable app directory (such as context.filesDir/dsp), or
    push it via adb to a readable directory on the device for CLI binaries.
  - Pass that directory path in aegon_engine_opts_t.dsp_lib_dir when calling
    aegon_engine_create().

Device FastRPC Runtime (libcdsprpc.so) — Never Bundled
------------------------------------------------------
  - Aegon uses zero proprietary vendor SDKs. libcdsprpc.so is provided by the
    Qualcomm Android device itself (vendor partition) and is NEVER bundled in
    this archive or in any Aegon APK/AAR.
  - Android apps that want Hexagon DSP acceleration should declare both of the
    following in AndroidManifest.xml:
      * android:extractNativeLibs="true" on <application>
      * <uses-native-library android:name="libcdsprpc.so" android:required="false" />
    On devices without libcdsprpc.so, Aegon automatically falls back to Vulkan
    or CPU backends when AEGON_BACKEND_AUTO is selected.
EOF
} > "${TAR_ROOT}/README-native.txt"
chmod 0644 "${TAR_ROOT}/README-native.txt"
find "${TAR_ROOT}" -type d -exec chmod 0755 {} +

mkdir -p "${OUT_DIR}"

echo "=== Creating deterministic native tarball: ${OUT_DIR}/${TARBALL_NAME} ==="
tar --sort=name \
    --mtime="@${TAR_EPOCH}" \
    --owner=0 --group=0 --numeric-owner \
    -cf - -C "${STAGE_DIR}" "${TAR_TOP}" \
  | gzip -n -9 > "${OUT_DIR}/${TARBALL_NAME}"

copy_if_different() {
  local src="$1"
  local dst="$2"
  if [[ ! "${src}" -ef "${dst}" ]]; then
    cp -f "${src}" "${dst}"
  fi
}

echo "=== Copying canonical release artifacts into ${OUT_DIR} ==="
copy_if_different "${APK_PATH}" "${OUT_DIR}/${APK_FILENAME}"
copy_if_different "${AAR_PATH}" "${OUT_DIR}/${AAR_FILENAME}"
if [[ -n "${MAVEN_ZIP_PATH}" ]]; then
  copy_if_different "${MAVEN_ZIP_PATH}" "${OUT_DIR}/${MAVEN_ZIP_FILENAME}"
fi
copy_if_different "${DIST_DIR}/aegon-cli" "${OUT_DIR}/${CLI_FILENAME}"
chmod 0755 "${OUT_DIR}/${CLI_FILENAME}"

ARTIFACTS=(
  "${APK_FILENAME}"
  "${AAR_FILENAME}"
)
if [[ -n "${MAVEN_ZIP_PATH}" ]]; then
  ARTIFACTS+=("${MAVEN_ZIP_FILENAME}")
fi
ARTIFACTS+=(
  "${TARBALL_NAME}"
  "${CLI_FILENAME}"
)

echo "=== Writing ${OUT_DIR}/SHA256SUMS.txt ==="
(
  cd "${OUT_DIR}"
  sha256sum "${ARTIFACTS[@]}" > SHA256SUMS.txt
)
cat "${OUT_DIR}/SHA256SUMS.txt"

echo "=== Validating SHA256SUMS.txt ==="
(
  cd "${OUT_DIR}"
  sha256sum -c SHA256SUMS.txt
)

echo "=== Validating native tarball contents, ELF classes, and zero-SDK invariants ==="
python3 - "${OUT_DIR}/${TARBALL_NAME}" "${TAR_TOP}" "${HAS_AEGON_PACK}" "${OUT_DIR}/${CLI_FILENAME}" <<'PY'
import re
import struct
import sys
import tarfile

tarball_path = sys.argv[1]
tar_top = sys.argv[2]
has_aegon_pack = sys.argv[3] == "1"
cli_path = sys.argv[4]

expected_files = {
    f"{tar_top}/LICENSE",
    f"{tar_top}/README-native.txt",
    f"{tar_top}/bin/aegon-cli",
    f"{tar_top}/dsp/libaegon_dsp_skel.so",
    f"{tar_top}/include/aegon.h",
    f"{tar_top}/lib/arm64-v8a/libaegon.so",
}
if has_aegon_pack:
    expected_files.add(f"{tar_top}/bin/aegon-pack")

expected_dirs = {
    tar_top,
    f"{tar_top}/bin",
    f"{tar_top}/dsp",
    f"{tar_top}/include",
    f"{tar_top}/lib",
    f"{tar_top}/lib/arm64-v8a",
}

forbidden_patterns = [
    re.compile(r"(^|/)lib(cdsp|adsp|mdsp|sdsp)rpc[^/]*\.so$", re.IGNORECASE),
    re.compile(r"(^|/)[^/]*qnn[^/]*$", re.IGNORECASE),
    re.compile(r"(^|/)[^/]*snpe[^/]*$", re.IGNORECASE),
    re.compile(r"(^|/)[^/]*litert[^/]*$", re.IGNORECASE),
    re.compile(r"(^|/)libhtp[^/]*\.so$", re.IGNORECASE),
    re.compile(r"hexagon[-_]?sdk", re.IGNORECASE),
    re.compile(r"qualcomm", re.IGNORECASE),
]

errors = []


def check_elf(label: str, data: bytes, exp_class: int, exp_machine: int, exp_types: tuple[int, ...], desc: str) -> None:
    if len(data) < 20 or data[:4] != b"\x7fELF":
        errors.append(f"{label}: not a valid ELF binary")
        return
    ei_class = data[4]
    ei_data = data[5]
    endian = "<" if ei_data == 1 else ">"
    e_type, e_machine = struct.unpack(endian + "HH", data[16:20])
    if ei_class != exp_class or ei_data != 1 or e_machine != exp_machine or e_type not in exp_types:
        errors.append(
            f"{label}: expected {desc} (class={exp_class}, data=1, machine={exp_machine}, type in {exp_types}), "
            f"got class={ei_class}, data={ei_data}, machine={e_machine}, type={e_type}"
        )
    else:
        print(f"  OK: {label} ({desc}, {len(data)} bytes)")


actual_files = set()
actual_dirs = set()

with tarfile.open(tarball_path, "r:gz") as tf:
    members = tf.getmembers()
    for m in members:
        name = m.name.rstrip("/")
        for pat in forbidden_patterns:
            if pat.search(name):
                errors.append(f"Forbidden vendor/SDK entry in tarball: {m.name} (matched {pat.pattern})")
                break
        if m.isdir():
            actual_dirs.add(name)
        elif m.isfile():
            actual_files.add(name)
        else:
            errors.append(f"Unexpected non-regular tar member type for {m.name}")

    missing_files = sorted(expected_files - actual_files)
    extra_files = sorted(actual_files - expected_files)
    extra_dirs = sorted(actual_dirs - expected_dirs)
    if missing_files:
        errors.append(f"Tarball missing expected files: {missing_files}")
    if extra_files:
        errors.append(f"Tarball contains unexpected extra files: {extra_files}")
    if extra_dirs:
        errors.append(f"Tarball contains unexpected extra directories: {extra_dirs}")

    if not missing_files and not extra_files and not extra_dirs:
        print(f"  OK: Tarball listing matches expected layout ({len(actual_files)} files)")

    elf_checks = [
        (f"{tar_top}/lib/arm64-v8a/libaegon.so", 2, 183, (3,), "ELF64 AArch64 shared object"),
        (f"{tar_top}/dsp/libaegon_dsp_skel.so", 1, 164, (3,), "ELF32 Hexagon/QDSP6 shared object"),
        (f"{tar_top}/bin/aegon-cli", 2, 183, (2, 3), "ELF64 AArch64 executable"),
    ]
    if has_aegon_pack:
        elf_checks.append((f"{tar_top}/bin/aegon-pack", 2, 183, (2, 3), "ELF64 AArch64 executable"))

    for member_name, exp_class, exp_machine, exp_types, desc in elf_checks:
        if member_name not in actual_files:
            continue
        fobj = tf.extractfile(member_name)
        if fobj is None:
            errors.append(f"Failed to read {member_name} from tarball")
            continue
        check_elf(member_name, fobj.read(), exp_class, exp_machine, exp_types, desc)

with open(cli_path, "rb") as fh:
    check_elf(cli_path, fh.read(), 2, 183, (2, 3), "ELF64 AArch64 executable")

if errors:
    for err in errors:
        print(f"ERROR: {err}", file=sys.stderr)
    sys.exit(1)

print("  OK: No libcdsprpc.so or proprietary vendor SDK entries in tarball.")
PY

run_verifier() {
  local script_path="$1"
  local target_path="$2"
  local label="$3"
  if [[ -f "${script_path}" ]]; then
    echo "=== Running $(basename "${script_path}") on ${target_path} ==="
    if [[ -x "${script_path}" ]]; then
      "${script_path}" "${target_path}"
    else
      bash "${script_path}" "${target_path}"
    fi
  else
    echo "NOTE: ${script_path} not found; skipping ${label} verification."
  fi
}

if [[ "${NO_VERIFY_PACKAGES}" -eq 1 ]]; then
  echo "WARNING: --no-verify-packages set; skipping scripts/verify-apk.sh and scripts/verify-aar.sh"
else
  run_verifier "${ROOT_DIR}/scripts/verify-apk.sh" "${OUT_DIR}/${APK_FILENAME}" "APK"
  run_verifier "${ROOT_DIR}/scripts/verify-aar.sh" "${OUT_DIR}/${AAR_FILENAME}" "AAR"
fi

echo "=== Release packaging PASSED (${OUT_DIR}) ==="
ls -lh "${OUT_DIR}"
