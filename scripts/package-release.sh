#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

VERSION=""
DIST_DIR=""
APK_PATH=""
AAR_PATH=""
MAVEN_ZIP_PATH=""
EXPO_BUILD_DIR=""
OUT_DIR=""
NO_VERIFY_PACKAGES=0

usage() {
  cat <<EOF
Usage: $(basename "$0") --version <ver> --dist-dir <dir> --apk <apk> --aar <aar> [--maven-zip <zip>] --out <dir> [options]

Packages prebuilt Aegon Android release artifacts (builds no Rust or LLVM),
generates the dual-ABI native C/C++ + Hexagon DSP tarball and the prebuilt
expo-aegon npm tarball, copies canonical release files, writes SHA256SUMS.txt,
and re-reads/validates every packed archive.

Required options:
  --version <ver>         Release version label (e.g. v0.2.0 or dev-abc1234)
  --dist-dir <dir>        Directory with prebuilt native artifacts
                          (lib/arm64-v8a/libaegon.so, lib/x86_64/libaegon.so,
                          dsp/libaegon_dsp_skel.so{,.sha256}, include/aegon.h,
                          aegon-cli, optional aegon-pack)
  --apk <path>            Path to prebuilt arm64-v8a release APK
  --aar <path>            Path to prebuilt Android SDK AAR
  --out <dir>             Output directory for packaged release artifacts & SHA256SUMS.txt

Optional options:
  --maven-zip <path>      Path to prebuilt local Maven repository zip
  --expo-build-dir <dir>  Prebuilt JS output directory for bindings/expo-aegon/build
                          (skips running tsc; useful when node_modules is absent)
  --no-verify-packages    Skip scripts/verify-apk.sh and scripts/verify-aar.sh
                          (for local smoke tests with stub APK/AAR files)
  -h, --help              Show this help message

Outputs written to --out:
  aegon-bench-<ver>-arm64.apk
  aegon-android-<ver>.aar
  aegon-android-<ver>-maven.zip           (when --maven-zip is provided)
  aegon-native-android-<ver>.tar.gz
  expo-aegon-<ver>.tgz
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
    --expo-build-dir)
      require_opt_arg "$1" "$#"
      EXPO_BUILD_DIR="$2"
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

if [[ "${VERSION}" == *"/"* ]] || [[ "${VERSION}" == *".."* ]] || [[ "${VERSION}" =~ [[:space:]] ]]; then
  echo "ERROR: Invalid --version '${VERSION}' (must not contain '/', '..', or whitespace)." >&2
  exit 1
fi

# npm requires strict semver in package.json; non-semver release labels (e.g. dev-abc1234)
# keep their original filename label while setting package.json version to 0.0.0-<label>.
STRIPPED_VER="${VERSION}"
if [[ "${STRIPPED_VER}" =~ ^v[0-9] ]]; then
  STRIPPED_VER="${STRIPPED_VER#v}"
fi
SEMVER_RE='^(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)(-((0|[1-9][0-9]*|[0-9]*[a-zA-Z-][0-9a-zA-Z-]*)(\.(0|[1-9][0-9]*|[0-9]*[a-zA-Z-][0-9a-zA-Z-]*))*))?(\+([0-9a-zA-Z-]+(\.[0-9a-zA-Z-]+)*))?$'
if [[ "${STRIPPED_VER}" =~ ${SEMVER_RE} ]]; then
  NPM_VERSION="${STRIPPED_VER}"
else
  SANITIZED_LABEL="$(printf '%s' "${VERSION}" | sed -E 's/[^0-9A-Za-z.-]+/-/g; s/^[.-]+//; s/[.-]+$//')"
  if [[ -z "${SANITIZED_LABEL}" ]]; then
    SANITIZED_LABEL="dev"
  fi
  NPM_VERSION="0.0.0-${SANITIZED_LABEL}"
fi

# Verify required inputs exist.
for required_file in \
  "${DIST_DIR}/lib/arm64-v8a/libaegon.so" \
  "${DIST_DIR}/lib/x86_64/libaegon.so" \
  "${DIST_DIR}/dsp/libaegon_dsp_skel.so" \
  "${DIST_DIR}/dsp/libaegon_dsp_skel.so.sha256" \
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

if [[ -n "${EXPO_BUILD_DIR}" ]]; then
  if [[ ! -d "${EXPO_BUILD_DIR}" ]] || [[ ! -f "${EXPO_BUILD_DIR}/index.js" ]]; then
    echo "ERROR: --expo-build-dir must be a directory containing index.js: ${EXPO_BUILD_DIR}" >&2
    exit 1
  fi
fi

HEADER_PATH="${DIST_DIR}/include/aegon.h"
if [[ ! -f "${HEADER_PATH}" ]]; then
  if [[ -f "${DIST_DIR}/aegon.h" ]]; then
    HEADER_PATH="${DIST_DIR}/aegon.h"
  elif [[ -f "${ROOT_DIR}/include/aegon.h" ]]; then
    HEADER_PATH="${ROOT_DIR}/include/aegon.h"
  else
    echo "ERROR: Header aegon.h not found in ${DIST_DIR}/include, ${DIST_DIR}, or ${ROOT_DIR}/include" >&2
    exit 1
  fi
fi

HAS_AEGON_PACK=0
if [[ -f "${DIST_DIR}/aegon-pack" ]]; then
  HAS_AEGON_PACK=1
fi

GIT_SHA="$(git -C "${ROOT_DIR}" rev-parse --short=12 HEAD 2>/dev/null || echo "unknown")"
GIT_SHA_FULL="$(git -C "${ROOT_DIR}" rev-parse HEAD 2>/dev/null || echo "unknown")"
if [[ -n "${SOURCE_DATE_EPOCH:-}" ]]; then
  if ! [[ "${SOURCE_DATE_EPOCH}" =~ ^[0-9]+$ ]]; then
    echo "ERROR: SOURCE_DATE_EPOCH must be a non-negative integer (got '${SOURCE_DATE_EPOCH}')" >&2
    exit 1
  fi
  TAR_EPOCH="${SOURCE_DATE_EPOCH}"
else
  TAR_EPOCH="$(git -C "${ROOT_DIR}" log -1 --format=%ct 2>/dev/null || echo "1700000000")"
  if ! [[ "${TAR_EPOCH}" =~ ^[0-9]+$ ]]; then
    TAR_EPOCH="1700000000"
  fi
fi

TAR_TOP="aegon-native-android-${VERSION}"
TARBALL_NAME="${TAR_TOP}.tar.gz"
EXPO_TGZ_NAME="expo-aegon-${VERSION}.tgz"
APK_FILENAME="aegon-bench-${VERSION}-arm64.apk"
AAR_FILENAME="aegon-android-${VERSION}.aar"
MAVEN_ZIP_FILENAME="aegon-android-${VERSION}-maven.zip"
CLI_FILENAME="aegon-cli-${VERSION}-arm64"

EXPO_SRC_DIR="${ROOT_DIR}/bindings/expo-aegon"
if [[ ! -f "${EXPO_SRC_DIR}/package.json" ]]; then
  echo "ERROR: Missing Expo package at ${EXPO_SRC_DIR}/package.json" >&2
  exit 1
fi

STAGE_DIR="$(mktemp -d)"
cleanup() {
  rm -rf "${STAGE_DIR}"
}
trap cleanup EXIT

TAR_ROOT="${STAGE_DIR}/${TAR_TOP}"
mkdir -p \
  "${TAR_ROOT}/lib/arm64-v8a" \
  "${TAR_ROOT}/lib/x86_64" \
  "${TAR_ROOT}/dsp" \
  "${TAR_ROOT}/bin" \
  "${TAR_ROOT}/include"

cp -f "${DIST_DIR}/lib/arm64-v8a/libaegon.so" "${TAR_ROOT}/lib/arm64-v8a/libaegon.so"
cp -f "${DIST_DIR}/lib/x86_64/libaegon.so" "${TAR_ROOT}/lib/x86_64/libaegon.so"
cp -f "${DIST_DIR}/dsp/libaegon_dsp_skel.so" "${TAR_ROOT}/dsp/libaegon_dsp_skel.so"
cp -f "${DIST_DIR}/dsp/libaegon_dsp_skel.so.sha256" "${TAR_ROOT}/dsp/libaegon_dsp_skel.so.sha256"
cp -f "${DIST_DIR}/aegon-cli" "${TAR_ROOT}/bin/aegon-cli"
chmod 0755 \
  "${TAR_ROOT}/lib/arm64-v8a/libaegon.so" \
  "${TAR_ROOT}/lib/x86_64/libaegon.so" \
  "${TAR_ROOT}/dsp/libaegon_dsp_skel.so" \
  "${TAR_ROOT}/bin/aegon-cli"
chmod 0644 "${TAR_ROOT}/dsp/libaegon_dsp_skel.so.sha256"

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
Targets:  Android arm64-v8a (Vulkan + Hexagon v75 + CPU) & x86_64 (CPU-only, emulators)

Contents
--------
  lib/arm64-v8a/libaegon.so      Android arm64-v8a (ELF64 AArch64, 16 KB pages) core engine
  lib/x86_64/libaegon.so         Android x86_64 (ELF64 x86-64, 16 KB pages) CPU-only engine
  dsp/libaegon_dsp_skel.so       Hexagon v75 DSP skeleton (ELF32 QDSP6, HVX + UDMA, zero HMX)
  dsp/libaegon_dsp_skel.so.sha256 SHA-256 checksum for dsp/libaegon_dsp_skel.so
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
    -Wl,-z,max-page-size=16384 -Wl,-rpath,'$ORIGIN' \
    -o your_app

In an Android APK / CMake project:
  - Place lib/<abi>/libaegon.so into jniLibs/<abi>/, link your JNI library with
    target_link_directories(... "${AEGON_PREBUILT_DIR}") and
    target_link_libraries(... "-l:libaegon.so") so DT_NEEDED records the bare
    soname "libaegon.so", and load it via System.loadLibrary("aegon").
  - Add include/ to your C/C++ include directories and #include "aegon.h".
  - x86_64 is CPU-only for Android emulators; filter to arm64-v8a for lean phone APKs.

Using with a Local expo-aegon Checkout (-PaegonPrebuiltDir)
-----------------------------------------------------------
This archive's directory layout matches expo-aegon's prebuilt Gradle mode directly.
Extract it and pass:

  -PaegonPrebuiltDir=/path/to/aegon-native-android-<ver>

(or set AEGON_PREBUILT_DIR) when building with Gradle. No Rust or LLVM is required.

Hexagon DSP Skeleton (dsp/libaegon_dsp_skel.so)
-----------------------------------------------
  - libaegon_dsp_skel.so is a Hexagon v75 ELF32 (QUALCOMM DSP6) shared object.
  - NEVER place libaegon_dsp_skel.so in jniLibs/: Android PackageManager rejects
    ELF32 libraries inside arm64-v8a or x86_64 jniLibs.
  - Bundle it in APK assets (assets/dsp/libaegon_dsp_skel.so) and extract it at
    runtime to a readable app directory (such as context.filesDir/dsp), or push
    it via adb to a readable directory on the device for CLI binaries.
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
OUT_DIR_ABS="$(cd "${OUT_DIR}" && pwd)"

echo "=== Creating deterministic native tarball: ${OUT_DIR_ABS}/${TARBALL_NAME} ==="
tar --sort=name \
    --mtime="@${TAR_EPOCH}" \
    --owner=0 --group=0 --numeric-owner \
    -cf - -C "${STAGE_DIR}" "${TAR_TOP}" \
  | gzip -n -9 > "${OUT_DIR_ABS}/${TARBALL_NAME}"

# Stage clean Expo package copy in temp dir without mutating bindings/expo-aegon/.
NPM_STAGE="${STAGE_DIR}/expo-stage"
NPM_CACHE="${STAGE_DIR}/npm-cache"
PACK_OUT="${STAGE_DIR}/pack-out"
EXPECTED_EXPO_MANIFEST="${STAGE_DIR}/expected-expo-files.json"
mkdir -p "${NPM_STAGE}" "${NPM_CACHE}" "${PACK_OUT}"

echo "=== Staging prebuilt expo-aegon package (npm version=${NPM_VERSION}) ==="
python3 - "${ROOT_DIR}" "${EXPO_SRC_DIR}" "${NPM_STAGE}" "${NPM_VERSION}" <<'PY'
import json
import os
import shutil
import subprocess
import sys

root_dir, expo_src_dir, npm_stage, npm_ver = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]

prefix = "bindings/expo-aegon/"
raw = subprocess.check_output(
    ["git", "-C", root_dir, "ls-files", "-co", "--exclude-standard", "-z", "--", "bindings/expo-aegon"]
)

skip_prefixes = (
    "node_modules/",
    "build/",
    "scripts/",
    "android/prebuilt/",
    "android/build/",
    "android/.cxx/",
    "android/.gradle/",
    "android/.kotlin/",
    "android/src/main/jniLibs/",
    "android/src/main/assets/",
    "android/src/test/",
    "android/src/androidTest/",
)
skip_exact = {".gitignore", ".npmignore", "package-lock.json", "yarn.lock", "pnpm-lock.yaml"}

for entry in raw.split(b"\x00"):
    if not entry:
        continue
    repo_rel = entry.decode("utf-8")
    if not repo_rel.startswith(prefix):
        continue
    rel = repo_rel[len(prefix):]
    if rel in skip_exact or rel.startswith(skip_prefixes):
        continue
    if rel.endswith(".tsbuildinfo") or ".test." in os.path.basename(rel):
        continue
    src = os.path.join(expo_src_dir, rel)
    if not os.path.isfile(src) or os.path.islink(src):
        continue
    dst = os.path.join(npm_stage, rel)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copy2(src, dst)

shutil.copy2(os.path.join(root_dir, "LICENSE"), os.path.join(npm_stage, "LICENSE"))
os.chmod(os.path.join(npm_stage, "LICENSE"), 0o644)

pkg_path = os.path.join(npm_stage, "package.json")
with open(pkg_path, "r", encoding="utf-8") as f:
    pkg = json.load(f)
pkg["version"] = npm_ver
with open(pkg_path, "w", encoding="utf-8") as f:
    json.dump(pkg, f, indent=2)
    f.write("\n")
PY

if [[ -n "${EXPO_BUILD_DIR}" ]]; then
  echo "=== Copying prebuilt expo-aegon JS output from ${EXPO_BUILD_DIR} ==="
  mkdir -p "${NPM_STAGE}/build"
  cp -R "${EXPO_BUILD_DIR}/." "${NPM_STAGE}/build/"
else
  TSC_BIN="${EXPO_SRC_DIR}/node_modules/typescript/bin/tsc"
  if [[ ! -f "${TSC_BIN}" ]]; then
    echo "ERROR: TypeScript compiler not found at ${TSC_BIN}. Run 'npm --prefix bindings/expo-aegon install --no-package-lock' or pass --expo-build-dir." >&2
    exit 1
  fi
  echo "=== Compiling expo-aegon TypeScript into temporary stage ==="
  ln -s "${EXPO_SRC_DIR}/node_modules" "${NPM_STAGE}/node_modules"
  node "${TSC_BIN}" -p "${NPM_STAGE}/tsconfig.json"
  rm -f "${NPM_STAGE}/node_modules"
fi

# Bake prebuilt native libraries, Hexagon DSP skeleton + SHA-256, and header into android/prebuilt/.
mkdir -p "${NPM_STAGE}/android/prebuilt"
cp -a "${TAR_ROOT}/lib" "${NPM_STAGE}/android/prebuilt/lib"
cp -a "${TAR_ROOT}/dsp" "${NPM_STAGE}/android/prebuilt/dsp"
cp -a "${TAR_ROOT}/include" "${NPM_STAGE}/android/prebuilt/include"

# Record the exact expected file set inside the packed npm tarball based on package.json "files".
python3 - "${NPM_STAGE}" "${EXPECTED_EXPO_MANIFEST}" <<'PY'
import json
import os
import sys

stage_dir, manifest_path = sys.argv[1], sys.argv[2]
with open(os.path.join(stage_dir, "package.json"), "r", encoding="utf-8") as f:
    pkg = json.load(f)

expected = {"package/package.json"}
for item in pkg.get("files", []):
    target = os.path.join(stage_dir, item)
    if os.path.isfile(target):
        expected.add(f"package/{item}")
    elif os.path.isdir(target):
        for root, dirs, files in os.walk(target):
            dirs.sort()
            for name in sorted(files):
                rel = os.path.relpath(os.path.join(root, name), stage_dir).replace(os.sep, "/")
                expected.add(f"package/{rel}")

with open(manifest_path, "w", encoding="utf-8") as f:
    json.dump(sorted(expected), f, indent=2)
PY

echo "=== Packing deterministic expo-aegon tarball: ${OUT_DIR_ABS}/${EXPO_TGZ_NAME} ==="
(
  cd "${NPM_STAGE}"
  npm_config_cache="${NPM_CACHE}" npm pack --ignore-scripts --pack-destination "${PACK_OUT}" >/dev/null
)

RAW_TGZ="$(find "${PACK_OUT}" -maxdepth 1 -type f -name '*.tgz' | head -n 1)"
if [[ -z "${RAW_TGZ}" ]] || [[ ! -f "${RAW_TGZ}" ]]; then
  echo "ERROR: npm pack did not produce a .tgz archive in ${PACK_OUT}" >&2
  exit 1
fi

python3 - "${RAW_TGZ}" "${OUT_DIR_ABS}/${EXPO_TGZ_NAME}" "${TAR_EPOCH}" <<'PY'
import gzip
import io
import sys
import tarfile

src_tgz, dst_tgz, epoch = sys.argv[1], sys.argv[2], int(sys.argv[3])

with tarfile.open(src_tgz, "r:gz") as tin:
    members = sorted(tin.getmembers(), key=lambda m: m.name)
    entries = []
    for m in members:
        data = None
        if m.isfile():
            fobj = tin.extractfile(m)
            data = fobj.read() if fobj is not None else b""
        entries.append((m, data))

with open(dst_tgz, "wb") as raw_out:
    with gzip.GzipFile(filename="", mode="wb", fileobj=raw_out, compresslevel=9, mtime=0) as gz:
        with tarfile.open(fileobj=gz, mode="w", format=tarfile.PAX_FORMAT) as tout:
            for m, data in entries:
                info = tarfile.TarInfo(name=m.name)
                info.type = m.type
                info.mode = m.mode
                info.uid = 0
                info.gid = 0
                info.uname = ""
                info.gname = ""
                info.mtime = epoch
                info.pax_headers = {}
                if m.isfile():
                    info.size = len(data)
                    tout.addfile(info, io.BytesIO(data))
                elif m.isdir():
                    tout.addfile(info)
                else:
                    print(f"ERROR: Unexpected non-file/non-dir entry in npm tarball: {m.name}", file=sys.stderr)
                    sys.exit(1)
PY

copy_if_different() {
  local src="$1"
  local dst="$2"
  if [[ ! "${src}" -ef "${dst}" ]]; then
    cp -f "${src}" "${dst}"
  fi
}

echo "=== Copying canonical release artifacts into ${OUT_DIR_ABS} ==="
copy_if_different "${APK_PATH}" "${OUT_DIR_ABS}/${APK_FILENAME}"
copy_if_different "${AAR_PATH}" "${OUT_DIR_ABS}/${AAR_FILENAME}"
if [[ -n "${MAVEN_ZIP_PATH}" ]]; then
  copy_if_different "${MAVEN_ZIP_PATH}" "${OUT_DIR_ABS}/${MAVEN_ZIP_FILENAME}"
fi
copy_if_different "${DIST_DIR}/aegon-cli" "${OUT_DIR_ABS}/${CLI_FILENAME}"
chmod 0755 "${OUT_DIR_ABS}/${CLI_FILENAME}"

ARTIFACTS=(
  "${APK_FILENAME}"
  "${AAR_FILENAME}"
)
if [[ -n "${MAVEN_ZIP_PATH}" ]]; then
  ARTIFACTS+=("${MAVEN_ZIP_FILENAME}")
fi
ARTIFACTS+=(
  "${TARBALL_NAME}"
  "${EXPO_TGZ_NAME}"
  "${CLI_FILENAME}"
)

echo "=== Writing ${OUT_DIR_ABS}/SHA256SUMS.txt ==="
(
  cd "${OUT_DIR_ABS}"
  sha256sum "${ARTIFACTS[@]}" > SHA256SUMS.txt
)
cat "${OUT_DIR_ABS}/SHA256SUMS.txt"

echo "=== Validating SHA256SUMS.txt ==="
(
  cd "${OUT_DIR_ABS}"
  sha256sum -c SHA256SUMS.txt
)

echo "=== Re-reading and validating native tarball, expo-aegon tarball, and CLI ==="
python3 - \
  "${OUT_DIR_ABS}/${TARBALL_NAME}" \
  "${TAR_TOP}" \
  "${HAS_AEGON_PACK}" \
  "${OUT_DIR_ABS}/${CLI_FILENAME}" \
  "${OUT_DIR_ABS}/${EXPO_TGZ_NAME}" \
  "${NPM_VERSION}" \
  "${EXPECTED_EXPO_MANIFEST}" \
  "${ROOT_DIR}/LICENSE" <<'PY'
import hashlib
import json
import re
import struct
import sys
import tarfile

(
    tarball_path,
    tar_top,
    has_aegon_pack_raw,
    cli_path,
    expo_tgz_path,
    npm_version,
    expected_expo_manifest_path,
    root_license_path,
) = sys.argv[1:9]
has_aegon_pack = has_aegon_pack_raw == "1"

expected_native_files = {
    f"{tar_top}/LICENSE",
    f"{tar_top}/README-native.txt",
    f"{tar_top}/bin/aegon-cli",
    f"{tar_top}/dsp/libaegon_dsp_skel.so",
    f"{tar_top}/dsp/libaegon_dsp_skel.so.sha256",
    f"{tar_top}/include/aegon.h",
    f"{tar_top}/lib/arm64-v8a/libaegon.so",
    f"{tar_top}/lib/x86_64/libaegon.so",
}
if has_aegon_pack:
    expected_native_files.add(f"{tar_top}/bin/aegon-pack")

expected_native_dirs = {
    tar_top,
    f"{tar_top}/bin",
    f"{tar_top}/dsp",
    f"{tar_top}/include",
    f"{tar_top}/lib",
    f"{tar_top}/lib/arm64-v8a",
    f"{tar_top}/lib/x86_64",
}

forbidden_patterns = [
    re.compile(r"(^|/)lib(cdsp|adsp|mdsp|sdsp)rpc[^/]*\.so$", re.IGNORECASE),
    re.compile(r"(^|/)[^/]*qnn[^/]*$", re.IGNORECASE),
    re.compile(r"(^|/)[^/]*snpe[^/]*$", re.IGNORECASE),
    re.compile(r"(^|/)[^/]*litert[^/]*$", re.IGNORECASE),
    re.compile(r"(^|/)[^/]*qaic[^/]*$", re.IGNORECASE),
    re.compile(r"(^|/)[^/]*hmx[^/]*$", re.IGNORECASE),
    re.compile(r"(^|/)libhtp[^/]*\.so$", re.IGNORECASE),
    re.compile(r"(^|/)libc\+\+_shared\.so$", re.IGNORECASE),
    re.compile(r"hexagon[-_]?sdk", re.IGNORECASE),
    re.compile(r"qualcomm", re.IGNORECASE),
]

# Legitimate device strings like /data/local/tmp, /proc/self/exe, and /dev/random may run
# together in Rust .rodata; flag host build paths even when run together with preceding text.
BUILD_PATH_RE = re.compile(
    rb"(/(?:srv|home|Users|root|github/workspace)/[^\x00-\x1f\"'\s<>]{1,120}"
    rb"|(?<!/data/local)(?<!/var)/tmp/[^\x00-\x1f\"'\s<>]{1,120})"
)

errors: list[str] = []


def check_elf64(label: str, data: bytes, exp_machine: int, exp_types: tuple[int, ...], desc: str) -> None:
    if len(data) < 64 or data[:4] != b"\x7fELF":
        errors.append(f"{label}: not a valid ELF64 binary")
        return
    ei_class, ei_data = data[4], data[5]
    if ei_class != 2 or ei_data != 1:
        errors.append(f"{label}: expected ELF64 little-endian ({desc}), got class={ei_class}, data={ei_data}")
        return
    e_type, e_machine = struct.unpack_from("<HH", data, 16)
    if e_machine != exp_machine or e_type not in exp_types:
        errors.append(
            f"{label}: expected {desc} (machine={exp_machine}, type in {exp_types}), "
            f"got machine={e_machine}, type={e_type}"
        )
        return
    e_phoff = struct.unpack_from("<Q", data, 32)[0]
    e_phentsize, e_phnum = struct.unpack_from("<HH", data, 54)
    if e_phentsize < 56 or e_phnum == 0 or e_phoff + e_phnum * e_phentsize > len(data):
        errors.append(f"{label}: invalid or truncated ELF64 program headers")
        return
    loads = 0
    for i in range(e_phnum):
        off = e_phoff + i * e_phentsize
        p_type = struct.unpack_from("<I", data, off)[0]
        if p_type == 1:  # PT_LOAD
            loads += 1
            p_align = struct.unpack_from("<Q", data, off + 48)[0]
            if p_align < 16384:
                errors.append(f"{label}: PT_LOAD segment {i} has alignment {p_align} < 16384 (16 KB required)")
    if loads == 0:
        errors.append(f"{label}: has no PT_LOAD segments")
    else:
        print(f"  OK: {label} ({desc}, 16 KB aligned, {len(data)} bytes)")


def check_elf32_hex(label: str, data: bytes) -> None:
    if len(data) < 52 or data[:4] != b"\x7fELF":
        errors.append(f"{label}: not a valid ELF32 binary")
        return
    ei_class, ei_data = data[4], data[5]
    e_type, e_machine = struct.unpack_from("<HH", data, 16)
    if ei_class != 1 or ei_data != 1 or e_machine != 164 or e_type != 3:
        errors.append(
            f"{label}: expected ELF32 little-endian Hexagon shared object (class=1, data=1, machine=164, type=3), "
            f"got class={ei_class}, data={ei_data}, machine={e_machine}, type={e_type}"
        )
    else:
        print(f"  OK: {label} (ELF32 Hexagon/QDSP6 shared object, {len(data)} bytes)")


def check_dsp_sha256(label: str, dsp_bytes: bytes, sha_bytes: bytes) -> None:
    raw = sha_bytes.decode("utf-8", errors="replace").strip()
    parts = raw.split()
    expected = parts[0].lower() if parts else ""
    if not re.fullmatch(r"[0-9a-f]{64}", expected):
        errors.append(f"{label}: malformed SHA-256 content {raw!r}")
        return
    actual = hashlib.sha256(dsp_bytes).hexdigest()
    if actual != expected:
        errors.append(f"{label}: DSP SHA-256 mismatch (expected {expected}, got {actual})")
    else:
        print(f"  OK: {label} SHA-256 verified ({actual[:16]}...)")


def check_no_build_paths(label: str, data: bytes) -> None:
    m = BUILD_PATH_RE.search(data)
    if m:
        leaked = m.group(1).decode("utf-8", errors="replace")
        errors.append(f"{label}: build-machine path leak detected: {leaked!r}")


# 1. Validate native tarball.
native_files: dict[str, bytes] = {}
native_dirs: set[str] = set()
with tarfile.open(tarball_path, "r:gz") as tf:
    for m in tf.getmembers():
        name = m.name.rstrip("/")
        for pat in forbidden_patterns:
            if pat.search(name):
                errors.append(f"Forbidden vendor/SDK entry in native tarball: {m.name} (matched {pat.pattern})")
                break
        if m.isdir():
            native_dirs.add(name)
        elif m.isfile():
            fobj = tf.extractfile(m)
            native_files[name] = fobj.read() if fobj is not None else b""
        else:
            errors.append(f"Unexpected non-regular tar member in native tarball: {m.name}")

missing_native = sorted(expected_native_files - set(native_files))
extra_native = sorted(set(native_files) - expected_native_files)
extra_native_dirs = sorted(native_dirs - expected_native_dirs)
if missing_native:
    errors.append(f"Native tarball missing expected files: {missing_native}")
if extra_native:
    errors.append(f"Native tarball contains unexpected extra files: {extra_native}")
if extra_native_dirs:
    errors.append(f"Native tarball contains unexpected extra directories: {extra_native_dirs}")
if not missing_native and not extra_native and not extra_native_dirs:
    print(f"  OK: Native tarball listing matches expected layout ({len(native_files)} files)")

elf64_native = [
    (f"{tar_top}/lib/arm64-v8a/libaegon.so", 183, (3,), "ELF64 AArch64 shared object"),
    (f"{tar_top}/lib/x86_64/libaegon.so", 62, (3,), "ELF64 x86-64 shared object"),
    (f"{tar_top}/bin/aegon-cli", 183, (2, 3), "ELF64 AArch64 executable"),
]
if has_aegon_pack:
    elf64_native.append((f"{tar_top}/bin/aegon-pack", 183, (2, 3), "ELF64 AArch64 executable"))

for member_name, exp_machine, exp_types, desc in elf64_native:
    if member_name in native_files:
        check_elf64(member_name, native_files[member_name], exp_machine, exp_types, desc)
        check_no_build_paths(member_name, native_files[member_name])

dsp_member = f"{tar_top}/dsp/libaegon_dsp_skel.so"
sha_member = f"{tar_top}/dsp/libaegon_dsp_skel.so.sha256"
if dsp_member in native_files:
    check_elf32_hex(dsp_member, native_files[dsp_member])
    check_no_build_paths(dsp_member, native_files[dsp_member])
if dsp_member in native_files and sha_member in native_files:
    check_dsp_sha256(dsp_member, native_files[dsp_member], native_files[sha_member])
if f"{tar_top}/README-native.txt" in native_files:
    check_no_build_paths(f"{tar_top}/README-native.txt", native_files[f"{tar_top}/README-native.txt"])

with open(cli_path, "rb") as fh:
    cli_bytes = fh.read()
    check_elf64(cli_path, cli_bytes, 183, (2, 3), "ELF64 AArch64 executable")
    check_no_build_paths(cli_path, cli_bytes)

# 2. Validate Expo npm tarball.
with open(expected_expo_manifest_path, "r", encoding="utf-8") as f:
    expected_expo_files = set(json.load(f))

unwanted_expo = [
    (re.compile(r"^package/(?:node_modules|\.local)/"), "node_modules or .local"),
    (re.compile(r"^package/android/(?:build|\.cxx|\.gradle|\.kotlin)/"), "Android build output"),
    (re.compile(r"^package/android/src/main/(?:jniLibs|assets)/"), "legacy jniLibs/assets"),
    (re.compile(r"^package/android/src/(?:test|androidTest)/"), "Android tests"),
    (re.compile(r"\.test\.(?:ts|js|mjs|cjs)$"), "JS/TS test file"),
]

expo_files: dict[str, bytes] = {}
with tarfile.open(expo_tgz_path, "r:gz") as tf:
    for m in tf.getmembers():
        name = m.name.rstrip("/")
        for pat in forbidden_patterns:
            if pat.search(name):
                errors.append(f"Forbidden vendor/SDK entry in expo tarball: {m.name} (matched {pat.pattern})")
                break
        for pat, why in unwanted_expo:
            if pat.search(name):
                errors.append(f"Unwanted {why} in expo tarball: {m.name}")
                break
        if m.isfile():
            fobj = tf.extractfile(m)
            expo_files[name] = fobj.read() if fobj is not None else b""
        elif not m.isdir():
            errors.append(f"Unexpected non-regular tar member in expo tarball: {m.name}")

missing_expo = sorted(expected_expo_files - set(expo_files))
extra_expo = sorted(set(expo_files) - expected_expo_files)
if missing_expo:
    errors.append(f"Expo tarball missing expected files: {missing_expo}")
if extra_expo:
    errors.append(f"Expo tarball contains unexpected extra files: {extra_expo}")

required_expo_core = [
    "package/package.json",
    "package/LICENSE",
    "package/README.md",
    "package/expo-module.config.json",
    "package/app.plugin.js",
    "package/plugin/withAegonAndroid.js",
    "package/build/index.js",
    "package/build/index.d.ts",
    "package/android/build.gradle",
    "package/android/gradle/aegon-native.gradle",
    "package/android/src/main/CMakeLists.txt",
    "package/android/prebuilt/lib/arm64-v8a/libaegon.so",
    "package/android/prebuilt/lib/x86_64/libaegon.so",
    "package/android/prebuilt/dsp/libaegon_dsp_skel.so",
    "package/android/prebuilt/dsp/libaegon_dsp_skel.so.sha256",
    "package/android/prebuilt/include/aegon.h",
]
for req in required_expo_core:
    if req not in expo_files:
        errors.append(f"Expo tarball missing required file: {req}")

if "package/package.json" in expo_files:
    pkg = json.loads(expo_files["package/package.json"].decode("utf-8"))
    if pkg.get("version") != npm_version:
        errors.append(
            f"Expo tarball package.json version is {pkg.get('version')!r}, expected {npm_version!r}"
        )

if "package/LICENSE" in expo_files:
    with open(root_license_path, "rb") as f:
        if expo_files["package/LICENSE"] != f.read():
            errors.append("Expo tarball package/LICENSE does not match repository LICENSE")

prebuilt_pairs = [
    ("lib/arm64-v8a/libaegon.so", 183),
    ("lib/x86_64/libaegon.so", 62),
]
for rel, exp_mach in prebuilt_pairs:
    expo_key = f"package/android/prebuilt/{rel}"
    native_key = f"{tar_top}/{rel}"
    if expo_key in expo_files:
        check_elf64(expo_key, expo_files[expo_key], exp_mach, (3,), f"ELF64 machine={exp_mach}")
        check_no_build_paths(expo_key, expo_files[expo_key])
        if native_key in native_files and expo_files[expo_key] != native_files[native_key]:
            errors.append(f"{expo_key} does not match {native_key} byte-for-byte")

for rel in ("dsp/libaegon_dsp_skel.so", "dsp/libaegon_dsp_skel.so.sha256", "include/aegon.h"):
    expo_key = f"package/android/prebuilt/{rel}"
    native_key = f"{tar_top}/{rel}"
    if expo_key in expo_files and native_key in native_files and expo_files[expo_key] != native_files[native_key]:
        errors.append(f"{expo_key} does not match {native_key} byte-for-byte")

expo_dsp = "package/android/prebuilt/dsp/libaegon_dsp_skel.so"
expo_sha = "package/android/prebuilt/dsp/libaegon_dsp_skel.so.sha256"
if expo_dsp in expo_files:
    check_elf32_hex(expo_dsp, expo_files[expo_dsp])
    check_no_build_paths(expo_dsp, expo_files[expo_dsp])
if expo_dsp in expo_files and expo_sha in expo_files:
    check_dsp_sha256(expo_dsp, expo_files[expo_dsp], expo_files[expo_sha])

if not missing_expo and not extra_expo:
    print(f"  OK: Expo tarball listing matches expected layout ({len(expo_files)} files, version={npm_version})")

if errors:
    for err in errors:
        print(f"ERROR: {err}", file=sys.stderr)
    sys.exit(1)

print("  OK: Zero vendor SDK entries, zero path leaks, 16 KB alignment & DSP hashes verified.")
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
  run_verifier "${ROOT_DIR}/scripts/verify-apk.sh" "${OUT_DIR_ABS}/${APK_FILENAME}" "APK"
  run_verifier "${ROOT_DIR}/scripts/verify-aar.sh" "${OUT_DIR_ABS}/${AAR_FILENAME}" "AAR"
fi

echo "=== Release packaging PASSED (${OUT_DIR_ABS}) ==="
ls -lh "${OUT_DIR_ABS}"
