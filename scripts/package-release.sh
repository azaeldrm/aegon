#!/usr/bin/env bash
set -euo pipefail

SCRIPTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPTS_DIR}/.." && pwd)"
source "${SCRIPTS_DIR}/lib/cli.sh"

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
                          dsp/libaegon_dsp_skel.so{,.sha256},
                          dsp/libaegon_dsp_skel_v68.so{,.sha256}, include/aegon.h,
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

if ! is_safe_version "${VERSION}"; then
  echo "ERROR: Invalid --version '${VERSION}' (must not contain '/', '..', or whitespace)." >&2
  exit 1
fi

STRIPPED_VER="$(strip_v_prefix "${VERSION}")"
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

for required_file in \
  "${DIST_DIR}/lib/arm64-v8a/libaegon.so" \
  "${DIST_DIR}/lib/x86_64/libaegon.so" \
  "${DIST_DIR}/dsp/libaegon_dsp_skel.so" \
  "${DIST_DIR}/dsp/libaegon_dsp_skel.so.sha256" \
  "${DIST_DIR}/dsp/libaegon_dsp_skel_v68.so" \
  "${DIST_DIR}/dsp/libaegon_dsp_skel_v68.so.sha256" \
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
cp -f "${DIST_DIR}/dsp/libaegon_dsp_skel_v68.so" "${TAR_ROOT}/dsp/libaegon_dsp_skel_v68.so"
cp -f "${DIST_DIR}/dsp/libaegon_dsp_skel_v68.so.sha256" "${TAR_ROOT}/dsp/libaegon_dsp_skel_v68.so.sha256"
cp -f "${DIST_DIR}/aegon-cli" "${TAR_ROOT}/bin/aegon-cli"
chmod 0755 \
  "${TAR_ROOT}/lib/arm64-v8a/libaegon.so" \
  "${TAR_ROOT}/lib/x86_64/libaegon.so" \
  "${TAR_ROOT}/dsp/libaegon_dsp_skel.so" \
  "${TAR_ROOT}/dsp/libaegon_dsp_skel_v68.so" \
  "${TAR_ROOT}/bin/aegon-cli"
chmod 0644 \
  "${TAR_ROOT}/dsp/libaegon_dsp_skel.so.sha256" \
  "${TAR_ROOT}/dsp/libaegon_dsp_skel_v68.so.sha256"

if [[ "${HAS_AEGON_PACK}" -eq 1 ]]; then
  cp -f "${DIST_DIR}/aegon-pack" "${TAR_ROOT}/bin/aegon-pack"
  chmod 0755 "${TAR_ROOT}/bin/aegon-pack"
fi

cp -f "${HEADER_PATH}" "${TAR_ROOT}/include/aegon.h"
cp -f "${ROOT_DIR}/LICENSE" "${TAR_ROOT}/LICENSE"
chmod 0644 "${TAR_ROOT}/include/aegon.h" "${TAR_ROOT}/LICENSE"

PYTHONPATH="${SCRIPTS_DIR}${PYTHONPATH:+:${PYTHONPATH}}" python3 -B "${SCRIPTS_DIR}/package-release/stage_expo.py" \
  render-readme \
  "${SCRIPTS_DIR}/package-release/README-native.txt.in" \
  "${TAR_ROOT}/README-native.txt" \
  "${VERSION}" \
  "${GIT_SHA_FULL}" \
  "${GIT_SHA}" \
  "${HAS_AEGON_PACK}"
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

NPM_STAGE="${STAGE_DIR}/expo-stage"
NPM_CACHE="${STAGE_DIR}/npm-cache"
PACK_OUT="${STAGE_DIR}/pack-out"
EXPECTED_EXPO_MANIFEST="${STAGE_DIR}/expected-expo-files.json"
mkdir -p "${NPM_STAGE}" "${NPM_CACHE}" "${PACK_OUT}"

echo "=== Staging prebuilt expo-aegon package (npm version=${NPM_VERSION}) ==="
PYTHONPATH="${SCRIPTS_DIR}${PYTHONPATH:+:${PYTHONPATH}}" python3 -B "${SCRIPTS_DIR}/package-release/stage_expo.py" \
  stage "${ROOT_DIR}" "${EXPO_SRC_DIR}" "${NPM_STAGE}" "${NPM_VERSION}"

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

mkdir -p "${NPM_STAGE}/android/prebuilt"
cp -a "${TAR_ROOT}/lib" "${NPM_STAGE}/android/prebuilt/lib"
cp -a "${TAR_ROOT}/dsp" "${NPM_STAGE}/android/prebuilt/dsp"
cp -a "${TAR_ROOT}/include" "${NPM_STAGE}/android/prebuilt/include"

PYTHONPATH="${SCRIPTS_DIR}${PYTHONPATH:+:${PYTHONPATH}}" python3 -B "${SCRIPTS_DIR}/package-release/stage_expo.py" \
  manifest "${NPM_STAGE}" "${EXPECTED_EXPO_MANIFEST}"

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

PYTHONPATH="${SCRIPTS_DIR}${PYTHONPATH:+:${PYTHONPATH}}" python3 -B "${SCRIPTS_DIR}/package-release/stage_expo.py" \
  normalize-tgz "${RAW_TGZ}" "${OUT_DIR_ABS}/${EXPO_TGZ_NAME}" "${TAR_EPOCH}"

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
PYTHONPATH="${SCRIPTS_DIR}${PYTHONPATH:+:${PYTHONPATH}}" python3 -B "${SCRIPTS_DIR}/package-release/validate.py" \
  "${OUT_DIR_ABS}/${TARBALL_NAME}" \
  "${TAR_TOP}" \
  "${HAS_AEGON_PACK}" \
  "${OUT_DIR_ABS}/${CLI_FILENAME}" \
  "${OUT_DIR_ABS}/${EXPO_TGZ_NAME}" \
  "${NPM_VERSION}" \
  "${EXPECTED_EXPO_MANIFEST}" \
  "${ROOT_DIR}/LICENSE"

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
