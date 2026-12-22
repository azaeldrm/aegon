#!/usr/bin/env bash
# End-to-end consumer smoke tests for Aegon Android release artifacts:
#   maven - builds android/aegon-sdk/consumer-smoke against the packaged Maven zip
#   expo  - installs expo-aegon-<ver>.tgz into a fresh temp Expo app outside the repo,
#           runs expo prebuild + release Gradle build with Rust and LLVM unreachable
#   tiers - proves all 4 Gradle priority tiers, x86_64-only build, and fail-fast on
#           tampered DSP hash, missing ABI, missing file, and missing explicit prebuilt dir
#
# Usage:
#   scripts/consumer-smoke.sh --version V --release-dir DIR [--only CASE]... [--work DIR] [--keep]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

EXPO_TEMPLATE="${AEGON_SMOKE_EXPO_TEMPLATE:-blank-typescript@sdk-58}"

usage() {
  cat <<EOF
Usage: $(basename "$0") --version VERSION --release-dir DIR [options]

Builds consumer apps from packaged Aegon release artifacts and verifies the
resulting APKs (both ABIs, Hexagon DSP asset, 16 KB LOAD alignment, no host
path leaks, zero vendor SDKs). Uses --no-daemon on every Gradle invocation.

Required:
  --version VERSION       Release version label as named in artifact files (e.g. v0.2.0 or dev-abc1234).
  --release-dir DIR       Directory containing the packaged release files.

Options:
  --only CASE             Run only the named case (repeatable or comma-separated):
                          maven, expo, tiers. Default: all three cases.
  --work DIR              Working directory outside git (deleted on exit unless --keep).
  --keep                  Preserve the working directory after exit.
  -h, --help              Show this help and exit.

Environment:
  ANDROID_HOME               Android SDK path (falls back to ANDROID_SDK_ROOT or ~/Android/Sdk).
  AEGON_SMOKE_GRADLE_WORKERS Optional --max-workers value for Gradle (defaults to 2 when CI=true).
  AEGON_SMOKE_EXPO_TEMPLATE  Template passed to create-expo-app (default: blank-typescript@sdk-58).
EOF
}

VERSION=""
RELEASE_DIR=""
WORK_ARG=""
KEEP=0
SELECTED_CASES=()

add_cases() {
  local raw="$1"
  local IFS=','
  local c
  for c in $raw; do
    case "$c" in
      maven|expo|tiers)
        SELECTED_CASES+=("$c")
        ;;
      *)
        echo "error: unknown --only case: $c (expected maven, expo, or tiers)" >&2
        exit 2
        ;;
    esac
  done
}

while [[ "$#" -gt 0 ]]; do
  case "$1" in
    --version)
      [[ "$#" -ge 2 ]] || { echo "error: --version requires a value" >&2; exit 2; }
      VERSION="$2"
      shift 2
      ;;
    --version=*)
      VERSION="${1#*=}"
      shift
      ;;
    --release-dir)
      [[ "$#" -ge 2 ]] || { echo "error: --release-dir requires a value" >&2; exit 2; }
      RELEASE_DIR="$2"
      shift 2
      ;;
    --release-dir=*)
      RELEASE_DIR="${1#*=}"
      shift
      ;;
    --only)
      [[ "$#" -ge 2 ]] || { echo "error: --only requires a value" >&2; exit 2; }
      add_cases "$2"
      shift 2
      ;;
    --only=*)
      add_cases "${1#*=}"
      shift
      ;;
    --work)
      [[ "$#" -ge 2 ]] || { echo "error: --work requires a value" >&2; exit 2; }
      WORK_ARG="$2"
      shift 2
      ;;
    --work=*)
      WORK_ARG="${1#*=}"
      shift
      ;;
    --keep)
      KEEP=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "error: unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

[[ -n "${VERSION}" ]] || { echo "error: --version is required" >&2; usage >&2; exit 2; }
[[ -n "${RELEASE_DIR}" ]] || { echo "error: --release-dir is required" >&2; usage >&2; exit 2; }

if [[ "${VERSION}" == *"/"* ]] || [[ "${VERSION}" == *".."* ]] || [[ "${VERSION}" =~ [[:space:]] ]]; then
  echo "error: invalid --version '${VERSION}'" >&2
  exit 2
fi

if [[ ! -d "${RELEASE_DIR}" ]]; then
  echo "error: --release-dir does not exist or is not a directory: ${RELEASE_DIR}" >&2
  exit 1
fi
RELEASE_DIR="$(cd "${RELEASE_DIR}" && pwd)"

if [[ "${#SELECTED_CASES[@]}" -eq 0 ]]; then
  SELECTED_CASES=(maven expo tiers)
fi

case_selected() {
  local want="$1"
  local c
  for c in "${SELECTED_CASES[@]}"; do
    [[ "$c" == "$want" ]] && return 0
  done
  return 1
}

ANDROID_SDK="${ANDROID_HOME:-${ANDROID_SDK_ROOT:-}}"
if [[ -z "${ANDROID_SDK}" && -d "${HOME}/Android/Sdk" ]]; then
  ANDROID_SDK="${HOME}/Android/Sdk"
fi
if [[ -z "${ANDROID_SDK}" || ! -d "${ANDROID_SDK}" ]]; then
  echo "error: Android SDK not found; set ANDROID_HOME" >&2
  exit 1
fi
export ANDROID_HOME="${ANDROID_SDK}"
export ANDROID_SDK_ROOT="${ANDROID_SDK}"

require_cmd() {
  command -v "$1" >/dev/null 2>&1 || { echo "error: required command not found: $1" >&2; exit 1; }
}
require_cmd unzip
require_cmd python3
if case_selected expo || case_selected tiers; then
  require_cmd node
  require_cmd npm
  require_cmd npx
fi
if case_selected tiers; then
  require_cmd tar
fi

MAVEN_ZIP="${RELEASE_DIR}/aegon-android-${VERSION}-maven.zip"
EXPO_TGZ="${RELEASE_DIR}/expo-aegon-${VERSION}.tgz"
NATIVE_TARBALL="${RELEASE_DIR}/aegon-native-android-${VERSION}.tar.gz"

if case_selected maven && [[ ! -f "${MAVEN_ZIP}" ]]; then
  echo "error: missing release file for maven case: ${MAVEN_ZIP}" >&2
  exit 1
fi
if { case_selected expo || case_selected tiers; } && [[ ! -f "${EXPO_TGZ}" ]]; then
  echo "error: missing release file for expo/tiers case: ${EXPO_TGZ}" >&2
  exit 1
fi
if case_selected tiers && [[ ! -f "${NATIVE_TARBALL}" ]]; then
  echo "error: missing release file for tiers case: ${NATIVE_TARBALL}" >&2
  exit 1
fi

GIT_TOP="$(git -C "${REPO_ROOT}" rev-parse --show-toplevel 2>/dev/null || echo "${REPO_ROOT}")"
GIT_TOP="$(cd "${GIT_TOP}" && pwd -P)"

if [[ -n "${WORK_ARG}" ]]; then
  WORK_DIR="$(python3 -c 'import os, sys; print(os.path.realpath(sys.argv[1]))' "${WORK_ARG}")"
  case "${WORK_DIR}" in
    "/"|"/tmp"|"/var/tmp"|"${HOME}")
      echo "error: refusing unsafe --work directory: ${WORK_DIR}" >&2
      exit 2
      ;;
  esac
  if [[ "${WORK_DIR}" == "${GIT_TOP}" || "${WORK_DIR}" == "${GIT_TOP}/"* ]]; then
    echo "error: working directory must be outside the git repository (${GIT_TOP}): ${WORK_DIR}" >&2
    exit 2
  fi
  if [[ -e "${WORK_DIR}" ]]; then
    if [[ ! -d "${WORK_DIR}" ]]; then
      echo "error: --work path exists and is not a directory: ${WORK_DIR}" >&2
      exit 2
    fi
    if [[ -n "$(ls -A "${WORK_DIR}")" ]]; then
      echo "error: refusing existing non-empty --work directory: ${WORK_DIR}" >&2
      exit 2
    fi
  fi
  mkdir -p "${WORK_DIR}"
else
  WORK_DIR="$(mktemp -d "${TMPDIR:-/tmp}/aegon-consumer-smoke.XXXXXX")"
  WORK_DIR="$(cd "${WORK_DIR}" && pwd -P)"
fi

cleanup() {
  if [[ "${KEEP}" -eq 0 && -n "${WORK_DIR:-}" && -d "${WORK_DIR}" ]]; then
    rm -rf "${WORK_DIR}"
  fi
}
trap cleanup EXIT

LOGS_DIR="${WORK_DIR}/logs"
NO_RUST_BIN="${WORK_DIR}/no-rust-bin"
mkdir -p "${LOGS_DIR}" "${NO_RUST_BIN}"

# Make Rust and upstream LLVM unreachable during prebuilt Gradle builds.
for tool in cargo rustc rustup; do
  cat > "${NO_RUST_BIN}/${tool}" <<EOF
#!/usr/bin/env bash
echo "ERROR: ${tool} must not be invoked in prebuilt mode" >&2
exit 99
EOF
  chmod +x "${NO_RUST_BIN}/${tool}"
done

SANITIZED_PATH="$(python3 - "${PATH}" "${NO_RUST_BIN}" <<'PY'
import os, sys
parts = [p for p in sys.argv[1].split(os.pathsep) if p and ".cargo" not in p and ".toolchain" not in p]
print(os.pathsep.join([sys.argv[2]] + parts))
PY
)"

GRADLE_WORKERS="${AEGON_SMOKE_GRADLE_WORKERS:-}"
if [[ -z "${GRADLE_WORKERS}" && "${CI:-}" == "true" ]]; then
  GRADLE_WORKERS="2"
fi

apk_size_mb() {
  local apk="$1"
  local bytes
  bytes="$(wc -c < "${apk}" | tr -d '[:space:]')" || return 1
  awk -v b="${bytes}" 'BEGIN { printf "%.1f MB", b / 1048576.0 }'
}

# Runs ./gradlew --no-daemon with Rust & LLVM unreachable.
# Caller may pass extra env overrides via EXTRA_ENV=(KEY=VAL ...).
run_gradle_raw() {
  local project_dir="$1"
  local log_file="$2"
  shift 2
  local extra_gradle=()
  if [[ -n "${GRADLE_WORKERS}" ]]; then
    extra_gradle+=("--max-workers=${GRADLE_WORKERS}")
  fi
  (
    cd "${project_dir}" &&
    env \
      -u AEGON_PREBUILT_DIR \
      -u AEGON_BUILD_FROM_SOURCE \
      PATH="${SANITIZED_PATH}" \
      CARGO="/nonexistent/cargo" \
      ANDROID_HOME="${ANDROID_HOME}" \
      ANDROID_SDK_ROOT="${ANDROID_HOME}" \
      "${EXTRA_ENV[@]}" \
      ./gradlew --no-daemon --console=plain "${extra_gradle[@]}" "$@"
  ) >"${log_file}" 2>&1
}

run_gradle_expect_pass() {
  local project_dir="$1"
  local log_file="$2"
  shift 2
  if ! run_gradle_raw "${project_dir}" "${log_file}" "$@"; then
    echo "--- Gradle failed unexpectedly (last 80 lines of ${log_file}) ---" >&2
    tail -n 80 "${log_file}" >&2 || true
    return 1
  fi
}

run_gradle_expect_fail() {
  local label="$1"
  local expected_regex="$2"
  local project_dir="$3"
  local log_file="$4"
  shift 4
  if run_gradle_raw "${project_dir}" "${log_file}" "$@"; then
    echo "error [${label}]: Gradle succeeded unexpectedly (expected failure matching /${expected_regex}/)" >&2
    return 1
  fi
  if ! grep -Eq "${expected_regex}" "${log_file}"; then
    echo "error [${label}]: Gradle failed, but log did not match /${expected_regex}/ (last 60 lines):" >&2
    tail -n 60 "${log_file}" >&2 || true
    return 1
  fi
  echo "  OK [${label}]: failed as expected"
}

verify_apk_contents() {
  local case_name="$1"
  local apk_path="$2"
  local require_dsp_sha="$3" # "1" or "0"

  python3 - "${case_name}" "${apk_path}" "${require_dsp_sha}" <<'PY'
import hashlib
import re
import struct
import sys
import zipfile

case_name, apk_path, req_sha = sys.argv[1], sys.argv[2], sys.argv[3] == "1"
errors: list[str] = []

FORBIDDEN = [
    re.compile(r"(^|/)lib(cdsp|adsp|mdsp|sdsp)rpc[^/]*\.so$", re.IGNORECASE),
    re.compile(r"(^|/)[^/]*qnn[^/]*$", re.IGNORECASE),
    re.compile(r"(^|/)[^/]*snpe[^/]*$", re.IGNORECASE),
    re.compile(r"(^|/)[^/]*litert[^/]*$", re.IGNORECASE),
    re.compile(r"(^|/)[^/]*qaic[^/]*$", re.IGNORECASE),
    re.compile(r"(^|/)[^/]*hmx[^/]*$", re.IGNORECASE),
    re.compile(r"(^|/)libhtp[^/]*\.so$", re.IGNORECASE),
    re.compile(r"hexagon[-_]?sdk", re.IGNORECASE),
    re.compile(r"qualcomm", re.IGNORECASE),
]

BUILD_PATH_RE = re.compile(
    rb"(/(?:srv|home|Users|root|github/workspace)/[^\x00-\x1f\"'\s<>]{1,120}"
    rb"|(?<!/data/local)(?<!/var)/tmp/[^\x00-\x1f\"'\s<>]{1,120})"
)


def parse_elf64_needed(elf: bytes) -> list[str]:
    e_shoff = struct.unpack_from("<Q", elf, 40)[0]
    e_shentsize, e_shnum = struct.unpack_from("<HH", elf, 58)
    dyn_sec = None
    for idx in range(e_shnum):
        off = e_shoff + idx * e_shentsize
        sh_type = struct.unpack_from("<I", elf, off + 4)[0]
        if sh_type == 6:  # SHT_DYNAMIC
            sh_offset, sh_size, sh_link = struct.unpack_from("<QQI", elf, off + 24)
            dyn_sec = (sh_offset, sh_size, sh_link)
            break
    if not dyn_sec:
        return []
    dyn_off, dyn_sz, str_idx = dyn_sec
    str_hdr = e_shoff + str_idx * e_shentsize
    str_off, str_sz = struct.unpack_from("<QQ", elf, str_hdr + 24)
    dynstr = elf[str_off:str_off + str_sz]
    needed = []
    for pos in range(dyn_off, dyn_off + dyn_sz, 16):
        d_tag, d_val = struct.unpack_from("<qQ", elf, pos)
        if d_tag == 0:
            break
        if d_tag == 1:
            end = dynstr.find(b"\x00", d_val)
            needed.append(dynstr[d_val:end].decode("utf-8", errors="replace"))
    return needed


def check_elf64(entry: str, data: bytes, exp_machine: int, check_jni_deps: bool) -> None:
    if len(data) < 64 or data[:4] != b"\x7fELF":
        errors.append(f"{entry}: not a valid ELF64 binary")
        return
    if data[4] != 2 or data[5] != 1:
        errors.append(f"{entry}: expected ELF64 LE, got class={data[4]}, data={data[5]}")
        return
    e_machine = struct.unpack_from("<H", data, 18)[0]
    if e_machine != exp_machine:
        errors.append(f"{entry}: expected e_machine={exp_machine}, got {e_machine}")
        return
    e_phoff = struct.unpack_from("<Q", data, 32)[0]
    e_phentsize, e_phnum = struct.unpack_from("<HH", data, 54)
    loads = 0
    for i in range(e_phnum):
        off = e_phoff + i * e_phentsize
        if struct.unpack_from("<I", data, off)[0] == 1:
            loads += 1
            p_align = struct.unpack_from("<Q", data, off + 48)[0]
            if p_align < 16384:
                errors.append(f"{entry}: PT_LOAD {i} p_align={p_align} < 16384")
    if loads == 0:
        errors.append(f"{entry}: no PT_LOAD segments")
    m = BUILD_PATH_RE.search(data)
    if m:
        errors.append(f"{entry}: build-machine path leak: {m.group(1).decode('utf-8', errors='replace')!r}")
    if check_jni_deps:
        needed = parse_elf64_needed(data)
        if "libaegon.so" not in needed:
            errors.append(f"{entry}: DT_NEEDED missing bare 'libaegon.so' (got {needed})")
        for dep in needed:
            if "/" in dep:
                errors.append(f"{entry}: DT_NEEDED contains host path: {dep}")
            if dep == "libc++_shared.so":
                errors.append(f"{entry}: unexpected DT_NEEDED libc++_shared.so (expected static STL)")


with zipfile.ZipFile(apk_path, "r") as zf:
    names = zf.namelist()
    name_set = set(names)

    for n in names:
        if n.startswith("lib/") and "dsp_skel" in n:
            errors.append(f"Forbidden Hexagon DSP library under lib/: {n}")
        for pat in FORBIDDEN:
            if pat.search(n):
                errors.append(f"Forbidden vendor SDK entry in APK: {n}")
                break

    for entry, mach, is_jni in (
        ("lib/arm64-v8a/libaegon.so", 183, False),
        ("lib/arm64-v8a/libaegon_jni.so", 183, True),
        ("lib/x86_64/libaegon.so", 62, False),
        ("lib/x86_64/libaegon_jni.so", 62, True),
    ):
        if entry not in name_set:
            errors.append(f"Missing required native library: {entry}")
        else:
            check_elf64(entry, zf.read(entry), mach, is_jni)

    dsp_entry = "assets/dsp/libaegon_dsp_skel.so"
    if dsp_entry not in name_set:
        errors.append(f"Missing required DSP asset: {dsp_entry}")
    else:
        dsp_bytes = zf.read(dsp_entry)
        if len(dsp_bytes) < 52 or dsp_bytes[:4] != b"\x7fELF" or dsp_bytes[4] != 1 or struct.unpack_from("<H", dsp_bytes, 18)[0] != 164:
            errors.append(f"{dsp_entry}: not an ELF32 Hexagon binary")
        sha_entry = "assets/dsp/libaegon_dsp_skel.so.sha256"
        if req_sha and sha_entry not in name_set:
            errors.append(f"Missing required DSP hash asset: {sha_entry}")
        elif sha_entry in name_set:
            want = zf.read(sha_entry).decode("utf-8", errors="replace").strip().split()[0].lower()
            got = hashlib.sha256(dsp_bytes).hexdigest()
            if want != got:
                errors.append(f"{sha_entry}: mismatch (expected {want}, got {got})")

if errors:
    for err in errors:
        print(f"error [{case_name}]: {err}", file=sys.stderr)
    sys.exit(1)

print(f"  OK [{case_name}]: APK verified (arm64-v8a + x86_64, 16 KB aligned, DSP asset, zero vendor SDKs, zero path leaks)")
PY
}

# --- Case 1: Maven consumer (android/aegon-sdk/consumer-smoke) ---
run_case_maven() {
  local repo_dir="${WORK_DIR}/maven-repo"
  local smoke_dir="${WORK_DIR}/maven-smoke"
  local log_file="${LOGS_DIR}/maven.log"

  rm -rf "${repo_dir}" "${smoke_dir}" || return 1
  mkdir -p "${repo_dir}" "${smoke_dir}" || return 1

  unzip -q "${MAVEN_ZIP}" -d "${repo_dir}" || return 1

  # Discover the published Maven version inside the zip.
  local aar_ver
  aar_ver="$(find "${repo_dir}/dev/aegoninfer/aegon-android" -mindepth 1 -maxdepth 1 -type d -printf '%f\n' | sort | head -n 1 || true)"
  if [[ -z "${aar_ver}" ]]; then
    echo "error [maven]: no version directory found under ${repo_dir}/dev/aegoninfer/aegon-android" >&2
    return 1
  fi

  # Copy consumer-smoke into temp workdir without build outputs so the git checkout stays clean.
  python3 - "${REPO_ROOT}/android/aegon-sdk/consumer-smoke" "${smoke_dir}" <<'PY' || return 1
import os, shutil, sys
src_root, dst_root = sys.argv[1], sys.argv[2]
skip = {"build", ".gradle", ".kotlin", ".cxx"}
for root, dirs, files in os.walk(src_root):
    dirs[:] = [d for d in dirs if d not in skip]
    rel_dir = os.path.relpath(root, src_root)
    out_dir = dst_root if rel_dir == "." else os.path.join(dst_root, rel_dir)
    os.makedirs(out_dir, exist_ok=True)
    for name in files:
        shutil.copy2(os.path.join(root, name), os.path.join(out_dir, name))
PY
  chmod +x "${smoke_dir}/gradlew" || return 1

  EXTRA_ENV=()
  run_gradle_expect_pass "${smoke_dir}" "${log_file}" \
    :app:assembleRelease \
    "-PaegonLocalRepo=${repo_dir}" \
    "-PaegonVersion=${aar_ver}" || return 1

  local apk="${smoke_dir}/app/build/outputs/apk/release/app-release-unsigned.apk"
  if [[ ! -f "${apk}" ]]; then
    apk="${smoke_dir}/app/build/outputs/apk/release/app-release.apk"
  fi
  if [[ ! -f "${apk}" ]]; then
    echo "error [maven]: expected release APK not found under ${smoke_dir}/app/build/outputs/apk/release/" >&2
    return 1
  fi

  if grep -Eq '(configureCMake|buildCMake)' "${log_file}"; then
    echo "error [maven]: unexpected CMake task ran in Maven consumer build" >&2
    return 1
  fi

  verify_apk_contents maven "${apk}" 0 || return 1
  LAST_SUMMARY="$(apk_size_mb "${apk}")" || return 1

  if [[ "${KEEP}" -eq 0 ]]; then
    rm -rf "${smoke_dir}" "${repo_dir}" || return 1
  fi
}

# --- Shared Expo consumer app setup ---
EXPO_APP_DIR="${WORK_DIR}/expo-app"
EXPO_APP_READY=0

ensure_expo_app() {
  if [[ "${EXPO_APP_READY}" -eq 1 && -d "${EXPO_APP_DIR}/android" ]]; then
    return 0
  fi

  local setup_log="${LOGS_DIR}/expo-setup.log"
  rm -rf "${EXPO_APP_DIR}"

  if ! (
    cd "${WORK_DIR}" &&
    CI=1 npx --yes create-expo-app expo-app --template "${EXPO_TEMPLATE}" --yes
  ) >"${setup_log}" 2>&1; then
    echo "--- create-expo-app failed (last 60 lines of ${setup_log}) ---" >&2
    tail -n 60 "${setup_log}" >&2 || true
    return 1
  fi

  if ! (
    cd "${EXPO_APP_DIR}" &&
    npm install --no-audit --no-fund "${EXPO_TGZ}"
  ) >>"${setup_log}" 2>&1; then
    echo "--- npm install ${EXPO_TGZ} failed (last 60 lines of ${setup_log}) ---" >&2
    tail -n 60 "${setup_log}" >&2 || true
    return 1
  fi

  node - "${EXPO_APP_DIR}/app.json" <<'JS'
const fs = require("node:fs");
const appJsonPath = process.argv[2];
const cfg = JSON.parse(fs.readFileSync(appJsonPath, "utf8"));
cfg.expo = cfg.expo || {};
cfg.expo.android = cfg.expo.android || {};
cfg.expo.android.package = "dev.aegoninfer.smoke.expo";
const plugins = Array.isArray(cfg.expo.plugins) ? cfg.expo.plugins : [];
if (!plugins.some((p) => p === "expo-aegon" || (Array.isArray(p) && p[0] === "expo-aegon"))) {
  plugins.push("expo-aegon");
}
cfg.expo.plugins = plugins;
fs.writeFileSync(appJsonPath, JSON.stringify(cfg, null, 2) + "\n");
JS

  cat > "${EXPO_APP_DIR}/App.tsx" <<'EOF'
import React from "react";
import { Text, View } from "react-native";
import { IMAGE_MARKER, createEngine, isAegonError } from "expo-aegon";

export default function App() {
  const ready = typeof createEngine === "function" && typeof isAegonError === "function";
  return (
    <View>
      <Text>{`${ready}:${IMAGE_MARKER}`}</Text>
    </View>
  );
}
EOF

  if ! (
    cd "${EXPO_APP_DIR}" &&
    CI=1 npx expo prebuild -p android --no-install
  ) >>"${setup_log}" 2>&1; then
    echo "--- expo prebuild failed (last 60 lines of ${setup_log}) ---" >&2
    tail -n 60 "${setup_log}" >&2 || true
    return 1
  fi

  EXPO_APP_READY=1
}

# --- Case 2: Expo prebuilt consumer (.tgz -> expo prebuild -> Gradle release APK) ---
run_case_expo() {
  local log_file="${LOGS_DIR}/expo.log"
  local apk="${EXPO_APP_DIR}/android/app/build/outputs/apk/release/app-release.apk"

  ensure_expo_app || return 1
  rm -f "${apk}" || return 1

  EXTRA_ENV=()
  run_gradle_expect_pass "${EXPO_APP_DIR}/android" "${log_file}" :app:assembleRelease || return 1

  if ! grep -Eq 'expo-aegon: native mode = prebuilt \(bundled' "${log_file}"; then
    echo "error [expo]: Gradle log did not confirm bundled prebuilt mode" >&2
    return 1
  fi
  if grep -Eq 'buildAegonNativeFromSource' "${log_file}"; then
    echo "error [expo]: source build task unexpectedly ran in prebuilt mode" >&2
    return 1
  fi

  verify_apk_contents expo "${apk}" 1 || return 1
  LAST_SUMMARY="$(apk_size_mb "${apk}")" || return 1

  if [[ "${KEEP}" -eq 0 ]] && ! case_selected tiers; then
    rm -rf "${EXPO_APP_DIR}" || return 1
    EXPO_APP_READY=0
  fi
}

# --- Case 3: 4 priority tiers + x86_64-only + tampered hash / missing ABI / missing file ---
run_case_tiers() {
  ensure_expo_app || return 1

  local extract_wrap="${WORK_DIR}/tier-tarball"
  local prebuilt_extract="${extract_wrap}/aegon-native-android-${VERSION}"
  local bundled_dir="${EXPO_APP_DIR}/node_modules/expo-aegon/android/prebuilt"
  local bundled_backup="${WORK_DIR}/bundled-prebuilt-backup"
  local android_dir="${EXPO_APP_DIR}/android"

  rm -rf "${extract_wrap}" "${bundled_backup}" || return 1
  mkdir -p "${extract_wrap}" || return 1
  tar -xzf "${NATIVE_TARBALL}" -C "${extract_wrap}" || return 1
  if [[ ! -d "${prebuilt_extract}" ]]; then
    echo "error [tiers]: expected extracted directory ${prebuilt_extract}" >&2
    return 1
  fi

  # Helper to always restore bundled_dir if a sub-check fails partway through.
  restore_bundled() {
    if [[ -d "${bundled_backup}" ]]; then
      rm -rf "${bundled_dir}"
      mv "${bundled_backup}" "${bundled_dir}"
    fi
  }
  trap 'restore_bundled; cleanup' EXIT

  # 1. Tier 3: bundled android/prebuilt/
  EXTRA_ENV=()
  run_gradle_expect_pass "${android_dir}" "${LOGS_DIR}/tier3-bundled.log" :expo-aegon:assembleRelease || return 1
  grep -Eq 'expo-aegon: native mode = prebuilt \(bundled' "${LOGS_DIR}/tier3-bundled.log" || {
    echo "error [tiers/tier3]: expected bundled prebuilt mode in log" >&2
    return 1
  }
  echo "  OK [tiers]: Tier 3 (bundled android/prebuilt/) passed"

  # 2. Tier 2: explicit -PaegonPrebuiltDir and AEGON_PREBUILT_DIR override Tier 3
  # Poison Tier 3's DSP hash so only Tier 2 can succeed.
  cp -a "${bundled_dir}" "${bundled_backup}" || return 1
  printf '%064d  libaegon_dsp_skel.so\n' 0 > "${bundled_dir}/dsp/libaegon_dsp_skel.so.sha256" || return 1

  EXTRA_ENV=()
  run_gradle_expect_pass "${android_dir}" "${LOGS_DIR}/tier2-prop.log" \
    :expo-aegon:assembleRelease "-PaegonPrebuiltDir=${prebuilt_extract}" || return 1
  grep -Eq 'expo-aegon: native mode = prebuilt \(explicit -PaegonPrebuiltDir' "${LOGS_DIR}/tier2-prop.log" || {
    echo "error [tiers/tier2-prop]: expected explicit -PaegonPrebuiltDir mode in log" >&2
    return 1
  }

  EXTRA_ENV=("AEGON_PREBUILT_DIR=${prebuilt_extract}")
  run_gradle_expect_pass "${android_dir}" "${LOGS_DIR}/tier2-env.log" \
    :expo-aegon:assembleRelease || return 1
  grep -Eq 'expo-aegon: native mode = prebuilt \(explicit AEGON_PREBUILT_DIR' "${LOGS_DIR}/tier2-env.log" || {
    echo "error [tiers/tier2-env]: expected explicit AEGON_PREBUILT_DIR mode in log" >&2
    return 1
  }

  # Restore valid Tier 3, then prove a nonexistent explicit Tier 2 fails (no fallback to Tier 3).
  restore_bundled
  EXTRA_ENV=()
  run_gradle_expect_fail "tiers/tier2-nonexistent" "does not exist" \
    "${android_dir}" "${LOGS_DIR}/tier2-nonexistent.log" \
    :expo-aegon:assembleRelease "-PaegonPrebuiltDir=${WORK_DIR}/does-not-exist" || return 1
  echo "  OK [tiers]: Tier 2 (-PaegonPrebuiltDir / AEGON_PREBUILT_DIR & no fallback) passed"

  # 3. Tier 1: -PaegonBuildFromSource=true and AEGON_BUILD_FROM_SOURCE=1 override Tier 2 & Tier 3
  EXTRA_ENV=()
  run_gradle_expect_fail "tiers/tier1-prop" "outside a full Aegon repository checkout" \
    "${android_dir}" "${LOGS_DIR}/tier1-prop.log" \
    :expo-aegon:assembleRelease -PaegonBuildFromSource=true "-PaegonPrebuiltDir=${prebuilt_extract}" || return 1

  EXTRA_ENV=("AEGON_BUILD_FROM_SOURCE=1" "AEGON_PREBUILT_DIR=${prebuilt_extract}")
  run_gradle_expect_fail "tiers/tier1-env" "outside a full Aegon repository checkout" \
    "${android_dir}" "${LOGS_DIR}/tier1-env.log" \
    :expo-aegon:assembleRelease || return 1
  echo "  OK [tiers]: Tier 1 (-PaegonBuildFromSource / AEGON_BUILD_FROM_SOURCE) passed"

  # 4. Tier 4: no override and no bundled android/prebuilt/ -> source build (stops with 3 ways forward)
  mv "${bundled_dir}" "${bundled_backup}" || return 1
  EXTRA_ENV=()
  run_gradle_expect_fail "tiers/tier4-default" "outside a full Aegon repository checkout" \
    "${android_dir}" "${LOGS_DIR}/tier4-default.log" \
    :expo-aegon:assembleRelease || return 1
  grep -Eq 'expo-aegon: native mode = source \(default\)' "${LOGS_DIR}/tier4-default.log" || {
    echo "error [tiers/tier4]: expected default source mode in log" >&2
    return 1
  }
  restore_bundled
  echo "  OK [tiers]: Tier 4 (default source build outside checkout) passed"

  # 5. Tampered & malformed DSP SHA-256 fail fast
  local bad_hash_dir="${WORK_DIR}/tier-bad-hash"
  rm -rf "${bad_hash_dir}" || return 1
  cp -a "${prebuilt_extract}" "${bad_hash_dir}" || return 1
  printf '%064d  libaegon_dsp_skel.so\n' 0 > "${bad_hash_dir}/dsp/libaegon_dsp_skel.so.sha256" || return 1
  EXTRA_ENV=()
  run_gradle_expect_fail "tiers/bad-dsp-hash" "SHA-256 mismatch" \
    "${android_dir}" "${LOGS_DIR}/tier-bad-hash.log" \
    :expo-aegon:assembleRelease "-PaegonPrebuiltDir=${bad_hash_dir}" || return 1

  printf 'not-a-sha256\n' > "${bad_hash_dir}/dsp/libaegon_dsp_skel.so.sha256" || return 1
  run_gradle_expect_fail "tiers/malformed-dsp-hash" "malformed SHA-256" \
    "${android_dir}" "${LOGS_DIR}/tier-malformed-hash.log" \
    :expo-aegon:assembleRelease "-PaegonPrebuiltDir=${bad_hash_dir}" || return 1

  # 6. Missing ABI fails fast; x86_64-only build succeeds
  local missing_abi_dir="${WORK_DIR}/tier-missing-abi"
  rm -rf "${missing_abi_dir}" || return 1
  cp -a "${prebuilt_extract}" "${missing_abi_dir}" || return 1
  rm -f "${missing_abi_dir}/lib/x86_64/libaegon.so" || return 1
  EXTRA_ENV=()
  run_gradle_expect_fail "tiers/missing-abi" "lib/x86_64/libaegon\.so" \
    "${android_dir}" "${LOGS_DIR}/tier-missing-abi.log" \
    :expo-aegon:assembleRelease "-PaegonPrebuiltDir=${missing_abi_dir}" || return 1

  local x86_only_dir="${WORK_DIR}/tier-x86-only"
  rm -rf "${x86_only_dir}" || return 1
  cp -a "${prebuilt_extract}" "${x86_only_dir}" || return 1
  rm -rf "${x86_only_dir}/lib/arm64-v8a" "${x86_only_dir}/dsp" || return 1
  run_gradle_expect_pass "${android_dir}" "${LOGS_DIR}/tier-x86-only.log" \
    :expo-aegon:assembleRelease "-PaegonPrebuiltDir=${x86_only_dir}" -PreactNativeArchitectures=x86_64 || return 1
  echo "  OK [tiers]: x86_64-only build passed"

  # 7. Missing DSP file & missing header fail fast
  local missing_file_dir="${WORK_DIR}/tier-missing-file"
  rm -rf "${missing_file_dir}" || return 1
  cp -a "${prebuilt_extract}" "${missing_file_dir}" || return 1
  rm -f "${missing_file_dir}/dsp/libaegon_dsp_skel.so" || return 1
  EXTRA_ENV=()
  run_gradle_expect_fail "tiers/missing-dsp" "libaegon_dsp_skel\.so" \
    "${android_dir}" "${LOGS_DIR}/tier-missing-dsp.log" \
    :expo-aegon:assembleRelease "-PaegonPrebuiltDir=${missing_file_dir}" || return 1

  cp -f "${prebuilt_extract}/dsp/libaegon_dsp_skel.so" "${missing_file_dir}/dsp/libaegon_dsp_skel.so" || return 1
  rm -f "${missing_file_dir}/include/aegon.h" || return 1
  run_gradle_expect_fail "tiers/missing-header" "aegon\.h" \
    "${android_dir}" "${LOGS_DIR}/tier-missing-header.log" \
    :expo-aegon:assembleRelease "-PaegonPrebuiltDir=${missing_file_dir}" || return 1

  LAST_SUMMARY="4 tiers + x86_64-only + tamper/missing-ABI/missing-file verified"

  trap cleanup EXIT
  if [[ "${KEEP}" -eq 0 ]]; then
    rm -rf "${EXPO_APP_DIR}" "${extract_wrap}" "${bad_hash_dir}" "${missing_abi_dir}" "${x86_only_dir}" "${missing_file_dir}" || return 1
    EXPO_APP_READY=0
  fi
}

FAILURES=0
for c in "${SELECTED_CASES[@]}"; do
  LAST_SUMMARY=""
  rc=0
  case "$c" in
    maven) run_case_maven || rc=$? ;;
    expo)  run_case_expo  || rc=$? ;;
    tiers) run_case_tiers || rc=$? ;;
  esac
  if [[ "${rc}" -eq 0 ]]; then
    echo "PASS ${c} (${LAST_SUMMARY})"
  else
    echo "FAIL ${c} (exit ${rc})" >&2
    FAILURES=$((FAILURES + 1))
  fi
done

if [[ "${KEEP}" -eq 1 ]]; then
  echo "Kept working directory: ${WORK_DIR}"
fi

if [[ "${FAILURES}" -gt 0 ]]; then
  exit 1
fi
