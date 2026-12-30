#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LLVM_BIN="${ROOT_DIR}/.toolchain/llvm/bin"
OUT_DIR="${1:-/tmp/aegon-android-dist}"
TARGET_DIR="${CARGO_TARGET_DIR:-/tmp/aegon-target}"

mkdir -p "${OUT_DIR}/lib/arm64-v8a" "${OUT_DIR}/lib/x86_64" "${OUT_DIR}/dsp" "${OUT_DIR}/include"

echo "=== Building Hexagon v75 DSP skeleton (upstream LLVM) ==="
"${LLVM_BIN}/clang" \
  --target=hexagon-unknown-unknown-elf \
  -mcpu=hexagonv75 -mhvx=v75 -mhvx-length=128b -mhmx \
  -Wall -Werror -O3 -fno-math-errno -fno-trapping-math -ffinite-math-only -fPIC -shared -nostdlib \
  -fuse-ld=lld \
  -Wl,-soname,libaegon_dsp_skel.so \
  -Wl,--allow-shlib-undefined \
  -Wl,-z,max-page-size=4096 -Wl,-z,common-page-size=4096 \
  -Wl,-z,separate-loadable-segments -Wl,-z,norelro \
  "${ROOT_DIR}/dsp/aegon_dsp/aegon_dsp_skel.c" \
  -o "${OUT_DIR}/dsp/libaegon_dsp_skel.so"
(cd "${OUT_DIR}/dsp" && sha256sum libaegon_dsp_skel.so > libaegon_dsp_skel.so.sha256)

echo "=== Building Hexagon v68 DSP skeleton (upstream LLVM) ==="
"${LLVM_BIN}/clang" \
  --target=hexagon-unknown-unknown-elf \
  -mcpu=hexagonv68 -mhvx=v68 -mhvx-length=128b -mhmx \
  -Wall -Werror -O3 -fno-math-errno -fno-trapping-math -ffinite-math-only -fPIC -shared -nostdlib \
  -fuse-ld=lld \
  -Wl,-soname,libaegon_dsp_skel_v68.so \
  -Wl,--allow-shlib-undefined \
  -Wl,-z,max-page-size=4096 -Wl,-z,common-page-size=4096 \
  -Wl,-z,separate-loadable-segments -Wl,-z,norelro \
  "${ROOT_DIR}/dsp/aegon_dsp/aegon_dsp_skel.c" \
  -o "${OUT_DIR}/dsp/libaegon_dsp_skel_v68.so"
(cd "${OUT_DIR}/dsp" && sha256sum libaegon_dsp_skel_v68.so > libaegon_dsp_skel_v68.so.sha256)

CARGO_BIN="${CARGO:-$(command -v cargo || echo "${HOME}/.cargo/bin/cargo")}"
if [[ -z "${CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER:-}" || -z "${CARGO_TARGET_X86_64_LINUX_ANDROID_LINKER:-}" ]]; then
  NDK_ROOT="${ANDROID_NDK_ROOT:-${ANDROID_NDK_HOME:-}}"
  if [[ -z "${NDK_ROOT}" ]]; then
    SDK_ROOT="${ANDROID_HOME:-${ANDROID_SDK_ROOT:-${HOME}/Android/Sdk}}"
    if [[ -d "${SDK_ROOT}/ndk" ]]; then
      NDK_ROOT="$(ls -1d "${SDK_ROOT}"/ndk/* 2>/dev/null | sort -V | tail -n 1 || true)"
    fi
  fi
  if [[ -n "${NDK_ROOT}" ]]; then
    HOST_TAG="$(uname -s | tr '[:upper:]' '[:lower:]')-x86_64"
    NDK_BIN="${NDK_ROOT}/toolchains/llvm/prebuilt/${HOST_TAG}/bin"
    : "${CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER:=${NDK_BIN}/aarch64-linux-android34-clang}"
    : "${CARGO_TARGET_AARCH64_LINUX_ANDROID_AR:=${NDK_BIN}/llvm-ar}"
    : "${CARGO_TARGET_X86_64_LINUX_ANDROID_LINKER:=${NDK_BIN}/x86_64-linux-android34-clang}"
    : "${CARGO_TARGET_X86_64_LINUX_ANDROID_AR:=${NDK_BIN}/llvm-ar}"
    export CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER CARGO_TARGET_AARCH64_LINUX_ANDROID_AR
    export CARGO_TARGET_X86_64_LINUX_ANDROID_LINKER CARGO_TARGET_X86_64_LINUX_ANDROID_AR
  fi
fi

SEP=$'\x1f'
ANDROID_RUSTFLAGS="-Clink-arg=-Wl,-z,max-page-size=16384"
ANDROID_RUSTFLAGS+="${SEP}--remap-path-prefix=${HOME}=/home-dir"
ANDROID_RUSTFLAGS+="${SEP}--remap-path-prefix=${CARGO_HOME:-${HOME}/.cargo}=/cargo"
ANDROID_RUSTFLAGS+="${SEP}--remap-path-prefix=${ROOT_DIR}=/aegon"
ANDROID_RUSTFLAGS+="${SEP}--remap-path-prefix=${TARGET_DIR}=/target"
if [[ -n "${CARGO_ENCODED_RUSTFLAGS:-}" ]]; then
  ANDROID_RUSTFLAGS="${CARGO_ENCODED_RUSTFLAGS}${SEP}${ANDROID_RUSTFLAGS}"
elif [[ -n "${RUSTFLAGS:-}" ]]; then
  read -r -a USER_RUSTFLAGS <<< "${RUSTFLAGS}"
  for ((i = ${#USER_RUSTFLAGS[@]} - 1; i >= 0; i--)); do
    ANDROID_RUSTFLAGS="${USER_RUSTFLAGS[i]}${SEP}${ANDROID_RUSTFLAGS}"
  done
fi
export CARGO_ENCODED_RUSTFLAGS="${ANDROID_RUSTFLAGS}"

build_libaegon() {
  local target="$1"
  echo "=== Cross-compiling Rust libaegon.so with DT_SONAME (${target}) ==="
  "${CARGO_BIN}" rustc --locked \
    --manifest-path "${ROOT_DIR}/Cargo.toml" \
    --target "${target}" \
    --release -p aegon-abi --lib \
    --target-dir "${TARGET_DIR}" \
    -- -C link-arg=-Wl,-soname,libaegon.so
}

echo "=== Cross-compiling Rust tools (aarch64-linux-android) ==="
"${CARGO_BIN}" build --locked \
  --manifest-path "${ROOT_DIR}/Cargo.toml" \
  --target aarch64-linux-android \
  --release --bins -p aegon-core -p aegon-abi -p aegon-hexagon \
  --target-dir "${TARGET_DIR}"

build_libaegon aarch64-linux-android
build_libaegon x86_64-linux-android

ARM64_OUT="${TARGET_DIR}/aarch64-linux-android/release"
cp "${ARM64_OUT}/libaegon.so" "${OUT_DIR}/lib/arm64-v8a/"
cp "${TARGET_DIR}/x86_64-linux-android/release/libaegon.so" "${OUT_DIR}/lib/x86_64/"
cp "${ROOT_DIR}/include/aegon.h" "${OUT_DIR}/include/"

cp "${ARM64_OUT}/libaegon.so" "${OUT_DIR}/"
cp "${OUT_DIR}/dsp/libaegon_dsp_skel.so" "${OUT_DIR}/"
cp "${OUT_DIR}/dsp/libaegon_dsp_skel_v68.so" "${OUT_DIR}/"
cp "${ARM64_OUT}/aegon-cli" "${OUT_DIR}/"
cp "${ARM64_OUT}/aegon_pack" "${OUT_DIR}/aegon-pack"
cp "${ARM64_OUT}/hvx_gemv_bench" "${OUT_DIR}/"
cp "${ROOT_DIR}/include/aegon.h" "${OUT_DIR}/"

ls -lhR "${OUT_DIR}/lib" "${OUT_DIR}/dsp"
