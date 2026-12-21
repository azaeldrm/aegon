#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LLVM_BIN="${ROOT_DIR}/.toolchain/llvm/bin"
OUT_DIR="${1:-/tmp/aegon-android-dist}"
TARGET_DIR="${CARGO_TARGET_DIR:-/tmp/aegon-target}"

mkdir -p "${OUT_DIR}"

echo "=== Building Hexagon v75 DSP skeleton (upstream LLVM) ==="
"${LLVM_BIN}/clang" \
  --target=hexagon-unknown-unknown-elf \
  -mcpu=hexagonv75 -mhvx=v75 -mhvx-length=128b \
  -O3 -fno-math-errno -fno-trapping-math -ffinite-math-only -fPIC -shared -nostdlib \
  -fuse-ld=lld \
  -Wl,-soname,libaegon_dsp_skel.so \
  -Wl,--allow-shlib-undefined \
  -Wl,-z,max-page-size=4096 -Wl,-z,common-page-size=4096 \
  -Wl,-z,separate-loadable-segments -Wl,-z,norelro \
  "${ROOT_DIR}/dsp/aegon_dsp/aegon_dsp_skel.c" \
  -o "${OUT_DIR}/libaegon_dsp_skel.so"

echo "=== Cross-compiling Rust tools (aarch64-linux-android) ==="
"${HOME}/.cargo/bin/cargo" build --locked \
  --manifest-path "${ROOT_DIR}/Cargo.toml" \
  --target aarch64-linux-android \
  --release --bins -p aegon-core -p aegon-abi -p aegon-hexagon \
  --target-dir "${TARGET_DIR}"

echo "=== Cross-compiling Rust libaegon.so with DT_SONAME (aarch64-linux-android) ==="
"${HOME}/.cargo/bin/cargo" rustc --locked \
  --manifest-path "${ROOT_DIR}/Cargo.toml" \
  --target aarch64-linux-android \
  --release -p aegon-abi --lib \
  --target-dir "${TARGET_DIR}" \
  -- -C link-arg=-Wl,-soname,libaegon.so

cp "${TARGET_DIR}/aarch64-linux-android/release/libaegon.so" "${OUT_DIR}/"
cp "${TARGET_DIR}/aarch64-linux-android/release/aegon-cli" "${OUT_DIR}/"
cp "${TARGET_DIR}/aarch64-linux-android/release/aegon_pack" "${OUT_DIR}/aegon-pack"
cp "${TARGET_DIR}/aarch64-linux-android/release/hvx_gemv_bench" "${OUT_DIR}/"
cp "${ROOT_DIR}/include/aegon.h" "${OUT_DIR}/"

ls -lh "${OUT_DIR}"
