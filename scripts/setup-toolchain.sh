#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TOOLCHAIN_DIR="${ROOT_DIR}/.toolchain"
LLVM_VER="23.1.8"
LLVM_NAME="LLVM-${LLVM_VER}-Linux-X64"
LLVM_URL="https://github.com/llvm/llvm-project/releases/download/llvmorg-${LLVM_VER}/${LLVM_NAME}.tar.zst"
LLVM_DIR="${TOOLCHAIN_DIR}/llvm-${LLVM_VER}"

mkdir -p "${TOOLCHAIN_DIR}"

if [ ! -x "${LLVM_DIR}/bin/clang" ]; then
  echo "Downloading upstream LLVM ${LLVM_VER}..."
  ARCHIVE="${TOOLCHAIN_DIR}/${LLVM_NAME}.tar.zst"
  curl -fL --retry 3 -o "${ARCHIVE}" "${LLVM_URL}"
  echo "Extracting ${LLVM_NAME}..."
  mkdir -p "${LLVM_DIR}"
  tar -I "zstd -d --long=31" -xf "${ARCHIVE}" --strip-components=1 -C "${LLVM_DIR}"
  rm -f "${ARCHIVE}"
fi

ln -sfn "llvm-${LLVM_VER}" "${TOOLCHAIN_DIR}/llvm"
echo "LLVM ready at ${TOOLCHAIN_DIR}/llvm"
"${TOOLCHAIN_DIR}/llvm/bin/clang" --version | head -n 2
"${TOOLCHAIN_DIR}/llvm/bin/clang" -print-targets | grep -i hexagon || true
