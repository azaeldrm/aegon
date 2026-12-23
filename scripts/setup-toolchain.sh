#!/usr/bin/env bash
# Builds the upstream LLVM that compiles the Hexagon DSP code into .toolchain/llvm.
#
# The pinned commit is on LLVM main because the newest release (23.1.8) rejects -mhmx and every HMX
# instruction. Only clang, lld and the binutils for the Hexagon target are built: about 10 minutes on
# 24 cores. Needs git, a C++17 compiler and python3; cmake and ninja come from PyPI if missing.
#
#   LLVM_JOBS=8 ./scripts/setup-toolchain.sh
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TOOLCHAIN_DIR="${ROOT_DIR}/.toolchain"
LLVM_COMMIT="a3d24e4a4eb6066c4f3cb0cab31c452994c1c635" # clang 24.0.0git
LLVM_NAME="llvm-hexagon-${LLVM_COMMIT:0:12}"
LLVM_DIR="${TOOLCHAIN_DIR}/${LLVM_NAME}"
WORK_DIR="${TOOLCHAIN_DIR}/build-${LLVM_NAME}"
JOBS="${LLVM_JOBS:-$(nproc)}"

mkdir -p "${TOOLCHAIN_DIR}"

if [ ! -x "${LLVM_DIR}/bin/clang" ]; then
  mkdir -p "${WORK_DIR}/src"
  if ! command -v cmake >/dev/null || ! command -v ninja >/dev/null; then
    python3 -m venv "${WORK_DIR}/venv"
    "${WORK_DIR}/venv/bin/pip" install --quiet "cmake==3.31.6" "ninja==1.11.1.4"
    export PATH="${WORK_DIR}/venv/bin:${PATH}"
  fi

  echo "Fetching llvm-project ${LLVM_COMMIT}..."
  [ -d "${WORK_DIR}/src/.git" ] || git init -q "${WORK_DIR}/src"
  git -C "${WORK_DIR}/src" fetch -q --depth 1 https://github.com/llvm/llvm-project.git "${LLVM_COMMIT}"
  git -C "${WORK_DIR}/src" checkout -q --detach FETCH_HEAD

  # clang and lld write their source location into every library they produce. Name the public
  # repository, so that no build-machine path ends up in the DSP library (verify-aar.sh rejects those).
  echo "Building LLVM for Hexagon with ${JOBS} jobs..."
  cmake -G Ninja -S "${WORK_DIR}/src/llvm" -B "${WORK_DIR}/build" \
    -DCMAKE_BUILD_TYPE=Release \
    -DLLVM_FORCE_VC_REPOSITORY=https://github.com/llvm/llvm-project \
    -DLLVM_FORCE_VC_REVISION="${LLVM_COMMIT}" \
    -DCMAKE_INSTALL_PREFIX="${LLVM_DIR}.partial" \
    -DLLVM_TARGETS_TO_BUILD=Hexagon \
    -DLLVM_ENABLE_PROJECTS="clang;lld" \
    -DLLVM_DEFAULT_TARGET_TRIPLE=hexagon-unknown-unknown-elf \
    -DLLVM_INSTALL_TOOLCHAIN_ONLY=ON \
    -DLLVM_DISTRIBUTION_COMPONENTS="clang;clang-resource-headers;lld;llvm-objdump;llvm-mc;llvm-readobj;llvm-readelf;llvm-nm;llvm-ar" \
    -DLLVM_TOOLCHAIN_TOOLS="llvm-objdump;llvm-mc;llvm-readobj;llvm-readelf;llvm-nm;llvm-ar" \
    -DLLVM_INCLUDE_TESTS=OFF -DLLVM_INCLUDE_BENCHMARKS=OFF -DLLVM_INCLUDE_EXAMPLES=OFF \
    -DLLVM_ENABLE_ZLIB=OFF -DLLVM_ENABLE_ZSTD=OFF -DLLVM_ENABLE_LIBXML2=OFF \
    -DCLANG_ENABLE_CIR=OFF -DCLANG_ENABLE_STATIC_ANALYZER=OFF \
    -DLLVM_PARALLEL_LINK_JOBS=4
  rm -rf "${LLVM_DIR}.partial"
  nice -n 10 ninja -C "${WORK_DIR}/build" -j "${JOBS}" install-distribution
  rm -rf "${LLVM_DIR}"
  mv "${LLVM_DIR}.partial" "${LLVM_DIR}"
  rm -rf "${WORK_DIR}"
fi

ln -sfn "${LLVM_NAME}" "${TOOLCHAIN_DIR}/llvm"
echo "LLVM ready at ${TOOLCHAIN_DIR}/llvm"
"${TOOLCHAIN_DIR}/llvm/bin/clang" --version | head -n 2
