#!/usr/bin/env bash
set -euo pipefail

export PATH="${HOME}/.cargo/bin:${HOME}/.local/bin:${PATH}"

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TOOLCHAIN_DIR="${ROOT_DIR}/.toolchain"
RUFF_VERSION="0.17.8"
KTLINT_VERSION="2.0.0"
KTLINT_URL="https://github.com/ktlint/ktlint/releases/download/${KTLINT_VERSION}/ktlint"
KTLINT_SHA256="863fb449dff3d682a28eef9d00efec86e7da80228a413a11d235eda7472478e5"
KTLINT_DIR="${TOOLCHAIN_DIR}/ktlint"
KTLINT_BIN="${KTLINT_DIR}/ktlint"
BINDING_DIR="${ROOT_DIR}/bindings/expo-aegon"

if ! command -v ruff >/dev/null 2>&1 || [ "$(ruff --version | awk '{print $2}')" != "${RUFF_VERSION}" ]; then
  uv tool install --force "ruff==${RUFF_VERSION}"
fi

mkdir -p "${KTLINT_DIR}"
if [ ! -f "${KTLINT_BIN}" ] || ! printf '%s  %s\n' "${KTLINT_SHA256}" "${KTLINT_BIN}" | sha256sum -c --status 2>/dev/null; then
  KTLINT_TMP="${KTLINT_BIN}.tmp.$$"
  trap 'rm -f "${KTLINT_TMP}"' EXIT
  curl -fsSL -o "${KTLINT_TMP}" "${KTLINT_URL}"
  printf '%s  %s\n' "${KTLINT_SHA256}" "${KTLINT_TMP}" | sha256sum -c --status
  chmod +x "${KTLINT_TMP}"
  mv -f "${KTLINT_TMP}" "${KTLINT_BIN}"
  trap - EXIT
else
  chmod +x "${KTLINT_BIN}"
fi

if ! node -e '
const fs = require("fs");
const path = require("path");
const dir = process.argv[1];
const pkg = JSON.parse(fs.readFileSync(path.join(dir, "package.json"), "utf8"));
for (const [name, spec] of Object.entries(pkg.devDependencies || {})) {
  const p = path.join(dir, "node_modules", ...name.split("/"), "package.json");
  if (!fs.existsSync(p)) process.exit(1);
  if (/^\d+\.\d+\.\d+/.test(spec)) {
    const installed = JSON.parse(fs.readFileSync(p, "utf8")).version;
    if (installed !== spec) process.exit(1);
  }
}
' "${BINDING_DIR}"; then
  npm --prefix "${BINDING_DIR}" install --no-package-lock
fi

if ! rustup component list --installed | grep -q '^clippy'; then
  rustup component add clippy
fi

ruff --version
"${KTLINT_BIN}" --version
node "${BINDING_DIR}/node_modules/eslint/bin/eslint.js" --version
cargo clippy --version
