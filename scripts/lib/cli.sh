#!/usr/bin/env bash

require_opt_arg() {
  local opt="$1"
  local remaining="$2"
  if [[ "${remaining}" -lt 2 ]]; then
    echo "ERROR: Option ${opt} requires a value." >&2
    usage >&2
    exit 1
  fi
}

is_safe_version() {
  local ver="$1"
  if [[ "${ver}" == *"/"* ]] || [[ "${ver}" == *".."* ]] || [[ "${ver}" =~ [[:space:]] ]]; then
    return 1
  fi
  return 0
}

strip_v_prefix() {
  local ver="$1"
  if [[ "${ver}" =~ ^v[0-9] ]]; then
    printf '%s\n' "${ver#v}"
  else
    printf '%s\n' "${ver}"
  fi
}

read_sha256_sidecar() {
  awk 'NR==1 { print tolower($1) }' "$1"
}

sha256_of_file() {
  sha256sum "$1" | awk '{ print tolower($1) }'
}

resolve_android_home() {
  if [[ -n "${ANDROID_HOME:-}" ]]; then
    printf '%s\n' "${ANDROID_HOME}"
  elif [[ -n "${ANDROID_SDK_ROOT:-}" ]]; then
    printf '%s\n' "${ANDROID_SDK_ROOT}"
  elif [[ -d "${HOME}/Android/Sdk" ]]; then
    printf '%s\n' "${HOME}/Android/Sdk"
  fi
}
