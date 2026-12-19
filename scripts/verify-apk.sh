#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<EOF
Usage: $(basename "$0") <path-to-apk>

Verifies an Aegon Bench APK meets all native packaging, zero-SDK, and manifest invariants:
  1. Contains lib/arm64-v8a/libaegon.so (ELF64 AArch64)
  2. Contains lib/arm64-v8a/libaegon_jni.so (ELF64 AArch64)
  3. Contains assets/dsp/libaegon_dsp_skel.so (ELF32 Hexagon/QDSP6) and NOT under lib/
  4. Contains ZERO proprietary vendor SDK files (QNN, SNPE, LiteRT, bundled libcdsprpc,
     Hexagon SDK, Qualcomm libs/NOTICEs)
  5. AndroidManifest.xml enables android:extractNativeLibs="true" and declares
     <uses-native-library android:name="libcdsprpc.so" ... />
EOF
}

if [[ $# -ne 1 ]] || [[ "$1" == "-h" ]] || [[ "$1" == "--help" ]]; then
  usage
  exit $([[ $# -eq 1 ]] && echo 0 || echo 1)
fi

APK_PATH="$1"
if [[ ! -f "${APK_PATH}" ]]; then
  echo "ERROR: APK not found: ${APK_PATH}" >&2
  exit 1
fi

SDK_ROOT="${ANDROID_SDK_ROOT:-${ANDROID_HOME:-${HOME}/Android/Sdk}}"

find_aapt2() {
  if [[ -n "${AAPT2:-}" ]] && [[ -x "${AAPT2}" ]]; then
    echo "${AAPT2}"
    return 0
  fi
  if command -v aapt2 >/dev/null 2>&1; then
    command -v aapt2
    return 0
  fi
  if [[ -d "${SDK_ROOT}/build-tools" ]]; then
    local candidate
    candidate="$(find "${SDK_ROOT}/build-tools" -maxdepth 2 -type f -name aapt2 2>/dev/null | sort -V | tail -n 1 || true)"
    if [[ -n "${candidate}" ]] && [[ -x "${candidate}" ]]; then
      echo "${candidate}"
      return 0
    fi
  fi
  return 1
}

find_apkanalyzer() {
  if [[ -n "${APKANALYZER:-}" ]] && [[ -x "${APKANALYZER}" ]]; then
    echo "${APKANALYZER}"
    return 0
  fi
  if command -v apkanalyzer >/dev/null 2>&1; then
    command -v apkanalyzer
    return 0
  fi
  if [[ -d "${SDK_ROOT}/cmdline-tools" ]]; then
    local candidate
    candidate="$(find "${SDK_ROOT}/cmdline-tools" -maxdepth 3 -type f -name apkanalyzer 2>/dev/null | sort -V | tail -n 1 || true)"
    if [[ -n "${candidate}" ]] && [[ -x "${candidate}" ]]; then
      echo "${candidate}"
      return 0
    fi
  fi
  return 1
}

AAPT2_BIN="$(find_aapt2 || true)"
APKANALYZER_BIN="$(find_apkanalyzer || true)"

echo "=== Verifying APK contents & ELF architectures: ${APK_PATH} ==="

python3 - "${APK_PATH}" <<'PY'
import re
import struct
import sys
import zipfile

apk_path = sys.argv[1]
errors = []

with zipfile.ZipFile(apk_path, "r") as zf:
    names = zf.namelist()
    name_set = set(names)

    required = [
        ("lib/arm64-v8a/libaegon.so", 2, 183, "ELF64 AArch64"),
        ("lib/arm64-v8a/libaegon_jni.so", 2, 183, "ELF64 AArch64"),
        ("assets/dsp/libaegon_dsp_skel.so", 1, 164, "ELF32 Hexagon/QDSP6"),
    ]

    for entry, exp_class, exp_machine, desc in required:
        if entry not in name_set:
            errors.append(f"Missing required entry: {entry}")
            continue
        hdr = zf.read(entry)[:20]
        if len(hdr) < 20 or hdr[:4] != b"\x7fELF":
            errors.append(f"{entry}: not a valid ELF binary")
            continue
        ei_class = hdr[4]
        ei_data = hdr[5]
        endian = "<" if ei_data == 1 else ">"
        e_machine = struct.unpack(endian + "H", hdr[18:20])[0]
        if ei_class != exp_class or e_machine != exp_machine:
            errors.append(
                f"{entry}: expected {desc} (class={exp_class}, machine={exp_machine}), "
                f"got class={ei_class}, machine={e_machine}"
            )
        else:
            info = zf.getinfo(entry)
            print(f"  OK: {entry} ({desc}, {info.file_size} bytes)")

    # Verify libaegon_jni.so DT_NEEDED entries contain bare sonames (no build-host '/' paths).
    if "lib/arm64-v8a/libaegon_jni.so" in name_set:
        elf = zf.read("lib/arm64-v8a/libaegon_jni.so")
        e_shoff = struct.unpack("<Q", elf[40:48])[0]
        e_shentsize, e_shnum = struct.unpack("<HH", elf[58:62])
        dyn_sec = None
        dynstr_sec = None
        for idx in range(e_shnum):
            off = e_shoff + idx * e_shentsize
            sh_type = struct.unpack("<I", elf[off + 4:off + 8])[0]
            sh_offset, sh_size, sh_link = struct.unpack("<QQI", elf[off + 24:off + 44])
            if sh_type == 6:  # SHT_DYNAMIC
                dyn_sec = (sh_offset, sh_size, sh_link)
                break
        if dyn_sec:
            dyn_off, dyn_sz, str_idx = dyn_sec
            str_hdr = e_shoff + str_idx * e_shentsize
            str_off, str_sz = struct.unpack("<QQ", elf[str_hdr + 24:str_hdr + 40])
            dynstr = elf[str_off:str_off + str_sz]
            needed = []
            for pos in range(dyn_off, dyn_off + dyn_sz, 16):
                d_tag, d_val = struct.unpack("<qQ", elf[pos:pos + 16])
                if d_tag == 0:
                    break
                if d_tag == 1:  # DT_NEEDED
                    end = dynstr.find(b"\x00", d_val)
                    name = dynstr[d_val:end].decode("utf-8", errors="replace")
                    needed.append(name)
                    if "/" in name:
                        errors.append(f"libaegon_jni.so DT_NEEDED contains absolute/host path: {name}")
            if "libaegon.so" not in needed:
                errors.append(f"libaegon_jni.so DT_NEEDED missing bare 'libaegon.so' (got {needed})")
            else:
                print(f"  OK: libaegon_jni.so DT_NEEDED = {needed}")

    # DSP skeleton must never live inside lib/ (PackageManager rejects ELF32 in jniLibs).
    for n in names:
        if n.startswith("lib/") and n.endswith("libaegon_dsp_skel.so"):
            errors.append(f"Forbidden placement of Hexagon ELF32 skeleton in jniLibs: {n}")

    # Zero proprietary vendor SDK check.
    forbidden_patterns = [
        re.compile(r"(^|/)[^/]*qnn[^/]*$", re.IGNORECASE),
        re.compile(r"(^|/)[^/]*snpe[^/]*$", re.IGNORECASE),
        re.compile(r"(^|/)[^/]*litert[^/]*$", re.IGNORECASE),
        re.compile(r"(^|/)lib(cdsp|adsp|mdsp|sdsp)rpc[^/]*\.so$", re.IGNORECASE),
        re.compile(r"(^|/)libhtp[^/]*\.so$", re.IGNORECASE),
        re.compile(r"hexagon[-_]?sdk", re.IGNORECASE),
        re.compile(r"qualcomm", re.IGNORECASE),
        re.compile(r"(^|/)[^/]*notice[^/]*(qualcomm|qnn|snpe|qti)", re.IGNORECASE),
        re.compile(r"(^|/)[^/]*(qualcomm|qnn|snpe|qti)[^/]*notice", re.IGNORECASE),
    ]

    for n in names:
        for pat in forbidden_patterns:
            if pat.search(n):
                errors.append(f"Forbidden proprietary/vendor SDK entry found in APK: {n} (matched {pat.pattern})")
                break

if errors:
    for err in errors:
        print(f"ERROR: {err}", file=sys.stderr)
    sys.exit(1)

print("  OK: Zero proprietary vendor SDK entries found.")
PY

echo "=== Verifying AndroidManifest.xml invariants ==="

if [[ -n "${AAPT2_BIN}" ]]; then
  MANIFEST_TREE="$("${AAPT2_BIN}" dump xmltree --file AndroidManifest.xml "${APK_PATH}")"
  python3 - "${MANIFEST_TREE}" <<'PY'
import re
import sys

tree = sys.argv[1]
errors = []

# Check android:extractNativeLibs="true" on <application>
# aapt2 dump xmltree formats boolean true as (type 0x12)0xffffffff or =true
extract_match = re.search(
    r"A:\s+.*extractNativeLibs(?:\([^)]*\))?=(?:\(type 0x12\))?(0xffffffff|0x1|true)\b",
    tree,
    re.IGNORECASE,
)
if not extract_match:
    errors.append("AndroidManifest.xml missing android:extractNativeLibs=\"true\"")
else:
    print("  OK: android:extractNativeLibs=\"true\"")

# Check <uses-native-library android:name="libcdsprpc.so" ... />
in_uses_native = False
uses_native_indent = -1
found_cdsprpc = False

for line in tree.splitlines():
    stripped = line.lstrip(" ")
    indent = len(line) - len(stripped)
    if stripped.startswith("E: uses-native-library"):
        in_uses_native = True
        uses_native_indent = indent
        continue
    if in_uses_native:
        if stripped.startswith("E:") and indent <= uses_native_indent:
            in_uses_native = False
            continue
        if stripped.startswith("A:") and "name" in stripped and '"libcdsprpc.so"' in stripped:
            found_cdsprpc = True
            break

if not found_cdsprpc:
    errors.append("AndroidManifest.xml missing <uses-native-library android:name=\"libcdsprpc.so\" ... />")
else:
    print("  OK: <uses-native-library android:name=\"libcdsprpc.so\" />")

if errors:
    for err in errors:
        print(f"ERROR: {err}", file=sys.stderr)
    sys.exit(1)
PY
elif [[ -n "${APKANALYZER_BIN}" ]]; then
  MANIFEST_XML="$("${APKANALYZER_BIN}" manifest print "${APK_PATH}")"
  python3 - "${MANIFEST_XML}" <<'PY'
import sys
import xml.etree.ElementTree as ET

xml_text = sys.argv[1]
root = ET.fromstring(xml_text)
ns = "{http://schemas.android.com/apk/res/android}"
errors = []

app = root.find("application")
if app is None or app.attrib.get(f"{ns}extractNativeLibs", "").lower() != "true":
    errors.append("AndroidManifest.xml missing android:extractNativeLibs=\"true\"")
else:
    print("  OK: android:extractNativeLibs=\"true\"")

found_cdsprpc = False
if app is not None:
    for elem in app.findall("uses-native-library"):
        if elem.attrib.get(f"{ns}name") == "libcdsprpc.so":
            found_cdsprpc = True
            break

if not found_cdsprpc:
    errors.append("AndroidManifest.xml missing <uses-native-library android:name=\"libcdsprpc.so\" ... />")
else:
    print("  OK: <uses-native-library android:name=\"libcdsprpc.so\" />")

if errors:
    for err in errors:
        print(f"ERROR: {err}", file=sys.stderr)
    sys.exit(1)
PY
else
  echo "ERROR: Neither aapt2 nor apkanalyzer found under ${SDK_ROOT} or PATH; cannot verify AndroidManifest.xml." >&2
  exit 1
fi

echo "=== APK verification PASSED: ${APK_PATH} ==="
