#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<EOF
Usage: $(basename "$0") <path-to-apk>

Verifies an Aegon Bench APK meets all native packaging, ABI, alignment, path-leak,
zero-SDK, and manifest invariants:
  1. lib/ contains ONLY arm64-v8a ELF64 AArch64 libraries (rejects other ABIs and ELF32)
  2. Contains lib/arm64-v8a/libaegon.so and lib/arm64-v8a/libaegon_jni.so
  3. Every .so under lib/ has PT_LOAD p_align >= 0x4000 (16 KB) and zero build-machine path leaks
  4. libaegon_jni.so DT_NEEDED records bare 'libaegon.so' (no host paths or libc++_shared.so)
  5. Contains assets/dsp/libaegon_dsp_skel.so (ELF32 Hexagon/QDSP6, zero path leaks) and NOT under lib/
  6. Contains ZERO proprietary vendor SDK files (QNN, SNPE, LiteRT, bundled libcdsprpc,
     Hexagon SDK, Qualcomm libs/NOTICEs)
  7. AndroidManifest.xml enables android:extractNativeLibs="true" and declares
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

echo "=== Verifying APK contents, ELF architectures, 16 KB alignment & path hygiene: ${APK_PATH} ==="

python3 - "${APK_PATH}" <<'PY'
import re
import struct
import sys
import zipfile

apk_path = sys.argv[1]
errors: list[str] = []

BUILD_PATH_RE = re.compile(
    rb"(/(?:srv|home|Users|root|github/workspace)/[^\x00-\x1f\"'\s<>]{1,120}"
    rb"|(?<!/data/local)(?<!/var)/tmp/[^\x00-\x1f\"'\s<>]{1,120})"
)


def find_build_path_leaks(data: bytes) -> list[str]:
    hits = []
    seen = set()
    for m in BUILD_PATH_RE.finditer(data):
        s = m.group(1).decode("utf-8", errors="replace")
        if s not in seen:
            seen.add(s)
            hits.append(s)
            if len(hits) >= 5:
                break
    return hits


def parse_elf64_pt_loads(elf: bytes) -> list[int]:
    endian = "<" if elf[5] == 1 else ">"
    e_phoff = struct.unpack_from(endian + "Q", elf, 32)[0]
    e_phentsize, e_phnum = struct.unpack_from(endian + "HH", elf, 54)
    if e_phnum == 0 or e_phentsize < 56 or e_phoff + e_phnum * e_phentsize > len(elf):
        return []
    aligns = []
    for i in range(e_phnum):
        off = e_phoff + i * e_phentsize
        p_type = struct.unpack_from(endian + "I", elf, off)[0]
        if p_type == 1:  # PT_LOAD
            p_align = struct.unpack_from(endian + "Q", elf, off + 48)[0]
            aligns.append(p_align)
    return aligns


def parse_elf64_dt_needed(elf: bytes) -> list[str]:
    endian = "<" if elf[5] == 1 else ">"
    e_shoff = struct.unpack_from(endian + "Q", elf, 40)[0]
    e_shentsize, e_shnum = struct.unpack_from(endian + "HH", elf, 58)
    dyn_sec = None
    if e_shoff != 0 and e_shnum != 0 and e_shoff + e_shnum * e_shentsize <= len(elf):
        for idx in range(e_shnum):
            off = e_shoff + idx * e_shentsize
            sh_type = struct.unpack_from(endian + "I", elf, off + 4)[0]
            sh_offset, sh_size, sh_link = struct.unpack_from(endian + "QQI", elf, off + 24)
            if sh_type == 6:  # SHT_DYNAMIC
                dyn_sec = (sh_offset, sh_size, sh_link)
                break
    if not dyn_sec:
        return []
    dyn_off, dyn_sz, str_idx = dyn_sec
    str_hdr = e_shoff + str_idx * e_shentsize
    str_off, str_sz = struct.unpack_from(endian + "QQ", elf, str_hdr + 24)
    dynstr = elf[str_off:str_off + str_sz]
    needed = []
    for pos in range(dyn_off, dyn_off + dyn_sz - 15, 16):
        d_tag, d_val = struct.unpack_from(endian + "qQ", elf, pos)
        if d_tag == 0:
            break
        if d_tag == 1:  # DT_NEEDED
            end = dynstr.find(b"\x00", d_val)
            needed.append(dynstr[d_val:end].decode("utf-8", errors="replace"))
    return needed


with zipfile.ZipFile(apk_path, "r") as zf:
    names = zf.namelist()
    name_set = set(names)

    # 1. lib/ must contain ONLY arm64-v8a ELF64 AArch64 libraries (16 KB aligned, zero path leaks).
    lib_entries = [n for n in names if n.startswith("lib/") and not n.endswith("/")]
    if not lib_entries:
        errors.append("No native libraries found under lib/")

    for n in lib_entries:
        parts = n.split("/")
        if len(parts) != 3 or parts[1] != "arm64-v8a":
            errors.append(f"Forbidden non-arm64-v8a native entry under lib/ (aegon-bench is arm64-v8a only): {n}")
            continue
        if n.endswith("libaegon_dsp_skel.so"):
            errors.append(f"Forbidden placement of Hexagon ELF32 skeleton in jniLibs: {n}")
            continue
        if n.endswith("libc++_shared.so"):
            errors.append(f"Unexpected libc++_shared.so under lib/: {n}")
        if not n.endswith(".so"):
            continue

        elf = zf.read(n)
        if len(elf) < 64 or elf[:4] != b"\x7fELF":
            errors.append(f"{n}: not a valid ELF64 binary")
            continue
        ei_class, ei_data = elf[4], elf[5]
        endian = "<" if ei_data == 1 else ">"
        e_machine = struct.unpack_from(endian + "H", elf, 18)[0]
        if ei_class != 2 or ei_data != 1 or e_machine != 183:
            errors.append(
                f"{n}: expected ELF64 little-endian AArch64 (class=2, data=1, machine=183), "
                f"got class={ei_class}, data={ei_data}, machine={e_machine}"
            )
            continue

        aligns = parse_elf64_pt_loads(elf)
        if not aligns:
            errors.append(f"{n}: no PT_LOAD segments found")
        else:
            for seg_idx, align in enumerate(aligns):
                if align < 16384:
                    errors.append(
                        f"{n}: PT_LOAD segment {seg_idx} has alignment {align} ({hex(align)}), expected >= 16384 (0x4000)"
                    )

        leaks = find_build_path_leaks(elf)
        if leaks:
            errors.append(f"{n}: contains build-machine path leak(s): {leaks}")

    # 2. Required binaries exist with expected architectures.
    required = [
        ("lib/arm64-v8a/libaegon.so", 2, 183, "ELF64 AArch64"),
        ("lib/arm64-v8a/libaegon_jni.so", 2, 183, "ELF64 AArch64"),
        ("assets/dsp/libaegon_dsp_skel.so", 1, 164, "ELF32 Hexagon/QDSP6"),
    ]

    for entry, exp_class, exp_machine, desc in required:
        if entry not in name_set:
            errors.append(f"Missing required entry: {entry}")
            continue
        raw = zf.read(entry)
        if len(raw) < 20 or raw[:4] != b"\x7fELF":
            errors.append(f"{entry}: not a valid ELF binary")
            continue
        ei_class = raw[4]
        ei_data = raw[5]
        endian = "<" if ei_data == 1 else ">"
        e_machine = struct.unpack_from(endian + "H", raw, 18)[0]
        if ei_class != exp_class or ei_data != 1 or e_machine != exp_machine:
            errors.append(
                f"{entry}: expected {desc} (class={exp_class}, data=1, machine={exp_machine}), "
                f"got class={ei_class}, data={ei_data}, machine={e_machine}"
            )
        else:
            info = zf.getinfo(entry)
            print(f"  OK: {entry} ({desc}, {info.file_size} bytes)")
        if entry == "assets/dsp/libaegon_dsp_skel.so":
            dsp_leaks = find_build_path_leaks(raw)
            if dsp_leaks:
                errors.append(f"{entry}: contains build-machine path leak(s): {dsp_leaks}")

    # 3. Verify libaegon_jni.so DT_NEEDED entries contain bare sonames (no build-host '/' paths).
    if "lib/arm64-v8a/libaegon_jni.so" in name_set:
        needed = parse_elf64_dt_needed(zf.read("lib/arm64-v8a/libaegon_jni.so"))
        for dep in needed:
            if "/" in dep:
                errors.append(f"libaegon_jni.so DT_NEEDED contains absolute/host path: {dep}")
            if dep == "libc++_shared.so":
                errors.append("libaegon_jni.so DT_NEEDED depends on libc++_shared.so (expected static libc++)")
        if "libaegon.so" not in needed:
            errors.append(f"libaegon_jni.so DT_NEEDED missing bare 'libaegon.so' (got {needed})")
        else:
            print(f"  OK: libaegon_jni.so DT_NEEDED = {needed}")

    # 4. Zero proprietary vendor SDK check.
    forbidden_patterns = [
        re.compile(r"(^|/)[^/]*qnn[^/]*$", re.IGNORECASE),
        re.compile(r"(^|/)[^/]*snpe[^/]*$", re.IGNORECASE),
        re.compile(r"(^|/)[^/]*litert[^/]*$", re.IGNORECASE),
        re.compile(r"(^|/)[^/]*qaic[^/]*$", re.IGNORECASE),
        re.compile(r"(^|/)[^/]*hmx[^/]*$", re.IGNORECASE),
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

print("  OK: arm64-v8a only, 16 KB PT_LOAD aligned, zero path leaks, zero proprietary vendor SDK entries.")
PY

echo "=== Verifying AndroidManifest.xml invariants ==="

if [[ -n "${AAPT2_BIN}" ]]; then
  MANIFEST_TREE="$("${AAPT2_BIN}" dump xmltree --file AndroidManifest.xml "${APK_PATH}")"
  python3 - "${MANIFEST_TREE}" <<'PY'
import re
import sys

tree = sys.argv[1]
errors = []

extract_match = re.search(
    r"A:\s+.*extractNativeLibs(?:\([^)]*\))?=(?:\(type 0x12\))?(0xffffffff|0x1|true)\b",
    tree,
    re.IGNORECASE,
)
if not extract_match:
    errors.append("AndroidManifest.xml missing android:extractNativeLibs=\"true\"")
else:
    print("  OK: android:extractNativeLibs=\"true\"")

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
