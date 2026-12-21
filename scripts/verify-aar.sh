#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
HEADER_PATH="${ROOT_DIR}/include/aegon.h"
SELF_TEST=0
AAR_PATH=""

usage() {
  cat <<EOF
Usage: $(basename "$0") [--self-test] [--header <aegon.h>] <path-to-aar>

Verifies an Aegon Android SDK AAR meets all packaging, ABI, manifest, ProGuard,
and zero-SDK invariants:
  1. Zero proprietary vendor SDK traces (QNN, SNPE, Hexagon SDK, LiteRT, qaic, HMX, Qualcomm)
  2. No libcdsprpc.so (or other *dsprpc.so) bundled anywhere
  3. jni/ contains ONLY arm64-v8a and ZERO ELF32 binaries
  4. assets/dsp/libaegon_dsp_skel.so present and ELF32 Hexagon (e_machine=164)
  5. jni/arm64-v8a/libaegon.so and libaegon_jni.so present and ELF64 AArch64 (e_machine=183),
     with bare DT_NEEDED libaegon.so and no libc++_shared.so
  6. AndroidManifest.xml declares <uses-native-library android:name="libcdsprpc.so" android:required="false" />
  7. proguard.txt (consumer rules) present and keeps dev.aegoninfer.aegon.AegonNative
  8. libaegon.so exports every function declared in include/aegon.h and only aegon_*
     (plus unavoidable JNI_/standard runtime) dynamic symbols

Options:
  --self-test         Verify <path-to-aar>, then build tampered copies in a temp dir
                      and assert that each violation is rejected.
  --header <path>     Path to aegon.h (default: <repo>/include/aegon.h)
  -h, --help          Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --self-test)
      SELF_TEST=1
      shift
      ;;
    --header)
      HEADER_PATH="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    -*)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 1
      ;;
    *)
      if [[ -n "${AAR_PATH}" ]]; then
        echo "ERROR: Unexpected extra argument: $1" >&2
        usage >&2
        exit 1
      fi
      AAR_PATH="$1"
      shift
      ;;
  esac
done

if [[ -z "${AAR_PATH}" ]]; then
  echo "ERROR: Missing <path-to-aar>" >&2
  usage >&2
  exit 1
fi

if [[ ! -f "${AAR_PATH}" ]]; then
  echo "ERROR: AAR not found: ${AAR_PATH}" >&2
  exit 1
fi

if [[ ! -f "${HEADER_PATH}" ]]; then
  echo "ERROR: Header not found: ${HEADER_PATH}" >&2
  exit 1
fi

run_verify() {
  local target_aar="$1"
  python3 - "${target_aar}" "${HEADER_PATH}" <<'PY'
import re
import struct
import sys
import xml.etree.ElementTree as ET
import zipfile

aar_path = sys.argv[1]
header_path = sys.argv[2]
errors = []


def parse_elf_header(data: bytes):
    if len(data) < 20 or data[:4] != b"\x7fELF":
        return None
    ei_class = data[4]
    ei_data = data[5]
    endian = "<" if ei_data == 1 else ">"
    e_machine = struct.unpack(endian + "H", data[18:20])[0]
    return ei_class, ei_data, endian, e_machine


def parse_elf64_dynamic_needed(elf: bytes):
    e_shoff = struct.unpack("<Q", elf[40:48])[0]
    e_shentsize, e_shnum = struct.unpack("<HH", elf[58:62])
    dyn_sec = None
    for idx in range(e_shnum):
        off = e_shoff + idx * e_shentsize
        sh_type = struct.unpack("<I", elf[off + 4:off + 8])[0]
        sh_offset, sh_size, sh_link = struct.unpack("<QQI", elf[off + 24:off + 44])
        if sh_type == 6:  # SHT_DYNAMIC
            dyn_sec = (sh_offset, sh_size, sh_link)
            break
    if not dyn_sec:
        return []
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
            needed.append(dynstr[d_val:end].decode("utf-8", errors="replace"))
    return needed


def parse_elf64_exported_dynsyms(elf: bytes):
    e_shoff = struct.unpack("<Q", elf[40:48])[0]
    e_shentsize, e_shnum = struct.unpack("<HH", elf[58:62])
    dynsym_sec = None
    for idx in range(e_shnum):
        off = e_shoff + idx * e_shentsize
        sh_type = struct.unpack("<I", elf[off + 4:off + 8])[0]
        sh_offset, sh_size, sh_link = struct.unpack("<QQI", elf[off + 24:off + 44])
        sh_entsize = struct.unpack("<Q", elf[off + 56:off + 64])[0]
        if sh_type == 11:  # SHT_DYNSYM
            dynsym_sec = (sh_offset, sh_size, sh_link, sh_entsize or 24)
            break
    if not dynsym_sec:
        return set()
    sym_off, sym_sz, str_idx, entsize = dynsym_sec
    str_hdr = e_shoff + str_idx * e_shentsize
    str_off, str_sz = struct.unpack("<QQ", elf[str_hdr + 24:str_hdr + 40])
    dynstr = elf[str_off:str_off + str_sz]

    exported = set()
    for pos in range(sym_off, sym_off + sym_sz, entsize):
        st_name, st_info, _st_other, st_shndx, _st_value, _st_size = struct.unpack(
            "<IBBHQQ", elf[pos:pos + 24]
        )
        bind = st_info >> 4
        # Exported defined global (1) or weak (2) symbol (SHN_UNDEF == 0)
        if st_shndx != 0 and bind in (1, 2):
            end = dynstr.find(b"\x00", st_name)
            name = dynstr[st_name:end].decode("utf-8", errors="replace")
            if name:
                exported.add(name)
    return exported


def parse_header_aegon_functions(path: str):
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    # Strip C comments so comments mentioning function names do not match.
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL)
    text = re.sub(r"//.*", "", text)
    # Match C function prototypes declaring `aegon_*(` (excluding typedef function pointers).
    funcs = set()
    for line in text.split(";"):
        if "typedef" in line:
            continue
        m = re.search(r"\b(aegon_[a-zA-Z0-9_]+)\s*\(", line)
        if m:
            funcs.add(m.group(1))
    return funcs


print(f"=== Verifying AAR: {aar_path} ===")

with zipfile.ZipFile(aar_path, "r") as zf:
    names = zf.namelist()
    name_set = set(names)

    # 1 & 2. Zero vendor SDK traces & no libcdsprpc.so anywhere.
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
    vendor_hits = []
    for n in names:
        for pat in forbidden_patterns:
            if pat.search(n):
                vendor_hits.append((n, pat.pattern))
                break
    if vendor_hits:
        for hit, pat in vendor_hits:
            errors.append(f"Forbidden vendor SDK / RPC entry in AAR: {hit} (matched {pat})")
    else:
        print("  OK [1/8]: Zero vendor SDK traces and no bundled libcdsprpc.so")

    # 3. jni/ contains ONLY arm64-v8a and NO ELF32 binaries (and no libaegon_dsp_skel.so).
    jni_entries = [n for n in names if n.startswith("jni/") and not n.endswith("/")]
    jni_ok = True
    for n in jni_entries:
        parts = n.split("/")
        if len(parts) < 3 or parts[1] != "arm64-v8a":
            errors.append(f"Forbidden non-arm64-v8a entry under jni/: {n}")
            jni_ok = False
        if n.endswith("libaegon_dsp_skel.so"):
            errors.append(f"Forbidden Hexagon skeleton inside jni/: {n}")
            jni_ok = False
        if n.endswith("libc++_shared.so"):
            errors.append(f"Unexpected libc++_shared.so inside jni/ (expected static libc++): {n}")
            jni_ok = False
        hdr = parse_elf_header(zf.read(n)[:20])
        if hdr is not None and hdr[0] == 1:
            errors.append(f"Forbidden ELF32 binary under jni/: {n} (machine={hdr[3]})")
            jni_ok = False
    if jni_ok and jni_entries:
        print(f"  OK [2/8]: jni/ contains only arm64-v8a ELF64 libraries ({len(jni_entries)} files)")
    elif not jni_entries:
        errors.append("No native libraries found under jni/arm64-v8a/")

    # 4. assets/dsp/libaegon_dsp_skel.so present and ELF32 Hexagon (e_machine=164).
    skel_entry = "assets/dsp/libaegon_dsp_skel.so"
    if skel_entry not in name_set:
        errors.append(f"Missing required DSP skeleton: {skel_entry}")
    else:
        skel_hdr = parse_elf_header(zf.read(skel_entry)[:20])
        if skel_hdr is None or skel_hdr[0] != 1 or skel_hdr[3] != 164:
            errors.append(f"{skel_entry}: expected ELF32 Hexagon (class=1, machine=164), got {skel_hdr}")
        else:
            print(f"  OK [3/8]: {skel_entry} is ELF32 Hexagon (e_machine=164, {zf.getinfo(skel_entry).file_size} bytes)")

    # 5. jni/arm64-v8a/libaegon.so and libaegon_jni.so present and ELF64 AArch64 (e_machine=183).
    libs_ok = True
    for lib_entry in ("jni/arm64-v8a/libaegon.so", "jni/arm64-v8a/libaegon_jni.so"):
        if lib_entry not in name_set:
            errors.append(f"Missing required native library: {lib_entry}")
            libs_ok = False
            continue
        lib_bytes = zf.read(lib_entry)
        lib_hdr = parse_elf_header(lib_bytes[:20])
        if lib_hdr is None or lib_hdr[0] != 2 or lib_hdr[3] != 183:
            errors.append(f"{lib_entry}: expected ELF64 AArch64 (class=2, machine=183), got {lib_hdr}")
            libs_ok = False
    if libs_ok:
        jni_needed = parse_elf64_dynamic_needed(zf.read("jni/arm64-v8a/libaegon_jni.so"))
        for dep in jni_needed:
            if "/" in dep:
                errors.append(f"libaegon_jni.so DT_NEEDED contains host path: {dep}")
                libs_ok = False
            if dep == "libc++_shared.so":
                errors.append("libaegon_jni.so depends on libc++_shared.so (expected static libc++)")
                libs_ok = False
        if "libaegon.so" not in jni_needed:
            errors.append(f"libaegon_jni.so DT_NEEDED missing bare 'libaegon.so' (got {jni_needed})")
            libs_ok = False
    if libs_ok:
        print(f"  OK [4/8]: libaegon.so & libaegon_jni.so are ELF64 AArch64 (DT_NEEDED={jni_needed})")

    # 6. AndroidManifest.xml declares <uses-native-library android:name="libcdsprpc.so" android:required="false" />.
    if "AndroidManifest.xml" not in name_set:
        errors.append("Missing AndroidManifest.xml in AAR")
    else:
        try:
            root = ET.fromstring(zf.read("AndroidManifest.xml").decode("utf-8"))
            ns = "{http://schemas.android.com/apk/res/android}"
            found_valid = False
            for elem in root.iter("uses-native-library"):
                if elem.attrib.get(f"{ns}name") == "libcdsprpc.so":
                    req_val = elem.attrib.get(f"{ns}required", "").lower()
                    if req_val == "false":
                        found_valid = True
                        break
                    else:
                        errors.append(
                            f"AndroidManifest.xml uses-native-library libcdsprpc.so has android:required='{req_val}' (must be 'false')"
                        )
            if found_valid:
                print('  OK [5/8]: AndroidManifest.xml declares <uses-native-library android:name="libcdsprpc.so" android:required="false" />')
            else:
                errors.append(
                    'AndroidManifest.xml missing <uses-native-library android:name="libcdsprpc.so" android:required="false" />'
                )
        except Exception as exc:
            errors.append(f"Failed to parse AndroidManifest.xml: {exc}")

    # 7. proguard.txt present and keeps the JNI class.
    if "proguard.txt" not in name_set:
        errors.append("Missing proguard.txt (consumer rules) in AAR")
    else:
        pg_text = zf.read("proguard.txt").decode("utf-8", errors="replace")
        if "dev.aegoninfer.aegon.AegonNative" not in pg_text or "-keep" not in pg_text:
            errors.append("proguard.txt does not keep JNI class dev.aegoninfer.aegon.AegonNative")
        else:
            print("  OK [6/8]: proguard.txt present and keeps dev.aegoninfer.aegon.AegonNative")

    # 8. classes.jar present.
    if "classes.jar" not in name_set:
        errors.append("Missing classes.jar in AAR")
    else:
        print(f"  OK [7/8]: classes.jar present ({zf.getinfo('classes.jar').file_size} bytes)")

    # 9. libaegon.so exports every function in include/aegon.h and only allowed dynamic symbols.
    if "jni/arm64-v8a/libaegon.so" in name_set:
        expected_funcs = parse_header_aegon_functions(header_path)
        exported_syms = parse_elf64_exported_dynsyms(zf.read("jni/arm64-v8a/libaegon.so"))
        missing = sorted(expected_funcs - exported_syms)
        allowed_std = {"_init", "_fini", "__bss_start", "_edata", "_end"}
        unexpected = sorted(
            s for s in exported_syms
            if not (
                s.startswith("aegon_")
                or s.startswith("JNI_")
                or s.startswith("__cxa_")
                or s.startswith("_Unwind_")
                or s in allowed_std
            )
        )
        if not expected_funcs:
            errors.append(f"No aegon_* prototypes parsed from {header_path}")
        if missing:
            errors.append(f"libaegon.so missing exported C ABI symbols declared in aegon.h: {missing}")
        if unexpected:
            errors.append(f"libaegon.so exports unexpected non-aegon dynamic symbols: {unexpected}")
        if not missing and not unexpected and expected_funcs:
            print(f"  OK [8/8]: libaegon.so exports all {len(expected_funcs)} aegon_* C ABI symbols and zero unexpected symbols")

if errors:
    for err in errors:
        print(f"ERROR: {err}", file=sys.stderr)
    sys.exit(1)

print(f"=== AAR verification PASSED: {aar_path} ===")
PY
}

# Always verify the input AAR first.
run_verify "${AAR_PATH}"

if [[ "${SELF_TEST}" -eq 1 ]]; then
  echo ""
  echo "=== Running verify-aar.sh --self-test against tampered copies ==="
  TMP_DIR="$(mktemp -d)"
  trap 'rm -rf "${TMP_DIR}"' EXIT

  python3 - "${AAR_PATH}" "${TMP_DIR}" <<'PY'
import os
import sys
import zipfile

src = sys.argv[1]
out_dir = sys.argv[2]


def write_tampered(name, transform):
    dst = os.path.join(out_dir, f"{name}.aar")
    with zipfile.ZipFile(src, "r") as zin, zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED) as zout:
        entries = {info.filename: zin.read(info.filename) for info in zin.infolist()}
        transform(entries)
        for k, v in entries.items():
            zout.writestr(k, v)
    return dst


def t_skel_in_jni(entries):
    skel = entries.pop("assets/dsp/libaegon_dsp_skel.so")
    entries["jni/arm64-v8a/libaegon_dsp_skel.so"] = skel


def t_add_cdsprpc(entries):
    entries["jni/arm64-v8a/libcdsprpc.so"] = entries["jni/arm64-v8a/libaegon_jni.so"]


def t_add_vendor_qnn(entries):
    entries["jni/arm64-v8a/libQnnHtp.so"] = entries["jni/arm64-v8a/libaegon_jni.so"]


def t_extra_abi(entries):
    entries["jni/armeabi-v7a/libaegon.so"] = entries["jni/arm64-v8a/libaegon.so"]


def t_remove_manifest_cdsprpc(entries):
    entries["AndroidManifest.xml"] = (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<manifest xmlns:android="http://schemas.android.com/apk/res/android">\n'
        '  <application />\n'
        '</manifest>\n'
    ).encode("utf-8")


def t_manifest_required_true(entries):
    manifest = entries["AndroidManifest.xml"].decode("utf-8")
    entries["AndroidManifest.xml"] = manifest.replace('required="false"', 'required="true"').encode("utf-8")


def t_remove_proguard(entries):
    entries.pop("proguard.txt", None)


def t_wrong_skel_arch(entries):
    entries["assets/dsp/libaegon_dsp_skel.so"] = entries["jni/arm64-v8a/libaegon_jni.so"]


cases = [
    ("skel_moved_to_jni", t_skel_in_jni),
    ("libcdsprpc_added", t_add_cdsprpc),
    ("vendor_qnn_added", t_add_vendor_qnn),
    ("non_arm64_abi_added", t_extra_abi),
    ("manifest_cdsprpc_removed", t_remove_manifest_cdsprpc),
    ("manifest_required_true", t_manifest_required_true),
    ("proguard_removed", t_remove_proguard),
    ("skel_wrong_arch", t_wrong_skel_arch),
]

for case_name, fn in cases:
    write_tampered(case_name, fn)
PY

  for case_name in \
    skel_moved_to_jni \
    libcdsprpc_added \
    vendor_qnn_added \
    non_arm64_abi_added \
    manifest_cdsprpc_removed \
    manifest_required_true \
    proguard_removed \
    skel_wrong_arch
  do
    TAMPERED="${TMP_DIR}/${case_name}.aar"
    if run_verify "${TAMPERED}" >/dev/null 2>&1; then
      echo "SELF-TEST FAILED: tampered AAR '${case_name}' was NOT rejected!" >&2
      exit 1
    else
      echo "  PASS (rejected as expected): ${case_name}"
    fi
  done

  echo "=== verify-aar.sh --self-test PASSED (8/8 tampered cases rejected) ==="
fi
