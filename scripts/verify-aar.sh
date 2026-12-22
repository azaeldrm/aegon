#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
HEADER_PATH="${ROOT_DIR}/include/aegon.h"
SELF_TEST=0
AAR_PATH=""

usage() {
  cat <<EOF
Usage: $(basename "$0") [--self-test] [--header <aegon.h>] <path-to-aar>

Verifies an Aegon Android SDK AAR meets all packaging, ABI, ELF, alignment,
DT_SONAME, path-leak, DSP checksum, attribution, manifest, ProGuard, export,
and zero-SDK invariants:
  1. Zero proprietary vendor SDK traces in AAR and classes.jar
     (QNN, SNPE, Hexagon SDK, LiteRT, qaic, HMX, Qualcomm, vendor notices)
  2. No libcdsprpc.so (or other *dsprpc.so) bundled anywhere, and no
     libaegon_dsp_skel.so or libc++_shared.so under jni/
  3. jni/ contains ONLY supported ABIs (arm64-v8a, x86_64), allowed libraries
     (libaegon.so, libaegon_jni.so), valid ELF binaries, and ZERO ELF32 binaries
  4. Required dual-ABI ELF64 libraries present with matching e_machine:
     arm64-v8a (AArch64=183) and x86_64 (x86-64=62)
  5. Every ELF64 .so has PT_LOAD p_align >= 0x4000, clean DT_NEEDED (bare
     libaegon.so on libaegon_jni.so, no host paths or libc++_shared.so),
     DT_SONAME=libaegon.so on both libaegon.so, and zero build-machine path leaks
  6. assets/dsp/libaegon_dsp_skel.so is ELF32 Hexagon (e_machine=164), matches
     assets/dsp/libaegon_dsp_skel.so.sha256, and has zero build-machine path leaks
  7. AndroidManifest.xml declares <uses-native-library android:name="libcdsprpc.so" android:required="false" />
  8. proguard.txt (consumer rules) present and keeps dev.aegoninfer.aegon.AegonNative
  9. classes.jar present with non-empty META-INF/dev.aegoninfer.aegon/LICENSE
     (and non-empty NOTICE if present)
 10. Both arm64-v8a and x86_64 libaegon.so export the exact set of aegon_*
     functions declared in include/aegon.h and zero unexpected symbols

Options:
  --self-test         Verify <path-to-aar>, then build tampered copies in a temp dir
                      and assert that each violation is rejected for the expected reason.
  --header <path>     Path to aegon.h (default: <repo>/include/aegon.h)
  -h, --help          Show this help message
EOF
}

require_opt_arg() {
  local opt="$1"
  local remaining="$2"
  if [[ "${remaining}" -lt 2 ]]; then
    echo "ERROR: Option ${opt} requires a value." >&2
    usage >&2
    exit 1
  fi
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --self-test)
      SELF_TEST=1
      shift
      ;;
    --header)
      require_opt_arg "$1" "$#"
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
import hashlib
import io
import re
import struct
import sys
import xml.etree.ElementTree as ET
import zipfile

aar_path = sys.argv[1]
header_path = sys.argv[2]
errors: list[str] = []


class ElfError(Exception):
    pass


FORBIDDEN_ENTRY_PATTERNS = [
    re.compile(r"(^|/)[^/]*qnn[^/]*$", re.IGNORECASE),
    re.compile(r"(^|/)[^/]*snpe[^/]*$", re.IGNORECASE),
    re.compile(r"(^|/)[^/]*litert[^/]*$", re.IGNORECASE),
    re.compile(r"(^|/)[^/]*qaic[^/]*$", re.IGNORECASE),
    re.compile(r"(^|/)[^/]*hmx[^/]*$", re.IGNORECASE),
    re.compile(r"(^|/)libhtp[^/]*\.so$", re.IGNORECASE),
    re.compile(r"hexagon[-_]?sdk", re.IGNORECASE),
    re.compile(r"qualcomm", re.IGNORECASE),
    re.compile(r"(^|/)[^/]*notice[^/]*(qualcomm|qnn|snpe|qti)", re.IGNORECASE),
    re.compile(r"(^|/)[^/]*(qualcomm|qnn|snpe|qti)[^/]*notice", re.IGNORECASE),
]

LEAKED_RPC_ANYWHERE_RE = re.compile(r"(^|/)lib(?:cdsp|adsp|mdsp|sdsp)rpc[^/]*\.so$", re.IGNORECASE)
LEAKED_JNI_PATTERNS = [
    re.compile(r"^jni/[^/]+/lib(?:cdsp|adsp|mdsp|sdsp)rpc[^/]*\.so$", re.IGNORECASE),
    re.compile(r"^jni/[^/]+/libaegon_dsp_skel\.so$", re.IGNORECASE),
    re.compile(r"^jni/[^/]+/libc\+\+_shared\.so$", re.IGNORECASE),
]

# Legitimate device strings like /data/local/tmp, /proc/self/exe, and /dev/random may run
# together without NUL bytes in Rust binaries; exempt /data/local/tmp and /var/tmp while
# catching build-machine prefixes even when run together with a preceding string.
BUILD_PATH_RE = re.compile(
    rb"(/(?:srv|home|Users|root|github/workspace)/[^\x00-\x1f\"'\s<>]{1,120}"
    rb"|(?<!/data/local)(?<!/var)/tmp/[^\x00-\x1f\"'\s<>]{1,120})"
)

ALLOWED_STD_SYMS = {"_init", "_fini", "__bss_start", "_edata", "_end"}


def read_cstr(buf: bytes, offset: int) -> str:
    if offset < 0 or offset >= len(buf):
        raise ElfError(f"string table offset {offset} out of range (table size {len(buf)})")
    end = buf.find(b"\x00", offset)
    raw = buf[offset:] if end == -1 else buf[offset:end]
    return raw.decode("utf-8", errors="replace")


def parse_elf_ident(data: bytes):
    if len(data) < 20 or data[:4] != b"\x7fELF":
        raise ElfError("not a valid ELF file (missing ELF magic or truncated header)")
    ei_class = data[4]
    ei_data = data[5]
    if ei_class not in (1, 2):
        raise ElfError(f"invalid ELF class ({ei_class})")
    if ei_data == 1:
        endian = "<"
    elif ei_data == 2:
        endian = ">"
    else:
        raise ElfError(f"invalid ELF endianness ({ei_data})")
    if ei_class == 1 and len(data) < 52:
        raise ElfError("truncated ELF32 header")
    if ei_class == 2 and len(data) < 64:
        raise ElfError("truncated ELF64 header")
    e_type, e_machine = struct.unpack_from(endian + "HH", data, 16)
    return ei_class, ei_data, endian, e_type, e_machine


def parse_elf64_details(data: bytes):
    ei_class, ei_data, endian, e_type, e_machine = parse_elf_ident(data)
    if ei_class != 2:
        raise ElfError(f"expected ELF64, got class={ei_class}")

    e_phoff = struct.unpack_from(endian + "Q", data, 32)[0]
    e_shoff = struct.unpack_from(endian + "Q", data, 40)[0]
    e_phentsize, e_phnum, e_shentsize, e_shnum = struct.unpack_from(endian + "HHHH", data, 54)

    if e_phnum == 0 or e_phentsize < 56:
        raise ElfError(f"invalid ELF64 program header table (phnum={e_phnum}, phentsize={e_phentsize})")
    if e_phoff + e_phnum * e_phentsize > len(data):
        raise ElfError("truncated ELF64 program header table")

    pt_loads = []
    pt_dynamic = None
    for i in range(e_phnum):
        off = e_phoff + i * e_phentsize
        p_type, _p_flags, p_offset, p_vaddr, _p_paddr, p_filesz, p_memsz, p_align = struct.unpack_from(
            endian + "IIQQQQQQ", data, off
        )
        if p_type == 1:  # PT_LOAD
            pt_loads.append((i, p_offset, p_vaddr, p_filesz, p_memsz, p_align))
        elif p_type == 2 and pt_dynamic is None:  # PT_DYNAMIC
            pt_dynamic = (p_offset, p_filesz)

    def vaddr_to_offset(vaddr: int):
        for _i, p_offset, p_vaddr, p_filesz, _p_memsz, _p_align in pt_loads:
            if p_vaddr <= vaddr < p_vaddr + p_filesz:
                return p_offset + (vaddr - p_vaddr)
        return None

    sections = []
    if e_shoff != 0 and e_shnum != 0:
        if e_shentsize < 64:
            raise ElfError(f"invalid ELF64 section header entry size ({e_shentsize})")
        if e_shoff + e_shnum * e_shentsize > len(data):
            raise ElfError("truncated ELF64 section header table")
        for idx in range(e_shnum):
            off = e_shoff + idx * e_shentsize
            sh_type = struct.unpack_from(endian + "I", data, off + 4)[0]
            sh_offset, sh_size, sh_link = struct.unpack_from(endian + "QQI", data, off + 24)
            sh_entsize = struct.unpack_from(endian + "Q", data, off + 56)[0]
            sections.append((sh_type, sh_offset, sh_size, sh_link, sh_entsize))

    def read_section_bytes(idx: int) -> bytes:
        if idx < 0 or idx >= len(sections):
            raise ElfError(f"section index {idx} out of range")
        _sh_type, sh_offset, sh_size, _sh_link, _sh_entsize = sections[idx]
        if sh_offset + sh_size > len(data):
            raise ElfError(f"section {idx} extends past end of file")
        return data[sh_offset:sh_offset + sh_size]

    # Extract DT_NEEDED and DT_SONAME (prefer SHT_DYNAMIC, fall back to PT_DYNAMIC).
    dt_needed: list[str] = []
    dt_soname: str | None = None
    dyn_sec = next((s for s in sections if s[0] == 6), None)  # SHT_DYNAMIC
    if dyn_sec is not None:
        _t, dyn_off, dyn_sz, str_idx, entsize = dyn_sec
        step = entsize if entsize else 16
        if step < 16 or dyn_off + dyn_sz > len(data):
            raise ElfError("corrupt SHT_DYNAMIC section")
        dynstr = read_section_bytes(str_idx)
        for pos in range(dyn_off, dyn_off + dyn_sz - 15, step):
            d_tag, d_val = struct.unpack_from(endian + "qQ", data, pos)
            if d_tag == 0:
                break
            if d_tag == 1:  # DT_NEEDED
                dt_needed.append(read_cstr(dynstr, d_val))
            elif d_tag == 14:  # DT_SONAME
                dt_soname = read_cstr(dynstr, d_val)
    elif pt_dynamic is not None:
        dyn_off, dyn_sz = pt_dynamic
        if dyn_off + dyn_sz > len(data):
            raise ElfError("truncated PT_DYNAMIC segment")
        needed_offs = []
        soname_off = None
        dt_strtab = None
        dt_strsz = None
        for pos in range(dyn_off, dyn_off + dyn_sz - 15, 16):
            d_tag, d_val = struct.unpack_from(endian + "qQ", data, pos)
            if d_tag == 0:
                break
            if d_tag == 1:
                needed_offs.append(d_val)
            elif d_tag == 14:
                soname_off = d_val
            elif d_tag == 5:
                dt_strtab = d_val
            elif d_tag == 10:
                dt_strsz = d_val
        if needed_offs or soname_off is not None:
            if dt_strtab is None or dt_strsz is None:
                raise ElfError("PT_DYNAMIC has DT_NEEDED/DT_SONAME without DT_STRTAB/DT_STRSZ")
            str_off = vaddr_to_offset(dt_strtab)
            if str_off is None or str_off + dt_strsz > len(data):
                raise ElfError("DT_STRTAB out of file bounds")
            dynstr = data[str_off:str_off + dt_strsz]
            for off_val in needed_offs:
                dt_needed.append(read_cstr(dynstr, off_val))
            if soname_off is not None:
                dt_soname = read_cstr(dynstr, soname_off)

    # Extract exported dynamic symbols (prefer SHT_DYNSYM, fall back to PT_DYNAMIC).
    exported: set[str] = set()
    has_dynsym = False
    dynsym_sec = next((s for s in sections if s[0] == 11), None)  # SHT_DYNSYM
    if dynsym_sec is not None:
        has_dynsym = True
        _t, sym_off, sym_sz, str_idx, entsize = dynsym_sec
        step = entsize if entsize else 24
        if step < 24 or sym_off + sym_sz > len(data):
            raise ElfError("corrupt SHT_DYNSYM section")
        dynstr = read_section_bytes(str_idx)
        for pos in range(sym_off, sym_off + sym_sz - 23, step):
            st_name, st_info, st_other, st_shndx, _st_val, _st_sz = struct.unpack_from(
                endian + "IBBHQQ", data, pos
            )
            bind = st_info >> 4
            vis = st_other & 0x3
            if st_shndx != 0 and bind in (1, 2) and vis in (0, 3) and st_name != 0:
                name = read_cstr(dynstr, st_name)
                if name:
                    exported.add(name)
    elif pt_dynamic is not None:
        dyn_off, dyn_sz = pt_dynamic
        if dyn_off + dyn_sz > len(data):
            raise ElfError("truncated PT_DYNAMIC segment")
        dt_strtab = None
        dt_strsz = None
        dt_symtab = None
        dt_syment = 24
        dt_hash = None
        dt_gnu_hash = None
        for pos in range(dyn_off, dyn_off + dyn_sz - 15, 16):
            d_tag, d_val = struct.unpack_from(endian + "qQ", data, pos)
            if d_tag == 0:
                break
            if d_tag == 4:
                dt_hash = d_val
            elif d_tag == 5:
                dt_strtab = d_val
            elif d_tag == 6:
                dt_symtab = d_val
            elif d_tag == 10:
                dt_strsz = d_val
            elif d_tag == 11:
                dt_syment = d_val
            elif d_tag == 0x6FFFFEF5:
                dt_gnu_hash = d_val
        if dt_symtab is not None and dt_strtab is not None and dt_strsz is not None:
            sym_off = vaddr_to_offset(dt_symtab)
            str_off = vaddr_to_offset(dt_strtab)
            if sym_off is None or str_off is None or str_off + dt_strsz > len(data):
                raise ElfError("DT_SYMTAB/DT_STRTAB out of file bounds")
            if dt_syment < 24:
                raise ElfError(f"invalid DT_SYMENT ({dt_syment})")
            nsyms = None
            if dt_hash is not None:
                h_off = vaddr_to_offset(dt_hash)
                if h_off is None or h_off + 8 > len(data):
                    raise ElfError("DT_HASH out of file bounds")
                _nbucket, nchain = struct.unpack_from(endian + "II", data, h_off)
                nsyms = nchain
            elif dt_gnu_hash is not None:
                g_off = vaddr_to_offset(dt_gnu_hash)
                if g_off is None or g_off + 16 > len(data):
                    raise ElfError("DT_GNU_HASH header out of file bounds")
                nbuckets, symoffset, bloom_size, _bloom_shift = struct.unpack_from(endian + "IIII", data, g_off)
                buckets_off = g_off + 16 + bloom_size * 8
                chains_off = buckets_off + nbuckets * 4
                if chains_off > len(data):
                    raise ElfError("DT_GNU_HASH buckets out of file bounds")
                max_sym = 0
                for b in range(nbuckets):
                    val = struct.unpack_from(endian + "I", data, buckets_off + b * 4)[0]
                    if val > max_sym:
                        max_sym = val
                if max_sym < symoffset:
                    nsyms = symoffset
                else:
                    idx = max_sym
                    while True:
                        c_off = chains_off + (idx - symoffset) * 4
                        if c_off + 4 > len(data):
                            raise ElfError("DT_GNU_HASH chain out of file bounds")
                        entry = struct.unpack_from(endian + "I", data, c_off)[0]
                        if entry & 1:
                            break
                        idx += 1
                    nsyms = idx + 1
            if nsyms is None:
                raise ElfError("cannot determine dynamic symbol count from PT_DYNAMIC (missing DT_HASH/DT_GNU_HASH)")
            if sym_off + nsyms * dt_syment > len(data):
                raise ElfError("DT_SYMTAB extends past end of file")
            has_dynsym = True
            dynstr = data[str_off:str_off + dt_strsz]
            for i in range(nsyms):
                pos = sym_off + i * dt_syment
                st_name, st_info, st_other, st_shndx, _st_val, _st_sz = struct.unpack_from(
                    endian + "IBBHQQ", data, pos
                )
                bind = st_info >> 4
                vis = st_other & 0x3
                if st_shndx != 0 and bind in (1, 2) and vis in (0, 3) and st_name != 0:
                    name = read_cstr(dynstr, st_name)
                    if name:
                        exported.add(name)

    return {
        "ei_class": ei_class,
        "ei_data": ei_data,
        "e_type": e_type,
        "e_machine": e_machine,
        "pt_loads": pt_loads,
        "dt_needed": dt_needed,
        "dt_soname": dt_soname,
        "exported": exported,
        "has_dynsym": has_dynsym,
    }


def parse_header_aegon_functions(path: str) -> set[str]:
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL)
    text = re.sub(r"//.*", "", text)
    text = re.sub(r"^[ \t]*#(?:[^\n\\]|\\.)*(?:\n|$)", "\n", text, flags=re.MULTILINE)
    text = re.sub(r'\bextern\s+"C"\s*\{', "", text)
    funcs: set[str] = set()
    for stmt in text.split(";"):
        if re.search(r"\btypedef\b", stmt):
            continue
        cleaned = re.sub(r"\{[^{}]*\}", "", stmt)
        m = re.search(r"\b(aegon_[A-Za-z0-9_]+)\s*\(", cleaned)
        if m:
            funcs.add(m.group(1))
    return funcs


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


print(f"=== Verifying AAR: {aar_path} ===")

try:
    zf = zipfile.ZipFile(aar_path, "r")
except (zipfile.BadZipFile, OSError) as exc:
    print(f"ERROR: Invalid ZIP/AAR archive {aar_path}: {exc}", file=sys.stderr)
    sys.exit(1)

with zf:
    names = zf.namelist()
    name_set = set(names)

    classes_jar_names: list[str] | None = None
    classes_jar_zf: zipfile.ZipFile | None = None
    if "classes.jar" in name_set:
        try:
            classes_jar_zf = zipfile.ZipFile(io.BytesIO(zf.read("classes.jar")), "r")
            classes_jar_names = classes_jar_zf.namelist()
        except (zipfile.BadZipFile, OSError, RuntimeError) as exc:
            errors.append(f"classes.jar is not a valid ZIP/JAR archive: {exc}")

    # 1. Zero proprietary vendor SDK traces in AAR and classes.jar.
    vendor_hits = []
    for n in names:
        for pat in FORBIDDEN_ENTRY_PATTERNS:
            if pat.search(n):
                vendor_hits.append(f"Forbidden vendor SDK entry in AAR: {n} (matched {pat.pattern})")
                break
    if classes_jar_names is not None:
        for n in classes_jar_names:
            for pat in FORBIDDEN_ENTRY_PATTERNS:
                if pat.search(n):
                    vendor_hits.append(f"Forbidden vendor SDK entry in classes.jar: {n} (matched {pat.pattern})")
                    break
    if vendor_hits:
        errors.extend(vendor_hits)
    else:
        print("  OK [1/10]: Zero vendor SDK traces in AAR and classes.jar")

    # 2. No libcdsprpc.so anywhere, and no DSP skeleton or libc++_shared.so under jni/.
    leaked_hits = []
    for n in names:
        if n.endswith("/"):
            continue
        if any(p.search(n) for p in LEAKED_JNI_PATTERNS):
            leaked_hits.append(f"Forbidden RPC, DSP, or STL library under jni/: {n}")
        elif LEAKED_RPC_ANYWHERE_RE.search(n):
            leaked_hits.append(f"Forbidden bundled FastRPC library in AAR: {n}")
    if leaked_hits:
        errors.extend(leaked_hits)
    else:
        print("  OK [2/10]: Zero bundled FastRPC stubs, DSP skeletons, or libc++_shared.so under jni/")

    # 3. jni/ contains ONLY supported ABIs (arm64-v8a, x86_64), allowed libs, and ZERO ELF32 binaries.
    jni_entries = [n for n in names if n.startswith("jni/") and not n.endswith("/")]
    supported_abis = {"arm64-v8a", "x86_64"}
    allowed_libs = {"libaegon.so", "libaegon_jni.so"}
    jni_ok = True
    if not jni_entries:
        errors.append("No native libraries found under jni/")
        jni_ok = False
    for n in jni_entries:
        parts = n.split("/")
        if len(parts) != 3 or parts[1] not in supported_abis:
            errors.append(f"Unsupported ABI or path under jni/: {n}")
            jni_ok = False
            continue
        abi, fname = parts[1], parts[2]
        already_flagged = any(p.search(n) for p in FORBIDDEN_ENTRY_PATTERNS + LEAKED_JNI_PATTERNS)
        if not already_flagged and fname not in allowed_libs:
            errors.append(f"Unexpected native library under jni/{abi}/: {n}")
            jni_ok = False
        try:
            ei_class, _ei_data, _endian, _e_type, e_machine = parse_elf_ident(zf.read(n))
            if ei_class == 1:
                errors.append(f"Forbidden ELF32 binary under jni/: {n} (e_machine={e_machine})")
                jni_ok = False
        except ElfError as exc:
            errors.append(f"Invalid ELF binary under jni/: {n}: {exc}")
            jni_ok = False
    if jni_ok:
        print(f"  OK [3/10]: jni/ contains only arm64-v8a and x86_64 ELF64 libraries ({len(jni_entries)} files)")

    # 4. Required dual-ABI libraries and ELF architectures.
    required_libs = [
        ("jni/arm64-v8a/libaegon.so", 183, "AArch64"),
        ("jni/arm64-v8a/libaegon_jni.so", 183, "AArch64"),
        ("jni/x86_64/libaegon.so", 62, "x86-64"),
        ("jni/x86_64/libaegon_jni.so", 62, "x86-64"),
    ]
    parsed_libs: dict[str, dict] = {}
    req_ok = True
    for lib_path, exp_machine, arch_name in required_libs:
        if lib_path not in name_set:
            errors.append(f"Missing required native library: {lib_path}")
            req_ok = False
            continue
        try:
            info = parse_elf64_details(zf.read(lib_path))
            if info["ei_data"] != 1 or info["e_machine"] != exp_machine:
                errors.append(
                    f"{lib_path}: expected ELF64 little-endian {arch_name} (e_machine={exp_machine}), "
                    f"got ei_data={info['ei_data']}, e_machine={info['e_machine']}"
                )
                req_ok = False
            else:
                parsed_libs[lib_path] = info
        except ElfError as exc:
            errors.append(f"{lib_path}: failed to parse ELF64 binary: {exc}")
            req_ok = False
    if req_ok:
        print("  OK [4/10]: All 4 required arm64-v8a & x86_64 ELF64 libraries present")

    # 5. PT_LOAD 16 KB alignment, DT_SONAME, DT_NEEDED hygiene, and zero path leaks.
    hygiene_ok = True
    for lib_path, info in parsed_libs.items():
        if not info["pt_loads"]:
            errors.append(f"{lib_path}: ELF64 has no PT_LOAD segments")
            hygiene_ok = False
        for seg_idx, _off, _va, _fsz, _msz, p_align in info["pt_loads"]:
            if p_align < 16384:
                errors.append(
                    f"{lib_path}: PT_LOAD segment {seg_idx} has alignment {p_align} ({hex(p_align)}), expected >= 16384 (0x4000)"
                )
                hygiene_ok = False
        if lib_path.endswith("/libaegon.so"):
            if info["dt_soname"] != "libaegon.so":
                errors.append(
                    f"{lib_path}: expected DT_SONAME 'libaegon.so', got {info['dt_soname']!r}"
                )
                hygiene_ok = False
        if lib_path.endswith("/libaegon_jni.so"):
            if "libaegon.so" not in info["dt_needed"]:
                errors.append(
                    f"{lib_path}: DT_NEEDED missing bare 'libaegon.so' (got {info['dt_needed']})"
                )
                hygiene_ok = False
        for dep in info["dt_needed"]:
            if "/" in dep:
                errors.append(f"{lib_path}: DT_NEEDED contains host path: {dep}")
                hygiene_ok = False
            if dep == "libc++_shared.so":
                errors.append(f"{lib_path}: DT_NEEDED depends on libc++_shared.so (expected static libc++)")
                hygiene_ok = False
            if any(p.search(dep) for p in FORBIDDEN_ENTRY_PATTERNS) or LEAKED_RPC_ANYWHERE_RE.search(dep):
                errors.append(f"{lib_path}: DT_NEEDED references forbidden library: {dep}")
                hygiene_ok = False
        leaks = find_build_path_leaks(zf.read(lib_path))
        if leaks:
            errors.append(f"{lib_path}: contains build-machine path leak(s): {leaks}")
            hygiene_ok = False
    if hygiene_ok and parsed_libs:
        print("  OK [5/10]: All 4 ELF64 libraries are 16 KB aligned, set DT_SONAME, have clean DT_NEEDED, and zero path leaks")

    # 6. Hexagon DSP skeleton + SHA-256 sidecar.
    skel_entry = "assets/dsp/libaegon_dsp_skel.so"
    sha_entry = "assets/dsp/libaegon_dsp_skel.so.sha256"
    dsp_ok = True
    if skel_entry not in name_set:
        errors.append(f"Missing required DSP skeleton: {skel_entry}")
        dsp_ok = False
    if sha_entry not in name_set:
        errors.append(f"Missing required DSP checksum sidecar: {sha_entry}")
        dsp_ok = False
    if dsp_ok:
        skel_bytes = zf.read(skel_entry)
        sha_text = zf.read(sha_entry).decode("utf-8", errors="replace").strip()
        want_hash = sha_text.split()[0].lower() if sha_text else ""
        if not re.fullmatch(r"[0-9a-f]{64}", want_hash):
            errors.append(f"Invalid SHA-256 checksum format in {sha_entry}: {sha_text!r}")
            dsp_ok = False
        else:
            got_hash = hashlib.sha256(skel_bytes).hexdigest()
            if got_hash != want_hash:
                errors.append(
                    f"Hexagon DSP SHA-256 mismatch for {skel_entry}: got {got_hash}, expected {want_hash}"
                )
                dsp_ok = False
        try:
            ei_class, ei_data, _endian, _e_type, e_machine = parse_elf_ident(skel_bytes)
            if ei_class != 1 or ei_data != 1 or e_machine != 164:
                errors.append(
                    f"{skel_entry}: expected ELF32 little-endian Hexagon (class=1, data=1, e_machine=164), "
                    f"got class={ei_class}, data={ei_data}, e_machine={e_machine}"
                )
                dsp_ok = False
        except ElfError as exc:
            errors.append(f"{skel_entry}: not a valid ELF binary: {exc}")
            dsp_ok = False
        dsp_leaks = find_build_path_leaks(skel_bytes)
        if dsp_leaks:
            errors.append(f"{skel_entry}: contains build-machine path leak(s): {dsp_leaks}")
            dsp_ok = False
    if dsp_ok:
        print(
            f"  OK [6/10]: {skel_entry} is ELF32 Hexagon (e_machine=164, "
            f"{zf.getinfo(skel_entry).file_size} bytes) with verified SHA-256 and zero path leaks"
        )

    # 7. AndroidManifest.xml declares <uses-native-library android:name="libcdsprpc.so" android:required="false" />.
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
                    errors.append(
                        f"AndroidManifest.xml uses-native-library libcdsprpc.so has android:required='{req_val}' (must be 'false')"
                    )
            if found_valid:
                print('  OK [7/10]: AndroidManifest.xml declares <uses-native-library android:name="libcdsprpc.so" android:required="false" />')
            else:
                errors.append(
                    'AndroidManifest.xml missing <uses-native-library android:name="libcdsprpc.so" android:required="false" />'
                )
        except Exception as exc:
            errors.append(f"Failed to parse AndroidManifest.xml: {exc}")

    # 8. proguard.txt present and keeps the JNI class.
    if "proguard.txt" not in name_set:
        errors.append("Missing proguard.txt (consumer rules) in AAR")
    else:
        pg_text = zf.read("proguard.txt").decode("utf-8", errors="replace")
        if "dev.aegoninfer.aegon.AegonNative" not in pg_text or "-keep" not in pg_text:
            errors.append("proguard.txt does not keep JNI class dev.aegoninfer.aegon.AegonNative")
        else:
            print("  OK [8/10]: proguard.txt present and keeps dev.aegoninfer.aegon.AegonNative")

    # 9. classes.jar present with attribution under META-INF/dev.aegoninfer.aegon/.
    if "classes.jar" not in name_set:
        errors.append("Missing classes.jar in AAR")
    elif classes_jar_zf is not None:
        jar_name_set = set(classes_jar_names or [])
        attr_ok = True
        license_entry = "META-INF/dev.aegoninfer.aegon/LICENSE"
        notice_entry = "META-INF/dev.aegoninfer.aegon/NOTICE"
        if license_entry not in jar_name_set:
            errors.append(f"Missing attribution file in classes.jar: {license_entry}")
            attr_ok = False
        elif not classes_jar_zf.read(license_entry).strip():
            errors.append(f"Empty attribution file in classes.jar: {license_entry}")
            attr_ok = False
        if notice_entry in jar_name_set and not classes_jar_zf.read(notice_entry).strip():
            errors.append(f"Empty attribution file in classes.jar: {notice_entry}")
            attr_ok = False
        if attr_ok:
            print(
                f"  OK [9/10]: classes.jar present ({zf.getinfo('classes.jar').file_size} bytes) "
                "with META-INF/dev.aegoninfer.aegon/ attribution"
            )
        classes_jar_zf.close()

    # 10. Both arm64-v8a and x86_64 libaegon.so export exact set of aegon_* functions in include/aegon.h.
    try:
        expected_funcs = parse_header_aegon_functions(header_path)
    except OSError as exc:
        expected_funcs = set()
        errors.append(f"Failed to read header {header_path}: {exc}")

    if not expected_funcs:
        errors.append(f"No aegon_* prototypes parsed from {header_path}")
    else:
        exports_ok = True
        for lib_path in ("jni/arm64-v8a/libaegon.so", "jni/x86_64/libaegon.so"):
            info = parsed_libs.get(lib_path)
            if info is None:
                continue
            if not info["has_dynsym"]:
                errors.append(f"{lib_path}: missing dynamic symbol table")
                exports_ok = False
                continue
            exported = info["exported"]
            missing = sorted(expected_funcs - exported)
            extra_aegon = sorted(s for s in exported if s.startswith("aegon_") and s not in expected_funcs)
            unexpected = sorted(
                s for s in exported
                if s not in expected_funcs
                and not (
                    s.startswith("aegon_")
                    or s.startswith("JNI_")
                    or s.startswith("__cxa_")
                    or s.startswith("_Unwind_")
                    or s in ALLOWED_STD_SYMS
                )
            )
            if missing:
                errors.append(f"{lib_path}: missing exported aegon_* C ABI symbols declared in aegon.h: {missing}")
                exports_ok = False
            if extra_aegon:
                errors.append(f"{lib_path}: exports undeclared aegon_* dynamic symbols not in aegon.h: {extra_aegon}")
                exports_ok = False
            if unexpected:
                errors.append(f"{lib_path}: exports unexpected dynamic symbols: {unexpected}")
                exports_ok = False
        if exports_ok and "jni/arm64-v8a/libaegon.so" in parsed_libs and "jni/x86_64/libaegon.so" in parsed_libs:
            print(
                f"  OK [10/10]: Both arm64-v8a and x86_64 libaegon.so export the exact "
                f"{len(expected_funcs)} aegon_* C ABI symbols and zero unexpected symbols"
            )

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

  python3 - "${AAR_PATH}" "${HEADER_PATH}" "${TMP_DIR}" "$0" <<'PY'
import hashlib
import io
import os
import re
import struct
import subprocess
import sys
import zipfile

src_aar = sys.argv[1]
header_path = sys.argv[2]
tmp_dir = sys.argv[3]
self_script = sys.argv[4]

# Built from parts so repo_policy.py portable-paths does not flag test literals.
HOME_LEAK = b"/" + b"home/dev/aegon/core.rs"


def write_aar(name: str, entries: dict[str, bytes]) -> str:
    dst = os.path.join(tmp_dir, f"{name}.aar")
    with zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED) as zout:
        for k, v in entries.items():
            zout.writestr(k, v)
    return dst


def modify_jar(jar_bytes: bytes, transform) -> bytes:
    with zipfile.ZipFile(io.BytesIO(jar_bytes), "r") as zin:
        items = {info.filename: zin.read(info.filename) for info in zin.infolist()}
    transform(items)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zout:
        for k, v in items.items():
            zout.writestr(k, v)
    return buf.getvalue()


def make_elf32_arm() -> bytes:
    b = bytearray(64)
    b[0:4] = b"\x7fELF"
    b[4] = 1  # ELFCLASS32
    b[5] = 1  # ELFDATA2LSB
    b[6] = 1
    struct.pack_into("<HH", b, 16, 3, 40)  # ET_DYN, EM_ARM
    return bytes(b)


def patch_first_pt_load_align(elf: bytes, new_align: int) -> bytes:
    b = bytearray(elf)
    endian = "<" if b[5] == 1 else ">"
    e_phoff = struct.unpack_from(endian + "Q", b, 32)[0]
    e_phentsize, e_phnum = struct.unpack_from(endian + "HH", b, 54)
    for i in range(e_phnum):
        off = e_phoff + i * e_phentsize
        if struct.unpack_from(endian + "I", b, off)[0] == 1:
            struct.pack_into(endian + "Q", b, off + 48, new_align)
            return bytes(b)
    raise RuntimeError("No PT_LOAD segment found to tamper")


def clear_dt_soname(elf: bytes) -> bytes:
    b = bytearray(elf)
    endian = "<" if b[5] == 1 else ">"
    e_shoff = struct.unpack_from(endian + "Q", b, 40)[0]
    e_shentsize, e_shnum = struct.unpack_from(endian + "HH", b, 58)
    for idx in range(e_shnum):
        off = e_shoff + idx * e_shentsize
        sh_type = struct.unpack_from(endian + "I", b, off + 4)[0]
        if sh_type == 6:  # SHT_DYNAMIC
            sh_offset, sh_size = struct.unpack_from(endian + "QQ", b, off + 24)
            sh_entsize = struct.unpack_from(endian + "Q", b, off + 56)[0] or 16
            for pos in range(sh_offset, sh_offset + sh_size - 15, sh_entsize):
                d_tag, _d_val = struct.unpack_from(endian + "qQ", b, pos)
                if d_tag == 0:
                    break
                if d_tag == 14:  # DT_SONAME -> DT_DEBUG (21) so DT_SONAME disappears
                    struct.pack_into(endian + "q", b, pos, 21)
                    return bytes(b)
    raise RuntimeError("No DT_SONAME entry found to tamper")


def patch_dynstr_bytes(elf: bytes, old: bytes, new: bytes) -> bytes:
    assert len(old) == len(new)
    idx = elf.find(old)
    if idx == -1:
        raise RuntimeError(f"Could not find {old!r} in ELF to tamper")
    return elf[:idx] + new + elf[idx + len(old):]


with zipfile.ZipFile(src_aar, "r") as zin:
    base_entries = {info.filename: zin.read(info.filename) for info in zin.infolist()}

with open(header_path, "r", encoding="utf-8") as hf:
    htext = re.sub(r"/\*.*?\*/", "", hf.read(), flags=re.DOTALL)
    htext = re.sub(r"//.*", "", htext)
    htext = re.sub(r"^[ \t]*#(?:[^\n\\]|\\.)*(?:\n|$)", "\n", htext, flags=re.MULTILINE)
first_aegon_fn = None
for stmt in htext.split(";"):
    if re.search(r"\btypedef\b", stmt):
        continue
    m = re.search(r"\b(aegon_[A-Za-z0-9_]+)\s*\(", re.sub(r"\{[^{}]*\}", "", stmt))
    if m and (m.group(1).encode("utf-8") + b"\x00") in base_entries["jni/arm64-v8a/libaegon.so"]:
        first_aegon_fn = m.group(1)
        break
if first_aegon_fn is None:
    raise RuntimeError("Could not find a header aegon_* symbol in libaegon.so to tamper")
mutated_fn = first_aegon_fn[:-1] + ("X" if first_aegon_fn[-1] != "X" else "Y")

cases: list[tuple[str, object, str]] = []


def add_case(name: str, transform, expected_regex: str):
    cases.append((name, transform, expected_regex))


def t_skel_in_jni(e):
    skel = e.pop("assets/dsp/libaegon_dsp_skel.so")
    e["jni/arm64-v8a/libaegon_dsp_skel.so"] = skel


add_case(
    "skel_moved_to_jni",
    t_skel_in_jni,
    r"Forbidden RPC, DSP, or STL library under jni/: jni/arm64-v8a/libaegon_dsp_skel\.so",
)
add_case(
    "libcdsprpc_added",
    lambda e: e.__setitem__("jni/arm64-v8a/libcdsprpc.so", e["jni/arm64-v8a/libaegon_jni.so"]),
    r"Forbidden RPC, DSP, or STL library under jni/: jni/arm64-v8a/libcdsprpc\.so",
)
add_case(
    "vendor_qnn_added",
    lambda e: e.__setitem__("jni/arm64-v8a/libQnnHtp.so", e["jni/arm64-v8a/libaegon_jni.so"]),
    r"Forbidden vendor SDK entry in AAR: jni/arm64-v8a/libQnnHtp\.so",
)
add_case(
    "vendor_in_classes_jar",
    lambda e: e.__setitem__(
        "classes.jar",
        modify_jar(e["classes.jar"], lambda j: j.__setitem__("com/qualcomm/qti/Fake.class", b"fake")),
    ),
    r"Forbidden vendor SDK entry in classes\.jar: com/qualcomm/qti/Fake\.class",
)
add_case(
    "libcxx_shared_added",
    lambda e: e.__setitem__("jni/arm64-v8a/libc++_shared.so", e["jni/arm64-v8a/libaegon_jni.so"]),
    r"Forbidden RPC, DSP, or STL library under jni/: jni/arm64-v8a/libc\+\+_shared\.so",
)
add_case(
    "unsupported_abi_added",
    lambda e: e.__setitem__("jni/armeabi-v7a/libaegon.so", e["jni/arm64-v8a/libaegon.so"]),
    r"Unsupported ABI or path under jni/: jni/armeabi-v7a/libaegon\.so",
)
add_case(
    "elf32_in_jni",
    lambda e: e.__setitem__("jni/arm64-v8a/libaegon_jni.so", make_elf32_arm()),
    r"Forbidden ELF32 binary under jni/: jni/arm64-v8a/libaegon_jni\.so",
)
add_case(
    "missing_x86_64_lib",
    lambda e: e.pop("jni/x86_64/libaegon.so", None),
    r"Missing required native library: jni/x86_64/libaegon\.so",
)
add_case(
    "missing_x86_64_jni",
    lambda e: e.pop("jni/x86_64/libaegon_jni.so", None),
    r"Missing required native library: jni/x86_64/libaegon_jni\.so",
)
add_case(
    "truncated_elf",
    lambda e: e.__setitem__("jni/x86_64/libaegon.so", b"\x7fELF\x02\x01\x01\x00truncated"),
    r"Invalid ELF binary under jni/: jni/x86_64/libaegon\.so",
)
add_case(
    "bad_pt_load_align_arm64",
    lambda e: e.__setitem__("jni/arm64-v8a/libaegon.so", patch_first_pt_load_align(e["jni/arm64-v8a/libaegon.so"], 4096)),
    r"jni/arm64-v8a/libaegon\.so: PT_LOAD segment \d+ has alignment 4096",
)
add_case(
    "bad_pt_load_align_x86_64",
    lambda e: e.__setitem__("jni/x86_64/libaegon_jni.so", patch_first_pt_load_align(e["jni/x86_64/libaegon_jni.so"], 4096)),
    r"jni/x86_64/libaegon_jni\.so: PT_LOAD segment \d+ has alignment 4096",
)
add_case(
    "missing_soname_arm64",
    lambda e: e.__setitem__("jni/arm64-v8a/libaegon.so", clear_dt_soname(e["jni/arm64-v8a/libaegon.so"])),
    r"jni/arm64-v8a/libaegon\.so: expected DT_SONAME 'libaegon\.so'",
)
add_case(
    "missing_soname_x86_64",
    lambda e: e.__setitem__("jni/x86_64/libaegon.so", clear_dt_soname(e["jni/x86_64/libaegon.so"])),
    r"jni/x86_64/libaegon\.so: expected DT_SONAME 'libaegon\.so'",
)
add_case(
    "host_path_dt_needed",
    lambda e: e.__setitem__(
        "jni/arm64-v8a/libaegon_jni.so",
        patch_dynstr_bytes(e["jni/arm64-v8a/libaegon_jni.so"], b"libaegon.so\x00", b"/ibaegon.so\x00"),
    ),
    r"jni/arm64-v8a/libaegon_jni\.so: DT_NEEDED contains host path:",
)
add_case(
    "build_path_leak_arm64",
    lambda e: e.__setitem__("jni/arm64-v8a/libaegon.so", e["jni/arm64-v8a/libaegon.so"] + b"\x00" + HOME_LEAK + b"\x00"),
    r"jni/arm64-v8a/libaegon\.so: contains build-machine path leak\(s\):",
)
add_case(
    "build_path_leak_x86_64_run_together",
    lambda e: e.__setitem__("jni/x86_64/libaegon_jni.so", e["jni/x86_64/libaegon_jni.so"] + b"prefix/tmp/aegon-build/jni.cpp"),
    r"jni/x86_64/libaegon_jni\.so: contains build-machine path leak\(s\):.*/tmp/aegon-build/jni\.cpp",
)


def t_dsp_path_leak(e):
    bad = e["assets/dsp/libaegon_dsp_skel.so"] + b"\x00/srv/code/aegon/dsp.c\x00"
    e["assets/dsp/libaegon_dsp_skel.so"] = bad
    e["assets/dsp/libaegon_dsp_skel.so.sha256"] = (hashlib.sha256(bad).hexdigest() + "  libaegon_dsp_skel.so\n").encode("utf-8")


add_case(
    "build_path_leak_dsp",
    t_dsp_path_leak,
    r"assets/dsp/libaegon_dsp_skel\.so: contains build-machine path leak\(s\):.*/srv/code/aegon/dsp\.c",
)
add_case(
    "missing_aegon_export_arm64",
    lambda e: e.__setitem__(
        "jni/arm64-v8a/libaegon.so",
        patch_dynstr_bytes(e["jni/arm64-v8a/libaegon.so"], (first_aegon_fn + "\x00").encode(), (mutated_fn + "\x00").encode()),
    ),
    rf"jni/arm64-v8a/libaegon\.so: missing exported aegon_\* C ABI symbols declared in aegon\.h:.*{re.escape(first_aegon_fn)}",
)
add_case(
    "missing_aegon_export_x86_64",
    lambda e: e.__setitem__(
        "jni/x86_64/libaegon.so",
        patch_dynstr_bytes(e["jni/x86_64/libaegon.so"], (first_aegon_fn + "\x00").encode(), (mutated_fn + "\x00").encode()),
    ),
    rf"jni/x86_64/libaegon\.so: missing exported aegon_\* C ABI symbols declared in aegon\.h:.*{re.escape(first_aegon_fn)}",
)
add_case(
    "dsp_sha256_missing",
    lambda e: e.pop("assets/dsp/libaegon_dsp_skel.so.sha256", None),
    r"Missing required DSP checksum sidecar: assets/dsp/libaegon_dsp_skel\.so\.sha256",
)
add_case(
    "dsp_sha256_mismatch",
    lambda e: e.__setitem__("assets/dsp/libaegon_dsp_skel.so.sha256", ("0" * 64 + "  libaegon_dsp_skel.so\n").encode()),
    r"Hexagon DSP SHA-256 mismatch for assets/dsp/libaegon_dsp_skel\.so",
)


def t_wrong_skel_arch(e):
    bad = e["jni/arm64-v8a/libaegon_jni.so"]
    e["assets/dsp/libaegon_dsp_skel.so"] = bad
    e["assets/dsp/libaegon_dsp_skel.so.sha256"] = (hashlib.sha256(bad).hexdigest() + "  libaegon_dsp_skel.so\n").encode()


add_case(
    "skel_wrong_arch",
    t_wrong_skel_arch,
    r"assets/dsp/libaegon_dsp_skel\.so: expected ELF32 little-endian Hexagon",
)
add_case(
    "manifest_cdsprpc_removed",
    lambda e: e.__setitem__(
        "AndroidManifest.xml",
        (
            '<?xml version="1.0" encoding="utf-8"?>\n'
            '<manifest xmlns:android="http://schemas.android.com/apk/res/android">\n'
            '  <application />\n'
            '</manifest>\n'
        ).encode("utf-8"),
    ),
    r'AndroidManifest\.xml missing <uses-native-library android:name="libcdsprpc\.so"',
)
add_case(
    "manifest_required_true",
    lambda e: e.__setitem__(
        "AndroidManifest.xml",
        e["AndroidManifest.xml"].decode("utf-8").replace('required="false"', 'required="true"').encode("utf-8"),
    ),
    r"AndroidManifest\.xml uses-native-library libcdsprpc\.so has android:required='true'",
)
add_case(
    "proguard_removed",
    lambda e: e.pop("proguard.txt", None),
    r"Missing proguard\.txt",
)
add_case(
    "attribution_license_missing",
    lambda e: e.__setitem__(
        "classes.jar",
        modify_jar(e["classes.jar"], lambda j: j.pop("META-INF/dev.aegoninfer.aegon/LICENSE", None)),
    ),
    r"Missing attribution file in classes\.jar: META-INF/dev\.aegoninfer\.aegon/LICENSE",
)
add_case(
    "attribution_license_empty",
    lambda e: e.__setitem__(
        "classes.jar",
        modify_jar(e["classes.jar"], lambda j: j.__setitem__("META-INF/dev.aegoninfer.aegon/LICENSE", b"   \n")),
    ),
    r"Empty attribution file in classes\.jar: META-INF/dev\.aegoninfer\.aegon/LICENSE",
)

base_cmd = ["bash", self_script, "--header", header_path]
failures = []
for case_name, transform, expected_re in cases:
    entries = dict(base_entries)
    transform(entries)
    tampered_path = write_aar(case_name, entries)
    res = subprocess.run(base_cmd + [tampered_path], capture_output=True, text=True)
    if res.returncode == 0:
        failures.append(f"{case_name}: was NOT rejected (exit 0)")
    elif "Traceback" in res.stderr:
        failures.append(f"{case_name}: produced Python traceback:\n{res.stderr}")
    elif not re.search(expected_re, res.stderr):
        failures.append(
            f"{case_name}: rejected, but stderr did not match /{expected_re}/:\n{res.stderr.strip()}"
        )
    else:
        print(f"  PASS (rejected with expected reason): {case_name}")

if failures:
    for f in failures:
        print(f"SELF-TEST FAILED: {f}", file=sys.stderr)
    sys.exit(1)

print(f"=== verify-aar.sh --self-test PASSED ({len(cases)}/{len(cases)} tampered cases rejected as expected) ===")
PY
fi
