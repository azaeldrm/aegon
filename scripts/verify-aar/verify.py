#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import io
import re
import sys
import xml.etree.ElementTree as ET
import zipfile

from lib.elf import ElfError, find_build_path_leaks, parse_elf64_details, parse_elf_ident

aar_path = sys.argv[1]
header_path = sys.argv[2]
errors: list[str] = []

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
    re.compile(r"^jni/[^/]+/libaegon_dsp_skel[^/]*\.so$", re.IGNORECASE),
    re.compile(r"^jni/[^/]+/libc\+\+_shared\.so$", re.IGNORECASE),
]

ALLOWED_STD_SYMS = {"_init", "_fini", "__bss_start", "_edata", "_end"}


def parse_header_aegon_functions(path: str) -> set[str]:
    with open(path, encoding="utf-8") as f:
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
        if lib_path.endswith("/libaegon.so") and info["dt_soname"] != "libaegon.so":
            errors.append(
                f"{lib_path}: expected DT_SONAME 'libaegon.so', got {info['dt_soname']!r}"
            )
            hygiene_ok = False
        if lib_path.endswith("/libaegon_jni.so") and "libaegon.so" not in info["dt_needed"]:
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

    dsp_entries = (
        ("assets/dsp/libaegon_dsp_skel.so", "assets/dsp/libaegon_dsp_skel.so.sha256"),
        ("assets/dsp/libaegon_dsp_skel_v68.so", "assets/dsp/libaegon_dsp_skel_v68.so.sha256"),
    )
    dsp_ok = True
    for skel_entry, sha_entry in dsp_entries:
        entry_ok = True
        if skel_entry not in name_set:
            errors.append(f"Missing required DSP skeleton: {skel_entry}")
            entry_ok = False
        if sha_entry not in name_set:
            errors.append(f"Missing required DSP checksum sidecar: {sha_entry}")
            entry_ok = False
        if not entry_ok:
            dsp_ok = False
            continue
        skel_bytes = zf.read(skel_entry)
        sha_text = zf.read(sha_entry).decode("utf-8", errors="replace").strip()
        want_hash = sha_text.split()[0].lower() if sha_text else ""
        if not re.fullmatch(r"[0-9a-f]{64}", want_hash):
            errors.append(f"Invalid SHA-256 checksum format in {sha_entry}: {sha_text!r}")
            entry_ok = False
        else:
            got_hash = hashlib.sha256(skel_bytes).hexdigest()
            if got_hash != want_hash:
                errors.append(
                    f"Hexagon DSP SHA-256 mismatch for {skel_entry}: got {got_hash}, expected {want_hash}"
                )
                entry_ok = False
        try:
            ei_class, ei_data, _endian, _e_type, e_machine = parse_elf_ident(skel_bytes)
            if ei_class != 1 or ei_data != 1 or e_machine != 164:
                errors.append(
                    f"{skel_entry}: expected ELF32 little-endian Hexagon (class=1, data=1, e_machine=164), "
                    f"got class={ei_class}, data={ei_data}, e_machine={e_machine}"
                )
                entry_ok = False
        except ElfError as exc:
            errors.append(f"{skel_entry}: not a valid ELF binary: {exc}")
            entry_ok = False
        dsp_leaks = find_build_path_leaks(skel_bytes)
        if dsp_leaks:
            errors.append(f"{skel_entry}: contains build-machine path leak(s): {dsp_leaks}")
            entry_ok = False
        if not entry_ok:
            dsp_ok = False
    if dsp_ok:
        sizes = ", ".join(
            f"{skel_entry} ({zf.getinfo(skel_entry).file_size} bytes)"
            for skel_entry, _ in dsp_entries
        )
        print(
            f"  OK [6/10]: {sizes} are ELF32 Hexagon (e_machine=164) "
            "with verified SHA-256 and zero path leaks"
        )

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

    if "proguard.txt" not in name_set:
        errors.append("Missing proguard.txt (consumer rules) in AAR")
    else:
        pg_text = zf.read("proguard.txt").decode("utf-8", errors="replace")
        if "dev.aegoninfer.aegon.AegonNative" not in pg_text or "-keep" not in pg_text:
            errors.append("proguard.txt does not keep JNI class dev.aegoninfer.aegon.AegonNative")
        else:
            print("  OK [8/10]: proguard.txt present and keeps dev.aegoninfer.aegon.AegonNative")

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
