#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import json
import re
import sys
import tarfile

from lib.elf import ElfError, find_build_path_leaks, parse_elf64_pt_loads, parse_elf_ident

(
    tarball_path,
    tar_top,
    has_aegon_pack_raw,
    cli_path,
    expo_tgz_path,
    npm_version,
    expected_expo_manifest_path,
    root_license_path,
) = sys.argv[1:9]
has_aegon_pack = has_aegon_pack_raw == "1"

expected_native_files = {
    f"{tar_top}/LICENSE",
    f"{tar_top}/README-native.txt",
    f"{tar_top}/bin/aegon-cli",
    f"{tar_top}/dsp/libaegon_dsp_skel.so",
    f"{tar_top}/dsp/libaegon_dsp_skel.so.sha256",
    f"{tar_top}/dsp/libaegon_dsp_skel_v68.so",
    f"{tar_top}/dsp/libaegon_dsp_skel_v68.so.sha256",
    f"{tar_top}/include/aegon.h",
    f"{tar_top}/lib/arm64-v8a/libaegon.so",
    f"{tar_top}/lib/x86_64/libaegon.so",
}
if has_aegon_pack:
    expected_native_files.add(f"{tar_top}/bin/aegon-pack")

expected_native_dirs = {
    tar_top,
    f"{tar_top}/bin",
    f"{tar_top}/dsp",
    f"{tar_top}/include",
    f"{tar_top}/lib",
    f"{tar_top}/lib/arm64-v8a",
    f"{tar_top}/lib/x86_64",
}

forbidden_patterns = [
    re.compile(r"(^|/)lib(cdsp|adsp|mdsp|sdsp)rpc[^/]*\.so$", re.IGNORECASE),
    re.compile(r"(^|/)[^/]*qnn[^/]*$", re.IGNORECASE),
    re.compile(r"(^|/)[^/]*snpe[^/]*$", re.IGNORECASE),
    re.compile(r"(^|/)[^/]*litert[^/]*$", re.IGNORECASE),
    re.compile(r"(^|/)[^/]*qaic[^/]*$", re.IGNORECASE),
    re.compile(r"(^|/)[^/]*hmx[^/]*$", re.IGNORECASE),
    re.compile(r"(^|/)libhtp[^/]*\.so$", re.IGNORECASE),
    re.compile(r"(^|/)libc\+\+_shared\.so$", re.IGNORECASE),
    re.compile(r"hexagon[-_]?sdk", re.IGNORECASE),
    re.compile(r"qualcomm", re.IGNORECASE),
]


errors: list[str] = []


def check_elf64(label: str, data: bytes, exp_machine: int, exp_types: tuple[int, ...], desc: str) -> None:
    if len(data) < 64:
        errors.append(f"{label}: not a valid ELF64 binary")
        return
    try:
        ei_class, ei_data, _endian, e_type, e_machine = parse_elf_ident(data)
    except ElfError:
        if data[:4] != b"\x7fELF":
            errors.append(f"{label}: not a valid ELF64 binary")
            return
        errors.append(f"{label}: expected ELF64 little-endian ({desc}), got class={data[4]}, data={data[5]}")
        return
    if ei_class != 2 or ei_data != 1:
        errors.append(f"{label}: expected ELF64 little-endian ({desc}), got class={ei_class}, data={ei_data}")
        return
    if e_machine != exp_machine or e_type not in exp_types:
        errors.append(
            f"{label}: expected {desc} (machine={exp_machine}, type in {exp_types}), "
            f"got machine={e_machine}, type={e_type}"
        )
        return
    aligns = parse_elf64_pt_loads(data)
    if not aligns:
        errors.append(f"{label}: invalid or truncated ELF64 program headers")
        return
    for i, p_align in enumerate(aligns):
        if p_align < 16384:
            errors.append(f"{label}: PT_LOAD segment {i} has alignment {p_align} < 16384 (16 KB required)")
    print(f"  OK: {label} ({desc}, 16 KB aligned, {len(data)} bytes)")


def check_elf32_hex(label: str, data: bytes) -> None:
    if len(data) < 52:
        errors.append(f"{label}: not a valid ELF32 binary")
        return
    try:
        ei_class, ei_data, _endian, e_type, e_machine = parse_elf_ident(data)
    except ElfError:
        if data[:4] != b"\x7fELF":
            errors.append(f"{label}: not a valid ELF32 binary")
            return
        ei_class, ei_data, e_type, e_machine = data[4], data[5], 0, 0
    if ei_class != 1 or ei_data != 1 or e_machine != 164 or e_type != 3:
        errors.append(
            f"{label}: expected ELF32 little-endian Hexagon shared object (class=1, data=1, machine=164, type=3), "
            f"got class={ei_class}, data={ei_data}, machine={e_machine}, type={e_type}"
        )
    else:
        print(f"  OK: {label} (ELF32 Hexagon/QDSP6 shared object, {len(data)} bytes)")


def check_dsp_sha256(label: str, dsp_bytes: bytes, sha_bytes: bytes) -> None:
    raw = sha_bytes.decode("utf-8", errors="replace").strip()
    parts = raw.split()
    expected = parts[0].lower() if parts else ""
    if not re.fullmatch(r"[0-9a-f]{64}", expected):
        errors.append(f"{label}: malformed SHA-256 content {raw!r}")
        return
    actual = hashlib.sha256(dsp_bytes).hexdigest()
    if actual != expected:
        errors.append(f"{label}: DSP SHA-256 mismatch (expected {expected}, got {actual})")
    else:
        print(f"  OK: {label} SHA-256 verified ({actual[:16]}...)")


def check_no_build_paths(label: str, data: bytes) -> None:
    hits = find_build_path_leaks(data, limit=1)
    if hits:
        errors.append(f"{label}: build-machine path leak detected: {hits[0]!r}")


native_files: dict[str, bytes] = {}
native_dirs: set[str] = set()
with tarfile.open(tarball_path, "r:gz") as tf:
    for m in tf.getmembers():
        name = m.name.rstrip("/")
        for pat in forbidden_patterns:
            if pat.search(name):
                errors.append(f"Forbidden vendor/SDK entry in native tarball: {m.name} (matched {pat.pattern})")
                break
        if m.isdir():
            native_dirs.add(name)
        elif m.isfile():
            fobj = tf.extractfile(m)
            native_files[name] = fobj.read() if fobj is not None else b""
        else:
            errors.append(f"Unexpected non-regular tar member in native tarball: {m.name}")

missing_native = sorted(expected_native_files - set(native_files))
extra_native = sorted(set(native_files) - expected_native_files)
extra_native_dirs = sorted(native_dirs - expected_native_dirs)
if missing_native:
    errors.append(f"Native tarball missing expected files: {missing_native}")
if extra_native:
    errors.append(f"Native tarball contains unexpected extra files: {extra_native}")
if extra_native_dirs:
    errors.append(f"Native tarball contains unexpected extra directories: {extra_native_dirs}")
if not missing_native and not extra_native and not extra_native_dirs:
    print(f"  OK: Native tarball listing matches expected layout ({len(native_files)} files)")

elf64_native = [
    (f"{tar_top}/lib/arm64-v8a/libaegon.so", 183, (3,), "ELF64 AArch64 shared object"),
    (f"{tar_top}/lib/x86_64/libaegon.so", 62, (3,), "ELF64 x86-64 shared object"),
    (f"{tar_top}/bin/aegon-cli", 183, (2, 3), "ELF64 AArch64 executable"),
]
if has_aegon_pack:
    elf64_native.append((f"{tar_top}/bin/aegon-pack", 183, (2, 3), "ELF64 AArch64 executable"))

for member_name, exp_machine, exp_types, desc in elf64_native:
    if member_name in native_files:
        check_elf64(member_name, native_files[member_name], exp_machine, exp_types, desc)
        check_no_build_paths(member_name, native_files[member_name])

for skel_name in ("libaegon_dsp_skel.so", "libaegon_dsp_skel_v68.so"):
    dsp_member = f"{tar_top}/dsp/{skel_name}"
    sha_member = f"{tar_top}/dsp/{skel_name}.sha256"
    if dsp_member in native_files:
        check_elf32_hex(dsp_member, native_files[dsp_member])
        check_no_build_paths(dsp_member, native_files[dsp_member])
    if dsp_member in native_files and sha_member in native_files:
        check_dsp_sha256(dsp_member, native_files[dsp_member], native_files[sha_member])
if f"{tar_top}/README-native.txt" in native_files:
    check_no_build_paths(f"{tar_top}/README-native.txt", native_files[f"{tar_top}/README-native.txt"])

with open(cli_path, "rb") as fh:
    cli_bytes = fh.read()
    check_elf64(cli_path, cli_bytes, 183, (2, 3), "ELF64 AArch64 executable")
    check_no_build_paths(cli_path, cli_bytes)

with open(expected_expo_manifest_path, encoding="utf-8") as f:
    expected_expo_files = set(json.load(f))

unwanted_expo = [
    (re.compile(r"^package/(?:node_modules|\.local)/"), "node_modules or .local"),
    (re.compile(r"^package/android/(?:build|\.cxx|\.gradle|\.kotlin)/"), "Android build output"),
    (re.compile(r"^package/android/src/main/(?:jniLibs|assets)/"), "legacy jniLibs/assets"),
    (re.compile(r"^package/android/src/(?:test|androidTest)/"), "Android tests"),
    (re.compile(r"\.test\.(?:ts|js|mjs|cjs)$"), "JS/TS test file"),
]

expo_files: dict[str, bytes] = {}
with tarfile.open(expo_tgz_path, "r:gz") as tf:
    for m in tf.getmembers():
        name = m.name.rstrip("/")
        for pat in forbidden_patterns:
            if pat.search(name):
                errors.append(f"Forbidden vendor/SDK entry in expo tarball: {m.name} (matched {pat.pattern})")
                break
        for pat, why in unwanted_expo:
            if pat.search(name):
                errors.append(f"Unwanted {why} in expo tarball: {m.name}")
                break
        if m.isfile():
            fobj = tf.extractfile(m)
            expo_files[name] = fobj.read() if fobj is not None else b""
        elif not m.isdir():
            errors.append(f"Unexpected non-regular tar member in expo tarball: {m.name}")

missing_expo = sorted(expected_expo_files - set(expo_files))
extra_expo = sorted(set(expo_files) - expected_expo_files)
if missing_expo:
    errors.append(f"Expo tarball missing expected files: {missing_expo}")
if extra_expo:
    errors.append(f"Expo tarball contains unexpected extra files: {extra_expo}")

required_expo_core = [
    "package/package.json",
    "package/LICENSE",
    "package/README.md",
    "package/expo-module.config.json",
    "package/app.plugin.js",
    "package/plugin/withAegonAndroid.js",
    "package/build/index.js",
    "package/build/index.d.ts",
    "package/android/build.gradle",
    "package/android/gradle/aegon-native.gradle",
    "package/android/src/main/CMakeLists.txt",
    "package/android/prebuilt/lib/arm64-v8a/libaegon.so",
    "package/android/prebuilt/lib/x86_64/libaegon.so",
    "package/android/prebuilt/dsp/libaegon_dsp_skel.so",
    "package/android/prebuilt/dsp/libaegon_dsp_skel.so.sha256",
    "package/android/prebuilt/dsp/libaegon_dsp_skel_v68.so",
    "package/android/prebuilt/dsp/libaegon_dsp_skel_v68.so.sha256",
    "package/android/prebuilt/include/aegon.h",
]
for req in required_expo_core:
    if req not in expo_files:
        errors.append(f"Expo tarball missing required file: {req}")

if "package/package.json" in expo_files:
    pkg = json.loads(expo_files["package/package.json"].decode("utf-8"))
    if pkg.get("version") != npm_version:
        errors.append(
            f"Expo tarball package.json version is {pkg.get('version')!r}, expected {npm_version!r}"
        )

if "package/LICENSE" in expo_files:
    with open(root_license_path, "rb") as f:
        if expo_files["package/LICENSE"] != f.read():
            errors.append("Expo tarball package/LICENSE does not match repository LICENSE")

prebuilt_pairs = [
    ("lib/arm64-v8a/libaegon.so", 183),
    ("lib/x86_64/libaegon.so", 62),
]
for rel, exp_mach in prebuilt_pairs:
    expo_key = f"package/android/prebuilt/{rel}"
    native_key = f"{tar_top}/{rel}"
    if expo_key in expo_files:
        check_elf64(expo_key, expo_files[expo_key], exp_mach, (3,), f"ELF64 machine={exp_mach}")
        check_no_build_paths(expo_key, expo_files[expo_key])
        if native_key in native_files and expo_files[expo_key] != native_files[native_key]:
            errors.append(f"{expo_key} does not match {native_key} byte-for-byte")

for rel in (
    "dsp/libaegon_dsp_skel.so",
    "dsp/libaegon_dsp_skel.so.sha256",
    "dsp/libaegon_dsp_skel_v68.so",
    "dsp/libaegon_dsp_skel_v68.so.sha256",
    "include/aegon.h",
):
    expo_key = f"package/android/prebuilt/{rel}"
    native_key = f"{tar_top}/{rel}"
    if expo_key in expo_files and native_key in native_files and expo_files[expo_key] != native_files[native_key]:
        errors.append(f"{expo_key} does not match {native_key} byte-for-byte")

for skel_name in ("libaegon_dsp_skel.so", "libaegon_dsp_skel_v68.so"):
    expo_dsp = f"package/android/prebuilt/dsp/{skel_name}"
    expo_sha = f"package/android/prebuilt/dsp/{skel_name}.sha256"
    if expo_dsp in expo_files:
        check_elf32_hex(expo_dsp, expo_files[expo_dsp])
        check_no_build_paths(expo_dsp, expo_files[expo_dsp])
    if expo_dsp in expo_files and expo_sha in expo_files:
        check_dsp_sha256(expo_dsp, expo_files[expo_dsp], expo_files[expo_sha])

if not missing_expo and not extra_expo:
    print(f"  OK: Expo tarball listing matches expected layout ({len(expo_files)} files, version={npm_version})")

if errors:
    for err in errors:
        print(f"ERROR: {err}", file=sys.stderr)
    sys.exit(1)

print("  OK: Zero vendor SDK entries, zero path leaks, 16 KB alignment & DSP hashes verified.")
