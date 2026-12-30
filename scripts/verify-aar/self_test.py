#!/usr/bin/env python3
from __future__ import annotations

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
    b[4] = 1
    b[5] = 1
    b[6] = 1
    struct.pack_into("<HH", b, 16, 3, 40)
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
        if sh_type == 6:
            sh_offset, sh_size = struct.unpack_from(endian + "QQ", b, off + 24)
            sh_entsize = struct.unpack_from(endian + "Q", b, off + 56)[0] or 16
            for pos in range(sh_offset, sh_offset + sh_size - 15, sh_entsize):
                d_tag, _d_val = struct.unpack_from(endian + "qQ", b, pos)
                if d_tag == 0:
                    break
                if d_tag == 14:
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

with open(header_path, encoding="utf-8") as hf:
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


def t_skel_v68_in_jni(e):
    skel = e.pop("assets/dsp/libaegon_dsp_skel_v68.so")
    e["jni/arm64-v8a/libaegon_dsp_skel_v68.so"] = skel


add_case(
    "skel_moved_to_jni",
    t_skel_in_jni,
    r"Forbidden RPC, DSP, or STL library under jni/: jni/arm64-v8a/libaegon_dsp_skel\.so",
)
add_case(
    "skel_v68_moved_to_jni",
    t_skel_v68_in_jni,
    r"Forbidden RPC, DSP, or STL library under jni/: jni/arm64-v8a/libaegon_dsp_skel_v68\.so",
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


def t_dsp_v68_path_leak(e):
    bad = e["assets/dsp/libaegon_dsp_skel_v68.so"] + b"\x00/srv/code/aegon/dsp.c\x00"
    e["assets/dsp/libaegon_dsp_skel_v68.so"] = bad
    e["assets/dsp/libaegon_dsp_skel_v68.so.sha256"] = (
        hashlib.sha256(bad).hexdigest() + "  libaegon_dsp_skel_v68.so\n"
    ).encode("utf-8")


add_case(
    "build_path_leak_dsp",
    t_dsp_path_leak,
    r"assets/dsp/libaegon_dsp_skel\.so: contains build-machine path leak\(s\):.*/srv/code/aegon/dsp\.c",
)
add_case(
    "build_path_leak_dsp_v68",
    t_dsp_v68_path_leak,
    r"assets/dsp/libaegon_dsp_skel_v68\.so: contains build-machine path leak\(s\):.*/srv/code/aegon/dsp\.c",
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
add_case(
    "dsp_v68_missing",
    lambda e: e.pop("assets/dsp/libaegon_dsp_skel_v68.so", None),
    r"Missing required DSP skeleton: assets/dsp/libaegon_dsp_skel_v68\.so",
)
add_case(
    "dsp_v68_sha256_missing",
    lambda e: e.pop("assets/dsp/libaegon_dsp_skel_v68.so.sha256", None),
    r"Missing required DSP checksum sidecar: assets/dsp/libaegon_dsp_skel_v68\.so\.sha256",
)
add_case(
    "dsp_v68_sha256_mismatch",
    lambda e: e.__setitem__(
        "assets/dsp/libaegon_dsp_skel_v68.so.sha256",
        ("0" * 64 + "  libaegon_dsp_skel_v68.so\n").encode(),
    ),
    r"Hexagon DSP SHA-256 mismatch for assets/dsp/libaegon_dsp_skel_v68\.so",
)


def t_wrong_skel_v68_arch(e):
    bad = e["jni/arm64-v8a/libaegon_jni.so"]
    e["assets/dsp/libaegon_dsp_skel_v68.so"] = bad
    e["assets/dsp/libaegon_dsp_skel_v68.so.sha256"] = (
        hashlib.sha256(bad).hexdigest() + "  libaegon_dsp_skel_v68.so\n"
    ).encode("utf-8")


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
    "skel_v68_wrong_arch",
    t_wrong_skel_v68_arch,
    r"assets/dsp/libaegon_dsp_skel_v68\.so: expected ELF32 little-endian Hexagon",
)
add_case(
    "manifest_cdsprpc_removed",
    lambda e: e.__setitem__(
        "AndroidManifest.xml",
        (
            b'<?xml version="1.0" encoding="utf-8"?>\n'
            b'<manifest xmlns:android="http://schemas.android.com/apk/res/android">\n'
            b'  <application />\n'
            b'</manifest>\n'
        ),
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
