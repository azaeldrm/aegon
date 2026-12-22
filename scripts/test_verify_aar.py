#!/usr/bin/env python3
"""Unit tests for scripts/verify-aar.sh using synthetic AAR archives (no Gradle/NDK required)."""

from __future__ import annotations

import hashlib
import io
import os
import struct
import subprocess
import tempfile
import unittest
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VERIFY_AAR = ROOT / "scripts" / "verify-aar.sh"

# Built from parts so repo_policy.py portable-paths never flags this test file.
HOME_PREFIX = b"/" + b"home/"
USERS_PREFIX = b"/" + b"Users/"

SYNTH_HEADER = """\
#ifndef AEGON_H
#define AEGON_H
#ifdef __cplusplus
extern "C" {
#endif

// Comment mentioning aegon_commented_out(void);
/* Block comment aegon_in_block_comment(int x); */
typedef int (*aegon_cb_t)(int tok);

int aegon_engine_create(void);
void aegon_engine_destroy(int handle);
const char *aegon_last_error(void);

#ifdef __cplusplus
}
#endif
#endif
"""

SYNTH_EXPORTS = (
    "aegon_engine_create",
    "aegon_engine_destroy",
    "aegon_last_error",
)

GOOD_MANIFEST = """\
<?xml version="1.0" encoding="utf-8"?>
<manifest xmlns:android="http://schemas.android.com/apk/res/android">
  <application>
    <uses-native-library
        android:name="libcdsprpc.so"
        android:required="false" />
  </application>
</manifest>
"""

GOOD_PROGUARD = """\
-keep class dev.aegoninfer.aegon.AegonNative { *; }
"""


def make_elf32(e_machine: int = 164, extra_bytes: bytes = b"") -> bytes:
    hdr = bytearray(52)
    hdr[0:4] = b"\x7fELF"
    hdr[4] = 1  # ELFCLASS32
    hdr[5] = 1  # ELFDATA2LSB
    hdr[6] = 1  # EV_CURRENT
    struct.pack_into("<HH", hdr, 16, 3, e_machine)  # ET_DYN
    return bytes(hdr) + extra_bytes


def make_elf64(
    e_machine: int,
    *,
    soname: str | None = None,
    needed: tuple[str, ...] = (),
    exports: tuple[str, ...] = (),
    pt_load_aligns: tuple[int, ...] = (16384, 16384),
    extra_bytes: bytes = b"",
) -> bytes:
    """Build a minimal valid ELF64 shared object with PT_LOAD, .dynstr, .dynamic, and .dynsym."""
    # Build .dynstr table.
    dynstr = bytearray(b"\x00")
    str_offsets: dict[str, int] = {}

    def add_str(s: str) -> int:
        if s not in str_offsets:
            str_offsets[s] = len(dynstr)
            dynstr.extend(s.encode("utf-8") + b"\x00")
        return str_offsets[s]

    dyn_entries: list[tuple[int, int]] = []
    if soname is not None:
        dyn_entries.append((14, add_str(soname)))  # DT_SONAME
    for dep in needed:
        dyn_entries.append((1, add_str(dep)))  # DT_NEEDED
    dyn_entries.append((0, 0))  # DT_NULL
    dynamic_bytes = b"".join(struct.pack("<qQ", tag, val) for tag, val in dyn_entries)

    # .dynsym: symbol 0 is STN_UNDEF, followed by defined global default-visibility exports.
    dynsym_parts = [struct.pack("<IBBHQQ", 0, 0, 0, 0, 0, 0)]
    for sym in exports:
        st_name = add_str(sym)
        st_info = (1 << 4) | 2  # STB_GLOBAL | STT_FUNC
        dynsym_parts.append(struct.pack("<IBBHQQ", st_name, st_info, 0, 1, 0x1000, 16))
    dynsym_bytes = b"".join(dynsym_parts)

    # Layout:
    #   [0..64)             ELF64 header
    #   [64..ph_end)        Program headers (PT_LOAD entries)
    #   dynstr_off          .dynstr
    #   dynamic_off         .dynamic
    #   dynsym_off          .dynsym
    #   extra_off           extra_bytes (rodata simulation)
    #   sh_off              Section headers (4 sections: NULL, .dynstr, .dynamic, .dynsym)
    e_ehsize = 64
    e_phentsize = 56
    e_phnum = len(pt_load_aligns)
    e_phoff = e_ehsize if e_phnum > 0 else 0

    buf = bytearray(e_ehsize + e_phnum * e_phentsize)

    def append_aligned(blob: bytes, align: int = 8) -> int:
        pad = (-len(buf)) % align
        if pad:
            buf.extend(b"\x00" * pad)
        off = len(buf)
        buf.extend(blob)
        return off

    dynstr_off = append_aligned(bytes(dynstr), 1)
    dynamic_off = append_aligned(dynamic_bytes, 8)
    dynsym_off = append_aligned(dynsym_bytes, 8)
    if extra_bytes:
        append_aligned(extra_bytes, 1)

    e_shentsize = 64
    e_shnum = 4
    pad = (-len(buf)) % 8
    if pad:
        buf.extend(b"\x00" * pad)
    e_shoff = len(buf)
    buf.extend(b"\x00" * (e_shnum * e_shentsize))

    # Write ELF64 header.
    buf[0:4] = b"\x7fELF"
    buf[4] = 2  # ELFCLASS64
    buf[5] = 1  # ELFDATA2LSB
    buf[6] = 1  # EV_CURRENT
    struct.pack_into("<HHI", buf, 16, 3, e_machine, 1)  # ET_DYN, e_machine, EV_CURRENT
    struct.pack_into("<QQQ", buf, 24, 0, e_phoff, e_shoff)
    struct.pack_into("<IHHHHHH", buf, 48, 0, e_ehsize, e_phentsize, e_phnum, e_shentsize, e_shnum, 0)

    # Write PT_LOAD program headers.
    for idx, align in enumerate(pt_load_aligns):
        off = e_phoff + idx * e_phentsize
        struct.pack_into("<IIQQQQQQ", buf, off, 1, 5, 0, 0x10000 * (idx + 1), 0, len(buf), len(buf), align)

    # Write section headers: [0] NULL, [1] .dynstr (SHT_STRTAB=3), [2] .dynamic (SHT_DYNAMIC=6), [3] .dynsym (SHT_DYNSYM=11).
    def write_shdr(index: int, sh_type: int, sh_offset: int, sh_size: int, sh_link: int, sh_entsize: int) -> None:
        off = e_shoff + index * e_shentsize
        struct.pack_into(
            "<IIQQQQIIQQ",
            buf,
            off,
            0,          # sh_name
            sh_type,
            0,          # sh_flags
            0,          # sh_addr
            sh_offset,
            sh_size,
            sh_link,
            0,          # sh_info
            8,          # sh_addralign
            sh_entsize,
        )

    write_shdr(1, 3, dynstr_off, len(dynstr), 0, 0)
    write_shdr(2, 6, dynamic_off, len(dynamic_bytes), 1, 16)
    write_shdr(3, 11, dynsym_off, len(dynsym_bytes), 1, 24)
    return bytes(buf)


def make_jar(entries: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for k, v in entries.items():
            zf.writestr(k, v)
    return buf.getvalue()


class VerifyAarTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="aegon-test-verify-aar-")
        self.tmp = Path(self._tmp.name)
        self.header = self.tmp / "aegon.h"
        self.header.write_text(SYNTH_HEADER, encoding="utf-8")

        # Include legitimate run-together Rust strings to ensure zero false positives.
        legit_rust_strings = b"/proc mounted?/data/local/tmp/dev/random/proc/self/exe/home-dir/src/lib.rs"
        self.base_dsp = make_elf32(164, extra_bytes=b"hvx_skel_ok\x00")
        self.base_entries: dict[str, bytes] = {
            "AndroidManifest.xml": GOOD_MANIFEST.encode("utf-8"),
            "proguard.txt": GOOD_PROGUARD.encode("utf-8"),
            "classes.jar": make_jar({
                "dev/aegoninfer/aegon/AegonNative.class": b"\xca\xfe\xba\xbe",
                "META-INF/dev.aegoninfer.aegon/LICENSE": b"MIT License\n",
            }),
            "jni/arm64-v8a/libaegon.so": make_elf64(
                183,
                soname="libaegon.so",
                needed=("libdl.so", "libm.so", "libc.so"),
                exports=SYNTH_EXPORTS,
                extra_bytes=legit_rust_strings,
            ),
            "jni/arm64-v8a/libaegon_jni.so": make_elf64(
                183,
                needed=("libaegon.so", "liblog.so", "libc.so"),
                exports=("JNI_OnLoad",),
            ),
            "jni/x86_64/libaegon.so": make_elf64(
                62,
                soname="libaegon.so",
                needed=("libdl.so", "libm.so", "libc.so"),
                exports=SYNTH_EXPORTS,
                extra_bytes=legit_rust_strings,
            ),
            "jni/x86_64/libaegon_jni.so": make_elf64(
                62,
                needed=("libaegon.so", "liblog.so", "libc.so"),
                exports=("JNI_OnLoad",),
            ),
            "assets/dsp/libaegon_dsp_skel.so": self.base_dsp,
            "assets/dsp/libaegon_dsp_skel.so.sha256": (
                hashlib.sha256(self.base_dsp).hexdigest() + "  libaegon_dsp_skel.so\n"
            ).encode("utf-8"),
        }

    def tearDown(self):
        self._tmp.cleanup()

    def write_aar(self, name: str, entries: dict[str, bytes]) -> Path:
        path = self.tmp / f"{name}.aar"
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
            for k, v in entries.items():
                zf.writestr(k, v)
        return path

    def run_verify(self, aar: Path, *extra_args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["bash", str(VERIFY_AAR), "--header", str(self.header), *extra_args, str(aar)],
            capture_output=True,
            text=True,
            check=False,
        )

    def assert_fails_with(self, name: str, entries: dict[str, bytes], expected_msg: str) -> None:
        aar = self.write_aar(name, entries)
        res = self.run_verify(aar)
        self.assertNotEqual(res.returncode, 0, f"{name} unexpectedly passed:\n{res.stdout}")
        self.assertNotIn("Traceback", res.stderr, f"{name} raised Python traceback:\n{res.stderr}")
        self.assertIn(expected_msg, res.stderr, f"{name} stderr did not contain {expected_msg!r}:\n{res.stderr}")

    def test_valid_aar_passes_and_self_test_passes(self):
        aar = self.write_aar("good", self.base_entries)
        res = self.run_verify(aar)
        self.assertEqual(res.returncode, 0, f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}")
        self.assertIn("AAR verification PASSED", res.stdout)

        st = self.run_verify(aar, "--self-test")
        self.assertEqual(st.returncode, 0, f"stdout:\n{st.stdout}\nstderr:\n{st.stderr}")
        self.assertIn("verify-aar.sh --self-test PASSED", st.stdout)

    def test_rejects_vendor_sdk_in_aar_and_classes_jar(self):
        e = dict(self.base_entries)
        e["jni/arm64-v8a/libQnnHtp.so"] = e["jni/arm64-v8a/libaegon_jni.so"]
        self.assert_fails_with("vendor_qnn", e, "Forbidden vendor SDK entry in AAR: jni/arm64-v8a/libQnnHtp.so")

        e2 = dict(self.base_entries)
        e2["classes.jar"] = make_jar({
            "META-INF/dev.aegoninfer.aegon/LICENSE": b"MIT\n",
            "com/qualcomm/qti/Vendor.class": b"x",
        })
        self.assert_fails_with("vendor_jar", e2, "Forbidden vendor SDK entry in classes.jar")

    def test_rejects_leaked_rpc_dsp_and_libcxx(self):
        e = dict(self.base_entries)
        e["jni/arm64-v8a/libcdsprpc.so"] = e["jni/arm64-v8a/libaegon_jni.so"]
        self.assert_fails_with("cdsprpc_jni", e, "Forbidden RPC, DSP, or STL library under jni/: jni/arm64-v8a/libcdsprpc.so")

        e2 = dict(self.base_entries)
        e2["assets/libcdsprpc.so"] = b"stub"
        self.assert_fails_with("cdsprpc_assets", e2, "Forbidden bundled FastRPC library in AAR: assets/libcdsprpc.so")

        e3 = dict(self.base_entries)
        e3["jni/arm64-v8a/libaegon_dsp_skel.so"] = self.base_dsp
        self.assert_fails_with("dsp_in_jni", e3, "Forbidden RPC, DSP, or STL library under jni/: jni/arm64-v8a/libaegon_dsp_skel.so")

        e4 = dict(self.base_entries)
        e4["jni/x86_64/libc++_shared.so"] = e4["jni/x86_64/libaegon_jni.so"]
        self.assert_fails_with("libcxx_shared", e4, "Forbidden RPC, DSP, or STL library under jni/: jni/x86_64/libc++_shared.so")

    def test_rejects_unsupported_abi_missing_abi_and_wrong_arch(self):
        e = dict(self.base_entries)
        e["jni/armeabi-v7a/libaegon.so"] = e["jni/arm64-v8a/libaegon.so"]
        self.assert_fails_with("extra_abi", e, "Unsupported ABI or path under jni/: jni/armeabi-v7a/libaegon.so")

        for missing_lib in (
            "jni/arm64-v8a/libaegon.so",
            "jni/arm64-v8a/libaegon_jni.so",
            "jni/x86_64/libaegon.so",
            "jni/x86_64/libaegon_jni.so",
        ):
            with self.subTest(missing=missing_lib):
                em = dict(self.base_entries)
                em.pop(missing_lib)
                self.assert_fails_with("missing", em, f"Missing required native library: {missing_lib}")

        ew = dict(self.base_entries)
        ew["jni/x86_64/libaegon.so"] = ew["jni/arm64-v8a/libaegon.so"]
        self.assert_fails_with("wrong_arch", ew, "jni/x86_64/libaegon.so: expected ELF64 little-endian x86-64")

        e32 = dict(self.base_entries)
        e32["jni/arm64-v8a/libaegon_jni.so"] = make_elf32(40)
        self.assert_fails_with("elf32_jni", e32, "Forbidden ELF32 binary under jni/: jni/arm64-v8a/libaegon_jni.so")

    def test_rejects_missing_or_wrong_soname_and_bad_dt_needed(self):
        for abi, machine in (("arm64-v8a", 183), ("x86_64", 62)):
            with self.subTest(abi=abi):
                e = dict(self.base_entries)
                e[f"jni/{abi}/libaegon.so"] = make_elf64(
                    machine, soname=None, needed=("libc.so",), exports=SYNTH_EXPORTS
                )
                self.assert_fails_with(f"no_soname_{abi}", e, f"jni/{abi}/libaegon.so: expected DT_SONAME 'libaegon.so'")

                e2 = dict(self.base_entries)
                e2[f"jni/{abi}/libaegon_jni.so"] = make_elf64(
                    machine, needed=("/opt/build/libaegon.so", "liblog.so"), exports=("JNI_OnLoad",)
                )
                self.assert_fails_with(f"host_needed_{abi}", e2, f"jni/{abi}/libaegon_jni.so: DT_NEEDED contains host path:")

    def test_rejects_under_16kb_pt_load_alignment(self):
        for path, machine, soname, needed, exports in (
            ("jni/arm64-v8a/libaegon.so", 183, "libaegon.so", ("libc.so",), SYNTH_EXPORTS),
            ("jni/arm64-v8a/libaegon_jni.so", 183, None, ("libaegon.so",), ("JNI_OnLoad",)),
            ("jni/x86_64/libaegon.so", 62, "libaegon.so", ("libc.so",), SYNTH_EXPORTS),
            ("jni/x86_64/libaegon_jni.so", 62, None, ("libaegon.so",), ("JNI_OnLoad",)),
        ):
            with self.subTest(path=path):
                e = dict(self.base_entries)
                e[path] = make_elf64(
                    machine, soname=soname, needed=needed, exports=exports, pt_load_aligns=(16384, 4096)
                )
                self.assert_fails_with("align4k", e, f"{path}: PT_LOAD segment 1 has alignment 4096")

    def test_rejects_build_machine_path_leaks_even_when_run_together(self):
        leaks = [
            b"err" + HOME_PREFIX + b"alice/aegon/src/lib.rs",
            b"err/srv/code/aegon/crates/a.rs",
            b"err/tmp/aegon-target/release/x.rs",
            b"err" + USERS_PREFIX + b"bob/aegon/jni.cpp",
            b"err/root/.cargo/registry/src",
        ]
        for idx, leak in enumerate(leaks):
            with self.subTest(leak=leak):
                e = dict(self.base_entries)
                e["jni/x86_64/libaegon.so"] = e["jni/x86_64/libaegon.so"] + leak
                self.assert_fails_with(f"leak_{idx}", e, "jni/x86_64/libaegon.so: contains build-machine path leak(s):")

        ed = dict(self.base_entries)
        bad_dsp = self.base_dsp + b"str/srv/code/aegon/dsp.c"
        ed["assets/dsp/libaegon_dsp_skel.so"] = bad_dsp
        ed["assets/dsp/libaegon_dsp_skel.so.sha256"] = (
            hashlib.sha256(bad_dsp).hexdigest() + "  libaegon_dsp_skel.so\n"
        ).encode("utf-8")
        self.assert_fails_with("dsp_leak", ed, "assets/dsp/libaegon_dsp_skel.so: contains build-machine path leak(s):")

    def test_rejects_bad_exports_on_either_abi(self):
        for abi, machine in (("arm64-v8a", 183), ("x86_64", 62)):
            with self.subTest(abi=abi):
                e_miss = dict(self.base_entries)
                e_miss[f"jni/{abi}/libaegon.so"] = make_elf64(
                    machine, soname="libaegon.so", needed=("libc.so",), exports=SYNTH_EXPORTS[:-1]
                )
                self.assert_fails_with(
                    f"missing_sym_{abi}", e_miss, f"jni/{abi}/libaegon.so: missing exported aegon_* C ABI symbols"
                )

                e_extra = dict(self.base_entries)
                e_extra[f"jni/{abi}/libaegon.so"] = make_elf64(
                    machine,
                    soname="libaegon.so",
                    needed=("libc.so",),
                    exports=(*SYNTH_EXPORTS, "aegon_undeclared_secret"),
                )
                self.assert_fails_with(
                    f"extra_aegon_{abi}", e_extra, f"jni/{abi}/libaegon.so: exports undeclared aegon_* dynamic symbols"
                )

                e_unexp = dict(self.base_entries)
                e_unexp[f"jni/{abi}/libaegon.so"] = make_elf64(
                    machine,
                    soname="libaegon.so",
                    needed=("libc.so",),
                    exports=(*SYNTH_EXPORTS, "leaked_rust_symbol"),
                )
                self.assert_fails_with(
                    f"unexpected_sym_{abi}", e_unexp, f"jni/{abi}/libaegon.so: exports unexpected dynamic symbols"
                )

    def test_rejects_dsp_missing_mismatch_malformed_and_wrong_arch(self):
        e_miss = dict(self.base_entries)
        e_miss.pop("assets/dsp/libaegon_dsp_skel.so.sha256")
        self.assert_fails_with("dsp_no_sha", e_miss, "Missing required DSP checksum sidecar")

        e_bad = dict(self.base_entries)
        e_bad["assets/dsp/libaegon_dsp_skel.so.sha256"] = ("0" * 64 + "  libaegon_dsp_skel.so\n").encode()
        self.assert_fails_with("dsp_bad_sha", e_bad, "Hexagon DSP SHA-256 mismatch")

        e_fmt = dict(self.base_entries)
        e_fmt["assets/dsp/libaegon_dsp_skel.so.sha256"] = b"not-a-sha\n"
        self.assert_fails_with("dsp_fmt_sha", e_fmt, "Invalid SHA-256 checksum format")

        e_arch = dict(self.base_entries)
        wrong = make_elf32(40)
        e_arch["assets/dsp/libaegon_dsp_skel.so"] = wrong
        e_arch["assets/dsp/libaegon_dsp_skel.so.sha256"] = (
            hashlib.sha256(wrong).hexdigest() + "  libaegon_dsp_skel.so\n"
        ).encode()
        self.assert_fails_with("dsp_wrong_arch", e_arch, "expected ELF32 little-endian Hexagon")

    def test_rejects_manifest_proguard_and_attribution_violations(self):
        e_man = dict(self.base_entries)
        e_man["AndroidManifest.xml"] = GOOD_MANIFEST.replace('required="false"', 'required="true"').encode()
        self.assert_fails_with("manifest_req_true", e_man, "android:required='true'")

        e_pg = dict(self.base_entries)
        e_pg.pop("proguard.txt")
        self.assert_fails_with("no_proguard", e_pg, "Missing proguard.txt")

        e_lic = dict(self.base_entries)
        e_lic["classes.jar"] = make_jar({"dev/aegoninfer/aegon/AegonNative.class": b"\xca\xfe\xba\xbe"})
        self.assert_fails_with("no_license", e_lic, "Missing attribution file in classes.jar: META-INF/dev.aegoninfer.aegon/LICENSE")

        e_empty = dict(self.base_entries)
        e_empty["classes.jar"] = make_jar({"META-INF/dev.aegoninfer.aegon/LICENSE": b"  \n"})
        self.assert_fails_with("empty_license", e_empty, "Empty attribution file in classes.jar: META-INF/dev.aegoninfer.aegon/LICENSE")

        e_notice = dict(self.base_entries)
        e_notice["classes.jar"] = make_jar({
            "META-INF/dev.aegoninfer.aegon/LICENSE": b"MIT\n",
            "META-INF/dev.aegoninfer.aegon/NOTICE": b"\n",
        })
        self.assert_fails_with("empty_notice", e_notice, "Empty attribution file in classes.jar: META-INF/dev.aegoninfer.aegon/NOTICE")


if __name__ == "__main__":
    unittest.main()
