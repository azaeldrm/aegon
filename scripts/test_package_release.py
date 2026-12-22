#!/usr/bin/env python3
"""Unit tests for scripts/package-release.sh using small synthetic ELF inputs.

No network, Gradle, Rust, or LLVM needed; runs in a few seconds.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import struct
import subprocess
import tarfile
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PACKAGE_SCRIPT = ROOT / "scripts" / "package-release.sh"
EXPO_DIR = ROOT / "bindings" / "expo-aegon"


def make_elf64(
    *,
    e_machine: int,
    e_type: int = 3,
    p_align: int = 16384,
    payload: bytes = b"",
) -> bytes:
    """Minimal valid ELF64 little-endian binary with one PT_LOAD segment and optional payload."""
    phoff = 64
    phentsize = 56
    phnum = 1
    header_end = phoff + phentsize * phnum
    total_size = header_end + len(payload)

    buf = bytearray(total_size)
    buf[0:4] = b"\x7fELF"
    buf[4] = 2  # ELFCLASS64
    buf[5] = 1  # ELFDATA2LSB
    buf[6] = 1  # EV_CURRENT
    struct.pack_into("<HHI", buf, 16, e_type, e_machine, 1)
    struct.pack_into("<Q", buf, 32, phoff)
    struct.pack_into("<HHH", buf, 52, 64, phentsize, phnum)

    # PT_LOAD (p_type=1, p_flags=PF_R|PF_X=5)
    struct.pack_into("<IIQQQQQQ", buf, phoff, 1, 5, 0, 0, 0, total_size, total_size, p_align)
    if payload:
        buf[header_end:] = payload
    return bytes(buf)


def make_elf32_hexagon(*, e_machine: int = 164, e_type: int = 3, payload: bytes = b"") -> bytes:
    """Minimal valid ELF32 little-endian Hexagon shared object."""
    buf = bytearray(64 + len(payload))
    buf[0:4] = b"\x7fELF"
    buf[4] = 1  # ELFCLASS32
    buf[5] = 1  # ELFDATA2LSB
    buf[6] = 1  # EV_CURRENT
    struct.pack_into("<HHI", buf, 16, e_type, e_machine, 1)
    if payload:
        buf[64:] = payload
    return bytes(buf)


class PackageReleaseTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="aegon-pkg-test-"))
        self.dist = self.tmp / "dist"
        self.out = self.tmp / "out"
        self.expo_build = self.tmp / "expo-build"
        self.apk = self.tmp / "stub.apk"
        self.aar = self.tmp / "stub.aar"
        self.maven_zip = self.tmp / "stub-maven.zip"

        # Legitimate Android paths run together in Rust .rodata must never trigger false positives.
        legit_rodata = b"mounted?/data/local/tmp/dev/random/proc/self/exe/var/tmp/cache"
        arm64_so = make_elf64(e_machine=183, payload=legit_rodata)
        x86_64_so = make_elf64(e_machine=62, payload=legit_rodata)
        cli_bin = make_elf64(e_machine=183, e_type=3, payload=legit_rodata)
        pack_bin = make_elf64(e_machine=183, e_type=3, payload=legit_rodata)
        dsp_so = make_elf32_hexagon(payload=b"aegon-hvx-v75")
        dsp_sha = hashlib.sha256(dsp_so).hexdigest()

        (self.dist / "lib" / "arm64-v8a").mkdir(parents=True)
        (self.dist / "lib" / "x86_64").mkdir(parents=True)
        (self.dist / "dsp").mkdir(parents=True)
        (self.dist / "include").mkdir(parents=True)

        (self.dist / "lib" / "arm64-v8a" / "libaegon.so").write_bytes(arm64_so)
        (self.dist / "lib" / "x86_64" / "libaegon.so").write_bytes(x86_64_so)
        (self.dist / "dsp" / "libaegon_dsp_skel.so").write_bytes(dsp_so)
        (self.dist / "dsp" / "libaegon_dsp_skel.so.sha256").write_text(
            f"{dsp_sha}  libaegon_dsp_skel.so\n", encoding="utf-8"
        )
        shutil.copy2(ROOT / "include" / "aegon.h", self.dist / "include" / "aegon.h")
        (self.dist / "aegon-cli").write_bytes(cli_bin)
        (self.dist / "aegon-pack").write_bytes(pack_bin)

        self.apk.write_bytes(b"PK\x05\x06" + b"\x00" * 18)
        self.aar.write_bytes(b"PK\x05\x06" + b"\x00" * 18)
        self.maven_zip.write_bytes(b"PK\x05\x06" + b"\x00" * 18)

        self.expo_build.mkdir(parents=True)
        (self.expo_build / "index.js").write_text("exports.ok = true;\n", encoding="utf-8")
        (self.expo_build / "index.d.ts").write_text("export declare const ok: boolean;\n", encoding="utf-8")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def run_package(
        self,
        *,
        version: str = "v0.2.0",
        out_dir: Path | None = None,
        extra_args: list[str] | None = None,
        env_extra: dict[str, str] | None = None,
    ) -> subprocess.CompletedProcess[str]:
        cmd = [
            "bash",
            str(PACKAGE_SCRIPT),
            "--version",
            version,
            "--dist-dir",
            str(self.dist),
            "--apk",
            str(self.apk),
            "--aar",
            str(self.aar),
            "--maven-zip",
            str(self.maven_zip),
            "--expo-build-dir",
            str(self.expo_build),
            "--out",
            str(out_dir or self.out),
            "--no-verify-packages",
        ]
        if extra_args:
            cmd.extend(extra_args)
        env = dict(os.environ)
        env["SOURCE_DATE_EPOCH"] = "1700000000"
        if env_extra:
            env.update(env_extra)
        return subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True)

    def test_good_run_semver_and_clean_tree(self):
        prebuilt_before = (EXPO_DIR / "android" / "prebuilt").exists()
        build_before = (EXPO_DIR / "build").exists()

        res = self.run_package(version="v0.2.0")
        self.assertEqual(res.returncode, 0, f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")

        # Source tree untouched.
        self.assertEqual((EXPO_DIR / "android" / "prebuilt").exists(), prebuilt_before)
        self.assertEqual((EXPO_DIR / "build").exists(), build_before)

        expected_artifacts = [
            "aegon-bench-v0.2.0-arm64.apk",
            "aegon-android-v0.2.0.aar",
            "aegon-android-v0.2.0-maven.zip",
            "aegon-native-android-v0.2.0.tar.gz",
            "expo-aegon-v0.2.0.tgz",
            "aegon-cli-v0.2.0-arm64",
        ]
        for fname in expected_artifacts + ["SHA256SUMS.txt"]:
            self.assertTrue((self.out / fname).is_file(), f"missing {fname}")

        # SHA256SUMS.txt covers all 6 artifacts including expo-aegon-v0.2.0.tgz.
        sums_lines = (self.out / "SHA256SUMS.txt").read_text(encoding="utf-8").strip().splitlines()
        self.assertEqual(len(sums_lines), len(expected_artifacts))
        listed = [line.split()[1] for line in sums_lines]
        self.assertEqual(listed, expected_artifacts)

        # Native tarball has renamed top folder, both ABIs, and DSP .sha256.
        with tarfile.open(self.out / "aegon-native-android-v0.2.0.tar.gz", "r:gz") as tf:
            names = {m.name for m in tf.getmembers() if m.isfile()}
        self.assertEqual(
            names,
            {
                "aegon-native-android-v0.2.0/LICENSE",
                "aegon-native-android-v0.2.0/README-native.txt",
                "aegon-native-android-v0.2.0/bin/aegon-cli",
                "aegon-native-android-v0.2.0/bin/aegon-pack",
                "aegon-native-android-v0.2.0/dsp/libaegon_dsp_skel.so",
                "aegon-native-android-v0.2.0/dsp/libaegon_dsp_skel.so.sha256",
                "aegon-native-android-v0.2.0/include/aegon.h",
                "aegon-native-android-v0.2.0/lib/arm64-v8a/libaegon.so",
                "aegon-native-android-v0.2.0/lib/x86_64/libaegon.so",
            },
        )

        # Expo tarball has version 0.2.0, LICENSE, built JS, prebuilt binaries, and no stray files.
        with tarfile.open(self.out / "expo-aegon-v0.2.0.tgz", "r:gz") as tf:
            expo_names = {m.name for m in tf.getmembers() if m.isfile()}
            pkg = json.loads(tf.extractfile("package/package.json").read().decode("utf-8"))
        self.assertEqual(pkg["version"], "0.2.0")
        for req in (
            "package/LICENSE",
            "package/build/index.js",
            "package/build/index.d.ts",
            "package/android/gradle/aegon-native.gradle",
            "package/android/prebuilt/lib/arm64-v8a/libaegon.so",
            "package/android/prebuilt/lib/x86_64/libaegon.so",
            "package/android/prebuilt/dsp/libaegon_dsp_skel.so",
            "package/android/prebuilt/dsp/libaegon_dsp_skel.so.sha256",
            "package/android/prebuilt/include/aegon.h",
        ):
            self.assertIn(req, expo_names)
        for name in expo_names:
            self.assertFalse(name.startswith("package/node_modules/"), name)
            self.assertFalse(name.startswith("package/scripts/"), name)
            self.assertNotIn(".test.", name)

    def test_non_semver_dev_label_uses_0_0_0_prerelease_in_npm(self):
        res = self.run_package(version="dev-abc1234")
        self.assertEqual(res.returncode, 0, res.stderr)
        tgz = self.out / "expo-aegon-dev-abc1234.tgz"
        self.assertTrue(tgz.is_file())
        self.assertTrue((self.out / "aegon-native-android-dev-abc1234.tar.gz").is_file())
        with tarfile.open(tgz, "r:gz") as tf:
            pkg = json.loads(tf.extractfile("package/package.json").read().decode("utf-8"))
        self.assertEqual(pkg["version"], "0.0.0-dev-abc1234")

    def test_deterministic_tarballs(self):
        out1 = self.tmp / "det1"
        out2 = self.tmp / "det2"
        r1 = self.run_package(version="v0.2.0", out_dir=out1)
        r2 = self.run_package(version="v0.2.0", out_dir=out2)
        self.assertEqual(r1.returncode, 0, r1.stderr)
        self.assertEqual(r2.returncode, 0, r2.stderr)
        for name in ("aegon-native-android-v0.2.0.tar.gz", "expo-aegon-v0.2.0.tgz", "SHA256SUMS.txt"):
            self.assertEqual((out1 / name).read_bytes(), (out2 / name).read_bytes(), name)

    def test_missing_abi_fails(self):
        for rel in ("lib/x86_64/libaegon.so", "lib/arm64-v8a/libaegon.so"):
            with self.subTest(rel=rel):
                target = self.dist / rel
                saved = target.read_bytes()
                try:
                    target.unlink()
                    res = self.run_package(out_dir=self.tmp / f"out-miss-{rel.replace('/', '_')}")
                    self.assertNotEqual(res.returncode, 0)
                    self.assertIn("Required file not found", res.stderr)
                finally:
                    target.write_bytes(saved)

    def test_wrong_elf_fails(self):
        cases = [
            ("lib/x86_64/libaegon.so", make_elf64(e_machine=183), "machine=62"),
            ("lib/arm64-v8a/libaegon.so", make_elf64(e_machine=62), "machine=183"),
            ("dsp/libaegon_dsp_skel.so", make_elf64(e_machine=183), "ELF32"),
        ]
        for rel, bad_bytes, expected_err in cases:
            with self.subTest(rel=rel):
                target = self.dist / rel
                saved = target.read_bytes()
                sha_path = self.dist / "dsp" / "libaegon_dsp_skel.so.sha256"
                saved_sha = sha_path.read_text(encoding="utf-8")
                try:
                    target.write_bytes(bad_bytes)
                    if rel.startswith("dsp/"):
                        sha_path.write_text(
                            f"{hashlib.sha256(bad_bytes).hexdigest()}  libaegon_dsp_skel.so\n",
                            encoding="utf-8",
                        )
                    res = self.run_package(out_dir=self.tmp / f"out-elf-{rel.replace('/', '_')}")
                    self.assertNotEqual(res.returncode, 0)
                    self.assertIn(expected_err, res.stderr)
                finally:
                    target.write_bytes(saved)
                    sha_path.write_text(saved_sha, encoding="utf-8")

    def test_bad_dsp_hash_fails(self):
        sha_path = self.dist / "dsp" / "libaegon_dsp_skel.so.sha256"
        saved = sha_path.read_text(encoding="utf-8")
        try:
            sha_path.write_text("0" * 64 + "  libaegon_dsp_skel.so\n", encoding="utf-8")
            r_mismatch = self.run_package(out_dir=self.tmp / "out-bad-sha")
            self.assertNotEqual(r_mismatch.returncode, 0)
            self.assertIn("SHA-256 mismatch", r_mismatch.stderr)

            sha_path.write_text("not-a-valid-hash\n", encoding="utf-8")
            r_malformed = self.run_package(out_dir=self.tmp / "out-malformed-sha")
            self.assertNotEqual(r_malformed.returncode, 0)
            self.assertIn("malformed SHA-256", r_malformed.stderr)
        finally:
            sha_path.write_text(saved, encoding="utf-8")

    def test_4kb_alignment_fails(self):
        for rel, mach in (("lib/arm64-v8a/libaegon.so", 183), ("lib/x86_64/libaegon.so", 62)):
            with self.subTest(rel=rel):
                target = self.dist / rel
                saved = target.read_bytes()
                try:
                    target.write_bytes(make_elf64(e_machine=mach, p_align=4096))
                    res = self.run_package(out_dir=self.tmp / f"out-4kb-{mach}")
                    self.assertNotEqual(res.returncode, 0)
                    self.assertIn("16384", res.stderr)
                finally:
                    target.write_bytes(saved)

    def test_path_leak_fails(self):
        # Built from fragments so this test file does not trip repo_policy portable-paths.
        leaks = [
            b"panic:/" + b"home/alice/aegon/src/lib.rs",
            b"err/" + b"srv/code/aegon/crates/aegon-abi",
            b"foo/" + b"tmp/aegon-target/release/libaegon.so",
            b"bar/" + b"Users/bob/src/aegon",
            b"baz/" + b"root/.cargo/registry",
        ]
        target = self.dist / "lib" / "arm64-v8a" / "libaegon.so"
        saved = target.read_bytes()
        try:
            for idx, leak in enumerate(leaks):
                with self.subTest(leak=leak):
                    target.write_bytes(make_elf64(e_machine=183, payload=leak))
                    res = self.run_package(out_dir=self.tmp / f"out-leak-{idx}")
                    self.assertNotEqual(res.returncode, 0, f"expected leak rejection for {leak!r}")
                    self.assertIn("path leak", res.stderr)
        finally:
            target.write_bytes(saved)


if __name__ == "__main__":
    unittest.main()
