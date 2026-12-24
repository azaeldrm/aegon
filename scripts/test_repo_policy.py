#!/usr/bin/env python3
"""Tests for scripts/repo_policy.py: the repository passes, and each check catches a violation.

Violations are laid over the real tree in memory, so nothing on disk changes.
"""

from __future__ import annotations

import contextlib
import io
import subprocess
import tempfile
import unittest
from pathlib import Path

import repo_policy as policy

VK_BUILD, PROBE_BUILD = policy.SHADER_BUILDS
BINDING_HEADER = policy.HEADER_COPIES[0]
# Built from parts, so this file does not trip the checks it tests.
HOME = "/" + "home/"
GRADLEW_STOP_CMD = "./gradlew --st" + "op"


class OverlayOnly(policy.Repo):
    """Just the overlay. For the checks that read each file on its own: rescanning the whole tree
    in every test is slow, and RealRepository already shows the rest is clean."""

    def files(self):
        return sorted(p for p, data in self.overlay.items() if data is not None)

    packaging_files = files


PER_FILE_CHECKS = {"vendor-sdks", "hmx", "gradle-no-stop"}


class PolicyTest(unittest.TestCase):
    def setUp(self):
        self.real = policy.Repo()

    def edit(self, path, old, new):
        """An overlay entry: `path` with the first `old` replaced. Fails if `old` is gone."""
        text = self.real.read(path)
        self.assertIsNotNone(text, path)
        self.assertIn(old, text, f"{path} changed: update this test")
        return {path: text.replace(old, new, 1).encode()}

    def append(self, path, text):
        return {path: self.real.read_bytes(path) + text.encode()}

    def violations(self, check, overlay):
        repo = OverlayOnly if check in PER_FILE_CHECKS else policy.Repo
        return policy.CHECKS[check](repo(policy.ROOT, overlay))

    def assertCaught(self, check, overlay, expected):
        found = self.violations(check, overlay)
        self.assertTrue(any(expected in v for v in found), f"{check}: no {expected!r} in {found}")

    def assertClean(self, check, overlay):
        self.assertEqual(self.violations(check, overlay), [])

    def shader(self, stem):
        return next(f for f in self.real.files() if f.endswith(f"/{stem}.comp"))


class RealRepository(PolicyTest):
    def test_every_check_passes(self):
        for name, check in policy.CHECKS.items():
            with self.subTest(name):
                self.assertEqual(check(self.real), [])


class VendorSdks(PolicyTest):
    def test_files(self):
        for path in (
            "apps/aegon-bench/app/libs/vendor.aar",
            "apps/aegon-bench/app/src/main/jniLibs/arm64-v8a/libcdsprpc.so",
            "android/aegon-sdk/aegon-android/src/main/jniLibs/arm64-v8a/libQnnHtp.so",
            "bindings/expo-aegon/android/libs/libSNPE.so",
            "crates/aegon-hexagon/hexagon_sdk/incs/version.txt",
            "dsp/aegon_dsp/qaic/stub.c",
        ):
            with self.subTest(path):
                self.assertCaught("vendor-sdks", {path: b"x"}, f"{path}: vendor SDK file")

    def test_prebuilt_binary(self):
        self.assertCaught("vendor-sdks", {"dsp/aegon_dsp/kernels.a": b"x"}, "prebuilt binary")

    def test_references(self):
        gradle = "apps/aegon-bench/app/build.gradle.kts"
        for path, line in (
            (gradle, 'implementation("com.qualcomm.qti:qnn-runtime:2.0")'),
            (gradle, 'implementation("com.google.ai.edge.litert:litert:1.0")'),
            ("bindings/expo-aegon/android/build.gradle", "implementation 'com.qualcomm.qti:snpe-release:2.0'"),
            ("dsp/aegon_dsp/step_link.inc", "#include <HAP_farf.h>"),
            ("dsp/aegon_dsp/step_link.inc", '#include "qurt_thread.h"'),
            ("crates/aegon-hexagon/src/lib.rs", 'const X: &str = "libQnnHtp.so";'),
            ("crates/aegon-hexagon/src/lib.rs", 'const X: &str = env!("HEXAGON_SDK_ROOT");'),
        ):
            with self.subTest(line):
                self.assertCaught("vendor-sdks", self.append(path, f"\n{line}\n"), f"{path}:")

    def test_comments_may_name_what_we_avoid(self):
        self.assertClean("vendor-sdks", self.append("dsp/aegon_dsp/step_link.inc", "\n// No QNN, no qaic.\n"))


class Hmx(PolicyTest):
    INC = "dsp/aegon_dsp/hmx_test.inc"
    SOURCES = "// HMX provenance: Qualcomm 80-N2040-62 (public manual), LLVM (Apache-2.0)\n"

    def test_clean_room_hmx_is_allowed(self):
        for code in (
            "#include <hmx_hexagon_protos.h>",
            'asm("mxmem(%0,%1):after.hf = acc");',
            "Q6_mxclracc_hf();",
        ):
            with self.subTest(code):
                self.assertClean("hmx", {self.INC: (self.SOURCES + code + "\n").encode()})
        user = b'#include "hmx_test.inc"\nint r = compute_resource_hmx_lock(c);\n'
        self.assertClean("hmx", {self.INC: b"", "dsp/aegon_dsp/user.c": user})

    def test_hmx_must_name_its_sources(self):
        for code in ('asm("mxclracc.hf");', 'asm("cvt.ub = acc(r2)");', "Q6_mxclracc_hf();"):
            with self.subTest(code):
                self.assertCaught("hmx", {self.INC: code.encode()}, "provenance")

    def test_hmx_stays_in_dsp(self):
        code = (self.SOURCES + 'const S: &str = "mxmem(r0,r1)=acc";\n').encode()
        self.assertCaught("hmx", {"crates/aegon-hexagon/src/hmx.rs": code}, "outside dsp/")

    def test_unlicensed_and_sdk_hmx(self):
        for code in (
            '#include "hmx-utils.h"',
            '#include "hmx_utils.h"',
            'const char *from = "haozixu/htp-ops-lib";',
            "#include <hexagon_hmx_protos.h>",
            '#include "hmx-ops.h"',
        ):
            with self.subTest(code):
                self.assertCaught("hmx", {self.INC: (self.SOURCES + code + "\n").encode()}, self.INC)
        for path in ("dsp/aegon_dsp/hmx-utils.h", "dsp/third_party/htp-ops-lib/ops.c"):
            with self.subTest(path):
                self.assertCaught("hmx", {path: b""}, "unlicensed HMX file")

    def test_comments_may_name_what_we_avoid(self):
        self.assertClean("hmx", self.append("dsp/aegon_dsp/q2_hvx.inc", "\n/* no hmx-utils.h, no mxmem here */\n"))


class CargoLock(PolicyTest):
    def test_external_crate(self):
        source = "registry+https://github.com/rust-lang/crates.io-index"
        entry = f'\n[[package]]\nname = "libc"\nversion = "0.2.1"\nsource = "{source}"\n'
        self.assertCaught("cargo-lock", self.append("Cargo.lock", entry), "external dependency libc")

    def test_registry_crate_with_our_prefix(self):
        self.assertCaught(
            "cargo-lock", self.append("Cargo.lock", '\n[[package]]\nname = "aegon-evil"\nversion = "1.0.0"\n'),
            "external dependency aegon-evil",
        )

    def test_missing_crate(self):
        self.assertCaught(
            "cargo-lock", self.edit("Cargo.lock", 'name = "aegon-cpu"', 'name = "aegon-gpu"'), "aegon-cpu is missing"
        )


class CAbi(PolicyTest):
    LIB = "crates/aegon-abi/src/lib.rs"

    def test_header_copies(self):
        self.assertCaught("c-abi", self.append(BINDING_HEADER, "\n"), f"{BINDING_HEADER}: differs")
        self.assertCaught("c-abi", {BINDING_HEADER: None}, f"{BINDING_HEADER}: missing copy")
        synced = "android/aegon-sdk/aegon-android/src/main/cpp/prebuilt/include/aegon.h"
        self.assertCaught("c-abi", {synced: b"stale"}, f"{synced}: differs")

    def test_declared_but_not_exported(self):
        header = self.append(policy.HEADER, "\nint aegon_ghost(void);\n")
        overlay = {**header, BINDING_HEADER: header[policy.HEADER]}
        self.assertCaught("c-abi", overlay, "aegon_ghost has no export")

    def test_exported_but_not_declared(self):
        fn = '\n#[unsafe(no_mangle)]\npub extern "C" fn aegon_ghost() {}\n'
        self.assertCaught("c-abi", self.append(self.LIB, fn), "aegon_ghost is not declared")
        # The same in another module: exports may move out of lib.rs.
        self.assertCaught("c-abi", {"crates/aegon-abi/src/extra/x.rs": fn.encode()}, "aegon_ghost is not declared")

    def test_export_loses_no_mangle(self):
        self.assertCaught("c-abi", self.edit(self.LIB, "no_mangle", "inline"), "must be #[no_mangle] pub")

    def test_commented_out_declaration_does_not_count(self):
        header = self.append(policy.HEADER, "\n/* int aegon_ghost(void); */\n// int aegon_ghost(void);\n")
        copies = {
            f: header[policy.HEADER]
            for f in (*self.real.files(), *self.real.packaging_files(), BINDING_HEADER)
            if f.endswith("/aegon.h")
        }
        self.assertClean("c-abi", {**header, **copies})


class Packaging(PolicyTest):
    def test_dsp_library_in_jnilibs(self):
        for app in ("apps/aegon-bench/app", "bindings/expo-aegon/android", "android/aegon-sdk/aegon-android"):
            path = f"{app}/src/main/jniLibs/arm64-v8a/libaegon_dsp_skel.so"
            with self.subTest(app):
                self.assertCaught("packaging", {path: b"\x7fELF"}, f"{path}: Hexagon ELF32")

    def test_manifest(self):
        m = policy.BENCH_MANIFEST
        self.assertCaught(
            "packaging", self.edit(m, 'extractNativeLibs="true"', 'extractNativeLibs="false"'), "extractNativeLibs"
        )
        self.assertCaught("packaging", self.edit(m, "libcdsprpc.so", "libother.so"), "libcdsprpc.so")
        self.assertCaught("packaging", self.edit(m, "</manifest>", ""), "not valid XML")
        self.assertCaught("packaging", {m: None}, "missing")

    def test_commented_out_manifest_entry_does_not_count(self):
        text = self.real.read(policy.BENCH_MANIFEST)
        start = text.index("<uses-native-library")
        end = text.index("/>", start) + 2
        commented = f"{text[:start]}<!-- {text[start:end]} -->{text[end:]}"
        self.assertCaught("packaging", {policy.BENCH_MANIFEST: commented.encode()}, "uses-native-library")


class Shaders(PolicyTest):
    DP4A = "vk_q4_gemm_dp4a"

    def test_unregistered(self):
        path = "shaders/vk_new.comp"
        self.assertCaught("shaders", {path: b"void main() {}"}, f"{path}: not registered")

    def test_outside_the_shader_folder(self):
        for path in ("crates/aegon-vulkan/shaders/vk_new.comp", "shaders/sub/vk_new.comp"):
            with self.subTest(path):
                self.assertCaught("shaders", {path: b"void main() {}"}, f"{path}: shaders belong in shaders/")

    def test_registration_commented_out(self):
        self.assertCaught("shaders", self.edit(VK_BUILD, '"vk_rmsnorm",', '// "vk_rmsnorm",'), "vk_rmsnorm.comp: not reg")
        self.assertCaught("shaders", self.edit(PROBE_BUILD, '"probe_bw", ', ""), "probe_bw.comp: not registered")

    def test_registered_without_a_file(self):
        self.assertCaught("shaders", {self.shader("vk_rmsnorm"): None}, "there is no vk_rmsnorm.comp")

    def test_same_name_twice(self):
        self.assertCaught("shaders", {"crates/aegon-vulkan/shaders/vk_rmsnorm.comp": b""}, "same shader name")

    def test_dp4a_function(self):
        path = self.shader(self.DP4A)
        for old, new in (
            ("int aegon_sdot4_acc(uint", "int sdot4_acc(uint"),
            ("int aegon_sdot4_acc(uint", "int aegon_sdot4_acc(int"),
            ("int aegon_sdot4_acc(uint", "// int aegon_sdot4_acc(uint"),
        ):
            with self.subTest(new):
                self.assertCaught("shaders", self.edit(path, old, new), f"{path}: DP4A shader without")

    def test_dp4a_shader_in_the_wrong_list(self):
        moved = self.edit(VK_BUILD, f'"{self.DP4A}",', "")
        moved = {VK_BUILD: moved[VK_BUILD].replace(b'"vk_rmsnorm",', f'"vk_rmsnorm", "{self.DP4A}",'.encode(), 1)}
        self.assertCaught("shaders", moved, "missing from the DP4A list")


class PortablePaths(PolicyTest):
    def test_home_folder(self):
        for path in ("scripts/new.sh", "docs/new.md", "crates/aegon-core/src/new.rs"):
            with self.subTest(path):
                self.assertCaught("portable-paths", {path: f"\ncd {HOME}someone/x\n".encode()}, f"{path}:2: hardcoded")

    def test_placeholder_and_benchmark_log(self):
        self.assertClean("portable-paths", {"docs/new.md": f"{HOME}<user>/x".encode()})
        self.assertClean("portable-paths", self.append("BENCHMARKS.md", f"\n{HOME}someone/x\n"))


class IgnoreFiles(PolicyTest):
    def test_uncovered_output(self):
        # With the rule gone, the message names a sample path that ends in the same folder.
        for rule in ("build/", ".gradle/", ".kotlin/", ".cxx/", "/.local/"):
            with self.subTest(rule):
                overlay = self.edit(".gitignore", f"\n{rule}\n", "\n")
                self.assertCaught("ignore-files", overlay, f"{rule.strip('/')}/")

    def test_missing_files(self):
        self.assertCaught("ignore-files", {".ignore": None}, ".ignore: missing")
        self.assertCaught("ignore-files", {".gitignore": None}, ".gitignore: missing")

    def test_rule_that_hides_source(self):
        self.assertCaught("ignore-files", self.append(".gitignore", "\n*.comp\n"), "matches the source file")
        for rule, hidden in (("/dsp/", "dsp/"), ("*.md", "AGENTS.md"), ("gen.py", "server-templates/gen.py")):
            with self.subTest(rule):
                self.assertCaught("ignore-files", self.append(".ignore", f"\n{rule}\n"), hidden)


class AgentFiles(PolicyTest):
    def test_only_agents_md(self):
        self.assertCaught("agent-files", {"CLAUDE.md": b"@AGENTS.md\n"}, "CLAUDE.md: use AGENTS.md")
        self.assertCaught("agent-files", {"crates/aegon-core/CLAUDE.md": b""}, "use AGENTS.md")
        self.assertCaught("agent-files", {"AGENTS.md": None}, "AGENTS.md: missing")


class GradleNoStop(PolicyTest):
    def test_catches_stop_in_scripts_and_workflows(self):
        for path in (
            "scripts/build-apk.sh",
            "scripts/build-aar.sh",
            "bindings/expo-aegon/scripts/sync-libs.sh",
            ".github/workflows/release-apk.yml",
        ):
            with self.subTest(path):
                self.assertCaught("gradle-no-stop", {path: f"\n{GRADLEW_STOP_CMD}\n".encode()}, f"{path}:2: forbidden")

    def test_allows_no_daemon_and_comments(self):
        self.assertClean(
            "gradle-no-stop",
            {
                "scripts/build-apk.sh": f"# never run {GRADLEW_STOP_CMD}\n./gradlew --no-daemon assembleRelease\n".encode(),
                ".github/workflows/release-apk.yml": f"# avoid {GRADLEW_STOP_CMD}\nrun: ./gradlew --no-daemon build\n".encode(),
            },
        )


class CommandLine(unittest.TestCase):
    def run_main(self, *args):
        with contextlib.redirect_stdout(io.StringIO()) as out:
            code = policy.main(list(args))
        return code, out.getvalue()

    def test_passes_here(self):
        code, out = self.run_main()
        self.assertEqual(code, 0, out)

    def test_fails_on_a_bad_tree_on_disk(self):
        """A repository with nothing in it but gitignored vendor files and a symlink."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            subprocess.run(["git", "init", "-q", tmp], check=True)
            (root / ".gitignore").write_text("*.so\n")
            libs = root / "apps/x/src/main/jniLibs/arm64-v8a"
            libs.mkdir(parents=True)
            (libs / "libaegon_dsp_skel.so").write_bytes(b"\x7fELF")
            (libs / "libcdsprpc.so").write_bytes(b"\x7fELF")
            (root / "link").symlink_to(".gitignore")
            code, out = self.run_main("--root", tmp)
        self.assertEqual(code, 1)
        self.assertIn("libcdsprpc.so: vendor SDK file", out)
        self.assertIn("libaegon_dsp_skel.so: Hexagon ELF32 library under jniLibs", out)
        self.assertIn("link: symlink", out)


if __name__ == "__main__":
    unittest.main()
