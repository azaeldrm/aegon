from __future__ import annotations

from policy.testing import PolicyTest

HOME = "/" + "home/"
GRADLEW_STOP_CMD = "./gradlew --st" + "op"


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


class Catalog(PolicyTest):
    def test_catches_hand_edit(self):
        path = "bindings/expo-aegon/src/catalog.ts"
        self.assertCaught("catalog", self.edit(path, "    tier: 'S',", "    tier: 'M',"), "out of date")


class SingleHomes(PolicyTest):
    def test_catches_duplicate_python_def_and_class(self):
        self.assertCaught("single-homes", {"scripts/dup.py": b"def line_of(text, pos):\n    return 0\n"}, "line_of belongs in scripts/policy/repo.py")
        self.assertCaught("single-homes", {"scripts/dup.py": b"class Repo:\n    pass\n"}, "Repo belongs in scripts/policy/repo.py")
        self.assertCaught("single-homes", {"scripts/dup.py": b"def split_passes(sizes, limit):\n    return []\n"}, "split_passes belongs in scripts/lib/calibration.py")
        self.assertCaught("single-homes", {"scripts/dup.py": b"def load_script(name, path):\n    return None\n"}, "load_script belongs in scripts/lib/loader.py")

    def test_catches_duplicate_module_constant(self):
        for body in (b"TOOLS = []\n", b"TOOLS: list[object] = []\n", b"SYSTEM_PROMPTS = ()\n"):
            with self.subTest(body=body):
                self.assertCaught("single-homes", {"scripts/dup.py": body}, "belongs in scripts/lib/calibration.py")
        self.assertCaught(
            "single-homes",
            self.edit("scripts/lib/calibration.py", "TOOL_RESULTS = ", "RESULTS = "),
            "no longer defines TOOL_RESULTS",
        )
        self.assertClean(
            "single-homes",
            {
                "scripts/ok.py": b"from lib.calibration import TOOLS\ndef f():\n    TOOLS = []\n    return TOOLS\n",
            },
        )

    def test_catches_duplicate_embedded_python_in_shell(self):
        script = b"#!/usr/bin/env bash\npython3 - <<'EOF'\ndef evaluate(expr, names):\n    return 0\nEOF\n"
        self.assertCaught("single-homes", {"scripts/dup.sh": script}, "evaluate belongs in scripts/policy/repo.py")

    def test_catches_duplicate_shell_function(self):
        for body in (b"require_opt_arg() {\n  echo x\n}\n", b"function require_opt_arg {\n  echo x\n}\n"):
            with self.subTest(body=body):
                self.assertCaught("single-homes", {"bindings/dup.sh": body}, "require_opt_arg belongs in scripts/lib/cli.sh")
        self.assertClean("single-homes", {"scripts/ok.sh": b"# require_opt_arg() {}\nrequire_opt_arg x\n"})

    def test_catches_duplicate_elf_and_test_artifacts(self):
        self.assertCaught(
            "single-homes",
            {"scripts/dup.py": b"def parse_elf64_pt_loads(elf):\n    return []\n"},
            "parse_elf64_pt_loads belongs in scripts/lib/elf.py",
        )
        self.assertCaught(
            "single-homes",
            {"scripts/dup.py": b"def make_elf64():\n    return b''\n"},
            "make_elf64 belongs in scripts/lib/test_artifacts.py",
        )
        self.assertCaught(
            "single-homes",
            {"scripts/dup.sh": b"#!/usr/bin/env bash\npython3 - <<'EOF'\ndef write_zip(path, entries):\n    return path\nEOF\n"},
            "write_zip belongs in scripts/lib/test_artifacts.py",
        )
        self.assertCaught(
            "single-homes",
            self.edit("scripts/lib/elf.py", "BUILD_PATH_RE = ", "PATH_RE = "),
            "no longer defines BUILD_PATH_RE",
        )

    def test_catches_missing_home_or_removed_helper(self):
        self.assertCaught("single-homes", {"scripts/policy/repo.py": None}, "scripts/policy/repo.py: missing")
        self.assertCaught(
            "single-homes",
            self.edit("scripts/policy/repo.py", "def line_of(", "def line_number("),
            "no longer defines line_of",
        )

    def test_allows_calls_comments_and_strings(self):
        self.assertClean(
            "single-homes",
            {
                "scripts/ok.py": b'x = "def line_of(a, b):"\ny = line_of(x, 0)\n',
                "scripts/ok.sh": b"#!/usr/bin/env bash\n# def line_of(a, b):\necho ok\n",
            },
        )
