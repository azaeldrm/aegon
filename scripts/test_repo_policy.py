#!/usr/bin/env python3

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
HOME = "/" + "home/"
GRADLEW_STOP_CMD = "./gradlew --st" + "op"


class OverlayOnly(policy.Repo):
    def files(self):
        return sorted(p for p, data in self.overlay.items() if data is not None)

    packaging_files = files


PER_FILE_CHECKS = {"vendor-sdks", "hmx", "gradle-no-stop", "comments"}


class PolicyTest(unittest.TestCase):
    def setUp(self):
        self.real = policy.Repo()

    def edit(self, path, old, new):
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


class Lexer(unittest.TestCase):
    CASES = (
        ("a.rs", 'let s = r#"// no "/* no */"#; // yes\n', ["// yes"]),
        ("a.rs", "let c = '\"'; fn f<'a>(x: &'a str) {} /* a /* b */ c */ let e = '\\''; // y", ["/* a /* b */ c */", "// y"]),
        ("a.rs", 'let s = br##"a"# // no"##; let b = b\'"\'; //! x\n', ["//! x"]),
        ("a.c", 'char *s = "http://x"; char c = \'"\'; // y \\\n more\nint x;', ["// y \\\n more"]),
        ("a.comp", "#define A 1 // y\nfloat f = 1.0 / 2.0; /* z */", ["// y", "/* z */"]),
        ("a.cpp", 'auto s = R"x(// no )" )x"; int n = 1\'000\'000; // y', ["// y"]),
        ("a.kt", 'val s = "a ${f("// no") /* y */} // no"; val r = """ // no "q" ${ x // z\n }"""', ["/* y */", "// z"]),
        ("a.dart", "final s = 'a // no ${f(\"// no\") /* y */} /* no */'; /* p /* q */ r */ // z\n", ["/* y */", "/* p /* q */ r */", "// z"]),
        ("a.dart", "final a = r'// no ${ /* no */ }'; final b = r'''// no\n/* no */'''; final c = '''' // no ${x // y\n}''';", ["// y"]),
        ("a.dart", 'final a = r"// no"; final b = r"""/* no */"""; final c = "\\${ /* no */ }"; // y\n', ["// y"]),
        ("a.ts", 'const r = /[/*"]\\/\\/x/g; const q = a / b / c; // y', ["// y"]),
        ("a.ts", "const t = `// no ${g(`/* no */`) /* y */} http://x`;", ["/* y */"]),
        ("a.gradle", "def a = 'x//no'; def b = \"${c /* y */}//no\" // z", ["/* y */", "// z"]),
        ("a.py", 's = "# no"\nx = f"{a!r} # no" # y\n', ["# y"]),
        ("a.sh", "#!/bin/sh\necho ${#v} $# '# no' a#b # y\ncat <<EOF # z\n# no\nEOF\n", ["# y", "# z"]),
        ("a.sh", 'n=$(( 1 << 2 )) # y\nx="$(echo "a" # z\n)"\ncat <<< "x" # w\n', ["# y", "# z", "# w"]),
        ("a.yml", 'a: "x # no" # y\nurl: http://x#no\nb:\n  run: |\n    # z\n    echo "# no"\nc: |\n  # no\n', ["# y", "# z"]),
        ("a.toml", 'a = "# no" # y\nb = """\n# no\n"""\n', ["# y"]),
        ("CMakeLists.txt", 'set(a "# no") # y\n#[[ b\n c ]] add()', ["# y", "#[[ b\n c ]]"]),
        ("a.css", "a { b: url(data:x/*no*/) } /* y */", ["/* y */"]),
    )

    def test_comments_are_told_from_strings(self):
        for path, text, expected in self.CASES:
            with self.subTest(path=path, text=text):
                found = [text[t.start : t.end] for t in policy.tokens(path, text) if t.kind == policy.COMMENT]
                self.assertEqual(found, expected)

    def test_blanking_keeps_every_offset(self):
        for path, text, _ in self.CASES:
            with self.subTest(path=path, text=text):
                code = policy.strip_comments(path, text)
                self.assertEqual(len(code), len(text))
                self.assertEqual(code.count("\n"), text.count("\n"))


class Comments(PolicyTest):
    KT = "android/aegon-sdk/aegon-android/src/main/java/dev/aegoninfer/aegon/PolicySample.kt"
    TS = "bindings/expo-aegon/src/policySample.ts"
    DART = "bindings/flutter/aegon_flutter/lib/src/policy_sample.dart"
    RS = "crates/aegon-core/src/policy_sample.rs"

    def caught(self, path, text, expected):
        self.assertCaught("comments", {path: text.encode()}, expected)

    def clean(self, path, text):
        self.assertClean("comments", {path: text.encode()})

    def test_comments_are_rejected_in_every_language(self):
        for path, text in (
            (self.RS, "fn a() {} // note\n"),
            (self.RS, "/// Docs.\nfn a() {}\n"),
            (self.RS, "//! Docs.\nfn a() {}\n"),
            (self.RS, "/* a /* b */ c */ fn a() {}\n"),
            ("dsp/aegon_dsp/sample.inc", "int a; /* note */\n"),
            ("shaders/vk_sample.comp", "void main() {} // note\n"),
            ("apps/aegon-bench/app/src/main/java/dev/aegon/chat/S.kt", "/** Docs. */\nclass S\n"),
            ("apps/aegon-bench/app/src/main/cpp/s.cpp", "int a; // note\n"),
            ("apps/aegon-bench/app/build.gradle.kts", "// note\n"),
            ("bindings/expo-aegon/android/build.gradle", "// note\n"),
            ("bindings/expo-aegon/plugin/s.js", "/** Docs. */\nmodule.exports = 1;\n"),
            ("bindings/flutter/aegon_flutter/test/s_test.dart", "/// Docs.\nvoid main() {}\n"),
            ("bindings/flutter/aegon_flutter/example/lib/main.dart", "// note\nvoid main() {}\n"),
            ("bindings/flutter/aegon_flutter/android/src/main/kotlin/dev/aegoninfer/aegon/flutter/S.kt", "/** Docs. */\nclass S\n"),
            ("site/tools/s.mjs", "const a = 1; // note\n"),
            ("site/s.css", "/* note */\n"),
            ("site/s.html", "<!-- note -->\n"),
            ("scripts/s.sh", "#!/bin/sh\necho hi # note\n"),
            ("scripts/s.py", "x = 1  # note\n"),
            ("s.toml", "a = 1 # note\n"),
            (".github/workflows/s.yml", "a: 1 # note\n"),
            (".github/workflows/s.yml", "a:\n  run: |\n    # note\n    true\n"),
            ("apps/aegon-bench/app/rules.pro", "# note\n"),
        ):
            with self.subTest(path=path, text=text):
                self.caught(path, text, f"{path}:")

    def test_docstrings_and_doc_attributes_are_rejected(self):
        for text in ('"""Docs."""\n', 'def f():\n    """Docs."""\n', 'class A:\n    """Docs."""\n'):
            with self.subTest(text):
                self.caught("scripts/s.py", text, "docstring in internal code")
        self.caught(self.RS, '#[doc = "Docs."]\nfn a() {}\n', "doc attribute")
        self.clean(self.RS, '#[doc(hidden)]\nfn a() -> &str { "#[doc = 1]" }\n')

    def test_shebang_and_strings_are_allowed(self):
        self.clean("scripts/s.sh", "#!/usr/bin/env bash\necho '# text' \"${#a}\"\n")
        self.clean("scripts/s.py", '#!/usr/bin/env python3\nx = """# text"""\n')
        self.clean(self.RS, 'const A: &str = r#"// text "quoted" "#;\n')

    def test_safety(self):
        self.clean(self.RS, "// SAFETY: `p` is valid.\nlet a = unsafe { *p };\n")
        self.clean(self.RS, "// SAFETY: `p` is valid\n// for reads.\nunsafe { *p };\n")
        self.clean(self.RS, "// SAFETY: `p` is valid.\n#[inline]\npub unsafe fn a(p: *const u8) {}\n")
        for text, expected in (
            ("// SAFETY: fine.\nlet a = 1;\n", "not directly above unsafe"),
            ("// SAFETY: fine.\n\nunsafe { a() };\n", "not directly above unsafe"),
            ('// SAFETY: fine.\nlet a = "unsafe";\n', "not directly above unsafe"),
            ("let a = unsafe { b() }; // SAFETY: fine.\n", "own line"),
            ("// Note.\n// SAFETY: fine.\nunsafe { a() };\n", "comment"),
            ("/// SAFETY: fine.\nunsafe fn a() {}\n", "comment"),
            ("// SAFETY: see line 12.\nunsafe { a() };\n", "line number"),
            ("// SAFETY: a\n" + "// b\n" * policy.SAFETY_MAX_LINES + "unsafe { a() };\n", "longer than"),
        ):
            with self.subTest(text):
                self.caught(self.RS, text, expected)

    def test_hmx_provenance(self):
        note = "// HMX provenance: LLVM.\n// Public manual.\n"
        self.clean("dsp/aegon_dsp/s.inc", note + "int a;\n")
        self.caught("crates/aegon-cpu/src/s.rs", note, "comment 'HMX provenance")
        self.caught("dsp/aegon_dsp/s.inc", note + "int a;\n// More.\n", "comment 'More.'")
        self.caught("dsp/aegon_dsp/s.inc", note + "int a;\n" + note, "comment 'HMX provenance")

    def test_api_docs_attached_to_public_declarations(self):
        self.clean(self.KT, "/** File. */\npackage a\n\n/** Docs. */\n@Suppress(\"x\")\npublic class A {\n  /** Docs. */\n  fun b() {}\n}\n")
        self.clean(self.KT, "package a\n\n/** Docs. */\nclass A private constructor(val b: Int) {\n  /** Docs. */\n  fun c() {}\n}\n")
        self.clean(self.TS, "/** Docs. */\nexport interface A {\n  /** Docs. */\n  b?: number;\n}\n")
        self.clean(
            self.DART,
            "/// Library doc.\nlibrary;\n\n/// Public class.\nfinal class A {\n  /// Public ctor.\n  const A(this.x);\n"
            "  /// Public field.\n  final int x;\n  /// Public method.\n  void run() {}\n}\n",
        )
        self.clean(
            self.DART,
            "/// Public enum.\nenum E {\n  /// Entry.\n  auto('auto');\n  /// Ctor.\n  const E(this.wire);\n  /// Wire.\n  final String wire;\n}\n",
        )
        header = self.real.read(policy.HEADER)
        for path, text, expected in (
            (self.KT, "package a\n\n/** Docs. */\n\nclass A\n", "not directly above"),
            (self.KT, "package a\n\n/** Docs. */\nprivate class A\n", "not public"),
            (self.KT, "package a\n\n/** Docs. */\n@Keep\ninternal fun a() {}\n", "not public"),
            (self.KT, "package a\n\ninternal class A {\n  /** Docs. */\n  fun b() {}\n}\n", "not public"),
            (self.KT, "package a\n\nfun a() {\n  /** Docs. */\n  val b = 1\n}\n", "inside a function"),
            (self.KT, "package a\n\nclass A // note\n", "use /** */"),
            (self.KT, "package a\n\nval a = 1 /** Docs. */\n", "trailing"),
            (self.TS, "const x = 1;\n/** Docs. */\n", "not directly above"),
            (self.TS, "const x = 1;\n/* note */\nexport const a = 1;\n", "use /** */"),
            (self.TS, "function a() {\n  /** Docs. */\n  const b = 1;\n}\n", "inside a function"),
            (self.DART, "/// Docs.\n\nclass A {}\n", "not directly above"),
            (self.DART, "/// Docs.\nclass _A {}\n", "not public"),
            (self.DART, "/// Docs.\nvoid _f() {}\n", "not public"),
            (self.DART, "/// Docs.\nconst int _x = 1;\n", "not public"),
            (self.DART, "class A {\n  /// Docs.\n  const A._();\n}\n", "not public"),
            (self.DART, "class _A {\n  /// Docs.\n  void b() {}\n}\n", "inside a type that is not public"),
            (self.DART, "void a() {\n  /// Docs.\n  final int b = 1;\n}\n", "inside a function"),
            (self.DART, "/** Docs. */\nclass A {}\n", "use ///"),
            (self.DART, "/// Docs.\n// note\nclass A {}\n", "use ///"),
            (self.DART, "const int a = 1; /// Docs.\n", "trailing"),
            (self.DART, "/// Docs.\nimport 'dart:async';\n", "not directly above"),
            (self.DART, "/// See foo.dart:12.\nclass A {}\n", "API doc contains a"),
            (self.DART, "/// a\n" * (policy.DOC_MAX_LINES + 1) + "class A {}\n", "API doc is"),
            (self.DART, "/// a\n" * (policy.DOC_HEADER_MAX_LINES + 1) + "library;\n", "file header is"),
        ):
            with self.subTest(text):
                self.caught(path, text, expected)
        self.assertCaught("comments", {policy.HEADER: (header + "\n/** Orphan. */\n").encode()}, "not directly above")

    def test_api_docs_length(self):
        def doc(lines):
            return "/**\n" + " * a\n" * (lines - 2) + " */\n"

        body = "export const a = 1;\n"
        self.clean(self.TS, doc(policy.DOC_HEADER_MAX_LINES) + body + doc(policy.DOC_MAX_LINES) + body)
        self.caught(self.TS, doc(policy.DOC_HEADER_MAX_LINES + 1) + body, "file header is")
        self.caught(self.TS, body + doc(policy.DOC_MAX_LINES + 1) + body, "API doc is")

    def test_api_docs_cannot_go_stale(self):
        for text in (
            "TODO: finish", "FIXME", "HACK", "XXX", "see line 123", "see lines 12-14", "Foo.kt#L45", "see gptq.rs:45",
            "about 40 tok/s", "9 tokens/s", "2 GiB/s", "500 MB/s", "takes 12 ms", "takes 3us", "since 2025-11-02",
            "in 2026-", "fixed in d2d168e",
        ):
            with self.subTest(text):
                self.caught(self.TS, f"const x = 1;\n/** {text} */\nexport const a = 1;\n", "API doc contains a")
        for text in ("Timeout in ms.", "Up to 4096 tokens.", "One of 0 or 1.", "The deadbeef pattern."):
            with self.subTest(text):
                self.clean(self.TS, f"const x = 1;\n/** {text} */\nexport const a = 1;\n")


class Contracts(PolicyTest):
    HEXAGON = "crates/aegon-hexagon/src/"
    SDK = "android/aegon-sdk/aegon-android/"
    EXPO = "bindings/expo-aegon/"
    APP = "apps/aegon-bench/app/"
    KOTLIN = "src/main/java/dev/aegoninfer/aegon/"
    EXPO_NATIVE = "bindings/expo-aegon/android/src/main/java/expo/modules/aegon/AegonNative.kt"
    APP_NATIVE = "apps/aegon-bench/app/src/main/java/dev/aegon/chat/engine/AegonNative.kt"
    FLUTTER_DART_CONTRACT = "bindings/flutter/aegon_flutter/lib/src/channel_contract.dart"
    FLUTTER_KT_CONTRACT = "bindings/flutter/aegon_flutter/android/src/main/kotlin/dev/aegoninfer/aegon/flutter/AegonContract.kt"
    FLUTTER_TYPES = "bindings/flutter/aegon_flutter/lib/src/types.dart"
    FLUTTER_CHAT = "bindings/flutter/aegon_flutter/lib/src/chat_template.dart"

    FLUTTER_OVERLAY = (
        (
            FLUTTER_DART_CONTRACT,
            b"abstract final class AegonChannelContract {\n"
            b"  static const String channelName = 'dev.aegoninfer.aegon.flutter/methods';\n"
            b"  static const String methodCreateEngine = 'createEngine';\n"
            b"  static const String errorInvalidArg = 'ERR_INVALID_ARG';\n"
            b"  static const String errorIo = 'ERR_IO';\n"
            b"  static const String errorFormat = 'ERR_FORMAT';\n"
            b"  static const String errorBackend = 'ERR_BACKEND';\n"
            b"  static const String errorOom = 'ERR_OOM';\n"
            b"  static const String errorContextFull = 'ERR_CONTEXT_FULL';\n"
            b"  static const String errorCancelled = 'ERR_CANCELLED';\n"
            b"  static const String errorInternal = 'ERR_INTERNAL';\n"
            b"  static const String errorUnknown = 'ERR_UNKNOWN';\n"
            b"}\n",
        ),
        (
            FLUTTER_KT_CONTRACT,
            b"package dev.aegoninfer.aegon.flutter\n"
            b"internal object AegonContract {\n"
            b'  const val CHANNEL_NAME = "dev.aegoninfer.aegon.flutter/methods"\n'
            b'  const val METHOD_CREATE_ENGINE = "createEngine"\n'
            b'  const val ERROR_INVALID_ARG = "ERR_INVALID_ARG"\n'
            b'  const val ERROR_IO = "ERR_IO"\n'
            b'  const val ERROR_FORMAT = "ERR_FORMAT"\n'
            b'  const val ERROR_BACKEND = "ERR_BACKEND"\n'
            b'  const val ERROR_OOM = "ERR_OOM"\n'
            b'  const val ERROR_CONTEXT_FULL = "ERR_CONTEXT_FULL"\n'
            b'  const val ERROR_CANCELLED = "ERR_CANCELLED"\n'
            b'  const val ERROR_INTERNAL = "ERR_INTERNAL"\n'
            b'  const val ERROR_UNKNOWN = "ERR_UNKNOWN"\n'
            b"}\n",
        ),
        (
            FLUTTER_TYPES,
            b"const String aegonImageMarker = '<__aegon_image__>';\n"
            b"enum AegonBackend {\n"
            b"  auto('auto'), cpu('cpu'), hexagon('hexagon'), vulkan('vulkan');\n"
            b"  const AegonBackend(this.wireName);\n"
            b"  final String wireName;\n"
            b"}\n"
            b"enum AegonSpeculativeMode {\n"
            b"  defaultMode('default'), on('on'), off('off');\n"
            b"  const AegonSpeculativeMode(this.wireName);\n"
            b"  final String wireName;\n"
            b"}\n"
            b"enum AegonPackProfile {\n"
            b"  q4('q4'), q3M('q3_m'), q3S('q3_s');\n"
            b"  const AegonPackProfile(this.wireName);\n"
            b"  final String wireName;\n"
            b"}\n"
            b"enum AegonTrimLevel {\n"
            b"  moderate(10), uiHidden(20), background(40), complete(80);\n"
            b"  const AegonTrimLevel(this.value);\n"
            b"  final int value;\n"
            b"}\n",
        ),
        (
            FLUTTER_CHAT,
            b"enum AegonChatTemplate {\n"
            b"  auto, gemma4, qwen35, qwen4, lfm3, minicpm5, granite4, dory2, chatml,\n"
            b"}\n"
            b"String _assistantThinkingSuffix(AegonChatTemplate family, bool enableThinking) => switch (family) {\n"
            b"  AegonChatTemplate.qwen35 || AegonChatTemplate.minicpm5 => enableThinking ? '<think>\\n' : '<think>\\n\\n</think>\\n\\n',\n"
            b"  AegonChatTemplate.qwen4 || AegonChatTemplate.lfm3 => enableThinking ? '<think>' : '<think></think>',\n"
            b"  AegonChatTemplate.granite4 || AegonChatTemplate.dory2 => enableThinking ? '<think>\\n' : '<think></think>',\n"
            b"  AegonChatTemplate.gemma4 || AegonChatTemplate.chatml || AegonChatTemplate.auto => '',\n"
            b"};\n",
        ),
    )

    def tampered(self, check, cases):
        for path, old, new, expected in cases:
            with self.subTest(path=path, new=new):
                self.assertCaught(check, self.edit(path, old, new), expected)

    def test_c_abi_types(self):
        self.tampered("c-abi-types", (
            (policy.HEADER, "AEGON_ERR_CANCELLED     = -7", "AEGON_ERR_CANCELLED     = -8", "enum aegon_status_t"),
            (policy.HEADER, "double prefill_ms;", "float prefill_ms;", "struct aegon_stats_t field prefill_ms"),
            (policy.HEADER, "    uint64_t vtcm_bytes;\n", "", "struct aegon_stats_t"),
            (policy.HEADER, "uint32_t *out_max_context", "uint64_t *out_max_context", "aegon_model_max_context takes"),
            (policy.HEADER, "uint64_t aegon_trim_memory", "uint32_t aegon_trim_memory", "aegon_trim_memory returns"),
            (policy.HEADER, "AEGON_TRIM_LEVEL_BACKGROUND  40", "AEGON_TRIM_LEVEL_BACKGROUND  50", "TRIM_LEVEL_BACKGROUND"),
            ("crates/aegon-abi/src/types.rs", "pub prefill_ms: f64", "pub prefill_ms: f32", "struct aegon_stats_t"),
        ))

    def test_binding_mirrors(self):
        self.tampered("binding-mirrors", (
            (self.SDK + self.KOTLIN + "Backend.kt", "VULKAN(3)", "VULKAN(4)", "Backend is"),
            (self.SDK + self.KOTLIN + "AegonStatus.kt", "ERR_IO(-2)", "ERR_IO(-3)", "AegonStatus is"),
            (self.SDK + self.KOTLIN + "AegonOptions.kt", "OFF(2)", "OFF(3)", "SpeculativeMode is"),
            (self.SDK + self.KOTLIN + "AegonTrimLevel.kt", "COMPLETE(80)", "COMPLETE(90)", "AegonTrimLevel is"),
            (self.EXPO_NATIVE, "PACK_PROFILE_Q3_S = 2", "PACK_PROFILE_Q3_S = 3", "PACK_PROFILE_* is"),
            (self.APP_NATIVE, "BACKEND_VULKAN = 3", "BACKEND_VULKAN = 2", "BACKEND_* is"),
            (self.APP_NATIVE, "TRIM_LEVEL_COMPLETE = 80", "TRIM_LEVEL_COMPLETE = 60", "TRIM_LEVEL_COMPLETE must be 80"),
            (self.EXPO + "src/index.ts", "Cancelled = -7", "Cancelled = -6", "AegonStatusCode is"),
            (self.EXPO + "src/index.ts", "'<__aegon_image__>'", "'<image>'", "image marker differs"),
        ))
        self.assertClean("binding-mirrors", dict(self.FLUTTER_OVERLAY))
        for path, old, new, expected in (
            (self.FLUTTER_DART_CONTRACT, "'createEngine'", "'makeEngine'", "value mismatch"),
            (self.FLUTTER_KT_CONTRACT, '  const val METHOD_CREATE_ENGINE = "createEngine"\n', "", "only in Dart"),
            (self.FLUTTER_DART_CONTRACT, "  static const String errorCancelled = 'ERR_CANCELLED';\n", "", "ERR_CANCELLED"),
            (self.FLUTTER_TYPES, "vulkan('vulkan')", "hybrid('hybrid')", "AegonBackend wire values"),
            (self.FLUTTER_TYPES, "off('off')", "disabled('disabled')", "AegonSpeculativeMode wire values"),
            (self.FLUTTER_TYPES, "q3S('q3_s')", "q2M('q2_m')", "AegonPackProfile wire values"),
            (self.FLUTTER_TYPES, "uiHidden(20)", "uiHidden(30)", "AegonTrimLevel is"),
            (self.FLUTTER_TYPES, "'<__aegon_image__>'", "'<img>'", "image marker differs"),
        ):
            with self.subTest(path=path, new=new):
                overlay = dict(self.FLUTTER_OVERLAY)
                overlay[path] = overlay[path].decode().replace(old, new, 1).encode()
                self.assertCaught("binding-mirrors", overlay, expected)
        both_missing = dict(self.FLUTTER_OVERLAY)
        both_missing[self.FLUTTER_DART_CONTRACT] = (
            both_missing[self.FLUTTER_DART_CONTRACT].decode().replace("  static const String errorIo = 'ERR_IO';\n", "").encode()
        )
        both_missing[self.FLUTTER_KT_CONTRACT] = (
            both_missing[self.FLUTTER_KT_CONTRACT].decode().replace('  const val ERROR_IO = "ERR_IO"\n', "").encode()
        )
        self.assertCaught("binding-mirrors", both_missing, "ERR_IO")
        for name in ("ModelFileDownloader.kt", "HexagonSupport.kt"):
            sdk_path = f"{self.SDK}{self.KOTLIN}{name}"
            expo_path = f"bindings/expo-aegon/android/src/main/java/expo/modules/aegon/{name}"
            sdk_src = self.real.read(sdk_path)
            expo_body = sdk_src.replace(
                "package dev.aegoninfer.aegon", "package expo.modules.aegon", 1
            ).replace("\n    ", "\n  ")
            mirror_ok = {expo_path: expo_body.encode()}
            self.assertEqual(
                [v for v in self.violations("binding-mirrors", mirror_ok) if name in v],
                [],
            )
            self.assertCaught("binding-mirrors", {expo_path: None}, f"{expo_path}: missing mirror")
            self.assertCaught(
                "binding-mirrors",
                {expo_path: (expo_body + "\ninternal val drift = 1\n").encode()},
                f"{expo_path}: differs from {sdk_path}",
            )

    def test_jni(self):
        sdk, expo = self.SDK + "src/main/cpp/aegon_jni.cpp", self.EXPO + "android/src/main/cpp/aegon_jni.cpp"
        self.tampered("jni", (
            (expo, '"(IIDIDJ)V"', '"(IIDIJJ)V"', "NativeStats.<init> looks up"),
            (sdk, '"onTokenBytes", "(I[B)Z"', '"onTokenBytes", "(J[B)Z"', "onTokenBytes looks up"),
            (expo, "env->NewObject(", "env->NewStringUTF(", "breaks on 4-byte UTF-8"),
            (self.SDK + "consumer-rules.pro", "<init>(int, int, double, double, int)", "<init>(int)", "no keep rule"),
            (self.APP + "proguard-rules.pro", "-keep class dev.aegon.chat.engine.**", "-keep class dev.x.**", "no keep rule"),
            (self.APP_NATIVE, 'loadLibrary("aegon")', 'loadLibrary("aegon_jni")', "must load aegon, then aegon_jni"),
        ))

    def test_dsp_abi(self):
        moe = self.HEXAGON + "qwen4_moe_dsp/"
        self.tampered("dsp-abi", (
            (moe + "mod.rs", "Q4P_FLAG_IS_Q3G32: u32 = 1 << 9", "Q4P_FLAG_IS_Q3G32: u32 = 1 << 11", "Q4P_FLAG_IS_Q3G32 is 2048"),
            (moe + "desc.rs", "size_of::<Qwen4LayerDesc>() == 312", "size_of::<Qwen4LayerDesc>() == 316", "Qwen4LayerDesc is 316"),
            (self.HEXAGON + "lib.rs", "size_of::<DspTop2>() == 24", "size_of::<DspTop2>() == 32", "DspTop2 is 32 bytes"),
            ("dsp/aegon_dsp/aegon_dsp_skel.c", "case 6:", "case 60:", "FastRPC method 6 is not handled"),
            ("dsp/aegon_dsp/step_link.inc", "#endif", '#endif\nasm("dmsyncht");', "dmsyncht is privileged"),
            ("dsp/aegon_dsp/skel_init.inc", "udma_desc_vtcm = g_udma_desc_ddr", "udma_desc_vtcm = base", "g_udma_desc_ddr"),
            ("dsp/aegon_dsp/skel_qwen4_moe.inc", "Q4T_LAYERS, Q4T_COUNT", "Q4T_LAYERS, Q4T_NEW, Q4T_COUNT", "Q4T_* timers"),
            ("crates/aegon-core/src/format.rs", "0 | 6 | 7 =>", "0 | 6 | 7 | 8 =>", "had_log2"),
        ))

    def test_shader_abi(self):
        softcap, gemv = self.shader("vk_softcap"), self.shader("vk_q4_gemv")
        push = "layout(push_constant) uniform Push {"
        self.tampered("shader-abi", (
            (gemv, push, push + "\n    uint extra;", "vk_q4_gemv is created with 3 bindings and 32 push bytes"),
            (gemv, push, push + "\n    vec4 extra;", "must be uint, int or float"),
            (gemv, push, push + "".join(f"\n    uint x{i};" for i in range(32)), "bytes of push constants"),
            (gemv, "binding = 2", "binding = 9", "bindings [0, 1, 9]"),
            (gemv, "local_size_x = 64", "local_size_x = 2048", "workgroup of"),
            (softcap, "-20.0, 20.0", "-15.0, 15.0", "softcap formula"),
            (self.shader("vk_vis_attn_f16"), push, push + "\n    uint pad;", "must equal vk_vis_attn_f32"),
            (self.shader("vk_moe_topk"), "void main() {", "void main() {\n    subgroupAdd(1);", "subgroup operations"),
        ))

    def test_aegon_format(self):
        core = "crates/aegon-core/src/format.rs"
        reader = "apps/aegon-bench/app/src/main/java/dev/aegon/chat/models/AegonHeaderReader.kt"
        self.tampered("aegon-format", (
            (core, "EXPERT_ALIGN: u64 = 4096", "EXPERT_ALIGN: u64 = 8192", "EXPERT_ALIGN is 4096"),
            (core, "GqaDense = 4", "GqaDense = 5", "ARCH_IDS differs"),
            ("scripts/publish_hf/validate.py", '8: "U16"', '9: "U16"', "DTYPES differs"),
            ("scripts/calibrate-q4.py", "ENTRY_SIZE = 128", "ENTRY_SIZE = 64", "ENTRY_SIZE is 64"),
            ("scripts/calibrate-q4.py", 'MAGIC = b"AEGON', 'MAGIC = b"AEGOM', "file magic differs"),
            (reader, "ARCH_QWEN_MOE = 3", "ARCH_QWEN_MOE = 5", "ARCH_* differs"),
            (reader, "HEADER_SIZE = 4096L", "HEADER_SIZE = 8192L", "HEADER_SIZE differs"),
            (self.EXPO + "src/chatTemplate.ts", "  | 'granite4'\n", "", "template families differ"),
        ))
        self.assertClean("aegon-format", dict(self.FLUTTER_OVERLAY))
        bad_chat = dict(self.FLUTTER_OVERLAY)
        bad_chat[self.FLUTTER_CHAT] = bad_chat[self.FLUTTER_CHAT].decode().replace("granite4, ", "").encode()
        self.assertCaught("aegon-format", bad_chat, "template families differ")
        self.tampered("aegon-format", (
            (self.SDK + self.KOTLIN + "AegonChatTemplate.kt", "    GRANITE4,\n", "", "template families differ"),
            (self.SDK + self.KOTLIN + "AegonChatTemplate.kt", 'QWEN4, LFM3 ->\n                if (enableThinking) "<think>" else "<think></think>"', 'QWEN4, LFM3 ->\n                if (enableThinking) "<think>" else "<think>\\n</think>"', "thinking suffix for lfm3"),
            ("crates/aegon-core/src/chat.rs", "    Dory2,\n", "", "ChatTemplate variants"),
            ("crates/aegon-core/src/chat.rs", '(Self::Qwen4 | Self::Lfm3, true) => "<think>"', '(Self::Qwen4 | Self::Lfm3, true) => "<think>\\n"', "thinking suffix for Qwen4"),
        ))

    def test_native_build(self):
        cmake, android = self.SDK + "src/main/cpp/CMakeLists.txt", "scripts/build-android.sh"
        self.tampered("native-build", (
            (cmake, "    -Werror\n", "", "missing -Werror"),
            (android, "-Wall -Werror ", "", "missing -Wall -Werror"),
            (cmake, "    -Wl,--exclude-libs,ALL\n", "", "missing -Wl,--exclude-libs,ALL"),
            (cmake, '"-l:${AEGON_PREBUILT_NAME}"', '"${AEGON_PREBUILT}"', "missing"),
            (self.EXPO + "android/src/main/AndroidManifest.xml", 'android:required="false"', 'android:required="true"', "libcdsprpc.so"),
            (self.EXPO + "android/build.gradle", "useLegacyPackaging = true", "useLegacyPackaging = false", "useLegacyPackaging"),
            (self.EXPO + "plugin/withAegonAndroid.js", "'expo.useLegacyPackaging': 'true'", "'a': 'b'", "useLegacyPackaging"),
            (android, "--remap-path-prefix=${HOME}=/home-dir", "--remap-path-prefix=${X}=/x", "remap HOME first"),
            ("scripts/setup-toolchain.sh", 'LLVM_COMMIT="a3d', 'LLVM_COMMIT="b3d', "must name LLVM_COMMIT"),
        ))

    def test_engine_rules(self):
        drafter = self.HEXAGON + "dspark_dsp.rs"
        source = self.real.read(drafter)
        field = next(line for line in source.splitlines() if line.strip().startswith("kv_map: RpcmemMapping"))
        model = next(line for line in source.splitlines() if line.strip().startswith(("model: Arc<", "pub model: Arc<")))
        moved = source.replace(field + "\n", "", 1).replace(model + "\n", model + "\n" + field + "\n", 1)
        self.assertCaught("engine-rules", {drafter: moved.encode()}, "before `model`")
        self.tampered("engine-rules", (
            ("crates/aegon-core/src/moe_ram_tier/page_cache.rs", "const MADV_DONTNEED", "const MADV_PAGEOUT", "MADV_PAGEOUT"),
            (
                "crates/aegon-abi/src/model.rs", "| ModelInner::Qwen35Vulkan(_)",
                "| ModelInner::Qwen35Vulkan(_) | ModelInner::Qwen4MoeCpu(_)", "Qwen4MoeCpu",
            ),
        ))


if __name__ == "__main__":
    unittest.main()
