from __future__ import annotations

import repo_policy as policy

from policy.testing import PolicyTest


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
