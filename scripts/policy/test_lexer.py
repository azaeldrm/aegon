from __future__ import annotations

import unittest

import repo_policy as policy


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
