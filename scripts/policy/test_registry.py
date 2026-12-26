from __future__ import annotations

import contextlib
import io
import subprocess
import tempfile
import unittest
from pathlib import Path

import repo_policy as policy

from policy.testing import PolicyTest


class RealRepository(PolicyTest):
    def test_every_check_passes(self):
        for name, check in policy.CHECKS.items():
            with self.subTest(name):
                self.assertEqual(check(self.real), [])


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
