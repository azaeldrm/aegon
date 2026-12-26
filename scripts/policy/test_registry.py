from __future__ import annotations

import contextlib
import io
import subprocess
import tempfile
import unittest
from pathlib import Path

import repo_policy as policy

from policy.testing import CAUGHT_CHECKS, RAN_TESTS, PolicyTest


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


def _iter_cases(suite):
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            yield from _iter_cases(item)
        else:
            yield item


class TamperCoverage(unittest.TestCase):
    def test_every_check_has_a_tamper_test(self):
        missing = set(policy.CHECKS) - CAUGHT_CHECKS
        if missing:
            here = Path(__file__).resolve().parent
            suite = unittest.TestLoader().discover(str(here), pattern="test_*.py", top_level_dir=str(here.parent))
            result = unittest.TestResult()
            for case in _iter_cases(suite):
                if not missing:
                    break
                if isinstance(case, PolicyTest) and not isinstance(case, RealRepository) and case.id() not in RAN_TESTS:
                    case.run(result)
                    missing = set(policy.CHECKS) - CAUGHT_CHECKS
        self.assertEqual(sorted(missing), [], f"checks without a passing assertCaught tamper test: {sorted(missing)}")
