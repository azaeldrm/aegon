#!/usr/bin/env python3
"""The one command that checks the repository. Runs every step, then lists the ones that failed.

    ./scripts/check.py --policy-only   repository invariants (about a second)
    ./scripts/check.py [--quick]       + script tests, Rust tests (test-all.py --quick), Expo typecheck
    ./scripts/check.py --full          the same with test-all.py --full: the gate before a merge

--include-site adds the website's browser check. The Rust tests use both GPUs: look at nvidia-smi
first, and give worktrees their own CARGO_TARGET_DIR. The Android build is separate
(scripts/build-apk.sh).
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import List, NamedTuple, Optional

ROOT = Path(__file__).resolve().parent.parent
BINDING = "bindings/expo-aegon"


class Step(NamedTuple):
    name: str
    cmd: List[str]
    needs: Optional[str] = None  # a path that must exist
    hint: str = ""  # how to get it


def steps(mode: str, include_site: bool) -> List[Step]:
    policy = Step("repo policy", [sys.executable, "scripts/repo_policy.py"])
    site = Step("site browser check", ["node", "site/tools/check.mjs"])
    if mode == "policy-only":
        return [policy, site] if include_site else [policy]
    todo = [
        policy,
        Step("script tests", [sys.executable, "-m", "unittest", "discover", "-s", "scripts", "-p", "test_*.py"]),
        Step(
            "Expo binding typecheck",
            ["npm", "--prefix", BINDING, "run", "typecheck"],
            needs=f"{BINDING}/node_modules",
            hint=f"npm --prefix {BINDING} install --no-package-lock",
        ),
        Step("site benchmark rows", ["node", "site/tools/benchmarks.mjs", "--check"]),
        Step(f"Rust tests ({mode})", [sys.executable, "scripts/test-all.py", f"--{mode}"]),
    ]
    return todo + [site] if include_site else todo


def run(step: Step) -> bool:
    if step.needs and not (ROOT / step.needs).exists():
        print(f"{step.needs} is missing. Run: {step.hint}")
        return False
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    try:
        return subprocess.run(step.cmd, cwd=ROOT, env=env).returncode == 0
    except FileNotFoundError:
        print(f"{step.cmd[0]} is not installed")
        return False


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group()
    for name in ("policy-only", "quick", "full"):
        mode.add_argument(f"--{name}", dest="mode", action="store_const", const=name)
    parser.add_argument(
        "--include-site",
        action="store_true",
        help="also run site/tools/check.mjs (needs Playwright, Chrome and the release APK in site/downloads/)",
    )
    parser.set_defaults(mode="quick")
    args = parser.parse_args(argv)

    todo = steps(args.mode, args.include_site)
    failed = []
    for step in todo:
        print(f"\n━━ {step.name} ━━", flush=True)
        start = time.monotonic()
        ok = run(step)
        print(f"{'ok' if ok else 'FAILED'}: {step.name} ({time.monotonic() - start:.0f}s)", flush=True)
        if not ok:
            failed.append(step.name)
    if not args.include_site:
        print("\nNot run: site browser check (--include-site)")
    if failed:
        print(f"\nCheck failed: {', '.join(failed)} ({len(failed)} of {len(todo)} steps).")
        return 1
    print(f"\nCheck passed: all {len(todo)} steps.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
