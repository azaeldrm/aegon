#!/usr/bin/env python3

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import NamedTuple

ROOT = Path(__file__).resolve().parent.parent
BINDING = "bindings/expo-aegon"
FLUTTER_BINDING = "bindings/flutter/aegon_flutter"
SETUP_LINTERS = "./scripts/setup-linters.sh"
KTLINT_BIN = ".toolchain/ktlint/ktlint"
ESLINT_BIN = f"{BINDING}/node_modules/eslint/bin/eslint.js"

HELP_TEXT = """The one command that checks the repository. Runs every step, then lists the ones that failed.

    ./scripts/check.py --policy-only   repository invariants alone (about a second)
    ./scripts/check.py [--quick]       policy, model catalog, ruff, ktlint, eslint, script tests, Expo typecheck,
                                       Flutter analyze/test (when flutter is on PATH), site benchmark rows,
                                       clippy, Rust tests (test-all.py --quick)
    ./scripts/check.py --full          the same with test-all.py --full: the gate before a merge

Run ./scripts/setup-linters.sh once to install ruff, ktlint, eslint and clippy. --include-site
adds the website's browser check. Flutter analyze and test run only when flutter is on PATH.
The Rust tests use both GPUs: look at nvidia-smi first, and give worktrees their own
CARGO_TARGET_DIR. The Android build is separate (scripts/build-apk.sh).
"""


class Step(NamedTuple):
    name: str
    cmd: list[str]
    needs: str | None = None
    hint: str = ""
    probe: list[str] | None = None
    cwd: str | None = None


def build_env() -> dict[str, str]:
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    home = Path.home()
    extra = [str(home / ".cargo" / "bin"), str(home / ".local" / "bin")]
    parts = [p for p in env.get("PATH", "").split(os.pathsep) if p]
    for entry in extra:
        if entry not in parts:
            parts.append(entry)
    env["PATH"] = os.pathsep.join(parts)
    return env


def resolve_cmd(cmd: list[str], env: dict[str, str]) -> list[str] | None:
    exe = cmd[0]
    if os.sep in exe or (os.altsep and os.altsep in exe):
        path = Path(exe) if Path(exe).is_absolute() else ROOT / exe
        return [str(path), *cmd[1:]] if path.exists() else None
    found = shutil.which(exe, path=env["PATH"])
    return [found, *cmd[1:]] if found else None


def steps(mode: str, include_site: bool, has_flutter: bool = False) -> list[Step]:
    policy = Step("repo policy", [sys.executable, "scripts/repo_policy.py"])
    site = Step("site browser check", ["node", "site/tools/check.mjs"])
    if mode == "policy-only":
        return [policy, site] if include_site else [policy]
    todo = [
        policy,
        Step("model catalog", [sys.executable, "scripts/gen_catalog.py", "--check"]),
        Step("ruff", ["ruff", "check"], hint=SETUP_LINTERS),
        Step(
            "ktlint",
            [
                KTLINT_BIN,
                "--relative",
                "android/aegon-sdk/**/*.kt",
                "android/aegon-sdk/**/*.kts",
                "apps/aegon-bench/**/*.kt",
                "apps/aegon-bench/**/*.kts",
                "bindings/expo-aegon/android/**/*.kt",
                "bindings/expo-aegon/android/**/*.kts",
                f"{FLUTTER_BINDING}/**/*.kt",
                f"{FLUTTER_BINDING}/**/*.kts",
                "!**/build/**",
                "!**/.dart_tool/**",
            ],
            needs=KTLINT_BIN,
            hint=SETUP_LINTERS,
        ),
        Step(
            "eslint",
            [
                "node",
                ESLINT_BIN,
                "--config",
                f"{BINDING}/eslint.config.mjs",
                "--max-warnings",
                "0",
                BINDING,
                "site/tools",
            ],
            needs=ESLINT_BIN,
            hint=SETUP_LINTERS,
        ),
        Step("script tests", [sys.executable, "-m", "unittest", "discover", "-s", "scripts", "-p", "test_*.py"]),
        Step(
            "Expo binding typecheck",
            ["npm", "--prefix", BINDING, "run", "typecheck"],
            needs=f"{BINDING}/node_modules",
            hint=SETUP_LINTERS,
        ),
    ]
    if has_flutter:
        todo += [
            Step("Flutter analyze", ["flutter", "analyze"], cwd=FLUTTER_BINDING),
            Step("Flutter test", ["flutter", "test"], cwd=FLUTTER_BINDING),
        ]
    todo += [
        Step("site benchmark rows", ["node", "site/tools/benchmarks.mjs", "--check"]),
        Step(
            "clippy",
            ["cargo", "clippy", "--locked", "--workspace", "--all-targets", "--", "-D", "warnings"],
            hint=SETUP_LINTERS,
            probe=["cargo", "clippy", "--version"],
        ),
        Step(f"Rust tests ({mode})", [sys.executable, "scripts/test-all.py", f"--{mode}"]),
    ]
    return [*todo, site] if include_site else todo


def run(step: Step) -> bool:
    if step.needs and not (ROOT / step.needs).exists():
        print(f"{step.needs} is missing. Run: {step.hint}")
        return False
    env = build_env()
    workdir = ROOT / step.cwd if step.cwd else ROOT
    resolved = resolve_cmd(step.cmd, env)
    if resolved is None:
        suffix = f". Run: {step.hint}" if step.hint else ""
        print(f"{step.cmd[0]} is not installed{suffix}")
        return False
    if step.probe is not None:
        probe_cmd = resolve_cmd(step.probe, env)
        if probe_cmd is None or subprocess.run(
            probe_cmd,
            cwd=workdir,
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        ).returncode != 0:
            suffix = f". Run: {step.hint}" if step.hint else ""
            print(f"{step.name} is not installed{suffix}")
            return False
    try:
        return subprocess.run(resolved, cwd=workdir, env=env).returncode == 0
    except FileNotFoundError:
        suffix = f". Run: {step.hint}" if step.hint else ""
        print(f"{step.cmd[0]} is not installed{suffix}")
        return False


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=HELP_TEXT, formatter_class=argparse.RawDescriptionHelpFormatter)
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

    has_flutter = shutil.which("flutter", path=build_env()["PATH"]) is not None
    todo = steps(args.mode, args.include_site, has_flutter=has_flutter)
    failed = []
    for step in todo:
        print(f"\n━━ {step.name} ━━", flush=True)
        start = time.monotonic()
        ok = run(step)
        print(f"{'ok' if ok else 'FAILED'}: {step.name} ({time.monotonic() - start:.0f}s)", flush=True)
        if not ok:
            failed.append(step.name)
    not_run = []
    if args.mode != "policy-only" and not has_flutter:
        not_run.append("Flutter analyze, Flutter test (flutter is not on PATH)")
    if not args.include_site:
        not_run.append("site browser check (--include-site)")
    if not_run:
        print("\nNot run: " + "; ".join(not_run))
    if failed:
        print(f"\nCheck failed: {', '.join(failed)} ({len(failed)} of {len(todo)} steps).")
        return 1
    print(f"\nCheck passed: all {len(todo)} steps.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
