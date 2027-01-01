from __future__ import annotations

import argparse
import multiprocessing
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from policy.abi import check_c_abi, check_c_abi_types, check_format
from policy.bindings import check_binding_mirrors, check_jni, check_native_build, check_packaging
from policy.comments import check_comments
from policy.contract import check_shared_contract
from policy.dsp import check_dsp_abi, check_dsp_packaging, check_engine_rules
from policy.hygiene import (
    check_agent_files,
    check_cargo_lock,
    check_catalog,
    check_gradle_no_stop,
    check_hmx,
    check_ignore_files,
    check_portable_paths,
    check_single_homes,
    check_vendor_sdks,
)
from policy.repo import ROOT, Repo, Source
from policy.shaders import check_shader_abi, check_shaders

USAGE = "Fast checks for the repository invariants written in AGENTS.md (standard library only)."

CHECKS: dict[str, Callable[[Repo], list[str]]] = {
    "vendor-sdks": check_vendor_sdks,
    "hmx": check_hmx,
    "cargo-lock": check_cargo_lock,
    "c-abi": check_c_abi,
    "packaging": check_packaging,
    "shaders": check_shaders,
    "portable-paths": check_portable_paths,
    "ignore-files": check_ignore_files,
    "agent-files": check_agent_files,
    "gradle-no-stop": check_gradle_no_stop,
    "catalog": check_catalog,
    "comments": check_comments,
    "single-homes": check_single_homes,
}

DESCRIPTIONS: dict[str, str] = {
    "vendor-sdks": "No proprietary vendor SDK: files, prebuilt binaries, headers, coordinates or tools.",
    "hmx": "HMX is clean-room code in dsp/ that states its sources; no unlicensed or SDK HMX code.",
    "cargo-lock": "Cargo.lock holds the workspace crates and nothing else.",
    "c-abi": "aegon.h copies are identical, and its functions are exactly the exports of aegon-abi.",
    "packaging": "The ELF32 DSP library stays out of jniLibs, and the app manifest lets FastRPC load.",
    "shaders": "Every .comp is in shaders/ and compiled by a build.rs; DP4A shaders keep the function build.rs patches.",
    "portable-paths": "No path into somebody's home folder in a tracked file.",
    "ignore-files": ".gitignore covers build output, matches no tracked file, and .ignore hides only noise.",
    "agent-files": "AGENTS.md is the only agent instruction file, and the repository has no symlinks.",
    "gradle-no-stop": "No tracked script or workflow stops the Gradle daemon (pass --no-daemon instead).",
    "catalog": "models.json is valid, agrees with publish-hf.py, and its generated Kotlin, TypeScript and Dart are current.",
    "comments": "Code has no comments or docstrings; public API docs are short, attached and cannot go stale.",
    "single-homes": "Shared script helpers are defined only in their single home file.",
}

CONTRACTS: tuple[tuple[str, Callable[[Source], list[str]], str], ...] = (
    ("c-abi-types", check_c_abi_types, "Enums, structs, signatures and trim levels in aegon.h equal those in Rust."),
    ("shared-contract", check_shared_contract, "C header and Kotlin SDK match the Shared Engine Contract (Draft 6) verbatim."),
    ("binding-mirrors", check_binding_mirrors, "Kotlin, Expo, TypeScript and Flutter repeat the enum values and contracts of aegon.h exactly."),
    ("jni", check_jni, "JNI lookups match Kotlin and the R8 keep rules, and use no Modified UTF-8 or critical calls."),
    ("dsp-abi", check_dsp_abi, "Constants, struct sizes and method numbers shared by Rust and dsp/ are equal."),
    ("dsp-packaging", check_dsp_packaging, "Build, packaging, verify and extractor files cover both v75 and v68 DSP skeletons."),
    ("shader-abi", check_shader_abi, "Shader bindings and push constants match their pipelines and Vulkan 1.1 limits."),
    ("aegon-format", check_format, "The .aegon constants and chat template names agree in Rust, Kotlin, TypeScript, Dart and Python."),
    ("native-build", check_native_build, "Zero warnings, 16 KB pages, private STL, bare sonames, path remapping, FastRPC manifests, LLVM cache key."),
    ("engine-rules", check_engine_rules, "No MADV_PAGEOUT, DSP mappings drop before the model, vision support agrees."),
)

for contract, contract_check, contract_description in CONTRACTS:
    CHECKS[contract] = contract_check
    DESCRIPTIONS[contract] = contract_description


def run_check(name: str, repo: Repo) -> list[str]:
    return CHECKS[name](repo)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=USAGE)
    parser.add_argument("--root", type=Path, default=ROOT, help="repository to check (default: this one)")
    parser.add_argument("--list", action="store_true", help="name the checks and exit")
    args = parser.parse_args(argv)
    if args.list:
        for name in CHECKS:
            print(f"{name:15} {DESCRIPTIONS[name]}")
        return 0

    start, repo, failed = time.monotonic(), Repo(args.root), 0
    with ProcessPoolExecutor(max_workers=6, mp_context=multiprocessing.get_context("fork")) as pool:
        results = list(pool.map(run_check, CHECKS, [repo] * len(CHECKS)))
    for name, violations in zip(CHECKS, results, strict=True):
        print(f"{'FAIL' if violations else 'ok':4} {name}")
        for v in violations:
            print(f"       {v}")
        failed += bool(violations)
    verdict = f"{failed} of {len(CHECKS)} checks failed" if failed else f"all {len(CHECKS)} checks passed"
    print(f"Repo policy: {verdict} ({time.monotonic() - start:.1f}s)")
    return 1 if failed else 0
