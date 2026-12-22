#!/usr/bin/env python3
"""Two-GPU + multi-core parallel test runner for the Aegon workspace.

Builds all workspace test binaries once (enforcing 0 compiler warnings), splits
them into GPU lanes (at most ONE Vulkan test process per GPU at a time via
AEGON_VK_DEVICE) and a core-budgeted CPU pool, and supports --full (default)
and --quick lanes.
"""

from __future__ import annotations

import argparse
import ctypes
import datetime
import hashlib
import json
import os
import re
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple


WORKSPACE_ROOT = Path(__file__).resolve().parent.parent

# Explicit registry of slow pure-CPU-backend self-tests that --quick may skip
# ONLY when CPU_ORACLE_SOURCE_HASH matches the last full pass recorded in the cache dir.
PURE_CPU_SELF_TEST_RULES: Dict[Tuple[str, str], str] = {
    # (package, target_name) -> matcher mode
    ("aegon-abi", "spec_mtp_wiring"): "prefix:cpu_",
    ("aegon-abi", "spec_vision_wiring"): "suffix:_on_cpu",
    ("aegon-cpu", "mtp_accept"): "all",
}

# Known non-GPU tests inside mixed GPU+CPU binaries that always run (never skipped in --quick).
MIXED_ALWAYS_CPU_TESTS: Dict[Tuple[str, str], Tuple[str, ...]] = {
    ("aegon-abi", "spec_mtp_wiring"): (
        "draft_model_validation_errors_are_clear_and_never_crash",
    ),
}

# Estimated warm durations (seconds) for LPT scheduling (longest jobs start first).
ESTIMATED_SECS: Dict[str, float] = {
    "aegon-vulkan/spec_verify_lossless": 85.0,
    "aegon-vulkan/gqa_dense": 60.0,
    "aegon-vulkan/mtp_qwen35_gpu": 50.0,
    "aegon-abi/spec_mtp_wiring[gpu]": 45.0,
    "aegon-vulkan/aegon_vulkan": 35.0,
    "aegon-abi/hybrid_moe_parity": 25.0,
    "aegon-vulkan/mtp_gemma4_gpu": 20.0,
    "aegon-vulkan/qwen35_handoff": 20.0,
    "aegon-abi/spec_vision_wiring[gpu]": 20.0,
    "aegon-vulkan/mtp_hooks": 15.0,
    "aegon-vulkan/gemma4_handoff": 15.0,
    "aegon-abi/hybrid_vulkan_parity": 12.0,
    "aegon-vulkan/attn_kernels": 9.0,
    # CPU / Hexagon-sim jobs
    "aegon-abi/spec_mtp_wiring[cpu_gemma4_e4b_spec_mtp_parity]": 300.0,
    "aegon-abi/spec_mtp_wiring[cpu_qwen35_4b_spec_mtp_parity]": 280.0,
    "aegon-cpu/mtp_accept": 230.0,
    "aegon-abi/spec_mtp_wiring[cpu_gemma4_e2b_spec_mtp_parity]": 180.0,
    "aegon-abi/spec_mtp_wiring[cpu_qwen35_2b_spec_mtp_parity]": 180.0,
    "aegon-hexagon/lfm_dsp": 140.0,
    "aegon-hexagon/dspark_dsp": 130.0,
    "aegon-hexagon/aegon_hexagon": 60.0,
    "aegon-hexagon/gqa_dense_dsp": 45.0,
    "aegon-hexagon/moe_q34_dsp": 40.0,
    "aegon-abi/spec_vision_wiring[gemma4_e2b_image_chat_drafting_is_exact_on_cpu]": 35.0,
    "aegon-abi/spec_vision_wiring[qwen35_2b_image_chat_drafting_is_exact_on_cpu]": 30.0,
    "aegon-hexagon/qwen35_handoff": 7.0,
}

# Per-binary concurrency and core-weight budget (calibrated to physical cores).
CPU_JOB_TUNING: Dict[Tuple[str, str], Tuple[int, int]] = {
    # (pkg, target) -> (test_threads, core_weight)
    ("aegon-hexagon", "lfm_dsp"): (2, 4),
    ("aegon-hexagon", "dspark_dsp"): (2, 4),
    ("aegon-hexagon", "gqa_dense_dsp"): (3, 3),
    ("aegon-hexagon", "moe_q34_dsp"): (2, 3),
    ("aegon-hexagon", "aegon_hexagon"): (2, 2),
    ("aegon-cpu", "mtp_accept"): (1, 8),
}


@dataclass
class TestBinary:
    package: str
    target_name: str
    target_kind: str
    executable: Path
    tests: List[str] = field(default_factory=list)


@dataclass
class TestJob:
    job_id: str
    display_name: str
    executable: Path
    is_gpu: bool
    is_pure_cpu_self_test: bool
    filter_args: List[str]
    test_threads: int
    core_weight: int
    est_secs: float
    expected_tests: int


@dataclass
class JobResult:
    job: TestJob
    lane: str
    returncode: int
    passed: int
    failed: int
    ignored: int
    elapsed_s: float
    log_path: Path
    summary_found: bool


def resolve_cache_dir() -> Path:
    env_dir = os.environ.get("AEGON_TEST_REF_DIR", "").strip()
    if env_dir:
        return Path(env_dir)
    # Match crates/aegon-cpu/src/test_ref.rs: share main repo .local across worktrees.
    wt_parent = WORKSPACE_ROOT.parent
    if wt_parent.name == "worktrees" and wt_parent.parent.name == ".local":
        return wt_parent.parent / "test-ref-cache"
    return WORKSPACE_ROOT / ".local" / "test-ref-cache"


def compute_cpu_oracle_source_hash() -> Tuple[str, int]:
    """Computes the exact same SHA-256 as crates/aegon-cpu/build.rs."""
    files: List[Tuple[str, Path]] = []

    def walk(base_dir: Path, skip_bin_dir: bool, skip_rels: Sequence[str]) -> None:
        for entry in sorted(base_dir.iterdir()):
            rel = entry.relative_to(WORKSPACE_ROOT).as_posix()
            if entry.is_dir():
                if skip_bin_dir and entry.name == "bin":
                    continue
                walk(entry, skip_bin_dir, skip_rels)
            elif entry.suffix == ".rs":
                if rel in skip_rels:
                    continue
                files.append((rel, entry))

    walk(WORKSPACE_ROOT / "crates" / "aegon-core" / "src", True, [])
    walk(
        WORKSPACE_ROOT / "crates" / "aegon-cpu" / "src",
        False,
        ["crates/aegon-cpu/src/test_ref.rs"],
    )
    files.sort(key=lambda x: x[0])

    h = hashlib.sha256()
    h.update(b"AEGON-CPU-ORACLE-V1\0")
    for rel, path in files:
        data = path.read_bytes()
        h.update(b"F\0")
        h.update(rel.encode("utf-8"))
        h.update(b"\0")
        h.update(len(data).to_bytes(8, "little"))
        h.update(data)
    return h.hexdigest(), len(files)


def verify_oracle_hash_matches_build(py_hash: str, target_dir: Path) -> None:
    build_dir = target_dir / "release" / "build"
    if not build_dir.is_dir():
        return
    candidates = sorted(
        list(build_dir.glob("aegon-cpu-*/out/cpu_oracle_hash.txt"))
        + list(build_dir.glob("aegon-cpu/*/out/cpu_oracle_hash.txt")),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not candidates:
        return
    rust_hash = candidates[0].read_text().strip()
    if rust_hash != py_hash:
        raise RuntimeError(
            f"CPU oracle hash mismatch between Python ({py_hash}) and "
            f"aegon-cpu build.rs ({rust_hash} in {candidates[0]})"
        )


def detect_vulkan_discrete_gpus() -> List[Tuple[int, str]]:
    """Enumerates Vulkan physical devices via libvulkan.so.1 and returns discrete GPUs."""
    try:
        vk = ctypes.CDLL("libvulkan.so.1")
    except OSError:
        return []

    class VkInstCI(ctypes.Structure):
        _fields_ = [
            ("sType", ctypes.c_uint32),
            ("pNext", ctypes.c_void_p),
            ("flags", ctypes.c_uint32),
            ("pAppInfo", ctypes.c_void_p),
            ("ec", ctypes.c_uint32),
            ("el", ctypes.c_void_p),
            ("xc", ctypes.c_uint32),
            ("xl", ctypes.c_void_p),
        ]

    class VkPhysProps(ctypes.Structure):
        _fields_ = [
            ("apiVersion", ctypes.c_uint32),
            ("driverVersion", ctypes.c_uint32),
            ("vendorID", ctypes.c_uint32),
            ("deviceID", ctypes.c_uint32),
            ("deviceType", ctypes.c_uint32),
            ("deviceName", ctypes.c_char * 256),
            ("pipelineCacheUUID", ctypes.c_uint8 * 16),
            ("pad", ctypes.c_uint8 * 1024),
        ]

    ci = VkInstCI(sType=1)
    inst = ctypes.c_void_p()
    if vk.vkCreateInstance(ctypes.byref(ci), None, ctypes.byref(inst)) != 0:
        return []
    try:
        cnt = ctypes.c_uint32(0)
        vk.vkEnumeratePhysicalDevices(inst, ctypes.byref(cnt), None)
        if cnt.value == 0:
            return []
        devs = (ctypes.c_void_p * cnt.value)()
        vk.vkEnumeratePhysicalDevices(inst, ctypes.byref(cnt), devs)
        discrete: List[Tuple[int, str]] = []
        fallback: List[Tuple[int, str]] = []
        for i in range(cnt.value):
            props = VkPhysProps()
            vk.vkGetPhysicalDeviceProperties(devs[i], ctypes.byref(props))
            name = props.deviceName.decode("utf-8", errors="replace")
            if props.deviceType == 2:
                discrete.append((i, name))
            elif props.deviceType in (1, 3):
                fallback.append((i, name))
        return discrete if discrete else fallback
    finally:
        vk.vkDestroyInstance(inst, None)


def build_workspace_tests(
    env: Dict[str, str], allow_warnings: bool
) -> Tuple[List[TestBinary], List[str], float]:
    cmd = [
        "cargo",
        "test",
        "--release",
        "--workspace",
        "--no-run",
        "--message-format=json",
    ]
    t0 = time.monotonic()
    proc = subprocess.run(
        cmd,
        cwd=str(WORKSPACE_ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    elapsed = time.monotonic() - t0
    if proc.returncode != 0:
        sys.stderr.write(proc.stderr)
        for line in proc.stdout.splitlines():
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if obj.get("reason") == "compiler-message":
                rendered = obj.get("message", {}).get("rendered")
                if rendered:
                    sys.stderr.write(rendered)
        raise SystemExit(proc.returncode)

    warnings: List[str] = []
    seen_exes: Dict[Path, TestBinary] = {}

    for line in proc.stdout.splitlines():
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        reason = obj.get("reason")
        if reason == "compiler-message":
            msg = obj.get("message", {})
            if msg.get("level") == "warning":
                text = msg.get("message", "")
                # Skip Cargo's aggregate "N warnings emitted" summary line.
                if re.match(r"^\d+ warnings? emitted$", text):
                    continue
                if re.match(r"^.*generated \d+ warnings?$", text):
                    continue
                warnings.append(msg.get("rendered") or text)
        elif reason == "compiler-artifact":
            if not obj.get("profile", {}).get("test"):
                continue
            exe = obj.get("executable")
            if not exe:
                continue
            exe_path = Path(exe)
            if exe_path in seen_exes:
                continue
            target = obj.get("target", {})
            pkg_id = obj.get("package_id", "")
            # Cargo package_id formats:
            # - "path+file:///.../crates/aegon-abi#0.1.0"
            # - "path+file:///.../crates/aegon-abi#aegon-abi@0.1.0"
            # - "aegon-abi 0.1.0 (path+file://...)"
            pkg_name = target.get("name", "unknown")
            if "#" in pkg_id:
                left, right = pkg_id.rsplit("#", 1)
                if "@" in right:
                    pkg_name = right.split("@", 1)[0]
                else:
                    pkg_name = left.rstrip("/").rsplit("/", 1)[-1]
            elif " " in pkg_id:
                pkg_name = pkg_id.split(" ", 1)[0]
            kinds = target.get("kind") or ["unknown"]
            seen_exes[exe_path] = TestBinary(
                package=pkg_name,
                target_name=target.get("name", exe_path.stem),
                target_kind=kinds[0],
                executable=exe_path,
            )

    if warnings and not allow_warnings:
        sys.stderr.write(f"\nERROR: build produced {len(warnings)} compiler warning(s):\n")
        for w in warnings:
            sys.stderr.write(w)
            if not w.endswith("\n"):
                sys.stderr.write("\n")
        raise SystemExit(1)

    binaries = sorted(
        seen_exes.values(), key=lambda b: (b.package, b.target_kind, b.target_name)
    )
    return binaries, warnings, elapsed


def list_tests_in_binary(exe: Path, env: Dict[str, str]) -> List[str]:
    proc = subprocess.run(
        [str(exe), "--list", "--format", "terse"],
        cwd=str(WORKSPACE_ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"failed to list tests in {exe}: {proc.stderr.strip()}"
        )
    tests: List[str] = []
    for line in proc.stdout.splitlines():
        if line.endswith(": test"):
            tests.append(line[: -len(": test")])
    return tests


def matches_rule(test_name: str, rule: str) -> bool:
    if rule == "all":
        return True
    if rule.startswith("prefix:"):
        return test_name.startswith(rule[len("prefix:") :])
    if rule.startswith("suffix:"):
        return test_name.endswith(rule[len("suffix:") :])
    return test_name == rule


def is_binary_gpu(binary: TestBinary) -> bool:
    if binary.package == "aegon-vulkan":
        return True
    if binary.package == "aegon-abi" and binary.target_kind == "test":
        return True
    return False


def sanitize_id(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name)


def load_last_full_pass(cache_dir: Path) -> Optional[dict]:
    p = cache_dir / "last_full_cpu_pass.json"
    if not p.is_file():
        return None
    try:
        data = json.loads(p.read_text())
        if isinstance(data, dict) and isinstance(data.get("cpu_oracle_source_hash"), str):
            return data
    except Exception:
        return None
    return None


def save_last_full_pass(cache_dir: Path, oracle_hash: str, pure_cpu_tests: List[str]) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    target = cache_dir / "last_full_cpu_pass.json"
    tmp = cache_dir / f"last_full_cpu_pass.json.tmp.{os.getpid()}"
    payload = {
        "cpu_oracle_source_hash": oracle_hash,
        "passed_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "pure_cpu_self_tests": sorted(pure_cpu_tests),
    }
    tmp.write_text(json.dumps(payload, indent=2) + "\n")
    os.replace(tmp, target)


def parse_libtest_counts(output: str) -> Tuple[int, int, int, bool]:
    passed = failed = ignored = 0
    found = False
    for m in re.finditer(
        r"test result: (?:ok|FAILED)\. (\d+) passed; (\d+) failed; (\d+) ignored;",
        output,
    ):
        found = True
        passed += int(m.group(1))
        failed += int(m.group(2))
        ignored += int(m.group(3))
    return passed, failed, ignored, found


def run_one_job(
    job: TestJob,
    lane: str,
    base_env: Dict[str, str],
    vk_device: Optional[int],
    log_dir: Path,
) -> JobResult:
    env = dict(base_env)
    if vk_device is not None:
        env["AEGON_VK_DEVICE"] = str(vk_device)
    cmd = [str(job.executable)] + job.filter_args + [f"--test-threads={job.test_threads}"]
    log_path = log_dir / f"{sanitize_id(job.job_id)}.log"
    t0 = time.monotonic()
    proc = subprocess.run(
        cmd,
        cwd=str(WORKSPACE_ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    elapsed = time.monotonic() - t0
    header = (
        f"# job: {job.display_name}\n"
        f"# lane: {lane}"
        + (f" (AEGON_VK_DEVICE={vk_device})" if vk_device is not None else "")
        + f"\n# cmd: {' '.join(cmd)}\n"
        f"# elapsed: {elapsed:.2f}s  rc: {proc.returncode}\n\n"
    )
    log_path.write_text(header + proc.stdout)
    passed, failed, ignored, found = parse_libtest_counts(proc.stdout)
    return JobResult(
        job=job,
        lane=lane,
        returncode=proc.returncode,
        passed=passed,
        failed=failed,
        ignored=ignored,
        elapsed_s=elapsed,
        log_path=log_path,
        summary_found=found,
    )


def plan_jobs(
    binaries: List[TestBinary],
    skip_pure_cpu: bool,
) -> Tuple[List[TestJob], List[TestJob], List[Tuple[str, str]], List[str]]:
    gpu_jobs: List[TestJob] = []
    cpu_jobs: List[TestJob] = []
    skipped_pure_cpu: List[Tuple[str, str]] = []
    ran_pure_cpu: List[str] = []

    for b in binaries:
        if not b.tests:
            continue
        key = (b.package, b.target_name)
        base_name = f"{b.package}/{b.target_name}"
        rule = PURE_CPU_SELF_TEST_RULES.get(key)
        always_cpu = set(MIXED_ALWAYS_CPU_TESTS.get(key, ()))
        gpu_bin = is_binary_gpu(b)

        if gpu_bin and (rule is not None or always_cpu):
            # Mixed binary: split cleanly into GPU tests, always-on CPU tests, and pure-CPU self-tests.
            pure_cpu_tests: List[str] = []
            normal_cpu_tests: List[str] = []
            gpu_tests: List[str] = []
            for t in b.tests:
                if rule is not None and matches_rule(t, rule):
                    pure_cpu_tests.append(t)
                elif t in always_cpu:
                    normal_cpu_tests.append(t)
                else:
                    gpu_tests.append(t)

            if gpu_tests:
                disp = f"{base_name}[gpu]"
                gpu_jobs.append(
                    TestJob(
                        job_id=disp,
                        display_name=disp,
                        executable=b.executable,
                        is_gpu=True,
                        is_pure_cpu_self_test=False,
                        filter_args=gpu_tests + ["--exact"],
                        test_threads=1,
                        core_weight=2,
                        est_secs=ESTIMATED_SECS.get(disp, 30.0),
                        expected_tests=len(gpu_tests),
                    )
                )
            if normal_cpu_tests:
                disp = f"{base_name}[cpu-other]"
                cpu_jobs.append(
                    TestJob(
                        job_id=disp,
                        display_name=disp,
                        executable=b.executable,
                        is_gpu=False,
                        is_pure_cpu_self_test=False,
                        filter_args=normal_cpu_tests + ["--exact"],
                        test_threads=1,
                        core_weight=2,
                        est_secs=5.0,
                        expected_tests=len(normal_cpu_tests),
                    )
                )
            for t in pure_cpu_tests:
                fq = f"{base_name} :: {t}"
                if skip_pure_cpu:
                    skipped_pure_cpu.append((base_name, t))
                else:
                    ran_pure_cpu.append(fq)
                    disp = f"{base_name}[{t}]"
                    weight = 8 if b.target_name == "spec_mtp_wiring" else 6
                    cpu_jobs.append(
                        TestJob(
                            job_id=disp,
                            display_name=disp,
                            executable=b.executable,
                            is_gpu=False,
                            is_pure_cpu_self_test=True,
                            filter_args=[t, "--exact"],
                            test_threads=1,
                            core_weight=weight,
                            est_secs=ESTIMATED_SECS.get(disp, 120.0),
                            expected_tests=1,
                        )
                    )
        elif not gpu_bin and rule == "all":
            if skip_pure_cpu:
                for t in b.tests:
                    skipped_pure_cpu.append((base_name, t))
            else:
                for t in b.tests:
                    ran_pure_cpu.append(f"{base_name} :: {t}")
                threads, weight = CPU_JOB_TUNING.get(key, (1, 8))
                cpu_jobs.append(
                    TestJob(
                        job_id=base_name,
                        display_name=base_name,
                        executable=b.executable,
                        is_gpu=False,
                        is_pure_cpu_self_test=True,
                        filter_args=[],
                        test_threads=threads,
                        core_weight=weight,
                        est_secs=ESTIMATED_SECS.get(base_name, 120.0),
                        expected_tests=len(b.tests),
                    )
                )
        elif gpu_bin:
            gpu_jobs.append(
                TestJob(
                    job_id=base_name,
                    display_name=base_name,
                    executable=b.executable,
                    is_gpu=True,
                    is_pure_cpu_self_test=False,
                    filter_args=[],
                    test_threads=1,
                    core_weight=2,
                    est_secs=ESTIMATED_SECS.get(base_name, 10.0),
                    expected_tests=len(b.tests),
                )
            )
        else:
            threads, weight = CPU_JOB_TUNING.get(key, (1, 2))
            cpu_jobs.append(
                TestJob(
                    job_id=base_name,
                    display_name=base_name,
                    executable=b.executable,
                    is_gpu=False,
                    is_pure_cpu_self_test=False,
                    filter_args=[],
                    test_threads=threads,
                    core_weight=weight,
                    est_secs=ESTIMATED_SECS.get(base_name, 2.0),
                    expected_tests=len(b.tests),
                )
            )

    # Longest Processing Time first so heavy jobs start immediately.
    gpu_jobs.sort(key=lambda j: (-j.est_secs, j.display_name))
    cpu_jobs.sort(key=lambda j: (-j.est_secs, j.display_name))
    return gpu_jobs, cpu_jobs, skipped_pure_cpu, ran_pure_cpu


def detect_physical_cores() -> int:
    try:
        core_ids = set()
        for p in Path("/sys/devices/system/cpu").glob("cpu[0-9]*/topology/core_id"):
            pkg_p = p.parent / "physical_package_id"
            pkg = pkg_p.read_text().strip() if pkg_p.is_file() else "0"
            core_ids.add((pkg, p.read_text().strip()))
        if core_ids:
            return len(core_ids)
    except Exception:
        pass
    return max(4, (os.cpu_count() or 8) // 2)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Two-GPU + multi-core parallel test runner for Aegon."
    )
    lane_grp = parser.add_mutually_exclusive_group()
    lane_grp.add_argument(
        "--full",
        action="store_true",
        help="Run all workspace tests including pure-CPU self-tests (default).",
    )
    lane_grp.add_argument(
        "--quick",
        action="store_true",
        help="Skip slow pure-CPU self-tests if CPU oracle hash matches last full pass.",
    )
    parser.add_argument(
        "--recompute",
        action="store_true",
        help="Set AEGON_TEST_REF=recompute to regenerate all stored CPU references.",
    )
    parser.add_argument(
        "--no-ref-cache",
        action="store_true",
        help="Set AEGON_TEST_REF=off to bypass stored CPU references.",
    )
    parser.add_argument(
        "--gpus",
        type=str,
        default=None,
        help="Comma-separated AEGON_VK_DEVICE indices (default: auto-detect discrete GPUs).",
    )
    parser.add_argument(
        "--cpu-cores",
        type=int,
        default=None,
        help="Core-weight budget for non-GPU pool (default: min(20, max(4, ncpu - 4))).",
    )
    parser.add_argument(
        "--log-dir",
        type=str,
        default=None,
        help="Directory for per-binary test logs.",
    )
    parser.add_argument(
        "--allow-warnings",
        action="store_true",
        help="Do not fail the run on compiler warnings.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Build, classify, and print planned GPU/CPU jobs without running them.",
    )
    args = parser.parse_args()

    t_wall_start = time.monotonic()
    env = dict(os.environ)
    cargo_bin = os.path.expanduser("~/.cargo/bin")
    if os.path.isdir(cargo_bin) and cargo_bin not in env.get("PATH", "").split(":"):
        env["PATH"] = f"{cargo_bin}:{env.get('PATH', '')}"

    if args.recompute:
        env["AEGON_TEST_REF"] = "recompute"
    elif args.no_ref_cache:
        env["AEGON_TEST_REF"] = "off"

    target_dir = Path(env.get("CARGO_TARGET_DIR") or (WORKSPACE_ROOT / "target"))
    cache_dir = resolve_cache_dir()
    log_dir = (
        Path(args.log_dir)
        if args.log_dir
        else target_dir / "test-all-logs"
    )
    log_dir.mkdir(parents=True, exist_ok=True)

    # Detect Vulkan GPUs
    detected = detect_vulkan_discrete_gpus()
    if args.gpus is not None:
        gpu_ids = [int(x.strip()) for x in args.gpus.split(",") if x.strip()]
        name_map = dict(detected)
        gpu_lanes = [(gid, name_map.get(gid, f"Vulkan device {gid}")) for gid in gpu_ids]
    else:
        gpu_lanes = detected if detected else [(0, "default Vulkan device")]

    ncpu = os.cpu_count() or 8
    phys_cores = detect_physical_cores()
    cpu_budget = args.cpu_cores if args.cpu_cores is not None else max(4, phys_cores)
    ref_mode = env.get("AEGON_TEST_REF", "use") or "use"
    lane_mode = "quick" if args.quick else "full"

    oracle_hash, oracle_file_count = compute_cpu_oracle_source_hash()
    last_full = load_last_full_pass(cache_dir)

    skip_pure_cpu = False
    quick_reason = ""
    if args.quick:
        if last_full is None:
            quick_reason = f"no prior full pass recorded in {cache_dir / 'last_full_cpu_pass.json'}"
        elif last_full.get("cpu_oracle_source_hash") != oracle_hash:
            old_h = str(last_full.get("cpu_oracle_source_hash", ""))[:12]
            quick_reason = f"CPU oracle source hash changed ({old_h} -> {oracle_hash[:12]})"
        else:
            skip_pure_cpu = True
            quick_reason = (
                f"CPU oracle source hash {oracle_hash[:12]} matches last full pass "
                f"({last_full.get('passed_at_utc', 'unknown')})"
            )

    print(f"=== Aegon Workspace Test Runner ({lane_mode} lane, AEGON_TEST_REF={ref_mode}) ===", flush=True)
    print(f"Cache dir   : {cache_dir}", flush=True)
    print(f"Log dir     : {log_dir}", flush=True)
    print(f"Oracle hash : {oracle_hash[:16]}... ({oracle_file_count} files)", flush=True)
    print(
        "GPU lanes   : "
        + ", ".join(f"gpu{i}->AEGON_VK_DEVICE={gid} ({name})" for i, (gid, name) in enumerate(gpu_lanes)),
        flush=True,
    )
    print(f"CPU pool    : weight budget {cpu_budget} (host has {phys_cores} physical / {ncpu} logical cores)", flush=True)

    # 1. Build all workspace test binaries once and check 0 warnings
    print("\n[1/3] Building workspace test binaries (--release --workspace --no-run)...", flush=True)
    binaries, warnings, build_s = build_workspace_tests(env, args.allow_warnings)
    verify_oracle_hash_matches_build(oracle_hash, target_dir)
    print(
        f"Build OK in {build_s:.2f}s: {len(binaries)} test binaries, {len(warnings)} warnings.",
        flush=True,
    )

    # 2. Discover exact test lists
    zero_test_bins: List[str] = []
    total_discovered = 0
    for b in binaries:
        b.tests = list_tests_in_binary(b.executable, env)
        total_discovered += len(b.tests)
        if not b.tests:
            zero_test_bins.append(f"{b.package}/{b.target_name}")

    gpu_jobs, cpu_jobs, skipped_pure_cpu, ran_pure_cpu = plan_jobs(binaries, skip_pure_cpu)

    if args.quick:
        if skip_pure_cpu:
            print(
                f"\n[quick lane] Skipping {len(skipped_pure_cpu)} pure-CPU-backend self-test(s): {quick_reason}",
                flush=True,
            )
            for bin_name, tname in skipped_pure_cpu:
                print(f"  - SKIP {bin_name} :: {tname}", flush=True)
        else:
            print(
                f"\n[quick lane] Running all pure-CPU-backend self-tests ({quick_reason})",
                flush=True,
            )

    planned_tests = sum(j.expected_tests for j in gpu_jobs) + sum(j.expected_tests for j in cpu_jobs)
    assert planned_tests + len(skipped_pure_cpu) == total_discovered, (
        f"Test accounting mismatch: planned={planned_tests} + skipped={len(skipped_pure_cpu)} != discovered={total_discovered}"
    )
    if not gpu_jobs:
        raise RuntimeError("Classification error: 0 GPU jobs found (expected aegon-vulkan / aegon-abi GPU tests)")

    if args.dry_run:
        print(f"\n[dry-run] Planned {len(gpu_jobs)} GPU jobs:")
        for j in gpu_jobs:
            print(f"  GPU  {j.display_name:<58s} tests={j.expected_tests:3d} est={j.est_secs:5.1f}s")
        print(f"\n[dry-run] Planned {len(cpu_jobs)} CPU jobs:")
        for j in cpu_jobs:
            print(
                f"  CPU  {j.display_name:<58s} tests={j.expected_tests:3d} "
                f"threads={j.test_threads} weight={j.core_weight:2d} est={j.est_secs:5.1f}s"
            )
        print(
            f"\n[dry-run] Total discovered={total_discovered}, planned={planned_tests}, "
            f"skipped_quick={len(skipped_pure_cpu)}, zero_test_bins={len(zero_test_bins)}"
        )
        return 0

    print(
        f"\n[2/3] Running {len(gpu_jobs)} GPU job(s) across {len(gpu_lanes)} GPU(s) + "
        f"{len(cpu_jobs)} CPU job(s) ({planned_tests} tests; {len(zero_test_bins)} zero-test binaries)...",
        flush=True,
    )

    results: List[JobResult] = []
    results_lock = threading.Lock()
    print_lock = threading.Lock()

    def record_result(res: JobResult) -> None:
        with results_lock:
            results.append(res)
        status = "OK" if (res.returncode == 0 and res.failed == 0 and res.summary_found) else "FAIL"
        with print_lock:
            print(
                f"  [{res.lane:5s}] {res.job.display_name:<58s} {status:4s} "
                f"{res.passed:3d} pass, {res.failed:2d} fail, {res.ignored:2d} ign  ({res.elapsed_s:6.2f}s)",
                flush=True,
            )

    # GPU lane workers: each worker owns ONE GPU exclusively (1 process at a time).
    gpu_queue = list(gpu_jobs)
    gpu_q_lock = threading.Lock()

    def gpu_worker(lane_idx: int, vk_dev_id: int) -> None:
        lane_name = f"gpu{lane_idx}"
        while True:
            with gpu_q_lock:
                if not gpu_queue:
                    return
                job = gpu_queue.pop(0)
            res = run_one_job(job, lane_name, env, vk_dev_id, log_dir)
            record_result(res)

    # CPU pool scheduler with core-weight budget.
    cpu_pending = list(cpu_jobs)
    cpu_cond = threading.Condition()
    cpu_used_weight = 0
    cpu_active_threads: List[threading.Thread] = []

    def cpu_job_runner(job: TestJob) -> None:
        nonlocal cpu_used_weight
        try:
            res = run_one_job(job, "cpu", env, None, log_dir)
            record_result(res)
        finally:
            with cpu_cond:
                cpu_used_weight -= job.core_weight
                cpu_cond.notify_all()

    def cpu_dispatcher() -> None:
        nonlocal cpu_used_weight
        while True:
            with cpu_cond:
                if not cpu_pending:
                    return
                picked_idx: Optional[int] = None
                for idx, job in enumerate(cpu_pending):
                    if cpu_used_weight + job.core_weight <= cpu_budget or cpu_used_weight == 0:
                        picked_idx = idx
                        break
                if picked_idx is None:
                    cpu_cond.wait()
                    continue
                job = cpu_pending.pop(picked_idx)
                cpu_used_weight += job.core_weight
            t = threading.Thread(target=cpu_job_runner, args=(job,), daemon=False)
            cpu_active_threads.append(t)
            t.start()

    t_run_start = time.monotonic()
    threads: List[threading.Thread] = []
    for lane_idx, (gid, _gname) in enumerate(gpu_lanes):
        t = threading.Thread(target=gpu_worker, args=(lane_idx, gid), daemon=False)
        threads.append(t)
        t.start()
    disp_t = threading.Thread(target=cpu_dispatcher, daemon=False)
    disp_t.start()

    for t in threads:
        t.join()
    disp_t.join()
    for t in cpu_active_threads:
        t.join()

    # Check doc-tests too (fast, ensures 100% parity with `cargo test --release --workspace`).
    t_doc = time.monotonic()
    doc_proc = subprocess.run(
        ["cargo", "test", "--release", "--workspace", "--doc"],
        cwd=str(WORKSPACE_ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    doc_elapsed = time.monotonic() - t_doc
    (log_dir / "doctests.log").write_text(doc_proc.stdout)
    doc_passed, doc_failed, doc_ignored, _ = parse_libtest_counts(doc_proc.stdout)

    run_s = time.monotonic() - t_run_start
    wall_s = time.monotonic() - t_wall_start

    # 3. Summary table
    print("\n[3/3] Summary (sorted by wall time):", flush=True)
    print(
        f"{'Lane':<6s} {'Binary / Slice':<58s} {'St':<4s} {'Pass':>5s} {'Fail':>5s} {'Ign':>4s} {'Time':>8s}",
        flush=True,
    )
    print("-" * 96, flush=True)
    for res in sorted(results, key=lambda r: -r.elapsed_s):
        st = "OK" if (res.returncode == 0 and res.failed == 0 and res.summary_found) else "FAIL"
        print(
            f"{res.lane:<6s} {res.job.display_name:<58s} {st:<4s} "
            f"{res.passed:5d} {res.failed:5d} {res.ignored:4d} {res.elapsed_s:7.2f}s",
            flush=True,
        )
    print("-" * 96, flush=True)

    tot_pass = sum(r.passed for r in results) + doc_passed
    tot_fail = sum(r.failed for r in results) + doc_failed
    tot_ign = sum(r.ignored for r in results) + doc_ignored
    bad_jobs = [r for r in results if r.returncode != 0 or r.failed > 0 or not r.summary_found]

    lane_totals: Dict[str, Tuple[int, float]] = {}
    for r in results:
        cnt, sec = lane_totals.get(r.lane, (0, 0.0))
        lane_totals[r.lane] = (cnt + 1, sec + r.elapsed_s)

    print(
        "Lane totals : "
        + ", ".join(
            f"{ln}={cnt} jobs ({sec:.1f}s sum)"
            for ln, (cnt, sec) in sorted(lane_totals.items())
        ),
        flush=True,
    )
    print(
        f"Doc-tests   : {doc_passed} passed, {doc_failed} failed, {doc_ignored} ignored ({doc_elapsed:.2f}s)",
        flush=True,
    )
    print(
        f"Zero-test   : {len(zero_test_bins)} binaries ({', '.join(zero_test_bins)})",
        flush=True,
    )
    print(
        f"TOTAL       : {tot_pass} passed; {tot_fail} failed; {tot_ign} ignored; "
        f"{len(skipped_pure_cpu)} skipped (--quick); {len(warnings)} warnings | "
        f"build={build_s:.2f}s run={run_s:.2f}s wall={wall_s:.2f}s",
        flush=True,
    )

    if bad_jobs or doc_proc.returncode != 0 or doc_failed > 0:
        print("\nFAILURES DETECTED:", flush=True)
        for r in bad_jobs:
            print(f"\n--- {r.job.display_name} (rc={r.returncode}, log={r.log_path}) ---", flush=True)
            tail = r.log_path.read_text().splitlines()[-40:]
            print("\n".join(tail), flush=True)
        if doc_proc.returncode != 0 or doc_failed > 0:
            print(f"\n--- doctests (rc={doc_proc.returncode}, log={log_dir / 'doctests.log'}) ---", flush=True)
            print(doc_proc.stdout[-2000:], flush=True)
        return 1

    # Sanity check: executed + ignored == planned
    if tot_pass + tot_ign != planned_tests + doc_passed + doc_ignored:
        print(
            f"ERROR: count mismatch: pass({tot_pass}) + ign({tot_ign}) != planned({planned_tests}) + doc({doc_passed + doc_ignored})",
            file=sys.stderr,
        )
        return 1

    # Record clean full CPU pass when pure-CPU self-tests actually ran and cache is enabled.
    if not skip_pure_cpu and ref_mode.lower() not in ("off", "0", "false", "disable", "disabled"):
        save_last_full_pass(cache_dir, oracle_hash, ran_pure_cpu)
        print(
            f"Recorded full CPU oracle pass ({oracle_hash[:12]}) -> {cache_dir / 'last_full_cpu_pass.json'}",
            flush=True,
        )

    return 0


if __name__ == "__main__":
    sys.exit(main())
