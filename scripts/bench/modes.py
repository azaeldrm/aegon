from __future__ import annotations

import contextlib
import datetime as dt
import json
import os
import posixpath
import re
import shlex
import signal
import subprocess
import tempfile
import threading
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from .adb import (
    AdbClient,
    AdbError,
    assert_safe_write_path,
    emit_progress,
    run_dir_for,
    tmp_dir_for,
    validate_run_id,
)
from .metrics import (
    DEFAULT_MAX_SWAP_MIB,
    DEFAULT_MAX_TEMP_C,
    ValidityThresholds,
    analyze_memory,
    build_sampler_script,
    detect_repetition_loop,
    evaluate_validity,
    parse_aegon_stats,
    parse_mem_csv_checked,
    parse_sampler_stdout,
    scan_logcat_faults,
)
from .preflight import (
    DEFAULT_EXTRA_FORCE_STOP,
    DEFAULT_MIN_BATTERY,
    PreflightConfig,
    PreflightError,
    run_preflight,
)
from .report import build_site_rows, build_suite_site_rows, summarize_bench_runs
from .staging import push_draft_dir, stage_binaries, stage_draft_dir_lan, stage_file_lan

DEFAULT_QUALIFY_PROMPT = (
    "What is the capital of France, and what river flows through it? Answer in two short sentences."
)
VALID_BACKENDS = frozenset({"cpu", "hexagon", "vulkan"})
VALID_MODES = frozenset({"qualify", "bench"})
VALID_AUTO_EXPECTATIONS = frozenset({"accelerator", "hexagon", "vulkan", "any"})
DEFAULT_BACKENDS = ("hexagon", "vulkan")
DEFAULT_MAX_CTX = 4096
DEFAULT_MAX_TOKENS = 128
DEFAULT_QUALIFY_TOKENS = 48

_ENV_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_BYTES_RE = re.compile(r"^\s*(\d+)\b")
_MANIFEST_ROOT_KEYS = frozenset({"name", "defaults", "runs", "models"})
_MANIFEST_PATH_KEYS = frozenset({"dist_dir", "prompt_file", "stage_lan", "push_model", "stage_draft_lan", "push_draft"})
_MANIFEST_BOOL_KEYS = frozenset(
    {"with_drafter", "include_plain_baseline", "moe_prewarm", "overwrite_model", "skip_force_stop"}
)
_MANIFEST_INT_KEYS = frozenset(
    {"max_ctx", "max_tokens", "qualify_tokens", "loops", "repeats", "min_battery", "mem_margin_mb", "lan_port"}
)
_MANIFEST_FLOAT_KEYS = frozenset({"model_size_gib", "model_size_gb", "max_temp_c", "min_avail_mib", "max_swap_mib"})
_MANIFEST_STR_KEYS = frozenset(
    {
        "mode",
        "model",
        "model_name",
        "aegon_cli",
        "dsp_dir",
        "draft_model",
        "drafter_backend",
        "qualify_prompt",
        "expect_auto_backend",
        "lan_host",
        "limit_rate",
        "model_sha256",
        "run_id",
    }
)
_MANIFEST_KEYS = (
    _MANIFEST_PATH_KEYS
    | _MANIFEST_BOOL_KEYS
    | _MANIFEST_INT_KEYS
    | _MANIFEST_FLOAT_KEYS
    | _MANIFEST_STR_KEYS
    | frozenset({"modes", "backends", "keep_packages"})
)


class _TerminatedError(BaseException):
    pass


@contextlib.contextmanager
def _sigterm_guard() -> Iterator[None]:
    if threading.current_thread() is not threading.main_thread():
        yield
        return

    def _handle_sigterm(signum: int, frame: Any) -> None:
        raise _TerminatedError(f"received signal {signum}")

    prev = signal.getsignal(signal.SIGTERM)
    signal.signal(signal.SIGTERM, _handle_sigterm)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, prev)


def validate_backend(name: str) -> str:
    if not isinstance(name, str):
        raise ValueError(f"invalid backend: {name!r}")
    normalized = name.strip().lower()
    if normalized not in VALID_BACKENDS:
        allowed = ", ".join(sorted(VALID_BACKENDS))
        raise ValueError(f"invalid backend {name!r}; expected one of: {allowed}")
    return normalized


def load_prompt_512() -> str:
    return (Path(__file__).resolve().parent / "prompt_512.txt").read_text(encoding="utf-8")


def generate_run_id(prefix: str = "bench") -> str:
    ts = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d-%H%M%S")
    return validate_run_id(f"{prefix}-{ts}-{os.getpid()}")


@dataclass
class RunConfig:
    mode: str
    serial: str
    model: str
    model_name: str | None = None
    model_size_gib: float | None = None
    model_size_gb: float | None = None
    dist_dir: Path | None = None
    aegon_cli: str | None = None
    dsp_dir: str | None = None
    draft_model: str | None = None
    with_drafter: bool = False
    include_plain_baseline: bool = False
    drafter_backend: str = "vulkan"
    backends: tuple[str, ...] = DEFAULT_BACKENDS
    max_ctx: int = DEFAULT_MAX_CTX
    max_tokens: int = DEFAULT_MAX_TOKENS
    qualify_tokens: int = DEFAULT_QUALIFY_TOKENS
    qualify_prompt: str = DEFAULT_QUALIFY_PROMPT
    prompt_file: Path | None = None
    loops: int | None = None
    moe_prewarm: bool = False
    repeats: int = 1
    min_battery: int = DEFAULT_MIN_BATTERY
    max_temp_c: float = DEFAULT_MAX_TEMP_C
    min_avail_mib: float = 0.0
    max_swap_mib: float = DEFAULT_MAX_SWAP_MIB
    mem_margin_mb: int | None = None
    expect_auto_backend: str = "accelerator"
    stage_lan: Path | None = None
    lan_host: str | None = None
    lan_port: int = 0
    limit_rate: str | None = None
    push_model: Path | None = None
    stage_draft_lan: Path | None = None
    push_draft: Path | None = None
    overwrite_model: bool = False
    model_sha256: str | None = None
    run_id: str | None = None
    keep_packages: tuple[str, ...] = ()
    extra_force_stop: tuple[str, ...] = DEFAULT_EXTRA_FORCE_STOP
    skip_force_stop: bool = False
    extra_env: dict[str, str] = field(default_factory=dict)


def _size_fields(
    model_size_bytes: int | None,
    model_size_gib: float | None,
    model_size_decimal_gb: float | None,
) -> dict[str, Any]:
    return {
        "model_size_bytes": model_size_bytes,
        "model_size_gib": round(model_size_gib, 2) if model_size_gib is not None else None,
        "model_size_decimal_gb": round(model_size_decimal_gb, 2) if model_size_decimal_gb is not None else None,
    }


def _preflight_config(config: RunConfig) -> PreflightConfig:
    return PreflightConfig(
        min_battery=config.min_battery,
        max_temp_c=config.max_temp_c,
        min_avail_mib=config.min_avail_mib,
        extra_force_stop=config.extra_force_stop,
        keep_packages=config.keep_packages,
        skip_force_stop=config.skip_force_stop,
    )


@dataclass
class DeviceArtifacts:
    run_id: str
    run_dir: str
    tmp_dir: str
    logs_dir: str
    bin_dir: str
    dsp_dir: str
    aegon_cli: str
    model_path: str
    model_sha256: str | None
    model_size_bytes: int | None
    model_size_gib: float | None
    model_size_decimal_gb: float | None
    binary_sha256: dict[str, str]
    draft_sha256: dict[str, str] = field(default_factory=dict)
    aegon_probe: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "run_dir": self.run_dir,
            "tmp_dir": self.tmp_dir,
            "logs_dir": self.logs_dir,
            "bin_dir": self.bin_dir,
            "dsp_dir": self.dsp_dir,
            "aegon_cli": self.aegon_cli,
            "aegon_probe": self.aegon_probe,
            "model_path": self.model_path,
            "model_sha256": self.model_sha256,
            **_size_fields(self.model_size_bytes, self.model_size_gib, self.model_size_decimal_gb),
            "binary_sha256": dict(self.binary_sha256),
            "draft_sha256": dict(self.draft_sha256),
        }


def _push_text_file(adb: AdbClient, content: str, remote_path: str, *, executable: bool = False) -> str:
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False, newline="\n") as fh:
        fh.write(content)
        local_tmp = Path(fh.name)
    try:
        return adb.push_verified(local_tmp, remote_path, executable=executable)
    finally:
        local_tmp.unlink(missing_ok=True)


def _query_remote_size_bytes(adb: AdbClient, remote_path: str) -> int | None:
    q = shlex.quote(remote_path)
    proc = adb.shell(f"stat -c %s {q} 2>/dev/null || wc -c < {q} 2>/dev/null", check=False)
    if proc.returncode != 0:
        return None
    match = _BYTES_RE.match(proc.stdout or "")
    if not match:
        return None
    size_bytes = int(match.group(1))
    return size_bytes if size_bytes > 0 else None


def _resolve_model_sizes(
    adb: AdbClient,
    model_path: str,
    model_size_gib: float | None,
    model_size_gb: float | None,
) -> tuple[int | None, float | None, float | None]:
    if model_size_gib is not None:
        return (None, model_size_gib, model_size_gib * (1024.0**3) / (1000.0**3))
    if model_size_gb is not None:
        return (None, model_size_gb * (1000.0**3) / (1024.0**3), model_size_gb)
    size_bytes = _query_remote_size_bytes(adb, model_path)
    if size_bytes is None:
        return (None, None, None)
    return (size_bytes, size_bytes / (1024.0**3), size_bytes / (1000.0**3))


def _prepare_artifacts(adb: AdbClient, config: RunConfig, run_id: str) -> DeviceArtifacts:
    rdir = run_dir_for(run_id)
    tdir = tmp_dir_for(run_id)
    ldir = f"{rdir}/logs"
    adb.shell(f"mkdir -p {shlex.quote(tdir)} {shlex.quote(ldir)}", check=True)

    binary_sha: dict[str, str] = {}
    aegon_probe: str | None = None
    if config.dist_dir is not None:
        staged = stage_binaries(adb, config.dist_dir, rdir)
        bin_dir = staged.bin_dir
        dsp_dir = config.dsp_dir or staged.dsp_dir
        cli_path = staged.aegon_cli
        aegon_probe = staged.aegon_probe
        binary_sha = staged.sha256
    else:
        cli_path = config.aegon_cli or f"{rdir}/bin/aegon-cli"
        bin_dir = posixpath.dirname(cli_path) or f"{rdir}/bin"
        dsp_dir = config.dsp_dir or f"{rdir}/dsp"
        for label, path in (
            ("aegon-cli", cli_path),
            ("libaegon.so", f"{bin_dir}/libaegon.so"),
            ("libaegon_dsp_skel.so", f"{dsp_dir}/libaegon_dsp_skel.so"),
            ("libaegon_dsp_skel_v68.so", f"{dsp_dir}/libaegon_dsp_skel_v68.so"),
        ):
            sha = adb.sha256_remote(path)
            if sha is not None:
                binary_sha[label] = sha

    model_path = config.model
    verified_model_sha: str | None = None
    if config.stage_lan is not None:
        assert_safe_write_path(model_path, run_id=run_id, allow_shared_model=True)
        verified_model_sha = stage_file_lan(
            adb,
            config.stage_lan,
            model_path,
            advertise_host=config.lan_host,
            port=config.lan_port,
            limit_rate=config.limit_rate,
            overwrite_existing=config.overwrite_model,
        )
    elif config.push_model is not None:
        assert_safe_write_path(model_path, run_id=run_id, allow_shared_model=True)
        emit_progress("stage", f"push {config.push_model} -> {model_path}")
        verified_model_sha = adb.push_verified(
            config.push_model,
            model_path,
            allow_shared_model=True,
            overwrite_existing=config.overwrite_model,
        )

    if config.model_sha256:
        verified_model_sha = adb.verify_remote_sha256(model_path, config.model_sha256)

    draft_sha: dict[str, str] = {}
    if config.stage_draft_lan is not None and config.draft_model:
        draft_sha = stage_draft_dir_lan(
            adb,
            config.stage_draft_lan,
            config.draft_model,
            advertise_host=config.lan_host,
            port=config.lan_port,
            limit_rate=config.limit_rate,
            overwrite_existing=config.overwrite_model,
        )
    elif config.push_draft is not None and config.draft_model:
        draft_sha = push_draft_dir(
            adb,
            config.push_draft,
            config.draft_model,
            overwrite_existing=config.overwrite_model,
        )

    size_bytes, size_gib, size_decimal_gb = _resolve_model_sizes(
        adb,
        model_path,
        config.model_size_gib,
        config.model_size_gb,
    )

    return DeviceArtifacts(
        run_id=run_id,
        run_dir=rdir,
        tmp_dir=tdir,
        logs_dir=ldir,
        bin_dir=bin_dir,
        dsp_dir=dsp_dir,
        aegon_cli=cli_path,
        model_path=model_path,
        model_sha256=verified_model_sha,
        model_size_bytes=size_bytes,
        model_size_gib=size_gib,
        model_size_decimal_gb=size_decimal_gb,
        binary_sha256=binary_sha,
        draft_sha256=draft_sha,
        aegon_probe=aegon_probe,
    )


def _validate_env_keys(env_vars: dict[str, str], unset_vars: tuple[str, ...] = ()) -> None:
    for key in (*env_vars.keys(), *unset_vars):
        if not _ENV_KEY_RE.fullmatch(key):
            raise ValueError(f"invalid environment variable name: {key!r}")


def _wrap_shell_cmd(
    cmd_str: str,
    artifacts: DeviceArtifacts,
    *,
    env_vars: dict[str, str],
    unset_vars: tuple[str, ...] = (),
) -> str:
    merged: dict[str, str] = {
        "TMPDIR": artifacts.tmp_dir,
        "LD_LIBRARY_PATH": artifacts.bin_dir,
    }
    merged.update(env_vars)
    _validate_env_keys(merged, unset_vars)
    assignments = " ".join(f"{key}={shlex.quote(val)}" for key, val in merged.items())
    if unset_vars:
        unset_cmd = " ".join(shlex.quote(key) for key in unset_vars)
        return f"(unset {unset_cmd}; {assignments} {cmd_str})"
    return f"{assignments} {cmd_str}"


def _build_aegon_argv(
    artifacts: DeviceArtifacts,
    *,
    backend: str,
    max_tokens: int,
    max_ctx: int | None,
    draft_model: str | None = None,
    loops: int | None = None,
    prewarm_wait: bool = False,
    prompt_arg: str | None = None,
) -> list[str]:
    argv = [artifacts.aegon_cli, artifacts.model_path]
    if prompt_arg is not None:
        argv.append(prompt_arg)
    argv.extend(
        [
            "--backend",
            backend,
            "--dsp-dir",
            artifacts.dsp_dir,
            "--max-tokens",
            str(max_tokens),
            "--temp",
            "0",
            "--seed",
            "42",
            "--stats",
        ]
    )
    if max_ctx is not None and max_ctx > 0:
        argv.extend(["--max-ctx", str(max_ctx)])
    if draft_model is not None:
        argv.extend(["--draft-model", draft_model])
    if loops is not None:
        argv.extend(["--loops", str(loops)])
    if prewarm_wait:
        argv.append("--prewarm-wait")
    return argv


def _quote_cmd(argv: list[str], *, raw_shell_args: set[int] | None = None) -> str:
    raw = raw_shell_args or set()
    return " ".join(arg if idx in raw else shlex.quote(arg) for idx, arg in enumerate(argv))


_COHERENCE_WORD_RE = re.compile(r"[a-z0-9]{3,}")


def _first_mismatch(left: str, right: str) -> int | None:
    limit = min(len(left), len(right))
    for i in range(limit):
        if left[i] != right[i]:
            return i
    return None if len(left) == len(right) else limit


def _outputs_coherently_related(cpu_out: str, other_out: str) -> bool:
    cpu_s = cpu_out.strip()
    other_s = other_out.strip()
    if not cpu_s or not other_s:
        return False
    if len(cpu_s) >= 20 and len(other_s) < int(len(cpu_s) * 0.4):
        return False
    mismatch = _first_mismatch(cpu_s, other_s)
    if mismatch is None or mismatch >= 16:
        return True
    if len(cpu_s) < 20 and cpu_s.lower() == other_s.lower():
        return True
    cpu_words = set(_COHERENCE_WORD_RE.findall(cpu_s.lower()))
    other_words = set(_COHERENCE_WORD_RE.findall(other_s.lower()))
    if cpu_words and other_words:
        overlap = len(cpu_words & other_words) / min(len(cpu_words), len(other_words))
        if overlap >= 0.25:
            return True
    return False


def _backend_matches_expectation(active_backend: str | None, expectation: str) -> bool:
    if not active_backend:
        return False
    lower = active_backend.strip().lower()
    exp = expectation.strip().lower()
    if exp == "any":
        return True
    if exp == "accelerator":
        return lower in ("hexagon", "vulkan")
    return lower == exp


def _safe_cleanup(adb: AdbClient, run_id: str) -> dict[str, Any]:
    target = run_dir_for(run_id)
    try:
        result = adb.cleanup_run_dir(run_id)
    except Exception as exc:
        result = {
            "run_dir": target,
            "removed": False,
            "stray_procs": [],
            "error": str(exc),
        }
    emit_progress(
        "cleanup",
        f"run_dir={result.get('run_dir')} removed={result.get('removed')} "
        f"stray_procs={len(result.get('stray_procs') or [])}",
    )
    return result


def _cleanup_passed(cleanup: dict[str, Any]) -> bool:
    return bool(cleanup.get("removed")) and not cleanup.get("stray_procs") and not cleanup.get("error")


def _run_qualify_invocation(
    adb: AdbClient,
    artifacts: DeviceArtifacts,
    *,
    label: str,
    backend: str,
    max_tokens: int,
    max_ctx: int | None,
    prompt_remote: str,
    env_vars: dict[str, str],
    unset_vars: tuple[str, ...] = (),
    draft_model: str | None = None,
    loops: int | None = None,
    timeout: float = 600.0,
) -> dict[str, Any]:
    emit_progress("run", f"qualify start label={label} backend={backend}")
    since_ts = adb.device_timestamp()
    argv = _build_aegon_argv(
        artifacts,
        backend=backend,
        max_tokens=max_tokens,
        max_ctx=max_ctx,
        draft_model=draft_model,
        loops=loops,
        prompt_arg=f'"$(cat {shlex.quote(prompt_remote)})"',
    )
    cmd_str = _quote_cmd(argv, raw_shell_args={2})
    out_log = f"{artifacts.logs_dir}/{label}.out"
    err_log = f"{artifacts.logs_dir}/{label}.err"
    redir_cmd = f"{cmd_str} > {shlex.quote(out_log)} 2> {shlex.quote(err_log)}"
    shell_cmd = _wrap_shell_cmd(redir_cmd, artifacts, env_vars=env_vars, unset_vars=unset_vars)
    proc = adb.shell(shell_cmd, timeout=timeout, check=False)
    out_text = (adb.shell(f"cat {shlex.quote(out_log)}", check=False).stdout or "").replace("\r\n", "\n")
    err_text = (adb.shell(f"cat {shlex.quote(err_log)}", check=False).stdout or "").replace("\r\n", "\n")
    logcat_text, logcat_fallback = adb.logcat_since_info(since_ts)
    faults = scan_logcat_faults(logcat_text, err_text)
    stats = parse_aegon_stats(err_text)
    return {
        "exit_code": proc.returncode,
        "output": out_text,
        "stderr": err_text,
        "stats": stats,
        "logcat_faults": faults,
        "logcat_fallback": logcat_fallback,
    }


def _validate_mem_margin_mb(value: int | None) -> None:
    if value is None:
        return
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError("mem_margin_mb must be an integer >= 0")


def run_qualify(adb: AdbClient, config: RunConfig) -> dict[str, Any]:
    validate_run_config(config)
    drafter_backend = validate_backend(config.drafter_backend)
    run_id = validate_run_id(config.run_id) if config.run_id else generate_run_id("qualify")
    cleanup: dict[str, Any] = {"run_dir": run_dir_for(run_id), "removed": False, "stray_procs": []}
    artifacts_dict: dict[str, Any] = {}
    device: dict[str, Any] = {}
    preflight_dict: dict[str, Any] = {}
    model_size_bytes: int | None = None
    model_size_gib: float | None = None
    model_size_decimal_gb: float | None = None
    checks: dict[str, dict[str, Any]] = {}

    with _sigterm_guard():
        try:
            artifacts = _prepare_artifacts(adb, config, run_id)
            artifacts_dict = artifacts.to_dict()
            model_size_bytes = artifacts.model_size_bytes
            model_size_gib = artifacts.model_size_gib
            model_size_decimal_gb = artifacts.model_size_decimal_gb
            device = adb.device_snapshot(
                probe_bin=artifacts.aegon_probe,
                dsp_dir=artifacts.dsp_dir,
                bin_dir=artifacts.bin_dir,
                tmp_dir=artifacts.tmp_dir,
            )

            pf = run_preflight(adb, _preflight_config(config))
            preflight_dict = pf.to_dict()

            prompt_remote = f"{artifacts.run_dir}/qualify_prompt.txt"
            _push_text_file(adb, config.qualify_prompt, prompt_remote)

            base_env = {**config.extra_env, "AEGON_SPECULATIVE": "0"}
            if config.mem_margin_mb is not None:
                base_env["AEGON_MEM_MARGIN_MB"] = str(config.mem_margin_mb)

            hex_res = _run_qualify_invocation(
                adb,
                artifacts,
                label="hexagon_arch_gate",
                backend="hexagon",
                max_tokens=16,
                max_ctx=config.max_ctx,
                prompt_remote=prompt_remote,
                env_vars=base_env,
                loops=config.loops,
            )
            hex_out = hex_res["output"]
            hex_err = hex_res["stderr"]
            hex_faults = hex_res["logcat_faults"]
            hex_backend = hex_res["stats"].active_backend
            if (
                hex_res["exit_code"] != 0
                and re.search(r"requires hexagon v[0-9a-f]+", hex_err, re.I) is not None
                and not hex_faults
            ):
                checks["hexagon_arch_gate"] = {
                    "passed": True,
                    "status": "clean_arch_gate_reject",
                    "exit_code": hex_res["exit_code"],
                    "logcat_faults": hex_faults,
                    "logcat_fallback": hex_res["logcat_fallback"],
                    "detail": hex_err.strip()[:300],
                }
            elif hex_res["exit_code"] != 0 and "32-bit cdsp address window" in hex_err.lower() and not hex_faults:
                checks["hexagon_arch_gate"] = {
                    "passed": True,
                    "status": "clean_va_budget_reject",
                    "exit_code": hex_res["exit_code"],
                    "logcat_faults": hex_faults,
                    "logcat_fallback": hex_res["logcat_fallback"],
                    "detail": hex_err.strip()[:300],
                }
            elif (
                hex_res["exit_code"] == 0
                and hex_backend == "Hexagon"
                and bool(hex_out.strip())
                and detect_repetition_loop(hex_out) is None
                and not hex_faults
            ):
                checks["hexagon_arch_gate"] = {
                    "passed": True,
                    "status": "hexagon_ok",
                    "exit_code": 0,
                    "active_backend": hex_backend,
                    "logcat_faults": hex_faults,
                    "logcat_fallback": hex_res["logcat_fallback"],
                }
            else:
                checks["hexagon_arch_gate"] = {
                    "passed": False,
                    "status": "failed",
                    "exit_code": hex_res["exit_code"],
                    "active_backend": hex_backend,
                    "repetition_reason": detect_repetition_loop(hex_out),
                    "logcat_faults": hex_faults,
                    "logcat_fallback": hex_res["logcat_fallback"],
                    "detail": hex_err.strip()[:300],
                }
            emit_progress(
                "run",
                f"qualify hexagon_arch_gate {'PASS' if checks['hexagon_arch_gate']['passed'] else 'FAIL'} "
                f"({checks['hexagon_arch_gate']['status']})",
            )

            if config.mem_margin_mb is not None:
                auto_env = dict(base_env)
                auto_unset: tuple[str, ...] = ()
            else:
                auto_env = {k: v for k, v in base_env.items() if k != "AEGON_MEM_MARGIN_MB"}
                auto_unset = ("AEGON_MEM_MARGIN_MB",)
            auto_res = _run_qualify_invocation(
                adb,
                artifacts,
                label="auto_backend_margin",
                backend="auto",
                max_tokens=32,
                max_ctx=config.max_ctx,
                prompt_remote=prompt_remote,
                env_vars=auto_env,
                unset_vars=auto_unset,
                loops=config.loops,
            )
            auto_backend = auto_res["stats"].active_backend
            auto_ok = (
                auto_res["exit_code"] == 0
                and not auto_res["logcat_faults"]
                and _backend_matches_expectation(auto_backend, config.expect_auto_backend)
            )
            checks["auto_backend_margin"] = {
                "passed": auto_ok,
                "status": "ok" if auto_ok else "failed",
                "expected": config.expect_auto_backend,
                "active_backend": auto_backend,
                "exit_code": auto_res["exit_code"],
                "logcat_faults": auto_res["logcat_faults"],
                "logcat_fallback": auto_res["logcat_fallback"],
                "detail": auto_res["stderr"].strip()[:300] if not auto_ok else "",
            }
            emit_progress(
                "run",
                f"qualify auto_backend_margin {'PASS' if auto_ok else 'FAIL'} (backend={auto_backend})",
            )

            cpu_res = _run_qualify_invocation(
                adb,
                artifacts,
                label="parity_cpu",
                backend="cpu",
                max_tokens=config.qualify_tokens,
                max_ctx=config.max_ctx,
                prompt_remote=prompt_remote,
                env_vars=base_env,
                loops=config.loops,
            )
            vk_res = _run_qualify_invocation(
                adb,
                artifacts,
                label="parity_vulkan",
                backend="vulkan",
                max_tokens=config.qualify_tokens,
                max_ctx=config.max_ctx,
                prompt_remote=prompt_remote,
                env_vars=base_env,
                loops=config.loops,
            )
            cpu_out = cpu_res["output"]
            vk_out = vk_res["output"]
            cpu_backend = cpu_res["stats"].active_backend
            vk_backend = vk_res["stats"].active_backend
            cpu_rep = detect_repetition_loop(cpu_out) if cpu_out.strip() else "empty_output"
            vk_rep = detect_repetition_loop(vk_out) if vk_out.strip() else "empty_output"
            parity_faults = list(dict.fromkeys([*cpu_res["logcat_faults"], *vk_res["logcat_faults"]]))
            parity_ok = (
                cpu_res["exit_code"] == 0
                and vk_res["exit_code"] == 0
                and cpu_backend == "Cpu"
                and vk_backend == "Vulkan"
                and cpu_rep is None
                and vk_rep is None
                and not parity_faults
                and cpu_out == vk_out
            )
            mismatch_idx = _first_mismatch(cpu_out, vk_out)
            parity_entry: dict[str, Any] = {
                "passed": parity_ok,
                "status": "bit_identical" if parity_ok else "mismatch_or_error",
                "cpu_exit_code": cpu_res["exit_code"],
                "vulkan_exit_code": vk_res["exit_code"],
                "cpu_backend": cpu_backend,
                "vulkan_backend": vk_backend,
                "cpu_repetition": cpu_rep,
                "vulkan_repetition": vk_rep,
                "logcat_faults": parity_faults,
                "logcat_fallback": bool(cpu_res["logcat_fallback"] or vk_res["logcat_fallback"]),
                "mismatch_index": mismatch_idx,
            }
            if mismatch_idx is not None:
                start = max(0, mismatch_idx - 20)
                parity_entry["cpu_snippet"] = cpu_out[start : mismatch_idx + 40]
                parity_entry["vulkan_snippet"] = vk_out[start : mismatch_idx + 40]
            checks["greedy_cpu_vulkan_parity"] = parity_entry
            emit_progress(
                "run",
                f"qualify greedy_cpu_vulkan_parity {'PASS' if parity_ok else 'FAIL'} ({parity_entry['status']})",
            )

            hex_p_res: dict[str, Any] | None = None
            hex_p_out = ""
            hex_p_backend: str | None = None
            if checks["hexagon_arch_gate"]["passed"] and checks["hexagon_arch_gate"]["status"] == "hexagon_ok":
                hex_p_res = _run_qualify_invocation(
                    adb,
                    artifacts,
                    label="parity_hexagon",
                    backend="hexagon",
                    max_tokens=config.qualify_tokens,
                    max_ctx=config.max_ctx,
                    prompt_remote=prompt_remote,
                    env_vars=base_env,
                    loops=config.loops,
                )
                hex_p_out = hex_p_res["output"]
                hex_p_backend = hex_p_res["stats"].active_backend
                hex_p_rep = detect_repetition_loop(hex_p_out) if hex_p_out.strip() else "empty_output"
                hex_parity_faults = list(dict.fromkeys([*cpu_res["logcat_faults"], *hex_p_res["logcat_faults"]]))
                hex_base_ok = (
                    cpu_res["exit_code"] == 0
                    and hex_p_res["exit_code"] == 0
                    and cpu_backend == "Cpu"
                    and hex_p_backend == "Hexagon"
                    and cpu_rep is None
                    and hex_p_rep is None
                    and not hex_parity_faults
                )
                hex_mismatch_idx = _first_mismatch(cpu_out, hex_p_out)
                if not hex_base_ok:
                    hex_parity_ok = False
                    hex_parity_status = "error_or_incoherent"
                elif hex_mismatch_idx is None:
                    hex_parity_ok = True
                    hex_parity_status = "bit_identical"
                elif _outputs_coherently_related(cpu_out, hex_p_out):
                    hex_parity_ok = True
                    hex_parity_status = "coherent_fp_diff"
                else:
                    hex_parity_ok = False
                    hex_parity_status = "diverged_or_incoherent"
                hex_parity_entry: dict[str, Any] = {
                    "passed": hex_parity_ok,
                    "status": hex_parity_status,
                    "cpu_exit_code": cpu_res["exit_code"],
                    "hexagon_exit_code": hex_p_res["exit_code"],
                    "cpu_backend": cpu_backend,
                    "hexagon_backend": hex_p_backend,
                    "cpu_repetition": cpu_rep,
                    "hexagon_repetition": hex_p_rep,
                    "logcat_faults": hex_parity_faults,
                    "logcat_fallback": bool(cpu_res["logcat_fallback"] or hex_p_res["logcat_fallback"]),
                    "mismatch_index": hex_mismatch_idx,
                }
                if hex_mismatch_idx is not None:
                    start = max(0, hex_mismatch_idx - 20)
                    hex_parity_entry["cpu_snippet"] = cpu_out[start : hex_mismatch_idx + 40]
                    hex_parity_entry["hexagon_snippet"] = hex_p_out[start : hex_mismatch_idx + 40]
                checks["greedy_cpu_hexagon_parity"] = hex_parity_entry
                emit_progress(
                    "run",
                    f"qualify greedy_cpu_hexagon_parity {'PASS' if hex_parity_ok else 'FAIL'} ({hex_parity_status})",
                )

            if config.with_drafter:
                draft_env = {k: v for k, v in config.extra_env.items() if k != "AEGON_SPECULATIVE"}
                if config.mem_margin_mb is not None:
                    draft_env["AEGON_MEM_MARGIN_MB"] = str(config.mem_margin_mb)
                if drafter_backend == "vulkan":
                    baseline_out = vk_out
                    baseline_ok = vk_res["exit_code"] == 0 and vk_backend == "Vulkan"
                elif drafter_backend == "cpu":
                    baseline_out = cpu_out
                    baseline_ok = cpu_res["exit_code"] == 0 and cpu_backend == "Cpu"
                elif drafter_backend == "hexagon" and hex_p_res is not None:
                    baseline_out = hex_p_out
                    baseline_ok = hex_p_res["exit_code"] == 0 and hex_p_backend == "Hexagon"
                else:
                    base_res = _run_qualify_invocation(
                        adb,
                        artifacts,
                        label=f"parity_{drafter_backend}_baseline",
                        backend=drafter_backend,
                        max_tokens=config.qualify_tokens,
                        max_ctx=config.max_ctx,
                        prompt_remote=prompt_remote,
                        env_vars=base_env,
                        loops=config.loops,
                    )
                    baseline_out = base_res["output"]
                    base_backend = base_res["stats"].active_backend
                    baseline_ok = (
                        base_res["exit_code"] == 0
                        and base_backend is not None
                        and base_backend.lower() == drafter_backend
                    )

                draft_res = _run_qualify_invocation(
                    adb,
                    artifacts,
                    label=f"drafter_{drafter_backend}",
                    backend=drafter_backend,
                    max_tokens=config.qualify_tokens,
                    max_ctx=config.max_ctx,
                    prompt_remote=prompt_remote,
                    env_vars=draft_env,
                    draft_model=config.draft_model,
                    loops=config.loops,
                )
                draft_out = draft_res["output"]
                draft_stats = draft_res["stats"]
                draft_backend_actual = draft_stats.active_backend
                draft_active = draft_stats.draft_load_ms is not None and draft_stats.spec is not None
                draft_ok = (
                    baseline_ok
                    and draft_res["exit_code"] == 0
                    and draft_active
                    and draft_backend_actual is not None
                    and draft_backend_actual.lower() == drafter_backend
                    and bool(draft_out.strip())
                    and not draft_res["logcat_faults"]
                    and draft_out == baseline_out
                )
                dm_idx = _first_mismatch(baseline_out, draft_out)
                draft_entry: dict[str, Any] = {
                    "passed": draft_ok,
                    "status": "lossless_match" if draft_ok else "diverged_or_error",
                    "backend": drafter_backend,
                    "active_backend": draft_backend_actual,
                    "draft_model": config.draft_model,
                    "draft_load_ms": draft_stats.draft_load_ms,
                    "exit_code": draft_res["exit_code"],
                    "logcat_faults": draft_res["logcat_faults"],
                    "logcat_fallback": draft_res["logcat_fallback"],
                    "mismatch_index": dm_idx,
                    "spec": draft_stats.spec.to_dict() if draft_stats.spec else None,
                }
                if dm_idx is not None:
                    start = max(0, dm_idx - 20)
                    draft_entry["baseline_snippet"] = baseline_out[start : dm_idx + 40]
                    draft_entry["drafter_snippet"] = draft_out[start : dm_idx + 40]
                checks["drafter_lossless_parity"] = draft_entry
                emit_progress(
                    "run",
                    f"qualify drafter_lossless_parity {'PASS' if draft_ok else 'FAIL'} ({draft_entry['status']})",
                )
        finally:
            cleanup = _safe_cleanup(adb, run_id)

    passed = bool(checks) and all(entry["passed"] for entry in checks.values()) and _cleanup_passed(cleanup)
    return {
        "mode": "qualify",
        "model_name": config.model_name or posixpath.basename(config.model),
        "model_path": config.model,
        **_size_fields(model_size_bytes, model_size_gib, model_size_decimal_gb),
        "mem_margin_mb": config.mem_margin_mb,
        "passed": passed,
        "device": device,
        "preflight": preflight_dict,
        "artifacts": artifacts_dict,
        "checks": checks,
        "cleanup": cleanup,
    }


def _execute_bench_case(
    adb: AdbClient,
    artifacts: DeviceArtifacts,
    config: RunConfig,
    *,
    sampler_remote: str,
    prompt_remote: str,
    backend: str,
    repeat: int,
    spec_mode: str,
) -> dict[str, Any]:
    pf = run_preflight(adb, _preflight_config(config))
    since_ts = adb.device_timestamp()

    env_vars: dict[str, str] = dict(config.extra_env)
    draft_model: str | None = None
    expect_spec_off = True
    if spec_mode == "drafter":
        env_vars.pop("AEGON_SPECULATIVE", None)
        draft_model = config.draft_model
        expect_spec_off = False
    else:
        env_vars["AEGON_SPECULATIVE"] = "0"
    if config.moe_prewarm:
        env_vars["AEGON_MOE_PREWARM"] = "1"
    if config.mem_margin_mb is not None:
        env_vars["AEGON_MEM_MARGIN_MB"] = str(config.mem_margin_mb)

    argv = _build_aegon_argv(
        artifacts,
        backend=backend,
        max_tokens=config.max_tokens,
        max_ctx=config.max_ctx,
        draft_model=draft_model,
        loops=config.loops,
        prewarm_wait=config.moe_prewarm,
        prompt_arg=f'"$(cat {shlex.quote(prompt_remote)})"',
    )
    cmd_str = _quote_cmd(argv, raw_shell_args={2})
    label = f"{spec_mode}_{backend}_r{repeat}"
    emit_progress("run", f"start label={label} backend={backend} spec_mode={spec_mode} repeat={repeat}")
    out_log = f"{artifacts.logs_dir}/{label}.out"
    err_log = f"{artifacts.logs_dir}/{label}.err"
    csv_log = f"{artifacts.logs_dir}/{label}.mem.csv"

    raw_sampler_cmd = (
        f"{shlex.quote(sampler_remote)} {pf.settled_mem_avail_kb} "
        f"{shlex.quote(out_log)} {shlex.quote(err_log)} {shlex.quote(csv_log)} -- {cmd_str}"
    )
    sampler_cmd = _wrap_shell_cmd(raw_sampler_cmd, artifacts, env_vars=env_vars)
    proc = adb.shell(sampler_cmd, timeout=1800.0, check=False)
    sampler_stderr = (proc.stderr or "").strip()
    sampler_info = parse_sampler_stdout(proc.stdout or "")
    csv_text = adb.shell(f"cat {shlex.quote(csv_log)}", check=False).stdout or ""
    out_text = (adb.shell(f"cat {shlex.quote(out_log)}", check=False).stdout or "").replace("\r\n", "\n")
    err_text = (adb.shell(f"cat {shlex.quote(err_log)}", check=False).stdout or "").replace("\r\n", "\n")
    logcat_text, logcat_fallback = adb.logcat_since_info(since_ts)

    samples, malformed_rows = parse_mem_csv_checked(csv_text)
    memory = analyze_memory(
        samples,
        settled_mem_avail_kb=pf.settled_mem_avail_kb,
        pre_launch_mem_avail_kb=sampler_info.get("pre_launch_mem_avail_kb"),
        post_mem_avail_kb=sampler_info.get("post_mem_avail_kb"),
    )
    stats = parse_aegon_stats(err_text)
    combined_stderr = f"{err_text}\n{sampler_stderr}" if sampler_stderr else err_text
    faults = scan_logcat_faults(logcat_text, combined_stderr)
    exit_code = int(sampler_info.get("exit_code", proc.returncode))
    start_temp_c = sampler_info.get("start_temp_c", pf.start_temp_c)
    thresholds = ValidityThresholds(
        max_swap_mib=config.max_swap_mib,
        min_avail_mib=config.min_avail_mib,
        max_temp_c=config.max_temp_c,
        expect_spec_off=expect_spec_off,
        expect_drafter_active=(spec_mode == "drafter"),
    )
    valid, invalid_reasons = evaluate_validity(
        exit_code=exit_code,
        output_text=out_text,
        memory=memory,
        stats=stats,
        start_temp_c=start_temp_c,
        logcat_faults=faults,
        thresholds=thresholds,
        malformed_samples=malformed_rows,
        expected_backend=backend,
    )
    status_str = "VALID" if valid else f"INVALID({','.join(invalid_reasons)})"
    emit_progress(
        "run",
        f"done label={label} backend={backend} spec_mode={spec_mode} repeat={repeat} result={status_str}",
    )

    return {
        "label": label,
        "spec_mode": spec_mode,
        "backend": backend,
        "repeat": repeat,
        "draft_model": draft_model,
        "moe_prewarm": config.moe_prewarm,
        "exit_code": exit_code,
        "start_temp_c": round(float(start_temp_c), 1) if start_temp_c is not None else None,
        "end_temp_c": round(float(sampler_info["end_temp_c"]), 1) if "end_temp_c" in sampler_info else None,
        "battery_level": sampler_info.get("start_batt_level", pf.battery_level),
        "valid": valid,
        "invalid_reasons": invalid_reasons,
        "malformed_samples": malformed_rows,
        "logcat_fallback": logcat_fallback,
        "sampler_stderr": sampler_stderr[:500],
        "cli_stderr_tail": err_text.strip()[-1000:] if exit_code != 0 and err_text.strip() else "",
        "preflight": pf.to_dict(),
        "stats": stats.to_dict(),
        "memory": memory.to_dict(),
        "logcat_faults": faults,
        "output_preview": out_text.strip()[:240],
        "repetition_detail": detect_repetition_loop(out_text) if out_text.strip() else "empty_output",
    }


def run_bench(adb: AdbClient, config: RunConfig) -> dict[str, Any]:
    validate_run_config(config)
    backends = tuple(validate_backend(b) for b in config.backends)
    drafter_backend = validate_backend(config.drafter_backend)
    run_id = validate_run_id(config.run_id) if config.run_id else generate_run_id("bench")
    cleanup: dict[str, Any] = {"run_dir": run_dir_for(run_id), "removed": False, "stray_procs": []}
    artifacts_dict: dict[str, Any] = {}
    device: dict[str, Any] = {}
    model_size_bytes: int | None = None
    model_size_gib: float | None = None
    model_size_decimal_gb: float | None = None
    runs: list[dict[str, Any]] = []

    with _sigterm_guard():
        try:
            artifacts = _prepare_artifacts(adb, config, run_id)
            artifacts_dict = artifacts.to_dict()
            model_size_bytes = artifacts.model_size_bytes
            model_size_gib = artifacts.model_size_gib
            model_size_decimal_gb = artifacts.model_size_decimal_gb
            device = adb.device_snapshot(
                probe_bin=artifacts.aegon_probe,
                dsp_dir=artifacts.dsp_dir,
                bin_dir=artifacts.bin_dir,
                tmp_dir=artifacts.tmp_dir,
            )

            prompt_text = (
                config.prompt_file.read_text(encoding="utf-8") if config.prompt_file is not None else load_prompt_512()
            )
            prompt_remote = f"{artifacts.run_dir}/prompt.txt"
            sampler_remote = f"{artifacts.run_dir}/measure.sh"
            _push_text_file(adb, prompt_text, prompt_remote)
            _push_text_file(adb, build_sampler_script(), sampler_remote, executable=True)

            plan: list[tuple[str, str]] = []
            if config.with_drafter:
                if config.include_plain_baseline:
                    for backend in backends:
                        plan.append(("plain", backend))
                plan.append(("drafter", drafter_backend))
            else:
                for backend in backends:
                    plan.append(("plain", backend))

            for spec_mode, backend in plan:
                for repeat in range(1, max(1, config.repeats) + 1):
                    entry = _execute_bench_case(
                        adb,
                        artifacts,
                        config,
                        sampler_remote=sampler_remote,
                        prompt_remote=prompt_remote,
                        backend=backend,
                        repeat=repeat,
                        spec_mode=spec_mode,
                    )
                    runs.append(entry)
        finally:
            cleanup = _safe_cleanup(adb, run_id)

    all_valid = bool(runs) and all(r["valid"] for r in runs) and _cleanup_passed(cleanup)
    report: dict[str, Any] = {
        "mode": "bench",
        "model_name": config.model_name or posixpath.basename(config.model),
        "model_path": config.model,
        **_size_fields(model_size_bytes, model_size_gib, model_size_decimal_gb),
        "max_ctx": config.max_ctx,
        "max_tokens": config.max_tokens,
        "repeats": config.repeats,
        "mem_margin_mb": config.mem_margin_mb,
        "passed": all_valid,
        "device": device,
        "artifacts": artifacts_dict,
        "runs": runs,
        "cleanup": cleanup,
    }
    report["summary"] = summarize_bench_runs(runs)
    report["site_rows"] = build_site_rows(report)
    return report


def _validate_manifest_keys(mapping: dict[str, Any], ctx: str) -> None:
    unknown = sorted(set(mapping.keys()) - _MANIFEST_KEYS)
    if unknown:
        raise ValueError(f"unknown key(s) in {ctx}: {', '.join(unknown)}")
    if "mode" in mapping and "modes" in mapping:
        raise ValueError(f"{ctx}: cannot specify both 'mode' and 'modes'")


def _resolve_manifest_path(value: Any, key: str, ctx: str, manifest_dir: Path) -> Path | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{ctx}: '{key}' must be a non-empty path string")
    path = Path(value)
    return path if path.is_absolute() else (manifest_dir / path)


def split_csv_or_list(value: Any, key: str, ctx: str) -> tuple[str, ...]:
    if isinstance(value, str):
        return tuple(item.strip() for item in value.split(",") if item.strip())
    if isinstance(value, list) and all(isinstance(item, str) for item in value):
        return tuple(item.strip() for item in value if item.strip())
    raise ValueError(f"{ctx}: '{key}' must be a list of strings or comma-separated string")


def _parse_manifest_value(key: str, value: Any, ctx: str, manifest_dir: Path) -> Any:
    if key in _MANIFEST_PATH_KEYS:
        return _resolve_manifest_path(value, key, ctx, manifest_dir)
    if key in _MANIFEST_BOOL_KEYS:
        if not isinstance(value, bool):
            raise ValueError(f"{ctx}: '{key}' must be a boolean")
        return value
    if key in _MANIFEST_INT_KEYS:
        if value is None and key in ("loops", "mem_margin_mb"):
            return None
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{ctx}: '{key}' must be an integer")
        return value
    if key in _MANIFEST_FLOAT_KEYS:
        if value is None and key in ("model_size_gib", "model_size_gb"):
            return None
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{ctx}: '{key}' must be a number")
        return float(value)
    if key in ("backends", "keep_packages"):
        return split_csv_or_list(value, key, ctx)
    if key == "modes":
        if not isinstance(value, list) or not value or not all(isinstance(m, str) for m in value):
            raise ValueError(f"{ctx}: 'modes' must be a non-empty list of mode strings")
        return [m.strip() for m in value]
    if key in _MANIFEST_STR_KEYS:
        if value is None:
            return None
        if not isinstance(value, str):
            raise ValueError(f"{ctx}: '{key}' must be a string")
        return value
    raise ValueError(f"unknown key in {ctx}: {key}")


def validate_run_config(cfg: RunConfig, ctx: str = "config") -> None:
    if cfg.mode not in VALID_MODES:
        raise ValueError(f"{ctx}: invalid mode {cfg.mode!r}; expected one of: bench, qualify")
    if not isinstance(cfg.model, str) or not cfg.model.strip():
        raise ValueError(f"{ctx}: 'model' must be a non-empty string")
    if not cfg.backends:
        raise ValueError(f"{ctx}: 'backends' must list at least one backend")
    for backend in cfg.backends:
        validate_backend(backend)
    validate_backend(cfg.drafter_backend)
    if cfg.max_ctx < 1:
        raise ValueError(f"{ctx}: max_ctx must be >= 1")
    if cfg.max_tokens < 1:
        raise ValueError(f"{ctx}: max_tokens must be >= 1")
    if cfg.qualify_tokens < 1:
        raise ValueError(f"{ctx}: qualify_tokens must be >= 1")
    if cfg.repeats < 1:
        raise ValueError(f"{ctx}: repeats must be >= 1")
    if cfg.loops is not None and cfg.loops < 1:
        raise ValueError(f"{ctx}: loops must be >= 1")
    if not (0 <= cfg.lan_port <= 65535):
        raise ValueError(f"{ctx}: lan_port must be between 0 and 65535")
    if not (0 <= cfg.min_battery <= 100):
        raise ValueError(f"{ctx}: min_battery must be between 0 and 100")
    if cfg.max_swap_mib < 0:
        raise ValueError(f"{ctx}: max_swap_mib must be >= 0")
    if cfg.min_avail_mib < 0:
        raise ValueError(f"{ctx}: min_avail_mib must be >= 0")
    _validate_mem_margin_mb(cfg.mem_margin_mb)
    if cfg.model_size_gib is not None and cfg.model_size_gib <= 0:
        raise ValueError(f"{ctx}: model_size_gib must be > 0")
    if cfg.model_size_gb is not None and cfg.model_size_gb <= 0:
        raise ValueError(f"{ctx}: model_size_gb must be > 0")
    if cfg.model_size_gib is not None and cfg.model_size_gb is not None:
        raise ValueError(f"{ctx}: cannot set both model_size_gib and model_size_gb")
    if cfg.expect_auto_backend not in VALID_AUTO_EXPECTATIONS:
        allowed = ", ".join(sorted(VALID_AUTO_EXPECTATIONS))
        raise ValueError(f"{ctx}: invalid expect_auto_backend {cfg.expect_auto_backend!r}; expected one of: {allowed}")
    if cfg.stage_lan is not None and cfg.push_model is not None:
        raise ValueError(f"{ctx}: cannot set both stage_lan and push_model")
    if cfg.stage_draft_lan is not None and cfg.push_draft is not None:
        raise ValueError(f"{ctx}: cannot set both stage_draft_lan and push_draft")
    if (cfg.stage_draft_lan is not None or cfg.push_draft is not None) and not cfg.draft_model:
        raise ValueError(f"{ctx}: stage_draft_lan/push_draft requires draft_model")
    if cfg.with_drafter and not cfg.draft_model:
        raise ValueError(f"{ctx}: with_drafter requires draft_model")
    if cfg.include_plain_baseline and not cfg.with_drafter:
        raise ValueError(f"{ctx}: include_plain_baseline requires with_drafter")


def load_suite_manifest(
    manifest_path: Path,
    base_config: RunConfig,
    *,
    default_mode: str | None = None,
) -> tuple[str, list[RunConfig]]:
    raw_text = manifest_path.read_text(encoding="utf-8")
    data = json.loads(raw_text)
    if not isinstance(data, dict):
        raise ValueError("suite manifest root must be a JSON object")

    unknown_root = sorted(set(data.keys()) - _MANIFEST_ROOT_KEYS)
    if unknown_root:
        raise ValueError(f"unknown key(s) in suite manifest root: {', '.join(unknown_root)}")
    if "runs" in data and "models" in data:
        raise ValueError("suite manifest cannot contain both 'runs' and 'models'")

    raw_name = data.get("name")
    if raw_name is None:
        suite_name = manifest_path.stem
    elif isinstance(raw_name, str):
        suite_name = raw_name.strip() or manifest_path.stem
    else:
        raise ValueError("suite manifest 'name' must be a string")

    raw_entries = data.get("runs") if "runs" in data else data.get("models")
    if not isinstance(raw_entries, list) or not raw_entries:
        raise ValueError("suite manifest must contain a non-empty 'runs' (or 'models') list")

    raw_defaults = data.get("defaults")
    if raw_defaults is None:
        defaults: dict[str, Any] = {}
    elif isinstance(raw_defaults, dict):
        _validate_manifest_keys(raw_defaults, "suite manifest 'defaults'")
        if "run_id" in raw_defaults:
            raise ValueError("suite manifest 'defaults': 'run_id' is not allowed")
        defaults = dict(raw_defaults)
    else:
        raise ValueError("suite manifest 'defaults' must be a JSON object")

    manifest_dir = manifest_path.parent
    configs: list[RunConfig] = []
    for idx, item in enumerate(raw_entries, start=1):
        ctx = f"suite entry {idx}"
        if not isinstance(item, dict):
            raise ValueError(f"{ctx} must be a JSON object")
        _validate_manifest_keys(item, ctx)
        merged = dict(defaults)
        if "mode" in item:
            merged.pop("modes", None)
        if "modes" in item:
            merged.pop("mode", None)
        merged.update(item)

        parsed = {key: _parse_manifest_value(key, val, ctx, manifest_dir) for key, val in merged.items()}
        if "modes" in parsed:
            modes = parsed.pop("modes")
        elif "mode" in parsed and parsed["mode"] is not None:
            modes = [parsed.pop("mode")]
        elif default_mode is not None:
            parsed.pop("mode", None)
            modes = [default_mode]
        else:
            raise ValueError(f"{ctx}: missing 'mode' or 'modes'")

        if "model" not in parsed or not isinstance(parsed["model"], str) or not parsed["model"].strip():
            raise ValueError(f"{ctx}: missing or empty 'model'")

        overrides = {key: val for key, val in parsed.items() if key != "model"}
        for mode_name in modes:
            changes: dict[str, Any] = {
                "mode": mode_name,
                "model": parsed["model"],
                "model_name": None,
                "run_id": None,
                "extra_env": dict(base_config.extra_env),
                **overrides,
            }
            cfg = replace(base_config, **changes)
            validate_run_config(cfg, f"{ctx} ({mode_name})")
            configs.append(cfg)

    return (suite_name, configs)


def run_suite(
    adb: AdbClient,
    suite_name: str,
    manifest_path: Path,
    configs: Sequence[RunConfig],
    *,
    fail_fast: bool = False,
) -> dict[str, Any]:
    total_planned = len(configs)
    results: list[dict[str, Any]] = []
    device: dict[str, Any] = {}
    for idx, cfg in enumerate(configs, start=1):
        model_label = cfg.model_name or posixpath.basename(cfg.model)
        emit_progress("suite", f"({idx}/{total_planned}) start mode={cfg.mode} model={model_label}")
        try:
            if cfg.mode == "qualify":
                entry = run_qualify(adb, cfg)
            elif cfg.mode == "bench":
                entry = run_bench(adb, cfg)
            else:
                raise ValueError(f"unsupported mode: {cfg.mode!r}")
        except (AdbError, PreflightError, ValueError, FileNotFoundError, OSError, subprocess.SubprocessError) as exc:
            entry = {
                "mode": cfg.mode,
                "model_name": model_label,
                "model_path": cfg.model,
                "passed": False,
                "error_type": type(exc).__name__,
                "error": str(exc),
            }
            results.append(entry)
            emit_progress("suite", f"({idx}/{total_planned}) done mode={cfg.mode} model={model_label} result=FAIL")
            if fail_fast or (isinstance(exc, PreflightError) and exc.code == "low_battery"):
                break
            continue

        results.append(entry)
        if not device and entry.get("device"):
            device = entry["device"]
        passed = bool(entry.get("passed"))
        emit_progress(
            "suite",
            f"({idx}/{total_planned}) done mode={cfg.mode} model={model_label} result={'PASS' if passed else 'FAIL'}",
        )
        if not passed and fail_fast:
            break

    passed_count = sum(1 for r in results if r.get("passed"))
    return {
        "mode": "suite",
        "suite_name": suite_name,
        "manifest_path": str(manifest_path),
        "passed": passed_count == len(results) and len(results) > 0,
        "total": len(results),
        "passed_count": passed_count,
        "failed_count": len(results) - passed_count,
        "aborted_remaining": total_planned - len(results),
        "device": device,
        "results": results,
        "site_rows": build_suite_site_rows(results),
    }
