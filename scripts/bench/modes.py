from __future__ import annotations

import contextlib
import datetime as dt
import os
import posixpath
import re
import shlex
import signal
import tempfile
import threading
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .adb import (
    AdbClient,
    assert_safe_write_path,
    emit_progress,
    run_dir_for,
    tmp_dir_for,
    validate_run_id,
)
from .metrics import (
    DEFAULT_MAX_SWAP_MIB,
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
    DEFAULT_MAX_TEMP_C,
    DEFAULT_MIN_BATTERY,
    PreflightConfig,
    run_preflight,
)
from .staging import push_draft_dir, stage_binaries, stage_draft_dir_lan, stage_file_lan

DEFAULT_QUALIFY_PROMPT = (
    "What is the capital of France, and what river flows through it? Answer in two short sentences."
)
VALID_BACKENDS = frozenset({"cpu", "hexagon", "vulkan"})
DEFAULT_BACKENDS = ("hexagon", "vulkan")
DEFAULT_MAX_CTX = 4096
DEFAULT_MAX_TOKENS = 128
DEFAULT_QUALIFY_TOKENS = 48

_ENV_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_BYTES_RE = re.compile(r"^\s*(\d+)\b")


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
    extra_env: dict[str, str] = field(default_factory=dict)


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
            "model_size_bytes": self.model_size_bytes,
            "model_size_gib": round(self.model_size_gib, 2) if self.model_size_gib is not None else None,
            "model_size_decimal_gb": (
                round(self.model_size_decimal_gb, 2) if self.model_size_decimal_gb is not None else None
            ),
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
    if model_size_gib is not None and model_size_gb is not None:
        raise ValueError("cannot pass both --model-size-gib and --model-size-gb")
    if model_size_gib is not None and model_size_gib > 0:
        return (None, model_size_gib, model_size_gib * (1024.0**3) / (1000.0**3))
    if model_size_gb is not None and model_size_gb > 0:
        return (None, model_size_gb * (1000.0**3) / (1024.0**3), model_size_gb)
    size_bytes = _query_remote_size_bytes(adb, model_path)
    if size_bytes is None:
        return (None, None, None)
    return (size_bytes, size_bytes / (1024.0**3), size_bytes / (1000.0**3))


def _prepare_artifacts(adb: AdbClient, config: RunConfig, run_id: str) -> DeviceArtifacts:
    if config.stage_draft_lan is not None and config.push_draft is not None:
        raise ValueError("cannot pass both --stage-draft-lan and --push-draft")
    if (config.stage_draft_lan is not None or config.push_draft is not None) and not config.draft_model:
        raise ValueError("--stage-draft-lan/--push-draft requires --draft-model")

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


def _first_mismatch(left: str, right: str) -> int | None:
    limit = min(len(left), len(right))
    for i in range(limit):
        if left[i] != right[i]:
            return i
    return None if len(left) == len(right) else limit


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


def run_qualify(adb: AdbClient, config: RunConfig) -> dict[str, Any]:
    if config.with_drafter and not config.draft_model:
        raise ValueError("--with-drafter requires --draft-model")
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

            preflight_cfg = PreflightConfig(
                min_battery=config.min_battery,
                max_temp_c=config.max_temp_c,
                min_avail_mib=config.min_avail_mib,
                extra_force_stop=config.extra_force_stop,
                keep_packages=config.keep_packages,
            )
            pf = run_preflight(adb, preflight_cfg)
            preflight_dict = pf.to_dict()

            prompt_remote = f"{artifacts.run_dir}/qualify_prompt.txt"
            _push_text_file(adb, config.qualify_prompt, prompt_remote)

            base_env = {**config.extra_env, "AEGON_SPECULATIVE": "0"}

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
            if hex_res["exit_code"] != 0 and "requires hexagon v75" in hex_err.lower() and not hex_faults:
                checks["hexagon_arch_gate"] = {
                    "passed": True,
                    "status": "clean_arch_gate_reject",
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
                    "status": "hexagon_v75_ok",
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

            auto_env = {k: v for k, v in base_env.items() if k != "AEGON_MEM_MARGIN_MB"}
            auto_res = _run_qualify_invocation(
                adb,
                artifacts,
                label="auto_backend_margin",
                backend="auto",
                max_tokens=32,
                max_ctx=config.max_ctx,
                prompt_remote=prompt_remote,
                env_vars=auto_env,
                unset_vars=("AEGON_MEM_MARGIN_MB",),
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

            if config.with_drafter and config.draft_model:
                draft_env = {k: v for k, v in config.extra_env.items() if k != "AEGON_SPECULATIVE"}
                if drafter_backend == "vulkan":
                    baseline_out = vk_out
                    baseline_ok = vk_res["exit_code"] == 0 and vk_backend == "Vulkan"
                elif drafter_backend == "cpu":
                    baseline_out = cpu_out
                    baseline_ok = cpu_res["exit_code"] == 0 and cpu_backend == "Cpu"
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
                draft_backend_actual = draft_res["stats"].active_backend
                draft_ok = (
                    baseline_ok
                    and draft_res["exit_code"] == 0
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
                    "exit_code": draft_res["exit_code"],
                    "logcat_faults": draft_res["logcat_faults"],
                    "logcat_fallback": draft_res["logcat_fallback"],
                    "mismatch_index": dm_idx,
                    "spec": draft_res["stats"].spec.to_dict() if draft_res["stats"].spec else None,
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
        "model_size_bytes": model_size_bytes,
        "model_size_gib": round(model_size_gib, 2) if model_size_gib is not None else None,
        "model_size_decimal_gb": round(model_size_decimal_gb, 2) if model_size_decimal_gb is not None else None,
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
    preflight_cfg = PreflightConfig(
        min_battery=config.min_battery,
        max_temp_c=config.max_temp_c,
        min_avail_mib=config.min_avail_mib,
        extra_force_stop=config.extra_force_stop,
        keep_packages=config.keep_packages,
    )
    pf = run_preflight(adb, preflight_cfg)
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
        "preflight": pf.to_dict(),
        "stats": stats.to_dict(),
        "memory": memory.to_dict(),
        "logcat_faults": faults,
        "output_preview": out_text.strip()[:240],
        "repetition_detail": detect_repetition_loop(out_text) if out_text.strip() else "empty_output",
    }


def run_bench(adb: AdbClient, config: RunConfig) -> dict[str, Any]:
    if config.with_drafter and not config.draft_model:
        raise ValueError("--with-drafter requires --draft-model")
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
    return {
        "mode": "bench",
        "model_name": config.model_name or posixpath.basename(config.model),
        "model_path": config.model,
        "model_size_bytes": model_size_bytes,
        "model_size_gib": round(model_size_gib, 2) if model_size_gib is not None else None,
        "model_size_decimal_gb": round(model_size_decimal_gb, 2) if model_size_decimal_gb is not None else None,
        "max_ctx": config.max_ctx,
        "max_tokens": config.max_tokens,
        "repeats": config.repeats,
        "passed": all_valid,
        "device": device,
        "artifacts": artifacts_dict,
        "runs": runs,
        "cleanup": cleanup,
    }
