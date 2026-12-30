from __future__ import annotations

import contextlib
import hashlib
import posixpath
import re
import shlex
import subprocess
import sys
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TextIO

FORBIDDEN_ADB_SUBCOMMANDS = frozenset(
    {"connect", "tcpip", "disconnect", "reconnect", "pair", "kill-server", "start-server", "usb"}
)
RUN_ROOT_PREFIX = "/data/local/tmp/aegon"
SHARED_MODELS_PREFIX = "/data/local/tmp/aegon/models"
PROTECTED_DEVICE_PATHS = (
    "/data/local/tmp/aegon",
    "/data/local/tmp/aegon/models",
    "/data/local/tmp/aegon/models/drafters",
    "/data/local/tmp/siren-files",
    "/data/local/tmp/roar-models",
)
_HARD_DENY_PREFIXES = (
    "/data/local/tmp/siren-files",
    "/data/local/tmp/roar-models",
)

_RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_RESERVED_RUN_IDS = frozenset({"models", "drafters"})
_ADB_VALUE_OPTS = frozenset({"-s", "-t", "-H", "-P", "-L", "--one-device"})
_ADB_FLAG_OPTS = frozenset({"-a", "-d", "-e", "-l", "-n", "--version", "--help"})
_SHA256_RE = re.compile(r"^([0-9a-fA-F]{64})(?:\s|$)")
_PROBE_GPU_RE = re.compile(r"^\s*GPU:\s*(.+?)\s*\([^)]*Vulkan\s+([0-9]+(?:\.[0-9]+)+)\)", re.M)
_PROBE_ARCH_RE = re.compile(r"^\s*ARCH_VER\s*=\s*(0x[0-9a-fA-F]+)(?:\s*\((v\d+)\))?", re.M)
_PROBE_FP16_RE = re.compile(r"\bfp16=([01])\b")
_PROBE_INT_DOT_RE = re.compile(r"\bint_dot=([01])\b")
_PROBE_EXT_DOT_RE = re.compile(r"\bint_dot_prod=(true|false)\b", re.I)
_CHUNK_SIZE = 1024 * 1024
_MISSING_SENTINEL = "__AEGON_REMOTE_MISSING__"


class _TeeTextStream:
    def __init__(self, primary: TextIO, secondary: TextIO) -> None:
        self._primary = primary
        self._secondary = secondary

    def write(self, s: str) -> int:
        written = self._primary.write(s)
        self._secondary.write(s)
        return written

    def flush(self) -> None:
        self._primary.flush()
        self._secondary.flush()

    def isatty(self) -> bool:
        return self._primary.isatty()

    @property
    def encoding(self) -> str:
        return self._primary.encoding

    def __getattr__(self, name: str) -> Any:
        return getattr(self._primary, name)


def write_stderr_line(text: str) -> None:
    line = text if text.endswith("\n") else f"{text}\n"
    sys.stderr.write(line)
    sys.stderr.flush()


@contextlib.contextmanager
def stderr_log_tee(path: Path | None) -> Iterator[None]:
    if path is None:
        yield
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = path.open("w", encoding="utf-8", buffering=1)
    prev = sys.stderr
    sys.stderr = _TeeTextStream(prev, stream)
    try:
        yield
    finally:
        sys.stderr = prev
        stream.close()


def emit_progress(phase: str, message: str) -> None:
    write_stderr_line(f"[{phase}] {message}")


def parse_aegon_probe_output(text: str) -> dict[str, Any]:
    result: dict[str, Any] = {}
    gpu_match = _PROBE_GPU_RE.search(text)
    if gpu_match:
        result["gpu_name"] = gpu_match.group(1).strip()
        result["vulkan_api_version"] = gpu_match.group(2).strip()
    features_line = ""
    ext_line = ""
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("Features:"):
            features_line = stripped
        elif stripped.startswith("Extensions:"):
            ext_line = stripped
    if features_line:
        fp16_m = _PROBE_FP16_RE.search(features_line)
        if fp16_m:
            result["vulkan_fp16"] = fp16_m.group(1) == "1"
        dot_m = _PROBE_INT_DOT_RE.search(features_line)
        if dot_m:
            result["vulkan_dp4a"] = dot_m.group(1) == "1"
    if "vulkan_dp4a" not in result and ext_line:
        ext_dot_m = _PROBE_EXT_DOT_RE.search(ext_line)
        if ext_dot_m:
            result["vulkan_dp4a"] = ext_dot_m.group(1).lower() == "true"
    arch_match = _PROBE_ARCH_RE.search(text)
    if arch_match:
        arch_hex = arch_match.group(1)
        arch_v = arch_match.group(2)
        result["hexagon_arch_hex"] = arch_hex
        result["hexagon_arch_ver"] = f"{arch_hex} ({arch_v})" if arch_v else arch_hex
    return result


class AdbError(RuntimeError):
    pass


class ForbiddenAdbCommandError(AdbError):
    pass


class Sha256MismatchError(AdbError):
    pass


class UnsafePathError(AdbError):
    pass


@dataclass(frozen=True)
class BatteryStatus:
    level: int
    temp_c: float
    ac_powered: bool = False
    usb_powered: bool = False
    wireless_powered: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "level": self.level,
            "temp_c": self.temp_c,
            "ac_powered": self.ac_powered,
            "usb_powered": self.usb_powered,
            "wireless_powered": self.wireless_powered,
        }


def parse_meminfo_kb(text: str, key: str) -> int | None:
    match = re.search(rf"^{re.escape(key)}:\s+(\d+)\s*kB", text, re.M)
    return int(match.group(1)) if match else None


def parse_battery_dumpsys(text: str) -> BatteryStatus:
    level: int | None = None
    temp_tenths: int | None = None
    ac_powered = False
    usb_powered = False
    wireless_powered = False
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("level:"):
            val = stripped.split(":", 1)[1].strip()
            if val.isdigit():
                level = int(val)
        elif stripped.startswith("temperature:"):
            val = stripped.split(":", 1)[1].strip()
            if val.lstrip("-").isdigit():
                temp_tenths = int(val)
        elif stripped.startswith("AC powered:"):
            ac_powered = stripped.split(":", 1)[1].strip().lower() == "true"
        elif stripped.startswith("USB powered:"):
            usb_powered = stripped.split(":", 1)[1].strip().lower() == "true"
        elif stripped.startswith("Wireless powered:"):
            wireless_powered = stripped.split(":", 1)[1].strip().lower() == "true"
    if level is None or temp_tenths is None:
        raise ValueError(f"unable to parse battery status from dumpsys output: {text!r}")
    return BatteryStatus(
        level=level,
        temp_c=temp_tenths / 10.0,
        ac_powered=ac_powered,
        usb_powered=usb_powered,
        wireless_powered=wireless_powered,
    )


def validate_run_id(run_id: str) -> str:
    if not isinstance(run_id, str) or not run_id:
        raise UnsafePathError("run_id must be a non-empty string")
    if "/" in run_id or ".." in run_id:
        raise UnsafePathError(f"run_id contains forbidden path sequence: {run_id!r}")
    if run_id.lower() in _RESERVED_RUN_IDS:
        raise UnsafePathError(f"run_id is reserved: {run_id!r}")
    if not _RUN_ID_RE.fullmatch(run_id):
        raise UnsafePathError(f"run_id does not match allowed pattern: {run_id!r}")
    return run_id


def run_dir_for(run_id: str) -> str:
    validated = validate_run_id(run_id)
    return f"{RUN_ROOT_PREFIX}/{validated}"


def tmp_dir_for(run_id: str) -> str:
    return f"{run_dir_for(run_id)}/tmp"


def assert_safe_cleanup_path(path: str, run_id: str) -> str:
    expected = run_dir_for(run_id)
    if not isinstance(path, str) or not path:
        raise UnsafePathError("cleanup path must be non-empty")
    if "aegon_vk_cache_" in path:
        raise UnsafePathError(f"refusing to touch Vulkan cache path: {path!r}")
    normalized = posixpath.normpath(path)
    if "aegon_vk_cache_" in normalized:
        raise UnsafePathError(f"refusing to touch Vulkan cache path: {normalized!r}")
    if normalized in PROTECTED_DEVICE_PATHS:
        raise UnsafePathError(f"refusing to delete protected device path: {normalized!r}")
    if not normalized.startswith(f"{RUN_ROOT_PREFIX}/"):
        raise UnsafePathError(f"cleanup path must reside strictly under {RUN_ROOT_PREFIX}/: {normalized!r}")
    if normalized != expected:
        raise UnsafePathError(f"cleanup path {normalized!r} does not match expected run dir {expected!r}")
    return normalized


def assert_safe_write_path(
    remote_path: str,
    *,
    run_id: str | None = None,
    allow_shared_model: bool = False,
) -> str:
    if not isinstance(remote_path, str) or not remote_path:
        raise UnsafePathError("write path must be non-empty")
    if "\x00" in remote_path or not remote_path.startswith("/"):
        raise UnsafePathError(f"write path must be a valid absolute path: {remote_path!r}")
    if "aegon_vk_cache_" in remote_path:
        raise UnsafePathError(f"refusing to write Vulkan cache path: {remote_path!r}")
    if ".." in remote_path.split("/"):
        raise UnsafePathError(f"write path contains forbidden traversal: {remote_path!r}")
    normalized = posixpath.normpath(remote_path)
    if "aegon_vk_cache_" in normalized:
        raise UnsafePathError(f"refusing to write Vulkan cache path: {normalized!r}")
    if normalized in PROTECTED_DEVICE_PATHS:
        raise UnsafePathError(f"refusing to write directly to protected directory: {normalized!r}")
    for deny in _HARD_DENY_PREFIXES:
        if normalized == deny or normalized.startswith(f"{deny}/"):
            raise UnsafePathError(f"refusing to write under protected path {deny}: {normalized!r}")
    if run_id is not None:
        rdir = run_dir_for(run_id)
        in_run_dir = normalized.startswith(f"{rdir}/")
        in_shared_models = allow_shared_model and normalized.startswith(f"{SHARED_MODELS_PREFIX}/")
        if not in_run_dir and not in_shared_models:
            raise UnsafePathError(f"write path {normalized!r} is outside allowed destination for run {run_id!r}")
        return normalized
    if allow_shared_model:
        if normalized.startswith(f"{SHARED_MODELS_PREFIX}/"):
            return normalized
        if normalized.startswith(f"{RUN_ROOT_PREFIX}/"):
            rel = normalized[len(RUN_ROOT_PREFIX) + 1 :]
            if "/" in rel:
                first_seg = rel.split("/", 1)[0]
                if first_seg.lower() not in _RESERVED_RUN_IDS:
                    validate_run_id(first_seg)
                    return normalized
        raise UnsafePathError(
            f"write path {normalized!r} must reside strictly under {SHARED_MODELS_PREFIX}/ or a run directory"
        )
    if normalized.startswith(f"{RUN_ROOT_PREFIX}/"):
        rel = normalized[len(RUN_ROOT_PREFIX) + 1 :]
        if "/" in rel:
            first_seg = rel.split("/", 1)[0]
            if first_seg.lower() not in _RESERVED_RUN_IDS:
                validate_run_id(first_seg)
                return normalized
    raise UnsafePathError(f"write path {normalized!r} must reside strictly inside a run directory")


def extract_adb_subcommand(args: Sequence[str]) -> str:
    i = 0
    n = len(args)
    while i < n:
        token = args[i]
        if token == "--":
            return args[i + 1].lower() if i + 1 < n else ""
        if token in _ADB_VALUE_OPTS:
            i += 2
            continue
        if any(token.startswith(f"{opt}=") for opt in _ADB_VALUE_OPTS if opt.startswith("--")):
            i += 1
            continue
        if any(token.startswith(opt) and len(token) > len(opt) for opt in _ADB_VALUE_OPTS if len(opt) == 2):
            i += 1
            continue
        if token in _ADB_FLAG_OPTS or token.startswith("-"):
            i += 1
            continue
        return token.lower()
    return ""


def sha256_local(local_path: Path) -> str:
    digest = hashlib.sha256()
    with local_path.open("rb") as fh:
        while True:
            chunk = fh.read(_CHUNK_SIZE)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _parse_battery_summary(text: str) -> dict[str, Any]:
    try:
        return parse_battery_dumpsys(text).to_dict()
    except ValueError:
        return {}


def _default_runner(cmd: Sequence[str], *, timeout: float) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        list(cmd),
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def _extract_pid(ps_line: str) -> int | None:
    parts = ps_line.split()
    if len(parts) < 2:
        return None
    if parts[1].isdigit():
        return int(parts[1])
    if parts[0].isdigit():
        return int(parts[0])
    return None


class AdbClient:
    def __init__(
        self,
        serial: str,
        adb_bin: str = "adb",
        runner: Callable[..., Any] | None = None,
    ) -> None:
        if not isinstance(serial, str) or not serial.strip():
            raise ValueError("ADB serial must be non-empty")
        self.serial = serial.strip()
        self.adb_bin = adb_bin
        self._runner = runner if runner is not None else _default_runner

    def run(
        self,
        args: Sequence[str],
        *,
        timeout: float = 120.0,
        check: bool = True,
    ) -> subprocess.CompletedProcess[str]:
        arg_list = list(args)
        subcmd = extract_adb_subcommand(arg_list)
        if subcmd in FORBIDDEN_ADB_SUBCOMMANDS:
            raise ForbiddenAdbCommandError(f"forbidden adb subcommand: {subcmd!r}")
        cmd = [self.adb_bin, "-s", self.serial, *arg_list]
        try:
            proc = self._runner(cmd, timeout=timeout)
        except (subprocess.TimeoutExpired, OSError) as exc:
            raise AdbError(f"adb {' '.join(arg_list[:3])} failed: {exc}") from exc
        if check and proc.returncode != 0:
            stderr = (proc.stderr or "").strip()
            stdout = (proc.stdout or "").strip()
            detail = stderr or stdout or f"exit code {proc.returncode}"
            raise AdbError(f"adb {' '.join(arg_list[:3])} failed ({proc.returncode}): {detail}")
        return proc

    def shell(
        self,
        cmd: str,
        *,
        timeout: float = 120.0,
        check: bool = True,
    ) -> subprocess.CompletedProcess[str]:
        return self.run(["shell", cmd], timeout=timeout, check=check)

    def push(
        self,
        local_path: Path | str,
        remote_path: str,
        *,
        timeout: float = 600.0,
    ) -> subprocess.CompletedProcess[str]:
        return self.run(["push", str(local_path), remote_path], timeout=timeout, check=True)

    def sha256_local(self, local_path: Path) -> str:
        return sha256_local(local_path)

    def sha256_remote(self, remote_path: str) -> str | None:
        q = shlex.quote(remote_path)
        proc = self.shell(f"if [ -f {q} ]; then sha256sum {q}; else echo {_MISSING_SENTINEL}; fi", check=True)
        out = (proc.stdout or "").strip()
        if not out or _MISSING_SENTINEL in out:
            return None
        for line in out.splitlines():
            match = _SHA256_RE.match(line.strip())
            if match:
                return match.group(1).lower()
        raise AdbError(f"unexpected sha256sum output for {remote_path!r}: {out!r}")

    def verify_remote_sha256(self, remote_path: str, expected_sha256: str) -> str:
        expected = expected_sha256.strip().lower()
        if not re.fullmatch(r"[0-9a-f]{64}", expected):
            raise ValueError(f"invalid expected sha256: {expected_sha256!r}")
        actual = self.sha256_remote(remote_path)
        if actual is None:
            raise Sha256MismatchError(f"remote file missing for sha256 verification: {remote_path}")
        if actual != expected:
            raise Sha256MismatchError(f"sha256 mismatch for {remote_path}: expected {expected}, got {actual}")
        return actual

    def prepare_remote_target(
        self,
        remote_path: str,
        expected_sha: str,
        *,
        allow_shared_model: bool = False,
        overwrite_existing: bool = True,
    ) -> tuple[str, bool]:
        target = assert_safe_write_path(remote_path, allow_shared_model=allow_shared_model)
        existing = self.sha256_remote(target)
        if existing == expected_sha:
            return (target, True)
        if existing is not None and not overwrite_existing and target.startswith(f"{SHARED_MODELS_PREFIX}/"):
            raise UnsafePathError(
                f"refusing to overwrite existing shared model {target} (existing={existing}, local={expected_sha}); "
                "pass --overwrite-model to replace it"
            )
        parent = posixpath.dirname(target)
        if parent:
            self.shell(f"mkdir -p {shlex.quote(parent)}", check=True)
        return (target, False)

    def push_verified(
        self,
        local_path: Path,
        remote_path: str,
        *,
        executable: bool = False,
        timeout: float = 600.0,
        allow_shared_model: bool = False,
        overwrite_existing: bool = True,
    ) -> str:
        expected = sha256_local(local_path)
        target, already_cached = self.prepare_remote_target(
            remote_path,
            expected,
            allow_shared_model=allow_shared_model,
            overwrite_existing=overwrite_existing,
        )
        if already_cached:
            if executable:
                self.shell(f"chmod +x {shlex.quote(target)}", check=True)
            return expected
        self.push(local_path, target, timeout=timeout)
        if executable:
            self.shell(f"chmod +x {shlex.quote(target)}", check=True)
        return self.verify_remote_sha256(target, expected)

    def device_timestamp(self) -> str:
        proc = self.shell("date '+%m-%d %H:%M:%S.000'", check=True)
        return (proc.stdout or "").strip()

    def logcat_since_info(self, since_ts: str | None) -> tuple[str, bool]:
        if since_ts:
            proc = self.shell(f"logcat -d -T {shlex.quote(since_ts)}", check=False)
            if proc.returncode == 0:
                return (proc.stdout or "", False)
        fallback = self.shell("logcat -d -t 500", check=False)
        return (fallback.stdout or "", bool(since_ts))

    def device_snapshot(
        self,
        *,
        probe_bin: str | None = None,
        dsp_dir: str | None = None,
        bin_dir: str | None = None,
        tmp_dir: str | None = None,
    ) -> dict[str, Any]:
        props_cmd = (
            "for k in ro.product.model ro.product.device ro.soc.model ro.board.platform "
            "ro.build.version.release ro.build.version.sdk ro.hardware.vulkan; do "
            'echo "$k=$(getprop "$k")"; done'
        )
        props_proc = self.shell(props_cmd, check=False)
        props: dict[str, str] = {}
        for line in (props_proc.stdout or "").splitlines():
            if "=" in line:
                k, v = line.split("=", 1)
                props[k.strip()] = v.strip()

        mem_proc = self.shell("cat /proc/meminfo", check=False)
        mem_text = mem_proc.stdout or ""
        batt_proc = self.shell("dumpsys battery", check=False)
        batt_info = _parse_battery_summary(batt_proc.stdout or "")
        df_proc = self.shell("df -h /data/local/tmp", check=False)
        df_lines = [ln.strip() for ln in (df_proc.stdout or "").splitlines() if ln.strip()]
        df_entry = df_lines[-1] if len(df_lines) >= 2 else (df_lines[0] if df_lines else "")

        snapshot: dict[str, Any] = {
            "serial": self.serial,
            "model": props.get("ro.product.model", ""),
            "device": props.get("ro.product.device", ""),
            "soc_model": props.get("ro.soc.model", ""),
            "board_platform": props.get("ro.board.platform", ""),
            "android_release": props.get("ro.build.version.release", ""),
            "android_sdk": props.get("ro.build.version.sdk", ""),
            "vulkan_hardware": props.get("ro.hardware.vulkan", ""),
            "mem_total_kb": parse_meminfo_kb(mem_text, "MemTotal"),
            "mem_available_kb": parse_meminfo_kb(mem_text, "MemAvailable"),
            "battery": batt_info,
            "storage_tmp": df_entry,
        }
        if probe_bin:
            env_parts: list[str] = []
            if tmp_dir:
                env_parts.append(f"TMPDIR={shlex.quote(tmp_dir)}")
            if bin_dir:
                env_parts.append(f"LD_LIBRARY_PATH={shlex.quote(bin_dir)}")
            probe_cmd = [shlex.quote(probe_bin)]
            if dsp_dir:
                probe_cmd.append(shlex.quote(dsp_dir))
            probe_proc = self.shell(" ".join([*env_parts, *probe_cmd]), timeout=60.0, check=False)
            combined = "\n".join(part for part in (probe_proc.stdout or "", probe_proc.stderr or "") if part)
            probe_info = parse_aegon_probe_output(combined)
            if probe_info:
                snapshot["probe"] = probe_info
                for key in ("vulkan_api_version", "vulkan_dp4a", "vulkan_fp16", "hexagon_arch_ver"):
                    if key in probe_info:
                        snapshot[key] = probe_info[key]
        return snapshot

    def list_stray_procs(self, run_id: str) -> list[str]:
        needle = f"{run_dir_for(run_id)}/"
        proc = self.shell("ps -ef", check=False)
        strays: list[str] = []
        for raw_line in (proc.stdout or "").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("UID "):
                continue
            if needle not in line:
                continue
            if " grep " in line or "ps -ef" in line:
                continue
            strays.append(line)
        return strays

    def cleanup_run_dir(self, run_id: str) -> dict[str, Any]:
        target = assert_safe_cleanup_path(run_dir_for(run_id), run_id)
        for line in self.list_stray_procs(run_id):
            pid = _extract_pid(line)
            if pid is not None and pid > 1:
                self.shell(f"kill -9 {pid}", check=False)
        q = shlex.quote(target)
        self.shell(f"rm -rf -- {q}", check=False)
        check_proc = self.shell(f"test ! -e {q}", check=False)
        remaining = self.list_stray_procs(run_id)
        return {
            "run_dir": target,
            "removed": check_proc.returncode == 0,
            "stray_procs": remaining,
        }
