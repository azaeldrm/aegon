from __future__ import annotations

import re
import shlex
import time
from collections.abc import Callable
from dataclasses import dataclass, field

from .adb import AdbClient, BatteryStatus, emit_progress, parse_battery_dumpsys, parse_meminfo_kb

DEFAULT_MIN_BATTERY = 15
DEFAULT_MAX_TEMP_C = 36.0
DEFAULT_SETTLE_TOLERANCE_MIB = 150.0
DEFAULT_SETTLE_INTERVAL_S = 2.0
DEFAULT_SETTLE_MAX_TRIES = 30
DEFAULT_THERMAL_POLL_S = 5.0
DEFAULT_THERMAL_TIMEOUT_S = 600.0
DEFAULT_EXTRA_FORCE_STOP = ("com.samsung.android.oneconnect",)
DEFAULT_KEEP_PACKAGES = frozenset(
    {
        "com.tailscale.ipn",
        "com.wireguard.android",
        "com.zerotier.one",
    }
)

_PKG_RE = re.compile(r"^[A-Za-z0-9_.]+$")


class PreflightError(RuntimeError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class PreflightConfig:
    min_battery: int = DEFAULT_MIN_BATTERY
    max_temp_c: float = DEFAULT_MAX_TEMP_C
    settle_tolerance_mib: float = DEFAULT_SETTLE_TOLERANCE_MIB
    settle_interval_s: float = DEFAULT_SETTLE_INTERVAL_S
    settle_max_tries: int = DEFAULT_SETTLE_MAX_TRIES
    thermal_poll_s: float = DEFAULT_THERMAL_POLL_S
    thermal_timeout_s: float = DEFAULT_THERMAL_TIMEOUT_S
    min_avail_mib: float = 0.0
    extra_force_stop: tuple[str, ...] = DEFAULT_EXTRA_FORCE_STOP
    keep_packages: tuple[str, ...] = ()
    allow_hot_start: bool = False
    allow_low_ram: bool = False


@dataclass
class PreflightResult:
    battery_level: int
    start_temp_c: float
    settled_mem_avail_kb: int
    settle_diff_kb: int
    settle_tries: int
    stopped_packages: list[str] = field(default_factory=list)
    steps_executed: list[str] = field(default_factory=list)
    hot_start: bool = False
    low_settled_ram: bool = False

    def to_dict(self) -> dict[str, object]:
        return {
            "battery_level": self.battery_level,
            "start_temp_c": round(self.start_temp_c, 1),
            "settled_mem_avail_kb": self.settled_mem_avail_kb,
            "settled_mem_avail_mib": round(self.settled_mem_avail_kb / 1024.0, 1),
            "settle_diff_kb": self.settle_diff_kb,
            "settle_tries": self.settle_tries,
            "stopped_packages": list(self.stopped_packages),
            "steps_executed": list(self.steps_executed),
            "hot_start": self.hot_start,
            "low_settled_ram": self.low_settled_ram,
        }


def parse_mem_available_kb(text: str) -> int:
    value = parse_meminfo_kb(text, "MemAvailable")
    if value is None:
        raise ValueError(f"unable to parse MemAvailable from meminfo: {text!r}")
    return value


def _read_battery(adb: AdbClient) -> BatteryStatus:
    proc = adb.shell("dumpsys battery", check=True)
    return parse_battery_dumpsys(proc.stdout or "")


def _read_mem_available_kb(adb: AdbClient) -> int:
    proc = adb.shell("cat /proc/meminfo", check=True)
    return parse_mem_available_kb(proc.stdout or "")


def _parse_third_party_packages(text: str) -> list[str]:
    packages: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("package:"):
            pkg = stripped.split(":", 1)[1].strip()
            if _PKG_RE.fullmatch(pkg):
                packages.append(pkg)
    return packages


def run_preflight(
    adb: AdbClient,
    config: PreflightConfig,
    *,
    sleep_fn: Callable[[float], None] = time.sleep,
    clock_fn: Callable[[], float] = time.monotonic,
) -> PreflightResult:
    steps_executed: list[str] = []

    steps_executed.append("battery_guard")
    batt = _read_battery(adb)
    emit_progress(
        "preflight",
        f"battery={batt.level}% temp={batt.temp_c:.1f}C (min={config.min_battery}% max={config.max_temp_c:.1f}C)",
    )
    if batt.level < config.min_battery:
        raise PreflightError(
            "low_battery",
            f"battery level {batt.level}% is below minimum {config.min_battery}%",
        )

    steps_executed.append("thermal_wait")
    hot_start = False
    deadline_start = clock_fn()
    first_poll = True
    while True:
        if not first_poll:
            batt = _read_battery(adb)
            if batt.level < config.min_battery:
                raise PreflightError(
                    "low_battery",
                    f"battery level dropped to {batt.level}% (below {config.min_battery}%) during thermal wait",
                )
        first_poll = False
        if batt.temp_c <= config.max_temp_c:
            break
        elapsed = clock_fn() - deadline_start
        if elapsed > config.thermal_timeout_s:
            if config.allow_hot_start:
                hot_start = True
                break
            raise PreflightError(
                "hot_start",
                f"device stayed at {batt.temp_c:.1f} C (> {config.max_temp_c:.1f} C) after {elapsed:.1f} s",
            )
        emit_progress(
            "preflight",
            f"cooling temp={batt.temp_c:.1f}C > {config.max_temp_c:.1f}C elapsed={elapsed:.0f}s",
        )
        sleep_fn(config.thermal_poll_s)

    steps_executed.append("force_stop_apps")
    pm_proc = adb.shell("pm list packages -3", check=False)
    pkgs = set(_parse_third_party_packages(pm_proc.stdout or ""))
    for extra in config.extra_force_stop:
        if _PKG_RE.fullmatch(extra):
            pkgs.add(extra)
    pkgs -= DEFAULT_KEEP_PACKAGES | set(config.keep_packages)
    stopped_packages = sorted(pkgs)
    for pkg in stopped_packages:
        adb.shell(f"am force-stop {shlex.quote(pkg)}", check=False)
    adb.shell("am kill-all", check=False)
    emit_progress("preflight", f"force-stop {len(stopped_packages)} packages")

    steps_executed.append("mem_settle")
    tolerance_kb = int(config.settle_tolerance_mib * 1024)
    prev_kb = _read_mem_available_kb(adb)
    cur_kb = prev_kb
    diff_kb = 0
    settled = False
    tries = 0
    for attempt in range(1, config.settle_max_tries + 1):
        tries = attempt
        sleep_fn(config.settle_interval_s)
        cur_kb = _read_mem_available_kb(adb)
        diff_kb = abs(cur_kb - prev_kb)
        if diff_kb <= tolerance_kb:
            settled = True
            break
        prev_kb = cur_kb
    if not settled:
        raise PreflightError(
            "ram_unsettled",
            f"MemAvailable failed to settle within +/-{config.settle_tolerance_mib:.1f} MiB "
            f"after {config.settle_max_tries} tries (last diff {diff_kb / 1024.0:.1f} MiB)",
        )
    emit_progress(
        "preflight",
        f"mem_avail={cur_kb / 1024.0:.1f} MiB (diff={diff_kb / 1024.0:.1f} MiB, tries={tries})",
    )

    low_settled_ram = False
    if config.min_avail_mib > 0 and (cur_kb / 1024.0) < config.min_avail_mib:
        low_settled_ram = True
        if not config.allow_low_ram:
            raise PreflightError(
                "low_settled_ram",
                f"settled MemAvailable {cur_kb / 1024.0:.1f} MiB is below minimum {config.min_avail_mib:.1f} MiB",
            )

    return PreflightResult(
        battery_level=batt.level,
        start_temp_c=batt.temp_c,
        settled_mem_avail_kb=cur_kb,
        settle_diff_kb=diff_kb,
        settle_tries=tries,
        stopped_packages=stopped_packages,
        steps_executed=steps_executed,
        hot_start=hot_start,
        low_settled_ram=low_settled_ram,
    )
