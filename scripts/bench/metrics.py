from __future__ import annotations

import csv
import io
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

DEFAULT_MAX_SWAP_MIB = 64.0

_CSV_COLUMNS = (
    "sample",
    "mem_avail_kb",
    "vmhwm_kb",
    "pss_kb",
    "pss_anon_kb",
    "pss_file_kb",
    "pss_shmem_kb",
    "swappss_kb",
)
_CSV_HEADER = ",".join(_CSV_COLUMNS)
_LOADED_RE = re.compile(r"^Loaded\s+(.+?)\s+in\s+([0-9.]+)\s+ms\s*$", re.M)
_LOADED_DRAFT_RE = re.compile(r"^Loaded\s+draft\s+model\s+(.+?)\s+in\s+([0-9.]+)\s+ms\s*$", re.M)
_SESSION_CTX_RE = re.compile(r"^Session\s+context:\s+(\d+)\s+tokens\s*$", re.M)
_PREWARM_RE = re.compile(
    r"^Prewarm\s+wait:\s+([0-9.]+)\s+ms\s+"
    r"\(experts=(\d+)/(\d+),\s*t1=(\d+),\s*t2=(\d+),\s*([0-9.]+)\s+MiB,\s*"
    r"active_ms=(\d+),\s*([0-9.]+)\s+MiB/s,\s*status=([^\s)]+)\)",
    re.M,
)
_STATS_HEADER_RE = re.compile(r"^---\s+Stats\s+\(([^,\s)]+),\s*VTCM=([0-9.]+)\s+MB\)\s+---", re.M)
_PREFILL_RE = re.compile(r"^\s*Prefill:\s+(\d+)\s+tokens\s+in\s+([0-9.]+)\s+ms\s+\(([0-9.]+)\s+tok/s\)", re.M)
_DECODE_RE = re.compile(r"^\s*Decode:\s+(\d+)\s+tokens\s+in\s+([0-9.]+)\s+ms\s+\(([0-9.]+)\s+tok/s\)", re.M)
_SPEC_RE = re.compile(
    r"^\s*Spec:\s+ngram=(\d+)\s+rounds\s+\((\d+)/(\d+)\s+acc\)\s*\|\s*"
    r"mtp=(\d+)\s+rounds\s+\((\d+)/(\d+)\s+acc\)\s*\|\s*"
    r"plain=(\d+)\s+steps\s+\(([0-9.]+)\s+ms\)\s*\|\s*"
    r"mean_acc=([0-9.]+)/step\s+\(([0-9.]+)\s+tok/step\)\s*\|\s*"
    r"draft=([0-9.]+)\s+ms\s+verify=([0-9.]+)\s+ms\s*\|\s*"
    r"net=([0-9.]+)\s+tok/s",
    re.M,
)
_MEMORY_RE = re.compile(
    r"^\s*Memory:\s+Peak\s+RSS\s+\(VmHWM\)\s+([0-9.]+)\s+MiB"
    r"(?:,\s*Current\s+RSS\s+\(VmRSS\)\s+([0-9.]+)\s+MiB)?",
    re.M,
)
_REPEATED_NEWLINES_RE = re.compile(r"\n{8,}")
_REPEATED_CHAR_RE = re.compile(r"(.)\1{23,}", re.S)
_WORD_RE = re.compile(r"\S+")

_LOGCAT_FAULT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("VK_ERROR_DEVICE_LOST", re.compile(r"VK_ERROR_DEVICE_LOST")),
    ("fastrpc_shell_unsigned_3", re.compile(r"fastrpc_shell_unsigned_3")),
    ("SIGABRT", re.compile(r"\bSIGABRT\b")),
    ("SIGKILL", re.compile(r"\bSIGKILL\b")),
    ("SIGSEGV", re.compile(r"\bSIGSEGV\b")),
    ("Fatal signal", re.compile(r"Fatal signal\b")),
    (
        "KGSL_FAULT",
        re.compile(r"kgsl.*(?:fault|hang|page fault|gpu fault|context.*reset|iommu fault)", re.I),
    ),
    ("ERROR_0xC08", re.compile(r"Error code:\s*0xC08\b", re.I)),
    ("NULL_MUTEX_LOCK", re.compile(r"pthread_mutex_lock\(\s*0x0\s*\)")),
)


def build_sampler_script() -> str:
    lines = [
        "#!/system/bin/sh",
        'SETTLED_MA_KB="$1"',
        'OUT_LOG="$2"',
        'ERR_LOG="$3"',
        'CSV_LOG="$4"',
        "shift 4",
        'if [ "$1" = "--" ]; then',
        "  shift",
        "fi",
        "START_BATT=$(dumpsys battery | awk '",
        "  /^[[:space:]]*level:/ { lvl=$2; seen_lvl=1 }",
        "  /^[[:space:]]*temperature:/ { temp=$2; seen_temp=1 }",
        '  END { if (seen_temp && seen_lvl) printf "%d %d\\n", temp+0, lvl+0 }',
        "')",
        "PRE_MA_KB=$(awk '/^MemAvailable:/{print $2; exit}' /proc/meminfo)",
        'MIN_MA_KB="$SETTLED_MA_KB"',
        'if [ "$PRE_MA_KB" -gt 0 ] && [ "$MIN_MA_KB" -le 0 -o "$PRE_MA_KB" -lt "$MIN_MA_KB" ]; then',
        '  MIN_MA_KB="$PRE_MA_KB"',
        "fi",
        "PEAK_PSS_KB=0",
        "PEAK_PSS_ANON_KB=0",
        "PEAK_PSS_FILE_KB=0",
        "PEAK_PSS_SHMEM_KB=0",
        "PEAK_SWAPPSS_KB=0",
        "MAX_SWAPPSS_KB=0",
        "MAX_PSS_PLUS_SWAP_KB=0",
        "PEAK_VMHWM_KB=0",
        "SAMPLES=0",
        f'echo "{_CSV_HEADER}" > "$CSV_LOG"',
        '"$@" > "$OUT_LOG" 2> "$ERR_LOG" &',
        "PID=$!",
        'while kill -0 "$PID" 2>/dev/null; do',
        '  if [ -r "/proc/$PID/status" ] && [ -r "/proc/$PID/smaps_rollup" ]; then',
        "    LINE=$(awk '",
        "      /^MemAvailable:/ { ma = $2 }",
        "      /^VmHWM:/ { hwm = $2 }",
        "      /^Pss:/ { pss = $2 }",
        "      /^Pss_Anon:/ { pa = $2 }",
        "      /^Pss_File:/ { pf = $2 }",
        "      /^Pss_Shmem:/ { ps = $2 }",
        "      /^SwapPss:/ { sp = $2 }",
        '      END { printf "%d %d %d %d %d %d %d\\n", ma+0, hwm+0, pss+0, pa+0, pf+0, ps+0, sp+0 }',
        '    \' /proc/meminfo "/proc/$PID/status" "/proc/$PID/smaps_rollup" 2>/dev/null)',
        '    if [ -n "$LINE" ]; then',
        "      set -- $LINE",
        "      MA=$1; HWM=$2; PSS=$3; PA=$4; PF=$5; PS=$6; SP=$7",
        "      SAMPLES=$((SAMPLES + 1))",
        '      echo "$SAMPLES,$MA,$HWM,$PSS,$PA,$PF,$PS,$SP" >> "$CSV_LOG"',
        '      if [ "$MA" -gt 0 ] && [ "$MIN_MA_KB" -le 0 -o "$MA" -lt "$MIN_MA_KB" ]; then',
        "        MIN_MA_KB=$MA",
        "      fi",
        '      if [ "$HWM" -gt "$PEAK_VMHWM_KB" ]; then',
        "        PEAK_VMHWM_KB=$HWM",
        "      fi",
        '      if [ "$PSS" -gt "$PEAK_PSS_KB" ]; then',
        "        PEAK_PSS_KB=$PSS",
        "        PEAK_PSS_ANON_KB=$PA",
        "        PEAK_PSS_FILE_KB=$PF",
        "        PEAK_PSS_SHMEM_KB=$PS",
        "        PEAK_SWAPPSS_KB=$SP",
        "      fi",
        '      if [ "$SP" -gt "$MAX_SWAPPSS_KB" ]; then',
        "        MAX_SWAPPSS_KB=$SP",
        "      fi",
        "      SUM=$((PSS + SP))",
        '      if [ "$SUM" -gt "$MAX_PSS_PLUS_SWAP_KB" ]; then',
        "        MAX_PSS_PLUS_SWAP_KB=$SUM",
        "      fi",
        "    fi",
        "  else",
        "    MA=$(awk '/^MemAvailable:/ { print $2; exit }' /proc/meminfo 2>/dev/null)",
        '    if [ -n "$MA" ] && [ "$MA" -gt 0 ]; then',
        "      SAMPLES=$((SAMPLES + 1))",
        '      echo "$SAMPLES,$MA,0,0,0,0,0,0" >> "$CSV_LOG"',
        '      if [ "$MIN_MA_KB" -le 0 ] || [ "$MA" -lt "$MIN_MA_KB" ]; then',
        "        MIN_MA_KB=$MA",
        "      fi",
        "    fi",
        "  fi",
        "  sleep 0.2",
        "done",
        'wait "$PID"',
        "RC=$?",
        "END_BATT=$(dumpsys battery | awk '",
        "  /^[[:space:]]*level:/ { lvl=$2; seen_lvl=1 }",
        "  /^[[:space:]]*temperature:/ { temp=$2; seen_temp=1 }",
        '  END { if (seen_temp && seen_lvl) printf "%d %d\\n", temp+0, lvl+0 }',
        "')",
        "POST_MA_KB=$(awk '/^MemAvailable:/{print $2; exit}' /proc/meminfo)",
        'if [ "$SETTLED_MA_KB" -gt 0 ] && [ "$MIN_MA_KB" -gt 0 ]; then',
        "  DELTA_MA_KB=$((SETTLED_MA_KB - MIN_MA_KB))",
        "else",
        "  DELTA_MA_KB=0",
        "fi",
        'echo "EXIT_CODE=$RC"',
        'echo "SAMPLES=$SAMPLES"',
        'echo "START_TEMP_BATT=$START_BATT"',
        'echo "END_TEMP_BATT=$END_BATT"',
        'echo "SETTLED_MEM_AVAIL_KB=$SETTLED_MA_KB"',
        'echo "PRE_LAUNCH_MEM_AVAIL_KB=$PRE_MA_KB"',
        'echo "MIN_MEM_AVAIL_KB=$MIN_MA_KB"',
        'echo "POST_MEM_AVAIL_KB=$POST_MA_KB"',
        'echo "DELTA_MEM_AVAIL_KB=$DELTA_MA_KB"',
        'echo "PEAK_PSS_KB=$PEAK_PSS_KB"',
        'echo "PEAK_PSS_ANON_KB=$PEAK_PSS_ANON_KB"',
        'echo "PEAK_PSS_FILE_KB=$PEAK_PSS_FILE_KB"',
        'echo "PEAK_PSS_SHMEM_KB=$PEAK_PSS_SHMEM_KB"',
        'echo "PEAK_SWAPPSS_KB=$PEAK_SWAPPSS_KB"',
        'echo "MAX_SWAPPSS_KB=$MAX_SWAPPSS_KB"',
        'echo "MAX_PSS_PLUS_SWAP_KB=$MAX_PSS_PLUS_SWAP_KB"',
        'echo "PEAK_VMHWM_KB=$PEAK_VMHWM_KB"',
        'exit "$RC"',
    ]
    return "\n".join(lines) + "\n"


@dataclass(frozen=True)
class MemSample:
    sample: int
    mem_avail_kb: int
    vmhwm_kb: int
    pss_kb: int
    pss_anon_kb: int
    pss_file_kb: int
    pss_shmem_kb: int
    swappss_kb: int


@dataclass(frozen=True)
class MemorySummary:
    samples: int
    settled_mem_avail_kb: int
    pre_launch_mem_avail_kb: int
    min_mem_avail_kb: int
    post_mem_avail_kb: int
    delta_mem_avail_kb: int
    post_minus_min_kb: int
    peak_pss_kb: int
    peak_pss_anon_kb: int
    peak_pss_file_kb: int
    peak_pss_shmem_kb: int
    peak_pss_swappss_kb: int
    max_swap_pss_kb: int
    max_pss_plus_swap_kb: int
    vmhwm_kb: int
    honest_peak_ram_kb: int

    @property
    def delta_mem_avail_mib(self) -> float:
        return self.delta_mem_avail_kb / 1024.0

    @property
    def peak_pss_mib(self) -> float:
        return self.peak_pss_kb / 1024.0

    @property
    def max_swap_pss_mib(self) -> float:
        return self.max_swap_pss_kb / 1024.0

    @property
    def max_pss_plus_swap_mib(self) -> float:
        return self.max_pss_plus_swap_kb / 1024.0

    @property
    def vmhwm_mib(self) -> float:
        return self.vmhwm_kb / 1024.0

    @property
    def honest_peak_ram_mib(self) -> float:
        return self.honest_peak_ram_kb / 1024.0

    @property
    def honest_peak_ram_gib(self) -> float:
        return self.honest_peak_ram_kb / 1048576.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "samples": self.samples,
            "settled_mem_avail_kb": self.settled_mem_avail_kb,
            "settled_mem_avail_mib": round(self.settled_mem_avail_kb / 1024.0, 1),
            "pre_launch_mem_avail_kb": self.pre_launch_mem_avail_kb,
            "min_mem_avail_kb": self.min_mem_avail_kb,
            "post_mem_avail_kb": self.post_mem_avail_kb,
            "delta_mem_avail_kb": self.delta_mem_avail_kb,
            "delta_mem_avail_mib": round(self.delta_mem_avail_mib, 1),
            "post_minus_min_kb": self.post_minus_min_kb,
            "post_minus_min_mib": round(self.post_minus_min_kb / 1024.0, 1),
            "peak_pss_kb": self.peak_pss_kb,
            "peak_pss_mib": round(self.peak_pss_mib, 1),
            "peak_pss_anon_kb": self.peak_pss_anon_kb,
            "peak_pss_anon_mib": round(self.peak_pss_anon_kb / 1024.0, 1),
            "peak_pss_file_kb": self.peak_pss_file_kb,
            "peak_pss_file_mib": round(self.peak_pss_file_kb / 1024.0, 1),
            "peak_pss_shmem_kb": self.peak_pss_shmem_kb,
            "peak_pss_shmem_mib": round(self.peak_pss_shmem_kb / 1024.0, 1),
            "peak_pss_swappss_kb": self.peak_pss_swappss_kb,
            "peak_pss_swappss_mib": round(self.peak_pss_swappss_kb / 1024.0, 1),
            "max_swap_pss_kb": self.max_swap_pss_kb,
            "max_swap_pss_mib": round(self.max_swap_pss_mib, 1),
            "max_pss_plus_swap_kb": self.max_pss_plus_swap_kb,
            "max_pss_plus_swap_mib": round(self.max_pss_plus_swap_mib, 1),
            "vmhwm_kb": self.vmhwm_kb,
            "vmhwm_mib": round(self.vmhwm_mib, 1),
            "honest_peak_ram_kb": self.honest_peak_ram_kb,
            "honest_peak_ram_mib": round(self.honest_peak_ram_mib, 1),
            "honest_peak_ram_gib": round(self.honest_peak_ram_gib, 2),
        }


@dataclass(frozen=True)
class SpecStats:
    ngram_rounds: int
    ngram_accepted: int
    ngram_drafted: int
    mtp_rounds: int
    mtp_accepted: int
    mtp_drafted: int
    plain_steps: int
    plain_ms: float
    mean_acc_per_step: float
    mean_tok_per_step: float
    draft_ms: float
    verify_ms: float
    net_tok_s: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "ngram_rounds": self.ngram_rounds,
            "ngram_accepted": self.ngram_accepted,
            "ngram_drafted": self.ngram_drafted,
            "mtp_rounds": self.mtp_rounds,
            "mtp_accepted": self.mtp_accepted,
            "mtp_drafted": self.mtp_drafted,
            "plain_steps": self.plain_steps,
            "plain_ms": self.plain_ms,
            "mean_acc_per_step": self.mean_acc_per_step,
            "mean_tok_per_step": self.mean_tok_per_step,
            "draft_ms": self.draft_ms,
            "verify_ms": self.verify_ms,
            "net_tok_s": self.net_tok_s,
        }


@dataclass(frozen=True)
class PrewarmStats:
    wait_ms: float
    experts_prewarmed: int
    experts_total: int
    t1_experts: int
    t2_experts: int
    mib_prewarmed: float
    active_ms: int
    active_mb_per_s: float
    status: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "wait_ms": self.wait_ms,
            "experts_prewarmed": self.experts_prewarmed,
            "experts_total": self.experts_total,
            "t1_experts": self.t1_experts,
            "t2_experts": self.t2_experts,
            "mib_prewarmed": self.mib_prewarmed,
            "active_ms": self.active_ms,
            "active_mb_per_s": self.active_mb_per_s,
            "status": self.status,
        }


@dataclass(frozen=True)
class AegonCliStats:
    active_backend: str | None = None
    vtcm_mb: float | None = None
    load_ms: float | None = None
    draft_load_ms: float | None = None
    session_ctx: int | None = None
    prefill_tokens: int | None = None
    prefill_ms: float | None = None
    prefill_tok_s: float | None = None
    decode_tokens: int | None = None
    decode_ms: float | None = None
    decode_tok_s: float | None = None
    cli_vmhwm_mib: float | None = None
    cli_vmrss_mib: float | None = None
    spec: SpecStats | None = None
    prewarm: PrewarmStats | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "active_backend": self.active_backend,
            "vtcm_mb": self.vtcm_mb,
            "load_ms": self.load_ms,
            "load_s": round(self.load_ms / 1000.0, 2) if self.load_ms is not None else None,
            "draft_load_ms": self.draft_load_ms,
            "session_ctx": self.session_ctx,
            "prefill_tokens": self.prefill_tokens,
            "prefill_ms": self.prefill_ms,
            "prefill_tok_s": self.prefill_tok_s,
            "decode_tokens": self.decode_tokens,
            "decode_ms": self.decode_ms,
            "decode_tok_s": self.decode_tok_s,
            "cli_vmhwm_mib": self.cli_vmhwm_mib,
            "cli_vmrss_mib": self.cli_vmrss_mib,
            "spec": self.spec.to_dict() if self.spec is not None else None,
            "prewarm": self.prewarm.to_dict() if self.prewarm is not None else None,
        }


@dataclass(frozen=True)
class ValidityThresholds:
    max_swap_mib: float = DEFAULT_MAX_SWAP_MIB
    min_avail_mib: float = 0.0
    max_temp_c: float = 36.0
    expect_spec_off: bool = True


def parse_mem_csv_checked(csv_text: str) -> tuple[list[MemSample], int]:
    stripped = csv_text.strip()
    if not stripped:
        return ([], 0)
    reader = csv.DictReader(io.StringIO(stripped))
    if not reader.fieldnames:
        return ([], 1)
    header_set = {name.strip() for name in reader.fieldnames if name is not None}
    if not set(_CSV_COLUMNS).issubset(header_set):
        return ([], 1)
    samples: list[MemSample] = []
    malformed = 0
    for row in reader:
        if not row:
            continue
        if None in row:
            malformed += 1
            continue
        try:
            values = [row.get(col) for col in _CSV_COLUMNS]
            if any(val is None or not val.strip() for val in values):
                malformed += 1
                continue
            nums = [int(val.strip()) for val in values if val is not None]
        except ValueError:
            malformed += 1
            continue
        samples.append(MemSample(*nums))
    return (samples, malformed)


def parse_mem_csv(csv_text: str) -> list[MemSample]:
    samples, _malformed = parse_mem_csv_checked(csv_text)
    return samples


def parse_sampler_stdout(text: str) -> dict[str, Any]:
    parsed: dict[str, Any] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if key in ("START_TEMP_BATT", "END_TEMP_BATT"):
            parts = val.split()
            if len(parts) == 2 and parts[0].lstrip("-").isdigit() and parts[1].isdigit():
                temp_c = int(parts[0]) / 10.0
                level = int(parts[1])
                prefix = "start" if key == "START_TEMP_BATT" else "end"
                parsed[f"{prefix}_temp_c"] = temp_c
                parsed[f"{prefix}_batt_level"] = level
        elif key.isupper() and val.lstrip("-").isdigit():
            parsed[key.lower()] = int(val)
    return parsed


def analyze_memory(
    samples: Sequence[MemSample],
    *,
    settled_mem_avail_kb: int,
    pre_launch_mem_avail_kb: int | None = None,
    post_mem_avail_kb: int | None = None,
) -> MemorySummary:
    pre_kb = settled_mem_avail_kb if pre_launch_mem_avail_kb is None else pre_launch_mem_avail_kb
    post_kb = 0 if post_mem_avail_kb is None else post_mem_avail_kb

    positive_readings: list[int] = []
    if settled_mem_avail_kb > 0:
        positive_readings.append(settled_mem_avail_kb)
    if pre_kb > 0:
        positive_readings.append(pre_kb)

    peak_pss_kb = 0
    peak_pss_anon_kb = 0
    peak_pss_file_kb = 0
    peak_pss_shmem_kb = 0
    peak_pss_swappss_kb = 0
    max_swap_pss_kb = 0
    max_pss_plus_swap_kb = 0
    vmhwm_kb = 0

    for s in samples:
        if s.mem_avail_kb > 0:
            positive_readings.append(s.mem_avail_kb)
        if s.vmhwm_kb > vmhwm_kb:
            vmhwm_kb = s.vmhwm_kb
        if s.pss_kb > peak_pss_kb:
            peak_pss_kb = s.pss_kb
            peak_pss_anon_kb = s.pss_anon_kb
            peak_pss_file_kb = s.pss_file_kb
            peak_pss_shmem_kb = s.pss_shmem_kb
            peak_pss_swappss_kb = s.swappss_kb
        if s.swappss_kb > max_swap_pss_kb:
            max_swap_pss_kb = s.swappss_kb
        total = s.pss_kb + s.swappss_kb
        if total > max_pss_plus_swap_kb:
            max_pss_plus_swap_kb = total

    min_ma_kb = min(positive_readings) if positive_readings else 0
    delta_ma_kb = max(0, settled_mem_avail_kb - min_ma_kb) if settled_mem_avail_kb > 0 and min_ma_kb > 0 else 0
    post_minus_min_kb = max(0, post_kb - min_ma_kb) if post_kb > 0 and min_ma_kb > 0 else 0
    honest_peak_ram_kb = max(delta_ma_kb, max_pss_plus_swap_kb)

    return MemorySummary(
        samples=len(samples),
        settled_mem_avail_kb=settled_mem_avail_kb,
        pre_launch_mem_avail_kb=pre_kb,
        min_mem_avail_kb=min_ma_kb,
        post_mem_avail_kb=post_kb,
        delta_mem_avail_kb=delta_ma_kb,
        post_minus_min_kb=post_minus_min_kb,
        peak_pss_kb=peak_pss_kb,
        peak_pss_anon_kb=peak_pss_anon_kb,
        peak_pss_file_kb=peak_pss_file_kb,
        peak_pss_shmem_kb=peak_pss_shmem_kb,
        peak_pss_swappss_kb=peak_pss_swappss_kb,
        max_swap_pss_kb=max_swap_pss_kb,
        max_pss_plus_swap_kb=max_pss_plus_swap_kb,
        vmhwm_kb=vmhwm_kb,
        honest_peak_ram_kb=honest_peak_ram_kb,
    )


def parse_aegon_stats(stderr_text: str) -> AegonCliStats:
    load_ms: float | None = None
    for match in _LOADED_RE.finditer(stderr_text):
        if match.group(1).startswith("draft model "):
            continue
        load_ms = float(match.group(2))
        break
    draft_match = _LOADED_DRAFT_RE.search(stderr_text)
    draft_load_ms = float(draft_match.group(2)) if draft_match else None
    ctx_match = _SESSION_CTX_RE.search(stderr_text)
    session_ctx = int(ctx_match.group(1)) if ctx_match else None

    prewarm: PrewarmStats | None = None
    pw_match = _PREWARM_RE.search(stderr_text)
    if pw_match:
        prewarm = PrewarmStats(
            wait_ms=float(pw_match.group(1)),
            experts_prewarmed=int(pw_match.group(2)),
            experts_total=int(pw_match.group(3)),
            t1_experts=int(pw_match.group(4)),
            t2_experts=int(pw_match.group(5)),
            mib_prewarmed=float(pw_match.group(6)),
            active_ms=int(pw_match.group(7)),
            active_mb_per_s=float(pw_match.group(8)),
            status=pw_match.group(9),
        )

    hdr_match = _STATS_HEADER_RE.search(stderr_text)
    active_backend = hdr_match.group(1) if hdr_match else None
    vtcm_mb = float(hdr_match.group(2)) if hdr_match else None

    pf_match = _PREFILL_RE.search(stderr_text)
    prefill_tokens = int(pf_match.group(1)) if pf_match else None
    prefill_ms = float(pf_match.group(2)) if pf_match else None
    prefill_tok_s = float(pf_match.group(3)) if pf_match else None

    dc_match = _DECODE_RE.search(stderr_text)
    decode_tokens = int(dc_match.group(1)) if dc_match else None
    decode_ms = float(dc_match.group(2)) if dc_match else None
    decode_tok_s = float(dc_match.group(3)) if dc_match else None

    spec: SpecStats | None = None
    sp_match = _SPEC_RE.search(stderr_text)
    if sp_match:
        spec = SpecStats(
            ngram_rounds=int(sp_match.group(1)),
            ngram_accepted=int(sp_match.group(2)),
            ngram_drafted=int(sp_match.group(3)),
            mtp_rounds=int(sp_match.group(4)),
            mtp_accepted=int(sp_match.group(5)),
            mtp_drafted=int(sp_match.group(6)),
            plain_steps=int(sp_match.group(7)),
            plain_ms=float(sp_match.group(8)),
            mean_acc_per_step=float(sp_match.group(9)),
            mean_tok_per_step=float(sp_match.group(10)),
            draft_ms=float(sp_match.group(11)),
            verify_ms=float(sp_match.group(12)),
            net_tok_s=float(sp_match.group(13)),
        )

    mem_match = _MEMORY_RE.search(stderr_text)
    cli_vmhwm_mib = float(mem_match.group(1)) if mem_match else None
    cli_vmrss_mib = float(mem_match.group(2)) if mem_match and mem_match.group(2) else None

    return AegonCliStats(
        active_backend=active_backend,
        vtcm_mb=vtcm_mb,
        load_ms=load_ms,
        draft_load_ms=draft_load_ms,
        session_ctx=session_ctx,
        prefill_tokens=prefill_tokens,
        prefill_ms=prefill_ms,
        prefill_tok_s=prefill_tok_s,
        decode_tokens=decode_tokens,
        decode_ms=decode_ms,
        decode_tok_s=decode_tok_s,
        cli_vmhwm_mib=cli_vmhwm_mib,
        cli_vmrss_mib=cli_vmrss_mib,
        spec=spec,
        prewarm=prewarm,
    )


def _find_repeated_substring(text: str, min_len: int = 2, max_len: int = 80, min_reps: int = 5) -> str | None:
    n = len(text)
    if n < min_len * min_reps:
        return None
    for length in range(min_len, min(max_len, n // min_reps) + 1):
        limit = n - length * min_reps + 1
        for i in range(limit):
            if text[i] != text[i + length]:
                continue
            chunk = text[i : i + length]
            if not chunk.strip():
                continue
            if text[i : i + length * min_reps] == chunk * min_reps:
                return chunk
    return None


def detect_repetition_loop(text: str) -> str | None:
    if not text:
        return None
    if _REPEATED_NEWLINES_RE.search(text):
        return "8+ consecutive newlines"
    char_match = _REPEATED_CHAR_RE.search(text)
    if char_match:
        ch = char_match.group(1)
        return f"24+ repeated char {ch!r}"
    repeated_sub = _find_repeated_substring(text)
    if repeated_sub is not None:
        return f"substring repeated 5+ times: {repeated_sub!r}"
    words = _WORD_RE.findall(text.lower())
    if len(words) >= 32:
        ngrams = [tuple(words[i : i + 4]) for i in range(len(words) - 3)]
        counts = Counter(ngrams)
        top_gram, top_count = counts.most_common(1)[0]
        if top_count >= 4:
            return f"4-gram repeated {top_count} times: {' '.join(top_gram)!r}"
        unique_ratio = len(counts) / len(ngrams)
        if unique_ratio < 0.45:
            return f"low 4-gram diversity: {unique_ratio:.2f}"
    return None


def scan_logcat_faults(logcat_text: str, stderr_text: str = "", *, limit: int = 50) -> list[str]:
    combined = f"{logcat_text}\n{stderr_text}"
    found: list[str] = []
    seen: set[str] = set()
    for raw_line in combined.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        for tag, pattern in _LOGCAT_FAULT_PATTERNS:
            if pattern.search(line):
                entry = f"{tag}: {line[:200]}"
                if entry not in seen:
                    seen.add(entry)
                    found.append(entry)
                    if len(found) >= limit:
                        return found
                break
    return found


def evaluate_validity(
    *,
    exit_code: int,
    output_text: str,
    memory: MemorySummary,
    stats: AegonCliStats | None,
    start_temp_c: float | None,
    logcat_faults: Sequence[str],
    thresholds: ValidityThresholds,
    malformed_samples: int = 0,
    expected_backend: str | None = None,
) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    if memory.samples <= 0:
        reasons.append("no_samples")
    if malformed_samples > 0:
        reasons.append("bad_samples")
    if memory.max_swap_pss_mib > thresholds.max_swap_mib:
        reasons.append("swap_thrash")
    if thresholds.min_avail_mib > 0 and (memory.settled_mem_avail_kb / 1024.0) < thresholds.min_avail_mib:
        reasons.append("low_settled_ram")
    if start_temp_c is not None and start_temp_c > thresholds.max_temp_c:
        reasons.append("hot_start")
    if exit_code != 0:
        reasons.append("nonzero_exit")
    if not output_text.strip():
        reasons.append("empty_output")
    elif detect_repetition_loop(output_text) is not None:
        reasons.append("repetition_loop")
    if stats is None or stats.active_backend is None or stats.prefill_tok_s is None or stats.decode_tok_s is None:
        reasons.append("missing_stats")
    if (
        expected_backend
        and stats is not None
        and stats.active_backend is not None
        and stats.active_backend.lower() != expected_backend.lower()
    ):
        reasons.append("backend_mismatch")
    if thresholds.expect_spec_off and stats is not None and stats.spec is not None:
        sp = stats.spec
        if (
            sp.ngram_rounds > 0
            or sp.ngram_accepted > 0
            or sp.ngram_drafted > 0
            or sp.mtp_rounds > 0
            or sp.mtp_accepted > 0
            or sp.mtp_drafted > 0
        ):
            reasons.append("spec_leak")
    if logcat_faults:
        reasons.append("logcat_fault")
    return (len(reasons) == 0, reasons)
