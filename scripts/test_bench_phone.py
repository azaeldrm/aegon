#!/usr/bin/env python3

from __future__ import annotations

import hashlib
import io
import json
import shlex
import subprocess
import sys
import tempfile
import unittest
import urllib.error
import urllib.request
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from bench import adb as bench_adb
from bench import cli as bench_cli
from bench import metrics as bench_metrics
from bench import modes as bench_modes
from bench import preflight as bench_preflight
from bench import report as bench_report
from bench import staging as bench_staging

QWEN4_CSV_SAMPLE = "\n".join(
    [
        bench_metrics.CSV_HEADER,
        "1,6853932,1228,411,352,59,0,0",
        "68,1392324,3112804,3080996,2544324,536671,1,175456",
        "73,1390236,3112804,2112871,1502608,610262,1,1217488",
        "126,1061348,3112804,698082,686636,11445,1,2080304",
        "168,1108444,3112804,418811,417720,1090,0,2374020",
        "243,5459576,3112804,179720,160944,18775,1,141736",
    ]
)

QWEN4_STDERR_SAMPLE = "\n".join(
    [
        "aegon-hexagon: UDMA enabled (probe ok, mode 1, dm_status=0x00000000)",
        "aegon-hexagon: HMX on (ctx=0x74052930)",
        "Loaded /data/local/tmp/aegon/35b-like4like/Qwen4-35B-A3B-L.aegon in 5525.6 ms",
        "Session context: 4096 tokens",
        "Prewarm wait: 12098.6 ms (experts=9958/10240, t1=4781, t2=5177, 4855.0 MiB, active_ms=12117, 400.7 MiB/s, status=pressure)",
        "",
        "--- Stats (Hexagon, VTCM=8.0 MB) ---",
        "  Prefill: 573 tokens in 38354.4 ms (14.94 tok/s)",
        "  Decode:  127 tokens in 12157.8 ms (10.45 tok/s)",
        "  Spec:    ngram=0 rounds (0/0 acc) | mtp=0 rounds (0/0 acc) | plain=127 steps (12157.8 ms) | mean_acc=0.00/step (1.00 tok/step) | draft=0.0 ms verify=0.0 ms | net=10.45 tok/s",
        "  Memory:  Peak RSS (VmHWM) 3039.8 MiB, Current RSS (VmRSS) 1167.1 MiB",
    ]
)

QWEN4_OUT_SAMPLE = "\n".join(
    [
        "# Memory Bandwidth, Cache Hierarchy, Quantization Block Size, and KV-Cache Layout in On-Device LLM Inference",
        "",
        "## Introduction",
        "",
        "Running quantized large language models on mobile devices demands a deep understanding of the memory hierarchy, "
        "because the bottleneck shifts dramatically between the two phases of inference. Prompt prefill is compute-bound: "
        "the same weight matrices are reused across many tokens, so arithmetic intensity scales with batch size and the "
        "limiting factor is whether the matrix units or GPU tensor pipelines saturate. Autoregressive decoding is "
        "memory-bandwidth-bound: each token requires streaming every weight matrix and the accumulated KV-cache from "
        "DRAM, and peak",
    ]
)

PARIS_ANSWER = "The capital of France is Paris. The Seine River flows through Paris."

FLIP4_PROBE_SAMPLE = "\n".join(
    [
        "=== AEGON HEXAGON CDSP PROBE ===",
        "  ARCH_VER                 = 0x1008c69 (v69)",
        "FAIL: Could not open unsigned CDSP module!",
        "=== AEGON VULKAN COMPUTE PROBE ===",
        "  GPU: Adreno (TM) 730 (vendor=0x5143, device=0x7030002, Vulkan 1.1.128)",
        "  Extensions: float16_int8=true 8bit_storage=true 16bit_storage=true int_dot_prod=false coop_matrix=false",
        "  Features: fp16=1 int8=1 buf8=1 buf16=1 int_dot=0 coop_mat=0",
    ]
)


def _completed(args: list[str], rc: int = 0, stdout: str = "", stderr: str = "") -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(args=args, returncode=rc, stdout=stdout, stderr=stderr)


def _battery_text(level: int = 50, temp_tenths: int = 335, ac: bool = False) -> str:
    return "\n".join(
        [
            "Current Battery Service state:",
            f"  AC powered: {'true' if ac else 'false'}",
            "  USB powered: false",
            "  Wireless powered: false",
            f"  level: {level}",
            f"  temperature: {temp_tenths}",
        ]
    )


def _meminfo_text(avail_kb: int, total_kb: int = 11350580) -> str:
    return f"MemTotal:       {total_kb} kB\nMemAvailable:    {avail_kb} kB\n"


def _make_stats_stderr(
    backend: str,
    *,
    load_ms: float = 1234.5,
    draft_load_ms: float | None = None,
    prefill_tok_s: float = 250.0,
    decode_tok_s: float = 25.0,
    ngram_rounds: int = 0,
    ngram_acc: int = 0,
    ngram_draft: int = 0,
    mtp_rounds: int = 0,
    mtp_acc: int = 0,
    mtp_draft: int = 0,
    plain_steps: int = 127,
    prewarm_line: str | None = None,
) -> str:
    lines = [
        f"Loaded /data/local/tmp/aegon/models/m.aegon in {load_ms:.1f} ms",
    ]
    if draft_load_ms is not None:
        lines.append(f"Loaded draft model /data/local/tmp/aegon/models/drafters/d.aegon in {draft_load_ms:.1f} ms")
    lines.append("Session context: 4096 tokens")
    if prewarm_line:
        lines.append(prewarm_line)
    lines.extend(
        [
            f"--- Stats ({backend}, VTCM=8.0 MB) ---",
            f"  Prefill: 512 tokens in 2048.0 ms ({prefill_tok_s:.2f} tok/s)",
            f"  Decode:  127 tokens in 5080.0 ms ({decode_tok_s:.2f} tok/s)",
            (
                f"  Spec:    ngram={ngram_rounds} rounds ({ngram_acc}/{ngram_draft} acc) | "
                f"mtp={mtp_rounds} rounds ({mtp_acc}/{mtp_draft} acc) | "
                f"plain={plain_steps} steps (5080.0 ms) | mean_acc=0.00/step (1.00 tok/step) | "
                f"draft=0.0 ms verify=0.0 ms | net={decode_tok_s:.2f} tok/s"
            ),
            "  Memory:  Peak RSS (VmHWM) 1400.0 MiB, Current RSS (VmRSS) 1380.0 MiB",
        ]
    )
    return "\n".join(lines) + "\n"


class TestAdbSafety(unittest.TestCase):
    def test_blank_serial_rejected(self) -> None:
        for bad in ("", "   ", "\t"):
            with self.assertRaises(ValueError):
                bench_adb.AdbClient(bad)

    def test_forbidden_subcommands_blocked_before_runner(self) -> None:
        calls: list[list[str]] = []

        def fake_runner(cmd: list[str], *, timeout: float) -> subprocess.CompletedProcess[str]:
            calls.append(cmd)
            return _completed(cmd)

        client = bench_adb.AdbClient("FAKE1234", runner=fake_runner)
        bad_invocations = [
            ["connect", "192.0.2.10:5555"],
            ["tcpip", "5555"],
            ["disconnect"],
            ["reconnect", "offline"],
            ["pair", "192.0.2.10:12345"],
            ["kill-server"],
            ["start-server"],
            ["usb"],
            ["-s", "OTHER", "tcpip", "5555"],
            ["-H", "localhost", "-P", "5037", "connect", "192.0.2.10:5555"],
            ["-sOTHER", "disconnect"],
            ["-d", "KILL-SERVER"],
        ]
        for args in bad_invocations:
            with self.assertRaises(bench_adb.ForbiddenAdbCommandError):
                client.run(args)
        self.assertEqual(calls, [])

    def test_extract_adb_subcommand_handles_global_flags(self) -> None:
        self.assertEqual(bench_adb.extract_adb_subcommand(["-s", "SER", "shell", "echo hi"]), "shell")
        self.assertEqual(bench_adb.extract_adb_subcommand(["-H", "h", "-P", "5037", "push", "a", "b"]), "push")
        self.assertEqual(bench_adb.extract_adb_subcommand(["--one-device=abc", "tcpip", "5555"]), "tcpip")

    def test_validate_run_id_and_paths(self) -> None:
        self.assertEqual(bench_adb.validate_run_id("bench-2026-01"), "bench-2026-01")
        for bad_id in ("", ".", "..", "a/b", "a..b", "models", "drafters", "MODELS", "-leading"):
            with self.assertRaises(bench_adb.UnsafePathError):
                bench_adb.validate_run_id(bad_id)

        for bad_path in (
            "",
            "/data/local/tmp/aegon",
            "/data/local/tmp/aegon/",
            "/data/local/tmp/aegon/models",
            "/data/local/tmp/aegon/models/drafters",
            "/data/local/tmp/siren-files",
            "/data/local/tmp/roar-models",
            "/data/local/tmp/aegon_vk_cache_foo.bin",
            "/data/local/tmp/aegon/other-run",
            "/data/local/tmp/aegon/my-run/../models",
        ):
            with self.assertRaises(bench_adb.UnsafePathError):
                bench_adb.assert_safe_cleanup_path(bad_path, "my-run")

        safe = bench_adb.assert_safe_cleanup_path("/data/local/tmp/aegon/my-run", "my-run")
        self.assertEqual(safe, "/data/local/tmp/aegon/my-run")

        for bad_write in (
            "/data/local/tmp/siren-files/foo.bin",
            "/data/local/tmp/roar-models/bar.aegon",
            "/data/local/tmp/aegon_vk_cache_123.bin",
            "/data/local/tmp/aegon/models",
            "/data/local/tmp/aegon/models/../siren-files/x",
            "/etc/passwd",
        ):
            with self.assertRaises(bench_adb.UnsafePathError):
                bench_adb.assert_safe_write_path(bad_write, allow_shared_model=True)

        self.assertEqual(
            bench_adb.assert_safe_write_path("/data/local/tmp/aegon/models/q.aegon", allow_shared_model=True),
            "/data/local/tmp/aegon/models/q.aegon",
        )
        with self.assertRaises(bench_adb.UnsafePathError):
            bench_adb.assert_safe_write_path("/data/local/tmp/aegon/models/q.aegon", allow_shared_model=False)


class TestMemoryAndValidity(unittest.TestCase):
    def test_swappss_2gb_regression_from_qwen4_csv(self) -> None:
        samples = bench_metrics.parse_mem_csv(QWEN4_CSV_SAMPLE)
        summary = bench_metrics.analyze_memory(
            samples,
            settled_mem_avail_kb=6860000,
            pre_launch_mem_avail_kb=6853932,
            post_mem_avail_kb=5459576,
        )
        self.assertEqual(summary.peak_pss_kb, 3080996)
        self.assertEqual(summary.peak_pss_swappss_kb, 175456)
        self.assertEqual(summary.max_swap_pss_kb, 2374020)
        self.assertEqual(summary.max_pss_plus_swap_kb, 3330359)
        self.assertEqual(summary.vmhwm_kb, 3112804)

        stats = bench_metrics.parse_aegon_stats(QWEN4_STDERR_SAMPLE)
        self.assertEqual(stats.active_backend, "Hexagon")
        self.assertEqual(stats.load_ms, 5525.6)
        self.assertIsNotNone(stats.prewarm)
        assert stats.prewarm is not None
        self.assertEqual(stats.prewarm.experts_prewarmed, 9958)
        self.assertEqual(stats.prewarm.experts_total, 10240)
        self.assertEqual(stats.prewarm.status, "pressure")

        valid, reasons = bench_metrics.evaluate_validity(
            exit_code=0,
            output_text=QWEN4_OUT_SAMPLE,
            memory=summary,
            stats=stats,
            start_temp_c=34.0,
            logcat_faults=[],
            thresholds=bench_metrics.ValidityThresholds(max_swap_mib=64.0, max_temp_c=36.0, expect_spec_off=True),
            expected_backend="hexagon",
        )
        self.assertFalse(valid)
        self.assertIn("swap_thrash", reasons)
        self.assertNotIn("repetition_loop", reasons)
        self.assertNotIn("spec_leak", reasons)
        self.assertNotIn("backend_mismatch", reasons)

    def test_zero_samples_malformed_csv_missing_stats_and_backend_mismatch(self) -> None:
        empty_mem = bench_metrics.analyze_memory([], settled_mem_avail_kb=6000000)
        valid, reasons = bench_metrics.evaluate_validity(
            exit_code=0,
            output_text=PARIS_ANSWER,
            memory=empty_mem,
            stats=None,
            start_temp_c=33.0,
            logcat_faults=[],
            thresholds=bench_metrics.ValidityThresholds(),
        )
        self.assertFalse(valid)
        self.assertIn("no_samples", reasons)
        self.assertIn("missing_stats", reasons)

        bad_csv = "\n".join(
            [
                bench_metrics.CSV_HEADER,
                "1,5000000,1000,1000,500,500,0,0",
                "2,5000000,BROKEN",
            ]
        )
        parsed, malformed = bench_metrics.parse_mem_csv_checked(bad_csv)
        self.assertEqual(len(parsed), 1)
        self.assertEqual(malformed, 1)

        mem = bench_metrics.analyze_memory(parsed, settled_mem_avail_kb=0)
        self.assertEqual(mem.min_mem_avail_kb, 5000000)
        vk_stats = bench_metrics.parse_aegon_stats(_make_stats_stderr("Vulkan"))
        valid2, reasons2 = bench_metrics.evaluate_validity(
            exit_code=0,
            output_text=PARIS_ANSWER,
            memory=mem,
            stats=vk_stats,
            start_temp_c=33.0,
            logcat_faults=[],
            thresholds=bench_metrics.ValidityThresholds(),
            malformed_samples=malformed,
            expected_backend="hexagon",
        )
        self.assertFalse(valid2)
        self.assertIn("bad_samples", reasons2)
        self.assertIn("backend_mismatch", reasons2)

        sampler_sh = bench_metrics.build_sampler_script()
        self.assertIn("seen_temp && seen_lvl", sampler_sh)
        self.assertIn('echo "$SAMPLES,$MA,0,0,0,0,0,0" >> "$CSV_LOG"', sampler_sh)

    def test_honest_peak_mmap_vs_ion_dsp(self) -> None:
        mmap_samples = [
            bench_metrics.MemSample(1, 5600000, 4424500, 4418200, 1459100, 2958500, 600, 0),
        ]
        mmap_summary = bench_metrics.analyze_memory(mmap_samples, settled_mem_avail_kb=6800000)
        self.assertEqual(mmap_summary.delta_mem_avail_kb, 1200000)
        self.assertEqual(mmap_summary.max_pss_plus_swap_kb, 4418200)
        self.assertEqual(mmap_summary.honest_peak_ram_kb, mmap_summary.max_pss_plus_swap_kb)
        self.assertGreater(mmap_summary.honest_peak_ram_kb, mmap_summary.delta_mem_avail_kb)

        ion_samples = [
            bench_metrics.MemSample(1, 4600000, 1913241, 1909964, 27136, 1882828, 0, 0),
        ]
        ion_summary = bench_metrics.analyze_memory(ion_samples, settled_mem_avail_kb=6926937)
        self.assertEqual(ion_summary.delta_mem_avail_kb, 2326937)
        self.assertEqual(ion_summary.max_pss_plus_swap_kb, 1909964)
        self.assertEqual(ion_summary.honest_peak_ram_kb, ion_summary.delta_mem_avail_kb)
        self.assertGreater(ion_summary.honest_peak_ram_kb, ion_summary.max_pss_plus_swap_kb)

    def test_repetition_loop_and_coherent_prose(self) -> None:
        prompt_512 = bench_modes.load_prompt_512()
        self.assertIsNone(bench_metrics.detect_repetition_loop(prompt_512))
        self.assertIsNone(bench_metrics.detect_repetition_loop(QWEN4_OUT_SAMPLE))
        self.assertIsNone(bench_metrics.detect_repetition_loop(PARIS_ANSWER))

        self.assertIsNotNone(bench_metrics.detect_repetition_loop("!" * 30))
        self.assertIsNotNone(bench_metrics.detect_repetition_loop("\n" * 10 + "</think>"))
        self.assertIsNotNone(bench_metrics.detect_repetition_loop("ch an-" * 8))
        loop_words = ("the model repeats this phrase " * 12).strip()
        self.assertIsNotNone(bench_metrics.detect_repetition_loop(loop_words))

    def test_logcat_faults_and_validity_alarms(self) -> None:
        logcat = "\n".join(
            [
                "12-29 10:00:01.000 E vulkan: VK_ERROR_DEVICE_LOST",
                "12-29 10:00:02.000 F DEBUG: Abort message fastrpc_shell_unsigned_3 crash",
                "12-29 10:00:03.000 E libc: Fatal signal 6 (SIGABRT)",
                "12-29 10:00:04.000 E kernel: kgsl-3d0: page fault addr=0x0",
                "12-29 10:00:05.000 E lowmemorykiller: SIGKILL sent",
            ]
        )
        faults = bench_metrics.scan_logcat_faults(logcat)
        self.assertGreaterEqual(len(faults), 5)

        benign_s21fe = (
            "12-30 03:16:06.460  1612 25687 I cdsprpcd: "
            "vendor/qcom/proprietary/commonsys-intf/adsprpc/src/apps_std_imp.c:777: "
            "Successfully opened file /vendor/dsp/cdsp/fastrpc_shell_unsigned_3"
        )
        benign_flip4 = (
            "12-30 03:20:30.648  1858 26148 I cdsprpcd: "
            "vendor/qcom/proprietary/adsprpc/src/apps_std_imp.c:860: "
            "Successfully opened file /vendor/dsp/cdsp/fastrpc_shell_unsigned_3"
        )
        self.assertEqual(bench_metrics.scan_logcat_faults(benign_s21fe), [])
        self.assertEqual(bench_metrics.scan_logcat_faults(benign_flip4), [])
        self.assertEqual(bench_metrics.scan_logcat_faults(f"{benign_s21fe}\n{benign_flip4}"), [])

        ssr_line = (
            "12-30 03:52:54.305  1858  1858 E cdsprpcd: "
            "vendor/qcom/proprietary/adsprpc/src/cdsprpcd.c:58:"
            "cdsp daemon will restart after 100ms..."
        )
        ssr_faults = bench_metrics.scan_logcat_faults(ssr_line)
        self.assertEqual(len(ssr_faults), 1)
        self.assertTrue(ssr_faults[0].startswith("CDSP_SSR:"))

        reset_faults = bench_metrics.scan_logcat_faults("remote_handle64_invoke(method=29) failed: 0x00000068")
        self.assertEqual(len(reset_faults), 1)
        self.assertTrue(reset_faults[0].startswith("FASTRPC_RESET_0x68:"))

        reset_short_faults = bench_metrics.scan_logcat_faults("adsprpc: Error 0x68 on CDSP handle")
        self.assertEqual(len(reset_short_faults), 1)
        self.assertTrue(reset_short_faults[0].startswith("FASTRPC_RESET_0x68:"))

        mem_map_faults = bench_metrics.scan_logcat_faults("remote_mem_map failed to map buffer")
        self.assertEqual(len(mem_map_faults), 1)
        self.assertTrue(mem_map_faults[0].startswith("REMOTE_MEM_MAP_FAILED:"))

        real_shell_faults = bench_metrics.scan_logcat_faults(
            "12-30 03:52:54.310  1858  1858 E cdsprpcd: fastrpc_shell_unsigned_3 died unexpectedly"
        )
        self.assertEqual(len(real_shell_faults), 1)
        self.assertTrue(real_shell_faults[0].startswith("fastrpc_shell_unsigned_3:"))

        self.assertEqual(len(bench_metrics.scan_logcat_faults("subsystem cdsp restart triggered")), 1)
        self.assertEqual(len(bench_metrics.scan_logcat_faults("kernel: CDSP SSR detected")), 1)
        self.assertEqual(bench_metrics.scan_logcat_faults("modem subsystem audio restart completed"), [])
        self.assertEqual(bench_metrics.scan_logcat_faults("adsp: SSR telemetry enabled"), [])
        self.assertEqual(bench_metrics.scan_logcat_faults("hexdump: 0x10 0x68 0x20"), [])

        for msg in (
            "adsprpc: invoke failed: 0x68",
            "adsprpc: Error code: 0x68",
            "adsprpc: Error 0x68",
            "remote_handle64_invoke returned 0x00000068",
        ):
            hits = bench_metrics.scan_logcat_faults(msg)
            self.assertEqual(len(hits), 1, msg)
            self.assertTrue(hits[0].startswith("FASTRPC_RESET_0x68:"), msg)

        for msg in (
            "cdsprpcd: fastrpc_shell_unsigned_3 stopped",
            "cdsprpcd: fastrpc_shell_unsigned_3 exited with status 1",
        ):
            hits = bench_metrics.scan_logcat_faults(msg)
            self.assertEqual(len(hits), 1, msg)
            self.assertTrue(hits[0].startswith("fastrpc_shell_unsigned_3:"), msg)

        fortify_faults = bench_metrics.scan_logcat_faults(
            "12-30 03:52:54.320  1858  1858 F libc: FORTIFY: pthread_mutex_lock called on a destroyed mutex"
        )
        self.assertEqual(len(fortify_faults), 1)
        self.assertTrue(fortify_faults[0].startswith("NULL_MUTEX_LOCK:"))

        healthy_mem = bench_metrics.analyze_memory(
            [bench_metrics.MemSample(1, 5000000, 1000000, 1000000, 50000, 950000, 0, 0)],
            settled_mem_avail_kb=6000000,
        )
        leaked_stats = bench_metrics.parse_aegon_stats(
            _make_stats_stderr("Vulkan", ngram_rounds=2, ngram_acc=1, ngram_draft=4)
        )
        valid, reasons = bench_metrics.evaluate_validity(
            exit_code=1,
            output_text="",
            memory=healthy_mem,
            stats=leaked_stats,
            start_temp_c=38.5,
            logcat_faults=faults,
            thresholds=bench_metrics.ValidityThresholds(
                max_swap_mib=64.0,
                min_avail_mib=6000.0,
                max_temp_c=36.0,
                expect_spec_off=True,
            ),
        )
        self.assertFalse(valid)
        self.assertEqual(
            set(reasons),
            {"low_settled_ram", "hot_start", "nonzero_exit", "empty_output", "spec_leak", "logcat_fault"},
        )

        valid_draft, reasons_draft = bench_metrics.evaluate_validity(
            exit_code=0,
            output_text=PARIS_ANSWER,
            memory=healthy_mem,
            stats=leaked_stats,
            start_temp_c=33.0,
            logcat_faults=[],
            thresholds=bench_metrics.ValidityThresholds(expect_spec_off=False),
        )
        self.assertTrue(valid_draft)
        self.assertEqual(reasons_draft, [])


class TestPreflight(unittest.TestCase):
    def test_strict_execution_order(self) -> None:
        log: list[str] = []

        def fake_runner(cmd: list[str], *, timeout: float) -> subprocess.CompletedProcess[str]:
            shell_cmd = cmd[-1]
            log.append(shell_cmd)
            if shell_cmd == "dumpsys battery":
                return _completed(cmd, stdout=_battery_text(level=42, temp_tenths=340))
            if shell_cmd == "pm list packages -3":
                return _completed(cmd, stdout="package:com.example.foo\npackage:com.keep.me\n")
            if shell_cmd == "cat /proc/meminfo":
                return _completed(cmd, stdout=_meminfo_text(6500000))
            return _completed(cmd)

        adb = bench_adb.AdbClient("SER", runner=fake_runner)
        cfg = bench_preflight.PreflightConfig(keep_packages=("com.keep.me",), min_avail_mib=5000.0)
        result = bench_preflight.run_preflight(adb, cfg, sleep_fn=lambda _: None)

        self.assertEqual(
            result.steps_executed,
            ["battery_guard", "thermal_wait", "force_stop_apps", "mem_settle"],
        )
        self.assertEqual(result.stopped_packages, ["com.example.foo", "com.samsung.android.oneconnect"])
        self.assertEqual(log[0], "dumpsys battery")
        self.assertEqual(log[1], "pm list packages -3")
        self.assertIn("am force-stop com.example.foo", log)
        self.assertIn("am force-stop com.samsung.android.oneconnect", log)
        self.assertEqual(log[log.index("am kill-all") + 1], "cat /proc/meminfo")

    def test_low_battery_aborts_immediately(self) -> None:
        log: list[str] = []

        def fake_runner(cmd: list[str], *, timeout: float) -> subprocess.CompletedProcess[str]:
            log.append(cmd[-1])
            return _completed(cmd, stdout=_battery_text(level=10, temp_tenths=300))

        adb = bench_adb.AdbClient("SER", runner=fake_runner)
        with self.assertRaises(bench_preflight.PreflightError) as ctx:
            bench_preflight.run_preflight(adb, bench_preflight.PreflightConfig(min_battery=15), sleep_fn=lambda _: None)
        self.assertEqual(ctx.exception.code, "low_battery")
        self.assertEqual(log, ["dumpsys battery"])

    def test_thermal_wait_loops_and_times_out(self) -> None:
        temps = iter([385, 372, 358])

        def cooling_runner(cmd: list[str], *, timeout: float) -> subprocess.CompletedProcess[str]:
            s = cmd[-1]
            if s == "dumpsys battery":
                return _completed(cmd, stdout=_battery_text(level=50, temp_tenths=next(temps)))
            if s == "pm list packages -3":
                return _completed(cmd, stdout="")
            if s == "cat /proc/meminfo":
                return _completed(cmd, stdout=_meminfo_text(6000000))
            return _completed(cmd)

        adb = bench_adb.AdbClient("SER", runner=cooling_runner)
        sleeps: list[float] = []
        res = bench_preflight.run_preflight(adb, bench_preflight.PreflightConfig(), sleep_fn=sleeps.append)
        self.assertEqual(res.start_temp_c, 35.8)
        self.assertGreaterEqual(len(sleeps), 2)

        now = [0.0]

        def hot_runner(cmd: list[str], *, timeout: float) -> subprocess.CompletedProcess[str]:
            return _completed(cmd, stdout=_battery_text(level=50, temp_tenths=395))

        def fake_sleep(dt_s: float) -> None:
            now[0] += dt_s

        adb_hot = bench_adb.AdbClient("SER", runner=hot_runner)
        with self.assertRaises(bench_preflight.PreflightError) as ctx:
            bench_preflight.run_preflight(
                adb_hot,
                bench_preflight.PreflightConfig(thermal_timeout_s=10.0, thermal_poll_s=5.0),
                sleep_fn=fake_sleep,
                clock_fn=lambda: now[0],
            )
        self.assertEqual(ctx.exception.code, "hot_start")

    def test_min_avail_mib_rejection(self) -> None:
        def fake_runner(cmd: list[str], *, timeout: float) -> subprocess.CompletedProcess[str]:
            s = cmd[-1]
            if s == "dumpsys battery":
                return _completed(cmd, stdout=_battery_text(level=50, temp_tenths=330))
            if s == "pm list packages -3":
                return _completed(cmd, stdout="")
            if s == "cat /proc/meminfo":
                return _completed(cmd, stdout=_meminfo_text(4096 * 1024))
            return _completed(cmd)

        adb = bench_adb.AdbClient("SER", runner=fake_runner)
        with self.assertRaises(bench_preflight.PreflightError) as ctx:
            bench_preflight.run_preflight(
                adb,
                bench_preflight.PreflightConfig(min_avail_mib=5500.0),
                sleep_fn=lambda _: None,
            )
        self.assertEqual(ctx.exception.code, "low_settled_ram")

    def test_vpn_tunnels_never_force_stopped_with_empty_keep_packages(self) -> None:
        log: list[str] = []

        def fake_runner(cmd: list[str], *, timeout: float) -> subprocess.CompletedProcess[str]:
            shell_cmd = cmd[-1]
            log.append(shell_cmd)
            if shell_cmd == "dumpsys battery":
                return _completed(cmd, stdout=_battery_text(level=60, temp_tenths=320))
            if shell_cmd == "pm list packages -3":
                return _completed(
                    cmd,
                    stdout="\n".join(
                        [
                            "package:com.tailscale.ipn",
                            "package:com.wireguard.android",
                            "package:com.zerotier.one",
                            "package:com.example.foo",
                        ]
                    )
                    + "\n",
                )
            if shell_cmd == "cat /proc/meminfo":
                return _completed(cmd, stdout=_meminfo_text(6500000))
            return _completed(cmd)

        adb = bench_adb.AdbClient("SER", runner=fake_runner)
        cfg = bench_preflight.PreflightConfig(keep_packages=())
        result = bench_preflight.run_preflight(adb, cfg, sleep_fn=lambda _: None)

        self.assertEqual(result.stopped_packages, ["com.example.foo", "com.samsung.android.oneconnect"])
        for vpn_pkg in ("com.tailscale.ipn", "com.wireguard.android", "com.zerotier.one"):
            self.assertNotIn(vpn_pkg, result.stopped_packages)
            self.assertNotIn(f"am force-stop {vpn_pkg}", log)
        self.assertIn("am force-stop com.example.foo", log)
        self.assertFalse(result.to_dict()["force_stop_skipped"])

    def test_skip_force_stop_skips_am_commands_and_wires_cli_and_suite(self) -> None:
        log: list[str] = []

        def fake_runner(cmd: list[str], *, timeout: float) -> subprocess.CompletedProcess[str]:
            shell_cmd = cmd[-1]
            log.append(shell_cmd)
            if shell_cmd == "dumpsys battery":
                return _completed(cmd, stdout=_battery_text(level=60, temp_tenths=320))
            if shell_cmd == "cat /proc/meminfo":
                return _completed(cmd, stdout=_meminfo_text(6500000))
            return _completed(cmd)

        adb = bench_adb.AdbClient("SER", runner=fake_runner)
        cfg = bench_preflight.PreflightConfig(min_avail_mib=4000.0, skip_force_stop=True)
        result = bench_preflight.run_preflight(adb, cfg, sleep_fn=lambda _: None)

        self.assertEqual(result.stopped_packages, [])
        self.assertEqual(result.steps_executed, ["battery_guard", "thermal_wait", "mem_settle"])
        self.assertTrue(result.force_stop_skipped)
        self.assertTrue(result.to_dict()["force_stop_skipped"])
        for forbidden in ("pm list packages -3", "am kill-all"):
            self.assertNotIn(forbidden, log)
        self.assertFalse(any(entry.startswith("am force-stop") for entry in log))

        parser = bench_cli.build_arg_parser()
        parsed_default = parser.parse_args(["--serial", "SER", "--mode", "bench", "--model", "/data/local/tmp/aegon/m"])
        self.assertFalse(parsed_default.skip_force_stop)
        parsed_skip = parser.parse_args(
            ["--serial", "SER", "--mode", "bench", "--model", "/data/local/tmp/aegon/m", "--skip-force-stop"]
        )
        self.assertTrue(parsed_skip.skip_force_stop)

        with tempfile.TemporaryDirectory() as tmp:
            manifest = Path(tmp) / "suite.json"
            manifest.write_text(
                json.dumps(
                    {
                        "name": "skip-fs-suite",
                        "defaults": {"skip_force_stop": True},
                        "runs": [{"mode": "bench", "model": "/data/local/tmp/aegon/models/m.aegon"}],
                    }
                ),
                encoding="utf-8",
            )
            base_false = bench_modes.RunConfig(mode="bench", serial="SER", model="", skip_force_stop=False)
            _, suite_cfgs = bench_modes.load_suite_manifest(manifest, base_false)
            self.assertTrue(suite_cfgs[0].skip_force_stop)

            manifest_inherit = Path(tmp) / "suite_inherit.json"
            manifest_inherit.write_text(
                json.dumps(
                    {
                        "name": "inherit-fs-suite",
                        "runs": [{"mode": "bench", "model": "/data/local/tmp/aegon/models/m.aegon"}],
                    }
                ),
                encoding="utf-8",
            )
            base_true = bench_modes.RunConfig(mode="bench", serial="SER", model="", skip_force_stop=True)
            _, suite_cfgs_cli = bench_modes.load_suite_manifest(manifest_inherit, base_true)
            self.assertTrue(suite_cfgs_cli[0].skip_force_stop)


class _ScriptedPhoneRunner:
    def __init__(
        self,
        *,
        hex_rc: int = 0,
        hex_out: str = PARIS_ANSWER,
        hex_err: str | None = None,
        hex_logcat: str = "",
        hex_parity_rc: int = 0,
        hex_parity_out: str | None = None,
        hex_parity_err: str | None = None,
        hex_parity_logcat: str = "",
        auto_backend: str = "Vulkan",
        cpu_out: str = PARIS_ANSWER,
        vk_out: str = PARIS_ANSWER,
        draft_out: str = PARIS_ANSWER,
        mem_csv: str | None = None,
        bench_err_by_backend: dict[str, str] | None = None,
        bench_err_seq_by_backend: dict[str, list[str]] | None = None,
        bench_out: str | None = None,
        fail_on_substring: str | None = None,
        extra_logcat: str = "",
        cleanup_removed: bool = True,
        cleanup_raise: bool = False,
        stray_procs_after_cleanup: list[str] | None = None,
        model_size_bytes: int = 2147483648,
    ) -> None:
        self.commands: list[list[str]] = []
        self.files: dict[str, str] = {}
        self.remote_sha: dict[str, str] = {}
        self.hex_rc = hex_rc
        self.hex_out = hex_out
        self.hex_err = hex_err if hex_err is not None else _make_stats_stderr("Hexagon")
        self.hex_logcat = hex_logcat
        self.hex_parity_rc = hex_parity_rc
        self.hex_parity_out = hex_parity_out
        self.hex_parity_err = hex_parity_err
        self.hex_parity_logcat = hex_parity_logcat
        self.auto_backend = auto_backend
        self.cpu_out = cpu_out
        self.vk_out = vk_out
        self.draft_out = draft_out
        self.mem_csv = mem_csv or "\n".join(
            [
                bench_metrics.CSV_HEADER,
                "1,5800000,1200000,1150000,60000,1090000,0,0",
                "2,5500000,1300000,1280000,62000,1218000,0,0",
            ]
        )
        self.bench_err_by_backend = bench_err_by_backend or {}
        self.bench_err_seq_by_backend = {k: list(v) for k, v in (bench_err_seq_by_backend or {}).items()}
        self.bench_out = bench_out if bench_out is not None else QWEN4_OUT_SAMPLE
        self.fail_on_substring = fail_on_substring
        self.extra_logcat = extra_logcat
        self.cleanup_removed = cleanup_removed
        self.cleanup_raise = cleanup_raise
        self.stray_procs_after_cleanup = stray_procs_after_cleanup or []
        self.model_size_bytes = model_size_bytes
        self._last_logcat = ""
        self._run_dirs_removed: list[str] = []
        self._removed_once = False

    def __call__(self, cmd: list[str], *, timeout: float) -> subprocess.CompletedProcess[str]:
        self.commands.append(list(cmd))
        if len(cmd) >= 5 and cmd[3] == "push":
            local = Path(cmd[4])
            remote = cmd[5]
            if local.is_file():
                self.remote_sha[remote] = hashlib.sha256(local.read_bytes()).hexdigest()
            return _completed(cmd)
        shell_cmd = cmd[-1]
        if self.fail_on_substring and self.fail_on_substring in shell_cmd:
            raise RuntimeError(f"injected failure on {self.fail_on_substring}")
        if shell_cmd.startswith("rm -rf -- "):
            if self.cleanup_raise:
                raise RuntimeError("cleanup boom")
            self._run_dirs_removed.append(shell_cmd.split("rm -rf -- ", 1)[1].strip("'"))
            self._removed_once = True
            return _completed(cmd)
        if shell_cmd.startswith("test ! -e "):
            return _completed(cmd, rc=0 if self.cleanup_removed else 1)
        if shell_cmd == "ps -ef":
            lines = ["UID PID PPID C STIME TTY TIME CMD"]
            if self._removed_once:
                lines.extend(self.stray_procs_after_cleanup)
            return _completed(cmd, stdout="\n".join(lines) + "\n")
        if "sha256sum " in shell_cmd:
            target = shell_cmd.split("sha256sum ", 1)[1].split(";", 1)[0].strip().strip("'")
            if target in self.remote_sha:
                return _completed(cmd, stdout=f"{self.remote_sha[target]}  {target}\n")
            return _completed(cmd, stdout="__AEGON_REMOTE_MISSING__\n")
        if shell_cmd.startswith("stat -c %s "):
            return _completed(cmd, stdout=f"{self.model_size_bytes}\n")
        if shell_cmd == "dumpsys battery":
            return _completed(cmd, stdout=_battery_text(level=48, temp_tenths=335))
        if shell_cmd == "pm list packages -3":
            return _completed(cmd, stdout="")
        if shell_cmd == "cat /proc/meminfo":
            return _completed(cmd, stdout=_meminfo_text(6800000))
        if shell_cmd.startswith("date "):
            return _completed(cmd, stdout="12-29 20:00:00.000\n")
        if shell_cmd.startswith("logcat "):
            return _completed(cmd, stdout=self._last_logcat)
        if shell_cmd.startswith("for k in ro.product.model"):
            return _completed(
                cmd,
                stdout="ro.product.model=SM-S928U1\nro.soc.model=SM8650\nro.build.version.release=15\nro.build.version.sdk=35\n",
            )
        if shell_cmd.startswith("df -h "):
            return _completed(
                cmd, stdout="Filesystem Size Used Avail Use% Mounted on\n/dev/block 220G 150G 70G 68% /data\n"
            )
        if shell_cmd.startswith("cat "):
            target = shell_cmd.split("cat ", 1)[1].strip().strip("'")
            return _completed(cmd, stdout=self.files.get(target, ""))

        if " > " in shell_cmd and " 2> " in shell_cmd and "measure.sh" not in shell_cmd:
            out_path = shell_cmd.split(" > ", 1)[1].split(" ", 1)[0].strip("'")
            err_path = shell_cmd.split(" 2> ", 1)[1].split(" ", 1)[0].rstrip(")").strip("'")
            if "hexagon_arch_gate" in out_path:
                self.files[out_path] = self.hex_out
                self.files[err_path] = self.hex_err
                self._last_logcat = self.hex_logcat
                return _completed(cmd, rc=self.hex_rc)
            if "auto_backend_margin" in out_path:
                self.files[out_path] = self.vk_out
                self.files[err_path] = _make_stats_stderr(self.auto_backend)
                self._last_logcat = self.extra_logcat
                return _completed(cmd, rc=0)
            if "parity_cpu" in out_path:
                self.files[out_path] = self.cpu_out
                self.files[err_path] = _make_stats_stderr("Cpu")
                self._last_logcat = self.extra_logcat
                return _completed(cmd, rc=0)
            if "parity_vulkan" in out_path:
                self.files[out_path] = self.vk_out
                self.files[err_path] = _make_stats_stderr("Vulkan")
                self._last_logcat = self.extra_logcat
                return _completed(cmd, rc=0)
            if out_path.endswith("/parity_hexagon.out"):
                self.files[out_path] = self.hex_parity_out if self.hex_parity_out is not None else self.hex_out
                self.files[err_path] = (
                    self.hex_parity_err if self.hex_parity_err is not None else _make_stats_stderr("Hexagon")
                )
                self._last_logcat = self.hex_parity_logcat or self.extra_logcat
                return _completed(cmd, rc=self.hex_parity_rc)
            if "drafter_" in out_path:
                self.files[out_path] = self.draft_out
                self.files[err_path] = self.bench_err_by_backend.get(
                    "drafter_qualify",
                    _make_stats_stderr(
                        "Vulkan",
                        draft_load_ms=215.0,
                        mtp_rounds=5,
                        mtp_acc=4,
                        mtp_draft=8,
                        plain_steps=20,
                    ),
                )
                self._last_logcat = self.extra_logcat
                return _completed(cmd, rc=0)

        if "measure.sh" in shell_cmd and " -- " in shell_cmd:
            parts = shell_cmd.split("measure.sh", 1)[1].split(" -- ", 1)[0].split()
            out_path = parts[1].strip("'")
            err_path = parts[2].strip("'")
            csv_path = parts[3].strip("'")
            backend = "hexagon" if "--backend hexagon" in shell_cmd else "vulkan"
            self.files[out_path] = self.bench_out
            if self.bench_err_seq_by_backend.get(backend):
                err_val = self.bench_err_seq_by_backend[backend].pop(0)
            else:
                default_err = _make_stats_stderr(backend.capitalize())
                err_val = self.bench_err_by_backend.get(backend, default_err)
            self.files[err_path] = err_val
            self.files[csv_path] = self.mem_csv
            self._last_logcat = self.extra_logcat
            stdout = "\n".join(
                [
                    "EXIT_CODE=0",
                    "SAMPLES=2",
                    "START_TEMP_BATT=335 48",
                    "END_TEMP_BATT=345 48",
                    "SETTLED_MEM_AVAIL_KB=6800000",
                    "PRE_LAUNCH_MEM_AVAIL_KB=6790000",
                    "MIN_MEM_AVAIL_KB=5500000",
                    "POST_MEM_AVAIL_KB=6780000",
                    "DELTA_MEM_AVAIL_KB=1300000",
                ]
            )
            return _completed(cmd, rc=0, stdout=stdout)

        return _completed(cmd)


class TestQualifyAndBenchModes(unittest.TestCase):
    def test_qualify_clean_v68_reject_passes(self) -> None:
        runner = _ScriptedPhoneRunner(
            hex_rc=1,
            hex_out="",
            hex_err="aegon_model_load failed: Hexagon DSP v68 (0x8d68) is unsupported; requires Hexagon v75 or newer",
            hex_logcat="",
            auto_backend="Vulkan",
        )
        adb = bench_adb.AdbClient("SER", runner=runner)
        cfg = bench_modes.RunConfig(
            mode="qualify",
            serial="SER",
            model="/data/local/tmp/aegon/models/m.aegon",
            run_id="qual-v68",
        )
        with mock.patch("bench.preflight.time.sleep", return_value=None):
            res = bench_modes.run_qualify(adb, cfg)
        self.assertTrue(res["passed"])
        self.assertEqual(res["checks"]["hexagon_arch_gate"]["status"], "clean_arch_gate_reject")
        self.assertNotIn("greedy_cpu_hexagon_parity", res["checks"])
        self.assertTrue(res["checks"]["auto_backend_margin"]["passed"])
        self.assertTrue(res["checks"]["greedy_cpu_vulkan_parity"]["passed"])
        self.assertEqual(
            res["preflight"]["steps_executed"],
            ["battery_guard", "thermal_wait", "force_stop_apps", "mem_settle"],
        )
        self.assertIn("/data/local/tmp/aegon/qual-v68", runner._run_dirs_removed)
        auto_cmds = [c[-1] for c in runner.commands if "auto_backend_margin" in c[-1]]
        self.assertTrue(any("(unset AEGON_MEM_MARGIN_MB;" in cmd for cmd in auto_cmds))

    def test_qualify_requires_draft_model_and_rejects_bad_hex_backend(self) -> None:
        adb = bench_adb.AdbClient("SER", runner=_ScriptedPhoneRunner())
        bad_cfg = bench_modes.RunConfig(
            mode="qualify",
            serial="SER",
            model="/data/local/tmp/aegon/models/m.aegon",
            with_drafter=True,
        )
        with self.assertRaises(ValueError):
            bench_modes.run_qualify(adb, bad_cfg)

        spoof_runner = _ScriptedPhoneRunner(hex_rc=0, hex_err=_make_stats_stderr("Cpu"))
        adb_spoof = bench_adb.AdbClient("SER", runner=spoof_runner)
        cfg = bench_modes.RunConfig(mode="qualify", serial="SER", model="/data/local/tmp/aegon/models/m.aegon")
        with mock.patch("bench.preflight.time.sleep", return_value=None):
            res = bench_modes.run_qualify(adb_spoof, cfg)
        self.assertFalse(res["passed"])
        self.assertFalse(res["checks"]["hexagon_arch_gate"]["passed"])

    def test_qualify_v68_cdsp_crash_fails(self) -> None:
        runner = _ScriptedPhoneRunner(
            hex_rc=1,
            hex_out="",
            hex_err="requires Hexagon v75",
            hex_logcat="F DEBUG: fastrpc_shell_unsigned_3 pthread_mutex_lock(0x0)",
        )
        adb = bench_adb.AdbClient("SER", runner=runner)
        cfg = bench_modes.RunConfig(mode="qualify", serial="SER", model="/data/local/tmp/aegon/models/m.aegon")
        with mock.patch("bench.preflight.time.sleep", return_value=None):
            res = bench_modes.run_qualify(adb, cfg)
        self.assertFalse(res["passed"])
        self.assertFalse(res["checks"]["hexagon_arch_gate"]["passed"])

    def test_qualify_v75_ok_and_auto_cpu_fallback_and_parity_and_drafter(self) -> None:
        runner_ok = _ScriptedPhoneRunner(hex_rc=0, auto_backend="Hexagon")
        adb_ok = bench_adb.AdbClient("SER", runner=runner_ok)
        cfg_ok = bench_modes.RunConfig(
            mode="qualify",
            serial="SER",
            model="/data/local/tmp/aegon/models/m.aegon",
            with_drafter=True,
            draft_model="/data/local/tmp/aegon/models/drafters/d.aegon",
        )
        with mock.patch("bench.preflight.time.sleep", return_value=None):
            res_ok = bench_modes.run_qualify(adb_ok, cfg_ok)
        self.assertTrue(res_ok["passed"])
        self.assertEqual(res_ok["checks"]["hexagon_arch_gate"]["status"], "hexagon_ok")
        self.assertTrue(res_ok["checks"]["greedy_cpu_hexagon_parity"]["passed"])
        self.assertEqual(res_ok["checks"]["greedy_cpu_hexagon_parity"]["status"], "bit_identical")
        self.assertTrue(res_ok["checks"]["drafter_lossless_parity"]["passed"])

        runner_fail = _ScriptedPhoneRunner(
            auto_backend="Cpu",
            cpu_out="Paris is the capital.",
            vk_out="Paris is a city.",
            draft_out="Different output.",
        )
        adb_fail = bench_adb.AdbClient("SER", runner=runner_fail)
        with mock.patch("bench.preflight.time.sleep", return_value=None):
            res_fail = bench_modes.run_qualify(adb_fail, cfg_ok)
        self.assertFalse(res_fail["passed"])
        self.assertFalse(res_fail["checks"]["auto_backend_margin"]["passed"])
        self.assertFalse(res_fail["checks"]["greedy_cpu_vulkan_parity"]["passed"])
        self.assertEqual(res_fail["checks"]["greedy_cpu_vulkan_parity"]["mismatch_index"], 9)
        self.assertFalse(res_fail["checks"]["drafter_lossless_parity"]["passed"])

    def test_qualify_v68_arch_gate_regex_and_prestaged_skel_v68_sha(self) -> None:
        runner = _ScriptedPhoneRunner(
            hex_rc=1,
            hex_out="",
            hex_err="aegon_model_load failed: requires hexagon v68",
            hex_logcat="",
            auto_backend="Vulkan",
        )
        v68_sha = "c" * 64
        runner.remote_sha["/data/local/tmp/aegon/qual-v68-re/dsp/libaegon_dsp_skel_v68.so"] = v68_sha
        adb = bench_adb.AdbClient("SER", runner=runner)
        cfg = bench_modes.RunConfig(
            mode="qualify",
            serial="SER",
            model="/data/local/tmp/aegon/models/m.aegon",
            run_id="qual-v68-re",
        )
        with mock.patch("bench.preflight.time.sleep", return_value=None):
            res = bench_modes.run_qualify(adb, cfg)
        self.assertTrue(res["passed"])
        self.assertEqual(res["checks"]["hexagon_arch_gate"]["status"], "clean_arch_gate_reject")
        self.assertNotIn("greedy_cpu_hexagon_parity", res["checks"])
        self.assertEqual(res["artifacts"]["binary_sha256"]["libaegon_dsp_skel_v68.so"], v68_sha)

    def test_qualify_va_budget_reject_passes_and_skips_hexagon_parity(self) -> None:
        runner = _ScriptedPhoneRunner(
            hex_rc=1,
            hex_out="",
            hex_err="aegon_model_load failed: model exceeds 32-bit CDSP address window",
            hex_logcat="",
            auto_backend="Vulkan",
        )
        adb = bench_adb.AdbClient("SER", runner=runner)
        cfg = bench_modes.RunConfig(
            mode="qualify",
            serial="SER",
            model="/data/local/tmp/aegon/models/m.aegon",
            run_id="qual-va-reject",
        )
        with mock.patch("bench.preflight.time.sleep", return_value=None):
            res = bench_modes.run_qualify(adb, cfg)
        self.assertTrue(res["passed"])
        self.assertEqual(res["checks"]["hexagon_arch_gate"]["status"], "clean_va_budget_reject")
        self.assertNotIn("greedy_cpu_hexagon_parity", res["checks"])
        self.assertTrue(res["checks"]["auto_backend_margin"]["passed"])
        self.assertTrue(res["checks"]["greedy_cpu_vulkan_parity"]["passed"])

        crash_runner = _ScriptedPhoneRunner(
            hex_rc=1,
            hex_out="",
            hex_err="model exceeds 32-bit CDSP address window",
            hex_logcat="F libc: FORTIFY: pthread_mutex_lock called on a destroyed mutex",
        )
        adb_crash = bench_adb.AdbClient("SER", runner=crash_runner)
        with mock.patch("bench.preflight.time.sleep", return_value=None):
            res_crash = bench_modes.run_qualify(adb_crash, cfg)
        self.assertFalse(res_crash["passed"])
        self.assertFalse(res_crash["checks"]["hexagon_arch_gate"]["passed"])

    def test_qualify_hexagon_parity_coherent_diff_and_failures(self) -> None:
        cpu_txt = "The capital of France is Paris. The Seine River flows through Paris."
        hex_diff_txt = "The capital of France is Paris. The Seine river flows through Paris."
        runner_diff = _ScriptedPhoneRunner(
            hex_rc=0,
            auto_backend="Hexagon",
            cpu_out=cpu_txt,
            vk_out=cpu_txt,
            hex_parity_out=hex_diff_txt,
        )
        adb_diff = bench_adb.AdbClient("SER", runner=runner_diff)
        cfg = bench_modes.RunConfig(
            mode="qualify",
            serial="SER",
            model="/data/local/tmp/aegon/models/m.aegon",
            run_id="qual-hex-diff",
        )
        with mock.patch("bench.preflight.time.sleep", return_value=None):
            res_diff = bench_modes.run_qualify(adb_diff, cfg)
        self.assertTrue(res_diff["passed"])
        hex_chk = res_diff["checks"]["greedy_cpu_hexagon_parity"]
        self.assertTrue(hex_chk["passed"])
        self.assertEqual(hex_chk["status"], "coherent_fp_diff")
        self.assertEqual(hex_chk["mismatch_index"], cpu_txt.index("River"))
        self.assertIn("Seine River", hex_chk["cpu_snippet"])
        self.assertIn("Seine river", hex_chk["hexagon_snippet"])
        md = bench_report.format_markdown(res_diff)
        self.assertIn("`hexagon_ok`", md)
        self.assertIn("`greedy_cpu_hexagon_parity` | **PASS** | `coherent_fp_diff`", md)

        for label, bad_out in (
            ("truncated", "The capital"),
            ("unrelated", "Quantum chromodynamics describes the strong interaction between quarks and gluons."),
        ):
            runner_div = _ScriptedPhoneRunner(
                hex_rc=0,
                auto_backend="Hexagon",
                cpu_out=cpu_txt,
                vk_out=cpu_txt,
                hex_parity_out=bad_out,
            )
            adb_div = bench_adb.AdbClient("SER", runner=runner_div)
            with mock.patch("bench.preflight.time.sleep", return_value=None):
                res_div = bench_modes.run_qualify(adb_div, cfg)
            self.assertFalse(res_div["passed"], label)
            div_chk = res_div["checks"]["greedy_cpu_hexagon_parity"]
            self.assertFalse(div_chk["passed"], label)
            self.assertEqual(div_chk["status"], "diverged_or_incoherent", label)

        for label, kwargs in (
            ("rep_loop", {"hex_parity_out": "loop " * 40}),
            ("nonzero_exit", {"hex_parity_rc": 2}),
            ("logcat_fault", {"hex_parity_logcat": "E cdsprpcd: cdsp daemon will restart after 100ms..."}),
        ):
            runner_bad = _ScriptedPhoneRunner(hex_rc=0, auto_backend="Hexagon", **kwargs)
            adb_bad = bench_adb.AdbClient("SER", runner=runner_bad)
            with mock.patch("bench.preflight.time.sleep", return_value=None):
                res_bad = bench_modes.run_qualify(adb_bad, cfg)
            self.assertFalse(res_bad["passed"], label)
            bad_chk = res_bad["checks"]["greedy_cpu_hexagon_parity"]
            self.assertFalse(bad_chk["passed"], label)
            self.assertEqual(bad_chk["status"], "error_or_incoherent", label)

    def test_qualify_hexagon_drafter_reuses_parity_baseline(self) -> None:
        runner = _ScriptedPhoneRunner(
            hex_rc=0,
            auto_backend="Hexagon",
            bench_err_by_backend={
                "drafter_qualify": _make_stats_stderr(
                    "Hexagon",
                    draft_load_ms=215.0,
                    mtp_rounds=5,
                    mtp_acc=4,
                    mtp_draft=8,
                    plain_steps=20,
                ),
            },
        )
        adb = bench_adb.AdbClient("SER", runner=runner)
        cfg = bench_modes.RunConfig(
            mode="qualify",
            serial="SER",
            model="/data/local/tmp/aegon/models/m.aegon",
            with_drafter=True,
            drafter_backend="hexagon",
            draft_model="/data/local/tmp/aegon/models/drafters/d.aegon",
            run_id="qual-hex-draft",
        )
        with mock.patch("bench.preflight.time.sleep", return_value=None):
            res = bench_modes.run_qualify(adb, cfg)
        self.assertTrue(res["passed"])
        self.assertTrue(res["checks"]["greedy_cpu_hexagon_parity"]["passed"])
        self.assertTrue(res["checks"]["drafter_lossless_parity"]["passed"])
        parity_cmds = [c[-1] for c in runner.commands if "parity_hexagon.out" in c[-1] and " > " in c[-1]]
        baseline_cmds = [c[-1] for c in runner.commands if "parity_hexagon_baseline.out" in c[-1] and " > " in c[-1]]
        self.assertEqual(len(parity_cmds), 1)
        self.assertEqual(len(baseline_cmds), 0)

    def test_bench_mode_prewarm_tmpdir_and_separate_drafter_reporting(self) -> None:
        pw_line = (
            "Prewarm wait: 1000.0 ms (experts=100/100, t1=50, t2=50, 200.0 MiB, active_ms=900, 222.2 MiB/s, status=ok)"
        )
        runner = _ScriptedPhoneRunner(
            bench_err_by_backend={
                "hexagon": _make_stats_stderr("Hexagon", prefill_tok_s=500.0, decode_tok_s=35.0, prewarm_line=pw_line),
                "vulkan": _make_stats_stderr(
                    "Vulkan",
                    draft_load_ms=180.0,
                    prefill_tok_s=240.0,
                    decode_tok_s=45.0,
                    mtp_rounds=4,
                    mtp_acc=3,
                    mtp_draft=8,
                ),
            }
        )
        adb = bench_adb.AdbClient("SER", runner=runner)
        cfg = bench_modes.RunConfig(
            mode="bench",
            serial="SER",
            model="/data/local/tmp/aegon/models/test.aegon",
            model_name="TestModel",
            backends=("hexagon",),
            with_drafter=True,
            include_plain_baseline=True,
            drafter_backend="vulkan",
            draft_model="/data/local/tmp/aegon/models/drafters/d.aegon",
            moe_prewarm=True,
            run_id="bench-test-1",
        )
        with mock.patch("bench.preflight.time.sleep", return_value=None):
            report = bench_modes.run_bench(adb, cfg)

        self.assertTrue(report["passed"])
        self.assertEqual(report["model_size_bytes"], 2147483648)
        self.assertEqual(report["model_size_gib"], 2.0)
        self.assertEqual(report["model_size_decimal_gb"], 2.15)
        self.assertEqual([r["spec_mode"] for r in report["runs"]], ["plain", "drafter"])
        measure_cmds = [c[-1] for c in runner.commands if "measure.sh" in c[-1] and " -- " in c[-1]]
        self.assertEqual(len(measure_cmds), 2)
        for cmd in measure_cmds:
            self.assertIn("TMPDIR=/data/local/tmp/aegon/bench-test-1/tmp", cmd)
            self.assertIn("AEGON_MOE_PREWARM=1", cmd)
            self.assertIn("--prewarm-wait", cmd)
            self.assertNotIn("aegon_vk_cache_", cmd)

        self.assertIn("AEGON_SPECULATIVE=0", measure_cmds[0])
        self.assertNotIn("AEGON_SPECULATIVE=0", measure_cmds[1])
        self.assertEqual(report["runs"][0]["stats"]["prewarm"]["status"], "ok")

        site = bench_report.build_site_rows(report)
        self.assertEqual(len(site["models"]), 1)
        self.assertEqual(site["models"][0]["size"], "2.00")
        self.assertIn("hexagon", site["models"][0])
        self.assertNotIn("vulkan", site["models"][0])

        md = bench_report.format_markdown(report)
        self.assertIn("## Plain (`SPEC=0`) Benchmarks", md)
        self.assertIn("## Separate Drafter Runs (`--with-drafter`)", md)
        parsed_json = json.loads(bench_report.format_json(report))
        self.assertEqual(parsed_json["mode"], "bench")

    def test_bench_repeats_median_summary_and_site_rows_schema(self) -> None:
        runner = _ScriptedPhoneRunner(
            bench_err_seq_by_backend={
                "hexagon": [
                    _make_stats_stderr("Hexagon", prefill_tok_s=100.0, decode_tok_s=10.0),
                    _make_stats_stderr("Hexagon", prefill_tok_s=200.0, decode_tok_s=30.0),
                    _make_stats_stderr("Hexagon", prefill_tok_s=150.0, decode_tok_s=20.0),
                ]
            },
            model_size_bytes=int(1.5 * (1024**3)),
        )
        adb = bench_adb.AdbClient("SER", runner=runner)
        cfg = bench_modes.RunConfig(
            mode="bench",
            serial="SER",
            model="/data/local/tmp/aegon/models/test.aegon",
            model_name="MedianModel",
            backends=("hexagon",),
            repeats=3,
            run_id="median-run",
        )
        with mock.patch("bench.preflight.time.sleep", return_value=None):
            report = bench_modes.run_bench(adb, cfg)
        report["summary"] = bench_report.summarize_bench_runs(report["runs"])
        site = bench_report.build_site_rows(report)
        self.assertEqual(report["summary"]["plain:hexagon"]["valid_count"], 3)
        self.assertEqual(report["summary"]["plain:hexagon"]["prefill_tok_s"], 150.0)
        self.assertEqual(report["summary"]["plain:hexagon"]["decode_tok_s"], 20.0)
        model_row = site["models"][0]
        self.assertEqual(model_row["name"], "MedianModel")
        self.assertEqual(model_row["size"], "1.50")
        self.assertEqual(model_row["hexagon"]["reads"], "150.00")
        self.assertEqual(model_row["hexagon"]["writes"], "20.00")
        self.assertIn("memory", model_row["hexagon"])
        md = bench_report.format_markdown(report)
        self.assertIn("Median `hexagon`", md)

    def test_cleanup_failures_and_non_masking_finally(self) -> None:
        runner_dirty = _ScriptedPhoneRunner(cleanup_removed=False)
        adb_dirty = bench_adb.AdbClient("SER", runner=runner_dirty)
        cfg = bench_modes.RunConfig(
            mode="bench",
            serial="SER",
            model="/data/local/tmp/aegon/models/test.aegon",
            backends=("hexagon",),
            run_id="dirty-run",
        )
        with mock.patch("bench.preflight.time.sleep", return_value=None):
            res_dirty = bench_modes.run_bench(adb_dirty, cfg)
        self.assertFalse(res_dirty["passed"])

        runner_stray = _ScriptedPhoneRunner(
            stray_procs_after_cleanup=["shell 999 1 0 00:00 ? 00:00:00 /data/local/tmp/aegon/stray-run/bin/aegon-cli"]
        )
        adb_stray = bench_adb.AdbClient("SER", runner=runner_stray)
        cfg_stray = bench_modes.RunConfig(
            mode="bench",
            serial="SER",
            model="/data/local/tmp/aegon/models/test.aegon",
            backends=("hexagon",),
            run_id="stray-run",
        )
        with mock.patch("bench.preflight.time.sleep", return_value=None):
            res_stray = bench_modes.run_bench(adb_stray, cfg_stray)
        self.assertFalse(res_stray["passed"])

        runner_crash = _ScriptedPhoneRunner(fail_on_substring="measure.sh ", cleanup_raise=True)
        adb_crash = bench_adb.AdbClient("SER", runner=runner_crash)
        cfg_crash = bench_modes.RunConfig(
            mode="bench",
            serial="SER",
            model="/data/local/tmp/aegon/models/test.aegon",
            run_id="crash-run",
        )
        with mock.patch("bench.preflight.time.sleep", return_value=None), self.assertRaises(RuntimeError) as ctx:
            bench_modes.run_bench(adb_crash, cfg_crash)
        self.assertIn("measure.sh", str(ctx.exception))


class TestStagingAndRangeServer(unittest.TestCase):
    def test_range_request_server_token_and_allowlist(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            payload = b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
            (root / "sample.bin").write_bytes(payload)
            (root / "secret.bin").write_bytes(b"SECRET")
            with bench_staging.RangeRequestServer(
                root,
                host="127.0.0.1",
                port=0,
                allowed_files=frozenset({"sample.bin"}),
                url_token="tok123",
            ) as srv:
                base = srv.url_for("sample.bin", advertise_host="127.0.0.1")

                with urllib.request.urlopen(base) as resp:
                    self.assertEqual(resp.status, 200)
                    self.assertEqual(resp.read(), payload)

                head_req = urllib.request.Request(base, method="HEAD")
                with urllib.request.urlopen(head_req) as resp:
                    self.assertEqual(resp.status, 200)
                    self.assertEqual(resp.headers["Content-Length"], str(len(payload)))
                    self.assertEqual(resp.read(), b"")

                for rng, expected in (
                    ("bytes=0-9", payload[0:10]),
                    ("bytes=10-", payload[10:]),
                    ("bytes=-5", payload[-5:]),
                ):
                    req = urllib.request.Request(base, headers={"Range": rng})
                    with urllib.request.urlopen(req) as resp:
                        self.assertEqual(resp.status, 206)
                        self.assertEqual(resp.read(), expected)

                bad_range = urllib.request.Request(base, headers={"Range": "bytes=999-1000"})
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(bad_range)
                self.assertEqual(ctx.exception.code, 416)
                self.assertEqual(ctx.exception.headers["Content-Range"], f"bytes */{len(payload)}")

                for bad_url in (
                    f"http://127.0.0.1:{srv.port}/sample.bin",
                    f"http://127.0.0.1:{srv.port}/wrong/sample.bin",
                    f"http://127.0.0.1:{srv.port}/tok123/secret.bin",
                    f"http://127.0.0.1:{srv.port}/tok123/..%2f..%2fetc%2fpasswd",
                ):
                    with self.assertRaises(urllib.error.HTTPError) as err_ctx:
                        urllib.request.urlopen(bad_url)
                    self.assertEqual(err_ctx.exception.code, 404)

    def test_stage_file_lan_curl_probe_part_atomic_and_overwrite_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            model_file = Path(tmp) / "m.aegon"
            model_file.write_bytes(b"hello world")
            real_sha = hashlib.sha256(b"hello world").hexdigest()
            wrong_sha = "0" * 64
            remote = "/data/local/tmp/aegon/models/m.aegon"

            def no_curl_runner(cmd: list[str], *, timeout: float) -> subprocess.CompletedProcess[str]:
                s = cmd[-1]
                if "sha256sum" in s:
                    return _completed(cmd, stdout="__AEGON_REMOTE_MISSING__\n")
                if "command -v curl" in s:
                    return _completed(cmd, rc=127)
                return _completed(cmd)

            adb_no_curl = bench_adb.AdbClient("SER", runner=no_curl_runner)
            with self.assertRaises(bench_adb.AdbError) as curl_ctx:
                bench_staging.stage_file_lan(
                    adb_no_curl,
                    model_file,
                    remote,
                    bind_host="127.0.0.1",
                    advertise_host="127.0.0.1",
                )
            self.assertIn("curl", str(curl_ctx.exception))

            def exists_runner(cmd: list[str], *, timeout: float) -> subprocess.CompletedProcess[str]:
                return _completed(cmd, stdout=f"{wrong_sha}  {remote}\n")

            adb_exists = bench_adb.AdbClient("SER", runner=exists_runner)
            with self.assertRaises(bench_adb.UnsafePathError):
                bench_staging.stage_file_lan(
                    adb_exists,
                    model_file,
                    remote,
                    bind_host="127.0.0.1",
                    advertise_host="127.0.0.1",
                    overwrite_existing=False,
                )

            mismatch_cmds: list[str] = []
            call_count = {"sha": 0}

            def mismatch_runner(cmd: list[str], *, timeout: float) -> subprocess.CompletedProcess[str]:
                s = cmd[-1]
                mismatch_cmds.append(s)
                if "sha256sum" in s:
                    call_count["sha"] += 1
                    if call_count["sha"] == 1:
                        return _completed(cmd, stdout="__AEGON_REMOTE_MISSING__\n")
                    return _completed(cmd, stdout=f"{wrong_sha}  {remote}.aegon.part.{real_sha[:12]}\n")
                return _completed(cmd)

            adb = bench_adb.AdbClient("SER", runner=mismatch_runner)
            with self.assertRaises(bench_adb.Sha256MismatchError):
                bench_staging.stage_file_lan(
                    adb,
                    model_file,
                    remote,
                    bind_host="127.0.0.1",
                    advertise_host="127.0.0.1",
                )
            self.assertTrue(any(f"rm -f -- {remote}.aegon.part.{real_sha[:12]}" in c for c in mismatch_cmds))

            ok_cmds: list[str] = []
            ok_state = {"curled": False}

            def ok_runner(cmd: list[str], *, timeout: float) -> subprocess.CompletedProcess[str]:
                s = cmd[-1]
                ok_cmds.append(s)
                if s.startswith("curl "):
                    ok_state["curled"] = True
                    return _completed(cmd)
                if "sha256sum" in s:
                    if ok_state["curled"]:
                        return _completed(cmd, stdout=f"{real_sha}  {remote}.aegon.part.{real_sha[:12]}\n")
                    return _completed(cmd, stdout="__AEGON_REMOTE_MISSING__\n")
                return _completed(cmd)

            adb_ok = bench_adb.AdbClient("SER", runner=ok_runner)
            got = bench_staging.stage_file_lan(
                adb_ok,
                model_file,
                remote,
                bind_host="127.0.0.1",
                advertise_host="127.0.0.1",
                limit_rate="6M",
            )
            self.assertEqual(got, real_sha)
            self.assertTrue(any(f"mv -f -- {remote}.aegon.part.{real_sha[:12]} {remote}" in c for c in ok_cmds))

    def test_cli_validation_and_error_output(self) -> None:
        bad_arg_lists = [
            ["--mode", "bench", "--serial", "SER", "--model", "/m", "--max-ctx", "0"],
            ["--mode", "bench", "--serial", "SER", "--model", "/m", "--repeats", "0"],
            ["--mode", "bench", "--serial", "SER", "--model", "/m", "--backends", "../evil"],
            ["--mode", "bench", "--serial", "SER", "--model", "/m", "--backends", "hexagn"],
        ]
        for argv in bad_arg_lists:
            with self.assertRaises(SystemExit) as ctx:
                bench_cli.main(argv)
            self.assertEqual(ctx.exception.code, 2)

        with tempfile.TemporaryDirectory() as tmp:
            out_json = Path(tmp) / "res.json"
            out_md = Path(tmp) / "res.md"
            with mock.patch(
                "bench.cli.run_bench",
                side_effect=bench_preflight.PreflightError("low_battery", "battery too low"),
            ):
                rc = bench_cli.main(
                    [
                        "--mode",
                        "bench",
                        "--serial",
                        "SER",
                        "--model",
                        "/data/local/tmp/aegon/models/m.aegon",
                        "--out-json",
                        str(out_json),
                        "--out-md",
                        str(out_md),
                    ]
                )
            self.assertEqual(rc, 1)
            data = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertFalse(data["passed"])
            self.assertEqual(data["error_type"], "PreflightError")
            self.assertIn("ERROR", out_md.read_text(encoding="utf-8"))

    def test_stage_file_lan_resolves_symlink_and_blocks_sibling(self) -> None:
        with tempfile.TemporaryDirectory() as real_tmp, tempfile.TemporaryDirectory() as link_tmp:
            real_dir = Path(real_tmp)
            link_dir = Path(link_tmp)
            payload = b"0123456789ABCDEF" * 8
            target_file = real_dir / "target.aegon"
            target_file.write_bytes(payload)
            (real_dir / "sibling.aegon").write_bytes(b"NOPE")
            link_file = link_dir / "link.aegon"
            link_file.symlink_to(target_file)
            real_sha = hashlib.sha256(payload).hexdigest()
            remote = "/data/local/tmp/aegon/models/link.aegon"
            fetched: dict[str, bytes] = {}
            sibling_status: list[int] = []

            def loopback_runner(cmd: list[str], *, timeout: float) -> subprocess.CompletedProcess[str]:
                s = cmd[-1]
                if "sha256sum" in s:
                    if "full" in fetched:
                        self.assertEqual(hashlib.sha256(fetched["full"]).hexdigest(), real_sha)
                        return _completed(cmd, stdout=f"{real_sha}  {remote}.aegon.part.{real_sha[:12]}\n")
                    return _completed(cmd, stdout="__AEGON_REMOTE_MISSING__\n")
                if s.startswith("curl "):
                    url = shlex.split(s)[-1]
                    with urllib.request.urlopen(url) as resp:
                        self.assertEqual(resp.status, 200)
                        fetched["full"] = resp.read()
                    range_req = urllib.request.Request(url, headers={"Range": "bytes=0-15"})
                    with urllib.request.urlopen(range_req) as resp:
                        self.assertEqual(resp.status, 206)
                        fetched["range"] = resp.read()
                    sibling_url = f"{url.rsplit('/', 1)[0]}/sibling.aegon"
                    with self.assertRaises(urllib.error.HTTPError) as err_ctx:
                        urllib.request.urlopen(sibling_url)
                    sibling_status.append(err_ctx.exception.code)
                return _completed(cmd)

            adb = bench_adb.AdbClient("SER", runner=loopback_runner)
            got = bench_staging.stage_file_lan(
                adb,
                link_file,
                remote,
                bind_host="127.0.0.1",
                advertise_host="127.0.0.1",
            )
            self.assertEqual(got, real_sha)
            self.assertEqual(fetched["full"], payload)
            self.assertEqual(fetched["range"], payload[:16])
            self.assertEqual(sibling_status, [404])

            broken_link = link_dir / "broken.aegon"
            broken_link.symlink_to(real_dir / "does-not-exist.aegon")
            with self.assertRaises(FileNotFoundError):
                bench_staging.stage_file_lan(adb, broken_link, remote, bind_host="127.0.0.1")

    def test_draft_dir_stage_lan_push_and_validation(self) -> None:
        with tempfile.TemporaryDirectory() as real_tmp, tempfile.TemporaryDirectory() as link_tmp:
            real_draft = Path(real_tmp) / "draft_real"
            real_draft.mkdir()
            cfg_bytes = b'{"model_type":"dspark"}'
            st_bytes = b"SAFETENSORS_PAYLOAD"
            cfg_sha = hashlib.sha256(cfg_bytes).hexdigest()
            st_sha = hashlib.sha256(st_bytes).hexdigest()
            (real_draft / "config.json").write_bytes(cfg_bytes)
            real_st = Path(real_tmp) / "external_mtp.safetensors"
            real_st.write_bytes(st_bytes)
            (real_draft / "mtp.safetensors").symlink_to(real_st)

            draft_link = Path(link_tmp) / "draft_link"
            draft_link.symlink_to(real_draft)
            remote_dir = "/data/local/tmp/aegon/models/drafters/lfm3"

            downloaded: dict[str, bytes] = {}
            sha_by_remote: dict[str, str] = {}

            def lan_runner(cmd: list[str], *, timeout: float) -> subprocess.CompletedProcess[str]:
                s = cmd[-1]
                if "sha256sum" in s:
                    target = s.split("sha256sum ", 1)[1].split(";", 1)[0].strip().strip("'")
                    if target in sha_by_remote:
                        return _completed(cmd, stdout=f"{sha_by_remote[target]}  {target}\n")
                    return _completed(cmd, stdout="__AEGON_REMOTE_MISSING__\n")
                if s.startswith("curl "):
                    tokens = shlex.split(s)
                    part_path = tokens[tokens.index("-o") + 1]
                    url = tokens[-1]
                    with urllib.request.urlopen(url) as resp:
                        self.assertEqual(resp.status, 200)
                        body = resp.read()
                    dest_name = part_path.rsplit("/", 1)[-1].split(".aegon.part.", 1)[0]
                    downloaded[dest_name] = body
                    sha_by_remote[part_path] = hashlib.sha256(body).hexdigest()
                return _completed(cmd)

            adb_lan = bench_adb.AdbClient("SER", runner=lan_runner)
            got_lan = bench_staging.stage_draft_dir_lan(
                adb_lan,
                draft_link,
                remote_dir,
                bind_host="127.0.0.1",
                advertise_host="127.0.0.1",
            )
            self.assertEqual(got_lan, {"config.json": cfg_sha, "mtp.safetensors": st_sha})
            self.assertEqual(downloaded, {"config.json": cfg_bytes, "mtp.safetensors": st_bytes})

            pushed: dict[str, str] = {}

            def push_runner(cmd: list[str], *, timeout: float) -> subprocess.CompletedProcess[str]:
                if len(cmd) >= 5 and cmd[3] == "push":
                    pushed[cmd[5]] = hashlib.sha256(Path(cmd[4]).read_bytes()).hexdigest()
                    return _completed(cmd)
                s = cmd[-1]
                if "sha256sum" in s:
                    target = s.split("sha256sum ", 1)[1].split(";", 1)[0].strip().strip("'")
                    if target in pushed:
                        return _completed(cmd, stdout=f"{pushed[target]}  {target}\n")
                    return _completed(cmd, stdout="__AEGON_REMOTE_MISSING__\n")
                return _completed(cmd)

            adb_push = bench_adb.AdbClient("SER", runner=push_runner)
            got_push = bench_staging.push_draft_dir(adb_push, draft_link, remote_dir)
            self.assertEqual(got_push, {"config.json": cfg_sha, "mtp.safetensors": st_sha})
            self.assertIn(f"{remote_dir}/config.json", pushed)
            self.assertIn(f"{remote_dir}/mtp.safetensors", pushed)

            no_cfg = Path(real_tmp) / "no_cfg"
            no_cfg.mkdir()
            (no_cfg / "mtp.safetensors").write_bytes(st_bytes)
            with self.assertRaises(FileNotFoundError):
                bench_staging.collect_draft_dir_files(no_cfg)

            no_st = Path(real_tmp) / "no_st"
            no_st.mkdir()
            (no_st / "config.json").write_bytes(cfg_bytes)
            with self.assertRaises(FileNotFoundError):
                bench_staging.collect_draft_dir_files(no_st)

        bad_draft_cli = [
            ["--mode", "bench", "--serial", "SER", "--model", "/m", "--stage-draft-lan", "/tmp/d"],
            ["--mode", "bench", "--serial", "SER", "--model", "/m", "--push-draft", "/tmp/d"],
            [
                "--mode",
                "bench",
                "--serial",
                "SER",
                "--model",
                "/m",
                "--draft-model",
                "/data/local/tmp/aegon/models/drafters/d",
                "--stage-draft-lan",
                "/tmp/d1",
                "--push-draft",
                "/tmp/d2",
            ],
        ]
        for argv in bad_draft_cli:
            with self.assertRaises(SystemExit) as ctx:
                bench_cli.main(argv)
            self.assertEqual(ctx.exception.code, 2)

    def test_progress_lines_go_only_to_stderr_and_stdout_is_markdown(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dist = Path(tmp)
            (dist / "aegon-cli").write_bytes(b"cli")
            (dist / "libaegon.so").write_bytes(b"lib")
            (dist / "libaegon_dsp_skel.so").write_bytes(b"skel")
            (dist / "aegon-probe").write_bytes(b"probe")

            runner = _ScriptedPhoneRunner(model_size_bytes=979_953_792)
            out_buf = io.StringIO()
            err_buf = io.StringIO()
            with (
                mock.patch("bench.cli.AdbClient", return_value=bench_adb.AdbClient("SER", runner=runner)),
                mock.patch("bench.preflight.time.sleep", return_value=None),
                redirect_stdout(out_buf),
                redirect_stderr(err_buf),
            ):
                rc = bench_cli.main(
                    [
                        "--mode",
                        "bench",
                        "--serial",
                        "SER",
                        "--model",
                        "/data/local/tmp/aegon/models/lfm3.aegon",
                        "--model-name",
                        "LFM3-1.7B",
                        "--dist-dir",
                        str(dist),
                        "--backends",
                        "vulkan",
                        "--run-id",
                        "progress-test",
                    ]
                )
            self.assertEqual(rc, 0)
            stdout_text = out_buf.getvalue()
            stderr_text = err_buf.getvalue()
            for tag in ("[stage]", "[preflight]", "[run]", "[cleanup]"):
                self.assertIn(tag, stderr_text)
                self.assertNotIn(tag, stdout_text)
            self.assertTrue(stdout_text.startswith("# Phone Bench Report:"))

    def test_model_size_gib_vs_decimal_gb_and_cli_validation(self) -> None:
        runner = _ScriptedPhoneRunner(model_size_bytes=979_953_792)
        adb = bench_adb.AdbClient("SER", runner=runner)
        cfg = bench_modes.RunConfig(
            mode="bench",
            serial="SER",
            model="/data/local/tmp/aegon/models/lfm3.aegon",
            model_name="LFM3-1.7B",
            backends=("vulkan",),
            run_id="size-unit-test",
        )
        with mock.patch("bench.preflight.time.sleep", return_value=None):
            report = bench_modes.run_bench(adb, cfg)

        self.assertEqual(report["model_size_bytes"], 979_953_792)
        self.assertEqual(report["model_size_gib"], 0.91)
        self.assertEqual(report["model_size_decimal_gb"], 0.98)
        self.assertEqual(report["artifacts"]["model_size_bytes"], 979_953_792)
        self.assertEqual(report["artifacts"]["model_size_gib"], 0.91)
        self.assertEqual(report["artifacts"]["model_size_decimal_gb"], 0.98)
        md = bench_report.format_markdown(report)
        self.assertIn("- **Model size:** 0.91 GiB (0.98 GB decimal)", md)
        site = bench_report.build_site_rows(report)
        self.assertEqual(site["models"][0]["size"], "0.91")

        legacy_site = bench_report.build_site_rows(
            {"model_name": "Legacy", "model_size_gb": 1.25, "runs": report["runs"]}
        )
        self.assertNotIn("size", legacy_site["models"][0])

        with self.assertRaises(SystemExit) as ctx:
            bench_cli.main(
                [
                    "--mode",
                    "bench",
                    "--serial",
                    "SER",
                    "--model",
                    "/m",
                    "--model-size-gib",
                    "1.0",
                    "--model-size-gb",
                    "1.0",
                ]
            )
        self.assertEqual(ctx.exception.code, 2)

    def test_aegon_probe_parse_optional_staging_and_snapshot_header(self) -> None:
        parsed = bench_adb.parse_aegon_probe_output(FLIP4_PROBE_SAMPLE)
        self.assertEqual(
            parsed,
            {
                "gpu_name": "Adreno (TM) 730",
                "vulkan_api_version": "1.1.128",
                "vulkan_fp16": True,
                "vulkan_dp4a": False,
                "hexagon_arch_hex": "0x1008c69",
                "hexagon_arch_ver": "0x1008c69 (v69)",
            },
        )
        fallback_parsed = bench_adb.parse_aegon_probe_output(
            "  ARCH_VER = 0x1008c75\n  Extensions: int_dot_prod=true\n"
        )
        self.assertEqual(fallback_parsed["vulkan_dp4a"], True)
        self.assertEqual(fallback_parsed["hexagon_arch_ver"], "0x1008c75")

        with tempfile.TemporaryDirectory() as tmp:
            dist = Path(tmp)
            (dist / "aegon-cli").write_bytes(b"cli")
            (dist / "libaegon.so").write_bytes(b"lib")
            (dist / "libaegon_dsp_skel.so").write_bytes(b"skel")

            adb_no_probe = bench_adb.AdbClient("SER", runner=_ScriptedPhoneRunner())
            staged_no_probe = bench_staging.stage_binaries(adb_no_probe, dist, "/data/local/tmp/aegon/r1")
            self.assertIsNone(staged_no_probe.aegon_probe)
            self.assertNotIn("aegon-probe", staged_no_probe.sha256)

            (dist / "aegon-probe").write_bytes(b"probe")
            adb_with_probe = bench_adb.AdbClient("SER", runner=_ScriptedPhoneRunner())
            staged_with_probe = bench_staging.stage_binaries(adb_with_probe, dist, "/data/local/tmp/aegon/r2")
            self.assertEqual(staged_with_probe.aegon_probe, "/data/local/tmp/aegon/r2/bin/aegon-probe")
            self.assertIn("aegon-probe", staged_with_probe.sha256)
            self.assertIsNone(staged_with_probe.dsp_skel_v68)
            self.assertNotIn("libaegon_dsp_skel_v68.so", staged_with_probe.sha256)

            v68_skel = dist / "dsp" / "libaegon_dsp_skel_v68.so"
            v68_skel.parent.mkdir(parents=True, exist_ok=True)
            v68_skel.write_bytes(b"skel-v68")
            adb_with_v68 = bench_adb.AdbClient("SER", runner=_ScriptedPhoneRunner())
            staged_with_v68 = bench_staging.stage_binaries(adb_with_v68, dist, "/data/local/tmp/aegon/r3")
            self.assertEqual(
                staged_with_v68.dsp_skel_v68,
                "/data/local/tmp/aegon/r3/dsp/libaegon_dsp_skel_v68.so",
            )
            self.assertIn("libaegon_dsp_skel.so", staged_with_v68.sha256)
            self.assertEqual(
                staged_with_v68.sha256["libaegon_dsp_skel_v68.so"],
                hashlib.sha256(b"skel-v68").hexdigest(),
            )

        probe_cmds: list[str] = []

        def probe_runner(cmd: list[str], *, timeout: float) -> subprocess.CompletedProcess[str]:
            s = cmd[-1]
            if "aegon-probe" in s:
                probe_cmds.append(s)
                return _completed(cmd, rc=1, stdout=FLIP4_PROBE_SAMPLE)
            if s.startswith("for k in ro.product.model"):
                return _completed(cmd, stdout="ro.product.model=SM-F721U1\nro.soc.model=SM8475\n")
            if s == "cat /proc/meminfo":
                return _completed(cmd, stdout=_meminfo_text(5000000))
            if s == "dumpsys battery":
                return _completed(cmd, stdout=_battery_text(level=45, temp_tenths=290))
            if s.startswith("df -h "):
                return _completed(cmd, stdout="/dev/block 100G 4G 96G 4% /data\n")
            return _completed(cmd)

        adb_probe = bench_adb.AdbClient("SER", runner=probe_runner)
        snap = adb_probe.device_snapshot(
            probe_bin="/data/local/tmp/aegon/r2/bin/aegon-probe",
            dsp_dir="/data/local/tmp/aegon/r2/dsp",
            bin_dir="/data/local/tmp/aegon/r2/bin",
            tmp_dir="/data/local/tmp/aegon/r2/tmp",
        )
        self.assertEqual(len(probe_cmds), 1)
        self.assertIn("TMPDIR=/data/local/tmp/aegon/r2/tmp", probe_cmds[0])
        self.assertIn("LD_LIBRARY_PATH=/data/local/tmp/aegon/r2/bin", probe_cmds[0])
        self.assertEqual(snap["vulkan_api_version"], "1.1.128")
        self.assertEqual(snap["vulkan_dp4a"], False)
        self.assertEqual(snap["vulkan_fp16"], True)
        self.assertEqual(snap["hexagon_arch_ver"], "0x1008c69 (v69)")
        md = bench_report.format_markdown(
            {
                "mode": "qualify",
                "model_name": "LFM3-1.7B",
                "model_path": "/m.aegon",
                "passed": True,
                "device": snap,
                "checks": {},
            }
        )
        self.assertIn(
            "- **Probe:** GPU `Adreno (TM) 730`, Vulkan `1.1.128` (`fp16=True`, `dp4a=False`), Hexagon `0x1008c69 (v69)`",
            md,
        )


class TestSuiteMemMarginAndStderrLog(unittest.TestCase):
    def test_mem_margin_mb_propagates_in_bench_and_qualify_and_validates(self) -> None:
        bench_runner = _ScriptedPhoneRunner(
            bench_err_by_backend={
                "vulkan": _make_stats_stderr("Vulkan", draft_load_ms=150.0, mtp_rounds=2, mtp_acc=1, mtp_draft=4),
            }
        )
        adb_bench = bench_adb.AdbClient("SER", runner=bench_runner)
        bench_cfg = bench_modes.RunConfig(
            mode="bench",
            serial="SER",
            model="/data/local/tmp/aegon/models/m.aegon",
            backends=("hexagon",),
            with_drafter=True,
            include_plain_baseline=True,
            drafter_backend="vulkan",
            draft_model="/data/local/tmp/aegon/models/drafters/d.aegon",
            mem_margin_mb=256,
            run_id="margin-bench",
        )
        with mock.patch("bench.preflight.time.sleep", return_value=None):
            bench_res = bench_modes.run_bench(adb_bench, bench_cfg)
        self.assertTrue(bench_res["passed"])
        self.assertEqual(bench_res["mem_margin_mb"], 256)
        measure_cmds = [c[-1] for c in bench_runner.commands if "measure.sh" in c[-1] and " -- " in c[-1]]
        self.assertEqual(len(measure_cmds), 2)
        for cmd in measure_cmds:
            self.assertIn("AEGON_MEM_MARGIN_MB=256", cmd)

        qual_runner = _ScriptedPhoneRunner(hex_rc=0, auto_backend="Hexagon")
        adb_qual = bench_adb.AdbClient("SER", runner=qual_runner)
        qual_cfg = bench_modes.RunConfig(
            mode="qualify",
            serial="SER",
            model="/data/local/tmp/aegon/models/m.aegon",
            with_drafter=True,
            draft_model="/data/local/tmp/aegon/models/drafters/d.aegon",
            mem_margin_mb=256,
            run_id="margin-qual",
        )
        with mock.patch("bench.preflight.time.sleep", return_value=None):
            qual_res = bench_modes.run_qualify(adb_qual, qual_cfg)
        self.assertTrue(qual_res["passed"])
        self.assertEqual(qual_res["mem_margin_mb"], 256)
        for label in (
            "hexagon_arch_gate",
            "auto_backend_margin",
            "parity_cpu",
            "parity_vulkan",
            "drafter_vulkan",
        ):
            cmds = [c[-1] for c in qual_runner.commands if f"{label}.out" in c[-1] and " > " in c[-1]]
            self.assertEqual(len(cmds), 1, f"expected 1 command for {label}")
            self.assertIn("AEGON_MEM_MARGIN_MB=256", cmds[0])
            self.assertNotIn("unset AEGON_MEM_MARGIN_MB", cmds[0])

        default_runner = _ScriptedPhoneRunner(hex_rc=0, auto_backend="Hexagon")
        adb_default = bench_adb.AdbClient("SER", runner=default_runner)
        default_cfg = bench_modes.RunConfig(
            mode="qualify",
            serial="SER",
            model="/data/local/tmp/aegon/models/m.aegon",
            extra_env={"AEGON_MEM_MARGIN_MB": "512"},
            run_id="margin-default",
        )
        with mock.patch("bench.preflight.time.sleep", return_value=None):
            default_res = bench_modes.run_qualify(adb_default, default_cfg)
        self.assertIsNone(default_res["mem_margin_mb"])
        auto_cmds = [c[-1] for c in default_runner.commands if "auto_backend_margin.out" in c[-1] and " > " in c[-1]]
        self.assertEqual(len(auto_cmds), 1)
        self.assertIn("(unset AEGON_MEM_MARGIN_MB;", auto_cmds[0])
        self.assertNotIn("AEGON_MEM_MARGIN_MB=512", auto_cmds[0])

        with self.assertRaises(SystemExit) as ctx:
            bench_cli.main(["--mode", "bench", "--serial", "SER", "--model", "/m", "--mem-margin-mb", "-1"])
        self.assertEqual(ctx.exception.code, 2)

        with self.assertRaises(ValueError):
            bench_modes.run_bench(
                adb_bench,
                bench_modes.RunConfig(
                    mode="bench",
                    serial="SER",
                    model="/data/local/tmp/aegon/models/m.aegon",
                    mem_margin_mb=-5,
                ),
            )

    def test_stderr_log_tees_progress_and_error_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dist = root / "dist"
            dist.mkdir()
            (dist / "aegon-cli").write_bytes(b"cli")
            (dist / "libaegon.so").write_bytes(b"lib")
            (dist / "libaegon_dsp_skel.so").write_bytes(b"skel")
            stderr_log = root / "logs" / "run.stderr.log"

            runner = _ScriptedPhoneRunner(model_size_bytes=979_953_792)
            out_buf = io.StringIO()
            err_buf = io.StringIO()
            with (
                mock.patch("bench.cli.AdbClient", return_value=bench_adb.AdbClient("SER", runner=runner)),
                mock.patch("bench.preflight.time.sleep", return_value=None),
                redirect_stdout(out_buf),
                redirect_stderr(err_buf),
            ):
                rc = bench_cli.main(
                    [
                        "--mode",
                        "bench",
                        "--serial",
                        "SER",
                        "--model",
                        "/data/local/tmp/aegon/models/lfm3.aegon",
                        "--model-name",
                        "LFM3-1.7B",
                        "--dist-dir",
                        str(dist),
                        "--backends",
                        "vulkan",
                        "--run-id",
                        "tee-ok",
                        "--stderr-log",
                        str(stderr_log),
                    ]
                )
            self.assertEqual(rc, 0)
            stdout_text = out_buf.getvalue()
            stderr_text = err_buf.getvalue()
            log_text = stderr_log.read_text(encoding="utf-8")
            self.assertEqual(log_text, stderr_text)
            for tag in ("[stage]", "[preflight]", "[run]", "[cleanup]"):
                self.assertIn(tag, log_text)
                self.assertNotIn(tag, stdout_text)
            self.assertTrue(stdout_text.startswith("# Phone Bench Report:"))

            err_log_path = root / "logs" / "err.stderr.log"
            err_out_buf = io.StringIO()
            err_err_buf = io.StringIO()
            with (
                mock.patch(
                    "bench.cli.run_bench",
                    side_effect=bench_preflight.PreflightError("low_battery", "battery at 9%"),
                ),
                redirect_stdout(err_out_buf),
                redirect_stderr(err_err_buf),
            ):
                rc_err = bench_cli.main(
                    [
                        "--mode",
                        "bench",
                        "--serial",
                        "SER",
                        "--model",
                        "/data/local/tmp/aegon/models/m.aegon",
                        "--stderr-log",
                        str(err_log_path),
                    ]
                )
            self.assertEqual(rc_err, 1)
            self.assertIn("error: PreflightError: battery at 9%", err_log_path.read_text(encoding="utf-8"))
            self.assertEqual(err_log_path.read_text(encoding="utf-8"), err_err_buf.getvalue())
            self.assertEqual(err_out_buf.getvalue(), "")

    def test_suite_manifest_end_to_end_and_site_rows_merge(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dist = root / "dist"
            dist.mkdir()
            (dist / "aegon-cli").write_bytes(b"cli")
            (dist / "libaegon.so").write_bytes(b"lib")
            (dist / "libaegon_dsp_skel.so").write_bytes(b"skel")
            prompt_file = root / "prompt.txt"
            prompt_file.write_text("Hello world", encoding="utf-8")

            manifest_path = root / "suite.json"
            manifest = {
                "name": "nightly-s24",
                "defaults": {
                    "dist_dir": "dist",
                    "prompt_file": "prompt.txt",
                    "max_tokens": 64,
                },
                "runs": [
                    {
                        "model": "/data/local/tmp/aegon/models/alpha.aegon",
                        "model_name": "Alpha",
                        "modes": ["qualify", "bench"],
                        "backends": ["hexagon"],
                        "mem_margin_mb": 128,
                    },
                    {
                        "model": "/data/local/tmp/aegon/models/alpha.aegon",
                        "model_name": "Alpha",
                        "mode": "bench",
                        "backends": "vulkan",
                    },
                    {
                        "model": "/data/local/tmp/aegon/models/beta.aegon",
                        "model_name": "Beta",
                        "mode": "bench",
                        "backends": ["vulkan"],
                    },
                ],
            }
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

            out_json = root / "out" / "suite.json"
            out_md = root / "out" / "suite.md"
            stderr_log = root / "out" / "suite.stderr.log"
            runner = _ScriptedPhoneRunner(hex_rc=0, auto_backend="Hexagon")
            out_buf = io.StringIO()
            err_buf = io.StringIO()
            with (
                mock.patch("bench.cli.AdbClient", return_value=bench_adb.AdbClient("SER", runner=runner)),
                mock.patch("bench.preflight.time.sleep", return_value=None),
                redirect_stdout(out_buf),
                redirect_stderr(err_buf),
            ):
                rc = bench_cli.main(
                    [
                        "--serial",
                        "SER",
                        "--suite",
                        str(manifest_path),
                        "--out-json",
                        str(out_json),
                        "--out-md",
                        str(out_md),
                        "--stderr-log",
                        str(stderr_log),
                    ]
                )
            self.assertEqual(rc, 0)
            report = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(report["mode"], "suite")
            self.assertEqual(report["suite_name"], "nightly-s24")
            self.assertTrue(report["passed"])
            self.assertEqual(report["total"], 4)
            self.assertEqual(report["passed_count"], 4)
            self.assertEqual(report["failed_count"], 0)
            self.assertEqual(report["aborted_remaining"], 0)
            self.assertEqual([r["mode"] for r in report["results"]], ["qualify", "bench", "bench", "bench"])
            self.assertEqual(report["results"][0]["mem_margin_mb"], 128)
            self.assertEqual(report["results"][1]["mem_margin_mb"], 128)
            self.assertIsNone(report["results"][2]["mem_margin_mb"])
            self.assertEqual(report["device"]["model"], "SM-S928U1")

            site_models = report["site_rows"]["models"]
            self.assertEqual([m["name"] for m in site_models], ["Alpha", "Beta"])
            self.assertIn("hexagon", site_models[0])
            self.assertIn("vulkan", site_models[0])
            self.assertIn("vulkan", site_models[1])

            md_text = out_md.read_text(encoding="utf-8")
            self.assertEqual(md_text, out_buf.getvalue())
            self.assertIn("# Phone Suite Report: nightly-s24", md_text)
            self.assertIn("**PASS** (4/4 passed)", md_text)
            self.assertIn("## 1. Alpha (qualify)", md_text)
            self.assertIn("## 2. Alpha (bench)", md_text)
            self.assertIn("### Plain (`SPEC=0`) Benchmarks", md_text)

            log_text = stderr_log.read_text(encoding="utf-8")
            self.assertEqual(log_text, err_buf.getvalue())
            self.assertIn("[suite] (1/4) start mode=qualify model=Alpha", log_text)
            self.assertIn("[suite] (4/4) done mode=bench model=Beta result=PASS", log_text)
            self.assertNotIn("[suite]", out_buf.getvalue())

            base_cfg = bench_modes.RunConfig(mode="bench", serial="SER", model="")
            _, parsed_cfgs = bench_modes.load_suite_manifest(manifest_path, base_cfg)
            self.assertEqual(parsed_cfgs[0].dist_dir, root / "dist")
            self.assertEqual(parsed_cfgs[0].prompt_file, root / "prompt.txt")
            abs_manifest = root / "abs.json"
            abs_manifest.write_text(
                json.dumps(
                    {
                        "models": [
                            {
                                "model": "/data/local/tmp/aegon/models/x.aegon",
                                "dist_dir": "/opt/aegon-dist",
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            name, abs_cfgs = bench_modes.load_suite_manifest(abs_manifest, base_cfg, default_mode="qualify")
            self.assertEqual(name, "abs")
            self.assertEqual(abs_cfgs[0].mode, "qualify")
            self.assertEqual(abs_cfgs[0].dist_dir, Path("/opt/aegon-dist"))

    def test_suite_failure_policies_continue_fail_fast_and_low_battery(self) -> None:
        adb = bench_adb.AdbClient("SER", runner=_ScriptedPhoneRunner())
        configs = [
            bench_modes.RunConfig(mode="bench", serial="SER", model="/m/a.aegon", model_name="A"),
            bench_modes.RunConfig(mode="bench", serial="SER", model="/m/b.aegon", model_name="B"),
            bench_modes.RunConfig(mode="bench", serial="SER", model="/m/c.aegon", model_name="C"),
        ]
        ok_bench = {
            "mode": "bench",
            "model_name": "ok",
            "model_path": "/m/ok.aegon",
            "passed": True,
            "device": {"model": "SM-S928U1"},
            "runs": [],
        }

        with mock.patch(
            "bench.modes.run_bench",
            side_effect=[
                bench_preflight.PreflightError("low_settled_ram", "only 2 GiB"),
                bench_adb.AdbError("adb dropped"),
                {**ok_bench, "model_name": "C"},
            ],
        ):
            res_cont = bench_modes.run_suite(adb, "s", Path("s.json"), configs, fail_fast=False)
        self.assertFalse(res_cont["passed"])
        self.assertEqual(res_cont["total"], 3)
        self.assertEqual(res_cont["passed_count"], 1)
        self.assertEqual(res_cont["failed_count"], 2)
        self.assertEqual(res_cont["aborted_remaining"], 0)
        self.assertEqual(res_cont["results"][0]["error_type"], "PreflightError")
        self.assertEqual(res_cont["results"][1]["error_type"], "AdbError")
        md_cont = bench_report.format_markdown(res_cont)
        self.assertIn("PreflightError: only 2 GiB", md_cont)
        self.assertIn("AdbError: adb dropped", md_cont)

        with mock.patch(
            "bench.modes.run_bench",
            side_effect=[
                bench_preflight.PreflightError("low_settled_ram", "only 2 GiB"),
                {**ok_bench, "model_name": "B"},
            ],
        ):
            res_ff = bench_modes.run_suite(adb, "s", Path("s.json"), configs, fail_fast=True)
        self.assertFalse(res_ff["passed"])
        self.assertEqual(res_ff["total"], 1)
        self.assertEqual(res_ff["aborted_remaining"], 2)

        with mock.patch(
            "bench.modes.run_bench",
            side_effect=[
                bench_preflight.PreflightError("low_battery", "battery at 10%"),
                {**ok_bench, "model_name": "B"},
            ],
        ):
            res_batt = bench_modes.run_suite(adb, "s", Path("s.json"), configs, fail_fast=False)
        self.assertFalse(res_batt["passed"])
        self.assertEqual(res_batt["total"], 1)
        self.assertEqual(res_batt["aborted_remaining"], 2)
        self.assertEqual(res_batt["results"][0]["error_type"], "PreflightError")
        self.assertEqual(res_batt["results"][0]["error"], "battery at 10%")
        self.assertIn("Aborted remaining:** 2", bench_report.format_markdown(res_batt))

        with mock.patch(
            "bench.modes.run_bench",
            side_effect=[
                {**ok_bench, "model_name": "A", "passed": False},
                {**ok_bench, "model_name": "B"},
            ],
        ):
            res_ff_status = bench_modes.run_suite(adb, "s", Path("s.json"), configs, fail_fast=True)
        self.assertEqual(res_ff_status["total"], 1)
        self.assertEqual(res_ff_status["aborted_remaining"], 2)

    def test_suite_manifest_and_cli_validation_errors(self) -> None:
        base_cfg = bench_modes.RunConfig(mode="bench", serial="SER", model="")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            invalid_manifests = [
                ("bad_root", ["not", "an", "object"]),
                ("empty_runs", {"runs": []}),
                ("unknown_default", {"defaults": {"bogus_key": 1}, "runs": [{"mode": "bench", "model": "/m"}]}),
                ("unknown_entry", {"runs": [{"mode": "bench", "model": "/m", "typo_flag": True}]}),
                ("both_mode_modes", {"runs": [{"mode": "bench", "modes": ["qualify"], "model": "/m"}]}),
                ("missing_mode", {"runs": [{"model": "/m"}]}),
                ("missing_model", {"runs": [{"mode": "bench"}]}),
                ("bad_backend", {"runs": [{"mode": "bench", "model": "/m", "backends": ["npu"]}]}),
                ("neg_margin", {"runs": [{"mode": "bench", "model": "/m", "mem_margin_mb": -1}]}),
                ("drafter_no_model", {"runs": [{"mode": "bench", "model": "/m", "with_drafter": True}]}),
            ]
            for label, payload in invalid_manifests:
                path = root / f"{label}.json"
                path.write_text(json.dumps(payload), encoding="utf-8")
                with self.assertRaises(ValueError, msg=label):
                    bench_modes.load_suite_manifest(path, base_cfg)

        bad_cli_lists = [
            ["--serial", "SER", "--suite", "s.json", "--model", "/m"],
            ["--serial", "SER", "--suite", "s.json", "--run-id", "rid"],
            ["--serial", "SER", "--suite", "s.json", "--model-name", "Foo"],
            ["--serial", "SER", "--model", "/m"],
            ["--serial", "SER", "--mode", "bench"],
            ["--serial", "SER", "--mode", "bench", "--model", "/m", "--fail-fast"],
            ["--serial", "SER", "--mode", "bench", "--model", "/m", "--include-plain-baseline"],
            ["--serial", "SER", "--mode", "bench", "--model", "/m", "--stage-lan", "/a", "--push-model", "/b"],
        ]
        for argv in bad_cli_lists:
            with self.assertRaises(SystemExit) as ctx:
                bench_cli.main(argv)
            self.assertEqual(ctx.exception.code, 2)


class TestPrePrCleanup(unittest.TestCase):
    def test_cli_stderr_tail_and_markdown_diagnostics(self) -> None:
        runner = _ScriptedPhoneRunner()
        orig_call = runner.__call__

        def fail_bench(cmd: list[str], *, timeout: float) -> subprocess.CompletedProcess[str]:
            shell_cmd = cmd[-1]
            if "measure.sh" in shell_cmd and " -- " in shell_cmd:
                parts = shell_cmd.split("measure.sh", 1)[1].split(" -- ", 1)[0].split()
                out_path = parts[1].strip("'")
                err_path = parts[2].strip("'")
                csv_path = parts[3].strip("'")
                runner.files[out_path] = ""
                runner.files[err_path] = "mem_guard: insufficient memory\nrefusing to load model\n"
                runner.files[csv_path] = runner.mem_csv
                stdout = "\n".join(
                    [
                        "EXIT_CODE=2",
                        "SAMPLES=2",
                        "START_TEMP_BATT=335 48",
                        "END_TEMP_BATT=340 48",
                        "PRE_LAUNCH_MEM_AVAIL_KB=6790000",
                        "POST_MEM_AVAIL_KB=6780000",
                    ]
                )
                return _completed(cmd, rc=2, stdout=stdout)
            return orig_call(cmd, timeout=timeout)

        adb = bench_adb.AdbClient("SER", runner=fail_bench)
        cfg = bench_modes.RunConfig(
            mode="bench",
            serial="SER",
            model="/data/local/tmp/aegon/models/m.aegon",
            backends=("vulkan",),
            run_id="diag-run",
        )
        with mock.patch("bench.preflight.time.sleep", return_value=None):
            res = bench_modes.run_bench(adb, cfg)
        self.assertFalse(res["passed"])
        run_entry = res["runs"][0]
        self.assertEqual(run_entry["exit_code"], 2)
        self.assertIn("mem_guard: insufficient memory", run_entry["cli_stderr_tail"])
        md = bench_report.format_markdown(res)
        self.assertIn("- **Diagnostics `plain_vulkan_r1`:** exit=2", md)
        self.assertIn("mem_guard: insufficient memory refusing to load model", md)

    def test_timeout_expired_caught_as_adb_error_in_cli_and_suite(self) -> None:
        def timeout_runner(cmd: list[str], *, timeout: float) -> subprocess.CompletedProcess[str]:
            raise subprocess.TimeoutExpired(cmd=cmd, timeout=timeout)

        adb = bench_adb.AdbClient("SER", runner=timeout_runner)
        with self.assertRaises(bench_adb.AdbError) as ctx:
            adb.shell("echo hi", timeout=1.0)
        self.assertIn("timed out", str(ctx.exception))

        with tempfile.TemporaryDirectory() as tmp:
            out_json = Path(tmp) / "t.json"
            with mock.patch(
                "bench.cli.run_bench",
                side_effect=subprocess.TimeoutExpired(cmd=["adb"], timeout=5.0),
            ):
                rc = bench_cli.main(
                    [
                        "--mode",
                        "bench",
                        "--serial",
                        "SER",
                        "--model",
                        "/data/local/tmp/aegon/models/m.aegon",
                        "--out-json",
                        str(out_json),
                    ]
                )
            self.assertEqual(rc, 1)
            data = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(data["error_type"], "TimeoutExpired")

        configs = [bench_modes.RunConfig(mode="bench", serial="SER", model="/m/a.aegon", model_name="A")]
        with mock.patch(
            "bench.modes.run_bench",
            side_effect=subprocess.TimeoutExpired(cmd=["adb"], timeout=5.0),
        ):
            suite_res = bench_modes.run_suite(adb, "s", Path("s.json"), configs)
        self.assertFalse(suite_res["passed"])
        self.assertEqual(suite_res["results"][0]["error_type"], "TimeoutExpired")

    def test_stderr_log_tee_captures_raw_sys_stderr(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "raw.stderr.log"
            err_buf = io.StringIO()
            with redirect_stderr(err_buf), bench_adb.stderr_log_tee(log_path):
                sys.stderr.write("raw-line-1\n")
                bench_adb.emit_progress("stage", "hello")
                bench_adb.write_stderr_line("line-3")
            expected = "raw-line-1\n[stage] hello\nline-3\n"
            self.assertEqual(err_buf.getvalue(), expected)
            self.assertEqual(log_path.read_text(encoding="utf-8"), expected)

    def test_manifest_root_keys_mutual_exclusion_and_defaults_run_id(self) -> None:
        base_cfg = bench_modes.RunConfig(mode="bench", serial="SER", model="", run_id="should-not-leak", model_name="X")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cases = [
                ("unknown_root", {"extra": 1, "runs": [{"mode": "bench", "model": "/m"}]}),
                ("both_runs_models", {"runs": [{"mode": "bench", "model": "/m"}], "models": []}),
                ("defaults_run_id", {"defaults": {"run_id": "r1"}, "runs": [{"mode": "bench", "model": "/m"}]}),
                (
                    "both_stage_push_model",
                    {"runs": [{"mode": "bench", "model": "/m", "stage_lan": "a", "push_model": "b"}]},
                ),
                (
                    "plain_baseline_no_drafter",
                    {"runs": [{"mode": "bench", "model": "/m", "include_plain_baseline": True}]},
                ),
            ]
            for label, payload in cases:
                p = root / f"{label}.json"
                p.write_text(json.dumps(payload), encoding="utf-8")
                with self.assertRaises(ValueError, msg=label):
                    bench_modes.load_suite_manifest(p, base_cfg)

            good = root / "good.json"
            good.write_text(json.dumps({"runs": [{"mode": "bench", "model": "/m"}]}), encoding="utf-8")
            _, cfgs = bench_modes.load_suite_manifest(good, base_cfg)
            self.assertIsNone(cfgs[0].run_id)
            self.assertIsNone(cfgs[0].model_name)

    def test_direct_api_validation_and_drafter_inactive_gates(self) -> None:
        adb = bench_adb.AdbClient("SER", runner=_ScriptedPhoneRunner())
        for bad_cfg in (
            bench_modes.RunConfig(mode="bench", serial="SER", model="/m", repeats=0),
            bench_modes.RunConfig(mode="bench", serial="SER", model="/m", max_ctx=0),
            bench_modes.RunConfig(mode="bench", serial="SER", model="/m", with_drafter=True),
            bench_modes.RunConfig(mode="qualify", serial="SER", model="/m", max_ctx=0),
            bench_modes.RunConfig(mode="qualify", serial="SER", model="/m", repeats=0),
            bench_modes.RunConfig(mode="qualify", serial="SER", model="/m", with_drafter=True),
        ):
            fn = bench_modes.run_bench if bad_cfg.mode == "bench" else bench_modes.run_qualify
            with self.assertRaises(ValueError):
                fn(adb, bad_cfg)

        bench_runner = _ScriptedPhoneRunner(
            bench_err_by_backend={
                "vulkan": _make_stats_stderr("Vulkan", draft_load_ms=None, mtp_rounds=2, mtp_acc=1, mtp_draft=4),
            }
        )
        adb_b = bench_adb.AdbClient("SER", runner=bench_runner)
        draft_cfg = bench_modes.RunConfig(
            mode="bench",
            serial="SER",
            model="/data/local/tmp/aegon/models/m.aegon",
            with_drafter=True,
            drafter_backend="vulkan",
            draft_model="/data/local/tmp/aegon/models/drafters/d.aegon",
            run_id="inactive-bench",
        )
        with mock.patch("bench.preflight.time.sleep", return_value=None):
            b_res = bench_modes.run_bench(adb_b, draft_cfg)
        self.assertFalse(b_res["passed"])
        self.assertIn("drafter_inactive", b_res["runs"][0]["invalid_reasons"])

        qual_runner = _ScriptedPhoneRunner(
            hex_rc=0,
            auto_backend="Hexagon",
            bench_err_by_backend={
                "drafter_qualify": _make_stats_stderr(
                    "Vulkan", draft_load_ms=None, mtp_rounds=2, mtp_acc=1, mtp_draft=4
                ),
            },
        )
        adb_q = bench_adb.AdbClient("SER", runner=qual_runner)
        qual_cfg = bench_modes.RunConfig(
            mode="qualify",
            serial="SER",
            model="/data/local/tmp/aegon/models/m.aegon",
            with_drafter=True,
            draft_model="/data/local/tmp/aegon/models/drafters/d.aegon",
            run_id="inactive-qual",
        )
        with mock.patch("bench.preflight.time.sleep", return_value=None):
            q_res = bench_modes.run_qualify(adb_q, qual_cfg)
        self.assertFalse(q_res["passed"])
        self.assertFalse(q_res["checks"]["drafter_lossless_parity"]["passed"])
        self.assertIsNone(q_res["checks"]["drafter_lossless_parity"]["draft_load_ms"])

    def test_suite_markdown_renders_per_entry_provenance(self) -> None:
        suite_report = {
            "mode": "suite",
            "suite_name": "prov-suite",
            "passed": True,
            "total": 1,
            "passed_count": 1,
            "device": {
                "model": "SM-S928U1",
                "serial": "SER",
                "soc_model": "SM8650",
                "android_release": "15",
                "android_sdk": "35",
            },
            "results": [
                {
                    "mode": "qualify",
                    "model_name": "Alpha",
                    "model_path": "/data/local/tmp/aegon/models/alpha.aegon",
                    "model_size_gib": 1.25,
                    "model_size_decimal_gb": 1.34,
                    "mem_margin_mb": 256,
                    "passed": True,
                    "device": {
                        "vulkan_api_version": "1.3.128",
                        "vulkan_fp16": True,
                        "vulkan_dp4a": True,
                        "hexagon_arch_ver": "0x1008c75 (v75)",
                        "probe": {"gpu_name": "Adreno 750"},
                    },
                    "preflight": {"battery_level": 80, "start_temp_c": 31.5, "settled_mem_avail_mib": 6500.0},
                    "artifacts": {
                        "run_dir": "/data/local/tmp/aegon/r1",
                        "tmp_dir": "/data/local/tmp/aegon/r1/tmp",
                        "model_sha256": "a" * 64,
                        "binary_sha256": {"aegon-cli": "b" * 64},
                    },
                    "cleanup": {"removed": True, "stray_procs": []},
                    "checks": {},
                }
            ],
        }
        md = bench_report.format_markdown(suite_report)
        self.assertIn("- **Model:** `/data/local/tmp/aegon/models/alpha.aegon`", md)
        self.assertIn("- **Model size:** 1.25 GiB (1.34 GB decimal)", md)
        self.assertIn("- **Probe:** GPU `Adreno 750`, Vulkan `1.3.128`", md)
        self.assertIn("- **Mem margin:** `256 MB`", md)
        self.assertIn("- **Preflight:** batt=`80%` temp=`31.5C` mem_avail=`6500.0 MiB`", md)
        self.assertIn(f"- **Model SHA-256:** `{'a' * 64}`", md)
        self.assertIn("- **Cleanup:** removed=`True` stray_procs=`0`", md)

    def test_stage_file_lan_promotes_complete_part_and_cleans_416(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            model_file = Path(tmp) / "m.aegon"
            model_file.write_bytes(b"complete payload")
            real_sha = hashlib.sha256(b"complete payload").hexdigest()
            remote = "/data/local/tmp/aegon/models/m.aegon"
            part_path = f"{remote}.aegon.part.{real_sha[:12]}"
            cmds_promote: list[str] = []

            def promote_runner(cmd: list[str], *, timeout: float) -> subprocess.CompletedProcess[str]:
                s = cmd[-1]
                cmds_promote.append(s)
                if "sha256sum" in s:
                    if part_path in s:
                        return _completed(cmd, stdout=f"{real_sha}  {part_path}\n")
                    return _completed(cmd, stdout="__AEGON_REMOTE_MISSING__\n")
                return _completed(cmd)

            adb_promote = bench_adb.AdbClient("SER", runner=promote_runner)
            got = bench_staging.stage_file_lan(
                adb_promote, model_file, remote, bind_host="127.0.0.1", advertise_host="127.0.0.1"
            )
            self.assertEqual(got, real_sha)
            self.assertFalse(any(c.startswith("curl ") for c in cmds_promote))
            self.assertTrue(any(f"mv -f -- {part_path} {remote}" in c for c in cmds_promote))

            cmds_416: list[str] = []

            def fail_416_runner(cmd: list[str], *, timeout: float) -> subprocess.CompletedProcess[str]:
                s = cmd[-1]
                cmds_416.append(s)
                if "sha256sum" in s:
                    return _completed(cmd, stdout="__AEGON_REMOTE_MISSING__\n")
                if s.startswith("curl "):
                    return _completed(cmd, rc=22, stderr="curl: (22) The requested URL returned error: 416")
                return _completed(cmd)

            adb_416 = bench_adb.AdbClient("SER", runner=fail_416_runner)
            with self.assertRaises(bench_adb.AdbError):
                bench_staging.stage_file_lan(
                    adb_416, model_file, remote, bind_host="127.0.0.1", advertise_host="127.0.0.1"
                )
            self.assertTrue(any(f"rm -f -- {part_path}" in c for c in cmds_416))

    def test_memory_re_parses_vmrss_only_line(self) -> None:
        stats = bench_metrics.parse_aegon_stats("  Memory:  Current RSS (VmRSS) 412.5 MiB\n")
        self.assertIsNone(stats.cli_vmhwm_mib)
        self.assertEqual(stats.cli_vmrss_mib, 412.5)
        stats_both = bench_metrics.parse_aegon_stats(
            "  Memory:  Peak RSS (VmHWM) 900.2 MiB, Current RSS (VmRSS) 412.5 MiB\n"
        )
        self.assertEqual(stats_both.cli_vmhwm_mib, 900.2)
        self.assertEqual(stats_both.cli_vmrss_mib, 412.5)


if __name__ == "__main__":
    unittest.main()
