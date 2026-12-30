from __future__ import annotations

import argparse
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

from .adb import AdbClient, AdbError, stderr_log_tee, write_stderr_line
from .metrics import DEFAULT_MAX_SWAP_MIB, DEFAULT_MAX_TEMP_C
from .modes import (
    DEFAULT_BACKENDS,
    DEFAULT_MAX_CTX,
    DEFAULT_MAX_TOKENS,
    DEFAULT_QUALIFY_PROMPT,
    DEFAULT_QUALIFY_TOKENS,
    RunConfig,
    load_suite_manifest,
    run_bench,
    run_qualify,
    run_suite,
    split_csv_or_list,
    validate_run_config,
)
from .preflight import (
    DEFAULT_EXTRA_FORCE_STOP,
    DEFAULT_MIN_BATTERY,
    PreflightError,
)
from .report import format_json, format_markdown


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="bench-phone.py",
        description="Unified Android qualification and benchmark harness for aegon.",
    )
    parser.add_argument("--mode", choices=("qualify", "bench"), default=None)
    parser.add_argument("--serial", required=True)
    parser.add_argument("--model", default=None, help="single-model mode only: remote path to model file")
    parser.add_argument("--suite", type=Path, default=None, help="suite only: path to suite manifest JSON")
    parser.add_argument("--fail-fast", action="store_true", help="suite only: stop after first failing entry")
    parser.add_argument("--model-name", default=None, help="single-model mode only: display name in reports")
    parser.add_argument(
        "--model-size-gib",
        type=float,
        default=None,
        help="override model file size in binary GiB (1024^3)",
    )
    parser.add_argument(
        "--model-size-gb",
        type=float,
        default=None,
        help="override model file size in decimal GB (1000^3)",
    )
    parser.add_argument("--dist-dir", type=Path, default=None)
    parser.add_argument("--aegon-cli", default=None)
    parser.add_argument("--dsp-dir", default=None)
    parser.add_argument("--draft-model", default=None)
    parser.add_argument("--with-drafter", action="store_true")
    parser.add_argument(
        "--include-plain-baseline",
        action="store_true",
        help="bench only (requires --with-drafter): also run plain baseline",
    )
    parser.add_argument("--drafter-backend", default="vulkan")
    parser.add_argument(
        "--backends",
        default=",".join(DEFAULT_BACKENDS),
        help="bench only: comma-separated backends to benchmark",
    )
    parser.add_argument("--max-ctx", type=int, default=DEFAULT_MAX_CTX)
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS, help="bench only: max decode tokens")
    parser.add_argument(
        "--qualify-tokens",
        type=int,
        default=DEFAULT_QUALIFY_TOKENS,
        help="qualify only: max decode tokens for parity checks",
    )
    parser.add_argument(
        "--qualify-prompt",
        default=DEFAULT_QUALIFY_PROMPT,
        help="qualify only: prompt text for qualification checks",
    )
    parser.add_argument("--prompt-file", type=Path, default=None, help="bench only: local benchmark prompt file")
    parser.add_argument("--loops", type=int, default=None)
    parser.add_argument("--moe-prewarm", action="store_true", help="bench only: enable MoE prewarm wait")
    parser.add_argument("--repeats", type=int, default=1, help="bench only: number of repeats per backend")
    parser.add_argument("--min-battery", type=int, default=DEFAULT_MIN_BATTERY)
    parser.add_argument("--max-temp-c", type=float, default=DEFAULT_MAX_TEMP_C)
    parser.add_argument("--min-avail-mib", type=float, default=0.0)
    parser.add_argument(
        "--max-swap-mib",
        type=float,
        default=DEFAULT_MAX_SWAP_MIB,
        help="bench only: max SwapPss MiB before INVALID",
    )
    parser.add_argument(
        "--mem-margin-mb",
        type=int,
        default=None,
        help="override AEGON_MEM_MARGIN_MB on device",
    )
    parser.add_argument(
        "--expect-auto-backend",
        choices=("accelerator", "hexagon", "vulkan", "any"),
        default="accelerator",
        help="qualify only: expected backend selected by --backend auto",
    )
    parser.add_argument("--stage-lan", type=Path, default=None)
    parser.add_argument("--lan-host", default=None)
    parser.add_argument("--lan-port", type=int, default=0)
    parser.add_argument("--limit-rate", default=None)
    parser.add_argument("--push-model", type=Path, default=None)
    parser.add_argument(
        "--stage-draft-lan",
        type=Path,
        default=None,
        help="local drafter dir (config.json + *.safetensors) to stage via LAN HTTP",
    )
    parser.add_argument(
        "--push-draft",
        type=Path,
        default=None,
        help="local drafter dir (config.json + *.safetensors) to push via adb",
    )
    parser.add_argument("--overwrite-model", action="store_true")
    parser.add_argument("--model-sha256", default=None)
    parser.add_argument("--run-id", default=None, help="single-model mode only: device scratch directory name")
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--out-md", type=Path, default=None)
    parser.add_argument(
        "--stderr-log",
        type=Path,
        default=None,
        help="tee stderr progress and error lines to a log file",
    )
    parser.add_argument("--keep-packages", default="")
    parser.add_argument(
        "--skip-force-stop",
        action="store_true",
        help="skip am force-stop and am kill-all during preflight",
    )
    return parser


def _validate_cli_mode_flags(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if args.suite is not None:
        if args.model is not None:
            parser.error("cannot pass both --suite and --model")
        if args.run_id is not None:
            parser.error("cannot pass both --suite and --run-id")
        if args.model_name is not None:
            parser.error("cannot pass both --suite and --model-name")
        return
    if args.mode is None:
        parser.error("--mode is required unless --suite is given")
    if args.model is None:
        parser.error("--model is required unless --suite is given")
    if args.fail_fast:
        parser.error("--fail-fast requires --suite")


def _write_outputs(
    report: dict[str, object],
    out_json: Path | None,
    out_md: Path | None,
) -> str:
    md_text = format_markdown(report)
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(format_json(report), encoding="utf-8")
    if out_md is not None:
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(md_text, encoding="utf-8")
    return md_text


def _handle_cli_error(
    exc: BaseException,
    report_mode: str,
    out_json: Path | None,
    out_md: Path | None,
) -> int:
    err_report: dict[str, object] = {
        "mode": report_mode,
        "passed": False,
        "error_type": type(exc).__name__,
        "error": str(exc),
    }
    _write_outputs(err_report, out_json, out_md)
    write_stderr_line(f"error: {type(exc).__name__}: {exc}")
    return 1


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    _validate_cli_mode_flags(parser, args)
    try:
        backends = split_csv_or_list(args.backends, "backends", "cli")
        keep_packages = split_csv_or_list(args.keep_packages, "keep_packages", "cli")
    except ValueError as exc:
        parser.error(str(exc))
    config = RunConfig(
        mode=args.mode or "bench",
        serial=args.serial,
        model=args.model or "",
        model_name=args.model_name,
        model_size_gib=args.model_size_gib,
        model_size_gb=args.model_size_gb,
        dist_dir=args.dist_dir,
        aegon_cli=args.aegon_cli,
        dsp_dir=args.dsp_dir,
        draft_model=args.draft_model,
        with_drafter=args.with_drafter,
        include_plain_baseline=args.include_plain_baseline,
        drafter_backend=args.drafter_backend,
        backends=backends,
        max_ctx=args.max_ctx,
        max_tokens=args.max_tokens,
        qualify_tokens=args.qualify_tokens,
        qualify_prompt=args.qualify_prompt,
        prompt_file=args.prompt_file,
        loops=args.loops,
        moe_prewarm=args.moe_prewarm,
        repeats=args.repeats,
        min_battery=args.min_battery,
        max_temp_c=args.max_temp_c,
        min_avail_mib=args.min_avail_mib,
        max_swap_mib=args.max_swap_mib,
        mem_margin_mb=args.mem_margin_mb,
        expect_auto_backend=args.expect_auto_backend,
        stage_lan=args.stage_lan,
        lan_host=args.lan_host,
        lan_port=args.lan_port,
        limit_rate=args.limit_rate,
        push_model=args.push_model,
        stage_draft_lan=args.stage_draft_lan,
        push_draft=args.push_draft,
        overwrite_model=args.overwrite_model,
        model_sha256=args.model_sha256,
        run_id=args.run_id,
        keep_packages=keep_packages,
        extra_force_stop=DEFAULT_EXTRA_FORCE_STOP,
        skip_force_stop=args.skip_force_stop,
    )
    if args.suite is None:
        try:
            validate_run_config(config, "cli")
        except ValueError as exc:
            parser.error(str(exc))
    report_mode = "suite" if args.suite is not None else config.mode
    try:
        with stderr_log_tee(args.stderr_log):
            try:
                adb = AdbClient(serial=config.serial)
                if args.suite is not None:
                    suite_name, suite_configs = load_suite_manifest(args.suite, config, default_mode=args.mode)
                    report = run_suite(adb, suite_name, args.suite, suite_configs, fail_fast=args.fail_fast)
                elif config.mode == "qualify":
                    report = run_qualify(adb, config)
                else:
                    report = run_bench(adb, config)
            except (
                AdbError,
                PreflightError,
                ValueError,
                FileNotFoundError,
                OSError,
                subprocess.SubprocessError,
            ) as exc:
                return _handle_cli_error(exc, report_mode, args.out_json, args.out_md)
    except OSError as exc:
        return _handle_cli_error(exc, report_mode, args.out_json, args.out_md)

    md_text = _write_outputs(report, args.out_json, args.out_md)
    sys.stdout.write(md_text)
    return 0 if report.get("passed") else 1
