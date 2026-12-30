from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from .adb import AdbClient, AdbError, stderr_log_tee, write_stderr_line
from .metrics import DEFAULT_MAX_SWAP_MIB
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
    validate_backend,
)
from .preflight import (
    DEFAULT_EXTRA_FORCE_STOP,
    DEFAULT_MAX_TEMP_C,
    DEFAULT_MIN_BATTERY,
    PreflightError,
)
from .report import build_site_rows, format_json, format_markdown, summarize_bench_runs


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="bench-phone.py",
        description="Unified Android qualification and benchmark harness for aegon.",
    )
    parser.add_argument("--mode", choices=("qualify", "bench"), default=None)
    parser.add_argument("--serial", required=True)
    parser.add_argument("--model", default=None)
    parser.add_argument("--suite", type=Path, default=None)
    parser.add_argument("--fail-fast", action="store_true")
    parser.add_argument("--model-name", default=None)
    parser.add_argument("--model-size-gib", type=float, default=None)
    parser.add_argument("--model-size-gb", type=float, default=None)
    parser.add_argument("--dist-dir", type=Path, default=None)
    parser.add_argument("--aegon-cli", default=None)
    parser.add_argument("--dsp-dir", default=None)
    parser.add_argument("--draft-model", default=None)
    parser.add_argument("--with-drafter", action="store_true")
    parser.add_argument("--include-plain-baseline", action="store_true")
    parser.add_argument("--drafter-backend", default="vulkan")
    parser.add_argument("--backends", default=",".join(DEFAULT_BACKENDS))
    parser.add_argument("--max-ctx", type=int, default=DEFAULT_MAX_CTX)
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    parser.add_argument("--qualify-tokens", type=int, default=DEFAULT_QUALIFY_TOKENS)
    parser.add_argument("--qualify-prompt", default=DEFAULT_QUALIFY_PROMPT)
    parser.add_argument("--prompt-file", type=Path, default=None)
    parser.add_argument("--loops", type=int, default=None)
    parser.add_argument("--moe-prewarm", action="store_true")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--min-battery", type=int, default=DEFAULT_MIN_BATTERY)
    parser.add_argument("--max-temp-c", type=float, default=DEFAULT_MAX_TEMP_C)
    parser.add_argument("--min-avail-mib", type=float, default=0.0)
    parser.add_argument("--max-swap-mib", type=float, default=DEFAULT_MAX_SWAP_MIB)
    parser.add_argument("--mem-margin-mb", type=int, default=None)
    parser.add_argument(
        "--expect-auto-backend",
        choices=("accelerator", "hexagon", "vulkan", "any"),
        default="accelerator",
    )
    parser.add_argument("--stage-lan", type=Path, default=None)
    parser.add_argument("--lan-host", default=None)
    parser.add_argument("--lan-port", type=int, default=0)
    parser.add_argument("--limit-rate", default=None)
    parser.add_argument("--push-model", type=Path, default=None)
    parser.add_argument("--stage-draft-lan", type=Path, default=None)
    parser.add_argument("--push-draft", type=Path, default=None)
    parser.add_argument("--overwrite-model", action="store_true")
    parser.add_argument("--model-sha256", default=None)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--out-md", type=Path, default=None)
    parser.add_argument("--stderr-log", type=Path, default=None)
    parser.add_argument("--keep-packages", default="")
    return parser


def _split_csv(value: str) -> tuple[str, ...]:
    return tuple(item.strip() for item in value.split(",") if item.strip())


def _validate_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> tuple[tuple[str, ...], str]:
    if args.suite is not None:
        if args.model is not None:
            parser.error("cannot pass both --suite and --model")
    else:
        if args.mode is None:
            parser.error("--mode is required unless --suite is given")
        if args.model is None:
            parser.error("--model is required unless --suite is given")
    if args.max_ctx < 1:
        parser.error("--max-ctx must be >= 1")
    if args.max_tokens < 1:
        parser.error("--max-tokens must be >= 1")
    if args.qualify_tokens < 1:
        parser.error("--qualify-tokens must be >= 1")
    if args.repeats < 1:
        parser.error("--repeats must be >= 1")
    if not (0 <= args.lan_port <= 65535):
        parser.error("--lan-port must be between 0 and 65535")
    if not (0 <= args.min_battery <= 100):
        parser.error("--min-battery must be between 0 and 100")
    if args.max_swap_mib < 0:
        parser.error("--max-swap-mib must be >= 0")
    if args.min_avail_mib < 0:
        parser.error("--min-avail-mib must be >= 0")
    if args.mem_margin_mb is not None and args.mem_margin_mb < 0:
        parser.error("--mem-margin-mb must be >= 0")
    if args.model_size_gib is not None and args.model_size_gib <= 0:
        parser.error("--model-size-gib must be > 0")
    if args.model_size_gb is not None and args.model_size_gb <= 0:
        parser.error("--model-size-gb must be > 0")
    if args.model_size_gib is not None and args.model_size_gb is not None:
        parser.error("cannot pass both --model-size-gib and --model-size-gb")
    if args.stage_draft_lan is not None and args.push_draft is not None:
        parser.error("cannot pass both --stage-draft-lan and --push-draft")
    if (args.stage_draft_lan is not None or args.push_draft is not None) and not args.draft_model:
        parser.error("--stage-draft-lan/--push-draft requires --draft-model")
    if args.loops is not None and args.loops < 1:
        parser.error("--loops must be >= 1")

    raw_backends = _split_csv(args.backends)
    if not raw_backends:
        parser.error("--backends must list at least one backend")
    try:
        backends = tuple(validate_backend(name) for name in raw_backends)
        drafter_backend = validate_backend(args.drafter_backend)
    except ValueError as exc:
        parser.error(str(exc))
    return (backends, drafter_backend)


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


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    backends, drafter_backend = _validate_args(parser, args)
    keep_packages = _split_csv(args.keep_packages)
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
        drafter_backend=drafter_backend,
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
    )
    report_mode = "suite" if args.suite is not None else config.mode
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
                report["summary"] = summarize_bench_runs(report["runs"])
                report["site_rows"] = build_site_rows(report)
        except (AdbError, PreflightError, ValueError, FileNotFoundError) as exc:
            err_report: dict[str, object] = {
                "mode": report_mode,
                "passed": False,
                "error_type": type(exc).__name__,
                "error": str(exc),
            }
            _write_outputs(err_report, args.out_json, args.out_md)
            write_stderr_line(f"error: {type(exc).__name__}: {exc}")
            return 1

    md_text = _write_outputs(report, args.out_json, args.out_md)
    sys.stdout.write(md_text)
    return 0 if report.get("passed") else 1
