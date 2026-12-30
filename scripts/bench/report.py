from __future__ import annotations

import json
import statistics
from collections.abc import Sequence
from typing import Any


def format_json(report: dict[str, Any]) -> str:
    return json.dumps(report, indent=2) + "\n"


def _fmt_num(val: float | int | None, digits: int = 2) -> str:
    if val is None:
        return "-"
    if isinstance(val, int):
        return str(val)
    return f"{val:.{digits}f}"


def _median_or_none(values: list[float]) -> float | None:
    if not values:
        return None
    return float(statistics.median(values))


def summarize_bench_runs(runs: Sequence[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for run in runs:
        spec_mode = str(run.get("spec_mode", "plain"))
        backend = str(run.get("backend", "")).lower()
        grouped.setdefault((spec_mode, backend), []).append(run)

    summary: dict[str, dict[str, Any]] = {}
    for (spec_mode, backend), items in grouped.items():
        valid_items = [r for r in items if r.get("valid")]
        prefills = [float(v) for r in valid_items if (v := (r.get("stats") or {}).get("prefill_tok_s")) is not None]
        decodes = [float(v) for r in valid_items if (v := (r.get("stats") or {}).get("decode_tok_s")) is not None]
        loads = [float(v) for r in valid_items if (v := (r.get("stats") or {}).get("load_s")) is not None]
        mems = [float(v) for r in valid_items if (v := (r.get("memory") or {}).get("honest_peak_ram_gib")) is not None]
        key = f"{spec_mode}:{backend}"
        summary[key] = {
            "spec_mode": spec_mode,
            "backend": backend,
            "valid_count": len(valid_items),
            "total_count": len(items),
            "prefill_tok_s": _median_or_none(prefills),
            "decode_tok_s": _median_or_none(decodes),
            "load_s": _median_or_none(loads),
            "honest_peak_ram_gib": _median_or_none(mems),
        }
    return summary


def build_site_rows(report: dict[str, Any]) -> dict[str, Any]:
    summary = report.get("summary") or summarize_bench_runs(report.get("runs") or [])
    entry: dict[str, Any] = {"name": report.get("model_name", "")}
    size_gib = report.get("model_size_gib")
    if isinstance(size_gib, (int, float)) and size_gib > 0:
        entry["size"] = f"{size_gib:.2f}"
    has_mode = False
    for backend in ("hexagon", "vulkan"):
        stats = summary.get(f"plain:{backend}")
        if not stats or stats["valid_count"] == 0:
            continue
        prefill = stats.get("prefill_tok_s")
        decode = stats.get("decode_tok_s")
        if prefill is None or decode is None:
            continue
        row: dict[str, str] = {
            "reads": f"{prefill:.2f}",
            "writes": f"{decode:.2f}",
        }
        mem = stats.get("honest_peak_ram_gib")
        if mem is not None:
            row["memory"] = f"{mem:.2f}"
        load_s = stats.get("load_s")
        if load_s is not None:
            row["load"] = f"{load_s:.2f}"
        entry[backend] = row
        has_mode = True
    return {"models": [entry] if has_mode else []}


def build_suite_site_rows(results: Sequence[dict[str, Any]]) -> dict[str, Any]:
    by_name: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    for entry in results:
        if entry.get("mode") != "bench":
            continue
        site = entry.get("site_rows")
        if not isinstance(site, dict):
            continue
        for model_row in site.get("models") or []:
            name = str(model_row.get("name", ""))
            if not name:
                continue
            if name not in by_name:
                by_name[name] = dict(model_row)
                order.append(name)
            else:
                existing = by_name[name]
                if "size" not in existing and "size" in model_row:
                    existing["size"] = model_row["size"]
                for backend in ("hexagon", "vulkan"):
                    if backend in model_row:
                        existing[backend] = dict(model_row[backend])
    return {"models": [by_name[name] for name in order]}


def _format_device_line(dev: dict[str, Any]) -> str:
    return (
        f"- **Device:** `{dev.get('model', '')}` (`{dev.get('serial', '')}`, "
        f"SoC `{dev.get('soc_model', '')}`, Android {dev.get('android_release', '')} / SDK {dev.get('android_sdk', '')})"
    )


def _format_metadata_lines(report: dict[str, Any], *, include_device: bool = True) -> list[str]:
    dev = report.get("device") or {}
    art = report.get("artifacts") or {}
    lines: list[str] = []
    if report.get("model_path"):
        lines.append(f"- **Model:** `{report['model_path']}`")
    if include_device:
        lines.append(_format_device_line(dev))
    size_gib = report.get("model_size_gib")
    size_dec = report.get("model_size_decimal_gb")
    if isinstance(size_gib, (int, float)) and isinstance(size_dec, (int, float)):
        lines.append(f"- **Model size:** {size_gib:.2f} GiB ({size_dec:.2f} GB decimal)")
    elif isinstance(size_gib, (int, float)):
        lines.append(f"- **Model size:** {size_gib:.2f} GiB")
    elif isinstance(size_dec, (int, float)):
        lines.append(f"- **Model size:** {size_dec:.2f} GB decimal")
    if dev.get("vulkan_api_version") or dev.get("hexagon_arch_ver"):
        probe_info = dev.get("probe") or {}
        probe_parts: list[str] = []
        if probe_info.get("gpu_name"):
            probe_parts.append(f"GPU `{probe_info['gpu_name']}`")
        if dev.get("vulkan_api_version"):
            flags: list[str] = []
            if "vulkan_fp16" in dev:
                flags.append(f"fp16={dev['vulkan_fp16']}")
            if "vulkan_dp4a" in dev:
                flags.append(f"dp4a={dev['vulkan_dp4a']}")
            flag_text = f" ({', '.join(f'`{f}`' for f in flags)})" if flags else ""
            probe_parts.append(f"Vulkan `{dev['vulkan_api_version']}`{flag_text}")
        if dev.get("hexagon_arch_ver"):
            probe_parts.append(f"Hexagon `{dev['hexagon_arch_ver']}`")
        lines.append(f"- **Probe:** {', '.join(probe_parts)}")
    if report.get("mem_margin_mb") is not None:
        lines.append(f"- **Mem margin:** `{report['mem_margin_mb']} MB`")
    pf = report.get("preflight") or {}
    if pf:
        pf_parts: list[str] = []
        if pf.get("battery_level") is not None:
            pf_parts.append(f"batt=`{pf['battery_level']}%`")
        if pf.get("start_temp_c") is not None:
            pf_parts.append(f"temp=`{pf['start_temp_c']}C`")
        if pf.get("settled_mem_avail_mib") is not None:
            pf_parts.append(f"mem_avail=`{pf['settled_mem_avail_mib']} MiB`")
        if pf_parts:
            lines.append(f"- **Preflight:** {' '.join(pf_parts)}")
    if art.get("run_dir"):
        lines.append(f"- **Scratch dir:** `{art['run_dir']}` (`TMPDIR={art.get('tmp_dir', '')}`)")
    if art.get("model_sha256"):
        lines.append(f"- **Model SHA-256:** `{art['model_sha256']}`")
    draft_sha = art.get("draft_sha256") or {}
    if draft_sha:
        parts = ", ".join(f"`{k}`=`{v[:12]}...`" for k, v in sorted(draft_sha.items()))
        lines.append(f"- **Drafter:** {parts}")
    binary_sha = art.get("binary_sha256") or {}
    if binary_sha:
        parts = ", ".join(f"`{k}`=`{v[:12]}...`" for k, v in sorted(binary_sha.items()))
        lines.append(f"- **Binaries:** {parts}")
    cleanup = report.get("cleanup") or {}
    if cleanup:
        err_note = f" error=`{cleanup['error']}`" if cleanup.get("error") else ""
        lines.append(
            f"- **Cleanup:** removed=`{cleanup.get('removed')}` stray_procs=`{len(cleanup.get('stray_procs') or [])}`{err_note}"
        )
    return lines


def _device_header_lines(report: dict[str, Any]) -> list[str]:
    lines = [
        f"# Phone {report.get('mode', '').capitalize()} Report: {report.get('model_name', '')}",
        "",
        f"- **Overall:** **{'PASS' if report.get('passed') else 'FAIL'}**",
    ]
    lines.extend(_format_metadata_lines(report, include_device=True))
    lines.append("")
    return lines


def _format_bench_diagnostics(runs: list[dict[str, Any]]) -> list[str]:
    lines: list[str] = []
    for run in runs:
        if run.get("valid"):
            continue
        exit_code = run.get("exit_code", 0)
        stderr_tail = str(run.get("cli_stderr_tail") or "").strip()
        faults = run.get("logcat_faults") or []
        if exit_code == 0 and not stderr_tail and not faults:
            continue
        parts: list[str] = [f"exit={exit_code}"]
        if stderr_tail:
            single_line = " ".join(stderr_tail.split())
            parts.append(f"stderr=`{single_line}`")
        if faults:
            fault_text = "; ".join(str(f).replace("\n", " ") for f in faults)
            parts.append(f"faults=`{fault_text}`")
        lines.append(f"- **Diagnostics `{run.get('label', '')}`:** {' '.join(parts)}")
    if lines:
        lines.append("")
    return lines


def _format_bench_table(runs: list[dict[str, Any]]) -> list[str]:
    lines = [
        "| Run | Backend | Temp/Batt | Load (s) | Prefill (tok/s) | Decode (tok/s) | Honest Peak | dMemAvail (Post-Min) | Peak_PSS [Anon/File/Shmem] | Max_SwapPss | Max(PSS+Swap) | VmHWM | Status |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for run in runs:
        stats = run.get("stats") or {}
        mem = run.get("memory") or {}
        status = "VALID" if run.get("valid") else f"INVALID ({', '.join(run.get('invalid_reasons') or [])})"
        temp = run.get("start_temp_c")
        batt = run.get("battery_level")
        temp_batt = f"{temp:.1f}C / {batt}%" if temp is not None and batt is not None else "-"
        pss_breakdown = (
            f"{_fmt_num(mem.get('peak_pss_mib'), 1)} "
            f"[{_fmt_num(mem.get('peak_pss_anon_mib'), 1)}/"
            f"{_fmt_num(mem.get('peak_pss_file_mib'), 1)}/"
            f"{_fmt_num(mem.get('peak_pss_shmem_mib'), 1)}]"
        )
        dmem = f"{_fmt_num(mem.get('delta_mem_avail_mib'), 1)} ({_fmt_num(mem.get('post_minus_min_mib'), 1)})"
        lines.append(
            f"| {run.get('label', '')} "
            f"| {run.get('backend', '')} "
            f"| {temp_batt} "
            f"| {_fmt_num(stats.get('load_s'), 2)} "
            f"| {_fmt_num(stats.get('prefill_tok_s'), 2)} "
            f"| {_fmt_num(stats.get('decode_tok_s'), 2)} "
            f"| {_fmt_num(mem.get('honest_peak_ram_gib'), 2)} GiB "
            f"| {dmem} MiB "
            f"| {pss_breakdown} MiB "
            f"| {_fmt_num(mem.get('max_swap_pss_mib'), 1)} MiB "
            f"| {_fmt_num(mem.get('max_pss_plus_swap_mib'), 1)} MiB "
            f"| {_fmt_num(mem.get('vmhwm_mib'), 1)} MiB "
            f"| {status} |"
        )
    lines.append("")
    lines.extend(_format_bench_diagnostics(runs))
    return lines


def _format_summary_lines(summary: dict[str, dict[str, Any]], spec_mode: str) -> list[str]:
    lines: list[str] = []
    for entry in summary.values():
        if entry.get("spec_mode") != spec_mode:
            continue
        if int(entry.get("total_count", 0)) <= 1:
            continue
        lines.append(
            f"- **Median `{entry['backend']}`** ({entry['valid_count']}/{entry['total_count']} valid): "
            f"prefill `{_fmt_num(entry.get('prefill_tok_s'), 2)}` tok/s, "
            f"decode `{_fmt_num(entry.get('decode_tok_s'), 2)}` tok/s, "
            f"load `{_fmt_num(entry.get('load_s'), 2)}` s, "
            f"honest peak `{_fmt_num(entry.get('honest_peak_ram_gib'), 2)}` GiB"
        )
    if lines:
        lines.append("")
    return lines


def _format_qualify_table(checks: dict[str, Any]) -> list[str]:
    lines = [
        "| Check | Result | Status | Details |",
        "|---|---|---|---|",
    ]
    for name, entry in checks.items():
        res = "PASS" if entry.get("passed") else "FAIL"
        status = entry.get("status", "")
        detail_parts: list[str] = []
        if entry.get("active_backend"):
            detail_parts.append(f"backend={entry['active_backend']}")
        if entry.get("mismatch_index") is not None:
            detail_parts.append(f"mismatch@{entry['mismatch_index']}")
        if entry.get("logcat_faults"):
            detail_parts.append(f"faults={len(entry['logcat_faults'])}")
        if entry.get("detail"):
            detail_parts.append(str(entry["detail"]).replace("\n", " ")[:120])
        lines.append(f"| `{name}` | **{res}** | `{status}` | {'; '.join(detail_parts)} |")
    lines.append("")
    return lines


def _format_bench_sections(report: dict[str, Any], *, heading_level: str = "##") -> list[str]:
    runs = list(report.get("runs") or [])
    summary = report.get("summary") or summarize_bench_runs(runs)
    plain_runs = [r for r in runs if r.get("spec_mode") == "plain"]
    drafter_runs = [r for r in runs if r.get("spec_mode") == "drafter"]
    lines: list[str] = []
    if plain_runs:
        lines.extend([f"{heading_level} Plain (`SPEC=0`) Benchmarks", ""])
        lines.extend(_format_bench_table(plain_runs))
        lines.extend(_format_summary_lines(summary, "plain"))
    if drafter_runs:
        lines.extend([f"{heading_level} Separate Drafter Runs (`--with-drafter`)", ""])
        lines.extend(_format_bench_table(drafter_runs))
        lines.extend(_format_summary_lines(summary, "drafter"))
    return lines


def _suite_entry_summary_detail(entry: dict[str, Any]) -> str:
    if "error" in entry:
        err_text = str(entry.get("error", "")).replace("\n", " ")[:120]
        return f"{entry.get('error_type', 'Error')}: {err_text}"
    if entry.get("mode") == "qualify":
        checks = entry.get("checks") or {}
        ok = sum(1 for c in checks.values() if c.get("passed"))
        return f"{ok}/{len(checks)} checks passed"
    runs = entry.get("runs") or []
    ok = sum(1 for r in runs if r.get("valid"))
    return f"{ok}/{len(runs)} valid runs"


def _format_suite_markdown(report: dict[str, Any]) -> str:
    results = list(report.get("results") or [])
    passed_count = int(report.get("passed_count", sum(1 for r in results if r.get("passed"))))
    total = int(report.get("total", len(results)))
    aborted = int(report.get("aborted_remaining", 0))
    status = "PASS" if report.get("passed") else "FAIL"
    lines = [
        f"# Phone Suite Report: {report.get('suite_name', '')}",
        "",
        f"- **Overall:** **{status}** ({passed_count}/{total} passed)",
    ]
    dev = report.get("device") or {}
    if dev:
        lines.append(_format_device_line(dev))
    if aborted > 0:
        lines.append(f"- **Aborted remaining:** {aborted}")
    lines.extend(
        [
            "",
            "| # | Model | Mode | Result | Details |",
            "|---:|---|---|---|---|",
        ]
    )
    for idx, entry in enumerate(results, start=1):
        res = "PASS" if entry.get("passed") else "FAIL"
        details = _suite_entry_summary_detail(entry)
        lines.append(f"| {idx} | {entry.get('model_name', '')} | `{entry.get('mode', '')}` | **{res}** | {details} |")
    lines.append("")
    for idx, entry in enumerate(results, start=1):
        lines.extend([f"## {idx}. {entry.get('model_name', '')} ({entry.get('mode', '')})", ""])
        if "error" in entry:
            lines.append(f"- **Error type:** `{entry.get('error_type', 'Error')}`")
            lines.append(f"- **Error:** {entry.get('error', '')}")
            lines.append("")
        else:
            meta_lines = _format_metadata_lines(entry, include_device=False)
            if meta_lines:
                lines.extend(meta_lines)
                lines.append("")
            if entry.get("mode") == "qualify":
                lines.extend(_format_qualify_table(entry.get("checks") or {}))
            else:
                lines.extend(_format_bench_sections(entry, heading_level="###"))
    return "\n".join(lines)


def format_markdown(report: dict[str, Any]) -> str:
    if "error" in report:
        lines = [
            f"# Phone {report.get('mode', '').capitalize()} Report: ERROR",
            "",
            "- **Overall:** **FAIL**",
            f"- **Error type:** `{report.get('error_type', 'Error')}`",
            f"- **Error:** {report.get('error', '')}",
            "",
        ]
        return "\n".join(lines)

    if report.get("mode") == "suite":
        return _format_suite_markdown(report)

    lines = _device_header_lines(report)
    if report.get("mode") == "qualify":
        lines.extend(_format_qualify_table(report.get("checks") or {}))
        return "\n".join(lines)

    lines.extend(_format_bench_sections(report))
    return "\n".join(lines)
