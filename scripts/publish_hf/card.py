from __future__ import annotations

import dataclasses
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

from .specs import AEGON_WEBSITE, PROFILE_EXPLANATIONS, BenchmarkQuoteSpec, ModelEntry
from .validate import AegonHeaderInfo, human_bytes


def _extract_markdown_table(lines: list[str], start_idx: int) -> tuple[list[str], list[list[str]]]:
    i = start_idx
    n = len(lines)
    while i < n and not lines[i].lstrip().startswith("|"):
        i += 1
    if i + 2 >= n:
        return [], []
    header = [c.strip() for c in lines[i].strip().strip("|").split("|")]
    i += 2
    rows: list[list[str]] = []
    while i < n and lines[i].lstrip().startswith("|"):
        cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
        if len(cells) == len(header):
            rows.append(cells)
        i += 1
    return header, rows


def drop_retired_hybrid(header: list[str], rows: list[list[str]]) -> tuple[list[str], list[list[str]]]:
    keep = [i for i, name in enumerate(header) if name.strip().lower() != "handoff"]
    live = [r for r in rows if not any(c.strip(" *`").startswith("Hybrid") for c in r[:2])]
    return [header[i] for i in keep], [[r[i] for i in keep] for r in live]


def parse_benchmarks_for_model(bench_md_path: Path, spec: BenchmarkQuoteSpec) -> tuple[list[str], list[list[str]]]:
    header, rows = drop_retired_hybrid(*read_benchmark_table(bench_md_path, spec))
    if not rows:
        raise ValueError(f"No rows left for {spec.lookup_key!r} in {bench_md_path}")
    return header, rows


def read_benchmark_table(bench_md_path: Path, spec: BenchmarkQuoteSpec) -> tuple[list[str], list[list[str]]]:
    if not bench_md_path.is_file():
        raise FileNotFoundError(f"BENCHMARKS.md not found at {bench_md_path}")
    lines = bench_md_path.read_text(encoding="utf-8").splitlines()

    if spec.section_kind == "scoreboard":
        sec_idx = next((i for i, line in enumerate(lines) if line.startswith("## 0. ")), None)
        if sec_idx is None:
            raise ValueError(f"Could not find '## 0.' scoreboard in {bench_md_path}")
        end_idx = next(
            (i for i in range(sec_idx + 1, len(lines)) if lines[i].startswith("## 1. ")),
            len(lines),
        )
        marker = f"**{spec.lookup_key}**"
        for i in range(sec_idx, end_idx):
            if lines[i].strip().startswith(marker):
                header, rows = _extract_markdown_table(lines, i + 1)
                if header and rows:
                    return header, rows
        raise ValueError(f"Could not find scoreboard table for {spec.lookup_key!r} in {bench_md_path}")

    if spec.section_kind == "o1":
        sec_idx = next((i for i, line in enumerate(lines) if line.startswith("**O1.")), None)
        if sec_idx is None:
            raise ValueError(f"Could not find '**O1.' table in {bench_md_path}")
        header, rows = _extract_markdown_table(lines, sec_idx + 1)
        matched = [r for r in rows if r and r[0].startswith(spec.lookup_key)]
        if not header or not matched:
            raise ValueError(f"Could not find §O1 rows for {spec.lookup_key!r} in {bench_md_path}")
        return header[1:], [r[1:] for r in matched]

    if spec.section_kind == "o2":
        sec_idx = next((i for i, line in enumerate(lines) if line.startswith("**O2.")), None)
        if sec_idx is None:
            raise ValueError(f"Could not find '**O2.' table in {bench_md_path}")
        header, rows = _extract_markdown_table(lines, sec_idx + 1)
        if not header or not rows:
            raise ValueError(f"Could not find §O2 table in {bench_md_path}")
        return header, rows

    if spec.section_kind == "r2":
        sec_idx = next((i for i, line in enumerate(lines) if line.startswith("**R2.")), None)
        if sec_idx is None:
            raise ValueError(f"Could not find '**R2.' table in {bench_md_path}")
        header, rows = _extract_markdown_table(lines, sec_idx + 1)
        if not header or not rows:
            raise ValueError(f"Could not find §R2 table in {bench_md_path}")
        return header, rows

    if spec.section_kind == "t1":
        sec_idx = next((i for i, line in enumerate(lines) if line.startswith("**T1.")), None)
        if sec_idx is None:
            raise ValueError(f"Could not find '**T1.' table in {bench_md_path}")
        header, rows = _extract_markdown_table(lines, sec_idx + 1)
        if not header or not rows:
            raise ValueError(f"Could not find §T1 table in {bench_md_path}")
        return header, rows

    raise ValueError(f"Unsupported benchmark section_kind: {spec.section_kind!r}")


def format_markdown_table(header: list[str], rows: list[list[str]]) -> str:
    align = [":---"] + [":---:" for _ in header[1:]]
    out = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(align) + " |",
    ]
    for r in rows:
        out.append("| " + " | ".join(r) + " |")
    return "\n".join(out)


def resolve_legal_files(
    entry: ModelEntry,
    hf_models_dirs: list[Path],
    hf_bin: str,
    license_cache_dir: Path,
    apache_template_path: Path,
) -> tuple[Path | None, str | None, Path | None]:
    lic_path: Path | None = None
    lic_origin: str | None = None
    notice_path: Path | None = None

    for base in hf_models_dirs:
        for dirname in entry.local_hf_dirs:
            d = base / dirname
            if not d.is_dir():
                continue
            if lic_path is None:
                for cand in ("LICENSE", "LICENSE.txt", "LICENSE.md"):
                    p = d / cand
                    if p.is_file():
                        lic_path = p
                        lic_origin = "upstream"
                        break
            if notice_path is None:
                for cand in ("NOTICE", "NOTICE.txt"):
                    p = d / cand
                    if p.is_file():
                        notice_path = p
                        break

    if lic_path is None and entry.has_upstream_license_file:
        cached_dir = license_cache_dir / entry.repo_name
        cached_lic = cached_dir / "LICENSE"
        if cached_lic.is_file() and cached_lic.stat().st_size > 0:
            lic_path = cached_lic
            lic_origin = "upstream"
        else:
            cached_dir.mkdir(parents=True, exist_ok=True)
            cmd = [
                hf_bin,
                "download",
                entry.upstream_repo,
                "LICENSE",
                "--local-dir",
                str(cached_dir),
            ]
            try:
                proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30, check=False)
                if proc.returncode == 0 and cached_lic.is_file() and cached_lic.stat().st_size > 0:
                    lic_path = cached_lic
                    lic_origin = "upstream"
                else:
                    msg = (proc.stderr or proc.stdout).strip()
                    print(
                        f"  [warn] could not fetch upstream LICENSE from {entry.upstream_repo}: {msg}",
                        file=sys.stderr,
                    )
            except (OSError, subprocess.TimeoutExpired) as exc:
                print(
                    f"  [warn] could not fetch upstream LICENSE from {entry.upstream_repo}: {exc}",
                    file=sys.stderr,
                )

    if lic_path is None and entry.license.hf_id == "apache-2.0":
        if not apache_template_path.is_file():
            raise FileNotFoundError(
                f"Standard Apache-2.0 template missing at {apache_template_path}"
            )
        lic_path = apache_template_path
        lic_origin = "standard_apache_2_0"

    if lic_path is None and entry.license.hf_id == "other":
        if (
            not entry.has_upstream_license_file
            and entry.license.hf_license_link
            and entry.license.hf_license_link.startswith("https://")
        ):
            return None, "external_link", notice_path
        raise FileNotFoundError(
            f"Upstream custom LICENSE file required for {entry.upstream_repo} "
            f"({entry.license.name}) could not be found locally or fetched."
        )

    return lic_path, lic_origin, notice_path


def load_upstream_revisions(artifacts_dir: Path, revisions_json: Path | None) -> dict[str, str]:
    candidates: list[Path] = []
    if revisions_json is not None:
        candidates.append(revisions_json)
    else:
        candidates.append(artifacts_dir / "revisions.json")
        candidates.append(artifacts_dir / "files.json")

    revs: dict[str, str] = {}
    for p in candidates:
        if not p.is_file():
            continue
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(data, dict):
            for k, v in data.items():
                if isinstance(v, str) and re.fullmatch(r"[0-9a-fA-F]{7,40}", v):
                    revs[k] = v
                elif isinstance(v, dict) and isinstance(v.get("revision"), str):
                    revs[k] = v["revision"]
        elif isinstance(data, list):
            for item in data:
                if not isinstance(item, dict):
                    continue
                rev = item.get("upstream_revision") or item.get("revision")
                key = item.get("repo") or item.get("upstream")
                if isinstance(key, str) and isinstance(rev, str):
                    revs[key] = rev
    return revs


@dataclasses.dataclass
class ValidatedFile:
    relpath: str
    local_path: Path
    size: int
    sha256: str
    git_blob_sha1: str
    kind: str
    profile: str | None = None
    header_info: AegonHeaderInfo | None = None
    smoke_snippet: str | None = None


@dataclasses.dataclass
class PreparedRepo:
    entry: ModelEntry
    full_repo_id: str
    artifacts_repo_dir: Path
    out_repo_dir: Path
    validated_files: list[ValidatedFile]
    upstream_revision: str | None
    license_src: Path | None
    license_origin: str | None
    notice_src: Path | None
    generated_files: list[tuple[str, Path]]


def render_model_card(
    entry: ModelEntry,
    full_repo_id: str,
    validated_files: list[ValidatedFile],
    bench_header: list[str],
    bench_rows: list[list[str]],
    has_license_file: bool,
    license_origin: str | None,
    has_notice_file: bool,
    upstream_revision: str | None,
    drafter_bench_header: list[str] | None = None,
    drafter_bench_rows: list[list[str]] | None = None,
) -> str:
    pipeline_tag = "image-text-to-text" if entry.vision else "text-generation"
    tags = [
        "aegon",
        "on-device",
        "android",
        "quantized",
        *entry.backends,
        *entry.extra_tags,
    ]
    seen: set[str] = set()
    uniq_tags = [t for t in tags if not (t in seen or seen.add(t))]

    yaml_lines = [
        "---",
        f"license: {entry.license.hf_id}",
    ]
    if entry.license.hf_license_name:
        yaml_lines.append(f"license_name: {entry.license.hf_license_name}")
    if entry.license.hf_license_link:
        link_val = entry.license.hf_license_link if has_license_file else entry.license.url
        yaml_lines.append(f"license_link: {link_val}")
    yaml_lines.extend(
        [
            f"base_model: {entry.upstream_repo}",
            "base_model_relation: quantized",
            "library_name: aegon",
            f"pipeline_tag: {pipeline_tag}",
            "tags:",
            *[f"  - {t}" for t in uniq_tags],
            "---",
        ]
    )

    backend_labels = {
        "vulkan": "Vulkan (Adreno GPU)",
        "hexagon": "Hexagon NPU (v68/v69/v73/v75)",
    }
    supported_backends_str = ", ".join(backend_labels.get(b, b) for b in entry.backends)
    primary_file = validated_files[0].relpath
    for vf in validated_files:
        if vf.kind == "model" and vf.profile == "q4":
            primary_file = vf.relpath
            break

    lines: list[str] = []
    lines.extend(yaml_lines)
    lines.append("")
    lines.append(f"# {entry.display_name} (Aegon)")
    lines.append("")
    lines.append(
        f"Pre-packed `.aegon` v1 zero-copy archive(s) of "
        f"[`{entry.upstream_repo}`](https://huggingface.co/{entry.upstream_repo}) for "
        f"[Aegon]({AEGON_WEBSITE}), a zero-SDK on-device LLM inference engine for Android "
        f"(Snapdragon Adreno Vulkan + Hexagon v68/v69/v73/v75 NPU). Architecture: {entry.arch_blurb} "
        f"Supported backends: {supported_backends_str}."
    )
    if entry.backend_notes:
        lines.append("")
        lines.append(f"> {entry.backend_notes}")

    lines.append("")
    lines.append("## Upstream Attribution & License")
    lines.append("")
    rev_suffix = f" (revision `{upstream_revision}`)" if upstream_revision else ""
    lines.append(
        f"- **Base model:** [`{entry.upstream_repo}`](https://huggingface.co/{entry.upstream_repo}){rev_suffix}"
    )
    ws = entry.weights_source
    if ws.kind == "bf16_gguf" and ws.file:
        ws_details: list[str] = []
        if ws.revision:
            ws_details.append(f"revision `{ws.revision}`")
        if ws.sha256:
            ws_details.append(f"SHA-256 `{ws.sha256}`")
        ws_meta = f" ({', '.join(ws_details)})" if ws_details else ""
        lines.append(
            f"- **Weights source for packing:** `{ws.file}` from "
            f"[`{ws.repo}`](https://huggingface.co/{ws.repo}){ws_meta} — an unquantized, "
            f"lossless BF16 copy of `{entry.upstream_repo}`'s weights (used because "
            "`aegon-pack` reads this architecture from GGUF rather than safetensors)."
        )
    else:
        lines.append(
            f"- **Weights source for packing:** official upstream BF16 safetensors from "
            f"[`{ws.repo}`](https://huggingface.co/{ws.repo})."
        )
    lines.append(f"- **License:** [{entry.license.name}]({entry.license.url})")
    if has_license_file:
        if license_origin == "upstream":
            lines.append("- **Included license text:** see [`LICENSE`](./LICENSE) (copied verbatim from upstream).")
        else:
            lines.append(
                "- **Included license text:** see [`LICENSE`](./LICENSE) (standard Apache License 2.0 "
                "text; upstream declares `apache-2.0` in its model card without a standalone `LICENSE` file)."
            )
    if has_notice_file:
        lines.append("- **Included notice:** see [`NOTICE`](./NOTICE) (copied verbatim from upstream).")
    if entry.license.notes:
        lines.append(f"- **Terms note:** {entry.license.notes}")
    if entry.drafter:
        lines.append(
            f"- **Drafter weights:** [`{entry.drafter.upstream_repo}`]"
            f"(https://huggingface.co/{entry.drafter.upstream_repo})"
        )
    if entry.vision:
        lines.append(
            f"- **Embedded vision encoder (`mmproj`):** `{entry.vision.mmproj_file}` from "
            f"[`{entry.vision.mmproj_upstream_repo}`]"
            f"(https://huggingface.co/{entry.vision.mmproj_upstream_repo}) "
            f"(SHA-256 `{entry.vision.mmproj_sha256}`), embedded directly inside each `.aegon` "
            "archive via `aegon-pack --mmproj`."
        )

    lines.append("")
    lines.append("## Files")
    lines.append("")
    file_rows: list[list[str]] = []
    for vf in validated_files:
        role = f"`{vf.profile}` model" if vf.kind == "model" and vf.profile else vf.kind
        file_rows.append(
            [
                f"`{vf.relpath}`",
                role,
                f"`{vf.size:,}`",
                human_bytes(vf.size),
                f"`{vf.sha256}`",
            ]
        )
    lines.append(
        format_markdown_table(
            ["File", "Profile / Role", "Exact Bytes", "Size", "SHA-256"],
            file_rows,
        )
    )
    lines.append("")
    lines.append("Machine-readable checksums and metadata are also published in [`manifest.json`](./manifest.json).")

    lines.append("")
    lines.append("## Quantization Profiles")
    lines.append("")
    for prof in entry.files:
        if prof in PROFILE_EXPLANATIONS:
            lines.append(f"- {PROFILE_EXPLANATIONS[prof]}")
    lines.append(f"- **Weights source:** Packed from {entry.weights_source.description}.")
    lines.append(
        "- All `.aegon` v1 archives align every tensor on 128-byte boundaries with the "
        "config and tokenizer embedded for zero-copy `mmap` startup."
    )

    lines.append("")
    lines.append("## Verified S24 Ultra Benchmarks")
    lines.append("")
    lines.append(
        f"Measured on **Samsung Galaxy S24 Ultra (SM-S928U1)** — Snapdragon 8 Gen 3 "
        f"(Adreno 750 Vulkan 1.3 + Hexagon v75 NPU, `--temp 0`, zero proprietary vendor SDKs). "
        f"Quoted directly from `BENCHMARKS.md` {entry.benchmark.section_ref}."
    )
    if entry.benchmark.section_kind == "o1":
        lines.append(
            "(`Prose`, `Needle`, and `Needle_long` columns report `plain / spec` decode tok/s "
            "with n-gram speculative decoding, `160` new tokens, `--max-ctx 2048`.)"
        )
    if entry.benchmark.gguf_origin_note:
        lines.append("")
        lines.append(
            "> **Note on pack origin:** The S24 Ultra numbers below were measured on `.aegon` "
            "packs of the same quantization profile built from the upstream GGUF `Q4_K_M`, "
            f"whereas the `.aegon` files in this repository are packed from "
            f"{entry.weights_source.description} (avoiding double quantization)."
        )
    lines.append("")
    lines.append(format_markdown_table(bench_header, bench_rows))

    if entry.drafter_benchmark is not None and drafter_bench_header and drafter_bench_rows:
        lines.append("")
        lines.append(
            f"### Companion DSpark Drafter on Vulkan (`BENCHMARKS.md` {entry.drafter_benchmark.section_ref})"
        )
        lines.append("")
        lines.append(
            "Greedy decode tok/s (`--temp 0`, 256 new tokens, `--max-ctx 2048`, medians of 3 pairs) "
            "comparing plain Vulkan decode (`AEGON_SPECULATIVE=0`) against `LFM3-1.7B-DSpark` on "
            "a hot/charging S24 Ultra (cool 1,000 MHz code pair: `43.4 -> 67.9 tok/s`). "
            "Peak RSS rises from `1,187 MiB` plain to `1,531 MiB` with DSpark (`+344 MiB`, §T3); "
            "outputs were byte-identical across all 37 plain/DSpark pairs (§T4)."
        )
        lines.append("")
        lines.append(format_markdown_table(drafter_bench_header, drafter_bench_rows))
        lines.append("")
        lines.append(
            "¹ GPU limit dipped to 366 MHz when the DSpark run started vs. 500–1,000 MHz "
            "for its plain partner; kept in the medians (see `BENCHMARKS.md` §T1)."
        )

    lines.append("")
    lines.append("## Vision & Speculative Decoding")
    lines.append("")
    if entry.vision:
        lines.append(
            "- **Vision:** Supported out of the box. The vision encoder weights are embedded "
            "inside each `.aegon` file (no separate `mmproj` file download required)."
        )
    else:
        lines.append("- **Vision:** Text-only model (no vision encoder).")
    if entry.drafter:
        lines.append(f"- **Drafter (`{entry.drafter.kind}`):** {entry.drafter.description}")
        if entry.drafter.kind == "lfm3_dspark":
            lines.append(
                "  Aegon Bench downloads the `drafter/` files automatically alongside the model "
                "and attaches DSpark on Vulkan GPU (skipping it on Hexagon to save "
                "344 MiB RAM); with `aegon-cli`, pass `--backend vulkan --draft-model ./drafter`."
            )
        else:
            lines.append(
                "  Aegon Bench downloads the `drafter/` files automatically alongside the model; "
                "with `aegon-cli`, pass `--draft-model ./drafter`."
            )
    elif entry.drafter_omission_note:
        lines.append(f"- **Drafter:** {entry.drafter_omission_note}")
    else:
        lines.append(
            "- **Drafter:** No companion neural drafter; built-in n-gram speculative "
            "decoding (`AEGON_SPECULATIVE=1`) is supported automatically."
        )

    lines.append("")
    lines.append("## Usage")
    lines.append("")
    if entry.in_app_catalog:
        lines.append("### Aegon Bench (Android)")
        lines.append("")
        lines.append(
            f"Open **Aegon Bench** (see [{AEGON_WEBSITE}]({AEGON_WEBSITE})), go to **Models**, "
            f"and pick **{entry.display_name}** from the catalog. The app downloads the pre-packed "
            "`.aegon` directly with SHA-256 verification (no on-device GGUF conversion)."
        )
        lines.append("")
    lines.append("### CLI (`aegon-cli`)")
    lines.append("")
    cli_lines = [
        "```bash",
        f"# Download from https://huggingface.co/{full_repo_id}",
        f'aegon-cli {primary_file} "What is the capital of France? Answer in one sentence." --backend vulkan',
    ]
    if "hexagon" in entry.backends:
        cli_lines.append(
            f'aegon-cli {primary_file} "What is the capital of France? Answer in one sentence." --backend hexagon'
        )
    if entry.drafter:
        cli_lines.append(
            f'aegon-cli {primary_file} "Explain how Vulkan compute shaders work." --backend vulkan --draft-model ./drafter'
        )
    if entry.vision:
        cli_lines.append(
            f'aegon-cli {primary_file} "Describe this image." --backend vulkan --image photo.ppm'
        )
    cli_lines.append("```")
    lines.extend(cli_lines)
    lines.append("")

    return "\n".join(lines)


def build_manifest(
    entry: ModelEntry,
    full_repo_id: str,
    validated_files: list[ValidatedFile],
    upstream_revision: str | None,
) -> dict[str, Any]:
    ws = entry.weights_source
    weights_source_obj: dict[str, Any] = {
        "kind": ws.kind,
        "repo": ws.repo,
    }
    if ws.file is not None:
        weights_source_obj["file"] = ws.file
    if ws.revision is not None:
        weights_source_obj["revision"] = ws.revision
    if ws.sha256 is not None:
        weights_source_obj["sha256"] = ws.sha256

    upstream_obj: dict[str, Any] = {
        "repo": entry.upstream_repo,
        "license": entry.license.name,
        "weights_source": weights_source_obj,
    }
    if upstream_revision:
        upstream_obj["revision"] = upstream_revision

    files_list: list[dict[str, Any]] = []
    for vf in validated_files:
        item: dict[str, Any] = {
            "path": vf.relpath,
            "bytes": vf.size,
            "sha256": vf.sha256,
            "kind": vf.kind,
        }
        if vf.profile is not None:
            item["profile"] = vf.profile
        files_list.append(item)

    drafter_obj: dict[str, Any] | None = None
    if entry.drafter is not None:
        drafter_obj = {
            "kind": entry.drafter.kind,
            "dir": "drafter",
            "upstream_repo": entry.drafter.upstream_repo,
            "config": entry.drafter.config_relpath,
            "weights": entry.drafter.weights_relpath,
        }

    return {
        "schema": 1,
        "repo": full_repo_id,
        "upstream": upstream_obj,
        "files": files_list,
        "vision": entry.vision is not None,
        "drafter": drafter_obj,
        "backends": list(entry.backends),
        "generated_by": "scripts/publish-hf.py",
    }
