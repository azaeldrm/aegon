from __future__ import annotations

import dataclasses
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

from .specs import AEGON_WEBSITE, ModelEntry
from .validate import AegonHeaderInfo, human_bytes

_TIER_SUFFIX_RE = re.compile(r"\s+\((?:XS|[SML])\)$")


def runtime_backends(entry: ModelEntry) -> list[str]:
    if "hexagon" in entry.backends:
        return ["hexagon", "vulkan", "cpu"]
    return ["vulkan", "cpu"]


def clean_model_name(display_name: str) -> str:
    return _TIER_SUFFIX_RE.sub("", display_name)


def card_title(entry: ModelEntry) -> str:
    return f"{clean_model_name(entry.display_name)} — Tier {entry.tier} (Aegon)"


def card_tags(entry: ModelEntry) -> list[str]:
    raw_tags = [
        "aegon",
        "on-device",
        "android",
        "quantized",
        *runtime_backends(entry),
        *entry.files.keys(),
        *entry.family_tags,
        *(("vision",) if entry.vision is not None else ()),
        *(("moe",) if entry.is_moe else ()),
        *(("looped",) if entry.supports_loops else ()),
        *(("speculative",) if entry.drafter is not None else ()),
        f"tier-{entry.tier.lower()}",
    ]
    seen: set[str] = set()
    return [t for t in raw_tags if not (t in seen or seen.add(t))]


def validated_files_from_catalog(entry: ModelEntry, catalog_model: dict[str, Any]) -> list[ValidatedFile]:
    quant = catalog_model["quant"]
    model_file = catalog_model["fileName"]
    files = [
        ValidatedFile(
            relpath=model_file,
            local_path=Path(model_file),
            size=int(catalog_model["sizeBytes"]),
            sha256=catalog_model["sha256"],
            git_blob_sha1="",
            kind="model",
            profile=quant,
        )
    ]
    drafter = catalog_model.get("drafter")
    if (drafter is None) != (entry.drafter is None):
        raise ValueError(f"drafter mismatch between catalog and registry for {entry.id}")
    if drafter is not None and entry.drafter is not None:
        dir_name = drafter["dirName"]
        for df in drafter["files"]:
            rel = f"{dir_name}/{df['name']}"
            kind = "drafter_config" if rel == entry.drafter.config_relpath else "drafter_weights"
            files.append(
                ValidatedFile(
                    relpath=rel,
                    local_path=Path(rel),
                    size=int(df["sizeBytes"]),
                    sha256=df["sha256"],
                    git_blob_sha1="",
                    kind=kind,
                )
            )
    return files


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
    has_license_file: bool,
    has_notice_file: bool,
    upstream_revision: str | None,
) -> str:
    pipeline_tag = "image-text-to-text" if entry.vision else "text-generation"
    uniq_tags = card_tags(entry)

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

    lines: list[str] = []
    lines.extend(yaml_lines)
    lines.append("")
    lines.append(f"# {card_title(entry)}")
    lines.append("")
    lines.append(
        f"Pre-packed `.aegon` v1 zero-copy **Tier {entry.tier}** ({entry.quant_summary}) archive of "
        f"[`{entry.upstream_repo}`](https://huggingface.co/{entry.upstream_repo}) for "
        f"[Aegon]({AEGON_WEBSITE}), a zero-SDK on-device LLM inference engine for Android. "
        f"{entry.arch_blurb}"
    )

    if entry.siblings:
        org = full_repo_id.split("/", 1)[0]
        sib_parts = [
            f"**Tier {sib.tier}** ([`{org}/{sib.repo_name}`](https://huggingface.co/{org}/{sib.repo_name}) — {sib.note})"
            for sib in entry.siblings
        ]
        lines.append("")
        sib_label = "Other tiers" if len(sib_parts) > 1 else "Other tier"
        lines.append(f"{sib_label}: {', '.join(sib_parts)}.")

    lines.append("")
    lines.append("## Upstream Attribution & License")
    lines.append("")
    rev_suffix = f" (revision `{upstream_revision}`)" if upstream_revision else ""
    lines.append(
        f"- **Base model:** [`{entry.upstream_repo}`](https://huggingface.co/{entry.upstream_repo}){rev_suffix}"
    )
    ws = entry.weights_source
    if ws.kind == "bf16_gguf" and ws.file:
        lines.append(
            f"- **Weights source:** `{ws.file}` from [`{ws.repo}`](https://huggingface.co/{ws.repo}) "
            f"(unquantized lossless BF16 copy of `{entry.upstream_repo}`)."
        )
    elif ws.repo.endswith("-qat-q4_0-unquantized"):
        lines.append(
            f"- **Weights source:** Official Google 4-bit QAT safetensors from "
            f"[`{ws.repo}`](https://huggingface.co/{ws.repo})."
        )
    else:
        lines.append(
            f"- **Weights source:** Official upstream BF16 safetensors from "
            f"[`{ws.repo}`](https://huggingface.co/{ws.repo})."
        )
    lic_suffix = " (see [`LICENSE`](./LICENSE))" if has_license_file else ""
    lines.append(f"- **License:** [{entry.license.name}]({entry.license.url}){lic_suffix}")
    if has_notice_file:
        lines.append("- **Notice:** see [`NOTICE`](./NOTICE).")
    if entry.license.notes:
        lines.append(f"- **Terms:** {entry.license.notes}")
    if entry.drafter:
        lines.append(
            f"- **Drafter:** [`{entry.drafter.upstream_repo}`]"
            f"(https://huggingface.co/{entry.drafter.upstream_repo}) (`{entry.drafter.kind}`)"
        )

    lines.append("")
    lines.append("## Files")
    lines.append("")
    file_rows: list[list[str]] = []
    for vf in validated_files:
        role = f"`{entry.tier}` (`{vf.profile}`)" if vf.kind == "model" and vf.profile else f"`{vf.kind}`"
        file_rows.append(
            [
                f"`{vf.relpath}`",
                role,
                f"`{vf.size}`",
                human_bytes(vf.size),
                f"`{vf.sha256}`",
            ]
        )
    lines.append(
        format_markdown_table(
            ["File", "Tier / Role", "Exact Bytes", "Size", "SHA-256"],
            file_rows,
        )
    )
    lines.append("")
    lines.append("Machine-readable checksums and metadata are published in [`manifest.json`](./manifest.json).")

    lines.append("")
    lines.append("## Details")
    lines.append("")
    lines.append(f"- **Quantization:** {entry.quant_summary}.")
    if "hexagon" in entry.backends:
        lines.append("- **Backends:** Qualcomm Hexagon NPU (v68 / v69 / v73 / v75), Adreno Vulkan GPU, and CPU.")
    else:
        backend_text = entry.backend_notes or "Adreno Vulkan GPU and CPU."
        lines.append(f"- **Backends:** {backend_text}")
    lines.append(f"- **Minimum RAM:** {entry.min_ram_gb} GB")
    if entry.vision:
        lines.append(
            "- **Vision:** Embedded vision encoder included inside the `.aegon` archive "
            "(no separate `mmproj` download required)."
        )
    if entry.drafter:
        lines.append(f"- **Speculative decoding:** {entry.drafter.description}")
    if entry.supports_loops:
        lines.append("- **Elastic loops:** Supports 1 to 4 configurable latent recurrence loops per token (default: 2).")
    if entry.backend_notes and "hexagon" in entry.backends:
        lines.append(f"- **Notes:** {entry.backend_notes}")

    lines.append("")
    lines.append(f"Live benchmarks, downloads, and SDK docs: [aegoninfer.dev]({AEGON_WEBSITE}).")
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

    manifest: dict[str, Any] = {
        "schema": 1,
        "repo": full_repo_id,
        "tier": entry.tier,
        "family": entry.family,
        "min_ram_gb": entry.min_ram_gb,
        "is_moe": entry.is_moe,
        "supports_loops": entry.supports_loops,
        "vision": entry.vision is not None,
        "backends": runtime_backends(entry),
        "upstream": upstream_obj,
        "files": files_list,
        "drafter": drafter_obj,
        "generated_by": "scripts/publish-hf.py",
    }
    if entry.former_file_names:
        manifest["former_file_names"] = list(entry.former_file_names)
    return manifest
