from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import sys
from pathlib import Path

from .card import (
    PreparedRepo,
    ValidatedFile,
    build_manifest,
    format_markdown_table,
    load_upstream_revisions,
    parse_benchmarks_for_model,
    render_model_card,
    resolve_legal_files,
)
from .specs import (
    DEFAULT_AEGON_CLI,
    DEFAULT_ARTIFACTS_DIR,
    DEFAULT_HF_BIN,
    DEFAULT_ORG,
    MODEL_REGISTRY,
    select_models,
)
from .upload import (
    build_repo_upload_plan,
    fetch_remote_repo_files,
    fetch_remote_repo_state,
    remote_matches_local,
    resolve_hf_token,
    run_hf_cmd,
    verify_hf_auth,
)
from .validate import (
    HashCache,
    detect_repo_roots,
    human_bytes,
    run_gpu_smoke,
    validate_aegon_file,
    validate_drafter_files,
)


def build_arg_parser() -> argparse.ArgumentParser:
    repo_root = detect_repo_roots()[0]
    default_bench = str(repo_root / "BENCHMARKS.md")
    wave1_ids = ", ".join(m.id for m in MODEL_REGISTRY if m.wave == 1)
    wave2_ids = ", ".join(m.id for m in MODEL_REGISTRY if m.wave == 2)

    p = argparse.ArgumentParser(
        description=(
            "Validate, generate cards/manifests for, and publish AegonInfer `.aegon` "
            "models to Hugging Face."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            f"Wave 1 model ids (default): {wave1_ids}\n"
            f"Wave 2 model ids (excluded by default): {wave2_ids}\n"
        ),
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate files, write README.md/manifest.json, print `hf` commands and summary without uploading.",
    )
    p.add_argument(
        "--models",
        nargs="+",
        default=None,
        metavar="ID",
        help="Model id(s) or repo name(s) to process (default: all Wave 1 dense models).",
    )
    p.add_argument(
        "--org",
        default=DEFAULT_ORG,
        help=f"Hugging Face organization/namespace (default: {DEFAULT_ORG}).",
    )
    vis = p.add_mutually_exclusive_group()
    vis.add_argument(
        "--private",
        dest="private",
        action="store_true",
        default=True,
        help="Create Hugging Face repos as private (default).",
    )
    vis.add_argument(
        "--public",
        dest="private",
        action="store_false",
        help="Create Hugging Face repos as public.",
    )
    p.add_argument(
        "--artifacts-dir",
        type=Path,
        default=Path(DEFAULT_ARTIFACTS_DIR),
        help=f"Directory containing per-repo `.aegon` and drafter artifacts (default: {DEFAULT_ARTIFACTS_DIR}).",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Directory to write generated README.md, manifest.json, and LICENSE (default: <artifacts-dir>/<repo>/).",
    )
    p.add_argument(
        "--skip-smoke",
        action="store_true",
        help="Skip greedy Vulkan GPU smoke tests via aegon-cli.",
    )
    p.add_argument(
        "--vk-device",
        type=int,
        default=0,
        help="Vulkan GPU index for AEGON_VK_DEVICE during smoke tests (default: 0).",
    )
    p.add_argument(
        "--aegon-cli",
        type=Path,
        default=Path(DEFAULT_AEGON_CLI),
        help=f"Path to host `aegon-cli` binary (default: {DEFAULT_AEGON_CLI}).",
    )
    p.add_argument(
        "--bench-md",
        type=Path,
        default=Path(default_bench),
        help=f"Path to BENCHMARKS.md for S24 Ultra numbers (default: {default_bench}).",
    )
    p.add_argument(
        "--hf-bin",
        default=DEFAULT_HF_BIN,
        help=f"Path to Hugging Face CLI binary (default: {DEFAULT_HF_BIN}).",
    )
    p.add_argument(
        "--hf-models-dir",
        type=Path,
        default=None,
        help="Optional directory with local upstream HF snapshots for LICENSE/NOTICE discovery.",
    )
    p.add_argument(
        "--revisions-json",
        type=Path,
        default=None,
        help="Optional JSON file mapping repo/upstream names to pinned upstream commit SHAs.",
    )
    p.add_argument(
        "--sha-cache",
        type=Path,
        default=None,
        help="Path to JSON SHA-256 cache file (default: <out-dir or artifacts-dir>/.sha256-cache.json).",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    selected = select_models(args.models, include_wave2=False)
    for m in selected:
        if m.wave > 1:
            print(
                f"[warn] '{m.id}' is a Wave {m.wave} MoE model (excluded from Wave 1 default).",
                file=sys.stderr,
            )

    artifacts_dir: Path = args.artifacts_dir
    out_root: Path = args.out_dir if args.out_dir is not None else artifacts_dir

    hf_models_dirs: list[Path] = []
    if args.hf_models_dir is not None:
        hf_models_dirs.append(args.hf_models_dir)
    for root in detect_repo_roots():
        hf_models_dirs.append(root / ".local" / "models" / "hf")
        hf_models_dirs.append(root / ".local" / "models")
    if env_hf_models := os.environ.get("AEGON_HF_MODELS_DIR"):
        hf_models_dirs.append(Path(env_hf_models))

    missing: list[str] = []
    if not artifacts_dir.is_dir():
        missing.append(f"artifacts directory does not exist: {artifacts_dir}")
    for entry in selected:
        repo_dir = artifacts_dir / entry.repo_name
        for _profile, fname in entry.files.items():
            fpath = repo_dir / fname
            if not fpath.is_file():
                missing.append(str(fpath))
        if entry.drafter is not None:
            for rel in (entry.drafter.config_relpath, entry.drafter.weights_relpath):
                dpath = repo_dir / rel
                if not dpath.is_file():
                    missing.append(str(dpath))

    if missing:
        print("ERROR: Missing required artifact(s); aborting before any generation or upload:", file=sys.stderr)
        for mpath in missing:
            print(f"  - {mpath}", file=sys.stderr)
        return 1

    bench_tables: dict[str, tuple[list[str], list[list[str]]]] = {}
    drafter_bench_tables: dict[str, tuple[list[str], list[list[str]]]] = {}
    for entry in selected:
        bench_tables[entry.id] = parse_benchmarks_for_model(args.bench_md, entry.benchmark)
        if entry.drafter_benchmark is not None:
            drafter_bench_tables[entry.id] = parse_benchmarks_for_model(
                args.bench_md, entry.drafter_benchmark
            )

    cache_path = args.sha_cache if args.sha_cache is not None else (out_root / ".sha256-cache.json")
    hash_cache = HashCache(cache_path)
    revisions = load_upstream_revisions(artifacts_dir, args.revisions_json)

    prepared: list[PreparedRepo] = []
    validation_errors: list[str] = []

    print(
        f"Validating {len(selected)} repo(s) from {artifacts_dir} "
        f"(org={args.org}, visibility={'private' if args.private else 'public'}, "
        f"smoke={'skip' if args.skip_smoke else f'vulkan:gpu{args.vk_device}'})..."
    )

    for entry in selected:
        full_repo_id = f"{args.org}/{entry.repo_name}"
        repo_dir = artifacts_dir / entry.repo_name
        out_repo_dir = out_root / entry.repo_name
        vfiles: list[ValidatedFile] = []
        repo_failed = False

        print(f"\n[{entry.id}] -> {full_repo_id}")

        for profile, fname in entry.files.items():
            fpath = repo_dir / fname
            try:
                hdr_info = validate_aegon_file(
                    path=fpath,
                    expected_arch_id=entry.expected_arch_id,
                    profile=profile,
                    expect_vision=entry.vision is not None,
                )
                size, sha256_hex, git_sha1 = hash_cache.hashes(fpath)
                smoke_snippet: str | None = None
                if not args.skip_smoke:
                    print(f"  smoke (GPU {args.vk_device}): {fname} ...", end=" ", flush=True)
                    smoke_snippet = run_gpu_smoke(args.aegon_cli, fpath, args.vk_device)
                    print(f"OK ({smoke_snippet!r})")
                else:
                    print(
                        f"  valid: {fname} ({human_bytes(size)}, arch={hdr_info.arch_name}, "
                        f"tensors={hdr_info.tensor_count}, vision={hdr_info.has_vision}, "
                        f"sha256={sha256_hex[:12]}...)"
                    )
                vfiles.append(
                    ValidatedFile(
                        relpath=fname,
                        local_path=fpath,
                        size=size,
                        sha256=sha256_hex,
                        git_blob_sha1=git_sha1,
                        kind="model",
                        profile=profile,
                        header_info=hdr_info,
                        smoke_snippet=smoke_snippet,
                    )
                )
            except Exception as exc:
                validation_errors.append(f"{entry.id}/{fname}: {exc}")
                repo_failed = True

        if entry.drafter is not None:
            cfg_path = repo_dir / entry.drafter.config_relpath
            wt_path = repo_dir / entry.drafter.weights_relpath
            try:
                validate_drafter_files(cfg_path, wt_path)
                cfg_size, cfg_sha, cfg_git = hash_cache.hashes(cfg_path)
                wt_size, wt_sha, wt_git = hash_cache.hashes(wt_path)
                print(
                    f"  valid drafter: {entry.drafter.config_relpath} ({cfg_size} B) + "
                    f"{entry.drafter.weights_relpath} ({human_bytes(wt_size)}, sha256={wt_sha[:12]}...)"
                )
                vfiles.append(
                    ValidatedFile(
                        relpath=entry.drafter.config_relpath,
                        local_path=cfg_path,
                        size=cfg_size,
                        sha256=cfg_sha,
                        git_blob_sha1=cfg_git,
                        kind="drafter_config",
                    )
                )
                vfiles.append(
                    ValidatedFile(
                        relpath=entry.drafter.weights_relpath,
                        local_path=wt_path,
                        size=wt_size,
                        sha256=wt_sha,
                        git_blob_sha1=wt_git,
                        kind="drafter_weights",
                    )
                )
            except Exception as exc:
                validation_errors.append(f"{entry.id}/drafter: {exc}")
                repo_failed = True

        if repo_failed:
            continue

        apache_template = Path(__file__).resolve().parent.parent / "hf_cards" / "LICENSE-APACHE-2.0"
        license_cache_dir = out_root / ".upstream-licenses"
        try:
            lic_src, lic_origin, notice_src = resolve_legal_files(
                entry=entry,
                hf_models_dirs=hf_models_dirs,
                hf_bin=args.hf_bin,
                license_cache_dir=license_cache_dir,
                apache_template_path=apache_template,
            )
        except Exception as exc:
            validation_errors.append(f"{entry.id}/LICENSE: {exc}")
            continue

        upstream_rev = (
            revisions.get(entry.repo_name)
            or revisions.get(entry.upstream_repo)
            or revisions.get(entry.id)
            or entry.upstream_revision
        )
        prepared.append(
            PreparedRepo(
                entry=entry,
                full_repo_id=full_repo_id,
                artifacts_repo_dir=repo_dir,
                out_repo_dir=out_repo_dir,
                validated_files=vfiles,
                upstream_revision=upstream_rev,
                license_src=lic_src,
                license_origin=lic_origin,
                notice_src=notice_src,
                generated_files=[],
            )
        )

    hash_cache.save()

    if validation_errors:
        print("\nERROR: Validation failed; aborting and uploading NOTHING:", file=sys.stderr)
        for err in validation_errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    for prep in prepared:
        prep.out_repo_dir.mkdir(parents=True, exist_ok=True)
        generated: list[tuple[str, Path]] = []

        has_license_file = False
        if prep.license_src is not None:
            lic_dst = prep.out_repo_dir / "LICENSE"
            if prep.license_src.resolve() != lic_dst.resolve():
                shutil.copyfile(prep.license_src, lic_dst)
            generated.append(("LICENSE", lic_dst))
            has_license_file = True

        has_notice_file = False
        if prep.notice_src is not None:
            notice_dst = prep.out_repo_dir / "NOTICE"
            if prep.notice_src.resolve() != notice_dst.resolve():
                shutil.copyfile(prep.notice_src, notice_dst)
            generated.append(("NOTICE", notice_dst))
            has_notice_file = True

        b_hdr, b_rows = bench_tables[prep.entry.id]
        db_hdr, db_rows = drafter_bench_tables.get(prep.entry.id, (None, None))
        readme_text = render_model_card(
            entry=prep.entry,
            full_repo_id=prep.full_repo_id,
            validated_files=prep.validated_files,
            bench_header=b_hdr,
            bench_rows=b_rows,
            has_license_file=has_license_file,
            license_origin=prep.license_origin,
            has_notice_file=has_notice_file,
            upstream_revision=prep.upstream_revision,
            drafter_bench_header=db_hdr,
            drafter_bench_rows=db_rows,
        )
        readme_path = prep.out_repo_dir / "README.md"
        readme_path.write_text(readme_text, encoding="utf-8")
        generated.append(("README.md", readme_path))

        manifest = build_manifest(
            entry=prep.entry,
            full_repo_id=prep.full_repo_id,
            validated_files=prep.validated_files,
            upstream_revision=prep.upstream_revision,
        )
        manifest_path = prep.out_repo_dir / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        generated.append(("manifest.json", manifest_path))

        prep.generated_files = generated

    if args.dry_run:
        print("\n=== DRY RUN: planned `hf` commands ===")
        for prep in prepared:
            create_cmd, upload_steps = build_repo_upload_plan(prep, args.hf_bin, args.private)
            print(f"\n# {prep.full_repo_id} (generated cards in {prep.out_repo_dir})")
            print(shlex.join(create_cmd))
            for _rel, _local, cmd in upload_steps:
                print(shlex.join(cmd))

        print("\n=== DRY RUN SUMMARY ===")
        summary_rows: list[list[str]] = []
        grand_total = 0
        for prep in prepared:
            repo_bytes = sum(vf.size for vf in prep.validated_files)
            grand_total += repo_bytes
            model_count = sum(1 for vf in prep.validated_files if vf.kind == "model")
            drafter_label = prep.entry.drafter.kind if prep.entry.drafter else "none"
            smoke_label = "skipped" if args.skip_smoke else f"PASS (GPU {args.vk_device})"
            lic_label = prep.entry.license.hf_id + (" + LICENSE" if prep.license_src else "")
            summary_rows.append(
                [
                    prep.full_repo_id,
                    "private" if args.private else "public",
                    str(model_count),
                    drafter_label,
                    "yes" if prep.entry.vision else "no",
                    human_bytes(repo_bytes),
                    lic_label,
                    smoke_label,
                ]
            )
        print(
            format_markdown_table(
                ["Repo", "Visibility", "Packs", "Drafter", "Vision", "Artifact Size", "License", "Smoke"],
                summary_rows,
            )
        )
        print(f"\nTotal artifact payload across {len(prepared)} repo(s): {human_bytes(grand_total)} ({grand_total:,} bytes)")
        return 0

    if not shutil.which(args.hf_bin) and not Path(args.hf_bin).is_file():
        print(f"ERROR: hf CLI not found at {args.hf_bin}", file=sys.stderr)
        return 1

    token = resolve_hf_token(args.hf_bin)
    if not token:
        print(
            "ERROR: No Hugging Face token found. Run `hf auth login` (or set HF_TOKEN) first.",
            file=sys.stderr,
        )
        return 1

    try:
        username, role = verify_hf_auth(token, args.org)
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(f"Authenticated to Hugging Face as '{username}' (org '{args.org}': {role}).")

    print("\n=== UPLOADING TO HUGGING FACE ===")
    for prep in prepared:
        print(f"\n>>> Publishing {prep.full_repo_id}")
        create_cmd, upload_steps = build_repo_upload_plan(prep, args.hf_bin, args.private)
        run_hf_cmd(create_cmd)

        remote_state = fetch_remote_repo_state(prep.full_repo_id, token)
        remote_files = remote_state.files if remote_state is not None else {}
        if remote_state is not None and remote_state.private is not None and remote_state.private != args.private:
            cur_vis = "private" if remote_state.private else "public"
            want_flag = "--private" if args.private else "--public"
            print(
                f"  [note] {prep.full_repo_id} already exists as {cur_vis} (`hf repos create` "
                f"preserves existing visibility). To change it, run:\n"
                f"         {shlex.join([args.hf_bin, 'repos', 'settings', prep.full_repo_id, '--type', 'model', want_flag])}"
            )

        local_meta: dict[str, tuple[int, str, str]] = {}
        for vf in prep.validated_files:
            local_meta[vf.relpath] = (vf.size, vf.sha256, vf.git_blob_sha1)
        for relpath, lpath in prep.generated_files:
            local_meta[relpath] = hash_cache.hashes(lpath)

        for relpath, _local_path, cmd in upload_steps:
            size, sha256_hex, git_sha1 = local_meta[relpath]
            if remote_matches_local(remote_files.get(relpath), size, sha256_hex, git_sha1):
                print(f"  [skip] {relpath} already matches remote ({size:,} B)")
                continue
            run_hf_cmd(cmd)

        print(f"  Verifying remote files on {prep.full_repo_id}...")
        verified = fetch_remote_repo_files(prep.full_repo_id, token)
        if verified is None:
            raise RuntimeError(f"Post-upload verification failed: {prep.full_repo_id} returned 404")

        verify_errors: list[str] = []
        for relpath, (size, sha256_hex, git_sha1) in local_meta.items():
            rinfo = verified.get(relpath)
            if rinfo is None:
                verify_errors.append(f"missing on remote: {relpath}")
            elif not remote_matches_local(rinfo, size, sha256_hex, git_sha1):
                verify_errors.append(
                    f"mismatch for {relpath}: local=({size} B, sha256={sha256_hex[:12]}..., "
                    f"blob={git_sha1[:12]}...) vs remote=({rinfo.size} B, "
                    f"lfs={rinfo.lfs_sha256}, blob={rinfo.blob_id})"
                )
        if verify_errors:
            print(f"ERROR: Remote verification failed for {prep.full_repo_id}:", file=sys.stderr)
            for verr in verify_errors:
                print(f"  - {verr}", file=sys.stderr)
            return 1
        print(f"  Verified {len(local_meta)}/{len(local_meta)} files on {prep.full_repo_id} OK.")

    hash_cache.save()
    print(f"\nPublished and verified {len(prepared)} repo(s) cleanly.")
    return 0
