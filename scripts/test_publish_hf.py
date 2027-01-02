#!/usr/bin/env python3

from __future__ import annotations

import json
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import publish_hf

SCRIPT_PATH = Path(__file__).resolve().parent / "publish-hf.py"
CATALOG_PATH = SCRIPT_PATH.parent.parent / "models.json"


def _load_catalog_by_id() -> dict[str, dict]:
    data = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    return {m["id"]: m for m in data["models"]}


def _parse_yaml_frontmatter(card: str) -> tuple[dict[str, str], list[str]]:
    lines = card.splitlines()
    assert lines[0] == "---"
    end = lines.index("---", 1)
    scalars: dict[str, str] = {}
    tags: list[str] = []
    in_tags = False
    for line in lines[1:end]:
        if line == "tags:":
            in_tags = True
            continue
        if in_tags:
            if line.startswith("  - "):
                tags.append(line[4:])
                continue
            in_tags = False
        key, value = line.split(": ", 1)
        scalars[key] = value
    return scalars, tags


def build_synthetic_aegon(
    path: Path,
    *,
    arch_id: int = 3,
    tensors: list[tuple[str, int, int, tuple[int, int, int, int], int, int, int]],
    total_size: int | None = None,
) -> Path:
    cfg_bytes = json.dumps({"arch": "qwen_moe"}).encode("utf-8")
    tok_bytes = b"{}"

    tensor_table_offset = publish_hf.HEADER_SIZE
    tbl_len = len(tensors) * publish_hf.TENSOR_ENTRY_SIZE
    config_offset = tensor_table_offset + tbl_len
    tokenizer_offset = config_offset + len(cfg_bytes)
    min_size = tokenizer_offset + len(tok_bytes)
    for _name, _dtype, _ndim, _shape, data_offset, data_size, _flags in tensors:
        min_size = max(min_size, data_offset + data_size)
    file_size = max(min_size, total_size or 0)

    buf = bytearray(file_size)
    buf[0:8] = publish_hf.AEGON_MAGIC
    struct.pack_into(
        "<IIQQQQQI",
        buf,
        8,
        publish_hf.AEGON_VERSION,
        arch_id,
        config_offset,
        len(cfg_bytes),
        tokenizer_offset,
        len(tok_bytes),
        tensor_table_offset,
        len(tensors),
    )
    for idx, (name, dtype_id, ndim, shape, data_offset, data_size, flags) in enumerate(tensors):
        off = tensor_table_offset + idx * publish_hf.TENSOR_ENTRY_SIZE
        nb = name.encode("utf-8")
        assert len(nb) <= 63
        buf[off : off + len(nb)] = nb
        struct.pack_into("<II", buf, off + 64, dtype_id, ndim)
        struct.pack_into("<4Q", buf, off + 72, *shape)
        struct.pack_into("<QQI", buf, off + 104, data_offset, data_size, flags)

    buf[config_offset : config_offset + len(cfg_bytes)] = cfg_bytes
    buf[tokenizer_offset : tokenizer_offset + len(tok_bytes)] = tok_bytes
    path.write_bytes(buf)
    return path


class PublishHfValidationTest(unittest.TestCase):
    def test_accepts_u16_and_expert_align_4k_moe_archive(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = build_synthetic_aegon(
                Path(tmp) / "qwen4-moe.aegon",
                arch_id=3,
                tensors=[
                    ("blk.0.exps_map", 8, 1, (4, 0, 0, 0), 8192, 128, 0),
                    (
                        "blk.0.exps_q2g64",
                        7,
                        2,
                        (2, 4096, 0, 0),
                        12288,
                        8192,
                        publish_hf.TENSOR_FLAG_EXPERT_ALIGN_4K | 6,
                    ),
                    (
                        "blk.0.exps_q3g32",
                        6,
                        2,
                        (2, 8192, 0, 0),
                        20480,
                        16384,
                        publish_hf.TENSOR_FLAG_EXPERT_ALIGN_4K,
                    ),
                    ("blk.0.attn_q.weight", 4, 2, (128, 128, 0, 0), 36864, 8192, 0),
                ],
            )
            info = publish_hf.validate_aegon_file(
                p,
                expected_arch_id=3,
                profile="q2_g64",
                expect_vision=False,
            )
            self.assertEqual(info.arch_name, "QwenMoE")
            self.assertEqual(info.tensor_count, 4)
            self.assertEqual(info.dtype_counts["U16"], 1)
            self.assertEqual(info.dtype_counts["Q2G64"], 1)
            self.assertEqual(info.dtype_counts["Q3G32"], 1)
            self.assertEqual(info.dtype_counts["Q4G32"], 1)

    def test_rejects_reserved_flag_bit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = build_synthetic_aegon(
                Path(tmp) / "bad-flag.aegon",
                tensors=[("blk.0.w", 4, 2, (64, 64, 0, 0), 8192, 4096, 0x20)],
            )
            with self.assertRaisesRegex(ValueError, "invalid flags"):
                publish_hf.validate_aegon_file(p, expected_arch_id=3, profile="q4", expect_vision=False)

    def test_rejects_invalid_hadamard_log2_with_expert_align_4k(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = build_synthetic_aegon(
                Path(tmp) / "bad-had.aegon",
                tensors=[
                    (
                        "blk.0.exps_q2g64",
                        7,
                        2,
                        (1, 4096, 0, 0),
                        8192,
                        4096,
                        publish_hf.TENSOR_FLAG_EXPERT_ALIGN_4K | 5,
                    )
                ],
            )
            with self.assertRaisesRegex(ValueError, "invalid flags"):
                publish_hf.validate_aegon_file(p, expected_arch_id=3, profile="q2_g64", expect_vision=False)

    def test_rejects_expert_align_4k_unaligned_offset(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = build_synthetic_aegon(
                Path(tmp) / "bad-off.aegon",
                tensors=[
                    (
                        "blk.0.exps_q2g64",
                        7,
                        2,
                        (1, 4096, 0, 0),
                        8192 + 128,
                        4096,
                        publish_hf.TENSOR_FLAG_EXPERT_ALIGN_4K,
                    )
                ],
            )
            with self.assertRaisesRegex(ValueError, "not 4096-aligned"):
                publish_hf.validate_aegon_file(p, expected_arch_id=3, profile="q2_g64", expect_vision=False)

    def test_rejects_expert_align_4k_unaligned_size(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = build_synthetic_aegon(
                Path(tmp) / "bad-sz.aegon",
                tensors=[
                    (
                        "blk.0.exps_q2g64",
                        7,
                        2,
                        (1, 4096, 0, 0),
                        8192,
                        4096 + 128,
                        publish_hf.TENSOR_FLAG_EXPERT_ALIGN_4K,
                    )
                ],
            )
            with self.assertRaisesRegex(ValueError, "not a 4096-multiple"):
                publish_hf.validate_aegon_file(p, expected_arch_id=3, profile="q2_g64", expect_vision=False)

    def test_rejects_expert_align_4k_unaligned_stride_or_size_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p1 = build_synthetic_aegon(
                Path(tmp) / "bad-stride.aegon",
                tensors=[
                    (
                        "blk.0.exps_q2g64",
                        7,
                        2,
                        (2, 2048, 0, 0),
                        8192,
                        4096,
                        publish_hf.TENSOR_FLAG_EXPERT_ALIGN_4K,
                    )
                ],
            )
            with self.assertRaisesRegex(ValueError, "expert stride"):
                publish_hf.validate_aegon_file(p1, expected_arch_id=3, profile="q2_g64", expect_vision=False)

            p2 = build_synthetic_aegon(
                Path(tmp) / "bad-prod.aegon",
                tensors=[
                    (
                        "blk.0.exps_q2g64",
                        7,
                        2,
                        (3, 4096, 0, 0),
                        8192,
                        8192,
                        publish_hf.TENSOR_FLAG_EXPERT_ALIGN_4K,
                    )
                ],
            )
            with self.assertRaisesRegex(ValueError, "n_experts"):
                publish_hf.validate_aegon_file(p2, expected_arch_id=3, profile="q2_g64", expect_vision=False)

    def test_rejects_unknown_dtype(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = build_synthetic_aegon(
                Path(tmp) / "bad-dtype.aegon",
                tensors=[("blk.0.w", 10, 1, (4, 0, 0, 0), 8192, 128, 0)],
            )
            with self.assertRaisesRegex(ValueError, "unknown dtype 10"):
                publish_hf.validate_aegon_file(p, expected_arch_id=3, profile="q4", expect_vision=False)

    def test_validates_fitq_1d_and_2d_exps_fitq(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p_ok_1d = build_synthetic_aegon(
                Path(tmp) / "fitq-1d.aegon",
                tensors=[
                    (
                        "blk.0.exps_fitq",
                        9,
                        1,
                        (8192, 0, 0, 0),
                        8192,
                        8192,
                        publish_hf.TENSOR_FLAG_EXPERT_ALIGN_4K,
                    ),
                    ("blk.0.attn_q.weight", 4, 2, (128, 128, 0, 0), 16384, 8192, 0),
                ],
            )
            info = publish_hf.validate_aegon_file(
                p_ok_1d, expected_arch_id=3, profile="q4", expect_vision=False
            )
            self.assertEqual(info.dtype_counts["Fitq"], 1)

            p_bad_1d_len = build_synthetic_aegon(
                Path(tmp) / "fitq-1d-bad-len.aegon",
                tensors=[
                    (
                        "blk.0.exps_fitq",
                        9,
                        1,
                        (4096, 0, 0, 0),
                        8192,
                        8192,
                        publish_hf.TENSOR_FLAG_EXPERT_ALIGN_4K,
                    )
                ],
            )
            with self.assertRaisesRegex(ValueError, "1D data_size"):
                publish_hf.validate_aegon_file(
                    p_bad_1d_len, expected_arch_id=3, profile="q2_g64", expect_vision=False
                )

            p_bad_1d_flag = build_synthetic_aegon(
                Path(tmp) / "fitq-1d-no-flag.aegon",
                tensors=[("blk.0.exps_fitq", 9, 1, (8192, 0, 0, 0), 8192, 8192, 0)],
            )
            with self.assertRaisesRegex(ValueError, "requires EXPERT_ALIGN_4K"):
                publish_hf.validate_aegon_file(
                    p_bad_1d_flag, expected_arch_id=3, profile="q2_g64", expect_vision=False
                )

            p_bad_2d_stride = build_synthetic_aegon(
                Path(tmp) / "fitq-2d-bad-stride.aegon",
                tensors=[
                    (
                        "blk.0.exps_fitq",
                        9,
                        2,
                        (2, 2048, 0, 0),
                        8192,
                        4096,
                        publish_hf.TENSOR_FLAG_EXPERT_ALIGN_4K,
                    )
                ],
            )
            with self.assertRaisesRegex(ValueError, "expert stride"):
                publish_hf.validate_aegon_file(
                    p_bad_2d_stride, expected_arch_id=3, profile="q2_g64", expect_vision=False
                )

            p_bad_2d_prod = build_synthetic_aegon(
                Path(tmp) / "fitq-2d-bad-prod.aegon",
                tensors=[
                    (
                        "blk.0.exps_fitq",
                        9,
                        2,
                        (3, 4096, 0, 0),
                        8192,
                        8192,
                        publish_hf.TENSOR_FLAG_EXPERT_ALIGN_4K,
                    )
                ],
            )
            with self.assertRaisesRegex(ValueError, "n_experts"):
                publish_hf.validate_aegon_file(
                    p_bad_2d_prod, expected_arch_id=3, profile="q2_g64", expect_vision=False
                )

            p_bad_dtype = build_synthetic_aegon(
                Path(tmp) / "fitq-bad-dtype.aegon",
                tensors=[
                    (
                        "blk.0.exps_fitq",
                        4,
                        1,
                        (8192, 0, 0, 0),
                        8192,
                        8192,
                        publish_hf.TENSOR_FLAG_EXPERT_ALIGN_4K,
                    )
                ],
            )
            with self.assertRaisesRegex(ValueError, "expected Fitq"):
                publish_hf.validate_aegon_file(
                    p_bad_dtype, expected_arch_id=3, profile="q4", expect_vision=False
                )

    def test_select_models_defaults_to_all_19_and_matches_catalog(self) -> None:
        all_models = publish_hf.select_models()
        self.assertEqual(len(all_models), 19)
        self.assertEqual(all_models, list(publish_hf.MODEL_REGISTRY))

        catalog = _load_catalog_by_id()
        self.assertEqual(set(catalog), {m.id for m in all_models})

        for entry in all_models:
            model = catalog[entry.id]
            self.assertEqual(entry.tier, model["tier"], entry.id)
            self.assertEqual(entry.family, model["family"], entry.id)
            self.assertEqual(entry.min_ram_gb, model["minRamGb"], entry.id)
            self.assertEqual(entry.is_moe, model["isMoE"], entry.id)
            self.assertEqual(entry.supports_loops, model["supportsLoops"], entry.id)
            self.assertEqual(entry.vision is not None, model["hasVision"], entry.id)
            self.assertEqual(entry.backends == ("vulkan",), model["vulkanOnly"], entry.id)
            self.assertEqual(list(entry.former_file_names), model.get("formerFileNames", []), entry.id)
            drafter = model.get("drafter")
            if drafter is None:
                self.assertIsNone(entry.drafter, entry.id)
            else:
                assert entry.drafter is not None
                self.assertEqual(entry.drafter.kind, drafter["kind"], entry.id)
                self.assertEqual(
                    [entry.drafter.config_relpath, entry.drafter.weights_relpath],
                    [f"{drafter['dirName']}/{f['name']}" for f in drafter["files"]],
                    entry.id,
                )

    def test_all_16_model_cards_are_uniform_concise_and_clean(self) -> None:
        catalog = _load_catalog_by_id()
        forbidden = (
            "hybrid",
            "github.com/azaeldrm/aegon",
            "benchmarks.md",
            "wave 1",
            "wave 2",
            "aegon-cli",
            "qwen3_5",
            "§",
        )
        vision_count = 0
        text_count = 0
        for entry in publish_hf.MODEL_REGISTRY:
            model = catalog[entry.id]
            vfiles = publish_hf.validated_files_from_catalog(entry, model)
            card = publish_hf.render_model_card(
                entry=entry,
                full_repo_id=f"{publish_hf.DEFAULT_ORG}/{entry.repo_name}",
                validated_files=vfiles,
                has_license_file=entry.has_upstream_license_file or entry.license.hf_id == "apache-2.0",
                has_notice_file=False,
                upstream_revision=entry.upstream_revision,
            )
            line_count = len(card.splitlines())
            self.assertGreaterEqual(line_count, 35, f"{entry.id}: {line_count} lines")
            self.assertLessEqual(line_count, 55, f"{entry.id}: {line_count} lines")

            expected_title = f"# {publish_hf.clean_model_name(entry.display_name)} — Tier {entry.tier} (Aegon)"
            self.assertIn(expected_title, card.splitlines(), entry.id)

            scalars, tags = _parse_yaml_frontmatter(card)
            if entry.vision is not None:
                self.assertEqual(scalars["pipeline_tag"], "image-text-to-text", entry.id)
                vision_count += 1
            else:
                self.assertEqual(scalars["pipeline_tag"], "text-generation", entry.id)
                text_count += 1

            lower_card = card.lower()
            for term in forbidden:
                self.assertNotIn(term, lower_card, f"{entry.id} contains {term!r}")

            self.assertIn("https://aegoninfer.dev", card, entry.id)
            self.assertIn("manifest.json", card, entry.id)

            quant_tag = next(iter(entry.files))
            for required in (
                "aegon",
                "on-device",
                "android",
                "quantized",
                "cpu",
                "vulkan",
                quant_tag,
                f"tier-{entry.tier.lower()}",
            ):
                self.assertIn(required, tags, f"{entry.id} missing tag {required!r}")

            if entry.family == "qwen35":
                self.assertIn("qwen3.5", tags, entry.id)
            if entry.repo_name == "Granite-4.2-8B-L-aegon":
                self.assertNotIn("hexagon", tags, entry.id)
            else:
                self.assertIn("hexagon", tags, entry.id)
            self.assertEqual("vision" in tags, entry.vision is not None, entry.id)
            self.assertEqual("moe" in tags, entry.is_moe, entry.id)
            self.assertEqual("looped" in tags, entry.supports_loops, entry.id)
            self.assertEqual("speculative" in tags, entry.drafter is not None, entry.id)

        self.assertEqual(vision_count, sum(1 for m in catalog.values() if m["hasVision"]))
        self.assertEqual(text_count, sum(1 for m in catalog.values() if not m["hasVision"]))

    def test_granite_3b_dflash_drafter_documented_in_card_and_manifest(self) -> None:
        entry = publish_hf.select_models(["granite-4.2-3b"])[0]
        model = _load_catalog_by_id()["granite-4.2-3b"]
        vfiles = publish_hf.validated_files_from_catalog(entry, model)
        cfg_meta, wt_meta = model["drafter"]["files"]

        card = publish_hf.render_model_card(
            entry=entry,
            full_repo_id=f"{publish_hf.DEFAULT_ORG}/{entry.repo_name}",
            validated_files=vfiles,
            has_license_file=True,
            has_notice_file=False,
            upstream_revision=entry.upstream_revision,
        )
        for expected in (
            "drafter/config.json",
            "drafter/model.safetensors",
            str(cfg_meta["sizeBytes"]),
            cfg_meta["sha256"],
            str(wt_meta["sizeBytes"]),
            wt_meta["sha256"],
            "intel-ai/granite-4.2-3b-speculator.dflash",
        ):
            self.assertIn(expected, card)

        manifest = publish_hf.build_manifest(
            entry=entry,
            full_repo_id=f"{publish_hf.DEFAULT_ORG}/{entry.repo_name}",
            validated_files=vfiles,
            upstream_revision=entry.upstream_revision,
        )
        self.assertEqual(
            manifest["drafter"],
            {
                "kind": "dflash",
                "dir": "drafter",
                "upstream_repo": "intel-ai/granite-4.2-3b-speculator.dflash",
                "config": "drafter/config.json",
                "weights": "drafter/model.safetensors",
            },
        )
        by_path = {f["path"]: f for f in manifest["files"]}
        self.assertEqual(by_path["drafter/config.json"]["bytes"], cfg_meta["sizeBytes"])
        self.assertEqual(by_path["drafter/config.json"]["sha256"], cfg_meta["sha256"])
        self.assertEqual(by_path["drafter/model.safetensors"]["bytes"], wt_meta["sizeBytes"])
        self.assertEqual(by_path["drafter/model.safetensors"]["sha256"], wt_meta["sha256"])

    def test_sibling_links_are_exact_case_and_bidirectional(self) -> None:
        by_repo = {m.repo_name: m for m in publish_hf.MODEL_REGISTRY}
        catalog = _load_catalog_by_id()
        pair_edges = 0
        for entry in publish_hf.MODEL_REGISTRY:
            vfiles = publish_hf.validated_files_from_catalog(entry, catalog[entry.id])
            card = publish_hf.render_model_card(
                entry=entry,
                full_repo_id=f"{publish_hf.DEFAULT_ORG}/{entry.repo_name}",
                validated_files=vfiles,
                has_license_file=True,
                has_notice_file=False,
                upstream_revision=entry.upstream_revision,
            )
            for sib in entry.siblings:
                self.assertIn(sib.repo_name, by_repo, f"{entry.id} -> {sib.repo_name}")
                target = by_repo[sib.repo_name]
                self.assertEqual(sib.tier, target.tier, f"{entry.id} -> {sib.repo_name}")
                self.assertIn(
                    entry.repo_name,
                    [s.repo_name for s in target.siblings],
                    f"{entry.id} <-> {target.id} not symmetric",
                )
                self.assertIn(
                    f"https://huggingface.co/AegonInfer/{sib.repo_name}",
                    card,
                    f"{entry.id} card missing sibling link",
                )
                pair_edges += 1
        self.assertGreaterEqual(pair_edges, 12)
        self.assertEqual(pair_edges % 2, 0)

    def test_all_19_manifests_have_rich_schema_and_exact_catalog_hashes(self) -> None:
        catalog = _load_catalog_by_id()
        required_keys = {
            "schema",
            "repo",
            "tier",
            "family",
            "min_ram_gb",
            "is_moe",
            "supports_loops",
            "vision",
            "backends",
            "upstream",
            "files",
            "drafter",
            "generated_by",
        }
        for entry in publish_hf.MODEL_REGISTRY:
            model = catalog[entry.id]
            vfiles = publish_hf.validated_files_from_catalog(entry, model)
            manifest = publish_hf.build_manifest(
                entry=entry,
                full_repo_id=f"{publish_hf.DEFAULT_ORG}/{entry.repo_name}",
                validated_files=vfiles,
                upstream_revision=entry.upstream_revision,
            )
            expected_keys = set(required_keys)
            if entry.former_file_names:
                expected_keys.add("former_file_names")
            self.assertEqual(set(manifest), expected_keys, entry.id)
            if entry.former_file_names:
                self.assertEqual(manifest["former_file_names"], list(entry.former_file_names), entry.id)
            self.assertEqual(manifest["schema"], 1, entry.id)
            self.assertEqual(manifest["repo"], model["repo"], entry.id)
            self.assertEqual(manifest["tier"], model["tier"], entry.id)
            self.assertEqual(manifest["family"], model["family"], entry.id)
            self.assertEqual(manifest["min_ram_gb"], model["minRamGb"], entry.id)
            self.assertEqual(manifest["is_moe"], model["isMoE"], entry.id)
            self.assertEqual(manifest["supports_loops"], model["supportsLoops"], entry.id)
            self.assertEqual(manifest["vision"], model["hasVision"], entry.id)
            self.assertNotIn("hybrid", manifest["backends"], entry.id)
            if entry.repo_name == "Granite-4.2-8B-L-aegon":
                self.assertEqual(manifest["backends"], ["vulkan", "cpu"], entry.id)
            else:
                self.assertEqual(manifest["backends"], ["hexagon", "vulkan", "cpu"], entry.id)

            by_path = {f["path"]: f for f in manifest["files"]}
            self.assertEqual(by_path[model["fileName"]]["bytes"], model["sizeBytes"], entry.id)
            self.assertEqual(by_path[model["fileName"]]["sha256"], model["sha256"], entry.id)
            drafter = model.get("drafter")
            if drafter is not None:
                for df in drafter["files"]:
                    rel = f"{drafter['dirName']}/{df['name']}"
                    self.assertEqual(by_path[rel]["bytes"], df["sizeBytes"], entry.id)
                    self.assertEqual(by_path[rel]["sha256"], df["sha256"], entry.id)

    def test_upload_order_is_metadata_then_drafter_then_models_and_defaults_private(self) -> None:
        entry = publish_hf.select_models(["lfm3-1.7b"])[0]
        vfiles = [
            publish_hf.ValidatedFile(
                relpath="LFM3-1.7B-XS.aegon",
                local_path=Path("/tmp/LFM3-1.7B-XS.aegon"),
                size=100,
                sha256="a" * 64,
                git_blob_sha1="0" * 40,
                kind="model",
                profile="q4",
            ),
            publish_hf.ValidatedFile(
                relpath="drafter/config.json",
                local_path=Path("/tmp/drafter/config.json"),
                size=10,
                sha256="b" * 64,
                git_blob_sha1="1" * 40,
                kind="drafter_config",
            ),
            publish_hf.ValidatedFile(
                relpath="drafter/model.safetensors",
                local_path=Path("/tmp/drafter/model.safetensors"),
                size=20,
                sha256="c" * 64,
                git_blob_sha1="2" * 40,
                kind="drafter_weights",
            ),
        ]
        prep = publish_hf.PreparedRepo(
            entry=entry,
            full_repo_id="AegonInfer/LFM3-1.7B-XS-aegon",
            artifacts_repo_dir=Path("/tmp/in"),
            out_repo_dir=Path("/tmp/out"),
            validated_files=vfiles,
            upstream_revision=entry.upstream_revision,
            license_src=None,
            license_origin=None,
            notice_src=None,
            generated_files=[
                ("LICENSE", Path("/tmp/out/LICENSE")),
                ("README.md", Path("/tmp/out/README.md")),
                ("manifest.json", Path("/tmp/out/manifest.json")),
            ],
        )
        create_cmd, steps = publish_hf.build_repo_upload_plan(prep, "hf", private=True)
        self.assertIn("--private", create_cmd)
        self.assertEqual(
            [rel for rel, _, _ in steps],
            [
                "LICENSE",
                "README.md",
                "manifest.json",
                "drafter/config.json",
                "drafter/model.safetensors",
                "LFM3-1.7B-XS.aegon",
            ],
        )

    def test_gpu_smoke_forces_vulkan_greedy_and_never_uses_cpu(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cli = Path(tmp) / "aegon-cli"
            cli.write_text("", encoding="utf-8")
            model = Path(tmp) / "model.aegon"
            model.write_bytes(b"")
            captured: dict[str, object] = {}

            def fake_run(cmd, env=None, **kwargs):
                captured["cmd"] = list(cmd)
                captured["env"] = dict(env or {})
                return subprocess.CompletedProcess(cmd, 0, stdout="The capital of France is Paris.\n", stderr="")

            with mock.patch.object(publish_hf.subprocess, "run", side_effect=fake_run):
                out = publish_hf.run_gpu_smoke(cli, model, vk_device=1)
            self.assertIn("Paris", out)
            cmd = captured["cmd"]
            assert isinstance(cmd, list)
            backend_idx = cmd.index("--backend")
            self.assertEqual(cmd[backend_idx + 1], "vulkan")
            temp_idx = cmd.index("--temp")
            self.assertEqual(cmd[temp_idx + 1], "0")
            self.assertNotIn("cpu", cmd)
            env = captured["env"]
            assert isinstance(env, dict)
            self.assertEqual(env["AEGON_VK_DEVICE"], "1")

    def test_resolve_legal_files_allows_external_other_license_link(self) -> None:
        entry = publish_hf.select_models(["nemotron-dory2.0-4b"])[0]
        with tempfile.TemporaryDirectory() as tmp:
            lic_path, origin, notice_path = publish_hf.resolve_legal_files(
                entry,
                hf_models_dirs=[Path(tmp)],
                license_cache_dir=Path(tmp) / "cache",
                apache_template_path=Path(tmp) / "APACHE",
                hf_bin="hf",
            )
            self.assertIsNone(lic_path)
            self.assertEqual(origin, "external_link")
            self.assertIsNone(notice_path)


if __name__ == "__main__":
    unittest.main()
