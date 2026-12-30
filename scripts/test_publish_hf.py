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

    def test_lfm3_dspark_registry_manifest_and_section_t_card(self) -> None:
        entry = publish_hf.select_models(["lfm3-1.7b"], include_wave2=False)[0]
        self.assertIsNotNone(entry.drafter)
        assert entry.drafter is not None
        self.assertEqual(entry.drafter.kind, "lfm3_dspark")
        self.assertEqual(entry.drafter.config_relpath, "drafter/config.json")
        self.assertEqual(entry.drafter.weights_relpath, "drafter/model.safetensors")
        self.assertEqual(entry.drafter.upstream_repo, "LiquidAI/LFM3-1.7B-DSpark")
        self.assertIsNotNone(entry.drafter_benchmark)
        assert entry.drafter_benchmark is not None
        self.assertEqual(entry.drafter_benchmark.section_kind, "t1")

        bench_md = SCRIPT_PATH.parent.parent / "BENCHMARKS.md"
        o1_hdr, o1_rows = publish_hf.parse_benchmarks_for_model(bench_md, entry.benchmark)
        t1_hdr, t1_rows = publish_hf.parse_benchmarks_for_model(bench_md, entry.drafter_benchmark)
        self.assertEqual([r[0] for r in o1_rows], ["Vulkan", "Hexagon"])
        self.assertGreaterEqual(len(t1_rows), 10)
        self.assertIn("DSpark", t1_hdr)

        catalog = json.loads((SCRIPT_PATH.parent.parent / "models.json").read_text(encoding="utf-8"))
        model = next(m for m in catalog["models"] if m["id"] == "lfm3-1.7b")
        config, weights = model["drafter"]["files"]
        vfiles = [
            publish_hf.ValidatedFile(
                relpath="LFM3-1.7B-S.aegon",
                local_path=Path("LFM3-1.7B-S.aegon"),
                size=model["sizeBytes"],
                sha256=model["sha256"],
                git_blob_sha1="0" * 40,
                kind="model",
                profile="q4",
            ),
            publish_hf.ValidatedFile(
                relpath="drafter/config.json",
                local_path=Path("drafter/config.json"),
                size=config["sizeBytes"],
                sha256=config["sha256"],
                git_blob_sha1="1" * 40,
                kind="drafter_config",
            ),
            publish_hf.ValidatedFile(
                relpath="drafter/model.safetensors",
                local_path=Path("drafter/model.safetensors"),
                size=weights["sizeBytes"],
                sha256=weights["sha256"],
                git_blob_sha1="2" * 40,
                kind="drafter_weights",
            ),
        ]
        manifest = publish_hf.build_manifest(
            entry=entry,
            full_repo_id="AegonInfer/LFM3-1.7B-S-aegon",
            validated_files=vfiles,
            upstream_revision=entry.upstream_revision,
        )
        self.assertEqual(
            manifest["drafter"],
            {
                "kind": "lfm3_dspark",
                "dir": "drafter",
                "upstream_repo": "LiquidAI/LFM3-1.7B-DSpark",
                "config": "drafter/config.json",
                "weights": "drafter/model.safetensors",
            },
        )
        self.assertEqual(len(manifest["files"]), 3)

        card = publish_hf.render_model_card(
            entry=entry,
            full_repo_id="AegonInfer/LFM3-1.7B-S-aegon",
            validated_files=vfiles,
            bench_header=o1_hdr,
            bench_rows=o1_rows,
            has_license_file=True,
            license_origin="upstream",
            has_notice_file=False,
            upstream_revision=entry.upstream_revision,
            drafter_bench_header=t1_hdr,
            drafter_bench_rows=t1_rows,
        )
        self.assertIn("LiquidAI/LFM3-1.7B-DSpark", card)
        self.assertIn("lfm3_dspark", card)
        self.assertIn("BENCHMARKS.md` §T1", card)
        self.assertIn("3.38×", card)
        self.assertIn("+344 MiB", card)
        self.assertIn("skipping it on Hexagon to save", card)

    def test_cards_never_quote_the_retired_hybrid_backend(self) -> None:
        bench_md = SCRIPT_PATH.parent.parent / "BENCHMARKS.md"
        for entry in publish_hf.MODEL_REGISTRY:
            header, rows = publish_hf.parse_benchmarks_for_model(bench_md, entry.benchmark)
            self.assertTrue(rows, entry.id)
            self.assertNotIn("Handoff", header)
            self.assertNotIn("Hybrid", str(rows), entry.id)
            self.assertNotIn("hybrid", entry.backends)

    def test_upload_order_is_metadata_then_drafter_then_models_and_defaults_private(self) -> None:
        entry = publish_hf.select_models(["lfm3-1.7b"], include_wave2=False)[0]
        vfiles = [
            publish_hf.ValidatedFile(
                relpath="LFM3-1.7B-S.aegon",
                local_path=Path("/tmp/LFM3-1.7B-S.aegon"),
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
            full_repo_id="AegonInfer/LFM3-1.7B-S-aegon",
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
                "LFM3-1.7B-S.aegon",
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
        entry = publish_hf.select_models(["nemotron-dory2.0-4b"], include_wave2=True)[0]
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
