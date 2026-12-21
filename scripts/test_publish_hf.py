#!/usr/bin/env python3
"""Unit tests for scripts/publish-hf.py `.aegon` header/tensor validation."""

from __future__ import annotations

import importlib.util
import json
import struct
import tempfile
import unittest
from pathlib import Path

SCRIPT_PATH = Path(__file__).resolve().parent / "publish-hf.py"


def load_publish_hf():
    spec = importlib.util.spec_from_file_location("publish_hf", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    import sys

    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


publish_hf = load_publish_hf()


def build_synthetic_aegon(
    path: Path,
    *,
    arch_id: int = 3,
    tensors: list[tuple[str, int, int, tuple[int, int, int, int], int, int, int]],
    total_size: int | None = None,
) -> Path:
    """Write a minimal valid `.aegon` v1 file with custom TensorEntry records."""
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
                    # Mixed expert routing map stored as DType::U16 (8)
                    ("blk.0.exps_map", 8, 1, (4, 0, 0, 0), 8192, 128, 0),
                    # 4 KiB-aligned Q2G64 experts with Hadamard B=64 (log2=6) + EXPERT_ALIGN_4K (0x10)
                    (
                        "blk.0.exps_q2g64",
                        7,
                        2,
                        (2, 4096, 0, 0),
                        12288,
                        8192,
                        publish_hf.TENSOR_FLAG_EXPERT_ALIGN_4K | 6,
                    ),
                    # 4 KiB-aligned Q3G32 experts with EXPERT_ALIGN_4K only
                    (
                        "blk.0.exps_q3g32",
                        6,
                        2,
                        (2, 8192, 0, 0),
                        20480,
                        16384,
                        publish_hf.TENSOR_FLAG_EXPERT_ALIGN_4K,
                    ),
                    # Regular Q4G32 trunk weight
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
                tensors=[("blk.0.w", 9, 1, (4, 0, 0, 0), 8192, 128, 0)],
            )
            with self.assertRaisesRegex(ValueError, "unknown dtype 9"):
                publish_hf.validate_aegon_file(p, expected_arch_id=3, profile="q4", expect_vision=False)


if __name__ == "__main__":
    unittest.main()
