"""Pack parsing in calibrate-q4.py (the GPTQ part needs torch and a GPU, so it is not covered here)."""

import contextlib
import importlib.util
import io
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

spec = importlib.util.spec_from_file_location("calibrate_q4", Path(__file__).with_name("calibrate-q4.py"))
cal = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cal)


def entry(name: str, dtype: int, shape: tuple[int, ...], offset: int, size: int, flags: int = 0) -> bytes:
    dims = tuple(shape) + (0,) * (4 - len(shape))
    head = name.encode().ljust(64, b"\0") + struct.pack("<II4Q", dtype, len(shape), *dims)
    return (head + struct.pack("<QQI", offset, size, flags)).ljust(cal.ENTRY_SIZE, b"\0")


class ReadTable(unittest.TestCase):
    def test_only_plain_2d_q4_matrices_are_listed(self) -> None:
        rows = [
            entry("blk.0.attn_q.weight", 4, (4, 64), 8192, 160),
            entry("blk.0.ffn_up.weight", 4, (4, 64), 8448, 160, flags=6),  # Hadamard-rotated
            entry("blk.0.ffn_gate.weight", 6, (4, 64), 8704, 160),  # Q3_G32
            entry("output_norm.weight", 0, (64,), 8960, 256),
        ]
        header = cal.MAGIC.ljust(48, b"\0") + struct.pack("<QI", cal.HEADER_SIZE, len(rows))
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "x.aegon"
            path.write_bytes(header.ljust(cal.HEADER_SIZE, b"\0") + b"".join(rows))
            self.assertEqual(cal.read_q4_table(path), {"blk.0.attn_q.weight": (4, 64, 8192, 160)})
            path.write_bytes(b"GGUF".ljust(cal.HEADER_SIZE, b"\0"))
            with self.assertRaises(SystemExit):
                cal.read_q4_table(path)

    def test_scales_start_on_a_128_byte_boundary(self) -> None:
        self.assertEqual(cal.scales_offset(4, 64), 128)
        self.assertEqual(cal.scales_offset(5, 64), 256)

    def test_names_follow_the_architecture(self) -> None:
        self.assertEqual(cal.pack_name("model.layers.3.mlp.up_proj"), "blk.3.ffn_up.weight")
        self.assertEqual(cal.pack_name("model.language_model.layers.3.mlp.up_proj", True), "l3.up")
        self.assertEqual(cal.pack_name("model.language_model.layers.3.per_layer_input_gate", True), "l3.ple_gate")
        self.assertEqual(cal.pack_name("model.language_model.per_layer_model_projection", True), "ple_model_proj")
        self.assertIsNone(cal.pack_name("model.vision_tower.encoder.layers.3.mlp.up_proj", True))
        self.assertIsNone(cal.pack_name("model.language_model.layers.3.input_layernorm", True))

    def test_matrices_with_the_same_input_share_statistics(self) -> None:
        keys = {"blk.3.attn_v.weight": "blk.3.attn_q.weight", "l3.up": "l3.gate", "l3.down": "l3.down"}
        for target, key in (keys | {"output.weight": "output.weight", "ple_model_proj": "ple_model_proj"}).items():
            self.assertEqual(cal.hessian_key(target), key)

    def test_statistics_are_split_into_passes_that_fit(self) -> None:
        self.assertEqual(cal.split_passes({"a": 4, "b": 4, "c": 3, "d": 20, "e": 1}, 8), [["a", "b"], ["c"], ["d"], ["e"]])

    def test_help_does_not_depend_on_module_docstring(self) -> None:
        buf = io.StringIO()
        with mock.patch.object(cal, "__doc__", None), mock.patch.object(sys, "argv", ["calibrate-q4.py", "--help"]):
            with contextlib.redirect_stdout(buf):
                with self.assertRaises(SystemExit) as ctx:
                    cal.main()
        self.assertEqual(ctx.exception.code, 0)
        self.assertIn(cal.DESCRIPTION.strip(), buf.getvalue())


if __name__ == "__main__":
    unittest.main()
