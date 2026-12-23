"""Pack parsing in calibrate-q4.py (the GPTQ part needs torch and a GPU, so it is not covered here)."""

import importlib.util
import struct
import tempfile
import unittest
from pathlib import Path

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


if __name__ == "__main__":
    unittest.main()
