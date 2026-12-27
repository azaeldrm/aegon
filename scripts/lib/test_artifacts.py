from __future__ import annotations

import io
import struct
import zipfile
from pathlib import Path


def make_elf32(e_machine: int = 164, extra_bytes: bytes = b"") -> bytes:
    hdr = bytearray(52)
    hdr[0:4] = b"\x7fELF"
    hdr[4] = 1
    hdr[5] = 1
    hdr[6] = 1
    struct.pack_into("<HH", hdr, 16, 3, e_machine)
    return bytes(hdr) + extra_bytes


def make_elf32_hexagon(*, e_machine: int = 164, e_type: int = 3, payload: bytes = b"") -> bytes:
    buf = bytearray(64 + len(payload))
    buf[0:4] = b"\x7fELF"
    buf[4] = 1
    buf[5] = 1
    buf[6] = 1
    struct.pack_into("<HHI", buf, 16, e_type, e_machine, 1)
    if payload:
        buf[64:] = payload
    return bytes(buf)


def make_elf64(
    e_machine: int,
    *,
    soname: str | None = None,
    needed: tuple[str, ...] = (),
    exports: tuple[str, ...] = (),
    pt_load_aligns: tuple[int, ...] = (16384, 16384),
    extra_bytes: bytes = b"",
) -> bytes:
    dynstr = bytearray(b"\x00")
    str_offsets: dict[str, int] = {}

    def add_str(s: str) -> int:
        if s not in str_offsets:
            str_offsets[s] = len(dynstr)
            dynstr.extend(s.encode("utf-8") + b"\x00")
        return str_offsets[s]

    dyn_entries: list[tuple[int, int]] = []
    if soname is not None:
        dyn_entries.append((14, add_str(soname)))
    for dep in needed:
        dyn_entries.append((1, add_str(dep)))
    dyn_entries.append((0, 0))
    dynamic_bytes = b"".join(struct.pack("<qQ", tag, val) for tag, val in dyn_entries)

    dynsym_parts = [struct.pack("<IBBHQQ", 0, 0, 0, 0, 0, 0)]
    for sym in exports:
        st_name = add_str(sym)
        st_info = (1 << 4) | 2
        dynsym_parts.append(struct.pack("<IBBHQQ", st_name, st_info, 0, 1, 0x1000, 16))
    dynsym_bytes = b"".join(dynsym_parts)

    e_ehsize = 64
    e_phentsize = 56
    e_phnum = len(pt_load_aligns)
    e_phoff = e_ehsize if e_phnum > 0 else 0

    buf = bytearray(e_ehsize + e_phnum * e_phentsize)

    def append_aligned(blob: bytes, align: int = 8) -> int:
        pad = (-len(buf)) % align
        if pad:
            buf.extend(b"\x00" * pad)
        off = len(buf)
        buf.extend(blob)
        return off

    dynstr_off = append_aligned(bytes(dynstr), 1)
    dynamic_off = append_aligned(dynamic_bytes, 8)
    dynsym_off = append_aligned(dynsym_bytes, 8)
    if extra_bytes:
        append_aligned(extra_bytes, 1)

    e_shentsize = 64
    e_shnum = 4
    pad = (-len(buf)) % 8
    if pad:
        buf.extend(b"\x00" * pad)
    e_shoff = len(buf)
    buf.extend(b"\x00" * (e_shnum * e_shentsize))

    buf[0:4] = b"\x7fELF"
    buf[4] = 2
    buf[5] = 1
    buf[6] = 1
    struct.pack_into("<HHI", buf, 16, 3, e_machine, 1)
    struct.pack_into("<QQQ", buf, 24, 0, e_phoff, e_shoff)
    struct.pack_into("<IHHHHHH", buf, 48, 0, e_ehsize, e_phentsize, e_phnum, e_shentsize, e_shnum, 0)

    for idx, align in enumerate(pt_load_aligns):
        off = e_phoff + idx * e_phentsize
        struct.pack_into("<IIQQQQQQ", buf, off, 1, 5, 0, 0x10000 * (idx + 1), 0, len(buf), len(buf), align)

    def write_shdr(index: int, sh_type: int, sh_offset: int, sh_size: int, sh_link: int, sh_entsize: int) -> None:
        off = e_shoff + index * e_shentsize
        struct.pack_into(
            "<IIQQQQIIQQ",
            buf,
            off,
            0,
            sh_type,
            0,
            0,
            sh_offset,
            sh_size,
            sh_link,
            0,
            8,
            sh_entsize,
        )

    write_shdr(1, 3, dynstr_off, len(dynstr), 0, 0)
    write_shdr(2, 6, dynamic_off, len(dynamic_bytes), 1, 16)
    write_shdr(3, 11, dynsym_off, len(dynsym_bytes), 1, 24)
    return bytes(buf)


def make_minimal_elf64(
    *,
    e_machine: int,
    e_type: int = 3,
    p_align: int = 16384,
    payload: bytes = b"",
) -> bytes:
    phoff = 64
    phentsize = 56
    phnum = 1
    header_end = phoff + phentsize * phnum
    total_size = header_end + len(payload)

    buf = bytearray(total_size)
    buf[0:4] = b"\x7fELF"
    buf[4] = 2
    buf[5] = 1
    buf[6] = 1
    struct.pack_into("<HHI", buf, 16, e_type, e_machine, 1)
    struct.pack_into("<Q", buf, 32, phoff)
    struct.pack_into("<HHH", buf, 52, 64, phentsize, phnum)

    struct.pack_into("<IIQQQQQQ", buf, phoff, 1, 5, 0, 0, 0, total_size, total_size, p_align)
    if payload:
        buf[header_end:] = payload
    return bytes(buf)


def make_jar(entries: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for k, v in entries.items():
            zf.writestr(k, v)
    return buf.getvalue()


def write_zip(path: Path, entries: dict[str, bytes]) -> Path:
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        for k, v in entries.items():
            zf.writestr(k, v)
    return path
