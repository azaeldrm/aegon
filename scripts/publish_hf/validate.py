from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import shlex
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any

from .specs import SMOKE_EXPECTED_SUBSTRING, SMOKE_PROMPT

AEGON_MAGIC = b"AEGON\x00\x01\x00"
AEGON_VERSION = 1
HEADER_SIZE = 4096
TENSOR_ENTRY_SIZE = 128
DATA_ALIGN = 128
EXPERT_ALIGN = 4096
TENSOR_FLAG_HAD_MASK = 0x0F
TENSOR_FLAG_EXPERT_ALIGN_4K = 1 << 4
TENSOR_FLAG_VALID_MASK = TENSOR_FLAG_HAD_MASK | TENSOR_FLAG_EXPERT_ALIGN_4K
VALID_HAD_LOG2 = frozenset({0, 6, 7})
EXPERT_2D_SUFFIXES = (".exps_q2g64", ".exps_q2g32", ".exps_q3g32", ".exps_q4g32", ".exps_fitq")

ARCH_IDS = {
    1: "Gemma4Text",
    2: "QwenDense",
    3: "QwenMoE",
    4: "GqaDense",
    5: "Dory2",
}

DTYPES = {
    0: "F32",
    1: "F16",
    2: "BF16",
    3: "Q8G32",
    4: "Q4G32",
    5: "Q2G32",
    6: "Q3G32",
    7: "Q2G64",
    8: "U16",
    9: "Fitq",
}


def human_bytes(n: int) -> str:
    if n < 1024:
        return f"{n} B"
    val = float(n)
    for unit in ("KiB", "MiB", "GiB", "TiB"):
        val /= 1024.0
        if val < 1024.0 or unit == "TiB":
            gb = n / 1e9
            if unit == "GiB":
                return f"{gb:.2f} GB ({val:.2f} GiB)"
            return f"{val:.2f} {unit}"
    return f"{n} B"


def detect_repo_roots() -> list[Path]:
    here = Path(__file__).resolve().parent.parent.parent
    roots = [here]
    dot_git = here / ".git"
    if dot_git.is_file():
        try:
            text = dot_git.read_text(encoding="utf-8").strip()
            if text.startswith("gitdir:"):
                gitdir = Path(text.split(":", 1)[1].strip())
                if not gitdir.is_absolute():
                    gitdir = (here / gitdir).resolve()
                if gitdir.parent.name == "worktrees" and gitdir.parent.parent.name == ".git":
                    main_root = gitdir.parent.parent.parent.resolve()
                    if main_root not in roots:
                        roots.append(main_root)
        except OSError:
            pass
    return roots


class HashCache:
    def __init__(self, cache_path: Path | None) -> None:
        self.cache_path = cache_path
        self._data: dict[str, dict[str, Any]] = {}
        self._dirty = False
        if cache_path and cache_path.is_file():
            try:
                loaded = json.loads(cache_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    self._data = loaded
            except (OSError, json.JSONDecodeError):
                self._data = {}

    def hashes(self, path: Path) -> tuple[int, str, str]:
        resolved = str(path.resolve())
        st = path.stat()
        size = st.st_size
        mtime_ns = st.st_mtime_ns
        cached = self._data.get(resolved)
        if (
            isinstance(cached, dict)
            and cached.get("size") == size
            and cached.get("mtime_ns") == mtime_ns
            and isinstance(cached.get("sha256"), str)
            and isinstance(cached.get("git_blob_sha1"), str)
        ):
            return size, cached["sha256"], cached["git_blob_sha1"]

        h_sha256 = hashlib.sha256()
        h_git = hashlib.sha1()
        h_git.update(f"blob {size}\0".encode("ascii"))
        chunk_size = 4 * 1024 * 1024
        with path.open("rb") as f:
            while True:
                chunk = f.read(chunk_size)
                if not chunk:
                    break
                h_sha256.update(chunk)
                h_git.update(chunk)
        sha256_hex = h_sha256.hexdigest()
        git_sha1_hex = h_git.hexdigest()
        self._data[resolved] = {
            "size": size,
            "mtime_ns": mtime_ns,
            "sha256": sha256_hex,
            "git_blob_sha1": git_sha1_hex,
        }
        self._dirty = True
        return size, sha256_hex, git_sha1_hex

    def save(self) -> None:
        if not self._dirty or self.cache_path is None:
            return
        try:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.cache_path.with_suffix(self.cache_path.suffix + f".tmp.{os.getpid()}")
            tmp.write_text(json.dumps(self._data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            os.replace(tmp, self.cache_path)
            self._dirty = False
        except OSError as exc:
            print(f"[warn] could not write SHA-256 cache {self.cache_path}: {exc}", file=sys.stderr)


@dataclasses.dataclass
class AegonHeaderInfo:
    version: int
    arch_id: int
    arch_name: str
    tensor_count: int
    dtype_counts: dict[str, int]
    has_vision: bool


def validate_aegon_file(
    path: Path,
    expected_arch_id: int,
    profile: str,
    expect_vision: bool,
) -> AegonHeaderInfo:
    if not path.is_file():
        raise ValueError(f"missing .aegon file: {path}")
    file_size = path.stat().st_size
    if file_size < HEADER_SIZE:
        raise ValueError(f"{path}: file too small ({file_size} B < {HEADER_SIZE} B header)")

    with path.open("rb") as f:
        hdr = f.read(HEADER_SIZE)
        if hdr[:8] != AEGON_MAGIC:
            raise ValueError(f"{path}: invalid magic {hdr[:8]!r} (expected {AEGON_MAGIC!r})")

        (
            version,
            arch_id,
            config_offset,
            config_len,
            tokenizer_offset,
            tokenizer_len,
            tensor_table_offset,
            tensor_count,
        ) = struct.unpack("<IIQQQQQI", hdr[8:60])

        if version != AEGON_VERSION:
            raise ValueError(f"{path}: unsupported .aegon version {version} (expected {AEGON_VERSION})")
        if arch_id not in ARCH_IDS:
            raise ValueError(f"{path}: unknown arch_id {arch_id}")
        if arch_id != expected_arch_id:
            raise ValueError(
                f"{path}: arch_id={arch_id} ({ARCH_IDS[arch_id]}) != expected "
                f"{expected_arch_id} ({ARCH_IDS[expected_arch_id]})"
            )

        if config_offset < HEADER_SIZE or config_len == 0 or config_offset + config_len > file_size:
            raise ValueError(
                f"{path}: invalid config range offset={config_offset} len={config_len} size={file_size}"
            )
        if tokenizer_offset < HEADER_SIZE or tokenizer_offset + tokenizer_len > file_size:
            raise ValueError(
                f"{path}: invalid tokenizer range offset={tokenizer_offset} len={tokenizer_len} size={file_size}"
            )
        if tensor_count == 0:
            raise ValueError(f"{path}: tensor_count is 0")
        tbl_bytes = tensor_count * TENSOR_ENTRY_SIZE
        if tensor_table_offset < HEADER_SIZE or tensor_table_offset + tbl_bytes > file_size:
            raise ValueError(
                f"{path}: tensor table out of bounds offset={tensor_table_offset} "
                f"count={tensor_count} size={file_size}"
            )

        f.seek(config_offset)
        cfg_raw = f.read(config_len)
        try:
            cfg = json.loads(cfg_raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"{path}: invalid embedded config JSON: {exc}") from exc
        if not isinstance(cfg, dict):
            raise ValueError(f"{path}: embedded config JSON is not an object")

        has_vision = isinstance(cfg.get("vision"), dict)
        if expect_vision and not has_vision:
            raise ValueError(
                f"{path}: expected embedded vision encoder ('vision' key in config JSON), "
                "but none was found (was it packed with --mmproj?)"
            )

        f.seek(tensor_table_offset)
        tbl_raw = f.read(tbl_bytes)
        dtype_counts: dict[str, int] = {}
        seen_names: set[str] = set()
        for idx in range(tensor_count):
            off = idx * TENSOR_ENTRY_SIZE
            entry = tbl_raw[off : off + TENSOR_ENTRY_SIZE]
            nul = entry.find(b"\x00", 0, 64)
            name_bytes = entry[:64] if nul == -1 else entry[:nul]
            try:
                name = name_bytes.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise ValueError(f"{path}: tensor[{idx}] invalid UTF-8 name: {exc}") from exc
            if not name:
                raise ValueError(f"{path}: tensor[{idx}] has empty name")
            if name in seen_names:
                raise ValueError(f"{path}: duplicate tensor name '{name}'")
            seen_names.add(name)

            dtype_id, ndim = struct.unpack("<II", entry[64:72])
            if dtype_id not in DTYPES:
                raise ValueError(f"{path}: tensor '{name}' has unknown dtype {dtype_id}")
            if ndim > 4:
                raise ValueError(f"{path}: tensor '{name}' has invalid ndim={ndim}")
            shape = struct.unpack("<4Q", entry[72:104])
            data_offset, data_size, flags = struct.unpack("<QQI", entry[104:124])
            if (flags & ~TENSOR_FLAG_VALID_MASK) != 0 or (flags & TENSOR_FLAG_HAD_MASK) not in VALID_HAD_LOG2:
                raise ValueError(f"{path}: tensor '{name}' has invalid flags 0x{flags:08x}")
            if data_offset < HEADER_SIZE or (data_offset % DATA_ALIGN) != 0:
                raise ValueError(
                    f"{path}: tensor '{name}' unaligned/invalid data_offset={data_offset}"
                )
            if (flags & TENSOR_FLAG_EXPERT_ALIGN_4K) != 0:
                if (data_offset % EXPERT_ALIGN) != 0:
                    raise ValueError(
                        f"{path}: tensor '{name}' EXPERT_ALIGN_4K set but data_offset={data_offset} "
                        f"is not {EXPERT_ALIGN}-aligned"
                    )
                if (data_size % EXPERT_ALIGN) != 0:
                    raise ValueError(
                        f"{path}: tensor '{name}' EXPERT_ALIGN_4K set but data_size={data_size} "
                        f"is not a {EXPERT_ALIGN}-multiple"
                    )
                if ndim == 2 and name.endswith(EXPERT_2D_SUFFIXES):
                    if (shape[1] % EXPERT_ALIGN) != 0:
                        raise ValueError(
                            f"{path}: tensor '{name}' EXPERT_ALIGN_4K set but expert stride {shape[1]} "
                            f"is not a {EXPERT_ALIGN}-multiple"
                        )
                    if shape[0] * shape[1] != data_size:
                        raise ValueError(
                            f"{path}: tensor '{name}' data_size={data_size} != "
                            f"n_experts ({shape[0]}) * stride ({shape[1]})"
                        )
                if ndim == 1 and name.endswith(".exps_fitq") and shape[0] != data_size:
                    raise ValueError(
                        f"{path}: tensor '{name}' 1D data_size={data_size} != shape[0] ({shape[0]})"
                    )
            if name.endswith(".exps_fitq"):
                if dtype_id != 9:
                    raise ValueError(
                        f"{path}: tensor '{name}' has dtype {DTYPES[dtype_id]}, expected Fitq"
                    )
                if ndim == 1:
                    if (flags & TENSOR_FLAG_EXPERT_ALIGN_4K) == 0:
                        raise ValueError(
                            f"{path}: tensor '{name}' 1D layout requires EXPERT_ALIGN_4K"
                        )
                elif ndim == 2:
                    if shape[0] * shape[1] != data_size:
                        raise ValueError(
                            f"{path}: tensor '{name}' data_size={data_size} != "
                            f"n_experts ({shape[0]}) * stride ({shape[1]})"
                        )
                else:
                    raise ValueError(
                        f"{path}: tensor '{name}' must be 1D or 2D, got ndim={ndim}"
                    )
            if data_offset + data_size > file_size:
                raise ValueError(
                    f"{path}: tensor '{name}' out of bounds offset={data_offset} "
                    f"size={data_size} file_size={file_size}"
                )
            dname = DTYPES[dtype_id]
            dtype_counts[dname] = dtype_counts.get(dname, 0) + 1

    if profile == "q4":
        if dtype_counts.get("Q4G32", 0) == 0:
            raise ValueError(f"{path}: profile 'q4' has zero Q4G32 tensors ({dtype_counts})")
        if dtype_counts.get("Q3G32", 0) > 0:
            raise ValueError(
                f"{path}: profile 'q4' unexpectedly contains {dtype_counts['Q3G32']} Q3G32 tensors"
            )
    elif profile == "q3_m":
        if dtype_counts.get("Q3G32", 0) == 0:
            raise ValueError(f"{path}: profile 'q3_m' has zero Q3G32 tensors ({dtype_counts})")
        if dtype_counts.get("Q4G32", 0) == 0:
            raise ValueError(f"{path}: profile 'q3_m' has zero Q4G32 tensors ({dtype_counts})")
    elif profile == "q2_m":
        for need in ("Q2G64", "Q3G32", "Q4G32"):
            if dtype_counts.get(need, 0) == 0:
                raise ValueError(f"{path}: profile 'q2_m' has zero {need} tensors ({dtype_counts})")

    return AegonHeaderInfo(
        version=version,
        arch_id=arch_id,
        arch_name=ARCH_IDS[arch_id],
        tensor_count=tensor_count,
        dtype_counts=dtype_counts,
        has_vision=has_vision,
    )


def validate_drafter_files(config_path: Path, weights_path: Path) -> None:
    if not config_path.is_file():
        raise ValueError(f"missing drafter config: {config_path}")
    try:
        cfg = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"{config_path}: invalid JSON: {exc}") from exc
    if not isinstance(cfg, dict) or not cfg:
        raise ValueError(f"{config_path}: expected non-empty JSON object")

    if not weights_path.is_file():
        raise ValueError(f"missing drafter weights: {weights_path}")
    wsize = weights_path.stat().st_size
    if wsize < 16:
        raise ValueError(f"{weights_path}: file too small ({wsize} B)")
    with weights_path.open("rb") as f:
        (hdr_len,) = struct.unpack("<Q", f.read(8))
        if hdr_len == 0 or hdr_len > 64 * 1024 * 1024 or 8 + hdr_len > wsize:
            raise ValueError(
                f"{weights_path}: invalid safetensors header length {hdr_len} (file size {wsize})"
            )
        hdr_raw = f.read(hdr_len)
        try:
            st_hdr = json.loads(hdr_raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"{weights_path}: invalid safetensors header JSON: {exc}") from exc
        if not isinstance(st_hdr, dict) or not st_hdr:
            raise ValueError(f"{weights_path}: empty safetensors header")


def run_gpu_smoke(aegon_cli: Path, model_file: Path, vk_device: int) -> str:
    if not aegon_cli.is_file():
        raise RuntimeError(
            f"aegon-cli not found at {aegon_cli} (pass --aegon-cli or build with "
            "CARGO_TARGET_DIR=/tmp/aegon-target-hf-publish-host cargo build --release "
            "-p aegon-abi --bin aegon-cli)"
        )
    cmd = [
        str(aegon_cli),
        str(model_file),
        SMOKE_PROMPT,
        "--backend",
        "vulkan",
        "--temp",
        "0",
        "--max-tokens",
        "48",
    ]
    env = os.environ.copy()
    env["AEGON_VK_DEVICE"] = str(vk_device)
    proc = subprocess.run(
        cmd,
        env=env,
        capture_output=True,
        text=True,
        timeout=240,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"GPU smoke failed (exit {proc.returncode}) for {model_file}:\n"
            f"  cmd: AEGON_VK_DEVICE={vk_device} {shlex.join(cmd)}\n"
            f"  stdout: {proc.stdout.strip()}\n"
            f"  stderr: {proc.stderr.strip()}"
        )
    out = proc.stdout.strip()
    if SMOKE_EXPECTED_SUBSTRING not in out:
        raise RuntimeError(
            f"GPU smoke output for {model_file} did not contain {SMOKE_EXPECTED_SUBSTRING!r}:\n"
            f"  stdout: {out!r}\n"
            f"  stderr: {proc.stderr.strip()}"
        )
    first_line = " ".join(out.splitlines()).strip()
    return first_line[:120]
