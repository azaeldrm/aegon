from __future__ import annotations

import hmac
import http.server
import re
import secrets
import shlex
import socket
import threading
import urllib.parse
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .adb import (
    AdbClient,
    AdbError,
    Sha256MismatchError,
    UnsafePathError,
    assert_safe_write_path,
    emit_progress,
)

_RANGE_RE = re.compile(r"^bytes=(\d*)-(\d*)$")
_CHUNK_SIZE = 1024 * 1024


def _make_handler(
    root_dir: Path,
    *,
    allowed_files: frozenset[str] | None = None,
    url_token: str | None = None,
) -> type[http.server.BaseHTTPRequestHandler]:
    resolved_root = root_dir.resolve()

    class RangeHandler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _resolve(self) -> Path | None:
            raw_path = urllib.parse.urlsplit(self.path).path
            decoded = urllib.parse.unquote(raw_path).lstrip("/")
            if not decoded or "\x00" in decoded:
                return None
            if url_token is not None:
                if "/" not in decoded:
                    return None
                token_part, rel = decoded.split("/", 1)
                if not hmac.compare_digest(token_part, url_token):
                    return None
            else:
                rel = decoded
            if not rel:
                return None
            parts = rel.split("/")
            if ".." in parts:
                return None
            if allowed_files is not None and rel not in allowed_files:
                return None
            candidate = (resolved_root / rel).resolve()
            if not candidate.is_relative_to(resolved_root):
                return None
            if not candidate.is_file():
                return None
            return candidate

        def _send(self, send_body: bool) -> None:
            target = self._resolve()
            if target is None:
                self.send_error(404)
                return
            size = target.stat().st_size
            rng = self.headers.get("Range")
            start = 0
            end = size - 1
            status = 200
            if rng:
                match = _RANGE_RE.match(rng.strip())
                if not match:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                start_str, end_str = match.groups()
                if start_str == "" and end_str == "":
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                if start_str == "":
                    suffix = int(end_str)
                    if suffix <= 0 or size == 0:
                        self.send_response(416)
                        self.send_header("Content-Range", f"bytes */{size}")
                        self.send_header("Content-Length", "0")
                        self.end_headers()
                        return
                    start = max(0, size - suffix)
                else:
                    start = int(start_str)
                    if end_str != "":
                        end = min(size - 1, int(end_str))
                if size == 0 or start >= size or start > end:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                status = 206
            length = max(0, end - start + 1) if size > 0 else 0
            self.send_response(status)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(length))
            if status == 206:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.end_headers()
            if not send_body or length == 0:
                return
            with target.open("rb") as fh:
                fh.seek(start)
                remaining = length
                while remaining > 0:
                    chunk = fh.read(min(_CHUNK_SIZE, remaining))
                    if not chunk:
                        break
                    try:
                        self.wfile.write(chunk)
                    except (BrokenPipeError, ConnectionResetError):
                        break
                    remaining -= len(chunk)

        def do_HEAD(self) -> None:
            self._send(False)

        def do_GET(self) -> None:
            self._send(True)

    return RangeHandler


class _ReusableThreadingHTTPServer(http.server.ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


class RangeRequestServer:
    def __init__(
        self,
        root_dir: Path,
        host: str = "0.0.0.0",
        port: int = 0,
        *,
        allowed_files: frozenset[str] | None = None,
        url_token: str | None = None,
    ) -> None:
        self.root_dir = Path(root_dir)
        self.host = host
        self.allowed_files = allowed_files
        self.url_token = url_token
        self._requested_port = port
        self._server: _ReusableThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def port(self) -> int:
        if self._server is None:
            raise RuntimeError("RangeRequestServer is not started")
        return int(self._server.server_address[1])

    def url_for(self, filename: str, advertise_host: str | None = None) -> str:
        host = advertise_host or self.host
        if host in ("0.0.0.0", "::", ""):
            host = detect_lan_ip()
        if ":" in host and not host.startswith("["):
            host = f"[{host}]"
        encoded = urllib.parse.quote(filename.lstrip("/"))
        if self.url_token is not None:
            token_enc = urllib.parse.quote(self.url_token)
            return f"http://{host}:{self.port}/{token_enc}/{encoded}"
        return f"http://{host}:{self.port}/{encoded}"

    def start(self) -> RangeRequestServer:
        if self._server is not None:
            return self
        handler = _make_handler(
            self.root_dir,
            allowed_files=self.allowed_files,
            url_token=self.url_token,
        )
        self._server = _ReusableThreadingHTTPServer((self.host, self._requested_port), handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self

    def close(self) -> None:
        server = self._server
        thread = self._thread
        self._server = None
        self._thread = None
        if server is not None:
            server.shutdown()
            server.server_close()
        if thread is not None:
            thread.join(timeout=5.0)

    def __enter__(self) -> RangeRequestServer:
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def detect_lan_ip() -> str:
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.connect(("192.0.2.1", 80))
        ip = sock.getsockname()[0]
        return ip or "127.0.0.1"
    except OSError:
        return "127.0.0.1"
    finally:
        sock.close()


def stage_file_lan(
    adb: AdbClient,
    local_path: Path,
    remote_path: str,
    *,
    bind_host: str = "0.0.0.0",
    advertise_host: str | None = None,
    port: int = 0,
    limit_rate: str | None = None,
    timeout: float = 1800.0,
    overwrite_existing: bool = True,
) -> str:
    local = Path(local_path).resolve()
    if not local.is_file():
        raise FileNotFoundError(f"local file not found: {local_path}")
    expected = adb.sha256_local(local)
    target, already_cached = adb.prepare_remote_target(
        remote_path,
        expected,
        allow_shared_model=True,
        overwrite_existing=overwrite_existing,
    )
    if already_cached:
        emit_progress("stage", f"cached {target} ({expected[:12]})")
        return expected
    part_path = f"{target}.aegon.part.{expected[:12]}"
    part_sha = adb.sha256_remote(part_path)
    if part_sha == expected:
        adb.shell(f"mv -f -- {shlex.quote(part_path)} {shlex.quote(target)}", check=True)
        emit_progress("stage", f"verified {target} ({part_sha[:12]})")
        return part_sha
    curl_probe = adb.shell("command -v curl >/dev/null 2>&1", check=False)
    if curl_probe.returncode != 0:
        raise AdbError("device lacks 'curl' required for --stage-lan; install curl or use --push-model")
    emit_progress("stage", f"lan {local.name} -> {target}")
    host = advertise_host or detect_lan_ip()
    token = secrets.token_urlsafe(16)
    server = RangeRequestServer(
        local.parent,
        host=bind_host,
        port=port,
        allowed_files=frozenset({local.name}),
        url_token=token,
    )
    try:
        server.start()
        url = server.url_for(local.name, advertise_host=host)
        cmd_parts = ["curl", "-fsSL", "-C", "-"]
        if limit_rate:
            cmd_parts.extend(["--limit-rate", shlex.quote(limit_rate)])
        cmd_parts.extend(["-o", shlex.quote(part_path), shlex.quote(url)])
        adb.shell(" ".join(cmd_parts), timeout=timeout, check=True)
    except AdbError as exc:
        if "416" in str(exc):
            adb.shell(f"rm -f -- {shlex.quote(part_path)}", check=False)
        raise
    finally:
        server.close()
    try:
        verified = adb.verify_remote_sha256(part_path, expected)
    except Sha256MismatchError:
        adb.shell(f"rm -f -- {shlex.quote(part_path)}", check=False)
        raise
    adb.shell(f"mv -f -- {shlex.quote(part_path)} {shlex.quote(target)}", check=True)
    emit_progress("stage", f"verified {target} ({verified[:12]})")
    return verified


def collect_draft_dir_files(local_dir: Path) -> list[tuple[str, Path]]:
    root = Path(local_dir).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"draft directory not found: {local_dir}")
    config_path = (root / "config.json").resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f"draft directory missing config.json: {local_dir}")
    safetensors: list[tuple[str, Path]] = []
    for entry in sorted(root.iterdir(), key=lambda p: p.name):
        if entry.name.endswith(".safetensors"):
            resolved = entry.resolve()
            if resolved.is_file():
                safetensors.append((entry.name, resolved))
    if not safetensors:
        raise FileNotFoundError(f"draft directory missing *.safetensors files: {local_dir}")
    return [("config.json", config_path), *safetensors]


def _stage_draft_dir(
    local_dir: Path,
    remote_dir: str,
    label: str,
    transfer_fn: Callable[[Path, str], str],
) -> dict[str, str]:
    base = remote_dir.rstrip("/")
    if not base:
        raise UnsafePathError("draft remote_dir must be non-empty")
    files = collect_draft_dir_files(local_dir)
    for name, _ in files:
        assert_safe_write_path(f"{base}/{name}", allow_shared_model=True)
    emit_progress("stage", f"draft {label} {local_dir} -> {base} ({len(files)} files)")
    verified: dict[str, str] = {}
    for name, file_path in files:
        verified[name] = transfer_fn(file_path, f"{base}/{name}")
    return verified


def stage_draft_dir_lan(
    adb: AdbClient,
    local_dir: Path,
    remote_dir: str,
    *,
    bind_host: str = "0.0.0.0",
    advertise_host: str | None = None,
    port: int = 0,
    limit_rate: str | None = None,
    timeout: float = 1800.0,
    overwrite_existing: bool = False,
) -> dict[str, str]:
    return _stage_draft_dir(
        local_dir,
        remote_dir,
        "lan",
        lambda file_path, remote_path: stage_file_lan(
            adb,
            file_path,
            remote_path,
            bind_host=bind_host,
            advertise_host=advertise_host,
            port=port,
            limit_rate=limit_rate,
            timeout=timeout,
            overwrite_existing=overwrite_existing,
        ),
    )


def push_draft_dir(
    adb: AdbClient,
    local_dir: Path,
    remote_dir: str,
    *,
    overwrite_existing: bool = False,
) -> dict[str, str]:
    return _stage_draft_dir(
        local_dir,
        remote_dir,
        "push",
        lambda file_path, remote_path: adb.push_verified(
            file_path,
            remote_path,
            allow_shared_model=True,
            overwrite_existing=overwrite_existing,
        ),
    )


@dataclass(frozen=True)
class StagedBinaries:
    bin_dir: str
    dsp_dir: str
    aegon_cli: str
    libaegon: str
    dsp_skel: str
    sha256: dict[str, str]
    aegon_probe: str | None = None
    dsp_skel_v68: str | None = None


def _find_optional(candidates: tuple[Path, ...]) -> Path | None:
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def _find_first_existing(candidates: tuple[Path, ...], label: str) -> Path:
    found = _find_optional(candidates)
    if found is not None:
        return found
    tried = ", ".join(str(c) for c in candidates)
    raise FileNotFoundError(f"unable to locate {label}; tried: {tried}")


def stage_binaries(adb: AdbClient, dist_dir: Path, run_dir: str) -> StagedBinaries:
    dist = Path(dist_dir)
    local_cli = _find_first_existing(
        (dist / "aegon-cli", dist / "bin" / "aegon-cli"),
        "aegon-cli",
    )
    local_lib = _find_first_existing(
        (dist / "lib" / "arm64-v8a" / "libaegon.so", dist / "libaegon.so"),
        "libaegon.so",
    )
    local_skel = _find_first_existing(
        (dist / "dsp" / "libaegon_dsp_skel.so", dist / "libaegon_dsp_skel.so"),
        "libaegon_dsp_skel.so",
    )
    local_skel_v68 = _find_optional(
        (dist / "dsp" / "libaegon_dsp_skel_v68.so", dist / "libaegon_dsp_skel_v68.so"),
    )
    local_probe = _find_optional((dist / "aegon-probe", dist / "bin" / "aegon-probe"))

    bin_dir = f"{run_dir}/bin"
    dsp_dir = f"{run_dir}/dsp"
    remote_cli = f"{bin_dir}/aegon-cli"
    remote_lib = f"{bin_dir}/libaegon.so"
    remote_skel = f"{dsp_dir}/libaegon_dsp_skel.so"

    emit_progress("stage", f"binaries {dist} -> {run_dir}")
    cli_sha = adb.push_verified(local_cli, remote_cli, executable=True)
    lib_sha = adb.push_verified(local_lib, remote_lib, executable=False)
    skel_sha = adb.push_verified(local_skel, remote_skel, executable=False)
    sha_map = {
        "aegon-cli": cli_sha,
        "libaegon.so": lib_sha,
        "libaegon_dsp_skel.so": skel_sha,
    }
    remote_skel_v68: str | None = None
    if local_skel_v68 is not None:
        remote_skel_v68 = f"{dsp_dir}/libaegon_dsp_skel_v68.so"
        emit_progress("stage", f"dsp v68 {local_skel_v68.name} -> {remote_skel_v68}")
        skel_v68_sha = adb.push_verified(local_skel_v68, remote_skel_v68, executable=False)
        sha_map["libaegon_dsp_skel_v68.so"] = skel_v68_sha
    remote_probe: str | None = None
    if local_probe is not None:
        remote_probe = f"{bin_dir}/aegon-probe"
        emit_progress("stage", f"probe {local_probe.name} -> {remote_probe}")
        probe_sha = adb.push_verified(local_probe, remote_probe, executable=True)
        sha_map["aegon-probe"] = probe_sha

    return StagedBinaries(
        bin_dir=bin_dir,
        dsp_dir=dsp_dir,
        aegon_cli=remote_cli,
        libaegon=remote_lib,
        dsp_skel=remote_skel,
        sha256=sha_map,
        aegon_probe=remote_probe,
        dsp_skel_v68=remote_skel_v68,
    )
