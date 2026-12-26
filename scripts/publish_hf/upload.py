from __future__ import annotations

import dataclasses
import json
import os
import shlex
import subprocess
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from .card import PreparedRepo
from .specs import HF_API_HOST


def resolve_hf_token(hf_bin: str) -> str | None:
    env_tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if env_tok and env_tok.strip():
        return env_tok.strip()

    try:
        proc = subprocess.run(
            [hf_bin, "auth", "token"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        if proc.returncode == 0:
            tok = proc.stdout.strip()
            if tok and "\n" not in tok and " " not in tok:
                return tok
    except OSError:
        pass

    hf_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    token_file = hf_home / "token"
    if token_file.is_file():
        try:
            tok = token_file.read_text(encoding="utf-8").strip()
            if tok:
                return tok
        except OSError:
            pass
    return None


def verify_hf_auth(token: str, org: str) -> tuple[str, str]:
    url = f"https://{HF_API_HOST}/api/whoami-v2"
    req = urllib.request.Request(
        url,
        headers={
            "Authorization": f"Bearer {token}",
            "Accept": "application/json",
            "User-Agent": "aegon-publish-hf/1",
        },
        method="GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            info = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise RuntimeError(
            f"HF authentication check failed (HTTP {exc.code}: {exc.reason}). "
            "Re-run `hf auth login`."
        ) from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"HF authentication check failed: {exc.reason}") from exc

    username = str(info.get("name") or "")
    if not username:
        raise RuntimeError("HF whoami-v2 response missing username; re-run `hf auth login`.")

    if org.lower() == username.lower():
        return username, "owner"

    orgs = info.get("orgs") or []
    for o in orgs:
        if isinstance(o, dict) and str(o.get("name") or "").lower() == org.lower():
            role = str(o.get("roleInOrg") or "member")
            if role.lower() not in ("admin", "write"):
                raise RuntimeError(
                    f"Authenticated as '{username}' in org '{org}' with role '{role}' "
                    "(need 'write' or 'admin' to publish)."
                )
            return username, role

    known = [str(o.get("name")) for o in orgs if isinstance(o, dict) and o.get("name")]
    raise RuntimeError(
        f"Authenticated as '{username}', which does not belong to org '{org}' "
        f"(orgs: {', '.join(known) if known else 'none'})."
    )


@dataclasses.dataclass
class RemoteFileInfo:
    rfilename: str
    size: int | None
    lfs_sha256: str | None
    blob_id: str | None


@dataclasses.dataclass
class RemoteRepoState:
    private: bool | None
    files: dict[str, RemoteFileInfo]


def fetch_remote_repo_state(repo_id: str, token: str | None) -> RemoteRepoState | None:
    url = f"https://{HF_API_HOST}/api/models/{urllib.parse.quote(repo_id, safe='/')}?blobs=true"
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme != "https" or parsed.hostname != HF_API_HOST:
        raise ValueError(f"Refusing to send HF API request to unexpected URL: {url}")

    headers = {"Accept": "application/json", "User-Agent": "aegon-publish-hf/1"}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    req = urllib.request.Request(url, headers=headers, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return None
        raise RuntimeError(f"HF API GET {repo_id} failed with HTTP {exc.code}: {exc.reason}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"HF API GET {repo_id} failed: {exc.reason}") from exc

    siblings = payload.get("siblings") or []
    out: dict[str, RemoteFileInfo] = {}
    for s in siblings:
        if not isinstance(s, dict) or not isinstance(s.get("rfilename"), str):
            continue
        rfn = s["rfilename"]
        lfs = s.get("lfs") if isinstance(s.get("lfs"), dict) else {}
        size = s.get("size")
        if size is None and isinstance(lfs.get("size"), int):
            size = lfs["size"]
        lfs_sha = lfs.get("sha256") or lfs.get("oid")
        blob_id = s.get("blobId")
        out[rfn] = RemoteFileInfo(
            rfilename=rfn,
            size=size if isinstance(size, int) else None,
            lfs_sha256=lfs_sha if isinstance(lfs_sha, str) else None,
            blob_id=blob_id if isinstance(blob_id, str) else None,
        )
    is_priv = payload.get("private")
    return RemoteRepoState(private=is_priv if isinstance(is_priv, bool) else None, files=out)


def fetch_remote_repo_files(repo_id: str, token: str | None) -> dict[str, RemoteFileInfo] | None:
    state = fetch_remote_repo_state(repo_id, token)
    return state.files if state is not None else None


def remote_matches_local(
    remote: RemoteFileInfo | None,
    size: int,
    sha256: str,
    git_blob_sha1: str,
) -> bool:
    if remote is None:
        return False
    if remote.size is not None and remote.size != size:
        return False
    if remote.lfs_sha256 is not None:
        return remote.lfs_sha256.lower() == sha256.lower()
    if remote.blob_id is not None:
        return remote.blob_id.lower() == git_blob_sha1.lower()
    return False


def build_repo_upload_plan(
    prep: PreparedRepo,
    hf_bin: str,
    private: bool,
) -> tuple[list[str], list[tuple[str, Path, list[str]]]]:
    vis_flag = "--private" if private else "--public"
    create_cmd = [
        hf_bin,
        "repos",
        "create",
        prep.full_repo_id,
        "--type",
        "model",
        vis_flag,
        "--exist-ok",
    ]

    ordered_uploads: list[tuple[str, Path, str]] = []
    for relpath, local_path in prep.generated_files:
        ordered_uploads.append((relpath, local_path, f"Update {relpath}"))
    for vf in prep.validated_files:
        if vf.kind in ("drafter_config", "drafter_weights"):
            ordered_uploads.append((vf.relpath, vf.local_path, f"Upload {vf.relpath}"))
    for vf in prep.validated_files:
        if vf.kind == "model":
            ordered_uploads.append((vf.relpath, vf.local_path, f"Upload {vf.relpath}"))

    upload_steps: list[tuple[str, Path, list[str]]] = []
    for relpath, local_path, msg in ordered_uploads:
        cmd = [
            hf_bin,
            "upload",
            prep.full_repo_id,
            str(local_path),
            relpath,
            "--type",
            "model",
        ]
        if private:
            cmd.append("--private")
        cmd.extend(["--commit-message", msg])
        upload_steps.append((relpath, local_path, cmd))
    return create_cmd, upload_steps


def run_hf_cmd(cmd: list[str]) -> None:
    print(f"  $ {shlex.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed (exit {proc.returncode}): {shlex.join(cmd)}")
