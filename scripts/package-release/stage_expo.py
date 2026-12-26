#!/usr/bin/env python3
from __future__ import annotations

import gzip
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile

PACK_DOC_LINE = "  bin/aegon-pack                 Android arm64-v8a (ELF64 AArch64) on-device model packer CLI\n"


def cmd_render_readme(args: list[str]) -> None:
    template_path, output_path, version, git_sha_full, git_sha, has_pack_raw = args
    with open(template_path, encoding="utf-8") as f:
        text = f.read()
    pack_line = PACK_DOC_LINE if has_pack_raw == "1" else ""
    text = (
        text.replace("@VERSION@", version)
        .replace("@GIT_SHA_FULL@", git_sha_full)
        .replace("@GIT_SHA@", git_sha)
        .replace("@PACK_DOC_LINE@\n", pack_line)
    )
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(text)


def cmd_stage(args: list[str]) -> None:
    root_dir, expo_src_dir, npm_stage, npm_ver = args
    prefix = "bindings/expo-aegon/"
    raw = subprocess.check_output(
        ["git", "-C", root_dir, "ls-files", "-z", "--", "bindings/expo-aegon"]
    )

    skip_prefixes = (
        "node_modules/",
        "build/",
        "scripts/",
        "android/prebuilt/",
        "android/build/",
        "android/.cxx/",
        "android/.gradle/",
        "android/.kotlin/",
        "android/src/main/jniLibs/",
        "android/src/main/assets/",
        "android/src/test/",
        "android/src/androidTest/",
    )
    skip_exact = {".gitignore", ".npmignore", "package-lock.json", "yarn.lock", "pnpm-lock.yaml"}

    for entry in raw.split(b"\x00"):
        if not entry:
            continue
        repo_rel = entry.decode("utf-8")
        if not repo_rel.startswith(prefix):
            continue
        rel = repo_rel[len(prefix):]
        if rel in skip_exact or rel.startswith(skip_prefixes):
            continue
        if rel.endswith(".tsbuildinfo") or ".test." in os.path.basename(rel):
            continue
        src = os.path.join(expo_src_dir, rel)
        if not os.path.isfile(src) or os.path.islink(src):
            continue
        dst = os.path.join(npm_stage, rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(src, dst)

    shutil.copy2(os.path.join(root_dir, "LICENSE"), os.path.join(npm_stage, "LICENSE"))
    os.chmod(os.path.join(npm_stage, "LICENSE"), 0o644)

    pkg_path = os.path.join(npm_stage, "package.json")
    with open(pkg_path, encoding="utf-8") as f:
        pkg = json.load(f)
    pkg["version"] = npm_ver
    with open(pkg_path, "w", encoding="utf-8") as f:
        json.dump(pkg, f, indent=2)
        f.write("\n")


def cmd_manifest(args: list[str]) -> None:
    stage_dir, manifest_path = args
    with open(os.path.join(stage_dir, "package.json"), encoding="utf-8") as f:
        pkg = json.load(f)

    expected = {"package/package.json"}
    for item in pkg.get("files", []):
        target = os.path.join(stage_dir, item)
        if os.path.isfile(target):
            expected.add(f"package/{item}")
        elif os.path.isdir(target):
            for root, dirs, files in os.walk(target):
                dirs.sort()
                for name in sorted(files):
                    rel = os.path.relpath(os.path.join(root, name), stage_dir).replace(os.sep, "/")
                    expected.add(f"package/{rel}")

    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(sorted(expected), f, indent=2)


def cmd_normalize_tgz(args: list[str]) -> None:
    src_tgz, dst_tgz, epoch_raw = args
    epoch = int(epoch_raw)
    with tarfile.open(src_tgz, "r:gz") as tin:
        members = sorted(tin.getmembers(), key=lambda m: m.name)
        entries = []
        for m in members:
            data = None
            if m.isfile():
                fobj = tin.extractfile(m)
                data = fobj.read() if fobj is not None else b""
            entries.append((m, data))

    with (
        open(dst_tgz, "wb") as raw_out,
        gzip.GzipFile(filename="", mode="wb", fileobj=raw_out, compresslevel=9, mtime=0) as gz,
        tarfile.open(fileobj=gz, mode="w", format=tarfile.PAX_FORMAT) as tout,
    ):
        for m, data in entries:
            info = tarfile.TarInfo(name=m.name)
            info.type = m.type
            info.mode = m.mode
            info.uid = 0
            info.gid = 0
            info.uname = ""
            info.gname = ""
            info.mtime = epoch
            info.pax_headers = {}
            if m.isfile():
                info.size = len(data)
                tout.addfile(info, io.BytesIO(data))
            elif m.isdir():
                tout.addfile(info)
            else:
                print(f"ERROR: Unexpected non-file/non-dir entry in npm tarball: {m.name}", file=sys.stderr)
                sys.exit(1)


COMMANDS = {
    "render-readme": cmd_render_readme,
    "stage": cmd_stage,
    "manifest": cmd_manifest,
    "normalize-tgz": cmd_normalize_tgz,
}


def main(argv: list[str]) -> int:
    if not argv or argv[0] not in COMMANDS:
        print(f"ERROR: Unknown stage_expo command: {argv[:1]}", file=sys.stderr)
        return 1
    COMMANDS[argv[0]](argv[1:])
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
