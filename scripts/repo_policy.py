#!/usr/bin/env python3
"""Fast checks for the repository invariants written in AGENTS.md (standard library only).

    ./scripts/repo_policy.py            run every check; exit 1 and list the violations if any fail
    ./scripts/repo_policy.py --list     name the checks

Reads the files git tracks or would add, plus the packaging folders on disk, because `*.so` and
`*.aar` are gitignored. scripts/test_repo_policy.py proves each check catches a real violation.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Mapping, NamedTuple, Optional, Set, Tuple

from policy_contracts import CONTRACTS
from source_lexer import COMMENT, DOCSTRING, STRING, Token, blank, scanner_for, tokens

ROOT = Path(__file__).resolve().parent.parent
USAGE = "Fast checks for the repository invariants written in AGENTS.md (standard library only)."

HEADER = "include/aegon.h"
# Tracked copies that must exist. Any other aegon.h found in the tree is compared as well,
# including the ones scripts/build-aar.sh syncs into android/aegon-sdk (gitignored).
HEADER_COPIES = ("bindings/expo-aegon/android/src/main/cpp/include/aegon.h",)
ABI_SRC = "crates/aegon-abi/src/"
BENCH_MANIFEST = "apps/aegon-bench/app/src/main/AndroidManifest.xml"
# The one folder for shaders, and each build.rs that compiles from it.
SHADER_DIR = "shaders/"
SHADER_BUILDS = ("crates/aegon-vulkan/build.rs", "crates/aegon-probe/build.rs")
VENDOR_ROOTS = ("apps/", "android/", "bindings/", "crates/", "dsp/")
PACKAGING_ROOTS = ("apps", "android", "bindings")
HMX_ROOT = "dsp/"

ANDROID_NS = "{http://schemas.android.com/apk/res/android}"
SKIP_DIRS = {"build", "node_modules", ".gradle", ".kotlin", ".cxx", ".git"}


class Repo:
    """The working tree. `overlay` maps a path to new bytes, or to None for a deleted file."""

    def __init__(self, root: Path = ROOT, overlay: Optional[Mapping[str, Optional[bytes]]] = None):
        self.root = Path(root)
        self.overlay = dict(overlay or {})
        self._files: Optional[List[str]] = None
        self._packaging: Optional[List[str]] = None

    def git(self, *args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=self.root, check=True, capture_output=True, text=True
        ).stdout

    def _apply_overlay(self, found: Iterable[str], keep: Callable[[str], bool]) -> List[str]:
        names = set(found)
        for path, data in self.overlay.items():
            if data is None:
                names.discard(path)
            elif keep(path):
                names.add(path)
        return sorted(names)

    def files(self) -> List[str]:
        """Tracked files and new files that are not ignored."""
        if self._files is None:
            out = self.git("ls-files", "--cached", "--others", "--exclude-standard", "-z")
            found = (f for f in out.split("\0") if f and os.path.lexists(self.root / f))
            self._files = self._apply_overlay(found, lambda _: True)
        return self._files

    def packaging_files(self) -> List[str]:
        """Everything on disk in the Android trees except build output, gitignored or not."""
        if self._packaging is None:
            found = []
            for top in PACKAGING_ROOTS:
                for folder, dirs, names in os.walk(self.root / top):
                    dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
                    base = os.path.relpath(folder, self.root).replace(os.sep, "/")
                    found.extend(f"{base}/{n}" for n in names)
            tops = tuple(f"{t}/" for t in PACKAGING_ROOTS)
            self._packaging = self._apply_overlay(found, lambda p: p.startswith(tops))
        return self._packaging

    def read_bytes(self, path: str) -> Optional[bytes]:
        if path in self.overlay:
            return self.overlay[path]
        try:
            return (self.root / path).read_bytes()
        except OSError:
            return None

    def read(self, path: str) -> Optional[str]:
        data = self.read_bytes(path)
        return None if data is None else data.decode("utf-8", errors="replace")


def strip_comments(path: str, text: str) -> str:
    return blank(path, text, COMMENT)


def line_of(text: str, pos: int) -> int:
    return text.count("\n", 0, pos) + 1


def scan_code(
    repo: Repo, path: str, pattern: "re.Pattern[str]", hints: Tuple[bytes, ...]
) -> Iterable[Tuple[int, "re.Match[str]"]]:
    """Matches of `pattern` in the code of a text file, comments left out.

    Every match must contain one of the lowercase `hints`: a file with none is skipped quickly.
    """
    data = repo.read_bytes(path)
    if data is None or b"\0" in data:
        return
    lower = data.lower()
    if not any(h in lower for h in hints):
        return
    text = data.decode("utf-8", errors="replace")
    code = strip_comments(path, text)
    for m in pattern.finditer(code):
        yield line_of(code, m.start()), m


# ------------------------------------------------------------------------------------- checks

VENDOR_NAME = re.compile(
    r"\.aar$|qnn|snpe|litert|tflite|qaic|hexagon[-_ ]?sdk|lib(?:cdsp|adsp|mdsp|sdsp)rpc[^/]*\.so|libhtp[^/]*\.so",
    re.I,
)
VENDOR_CODE = re.compile(
    r"qnn|snpe|litert|tflite|tensorflow-?lite|qaic|hexagon[-_ ]?sdk|HEXAGON_TOOLS_ROOT|com\.qualcomm"
    r"|\bfileTree\b[^\n]*\.aar|@aar\b"
    r"|#\s*include\s*[<\"](?:HAP_|qurt|AEEStd|AEEstd|remote(?:64)?\.h|rpcmem\.h|dspqueue|hexagon_sim|DlSystem|DlContainer)[^>\"]*",
    re.I,
)
VENDOR_HINTS = (
    b"qnn", b"snpe", b"litert", b"tflite", b"tensorflow", b"qaic", b"hexagon", b"com.qualcomm", b".aar", b"@aar",
    b"hap_", b"qurt", b"aeestd", b"remote", b"rpcmem.h", b"dspqueue", b"dlsystem", b"dlcontainer",
)
PREBUILT = re.compile(r"\.(?:so(?:\.\d+)*|a|o|dll|dylib|aar|apk|dex)$", re.I)


def check_vendor_sdks(repo: Repo) -> List[str]:
    """No proprietary vendor SDK: files, prebuilt binaries, headers, coordinates or tools."""
    bad = []
    tracked = [f for f in repo.files() if f.startswith(VENDOR_ROOTS)]
    for path in sorted({*tracked, *repo.packaging_files()}):
        # Match the name inside the repo's own folders, so a vendor folder is caught too.
        if m := VENDOR_NAME.search(path):
            bad.append(f"{path}: vendor SDK file ({m[0]!r})")
    for path in tracked:
        if PREBUILT.search(path):
            bad.append(f"{path}: prebuilt binary in the source tree")
        if path.endswith(".md"):  # prose may name the SDKs we avoid
            continue
        for line, m in scan_code(repo, path, VENDOR_CODE, VENDOR_HINTS):
            bad.append(f"{path}:{line}: vendor SDK reference {m[0].strip()!r}")
    return bad


HMX_CODE = re.compile(r"\bmx(?:mem|clr|cvt|shl|swap|mac)\w*|\bcvt\.(?:hf|uh|ub|h|b)\s*=\s*acc\b|\bQ6_\w*mx\w*|hmx_hexagon_protos", re.I)
# ggml's hmx-utils.h was ported from haozixu/htp-ops-lib, which has no licence.
HMX_UNLICENSED = re.compile(r"hmx[-_]utils\w*|htp[-_]ops[-_]lib|haozixu", re.I)
# The only HMX header allowed is the one upstream LLVM installs next to clang.
HMX_INCLUDE = re.compile(r"#\s*include\s*([<\"][^>\"\n]*hmx[^>\"\n]*[>\"])", re.I)
HMX_LLVM_HEADER = "<hmx_hexagon_protos.h>"


def check_hmx(repo: Repo) -> List[str]:
    """HMX is clean-room code in dsp/ that states its sources; no unlicensed or SDK HMX code."""
    bad = []
    names = {f.rsplit("/", 1)[-1] for f in repo.files() if f.startswith("dsp/")}
    for path in repo.files():
        code = path.startswith(VENDOR_ROOTS) and not path.endswith(".md")
        if path.startswith(VENDOR_ROOTS) and HMX_UNLICENSED.search(path):
            bad.append(f"{path}: unlicensed HMX file")
        if not code:
            continue
        for line, m in scan_code(repo, path, HMX_UNLICENSED, (b"hmx", b"htp", b"haozixu")):
            bad.append(f"{path}:{line}: unlicensed HMX code {m[0]!r}")
        for line, m in scan_code(repo, path, HMX_INCLUDE, (b"hmx",)):
            header = m[1]
            ours = header.startswith('"') and header.strip('"').rsplit("/", 1)[-1] in names
            if header != HMX_LLVM_HEADER and not ours:
                bad.append(f"{path}:{line}: HMX header {header} is not from upstream LLVM or this repo")
        uses = next(iter(scan_code(repo, path, HMX_CODE, (b"mx", b"cvt"))), None)
        if uses is None:
            continue
        line, m = uses
        if not path.startswith(HMX_ROOT):
            bad.append(f"{path}:{line}: HMX use {m[0]!r} outside {HMX_ROOT}")
        elif "HMX provenance:" not in (repo.read(path) or ""):
            bad.append(f"{path}:{line}: HMX use {m[0]!r} without an 'HMX provenance:' comment naming its sources")
    return bad


def check_cargo_lock(repo: Repo) -> List[str]:
    """Cargo.lock holds the workspace crates and nothing else."""
    lock, manifest = repo.read("Cargo.lock"), repo.read("Cargo.toml")
    if lock is None or manifest is None:
        return ["Cargo.lock or Cargo.toml is missing"]
    block = re.search(r"^members\s*=\s*\[(.*?)\]", manifest, re.M | re.S)
    members = re.findall(r'"([^"]+)"', strip_comments("Cargo.toml", block[1])) if block else []
    bad, crates = [], set()
    for member in members:
        toml = repo.read(f"{member}/Cargo.toml")
        name = re.search(r'^\[package\][^\[]*?^name\s*=\s*"([^"]+)"', toml or "", re.M | re.S)
        if not name:
            bad.append(f"{member}/Cargo.toml: missing or has no package name")
            continue
        crates.add(name[1])
        if not member.startswith("crates/aegon-"):
            bad.append(f"Cargo.toml: workspace member {member} is not crates/aegon-*")
    locked = set()
    for entry in re.split(r"^\[\[package\]\]\s*$", lock, flags=re.M)[1:]:
        fields = dict(re.findall(r'^(\w+)\s*=\s*"([^"]*)"', entry, re.M))
        name = fields.get("name", "?")
        locked.add(name)
        if name not in crates or "source" in fields:
            bad.append(f"Cargo.lock: external dependency {name} {fields.get('version', '')}".rstrip())
    bad += [f"Cargo.lock: workspace crate {c} is missing" for c in sorted(crates - locked)]
    if not crates:
        bad.append("Cargo.toml: no workspace members found")
    return bad


C_FUNCTION = re.compile(r"\b(aegon_\w+)\s*\(")
RUST_FUNCTION = re.compile(
    r'(?P<attrs>(?:#\[[^\]]*\]\s*)*)(?P<vis>pub(?:\([^)]*\))?\s+)?(?:unsafe\s+)?extern\s+"C"\s+fn\s+(?P<name>aegon_\w+)'
)


def check_c_abi(repo: Repo) -> List[str]:
    """aegon.h copies are identical, and its functions are exactly the exports of aegon-abi."""
    header = repo.read_bytes(HEADER)
    if header is None:
        return [f"{HEADER}: missing"]
    bad = []
    copies = {f for f in (*repo.files(), *repo.packaging_files()) if f.endswith("/aegon.h")}
    for path in sorted({*copies, *HEADER_COPIES} - {HEADER}):
        data = repo.read_bytes(path)
        if data is None:
            bad.append(f"{path}: missing copy of {HEADER}")
        elif data != header:
            bad.append(f"{path}: differs from {HEADER}")

    declared = set(C_FUNCTION.findall(strip_comments(HEADER, header.decode("utf-8", "replace"))))
    exported: Dict[str, str] = {}
    for path in repo.files():
        if not (path.startswith(ABI_SRC) and path.endswith(".rs")) or path.startswith(f"{ABI_SRC}bin/"):
            continue
        code = strip_comments(path, repo.read(path) or "")
        for m in RUST_FUNCTION.finditer(code):
            name, where = m["name"], f"{path}:{line_of(code, m.start('name'))}"
            if not re.search(r"\bno_mangle\b", m["attrs"]) or (m["vis"] or "").strip() != "pub":
                bad.append(f"{where}: {name} must be #[no_mangle] pub")
            if name in exported:
                bad.append(f"{where}: {name} is also defined at {exported[name]}")
            exported[name] = where
    bad += [f"{HEADER}: {n} has no export in aegon-abi" for n in sorted(declared - exported.keys())]
    bad += [f"{exported[n]}: {n} is not declared in {HEADER}" for n in sorted(exported.keys() - declared)]
    if not declared:
        bad.append(f"{HEADER}: declares no aegon_* function")
    return bad


def check_packaging(repo: Repo) -> List[str]:
    """The ELF32 DSP library stays out of jniLibs, and the app manifest lets FastRPC load."""
    bad = [
        f"{path}: Hexagon ELF32 library under jniLibs (it belongs in assets/dsp/)"
        for path in sorted({*repo.files(), *repo.packaging_files()})
        if "/jniLibs/" in f"/{path}" and path.rsplit("/", 1)[-1].startswith("libaegon_dsp_skel")
    ]
    text = repo.read(BENCH_MANIFEST)
    if text is None:
        return bad + [f"{BENCH_MANIFEST}: missing"]
    try:
        app = ET.fromstring(text).find("application")
    except ET.ParseError as e:
        return bad + [f"{BENCH_MANIFEST}: not valid XML ({e})"]
    if app is None or app.get(f"{ANDROID_NS}extractNativeLibs") != "true":
        bad.append(f'{BENCH_MANIFEST}: <application> needs android:extractNativeLibs="true"')
    libs = [] if app is None else app.findall("uses-native-library")
    if not any(e.get(f"{ANDROID_NS}name") == "libcdsprpc.so" for e in libs):
        bad.append(f'{BENCH_MANIFEST}: needs <uses-native-library android:name="libcdsprpc.so" ... />')
    return bad


SHADER_NAME = re.compile(r'"((?:vk|probe)_\w+)"')
DP4A_LOOP = re.compile(r"\[([^\[\]]*)\]\s*\{\s*let dp4a_src\b")
DP4A_FUNCTION = re.compile(r"\bint\s+aegon_sdot4_acc\s*\(\s*uint\s+\w+\s*,\s*uint\s+\w+\s*,\s*int\s+\w+\s*\)\s*\{")


def check_shaders(repo: Repo) -> List[str]:
    """Every .comp is in shaders/ and compiled by a build.rs; DP4A shaders keep the function build.rs patches."""
    bad: List[str] = []
    registered: Set[str] = set()
    patched: Set[str] = set()
    for path in SHADER_BUILDS:
        text = repo.read(path)
        if text is None:
            bad.append(f"{path}: missing")
            continue
        code = strip_comments(path, text)
        registered.update(SHADER_NAME.findall(code))
        for block in DP4A_LOOP.findall(code):
            patched.update(SHADER_NAME.findall(block))
    if not patched:
        bad.append(f"{SHADER_BUILDS[0]}: found no DP4A shader list (did its layout change?)")

    seen: Dict[str, str] = {}
    for path in repo.files():
        if not path.endswith(".comp"):
            continue
        name = Path(path).stem
        if Path(path).parent != Path(SHADER_DIR):
            bad.append(f"{path}: shaders belong in {SHADER_DIR}")
        if name in seen:
            bad.append(f"{path}: same shader name as {seen[name]} (both compile to {name}.spv)")
        seen[name] = path
        if name not in registered:
            bad.append(f"{path}: not registered in {' or '.join(SHADER_BUILDS)}")
        has_function = bool(DP4A_FUNCTION.search(strip_comments(path, repo.read(path) or "")))
        if (name in patched or "dp4a" in name) and not has_function:
            bad.append(f"{path}: DP4A shader without `int aegon_sdot4_acc(uint, uint, int)`")
        if (has_function or "dp4a" in name) and name not in patched:
            bad.append(f"{path}: DP4A shader missing from the DP4A list, so build.rs would not patch it")
    bad += [f"build.rs registers {n}, but there is no {n}.comp" for n in sorted(registered - seen.keys())]
    return bad


HOME_PATH = re.compile(rb"/(?:home|Users)/[A-Za-z_][\w.-]*")


def check_portable_paths(repo: Repo) -> List[str]:
    """No path into somebody's home folder in a tracked file."""
    bad = []
    for path in repo.files():
        if path == "BENCHMARKS.md":
            continue
        data = repo.read_bytes(path) or b""
        for m in HOME_PATH.finditer(data):
            line = data.count(b"\n", 0, m.start()) + 1
            bad.append(f"{path}:{line}: hardcoded {m[0].decode()}")
    return bad


IGNORED_SAMPLES = (
    "build/x", "apps/aegon-bench/app/build/x", "android/aegon-sdk/build/x",
    ".gradle/x", "apps/aegon-bench/.gradle/x", ".kotlin/x", "apps/aegon-bench/.kotlin/x",
    "apps/aegon-bench/app/.cxx/x", ".local/x",
)
# What .ignore may hide from code search. Anything else it matches is a mistake.
SEARCH_NOISE = re.compile(
    r"BENCHMARKS\.md|.*\.(?:ttf|woff2)|site/index\.html"
    r"|apps/aegon-bench/app/src/test/resources/server-templates/.*(?<!\.py)"
)


def check_ignore_files(repo: Repo) -> List[str]:
    """.gitignore covers build output, matches no tracked file, and .ignore hides only noise."""
    gitignore, ignore = repo.read_bytes(".gitignore"), repo.read_bytes(".ignore")
    bad = [f"{n}: missing" for n, d in ((".gitignore", gitignore), (".ignore", ignore)) if d is None]
    names = "\0".join(repo.files()).encode()

    def matched(patterns: bytes, paths: bytes) -> List[str]:
        # An empty repository: only these patterns count, not nested or personal ignore files.
        with tempfile.TemporaryDirectory(prefix="aegon-policy-") as tmp:
            subprocess.run(["git", "init", "-q", tmp], check=True, capture_output=True)
            Path(tmp, ".gitignore").write_bytes(patterns)
            out = subprocess.run(
                ["git", "-c", f"core.excludesFile={os.devnull}", "check-ignore", "--no-index", "-z", "--stdin"],
                cwd=tmp, input=paths, capture_output=True,
            )
            if out.returncode not in (0, 1):  # 1: nothing matched
                raise RuntimeError(out.stderr.decode(errors="replace"))
        return [p for p in out.stdout.decode().split("\0") if p]

    if gitignore is not None:
        covered = set(matched(gitignore, "\0".join(IGNORED_SAMPLES).encode()))
        bad += [f".gitignore: does not cover {s[:-1]}" for s in IGNORED_SAMPLES if s not in covered]
        bad += [f".gitignore: matches the source file {p}" for p in matched(gitignore, names)]
    if ignore is not None:
        bad += [f".ignore: hides {p} from search" for p in matched(ignore, names) if not SEARCH_NOISE.fullmatch(p)]
    return bad


def check_agent_files(repo: Repo) -> List[str]:
    """AGENTS.md is the only agent instruction file, and the repository has no symlinks."""
    bad = [
        f"{p}: use AGENTS.md instead"
        for p in repo.files()
        if p.rsplit("/", 1)[-1].lower() in ("claude.md", "claude.local.md", "gemini.md")
    ]
    if repo.read("AGENTS.md") is None:
        bad.append("AGENTS.md: missing")
    bad += [f"{p}: symlink" for p in repo.files() if p not in repo.overlay and (repo.root / p).is_symlink()]
    return bad


GRADLEW_STOP = re.compile(r"\bgradlew\b[^\n;|&]*--" + r"stop\b")


def check_gradle_no_stop(repo: Repo) -> List[str]:
    """No tracked script or workflow stops the Gradle daemon (pass --no-daemon instead)."""
    bad = []
    for path in repo.files():
        if path.endswith(".md"):
            continue
        if not (path.endswith(".sh") or path.startswith((".github/workflows/", "scripts/"))):
            continue
        for line, m in scan_code(repo, path, GRADLEW_STOP, (b"gradlew",)):
            bad.append(f"{path}:{line}: forbidden {m[0].strip()!r} (use --no-daemon instead)")
    return bad


COMMENT_EXEMPT = re.compile(r"(?:.*/)?gradlew(?:\.bat)?")
API_DOCS = {
    "include/aegon.h": "c",
    "bindings/expo-aegon/android/src/main/cpp/include/aegon.h": "c",
}
API_DOC_ROOTS = (
    ("android/aegon-sdk/aegon-android/src/main/", ".kt", "kotlin"),
    ("bindings/expo-aegon/src/", ".ts", "typescript"),
    ("bindings/expo-aegon/android/src/main/", ".kt", "kotlin"),
)
DOC_MAX_LINES = 5
DOC_HEADER_MAX_LINES = 12
SAFETY_MAX_LINES = 5
RUST_UNSAFE = re.compile(r"\bunsafe\b")
RUST_ATTRIBUTE = re.compile(r"\s*#!?\[")
RUST_DOC_ATTRIBUTE = re.compile(r"#!?\s*\[\s*doc\s*=")
STALE_DOC = (
    (re.compile(r"\b(?:TODO|FIXME|HACK|XXX)\b"), "work marker"),
    (re.compile(r"\blines?\s+\d+|#L\d+|\.(?:rs|kt|ts|c|h|cpp|inc|comp|py):\d+", re.I), "line number"),
    (re.compile(r"\b(?:tok(?:ens?)?|[KMGT]i?B|[KMGT]bit)\s*/\s*s(?:ec(?:ond)?)?\b", re.I), "benchmark figure"),
    (re.compile(r"\d\s*(?:ms|us|\u00b5s|\u03bcs|ns)\b"), "timing figure"),
    (re.compile(r"\b20\d\d-"), "calendar date"),
    (re.compile(r"\b(?=[0-9a-f]*\d)(?=[0-9a-f]*[a-f])[0-9a-f]{7,40}\b"), "commit hash"),
)


class Comment(NamedTuple):
    start: int
    end: int
    line: int
    last_line: int
    text: str
    own_line: bool


def comment_blocks(text: str, found: Iterable[Token]) -> List[Comment]:
    blocks: List[Comment] = []
    for token in found:
        if token.kind != COMMENT:
            continue
        before = text[text.rfind("\n", 0, token.start) + 1 : token.start]
        body = text[token.start : token.end]
        line, own = line_of(text, token.start), not before.strip()
        last = blocks[-1] if blocks else None
        if (
            last and own and last.own_line and last.last_line == line - 1
            and body.startswith("//") and last.text.startswith("//")
        ):
            joined = text[last.start : token.end]
            blocks[-1] = Comment(last.start, token.end, last.line, line, joined, True)
        else:
            blocks.append(Comment(token.start, token.end, line, line + body.count("\n"), body, own))
    return blocks


def comment_words(comment: str) -> str:
    lines = (re.sub(r"^\s*(?://[/!]?|/\*+|\*(?!/))\s?", "", line) for line in comment.split("\n"))
    return "\n".join(re.sub(r"\s*\*+/\s*$", "", line) for line in lines).strip()


def stale_content(comment: str) -> List[str]:
    return [f"{what} {m[0]!r}" for pattern, what in STALE_DOC if (m := pattern.search(comment))]


def following_code(code: str, pos: int) -> Tuple[int, str]:
    end = code.find("\n", pos)
    if end < 0:
        return 0, ""
    rest = code[end + 1 :].split("\n", 40)
    for skipped, line in enumerate(rest):
        if line.strip():
            return skipped, line
    return len(rest), ""


def safety_violations(block: Comment, code: str) -> List[str]:
    if not block.own_line:
        return ["a SAFETY comment goes on its own line above the unsafe code"]
    bad = [f"SAFETY comment contains a {what}" for what in stale_content(block.text)]
    if block.last_line - block.line >= SAFETY_MAX_LINES:
        bad.append(f"SAFETY comment is longer than {SAFETY_MAX_LINES} lines")
    lines = code[block.end :].split("\n", 12)[1:]
    while lines and RUST_ATTRIBUTE.match(lines[0]):
        lines.pop(0)
    if not lines or not RUST_UNSAFE.search(lines[0]):
        bad.append("SAFETY comment is not directly above unsafe code")
    return bad


def api_language(path: str) -> Optional[str]:
    if path in API_DOCS:
        return API_DOCS[path]
    return next((lang for root, suffix, lang in API_DOC_ROOTS if path.startswith(root) and path.endswith(suffix)), None)


KOTLIN_MODIFIERS = (
    r"(?:(?:public|protected|open|abstract|sealed|data|enum|annotation|inner|value|fun|override|suspend|operator|infix"
    r"|inline|external|const|lateinit|final|companion|tailrec|expect|actual|vararg)\s+)*"
)
API_DECLARATION = {
    "c": re.compile(
        r"\s*(?:typedef\b|struct\b|enum\b|union\b|#\s*define\s+\w+|extern\b|AEGON_\w+\s*(?:=|,|$)"
        r"|(?:const\s+)?\w+(?:\s+\w+)*[\s*]+\(?\*?\w+\)?\s*(?:\(|\[[^\]]*\]\s*;|;|,))"
    ),
    "kotlin": re.compile(
        rf"\s*{KOTLIN_MODIFIERS}(?:(?:class|interface|object|fun|val|var|constructor|typealias)\b"
        r"|companion\s+object\b|[A-Z][A-Z0-9_]*\s*(?:\(|,|;|$)|\w+\s*:\s*\S)"
    ),
    "typescript": re.compile(
        r"\s*(?:export\b|(?:readonly\s+|static\s+|async\s+|get\s+|set\s+|public\s+)*[\w$'\"]+\??\s*[:(=,<]"
        r"|constructor\b|\|\s*\S|[A-Z]\w*\s*,?\s*$)"
    ),
}
API_HIDDEN = {
    "c": re.compile(r"^\s*static\b"),
    "kotlin": re.compile(r"\b(?:private|internal)\b"),
    "typescript": re.compile(r"^\s*(?:(?:private|protected)\b|#)"),
}
API_CONTAINER = {
    "c": re.compile(r"\b(?:struct|enum|union)\b|\bextern\b"),
    "kotlin": re.compile(r"\b(?:class|interface|object)\b"),
    "typescript": re.compile(r"^\s*export\b|^\s*(?:readonly\s+)?\w+\??\s*:\s*$"),
}


KOTLIN_KEYWORD = re.compile(r"\b(?:class|interface|object|fun|val|var|typealias|constructor)\b")


def is_hidden(language: str, declaration: str) -> bool:
    modifiers = KOTLIN_KEYWORD.split(declaration, maxsplit=1)[0] if language == "kotlin" else declaration
    return bool(API_HIDDEN[language].search(modifiers))


def open_containers(bare: str, pos: int) -> List[str]:
    stack: List[str] = []
    start = 0
    for m in re.finditer(r"[{};]", bare[:pos]):
        if m[0] == "{":
            stack.append(bare[start : m.start()].strip())
        elif m[0] == "}" and stack:
            stack.pop()
        start = m.end()
    return stack


def api_doc_violations(language: str, block: Comment, code: str, bare: str) -> List[str]:
    if not block.text.startswith("/**"):
        return ["use /** */ for public API docs; other comments are forbidden"]
    if not block.own_line:
        return ["a trailing doc comment is not attached to a declaration"]
    bad = [f"API doc contains a {what}" for what in stale_content(block.text)]
    if not comment_words(block.text):
        bad.append("API doc is empty")
    count = block.last_line - block.line + 1
    if not code[: block.start].strip():
        if count > DOC_HEADER_MAX_LINES:
            bad.append(f"file header is {count} lines (max {DOC_HEADER_MAX_LINES})")
        return bad
    if count > DOC_MAX_LINES:
        bad.append(f"API doc is {count} lines (max {DOC_MAX_LINES})")
    skipped, line = following_code(bare, block.end)
    if skipped:
        return [*bad, "API doc is not directly above a declaration"]
    rest = bare[bare.find("\n", block.end) + 1 :]
    while m := re.match(r"\s*@[\w.:]+(?:\([^()]*(?:\([^()]*\)[^()]*)*\))?\s*", rest):
        rest = rest[m.end() :]
    line = rest.split("\n", 1)[0]
    if is_hidden(language, line):
        bad.append("API doc on a declaration that is not public")
    elif not API_DECLARATION[language].match(line):
        bad.append("API doc is not directly above a declaration")
    for opener in open_containers(bare, block.start):
        header = opener.split("\n\n")[-1]
        if not API_CONTAINER[language].search(header):
            bad.append("API doc inside a function body")
            break
        if is_hidden(language, header):
            bad.append("API doc inside a type that is not public")
            break
    return bad


def check_comments(repo: Repo) -> List[str]:
    bad = []
    for path in repo.files():
        if scanner_for(path) is None or COMMENT_EXEMPT.fullmatch(path):
            continue
        text = repo.read(path) or ""
        try:
            found = tokens(path, text)
        except (SyntaxError, ValueError) as e:
            bad.append(f"{path}: cannot be read as source ({e})")
            continue
        for token in found:
            if token.kind == DOCSTRING:
                bad.append(f"{path}:{line_of(text, token.start)}: docstring in internal code")
        blocks = comment_blocks(text, found)
        if path.endswith(".rs") and "doc" in text:
            hidden = blank(path, text, COMMENT, STRING)
            bad += [
                f"{path}:{line_of(hidden, m.start())}: doc attribute in internal code"
                for m in RUST_DOC_ATTRIBUTE.finditer(hidden)
            ]
        if not blocks:
            continue
        language = api_language(path)
        code = blank(path, text, COMMENT)
        bare = blank(path, text, COMMENT, STRING)
        provenance = False
        for block in blocks:
            words = comment_words(block.text)
            where = f"{path}:{block.line}"
            if path.endswith(".rs") and block.text.startswith("// SAFETY:"):
                bad += [f"{where}: {what}" for what in safety_violations(block, bare)]
            elif path.startswith(HMX_ROOT) and words.startswith("HMX provenance:") and not provenance:
                provenance = True
            elif language:
                bad += [f"{where}: {what}" for what in api_doc_violations(language, block, code, bare)]
            else:
                bad.append(f"{where}: comment {words.split(chr(10))[0][:60]!r}")
    return bad


CHECKS: Dict[str, Callable[[Repo], List[str]]] = {
    "vendor-sdks": check_vendor_sdks,
    "hmx": check_hmx,
    "cargo-lock": check_cargo_lock,
    "c-abi": check_c_abi,
    "packaging": check_packaging,
    "shaders": check_shaders,
    "portable-paths": check_portable_paths,
    "ignore-files": check_ignore_files,
    "agent-files": check_agent_files,
    "gradle-no-stop": check_gradle_no_stop,
    "comments": check_comments,
}

DESCRIPTIONS: Dict[str, str] = {
    "vendor-sdks": "No proprietary vendor SDK: files, prebuilt binaries, headers, coordinates or tools.",
    "hmx": "HMX is clean-room code in dsp/ that states its sources; no unlicensed or SDK HMX code.",
    "cargo-lock": "Cargo.lock holds the workspace crates and nothing else.",
    "c-abi": "aegon.h copies are identical, and its functions are exactly the exports of aegon-abi.",
    "packaging": "The ELF32 DSP library stays out of jniLibs, and the app manifest lets FastRPC load.",
    "shaders": "Every .comp is in shaders/ and compiled by a build.rs; DP4A shaders keep the function build.rs patches.",
    "portable-paths": "No path into somebody's home folder in a tracked file.",
    "ignore-files": ".gitignore covers build output, matches no tracked file, and .ignore hides only noise.",
    "agent-files": "AGENTS.md is the only agent instruction file, and the repository has no symlinks.",
    "gradle-no-stop": "No tracked script or workflow stops the Gradle daemon (pass --no-daemon instead).",
    "comments": "Code has no comments or docstrings; public API docs are short, attached and cannot go stale.",
}

for contract, contract_check, contract_description in CONTRACTS:
    CHECKS[contract] = contract_check
    DESCRIPTIONS[contract] = contract_description


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=USAGE)
    parser.add_argument("--root", type=Path, default=ROOT, help="repository to check (default: this one)")
    parser.add_argument("--list", action="store_true", help="name the checks and exit")
    args = parser.parse_args(argv)
    if args.list:
        for name in CHECKS:
            print(f"{name:15} {DESCRIPTIONS[name]}")
        return 0

    start, repo, failed = time.monotonic(), Repo(args.root), 0
    for name, check in CHECKS.items():
        violations = check(repo)
        print(f"{'FAIL' if violations else 'ok':4} {name}")
        for v in violations:
            print(f"       {v}")
        failed += bool(violations)
    verdict = f"{failed} of {len(CHECKS)} checks failed" if failed else f"all {len(CHECKS)} checks passed"
    print(f"Repo policy: {verdict} ({time.monotonic() - start:.1f}s)")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
