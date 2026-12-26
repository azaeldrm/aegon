from __future__ import annotations

import ast
import os
import re
import subprocess
import tempfile
from pathlib import Path

from gen_catalog import catalog_problems

from policy.repo import HMX_ROOT, VENDOR_ROOTS, Repo, scan_code, strip_comments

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


def check_vendor_sdks(repo: Repo) -> list[str]:
    bad = []
    tracked = [f for f in repo.files() if f.startswith(VENDOR_ROOTS)]
    for path in sorted({*tracked, *repo.packaging_files()}):
        if m := VENDOR_NAME.search(path):
            bad.append(f"{path}: vendor SDK file ({m[0]!r})")
    for path in tracked:
        if PREBUILT.search(path):
            bad.append(f"{path}: prebuilt binary in the source tree")
        if path.endswith(".md"):
            continue
        for line, m in scan_code(repo, path, VENDOR_CODE, VENDOR_HINTS):
            bad.append(f"{path}:{line}: vendor SDK reference {m[0].strip()!r}")
    return bad


HMX_CODE = re.compile(r"\bmx(?:mem|clr|cvt|shl|swap|mac)\w*|\bcvt\.(?:hf|uh|ub|h|b)\s*=\s*acc\b|\bQ6_\w*mx\w*|hmx_hexagon_protos", re.I)
HMX_UNLICENSED = re.compile(r"hmx[-_]utils\w*|htp[-_]ops[-_]lib|haozixu", re.I)
HMX_INCLUDE = re.compile(r"#\s*include\s*([<\"][^>\"\n]*hmx[^>\"\n]*[>\"])", re.I)
HMX_LLVM_HEADER = "<hmx_hexagon_protos.h>"


def check_hmx(repo: Repo) -> list[str]:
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


def check_cargo_lock(repo: Repo) -> list[str]:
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


HOME_PATH = re.compile(rb"/(?:home|Users)/[A-Za-z_][\w.-]*")


def check_portable_paths(repo: Repo) -> list[str]:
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
SEARCH_NOISE = re.compile(
    r"BENCHMARKS\.md|.*\.(?:ttf|woff2)|site/index\.html"
    r"|apps/aegon-bench/app/src/test/resources/server-templates/.*(?<!\.py)"
)


def check_ignore_files(repo: Repo) -> list[str]:
    gitignore, ignore = repo.read_bytes(".gitignore"), repo.read_bytes(".ignore")
    bad = [f"{n}: missing" for n, d in ((".gitignore", gitignore), (".ignore", ignore)) if d is None]
    names = "\0".join(repo.files()).encode()

    def matched(patterns: bytes, paths: bytes) -> list[str]:
        with tempfile.TemporaryDirectory(prefix="aegon-policy-") as tmp:
            subprocess.run(["git", "init", "-q", tmp], check=True, capture_output=True)
            Path(tmp, ".gitignore").write_bytes(patterns)
            out = subprocess.run(
                ["git", "-c", f"core.excludesFile={os.devnull}", "check-ignore", "--no-index", "-z", "--stdin"],
                cwd=tmp, input=paths, capture_output=True,
            )
            if out.returncode not in (0, 1):
                raise RuntimeError(out.stderr.decode(errors="replace"))
        return [p for p in out.stdout.decode().split("\0") if p]

    if gitignore is not None:
        covered = set(matched(gitignore, "\0".join(IGNORED_SAMPLES).encode()))
        bad += [f".gitignore: does not cover {s[:-1]}" for s in IGNORED_SAMPLES if s not in covered]
        bad += [f".gitignore: matches the source file {p}" for p in matched(gitignore, names)]
    if ignore is not None:
        bad += [f".ignore: hides {p} from search" for p in matched(ignore, names) if not SEARCH_NOISE.fullmatch(p)]
    return bad


def check_agent_files(repo: Repo) -> list[str]:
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


def check_gradle_no_stop(repo: Repo) -> list[str]:
    bad = []
    for path in repo.files():
        if path.endswith(".md"):
            continue
        if not (path.endswith(".sh") or path.startswith((".github/workflows/", "scripts/"))):
            continue
        for line, m in scan_code(repo, path, GRADLEW_STOP, (b"gradlew",)):
            bad.append(f"{path}:{line}: forbidden {m[0].strip()!r} (use --no-daemon instead)")
    return bad


def check_catalog(repo: Repo) -> list[str]:
    return catalog_problems(repo.read)


SINGLE_HOMES: tuple[tuple[str, tuple[str, ...], re.Pattern[str]], ...] = (
    (
        "scripts/policy/repo.py",
        ("Repo", "strip_comments", "line_of", "code_of", "scan_code", "evaluate", "split_top", "constants", "under"),
        re.compile(r"^scripts/.*\.(?:py|sh)$"),
    ),
    (
        "scripts/lib/calibration.py",
        ("split_passes", "_tool", "TOOLS", "TOOL_CHATS", "SYSTEM_PROMPTS", "TOOL_RESULTS"),
        re.compile(r"^scripts/.*\.(?:py|sh)$"),
    ),
    (
        "scripts/lib/loader.py",
        ("load_script",),
        re.compile(r"^scripts/.*\.(?:py|sh)$"),
    ),
    (
        "scripts/lib/cli.sh",
        (
            "require_opt_arg",
            "is_safe_version",
            "strip_v_prefix",
            "read_sha256_sidecar",
            "sha256_of_file",
            "resolve_android_home",
        ),
        re.compile(r"^(?:scripts|bindings|dsp)/.*\.sh$"),
    ),
    (
        "scripts/lib/elf.py",
        (
            "ElfError",
            "BUILD_PATH_RE",
            "read_cstr",
            "parse_elf_ident",
            "parse_elf64_details",
            "parse_elf64_pt_loads",
            "parse_elf64_dt_needed",
            "find_build_path_leaks",
        ),
        re.compile(r"^scripts/.*\.(?:py|sh)$"),
    ),
    (
        "scripts/lib/test_artifacts.py",
        ("make_elf32", "make_elf32_hexagon", "make_elf64", "make_minimal_elf64", "make_jar", "write_zip"),
        re.compile(r"^scripts/.*\.(?:py|sh)$"),
    ),
)


def _defined_names(path: str, text: str, wanted: frozenset[str]) -> set[str]:
    if not wanted:
        return set()
    if path.endswith(".py"):
        try:
            tree = ast.parse(text)
        except SyntaxError:
            pass
        else:
            found = {
                node.name
                for node in ast.walk(tree)
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name in wanted
            }
            for node in tree.body:
                if isinstance(node, ast.Assign):
                    for target in node.targets:
                        if isinstance(target, ast.Name) and target.id in wanted:
                            found.add(target.id)
                elif (
                    isinstance(node, ast.AnnAssign)
                    and node.value is not None
                    and isinstance(node.target, ast.Name)
                    and node.target.id in wanted
                ):
                    found.add(node.target.id)
            return found
    code = strip_comments(path, text)
    alt = "|".join(re.escape(name) for name in sorted(wanted))
    py_def = re.compile(rf"(?:^|[;\n\"'])\s*(?:async\s+)?(?:def|class)\s+({alt})\s*[:(]", re.M)
    py_assign = re.compile(rf"(?:^|\n)[ \t]*({alt})\s*(?::[^=\n]+)?=(?!=)", re.M)
    found = set(py_def.findall(code)) | set(py_assign.findall(code))
    if path.endswith((".sh", ".bash")):
        sh_def = re.compile(rf"(?:^|[;\n])\s*(?:function\s+({alt})(?:\s*\(\s*\)|\s*\{{|\s*$)|({alt})\s*\(\s*\))", re.M)
        for a, b in sh_def.findall(code):
            found.add(a or b)
    return found


def check_single_homes(repo: Repo) -> list[str]:
    bad: list[str] = []
    files = repo.files()
    for home, names, where in SINGLE_HOMES:
        wanted = frozenset(names)
        home_text = repo.read(home)
        if home_text is None:
            bad.append(f"{home}: missing")
        else:
            present = _defined_names(home, home_text, wanted)
            missing = [name for name in names if name not in present]
            if missing:
                bad.append(f"{home}: no longer defines {', '.join(missing)}")
        for path in files:
            if path == home or not where.search(path):
                continue
            text = repo.read(path)
            if text is None:
                continue
            for name in sorted(_defined_names(path, text, wanted)):
                bad.append(f"{path}: {name} belongs in {home}")
    return bad
