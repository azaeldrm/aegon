from __future__ import annotations

import ast
import functools
import operator
import os
import re
import subprocess
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Protocol

from policy.lexer import COMMENT, blank

ROOT = Path(__file__).resolve().parent.parent.parent

HEADER = "include/aegon.h"
HEADER_COPIES = ("bindings/expo-aegon/android/src/main/cpp/include/aegon.h",)
ABI_SRC = "crates/aegon-abi/src/"
BENCH_MANIFEST = "apps/aegon-bench/app/src/main/AndroidManifest.xml"
SHADER_DIR = "shaders/"
SHADER_BUILDS = ("crates/aegon-vulkan/build.rs", "crates/aegon-probe/build.rs")
VENDOR_ROOTS = ("apps/", "android/", "bindings/", "crates/", "dsp/")
PACKAGING_ROOTS = ("apps", "android", "bindings")
HMX_ROOT = "dsp/"
ANDROID_NS = "{http://schemas.android.com/apk/res/android}"
SKIP_DIRS = {"build", "node_modules", ".gradle", ".kotlin", ".cxx", ".git"}
SDK_KOTLIN = "android/aegon-sdk/aegon-android/src/main/java/dev/aegoninfer/aegon/"
SDK_JNI = "android/aegon-sdk/aegon-android/src/main/cpp/"
EXPO_KOTLIN = "bindings/expo-aegon/android/src/main/java/expo/modules/aegon/"
EXPO_JNI = "bindings/expo-aegon/android/src/main/cpp/"
APP_KOTLIN = "apps/aegon-bench/app/src/main/java/dev/aegon/chat/"
APP_JNI = "apps/aegon-bench/app/src/main/cpp/"
EXPO_TS = "bindings/expo-aegon/src/index.ts"
FLUTTER_ROOT = "bindings/flutter/aegon_flutter/"
FLUTTER_DART_CONTRACT = f"{FLUTTER_ROOT}lib/src/channel_contract.dart"
FLUTTER_KOTLIN_CONTRACT = f"{FLUTTER_ROOT}android/src/main/kotlin/dev/aegoninfer/aegon/flutter/AegonContract.kt"
FLUTTER_TYPES = f"{FLUTTER_ROOT}lib/src/types.dart"
FLUTTER_CHAT_TEMPLATE = f"{FLUTTER_ROOT}lib/src/chat_template.dart"
RUST_CHAT = "crates/aegon-core/src/chat.rs"
HEXAGON_SRC = "crates/aegon-hexagon/src/"
DSP_SRC = "dsp/aegon_dsp/"
VULKAN_SRC = "crates/aegon-vulkan/src/"


class Repo:
    def __init__(self, root: Path = ROOT, overlay: Mapping[str, bytes | None] | None = None):
        self.root = Path(root)
        self.overlay = dict(overlay or {})
        self._files: list[str] | None = None
        self._packaging: list[str] | None = None

    def git(self, *args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=self.root, check=True, capture_output=True, text=True
        ).stdout

    def _apply_overlay(self, found: Iterable[str], keep: Callable[[str], bool]) -> list[str]:
        names = set(found)
        for path, data in self.overlay.items():
            if data is None:
                names.discard(path)
            elif keep(path):
                names.add(path)
        return sorted(names)

    def files(self) -> list[str]:
        if self._files is None:
            out = self.git("ls-files", "--cached", "--others", "--exclude-standard", "-z")
            found = (f for f in out.split("\0") if f and os.path.lexists(self.root / f))
            self._files = self._apply_overlay(found, lambda _: True)
        return self._files

    def packaging_files(self) -> list[str]:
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

    def read_bytes(self, path: str) -> bytes | None:
        if path in self.overlay:
            return self.overlay[path]
        try:
            return (self.root / path).read_bytes()
        except OSError:
            return None

    def read(self, path: str) -> str | None:
        data = self.read_bytes(path)
        return None if data is None else data.decode("utf-8", errors="replace")


class Source(Protocol):
    def files(self) -> list[str]: ...

    def read(self, path: str) -> str | None: ...


@functools.lru_cache(maxsize=2048)
def strip_comments(path: str, text: str) -> str:
    return blank(path, text, COMMENT)


def code_of(repo: Source, path: str) -> str:
    return strip_comments(path, repo.read(path) or "")


def line_of(text: str, pos: int) -> int:
    return text.count("\n", 0, pos) + 1


def under(repo: Source, root: str, suffixes: tuple[str, ...]) -> list[str]:
    return [p for p in repo.files() if p.startswith(root) and p.endswith(suffixes)]


def scan_code(
    repo: Repo, path: str, pattern: re.Pattern[str], hints: tuple[bytes, ...]
) -> Iterable[tuple[int, re.Match[str]]]:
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


OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.FloorDiv: operator.floordiv,
    ast.Div: operator.floordiv,
    ast.Mod: operator.mod,
    ast.LShift: operator.lshift,
    ast.RShift: operator.rshift,
    ast.BitOr: operator.or_,
    ast.BitAnd: operator.and_,
    ast.BitXor: operator.xor,
}
INTEGER_SUFFIX = re.compile(r"\b(0x[0-9a-fA-F_]+|[0-9][0-9_]*)(?:_?[ui](?:8|16|32|64|size)|[uUlL]{1,3})?\b")
CAST = re.compile(r"\bas\s+\w+|\(\s*(?:u?int\d*_t|size_t|unsigned|int)\s*\)")


def evaluate(expression: str, names: Mapping[str, str], depth: int = 0) -> int | None:
    text = INTEGER_SUFFIX.sub(lambda m: m[1].replace("_", ""), CAST.sub("", expression)).strip()

    def visit(node: ast.expr) -> int:
        if isinstance(node, ast.Constant) and type(node.value) is int:
            return node.value
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -visit(node.operand)
        if isinstance(node, ast.BinOp) and type(node.op) in OPERATORS:
            return OPERATORS[type(node.op)](visit(node.left), visit(node.right))
        if isinstance(node, ast.Name) and node.id in names and depth < 8:
            value = evaluate(names[node.id], names, depth + 1)
            if value is not None:
                return value
        raise ValueError(expression)

    try:
        return visit(ast.parse(text, mode="eval").body)
    except (SyntaxError, ValueError, ZeroDivisionError):
        return None


def camel(name: str) -> str:
    return "".join(part.capitalize() for part in name.removesuffix("_t").split("_"))


def split_top(text: str) -> list[str]:
    parts, depth, start = [], 0, 0
    for i, ch in enumerate(text):
        depth += (ch in "(<[{") - (ch in ")]}" or (ch == ">" and text[i - 1] != "-"))
        if ch == "," and depth == 0:
            parts.append(text[start:i])
            start = i + 1
    return [p.strip() for p in [*parts, text[start:]] if p.strip()]


RUST_ENUM = re.compile(r"\benum\s+(\w+)\s*\{([^}]*)\}")
RUST_STRUCT = re.compile(r"\bstruct\s+(\w+)\s*\{([^}]*)\}")
RUST_CONST = re.compile(r"\bconst\s+([A-Z][A-Z0-9_]+)\s*:\s*(?:u8|u16|u32|u64|usize|i32|i64)\s*=\s*([^;]+);")
PYTHON_CONST = r"^([A-Z][A-Z0-9_]+)\s*=\s*(.+?)\s*$"


def constants(code: str, pattern: str) -> dict[str, str]:
    return {name: value.strip().strip("\"'") for name, value in re.findall(pattern, code, re.M)}


def upper_snake(name: str) -> str:
    return re.sub(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", "_", name).upper()


def snake(name: str) -> str:
    return re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", name).lower() + "_t"
