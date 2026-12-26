from __future__ import annotations

import ast
import functools
import operator
import re
from collections.abc import Callable, Mapping
from typing import Protocol

from source_lexer import COMMENT, STRING, blank

HEADER = "include/aegon.h"
ABI_SRC = "crates/aegon-abi/src/"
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
MIRRORED_KOTLIN = ("ModelFileDownloader.kt", "HexagonSupport.kt")
RUST_CHAT_FAMILY_MAP = {
    "Gemma4": ("gemma4",),
    "Qwen": ("qwen35",),
    "Qwen4": ("qwen4",),
    "MiniCpm5": ("minicpm5",),
    "Granite": ("granite4",),
    "Lfm2": (),
    "Lfm3": ("lfm3",),
    "Dory2": ("dory2",),
}
BINDING_ONLY_CHAT_FAMILIES = frozenset({"auto", "chatml"})
HEXAGON_SRC = "crates/aegon-hexagon/src/"
DSP_SRC = "dsp/aegon_dsp/"
VULKAN_SRC = "crates/aegon-vulkan/src/"


class Source(Protocol):
    def files(self) -> list[str]: ...

    def read(self, path: str) -> str | None: ...


@functools.lru_cache(maxsize=2048)
def without_comments(path: str, text: str) -> str:
    return blank(path, text, COMMENT)


def code_of(repo: Source, path: str) -> str:
    return without_comments(path, repo.read(path) or "")


def line_of(text: str, pos: int) -> int:
    return text.count("\n", 0, pos) + 1


def under(repo: Source, root: str, suffixes: tuple[str, ...]) -> list[str]:
    return [p for p in repo.files() if p.startswith(root) and p.endswith(suffixes)]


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


C_TO_RUST = {
    "void": "()",
    "int": "c_int",
    "int32_t": "i32",
    "uint32_t": "u32",
    "uint64_t": "u64",
    "size_t": "usize",
    "float": "f32",
    "double": "f64",
    "char": "c_char",
    "uint8_t": "u8",
}
RAW_ENUM = {"aegon_pack_profile_t": "c_int"}


def camel(name: str) -> str:
    return "".join(part.capitalize() for part in name.removesuffix("_t").split("_"))


def rust_type(c_type: str) -> str:
    words = re.sub(r"\s*\*\s*", " * ", c_type).split()
    pointers = words.count("*")
    const = "const" in words
    base = next(w for w in words if w not in ("const", "struct", "enum", "*"))
    mapped = "c_void" if base == "void" and pointers else C_TO_RUST.get(base, camel(base))
    for level in range(pointers):
        mapped = f"*{'const' if const and level == 0 else 'mut'} {mapped}"
    return mapped


def split_declarator(declaration: str) -> tuple[str, str]:
    m = re.fullmatch(r"(.*?)(\w+)", " ".join(declaration.split()))
    return (m[1].strip(), m[2]) if m else (declaration, "")


def normal_rust(text: str) -> str:
    text = re.sub(r"\b(?:std::ffi::|std::os::raw::|core::ffi::|crate::|super::)", "", " ".join(text.split()))
    return re.sub(r"Option<(AegonTokenCb|AegonPackProgressCb)>", r"\1", text)


def split_top(text: str) -> list[str]:
    parts, depth, start = [], 0, 0
    for i, ch in enumerate(text):
        depth += (ch in "(<[{") - (ch in ")]}" or (ch == ">" and text[i - 1] != "-"))
        if ch == "," and depth == 0:
            parts.append(text[start:i])
            start = i + 1
    return [p.strip() for p in [*parts, text[start:]] if p.strip()]


C_ENUM = re.compile(r"typedef\s+enum\s+(\w+)\s*\{([^}]*)\}\s*(\w+)\s*;")
C_STRUCT = re.compile(r"typedef\s+struct\s+(\w+)\s*\{([^}]*)\}\s*(\w+)\s*;")
C_PROTOTYPE = re.compile(r"^([\w][\w\s*]*?[\s*])(aegon_\w+)\s*\(([^)]*)\)\s*;", re.M)
RUST_ENUM = re.compile(r"\benum\s+(\w+)\s*\{([^}]*)\}")
RUST_STRUCT = re.compile(r"\bstruct\s+(\w+)\s*\{([^}]*)\}")
RUST_EXPORT = re.compile(r'\bextern\s+"C"\s+fn\s+(aegon_\w+)\s*\(')


def header_enums(repo: Source) -> dict[str, dict[str, int]]:
    enums = {}
    for m in C_ENUM.finditer(code_of(repo, HEADER)):
        pairs = (item.split("=") for item in split_top(m[2]))
        enums[m[3]] = {p[0].strip(): int(p[1], 0) for p in pairs if len(p) == 2}
    return enums


def header_define(repo: Source, name: str) -> str | None:
    m = re.search(rf"^#define\s+{name}\s+(\S.*?)\s*$", code_of(repo, HEADER), re.M)
    return m[1] if m else None


def rust_signature(code: str, start: int) -> tuple[list[str], str]:
    depth, end = 1, start
    while depth and end < len(code):
        depth += {"(": 1, ")": -1}.get(code[end], 0)
        end += 1
    parameters = [normal_rust(p.split(":", 1)[1]) for p in split_top(code[start : end - 1])]
    tail = code[end : code.index("{", end)]
    return parameters, normal_rust(tail.split("->", 1)[1]) if "->" in tail else "()"


def check_c_abi_types(repo: Source) -> list[str]:
    header = code_of(repo, HEADER)
    bad: list[str] = []
    rust_enums: dict[str, list[int]] = {}
    rust_structs: dict[str, list[tuple[str, str]]] = {}
    exports: dict[str, tuple[list[str], str]] = {}
    for path in under(repo, ABI_SRC, (".rs",)):
        code = code_of(repo, path)
        for m in RUST_ENUM.finditer(code):
            values = [item.split("=")[1] for item in split_top(m[2]) if "=" in item]
            rust_enums[m[1]] = [int(v.replace("_", ""), 0) for v in values if re.fullmatch(r"\s*-?\w+\s*", v)]
        for m in RUST_STRUCT.finditer(code):
            fields = [re.sub(r"#\[[^\]]*\]|\bpub(?:\([^)]*\))?\s", "", f).strip() for f in split_top(m[2])]
            rust_structs[m[1]] = [(n.strip(), normal_rust(t)) for n, t in (f.split(":", 1) for f in fields if ":" in f)]
        for m in RUST_EXPORT.finditer(code):
            exports[m[1]] = rust_signature(code, m.end())

    enums = header_enums(repo)
    for name, values in enums.items():
        ours = rust_enums.get(camel(name))
        if ours != list(values.values()):
            bad.append(f"{HEADER}: enum {name} is {list(values.values())}, Rust {camel(name)} is {ours}")
    structs = [m for m in C_STRUCT.finditer(header) if m[2].strip()]
    for m in structs:
        fields = [split_declarator(f) for f in m[2].split(";") if f.strip()]
        expected = [(name, rust_type(kind)) for kind, name in fields]
        ours = rust_structs.get(camel(m[3]))
        if ours is None:
            bad.append(f"{HEADER}: struct {m[3]} has no Rust {camel(m[3])}")
            continue
        for want, got in zip([*expected, ("end", "")], [*ours, ("end", "")], strict=False):
            if want != got:
                bad.append(f"{HEADER}: struct {m[3]} field {want[0]}: {want[1]} is {got[0]}: {got[1]} in Rust")
                break
    prototypes = 0
    for m in C_PROTOTYPE.finditer(header):
        if m[2] not in exports or m[1].split()[0] == "typedef":
            continue
        prototypes += 1
        kinds = [] if m[3].strip() == "void" else [split_declarator(p)[0] for p in split_top(m[3])]
        expected = [RAW_ENUM.get(kind, rust_type(kind)) for kind in kinds]
        parameters, result = exports[m[2]]
        if parameters != expected:
            bad.append(f"{HEADER}: {m[2]} takes {expected}, Rust takes {parameters}")
        if rust_type(m[1]) != result:
            bad.append(f"{HEADER}: {m[2]} returns {rust_type(m[1])}, Rust returns {result}")
    if not (enums and structs and prototypes):
        bad.append(f"{HEADER}: found no enums, structs or functions to compare")

    tier = code_of(repo, "crates/aegon-core/src/moe_ram_tier/mod.rs")
    levels = re.findall(r"^#define\s+AEGON_(TRIM_LEVEL_\w+)\s+(\d+)", header, re.M)
    for name, value in levels:
        if not re.search(rf"\bconst\s+{name}\s*:\s*i32\s*=\s*{value}\s*;", tier):
            bad.append(f"{HEADER}: AEGON_{name} is {value}, moe_ram_tier/mod.rs disagrees")
    return bad


def constants(code: str, pattern: str) -> dict[str, str]:
    return {name: value.strip().strip("\"'") for name, value in re.findall(pattern, code, re.M)}


def upper_snake(name: str) -> str:
    return re.sub(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", "_", name).upper()


def _check_flutter_mirrors(repo: Source, enums: Mapping[str, Mapping[str, int]], marker: str) -> list[str]:
    bad: list[str] = []
    dart_src = repo.read(FLUTTER_DART_CONTRACT)
    kotlin_src = repo.read(FLUTTER_KOTLIN_CONTRACT)
    dart_entries: dict[str, str] = {}
    kotlin_entries: dict[str, str] = {}
    if dart_src is None:
        bad.append(f"{FLUTTER_DART_CONTRACT}: missing")
    else:
        body = re.search(
            r"\babstract\s+final\s+class\s+AegonChannelContract\s*\{([^}]*)\}",
            without_comments(FLUTTER_DART_CONTRACT, dart_src),
            re.S,
        )
        dart_pat = re.compile(
            r"\bstatic\s+const\s+String\s+([a-z][A-Za-z0-9]*)\s*=\s*(?:'([^']*)'|\"([^\"]*)\")\s*;"
        )
        raw = dart_pat.findall(body[1]) if body else []
        extra = dart_pat.sub("", body[1]).strip() if body else "missing"
        dart_entries = {upper_snake(k): (v1 if v1 or not v2 else v2) for k, v1, v2 in raw}
        if not raw or len(dart_entries) != len(raw) or extra:
            bad.append(f"{FLUTTER_DART_CONTRACT}: AegonChannelContract must contain only static const String lowerCamel constants")
    if kotlin_src is None:
        bad.append(f"{FLUTTER_KOTLIN_CONTRACT}: missing")
    else:
        body = re.search(
            r"\binternal\s+object\s+AegonContract\s*\{([^}]*)\}",
            without_comments(FLUTTER_KOTLIN_CONTRACT, kotlin_src),
            re.S,
        )
        kt_pat = re.compile(r'\bconst\s+val\s+([A-Z][A-Z0-9_]*)\s*(?::\s*String\s*)?=\s*"([^"]*)"')
        raw = kt_pat.findall(body[1]) if body else []
        extra = kt_pat.sub("", body[1]).strip() if body else "missing"
        kotlin_entries = dict(raw)
        if not raw or len(kotlin_entries) != len(raw) or extra:
            bad.append(f"{FLUTTER_KOTLIN_CONTRACT}: AegonContract must contain only flat const val UPPER_SNAKE constants")
    if dart_entries and kotlin_entries and dart_entries != kotlin_entries:
        only_dart = sorted(dart_entries.keys() - kotlin_entries.keys())
        only_kt = sorted(kotlin_entries.keys() - dart_entries.keys())
        diff_vals = sorted(k for k in dart_entries.keys() & kotlin_entries.keys() if dart_entries[k] != kotlin_entries[k])
        parts = []
        if only_dart:
            parts.append(f"only in Dart: {only_dart}")
        if only_kt:
            parts.append(f"only in Kotlin: {only_kt}")
        if diff_vals:
            parts.append(f"value mismatch: {diff_vals}")
        bad.append(f"{FLUTTER_DART_CONTRACT}: AegonChannelContract differs from AegonContract ({'; '.join(parts)})")

    expected_errs = {name.removeprefix("AEGON_") for name, value in enums.get("aegon_status_t", {}).items() if value != 0}
    for path, entries in ((FLUTTER_DART_CONTRACT, dart_entries), (FLUTTER_KOTLIN_CONTRACT, kotlin_entries)):
        if not entries:
            continue
        actual_errs = {v for k, v in entries.items() if k.startswith("ERROR_")}
        missing_errs = sorted(expected_errs - actual_errs)
        if missing_errs:
            bad.append(f"{path}: missing aegon_status_t error codes {missing_errs}")

    types_src = repo.read(FLUTTER_TYPES)
    if types_src is None:
        bad.append(f"{FLUTTER_TYPES}: missing")
        return bad
    types_code = without_comments(FLUTTER_TYPES, types_src)
    for c_name, prefix, dart_enum in (
        ("aegon_backend_t", "AEGON_BACKEND_", "AegonBackend"),
        ("aegon_speculative_mode_t", "AEGON_SPECULATIVE_", "AegonSpeculativeMode"),
        ("aegon_pack_profile_t", "AEGON_PACK_", "AegonPackProfile"),
    ):
        want = {name.removeprefix(prefix).lower() for name in enums.get(c_name, {})}
        body = re.search(rf"\benum\s+{dart_enum}\b[^{{]*\{{([^;}}]*)", types_code, re.S)
        got = re.findall(r"\b[a-zA-Z_]\w*\s*\(\s*['\"]([^'\"]*)['\"]", body[1]) if body else []
        if not want or len(got) != len(set(got)) or set(got) != want:
            bad.append(f"{FLUTTER_TYPES}: {dart_enum} wire values are {got}, {HEADER} has {sorted(want)}")
    levels = re.findall(r"^#define\s+AEGON_TRIM_LEVEL_(\w+)\s+(\d+)", code_of(repo, HEADER), re.M)
    trim_want = {(c := camel(name.lower()))[:1].lower() + c[1:]: int(value) for name, value in levels}
    trim_body = re.search(r"\benum\s+AegonTrimLevel\b[^{]*\{([^;}]*)", types_code, re.S)
    trim_got = {n: int(v) for n, v in re.findall(r"\b([a-zA-Z_]\w*)\s*\(\s*(-?\d+)\s*\)", trim_body[1])} if trim_body else {}
    if not trim_want or trim_got != trim_want:
        bad.append(f"{FLUTTER_TYPES}: AegonTrimLevel is {trim_got}, {HEADER} has {trim_want}")
    dart_marker = re.search(r"\bconst\s+(?:String\s+)?aegonImageMarker\s*=\s*['\"]([^'\"]*)['\"]", types_code)
    if not marker or not dart_marker or dart_marker[1] != marker:
        bad.append(f"{FLUTTER_TYPES}: image marker differs from {HEADER} ({marker!r})")
    return bad


def _normalize_mirrored_kotlin(text: str) -> list[str]:
    return [
        line.lstrip()
        for line in text.splitlines()
        if not re.match(r"^\s*package\s+[\w.]+\s*$", line)
    ]


def _check_mirrored_kotlin(repo: Source) -> list[str]:
    bad: list[str] = []
    for name in MIRRORED_KOTLIN:
        sdk_path = f"{SDK_KOTLIN}{name}"
        expo_path = f"{EXPO_KOTLIN}{name}"
        sdk_src = repo.read(sdk_path)
        expo_src = repo.read(expo_path)
        if sdk_src is None:
            bad.append(f"{sdk_path}: missing")
        elif expo_src is None:
            bad.append(f"{expo_path}: missing mirror of {sdk_path}")
        elif _normalize_mirrored_kotlin(sdk_src) != _normalize_mirrored_kotlin(expo_src):
            bad.append(f"{expo_path}: differs from {sdk_path} (only package line and leading whitespace may differ)")
    return bad


def check_binding_mirrors(repo: Source) -> list[str]:
    bad: list[str] = []
    enums = header_enums(repo)
    levels = dict(re.findall(r"^#define\s+AEGON_(TRIM_LEVEL_\w+)\s+(\d+)", code_of(repo, HEADER), re.M))
    native = {
        path: constants(code_of(repo, path), r"\bconst\s+val\s+(\w+)\s*=\s*(\S+)")
        for path in (f"{EXPO_KOTLIN}AegonNative.kt", f"{APP_KOTLIN}engine/AegonNative.kt")
    }
    for name, value in levels.items():
        if native[f"{APP_KOTLIN}engine/AegonNative.kt"].get(name) != value:
            bad.append(f"{APP_KOTLIN}engine/AegonNative.kt: {name} must be {value} as in {HEADER}")
    trim_want = {name.removeprefix("TRIM_LEVEL_"): int(value) for name, value in levels.items()}
    trim_code = code_of(repo, f"{SDK_KOTLIN}AegonTrimLevel.kt")
    trim_body = re.search(r"\benum\s+class\s+AegonTrimLevel\b[^{]*\{(.*?)(?:;|\})", trim_code, re.S)
    trim_entries = re.findall(r"\b([A-Z][A-Z0-9_]*)\((-?\d+)\)", trim_body[1]) if trim_body else []
    trim_got = {name: int(value) for name, value in trim_entries}
    if not trim_want or trim_got != trim_want:
        bad.append(f"{SDK_KOTLIN}AegonTrimLevel.kt: AegonTrimLevel is {trim_got}, {HEADER} has {trim_want}")
    for c_name, prefix, file, kotlin, expo in (
        ("aegon_backend_t", "AEGON_BACKEND_", "Backend.kt", "Backend", "BACKEND_"),
        ("aegon_status_t", "AEGON_", "AegonStatus.kt", "AegonStatus", "STATUS_"),
        ("aegon_pack_profile_t", "AEGON_PACK_", "AegonPackProfile.kt", "AegonPackProfile", "PACK_PROFILE_"),
        ("aegon_speculative_mode_t", "AEGON_SPECULATIVE_", "AegonOptions.kt", "SpeculativeMode", "SPECULATIVE_"),
    ):
        want = {name.removeprefix(prefix): value for name, value in enums.get(c_name, {}).items()}
        code = code_of(repo, SDK_KOTLIN + file)
        body = re.search(rf"\benum\s+class\s+{kotlin}\b[^{{]*\{{(.*?)(?:;|\}})", code, re.S)
        entries = re.findall(r"\b([A-Z][A-Z0-9_]*)\((-?\d+)\)", body[1]) if body else []
        got = {name: int(value) for name, value in entries}
        if not want or got != want:
            bad.append(f"{SDK_KOTLIN}{file}: {kotlin} is {got}, {HEADER} has {want}")
        for path, values in native.items():
            ours = {k.removeprefix(expo): int(v) for k, v in values.items() if k.startswith(expo)}
            if ours != want:
                bad.append(f"{path}: {expo}* is {ours}, {HEADER} has {want}")
    script = code_of(repo, EXPO_TS)
    body = re.search(r"\benum\s+AegonStatusCode\s*\{([^}]*)\}", script)
    got = {n: int(v) for n, v in re.findall(r"(\w+)\s*=\s*(-?\d+)", body[1])} if body else {}
    want = {
        camel(name.removeprefix("AEGON_").removeprefix("ERR_").lower()): value
        for name, value in enums.get("aegon_status_t", {}).items()
    }
    if got != want:
        bad.append(f"{EXPO_TS}: AegonStatusCode is {got}, {HEADER} has {want}")
    marker = (header_define(repo, "AEGON_IMAGE_MARKER") or "").strip('"')
    for path in (
        "crates/aegon-core/src/vision.rs",
        f"{SDK_KOTLIN}AegonImage.kt",
        f"{EXPO_KOTLIN}AegonNative.kt",
        f"{APP_KOTLIN}engine/AegonNative.kt",
        EXPO_TS,
    ):
        found = re.search(r"\b(?:AEGON_)?IMAGE_MARKER\b[^=;\n]*=\s*[\"']([^\"']*)[\"']", code_of(repo, path))
        if not marker or not found or found[1] != marker:
            bad.append(f"{path}: image marker differs from {HEADER} ({marker!r})")
    bad.extend(_check_flutter_mirrors(repo, enums, marker))
    bad.extend(_check_mirrored_kotlin(repo))
    return bad


JNI_TYPES = {"I": "int", "J": "long", "F": "float", "D": "double", "Z": "boolean", "B": "byte", "V": "void"}
KOTLIN_TYPES = {
    "Int": "int", "Long": "long", "Float": "float", "Double": "double", "Boolean": "boolean",
    "ByteArray": "byte[]", "String": "java.lang.String",
}
JNI_LOOKUP = re.compile(r'Get(?:Static)?MethodID\(\s*(\w+)\s*,\s*"([\w<>]+)"\s*,\s*(?:"([^"]+)"|(\w+))\s*\)')
JNI_FORBIDDEN = re.compile(r"\b(?:NewStringUTF|GetStringUTFChars|GetPrimitiveArrayCritical|GetStringCritical)\s*\(")
KEEP_RULE = re.compile(r"-keep(?:classmembers)?\s+(?:class|interface)\s+([\w.*]+)[^{\n]*\{([^}]*)\}")


def jni_parameters(signature: str) -> list[str]:
    found = re.findall(r"(\[*)([IJFDZBV]|L[^;]+;)", signature[1 : signature.index(")")])
    return [
        (kind[1:-1].replace("/", ".") if kind[0] == "L" else JNI_TYPES[kind]) + "[]" * len(arrays)
        for arrays, kind in found
    ]


def kotlin_parameters(code: str, owner: str, method: str) -> list[str] | None:
    where = rf"\bclass\s+{owner}\b[^(\n]*\(" if method == "<init>" else rf"\bfun\s+{method}\s*\("
    m = re.search(where, code)
    if m is None:
        return None
    end = code.index(")", m.end())
    kinds = [p.split(":", 1)[1].split("=")[0].strip().rstrip("?") for p in split_top(code[m.end() : end])]
    return [KOTLIN_TYPES.get(kind, kind) for kind in kinds]


def check_jni(repo: Source) -> list[str]:
    bad: list[str] = []
    for jni, kotlin, rules in (
        (f"{SDK_JNI}aegon_jni.cpp", SDK_KOTLIN, "android/aegon-sdk/aegon-android/consumer-rules.pro"),
        (f"{EXPO_JNI}aegon_jni.cpp", EXPO_KOTLIN, "bindings/expo-aegon/android/consumer-rules.pro"),
        (f"{APP_JNI}aegon_jni.cpp", f"{APP_KOTLIN}engine/", "apps/aegon-bench/app/proguard-rules.pro"),
    ):
        code = code_of(repo, jni)
        for m in JNI_FORBIDDEN.finditer(blank(jni, code, STRING)):
            bad.append(f"{jni}:{line_of(code, m.start())}: {m[0].rstrip('(')} breaks on 4-byte UTF-8 or pins the heap")
        names = dict(re.findall(r'\b(k\w+)(?:\[\])?\s*=\s*"([^"]+)"', code))
        classes = dict(re.findall(r'(\w+)\s*=\s*env->FindClass\(\s*"?([\w/]+)"?\s*\)', code))
        source = "\n".join(code_of(repo, p) for p in under(repo, kotlin, (".kt",)))
        keep = [(m[1], " ".join(m[2].split())) for m in KEEP_RULE.finditer(code_of(repo, rules))]
        lookups = 0
        for m in JNI_LOOKUP.finditer(code):
            before = code[: m.start()]
            assigned = re.findall(rf'\b{m[1]}\s*=\s*env->FindClass\(\s*"?([\w/]+)"?\s*\)', before)
            owner = assigned[-1] if assigned else classes.get(m[1], "")
            owner = names.get(owner, owner)
            if owner.startswith("java/"):
                continue
            lookups += 1
            where = f"{jni}:{line_of(code, m.start())}"
            want = jni_parameters(m[3] or names.get(m[4], "()V"))
            simple = owner.rsplit("/", 1)[-1]
            got = kotlin_parameters(source, simple, m[2])
            if got != want:
                bad.append(f"{where}: {simple or 'callback'}.{m[2]} looks up {want}, Kotlin declares {got}")
            spelled = f"{m[2]}({', '.join(want)})"
            dotted = owner.replace("/", ".")
            package = f"{dotted.rpartition('.')[0]}.**"
            if not any(
                (spelled in body and (not dotted or kept == dotted)) or (dotted and kept == package and body == "*;")
                for kept, body in keep
            ):
                bad.append(f"{rules}: no keep rule for {dotted or 'the callback'} {spelled}")
        if not lookups:
            bad.append(f"{jni}: found no JNI lookups to compare")
        loads = re.findall(r'System\.loadLibrary\("(\w+)"\)', code_of(repo, f"{kotlin}AegonNative.kt"))
        if loads != ["aegon", "aegon_jni"]:
            bad.append(f"{kotlin}AegonNative.kt: must load aegon, then aegon_jni (loads {loads})")
    return bad


STRUCT_ALIASES = {
    "DspTop2": "aegon_top2_t",
    "StepLinkMem": "step_link_t",
    "Qwen35RestoreEntry": "memcpy_entry_t",
    "Qwen4RestoreEntry": "memcpy_entry_t",
    "Qwen4RestoreDesc": "qwen35_restore_desc_t",
    "DSparkLayerOff": "dspark_layer_off_t",
    "DSparkDesc": "dspark_desc_t",
    "DSparkOut": "dspark_out_t",
    "DFlashLayerOff": "dflash_layer_off_t",
    "DFlashDesc": "dflash_desc_t",
    "DFlashOut": "dflash_out_t",
}
RUST_CONST = re.compile(r"\bconst\s+([A-Z][A-Z0-9_]+)\s*:\s*(?:u8|u16|u32|u64|usize|i32|i64)\s*=\s*([^;]+);")
C_DEFINE = re.compile(r"^#\s*define\s+([A-Z][A-Z0-9_]+)[ \t]+(\S.*?)\s*$", re.M)
RUST_SIZE = re.compile(r"size_of::<(\w+)>\(\)\s*==\s*([^,)]+)")
C_SIZE = re.compile(r"_Static_assert\(\s*sizeof\((\w+)\)\s*==\s*([^,]+),")
RPC_INVOKE = re.compile(r"\brpc\s*\.\s*invoke(?:_untimed)?\(\s*[\w.]*handle\s*,\s*(\d+|[A-Z][A-Z0-9_]+)\s*,")


UDMA_PRIVILEGED = re.compile(r"\b(?:dmcfgrd|dmcfgwr|dmsyncht|dmtlbsynch)\b")


def snake(name: str) -> str:
    return re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", name).lower() + "_t"


def check_dsp_abi(repo: Source) -> list[str]:
    bad: list[str] = []
    rust_paths = under(repo, HEXAGON_SRC, (".rs",))
    rust = {p: code_of(repo, p) for p in rust_paths}
    dsp = {p: code_of(repo, p) for p in under(repo, DSP_SRC, (".c", ".inc", ".h"))}
    c_names = {name: value for code in dsp.values() for name, value in C_DEFINE.findall(code)}
    c_names.pop("NULL", None)
    all_rust = {name: value for code in rust.values() for name, value in RUST_CONST.findall(code)}
    shared = 0
    for path, code in rust.items():
        local = {**all_rust, **dict(RUST_CONST.findall(code))}
        for name, value in RUST_CONST.findall(code):
            if name not in c_names:
                continue
            ours, theirs = evaluate(value, local), evaluate(c_names[name], c_names)
            if ours is None or theirs is None:
                continue
            shared += 1
            if ours != theirs:
                bad.append(f"{path}: {name} is {ours}, dsp/ defines {theirs}")

    c_sizes: dict[str, int] = {}
    for code in dsp.values():
        for name, value in C_SIZE.findall(code):
            size = evaluate(re.sub(r"\bsizeof\(float\)", "4", value), c_names)
            if size is not None:
                c_sizes[name] = size
    pairs = 0
    for path, code in rust.items():
        local = {**all_rust, **dict(RUST_CONST.findall(code))}
        for name, value in RUST_SIZE.findall(code):
            c_name = STRUCT_ALIASES.get(name, snake(name))
            size = evaluate(value, local)
            if c_name not in c_sizes or size is None:
                continue
            pairs += 1
            if size != c_sizes[c_name]:
                bad.append(f"{path}: {name} is {size} bytes, {c_name} is {c_sizes[c_name]} in dsp/")

    skeleton = f"{DSP_SRC}aegon_dsp_skel.c"
    handled = {int(n) for n in re.findall(r"\bcase\s+(\d+)\s*:", dsp.get(skeleton, ""))}
    methods = 0
    for path, code in rust.items():
        for m in RPC_INVOKE.finditer(code):
            number = evaluate(m[1], {**all_rust, **dict(RUST_CONST.findall(code))})
            if number is None:
                continue
            methods += 1
            if number not in handled or number > 31:
                bad.append(f"{path}:{line_of(code, m.start())}: FastRPC method {number} is not handled by {skeleton}")
    for path, code in dsp.items():
        for m in UDMA_PRIVILEGED.finditer(code):
            bad.append(f"{path}:{line_of(code, m.start())}: {m[0]} is privileged and kills the unsigned PD")
    banks = re.findall(r"\bg_ctx\.udma_desc_vtcm\s*=(?!=)\s*([^;]+);", dsp.get(f"{DSP_SRC}skel_init.inc", ""))
    if not banks or any(value.strip() not in ("g_udma_desc_ddr", "NULL", "0") for value in banks):
        bad.append(f"{DSP_SRC}skel_init.inc: UDMA descriptors must live in g_udma_desc_ddr (dmstart from VTCM crashes)")
    steps = re.search(r"\bQ4_TRUNK_STEPS\s*:\s*\[&str;\s*(\d+)\]", "\n".join(rust.values()))
    timers = re.search(r"\benum\s*\w*\s*\{([^}]*\bQ4T_COUNT)\b", dsp.get(f"{DSP_SRC}skel_qwen4_moe.inc", ""))
    if not steps or not timers or len(re.findall(r"\bQ4T_\w+", timers[1])) - 2 != int(steps[1]):
        bad.append(f"{DSP_SRC}skel_qwen4_moe.inc: Q4T_* timers and Q4_TRUNK_STEPS in desc.rs differ in number")
    rotations = set(re.findall(r"\bhad_log2\s*==\s*(\d+)u", dsp.get(f"{DSP_SRC}fwht_hvx.inc", "")))
    accepted = re.search(r"\bmatch\s+had_log2\s*\{\s*([\d\s|]+)=>", code_of(repo, "crates/aegon-core/src/format.rs"))
    if not accepted or set(re.findall(r"\d+", accepted[1])) - {"0"} != rotations:
        bad.append(f"{DSP_SRC}fwht_hvx.inc: handles had_log2 {sorted(rotations)}, format.rs accepts other values")
    if not (shared and pairs and methods):
        bad.append(f"{HEXAGON_SRC}: found no constants, structs or methods shared with dsp/")
    return bad


MAX_BINDINGS = 8
MAX_PUSH_BYTES = 128
MAX_WORKGROUP = 1024
NO_SUBGROUPS = re.compile(
    r"vk_(?:attn_q8|attn_q8_combine|deltanet_verify|dspark_\w+|moe_group|moe_topk|mtp_\w+|quant_act_verify)"
)
SAME_INTERFACE = (("vk_vis_attn_f16", "vk_vis_attn_f32"), ("vk_vis_gemm_f16", "vk_vis_gemm_f32"))
SAME_SOFTCAP = ("vk_softcap", "vk_argmax_s1")
PUSH_BLOCK = re.compile(r"layout\s*\(\s*push_constant\s*\)\s*uniform\s+\w+\s*\{([^}]*)\}")
PUSH_FIELD = re.compile(r"\b(?:uint|int|float)\s+(\w+(?:\s*,\s*\w+)*)\s*;")
PIPELINE = re.compile(
    r"\b(?:make_pipe\w*|create_compute_pipeline\w*)\(\s*SPV_(\w+)\s*,\s*(\d+)\s*,\s*"
    r"(?:(\d+)|(?:std::mem::)?size_of::<(?:\w+::)*(\w+)>\(\)(?:\s+as\s+u32)?)\s*[,)]"
)


def check_shader_abi(repo: Source) -> list[str]:
    bad: list[str] = []
    shaders: dict[str, tuple[int, int]] = {}
    sources: dict[str, str] = {}
    for path in repo.files():
        if not path.endswith(".comp"):
            continue
        code = code_of(repo, path)
        block = PUSH_BLOCK.search(code)
        push = 0
        if block:
            push = 4 * sum(len(names.split(",")) for names in PUSH_FIELD.findall(block[1]))
            if PUSH_FIELD.sub("", block[1]).strip():
                bad.append(f"{path}: push constants must be uint, int or float scalars")
        if push > MAX_PUSH_BYTES:
            bad.append(f"{path}: {push} bytes of push constants (Vulkan 1.1 guarantees {MAX_PUSH_BYTES})")
        bindings = {int(n) for n in re.findall(r"\bbinding\s*=\s*(\d+)", code)}
        if bindings and (bindings != set(range(len(bindings))) or len(bindings) > MAX_BINDINGS):
            bad.append(f"{path}: bindings {sorted(bindings)} must be 0..n with n <= {MAX_BINDINGS}")
        size = 1
        for value in re.findall(r"\blocal_size_[xyz]\s*=\s*(\d+)", code):
            size *= int(value)
        if size > MAX_WORKGROUP:
            bad.append(f"{path}: workgroup of {size} invocations (max {MAX_WORKGROUP})")
        name = path.rsplit("/", 1)[-1].removesuffix(".comp")
        shaders[name] = (len(bindings), push)
        sources[name] = " ".join(code.split())
        if NO_SUBGROUPS.fullmatch(name) and re.search(r"subgroup", code):
            bad.append(f"{path}: subgroup operations give wrong results here on Adreno; use shared memory")

    for a, b in SAME_INTERFACE:
        pushes = [m[1] if (m := PUSH_BLOCK.search(sources.get(n, ""))) else None for n in (a, b)]
        if pushes[0] is None or pushes[0] != pushes[1] or shaders[a] != shaders[b]:
            bad.append(f"shaders/{a}.comp: push constants and bindings must equal {b}.comp")
    formulas = [re.findall(r"=\s*(tanh\([^;]*);", sources.get(name, "")) for name in SAME_SOFTCAP]
    if not formulas[0] or formulas[0] != formulas[1]:
        bad.append("shaders/vk_softcap.comp: the softcap formula must equal vk_argmax_s1.comp")

    rust = {p: code_of(repo, p) for p in under(repo, VULKAN_SRC, (".rs",))}
    structs: dict[str, int] = {}
    for code in rust.values():
        for m in RUST_STRUCT.finditer(code):
            kinds = [f.rsplit(":", 1)[-1].strip() for f in split_top(m[2])]
            if m[1].endswith("Push") and all(k in ("u32", "i32", "f32") for k in kinds):
                structs[m[1]] = 4 * len(kinds)
    compared = 0
    for path, code in rust.items():
        for m in PIPELINE.finditer(code):
            shader = f"vk_{m[1].lower()}"
            push = int(m[3]) if m[3] else structs.get(m[4])
            if shader not in shaders or push is None:
                continue
            compared += 1
            if (int(m[2]), push) != shaders[shader]:
                where = f"{path}:{line_of(code, m.start())}"
                bad.append(
                    f"{where}: {shader} is created with {m[2]} bindings and {push} push bytes, "
                    f"the shader has {shaders[shader][0]} and {shaders[shader][1]}"
                )
    if not compared:
        bad.append(f"{VULKAN_SRC}: found no pipelines to compare with shaders/")
    return bad


def variants(code: str, function: str, owner: str) -> set[str]:
    m = re.search(rf"\bfn\s+{function}\b[^{{]*\{{", code)
    if m is None:
        return set()
    depth, end = 1, m.end()
    while depth and end < len(code):
        depth += {"{": 1, "}": -1}.get(code[end], 0)
        end += 1
    return set(re.findall(rf"\b{owner}::(\w+)", code[m.end() : end]))


def check_engine_rules(repo: Source) -> list[str]:
    bad: list[str] = []
    for path in under(repo, "crates/", (".rs",)):
        text = repo.read(path) or ""
        if "MADV_PAGEOUT" in text and "MADV_PAGEOUT" in code_of(repo, path):
            bad.append(f"{path}: MADV_PAGEOUT thrashes zRAM (quantized weights do not compress); use MADV_DONTNEED")
    for path in (f"{HEXAGON_SRC}{n}.rs" for n in ("dspark_dsp", "dflash_dsp", "mtp_gemma4_dsp", "mtp_qwen35_dsp")):
        code = code_of(repo, path)
        owners = 0
        for m in RUST_STRUCT.finditer(code):
            fields = split_top(m[2])
            maps = [i for i, f in enumerate(fields) if re.search(r":\s*(?:Option<)?RpcmemMapping\b", f)]
            model = [i for i, f in enumerate(fields) if re.search(r"\bmodel\s*:\s*Arc<", f)]
            if maps and model:
                owners += 1
                if min(model) < max(maps):
                    bad.append(f"{path}: {m[1]} must declare its RpcmemMapping fields before `model`: they unmap on drop")
        if not owners:
            bad.append(f"{path}: found no drafter that owns RpcmemMapping fields and a model")
    model = variants(code_of(repo, f"{ABI_SRC}model.rs"), "supports_vision", "ModelInner")
    session = variants(code_of(repo, f"{ABI_SRC}session_inner.rs"), "supports_prefill_spans", "SessionInner")
    if not model or model - session:
        bad.append(f"{ABI_SRC}model.rs: supports_vision allows {sorted(model - session)}, supports_prefill_spans does not")
    return bad


FORMAT = "crates/aegon-core/src/format.rs"
FORMAT_NAMES = (
    "AEGON_VERSION", "HEADER_SIZE", "TENSOR_ENTRY_SIZE", "DATA_ALIGN", "EXPERT_ALIGN",
    "TENSOR_FLAG_HAD_MASK", "TENSOR_FLAG_EXPERT_ALIGN_4K", "TENSOR_FLAG_VALID_MASK",
)
PYTHON_CONST = r"^([A-Z][A-Z0-9_]+)\s*=\s*(.+?)\s*$"
MAGIC = "AEGON\\0\\x01\\0"


def discriminants(code: str, name: str) -> dict[int, str]:
    m = re.search(rf"\benum\s+{name}\s*\{{([^}}]*)\}}", code)
    return {int(value): key for key, value in re.findall(r"(\w+)\s*=\s*(\d+)", m[1])} if m else {}


def _decode_str_literal(raw: str) -> str:
    return raw.replace("\\n", "\n").replace("\\r", "\r").replace("\\t", "\t").replace('\\"', '"').replace("\\'", "'").replace("\\\\", "\\")


def _extract_kt_thinking(code: str, prefix: str) -> dict[str, tuple[str, str]]:
    m = re.search(r"\bfun\s+assistantThinkingSuffix\b[^{]*=\s*when\s*\([^)]*\)\s*\{([^}]*)\}", code, re.S)
    if not m:
        return {}
    result: dict[str, tuple[str, str]] = {}
    pat = re.compile(
        r"((?:(?:" + re.escape(prefix) + r")?[A-Z][A-Z0-9_]*\s*,\s*)*(?:" + re.escape(prefix) + r")?[A-Z][A-Z0-9_]*)\s*->\s*"
        r"(?:if\s*\(\s*enableThinking\s*\)\s*\"((?:\\.|[^\"])*)\"\s*else\s*\"((?:\\.|[^\"])*)\"|\"((?:\\.|[^\"])*)\")",
        re.S,
    )
    for branch in pat.finditer(m[1]):
        if branch[4] is not None:
            pair = (_decode_str_literal(branch[4]), _decode_str_literal(branch[4]))
        else:
            pair = (_decode_str_literal(branch[2]), _decode_str_literal(branch[3]))
        for key in branch[1].split(","):
            name = key.strip().removeprefix(prefix).replace("_", "").lower()
            result[name] = pair
    return result


def _extract_dart_thinking(code: str) -> dict[str, tuple[str, str]]:
    m = re.search(r"\b_assistantThinkingSuffix\b[^=]*=>\s*switch\s*\([^)]*\)\s*\{([^}]*)\}", code, re.S)
    if not m:
        return {}
    result: dict[str, tuple[str, str]] = {}
    pat = re.compile(
        r"((?:AegonChatTemplate\.[a-zA-Z0-9_]+\s*\|\|\s*)*AegonChatTemplate\.[a-zA-Z0-9_]+)\s*=>\s*"
        r"(?:enableThinking\s*\?\s*'((?:\\.|[^'])*)'\s*:\s*'((?:\\.|[^'])*)'|'((?:\\.|[^'])*)')",
        re.S,
    )
    for branch in pat.finditer(m[1]):
        if branch[4] is not None:
            pair = (_decode_str_literal(branch[4]), _decode_str_literal(branch[4]))
        else:
            pair = (_decode_str_literal(branch[2]), _decode_str_literal(branch[3]))
        for key in branch[1].split("||"):
            name = key.strip().removeprefix("AegonChatTemplate.").replace("_", "").lower()
            result[name] = pair
    return result


def _extract_ts_thinking(code: str) -> dict[str, tuple[str, str]]:
    m = re.search(r"\bfunction\s+assistantThinkingSuffix\b[^{]*\{(.*?)\n\}", code, re.S)
    if not m:
        return {}
    result: dict[str, tuple[str, str]] = {}
    pat = re.compile(
        r"((?:case\s+'[^']+'\s*:\s*)+|default\s*:\s*)return\s+"
        r"(?:enableThinking\s*\?\s*'((?:\\.|[^'])*)'\s*:\s*'((?:\\.|[^'])*)'|'((?:\\.|[^'])*)')\s*;",
        re.S,
    )
    for branch in pat.finditer(m[1]):
        if branch[4] is not None:
            pair = (_decode_str_literal(branch[4]), _decode_str_literal(branch[4]))
        else:
            pair = (_decode_str_literal(branch[2]), _decode_str_literal(branch[3]))
        cases = re.findall(r"case\s+'([^']+)'\s*:", branch[1])
        if cases:
            for name in cases:
                result[name] = pair
        elif "default" in branch[1]:
            for name in ("gemma4", "chatml", "auto"):
                result.setdefault(name, pair)
    return result


def _extract_rust_thinking(code: str) -> dict[str, tuple[str, str]]:
    m = re.search(r"\bfn\s+thinking_suffix\s*\([^)]*\)\s*->\s*&'static\s+str\s*\{\s*match\s*\(\s*self\s*,\s*think\s*\)\s*\{([^}]*)\}", code, re.S)
    if not m:
        return {}
    pairs: dict[str, dict[bool, str]] = {}
    arm_pat = re.compile(r"\(\s*([^,]+)\s*,\s*(true|false|_)\s*\)\s*=>\s*\"((?:\\.|[^\"])*)\"")
    for arm in arm_pat.finditer(m[1]):
        val = _decode_str_literal(arm[3])
        for raw_variant in arm[1].split("|"):
            variant = raw_variant.strip().removeprefix("Self::")
            entry = pairs.setdefault(variant, {})
            if arm[2] == "_":
                entry[True] = val
                entry[False] = val
            else:
                entry[arm[2] == "true"] = val
    return {
        variant: (entry[True], entry[False])
        for variant, entry in pairs.items()
        if True in entry and False in entry
    }


def _check_chat_templates(repo: Source) -> list[str]:
    bad: list[str] = []
    app_path = f"{APP_KOTLIN}chat/ChatTemplate.kt"
    sdk_path = f"{SDK_KOTLIN}AegonChatTemplate.kt"
    expo_path = "bindings/expo-aegon/src/chatTemplate.ts"

    app = code_of(repo, app_path)
    expo = code_of(repo, expo_path)
    entries = re.search(r"\benum\s+class\s+ChatTemplate\w*\b[^{]*\{([^;}]*)", app)
    union = re.search(r"\btype\s+\w+\s*=\s*((?:\|?\s*'\w+'\s*)+);", expo)
    families = {e.replace("_", "").lower() for e in re.findall(r"^\s*([A-Z][A-Z0-9_]+)\b", entries[1], re.M)} if entries else set()
    if not families or not union or families != set(re.findall(r"'(\w+)'", union[1])):
        bad.append(f"{app_path}: template families differ from {expo_path}")

    sdk_src = repo.read(sdk_path)
    sdk_code = without_comments(sdk_path, sdk_src) if sdk_src is not None else ""
    if sdk_src is None:
        bad.append(f"{sdk_path}: missing")
    else:
        sdk_enum = re.search(r"\benum\s+class\s+AegonChatTemplate\b[^{]*\{([^;}]*)", sdk_code)
        sdk_families = {e.replace("_", "").lower() for e in re.findall(r"^\s*([A-Z][A-Z0-9_]+)\b", sdk_enum[1], re.M)} if sdk_enum else set()
        if not families or not sdk_families or sdk_families != families:
            bad.append(f"{sdk_path}: template families differ from {app_path}")

    flutter_chat_src = repo.read(FLUTTER_CHAT_TEMPLATE)
    flutter_code = without_comments(FLUTTER_CHAT_TEMPLATE, flutter_chat_src) if flutter_chat_src is not None else ""
    if flutter_chat_src is None:
        bad.append(f"{FLUTTER_CHAT_TEMPLATE}: missing")
    else:
        dart_enum = re.search(r"\benum\s+AegonChatTemplate\b[^{]*\{([^;}]*)", flutter_code, re.S)
        dart_families: set[str] = set()
        if dart_enum:
            for item in split_top(dart_enum[1]):
                stripped = re.sub(r"^\s*(?:@[\w.:]+(?:\([^)]*\))?\s+)*", "", item)
                if m := re.match(r"([a-zA-Z_]\w*)\b", stripped):
                    dart_families.add(m[1].replace("_", "").lower())
        if not families or not dart_families or dart_families != families:
            bad.append(f"{FLUTTER_CHAT_TEMPLATE}: template families differ from {app_path}")

    rust_src = repo.read(RUST_CHAT)
    rust_code = without_comments(RUST_CHAT, rust_src) if rust_src is not None else ""
    if rust_src is None:
        bad.append(f"{RUST_CHAT}: missing")
    else:
        rust_enum = re.search(r"\bpub\s+enum\s+ChatTemplate\s*\{([^}]*)\}", rust_code)
        rust_variants = {item.strip() for item in split_top(rust_enum[1]) if item.strip()} if rust_enum else set()
        if rust_variants != set(RUST_CHAT_FAMILY_MAP):
            bad.append(f"{RUST_CHAT}: ChatTemplate variants {sorted(rust_variants)} differ from mapping {sorted(RUST_CHAT_FAMILY_MAP)}")
        mapped_families = {f for mapped in RUST_CHAT_FAMILY_MAP.values() for f in mapped} | BINDING_ONLY_CHAT_FAMILIES
        if families and mapped_families != families:
            bad.append(f"{RUST_CHAT}: mapped chat families {sorted(mapped_families)} differ from {sorted(families)}")

    app_think = _extract_kt_thinking(app, "ChatTemplateFamily.")
    sdk_think = _extract_kt_thinking(sdk_code, "")
    dart_think = _extract_dart_thinking(flutter_code)
    ts_think = _extract_ts_thinking(expo)
    rust_think = _extract_rust_thinking(rust_code)

    for family in sorted(families - {"auto"}):
        sources = {
            app_path: app_think.get(family),
            sdk_path: sdk_think.get(family),
            FLUTTER_CHAT_TEMPLATE: dart_think.get(family),
            expo_path: ts_think.get(family),
        }
        ref = sdk_think.get(family)
        if ref is None:
            bad.append(f"{sdk_path}: missing thinking suffix for {family}")
            continue
        for src_path, got in sources.items():
            if got != ref:
                bad.append(f"{src_path}: thinking suffix for {family} is {got!r}, {sdk_path} has {ref!r}")

    if rust_src is not None:
        for rust_variant, mapped in RUST_CHAT_FAMILY_MAP.items():
            if not mapped:
                continue
            r_pair = rust_think.get(rust_variant)
            if r_pair is None:
                bad.append(f"{RUST_CHAT}: missing thinking suffix for {rust_variant}")
                continue
            for family in mapped:
                b_pair = sdk_think.get(family)
                if b_pair is not None and r_pair != b_pair:
                    bad.append(f"{RUST_CHAT}: thinking suffix for {rust_variant} is {r_pair!r}, {family} SDK has {b_pair!r}")
    return bad


def check_format(repo: Source) -> list[str]:
    bad: list[str] = []
    code = code_of(repo, FORMAT)
    ours = {name: evaluate(value, dict(RUST_CONST.findall(code))) for name, value in RUST_CONST.findall(code)}
    publish, calibrate = "scripts/publish_hf/validate.py", "scripts/calibrate-q4.py"
    python = {path: code_of(repo, path) for path in (publish, calibrate)}
    values = {path: dict(re.findall(PYTHON_CONST, text, re.M)) for path, text in python.items()}
    for path, names in (
        (publish, {name: name for name in FORMAT_NAMES}),
        (calibrate, {"HEADER_SIZE": "HEADER_SIZE", "TENSOR_ENTRY_SIZE": "ENTRY_SIZE"}),
    ):
        for name, theirs in names.items():
            value = evaluate(values[path].get(theirs, ""), values[path])
            if value is None or value != ours.get(name):
                bad.append(f"{path}: {theirs} is {value}, {FORMAT} has {name} = {ours.get(name)}")
        magic = re.search(r'\bMAGIC\s*=\s*b"([^"]*)"', python[path].replace("AEGON_MAGIC", "MAGIC"))
        if not magic or magic[1].replace("\\x00", "\\0") != MAGIC or f'*b"{MAGIC}"' not in code:
            bad.append(f"{path}: file magic differs from {FORMAT}")
    for table, name in (("ARCH_IDS", "ArchId"), ("DTYPES", "DType")):
        m = re.search(rf"^{table}[^=\n]*=\s*\{{([^}}]*)\}}", python[publish], re.M)
        theirs = {int(k): v for k, v in re.findall(r'(\d+)\s*:\s*"(\w+)"', m[1])} if m else {}
        if not theirs or theirs != discriminants(code, name):
            bad.append(f"{publish}: {table} differs from {name} in {FORMAT}")
    reader = f"{APP_KOTLIN}models/AegonHeaderReader.kt"
    kotlin = constants(code_of(repo, reader), r"\bconst\s+val\s+(\w+)\s*=\s*(\d+)")
    arches = {int(v): k.removeprefix("ARCH_").replace("_", "") for k, v in kotlin.items() if k.startswith("ARCH_")}
    if not arches or arches != {k: v.upper() for k, v in discriminants(code, "ArchId").items()}:
        bad.append(f"{reader}: ARCH_* differs from ArchId in {FORMAT}")
    for theirs, name in (("HEADER_SIZE", "HEADER_SIZE"), ("SUPPORTED_VERSION", "AEGON_VERSION")):
        if kotlin.get(theirs) != str(ours.get(name)):
            bad.append(f"{reader}: {theirs} differs from {name} in {FORMAT}")
    bad.extend(_check_chat_templates(repo))
    return bad


JNI_BUILDS = (
    f"{SDK_JNI}CMakeLists.txt",
    f"{APP_JNI}CMakeLists.txt",
    "bindings/expo-aegon/android/src/main/CMakeLists.txt",
)
JNI_FLAGS = ("-Wall", "-Werror", "-Wl,-z,max-page-size=16384", "-Wl,--exclude-libs,ALL", '"-l:${AEGON_PREBUILT_NAME}"')
FASTRPC_MANIFESTS = (
    "android/aegon-sdk/aegon-android/src/main/AndroidManifest.xml",
    "bindings/expo-aegon/android/src/main/AndroidManifest.xml",
)
FASTRPC_LIBRARY = re.compile(
    r"<uses-native-library(?=[^>]*android:name=\"libcdsprpc\.so\")(?=[^>]*android:required=\"false\")[^>]*/>"
)


def check_native_build(repo: Source) -> list[str]:
    bad = [f"{p}: missing {flag}" for p in JNI_BUILDS for flag in JNI_FLAGS if flag not in code_of(repo, p)]
    bad += [
        f'{p}: needs <uses-native-library android:name="libcdsprpc.so" android:required="false" />'
        for p in FASTRPC_MANIFESTS
        if not FASTRPC_LIBRARY.search(code_of(repo, p))
    ]
    gradle, plugin = "bindings/expo-aegon/android/build.gradle", "bindings/expo-aegon/plugin/withAegonAndroid.js"
    if not re.search(r"\buseLegacyPackaging\s*=?\s*true\b", code_of(repo, gradle)):
        bad.append(f"{gradle}: needs useLegacyPackaging = true")
    if not re.search(r"'expo\.useLegacyPackaging'\s*:\s*'true'", code_of(repo, plugin)):
        bad.append(f"{plugin}: needs 'expo.useLegacyPackaging': 'true'")
    script = "scripts/build-android.sh"
    code = code_of(repo, script)
    bad += [
        f"{script}: missing {flag}"
        for flag in ("-Wall -Werror", "-Wl,-z,max-page-size=16384", "-Wl,-soname,libaegon.so")
        if flag not in code
    ]
    remaps = re.findall(r"--remap-path-prefix=\$\{(\w+)", code)
    if remaps[:1] != ["HOME"] or "ROOT_DIR" not in remaps:
        bad.append(f"{script}: remap HOME first (rustc applies the last match, so a later HOME hides the others)")
    commit = re.search(r'^LLVM_COMMIT="([0-9a-f]{40})"', code_of(repo, "scripts/setup-toolchain.sh"), re.M)
    workflow = ".github/workflows/release-apk.yml"
    cached = re.search(r'\bLLVM_HEXAGON_DIR:\s*"llvm-hexagon-([0-9a-f]+)"', code_of(repo, workflow))
    if not commit or not cached or commit[1][:12] != cached[1]:
        bad.append(f"{workflow}: LLVM_HEXAGON_DIR must name LLVM_COMMIT of scripts/setup-toolchain.sh")
    return bad


CONTRACTS: tuple[tuple[str, Callable[[Source], list[str]], str], ...] = (
    ("c-abi-types", check_c_abi_types, "Enums, structs, signatures and trim levels in aegon.h equal those in Rust."),
    ("binding-mirrors", check_binding_mirrors, "Kotlin, Expo, TypeScript and Flutter repeat the enum values and contracts of aegon.h exactly."),
    ("jni", check_jni, "JNI lookups match Kotlin and the R8 keep rules, and use no Modified UTF-8 or critical calls."),
    ("dsp-abi", check_dsp_abi, "Constants, struct sizes and method numbers shared by Rust and dsp/ are equal."),
    ("shader-abi", check_shader_abi, "Shader bindings and push constants match their pipelines and Vulkan 1.1 limits."),
    ("aegon-format", check_format, "The .aegon constants and chat template names agree in Rust, Kotlin, TypeScript, Dart and Python."),
    ("native-build", check_native_build, "Zero warnings, 16 KB pages, private STL, bare sonames, path remapping, FastRPC manifests, LLVM cache key."),
    ("engine-rules", check_engine_rules, "No MADV_PAGEOUT, DSP mappings drop before the model, vision support agrees."),
)
