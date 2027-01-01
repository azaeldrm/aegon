from __future__ import annotations

import re

from policy.repo import (
    ABI_SRC,
    APP_KOTLIN,
    FLUTTER_CHAT_TEMPLATE,
    HEADER,
    HEADER_COPIES,
    PYTHON_CONST,
    RUST_CHAT,
    RUST_CONST,
    RUST_ENUM,
    RUST_STRUCT,
    SDK_KOTLIN,
    Repo,
    Source,
    camel,
    code_of,
    constants,
    evaluate,
    line_of,
    split_top,
    strip_comments,
    under,
)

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

C_FUNCTION = re.compile(r"\b(aegon_\w+)\s*\(")
RUST_FUNCTION = re.compile(
    r'(?P<attrs>(?:#\[[^\]]*\]\s*)*)(?P<vis>pub(?:\([^)]*\))?\s+)?(?:unsafe\s+)?extern\s+"C"\s+fn\s+(?P<name>aegon_\w+)'
)


def check_c_abi(repo: Repo) -> list[str]:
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
    exported: dict[str, str] = {}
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


C_TO_RUST = {
    "void": "()",
    "int": "c_int",
    "int32_t": "i32",
    "int64_t": "i64",
    "uint32_t": "u32",
    "uint64_t": "u64",
    "size_t": "usize",
    "float": "f32",
    "double": "f64",
    "char": "c_char",
    "uint8_t": "u8",
}
RAW_ENUM = {
    "aegon_status": "c_int",
    "aegon_route": "c_int",
    "aegon_pack_profile": "c_int",
}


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
    return re.sub(r"Option<(AegonLogFn|AegonHardwareFn|AegonTokenFn|AegonPackProgressFn)>", r"\1", text)


C_ENUM = re.compile(r"typedef\s+enum\s+(\w+)\s*\{([^}]*)\}\s*(\w+)\s*;")
C_STRUCT = re.compile(r"typedef\s+struct\s+(\w+)\s*\{([^}]*)\}\s*(\w+)\s*;")
C_PROTOTYPE = re.compile(r"^([\w][\w\s*]*?[\s*])(aegon_\w+)\s*\(([^)]*)\)\s*;", re.M)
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
            rust_structs[m[1]] = [
                (n.strip().removeprefix("r#"), normal_rust(t))
                for n, t in (f.split(":", 1) for f in fields if ":" in f)
            ]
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


FORMAT = "crates/aegon-core/src/format.rs"
FORMAT_NAMES = (
    "AEGON_VERSION", "HEADER_SIZE", "TENSOR_ENTRY_SIZE", "DATA_ALIGN", "EXPERT_ALIGN",
    "TENSOR_FLAG_HAD_MASK", "TENSOR_FLAG_EXPERT_ALIGN_4K", "TENSOR_FLAG_VALID_MASK",
)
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
    sdk_code = strip_comments(sdk_path, sdk_src) if sdk_src is not None else ""
    if sdk_src is None:
        bad.append(f"{sdk_path}: missing")
    else:
        sdk_enum = re.search(r"\benum\s+class\s+AegonChatTemplate\b[^{]*\{([^;}]*)", sdk_code)
        sdk_families = {e.replace("_", "").lower() for e in re.findall(r"^\s*([A-Z][A-Z0-9_]+)\b", sdk_enum[1], re.M)} if sdk_enum else set()
        if not families or not sdk_families or sdk_families != families:
            bad.append(f"{sdk_path}: template families differ from {app_path}")

    flutter_chat_src = repo.read(FLUTTER_CHAT_TEMPLATE)
    flutter_code = strip_comments(FLUTTER_CHAT_TEMPLATE, flutter_chat_src) if flutter_chat_src is not None else ""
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
    rust_code = strip_comments(RUST_CHAT, rust_src) if rust_src is not None else ""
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
