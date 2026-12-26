from __future__ import annotations

import re
from collections.abc import Iterable
from typing import NamedTuple

from policy.lexer import COMMENT, DOCSTRING, STRING, Token, blank, scanner_for, tokens
from policy.repo import HMX_ROOT, Repo, line_of

COMMENT_EXEMPT = re.compile(r"(?:.*/)?gradlew(?:\.bat)?")
API_DOCS = {
    "include/aegon.h": "c",
    "bindings/expo-aegon/android/src/main/cpp/include/aegon.h": "c",
}
API_DOC_ROOTS = (
    ("android/aegon-sdk/aegon-android/src/main/", ".kt", "kotlin"),
    ("bindings/expo-aegon/src/", ".ts", "typescript"),
    ("bindings/expo-aegon/android/src/main/", ".kt", "kotlin"),
    ("bindings/flutter/aegon_flutter/lib/", ".dart", "dart"),
)
DOC_MAX_LINES = 5
DOC_HEADER_MAX_LINES = 12
SAFETY_MAX_LINES = 5
RUST_UNSAFE = re.compile(r"\bunsafe\b")
RUST_ATTRIBUTE = re.compile(r"\s*#!?\[")
RUST_DOC_ATTRIBUTE = re.compile(r"#!?\s*\[\s*doc\s*=")
STALE_DOC = (
    (re.compile(r"\b(?:TODO|FIXME|HACK|XXX)\b"), "work marker"),
    (re.compile(r"\blines?\s+\d+|#L\d+|\.(?:rs|kt|ts|dart|c|h|cpp|inc|comp|py):\d+", re.I), "line number"),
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


def comment_blocks(text: str, found: Iterable[Token]) -> list[Comment]:
    blocks: list[Comment] = []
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


def stale_content(comment: str) -> list[str]:
    return [f"{what} {m[0]!r}" for pattern, what in STALE_DOC if (m := pattern.search(comment))]


def following_code(code: str, pos: int) -> tuple[int, str]:
    end = code.find("\n", pos)
    if end < 0:
        return 0, ""
    rest = code[end + 1 :].split("\n", 40)
    for skipped, line in enumerate(rest):
        if line.strip():
            return skipped, line
    return len(rest), ""


def safety_violations(block: Comment, code: str) -> list[str]:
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


def api_language(path: str) -> str | None:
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
    "dart": re.compile(r"\b(?:class|mixin|enum|extension)\b"),
}

DART_KEYWORDS = frozenset({
    "assert", "break", "case", "catch", "continue", "default", "do", "else", "finally", "for", "if",
    "import", "in", "part", "rethrow", "return", "super", "switch", "this", "throw", "try", "while", "with", "yield",
})
DART_TYPE_DECL = re.compile(
    r"^(?:(?:abstract|base|interface|final|sealed|mixin)\s+)*(?:class|mixin|enum|typedef)\s+([A-Za-z_$]\w*)\b"
)
DART_EXT_DECL = re.compile(r"^extension\s+(?:type\s+(?:const\s+)?)?([A-Za-z_$]\w*)\b")
DART_CTOR_DECL = re.compile(r"^(?:(?:const|factory|external)\s+)*([A-Za-z_$]\w*)(?:\.([A-Za-z_$]\w*))?\s*\(")
DART_OP_DECL = re.compile(r"\boperator\s*(?:==|!=|<=|>=|<<|>>>|>>|~/|\[\]=|\[\]|[+\-*/%&|^~<>])\s*\(")
DART_FN_TYPE = re.compile(r"\bFunction\s*(?:<[^<>]*>)?\s*\([^()]*\)\??")
DART_TRAILING_GENERIC = re.compile(r"<[^<>]*>\s*$")
DART_LIBRARY = re.compile(r"^\s*library\b")
ANNOTATION = re.compile(r"\s*@[\w.:]+(?:\([^()]*(?:\([^()]*\)[^()]*)*\))?\s*")


def _dart_decl_name(declaration: str) -> str | None:
    s = declaration.strip()
    while m := ANNOTATION.match(s):
        s = s[m.end() :]
    if not s:
        return None
    if m := DART_TYPE_DECL.match(s):
        return m[1]
    if re.match(r"^extension\b", s):
        if re.match(r"^extension\s+on\b", s):
            return "_"
        m = DART_EXT_DECL.match(s)
        return m[1] if m else None
    if re.match(r"^export\b", s):
        return "export"
    if DART_OP_DECL.search(s):
        return "operator"
    if m := DART_CTOR_DECL.match(s):
        if m[1] in DART_KEYWORDS:
            return None
        if m[2] is not None:
            return m[2] if m[2].startswith("_") else m[1]
        return m[1]
    head = s
    while (reduced := DART_FN_TYPE.sub(" ", head)) != head:
        head = reduced
    head = re.sub(r"^\([^()]*\)\??\s+", "", head)
    depth, end = 0, len(head)
    for i, ch in enumerate(head):
        if ch == "<":
            depth += 1
        elif ch == ">" and depth:
            depth -= 1
        elif depth == 0 and ch in "={;,(":
            end = i
            break
    if end == len(head):
        return None
    prefix = head[:end].strip()
    while (reduced := DART_TRAILING_GENERIC.sub("", prefix)) != prefix:
        prefix = reduced
    first = re.match(r"([A-Za-z_$]\w*)\b", prefix)
    if not first or first[1] in DART_KEYWORDS:
        return None
    m = re.search(r"([A-Za-z_$]\w*)$", prefix)
    return m[1] if m else None


KOTLIN_KEYWORD = re.compile(r"\b(?:class|interface|object|fun|val|var|typealias|constructor)\b")


def is_hidden(language: str, declaration: str) -> bool:
    if language == "dart":
        name = _dart_decl_name(declaration)
        return name is not None and name.startswith("_")
    modifiers = KOTLIN_KEYWORD.split(declaration, maxsplit=1)[0] if language == "kotlin" else declaration
    return bool(API_HIDDEN[language].search(modifiers))


def open_containers(bare: str, pos: int) -> list[str]:
    stack: list[str] = []
    start = 0
    for m in re.finditer(r"[{};]", bare[:pos]):
        if m[0] == "{":
            stack.append(bare[start : m.start()].strip())
        elif m[0] == "}" and stack:
            stack.pop()
        start = m.end()
    return stack


def api_doc_violations(language: str, block: Comment, code: str, bare: str) -> list[str]:
    if language == "dart":
        if not all(
            ln.lstrip().startswith("///") and not ln.lstrip().startswith("////")
            for ln in block.text.split("\n")
        ):
            return ["use /// for public API docs; other comments are forbidden"]
    elif not block.text.startswith("/**"):
        return ["use /** */ for public API docs; other comments are forbidden"]
    if not block.own_line:
        return ["a trailing doc comment is not attached to a declaration"]
    bad = [f"API doc contains a {what}" for what in stale_content(block.text)]
    if not comment_words(block.text):
        bad.append("API doc is empty")
    count = block.last_line - block.line + 1
    skipped, first_line = following_code(bare, block.end)
    if not code[: block.start].strip() and (
        language != "dart" or (skipped == 0 and bool(DART_LIBRARY.match(first_line)))
    ):
        if count > DOC_HEADER_MAX_LINES:
            bad.append(f"file header is {count} lines (max {DOC_HEADER_MAX_LINES})")
        return bad
    if count > DOC_MAX_LINES:
        bad.append(f"API doc is {count} lines (max {DOC_MAX_LINES})")
    if skipped or not first_line.strip():
        return [*bad, "API doc is not directly above a declaration"]
    rest = bare[bare.find("\n", block.end) + 1 :]
    while m := ANNOTATION.match(rest):
        rest = rest[m.end() :]
    line = rest.split("\n", 1)[0]
    if is_hidden(language, line):
        bad.append("API doc on a declaration that is not public")
    elif language == "dart":
        if _dart_decl_name(line) is None:
            bad.append("API doc is not directly above a declaration")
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


def check_comments(repo: Repo) -> list[str]:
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
