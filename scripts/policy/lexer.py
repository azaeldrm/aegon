from __future__ import annotations

import ast
import io
import re
import tokenize
from collections.abc import Callable
from pathlib import PurePosixPath
from typing import NamedTuple


class Token(NamedTuple):
    kind: str
    start: int
    end: int


COMMENT = "comment"
DOCSTRING = "docstring"
STRING = "string"

Tokens = list[Token]

NOT_NEWLINE = re.compile(r"[^\n]")

DQ = r'"(?:\\.|[^"\\])*"'
SQ_LINE = r"'(?:\\.|[^'\\\n])*'"
LINE_COMMENT = r"(?P<comment>//[^\n]*)"
BLOCK_COMMENT = r"(?P<block>/\*.*?\*/)"
NESTED_COMMENT = r"(?P<nested>/\*)"
NUMBER = r"(?P<skip>(?<![\w])\d(?:'?[\w.])*)"

RUST = re.compile(
    rf"{LINE_COMMENT}|{NESTED_COMMENT}"
    r'|(?P<raw>(?<!\w)(?:b|c)?r(?P<hashes>#*)".*?"(?P=hashes))'
    rf"|(?P<string>{DQ}|'(?:\\u\{{[^}}]*\}}|\\x[0-9a-fA-F]{{2}}|\\.|[^\\'\n])')",
    re.S,
)
C_FAMILY = re.compile(
    r"(?P<comment>//(?:\\\r?\n|[^\n])*)"
    rf"|{BLOCK_COMMENT}"
    r'|(?P<raw>(?<!\w)(?:u8|u|U|L)?R"(?P<delim>[^()\\\s]{0,16})\(.*?\)(?P=delim)")'
    rf"|{NUMBER}|(?P<string>{DQ}|{SQ_LINE})",
    re.S,
)
JAVA = re.compile(
    rf'{LINE_COMMENT}|{BLOCK_COMMENT}|(?P<string>"""(?:\\.|.)*?"""|"(?:\\.|[^"\\\n])*"|{SQ_LINE})', re.S
)
KOTLIN = re.compile(
    rf'{LINE_COMMENT}|{NESTED_COMMENT}|(?P<open>"""|")|(?P<string>{SQ_LINE})|(?P<skip>`[^`\n]*`)|(?P<brace>[{{}}])',
    re.S,
)
DART = re.compile(
    rf"{LINE_COMMENT}|{NESTED_COMMENT}"
    r"|(?P<string>(?<![\w$])r(?:'''.*?'''|\"\"\".*?\"\"\"|'[^'\n]*'|\"[^\"\n]*\"))"
    r"|(?P<open>'''|\"\"\"|'|\")"
    r"|(?P<brace>[{}])",
    re.S,
)
SCRIPT = re.compile(
    rf"{LINE_COMMENT}|{BLOCK_COMMENT}|(?P<open>`)"
    rf'|(?P<string>"(?:\\.|[^"\\\n])*"|{SQ_LINE})|(?P<slash>/)|(?P<brace>[{{}}])',
    re.S,
)
GROOVY = re.compile(
    rf"{LINE_COMMENT}|{BLOCK_COMMENT}|(?P<open>\"\"\"|\")"
    rf"|(?P<string>'''(?:\\.|.)*?'''|{SQ_LINE})|(?P<slash>/)|(?P<brace>[{{}}])",
    re.S,
)
CSS = re.compile(rf"{BLOCK_COMMENT}|(?P<string>{DQ}|{SQ_LINE})|(?P<skip>url\([^)\"']*\))", re.S)
XML = re.compile(r"(?P<comment><!--.*?-->)|(?P<skip><!\[CDATA\[.*?\]\]>)", re.S)
TOML = re.compile(
    r"(?P<comment>\#[^\n]*)"
    r"|(?P<string>'''.*?'''|\"\"\"(?:\\.|.)*?\"\"\"|\"(?:\\.|[^\"\\\n])*\"|'[^'\n]*')",
    re.S,
)
CMAKE = re.compile(
    r"(?P<comment>\#\[(?P<eq>=*)\[.*?\](?P=eq)\]|\#[^\n]*)|(?P<string>\"(?:\\.|[^\"\\])*\")|(?P<skip>\\.)", re.S
)
PROGUARD = re.compile(r"(?P<comment>#[^\n]*)")
PROPERTIES = re.compile(r"^[ \t]*(?P<comment>[#!][^\n]*)", re.M)

REGEX_LITERAL = re.compile(r"/(?![/*])(?:\\.|\[(?:\\.|[^\]\\\n])*\]|[^/\\\n\[])+/[A-Za-z]*")
REGEX_AFTER_WORD = re.compile(
    r"(?:^|[^\w$.])(?:return|typeof|case|in|of|delete|void|throw|new|do|else|yield|await|instanceof)$"
)
NESTED_EDGE = re.compile(r"/\*|\*/")
INTERPOLATED = {
    '"': re.compile(r'\\.|(?P<sub>\$\{)|(?P<close>")', re.S),
    '"""': re.compile(r'\\.|(?P<sub>\$\{)|(?P<close>"{3,})', re.S),
    "'": re.compile(r"\\.|(?P<sub>\$\{)|(?P<close>')", re.S),
    "'''": re.compile(r"\\.|(?P<sub>\$\{)|(?P<close>'{3,})", re.S),
    "`": re.compile(r"\\.|(?P<sub>\$\{)|(?P<close>`)", re.S),
}
KOTLIN_RAW = re.compile(r'(?P<sub>\$\{)|(?P<close>"{3,})', re.S)


def _nested_end(text: str, pos: int) -> int:
    depth = 0
    for m in NESTED_EDGE.finditer(text, pos):
        depth += 1 if m[0] == "/*" else -1
        if depth == 0:
            return m.end()
    return len(text)


def _starts_regex(text: str, pos: int) -> bool:
    before = text[max(0, pos - 80) : pos].rstrip()
    if not before:
        return True
    if before[-1] in ")]}\"'`":
        return False
    if before[-1].isalnum() or before[-1] in "_$":
        return bool(REGEX_AFTER_WORD.search(before))
    return True


def _braced(text: str, pos: int, rules: re.Pattern[str], out: Tokens, nested: bool) -> int:
    depth = 0
    while m := rules.search(text, pos):
        kind, pos = m.lastgroup, m.end()
        if kind in ("comment", "block"):
            out.append(Token(COMMENT, m.start(), pos))
        elif kind == "nested":
            pos = _nested_end(text, m.start())
            out.append(Token(COMMENT, m.start(), pos))
        elif kind == "string":
            out.append(Token(STRING, m.start(), pos))
        elif kind == "open":
            pos = _interpolated(text, m.start(), m[0], rules, out)
        elif kind == "slash":
            if _starts_regex(text, m.start()) and (literal := REGEX_LITERAL.match(text, m.start())):
                pos = literal.end()
                out.append(Token(STRING, m.start(), pos))
        elif kind == "brace" and nested:
            if m[0] == "{":
                depth += 1
            elif depth == 0:
                return pos
            else:
                depth -= 1
    return len(text)


def _interpolated(text: str, start: int, quote: str, rules: re.Pattern[str], out: Tokens) -> int:
    edges = KOTLIN_RAW if rules is KOTLIN and quote == '"""' else INTERPOLATED[quote]
    pos = start + len(quote)
    while m := edges.search(text, pos):
        pos = m.end()
        if m.lastgroup == "close":
            out.append(Token(STRING, start, pos))
            return pos
        if m.lastgroup == "sub":
            out.append(Token(STRING, start, pos))
            pos = _braced(text, pos, rules, out, nested=True)
            start = pos - 1
    out.append(Token(STRING, start, len(text)))
    return len(text)


def _braced_language(rules: re.Pattern[str]) -> Callable[[str], Tokens]:
    def scan(text: str) -> Tokens:
        out: Tokens = []
        _braced(text, 0, rules, out, nested=False)
        return out

    return scan


def _flat_language(rules: re.Pattern[str]) -> Callable[[str], Tokens]:
    def scan(text: str) -> Tokens:
        out: Tokens = []
        pos = 0
        while m := rules.search(text, pos):
            pos = m.end()
            if m.lastgroup == "nested":
                pos = _nested_end(text, m.start())
            if m.lastgroup in ("comment", "block", "nested"):
                out.append(Token(COMMENT, m.start("comment") if m.lastgroup == "comment" else m.start(), pos))
            elif m.lastgroup in ("string", "raw"):
                out.append(Token(STRING, m.start(), pos))
        return out

    return scan


def _python(text: str) -> Tokens:
    offsets = [0]
    for line in text.splitlines(keepends=True):
        offsets.append(offsets[-1] + len(line))

    def at(position: tuple[int, int]) -> int:
        return offsets[position[0] - 1] + position[1]

    docs = set()
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.body:
            first = node.body[0]
            value = first.value if isinstance(first, ast.Expr) else None
            if isinstance(value, ast.Constant) and isinstance(value.value, str):
                docs.add((first.lineno, first.end_lineno))

    out: Tokens = []
    for token in tokenize.generate_tokens(io.StringIO(text).readline):
        if token.type == tokenize.COMMENT:
            out.append(Token(COMMENT, at(token.start), at(token.end)))
        elif token.type == tokenize.STRING:
            inside = any(first <= token.start[0] and token.end[0] <= last for first, last in docs)
            out.append(Token(DOCSTRING if inside else STRING, at(token.start), at(token.end)))
    return out


SHELL_EVENT = re.compile(
    r"(?P<escape>\\.)|(?P<single>\$?')|(?P<double>\")|(?P<arith>\$?\(\()|(?P<sub>\$\(|[<>]\()"
    r"|(?P<param>\$\{)|(?P<special>\$[#?$!@*\-\w])|(?P<tick>`)|(?P<here><<<)"
    r"|<<(?P<dash>-?)[ \t]*(?P<heredoc>\\?[\w.]+|'[^'\n]*'|\"[^\"\n]*\")"
    r"|(?P<hash>\#)|(?P<open>\()|(?P<close>\))|(?P<brace>\})|(?P<newline>\n)",
    re.S,
)
SHELL_WORD_BREAK = " \t\n;&|()`"


class _Shell:
    def __init__(self, text: str):
        self.text = text
        self.out: Tokens = []
        self.pending: list[tuple[str, bool]] = []

    def scan(self, pos: int, until: str) -> int:
        text, depth = self.text, 0
        while m := SHELL_EVENT.search(text, pos):
            kind = "heredoc" if m["heredoc"] is not None else m.lastgroup
            start, pos = m.start(), m.end()
            if kind == "single":
                pos = self.single(start, m[0])
            elif kind == "double":
                pos = self.double(start)
            elif kind == "arith":
                pos = self.arithmetic(pos)
            elif kind == "sub":
                pos = self.scan(pos, ")")
            elif kind == "param":
                pos = self.parameter(pos)
            elif kind == "tick":
                if until == "`":
                    return pos
                pos = self.scan(pos, "`")
            elif kind == "heredoc":
                word = m["heredoc"].strip("'\"").lstrip("\\")
                self.pending.append((word, bool(m["dash"])))
            elif kind == "newline":
                pos = self.heredocs(pos)
            elif kind == "hash":
                if start == 0 or text[start - 1] in SHELL_WORD_BREAK:
                    end = text.find("\n", start)
                    pos = len(text) if end < 0 else end
                    self.out.append(Token(COMMENT, start, pos))
            elif kind == "open":
                depth += 1
            elif kind == "close":
                if depth == 0 and until == ")":
                    return pos
                depth = max(0, depth - 1)
        return len(text)

    def single(self, start: int, opening: str) -> int:
        pattern = r"(?:\\.|[^'\\])*'" if opening == "$'" else r"[^']*'"
        m = re.compile(pattern, re.S).match(self.text, start + len(opening))
        end = m.end() if m else len(self.text)
        self.out.append(Token(STRING, start, end))
        return end

    def double(self, start: int) -> int:
        edges = re.compile(r"\\.|(?P<close>\")|(?P<arith>\$\(\()|(?P<sub>\$\()|(?P<param>\$\{)|(?P<tick>`)", re.S)
        pos = start + 1
        while m := edges.search(self.text, pos):
            pos = m.end()
            if m.lastgroup is None:
                continue
            if m.lastgroup == "close":
                break
            self.out.append(Token(STRING, start, pos))
            if m.lastgroup == "arith":
                pos = self.arithmetic(pos)
            elif m.lastgroup == "sub":
                pos = self.scan(pos, ")")
            elif m.lastgroup == "param":
                pos = self.parameter(pos)
            else:
                pos = self.scan(pos, "`")
            start = pos - 1
        else:
            pos = len(self.text)
        self.out.append(Token(STRING, start, pos))
        return pos

    def arithmetic(self, pos: int) -> int:
        depth = 2
        while depth and pos < len(self.text):
            depth += {"(": 1, ")": -1}.get(self.text[pos], 0)
            pos += 1
        return pos

    def parameter(self, pos: int) -> int:
        edges = re.compile(r"\\.|(?P<close>\})|(?P<single>')|(?P<double>\")|(?P<sub>\$\()|(?P<param>\$\{)", re.S)
        while m := edges.search(self.text, pos):
            start, pos = m.start(), m.end()
            if m.lastgroup == "close":
                return pos
            if m.lastgroup == "single":
                pos = self.single(start, "'")
            elif m.lastgroup == "double":
                pos = self.double(start)
            elif m.lastgroup == "sub":
                pos = self.scan(pos, ")")
            elif m.lastgroup == "param":
                pos = self.parameter(pos)
        return len(self.text)

    def heredocs(self, pos: int) -> int:
        for word, dash in self.pending:
            tabs = r"\t*" if dash else ""
            m = re.compile(rf"^{tabs}{re.escape(word)}$", re.M).search(self.text, pos)
            end = m.end() if m else len(self.text)
            self.out.append(Token(STRING, pos, end))
            pos = end
        self.pending.clear()
        return pos


def _shell(text: str) -> Tokens:
    shell = _Shell(text)
    shell.scan(0, "")
    return shell.out


YAML_LINE = re.compile(r"[^\n]*(?:\n|$)")
YAML_BLOCK = re.compile(r"^(?P<indent>\s*(?:-\s+)*)(?P<key>[\w.-]+)?\s*:?\s*[|>][-+\d]*\s*(?:#.*)?$")
YAML_FLOW = re.compile(
    r"(?P<string>\"(?:\\.|[^\"\\])*\"|'(?:''|[^'])*')|(?:(?<=\s)|^)(?P<comment>\#[^\n]*)", re.M
)


def _yaml(text: str) -> Tokens:
    out: Tokens = []
    pos = 0
    while pos < len(text):
        line = YAML_LINE.match(text, pos)
        assert line is not None
        body = line[0].rstrip("\n")
        for m in YAML_FLOW.finditer(body):
            out.append(Token(m.lastgroup or STRING, pos + m.start(), pos + m.end()))
        pos = line.end()
        header = YAML_BLOCK.match(body)
        if header is None or body.lstrip().startswith("#"):
            continue
        outer, start = len(header["indent"]), pos
        while pos < len(text):
            line = YAML_LINE.match(text, pos)
            assert line is not None
            content = line[0].strip()
            if content and len(line[0]) - len(line[0].lstrip()) <= outer:
                break
            pos = line.end()
        if header["key"] == "run":
            out.extend(Token(t.kind, t.start + start, t.end + start) for t in _shell(text[start:pos]))
        elif pos > start:
            out.append(Token(STRING, start, pos))
    return out


_c, _script, _hash = _flat_language(C_FAMILY), _braced_language(SCRIPT), _flat_language(PROGUARD)

SCANNERS: dict[str, Callable[[str], Tokens]] = {
    ".rs": _flat_language(RUST),
    **dict.fromkeys((".c", ".h", ".cc", ".cpp", ".hpp", ".inc", ".comp", ".glsl", ".s", ".S"), _c),
    ".java": _flat_language(JAVA),
    **dict.fromkeys((".kt", ".kts"), _braced_language(KOTLIN)),
    ".dart": _braced_language(DART),
    **dict.fromkeys((".js", ".mjs", ".cjs", ".ts", ".mts", ".cts", ".tsx", ".jsx"), _script),
    ".gradle": _braced_language(GROOVY),
    ".css": _flat_language(CSS),
    **dict.fromkeys((".xml", ".html", ".svg"), _flat_language(XML)),
    ".py": _python,
    **dict.fromkeys((".sh", ".bash"), _shell),
    ".toml": _flat_language(TOML),
    **dict.fromkeys((".yml", ".yaml"), _yaml),
    ".cmake": _flat_language(CMAKE),
    ".pro": _hash,
    ".properties": _flat_language(PROPERTIES),
}


def scanner_for(path: str) -> Callable[[str], Tokens] | None:
    name = PurePosixPath(path)
    return SCANNERS[".cmake"] if name.name == "CMakeLists.txt" else SCANNERS.get(name.suffix)


def tokens(path: str, text: str) -> Tokens:
    scan = scanner_for(path)
    if scan is None:
        return []
    found = scan(text)
    if text.startswith("#!") and not text.startswith("#!["):
        first_line = text.find("\n") if "\n" in text else len(text)
        found = [t for t in found if t.start >= first_line]
    return found


def blank(path: str, text: str, *kinds: str) -> str:
    parts, pos = [], 0
    for token in tokens(path, text):
        if token.kind in kinds and token.start >= pos:
            parts += [text[pos : token.start], NOT_NEWLINE.sub(" ", text[token.start : token.end])]
            pos = token.end
    return "".join([*parts, text[pos:]])
