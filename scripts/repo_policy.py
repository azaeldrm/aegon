#!/usr/bin/env python3

from __future__ import annotations

import sys

from policy.comments import DOC_HEADER_MAX_LINES, DOC_MAX_LINES, SAFETY_MAX_LINES
from policy.lexer import COMMENT, DOCSTRING, STRING, Token, blank, scanner_for, tokens
from policy.registry import CHECKS, DESCRIPTIONS, USAGE, main, run_check
from policy.repo import (
    BENCH_MANIFEST,
    HEADER,
    HEADER_COPIES,
    ROOT,
    SHADER_BUILDS,
    SHADER_DIR,
    Repo,
    line_of,
    strip_comments,
)

__all__ = [
    "BENCH_MANIFEST",
    "CHECKS",
    "COMMENT",
    "DESCRIPTIONS",
    "DOCSTRING",
    "DOC_HEADER_MAX_LINES",
    "DOC_MAX_LINES",
    "HEADER",
    "HEADER_COPIES",
    "ROOT",
    "SAFETY_MAX_LINES",
    "SHADER_BUILDS",
    "SHADER_DIR",
    "STRING",
    "USAGE",
    "Repo",
    "Token",
    "blank",
    "line_of",
    "main",
    "run_check",
    "scanner_for",
    "strip_comments",
    "tokens",
]

if __name__ == "__main__":
    sys.exit(main())
