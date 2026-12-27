from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from .dart import render_flutter
from .kotlin import render_bench, render_sdk
from .schema import (
    BENCH_KOTLIN,
    EXPO_TS,
    FLUTTER_DART,
    ROOT,
    SDK_KOTLIN,
    USAGE,
    Reader,
    load_models,
)
from .typescript import render_expo


def render_all(models: list[dict[str, Any]]) -> dict[str, str]:
    return {
        SDK_KOTLIN: render_sdk(models),
        EXPO_TS: render_expo(models),
        FLUTTER_DART: render_flutter(models),
        BENCH_KOTLIN: render_bench(models),
    }


def catalog_problems(read: Reader) -> list[str]:
    models, bad = load_models(read)
    if bad:
        return bad
    return [
        f"{path}: {'missing' if read(path) is None else 'out of date'}. Run ./scripts/gen_catalog.py"
        for path, expected in render_all(models).items()
        if read(path) != expected
    ]


def reader_for(root: Path) -> Reader:
    def read(path: str) -> str | None:
        try:
            return (root / path).read_bytes().decode("utf-8")
        except FileNotFoundError:
            return None

    return read


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=USAGE)
    parser.add_argument("--check", action="store_true", help="fail if a generated file is out of date; write nothing")
    parser.add_argument("--root", type=Path, default=ROOT, help="repository to use (default: this one)")
    args = parser.parse_args(argv)
    read = reader_for(args.root)
    models, bad = load_models(read)
    if not bad and args.check:
        bad = catalog_problems(read)
    if bad:
        print("\n".join(bad), file=sys.stderr)
        return 1
    if args.check:
        print(f"Catalog: {len(models)} models, generated files are up to date")
        return 0
    for path, text in render_all(models).items():
        if read(path) != text:
            target = args.root / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(text.encode("utf-8"))
            print(f"wrote {path}")
    return 0
