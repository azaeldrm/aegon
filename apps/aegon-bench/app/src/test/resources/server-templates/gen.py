#!/usr/bin/env python3
"""Generate golden chat-template fixtures from the official model templates.

Pass a single base directory containing all model folders (via --models-dir or
AEGON_MODELS_DIR), or pass individual model folders/files via flags or
environment variables:

    uv run --no-project --with jinja2 python gen.py --models-dir /path/to/models/hf

    AEGON_MODELS_DIR=/path/to/models/hf uv run --no-project --with jinja2 python gen.py

Individual overrides (flag / env var):
    --lfm3        / AEGON_TPL_LFM3         LFM3-1.7B dir or chat_template.jinja
    --minicpm5    / AEGON_TPL_MINICPM5     MiniCPM5-2B dir or chat_template.jinja
    --granite4    / AEGON_TPL_GRANITE4     granite-4.2-3b dir or chat_template.jinja
    --gemma4      / AEGON_TPL_GEMMA4       gemma-4-E2B-it dir or chat_template.jinja
    --qwen35-gguf / AEGON_TPL_QWEN35_GGUF  Qwen3.5-4B-BF16-gguf dir or .gguf file
    --qwen4       / AEGON_TPL_QWEN4        Qwen4-35B-A3B dir or encoding_qwen4.py
"""

from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import os
import struct
import sys
from pathlib import Path
from typing import Any

from jinja2 import BaseLoader, Environment, nodes
from jinja2.ext import Extension

HERE = Path(__file__).resolve().parent

CHATML_HERMES_TEMPLATE = r"""{%- if tools %}
    {{- '<|im_start|>system\n' }}
    {%- if messages and messages[0].role == 'system' and messages[0].content %}
        {{- messages[0].content + '\n\n' }}
    {%- endif %}
    {{- '# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>' }}
    {%- for tool in tools %}
        {{- '\n' }}
        {{- tool | tojson }}
    {%- endfor %}
    {{- '\n</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{"name": <function-name>, "arguments": <args-json-object>}\n</tool_call><|im_end|>\n' }}
{%- else %}
    {%- if messages and messages[0].role == 'system' %}
        {{- '<|im_start|>system\n' + messages[0].content + '<|im_end|>\n' }}
    {%- endif %}
{%- endif %}
{%- for message in messages %}
    {%- if message.role == 'system' and loop.first %}
    {%- elif message.role == 'user' or message.role == 'system' %}
        {{- '<|im_start|>' + message.role + '\n' + message.content + '<|im_end|>\n' }}
    {%- elif message.role == 'assistant' %}
        {{- '<|im_start|>assistant\n' + (message.content or '') }}
        {%- if message.tool_calls %}
            {%- for tool_call in message.tool_calls %}
                {%- if (loop.first and message.content) or (not loop.first) %}
                    {{- '\n' }}
                {%- endif %}
                {%- set fn = tool_call.function if tool_call.function is defined else tool_call %}
                {{- '<tool_call>\n{"name": ' + (fn.name | tojson) + ', "arguments": ' + ((fn.arguments if fn.arguments is defined else {}) | tojson) + '}\n</tool_call>' }}
            {%- endfor %}
        {%- endif %}
        {{- '<|im_end|>\n' }}
    {%- elif message.role == 'tool' %}
        {%- if loop.first or messages[loop.index0 - 1].role != 'tool' %}
            {{- '<|im_start|>user' }}
        {%- endif %}
        {{- '\n<tool_response>\n' + message.content + '\n</tool_response>' }}
        {%- if loop.last or messages[loop.index0 + 1].role != 'tool' %}
            {{- '<|im_end|>\n' }}
        {%- endif %}
    {%- endif %}
{%- endfor %}
{%- if add_generation_prompt %}
    {{- '<|im_start|>assistant\n' }}
{%- endif %}"""


class GenerationExtension(Extension):
    """Transformers-compatible {% generation %}...{% endgeneration %} passthrough tag."""

    tags = {"generation"}

    def parse(self, parser):
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(("name:endgeneration",), drop_needle=True)
        return nodes.Scope(body, lineno=lineno)


def make_jinja_env() -> Environment:
    env = Environment(
        loader=BaseLoader(),
        trim_blocks=True,
        lstrip_blocks=True,
        extensions=["jinja2.ext.loopcontrols", GenerationExtension],
    )

    def tojson_filter(
        value: Any,
        ensure_ascii: bool = False,
        indent: int | None = None,
        separators: tuple[str, str] | None = None,
        sort_keys: bool = False,
    ) -> str:
        return json.dumps(
            value,
            ensure_ascii=ensure_ascii,
            indent=indent,
            separators=separators or (", ", ": "),
            sort_keys=sort_keys,
        )

    def raise_exception(message: str) -> None:
        raise RuntimeError(f"template raise_exception: {message}")

    env.filters["tojson"] = tojson_filter
    env.globals["raise_exception"] = raise_exception
    return env


def read_gguf_chat_template(path: Path) -> str:
    """Read tokenizer.chat_template from a GGUF file header."""
    scalar_sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

    def read_str(f) -> str:
        (n,) = struct.unpack("<Q", f.read(8))
        return f.read(n).decode("utf-8")

    def skip_val(f, vtype: int) -> Any:
        if vtype == 8:
            return read_str(f)
        if vtype == 9:
            et, n = struct.unpack("<IQ", f.read(12))
            for _ in range(n):
                skip_val(f, et)
            return None
        f.read(scalar_sizes[vtype])
        return None

    with path.open("rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            raise ValueError(f"Not a GGUF file: {path}")
        _ver, _n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        for _ in range(n_kv):
            key = read_str(f)
            (vtype,) = struct.unpack("<I", f.read(4))
            val = skip_val(f, vtype)
            if key == "tokenizer.chat_template":
                if not isinstance(val, str):
                    raise ValueError("tokenizer.chat_template is not a string")
                return val
    raise KeyError(f"tokenizer.chat_template not found in {path}")


def load_qwen4_encoder(encoder_path: Path):
    spec = importlib.util.spec_from_file_location("encoding_qwen4", encoder_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["encoding_qwen4"] = mod
    spec.loader.exec_module(mod)

    class DummyTokenizer:
        def tokenize_segment(self, text: str, *, allow_special: bool = False):
            return []

        def decode(self, token_ids, **kwargs):
            return ""

    return mod.Qwen4ChatEncoder(DummyTokenizer())


def weather_tool() -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "City name"},
                    "unit": {
                        "type": "string",
                        "enum": ["celsius", "fahrenheit"],
                        "description": "Temperature unit",
                    },
                },
                "required": ["city"],
            },
        },
    }


def calc_tool() -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "Evaluate an arithmetic expression.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {"type": "string", "description": "Math expression"},
                },
                "required": ["expression"],
            },
        },
    }


def payload_tool() -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": "submit_payload",
            "description": "Submit a structured payload.",
            "parameters": {
                "type": "object",
                "properties": {
                    "nested": {"type": "object", "description": "Nested metadata"},
                    "items": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "List of text items",
                    },
                    "count": {"type": "integer", "description": "Item count"},
                    "ratio": {"type": "number", "description": "Ratio value"},
                    "flag": {"type": "boolean", "description": "Enable flag"},
                    "empty": {"type": "string", "description": "Nullable field"},
                },
                "required": ["nested", "items", "count"],
            },
        },
    }


def rich_schema_tools() -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": "create_report",
                "description": "Create an analytics report.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "format": {
                            "type": "string",
                            "description": "Output format",
                            "enum": ["pdf", "csv", "json"],
                        },
                        "filters": {
                            "type": "object",
                            "description": "Filter configuration",
                            "properties": {
                                "region": {"type": "string", "description": "Region code"},
                                "min_score": {"type": "integer", "description": "Minimum score"},
                            },
                            "required": ["region"],
                        },
                        "entries": {
                            "type": "array",
                            "description": "Entries to include",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "id": {"type": "string"},
                                    "weight": {"type": "number"},
                                },
                                "required": ["id"],
                            },
                        },
                        "include_drafts": {
                            "type": "boolean",
                            "description": "Include draft rows",
                        },
                    },
                    "required": ["format", "filters"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "ping",
                "description": "Check service health.",
            },
        },
        {
            "type": "function",
            "function": {
                "name": "mystery_op",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "code": {"type": "string"},
                    },
                    "required": ["code"],
                },
            },
        },
    ]


def build_cases() -> list[dict[str, Any]]:
    return [
        {
            "id": "01_plain_user",
            "messages": [{"role": "user", "content": "Hello!"}],
            "tools": [],
        },
        {
            "id": "02_system_user",
            "messages": [
                {"role": "system", "content": "Be concise."},
                {"role": "user", "content": "What is 2+2?"},
            ],
            "tools": [],
        },
        {
            "id": "03_multi_turn",
            "messages": [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "Hello! How can I help?"},
                {"role": "user", "content": "Name a prime number."},
            ],
            "tools": [],
        },
        {
            "id": "04_one_tool_no_system",
            "messages": [{"role": "user", "content": "What is the weather in Paris?"}],
            "tools": [weather_tool()],
        },
        {
            "id": "05_tools_with_system",
            "messages": [
                {"role": "system", "content": "Use tools when needed."},
                {"role": "user", "content": "Check Paris weather and compute 6*7."},
            ],
            "tools": [weather_tool(), calc_tool()],
        },
        {
            "id": "06_call_no_text_tool_result",
            "messages": [
                {"role": "user", "content": "What is the weather in Paris?"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "get_weather",
                                "arguments": {"city": "Paris", "unit": "celsius"},
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_1",
                    "name": "get_weather",
                    "content": '{"temp": 22, "condition": "sunny"}',
                },
            ],
            "tools": [weather_tool()],
        },
        {
            "id": "07_call_with_text_tool_result",
            "messages": [
                {"role": "user", "content": "What is the weather in Paris?"},
                {
                    "role": "assistant",
                    "content": "Let me check the forecast.",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "get_weather",
                                "arguments": {"city": "Paris"},
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_1",
                    "name": "get_weather",
                    "content": "Sunny, 22C",
                },
            ],
            "tools": [weather_tool()],
        },
        {
            "id": "08_parallel_calls_results",
            "messages": [
                {"role": "user", "content": "Compare weather in Paris and Tokyo."},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "get_weather",
                                "arguments": {"city": "Paris"},
                            },
                        },
                        {
                            "id": "call_2",
                            "type": "function",
                            "function": {
                                "name": "get_weather",
                                "arguments": {"city": "Tokyo"},
                            },
                        },
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_1",
                    "name": "get_weather",
                    "content": "Sunny, 22C",
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_2",
                    "name": "get_weather",
                    "content": "Rainy, 18C",
                },
            ],
            "tools": [weather_tool()],
        },
        {
            "id": "09_tool_answer_new_user",
            "messages": [
                {"role": "system", "content": "Be concise."},
                {"role": "user", "content": "Weather in Paris?"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "get_weather",
                                "arguments": {"city": "Paris"},
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_1",
                    "name": "get_weather",
                    "content": "Sunny, 22C",
                },
                {
                    "role": "assistant",
                    "content": "It is sunny and 22C in Paris.",
                },
                {"role": "user", "content": "What about tomorrow?"},
            ],
            "tools": [weather_tool()],
        },
        {
            "id": "10_rich_arguments",
            "messages": [
                {"role": "user", "content": "Submit the structured payload."},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_rich",
                            "type": "function",
                            "function": {
                                "name": "submit_payload",
                                "arguments": {
                                    "nested": {
                                        "a": 1,
                                        "b": [True, False, None, "café 日本語"],
                                    },
                                    "items": [
                                        'quote"here',
                                        "line1\nline2",
                                        "a < b & c > d",
                                    ],
                                    "count": 42,
                                    "ratio": -3.5,
                                    "flag": True,
                                    "empty": None,
                                    "xml_text": "1 < 2 & 3 > 0\nnext line",
                                },
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_rich",
                    "name": "submit_payload",
                    "content": "accepted",
                },
            ],
            "tools": [payload_tool()],
        },
        {
            "id": "11_rich_tool_schemas",
            "messages": [{"role": "user", "content": "Generate a report or ping."}],
            "tools": rich_schema_tools(),
        },
    ]


def resolve_source(
    explicit: str | None,
    env_var: str,
    models_dir: Path | None,
    subdir: str,
    filename: str,
    label: str,
) -> Path:
    raw = explicit or os.environ.get(env_var)
    if raw:
        p = Path(raw)
        return p / filename if p.is_dir() else p
    if models_dir is not None:
        return models_dir / subdir / filename
    raise SystemExit(
        f"Missing path for {label}: pass --models-dir / AEGON_MODELS_DIR or --{label} / {env_var}"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate golden chat-template fixtures.")
    parser.add_argument(
        "--models-dir",
        default=os.environ.get("AEGON_MODELS_DIR"),
        help="Base directory containing official HF model folders (env: AEGON_MODELS_DIR).",
    )
    parser.add_argument("--lfm3", help="LFM3-1.7B dir or chat_template.jinja (env: AEGON_TPL_LFM3).")
    parser.add_argument("--minicpm5", help="MiniCPM5-2B dir or chat_template.jinja (env: AEGON_TPL_MINICPM5).")
    parser.add_argument("--granite4", help="granite-4.2-3b dir or chat_template.jinja (env: AEGON_TPL_GRANITE4).")
    parser.add_argument("--gemma4", help="gemma-4-E2B-it dir or chat_template.jinja (env: AEGON_TPL_GEMMA4).")
    parser.add_argument(
        "--qwen35-gguf",
        dest="qwen35_gguf",
        help="Qwen3.5-4B-BF16-gguf dir or .gguf file (env: AEGON_TPL_QWEN35_GGUF).",
    )
    parser.add_argument("--qwen4", help="Qwen4-35B-A3B dir or encoding_qwen4.py (env: AEGON_TPL_QWEN4).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    models_dir = Path(args.models_dir) if args.models_dir else None

    template_paths = {
        "lfm3": resolve_source(
            args.lfm3, "AEGON_TPL_LFM3", models_dir, "LFM3-1.7B", "chat_template.jinja", "lfm3"
        ),
        "minicpm5": resolve_source(
            args.minicpm5, "AEGON_TPL_MINICPM5", models_dir, "MiniCPM5-2B", "chat_template.jinja", "minicpm5"
        ),
        "granite4": resolve_source(
            args.granite4, "AEGON_TPL_GRANITE4", models_dir, "granite-4.2-3b", "chat_template.jinja", "granite4"
        ),
        "gemma4": resolve_source(
            args.gemma4, "AEGON_TPL_GEMMA4", models_dir, "gemma-4-E2B-it", "chat_template.jinja", "gemma4"
        ),
    }
    qwen35_gguf = resolve_source(
        args.qwen35_gguf,
        "AEGON_TPL_QWEN35_GGUF",
        models_dir,
        "Qwen3.5-4B-BF16-gguf",
        "Qwen3.5-4B-BF16.gguf",
        "qwen35-gguf",
    )
    qwen4_encoder_path = resolve_source(
        args.qwen4, "AEGON_TPL_QWEN4", models_dir, "Qwen4-35B-A3B", "encoding_qwen4.py", "qwen4"
    )

    env = make_jinja_env()
    jinja_templates = {
        name: env.from_string(path.read_text(encoding="utf-8"))
        for name, path in template_paths.items()
    }
    jinja_templates["qwen35"] = env.from_string(read_gguf_chat_template(qwen35_gguf))
    jinja_templates["chatml"] = env.from_string(CHATML_HERMES_TEMPLATE)
    qwen4 = load_qwen4_encoder(qwen4_encoder_path)

    cases = build_cases()
    cases_path = HERE / "cases.json"
    cases_path.write_text(
        json.dumps(cases, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    families = ["lfm3", "minicpm5", "granite4", "gemma4", "qwen35", "qwen4", "chatml"]
    for fam in families:
        out_dir = HERE / fam
        out_dir.mkdir(parents=True, exist_ok=True)
        for case in cases:
            msgs = copy.deepcopy(case["messages"])
            tools = copy.deepcopy(case["tools"])
            if fam == "qwen4":
                rendered = qwen4.render_string(
                    msgs,
                    tools=tools or None,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            else:
                tpl = jinja_templates[fam]
                rendered = tpl.render(
                    messages=msgs,
                    tools=tools if tools else None,
                    add_generation_prompt=True,
                    enable_thinking=False,
                    bos_token="",
                )
            (out_dir / f"{case['id']}.txt").write_text(rendered, encoding="utf-8")

    print(f"Generated {len(cases)} cases x {len(families)} families = {len(cases) * len(families)} fixtures.")


if __name__ == "__main__":
    main()
