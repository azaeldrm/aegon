#!/usr/bin/env -S uv run --no-project --python >=3.10 --with torch --with transformers>=5 --with safetensors --with jinja2 --with numpy

from __future__ import annotations

import argparse
import collections
import gc
import json
import random
import re
import struct
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_MAX_DOC_TOKENS = 1024
DEFAULT_HESSIAN_GB = 3.0

DESCRIPTION = """Collect float64 trunk Hessians (`trunk_hess/`) from an official BF16 Hugging Face model.

Supports `gqa_dense` (Granite, MiniCPM5, Llama), `qwen35` (hybrid DeltaNet + full attention),
and `gemma4` (E2B/E4B, including optional `ple_gate_in` / `ple_proj_in`).

Writes upper-triangular little-endian float64 matrices (`layer{LL:02}.{key}.triu.f64`, plus
`lm_head_in.triu.f64` for untied output heads) and `meta.txt` matching `TrunkHessDir` in
`aegon-core`, ready to pass to `aegon_pack --profile q4 --trunk-gptq --calib <out_dir>`.

  scripts/collect_trunk_hess.py <hf_dir> <out_dir> --text <dir of .txt files> [--chat <chat_dir>] [--device cuda:0]

`User: ... \\nAssistant: ...` text files are rendered through the model's chat template in addition
to raw text, alongside optional `--chat` ChatML conversations and built-in tool-use chats.
Never calibrate on benchmark questions.
"""

SKIP_PARTS = frozenset({"vision_tower", "audio_tower", "visual", "embed_vision", "embed_audio", "mtp"})

GQA_DENSE_KEYS = {
    "self_attn.q_proj": "attn_in",
    "self_attn.q_gate_proj": "attn_in",
    "self_attn.o_proj": "attn_o_in",
    "self_attn.out_proj": "attn_o_in",
    "conv.in_proj": "attn_in",
    "conv.out_proj": "attn_o_in",
    "mlp.gate_proj": "mlp_in",
    "feed_forward.w1": "mlp_in",
    "mlp.down_proj": "mlp_down_in",
    "feed_forward.w2": "mlp_down_in",
    "mlp.shared_experts.gate_proj": "shared_in",
    "mlp.shared_experts.down_proj": "shared_down_in",
}

QWEN35_KEYS = {
    "self_attn.q_proj": "attn_in",
    "self_attn.o_proj": "attn_o_in",
    "linear_attn.in_proj_qkv": "attn_in",
    "linear_attn.out_proj": "attn_o_in",
    "mlp.gate_proj": "mlp_in",
    "mlp.down_proj": "mlp_down_in",
}

GEMMA4_KEYS = {
    "self_attn.q_proj": "attn_in",
    "self_attn.o_proj": "attn_o_in",
    "mlp.gate_proj": "mlp_in",
    "mlp.down_proj": "mlp_down_in",
}

GEMMA4_PLE_KEYS = {
    "per_layer_input_gate": "ple_gate_in",
    "per_layer_projection": "ple_proj_in",
}

KEY_ORDER = {
    "attn_in": 0,
    "attn_o_in": 1,
    "mlp_in": 2,
    "mlp_down_in": 3,
    "shared_in": 4,
    "shared_down_in": 5,
    "ple_gate_in": 6,
    "ple_proj_in": 7,
    "lm_head_in": 8,
}

CHATML_RE = re.compile(
    r"<\|im_start\|>(system|user|assistant)\n(.*?)(?:<\|im_end\|>|<\|endoftext\|>)",
    re.S,
)
EMPTY_THINK_RE = re.compile(r"^<think>\s*</think>\s*")


@dataclass(frozen=True)
class HookTarget:
    filename: str
    layer_idx: int | None
    key: str
    module_name: str
    cols: int


def text_config(cfg: dict[str, Any]) -> dict[str, Any]:
    sub = cfg.get("text_config")
    return sub if isinstance(sub, dict) else cfg


def detect_arch(cfg: dict[str, Any]) -> str:
    mt = str(cfg.get("model_type") or text_config(cfg).get("model_type") or "").lower()
    if mt == "dory2":
        raise ValueError("dory2 uses scripts/calibrate-q4.py (calibrate_dory2.py), not trunk_hess")
    if mt.startswith(("qwen3_5", "qwen35")):
        return "qwen35"
    if mt.startswith("gemma4"):
        return "gemma4"
    return "gqa_dense"


def layer_key_for_module(module_name: str, arch: str, include_ple: bool = True) -> tuple[int, str] | None:
    parts = module_name.split(".")
    if "layers" not in parts or any(p in SKIP_PARTS for p in parts):
        return None
    i = parts.index("layers")
    if i + 2 >= len(parts) or not parts[i + 1].isdigit():
        return None
    layer_idx = int(parts[i + 1])
    suffix = ".".join(parts[i + 2 :])
    if arch == "qwen35":
        mapping = QWEN35_KEYS
    elif arch == "gemma4":
        mapping = GEMMA4_KEYS | GEMMA4_PLE_KEYS if include_ple else GEMMA4_KEYS
    elif arch == "gqa_dense":
        mapping = GQA_DENSE_KEYS
    else:
        raise ValueError(f"unsupported arch {arch!r}")
    key = mapping.get(suffix)
    if key is None:
        return None
    return layer_idx, key


def expected_triu_bytes(cols: int) -> int:
    return cols * (cols + 1) // 2 * 8


def split_passes(sizes: dict[str, int], limit: int) -> list[list[str]]:
    passes: list[list[str]] = []
    used = limit + 1
    for key, size in sizes.items():
        if used + size > limit:
            passes.append([])
            used = 0
        passes[-1].append(key)
        used += size
    return passes


def write_triu_f64(path: Path, mat: Any) -> int:
    if hasattr(mat, "detach"):
        arr = mat.detach().cpu().numpy()
    elif hasattr(mat, "shape") and hasattr(mat, "dtype"):
        arr = mat
    else:
        arr = None

    tmp = path.with_name(path.name + ".tmp")
    try:
        if arr is not None:
            import numpy as np

            if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
                raise ValueError(f"{path}: expected square 2D matrix, got shape {arr.shape}")
            h = np.asarray(arr, dtype=np.float64)
            n = int(h.shape[0])
            expected = expected_triu_bytes(n)
            with tmp.open("wb") as f:
                for i in range(n):
                    row = 0.5 * (h[i, i:] + h[i:, i])
                    f.write(np.ascontiguousarray(row, dtype="<f8").tobytes())
        else:
            rows = [list(r) for r in mat]
            n = len(rows)
            if any(len(r) != n for r in rows):
                raise ValueError(f"{path}: expected square 2D sequence of size {n}")
            expected = expected_triu_bytes(n)
            with tmp.open("wb") as f:
                for i in range(n):
                    vals = [0.5 * (float(rows[i][j]) + float(rows[j][i])) for j in range(i, n)]
                    f.write(struct.pack(f"<{len(vals)}d", *vals))
        actual = tmp.stat().st_size
        if actual != expected:
            raise RuntimeError(f"{path}: wrote {actual} bytes, expected {expected}")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    return expected


def read_triu_f64_rows(path: Path, cols: int) -> list[list[float]]:
    expected = expected_triu_bytes(cols)
    raw = path.read_bytes()
    if len(raw) != expected:
        raise ValueError(f"{path}: size {len(raw)} != expected {expected} bytes for cols={cols}")
    mat = [[0.0] * cols for _ in range(cols)]
    off = 0
    for i in range(cols):
        cnt = cols - i
        end = off + cnt * 8
        row = struct.unpack(f"<{cnt}d", raw[off:end])
        for k, v in enumerate(row):
            j = i + k
            mat[i][j] = v
            mat[j][i] = v
        off = end
    return mat


def _tool(name: str, description: str, **params: str) -> dict[str, Any]:
    props = {k: {"type": "string", "description": v} for k, v in params.items()}
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": props, "required": list(props)[:1]},
        },
    }


TOOLS = [
    _tool("get_weather", "Get the current weather for a city.", city="City name", units="metric or imperial"),
    _tool("web_search", "Search the web and return the top results.", query="What to search for", site="Limit to one site"),
    _tool("read_file", "Read a text file from the project.", path="File path", start_line="First line"),
    _tool("create_event", "Add an event to the calendar.", title="Event title", date="YYYY-MM-DD", time="HH:MM"),
    _tool("convert_currency", "Convert an amount between currencies.", amount="Amount", from_code="Source code", to_code="Target code"),
    _tool("list_orders", "List a customer's recent orders.", customer_id="Customer number"),
    _tool("send_message", "Send a short message to a contact.", to="Contact name", text="Message"),
]
TOOL_CHATS = [
    ("What's the weather in Oslo right now?", 0, {"city": "Oslo"}),
    ("Find recent articles about tidal power.", 1, {"query": "tidal power recent articles"}),
    ("Open src/main.rs and tell me what it does.", 2, {"path": "src/main.rs"}),
    ("Put a dentist visit on 4 May at 9.", 3, {"title": "Dentist", "date": "2027-05-04", "time": "09:00"}),
    ("How much is 250 euros in yen?", 4, {"amount": "250", "from_code": "EUR", "to_code": "JPY"}),
    ("What did customer 8841 buy lately?", 5, {"customer_id": "8841"}),
    ("Tell Priya I'm running ten minutes late.", 6, {"to": "Priya", "text": "I'm running ten minutes late."}),
    ("Is it raining in Lima, and should I take a coat?", 0, {"city": "Lima"}),
    ("Look up who designed the Sydney Opera House.", 1, {"query": "Sydney Opera House architect"}),
    ("Check config/app.toml for the port number.", 2, {"path": "config/app.toml"}),
]
SYSTEM_PROMPTS = [
    "You are a helpful assistant. Use the tools when they help; never guess facts you can look up.",
    "You are an assistant inside a phone app. Look things up with a tool before you answer, and keep answers short.",
    "You help a small support team. Call one tool at a time. If a tool returns nothing, say so plainly.",
]
TOOL_RESULTS = ["12 degrees, light rain", "3 results found", "port = 8080", "done", "41,250"]


def ensure_chat_template(tok: Any, hf_dir: Path | None) -> None:
    if getattr(tok, "chat_template", None) or hf_dir is None:
        return
    tpl = hf_dir / "chat_template.jinja"
    if tpl.is_file():
        tok.chat_template = tpl.read_text(encoding="utf-8")


def render_chat_messages(
    tok: Any,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
    add_generation_prompt: bool = False,
) -> str:
    base: dict[str, Any] = {"tokenize": False, "add_generation_prompt": add_generation_prompt}
    attempts: list[dict[str, Any]] = []
    if tools is not None:
        attempts.append({**base, "tools": tools, "enable_thinking": False})
        attempts.append({**base, "tools": tools})
    attempts.append({**base, "enable_thinking": False})
    attempts.append(base)
    last_err: Exception | None = None
    for kwargs in attempts:
        try:
            return tok.apply_chat_template(messages, **kwargs)
        except Exception as err:
            last_err = err
    assert last_err is not None
    raise last_err


def parse_chatml_txt(text: str) -> list[dict[str, str]]:
    msgs: list[dict[str, str]] = []
    for role, body in CHATML_RE.findall(text):
        if role == "assistant":
            body = EMPTY_THINK_RE.sub("", body)
        msgs.append({"role": role, "content": body})
    return msgs


def calibration_docs(
    tok: Any,
    text_dir: Path,
    chat_dir: Path | None = None,
    hf_dir: Path | None = None,
    max_doc_tokens: int = DEFAULT_MAX_DOC_TOKENS,
    include_tool_chats: bool = True,
    max_docs: int | None = None,
) -> tuple[list[list[int]], dict[str, int]]:
    if max_docs is not None and max_docs <= 0:
        raise SystemExit("--max-docs must be positive")
    ensure_chat_template(tok, hf_dir)
    has_template = bool(getattr(tok, "chat_template", None))
    rng = random.Random(7)

    def encode(text: str) -> list[int]:
        return list(tok(text, add_special_tokens=False).input_ids[:max_doc_tokens])

    tagged: list[tuple[str, list[int]]] = []

    files = sorted(text_dir.glob("*.txt"))
    if not files:
        raise SystemExit(f"no .txt files in {text_dir}")
    for path in files:
        text = path.read_text(encoding="utf-8")
        ids = encode(text)
        if len(ids) >= 2:
            tagged.append(("raw_docs", ids))
        if has_template and text.startswith("User:") and "\nAssistant:" in text:
            user, answer = text[5:].split("\nAssistant:", 1)
            rendered = render_chat_messages(
                tok,
                [{"role": "user", "content": user.strip()}, {"role": "assistant", "content": answer.strip()}],
            )
            c_ids = encode(rendered)
            if len(c_ids) >= 2:
                tagged.append(("raw_chat_docs", c_ids))

    if chat_dir is not None:
        if not chat_dir.is_dir():
            raise SystemExit(f"chat directory not found: {chat_dir}")
        if has_template:
            manifest_path = chat_dir / "manifest.json"
            if manifest_path.is_file():
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                chat_files = [
                    chat_dir / entry["file"]
                    for entry in manifest.get("conversations", [])
                    if entry.get("kept") and (chat_dir / entry["file"]).is_file()
                ]
            else:
                chat_files = sorted(chat_dir.glob("*.txt"))
            if not chat_files:
                raise SystemExit(f"no chat conversations found in {chat_dir}")
            for path in chat_files:
                msgs = parse_chatml_txt(path.read_text(encoding="utf-8"))
                if not msgs:
                    continue
                rendered = render_chat_messages(tok, msgs)
                c_ids = encode(rendered)
                if len(c_ids) >= 2:
                    tagged.append(("calib_chat_docs", c_ids))

    if include_tool_chats and has_template:
        for i, (question, t, args) in enumerate(TOOL_CHATS * 2):
            tools = [TOOLS[t]] + rng.sample([x for x in TOOLS if x is not TOOLS[t]], rng.randint(1, 5))
            rng.shuffle(tools)
            call = {"type": "function", "function": {"name": TOOLS[t]["function"]["name"], "arguments": args}}
            messages: list[dict[str, Any]] = [
                {"role": "system", "content": SYSTEM_PROMPTS[i % len(SYSTEM_PROMPTS)]},
                {"role": "user", "content": question},
                {"role": "assistant", "content": "", "tool_calls": [call]},
            ]
            if i % 2:
                messages.append({"role": "tool", "content": json.dumps({"status": "ok", "result": rng.choice(TOOL_RESULTS)})})
            rendered = render_chat_messages(tok, messages, tools=tools, add_generation_prompt=bool(i % 2))
            t_ids = encode(rendered)
            if len(t_ids) >= 2:
                tagged.append(("tool_chat_docs", t_ids))

    if max_docs is not None:
        tagged = tagged[:max_docs]
    if not tagged:
        raise SystemExit("no calibration documents with >= 2 tokens")
    stats = {"raw_docs": 0, "raw_chat_docs": 0, "calib_chat_docs": 0, "tool_chat_docs": 0}
    docs: list[list[int]] = []
    for kind, ids in tagged:
        stats[kind] += 1
        docs.append(ids)
    stats["total_docs"] = len(docs)
    stats["total_tokens"] = sum(len(d) for d in docs)
    return docs, stats


def _is_linear_module(mod: Any) -> bool:
    return hasattr(mod, "in_features") and hasattr(mod, "out_features")


def is_tied_embeddings(model: Any, cfg: dict[str, Any]) -> bool:
    tcfg = text_config(cfg)
    if tcfg.get("tie_word_embeddings") is True or cfg.get("tie_word_embeddings") is True:
        return True
    in_emb = model.get_input_embeddings()
    out_emb = model.get_output_embeddings()
    if in_emb is None or out_emb is None:
        return True
    if out_emb.weight is in_emb.weight:
        return True
    if hasattr(out_emb.weight, "data_ptr") and hasattr(in_emb.weight, "data_ptr"):
        return bool(out_emb.weight.data_ptr() == in_emb.weight.data_ptr())
    return False


def build_hook_plan(model: Any, cfg: dict[str, Any], include_ple: bool = True) -> tuple[str, list[HookTarget]]:
    arch = detect_arch(cfg)
    tcfg = text_config(cfg)
    num_layers = int(tcfg["num_hidden_layers"])
    out_emb = model.get_output_embeddings()
    out_emb_name: str | None = None

    seen: dict[tuple[int | None, str], HookTarget] = {}
    for name, mod in model.named_modules():
        if out_emb is not None and mod is out_emb:
            out_emb_name = name
        if not _is_linear_module(mod):
            continue
        mapped = layer_key_for_module(name, arch, include_ple=include_ple)
        if mapped is None:
            continue
        layer_idx, key = mapped
        slot = (layer_idx, key)
        if slot in seen:
            raise ValueError(f"duplicate Hessian slot {slot}: {seen[slot].module_name} and {name}")
        seen[slot] = HookTarget(
            filename=f"layer{layer_idx:02d}.{key}.triu.f64",
            layer_idx=layer_idx,
            key=key,
            module_name=name,
            cols=int(mod.in_features),
        )

    for layer_idx in range(num_layers):
        for req in ("attn_in", "attn_o_in"):
            if (layer_idx, req) not in seen:
                raise ValueError(f"{arch}: missing layer {layer_idx} module for {req}")
        has_dense = (layer_idx, "mlp_in") in seen and (layer_idx, "mlp_down_in") in seen
        has_shared = (layer_idx, "shared_in") in seen and (layer_idx, "shared_down_in") in seen
        if arch in ("qwen35", "gemma4") and not has_dense:
            raise ValueError(f"{arch}: missing layer {layer_idx} MLP modules")
        if arch == "gqa_dense" and ((layer_idx, "mlp_in") in seen) != ((layer_idx, "mlp_down_in") in seen):
            raise ValueError(f"gqa_dense: incomplete dense MLP modules at layer {layer_idx}")
        if arch == "gqa_dense" and ((layer_idx, "shared_in") in seen) != ((layer_idx, "shared_down_in") in seen):
            raise ValueError(f"gqa_dense: incomplete shared expert modules at layer {layer_idx}")
        if arch == "gqa_dense" and not has_dense and not has_shared and "num_experts" not in tcfg and "mlp_layer_types" not in tcfg:
            raise ValueError(f"gqa_dense: missing MLP modules at layer {layer_idx}")

    if arch != "gemma4" and not is_tied_embeddings(model, cfg) and out_emb is not None and out_emb_name is not None and _is_linear_module(out_emb):
        seen[(None, "lm_head_in")] = HookTarget(
            filename="lm_head_in.triu.f64",
            layer_idx=None,
            key="lm_head_in",
            module_name=out_emb_name,
            cols=int(out_emb.in_features),
        )

    targets = sorted(
        seen.values(),
        key=lambda t: (t.layer_idx if t.layer_idx is not None else 10**9, KEY_ORDER.get(t.key, 99), t.filename),
    )
    return arch, targets


def build_meta_text(
    arch: str,
    cfg: dict[str, Any],
    targets: list[HookTarget],
    model_name: str,
    total_tokens: int,
    num_docs: int,
) -> str:
    tcfg = text_config(cfg)
    num_layers = int(tcfg["num_hidden_layers"])
    hidden = int(tcfg["hidden_size"])
    clean_name = model_name.replace("\n", "_").replace("\r", "_").strip()

    if arch == "gqa_dense":
        by_layer_key = {(t.layer_idx, t.key): t for t in targets}
        self_attn_o = next((t.cols for t in targets if t.key == "attn_o_in" and ".self_attn." in t.module_name), None)
        if self_attn_o is not None:
            attn_o_cols = self_attn_o
        elif "num_attention_heads" in tcfg and "head_dim" in tcfg:
            attn_o_cols = int(tcfg["num_attention_heads"]) * int(tcfg["head_dim"])
        else:
            attn_o_cols = by_layer_key[(0, "attn_o_in")].cols
        first_moe_layer = next((i for i in range(num_layers) if (i, "mlp_down_in") not in by_layer_key), num_layers)
        dense_inter = by_layer_key[(0, "mlp_down_in")].cols if first_moe_layer > 0 else 0
        shared_downs = [t.cols for t in targets if t.key == "shared_down_in"]
        shared_inter = shared_downs[0] if shared_downs else 0
        lines = [
            "version=1",
            "format=triu_f64_le",
            f"model={clean_name}",
            f"tokens={total_tokens}",
            f"docs={num_docs}",
            f"layers={num_layers}",
            f"first_moe_layer={first_moe_layer}",
            f"hidden={hidden}",
            f"attn_o_cols={attn_o_cols}",
            f"dense_inter={dense_inter}",
            f"shared_inter={shared_inter}",
        ]
        return "\n".join(lines) + "\n"

    lines = [
        "version=1",
        "format=triu_f64_le",
        f"arch={arch}",
        f"model={clean_name}",
        f"tokens={total_tokens}",
        f"docs={num_docs}",
        f"layers={num_layers}",
        f"hidden={hidden}",
    ]
    if arch == "qwen35":
        if "full_attention_interval" in tcfg:
            lines.append(f"full_attention_interval={int(tcfg['full_attention_interval'])}")
        linear_outs = [t.cols for t in targets if t.module_name.endswith("linear_attn.out_proj")]
        if linear_outs:
            lines.append(f"linear_o_cols={linear_outs[0]}")
    elif arch == "gemma4":
        has_ple = any(t.key in ("ple_gate_in", "ple_proj_in") for t in targets)
        lines.append(f"ple_hess={1 if has_ple else 0}")
    return "\n".join(lines) + "\n"


def verify_trunk_hess_dir(out_dir: Path, targets: list[HookTarget]) -> int:
    meta_path = out_dir / "meta.txt"
    if not meta_path.is_file():
        raise RuntimeError(f"missing {meta_path}")
    total_bytes = 0
    for t in targets:
        path = out_dir / t.filename
        if not path.is_file():
            raise RuntimeError(f"missing Hessian file {path}")
        actual = path.stat().st_size
        expected = expected_triu_bytes(t.cols)
        if actual != expected:
            raise RuntimeError(f"{path}: size {actual} != expected {expected} bytes for cols={t.cols}")
        total_bytes += actual
    return total_bytes


def load_model(hf_dir: Path, cfg: dict[str, Any], device: str, dtype_name: str, trust_remote_code: bool = False):
    import torch
    from transformers import AutoModelForCausalLM

    arch = detect_arch(cfg)
    dtype = torch.bfloat16 if dtype_name == "bf16" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        hf_dir,
        dtype=dtype,
        trust_remote_code=trust_remote_code,
    ).eval()
    base = model.model if hasattr(model, "model") else model
    for part in ("vision_tower", "audio_tower", "visual", "embed_vision", "embed_audio"):
        if hasattr(base, part):
            setattr(base, part, None)
    if hasattr(model, "visual"):
        model.visual = None
    gc.collect()

    dev = torch.device(device)
    if arch != "gemma4" or dev.type == "cpu":
        return model.to(dev)

    table = None
    for name, mod in model.named_modules():
        if name.endswith("embed_tokens_per_layer"):
            table = mod
            continue
        for p in mod.parameters(recurse=False):
            p.data = p.data.to(dev)
        for key, b in mod.named_buffers(recurse=False):
            setattr(mod, key, b.to(dev))
    if table is not None:
        table.register_forward_pre_hook(lambda _m, x: (x[0].cpu(), *x[1:]))
        table.register_forward_hook(lambda _m, _x, y: y.to(dev))
    return model


def _make_accum_hook(target: HookTarget, acc: dict[str, Any], counts: collections.Counter[str]):
    def hook(_mod, inputs):
        x = inputs[0].reshape(-1, inputs[0].shape[-1])
        if x.shape[-1] != target.cols:
            raise RuntimeError(f"{target.filename}: input cols {x.shape[-1]} != expected {target.cols}")
        x64 = x.double()
        if target.filename in acc:
            acc[target.filename].addmm_(x64.T, x64)
        else:
            acc[target.filename] = x64.T @ x64
        counts[target.filename] += int(x64.shape[0])

    return hook


def _forward_target(model: Any, need_lm_head: bool) -> Any:
    if need_lm_head:
        return model
    base = getattr(model, "model", None)
    if base is None:
        return model
    return getattr(base, "language_model", base)


def collect_hessians_to_dir(
    model: Any,
    cfg: dict[str, Any],
    docs: list[list[int]],
    out_dir: Path,
    device: str,
    hessian_gb: float = DEFAULT_HESSIAN_GB,
    model_name: str = "model",
    include_ple: bool = True,
    verbose: bool = True,
) -> dict[str, Any]:
    import torch

    if not docs:
        raise ValueError("docs must be non-empty")
    torch.set_grad_enabled(False)
    started = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    arch, targets = build_hook_plan(model, cfg, include_ple=include_ple)
    mod_map = dict(model.named_modules())
    by_name = {t.filename: t for t in targets}
    budget = max(1, int(hessian_gb * 1e9))
    passes = split_passes({t.filename: 8 * t.cols * t.cols for t in targets}, budget)
    total_tokens = sum(len(d) for d in docs)

    for pass_idx, filenames in enumerate(passes, 1):
        pass_targets = [by_name[f] for f in filenames]
        acc: dict[str, torch.Tensor] = {}
        counts: collections.Counter[str] = collections.Counter()
        hooks = []

        pass_has_lm_head = any(t.key == "lm_head_in" for t in pass_targets)
        runner = _forward_target(model, need_lm_head=pass_has_lm_head)

        try:
            for t in pass_targets:
                hooks.append(mod_map[t.module_name].register_forward_pre_hook(_make_accum_hook(t, acc, counts)))
            for ids in docs:
                inp = torch.tensor([ids], dtype=torch.long, device=dev)
                runner(input_ids=inp, use_cache=False)
        finally:
            for h in hooks:
                h.remove()

        for t in pass_targets:
            n_tok = counts[t.filename]
            if n_tok != total_tokens:
                raise RuntimeError(f"{t.filename}: saw {n_tok} tokens, expected {total_tokens}")
            h_mat = acc.pop(t.filename) / float(n_tok)
            write_triu_f64(out_dir / t.filename, h_mat)
            del h_mat
        acc.clear()
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        if verbose:
            print(
                f"pass {pass_idx}/{len(passes)}: wrote {len(pass_targets)} files ({time.time() - started:.1f}s)",
                flush=True,
            )

    meta_text = build_meta_text(arch, cfg, targets, model_name, total_tokens, len(docs))
    meta_tmp = out_dir / "meta.txt.tmp"
    try:
        meta_tmp.write_text(meta_text, encoding="utf-8")
        meta_tmp.replace(out_dir / "meta.txt")
    finally:
        meta_tmp.unlink(missing_ok=True)

    total_bytes = verify_trunk_hess_dir(out_dir, targets)
    peak_vram_gb = torch.cuda.max_memory_allocated(dev) / (1024**3) if dev.type == "cuda" else 0.0
    return {
        "arch": arch,
        "files": len(targets),
        "total_bytes": total_bytes,
        "total_tokens": total_tokens,
        "num_docs": len(docs),
        "num_passes": len(passes),
        "elapsed_secs": time.time() - started,
        "peak_vram_gb": peak_vram_gb,
        "targets": targets,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=DESCRIPTION, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("hf_dir", type=Path, help="official BF16 Hugging Face model directory")
    ap.add_argument("out_dir", type=Path, help="output trunk_hess directory")
    ap.add_argument("--text", type=Path, required=True, help="directory of calibration .txt files")
    ap.add_argument("--chat", type=Path, default=None, help="optional directory of ChatML .txt files / manifest.json")
    ap.add_argument("--no-tool-chats", action="store_true", help="skip built-in tool-calling calibration chats")
    ap.add_argument("--max-doc-tokens", type=int, default=DEFAULT_MAX_DOC_TOKENS, help="max tokens per calibration doc")
    ap.add_argument("--max-docs", type=int, default=None, help="cap total calibration docs (for smoke runs)")
    ap.add_argument("--device", default="cuda:0", help="torch device (e.g. cuda:0, cpu)")
    ap.add_argument("--dtype", choices=("bf16", "fp32"), default="bf16", help="model forward dtype")
    ap.add_argument(
        "--hessian-gb",
        type=float,
        default=DEFAULT_HESSIAN_GB,
        help="GPU memory budget in GB for float64 Hessian accumulators per pass",
    )
    ap.add_argument("--skip-ple", action="store_true", help="skip optional Gemma 4 ple_gate_in / ple_proj_in Hessians")
    ap.add_argument("--trust-remote-code", action="store_true", help="allow custom HF modeling code (e.g. LFM3)")
    ap.add_argument("--overwrite", action="store_true", help="allow overwriting an existing meta.txt in out_dir")
    a = ap.parse_args(argv)

    if (a.out_dir / "meta.txt").exists() and not a.overwrite:
        raise SystemExit(f"{a.out_dir / 'meta.txt'} exists; pass --overwrite to replace it")
    cfg_path = a.hf_dir / "config.json"
    if not cfg_path.is_file():
        raise SystemExit(f"missing {cfg_path}")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    detect_arch(cfg)

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.hf_dir, trust_remote_code=a.trust_remote_code)
    docs, doc_stats = calibration_docs(
        tok,
        a.text,
        chat_dir=a.chat,
        hf_dir=a.hf_dir,
        max_doc_tokens=a.max_doc_tokens,
        include_tool_chats=not a.no_tool_chats,
        max_docs=a.max_docs,
    )
    print(
        f"calibration: {doc_stats['total_docs']} docs, {doc_stats['total_tokens']} tokens "
        f"(raw={doc_stats['raw_docs']}, raw_chat={doc_stats['raw_chat_docs']}, "
        f"calib_chat={doc_stats['calib_chat_docs']}, tool={doc_stats['tool_chat_docs']})",
        flush=True,
    )
    model = load_model(a.hf_dir, cfg, a.device, a.dtype, trust_remote_code=a.trust_remote_code)
    summary = collect_hessians_to_dir(
        model,
        cfg,
        docs,
        a.out_dir,
        a.device,
        hessian_gb=a.hessian_gb,
        model_name=a.hf_dir.name,
        include_ple=not a.skip_ple,
        verbose=True,
    )
    print(
        f"done: arch={summary['arch']} files={summary['files']} "
        f"size={summary['total_bytes'] / (1024**2):.1f} MiB "
        f"passes={summary['num_passes']} peak_vram={summary['peak_vram_gb']:.2f} GiB "
        f"elapsed={summary['elapsed_secs']:.1f}s -> {a.out_dir}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
