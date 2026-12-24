#!/usr/bin/env -S uv run --no-project --python >=3.10 --with torch --with transformers>=5 --with safetensors --with jinja2
"""Re-round the Q4_G32 trunk of a dense `.aegon` pack with GPTQ, calibrated on real text.

Plain rounding treats every weight as equally important. On small models that loses enough to change
decisions (Qwen3.5-2B stopped calling tools). GPTQ measures which input directions each layer really
uses and pushes the rounding error into the others. Same format, same size, same speed: only the 4-bit
codes and scales of the layer matrices (and a separate output head) change; embeddings, norms, config
and tokenizer are copied.

  aegon_pack --profile q4 <hf_dir> base.aegon
  scripts/calibrate-q4.py <hf_dir> base.aegon out.aegon --text <dir of .txt files> [--device cuda:0]

Gemma 4: when Google publishes weights trained for 4 bits (`*-qat-q4_0-unquantized`), pack those instead. They
already fit Q4_G32 exactly, so there is nothing to calibrate.

`User: ... \\nAssistant: ...` text files are also used through the model's chat template. Generic tool-use
chats are built in. Never calibrate on benchmark questions.
"""

from __future__ import annotations

import argparse
import collections
import json
import random
import shutil
import struct
import sys
import time
from pathlib import Path

HEADER_SIZE = 4096
ENTRY_SIZE = 128
MAGIC = b"AEGON\0\x01\0"
DTYPE_Q4G32 = 4
GROUP = 32
BLOCK = 128
MAX_DOC_TOKENS = 1500

DESCRIPTION = """Re-round the Q4_G32 trunk of a dense `.aegon` pack with GPTQ, calibrated on real text.

Plain rounding treats every weight as equally important. On small models that loses enough to change
decisions (Qwen3.5-2B stopped calling tools). GPTQ measures which input directions each layer really
uses and pushes the rounding error into the others. Same format, same size, same speed: only the 4-bit
codes and scales of the layer matrices (and a separate output head) change; embeddings, norms, config
and tokenizer are copied.

  aegon_pack --profile q4 <hf_dir> base.aegon
  scripts/calibrate-q4.py <hf_dir> base.aegon out.aegon --text <dir of .txt files> [--device cuda:0]

Gemma 4: when Google publishes weights trained for 4 bits (`*-qat-q4_0-unquantized`), pack those instead. They
already fit Q4_G32 exactly, so there is nothing to calibrate.

`User: ... \\nAssistant: ...` text files are also used through the model's chat template. Generic tool-use
chats are built in. Never calibrate on benchmark questions.
"""

# HF module suffix -> `.aegon` tensor suffix.
NAMES = {
    "self_attn.q_proj": "attn_q",
    "self_attn.k_proj": "attn_k",
    "self_attn.v_proj": "attn_v",
    "self_attn.o_proj": "attn_output",
    "linear_attn.in_proj_qkv": "attn_qkv",
    "linear_attn.in_proj_z": "attn_gate",
    "linear_attn.out_proj": "ssm_out",
    "mlp.gate_proj": "ffn_gate",
    "mlp.up_proj": "ffn_up",
    "mlp.down_proj": "ffn_down",
}
GEMMA4_NAMES = {
    "self_attn.q_proj": "q",
    "self_attn.k_proj": "k",
    "self_attn.v_proj": "v",
    "self_attn.o_proj": "o",
    "mlp.gate_proj": "gate",
    "mlp.up_proj": "up",
    "mlp.down_proj": "down",
    "per_layer_input_gate": "ple_gate",
    "per_layer_projection": "ple_proj",
}
# Matrices that read the same input share one Hessian, collected at the first of them.
SAME_INPUT = {
    "attn_k": "attn_q",
    "attn_v": "attn_q",
    "attn_gate": "attn_qkv",
    "ffn_up": "ffn_gate",
    "k": "q",
    "v": "q",
    "up": "gate",
}


def pack_name(module: str, gemma4: bool = False) -> str | None:
    """`.aegon` tensor name of an HF language-model matrix, or None. The pack may still lack it."""
    if gemma4 and module.endswith("per_layer_model_projection"):
        return "ple_model_proj"
    parts = module.split(".")
    if "layers" not in parts or "vision_tower" in parts or "audio_tower" in parts:
        return None
    i = parts.index("layers")
    kind = (GEMMA4_NAMES if gemma4 else NAMES).get(".".join(parts[i + 2 :]))
    if kind is None:
        return None
    return f"l{parts[i + 1]}.{kind}" if gemma4 else f"blk.{parts[i + 1]}.{kind}.weight"


def hessian_key(target: str) -> str:
    """The matrix whose inputs `target` shares (often itself)."""
    head, _, kind = target.removesuffix(".weight").rpartition(".")
    if not head or kind not in SAME_INPUT:
        return target
    return f"{head}.{SAME_INPUT[kind]}" + (".weight" if target.endswith(".weight") else "")


def split_passes(sizes: dict[str, int], limit: int) -> list[list[str]]:
    """Group Hessians into forward passes that each hold at most `limit` bytes (or one Hessian)."""
    passes: list[list[str]] = []
    used = limit + 1
    for key, size in sizes.items():
        if used + size > limit:
            passes.append([])
            used = 0
        passes[-1].append(key)
        used += size
    return passes


def _tool(name: str, description: str, **params: str) -> dict:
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


def calibration_docs(tok, text_dir: Path) -> list[list[int]]:
    rng = random.Random(7)
    encode = lambda s: tok(s, add_special_tokens=False).input_ids[:MAX_DOC_TOKENS]
    chat = lambda m, **k: encode(tok.apply_chat_template(m, tokenize=False, **k))
    docs = []
    files = sorted(text_dir.glob("*.txt"))
    if not files:
        raise SystemExit(f"no .txt files in {text_dir}")
    for f in files:
        text = f.read_text(encoding="utf-8")
        docs.append(encode(text))
        if text.startswith("User:") and "\nAssistant:" in text:
            user, answer = text[5:].split("\nAssistant:", 1)
            docs.append(chat([{"role": "user", "content": user.strip()}, {"role": "assistant", "content": answer.strip()}]))
    for i, (question, t, args) in enumerate(TOOL_CHATS * 2):
        tools = [TOOLS[t]] + rng.sample([x for x in TOOLS if x is not TOOLS[t]], rng.randint(1, 5))
        rng.shuffle(tools)
        call = {"type": "function", "function": {"name": TOOLS[t]["function"]["name"], "arguments": args}}
        messages = [
            {"role": "system", "content": SYSTEM_PROMPTS[i % len(SYSTEM_PROMPTS)]},
            {"role": "user", "content": question},
            {"role": "assistant", "content": "", "tool_calls": [call]},
        ]
        if i % 2:
            messages.append({"role": "tool", "content": json.dumps({"status": "ok", "result": rng.choice(TOOL_RESULTS)})})
        docs.append(chat(messages, tools=tools, add_generation_prompt=bool(i % 2), enable_thinking=False))
    return docs


def read_q4_table(path: Path) -> dict[str, tuple[int, int, int, int]]:
    """`{tensor name: (rows, cols, data offset, data size)}` of the unrotated 2D Q4_G32 tensors."""
    out = {}
    with path.open("rb") as f:
        header = f.read(HEADER_SIZE)
        if header[:8] != MAGIC:
            raise SystemExit(f"{path}: not an .aegon v1 file")
        table_offset, count = struct.unpack("<QI", header[48:60])
        f.seek(table_offset)
        for _ in range(count):
            e = f.read(ENTRY_SIZE)
            dtype, ndim = struct.unpack("<II", e[64:72])
            rows, cols = struct.unpack("<2Q", e[72:88])
            offset, size, flags = struct.unpack("<QQI", e[104:124])
            if dtype == DTYPE_Q4G32 and ndim == 2 and flags == 0:
                out[e[:64].split(b"\0")[0].decode()] = (rows, cols, offset, size)
    return out


def scales_offset(rows: int, cols: int) -> int:
    return (rows * cols // 2 + 127) // 128 * 128


def encode_q4(codes, scales) -> bytes:
    """`codes` int [rows, cols] in -8..7 and `scales` [rows, cols/32] to the Q4_G32 SoA layout."""
    import torch

    rows, cols = codes.shape
    u = (codes + 8).to(torch.uint8).view(rows, cols // GROUP, 2, GROUP // 2)
    packed = (u[:, :, 0] | (u[:, :, 1] << 4)).contiguous().cpu().numpy().tobytes()
    sc = scales.half().contiguous().cpu().numpy().astype("<f2").tobytes()
    return packed + bytes(scales_offset(rows, cols) - len(packed)) + sc


def decode_q4(raw: bytes, rows: int, cols: int, device):
    import numpy as np
    import torch

    n = rows * cols // 2
    q = torch.from_numpy(np.frombuffer(raw, np.uint8, n).copy()).to(device).view(rows, cols // GROUP, GROUP // 2)
    codes = torch.stack([q & 15, q >> 4], 2).view(rows, cols // GROUP, GROUP).float() - 8
    sc = np.frombuffer(raw, "<f2", rows * cols // GROUP, scales_offset(rows, cols)).astype(np.float32)
    return (codes * torch.from_numpy(sc).to(device).view(rows, -1, 1)).view(rows, cols)


def best_scales(w, weight):
    """Per-group f16 scale with the lowest `weight`ed squared error, by grid search below the max-abs scale."""
    import torch

    groups = w.unflatten(-1, (-1, GROUP))
    top = groups.abs().amax(-1, keepdim=True) / 7
    best = best_err = None
    for k in (*range(50, 106, 5), 87.5):  # 87.5: the largest weight is code -8, as in weights trained for 4 bits
        s = (top * k / 100).half().float()
        r = torch.where(s > 0, (groups / s).round().clamp(-8, 7), 0) * s
        err = ((r - groups).square() * weight.view(1, -1, GROUP)).sum(-1, keepdim=True)
        if best is None:
            best, best_err = s, err
        else:
            better = err < best_err
            best, best_err = torch.where(better, s, best), torch.where(better, err, best_err)
    return best.squeeze(-1)


def gptq(w, hessian, damp: float):
    """GPTQ with fixed groups. Returns (codes, scales)."""
    import torch

    n = w.shape[1]
    lam = damp * hessian.diagonal().mean()
    scales = best_scales(w, hessian.diagonal() + lam)
    h = hessian.double()
    h.diagonal().add_(lam)
    u = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(h)), upper=True).float()
    w = w.clone()
    codes = torch.zeros_like(w)
    for b in range(0, n, BLOCK):
        e = min(b + BLOCK, n)
        errs = torch.zeros_like(w[:, b:e])
        for j in range(b, e):
            s = scales[:, j // GROUP]
            q = torch.where(s > 0, (w[:, j] / s).round().clamp(-8, 7), 0)
            codes[:, j] = q
            err = (w[:, j] - q * s) / u[j, j]
            w[:, j + 1 : e].addr_(err, u[j, j + 1 : e], alpha=-1)
            errs[:, j - b] = err
        w[:, e:] -= errs @ u[b:e, e:]
    return codes, scales


def output_error(delta, w, hessian) -> float:
    """Expected squared output error over the calibration inputs, relative to the output itself."""
    return (((delta @ hessian) * delta).sum() / ((w @ hessian) * w).sum()).item()


def load_model(hf_dir: Path, device: str, bf16: bool):
    """The official weights in f32 (or bf16). Gemma 4's huge per-layer embedding table stays in bf16 on the CPU."""
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM

    gemma4 = AutoConfig.from_pretrained(hf_dir).model_type.startswith("gemma4")
    dtype = torch.bfloat16 if gemma4 or bf16 else torch.float32
    model = AutoModelForCausalLM.from_pretrained(hf_dir, dtype=dtype).eval()
    if not gemma4:
        return model.to(device), False
    for part in ("vision_tower", "audio_tower", "embed_vision", "embed_audio"):
        if hasattr(model.model, part):
            setattr(model.model, part, None)
    table = None
    for name, mod in model.named_modules():
        if name.endswith("embed_tokens_per_layer"):
            table = mod
            continue
        for p in mod.parameters(recurse=False):
            p.data = p.data.to(device, None if bf16 else torch.float32)
        for key, b in mod.named_buffers(recurse=False):
            setattr(mod, key, b.to(device, torch.float32 if b.is_floating_point() and not bf16 else None))
    if table is not None:
        table.register_forward_pre_hook(lambda _m, x: (x[0].cpu(), *x[1:]))
        table.register_forward_hook(lambda _m, _x, y: y.to(device))
    return model, True


def main() -> int:
    ap = argparse.ArgumentParser(description=DESCRIPTION, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("hf_dir", type=Path)
    ap.add_argument("base", type=Path, help="existing q4 pack of the same model")
    ap.add_argument("out", type=Path)
    ap.add_argument("--text", type=Path, required=True, help="directory of calibration .txt files")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--damp", type=float, default=0.01)
    ap.add_argument("--bf16", action="store_true", help="run the model in bf16: half the GPU memory")
    ap.add_argument("--hessian-gb", type=float, default=8, help="GPU memory for statistics; less means more passes over the text")
    a = ap.parse_args()
    if a.out.exists():
        raise SystemExit(f"{a.out} exists; refusing to overwrite it")

    import torch
    from transformers import AutoTokenizer

    torch.set_grad_enabled(False)
    started = time.time()
    table = read_q4_table(a.base)
    tok = AutoTokenizer.from_pretrained(a.hf_dir)
    docs = calibration_docs(tok, a.text)
    model, gemma4 = load_model(a.hf_dir, a.device, a.bf16)

    layers: dict[str, torch.nn.Module] = {}
    for name, mod in model.named_modules():
        target = pack_name(name, gemma4) if isinstance(mod, torch.nn.Linear) else None
        if target in table:
            layers[target] = mod
    if not layers:
        raise SystemExit(f"{a.base}: no Q4_G32 layer matrices match {a.hf_dir}")
    head = model.get_output_embeddings()
    if head.weight is not model.get_input_embeddings().weight and "output.weight" in table:
        layers["output.weight"] = head
    groups: dict[str, list[str]] = collections.defaultdict(list)
    for target in layers:
        groups[hessian_key(target)].append(target)

    hessians: dict[str, torch.Tensor] = {}
    counts: collections.Counter = collections.Counter()

    def collect(key: str):
        def hook(_mod, inputs):
            x = inputs[0].reshape(-1, inputs[0].shape[-1]).float()
            if key in hessians:
                hessians[key].addmm_(x.T, x)
            else:
                hessians[key] = x.T @ x
            counts[key] += len(x)

        return hook

    done: dict[str, torch.Tensor] = {}
    for keys in split_passes({k: 4 * layers[k].in_features ** 2 for k in groups}, int(a.hessian_gb * 1e9)):
        hooks = [layers[k].register_forward_pre_hook(collect(k)) for k in keys]
        for ids in docs:
            model(torch.tensor([ids], device=a.device), use_cache=False)  # full logits: the head needs every position
        for h in hooks:
            h.remove()
        done.update({k: (h / counts[k]).cpu() for k, h in hessians.items()})
        hessians.clear()
        torch.cuda.empty_cache()
    hessians = done
    print(f"{len(docs)} documents, {sum(map(len, docs))} tokens, {len(layers)} matrices ({time.time() - started:.0f} s)", flush=True)

    tmp = a.out.with_name(a.out.name + ".tmp")
    shutil.copyfile(a.base, tmp)
    before = after = 0.0
    try:
        with tmp.open("r+b") as f:
            for key, targets in groups.items():
                h = hessians.pop(key).to(a.device)
                weights = [layers[t].weight.data.float() for t in targets]
                codes, scales = gptq(torch.cat(weights), h, a.damp)
                row = 0
                for t, w in zip(targets, weights):
                    rows, cols, offset, size = table[t]
                    if (rows, cols) != tuple(w.shape):
                        raise SystemExit(f"{t}: pack has {rows}x{cols}, model has {tuple(w.shape)}")
                    f.seek(offset)
                    old = decode_q4(f.read(size), rows, cols, a.device)
                    # Guards against a pack of another model, or one whose rows were reordered on packing.
                    if (old - w).square().sum() > 0.05 * w.square().sum():
                        raise SystemExit(f"{t}: the pack's weights do not match {a.hf_dir}")
                    c, s = codes[row : row + rows], scales[row : row + rows]
                    row += rows
                    data = encode_q4(c, s)
                    if len(data) > size:
                        raise SystemExit(f"{t}: {len(data)} bytes do not fit in {size}")
                    f.seek(offset)
                    f.write(data)
                    new = decode_q4(data, rows, cols, a.device)
                    before += output_error(old - w, w, h)
                    after += output_error(new - w, w, h)
                print(f"{key.removesuffix('.weight')}: done ({time.time() - started:.0f} s)", flush=True)
        tmp.rename(a.out)
    finally:
        tmp.unlink(missing_ok=True)
    n = len(layers)
    print(f"mean relative output error: {before / n:.5f} -> {after / n:.5f}\nwrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
