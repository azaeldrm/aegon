from __future__ import annotations

import collections
import json
import math
import time
from pathlib import Path
from types import SimpleNamespace

GDP_IN_PARTS = ("v_proj", "k_proj", "q_proj", "z_proj", "b_proj", "a_proj")
DORY2_SAME_INPUT = {
    "attn_k": "attn_q",
    "attn_v": "attn_q",
}


def dory2_hessian_key(target: str) -> str:
    head, _, kind = target.removesuffix(".weight").rpartition(".")
    if not head or kind not in DORY2_SAME_INPUT:
        return target
    return f"{head}.{DORY2_SAME_INPUT[kind]}.weight"


class Dory2Tokenizer:
    def __init__(self, hf_dir: Path):
        from jinja2 import Environment
        from tokenizers import Tokenizer

        self._tok = Tokenizer.from_file(str(hf_dir / "tokenizer.json"))
        self._tpl = Environment().from_string((hf_dir / "chat_template.jinja").read_text(encoding="utf-8"))

    def __call__(self, text: str, add_special_tokens: bool = False):
        return SimpleNamespace(input_ids=self._tok.encode(text, add_special_tokens=add_special_tokens).ids)

    def apply_chat_template(self, messages, tokenize: bool = False, **options) -> str:
        if tokenize:
            raise ValueError("Dory2Tokenizer.apply_chat_template requires tokenize=False")
        return self._tpl.render(messages=messages, **options)

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        return self._tok.decode(ids, skip_special_tokens=skip_special_tokens)


def dory2_targets(cfg: dict) -> list[str]:
    targets: list[str] = []
    ni = cfg["n_input_layers"]
    for i, kind in enumerate(cfg["layer_types"]):
        if i >= ni:
            targets.append(f"blk.{i}.loop_down.weight")
            targets.append(f"blk.{i}.loop_up.weight")
        if kind == "linear_attention":
            targets.append(f"blk.{i}.gdp_in.weight")
            targets.append(f"blk.{i}.gdp_out.weight")
        elif kind == "full_attention":
            targets.append(f"blk.{i}.attn_q.weight")
            targets.append(f"blk.{i}.attn_k.weight")
            targets.append(f"blk.{i}.attn_v.weight")
            targets.append(f"blk.{i}.attn_output.weight")
        elif kind == "mlp":
            targets.append(f"blk.{i}.ffn_up.weight")
            targets.append(f"blk.{i}.ffn_down.weight")
        else:
            raise ValueError(f"unsupported Dory2 layer type {kind!r} at layer {i}")
    targets.append("loop.state_proj.weight")
    if not cfg.get("tie_word_embeddings", False):
        targets.append("output.weight")
    return targets


def dory2_hessian_dims(cfg: dict) -> dict[str, int]:
    hidden = cfg["hidden_size"]
    ni = cfg["n_input_layers"]
    vd = cfg["linear_num_value_heads"] * cfg["linear_value_head_dim"]
    attn_dim = cfg["num_attention_heads"] * cfg["head_dim"]
    dims: dict[str, int] = {
        "loop.state_proj.weight": hidden,
        "output.weight": hidden,
    }
    for i, kind in enumerate(cfg["layer_types"]):
        if i >= ni:
            dims[f"blk.{i}.loop_down.weight"] = hidden
            dims[f"blk.{i}.loop_up.weight"] = cfg["loop_adapter_rank"]
        if kind == "linear_attention":
            dims[f"blk.{i}.gdp_in.weight"] = hidden
            dims[f"blk.{i}.gdp_out.weight"] = vd
        elif kind == "full_attention":
            dims[f"blk.{i}.attn_q.weight"] = hidden
            dims[f"blk.{i}.attn_output.weight"] = attn_dim
        elif kind == "mlp":
            dims[f"blk.{i}.ffn_up.weight"] = hidden
            dims[f"blk.{i}.ffn_down.weight"] = cfg["intermediate_size"]
        else:
            raise ValueError(f"unsupported Dory2 layer type {kind!r} at layer {i}")
    return dims


def loop_target_weights(max_loops: int) -> dict[int, float]:
    if max_loops <= 1:
        return {1: 1.0}
    other = 0.5 / (max_loops - 1)
    return {k: (0.5 if k == 2 else other) for k in range(1, max_loops + 1)}


def plan_batches(
    docs: list[list[int]],
    max_loops: int = 4,
    batch_tokens: int = 4096,
    max_batch: int = 8,
) -> list[tuple[int, list[list[int]]]]:
    non_empty = [d for d in docs if d]
    if not non_empty:
        return []
    weights = loop_target_weights(max_loops)
    ks = sorted(weights, key=lambda k: (0 if k == 2 else 1, k))
    buckets: dict[int, list[list[int]]] = {k: [] for k in range(1, max_loops + 1)}
    totals: dict[int, int] = dict.fromkeys(range(1, max_loops + 1), 0)
    ordered = sorted(enumerate(non_empty), key=lambda item: (-len(item[1]), item[0]))
    for _, doc in ordered:
        chosen = min(ks, key=lambda k: (totals[k] / weights[k], 0 if k == 2 else 1, k))
        buckets[chosen].append(doc)
        totals[chosen] += len(doc)
    batches: list[tuple[int, list[list[int]]]] = []
    for k in range(1, max_loops + 1):
        bucket = sorted(buckets[k], key=len)
        cur: list[list[int]] = []
        for doc in bucket:
            if cur and (len(cur) >= max_batch or len(doc) * (len(cur) + 1) > batch_tokens):
                batches.append((k, cur))
                cur = []
            cur.append(doc)
        if cur:
            batches.append((k, cur))
    return batches


def pad_batch(docs: list[list[int]], pad_id: int, device: str):
    import torch

    max_len = max(len(d) for d in docs)
    ids = torch.full((len(docs), max_len), pad_id, dtype=torch.long, device=device)
    mask = torch.zeros((len(docs), max_len), dtype=torch.bool, device=device)
    for row, doc in enumerate(docs):
        n = len(doc)
        ids[row, :n] = torch.tensor(doc, dtype=torch.long, device=device)
        mask[row, :n] = True
    return ids, mask


def cond_index(loops: int, k: int) -> int:
    return loops * (loops - 1) // 2 + k


def rms(x, w, eps: float):
    import torch

    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w


def _cond_vec(cfg: dict, raw: dict, progress: float, budget: float, device: str, dtype):
    import torch
    import torch.nn.functional as F

    d = cfg["loop_conditioning_hidden_size"]
    fr = torch.exp(-math.log(100.0) * torch.arange(d // 2, device=device, dtype=torch.float32) / (d // 2))

    def encode(v: float):
        a = v * fr * 100.0
        return torch.cat([a.cos(), a.sin()])

    x = torch.cat([encode(progress), encode(budget)]).to(dtype)
    h = F.silu(F.linear(x, raw["model.loop_conditioner.mlp.0.weight"], raw["model.loop_conditioner.mlp.0.bias"]))
    return F.linear(h, raw["model.loop_conditioner.mlp.2.weight"], raw["model.loop_conditioner.mlp.2.bias"])


def _load_raw_safetensors(hf_dir: Path, device: str, dtype) -> dict:
    from safetensors import safe_open

    index_path = hf_dir / "model.safetensors.index.json"
    if index_path.exists():
        shards = sorted(set(json.loads(index_path.read_text(encoding="utf-8"))["weight_map"].values()))
    else:
        shards = ["model.safetensors"]
    raw = {}
    for shard in shards:
        with safe_open(str(hf_dir / shard), framework="pt", device=device) as handle:
            keys = handle.keys()
            for key in keys:
                raw[key] = handle.get_tensor(key).to(dtype)
    return raw


def _build_weights_from_hf(cfg: dict, raw: dict, device: str, dtype) -> dict:
    import torch
    import torch.nn.functional as F

    ni = cfg["n_input_layers"]
    nr = cfg["n_recurrent_layers"]
    num_layers = cfg["num_hidden_layers"]
    max_loops = cfg["loop_conditioning_max_loops"]
    w: dict = {
        "token_embd.weight": raw.pop("model.embed_tokens.weight"),
        "output_norm.weight": raw.pop("model.norm_f.weight"),
        "loop.entry_norm.weight": raw.pop("model.loop_seam.entry_norm.weight"),
        "loop.base_alpha": F.softplus(raw.pop("model.state_update.base_alpha_raw")),
        "loop.state_proj.weight": raw.pop("model.state_update.proj.weight"),
        "loop.state_proj.bias": raw.pop("model.state_update.proj.bias"),
    }
    if cfg.get("tie_word_embeddings", False):
        w["output.weight"] = w["token_embd.weight"]
    else:
        w["output.weight"] = raw.pop("lm_head.weight")

    for i, kind in enumerate(cfg["layer_types"]):
        p = f"model.layers.{i}."
        w[f"blk.{i}.norm.weight"] = raw.pop(p + "norm.weight")
        if i >= ni:
            w[f"blk.{i}.loop_down.weight"] = raw.pop(p + "loop_conditioning.down_proj.weight")
            w[f"blk.{i}.loop_up.weight"] = raw.pop(p + "loop_conditioning.up_proj.weight")
        if kind == "linear_attention":
            parts = [raw.pop(p + f"mixer.{part}.weight") for part in GDP_IN_PARTS]
            w[f"blk.{i}.gdp_in.weight"] = torch.cat(parts, dim=0)
            w[f"blk.{i}.gdp_conv.weight"] = raw.pop(p + "mixer.conv1d.weight")
            w[f"blk.{i}.gdp_a_log"] = raw.pop(p + "mixer.A_log")
            w[f"blk.{i}.gdp_dt_bias"] = raw.pop(p + "mixer.dt_bias")
            w[f"blk.{i}.gdp_norm.weight"] = raw.pop(p + "mixer.norm.weight")
            w[f"blk.{i}.gdp_out.weight"] = raw.pop(p + "mixer.out_proj.weight")
        elif kind == "full_attention":
            w[f"blk.{i}.attn_q.weight"] = raw.pop(p + "mixer.q_proj.weight")
            w[f"blk.{i}.attn_k.weight"] = raw.pop(p + "mixer.k_proj.weight")
            w[f"blk.{i}.attn_v.weight"] = raw.pop(p + "mixer.v_proj.weight")
            w[f"blk.{i}.attn_output.weight"] = raw.pop(p + "mixer.o_proj.weight")
        elif kind == "mlp":
            w[f"blk.{i}.ffn_up.weight"] = raw.pop(p + "mixer.up_proj.weight")
            w[f"blk.{i}.ffn_down.weight"] = raw.pop(p + "mixer.down_proj.weight")
        else:
            raise ValueError(f"unsupported Dory2 layer type {kind!r} at layer {i}")

    rec_cvs = []
    rec_k0 = []
    for loops in range(1, max_loops + 1):
        budget = loops / max_loops
        for k in range(loops):
            rec_cvs.append(_cond_vec(cfg, raw, (k + 1) / loops, budget, device, dtype))
            rec_k0.append(k == 0)
    rec_cv_mat = torch.stack(rec_cvs, dim=0)
    out_cv_mat = torch.stack(
        [_cond_vec(cfg, raw, 1.0, loops / max_loops, device, dtype) for loops in range(1, max_loops + 1)],
        dim=0,
    )

    for tbl_name, hf_name, zero_k0 in (
        ("loop.entry_gamma", "model.loop_seam.entry_gamma", True),
        ("loop.entry_beta", "model.loop_seam.entry_beta", True),
        ("loop.input_mix", "model.loop_seam.input_mix", True),
        ("loop.exit_gate", "model.loop_seam.exit_gate", False),
    ):
        tbl = F.linear(rec_cv_mat, raw.pop(hf_name + ".weight"), raw.pop(hf_name + ".bias"))
        if zero_k0:
            for idx, is_k0 in enumerate(rec_k0):
                if is_k0:
                    tbl[idx].zero_()
        w[tbl_name] = tbl

    for i in range(ni, num_layers):
        cv_mat = rec_cv_mat if i < ni + nr else out_cv_mat
        q = f"model.layers.{i}.loop_conditioning."
        for tbl_sfx, hf_sfx in (
            ("loop_gamma", "gamma_head"),
            ("loop_beta", "beta_head"),
            ("loop_gate", "gate_head"),
            ("loop_adapter_gate", "adapter_gate"),
        ):
            w[f"blk.{i}.{tbl_sfx}"] = F.linear(cv_mat, raw.pop(q + hf_sfx + ".weight"), raw.pop(q + hf_sfx + ".bias"))

    raw.clear()
    return w


class BatchedDory2:
    def __init__(self, cfg: dict, weights: dict, device: str, dtype):
        self.c = cfg
        self.w = weights
        self.device = device
        self.dtype = dtype
        self.eps = float(cfg["rms_norm_eps"])
        self.layer_types = list(cfg["layer_types"])
        self.ni = cfg["n_input_layers"]
        self.nr = cfg["n_recurrent_layers"]
        self.num_layers = cfg["num_hidden_layers"]
        self.max_loops = cfg["loop_conditioning_max_loops"]

    @classmethod
    def from_hf(cls, hf_dir: Path, device: str, bf16: bool = False) -> BatchedDory2:
        import torch

        cfg = json.loads((hf_dir / "config.json").read_text(encoding="utf-8"))
        dtype = torch.bfloat16 if bf16 else torch.float32
        raw = _load_raw_safetensors(hf_dir, device, dtype)
        weights = _build_weights_from_hf(cfg, raw, device, dtype)
        return cls(cfg, weights, device, dtype)

    def _attn(self, i: int, x, on_input):
        import torch.nn.functional as F

        c = self.c
        w = self.w
        bsz, seq_len, _ = x.shape
        nh = c["num_attention_heads"]
        nk = c["num_key_value_heads"]
        hd = c["head_dim"]
        if on_input is not None:
            on_input(f"blk.{i}.attn_q.weight", x)
        q = F.linear(x, w[f"blk.{i}.attn_q.weight"]).view(bsz, seq_len, nh, hd).transpose(1, 2)
        k = F.linear(x, w[f"blk.{i}.attn_k.weight"]).view(bsz, seq_len, nk, hd).transpose(1, 2)
        v = F.linear(x, w[f"blk.{i}.attn_v.weight"]).view(bsz, seq_len, nk, hd).transpose(1, 2)
        rep = nh // nk
        k = k.repeat_interleave(rep, 1)
        v = v.repeat_interleave(rep, 1)
        o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        o = o.transpose(1, 2).reshape(bsz, seq_len, nh * hd)
        if on_input is not None:
            on_input(f"blk.{i}.attn_output.weight", o)
        return F.linear(o, w[f"blk.{i}.attn_output.weight"])

    def _gdp(self, i: int, x, on_input):
        import torch
        import torch.nn.functional as F

        c = self.c
        w = self.w
        bsz, seq_len, _ = x.shape
        m = c["linear_num_householder"]
        hv, dv = c["linear_num_value_heads"], c["linear_value_head_dim"]
        hk, dk = c["linear_num_key_heads"], c["linear_key_head_dim"]
        vd, kd, kern = hv * dv, hk * dk, c["linear_conv_kernel_dim"]
        conv_ch = m * (vd + kd) + kd

        if on_input is not None:
            on_input(f"blk.{i}.gdp_in.weight", x)
        proj = F.linear(x, w[f"blk.{i}.gdp_in.weight"])
        mix = proj[..., :conv_ch]
        z = proj[..., conv_ch : conv_ch + vd]
        b = proj[..., conv_ch + vd : conv_ch + vd + m * hv]
        a = proj[..., conv_ch + vd + m * hv :]

        conv_w = w[f"blk.{i}.gdp_conv.weight"]
        if conv_w.ndim == 2:
            conv_w = conv_w.unsqueeze(1)
        full = F.pad(mix.transpose(1, 2), (kern - 1, 0))
        y = F.silu(F.conv1d(full, conv_w, groups=conv_ch)).transpose(1, 2)

        v = y[..., : m * vd].view(bsz, seq_len, m, hv, dv)
        k = y[..., m * vd : m * (vd + kd)].view(bsz, seq_len, m, hk, dk)
        q = y[..., m * (vd + kd) :].view(bsz, seq_len, hk, dk)
        k = k * torch.rsqrt(k.pow(2).sum(-1, keepdim=True) + 1e-6)
        q = q * torch.rsqrt(q.pow(2).sum(-1, keepdim=True) + 1e-6) * (dk ** -0.5)
        rep = hv // hk
        k = k.repeat_interleave(rep, 3)
        q = q.repeat_interleave(rep, 2)

        decay = torch.exp(-torch.exp(w[f"blk.{i}.gdp_a_log"]) * F.softplus(a + w[f"blk.{i}.gdp_dt_bias"]))
        beta = torch.sigmoid(b).view(bsz, seq_len, m, hv)

        state = x.new_zeros(bsz, hv, dv, dk)
        out = x.new_empty(bsz, seq_len, hv, dv)
        decay_u = decay.unsqueeze(-1).unsqueeze(-1).unbind(1)
        beta_u = beta.unsqueeze(-1).unbind(1)
        k_u = k.unbind(1)
        v_u = v.unbind(1)
        q_u = q.unbind(1)
        for t in range(seq_len):
            state = state * decay_u[t]
            kt, vt, bt = k_u[t], v_u[t], beta_u[t]
            for s in range(m):
                ks = kt[:, s]
                pred = torch.matmul(state, ks.unsqueeze(-1)).squeeze(-1)
                delta = (vt[:, s] - pred) * bt[:, s]
                state = state + delta.unsqueeze(-1) * ks.unsqueeze(-2)
            out[:, t] = torch.matmul(state, q_u[t].unsqueeze(-1)).squeeze(-1)

        o = (out.reshape(bsz, seq_len, vd) * F.silu(z)).view(bsz, seq_len, hk, vd // hk)
        o = rms(o, 1.0, self.eps).reshape(bsz, seq_len, vd) * w[f"blk.{i}.gdp_norm.weight"]
        if on_input is not None:
            on_input(f"blk.{i}.gdp_out.weight", o)
        return F.linear(o, w[f"blk.{i}.gdp_out.weight"])

    def _layer(self, i: int, h, row: int | None, on_input):
        import torch.nn.functional as F

        w = self.w
        x = rms(h, w[f"blk.{i}.norm.weight"], self.eps)
        if row is not None:
            x = x * (1 + w[f"blk.{i}.loop_gamma"][row]) + w[f"blk.{i}.loop_beta"][row]
            if on_input is not None:
                on_input(f"blk.{i}.loop_down.weight", x)
            u = F.linear(x, w[f"blk.{i}.loop_down.weight"]) * w[f"blk.{i}.loop_adapter_gate"][row]
            if on_input is not None:
                on_input(f"blk.{i}.loop_up.weight", u)
            x = x + F.linear(u, w[f"blk.{i}.loop_up.weight"])
        kind = self.layer_types[i]
        if kind == "mlp":
            if on_input is not None:
                on_input(f"blk.{i}.ffn_up.weight", x)
            u = F.relu(F.linear(x, w[f"blk.{i}.ffn_up.weight"])).square()
            if on_input is not None:
                on_input(f"blk.{i}.ffn_down.weight", u)
            y = F.linear(u, w[f"blk.{i}.ffn_down.weight"])
        elif kind == "full_attention":
            y = self._attn(i, x, on_input)
        else:
            y = self._gdp(i, x, on_input)
        if row is not None:
            y = y * (1 + w[f"blk.{i}.loop_gate"][row])
        return h + y

    def forward(self, ids, loops: int, on_input=None, compute_logits: bool = True):
        import torch
        import torch.nn.functional as F

        if not 1 <= loops <= self.max_loops:
            raise ValueError(f"loops={loops} out of range 1..={self.max_loops}")
        w = self.w
        h = w["token_embd.weight"][ids]
        for i in range(self.ni):
            h = self._layer(i, h, None, on_input)
        h_in = state = h
        base_alpha = w["loop.base_alpha"]
        for k in range(loops):
            row = cond_index(loops, k)
            li = state + h_in
            h = li
            if k:
                h = rms(li, w["loop.entry_norm.weight"], self.eps)
                h = h * (1 + w["loop.entry_gamma"][row]) + w["loop.entry_beta"][row]
                h = h + w["loop.input_mix"][row] * h_in
            for i in range(self.ni, self.ni + self.nr):
                h = self._layer(i, h, row, on_input)
            if on_input is not None:
                on_input("loop.state_proj.weight", li)
            beta = torch.sigmoid(F.linear(li, w["loop.state_proj.weight"], w["loop.state_proj.bias"])) * base_alpha
            new = state + beta * (h - state)
            state = state + ((k == 0) + w["loop.exit_gate"][row]) * (new - state)
        out_row = loops - 1
        h = state
        for i in range(self.ni + self.nr, self.num_layers):
            h = self._layer(i, h, out_row, on_input)
        h = rms(h, w["output_norm.weight"], self.eps)
        if on_input is not None:
            on_input("output.weight", h)
        if not compute_logits:
            return None
        return F.linear(h, w["output.weight"]).float()


def collect_hessians(
    model: BatchedDory2,
    batches: list[tuple[int, list[list[int]]]],
    keys: list[str],
    dims: dict[str, int],
    device: str,
    hessian_gb: float,
) -> dict:
    import torch

    gpu_budget = int(hessian_gb * 1e9)
    if device.startswith("cuda"):
        free_bytes, _ = torch.cuda.mem_get_info(device)
        gpu_budget = min(gpu_budget, max(0, free_bytes - int(3.0e9)))
    else:
        gpu_budget = 0

    gpu_keys: set[str] = set()
    used = 0
    for key in sorted(keys, key=lambda k: (dims[k], k)):
        size = 4 * dims[key] * dims[key]
        if used + size <= gpu_budget:
            gpu_keys.add(key)
            used += size

    wanted = set(keys)
    gpu_h: dict[str, torch.Tensor] = {}
    cpu_h: dict[str, torch.Tensor] = {}
    counts: collections.Counter = collections.Counter()
    pad_id = int(model.c.get("pad_token_id", 0))
    active_mask = None

    def on_input(key: str, x):
        if key not in wanted:
            return
        flat = x[active_mask].float() if active_mask is not None else x.reshape(-1, x.shape[-1]).float()
        if key in gpu_keys:
            if key in gpu_h:
                gpu_h[key].addmm_(flat.T, flat)
            else:
                gpu_h[key] = flat.T @ flat
        else:
            xx = (flat.T @ flat).cpu()
            if key in cpu_h:
                cpu_h[key].add_(xx)
            else:
                cpu_h[key] = xx
        counts[key] += flat.shape[0]

    for loops, batch_docs in batches:
        ids, mask = pad_batch(batch_docs, pad_id, device)
        active_mask = mask
        model.forward(ids, loops, on_input=on_input, compute_logits=False)
        del ids, mask
    active_mask = None

    done = {}
    for key in keys:
        if counts[key] == 0:
            raise RuntimeError(f"{key}: no tokens collected")
        h = gpu_h.pop(key).cpu() if key in gpu_h else cpu_h.pop(key)
        done[key] = h / counts[key]
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    return done


def calibrate(args, cal) -> int:
    import torch

    torch.set_grad_enabled(False)
    started = time.time()
    table = cal.read_q4_table(args.base)
    tok = Dory2Tokenizer(args.hf_dir)
    docs = cal.calibration_docs(tok, args.text)
    model = BatchedDory2.from_hf(args.hf_dir, args.device, args.bf16)

    targets = [t for t in dory2_targets(model.c) if t in table]
    if not targets:
        raise SystemExit(f"{args.base}: no Q4_G32 layer matrices match {args.hf_dir}")
    groups: dict[str, list[str]] = collections.defaultdict(list)
    for target in targets:
        groups[dory2_hessian_key(target)].append(target)

    batches = plan_batches(docs, max_loops=model.max_loops)
    k_tokens: collections.Counter = collections.Counter()
    for loops, batch_docs in batches:
        k_tokens[loops] += sum(len(d) for d in batch_docs)
    k_summary = " ".join(f"K={k}:{k_tokens[k]}" for k in sorted(k_tokens))

    dims = dory2_hessian_dims(model.c)
    hessians = collect_hessians(model, batches, list(groups), dims, args.device, args.hessian_gb)
    print(
        f"{len(docs)} documents, {sum(map(len, docs))} tokens ({k_summary}), "
        f"{len(targets)} matrices ({time.time() - started:.0f} s)",
        flush=True,
    )

    target_set = set(targets)
    weights = {k: model.w.pop(k).cpu() for k in list(model.w) if k in target_set}
    model.w.clear()
    if args.device.startswith("cuda"):
        torch.cuda.empty_cache()

    return cal.apply_gptq(
        args.base,
        args.out,
        args.hf_dir,
        table,
        groups,
        lambda t: weights.pop(t).to(device=args.device, dtype=torch.float32),
        hessians,
        args.device,
        args.damp,
        started,
    )
