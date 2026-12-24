import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

SCRIPTS_DIR = Path(__file__).resolve().parent


def _load_script(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS_DIR / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


dory2 = _load_script("calibrate_dory2", "calibrate_dory2.py")
cal = _load_script("calibrate_q4", "calibrate-q4.py")

HAS_TORCH = importlib.util.find_spec("torch") is not None


def tiny_dory2_cfg(tie_word_embeddings: bool = False) -> dict:
    return {
        "model_type": "dory2",
        "vocab_size": 32,
        "hidden_size": 64,
        "tie_word_embeddings": tie_word_embeddings,
        "rms_norm_eps": 1e-5,
        "num_hidden_layers": 6,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "intermediate_size": 128,
        "linear_num_value_heads": 4,
        "linear_value_head_dim": 16,
        "linear_num_key_heads": 2,
        "linear_key_head_dim": 16,
        "linear_conv_kernel_dim": 4,
        "linear_num_householder": 3,
        "n_input_layers": 2,
        "n_recurrent_layers": 2,
        "n_output_layers": 2,
        "loop_conditioning_hidden_size": 16,
        "loop_conditioning_max_loops": 4,
        "loop_adapter_rank": 32,
        "pad_token_id": 0,
        "layer_types": [
            "linear_attention",
            "mlp",
            "linear_attention",
            "full_attention",
            "mlp",
            "linear_attention",
        ],
    }


def make_tiny_weights(cfg: dict, seed: int = 7) -> dict:
    import torch

    g = torch.Generator().manual_seed(seed)

    def randn(*shape, scale: float = 0.05):
        return torch.randn(*shape, generator=g, dtype=torch.float32) * scale

    h = cfg["hidden_size"]
    m = cfg["linear_num_householder"]
    hv, dv = cfg["linear_num_value_heads"], cfg["linear_value_head_dim"]
    hk, dk = cfg["linear_num_key_heads"], cfg["linear_key_head_dim"]
    vd, kd = hv * dv, hk * dk
    conv_ch = m * (vd + kd) + kd
    nh, nk, hd = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
    ni, nr = cfg["n_input_layers"], cfg["n_recurrent_layers"]
    max_loops = cfg["loop_conditioning_max_loops"]
    n_rec_rows = max_loops * (max_loops + 1) // 2
    rank = cfg["loop_adapter_rank"]

    w = {
        "token_embd.weight": randn(cfg["vocab_size"], h, scale=0.2),
        "output.weight": randn(cfg["vocab_size"], h, scale=0.2),
        "output_norm.weight": torch.ones(h),
        "loop.entry_norm.weight": torch.ones(h),
        "loop.base_alpha": torch.full((h,), 0.5),
        "loop.entry_gamma": randn(n_rec_rows, h),
        "loop.entry_beta": randn(n_rec_rows, h),
        "loop.input_mix": randn(n_rec_rows, h),
        "loop.exit_gate": randn(n_rec_rows, h),
        "loop.state_proj.weight": randn(h, h),
        "loop.state_proj.bias": randn(h),
    }
    for i, kind in enumerate(cfg["layer_types"]):
        w[f"blk.{i}.norm.weight"] = torch.ones(h)
        if i >= ni:
            rows = n_rec_rows if i < ni + nr else max_loops
            w[f"blk.{i}.loop_down.weight"] = randn(rank, h)
            w[f"blk.{i}.loop_up.weight"] = randn(h, rank)
            w[f"blk.{i}.loop_gamma"] = randn(rows, h)
            w[f"blk.{i}.loop_beta"] = randn(rows, h)
            w[f"blk.{i}.loop_gate"] = randn(rows, h)
            w[f"blk.{i}.loop_adapter_gate"] = randn(rows, rank)
        if kind == "linear_attention":
            w[f"blk.{i}.gdp_in.weight"] = randn(conv_ch + vd + m * hv + hv, h)
            w[f"blk.{i}.gdp_conv.weight"] = randn(conv_ch, 1, cfg["linear_conv_kernel_dim"])
            w[f"blk.{i}.gdp_a_log"] = randn(hv)
            w[f"blk.{i}.gdp_dt_bias"] = randn(hv)
            w[f"blk.{i}.gdp_norm.weight"] = torch.ones(vd)
            w[f"blk.{i}.gdp_out.weight"] = randn(h, vd)
        elif kind == "full_attention":
            w[f"blk.{i}.attn_q.weight"] = randn(nh * hd, h)
            w[f"blk.{i}.attn_k.weight"] = randn(nk * hd, h)
            w[f"blk.{i}.attn_v.weight"] = randn(nk * hd, h)
            w[f"blk.{i}.attn_output.weight"] = randn(h, nh * hd)
        else:
            w[f"blk.{i}.ffn_up.weight"] = randn(cfg["intermediate_size"], h)
            w[f"blk.{i}.ffn_down.weight"] = randn(h, cfg["intermediate_size"])
    return w


class Dory2CalibrationPlan(unittest.TestCase):
    def test_targets_cover_every_layer_kind_and_exclude_embeddings(self) -> None:
        cfg = tiny_dory2_cfg()
        targets = dory2.dory2_targets(cfg)
        self.assertNotIn("token_embd.weight", targets)
        self.assertIn("blk.0.gdp_in.weight", targets)
        self.assertIn("blk.0.gdp_out.weight", targets)
        self.assertNotIn("blk.0.loop_down.weight", targets)
        self.assertIn("blk.2.loop_down.weight", targets)
        self.assertIn("blk.2.loop_up.weight", targets)
        self.assertIn("blk.3.attn_q.weight", targets)
        self.assertIn("blk.3.attn_k.weight", targets)
        self.assertIn("blk.3.attn_v.weight", targets)
        self.assertIn("blk.3.attn_output.weight", targets)
        self.assertIn("blk.4.ffn_up.weight", targets)
        self.assertIn("blk.4.ffn_down.weight", targets)
        self.assertIn("loop.state_proj.weight", targets)
        self.assertIn("output.weight", targets)

        tied_targets = dory2.dory2_targets(tiny_dory2_cfg(tie_word_embeddings=True))
        self.assertNotIn("output.weight", tied_targets)

    def test_hessian_grouping_shares_only_qkv(self) -> None:
        cfg = tiny_dory2_cfg()
        targets = dory2.dory2_targets(cfg)
        dims = dory2.dory2_hessian_dims(cfg)
        groups: dict[str, list[str]] = {}
        for t in targets:
            key = dory2.dory2_hessian_key(t)
            groups.setdefault(key, []).append(t)
            self.assertIn(key, dims)
        self.assertEqual(
            groups["blk.3.attn_q.weight"],
            ["blk.3.attn_q.weight", "blk.3.attn_k.weight", "blk.3.attn_v.weight"],
        )
        self.assertEqual(groups["blk.1.ffn_up.weight"], ["blk.1.ffn_up.weight"])
        self.assertEqual(groups["blk.2.loop_down.weight"], ["blk.2.loop_down.weight"])
        self.assertEqual(groups["blk.2.gdp_in.weight"], ["blk.2.gdp_in.weight"])
        self.assertEqual(dims["blk.4.ffn_down.weight"], cfg["intermediate_size"])
        self.assertEqual(dims["blk.2.loop_up.weight"], cfg["loop_adapter_rank"])

    def test_plan_batches_hits_k2_majority_and_spreads_other_loops(self) -> None:
        docs = [[i % 30] * (200 + (i * 37) % 500) for i in range(60)]
        batches = dory2.plan_batches(docs, max_loops=4, batch_tokens=2048, max_batch=8)
        by_k = {1: 0, 2: 0, 3: 0, 4: 0}
        seen_docs = 0
        for loops, batch in batches:
            self.assertIn(loops, by_k)
            self.assertLessEqual(len(batch), 8)
            by_k[loops] += sum(len(d) for d in batch)
            seen_docs += len(batch)
        total = sum(by_k.values())
        self.assertEqual(seen_docs, len(docs))
        self.assertEqual(total, sum(len(d) for d in docs))
        self.assertGreater(by_k[2] / total, 0.45)
        self.assertLess(by_k[2] / total, 0.55)
        for k in (1, 3, 4):
            self.assertGreater(by_k[k] / total, 0.13)
            self.assertLess(by_k[k] / total, 0.21)

    def test_cond_index_matches_contract(self) -> None:
        seen = [dory2.cond_index(loops, k) for loops in range(1, 5) for k in range(loops)]
        self.assertEqual(seen, list(range(10)))

    def test_calibrate_q4_dispatches_dory2_from_config_json(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            hf = Path(d) / "hf"
            hf.mkdir()
            (hf / "config.json").write_text(json.dumps({"model_type": "dory2"}), encoding="utf-8")
            base = Path(d) / "base.aegon"
            base.write_bytes(b"")
            out = Path(d) / "out.aegon"
            text_dir = Path(d) / "txt"
            text_dir.mkdir()
            self.assertEqual(cal.read_model_type(hf), "dory2")
            fake_mod = mock.MagicMock()
            fake_mod.calibrate.return_value = 0
            with (
                mock.patch.object(cal, "load_dory2_module", return_value=fake_mod),
                mock.patch.object(
                    sys,
                    "argv",
                    ["calibrate-q4.py", str(hf), str(base), str(out), "--text", str(text_dir)],
                ),
            ):
                rc = cal.main()
            self.assertEqual(rc, 0)
            fake_mod.calibrate.assert_called_once()


@unittest.skipUnless(HAS_TORCH, "torch not installed")
class Dory2BatchedMath(unittest.TestCase):
    def test_padding_invariance_and_recurrent_hessian_summing(self) -> None:
        import torch

        torch.set_grad_enabled(False)
        cfg = tiny_dory2_cfg()
        model = dory2.BatchedDory2(cfg, make_tiny_weights(cfg), device="cpu", dtype=torch.float32)
        docs = [[1, 2, 3, 4, 5], [6, 7, 8, 9, 10, 11, 12, 13, 14]]
        ids_a, mask = dory2.pad_batch(docs, pad_id=0, device="cpu")
        ids_b, _ = dory2.pad_batch(docs, pad_id=29, device="cpu")
        for loops in (1, 2, 3, 4):
            out_a = model.forward(ids_a, loops)
            out_b = model.forward(ids_b, loops)
            for row, doc in enumerate(docs):
                single = model.forward(torch.tensor([doc], dtype=torch.long), loops)[0]
                self.assertTrue(torch.allclose(out_a[row, : len(doc)], single, atol=1e-5, rtol=1e-4))
                self.assertTrue(torch.allclose(out_b[row, : len(doc)], single, atol=1e-5, rtol=1e-4))

        dims = dory2.dory2_hessian_dims(cfg)
        keys = list(dims)
        h_a = dory2.collect_hessians(model, [(3, docs)], keys, dims, "cpu", 1.0)
        h_single_0 = dory2.collect_hessians(model, [(3, [docs[0]])], keys, dims, "cpu", 1.0)
        h_single_1 = dory2.collect_hessians(model, [(3, [docs[1]])], keys, dims, "cpu", 1.0)
        w0 = len(docs[0]) / (len(docs[0]) + len(docs[1]))
        w1 = len(docs[1]) / (len(docs[0]) + len(docs[1]))
        for key in keys:
            expected = w0 * h_single_0[key] + w1 * h_single_1[key]
            self.assertTrue(torch.allclose(h_a[key], expected, atol=1e-5, rtol=1e-4), key)

        calls: dict[str, int] = {}

        def count_calls(key: str, x) -> None:
            calls[key] = calls.get(key, 0) + int(mask.sum().item())

        model.forward(ids_a, loops=3, on_input=count_calls, compute_logits=False)
        n_valid = sum(len(d) for d in docs)
        self.assertEqual(calls["blk.0.gdp_in.weight"], n_valid)
        self.assertEqual(calls["blk.2.gdp_in.weight"], 3 * n_valid)
        self.assertEqual(calls["blk.3.attn_q.weight"], 3 * n_valid)
        self.assertEqual(calls["loop.state_proj.weight"], 3 * n_valid)
        self.assertEqual(calls["blk.4.ffn_up.weight"], n_valid)
        self.assertEqual(calls["output.weight"], n_valid)


if __name__ == "__main__":
    unittest.main()
