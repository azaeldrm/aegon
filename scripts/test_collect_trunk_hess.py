import contextlib
import importlib.util
import io
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

SCRIPTS_DIR = Path(__file__).resolve().parent

spec = importlib.util.spec_from_file_location("collect_trunk_hess", SCRIPTS_DIR / "collect_trunk_hess.py")
col = importlib.util.module_from_spec(spec)
sys.modules["collect_trunk_hess"] = col
spec.loader.exec_module(col)

HAS_TORCH_TRANSFORMERS = (
    importlib.util.find_spec("torch") is not None and importlib.util.find_spec("transformers") is not None
)


class FakeLinear:
    def __init__(self, in_features: int, out_features: int, weight: object | None = None):
        self.in_features = in_features
        self.out_features = out_features
        self.weight = object() if weight is None else weight


class FakeModel:
    def __init__(self, modules: dict[str, object], in_emb: object, out_emb: object | None):
        self._modules = modules
        self._in_emb = in_emb
        self._out_emb = out_emb

    def named_modules(self):
        return self._modules.items()

    def get_input_embeddings(self):
        return self._in_emb

    def get_output_embeddings(self):
        return self._out_emb


class FakeTokenizer:
    def __init__(self, chat_template: str | None = "tpl", supports_thinking: bool = True, supports_tools: bool = True):
        self.chat_template = chat_template
        self._supports_thinking = supports_thinking
        self._supports_tools = supports_tools

    def __call__(self, text: str, add_special_tokens: bool = False):
        ids = [(ord(ch) % 29) + 1 for ch in text]
        return SimpleNamespace(input_ids=ids)

    def apply_chat_template(self, messages, tokenize: bool = False, **kwargs):
        if tokenize:
            raise AssertionError("tokenize=False expected")
        if "enable_thinking" in kwargs and not self._supports_thinking:
            raise TypeError("unexpected enable_thinking")
        if "tools" in kwargs and not self._supports_tools:
            raise ValueError("tools unsupported")
        tag = "TOOLS:" if "tools" in kwargs else "CHAT:"
        return tag + "|".join(f"{m['role']}:{m.get('content', '')}" for m in messages)


def parse_meta(text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in text.splitlines():
        if not line.strip():
            continue
        k, v = line.split("=", 1)
        out[k] = v
    return out


class CollectTrunkHessUnit(unittest.TestCase):
    def test_detect_arch_classifies_all_families(self) -> None:
        self.assertEqual(col.detect_arch({"model_type": "llama"}), "gqa_dense")
        self.assertEqual(col.detect_arch({"model_type": "granite"}), "gqa_dense")
        self.assertEqual(col.detect_arch({"model_type": "minicpm"}), "gqa_dense")
        self.assertEqual(col.detect_arch({"model_type": "lfm3"}), "gqa_dense")
        self.assertEqual(col.detect_arch({"model_type": "qwen3_5"}), "qwen35")
        self.assertEqual(col.detect_arch({"model_type": "qwen3_5_text"}), "qwen35")
        self.assertEqual(col.detect_arch({"model_type": "gemma4"}), "gemma4")
        self.assertEqual(col.detect_arch({"model_type": "gemma4_text"}), "gemma4")
        with self.assertRaises(ValueError):
            col.detect_arch({"model_type": "dory2"})

    def test_layer_key_mapping_per_arch(self) -> None:
        self.assertEqual(col.layer_key_for_module("model.layers.0.self_attn.q_proj", "gqa_dense"), (0, "attn_in"))
        self.assertEqual(col.layer_key_for_module("model.layers.1.self_attn.q_gate_proj", "gqa_dense"), (1, "attn_in"))
        self.assertEqual(col.layer_key_for_module("model.layers.0.self_attn.o_proj", "gqa_dense"), (0, "attn_o_in"))
        self.assertEqual(col.layer_key_for_module("model.layers.0.self_attn.out_proj", "gqa_dense"), (0, "attn_o_in"))
        self.assertEqual(col.layer_key_for_module("model.layers.0.conv.in_proj", "gqa_dense"), (0, "attn_in"))
        self.assertEqual(col.layer_key_for_module("model.layers.0.conv.out_proj", "gqa_dense"), (0, "attn_o_in"))
        self.assertEqual(col.layer_key_for_module("model.layers.0.feed_forward.w1", "gqa_dense"), (0, "mlp_in"))
        self.assertEqual(col.layer_key_for_module("model.layers.0.feed_forward.w2", "gqa_dense"), (0, "mlp_down_in"))
        self.assertEqual(col.layer_key_for_module("model.layers.0.mlp.gate_proj", "gqa_dense"), (0, "mlp_in"))
        self.assertEqual(col.layer_key_for_module("model.layers.0.mlp.down_proj", "gqa_dense"), (0, "mlp_down_in"))
        self.assertEqual(
            col.layer_key_for_module("model.layers.2.mlp.shared_experts.gate_proj", "gqa_dense"),
            (2, "shared_in"),
        )
        self.assertEqual(
            col.layer_key_for_module("model.layers.2.mlp.shared_experts.down_proj", "gqa_dense"),
            (2, "shared_down_in"),
        )
        self.assertIsNone(col.layer_key_for_module("model.layers.0.self_attn.k_proj", "gqa_dense"))
        self.assertIsNone(col.layer_key_for_module("model.layers.0.mlp.up_proj", "gqa_dense"))

        self.assertEqual(
            col.layer_key_for_module("model.language_model.layers.0.linear_attn.in_proj_qkv", "qwen35"),
            (0, "attn_in"),
        )
        self.assertEqual(
            col.layer_key_for_module("model.language_model.layers.0.linear_attn.out_proj", "qwen35"),
            (0, "attn_o_in"),
        )
        self.assertEqual(
            col.layer_key_for_module("model.layers.3.self_attn.q_proj", "qwen35"),
            (3, "attn_in"),
        )
        self.assertEqual(
            col.layer_key_for_module("model.layers.3.self_attn.o_proj", "qwen35"),
            (3, "attn_o_in"),
        )
        self.assertEqual(col.layer_key_for_module("model.layers.3.mlp.gate_proj", "qwen35"), (3, "mlp_in"))
        self.assertEqual(col.layer_key_for_module("model.layers.3.mlp.down_proj", "qwen35"), (3, "mlp_down_in"))
        self.assertIsNone(col.layer_key_for_module("model.layers.0.linear_attn.in_proj_z", "qwen35"))
        self.assertIsNone(col.layer_key_for_module("model.layers.0.linear_attn.in_proj_a", "qwen35"))
        self.assertIsNone(col.layer_key_for_module("model.visual.blocks.0.layers.0.self_attn.q_proj", "qwen35"))

        self.assertEqual(
            col.layer_key_for_module("model.language_model.layers.1.self_attn.q_proj", "gemma4"),
            (1, "attn_in"),
        )
        self.assertEqual(
            col.layer_key_for_module("model.language_model.layers.1.self_attn.o_proj", "gemma4"),
            (1, "attn_o_in"),
        )
        self.assertEqual(
            col.layer_key_for_module("model.language_model.layers.1.per_layer_input_gate", "gemma4", True),
            (1, "ple_gate_in"),
        )
        self.assertEqual(
            col.layer_key_for_module("model.language_model.layers.1.per_layer_projection", "gemma4", True),
            (1, "ple_proj_in"),
        )
        self.assertIsNone(
            col.layer_key_for_module("model.language_model.layers.1.per_layer_input_gate", "gemma4", False)
        )
        self.assertIsNone(
            col.layer_key_for_module("model.vision_tower.encoder.layers.0.self_attn.q_proj", "gemma4")
        )
        self.assertIsNone(col.layer_key_for_module("model.language_model.per_layer_model_projection", "gemma4"))

    def test_triu_f64_roundtrip_symmetrizes_and_checks_bytes(self) -> None:
        mat = [
            [1.0, 2.0, 3.0, 4.0],
            [2.5, 5.0, 6.0, 7.0],
            [3.0, 6.5, 8.0, 9.0],
            [4.5, 7.0, 9.5, 10.0],
        ]
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "layer00.attn_in.triu.f64"
            nbytes = col.write_triu_f64(p, mat)
            self.assertEqual(nbytes, col.expected_triu_bytes(4))
            self.assertEqual(p.stat().st_size, 10 * 8)

            raw = struct.unpack("<10d", p.read_bytes())
            self.assertEqual(raw, (1.0, 2.25, 3.0, 4.25, 5.0, 6.25, 7.0, 8.0, 9.25, 10.0))

            loaded = col.read_triu_f64_rows(p, 4)
            for i in range(4):
                for j in range(4):
                    self.assertAlmostEqual(loaded[i][j], 0.5 * (mat[i][j] + mat[j][i]), places=12)

            with self.assertRaises(ValueError):
                col.read_triu_f64_rows(p, 5)

    def test_meta_txt_content_per_arch(self) -> None:
        emb = SimpleNamespace(weight=object())
        head = FakeLinear(32, 64)
        dense_mods = {
            "model.layers.0.self_attn.q_proj": FakeLinear(32, 32),
            "model.layers.0.self_attn.o_proj": FakeLinear(48, 32),
            "model.layers.0.mlp.gate_proj": FakeLinear(32, 96),
            "model.layers.0.mlp.down_proj": FakeLinear(96, 32),
            "model.layers.1.self_attn.q_proj": FakeLinear(32, 32),
            "model.layers.1.self_attn.o_proj": FakeLinear(48, 32),
            "model.layers.1.mlp.shared_experts.gate_proj": FakeLinear(32, 16),
            "model.layers.1.mlp.shared_experts.down_proj": FakeLinear(16, 32),
            "lm_head": head,
        }
        gqa_cfg = {"model_type": "minicpm", "num_hidden_layers": 2, "hidden_size": 32, "tie_word_embeddings": False}
        arch, targets = col.build_hook_plan(FakeModel(dense_mods, emb, head), gqa_cfg)
        self.assertEqual(arch, "gqa_dense")
        self.assertIn("lm_head_in.triu.f64", [t.filename for t in targets])
        meta = parse_meta(col.build_meta_text(arch, gqa_cfg, targets, "MiniCPM5-Test", 512, 4))
        self.assertNotIn("arch", meta)
        self.assertEqual(
            meta,
            {
                "version": "1",
                "format": "triu_f64_le",
                "model": "MiniCPM5-Test",
                "tokens": "512",
                "docs": "4",
                "layers": "2",
                "first_moe_layer": "1",
                "hidden": "32",
                "attn_o_cols": "48",
                "dense_inter": "96",
                "shared_inter": "16",
            },
        )

        q_cfg = {
            "model_type": "qwen3_5",
            "tie_word_embeddings": True,
            "text_config": {
                "model_type": "qwen3_5_text",
                "num_hidden_layers": 2,
                "hidden_size": 32,
                "full_attention_interval": 2,
                "tie_word_embeddings": True,
            },
        }
        q_mods = {
            "model.layers.0.linear_attn.in_proj_qkv": FakeLinear(32, 96),
            "model.layers.0.linear_attn.out_proj": FakeLinear(64, 32),
            "model.layers.0.mlp.gate_proj": FakeLinear(32, 80),
            "model.layers.0.mlp.down_proj": FakeLinear(80, 32),
            "model.layers.1.self_attn.q_proj": FakeLinear(32, 64),
            "model.layers.1.self_attn.o_proj": FakeLinear(32, 32),
            "model.layers.1.mlp.gate_proj": FakeLinear(32, 80),
            "model.layers.1.mlp.down_proj": FakeLinear(80, 32),
            "lm_head": FakeLinear(32, 64, weight=emb.weight),
        }
        q_arch, q_targets = col.build_hook_plan(FakeModel(q_mods, emb, q_mods["lm_head"]), q_cfg)
        self.assertEqual(q_arch, "qwen35")
        self.assertNotIn("lm_head_in.triu.f64", [t.filename for t in q_targets])
        q_meta = parse_meta(col.build_meta_text(q_arch, q_cfg, q_targets, "Qwen3.5-Tiny", 200, 3))
        self.assertEqual(q_meta["arch"], "qwen35")
        self.assertEqual(q_meta["layers"], "2")
        self.assertEqual(q_meta["hidden"], "32")
        self.assertEqual(q_meta["full_attention_interval"], "2")
        self.assertEqual(q_meta["linear_o_cols"], "64")

        g_cfg = {
            "model_type": "gemma4",
            "tie_word_embeddings": True,
            "text_config": {"model_type": "gemma4_text", "num_hidden_layers": 1, "hidden_size": 32},
        }
        g_mods = {
            "model.language_model.layers.0.self_attn.q_proj": FakeLinear(32, 32),
            "model.language_model.layers.0.self_attn.o_proj": FakeLinear(32, 32),
            "model.language_model.layers.0.mlp.gate_proj": FakeLinear(32, 64),
            "model.language_model.layers.0.mlp.down_proj": FakeLinear(64, 32),
            "model.language_model.layers.0.per_layer_input_gate": FakeLinear(32, 16),
            "model.language_model.layers.0.per_layer_projection": FakeLinear(16, 32),
        }
        g_arch, g_targets = col.build_hook_plan(FakeModel(g_mods, emb, None), g_cfg, include_ple=True)
        g_meta = parse_meta(col.build_meta_text(g_arch, g_cfg, g_targets, "Gemma4-Tiny", 150, 2))
        self.assertEqual(g_meta["arch"], "gemma4")
        self.assertEqual(g_meta["ple_hess"], "1")
        _, g_no_ple = col.build_hook_plan(FakeModel(g_mods, emb, None), g_cfg, include_ple=False)
        g_meta_no_ple = parse_meta(col.build_meta_text(g_arch, g_cfg, g_no_ple, "Gemma4-Tiny", 150, 2))
        self.assertEqual(g_meta_no_ple["ple_hess"], "0")

        lfm_cfg = {
            "model_type": "lfm3",
            "num_hidden_layers": 2,
            "hidden_size": 32,
            "num_attention_heads": 3,
            "head_dim": 16,
            "tie_word_embeddings": True,
        }
        lfm_mods = {
            "model.layers.0.conv.in_proj": FakeLinear(32, 96),
            "model.layers.0.conv.out_proj": FakeLinear(32, 32),
            "model.layers.0.feed_forward.w1": FakeLinear(32, 64),
            "model.layers.0.feed_forward.w2": FakeLinear(64, 32),
            "model.layers.1.self_attn.q_proj": FakeLinear(32, 48),
            "model.layers.1.self_attn.o_proj": FakeLinear(48, 32),
            "model.layers.1.feed_forward.w1": FakeLinear(32, 64),
            "model.layers.1.feed_forward.w2": FakeLinear(64, 32),
        }
        lfm_arch, lfm_targets = col.build_hook_plan(FakeModel(lfm_mods, emb, None), lfm_cfg)
        self.assertEqual(lfm_arch, "gqa_dense")
        self.assertEqual(
            [(t.filename, t.cols) for t in lfm_targets],
            [
                ("layer00.attn_in.triu.f64", 32),
                ("layer00.attn_o_in.triu.f64", 32),
                ("layer00.mlp_in.triu.f64", 32),
                ("layer00.mlp_down_in.triu.f64", 64),
                ("layer01.attn_in.triu.f64", 32),
                ("layer01.attn_o_in.triu.f64", 48),
                ("layer01.mlp_in.triu.f64", 32),
                ("layer01.mlp_down_in.triu.f64", 64),
            ],
        )
        lfm_meta = parse_meta(col.build_meta_text(lfm_arch, lfm_cfg, lfm_targets, "LFM3-Tiny", 256, 3))
        self.assertNotIn("arch", lfm_meta)
        self.assertEqual(lfm_meta["attn_o_cols"], "48")
        self.assertEqual(lfm_meta["dense_inter"], "64")
        self.assertEqual(lfm_meta["first_moe_layer"], "2")

    def test_split_passes_respects_budget(self) -> None:
        self.assertEqual(
            col.split_passes({"a": 4, "b": 4, "c": 3, "d": 20, "e": 1}, 8),
            [["a", "b"], ["c"], ["d"], ["e"]],
        )

    def test_calibration_docs_mix_and_chat_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            text_dir = root / "text"
            chat_dir = root / "chat"
            text_dir.mkdir()
            chat_dir.mkdir()
            (text_dir / "a_plain.txt").write_text("Plain prose about ocean currents.", encoding="utf-8")
            (text_dir / "b_dialog.txt").write_text("User: What is 2+2?\nAssistant: 4.", encoding="utf-8")
            (chat_dir / "kept.txt").write_text(
                "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\nHello there.<|im_end|>",
                encoding="utf-8",
            )
            (chat_dir / "dropped.txt").write_text(
                "<|im_start|>user\nSkip<|im_end|>\n<|im_start|>assistant\nNo<|im_end|>",
                encoding="utf-8",
            )
            (chat_dir / "manifest.json").write_text(
                json.dumps(
                    {
                        "conversations": [
                            {"file": "kept.txt", "kept": True},
                            {"file": "dropped.txt", "kept": False},
                        ]
                    }
                ),
                encoding="utf-8",
            )

            msgs = col.parse_chatml_txt((chat_dir / "kept.txt").read_text(encoding="utf-8"))
            self.assertEqual(msgs, [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello there."}])

            tok = FakeTokenizer(supports_thinking=False, supports_tools=False)
            docs, stats = col.calibration_docs(tok, text_dir, chat_dir=chat_dir, max_doc_tokens=64)
            self.assertEqual(stats["raw_docs"], 2)
            self.assertEqual(stats["raw_chat_docs"], 1)
            self.assertEqual(stats["calib_chat_docs"], 1)
            self.assertEqual(stats["tool_chat_docs"], 20)
            self.assertEqual(stats["total_docs"], 24)
            self.assertEqual(len(docs), 24)

            capped, cap_stats = col.calibration_docs(tok, text_dir, chat_dir=chat_dir, max_docs=5)
            self.assertEqual(len(capped), 5)
            self.assertEqual(cap_stats["total_docs"], 5)
            self.assertEqual(
                cap_stats["raw_docs"]
                + cap_stats["raw_chat_docs"]
                + cap_stats["calib_chat_docs"]
                + cap_stats["tool_chat_docs"],
                5,
            )

            no_tools, nt_stats = col.calibration_docs(tok, text_dir, include_tool_chats=False)
            self.assertEqual(nt_stats["tool_chat_docs"], 0)
            self.assertEqual(len(no_tools), 3)

    def test_help_does_not_depend_on_module_docstring(self) -> None:
        buf = io.StringIO()
        with (
            mock.patch.object(col, "__doc__", None),
            mock.patch.object(sys, "argv", ["collect_trunk_hess.py", "--help"]),
            contextlib.redirect_stdout(buf),
            self.assertRaises(SystemExit) as ctx,
        ):
            col.main()
        self.assertEqual(ctx.exception.code, 0)
        self.assertIn("Collect float64 trunk Hessians", buf.getvalue())


@unittest.skipUnless(HAS_TORCH_TRANSFORMERS, "torch/transformers not installed")
class CollectTrunkHessEndToEnd(unittest.TestCase):
    def _tiny_docs(self) -> list[list[int]]:
        return [[1, 5, 9, 13, 17, 21], [2, 6, 10, 14, 18], [3, 7, 11, 15, 19, 23, 27]]

    def test_e2e_llama_untied_exact_hessian_and_multipass_parity(self) -> None:
        import torch
        from transformers import AutoModelForCausalLM, LlamaConfig

        torch.manual_seed(11)
        cfg = LlamaConfig(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            tie_word_embeddings=False,
        )
        model = AutoModelForCausalLM.from_config(cfg).eval()
        cfg_dict = cfg.to_dict()
        docs = self._tiny_docs()

        captured: dict[str, list[torch.Tensor]] = {"attn_in": [], "lm_head_in": []}
        h1 = model.model.layers[0].self_attn.q_proj.register_forward_pre_hook(
            lambda _m, inp: captured["attn_in"].append(inp[0].reshape(-1, 32).double().clone())
        )
        h2 = model.lm_head.register_forward_pre_hook(
            lambda _m, inp: captured["lm_head_in"].append(inp[0].reshape(-1, 32).double().clone())
        )
        with torch.no_grad():
            for ids in docs:
                model(input_ids=torch.tensor([ids], dtype=torch.long), use_cache=False)
        h1.remove()
        h2.remove()

        with tempfile.TemporaryDirectory() as d:
            out1 = Path(d) / "single_pass"
            out2 = Path(d) / "multi_pass"
            res1 = col.collect_hessians_to_dir(
                model, cfg_dict, docs, out1, device="cpu", hessian_gb=1.0, model_name="Llama-Tiny", verbose=False
            )
            res2 = col.collect_hessians_to_dir(
                model, cfg_dict, docs, out2, device="cpu", hessian_gb=1e-7, model_name="Llama-Tiny", verbose=False
            )
            self.assertEqual(res1["arch"], "gqa_dense")
            self.assertEqual(res1["files"], 9)
            self.assertGreater(res2["num_passes"], 1)

            expected_files = {
                "layer00.attn_in.triu.f64": 32,
                "layer00.attn_o_in.triu.f64": 32,
                "layer00.mlp_in.triu.f64": 32,
                "layer00.mlp_down_in.triu.f64": 64,
                "layer01.attn_in.triu.f64": 32,
                "layer01.attn_o_in.triu.f64": 32,
                "layer01.mlp_in.triu.f64": 32,
                "layer01.mlp_down_in.triu.f64": 64,
                "lm_head_in.triu.f64": 32,
            }
            for fname, cols in expected_files.items():
                self.assertEqual((out1 / fname).stat().st_size, col.expected_triu_bytes(cols))
                self.assertEqual((out1 / fname).read_bytes(), (out2 / fname).read_bytes())

            for key, fname in (("attn_in", "layer00.attn_in.triu.f64"), ("lm_head_in", "lm_head_in.triu.f64")):
                x = torch.cat(captured[key], dim=0)
                ref = (x.T @ x) / float(x.shape[0])
                got = torch.tensor(col.read_triu_f64_rows(out1 / fname, 32), dtype=torch.float64)
                self.assertTrue(torch.allclose(got, ref, atol=1e-11, rtol=1e-11), key)

            meta = parse_meta((out1 / "meta.txt").read_text(encoding="utf-8"))
            self.assertNotIn("arch", meta)
            self.assertEqual(meta["layers"], "2")
            self.assertEqual(meta["first_moe_layer"], "2")
            self.assertEqual(meta["hidden"], "32")
            self.assertEqual(meta["attn_o_cols"], "32")
            self.assertEqual(meta["dense_inter"], "64")
            self.assertEqual(meta["shared_inter"], "0")
            self.assertEqual(meta["tokens"], str(sum(len(x) for x in docs)))

    def test_e2e_granite_tied_omits_lm_head(self) -> None:
        import torch
        from transformers import AutoModelForCausalLM, GraniteConfig

        torch.manual_seed(12)
        cfg = GraniteConfig(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=48,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            tie_word_embeddings=True,
        )
        model = AutoModelForCausalLM.from_config(cfg).eval()
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "granite_hess"
            res = col.collect_hessians_to_dir(
                model, cfg.to_dict(), self._tiny_docs(), out, device="cpu", model_name="Granite-Tiny", verbose=False
            )
            self.assertEqual(res["arch"], "gqa_dense")
            self.assertEqual(res["files"], 8)
            self.assertFalse((out / "lm_head_in.triu.f64").exists())
            meta = parse_meta((out / "meta.txt").read_text(encoding="utf-8"))
            self.assertEqual(meta["dense_inter"], "48")

    def test_e2e_qwen35_hybrid_tied_and_untied(self) -> None:
        import torch
        from transformers import AutoModelForCausalLM, Qwen3_5Config, Qwen3_5ForConditionalGeneration, Qwen3_5TextConfig

        for tied in (True, False):
            torch.manual_seed(13 + int(tied))
            tcfg = Qwen3_5TextConfig(
                vocab_size=64,
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=4,
                num_attention_heads=2,
                num_key_value_heads=1,
                head_dim=16,
                full_attention_interval=4,
                layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
                linear_conv_kernel_dim=4,
                linear_key_head_dim=16,
                linear_value_head_dim=16,
                linear_num_key_heads=2,
                linear_num_value_heads=2,
                tie_word_embeddings=tied,
            )
            vlm_cfg = Qwen3_5Config(
                text_config=tcfg.to_dict(),
                vision_config={
                    "depth": 1,
                    "hidden_size": 32,
                    "intermediate_size": 64,
                    "num_heads": 2,
                    "out_hidden_size": 32,
                    "patch_size": 16,
                    "temporal_patch_size": 2,
                    "spatial_merge_size": 2,
                    "in_channels": 3,
                },
                tie_word_embeddings=tied,
            )
            if tied:
                model = AutoModelForCausalLM.from_config(vlm_cfg).eval()
            else:
                model = Qwen3_5ForConditionalGeneration(vlm_cfg).eval()
                model.model.visual = None

            with tempfile.TemporaryDirectory() as d:
                out = Path(d) / "qwen35_hess"
                res = col.collect_hessians_to_dir(
                    model, vlm_cfg.to_dict(), self._tiny_docs(), out, device="cpu", model_name="Qwen3.5-Tiny", verbose=False
                )
                self.assertEqual(res["arch"], "qwen35")
                self.assertEqual(res["files"], 16 if tied else 17)
                for layer in range(4):
                    self.assertEqual((out / f"layer{layer:02d}.attn_in.triu.f64").stat().st_size, col.expected_triu_bytes(32))
                    self.assertEqual((out / f"layer{layer:02d}.attn_o_in.triu.f64").stat().st_size, col.expected_triu_bytes(32))
                    self.assertEqual((out / f"layer{layer:02d}.mlp_in.triu.f64").stat().st_size, col.expected_triu_bytes(32))
                    self.assertEqual((out / f"layer{layer:02d}.mlp_down_in.triu.f64").stat().st_size, col.expected_triu_bytes(64))
                self.assertEqual((out / "lm_head_in.triu.f64").exists(), not tied)
                meta = parse_meta((out / "meta.txt").read_text(encoding="utf-8"))
                self.assertEqual(meta["arch"], "qwen35")
                self.assertEqual(meta["layers"], "4")
                self.assertEqual(meta["hidden"], "32")
                self.assertEqual(meta["full_attention_interval"], "4")
                self.assertEqual(meta["linear_o_cols"], "32")

    def test_e2e_gemma4_with_and_without_ple(self) -> None:
        import torch
        from transformers import AutoModelForCausalLM, Gemma4Config, Gemma4TextConfig

        torch.manual_seed(14)
        tcfg = Gemma4TextConfig(
            vocab_size=64,
            vocab_size_per_layer_input=64,
            hidden_size=32,
            intermediate_size=64,
            hidden_size_per_layer_input=16,
            num_hidden_layers=4,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=16,
            global_head_dim=32,
            layer_types=["sliding_attention", "full_attention", "sliding_attention", "full_attention"],
            num_kv_shared_layers=2,
            use_double_wide_mlp=True,
            tie_word_embeddings=True,
        )
        vlm_cfg = Gemma4Config(
            text_config=tcfg.to_dict(),
            vision_config={
                "num_hidden_layers": 1,
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_attention_heads": 2,
                "num_key_value_heads": 2,
                "head_dim": 16,
                "global_head_dim": 16,
                "patch_size": 16,
                "pooling_kernel_size": 3,
                "position_embedding_size": 64,
            },
            audio_config={
                "num_hidden_layers": 1,
                "hidden_size": 32,
                "num_attention_heads": 2,
                "output_proj_dims": 32,
            },
        )
        model = AutoModelForCausalLM.from_config(vlm_cfg).eval()
        for part in ("vision_tower", "audio_tower", "embed_vision", "embed_audio"):
            if hasattr(model.model, part):
                setattr(model.model, part, None)

        with tempfile.TemporaryDirectory() as d:
            out_ple = Path(d) / "gemma4_ple"
            res_ple = col.collect_hessians_to_dir(
                model,
                vlm_cfg.to_dict(),
                self._tiny_docs(),
                out_ple,
                device="cpu",
                model_name="Gemma4-Tiny",
                include_ple=True,
                verbose=False,
            )
            self.assertEqual(res_ple["arch"], "gemma4")
            self.assertEqual(res_ple["files"], 24)
            self.assertFalse((out_ple / "lm_head_in.triu.f64").exists())
            expected_o_cols = [32, 64, 32, 64]
            expected_down_cols = [64, 64, 128, 128]
            for layer in range(4):
                self.assertEqual((out_ple / f"layer{layer:02d}.attn_in.triu.f64").stat().st_size, col.expected_triu_bytes(32))
                self.assertEqual(
                    (out_ple / f"layer{layer:02d}.attn_o_in.triu.f64").stat().st_size,
                    col.expected_triu_bytes(expected_o_cols[layer]),
                )
                self.assertEqual((out_ple / f"layer{layer:02d}.mlp_in.triu.f64").stat().st_size, col.expected_triu_bytes(32))
                self.assertEqual(
                    (out_ple / f"layer{layer:02d}.mlp_down_in.triu.f64").stat().st_size,
                    col.expected_triu_bytes(expected_down_cols[layer]),
                )
                self.assertEqual((out_ple / f"layer{layer:02d}.ple_gate_in.triu.f64").stat().st_size, col.expected_triu_bytes(32))
                self.assertEqual((out_ple / f"layer{layer:02d}.ple_proj_in.triu.f64").stat().st_size, col.expected_triu_bytes(16))
            meta_ple = parse_meta((out_ple / "meta.txt").read_text(encoding="utf-8"))
            self.assertEqual(meta_ple["arch"], "gemma4")
            self.assertEqual(meta_ple["ple_hess"], "1")

            out_no_ple = Path(d) / "gemma4_no_ple"
            res_no_ple = col.collect_hessians_to_dir(
                model,
                vlm_cfg.to_dict(),
                self._tiny_docs(),
                out_no_ple,
                device="cpu",
                model_name="Gemma4-Tiny",
                include_ple=False,
                verbose=False,
            )
            self.assertEqual(res_no_ple["files"], 16)
            self.assertFalse((out_no_ple / "layer00.ple_gate_in.triu.f64").exists())
            meta_no_ple = parse_meta((out_no_ple / "meta.txt").read_text(encoding="utf-8"))
            self.assertEqual(meta_no_ple["ple_hess"], "0")


if __name__ == "__main__":
    unittest.main()
