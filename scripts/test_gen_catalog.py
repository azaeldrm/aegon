#!/usr/bin/env python3

from __future__ import annotations

import contextlib
import copy
import io
import json
import tempfile
import unittest
from pathlib import Path

import gen_catalog as gen
import repo_policy as policy

REAL = gen.reader_for(gen.ROOT)
CATALOG = json.loads(REAL(gen.CATALOG) or "")
OUTPUTS = (gen.SDK_KOTLIN, gen.EXPO_TS, gen.FLUTTER_DART, gen.BENCH_KOTLIN)


def find(data, model_id):
    return next(m for m in data["models"] if m["id"] == model_id)


class CatalogTest(unittest.TestCase):
    def setUp(self):
        self.data = copy.deepcopy(CATALOG)

    def problems(self, overlay=None):
        files = {gen.CATALOG: json.dumps(self.data), **(overlay or {})}
        return gen.catalog_problems(lambda path: files[path] if path in files else REAL(path))

    def assertProblem(self, expected, overlay=None):
        found = self.problems(overlay)
        self.assertTrue(any(expected in p for p in found), f"no {expected!r} in {found}")


class RealCatalog(CatalogTest):
    def test_repository_is_current(self):
        self.assertEqual(gen.catalog_problems(REAL), [])

    def test_output_is_deterministic(self):
        models = gen.parse_catalog(json.dumps(self.data))
        self.assertEqual(gen.render_all(models), gen.render_all(copy.deepcopy(models)))

    def test_unpublished_models_stay_out_of_the_bench_app(self):
        sample = copy.deepcopy(self.data)
        sample["models"][0]["published"] = False
        rendered = gen.render_all(gen.parse_catalog(json.dumps(sample)))
        held_file = sample["models"][0]["fileName"]
        self.assertNotIn(held_file, rendered[gen.BENCH_KOTLIN])
        self.assertIn(held_file, rendered[gen.SDK_KOTLIN])
        self.assertIn(held_file, rendered[gen.EXPO_TS])
        for model in self.data["models"]:
            if not model["published"]:
                self.assertNotIn(model["fileName"], REAL(gen.BENCH_KOTLIN))
                self.assertIn(model["fileName"], REAL(gen.SDK_KOTLIN))
                self.assertIn(model["fileName"], REAL(gen.EXPO_TS))

    def test_no_output_mentions_the_retired_hybrid_backend(self):
        for path in (gen.CATALOG, *OUTPUTS):
            self.assertNotIn("hybrid", (REAL(path) or "").lower())

    def test_fitq_dory2_and_four_tier_entries_present(self):
        self.assertEqual(len(self.data["models"]), 19)
        qwen35_4b_xs = find(self.data, "qwen3.5-4b-xs")
        self.assertEqual(qwen35_4b_xs["quant"], "fitq")
        self.assertEqual(qwen35_4b_xs["tier"], "XS")
        self.assertEqual(qwen35_4b_xs["repo"], "AegonInfer/Qwen3.5-4B-XS-aegon")
        self.assertEqual(qwen35_4b_xs["fileName"], "Qwen3.5-4B-XS.aegon")
        self.assertEqual(qwen35_4b_xs["formerFileNames"], ["Qwen3.5-4B-S.aegon"])
        self.assertTrue(qwen35_4b_xs["hasVision"])
        self.assertFalse(qwen35_4b_xs["isMoE"])
        self.assertFalse(qwen35_4b_xs["vulkanOnly"])
        self.assertFalse(qwen35_4b_xs["supportsLoops"])
        gemma_e2b_xs = find(self.data, "gemma-4-e2b-xs")
        self.assertEqual(gemma_e2b_xs["quant"], "fitq")
        self.assertEqual(gemma_e2b_xs["tier"], "XS")
        self.assertEqual(gemma_e2b_xs["repo"], "AegonInfer/Gemma-4-E2B-XS-aegon")
        self.assertEqual(gemma_e2b_xs["fileName"], "Gemma-4-E2B-XS.aegon")
        self.assertEqual(gemma_e2b_xs["formerFileNames"], ["Gemma-4-E2B-S.aegon"])
        self.assertTrue(gemma_e2b_xs["hasVision"])
        self.assertFalse(gemma_e2b_xs["isMoE"])
        dory2_xs = find(self.data, "nemotron-dory2.0-4b-xs")
        self.assertEqual(dory2_xs["quant"], "fitq")
        self.assertEqual(dory2_xs["tier"], "XS")
        self.assertEqual(dory2_xs["repo"], "AegonInfer/Nemotron-Dory2.0-4B-XS-aegon")
        self.assertEqual(dory2_xs["fileName"], "Nemotron-Dory2.0-4B-XS.aegon")
        self.assertEqual(dory2_xs["formerFileNames"], ["Nemotron-Dory2.0-4B-S.aegon"])
        self.assertEqual(dory2_xs["archId"], 5)
        self.assertTrue(dory2_xs["supportsLoops"])
        self.assertFalse(dory2_xs["hasVision"])
        gemma_e4b_s = find(self.data, "gemma-4-e4b-s")
        self.assertEqual(gemma_e4b_s["quant"], "fitq")
        self.assertEqual(gemma_e4b_s["tier"], "S")
        self.assertEqual(gemma_e4b_s["repo"], "AegonInfer/Gemma-4-E4B-S-aegon")
        self.assertEqual(gemma_e4b_s["fileName"], "Gemma-4-E4B-S.aegon")
        self.assertEqual(gemma_e4b_s["formerFileNames"], ["Gemma-4-E4B-M.aegon"])
        self.assertEqual(gemma_e4b_s["minRamGb"], 8)
        self.assertTrue(gemma_e4b_s["hasVision"])
        self.assertFalse(gemma_e4b_s["isMoE"])
        for suffix, tier, ram in (("s", "S", 8), ("m", "M", 12), ("l", "L", 16)):
            mc = find(self.data, f"minicpm5-15b-a2.5b-{suffix}")
            self.assertEqual(mc["quant"], "fitq")
            self.assertEqual(mc["tier"], tier)
            self.assertEqual(mc["minRamGb"], ram)
            self.assertEqual(mc["archId"], 4)
            self.assertTrue(mc["isMoE"])
            self.assertFalse(mc["vulkanOnly"])
        granite_m = find(self.data, "granite-4.2-8b-m")
        self.assertEqual(granite_m["quant"], "fitq")
        self.assertEqual(granite_m["tier"], "M")
        self.assertEqual(granite_m["repo"], "AegonInfer/Granite-4.2-8B-M-aegon")
        self.assertEqual(granite_m["fileName"], "Granite-4.2-8B-M.aegon")
        self.assertFalse(granite_m["vulkanOnly"])
        self.assertFalse(granite_m["isMoE"])
        qwen4_m = find(self.data, "qwen4-35b-a3b-m")
        self.assertEqual(qwen4_m["quant"], "fitq")
        self.assertEqual(qwen4_m["tier"], "M")
        self.assertEqual(qwen4_m["repo"], "AegonInfer/Qwen4-35B-A3B-M-aegon")
        self.assertEqual(qwen4_m["fileName"], "Qwen4-35B-A3B-M.aegon")
        self.assertTrue(qwen4_m["isMoE"])
        self.assertFalse(qwen4_m["vulkanOnly"])
        qwen4 = find(self.data, "qwen4-35b-a3b")
        self.assertEqual(qwen4["quant"], "fitq")
        self.assertEqual(qwen4["tier"], "L")
        self.assertEqual(qwen4["repo"], "AegonInfer/Qwen4-35B-A3B-L-aegon")
        self.assertEqual(qwen4["fileName"], "Qwen4-35B-A3B-L.aegon")
        self.assertEqual(qwen4["archId"], 3)
        self.assertTrue(qwen4["isMoE"])
        self.assertFalse(qwen4["supportsLoops"])
        dory2 = find(self.data, "nemotron-dory2.0-4b")
        self.assertEqual(dory2["quant"], "q4")
        self.assertEqual(dory2["tier"], "M")
        self.assertEqual(dory2["repo"], "AegonInfer/Nemotron-Dory2.0-4B-M-aegon")
        self.assertEqual(dory2["fileName"], "Nemotron-Dory2.0-4B-M.aegon")
        self.assertEqual(dory2["archId"], 5)
        self.assertTrue(dory2["supportsLoops"])
        self.assertFalse(dory2["isMoE"])
        self.assertIn("quant: 'q4' | 'fitq';", REAL(gen.EXPO_TS) or "")
        self.assertIn("tier: 'XS' | 'S' | 'M' | 'L';", REAL(gen.EXPO_TS) or "")

    def test_bench_catalog_all_lists_all_published_models(self):
        bench = REAL(gen.BENCH_KOTLIN) or ""
        self.assertIn("val ALL: List<CatalogModel> = listOf(", bench)
        all_block = bench.split("val ALL: List<CatalogModel> = listOf(", 1)[1].split(")", 1)[0]
        listed = [line.strip().rstrip(",") for line in all_block.splitlines() if line.strip()]
        expected = [gen.constant_name(m["id"]) for m in self.data["models"] if m["published"]]
        self.assertEqual(listed, expected)


class Schema(CatalogTest):
    def test_bad_values(self):
        cases = (
            ("sha256", "A" * 64, "64 lowercase hex"),
            ("sha256", "a" * 63, "64 lowercase hex"),
            ("sha256", "a" * 64 + "\n", "sha256: must be a non-empty string"),
            ("sizeBytes", 0, "positive integer"),
            ("sizeBytes", -1, "positive integer"),
            ("sizeBytes", 1.5, "positive integer"),
            ("sizeBytes", True, "positive integer"),
            ("sizeBytes", "1", "positive integer"),
            ("sizeBytes", 2**53, "positive integer"),
            ("minRamGb", 2**31, "positive integer"),
            ("defaultMaxCtx", 0, "positive integer"),
            ("archId", 6, "archId: must be one of"),
            ("archId", 5, "supportsLoops: must be true exactly"),
            ("supportsLoops", True, "supportsLoops: must be true exactly"),
            ("tier", "XL", "tier: must be one of"),
            ("quant", "q5", "quant: must be one of"),
            ("family", "llama", "family: must be one of"),
            ("published", 1, "must be true or false"),
            ("hasVision", "yes", "must be true or false"),
            ("id", "LFM3 1.7B", "lowercase words"),
            ("name", "", "non-empty string"),
            ("name", " LFM3", "start or end with a space"),
            ("repo", "LFM3-1.7B-XS-aegon", "<org>/<name>"),
            ("repo", "AegonInfer/LFM3-1.7B-aegon", "-<tier>-aegon"),
            ("repo", "AegonInfer/LFM3-1.7B-M-aegon", "-<tier>-aegon"),
            ("repo", "AegonInfer/LFM3-1.7B-it-XS-aegon", "must not contain -it-, -q4-, or -fitq-"),
            ("repo", "AegonInfer/LFM3-1.7B-q4-XS-aegon", "must not contain -it-, -q4-, or -fitq-"),
            ("fileName", "../x-XS.aegon", "plain name"),
            ("fileName", "LFM3-1.7B-q4.aegon", "-<tier>.aegon"),
            ("fileName", "LFM3-1.7B-fitq.aegon", "-<tier>.aegon"),
            ("fileName", "LFM3-1.7B-M.aegon", "-<tier>.aegon"),
            ("fileName", "LFM3-1.7B-it-XS.aegon", "must not contain -it-, -q4-, or -fitq-"),
            ("fileName", "LFM3-1.7B-fitq-XS.aegon", "must not contain -it-, -q4-, or -fitq-"),
            ("drafter", None, "must be an object"),
            ("formerFileNames", [], "non-empty list"),
            ("formerFileNames", ["../bad.aegon"], "plain .aegon file name"),
            ("formerFileNames", ["LFM3-1.7B-XS.aegon"], "must differ from fileName"),
            ("formerFileNames", ["Granite-4.2-3B-S.aegon"], "collides with active fileName"),
            ("formerFileNames", ["LFM3-1.7B-S.aegon", "LFM3-1.7B-S.aegon"], "repeated formerFileName"),
        )
        for field, value, expected in cases:
            with self.subTest(field=field, value=value):
                self.data = copy.deepcopy(CATALOG)
                find(self.data, "lfm3-1.7b")[field] = value
                self.assertProblem(expected)

    def test_bad_urls(self):
        good = find(self.data, "lfm3-1.7b")["url"]
        cases = (
            (good.replace("https:", "http:"), "must use https"),
            (good.replace("https://", "https://user:secret@"), "credentials"),
            (good.replace("huggingface.co", "huggingface.co:443"), "must not name a port"),
            (good.replace("huggingface.co", "huggingface.co:"), "must not name a port"),
            (good.replace("huggingface.co", "huggingface.co:x"), "not a valid URL"),
            (good.replace("huggingface.co", "example.com"), "must be https://huggingface.co/"),
            (good.replace("LFM3-1.7B-XS-aegon", "MiniCPM5-2B-XS-aegon"), "must be https://huggingface.co/"),
            (good + "?download=1", "must be https://huggingface.co/"),
        )
        for url, expected in cases:
            with self.subTest(url):
                find(self.data, "lfm3-1.7b")["url"] = url
                self.assertProblem(expected)

    def test_missing_and_unknown_fields(self):
        find(self.data, "lfm3-1.7b").pop("sha256")
        self.assertProblem("missing sha256")
        self.data = copy.deepcopy(CATALOG)
        find(self.data, "lfm3-1.7b")["sha"] = "x"
        self.assertProblem("unknown sha")

    def test_drafter_files(self):
        cases = (
            (lambda d: d.update(kind="eagle"), "kind: must be one of"),
            (lambda d: d.update(dirName="../drafter"), "plain folder name"),
            (lambda d: d["files"].pop(), "config and the weights"),
            (lambda d: d["files"].reverse(), "must be config.json"),
            (lambda d: d["files"][1].update(sha256="0"), "64 lowercase hex"),
            (lambda d: d["files"][1].update(url=d["files"][0]["url"]), "must be https://huggingface.co/"),
        )
        for change, expected in cases:
            with self.subTest(expected):
                self.data = copy.deepcopy(CATALOG)
                change(find(self.data, "qwen3.5-2b")["drafter"])
                self.assertProblem(expected)

    def test_repeats(self):
        self.data["models"].append(copy.deepcopy(self.data["models"][0]))
        self.assertProblem("repeated id lfm3-1.7b")
        self.data = copy.deepcopy(CATALOG)
        find(self.data, "minicpm5-2b")["sha256"] = find(self.data, "lfm3-1.7b")["sha256"]
        self.assertProblem("repeated sha256")
        text = json.dumps(CATALOG).replace('"id": "lfm3-1.7b"', '"id": "x", "id": "lfm3-1.7b"')
        self.assertProblem("repeated key id", {gen.CATALOG: text})

    def test_broken_files(self):
        self.assertProblem("not valid JSON", {gen.CATALOG: "{"})
        self.assertProblem("models.json: missing", {gen.CATALOG: None})
        self.assertProblem("non-empty list", {gen.CATALOG: '{"models": []}'})

    def test_something_must_be_recommendable(self):
        for model in self.data["models"]:
            model["published"] = False
        self.assertProblem("nothing to recommend")


class PublishScript(CatalogTest):
    def test_catalog_must_match_the_publish_registry(self):
        cases = (
            ("lfm3-1.7b", "name", "LFM3"),
            ("lfm3-1.7b", "archId", 2),
            ("lfm3-1.7b", "hasVision", True),
            ("lfm3-1.7b", "vulkanOnly", True),
            ("lfm3-1.7b", "isMoE", True),
            ("granite-4.2-8b", "vulkanOnly", False),
            ("granite-4.2-8b", "isMoE", True),
            ("qwen4-35b-a3b", "isMoE", False),
            ("nemotron-dory2.0-4b", "name", "Dory2"),
        )
        for model_id, field, value in cases:
            with self.subTest(model=model_id, field=field):
                self.data = copy.deepcopy(CATALOG)
                find(self.data, model_id)[field] = value
                self.assertProblem(f"{model_id} {field} is")

    def test_drafter_must_match(self):
        find(self.data, "gemma-4-e2b").pop("drafter")
        self.assertProblem("gemma-4-e2b drafter is None")

    def test_model_sets_must_match(self):
        self.data["models"].pop()
        self.assertProblem("missing qwen4-35b-a3b")
        self.data = copy.deepcopy(CATALOG)
        find(self.data, "lfm3-1.7b")["id"] = "lfm3-2b"
        self.assertProblem("lfm3-2b is not in scripts/publish-hf.py")

    def test_renamed_published_file(self):
        specs = REAL(gen.PUBLISH_SPECS)
        old = 'files={"q4": "LFM3-1.7B-XS.aegon"}'
        self.assertIn(old, specs)
        self.assertProblem(
            "lfm3-1.7b files is", {gen.PUBLISH_SPECS: specs.replace(old, 'files={"q4": "LFM3-XS.aegon"}')}
        )

    def test_arch_ids_overlay_ignores_cached_modules(self):
        import publish_hf

        self.assertIn(5, publish_hf.ARCH_IDS)
        validate = REAL(gen.PUBLISH_VALIDATE)
        old = '5: "Dory2",'
        self.assertIn(old, validate)
        self.assertProblem("ARCH_IDS differs", {gen.PUBLISH_VALIDATE: validate.replace(old, "")})


class GeneratedFiles(CatalogTest):
    def test_tampered_output(self):
        for path in OUTPUTS:
            with self.subTest(path):
                text = REAL(path)
                self.assertProblem(f"{path}: out of date", {path: text + "\n"})
                self.assertProblem(f"{path}: out of date", {path: text.replace("979953792", "979953793", 1)})
                self.assertProblem(f"{path}: missing", {path: None})

    def test_changed_source(self):
        find(self.data, "lfm3-1.7b")["sizeBytes"] += 1
        self.assertEqual(len(self.problems()), len(OUTPUTS))

    def test_strings_are_escaped(self):
        self.assertEqual(gen.kotlin_literal('a$b"c'), '"a\\$b\\"c"')
        self.assertEqual(gen.typescript_literal("it's \"x\""), "'it\\'s \"x\"'")
        self.assertEqual(gen.dart_literal('a$b\'c\\d"e'), "'a\\$b\\'c\\\\d\"e'")

    def test_dart_catalog_keeps_unpublished_models(self):
        model = self.data["models"][0]
        for published, literal in ((True, "true"), (False, "false")):
            model["published"] = published
            rendered = gen.render_all(gen.parse_catalog(json.dumps(self.data)))[gen.FLUTTER_DART]
            entry = rendered.split(f"id: '{model['id']}'", 1)[1].split("AegonModelSpec(", 1)[0]
            self.assertIn(model["fileName"], entry)
            self.assertIn(f"published: {literal},", entry)

    def test_long_dart_values_wrap_like_dart_format(self):
        fits, wraps = "a" * 70, "a" * 71
        self.assertEqual(gen.dart_fields({"url": fits}, ("url",), 2), [f"  url: '{fits}',"])
        self.assertEqual(gen.dart_fields({"url": wraps}, ("url",), 2), ["  url:", f"      '{wraps}',"])

    def test_repo_policy_catches_a_hand_edit(self):
        for path in (gen.EXPO_TS, gen.FLUTTER_DART):
            with self.subTest(path):
                text = REAL(path).replace("tier: 'S'", "tier: 'M'", 1)
                found = policy.CHECKS["catalog"](policy.Repo(policy.ROOT, {path: text.encode()}))
                self.assertEqual(found, [f"{path}: out of date. Run ./scripts/gen_catalog.py"])

    def test_uniform_tier_naming_accepts_all_tiers_and_rejects_legacy_suffixes(self):
        for tier, model_id in (
            ("XS", "lfm3-1.7b"),
            ("S", "granite-4.2-3b"),
            ("M", "qwen4-35b-a3b-m"),
            ("L", "qwen4-35b-a3b"),
        ):
            model = find(self.data, model_id)
            self.assertTrue(model["repo"].endswith(f"-{tier}-aegon"))
            self.assertTrue(model["fileName"].endswith(f"-{tier}.aegon"))
        self.assertEqual(self.problems(), [])
        qwen4 = find(self.data, "qwen4-35b-a3b")
        qwen4["fileName"] = "Qwen4-35B-A3B-fitq.aegon"
        qwen4["url"] = f"https://huggingface.co/{qwen4['repo']}/resolve/main/{qwen4['fileName']}"
        self.assertProblem("-<tier>.aegon")


class CommandLine(CatalogTest):
    def run_main(self, *args):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return gen.main(list(args))

    def test_check_reports_and_generate_repairs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for path in (gen.CATALOG, *gen.PUBLISH_FILES, *OUTPUTS):
                (root / path).parent.mkdir(parents=True, exist_ok=True)
                (root / path).write_text(REAL(path), encoding="utf-8")
            self.assertEqual(self.run_main("--check", "--root", tmp), 0)
            target = root / gen.BENCH_KOTLIN
            target.write_text("stale", encoding="utf-8")
            self.assertEqual(self.run_main("--check", "--root", tmp), 1)
            self.assertEqual(target.read_text(encoding="utf-8"), "stale")
            self.assertEqual(self.run_main("--root", tmp), 0)
            self.assertEqual(target.read_text(encoding="utf-8"), REAL(gen.BENCH_KOTLIN))
            target.write_bytes(target.read_bytes().replace(b"\n", b"\r\n"))
            self.assertEqual(self.run_main("--check", "--root", tmp), 1)

    def test_invalid_catalog_writes_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for path in gen.PUBLISH_FILES:
                (root / path).parent.mkdir(parents=True, exist_ok=True)
                (root / path).write_text(REAL(path), encoding="utf-8")
            (root / gen.CATALOG).write_text("{}", encoding="utf-8")
            self.assertEqual(self.run_main("--root", tmp), 1)
            self.assertEqual({p.name for p in root.iterdir()}, {"scripts", gen.CATALOG})


if __name__ == "__main__":
    unittest.main()
