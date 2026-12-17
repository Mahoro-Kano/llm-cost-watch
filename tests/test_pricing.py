import io
import json
import os
import tempfile
import unittest

from _helpers import example
from llm_cost_watch.pricing import (
    PricingError,
    PricingTable,
    builtin_pricing,
    clean_model_name,
    compute_cost,
    infer_provider,
    load_pricing,
    normalize_provider,
)


class PricingTableTests(unittest.TestCase):
    def setUp(self):
        self.table = builtin_pricing()

    def test_builtin_has_major_providers(self):
        providers = {e["provider"] for _, e in self.table.list_models()}
        self.assertTrue({"openai", "anthropic", "gemini", "deepseek"} <= providers)
        for name in ("gpt-4o", "claude-sonnet-4", "gemini-2.5-flash", "deepseek-chat"):
            self.assertIn(name, self.table.models)

    def test_exact_lookup(self):
        name, entry = self.table.lookup("gpt-4o")
        self.assertEqual(name, "gpt-4o")
        self.assertAlmostEqual(entry["input_per_1m"], 2.50)

    def test_snapshot_prefix_matching(self):
        self.assertEqual(self.table.lookup("gpt-4o-2024-08-06")[0], "gpt-4o")
        self.assertEqual(self.table.lookup("claude-sonnet-4-20250514")[0], "claude-sonnet-4")
        self.assertEqual(self.table.lookup("gpt-4o-mini-2024-07-18")[0], "gpt-4o-mini")
        self.assertEqual(self.table.lookup("claude-3-5-haiku-latest")[0], "claude-3-5-haiku")

    def test_prefix_requires_separator(self):
        # "gpt-4" must not swallow "gpt-4.1" ... but '.' is a separator; use a letter suffix.
        self.assertIsNone(self.table.lookup("gpt-4omegamodel"))
        self.assertIsNone(self.table.lookup("totally-unknown-model"))
        self.assertIsNone(self.table.lookup(None))

    def test_longest_prefix_wins(self):
        self.assertEqual(self.table.lookup("gpt-4.1-mini-2025-04-14")[0], "gpt-4.1-mini")
        self.assertEqual(self.table.lookup("gpt-4-turbo-2024-04-09")[0], "gpt-4-turbo")

    def test_provider_prefixes_and_gemini_paths(self):
        self.assertEqual(clean_model_name("models/gemini-2.5-flash:generateContent"), "gemini-2.5-flash")
        self.assertEqual(clean_model_name("openai/gpt-4o"), "gpt-4o")
        self.assertEqual(self.table.lookup("models/gemini-2.5-pro")[0], "gemini-2.5-pro")

    def test_infer_provider(self):
        self.assertEqual(infer_provider("gpt-4o"), "openai")
        self.assertEqual(infer_provider("o4-mini"), "openai")
        self.assertEqual(infer_provider("claude-3-opus"), "anthropic")
        self.assertEqual(infer_provider("models/gemini-1.5-pro"), "gemini")
        self.assertEqual(infer_provider("deepseek-reasoner"), "deepseek")
        self.assertEqual(infer_provider("something"), "unknown")
        self.assertEqual(normalize_provider("Google"), "gemini")
        self.assertEqual(normalize_provider("claude"), "anthropic")

    def test_provider_of(self):
        self.assertEqual(self.table.provider_of("gemini-2.5-flash-preview-05-20"), "gemini")
        self.assertEqual(self.table.provider_of("claude-x"), "anthropic")

    def test_list_filters(self):
        ds = self.table.list_models(provider="deepseek")
        self.assertTrue(ds)
        self.assertTrue(all(e["provider"] == "deepseek" for _, e in ds))
        found = self.table.list_models(search="MINI")
        self.assertTrue(found)
        self.assertTrue(all("mini" in n for n, _ in found))
        self.assertEqual(self.table.list_models(provider="google"), self.table.list_models(provider="gemini"))


class CustomPricingTests(unittest.TestCase):
    def test_example_override(self):
        table = load_pricing(example("custom_pricing.json"), use_env=False)
        self.assertAlmostEqual(table.lookup("gpt-4o")[1]["input_per_1m"], 2.0)
        self.assertIn("my-local-llm", table.models)
        self.assertEqual(table.lookup("my-local-llm")[1]["provider"], "local")
        ds = table.lookup("deepseek-chat")[1]
        self.assertAlmostEqual(ds["output_per_1m"], 0.9)
        self.assertAlmostEqual(ds["input_per_1m"], 0.27)  # partial override keeps other fields
        self.assertIn(example("custom_pricing.json"), table.sources)

    def test_flat_format_and_aliases(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "p.json")
            with open(path, "w") as fh:
                json.dump({"acme-1": {"input": 1.0, "output": 2.0, "cached": 0.5, "provider": "acme"}}, fh)
            table = load_pricing(path, use_env=False)
            entry = table.lookup("acme-1")[1]
            self.assertEqual((entry["input_per_1m"], entry["output_per_1m"], entry["cached_input_per_1m"]), (1.0, 2.0, 0.5))

    def test_env_var(self):
        old = os.environ.get("LLM_COST_WATCH_PRICING")
        os.environ["LLM_COST_WATCH_PRICING"] = example("custom_pricing.json")
        try:
            self.assertIn("my-local-llm", load_pricing().models)
            self.assertNotIn("my-local-llm", load_pricing(use_env=False).models)
        finally:
            if old is None:
                del os.environ["LLM_COST_WATCH_PRICING"]
            else:
                os.environ["LLM_COST_WATCH_PRICING"] = old

    def test_invalid_files(self):
        with tempfile.TemporaryDirectory() as d:
            bad = os.path.join(d, "bad.json")
            with open(bad, "w") as fh:
                fh.write("{not json")
            with self.assertRaises(PricingError):
                load_pricing(bad, use_env=False)
            with self.assertRaises(PricingError):
                load_pricing(os.path.join(d, "missing.json"), use_env=False)
            with open(bad, "w") as fh:
                json.dump({"models": {"x": {"input_per_1m": "abc"}}}, fh)
            with self.assertRaises(PricingError):
                load_pricing(bad, use_env=False)
            with open(bad, "w") as fh:
                json.dump([1, 2], fh)
            with self.assertRaises(PricingError):
                load_pricing(bad, use_env=False)


class ComputeCostTests(unittest.TestCase):
    def test_basic(self):
        # gpt-4o: 1M input * 2.5 + 1M output * 10
        self.assertAlmostEqual(compute_cost("gpt-4o", 1_000_000, 1_000_000), 12.5)

    def test_cached_input(self):
        # 1200 input of which 800 cached, 350 output on gpt-4o
        expected = (400 * 2.50 + 800 * 1.25 + 350 * 10.0) / 1e6
        self.assertAlmostEqual(compute_cost("gpt-4o-2024-08-06", 1200, 350, 800), expected)

    def test_cached_falls_back_to_input_price(self):
        # gpt-4 has no cached price
        self.assertAlmostEqual(compute_cost("gpt-4", 1000, 0, 500), compute_cost("gpt-4", 1000, 0, 0))

    def test_cached_clamped_to_input(self):
        self.assertAlmostEqual(compute_cost("gpt-4o", 100, 0, 500), 100 * 1.25 / 1e6)

    def test_unknown_model_returns_none(self):
        self.assertIsNone(compute_cost("nope-model", 10, 10))

    def test_custom_table(self):
        table = PricingTable({"m": {"input_per_1m": 100, "output_per_1m": 200}})
        self.assertAlmostEqual(compute_cost("m", 1000, 1000, pricing=table), 0.3)


if __name__ == "__main__":
    unittest.main()
