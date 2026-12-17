import io
import os
import tempfile
import unittest

from _helpers import example
from llm_cost_watch.logs import (
    LogError,
    expand_paths,
    filter_records,
    load_records,
    normalize_record,
    parse_csv,
    parse_jsonl,
    parse_timestamp,
)
from llm_cost_watch.pricing import load_pricing

QUIET = io.StringIO()


class TimestampTests(unittest.TestCase):
    def test_z_and_offset_to_utc(self):
        self.assertEqual(parse_timestamp("2026-12-01T09:15:00Z").isoformat(), "2026-12-01T09:15:00")
        self.assertEqual(parse_timestamp("2026-12-01T17:15:00+08:00").isoformat(), "2026-12-01T09:15:00")

    def test_date_only_and_epoch(self):
        self.assertEqual(parse_timestamp("2026-12-01").date().isoformat(), "2026-12-01")
        self.assertEqual(parse_timestamp(1764580500).isoformat(), "2025-12-01T09:15:00")
        self.assertEqual(parse_timestamp(1764580500000).isoformat(), "2025-12-01T09:15:00")

    def test_invalid(self):
        self.assertIsNone(parse_timestamp("not a date"))
        self.assertIsNone(parse_timestamp(None))


class NormalizeTests(unittest.TestCase):
    def test_openai_prompt_completion(self):
        r = normalize_record({"model": "gpt-4o-mini", "prompt_tokens": 640, "completion_tokens": 120,
                              "prompt_tokens_details": {"cached_tokens": 64}})
        self.assertEqual((r.input_tokens, r.output_tokens, r.cached_input_tokens), (640, 120, 64))
        self.assertEqual(r.provider, "openai")
        self.assertEqual(r.cost_source, "computed")

    def test_anthropic_cache_added_to_input(self):
        r = normalize_record({"model": "claude-sonnet-4-20250514", "input_tokens": 2500,
                              "cache_read_input_tokens": 1500, "cache_creation_input_tokens": 100,
                              "output_tokens": 900})
        self.assertEqual((r.input_tokens, r.cached_input_tokens, r.output_tokens), (4100, 1500, 900))
        self.assertEqual(r.provider, "anthropic")
        expected = (2600 * 3.0 + 1500 * 0.30 + 900 * 15.0) / 1e6
        self.assertAlmostEqual(r.cost_usd, expected)

    def test_normalized_flag_skips_anthropic_adjustment(self):
        r = normalize_record({"model": "claude-sonnet-4", "input_tokens": 4000, "cached_input_tokens": 1500,
                              "cache_read_input_tokens": 1500, "output_tokens": 900, "_normalized": True})
        self.assertEqual(r.input_tokens, 4000)

    def test_gemini_usage_metadata(self):
        r = normalize_record({"modelVersion": "gemini-2.5-flash",
                              "usageMetadata": {"promptTokenCount": 4200, "candidatesTokenCount": 650,
                                                "cachedContentTokenCount": 2000}})
        self.assertEqual((r.model, r.provider), ("gemini-2.5-flash", "gemini"))
        self.assertEqual((r.input_tokens, r.output_tokens, r.cached_input_tokens), (4200, 650, 2000))

    def test_deepseek_cache_hit(self):
        r = normalize_record({"model": "deepseek-chat", "prompt_tokens": 3000, "completion_tokens": 700,
                              "prompt_cache_hit_tokens": 2048})
        self.assertEqual(r.provider, "deepseek")
        self.assertEqual(r.cached_input_tokens, 2048)
        self.assertAlmostEqual(r.cost_usd, (952 * 0.27 + 2048 * 0.07 + 700 * 1.10) / 1e6)

    def test_nested_usage_string_and_logged_cost(self):
        r = normalize_record({"model": "claude-3-5-haiku-20241022", "usage": {"input_tokens": 800, "output_tokens": 210}})
        self.assertEqual((r.input_tokens, r.output_tokens), (800, 210))
        r2 = normalize_record({"model": "gpt-4.1", "input_tokens": 1, "output_tokens": 1, "cost_usd": "0.5",
                               "project": "p", "metadata": "{\"a\": 1}"})
        self.assertEqual(r2.cost_usd, 0.5)
        self.assertEqual(r2.cost_source, "logged")
        self.assertEqual(r2.metadata, {"a": 1})

    def test_unknown_model_cost(self):
        r = normalize_record({"model": "mystery-llm", "input_tokens": 10, "output_tokens": 10})
        self.assertEqual(r.cost_source, "unknown")
        self.assertEqual(r.cost_usd, 0.0)
        self.assertEqual(r.project, "default")

    def test_custom_pricing_applies(self):
        table = load_pricing(example("custom_pricing.json"), use_env=False)
        r = normalize_record({"model": "my-local-llm", "input_tokens": 1_000_000, "output_tokens": 0}, table)
        self.assertAlmostEqual(r.cost_usd, 0.05)


class ParseTests(unittest.TestCase):
    def test_jsonl_example(self):
        recs, skipped = load_records([example("usage.jsonl")], warn_stream=QUIET)
        self.assertEqual(len(recs), 10)
        self.assertEqual(skipped, 0)
        self.assertEqual({r.provider for r in recs}, {"openai", "anthropic", "gemini", "deepseek"})

    def test_csv_example(self):
        recs, skipped = load_records([example("usage.csv")], warn_stream=QUIET)
        self.assertEqual(len(recs), 5)
        self.assertEqual(skipped, 0)
        self.assertEqual(recs[0].model, "gpt-4.1-mini")
        self.assertEqual(recs[-1].cost_source, "logged")

    def test_directory(self):
        recs, _ = load_records([example("")], warn_stream=QUIET)
        self.assertEqual(len(recs), 15)
        files = expand_paths([example("")])
        self.assertTrue(all(f.endswith((".jsonl", ".csv")) for f in files))

    def test_json_array(self):
        recs, skipped = parse_jsonl('[{"model": "gpt-4o", "input_tokens": 1}, {"model": "gpt-4o", "input_tokens": 2}]',
                                    warn_stream=QUIET)
        self.assertEqual(len(recs), 2)
        self.assertEqual(skipped, 0)

    def test_malformed_lines_skipped(self):
        warn = io.StringIO()
        text = '{"model": "gpt-4o", "input_tokens": 5}\n\nnot json\n[1,2]\n{"model": "gpt-4o"}\n'
        recs, skipped = parse_jsonl(text, warn_stream=warn)
        self.assertEqual(len(recs), 2)
        self.assertEqual(skipped, 2)
        self.assertIn("warning", warn.getvalue())

    def test_malformed_csv_rows_skipped(self):
        text = "model,input_tokens,output_tokens\ngpt-4o,1,2\ngpt-4o,1\ngpt-4o,1,2,3\n\n"
        recs, skipped = parse_csv(text, warn_stream=QUIET)
        self.assertEqual(len(recs), 1)
        self.assertEqual(skipped, 2)

    def test_stdin_detection(self):
        recs, _ = load_records(["-"], stdin=io.StringIO("model,input_tokens\ngpt-4o,10\n"), warn_stream=QUIET)
        self.assertEqual(recs[0].input_tokens, 10)
        recs, _ = load_records([], stdin=io.StringIO('{"model": "gpt-4o", "input_tokens": 7}\n'), warn_stream=QUIET)
        self.assertEqual(recs[0].input_tokens, 7)

    def test_missing_path(self):
        with self.assertRaises(LogError):
            load_records(["/nonexistent/path.jsonl"], warn_stream=QUIET)
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(LogError):
                expand_paths([d])


class FilterTests(unittest.TestCase):
    def setUp(self):
        self.recs, _ = load_records([example("")], warn_stream=QUIET)

    def test_since_until_inclusive(self):
        out = filter_records(self.recs, since="2026-12-02", until="2026-12-03")
        self.assertEqual(len(out), 4)
        self.assertEqual(len(filter_records(self.recs, since="2026-12-06")), 5)

    def test_invalid_date(self):
        with self.assertRaises(LogError):
            filter_records(self.recs, since="yesterday")

    def test_model_substring(self):
        self.assertEqual(len(filter_records(self.recs, model="CLAUDE")), 3)

    def test_project(self):
        out = filter_records(self.recs, project="chatbot")
        self.assertTrue(out)
        self.assertTrue(all(r.project == "chatbot" for r in out))

    def test_provider_alias(self):
        out = filter_records(self.recs, provider="google")
        self.assertEqual(len(out), 3)
        self.assertTrue(all(r.provider == "gemini" for r in out))

    def test_combined(self):
        out = filter_records(self.recs, provider="openai", project="research", since="2026-12-05", until="2026-12-05")
        self.assertEqual(len(out), 2)


if __name__ == "__main__":
    unittest.main()
