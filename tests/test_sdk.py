import json
import os
import tempfile
import unittest
from datetime import datetime

from _helpers import example  # noqa: F401
from llm_cost_watch.logs import load_records
from llm_cost_watch.sdk import UsageLogger, detect_provider, extract_usage_from_response, record_usage

OPENAI = {"id": "chatcmpl-1", "model": "gpt-4o-2024-08-06",
          "usage": {"prompt_tokens": 1200, "completion_tokens": 350, "total_tokens": 1550,
                    "prompt_tokens_details": {"cached_tokens": 800}}}
ANTHROPIC = {"id": "msg_1", "type": "message", "model": "claude-sonnet-4-20250514", "content": [],
             "usage": {"input_tokens": 2500, "cache_read_input_tokens": 1500,
                       "cache_creation_input_tokens": 0, "output_tokens": 900}}
GEMINI = {"modelVersion": "gemini-2.5-flash", "responseId": "gem-1",
          "usageMetadata": {"promptTokenCount": 4200, "candidatesTokenCount": 650,
                            "thoughtsTokenCount": 100, "cachedContentTokenCount": 2000}}
DEEPSEEK = {"id": "ds-1", "model": "deepseek-chat",
            "usage": {"prompt_tokens": 3000, "completion_tokens": 700, "prompt_cache_hit_tokens": 2048,
                      "prompt_cache_miss_tokens": 952}}


class ExtractUsageTests(unittest.TestCase):
    def test_openai(self):
        u = extract_usage_from_response(OPENAI)
        self.assertEqual(u["provider"], "openai")
        self.assertEqual((u["input_tokens"], u["cached_input_tokens"], u["output_tokens"]), (1200, 800, 350))
        self.assertEqual(u["request_id"], "chatcmpl-1")

    def test_anthropic(self):
        u = extract_usage_from_response(ANTHROPIC)
        self.assertEqual(u["provider"], "anthropic")
        self.assertEqual((u["input_tokens"], u["cached_input_tokens"], u["output_tokens"]), (4000, 1500, 900))

    def test_gemini(self):
        u = extract_usage_from_response(GEMINI)
        self.assertEqual(u["provider"], "gemini")
        self.assertEqual(u["model"], "gemini-2.5-flash")
        self.assertEqual((u["input_tokens"], u["cached_input_tokens"], u["output_tokens"]), (4200, 2000, 750))
        self.assertEqual(u["request_id"], "gem-1")

    def test_deepseek(self):
        u = extract_usage_from_response(DEEPSEEK)
        self.assertEqual(u["provider"], "deepseek")
        self.assertEqual((u["input_tokens"], u["cached_input_tokens"], u["output_tokens"]), (3000, 2048, 700))

    def test_json_string_bytes_and_wrappers(self):
        self.assertEqual(extract_usage_from_response(json.dumps(OPENAI))["input_tokens"], 1200)
        self.assertEqual(extract_usage_from_response(json.dumps(OPENAI).encode())["input_tokens"], 1200)
        self.assertEqual(extract_usage_from_response({"response": ANTHROPIC})["provider"], "anthropic")
        self.assertEqual(extract_usage_from_response("not json")["input_tokens"], 0)

    def test_sdk_object(self):
        class Usage:
            def model_dump(self):
                return {"prompt_tokens": 10, "completion_tokens": 5}

        class Resp:
            model = "gpt-4o"
            id = "x"
            usage = Usage()

        u = extract_usage_from_response(Resp())
        self.assertEqual((u["model"], u["input_tokens"], u["output_tokens"]), ("gpt-4o", 10, 5))

    def test_anthropic_stream_events(self):
        start = {"type": "message_start", "message": ANTHROPIC}
        self.assertEqual(extract_usage_from_response(start)["output_tokens"], 900)

    def test_overrides_and_detection(self):
        u = extract_usage_from_response(OPENAI, provider="azure", model="custom")
        self.assertEqual((u["provider"], u["model"]), ("openai", "custom"))
        self.assertEqual(detect_provider(GEMINI), "gemini")
        self.assertEqual(detect_provider({}), "unknown")


class UsageLoggerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.tmp.name, "logs", "usage.jsonl")

    def tearDown(self):
        self.tmp.cleanup()

    def read(self):
        with open(self.path, encoding="utf-8") as fh:
            return [json.loads(line) for line in fh if line.strip()]

    def test_log_creates_dirs_and_appends(self):
        lg = UsageLogger(self.path, project="proj")
        rec = lg.log(model="gpt-4o", input_tokens=1000, output_tokens=100)
        self.assertEqual(rec["project"], "proj")
        self.assertEqual(rec["provider"], "openai")
        self.assertAlmostEqual(rec["cost_usd"], (1000 * 2.5 + 100 * 10) / 1e6)
        lg.log(model="gpt-4o", input_tokens=1, output_tokens=1, timestamp=datetime(2026, 12, 1))
        rows = self.read()
        self.assertEqual(len(rows), 2)
        self.assertTrue(rows[0]["timestamp"].endswith("Z"))

    def test_log_response_roundtrip_with_loader(self):
        lg = UsageLogger(self.path, project="sdk")
        for resp in (OPENAI, ANTHROPIC, GEMINI, DEEPSEEK):
            lg.log_response(resp)
        rows = self.read()
        self.assertEqual([r["provider"] for r in rows], ["openai", "anthropic", "gemini", "deepseek"])
        recs, skipped = load_records([self.path])
        self.assertEqual(skipped, 0)
        anth = [r for r in recs if r.provider == "anthropic"][0]
        # _normalized marker prevents double counting Anthropic cache tokens on reload.
        self.assertEqual((anth.input_tokens, anth.cached_input_tokens), (4000, 1500))
        self.assertTrue(all(r.project == "sdk" for r in recs))

    def test_record_usage_helper_and_env(self):
        old = os.environ.get("LLM_COST_WATCH_LOG")
        os.environ["LLM_COST_WATCH_LOG"] = self.path
        try:
            record_usage(model="deepseek-chat", input_tokens=100, output_tokens=10, project="env")
        finally:
            if old is None:
                del os.environ["LLM_COST_WATCH_LOG"]
            else:
                os.environ["LLM_COST_WATCH_LOG"] = old
        self.assertEqual(self.read()[0]["project"], "env")

    def test_explicit_cost(self):
        rec = UsageLogger(self.path).log(model="gpt-4o", input_tokens=1, cost_usd=9.5, metadata={"k": "v"})
        self.assertEqual(rec["cost_usd"], 9.5)
        self.assertEqual(self.read()[0]["metadata"], {"k": "v"})


if __name__ == "__main__":
    unittest.main()
