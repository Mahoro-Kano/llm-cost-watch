import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout

from _helpers import example
from llm_cost_watch.cli import main
from llm_cost_watch.estimate import estimate_tokens


def run(argv):
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        try:
            code = main(argv)
        except SystemExit as exc:
            code = exc.code
    return code, out.getvalue(), err.getvalue()


class EstimateTokensTests(unittest.TestCase):
    def test_empty(self):
        self.assertEqual(estimate_tokens(""), 0)

    def test_english_reasonable(self):
        text = "The quick brown fox jumps over the lazy dog."
        n = estimate_tokens(text)
        self.assertTrue(6 <= n <= 16, n)

    def test_cjk_about_one_per_char(self):
        text = "请用中文和英文分别给出一句话总结"
        n = estimate_tokens(text)
        self.assertTrue(len(text) * 0.6 <= n <= len(text) * 1.6, n)

    def test_monotonic(self):
        self.assertGreater(estimate_tokens("hello world " * 20), estimate_tokens("hello world"))
        self.assertGreaterEqual(estimate_tokens("a"), 1)


class EstimateCliTests(unittest.TestCase):
    def test_text(self):
        code, out, _ = run(["estimate", "--text", "Hello, world!", "--model", "gpt-4o", "--json"])
        self.assertEqual(code, 0)
        data = json.loads(out)
        self.assertGreater(data["total_estimated_tokens"], 0)
        self.assertEqual(data["estimates"][0]["model"], "gpt-4o")
        self.assertGreater(data["estimates"][0]["total_cost_usd"], 0)

    def test_file_multiple_models_output_tokens(self):
        code, out, _ = run(["estimate", example("sample_prompt.txt"), "--model", "gpt-4o",
                            "--model", "claude-sonnet-4", "--output-tokens", "200"])
        self.assertEqual(code, 0)
        self.assertIn("Estimated input tokens", out)
        self.assertIn("claude-sonnet-4", out)
        code, out, _ = run(["estimate", example("sample_prompt.txt"), "--output-tokens", "200", "--json"])
        data = json.loads(out)
        self.assertEqual(data["estimates"][0]["output_tokens"], 200)
        self.assertGreater(data["estimates"][0]["output_cost_usd"], 0)

    def test_all_models_and_pricing(self):
        code, out, _ = run(["estimate", "--text", "abc", "--all", "--pricing", example("custom_pricing.json"), "--json"])
        self.assertEqual(code, 0)
        models = [e["model"] for e in json.loads(out)["estimates"]]
        self.assertIn("my-local-llm", models)

    def test_stdin(self):
        old = sys.stdin
        try:
            sys.stdin = io.StringIO("some text piped in from stdin")
            code, out, _ = run(["estimate", "-", "--json"])
            sys.stdin = io.StringIO("some text piped in from stdin")
            code2, out2, _ = run(["estimate", "--json"])
        finally:
            sys.stdin = old
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)["inputs"][0]["source"], "<stdin>")
        self.assertEqual(code2, 0)
        self.assertEqual(json.loads(out2)["total_estimated_tokens"], json.loads(out)["total_estimated_tokens"])

    def test_errors(self):
        code, _, err = run(["estimate", "/nonexistent/file.txt"])
        self.assertEqual(code, 2)
        self.assertIn("error", err)
        code, _, _ = run(["estimate", "--text", "x", "--output-tokens", "-1"])
        self.assertEqual(code, 2)
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "bin.dat")
            with open(p, "wb") as fh:
                fh.write(b"\xff\xfe\x00")
            code, _, _ = run(["estimate", p])
            self.assertEqual(code, 2)


if __name__ == "__main__":
    unittest.main()
