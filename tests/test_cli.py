import io
import json
import os
import subprocess
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout

from _helpers import ROOT, SRC, example
from llm_cost_watch.cli import main


def run(argv, stdin=None):
    out, err = io.StringIO(), io.StringIO()
    old = sys.stdin
    if stdin is not None:
        sys.stdin = io.StringIO(stdin)
    try:
        with redirect_stdout(out), redirect_stderr(err):
            try:
                code = main(argv)
            except SystemExit as exc:
                code = exc.code
    finally:
        sys.stdin = old
    return code, out.getvalue(), err.getvalue()


LOGS = [example("usage.jsonl"), example("usage.csv")]


class ReportTests(unittest.TestCase):
    def test_by_model_table(self):
        code, out, _ = run(["report"] + LOGS)
        self.assertEqual(code, 0)
        self.assertIn("Model", out)
        self.assertIn("TOTAL", out)
        self.assertIn("claude-opus-4", out)

    def test_json_totals(self):
        code, out, _ = run(["report"] + LOGS + ["--json"])
        self.assertEqual(code, 0)
        data = json.loads(out)
        self.assertEqual(data["by"], "model")
        self.assertEqual(data["totals"]["requests"], 15)
        self.assertAlmostEqual(data["totals"]["cost_usd"], sum(g["cost_usd"] for g in data["groups"]), places=6)

    def test_group_dimensions(self):
        for by, header in (("project", "Project"), ("date", "Date"), ("provider", "Provider")):
            code, out, _ = run(["report"] + LOGS + ["--by", by])
            self.assertEqual(code, 0)
            self.assertTrue(out.startswith(header), out[:40])
        data = json.loads(run(["report"] + LOGS + ["--by", "date", "--json"])[1])
        dates = [g["group"] for g in data["groups"]]
        self.assertEqual(dates, sorted(dates))
        provs = {g["group"] for g in json.loads(run(["report"] + LOGS + ["--by", "provider", "--json"])[1])["groups"]}
        self.assertEqual(provs, {"openai", "anthropic", "gemini", "deepseek"})
        projects = {g["group"] for g in json.loads(run(["report"] + LOGS + ["--by", "project", "--json"])[1])["groups"]}
        self.assertEqual(projects, {"chatbot", "code-review", "docs-qa", "research"})

    def test_directory_input(self):
        data = json.loads(run(["report", example(""), "--json"])[1])
        self.assertEqual(data["totals"]["requests"], 15)

    def test_filters(self):
        data = json.loads(run(["report"] + LOGS + ["--provider", "anthropic", "--json"])[1])
        self.assertEqual(data["totals"]["requests"], 3)
        data = json.loads(run(["report"] + LOGS + ["--project", "research", "--json"])[1])
        self.assertEqual(data["totals"]["requests"], 4)
        data = json.loads(run(["report"] + LOGS + ["--model", "gemini", "--json"])[1])
        self.assertEqual(data["totals"]["requests"], 3)
        data = json.loads(run(["report"] + LOGS + ["--since", "2026-12-06", "--until", "2026-12-07", "--json"])[1])
        self.assertEqual(data["totals"]["requests"], 4)
        self.assertEqual(data["filters"]["since"], "2026-12-06")

    def test_custom_pricing(self):
        base = json.loads(run(["report"] + LOGS + ["--json"])[1])["totals"]["cost_usd"]
        custom = json.loads(run(["report"] + LOGS + ["--pricing", example("custom_pricing.json"), "--json"])[1])
        self.assertNotAlmostEqual(base, custom["totals"]["cost_usd"])

    def test_stdin(self):
        with open(example("usage.jsonl"), encoding="utf-8") as fh:
            text = fh.read()
        code, out, _ = run(["report", "-", "--json"], stdin=text)
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)["totals"]["requests"], 10)

    def test_errors(self):
        code, _, err = run(["report", "/no/such/log.jsonl"])
        self.assertEqual(code, 2)
        self.assertIn("not found", err)
        code, _, _ = run(["report"] + LOGS + ["--by", "week"])
        self.assertEqual(code, 2)
        code, _, _ = run(["report"] + LOGS + ["--pricing", "/no/such/pricing.json"])
        self.assertEqual(code, 2)


class BudgetTests(unittest.TestCase):
    def test_ok_exit_0(self):
        code, out, _ = run(["budget"] + LOGS + ["--limit", "100"])
        self.assertEqual(code, 0)
        self.assertIn("Budget status: OK", out)

    def test_warning_exit_0(self):
        total = json.loads(run(["report"] + LOGS + ["--json"])[1])["totals"]["cost_usd"]
        code, out, _ = run(["budget"] + LOGS + ["--limit", str(total * 1.1), "--json"])
        self.assertEqual(code, 0)
        data = json.loads(out)
        self.assertEqual(data["status"], "WARNING")
        self.assertEqual(data["exit_code"], 0)

    def test_exceeded_exit_1(self):
        code, out, _ = run(["budget"] + LOGS + ["--limit", "0.001"])
        self.assertEqual(code, 1)
        self.assertIn("EXCEEDED", out)
        code, out, _ = run(["budget"] + LOGS + ["--limit", "0.001", "--json"])
        self.assertEqual(code, 1)
        data = json.loads(out)
        self.assertEqual(data["status"], "EXCEEDED")
        self.assertEqual(data["exit_code"], 1)

    def test_daily_and_monthly_limits(self):
        code, out, _ = run(["budget"] + LOGS + ["--daily-limit", "100", "--monthly-limit", "100", "--json"])
        self.assertEqual(code, 0)
        data = json.loads(out)
        scopes = {c["scope"] for c in data["checks"]}
        self.assertEqual(scopes, {"daily", "monthly"})
        self.assertEqual(len([c for c in data["checks"] if c["scope"] == "monthly"]), 1)
        code, out, _ = run(["budget"] + LOGS + ["--daily-limit", "0.05", "--json"])
        self.assertEqual(code, 1)
        data = json.loads(out)
        exceeded = [c for c in data["checks"] if c["status"] == "EXCEEDED"]
        self.assertTrue(exceeded)
        self.assertTrue(all(c["scope"] == "daily" for c in exceeded))
        code, _, _ = run(["budget"] + LOGS + ["--monthly-limit", "0.05"])
        self.assertEqual(code, 1)

    def test_warn_ratio(self):
        total = json.loads(run(["report"] + LOGS + ["--json"])[1])["totals"]["cost_usd"]
        data = json.loads(run(["budget"] + LOGS + ["--limit", str(total * 1.5), "--warn-ratio", "0.5", "--json"])[1])
        self.assertEqual(data["status"], "WARNING")

    def test_filtered_budget(self):
        code, out, _ = run(["budget"] + LOGS + ["--project", "chatbot", "--limit", "0.001", "--json"])
        self.assertEqual(code, 1)
        self.assertLess(json.loads(out)["requests"], 15)

    def test_invalid_args(self):
        self.assertEqual(run(["budget"] + LOGS)[0], 2)
        self.assertEqual(run(["budget"] + LOGS + ["--limit", "-1"])[0], 2)
        self.assertEqual(run(["budget"] + LOGS + ["--limit", "1", "--warn-ratio", "2"])[0], 2)


class ModelsTests(unittest.TestCase):
    def test_table(self):
        code, out, _ = run(["models"])
        self.assertEqual(code, 0)
        self.assertIn("gpt-4o", out)
        self.assertIn("model(s)", out)

    def test_provider_and_search(self):
        code, out, _ = run(["models", "--provider", "deepseek", "--json"])
        self.assertEqual(code, 0)
        data = json.loads(out)
        self.assertEqual(data["count"], 2)
        self.assertTrue(all(m["provider"] == "deepseek" for m in data["models"]))
        data = json.loads(run(["models", "--search", "haiku", "--json"])[1])
        self.assertTrue(data["models"])
        self.assertTrue(all("haiku" in m["model"] for m in data["models"]))

    def test_pricing_override(self):
        data = json.loads(run(["models", "--pricing", example("custom_pricing.json"), "--json"])[1])
        names = {m["model"] for m in data["models"]}
        self.assertIn("my-local-llm", names)
        code, out, _ = run(["models", "--search", "my-local", "--pricing", example("custom_pricing.json")])
        self.assertIn("my-local-llm", out)

    def test_bad_pricing(self):
        self.assertEqual(run(["models", "--pricing", "/nope.json"])[0], 2)


class GeneralCliTests(unittest.TestCase):
    def test_no_command(self):
        code, out, _ = run([])
        self.assertEqual(code, 2)
        self.assertIn("usage", out)

    def test_version_and_help(self):
        code, out, _ = run(["--version"])
        self.assertEqual(code, 0)
        self.assertIn("llm-cost-watch", out)
        code, out, _ = run(["--help"])
        self.assertEqual(code, 0)
        for cmd in ("report", "budget", "estimate", "models", "proxy"):
            self.assertIn(cmd, out)


class SubprocessTests(unittest.TestCase):
    def cli(self, *args):
        env = dict(os.environ, PYTHONPATH=SRC, PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8")
        env.pop("LLM_COST_WATCH_PRICING", None)
        return subprocess.run([sys.executable, "-m", "llm_cost_watch"] + list(args), cwd=ROOT, env=env,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True,
                              encoding="utf-8", timeout=60)

    def test_module_report(self):
        p = self.cli("report", "examples", "--json")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(json.loads(p.stdout)["totals"]["requests"], 15)

    def test_module_budget_exit_codes(self):
        self.assertEqual(self.cli("budget", "examples", "--limit", "50").returncode, 0)
        self.assertEqual(self.cli("budget", "examples", "--limit", "0.0001").returncode, 1)

    def test_module_stdin_estimate(self):
        env = dict(os.environ, PYTHONPATH=SRC, PYTHONDONTWRITEBYTECODE="1")
        p = subprocess.run([sys.executable, "-m", "llm_cost_watch", "estimate", "--json"], cwd=ROOT, env=env,
                           input="hello from a pipe", stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                           universal_newlines=True, timeout=60)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertGreater(json.loads(p.stdout)["total_estimated_tokens"], 0)


if __name__ == "__main__":
    unittest.main()
