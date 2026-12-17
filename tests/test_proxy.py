import io
import json
import os
import tempfile
import time
import threading
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from _helpers import example  # noqa: F401
from llm_cost_watch.logs import load_records
from llm_cost_watch.proxy import (
    ProxyConfig,
    create_server,
    extract_usage_from_body,
    split_route,
)

OPENAI_RESP = {"id": "chatcmpl-proxy", "model": "gpt-4o-mini",
               "choices": [{"message": {"role": "assistant", "content": "hi"}}],
               "usage": {"prompt_tokens": 50, "completion_tokens": 10, "total_tokens": 60,
                         "prompt_tokens_details": {"cached_tokens": 20}}}
ANTHROPIC_RESP = {"id": "msg_proxy", "type": "message", "model": "claude-3-5-haiku-20241022", "content": [],
                  "usage": {"input_tokens": 30, "cache_read_input_tokens": 10, "output_tokens": 5}}
GEMINI_RESP = {"candidates": [], "modelVersion": "gemini-2.5-flash",
               "usageMetadata": {"promptTokenCount": 70, "candidatesTokenCount": 8}}
SSE = (
    'event: message_start\ndata: {"type":"message_start","message":{"id":"msg_s","model":"claude-sonnet-4",'
    '"usage":{"input_tokens":100,"output_tokens":1}}}\n\n'
    'event: message_delta\ndata: {"type":"message_delta","usage":{"output_tokens":42}}\n\n'
)


class MockUpstream(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    received = []

    def log_message(self, *args):
        pass

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length)
        MockUpstream.received.append({"path": self.path, "body": body, "headers": dict(self.headers.items())})
        if self.path.startswith("/error"):
            payload, status, ctype = b'{"error": {"message": "bad"}}', 400, "application/json"
        elif self.path.startswith("/sse"):
            payload, status, ctype = SSE.encode(), 200, "text/event-stream"
        elif "messages" in self.path:
            payload, status, ctype = json.dumps(ANTHROPIC_RESP).encode(), 200, "application/json"
        elif "/models/" in self.path:
            payload, status, ctype = json.dumps(GEMINI_RESP).encode(), 200, "application/json"
        elif self.path.startswith("/plain"):
            payload, status, ctype = b"ok", 200, "text/plain"
        else:
            payload, status, ctype = json.dumps(OPENAI_RESP).encode(), 200, "application/json"
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("X-Upstream-Seen", "yes")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


def post(url, payload, headers=None):
    data = json.dumps(payload).encode()
    req = urllib.request.Request(url, data=data, method="POST",
                                 headers=dict({"Content-Type": "application/json"}, **(headers or {})))
    try:
        resp = urllib.request.urlopen(req, timeout=10)
        return resp.status, resp.read(), resp.headers
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read(), exc.headers


class RouteTests(unittest.TestCase):
    def test_default_upstream(self):
        self.assertEqual(split_route("/v1/chat/completions", "http://x"), ("http://x", "/v1/chat/completions"))

    def test_provider_prefix(self):
        base, path = split_route("/anthropic/v1/messages", "http://x")
        self.assertEqual(base, "https://api.anthropic.com")
        self.assertEqual(path, "/v1/messages")
        base, path = split_route("/gemini/v1beta/models/gemini-2.5-flash:generateContent?key=k", None)
        self.assertIn("googleapis", base)
        self.assertEqual(path, "/v1beta/models/gemini-2.5-flash:generateContent?key=k")

    def test_no_upstream(self):
        with self.assertRaises(ValueError):
            split_route("/v1/chat/completions", None)


class BodyExtractionTests(unittest.TestCase):
    def test_json(self):
        u = extract_usage_from_body(json.dumps(OPENAI_RESP).encode(), "application/json")
        self.assertEqual((u["input_tokens"], u["cached_input_tokens"]), (50, 20))

    def test_sse(self):
        u = extract_usage_from_body(SSE.encode(), "text/event-stream")
        self.assertEqual(u["model"], "claude-sonnet-4")
        self.assertEqual((u["input_tokens"], u["output_tokens"]), (100, 42))

    def test_no_usage(self):
        self.assertIsNone(extract_usage_from_body(b"ok", "text/plain"))
        self.assertIsNone(extract_usage_from_body(b"", ""))
        self.assertIsNone(extract_usage_from_body(b'{"data": []}', "application/json"))


class ProxyEndToEndTests(unittest.TestCase):
    def setUp(self):
        MockUpstream.received = []
        self.tmp = tempfile.TemporaryDirectory()
        self.log = os.path.join(self.tmp.name, "usage.jsonl")
        self.upstream = ThreadingHTTPServer(("127.0.0.1", 0), MockUpstream)
        self.up_thread = threading.Thread(target=self.upstream.serve_forever, daemon=True)
        self.up_thread.start()
        up_url = "http://127.0.0.1:%d" % self.upstream.server_address[1]
        self.proxy = create_server("127.0.0.1", 0, ProxyConfig(upstream=up_url, log_path=self.log,
                                                               project="proxy-test", quiet=True))
        self.px_thread = threading.Thread(target=self.proxy.serve_forever, daemon=True)
        self.px_thread.start()
        self.base = "http://127.0.0.1:%d" % self.proxy.server_address[1]

    def tearDown(self):
        for srv, th in ((self.proxy, self.px_thread), (self.upstream, self.up_thread)):
            srv.shutdown()
            srv.server_close()
            th.join(timeout=5)
        self.tmp.cleanup()

    def log_rows(self, expected=None, timeout=5.0):
        """Read logged rows.

        The proxy writes the usage record right after the response has been
        delivered, so a client may observe the response slightly before the
        log line exists. When expected is given, poll until that many rows
        are present (or the timeout elapses).
        """
        deadline = time.time() + timeout
        while True:
            rows = []
            if os.path.exists(self.log):
                with open(self.log, encoding="utf-8") as fh:
                    for line in fh:
                        if line.strip():
                            try:
                                rows.append(json.loads(line))
                            except ValueError:
                                pass  # partially written line
            if expected is None or len(rows) >= expected or time.time() > deadline:
                return rows
            time.sleep(0.02)

    def assert_no_rows_logged(self):
        time.sleep(0.3)
        self.assertEqual(self.log_rows(), [])

    def test_forwarding_and_logging(self):
        body = {"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "hello"}]}
        status, payload, headers = post(self.base + "/v1/chat/completions", body,
                                        {"Authorization": "Bearer test-key", "X-LLM-Project": "chatbot"})
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(payload), OPENAI_RESP)
        self.assertEqual(headers.get("X-Upstream-Seen"), "yes")
        self.assertEqual(len(MockUpstream.received), 1)
        got = MockUpstream.received[0]
        self.assertEqual(got["path"], "/v1/chat/completions")
        self.assertEqual(json.loads(got["body"]), body)
        self.assertEqual(got["headers"].get("Authorization"), "Bearer test-key")
        self.assertNotIn("X-LLM-Project", got["headers"])

        rows = self.log_rows(expected=1)
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row["model"], "gpt-4o-mini")
        self.assertEqual(row["provider"], "openai")
        self.assertEqual(row["project"], "chatbot")
        self.assertEqual((row["input_tokens"], row["cached_input_tokens"], row["output_tokens"]), (50, 20, 10))
        self.assertAlmostEqual(row["cost_usd"], (30 * 0.15 + 20 * 0.075 + 10 * 0.60) / 1e6)
        self.assertEqual(row["metadata"]["source"], "proxy")

    def test_upstream_override_header_for_anthropic(self):
        up = "http://127.0.0.1:%d" % self.upstream.server_address[1]
        status, _, _ = post(self.base + "/v1/messages", {"model": "claude-3-5-haiku-20241022"},
                            {"X-LLM-Upstream": up, "x-api-key": "k"})
        self.assertEqual(status, 200)
        rows = self.log_rows(expected=1)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["provider"], "anthropic")
        self.assertEqual((rows[0]["input_tokens"], rows[0]["cached_input_tokens"]), (40, 10))
        self.assertEqual(rows[0]["project"], "proxy-test")

    def test_gemini_model_from_path(self):
        status, _, _ = post(self.base + "/v1beta/models/gemini-2.5-flash:generateContent", {"contents": []})
        self.assertEqual(status, 200)
        rows = self.log_rows(expected=1)
        self.assertEqual(rows[0]["model"], "gemini-2.5-flash")
        self.assertEqual(rows[0]["input_tokens"], 70)

    def test_sse_stream_logged(self):
        status, payload, _ = post(self.base + "/sse/v1/messages", {"model": "claude-sonnet-4", "stream": True})
        self.assertEqual(status, 200)
        self.assertIn(b"message_delta", payload)
        rows = self.log_rows(expected=1)
        self.assertEqual((rows[0]["input_tokens"], rows[0]["output_tokens"]), (100, 42))

    def test_errors_and_non_usage_not_logged(self):
        status, _, _ = post(self.base + "/error", {"model": "gpt-4o"})
        self.assertEqual(status, 400)
        status, payload, _ = post(self.base + "/plain", {"model": "gpt-4o"})
        self.assertEqual((status, payload), (200, b"ok"))
        self.assert_no_rows_logged()

    def test_upstream_down_returns_502(self):
        status, payload, _ = post(self.base + "/v1/chat/completions", {}, {"X-LLM-Upstream": "http://127.0.0.1:1"})
        self.assertEqual(status, 502)
        self.assertIn("error", json.loads(payload))

    def test_logged_records_loadable(self):
        post(self.base + "/v1/chat/completions", {"model": "gpt-4o-mini"})
        post(self.base + "/v1/messages", {"model": "claude-3-5-haiku-20241022"})
        self.log_rows(expected=2)
        recs, skipped = load_records([self.log])
        self.assertEqual(skipped, 0)
        self.assertEqual(len(recs), 2)
        self.assertTrue(all(r.cost_usd > 0 for r in recs))


if __name__ == "__main__":
    unittest.main()
