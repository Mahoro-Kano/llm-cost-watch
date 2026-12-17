"""Lightweight local HTTP proxy that logs token usage from LLM API responses."""
from __future__ import annotations

import json
import socket
import sys
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Dict, List, Optional, Tuple
from urllib.parse import urlsplit

from .pricing import PricingTable, load_pricing
from .sdk import UsageLogger, extract_usage_from_response

PROVIDER_UPSTREAMS = {
    "openai": "https://api.openai.com",
    "anthropic": "https://api.anthropic.com",
    "gemini": "https://generativelanguage.googleapis.com",
    "google": "https://generativelanguage.googleapis.com",
    "deepseek": "https://api.deepseek.com",
}

HOP_BY_HOP = {
    "connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailers",
    "transfer-encoding", "upgrade", "proxy-connection",
}
DEFAULT_TIMEOUT = 600


def split_route(path: str, upstream: Optional[str]) -> Tuple[str, str]:
    """Resolve the upstream base URL and the forwarded path for a request path.

    A leading ``/<provider>`` segment (openai, anthropic, gemini, google,
    deepseek) selects that provider's default upstream and is stripped.
    """
    parts = path.split("?", 1)
    pure = parts[0]
    query = ("?" + parts[1]) if len(parts) > 1 else ""
    segs = pure.split("/")
    if len(segs) > 1 and segs[1].lower() in PROVIDER_UPSTREAMS:
        base = PROVIDER_UPSTREAMS[segs[1].lower()]
        rest = "/" + "/".join(segs[2:])
        return base, rest + query
    if not upstream:
        raise ValueError("no upstream configured; use --upstream or a /<provider>/ path prefix")
    return upstream, path


def _iter_sse_payloads(body: bytes) -> List[Dict[str, Any]]:
    out = []
    for raw in body.decode("utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if not data or data == "[DONE]":
            continue
        try:
            obj = json.loads(data)
        except ValueError:
            continue
        if isinstance(obj, dict):
            out.append(obj)
    return out


def extract_usage_from_body(body: bytes, content_type: str = "") -> Optional[Dict[str, Any]]:
    """Return normalized usage from a JSON or SSE response body, or None."""
    if not body:
        return None
    text = body.lstrip()
    if "text/event-stream" in (content_type or "") or text.startswith((b"data:", b"event:")):
        merged: Dict[str, Any] = {}
        usage: Dict[str, Any] = {}
        found = False
        for obj in _iter_sse_payloads(body):
            inner = obj.get("message") if isinstance(obj.get("message"), dict) else obj
            if isinstance(obj.get("response"), dict):  # OpenAI Responses API events
                inner = obj["response"]
            for k in ("model", "modelVersion", "id"):
                if inner.get(k) and k not in merged:
                    merged[k] = inner[k]
            for key in ("usage", "usageMetadata", "usage_metadata"):
                u = inner.get(key)
                if isinstance(u, dict):
                    usage.setdefault(key, {}).update({kk: vv for kk, vv in u.items() if vv is not None})
                    found = True
        if not found:
            return None
        merged.update(usage)
        return extract_usage_from_response(merged)
    try:
        data = json.loads(body.decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        return None
    if isinstance(data, list):  # Gemini streamGenerateContent without alt=sse
        merged = {}
        for obj in data:
            if isinstance(obj, dict):
                for k, v in obj.items():
                    if isinstance(v, dict) and k in ("usageMetadata", "usage"):
                        merged.setdefault(k, {}).update(v)
                    elif k not in merged:
                        merged[k] = v
        data = merged
    if not isinstance(data, dict):
        return None
    if not any(k in data for k in ("usage", "usageMetadata", "usage_metadata", "message", "response")):
        return None
    usage = extract_usage_from_response(data)
    if usage["input_tokens"] == 0 and usage["output_tokens"] == 0:
        return None
    return usage


def _model_from_request(path: str, body: bytes) -> Optional[str]:
    # Gemini: /v1beta/models/<model>:generateContent
    pure = path.split("?", 1)[0]
    if "/models/" in pure:
        tail = pure.split("/models/", 1)[1]
        name = tail.split(":", 1)[0].split("/", 1)[0]
        if name:
            return name
    if body:
        try:
            data = json.loads(body.decode("utf-8"))
            if isinstance(data, dict) and isinstance(data.get("model"), str):
                return data["model"]
        except (ValueError, UnicodeDecodeError):
            pass
    return None


def _provider_from_upstream(base: str, path: str) -> Optional[str]:
    host = (urlsplit(base).hostname or "").lower()
    if "anthropic" in host:
        return "anthropic"
    if "deepseek" in host:
        return "deepseek"
    if "googleapis" in host or "gemini" in host:
        return "gemini"
    if "openai" in host:
        return "openai"
    if "/models/" in path and "generatecontent" in path.lower():
        return "gemini"
    return None


class ProxyConfig:
    def __init__(
        self,
        upstream: Optional[str] = "https://api.openai.com",
        log_path: str = "usage.jsonl",
        project: str = "default",
        pricing: Optional[PricingTable] = None,
        timeout: float = DEFAULT_TIMEOUT,
        quiet: bool = False,
    ):
        self.upstream = upstream.rstrip("/") if upstream else None
        self.log_path = log_path
        self.project = project
        self.pricing = pricing or load_pricing()
        self.timeout = timeout
        self.quiet = quiet
        self.logger = UsageLogger(path=log_path, project=project, pricing=self.pricing)


def make_handler(config: ProxyConfig) -> type:
    class ProxyHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = "llm-cost-watch-proxy"

        def log_message(self, fmt: str, *args: Any) -> None:
            if not config.quiet:
                sys.stderr.write("[proxy] %s - %s\n" % (self.address_string(), fmt % args))

        def _send_json_error(self, status: int, message: str) -> None:
            payload = json.dumps({"error": {"message": message, "type": "llm_cost_watch_proxy_error"}}).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(payload)

        def _proxy(self) -> None:
            length = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(length) if length > 0 else b""
            if (self.headers.get("Transfer-Encoding") or "").lower() == "chunked":
                body = self._read_chunked()

            override = self.headers.get("X-LLM-Upstream")
            project = self.headers.get("X-LLM-Project") or config.project
            try:
                if override:
                    base, fwd_path = override.rstrip("/"), self.path
                    # allow prefix routing to still strip provider prefixes when overriding? no.
                else:
                    base, fwd_path = split_route(self.path, config.upstream)
            except ValueError as exc:
                self._send_json_error(502, str(exc))
                return
            if not base.startswith(("http://", "https://")):
                self._send_json_error(502, "upstream must be an http(s) URL")
                return
            url = base + fwd_path

            headers = {}
            for k, v in self.headers.items():
                lk = k.lower()
                if lk in HOP_BY_HOP or lk in ("host", "content-length", "accept-encoding",
                                               "x-llm-upstream", "x-llm-project"):
                    continue
                headers[k] = v
            headers["Accept-Encoding"] = "identity"

            req = urllib.request.Request(url, data=body if body else None, method=self.command, headers=headers)
            try:
                resp = urllib.request.urlopen(req, timeout=config.timeout)
                status = resp.status
                resp_headers = resp.headers
                resp_body = resp.read()
                resp.close()
            except urllib.error.HTTPError as exc:
                status = exc.code
                resp_headers = exc.headers
                resp_body = exc.read()
            except (urllib.error.URLError, socket.timeout, OSError) as exc:
                self._send_json_error(502, "upstream request failed: %s" % exc)
                return

            self.send_response(status)
            for k, v in resp_headers.items():
                lk = k.lower()
                if lk in HOP_BY_HOP or lk in ("content-length",):
                    continue
                self.send_header(k, v)
            self.send_header("Content-Length", str(len(resp_body)))
            self.end_headers()
            if self.command != "HEAD":
                try:
                    self.wfile.write(resp_body)
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    pass

            if 200 <= status < 300:
                try:
                    self._log_usage(base, fwd_path, body, resp_body, resp_headers.get("Content-Type", ""), project)
                except Exception as exc:  # never break delivery because of logging
                    sys.stderr.write("[proxy] warning: failed to log usage: %s\n" % exc)

        def _read_chunked(self) -> bytes:
            chunks = []
            while True:
                size_line = self.rfile.readline().strip()
                size = int(size_line.split(b";")[0] or b"0", 16)
                if size == 0:
                    while True:
                        trailer = self.rfile.readline()
                        if trailer in (b"\r\n", b"\n", b""):
                            break
                    break
                chunks.append(self.rfile.read(size))
                self.rfile.readline()
            return b"".join(chunks)

        def _log_usage(self, base: str, path: str, req_body: bytes, resp_body: bytes, ctype: str, project: str) -> None:
            usage = extract_usage_from_body(resp_body, ctype)
            if usage is None:
                return
            model = usage.get("model")
            if not model or model == "unknown":
                model = _model_from_request(path, req_body) or "unknown"
            provider = _provider_from_upstream(base, path)
            if not provider or provider == "unknown":
                provider = usage.get("provider")
            config.logger.log(
                model=model,
                input_tokens=usage["input_tokens"],
                output_tokens=usage["output_tokens"],
                cached_input_tokens=usage["cached_input_tokens"],
                provider=provider,
                project=project,
                request_id=usage.get("request_id"),
                metadata={"source": "proxy", "path": path.split("?", 1)[0]},
            )

        do_GET = _proxy
        do_POST = _proxy
        do_PUT = _proxy
        do_PATCH = _proxy
        do_DELETE = _proxy
        do_HEAD = _proxy
        do_OPTIONS = _proxy

    return ProxyHandler


def create_server(host: str, port: int, config: ProxyConfig) -> ThreadingHTTPServer:
    class Server(ThreadingHTTPServer):
        daemon_threads = True
        allow_reuse_address = True

    return Server((host, port), make_handler(config))


def serve(host: str, port: int, config: ProxyConfig, on_start: Optional[Callable[[Any], None]] = None) -> None:
    server = create_server(host, port, config)
    if on_start:
        on_start(server)
    try:
        server.serve_forever()
    finally:
        server.server_close()
