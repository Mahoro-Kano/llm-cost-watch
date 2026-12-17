"""Zero-dependency Python SDK for recording LLM token usage to JSONL logs."""
from __future__ import annotations

import json
import os
import threading
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, Optional

from .pricing import PricingTable, compute_cost, infer_provider, load_pricing, normalize_provider

DEFAULT_LOG_ENV = "LLM_COST_WATCH_LOG"


def _as_dict(payload: Any) -> Optional[Dict[str, Any]]:
    if payload is None:
        return None
    if isinstance(payload, dict):
        return payload
    if isinstance(payload, (str, bytes, bytearray)):
        try:
            data = json.loads(payload)
        except ValueError:
            return None
        return data if isinstance(data, dict) else None
    # SDK objects (pydantic models etc.) exposing model_dump()/to_dict()/dict()
    for meth in ("model_dump", "to_dict", "dict"):
        fn = getattr(payload, meth, None)
        if callable(fn):
            try:
                data = fn()
            except Exception:  # pragma: no cover - defensive
                continue
            if isinstance(data, dict):
                return data
    if hasattr(payload, "usage") or hasattr(payload, "usage_metadata"):
        out: Dict[str, Any] = {}
        for attr in ("model", "id", "usage", "usage_metadata"):
            if hasattr(payload, attr):
                val = getattr(payload, attr)
                if not isinstance(val, (dict, str, int, float, type(None))):
                    val = _as_dict(val) or {}
                out["usageMetadata" if attr == "usage_metadata" else attr] = val
        return out
    return None


def _int(v: Any) -> int:
    try:
        return int(v or 0)
    except (TypeError, ValueError):
        return 0


def detect_provider(data: Dict[str, Any]) -> str:
    """Detect which provider produced a response payload."""
    if isinstance(data.get("usageMetadata"), dict) or isinstance(data.get("usage_metadata"), dict):
        return "gemini"
    model = str(data.get("model") or data.get("modelVersion") or "").lower()
    usage = data.get("usage")
    if data.get("type") == "message" and "content" in data and isinstance(usage, dict):
        return "anthropic"
    if isinstance(usage, dict) and ("cache_read_input_tokens" in usage or "cache_creation_input_tokens" in usage):
        return "anthropic"
    if model.startswith("claude"):
        return "anthropic"
    if isinstance(usage, dict) and ("prompt_cache_hit_tokens" in usage or "prompt_cache_miss_tokens" in usage):
        return "deepseek"
    if model.startswith("deepseek"):
        return "deepseek"
    if model:
        p = infer_provider(model)
        if p != "unknown":
            return p
    if isinstance(usage, dict):
        return "openai"
    return "unknown"


def extract_usage_from_response(
    payload: Any,
    provider: Optional[str] = None,
    model: Optional[str] = None,
) -> Dict[str, Any]:
    """Extract normalized token usage from an OpenAI, Anthropic, Gemini or DeepSeek response.

    ``payload`` may be a dict, a JSON string/bytes or an SDK response object.
    Returns a dict with ``provider``, ``model``, ``input_tokens`` (total prompt
    tokens including cached ones), ``cached_input_tokens``, ``output_tokens``
    (including reasoning/thought tokens where reported separately) and
    ``request_id``. Returns zero counts if no usage information is found.
    """
    data = _as_dict(payload) or {}
    # Some wrappers nest the response under "response" or "body".
    for key in ("response", "body"):
        inner = data.get(key)
        if isinstance(inner, dict) and ("usage" in inner or "usageMetadata" in inner):
            data = inner
            break
    # Streaming final events: Anthropic message_start / message_delta
    if isinstance(data.get("message"), dict) and isinstance(data["message"].get("usage"), dict):
        msg = dict(data["message"])
        if isinstance(data.get("usage"), dict):
            merged = dict(msg.get("usage") or {})
            merged.update({k: v for k, v in data["usage"].items() if v is not None})
            msg["usage"] = merged
        data = msg

    prov = normalize_provider(provider) if provider else detect_provider(data)
    mdl = model or data.get("model") or data.get("modelVersion") or data.get("model_version")
    if isinstance(mdl, str) and mdl.startswith("models/"):
        mdl = mdl[len("models/"):]

    input_tokens = output_tokens = cached = 0
    if prov == "gemini" or "usageMetadata" in data or "usage_metadata" in data:
        um = data.get("usageMetadata") or data.get("usage_metadata") or {}
        if not isinstance(um, dict):
            um = {}
        input_tokens = _int(um.get("promptTokenCount", um.get("prompt_token_count")))
        output_tokens = _int(um.get("candidatesTokenCount", um.get("candidates_token_count"))) + _int(
            um.get("thoughtsTokenCount", um.get("thoughts_token_count"))
        )
        cached = _int(um.get("cachedContentTokenCount", um.get("cached_content_token_count")))
        if prov in ("unknown", None):
            prov = "gemini"
    else:
        usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        if prov == "anthropic" or "cache_read_input_tokens" in usage or (
            "input_tokens" in usage and "prompt_tokens" not in usage
        ):
            cache_read = _int(usage.get("cache_read_input_tokens"))
            cache_write = _int(usage.get("cache_creation_input_tokens"))
            input_tokens = _int(usage.get("input_tokens")) + cache_read + cache_write
            output_tokens = _int(usage.get("output_tokens"))
            cached = cache_read
            if prov == "unknown":
                prov = "anthropic"
        else:
            input_tokens = _int(usage.get("prompt_tokens", usage.get("input_tokens")))
            output_tokens = _int(usage.get("completion_tokens", usage.get("output_tokens")))
            details = usage.get("prompt_tokens_details")
            if isinstance(details, dict):
                cached = _int(details.get("cached_tokens"))
            if not cached:
                cached = _int(usage.get("prompt_cache_hit_tokens"))

    return {
        "provider": prov or "unknown",
        "model": mdl or "unknown",
        "input_tokens": input_tokens,
        "cached_input_tokens": cached,
        "output_tokens": output_tokens,
        "request_id": data.get("id") or data.get("responseId") or data.get("response_id"),
    }


def _default_log_path() -> str:
    return os.environ.get(DEFAULT_LOG_ENV) or "usage.jsonl"


class UsageLogger:
    """Append-only JSONL usage logger (thread-safe within a process)."""

    def __init__(
        self,
        path: Optional[str] = None,
        project: str = "default",
        pricing: Optional[Any] = None,
        pricing_path: Optional[str] = None,
    ):
        self.path = path or _default_log_path()
        self.project = project
        if isinstance(pricing, PricingTable):
            self.pricing = pricing
        else:
            self.pricing = load_pricing(pricing_path or (pricing if isinstance(pricing, str) else None))
        self._lock = threading.Lock()

    def log(
        self,
        model: Optional[str] = None,
        input_tokens: int = 0,
        output_tokens: int = 0,
        cached_input_tokens: int = 0,
        provider: Optional[str] = None,
        project: Optional[str] = None,
        cost_usd: Optional[float] = None,
        request_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        timestamp: Optional[Any] = None,
        response: Any = None,
    ) -> Dict[str, Any]:
        """Write one usage record. If ``response`` is given, usage is extracted from it."""
        request_id_from_resp = None
        if response is not None:
            u = extract_usage_from_response(response, provider=provider, model=model)
            model = model or u["model"]
            provider = provider or u["provider"]
            input_tokens = input_tokens or u["input_tokens"]
            output_tokens = output_tokens or u["output_tokens"]
            cached_input_tokens = cached_input_tokens or u["cached_input_tokens"]
            request_id_from_resp = u["request_id"]
        model = model or "unknown"
        provider = normalize_provider(provider) if provider else self.pricing.provider_of(model)
        if cost_usd is None:
            cost_usd = compute_cost(model, input_tokens, output_tokens, cached_input_tokens, self.pricing)
        if timestamp is None:
            ts = datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")
        elif isinstance(timestamp, datetime):
            ts = timestamp.isoformat()
        else:
            ts = str(timestamp)
        record: Dict[str, Any] = {
            "timestamp": ts,
            "provider": provider,
            "model": model,
            "project": project or self.project,
            "input_tokens": int(input_tokens or 0),
            "cached_input_tokens": int(cached_input_tokens or 0),
            "output_tokens": int(output_tokens or 0),
            "cost_usd": cost_usd,
            "request_id": request_id or request_id_from_resp or uuid.uuid4().hex,
            "_normalized": True,
        }
        if metadata:
            record["metadata"] = dict(metadata)
        self.write(record)
        return record

    def log_response(self, response: Any, **kwargs: Any) -> Dict[str, Any]:
        """Extract usage from a provider response and log it."""
        return self.log(response=response, **kwargs)

    def write(self, record: Dict[str, Any]) -> None:
        line = json.dumps(record, ensure_ascii=False, sort_keys=False)
        directory = os.path.dirname(os.path.abspath(self.path))
        with self._lock:
            if directory:
                os.makedirs(directory, exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as fh:
                fh.write(line + "\n")


def record_usage(
    model: Optional[str] = None,
    input_tokens: int = 0,
    output_tokens: int = 0,
    cached_input_tokens: int = 0,
    provider: Optional[str] = None,
    project: str = "default",
    path: Optional[str] = None,
    cost_usd: Optional[float] = None,
    request_id: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None,
    response: Any = None,
    pricing_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Convenience function: append a single usage record to a JSONL log."""
    logger = UsageLogger(path=path, project=project, pricing_path=pricing_path)
    return logger.log(
        model=model,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cached_input_tokens=cached_input_tokens,
        provider=provider,
        cost_usd=cost_usd,
        request_id=request_id,
        metadata=metadata,
        response=response,
    )
