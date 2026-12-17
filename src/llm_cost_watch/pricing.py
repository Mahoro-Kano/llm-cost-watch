"""Built-in pricing table, custom overrides and cost calculation.

All prices are expressed in USD per 1,000,000 tokens.
"""
from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional, Tuple

PRICING_ENV_VAR = "LLM_COST_WATCH_PRICING"

# Prices are approximate public list prices (USD per 1M tokens) and are meant
# as sensible defaults. Always verify against the provider and override with
# a custom JSON file when accuracy matters.
BUILTIN_PRICING: Dict[str, Dict[str, Any]] = {
    # OpenAI
    "gpt-4o": {"provider": "openai", "input_per_1m": 2.50, "cached_input_per_1m": 1.25, "output_per_1m": 10.00},
    "gpt-4o-mini": {"provider": "openai", "input_per_1m": 0.15, "cached_input_per_1m": 0.075, "output_per_1m": 0.60},
    "gpt-4.1": {"provider": "openai", "input_per_1m": 2.00, "cached_input_per_1m": 0.50, "output_per_1m": 8.00},
    "gpt-4.1-mini": {"provider": "openai", "input_per_1m": 0.40, "cached_input_per_1m": 0.10, "output_per_1m": 1.60},
    "gpt-4.1-nano": {"provider": "openai", "input_per_1m": 0.10, "cached_input_per_1m": 0.025, "output_per_1m": 0.40},
    "gpt-4-turbo": {"provider": "openai", "input_per_1m": 10.00, "output_per_1m": 30.00},
    "gpt-4": {"provider": "openai", "input_per_1m": 30.00, "output_per_1m": 60.00},
    "gpt-3.5-turbo": {"provider": "openai", "input_per_1m": 0.50, "output_per_1m": 1.50},
    "o1": {"provider": "openai", "input_per_1m": 15.00, "cached_input_per_1m": 7.50, "output_per_1m": 60.00},
    "o3": {"provider": "openai", "input_per_1m": 2.00, "cached_input_per_1m": 0.50, "output_per_1m": 8.00},
    "o3-mini": {"provider": "openai", "input_per_1m": 1.10, "cached_input_per_1m": 0.55, "output_per_1m": 4.40},
    "o4-mini": {"provider": "openai", "input_per_1m": 1.10, "cached_input_per_1m": 0.275, "output_per_1m": 4.40},
    # Anthropic
    "claude-sonnet-4": {"provider": "anthropic", "input_per_1m": 3.00, "cached_input_per_1m": 0.30, "output_per_1m": 15.00},
    "claude-opus-4": {"provider": "anthropic", "input_per_1m": 15.00, "cached_input_per_1m": 1.50, "output_per_1m": 75.00},
    "claude-3-7-sonnet": {"provider": "anthropic", "input_per_1m": 3.00, "cached_input_per_1m": 0.30, "output_per_1m": 15.00},
    "claude-3-5-sonnet": {"provider": "anthropic", "input_per_1m": 3.00, "cached_input_per_1m": 0.30, "output_per_1m": 15.00},
    "claude-3-5-haiku": {"provider": "anthropic", "input_per_1m": 0.80, "cached_input_per_1m": 0.08, "output_per_1m": 4.00},
    "claude-3-opus": {"provider": "anthropic", "input_per_1m": 15.00, "cached_input_per_1m": 1.50, "output_per_1m": 75.00},
    "claude-3-haiku": {"provider": "anthropic", "input_per_1m": 0.25, "cached_input_per_1m": 0.03, "output_per_1m": 1.25},
    # Google Gemini
    "gemini-2.5-pro": {"provider": "gemini", "input_per_1m": 1.25, "cached_input_per_1m": 0.31, "output_per_1m": 10.00},
    "gemini-2.5-flash": {"provider": "gemini", "input_per_1m": 0.30, "cached_input_per_1m": 0.075, "output_per_1m": 2.50},
    "gemini-2.0-flash": {"provider": "gemini", "input_per_1m": 0.10, "cached_input_per_1m": 0.025, "output_per_1m": 0.40},
    "gemini-2.0-flash-lite": {"provider": "gemini", "input_per_1m": 0.075, "output_per_1m": 0.30},
    "gemini-1.5-pro": {"provider": "gemini", "input_per_1m": 1.25, "cached_input_per_1m": 0.3125, "output_per_1m": 5.00},
    "gemini-1.5-flash": {"provider": "gemini", "input_per_1m": 0.075, "cached_input_per_1m": 0.01875, "output_per_1m": 0.30},
    # DeepSeek
    "deepseek-chat": {"provider": "deepseek", "input_per_1m": 0.27, "cached_input_per_1m": 0.07, "output_per_1m": 1.10},
    "deepseek-reasoner": {"provider": "deepseek", "input_per_1m": 0.55, "cached_input_per_1m": 0.14, "output_per_1m": 2.19},
}

_ALIASES = {
    "google": "gemini",
    "google-gemini": "gemini",
    "vertex": "gemini",
    "vertexai": "gemini",
    "claude": "anthropic",
    "azure-openai": "openai",
    "azure": "openai",
}

_KNOWN_PREFIXES = ("openai", "anthropic", "google", "deepseek", "gemini", "azure")


class PricingError(ValueError):
    """Raised when a pricing file is invalid."""


def normalize_provider(provider: Optional[str]) -> str:
    if not provider:
        return "unknown"
    p = str(provider).strip().lower()
    return _ALIASES.get(p, p) or "unknown"


def infer_provider(model: Optional[str]) -> str:
    """Guess the provider from a model name."""
    if not model:
        return "unknown"
    m = str(model).strip().lower()
    if "/" in m:
        head = m.split("/", 1)[0]
        if head in _KNOWN_PREFIXES:
            return normalize_provider(head)
    if m.startswith("models/"):
        m = m[len("models/"):]
    if m.startswith(("gpt", "o1", "o3", "o4", "chatgpt", "text-", "davinci")):
        return "openai"
    if m.startswith("claude"):
        return "anthropic"
    if m.startswith("gemini"):
        return "gemini"
    if m.startswith("deepseek"):
        return "deepseek"
    return "unknown"


def clean_model_name(model: str) -> str:
    m = str(model).strip().lower()
    if m.startswith("models/"):
        m = m[len("models/"):]
    if "/" in m:
        head, tail = m.split("/", 1)
        if head in _KNOWN_PREFIXES:
            m = tail
    # Gemini action suffix: gemini-2.5-flash:generateContent
    if ":" in m and not m.startswith("ft:"):
        m = m.split(":", 1)[0]
    return m


def _normalize_entry(name: str, entry: Dict[str, Any]) -> Dict[str, Any]:
    if not isinstance(entry, dict):
        raise PricingError("pricing entry for %r must be an object" % name)
    out: Dict[str, Any] = {}
    aliases = {
        "input_per_1m": ("input_per_1m", "input", "prompt", "input_price"),
        "output_per_1m": ("output_per_1m", "output", "completion", "output_price"),
        "cached_input_per_1m": ("cached_input_per_1m", "cached_input", "cache_read", "cached"),
    }
    for target, keys in aliases.items():
        for k in keys:
            if k in entry and entry[k] is not None:
                try:
                    out[target] = float(entry[k])
                except (TypeError, ValueError):
                    raise PricingError("invalid %s for model %r: %r" % (k, name, entry[k]))
                break
    provider = entry.get("provider") or infer_provider(name)
    out["provider"] = normalize_provider(provider)
    out["currency"] = str(entry.get("currency", "USD")).upper()
    return out


class PricingTable:
    """Mapping of model name -> price entry with fuzzy lookup."""

    def __init__(self, models: Optional[Dict[str, Dict[str, Any]]] = None, sources: Optional[List[str]] = None):
        self.models: Dict[str, Dict[str, Any]] = {}
        self.sources: List[str] = list(sources or [])
        for name, entry in (models or {}).items():
            self.set(name, entry)

    def set(self, name: str, entry: Dict[str, Any]) -> None:
        key = clean_model_name(name)
        normalized = _normalize_entry(name, entry)
        existing = self.models.get(key)
        if existing:
            merged = dict(existing)
            merged.update(normalized)
            normalized = merged
        self.models[key] = normalized

    def lookup(self, model: Optional[str]) -> Optional[Tuple[str, Dict[str, Any]]]:
        """Resolve *model* to ``(canonical_name, entry)``.

        Matching order: exact name, then the longest known model name that is a
        prefix of the requested name followed by a separator (handles dated
        snapshots and suffixes such as ``-latest`` or ``-preview``).
        """
        if not model:
            return None
        m = clean_model_name(model)
        if m in self.models:
            return m, self.models[m]
        best: Optional[str] = None
        for key in self.models:
            if len(m) > len(key) and m.startswith(key) and m[len(key)] in "-_.@":
                if best is None or len(key) > len(best):
                    best = key
        if best is not None:
            return best, self.models[best]
        return None

    def provider_of(self, model: Optional[str]) -> str:
        found = self.lookup(model)
        if found and found[1].get("provider") not in (None, "", "unknown"):
            return found[1]["provider"]
        return infer_provider(model)

    def list_models(self, provider: Optional[str] = None, search: Optional[str] = None) -> List[Tuple[str, Dict[str, Any]]]:
        items = sorted(self.models.items(), key=lambda kv: (kv[1].get("provider", ""), kv[0]))
        if provider:
            p = normalize_provider(provider)
            items = [(k, v) for k, v in items if v.get("provider") == p]
        if search:
            s = search.lower()
            items = [(k, v) for k, v in items if s in k.lower()]
        return items

    def to_dict(self) -> Dict[str, Any]:
        return {"currency": "USD", "unit": "per_1m_tokens", "models": json.loads(json.dumps(self.models))}


def builtin_pricing() -> PricingTable:
    table = PricingTable()
    for name, entry in BUILTIN_PRICING.items():
        table.models[clean_model_name(name)] = _normalize_entry(name, entry)
    table.sources.append("builtin")
    return table


def load_override(path: str, table: PricingTable) -> PricingTable:
    """Merge a custom JSON pricing file into *table* (in place) and return it."""
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
    except OSError as exc:
        raise PricingError("cannot read pricing file %s: %s" % (path, exc))
    except ValueError as exc:
        raise PricingError("invalid JSON in pricing file %s: %s" % (path, exc))
    if isinstance(data, dict) and isinstance(data.get("models"), dict):
        models = data["models"]
    elif isinstance(data, dict):
        models = {k: v for k, v in data.items() if isinstance(v, dict)}
    else:
        raise PricingError("pricing file %s must contain a JSON object" % path)
    for name, entry in models.items():
        table.set(name, entry)
    table.sources.append(path)
    return table


def load_pricing(path: Optional[str] = None, use_env: bool = True) -> PricingTable:
    """Return the built-in table merged with an optional override file.

    If *path* is not given and ``LLM_COST_WATCH_PRICING`` is set, the env var
    is used.
    """
    table = builtin_pricing()
    if not path and use_env:
        path = os.environ.get(PRICING_ENV_VAR) or None
    if path:
        load_override(path, table)
    return table


def compute_cost(
    model: Optional[str],
    input_tokens: int,
    output_tokens: int,
    cached_input_tokens: int = 0,
    pricing: Optional[PricingTable] = None,
) -> Optional[float]:
    """Compute cost in USD. Returns ``None`` if the model has no known price.

    ``cached_input_tokens`` is treated as a subset of ``input_tokens`` billed at
    the cached-input rate (falling back to the normal input rate).
    """
    table = pricing if pricing is not None else builtin_pricing()
    found = table.lookup(model)
    if not found:
        return None
    _, entry = found
    input_tokens = max(int(input_tokens or 0), 0)
    output_tokens = max(int(output_tokens or 0), 0)
    cached = min(max(int(cached_input_tokens or 0), 0), input_tokens)
    in_price = float(entry.get("input_per_1m", 0.0))
    cached_price = entry.get("cached_input_per_1m")
    if cached_price is None:
        cached_price = in_price
    out_price = float(entry.get("output_per_1m", 0.0))
    cost = ((input_tokens - cached) * in_price + cached * float(cached_price) + output_tokens * out_price) / 1000000.0
    return round(cost, 10)
