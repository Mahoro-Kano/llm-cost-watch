"""Parsing of JSONL / CSV usage logs into normalized :class:`UsageRecord` objects."""
from __future__ import annotations

import csv
import io
import json
import os
import sys
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from typing import Any, Dict, Iterable, List, Optional, TextIO, Tuple

from .pricing import PricingTable, compute_cost, infer_provider, normalize_provider

SUPPORTED_EXTENSIONS = (".jsonl", ".ndjson", ".csv")

TIMESTAMP_KEYS = ("timestamp", "created_at", "created", "date", "time", "datetime", "ts", "time_iso")
PROVIDER_KEYS = ("provider", "vendor", "api_provider")
MODEL_KEYS = ("model", "model_name", "modelName", "model_id", "modelVersion")
INPUT_KEYS = (
    "input_tokens", "prompt_tokens", "input", "prompt", "promptTokenCount", "prompt_token_count",
    "inputTokens", "n_input_tokens", "tokens_in",
)
OUTPUT_KEYS = (
    "output_tokens", "completion_tokens", "output", "completion", "candidatesTokenCount",
    "candidates_token_count", "outputTokens", "n_output_tokens", "tokens_out",
)
CACHED_KEYS = (
    "cached_input_tokens", "cached_tokens", "prompt_cache_hit_tokens", "cache_read_input_tokens",
    "cachedContentTokenCount", "cached_content_token_count", "cached_prompt_tokens",
)
PROJECT_KEYS = ("project", "project_id", "project_name", "app", "application", "workspace")
COST_KEYS = ("cost_usd", "cost", "total_cost", "cost_in_usd", "usd")
REQUEST_ID_KEYS = ("request_id", "requestId", "id", "response_id")
METADATA_KEYS = ("metadata", "meta", "extra")


class LogError(Exception):
    """Raised for unreadable log inputs."""


@dataclass
class UsageRecord:
    timestamp: Optional[datetime] = None
    provider: str = "unknown"
    model: str = "unknown"
    input_tokens: int = 0
    output_tokens: int = 0
    cached_input_tokens: int = 0
    project: str = "default"
    cost_usd: Optional[float] = None
    cost_source: str = "computed"  # "logged" | "computed" | "unknown"
    request_id: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    source: Optional[str] = None

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    @property
    def day(self) -> Optional[str]:
        return self.timestamp.date().isoformat() if self.timestamp else None

    @property
    def month(self) -> Optional[str]:
        return self.timestamp.strftime("%Y-%m") if self.timestamp else None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "timestamp": self.timestamp.isoformat() if self.timestamp else None,
            "provider": self.provider,
            "model": self.model,
            "project": self.project,
            "input_tokens": self.input_tokens,
            "cached_input_tokens": self.cached_input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.total_tokens,
            "cost_usd": self.cost_usd,
            "cost_source": self.cost_source,
            "request_id": self.request_id,
            "metadata": self.metadata,
        }


def _first(d: Dict[str, Any], keys: Iterable[str]) -> Any:
    for k in keys:
        if k in d and d[k] not in (None, ""):
            return d[k]
    return None


def _to_int(value: Any) -> int:
    if value in (None, ""):
        return 0
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return 0


def _to_float(value: Any) -> Optional[float]:
    if value in (None, ""):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def parse_timestamp(value: Any) -> Optional[datetime]:
    """Parse ISO-8601 strings, epoch seconds/milliseconds or date-only strings.

    Aware datetimes (e.g. with ``Z`` or an offset) are converted to naive UTC so
    that daily/monthly grouping is deterministic across machines; naive values
    are kept as-is.
    """
    if value in (None, ""):
        return None
    if isinstance(value, datetime):
        dt = value
    elif isinstance(value, date):
        dt = datetime(value.year, value.month, value.day)
    elif isinstance(value, (int, float)) or (isinstance(value, str) and value.strip().replace(".", "", 1).isdigit()):
        num = float(value)
        if num > 1e12:
            num /= 1000.0
        dt = datetime.fromtimestamp(num, tz=timezone.utc)
    else:
        s = str(value).strip()
        if s.endswith("Z") or s.endswith("z"):
            s = s[:-1] + "+00:00"
        s = s.replace(" ", "T", 1) if " " in s and "T" not in s else s
        try:
            dt = datetime.fromisoformat(s)
        except ValueError:
            for fmt in ("%Y/%m/%d", "%Y-%m-%d", "%d/%m/%Y", "%Y-%m-%dT%H:%M:%S%z"):
                try:
                    dt = datetime.strptime(s, fmt)
                    break
                except ValueError:
                    continue
            else:
                return None
    if dt.tzinfo is not None:
        dt = dt.astimezone(timezone.utc).replace(tzinfo=None)
    return dt


def _maybe_json(value: Any) -> Any:
    if isinstance(value, str):
        s = value.strip()
        if s.startswith("{") or s.startswith("["):
            try:
                return json.loads(s)
            except ValueError:
                return value
    return value


def normalize_record(
    raw: Dict[str, Any],
    pricing: Optional[PricingTable] = None,
    source: Optional[str] = None,
) -> UsageRecord:
    """Convert a raw log dict (with possibly nested ``usage``) to a UsageRecord."""
    if not isinstance(raw, dict):
        raise ValueError("record is not an object")
    flat: Dict[str, Any] = dict(raw)
    # Merge nested usage objects (do not override explicit top-level fields).
    for nested_key in ("usage", "usageMetadata", "usage_metadata", "token_usage"):
        nested = _maybe_json(raw.get(nested_key))
        if isinstance(nested, dict):
            for k, v in nested.items():
                flat.setdefault(k, v)

    model = _first(flat, MODEL_KEYS)
    model = str(model).strip() if model is not None else "unknown"
    provider = _first(flat, PROVIDER_KEYS)
    provider = normalize_provider(provider) if provider else infer_provider(model)

    input_tokens = _to_int(_first(flat, INPUT_KEYS))
    output_tokens = _to_int(_first(flat, OUTPUT_KEYS))
    cached = _first(flat, CACHED_KEYS)
    if cached is None:
        details = _maybe_json(flat.get("prompt_tokens_details") or flat.get("input_tokens_details"))
        if isinstance(details, dict):
            cached = details.get("cached_tokens")
    cached_tokens = _to_int(cached)

    # Anthropic style: input_tokens excludes cache reads / writes.
    if "input_tokens" in flat and ("cache_read_input_tokens" in flat or "cache_creation_input_tokens" in flat) \
            and str(flat.get("_normalized", "")).lower() not in ("1", "true", "yes"):
        cache_read = _to_int(flat.get("cache_read_input_tokens"))
        cache_write = _to_int(flat.get("cache_creation_input_tokens"))
        if "cached_input_tokens" not in flat:
            cached_tokens = cache_read
            input_tokens = input_tokens + cache_read + cache_write

    project = _first(flat, PROJECT_KEYS)
    cost = _to_float(_first(flat, COST_KEYS))
    metadata = _maybe_json(_first(flat, METADATA_KEYS))
    if not isinstance(metadata, dict):
        metadata = {} if metadata is None else {"value": metadata}
    request_id = _first(flat, REQUEST_ID_KEYS)

    rec = UsageRecord(
        timestamp=parse_timestamp(_first(flat, TIMESTAMP_KEYS)),
        provider=provider,
        model=model,
        input_tokens=max(input_tokens, 0),
        output_tokens=max(output_tokens, 0),
        cached_input_tokens=max(cached_tokens, 0),
        project=str(project) if project is not None else "default",
        request_id=str(request_id) if request_id is not None else None,
        metadata=metadata,
        source=source,
    )
    if cost is not None:
        rec.cost_usd = cost
        rec.cost_source = "logged"
    else:
        computed = compute_cost(rec.model, rec.input_tokens, rec.output_tokens, rec.cached_input_tokens, pricing)
        if computed is None:
            rec.cost_usd = 0.0
            rec.cost_source = "unknown"
        else:
            rec.cost_usd = computed
            rec.cost_source = "computed"
    return rec


def _warn(msg: str, stream: Optional[TextIO]) -> None:
    if stream is not None:
        stream.write("llm-cost-watch: warning: %s\n" % msg)


def parse_jsonl(
    text: str,
    pricing: Optional[PricingTable] = None,
    source: Optional[str] = None,
    warn_stream: Optional[TextIO] = sys.stderr,
) -> Tuple[List[UsageRecord], int]:
    records: List[UsageRecord] = []
    skipped = 0
    label = source or "<stdin>"
    stripped = text.lstrip()
    if stripped.startswith("[") :
        # A whole JSON array file is accepted as well.
        try:
            data = json.loads(stripped)
        except ValueError as exc:
            _warn("%s: invalid JSON array (%s)" % (label, exc), warn_stream)
            return [], 1
        for i, item in enumerate(data if isinstance(data, list) else []):
            try:
                records.append(normalize_record(item, pricing, source))
            except (ValueError, TypeError):
                skipped += 1
                _warn("%s: skipping invalid record #%d" % (label, i + 1), warn_stream)
        return records, skipped
    for lineno, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
            if not isinstance(obj, dict):
                raise ValueError("not an object")
            records.append(normalize_record(obj, pricing, source))
        except (ValueError, TypeError) as exc:
            skipped += 1
            _warn("%s:%d: skipping malformed line (%s)" % (label, lineno, exc), warn_stream)
    return records, skipped


def parse_csv(
    text: str,
    pricing: Optional[PricingTable] = None,
    source: Optional[str] = None,
    warn_stream: Optional[TextIO] = sys.stderr,
) -> Tuple[List[UsageRecord], int]:
    records: List[UsageRecord] = []
    skipped = 0
    label = source or "<stdin>"
    reader = csv.DictReader(io.StringIO(text))
    if reader.fieldnames is None:
        return [], 0
    for row in reader:
        lineno = reader.line_num
        if not any((v or "").strip() for v in row.values() if isinstance(v, str)):
            continue
        clean = {(k.strip() if isinstance(k, str) else k): v for k, v in row.items() if k is not None}
        if None in row or any(v is None for k, v in row.items() if k is not None):
            skipped += 1
            _warn("%s:%d: skipping malformed CSV row" % (label, lineno), warn_stream)
            continue
        try:
            records.append(normalize_record(clean, pricing, source))
        except (ValueError, TypeError) as exc:
            skipped += 1
            _warn("%s:%d: skipping malformed CSV row (%s)" % (label, lineno, exc), warn_stream)
    return records, skipped


def _detect_format(path: str, text: str) -> str:
    lower = path.lower()
    if lower.endswith(".csv"):
        return "csv"
    if lower.endswith((".jsonl", ".ndjson", ".json")):
        return "jsonl"
    s = text.lstrip()
    return "jsonl" if s.startswith(("{", "[")) else "csv"


def expand_paths(paths: Iterable[str]) -> List[str]:
    """Expand directories into contained log files. ``-`` is kept for stdin."""
    out: List[str] = []
    for p in paths:
        if p == "-":
            out.append(p)
        elif os.path.isdir(p):
            found = []
            for root, dirs, files in os.walk(p):
                dirs.sort()
                for name in sorted(files):
                    if name.lower().endswith(SUPPORTED_EXTENSIONS):
                        found.append(os.path.join(root, name))
            if not found:
                raise LogError("no .jsonl/.csv log files found in directory %s" % p)
            out.extend(found)
        elif os.path.exists(p):
            out.append(p)
        else:
            raise LogError("log path not found: %s" % p)
    return out


def load_records(
    paths: Iterable[str],
    pricing: Optional[PricingTable] = None,
    stdin: Optional[TextIO] = None,
    warn_stream: Optional[TextIO] = sys.stderr,
) -> Tuple[List[UsageRecord], int]:
    """Load records from files, directories or ``-`` (stdin)."""
    paths = list(paths)
    if not paths:
        paths = ["-"]
    records: List[UsageRecord] = []
    skipped = 0
    for path in expand_paths(paths):
        if path == "-":
            text = (stdin or sys.stdin).read()
            fmt = _detect_format("", text)
            source = None
        else:
            try:
                with open(path, "r", encoding="utf-8-sig", newline="") as fh:
                    text = fh.read()
            except OSError as exc:
                raise LogError("cannot read %s: %s" % (path, exc))
            except UnicodeDecodeError as exc:
                raise LogError("%s is not valid UTF-8: %s" % (path, exc))
            fmt = _detect_format(path, text)
            source = path
        parser = parse_csv if fmt == "csv" else parse_jsonl
        recs, sk = parser(text, pricing, source, warn_stream)
        records.extend(recs)
        skipped += sk
    return records, skipped


def _parse_bound(value: Optional[str], end: bool = False) -> Optional[datetime]:
    if not value:
        return None
    dt = parse_timestamp(value)
    if dt is None:
        raise LogError("invalid date %r, expected YYYY-MM-DD" % value)
    if end and len(str(value).strip()) <= 10:
        dt = dt.replace(hour=23, minute=59, second=59, microsecond=999999)
    return dt


def filter_records(
    records: Iterable[UsageRecord],
    since: Optional[str] = None,
    until: Optional[str] = None,
    model: Optional[str] = None,
    project: Optional[str] = None,
    provider: Optional[str] = None,
) -> List[UsageRecord]:
    start = _parse_bound(since)
    end = _parse_bound(until, end=True)
    out = []
    model_l = model.lower() if model else None
    provider_n = normalize_provider(provider) if provider else None
    for r in records:
        if start or end:
            if r.timestamp is None:
                continue
            if start and r.timestamp < start:
                continue
            if end and r.timestamp > end:
                continue
        if model_l and model_l not in r.model.lower():
            continue
        if project and r.project != project:
            continue
        if provider_n and r.provider != provider_n:
            continue
        out.append(r)
    return out
