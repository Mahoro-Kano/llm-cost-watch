"""Aggregation and rendering helpers for reports and budgets."""
from __future__ import annotations

import json
import unicodedata
from typing import Any, Dict, Iterable, List, Optional, Sequence

from .logs import UsageRecord

GROUP_KEYS = ("model", "project", "date", "provider")


def _group_value(rec: UsageRecord, by: str) -> str:
    if by == "model":
        return rec.model
    if by == "project":
        return rec.project
    if by == "provider":
        return rec.provider
    if by == "date":
        return rec.day or "unknown"
    raise ValueError("unsupported group key: %s" % by)


def _empty_bucket(name: Optional[str] = None) -> Dict[str, Any]:
    b: Dict[str, Any] = {
        "requests": 0,
        "input_tokens": 0,
        "cached_input_tokens": 0,
        "output_tokens": 0,
        "total_tokens": 0,
        "cost_usd": 0.0,
        "unknown_cost_requests": 0,
    }
    if name is not None:
        b = dict([("group", name)] + list(b.items()))
    return b


def _add(bucket: Dict[str, Any], rec: UsageRecord) -> None:
    bucket["requests"] += 1
    bucket["input_tokens"] += rec.input_tokens
    bucket["cached_input_tokens"] += rec.cached_input_tokens
    bucket["output_tokens"] += rec.output_tokens
    bucket["total_tokens"] += rec.total_tokens
    bucket["cost_usd"] += rec.cost_usd or 0.0
    if rec.cost_source == "unknown":
        bucket["unknown_cost_requests"] += 1


def aggregate(records: Iterable[UsageRecord], by: str = "model") -> Dict[str, Any]:
    if by not in GROUP_KEYS:
        raise ValueError("--by must be one of: %s" % ", ".join(GROUP_KEYS))
    totals = _empty_bucket()
    groups: Dict[str, Dict[str, Any]] = {}
    for rec in records:
        _add(totals, rec)
        key = _group_value(rec, by)
        if key not in groups:
            groups[key] = _empty_bucket(key)
        _add(groups[key], rec)
    rows = list(groups.values())
    if by == "date":
        rows.sort(key=lambda r: r["group"])
    else:
        rows.sort(key=lambda r: (-r["cost_usd"], -r["total_tokens"], r["group"]))
    for b in rows + [totals]:
        b["cost_usd"] = round(b["cost_usd"], 8)
    return {"by": by, "totals": totals, "groups": rows}


# ---------------------------------------------------------------- tables
def display_width(s: str) -> int:
    return sum(2 if unicodedata.east_asian_width(c) in ("W", "F") else 1 for c in s)


def _pad(s: str, width: int, align: str) -> int:
    return width - display_width(s)


def format_table(headers: Sequence[str], rows: Sequence[Sequence[Any]], aligns: Optional[Sequence[str]] = None) -> str:
    str_rows = [[("" if c is None else str(c)) for c in row] for row in rows]
    aligns = list(aligns or ["left"] * len(headers))
    widths = [display_width(h) for h in headers]
    for row in str_rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], display_width(cell))

    def fmt_row(cells: Sequence[str]) -> str:
        out = []
        for i, cell in enumerate(cells):
            pad = " " * max(widths[i] - display_width(cell), 0)
            out.append(pad + cell if aligns[i] == "right" else cell + pad)
        return "  ".join(out).rstrip()

    lines = [fmt_row(list(headers)), "  ".join("-" * w for w in widths)]
    lines.extend(fmt_row(r) for r in str_rows)
    return "\n".join(lines)


def fmt_int(n: Any) -> str:
    return "{:,}".format(int(n or 0))


def fmt_usd(x: Any) -> str:
    x = float(x or 0.0)
    if x != 0 and abs(x) < 0.0001:
        return "$%.8f" % x
    return "$%.6f" % x if abs(x) < 1 else "$%.4f" % x


def render_report_table(report: Dict[str, Any]) -> str:
    by = report["by"]
    headers = [by.capitalize(), "Requests", "Input", "Cached", "Output", "Total tokens", "Cost (USD)"]
    rows = []
    for g in report["groups"]:
        rows.append([g["group"], fmt_int(g["requests"]), fmt_int(g["input_tokens"]), fmt_int(g["cached_input_tokens"]),
                     fmt_int(g["output_tokens"]), fmt_int(g["total_tokens"]), fmt_usd(g["cost_usd"])])
    t = report["totals"]
    rows.append(["TOTAL", fmt_int(t["requests"]), fmt_int(t["input_tokens"]), fmt_int(t["cached_input_tokens"]),
                 fmt_int(t["output_tokens"]), fmt_int(t["total_tokens"]), fmt_usd(t["cost_usd"])])
    text = format_table(headers, rows, ["left"] + ["right"] * 6)
    if t.get("unknown_cost_requests"):
        text += "\n\nNote: %d request(s) used models without known pricing; their cost is counted as $0. " \
                "Add prices with --pricing." % t["unknown_cost_requests"]
    return text


def dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=2)


# ---------------------------------------------------------------- budget
def _status(spent: float, limit: float, warn_ratio: float) -> str:
    if spent > limit:
        return "EXCEEDED"
    if limit > 0 and spent >= warn_ratio * limit:
        return "WARNING"
    if limit <= 0 and spent > 0:
        return "EXCEEDED"
    return "OK"


def _check(scope: str, period: Optional[str], spent: float, limit: float, warn_ratio: float) -> Dict[str, Any]:
    return {
        "scope": scope,
        "period": period,
        "spent_usd": round(spent, 8),
        "limit_usd": limit,
        "ratio": round(spent / limit, 6) if limit > 0 else None,
        "status": _status(spent, limit, warn_ratio),
    }


def check_budget(
    records: List[UsageRecord],
    limit: Optional[float] = None,
    daily_limit: Optional[float] = None,
    monthly_limit: Optional[float] = None,
    warn_ratio: float = 0.8,
) -> Dict[str, Any]:
    checks: List[Dict[str, Any]] = []
    total = sum(r.cost_usd or 0.0 for r in records)
    if limit is not None:
        checks.append(_check("total", None, total, limit, warn_ratio))
    if daily_limit is not None:
        by_day: Dict[str, float] = {}
        for r in records:
            k = r.day or "unknown"
            by_day[k] = by_day.get(k, 0.0) + (r.cost_usd or 0.0)
        for day in sorted(by_day):
            checks.append(_check("daily", day, by_day[day], daily_limit, warn_ratio))
        if not by_day:
            checks.append(_check("daily", None, 0.0, daily_limit, warn_ratio))
    if monthly_limit is not None:
        by_month: Dict[str, float] = {}
        for r in records:
            k = r.month or "unknown"
            by_month[k] = by_month.get(k, 0.0) + (r.cost_usd or 0.0)
        for month in sorted(by_month):
            checks.append(_check("monthly", month, by_month[month], monthly_limit, warn_ratio))
        if not by_month:
            checks.append(_check("monthly", None, 0.0, monthly_limit, warn_ratio))
    statuses = [c["status"] for c in checks]
    if "EXCEEDED" in statuses:
        overall = "EXCEEDED"
    elif "WARNING" in statuses:
        overall = "WARNING"
    else:
        overall = "OK"
    return {
        "status": overall,
        "exit_code": 1 if overall == "EXCEEDED" else 0,
        "warn_ratio": warn_ratio,
        "requests": len(records),
        "total_cost_usd": round(total, 8),
        "checks": checks,
    }


def render_budget_table(result: Dict[str, Any]) -> str:
    headers = ["Scope", "Period", "Spent (USD)", "Limit (USD)", "Used", "Status"]
    rows = []
    for c in result["checks"]:
        used = "%.1f%%" % (c["ratio"] * 100) if c["ratio"] is not None else "-"
        rows.append([c["scope"], c["period"] or "all", fmt_usd(c["spent_usd"]), fmt_usd(c["limit_usd"]), used, c["status"]])
    text = format_table(headers, rows, ["left", "left", "right", "right", "right", "left"])
    text += "\n\nBudget status: %s (requests: %s, total cost: %s)" % (
        result["status"], fmt_int(result["requests"]), fmt_usd(result["total_cost_usd"]))
    return text
