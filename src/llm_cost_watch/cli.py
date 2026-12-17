"""Command-line interface for llm-cost-watch."""
from __future__ import annotations

import argparse
import os
import sys
from typing import Any, Dict, List, Optional, Sequence

from . import __version__
from .estimate import estimate_tokens
from .logs import LogError, filter_records, load_records
from .pricing import PricingError, compute_cost, load_pricing
from .report import (
    GROUP_KEYS,
    aggregate,
    check_budget,
    dumps,
    fmt_int,
    fmt_usd,
    format_table,
    render_budget_table,
    render_report_table,
)

EXIT_OK = 0
EXIT_BUDGET_EXCEEDED = 1
EXIT_ERROR = 2


def _add_common_filters(p: argparse.ArgumentParser) -> None:
    p.add_argument("--since", metavar="YYYY-MM-DD", help="only include records on or after this date")
    p.add_argument("--until", metavar="YYYY-MM-DD", help="only include records on or before this date")
    p.add_argument("--model", help="only include records whose model contains this text")
    p.add_argument("--project", help="only include records for this project")
    p.add_argument("--provider", help="only include records for this provider")
    p.add_argument("--pricing", metavar="PATH", help="custom pricing JSON (overrides built-in prices)")
    p.add_argument("--json", action="store_true", help="output JSON instead of a table")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="llm-cost-watch",
        description="Track LLM token usage and cost from logs, estimate costs, and enforce budgets.",
    )
    parser.add_argument("-V", "--version", action="version", version="llm-cost-watch %s" % __version__)
    sub = parser.add_subparsers(dest="command", metavar="COMMAND")

    p_report = sub.add_parser("report", help="aggregate token usage and cost from log files")
    p_report.add_argument("logs", nargs="*", metavar="LOG", help="JSONL/CSV files, directories, or '-' for stdin")
    p_report.add_argument("--by", choices=GROUP_KEYS, default="model", help="grouping dimension (default: model)")
    _add_common_filters(p_report)

    p_budget = sub.add_parser("budget", help="check spend against budget thresholds (exit 1 when exceeded)")
    p_budget.add_argument("logs", nargs="*", metavar="LOG", help="JSONL/CSV files, directories, or '-' for stdin")
    p_budget.add_argument("--limit", type=float, metavar="USD", help="total budget for the selected records")
    p_budget.add_argument("--daily-limit", type=float, metavar="USD", help="budget per calendar day")
    p_budget.add_argument("--monthly-limit", type=float, metavar="USD", help="budget per calendar month")
    p_budget.add_argument("--warn-ratio", type=float, default=0.8, metavar="RATIO",
                          help="warn when spend reaches this fraction of a limit (default: 0.8)")
    _add_common_filters(p_budget)

    p_est = sub.add_parser("estimate", help="estimate tokens and cost for text, files or stdin")
    p_est.add_argument("files", nargs="*", metavar="FILE", help="text files, or '-' for stdin")
    p_est.add_argument("--text", help="text to estimate")
    p_est.add_argument("--model", action="append", default=[], metavar="MODEL",
                       help="model to price against (repeatable)")
    p_est.add_argument("--all", action="store_true", help="estimate for every model in the pricing table")
    p_est.add_argument("--output-tokens", type=int, default=0, metavar="N",
                       help="expected output tokens to include in the cost (default: 0)")
    p_est.add_argument("--pricing", metavar="PATH", help="custom pricing JSON")
    p_est.add_argument("--json", action="store_true", help="output JSON instead of a table")

    p_models = sub.add_parser("models", help="list the pricing table")
    p_models.add_argument("--provider", help="filter by provider (openai, anthropic, gemini, deepseek)")
    p_models.add_argument("--search", help="filter models whose name contains this text")
    p_models.add_argument("--pricing", metavar="PATH", help="custom pricing JSON")
    p_models.add_argument("--json", action="store_true", help="output JSON instead of a table")

    p_proxy = sub.add_parser("proxy", help="run a local HTTP proxy that logs token usage")
    p_proxy.add_argument("--host", default="127.0.0.1", help="listen host (default: 127.0.0.1)")
    p_proxy.add_argument("--port", type=int, default=8787, help="listen port (default: 8787)")
    p_proxy.add_argument("--log", default="usage.jsonl", metavar="PATH", help="JSONL log file (default: usage.jsonl)")
    p_proxy.add_argument("--upstream", default="https://api.openai.com",
                         help="default upstream base URL (default: https://api.openai.com)")
    p_proxy.add_argument("--project", default="default", help="project name written to the log")
    p_proxy.add_argument("--pricing", metavar="PATH", help="custom pricing JSON")
    p_proxy.add_argument("--timeout", type=float, default=600, help="upstream timeout in seconds (default: 600)")
    p_proxy.add_argument("--quiet", action="store_true", help="do not print per-request logs")
    return parser


def _err(msg: str) -> None:
    sys.stderr.write("llm-cost-watch: error: %s\n" % msg)


def _load(paths: List[str], pricing: Any):
    records, skipped = load_records(paths, pricing)
    return records, skipped


def cmd_report(args: argparse.Namespace) -> int:
    pricing = load_pricing(args.pricing)
    records, skipped = _load(args.logs, pricing)
    records = filter_records(records, args.since, args.until, args.model, args.project, args.provider)
    result = aggregate(records, args.by)
    result["skipped_records"] = skipped
    result["filters"] = {k: getattr(args, k) for k in ("since", "until", "model", "project", "provider")
                        if getattr(args, k)}
    if args.json:
        print(dumps(result))
    else:
        print(render_report_table(result))
        if skipped:
            sys.stderr.write("llm-cost-watch: note: skipped %d malformed record(s)\n" % skipped)
    return EXIT_OK


def cmd_budget(args: argparse.Namespace) -> int:
    if args.limit is None and args.daily_limit is None and args.monthly_limit is None:
        _err("budget requires at least one of --limit, --daily-limit, --monthly-limit")
        return EXIT_ERROR
    for name in ("limit", "daily_limit", "monthly_limit"):
        v = getattr(args, name)
        if v is not None and v < 0:
            _err("--%s must be >= 0" % name.replace("_", "-"))
            return EXIT_ERROR
    if not 0 <= args.warn_ratio <= 1:
        _err("--warn-ratio must be between 0 and 1")
        return EXIT_ERROR
    pricing = load_pricing(args.pricing)
    records, skipped = _load(args.logs, pricing)
    records = filter_records(records, args.since, args.until, args.model, args.project, args.provider)
    result = check_budget(records, args.limit, args.daily_limit, args.monthly_limit, args.warn_ratio)
    result["skipped_records"] = skipped
    if args.json:
        print(dumps(result))
    else:
        print(render_budget_table(result))
    return result["exit_code"]


def _read_inputs(args: argparse.Namespace) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    if args.text is not None:
        items.append({"source": "<text>", "text": args.text})
    for path in args.files:
        if path == "-":
            items.append({"source": "<stdin>", "text": sys.stdin.read()})
            continue
        try:
            with open(path, "r", encoding="utf-8") as fh:
                items.append({"source": path, "text": fh.read()})
        except OSError as exc:
            raise LogError("cannot read %s: %s" % (path, exc))
        except UnicodeDecodeError as exc:
            raise LogError("%s is not valid UTF-8 text: %s" % (path, exc))
    if not items and args.text is None and not args.files and not sys.stdin.isatty():
        items.append({"source": "<stdin>", "text": sys.stdin.read()})
    if not items:
        raise LogError("nothing to estimate: pass --text, file paths, or pipe text on stdin")
    return items


def cmd_estimate(args: argparse.Namespace) -> int:
    if args.output_tokens < 0:
        _err("--output-tokens must be >= 0")
        return EXIT_ERROR
    pricing = load_pricing(args.pricing)
    items = _read_inputs(args)
    for it in items:
        it["chars"] = len(it["text"])
        it["tokens"] = estimate_tokens(it["text"])
    total_tokens = sum(it["tokens"] for it in items)

    if args.all:
        models = [name for name, _ in pricing.list_models()]
    elif args.model:
        models = list(args.model)
    else:
        models = ["gpt-4o"]

    rows = []
    for m in models:
        found = pricing.lookup(m)
        in_cost = compute_cost(m, total_tokens, 0, 0, pricing)
        out_cost = compute_cost(m, 0, args.output_tokens, 0, pricing)
        rows.append({
            "model": m,
            "priced_as": found[0] if found else None,
            "provider": found[1].get("provider") if found else None,
            "input_tokens": total_tokens,
            "output_tokens": args.output_tokens,
            "input_cost_usd": in_cost,
            "output_cost_usd": out_cost,
            "total_cost_usd": None if in_cost is None else round(in_cost + (out_cost or 0.0), 10),
        })

    if args.json:
        print(dumps({
            "inputs": [{"source": it["source"], "chars": it["chars"], "estimated_tokens": it["tokens"]} for it in items],
            "total_estimated_tokens": total_tokens,
            "output_tokens": args.output_tokens,
            "estimates": rows,
        }))
        return EXIT_OK

    if len(items) > 1:
        print(format_table(["Input", "Chars", "Est. tokens"],
                           [[it["source"], fmt_int(it["chars"]), fmt_int(it["tokens"])] for it in items]
                           + [["TOTAL", fmt_int(sum(it["chars"] for it in items)), fmt_int(total_tokens)]],
                           ["left", "right", "right"]))
        print()
    else:
        print("Input: %s (%s chars)" % (items[0]["source"], fmt_int(items[0]["chars"])))
    print("Estimated input tokens: %s" % fmt_int(total_tokens))
    if args.output_tokens:
        print("Expected output tokens: %s" % fmt_int(args.output_tokens))
    print()
    print(format_table(
        ["Model", "Provider", "Input tokens", "Output tokens", "Input cost", "Output cost", "Total cost"],
        [[r["model"], r["provider"] or "unknown", fmt_int(r["input_tokens"]), fmt_int(r["output_tokens"]),
          fmt_usd(r["input_cost_usd"]) if r["input_cost_usd"] is not None else "n/a",
          fmt_usd(r["output_cost_usd"]) if r["output_cost_usd"] is not None else "n/a",
          fmt_usd(r["total_cost_usd"]) if r["total_cost_usd"] is not None else "n/a"] for r in rows],
        ["left", "left", "right", "right", "right", "right", "right"],
    ))
    return EXIT_OK


def cmd_models(args: argparse.Namespace) -> int:
    pricing = load_pricing(args.pricing)
    items = pricing.list_models(args.provider, args.search)
    if args.json:
        print(dumps({
            "currency": "USD",
            "unit": "per_1m_tokens",
            "sources": pricing.sources,
            "count": len(items),
            "models": [dict([("model", name)] + list(entry.items())) for name, entry in items],
        }))
        return EXIT_OK

    def price(v: Optional[float]) -> str:
        return "-" if v is None else ("%.4f" % v).rstrip("0").rstrip(".") if v < 0.01 else "%.2f" % v if v >= 1 or round(v, 2) == v else "%.4g" % v

    print(format_table(
        ["Model", "Provider", "Input $/1M", "Cached $/1M", "Output $/1M"],
        [[name, e.get("provider", "unknown"), price(e.get("input_per_1m")), price(e.get("cached_input_per_1m")),
          price(e.get("output_per_1m"))] for name, e in items],
        ["left", "left", "right", "right", "right"],
    ))
    print("\n%d model(s). Prices are USD per 1M tokens (approximate defaults; override with --pricing)." % len(items))
    return EXIT_OK


def cmd_proxy(args: argparse.Namespace) -> int:
    from .proxy import ProxyConfig, serve

    pricing = load_pricing(args.pricing)
    config = ProxyConfig(upstream=args.upstream, log_path=args.log, project=args.project, pricing=pricing,
                         timeout=args.timeout, quiet=args.quiet)

    def on_start(server: Any) -> None:
        host, port = server.server_address[:2]
        sys.stderr.write(
            "llm-cost-watch proxy listening on http://%s:%s -> %s (log: %s, project: %s)\n"
            "Route per request with header 'X-LLM-Upstream: <url>' or path prefix /openai /anthropic /gemini /deepseek.\n"
            % (host, port, args.upstream, args.log, args.project)
        )
        sys.stderr.flush()

    try:
        serve(args.host, args.port, config, on_start)
    except KeyboardInterrupt:
        sys.stderr.write("\nproxy stopped\n")
    except OSError as exc:
        _err("cannot start proxy on %s:%s: %s" % (args.host, args.port, exc))
        return EXIT_ERROR
    return EXIT_OK


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.command:
        parser.print_help()
        return EXIT_ERROR
    handlers = {
        "report": cmd_report,
        "budget": cmd_budget,
        "estimate": cmd_estimate,
        "models": cmd_models,
        "proxy": cmd_proxy,
    }
    try:
        return handlers[args.command](args)
    except (LogError, PricingError) as exc:
        _err(str(exc))
        return EXIT_ERROR
    except BrokenPipeError:  # pragma: no cover
        try:
            devnull = os.open(os.devnull, os.O_WRONLY)
            os.dup2(devnull, sys.stdout.fileno())
        except Exception:
            pass
        return EXIT_OK


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
