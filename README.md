# llm-cost-watch

[中文文档](README_ZH.md)

**llm-cost-watch** is a zero-dependency Python CLI (and tiny SDK) for tracking LLM **token usage and cost**, estimating the cost of prompts, and **enforcing budgets** with CI/Cron-friendly exit codes.

- Pure Python **3.9+**, standard library only — no runtime dependencies.
- Parses **JSONL** and **CSV** usage logs, including raw OpenAI, Anthropic, Gemini and DeepSeek response shapes.
- Records usage via a lightweight local **HTTP proxy** or the **Python SDK**.
- Built-in pricing table for mainstream OpenAI, Anthropic, Gemini and DeepSeek models, overridable with a custom JSON file.

## Features

| Command | Purpose |
| --- | --- |
| `report` | Aggregate tokens and cost by model, project, date or provider (table or `--json`). |
| `budget` | Check spend against total / daily / monthly limits. Exit code `1` when exceeded, `0` otherwise (warnings included). |
| `estimate` | Estimate tokens and cost for text, files or stdin, for one or more models. |
| `models` | List the pricing table, optionally filtered by provider or name. |
| `proxy` | Run a local HTTP proxy that forwards requests and logs token usage to JSONL. |

## Installation

From source:

```bash
git clone https://github.com/Mahoro-Kano/llm-cost-watch.git
cd llm-cost-watch
pip install .
llm-cost-watch --version
```

Or run without installing:

```bash
PYTHONPATH=src python3 -m llm_cost_watch --help
```

## Quick start

```bash
# List known model prices
llm-cost-watch models

# Cost report for the example logs (a directory loads all .jsonl/.csv files in it)
llm-cost-watch report examples/
llm-cost-watch report examples/usage.jsonl examples/usage.csv --by project
llm-cost-watch report examples/ --by date --json

# Budget check: exits 0 when within budget, 1 when exceeded
llm-cost-watch budget examples/ --limit 10
llm-cost-watch budget examples/ --limit 0.001; echo $?   # -> 1

# Estimate tokens/cost of a prompt
llm-cost-watch estimate examples/sample_prompt.txt --model gpt-4o --model claude-sonnet-4 --output-tokens 300
```

## Input log formats

Each line of a JSONL file (or each CSV row) is one request. Field names are detected flexibly:

| Field | Accepted keys |
| --- | --- |
| Timestamp | `timestamp`, `created_at`, `date`, `time`, ... (ISO-8601, `Z`/offset, epoch seconds or ms) |
| Model | `model`, `model_name`, `modelVersion` |
| Provider | `provider` (otherwise inferred from the model name) |
| Input tokens | `input_tokens`, `prompt_tokens`, `promptTokenCount`, nested `usage` / `usageMetadata` |
| Output tokens | `output_tokens`, `completion_tokens`, `candidatesTokenCount` |
| Cached input | `cached_input_tokens`, `prompt_tokens_details.cached_tokens`, `cache_read_input_tokens`, `prompt_cache_hit_tokens`, `cachedContentTokenCount` |
| Project | `project`, `app`, `workspace` (default: `default`) |
| Cost | `cost_usd`, `cost` — if present it is used as-is; otherwise cost is computed from the pricing table |

Notes:

- For Anthropic-style records, `input_tokens` excludes cached tokens, so `cache_read_input_tokens` and `cache_creation_input_tokens` are added to the input total. Records written by llm-cost-watch itself carry `"_normalized": true` and are not adjusted again.
- Cached input tokens are treated as a subset of input tokens and billed at the cached-input price when known.
- Malformed lines are skipped with a warning on stderr.
- Timestamps with a timezone are converted to UTC before grouping by day/month.

## CLI reference

Common options for `report` and `budget`: `--since YYYY-MM-DD`, `--until YYYY-MM-DD`, `--model TEXT`, `--project NAME`, `--provider NAME`, `--pricing PATH`, `--json`. Log arguments may be files, directories, or `-` for stdin.

### `report`

```bash
llm-cost-watch report LOG... [--by model|project|date|provider] [filters] [--json]
```

### `budget`

```bash
llm-cost-watch budget LOG... [--limit USD] [--daily-limit USD] [--monthly-limit USD] [--warn-ratio 0.8] [filters] [--json]
```

At least one limit is required. Status per check: `OK`, `WARNING` (spend ≥ `warn-ratio` × limit) or `EXCEEDED` (spend > limit).

Exit codes: `0` OK or WARNING, `1` EXCEEDED, `2` usage/input error.

### `estimate`

```bash
llm-cost-watch estimate [FILE...|-] [--text TEXT] [--model MODEL ...] [--all] [--output-tokens N] [--pricing PATH] [--json]
```

Token counts are heuristic estimates (English/code ≈ 4 characters per token, CJK ≈ 1 token per character) and are not a substitute for the provider's tokenizer. The default model is `gpt-4o`.

### `models`

```bash
llm-cost-watch models [--provider openai|anthropic|gemini|deepseek] [--search TEXT] [--pricing PATH] [--json]
```

### `proxy`

```bash
llm-cost-watch proxy [--host 127.0.0.1] [--port 8787] [--log usage.jsonl] [--upstream https://api.openai.com] [--project NAME] [--pricing PATH] [--quiet]
```

Point your SDK's base URL at the proxy, e.g. OpenAI `base_url="http://127.0.0.1:8787/v1"`. Routing:

- Requests go to `--upstream` by default.
- A path prefix `/openai`, `/anthropic`, `/gemini` (or `/google`) or `/deepseek` selects that provider's public API and is stripped before forwarding.
- The `X-LLM-Upstream: <base-url>` header overrides the upstream per request (useful for gateways or local servers).
- The `X-LLM-Project: <name>` header sets the project written to the log.

JSON and SSE streaming responses with usage data are logged; error responses are forwarded but not logged. The proxy forwards your API credentials upstream and does not store them; bind it to localhost only.

## Custom pricing

Pass `--pricing custom_pricing.json` or set `LLM_COST_WATCH_PRICING`. Prices are USD per 1,000,000 tokens. Overrides are merged into the built-in table, so you can override a single field.

```json
{
  "currency": "USD",
  "models": {
    "gpt-4o": {"provider": "openai", "input_per_1m": 2.0, "cached_input_per_1m": 1.0, "output_per_1m": 8.0},
    "my-local-llm": {"provider": "local", "input_per_1m": 0.05, "output_per_1m": 0.1},
    "deepseek-chat": {"output_per_1m": 0.9}
  }
}
```

A flat object mapping model names to entries is also accepted. Aliases: `input`/`prompt`, `output`/`completion`, `cached_input`/`cache_read`. Dated snapshots such as `gpt-4o-2024-08-06` match the longest known model prefix (`gpt-4o`).

Built-in prices are approximate public list prices; verify them with your provider.

## Python SDK

```python
from llm_cost_watch import UsageLogger, record_usage

logger = UsageLogger("usage.jsonl", project="chatbot")

response = client.chat.completions.create(...)   # OpenAI, or any supported provider
logger.log_response(response)                    # provider/model/usage detected automatically
logger.log_response(response, provider="anthropic")

logger.log(model="deepseek-chat", input_tokens=1200, output_tokens=300, cached_input_tokens=800)

record_usage(model="gpt-4o", input_tokens=100, output_tokens=20, project="demo")
```

`extract_usage_from_response(payload)` returns normalized usage for OpenAI, Anthropic, Gemini and DeepSeek responses (dicts, JSON strings or SDK objects). The default log path can be set with `LLM_COST_WATCH_LOG`.

## Budget alerts in CI / Cron

GitHub Actions:

```yaml
- name: Check LLM budget
  run: |
    llm-cost-watch budget usage.jsonl --monthly-limit 50 --warn-ratio 0.8
```

Cron (email/notify on failure):

```cron
0 9 * * * cd /srv/llm && llm-cost-watch budget usage.jsonl --daily-limit 5 || echo "LLM budget exceeded" | mail -s "LLM budget alert" ops@example.com
```

Machine-readable output:

```bash
llm-cost-watch budget usage.jsonl --limit 20 --json
```

## Development

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
python3 -m build   # optional, requires the 'build' package
```

See [CONTRIBUTING.md](CONTRIBUTING.md) and [CHANGELOG.md](CHANGELOG.md).

## License

[MIT](LICENSE) © 2026 llm-cost-watch contributors
