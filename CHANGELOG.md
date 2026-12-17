# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-12-17

### Added

- `report` command: aggregate token usage and cost by model, project, date or provider, with table and `--json` output.
- `budget` command: total, daily and monthly budget checks with `--warn-ratio`; exit code 1 when exceeded.
- `estimate` command: heuristic token and cost estimation for text, files and stdin (English and CJK), for one, several or all models.
- `models` command: list the pricing table with `--provider`, `--search`, `--pricing` and `--json`.
- `proxy` command: local HTTP proxy that forwards OpenAI/Anthropic/Gemini/DeepSeek requests and logs usage (JSON and SSE) to JSONL.
- JSONL/CSV log parsing with flexible field names, directory input, stdin, and date/model/project/provider filters.
- Built-in pricing table with dated-snapshot prefix matching and custom JSON overrides (`--pricing` or `LLM_COST_WATCH_PRICING`).
- Python SDK: `UsageLogger`, `record_usage` and `extract_usage_from_response`.
- Examples, unit test suite, GitHub Actions CI, and English/Chinese documentation.
