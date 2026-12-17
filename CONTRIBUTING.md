# Contributing to llm-cost-watch

Thanks for your interest in contributing!

## Development setup

```bash
git clone https://github.com/Mahoro-Kano/llm-cost-watch.git
cd llm-cost-watch
python3 -m venv .venv && . .venv/bin/activate
PYTHONPATH=src python3 -m llm_cost_watch --help
```

The project targets Python 3.9+ and must stay **dependency-free at runtime** (standard library only).

## Running tests

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

All tests must pass on Python 3.9 through 3.13. Please add tests for bug fixes and new features.

## Guidelines

- Keep the CLI backwards compatible where possible; document changes in `CHANGELOG.md`.
- When adding or updating model prices, note the source and keep prices in USD per 1M tokens.
- Avoid Python syntax or standard-library APIs newer than 3.9 (use `from __future__ import annotations` for modern type hints).
- Keep user-facing output stable; prefer adding fields to JSON output over renaming them.

## Pull requests

1. Fork the repository and create a feature branch.
2. Make your change with tests and documentation updates (README.md / README_ZH.md).
3. Run the test suite.
4. Open a pull request describing the change and motivation.

## Reporting issues

Please include the command you ran, the Python version, a minimal sample log (with secrets removed), and the expected vs. actual output.
