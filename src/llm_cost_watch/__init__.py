"""llm-cost-watch: track LLM token usage, cost and budgets (standard library only)."""
from __future__ import annotations

__version__ = "0.1.0"

from .estimate import estimate_tokens
from .logs import UsageRecord, filter_records, load_records
from .pricing import PricingTable, compute_cost, load_pricing
from .report import aggregate, check_budget
from .sdk import UsageLogger, extract_usage_from_response, record_usage

__all__ = [
    "__version__",
    "UsageLogger",
    "record_usage",
    "extract_usage_from_response",
    "UsageRecord",
    "load_records",
    "filter_records",
    "PricingTable",
    "load_pricing",
    "compute_cost",
    "aggregate",
    "check_budget",
    "estimate_tokens",
]
