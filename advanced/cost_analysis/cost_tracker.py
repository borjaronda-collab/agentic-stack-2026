"""
API cost tracker for LLM usage.
Tracks costs per model, session, and time window with reporting and budgeting.
"""
from __future__ import annotations

import csv
import io
import logging
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

from advanced.cost_analysis.token_counter import TokenCount

logger = logging.getLogger(__name__)


# Pricing in USD per 1M tokens (as of mid-2025 — update as needed)
MODEL_PRICING: dict[str, dict[str, float]] = {
    "gpt-4o": {"input": 2.50, "output": 10.00},
    "gpt-4o-mini": {"input": 0.15, "output": 0.60},
    "gpt-4-turbo": {"input": 10.00, "output": 30.00},
    "gpt-4": {"input": 30.00, "output": 60.00},
    "gpt-3.5-turbo": {"input": 0.50, "output": 1.50},
    "claude-3-5-sonnet-20241022": {"input": 3.00, "output": 15.00},
    "claude-3-5-haiku-20241022": {"input": 0.80, "output": 4.00},
    "claude-3-opus-20240229": {"input": 15.00, "output": 75.00},
    "gemini-1.5-pro": {"input": 1.25, "output": 5.00},
    "gemini-1.5-flash": {"input": 0.075, "output": 0.30},
    "o1-preview": {"input": 15.00, "output": 60.00},
    "o1-mini": {"input": 3.00, "output": 12.00},
}


@dataclass
class CostRecord:
    """Single cost entry."""

    timestamp: float
    model: str
    session_id: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    cost_usd: float
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "timestamp": self.timestamp,
            "model": self.model,
            "session_id": self.session_id,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "cost_usd": round(self.cost_usd, 6),
        }


@dataclass
class BudgetAlert:
    """Budget threshold exceeded alert."""

    session_id: str | None
    current_spend: float
    budget_limit: float
    message: str


class CostTracker:
    """
    Multi-session LLM API cost tracker with budgeting and reporting.

    Usage:
        tracker = CostTracker(budget_usd=10.0)

        count = token_counter.count("gpt-4o", prompt=messages, completion=response)
        tracker.record(count, session_id="session-123")

        print(tracker.summary())
        tracker.export_csv("costs.csv")
    """

    def __init__(
        self,
        budget_usd: float | None = None,
        alert_callback: Any | None = None,
    ) -> None:
        self._budget = budget_usd
        self._alert_callback = alert_callback
        self._records: list[CostRecord] = []
        self._session_costs: dict[str, float] = defaultdict(float)
        self._model_costs: dict[str, float] = defaultdict(float)
        self._total_cost: float = 0.0

    @staticmethod
    def calculate_cost(model: str, prompt_tokens: int, completion_tokens: int) -> float:
        """Calculate cost in USD for a model invocation."""
        pricing = MODEL_PRICING.get(model)
        if not pricing:
            logger.warning("Unknown model '%s', using gpt-4o pricing as fallback", model)
            pricing = MODEL_PRICING["gpt-4o"]
        input_cost = (prompt_tokens / 1_000_000) * pricing["input"]
        output_cost = (completion_tokens / 1_000_000) * pricing["output"]
        return input_cost + output_cost

    def record(
        self,
        token_count: TokenCount,
        session_id: str = "default",
        metadata: dict[str, Any] | None = None,
    ) -> CostRecord:
        """Record a token usage and compute its cost."""
        cost = self.calculate_cost(
            token_count.model,
            token_count.prompt_tokens,
            token_count.completion_tokens,
        )
        record = CostRecord(
            timestamp=time.time(),
            model=token_count.model,
            session_id=session_id,
            prompt_tokens=token_count.prompt_tokens,
            completion_tokens=token_count.completion_tokens,
            total_tokens=token_count.total_tokens,
            cost_usd=cost,
            metadata=metadata or {},
        )
        self._records.append(record)
        self._session_costs[session_id] += cost
        self._model_costs[token_count.model] += cost
        self._total_cost += cost

        self._check_budget(session_id)
        logger.debug(
            "Recorded cost $%.6f for %s (session=%s, tokens=%d)",
            cost, token_count.model, session_id, token_count.total_tokens,
        )
        return record

    def _check_budget(self, session_id: str) -> None:
        if self._budget is None:
            return
        if self._total_cost > self._budget:
            alert = BudgetAlert(
                session_id=session_id,
                current_spend=self._total_cost,
                budget_limit=self._budget,
                message=f"Budget exceeded: ${self._total_cost:.4f} > ${self._budget:.2f}",
            )
            logger.warning(alert.message)
            if self._alert_callback:
                self._alert_callback(alert)

    def summary(self) -> dict[str, Any]:
        """Return a cost summary report."""
        if not self._records:
            return {"total_cost_usd": 0.0, "total_tokens": 0, "records": 0}

        total_tokens = sum(r.total_tokens for r in self._records)
        return {
            "total_cost_usd": round(self._total_cost, 6),
            "total_tokens": total_tokens,
            "records": len(self._records),
            "budget_usd": self._budget,
            "budget_remaining_usd": (
                round(self._budget - self._total_cost, 6) if self._budget else None
            ),
            "by_model": {
                model: round(cost, 6)
                for model, cost in sorted(
                    self._model_costs.items(), key=lambda x: -x[1]
                )
            },
            "by_session": {
                sid: round(cost, 6)
                for sid, cost in sorted(
                    self._session_costs.items(), key=lambda x: -x[1]
                )
            },
        }

    def session_summary(self, session_id: str) -> dict[str, Any]:
        """Summary for a single session."""
        records = [r for r in self._records if r.session_id == session_id]
        total_cost = sum(r.cost_usd for r in records)
        return {
            "session_id": session_id,
            "total_cost_usd": round(total_cost, 6),
            "total_tokens": sum(r.total_tokens for r in records),
            "requests": len(records),
            "models": list({r.model for r in records}),
        }

    def export_csv(self, path: str | None = None) -> str:
        """Export all cost records to CSV. Returns CSV string if path is None."""
        output = io.StringIO()
        fieldnames = [
            "timestamp", "model", "session_id",
            "prompt_tokens", "completion_tokens", "total_tokens", "cost_usd",
        ]
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        for record in self._records:
            writer.writerow({k: record.to_dict()[k] for k in fieldnames})
        csv_str = output.getvalue()
        if path:
            with open(path, "w") as f:
                f.write(csv_str)
            logger.info("Exported %d records to %s", len(self._records), path)
        return csv_str

    def reset(self) -> None:
        """Clear all recorded costs."""
        self._records.clear()
        self._session_costs.clear()
        self._model_costs.clear()
        self._total_cost = 0.0
