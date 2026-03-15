"""
Latency analyzer for AI agent endpoints.
Collects latency samples, detects anomalies, and generates statistical reports.
"""
from __future__ import annotations

import logging
import math
import statistics
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class LatencyBucket:
    """A histogram bucket for latency distribution."""

    lower_ms: float
    upper_ms: float
    count: int = 0

    @property
    def label(self) -> str:
        if self.upper_ms == math.inf:
            return f">{self.lower_ms:.0f}ms"
        return f"{self.lower_ms:.0f}-{self.upper_ms:.0f}ms"


class LatencyHistogram:
    """Fixed-bucket latency histogram (similar to Prometheus)."""

    DEFAULT_BUCKETS = [10, 25, 50, 100, 200, 500, 1000, 2000, 5000, math.inf]

    def __init__(self, buckets: list[float] | None = None) -> None:
        bounds = buckets or self.DEFAULT_BUCKETS
        self._buckets: list[LatencyBucket] = []
        lower = 0.0
        for upper in bounds:
            self._buckets.append(LatencyBucket(lower_ms=lower, upper_ms=upper))
            lower = upper

    def observe(self, latency_ms: float) -> None:
        for bucket in self._buckets:
            if latency_ms <= bucket.upper_ms:
                bucket.count += 1
                break

    def to_dict(self) -> dict[str, int]:
        return {b.label: b.count for b in self._buckets}


@dataclass
class AnomalyAlert:
    """Latency anomaly detected."""

    timestamp: float
    latency_ms: float
    threshold_ms: float
    message: str


class LatencyAnalyzer:
    """
    Rolling-window latency analyzer with anomaly detection and reporting.

    Usage:
        analyzer = LatencyAnalyzer(window_size=1000, anomaly_threshold_ms=2000)

        # Record latencies
        with analyzer.measure("llm_call"):
            result = await llm.invoke(prompt)

        # Get report
        print(analyzer.report())
    """

    def __init__(
        self,
        window_size: int = 1000,
        anomaly_threshold_ms: float = 2000.0,
        alert_callback: Any | None = None,
    ) -> None:
        self._window: deque[float] = deque(maxlen=window_size)
        self._histogram = LatencyHistogram()
        self._anomaly_threshold = anomaly_threshold_ms
        self._alert_callback = alert_callback
        self._anomalies: list[AnomalyAlert] = []
        self._total_count: int = 0
        self._error_count: int = 0
        self._labels: dict[str, list[float]] = {}

    def record(self, latency_ms: float, label: str = "default") -> None:
        """Record a latency sample."""
        self._window.append(latency_ms)
        self._histogram.observe(latency_ms)
        self._total_count += 1

        if label not in self._labels:
            self._labels[label] = []
        self._labels[label].append(latency_ms)

        if latency_ms > self._anomaly_threshold:
            alert = AnomalyAlert(
                timestamp=time.time(),
                latency_ms=latency_ms,
                threshold_ms=self._anomaly_threshold,
                message=f"High latency: {latency_ms:.1f}ms (threshold: {self._anomaly_threshold}ms)",
            )
            self._anomalies.append(alert)
            logger.warning("Latency anomaly: %.1fms", latency_ms)
            if self._alert_callback:
                self._alert_callback(alert)

    def record_error(self) -> None:
        """Record a failed request."""
        self._error_count += 1
        self._total_count += 1

    class _MeasureContext:
        def __init__(self, analyzer: "LatencyAnalyzer", label: str) -> None:
            self._analyzer = analyzer
            self._label = label
            self._start: float = 0.0

        def __enter__(self) -> "_MeasureContext":
            self._start = time.perf_counter()
            return self

        def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
            latency_ms = (time.perf_counter() - self._start) * 1000
            if exc_type is not None:
                self._analyzer.record_error()
            else:
                self._analyzer.record(latency_ms, self._label)

    def measure(self, label: str = "default") -> "_MeasureContext":
        """Context manager to measure a block's latency."""
        return self._MeasureContext(self, label)

    def stats(self, label: str | None = None) -> dict[str, Any]:
        """Compute statistics for recorded latencies."""
        data = list(self._labels.get(label, [])) if label else list(self._window)
        if not data:
            return {"count": 0}

        sorted_data = sorted(data)
        n = len(sorted_data)

        def percentile(p: float) -> float:
            k = (n - 1) * p / 100
            lo, hi = int(k), min(int(k) + 1, n - 1)
            return sorted_data[lo] + (sorted_data[hi] - sorted_data[lo]) * (k - lo)

        return {
            "count": n,
            "min_ms": round(min(data), 2),
            "max_ms": round(max(data), 2),
            "mean_ms": round(statistics.mean(data), 2),
            "median_ms": round(statistics.median(data), 2),
            "stddev_ms": round(statistics.stdev(data), 2) if n > 1 else 0,
            "p50_ms": round(percentile(50), 2),
            "p75_ms": round(percentile(75), 2),
            "p90_ms": round(percentile(90), 2),
            "p95_ms": round(percentile(95), 2),
            "p99_ms": round(percentile(99), 2),
        }

    def report(self) -> dict[str, Any]:
        """Full analyzer report."""
        return {
            "overall": self.stats(),
            "by_label": {label: self.stats(label) for label in self._labels},
            "histogram": self._histogram.to_dict(),
            "total_requests": self._total_count,
            "error_count": self._error_count,
            "error_rate": f"{self._error_count / max(self._total_count, 1):.1%}",
            "anomaly_count": len(self._anomalies),
            "recent_anomalies": [
                {"latency_ms": a.latency_ms, "message": a.message}
                for a in self._anomalies[-5:]
            ],
        }
