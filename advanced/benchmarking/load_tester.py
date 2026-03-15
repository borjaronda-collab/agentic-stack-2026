"""
Async load tester for AI agent endpoints.
Simulates concurrent users, ramp-up patterns, and reports latency percentiles.
"""
from __future__ import annotations

import asyncio
import json
import logging
import statistics
import time
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class RequestResult:
    """Result of a single HTTP request."""

    success: bool
    latency_ms: float
    status_code: int = 0
    error: str | None = None
    response_size_bytes: int = 0


@dataclass
class LoadTestConfig:
    """Load test configuration."""

    target_url: str
    concurrent_users: int = 10
    requests_per_user: int = 5
    ramp_up_seconds: float = 0.0
    request_timeout_seconds: float = 30.0
    method: str = "POST"
    headers: dict[str, str] = field(default_factory=lambda: {"Content-Type": "application/json"})
    payload: dict[str, Any] | None = None


@dataclass
class LoadTestReport:
    """Aggregated load test results."""

    total_requests: int
    successful: int
    failed: int
    total_duration_seconds: float
    latencies_ms: list[float]

    @property
    def requests_per_second(self) -> float:
        return self.total_requests / max(self.total_duration_seconds, 0.001)

    @property
    def success_rate(self) -> float:
        return self.successful / max(self.total_requests, 1)

    @property
    def p50_ms(self) -> float:
        return statistics.median(self.latencies_ms) if self.latencies_ms else 0

    @property
    def p95_ms(self) -> float:
        return self._percentile(95)

    @property
    def p99_ms(self) -> float:
        return self._percentile(99)

    @property
    def mean_ms(self) -> float:
        return statistics.mean(self.latencies_ms) if self.latencies_ms else 0

    @property
    def max_ms(self) -> float:
        return max(self.latencies_ms) if self.latencies_ms else 0

    @property
    def min_ms(self) -> float:
        return min(self.latencies_ms) if self.latencies_ms else 0

    def _percentile(self, p: int) -> float:
        if not self.latencies_ms:
            return 0.0
        sorted_vals = sorted(self.latencies_ms)
        k = (len(sorted_vals) - 1) * p / 100
        lo, hi = int(k), min(int(k) + 1, len(sorted_vals) - 1)
        return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (k - lo)

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_requests": self.total_requests,
            "successful": self.successful,
            "failed": self.failed,
            "success_rate": f"{self.success_rate:.1%}",
            "requests_per_second": round(self.requests_per_second, 2),
            "latency_ms": {
                "min": round(self.min_ms, 2),
                "mean": round(self.mean_ms, 2),
                "p50": round(self.p50_ms, 2),
                "p95": round(self.p95_ms, 2),
                "p99": round(self.p99_ms, 2),
                "max": round(self.max_ms, 2),
            },
            "duration_seconds": round(self.total_duration_seconds, 2),
        }


class LoadTester:
    """
    Async load tester for AI agent HTTP endpoints.

    Usage:
        tester = LoadTester(LoadTestConfig(
            target_url="http://localhost:8000/invoke",
            concurrent_users=20,
            requests_per_user=10,
            payload={"query": "What is the capital of France?"}
        ))
        report = await tester.run()
        tester.print_report(report)
    """

    def __init__(self, config: LoadTestConfig) -> None:
        self.config = config

    async def _make_request(self, session: Any, user_id: int, req_id: int) -> RequestResult:
        """Execute a single HTTP request and measure latency."""
        start = time.perf_counter()
        try:
            body = json.dumps(self.config.payload) if self.config.payload else "{}"
            async with session.request(
                method=self.config.method,
                url=self.config.target_url,
                headers=self.config.headers,
                data=body,
                timeout=self.config.request_timeout_seconds,
            ) as resp:
                content = await resp.read()
                latency_ms = (time.perf_counter() - start) * 1000
                success = 200 <= resp.status < 400
                return RequestResult(
                    success=success,
                    latency_ms=latency_ms,
                    status_code=resp.status,
                    response_size_bytes=len(content),
                )
        except Exception as e:
            latency_ms = (time.perf_counter() - start) * 1000
            return RequestResult(success=False, latency_ms=latency_ms, error=str(e))

    async def _user_session(self, session: Any, user_id: int) -> list[RequestResult]:
        """Simulate a single user making sequential requests."""
        results = []
        for req_id in range(self.config.requests_per_user):
            result = await self._make_request(session, user_id, req_id)
            results.append(result)
            logger.debug(
                "User %d req %d: %s %.1fms",
                user_id, req_id,
                "OK" if result.success else "FAIL",
                result.latency_ms,
            )
        return results

    async def run(self) -> LoadTestReport:
        """Run the full load test and return a report."""
        try:
            import aiohttp
        except ImportError as e:
            raise ImportError("aiohttp required: pip install aiohttp") from e

        logger.info(
            "Starting load test: %d users × %d req = %d total requests",
            self.config.concurrent_users,
            self.config.requests_per_user,
            self.config.concurrent_users * self.config.requests_per_user,
        )

        connector = aiohttp.TCPConnector(limit=self.config.concurrent_users)
        start_time = time.perf_counter()

        async with aiohttp.ClientSession(connector=connector) as session:
            if self.config.ramp_up_seconds > 0:
                tasks = []
                delay_step = self.config.ramp_up_seconds / max(self.config.concurrent_users, 1)
                for user_id in range(self.config.concurrent_users):
                    await asyncio.sleep(delay_step)
                    tasks.append(asyncio.create_task(self._user_session(session, user_id)))
                all_results = await asyncio.gather(*tasks)
            else:
                tasks = [
                    asyncio.create_task(self._user_session(session, uid))
                    for uid in range(self.config.concurrent_users)
                ]
                all_results = await asyncio.gather(*tasks)

        total_duration = time.perf_counter() - start_time
        flat_results: list[RequestResult] = [r for user_results in all_results for r in user_results]

        successful = sum(1 for r in flat_results if r.success)
        latencies = [r.latency_ms for r in flat_results]

        return LoadTestReport(
            total_requests=len(flat_results),
            successful=successful,
            failed=len(flat_results) - successful,
            total_duration_seconds=total_duration,
            latencies_ms=latencies,
        )

    def print_report(self, report: LoadTestReport) -> None:
        """Print a formatted report to stdout."""
        d = report.to_dict()
        print("\n" + "=" * 55)
        print("  LOAD TEST REPORT")
        print("=" * 55)
        print(f"  Target URL    : {self.config.target_url}")
        print(f"  Total Requests: {d['total_requests']}")
        print(f"  Successful    : {d['successful']}  ({d['success_rate']})")
        print(f"  Failed        : {d['failed']}")
        print(f"  RPS           : {d['requests_per_second']}")
        print(f"  Duration      : {d['duration_seconds']}s")
        print()
        lat = d["latency_ms"]
        print("  Latency (ms)")
        print(f"    min  : {lat['min']}")
        print(f"    mean : {lat['mean']}")
        print(f"    p50  : {lat['p50']}")
        print(f"    p95  : {lat['p95']}")
        print(f"    p99  : {lat['p99']}")
        print(f"    max  : {lat['max']}")
        print("=" * 55)
