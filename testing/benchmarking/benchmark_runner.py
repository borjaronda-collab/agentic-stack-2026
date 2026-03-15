"""
Benchmark Runner: Performance benchmarking for AI agent systems.

Measures throughput, latency percentiles, token usage, and cost
across different agent configurations and workloads.
"""

from __future__ import annotations

import asyncio
import statistics
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class BenchmarkConfig:
    """Configuration for a benchmark run."""

    name: str
    num_requests: int = 100
    concurrency: int = 10
    warmup_requests: int = 5
    timeout_seconds: float = 30.0
    target_latency_p95_ms: float = 5000.0
    target_success_rate: float = 0.95


@dataclass
class RequestResult:
    """Result from a single benchmark request."""

    request_id: str
    success: bool
    latency_ms: float
    tokens_used: int = 0
    error: str | None = None


@dataclass
class BenchmarkReport:
    """Full report from a benchmark run."""

    config: BenchmarkConfig
    results: list[RequestResult] = field(default_factory=list)
    start_time: float = field(default_factory=time.time)
    end_time: float = 0.0

    @property
    def successful(self) -> list[RequestResult]:
        return [r for r in self.results if r.success]

    @property
    def failed(self) -> list[RequestResult]:
        return [r for r in self.results if not r.success]

    @property
    def success_rate(self) -> float:
        return len(self.successful) / len(self.results) if self.results else 0.0

    @property
    def latencies(self) -> list[float]:
        return [r.latency_ms for r in self.successful]

    @property
    def total_duration_seconds(self) -> float:
        return self.end_time - self.start_time

    @property
    def throughput_rps(self) -> float:
        if self.total_duration_seconds <= 0:
            return 0.0
        return len(self.successful) / self.total_duration_seconds

    def percentile(self, p: float) -> float:
        latencies = sorted(self.latencies)
        if not latencies:
            return 0.0
        idx = int(len(latencies) * p / 100)
        return latencies[min(idx, len(latencies) - 1)]

    def summary(self) -> dict[str, Any]:
        latencies = self.latencies
        return {
            "name": self.config.name,
            "total_requests": len(self.results),
            "successful_requests": len(self.successful),
            "failed_requests": len(self.failed),
            "success_rate": f"{self.success_rate:.1%}",
            "total_duration_s": f"{self.total_duration_seconds:.2f}",
            "throughput_rps": f"{self.throughput_rps:.2f}",
            "latency": {
                "p50_ms": f"{self.percentile(50):.0f}",
                "p95_ms": f"{self.percentile(95):.0f}",
                "p99_ms": f"{self.percentile(99):.0f}",
                "min_ms": f"{min(latencies, default=0):.0f}",
                "max_ms": f"{max(latencies, default=0):.0f}",
                "mean_ms": f"{statistics.mean(latencies):.0f}" if latencies else "0",
                "std_ms": f"{statistics.stdev(latencies):.0f}" if len(latencies) > 1 else "0",
            },
            "tokens_total": sum(r.tokens_used for r in self.successful),
            "passes_p95_target": self.percentile(95) <= self.config.target_latency_p95_ms,
            "passes_success_rate": self.success_rate >= self.config.target_success_rate,
        }

    def passed(self) -> bool:
        return (
            self.success_rate >= self.config.target_success_rate
            and self.percentile(95) <= self.config.target_latency_p95_ms
        )


class BenchmarkRunner:
    """
    Benchmarks AI agent systems with concurrent load testing.
    Measures latency percentiles, throughput, and SLA compliance.
    """

    def __init__(
        self,
        agent_fn: Callable[[str], Any] | None = None,
    ) -> None:
        self._agent_fn = agent_fn or self._mock_agent

    @staticmethod
    async def _mock_agent(query: str) -> dict[str, Any]:
        """Mock agent for demo/testing."""
        import random
        latency = random.gauss(200, 50)
        await asyncio.sleep(max(latency, 10) / 1000)
        return {
            "response": f"Mock response to: {query}",
            "tokens": random.randint(100, 500),
        }

    async def _run_single(
        self,
        query: str,
        timeout: float,
    ) -> RequestResult:
        """Execute a single benchmark request."""
        request_id = str(uuid.uuid4())[:8]
        start = time.perf_counter()

        try:
            if asyncio.iscoroutinefunction(self._agent_fn):
                result = await asyncio.wait_for(
                    self._agent_fn(query),
                    timeout=timeout,
                )
            else:
                loop = asyncio.get_event_loop()
                result = await asyncio.wait_for(
                    loop.run_in_executor(None, self._agent_fn, query),
                    timeout=timeout,
                )

            latency_ms = (time.perf_counter() - start) * 1000
            tokens = result.get("tokens", 0) if isinstance(result, dict) else 0

            return RequestResult(
                request_id=request_id,
                success=True,
                latency_ms=latency_ms,
                tokens_used=tokens,
            )
        except asyncio.TimeoutError:
            latency_ms = (time.perf_counter() - start) * 1000
            return RequestResult(
                request_id=request_id,
                success=False,
                latency_ms=latency_ms,
                error=f"Timeout after {timeout}s",
            )
        except Exception as e:
            latency_ms = (time.perf_counter() - start) * 1000
            return RequestResult(
                request_id=request_id,
                success=False,
                latency_ms=latency_ms,
                error=str(e),
            )

    async def run(
        self,
        config: BenchmarkConfig,
        queries: list[str],
    ) -> BenchmarkReport:
        """
        Execute the full benchmark with warmup and load testing.

        Args:
            config: Benchmark configuration
            queries: List of queries to use (cycling if needed)

        Returns:
            BenchmarkReport with full results
        """
        if not queries:
            raise ValueError("Must provide at least one query")

        report = BenchmarkReport(config=config)
        semaphore = asyncio.Semaphore(config.concurrency)

        async def bounded_request(query: str) -> RequestResult:
            async with semaphore:
                return await self._run_single(query, config.timeout_seconds)

        # Warmup phase
        if config.warmup_requests > 0:
            print(f"  🔥 Warming up ({config.warmup_requests} requests)...")
            warmup_tasks = [
                bounded_request(queries[i % len(queries)])
                for i in range(config.warmup_requests)
            ]
            await asyncio.gather(*warmup_tasks)

        # Main benchmark
        print(f"  📊 Running {config.num_requests} requests (concurrency={config.concurrency})...")
        report.start_time = time.time()

        main_tasks = [
            bounded_request(queries[i % len(queries)])
            for i in range(config.num_requests)
        ]
        results = await asyncio.gather(*main_tasks)
        report.results = list(results)
        report.end_time = time.time()

        return report

    def print_report(self, report: BenchmarkReport) -> None:
        """Print a formatted benchmark report to stdout."""
        summary = report.summary()
        passed = report.passed()

        print(f"\n{'='*60}")
        print(f"Benchmark: {summary['name']} {'✅ PASS' if passed else '❌ FAIL'}")
        print(f"{'='*60}")
        print(f"  Requests:    {summary['total_requests']} total, "
              f"{summary['successful_requests']} ok, {summary['failed_requests']} failed")
        print(f"  Success Rate:{summary['success_rate']}")
        print(f"  Duration:    {summary['total_duration_s']}s")
        print(f"  Throughput:  {summary['throughput_rps']} req/s")
        print(f"  Latency (ms):")
        for key, val in summary['latency'].items():
            print(f"    {key:8s}: {val}")
        print(f"  Tokens Used: {summary['tokens_total']}")
        print(f"  Targets:")
        print(f"    P95 target: {report.config.target_latency_p95_ms:.0f}ms → "
              f"{'✅' if summary['passes_p95_target'] else '❌'}")
        print(f"    Success rate: {report.config.target_success_rate:.0%} → "
              f"{'✅' if summary['passes_success_rate'] else '❌'}")


if __name__ == "__main__":
    async def run_demo() -> None:
        runner = BenchmarkRunner()
        config = BenchmarkConfig(
            name="mock_agent_benchmark",
            num_requests=50,
            concurrency=10,
            warmup_requests=5,
            target_latency_p95_ms=500.0,
        )
        queries = ["What is AI?", "Explain RAG", "How do agents work?"]
        print(f"\n🏁 Starting benchmark: {config.name}")
        report = await runner.run(config, queries)
        runner.print_report(report)

    asyncio.run(run_demo())
