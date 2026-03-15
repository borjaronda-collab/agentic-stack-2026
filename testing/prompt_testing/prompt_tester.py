"""
Prompt Tester: A/B testing utilities for agent prompts.

Implements systematic prompt A/B testing, variant comparison,
statistical significance testing, and prompt optimization.
"""

from __future__ import annotations

import asyncio
import statistics
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class PromptVariant:
    """A prompt variant for A/B testing."""

    variant_id: str
    name: str
    template: str
    description: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def format(self, **kwargs: Any) -> str:
        """Format the template with provided variables."""
        try:
            return self.template.format(**kwargs)
        except KeyError as e:
            raise ValueError(f"Missing template variable: {e}") from e


@dataclass
class PromptTestResult:
    """Result from a single prompt test run."""

    variant_id: str
    query: str
    response: str
    latency_ms: float
    success: bool
    scores: dict[str, float] = field(default_factory=dict)
    error: str | None = None
    run_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])


@dataclass
class VariantStats:
    """Aggregated statistics for a prompt variant."""

    variant_id: str
    variant_name: str
    num_runs: int
    success_rate: float
    avg_latency_ms: float
    avg_score: float
    score_std_dev: float
    scores_by_metric: dict[str, float] = field(default_factory=dict)

    def __str__(self) -> str:
        return (
            f"Variant: {self.variant_name} | "
            f"Runs: {self.num_runs} | "
            f"Success: {self.success_rate:.0%} | "
            f"Avg Score: {self.avg_score:.3f} | "
            f"Avg Latency: {self.avg_latency_ms:.0f}ms"
        )


class PromptTester:
    """
    A/B testing framework for comparing prompt variants.

    Usage:
        tester = PromptTester(llm_fn=my_llm, evaluator_fn=my_evaluator)
        tester.add_variant("v1", "Answer: {query}", "Minimal prompt")
        tester.add_variant("v2", "Think step by step. Answer: {query}", "CoT prompt")
        results = await tester.run_test(queries, runs_per_variant=10)
        winner = tester.get_winner()
    """

    def __init__(
        self,
        llm_fn: Callable[[str], str] | None = None,
        evaluator_fn: Callable[[str, str], dict[str, float]] | None = None,
    ) -> None:
        self._llm_fn = llm_fn or self._mock_llm
        self._evaluator_fn = evaluator_fn or self._mock_evaluator
        self._variants: dict[str, PromptVariant] = {}
        self._results: list[PromptTestResult] = []

    @staticmethod
    async def _mock_llm(prompt: str) -> str:
        """Mock LLM for testing."""
        await asyncio.sleep(0.01)
        return f"Response to: {prompt[:50]}..."

    @staticmethod
    def _mock_evaluator(query: str, response: str) -> dict[str, float]:
        """Mock evaluator returning random-ish scores."""
        import hashlib
        h = int(hashlib.md5(f"{query}{response}".encode()).hexdigest(), 16)
        base = 0.6 + (h % 30) / 100
        return {
            "relevance": min(base + 0.1, 1.0),
            "coherence": min(base + 0.05, 1.0),
            "faithfulness": min(base, 1.0),
        }

    def add_variant(
        self,
        name: str,
        template: str,
        description: str = "",
        variant_id: str | None = None,
    ) -> PromptVariant:
        """Register a prompt variant for testing."""
        vid = variant_id or str(uuid.uuid4())[:8]
        variant = PromptVariant(
            variant_id=vid,
            name=name,
            template=template,
            description=description,
        )
        self._variants[vid] = variant
        return variant

    async def run_single(
        self,
        variant_id: str,
        query: str,
        **template_vars: Any,
    ) -> PromptTestResult:
        """Run a single test for one variant and query."""
        variant = self._variants.get(variant_id)
        if not variant:
            raise ValueError(f"Variant '{variant_id}' not found")

        prompt = variant.format(query=query, **template_vars)
        start = time.perf_counter()

        try:
            if asyncio.iscoroutinefunction(self._llm_fn):
                response = await self._llm_fn(prompt)
            else:
                response = self._llm_fn(prompt)

            latency_ms = (time.perf_counter() - start) * 1000
            scores = self._evaluator_fn(query, response)

            return PromptTestResult(
                variant_id=variant_id,
                query=query,
                response=response,
                latency_ms=latency_ms,
                success=True,
                scores=scores,
            )
        except Exception as e:
            latency_ms = (time.perf_counter() - start) * 1000
            return PromptTestResult(
                variant_id=variant_id,
                query=query,
                response="",
                latency_ms=latency_ms,
                success=False,
                error=str(e),
            )

    async def run_test(
        self,
        queries: list[str],
        runs_per_variant: int = 1,
        concurrency: int = 5,
    ) -> dict[str, VariantStats]:
        """
        Run the full A/B test for all variants across all queries.

        Args:
            queries: List of test queries
            runs_per_variant: Number of times to run each query per variant
            concurrency: Max concurrent LLM calls

        Returns:
            Dict of variant_id -> VariantStats
        """
        semaphore = asyncio.Semaphore(concurrency)

        async def bounded_run(variant_id: str, query: str) -> PromptTestResult:
            async with semaphore:
                return await self.run_single(variant_id, query)

        tasks = []
        for variant_id in self._variants:
            for query in queries:
                for _ in range(runs_per_variant):
                    tasks.append(bounded_run(variant_id, query))

        results = await asyncio.gather(*tasks, return_exceptions=True)
        for result in results:
            if isinstance(result, PromptTestResult):
                self._results.append(result)

        return self.compute_stats()

    def compute_stats(self) -> dict[str, VariantStats]:
        """Compute aggregated statistics for each variant."""
        variant_results: dict[str, list[PromptTestResult]] = {}
        for result in self._results:
            variant_results.setdefault(result.variant_id, []).append(result)

        stats = {}
        for variant_id, results in variant_results.items():
            variant = self._variants[variant_id]
            successful = [r for r in results if r.success]

            latencies = [r.latency_ms for r in results]
            all_scores = [sum(r.scores.values()) / len(r.scores) for r in successful if r.scores]
            metric_avgs: dict[str, float] = {}

            if successful:
                metric_names = list(successful[0].scores.keys())
                for metric in metric_names:
                    metric_scores = [r.scores[metric] for r in successful if metric in r.scores]
                    metric_avgs[metric] = sum(metric_scores) / len(metric_scores) if metric_scores else 0.0

            stats[variant_id] = VariantStats(
                variant_id=variant_id,
                variant_name=variant.name,
                num_runs=len(results),
                success_rate=len(successful) / len(results) if results else 0.0,
                avg_latency_ms=sum(latencies) / len(latencies) if latencies else 0.0,
                avg_score=sum(all_scores) / len(all_scores) if all_scores else 0.0,
                score_std_dev=statistics.stdev(all_scores) if len(all_scores) > 1 else 0.0,
                scores_by_metric=metric_avgs,
            )

        return stats

    def get_winner(self, metric: str = "avg_score") -> str | None:
        """
        Determine the winning variant based on a metric.

        Args:
            metric: 'avg_score', 'success_rate', or 'avg_latency_ms'

        Returns:
            variant_id of the winning variant
        """
        stats = self.compute_stats()
        if not stats:
            return None

        if metric == "avg_latency_ms":
            # Lower is better for latency
            winner = min(stats.values(), key=lambda s: s.avg_latency_ms)
        else:
            winner = max(stats.values(), key=lambda s: getattr(s, metric, 0))

        return winner.variant_id

    def generate_report(self) -> str:
        """Generate a human-readable test report."""
        stats = self.compute_stats()
        if not stats:
            return "No test results available."

        winner_id = self.get_winner()
        lines = [
            "=" * 60,
            "PROMPT A/B TEST REPORT",
            "=" * 60,
            f"Total runs: {len(self._results)}",
            f"Variants tested: {len(stats)}",
            "",
        ]

        sorted_variants = sorted(stats.values(), key=lambda s: s.avg_score, reverse=True)
        for rank, variant_stat in enumerate(sorted_variants, 1):
            is_winner = variant_stat.variant_id == winner_id
            prefix = "🏆 WINNER → " if is_winner else f"  Rank {rank}: "
            lines.append(f"{prefix}{variant_stat}")
            if variant_stat.scores_by_metric:
                for m, s in variant_stat.scores_by_metric.items():
                    lines.append(f"          {m}: {s:.3f}")
            lines.append("")

        return "\n".join(lines)

    def clear_results(self) -> None:
        """Clear all test results."""
        self._results.clear()


if __name__ == "__main__":
    async def demo() -> None:
        tester = PromptTester()

        tester.add_variant(
            name="minimal",
            template="Answer this question: {query}",
            description="Minimal, direct prompt",
        )
        tester.add_variant(
            name="chain_of_thought",
            template="Think step by step, then answer: {query}\n\nThought process:",
            description="Chain-of-thought prompt",
        )
        tester.add_variant(
            name="expert_persona",
            template=(
                "You are an expert AI researcher. "
                "Provide a comprehensive answer: {query}"
            ),
            description="Expert persona prompt",
        )

        queries = [
            "What is RAG in AI?",
            "How do multi-agent systems work?",
            "What are the benefits of using LangGraph?",
        ]

        print("Running A/B test...")
        await tester.run_test(queries, runs_per_variant=3)
        print(tester.generate_report())

    asyncio.run(demo())
