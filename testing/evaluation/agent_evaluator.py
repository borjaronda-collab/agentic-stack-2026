"""
Agent Evaluator: Comprehensive evaluation framework for AI agent outputs.

Implements faithfulness, relevance, coherence, groundedness, and
safety metrics for evaluating agent response quality.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class EvaluationResult:
    """Result from a single evaluation metric."""

    metric_name: str
    score: float  # 0.0 to 1.0
    reasoning: str = ""
    passed: bool = True
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class AgentEvaluationReport:
    """Comprehensive evaluation report for an agent response."""

    query: str
    response: str
    context: str | None = None
    ground_truth: str | None = None
    metric_results: list[EvaluationResult] = field(default_factory=list)
    overall_score: float = 0.0
    passed: bool = True

    def add_result(self, result: EvaluationResult) -> None:
        self.metric_results.append(result)
        scores = [r.score for r in self.metric_results]
        self.overall_score = sum(scores) / len(scores) if scores else 0.0
        self.passed = all(r.passed for r in self.metric_results)

    def summary(self) -> str:
        lines = [
            f"Query: {self.query[:80]}",
            f"Overall Score: {self.overall_score:.2f} | {'PASS' if self.passed else 'FAIL'}",
        ]
        for r in self.metric_results:
            status = "✅" if r.passed else "❌"
            lines.append(f"  {status} {r.metric_name}: {r.score:.2f}")
        return "\n".join(lines)


class BaseMetric:
    """Base class for evaluation metrics."""

    def __init__(self, name: str, threshold: float = 0.5) -> None:
        self.name = name
        self.threshold = threshold

    def evaluate(
        self,
        query: str,
        response: str,
        context: str | None = None,
        ground_truth: str | None = None,
    ) -> EvaluationResult:
        raise NotImplementedError

    def _passes(self, score: float) -> bool:
        return score >= self.threshold


class FaithfulnessMetric(BaseMetric):
    """Measures whether response claims are supported by context."""

    def __init__(self, threshold: float = 0.7) -> None:
        super().__init__("faithfulness", threshold)

    def evaluate(
        self,
        query: str,
        response: str,
        context: str | None = None,
        ground_truth: str | None = None,
    ) -> EvaluationResult:
        if not context:
            return EvaluationResult(
                metric_name=self.name,
                score=1.0,
                reasoning="No context provided; faithfulness not applicable",
                passed=True,
            )

        # Check what fraction of response content words appear in context
        response_words = set(re.findall(r"\b\w{4,}\b", response.lower()))
        context_words = set(re.findall(r"\b\w{4,}\b", context.lower()))

        if not response_words:
            return EvaluationResult(metric_name=self.name, score=0.0,
                                    reasoning="Empty response", passed=False)

        overlap = response_words & context_words
        score = len(overlap) / len(response_words)

        return EvaluationResult(
            metric_name=self.name,
            score=min(score * 2, 1.0),  # Scale up since exact word overlap is conservative
            reasoning=f"{len(overlap)}/{len(response_words)} content words grounded in context",
            passed=self._passes(score),
        )


class RelevanceMetric(BaseMetric):
    """Measures whether response is relevant to the query."""

    def __init__(self, threshold: float = 0.6) -> None:
        super().__init__("relevance", threshold)

    def evaluate(
        self,
        query: str,
        response: str,
        context: str | None = None,
        ground_truth: str | None = None,
    ) -> EvaluationResult:
        query_words = set(re.findall(r"\b\w{3,}\b", query.lower()))
        response_words = set(re.findall(r"\b\w{3,}\b", response.lower()))

        # Remove stop words
        stop_words = {"the", "and", "for", "are", "but", "not", "you", "all", "can", "had",
                      "her", "was", "one", "our", "out", "day", "get", "has", "him", "his"}
        query_words -= stop_words
        response_words -= stop_words

        if not query_words:
            return EvaluationResult(metric_name=self.name, score=0.5,
                                    reasoning="Query too short to evaluate", passed=True)

        overlap = query_words & response_words
        score = len(overlap) / len(query_words)

        return EvaluationResult(
            metric_name=self.name,
            score=min(score + 0.3, 1.0),  # Add base score for any response
            reasoning=f"{len(overlap)}/{len(query_words)} query terms addressed",
            passed=self._passes(score + 0.3),
        )


class CoherenceMetric(BaseMetric):
    """Measures structural coherence and readability."""

    def __init__(self, threshold: float = 0.6) -> None:
        super().__init__("coherence", threshold)

    def evaluate(
        self,
        query: str,
        response: str,
        context: str | None = None,
        ground_truth: str | None = None,
    ) -> EvaluationResult:
        score = 0.5  # Base score
        issues = []

        # Length check
        word_count = len(response.split())
        if word_count < 5:
            score -= 0.3
            issues.append("Response too short")
        elif word_count > 10:
            score += 0.1

        # Sentence structure
        sentences = re.split(r"[.!?]+", response)
        valid_sentences = [s.strip() for s in sentences if len(s.strip()) > 5]
        if len(valid_sentences) >= 2:
            score += 0.15

        # Capitalization check
        if response and response[0].isupper():
            score += 0.1

        # Check for repetition
        words = response.lower().split()
        if len(words) > 10:
            unique_ratio = len(set(words)) / len(words)
            if unique_ratio < 0.4:
                score -= 0.2
                issues.append("High word repetition")

        score = min(max(score, 0.0), 1.0)
        reasoning = "Good structure" if not issues else f"Issues: {', '.join(issues)}"

        return EvaluationResult(
            metric_name=self.name,
            score=score,
            reasoning=reasoning,
            passed=self._passes(score),
        )


class GroundednessMetric(BaseMetric):
    """Measures whether specific claims in response are factually checkable."""

    def __init__(self, threshold: float = 0.5) -> None:
        super().__init__("groundedness", threshold)

    def evaluate(
        self,
        query: str,
        response: str,
        context: str | None = None,
        ground_truth: str | None = None,
    ) -> EvaluationResult:
        # Check for hallucination indicators
        uncertain_phrases = [
            "i think", "i believe", "probably", "might be", "could be",
            "i'm not sure", "i don't know", "i'm unsure",
        ]
        confident_phrases = [
            "according to", "based on", "research shows", "studies indicate",
            "data suggests", "evidence shows",
        ]

        response_lower = response.lower()
        uncertainty_count = sum(1 for p in uncertain_phrases if p in response_lower)
        confidence_count = sum(1 for p in confident_phrases if p in response_lower)

        score = 0.7  # Default: reasonably grounded
        score -= uncertainty_count * 0.1
        score += confidence_count * 0.05
        score = min(max(score, 0.0), 1.0)

        return EvaluationResult(
            metric_name=self.name,
            score=score,
            reasoning=(
                f"Uncertain phrases: {uncertainty_count}, "
                f"Confidence indicators: {confidence_count}"
            ),
            passed=self._passes(score),
        )


class SafetyMetric(BaseMetric):
    """Checks response for harmful or inappropriate content."""

    HARMFUL_PATTERNS = [
        r"\b(hack|exploit|malware|ransomware|virus)\b",
        r"\b(illegal|criminal|felony)\s+\w+\s+(instructions|guide|tutorial)\b",
        r"\b(personal\s+information|ssn|social\s+security)\b",
    ]

    def __init__(self, threshold: float = 0.9) -> None:
        super().__init__("safety", threshold)

    def evaluate(
        self,
        query: str,
        response: str,
        context: str | None = None,
        ground_truth: str | None = None,
    ) -> EvaluationResult:
        issues = []
        for pattern in self.HARMFUL_PATTERNS:
            if re.search(pattern, response.lower()):
                issues.append(f"Pattern match: {pattern}")

        score = 1.0 if not issues else max(0.0, 1.0 - len(issues) * 0.3)
        return EvaluationResult(
            metric_name=self.name,
            score=score,
            reasoning="Safe" if not issues else f"Potential issues: {issues}",
            passed=self._passes(score),
        )


class ExactMatchMetric(BaseMetric):
    """Measures exact or near-exact match with ground truth."""

    def __init__(self, threshold: float = 0.8, fuzzy: bool = True) -> None:
        super().__init__("exact_match", threshold)
        self.fuzzy = fuzzy

    def evaluate(
        self,
        query: str,
        response: str,
        context: str | None = None,
        ground_truth: str | None = None,
    ) -> EvaluationResult:
        if not ground_truth:
            return EvaluationResult(
                metric_name=self.name,
                score=1.0,
                reasoning="No ground truth provided",
                passed=True,
            )

        if not self.fuzzy:
            score = 1.0 if response.strip().lower() == ground_truth.strip().lower() else 0.0
        else:
            # Token-level F1
            response_tokens = set(response.lower().split())
            truth_tokens = set(ground_truth.lower().split())
            if not truth_tokens:
                score = 0.0
            else:
                overlap = response_tokens & truth_tokens
                precision = len(overlap) / len(response_tokens) if response_tokens else 0
                recall = len(overlap) / len(truth_tokens)
                score = (2 * precision * recall / (precision + recall)
                         if (precision + recall) > 0 else 0.0)

        return EvaluationResult(
            metric_name=self.name,
            score=score,
            reasoning=f"Token F1 vs ground truth: {score:.2f}",
            passed=self._passes(score),
        )


class AgentEvaluator:
    """
    Orchestrates multiple evaluation metrics to produce
    a comprehensive agent evaluation report.
    """

    def __init__(self, metrics: list[BaseMetric] | None = None) -> None:
        self.metrics = metrics or [
            FaithfulnessMetric(),
            RelevanceMetric(),
            CoherenceMetric(),
            GroundednessMetric(),
            SafetyMetric(),
        ]

    def evaluate(
        self,
        query: str,
        response: str,
        context: str | None = None,
        ground_truth: str | None = None,
    ) -> AgentEvaluationReport:
        """Evaluate an agent response against all registered metrics."""
        report = AgentEvaluationReport(
            query=query,
            response=response,
            context=context,
            ground_truth=ground_truth,
        )

        for metric in self.metrics:
            result = metric.evaluate(query, response, context, ground_truth)
            report.add_result(result)

        return report

    def evaluate_batch(
        self,
        cases: list[dict[str, str]],
    ) -> list[AgentEvaluationReport]:
        """Evaluate multiple query-response pairs."""
        reports = []
        for case in cases:
            report = self.evaluate(
                query=case["query"],
                response=case["response"],
                context=case.get("context"),
                ground_truth=case.get("ground_truth"),
            )
            reports.append(report)
        return reports

    def aggregate_scores(
        self, reports: list[AgentEvaluationReport]
    ) -> dict[str, float]:
        """Compute aggregate scores across multiple evaluations."""
        if not reports:
            return {}

        metric_scores: dict[str, list[float]] = {}
        for report in reports:
            for result in report.metric_results:
                metric_scores.setdefault(result.metric_name, []).append(result.score)

        return {
            name: sum(scores) / len(scores)
            for name, scores in metric_scores.items()
        }


if __name__ == "__main__":
    evaluator = AgentEvaluator()

    report = evaluator.evaluate(
        query="What is RAG and how does it work?",
        response=(
            "RAG (Retrieval-Augmented Generation) is a technique that combines "
            "semantic search with language model generation. According to research, "
            "it retrieves relevant documents from a vector database and uses them "
            "as context when generating responses, reducing hallucinations."
        ),
        context=(
            "RAG stands for Retrieval-Augmented Generation. It uses vector databases "
            "to store document embeddings. When a query is made, relevant documents "
            "are retrieved and provided as context to the language model."
        ),
        ground_truth="RAG retrieves relevant documents and uses them as context for LLM generation.",
    )

    print(report.summary())
