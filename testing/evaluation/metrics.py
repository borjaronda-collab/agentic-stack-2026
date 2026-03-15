"""
Evaluation Metrics: Custom metric implementations for agent evaluation.

Provides BLEU, ROUGE, BERTScore approximations, token F1,
and agent-specific metrics for production evaluation pipelines.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any


@dataclass
class MetricScore:
    """Container for a computed metric score."""

    name: str
    score: float
    details: dict[str, Any] | None = None


def tokenize(text: str) -> list[str]:
    """Simple whitespace + punctuation tokenizer."""
    return re.findall(r"\b\w+\b", text.lower())


def ngrams(tokens: list[str], n: int) -> list[tuple[str, ...]]:
    """Generate n-grams from a token list."""
    return [tuple(tokens[i:i+n]) for i in range(len(tokens) - n + 1)]


def token_f1(prediction: str, reference: str) -> MetricScore:
    """
    Compute token-level F1 score between prediction and reference.
    Used in QA evaluation (SQuAD-style).
    """
    pred_tokens = Counter(tokenize(prediction))
    ref_tokens = Counter(tokenize(reference))

    common = pred_tokens & ref_tokens
    num_common = sum(common.values())

    if num_common == 0:
        return MetricScore("token_f1", 0.0, {"precision": 0.0, "recall": 0.0})

    precision = num_common / sum(pred_tokens.values())
    recall = num_common / sum(ref_tokens.values())
    f1 = 2 * precision * recall / (precision + recall)

    return MetricScore("token_f1", f1, {"precision": precision, "recall": recall})


def bleu_score(prediction: str, references: list[str], max_n: int = 4) -> MetricScore:
    """
    Compute corpus BLEU score (simplified implementation).
    Returns BLEU-4 by default.
    """
    pred_tokens = tokenize(prediction)
    if not pred_tokens:
        return MetricScore("bleu", 0.0)

    # Brevity penalty
    ref_lengths = [len(tokenize(r)) for r in references]
    closest_ref_len = min(ref_lengths, key=lambda rl: abs(rl - len(pred_tokens)))
    bp = 1.0 if len(pred_tokens) >= closest_ref_len else math.exp(
        1 - closest_ref_len / len(pred_tokens)
    )

    precisions = []
    for n in range(1, max_n + 1):
        pred_ngrams = Counter(ngrams(pred_tokens, n))
        if not pred_ngrams:
            precisions.append(0.0)
            continue

        max_matches = Counter()
        for ref in references:
            ref_ngrams = Counter(ngrams(tokenize(ref), n))
            for gram, count in pred_ngrams.items():
                max_matches[gram] = max(max_matches[gram], min(count, ref_ngrams[gram]))

        clip_count = sum(max_matches.values())
        total_count = sum(pred_ngrams.values())
        precisions.append(clip_count / total_count if total_count > 0 else 0.0)

    if 0.0 in precisions:
        bleu = 0.0
    else:
        log_avg = sum(math.log(p) for p in precisions) / max_n
        bleu = bp * math.exp(log_avg)

    return MetricScore("bleu", bleu, {f"bleu_{i+1}": p for i, p in enumerate(precisions)})


def rouge_l(prediction: str, reference: str) -> MetricScore:
    """
    Compute ROUGE-L (Longest Common Subsequence) score.
    """
    pred_tokens = tokenize(prediction)
    ref_tokens = tokenize(reference)

    if not pred_tokens or not ref_tokens:
        return MetricScore("rouge_l", 0.0)

    # LCS via dynamic programming
    m, n = len(pred_tokens), len(ref_tokens)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if pred_tokens[i - 1] == ref_tokens[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])

    lcs_len = dp[m][n]
    precision = lcs_len / m if m > 0 else 0.0
    recall = lcs_len / n if n > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    return MetricScore("rouge_l", f1, {"precision": precision, "recall": recall, "lcs_length": lcs_len})


def rouge_n(prediction: str, reference: str, n: int = 1) -> MetricScore:
    """
    Compute ROUGE-N score (n-gram overlap).
    """
    pred_ngrams = Counter(ngrams(tokenize(prediction), n))
    ref_ngrams = Counter(ngrams(tokenize(reference), n))

    if not ref_ngrams:
        return MetricScore(f"rouge_{n}", 0.0)

    overlap = sum((pred_ngrams & ref_ngrams).values())
    recall = overlap / sum(ref_ngrams.values())
    precision = overlap / sum(pred_ngrams.values()) if pred_ngrams else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    return MetricScore(f"rouge_{n}", f1, {"recall": recall, "precision": precision})


def answer_correctness(prediction: str, ground_truth: str) -> MetricScore:
    """
    Binary correctness check: does the prediction contain the ground truth?
    Useful for extractive QA tasks.
    """
    pred_lower = prediction.lower()
    truth_lower = ground_truth.lower()

    # Exact match
    if pred_lower.strip() == truth_lower.strip():
        return MetricScore("answer_correctness", 1.0, {"match_type": "exact"})

    # Contains match
    if truth_lower in pred_lower:
        return MetricScore("answer_correctness", 0.9, {"match_type": "contains"})

    # Token F1 fallback
    f1 = token_f1(prediction, ground_truth)
    return MetricScore("answer_correctness", f1.score, {"match_type": "fuzzy", "f1": f1.score})


def response_completeness(response: str, expected_topics: list[str]) -> MetricScore:
    """
    Measure what fraction of expected topics are covered in the response.
    """
    response_lower = response.lower()
    covered = sum(1 for topic in expected_topics if topic.lower() in response_lower)
    score = covered / len(expected_topics) if expected_topics else 1.0

    return MetricScore(
        "completeness",
        score,
        {
            "covered": covered,
            "total_topics": len(expected_topics),
            "missing": [t for t in expected_topics if t.lower() not in response_lower],
        },
    )


def citation_coverage(response: str, source_documents: list[str]) -> MetricScore:
    """
    Measure what fraction of response content can be traced to source documents.
    """
    if not source_documents:
        return MetricScore("citation_coverage", 1.0)

    response_words = set(re.findall(r"\b\w{5,}\b", response.lower()))
    if not response_words:
        return MetricScore("citation_coverage", 0.0)

    all_source_words: set[str] = set()
    for doc in source_documents:
        all_source_words.update(re.findall(r"\b\w{5,}\b", doc.lower()))

    covered = response_words & all_source_words
    score = len(covered) / len(response_words)

    return MetricScore(
        "citation_coverage",
        min(score * 1.5, 1.0),
        {"response_unique_words": len(response_words), "covered": len(covered)},
    )


def tool_use_efficiency(
    tool_calls: list[dict[str, Any]],
    expected_tools: list[str],
) -> MetricScore:
    """
    Evaluate whether agent used the right tools (precision + recall).
    """
    called_tools = [tc.get("tool", tc.get("name", "")) for tc in tool_calls]
    called_set = set(called_tools)
    expected_set = set(expected_tools)

    if not expected_set and not called_set:
        return MetricScore("tool_use_efficiency", 1.0)

    if not expected_set:
        # No tools expected; penalize for unnecessary tool calls
        return MetricScore("tool_use_efficiency", max(0.0, 1.0 - len(called_set) * 0.2))

    tp = len(called_set & expected_set)
    precision = tp / len(called_set) if called_set else 0.0
    recall = tp / len(expected_set)
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    return MetricScore(
        "tool_use_efficiency",
        f1,
        {
            "called": list(called_set),
            "expected": list(expected_set),
            "precision": precision,
            "recall": recall,
        },
    )


if __name__ == "__main__":
    pred = "The capital of France is Paris, a beautiful city known for the Eiffel Tower."
    ref = "Paris is the capital of France."

    print("Token F1:", token_f1(pred, ref))
    print("BLEU:", bleu_score(pred, [ref]))
    print("ROUGE-L:", rouge_l(pred, ref))
    print("ROUGE-1:", rouge_n(pred, ref, n=1))
    print("Answer Correctness:", answer_correctness(pred, "Paris"))
    print("Completeness:", response_completeness(pred, ["capital", "France", "Eiffel Tower"]))
