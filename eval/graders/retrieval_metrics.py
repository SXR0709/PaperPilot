"""Retrieval metrics for L1 evals."""

from __future__ import annotations

import math

from eval.schemas import ExpectedChunk, RetrievedChunk


def grade_retrieval(
    retrieved: list[RetrievedChunk],
    expected: list[ExpectedChunk],
    k_values: tuple[int, ...] = (1, 3, 5, 10),
) -> dict[str, float]:
    metrics: dict[str, float] = {}
    for k in k_values:
        metrics[f"recall@{k}"] = recall_at_k(retrieved, expected, k)
        metrics[f"precision@{k}"] = precision_at_k(retrieved, expected, k)
        metrics[f"hit@{k}"] = hit_at_k(retrieved, expected, k)
        metrics[f"ndcg@{k}"] = ndcg_at_k(retrieved, expected, k)
    metrics["mrr"] = reciprocal_rank(retrieved, expected)
    return metrics


def recall_at_k(retrieved: list[RetrievedChunk], expected: list[ExpectedChunk], k: int) -> float:
    if not expected:
        return 0.0
    matched = _matched_expected(retrieved[:k], expected)
    return len(matched) / len(expected)


def precision_at_k(retrieved: list[RetrievedChunk], expected: list[ExpectedChunk], k: int) -> float:
    if k <= 0:
        return 0.0
    hits = sum(1 for item in retrieved[:k] if _is_relevant(item, expected))
    return hits / k


def hit_at_k(retrieved: list[RetrievedChunk], expected: list[ExpectedChunk], k: int) -> float:
    return 1.0 if any(_is_relevant(item, expected) for item in retrieved[:k]) else 0.0


def reciprocal_rank(retrieved: list[RetrievedChunk], expected: list[ExpectedChunk]) -> float:
    for idx, item in enumerate(retrieved, start=1):
        if _is_relevant(item, expected):
            return 1.0 / idx
    return 0.0


def ndcg_at_k(retrieved: list[RetrievedChunk], expected: list[ExpectedChunk], k: int) -> float:
    if not expected:
        return 0.0
    gains = [_gain(item, expected) for item in retrieved[:k]]
    dcg = _dcg(gains)
    ideal = sorted((chunk.weight for chunk in expected), reverse=True)[:k]
    idcg = _dcg(ideal)
    if idcg == 0.0:
        return 0.0
    return dcg / idcg


def summarize_metric_dicts(metric_dicts: list[dict[str, float]]) -> dict[str, float]:
    if not metric_dicts:
        return {}
    keys = sorted({key for metrics in metric_dicts for key in metrics})
    return {
        key: sum(metrics.get(key, 0.0) for metrics in metric_dicts) / len(metric_dicts)
        for key in keys
    }


def _matched_expected(
    retrieved: list[RetrievedChunk],
    expected: list[ExpectedChunk],
) -> set[int]:
    matched: set[int] = set()
    for item in retrieved:
        for idx, target in enumerate(expected):
            if idx not in matched and _matches(item, target):
                matched.add(idx)
                break
    return matched


def _is_relevant(item: RetrievedChunk, expected: list[ExpectedChunk]) -> bool:
    return any(_matches(item, target) for target in expected)


def _gain(item: RetrievedChunk, expected: list[ExpectedChunk]) -> float:
    return max((target.weight for target in expected if _matches(item, target)), default=0.0)


def _matches(item: RetrievedChunk, target: ExpectedChunk) -> bool:
    if target.chunk_id and item.chunk_id == target.chunk_id:
        return True
    if target.paper_id and item.paper_id != target.paper_id:
        return False
    if target.section and item.section != target.section:
        return False
    return bool(target.paper_id or target.section)


def _dcg(gains: list[float] | tuple[float, ...]) -> float:
    return sum(gain / math.log2(idx + 2) for idx, gain in enumerate(gains))

