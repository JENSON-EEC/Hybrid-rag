"""Ranking metrics for evaluations backed by actual relevance judgments."""
from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Hashable


def precision_at_k(ranked_ids: Sequence[Hashable], relevant_ids: set[Hashable], k: int) -> float:
    if k <= 0:
        raise ValueError("k must be positive")
    return sum(item in relevant_ids for item in ranked_ids[:k]) / k


def recall_at_k(ranked_ids: Sequence[Hashable], relevant_ids: set[Hashable], k: int) -> float:
    if k <= 0:
        raise ValueError("k must be positive")
    if not relevant_ids:
        return 0.0
    return sum(item in relevant_ids for item in ranked_ids[:k]) / len(relevant_ids)


def mean_reciprocal_rank(ranked_ids: Sequence[Hashable], relevant_ids: set[Hashable]) -> float:
    return next((1.0 / rank for rank, item in enumerate(ranked_ids, 1) if item in relevant_ids), 0.0)


def ndcg_at_k(ranked_ids: Sequence[Hashable], relevance: dict[Hashable, float], k: int) -> float:
    if k <= 0:
        raise ValueError("k must be positive")
    def dcg(scores: Sequence[float]) -> float:
        return sum((2**score - 1) / math.log2(index + 2) for index, score in enumerate(scores))
    actual = dcg([float(relevance.get(item, 0)) for item in ranked_ids[:k]])
    ideal = dcg(sorted((float(value) for value in relevance.values()), reverse=True)[:k])
    return actual / ideal if ideal else 0.0


def evaluate_ranking(ranked_ids, relevant_ids, relevance, k=10) -> dict[str, float]:
    """Returns metrics only; caller must provide genuine judgments and retrieval output."""
    return {
        f"precision@{k}": precision_at_k(ranked_ids, relevant_ids, k),
        f"recall@{k}": recall_at_k(ranked_ids, relevant_ids, k),
        "mrr": mean_reciprocal_rank(ranked_ids, relevant_ids),
        f"ndcg@{k}": ndcg_at_k(ranked_ids, relevance, k),
    }
