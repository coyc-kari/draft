"""Retrieval evaluation metrics: Hit Rate, Precision@K, Recall@K, MRR@K, NDCG@K."""
from __future__ import annotations

import math


def hit_rate(retrieved_ids: list[str], relevant_ids: list[str], k: int) -> float:
    """1 if any relevant doc in top-k, else 0."""
    top_k = set(retrieved_ids[:k])
    return float(bool(top_k & set(relevant_ids)))


def precision_at_k(retrieved_ids: list[str], relevant_ids: list[str], k: int) -> float:
    """# relevant in top-k / k."""
    if k == 0:
        return 0.0
    top_k = retrieved_ids[:k]
    rel_set = set(relevant_ids)
    hits = sum(1 for rid in top_k if rid in rel_set)
    return hits / k


def recall_at_k(retrieved_ids: list[str], relevant_ids: list[str], k: int) -> float:
    """# relevant in top-k / total relevant."""
    if not relevant_ids:
        return 0.0
    top_k = set(retrieved_ids[:k])
    rel_set = set(relevant_ids)
    hits = len(top_k & rel_set)
    return hits / len(rel_set)


def mrr_at_k(retrieved_ids: list[str], relevant_ids: list[str], k: int) -> float:
    """Mean Reciprocal Rank — reciprocal of rank of first relevant doc."""
    rel_set = set(relevant_ids)
    for rank, rid in enumerate(retrieved_ids[:k], 1):
        if rid in rel_set:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved_ids: list[str], relevant_ids: list[str], k: int) -> float:
    """Normalized Discounted Cumulative Gain @ k (binary relevance)."""
    rel_set = set(relevant_ids)
    top_k = retrieved_ids[:k]

    def _dcg(ids: list[str]) -> float:
        return sum(
            1.0 / math.log2(rank + 1)
            for rank, rid in enumerate(ids, 1)
            if rid in rel_set
        )

    dcg = _dcg(top_k)
    # Ideal: all relevant docs first, up to k
    ideal_hits = min(len(rel_set), k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    if idcg == 0:
        return 0.0
    return dcg / idcg


def compute_all(
    retrieved_ids_list: list[list[str]],
    relevant_ids_list: list[list[str]],
    k: int = 3,
) -> dict:
    """Compute all retrieval metrics averaged over queries."""
    n = len(retrieved_ids_list)
    if n == 0:
        return {}

    metrics = {
        "hit_rate": 0.0,
        "precision_at_k": 0.0,
        "recall_at_k": 0.0,
        "mrr_at_k": 0.0,
        "ndcg_at_k": 0.0,
        "k": k,
        "n_queries": n,
    }
    for ret, rel in zip(retrieved_ids_list, relevant_ids_list):
        metrics["hit_rate"] += hit_rate(ret, rel, k)
        metrics["precision_at_k"] += precision_at_k(ret, rel, k)
        metrics["recall_at_k"] += recall_at_k(ret, rel, k)
        metrics["mrr_at_k"] += mrr_at_k(ret, rel, k)
        metrics["ndcg_at_k"] += ndcg_at_k(ret, rel, k)

    for key in ("hit_rate", "precision_at_k", "recall_at_k", "mrr_at_k", "ndcg_at_k"):
        metrics[key] = round(metrics[key] / n, 4)

    return metrics
