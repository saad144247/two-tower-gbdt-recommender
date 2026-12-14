from __future__ import annotations

import numpy as np


def recall_at_k(recommended: list[int], relevant: set[int], k: int) -> float:
    """Computes Recall@K for a single query given ordered recommended item IDs and relevant set."""
    if k <= 0:
        raise ValueError("K must be positive.")
    if not relevant:
        return 0.0
    top_k = recommended[:k]
    hits = sum(1 for item_id in top_k if item_id in relevant)
    return float(hits) / float(len(relevant))


def dcg_at_k(recommended: list[int], gains: dict[int, float], k: int) -> float:
    """Computes Discounted Cumulative Gain at K using graded relevance gains."""
    if k <= 0:
        raise ValueError("K must be positive.")
    top_k = recommended[:k]
    dcg = 0.0
    for rank_idx, item_id in enumerate(top_k):
        rel = float(gains.get(item_id, 0.0))
        if rel > 0.0:
            # rank_idx is 0-based, so discount uses log2(rank + 2)
            gain = (2.0**rel) - 1.0
            discount = np.log2(rank_idx + 2.0)
            dcg += gain / discount
    return float(dcg)


def ndcg_at_k(recommended: list[int], gains: dict[int, float], k: int) -> float:
    """Computes Normalized Discounted Cumulative Gain at K."""
    if k <= 0:
        raise ValueError("K must be positive.")
    if not gains:
        return 0.0
    actual_dcg = dcg_at_k(recommended, gains, k)
    ideal_order = [item_id for item_id, _ in sorted(gains.items(), key=lambda x: -x[1])]
    ideal_dcg = dcg_at_k(ideal_order, gains, k)
    if ideal_dcg <= 0.0:
        return 0.0
    return float(actual_dcg / ideal_dcg)


def evaluate_ranking_queries(
    queries: list[tuple[list[int], set[int], dict[int, float]]],
    k_values: list[int] | tuple[int, ...] = (5, 10, 20),
    prefix: str = "val",
) -> dict[str, float]:
    """Evaluates mean Recall@K and NDCG@K across a list of (recommended_items, relevant_set, gain_dict)."""
    if not queries:
        out: dict[str, float] = {}
        for k in k_values:
            out[f"{prefix}/recall@{k}"] = 0.0
            out[f"{prefix}/ndcg@{k}"] = 0.0
        out[f"{prefix}/num_queries"] = 0.0
        return out

    metrics: dict[str, float] = {}
    for k in k_values:
        recalls = [recall_at_k(rec, rel, k) for rec, rel, _ in queries]
        ndcgs = [ndcg_at_k(rec, gains, k) for rec, _, gains in queries]
        metrics[f"{prefix}/recall@{k}"] = float(np.mean(recalls))
        metrics[f"{prefix}/ndcg@{k}"] = float(np.mean(ndcgs))

    metrics[f"{prefix}/num_queries"] = float(len(queries))
    return metrics