"""Top-K ranking metrics for recommender evaluation."""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np


def _as_set(items: Iterable[int]) -> set[int]:
    return {int(x) for x in items}


def precision_at_k(
    recommended: Sequence[int], relevant: Iterable[int], k: int
) -> float:
    """Fraction of the top-``k`` recommendations that are relevant."""
    if k <= 0:
        raise ValueError("k must be positive")
    top = list(recommended)[:k]
    if not top:
        return 0.0
    rel = _as_set(relevant)
    hits = sum(1 for item in top if item in rel)
    return hits / k


def recall_at_k(
    recommended: Sequence[int], relevant: Iterable[int], k: int
) -> float:
    """Fraction of relevant items captured in the top-``k`` recommendations."""
    if k <= 0:
        raise ValueError("k must be positive")
    rel = _as_set(relevant)
    if not rel:
        return 0.0
    top = list(recommended)[:k]
    hits = sum(1 for item in top if item in rel)
    return hits / len(rel)


def hit_rate(
    recommended: Sequence[int], relevant: Iterable[int], k: int
) -> float:
    """1.0 if at least one of the top-``k`` recommendations is relevant else 0.0."""
    return 1.0 if precision_at_k(recommended, relevant, k) > 0 else 0.0


def mean_reciprocal_rank(
    recommended: Sequence[int], relevant: Iterable[int]
) -> float:
    """Reciprocal of the rank of the first relevant item (0 if none)."""
    rel = _as_set(relevant)
    for rank, item in enumerate(recommended, start=1):
        if item in rel:
            return 1.0 / rank
    return 0.0


def mean_precision_at_k(
    recommendations: Sequence[Sequence[int]],
    relevants: Sequence[Iterable[int]],
    k: int,
) -> float:
    """Average :func:`precision_at_k` across users."""
    if len(recommendations) != len(relevants):
        raise ValueError("recommendations and relevants must align by length")
    if not recommendations:
        return 0.0
    return float(
        np.mean(
            [precision_at_k(r, rel, k) for r, rel in zip(recommendations, relevants)]
        )
    )


__all__ = [
    "precision_at_k",
    "recall_at_k",
    "hit_rate",
    "mean_reciprocal_rank",
    "mean_precision_at_k",
]
