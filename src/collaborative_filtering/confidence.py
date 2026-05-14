"""Budget-allocation strategies for distributing confidence over top-K items.

A recommender often needs to assign a fixed *budget* of confidence points
across its top-K predictions (for example, "you have 25 points to spread over
your top-25 picks"). This module collects several allocation strategies that
trade off concentration vs. diversification.

All strategies share the signature::

    strategy(scores, budget=25) -> np.ndarray

where ``scores`` is a 1D array of length K sorted in descending order. The
returned array has the same length, sums to ``budget``, contains non-negative
integers, and never assigns more than ``budget`` to a single item.
"""

from __future__ import annotations

import numpy as np

DEFAULT_BUDGET = 25


def validate_allocation(allocation: np.ndarray, budget: int) -> None:
    """Raise ``AssertionError`` if ``allocation`` is not a valid budget split."""
    assert allocation.ndim == 1, "allocation must be 1D"
    assert allocation.dtype.kind in "iu", "allocation must be integer"
    assert (allocation >= 0).all(), "allocation must be non-negative"
    assert int(allocation.sum()) == budget, (
        f"allocation sum {int(allocation.sum())} != budget {budget}"
    )


def winner_takes_all(scores: np.ndarray, budget: int = DEFAULT_BUDGET) -> np.ndarray:
    """Put the entire budget on the top-ranked item."""
    out = np.zeros(len(scores), dtype=int)
    out[0] = budget
    return out


def uniform(scores: np.ndarray, budget: int = DEFAULT_BUDGET) -> np.ndarray:
    """Spread the budget as evenly as possible across all K positions.

    Remainders are pushed to the highest-ranked items.
    """
    k = len(scores)
    base, remainder = divmod(budget, k)
    out = np.full(k, base, dtype=int)
    out[:remainder] += 1
    return out


def top_n_uniform(
    scores: np.ndarray, budget: int = DEFAULT_BUDGET, *, n: int = 5
) -> np.ndarray:
    """Spread the budget evenly across the top ``n`` items (the rest stay 0)."""
    if n < 1:
        raise ValueError("n must be >= 1")
    n = min(n, len(scores))
    out = np.zeros(len(scores), dtype=int)
    base, remainder = divmod(budget, n)
    out[:n] = base
    out[:remainder] += 1
    return out


def proportional(scores: np.ndarray, budget: int = DEFAULT_BUDGET) -> np.ndarray:
    """Allocate proportionally to ``scores``, then round and rebalance."""
    if scores.sum() <= 0:
        return uniform(scores, budget)
    weights = scores / scores.sum()
    raw = np.round(weights * budget).astype(int)
    return _rebalance(raw, budget)


def proportional_polynomial(
    scores: np.ndarray, budget: int = DEFAULT_BUDGET, *, exponent: float = 1.2
) -> np.ndarray:
    """Proportional allocation with extra polynomial bias toward top ranks."""
    k = len(scores)
    rank_bias = (np.arange(k, 0, -1, dtype=float)) ** exponent
    weighted = scores * rank_bias
    if weighted.sum() <= 0:
        return uniform(scores, budget)
    weighted = weighted * (budget / weighted.sum())
    return _rebalance(np.round(weighted).astype(int), budget)


def proportional_exponential(
    scores: np.ndarray, budget: int = DEFAULT_BUDGET, *, base: float = np.e
) -> np.ndarray:
    """Proportional allocation with exponential bias toward top ranks."""
    k = len(scores)
    rank_bias = base ** np.arange(k, 0, -1, dtype=float)
    weighted = scores * rank_bias
    if weighted.sum() <= 0:
        return uniform(scores, budget)
    weighted = weighted * (budget / weighted.sum())
    return _rebalance(np.round(weighted).astype(int), budget)


def _rebalance(allocation: np.ndarray, budget: int) -> np.ndarray:
    """Adjust an integer allocation so it sums to ``budget`` exactly.

    Overflow is taken from the lowest-ranked non-zero entries; underflow is
    added to the highest-ranked entry. Always produces a non-negative result.
    """
    allocation = allocation.copy()
    allocation[allocation < 0] = 0
    diff = int(allocation.sum()) - budget
    if diff > 0:
        for i in range(len(allocation) - 1, -1, -1):
            if diff <= 0:
                break
            take = min(allocation[i], diff)
            allocation[i] -= take
            diff -= take
    elif diff < 0:
        allocation[0] += -diff
    return allocation


__all__ = [
    "DEFAULT_BUDGET",
    "validate_allocation",
    "winner_takes_all",
    "uniform",
    "top_n_uniform",
    "proportional",
    "proportional_polynomial",
    "proportional_exponential",
]
