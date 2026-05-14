"""Shared interface for recommenders."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Sequence

import numpy as np


class BaseRecommender(ABC):
    """Abstract base class for collaborative-filtering recommenders.

    Concrete subclasses implement :meth:`fit` and :meth:`predict_all`; the
    other methods are derived from them.
    """

    @abstractmethod
    def fit(self, interactions) -> "BaseRecommender":
        """Train the model on user-item interactions.

        ``interactions`` may be any value accepted by
        :func:`collaborative_filtering.data.build_sparse_matrix`.
        """

    @abstractmethod
    def predict_all(
        self,
        users: Sequence[int] | np.ndarray,
        items: Sequence[int] | np.ndarray,
    ) -> np.ndarray:
        """Return a ``(len(users), len(items))`` score matrix."""

    def predict(self, user_id: int, item_id: int) -> float:
        """Predict the score of a single (user, item) pair."""
        return float(self.predict_all([user_id], [item_id])[0, 0])

    def recommend(
        self,
        user_id: int,
        k: int = 10,
        *,
        candidate_items: Sequence[int] | np.ndarray | None = None,
    ) -> list[tuple[int, float]]:
        """Return the top-``k`` items for ``user_id`` as (item_id, score)."""
        if candidate_items is None:
            candidate_items = np.arange(self._num_items())
        else:
            candidate_items = np.asarray(candidate_items)

        scores = self.predict_all([user_id], candidate_items)[0]
        k = min(k, len(candidate_items))
        top_idx = np.argpartition(-scores, k - 1)[:k]
        top_idx = top_idx[np.argsort(-scores[top_idx])]
        return [(int(candidate_items[i]), float(scores[i])) for i in top_idx]

    def _num_items(self) -> int:
        raise NotImplementedError(
            "Subclasses must implement _num_items() to support recommend() "
            "without explicit candidate_items."
        )
