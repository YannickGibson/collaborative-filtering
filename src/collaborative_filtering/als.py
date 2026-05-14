"""Alternating Least Squares recommender for implicit-feedback data."""

from __future__ import annotations

from typing import Sequence

import numpy as np

from .base import BaseRecommender
from .data import build_sparse_matrix


class ALSRecommender(BaseRecommender):
    """Matrix-factorization recommender trained by Alternating Least Squares.

    Thin wrapper around :class:`implicit.als.AlternatingLeastSquares` that
    exposes a consistent ``fit`` / ``predict`` / ``recommend`` interface and
    returns NumPy arrays.
    """

    def __init__(
        self,
        factors: int = 50,
        iterations: int = 20,
        regularization: float = 0.01,
        random_state: int | None = None,
        use_gpu: bool = False,
    ) -> None:
        from implicit.als import AlternatingLeastSquares  # imported lazily

        self.factors = factors
        self.iterations = iterations
        self.regularization = regularization
        self.random_state = random_state
        self._model = AlternatingLeastSquares(
            factors=factors,
            iterations=iterations,
            regularization=regularization,
            random_state=random_state,
            use_gpu=use_gpu,
        )
        self.user_factors: np.ndarray | None = None
        self.item_factors: np.ndarray | None = None

    def fit(self, interactions) -> "ALSRecommender":
        matrix = build_sparse_matrix(interactions)
        self._model.fit(matrix, show_progress=False)
        self.user_factors = _to_numpy(self._model.user_factors)
        self.item_factors = _to_numpy(self._model.item_factors)
        return self

    def predict_all(
        self,
        users: Sequence[int] | np.ndarray,
        items: Sequence[int] | np.ndarray,
    ) -> np.ndarray:
        self._check_fitted()
        users = np.asarray(users, dtype=np.int64)
        items = np.asarray(items, dtype=np.int64)
        return self.user_factors[users] @ self.item_factors[items].T

    def _check_fitted(self) -> None:
        if self.user_factors is None or self.item_factors is None:
            raise RuntimeError("Model is not fitted; call fit() first.")

    def _num_items(self) -> int:
        self._check_fitted()
        return self.item_factors.shape[0]


def _to_numpy(arr) -> np.ndarray:
    """Convert implicit's GPU/CPU tensor wrappers to ndarray."""
    if isinstance(arr, np.ndarray):
        return arr
    if hasattr(arr, "to_numpy"):
        return arr.to_numpy()
    return np.asarray(arr)
