"""Truncated SVD recommender for binary interaction matrices."""

from __future__ import annotations

from typing import Sequence

import numpy as np
from scipy.sparse.linalg import svds

from .base import BaseRecommender
from .data import build_sparse_matrix


class SVDRecommender(BaseRecommender):
    """Recommender based on truncated singular value decomposition.

    Factorises the user-item matrix ``R`` as ``U @ diag(sigma) @ V.T`` using
    :func:`scipy.sparse.linalg.svds`. Predictions are dot products on the
    sigma-weighted user factors.
    """

    def __init__(self, factors: int = 50, solver: str = "lobpcg") -> None:
        self.factors = factors
        self.solver = solver
        self.user_factors: np.ndarray | None = None
        self.item_factors: np.ndarray | None = None
        self.sigma: np.ndarray | None = None

    def fit(self, interactions) -> "SVDRecommender":
        matrix = build_sparse_matrix(interactions).astype(np.float64)
        # svds requires k < min(matrix.shape).
        k = min(self.factors, min(matrix.shape) - 1)
        if k < 1:
            raise ValueError(
                "Interaction matrix is too small for SVD; need at least "
                "2 users and 2 items."
            )
        u, sigma, vt = svds(matrix, k=k, solver=self.solver)
        order = np.argsort(sigma)[::-1]
        self.user_factors = u[:, order]
        self.sigma = sigma[order]
        self.item_factors = vt[order, :].T
        return self

    def predict_all(
        self,
        users: Sequence[int] | np.ndarray,
        items: Sequence[int] | np.ndarray,
    ) -> np.ndarray:
        self._check_fitted()
        users = np.asarray(users, dtype=np.int64)
        items = np.asarray(items, dtype=np.int64)
        weighted = self.user_factors[users] * self.sigma
        return weighted @ self.item_factors[items].T

    def _check_fitted(self) -> None:
        if self.user_factors is None or self.item_factors is None:
            raise RuntimeError("Model is not fitted; call fit() first.")

    def _num_items(self) -> int:
        self._check_fitted()
        return self.item_factors.shape[0]
