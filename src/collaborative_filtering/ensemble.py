"""Linear ensemble of multiple recommenders."""

from __future__ import annotations

from typing import Sequence

import numpy as np

from .base import BaseRecommender


class LinearEnsembleRecommender(BaseRecommender):
    """Weighted linear combination of pre-fitted recommenders.

    Each model contributes ``weight_i * model_i.predict_all(...)``. Weights are
    normalised to sum to 1, so they describe relative contributions rather
    than absolute scales.
    """

    def __init__(
        self,
        models: Sequence[BaseRecommender],
        weights: Sequence[float] | None = None,
    ) -> None:
        if len(models) < 2:
            raise ValueError("An ensemble needs at least two models.")
        if weights is None:
            weights = [1.0 / len(models)] * len(models)
        if len(weights) != len(models):
            raise ValueError(
                f"weights length ({len(weights)}) must match models length "
                f"({len(models)})."
            )
        weights_arr = np.asarray(weights, dtype=np.float64)
        if np.any(weights_arr < 0):
            raise ValueError("weights must be non-negative.")
        total = weights_arr.sum()
        if total == 0:
            raise ValueError("weights must sum to a positive value.")
        self.models = list(models)
        self.weights = weights_arr / total

    @classmethod
    def from_pair(
        cls,
        model_a: BaseRecommender,
        model_b: BaseRecommender,
        alpha: float = 0.5,
    ) -> "LinearEnsembleRecommender":
        """Interpolate two models as ``alpha * a + (1 - alpha) * b``."""
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha must be in [0, 1].")
        return cls([model_a, model_b], weights=[alpha, 1 - alpha])

    def fit(self, interactions) -> "LinearEnsembleRecommender":
        """No-op: component models are expected to be pre-fitted."""
        return self

    def predict_all(
        self,
        users: Sequence[int] | np.ndarray,
        items: Sequence[int] | np.ndarray,
    ) -> np.ndarray:
        result = None
        for weight, model in zip(self.weights, self.models):
            piece = weight * model.predict_all(users, items)
            result = piece if result is None else result + piece
        return result

    def _num_items(self) -> int:
        return min(model._num_items() for model in self.models)
