"""Shared fixtures: synthetic interaction data with latent structure."""

from __future__ import annotations

import numpy as np
import pytest


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(42)


@pytest.fixture
def synthetic_interactions(rng) -> dict:
    """Build a small interaction dataset with planted latent factors.

    Returns a dict with:
        - ``pairs``: ndarray of shape (N, 2) of (user, item) interactions
        - ``num_users``, ``num_items``
        - ``user_factors``, ``item_factors``: ground-truth latent factors used
          to generate interaction probabilities (8 latent dims)
    """
    num_users, num_items, latent = 80, 40, 8

    user_factors = rng.standard_normal((num_users, latent)).astype(np.float32)
    item_factors = rng.standard_normal((num_items, latent)).astype(np.float32)

    scores = user_factors @ item_factors.T
    # Logistic-style probability of interaction.
    probs = 1.0 / (1.0 + np.exp(-scores))

    draws = rng.random(probs.shape)
    interactions = np.argwhere(draws < probs)
    return {
        "pairs": interactions,
        "num_users": num_users,
        "num_items": num_items,
        "user_factors": user_factors,
        "item_factors": item_factors,
    }
