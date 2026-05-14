"""End-to-end quickstart for the collaborative-filtering package.

Run with::

    python examples/quickstart.py

Generates a small synthetic interaction dataset, trains ALS and SVD, blends
them with a linear ensemble, and prints the top-5 recommendations for a
sample user.
"""

from __future__ import annotations

import numpy as np

from collaborative_filtering import (
    ALSRecommender,
    LinearEnsembleRecommender,
    SVDRecommender,
    confidence,
    metrics,
)


def synthetic_dataset(seed: int = 7):
    rng = np.random.default_rng(seed)
    num_users, num_items, latent = 100, 50, 6
    u = rng.standard_normal((num_users, latent))
    v = rng.standard_normal((num_items, latent))
    probs = 1.0 / (1.0 + np.exp(-(u @ v.T)))
    pairs = np.argwhere(rng.random(probs.shape) < probs)
    return pairs, num_users, num_items


def main() -> None:
    pairs, num_users, num_items = synthetic_dataset()
    print(f"Dataset: {len(pairs)} interactions, "
          f"{num_users} users, {num_items} items")

    als = ALSRecommender(factors=16, iterations=20, random_state=0).fit(pairs)
    svd = SVDRecommender(factors=16).fit(pairs)
    ensemble = LinearEnsembleRecommender.from_pair(als, svd, alpha=0.7)

    user_id = 0
    top_5 = ensemble.recommend(user_id, k=5)
    print(f"\nTop-5 recommendations for user {user_id}:")
    for item, score in top_5:
        print(f"  item {item:>3}  score {score:+.4f}")

    scores = np.array([s for _, s in top_5])
    allocation = confidence.proportional_polynomial(scores, budget=25)
    print(f"\nConfidence allocation (budget 25): {allocation.tolist()}")
    confidence.validate_allocation(allocation, budget=25)

    recommended_items = [i for i, _ in top_5]
    relevant = {0, 3, 7}  # pretend we know the user's true interests
    print(
        f"\nprecision@5={metrics.precision_at_k(recommended_items, relevant, 5):.2f}"
        f"  recall@5={metrics.recall_at_k(recommended_items, relevant, 5):.2f}"
    )


if __name__ == "__main__":
    main()
