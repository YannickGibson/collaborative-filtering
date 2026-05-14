import numpy as np
import pytest

from collaborative_filtering import ALSRecommender


def test_fit_sets_factor_shapes(synthetic_interactions):
    data = synthetic_interactions
    model = ALSRecommender(factors=8, iterations=10, random_state=0)
    model.fit(data["pairs"])
    assert model.user_factors.shape == (data["num_users"], 8)
    assert model.item_factors.shape == (data["num_items"], 8)


def test_predict_returns_scalar(synthetic_interactions):
    model = ALSRecommender(factors=8, iterations=5, random_state=0)
    model.fit(synthetic_interactions["pairs"])
    score = model.predict(0, 0)
    assert isinstance(score, float)


def test_predict_all_shape(synthetic_interactions):
    model = ALSRecommender(factors=8, iterations=5, random_state=0)
    model.fit(synthetic_interactions["pairs"])
    matrix = model.predict_all([0, 1, 2], [0, 1, 2, 3])
    assert matrix.shape == (3, 4)


def test_recommend_returns_distinct_items(synthetic_interactions):
    model = ALSRecommender(factors=8, iterations=5, random_state=0)
    model.fit(synthetic_interactions["pairs"])
    top = model.recommend(0, k=5)
    items = [item for item, _ in top]
    assert len(top) == 5
    assert len(set(items)) == 5
    # Scores should be sorted descending.
    scores = [score for _, score in top]
    assert scores == sorted(scores, reverse=True)


def test_predict_before_fit_raises():
    model = ALSRecommender(factors=4, iterations=2)
    with pytest.raises(RuntimeError):
        model.predict(0, 0)


def test_learns_user_preferences():
    """ALS should score a user's training items higher than unobserved items."""
    # User 0 interacts with items 0-4; user 1 interacts with items 5-9.
    pairs = np.array(
        [[0, i] for i in range(5)] + [[1, i] for i in range(5, 10)]
    )
    model = ALSRecommender(
        factors=4, iterations=30, regularization=0.01, random_state=0
    )
    model.fit(pairs)

    # Mean score on user 0's positive items should exceed mean on user 1's.
    pos = model.predict_all([0], np.arange(0, 5)).mean()
    neg = model.predict_all([0], np.arange(5, 10)).mean()
    assert pos > neg
