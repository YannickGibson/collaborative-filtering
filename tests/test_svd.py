import numpy as np
import pytest

from collaborative_filtering import SVDRecommender


def test_fit_sets_factor_shapes(synthetic_interactions):
    data = synthetic_interactions
    model = SVDRecommender(factors=8)
    model.fit(data["pairs"])
    assert model.user_factors.shape == (data["num_users"], 8)
    assert model.item_factors.shape == (data["num_items"], 8)
    assert model.sigma.shape == (8,)
    # Sigma should be sorted descending.
    assert (np.diff(model.sigma) <= 0).all()


def test_predict_all_shape(synthetic_interactions):
    model = SVDRecommender(factors=8)
    model.fit(synthetic_interactions["pairs"])
    matrix = model.predict_all([0, 1], [0, 1, 2])
    assert matrix.shape == (2, 3)


def test_recommend_returns_top_k(synthetic_interactions):
    model = SVDRecommender(factors=8)
    model.fit(synthetic_interactions["pairs"])
    top = model.recommend(0, k=5)
    assert len(top) == 5
    items = [i for i, _ in top]
    assert len(set(items)) == 5
    scores = [s for _, s in top]
    assert scores == sorted(scores, reverse=True)


def test_predict_before_fit_raises():
    model = SVDRecommender(factors=4)
    with pytest.raises(RuntimeError):
        model.predict(0, 0)


def test_too_small_matrix_raises():
    model = SVDRecommender(factors=8)
    with pytest.raises(ValueError):
        model.fit(np.array([[0, 0]]))


def test_learns_user_preferences():
    """SVD should score a user's training items higher than unobserved items."""
    # Three "cohorts" of users, each consuming disjoint item blocks.
    pairs = []
    for user in range(9):
        cohort = user // 3
        for item in range(cohort * 5, cohort * 5 + 5):
            pairs.append([user, item])
    pairs = np.array(pairs)
    model = SVDRecommender(factors=3)
    model.fit(pairs)

    # User 0 belongs to cohort 0 (items 0-4); items 5-14 should score lower.
    pos = model.predict_all([0], np.arange(0, 5)).mean()
    neg = model.predict_all([0], np.arange(5, 15)).mean()
    assert pos > neg
