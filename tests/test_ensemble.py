import numpy as np
import pytest

from collaborative_filtering import LinearEnsembleRecommender
from collaborative_filtering.base import BaseRecommender


class ConstModel(BaseRecommender):
    """Tiny stub: every (user, item) returns the same value."""

    def __init__(self, value: float, num_items: int = 10):
        self.value = float(value)
        self.num_items_ = num_items

    def fit(self, interactions):
        return self

    def predict_all(self, users, items):
        return np.full((len(list(users)), len(list(items))), self.value)

    def _num_items(self):
        return self.num_items_


def test_pair_alpha_one_reduces_to_first():
    a = ConstModel(1.0)
    b = ConstModel(5.0)
    ens = LinearEnsembleRecommender.from_pair(a, b, alpha=1.0)
    out = ens.predict_all([0], [0])
    assert out[0, 0] == pytest.approx(1.0)


def test_pair_alpha_zero_reduces_to_second():
    a = ConstModel(1.0)
    b = ConstModel(5.0)
    ens = LinearEnsembleRecommender.from_pair(a, b, alpha=0.0)
    out = ens.predict_all([0], [0])
    assert out[0, 0] == pytest.approx(5.0)


def test_pair_weighted_average():
    a = ConstModel(1.0)
    b = ConstModel(5.0)
    ens = LinearEnsembleRecommender.from_pair(a, b, alpha=0.25)
    out = ens.predict_all([0], [0])
    assert out[0, 0] == pytest.approx(0.25 * 1.0 + 0.75 * 5.0)


def test_three_model_ensemble_normalises_weights():
    models = [ConstModel(1.0), ConstModel(2.0), ConstModel(3.0)]
    ens = LinearEnsembleRecommender(models, weights=[2, 2, 4])
    # Normalised weights: 0.25, 0.25, 0.5 -> expected mean: 0.25+0.5+1.5 = 2.25
    out = ens.predict_all([0], [0])
    assert out[0, 0] == pytest.approx(2.25)


def test_requires_two_models():
    with pytest.raises(ValueError):
        LinearEnsembleRecommender([ConstModel(1.0)])


def test_rejects_negative_weights():
    with pytest.raises(ValueError):
        LinearEnsembleRecommender(
            [ConstModel(1.0), ConstModel(2.0)], weights=[-1, 2]
        )


def test_rejects_bad_alpha():
    with pytest.raises(ValueError):
        LinearEnsembleRecommender.from_pair(ConstModel(1.0), ConstModel(2.0), alpha=1.5)


def test_recommend_works_through_ensemble():
    a = ConstModel(1.0, num_items=8)
    b = ConstModel(2.0, num_items=8)
    ens = LinearEnsembleRecommender.from_pair(a, b, alpha=0.5)
    top = ens.recommend(0, k=3)
    assert len(top) == 3
