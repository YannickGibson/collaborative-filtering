import numpy as np
import pytest

from collaborative_filtering import confidence


@pytest.fixture
def scores():
    return np.array([0.9, 0.7, 0.5, 0.3, 0.2, 0.1, 0.05, 0.01], dtype=float)


STRATEGIES = [
    ("winner_takes_all", confidence.winner_takes_all, {}),
    ("uniform", confidence.uniform, {}),
    ("top_n_uniform", confidence.top_n_uniform, {"n": 3}),
    ("proportional", confidence.proportional, {}),
    ("proportional_polynomial", confidence.proportional_polynomial, {}),
    ("proportional_exponential", confidence.proportional_exponential, {}),
]


@pytest.mark.parametrize("name,fn,kwargs", STRATEGIES)
def test_strategy_sums_to_budget(name, fn, kwargs, scores):
    out = fn(scores, budget=25, **kwargs)
    assert out.shape == scores.shape
    assert out.sum() == 25
    assert (out >= 0).all()
    assert out.dtype.kind in "iu"
    confidence.validate_allocation(out, budget=25)


def test_winner_takes_all_puts_everything_on_top(scores):
    out = confidence.winner_takes_all(scores, budget=25)
    assert out[0] == 25
    assert (out[1:] == 0).all()


def test_uniform_spreads_evenly():
    scores = np.linspace(1, 0, 5)
    out = confidence.uniform(scores, budget=25)
    assert (out == 5).all()


def test_uniform_handles_remainder():
    scores = np.linspace(1, 0, 4)
    out = confidence.uniform(scores, budget=10)
    # 10 / 4 = 2 remainder 2 -> [3, 3, 2, 2]
    assert out.tolist() == [3, 3, 2, 2]


def test_top_n_uniform_zeros_outside_top(scores):
    out = confidence.top_n_uniform(scores, budget=12, n=3)
    assert (out[:3] > 0).all()
    assert (out[3:] == 0).all()
    assert out.sum() == 12


def test_proportional_respects_zero_scores():
    scores = np.zeros(5)
    out = confidence.proportional(scores, budget=25)
    assert out.sum() == 25
    assert (out >= 0).all()


def test_validate_rejects_negative():
    bad = np.array([26, -1, 0])
    with pytest.raises(AssertionError):
        confidence.validate_allocation(bad, budget=25)


def test_validate_rejects_wrong_sum():
    bad = np.array([10, 5, 5])
    with pytest.raises(AssertionError):
        confidence.validate_allocation(bad, budget=25)


def test_custom_budget():
    scores = np.array([1.0, 0.5, 0.1])
    out = confidence.proportional(scores, budget=100)
    assert out.sum() == 100
