import pytest

from collaborative_filtering import metrics


def test_precision_at_k_basic():
    rec = [1, 2, 3, 4, 5]
    rel = {2, 5, 7}
    assert metrics.precision_at_k(rec, rel, k=5) == pytest.approx(2 / 5)
    assert metrics.precision_at_k(rec, rel, k=3) == pytest.approx(1 / 3)


def test_recall_at_k_basic():
    rec = [1, 2, 3, 4, 5]
    rel = {2, 5, 7}
    # Top-5 captures 2 of 3 relevant items.
    assert metrics.recall_at_k(rec, rel, k=5) == pytest.approx(2 / 3)
    assert metrics.recall_at_k(rec, rel, k=2) == pytest.approx(1 / 3)


def test_recall_with_no_relevant_returns_zero():
    assert metrics.recall_at_k([1, 2, 3], [], k=3) == 0.0


def test_hit_rate():
    assert metrics.hit_rate([1, 2, 3], {2}, k=3) == 1.0
    assert metrics.hit_rate([1, 2, 3], {99}, k=3) == 0.0


def test_mrr():
    # First relevant at rank 3 -> 1/3.
    assert metrics.mean_reciprocal_rank([1, 2, 3, 4], {3, 4}) == pytest.approx(1 / 3)
    assert metrics.mean_reciprocal_rank([1, 2], {99}) == 0.0


def test_mean_precision_at_k():
    recs = [[1, 2, 3], [4, 5, 6]]
    rels = [{1}, {5, 6}]
    # precision@3 -> 1/3 and 2/3 -> mean = 0.5
    assert metrics.mean_precision_at_k(recs, rels, k=3) == pytest.approx(0.5)


def test_k_must_be_positive():
    with pytest.raises(ValueError):
        metrics.precision_at_k([1, 2], {1}, k=0)
    with pytest.raises(ValueError):
        metrics.recall_at_k([1, 2], {1}, k=-1)
