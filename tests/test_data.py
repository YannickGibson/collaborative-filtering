import numpy as np
import pytest
from scipy.sparse import csr_matrix

from collaborative_filtering.data import build_sparse_matrix


def test_from_ndarray():
    pairs = np.array([[0, 1], [1, 2], [1, 2], [3, 0]])
    matrix = build_sparse_matrix(pairs)
    assert isinstance(matrix, csr_matrix)
    assert matrix.shape == (4, 3)
    # Duplicate (1, 2) should collapse to 1.
    assert matrix[1, 2] == 1.0
    assert matrix[0, 1] == 1.0
    assert matrix.sum() == 3.0


def test_from_iterable():
    pairs = [(0, 0), (1, 1), (2, 0)]
    matrix = build_sparse_matrix(pairs)
    assert matrix.shape == (3, 2)
    assert matrix[2, 0] == 1.0


def test_from_npy_path(tmp_path):
    pairs = np.array([[0, 0], [1, 1], [2, 2]])
    path = tmp_path / "pairs.npy"
    np.save(path, pairs)
    matrix = build_sparse_matrix(path)
    assert matrix.shape == (3, 3)
    assert np.array_equal(matrix.diagonal(), [1, 1, 1])


def test_explicit_shape_enforced():
    pairs = np.array([[0, 0]])
    matrix = build_sparse_matrix(pairs, num_users=10, num_items=20)
    assert matrix.shape == (10, 20)


def test_passthrough_sparse():
    sparse = csr_matrix(np.eye(4, dtype=np.float32))
    matrix = build_sparse_matrix(sparse)
    assert matrix.shape == (4, 4)
    assert (matrix.toarray() == np.eye(4)).all()


def test_bad_shape_raises():
    with pytest.raises(ValueError):
        build_sparse_matrix(np.array([1, 2, 3]))
