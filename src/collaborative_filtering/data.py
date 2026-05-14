"""Data utilities for converting user-item interactions into sparse matrices."""

from __future__ import annotations

import os
from typing import Iterable, Union

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix, issparse

Interactions = Union[
    np.ndarray,
    Iterable[tuple[int, int]],
    csr_matrix,
    str,
    "os.PathLike[str]",
]


def build_sparse_matrix(
    interactions: Interactions,
    *,
    num_users: int | None = None,
    num_items: int | None = None,
    dtype=np.float32,
) -> csr_matrix:
    """Build a binary user-item interaction matrix in CSR format.

    Accepts:
        - a 2D ndarray with shape (N, 2) of (user_id, item_id) pairs,
        - any iterable yielding (user_id, item_id) tuples,
        - a path to a ``.npy`` file containing the same Nx2 array,
        - an already-built scipy sparse matrix (returned as CSR).

    Repeat interactions collapse to 1 (binary). Provide ``num_users`` /
    ``num_items`` to enforce a specific matrix shape; otherwise it is inferred
    from the maximum id observed.
    """
    if issparse(interactions):
        return interactions.tocsr().astype(dtype)

    if isinstance(interactions, (str, os.PathLike)):
        pairs = np.load(os.fspath(interactions))
    elif isinstance(interactions, np.ndarray):
        pairs = interactions
    else:
        pairs = np.asarray(list(interactions))

    if pairs.ndim != 2 or pairs.shape[1] != 2:
        raise ValueError(
            f"interactions must have shape (N, 2); got {pairs.shape}"
        )

    user_ids = pairs[:, 0].astype(np.int64)
    item_ids = pairs[:, 1].astype(np.int64)

    inferred_users = int(user_ids.max()) + 1 if len(user_ids) else 0
    inferred_items = int(item_ids.max()) + 1 if len(item_ids) else 0
    shape = (
        max(num_users or 0, inferred_users),
        max(num_items or 0, inferred_items),
    )

    values = np.ones(len(user_ids), dtype=dtype)
    matrix = coo_matrix((values, (user_ids, item_ids)), shape=shape)
    # Summing duplicates is implicit on conversion; clamp to binary.
    csr = matrix.tocsr()
    csr.data = np.minimum(csr.data, 1)
    return csr
