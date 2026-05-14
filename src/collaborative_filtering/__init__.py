"""Lightweight collaborative-filtering toolkit.

Public API:
    * :class:`ALSRecommender` - implicit-feedback ALS via the ``implicit`` library
    * :class:`SVDRecommender` - truncated SVD via ``scipy.sparse.linalg.svds``
    * :class:`LinearEnsembleRecommender` - weighted blend of recommenders
    * :func:`build_sparse_matrix` - turn interactions into a CSR matrix
    * :mod:`confidence` - budget allocation strategies for top-K recommendations
    * :mod:`metrics` - ranking metrics (precision@k, recall@k, MRR, ...)
"""

from . import confidence, metrics
from .als import ALSRecommender
from .base import BaseRecommender
from .data import build_sparse_matrix
from .ensemble import LinearEnsembleRecommender
from .svd import SVDRecommender

__version__ = "0.1.0"

__all__ = [
    "ALSRecommender",
    "SVDRecommender",
    "LinearEnsembleRecommender",
    "BaseRecommender",
    "build_sparse_matrix",
    "confidence",
    "metrics",
    "__version__",
]
