# collaborative-filtering

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![Tests](https://github.com/yannickgibson/collaborative-filtering/actions/workflows/tests.yml/badge.svg)](https://github.com/yannickgibson/collaborative-filtering/actions/workflows/tests.yml)

A small, well-tested Python toolkit for **implicit-feedback collaborative filtering**. Train matrix-factorization recommenders, blend them with linear ensembles, and allocate a fixed "confidence budget" across your top-K predictions.

## Why this library?

There are heavyweight recommender frameworks (LightFM, Surprise, RecBole, ...) and there is the raw `implicit` library. This sits in between: a friendly, consistent `fit / predict / recommend` interface across ALS and SVD, plus a *confidence-allocation* module rarely found elsewhere - useful when a downstream system gives you a fixed budget of "votes" to distribute across recommendations.

## Install

```bash
git clone https://github.com/yannickgibson/collaborative-filtering.git
cd collaborative-filtering
pip install -e ".[dev]"
```

Once published to PyPI it will simply be:

```bash
pip install collaborative-filtering
```

## Quickstart

```python
import numpy as np
from collaborative_filtering import (
    ALSRecommender, SVDRecommender, LinearEnsembleRecommender,
    confidence, metrics,
)

# (user_id, item_id) interaction pairs - any iterable, ndarray, or .npy path.
pairs = np.array([[0, 1], [0, 2], [1, 0], [1, 3], [2, 1], [2, 3]])

als = ALSRecommender(factors=16, iterations=20, random_state=0).fit(pairs)
svd = SVDRecommender(factors=16).fit(pairs)

# Blend the two: 70 % ALS, 30 % SVD.
model = LinearEnsembleRecommender.from_pair(als, svd, alpha=0.7)

top_5 = model.recommend(user_id=0, k=5)
# -> [(item_id, score), (item_id, score), ...]

# Distribute a 25-point "confidence budget" across the top-5.
scores = np.array([s for _, s in top_5])
allocation = confidence.proportional_polynomial(scores, budget=25)
# -> e.g. array([10, 7, 4, 3, 1])

# Evaluate against a known relevant set.
recommended = [i for i, _ in top_5]
metrics.precision_at_k(recommended, relevant={0, 3}, k=5)
```

A full runnable script lives in [`examples/quickstart.py`](examples/quickstart.py).

## Features

- **`ALSRecommender`** - implicit-feedback Alternating Least Squares (wraps the [`implicit`](https://github.com/benfred/implicit) library).
- **`SVDRecommender`** - truncated SVD on the sparse interaction matrix (`scipy.sparse.linalg.svds`).
- **`LinearEnsembleRecommender`** - weighted blend of any pre-fitted models.
- **`confidence`** - integer budget-allocation strategies (`winner_takes_all`, `uniform`, `top_n_uniform`, `proportional`, `proportional_polynomial`, `proportional_exponential`).
- **`metrics`** - `precision_at_k`, `recall_at_k`, `hit_rate`, `mean_reciprocal_rank`, `mean_precision_at_k`.
- **`build_sparse_matrix`** - turn ndarray / iterable / `.npy` path into a CSR matrix.

## API reference

### Recommenders

| Class | Notes |
| --- | --- |
| `ALSRecommender(factors, iterations, regularization, random_state)` | Implicit-feedback matrix factorization. |
| `SVDRecommender(factors, solver)` | Truncated SVD on the binary matrix. |
| `LinearEnsembleRecommender(models, weights)` | Weighted combination of pre-fitted models. Use `.from_pair(a, b, alpha)` for two-model interpolation. |

Every recommender exposes the same surface:

```python
model.fit(interactions)              # interactions: ndarray Nx2 | iterable | sparse | .npy path
model.predict(user_id, item_id)      # -> float
model.predict_all(users, items)      # -> (len(users), len(items)) ndarray
model.recommend(user_id, k=10)       # -> list[(item_id, score)]
```

### Confidence allocation

Each function returns a non-negative integer vector that sums to `budget`:

```python
confidence.winner_takes_all(scores, budget=25)
confidence.uniform(scores, budget=25)
confidence.top_n_uniform(scores, budget=25, n=5)
confidence.proportional(scores, budget=25)
confidence.proportional_polynomial(scores, budget=25, exponent=1.2)
confidence.proportional_exponential(scores, budget=25, base=np.e)
```

`scores` should be sorted descending (typically your `model.recommend(...)` scores).

### Metrics

```python
metrics.precision_at_k(recommended, relevant, k)
metrics.recall_at_k(recommended, relevant, k)
metrics.hit_rate(recommended, relevant, k)
metrics.mean_reciprocal_rank(recommended, relevant)
metrics.mean_precision_at_k(list_of_recs, list_of_relevants, k)
```

## Development

```bash
pip install -e ".[dev]"
pytest -q
```

The full suite is synthetic-data based and runs in well under a second. CI runs on Python 3.10, 3.11, and 3.12.

## License

[MIT](LICENSE). See `LICENSE` for the full text.
