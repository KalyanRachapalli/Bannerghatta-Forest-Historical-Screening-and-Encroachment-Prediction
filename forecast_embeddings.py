"""Train-only dimensionality reduction for optional raster embeddings."""
from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA


def fit_embedding_pca(train_embeddings: np.ndarray, values: np.ndarray, *, max_components: int = 16,
                     seed: int = 42):
    """Fit PCA on TRAIN embeddings only, then transform any supplied rows.

    ``values`` may be train, validation, TEST, or inference embeddings. It is
    never passed to ``PCA.fit``. This helper does not download or acquire data.
    """
    train = np.asarray(train_embeddings, dtype=np.float32)
    values = np.asarray(values, dtype=np.float32)
    if train.ndim != 2 or values.ndim != 2 or train.shape[1] != values.shape[1]:
        raise ValueError("train and transform embeddings must be 2-D with matching band counts")
    if len(train) < 2 or train.shape[1] < 1 or not np.isfinite(train).all() or not np.isfinite(values).all():
        raise ValueError("PCA needs at least two finite TRAIN rows and finite transform rows")
    if not 1 <= max_components <= 16:
        raise ValueError("max_components must be between 1 and 16")
    count = min(max_components, train.shape[1], len(train) - 1)
    reducer = PCA(n_components=count, svd_solver="full", random_state=seed)
    reducer.fit(train)
    return reducer, reducer.transform(values).astype(np.float32)
