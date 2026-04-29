from __future__ import annotations

from typing import Union

import numpy as np
from scipy.sparse import csc_array, issparse

from ._types import DenseMatrix

DEFAULT_DENSITY_THRESHOLD = 0.1


def compute_density(W) -> float:
    """
    Return the fraction of non-zero elements in W.

    For a sparse matrix uses .nnz; for a dense array counts directly.
    """
    if issparse(W):
        total = W.shape[0] * W.shape[1]
        return W.nnz / total if total > 0 else 0.0
    else:
        A = np.asarray(W)
        total = A.size
        return float(np.count_nonzero(A)) / total if total > 0 else 0.0


def select_backend(
    W,
    density_threshold: float = DEFAULT_DENSITY_THRESHOLD,
) -> Union[DenseMatrix, csc_array]:
    """
    Choose dense or sparse storage based on graph density.

    If density < density_threshold  →  sparse (CSC)
    If density >= density_threshold →  dense (numpy array)

    The threshold is applied regardless of the input type, so a dense
    numpy array can be converted to sparse and vice versa.

    Parameters
    ----------
    W:
        Raw adjacency matrix (any array-like or scipy sparse).
    density_threshold:
        Fraction of non-zero elements below which sparse storage is chosen.
        Must be in (0, 1].  Default: 0.1 (10 %).

    Returns
    -------
    numpy ndarray or scipy csc_array
    """
    density = compute_density(W)

    if density < density_threshold:
        A = csc_array(W, dtype=np.float64)
        A.sum_duplicates()
        A.eliminate_zeros()
        A.sort_indices()
        return A
    else:
        if issparse(W):
            return np.asarray(W.toarray(), dtype=np.float64)
        return np.asarray(W, dtype=np.float64)
