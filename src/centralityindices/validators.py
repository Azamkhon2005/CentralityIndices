from __future__ import annotations

from typing import Optional

import numpy as np
from scipy.sparse import issparse

from .exceptions import (
    InvalidGraphError,
    InvalidParameterError,
    InvalidQuotaError,
    InvalidVertexError,
)


def validate_matrix(W) -> None:
    """Check that W is a non-empty square matrix with non-negative weights."""
    if W is None:
        raise InvalidGraphError("W must not be None")

    if issparse(W):
        if W.ndim != 2 or W.shape[0] != W.shape[1] or W.shape[0] == 0:
            raise InvalidGraphError(
                f"W must be a non-empty square matrix, got shape {W.shape}"
            )
        from scipy.sparse import csc_array
        A = csc_array(W, dtype=np.float64)
        A.sum_duplicates()
        A.eliminate_zeros()
        if A.nnz > 0 and np.any(A.data < 0):
            raise InvalidGraphError("Negative weights are not supported")
    else:
        try:
            A = np.asarray(W, dtype=np.float64)
        except (TypeError, ValueError) as e:
            raise InvalidGraphError(f"W cannot be converted to a numeric array: {e}") from e

        if A.ndim != 2 or A.shape[0] != A.shape[1] or A.shape[0] == 0:
            raise InvalidGraphError(
                f"W must be a non-empty square matrix, got shape {A.shape}"
            )
        if np.any(A < 0):
            raise InvalidGraphError("Negative weights are not supported")


def validate_vertex(i: int, n: int) -> None:
    """Check that vertex index i is a valid integer within [0, n-1]."""
    if not isinstance(i, (int, np.integer)):
        raise InvalidVertexError(
            f"Vertex index must be an integer, got {type(i).__name__}"
        )
    if not (0 <= int(i) < n):
        raise InvalidVertexError(
            f"Vertex index {i} is out of range [0, {n - 1}]"
        )


def validate_quota(q) -> None:
    """Check that quota q is a non-negative number."""
    if not isinstance(q, (int, float, np.integer, np.floating)):
        raise InvalidQuotaError(
            f"Quota must be a numeric value, got {type(q).__name__}"
        )
    if float(q) < 0:
        raise InvalidQuotaError(
            f"Quota must be non-negative, got {q}"
        )


def validate_k(k: Optional[int], n: int) -> None:
    """Check that k is either None or a positive integer not exceeding n."""
    if k is None:
        return
    if not isinstance(k, (int, np.integer)):
        raise InvalidParameterError(
            f"k must be a positive integer or None, got {type(k).__name__}"
        )
    if int(k) < 1:
        raise InvalidParameterError(
            f"k must be a positive integer, got {k}"
        )
    if int(k) > n:
        raise InvalidParameterError(
            f"k={k} exceeds the number of vertices n={n}"
        )


def validate_restrict_flag(flag) -> None:
    """Check that restrict_to_in_neighbors is a boolean."""
    if not isinstance(flag, bool):
        raise InvalidParameterError(
            f"restrict_to_in_neighbors must be bool, got {type(flag).__name__}"
        )
