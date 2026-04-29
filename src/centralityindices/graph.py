from __future__ import annotations

from itertools import combinations
from math import fsum
from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Tuple, Union

import numpy as np
from numpy.typing import ArrayLike
from scipy.sparse import csc_array, issparse

from ._types import DenseMatrix, Quota
from ._utils import DEFAULT_DENSITY_THRESHOLD, select_backend


class GraphMatrix:
    """
    Manages a weighted directed graph stored as a matrix (dense or sparse).

    The storage backend (dense numpy array vs sparse CSC matrix) is chosen
    automatically based on graph density unless an explicit backend is forced.

    Provides low-level access to column profiles, neighbour lists, and
    in-weights.  Input is assumed to be pre-validated.
    """

    def __init__(
        self,
        W: ArrayLike,
        density_threshold: float = DEFAULT_DENSITY_THRESHOLD,
    ) -> None:
        self._density_threshold = density_threshold
        self._dense: Optional[DenseMatrix] = None
        self._sparse: Optional[csc_array] = None
        self.W: Union[DenseMatrix, csc_array]
        self._sparse_col_cache: Dict[int, Tuple[np.ndarray, np.ndarray, Dict[int, float], float]] = {}

        A = select_backend(W, density_threshold)
        self._is_sparse: bool = issparse(A)

        if self._is_sparse:
            self._sparse = A  # type: ignore[assignment]
            self.W = A
        else:
            self._dense = A  # type: ignore[assignment]
            self.W = A

        self.n: int = A.shape[0]
        self._total_edge_weight: float = float(A.sum())

    @property
    def is_sparse(self) -> bool:
        return self._is_sparse

    def _dense_matrix(self) -> DenseMatrix:
        if self._dense is None:
            raise RuntimeError("Dense backend is not initialized")
        return self._dense

    def _sparse_matrix(self) -> csc_array:
        if self._sparse is None:
            raise RuntimeError("Sparse backend is not initialized")
        return self._sparse

    def _get_sparse_column_cache(
        self, i: int
    ) -> Tuple[np.ndarray, np.ndarray, Dict[int, float], float]:
        cached = self._sparse_col_cache.get(i)
        if cached is not None:
            return cached

        A = self._sparse_matrix()
        start = int(A.indptr[i])
        end = int(A.indptr[i + 1])

        rows = A.indices[start:end]
        vals = A.data[start:end]
        total_sum = float(vals.sum())

        positive_mask = vals > 0.0
        positive_rows = rows[positive_mask]
        positive_vals = vals[positive_mask]
        row_to_value = {int(r): float(v) for r, v in zip(rows, vals)}

        cached = (positive_rows, positive_vals, row_to_value, total_sum)
        self._sparse_col_cache[i] = cached
        return cached

    def _column_profile(self, i: int, restrict_to_in_neighbors: bool) -> Tuple[np.ndarray, int]:
        if self._is_sparse:
            positive_rows, positive_vals, _, _ = self._get_sparse_column_cache(i)
            positive = np.asarray(positive_vals, dtype=np.float64)
            zero_count = 0 if restrict_to_in_neighbors else self.n - int(positive_rows.size)
        else:
            A = self._dense_matrix()
            col = A[:, i]
            positive = np.asarray(col[col > 0.0], dtype=np.float64)
            zero_count = 0 if restrict_to_in_neighbors else self.n - int(positive.size)

        if positive.size > 1:
            positive = np.sort(positive)[::-1]

        return positive, zero_count

    def in_neighbors(self, i: int) -> List[int]:
        if self._is_sparse:
            positive_rows, _, _, _ = self._get_sparse_column_cache(i)
            return positive_rows.tolist()
        A = self._dense_matrix()
        return np.flatnonzero(A[:, i] > 0.0).tolist()

    def in_weight(self, i: int, S: Iterable[int]) -> float:
        s_list = list(S)
        if not s_list:
            return 0.0
        if self._is_sparse:
            _, _, row_to_value, _ = self._get_sparse_column_cache(i)
            return fsum(row_to_value.get(int(k), 0.0) for k in s_list)
        A = self._dense_matrix()
        idx = np.asarray(s_list, dtype=np.intp)
        return float(A[idx, i].sum())

    def total_in_weight(self, i: int) -> float:
        if self._is_sparse:
            _, _, _, total_sum = self._get_sparse_column_cache(i)
            return total_sum
        A = self._dense_matrix()
        return float(A[:, i].sum())

    def quota_value(self, i: int, q: Quota) -> float:
        qf = float(q)
        if 0.0 < qf < 1.0:
            return qf * self.total_in_weight(i)
        return qf

    def subsets_up_to_k(self, base: Sequence[int], k: Optional[int]) -> Iterator[Tuple[int, ...]]:
        m = len(base)
        kk = m if k is None else max(0, min(int(k), m))
        for r in range(1, kk + 1):
            yield from combinations(base, r)
