from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np
from numpy.typing import ArrayLike

from ._math import (
    _batch_completion_stats,
    _count_nonempty_subsets_up_to,
    _count_subsets_up_to,
    _sum_subset_sizes_up_to,
)
from ._types import Quota
from ._utils import DEFAULT_DENSITY_THRESHOLD
from .graph import GraphMatrix
from .result import CentralityResult


class _CentralityEngine(GraphMatrix):
    """
    Computes the four centrality indices (BI, PI, wBI1, wBI2) for vertices
    of a weighted directed graph.

    All inputs are assumed to be pre-validated.
    Use :class:`~centralityindices.api.CentralityIndices` for a validated interface.
    """

    def __init__(self, W: ArrayLike, density_threshold: float = DEFAULT_DENSITY_THRESHOLD) -> None:
        super().__init__(W, density_threshold)

    # ------------------------------------------------------------------
    # Brute-force helpers (used in tests / small graphs)
    # ------------------------------------------------------------------

    def BI_i(self, i: int, S: Sequence[int], q: Quota, k: Optional[int] = None) -> int:
        if k is not None and len(S) > k:
            return 0
        qi = self.quota_value(i, q)
        return 1 if self.in_weight(i, S) >= qi else 0

    def pivotal_vertices_in_S(self, i: int, S: Sequence[int], q: Quota, k: Optional[int] = None) -> int:
        if self.BI_i(i, S, q, k) == 0:
            return 0
        s_list = list(S)
        piv = 0
        for j in s_list:
            S_without_j = [x for x in s_list if x != j]
            if self.BI_i(i, S_without_j, q, k) == 0:
                piv += 1
        return piv

    # ------------------------------------------------------------------
    # Fast DFS-based index kernels (operate on sorted weight profiles)
    # ------------------------------------------------------------------

    def _bundle_index_fast_from_profile(
        self,
        positive_weights_desc: np.ndarray,
        quota: float,
        k: Optional[int],
        zero_count: int,
    ) -> int:
        m = int(positive_weights_desc.size)
        total_base = m + zero_count
        kk = total_base if k is None else max(0, min(int(k), total_base))

        if total_base == 0 or kk == 0:
            return 0

        if quota <= 0.0:
            return _count_nonempty_subsets_up_to(total_base, kk)

        if m == 0:
            return 0

        suffix = np.empty(m + 1, dtype=np.float64)
        suffix[m] = 0.0
        suffix[:m] = np.cumsum(positive_weights_desc[::-1])[::-1]

        def dfs(pos: int, taken: int, current_sum: float) -> int:
            if taken > kk:
                return 0
            capacity = kk - taken
            remaining_pos = m - pos
            if current_sum >= quota:
                total_count, _ = _batch_completion_stats(remaining_pos, capacity, zero_count)
                return total_count
            if pos == m:
                return 0
            if current_sum + suffix[pos] < quota:
                return 0
            take = dfs(pos + 1, taken + 1, current_sum + float(positive_weights_desc[pos]))
            skip = dfs(pos + 1, taken, current_sum)
            return take + skip

        return dfs(0, 0, 0.0)

    def _weighted_index_fast_from_profile(
        self,
        positive_weights_desc: np.ndarray,
        quota: float,
        k: Optional[int],
        zero_count: int,
        denom: float,
    ) -> float:
        if denom <= 0.0:
            return 0.0

        m = int(positive_weights_desc.size)
        total_base = m + zero_count
        kk = total_base if k is None else max(0, min(int(k), total_base))

        if total_base == 0 or kk == 0:
            return 0.0

        suffix = np.empty(m + 1, dtype=np.float64)
        suffix[m] = 0.0
        suffix[:m] = np.cumsum(positive_weights_desc[::-1])[::-1]

        if quota <= 0.0:
            total_count, added_coeff = _batch_completion_stats(m, kk, zero_count)
            return float(suffix[0] * added_coeff / denom)

        if m == 0:
            return 0.0

        def dfs(pos: int, taken: int, current_sum: float) -> float:
            if taken > kk:
                return 0.0
            capacity = kk - taken
            remaining_pos = m - pos
            if current_sum >= quota:
                total_count, added_coeff = _batch_completion_stats(remaining_pos, capacity, zero_count)
                return float((current_sum * total_count + suffix[pos] * added_coeff) / denom)
            if pos == m:
                return 0.0
            if current_sum + suffix[pos] < quota:
                return 0.0
            take = dfs(pos + 1, taken + 1, current_sum + float(positive_weights_desc[pos]))
            skip = dfs(pos + 1, taken, current_sum)
            return take + skip

        return dfs(0, 0, 0.0)

    def _pivotal_index_fast_from_profile(
        self,
        positive_weights_desc: np.ndarray,
        quota: float,
        k: Optional[int],
        zero_count: int,
    ) -> int:
        m = int(positive_weights_desc.size)
        total_base = m + zero_count
        kk = total_base if k is None else max(0, min(int(k), total_base))

        if total_base == 0 or kk == 0:
            return 0

        suffix = np.empty(m + 1, dtype=np.float64)
        suffix[m] = 0.0
        suffix[:m] = np.cumsum(positive_weights_desc[::-1])[::-1]

        chosen: List[float] = []

        def leaf_contribution(taken_pos: int, current_sum: float) -> int:
            if taken_pos == 0 or current_sum < quota:
                return 0
            threshold = current_sum - quota
            piv = sum(1 for w in chosen if w > threshold)
            capacity_for_zeros = kk - taken_pos
            zero_ways = _count_subsets_up_to(zero_count, capacity_for_zeros)
            zero_size_sum = _sum_subset_sizes_up_to(zero_count, capacity_for_zeros)
            return piv * (taken_pos * zero_ways + zero_size_sum)

        def dfs(pos: int, taken_pos: int, current_sum: float) -> int:
            if taken_pos > kk:
                return 0
            if pos == m:
                return leaf_contribution(taken_pos, current_sum)
            if quota > 0.0 and current_sum + suffix[pos] < quota:
                return 0
            w = float(positive_weights_desc[pos])
            chosen.append(w)
            take = dfs(pos + 1, taken_pos + 1, current_sum + w)
            chosen.pop()
            skip = dfs(pos + 1, taken_pos, current_sum)
            return take + skip

        return dfs(0, 0, 0.0)

    # ------------------------------------------------------------------
    # Public index methods
    # ------------------------------------------------------------------

    def bundle_index(self, i: int, q: Quota, k: Optional[int] = None, restrict_to_in_neighbors: bool = True) -> int:
        qi = self.quota_value(i, q)
        positive_weights_desc, zero_count = self._column_profile(i, restrict_to_in_neighbors)
        return self._bundle_index_fast_from_profile(positive_weights_desc, qi, k, zero_count)

    def pivotal_index(self, i: int, q: Quota, k: Optional[int] = None, restrict_to_in_neighbors: bool = True) -> int:
        qi = self.quota_value(i, q)
        positive_weights_desc, zero_count = self._column_profile(i, restrict_to_in_neighbors)
        return self._pivotal_index_fast_from_profile(positive_weights_desc, qi, k, zero_count)

    def weighted_bundle_index_1(self, i: int, q: Quota, k: Optional[int] = None, restrict_to_in_neighbors: bool = True) -> float:
        denom = self.total_in_weight(i)
        if denom <= 0.0:
            return 0.0
        qi = self.quota_value(i, q)
        positive_weights_desc, zero_count = self._column_profile(i, restrict_to_in_neighbors)
        return self._weighted_index_fast_from_profile(positive_weights_desc, qi, k, zero_count, denom)

    def weighted_bundle_index_2(self, i: int, q: Quota, k: Optional[int] = None, restrict_to_in_neighbors: bool = True) -> float:
        denom = self._total_edge_weight
        if denom <= 0.0:
            return 0.0
        qi = self.quota_value(i, q)
        positive_weights_desc, zero_count = self._column_profile(i, restrict_to_in_neighbors)
        return self._weighted_index_fast_from_profile(positive_weights_desc, qi, k, zero_count, denom)

    def all_four(self, i: int, q: Quota, k: Optional[int] = None, restrict_to_in_neighbors: bool = True) -> CentralityResult:
        return CentralityResult(
            BI=self.bundle_index(i, q=q, k=k, restrict_to_in_neighbors=restrict_to_in_neighbors),
            PI=self.pivotal_index(i, q=q, k=k, restrict_to_in_neighbors=restrict_to_in_neighbors),
            wBI1=self.weighted_bundle_index_1(i, q=q, k=k, restrict_to_in_neighbors=restrict_to_in_neighbors),
            wBI2=self.weighted_bundle_index_2(i, q=q, k=k, restrict_to_in_neighbors=restrict_to_in_neighbors),
        )
