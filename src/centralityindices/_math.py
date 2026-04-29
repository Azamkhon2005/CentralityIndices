from __future__ import annotations

from functools import lru_cache
from math import comb
from typing import Tuple


@lru_cache(maxsize=None)
def _count_subsets_up_to(n: int, limit: int) -> int:
    if limit < 0:
        return 0
    if n == 0:
        return 1
    if n < 0:
        return 0
    limit = min(n, limit)
    return sum(comb(n, r) for r in range(limit + 1))


@lru_cache(maxsize=None)
def _count_nonempty_subsets_up_to(n: int, limit: int) -> int:
    return max(0, _count_subsets_up_to(n, limit) - 1)


@lru_cache(maxsize=None)
def _sum_subset_sizes_up_to(n: int, limit: int) -> int:
    if limit < 0:
        return 0
    if n == 0:
        return 0
    limit = min(n, limit)
    return sum(r * comb(n, r) for r in range(1, limit + 1))


@lru_cache(maxsize=None)
def _batch_completion_stats(remaining_pos: int, capacity: int, zero_count: int) -> Tuple[int, int]:
    total_count = 0
    added_coeff = 0

    if capacity < 0:
        return 0, 0

    max_t = min(remaining_pos, capacity)

    for t in range(max_t + 1):
        zero_ways = _count_subsets_up_to(zero_count, capacity - t)
        total_count += comb(remaining_pos, t) * zero_ways
        if t >= 1:
            added_coeff += comb(remaining_pos - 1, t - 1) * zero_ways

    return total_count, added_coeff
