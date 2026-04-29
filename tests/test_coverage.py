"""
Comprehensive unit tests for the centralityindices library.

Coverage target: 100% line coverage for all modules.
Run:
    pytest tests/test_coverage.py --cov=centralityindices --cov-report=html -v
"""
from __future__ import annotations

import os
import sys
from unittest.mock import patch

import numpy as np
import pytest
from scipy.sparse import csc_array, csr_matrix

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from centralityindices._math import (
    _batch_completion_stats,
    _count_nonempty_subsets_up_to,
    _count_subsets_up_to,
    _sum_subset_sizes_up_to,
)
from centralityindices._types import DenseMatrix, Number, Quota
from centralityindices._utils import (
    DEFAULT_DENSITY_THRESHOLD,
    compute_density,
    select_backend,
)
from centralityindices.api import CentralityIndices
from centralityindices.exceptions import (
    CentralityError,
    InvalidGraphError,
    InvalidParameterError,
    InvalidQuotaError,
    InvalidVertexError,
)
from centralityindices.graph import GraphMatrix
from centralityindices.indices import _CentralityEngine
from centralityindices.result import CentralityResult
from centralityindices.validators import (
    validate_k,
    validate_matrix,
    validate_quota,
    validate_restrict_flag,
    validate_vertex,
)


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

# Dense 3×3 graph: vertex 0 receives edges from 1 (w=50) and 2 (w=70)
W3 = np.array([[0, 0, 0],
               [50, 0, 0],
               [70, 40, 0]], dtype=float)

# Graph where vertex 0 has no in-neighbours (column 0 is all zeros)
W_isolated_col0 = np.array([[0, 5, 0],
                             [0, 0, 0],
                             [0, 3, 0]], dtype=float)

# All-zero matrix (no edges at all)
W_zero = np.zeros((3, 3), dtype=float)

# Sparse-friendly: 6×6 with a single edge (density ≈ 0.028 < 0.1)
W_sparse_6 = np.zeros((6, 6), dtype=float)
W_sparse_6[1, 0] = 1.0


# ===========================================================================
# _types.py — type aliases are imported; exercise them symbolically
# ===========================================================================

class TestTypes:
    def test_number_alias(self):
        x: Number = 3
        assert x == 3

    def test_quota_alias(self):
        q: Quota = 0.5
        assert q == 0.5

    def test_dense_matrix_alias(self):
        d: DenseMatrix = np.zeros((2, 2))
        assert d.shape == (2, 2)


# ===========================================================================
# _math.py
# ===========================================================================

class TestCountSubsetsUpTo:
    def test_limit_negative_returns_zero(self):
        assert _count_subsets_up_to(5, -1) == 0

    def test_n_zero_returns_one(self):
        # empty set is the only subset of an empty set
        assert _count_subsets_up_to(0, 5) == 1

    def test_n_negative_returns_zero(self):
        assert _count_subsets_up_to(-1, 5) == 0

    def test_normal_case(self):
        # C(3,0)+C(3,1)+C(3,2) = 1+3+3 = 7
        assert _count_subsets_up_to(3, 2) == 7

    def test_limit_larger_than_n_clamped(self):
        # all 2^3 = 8 subsets
        assert _count_subsets_up_to(3, 100) == 8


class TestCountNonemptySubsetsUpTo:
    def test_normal(self):
        assert _count_nonempty_subsets_up_to(3, 2) == 6

    def test_zero_n(self):
        # empty set minus 1 → max(0, 0) = 0
        assert _count_nonempty_subsets_up_to(0, 5) == 0


class TestSumSubsetSizesUpTo:
    def test_limit_negative_returns_zero(self):
        assert _sum_subset_sizes_up_to(3, -1) == 0

    def test_n_zero_returns_zero(self):
        assert _sum_subset_sizes_up_to(0, 5) == 0

    def test_normal_case(self):
        # 1*C(3,1) + 2*C(3,2) = 3 + 6 = 9
        assert _sum_subset_sizes_up_to(3, 2) == 9


class TestBatchCompletionStats:
    def test_capacity_negative_returns_zeros(self):
        assert _batch_completion_stats(3, -1, 0) == (0, 0)

    def test_zero_remaining_pos(self):
        # only t=0 is possible; zero_ways = _count_subsets_up_to(zero_count, capacity)
        total, coeff = _batch_completion_stats(0, 2, 0)
        assert total == 1
        assert coeff == 0

    def test_normal_with_zeros(self):
        # exercises the t >= 1 branch (added_coeff accumulates)
        total, coeff = _batch_completion_stats(3, 2, 1)
        assert total > 0
        assert coeff > 0

    def test_t_zero_only_no_coeff(self):
        # capacity=0 → only t=0 in the loop, coeff never incremented
        total, coeff = _batch_completion_stats(3, 0, 0)
        assert total == 1
        assert coeff == 0


# ===========================================================================
# exceptions.py
# ===========================================================================

class TestExceptions:
    def test_hierarchy(self):
        assert issubclass(InvalidGraphError, CentralityError)
        assert issubclass(InvalidVertexError, CentralityError)
        assert issubclass(InvalidQuotaError, CentralityError)
        assert issubclass(InvalidParameterError, CentralityError)

    def test_raise_catch(self):
        with pytest.raises(CentralityError):
            raise InvalidGraphError("bad graph")

    def test_each_subclass(self):
        for cls in (InvalidGraphError, InvalidVertexError,
                    InvalidQuotaError, InvalidParameterError):
            e = cls("msg")
            assert "msg" in str(e)


# ===========================================================================
# validators.py
# ===========================================================================

class TestValidateMatrix:
    def test_none_raises(self):
        with pytest.raises(InvalidGraphError, match="None"):
            validate_matrix(None)

    def test_valid_dense(self):
        validate_matrix(W3)  # should not raise

    def test_non_square_dense_raises(self):
        with pytest.raises(InvalidGraphError):
            validate_matrix(np.ones((2, 3)))

    def test_negative_dense_raises(self):
        with pytest.raises(InvalidGraphError, match="Negative"):
            validate_matrix(np.array([[0, -1], [1, 0]], dtype=float))

    def test_unconvertible_dense_raises(self):
        with pytest.raises(InvalidGraphError):
            validate_matrix([["a", "b"], ["c", "d"]])

    def test_valid_sparse(self):
        W = csc_array(np.eye(3))
        validate_matrix(W)  # should not raise

    def test_non_square_sparse_raises(self):
        W = csc_array(np.ones((2, 3)))
        with pytest.raises(InvalidGraphError):
            validate_matrix(W)

    def test_negative_sparse_raises(self):
        W = csc_array(np.array([[0, -1], [1, 0]], dtype=float))
        with pytest.raises(InvalidGraphError, match="Negative"):
            validate_matrix(W)

    def test_1d_array_raises(self):
        with pytest.raises(InvalidGraphError):
            validate_matrix(np.array([1, 2, 3]))


class TestValidateVertex:
    def test_non_integer_raises(self):
        with pytest.raises(InvalidVertexError):
            validate_vertex(0.5, 3)

    def test_negative_raises(self):
        with pytest.raises(InvalidVertexError):
            validate_vertex(-1, 3)

    def test_out_of_range_raises(self):
        with pytest.raises(InvalidVertexError):
            validate_vertex(3, 3)

    def test_valid(self):
        validate_vertex(0, 3)
        validate_vertex(2, 3)

    def test_numpy_integer_valid(self):
        validate_vertex(np.int64(1), 3)


class TestValidateQuota:
    def test_string_raises(self):
        with pytest.raises(InvalidQuotaError):
            validate_quota("x")

    def test_negative_raises(self):
        with pytest.raises(InvalidQuotaError):
            validate_quota(-0.1)

    def test_zero_valid(self):
        validate_quota(0)

    def test_fractional_valid(self):
        validate_quota(0.5)

    def test_numpy_float_valid(self):
        validate_quota(np.float64(1.5))


class TestValidateK:
    def test_none_passes(self):
        validate_k(None, 5)

    def test_non_integer_raises(self):
        with pytest.raises(InvalidParameterError):
            validate_k(1.5, 5)

    def test_zero_raises(self):
        with pytest.raises(InvalidParameterError):
            validate_k(0, 5)

    def test_negative_raises(self):
        with pytest.raises(InvalidParameterError):
            validate_k(-1, 5)

    def test_exceeds_n_raises(self):
        with pytest.raises(InvalidParameterError):
            validate_k(6, 5)

    def test_valid(self):
        validate_k(1, 5)
        validate_k(5, 5)

    def test_numpy_integer_valid(self):
        validate_k(np.int64(3), 5)


class TestValidateRestrictFlag:
    def test_integer_raises(self):
        with pytest.raises(InvalidParameterError):
            validate_restrict_flag(1)

    def test_string_raises(self):
        with pytest.raises(InvalidParameterError):
            validate_restrict_flag("true")

    def test_true_passes(self):
        validate_restrict_flag(True)

    def test_false_passes(self):
        validate_restrict_flag(False)


# ===========================================================================
# result.py
# ===========================================================================

class TestCentralityResult:
    def test_creation_and_fields(self):
        r = CentralityResult(BI=2, PI=3, wBI1=0.5, wBI2=0.25)
        assert r.BI == 2
        assert r.PI == 3
        assert r.wBI1 == 0.5
        assert r.wBI2 == 0.25

    def test_str(self):
        r = CentralityResult(BI=2, PI=3, wBI1=0.5, wBI2=0.25)
        s = str(r)
        assert "CentralityResult" in s
        assert "BI=2" in s
        assert "PI=3" in s

    def test_frozen(self):
        r = CentralityResult(BI=1, PI=1, wBI1=0.0, wBI2=0.0)
        with pytest.raises(Exception):
            r.BI = 99  # type: ignore[misc]


# ===========================================================================
# _utils.py
# ===========================================================================

class TestComputeDensity:
    def test_dense_full(self):
        d = compute_density(np.ones((3, 3)))
        assert abs(d - 1.0) < 1e-12

    def test_dense_sparse(self):
        W = np.zeros((4, 4))
        W[0, 1] = 1.0
        d = compute_density(W)
        assert abs(d - 1 / 16) < 1e-12

    def test_dense_zero_size(self):
        W = np.zeros((0, 0))
        assert compute_density(W) == 0.0

    def test_sparse_matrix(self):
        W = csc_array(np.eye(3))
        d = compute_density(W)
        assert abs(d - 3 / 9) < 1e-12

    def test_sparse_zero_size(self):
        W = csc_array((0, 0))
        assert compute_density(W) == 0.0


class TestSelectBackend:
    def test_dense_input_stays_dense_high_density(self):
        result = select_backend(np.ones((3, 3)), density_threshold=0.1)
        assert isinstance(result, np.ndarray)

    def test_dense_input_becomes_sparse_low_density(self):
        result = select_backend(W_sparse_6, density_threshold=0.1)
        assert isinstance(result, csc_array)

    def test_sparse_input_stays_sparse_low_density(self):
        sp = csc_array(W_sparse_6)
        result = select_backend(sp, density_threshold=0.9)
        # W_sparse_6 density ≈ 0.028, which is < 0.9 → should be sparse
        assert isinstance(result, csc_array)

    def test_sparse_input_becomes_dense_high_density(self):
        sp = csc_array(np.ones((3, 3)))
        result = select_backend(sp, density_threshold=0.5)
        # density = 1.0 >= 0.5 → should be dense
        assert isinstance(result, np.ndarray)

    def test_default_threshold_defined(self):
        assert 0.0 < DEFAULT_DENSITY_THRESHOLD <= 1.0


# ===========================================================================
# graph.py — GraphMatrix
# ===========================================================================

class TestGraphMatrixDense:
    def setup_method(self):
        self.gm = GraphMatrix(W3)

    def test_is_sparse_false(self):
        assert self.gm.is_sparse is False

    def test_n(self):
        assert self.gm.n == 3

    def test_total_edge_weight(self):
        assert self.gm._total_edge_weight == pytest.approx(160.0)

    def test_dense_matrix_returns_ndarray(self):
        A = self.gm._dense_matrix()
        assert isinstance(A, np.ndarray)

    def test_dense_matrix_raises_when_none(self):
        self.gm._dense = None
        with pytest.raises(RuntimeError, match="Dense backend"):
            self.gm._dense_matrix()

    def test_sparse_matrix_raises_when_none(self):
        # dense backend → _sparse is None
        with pytest.raises(RuntimeError, match="Sparse backend"):
            self.gm._sparse_matrix()

    def test_column_profile_restrict_true(self):
        profile, zc = self.gm._column_profile(0, True)
        assert zc == 0
        assert sorted(profile.tolist()) == sorted([50.0, 70.0])

    def test_column_profile_restrict_false(self):
        # n=3, 2 positive in-neighbours → zero_count = 3 - 2 = 1
        profile, zc = self.gm._column_profile(0, False)
        assert zc == 1

    def test_column_profile_single_element_not_sorted(self):
        # vertex 1: single in-neighbour (vertex 2, w=40)
        profile, zc = self.gm._column_profile(1, True)
        assert profile.tolist() == [40.0]

    def test_in_neighbors_dense(self):
        nbrs = self.gm.in_neighbors(0)
        assert set(nbrs) == {1, 2}

    def test_in_weight_empty_s(self):
        assert self.gm.in_weight(0, []) == 0.0

    def test_in_weight_dense(self):
        assert self.gm.in_weight(0, [1]) == pytest.approx(50.0)

    def test_total_in_weight_dense(self):
        assert self.gm.total_in_weight(0) == pytest.approx(120.0)

    def test_quota_value_fractional(self):
        # 0 < 0.5 < 1 → 0.5 * 120 = 60
        assert self.gm.quota_value(0, 0.5) == pytest.approx(60.0)

    def test_quota_value_absolute(self):
        assert self.gm.quota_value(0, 70.0) == pytest.approx(70.0)

    def test_subsets_up_to_k_none(self):
        result = list(self.gm.subsets_up_to_k([0, 1], None))
        assert (0,) in result
        assert (1,) in result
        assert (0, 1) in result

    def test_subsets_up_to_k_limited(self):
        result = list(self.gm.subsets_up_to_k([0, 1, 2], 1))
        assert all(len(s) == 1 for s in result)

    def test_subsets_up_to_k_zero(self):
        result = list(self.gm.subsets_up_to_k([0, 1], 0))
        assert result == []


class TestGraphMatrixSparse:
    def setup_method(self):
        # force sparse by using low-density matrix and low threshold
        self.gm = GraphMatrix(W_sparse_6, density_threshold=0.5)

    def test_is_sparse_true(self):
        assert self.gm.is_sparse is True

    def test_sparse_matrix_returns_csc(self):
        A = self.gm._sparse_matrix()
        assert isinstance(A, csc_array)

    def test_dense_matrix_raises_when_none(self):
        # sparse backend → _dense is None
        with pytest.raises(RuntimeError, match="Dense backend"):
            self.gm._dense_matrix()

    def test_cache_populated_on_first_call(self):
        assert 0 not in self.gm._sparse_col_cache
        self.gm._get_sparse_column_cache(0)
        assert 0 in self.gm._sparse_col_cache

    def test_cache_reused_on_second_call(self):
        r1 = self.gm._get_sparse_column_cache(0)
        r2 = self.gm._get_sparse_column_cache(0)
        assert r1 is r2

    def test_column_profile_restrict_true_sparse(self):
        profile, zc = self.gm._column_profile(0, True)
        assert zc == 0
        assert profile.tolist() == [1.0]

    def test_column_profile_restrict_false_sparse(self):
        profile, zc = self.gm._column_profile(0, False)
        # n=6, 1 positive in-neighbour → zero_count = 6 - 1 = 5
        assert zc == 5

    def test_in_neighbors_sparse(self):
        nbrs = self.gm.in_neighbors(0)
        assert 1 in nbrs

    def test_in_weight_sparse(self):
        assert self.gm.in_weight(0, [1]) == pytest.approx(1.0)

    def test_total_in_weight_sparse(self):
        assert self.gm.total_in_weight(0) == pytest.approx(1.0)


# ===========================================================================
# indices.py — CentralityIndices
# ===========================================================================

class TestBruteForceHelpers:
    def setup_method(self):
        self.ci = _CentralityEngine(W3)

    def test_bi_i_critical(self):
        # in_weight(0, {1,2}) = 120 >= 60
        assert self.ci.BI_i(0, [1, 2], q=60.0) == 1

    def test_bi_i_not_critical(self):
        # in_weight(0, {1}) = 50 < 60
        assert self.ci.BI_i(0, [1], q=60.0) == 0

    def test_bi_i_k_too_small_returns_zero(self):
        # k=1 but S has 2 elements → returns 0
        assert self.ci.BI_i(0, [1, 2], q=60.0, k=1) == 0

    def test_pivotal_vertices_in_s_not_critical(self):
        # S = {1} is not critical → 0
        assert self.ci.pivotal_vertices_in_S(0, [1], q=60.0) == 0

    def test_pivotal_vertices_in_s_critical(self):
        # S = {2}: critical; removing 2 leaves {} which is not critical
        assert self.ci.pivotal_vertices_in_S(0, [2], q=60.0) == 1

    def test_pivotal_vertices_in_s_two_elements(self):
        # S = {1,2}: critical; only vertex 2 is pivotal (removing 1 still >=60)
        assert self.ci.pivotal_vertices_in_S(0, [1, 2], q=60.0) == 1


class TestBundleIndexFastFromProfile:
    def setup_method(self):
        self.ci = _CentralityEngine(W3)

    def _bi(self, profile, quota, k=None, zero_count=0):
        return self.ci._bundle_index_fast_from_profile(
            np.array(profile, dtype=float), quota, k, zero_count
        )

    def test_empty_profile_returns_zero(self):
        # total_base = 0 → 0
        assert self._bi([], 60.0) == 0

    def test_kk_zero_returns_zero(self):
        # k=0 → kk = max(0, min(0, total_base)) = 0
        assert self._bi([70.0, 50.0], 60.0, k=0) == 0

    def test_quota_zero_nonempty_subsets(self):
        # quota <= 0 → count all nonempty subsets up to kk
        result = self._bi([70.0, 50.0], 0.0)
        # nonempty subsets of 2 elements = 3
        assert result == 3

    def test_quota_zero_with_zero_count(self):
        # zero_count contributes to total_base
        result = self._bi([70.0], 0.0, zero_count=2)
        # total_base=3; nonempty subsets = 7
        assert result == 7

    def test_m_zero_quota_positive_returns_zero(self):
        # no positive weights, quota > 0 → impossible
        assert self._bi([], 60.0, zero_count=3) == 0

    def test_normal_bi(self):
        # profile=[70,50], quota=60: critical={70},{70,50} → BI=2
        assert self._bi([70.0, 50.0], 60.0) == 2

    def test_with_k_limit(self):
        # k=1: only singletons; only {70} is critical → BI=1
        assert self._bi([70.0, 50.0], 60.0, k=1) == 1

    def test_suffix_pruning(self):
        # quota very high, no subset can meet it
        assert self._bi([10.0, 5.0], 100.0) == 0

    def test_with_zero_count_and_positive_quota(self):
        # zero_count > 0, quota > 0: zeros don't contribute to weight
        result = self._bi([70.0], 60.0, zero_count=2)
        # critical subsets: {70}, {70,0a}, {70,0b}, {70,0a,0b} → 4
        assert result == 4

    def test_taken_exceeds_kk_guard(self):
        # profile=[30,20], quota=40, k=1:
        # dfs(1,1,30) → current_sum<quota → calls take=dfs(2,2,50): taken(2)>kk(1) → line 83
        assert self._bi([30.0, 20.0], 40.0, k=1) == 0


class TestWeightedIndexFastFromProfile:
    def setup_method(self):
        self.ci = _CentralityEngine(W3)

    def _wbi(self, profile, quota, k=None, zero_count=0, denom=1.0):
        return self.ci._weighted_index_fast_from_profile(
            np.array(profile, dtype=float), quota, k, zero_count, denom
        )

    def test_denom_zero_returns_zero(self):
        assert self._wbi([70.0, 50.0], 60.0, denom=0.0) == 0.0

    def test_empty_profile_returns_zero(self):
        assert self._wbi([], 60.0) == 0.0

    def test_kk_zero_returns_zero(self):
        assert self._wbi([70.0, 50.0], 60.0, k=0) == 0.0

    def test_quota_zero_path(self):
        # quota <= 0: hits batch_completion_stats for all subsets
        result = self._wbi([70.0, 50.0], 0.0, denom=120.0)
        assert result > 0.0

    def test_m_zero_quota_positive(self):
        assert self._wbi([], 60.0, zero_count=3) == 0.0

    def test_normal_wbi(self):
        # profile=[70,50], quota=60, denom=120
        # critical: {70} → 70/120, {70,50} → 120/120
        result = self._wbi([70.0, 50.0], 60.0, denom=120.0)
        expected = 70 / 120 + 120 / 120
        assert result == pytest.approx(expected, rel=1e-9)

    def test_suffix_pruning(self):
        assert self._wbi([10.0, 5.0], 100.0) == 0.0

    def test_taken_exceeds_kk_guard(self):
        # profile=[30,20], quota=40, k=1, denom=100:
        # dfs(1,1,30) → calls take=dfs(2,2,50): taken(2)>kk(1) → line 130
        assert self._wbi([30.0, 20.0], 40.0, k=1, denom=100.0) == 0.0


class TestPivotalIndexFastFromProfile:
    def setup_method(self):
        self.ci = _CentralityEngine(W3)

    def _pi(self, profile, quota, k=None, zero_count=0):
        return self.ci._pivotal_index_fast_from_profile(
            np.array(profile, dtype=float), quota, k, zero_count
        )

    def test_empty_profile_returns_zero(self):
        assert self._pi([], 60.0) == 0

    def test_kk_zero_returns_zero(self):
        assert self._pi([70.0, 50.0], 60.0, k=0) == 0

    def test_normal_pi(self):
        # profile=[70,50], quota=60
        # {70}: critical, piv=1, contrib=1*1=1
        # {70,50}: critical, piv=1 (only 70 pivotal since removing 50 still >=60), contrib=2*1=2
        assert self._pi([70.0, 50.0], 60.0) == 3

    def test_leaf_contribution_taken_pos_zero(self):
        # Reaches leaf with taken_pos=0 when all are skipped to leaf via zero quota pruning
        # profile=[15.0], quota=0 → all nonempty subsets critical; but PI path
        result = self._pi([15.0], 0.0)
        assert result >= 0

    def test_leaf_contribution_current_sum_less_than_quota(self):
        # profile=[30,5], quota=35: dfs takes 30, then skip 5 → leaf(1, 30): 30 < 35 → 0
        result = self._pi([30.0, 5.0], 35.0)
        # Only {30, 5} is critical (sum=35>=35); both pivotal → contrib = 2*2 = 4
        assert result == 4

    def test_suffix_pruning(self):
        assert self._pi([5.0, 3.0], 100.0) == 0

    def test_taken_exceeds_kk_guard(self):
        # profile=[30,20], quota=40, k=1:
        # dfs(1,1,30) → calls take=dfs(2,2,50): taken_pos(2)>kk(1) → line 178
        assert self._pi([30.0, 20.0], 40.0, k=1) == 0

    def test_with_zero_count(self):
        result = self._pi([70.0], 60.0, zero_count=2)
        assert result >= 0

    def test_quota_zero_leaf_contribution(self):
        # quota=0 → no suffix pruning, all leaves reachable
        result = self._pi([10.0, 5.0], 0.0)
        # quota <= 0 check: leaf_contribution hit with taken_pos=0 and current_sum=0
        assert result >= 0


class TestPublicIndexMethods:
    def setup_method(self):
        self.ci = _CentralityEngine(W3)

    def test_bundle_index(self):
        # quota=60: critical={2},{1,2} → BI=2
        assert self.ci.bundle_index(0, q=60.0) == 2

    def test_bundle_index_with_k(self):
        assert self.ci.bundle_index(0, q=60.0, k=1) == 1

    def test_bundle_index_restrict_false(self):
        result = self.ci.bundle_index(0, q=60.0, restrict_to_in_neighbors=False)
        assert result >= 0

    def test_pivotal_index(self):
        assert self.ci.pivotal_index(0, q=60.0) == 3

    def test_pivotal_index_with_k(self):
        result = self.ci.pivotal_index(0, q=60.0, k=2)
        assert result >= 0

    def test_weighted_bundle_index_1_normal(self):
        result = self.ci.weighted_bundle_index_1(0, q=60.0)
        assert result == pytest.approx(70 / 120 + 120 / 120, rel=1e-9)

    def test_weighted_bundle_index_1_zero_denom(self):
        # vertex 2 has no in-neighbours in W3 → total_in_weight(2) = 0
        assert self.ci.weighted_bundle_index_1(2, q=60.0) == 0.0

    def test_weighted_bundle_index_2_normal(self):
        result = self.ci.weighted_bundle_index_2(0, q=60.0)
        total_w = W3.sum()  # 160
        expected = 70 / total_w + 120 / total_w
        assert result == pytest.approx(expected, rel=1e-9)

    def test_weighted_bundle_index_2_zero_denom(self):
        ci_zero = _CentralityEngine(W_zero)
        assert ci_zero.weighted_bundle_index_2(0, q=1.0) == 0.0

    def test_all_four(self):
        r = self.ci.all_four(0, q=60.0)
        assert isinstance(r, CentralityResult)
        assert r.BI == 2
        assert r.PI == 3

    def test_bundle_index_fractional_quota(self):
        # q=0.5 → quota = 0.5 * 120 = 60 (same as above)
        assert self.ci.bundle_index(0, q=0.5) == 2


class TestCentralityIndicesSparse:
    def setup_method(self):
        # Force sparse backend
        self.ci = _CentralityEngine(W_sparse_6, density_threshold=0.5)

    def test_bundle_index_sparse(self):
        result = self.ci.bundle_index(0, q=1.0)
        assert result == 1

    def test_pivotal_index_sparse(self):
        result = self.ci.pivotal_index(0, q=1.0)
        assert result >= 0

    def test_wbi1_sparse(self):
        result = self.ci.weighted_bundle_index_1(0, q=1.0)
        assert result >= 0.0

    def test_wbi2_sparse(self):
        result = self.ci.weighted_bundle_index_2(0, q=1.0)
        assert result >= 0.0


# ===========================================================================
# api.py — CentralityIndices + _validate_density_threshold
# ===========================================================================

class TestValidateDensityThreshold:
    """Tests for the module-private _validate_density_threshold function."""

    def test_non_numeric_raises(self):
        with pytest.raises(InvalidParameterError):
            CentralityIndices(W3, density_threshold="bad")  # type: ignore[arg-type]

    def test_zero_raises(self):
        with pytest.raises(InvalidParameterError):
            CentralityIndices(W3, density_threshold=0.0)

    def test_above_one_raises(self):
        with pytest.raises(InvalidParameterError):
            CentralityIndices(W3, density_threshold=1.5)

    def test_one_is_valid(self):
        # density_threshold=1.0 is valid (any density < 1.0 → sparse is fine)
        api = CentralityIndices(W3, density_threshold=1.0)
        assert api is not None  # construction succeeded


class TestCentralityIndicesInit:
    def test_valid_construction(self):
        api = CentralityIndices(W3)
        assert api.n == 3

    def test_invalid_matrix_raises(self):
        with pytest.raises(InvalidGraphError):
            CentralityIndices(np.ones((2, 3)))

    def test_none_matrix_raises(self):
        with pytest.raises(InvalidGraphError):
            CentralityIndices(None)  # type: ignore[arg-type]

    def test_unexpected_exception_wrapped(self):
        """Non-CentralityError during init is wrapped as InvalidGraphError."""
        with patch(
            "centralityindices.api._CentralityEngine.__init__",
            side_effect=RuntimeError("oops"),
        ):
            with pytest.raises(InvalidGraphError, match="Failed to initialise"):
                CentralityIndices(W3)


class TestCentralityIndicesProperties:
    def setup_method(self):
        self.api = CentralityIndices(W3)

    def test_n(self):
        assert self.api.n == 3

    def test_total_edge_weight(self):
        assert self.api.total_edge_weight == pytest.approx(160.0)

    def test_backend_dense(self):
        assert self.api.backend == "dense"

    def test_backend_sparse(self):
        api = CentralityIndices(W_sparse_6, density_threshold=0.5)
        assert api.backend == "sparse"

    def test_density(self):
        d = self.api.density
        assert 0.0 <= d <= 1.0


class TestCentralityIndicesBundleIndex:
    def setup_method(self):
        self.api = CentralityIndices(W3)

    def test_valid(self):
        assert self.api.bundle_index(0, q=60.0) == 2

    def test_invalid_vertex(self):
        with pytest.raises(InvalidVertexError):
            self.api.bundle_index(5, q=60.0)

    def test_invalid_quota(self):
        with pytest.raises(InvalidQuotaError):
            self.api.bundle_index(0, q=-1.0)

    def test_invalid_k(self):
        with pytest.raises(InvalidParameterError):
            self.api.bundle_index(0, q=60.0, k=0)

    def test_invalid_flag(self):
        with pytest.raises(InvalidParameterError):
            self.api.bundle_index(0, q=60.0, restrict_to_in_neighbors=1)  # type: ignore[arg-type]

    def test_unexpected_exception_wrapped(self):
        with patch.object(
            self.api._engine, "bundle_index", side_effect=RuntimeError("x")
        ):
            with pytest.raises(CentralityError):
                self.api.bundle_index(0, q=60.0)


class TestCentralityIndicesPivotalIndex:
    def setup_method(self):
        self.api = CentralityIndices(W3)

    def test_valid(self):
        assert self.api.pivotal_index(0, q=60.0) == 3

    def test_invalid_vertex(self):
        with pytest.raises(InvalidVertexError):
            self.api.pivotal_index(-1, q=60.0)

    def test_invalid_quota(self):
        with pytest.raises(InvalidQuotaError):
            self.api.pivotal_index(0, q=-5.0)

    def test_invalid_k(self):
        with pytest.raises(InvalidParameterError):
            self.api.pivotal_index(0, q=60.0, k=100)

    def test_invalid_flag(self):
        with pytest.raises(InvalidParameterError):
            self.api.pivotal_index(0, q=60.0, restrict_to_in_neighbors="yes")  # type: ignore[arg-type]

    def test_unexpected_exception_wrapped(self):
        with patch.object(
            self.api._engine, "pivotal_index", side_effect=RuntimeError("x")
        ):
            with pytest.raises(CentralityError):
                self.api.pivotal_index(0, q=60.0)


class TestCentralityIndicesWeightedBundleIndex1:
    def setup_method(self):
        self.api = CentralityIndices(W3)

    def test_valid(self):
        result = self.api.weighted_bundle_index_1(0, q=60.0)
        assert result > 0.0

    def test_invalid_vertex(self):
        with pytest.raises(InvalidVertexError):
            self.api.weighted_bundle_index_1(99, q=60.0)

    def test_invalid_quota(self):
        with pytest.raises(InvalidQuotaError):
            self.api.weighted_bundle_index_1(0, q=-1.0)

    def test_invalid_k(self):
        with pytest.raises(InvalidParameterError):
            self.api.weighted_bundle_index_1(0, q=60.0, k=-1)

    def test_invalid_flag(self):
        with pytest.raises(InvalidParameterError):
            self.api.weighted_bundle_index_1(0, q=60.0, restrict_to_in_neighbors=0)  # type: ignore[arg-type]

    def test_unexpected_exception_wrapped(self):
        with patch.object(
            self.api._engine, "weighted_bundle_index_1", side_effect=RuntimeError("x")
        ):
            with pytest.raises(CentralityError):
                self.api.weighted_bundle_index_1(0, q=60.0)


class TestCentralityIndicesWeightedBundleIndex2:
    def setup_method(self):
        self.api = CentralityIndices(W3)

    def test_valid(self):
        result = self.api.weighted_bundle_index_2(0, q=60.0)
        assert result > 0.0

    def test_invalid_vertex(self):
        with pytest.raises(InvalidVertexError):
            self.api.weighted_bundle_index_2(99, q=60.0)

    def test_invalid_quota(self):
        with pytest.raises(InvalidQuotaError):
            self.api.weighted_bundle_index_2(0, q=-1.0)

    def test_invalid_k(self):
        with pytest.raises(InvalidParameterError):
            self.api.weighted_bundle_index_2(0, q=60.0, k=0)

    def test_invalid_flag(self):
        with pytest.raises(InvalidParameterError):
            self.api.weighted_bundle_index_2(0, q=60.0, restrict_to_in_neighbors=None)  # type: ignore[arg-type]

    def test_unexpected_exception_wrapped(self):
        with patch.object(
            self.api._engine, "weighted_bundle_index_2", side_effect=RuntimeError("x")
        ):
            with pytest.raises(CentralityError):
                self.api.weighted_bundle_index_2(0, q=60.0)


class TestCentralityIndicesAllIndices:
    def setup_method(self):
        self.api = CentralityIndices(W3)

    def test_valid(self):
        r = self.api.all_indices(0, q=60.0)
        assert isinstance(r, CentralityResult)
        assert r.BI == 2
        assert r.PI == 3

    def test_invalid_vertex(self):
        with pytest.raises(InvalidVertexError):
            self.api.all_indices(10, q=60.0)

    def test_invalid_quota(self):
        with pytest.raises(InvalidQuotaError):
            self.api.all_indices(0, q=-1.0)

    def test_invalid_k(self):
        with pytest.raises(InvalidParameterError):
            self.api.all_indices(0, q=60.0, k=0)

    def test_invalid_flag(self):
        with pytest.raises(InvalidParameterError):
            self.api.all_indices(0, q=60.0, restrict_to_in_neighbors=2)  # type: ignore[arg-type]

    def test_unexpected_exception_wrapped(self):
        with patch.object(
            self.api._engine, "all_four", side_effect=RuntimeError("x")
        ):
            with pytest.raises(CentralityError):
                self.api.all_indices(0, q=60.0)


# ===========================================================================
# __init__.py — public exports
# ===========================================================================

class TestPublicExports:
    def test_imports(self):
        import centralityindices as ci
        assert hasattr(ci, "CentralityIndices")
        assert hasattr(ci, "CentralityResult")
        assert hasattr(ci, "CentralityError")
        assert hasattr(ci, "InvalidGraphError")
        assert hasattr(ci, "InvalidVertexError")
        assert hasattr(ci, "InvalidQuotaError")
        assert hasattr(ci, "InvalidParameterError")
        assert hasattr(ci, "__version__")
