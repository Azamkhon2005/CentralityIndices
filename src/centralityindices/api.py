from __future__ import annotations

from typing import Optional

from numpy.typing import ArrayLike

from .exceptions import CentralityError, InvalidGraphError, InvalidParameterError
from .indices import _CentralityEngine
from .result import CentralityResult
from ._utils import DEFAULT_DENSITY_THRESHOLD
from .validators import (
    validate_k,
    validate_matrix,
    validate_quota,
    validate_restrict_flag,
    validate_vertex,
)


def _validate_density_threshold(value: float) -> None:
    if not isinstance(value, (int, float)):
        raise InvalidParameterError(
            f"density_threshold must be a float in (0, 1], got {type(value).__name__}"
        )
    if not (0.0 < float(value) <= 1.0):
        raise InvalidParameterError(
            f"density_threshold must be in (0, 1], got {value}"
        )


class CentralityIndices:
    """
    Public entry point for the centralityindices library.

    Wraps :class:`~centralityindices.indices._CentralityEngine` with full
    input validation and structured error handling.  All user-facing code
    should go through this class.

    Parameters
    ----------
    W:
        Weighted adjacency matrix of the directed graph.  Can be a dense
        array-like (list of lists, numpy array) or a scipy sparse matrix.
        Must be square, non-empty, and contain only non-negative values.
    density_threshold:
        Controls automatic backend selection.  If the fraction of non-zero
        elements is below this value, sparse (CSC) storage is used; otherwise
        dense (numpy) storage is used.  Must be in (0, 1].
        Default: 0.1 (switch to sparse when fewer than 10 % of entries are
        non-zero).

    Raises
    ------
    InvalidGraphError
        If W is None, not square, contains negative weights, or cannot be
        converted to a numeric matrix.
    InvalidParameterError
        If density_threshold is outside (0, 1].

    """

    def __init__(
        self,
        W: ArrayLike,
        density_threshold: float = DEFAULT_DENSITY_THRESHOLD,
    ) -> None:
        try:
            _validate_density_threshold(density_threshold)
            validate_matrix(W)
            self._engine = _CentralityEngine(W, density_threshold)
        except CentralityError:
            raise
        except Exception as e:
            raise InvalidGraphError(f"Failed to initialise graph: {e}") from e

    @property
    def n(self) -> int:
        """Number of vertices in the graph."""
        return self._engine.n

    @property
    def total_edge_weight(self) -> float:
        """Sum of all edge weights in the graph."""
        return self._engine._total_edge_weight

    @property
    def backend(self) -> str:
        """Storage backend chosen for this graph: ``'sparse'`` or ``'dense'``."""
        return "sparse" if self._engine.is_sparse else "dense"

    @property
    def density(self) -> float:
        """Fraction of non-zero elements in the adjacency matrix."""
        from ._utils import compute_density
        return compute_density(self._engine.W)

    # ------------------------------------------------------------------
    # Four centrality indices
    # ------------------------------------------------------------------

    def bundle_index(
        self,
        i: int,
        q: float,
        k: Optional[int] = None,
        restrict_to_in_neighbors: bool = True,
    ) -> int:
        """
        Compute the Bundle centrality index BI(i).

        Parameters
        ----------
        i:
            Vertex index (0-based).
        q:
            Quota for vertex i.  A value in (0, 1) is treated as a fraction
            of the total in-weight; a value >= 1 is used as an absolute threshold.
        k:
            Maximum coalition size.  ``None`` means no restriction.
        restrict_to_in_neighbors:
            If ``True``, only in-neighbours of i are considered as potential
            coalition members.

        Returns
        -------
        int
            Number of critical groups for vertex i.

        Raises
        ------
        InvalidVertexError
        InvalidQuotaError
        InvalidParameterError
        """
        try:
            validate_vertex(i, self._engine.n)
            validate_quota(q)
            validate_k(k, self._engine.n)
            validate_restrict_flag(restrict_to_in_neighbors)
            return self._engine.bundle_index(i, q, k, restrict_to_in_neighbors)
        except CentralityError:
            raise
        except Exception as e:
            raise CentralityError(f"Unexpected error in bundle_index: {e}") from e

    def pivotal_index(
        self,
        i: int,
        q: float,
        k: Optional[int] = None,
        restrict_to_in_neighbors: bool = True,
    ) -> int:
        """
        Compute the Pivotal centrality index PI(i).

        Returns
        -------
        int
            Total number of pivotal vertex appearances across all critical groups.

        Raises
        ------
        InvalidVertexError
        InvalidQuotaError
        InvalidParameterError
        """
        try:
            validate_vertex(i, self._engine.n)
            validate_quota(q)
            validate_k(k, self._engine.n)
            validate_restrict_flag(restrict_to_in_neighbors)
            return self._engine.pivotal_index(i, q, k, restrict_to_in_neighbors)
        except CentralityError:
            raise
        except Exception as e:
            raise CentralityError(f"Unexpected error in pivotal_index: {e}") from e

    def weighted_bundle_index_1(
        self,
        i: int,
        q: float,
        k: Optional[int] = None,
        restrict_to_in_neighbors: bool = True,
    ) -> float:
        """
        Compute the Weighted Bundle centrality index wBI1(i).

        Each critical group S is weighted by sum_S(w) / total_in_weight(i).

        Returns
        -------
        float

        Raises
        ------
        InvalidVertexError
        InvalidQuotaError
        InvalidParameterError
        """
        try:
            validate_vertex(i, self._engine.n)
            validate_quota(q)
            validate_k(k, self._engine.n)
            validate_restrict_flag(restrict_to_in_neighbors)
            return self._engine.weighted_bundle_index_1(i, q, k, restrict_to_in_neighbors)
        except CentralityError:
            raise
        except Exception as e:
            raise CentralityError(f"Unexpected error in weighted_bundle_index_1: {e}") from e

    def weighted_bundle_index_2(
        self,
        i: int,
        q: float,
        k: Optional[int] = None,
        restrict_to_in_neighbors: bool = True,
    ) -> float:
        """
        Compute the Weighted Bundle centrality index wBI2(i).

        Each critical group S is weighted by sum_S(w) / total_graph_weight.

        Returns
        -------
        float

        Raises
        ------
        InvalidVertexError
        InvalidQuotaError
        InvalidParameterError
        """
        try:
            validate_vertex(i, self._engine.n)
            validate_quota(q)
            validate_k(k, self._engine.n)
            validate_restrict_flag(restrict_to_in_neighbors)
            return self._engine.weighted_bundle_index_2(i, q, k, restrict_to_in_neighbors)
        except CentralityError:
            raise
        except Exception as e:
            raise CentralityError(f"Unexpected error in weighted_bundle_index_2: {e}") from e

    def all_indices(
        self,
        i: int,
        q: float,
        k: Optional[int] = None,
        restrict_to_in_neighbors: bool = True,
    ) -> CentralityResult:
        """
        Compute all four centrality indices for vertex i in a single call.

        Returns
        -------
        CentralityResult
            A frozen dataclass with fields ``BI``, ``PI``, ``wBI1``, ``wBI2``.

        Raises
        ------
        InvalidVertexError
        InvalidQuotaError
        InvalidParameterError
        """
        try:
            validate_vertex(i, self._engine.n)
            validate_quota(q)
            validate_k(k, self._engine.n)
            validate_restrict_flag(restrict_to_in_neighbors)
            return self._engine.all_four(i, q, k, restrict_to_in_neighbors)
        except CentralityError:
            raise
        except Exception as e:
            raise CentralityError(f"Unexpected error in all_indices: {e}") from e
