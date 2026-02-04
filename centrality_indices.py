from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Iterable, List, Sequence, Set, Tuple, Union, Optional


Number = Union[int, float]
Quota = Union[int, float]  # если 0<q<1, трактуем как долю (например 0.1 = 10%)


@dataclass(frozen=True)
class CentralityResult:
    BI: float
    PI: float
    wBI1: float
    wBI2: float


class CentralityIndices:
    """
    Реализация индексов из презентации:
      - Bundle centrality index BI(i)
      - Pivotal centrality index PI(i)
      - Weighted Bundle centrality index wBI^1(i)
      - Weighted Bundle centrality index wBI^2(i)

    Вход:
      W: матрица весов (n x n), где W[j][i] = вес ребра j -> i (если ребра нет, 0).
    """

    def __init__(self, W: Sequence[Sequence[Number]]):
        if not W or not isinstance(W, Sequence):
            raise ValueError("W must be a non-empty square matrix")
        n = len(W)
        if any(len(row) != n for row in W):
            raise ValueError("W must be a square matrix (n x n)")
        # приводим к float для удобства
        self.W: List[List[float]] = [[float(x) for x in row] for row in W]
        self.n = n
        self._total_edge_weight = sum(self.W[j][i] for j in range(n) for i in range(n))

    # ---------- helpers ----------

    def in_neighbors(self, i: int) -> List[int]:
        """Вершины j, такие что есть ребро j -> i (W[j][i] > 0)."""
        self._check_vertex(i)
        return [j for j in range(self.n) if self.W[j][i] > 0.0]

    def in_weight(self, i: int, S: Iterable[int]) -> float:
        """Σ_{k in S} w_{k,i}."""
        self._check_vertex(i)
        s = 0.0
        for k in S:
            self._check_vertex(k)
            s += self.W[k][i]
        return s

    def total_in_weight(self, i: int) -> float:
        """Σ_{j in N_i^-} w_{j,i}."""
        self._check_vertex(i)
        return sum(self.W[j][i] for j in range(self.n))

    def quota_value(self, i: int, q: Quota) -> float:
        """
        q_i (quota):
          - если 0 < q < 1: считаем q_i = q * (total_in_weight(i))  (как 'q = 10%' в примере)
          - иначе: считаем q_i = q (абсолютное значение)
        """
        self._check_vertex(i)
        qf = float(q)
        if 0.0 < qf < 1.0:
            return qf * self.total_in_weight(i)
        return qf

    def subsets_up_to_k(self, base: Sequence[int], k: Optional[int]) -> Iterable[Tuple[int, ...]]:
        """
        Все подмножества base размера 1..k (если k None -> 1..len(base)).
        Пустое множество пропускаем, т.к. оно никогда не выполнит квоту при q_i>0.
        """
        m = len(base)
        if m == 0:
            return []
        kk = m if k is None else int(k)
        kk = max(0, min(kk, m))
        out = []
        for r in range(1, kk + 1):
            out.extend(combinations(base, r))
        return out

    def _check_vertex(self, i: int) -> None:
        if not (0 <= i < self.n):
            raise IndexError(f"vertex index out of range: {i}")

    # ---------- primitive set functions (на вход граф + список S) ----------

    def BI_i(self, i: int, S: Sequence[int], q: Quota, k: Optional[int] = None) -> int:
        """
        BI_i(S) = 1, если Σ_{j in S} w_{j,i} >= q_i и |S| <= k, иначе 0.
        (в оригинальной формуле есть ограничение |S|<=k)
        """
        self._check_vertex(i)
        if k is not None and len(S) > k:
            return 0
        qi = self.quota_value(i, q)
        return 1 if self.in_weight(i, S) >= qi else 0

    def pivotal_vertices_in_S(self, i: int, S: Sequence[int], q: Quota, k: Optional[int] = None) -> int:
        """
        Число pivotal-вершин в критической группе S для i:
        j pivotal в S, если BI_i(S)=1 и BI_i(S\\{j})=0.
        """
        if self.BI_i(i, S, q, k) == 0:
            return 0
        piv = 0
        s_set = list(S)
        for j in s_set:
            S_without_j = [x for x in s_set if x != j]
            if self.BI_i(i, S_without_j, q, k) == 0:
                piv += 1
        return piv

    def wBI1_i(self, i: int, S: Sequence[int], q: Quota) -> float:
        """
        wBI_i^1(S) = (Σ_{k in S} w_{k,i}) / (Σ_{j} w_{j,i}), если Σ_{k in S} w_{k,i} >= q_i, иначе 0.
        """
        self._check_vertex(i)
        denom = self.total_in_weight(i)
        if denom <= 0.0:
            return 0.0
        qi = self.quota_value(i, q)
        num = self.in_weight(i, S)
        return (num / denom) if num >= qi else 0.0

    def wBI2_i(self, i: int, S: Sequence[int], q: Quota) -> float:
        """
        wBI_i^2(S) = (Σ_{k in S} w_{k,i}) / (Σ_{j,l} w_{j,l}), если Σ_{k in S} w_{k,i} >= q_i, иначе 0.
        """
        self._check_vertex(i)
        denom = self._total_edge_weight
        if denom <= 0.0:
            return 0.0
        qi = self.quota_value(i, q)
        num = self.in_weight(i, S)
        return (num / denom) if num >= qi else 0.0

    # ---------- full indices for a vertex i (суммирование по всем S) ----------

    def bundle_index(self, i: int, q: Quota, k: Optional[int] = None, restrict_to_in_neighbors: bool = True) -> int:
        """
        BI(i) = Σ_{S ⊆ V} BI_i(S).
        На практике суммируем по подмножествам (обычно) входящих соседей i (иначе будет 2^n).
        """
        self._check_vertex(i)
        base = self.in_neighbors(i) if restrict_to_in_neighbors else list(range(self.n))
        total = 0
        for S in self.subsets_up_to_k(base, k):
            total += self.BI_i(i, S, q, k)
        return total

    def pivotal_index(self, i: int, q: Quota, k: Optional[int] = None, restrict_to_in_neighbors: bool = True) -> int:
        """
        PI(i) = Σ_{S критич.} |S| * PI_i(S),
        где PI_i(S) — число pivotal вершин в S для i.
        """
        self._check_vertex(i)
        base = self.in_neighbors(i) if restrict_to_in_neighbors else list(range(self.n))
        total = 0
        for S in self.subsets_up_to_k(base, k):
            if self.BI_i(i, S, q, k) == 1:
                piv = self.pivotal_vertices_in_S(i, S, q, k)
                total += len(S) * piv
        return total

    def weighted_bundle_index_1(self, i: int, q: Quota, k: Optional[int] = None, restrict_to_in_neighbors: bool = True) -> float:
        """
        wBI^1(i) = Σ_{S ⊆ V} wBI_i^1(S).
        В презентации ограничения |S|<=k для wBI не прописано; параметр k оставлен опционально.
        """
        self._check_vertex(i)
        base = self.in_neighbors(i) if restrict_to_in_neighbors else list(range(self.n))
        total = 0.0
        for S in self.subsets_up_to_k(base, k):
            total += self.wBI1_i(i, S, q)
        return total

    def weighted_bundle_index_2(self, i: int, q: Quota, k: Optional[int] = None, restrict_to_in_neighbors: bool = True) -> float:
        """
        wBI^2(i) = Σ_{S ⊆ V} wBI_i^2(S).
        """
        self._check_vertex(i)
        base = self.in_neighbors(i) if restrict_to_in_neighbors else list(range(self.n))
        total = 0.0
        for S in self.subsets_up_to_k(base, k):
            total += self.wBI2_i(i, S, q)
        return total

    def all_four(self, i: int, q: Quota, k: Optional[int] = None, restrict_to_in_neighbors: bool = True) -> CentralityResult:
        """Удобный метод: сразу BI(i), PI(i), wBI^1(i), wBI^2(i)."""
        return CentralityResult(
            BI=self.bundle_index(i, q=q, k=k, restrict_to_in_neighbors=restrict_to_in_neighbors),
            PI=self.pivotal_index(i, q=q, k=k, restrict_to_in_neighbors=restrict_to_in_neighbors),
            wBI1=self.weighted_bundle_index_1(i, q=q, k=k, restrict_to_in_neighbors=restrict_to_in_neighbors),
            wBI2=self.weighted_bundle_index_2(i, q=q, k=k, restrict_to_in_neighbors=restrict_to_in_neighbors),
        )
