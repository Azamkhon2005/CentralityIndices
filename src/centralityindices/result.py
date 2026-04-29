from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CentralityResult:
    """Holds all four centrality index values for a single vertex."""

    BI: float
    PI: float
    wBI1: float
    wBI2: float

    def __str__(self) -> str:
        return (
            f"CentralityResult("
            f"BI={self.BI}, PI={self.PI}, "
            f"wBI1={self.wBI1:.6f}, wBI2={self.wBI2:.6f})"
        )
