"""The other two boundaries.

EfficiencyFrontier : validated novelty per total cost across settings
                     (e.g. leap sizes), with seed-level uncertainty. Reports
                     the best setting and every setting within one standard
                     error of it, so a peak inside noise is not called a peak.
OntologyGate       : refine (or coarsen) an ontology only when the
                     log-likelihood gain beats a BIC complexity penalty.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

__all__ = ["EfficiencyFrontier", "FrontierResult", "OntologyGate", "OntologyDecision"]


@dataclass(frozen=True)
class FrontierResult:
    settings: tuple[float, ...]
    mean: tuple[float, ...]
    se: tuple[float, ...]
    best: float
    within_one_se: tuple[float, ...]
    interior_peak: bool          # best is strictly inside the range
    distinct_peak: bool          # interior and both range ends lie outside best's 1-SE band

    def summary(self) -> str:
        shape = "distinct interior peak" if self.distinct_peak else (
            "interior maximum inside noise" if self.interior_peak else "maximum at the edge of the range")
        return f"best setting {self.best} ({shape}); within 1 SE: {list(self.within_one_se)}"


class EfficiencyFrontier:
    """Efficiency of one setting = validated_novel / total_cost, per seed."""

    @staticmethod
    def efficiency(validated_novel: float, total_cost: float) -> float:
        return validated_novel / total_cost if total_cost > 0 else 0.0

    def evaluate(self, per_setting: Mapping[float, Sequence[float]]) -> FrontierResult:
        """per_setting maps a setting to its per-seed efficiencies (>= 1 seed each)."""
        if not per_setting:
            raise ValueError("no settings")
        xs = sorted(per_setting)
        vals = [np.asarray(per_setting[x], dtype=float) for x in xs]
        mean = np.array([v.mean() for v in vals])
        se = np.array([v.std(ddof=1) / np.sqrt(v.size) if v.size > 1 else np.inf for v in vals])
        i = int(np.argmax(mean))
        band = mean[i] - se[i]
        within = tuple(float(x) for x, m in zip(xs, mean, strict=True) if m >= band)
        interior = 0 < i < len(xs) - 1
        distinct = interior and mean[0] < band and mean[-1] < band
        return FrontierResult(tuple(float(x) for x in xs), tuple(map(float, mean)), tuple(map(float, se)),
                              float(xs[i]), within, interior, distinct)


@dataclass(frozen=True)
class OntologyDecision:
    candidate: str | None
    gain: float
    gains: dict[str, float]


@dataclass
class OntologyGate:
    """BIC: gain = sum(logp_new - logp_old) - penalty * (k_extra / 2) * log(n)."""

    penalty: float = 1.0
    min_n: int = 8

    def gain(self, logp_new: ArrayLike, logp_old: ArrayLike, k_extra: int = 1) -> float:
        a = np.asarray(logp_new, dtype=float)
        b = np.asarray(logp_old, dtype=float)
        if a.shape != b.shape:
            raise ValueError("log-likelihood arrays must match")
        n = a.size
        if n < self.min_n:
            return float("-inf")
        return float(np.sum(a - b) - self.penalty * 0.5 * k_extra * np.log(n))

    def decide(self, candidates: Mapping[str, tuple[ArrayLike, ArrayLike, int]]) -> OntologyDecision:
        """Pick the restructuring with the largest positive gain (None if none is positive).
        The choice is the argmax, so it does not depend on candidate order or naming."""
        gains = {name: self.gain(new, old, k) for name, (new, old, k) in candidates.items()}
        best = max(gains, key=lambda k: (gains[k], k), default=None)
        if best is None or gains[best] <= 0:
            return OntologyDecision(None, 0.0, gains)
        return OntologyDecision(best, gains[best], gains)
