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
from numbers import Integral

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
    distinct_peak: bool          # only the interior best is within its 1-SE band

    def summary(self) -> str:
        shape = "distinct interior peak" if self.distinct_peak else (
            "interior maximum inside noise" if self.interior_peak else "maximum at the edge of the range")
        return f"best setting {self.best} ({shape}); within 1 SE: {list(self.within_one_se)}"


class EfficiencyFrontier:
    """Efficiency of one setting = validated_novel / total_cost, per seed."""

    @staticmethod
    def efficiency(validated_novel: float, total_cost: float) -> float:
        if not np.isfinite(validated_novel) or validated_novel < 0:
            raise ValueError("validated_novel must be finite and non-negative")
        if not np.isfinite(total_cost) or total_cost <= 0:
            raise ValueError("total_cost must be finite and positive")
        efficiency = validated_novel / total_cost
        if not np.isfinite(efficiency):
            raise ValueError("efficiency must be finite")
        return efficiency

    def evaluate(
        self,
        per_setting: Mapping[float, Sequence[float]],
        *,
        quality: Mapping[float, float] | None = None,
        min_quality: float | None = None,
    ) -> FrontierResult:
        """Compare per-seed efficiencies, optionally subject to a common quality floor.

        Supply quality measured on a common held-out evaluation. Settings that
        miss the floor are excluded before calculating the frontier.
        """
        if not per_setting:
            raise ValueError("no settings")
        if not np.isfinite(list(per_setting)).all():
            raise ValueError("settings must be finite")
        if (quality is None) != (min_quality is None):
            raise ValueError("quality and min_quality must be supplied together")
        xs = sorted(per_setting)
        if quality is not None and min_quality is not None:
            if quality.keys() != per_setting.keys():
                raise ValueError("quality must cover exactly the supplied settings")
            if not np.isfinite(min_quality) or not np.isfinite(list(quality.values())).all():
                raise ValueError("quality values must be finite")
            xs = [x for x in xs if quality[x] >= min_quality]
            if not xs:
                raise ValueError("no setting reaches the minimum quality")
        vals = [np.asarray(per_setting[x], dtype=float) for x in xs]
        if any(v.ndim != 1 or v.size == 0 or not np.isfinite(v).all() for v in vals):
            raise ValueError("each setting needs a non-empty vector of finite seed efficiencies")
        mean = np.array([v.mean() for v in vals])
        se = np.array([v.std(ddof=1) / np.sqrt(v.size) if v.size > 1 else np.inf for v in vals])
        i = int(np.argmax(mean))
        band = mean[i] - se[i]
        within = tuple(float(x) for x, m in zip(xs, mean, strict=True) if m >= band)
        interior = 0 < i < len(xs) - 1
        distinct = interior and len(within) == 1 and bool(np.isfinite(se).all())
        return FrontierResult(tuple(float(x) for x in xs), tuple(map(float, mean)), tuple(map(float, se)),
                              float(xs[i]), within, interior, distinct)


@dataclass(frozen=True)
class OntologyDecision:
    candidate: str | None
    gain: float
    gains: dict[str, float]
    preservation_failed: tuple[str, ...] = ()


@dataclass
class OntologyGate:
    """BIC: gain = sum(logp_new - logp_old) - penalty * (k_extra / 2) * log(n)."""

    penalty: float = 1.0
    min_n: int = 8

    def gain(self, logp_new: ArrayLike, logp_old: ArrayLike, k_extra: int = 1) -> float:
        a = np.asarray(logp_new, dtype=float)
        b = np.asarray(logp_old, dtype=float)
        if a.ndim != 1 or a.shape != b.shape or a.size == 0:
            raise ValueError("log-likelihood arrays must be matching non-empty vectors")
        if not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError("log-likelihoods must be finite")
        if not isinstance(k_extra, Integral) or isinstance(k_extra, bool):
            raise ValueError("k_extra must be an integer")
        if not isinstance(self.min_n, Integral) or isinstance(self.min_n, bool) or self.min_n < 1:
            raise ValueError("min_n must be a positive integer")
        if not np.isfinite(self.penalty) or self.penalty < 0:
            raise ValueError("penalty must be finite and non-negative")
        n = a.size
        if n < self.min_n:
            return float("-inf")
        with np.errstate(over="ignore", invalid="ignore"):
            gain = float(np.sum(a - b) - self.penalty * 0.5 * k_extra * np.log(n))
        if not np.isfinite(gain):
            raise ValueError("computed gain must be finite")
        return gain

    def decide(
        self,
        candidates: Mapping[str, tuple[ArrayLike, ArrayLike, int]],
        *,
        preserves_prior: Mapping[str, bool] | None = None,
    ) -> OntologyDecision:
        """Select a unique positive winner on a common set of observations.

        When provided, preserves_prior records independent verification of each
        candidate against prior validated predictions in their applicable domain.
        """
        if preserves_prior is not None and (
            preserves_prior.keys() != candidates.keys()
            or any(not isinstance(result, (bool, np.bool_)) for result in preserves_prior.values())
        ):
            raise ValueError("preserves_prior must supply a Boolean verdict for each candidate")
        gains = {name: self.gain(new, old, k) for name, (new, old, k) in candidates.items()}
        failed = () if preserves_prior is None else tuple(sorted(
            name for name, preserved in preserves_prior.items() if not preserved
        ))
        eligible = {name: gain for name, gain in gains.items() if name not in failed and gain > 0}
        best_gain = max(eligible.values(), default=0.0)
        winners = [name for name, gain in eligible.items() if gain == best_gain]
        if len(winners) != 1:
            return OntologyDecision(None, 0.0, gains, failed)
        return OntologyDecision(winners[0], best_gain, gains, failed)
