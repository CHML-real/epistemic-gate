"""Map raw scores (logits, ecp/sna scores, semantic entropy, ...) to
calibrated probabilities of being correct, by isotonic regression
(pool-adjacent-violators). Monotone, so the ranking of items is kept.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from numbers import Integral

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = ["ScoreCalibrator", "expected_calibration_error"]


def _pav(y: NDArray[np.float64], w: NDArray[np.float64]) -> NDArray[np.float64]:
    """Weighted pool-adjacent-violators for a non-decreasing fit."""
    vals: list[float] = []
    wts: list[float] = []
    sizes: list[int] = []
    for yi, wi in zip(y, w, strict=True):
        vals.append(float(yi))
        wts.append(float(wi))
        sizes.append(1)
        while len(vals) > 1 and vals[-2] > vals[-1]:
            v2, w2, n2 = vals.pop(), wts.pop(), sizes.pop()
            v1, w1, n1 = vals.pop(), wts.pop(), sizes.pop()
            wt = w1 + w2
            vals.append((v1 * w1 + v2 * w2) / wt)
            wts.append(wt)
            sizes.append(n1 + n2)
    return np.repeat(np.asarray(vals), sizes)


@dataclass
class ScoreCalibrator:
    """Isotonic calibration. `higher_is_better=False` for scores such as entropy."""

    higher_is_better: bool = True
    x_: NDArray[np.float64] = field(default_factory=lambda: np.empty(0))
    y_: NDArray[np.float64] = field(default_factory=lambda: np.empty(0))

    def fit(self, score: ArrayLike, correct: ArrayLike) -> ScoreCalibrator:
        s = np.asarray(score, dtype=float).ravel()
        y = np.asarray(correct, dtype=float).ravel()
        if s.shape != y.shape or s.size < 2:
            raise ValueError("need at least two (score, correct) pairs of equal length")
        if not np.isfinite(s).all() or not np.isin(y, (0, 1)).all():
            raise ValueError("scores must be finite and correct must contain only binary labels 0 and 1")
        if not self.higher_is_better:
            s = -s
        order = np.argsort(s, kind="mergesort")
        xs, ys = s[order], y[order]
        ux, inv = np.unique(xs, return_inverse=True)       # tie groups
        w = np.bincount(inv).astype(float)
        ym = np.bincount(inv, weights=ys) / w
        self.x_ = ux
        self.y_ = _pav(ym, w)
        return self

    def transform(self, score: ArrayLike) -> NDArray[np.float64]:
        if self.x_.size == 0:
            raise RuntimeError("fit the calibrator first")
        s = np.asarray(score, dtype=float)
        if not np.isfinite(s).all():
            raise ValueError("scores must be finite")
        if not self.higher_is_better:
            s = -s
        return np.clip(np.interp(s, self.x_, self.y_), 0.0, 1.0)

    def fit_transform(self, score: ArrayLike, correct: ArrayLike) -> NDArray[np.float64]:
        return self.fit(score, correct).transform(score)


def expected_calibration_error(prob: ArrayLike, correct: ArrayLike, n_bins: int = 10) -> float:
    """ECE with equal-width bins."""
    p = np.asarray(prob, dtype=float).ravel()
    y = np.asarray(correct, dtype=float).ravel()
    if not isinstance(n_bins, Integral) or isinstance(n_bins, bool) or n_bins < 1:
        raise ValueError("n_bins must be a positive integer")
    if p.shape != y.shape or p.size == 0:
        raise ValueError("prob and correct need the same non-zero length")
    if not np.all(np.isfinite(p) & (p >= 0) & (p <= 1)) or not np.isin(y, (0, 1)).all():
        raise ValueError("prob must lie in [0, 1] and correct must contain only binary labels 0 and 1")
    bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            ece += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(ece)
