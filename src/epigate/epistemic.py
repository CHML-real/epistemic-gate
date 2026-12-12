"""Epistemic validity boundary: admit only what a finite-sample guarantee allows.

Backed by MAPIE's risk control (Learn-then-Test with a family-wise error
correction): with probability at least `confidence` over the calibration
draw, the precision of the admitted set is at least 1 - alpha.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = ["EpistemicGate", "GateReport"]


@dataclass(frozen=True)
class GateReport:
    alpha: float
    confidence: float
    threshold: float            # inf when no threshold is valid
    feasible: bool
    n_calibration: int
    admitted_fraction: float    # on the calibration set
    calibration_precision: float
    valid_thresholds: tuple[float, ...] = ()

    def summary(self) -> str:
        if not self.feasible:
            return (f"no threshold guarantees precision >= {1 - self.alpha:.2f} at confidence "
                    f"{self.confidence:.2f} (n={self.n_calibration}); nothing is admitted")
        return (f"threshold {self.threshold:.3f}: precision >= {1 - self.alpha:.2f} with confidence "
                f"{self.confidence:.2f}; admits {self.admitted_fraction:.1%} of calibration items "
                f"(empirical precision {self.calibration_precision:.3f}, n={self.n_calibration})")


@dataclass
class EpistemicGate:
    """Admit items whose score is at least a calibrated threshold.

    score   : any number in [0, 1] that is higher for items more likely correct
              (calibrate raw model scores with ScoreCalibrator first)
    correct : 1 if the calibration item was verified correct, else 0
    """

    alpha: float = 0.2
    confidence: float = 0.9
    grid: NDArray[np.float64] = field(default_factory=lambda: np.round(np.arange(0.0, 1.0, 0.01), 2))
    fwer_method: str = "bonferroni_holm"
    threshold: float = float("inf")
    report: GateReport | None = None

    def __post_init__(self) -> None:
        if not 0 < self.alpha < 1 or not 0 < self.confidence < 1:
            raise ValueError("alpha and confidence must lie in (0, 1)")

    def calibrate(self, score: ArrayLike, correct: ArrayLike) -> GateReport:
        from mapie.risk_control import BinaryClassificationController

        s = np.asarray(score, dtype=float).ravel()
        y = np.asarray(correct).astype(int).ravel()
        if s.shape != y.shape or s.size == 0:
            raise ValueError("score and correct need the same non-zero length")
        if np.any((s < 0) | (s > 1)):
            raise ValueError("scores must lie in [0, 1]; calibrate raw scores first")
        ctrl = BinaryClassificationController(
            predict_function=lambda X: np.column_stack([1.0 - X[:, 0], X[:, 0]]),
            risk="precision", target_level=1.0 - self.alpha, confidence_level=self.confidence,
            list_predict_params=self.grid, fwer_method=self.fwer_method)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            ctrl.calibrate(s.reshape(-1, 1), y)
        valid = np.atleast_1d(getattr(ctrl, "valid_predict_params", np.array([])))
        best = getattr(ctrl, "best_predict_param", None)
        feasible = best is not None and valid.size > 0
        self.threshold = float(np.ravel(np.asarray(best, dtype=float))[0]) if feasible else float("inf")
        adm = s >= self.threshold
        self.report = GateReport(
            alpha=self.alpha, confidence=self.confidence, threshold=self.threshold, feasible=feasible,
            n_calibration=int(s.size), admitted_fraction=float(adm.mean()),
            calibration_precision=float(y[adm].mean()) if adm.any() else float("nan"),
            valid_thresholds=tuple(float(v) for v in valid.ravel()))
        return self.report

    def admit(self, score: ArrayLike) -> NDArray[np.bool_]:
        if self.report is None:
            raise RuntimeError("calibrate the gate first")
        return np.asarray(score, dtype=float) >= self.threshold
