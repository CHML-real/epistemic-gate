"""Epistemic validity boundary: admit only what a finite-sample guarantee allows.

Backed by MAPIE's risk control (Learn-then-Test with a family-wise error
correction): with probability at least `confidence` over the calibration
draw, the population precision among admitted items is at least 1 - alpha.
The score function and grid must be fixed independently of the labeled
calibration draw, with independent samples from the deployment distribution.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = ["EpistemicGate", "GateReport"]


def _probabilities(score: ArrayLike) -> NDArray[np.float64]:
    values = np.asarray(score, dtype=float)
    if not np.all(np.isfinite(values) & (values >= 0) & (values <= 1)):
        raise ValueError("scores must be finite and lie in [0, 1]; calibrate raw scores first")
    return values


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
            return (f"no tested threshold was certified for precision >= {1 - self.alpha:.2f} at "
                    f"confidence {self.confidence:.2f} (n={self.n_calibration}); nothing is admitted")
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
    grid: NDArray[np.float64] = field(default_factory=lambda: np.round(np.linspace(0.0, 1.0, 101), 2))
    fwer_method: str = "bonferroni_holm"
    threshold: float = float("inf")
    report: GateReport | None = None

    def __post_init__(self) -> None:
        if not 0 < self.alpha < 1 or not 0 < self.confidence < 1:
            raise ValueError("alpha and confidence must lie in (0, 1)")

    def calibrate(self, score: ArrayLike, correct: ArrayLike) -> GateReport:
        from mapie.risk_control import BinaryClassificationController, FWERBonferroniHolm

        class HolmWithEmptyPredictions(FWERBonferroniHolm):
            def run(self, p_values: NDArray[np.float64], delta: float) -> NDArray[np.int_]:
                # A threshold without observations cannot be certified. Keep it
                # in the hypothesis family and prevent its NaN from stopping Holm.
                return super().run(np.where(np.isnan(p_values), 1.0, p_values), delta)

        s = _probabilities(score).ravel()
        y = np.asarray(correct).ravel()
        if s.shape != y.shape or s.size == 0:
            raise ValueError("score and correct need the same non-zero length")
        if not np.all(np.isin(y, (0, 1))):
            raise ValueError("correct must contain only binary labels 0 and 1")
        y = y.astype(int)
        grid = _probabilities(self.grid)
        if grid.ndim != 1 or grid.size == 0 or np.unique(grid).size != grid.size:
            raise ValueError("grid must be a non-empty vector of distinct thresholds")
        self.__post_init__()
        fwer_method = (
            HolmWithEmptyPredictions() if self.fwer_method == "bonferroni_holm" else self.fwer_method
        )
        ctrl = BinaryClassificationController(
            predict_function=lambda X: np.column_stack([1.0 - X[:, 0], X[:, 0]]),
            risk="precision", target_level=1.0 - self.alpha, confidence_level=self.confidence,
            list_predict_params=grid, fwer_method=fwer_method)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            ctrl.calibrate(s.reshape(-1, 1), y)
        valid = ctrl.valid_predict_params
        best = ctrl.best_predict_param
        self.threshold = float(best) if best is not None else float("inf")
        feasible = best is not None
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
        s = _probabilities(score)
        if not self.report.feasible:
            return np.zeros_like(s, dtype=bool)
        return s >= self.report.threshold
