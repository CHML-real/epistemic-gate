import numpy as np
import pytest

from epigate import (
    EfficiencyFrontier,
    EpistemicGate,
    OntologyGate,
    ScoreCalibrator,
    expected_calibration_error,
)


def _data(n, rng, power=2.0):
    s = rng.random(n)
    y = (rng.random(n) < s ** power).astype(int)
    return s, y


@pytest.mark.parametrize("n_cal,min_feasible", [(400, 40), (2000, 95)])
def test_gate_guarantee_over_100_simulations(n_cal, min_feasible):
    """Held-out precision falls below 1 - alpha in at most ~(1 - confidence) of draws.
    Holm over 100 thresholds is conservative: with 400 calibration items about half
    the draws find no valid threshold; with 2000 nearly all do."""
    rng = np.random.default_rng(0)
    alpha, conf, violations, feasible = 0.3, 0.9, 0, 0
    for _ in range(100):
        g = EpistemicGate(alpha=alpha, confidence=conf)
        s, y = _data(n_cal, rng)
        rep = g.calibrate(s, y)
        if not rep.feasible:
            continue
        feasible += 1
        st, yt = _data(20000, rng)
        adm = g.admit(st)
        if adm.any() and yt[adm].mean() < 1 - alpha:
            violations += 1
    assert feasible >= min_feasible
    assert violations / feasible <= 0.15     # 0.10 target + binomial slack for 100 draws


def test_gate_infeasible_admits_nothing():
    rng = np.random.default_rng(1)
    s = rng.random(300)
    y = (rng.random(300) < 0.2).astype(int)   # scores carry no information
    g = EpistemicGate(alpha=0.1, confidence=0.9)
    rep = g.calibrate(s, y)
    assert not rep.feasible and np.isinf(g.threshold)
    assert not g.admit(rng.random(50)).any()
    assert "nothing is admitted" in rep.summary()


def test_gate_input_validation():
    g = EpistemicGate()
    with pytest.raises(RuntimeError):
        g.admit([0.5])
    with pytest.raises(ValueError):
        g.calibrate([1.5, 0.2], [1, 0])
    with pytest.raises(ValueError):
        g.calibrate([0.5], [1, 0])
    with pytest.raises(ValueError):
        EpistemicGate(alpha=0.0)


def test_isotonic_monotone_and_matches_sklearn():
    rng = np.random.default_rng(2)
    raw = rng.normal(size=2000)
    y = (rng.random(2000) < 1 / (1 + np.exp(-2 * raw))).astype(float)
    cal = ScoreCalibrator().fit(raw, y)
    grid = np.linspace(-3, 3, 200)
    p = cal.transform(grid)
    assert np.all(np.diff(p) >= -1e-12) and p.min() >= 0 and p.max() <= 1
    sk = pytest.importorskip("sklearn.isotonic")
    ref = sk.IsotonicRegression(out_of_bounds="clip").fit(raw, y)
    assert np.allclose(cal.transform(raw), ref.predict(raw), atol=1e-9)


def test_calibration_reduces_ece_and_handles_lower_is_better():
    rng = np.random.default_rng(3)
    s, y = _data(5000, rng, power=3.0)         # raw score overstates correctness
    before = expected_calibration_error(s, y)
    p = ScoreCalibrator().fit_transform(s, y)
    assert expected_calibration_error(p, y) < before / 3
    ent = 1 - s                                 # entropy-like: lower is better
    p2 = ScoreCalibrator(higher_is_better=False).fit_transform(ent, y)
    assert np.allclose(p, p2)


def test_frontier_flags_peak_inside_noise():
    rng = np.random.default_rng(4)
    flat = {t: list(0.02 + rng.normal(0, 0.01, 5)) for t in (0.5, 1.0, 2.0, 3.0)}
    r = EfficiencyFrontier().evaluate(flat)
    assert not r.distinct_peak and len(r.within_one_se) >= 2
    peaked = {0.5: [0.01] * 3 + [0.011], 1.0: [0.05, 0.051, 0.049, 0.05], 2.0: [0.012, 0.01, 0.011, 0.01]}
    r2 = EfficiencyFrontier().evaluate(peaked)
    assert r2.best == 1.0 and r2.interior_peak and r2.distinct_peak
    assert "distinct interior peak" in r2.summary()
    assert EfficiencyFrontier.efficiency(3, 0) == 0.0


def test_ontology_gate_bic_and_argmax_decision():
    gate = OntologyGate(penalty=1.0, min_n=5)
    n = 100
    assert gate.gain(np.full(n, -0.7), np.full(n, -0.7)) < 0
    assert gate.gain(np.full(n, -0.1), np.full(n, -0.7)) > 0
    assert gate.gain(np.zeros(3), np.zeros(3)) == float("-inf")
    cands = {"split_a": (np.full(n, -0.3), np.full(n, -0.7), 1),
             "split_b": (np.full(n, -0.1), np.full(n, -0.7), 1),
             "noop": (np.full(n, -0.7), np.full(n, -0.7), 1)}
    d = gate.decide(cands)
    assert d.candidate == "split_b"
    d2 = gate.decide(dict(reversed(list(cands.items()))))
    assert d2.candidate == "split_b"                       # order-invariant
    assert gate.decide({"noop": cands["noop"]}).candidate is None
    with pytest.raises(ValueError):
        gate.gain(np.zeros(10), np.zeros(9))
