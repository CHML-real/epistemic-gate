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
    """Count violations over all calibration draws, including abstentions.
    Holm over 101 thresholds is conservative: with 400 calibration items about half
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
    assert violations <= 15     # 0.10 target + binomial slack for 100 draws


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


def test_holm_keeps_valid_thresholds_when_other_thresholds_have_no_predictions():
    scores = np.repeat([0.1, 0.9], [400, 150])
    correct = np.repeat([0, 1], [400, 150])
    gate = EpistemicGate()
    report = gate.calibrate(scores, correct)
    assert report.feasible
    assert report.threshold == 0.11
    assert report.calibration_precision == 1.0
    assert max(report.valid_thresholds) <= 0.9
    assert np.array_equal(gate.admit(scores), correct.astype(bool))


def test_default_grid_can_select_the_endpoint():
    scores = np.repeat([0.99, 1.0], [500, 150])
    report = EpistemicGate().calibrate(scores, np.repeat([0, 1], [500, 150]))
    assert report.feasible
    assert report.threshold == 1.0


@pytest.mark.parametrize("bad_score", [np.nan, np.inf, -np.inf, -0.1, 1.1])
def test_gate_rejects_invalid_scores_during_calibration_and_admission(bad_score):
    gate = EpistemicGate()
    with pytest.raises(ValueError):
        gate.calibrate([bad_score, 0.5], [0, 1])
    assert not gate.calibrate([0.1, 0.5], [0, 0]).feasible
    with pytest.raises(ValueError):
        gate.admit([bad_score])
    assert not gate.admit([0.0, 0.5, 1.0]).any()


@pytest.mark.parametrize("labels", [[0.9, 1.9], [np.nan, 1], [0, 2]])
def test_gate_and_calibrator_reject_nonbinary_labels(labels):
    with pytest.raises(ValueError, match="binary"):
        EpistemicGate().calibrate([0.1, 0.9], labels)
    with pytest.raises(ValueError, match="binary"):
        ScoreCalibrator().fit([0.1, 0.9], labels)


@pytest.mark.parametrize("grid", [[], [np.nan], [1.1], [0.5, 0.5], [[0.5]]])
def test_gate_rejects_invalid_threshold_grids(grid):
    with pytest.raises(ValueError):
        EpistemicGate(grid=grid).calibrate([0.1, 0.9], [0, 1])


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
    s, y = _data(5000, rng, power=3.0)
    test_scores, test_labels = _data(5000, rng, power=3.0)
    before = expected_calibration_error(test_scores, test_labels)
    p = ScoreCalibrator().fit(s, y).transform(test_scores)
    assert expected_calibration_error(p, test_labels) < before / 3
    p2 = ScoreCalibrator(higher_is_better=False).fit(1 - s, y).transform(1 - test_scores)
    assert np.allclose(p, p2)


def test_score_calibration_and_ece_validate_nonfinite_and_empty_inputs():
    with pytest.raises(ValueError):
        ScoreCalibrator().fit([np.nan, 0.9], [0, 1])
    with pytest.raises(ValueError):
        ScoreCalibrator().fit([0.1, 0.9], [0, 1]).transform([np.inf])
    for prob, correct, bins in (
        ([], [], 10), ([np.nan], [1], 10), ([-0.1], [1], 10),
        ([0.3, 0.4], [1], 10), ([0.3], [2], 10), ([0.3], [1], 0),
    ):
        with pytest.raises(ValueError):
            expected_calibration_error(prob, correct, bins)
    assert expected_calibration_error([0, 1], [0, 1]) == 0.0


def test_frontier_flags_peak_inside_noise():
    rng = np.random.default_rng(4)
    flat = {t: list(0.02 + rng.normal(0, 0.01, 5)) for t in (0.5, 1.0, 2.0, 3.0)}
    r = EfficiencyFrontier().evaluate(flat)
    assert not r.distinct_peak and len(r.within_one_se) >= 2
    peaked = {0.5: [0.01] * 3 + [0.011], 1.0: [0.05, 0.051, 0.049, 0.05], 2.0: [0.012, 0.01, 0.011, 0.01]}
    r2 = EfficiencyFrontier().evaluate(peaked)
    assert r2.best == 1.0 and r2.interior_peak and r2.distinct_peak
    assert "distinct interior peak" in r2.summary()
    for bad_cost in (0, -1, np.nan, np.inf):
        with pytest.raises(ValueError):
            EfficiencyFrontier.efficiency(3, bad_cost)


def test_frontier_distinguishes_an_interior_peak_from_a_plateau():
    frontier = EfficiencyFrontier()
    settings = {0: [0.01] * 4, 1: [0.05] * 4, 2: [0.05] * 4, 3: [0.01] * 4}
    result = frontier.evaluate(settings)
    assert result.within_one_se == (1, 2)
    assert not result.distinct_peak
    for bad_seeds in ([], [np.nan], [np.inf], [[0.01], [0.02]]):
        with pytest.raises(ValueError):
            frontier.evaluate({**settings, 4: bad_seeds})
    assert not frontier.evaluate({0: [0], 1: [0.05] * 4, 2: [0]}).distinct_peak


def test_frontier_compares_only_settings_meeting_the_quality_floor():
    frontier = EfficiencyFrontier()
    values = {0: [0.10] * 4, 1: [0.50] * 4}
    assert frontier.evaluate(values).best == 1
    comparable = frontier.evaluate(values, quality={0: 0.95, 1: 0.40}, min_quality=0.90)
    assert comparable.best == 0
    assert comparable.settings == (0,)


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


def test_ontology_requires_finite_evidence_and_abstains_on_ties():
    gate = OntologyGate()
    valid = (np.full(10, -0.1), np.full(10, -0.7), 1)
    invalid = (np.full(10, np.nan), np.zeros(10), 1)
    for candidates in ({"x": invalid, "y": valid}, {"y": valid, "x": invalid}):
        with pytest.raises(ValueError, match="finite"):
            gate.decide(candidates)
    assert gate.decide({"first": valid, "second": valid}).candidate is None


def test_ontology_can_require_preservation_of_prior_validated_predictions():
    gate = OntologyGate()
    old = np.full(100, -1.0)
    candidates = {"regression": (np.full(100, -0.1), old, 1), "preserved": (np.full(100, -0.3), old, 1)}
    assert gate.decide(candidates).candidate == "regression"
    decision = gate.decide(candidates, preserves_prior={"regression": False, "preserved": True})
    assert decision.candidate == "preserved"
    assert decision.preservation_failed == ("regression",)
