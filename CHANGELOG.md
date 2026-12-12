# Changelog

## [Unreleased]

### Documentation

- README: PyPI, Python, CI and license badges, a related-packages table and PyPI install commands.

## [0.1.1] - 2026-12-12

### Fixed

- Keep valid Holm thresholds when other thresholds have zero admitted samples.
- Include threshold 1.0 and reject malformed scores, labels, threshold grids and calibration metrics.
- Require independent score fitting and risk calibration in the quick start.
- Reject invalid efficiency inputs and distinguish a unique peak from a plateau.
- Reject invalid ontology gains and abstain on tied winners.

### Added

- Optional common quality floor for efficiency comparisons and a prior-prediction preservation check for ontology decisions.

## [0.1.0] - 2026-12-12

### Added
- `EpistemicGate` with `GateReport`: precision guarantee via MAPIE risk control; reports infeasibility.
- `ScoreCalibrator`: weighted pool-adjacent-violators isotonic calibration; `expected_calibration_error`.
- `EfficiencyFrontier`: per-setting mean, standard error, one-standard-error set, interior / distinct peak flags.
- `OntologyGate`: BIC gain and order-invariant argmax decision.
