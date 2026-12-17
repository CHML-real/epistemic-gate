# epistemic-gate

[![PyPI](https://img.shields.io/pypi/v/epistemic-gate)](https://pypi.org/project/epistemic-gate/) [![Python](https://img.shields.io/pypi/pyversions/epistemic-gate)](https://pypi.org/project/epistemic-gate/) [![CI](https://github.com/CHML-real/epistemic-gate/actions/workflows/ci.yml/badge.svg)](https://github.com/CHML-real/epistemic-gate/actions/workflows/ci.yml) [![License: CHML Restricted](https://img.shields.io/badge/license-CHML%20Restricted-red.svg)](LICENSE)

Epistemic Gate separates the three decisions of screening generated candidates, comparing
efficiency, and evaluating ontology revisions. Score calibration supports candidate screening.

| Boundary | Object | What it decides |
| --- | --- | --- |
| Epistemic validity | `EpistemicGate` | screen candidates with a finite-sample guarantee on population precision under the stated sampling assumptions (MAPIE Learn-then-Test, Holm correction by default) |
| Score calibration | `ScoreCalibrator` | map raw scores (logits, entropies, heuristic confidence) to calibrated probabilities by isotonic regression |
| Efficiency | `EfficiencyFrontier` | compare validated novelty per total cost with seed-level standard errors and an optional shared quality floor |
| Ontology restructuring | `OntologyGate` | select a unique positive BIC gain and optionally require each candidate to preserve prior validated predictions |

Import name: `epigate`.

## Install

```bash
pip install epistemic-gate              # import as epigate
pip install 'epistemic-gate[sklearn]'   # scikit-learn score models
```

## Quick start

```python
from epigate import EpistemicGate, ScoreCalibrator


def screen_candidates(raw_fit, correct_fit, raw_holdout, correct_holdout, raw_new):
    # Fit the score mapping on one labeled sample and freeze it.
    calibrator = ScoreCalibrator().fit(raw_fit, correct_fit)

    # Test prespecified thresholds on a separate, independent labeled sample.
    gate = EpistemicGate(alpha=0.2, confidence=0.9)
    report = gate.calibrate(calibrator.transform(raw_holdout), correct_holdout)
    to_verify = gate.admit(calibrator.transform(raw_new))
    return report, to_verify
```

Both labeled samples use independently verified 0/1 labels, with `1` meaning verified correct.
Keep unresolved candidates pending. Use the returned mask to queue independent verification of new
candidates. Only candidates verified at that step may enter the verified knowledge store.

With a fixed score function and threshold grid, and independent calibration observations drawn from
the deployment distribution, Learn-then-Test controls the chance of certifying a threshold whose
population precision is below `1 - alpha` at `1 - confidence`. The report describes a population
guarantee for the screened set. Its calibration precision is an observed diagnostic. If no
threshold is certified, the mask is all false for valid input. A pooled gate can conceal high
error rates in particular groups. When separate subgroup guarantees are required, predefine groups
(for example, prompt completeness or task), calibrate separate gates on representative data, and
allocate the overall error budget across groups before testing.

## Efficiency and ontology comparisons

- Compute total cost in a consistent unit and include generation, retrieval, evaluation,
  verification, restructuring and retries where applicable. Pass held-out quality by setting and a
  common `min_quality` to filter the efficiency frontier. For a matched-quality cost-savings claim,
  also compare costs directly with a baseline at comparable quality. The one-standard-error band
  is a descriptive heuristic.
- Supply ontology candidates scored on the same evaluation observations and baseline. For an
  ontology change, independently check prior predictions within their applicable domain and pass
  a Boolean `preserves_prior` verdict for every candidate. A positive BIC gain alone describes
  aggregate fit versus model complexity. A tie leaves the decision pending.

## Related packages

| Package | Role |
| --- | --- |
| [epistemic-space](https://pypi.org/project/epistemic-space/) | shared types: predictive simplex, partition lattice, prompt lattice, five-axis outcome, cost ledger |
| [kledger](https://pypi.org/project/kledger/) | two-store knowledge ledger with an append-only event log |
| **epistemic-gate** (this package) | validity gate, efficiency frontier and ontology gate on a MAPIE backend |
| [duens](https://pypi.org/project/duens/) | dual ensembles, error-correlation estimates and minority hypotheses |
| [leapsim](https://pypi.org/project/leapsim/) | simulation testbed built on the four packages above |
| [leapsim-bench](https://github.com/CHML-real/leapsim-bench) | benchmark runs; results also on [Hugging Face](https://huggingface.co/datasets/CHML-real/leapsim-bench) |

## Contributors

- 이채문 (Chaemun Lee) — [CHML-real](https://github.com/CHML-real), author
- Claude (Anthropic) — co-author

## License

CHML Restricted License (Korea Exclusion) v1.0 — see [LICENSE](LICENSE).
Use by nationals and legal entities of the Republic of Korea is not permitted, except for the author, Chaemun Lee (이채문).
Versions released before 2026-12-17 remain under the MIT License.
