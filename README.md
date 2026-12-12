# epistemic-gate

Three separate boundaries for generative systems, kept apart on purpose:

| Boundary | Object | What it decides |
| --- | --- | --- |
| Epistemic validity | `EpistemicGate` | admit items only where a finite-sample guarantee holds: with probability ≥ `confidence`, precision of the admitted set ≥ 1 − `alpha` (MAPIE risk control, Learn-then-Test with Holm correction) |
| Score calibration | `ScoreCalibrator` | map raw scores (logits, entropies, heuristic confidence) to calibrated probabilities by isotonic regression |
| Efficiency | `EfficiencyFrontier` | validated novelty per total cost across settings, with seed-level standard errors; a maximum inside noise is not reported as a peak |
| Ontology restructuring | `OntologyGate` | refine or coarsen an ontology only when the BIC / MDL gain is positive; choices are argmax, so order-invariant |

Import name: `epigate`.

## Install

```bash
pip install epistemic-gate
```

## Quick start

```python
import numpy as np
from epigate import EpistemicGate, ScoreCalibrator

raw_cal, correct_cal = ...      # model scores and verified labels on a calibration set
cal = ScoreCalibrator().fit(raw_cal, correct_cal)

gate = EpistemicGate(alpha=0.2, confidence=0.9)
report = gate.calibrate(cal.transform(raw_cal), correct_cal)
print(report.summary())

admit = gate.admit(cal.transform(raw_new))   # only these go on to verification / storage
```

If no threshold can give the guarantee, the gate says so and admits nothing.

## Contributors

- 이채문 (Chaemun Lee) — [CHML-real](https://github.com/CHML-real), author
- Claude (Anthropic) — co-author

## License

MIT
