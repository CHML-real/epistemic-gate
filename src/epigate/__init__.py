"""epistemic-gate (epigate): three separate boundaries for generative systems.

    EpistemicGate      validity: finite-sample precision guarantee (MAPIE risk control)
    ScoreCalibrator    raw scores -> calibrated probabilities (isotonic)
    EfficiencyFrontier efficiency: validated novelty per total cost, with seed uncertainty
    OntologyGate       restructuring: BIC / MDL gain of a new ontology

Contributors
------------
이채문 (Chaemun Lee)  https://github.com/CHML-real   author
Claude (Anthropic)                                  co-author
"""

from .boundaries import EfficiencyFrontier, FrontierResult, OntologyDecision, OntologyGate
from .calibrate import ScoreCalibrator, expected_calibration_error
from .epistemic import EpistemicGate, GateReport

__version__ = "0.1.1"
__author__ = "Chaemun Lee"

__all__ = [
    "EfficiencyFrontier",
    "EpistemicGate",
    "FrontierResult",
    "GateReport",
    "OntologyDecision",
    "OntologyGate",
    "ScoreCalibrator",
    "expected_calibration_error",
]
