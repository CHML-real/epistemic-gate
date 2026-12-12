# epistemic-gate — working rules

- Package code, docstrings, tests, README, CHANGELOG and commit messages are in English.
  Explanations to the maintainer (채문) are in Korean, short.
- `docs/dev/` is the knowledge base (Korean): design.md, decisions.md.
  Record every design change in decisions.md (date — decision — reason).
- Hard rules:
  - Do not re-implement conformal / risk-control theory; use MAPIE as the backend.
  - The three boundaries stay separate objects; no single "universal threshold".
  - Gate inputs must be in [0, 1]; heuristic scores go through ScoreCalibrator first.
  - Infeasible guarantees are reported, never silently relaxed.
- Commits are authored by Chaemun Lee; Claude is added only as `Co-authored-by`.
- Release order: commit → push → tag → GitHub Release → TestPyPI → PyPI.
  Bump the version in both pyproject.toml and src/epigate/__init__.py.
