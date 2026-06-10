# Changelog

All notable changes to this project are documented in this file.

## [0.2.1] - 2026-06-10

### Added

- `plot_convergence()` — matplotlib epoch diagnostics (`cgem[viz]`)
- `marginal_effects()`, `marginal_effects_ci()`, `average_marginal_effects()`
- Optional first-class terms: `XGBoostTerm`, `GAMTerm`, `RandomForestTerm`, `StatsmodelsOLSTerm`, `LogisticTerm`
- `CGEMClassifier` for binary classification (wrapper; core fit unchanged)

## [0.2.0] - 2026-06-10

### Added

- Nested package layout: `cgem/core/`, `cgem/terms/`
- Term registry (`create_term`, `register_term`) replacing unsafe model `eval()`
- Safe formula evaluation via AST-whitelisted NumPy expressions
- Early stopping, oscillation detection, and adaptive per-term learning rates
- `convergence_report()`, `summary()`, and `effect_frame()` on `CGEM`
- New terms: `CatEffectTerm`, `LinearTerm`, `PolynomialTerm`; fixed `MedianModel`
- Evaluation suite (`evals/`) with 10 causal scenarios and `baseline_v2`
- pytest suite and GitHub Actions CI
- `pyproject.toml` with optional dependency groups

### Changed

- `CGEM` uses `self.tparams` exclusively (no global `tparams` requirement)
- Lazy optional imports for xgboost / extended sklearn terms
- Version unified at 0.2.0

### Deprecated

- Setting `cgem.models.tparams` globally (pre-0.2 notebook pattern)

## [0.1.0] - prior

- Initial research-grade release
