# CGEM Library Improvement Plan

**Document version:** 1.0  
**Date:** 2026-06-10  
**Status:** Executed (v0.2.0) — 2026-06-10  
**Baseline reference:** `evals/reports/baseline_v2` (mean holdout R² ≈ 0.72 across 10 causal scenarios)

---

## Executive Summary

Collaborative Generalized Effects Modeling (CGEM) is a structurally innovative library: users declare a compositional formula (`TGT = A_EFF * B_EFF / C_EFF`), and the engine collaboratively learns per-row effect terms through iterative algebraic inversion and sub-model fitting. The concept is differentiated and valuable.

The implementation, however, remains **research-grade**: global variable leaks, `eval()`-based formula execution, incomplete term catalog, no automated tests in CI, and minimal convergence controls. Recent work established an **evaluation battery** (`evals/`) with reproducible causal datasets and baseline scores — giving us an objective regression gate before any refactor.

This plan organizes improvements into **five phases**, ordered by dependency and risk. The goal is to evolve CGEM from a promising prototype into a **professional, maintainable Python package** without breaking the core algorithm or the baseline_v2 benchmarks (beyond documented, justified changes).

---

## What CGEM Is (Context)

CGEM fits models where:

1. A **structural formula** defines how effect terms combine (additive, multiplicative, ratio, log/exp, nested).
2. Each **effect term** is learned by a pluggable sub-model (`ScalarTerm`, `CatRegModel`, `OLS`, etc.).
3. Training is **iterative**: algebraically infer implied effects → fit sub-models → soft-update with per-term learning rates.
4. A **Transient DataFrame (TDF)** holds per-observation effect values that evolve each epoch.

CGEM occupies a niche between SEM (structural equations), GAM (additive smooth terms), and end-to-end ML (black-box prediction). Its value proposition is **interpretable decomposition under a declared causal/compositional hypothesis**.

---

## Current State (as of 2026-06-10)

### Strengths

| Area | Detail |
|------|--------|
| Novel framing | Compositional structural modeling with pluggable learners is rare in Python |
| Formula engine | SymPy-based parsing and inversion enables flexible structures |
| Per-term learning rates | Different convergence speeds for scalars vs. complex blocks |
| Epoch logging | `epoch_logs` stores per-term models and metrics each epoch |
| Evaluation suite | 10 causal scenarios, train/test CSVs, `run_benchmark.py`, `baseline_v2` |

### Known Weaknesses

| Issue | Severity | Impact |
|-------|----------|--------|
| Global `tparams` referenced in `fit()` / `predict()` / `initialize_tdf()` | **Critical** | Library breaks unless users pollute global namespace |
| `eval()` for formulas and model instantiation | **Critical** | Fragile, unsafe, hard to debug |
| No `tests/` in CI | **High** | Regressions undetected until manual notebook runs |
| Incomplete term catalog | **High** | Many sketched terms in docstrings only; `MedianModel` has `RobustMean` bug |
| No convergence control | **Medium** | Fixed epochs; oscillation observed in validation notebooks |
| SymPy `solve` failures | **Medium** | Some valid formulas (e.g. `Y = const + slope * A_VAR`) fail at init |
| Code duplication | **Medium** | `models.py` and `terms.py` duplicate imports and utilities |
| Heavy import-time deps | **Medium** | pygam, xgboost, statsmodels loaded even when unused |
| No inference layer | **Low–Med** | No SEs, marginal effects, or confidence intervals |
| Packaging gaps | **Medium** | No `__all__`, version drift, `setup.py`-only (no pyproject.toml) |

### Evaluation Baseline (v2)

Holdout test R² after realistic noise injection (target: all scenarios < 0.95):

| Scenario | Test R² | Structure |
|----------|--------:|-----------|
| s01_linear_additive | 0.601 | Additive linear |
| s02_multiplicative_segment | 0.803 | Multiplicative |
| s03_ratio_efficiency | 0.579 | Ratio |
| s04_log_elasticity | 0.729 | Log-linear / exp |
| s05_nested_sum_product | 0.695 | Multi-categorical product |
| s06_dual_categorical | 0.840 | Dual categorical × continuous |
| s07_treatment_engagement | 0.652 | Treatment × engagement |
| s08_quadratic_growth | 0.873 | Nonlinear (linear CGEM misspecified) |
| s09_supply_chain | 0.864 | Triple multiplicative (energy DGP) |
| s10_marketing_attribution | 0.596 | Compound attribution |

**Regression policy:** Future changes must not drop any scenario's test R² by more than **0.05** vs. `evals/reports/baselines.json` without documented justification.

---

## Goals and Success Criteria

### Primary Goals

1. **Correct, self-contained API** — no global variable dependencies; clear `CGEM` public interface.
2. **Safe formula execution** — replace bare `eval()` with a controlled expression evaluator.
3. **Automated quality gate** — pytest suite + CI running `evals/run_benchmark.py` against baselines.
4. **Stable convergence** — early stopping, oscillation detection, sensible defaults for learning rates.
5. **Professional packaging** — pyproject.toml, version in one place, lazy optional deps, typed public API.

### Secondary Goals (post-foundation)

6. Expanded **term catalog** with validated, tested term classes.
7. **Formula robustness** for additive decompositions and edge-case SymPy failures.
8. **Inference utilities** — effect summaries, marginal effects, epoch diagnostics.
9. **Documentation** — API reference, migration guide, contributor guide.

### Non-Goals (this plan)

- Rigorous causal identification (IV, DAG adjustment) — CGEM encodes structure, not identification.
- Classification / probability estimation — defer unless explicitly scoped later.
- Prophet, CatBoost, full GAM parity — optional term plugins only after core is solid.
- Breaking API changes without deprecation period — Phase 1 maintains backward compatibility where feasible.

---

## Phase Overview

```mermaid
flowchart LR
    P1[Phase 1: Foundation] --> P2[Phase 2: Quality Gate]
    P2 --> P3[Phase 3: Algorithm Stability]
    P3 --> P4[Phase 4: Term Catalog]
    P4 --> P5[Phase 5: Inference and DX]
```

| Phase | Focus | Est. effort | Blocks |
|-------|-------|-------------|--------|
| **1** | API hardening, module structure | 2–3 days | Everything |
| **2** | Tests, CI, benchmark integration | 1–2 days | Phases 3–5 |
| **3** | Convergence, formula robustness | 2–4 days | Phase 4 |
| **4** | Term catalog expansion | 3–5 days | Phase 5 |
| **5** | Inference, docs, packaging polish | 3–5 days | Release |

---

## Phase 1: Foundation and API Hardening

**Objective:** Make the library usable as a normal Python package without notebook hacks.

### 1.1 Eliminate global `tparams` leak

**Problem:** `models.py` references bare `tparams` in `fit()`, `predict()`, and `initialize_tdf()` (e.g. lines 340–341, 444, 488–493).

**Tasks:**

- [ ] Replace all `tparams[...]` with `self.tparams[...]` in `CGEM`.
- [ ] Remove dependency on module-level or user-global `tparams`.
- [ ] Add a compatibility shim (deprecated warning) if `cgem.models.tparams` is set externally, for one release cycle.
- [ ] Update `evals/run_benchmark.py` to stop injecting module-level `tparams` once fixed.

**Acceptance:** `CGEM().fit()` works when `tparams` is defined only inside a function scope.

### 1.2 Replace `eval()` for model instantiation

**Problem:** `model = eval(self.tparams[term]['model'])` is brittle and unsafe.

**Tasks:**

- [ ] Create `cgem/registry.py` with a `TERM_REGISTRY` mapping names → classes/factories.
- [ ] Support string specs like `"OLS()"` via a small parser or explicit dict API: `{'class': 'OLS', 'kwargs': {}}`.
- [ ] Register builtins: `ScalarTerm`, `DirectVar`, `CatRegModel`, `OLS`, and common sklearn aliases.
- [ ] Deprecate raw `eval()` strings with migration examples in docs.

**Acceptance:** All 10 eval scenarios run without `eval()` for term construction.

### 1.3 Replace `eval()` for formula evaluation

**Problem:** `evaluation()` compiles SymPy output to a string and calls `eval(es)`.

**Tasks:**

- [ ] Build a safe evaluator that maps `df['COL']` column references to numpy arrays.
- [ ] Pre-compile formula expressions at `define_form()` time.
- [ ] Support `np.log`, `np.exp`, arithmetic operators only (whitelist).
- [ ] Add unit tests for formula evaluation edge cases (division, nested parens, log/exp).

**Acceptance:** Formula evaluation passes a security review (no arbitrary code execution from formula strings).

### 1.4 Module restructuring

**Tasks:**

- [ ] Split `models.py`:
  - `cgem/core/cgem.py` — `CGEM` class
  - `cgem/core/formula.py` — SymPy parsing, safe evaluation
  - `cgem/core/metrics.py` — `calc_r2`, `calc_rmse`
  - `cgem/io.py` — file utilities (optional, low priority)
- [ ] Split `terms.py`:
  - `cgem/terms/base.py` — validated terms
  - `cgem/terms/sklearn_terms.py` — thin wrappers
  - Move docstring-only sketches to `docs/PLANNED_TERMS.md` or `cgem/terms/_planned.py`
- [ ] Define explicit `__all__` in `cgem/__init__.py`.
- [ ] Add `cgem.__version__` synced with package metadata.

**Acceptance:** Import `from cgem import CGEM, CatRegModel, ScalarTerm` works; no star-import of 50+ sklearn symbols unless opted in.

### 1.5 Lazy optional dependencies

**Tasks:**

- [ ] Move pygam, xgboost, statsmodels imports inside term classes that need them.
- [ ] Define extras in pyproject.toml: `cgem[ml]`, `cgem[gam]`, `cgem[full]`.
- [ ] Core install requires only: numpy, pandas, scipy, scikit-learn, sympy.

**Acceptance:** `pip install cgem` succeeds without pygam/xgboost; import does not fail.

---

## Phase 2: Quality Gate (Tests and CI)

**Objective:** Every change is automatically verified against unit tests and the eval battery.

### 2.1 Unit test suite

**Tasks:**

- [ ] Create `tests/` with pytest structure:
  - `tests/test_formula.py` — parsing, inversion, safe eval
  - `tests/test_terms.py` — ScalarTerm, DirectVar, CatRegModel
  - `tests/test_cgem_fit.py` — smoke fits on tiny synthetic data
  - `tests/test_metrics.py` — R², RMSE
- [ ] Port critical cases from `TERM_MODELS_VALIDATION5.ipynb` to deterministic tests.
- [ ] Test formula failures (documented IndexError for `Y = const + slope * A_VAR`) — assert clear error message.

**Acceptance:** `pytest` passes locally; >80% coverage on `cgem/core/` and `cgem/terms/base.py`.

### 2.2 Benchmark integration

**Tasks:**

- [ ] Add `tests/test_eval_regression.py` that:
  - Loads `evals/reports/baselines.json`
  - Runs `run_benchmark` logic (or subprocess) on a fast subset (optional `--quick` with 1000 rows)
  - Asserts each scenario R² within tolerance of baseline
- [ ] Wire `evals/run_benchmark.py --report-id` into CI artifact upload.

**Acceptance:** CI fails if any scenario drops >0.05 R² vs. baseline without explicit override flag.

### 2.3 CI pipeline

**Tasks:**

- [ ] Add `.github/workflows/ci.yml`:
  - Python 3.9, 3.10, 3.11 matrix
  - `pip install -e ".[dev]"`
  - `pytest`
  - `python evals/run_benchmark.py --report-id ci_${{ github.sha }}`
- [ ] Keep existing PyPI publish workflow; trigger only on tags.
- [ ] Add pre-commit config (ruff/black optional) — lightweight, not blocking initially.

**Acceptance:** Green CI on main; benchmark report attached as artifact.

### 2.4 Packaging modernization

**Tasks:**

- [ ] Add `pyproject.toml` (PEP 621); migrate from `setup.py` or use hybrid during transition.
- [ ] Single source of truth for version (e.g. `cgem/__version__.py`).
- [ ] Add `LICENSE` consistency check (MIT).
- [ ] README: add badges for CI, PyPI version, Python versions.

---

## Phase 3: Algorithm Stability and Formula Robustness

**Objective:** Make fitting reliable across the eval battery without manual per-scenario tuning.

### 3.1 Convergence controls

**Tasks:**

- [ ] **Early stopping:** Stop when holdout or training RMSE improvement < ε for `patience` epochs.
- [ ] **Oscillation detection:** Track per-term delta sign flips; reduce LR or halt when oscillating (validation notebooks show RMSE 0.11 → 0.37).
- [ ] **Epoch diagnostics API:** `model.convergence_report()` returning final RMSE, epochs run, per-term LR history.
- [ ] Sensible defaults: `n_epochs=50`, `patience=5`, `min_delta=1e-4`.

**Acceptance:** Benchmark runs with default hyperparameters match or beat baseline_v2 without per-scenario candidate search.

### 3.2 Learning rate strategy

**Tasks:**

- [ ] Document per-term `lr` semantics in API docs.
- [ ] Optional **adaptive LR:** scale down when term RMSE increases epoch-over-epoch.
- [ ] Optional **term-type defaults** (ScalarTerm: 0.3, OLS: 0.1, CatRegModel: 0.1).

**Acceptance:** s02 and s07 no longer require alternate candidate configs to converge.

### 3.3 `initialize_tdf()` robustness

**Tasks:**

- [ ] Audit initialization: implied-effect computation vs. constant `ival` seeding.
- [ ] Handle SymPy `solve` failures gracefully:
  - Detect when `solve(eq, var)` returns empty list
  - Fall back strategies: numerical imputation, user-provided `ival` only, or clear error with suggested formula rewrite
- [ ] Fix DirectVar + ScalarTerm additive formulas (documented IndexError in `notes/models.txt`).
- [ ] Add tests for `Y = intercept + (slope1 * A_VAR) + (slope2 * B_VAR)` decomposition.

**Acceptance:** All three VALIDATION5 formula patterns fit without IndexError.

### 3.4 Numerical stability

**Tasks:**

- [ ] Clip or regularize division when denominator effects approach zero (s09 original fill-rate failure mode).
- [ ] Add `np.errstate` context around formula evaluation; log warnings on divide-by-zero.
- [ ] Document bounded-target limitations in docs (ratios on [0,1] targets are hard).

**Acceptance:** Benchmark does not produce degenerate constant predictions (R² < -10) on any scenario.

### 3.5 Candidate selection in benchmark (optional simplification)

**Tasks:**

- [ ] Once defaults are stable, reduce `scenario_specs.py` to one config per scenario.
- [ ] Keep multi-candidate search as `--tune` flag for research, not default CI.

---

## Phase 4: Term Catalog Expansion

**Objective:** Deliver validated, tested effect learners beyond the current three.

### 4.1 Fix existing broken terms

**Tasks:**

- [ ] Fix `MedianModel`: `RobustMean` → `robust_mean`.
- [ ] Validate `PolyFit`, `InterpModel` with unit tests.
- [ ] Remove or quarantine duplicate `CatEffectTerm` docstring versions in `terms.py`.

### 4.2 Priority new terms

Implement in order of eval battery and README demand:

| Term | Purpose | Priority |
|------|---------|----------|
| `LinearTerm` | Thin sklearn OLS wrapper with CGEM interface | P0 |
| `PolynomialTerm` | Helps s08 without full misspecification | P1 |
| `CatEffectTerm` | Category → mean effect mapping (simpler than CatRegModel) | P1 |
| `UnivariateSplineTerm` | Smooth nonlinear (docstring exists) | P2 |
| `XGBoostTerm` / `RForestTerm` | ML-as-effect (optional dep) | P2 |
| `RandomEffectsModel` | statsmodels mixedlm wrapper (optional dep) | P3 |

**Acceptance:** Each new term has `tests/test_terms.py` coverage and a minimal eval scenario or sub-test.

### 4.3 Term plugin API

**Tasks:**

- [ ] Define abstract base: `class EffectTerm: fit(X, y), predict(X)`.
- [ ] Document how users register custom terms via `TERM_REGISTRY`.
- [ ] Validate interface: 1D and 2D X, empty X for ScalarTerm.

### 4.4 s08 eval improvement (optional)

**Tasks:**

- [ ] Add `suggested_cgem_formula_alt` using `PolynomialTerm` to scenario metadata.
- [ ] Benchmark both linear and polynomial specs; document expected R² lift.

---

## Phase 5: Inference, Documentation, and Developer Experience

**Objective:** Make CGEM actionable for analysts, not just modelers.

### 5.1 Effect summaries and diagnostics

**Tasks:**

- [ ] `model.summary()` — per-term sub-model coefficients / scalar values, final epoch metrics.
- [ ] `model.effect_frame(df)` — return DataFrame of learned per-row effects for inspection.
- [ ] `model.plot_convergence()` — RMSE/R² vs. epoch (matplotlib optional dep).

### 5.2 Marginal effects (initial)

**Tasks:**

- [ ] Numerical partial derivatives of formula w.r.t. each effect term at mean or per-row.
- [ ] Reference `notes/AverageMarginalEffects.pdf` for methodology alignment.
- [ ] Start with additive and multiplicative formulas; document limitations for ratios.

### 5.3 User documentation

**Tasks:**

- [ ] `docs/` expansion:
  - `API.md` — CGEM class reference
  - `FORMULAS.md` — supported syntax, SymPy limitations, examples
  - `TERMS.md` — term catalog with code samples
  - `MIGRATION.md` — global tparams → self.tparams, eval strings → registry
- [ ] Update README with eval suite quickstart and baseline interpretation.
- [ ] Consolidate `notes/CGEM_FEATURES.txt` roadmap into GitHub issues or `docs/ROADMAP.md`.

### 5.4 Example and notebook hygiene

**Tasks:**

- [ ] Update `CGEM_HELLO_WORLD2.ipynb` to use registry API (post Phase 1).
- [ ] Freeze validation notebooks or convert key cells to `tests/`.
- [ ] Move `examples/OLD/` to `archive/examples/` or delete with git history preserved.

### 5.5 Release process

**Tasks:**

- [ ] CHANGELOG.md with Keep a Changelog format.
- [ ] Version bump policy: patch for fixes, minor for terms/API additions, major for breaking changes.
- [ ] Post-release: run full benchmark, attach report to GitHub release.

---

## Risk Register

| Risk | Likelihood | Mitigation |
|------|------------|------------|
| Refactor breaks baseline scores | Medium | Phase 2 CI gate before large algorithm changes |
| SymPy solve failures unfixable for some formulas | Medium | Fallback init + clear errors; document supported patterns |
| Scope creep from `CGEM_FEATURES.txt` | High | Strict non-goals; Phase 5 inference is MVP only |
| Backward compat breaks notebook users | Medium | Deprecation warnings; migration guide; one minor release bridge |
| Optional deps still break imports | Low | Test `pip install cgem` without extras in CI |

---

## Execution Order and Dependencies

```
Phase 1.1–1.3  (tparams, eval removal)     ← START HERE
    ↓
Phase 1.4–1.5  (module split, lazy deps)
    ↓
Phase 2        (tests + CI)                ← GATE: no Phase 3+ without this
    ↓
Phase 3        (convergence, init fixes)
    ↓
Phase 4        (terms)                     ← can parallelize some terms
    ↓
Phase 5        (inference, docs, release)
```

**Recommended first PR:** Phase 1.1 only (global `tparams` fix) + Phase 2.1 minimal tests. Small, reviewable, immediate value.

---

## Metrics for “Done”

| Milestone | Criteria |
|-----------|----------|
| **M1: Safe core** | No global `tparams`; no `eval()` in fit/predict path |
| **M2: CI green** | pytest + benchmark regression on 3 Python versions |
| **M3: Stable fit** | Default hyperparameters pass all 10 eval scenarios within baseline tolerance |
| **M4: Term catalog** | ≥6 validated terms with tests |
| **M5: Release v0.2.0** | pyproject.toml, docs, CHANGELOG, PyPI publish |

---

## Appendix A: File Layout (Target)

```
cgem/
  __init__.py           # public API, __version__, __all__
  __version__.py
  core/
    cgem.py             # CGEM class
    formula.py          # SymPy + safe eval
    metrics.py
  terms/
    base.py             # ScalarTerm, DirectVar, CatRegModel
    sklearn_terms.py
    registry.py
  io.py                 # optional utilities
tests/
  test_formula.py
  test_terms.py
  test_cgem_fit.py
  test_eval_regression.py
evals/                  # existing — keep as integration benchmark
docs/
  IMPROVEMENT_PLAN.md   # this document
  API.md
  FORMULAS.md
  ...
reports/  → evals/reports/   # benchmark outputs
pyproject.toml
CHANGELOG.md
```

---

## Appendix B: Baseline v2 Reference Scores

Source: `evals/reports/baselines.json` (2026-06-10)

```
s01: R²=0.601  RMSE=51.74
s02: R²=0.803  RMSE=12.48
s03: R²=0.579  RMSE=3.72
s04: R²=0.729  RMSE=11352.00
s05: R²=0.695  RMSE=14.39
s06: R²=0.840  RMSE=8.59
s07: R²=0.652  RMSE=1.90
s08: R²=0.873  RMSE=8.88
s09: R²=0.864  RMSE=31.35
s10: R²=0.596  RMSE=0.74
Mean R²: 0.723
```

---

## Appendix C: Review Checklist (for maintainer sign-off)

Before execution begins, please confirm:

- [ ] Phase ordering and scope are acceptable
- [ ] Non-goals are agreeable (no classification/IV in this plan)
- [ ] Baseline regression tolerance (0.05 R²) is appropriate
- [ ] Target file layout (Appendix A) is acceptable or should stay flatter
- [ ] Priority of Phase 5 inference vs. Phase 4 terms
- [ ] Version target for first professional release (proposed: **v0.2.0** after M2–M3)

---

*Once approved, execution will begin with Phase 1.1 (global `tparams` fix) and Phase 2.1 (minimal pytest suite), then proceed per the dependency graph above.*
