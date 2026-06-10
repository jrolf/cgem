
![CGEM Logo](https://github.com/jrolf/cgem/blob/main/images/CGEM_LOGO.png)

# Collaborative Generalized Effects Modeling (CGEM)

[![PyPI version](https://img.shields.io/pypi/v/cgem.svg)](https://pypi.org/project/cgem/)
[![Python](https://img.shields.io/pypi/pyversions/cgem.svg)](https://pypi.org/project/cgem/)
[![CI](https://github.com/jrolf/cgem/actions/workflows/ci.yml/badge.svg)](https://github.com/jrolf/cgem/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**CGEM** is a Python library for **structural predictive modeling**: you declare how a target variable is composed from named *effects* (sub-models), and CGEM iteratively learns those effects from data while respecting your formula. It bridges classical statistics (OLS, categorical effects, log-linear forms) and machine learning (gradient boosting, forests, GAMs) inside a single, interpretable equation.

> **Current release:** `0.2.1` — professional refactor with term registry, safe formula evaluation, convergence controls, marginal effects, optional ML terms, binary classification wrapper, and a 10-scenario evaluation battery.

---

## Table of Contents

1. [Why CGEM?](#why-cgem)
2. [How CGEM Works](#how-cgem-works)
3. [Installation](#installation)
4. [Quick Start](#quick-start)
5. [Full Walkthrough: Multiplicative Causal Model](#full-walkthrough-multiplicative-causal-model)
6. [Core Concepts](#core-concepts)
7. [Formula Syntax](#formula-syntax)
8. [Term Models](#term-models)
9. [Fitting, Convergence, and Diagnostics](#fitting-convergence-and-diagnostics)
10. [Inference: Marginal Effects](#inference-marginal-effects)
11. [Binary Classification (`CGEMClassifier`)](#binary-classification-cgemclassifier)
12. [Custom and Optional Terms](#custom-and-optional-terms)
13. [Evaluation Suite](#evaluation-suite)
14. [Development and Testing](#development-and-testing)
15. [CI, Releases, and PyPI](#ci-releases-and-pypi)
16. [Repository Layout](#repository-layout)
17. [Migration from 0.1.x](#migration-from-01x)
18. [Known Limitations](#known-limitations)
19. [Further Documentation](#further-documentation)
20. [License and Contact](#license-and-contact)

---

## Why CGEM?

Many modeling workflows force a choice:

| Approach | Strength | Limitation |
|----------|----------|------------|
| **Single global model** (one big regression / ML model) | Strong predictive fit | Hard to encode *known structure* (multiplicative segments, ratios, nested blocks) |
| **Hand-built structural models** | Interpretable, domain-aligned | Brittle to implement; sub-models don't collaborate during training |
| **Causal DAG tooling** | Rigorous identification | Often requires explicit causal graphs and different estimation machinery |

CGEM occupies a practical middle ground:

- **You specify structure** — a master formula like `REVENUE = BASE + TRAFFIC_EFF * SEASON_EFF` or `TGT_Z = SEGMENT_EFF * LIN_DRIVER_EFF`.
- **Each effect is a learnable sub-model** — OLS block, categorical regressor, scalar, polynomial, XGBoost term, etc.
- **Training is collaborative** — CGEM alternates: invert the formula for each effect, fit that effect's sub-model to the *implied target*, soft-update effect columns, repeat until convergence.
- **Outputs stay interpretable** — per-row effect frames, convergence traces, marginal effects, and human-readable summaries.

CGEM is well suited for business analytics, marketing attribution, supply-chain decomposition, experimental analysis with treatment × engagement structures, and any domain where the *shape* of the relationship is known but the *parameters* must be learned jointly.

---

## How CGEM Works

At a high level, fitting proceeds in epochs:

```mermaid
flowchart LR
    A[Load DataFrame] --> B[define_form]
    B --> C[define_terms]
    C --> D[Initialize effect columns]
    D --> E{For each epoch}
    E --> F[For each effect term]
    F --> G[SymPy-invert formula → implied target for term]
    G --> H[Fit sub-model on xvars]
    H --> I[Soft-update effect column with learning rate]
    I --> F
    F --> E
    E --> J[predict / summary / effect_frame]
```

**Key mechanics:**

1. **Formula engine** — Parses `TARGET = ...` equations, identifies effect names on the RHS, and uses SymPy to algebraically solve for each effect during training.
2. **Term registry** — Sub-models are instantiated safely from strings like `"OLS()"` or `"CatRegModel()"` via a registry (no arbitrary `eval()`).
3. **Soft updates** — Each effect column is updated gradually (`lr` per term), reducing oscillation when effects interact multiplicatively.
4. **Stability controls (0.2.0+)** — Early stopping, oscillation detection, and adaptive learning rates per term type.

The target column is never directly regressed as a flat feature vector against all inputs. Instead, the **structural equation** governs how predictions are assembled, and each term learns its role inside that equation.

---

## Installation

**PyPI (recommended):**

```bash
pip install --upgrade cgem
```

**Optional dependency groups** (install only what you need):

| Extra | Install command | Enables |
|-------|-----------------|---------|
| `ml` | `pip install "cgem[ml]"` | `XGBoostTerm`, `XGR` registry alias |
| `gam` | `pip install "cgem[gam]"` | `GAMTerm` (pyGAM) |
| `full` | `pip install "cgem[full]"` | ML + GAM + statsmodels + pandas-ta terms |
| `viz` | `pip install "cgem[viz]"` | `plot_convergence()` (matplotlib) |
| `dev` | `pip install -e ".[dev]"` | pytest, coverage, matplotlib (from source) |

**Requirements:** Python ≥ 3.9. Core dependencies: NumPy, pandas, SciPy, scikit-learn, SymPy.

**Verify:**

```bash
pip show cgem
python -c "import cgem; print(cgem.__version__)"
```

**From source:**

```bash
git clone https://github.com/jrolf/cgem.git
cd cgem
pip install -e ".[dev]"
```

---

## Quick Start

```python
from cgem import CGEM

model = CGEM()
model.load_df(train_df)
model.define_form("REVENUE = BASE_EFF + LIN_TRAFFIC_EFF + LIN_BASKET_EFF")
model.define_terms({
    "BASE_EFF": {"model": "ScalarTerm()", "xvars": [], "ival": 50, "lr": 0.3},
    "LIN_TRAFFIC_EFF": {"model": "OLS()", "xvars": ["FOOT_TRAFFIC"], "ival": 1, "lr": 0.1},
    "LIN_BASKET_EFF": {"model": "OLS()", "xvars": ["AVG_BASKET"], "ival": 1, "lr": 0.1},
})
model.fit(n_epochs=40, patience=5, early_stopping=True)

preds = model.predict(test_df)
print(model.summary())
print(model.calc_r2(test_df["REVENUE"].values, preds))
```

---

## Full Walkthrough: Multiplicative Causal Model

This example mirrors the canonical CGEM proof: a continuous driver block multiplied by a categorical segment effect, with multiplicative noise. It uses the modern 0.2.x API throughout.

### 1. Simulate a structural data-generating process

```python
import numpy as np
import pandas as pd
from random import choice

def gen_segment_driver_data(n: int = 10_000, seed: int = 42) -> pd.DataFrame:
  rng = np.random.default_rng(seed)
  reg_a = rng.normal(10, 3, n)
  reg_b = rng.normal(12, 4, n)
  reg_c = rng.normal(15, 5, n)

  # Linear driver block (ground truth: intercept 20 + weighted sum)
  lin_driver = 20.0 + 1.0 * reg_a + 1.5 * reg_b + 2.0 * reg_c

  # Categorical segment multipliers
  cats = list("ABCDEFGHIJ")
  cat_effects = {c: round(e, 4) for c, e in zip(cats, np.linspace(0.5, 1.4, len(cats)))}
  cat_d = np.array([choice(cats) for _ in range(n)])
  segment = np.array([cat_effects[c] for c in cat_d])

  noise = rng.uniform(0.90, 1.10, n)
  tgt_z = lin_driver * segment * noise

  return pd.DataFrame({
      "TGT_Z": tgt_z,
      "REG_A": reg_a,
      "REG_B": reg_b,
      "REG_C": reg_c,
      "CAT_D": cat_d,
  })

train_df = gen_segment_driver_data(10_000, seed=1)
test_df = gen_segment_driver_data(10_000, seed=2)
```

### 2. Declare structure and terms

```python
from cgem import CGEM

formula = "TGT_Z = CAT_D_EFF * LIN_REG_EFF"

tparams = {
    "CAT_D_EFF": {
        "model": "CatRegModel()",
        "xvars": ["CAT_D"],
        "ival": 1.0,
        "lr": 0.1,
    },
    "LIN_REG_EFF": {
        "model": "OLS()",
        "xvars": ["REG_A", "REG_B", "REG_C"],
        "ival": 10.0,
        "lr": 0.1,
    },
}
```

| Key | Meaning |
|-----|---------|
| `model` | Registry name + constructor args, e.g. `"OLS()"`, `"CatRegModel()"`, `"ScalarTerm()"` |
| `xvars` | Columns passed to the sub-model when fitting this effect |
| `ival` | Initial value for the effect column before iterative refinement |
| `lr` | Soft-update learning rate for this effect (optional; defaults vary by term type) |

### 3. Fit with convergence controls

```python
model = CGEM()
model.load_df(train_df)
model.define_form(formula)
model.define_terms(tparams)

model.fit(
    n_epochs=50,
    patience=5,
    min_delta=1e-4,
    early_stopping=True,
    verbose=False,
)
```

### 4. Evaluate and inspect

```python
preds = model.predict(test_df)
actuals = test_df["TGT_Z"].values

print("Holdout R²:", round(model.calc_r2(actuals, preds), 5))
print("Holdout RMSE:", round(model.calc_rmse(actuals, preds), 5))
print(model.summary())

# Per-row learned effects (training frame)
effects = model.effect_frame(train_df)
print(effects.head())

# Epoch-by-epoch training diagnostics
report = model.convergence_report()
print(report.tail())
```

### 5. Visualize convergence (optional)

```bash
pip install "cgem[viz]"
```

```python
model.plot_convergence()  # matplotlib chart of epoch RMSE / R²
```

On the evaluation battery's `s02_multiplicative_segment` scenario (noisy synthetic data), CGEM 0.2.x typically achieves **holdout R² ≈ 0.79** with the canonical multiplicative formula.

---

## Core Concepts

### Structural formula

A CGEM model is defined by a single equation:

```
TARGET = <expression of effect names>
```

- The **left-hand side** must be one column name (the target / `YVar`).
- The **right-hand side** uses effect names that you define in `define_terms()`.
- Supported operators and functions are documented in [Formula Syntax](#formula-syntax) and in [`docs/FORMULAS.md`](docs/FORMULAS.md).

### Effects vs. features

An **effect** is a per-row column learned during training — not a raw input feature. Raw inputs enter through `xvars` on each term's sub-model. For example, `CAT_D` is a feature; `CAT_D_EFF` is the learned segment multiplier column that CGEM alternately refits.

### Term models (sub-models)

Each effect name maps to a **term model** — a small supervised learner that, each epoch, predicts the algebraically implied target for that effect. Built-in terms include scalars, OLS blocks, categorical regressors, polynomials, and optional ML wrappers.

### Collaborative learning

Unlike stacking or naive two-stage modeling, CGEM **re-solves the master equation** for each effect every epoch. Multiplicative and ratio structures therefore receive consistent gradients-like pressure across terms, not independent fits that are multiplied after the fact.

### `self.tparams` (0.2.0+)

Term configuration is stored on the model instance (`model.tparams`). You no longer need a module-level `tparams` variable in global scope (see [Migration](#migration-from-01x)).

---

## Formula Syntax

CGEM formulas use standard arithmetic with effect names as symbols.

**Supported:**

| Construct | Example |
|-----------|---------|
| Addition / subtraction | `Y = A_EFF + B_EFF - C_EFF` |
| Multiplication / division | `Y = NUM_EFF / DEN_EFF` |
| Powers | `Y = BASE_EFF ** 2` |
| Grouping | `Y = (BASE_EFF + REGION_EFF) * SEASON_EFF` |
| `log()`, `exp()` | `Y = exp(LOG_LINEAR_EFF)` → evaluated via `np.log` / `np.exp` |

**DirectVar decomposition** — express linear regression as scalars × observed columns:

```python
model.define_form("Y = INTERCEPT + (SLOPE_A * A_VAR) + (SLOPE_B * B_VAR)")
# A_VAR / B_VAR → DirectVar(); slopes → ScalarTerm()
```

**Important:** SymPy must be able to invert the formula for each effect during training. Pathological ratios on narrow bounded intervals can be numerically unstable. See [`docs/FORMULAS.md`](docs/FORMULAS.md) for examples and edge cases.

---

## Term Models

### Built-in terms (always available)

| Registry name | Class | Typical use |
|---------------|-------|-------------|
| `ScalarTerm()` | `ScalarTerm` | Intercepts, scalar multipliers |
| `DirectVar()` | `DirectVar` | Pass-through of a single input column |
| `OLS()` | `LinearRegression` | Linear block on `xvars` |
| `LinearTerm()` | `LinearTerm` | Linear term helper |
| `PolynomialTerm()` | `PolynomialTerm` | Polynomial features |
| `PolyFit()` | `PolyFit` | Polynomial fit helper |
| `CatRegModel()` | `CatRegModel` | Categorical → continuous effect |
| `CatEffectTerm()` | `CatEffectTerm` | Direct categorical effect mapping |
| `MedianModel()` | `MedianModel` | Robust location term |
| `InterpModel()` | `InterpModel` | Interpolation-based term |

### sklearn registry aliases (when installed)

`ETR` (ExtraTrees), `GBR` (GradientBoosting), `MLP` (neural net), `XGR` (XGBoost regressor) — resolved via the optional registry.

### First-class optional wrappers (0.2.1+)

| Term | Extra | Description |
|------|-------|-------------|
| `XGBoostTerm()` | `cgem[ml]` | XGBoost regressor as an effect |
| `RandomForestTerm()` | sklearn | Random forest effect |
| `GAMTerm()` | `cgem[gam]` | pyGAM smooth terms |
| `StatsmodelsOLSTerm()` | `cgem[full]` | statsmodels OLS backend |
| `LogisticTerm()` | `cgem[full]` | Logistic sub-model for binary blocks |

**Instantiate explicitly:**

```python
from cgem import create_term

term = create_term("CatRegModel()")
```

**Register custom terms:**

```python
from cgem import register_term

class MyCustomTerm:
    ...

register_term("MyCustomTerm", MyCustomTerm)
# then: "model": "MyCustomTerm()"
```

---

## Fitting, Convergence, and Diagnostics

### `fit()` parameters

```python
model.fit(
    n_epochs=50,          # maximum training epochs
    verbose=False,        # per-epoch logging
    patience=5,           # epochs without improvement before stop
    min_delta=1e-4,       # minimum RMSE improvement to count as progress
    early_stopping=True,  # stop when patience exhausted
)
```

### Diagnostic methods

| Method | Returns |
|--------|---------|
| `convergence_report()` | DataFrame of epoch metrics (RMSE, R², per-term deltas) |
| `summary()` | Human-readable string with formula, terms, final metrics |
| `effect_frame(df)` | DataFrame of per-row effect values for a given dataset |
| `plot_convergence()` | Matplotlib figure (`cgem[viz]` required) |
| `calc_r2(y, yhat)`, `calc_rmse(y, yhat)` | Scalar metrics |

**Example — check whether training stabilized:**

```python
report = model.convergence_report()
if model._stopped_early:
    print("Stopped early — converged or plateaued.")
print(report[["epoch", "rmse", "r2"]].tail(10))
```

---

## Inference: Marginal Effects

CGEM 0.2.1 provides numerical marginal effect utilities for interpreting how predictions change with inputs **through the structural equation**:

```python
# Per-row numerical ∂ŷ/∂x (finite differences through the fitted model)
me = model.marginal_effects(test_df, features=["REG_A", "REG_B"])

# Bootstrap confidence intervals
me_ci = model.marginal_effects_ci(test_df, features=["REG_A"], n_bootstrap=200)

# Dataset-level averages
ame = model.average_marginal_effects(test_df)
```

These are especially useful when effects interact multiplicatively — a raw OLS coefficient on a single feature would not capture the composed structure.

---

## Binary Classification (`CGEMClassifier`)

For binary targets, use the classification wrapper. It delegates to the same collaborative fit loop and adds probability calibration:

```python
from cgem import CGEMClassifier

clf = CGEMClassifier()
clf.load_df(train_df)
clf.define_form("CONVERTED = BASE_EFF + TREATMENT_EFF * ENGAGEMENT_EFF")
clf.define_terms({...})
clf.fit(n_epochs=40, early_stopping=True)

proba = clf.predict_proba(test_df)
labels = clf.predict(test_df)
print(clf.classification_report(test_df, test_df["CONVERTED"]))
```

Binary `{0, 1}` (or two-class) targets only. The core CGEM regression algorithm is unchanged; the wrapper maps continuous structural predictions to calibrated probabilities.

---

## Custom and Optional Terms

### Using XGBoost inside a formula block

```bash
pip install "cgem[ml]"
```

```python
tparams = {
    "ML_BLOCK_EFF": {
        "model": "XGBoostTerm(n_estimators=100, max_depth=4)",
        "xvars": ["FEAT_1", "FEAT_2", "FEAT_3"],
        "ival": 1.0,
        "lr": 0.05,
    },
    "SEGMENT_EFF": {
        "model": "CatRegModel()",
        "xvars": ["SEGMENT"],
        "ival": 1.0,
        "lr": 0.1,
    },
}
model.define_form("SALES = SEGMENT_EFF * ML_BLOCK_EFF")
```

CGEM's value here is **structural composition**: the boosting model learns a block that is then composed with other effects per your formula, not a black-box replacement for structure you already know.

---

## Evaluation Suite

The repository includes a **10-scenario synthetic benchmark battery** under `evals/`. Each scenario has:

- A documented causal data-generating process (DGP)
- Fixed train/test CSV splits (`8000` / `2000` by default)
- Metadata with suggested CGEM formulas and ground-truth parameters

### Scenario spectrum

| ID | Structure | What it stress-tests |
|----|-----------|----------------------|
| s01 | Additive linear | Sum of OLS / scalar terms |
| s02 | Multiplicative | Canonical segment × driver proof |
| s03 | Ratio | Division in master formula |
| s04 | Log-linear | `log()` / `exp()` transforms |
| s05 | Nested sum × product | Parentheses, composite blocks |
| s06 | Dual categorical × continuous | Multiple `CatRegModel` terms |
| s07 | Treatment × engagement | Experimental / mediation shapes |
| s08 | Quadratic growth | Misspecification stress (linear vs poly) |
| s09 | Supply chain | Triple-factor product chain |
| s10 | Marketing attribution | Compound `(1 + f(x))` × categorical |

### Run benchmarks

```bash
# Full battery → writes evals/reports/<report-id>.md and .json
python evals/run_benchmark.py --report-id my_run

# Regenerate synthetic CSVs (optional; data is already committed)
python evals/generate_all.py --seed 42
```

### Baselines and regression gate

Reference holdout R² scores live in `evals/reports/baselines.json`. CI enforces that new code must **not drop holdout R² by more than 0.05** on any scenario (improvements are welcome).

**Current reference (v0.2.0 baseline, noisy DGPs):**

| Scenario | Test R² |
|----------|--------:|
| s01_linear_additive | 0.60 |
| s02_multiplicative_segment | 0.79 |
| s03_ratio_efficiency | 0.57 |
| s04_log_elasticity | 0.73 |
| s05_nested_sum_product | 0.69 |
| s06_dual_categorical | 0.79 |
| s07_treatment_engagement | 0.64 |
| s08_quadratic_growth | 0.87 |
| s09_supply_chain | 0.82 |
| s10_marketing_attribution | 0.57 |
| **Mean** | **~0.71** |

See [`evals/README.md`](evals/README.md) for full DGP equations and domain narratives.

---

## Development and Testing

```bash
git clone https://github.com/jrolf/cgem.git
cd cgem
pip install -e ".[dev]"

# Unit tests (fast)
pytest tests/ -m "not integration" -v

# Full benchmark + regression gate (slower)
python evals/run_benchmark.py --report-id local
pytest tests/test_eval_regression.py -m integration -v
```

**Branches:** `main` is the release branch; `develop` is the integration branch for ongoing work.

---

## CI, Releases, and PyPI

| Trigger | Workflow | Result |
|---------|----------|--------|
| Push / PR to `main` | [CI](.github/workflows/ci.yml) | pytest on Python 3.9–3.11; benchmark regression on 3.11 |
| Push a version tag (`v*`) | [Publish](.github/workflows/publish-to-pypi.yml) | Build sdist/wheel → upload to PyPI |

**Releasing a new version:**

1. Bump version in `pyproject.toml` and `cgem/__version__.py`
2. Update `CHANGELOG.md`
3. Merge to `main`
4. `git tag v0.2.x && git push origin v0.2.x`

Pushing to `main` alone runs CI but **does not** publish to PyPI — the tag push does.

---

## Repository Layout

```
cgem/
  core/           # CGEM class, formula engine, metrics, inference, plotting
  terms/          # Effect term base classes, registry, optional ML terms
  classification.py
  io.py
  __init__.py     # Public API exports
evals/
  scenarios/      # DGP generators (s01 … s10)
  data/           # Versioned train/test CSVs + metadata
  run_benchmark.py
  reports/        # Baseline JSON/Markdown reports
docs/
  API.md          # Method reference
  FORMULAS.md     # Formula syntax deep dive
  MIGRATION.md    # 0.1.x → 0.2.x guide
  IMPROVEMENT_PLAN.md
tests/            # pytest suite
examples/         # Jupyter validation notebooks
```

---

## Migration from 0.1.x

If you have notebooks from CGEM 0.1.x:

| 0.1.x pattern | 0.2.x pattern |
|---------------|---------------|
| Global `tparams` required in module scope | Local dict passed to `define_terms()`; stored as `model.tparams` |
| `from cgem import *` | `from cgem import CGEM, CatRegModel, OLS, ...` |
| `model.fit(25)` only | `model.fit(n_epochs=40, early_stopping=True, patience=5)` |
| No convergence API | `convergence_report()`, `summary()`, `effect_frame()` |

Full details: [`docs/MIGRATION.md`](docs/MIGRATION.md).

---

## Known Limitations

- **Formula invertibility** — SymPy must solve for each effect symbol; some exotic rational forms may fail or be unstable.
- **Not a full causal identification framework** — CGEM enforces *structural coherence* you specify; it does not discover causal graphs or guarantee causal identification.
- **Collaborative training cost** — Multiple epochs × multiple terms × sub-model fits; large data + heavy ML terms can be slow.
- **Classification** — `CGEMClassifier` supports binary targets only.
- **Function whitelist** — Only `log()` and `exp()` are allowed as formula functions (mapped to NumPy).

---

## Further Documentation

| Resource | Description |
|----------|-------------|
| [`docs/API.md`](docs/API.md) | Complete method and export reference |
| [`docs/FORMULAS.md`](docs/FORMULAS.md) | Formula syntax, DirectVar patterns, limitations |
| [`docs/MIGRATION.md`](docs/MIGRATION.md) | Upgrade guide from 0.1.x |
| [`evals/README.md`](evals/README.md) | Evaluation battery catalog and DGP details |
| [`CHANGELOG.md`](CHANGELOG.md) | Version history |
| [`examples/`](examples/) | Jupyter validation notebooks |

---

## License and Contact

**License:** [MIT](LICENSE)

**Author:** James A. Rolfsen

- Email: [james.rolfsen@think.dev](mailto:james.rolfsen@think.dev)
- LinkedIn: [linkedin.com/in/jamesrolfsen](https://www.linkedin.com/in/jamesrolfsen/)
- GitHub: [github.com/jrolf/cgem](https://github.com/jrolf/cgem)

Questions, bug reports, and feature ideas are welcome via GitHub Issues. If CGEM helps your work, citations and example notebooks are appreciated — the library was built for practitioners who need **structure and interpretability without giving up modern ML**.

Happy modeling.
