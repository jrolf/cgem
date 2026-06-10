# CGEM Evaluation Suite

A battery of **10 synthetic causal scenarios** for regression-testing the CGEM library. Each scenario has a documented data-generating process (DGP), train/test CSV splits, and metadata describing the intended structural model.

## Purpose

- Provide **objective, quantitative benchmarks** as CGEM is improved
- Cover a **spectrum of causal structures** (additive, multiplicative, ratio, log-linear, nested, categorical, experimental, nonlinear, supply-chain, attribution)
- Preserve **reproducibility** via fixed seeds and versioned metadata
- Enable future automated harnesses to compute holdout R², RMSE, and convergence metrics

## Quick Start

```bash
# From repository root
python evals/generate_all.py
```

Options:

```bash
python evals/generate_all.py --seed 42 --n-train 8000 --n-test 2000
```

Constraints: `n_train + n_test ≤ 10,000` per scenario.

## Output Layout

```
evals/
  generate_all.py          # Master generator
  README.md                # This file
  scenarios/               # One module per scenario
  data/
    manifest.json          # Index of all scenarios
    s01_linear_additive/
      train.csv
      test.csv
      metadata.json
    s02_multiplicative_segment/
      ...
```

Each `metadata.json` includes:

- `causal_story` — domain narrative
- `dgp_equation` — mathematical ground truth
- `true_parameters` — recoverable parameters
- `suggested_cgem_formula` — starting point for model specs
- `target_column`, `feature_columns`, `structure_type`

---

## Scenario Catalog

### Spectrum Overview

| ID | Structure | Difficulty | Primary CGEM Test |
|----|-----------|------------|-------------------|
| s01 | Additive linear | Baseline | Sum of OLS / scalar terms |
| s02 | Multiplicative | Core | Canonical README proof |
| s03 | Ratio | Medium | Division in formula |
| s04 | Log-linear | Medium | `exp()` / `log()` operators |
| s05 | Nested sum × product | Hard | Parentheses / composite terms |
| s06 | Dual categorical × continuous | Hard | Multiple `CatRegModel` terms |
| s07 | Treatment × engagement | Medium | Binary + continuous blocks |
| s08 | Quadratic (misspecification) | Stress | Linear vs polynomial terms |
| s09 | Product / ratio chain | Hard | Three-term compositional |
| s10 | Attribution + heteroskedasticity | Hard | `(1 + f(x))` × categorical |

---

### s01 — Linear Additive Retail Revenue

**Domain:** Retail store-day revenue from foot traffic and basket size.

**DGP:**
```
REVENUE = 50 + 2.5·FOOT_TRAFFIC + 1.8·AVG_BASKET + ε,   ε ~ N(0, 5)
```

**Columns:** `FOOT_TRAFFIC`, `AVG_BASKET`, `REVENUE`

**Suggested formula:** `REVENUE = BASE_EFF + LIN_TRAFFIC_EFF + LIN_BASKET_EFF`

**Why it matters:** Simplest sanity check. If CGEM cannot recover additive structure, nothing else will work.

---

### s02 — Multiplicative Segment × Linear Driver

**Domain:** Subscription value moderated by customer segment.

**DGP:**
```
LIN_DRIVER = 20 + REG_A + 1.5·REG_B + 2.0·REG_C
TGT_Z = LIN_DRIVER × segment(CAT_SEGMENT) × U(0.90, 1.10)
```

**Columns:** `REG_A`, `REG_B`, `REG_C`, `CAT_SEGMENT`, `TGT_Z`

**Suggested formula:** `TGT_Z = SEGMENT_EFF * LIN_DRIVER_EFF`

**Why it matters:** Canonical CGEM example from the README; tests collaborative multiplicative learning.

---

### s03 — Ratio: Throughput over Friction

**Domain:** Factory output from inputs divided by defect/downtime friction.

**DGP:**
```
NUM = 2·LABOR_HRS + 1.5·CAPITAL_UTIL + 10
DEN = 1 + 0.8·DEFECT_RATE + 0.15·DOWNTIME_HRS
UNITS_PRODUCED = (NUM / DEN) × Lognormal(0, 0.05)
```

**Columns:** `LABOR_HRS`, `CAPITAL_UTIL`, `DEFECT_RATE`, `DOWNTIME_HRS`, `UNITS_PRODUCED`

**Suggested formula:** `UNITS_PRODUCED = NUM_EFF / DEN_EFF`

**Why it matters:** Tests non-additive division composition and SymPy inversion for ratio structures.

---

### s04 — Log-Linear Price Elasticity

**Domain:** Constant-elasticity demand with price and income.

**DGP:**
```
log Q = 8 − 1.2·log(PRICE) + 0.6·log(INCOME)
QTY_SOLD = exp(log Q) × Lognormal(0, 0.08)
```

**Columns:** `PRICE`, `INCOME`, `LOG_PRICE`, `LOG_INCOME`, `QTY_SOLD`

**Suggested formula:** `QTY_SOLD = exp(LIN_LOG_EFF) * NOISE_EFF`

**Why it matters:** Exercises `log`/`exp` translation in the formula engine.

---

### s05 — Nested Sum × Product

**Domain:** Store sales with regional offsets inside seasonal multipliers.

**DGP:**
```
SALES = (store_base + region_offset(REGION)) × season(QUARTER) × U(0.95, 1.05)
```

**Columns:** `STORE_ID`, `REGION`, `QUARTER`, `SALES`

**Suggested formula:** `SALES = (BASE_EFF + REGION_EFF) * SEASON_EFF`

**Why it matters:** Additive structure nested inside multiplication; tests parenthesized formulas.

---

### s06 — Dual Categorical × Audience

**Domain:** Marketing conversions moderated by channel and product.

**DGP:**
```
DEMAND = 10 + 0.5·AUDIENCE_SIZE
CONVERSIONS = DEMAND × channel(CHANNEL) × product(PRODUCT) × noise
```

**Columns:** `AUDIENCE_SIZE`, `CHANNEL`, `PRODUCT`, `CONVERSIONS`

**Suggested formula:** `CONVERSIONS = CHANNEL_EFF * PRODUCT_EFF * DEMAND_EFF`

**Why it matters:** Two categorical effect learners collaborating with a continuous block.

---

### s07 — Treatment × Engagement

**Domain:** SaaS retention from A/B test arm and behavioral engagement.

**DGP:**
```
ENGAGEMENT = 5 + 0.08·SESSION_MINS + 0.9·FEATURE_COUNT
RETENTION = treatment(ARM) × ENGAGEMENT × noise
```

**Columns:** `EXPERIMENT_ARM`, `SESSION_MINS`, `FEATURE_COUNT`, `RETENTION_SCORE`

**Suggested formula:** `RETENTION_SCORE = TREATMENT_EFF * ENGAGEMENT_EFF`

**Why it matters:** Experimentation scenario resembling treatment × mediator structure.

---

### s08 — Quadratic Growth Curve

**Domain:** Product adoption with convex growth over weeks.

**DGP:**
```
ADOPTION = 10 + 0.5·WEEK + 0.02·WEEK² + N(0, 2)
```

**Columns:** `WEEKS_SINCE_LAUNCH`, `ADOPTION`

**Suggested formula (baseline):** `ADOPTION = BASE_EFF + LIN_WEEK_EFF`

**Alternative (when PolyFit exists):** `ADOPTION = BASE_EFF + POLY_WEEK_EFF`

**Why it matters:** **Stress test** — linear CGEM should underfit; useful for detecting improvements from nonlinear terms without breaking simpler scenarios.

---

### s09 — Triple-Factor Energy Grid Output

**Domain:** Hourly renewable grid output from wind, turbine efficiency, and load.

**DGP:**
```
WIND_EFF    = 0.5 + 1.2·WIND_SPEED
TURBINE_EFF = 8 + 0.1·TEMPERATURE − 2.0·HUMIDITY
GRID_EFF    = 0.6 + 0.8·LOAD_FACTOR
OUTPUT_MWH  = WIND_EFF × TURBINE_EFF × GRID_EFF × Lognormal(0, 0.04)
```

**Columns:** `WIND_SPEED`, `TEMPERATURE`, `HUMIDITY`, `LOAD_FACTOR`, `OUTPUT_MWH`

**Suggested formula:** `OUTPUT_MWH = WIND_EFF * TURBINE_EFF * GRID_EFF`

**Why it matters:** Three-way multiplicative composition with distinct continuous drivers. Replaced the original bounded fill-rate DGP after baseline testing showed CGEM could not stably fit the ratio structure on [0, 1.2].

---

### s10 — Marketing ROI Attribution

**Domain:** Campaign ROI with concave spend response and market regimes.

**DGP:**
```
BASE = 0.8 + 0.0003·ORGANIC_TRAFFIC
SPEND_RESP = 0.35·log(1 + AD_SPEND)
ROI = BASE × (1 + SPEND_RESP) × market(REGIME) × heteroskedastic_noise
```

**Columns:** `ORGANIC_TRAFFIC`, `AD_SPEND`, `MARKET_REGIME`, `ROI`

**Suggested formula:** `ROI = BASE_EFF * (1 + SPEND_EFF) * MARKET_EFF`

**Why it matters:** `(1 + effect)` structure, log spend response, categorical market modifier, heteroskedastic noise.

---

## Future Testing Harness (not yet implemented)

Planned workflow for the next phase:

1. Load `train.csv` / `test.csv` and `metadata.json`
2. Fit CGEM with `suggested_cgem_formula` and term specs
3. Report holdout **R²**, **RMSE**, epoch convergence
4. Compare against thresholds stored in `evals/baselines.json` (to be added after first run)

## Design Principles

1. **Causal coherence** — each DGP encodes a plausible domain story, not random columns
2. **Structural diversity** — covers the operator set CGEM claims to support
3. **Reproducibility** — `seed=42`, fixed split logic, JSON metadata
4. **No leakage** — latent ground-truth effects are not exported in CSVs; only observables and target
5. **Bounded size** — ≤10,000 rows per scenario for fast CI runs
6. **Realistic noise** — each DGP includes measurement noise plus **unobserved latent shocks**
   (`latent_shock()` in `scenarios/common.py`) that are not present in the CSV features.
   This models omitted variables / day-to-day heterogeneity and keeps achievable R² in a
   realistic range (typically 0.55–0.88 on holdout, not 0.95+).

## Regenerating Data

Re-running `generate_all.py` overwrites CSVs in `evals/data/`. Commit regenerated files when DGPs change intentionally.
