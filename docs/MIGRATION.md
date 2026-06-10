# Migration Guide: 0.1.x → 0.2.0

## Global `tparams` removed

**Before (0.1.x):**

```python
tparams = {...}  # had to exist in global scope
model.define_terms(tparams)
```

**After (0.2.0):**

```python
tparams = {...}  # local dict is fine
model.define_terms(tparams)
# CGEM stores on self.tparams — no module-level variable needed
```

## Imports

```python
from cgem import CGEM, CatRegModel, ScalarTerm, OLS, create_term
```

`from cgem.models import CGEM` still works via re-export.

## New features

- `model.fit(..., early_stopping=True, patience=5)`
- `model.convergence_report()`
- `model.summary()`
- `model.effect_frame(df)`

## Evaluation baselines

Re-run benchmarks after upgrading:

```bash
python evals/run_benchmark.py --report-id baseline_v0.2.0
```

Regression tolerance: holdout R² must not drop **>0.05** vs `evals/reports/baselines.json`.
