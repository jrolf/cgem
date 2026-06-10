# CGEM API Reference (0.2.0)

## Quick start

```python
from cgem import CGEM

model = CGEM()
model.load_df(train_df)
model.define_form("TGT_Z = SEGMENT_EFF * LIN_DRIVER_EFF")
model.define_terms({
    "SEGMENT_EFF": {"model": "CatRegModel()", "xvars": ["CAT_SEGMENT"], "ival": 1, "lr": 0.1},
    "LIN_DRIVER_EFF": {"model": "OLS()", "xvars": ["REG_A", "REG_B"], "ival": 10, "lr": 0.1},
})
model.fit(n_epochs=40, patience=5, early_stopping=True)
preds = model.predict(test_df)
print(model.summary())
```

## `CGEM` methods

| Method | Description |
|--------|-------------|
| `load_df(df)` | Load training data |
| `define_form(formula)` | Set structural equation |
| `define_terms(tparams)` | Map effect names → sub-models |
| `fit(n_epochs, patience, min_delta, early_stopping)` | Iterative collaborative learning |
| `predict(df)` | Holdout predictions |
| `convergence_report()` | Epoch RMSE/R² history |
| `summary()` | Human-readable fit summary |
| `effect_frame(df)` | Per-row learned effects |
| `calc_r2`, `calc_rmse` | Metrics |
| `plot_convergence()` | Epoch RMSE/R² plot (matplotlib) |
| `marginal_effects(df)` | Numerical ∂ŷ/∂x |
| `marginal_effects_ci(df)` | Bootstrap CIs for marginal effects |
| `average_marginal_effects(df)` | Mean marginal effects |

## `CGEMClassifier` (binary)

Same API as `CGEM` plus `predict_proba()`, `classification_report()`.

## Optional terms

`XGBoostTerm`, `GAMTerm`, `RandomForestTerm`, `StatsmodelsOLSTerm`, `LogisticTerm` — install extras `cgem[ml]`, `cgem[gam]`, `cgem[full]`.

## Term models

Register builtins: `ScalarTerm`, `DirectVar`, `CatRegModel`, `CatEffectTerm`, `LinearTerm`, `PolynomialTerm`, `OLS`, `PolyFit`, …

```python
from cgem import register_term, create_term
```

## Evaluation

```bash
python evals/run_benchmark.py --report-id my_run
pytest tests/test_eval_regression.py -m integration
```
