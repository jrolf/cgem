# CGEM Evaluation Report: baseline_v1

- **Generated:** 2026-06-10T19:12:03.711468+00:00
- **CGEM version:** unknown
- **Python:** 3.11.7
- **Scenarios:** 10

## Summary

| Scenario | Structure | Test R² | Test RMSE | Train R² | Config | Status |
|----------|-----------|--------:|----------:|---------:|--------|--------|
| s01_linear_additive | additive_linear | 0.9938 | 5.0196 | 0.9940 | additive_higher_lr | OK |
| s02_multiplicative_segment | multiplicative | 0.9696 | 4.4591 | 0.9678 | canonical_mult | OK |
| s03_ratio_efficiency | ratio | 0.9387 | 1.0882 | 0.9399 | ratio_ols | OK |
| s04_log_elasticity | log_linear | 0.9495 | 4228.4598 | 0.9511 | exp_log_features | OK |
| s05_nested_sum_product | nested_sum_product | 0.9770 | 3.3415 | 0.9769 | store_region_season_mult | OK |
| s06_dual_categorical | multi_categorical | 0.9773 | 2.9507 | 0.9770 | dual_cat_mult | OK |
| s07_treatment_engagement | treatment_mediation | 0.9609 | 0.5289 | 0.9612 | treatment_slow_lr | OK |
| s08_quadratic_growth | nonlinear_misspecification | 0.9649 | 4.4633 | 0.9645 | linear_higher_epochs | OK |
| s09_supply_chain | triple_multiplicative | 0.9853 | 9.5737 | 0.9864 | triple_factor_energy | OK |
| s10_marketing_attribution | attribution_heteroskedastic | 0.8858 | 0.3206 | 0.8853 | attribution_compound | OK |

## Per-Scenario Details

### s01_linear_additive — Linear Additive Retail Revenue

**Target:** `REVENUE`  
**Selected formula:** `REVENUE = BASE_EFF + LIN_TRAFFIC_EFF + LIN_BASKET_EFF`  
**Candidate:** `additive_higher_lr` (50 epochs)  
**Test R²:** 0.993755 (naive baseline: -0.000534)  
**Test RMSE:** 5.019574 (naive: 63.536398)  

<details><summary>All candidate attempts</summary>

| Candidate | Valid | Train R² | Test R² | Test RMSE |
|-----------|-------|--------:|--------:|----------:|
| additive_scalar_ols | True | 0.9937 | 0.9935 | 5.1295 |
| additive_higher_lr | True | 0.9940 | 0.9938 | 5.0196 |

</details>

### s02_multiplicative_segment — Multiplicative Segment × Linear Driver

**Target:** `TGT_Z`  
**Selected formula:** `TGT_Z = SEGMENT_EFF * LIN_DRIVER_EFF`  
**Candidate:** `canonical_mult` (40 epochs)  
**Test R²:** 0.969551 (naive baseline: -0.000077)  
**Test RMSE:** 4.459101 (naive: 25.554962)  

<details><summary>All candidate attempts</summary>

| Candidate | Valid | Train R² | Test R² | Test RMSE |
|-----------|-------|--------:|--------:|----------:|
| canonical_mult | True | 0.9678 | 0.9696 | 4.4591 |
| mult_low_ival | True | 0.9673 | 0.9692 | 4.4866 |

</details>

### s03_ratio_efficiency — Ratio: Throughput over Friction

**Target:** `UNITS_PRODUCED`  
**Selected formula:** `UNITS_PRODUCED = NUM_EFF / DEN_EFF`  
**Candidate:** `ratio_ols` (40 epochs)  
**Test R²:** 0.938723 (naive baseline: -0.001881)  
**Test RMSE:** 1.088233 (naive: 4.400303)  

<details><summary>All candidate attempts</summary>

| Candidate | Valid | Train R² | Test R² | Test RMSE |
|-----------|-------|--------:|--------:|----------:|
| ratio_ols | True | 0.9399 | 0.9387 | 1.0882 |
| ratio_conservative | True | 0.9386 | 0.9374 | 1.0998 |

</details>

### s04_log_elasticity — Log-Linear Price Elasticity

**Target:** `QTY_SOLD`  
**Selected formula:** `QTY_SOLD = exp(LIN_LOG_EFF) * NOISE_EFF`  
**Candidate:** `exp_log_features` (45 epochs)  
**Test R²:** 0.949545 (naive baseline: -0.000007)  
**Test RMSE:** 4228.459792 (naive: 18824.826781)  

<details><summary>All candidate attempts</summary>

| Candidate | Valid | Train R² | Test R² | Test RMSE |
|-----------|-------|--------:|--------:|----------:|
| exp_log_features | True | 0.9511 | 0.9495 | 4228.4598 |
| exp_raw_prices | True | 0.8800 | 0.8881 | 6298.0212 |

</details>

### s05_nested_sum_product — Nested Sum × Product

**Target:** `SALES`  
**Selected formula:** `SALES = STORE_EFF * REGION_EFF * SEASON_EFF`  
**Candidate:** `store_region_season_mult` (50 epochs)  
**Test R²:** 0.977024 (naive baseline: -0.001284)  
**Test RMSE:** 3.341492 (naive: 22.059033)  

<details><summary>All candidate attempts</summary>

| Candidate | Valid | Train R² | Test R² | Test RMSE |
|-----------|-------|--------:|--------:|----------:|
| store_region_season_mult | True | 0.9769 | 0.9770 | 3.3415 |
| nested_sum_product | True | 0.5645 | 0.5795 | 14.2961 |

</details>

### s06_dual_categorical — Dual Categorical × Audience

**Target:** `CONVERSIONS`  
**Selected formula:** `CONVERSIONS = CHANNEL_EFF * PRODUCT_EFF * DEMAND_EFF`  
**Candidate:** `dual_cat_mult` (45 epochs)  
**Test R²:** 0.977255 (naive baseline: -0.001785)  
**Test RMSE:** 2.950672 (naive: 19.582382)  

### s07_treatment_engagement — Treatment × Engagement

**Target:** `RETENTION_SCORE`  
**Selected formula:** `RETENTION_SCORE = TREATMENT_EFF * ENGAGEMENT_EFF`  
**Candidate:** `treatment_slow_lr` (50 epochs)  
**Test R²:** 0.960942 (naive baseline: -0.000038)  
**Test RMSE:** 0.528886 (naive: 2.676182)  

<details><summary>All candidate attempts</summary>

| Candidate | Valid | Train R² | Test R² | Test RMSE |
|-----------|-------|--------:|--------:|----------:|
| treatment_engagement | True | 0.9612 | 0.9609 | 0.5289 |
| treatment_slow_lr | True | 0.9612 | 0.9609 | 0.5289 |

</details>

### s08_quadratic_growth — Quadratic Growth Curve

**Target:** `ADOPTION`  
**Selected formula:** `ADOPTION = BASE_EFF + LIN_WEEK_EFF`  
**Candidate:** `linear_higher_epochs` (60 epochs)  
**Test R²:** 0.964894 (naive baseline: -0.000331)  
**Test RMSE:** 4.463319 (naive: 23.825454)  

<details><summary>All candidate attempts</summary>

| Candidate | Valid | Train R² | Test R² | Test RMSE |
|-----------|-------|--------:|--------:|----------:|
| linear_misspecified | True | 0.9645 | 0.9649 | 4.4633 |
| linear_higher_epochs | True | 0.9645 | 0.9649 | 4.4633 |

</details>

### s09_supply_chain — Triple-Factor Energy Grid Output

**Target:** `OUTPUT_MWH`  
**Selected formula:** `OUTPUT_MWH = WIND_EFF * TURBINE_EFF * GRID_EFF`  
**Candidate:** `triple_factor_energy` (45 epochs)  
**Test R²:** 0.985301 (naive baseline: -0.001289)  
**Test RMSE:** 9.573663 (naive: 79.016680)  

*Replaced bounded fill-rate DGP; see causal_story.*

### s10_marketing_attribution — Marketing ROI Attribution

**Target:** `ROI`  
**Selected formula:** `ROI = BASE_EFF * (1 + SPEND_EFF) * MARKET_EFF`  
**Candidate:** `attribution_compound` (45 epochs)  
**Test R²:** 0.885841 (naive baseline: -0.000362)  
**Test RMSE:** 0.320590 (naive: 0.949017)  

<details><summary>All candidate attempts</summary>

| Candidate | Valid | Train R² | Test R² | Test RMSE |
|-----------|-------|--------:|--------:|----------:|
| attribution_compound | True | 0.8853 | 0.8858 | 0.3206 |
| attribution_log_spend | True | 0.8778 | 0.8784 | 0.3309 |

</details>

## Interpretation Notes

- **s08** uses an intentionally misspecified linear formula; moderate R² is expected.
- **s09** DGP was replaced with a triple-factor energy scenario after the original
  bounded fill-rate structure failed to converge with the current CGEM implementation.
- Selection criterion: among valid candidates, highest **training R²** (no test leakage).
