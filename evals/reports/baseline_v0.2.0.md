# CGEM Evaluation Report: baseline_v0.2.0

- **Generated:** 2026-06-10T20:25:00.226780+00:00
- **CGEM version:** 0.2.0
- **Python:** 3.11.7
- **Scenarios:** 10

## Summary

| Scenario | Structure | Test R² | Test RMSE | Train R² | Config | Status |
|----------|-----------|--------:|----------:|---------:|--------|--------|
| s01_linear_additive | additive_linear | 0.6007 | 51.7540 | 0.6101 | additive_higher_lr | OK |
| s02_multiplicative_segment | multiplicative | 0.7932 | 12.7814 | 0.7896 | canonical_mult | OK |
| s03_ratio_efficiency | ratio | 0.5709 | 3.7565 | 0.5817 | ratio_ols | OK |
| s04_log_elasticity | log_linear | 0.7280 | 11368.9094 | 0.7300 | exp_log_features | OK |
| s05_nested_sum_product | nested_sum_product | 0.6938 | 14.4212 | 0.7095 | store_region_season_mult | OK |
| s06_dual_categorical | multi_categorical | 0.7923 | 9.7696 | 0.7942 | dual_cat_mult | OK |
| s07_treatment_engagement | treatment_mediation | 0.6439 | 1.9185 | 0.6488 | treatment_engagement | OK |
| s08_quadratic_growth | nonlinear_misspecification | 0.8730 | 8.8804 | 0.8731 | linear_higher_epochs | OK |
| s09_supply_chain | triple_multiplicative | 0.8197 | 36.0905 | 0.8264 | triple_factor_energy | OK |
| s10_marketing_attribution | attribution_heteroskedastic | 0.5661 | 0.7713 | 0.5708 | attribution_compound | OK |

## Per-Scenario Details

### s01_linear_additive — Linear Additive Retail Revenue

**Target:** `REVENUE`  
**Selected formula:** `REVENUE = BASE_EFF + LIN_TRAFFIC_EFF + LIN_BASKET_EFF`  
**Candidate:** `additive_higher_lr` (50 epochs)  
**Test R²:** 0.600650 (naive baseline: -0.000005)  
**Test RMSE:** 51.754008 (naive: 81.897095)  

<details><summary>All candidate attempts</summary>

| Candidate | Valid | Train R² | Test R² | Test RMSE |
|-----------|-------|--------:|--------:|----------:|
| additive_scalar_ols | True | 0.6042 | 0.5948 | 52.1346 |
| additive_higher_lr | True | 0.6101 | 0.6007 | 51.7540 |

</details>

### s02_multiplicative_segment — Multiplicative Segment × Linear Driver

**Target:** `TGT_Z`  
**Selected formula:** `TGT_Z = SEGMENT_EFF * LIN_DRIVER_EFF`  
**Candidate:** `canonical_mult` (40 epochs)  
**Test R²:** 0.793206 (naive baseline: -0.000410)  
**Test RMSE:** 12.781395 (naive: 28.112452)  

<details><summary>All candidate attempts</summary>

| Candidate | Valid | Train R² | Test R² | Test RMSE |
|-----------|-------|--------:|--------:|----------:|
| canonical_mult | True | 0.7896 | 0.7932 | 12.7814 |
| mult_low_ival | True | 0.7848 | 0.7892 | 12.9036 |

</details>

### s03_ratio_efficiency — Ratio: Throughput over Friction

**Target:** `UNITS_PRODUCED`  
**Selected formula:** `UNITS_PRODUCED = NUM_EFF / DEN_EFF`  
**Candidate:** `ratio_ols` (40 epochs)  
**Test R²:** 0.570891 (naive baseline: -0.000835)  
**Test RMSE:** 3.756537 (naive: 5.737002)  

<details><summary>All candidate attempts</summary>

| Candidate | Valid | Train R² | Test R² | Test RMSE |
|-----------|-------|--------:|--------:|----------:|
| ratio_ols | True | 0.5817 | 0.5709 | 3.7565 |
| ratio_conservative | True | 0.5711 | 0.5604 | 3.8022 |

</details>

### s04_log_elasticity — Log-Linear Price Elasticity

**Target:** `QTY_SOLD`  
**Selected formula:** `QTY_SOLD = exp(LIN_LOG_EFF) * NOISE_EFF`  
**Candidate:** `exp_log_features` (45 epochs)  
**Test R²:** 0.727994 (naive baseline: -0.000244)  
**Test RMSE:** 11368.909396 (naive: 21801.310994)  

<details><summary>All candidate attempts</summary>

| Candidate | Valid | Train R² | Test R² | Test RMSE |
|-----------|-------|--------:|--------:|----------:|
| exp_log_features | True | 0.7300 | 0.7280 | 11368.9094 |
| exp_raw_prices | True | 0.6723 | 0.6737 | 12452.8862 |

</details>

### s05_nested_sum_product — Nested Sum × Product

**Target:** `SALES`  
**Selected formula:** `SALES = STORE_EFF * REGION_EFF * SEASON_EFF`  
**Candidate:** `store_region_season_mult` (50 epochs)  
**Test R²:** 0.693769 (naive baseline: -0.001540)  
**Test RMSE:** 14.421211 (naive: 26.080202)  

<details><summary>All candidate attempts</summary>

| Candidate | Valid | Train R² | Test R² | Test RMSE |
|-----------|-------|--------:|--------:|----------:|
| store_region_season_mult | True | 0.7095 | 0.6938 | 14.4212 |
| nested_sum_product | True | 0.4115 | 0.4131 | 19.9645 |

</details>

### s06_dual_categorical — Dual Categorical × Audience

**Target:** `CONVERSIONS`  
**Selected formula:** `CONVERSIONS = CHANNEL_EFF * PRODUCT_EFF * DEMAND_EFF`  
**Candidate:** `dual_cat_mult` (45 epochs)  
**Test R²:** 0.792318 (naive baseline: -0.000679)  
**Test RMSE:** 9.769612 (naive: 21.444946)  

### s07_treatment_engagement — Treatment × Engagement

**Target:** `RETENTION_SCORE`  
**Selected formula:** `RETENTION_SCORE = TREATMENT_EFF * ENGAGEMENT_EFF`  
**Candidate:** `treatment_engagement` (40 epochs)  
**Test R²:** 0.643927 (naive baseline: -0.000092)  
**Test RMSE:** 1.918508 (naive: 3.215245)  

<details><summary>All candidate attempts</summary>

| Candidate | Valid | Train R² | Test R² | Test RMSE |
|-----------|-------|--------:|--------:|----------:|
| treatment_engagement | True | 0.6488 | 0.6439 | 1.9185 |
| treatment_slow_lr | True | 0.6488 | 0.6439 | 1.9186 |

</details>

### s08_quadratic_growth — Quadratic Growth Curve

**Target:** `ADOPTION`  
**Selected formula:** `ADOPTION = BASE_EFF + LIN_WEEK_EFF`  
**Candidate:** `linear_higher_epochs` (60 epochs)  
**Test R²:** 0.873036 (naive baseline: -0.000674)  
**Test RMSE:** 8.880358 (naive: 24.930796)  

<details><summary>All candidate attempts</summary>

| Candidate | Valid | Train R² | Test R² | Test RMSE |
|-----------|-------|--------:|--------:|----------:|
| linear_misspecified | True | 0.8731 | 0.8730 | 8.8803 |
| linear_higher_epochs | True | 0.8731 | 0.8730 | 8.8804 |

</details>

### s09_supply_chain — Triple-Factor Energy Grid Output

**Target:** `OUTPUT_MWH`  
**Selected formula:** `OUTPUT_MWH = WIND_EFF * TURBINE_EFF * GRID_EFF`  
**Candidate:** `triple_factor_energy` (45 epochs)  
**Test R²:** 0.819682 (naive baseline: -0.001663)  
**Test RMSE:** 36.090547 (naive: 85.061847)  

*Replaced bounded fill-rate DGP; see causal_story.*

### s10_marketing_attribution — Marketing ROI Attribution

**Target:** `ROI`  
**Selected formula:** `ROI = BASE_EFF * (1 + SPEND_EFF) * MARKET_EFF`  
**Candidate:** `attribution_compound` (45 epochs)  
**Test R²:** 0.566063 (naive baseline: -0.000038)  
**Test RMSE:** 0.771274 (naive: 1.170857)  

<details><summary>All candidate attempts</summary>

| Candidate | Valid | Train R² | Test R² | Test RMSE |
|-----------|-------|--------:|--------:|----------:|
| attribution_compound | True | 0.5708 | 0.5661 | 0.7713 |
| attribution_log_spend | True | 0.5423 | 0.5372 | 0.7965 |

</details>

## Interpretation Notes

- Datasets include unobserved latent shocks; holdout R² above 0.95 indicates
  insufficient noise, not a modeling success.
- **s08** uses an intentionally misspecified linear formula; moderate R² is expected.
- **s09** DGP was replaced with a triple-factor energy scenario after the original
  bounded fill-rate structure failed to converge with the current CGEM implementation.
- Selection criterion: among valid candidates, highest **training R²** (no test leakage).
