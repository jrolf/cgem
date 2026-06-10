# CGEM Evaluation Report: baseline_v2

- **Generated:** 2026-06-10T19:21:02.217089+00:00
- **CGEM version:** unknown
- **Python:** 3.11.7
- **Scenarios:** 10

## Summary

| Scenario | Structure | Test R² | Test RMSE | Train R² | Config | Status |
|----------|-----------|--------:|----------:|---------:|--------|--------|
| s01_linear_additive | additive_linear | 0.6008 | 51.7430 | 0.6103 | additive_higher_lr | OK |
| s02_multiplicative_segment | multiplicative | 0.8030 | 12.4766 | 0.7987 | canonical_mult | OK |
| s03_ratio_efficiency | ratio | 0.5787 | 3.7223 | 0.5886 | ratio_ols | OK |
| s04_log_elasticity | log_linear | 0.7288 | 11351.9965 | 0.7309 | exp_log_features | OK |
| s05_nested_sum_product | nested_sum_product | 0.6952 | 14.3864 | 0.7145 | store_region_season_mult | OK |
| s06_dual_categorical | multi_categorical | 0.8395 | 8.5885 | 0.8419 | dual_cat_mult | OK |
| s07_treatment_engagement | treatment_mediation | 0.6524 | 1.8955 | 0.6600 | treatment_slow_lr | OK |
| s08_quadratic_growth | nonlinear_misspecification | 0.8730 | 8.8804 | 0.8731 | linear_higher_epochs | OK |
| s09_supply_chain | triple_multiplicative | 0.8639 | 31.3512 | 0.8679 | triple_factor_energy | OK |
| s10_marketing_attribution | attribution_heteroskedastic | 0.5963 | 0.7439 | 0.6002 | attribution_compound | OK |

## Per-Scenario Details

### s01_linear_additive — Linear Additive Retail Revenue

**Target:** `REVENUE`  
**Selected formula:** `REVENUE = BASE_EFF + LIN_TRAFFIC_EFF + LIN_BASKET_EFF`  
**Candidate:** `additive_higher_lr` (50 epochs)  
**Test R²:** 0.600820 (naive baseline: -0.000005)  
**Test RMSE:** 51.743031 (naive: 81.897095)  

<details><summary>All candidate attempts</summary>

| Candidate | Valid | Train R² | Test R² | Test RMSE |
|-----------|-------|--------:|--------:|----------:|
| additive_scalar_ols | True | 0.6101 | 0.6006 | 51.7551 |
| additive_higher_lr | True | 0.6103 | 0.6008 | 51.7430 |

</details>

### s02_multiplicative_segment — Multiplicative Segment × Linear Driver

**Target:** `TGT_Z`  
**Selected formula:** `TGT_Z = SEGMENT_EFF * LIN_DRIVER_EFF`  
**Candidate:** `canonical_mult` (40 epochs)  
**Test R²:** 0.802951 (naive baseline: -0.000410)  
**Test RMSE:** 12.476620 (naive: 28.112452)  

<details><summary>All candidate attempts</summary>

| Candidate | Valid | Train R² | Test R² | Test RMSE |
|-----------|-------|--------:|--------:|----------:|
| canonical_mult | True | 0.7987 | 0.8030 | 12.4766 |
| mult_low_ival | True | 0.7983 | 0.8026 | 12.4873 |

</details>

### s03_ratio_efficiency — Ratio: Throughput over Friction

**Target:** `UNITS_PRODUCED`  
**Selected formula:** `UNITS_PRODUCED = NUM_EFF / DEN_EFF`  
**Candidate:** `ratio_ols` (40 epochs)  
**Test R²:** 0.578684 (naive baseline: -0.000835)  
**Test RMSE:** 3.722269 (naive: 5.737002)  

<details><summary>All candidate attempts</summary>

| Candidate | Valid | Train R² | Test R² | Test RMSE |
|-----------|-------|--------:|--------:|----------:|
| ratio_ols | True | 0.5886 | 0.5787 | 3.7223 |
| ratio_conservative | True | 0.5864 | 0.5766 | 3.7316 |

</details>

### s04_log_elasticity — Log-Linear Price Elasticity

**Target:** `QTY_SOLD`  
**Selected formula:** `QTY_SOLD = exp(LIN_LOG_EFF) * NOISE_EFF`  
**Candidate:** `exp_log_features` (45 epochs)  
**Test R²:** 0.728803 (naive baseline: -0.000244)  
**Test RMSE:** 11351.996486 (naive: 21801.310994)  

<details><summary>All candidate attempts</summary>

| Candidate | Valid | Train R² | Test R² | Test RMSE |
|-----------|-------|--------:|--------:|----------:|
| exp_log_features | True | 0.7309 | 0.7288 | 11351.9965 |
| exp_raw_prices | True | 0.6743 | 0.6743 | 12440.3646 |

</details>

### s05_nested_sum_product — Nested Sum × Product

**Target:** `SALES`  
**Selected formula:** `SALES = STORE_EFF * REGION_EFF * SEASON_EFF`  
**Candidate:** `store_region_season_mult` (50 epochs)  
**Test R²:** 0.695244 (naive baseline: -0.001540)  
**Test RMSE:** 14.386420 (naive: 26.080202)  

<details><summary>All candidate attempts</summary>

| Candidate | Valid | Train R² | Test R² | Test RMSE |
|-----------|-------|--------:|--------:|----------:|
| store_region_season_mult | True | 0.7145 | 0.6952 | 14.3864 |
| nested_sum_product | True | 0.4117 | 0.4131 | 19.9648 |

</details>

### s06_dual_categorical — Dual Categorical × Audience

**Target:** `CONVERSIONS`  
**Selected formula:** `CONVERSIONS = CHANNEL_EFF * PRODUCT_EFF * DEMAND_EFF`  
**Candidate:** `dual_cat_mult` (45 epochs)  
**Test R²:** 0.839498 (naive baseline: -0.000679)  
**Test RMSE:** 8.588519 (naive: 21.444946)  

### s07_treatment_engagement — Treatment × Engagement

**Target:** `RETENTION_SCORE`  
**Selected formula:** `RETENTION_SCORE = TREATMENT_EFF * ENGAGEMENT_EFF`  
**Candidate:** `treatment_slow_lr` (50 epochs)  
**Test R²:** 0.652417 (naive baseline: -0.000092)  
**Test RMSE:** 1.895500 (naive: 3.215245)  

<details><summary>All candidate attempts</summary>

| Candidate | Valid | Train R² | Test R² | Test RMSE |
|-----------|-------|--------:|--------:|----------:|
| treatment_engagement | True | 0.6599 | 0.6524 | 1.8955 |
| treatment_slow_lr | True | 0.6600 | 0.6524 | 1.8955 |

</details>

### s08_quadratic_growth — Quadratic Growth Curve

**Target:** `ADOPTION`  
**Selected formula:** `ADOPTION = BASE_EFF + LIN_WEEK_EFF`  
**Candidate:** `linear_higher_epochs` (60 epochs)  
**Test R²:** 0.873035 (naive baseline: -0.000674)  
**Test RMSE:** 8.880379 (naive: 24.930796)  

<details><summary>All candidate attempts</summary>

| Candidate | Valid | Train R² | Test R² | Test RMSE |
|-----------|-------|--------:|--------:|----------:|
| linear_misspecified | True | 0.8731 | 0.8730 | 8.8804 |
| linear_higher_epochs | True | 0.8731 | 0.8730 | 8.8804 |

</details>

### s09_supply_chain — Triple-Factor Energy Grid Output

**Target:** `OUTPUT_MWH`  
**Selected formula:** `OUTPUT_MWH = WIND_EFF * TURBINE_EFF * GRID_EFF`  
**Candidate:** `triple_factor_energy` (45 epochs)  
**Test R²:** 0.863931 (naive baseline: -0.001663)  
**Test RMSE:** 31.351191 (naive: 85.061847)  

*Replaced bounded fill-rate DGP; see causal_story.*

### s10_marketing_attribution — Marketing ROI Attribution

**Target:** `ROI`  
**Selected formula:** `ROI = BASE_EFF * (1 + SPEND_EFF) * MARKET_EFF`  
**Candidate:** `attribution_compound` (45 epochs)  
**Test R²:** 0.596311 (naive baseline: -0.000038)  
**Test RMSE:** 0.743908 (naive: 1.170857)  

<details><summary>All candidate attempts</summary>

| Candidate | Valid | Train R² | Test R² | Test RMSE |
|-----------|-------|--------:|--------:|----------:|
| attribution_compound | True | 0.6002 | 0.5963 | 0.7439 |
| attribution_log_spend | True | 0.5948 | 0.5908 | 0.7490 |

</details>

## Interpretation Notes

- **s08** uses an intentionally misspecified linear formula; moderate R² is expected.
- **s09** DGP was replaced with a triple-factor energy scenario after the original
  bounded fill-rate structure failed to converge with the current CGEM implementation.
- Selection criterion: among valid candidates, highest **training R²** (no test leakage).
