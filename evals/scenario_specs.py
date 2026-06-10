"""
CGEM model specifications for each evaluation scenario.

Each entry defines one or more candidate configurations (formula + tparams).
The benchmark runner tries candidates in order and selects the first that
converges; if several converge, it picks the best training R².
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any

# Candidate: formula, tparams, n_epochs, notes
ScenarioCandidate = dict[str, Any]

SCENARIO_SPECS: dict[str, list[ScenarioCandidate]] = {
    "s01_linear_additive": [
        {
            "name": "additive_scalar_ols",
            "formula": "REVENUE = BASE_EFF + LIN_TRAFFIC_EFF + LIN_BASKET_EFF",
            "n_epochs": 40,
            "tparams": {
                "BASE_EFF": {"model": "ScalarTerm()", "xvars": [""], "ival": 50, "lr": 0.3},
                "LIN_TRAFFIC_EFF": {"model": "OLS()", "xvars": ["FOOT_TRAFFIC"], "ival": 1, "lr": 0.1},
                "LIN_BASKET_EFF": {"model": "OLS()", "xvars": ["AVG_BASKET"], "ival": 1, "lr": 0.1},
            },
        },
        {
            "name": "additive_higher_lr",
            "formula": "REVENUE = BASE_EFF + LIN_TRAFFIC_EFF + LIN_BASKET_EFF",
            "n_epochs": 50,
            "tparams": {
                "BASE_EFF": {"model": "ScalarTerm()", "xvars": [""], "ival": 100, "lr": 0.4},
                "LIN_TRAFFIC_EFF": {"model": "OLS()", "xvars": ["FOOT_TRAFFIC"], "ival": 5, "lr": 0.15},
                "LIN_BASKET_EFF": {"model": "OLS()", "xvars": ["AVG_BASKET"], "ival": 5, "lr": 0.15},
            },
        },
    ],
    "s02_multiplicative_segment": [
        {
            "name": "canonical_mult",
            "formula": "TGT_Z = SEGMENT_EFF * LIN_DRIVER_EFF",
            "n_epochs": 40,
            "tparams": {
                "SEGMENT_EFF": {"model": "CatRegModel()", "xvars": ["CAT_SEGMENT"], "ival": 10, "lr": 0.1},
                "LIN_DRIVER_EFF": {"model": "OLS()", "xvars": ["REG_A", "REG_B", "REG_C"], "ival": 10, "lr": 0.1},
            },
        },
        {
            "name": "mult_low_ival",
            "formula": "TGT_Z = SEGMENT_EFF * LIN_DRIVER_EFF",
            "n_epochs": 50,
            "tparams": {
                "SEGMENT_EFF": {"model": "CatRegModel()", "xvars": ["CAT_SEGMENT"], "ival": 1, "lr": 0.12},
                "LIN_DRIVER_EFF": {"model": "OLS()", "xvars": ["REG_A", "REG_B", "REG_C"], "ival": 20, "lr": 0.08},
            },
        },
    ],
    "s03_ratio_efficiency": [
        {
            "name": "ratio_ols",
            "formula": "UNITS_PRODUCED = NUM_EFF / DEN_EFF",
            "n_epochs": 40,
            "tparams": {
                "NUM_EFF": {"model": "OLS()", "xvars": ["LABOR_HRS", "CAPITAL_UTIL"], "ival": 10, "lr": 0.1},
                "DEN_EFF": {"model": "OLS()", "xvars": ["DEFECT_RATE", "DOWNTIME_HRS"], "ival": 1, "lr": 0.1},
            },
        },
        {
            "name": "ratio_conservative",
            "formula": "UNITS_PRODUCED = NUM_EFF / DEN_EFF",
            "n_epochs": 50,
            "tparams": {
                "NUM_EFF": {"model": "OLS()", "xvars": ["LABOR_HRS", "CAPITAL_UTIL"], "ival": 20, "lr": 0.08},
                "DEN_EFF": {"model": "OLS()", "xvars": ["DEFECT_RATE", "DOWNTIME_HRS"], "ival": 1.5, "lr": 0.06},
            },
        },
    ],
    "s04_log_elasticity": [
        {
            "name": "exp_log_features",
            "formula": "QTY_SOLD = exp(LIN_LOG_EFF) * NOISE_EFF",
            "n_epochs": 45,
            "tparams": {
                "LIN_LOG_EFF": {"model": "OLS()", "xvars": ["LOG_PRICE", "LOG_INCOME"], "ival": 8, "lr": 0.1},
                "NOISE_EFF": {"model": "ScalarTerm()", "xvars": [""], "ival": 1, "lr": 0.2},
            },
        },
        {
            "name": "exp_raw_prices",
            "formula": "QTY_SOLD = exp(LIN_LOG_EFF) * NOISE_EFF",
            "n_epochs": 50,
            "tparams": {
                "LIN_LOG_EFF": {"model": "OLS()", "xvars": ["PRICE", "INCOME"], "ival": 8, "lr": 0.08},
                "NOISE_EFF": {"model": "ScalarTerm()", "xvars": [""], "ival": 1, "lr": 0.15},
            },
        },
    ],
    "s05_nested_sum_product": [
        {
            "name": "store_region_season_mult",
            "formula": "SALES = STORE_EFF * REGION_EFF * SEASON_EFF",
            "n_epochs": 50,
            "tparams": {
                "STORE_EFF": {"model": "CatRegModel()", "xvars": ["STORE_ID"], "ival": 100, "lr": 0.1},
                "REGION_EFF": {"model": "CatRegModel()", "xvars": ["REGION"], "ival": 1, "lr": 0.1},
                "SEASON_EFF": {"model": "CatRegModel()", "xvars": ["QUARTER"], "ival": 1, "lr": 0.15},
            },
        },
        {
            "name": "nested_sum_product",
            "formula": "SALES = (BASE_EFF + REGION_EFF) * SEASON_EFF",
            "n_epochs": 50,
            "tparams": {
                "BASE_EFF": {"model": "ScalarTerm()", "xvars": [""], "ival": 100, "lr": 0.2},
                "REGION_EFF": {"model": "CatRegModel()", "xvars": ["REGION"], "ival": 0, "lr": 0.15},
                "SEASON_EFF": {"model": "CatRegModel()", "xvars": ["QUARTER"], "ival": 1, "lr": 0.15},
            },
        },
    ],
    "s06_dual_categorical": [
        {
            "name": "dual_cat_mult",
            "formula": "CONVERSIONS = CHANNEL_EFF * PRODUCT_EFF * DEMAND_EFF",
            "n_epochs": 45,
            "tparams": {
                "CHANNEL_EFF": {"model": "CatRegModel()", "xvars": ["CHANNEL"], "ival": 1, "lr": 0.1},
                "PRODUCT_EFF": {"model": "CatRegModel()", "xvars": ["PRODUCT"], "ival": 1, "lr": 0.1},
                "DEMAND_EFF": {"model": "OLS()", "xvars": ["AUDIENCE_SIZE"], "ival": 10, "lr": 0.1},
            },
        },
    ],
    "s07_treatment_engagement": [
        {
            "name": "treatment_engagement",
            "formula": "RETENTION_SCORE = TREATMENT_EFF * ENGAGEMENT_EFF",
            "n_epochs": 40,
            "tparams": {
                "TREATMENT_EFF": {"model": "CatRegModel()", "xvars": ["EXPERIMENT_ARM"], "ival": 1, "lr": 0.1},
                "ENGAGEMENT_EFF": {"model": "OLS()", "xvars": ["SESSION_MINS", "FEATURE_COUNT"], "ival": 5, "lr": 0.1},
            },
        },
        {
            "name": "treatment_slow_lr",
            "formula": "RETENTION_SCORE = TREATMENT_EFF * ENGAGEMENT_EFF",
            "n_epochs": 50,
            "tparams": {
                "TREATMENT_EFF": {"model": "CatRegModel()", "xvars": ["EXPERIMENT_ARM"], "ival": 1, "lr": 0.08},
                "ENGAGEMENT_EFF": {"model": "OLS()", "xvars": ["SESSION_MINS", "FEATURE_COUNT"], "ival": 8, "lr": 0.07},
            },
        },
    ],
    "s08_quadratic_growth": [
        {
            "name": "linear_misspecified",
            "formula": "ADOPTION = BASE_EFF + LIN_WEEK_EFF",
            "n_epochs": 40,
            "tparams": {
                "BASE_EFF": {"model": "ScalarTerm()", "xvars": [""], "ival": 10, "lr": 0.3},
                "LIN_WEEK_EFF": {"model": "OLS()", "xvars": ["WEEKS_SINCE_LAUNCH"], "ival": 1, "lr": 0.1},
            },
        },
        {
            "name": "linear_higher_epochs",
            "formula": "ADOPTION = BASE_EFF + LIN_WEEK_EFF",
            "n_epochs": 60,
            "tparams": {
                "BASE_EFF": {"model": "ScalarTerm()", "xvars": [""], "ival": 20, "lr": 0.25},
                "LIN_WEEK_EFF": {"model": "OLS()", "xvars": ["WEEKS_SINCE_LAUNCH"], "ival": 2, "lr": 0.12},
            },
        },
    ],
    "s09_supply_chain": [
        {
            "name": "triple_factor_energy",
            "formula": "OUTPUT_MWH = WIND_EFF * TURBINE_EFF * GRID_EFF",
            "n_epochs": 45,
            "tparams": {
                "WIND_EFF": {"model": "OLS()", "xvars": ["WIND_SPEED"], "ival": 5, "lr": 0.1},
                "TURBINE_EFF": {"model": "OLS()", "xvars": ["TEMPERATURE", "HUMIDITY"], "ival": 8, "lr": 0.1},
                "GRID_EFF": {"model": "OLS()", "xvars": ["LOAD_FACTOR"], "ival": 1, "lr": 0.1},
            },
        },
    ],
    "s10_marketing_attribution": [
        {
            "name": "attribution_compound",
            "formula": "ROI = BASE_EFF * (1 + SPEND_EFF) * MARKET_EFF",
            "n_epochs": 45,
            "tparams": {
                "BASE_EFF": {"model": "OLS()", "xvars": ["ORGANIC_TRAFFIC"], "ival": 1, "lr": 0.1},
                "SPEND_EFF": {"model": "OLS()", "xvars": ["AD_SPEND"], "ival": 0.1, "lr": 0.1},
                "MARKET_EFF": {"model": "CatRegModel()", "xvars": ["MARKET_REGIME"], "ival": 1, "lr": 0.1},
            },
        },
        {
            "name": "attribution_log_spend",
            "formula": "ROI = BASE_EFF * (1 + SPEND_EFF) * MARKET_EFF",
            "n_epochs": 50,
            "tparams": {
                "BASE_EFF": {"model": "OLS()", "xvars": ["ORGANIC_TRAFFIC"], "ival": 0.8, "lr": 0.08},
                "SPEND_EFF": {"model": "OLS()", "xvars": ["AD_SPEND"], "ival": 0.2, "lr": 0.07},
                "MARKET_EFF": {"model": "CatRegModel()", "xvars": ["MARKET_REGIME"], "ival": 1, "lr": 0.12},
            },
        },
    ],
}


def get_specs(scenario_id: str) -> list[ScenarioCandidate]:
    if scenario_id not in SCENARIO_SPECS:
        raise KeyError(f"No specs for scenario: {scenario_id}")
    return deepcopy(SCENARIO_SPECS[scenario_id])
