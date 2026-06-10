"""
Scenario 03: Ratio structure — throughput divided by friction.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .common import (
    DEFAULT_N_TEST,
    DEFAULT_N_TRAIN,
    DEFAULT_SEED,
    add_observation_noise,
    build_frame,
    latent_shock,
    split_dataframe,
    set_seed,
)

SCENARIO_ID = "s03_ratio_efficiency"
SCENARIO_NAME = "Ratio: Throughput over Friction"

CAUSAL_STORY = """
A factory's daily output depends on productive inputs (labor hours and
capital utilization) divided by operational friction (defect load and
downtime). Higher friction reduces realized output for the same inputs.

Causal structure:
  LABOR_HRS, CAPITAL_UTIL -> NUMERATOR
  DEFECT_RATE, DOWNTIME_HRS -> DENOMINATOR
  NUMERATOR / DENOMINATOR -> UNITS_PRODUCED

Data-generating process:
  NUMERATOR   = 2.0*LABOR_HRS + 1.5*CAPITAL_UTIL + 10
  DENOMINATOR = 1 + 0.8*DEFECT_RATE + 0.15*DOWNTIME_HRS
  UNITS_PRODUCED = (NUMERATOR / DENOMINATOR) * Lognormal(0, 0.05)

Tests CGEM's ability to learn a division-composed structural equation.
"""

TRUE_PARAMS = {
    "num_coef_labor": 2.0,
    "num_coef_capital": 1.5,
    "num_intercept": 10.0,
    "den_coef_defect": 0.8,
    "den_coef_downtime": 0.15,
    "den_intercept": 1.0,
    "log_noise_sigma": 0.14,
    "sigma_latent": 0.09,
}

SUGGESTED_CGEM_FORMULA = "UNITS_PRODUCED = NUM_EFF / DEN_EFF"


def generate(
    n_train: int = DEFAULT_N_TRAIN,
    n_test: int = DEFAULT_N_TEST,
    seed: int = DEFAULT_SEED,
) -> tuple[Any, Any, dict]:
    rng = set_seed(seed)
    n = n_train + n_test
    p = TRUE_PARAMS

    labor_hrs = rng.uniform(4, 12, n)
    capital_util = rng.uniform(0.4, 1.0, n)
    defect_rate = rng.uniform(0.01, 0.15, n)
    downtime_hrs = rng.uniform(0, 3, n)

    numerator = (
        p["num_coef_labor"] * labor_hrs
        + p["num_coef_capital"] * capital_util
        + p["num_intercept"]
    )
    denominator = (
        p["den_intercept"]
        + p["den_coef_defect"] * defect_rate
        + p["den_coef_downtime"] * downtime_hrs
    )
    noise = add_observation_noise(rng, numerator, kind="lognormal", scale=p["log_noise_sigma"])
    latent = latent_shock(rng, n, sigma=p["sigma_latent"])
    units_produced = (numerator / denominator) * noise * latent

    df = build_frame(
        {
            "LABOR_HRS": labor_hrs,
            "CAPITAL_UTIL": capital_util,
            "DEFECT_RATE": defect_rate,
            "DOWNTIME_HRS": downtime_hrs,
            "UNITS_PRODUCED": units_produced,
        }
    )
    train, test = split_dataframe(df, n_train, n_test, seed)

    metadata = {
        "scenario_id": SCENARIO_ID,
        "scenario_name": SCENARIO_NAME,
        "causal_story": CAUSAL_STORY.strip(),
        "target_column": "UNITS_PRODUCED",
        "feature_columns": ["LABOR_HRS", "CAPITAL_UTIL", "DEFECT_RATE", "DOWNTIME_HRS"],
        "dgp_equation": "UNITS = (2*LABOR + 1.5*CAPITAL + 10) / (1 + 0.8*DEFECT + 0.15*DOWNTIME) * noise",
        "true_parameters": TRUE_PARAMS,
        "suggested_cgem_formula": SUGGESTED_CGEM_FORMULA,
        "structure_type": "ratio",
        "n_train": n_train,
        "n_test": n_test,
        "seed": seed,
    }
    return train, test, metadata
