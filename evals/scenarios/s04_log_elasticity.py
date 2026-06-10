"""
Scenario 04: Log-linear elasticity (constant elasticity demand).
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

SCENARIO_ID = "s04_log_elasticity"
SCENARIO_NAME = "Log-Linear Price Elasticity"

CAUSAL_STORY = """
An e-commerce category exhibits constant elasticity of demand with respect
to price, conditional on household income. On the log scale the relationship
is linear; on the original scale it is multiplicative and convex.

Causal structure:
  log(PRICE), log(INCOME) -> LOG_INDEX -> QTY_SOLD

Data-generating process:
  LOG_INDEX = ALPHA + BETA_PRICE*log(PRICE) + BETA_INCOME*log(INCOME)
  QTY_SOLD  = exp(LOG_INDEX) * Lognormal(0, SIGMA)

Suggested CGEM formulations:
  QTY_SOLD = exp(LIN_LOG_EFF) * NOISE_EFF
  or work on log target: LOG_QTY = LIN_LOG_EFF + LOG_NOISE_EFF

Tests exponential and logarithmic operators in the formula engine.
"""

TRUE_PARAMS = {
    "alpha": 8.0,
    "beta_price": -1.2,
    "beta_income": 0.6,
    "log_noise_sigma": 0.18,
    "sigma_latent": 0.11,
    "price_log_mean": 3.0,
    "price_log_std": 0.25,
    "income_log_mean": 10.5,
    "income_log_std": 0.35,
}

SUGGESTED_CGEM_FORMULA = "QTY_SOLD = exp(LIN_LOG_EFF) * NOISE_EFF"


def generate(
    n_train: int = DEFAULT_N_TRAIN,
    n_test: int = DEFAULT_N_TEST,
    seed: int = DEFAULT_SEED,
) -> tuple[Any, Any, dict]:
    rng = set_seed(seed)
    n = n_train + n_test
    p = TRUE_PARAMS

    log_price = rng.normal(p["price_log_mean"], p["price_log_std"], n)
    log_income = rng.normal(p["income_log_mean"], p["income_log_std"], n)
    price = np.exp(log_price)
    income = np.exp(log_income)

    log_index = (
        p["alpha"]
        + p["beta_price"] * log_price
        + p["beta_income"] * log_income
    )
    noise = add_observation_noise(rng, log_index, kind="lognormal", scale=p["log_noise_sigma"])
    latent = latent_shock(rng, n, sigma=p["sigma_latent"])
    qty_sold = np.exp(log_index) * noise * latent

    df = build_frame(
        {
            "PRICE": price,
            "INCOME": income,
            "LOG_PRICE": log_price,
            "LOG_INCOME": log_income,
            "QTY_SOLD": qty_sold,
        }
    )
    train, test = split_dataframe(df, n_train, n_test, seed)

    metadata = {
        "scenario_id": SCENARIO_ID,
        "scenario_name": SCENARIO_NAME,
        "causal_story": CAUSAL_STORY.strip(),
        "target_column": "QTY_SOLD",
        "feature_columns": ["PRICE", "INCOME"],
        "optional_log_features": ["LOG_PRICE", "LOG_INCOME"],
        "dgp_equation": "QTY = exp(8 - 1.2*log(PRICE) + 0.6*log(INCOME)) * Lognormal(0, 0.08)",
        "true_parameters": TRUE_PARAMS,
        "suggested_cgem_formula": SUGGESTED_CGEM_FORMULA,
        "structure_type": "log_linear",
        "n_train": n_train,
        "n_test": n_test,
        "seed": seed,
    }
    return train, test, metadata
