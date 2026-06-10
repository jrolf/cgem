"""
Scenario 01: Linear additive retail revenue.

Hypothesis: store revenue is a baseline plus linear contributions from foot
traffic and average basket size, plus i.i.d. Gaussian noise.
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
)

SCENARIO_ID = "s01_linear_additive"
SCENARIO_NAME = "Linear Additive Retail Revenue"

CAUSAL_STORY = """
A regional retail chain wants to understand daily store revenue. Each
observation is one store-day. Foot traffic and average basket value are
upstream drivers; marketing promos are absent in this simplified world.

Causal structure:
  FOOT_TRAFFIC -> REVENUE
  AVG_BASKET   -> REVENUE

Data-generating process:
  REVENUE = (INTERCEPT + B1 * FOOT_TRAFFIC + B2 * AVG_BASKET) * LATENT_SHOCK + epsilon
  LATENT_SHOCK ~ Lognormal(0, SIGMA_LATENT)   # unobserved store-day effects
  epsilon ~ Normal(0, SIGMA_ADDITIVE)

This is the simplest CGEM baseline: an additive decomposition with no
interaction or multiplicative structure.
"""

TRUE_PARAMS = {
    "intercept": 50.0,
    "beta_foot_traffic": 2.5,
    "beta_avg_basket": 1.8,
    "sigma_additive": 22.0,
    "sigma_latent": 0.11,
    "foot_traffic_mean": 120.0,
    "foot_traffic_std": 25.0,
    "avg_basket_mean": 35.0,
    "avg_basket_std": 8.0,
}

SUGGESTED_CGEM_FORMULA = "REVENUE = BASE_EFF + LIN_TRAFFIC_EFF + LIN_BASKET_EFF"


def generate(
    n_train: int = DEFAULT_N_TRAIN,
    n_test: int = DEFAULT_N_TEST,
    seed: int = DEFAULT_SEED,
) -> tuple[Any, Any, dict]:
    from .common import set_seed

    rng = set_seed(seed)
    n = n_train + n_test
    p = TRUE_PARAMS

    foot_traffic = rng.normal(p["foot_traffic_mean"], p["foot_traffic_std"], n)
    avg_basket = rng.normal(p["avg_basket_mean"], p["avg_basket_std"], n)
    signal = (
        p["intercept"]
        + p["beta_foot_traffic"] * foot_traffic
        + p["beta_avg_basket"] * avg_basket
    )
    latent = latent_shock(rng, n, sigma=p["sigma_latent"])
    epsilon = add_observation_noise(rng, signal, kind="gaussian", scale=p["sigma_additive"])
    revenue = signal * latent + epsilon

    df = build_frame(
        {
            "FOOT_TRAFFIC": foot_traffic,
            "AVG_BASKET": avg_basket,
            "REVENUE": revenue,
        }
    )
    train, test = split_dataframe(df, n_train, n_test, seed)

    metadata = {
        "scenario_id": SCENARIO_ID,
        "scenario_name": SCENARIO_NAME,
        "causal_story": CAUSAL_STORY.strip(),
        "target_column": "REVENUE",
        "feature_columns": ["FOOT_TRAFFIC", "AVG_BASKET"],
        "dgp_equation": "REVENUE = (50 + 2.5*FT + 1.8*AB) * latent + N(0, 35); latent unobserved",
        "true_parameters": TRUE_PARAMS,
        "suggested_cgem_formula": SUGGESTED_CGEM_FORMULA,
        "structure_type": "additive_linear",
        "n_train": n_train,
        "n_test": n_test,
        "seed": seed,
    }
    return train, test, metadata
