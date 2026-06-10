"""
Scenario 06: Two categorical moderators × continuous audience driver.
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
    categorical_effects,
    latent_shock,
    map_categories,
    split_dataframe,
    set_seed,
)

SCENARIO_ID = "s06_dual_categorical"
SCENARIO_NAME = "Dual Categorical × Audience"

CAUSAL_STORY = """
A digital marketing platform measures conversions as a function of audience
size, moderated independently by acquisition channel and promoted product.
Channel and product interact multiplicatively — some products convert better
on certain channels.

Causal structure:
  AUDIENCE_SIZE -> DEMAND_INDEX
  CHANNEL -> CHANNEL_EFF
  PRODUCT -> PRODUCT_EFF
  DEMAND_INDEX * CHANNEL_EFF * PRODUCT_EFF -> CONVERSIONS

Data-generating process:
  DEMAND_INDEX = 10 + 0.5 * AUDIENCE_SIZE
  CONVERSIONS = DEMAND_INDEX * channel(CH) * product(PROD) * Lognormal(0, 0.06)
"""

TRUE_PARAMS = {
    "demand_intercept": 10.0,
    "demand_coef_audience": 0.5,
    "channel_low": 0.6,
    "channel_high": 1.5,
    "product_low": 0.7,
    "product_high": 1.4,
    "log_noise_sigma": 0.16,
    "sigma_latent": 0.10,
    "audience_mean": 50.0,
    "audience_std": 20.0,
}

SUGGESTED_CGEM_FORMULA = "CONVERSIONS = CHANNEL_EFF * PRODUCT_EFF * DEMAND_EFF"


def generate(
    n_train: int = DEFAULT_N_TRAIN,
    n_test: int = DEFAULT_N_TEST,
    seed: int = DEFAULT_SEED,
) -> tuple[Any, Any, dict]:
    rng = set_seed(seed)
    n = n_train + n_test
    p = TRUE_PARAMS

    channels = ["search", "social", "email", "display", "affiliate"]
    products = ["alpha", "beta", "gamma", "delta"]
    channel_map = categorical_effects(rng, channels, p["channel_low"], p["channel_high"])
    product_map = categorical_effects(rng, products, p["product_low"], p["product_high"])

    audience = rng.normal(p["audience_mean"], p["audience_std"], n)
    audience = np.clip(audience, 5, None)
    channel = rng.choice(channels, size=n)
    product = rng.choice(products, size=n)
    demand_index = p["demand_intercept"] + p["demand_coef_audience"] * audience
    noise = add_observation_noise(rng, demand_index, kind="lognormal", scale=p["log_noise_sigma"])
    latent = latent_shock(rng, n, sigma=p["sigma_latent"])
    conversions = (
        demand_index
        * map_categories(channel, channel_map)
        * map_categories(product, product_map)
        * noise
        * latent
    )

    df = build_frame(
        {
            "AUDIENCE_SIZE": audience,
            "CHANNEL": channel,
            "PRODUCT": product,
            "CONVERSIONS": conversions,
        }
    )
    train, test = split_dataframe(df, n_train, n_test, seed)

    metadata = {
        "scenario_id": SCENARIO_ID,
        "scenario_name": SCENARIO_NAME,
        "causal_story": CAUSAL_STORY.strip(),
        "target_column": "CONVERSIONS",
        "feature_columns": ["AUDIENCE_SIZE", "CHANNEL", "PRODUCT"],
        "dgp_equation": "CONV = (10 + 0.5*AUDIENCE) * channel(CH) * product(PROD) * noise",
        "true_parameters": {
            **TRUE_PARAMS,
            "channel_effects": channel_map,
            "product_effects": product_map,
        },
        "suggested_cgem_formula": SUGGESTED_CGEM_FORMULA,
        "structure_type": "multi_categorical",
        "n_train": n_train,
        "n_test": n_test,
        "seed": seed,
    }
    return train, test, metadata
