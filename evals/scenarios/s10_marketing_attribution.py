"""
Scenario 10: Marketing ROI with spend response and market conditions.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .common import (
    DEFAULT_N_TEST,
    DEFAULT_N_TRAIN,
    DEFAULT_SEED,
    build_frame,
    categorical_effects,
    latent_shock,
    map_categories,
    split_dataframe,
    set_seed,
)

SCENARIO_ID = "s10_marketing_attribution"
SCENARIO_NAME = "Marketing ROI Attribution"

CAUSAL_STORY = """
A growth team attributes campaign ROI to baseline brand equity, diminishing-
returns ad spend, and macro market conditions. Spend affects ROI through a
concave log response; market regime shifts the ceiling.

Causal structure:
  BRAND_EQUITY (latent, proxied by ORGANIC_TRAFFIC) -> BASE_ROI
  AD_SPEND -> SPEND_RESPONSE
  MARKET_REGIME -> MARKET_EFF
  BASE * (1 + SPEND_RESPONSE) * MARKET -> ROI

Data-generating process:
  BASE_ROI = 0.8 + 0.0003 * ORGANIC_TRAFFIC
  SPEND_RESPONSE = 0.35 * log(1 + AD_SPEND)
  MARKET_EFF = market(MARKET_REGIME) in {0.75, 1.0, 1.15}
  ROI = BASE_ROI * (1 + SPEND_RESPONSE) * MARKET_EFF * heteroskedastic_noise

Noise variance scales with MARKET_EFF to create heteroskedasticity.
"""

TRUE_PARAMS = {
    "base_intercept": 0.8,
    "base_coef_organic": 0.0003,
    "spend_coef": 0.35,
    "market_low": 0.75,
    "market_high": 1.15,
    "organic_mean": 2000.0,
    "organic_std": 400.0,
    "spend_mean": 5000.0,
    "spend_std": 2000.0,
    "hetero_base_sigma": 0.10,
    "sigma_latent": 0.08,
}

SUGGESTED_CGEM_FORMULA = "ROI = BASE_EFF * (1 + SPEND_EFF) * MARKET_EFF"


def generate(
    n_train: int = DEFAULT_N_TRAIN,
    n_test: int = DEFAULT_N_TEST,
    seed: int = DEFAULT_SEED,
) -> tuple[Any, Any, dict]:
    rng = set_seed(seed)
    n = n_train + n_test
    p = TRUE_PARAMS

    markets = ["recession", "stable", "expansion"]
    market_map = categorical_effects(rng, markets, p["market_low"], p["market_high"])

    organic_traffic = rng.normal(p["organic_mean"], p["organic_std"], n)
    organic_traffic = np.clip(organic_traffic, 200, None)
    ad_spend = rng.normal(p["spend_mean"], p["spend_std"], n)
    ad_spend = np.clip(ad_spend, 0, None)
    market_regime = rng.choice(markets, size=n, p=[0.2, 0.55, 0.25])

    base_roi = p["base_intercept"] + p["base_coef_organic"] * organic_traffic
    spend_response = p["spend_coef"] * np.log1p(ad_spend)
    market_eff = map_categories(market_regime, market_map)
    sigma = p["hetero_base_sigma"] * market_eff
    noise = 1.0 + rng.normal(0.0, sigma)
    latent = latent_shock(rng, n, sigma=p["sigma_latent"])
    roi = base_roi * (1.0 + spend_response) * market_eff * noise * latent

    df = build_frame(
        {
            "ORGANIC_TRAFFIC": organic_traffic,
            "AD_SPEND": ad_spend,
            "MARKET_REGIME": market_regime,
            "ROI": roi,
        }
    )
    train, test = split_dataframe(df, n_train, n_test, seed)

    metadata = {
        "scenario_id": SCENARIO_ID,
        "scenario_name": SCENARIO_NAME,
        "causal_story": CAUSAL_STORY.strip(),
        "target_column": "ROI",
        "feature_columns": ["ORGANIC_TRAFFIC", "AD_SPEND", "MARKET_REGIME"],
        "dgp_equation": "ROI = (0.8+0.0003*ORG)*(1+0.35*log(1+SPEND))*market(REGIME)*noise",
        "true_parameters": {**TRUE_PARAMS, "market_effects": market_map},
        "suggested_cgem_formula": SUGGESTED_CGEM_FORMULA,
        "structure_type": "attribution_heteroskedastic",
        "n_train": n_train,
        "n_test": n_test,
        "seed": seed,
    }
    return train, test, metadata
