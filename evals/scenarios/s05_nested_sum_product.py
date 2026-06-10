"""
Scenario 05: Nested (base + region) × seasonality.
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

SCENARIO_ID = "s05_nested_sum_product"
SCENARIO_NAME = "Nested Sum × Product"

CAUSAL_STORY = """
National retail sales combine a store-specific baseline with regional
offsets, then multiply by seasonal demand swings. Promotions are excluded;
seasonality and geography are the key moderators.

Causal structure:
  STORE_ID (implicit) -> BASE_STORE
  REGION -> REGION_OFFSET
  QUARTER -> SEASONAL_MULTIPLIER
  (BASE + REGION_OFFSET) * SEASONAL -> SALES

Data-generating process:
  STORE_BASE ~ Normal(100, 15) per store (observed via STORE_ID)
  REGION_OFFSET = g(REGION) in {-12, -4, 0, 8, 14}
  SEASONAL = h(QUARTER) in {0.85, 0.95, 1.05, 1.20}
  SALES = (STORE_BASE + REGION_OFFSET) * SEASONAL * Uniform(0.95, 1.05)

Tests additive composition nested inside a multiplicative envelope.
"""

TRUE_PARAMS = {
    "store_base_mean": 100.0,
    "store_base_std": 15.0,
    "n_stores": 40,
    "seasonal_low": 0.85,
    "seasonal_high": 1.20,
    "noise_low": 0.86,
    "noise_high": 1.14,
    "sigma_latent": 0.10,
}

SUGGESTED_CGEM_FORMULA = "SALES = (BASE_EFF + REGION_EFF) * SEASON_EFF"


def generate(
    n_train: int = DEFAULT_N_TRAIN,
    n_test: int = DEFAULT_N_TEST,
    seed: int = DEFAULT_SEED,
) -> tuple[Any, Any, dict]:
    rng = set_seed(seed)
    n = n_train + n_test
    p = TRUE_PARAMS

    regions = ["NORTHEAST", "SOUTH", "MIDWEST", "WEST", "COAST"]
    quarters = ["Q1", "Q2", "Q3", "Q4"]
    region_offsets = categorical_effects(rng, regions, -12.0, 14.0)
    seasonal = categorical_effects(rng, quarters, p["seasonal_low"], p["seasonal_high"])

    store_ids = np.array(
        [f"STORE_{i:03d}" for i in rng.integers(0, p["n_stores"], n)]
    )
    store_base_map = {
        sid: float(rng.normal(p["store_base_mean"], p["store_base_std"]))
        for sid in np.unique(store_ids)
    }
    store_base = np.array([store_base_map[sid] for sid in store_ids])
    region = rng.choice(regions, size=n)
    quarter = rng.choice(quarters, size=n)
    region_off = map_categories(region, region_offsets)
    season_mult = map_categories(quarter, seasonal)
    noise = rng.uniform(p["noise_low"], p["noise_high"], n)
    latent = latent_shock(rng, n, sigma=p["sigma_latent"])
    sales = (store_base + region_off) * season_mult * noise * latent

    df = build_frame(
        {
            "STORE_ID": store_ids,
            "REGION": region,
            "QUARTER": quarter,
            "SALES": sales,
        }
    )
    train, test = split_dataframe(df, n_train, n_test, seed)

    metadata = {
        "scenario_id": SCENARIO_ID,
        "scenario_name": SCENARIO_NAME,
        "causal_story": CAUSAL_STORY.strip(),
        "target_column": "SALES",
        "feature_columns": ["STORE_ID", "REGION", "QUARTER"],
        "dgp_equation": "SALES = (store_base + region_offset(REGION)) * season(QUARTER) * U(0.95,1.05)",
        "true_parameters": {
            **TRUE_PARAMS,
            "region_offsets": region_offsets,
            "seasonal_multipliers": seasonal,
        },
        "suggested_cgem_formula": SUGGESTED_CGEM_FORMULA,
        "structure_type": "nested_sum_product",
        "n_train": n_train,
        "n_test": n_test,
        "seed": seed,
    }
    return train, test, metadata
