"""
Scenario 02: Multiplicative segment × linear driver (canonical CGEM example).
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

SCENARIO_ID = "s02_multiplicative_segment"
SCENARIO_NAME = "Multiplicative Segment × Linear Driver"

CAUSAL_STORY = """
A subscription business sells into customer segments with different price
sensitivities. Segment membership moderates the impact of a latent "value
driver" composed of usage features.

Causal structure:
  REG_A, REG_B, REG_C -> LIN_DRIVER -> TGT_Z
  CAT_SEGMENT         -> SEGMENT_EFF  -> TGT_Z

Data-generating process:
  LIN_DRIVER = 20 + 1.0*REG_A + 1.5*REG_B + 2.0*REG_C
  SEGMENT_EFF = f(CAT_SEGMENT)   # category-specific multipliers in [0.5, 1.4]
  TGT_Z = LIN_DRIVER * SEGMENT_EFF * Uniform(0.90, 1.10)

This mirrors the README hello-world proof and tests CGEM's core multiplicative
collaborative learning loop.
"""

TRUE_PARAMS = {
    "lin_intercept": 20.0,
    "lin_coef_a": 1.0,
    "lin_coef_b": 1.5,
    "lin_coef_c": 2.0,
    "segment_low": 0.5,
    "segment_high": 1.4,
    "noise_low": 0.82,
    "noise_high": 1.18,
    "sigma_latent": 0.12,
}

SUGGESTED_CGEM_FORMULA = "TGT_Z = SEGMENT_EFF * LIN_DRIVER_EFF"


def generate(
    n_train: int = DEFAULT_N_TRAIN,
    n_test: int = DEFAULT_N_TEST,
    seed: int = DEFAULT_SEED,
) -> tuple[Any, Any, dict]:
    rng = set_seed(seed)
    n = n_train + n_test
    p = TRUE_PARAMS

    reg_a = rng.normal(10, 3, n)
    reg_b = rng.normal(12, 4, n)
    reg_c = rng.normal(15, 5, n)
    lin_driver = (
        p["lin_intercept"]
        + p["lin_coef_a"] * reg_a
        + p["lin_coef_b"] * reg_b
        + p["lin_coef_c"] * reg_c
    )

    categories = list("ABCDEFGHIJ")
    seg_map = categorical_effects(rng, categories, p["segment_low"], p["segment_high"])
    cat_segment = rng.choice(categories, size=n)
    segment_eff = map_categories(cat_segment, seg_map)

    noise = rng.uniform(p["noise_low"], p["noise_high"], n)
    latent = latent_shock(rng, n, sigma=p["sigma_latent"])
    tgt_z = lin_driver * segment_eff * noise * latent

    df = build_frame(
        {
            "REG_A": reg_a,
            "REG_B": reg_b,
            "REG_C": reg_c,
            "CAT_SEGMENT": cat_segment,
            "TGT_Z": tgt_z,
        }
    )
    train, test = split_dataframe(df, n_train, n_test, seed)

    metadata = {
        "scenario_id": SCENARIO_ID,
        "scenario_name": SCENARIO_NAME,
        "causal_story": CAUSAL_STORY.strip(),
        "target_column": "TGT_Z",
        "feature_columns": ["REG_A", "REG_B", "REG_C", "CAT_SEGMENT"],
        "dgp_equation": "TGT_Z = (20 + A + 1.5B + 2C) * segment(CAT_SEGMENT) * U(0.9,1.1)",
        "true_parameters": {**TRUE_PARAMS, "segment_effects": seg_map},
        "suggested_cgem_formula": SUGGESTED_CGEM_FORMULA,
        "structure_type": "multiplicative",
        "n_train": n_train,
        "n_test": n_test,
        "seed": seed,
    }
    return train, test, metadata
