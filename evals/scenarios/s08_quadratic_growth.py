"""
Scenario 08: Quadratic growth (nonlinear truth, linear CGEM stress test).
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

SCENARIO_ID = "s08_quadratic_growth"
SCENARIO_NAME = "Quadratic Growth Curve"

CAUSAL_STORY = """
A product adoption metric follows a convex growth curve over weeks since
launch, with diminishing acceleration. The true data-generating process is
quadratic in time; a misspecified linear CGEM model should plateau in
predictive performance, making this a useful regression-test for model
improvements (splines, polynomial terms).

Causal structure:
  WEEKS_SINCE_LAUNCH -> ADOPTION_METRIC (quadratic)

Data-generating process:
  ADOPTION = 10 + 0.5*WEEK + 0.02*WEEK^2 + Normal(0, 2)

Suggested CGEM (misspecified baseline):
  ADOPTION = BASE_EFF + LIN_WEEK_EFF

Suggested CGEM (better specified, when PolyFit term exists):
  ADOPTION = BASE_EFF + POLY_WEEK_EFF
"""

TRUE_PARAMS = {
    "intercept": 10.0,
    "linear_coef": 0.5,
    "quadratic_coef": 0.02,
    "sigma": 7.0,
    "sigma_latent": 0.08,
    "week_min": 1,
    "week_max": 52,
}

SUGGESTED_CGEM_FORMULA = "ADOPTION = BASE_EFF + LIN_WEEK_EFF"
SUGGESTED_CGEM_FORMULA_ALT = "ADOPTION = BASE_EFF + POLY_WEEK_EFF"


def generate(
    n_train: int = DEFAULT_N_TRAIN,
    n_test: int = DEFAULT_N_TEST,
    seed: int = DEFAULT_SEED,
) -> tuple[Any, Any, dict]:
    rng = set_seed(seed)
    n = n_train + n_test
    p = TRUE_PARAMS

    week = rng.integers(p["week_min"], p["week_max"] + 1, size=n).astype(float)
    signal = (
        p["intercept"]
        + p["linear_coef"] * week
        + p["quadratic_coef"] * week ** 2
    )
    latent = latent_shock(rng, n, sigma=p["sigma_latent"])
    adoption = signal * latent + add_observation_noise(rng, signal, kind="gaussian", scale=p["sigma"])

    df = build_frame(
        {
            "WEEKS_SINCE_LAUNCH": week,
            "ADOPTION": adoption,
        }
    )
    train, test = split_dataframe(df, n_train, n_test, seed)

    metadata = {
        "scenario_id": SCENARIO_ID,
        "scenario_name": SCENARIO_NAME,
        "causal_story": CAUSAL_STORY.strip(),
        "target_column": "ADOPTION",
        "feature_columns": ["WEEKS_SINCE_LAUNCH"],
        "dgp_equation": "ADOPTION = 10 + 0.5*WEEK + 0.02*WEEK^2 + N(0, 2)",
        "true_parameters": TRUE_PARAMS,
        "suggested_cgem_formula": SUGGESTED_CGEM_FORMULA,
        "suggested_cgem_formula_alt": SUGGESTED_CGEM_FORMULA_ALT,
        "structure_type": "nonlinear_misspecification",
        "n_train": n_train,
        "n_test": n_test,
        "seed": seed,
    }
    return train, test, metadata
