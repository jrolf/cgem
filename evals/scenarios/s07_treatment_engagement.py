"""
Scenario 07: Treatment × engagement (experimentation × behavioral mediator).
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

SCENARIO_ID = "s07_treatment_engagement"
SCENARIO_NAME = "Treatment × Engagement"

CAUSAL_STORY = """
A SaaS company runs an A/B test on onboarding flow (CONTROL vs TREATMENT).
Retention depends on both the experimental arm and post-onboarding engagement
(session minutes, feature adoption). Engagement is a behavioral mediator that
amplifies or dampens the treatment effect.

Causal structure:
  EXPERIMENT_ARM -> TREATMENT_MULTIPLIER
  SESSION_MINS, FEATURE_COUNT -> ENGAGEMENT_INDEX
  TREATMENT_MULTIPLIER * ENGAGEMENT_INDEX -> RETENTION_SCORE

Data-generating process:
  TREATMENT_MULT = 1.0 if CONTROL else 1.25
  ENGAGEMENT = 5 + 0.08*SESSION_MINS + 0.9*FEATURE_COUNT
  RETENTION = TREATMENT_MULT * ENGAGEMENT * Normal(1.0, 0.04)

This resembles a simplified mediation structure without explicitly modeling
the mediator as a separate outcome equation.
"""

TRUE_PARAMS = {
    "control_multiplier": 1.0,
    "treatment_multiplier": 1.25,
    "treatment_probability": 0.5,
    "engagement_intercept": 5.0,
    "engagement_coef_session": 0.08,
    "engagement_coef_features": 0.9,
    "relative_noise_scale": 0.12,
    "sigma_latent": 0.08,
    "session_mean": 45.0,
    "session_std": 15.0,
    "features_mean": 3.0,
    "features_std": 1.5,
}

SUGGESTED_CGEM_FORMULA = "RETENTION_SCORE = TREATMENT_EFF * ENGAGEMENT_EFF"


def generate(
    n_train: int = DEFAULT_N_TRAIN,
    n_test: int = DEFAULT_N_TEST,
    seed: int = DEFAULT_SEED,
) -> tuple[Any, Any, dict]:
    rng = set_seed(seed)
    n = n_train + n_test
    p = TRUE_PARAMS

    is_treatment = rng.random(n) < p["treatment_probability"]
    experiment_arm = np.where(is_treatment, "TREATMENT", "CONTROL")
    treatment_mult = np.where(
        is_treatment, p["treatment_multiplier"], p["control_multiplier"]
    ).astype(float)

    session_mins = rng.normal(p["session_mean"], p["session_std"], n)
    session_mins = np.clip(session_mins, 1, None)
    feature_count = rng.poisson(p["features_mean"], n).astype(float)

    engagement = (
        p["engagement_intercept"]
        + p["engagement_coef_session"] * session_mins
        + p["engagement_coef_features"] * feature_count
    )
    noise = add_observation_noise(
        rng, engagement, kind="gaussian", scale=p["relative_noise_scale"], relative=True
    )
    latent = latent_shock(rng, n, sigma=p["sigma_latent"])
    retention = treatment_mult * engagement * noise * latent

    df = build_frame(
        {
            "EXPERIMENT_ARM": experiment_arm,
            "SESSION_MINS": session_mins,
            "FEATURE_COUNT": feature_count,
            "RETENTION_SCORE": retention,
        }
    )
    train, test = split_dataframe(df, n_train, n_test, seed)

    metadata = {
        "scenario_id": SCENARIO_ID,
        "scenario_name": SCENARIO_NAME,
        "causal_story": CAUSAL_STORY.strip(),
        "target_column": "RETENTION_SCORE",
        "feature_columns": ["EXPERIMENT_ARM", "SESSION_MINS", "FEATURE_COUNT"],
        "dgp_equation": "RETENTION = treatment(ARM) * (5 + 0.08*SESSION + 0.9*FEATURES) * noise",
        "true_parameters": TRUE_PARAMS,
        "suggested_cgem_formula": SUGGESTED_CGEM_FORMULA,
        "structure_type": "treatment_mediation",
        "n_train": n_train,
        "n_test": n_test,
        "seed": seed,
    }
    return train, test, metadata
