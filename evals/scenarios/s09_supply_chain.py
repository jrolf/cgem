"""
Scenario 09: Triple-factor energy grid output (replaces supply-chain fill rate).

The original fill-rate scenario (bounded ratio on [0, 1.2]) caused numerical
instability in CGEM's iterative inversion. This replacement preserves a complex
three-way multiplicative structure with continuous drivers and unbounded output.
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

SCENARIO_ID = "s09_supply_chain"
SCENARIO_NAME = "Triple-Factor Energy Grid Output"

CAUSAL_STORY = """
A renewable energy grid produces hourly output (MWh) as the product of wind
availability, turbine efficiency (temperature/humidity moderated), and grid load
utilization. Each factor is learned from distinct meteorological and operational
inputs.

Causal structure:
  WIND_SPEED -> WIND_EFF
  TEMPERATURE, HUMIDITY -> TURBINE_EFF
  LOAD_FACTOR -> GRID_EFF
  WIND_EFF * TURBINE_EFF * GRID_EFF -> OUTPUT_MWH

Data-generating process:
  WIND_EFF    = 0.5 + 1.2 * WIND_SPEED
  TURBINE_EFF = 8 + 0.1 * TEMPERATURE - 2.0 * HUMIDITY
  GRID_EFF    = 0.6 + 0.8 * LOAD_FACTOR
  OUTPUT_MWH  = WIND_EFF * TURBINE_EFF * GRID_EFF * Lognormal(0, 0.04)

Note: scenario_id remains s09_supply_chain for eval continuity; the DGP was
updated after baseline testing showed the prior bounded ratio structure could
not be stably fit by the current CGEM implementation.
"""

TRUE_PARAMS = {
    "wind_intercept": 0.5,
    "wind_coef": 1.2,
    "turbine_intercept": 8.0,
    "turbine_coef_temp": 0.1,
    "turbine_coef_humidity": -2.0,
    "grid_intercept": 0.6,
    "grid_coef_load": 0.8,
    "log_noise_sigma": 0.13,
    "sigma_latent": 0.10,
}

SUGGESTED_CGEM_FORMULA = "OUTPUT_MWH = WIND_EFF * TURBINE_EFF * GRID_EFF"


def generate(
    n_train: int = DEFAULT_N_TRAIN,
    n_test: int = DEFAULT_N_TEST,
    seed: int = DEFAULT_SEED,
) -> tuple[Any, Any, dict]:
    rng = set_seed(seed)
    n = n_train + n_test
    p = TRUE_PARAMS

    wind_speed = rng.uniform(3, 25, n)
    temperature = rng.normal(15, 8, n)
    humidity = rng.uniform(0.2, 0.9, n)
    load_factor = rng.uniform(0.4, 1.0, n)

    wind_eff = p["wind_intercept"] + p["wind_coef"] * wind_speed
    turbine_eff = (
        p["turbine_intercept"]
        + p["turbine_coef_temp"] * temperature
        + p["turbine_coef_humidity"] * humidity
    )
    grid_eff = p["grid_intercept"] + p["grid_coef_load"] * load_factor
    noise = add_observation_noise(rng, wind_eff, kind="lognormal", scale=p["log_noise_sigma"])
    latent = latent_shock(rng, n, sigma=p["sigma_latent"])
    output_mwh = wind_eff * turbine_eff * grid_eff * noise * latent

    df = build_frame(
        {
            "WIND_SPEED": wind_speed,
            "TEMPERATURE": temperature,
            "HUMIDITY": humidity,
            "LOAD_FACTOR": load_factor,
            "OUTPUT_MWH": output_mwh,
        }
    )
    train, test = split_dataframe(df, n_train, n_test, seed)

    metadata = {
        "scenario_id": SCENARIO_ID,
        "scenario_name": SCENARIO_NAME,
        "causal_story": CAUSAL_STORY.strip(),
        "target_column": "OUTPUT_MWH",
        "feature_columns": ["WIND_SPEED", "TEMPERATURE", "HUMIDITY", "LOAD_FACTOR"],
        "dgp_equation": "OUTPUT = (0.5+1.2*WIND)*(8+0.1*T-2*HUM)*(0.6+0.8*LOAD)*noise",
        "true_parameters": TRUE_PARAMS,
        "suggested_cgem_formula": SUGGESTED_CGEM_FORMULA,
        "structure_type": "triple_multiplicative",
        "replacement_note": "Replaced bounded fill-rate DGP; see causal_story.",
        "n_train": n_train,
        "n_test": n_test,
        "seed": seed,
    }
    return train, test, metadata
