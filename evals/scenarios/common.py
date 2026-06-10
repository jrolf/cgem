"""
Shared utilities for CGEM evaluation scenario generators.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

EVALS_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = EVALS_ROOT / "data"
DEFAULT_SEED = 42
DEFAULT_N_TRAIN = 8000
DEFAULT_N_TEST = 2000


def set_seed(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


def categorical_effects(
    rng: np.random.Generator,
    categories: list[str],
    low: float,
    high: float,
) -> dict[str, float]:
    """Assign monotonic-ish effect levels to category labels."""
    levels = np.linspace(low, high, len(categories))
    return {cat: float(round(level, 4)) for cat, level in zip(categories, levels)}


def map_categories(values: np.ndarray, mapping: dict[str, float]) -> np.ndarray:
    return np.array([mapping[str(v)] for v in values], dtype=float)


def latent_shock(
    rng: np.random.Generator,
    n: int,
    *,
    sigma: float,
    kind: str = "lognormal",
) -> np.ndarray:
    """
    Unobserved shock not represented in exported features.

    Models realistic confounding / omitted variables: the structural equation
    holds in expectation, but row-level variation remains unexplained.
    """
    if kind == "lognormal":
        return rng.lognormal(mean=0.0, sigma=sigma, size=n)
    if kind == "gaussian":
        return 1.0 + rng.normal(0.0, sigma, n)
    if kind == "uniform":
        return 1.0 + rng.uniform(-sigma, sigma, n)
    raise ValueError(f"Unknown latent shock kind: {kind}")


def add_observation_noise(
    rng: np.random.Generator,
    signal: np.ndarray,
    *,
    kind: str = "gaussian",
    scale: float = 1.0,
    relative: bool = False,
) -> np.ndarray:
    """Return multiplicative or additive noise factor centered near 1 or 0."""
    n = len(signal)
    if kind == "gaussian":
        noise = rng.normal(0.0, scale, n)
        return noise if not relative else 1.0 + noise
    if kind == "uniform":
        noise = rng.uniform(-scale, scale, n)
        return noise if not relative else 1.0 + noise
    if kind == "lognormal":
        # scale acts as sigma in log-space; mean factor ≈ 1
        return rng.lognormal(mean=0.0, sigma=scale, size=n)
    raise ValueError(f"Unknown noise kind: {kind}")


def build_frame(columns: dict[str, np.ndarray]) -> pd.DataFrame:
  lengths = {len(v) for v in columns.values()}
  if len(lengths) != 1:
      raise ValueError(f"Column length mismatch: {lengths}")
  return pd.DataFrame(columns)


def split_dataframe(
    df: pd.DataFrame,
    n_train: int,
    n_test: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    n_total = n_train + n_test
    if len(df) != n_total:
        raise ValueError(f"Expected {n_total} rows, got {len(df)}")
    rng = set_seed(seed)
    indices = rng.permutation(n_total)
    train_idx = indices[:n_train]
    test_idx = indices[n_train:]
    return df.iloc[train_idx].reset_index(drop=True), df.iloc[test_idx].reset_index(drop=True)


def save_scenario(
    scenario_id: str,
    train: pd.DataFrame,
    test: pd.DataFrame,
    metadata: dict[str, Any],
    data_root: Path | None = None,
) -> Path:
    root = (data_root or DATA_ROOT) / scenario_id
    root.mkdir(parents=True, exist_ok=True)
    train.to_csv(root / "train.csv", index=False)
    test.to_csv(root / "test.csv", index=False)
    with open(root / "metadata.json", "w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2, sort_keys=True)
    return root


def write_manifest(entries: list[dict[str, Any]], data_root: Path | None = None) -> Path:
    path = (data_root or DATA_ROOT) / "manifest.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump({"scenarios": entries, "version": 1}, fh, indent=2, sort_keys=True)
    return path
