"""Marginal effects and uncertainty quantification for fitted CGEM models."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from .cgem import CGEM


def _feature_columns(model: "CGEM", features: list[str] | None) -> list[str]:
    assert model.tparams is not None
    if features is not None:
        return list(features)
    cols: set[str] = set()
    for term_cfg in model.tparams.values():
        for xvar in term_cfg.get("xvars", []):
            if xvar:
                cols.add(xvar)
    return sorted(cols)


def marginal_effects(
    model: "CGEM",
    df: pd.DataFrame,
    features: list[str] | None = None,
    epsilon: float = 1e-4,
) -> pd.DataFrame:
    """
    Numerical marginal effects: ∂ŷ/∂x_j via symmetric finite differences.

    Returns a DataFrame with the same index as ``df`` and one column per feature.
    """
    if not model.epoch_logs:
        raise RuntimeError("Model has not been fit.")

    features = _feature_columns(model, features)
    base_pred = np.asarray(model.predict(df), dtype=float)
    rows: dict[str, np.ndarray] = {}

    for feat in features:
        if feat not in df.columns:
            raise KeyError(f"Feature {feat!r} not in dataframe.")
        up = df.copy()
        down = df.copy()
        delta = np.maximum(np.abs(df[feat].values.astype(float)) * epsilon, epsilon)
        up[feat] = df[feat].values + delta
        down[feat] = df[feat].values - delta
        pred_up = np.asarray(model.predict(up), dtype=float)
        pred_down = np.asarray(model.predict(down), dtype=float)
        rows[feat] = (pred_up - pred_down) / (2.0 * delta)

    result = pd.DataFrame(rows, index=df.index)
    result.attrs["baseline_prediction"] = base_pred
    return result


def _refit_copy(model: "CGEM", train_df: pd.DataFrame) -> "CGEM":
    """Refit a clone of ``model`` on a resampled training set (bootstrap helper)."""
    from .cgem import CGEM

    if model.formula is None or model.tparams is None:
        raise RuntimeError("Model missing formula or term params.")
    clone = CGEM()
    clone.load_df(train_df)
    clone.define_form(model.formula)
    clone.define_terms(model.tparams)
    n_ep = min(15, max(5, len(model.epoch_logs)))
    clone.fit(n_epochs=n_ep, verbose=False, early_stopping=False)
    return clone


def marginal_effects_ci(
    model: "CGEM",
    df: pd.DataFrame,
    features: list[str] | None = None,
    n_bootstrap: int = 50,
    alpha: float = 0.05,
    random_state: int = 42,
    epsilon: float = 1e-4,
) -> pd.DataFrame:
    """
    Bootstrap confidence intervals for marginal effects.

    Returns a DataFrame with MultiIndex columns (feature, statistic) where
    statistic is mean, lower, or upper.
    """
    if not model.epoch_logs:
        raise RuntimeError("Model has not been fit.")
    if model.df1 is None:
        raise RuntimeError("Training data not available on model.")

    features = _feature_columns(model, features)
    rng = np.random.default_rng(random_state)
    n = len(model.df1)
    boot_means: dict[str, list[np.ndarray]] = {f: [] for f in features}

    point = marginal_effects(model, df, features=features, epsilon=epsilon)
    eval_df = df.reset_index(drop=True)

    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        sample = model.df1.iloc[idx].reset_index(drop=True)
        boot_model = _refit_copy(model, sample)
        me = marginal_effects(boot_model, eval_df, features=features, epsilon=epsilon)
        for feat in features:
            boot_means[feat].append(me[feat].values)

    lo_q = 100.0 * (alpha / 2.0)
    hi_q = 100.0 * (1.0 - alpha / 2.0)
    out_data: dict[tuple[str, str], np.ndarray] = {}
    for feat in features:
        stack = np.vstack(boot_means[feat])
        out_data[(feat, "mean")] = point[feat].values
        out_data[(feat, "lower")] = np.percentile(stack, lo_q, axis=0)
        out_data[(feat, "upper")] = np.percentile(stack, hi_q, axis=0)

    out = pd.DataFrame(out_data, index=df.index)
    out.columns = pd.MultiIndex.from_tuples(out.columns)
    return out


def average_marginal_effects(
    model: "CGEM",
    df: pd.DataFrame | None = None,
    features: list[str] | None = None,
    epsilon: float = 1e-4,
) -> pd.Series:
    """Mean marginal effect per feature."""
    data = df if df is not None else model.df1
    if data is None:
        raise RuntimeError("No dataframe provided and model has no training data.")
    me = marginal_effects(model, data, features=features, epsilon=epsilon)
    return me.mean(axis=0)
