"""Evaluation metrics for CGEM models."""

from __future__ import annotations

import numpy as np


def calc_r2(actual, predictions) -> float:
    """Coefficient of determination (R²)."""
    actual = np.asarray(actual, dtype=float)
    predictions = np.asarray(predictions, dtype=float)
    mean_actual = np.mean(actual)
    sst = np.sum(np.square(actual - mean_actual))
    if sst == 0:
        return 1.0 if np.allclose(actual, predictions) else 0.0
    ssr = np.sum(np.square(actual - predictions))
    return float(1.0 - (ssr / sst))


def calc_rmse(actual, predictions) -> float:
    """Root mean squared error."""
    actual = np.asarray(actual, dtype=float)
    predictions = np.asarray(predictions, dtype=float)
    return float(np.sqrt(np.mean(np.square(actual - predictions))))
