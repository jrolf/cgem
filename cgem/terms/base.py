"""Core validated CGEM effect term classes."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import LabelBinarizer


def norm_flat(X) -> np.ndarray:
    if isinstance(X, (pd.DataFrame, pd.Series)):
        X = X.values
    return np.array(X).flatten()


class EffectTerm:
    """Base class for CGEM effect learners."""

    def fit(self, X, y) -> "EffectTerm":
        raise NotImplementedError

    def predict(self, X) -> np.ndarray:
        raise NotImplementedError


class DirectVar(EffectTerm):
    """Passthrough: effect equals the input column value."""

    def fit(self, X=None, y=None) -> "DirectVar":
        return self

    def predict(self, X) -> np.ndarray:
        return norm_flat(X)


class ScalarTerm(EffectTerm):
    """Global scalar effect learned as the mean of implied targets."""

    def __init__(self) -> None:
        self.scalar: float = 0.0

    def fit(self, X=None, y=None) -> "ScalarTerm":
        self.scalar = float(np.asarray(y).mean())
        return self

    def predict(self, X) -> np.ndarray:
        n = len(X) if X is not None and len(X) else 1
        return self.scalar * np.ones(n)


class CatRegModel(EffectTerm):
    """Categorical encoder + linear regression on implied effects."""

    def __init__(self) -> None:
        self.encoder = LabelBinarizer()
        self.model = LinearRegression()

    def fit(self, X, y) -> "CatRegModel":
        X_encoded = self.encoder.fit_transform(norm_flat(X).reshape(-1, 1))
        self.model.fit(X_encoded, y)
        return self

    def predict(self, X) -> np.ndarray:
        X_encoded = self.encoder.transform(norm_flat(X).reshape(-1, 1))
        return self.model.predict(X_encoded)


class CatEffectTerm(EffectTerm):
    """Category → mean implied effect mapping."""

    def __init__(self) -> None:
        self.cat_vals: dict = {}

    def fit(self, X, y) -> "CatEffectTerm":
        x = norm_flat(X)
        y = np.asarray(y, dtype=float)
        self.cat_vals = {}
        for cat in np.unique(x):
            mask = x == cat
            self.cat_vals[cat] = float(np.mean(y[mask]))
        return self

    def predict(self, X) -> np.ndarray:
        x = norm_flat(X)
        default = float(np.mean(list(self.cat_vals.values()))) if self.cat_vals else 0.0
        return np.array([self.cat_vals.get(v, default) for v in x], dtype=float)


class LinearTerm(EffectTerm):
    """Sklearn linear regression wrapper."""

    def __init__(self, **kwargs) -> None:
        self.model = LinearRegression(**kwargs)

    def fit(self, X, y) -> "LinearTerm":
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        self.model.fit(X, y)
        return self

    def predict(self, X) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        return self.model.predict(X)


class PolynomialTerm(EffectTerm):
    """Polynomial feature expansion + linear regression."""

    def __init__(self, degree: int = 2) -> None:
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import PolynomialFeatures

        self.model = make_pipeline(PolynomialFeatures(degree), LinearRegression())

    def fit(self, X, y) -> "PolynomialTerm":
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        self.model.fit(X, y)
        return self

    def predict(self, X) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        return self.model.predict(X)
