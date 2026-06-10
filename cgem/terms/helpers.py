"""Utility models and helpers for effect terms."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
from sklearn.linear_model import LinearRegression
from sklearn.utils import check_array


def calc_rmse(actual, predictions) -> float:
    from ..core.metrics import calc_rmse as _rmse

    return _rmse(actual, predictions)


def calc_r2(actual, predictions) -> float:
    from ..core.metrics import calc_r2 as _r2

    return _r2(actual, predictions)


def robust_mean(distribution, center: float = 0.7) -> float:
    distribution = np.asarray(distribution)
    if distribution.size == 0:
        return np.nan
    margin = 100.0 * (1 - center) / 2.0
    min_val = np.percentile(distribution, margin)
    max_val = np.percentile(distribution, 100.0 - margin)
    filtered = distribution[(distribution >= min_val) & (distribution <= max_val)]
    return float(np.mean(filtered)) if filtered.size else np.nan


def norm_flat(X) -> np.ndarray:
    if isinstance(X, (pd.DataFrame, pd.Series)):
        X = X.values
    return np.array(X).flatten()


def clean_shape(X, y):
    X2 = X.values if isinstance(X, (pd.DataFrame, pd.Series)) else np.array(X)
    if X2.ndim == 1:
        X2 = X2.reshape(-1, 1)
    y2 = y.values.ravel() if isinstance(y, (pd.DataFrame, pd.Series)) else np.array(y).ravel()
    return check_array(X2), check_array(y2, ensure_2d=False)


class PolyFit:
    def __init__(self, poly=None):
        self.poly = [2, 3, 4, 5] if poly is None else np.atleast_1d(poly).tolist()
        self.models = {}

    def _as_1d(self, X):
        X = np.asarray(X)
        return X.ravel() if X.ndim > 1 else X

    def fit(self, x_train, y_train, poly=None):
        if poly:
            self.poly = np.atleast_1d(poly).tolist()
        x, y = self._as_1d(x_train), self._as_1d(y_train)
        for deg in self.poly:
            self.models[deg] = np.polyfit(x, y, deg)
        return self

    def predict(self, x_test):
        x = self._as_1d(x_test)
        preds = [np.polyval(self.models[deg], x) for deg in self.poly]
        return np.mean(preds, axis=0)


class MedianModel:
    def __init__(self, samples=1000, portion=0.05, radius=0, middle=0.2):
        self.n = samples
        self.p = portion
        self.r = radius
        self.m = middle
        self.x = None
        self.y = None

    def _as_1d(self, X):
        return norm_flat(X)

    def fit(self, x_train, y_train):
        x, y = self._as_1d(x_train), self._as_1d(y_train)
        self.x, self.y = x, y
        if not self.r:
            self.r = (x.max() - x.min()) * self.p
        return self

    def _local_mean(self, xval):
        xlo, xhi = xval - self.r, xval + self.r
        mask = (self.x >= xlo) & (self.x <= xhi)
        if not np.any(mask):
            return np.nan
        return robust_mean(self.y[mask], self.m)

    def predict(self, x_test):
        return np.array([self._local_mean(x) for x in self._as_1d(x_test)])


class InterpModel:
    def __init__(self):
        self.lin_predict = None
        self.xmin = None
        self.xmax = None

    def fit(self, x_train, y_train):
        x, y = norm_flat(x_train), norm_flat(y_train)
        if x.size < 2:
            raise ValueError("At least two data points are required.")
        self.lin_predict = interp1d(x, y, kind="linear", fill_value="extrapolate")
        self.xmin, self.xmax = x.min(), x.max()
        return self

    def predict(self, x_test, kind="linear"):
        x = np.clip(norm_flat(x_test), self.xmin, self.xmax)
        return self.lin_predict(x)


def OlsFromPoints(xvals, yvals):
    model = LinearRegression()
    model.fit(np.asarray(xvals).reshape(-1, 1), np.asarray(yvals))
    return model


def GetOlsParams(ols_model):
    return ols_model.coef_[0], ols_model.intercept_


def GenInverseOLS(normal_ols_model):
    m, b = GetOlsParams(normal_ols_model)
    if m == 0:
        raise ValueError("Zero slope; inverse undefined.")
    xvals = np.linspace(-100, 100, 1000)
    yvals = (xvals - b) / m
    return OlsFromPoints(yvals, xvals)
