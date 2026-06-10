"""Optional third-party effect terms (lazy imports)."""

from __future__ import annotations

import numpy as np

from .base import EffectTerm, norm_flat


class _SklearnRegressorTerm(EffectTerm):
    """Thin wrapper around a sklearn regressor class."""

    _estimator_cls = None

    def __init__(self, **kwargs) -> None:
        if self._estimator_cls is None:
            raise NotImplementedError
        self.model = self._estimator_cls(**kwargs)

    def fit(self, X, y) -> "_SklearnRegressorTerm":
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        self.model.fit(X, y)
        return self

    def predict(self, X) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        return np.asarray(self.model.predict(X), dtype=float)


class XGBoostTerm(_SklearnRegressorTerm):
    """XGBoost regressor as a CGEM effect term."""

    def __init__(self, **kwargs) -> None:
        try:
            from xgboost import XGBRegressor
        except ImportError as exc:
            raise ImportError(
                "XGBoostTerm requires xgboost. Install with: pip install 'cgem[ml]'"
            ) from exc
        self.model = XGBRegressor(**kwargs)

    def fit(self, X, y) -> "XGBoostTerm":
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        self.model.fit(X, y)
        return self

    def predict(self, X) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        return np.asarray(self.model.predict(X), dtype=float)


class RandomForestTerm(_SklearnRegressorTerm):
    def __init__(self, **kwargs) -> None:
        from sklearn.ensemble import ExtraTreesRegressor

        self.model = ExtraTreesRegressor(**kwargs)


class GAMTerm(EffectTerm):
    """pyGAM spline term for univariate smooth effects."""

    def __init__(self, n_splines: int = 12, spline_order: int = 3) -> None:
        self.n_splines = n_splines
        self.spline_order = spline_order
        self._gam = None

    def fit(self, X, y) -> "GAMTerm":
        try:
            from pygam import LinearGAM, s
        except ImportError as exc:
            raise ImportError(
                "GAMTerm requires pygam. Install with: pip install 'cgem[gam]'"
            ) from exc
        x = norm_flat(X).reshape(-1, 1)
        self._gam = LinearGAM(
            s(0, n_splines=self.n_splines, spline_order=self.spline_order)
        ).fit(x, np.asarray(y, dtype=float))
        return self

    def predict(self, X) -> np.ndarray:
        if self._gam is None:
            raise RuntimeError("GAMTerm has not been fit.")
        x = norm_flat(X).reshape(-1, 1)
        return np.asarray(self._gam.predict(x), dtype=float)


class StatsmodelsOLSTerm(EffectTerm):
    """OLS via statsmodels (useful when statsmodels inference on sub-terms is needed)."""

    def __init__(self, add_constant: bool = True) -> None:
        self.add_constant = add_constant
        self.result = None
        self._exog_names = None

    def fit(self, X, y) -> "StatsmodelsOLSTerm":
        try:
            import statsmodels.api as sm
        except ImportError as exc:
            raise ImportError(
                "StatsmodelsOLSTerm requires statsmodels. "
                "Install with: pip install 'cgem[full]'"
            ) from exc
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        if self.add_constant:
            X = sm.add_constant(X, has_constant="add")
        self.result = sm.OLS(np.asarray(y, dtype=float), X).fit()
        return self

    def predict(self, X) -> np.ndarray:
        if self.result is None:
            raise RuntimeError("StatsmodelsOLSTerm has not been fit.")
        import statsmodels.api as sm

        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        if self.add_constant:
            X = sm.add_constant(X, has_constant="add")
        return np.asarray(self.result.predict(X), dtype=float)

    def summary(self) -> str:
        if self.result is None:
            return "Not fitted"
        return str(self.result.summary())


class LogisticTerm(EffectTerm):
    """Logistic regression term for binary effect targets (classification blocks)."""

    def __init__(self, **kwargs) -> None:
        from sklearn.linear_model import LogisticRegression

        self.model = LogisticRegression(**kwargs)

    def fit(self, X, y) -> "LogisticTerm":
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        self.model.fit(X, np.asarray(y))
        return self

    def predict(self, X) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        return np.asarray(self.model.predict_proba(X)[:, 1], dtype=float)
