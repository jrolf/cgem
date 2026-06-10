"""Classification wrapper around CGEM (binary targets)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .core.cgem import CGEM
from .core.metrics import calc_r2


class CGEMClassifier:
    """
    Binary classification facade over :class:`CGEM`.

    Uses the same structural formula and collaborative learning loop as regression
    CGEM; adds probability calibration and classification metrics without
    modifying the core fit algorithm.
    """

    def __init__(self) -> None:
        self.model = CGEM()
        self.classes_: np.ndarray | None = None
        self.threshold: float = 0.5
        self._pred_min: float = 0.0
        self._pred_max: float = 1.0

    def load_df(self, df: pd.DataFrame) -> "CGEMClassifier":
        self.model.load_df(df)
        return self

    def define_form(self, formula: str) -> "CGEMClassifier":
        self.model.define_form(formula)
        return self

    def define_terms(self, terms_params: dict) -> "CGEMClassifier":
        self.model.define_terms(terms_params)
        return self

    def fit(self, n_epochs: int = 50, verbose: bool = False, **fit_kwargs) -> "CGEMClassifier":
        assert self.model.df1 is not None and self.model.YVar is not None
        y = self.model.df1[self.model.YVar].values
        self.classes_ = np.unique(y)
        if len(self.classes_) != 2:
            raise ValueError(
                f"CGEMClassifier supports binary targets only; got {self.classes_}"
            )
        self.model.fit(n_epochs=n_epochs, verbose=verbose, **fit_kwargs)
        train_preds = np.asarray(self.model.predict(self.model.df1), dtype=float)
        self._pred_min = float(np.min(train_preds))
        self._pred_max = float(np.max(train_preds))
        if np.isclose(self._pred_max, self._pred_min):
            self._pred_max = self._pred_min + 1.0
        return self

    def _raw_predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.asarray(self.model.predict(X), dtype=float)

    def _to_proba_positive(self, raw: np.ndarray) -> np.ndarray:
        scaled = (raw - self._pred_min) / (self._pred_max - self._pred_min)
        return np.clip(scaled, 0.0, 1.0)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Return class probabilities with shape (n_samples, 2)."""
        p1 = self._to_proba_positive(self._raw_predict(X))
        p0 = 1.0 - p1
        return np.column_stack([p0, p1])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        p1 = self.predict_proba(X)[:, 1]
        labels = (p1 >= self.threshold).astype(int)
        if self.classes_ is not None:
            return np.where(labels == 1, self.classes_[1], self.classes_[0])
        return labels

    def calc_accuracy(self, actual, predictions) -> float:
        actual = np.asarray(actual)
        predictions = np.asarray(predictions)
        return float(np.mean(actual == predictions))

    def calc_roc_auc(self, actual, proba_positive) -> float:
        try:
            from sklearn.metrics import roc_auc_score
        except ImportError as exc:
            raise ImportError("roc_auc_score requires scikit-learn.") from exc
        return float(roc_auc_score(actual, proba_positive))

    def classification_report(self, X: pd.DataFrame, y_true) -> dict:
        preds = self.predict(X)
        proba = self.predict_proba(X)[:, 1]
        y_true = np.asarray(y_true)
        out = {
            "accuracy": self.calc_accuracy(y_true, preds),
            "r2_regression_view": calc_r2(y_true.astype(float), self._raw_predict(X)),
        }
        try:
            out["roc_auc"] = self.calc_roc_auc(y_true, proba)
        except ValueError:
            out["roc_auc"] = None
        return out

    # Delegate diagnostics
    def summary(self) -> str:
        return self.model.summary()

    def convergence_report(self) -> dict:
        return self.model.convergence_report()

    def plot_convergence(self, **kwargs):
        return self.model.plot_convergence(**kwargs)

    def marginal_effects(self, df: pd.DataFrame, **kwargs):
        return self.model.marginal_effects(df, **kwargs)
