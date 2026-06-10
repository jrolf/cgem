"""CGEM: Collaborative Generalized Effects Modeling."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

import numpy as np
import pandas as pd

from ..terms.base import ScalarTerm
from ..terms.registry import (
    create_term,
    is_direct_var,
    model_spec_name,
    resolve_model_spec,
)
from .formula import CGEMFormulaError, FormulaEngine
from .metrics import calc_r2, calc_rmse


class CGEM:
    """Collaborative Generalized Effects Model."""

    DEFAULT_TERM_LR = 0.1
    TERM_LR_DEFAULTS = {
        "ScalarTerm": 0.3,
        "DirectVar": 0.1,
        "CatRegModel": 0.1,
        "CatEffectTerm": 0.1,
        "OLS": 0.1,
        "LinearTerm": 0.1,
        "PolynomialTerm": 0.1,
    }

    def __init__(self) -> None:
        self.df1: pd.DataFrame | None = None
        self.YVar: str | None = None
        self.TermList: list[str] | None = None
        self.TrueForm: str | None = None
        self.tparams: dict | None = None
        self.target_ival: float | None = None
        self.epoch_logs: list[dict] = []
        self.formula_engine = FormulaEngine()
        self._expr_cache: dict[str, str] = {}
        self.TermLR: dict[str, float] = {}
        self.FunctionalTerms: list[str] = []
        self.DirectVarTerms: list[str] = []
        self.TDF: pd.DataFrame | None = None
        self.train_len: int = 0
        self._fit_verbose = False
        self._stopped_early = False
        self.formula: str | None = None

    def load_df(self, df: pd.DataFrame) -> "CGEM":
        self.df1 = df.copy()
        self.train_len = len(df)
        return self

    def define_form(self, formula: str = "TGT_Z = CAT_D_EFF * LIN_REG_EFF") -> "CGEM":
        self.formula = formula
        self.YVar = self.formula_engine.get_vars(formula, side="left")[0]
        self.TrueForm = self.formula_engine.reform(formula, self.YVar)
        self.TermList = self.formula_engine.get_vars(formula, side="right")
        self._expr_cache = {}
        self.TermLR = {term: self.DEFAULT_TERM_LR for term in self.TermList}
        return self

    def define_terms(self, terms_params: dict) -> "CGEM":
        self.tparams = dict(terms_params)
        if self.df1 is not None and self.YVar is not None:
            self.target_ival = float(self.df1[self.YVar].mean())
        return self

    def _term_names(self) -> list[str]:
        assert self.TermList is not None and self.YVar is not None
        return self.TermList + [self.YVar]

    def _learning_rate(self, term: str) -> float:
        assert self.tparams is not None
        if "lr" in self.tparams[term]:
            return float(self.tparams[term]["lr"])
        name = model_spec_name(resolve_model_spec(self.tparams[term]))
        return self.TERM_LR_DEFAULTS.get(name, self.DEFAULT_TERM_LR)

    def _evaluation(
        self,
        eq_str: str,
        solve_for: str,
        df: pd.DataFrame,
        expr_template: str | None = None,
    ) -> np.ndarray:
        cache_key = f"{eq_str}|{solve_for}"
        if expr_template is None:
            if cache_key not in self._expr_cache:
                self._expr_cache[cache_key] = self.formula_engine.evaluation_expression(
                    eq_str, solve_for, self._term_names()
                )
            expr_template = self._expr_cache[cache_key]
        return self.formula_engine.evaluate_on_frame(
            eq_str,
            solve_for,
            df,
            self._term_names(),
            expr_template=expr_template,
        )

    def _partition_terms(self) -> None:
        assert self.TermList is not None and self.tparams is not None
        self.FunctionalTerms = [
            t
            for t in self.TermList
            if not is_direct_var(resolve_model_spec(self.tparams[t]))
        ]
        self.DirectVarTerms = [
            t
            for t in self.TermList
            if is_direct_var(resolve_model_spec(self.tparams[t]))
        ]

    def initialize_tdf(self) -> None:
        assert self.df1 is not None and self.tparams is not None
        assert self.TrueForm is not None and self.TermList is not None and self.YVar is not None

        self.RDF = self.df1.copy()
        for term in self.TermList:
            spec = resolve_model_spec(self.tparams[term])
            if is_direct_var(spec):
                var = self.tparams[term]["xvars"][0]
                self.RDF[term] = self.df1[var].values
            else:
                self.RDF[term] = self.tparams[term].get("ival", 1.0)

        term_vals: dict[str, list[float]] = {}
        for term in self.TermList:
            if term == self.YVar:
                continue
            if is_direct_var(resolve_model_spec(self.tparams[term])):
                continue
            rdf = self.RDF[[self.YVar] + self.TermList].copy()
            try:
                implied = self._evaluation(self.TrueForm, term, rdf)
                term_vals[term] = implied.tolist()
            except CGEMFormulaError:
                ival = self.tparams[term].get("ival", 1.0)
                term_vals[term] = [ival] * self.train_len

        for term, values in term_vals.items():
            self.RDF[term] = values

        self.TDF = self.RDF[[self.YVar] + self.TermList].copy()

    def fit(
        self,
        n_epochs: int = 50,
        verbose: bool = False,
        patience: int = 5,
        min_delta: float = 1e-4,
        early_stopping: bool = True,
    ) -> "CGEM":
        if self.df1 is None or self.tparams is None or self.TrueForm is None:
            raise RuntimeError("Call load_df(), define_form(), and define_terms() first.")

        self._fit_verbose = verbose
        self._stopped_early = False
        self.epoch_logs = []
        self.initialize_tdf()
        self._partition_terms()

        true_vals = self.TDF[self.YVar].values
        best_rmse = float("inf")
        epochs_without_improve = 0
        prev_rmse = None
        oscillation_count = 0

        for epoch_num in range(1, n_epochs + 1):
            if verbose:
                print(f"\n{'#' * 50}\nLearning Epoch: {epoch_num}")

            yhat1 = self._evaluation(self.TrueForm, self.YVar, self.TDF)
            rmse1 = calc_rmse(true_vals, yhat1)
            rsq1 = calc_r2(true_vals, yhat1)

            model_log: dict[str, Any] = {}
            new_effects: dict[str, np.ndarray] = {}

            for term in self.FunctionalTerms:
                lr = self._learning_rate(term)
                self.TermLR[term] = lr

                term_tdf1 = self.TDF[[self.YVar] + self.TermList].copy()
                term_tdf2 = term_tdf1.copy()
                old_effects = term_tdf1[term].values

                implied_effects = self._evaluation(self.TrueForm, term, term_tdf1)
                xvars = [v for v in self.tparams[term]["xvars"] if v]
                X = self.df1[xvars].values if xvars else np.ones((self.train_len, 1))
                model = create_term(resolve_model_spec(self.tparams[term]))
                model.fit(X, implied_effects)
                new_effects_arr = np.asarray(model.predict(X), dtype=float)

                # Adaptive LR: reduce if term update increases global RMSE
                term_tdf2[term] = new_effects_arr
                trial_rmse = calc_rmse(
                    true_vals, self._evaluation(self.TrueForm, self.YVar, term_tdf2)
                )
                effective_lr = lr * 0.5 if trial_rmse > rmse1 else lr

                deltas = new_effects_arr - old_effects
                learned = old_effects + (effective_lr * deltas)
                new_effects[term] = learned

                term_tdf2[term] = learned
                rmse2 = calc_rmse(
                    true_vals, self._evaluation(self.TrueForm, self.YVar, term_tdf2)
                )
                rsq2 = calc_r2(true_vals, self._evaluation(self.TrueForm, self.YVar, term_tdf2))

                model_log[term] = {
                    "m_str": resolve_model_spec(self.tparams[term]),
                    "xvars": self.tparams[term]["xvars"],
                    "model": model,
                    "LRate": effective_lr,
                    "rmse1": rmse1,
                    "rmse2": rmse2,
                    "rsq1": rsq1,
                    "rsq2": rsq2,
                }

            for term, values in new_effects.items():
                self.TDF[term] = values

            epoch_rmse = calc_rmse(
                true_vals, self._evaluation(self.TrueForm, self.YVar, self.TDF)
            )
            epoch_rsq = calc_r2(
                true_vals, self._evaluation(self.TrueForm, self.YVar, self.TDF)
            )

            self.epoch_logs.append(
                {
                    "epoch": epoch_num,
                    "rmse": epoch_rmse,
                    "rsq": epoch_rsq,
                    "models": model_log,
                }
            )

            if verbose:
                print(f"{'-' * 50}\nRMSE: {epoch_rmse}\nR²: {epoch_rsq}\n{'-' * 50}")

            if early_stopping:
                if best_rmse - epoch_rmse > min_delta:
                    best_rmse = epoch_rmse
                    epochs_without_improve = 0
                else:
                    epochs_without_improve += 1

                if prev_rmse is not None and (epoch_rmse - prev_rmse) * (prev_rmse - best_rmse) < 0:
                    oscillation_count += 1
                prev_rmse = epoch_rmse

                if epochs_without_improve >= patience:
                    self._stopped_early = True
                    if verbose:
                        print(f"Early stopping at epoch {epoch_num} (patience={patience}).")
                    break
                if oscillation_count >= patience:
                    self._stopped_early = True
                    if verbose:
                        print(f"Stopped at epoch {epoch_num} due to oscillation.")
                    break

        if self._fit_verbose:
            n = len(self.epoch_logs)
            print(f"CGEM model fitting complete. ({n} epochs)")

        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if not self.epoch_logs:
            raise RuntimeError("Model has not been fit.")
        assert self.tparams is not None and self.TrueForm is not None and self.YVar is not None

        pdf = X.copy()
        last_log = self.epoch_logs[-1]
        pred_len = len(X)

        for term in self.DirectVarTerms:
            var = self.tparams[term]["xvars"][0]
            pdf[term] = X[var].values

        for term in self.FunctionalTerms:
            if term == self.YVar:
                continue
            fitted = deepcopy(last_log["models"][term]["model"])
            if isinstance(fitted, ScalarTerm):
                pdf[term] = fitted.scalar
                continue
            xvars = [v for v in self.tparams[term]["xvars"] if v]
            X2 = X[xvars].values if xvars else np.ones((pred_len, 1))
            pdf[term] = np.asarray(fitted.predict(X2), dtype=float)

        for term in self.TermList:
            if term not in pdf.columns:
                pdf[term] = self.tparams[term].get("ival", 1.0)

        return self._evaluation(self.TrueForm, self.YVar, pdf)

    def calc_r2(self, actual, predictions) -> float:
        return calc_r2(actual, predictions)

    def calc_rmse(self, actual, predictions) -> float:
        return calc_rmse(actual, predictions)

    def convergence_report(self) -> dict:
        if not self.epoch_logs:
            return {"fitted": False}
        rmses = [e["rmse"] for e in self.epoch_logs]
        rsqs = [e["rsq"] for e in self.epoch_logs]
        return {
            "fitted": True,
            "epochs_run": len(self.epoch_logs),
            "stopped_early": self._stopped_early,
            "final_rmse": rmses[-1],
            "final_rsq": rsqs[-1],
            "best_rmse": min(rmses),
            "best_rsq": max(rsqs),
            "rmse_history": rmses,
            "rsq_history": rsqs,
        }

    def effect_frame(self, df: pd.DataFrame | None = None) -> pd.DataFrame:
        """Return per-row learned effect values for the given dataframe."""
        if not self.epoch_logs:
            raise RuntimeError("Model has not been fit.")
        data = df if df is not None else self.df1
        assert data is not None and self.tparams is not None

        frame = data.copy()
        last_log = self.epoch_logs[-1]
        for term in self.DirectVarTerms:
            var = self.tparams[term]["xvars"][0]
            frame[term] = data[var].values
        for term in self.FunctionalTerms:
            if term == self.YVar:
                continue
            fitted = last_log["models"][term]["model"]
            if hasattr(fitted, "scalar"):
                frame[term] = fitted.scalar
                continue
            xvars = [v for v in self.tparams[term]["xvars"] if v]
            X2 = data[xvars].values if xvars else np.ones((len(data), 1))
            frame[term] = np.asarray(fitted.predict(X2), dtype=float)
        return frame[[c for c in self.TermList if c in frame.columns]]

    def summary(self) -> str:
        if not self.epoch_logs:
            return "CGEM model (not fitted)"
        report = self.convergence_report()
        lines = [
            "CGEM Model Summary",
            "==================",
            f"Target: {self.YVar}",
            f"Formula: {self.TrueForm}",
            f"Epochs: {report['epochs_run']} (early stop: {report['stopped_early']})",
            f"Final R²: {report['final_rsq']:.6f}",
            f"Final RMSE: {report['final_rmse']:.6f}",
            "",
            "Terms:",
        ]
        last = self.epoch_logs[-1]["models"]
        for term, info in last.items():
            lines.append(
                f"  - {term}: {info['m_str']}  xvars={info['xvars']}  lr={info['LRate']:.4f}"
            )
        return "\n".join(lines)

    # Backward-compatible helpers delegating to FormulaEngine
    def reform(self, eq_str1="y=m*x+b", solve_for="x"):
        return self.formula_engine.reform(eq_str1, solve_for)

    def get_vars(self, eq_str1="y=m*x+b", side="both"):
        return self.formula_engine.get_vars(eq_str1, side)

    def evaluation(self, eq_str1="y=m*x+b", solve_for="x", dfname="df1", tvars=None):
        tvars = tvars or []
        df = self.TDF if dfname.endswith("TDF") else getattr(self, "PDF", self.TDF)
        return self._evaluation(eq_str1, solve_for, df)

    def plot_convergence(self, **kwargs):
        """Plot epoch RMSE / R² curves (requires matplotlib)."""
        from .plotting import plot_convergence

        return plot_convergence(self, **kwargs)

    def marginal_effects(self, df: pd.DataFrame, features=None, epsilon: float = 1e-4):
        """Numerical ∂ŷ/∂x_j for each feature via finite differences."""
        from .inference import marginal_effects

        return marginal_effects(self, df, features=features, epsilon=epsilon)

    def marginal_effects_ci(
        self,
        df: pd.DataFrame,
        features=None,
        n_bootstrap: int = 50,
        alpha: float = 0.05,
        random_state: int = 42,
        epsilon: float = 1e-4,
    ):
        """Bootstrap confidence intervals for marginal effects."""
        from .inference import marginal_effects_ci

        return marginal_effects_ci(
            self,
            df,
            features=features,
            n_bootstrap=n_bootstrap,
            alpha=alpha,
            random_state=random_state,
            epsilon=epsilon,
        )

    def average_marginal_effects(self, df=None, features=None, epsilon: float = 1e-4):
        """Mean marginal effect per feature."""
        from .inference import average_marginal_effects

        return average_marginal_effects(self, df=df, features=features, epsilon=epsilon)
