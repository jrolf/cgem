"""Term model registry and safe instantiation."""

from __future__ import annotations

import ast
from typing import Any

from sklearn.linear_model import LinearRegression

from .base import (
    CatEffectTerm,
    CatRegModel,
    DirectVar,
    LinearTerm,
    PolynomialTerm,
    ScalarTerm,
)
from .helpers import InterpModel, MedianModel, PolyFit

# Backward-compatible alias used throughout examples
OLS = LinearRegression

_BUILTIN_REGISTRY: dict[str, type] = {
    "DirectVar": DirectVar,
    "ScalarTerm": ScalarTerm,
    "CatRegModel": CatRegModel,
    "CatEffectTerm": CatEffectTerm,
    "LinearTerm": LinearTerm,
    "PolynomialTerm": PolynomialTerm,
    "OLS": LinearRegression,
    "PolyFit": PolyFit,
    "MedianModel": MedianModel,
    "InterpModel": InterpModel,
}

_OPTIONAL_REGISTRY: dict[str, type] = {}


def register_term(name: str, cls: type) -> None:
    """Register a custom effect term class."""
    _BUILTIN_REGISTRY[name] = cls


def _load_optional_terms() -> None:
    if _OPTIONAL_REGISTRY:
        return
    try:
        from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor
        from sklearn.neural_network import MLPRegressor

        _OPTIONAL_REGISTRY.update(
            {
                "ETR": ExtraTreesRegressor,
                "GBR": GradientBoostingRegressor,
                "MLP": MLPRegressor,
            }
        )
    except ImportError:
        pass
    try:
        from xgboost import XGBRegressor

        _OPTIONAL_REGISTRY["XGR"] = XGBRegressor
    except ImportError:
        pass

    # First-class wrapper terms (lazy import inside class if deps missing)
    from .optional_terms import (
        GAMTerm,
        LogisticTerm,
        RandomForestTerm,
        StatsmodelsOLSTerm,
        XGBoostTerm,
    )

    _OPTIONAL_REGISTRY.update(
        {
            "XGBoostTerm": XGBoostTerm,
            "RandomForestTerm": RandomForestTerm,
            "GAMTerm": GAMTerm,
            "StatsmodelsOLSTerm": StatsmodelsOLSTerm,
            "LogisticTerm": LogisticTerm,
            "LogReg": LogisticTerm,
        }
    )


def get_registry() -> dict[str, type]:
    _load_optional_terms()
    return {**_BUILTIN_REGISTRY, **_OPTIONAL_REGISTRY}


def _parse_call(spec: str) -> tuple[str, dict[str, Any]]:
    spec = spec.strip()
    if not spec:
        raise ValueError("Empty model specification.")
    tree = ast.parse(spec, mode="eval")
    if not isinstance(tree.body, ast.Call):
        if isinstance(tree.body, ast.Name):
            return tree.body.id, {}
        raise ValueError(f"Model spec must be a call expression, got: {spec!r}")
    func = tree.body.func
    if not isinstance(func, ast.Name):
        raise ValueError(f"Unsupported model constructor in: {spec!r}")
    kwargs: dict[str, Any] = {}
    for kw in tree.body.keywords:
        if kw.arg is None:
            raise ValueError(f"Unsupported positional args in: {spec!r}")
        kwargs[kw.arg] = ast.literal_eval(kw.value)
    return func.id, kwargs


def model_spec_name(model_spec: str | dict) -> str:
    if isinstance(model_spec, dict):
        return str(model_spec.get("class", model_spec.get("model", "")))
    return _parse_call(model_spec)[0]


def is_direct_var(model_spec: str | dict) -> bool:
    return model_spec_name(model_spec) == "DirectVar"


def create_term(model_spec: str | dict):
    """
    Instantiate an effect term from a registry spec.

    Supports:
      - 'OLS()'
      - 'OLS(fit_intercept=False)'
      - {'class': 'CatRegModel', 'kwargs': {}}
    """
    if isinstance(model_spec, dict):
        name = str(model_spec.get("class", model_spec.get("model")))
        kwargs = dict(model_spec.get("kwargs", {}))
    else:
        name, kwargs = _parse_call(model_spec)

    registry = get_registry()
    if name not in registry:
        raise ValueError(
            f"Unknown term model {name!r}. Registered: {sorted(registry)}"
        )
    return registry[name](**kwargs)


def resolve_model_spec(term_config: dict) -> str | dict:
    """Return model spec from a tparams term entry."""
    if "class" in term_config:
        return term_config
    if "model" in term_config:
        model = term_config["model"]
        if isinstance(model, dict):
            return model
        return str(model)
    raise KeyError("Term config requires 'model' or 'class'.")


