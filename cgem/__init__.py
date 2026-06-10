"""
CGEM: Collaborative Generalized Effects Modeling.
"""

from .__version__ import __version__
from .classification import CGEMClassifier
from .core import CGEM, CGEMFormulaError, calc_r2, calc_rmse
from .terms import (
    CatEffectTerm,
    CatRegModel,
    DirectVar,
    LinearTerm,
    OLS,
    PolynomialTerm,
    PolyFit,
    ScalarTerm,
    create_term,
    register_term,
)

__all__ = [
    "__version__",
    "CGEM",
    "CGEMClassifier",
    "CGEMFormulaError",
    "CatEffectTerm",
    "CatRegModel",
    "DirectVar",
    "LinearTerm",
    "OLS",
    "PolyFit",
    "PolynomialTerm",
    "ScalarTerm",
    "calc_r2",
    "calc_rmse",
    "create_term",
    "register_term",
]
