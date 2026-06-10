import numpy as np
import pytest

from cgem.terms import (
    CatEffectTerm,
    CatRegModel,
    DirectVar,
    LinearTerm,
    PolynomialTerm,
    ScalarTerm,
    create_term,
)
from cgem.terms.helpers import MedianModel, PolyFit, robust_mean


def test_scalar_term():
    m = ScalarTerm()
    m.fit([], y=[1.0, 3.0])
    np.testing.assert_allclose(m.predict([0, 0]), [2.0, 2.0])


def test_direct_var():
    m = DirectVar()
    m.fit([1, 2], [0, 0])
    np.testing.assert_allclose(m.predict([5.0, 7.0]), [5.0, 7.0])


def test_cat_reg_model():
    X = ["a", "b", "a", "b"]
    y = [1.0, 3.0, 1.5, 2.5]
    m = CatRegModel()
    m.fit(X, y)
    preds = m.predict(["a", "b"])
    assert len(preds) == 2


def test_cat_effect_term():
    X = ["a", "b", "a"]
    y = [2.0, 4.0, 2.0]
    m = CatEffectTerm()
    m.fit(X, y)
    preds = m.predict(["a", "b"])
    assert preds[0] == pytest.approx(2.0)
    assert preds[1] == pytest.approx(4.0)


def test_create_term_registry():
    m = create_term("OLS()")
    assert isinstance(m, LinearTerm) or m.__class__.__name__ == "LinearRegression"


def test_polynomial_term():
    x = np.linspace(0, 5, 20)
    y = 2 + 0.5 * x + 0.1 * x ** 2
    m = PolynomialTerm(degree=2)
    m.fit(x.reshape(-1, 1), y)
    preds = m.predict(x.reshape(-1, 1))
    assert np.corrcoef(y, preds)[0, 1] > 0.99


def test_robust_mean():
    assert robust_mean([1, 2, 3, 100]) < 10


def test_median_model_uses_robust_mean():
    x = np.linspace(0, 10, 50)
    y = x + np.random.default_rng(0).normal(0, 0.1, 50)
    m = MedianModel(samples=20, radius=1.0)
    m.fit(x, y)
    preds = m.predict([5.0])
    assert not np.isnan(preds[0])


def test_polyfit_registry():
    m = create_term("PolyFit()")
    assert isinstance(m, PolyFit)
