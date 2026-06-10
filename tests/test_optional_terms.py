import importlib.util
import numpy as np
import pytest

from cgem.terms import create_term
from cgem.terms.optional_terms import GAMTerm, LogisticTerm, RandomForestTerm, XGBoostTerm


def test_random_forest_term():
    rng = np.random.default_rng(0)
    x = rng.normal(0, 1, 80)
    y = 2 * x + rng.normal(0, 0.1, 80)
    m = RandomForestTerm(n_estimators=10, random_state=0)
    m.fit(x.reshape(-1, 1), y)
    preds = m.predict(x[:5].reshape(-1, 1))
    assert len(preds) == 5


@pytest.mark.skipif(
    importlib.util.find_spec("xgboost") is None,
    reason="xgboost not installed",
)
def test_xgboost_term_registry():
    m = create_term("XGBoostTerm(n_estimators=10)")
    assert isinstance(m, XGBoostTerm)
    x = np.linspace(0, 1, 50).reshape(-1, 1)
    y = 2 * x.ravel()
    m.fit(x, y)
    assert m.predict(x[:3]).shape == (3,)


@pytest.mark.skipif(
    importlib.util.find_spec("pygam") is None,
    reason="pygam not installed",
)
def test_gam_term():
    x = np.linspace(0, 5, 60)
    y = np.sin(x) + np.random.default_rng(0).normal(0, 0.05, 60)
    m = GAMTerm(n_splines=8)
    m.fit(x, y)
    preds = m.predict([1.0, 2.0])
    assert len(preds) == 2


@pytest.mark.skipif(
    importlib.util.find_spec("statsmodels") is None,
    reason="statsmodels not installed",
)
def test_statsmodels_ols_term():
    m = create_term("StatsmodelsOLSTerm()")
    x = np.linspace(0, 1, 40).reshape(-1, 1)
    y = 1 + 3 * x.ravel()
    m.fit(x, y)
    assert m.predict(x[:2]).shape == (2,)


def test_logistic_term():
    rng = np.random.default_rng(0)
    x = rng.normal(0, 1, 100).reshape(-1, 1)
    y = (x.ravel() + rng.normal(0, 0.5, 100) > 0).astype(int)
    m = LogisticTerm(max_iter=200)
    m.fit(x, y)
    p = m.predict(x[:5])
    assert np.all((p >= 0) & (p <= 1))
