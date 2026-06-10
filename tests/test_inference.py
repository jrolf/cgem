import numpy as np
import pandas as pd

from cgem import CGEM


def _linear_df(n=200):
    rng = np.random.default_rng(0)
    x1 = rng.normal(0, 1, n)
    x2 = rng.normal(0, 1, n)
    y = 3 + 2 * x1 + 1.5 * x2 + rng.normal(0, 0.2, n)
    return pd.DataFrame({"X1": x1, "X2": x2, "Y": y})


def _fit_linear_model(df):
    tparams = {
        "B0": {"model": "ScalarTerm()", "xvars": [""], "ival": 0, "lr": 0.3},
        "B1": {"model": "ScalarTerm()", "xvars": [""], "ival": 1, "lr": 0.3},
        "B2": {"model": "ScalarTerm()", "xvars": [""], "ival": 1, "lr": 0.3},
        "V1": {"model": "DirectVar()", "xvars": ["X1"], "ival": 0},
        "V2": {"model": "DirectVar()", "xvars": ["X2"], "ival": 0},
    }
    model = CGEM()
    model.load_df(df)
    model.define_form("Y = B0 + (B1 * V1) + (B2 * V2)")
    model.define_terms(tparams)
    model.fit(25, early_stopping=False)
    return model


def test_marginal_effects_shape():
    df = _linear_df()
    model = _fit_linear_model(df)
    me = model.marginal_effects(df.iloc[:20], features=["X1", "X2"])
    assert me.shape == (20, 2)
    assert "X1" in me.columns


def test_average_marginal_effects():
    df = _linear_df()
    model = _fit_linear_model(df)
    avg = model.average_marginal_effects(df)
    assert avg["X1"] > 0
    assert len(avg) == 2


def test_marginal_effects_ci():
    df = _linear_df(120)
    model = _fit_linear_model(df)
    ci = model.marginal_effects_ci(
        df.iloc[:15], features=["X1"], n_bootstrap=5, random_state=0
    )
    assert ("X1", "lower") in ci.columns
    assert ("X1", "upper") in ci.columns
    assert np.all(ci[("X1", "lower")] <= ci[("X1", "upper")])
