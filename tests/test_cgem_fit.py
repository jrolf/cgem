import numpy as np
import pandas as pd

from cgem import CGEM


def _mult_data(n=500):
    rng = np.random.default_rng(0)
    a = rng.normal(10, 2, n)
    b = rng.normal(12, 2, n)
    cats = rng.choice(list("ABCD"), n)
    cat_eff = {"A": 0.8, "B": 1.0, "C": 1.2, "D": 1.4}
    ce = np.array([cat_eff[c] for c in cats])
    noise = rng.uniform(0.85, 1.15, n)
    tgt = (20 + a + 1.5 * b) * ce * noise
    return pd.DataFrame({"REG_A": a, "REG_B": b, "CAT": cats, "TGT": tgt})


def test_multiplicative_fit_predict():
    df = _mult_data()
    train, test = df.iloc[:400], df.iloc[400:]
    tparams = {
        "SEG": {"model": "CatRegModel()", "xvars": ["CAT"], "ival": 1, "lr": 0.1},
        "LIN": {"model": "OLS()", "xvars": ["REG_A", "REG_B"], "ival": 10, "lr": 0.1},
    }
    model = CGEM()
    model.load_df(train)
    model.define_form("TGT = SEG * LIN")
    model.define_terms(tparams)
    model.fit(20, verbose=False, early_stopping=False)
    preds = model.predict(test)
    r2 = model.calc_r2(test["TGT"].values, preds)
    assert r2 > 0.3
    report = model.convergence_report()
    assert report["fitted"]
    assert len(model.summary()) > 0


def test_additive_directvar_decomposition():
    rng = np.random.default_rng(1)
    n = 400
    a = rng.normal(0, 2, n)
    b = rng.normal(0, 1, n)
    y = 4 + 3 * a + 2 * b + rng.normal(0, 0.5, n)
    df = pd.DataFrame({"A": a, "B": b, "Y": y})
    train, test = df.iloc[:300], df.iloc[300:]
    tparams = {
        "intercept": {"model": "ScalarTerm()", "xvars": [""], "ival": 0, "lr": 0.3},
        "slope1": {"model": "ScalarTerm()", "xvars": [""], "ival": 1, "lr": 0.3},
        "slope2": {"model": "ScalarTerm()", "xvars": [""], "ival": 1, "lr": 0.3},
        "A_VAR": {"model": "DirectVar()", "xvars": ["A"], "ival": 0},
        "B_VAR": {"model": "DirectVar()", "xvars": ["B"], "ival": 0},
    }
    model = CGEM()
    model.load_df(train)
    model.define_form("Y = intercept + (slope1 * A_VAR) + (slope2 * B_VAR)")
    model.define_terms(tparams)
    model.fit(30, verbose=False, early_stopping=False)
    preds = model.predict(test)
    r2 = model.calc_r2(test["Y"].values, preds)
    assert r2 > 0.5


def test_effect_frame():
    df = _mult_data(200)
    tparams = {
        "SEG": {"model": "CatRegModel()", "xvars": ["CAT"], "ival": 1},
        "LIN": {"model": "OLS()", "xvars": ["REG_A", "REG_B"], "ival": 10},
    }
    model = CGEM()
    model.load_df(df)
    model.define_form("TGT = SEG * LIN")
    model.define_terms(tparams)
    model.fit(10, early_stopping=False)
    effects = model.effect_frame(df)
    assert "SEG" in effects.columns and "LIN" in effects.columns
