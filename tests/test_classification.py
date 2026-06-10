import numpy as np
import pandas as pd

from cgem import CGEMClassifier


def test_binary_classifier():
    rng = np.random.default_rng(1)
    n = 400
    x = rng.normal(0, 1, n)
    logits = 0.5 + 1.2 * x
    p = 1 / (1 + np.exp(-logits))
    y = (rng.random(n) < p).astype(int)
    df = pd.DataFrame({"X": x, "Y": y})
    train, test = df.iloc[:300], df.iloc[300:]

    clf = CGEMClassifier()
    clf.load_df(train)
    clf.define_form("Y = INTERCEPT + LIN_X")
    clf.define_terms(
        {
            "INTERCEPT": {"model": "ScalarTerm()", "xvars": [""], "ival": 0.5, "lr": 0.2},
            "LIN_X": {"model": "OLS()", "xvars": ["X"], "ival": 0.5, "lr": 0.1},
        }
    )
    clf.fit(20, early_stopping=False)
    proba = clf.predict_proba(test)
    assert proba.shape == (len(test), 2)
    assert np.all((proba >= 0) & (proba <= 1))
    preds = clf.predict(test)
    assert set(np.unique(preds)).issubset({0, 1})
    report = clf.classification_report(test, test["Y"])
    assert report["accuracy"] > 0.5
