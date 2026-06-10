import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd

from cgem import CGEM


def test_plot_convergence():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"A": rng.normal(0, 1, 100), "B": rng.normal(0, 1, 100)})
    df["Y"] = 2 * df["A"] + df["B"]
    tparams = {
        "LA": {"model": "OLS()", "xvars": ["A"], "ival": 1},
        "LB": {"model": "OLS()", "xvars": ["B"], "ival": 1},
    }
    model = CGEM()
    model.load_df(df)
    model.define_form("Y = LA + LB")
    model.define_terms(tparams)
    model.fit(8, early_stopping=False)
    ax = model.plot_convergence()
    assert ax is not None
