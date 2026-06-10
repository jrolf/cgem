import numpy as np
import pandas as pd
import pytest

from cgem.core.formula import CGEMFormulaError, FormulaEngine


def test_get_vars_multiplicative():
    fe = FormulaEngine()
    assert fe.get_vars("TGT = A * B", side="right") == ["A", "B"]


def test_reform_multiplicative():
    fe = FormulaEngine()
    result = fe.reform("TGT = A * B", "A")
    assert "A" in result and "=" in result


def test_evaluate_on_frame():
    fe = FormulaEngine()
    df = pd.DataFrame({"A": [2.0, 4.0], "B": [3.0, 5.0], "TGT": [6.0, 20.0]})
    expr = fe.evaluation_expression("TGT = A * B", "TGT", ["A", "B", "TGT"])
    out = fe.evaluate_on_frame("TGT = A * B", "TGT", df, ["A", "B", "TGT"], expr)
    np.testing.assert_allclose(out, [6.0, 20.0])


def test_reform_ratio():
    fe = FormulaEngine()
    result = fe.reform("Y = NUM / DEN", "NUM")
    assert "NUM" in result
