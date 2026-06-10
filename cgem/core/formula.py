"""SymPy-based formula parsing and safe NumPy evaluation."""

from __future__ import annotations

import ast
import re
from typing import Any

import numpy as np
import pandas as pd
from sympy import Eq, Symbol, sympify
from sympy.solvers import solve


class CGEMFormulaError(Exception):
    """Raised when a structural formula cannot be parsed or inverted."""


class FormulaEngine:
    """Parse structural formulas and evaluate them against effect columns."""

    _ALLOWED_NODES = (
        ast.Expression,
        ast.BinOp,
        ast.UnaryOp,
        ast.Add,
        ast.Sub,
        ast.Mult,
        ast.Div,
        ast.Pow,
        ast.USub,
        ast.UAdd,
        ast.Constant,
        ast.Name,
        ast.Load,
        ast.Call,
        ast.Attribute,
        ast.Tuple,
        ast.List,
    )

    def __init__(self) -> None:
        self.symbols: dict[str, Symbol] = {}

    @staticmethod
    def normalize_equation(eq_str: str) -> str:
        return eq_str.replace(" ", "").replace("==", "=").replace("~", "=")

    def get_vars(self, eq_str: str, side: str = "both") -> list[str]:
        eq_str = self.normalize_equation(eq_str)
        left, right = eq_str.split("=", 1)
        sleft, sright = sympify(left, evaluate=False), sympify(right, evaluate=False)
        if side == "both":
            atoms = list(sleft.atoms()) + list(sright.atoms())
        elif side == "right":
            atoms = list(sright.atoms())
        else:
            atoms = list(sleft.atoms())
        return sorted(str(atom) for atom in atoms if atom.is_Symbol)

    def _build_equation(self, eq_str: str) -> Eq:
        eq_str = self.normalize_equation(eq_str)
        left, right = eq_str.split("=", 1)
        sleft, sright = sympify(left, evaluate=False), sympify(right, evaluate=False)
        local_symbols: dict[str, Symbol] = {}
        for atom in list(sleft.atoms()) + list(sright.atoms()):
            name = str(atom)
            if atom.is_Symbol and name not in local_symbols:
                local_symbols[name] = Symbol(name)
        self.symbols = local_symbols
        lhs = sympify(left, locals=local_symbols, evaluate=False)
        rhs = sympify(right, locals=local_symbols, evaluate=False)
        return Eq(lhs, rhs)

    def reform(self, eq_str: str, solve_for: str) -> str:
        eq = self._build_equation(eq_str)
        solutions = solve(eq, Symbol(solve_for))
        if not solutions:
            raise CGEMFormulaError(
                f"Cannot solve formula '{eq_str}' for '{solve_for}'. "
                "Try restructuring the equation or using DirectVar / ScalarTerm terms."
            )
        solved = Eq(Symbol(solve_for), solutions[0])
        eq_str2 = str(solved)[3:-1].replace(" ", "").replace(",", " = ")
        return eq_str2

    @staticmethod
    def eq2np(expr: str) -> str:
        for a, b in (("log(", "np.log("), ("exp(", "np.exp(")):
            expr = expr.replace(a, b)
        return expr

    def evaluation_expression(
        self,
        eq_str: str,
        solve_for: str,
        term_names: list[str],
    ) -> str:
        eq_str2 = self.reform(eq_str, solve_for)
        numpy_form = self.eq2np(eq_str2.split("=", 1)[1].strip())
        for name in sorted(term_names, key=len, reverse=True):
            numpy_form = numpy_form.replace(name, f"__col__{name}__")
        return numpy_form

    def _validate_ast(self, node: ast.AST) -> None:
        if not isinstance(node, self._ALLOWED_NODES):
            raise CGEMFormulaError(f"Disallowed expression node: {type(node).__name__}")
        for child in ast.iter_child_nodes(node):
            self._validate_ast(child)

    def evaluate(
        self,
        expr_template: str,
        columns: dict[str, np.ndarray],
    ) -> np.ndarray:
        """Evaluate a pre-built expression template against column arrays."""
        expr = expr_template
        local_vars: dict[str, Any] = {"np": np}
        for name, values in columns.items():
            token = f"__col__{name}__"
            if token in expr:
                arr = np.asarray(values, dtype=float)
                expr = expr.replace(token, f"__arr_{name}")
                local_vars[f"__arr_{name}"] = arr
        tree = ast.parse(expr, mode="eval")
        self._validate_ast(tree)
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                if not (
                    isinstance(node.func, ast.Attribute)
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "np"
                ):
                    raise CGEMFormulaError("Only np.* function calls are allowed.")
        result = eval(compile(tree, "<cgem_formula>", "eval"), {"__builtins__": {}}, local_vars)
        return np.asarray(result, dtype=float)

    def evaluate_on_frame(
        self,
        eq_str: str,
        solve_for: str,
        df: pd.DataFrame,
        term_names: list[str],
        expr_template: str | None = None,
    ) -> np.ndarray:
        if expr_template is None:
            expr_template = self.evaluation_expression(eq_str, solve_for, term_names)
        columns = {name: df[name].values for name in term_names if name in df.columns}
        with np.errstate(divide="ignore", invalid="ignore"):
            return self.evaluate(expr_template, columns)
