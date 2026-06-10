# CGEM Formula Syntax

## Supported operators

- Addition, subtraction, multiplication, division, power: `+`, `-`, `*`, `/`, `**`
- Functions: `log()`, `exp()` (translated to `np.log`, `np.exp`)
- Parentheses for grouping: `(BASE_EFF + REGION_EFF) * SEASON_EFF`

## Defining a model

```python
model.define_form("REVENUE = BASE_EFF + LIN_TRAFFIC_EFF + LIN_BASKET_EFF")
```

Effect names on the right-hand side must match keys in `define_terms()`.

## DirectVar decomposition

Linear regression can be expressed as scalars × observed columns:

```python
"Y = intercept + (slope1 * A_VAR) + (slope2 * B_VAR)"
# A_VAR / B_VAR use DirectVar(); slopes use ScalarTerm()
```

## Known limitations

- SymPy must be able to invert the formula for each effect term during training.
- Bounded ratio targets on narrow intervals may be numerically unstable.
- Only `np.log` and `np.exp` function calls are allowed in evaluated expressions.
