"""CGEM evaluation scenario generators."""

from . import (
    s01_linear_additive,
    s02_multiplicative_segment,
    s03_ratio_efficiency,
    s04_log_elasticity,
    s05_nested_sum_product,
    s06_dual_categorical,
    s07_treatment_engagement,
    s08_quadratic_growth,
    s09_supply_chain,
    s10_marketing_attribution,
)

SCENARIOS = [
    s01_linear_additive,
    s02_multiplicative_segment,
    s03_ratio_efficiency,
    s04_log_elasticity,
    s05_nested_sum_product,
    s06_dual_categorical,
    s07_treatment_engagement,
    s08_quadratic_growth,
    s09_supply_chain,
    s10_marketing_attribution,
]

__all__ = [m.SCENARIO_ID for m in SCENARIOS]
