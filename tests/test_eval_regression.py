"""Regression gate: holdout R² must not drop >0.05 vs baselines (improvements OK)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
BASELINES = REPO / "evals" / "reports" / "baselines.json"
TOLERANCE = 0.05


@pytest.mark.integration
def test_eval_battery_no_regression():
    if not BASELINES.exists():
        pytest.skip("baselines.json not found; run evals/run_benchmark.py first")

    from evals.run_benchmark import load_scenario, select_best_candidate

    with open(BASELINES, encoding="utf-8") as fh:
        baselines = json.load(fh)

    failures = []
    for scenario_id, base in baselines["scenarios"].items():
        train, test, meta = load_scenario(scenario_id)
        outcome = select_best_candidate(scenario_id, train, test, meta["target_column"])
        r2 = outcome["selected"]["r2_test"]
        base_r2 = base["test_r2"]
        if r2 < base_r2 - TOLERANCE:
            failures.append(
                f"{scenario_id}: R²={r2:.4f} dropped >{TOLERANCE} below baseline {base_r2:.4f}"
            )

    assert not failures, "\n".join(failures)
