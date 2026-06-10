#!/usr/bin/env python3
"""
Run CGEM evaluation benchmark across all scenarios and write baseline report.

Usage (from repo root):
    python evals/run_benchmark.py
    python evals/run_benchmark.py --report-id baseline_2026-06-10
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cgem import CGEM  # noqa: E402
from evals.scenario_specs import SCENARIO_SPECS, get_specs  # noqa: E402

EVALS_ROOT = Path(__file__).resolve().parent
DATA_ROOT = EVALS_ROOT / "data"
REPORTS_ROOT = EVALS_ROOT / "reports"


def _is_valid_score(r2: float, rmse: float, preds: np.ndarray) -> bool:
    if not np.isfinite(r2) or not np.isfinite(rmse):
        return False
    if np.any(~np.isfinite(preds)):
        return False
    if r2 < -10:
        return False
    return True


def _epoch_curve(model: CGEM, target: np.ndarray) -> list[dict]:
    curve = []
    for log in model.epoch_logs:
        # Re-evaluate full TDF at end of epoch isn't stored; use last term rsq2 as proxy
        rsq_vals = [m["rsq2"] for m in log["models"].values()]
        rmse_vals = [m["rmse2"] for m in log["models"].values()]
        curve.append(
            {
                "epoch": log["epoch"],
                "mean_term_rsq2": float(np.mean(rsq_vals)) if rsq_vals else None,
                "mean_term_rmse2": float(np.mean(rmse_vals)) if rmse_vals else None,
            }
        )
    return curve


def fit_and_score(
    train: pd.DataFrame,
    test: pd.DataFrame,
    target: str,
    formula: str,
    tparams_config: dict,
    n_epochs: int,
) -> dict:
    model = CGEM()
    model.load_df(train)
    model.define_form(formula)
    model.define_terms(tparams_config)
    with contextlib.redirect_stdout(io.StringIO()):
        model.fit(n_epochs, verbose=False, early_stopping=False)

    train_preds = np.asarray(model.predict(train), dtype=float)
    test_preds = np.asarray(model.predict(test), dtype=float)
    y_train = train[target].values.astype(float)
    y_test = test[target].values.astype(float)

    r2_train = float(model.calc_r2(y_train, train_preds))
    r2_test = float(model.calc_r2(y_test, test_preds))
    rmse_train = float(model.calc_rmse(y_train, train_preds))
    rmse_test = float(model.calc_rmse(y_test, test_preds))

    # Naive baseline: predict training mean
    mean_baseline = float(np.mean(y_train))
    rmse_naive = float(np.sqrt(np.mean((y_test - mean_baseline) ** 2)))
    r2_naive = float(model.calc_r2(y_test, np.full_like(y_test, mean_baseline)))

    return {
        "r2_train": r2_train,
        "r2_test": r2_test,
        "rmse_train": rmse_train,
        "rmse_test": rmse_test,
        "r2_naive_test": r2_naive,
        "rmse_naive_test": rmse_naive,
        "n_epochs": n_epochs,
        "n_epochs_fitted": len(model.epoch_logs),
        "train_pred_min": float(train_preds.min()),
        "train_pred_max": float(train_preds.max()),
        "test_pred_min": float(test_preds.min()),
        "test_pred_max": float(test_preds.max()),
        "epoch_curve": _epoch_curve(model, y_train),
        "valid": _is_valid_score(r2_test, rmse_test, test_preds),
    }


def select_best_candidate(
    scenario_id: str,
    train: pd.DataFrame,
    test: pd.DataFrame,
    target: str,
) -> dict:
    candidates = get_specs(scenario_id)
    attempts = []
    best = None

    for cand in candidates:
        record = {
            "candidate_name": cand["name"],
            "formula": cand["formula"],
            "n_epochs": cand["n_epochs"],
            "tparams": cand["tparams"],
            "status": "ok",
            "error": None,
        }
        try:
            scores = fit_and_score(
                train,
                test,
                target,
                cand["formula"],
                cand["tparams"],
                cand["n_epochs"],
            )
            record.update(scores)
        except Exception as exc:
            record["status"] = "error"
            record["error"] = traceback.format_exc()
            record["valid"] = False
            attempts.append(record)
            continue

        attempts.append(record)
        if record["valid"] and (best is None or record["r2_train"] > best["r2_train"]):
            best = record

    if best is None:
        raise RuntimeError(
            f"All {len(candidates)} candidate configs failed for {scenario_id}"
        )

    return {"selected": best, "attempts": attempts}


def load_scenario(scenario_id: str) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    root = DATA_ROOT / scenario_id
    train = pd.read_csv(root / "train.csv")
    test = pd.read_csv(root / "test.csv")
    with open(root / "metadata.json", encoding="utf-8") as fh:
        metadata = json.load(fh)
    return train, test, metadata


def render_markdown_report(report: dict) -> str:
    lines = [
        f"# CGEM Evaluation Report: {report['report_id']}",
        "",
        f"- **Generated:** {report['generated_at']}",
        f"- **CGEM version:** {report['cgem_version']}",
        f"- **Python:** {report['python_version']}",
        f"- **Scenarios:** {report['n_scenarios']}",
        "",
        "## Summary",
        "",
        "| Scenario | Structure | Test R² | Test RMSE | Train R² | Config | Status |",
        "|----------|-----------|--------:|----------:|---------:|--------|--------|",
    ]

    for r in report["results"]:
        sel = r["selected"]
        status = "OK" if sel.get("valid") else "WARN"
        lines.append(
            f"| {r['scenario_id']} | {r.get('structure_type', '')} "
            f"| {sel.get('r2_test', float('nan')):.4f} "
            f"| {sel.get('rmse_test', float('nan')):.4f} "
            f"| {sel.get('r2_train', float('nan')):.4f} "
            f"| {sel.get('candidate_name', '')} | {status} |"
        )

    lines.extend(["", "## Per-Scenario Details", ""])
    for r in report["results"]:
        sel = r["selected"]
        lines.extend(
            [
                f"### {r['scenario_id']} — {r['scenario_name']}",
                "",
                f"**Target:** `{r['target_column']}`  ",
                f"**Selected formula:** `{sel['formula']}`  ",
                f"**Candidate:** `{sel['candidate_name']}` ({sel['n_epochs']} epochs)  ",
                f"**Test R²:** {sel['r2_test']:.6f} (naive baseline: {sel['r2_naive_test']:.6f})  ",
                f"**Test RMSE:** {sel['rmse_test']:.6f} (naive: {sel['rmse_naive_test']:.6f})  ",
                "",
            ]
        )
        if r.get("replacement_note"):
            lines.append(f"*{r['replacement_note']}*")
            lines.append("")
        if len(r["attempts"]) > 1:
            lines.append("<details><summary>All candidate attempts</summary>")
            lines.append("")
            lines.append("| Candidate | Valid | Train R² | Test R² | Test RMSE |")
            lines.append("|-----------|-------|--------:|--------:|----------:|")
            for a in r["attempts"]:
                lines.append(
                    f"| {a['candidate_name']} | {a.get('valid', False)} "
                    f"| {a.get('r2_train', float('nan')):.4f} "
                    f"| {a.get('r2_test', float('nan')):.4f} "
                    f"| {a.get('rmse_test', float('nan')):.4f} |"
                )
            lines.append("")
            lines.append("</details>")
            lines.append("")

    lines.extend(
        [
            "## Interpretation Notes",
            "",
            "- Datasets include unobserved latent shocks; holdout R² above 0.95 indicates",
            "  insufficient noise, not a modeling success.",
            "- **s08** uses an intentionally misspecified linear formula; moderate R² is expected.",
            "- **s09** DGP was replaced with a triple-factor energy scenario after the original",
            "  bounded fill-rate structure failed to converge with the current CGEM implementation.",
            "- Selection criterion: among valid candidates, highest **training R²** (no test leakage).",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run CGEM eval benchmark.")
    parser.add_argument(
        "--report-id",
        default=None,
        help="Report identifier (default: baseline_YYYY-MM-DD)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPORTS_ROOT,
        help="Directory for report output",
    )
    args = parser.parse_args()

    report_id = args.report_id or f"baseline_{datetime.now(timezone.utc).strftime('%Y-%m-%d')}"
    args.output_dir.mkdir(parents=True, exist_ok=True)

    import cgem

    scenario_ids = sorted(SCENARIO_SPECS.keys())
    results = []

    for scenario_id in scenario_ids:
        print(f"Evaluating {scenario_id}...")
        train, test, metadata = load_scenario(scenario_id)
        target = metadata["target_column"]
        outcome = select_best_candidate(scenario_id, train, test, target)
        sel = outcome["selected"]
        print(
            f"  -> {sel['candidate_name']}: test_r2={sel['r2_test']:.4f} "
            f"test_rmse={sel['rmse_test']:.4f}"
        )
        results.append(
            {
                "scenario_id": scenario_id,
                "scenario_name": metadata.get("scenario_name", scenario_id),
                "structure_type": metadata.get("structure_type"),
                "target_column": target,
                "replacement_note": metadata.get("replacement_note"),
                "dgp_equation": metadata.get("dgp_equation"),
                "selected": {
                    k: sel[k]
                    for k in sel
                    if k not in ("tparams", "epoch_curve")
                },
                "selected_tparams": sel["tparams"],
                "selected_formula": sel["formula"],
                "attempts": [
                    {k: v for k, v in a.items() if k != "tparams"}
                    for a in outcome["attempts"]
                ],
            }
        )

    report = {
        "report_id": report_id,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "cgem_version": getattr(cgem, "__version__", "unknown"),
        "python_version": sys.version.split()[0],
        "n_scenarios": len(results),
        "selection_policy": "best_train_r2_among_valid_candidates",
        "results": results,
        "aggregate": {
            "mean_test_r2": float(np.mean([r["selected"]["r2_test"] for r in results])),
            "median_test_r2": float(np.median([r["selected"]["r2_test"] for r in results])),
            "min_test_r2": float(np.min([r["selected"]["r2_test"] for r in results])),
            "max_test_r2": float(np.max([r["selected"]["r2_test"] for r in results])),
        },
    }

    json_path = args.output_dir / f"{report_id}.json"
    md_path = args.output_dir / f"{report_id}.md"
    baselines_path = args.output_dir / "baselines.json"

    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, sort_keys=True)

    with open(md_path, "w", encoding="utf-8") as fh:
        fh.write(render_markdown_report(report))

    # Compact baselines file for CI regression checks
    baselines = {
        "report_id": report_id,
        "generated_at": report["generated_at"],
        "thresholds_note": (
            "Regressions: holdout R² must not drop more than 0.05 vs baseline. "
            "Improvements above baseline are welcome."
        ),
        "scenarios": {
            r["scenario_id"]: {
                "test_r2": r["selected"]["r2_test"],
                "test_rmse": r["selected"]["rmse_test"],
                "formula": r["selected_formula"],
                "candidate": r["selected"]["candidate_name"],
            }
            for r in results
        },
    }
    with open(baselines_path, "w", encoding="utf-8") as fh:
        json.dump(baselines, fh, indent=2, sort_keys=True)

    print(f"\nReport JSON: {json_path}")
    print(f"Report MD:   {md_path}")
    print(f"Baselines:   {baselines_path}")
    print(f"Mean test R²: {report['aggregate']['mean_test_r2']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
