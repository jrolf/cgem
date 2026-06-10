#!/usr/bin/env python3
"""
Generate all CGEM evaluation datasets.

Usage:
    python evals/generate_all.py
    python evals/generate_all.py --seed 123 --n-train 6000 --n-test 1500
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running as `python evals/generate_all.py` from repo root.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evals.scenarios import SCENARIOS  # noqa: E402
from evals.scenarios.common import (  # noqa: E402
    DEFAULT_N_TEST,
    DEFAULT_N_TRAIN,
    DEFAULT_SEED,
    save_scenario,
    write_manifest,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate CGEM evaluation CSV datasets.")
    parser.add_argument("--n-train", type=int, default=DEFAULT_N_TRAIN)
    parser.add_argument("--n-test", type=int, default=DEFAULT_N_TEST)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "data",
        help="Root directory for generated CSV files",
    )
    args = parser.parse_args()

    if args.n_train + args.n_test > 10000:
        parser.error("n_train + n_test must not exceed 10,000 observations.")

    manifest_entries = []
    for module in SCENARIOS:
        train, test, metadata = module.generate(
            n_train=args.n_train,
            n_test=args.n_test,
            seed=args.seed,
        )
        out_dir = save_scenario(module.SCENARIO_ID, train, test, metadata, args.output)
        manifest_entries.append(
            {
                "scenario_id": module.SCENARIO_ID,
                "scenario_name": module.SCENARIO_NAME,
                "target_column": metadata["target_column"],
                "structure_type": metadata["structure_type"],
                "suggested_cgem_formula": metadata["suggested_cgem_formula"],
                "train_rows": len(train),
                "test_rows": len(test),
                "data_dir": str(out_dir.relative_to(args.output.parent)),
            }
        )
        print(f"✓ {module.SCENARIO_ID}: {len(train)} train + {len(test)} test -> {out_dir}")

    manifest_path = write_manifest(manifest_entries, args.output)
    print(f"\nManifest written to {manifest_path}")
    print(f"Generated {len(SCENARIOS)} scenarios ({args.n_train + args.n_test} rows each).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
