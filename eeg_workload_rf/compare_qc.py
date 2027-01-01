#!/usr/bin/env python
"""Collect all18 / soft15 / strict13 / strict13+amplitude RF results."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

SETS = {
    "all18": "results",
    "strict13": "results/qc13",
    "strict13_amp": "results/qc13_amp",
    "soft15": "results/qc15",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="results")
    args = parser.parse_args()
    out_dir = Path(args.out)
    rows = []
    for set_name, result_dir in SETS.items():
        path = Path(result_dir) / "rf_results.csv"
        if not path.exists():
            print(f"[skip] {set_name}: {path} not found")
            continue
        df = pd.read_csv(path)
        df["subject_set"] = set_name
        rows.append(df)
    if not rows:
        raise SystemExit("No result files found")
    all_rows = pd.concat(rows, ignore_index=True)
    all_rows.to_csv(out_dir / "rf_results_by_qc.csv", index=False, float_format="%.6f")

    all_rows["_config_order"] = np.arange(len(all_rows))
    best = (
        all_rows.sort_values(
            ["subject_set", "dataset", "cv", "f1_macro_mean", "_config_order"],
            ascending=[True, True, True, False, True],
            kind="mergesort",
        )
        .drop_duplicates(["subject_set", "dataset", "cv"], keep="first")
        .drop(columns=["_config_order"])
    )
    best = best.sort_values(["dataset", "cv", "subject_set"])
    best.to_csv(out_dir / "rf_best_by_qc.csv", index=False, float_format="%.6f")
    cols = [
        "subject_set",
        "dataset",
        "cv",
        "config",
        "n_samples",
        "n_subjects",
        "f1_macro_mean",
        "f1_macro_std",
        "f1_macro_pooled",
        "f1_weighted_pooled",
        "accuracy_pooled",
        "balanced_accuracy_pooled",
    ]
    print(best[cols].to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
