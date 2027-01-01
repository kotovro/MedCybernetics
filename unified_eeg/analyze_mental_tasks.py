#!/usr/bin/env python
"""Sanity-check the arithmetic-vs-imagery mental-task dataset.

The primary evaluation is subject-disjoint LOSO inside SAM 40, the only source
with both classes in the same people.  The pooled result is reported too, but
it is *not* a clean benchmark: arithmetic also comes from ds007262 and imagery
also comes from the visual-imagery dataset, so dataset identity can leak into
the label.
"""
from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=FutureWarning)

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from analyze_unified import COH_FEATURES, CROSS_FEATURES


def make_model():
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=5000, C=1.0, class_weight="balanced")),
    ])


def metrics(y_true, y_pred, y_prob=None):
    out = {
        "n_windows": int(len(y_true)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
    }
    if y_prob is not None and len(np.unique(y_true)) == 2:
        try:
            out["auc"] = float(roc_auc_score(y_true, y_prob))
        except Exception:  # noqa: BLE001
            out["auc"] = np.nan
    return out


def loso(df, features):
    X = df[features].to_numpy(dtype=float)
    y = df["y"].to_numpy(dtype=int)
    groups = df["subject_id"].to_numpy()
    pred = np.empty_like(y)
    prob = np.full(len(y), np.nan)
    for tr, te in LeaveOneGroupOut().split(X, y, groups):
        model = make_model()
        model.fit(X[tr], y[tr])
        pred[te] = model.predict(X[te])
        if len(model.classes_) == 2:
            prob[te] = model.predict_proba(X[te])[:, 1]
    return metrics(y, pred, prob)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="unified_eeg/results/mental_tasks/unified_dataset.csv")
    ap.add_argument("--out", default="unified_eeg/results/mental_tasks")
    args = ap.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.csv)
    df["y"] = (df["task_family"] == "arithmetic").astype(int)
    print("rows", len(df), "subjects", df["subject_id"].nunique())
    print(df.groupby(["dataset", "task_family"])["subject_id"].nunique().to_string())

    feature_sets = {
        "power": CROSS_FEATURES,
        "connectivity": COH_FEATURES,
        "power_plus_connectivity": CROSS_FEATURES + COH_FEATURES,
    }
    results = []
    sam = df[df["dataset"] == "SAM40"].copy()
    for fname, feats in feature_sets.items():
        s = loso(sam, feats)
        results.append({"setting": "within_sam40_loso", "features": fname,
                        "n_subjects": int(sam["subject_id"].nunique()), **s})
        print(f"SAM40 LOSO {fname:24s}: {s}")
        s = loso(df, feats)
        results.append({"setting": "pooled_loso", "features": fname,
                        "n_subjects": int(df["subject_id"].nunique()), **s})
        print(f"pooled LOSO {fname:24s}: {s}")

    # Leave-one-dataset-out.  Test sets ds007262 / VisualImagery are
    # single-class, so only recall of that class is meaningful; SAM40 has both.
    for fname, feats in feature_sets.items():
        for test_ds in ["SAM40", "ds007262", "VisualImagery"]:
            test = df[df["dataset"] == test_ds]
            train = df[df["dataset"] != test_ds]
            model = make_model()
            model.fit(train[feats].to_numpy(float), train["y"].to_numpy())
            pred = model.predict(test[feats].to_numpy(float))
            prob = model.predict_proba(test[feats].to_numpy(float))[:, 1] if len(model.classes_) == 2 else None
            if test["y"].nunique() == 2:
                s = metrics(test["y"].to_numpy(), pred, prob)
            else:
                s = {"n_windows": int(len(test)),
                     "expected_class_recall": float(recall_score(test["y"], pred, zero_division=0)),
                     "predicted_arithmetic_rate": float(np.mean(pred))}
            results.append({"setting": "leave_one_dataset_out", "features": fname,
                            "test_dataset": test_ds, "n_subjects": int(test["subject_id"].nunique()),
                            **s})
            print(f"LODO {test_ds:14s} {fname:24s}: {s}")

    res = pd.DataFrame(results)
    res.to_csv(out_dir / "mental_tasks_results.csv", index=False)
    payload = {
        "n_windows": int(len(df)),
        "n_subjects": int(df["subject_id"].nunique()),
        "class_subject_counts": {k: int(v) for k, v in df.groupby("task_family")["subject_id"].nunique().items()},
        "n_features": int(len([c for c in df.columns if c.startswith(("rel_", "logabs_", "asym_", "global_rel_", "coh_"))])) ,
        "results": results,
        "note": "pooled/LODO results are confounded with dataset identity; within-SAM40 is the clean contrast.",
    }
    (out_dir / "mental_tasks_report.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("wrote", out_dir / "mental_tasks_results.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
