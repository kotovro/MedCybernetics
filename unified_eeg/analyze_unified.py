#!/usr/bin/env python
"""Sanity-check and evaluate the unified EEG dataset.

Outputs:
    results/classifier_results.csv   one row per dataset/evaluation setting
    results/classifier_report.json   the same plus feature/shape metadata

The models are deliberately small (median impute + standardise + L2 logistic
regression) because the goal is to test whether the harmonised feature space
is usable, not to win a benchmark.
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=FutureWarning)

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ueeg.config import BAND_NAMES, REGION_NAMES
from ueeg.harmonize import COH_PAIRS

REL_REGION = [f"rel_{b}_{r}" for b in BAND_NAMES for r in REGION_NAMES]
GLOBAL = [f"global_rel_{b}" for b in BAND_NAMES] + [
    "theta_beta_ratio", "alpha_theta_ratio", "spectral_entropy",
]
CROSS_FEATURES = REL_REGION + GLOBAL
COH_FEATURES = [f"coh_{b}_{label}" for b in BAND_NAMES for label, _a, _b in COH_PAIRS]


def make_model():
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=5000, C=1.0, class_weight="balanced")),
    ])


def scores(y_true, y_pred, y_prob=None, labels=None):
    out = {
        "n": int(len(y_true)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", labels=labels, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
    }
    if y_prob is not None and len(np.unique(y_true)) == 2:
        try:
            out["auc"] = float(roc_auc_score(y_true, y_prob))
        except Exception:  # noqa: BLE001
            out["auc"] = np.nan
    return out


def loso(df, features, target_col="y", group_col="subject_id", labels=None):
    X = df[features].to_numpy(dtype=float)
    y = df[target_col].to_numpy()
    groups = df[group_col].to_numpy()
    logo = LeaveOneGroupOut()
    pred = np.empty_like(y, dtype=object)
    proba = np.full(len(y), np.nan)
    for tr, te in logo.split(X, y, groups):
        model = make_model()
        model.fit(X[tr], y[tr])
        pred[te] = model.predict(X[te])
        if len(model.classes_) == 2 and np.issubdtype(y.dtype, np.integer):
            proba[te] = model.predict_proba(X[te])[:, 1]
    out = scores(y, pred.astype(int) if np.issubdtype(y.dtype, np.integer) else pred,
                 proba if np.issubdtype(y.dtype, np.integer) else None, labels=labels)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="unified_eeg/results/unified_dataset.csv")
    ap.add_argument("--out", default="unified_eeg/results")
    args = ap.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.csv)
    print("rows", len(df), "cols", len(df.columns))
    print(df.groupby(["dataset", "task_family"]).size().to_string())

    # Convenience views (never overwrite the full table).
    views = out_dir / "views"
    views.mkdir(parents=True, exist_ok=True)
    core = df[df["dataset"] != "ds007955"].copy()
    core.to_csv(views / "unified_core.csv", index=False)
    ar_view = df[df["task_family"].isin(["arithmetic", "rest"]) &
                 df["dataset"].isin(["SAM40", "PROTEUS", "Shin2017B", "EEGMAT", "ds007262"])].copy()
    ar_view.to_csv(views / "arithmetic_vs_rest.csv", index=False)
    four = df[df["task_family"].isin(["arithmetic", "spatial", "verbal", "rest"])].copy()
    four.to_csv(views / "four_class.csv", index=False)
    # Primary task proposed after the first build: arithmetic vs motor.
    # Only datasets that contain BOTH classes are used so that dataset identity
    # cannot leak into the label.
    am = df[df["task_family"].isin(["arithmetic", "motor"]) &
            df["dataset"].isin(["PROTEUS", "Shin2017B"])].copy()
    am.to_csv(views / "arithmetic_vs_motor.csv", index=False)
    amr = df[df["task_family"].isin(["arithmetic", "motor", "rest"]) &
             df["dataset"].isin(["PROTEUS", "Shin2017B"])].copy()
    amr.to_csv(views / "arithmetic_motor_rest.csv", index=False)
    mr = df[df["task_family"].isin(["motor", "rest"]) &
            df["dataset"].isin(["PROTEUS", "Shin2017B"])].copy()
    mr.to_csv(views / "motor_vs_rest.csv", index=False)
    print("views:", {p.name: sum(1 for _ in open(p)) - 1 for p in views.glob("*.csv")})

    # 1) Within-dataset LOSO on arithmetic vs rest.
    res = []
    for ds in ["SAM40", "PROTEUS", "Shin2017B", "EEGMAT", "ds007262"]:
        sub = df[(df["dataset"] == ds) & (df["task_family"].isin(["arithmetic", "rest"]))].copy()
        if sub["task_family"].nunique() < 2:
            continue
        sub["y"] = (sub["task_family"] == "arithmetic").astype(int)
        s = loso(sub, CROSS_FEATURES)
        res.append({"setting": "within_dataset_loso", "dataset": ds, "task": "arithmetic_vs_rest",
                    "n_subjects": sub["subject_id"].nunique(), **s})
        print(f"within LOSO {ds:10s} arith-vs-rest: {s}")

    # 1b) Primary task: arithmetic vs motor, only datasets with both classes.
    for ds in ["PROTEUS", "Shin2017B"]:
        sub = df[(df["dataset"] == ds) & (df["task_family"].isin(["arithmetic", "motor"]))].copy()
        if sub["task_family"].nunique() < 2:
            continue
        sub["y"] = (sub["task_family"] == "arithmetic").astype(int)
        s = loso(sub, CROSS_FEATURES)
        res.append({"setting": "within_dataset_loso", "dataset": ds, "task": "arithmetic_vs_motor",
                    "n_subjects": sub["subject_id"].nunique(), **s})
        print(f"within LOSO {ds:10s} arith-vs-motor: {s}")

    # 2) Within-dataset multi-class LOSO (all families with enough data).
    for ds in ["SAM40", "PROTEUS", "Shin2017B"]:
        sub = df[df["dataset"] == ds].copy()
        # Drop families with fewer than 2 subjects (none expected here).
        sub = sub[sub.groupby("task_family")["subject_id"].transform("nunique") >= 2]
        if sub["task_family"].nunique() < 2:
            continue
        classes = sorted(sub["task_family"].unique())
        sub["y"] = sub["task_family"].map({c: i for i, c in enumerate(classes)}).astype(int)
        s = loso(sub, CROSS_FEATURES, labels=list(range(len(classes))))
        res.append({"setting": "within_dataset_multiclass_loso", "dataset": ds,
                    "task": "|".join(classes), "n_subjects": sub["subject_id"].nunique(), **s})
        print(f"within LOSO {ds:10s} {classes}: {s}")

    # 2b) Three-class arithmetic / motor / rest, within each source dataset.
    for ds in ["PROTEUS", "Shin2017B"]:
        classes = ["arithmetic", "motor", "rest"]
        sub = df[(df["dataset"] == ds) & (df["task_family"].isin(classes))].copy()
        if sub["task_family"].nunique() < 3:
            continue
        sub["y"] = sub["task_family"].map({c: i for i, c in enumerate(classes)}).astype(int)
        s = loso(sub, CROSS_FEATURES, labels=list(range(len(classes))))
        res.append({"setting": "within_dataset_multiclass_loso", "dataset": ds,
                    "task": "|".join(classes), "n_subjects": sub["subject_id"].nunique(), **s})
        print(f"within LOSO {ds:10s} {classes}: {s}")

    # 3) Leave-one-dataset-out arithmetic vs rest.
    ar = df[df["task_family"].isin(["arithmetic", "rest"]) & (df["dataset"] != "ds007955")].copy()
    ar["y"] = (ar["task_family"] == "arithmetic").astype(int)
    base_datasets = sorted(ar["dataset"].unique())
    for test_ds in base_datasets:
        test = ar[ar["dataset"] == test_ds]
        train = ar[ar["dataset"] != test_ds]
        if test["y"].nunique() < 2 or train["y"].nunique() < 2:
            continue
        model = make_model()
        model.fit(train[CROSS_FEATURES].to_numpy(float), train["y"].to_numpy())
        pred = model.predict(test[CROSS_FEATURES].to_numpy(float))
        proba = model.predict_proba(test[CROSS_FEATURES].to_numpy(float))[:, 1]
        s = scores(test["y"].to_numpy(), pred, proba)
        res.append({"setting": "leave_one_dataset_out", "dataset": test_ds,
                    "task": "arithmetic_vs_rest", "n_subjects": test["subject_id"].nunique(),
                    "train_windows": int(len(train)), **s})
        print(f"LODO test={test_ds:10s}: {s}")

    # 3b) Leave-one-dataset-out arithmetic vs motor (PROTEUS <-> Shin2017B).
    am_all = df[df["task_family"].isin(["arithmetic", "motor"]) &
                df["dataset"].isin(["PROTEUS", "Shin2017B"])].copy()
    am_all["y"] = (am_all["task_family"] == "arithmetic").astype(int)
    for test_ds in ["PROTEUS", "Shin2017B"]:
        test = am_all[am_all["dataset"] == test_ds]
        train = am_all[am_all["dataset"] != test_ds]
        if test["y"].nunique() < 2 or train["y"].nunique() < 2:
            continue
        model = make_model()
        model.fit(train[CROSS_FEATURES].to_numpy(float), train["y"].to_numpy())
        pred = model.predict(test[CROSS_FEATURES].to_numpy(float))
        proba = model.predict_proba(test[CROSS_FEATURES].to_numpy(float))[:, 1]
        s = scores(test["y"].to_numpy(), pred, proba)
        res.append({"setting": "leave_one_dataset_out", "dataset": test_ds,
                    "task": "arithmetic_vs_motor", "n_subjects": test["subject_id"].nunique(),
                    "train_windows": int(len(train)), **s})
        print(f"LODO arith-vs-motor test={test_ds:10s}: {s}")

    # 3c) Leave-one-dataset-out three-class arithmetic / motor / rest.
    classes = ["arithmetic", "motor", "rest"]
    amr_all = df[df["task_family"].isin(classes) &
                 df["dataset"].isin(["PROTEUS", "Shin2017B"])].copy()
    amr_all["y"] = amr_all["task_family"].map({c: i for i, c in enumerate(classes)}).astype(int)
    for test_ds in ["PROTEUS", "Shin2017B"]:
        test = amr_all[amr_all["dataset"] == test_ds]
        train = amr_all[amr_all["dataset"] != test_ds]
        if test["y"].nunique() < 3 or train["y"].nunique() < 3:
            continue
        model = make_model()
        model.fit(train[CROSS_FEATURES].to_numpy(float), train["y"].to_numpy())
        pred = model.predict(test[CROSS_FEATURES].to_numpy(float))
        s = scores(test["y"].to_numpy(), pred, labels=list(range(len(classes))))
        res.append({"setting": "leave_one_dataset_out_multiclass", "dataset": test_ds,
                    "task": "arithmetic|motor|rest", "n_subjects": test["subject_id"].nunique(),
                    "train_windows": int(len(train)), **s})
        print(f"LODO 3-class test={test_ds:10s}: {s}")

    # 4) Feature-set ablation: relative-only vs all features within each dataset.
    for ds in ["SAM40", "PROTEUS", "Shin2017B", "EEGMAT", "ds007262"]:
        sub = df[df["dataset"] == ds].copy()
        if ds == "ds007262":
            # arithmetic only: low vs high difficulty (median split) as a sanity check
            sub = sub.dropna(subset=["difficulty"]).copy()
            sub["y"] = (sub["difficulty"] > sub["difficulty"].median()).astype(int)
            task = "difficulty_high_vs_low"
        else:
            sub = sub[sub["task_family"].isin(["arithmetic", "rest"])].copy()
            if sub["task_family"].nunique() < 2:
                continue
            sub["y"] = (sub["task_family"] == "arithmetic").astype(int)
            task = "arithmetic_vs_rest"
        all_feats = [c for c in df.columns if c.startswith(("rel_", "logabs_", "asym_", "global_rel_",
                                                             "theta_beta", "alpha_theta", "spectral_entropy",
                                                             "total_log_power"))]
        for fname, feats in [("rel_only", CROSS_FEATURES), ("all_features", all_feats)]:
            s = loso(sub, feats)
            res.append({"setting": f"ablation_{fname}", "dataset": ds, "task": task,
                        "n_subjects": sub["subject_id"].nunique(), **s})
            print(f"ablation {ds:10s} {fname:12s} {task}: {s}")

    # 5) Connectivity / synchronisation features for arithmetic vs motor.
    am_all = df[df["task_family"].isin(["arithmetic", "motor"]) &
                df["dataset"].isin(["PROTEUS", "Shin2017B"])].copy()
    am_all["y"] = (am_all["task_family"] == "arithmetic").astype(int)
    feature_sets = [
        ("power_only", CROSS_FEATURES),
        ("connectivity_only", COH_FEATURES),
        ("power_plus_connectivity", CROSS_FEATURES + COH_FEATURES),
    ]
    for ds in ["PROTEUS", "Shin2017B"]:
        sub = am_all[am_all["dataset"] == ds]
        for fname, feats in feature_sets:
            s = loso(sub, feats)
            res.append({"setting": f"within_dataset_loso_{fname}", "dataset": ds,
                        "task": "arithmetic_vs_motor", "n_subjects": sub["subject_id"].nunique(), **s})
            print(f"connectivity LOSO {ds:10s} {fname:24s}: {s}")
    for test_ds in ["PROTEUS", "Shin2017B"]:
        test = am_all[am_all["dataset"] == test_ds]
        train = am_all[am_all["dataset"] != test_ds]
        for fname, feats in feature_sets:
            model = make_model()
            model.fit(train[feats].to_numpy(float), train["y"].to_numpy())
            pred = model.predict(test[feats].to_numpy(float))
            proba = model.predict_proba(test[feats].to_numpy(float))[:, 1]
            s = scores(test["y"].to_numpy(), pred, proba)
            res.append({"setting": f"leave_one_dataset_out_{fname}", "dataset": test_ds,
                        "task": "arithmetic_vs_motor", "n_subjects": test["subject_id"].nunique(),
                        "train_windows": int(len(train)), **s})
            print(f"connectivity LODO test={test_ds:10s} {fname:24s}: {s}")

    res_df = pd.DataFrame(res)
    res_df.to_csv(out_dir / "classifier_results.csv", index=False)
    payload = {
        "n_windows": int(len(df)),
        "n_features_total": int(len([c for c in df.columns if c not in (
            "window_id", "recording_id", "dataset", "subject", "subject_id", "session",
            "run", "task_original", "task_family", "window_start_s", "window_end_s",
            "window_sec", "fs_original", "n_channels_source", "n_channels_used", "license",
            "difficulty_band", "difficulty", "outcome", "response_accuracy",
            "dropped_samples_calc", "eyes", "new_word")])),
        "cross_dataset_features": CROSS_FEATURES,
        "results": res,
    }
    (out_dir / "classifier_report.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("\nWrote", out_dir / "classifier_results.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
