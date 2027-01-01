#!/usr/bin/env python
"""Within-subject arithmetic-vs-mirror experiment on SAM 40.

Protocol:
  * 6 s windows, 1 s step inside each 25 s SAM 40 run (20 windows/run);
  * 14 Ivanitsky channels, 5-20 Hz, band power + pairwise cross-correlation;
  * one classifier per subject, 3 folds = leave-one-run-out (runs 01..03);
    both tasks share the held-out run, so train/test never overlap in time or
    in run;
  * the same folds and feature matrix for RandomForest, RBF-SVM and logistic
    regression.
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")

from build_unified import load_recording
from ueeg import datasets, harmonize
from ueeg.ivanitsky_classifiers import LinearSystemClassifier, PatternAssociator
from ueeg.ivanitsky_features import compute_recording_features, feature_names


def make_models() -> dict[str, Pipeline]:
    return {
        "random_forest": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("clf", RandomForestClassifier(
                n_estimators=600, criterion="entropy", max_features="log2",
                min_samples_leaf=1, class_weight="balanced_subsample",
                random_state=42, n_jobs=-1,
            )),
        ]),
        "svm_rbf": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", SVC(kernel="rbf", C=1.0, gamma="scale",
                        class_weight="balanced", probability=True, random_state=42)),
        ]),
        "logistic": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=5000, C=1.0, class_weight="balanced")),
        ]),
        "ivanitsky_pattern_associator": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", PatternAssociator(lr=0.01, epochs=1000, random_state=42)),
        ]),
        "ivanitsky_linear_system": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", LinearSystemClassifier()),
        ]),
    }


def build_table(window_sec: float, step_sec: float) -> pd.DataFrame:
    recs = datasets.sam40_recordings(tasks=("arithmetic", "mirror"))
    names = feature_names()
    rows: list[dict] = []
    n_samp = int(round(window_sec * 128.0))
    for ri, rec in enumerate(recs):
        channels, fs, data = load_recording(rec)
        data = harmonize.resample_to_target(data, fs)
        max_start = (data.shape[1] - n_samp) / 128.0
        starts = np.arange(0.0, max_start + 1e-9, step_sec)
        feats = compute_recording_features(data, channels, 128.0, starts.tolist(),
                                           window_sec=window_sec)
        if len(feats) != len(starts):
            # A window can be dropped only if it crosses the edge; keep the
            # start list aligned explicitly for the rows we actually got.
            starts = starts[:len(feats)]
        for start, feat in zip(starts, feats):
            row = {
                "subject_id": rec.subject,
                "task": rec.meta.get("task", rec.session),
                "run": rec.run,
                "window_start_s": round(float(start), 3),
                "window_end_s": round(float(start + window_sec), 3),
                "window_sec": window_sec,
                "y": 1 if rec.meta.get("task", rec.session) == "arithmetic" else 0,
            }
            row.update(feat)
            rows.append(row)
        if (ri + 1) % 40 == 0:
            print(f"  loaded {ri + 1}/{len(recs)} recordings, {len(rows)} windows", flush=True)
    df = pd.DataFrame(rows)
    missing = [c for c in names if c not in df.columns]
    if missing:
        raise RuntimeError(f"missing features: {missing[:10]}")
    return df


def run_within_subject(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    feature_cols = feature_names()
    models = make_models()
    pred_rows: list[dict] = []
    for subj, sub in df.groupby("subject_id", sort=True):
        runs = sorted(sub["run"].astype(str).unique())
        for fold_idx, test_run in enumerate(runs):
            test = sub[sub["run"].astype(str) == test_run]
            train = sub[sub["run"].astype(str) != test_run]
            for model_name, model in models.items():
                Xtr = train[feature_cols].apply(pd.to_numeric, errors="coerce").to_numpy(float)
                Xte = test[feature_cols].apply(pd.to_numeric, errors="coerce").to_numpy(float)
                model.fit(Xtr, train["y"].to_numpy(dtype=int))
                pred = model.predict(Xte)
                prob = model.predict_proba(Xte)[:, list(model.classes_).index(1)]
                for (_, row), p, pr in zip(test.iterrows(), pred, prob):
                    pred_rows.append({
                        "subject_id": subj,
                        "classifier": model_name,
                        "fold": fold_idx + 1,
                        "test_run": test_run,
                        "task": row["task"],
                        "window_start_s": row["window_start_s"],
                        "y_true": int(row["y"]),
                        "y_pred": int(p),
                        "prob_arithmetic": float(pr),
                    })
        if (list(df["subject_id"].unique()).index(subj) + 1) % 10 == 0:
            print(f"  classified {subj}", flush=True)
    return pd.DataFrame(pred_rows)


def metrics(y_true, y_pred, prob=None) -> dict:
    out = {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
    }
    if prob is not None and len(np.unique(y_true)) == 2:
        try:
            out["auc"] = float(roc_auc_score(y_true, prob))
        except ValueError:
            out["auc"] = np.nan
    return out


def summarize(pred: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    per_subject = []
    for (subj, clf), g in pred.groupby(["subject_id", "classifier"]):
        m = metrics(g["y_true"], g["y_pred"], g["prob_arithmetic"])
        per_subject.append({"subject_id": subj, "classifier": clf, **m})
    per_subject_df = pd.DataFrame(per_subject)
    rows = []
    for clf, g in pred.groupby("classifier"):
        s = per_subject_df[per_subject_df["classifier"] == clf]
        pooled = metrics(g["y_true"], g["y_pred"], g["prob_arithmetic"])
        rows.append({
            "classifier": clf,
            "n_subjects": int(s["subject_id"].nunique()),
            "accuracy_mean": float(s["accuracy"].mean()),
            "accuracy_std": float(s["accuracy"].std(ddof=1)),
            "macro_f1_mean": float(s["macro_f1"].mean()),
            "macro_f1_std": float(s["macro_f1"].std(ddof=1)),
            "balanced_accuracy_mean": float(s["balanced_accuracy"].mean()),
            "auc_mean": float(s["auc"].mean()),
            "accuracy_pooled": pooled["accuracy"],
            "macro_f1_pooled": pooled["macro_f1"],
            "balanced_accuracy_pooled": pooled["balanced_accuracy"],
            "auc_pooled": pooled.get("auc", np.nan),
        })
    return pd.DataFrame(rows), per_subject_df


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--window-sec", type=float, default=6.0)
    ap.add_argument("--step-sec", type=float, default=1.0)
    ap.add_argument("--out", default="unified_eeg/results/within_subject_sam40")
    args = ap.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print(f"building windows: window={args.window_sec}s step={args.step_sec}s", flush=True)
    df = build_table(args.window_sec, args.step_sec)
    print(f"table: rows={len(df)} subjects={df['subject_id'].nunique()} "
          f"features={len(feature_names())} windows_per_subject={df.groupby('subject_id').size().describe()['mean']:.1f}",
          flush=True)
    df.to_csv(out_dir / "features.csv", index=False)
    pred = run_within_subject(df)
    pred.to_csv(out_dir / "predictions.csv", index=False)
    summary, per_subject = summarize(pred)
    summary.to_csv(out_dir / "results.csv", index=False)
    per_subject.to_csv(out_dir / "per_subject_results.csv", index=False)
    report = {
        "protocol": {
            "dataset": "SAM40",
            "task_contrast": "arithmetic vs mirror-image recognition",
            "window_sec": args.window_sec,
            "step_sec": args.step_sec,
            "features": "14 Ivanitsky channels, 5-20 Hz; log band power + pairwise zero-lag Pearson cross-correlation",
            "n_features": len(feature_names()),
            "cv": "within-subject leave-one-run-out (3 folds per subject); both tasks share the held-out run",
            "classifiers": ["random_forest", "svm_rbf", "logistic",
                            "ivanitsky_pattern_associator", "ivanitsky_linear_system"],
            "rf": {"n_estimators": 600, "criterion": "entropy", "max_features": "log2",
                   "class_weight": "balanced_subsample"},
            "svm": {"kernel": "rbf", "C": 1.0, "gamma": "scale", "class_weight": "balanced"},
            "logistic": {"C": 1.0, "class_weight": "balanced"},
        },
        "n_windows": int(len(df)),
        "n_subjects": int(df["subject_id"].nunique()),
        "summary": summary.to_dict(orient="records"),
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False),
                                         encoding="utf-8")
    print(summary.to_string(index=False))
    print(f"wrote {out_dir}; elapsed {time.time()-t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
