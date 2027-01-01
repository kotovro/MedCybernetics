#!/usr/bin/env python
"""Controlled SMOTE vs class-weight ablation on the unified dataset.

All resampling is fitted inside the training fold only.  Test subjects are
always real, subject-disjoint rows.  Primary task: arithmetic vs motor
(PROTEUS + Shin2017B).
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, brier_score_loss, f1_score, roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

from analyze_unified import COH_FEATURES, CROSS_FEATURES  # noqa: E402

FEATURES = CROSS_FEATURES + COH_FEATURES


def smote(X: np.ndarray, y: np.ndarray, k: int = 5, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Minimal SMOTE: interpolate minority samples between k nearest minority neighbours."""
    rng = np.random.default_rng(seed)
    classes, counts = np.unique(y, return_counts=True)
    minority = classes[np.argmin(counts)]
    majority = classes[np.argmax(counts)]
    Xmin = X[y == minority]
    n_major = int((y == majority).sum())
    n_needed = n_major - len(Xmin)
    if n_needed <= 0 or len(Xmin) < 2:
        return X, y
    kk = min(k, len(Xmin) - 1)
    nn = NearestNeighbors(n_neighbors=kk + 1).fit(Xmin)
    base_idx = rng.integers(0, len(Xmin), size=n_needed)
    synth = []
    for i in base_idx:
        neigh = nn.kneighbors(Xmin[i:i + 1], return_distance=False)[0][1:]
        j = rng.choice(neigh)
        u = rng.random()
        synth.append(Xmin[i] + u * (Xmin[j] - Xmin[i]))
    Xs = np.vstack([X, np.asarray(synth)])
    ys = np.concatenate([y, np.full(n_needed, minority, dtype=y.dtype)])
    return Xs, ys


def random_oversample(X, y, seed=42):
    rng = np.random.default_rng(seed)
    classes, counts = np.unique(y, return_counts=True)
    minority = classes[np.argmin(counts)]
    majority = classes[np.argmax(counts)]
    Xmin = X[y == minority]
    n_needed = int((y == majority).sum()) - len(Xmin)
    if n_needed <= 0:
        return X, y
    idx = rng.integers(0, len(Xmin), size=n_needed)
    return np.vstack([X, Xmin[idx]]), np.concatenate([y, np.full(n_needed, minority, dtype=y.dtype)])


def fit_eval(train, test, mode: str):
    ytr = train["y"].to_numpy()
    yte = test["y"].to_numpy()
    # Fit imputer/scaler on the training fold only.
    imp = SimpleImputer(strategy="median").fit(train[FEATURES].to_numpy(float))
    Xtr = imp.transform(train[FEATURES].to_numpy(float))
    Xte = imp.transform(test[FEATURES].to_numpy(float))
    sc = StandardScaler().fit(Xtr)
    Xtr = sc.transform(Xtr)
    Xte = sc.transform(Xte)

    class_weight = None
    if mode == "balanced":
        class_weight = "balanced"
    elif mode == "smote":
        Xtr, ytr = smote(Xtr, ytr)
    elif mode == "random_oversample":
        Xtr, ytr = random_oversample(Xtr, ytr)
    elif mode != "none":
        raise ValueError(mode)

    clf = LogisticRegression(max_iter=5000, C=1.0, class_weight=class_weight)
    clf.fit(Xtr, ytr)
    pred = clf.predict(Xte)
    prob = clf.predict_proba(Xte)[:, 1]
    return {
        "macro_f1": float(f1_score(yte, pred, average="macro")),
        "balanced_accuracy": float(balanced_accuracy_score(yte, pred)),
        "auc": float(roc_auc_score(yte, prob)),
        "brier": float(brier_score_loss(yte, prob)),
        "n_train_after": int(len(ytr)),
    }


def main() -> int:
    df = pd.read_csv("unified_eeg/results/unified_dataset.csv", low_memory=False)
    am = df[df["task_family"].isin(["arithmetic", "motor"]) &
            df["dataset"].isin(["PROTEUS", "Shin2017B"])].copy()
    am["y"] = (am["task_family"] == "arithmetic").astype(int)
    modes = ["none", "balanced", "smote", "random_oversample"]
    rows = []
    for ds in ["PROTEUS", "Shin2017B"]:
        sub = am[am["dataset"] == ds].copy()
        for mode in modes:
            all_pred = []
            for tr, te in LeaveOneGroupOut().split(sub, sub["y"], sub["subject_id"]):
                res = fit_eval(sub.iloc[tr], sub.iloc[te], mode)
                all_pred.append(res)
            agg = {k: float(np.mean([r[k] for r in all_pred])) for k in
                   ["macro_f1", "balanced_accuracy", "auc", "brier"]}
            rows.append({"setting": "LOSO", "dataset": ds, "mode": mode,
                         "n": len(sub), **agg})
            print("LOSO", ds, mode, {k: round(v, 3) for k, v in agg.items()}, flush=True)
    for test_ds in ["PROTEUS", "Shin2017B"]:
        test = am[am["dataset"] == test_ds]
        train = am[am["dataset"] != test_ds]
        for mode in modes:
            res = fit_eval(train, test, mode)
            rows.append({"setting": "LODO", "dataset": test_ds, "mode": mode,
                         "n": len(test), **{k: res[k] for k in
                                           ["macro_f1", "balanced_accuracy", "auc", "brier"]}})
            print("LODO", test_ds, mode, {k: round(v, 3) for k, v in res.items() if k != "n_train_after"}, flush=True)
    out = Path("unified_eeg/results/smote_ablation.csv")
    pd.DataFrame(rows).to_csv(out, index=False)
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
