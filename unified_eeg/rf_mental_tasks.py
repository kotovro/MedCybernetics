#!/usr/bin/env python
"""RandomForest parameter sweep for the arithmetic-vs-imagery table.

Follows the convention of ``eeg_workload_rf``: an imputer fitted inside each
fold, a scikit-learn RandomForest, and subject-disjoint validation.  The main
sweep uses 5-fold StratifiedGroupKFold; the top configs are additionally
checked with leave-one-subject-out (LOSO).

Two views are evaluated:
  * ``sam40``  -- the clean paired contrast (40 subjects, both classes);
  * ``pooled`` -- all 80 subjects, where dataset identity is confounded with
                  the label (reported for completeness, not as a clean score).
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             roc_auc_score)
from sklearn.model_selection import LeaveOneGroupOut, StratifiedGroupKFold
from sklearn.pipeline import Pipeline

from ueeg import harmonize


@dataclass(frozen=True)
class RFConfig:
    name: str
    criterion: str = "gini"
    max_features: str | int | float | None = "sqrt"
    min_samples_leaf: int = 1
    min_samples_split: int = 2
    max_depth: int | None = None
    class_weight: str | None = None
    bootstrap: bool = True
    n_estimators: int = 300
    random_state: int = 42

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def config_label(criterion: str, max_features: str | int | float | None,
                 min_samples_leaf: int, class_weight: str | None,
                 suffix: str = "") -> str:
    mf = "all" if max_features is None else str(max_features).replace(".", "")
    cw = "none" if class_weight is None else class_weight.replace("_", "")
    return f"{criterion}_{mf}_l{min_samples_leaf}_{cw}{suffix}"


def make_configs() -> list[RFConfig]:
    configs: list[RFConfig] = []
    for criterion in ("gini", "entropy"):
        for max_features in ("sqrt", "log2", 0.2, None):
            for min_samples_leaf in (1, 5):
                for class_weight in (None, "balanced_subsample"):
                    configs.append(RFConfig(
                        name=config_label(criterion, max_features, min_samples_leaf, class_weight),
                        criterion=criterion, max_features=max_features,
                        min_samples_leaf=min_samples_leaf, class_weight=class_weight,
                    ))
    extras = [
        dict(criterion="gini", max_features="sqrt", min_samples_leaf=1,
             class_weight="balanced_subsample", max_depth=10, suffix="_d10"),
        dict(criterion="gini", max_features="sqrt", min_samples_leaf=1,
             class_weight="balanced_subsample", max_depth=20, suffix="_d20"),
        dict(criterion="entropy", max_features="sqrt", min_samples_leaf=1,
             class_weight="balanced_subsample", max_depth=10, suffix="_d10"),
        dict(criterion="gini", max_features="sqrt", min_samples_leaf=2,
             class_weight="balanced_subsample", suffix="_l2"),
        dict(criterion="gini", max_features="sqrt", min_samples_leaf=10,
             class_weight="balanced_subsample", suffix="_l10"),
        dict(criterion="gini", max_features="sqrt", min_samples_leaf=1,
             class_weight="balanced_subsample", min_samples_split=5, suffix="_s5"),
        dict(criterion="gini", max_features="sqrt", min_samples_leaf=1,
             class_weight="balanced_subsample", n_estimators=100, suffix="_n100"),
        dict(criterion="gini", max_features="sqrt", min_samples_leaf=1,
             class_weight="balanced_subsample", n_estimators=600, suffix="_n600"),
        dict(criterion="gini", max_features="sqrt", min_samples_leaf=1,
             class_weight="balanced_subsample", bootstrap=False, suffix="_boot0"),
    ]
    for item in extras:
        suffix = item.pop("suffix")
        name = config_label(item["criterion"], item["max_features"],
                            item["min_samples_leaf"], item["class_weight"], suffix)
        configs.append(RFConfig(name=name, **item))
    return configs


def feature_sets(df: pd.DataFrame) -> dict[str, list[str]]:
    all_features = [c for c in harmonize.FEATURE_NAMES if c in df.columns]
    connectivity = [c for c in all_features if c.startswith("coh_")]
    power = [c for c in all_features if c.startswith(("rel_", "asym_", "global_rel_"))]
    power += [c for c in ("theta_beta_ratio", "alpha_theta_ratio", "spectral_entropy")
              if c in df.columns]
    return {
        "scale_free": power + connectivity,
        "power": power,
        "connectivity": connectivity,
        "all": all_features,
    }


def make_estimator(cfg: RFConfig) -> Pipeline:
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("rf", RandomForestClassifier(
            n_estimators=cfg.n_estimators,
            criterion=cfg.criterion,
            max_features=cfg.max_features,
            min_samples_leaf=cfg.min_samples_leaf,
            min_samples_split=cfg.min_samples_split,
            max_depth=cfg.max_depth,
            class_weight=cfg.class_weight,
            bootstrap=cfg.bootstrap,
            random_state=cfg.random_state,
            n_jobs=-1,
        )),
    ])


def evaluate(df: pd.DataFrame, cols: list[str], cfg: RFConfig, cv_name: str,
             n_splits: int = 5, return_oof: bool = False):
    X = df[cols].apply(pd.to_numeric, errors="coerce")
    y = df["y"].to_numpy(dtype=int)
    groups = df["subject_id"].astype(str).to_numpy()
    if cv_name == "group_kfold":
        splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=42)
    elif cv_name == "loso":
        splitter = LeaveOneGroupOut()
    else:
        raise ValueError(cv_name)
    folds = list(splitter.split(X, y, groups))
    oof_pred = np.empty(len(y), dtype=int)
    oof_prob = np.full(len(y), np.nan)
    fold_f1, fold_ba, fold_auc = [], [], []
    for tr, te in folds:
        model = make_estimator(cfg)
        model.fit(X.iloc[tr], y[tr])
        pred = model.predict(X.iloc[te])
        classes = list(model.classes_)
        positive = classes.index(1) if 1 in classes else 0
        prob = model.predict_proba(X.iloc[te])[:, positive]
        oof_pred[te] = pred
        oof_prob[te] = prob
        if len(np.unique(y[te])) == 2:
            fold_f1.append(float(f1_score(y[te], pred, average="macro", zero_division=0)))
            fold_ba.append(float(balanced_accuracy_score(y[te], pred)))
            try:
                fold_auc.append(float(roc_auc_score(y[te], prob)))
            except ValueError:
                pass
    metrics = {
        "cv": cv_name,
        "n_samples": int(len(y)),
        "n_subjects": int(len(set(groups))),
        "n_features": int(len(cols)),
        "n_folds": int(len(folds)),
        "n_valid_folds": int(len(fold_f1)),
        "f1_macro_mean": float(np.mean(fold_f1)) if fold_f1 else np.nan,
        "f1_macro_std": float(np.std(fold_f1, ddof=1)) if len(fold_f1) > 1 else 0.0,
        "balanced_accuracy_mean": float(np.mean(fold_ba)) if fold_ba else np.nan,
        "auc_mean": float(np.mean(fold_auc)) if fold_auc else np.nan,
        "f1_macro_pooled": float(f1_score(y, oof_pred, average="macro", zero_division=0)),
        "balanced_accuracy_pooled": float(balanced_accuracy_score(y, oof_pred)),
        "accuracy_pooled": float(accuracy_score(y, oof_pred)),
    }
    if len(np.unique(y)) == 2:
        try:
            metrics["auc_pooled"] = float(roc_auc_score(y, oof_prob))
        except ValueError:
            metrics["auc_pooled"] = np.nan
    else:
        metrics["auc_pooled"] = np.nan
    out = (metrics, oof_pred, oof_prob) if return_oof else (metrics, None, None)
    return out if return_oof else metrics


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="unified_eeg/results/mental_tasks/unified_dataset.csv")
    ap.add_argument("--out", default="unified_eeg/results/mental_tasks/rf")
    args = ap.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    df = pd.read_csv(args.csv).copy()
    df["y"] = (df["task_family"] == "arithmetic").astype(int)
    fsets = feature_sets(df)
    configs = make_configs()
    print(f"configs={len(configs)} feature_sets={ {k: len(v) for k,v in fsets.items()} }")

    datasets = {
        "sam40": df[df["dataset"] == "SAM40"].copy(),
        "pooled": df.copy(),
    }
    primary_fs = "scale_free"
    all_results: list[dict] = []
    best_info: dict[str, dict] = {}

    for ds_name, ds_df in datasets.items():
        print(f"\n=== {ds_name}: n={len(ds_df)} subjects={ds_df['subject_id'].nunique()} ===", flush=True)
        for cfg in configs:
            m = evaluate(ds_df, fsets[primary_fs], cfg, "group_kfold")
            row = {"dataset": ds_name, "feature_set": primary_fs,
                   "config_name": cfg.name, **cfg.as_dict(), **m}
            all_results.append(row)
        table = pd.DataFrame([r for r in all_results if r["dataset"] == ds_name
                              and r["feature_set"] == primary_fs])
        table = table.sort_values(["f1_macro_mean", "balanced_accuracy_mean"],
                                  ascending=False).reset_index(drop=True)
        best = table.iloc[0]
        best_cfg = next(c for c in configs if c.name == best["config_name"])
        best_info[ds_name] = {
            "config": best_cfg.as_dict(),
            "metrics": {k: (float(v) if isinstance(v, (np.floating, float)) else v)
                        for k, v in best.to_dict().items() if k not in {"config_name"}},
        }
        print("best:", best_cfg.name, "f1_mean", round(best["f1_macro_mean"], 4),
              "ba_mean", round(best["balanced_accuracy_mean"], 4), flush=True)

        # LOSO on the top three configurations (by mean fold macro-F1).
        top = table.head(3)["config_name"].tolist()
        for name in top:
            cfg = next(c for c in configs if c.name == name)
            m = evaluate(ds_df, fsets[primary_fs], cfg, "loso")
            all_results.append({"dataset": ds_name, "feature_set": primary_fs,
                                "config_name": cfg.name, **cfg.as_dict(), **m})
            print(f"  LOSO {name}: pooled_f1={m['f1_macro_pooled']:.3f} "
                  f"pooled_ba={m['balanced_accuracy_pooled']:.3f}", flush=True)

        # Feature-set comparison with the best config.
        for fs_name, cols in fsets.items():
            m = evaluate(ds_df, cols, best_cfg, "group_kfold")
            all_results.append({"dataset": ds_name, "feature_set": fs_name,
                                "config_name": best_cfg.name, **best_cfg.as_dict(), **m})
            print(f"  feature {fs_name:12s}: f1_mean={m['f1_macro_mean']:.3f} "
                  f"ba_mean={m['balanced_accuracy_mean']:.3f}", flush=True)

        # Number-of-trees check for the best config.
        for n in (100, 300, 600):
            cfg = RFConfig(**{**best_cfg.as_dict(), "name": f"{best_cfg.name}_trees{n}",
                              "n_estimators": n})
            m = evaluate(ds_df, fsets[primary_fs], cfg, "group_kfold")
            all_results.append({"dataset": ds_name, "feature_set": primary_fs,
                                "config_name": cfg.name, **cfg.as_dict(), **m})
            print(f"  trees {n}: f1_mean={m['f1_macro_mean']:.3f}", flush=True)

        # OOF predictions + feature importance for the selected best config.
        m, oof_pred, oof_prob = evaluate(ds_df, fsets[primary_fs], best_cfg,
                                         "group_kfold", return_oof=True)
        pd.DataFrame({
            "subject_id": ds_df["subject_id"].to_numpy(),
            "dataset": ds_df["dataset"].to_numpy(),
            "task_family": ds_df["task_family"].to_numpy(),
            "y_true": ds_df["y"].to_numpy(),
            "y_pred": oof_pred,
            "prob_arithmetic": oof_prob,
        }).to_csv(out_dir / f"rf_oof_{ds_name}.csv", index=False)
        model = make_estimator(best_cfg)
        model.fit(ds_df[fsets[primary_fs]].apply(pd.to_numeric, errors="coerce"),
                  ds_df["y"].to_numpy())
        rf = model.named_steps["rf"]
        imp = pd.DataFrame({"feature": fsets[primary_fs],
                            "importance": rf.feature_importances_}).sort_values(
            "importance", ascending=False)
        imp.to_csv(out_dir / f"rf_feature_importance_{ds_name}.csv", index=False)
        print("  wrote OOF and feature importance", flush=True)

    results = pd.DataFrame(all_results)
    results.to_csv(out_dir / "rf_mental_tasks_results.csv", index=False)
    report = {
        "n_windows": int(len(df)),
        "n_subjects": int(df["subject_id"].nunique()),
        "class_subject_counts": {k: int(v) for k, v in
                                 df.groupby("task_family")["subject_id"].nunique().items()},
        "primary_feature_set": primary_fs,
        "feature_sets": {k: len(v) for k, v in fsets.items()},
        "configs": [c.as_dict() for c in configs],
        "best": best_info,
        "note": ("sam40 is the clean paired contrast; pooled/LODO are confounded "
                 "by dataset identity (arithmetic: SAM40+ds007262, imagery: "
                 "SAM40+VisualImagery)."),
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    (out_dir / "rf_mental_tasks_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(f"\nwrote {out_dir}; elapsed {time.time()-t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
