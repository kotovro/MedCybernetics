#!/usr/bin/env python
"""Evaluate scikit-learn RandomForest configurations with leakage-safe CV.

Primary metric: macro F1.  For every configuration we run

* grouped 5-fold KFold (participant id is the group);
* LOSO (leave-one-subject-out);

on both

* six-second EEG segments (one row per kept trial);
* person x difficulty condition blocks (features averaged over all kept
  trials of one difficulty for one participant).

The condition-block setting is the label-consistent interpretation of
"whole recordings of separate people": a literal whole 690-s recording has
all seven difficulty labels and therefore cannot be used as one workload
labelled sample.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score

from eeg_rf.modeling import (
    DEFAULT_CONFIGS,
    LABEL_ORDER,
    RFConfig,
    evaluate,
    feature_columns,
    load_blocks,
    load_segments,
    make_estimator,
)


def plot_confusion(y_true, y_pred, labels, title: str, path: Path) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xticks(np.arange(len(labels)), labels=labels, rotation=45, ha="right")
    ax.set_yticks(np.arange(len(labels)), labels=labels)
    ax.set_xlabel("Predicted difficulty band")
    ax.set_ylabel("True difficulty band")
    ax.set_title(title)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center", color="black", fontsize=8)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--segments", default="artifacts/preprocessed/features_segments.csv")
    parser.add_argument("--blocks", default="artifacts/preprocessed/features_condition_blocks.csv")
    parser.add_argument("--out", default="results")
    parser.add_argument("--n-estimators", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--subject-set",
        default="all18",
        help="Label recorded in output metadata (e.g. all18, soft15, strict13, strict13_amp).",
    )
    parser.add_argument(
        "--configs",
        nargs="*",
        default=None,
        help="Optional subset of config names (default: all six checked-in configs).",
    )
    args = parser.parse_args()

    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    configs = [
        RFConfig(**{**cfg.as_dict(), "n_estimators": args.n_estimators, "random_state": args.seed})
        for cfg in DEFAULT_CONFIGS
        if args.configs is None or cfg.name in set(args.configs)
    ]
    if not configs:
        raise SystemExit("No matching configs")

    datasets = {
        "segments": load_segments(Path(args.segments), main_only=True),
        "condition_blocks": load_blocks(Path(args.blocks)),
    }
    all_metrics: list[dict] = []
    all_predictions: list[dict] = []
    best_models: dict[str, dict] = {}

    for dataset_name, df in datasets.items():
        print(f"\n=== {dataset_name}: n={len(df)}, features={len(feature_columns(df))} ===")
        for cv_name in ("group_kfold", "loso"):
            for config in configs:
                metrics, pred_rows = evaluate(
                    df,
                    dataset_name=dataset_name,
                    config=config,
                    cv_name=cv_name,
                    n_splits=5,
                )
                metrics["subject_set"] = args.subject_set
                all_metrics.append(metrics)
                all_predictions.extend(pred_rows)
                print(
                    f"{dataset_name:16s} {cv_name:11s} {config.name:26s} "
                    f"f1_macro_mean={metrics['f1_macro_mean']:.4f} "
                    f"f1_macro_pooled={metrics['f1_macro_pooled']:.4f} "
                    f"f1_weighted={metrics['f1_weighted_pooled']:.4f}"
                )

    results_df = pd.DataFrame(
        [
            {k: v for k, v in m.items() if not isinstance(v, (dict, list))}
            for m in all_metrics
        ]
    )
    results_df.to_csv(out_dir / "rf_results.csv", index=False, float_format="%.6f")

    predictions_df = pd.DataFrame(all_predictions)
    predictions_df.to_csv(out_dir / "rf_oof_predictions.csv", index=False)

    payload = {
        "date": "2026-12-31",
        "method": {
            "primary_metric": "macro F1",
            "cross_validation": ["group_kfold (5 folds, group=participant_id)", "loso (leave-one-subject-out)"],
            "data_settings": {
                "segments": "one 6-s trial window per kept main trial (63 per participant before rejection)",
                "condition_blocks": (
                    "one row per participant x difficulty; all kept main trials of that difficulty are "
                    "averaged over the 153 EEG features (126 rows, 18 participants)"
                ),
            },
            "feature_count": int(len(feature_columns(datasets["segments"]))),
            "configs": [cfg.as_dict() for cfg in configs],
            "class_labels": LABEL_ORDER,
            "random_state": args.seed,
            "n_estimators": args.n_estimators,
            "subject_set": args.subject_set,
        },
        "metrics": all_metrics,
    }
    (out_dir / "rf_results.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    # Best config for each dataset/CV by mean fold macro F1.  Refit on all
    # rows for a feature-importance and final-model diagnostic; the CV metrics
    # in the table remain the leakage-free performance estimate.
    for dataset_name, df in datasets.items():
        for cv_name in ("group_kfold", "loso"):
            candidates = [
                m for m in all_metrics if m["dataset"] == dataset_name and m["cv"] == cv_name
            ]
            best = max(candidates, key=lambda m: (m["f1_macro_mean"], m["f1_macro_pooled"]))
            cfg = next(c for c in configs if c.name == best["config"])
            best_preds = predictions_df[
                (predictions_df["dataset"] == dataset_name)
                & (predictions_df["cv"] == cv_name)
                & (predictions_df["config"] == cfg.name)
            ]
            best_models[f"{dataset_name}_{cv_name}"] = {
                "config": cfg.as_dict(),
                "metrics": {k: best[k] for k in best if not isinstance(best[k], (dict, list))},
            }
            labels = [l for l in LABEL_ORDER if l in set(best_preds["y_true"])]
            plot_confusion(
                best_preds["y_true"],
                best_preds["y_pred"],
                labels,
                f"Best RF: {dataset_name} / {cv_name} / {cfg.name}\n"
                f"macro F1 (mean folds)={best['f1_macro_mean']:.3f}, pooled={best['f1_macro_pooled']:.3f}",
                out_dir / f"confusion_{dataset_name}_{cv_name}.png",
            )
            # Refit for feature importance and local model artefact.
            cols = feature_columns(df)
            model = make_estimator(cfg)
            model.fit(df[cols].apply(pd.to_numeric, errors="coerce"),
                      df["difficulty_range"].astype(str))
            rf = model.named_steps["rf"]
            importance = (
                pd.DataFrame({"feature": cols, "importance": rf.feature_importances_})
                .sort_values("importance", ascending=False)
                .reset_index(drop=True)
            )
            importance.to_csv(out_dir / f"feature_importance_{dataset_name}_{cv_name}.csv", index=False)
            model_path = out_dir / f"best_rf_{dataset_name}_{cv_name}.joblib"
            joblib.dump({"pipeline": model, "config": cfg.as_dict(), "features": cols}, model_path)
            top = importance.head(20).iloc[::-1]
            fig, ax = plt.subplots(figsize=(9, 7))
            ax.barh(top["feature"], top["importance"])
            ax.set_xlabel("Mean decrease in impurity")
            ax.set_title(f"Top 20 RF features: {dataset_name} / {cv_name}")
            fig.tight_layout()
            fig.savefig(out_dir / f"feature_importance_{dataset_name}_{cv_name}.png", dpi=150)
            plt.close(fig)

    payload["best"] = best_models
    (out_dir / "rf_results.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print("\nBest by dataset/CV:")
    for key, value in best_models.items():
        print(key, value["config"]["name"], f"f1_macro_mean={value['metrics']['f1_macro_mean']:.4f}")


if __name__ == "__main__":
    main()
