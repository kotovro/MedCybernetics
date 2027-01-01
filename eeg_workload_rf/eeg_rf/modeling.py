"""Leakage-safe RandomForest evaluation helpers.

All preprocessing that learns from data (median imputation) and the estimator
are fitted inside each cross-validation fold.  Splits are always group-aware:
the participant id is the group, so a person's trials/windows can never be
split between training and test sets.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut
from sklearn.pipeline import Pipeline

LABEL_ORDER = [
    "0.6-1.5",
    "1.5-2.4",
    "2.4-3.3",
    "3.3-4.2",
    "4.2-5.1",
    "5.1-6.0",
    "6.0-6.9",
]


@dataclass(frozen=True)
class RFConfig:
    name: str
    criterion: str = "gini"
    max_features: str | int | float | None = "sqrt"
    min_samples_leaf: int = 1
    class_weight: str | None = None
    n_estimators: int = 300
    random_state: int = 42

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


DEFAULT_CONFIGS: list[RFConfig] = [
    RFConfig(name="gini_sqrt", criterion="gini", max_features="sqrt"),
    RFConfig(name="entropy_sqrt", criterion="entropy", max_features="sqrt"),
    RFConfig(name="log_loss_sqrt", criterion="log_loss", max_features="sqrt"),
    RFConfig(name="gini_all_features", criterion="gini", max_features=None),
    RFConfig(name="entropy_log2", criterion="entropy", max_features="log2"),
    RFConfig(
        name="gini_balanced_subsample",
        criterion="gini",
        max_features="sqrt",
        class_weight="balanced_subsample",
    ),
]


def feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c.startswith("eeg_")]


def load_segments(path: Path, *, main_only: bool = True) -> pd.DataFrame:
    df = pd.read_csv(path)
    if main_only:
        df = df[df["is_tutorial"].astype(str).str.lower() != "true"].copy()
    return df


def load_blocks(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def splitter_for(name: str, n_splits: int = 5):
    if name == "group_kfold":
        return GroupKFold(n_splits=n_splits)
    if name == "loso":
        return LeaveOneGroupOut()
    raise ValueError(f"Unknown CV method: {name}")


def make_estimator(config: RFConfig) -> Pipeline:
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            (
                "rf",
                RandomForestClassifier(
                    n_estimators=config.n_estimators,
                    criterion=config.criterion,
                    max_features=config.max_features,
                    min_samples_leaf=config.min_samples_leaf,
                    class_weight=config.class_weight,
                    random_state=config.random_state,
                    n_jobs=-1,
                ),
            ),
        ]
    )


def evaluate(
    df: pd.DataFrame,
    *,
    dataset_name: str,
    config: RFConfig,
    cv_name: str,
    label_col: str = "difficulty_range",
    group_col: str = "participant_id",
    n_splits: int = 5,
    seed: int | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run one config/CV combination and return metrics plus OOF rows."""
    if seed is not None:
        config = RFConfig(**{**config.as_dict(), "random_state": seed})
    if label_col not in df.columns:
        raise ValueError(f"Missing label column {label_col}")
    if group_col not in df.columns:
        raise ValueError(f"Missing group column {group_col}")

    cols = feature_columns(df)
    if not cols:
        raise ValueError("No eeg_* feature columns found")
    labels = [label for label in LABEL_ORDER if label in set(df[label_col].astype(str))]
    if len(labels) < 2:
        raise ValueError(f"Need at least two classes, got {labels}")
    X = df[cols].apply(pd.to_numeric, errors="coerce")
    y = df[label_col].astype(str).to_numpy()
    groups = df[group_col].astype(str).to_numpy()
    splitter = splitter_for(cv_name, n_splits=n_splits)
    folds = list(splitter.split(X, y, groups))

    oof = np.empty(len(y), dtype=object)
    fold_records: list[dict[str, Any]] = []
    leakage_ok = True
    for fold_idx, (train_idx, test_idx) in enumerate(folds, start=1):
        train_groups = set(groups[train_idx])
        test_groups = set(groups[test_idx])
        if train_groups & test_groups:
            leakage_ok = False
            raise AssertionError(
                f"Leakage: groups overlap between train and test in fold {fold_idx}: "
                f"{sorted(train_groups & test_groups)}"
            )
        model = make_estimator(config)
        model.fit(X.iloc[train_idx], y[train_idx])
        pred = model.predict(X.iloc[test_idx])
        oof[test_idx] = pred
        fold_metrics = {
            "fold": fold_idx,
            "n_train": int(len(train_idx)),
            "n_test": int(len(test_idx)),
            "test_group": ",".join(sorted(test_groups)),
            "f1_macro": float(
                f1_score(y[test_idx], pred, labels=labels, average="macro", zero_division=0)
            ),
            "accuracy": float(accuracy_score(y[test_idx], pred)),
        }
        fold_records.append(fold_metrics)

    # OOF metrics.  Macro F1 is the primary metric requested for this study.
    precision, recall, f1_per_class, support = precision_recall_fscore_support(
        y, oof, labels=labels, average=None, zero_division=0
    )
    metrics: dict[str, Any] = {
        "dataset": dataset_name,
        "cv": cv_name,
        "config": config.name,
        "criterion": config.criterion,
        "max_features": str(config.max_features),
        "min_samples_leaf": config.min_samples_leaf,
        "class_weight": config.class_weight or "none",
        "n_estimators": config.n_estimators,
        "random_state": config.random_state,
        "n_samples": int(len(y)),
        "n_subjects": int(len(set(groups))),
        "n_features": int(len(cols)),
        "n_folds": int(len(folds)),
        "f1_macro_mean": float(np.mean([r["f1_macro"] for r in fold_records])),
        "f1_macro_std": float(np.std([r["f1_macro"] for r in fold_records], ddof=1))
        if len(fold_records) > 1
        else 0.0,
        "f1_macro_pooled": float(
            f1_score(y, oof, labels=labels, average="macro", zero_division=0)
        ),
        "f1_weighted_pooled": float(
            f1_score(y, oof, labels=labels, average="weighted", zero_division=0)
        ),
        "accuracy_pooled": float(accuracy_score(y, oof)),
        "balanced_accuracy_pooled": float(balanced_accuracy_score(y, oof)),
        "leakage_free_splits": bool(leakage_ok),
        "labels": labels,
        "per_class_f1": {label: float(v) for label, v in zip(labels, f1_per_class)},
        "per_class_precision": {label: float(v) for label, v in zip(labels, precision)},
        "per_class_recall": {label: float(v) for label, v in zip(labels, recall)},
        "per_class_support": {label: int(v) for label, v in zip(labels, support)},
    }
    pred_rows = []
    for i, (true_label, pred_label) in enumerate(zip(y, oof)):
        pred_rows.append(
            {
                "dataset": dataset_name,
                "cv": cv_name,
                "config": config.name,
                "criterion": config.criterion,
                "participant_id": groups[i],
                "y_true": true_label,
                "y_pred": str(pred_label),
                "correct": bool(true_label == pred_label),
            }
        )
    return metrics, pred_rows


def confusion_matrix_for(
    predictions: pd.DataFrame,
    *,
    labels: Iterable[str] = LABEL_ORDER,
) -> np.ndarray:
    labels = [l for l in labels if l in set(predictions["y_true"])]
    return confusion_matrix(predictions["y_true"], predictions["y_pred"], labels=labels)
