#!/usr/bin/env python
"""Within-subject mental-rotation check on Hoffmann & Falkenstein.

The healthy mental-rotation source has two task recordings per person:
`rotation` (mental rotation) and `flanker` (attention/inhibition).  It does
not contain arithmetic, so this is a separate spatial-task check, not an
arithmetic-vs-rotation replication.  It uses the same Ivanitsky-style
features, 6 s / 1 s windows and RF / SVM / logistic models as the SAM40 run.

Only the first 300 s of every recording are used (one 300 s NEMAR shard),
split into three contiguous 90 s blocks.  Folds are leave-one-block-out per
subject; both tasks are held out together.
"""
from __future__ import annotations

import argparse
import json
import re
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from ueeg import datasets, harmonize
from ueeg.http import prefetch
from ueeg.ivanitsky_features import compute_recording_features, feature_names
from ueeg.zarr_reader import NEMARZarrStore
from within_subject_sam40 import make_models, metrics


def store_specs() -> list[dict]:
    index = datasets._nemar_index("nm001802")
    out = []
    for store in index["stores"]:
        path = str(store["path"])
        m_sub = re.search(r"(sub-\d+)", path)
        m_task = re.search(r"task-([^_]+)", path)
        if not (m_sub and m_task):
            continue
        task = m_task.group(1)
        if task not in {"rotation", "flanker"}:
            continue
        out.append({
            "subject": m_sub.group(1),
            "task": task,
            "zarr": store["zarr"],
            "group": store["groups"][0]["name"],
        })
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="unified_eeg/results/within_subject_mental_rotation")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    specs = store_specs()
    # Keep subjects with both tasks.
    by_subject: dict[str, dict[str, dict]] = {}
    for s in specs:
        by_subject.setdefault(s["subject"], {})[s["task"]] = s
    specs = [s for subj, d in sorted(by_subject.items())
             if "rotation" in d and "flanker" in d for s in (d["rotation"], d["flanker"])]
    print(f"stores={len(specs)} subjects={len({s['subject'] for s in specs})}", flush=True)

    # Prefetch only the first 300 s shard of each recording.
    jobs = []
    for s in specs:
        st = NEMARZarrStore("nm001802", s["zarr"], s["group"])
        jobs.extend(st.shard_jobs(max_shards=1))
    prefetch(jobs, workers=args.workers, label="nm001802")
    print(f"prefetch done in {time.time()-t0:.0f}s", flush=True)

    names = feature_names()
    rows: list[dict] = []
    for si, s in enumerate(specs):
        st = NEMARZarrStore("nm001802", s["zarr"], s["group"])
        channels, fs, data = st.read(max_shards=1)
        data = data[:, : int(round(300.0 * fs))]
        data = harmonize.resample_to_target(data, fs)
        starts = []
        blocks = []
        for b in range(3):
            lo = 30.0 + 90.0 * b
            hi = lo + 90.0
            for start in np.arange(lo, hi - 6.0 + 1e-9, 1.0):
                starts.append(float(start))
                blocks.append(b + 1)
        feats = compute_recording_features(data, channels, 128.0, starts, 6.0)
        if len(feats) != len(starts):
            starts = starts[:len(feats)]
            blocks = blocks[:len(feats)]
        for start, block, feat in zip(starts, blocks, feats):
            row = {
                "subject_id": s["subject"],
                "task": s["task"],
                "block": block,
                "window_start_s": round(start, 3),
                "window_end_s": round(start + 6.0, 3),
                "y": 1 if s["task"] == "rotation" else 0,
            }
            row.update(feat)
            rows.append(row)
        if (si + 1) % 10 == 0:
            print(f"  loaded {si + 1}/{len(specs)} recordings, {len(rows)} windows", flush=True)
    df = pd.DataFrame(rows)
    print(f"table rows={len(df)} subjects={df.subject_id.nunique()} features={len(names)}", flush=True)
    df.to_csv(out_dir / "features.csv", index=False)

    # Within-subject leave-one-block-out.
    models = make_models()
    pred_rows: list[dict] = []
    for subj, sub in df.groupby("subject_id", sort=True):
        blocks = sorted(sub["block"].unique())
        for fold_idx, test_block in enumerate(blocks):
            test = sub[sub["block"] == test_block]
            train = sub[sub["block"] != test_block]
            for model_name, model in models.items():
                Xtr = train[names].apply(pd.to_numeric, errors="coerce").to_numpy(float)
                Xte = test[names].apply(pd.to_numeric, errors="coerce").to_numpy(float)
                model.fit(Xtr, train["y"].to_numpy(dtype=int))
                pred = model.predict(Xte)
                prob = model.predict_proba(Xte)[:, list(model.classes_).index(1)]
                for (_, row), p, pr in zip(test.iterrows(), pred, prob):
                    pred_rows.append({
                        "subject_id": subj,
                        "classifier": model_name,
                        "fold": fold_idx + 1,
                        "test_block": int(test_block),
                        "task": row["task"],
                        "window_start_s": row["window_start_s"],
                        "y_true": int(row["y"]),
                        "y_pred": int(p),
                        "prob_rotation": float(pr),
                    })
        if (list(df["subject_id"].unique()).index(subj) + 1) % 5 == 0:
            print(f"  classified {subj}", flush=True)
    pred = pd.DataFrame(pred_rows)
    pred.to_csv(out_dir / "predictions.csv", index=False)

    per_subject = []
    for (subj, clf), g in pred.groupby(["subject_id", "classifier"]):
        per_subject.append({"subject_id": subj, "classifier": clf,
                            **metrics(g["y_true"], g["y_pred"], g["prob_rotation"])})
    per_subject_df = pd.DataFrame(per_subject)
    per_subject_df.to_csv(out_dir / "per_subject_results.csv", index=False)
    summary_rows = []
    for clf, g in pred.groupby("classifier"):
        s = per_subject_df[per_subject_df["classifier"] == clf]
        pooled = metrics(g["y_true"], g["y_pred"], g["prob_rotation"])
        summary_rows.append({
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
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(out_dir / "results.csv", index=False)
    report = {
        "protocol": {
            "dataset": "Hoffmann & Falkenstein mental rotation (NEMAR nm001802)",
            "task_contrast": "mental rotation vs flanker (no arithmetic in this source)",
            "window_sec": 6.0,
            "step_sec": 1.0,
            "features": "14 Ivanitsky channels, 5-20 Hz; log band power + pairwise zero-lag Pearson cross-correlation",
            "n_features": len(names),
            "source_window": "first 300 s shard per recording; three contiguous 90 s blocks",
            "cv": "within-subject leave-one-block-out (3 folds); both tasks share the held-out block",
            "classifiers": ["random_forest", "svm_rbf", "logistic",
                            "ivanitsky_pattern_associator", "ivanitsky_linear_system"],
            "caveat": "The source has no arithmetic; this is a healthy mental-rotation check, not an arithmetic-vs-rotation replication.",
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
