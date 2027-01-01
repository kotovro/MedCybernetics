#!/usr/bin/env python
"""Merge per-dataset build parts into the final unified table."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ueeg import harmonize  # noqa: E402
from ueeg.config import RESULTS  # noqa: E402


def main() -> int:
    parts_dir = RESULTS / "parts"
    part_dirs = sorted(p for p in parts_dir.iterdir() if p.is_dir() and (p / "unified_dataset.csv").exists())
    if not part_dirs:
        print("no parts found", file=sys.stderr)
        return 1
    frames = []
    manifests = []
    for p in part_dirs:
        frames.append(pd.read_csv(p / "unified_dataset.csv"))
        if (p / "unified_manifest.csv").exists():
            manifests.append(pd.read_csv(p / "unified_manifest.csv"))
        print("loaded", p.name, len(frames[-1]))
    df = pd.concat(frames, ignore_index=True, sort=False)
    meta_cols = [c for c in df.columns if c not in harmonize.FEATURE_NAMES]
    feature_cols = [c for c in harmonize.FEATURE_NAMES if c in df.columns]
    extra = [c for c in df.columns if c not in meta_cols and c not in feature_cols]
    df = df[meta_cols + feature_cols + extra]
    df.to_csv(RESULTS / "unified_dataset.csv", index=False)
    if manifests:
        pd.concat(manifests, ignore_index=True).to_csv(RESULTS / "unified_manifest.csv", index=False)

    summary_rows = []
    for (ds, fam), g in df.groupby(["dataset", "task_family"]):
        summary_rows.append({
            "dataset": ds, "task_family": fam,
            "n_windows": len(g), "n_subjects": g["subject_id"].nunique(),
            "n_recordings": g["recording_id"].nunique(),
            "mean_channels": round(float(g["n_channels_used"].mean()), 2),
            "license": g["license"].iloc[0],
        })
    summary = pd.DataFrame(summary_rows).sort_values(["dataset", "task_family"])
    summary.to_csv(RESULTS / "dataset_summary.csv", index=False)

    build_summary = {
        "n_windows": int(len(df)),
        "n_subjects": int(df["subject_id"].nunique()),
        "n_recordings": int(df["recording_id"].nunique()),
        "n_features": len(feature_cols),
        "feature_names": feature_cols,
        "datasets": {d: int((df["dataset"] == d).sum()) for d in sorted(df["dataset"].unique())},
        "task_families": {k: int(v) for k, v in df["task_family"].value_counts().items()},
    }
    (RESULTS / "build_summary.json").write_text(json.dumps(build_summary, indent=2, ensure_ascii=False),
                                                encoding="utf-8")
    print("\n=== merged ===")
    print(f"windows={len(df)} subjects={df['subject_id'].nunique()} features={len(feature_cols)}")
    print(summary.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
