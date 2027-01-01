#!/usr/bin/env python
"""Build the pure mental-task dataset: arithmetic vs imagery.

Sources:
  * SAM 40 (NEMAR nm001217): arithmetic and mirror-image recognition.
  * OpenNeuro ds007262 v1.1.0: arithmetic only (rest removed).
  * Visual Imagery (NEMAR nm001384, Gao et al. 2026): visual imagery only.

The target composition is 58 arithmetic subjects (40 + 18) and 62 imagery
subjects (40 + 22); SAM 40 contributes to both classes, so the number of
unique people is 80.  All recording-level artefacts are real EEG; nothing is
synthesised, SMOTE'd, or imputed.  Windows are 4 s, the native trial length of
the visual-imagery source, and all sources are resampled to 128 Hz.

Usage (from the repository root):
    python unified_eeg/build_mental_tasks.py --workers 6
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ueeg import config, datasets, harmonize
from ueeg.http import prefetch
from ueeg.zarr_reader import NEMARZarrStore

# Reuse the tested downloader/reader from the original unified builder.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_unified import load_recording, prefetch_sources  # noqa: E402


def get_mental_recordings(
    visual_tasks: tuple[str, ...] = ("avi",),
    visual_trials: int = 30,
    visual_shards: int = 2,
) -> list[datasets.Recording]:
    """Return SAM40 arithmetic+mirror, ds007262 arithmetic, VisualImagery.

    The default visual-imagery slice uses the first 30 `avi` (animals) trials
    per subject and the first two 300 s shards, which covers every selected
    trial while keeping the download small.  Pass visual_tasks=("avi","fvi",
    "ovi"), visual_trials=None, visual_shards=None to use all categories.
    """
    out: list[datasets.Recording] = []

    # SAM 40: mirror is the second imagery source; relabel it to the common
    # `imagery` family for this analysis (task_original stays `mirror`).
    for rec in datasets.sam40_recordings(tasks=("arithmetic", "mirror")):
        for w in rec.windows:
            if w.task_original == "mirror":
                w.task_family = "imagery"
        if rec.windows:
            out.append(rec)

    # ds007262: keep arithmetic only; remove the 60 s rest baseline windows.
    for rec in datasets.ds007262_recordings():
        rec.windows = [w for w in rec.windows if w.task_family == "arithmetic"]
        if rec.windows:
            out.append(rec)

    # Visual imagery: one session per subject.  The default is a compact
    # but sufficient slice (animals, 30 trials, first two shards).
    out.extend(datasets.visual_imagery_recordings(
        sessions=("ses-01",),
        tasks=visual_tasks,
        max_trials_per_recording=visual_trials,
        max_shards=visual_shards,
    ))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", default=str(config.RESULTS / "mental_tasks"))
    ap.add_argument("--limit-recordings", type=int, default=0,
                    help="Debugging cap; 0 = all recordings")
    ap.add_argument("--skip-download", action="store_true")
    ap.add_argument("--visual-tasks", default="avi",
                    help="Comma-separated Visual Imagery tasks: avi,fvi,ovi")
    ap.add_argument("--visual-trials", type=int, default=30,
                    help="Trials per Visual Imagery recording (0 = all)")
    ap.add_argument("--visual-shards", type=int, default=2,
                    help="Leading 300 s shards per Visual Imagery recording (0 = all)")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    visual_tasks = tuple(t.strip() for t in args.visual_tasks.split(",") if t.strip())
    recs = get_mental_recordings(
        visual_tasks=visual_tasks,
        visual_trials=args.visual_trials or None,
        visual_shards=args.visual_shards or None,
    )
    if args.limit_recordings:
        recs = recs[:args.limit_recordings]
    print(f"recordings={len(recs)} candidate_windows={sum(len(r.windows) for r in recs)}", flush=True)

    if not args.skip_download:
        print("Downloading source data...", flush=True)
        prefetch_sources(recs, args.workers)
    print(f"Sources ready in {time.time() - t0:.0f}s", flush=True)

    rows: list[dict] = []
    manifest_rows: list[dict] = []
    failures: list[dict] = []
    for ri, rec in enumerate(recs):
        try:
            channels, fs, data = load_recording(rec)
        except Exception as exc:  # noqa: BLE001
            failures.append({"dataset": rec.dataset, "subject": rec.subject,
                             "session": rec.session, "run": rec.run,
                             "error": repr(exc)})
            print(f"  FAILED load {rec.dataset}/{rec.subject}/{rec.session}: {exc!r}", flush=True)
            continue
        try:
            data128 = harmonize.resample_to_target(data, fs)
        except Exception as exc:  # noqa: BLE001
            failures.append({"dataset": rec.dataset, "subject": rec.subject,
                             "session": rec.session, "run": rec.run,
                             "error": f"resample: {exc!r}"})
            continue
        task_tag = str(rec.meta.get("task", rec.session)).strip() or rec.session
        recording_id = f"{rec.dataset}/{rec.subject}/{rec.session}/{task_tag}/{rec.run}".strip("/")
        n_written = 0
        for wi, w in enumerate(rec.windows):
            s0 = int(round(w.start_s * config.TARGET_FS))
            s1 = s0 + config.WINDOW_SAMPLES
            if s0 < 0 or s1 > data128.shape[1]:
                continue
            seg = data128[:, s0:s1]
            if not np.isfinite(seg).all():
                continue
            feats = harmonize.compute_window_features(seg, channels, config.TARGET_FS)
            if not feats:
                continue
            n_ch_used = int(feats.pop("n_channels_used", 0))
            row = {
                "window_id": f"{recording_id}#w{wi:04d}",
                "recording_id": recording_id,
                "dataset": rec.dataset,
                "subject": rec.subject,
                "subject_id": f"{rec.dataset}:{rec.subject}",
                "session": rec.session,
                "run": rec.run,
                "task_original": w.task_original,
                "task_family": w.task_family,
                "window_start_s": round(w.start_s, 3),
                "window_end_s": round(w.end_s, 3),
                "window_sec": config.WINDOW_SEC,
                "fs_original": rec.fs_source,
                "n_channels_source": rec.n_channels_source,
                "n_channels_used": n_ch_used,
                "license": rec.license,
            }
            row.update(w.extra)
            row.update(feats)
            rows.append(row)
            n_written += 1
        manifest_rows.append({
            "dataset": rec.dataset,
            "subject": rec.subject,
            "session": rec.session,
            "run": rec.run,
            "kind": rec.kind,
            "task": rec.meta.get("task", ""),
            "source_path": rec.meta.get("source_path", ""),
            "fs_source": rec.fs_source,
            "n_channels_source": rec.n_channels_source,
            "n_windows": n_written,
            "license": rec.license,
        })
        if (ri + 1) % 25 == 0:
            print(f"  processed {ri + 1}/{len(recs)} recordings, {len(rows)} windows, "
                  f"{time.time() - t0:.0f}s", flush=True)

    if not rows:
        print("No windows were produced.", file=sys.stderr)
        return 1

    df = pd.DataFrame(rows)
    meta_cols = [c for c in df.columns if c not in harmonize.FEATURE_NAMES]
    feature_cols = [c for c in harmonize.FEATURE_NAMES if c in df.columns]
    extra_feature_cols = [c for c in df.columns if c not in meta_cols and c not in feature_cols]
    df = df[meta_cols + feature_cols + extra_feature_cols]
    df.to_csv(out_dir / "unified_dataset.csv", index=False)
    try:
        df.to_parquet(out_dir / "unified_dataset.parquet", index=False)
    except Exception as exc:  # noqa: BLE001
        print(f"parquet write skipped: {exc}", flush=True)
    pd.DataFrame(manifest_rows).to_csv(out_dir / "unified_manifest.csv", index=False)

    summary_rows = []
    for (ds, fam), g in df.groupby(["dataset", "task_family"]):
        summary_rows.append({
            "dataset": ds, "task_family": fam,
            "n_windows": len(g),
            "n_subjects": g["subject_id"].nunique(),
            "n_recordings": g["recording_id"].nunique(),
            "mean_channels": round(float(g["n_channels_used"].mean()), 2),
            "license": g["license"].iloc[0],
        })
    summary = pd.DataFrame(summary_rows).sort_values(["dataset", "task_family"])
    summary.to_csv(out_dir / "dataset_summary.csv", index=False)

    class_subjects = {
        k: int(v) for k, v in df.groupby("task_family")["subject_id"].nunique().items()
    }
    arith_subjects = set(df.loc[df["task_family"] == "arithmetic", "subject_id"])
    imagery_subjects = set(df.loc[df["task_family"] == "imagery", "subject_id"])
    build_summary = {
        "n_windows": int(len(df)),
        "n_subjects": int(df["subject_id"].nunique()),
        "n_recordings": int(df["recording_id"].nunique()),
        "n_features": len(feature_cols),
        "feature_names": feature_cols,
        "window_sec": config.WINDOW_SEC,
        "target_fs": config.TARGET_FS,
        "classes": sorted(df["task_family"].unique().tolist()),
        "visual_imagery_slice": {
            "tasks": list(visual_tasks),
            "trials_per_recording": args.visual_trials or None,
            "shards_per_recording": args.visual_shards or None,
        },
        "license_notes": [
            "VisualImagery: NEMAR nm001384 says CC-BY-4.0, while NEMAR nm000242 mirror says CC-BY-NC-ND-4.0; verify before redistribution.",
        ],
        "class_subject_counts": class_subjects,
        "subjects_in_both_classes": int(len(arith_subjects & imagery_subjects)),
        "subjects_arithmetic_only": int(len(arith_subjects - imagery_subjects)),
        "subjects_imagery_only": int(len(imagery_subjects - arith_subjects)),
        "datasets": {d: int((df["dataset"] == d).sum()) for d in sorted(df["dataset"].unique())},
        "failures": failures,
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    (out_dir / "build_summary.json").write_text(
        json.dumps(build_summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== build complete ===")
    print(f"windows={len(df)} subjects={df['subject_id'].nunique()} features={len(feature_cols)}")
    print(summary.to_string(index=False))
    print(f"class subjects={class_subjects} both={len(arith_subjects & imagery_subjects)}")
    if failures:
        print(f"failures: {len(failures)} (see build_summary.json)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
