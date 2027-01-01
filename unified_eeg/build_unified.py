#!/usr/bin/env python
"""Build the unified multi-dataset EEG feature table.

Usage (from the repository root):
    python unified_eeg/build_unified.py
    python unified_eeg/build_unified.py --datasets SAM40,EEGMAT --workers 8

Outputs (unified_eeg/results/):
    unified_dataset.csv        one row per 4 s window, metadata + harmonised features
    unified_manifest.csv       one row per source recording
    dataset_summary.csv        counts by dataset and task family
    build_summary.json         machine-readable build summary
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from ueeg import config, datasets, harmonize, readers
from ueeg.http import prefetch
from ueeg.zarr_reader import NEMARZarrStore


def get_recordings(dataset: str) -> list[datasets.Recording]:
    return datasets.ALL_ADAPTERS[dataset]()


def prefetch_sources(recordings: list[datasets.Recording], workers: int) -> None:
    # 1) NEMAR zarr shards: prepare stores in parallel (metadata JSONs), then
    #    download all shards with the shared thread pool.
    nemar = [r for r in recordings if r.kind == "nemar_zarr"]
    if nemar:
        print(f"  prefetching {len(nemar)} NEMAR zarr stores...", flush=True)
        def jobs_for(rec):
            store = NEMARZarrStore(rec.files["dataset_id"], rec.files["zarr_rel"], rec.files["group"])
            return store.shard_jobs(max_shards=rec.files.get("max_shards"))
        with ThreadPoolExecutor(max_workers=workers) as ex:
            jobs = [j for sub in ex.map(jobs_for, nemar) for j in sub]
        prefetch(jobs, workers=workers, label="nemar-zarr")

    # 2) OpenNeuro BrainVision .eeg files (the small .vhdr/events were cached
    #    by the adapter already).
    bv = [r for r in recordings if r.kind == "brainvision"]
    if bv:
        jobs = [(r.files["eeg_url"], Path(r.files["eeg"]), r.files.get("eeg_size")) for r in bv]
        prefetch(jobs, workers=workers, label="brainvision")

    # 3) PhysioNet EDF files.
    edf = [r for r in recordings if r.kind == "edf"]
    if edf:
        jobs = [(r.files["url"], Path(r.files["edf"]), None) for r in edf]
        prefetch(jobs, workers=workers, label="edf")


def load_recording(rec: datasets.Recording):
    if rec.kind == "brainvision":
        return readers.read_brainvision(Path(rec.files["vhdr"]))
    if rec.kind == "edf":
        return readers.read_edf(Path(rec.files["edf"]))
    if rec.kind == "eeglab":
        return readers.read_eeglab_set(Path(rec.files["set"]), rec.files.get("channels"))
    if rec.kind == "nemar_zarr":
        store = NEMARZarrStore(rec.files["dataset_id"], rec.files["zarr_rel"], rec.files["group"])
        return store.read(max_shards=rec.files.get("max_shards"))
    raise ValueError(f"unknown kind {rec.kind}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="SAM40,PROTEUS,Shin2017B,ds007262,EEGMAT,ds007955")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", default=str(config.RESULTS))
    ap.add_argument("--max-windows-per-recording", type=int, default=0,
                    help="0 = use every window; >0 is a debugging cap")
    ap.add_argument("--limit-recordings", type=int, default=0,
                    help="0 = all recordings per dataset; >0 is a debugging cap")
    ap.add_argument("--skip-download", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    wanted = [d.strip() for d in args.datasets.split(",") if d.strip()]
    t0 = time.time()

    all_recs: list[datasets.Recording] = []
    for ds_name in wanted:
        if ds_name not in datasets.ALL_ADAPTERS:
            print(f"unknown dataset {ds_name}", file=sys.stderr)
            return 2
        recs = get_recordings(ds_name)
        if args.limit_recordings:
            recs = recs[:args.limit_recordings]
        print(f"[{ds_name}] {len(recs)} recordings, {sum(len(r.windows) for r in recs)} candidate windows", flush=True)
        all_recs.extend(recs)

    if not args.skip_download:
        print("Downloading source data...", flush=True)
        prefetch_sources(all_recs, args.workers)
    print(f"Sources ready in {time.time()-t0:.0f}s", flush=True)

    rows: list[dict] = []
    manifest_rows: list[dict] = []
    failures: list[dict] = []
    for ri, rec in enumerate(all_recs):
        try:
            channels, fs, data = load_recording(rec)
        except Exception as exc:  # noqa: BLE001
            failures.append({"dataset": rec.dataset, "subject": rec.subject, "session": rec.session,
                             "run": rec.run, "error": repr(exc)})
            print(f"  FAILED load {rec.dataset}/{rec.subject}/{rec.session}: {exc!r}", flush=True)
            continue
        try:
            data128 = harmonize.resample_to_target(data, fs)
        except Exception as exc:  # noqa: BLE001
            failures.append({"dataset": rec.dataset, "subject": rec.subject, "session": rec.session,
                             "run": rec.run, "error": f"resample: {exc!r}"})
            continue
        # Include the source task as well: PROTEUS stores BaselineOE and
        # BaselineCE in the same session under the same run number.
        task_tag = str(rec.meta.get("task", rec.session)).strip() or rec.session
        recording_id = f"{rec.dataset}/{rec.subject}/{rec.session}/{task_tag}/{rec.run}".strip("/")
        n_written = 0
        for wi, w in enumerate(rec.windows):
            if args.max_windows_per_recording and n_written >= args.max_windows_per_recording:
                break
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
            "source_path": rec.meta.get("source_path", ""),
            "fs_source": rec.fs_source,
            "n_channels_source": rec.n_channels_source,
            "n_windows": n_written,
            "license": rec.license,
        })
        if (ri + 1) % 50 == 0:
            print(f"  processed {ri+1}/{len(all_recs)} recordings, {len(rows)} windows, {time.time()-t0:.0f}s", flush=True)

    if not rows:
        print("No windows were produced.", file=sys.stderr)
        return 1

    df = pd.DataFrame(rows)
    # Stable column order: metadata first, then the harmonised features.
    meta_cols = [c for c in df.columns if c not in harmonize.FEATURE_NAMES]
    feature_cols = [c for c in harmonize.FEATURE_NAMES if c in df.columns]
    extra_feature_cols = [c for c in df.columns if c not in meta_cols and c not in feature_cols]
    df = df[meta_cols + feature_cols + extra_feature_cols]
    df.to_csv(out_dir / "unified_dataset.csv", index=False)
    pd.DataFrame(manifest_rows).to_csv(out_dir / "unified_manifest.csv", index=False)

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
    summary.to_csv(out_dir / "dataset_summary.csv", index=False)

    build_summary = {
        "n_windows": int(len(df)),
        "n_subjects": int(df["subject_id"].nunique()),
        "n_recordings": int(df["recording_id"].nunique()),
        "n_features": len(feature_cols),
        "feature_names": feature_cols,
        "datasets": {d: int((df["dataset"] == d).sum()) for d in wanted},
        "task_families": {k: int(v) for k, v in df["task_family"].value_counts().items()},
        "failures": failures,
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    (out_dir / "build_summary.json").write_text(json.dumps(build_summary, indent=2, ensure_ascii=False),
                                                encoding="utf-8")

    print("\n=== build complete ===")
    print(f"windows={len(df)} subjects={df['subject_id'].nunique()} features={len(feature_cols)}")
    print(summary.to_string(index=False))
    if failures:
        print(f"failures: {len(failures)} (see build_summary.json)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
