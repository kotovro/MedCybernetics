#!/usr/bin/env python
"""Preprocess ds007262 v1.1.0 EEG and write segment/condition-block features.

Usage (run from the eeg_workload_rf directory):
    python download_dataset.py --out data/ds007262
    python preprocess.py --bids-root data/ds007262 --out artifacts/preprocessed
"""
from __future__ import annotations

import argparse
from pathlib import Path

from eeg_rf.preprocessing import process_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--bids-root",
        default="data/ds007262",
        help="Local BIDS root of ds007262 v1.1.0 (default: data/ds007262).",
    )
    parser.add_argument(
        "--out",
        default="artifacts/preprocessed",
        help="Output directory for features/QC artefacts (default: artifacts/preprocessed).",
    )
    parser.add_argument("--subjects", nargs="*", default=None, help="Optional subject subset.")
    parser.add_argument("--window-seconds", type=float, default=6.0)
    parser.add_argument("--min-coverage", type=float, default=0.80)
    parser.add_argument("--max-dropped-samples", type=float, default=35.0)
    parser.add_argument(
        "--no-save-cleaned",
        action="store_true",
        help="Do not write cleaned continuous FIF files (smaller artefacts).",
    )
    args = parser.parse_args()
    process_dataset(
        Path(args.bids_root).resolve(),
        Path(args.out).resolve(),
        subjects=args.subjects,
        window_seconds=args.window_seconds,
        min_coverage=args.min_coverage,
        max_dropped_samples=args.max_dropped_samples,
        save_cleaned=not args.no_save_cleaned,
    )


if __name__ == "__main__":
    main()
