#!/usr/bin/env python
"""Compute EEG QC reports and write QC-filtered training tables.

Run after preprocessing:
    python qc.py --preprocessed artifacts/preprocessed
"""
from __future__ import annotations

import argparse
from pathlib import Path

from eeg_rf.qc import build_qc_report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preprocessed", default="artifacts/preprocessed")
    parser.add_argument("--gross-ptp-uv", type=float, default=1000.0)
    parser.add_argument("--no-filtered", action="store_true")
    args = parser.parse_args()
    summary = build_qc_report(
        Path(args.preprocessed),
        gross_ptp_uv=args.gross_ptp_uv,
        write_filtered=not args.no_filtered,
    )
    print(
        f"QC complete: all={summary['n_all']}, soft={summary['soft_pass']}, "
        f"strict={summary['strict_pass']}, gross artifacts (main)={summary['gross_artifacts_main']}"
    )
    print("strict retained:", ", ".join(summary["strict_ids"]))
    print("strict excluded:", ", ".join(summary["excluded_strict"]))


if __name__ == "__main__":
    main()
