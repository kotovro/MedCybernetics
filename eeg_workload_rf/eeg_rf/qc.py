"""Post-preprocessing QC for the EEG-only ds007262 experiment.

The QC has two levels:

* ``soft`` (upstream Stage-1-like): complete event structure and acceptable
  dropped-sample burden (mean <= 20 and p95 <= 35 samples per main trial);
* ``strict`` (paper-compatible EEG set): soft QC **and** no rejected main
  trial.  This yields 13 participants, matching the EEG participant set
  reported in the 2026 benchmark paper (16 after union QC, minus sub-011,
  sub-013 and sub-020).

An independent epoch-level amplitude check is also computed: a trial whose
largest channel peak-to-peak exceeds ``--gross-ptp-uv`` (default 1000 uV) is
marked as a gross artifact.  It is reported and can be filtered separately;
it is not silently folded into the upstream-compatible ``strict`` set.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import mne
import numpy as np
import pandas as pd

from .preprocessing import build_condition_blocks

EXCLUDED_SOFT_REASONS = {
    "event": "marker/event integrity failed",
    "dropout": "main-trial dropped-sample burden above upstream thresholds",
    "missing": "missing required event fields",
}


def _bool(value: Any) -> bool:
    return str(value).strip().lower() in {"true", "1", "yes"}


def compute_epoch_amplitude_metrics(
    trials_path: Path,
    cleaned_dir: Path,
    *,
    gross_ptp_uv: float = 1000.0,
) -> pd.DataFrame:
    """Compute peak-to-peak / RMS QC metrics for every parsed trial window."""
    trials = pd.read_csv(trials_path)
    rows: list[dict[str, Any]] = []
    for subject, sub_trials in trials.groupby("participant_id", sort=True):
        fif = cleaned_dir / f"{subject}_task-arithmetic_desc-preproc_eeg.fif"
        if not fif.exists():
            for _, trial in sub_trials.iterrows():
                rows.append(
                    {
                        "participant_id": subject,
                        "trial_index": int(trial["trial_index"]),
                        "is_tutorial": _bool(trial["is_tutorial"]),
                        "difficulty_range": trial["difficulty_range"],
                        "amplitude_status": "missing_cleaned_fif",
                    }
                )
            continue
        raw = mne.io.read_raw_fif(fif, preload=True, verbose="ERROR")
        times = raw.times
        for _, trial in sub_trials.iterrows():
            start = float(trial["calc_start_s"])
            end = float(trial["calc_end_s"])
            idx = np.where((times >= start) & (times < end))[0]
            base = {
                "participant_id": subject,
                "trial_index": int(trial["trial_index"]),
                "is_tutorial": _bool(trial["is_tutorial"]),
                "difficulty_range": trial["difficulty_range"],
                "calc_start_s": start,
                "calc_end_s": end,
                "n_samples": int(idx.size),
            }
            if idx.size < 2:
                base.update({"amplitude_status": "too_few_samples"})
                rows.append(base)
                continue
            data_uv = raw.get_data()[:, idx].astype(np.float64) * 1e6
            channel_ptp = np.ptp(data_uv, axis=1)
            base.update(
                {
                    "amplitude_status": "ok",
                    "max_ptp_uv": float(np.max(channel_ptp)),
                    "median_ptp_uv": float(np.median(channel_ptp)),
                    "max_abs_uv": float(np.max(np.abs(data_uv))),
                    "median_rms_uv": float(np.median(np.sqrt(np.mean(data_uv**2, axis=1)))),
                    "gross_artifact": bool(float(np.max(channel_ptp)) > gross_ptp_uv),
                }
            )
            rows.append(base)
    return pd.DataFrame(rows)


def build_qc_report(
    preprocess_dir: Path,
    *,
    gross_ptp_uv: float = 1000.0,
    write_filtered: bool = True,
) -> dict[str, Any]:
    preprocess_dir = preprocess_dir.resolve()
    subject_qc = pd.read_csv(preprocess_dir / "subject_qc.csv")
    trials = pd.read_csv(preprocess_dir / "trials_all.csv")
    segments = pd.read_csv(preprocess_dir / "features_segments.csv")

    epoch_metrics = compute_epoch_amplitude_metrics(
        preprocess_dir / "trials_all.csv",
        preprocess_dir / "cleaned",
        gross_ptp_uv=gross_ptp_uv,
    )
    epoch_metrics.to_csv(preprocess_dir / "qc_epoch_metrics.csv", index=False, float_format="%.6g")

    # Subject-level amplitude summaries on main trials.
    main_epochs = epoch_metrics[
        ~epoch_metrics["is_tutorial"].astype(bool)
        & (epoch_metrics["amplitude_status"] == "ok")
    ].copy()
    kept_keys = set(
        zip(
            segments.loc[~segments["is_tutorial"].astype(bool), "participant_id"],
            segments.loc[~segments["is_tutorial"].astype(bool), "trial_index"].astype(int),
        )
    )
    main_epochs["kept"] = [
        (pid, int(ti)) in kept_keys
        for pid, ti in zip(main_epochs["participant_id"], main_epochs["trial_index"])
    ]

    def amp_summary(group: pd.DataFrame, prefix: str) -> dict[str, Any]:
        if group.empty:
            return {
                f"{prefix}_n": 0,
                f"{prefix}_max_ptp_median_uv": None,
                f"{prefix}_max_ptp_p95_uv": None,
                f"{prefix}_gross_n": 0,
                f"{prefix}_gross_fraction": None,
            }
        return {
            f"{prefix}_n": int(len(group)),
            f"{prefix}_max_ptp_median_uv": float(group["max_ptp_uv"].median()),
            f"{prefix}_max_ptp_p95_uv": float(group["max_ptp_uv"].quantile(0.95)),
            f"{prefix}_gross_n": int(group["gross_artifact"].sum()),
            f"{prefix}_gross_fraction": float(group["gross_artifact"].mean()),
        }

    report_rows: list[dict[str, Any]] = []
    for _, row in subject_qc.iterrows():
        sub = row["participant_id"]
        sub_all = main_epochs[main_epochs["participant_id"] == sub]
        sub_kept = sub_all[sub_all["kept"]]
        amp_all = amp_summary(sub_all, "main")
        amp_kept = amp_summary(sub_kept, "kept_main")

        def int_or_none(value: Any) -> int | None:
            try:
                if value is None or (isinstance(value, float) and np.isnan(value)):
                    return None
                return int(float(value))
            except (TypeError, ValueError):
                return None

        total = int_or_none(row.get("total_trials"))
        main_n = int_or_none(row.get("main_trials"))
        tut_n = int_or_none(row.get("tutorial_trials"))
        started = int_or_none(row.get("started_arithmetic"))
        finished = int_or_none(row.get("finished_arithmetic"))
        started_tut = int_or_none(row.get("started_tutorial"))
        finished_tut = int_or_none(row.get("finished_tutorial"))
        event_ok = (
            total == 70
            and main_n == 63
            and tut_n == 7
            and started == 1
            and finished == 1
            and started_tut == 1
            and finished_tut == 1
        )
        drop_mean = float(row["dropped_samples_main_mean"]) if pd.notna(row["dropped_samples_main_mean"]) else None
        drop_p95 = float(row["dropped_samples_main_p95"]) if pd.notna(row["dropped_samples_main_p95"]) else None
        dropout_ok = (
            drop_mean is not None
            and drop_p95 is not None
            and drop_mean <= 20.0
            and drop_p95 <= 35.0
        )
        soft_pass = bool(event_ok and dropout_ok)
        kept_main = int_or_none(row.get("kept_main")) or 0
        strict_pass = bool(soft_pass and kept_main == 63)

        reasons: list[str] = []
        if not event_ok:
            reasons.append("event_integrity")
        if not dropout_ok:
            reasons.append("dropped_samples")
        if soft_pass and not strict_pass:
            reasons.append("rejected_main_trials")
        out = dict(row)
        out.update(amp_all)
        out.update(amp_kept)
        out.update(
            {
                "event_integrity_pass": event_ok,
                "dropout_pass": dropout_ok,
                "qc_soft_pass": soft_pass,
                "qc_strict_pass": strict_pass,
                "qc_exclusion_reasons": " | ".join(reasons),
                "rejected_main": (main_n or 0) - kept_main,
                "kept_main_fraction": (float(kept_main) / float(main_n)) if main_n else None,
                "gross_artifact_threshold_uv": gross_ptp_uv,
            }
        )
        report_rows.append(out)

    subject_report = pd.DataFrame(report_rows)
    subject_report.to_csv(
        preprocess_dir / "qc_subject_report.csv", index=False, float_format="%.10g"
    )

    soft_ids = sorted(subject_report.loc[subject_report["qc_soft_pass"], "participant_id"].tolist())
    strict_ids = sorted(subject_report.loc[subject_report["qc_strict_pass"], "participant_id"].tolist())
    all_ids = sorted(subject_report["participant_id"].tolist())
    excluded_soft = sorted(set(all_ids) - set(soft_ids))
    excluded_strict = sorted(set(all_ids) - set(strict_ids))

    # Attach epoch-level metrics to the feature rows and write QC-filtered
    # tables for downstream training.
    merged = segments.merge(
        epoch_metrics[
            [
                "participant_id",
                "trial_index",
                "amplitude_status",
                "max_ptp_uv",
                "median_ptp_uv",
                "max_abs_uv",
                "median_rms_uv",
                "gross_artifact",
            ]
        ],
        on=["participant_id", "trial_index"],
        how="left",
    )

    filtered_files: dict[str, Any] = {}
    if write_filtered:
        sets = {
            "qc13": (strict_ids, False),
            "qc13_amp": (strict_ids, True),
            "qc15": (soft_ids, False),
        }
        for name, (ids, drop_gross) in sets.items():
            sub = merged[merged["participant_id"].isin(ids)].copy()
            if drop_gross:
                sub = sub[~sub["gross_artifact"].fillna(False).astype(bool)].copy()
            seg_path = preprocess_dir / f"features_segments_{name}.csv"
            sub.to_csv(seg_path, index=False, float_format="%.10g")
            block_path = preprocess_dir / f"features_condition_blocks_{name}.csv"
            blocks = build_condition_blocks(seg_path, block_path)
            filtered_files[name] = {
                "segments": str(seg_path),
                "condition_blocks": str(block_path),
                "n_segments": int(len(sub)),
                "n_main_segments": int((~sub["is_tutorial"].astype(bool)).sum()),
                "n_condition_blocks": int(len(blocks)),
                "drop_gross": bool(drop_gross),
            }

    summary = {
        "n_all": len(all_ids),
        "soft_pass": len(soft_ids),
        "strict_pass": len(strict_ids),
        "soft_ids": soft_ids,
        "strict_ids": strict_ids,
        "excluded_soft": excluded_soft,
        "excluded_strict": excluded_strict,
        "gross_artifact_threshold_uv": gross_ptp_uv,
        "gross_artifacts_all_trials": int(epoch_metrics["gross_artifact"].fillna(False).sum())
        if "gross_artifact" in epoch_metrics
        else 0,
        "gross_artifacts_main": int(main_epochs["gross_artifact"].sum()),
        "qc_report": str(preprocess_dir / "qc_subject_report.csv"),
        "epoch_metrics": str(preprocess_dir / "qc_epoch_metrics.csv"),
        "filtered": filtered_files,
    }
    (preprocess_dir / "qc_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return summary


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
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
