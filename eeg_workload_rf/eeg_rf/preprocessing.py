"""EEG-only preprocessing and epoching for ds007262 v1.1.0.

The chain mirrors the EEG branch of Stage 2 in the v1.0.6 benchmark:

1. read BrainVision and keep only the 19 EEG channels;
2. 50 Hz notch;
3. 2-40 Hz 3rd-order IIR Butterworth bandpass;
4. robust-z bad-channel detection (|z| > 5) plus flat channels (<0.5 uV),
   spherical-spline interpolation with a standard_1020 montage;
5. average reference;
6. six-second calculation epochs with the same missing-sample / coverage
   rejection rules used by Stage 3.

The optional ICA branch from the upstream code is intentionally not used:
it only targets ECG components via the ECG channel, and the present project
uses EEG-only input.  Pupil and ECG processing are outside scope.
"""
from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import mne
import numpy as np
import pandas as pd

from .features import (
    add_baseline_deltas,
    compute_eeg_roi_features,
    ensure_eeg_data_in_volts,
    normalize_ch_name,
)
from .trials import Trial, build_trial_table, read_events, read_dropout_events

CHANNEL_ALIASES = {
    "FP1": "Fp1",
    "FP2": "Fp2",
    "T3": "T7",
    "T4": "T8",
    "T5": "P7",
    "T6": "P8",
}
BASELINE_SECONDS = 60.0


@dataclass
class CleanedSubject:
    subject: str
    raw: mne.io.BaseRaw
    bad_channels: list[str]
    interpolated: bool
    channels: list[str]
    sfreq: float


def read_channels_tsv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def eeg_channel_names_from_tsv(path: Path) -> list[str]:
    rows = read_channels_tsv(path)
    return [row["name"].strip() for row in rows if (row.get("type") or "").strip().upper() == "EEG"]


def _bad_channel_indices(data_uv: np.ndarray) -> list[int]:
    if data_uv.size == 0:
        return []
    std = np.std(data_uv, axis=1)
    med = float(np.median(std))
    mad = float(np.median(np.abs(std - med)))
    scale = 1.4826 * mad if mad > 0 else float(np.std(std))
    z = np.abs((std - med) / (scale + 1e-9))
    bad_hi = np.where(z > 5.0)[0].tolist()
    bad_flat = np.where(std < 0.5)[0].tolist()
    return sorted(set(bad_hi + bad_flat))


def clean_eeg(
    raw: mne.io.BaseRaw,
    eeg_names: list[str],
    *,
    notch_hz: float = 50.0,
    l_freq: float = 2.0,
    h_freq: float = 40.0,
    butter_order: int = 3,
    interpolate_bads: bool = True,
) -> tuple[mne.io.BaseRaw, dict[str, Any]]:
    """Run the upstream EEG cleaning chain on a loaded BrainVision recording."""
    raw = raw.copy()
    present_eeg = [name for name in eeg_names if name in raw.ch_names]
    missing = [name for name in eeg_names if name not in raw.ch_names]
    if not present_eeg:
        raise ValueError("No requested EEG channels were found")
    raw.pick(present_eeg)

    # v1.1.0 contains large DC offsets in the stored BrainVision data
    # (pre-filter p95 is ~1.4 V at these electrodes, while the post-filter
    # EEG is tens of microvolts).  The v1.0.6 upstream code applied its
    # amplitude-based uV->V heuristic *before* filtering, which fails on such
    # files and makes every channel look flat.  MNE already parses the
    # BrainVision header and returns volts, so filter first and use the
    # defensive heuristic only on the filtered signal.
    if notch_hz and notch_hz < raw.info["sfreq"] / 2.0:
        raw.notch_filter(freqs=[notch_hz], picks="eeg", verbose="ERROR")
    raw.filter(
        l_freq=l_freq,
        h_freq=h_freq,
        picks="eeg",
        method="iir",
        iir_params={"order": int(butter_order), "ftype": "butter"},
        verbose="ERROR",
    )
    raw._data, unit_info = ensure_eeg_data_in_volts(raw._data)

    # Rename legacy 10-20 labels before applying the standard montage.
    rename = {old: new for old, new in CHANNEL_ALIASES.items() if old in raw.ch_names and new not in raw.ch_names}
    if rename:
        raw.rename_channels(rename)

    data_uv = raw.get_data() * 1e6
    bads = [raw.ch_names[i] for i in _bad_channel_indices(data_uv)]
    raw.info["bads"] = bads
    montage_applied = False
    try:
        raw.set_montage("standard_1020", on_missing="ignore", verbose="ERROR")
        montage_applied = True
    except Exception:
        montage_applied = False

    interpolated = False
    if interpolate_bads and bads:
        try:
            raw.interpolate_bads(reset_bads=False, verbose="ERROR")
            interpolated = True
        except Exception:
            pass

    raw.set_eeg_reference("average", projection=False, verbose="ERROR")
    info = {
        "channels": list(raw.ch_names),
        "bad_channels": bads,
        "interpolated": interpolated,
        "montage_applied": montage_applied,
        "missing_channels": missing,
        "sfreq_hz": float(raw.info["sfreq"]),
        "notch_hz": float(notch_hz),
        "bandpass_hz": [float(l_freq), float(h_freq)],
        "unit_input": unit_info.get("input_unit_inferred"),
        "unit_scale_applied": bool(unit_info.get("scale_applied")),
    }
    return raw, info


def load_and_clean_subject(bids_root: Path, subject: str) -> tuple[CleanedSubject, dict[str, Any]]:
    sub_dir = bids_root / subject
    channels_tsv = next((sub_dir / "eeg").glob("*_channels.tsv"))
    raw_path = next((sub_dir / "eeg").glob("*_eeg.vhdr"))
    eeg_names = eeg_channel_names_from_tsv(channels_tsv)
    raw = mne.io.read_raw_brainvision(raw_path, preload=True, verbose="ERROR")
    cleaned, info = clean_eeg(raw, eeg_names)
    info.update(
        {
            "participant_id": subject,
            "n_channels": len(cleaned.ch_names),
            "source_vhdr": str(raw_path),
        }
    )
    return CleanedSubject(subject, cleaned, info["bad_channels"], info["interpolated"], info["channels"], info["sfreq_hz"]), info


def _find_first_marker_onset(events: list[dict[str, str]], trial_type: str) -> float | None:
    onsets = [
        float(row["onset"])
        for row in events
        if (row.get("trial_type") or "").strip() == trial_type and (row.get("onset") or "").strip()
    ]
    return min(onsets) if onsets else None


def compute_baseline_roi_abs(
    raw: mne.io.BaseRaw,
    events_path: Path,
    baseline_seconds: float = BASELINE_SECONDS,
) -> tuple[dict[str, dict[str, float]], dict[str, Any]]:
    """Compute the subject's ROI band powers in the 60-s baseline after tutorial start.

    The dataset README describes a 60-second baseline; the upstream Stage 1
    uses the first ``started_tutorial_artihmetic`` marker as its start.  We
    use the same anchor.  Stage 4's relative features in the upstream code
    instead anchor on ``started_arithmetic``; that discrepancy is documented
    in the results README.
    """
    events = read_events(events_path)
    start = _find_first_marker_onset(events, "started_tutorial_artihmetic")
    if start is None:
        start = _find_first_marker_onset(events, "started_arithmetic")
    if start is None:
        return {}, {"baseline_start_s": None, "baseline_end_s": None, "reason": "no_marker"}
    end = start + baseline_seconds
    times = raw.times
    idx = np.where((times >= start) & (times < end))[0]
    if idx.size < 16:
        return {}, {"baseline_start_s": float(start), "baseline_end_s": float(end), "reason": "too_few_samples"}
    data = raw.get_data()[:, idx].astype(np.float64)
    _, roi_abs = compute_eeg_roi_features(data, float(raw.info["sfreq"]), list(raw.ch_names))
    return roi_abs, {"baseline_start_s": float(start), "baseline_end_s": float(end), "reason": "ok"}


def _coverage(n_samples: int, duration_s: float, sfreq: float) -> float:
    if duration_s <= 0 or sfreq <= 0:
        return 0.0
    expected = max(1, int(round(duration_s * sfreq)))
    return float(n_samples) / float(expected)


def extract_epochs_and_features(
    cleaned: CleanedSubject,
    trials: list[Trial],
    baseline_roi_abs: dict[str, dict[str, float]],
    *,
    min_coverage: float = 0.80,
    max_dropped_samples: float = 35.0,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Extract kept epochs as feature rows plus a rejection log."""
    raw = cleaned.raw
    times = raw.times
    sfreq = cleaned.sfreq
    feature_rows: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    for trial in trials:
        idx = np.where((times >= trial.calc_start_s) & (times < trial.calc_end_s))[0]
        duration = trial.calc_end_s - trial.calc_start_s
        coverage = _coverage(idx.size, duration, sfreq)
        reason = ""
        if idx.size < 2:
            reason = "too_few_samples"
        elif coverage < min_coverage:
            reason = "low_coverage"
        elif trial.dropped_samples_calc > max_dropped_samples:
            reason = "dropped_samples_threshold"
        base_row = {
            "participant_id": trial.participant_id,
            "trial_index": trial.trial_index,
            "block": trial.block,
            "is_tutorial": trial.is_tutorial,
            "difficulty_range": trial.difficulty_range,
            "outcome": trial.outcome,
            "response_accuracy": trial.response_accuracy,
            "response_time_s": trial.response_time_s,
            "calc_start_s": trial.calc_start_s,
            "calc_end_s": trial.calc_end_s,
            "dropped_samples_calc": trial.dropped_samples_calc,
            "n_samples": int(idx.size),
            "coverage": coverage,
            "sfreq_hz": sfreq,
            "bad_channels": ";".join(cleaned.bad_channels),
        }
        if reason:
            row = dict(base_row)
            row["reject_reason"] = reason
            rejected.append(row)
            continue
        data = raw.get_data()[:, idx].astype(np.float64)
        features, roi_abs = compute_eeg_roi_features(data, sfreq, cleaned.channels)
        features = add_baseline_deltas(features, roi_abs, baseline_roi_abs)
        row = dict(base_row)
        row["reject_reason"] = ""
        row.update(features)
        feature_rows.append(row)
    return feature_rows, rejected


def build_condition_blocks(
    segments_path: Path,
    out_path: Path,
    *,
    include_tutorial: bool = False,
) -> pd.DataFrame:
    """Aggregate all kept trials of one person x difficulty into one row.

    A literal whole-recording workload label does not exist in ds007262:
    every 690-s recording contains all seven difficulty bands.  The closest
    label-consistent "whole person block" is therefore all main trials of
    one difficulty for one participant (nine trials in the released data).
    Features are averaged over the kept trials; ``n_trials_used`` records how
    many contributed.
    """
    df = pd.read_csv(segments_path)
    if not include_tutorial:
        df = df[df["is_tutorial"].astype(str).str.lower() != "true"].copy()
    feature_cols = [c for c in df.columns if c.startswith("eeg_")]
    if df.empty or not feature_cols:
        raise ValueError(f"No feature rows in {segments_path}")
    grouped = df.groupby(["participant_id", "difficulty_range"], sort=True)
    agg = grouped[feature_cols].mean()
    meta = grouped.agg(
        n_trials_used=("trial_index", "size"),
        n_trials_expected=("trial_index", lambda s: 9),
        dropped_samples_mean=("dropped_samples_calc", "mean"),
        coverage_mean=("coverage", "mean"),
        bad_channels=("bad_channels", lambda s: ";".join(sorted(set(str(x) for x in s if str(x))))),
    )
    out = meta.join(agg).reset_index()
    out["block_kind"] = "person_x_difficulty_mean_features"
    out.to_csv(out_path, index=False, float_format="%.10g")
    return out


def build_full_recording_subject_table(
    segments_path: Path,
    out_path: Path,
) -> pd.DataFrame:
    """One averaged feature row per participant over all kept main trials.

    This table has no workload label (all seven difficulty bands are present
    in every row); it is written for diagnostic use only.
    """
    df = pd.read_csv(segments_path)
    df = df[df["is_tutorial"].astype(str).str.lower() != "true"].copy()
    feature_cols = [c for c in df.columns if c.startswith("eeg_")]
    grouped = df.groupby("participant_id", sort=True)
    agg = grouped[feature_cols].mean()
    meta = grouped.agg(
        n_trials_used=("trial_index", "size"),
        dropped_samples_mean=("dropped_samples_calc", "mean"),
        coverage_mean=("coverage", "mean"),
    )
    out = meta.join(agg).reset_index()
    out.to_csv(out_path, index=False, float_format="%.10g")
    return out


def process_dataset(
    bids_root: Path,
    out_dir: Path,
    *,
    subjects: Iterable[str] | None = None,
    window_seconds: float = 6.0,
    min_coverage: float = 0.80,
    max_dropped_samples: float = 35.0,
    save_cleaned: bool = True,
) -> dict[str, Any]:
    """Run cleaning/epoching for all subjects and write feature/QC artefacts."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cleaned_dir = out_dir / "cleaned"
    cleaned_dir.mkdir(parents=True, exist_ok=True)
    all_subjects = sorted(p.name for p in bids_root.glob("sub-*") if p.is_dir())
    wanted = set(subjects) if subjects else None
    if wanted:
        all_subjects = [s for s in all_subjects if s in wanted]

    all_features: list[dict[str, Any]] = []
    all_rejected: list[dict[str, Any]] = []
    all_trials: list[dict[str, Any]] = []
    subject_qc: list[dict[str, Any]] = []
    preprocess_rows: list[dict[str, Any]] = []

    for num, subject in enumerate(all_subjects, start=1):
        print(f"[{num}/{len(all_subjects)}] {subject}")
        cleaned, clean_info = load_and_clean_subject(bids_root, subject)
        events_path = next((bids_root / subject / "eeg").glob("*_events.tsv"))
        trials, trial_summary = build_trial_table(events_path, subject, window_seconds=window_seconds)
        baseline_roi, baseline_info = compute_baseline_roi_abs(cleaned.raw, events_path)

        features, rejected = extract_epochs_and_features(
            cleaned,
            trials,
            baseline_roi,
            min_coverage=min_coverage,
            max_dropped_samples=max_dropped_samples,
        )
        all_features.extend(features)
        all_rejected.extend(rejected)
        for trial in trials:
            row = trial.to_dict()
            row["reject_reason"] = ""
            all_trials.append(row)

        if save_cleaned:
            out_path = cleaned_dir / f"{subject}_task-arithmetic_desc-preproc_eeg.fif"
            cleaned.raw.save(out_path, overwrite=True, fmt="single", verbose="ERROR")

        main_kept = [r for r in features if not r["is_tutorial"]]
        tutorial_kept = [r for r in features if r["is_tutorial"]]
        qc_row = dict(trial_summary)
        qc_row.update(
            {
                "kept_segments": len(features),
                "kept_main": len(main_kept),
                "kept_tutorial": len(tutorial_kept),
                "rejected_segments": len(rejected),
                "bad_channels": ";".join(cleaned.bad_channels),
                "n_bad_channels": len(cleaned.bad_channels),
                "interpolated": cleaned.interpolated,
                "baseline_start_s": baseline_info.get("baseline_start_s"),
                "baseline_end_s": baseline_info.get("baseline_end_s"),
                "baseline_reason": baseline_info.get("reason"),
            }
        )
        # Keep one row; trial_summary's anomalies list is not tabular, so
        # serialize it for the CSV.
        qc_row["anomalies"] = " | ".join(qc_row.get("anomalies", []))
        qc_row["qc_flags"] = " | ".join(qc_row.get("qc_flags", []))
        subject_qc.append(qc_row)
        preprocess_rows.append(clean_info)

    features_df = pd.DataFrame(all_features)
    if not features_df.empty:
        # Drop metadata that is not useful in the numeric feature table.
        feature_cols = [c for c in features_df.columns if c.startswith("eeg_")]
        for col in feature_cols:
            features_df[col] = pd.to_numeric(features_df[col], errors="coerce")
        features_df.to_csv(out_dir / "features_segments.csv", index=False, float_format="%.10g")
    pd.DataFrame(all_rejected).to_csv(out_dir / "epoch_rejections.csv", index=False, float_format="%.10g")
    pd.DataFrame(all_trials).to_csv(out_dir / "trials_all.csv", index=False, float_format="%.10g")
    pd.DataFrame(subject_qc).to_csv(out_dir / "subject_qc.csv", index=False, float_format="%.10g")
    pd.DataFrame(preprocess_rows).to_csv(out_dir / "preprocess_log.csv", index=False)

    block_path = out_dir / "features_condition_blocks.csv"
    blocks_df = build_condition_blocks(out_dir / "features_segments.csv", block_path)
    subject_path = out_dir / "features_full_recording_subject_means.csv"
    subject_df = build_full_recording_subject_table(out_dir / "features_segments.csv", subject_path)

    summary = {
        "bids_root": str(bids_root),
        "dataset_version": "ds007262 v1.1.0",
        "n_subjects": len(all_subjects),
        "subjects": all_subjects,
        "window_seconds": window_seconds,
        "min_coverage": min_coverage,
        "max_dropped_samples": max_dropped_samples,
        "n_trials": len(all_trials),
        "n_feature_rows": len(all_features),
        "n_main_feature_rows": int(sum(1 for r in all_features if not r["is_tutorial"])),
        "n_tutorial_feature_rows": int(sum(1 for r in all_features if r["is_tutorial"])),
        "n_rejected": len(all_rejected),
        "n_feature_columns": int(sum(1 for c in features_df.columns if c.startswith("eeg_"))),
        "features_file": str(out_dir / "features_segments.csv"),
        "condition_blocks_file": str(block_path),
        "n_condition_blocks": int(len(blocks_df)),
        "full_recording_subject_table": str(subject_path),
        "n_full_recording_subject_rows": int(len(subject_df)),
        "cleaned_dir": str(cleaned_dir),
        "upstream_reference": (
            "LMBooth/Arithmetic_Workload_Estimation commit "
            "a26b91d6a212a49d78affc2e58253924097d8768 (README targets ds007262 v1.0.6)"
        ),
    }
    (out_dir / "preprocess_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary
