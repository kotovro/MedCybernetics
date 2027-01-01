"""Trial-table construction from ds007262 BIDS events.

This is a compact adaptation of Stage 0 (``build_trial_table.py``) from the
v1.0.6 benchmark repository.  The event pairing rules are kept equivalent:

* a cue marker (``1_5_2_4``) starts the answer/response interval;
* the following outcome event for the same difficulty range closes that
  interval and supplies ``is_tutorial``, ``outcome`` and ``response_accuracy``;
* the six-second calculation window precedes the cue marker.

For the released v1.1.0 events, onsets are already relative to the EEG start
(the dataset README states this explicitly), so no extra time shift is
applied here.
"""
from __future__ import annotations

import csv
import re
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

CUE_TRIAL_RE = re.compile(r"^(?P<q1>\d+)_(?P<q1d>\d+)_(?P<q2>\d+)_(?P<q2d>\d+)$")
DIFFICULTY_RANGE_RE = re.compile(r"^(?P<qmin>\d+(?:\.\d+)?)-(?P<qmax>\d+(?:\.\d+)?)$")


@dataclass(frozen=True)
class Trial:
    participant_id: str
    trial_index: int
    block: str
    is_tutorial: bool
    difficulty_range: str
    outcome: str
    response_accuracy: int | None
    cue_onset_s: float
    calc_start_s: float
    calc_end_s: float
    answer_start_s: float
    answer_end_s: float
    response_time_s: float
    dropped_samples_calc: float
    trial_duration_s: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _as_float(value: str | None) -> float | None:
    if value is None:
        return None
    text = value.strip()
    if not text or text.lower() == "n/a":
        return None
    try:
        number = float(text)
    except ValueError:
        return None
    return number if np.isfinite(number) else None


def _as_int(value: str | None) -> int | None:
    number = _as_float(value)
    if number is None:
        return None
    return int(number)


def _as_bool(value: str | None) -> bool:
    return (value or "").strip().lower() in {"true", "1", "yes"}


def _cue_to_difficulty(trial_type: str) -> str | None:
    match = CUE_TRIAL_RE.match(trial_type.strip())
    if not match:
        return None
    return (
        f"{int(match.group('q1'))}.{int(match.group('q1d'))}"
        f"-{int(match.group('q2'))}.{int(match.group('q2d'))}"
    )


def _is_outcome_trial(row: dict[str, str]) -> bool:
    if not (row.get("difficulty_range") or "").strip():
        return False
    if (row.get("outcome") or "").strip() not in {"Correct", "Wrong"}:
        return False
    if _as_int(row.get("response_accuracy")) not in {0, 1}:
        return False
    return True


def read_events(events_path: Path) -> list[dict[str, str]]:
    with events_path.open("r", encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
    for idx, row in enumerate(rows):
        row["_row_index"] = str(idx + 1)
    return rows


def read_dropout_events(events: list[dict[str, str]]) -> tuple[np.ndarray, np.ndarray]:
    onsets: list[float] = []
    counts: list[float] = []
    for row in events:
        if (row.get("trial_type") or "").strip() != "dropped_samples":
            continue
        onset = _as_float(row.get("onset"))
        count = _as_int(row.get("dropped_samples"))
        if onset is None or count is None or count < 0:
            continue
        onsets.append(onset)
        counts.append(float(count))
    if not onsets:
        return np.array([], dtype=float), np.array([], dtype=float)
    order = np.argsort(np.asarray(onsets))
    return np.asarray(onsets)[order], np.asarray(counts)[order]


def sum_dropped_between(
    drop_onsets: np.ndarray,
    drop_counts: np.ndarray,
    start_s: float,
    end_s: float,
) -> float:
    if drop_onsets.size == 0:
        return 0.0
    lo = int(np.searchsorted(drop_onsets, start_s, side="left"))
    hi = int(np.searchsorted(drop_onsets, end_s, side="left"))
    return float(np.sum(drop_counts[lo:hi]))


def build_trial_table(
    events_path: Path,
    participant_id: str | None = None,
    window_seconds: float = 6.0,
) -> tuple[list[Trial], dict[str, Any]]:
    """Return the canonical trial table and a summary for one participant."""
    events = read_events(events_path)
    subject = participant_id or events_path.parents[1].name
    drop_onsets, drop_counts = read_dropout_events(events)

    pending_cues: dict[str, list[float]] = defaultdict(list)
    trials: list[Trial] = []
    anomalies: list[str] = []
    marker_counts: dict[str, int] = defaultdict(int)
    n_cue_markers = 0
    n_outcome_markers = 0

    for row in events:
        trial_type = (row.get("trial_type") or "").strip()
        onset = _as_float(row.get("onset"))
        if onset is None:
            continue

        marker_counts[trial_type] += 1
        cue_difficulty = _cue_to_difficulty(trial_type)
        if cue_difficulty is not None:
            pending_cues[cue_difficulty].append(onset)
            n_cue_markers += 1
            continue
        if not _is_outcome_trial(row):
            continue
        n_outcome_markers += 1

        difficulty_range = (row.get("difficulty_range") or "").strip()
        queued = pending_cues.get(difficulty_range, [])
        if not queued:
            anomalies.append(
                f"Outcome without matching cue ({difficulty_range}) at events row {row.get('_row_index')}."
            )
            continue
        cue_onset = queued.pop(0)
        calc_start = cue_onset - window_seconds
        calc_end = cue_onset
        response_time = onset - cue_onset
        if response_time < 0:
            anomalies.append(f"Negative response time at events row {row.get('_row_index')}.")
        dropped = sum_dropped_between(drop_onsets, drop_counts, calc_start, calc_end)
        trials.append(
            Trial(
                participant_id=subject,
                trial_index=len(trials) + 1,
                block="tutorial" if _as_bool(row.get("istutorial")) else "main",
                is_tutorial=_as_bool(row.get("istutorial")),
                difficulty_range=difficulty_range,
                outcome=(row.get("outcome") or "").strip(),
                response_accuracy=_as_int(row.get("response_accuracy")),
                cue_onset_s=cue_onset,
                calc_start_s=calc_start,
                calc_end_s=calc_end,
                answer_start_s=cue_onset,
                answer_end_s=onset,
                response_time_s=response_time,
                dropped_samples_calc=dropped,
                trial_duration_s=window_seconds,
            )
        )

    unmatched_cues = sum(len(queue) for queue in pending_cues.values())
    if unmatched_cues:
        anomalies.append(f"Unmatched cue markers: {unmatched_cues}.")
    if n_cue_markers != 70:
        anomalies.append(f"Expected 70 cue markers, got {n_cue_markers}.")
    if n_outcome_markers != 70:
        anomalies.append(f"Expected 70 outcome markers, got {n_outcome_markers}.")

    main_trials = [t for t in trials if not t.is_tutorial]
    summary: dict[str, Any] = {
        "participant_id": subject,
        "events_file": str(events_path),
        "total_trials": len(trials),
        "main_trials": len(main_trials),
        "tutorial_trials": len(trials) - len(main_trials),
        "cue_markers": n_cue_markers,
        "outcome_markers": n_outcome_markers,
        "started_arithmetic": int(marker_counts.get("started_arithmetic", 0)),
        "finished_arithmetic": int(marker_counts.get("finished_arithmetic", 0)),
        "started_tutorial": int(marker_counts.get("started_tutorial_artihmetic", 0)),
        "finished_tutorial": int(marker_counts.get("finished_tutorial_arithmetic", 0)),
        "dropout_rows": int(marker_counts.get("dropped_samples", 0)),
        "dropped_samples_main_mean": (
            float(np.mean([t.dropped_samples_calc for t in main_trials])) if main_trials else None
        ),
        "dropped_samples_main_p95": (
            float(np.percentile([t.dropped_samples_calc for t in main_trials], 95))
            if main_trials
            else None
        ),
        "anomalies": anomalies,
    }
    # Flags mirror the Stage-1 checks in the upstream repository for the
    # parts that are meaningful for an EEG-only analysis.
    flags: list[str] = []
    if len(trials) != 70:
        flags.append(f"trial_count={len(trials)}")
    if len(main_trials) != 63:
        flags.append(f"main_trial_count={len(main_trials)}")
    if summary["tutorial_trials"] != 7:
        flags.append(f"tutorial_trial_count={summary['tutorial_trials']}")
    if summary["started_arithmetic"] != 1:
        flags.append(f"started_arithmetic={summary['started_arithmetic']}")
    if summary["finished_arithmetic"] != 1:
        flags.append(f"finished_arithmetic={summary['finished_arithmetic']}")
    if summary["dropped_samples_main_mean"] is not None and summary["dropped_samples_main_mean"] > 20.0:
        flags.append("dropped_main_mean>20")
    if summary["dropped_samples_main_p95"] is not None and summary["dropped_samples_main_p95"] > 35.0:
        flags.append("dropped_main_p95>35")
    summary["qc_flags"] = flags
    return trials, summary


def difficulty_sort_key(label: str) -> float:
    match = DIFFICULTY_RANGE_RE.match(label)
    if not match:
        return float("inf")
    return float(match.group("qmin"))


def ordered_difficulty_labels(labels: list[str]) -> list[str]:
    return sorted(set(labels), key=difficulty_sort_key)
