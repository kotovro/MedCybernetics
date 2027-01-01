"""Per-dataset adapters: metadata, file lists and label windows.

Each adapter returns ``Recording`` objects with a ``windows`` list whose
entries are already in the unified label taxonomy.  Raw files are addressed
lazily; ``build_unified.py`` downloads them with a thread pool.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .config import CACHE
from .http import download_file, fetch_bytes, fetch_json, list_s3_objects

NEMAR_S3 = "https://nemar.s3.us-east-2.amazonaws.com"
OPENNEURO_S3 = "https://s3.amazonaws.com/openneuro.org"

TASK_FAMILY = {
    # SAM 40
    "arithmetic": "arithmetic",
    "mirror": "spatial",
    "relax": "rest",
    "stroop": "other",
    # PROTEUS / Shin
    "sub": "arithmetic",
    "subtraction": "arithmetic",
    "word": "verbal",
    "mi": "motor",
    "rest": "rest",
    "left_hand": "motor",
    "right_hand": "motor",
    # BNCI (not built, kept for reference)
    "math": "arithmetic",
    "letter": "verbal",
    "rotation": "spatial",
    "count": "other",
    "baseline": "rest",
}


@dataclass
class Window:
    start_s: float
    end_s: float
    task_original: str
    task_family: str
    extra: dict = field(default_factory=dict)


@dataclass
class Recording:
    dataset: str
    subject: str
    session: str
    run: str
    kind: str  # brainvision | edf | eeglab | nemar_zarr
    files: dict
    windows: list[Window]
    license: str
    n_channels_source: int = 0
    fs_source: float = 0.0
    meta: dict = field(default_factory=dict)


LICENSES = {
    "SAM40": "CC-BY-4.0",
    "PROTEUS": "CC-BY-4.0",
    "Shin2017B": "GPL-3.0 (NEMAR metadata; verify with authors)",
    "ds007262": "CC0-1.0",
    "EEGMAT": "ODC-BY-1.0",
    "ds007955": "CC0-1.0",
    "VisualImagery": "CC-BY-4.0",
    "BNCI2015-004": "CC-BY-NC-ND-4.0",
}


# ---------------------------------------------------------------------------
def _nemar_index(dataset_id: str) -> dict:
    path = CACHE / dataset_id / "index.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    data = fetch_json(f"{NEMAR_S3}/{dataset_id}/zarr/index.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")
    return data


def _nemar_events(dataset_id: str) -> pd.DataFrame:
    path = CACHE / dataset_id / "events.parquet"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        download_file(f"{NEMAR_S3}/{dataset_id}/zarr/events.parquet", path, timeout=180)
    return pd.read_parquet(path)


def _windows_regular(t0: float, t1: float, window_sec: float, max_windows: int,
                     task_original: str, task_family: str, extra: dict | None = None,
                     offset: float = 0.0) -> list[Window]:
    out: list[Window] = []
    t = t0 + offset
    while t + window_sec <= t1 + 1e-6 and len(out) < max_windows:
        out.append(Window(t, t + window_sec, task_original, task_family, dict(extra or {})))
        t += window_sec
    return out


# ---------------------------------------------------------------------------
# SAM 40 (NEMAR nm001217)
# ---------------------------------------------------------------------------
def sam40_recordings(tasks: tuple[str, ...] = ("arithmetic", "mirror", "relax"),
                     max_subjects: int | None = None) -> list[Recording]:
    index = _nemar_index("nm001217")
    out: list[Recording] = []
    subjects_seen: list[str] = []
    for store in index["stores"]:
        path = store["path"]
        m_task = re.search(r"task-([^_]+)", path)
        m_sub = re.search(r"(sub-[^/]+)", path)
        m_run = re.search(r"run-([^_]+)", path)
        if not (m_task and m_sub and m_run):
            continue
        task = m_task.group(1)
        if task not in tasks:
            continue
        subj = m_sub.group(1)
        if subj not in subjects_seen:
            if max_subjects is not None and len(subjects_seen) >= max_subjects:
                continue
            subjects_seen.append(subj)
        group = store["groups"][0]["name"]
        dur = float(store["groups"][0].get("duration_s", 25.0))
        # 0.5 s edge guard, 4 s non-overlapping windows inside the 25 s run.
        windows = _windows_regular(0.5, dur - 0.5, 4.0, 6, task, TASK_FAMILY[task])
        out.append(Recording(
            dataset="SAM40", subject=subj, session=task, run=m_run.group(1),
            kind="nemar_zarr",
            files={"dataset_id": "nm001217", "zarr_rel": store["zarr"], "group": group},
            windows=windows, license=LICENSES["SAM40"],
            n_channels_source=int(store["groups"][0].get("n_channels", 32)),
            fs_source=float(store["groups"][0].get("rate", 128.0)),
            meta={"task": task, "source_path": path},
        ))
    return out


# ---------------------------------------------------------------------------
# PROTEUS BCI (NEMAR nm000290)
# ---------------------------------------------------------------------------
def proteus_recordings(tasks: tuple[str, ...] = ("AcquisitionBH", "AcquisitionGraz",
                                                 "BaselineOE", "BaselineCE")) -> list[Recording]:
    index = _nemar_index("nm000290")
    events = _nemar_events("nm000290")
    out: list[Recording] = []
    for store in index["stores"]:
        path = store["path"]
        m_task = re.search(r"task-([^_]+)", path)
        m_sub = re.search(r"(sub-[^/]+)", path)
        m_ses = re.search(r"(ses-[^/]+)", path)
        m_run = re.search(r"run-([^_]+)", path)
        if not (m_task and m_sub and m_run):
            continue
        task = m_task.group(1)
        if task not in tasks:
            continue
        subj = m_sub.group(1)
        session = m_ses.group(1) if m_ses else ""
        zarr_rel = store["zarr"]
        ev = events[events["store_path"] == zarr_rel]
        group = store["groups"][0]["name"]
        dur = float(store["groups"][0].get("duration_s", 0.0))
        windows: list[Window] = []
        if task.startswith("Baseline"):
            starts = ev.loc[ev["trial_type"].str.contains("BaselineStart", na=False), "onset_s"]
            stops = ev.loc[ev["trial_type"].str.contains("BaselineStop", na=False), "onset_s"]
            t0 = float(starts.min()) + 2.0 if len(starts) else 2.0
            t1 = float(stops.max()) - 2.0 if len(stops) else dur - 2.0
            label = "baseline_eyes_open" if task.endswith("OE") else "baseline_eyes_closed"
            windows = _windows_regular(t0, t1, 4.0, 30, label, "rest",
                                       {"eyes": "open" if task.endswith("OE") else "closed"})
        else:
            cues = ev[ev["trial_type"].isin(["mi", "sub", "word"])]
            for _, row in cues.iterrows():
                onset = float(row["onset_s"])
                d = float(row.get("duration_s", 8.0) or 8.0)
                d = min(d, 8.0)
                for k in range(int(d // 4)):
                    t = onset + 4.0 * k
                    if t + 4.0 <= dur + 1e-3:
                        cue = str(row["trial_type"])
                        windows.append(Window(t, t + 4.0, cue, TASK_FAMILY[cue]))
        if not windows:
            continue
        out.append(Recording(
            dataset="PROTEUS", subject=subj, session=session, run=m_run.group(1),
            kind="nemar_zarr",
            files={"dataset_id": "nm000290", "zarr_rel": zarr_rel, "group": group},
            windows=windows, license=LICENSES["PROTEUS"],
            n_channels_source=int(store["groups"][0].get("n_channels", 41)),
            fs_source=float(store["groups"][0].get("rate", 250.0)),
            meta={"task": task, "source_path": path},
        ))
    return out


# ---------------------------------------------------------------------------
# Shin et al. 2017 Experiment B (NEMAR nm000268)
# ---------------------------------------------------------------------------
def shin_recordings(sessions: tuple[str, ...] = ("ses-0imagery", "ses-1arithmetic"),
                    max_subjects: int | None = None) -> list[Recording]:
    sessions = tuple(sessions)
    index = _nemar_index("nm000268")
    events = _nemar_events("nm000268")
    out: list[Recording] = []
    subjects_seen: list[str] = []
    for store in index["stores"]:
        path = store["path"]
        m_sub = re.search(r"(sub-[^/]+)", path)
        m_ses = re.search(r"(ses-[^/]+)", path)
        m_run = re.search(r"run-([^_]+)", path)
        if not (m_sub and m_ses and m_run):
            continue
        session = m_ses.group(1)
        if session not in sessions:
            continue
        subj = m_sub.group(1)
        if subj not in subjects_seen:
            if max_subjects is not None and len(subjects_seen) >= max_subjects:
                continue
            subjects_seen.append(subj)
        zarr_rel = store["zarr"]
        ev = events[events["store_path"] == zarr_rel]
        group = store["groups"][0]["name"]
        dur = float(store["groups"][0].get("duration_s", 0.0))
        windows: list[Window] = []
        if session.endswith("arithmetic"):
            cues = ev[ev["trial_type"].isin(["subtraction", "rest"])]
        else:
            # Motor-imagery sessions: left_hand / right_hand cues (10 + 10 per
            # recording in the released derivative).  One imagery session per
            # participant is enough to give `motor` a second source dataset.
            cues = ev[ev["trial_type"].isin(["left_hand", "right_hand"])]
        for _, row in cues.iterrows():
            onset = float(row["onset_s"])
            d = float(row.get("duration_s", 10.0) or 10.0)
            for k in range(min(2, int(d // 4))):  # two 4 s windows, skip last 2 s
                t = onset + 4.0 * k
                if t + 4.0 <= dur + 1e-3:
                    cue = str(row["trial_type"])
                    windows.append(Window(t, t + 4.0, cue, TASK_FAMILY[cue]))
        if not windows:
            continue
        out.append(Recording(
            dataset="Shin2017B", subject=subj, session=session, run=m_run.group(1),
            kind="nemar_zarr",
            files={"dataset_id": "nm000268", "zarr_rel": zarr_rel, "group": group},
            windows=windows, license=LICENSES["Shin2017B"],
            n_channels_source=int(store["groups"][0].get("n_channels", 30)),
            fs_source=float(store["groups"][0].get("rate", 200.0)),
            meta={"task": "imagery", "source_path": path},
        ))
    return out


# ---------------------------------------------------------------------------
# OpenNeuro ds007262 v1.1.0 (arithmetic workload)
# ---------------------------------------------------------------------------
def ds007262_recordings(max_subjects: int | None = None) -> list[Recording]:
    objects = list_s3_objects("ds007262/")
    subjects: dict[str, dict] = {}
    for key, size in objects:
        m = re.match(r"ds007262/(sub-\d+)/eeg/\1_task-arithmetic_(.*)$", key)
        if not m:
            continue
        subj, suffix = m.group(1), m.group(2)
        subjects.setdefault(subj, {})[suffix] = (key, size)
    out: list[Recording] = []
    for subj in sorted(subjects)[:max_subjects] if max_subjects else sorted(subjects):
        files = subjects[subj]
        if "events.tsv" not in files or "eeg.vhdr" not in files or "eeg.eeg" not in files:
            continue
        cache_dir = CACHE / "ds007262" / subj
        cache_dir.mkdir(parents=True, exist_ok=True)
        ev_path = cache_dir / "events.tsv"
        if not ev_path.exists():
            download_file(f"{OPENNEURO_S3}/{files['events.tsv'][0]}", ev_path, timeout=180)
        vhdr_path = cache_dir / "eeg.vhdr"
        eeg_path = cache_dir / "eeg.eeg"
        vhdr_key, vhdr_size = files["eeg.vhdr"]
        eeg_key, eeg_size = files["eeg.eeg"]
        if not vhdr_path.exists():
            download_file(f"{OPENNEURO_S3}/{vhdr_key}", vhdr_path, expected_size=vhdr_size, timeout=180)
        # eeg file is large; download lazily in build via manifest
        ev = pd.read_csv(ev_path, sep="\t")
        cues: dict[str, list[float]] = {}
        trial_rows = []
        for _, row in ev.iterrows():
            tt = str(row.get("trial_type", "")).strip()
            m_cue = re.match(r"^(\d+)_(\d+)_(\d+)_(\d+)$", tt)
            if m_cue:
                diff = f"{int(m_cue.group(1))}.{int(m_cue.group(2))}-{int(m_cue.group(3))}.{int(m_cue.group(4))}"
                cues.setdefault(diff, []).append(float(row["onset"]))
                continue
            diff = str(row.get("difficulty_range", "")).strip()
            outcome = str(row.get("outcome", "")).strip()
            try:
                acc = int(float(row.get("response_accuracy")))
            except Exception:  # noqa: BLE001
                acc = None
            if diff and outcome in {"Correct", "Wrong"} and acc in {0, 1}:
                trial_rows.append((float(row["onset"]), diff, outcome, acc, row.get("istutorial")))
        windows: list[Window] = []
        drop = ev[ev["trial_type"].astype(str) == "dropped_samples"]
        drop_onsets = drop["onset"].astype(float).to_numpy() if len(drop) else np.array([])
        drop_counts = pd.to_numeric(drop.get("dropped_samples"), errors="coerce").fillna(0).to_numpy() if len(drop) else np.array([])
        for onset, diff, outcome, acc, istutorial in sorted(trial_rows):
            is_tut = str(istutorial).strip().lower() in {"true", "1", "yes"}
            if is_tut:
                continue
            q = cues.get(diff, [])
            if not q:
                continue
            cue_onset = q.pop(0)
            if cue_onset < 4.0:
                continue
            n_dropped = float(drop_counts[(drop_onsets >= cue_onset - 4.0) & (drop_onsets < cue_onset)].sum()) if len(drop_onsets) else 0.0
            if n_dropped > 35:
                continue
            try:
                lo, hi = [float(x) for x in diff.split("-")]
                midpoint = (lo + hi) / 2.0
            except Exception:  # noqa: BLE001
                midpoint = np.nan
            windows.append(Window(
                cue_onset - 4.0, cue_onset, "arithmetic", "arithmetic",
                {"difficulty_band": diff, "difficulty": midpoint,
                 "outcome": outcome, "response_accuracy": acc,
                 "dropped_samples_calc": n_dropped},
            ))
        # The 60 s after ``started_tutorial_artihmetic`` is the quiet baseline
        # before the first tutorial cue (the upstream benchmark uses the same
        # anchor).  Add it as the rest class for this dataset.
        start_rows = ev[ev["trial_type"].astype(str) == "started_tutorial_artihmetic"]
        if len(start_rows):
            base_start = float(start_rows["onset"].iloc[0])
            for k in range(15):
                t0 = base_start + 4.0 * k
                windows.append(Window(t0, t0 + 4.0, "baseline", "rest"))
        if not windows:
            continue
        out.append(Recording(
            dataset="ds007262", subject=subj, session="task-arithmetic", run="",
            kind="brainvision",
            files={"vhdr": str(vhdr_path), "eeg": str(eeg_path),
                   "eeg_url": f"{OPENNEURO_S3}/{eeg_key}", "eeg_size": eeg_size},
            windows=windows, license=LICENSES["ds007262"],
            n_channels_source=19, fs_source=250.0,
            meta={"source_path": files["eeg.vhdr"][0]},
        ))
    return out


# ---------------------------------------------------------------------------
# EEGMAT (PhysioNet 1.0.0)
# ---------------------------------------------------------------------------
def eegmat_recordings(max_subjects: int | None = None) -> list[Recording]:
    base = "https://physionet.org/files/eegmat/1.0.0/"
    records = fetch_bytes(base + "RECORDS").decode().split()
    files = [r.strip() for r in records if r.strip().endswith(".edf")]
    out: list[Recording] = []
    subjects = sorted({re.match(r"(Subject\d+)_", f).group(1) for f in files if re.match(r"(Subject\d+)_", f)})
    if max_subjects:
        subjects = subjects[:max_subjects]
    for subj in subjects:
        for suffix in ("1", "2"):
            name = f"{subj}_{suffix}.edf"
            if name not in files:
                continue
            path = CACHE / "eegmat" / name
            mode = "rest" if suffix == "1" else "arithmetic"
            # _1 baseline files vary from ~60 s to ~180 s; cap at 60 s so
            # every recording contributes at most 15 windows.
            windows = [Window(4.0 * k, 4.0 * k + 4.0, mode, mode) for k in range(15)]
            out.append(Recording(
                dataset="EEGMAT", subject=subj, session=f"rec-{suffix}", run="",
                kind="edf",
                files={"edf": str(path), "url": base + name},
                windows=windows, license=LICENSES["EEGMAT"],
                n_channels_source=19, fs_source=500.0,
                meta={"source_path": name, "mode": mode},
            ))
    return out


# ---------------------------------------------------------------------------
# ds007955 (Emotional Word Association, OpenNeuro)
# ---------------------------------------------------------------------------
def ds007955_recordings(max_subjects: int | None = None) -> list[Recording]:
    objects = list_s3_objects("ds007955/")
    subs: dict[str, dict] = {}
    for key, size in objects:
        m = re.match(r"ds007955/(sub-\d+)/eeg/\1_task-wordassociation_(.*)$", key)
        if not m:
            continue
        subs.setdefault(m.group(1), {})[m.group(2)] = (key, size)
    out: list[Recording] = []
    for subj in sorted(subs)[:max_subjects] if max_subjects else sorted(subs):
        files = subs[subj]
        if "eeg.set" not in files or "events.tsv" not in files:
            continue
        cache_dir = CACHE / "ds007955" / subj
        cache_dir.mkdir(parents=True, exist_ok=True)
        ev_path = cache_dir / "events.tsv"
        ch_path = cache_dir / "channels.tsv"
        set_path = cache_dir / "eeg.set"
        if not ev_path.exists():
            download_file(f"{OPENNEURO_S3}/{files['events.tsv'][0]}", ev_path, timeout=180)
        if not ch_path.exists():
            download_file(f"{OPENNEURO_S3}/{files['channels.tsv'][0]}", ch_path, timeout=180)
        if not set_path.exists():
            key, size = files["eeg.set"]
            download_file(f"{OPENNEURO_S3}/{key}", set_path, expected_size=size, timeout=300)
        ev = pd.read_csv(ev_path, sep="\t")
        ch = pd.read_csv(ch_path, sep="\t")
        chan_names = [str(x) for x in ch["name"].tolist()]
        windows: list[Window] = []
        for _, row in ev.iterrows():
            onset = float(row["onset"])
            new_word = str(row.get("NewWord", "")).strip() in {"1", "TRUE", "True", "true"}
            windows.append(Window(
                onset, onset + 4.0,
                "word_generation" if new_word else "word_selection",
                "verbal", {"new_word": bool(new_word)},
            ))
        if not windows:
            continue
        out.append(Recording(
            dataset="ds007955", subject=subj, session="task-wordassociation", run="",
            kind="eeglab",
            files={"set": str(set_path), "channels": chan_names,
                   "source_key": files["eeg.set"][0]},
            windows=windows, license=LICENSES["ds007955"],
            n_channels_source=8, fs_source=250.0,
            meta={"source_path": files["eeg.set"][0], "channel_label_note":
                  "BIDS channels.tsv names are used; EEGLAB chanlocs in .set say FP1,FP2,C3,C4,T5,T6,O1,O2."},
        ))
    return out


# ---------------------------------------------------------------------------
# Visual Imagery (NEMAR nm001384; Gao et al. 2026)
# ---------------------------------------------------------------------------
VISUAL_IMAGERY_TASK_CATEGORY = {
    "avi": "animals",
    "fvi": "figures",
    "ovi": "objects",
}


def visual_imagery_recordings(
    sessions: tuple[str, ...] = ("ses-01",),
    tasks: tuple[str, ...] = ("avi", "fvi", "ovi"),
    max_subjects: int | None = None,
    max_trials_per_recording: int | None = None,
    max_shards: int | None = None,
) -> list[Recording]:
    """Visual imagery trials from NEMAR ``nm001384``.

    Every event is a 4 s imagery trial (no rest/motor).  The NEMAR signal
    group is already anti-alias downsampled to 250 Hz; the common builder
    resamples it further to 128 Hz.  One session per subject is enough to get
    the 22 independent subjects needed by the mental-task dataset; both
    sessions can be requested explicitly with ``sessions=('ses-01', 'ses-02')``.
    """
    index = _nemar_index("nm001384")
    events = _nemar_events("nm001384")
    out: list[Recording] = []
    subjects_seen: set[str] = set()
    for store in index["stores"]:
        path = str(store.get("path", ""))
        zarr_rel = str(store.get("zarr", ""))
        m_sub = re.search(r"(sub-\d+)", path)
        m_ses = re.search(r"(ses-\d+)", path)
        m_task = re.search(r"task-([^_]+)", path)
        if not (m_sub and m_ses and m_task):
            continue
        subject, session, task = m_sub.group(1), m_ses.group(1), m_task.group(1)
        if session not in sessions or task not in tasks:
            continue
        if max_subjects is not None and subject not in subjects_seen and len(subjects_seen) >= max_subjects:
            continue
        subjects_seen.add(subject)
        ev = events[events["store_path"] == zarr_rel].sort_values("onset_s")
        if max_trials_per_recording is not None:
            ev = ev.head(int(max_trials_per_recording))
        if len(ev) == 0:
            continue
        group = store["groups"][0]["name"]
        windows: list[Window] = []
        for _, row in ev.iterrows():
            onset = float(row["onset_s"])
            duration = float(row.get("duration_s", 4.0) or 4.0)
            # The released trials are 4 s.  Keep the full trial, never pad a
            # shorter one with rest or the next trial.
            if duration + 1e-6 < 4.0:
                continue
            windows.append(Window(
                onset, onset + 4.0, "imagery", "imagery",
                {
                    "object": str(row.get("trial_type", "")),
                    "imagery_task": task,
                    "imagery_category": VISUAL_IMAGERY_TASK_CATEGORY.get(task, task),
                },
            ))
        if not windows:
            continue
        out.append(Recording(
            dataset="VisualImagery", subject=subject, session=session, run=task,
            kind="nemar_zarr",
            files={"dataset_id": "nm001384", "zarr_rel": zarr_rel, "group": group,
                   "max_shards": max_shards},
            windows=windows, license=LICENSES["VisualImagery"],
            n_channels_source=int(store["groups"][0].get("n_channels", 33)),
            fs_source=float(store["groups"][0].get("rate", 250.0)),
            meta={
                "task": task,
                "source_path": path,
                "source_rate_hz": float(store["groups"][0].get("source_rate_hz", 1000.0)),
                "license_note": "NEMAR nm001384 is CC-BY-4.0; nm000242 mirror is CC-BY-NC-ND-4.0; verify before redistribution.",
            },
        ))
    return out


ALL_ADAPTERS = {
    "SAM40": sam40_recordings,
    "PROTEUS": proteus_recordings,
    "Shin2017B": shin_recordings,
    "ds007262": ds007262_recordings,
    "EEGMAT": eegmat_recordings,
    "ds007955": ds007955_recordings,
    "VisualImagery": visual_imagery_recordings,
}
