"""Format readers used by the unified builder.

Implemented here instead of depending on MNE so the build can run with a
small scientific-Python stack: numpy + scipy + numcodecs (+ pyarrow for the
NEMAR events tables).  Every reader returns ``(channels, fs_hz, data)`` with
``data`` shaped ``(n_channels, n_samples)`` in microvolts.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np


def _to_microvolts(data: np.ndarray, label: str) -> np.ndarray:
    """Heuristic unit normalisation to microvolts.

    Relative band power is scale-free, but the log-absolute features are only
    comparable if every source is expressed in the same unit.  Each source's
    metadata is documented; this guard only rescues obvious V / nV scales.
    """
    data = np.asarray(data, dtype=np.float32)
    med = float(np.median(np.abs(data))) if data.size else 0.0
    if med == 0.0:
        return data
    if med < 1e-2:
        return data * 1e6
    if med > 5e4:
        # Very large raw values: treat as nV-like ADC units.
        return data / 1e3
    return data


# ---------------------------------------------------------------------------
# BrainVision (ds007262 v1.1.0, IEEE_FLOAT_32)
# ---------------------------------------------------------------------------
def read_brainvision(vhdr_path: Path) -> tuple[list[str], float, np.ndarray]:
    vhdr_path = Path(vhdr_path)
    text = vhdr_path.read_text(encoding="utf-8", errors="replace")
    section = None
    common: dict[str, str] = {}
    binary: dict[str, str] = {}
    channels: list[tuple[int, str, float]] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith(";"):
            continue
        if line.startswith("[") and line.endswith("]"):
            section = line[1:-1].strip()
            continue
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if section == "Common Infos":
            common[key] = value
        elif section == "Binary Infos":
            binary[key] = value
        elif section == "Channel Infos":
            m = re.match(r"Ch(\d+)$", key)
            if m:
                parts = value.split(",")
                name = parts[0].replace("\\1", ",").strip()
                resolution = float(parts[2]) if len(parts) > 2 and parts[2] else 1.0
                channels.append((int(m.group(1)), name, resolution))
    n_channels = int(common["NumberOfChannels"])
    interval_us = float(common["SamplingInterval"])
    fs = 1e6 / interval_us
    data_file = vhdr_path.parent / common["DataFile"]
    if not data_file.exists():
        # The cached .eeg is stored under a stable name (eeg.eeg) while the
        # header keeps the original BIDS filename.
        fallback = vhdr_path.parent / "eeg.eeg"
        if fallback.exists():
            data_file = fallback
        else:
            matches = sorted(vhdr_path.parent.glob("*.eeg"))
            if matches:
                data_file = matches[0]
    fmt = binary.get("BinaryFormat", "IEEE_FLOAT_32").upper()
    orientation = common.get("DataOrientation", "MULTIPLEXED").upper()
    raw = data_file.read_bytes()
    if fmt == "IEEE_FLOAT_32":
        arr = np.frombuffer(raw, dtype="<f4")
        if orientation == "MULTIPLEXED":
            arr = arr.reshape(-1, n_channels).T
        else:
            arr = arr.reshape(n_channels, -1)
        data = arr.astype(np.float32, copy=False)
    elif fmt == "INT_16":
        arr = np.frombuffer(raw, dtype="<i2")
        if orientation == "MULTIPLEXED":
            arr = arr.reshape(-1, n_channels).T
        else:
            arr = arr.reshape(n_channels, -1)
        res = np.ones(n_channels, dtype=np.float32)
        for idx, _name, resolution in channels:
            if 1 <= idx <= n_channels:
                res[idx - 1] = resolution
        data = arr.astype(np.float32) * res[:, None]
    else:
        raise ValueError(f"unsupported BrainVision BinaryFormat: {fmt}")
    ordered = [name for _idx, name, _res in sorted(channels)]
    data = _to_microvolts(data, "brainvision")
    return ordered, fs, data


# ---------------------------------------------------------------------------
# EDF / EDF+ (EEGMAT)
# ---------------------------------------------------------------------------
def read_edf(path: Path) -> tuple[list[str], float, np.ndarray]:
    path = Path(path)
    blob = path.read_bytes()
    header = blob[:256]
    n_records = int(header[236:244].decode("ascii").strip())
    record_duration = float(header[244:252].decode("ascii").strip())
    n_signals = int(header[252:256].decode("ascii").strip())
    pos = 256

    def take(nbytes: int) -> bytes:
        nonlocal pos
        out = blob[pos:pos + nbytes]
        pos += nbytes
        return out

    labels = [take(16).decode("ascii", "replace").strip() for _ in range(n_signals)]
    take(80 * n_signals)  # transducer
    phys_dims = [take(8).decode("ascii", "replace").strip() for _ in range(n_signals)]
    phys_mins = np.array([float(take(8).decode("ascii").strip() or "0") for _ in range(n_signals)])
    phys_maxs = np.array([float(take(8).decode("ascii").strip() or "0") for _ in range(n_signals)])
    dig_mins = np.array([float(take(8).decode("ascii").strip() or "0") for _ in range(n_signals)])
    dig_maxs = np.array([float(take(8).decode("ascii").strip() or "0") for _ in range(n_signals)])
    take(80 * n_signals)  # prefiltering
    n_per_record = np.array([int(take(8).decode("ascii").strip() or "0") for _ in range(n_signals)])
    take(32 * n_signals)  # reserved

    keep = [i for i, label in enumerate(labels)
            if label.upper().startswith("EEG ") and "A2" not in label.upper()
            and "A1" not in label.upper()]
    if not keep:
        raise ValueError("no EEG channels found in EDF")
    fs = float(n_per_record[keep[0]]) / record_duration

    total_per_record = int(n_per_record.sum())
    data_start = pos
    raw = np.frombuffer(blob, dtype="<i2", count=n_records * total_per_record, offset=data_start)
    raw = raw.reshape(n_records, total_per_record)
    starts = np.concatenate([[0], np.cumsum(n_per_record)]).astype(int)
    out = []
    channels = []
    for i in keep:
        digital = raw[:, starts[i]:starts[i + 1]]
        dmin, dmax = dig_mins[i], dig_maxs[i]
        pmin, pmax = phys_mins[i], phys_maxs[i]
        scale = (pmax - pmin) / (dmax - dmin) if dmax != dmin else 0.0
        physical = (digital.astype(np.float32) - dmin) * scale + pmin
        out.append(physical.reshape(-1))
        channels.append(labels[i].replace("EEG", "").strip())
    data = np.stack(out, axis=0).astype(np.float32)
    data = _to_microvolts(data, "edf")
    return channels, fs, data


# ---------------------------------------------------------------------------
# EEGLAB .set (MATLAB v5, ds007955)
# ---------------------------------------------------------------------------
def read_eeglab_set(path: Path, channel_names: list[str] | None = None) -> tuple[list[str], float, np.ndarray]:
    import scipy.io as sio

    mat = sio.loadmat(str(path), squeeze_me=True, struct_as_record=False)
    data = np.asarray(mat["data"], dtype=np.float32)
    if data.ndim != 2:
        raise ValueError(f"unexpected .set data shape {data.shape}")
    fs = float(mat["srate"])
    names: list[str] = []
    chanlocs = mat.get("chanlocs")
    if chanlocs is not None:
        try:
            names = [str(c.labels).strip() for c in np.atleast_1d(chanlocs)]
        except Exception:  # noqa: BLE001
            names = []
    if channel_names is not None and len(channel_names) == data.shape[0]:
        names = list(channel_names)
    if len(names) != data.shape[0]:
        names = [f"E{i+1}" for i in range(data.shape[0])]
    data = _to_microvolts(data, "eeglab")
    return names, fs, data
