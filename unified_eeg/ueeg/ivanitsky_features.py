"""Ivanitsky-style 14-channel spectral and cross-correlation features.

The feature set follows the 2006 article's method #4/#5:
  * 14 channels: F3, F4, C3, C4, P3, P4, O1, O2, F7, F8, T3/T7, T4/T8,
    T5/P7, T6/P8 (the old 10-20 names are mapped to the modern 10-10 ones);
  * log band power per channel in theta 5-8, alpha 8-13, beta 13-20 and
    total 5-20 Hz;
  * zero-lag Pearson cross-correlation between every channel pair in each of
    the three bands (91 pairs x 3 = 273 features).

This is a deliberately close, but not bit-identical, reconstruction: the
source article does not state the reference, filter order or correlation lag.
"""
from __future__ import annotations

from itertools import combinations

import numpy as np
from scipy import signal

IVANITSKY_CHANNELS = [
    "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2",
    "F7", "F8", "T7", "T8", "P7", "P8",
]
IVANITSKY_BANDS = {
    "theta": (5.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 20.0),
}
POWER_BANDS = {"5-20": (5.0, 20.0), **IVANITSKY_BANDS}
PAIRS = list(combinations(IVANITSKY_CHANNELS, 2))


def feature_names() -> list[str]:
    names = [f"bp_{band}_{ch}" for band in POWER_BANDS for ch in IVANITSKY_CHANNELS]
    names += [f"xcorr_{band}_{a}_{b}" for band in IVANITSKY_BANDS for a, b in PAIRS]
    return names


def _band_filter(data: np.ndarray, fs: float, lo: float, hi: float) -> np.ndarray:
    sos = signal.butter(4, [lo, hi], btype="bandpass", fs=fs, output="sos")
    return signal.sosfiltfilt(sos, data, axis=1)


def select_channels(channels: list[str]) -> list[int]:
    from .config import normalize_channel

    norm = [normalize_channel(c) for c in channels]
    index = []
    for ch in IVANITSKY_CHANNELS:
        if ch not in norm:
            raise ValueError(f"missing Ivanitsky channel {ch}; available={norm}")
        index.append(norm.index(ch))
    return index


def compute_recording_features(
    data: np.ndarray,
    channels: list[str],
    fs: float,
    starts_s: list[float],
    window_sec: float = 6.0,
) -> list[dict[str, float]]:
    """Compute features for every window start of one continuous recording."""
    index = select_channels(channels)
    x = np.asarray(data, dtype=np.float64)[index]
    # Reference choice: common average over the 14 channels, per sample.
    x = x - x.mean(axis=0, keepdims=True)
    filtered = {name: _band_filter(x, fs, lo, hi) for name, (lo, hi) in POWER_BANDS.items()}
    n_samp = int(round(window_sec * fs))
    n_pairs = len(PAIRS)
    iu = np.triu_indices(len(IVANITSKY_CHANNELS), k=1)
    rows: list[dict[str, float]] = []
    for start_s in starts_s:
        s0 = int(round(start_s * fs))
        s1 = s0 + n_samp
        if s0 < 0 or s1 > x.shape[1]:
            continue
        row: dict[str, float] = {}
        for band, arr in filtered.items():
            seg = arr[:, s0:s1]
            power = np.log10(np.mean(seg ** 2, axis=1) + 1e-12)
            for ch, val in zip(IVANITSKY_CHANNELS, power):
                row[f"bp_{band}_{ch}"] = float(val)
        for band, arr in filtered.items():
            if band == "5-20":
                continue
            seg = arr[:, s0:s1]
            corr = np.corrcoef(seg)
            vals = corr[iu]
            vals = np.nan_to_num(vals, nan=0.0, posinf=0.0, neginf=0.0)
            for (a, b), val in zip(PAIRS, vals):
                row[f"xcorr_{band}_{a}_{b}"] = float(val)
        rows.append(row)
    return rows
