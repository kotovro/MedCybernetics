"""Signal and feature harmonisation.

All datasets are projected onto a common grid:

* resampled to 128 Hz (polyphase FIR anti-alias filter),
* 4-second windows,
* 1-45 Hz zero-phase Butterworth band-pass per window,
* common average reference over the channels that the dataset provides,
* Welch PSD -> five relative / log-absolute band powers per channel.

Feature space:
* 5 bands x 5 coarse regions (mean over available channels of the region),
* 5 bands x 6 core electrodes F3, F4, Cz, P3, Pz, P4,
* frontal/parietal alpha and beta asymmetries,
* global band ratios, spectral entropy and total power.

The region aggregation (instead of a fixed 19-channel montage) is what makes
the feature table identical across datasets with different caps and channel
counts; missing regions/channels stay NaN and are never silently imputed.
"""
from __future__ import annotations

from fractions import Fraction

import numpy as np
from scipy import signal

from .config import (
    BANDS,
    BAND_NAMES,
    COMMON_CHANNELS,
    REGION_NAMES,
    TARGET_FS,
    WINDOW_SEC,
    normalize_channel,
    region_of,
)

# Region pairs for inter-regional coherence ("synchronisation" features).
# The five within-region pairs plus ten between-region pairs cover the
# coarse topography used by the rest of the feature table.
COH_PAIRS: list[tuple[str, str, str]] = [
    ("within_frontal", "frontal", "frontal"),
    ("within_central", "central", "central"),
    ("within_temporal", "temporal", "temporal"),
    ("within_parietal", "parietal", "parietal"),
    ("within_occipital", "occipital", "occipital"),
    ("frontal_central", "frontal", "central"),
    ("frontal_temporal", "frontal", "temporal"),
    ("frontal_parietal", "frontal", "parietal"),
    ("frontal_occipital", "frontal", "occipital"),
    ("central_temporal", "central", "temporal"),
    ("central_parietal", "central", "parietal"),
    ("central_occipital", "central", "occipital"),
    ("temporal_parietal", "temporal", "parietal"),
    ("temporal_occipital", "temporal", "occipital"),
    ("parietal_occipital", "parietal", "occipital"),
]


def resample_to_target(data: np.ndarray, fs: float, target_fs: float = TARGET_FS) -> np.ndarray:
    """Polyphase resample ``(n_channels, n_samples)`` to the target rate."""
    data = np.asarray(data, dtype=np.float32)
    if abs(fs - target_fs) < 1e-6:
        return data.copy()
    ratio = Fraction(target_fs / fs).limit_denominator(2000)
    out = signal.resample_poly(data, ratio.numerator, ratio.denominator, axis=1, padtype="line")
    return np.asarray(out, dtype=np.float32)


def filter_window(seg: np.ndarray, fs: float = TARGET_FS) -> np.ndarray:
    """Zero-phase 1-45 Hz band-pass for one window ``(n_channels, n_samples)``."""
    seg = np.asarray(seg, dtype=np.float64)
    seg = seg - seg.mean(axis=1, keepdims=True)
    nyq = fs / 2.0
    hi = min(45.0, nyq * 0.95)
    sos = signal.butter(4, [1.0, hi], btype="bandpass", fs=fs, output="sos")
    out = signal.sosfiltfilt(sos, seg, axis=1)
    return out.astype(np.float32)


def _band_powers(freqs: np.ndarray, psd: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(band_power, total_power)`` from a Welch PSD row-wise."""
    df = float(freqs[1] - freqs[0]) if len(freqs) > 1 else 1.0
    total_mask = (freqs >= 1.0) & (freqs <= 45.0)
    total = psd[:, total_mask].sum(axis=1) * df
    powers = np.empty((psd.shape[0], len(BANDS)), dtype=np.float64)
    for b, (_name, lo, hi) in enumerate(BANDS):
        mask = (freqs >= lo) & (freqs < hi)
        powers[:, b] = psd[:, mask].sum(axis=1) * df
    return powers, total


def compute_window_features(seg: np.ndarray, channels: list[str], fs: float = TARGET_FS) -> dict[str, float]:
    """Compute the harmonised feature dictionary for one 4 s window."""
    seg = filter_window(seg, fs)
    # Canonicalise names; drop non-scalp channels and duplicates.
    canon: list[str] = []
    keep_idx: list[int] = []
    seen: set[str] = set()
    for i, ch in enumerate(channels):
        c = normalize_channel(ch)
        if region_of(c) is None or c in seen:
            continue
        seen.add(c)
        canon.append(c)
        keep_idx.append(i)
    if not canon:
        return {}
    seg = seg[keep_idx]
    # Common average reference over the channels available in this dataset.
    seg = seg - seg.mean(axis=0, keepdims=True)

    nperseg = min(256, seg.shape[1])
    freqs, psd = signal.welch(
        seg,
        fs=fs,
        window="hann",
        nperseg=nperseg,
        noverlap=nperseg // 2,
        detrend="constant",
        scaling="density",
        axis=1,
    )
    powers, total = _band_powers(freqs, psd)
    total_safe = np.where(total > 0, total, np.nan)
    rel = powers / total_safe[:, None]
    logabs = np.log10(np.maximum(powers, 1e-12))

    feats: dict[str, float] = {}

    # --- regional features (always present in the unified schema) ----------
    region_indices: dict[str, list[int]] = {r: [] for r in REGION_NAMES}
    for i, ch in enumerate(canon):
        r = region_of(ch)
        if r is not None:
            region_indices[r].append(i)
    for r in REGION_NAMES:
        idx = region_indices[r]
        for b, band in enumerate(BAND_NAMES):
            if idx:
                feats[f"rel_{band}_{r}"] = float(np.nanmean(rel[idx, b]))
                feats[f"logabs_{band}_{r}"] = float(np.nanmean(logabs[idx, b]))
            else:
                feats[f"rel_{band}_{r}"] = np.nan
                feats[f"logabs_{band}_{r}"] = np.nan

    # --- six core electrodes (channel-level, strict overlap) ---------------
    ch_index = {ch: i for i, ch in enumerate(canon)}
    for ch in COMMON_CHANNELS:
        idx = ch_index.get(ch)
        for b, band in enumerate(BAND_NAMES):
            feats[f"rel_{band}_ch_{ch}"] = float(rel[idx, b]) if idx is not None else np.nan

    # --- asymmetries -------------------------------------------------------
    def asym(left: str, right: str, band_idx: int, name: str) -> None:
        il, ir = ch_index.get(left), ch_index.get(right)
        if il is None or ir is None:
            feats[name] = np.nan
        else:
            feats[name] = float(logabs[ir, band_idx] - logabs[il, band_idx])

    alpha_i = BAND_NAMES.index("alpha")
    beta_i = BAND_NAMES.index("beta")
    asym("F3", "F4", alpha_i, "asym_alpha_frontal")
    asym("P3", "P4", alpha_i, "asym_alpha_parietal")
    asym("F3", "F4", beta_i, "asym_beta_frontal")
    asym("P3", "P4", beta_i, "asym_beta_parietal")

    # --- global summaries --------------------------------------------------
    global_rel = np.nanmean(rel, axis=0)
    for b, band in enumerate(BAND_NAMES):
        feats[f"global_rel_{band}"] = float(global_rel[b])
    theta = global_rel[BAND_NAMES.index("theta")]
    alpha = global_rel[alpha_i]
    beta = global_rel[beta_i]
    feats["theta_beta_ratio"] = float(theta / beta) if beta > 0 else np.nan
    feats["alpha_theta_ratio"] = float(alpha / theta) if theta > 0 else np.nan

    mean_psd = np.nanmean(psd, axis=0)
    band_mask = (freqs >= 1.0) & (freqs <= 45.0)
    p = mean_psd[band_mask]
    p_sum = float(p.sum())
    if p_sum > 0:
        pn = p / p_sum
        feats["spectral_entropy"] = float(-np.sum(pn * np.log(pn + 1e-30)) / np.log(len(pn)))
        feats["total_log_power"] = float(np.log10(p_sum + 1e-12))
    else:
        feats["spectral_entropy"] = np.nan
        feats["total_log_power"] = np.nan

    # --- region-pair magnitude-squared coherence ---------------------------
    # A synchronisation proxy: for each band, average |S_ij|^2/(S_ii S_jj)
    # over channel pairs of two regions.  Coherence is sensitive to volume
    # conduction; it is a pragmatic baseline, not a connectivity proof.
    f_stft, _t_stft, z = signal.stft(
        seg, fs=fs, window="hann", nperseg=nperseg, noverlap=nperseg // 2,
        boundary=None, padded=False, axis=1,
    )
    for b, (band, lo, hi) in enumerate(BANDS):
        mask = (f_stft >= lo) & (f_stft < hi)
        if not np.any(mask):
            for label, _ra, _rb in COH_PAIRS:
                feats[f"coh_{band}_{label}"] = np.nan
            continue
        zz = z[:, mask, :].reshape(len(canon), -1)
        cross = zz @ zz.conj().T
        diag = np.real(np.diag(cross))
        denom = diag[:, None] * diag[None, :]
        coh = np.abs(cross) ** 2 / np.maximum(denom, 1e-30)
        np.fill_diagonal(coh, 1.0)
        for label, ra, rb in COH_PAIRS:
            ia, ib = region_indices[ra], region_indices[rb]
            if not ia or not ib:
                feats[f"coh_{band}_{label}"] = np.nan
            elif ra == rb:
                if len(ia) < 2:
                    feats[f"coh_{band}_{label}"] = np.nan
                else:
                    sub = coh[np.ix_(ia, ia)]
                    iu = np.triu_indices(len(ia), k=1)
                    feats[f"coh_{band}_{label}"] = float(np.nanmean(sub[iu]))
            else:
                feats[f"coh_{band}_{label}"] = float(np.nanmean(coh[np.ix_(ia, ib)]))

    feats["n_channels_used"] = float(len(canon))
    return feats


FEATURE_NAMES: list[str] = []
for _band in BAND_NAMES:
    for _region in REGION_NAMES:
        FEATURE_NAMES.append(f"rel_{_band}_{_region}")
for _band in BAND_NAMES:
    for _region in REGION_NAMES:
        FEATURE_NAMES.append(f"logabs_{_band}_{_region}")
for _ch in COMMON_CHANNELS:
    for _band in BAND_NAMES:
        FEATURE_NAMES.append(f"rel_{_band}_ch_{_ch}")
FEATURE_NAMES += [
    "asym_alpha_frontal", "asym_alpha_parietal",
    "asym_beta_frontal", "asym_beta_parietal",
] + [f"global_rel_{b}" for b in BAND_NAMES] + [
    "theta_beta_ratio", "alpha_theta_ratio", "spectral_entropy", "total_log_power",
] + [f"coh_{band}_{label}" for band in BAND_NAMES for label, _a, _b in COH_PAIRS]
