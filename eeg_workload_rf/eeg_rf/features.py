"""EEG feature extraction adapted from the v1.0.6 benchmark Stage 4.

The ROI definitions, spectral bands and feature definitions follow
``analysis_pipeline/stage4_extract_features.py`` from
LMBooth/Arithmetic_Workload_Estimation (commit a26b91d).  The adaptation is
limited to:

* accepting in-memory arrays and a list of already-normalized channel names
  instead of reading numpy epoch files;
* returning the 138 window-level features plus the 15 ROI-by-band
  baseline-delta features (theta/alpha/beta), i.e. the paper's 153-column EEG
  feature representation;
* keeping the implementation usable for both 6-second windows and longer
  concatenated condition blocks.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy import signal as sp_signal

BANDS_HZ: dict[str, tuple[float, float]] = {
    "delta": (1.0, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
    "highbeta": (30.0, 40.0),
}

BASELINE_BANDS = ("theta", "alpha", "beta")

ROI_CHANNELS: dict[str, list[str]] = {
    "frontal": ["Fp1", "Fp2", "F3", "F4", "F7", "F8", "Fz"],
    "central": ["C3", "C4", "Cz"],
    "parietal": ["P3", "P4", "Pz"],
    "temporal": ["T7", "T8", "P7", "P8"],
    "occipital": ["O1", "O2"],
}

ALIASES = {
    "FP1": "Fp1",
    "FP2": "Fp2",
    "T3": "T7",
    "T4": "T8",
    "T5": "P7",
    "T6": "P8",
    "FZ": "Fz",
    "CZ": "Cz",
    "PZ": "Pz",
    "OZ": "Oz",
}

MICROVOLT_TO_VOLT = 1e-6
P95_ABS_SANITY_THRESHOLD_V = 1e-2


def normalize_ch_name(name: str) -> str:
    text = name.strip().upper()
    if text in ALIASES:
        return ALIASES[text]
    if len(text) >= 2 and text[0] == "F" and text[1] == "P":
        return "Fp" + text[2:]
    if text.endswith("Z") and len(text) > 1:
        return text[:-1].capitalize() + "z"
    if text and text[0] in ("F", "C", "P", "O", "T"):
        return text[0] + text[1:].lower()
    return name.strip()


def ensure_eeg_data_in_volts(data: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    """Return data in volts, using the upstream amplitude sanity heuristic.

    BrainVision/MNE normally returns volts.  The heuristic protects against
    files that were written with microvolt values while declared as volts.
    """
    arr = np.asarray(data)
    if arr.size == 0:
        return arr, {"input_unit_inferred": "unknown", "scale_applied": False}
    centered = arr.astype(np.float64, copy=False)
    centered = centered - np.nanmedian(centered, axis=-1, keepdims=True)
    finite = np.abs(centered[np.isfinite(centered)])
    if finite.size == 0:
        return arr, {"input_unit_inferred": "unknown", "scale_applied": False}
    p95 = float(np.nanpercentile(finite, 95))
    if p95 > P95_ABS_SANITY_THRESHOLD_V:
        return arr.astype(np.float64) * MICROVOLT_TO_VOLT, {
            "input_unit_inferred": "uV",
            "scale_applied": True,
            "demeaned_p95_abs_input": p95,
        }
    return arr, {
        "input_unit_inferred": "V",
        "scale_applied": False,
        "demeaned_p95_abs_input": p95,
    }


def _band_power(psd: np.ndarray, freqs: np.ndarray, fmin: float, fmax: float) -> np.ndarray:
    mask = (freqs >= fmin) & (freqs < fmax)
    if not np.any(mask):
        return np.zeros(psd.shape[0], dtype=np.float64)
    return np.trapezoid(psd[:, mask], freqs[mask], axis=1).astype(np.float64, copy=False)


def _spectral_entropy(psd_1d: np.ndarray) -> float | None:
    vals = psd_1d[np.isfinite(psd_1d) & (psd_1d > 0)]
    if vals.size < 2:
        return None
    p = vals / np.sum(vals)
    entropy = -float(np.sum(p * np.log(p)))
    norm = float(np.log(vals.size))
    return None if norm <= 0 else entropy / norm


def _hjorth_metrics(signal_1d: np.ndarray) -> tuple[float | None, float | None, float | None]:
    x = signal_1d[np.isfinite(signal_1d)]
    if x.size < 3:
        return None, None, None
    dx = np.diff(x)
    ddx = np.diff(dx)
    var_x = float(np.var(x))
    var_dx = float(np.var(dx)) if dx.size > 1 else 0.0
    var_ddx = float(np.var(ddx)) if ddx.size > 1 else 0.0
    if var_x <= 0:
        return None, None, None
    activity = var_x
    mobility = math.sqrt(max(var_dx, 0.0) / var_x)
    mobility_dx = math.sqrt(max(var_ddx, 0.0) / var_dx) if var_dx > 0 else None
    complexity = (mobility_dx / mobility) if (mobility_dx is not None and mobility > 0) else None
    return activity, mobility, complexity


def _zero_crossing_count(signal_1d: np.ndarray) -> int | None:
    x = signal_1d[np.isfinite(signal_1d)]
    if x.size < 2:
        return None
    return int(np.sum((x[:-1] > 0) & (x[1:] <= 0)))


def _slope_sign_changes_count(signal_1d: np.ndarray) -> int | None:
    x = signal_1d[np.isfinite(signal_1d)]
    if x.size < 4:
        return None
    dx = np.diff(x)
    return int(np.sum((dx[:-1] > 0) & (dx[1:] < 0)) + np.sum((dx[:-1] < 0) & (dx[1:] > 0)))


def _roi_indices(ch_names: list[str]) -> dict[str, np.ndarray]:
    normalized = [normalize_ch_name(ch) for ch in ch_names]
    out: dict[str, np.ndarray] = {}
    for roi, names in ROI_CHANNELS.items():
        out[roi] = np.asarray([i for i, name in enumerate(normalized) if name in names], dtype=int)
    return out


def compute_eeg_roi_features(
    data: np.ndarray,
    sfreq: float,
    ch_names: list[str],
) -> tuple[dict[str, float], dict[str, dict[str, float]]]:
    """Compute ROI-level EEG features and return (features, absolute band powers)."""
    features: dict[str, float] = {}
    roi_abs: dict[str, dict[str, float]] = {}
    if data.ndim != 2 or data.shape[1] < 10 or sfreq <= 0:
        return features, roi_abs

    n_samples = data.shape[1]
    nperseg = min(n_samples, max(int(round(sfreq * 2.0)), 64))
    freqs, psd = sp_signal.welch(data, fs=sfreq, nperseg=nperseg, axis=1)
    psd = psd.astype(np.float64, copy=False)
    total_power = _band_power(psd, freqs, 1.0, 40.0)
    total_power = np.where(total_power <= 0, np.nan, total_power)
    roi_idx = _roi_indices(ch_names)

    for roi, idx in roi_idx.items():
        if idx.size == 0:
            continue
        roi_psd = psd[idx, :]
        roi_total = float(np.nanmean(total_power[idx]))
        roi_abs[roi] = {}
        for band, (fmin, fmax) in BANDS_HZ.items():
            band_ch = _band_power(roi_psd, freqs, fmin, fmax)
            band_abs = float(np.nanmean(band_ch))
            roi_abs[roi][band] = band_abs
            features[f"eeg_abs_{band}_{roi}"] = band_abs
            if roi_total and math.isfinite(roi_total) and roi_total > 0:
                features[f"eeg_rel_{band}_{roi}"] = band_abs / roi_total

        theta = features.get(f"eeg_rel_theta_{roi}")
        alpha = features.get(f"eeg_rel_alpha_{roi}")
        beta = features.get(f"eeg_rel_beta_{roi}")
        if theta is not None and alpha is not None and alpha > 0:
            features[f"eeg_ratio_theta_alpha_{roi}"] = theta / alpha
        if theta is not None and beta is not None and beta > 0:
            features[f"eeg_ratio_theta_beta_{roi}"] = theta / beta
        if alpha is not None and beta is not None and beta > 0:
            features[f"eeg_ratio_alpha_beta_{roi}"] = alpha / beta

        roi_data = data[idx, :]
        var_vals = np.var(roi_data, axis=1)
        rms_vals = np.sqrt(np.mean(roi_data**2, axis=1))
        mav_vals = np.mean(np.abs(roi_data), axis=1)
        mean_power_vals = np.mean(roi_data**2, axis=1)
        median_power_vals = np.median(roi_data**2, axis=1)
        ll_vals = (
            np.mean(np.abs(np.diff(roi_data, axis=1)), axis=1)
            if roi_data.shape[1] > 1
            else np.array([])
        )
        zc_counts: list[int] = []
        zc_rates: list[float] = []
        ssc_counts: list[int] = []
        ssc_rates: list[float] = []
        for ch in roi_data:
            zc = _zero_crossing_count(ch)
            if zc is not None:
                zc_counts.append(zc)
                zc_rates.append(float(zc) / float(max(ch.size - 1, 1)))
            ssc = _slope_sign_changes_count(ch)
            if ssc is not None:
                ssc_counts.append(ssc)
                ssc_rates.append(float(ssc) / float(max(ch.size - 2, 1)))
        features[f"eeg_var_{roi}"] = float(np.mean(var_vals))
        features[f"eeg_rms_{roi}"] = float(np.mean(rms_vals))
        features[f"eeg_mav_{roi}"] = float(np.mean(mav_vals))
        features[f"eeg_mean_power_{roi}"] = float(np.mean(mean_power_vals))
        features[f"eeg_median_power_{roi}"] = float(np.mean(median_power_vals))
        if ll_vals.size:
            features[f"eeg_line_length_{roi}"] = float(np.mean(ll_vals))
        if zc_counts:
            features[f"eeg_zero_crossings_{roi}"] = float(np.mean(zc_counts))
            features[f"eeg_zero_crossings_rate_{roi}"] = float(np.mean(zc_rates))
        if ssc_counts:
            features[f"eeg_ssc_{roi}"] = float(np.mean(ssc_counts))
            features[f"eeg_ssc_rate_{roi}"] = float(np.mean(ssc_rates))

        hj_activity: list[float] = []
        hj_mobility: list[float] = []
        hj_complexity: list[float] = []
        entropy_vals: list[float] = []
        for chan_i in idx:
            a, m, c = _hjorth_metrics(data[chan_i, :])
            if a is not None:
                hj_activity.append(a)
            if m is not None and math.isfinite(m):
                hj_mobility.append(m)
            if c is not None and math.isfinite(c):
                hj_complexity.append(c)
            p = psd[chan_i, :]
            mask = (freqs >= 1.0) & (freqs < 40.0)
            ent = _spectral_entropy(p[mask])
            if ent is not None and math.isfinite(ent):
                entropy_vals.append(ent)
        if hj_activity:
            features[f"eeg_hjorth_activity_{roi}"] = float(np.mean(hj_activity))
        if hj_mobility:
            features[f"eeg_hjorth_mobility_{roi}"] = float(np.mean(hj_mobility))
        if hj_complexity:
            features[f"eeg_hjorth_complexity_{roi}"] = float(np.mean(hj_complexity))
        if entropy_vals:
            features[f"eeg_spectral_entropy_{roi}"] = float(np.mean(entropy_vals))

    normalized = [normalize_ch_name(ch) for ch in ch_names]
    idx_f3 = [i for i, name in enumerate(normalized) if name == "F3"]
    idx_f4 = [i for i, name in enumerate(normalized) if name == "F4"]
    if idx_f3 and idx_f4:
        alpha_f3 = _band_power(psd[idx_f3, :], freqs, 8.0, 13.0)
        alpha_f4 = _band_power(psd[idx_f4, :], freqs, 8.0, 13.0)
        f3 = float(np.nanmean(alpha_f3))
        f4 = float(np.nanmean(alpha_f4))
        if f3 > 0 and f4 > 0:
            features["eeg_frontal_alpha_asymmetry_f4_minus_f3"] = float(np.log(f4) - np.log(f3))
    idx_fz = [i for i, name in enumerate(normalized) if name == "Fz"]
    if idx_fz:
        theta_fz = _band_power(psd[idx_fz, :], freqs, 4.0, 8.0)
        total_fz = _band_power(psd[idx_fz, :], freqs, 1.0, 40.0)
        theta_abs = float(np.nanmean(theta_fz))
        total_abs = float(np.nanmean(total_fz))
        features["eeg_fz_theta_abs"] = theta_abs
        if total_abs > 0:
            features["eeg_fz_theta_rel"] = theta_abs / total_abs

    return features, roi_abs


def add_baseline_deltas(
    features: dict[str, float],
    roi_abs: dict[str, dict[str, float]],
    baseline_roi_abs: dict[str, dict[str, float]],
) -> dict[str, float]:
    """Add theta/alpha/beta absolute-power deltas to the subject baseline."""
    out = dict(features)
    for roi, current_bands in roi_abs.items():
        baseline_bands = baseline_roi_abs.get(roi, {})
        for band in BASELINE_BANDS:
            key = f"eeg_abs_{band}_{roi}_delta_base"
            cur = current_bands.get(band)
            base = baseline_bands.get(band)
            out[key] = float("nan") if cur is None or base is None else float(cur - base)
    return out


def count_core_features() -> int:
    """Return the number of core features for one window (expected 138)."""
    rng = np.random.default_rng(0)
    dummy = rng.normal(0.0, 1e-5, size=(19, 250 * 6))
    names = [
        "Pz", "Fz", "Cz", "T6", "T5", "T4", "T3", "F8", "F7", "O2", "O1",
        "P4", "P3", "C4", "C3", "F4", "F3", "FP2", "FP1",
    ]
    features, _ = compute_eeg_roi_features(dummy, 250.0, names)
    return len(features)
