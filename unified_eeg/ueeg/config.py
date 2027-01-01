"""Shared constants for the unified EEG dataset."""
from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
UNIFIED_ROOT = Path(__file__).resolve().parents[1]
CACHE = UNIFIED_ROOT / "cache"
RESULTS = UNIFIED_ROOT / "results"

TARGET_FS = 128.0
WINDOW_SEC = 4.0
WINDOW_SAMPLES = int(TARGET_FS * WINDOW_SEC)

# Primary analysis bands (Hz).  Gamma is capped at 45 Hz to avoid 50 Hz
# line noise and stays below the 64 Hz Nyquist of the 128 Hz target grid.
BANDS: list[tuple[str, float, float]] = [
    ("delta", 1.0, 4.0),
    ("theta", 4.0, 8.0),
    ("alpha", 8.0, 13.0),
    ("beta", 13.0, 30.0),
    ("gamma", 30.0, 45.0),
]
BAND_NAMES = [b[0] for b in BANDS]

# The six electrodes present in every core dataset (SAM 40, PROTEUS, Shin,
# ds007262, EEGMAT).  Channel-level features are emitted for these only.
COMMON_CHANNELS = ["F3", "F4", "CZ", "P3", "PZ", "P4"]

# Coarse topography that tolerates different cap montages.  A region feature
# is the mean over all channels of that region that a dataset actually has.
REGION_SETS: dict[str, set[str]] = {
    "frontal": {
        "FP1", "FP2", "F7", "F3", "FZ", "F4", "F8", "AF3", "AF4", "AFP1", "AFP2",
        "AFF1H", "AFF2H", "AFF5H", "AFF6H", "F1", "F2", "F5", "F6", "F9", "F10",
    },
    "central": {
        "C1", "C2", "C3", "CZ", "C4", "C5", "C6", "FC1", "FC2", "FC3", "FC4",
        "FC5", "FC6", "FCZ", "CP1", "CP2", "CP3", "CP4", "CP5", "CP6", "CPZ",
        "FCC3H", "FCC4H", "FCC5H", "FCC6H", "CCP3H", "CCP4H", "CCP5H", "CCP6H",
    },
    "temporal": {"T7", "T8", "FT9", "FT10", "TP7", "TP8"},
    "parietal": {"P1", "P2", "P3", "PZ", "P4", "P5", "P6", "P7", "P8"},
    "occipital": {
        "O1", "OZ", "O2", "PO3", "PO4", "PO7", "PO8", "PO9", "PO10",
        "POO1", "POO2", "PPO1H", "PPO2H",
    },
}
REGION_NAMES = ["frontal", "central", "temporal", "parietal", "occipital"]

# Old 10-20 names used by ds007262 / EEGMAT.
ALIASES = {"T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8"}


def normalize_channel(name: str) -> str:
    ch = name.strip().upper().replace(" ", "").replace("-", "")
    if ch.startswith("EEG"):
        ch = ch[3:]
    ch = ch.replace("FP", "FP")  # keep UP; explicit for readability
    return ALIASES.get(ch, ch)


def region_of(channel: str) -> str | None:
    ch = normalize_channel(channel)
    for region in REGION_NAMES:
        if ch in REGION_SETS[region]:
            return region
    # Fallbacks for non-standard 10-10 names used by Shin/PROTEUS/SAM 40.
    if ch.startswith(("FP", "AF", "F")):
        return "frontal"
    if ch.startswith(("C", "FC", "CP", "FCC", "CCP")):
        return "central"
    if ch.startswith(("T", "FT", "TP")):
        return "temporal"
    if ch.startswith("P") and not ch.startswith(("PO", "PPO")):
        return "parietal"
    if ch.startswith(("O", "PO", "PPO")):
        return "occipital"
    return None
