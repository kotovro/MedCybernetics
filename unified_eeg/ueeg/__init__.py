"""Unified multi-dataset EEG feature builder.

The package deliberately keeps raw data out of git.  Run
``python unified_eeg/build_unified.py`` after installing
``unified_eeg/requirements.txt`` (or set PYTHONPATH to a local ``.deps``).
"""
from __future__ import annotations

import sys
from pathlib import Path

# This repository is developed in a sandbox where wheels are unpacked into
# <repo>/.deps instead of site-packages.  Harmless when .deps does not exist.
_DEPS = Path(__file__).resolve().parents[2] / ".deps"
if _DEPS.is_dir() and str(_DEPS) not in sys.path:
    sys.path.insert(0, str(_DEPS))
