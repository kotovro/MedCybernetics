# Adaptation notes: v1.0.6 benchmark code → ds007262 v1.1.0

Reference code:
[`LMBooth/Arithmetic_Workload_Estimation`](https://github.com/LMBooth/Arithmetic_Workload_Estimation),
commit `a26b91d6a212a49d78affc2e58253924097d8768` (README targets ds007262
v1.0.6).  The target here is ds007262 **v1.1.0**.

The upstream pipeline is much wider than this experiment (ECG, pupil, fusion,
deep models, five class scenarios).  Only the EEG-relevant methods were
ported, plus one extra data setting (`condition_blocks`) used by this branch.

## Input selection

v1.1.0 keeps the same 19-channel 10–20 EEG, 250 Hz, BrainVision format, but a
single BrainVision file contains 24 channels:

* 19 channels typed as EEG;
* `D1` (ECG), and `D2`–`D5` (MISC), according to `sub-*_channels.tsv`.

`download_dataset.py` downloads only root metadata and `sub-*/eeg/*` (118
objects, 378.9 MiB).  The pupil and ECG trees are not needed for the EEG-only
experiment.  `preprocess.py` selects the 19 EEG channels by the `type` column
in `channels.tsv`, not by assuming MNE's channel-type interpretation.

v1.1.0 events are already aligned so that `onset` is relative to the EEG
start (stated in the dataset README), so no LSL-to-EEG shift is applied.

## Ported operations

| Stage | Upstream | This branch |
|---|---|---|
| Trial table | `build_trial_table.py`: pair cue markers with outcome events, `calc_start = cue_onset - 6 s` | `eeg_rf/trials.py`, same pairing; v1.1.0 offsets used directly |
| EEG read | `stage2_preprocess.py` BrainVision → `pick("eeg")` | same, via `eeg_rf/preprocessing.py` |
| Unit sanity | `ensure_eeg_data_in_volts` before filtering | **moved after filtering**; see below |
| Filtering | 50 Hz notch, 2–40 Hz IIR Butterworth order 3 | same |
| Bad channels | robust z of channel std >5; flat <0.5 µV; spherical spline interpolation | same, plus `standard_1020` montage and channel-name aliases |
| Reference | average reference | same |
| ICA | optional FastICA, ECG-correlation components only, off by default | **not ported** (EEG-only experiment) |
| Epoching | 6 s `calc_fixed` windows; coverage <0.8 drop; >35 dropped samples drop | same defaults; 3-s overlap option not used |
| Features | 138 ROI/window features + 15 theta/alpha/beta baseline deltas = 153 | same definitions, same count; see `eeg_rf/features.py` |
| Baseline | upstream Stage 1 HR baseline starts at `started_tutorial_artihmetic`; Stage 4 feature deltas start at `started_arithmetic` | uses the Stage-1 anchor `started_tutorial_artihmetic` + 60 s; documented discrepancy below |
| QC | multimodal Stage 1, strict subject carry-forward | **not applied**; all 18 released subjects used, QC flags saved |
| ML | multiple classical/neural models, protocols | RandomForest only, group KFold and LOSO |

## Important v1.1.0-specific fix: unit heuristic

The upstream `ensure_eeg_data_in_volts` scales the data by `1e-6` if the
95th percentile of absolute amplitude exceeds 0.01 (assumed to be µV stored
as V).  In v1.1.0 the raw, pre-filter/pre-reference EEG has large DC offsets:
for `sub-001` the pre-filter p95 is ≈1.45 V-equivalent, while after the 50 Hz
notch + 2–40 Hz filter it is ≈4.4e-5 V (std ≈20 µV).  Applying the upstream
heuristic before filtering makes every channel look flat and then
`set_eeg_reference("average")` fails because all channels are marked bad.

MNE already parses the BrainVision header units and returns volts.  This
port therefore filters first and applies the amplitude sanity heuristic only
after filtering.  The filtered data are left in volts.  This is the main
correctness fix required for v1.1.0.  It is implemented in
`clean_eeg()` in `eeg_rf/preprocessing.py`.

## Differences / caveats relative to upstream

1. **QC is a separate post-preprocessing step.** The paper's Stage 1 used
   marker counts, dropped-sample thresholds and pupil confidence.  This
   EEG-only package has no pupil/ECG data, but `qc.py` implements the
   EEG-relevant event/dropout checks and an epoch-level amplitude report.
   Its `strict13` set — soft QC plus no rejected main trial — reproduces the
   paper's 13-participant EEG set (`all18` minus sub-006, sub-008, sub-011,
   sub-013, sub-020).  The original `preprocess.py` deliberately keeps all
   released subjects; QC filtering is explicit and produces separate
   `features_*_qc13.csv`, `_qc15.csv` and `_qc13_amp.csv` tables.
2. **Baseline anchor discrepancy.** Upstream Stage 1 computes HR baseline
   from `started_tutorial_artihmetic` + 60 s; upstream Stage 4 computes
   relative EEG features from a 60 s window before `started_arithmetic`.
   This branch uses the Stage-1/README-consistent anchor
   (`started_tutorial_artihmetic`, 60 s) for EEG baseline deltas.  Baseline
   metadata is stored in the preprocessing summary.
3. **No ICA.** The only upstream ICA use is optional ECG-component removal,
   which needs the ECG channel and is not part of the reported runs.  It is
   irrelevant for EEG-only data and no eye-blink component selection exists
   upstream anyway.
4. **Tutorial trials** remain in `features_segments.csv` (125 kept) for
   transparency, but are filtered out of ML.  The upstream `baseline` class
   (tutorial relabelled as baseline) is **not** reproduced; the target here is
   the seven main difficulty bands.
5. **Condition blocks are new.** Upstream has only trial-level windows.  A
   person × difficulty block averages the 153 features over all kept trials
   of that difficulty.  It is the label-consistent "full block" setting; a
   literal whole recording contains all seven labels and cannot be used as one
   supervised workload sample.

## Verification performed

* `features_segments.csv`: 1249 rows, 153 `eeg_*` columns, no NaN feature
  cells after extraction.
* 18 subjects × 70 parsed trials = 1260; 1124 main + 125 tutorial kept;
  11 rejected for `dropped_samples_threshold`.
* `features_condition_blocks.csv`: 126 rows = 18 participants × 7 difficulty
  bands.
* `subject_qc.csv` and `preprocess_log.csv` preserve per-subject retention,
  bad channels and baseline windows.
