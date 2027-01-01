# EEG workload RandomForest: ds007262 v1.1.0 (EEG-only)

Self-contained experiment for the OpenNeuro dataset
[`ds007262` v1.1.0](https://openneuro.org/datasets/ds007262/versions/1.1.0)
(Cognitive Workload 8-level arithmetic).  It adapts the EEG preprocessing and
feature definitions of the v1.0.6 benchmark repository
[`LMBooth/Arithmetic_Workload_Estimation`](https://github.com/LMBooth/Arithmetic_Workload_Estimation)
and trains scikit-learn Random Forest classifiers with macro-F1 as the primary
metric.

The branch name is `fueature-random-forest-classifier` (Git does not allow
spaces in branch names; the requested descriptive name was "feature - random
forest classifier").

## What was run

* **Data download:** 118 objects / 378.9 MiB — root BIDS metadata plus
  `sub-*/eeg/*` for all 18 released participants.  ECG, pupil and XDF are not
  needed for this EEG-only experiment.
* **Preprocessing:** 19 EEG channels, notch 50 Hz, 2–40 Hz 3rd-order IIR
  Butterworth, robust-z bad-channel detection with spherical-spline
  interpolation, average reference, 6 s calculation epochs.  Full details in
  [`UPSTREAM_ADAPTATION.md`](UPSTREAM_ADAPTATION.md).
* **Kept data:** 1249 of 1260 six-second trials (1124 main + 125 tutorial);
  11 trials rejected for >35 dropped samples.  All 18 participants remain in
  the modelling table; the released dataset has no other participants.
* **Features:** the upstream 153-column EEG representation (138 window-level
  ROI features plus 15 theta/alpha/beta baseline deltas).
* **Models:** scikit-learn `RandomForestClassifier` with 300 trees and six
  configurations (gini, entropy, log_loss, max_features variants and
  balanced class weights).
* **Validation:** grouped 5-fold KFold and leave-one-subject-out (LOSO).
  Participants never appear in both training and test; the code asserts this
  for every fold.
* **Data settings:** 6 s segments (one row per trial) and person × difficulty
  condition blocks (all kept trials of one difficulty averaged per person;
  126 rows).
* **QC:** nested sets `all18`, `soft15` and `strict13`; `strict13` is the
  13-participant EEG set from the benchmark paper.  An additional
  `strict13_amp` sensitivity removes trials with peak-to-peak >1000 µV.
  Full details and retrained F1 numbers: [`results/QC_REPORT.md`](results/QC_REPORT.md).

## Results (macro-F1)

Detailed numbers are in [`RESULTS.md`](RESULTS.md), [`results/rf_results.csv`](results/rf_results.csv)
and [`results/rf_results.json`](results/rf_results.json).

| Setting | Best config by mean-fold macro-F1 | Mean-fold macro-F1 | Pooled macro-F1 | Pooled weighted F1 |
|---|---|---:|---:|---:|
| Segments, grouped 5-fold | `gini_all_features` | 0.1665 ± 0.0265 | 0.1750 | 0.1749 |
| Segments, LOSO | `gini_balanced_subsample` | 0.1575 ± 0.0653 | 0.1804 | 0.1802 |
| Condition blocks, grouped 5-fold | `gini_all_features` | 0.1651 ± 0.0500 | 0.2141 | 0.2141 |
| Condition blocks, LOSO | `entropy_sqrt` | 0.1198 ± 0.1083 | 0.1936 | 0.1936 |

The task is seven-class difficulty-band classification (chance macro-F1 is
about 0.14).  The observed F1 is only slightly above chance: the expected
result for a small, noisy, seven-level mental-load dataset with only 18
participants.  The strongest segment model is a `gini` forest using all
features; differences between split criteria are small.

QC was run after the initial `all18` baseline: event-integrity and dropout
rules give `soft15`; additionally requiring no rejected main trial gives
`strict13`, which exactly matches the paper’s 13-participant EEG set.
QC does not rescue the 7-class F1 (best strict13 mean-fold macro-F1 0.151 on
segments and 0.156 on condition blocks; amplitude-filtered strict13 reaches
0.169 / 0.161 for segments but 0.125 / 0.102 for blocks).  See
[`results/QC_REPORT.md`](results/QC_REPORT.md) and
[`results/rf_best_by_qc.csv`](results/rf_best_by_qc.csv).

## Why "whole recordings" is condition-block aggregation here

A literal 690-s recording has **all seven difficulty labels** inside it, so a
single workload label per whole recording does not exist.  The
`condition_blocks` setting is the label-consistent large-block variant:
for each participant and difficulty, all kept trials of that difficulty
(nine in the released design, minus rejected windows) are averaged into one
153-feature vector.  This gives 18 × 7 = 126 labelled rows and is the
setting used to test "full blocks of individual people".  The script also
writes `artifacts/preprocessed/features_full_recording_subject_means.csv`
(18 subject-level mean feature rows) for inspection, but those rows have no
single workload label and are not used for supervised training.

## Reproduce

From the `eeg_workload_rf/` directory:

```powershell
python -m pip install -r requirements.txt
python download_dataset.py --out data/ds007262
python preprocess.py --bids-root data/ds007262 --out artifacts/preprocessed
python qc.py --preprocessed artifacts/preprocessed
python train_random_forest.py --out results --n-estimators 300 --subject-set all18
python -m nbconvert --to notebook --execute --inplace notebooks/random_forest_experiments.ipynb
python compare_qc.py --out results
```

The notebook is executable and contains separate cells for the `gini`,
`entropy`, `log_loss`, all-feature and balanced-weight configurations.
`log_loss` and `entropy` are aliases in scikit-learn (both use Shannon
information gain), so they give identical fits.

## Layout

| Path | Purpose |
|---|---|
| `download_dataset.py` | S3 download of the EEG-only ds007262 v1.1.0 subset |
| `preprocess.py` | CLI wrapper for cleaning/epoching/features |
| `qc.py` | Subject/epoch QC, nested QC sets and filtered training tables |
| `train_random_forest.py` | Full six-configuration, two-dataset, two-CV benchmark |
| `compare_qc.py` | Compare all18/soft15/strict13/strict13_amp model results |
| `eeg_rf/trials.py` | v1.1.0 event parsing and trial table |
| `eeg_rf/preprocessing.py` | EEG cleaning, baseline, epochs, condition blocks |
| `eeg_rf/features.py` | 153 upstream-compatible ROI features |
| `eeg_rf/modeling.py` | leakage-safe GroupKFold/LOSO evaluation and metrics |
| `notebooks/random_forest_experiments.ipynb` | Criterion-by-criterion notebook |
| `results/` | Metrics, OOF predictions, confusion matrices, feature importances |
| `results/QC_REPORT.md` | Subject/epoch QC, QC sets and QC-filtered model comparison |
| `UPSTREAM_ADAPTATION.md` | Exact v1.0.6 → v1.1.0 changes and known caveats |

## Limitations

* The main table above uses all 18 released participants (`all18`).  QC sets
  are provided separately (`soft15`, `strict13`); details:
  `results/QC_REPORT.md`.  The strict set excludes `sub-006` and `sub-008`
  (duplicated `started_arithmetic` markers), `sub-013` (dropout p95 39.8 >
  35), plus `sub-011` and `sub-020` (one/three rejected main trials).  Bad
  channels were flagged and interpolated for 8 participants (12 channels in
  total); none was excluded solely for bad channels.
* No ICA, EOG correction, ASR/autoreject, amplitude-based epoch rejection or
  ECG/pupil processing is used.  The upstream optional ICA branch only targets
  ECG components and is disabled in the benchmark; it was not ported.
* Only one random seed (42) and 300 trees are used.  Criterion differences are
  small relative to fold-to-fold variance.
* The 7-class difficulty target is much harder than the paper's reduced
  low-vs-high scenarios; do not compare these numbers with the paper's 0.635
  within-participant fused result without matching the label scenario.

Data and generated `artifacts/` are **not** committed; they are downloaded or
created locally.  Code is available in this branch; results and small figures
are in `results/`.
