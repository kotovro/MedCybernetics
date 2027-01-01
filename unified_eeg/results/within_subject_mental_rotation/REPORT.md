# Within-subject mental rotation check

## Why this dataset

SAM 40's `mirror` task is mirror-image recognition, not mental rotation.  The
healthy public mental-rotation source used here is Hoffmann & Falkenstein
(`NEMAR nm001802`, CC0): 20 healthy adults, 59 scalp EEG channels, 500 Hz
source, 250 Hz NEMAR signal.  It has **mental rotation** and **flanker**
recordings per person; it has **no arithmetic**, so this is a separate
spatial-task check, not an arithmetic-vs-rotation replication.

The only public dataset with both arithmetic and mental rotation in the same
people is BNCI 2015-004; it has 9 patients and CC-BY-NC-ND-4.0, so it was not
included in the healthy line.

## Protocol

- 19 subjects with both rotation and flanker recordings (one subject lacks
  flanker).
- First 300 s shard of each recording; three contiguous 90 s blocks after a
  30 s lead-in.
- 6 s windows, 1 s step; 14 Ivanitsky channels; 5–20 Hz; log power in 5–20,
  theta, alpha, beta; zero-lag Pearson cross-correlation for 91 pairs in each
  band; **329 features**.
- Within-subject **leave-one-block-out** (3 folds): the same considered block
  is held out for both tasks; the other two blocks of both tasks are training.
- Same feature matrix/folds for RandomForest, RBF-SVM and logistic regression.

## Results

Mean over 19 subjects (std in parentheses).

| Classifier | Accuracy | Macro-F1 | AUC |
|---|---:|---:|---:|
| Logistic regression | 0.790 (0.146) | 0.789 (0.148) | 0.834 |
| RBF-SVM | 0.764 (0.151) | 0.763 (0.152) | 0.829 |
| RandomForest | 0.743 (0.169) | 0.741 (0.171) | 0.794 |
| Ivanitsky Pattern Associator | 0.776 (0.160) | 0.775 (0.161) | 0.817 |
| Ivanitsky linear system | 0.681 (0.081) | 0.680 (0.081) | 0.726 |

## Interpretation

With a genuine mental-rotation task the within-subject accuracy is **~0.74–0.79**
(rotation vs flanker), higher than the SAM40 mirror experiment (~0.66–0.67)
and closer in magnitude to Ivanitsky's reported 85–90%.  It is still not a
replication:

- contrast is **mental rotation vs flanker**, not arithmetic vs rotation;
- only the first 300 s per recording and 3 blocks are used;
- 6 s windows, 14 channels, 5–20 Hz;
- 19 healthy subjects, no patients.

## Files

- `features.csv` — 9 690 windows × metadata + 329 features
- `predictions.csv` — OOF predictions for all three classifiers
- `results.csv`, `per_subject_results.csv`, `report.json`

```bash
python unified_eeg/within_subject_mental_rotation.py
```
