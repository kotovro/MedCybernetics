# Within-subject SAM 40: arithmetic vs mirror-image recognition

## Protocol

- **40 subjects**, each with 3 runs of arithmetic and 3 runs of mirror recognition (25 s runs).
- **6 s windows, 1 s step**: 20 windows per run, 120 windows per subject (60 per class).
- **14 Ivanitsky channels**: F3, F4, C3, C4, P3, P4, O1, O2, F7, F8, T7/T3, T8/T4, P7/T5, P8/T6.
- **5–20 Hz**; per channel log power in 5–20, theta 5–8, alpha 8–13, beta 13–20;
  zero-lag Pearson cross-correlation for all 91 channel pairs in theta/alpha/beta.
  **329 features** per window.
- **One classifier per subject**, 3 folds = leave-one-run-out: the held-out run
  of arithmetic and the held-out run of mirror are tested together; the other
  two runs of both tasks are training. No run/time overlap between train and test.
- Same folds and feature matrix for **RandomForest**, **RBF-SVM** and **logistic
  regression**.

## Results

Mean over 40 subjects (std in parentheses); AUC is from per-subject OOF probabilities.

| Classifier | Accuracy | Macro-F1 | AUC |
|---|---:|---:|---:|
| Logistic regression | 0.668 (0.117) | 0.665 (0.119) | 0.718 |
| RBF-SVM | 0.670 (0.113) | 0.665 (0.116) | 0.714 |
| RandomForest | 0.659 (0.120) | 0.656 (0.123) | 0.705 |
| Ivanitsky Pattern Associator (sigmoid, delta rule, 1000 epochs) | 0.667 (0.116) | 0.664 (0.117) | 0.716 |
| Ivanitsky linear system (pseudoinverse, one-hot) | 0.621 (0.121) | 0.618 (0.122) | 0.669 |

Pooled OOF over windows is essentially the same. The Pattern Associator is
numerically on par with logistic/RBF-SVM; the pseudoinverse linear system is
clearly weaker on this low-data task (40 training windows/class).

## Interpretation

Overlapping windows + Ivanitsky-style features + within-subject CV raise the
clean SAM40 result from ~0.58 (4 s non-overlapping, 142 harmonised features,
cross-subject) to **~0.66–0.67**. That is still well below Ivanitsky's
85–90%:

- here only **40 training windows per class** per subject (Ivanitsky had
  roughly 60–70 tasks per type), so this is a low-data regime;
- SAM40 mirror recognition is **not** mental rotation / figure completion;
- SAM40 is 32-channel Emotiv at 128 Hz from 25 s runs; Ivanitsky used 14
  channels at 200 Hz with 5–20 s epochs;
- no rest/motor trials are used.

The four neural/regularised classifiers are within ~1 percentage point of
each other; the large differences are only between them and the simple
pseudoinverse linear system. None approaches 85–90%.

## Files

- `features.csv` — 4 800 windows × metadata + 329 features
- `predictions.csv` — OOF predictions for all three classifiers
- `results.csv` — aggregate metrics
- `per_subject_results.csv` — per-subject accuracy/F1/AUC
- `report.json` — protocol and summary

Reproduce:

```bash
python unified_eeg/within_subject_sam40.py
```
