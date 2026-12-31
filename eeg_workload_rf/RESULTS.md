# Results: Random Forest on ds007262 v1.1.0 (EEG-only)

> These tables are the pre-QC `all18` baseline.  Subject/epoch QC and the
> `soft15` / `strict13` / `strict13_amp` retraining results are in
> [`results/QC_REPORT.md`](results/QC_REPORT.md).  The strict13 set matches
> the paper’s 13-participant EEG set and does not improve the 7-class F1.

## Data and features

| Item | Value |
|---|---:|
| Released participants | 18 |
| Trials parsed (main + tutorial) | 1260 (1134 + 126) |
| Kept 6-s trials | 1249 (1124 main + 125 tutorial) |
| Rejected trials | 11 (all >35 dropped samples in the epoch) |
| EEG channels | 19 (10–20, 250 Hz, linked ears in the source) |
| Features per trial | 153 |
| Condition blocks (person × difficulty) | 126 |
| Random forest trees per fit | 300 |
| Primary metric | **macro F1** |

Labels are the seven arithmetic difficulty bands:
`0.6-1.5`, `1.5-2.4`, `2.4-3.3`, `3.3-4.2`, `4.2-5.1`, `5.1-6.0`, `6.0-6.9`.
Tutorial trials are in the feature table but excluded from all training / CV
settings.  The baseline 60-s period after `started_tutorial_artihmetic` is used
for the baseline-delta features.

## Best model per setting

Selection is by mean macro-F1 across folds (primary).  The pooled macro-F1 is
computed on all out-of-fold predictions and is also shown.

| Data setting | CV | Best config | Mean-fold macro-F1 (± SD) | Pooled macro-F1 | Pooled weighted F1 | Pooled accuracy |
|---|---|---|---:|---:|---:|---:|
| 6-s segments | grouped KFold (5) | `gini_all_features` | 0.1665 ± 0.0265 | 0.1750 | 0.1749 | 0.1948 |
| 6-s segments | LOSO | `gini_balanced_subsample` | 0.1575 ± 0.0653 | 0.1804 | 0.1802 | 0.1957 |
| condition blocks | grouped KFold (5) | `gini_all_features` | 0.1651 ± 0.0500 | 0.2141 | 0.2141 | 0.2381 |
| condition blocks | LOSO | `entropy_sqrt` | 0.1198 ± 0.1083 | 0.1936 | 0.1936 | 0.2143 |

Chance macro-F1 for seven balanced classes is ≈ 0.143.  The observed
mean-fold macro-F1 (0.12–0.17) is therefore only slightly above chance.
Segments and condition blocks both have very small signal in this setup.
The condition-block grouped-KFold result looks higher on pooled F1, but its
fold-to-fold variance is large and LOSO is the stricter estimate.

## Criterion comparison (matched `max_features="sqrt"`)

`log_loss` and `entropy` both implement Shannon information gain in
scikit-learn; they are aliases, so their numbers are identical.  Effectively
there are only two split criteria here: Gini and entropy/information gain.

| Data setting | CV | criterion=gini | criterion=entropy | criterion=log_loss |
|---|---|---:|---:|---:|
| segments | grouped KFold | **0.1651** | 0.1537 | 0.1537 |
| segments | LOSO | 0.1380 | **0.1447** | 0.1447 |
| condition blocks | grouped KFold | **0.1306** | 0.1285 | 0.1285 |
| condition blocks | LOSO | 0.1072 | **0.1198** | 0.1198 |

(Values are mean-fold macro-F1; full precision is in `results/rf_results.csv`.)

Gini is slightly strongest in grouped KFold for both data settings; entropy
is slightly stronger in LOSO.  The differences (≈0.01–0.02 F1) are smaller
than the fold-to-fold standard deviation (0.03–0.11), so they are not a
solid basis for declaring one criterion generally better on this sample.

## Other configuration observations

* `max_features=None` (all 153 features at every split) is the best grouped
  KFold variant for both segments and condition blocks.
* `class_weight="balanced_subsample"` helps segment LOSO but hurts the
  condition-block LOSO result; with 7 naturally balanced classes the effect
  is not consistent.
* `min_samples_leaf` was not swept systematically; it remains at the
  scikit-learn default of 1.
* Feature importances for the selected models are saved in
  `results/feature_importance_*.csv` / `.png`.  The strongest features are
  mostly relative delta/theta power and frontal alpha asymmetry, but
  impurities are spread across many features, consistent with weak signal.

## Leakage checks

`eeg_rf/modeling.py` uses `GroupKFold` / `LeaveOneGroupOut` with
`participant_id` as the group.  Before every fit it asserts that the training
and test participant sets are disjoint and raises an error otherwise.  The
imputer and random forest are both inside the per-fold pipeline.  No random
row-level KFold is used.

## Artifacts

| File | Content |
|---|---|
| `results/rf_results.csv` | One row per dataset × CV × config, all scalar metrics |
| `results/rf_results.json` | Same plus per-class precision/recall/F1 and best configs |
| `results/rf_oof_predictions.csv` | Out-of-fold predictions for every row/config |
| `results/confusion_*.png` | Confusion matrices for each best setting |
| `results/feature_importance_*.csv/.png` | Best-setting feature importances |
| `results/best_rf_*.joblib` | Refit best pipelines (local artifacts, git-ignored) |
| `artifacts/preprocessed/subject_qc.csv` | Per-subject retention and QC flags (local) |

## Interpretation and caveats

* The paper's best headline numbers (0.635 within-participant, 0.718 with
  3-s overlap) are for a much easier reduced low-vs-high scenario and fused
  modalities, not for seven-class EEG-only classification.  The present
  numbers are not directly comparable.
* Only 18 independent participants exist; a person contributes 63 main
  trials.  The grouped/LOSO estimates reflect generalisation to new people,
  not the much larger but correlated set of windows.
* A literal whole-recording label cannot be formed: every recording contains
  all seven difficulties.  `condition_blocks` averages all kept trials of a
  fixed participant × difficulty and is the label-consistent "full-block"
  alternative.  It has only 126 rows, so its LOSO estimate is especially
  noisy.
* The upstream multimodal QC was not reproduced; all 18 released participants
  are used.  Upstream-style flags (`started_arithmetic=2` for sub-006/008,
  high dropout p95 for sub-013) are in `subject_qc.csv` for the next iteration.
