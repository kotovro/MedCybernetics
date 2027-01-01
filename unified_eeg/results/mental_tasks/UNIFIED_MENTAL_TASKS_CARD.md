# Unified mental-task dataset: arithmetic vs imagery

## Что это

Отдельный срез `unified_eeg`, собранный под чистые ментальные задачи: **арифметика**
против **образных/зрительно-пространственных** задач. Rest и motor исключены.
Синтетики, SMOTE и импутации нет: только реальные ЭЭГ-записи.

- **80 уникальных испытуемых**
- **арифметика — 58** (SAM 40: 40; ds007262: 18)
- **образные — 62** (SAM 40 mirror: 40; Visual Imagery: 22)
- **40 человек в обоих классах**, 18 только арифметика, 22 только образные
- **3 228 окон** (арифметика 1 848, образные 1 380)
- **168 признаков** на окно
- **4 с окно**, **128 Гц** — общая сетка; источник Visual Imagery — 4-с пробы, поэтому 4 с, а не 6 с

## Состав

| Датасет | Задачи | Окон | Испытуемых | Записей | Каналы | Лицензия |
|---|---|---:|---:|---:|---:|---|
| SAM 40 | arithmetic, mirror→imagery | 1 440 | 40 | 240 | 32 | CC-BY-4.0 |
| ds007262 v1.1.0 | arithmetic only | 1 128 | 18 | 18 | 19 | CC0-1.0 |
| Visual Imagery (nm001384) | imagery only | 660 | 22 | 22 | 32 | CC-BY-4.0* |

\* NEMAR `nm001384` указывает CC-BY-4.0, но зеркало `nm000242` того же набора — CC-BY-NC-ND-4.0. Перед публикацией/перераспределением проверить лицензию у авторов.

Visual Imagery: Gao et al., *Scientific Data* 13, 194 (2026), doi:[10.1038/s41597-025-06512-5](https://doi.org/10.1038/s41597-025-06512-5).

## Что именно взято из Visual Imagery

Компактный срез: **одна сессия (`ses-01`), только `avi` (animals), первые 30 проб
на запись, первые две 300-с shard-части**. Это даёт 22 испытуемых и 660 окон.
Полные три категории и обе сессии доступны флагами:

```bash
python unified_eeg/build_mental_tasks.py \
  --visual-tasks avi,fvi,ovi --visual-trials 0 --visual-shards 0
```

## Гармонизация

- ресемплинг всех источников до **128 Гц** (polyphase FIR);
- окна **4 с**, 50% overlap не используется;
- Butterworth 1–45 Гц zero-phase на окно;
- CAR по доступным каналам;
- имена каналов нормализованы (T3/T4/T5/T6 → T7/T8/P7/P8);
- признаки: региональные relative power, 6 общих электродов, асимметрии,
  глобальные отношения, спектральная энтропия и 75 coherence-признаков;
- отсутствующие области/каналы остаются `NaN`, без импутации;
- absolute power (`logabs_*`) аппаратно-зависима — для кросс-датасетных моделей
  использовать `rel_*` и `coh_*`.

## Проверка

Модель: median-impute → StandardScaler → L2 logistic regression с
`class_weight="balanced"`, subject-disjoint LOSO.

| Условие | Признаки | Macro-F1 | Balanced acc | AUC |
|---|---|---:|---:|---:|
| SAM 40, LOSO (чистый контраст) | power | 0.534 | 0.534 | 0.543 |
| SAM 40, LOSO | connectivity | 0.552 | 0.552 | 0.584 |
| SAM 40, LOSO | power+connectivity | 0.549 | 0.549 | 0.589 |
| Все 80, pooled LOSO | power | 0.733 | 0.748 | 0.831 |
| Все 80, pooled LOSO | connectivity | 0.780 | 0.787 | 0.899 |
| Все 80, pooled LOSO | power+connectivity | 0.785 | 0.791 | 0.898 |

**Важно:** pooled-числа завышены датасетным конфаундом: арифметика приходит из
SAM 40 + ds007262, образные — из SAM 40 + Visual Imagery. Leave-one-dataset-out
перенос плохой: SAM 40 ≈ 0.50 balanced accuracy; recall арифметики на ds007262
0.19–0.28; recall образных на Visual Imagery 0.00. Это sanity-check, а не
бенчмарк. Чистый контраст — только внутри SAM 40 (40 человек, 40/40 классов).

## RandomForest sweep

`rf_mental_tasks.py` — 41 конфигурация (criterion, max_features, min_samples_leaf,
max_depth, min_samples_split, class_weight, bootstrap, n_estimators), 5-кратный
`StratifiedGroupKFold` по испытуемым; top-3 конфигурации дополнительно проверены
LOSO. Основной набор признаков — 142 scale-free (relative power + coherence).

- **SAM 40, чистый контраст:** лучший — `entropy`, `max_features=log2`,
  `min_samples_leaf=1`, `class_weight=balanced_subsample`, **600 деревьев**:
  macro-F1 **0.585 ± 0.021**, balanced accuracy **0.587**, AUC **0.607**.
  При 300 деревьях — 0.581; LOSO top-3 — 0.560–0.575.
- **SAM 40 по наборам признаков:** scale_free 0.581, connectivity 0.570,
  all 0.558, power 0.532.
- **Pooled, 80 человек:** лучшее по F1 — `entropy`, `sqrt`, leaf1,
  balanced_subsample, 300 деревьев, **all 168 признаков**: macro-F1 **0.804**,
  AUC **0.916**. На scale-free — 0.794 / 0.906. Pooled-числа читать как
  «есть датасетный shortcut», а не как качество распознавания задач.
- LOSO top-3 pooled — 0.790–0.792 по macro-F1, но LOSO здесь не убирает
  датасетный конфаунд: у 18 и 22 испытуемых только один класс.

Файлы: `rf/rf_mental_tasks_results.csv`, `rf/rf_mental_tasks_report.json`,
`rf/rf_oof_sam40.csv`, `rf/rf_oof_pooled.csv`,
`rf/rf_feature_importance_{sam40,pooled}.csv`.

## Within-subject Ivanitsky-style check

- **SAM40**, 6-с окна с шагом 1 с, 14 каналов, 5–20 Гц, 329 признаков
  (лог-мощности + 273 кросс-корреляции), leave-one-run-out, 40 человек:
  logistic 0.668 accuracy / 0.718 AUC, RBF-SVM 0.670 / 0.714,
  RandomForest 0.659 / 0.705, Ivanitsky Pattern Associator 0.667 / 0.716,
  Ivanitsky linear system (pseudoinverse) 0.621 / 0.669.
- **Mental rotation** (Hoffmann & Falkenstein, NEMAR nm001802), 19 здоровых,
  rotation vs flanker, те же признаки/протокол по 90-с блокам:
  logistic 0.790 / 0.834, RBF-SVM 0.764 / 0.829, RF 0.743 / 0.794,
  Ivanitsky Pattern Associator 0.776 / 0.817, linear system 0.681 / 0.726.
  В здоровом наборе нет арифметики; это отдельная проверка spatial-задачи,
  не arithmetic-vs-rotation.

Отчёты: `../within_subject_sam40/REPORT.md` и
`../within_subject_mental_rotation/REPORT.md`.

## Ограничения

- SAM 40 mirror — распознавание зеркальных изображений, а не mental rotation;
  Visual Imagery — свободное воображение, не SAM 40 mirror; они объединены в
  широкий класс «образные» сознательно.
- Visual Imagery: 32 канала, но 30 проб на испытуемого — компактный срез, не
  полный набор; полный набор доступен флагами сборки.
- Лицензия Visual Imagery требует проверки (см. выше).
- 4 с — компромисс под 4-с пробы Visual Imagery; 6 с дали бы лучшее частотное
  разрешение, но потребовали бы добирать 2 с из rest/следующей пробы.
- Это признаковая таблица, сырых сигналов в ней нет.

## Файлы

- `unified_dataset.csv` / `unified_dataset.parquet` — 3 228 × 192 (метаданные + 168 признаков)
- `unified_manifest.csv` — 280 исходных записей
- `dataset_summary.csv` — счётчики по датасетам/классам
- `build_summary.json` — сборка, классы, лицензии, failures
- `mental_tasks_results.csv` / `mental_tasks_report.json` — LOSO/LODO-проверка

## Воспроизведение

```bash
python unified_eeg/build_mental_tasks.py --workers 6
python unified_eeg/analyze_mental_tasks.py
```
