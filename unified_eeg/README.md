# unified_eeg — один гармонизированный датасет из перспективных EEG-наборов

Подпроект берёт 8 наборов, отмеченных в `IVANITSKY_DATASET_RANKING.md`
(ветка `feature-more-datasets`) как самые близкие к постановке Иваницкого,
проверяет их по первоисточникам и собирает **одну** признаковую таблицу из
доступных наборов.

Подробный разбор — [`DATASET_ANALYSIS.md`](DATASET_ANALYSIS.md).
Карточка данных — [`results/UNIFIED_DATASET_CARD.md`](results/UNIFIED_DATASET_CARD.md).

## Результат

- **9 875 окон** по 4 с × **168 признаков** × **142 испытуемых** × **573 записи**
- 6 наборов: SAM 40, PROTEUS BCI, Shin 2017B, OpenNeuro ds007262, EEGMAT
  и OpenNeuro ds007955 (последний — как verbal-расширение).
- Не включены: BNCI 2015-004 (пациенты + CC-BY-NC-ND-4.0) и
  Modified Flanker and Mental Rotation (Harvard Dataverse недоступен из среды).
- **Основная задача: `arithmetic vs motor`** на PROTEUS + Shin2017B.
  `spatial` (только SAM40) из основной задачи убран; `rest` доступен как
  третий класс (`arithmetic / motor / rest`) в обоих наборах.

## Отдельный чистый срез: арифметика против образных

`build_mental_tasks.py` собирает только ментальные задачи, без rest и motor:

- SAM 40: arithmetic + mirror (mirror переименован в `imagery` для этого среза);
- ds007262 v1.1.0: только arithmetic (rest выброшен);
- Visual Imagery (NEMAR nm001384): только imagery.

Результат: **80 человек**, арифметика 58, образные 62, 3 228 окон по 4 с,
128 Гц, 168 признаков. Подробно — `results/mental_tasks/UNIFIED_MENTAL_TASKS_CARD.md`.
Проверка — `analyze_mental_tasks.py`; внутри SAM 40 контраст слабый, pooled/LODO
затронуты датасетным конфаундом.

```bash
python unified_eeg/build_mental_tasks.py --workers 6
python unified_eeg/analyze_mental_tasks.py
python unified_eeg/rf_mental_tasks.py
```

RF-прогон: 41 конфигурация на двух представлениях (SAM40 и pooled), 5-кратный
StratifiedGroupKFold и LOSO для top-3; результаты — в
`results/mental_tasks/rf/`.

## Within-subject проверка в духе Иваницкого

```bash
python unified_eeg/within_subject_sam40.py
python unified_eeg/within_subject_mental_rotation.py
```

- `within_subject_sam40.py` — SAM40, 40 человек, 6-с окна с шагом 1 с, 14
  каналов Иваницкого, 5–20 Гц, лог-мощности + 273 кросс-корреляции, 329
  признаков, leave-one-run-out; RF/SVM/логистическая регрессия: ~0.66–0.67
  accuracy; Ivanitsky Pattern Associator ~0.667, linear system (pseudoinverse)
  ~0.621.
- `within_subject_mental_rotation.py` — Hoffmann & Falkenstein (NEMAR nm001802),
  19 здоровых, mental rotation vs flanker, те же признаки и протокол:
  logistic ~0.790, Pattern Associator ~0.776, linear system ~0.681.
  Это не arithmetic-vs-rotation: в здоровом наборе арифметики нет; BNCI с
  arithmetic+rotation — 9 пациентов и CC-BY-NC-ND.

Подробности: `results/within_subject_sam40/REPORT.md` и
`results/within_subject_mental_rotation/REPORT.md`.

Within-subject на всех 80 человеках невозможен: ds007262 содержит только
арифметику, VisualImagery — только образы; оба класса в одном человеке есть
только в SAM40. Поэтому within-subject как у Иваницкого — это SAM40 (40
человек) и отдельная mental-rotation проверка (19 человек).

## Файлы

| Путь | Что |
|---|---|
| `build_unified.py` | сборка: адаптеры → загрузка → ресемплинг → признаки |
| `merge_parts.py` | склейка per-dataset частей в итоговую таблицу |
| `analyze_unified.py` | QC-views + LOSO / leave-one-dataset-out проверка |
| `smote_ablation.py` | контролируемое сравнение SMOTE / class weights / random oversampling |
| `ueeg/datasets.py` | адаптеры шести наборов и разметка окон |
| `ueeg/readers.py` | BrainVision, EDF, EEGLAB `.set` |
| `ueeg/zarr_reader.py` | минимальный Zarr v3 reader для NEMAR (sharding + Blosc) |
| `ueeg/harmonize.py` | 128 Гц, 4 с, 1–45 Гц, CAR, Welch PSD, 168 признаков |
| `ueeg/config.py` | полосы, области, алиасы каналов |
| `results/unified_dataset.csv` | итоговая таблица |
| `results/unified_dataset.parquet` | то же в parquet |
| `results/unified_manifest.csv` | 573 исходные записи |
| `results/dataset_summary.csv` | счётчики по датасетам и классам |
| `results/feature_dictionary.csv` | описание 168 признаков |
| `results/classifier_results.csv` | LOSO/LODO-оценки |
| `results/smote_ablation.csv` | SMOTE / class weights / random oversampling |
| `results/views/` | срезы (генерируются `analyze_unified.py`; локально, в git не входят): `arithmetic_vs_motor.csv`, `arithmetic_motor_rest.csv`, `motor_vs_rest.csv`, `arithmetic_vs_rest.csv`, `four_class.csv`, `unified_core.csv` |

## Запуск

```bash
pip install -r unified_eeg/requirements.txt
# полная сборка (кэш сырых данных — в unified_eeg/cache, в git не попадает)
python unified_eeg/build_unified.py
python unified_eeg/analyze_unified.py
```

Если сборка запускается по частям (удобно при обрывах загрузки):

```bash
python unified_eeg/build_unified.py --datasets SAM40 --out unified_eeg/results/parts/SAM40
python unified_eeg/build_unified.py --datasets PROTEUS --out unified_eeg/results/parts/PROTEUS
# ... для Shin2017B, ds007262, EEGMAT, ds007955
python unified_eeg/merge_parts.py
python unified_eeg/analyze_unified.py
```

В среде разработки зависимости распакованы в `<repo>/.deps` (см.
`_tools/wheel_install.py`), поэтому запуск шёл с
`PYTHONPATH="C:/Repositories/MedCybernetics/.deps"`.

## Техники гармонизации (коротко)

1. Единый слой доступа: OpenNeuro S3, NEMAR zarr v3, PhysioNet EDF, EEGLAB.
2. Ресемплинг всех наборов до 128 Гц; окна 4 с; фильтр 1–45 Гц; CAR.
3. Пространственная гармонизация через 5 областей + 6 общих электродов;
   отсутствующие каналы/области — `NaN`, без скрытой импутации.
4. Единая таксономия меток `task_family` при сохранении исходной метки.
5. Признаки: относительные и логарифмические мощности полос, асимметрии,
   глобальные отношения, спектральная энтропия и **межобластная когерентность**
   (75 признаков `coh_*` — прокси синхронизации областей).
6. По-строчные лицензии; BNCI с NoDerivatives исключён.

## Важные ограничения

- `spatial` есть только в SAM 40; `verbal` — в PROTEUS и ds007955;
  `motor` — в PROTEUS и Shin2017B. Полноценного 4-классового баланса нет.
- Исходные наборы **не одинаково сырые**: SAM 40, PROTEUS, ds007262, ds007955 —
  сырые; Shin — предобработан авторами; EEGMAT — после ICA и фильтра.
- `logabs_*` и `total_log_power` зависят от аппаратного масштаба
  (ds007262 — outlier); для кросс-датасетных моделей используйте `rel_*`/`coh_*`.
- ds007955 шумный, 8 каналов, подписи каналов в `.set` и BIDS расходятся.
- EEGMAT уже предобработан (ICA + фильтр); фоновые файлы разной длины.
- PROTEUS zarr — 250 Гц (исходные EDF 500 Гц).
- Shin2017B — GPL-3.0 по метаданным NEMAR, требуется подтверждение у авторов.
- В Shin `motor` взят из `ses-0imagery`, а `arithmetic`/`rest` — из
  `ses-1arithmetic`: класс частично конфаундирован с сессией.
- Когерентность — baseline-прокси синхронизации, чувствительна к объёмному
  проведению; для строгих выводов нужны wPLI/PLI, imaginary coherence,
  Granger/transfer entropy.
