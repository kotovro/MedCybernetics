# Анализ перспективных EEG-датасетов и сборка одного объединённого датасета

> Основание: ранжирование из `IVANITSKY_DATASET_RANKING.md` (ветка `feature-more-datasets`):
> 8 наборов, из них «ядро» — 6 здоровых скальповых ЭЭГ-наборов. Здесь мы проверили
> эти 8 наборов по первоисточникам и метаданным, а затем собрали один
> гармонизированный признаковый датасет.
>
> Итог: **9 875 окон × 168 признаков × 142 испытуемых × 573 записи**.
> Основная таблица: [`results/unified_dataset.csv`](results/unified_dataset.csv)
> (и `results/unified_dataset.parquet`). Карточка: [`results/UNIFIED_DATASET_CARD.md`](results/UNIFIED_DATASET_CARD.md).

---

## 1. Проверка исходного списка из 8 наборов

| № | Датасет | Что было в ранжировании | Что проверено по источнику | Лицензия | Доступ | Решение |
|---|---|---|---|---|---|---|
| 1 | **SAM 40** ([NEMAR nm001217](https://nemar.org/dataset/nm001217)) | 40 чел., 32 канала, 128 Гц, арифметика / зеркальные изображения / релаксация, блоки 25 с | Подтверждено: 40 участников, 32 канала Emotiv Epoc Flex, 128 Гц, **4 задачи** (есть ещё Stroop), 480 записей = 4 задачи × 3 прогона × 25 с | CC-BY-4.0 | Да, NEMAR zarr | **Включён** (arithmetic / mirror→spatial / relax→rest) |
| 2 | **PROTEUS BCI** ([NEMAR nm000290](https://nemar.org/dataset/nm000290)) | 10 здоровых, 41 канал, 500 Гц, окна 4 с; вычитание, генерация слов, покой (+ моторное воображение) | 10 участников, 41 ЭЭГ-канал, 112 ранов / 14 сессий. Исходные EDF 500 Гц, но **level-0 в NEMAR zarr — 250 Гц**. Кю `mi`/`sub`/`word` длится **8 с**, а не 4 с; есть `BaselineOE/CE` | CC-BY-4.0 | Да, NEMAR zarr | **Включён**: AcquisitionBH/Graz + BaselineOE/CE (56 ранов); OnlineRaw не берём |
| 3 | **Shin et al. 2017** ([NEMAR nm000268](https://nemar.org/dataset/nm000268)) | 29 здоровых, 30 каналов, 200 Гц, 10 с пробы, 3 сессии | 29 участников, 30 ЭЭГ-каналов, 200 Гц, **6 сессий**: 3 арифметические (`ses-1/3/5arithmetic`) и 3 моторного воображения. В арифметических — `subtraction` vs `rest`; в imagery — `left_hand`/`right_hand`. Данные предобработаны (MATLAB) | GPL-3.0 (по метаданным NEMAR; проверить у авторов) | Да, NEMAR zarr | **Включён**: `ses-1arithmetic` + `ses-0imagery` (29+29 записей; arithmetic/rest/motor) |
| 4 | **BNCI 2015-004** ([NEMAR nm000144](https://nemar.org/dataset/nm000144)) | 9 пациентов с инсультом/SCI, 30 каналов, 256 Гц, 7 с; 5 задач | Подтверждено: 9 участников с повреждением ЦНС, 30 ЭЭГ, 256 Гц, 2 сессии, задачи math / letter / rotation / count / baseline; кю 1 с + 7 с воображения | **CC-BY-NC-ND-4.0** | Да, NEMAR zarr | **Не включён**: пациенты + лицензия NoDerivatives запрещает производный объединённый датасет. Можно использовать только как внешнюю проверку в рамках исходных условий |
| 5 | **OpenNeuro ds007262 v1.1.0** ([OpenNeuro](https://openneuro.org/datasets/ds007262/versions/1.1.0)) | 18 здоровых, 19 каналов, **500 Гц**, 6 с эпохи, арифметика 8 уровней + baseline | 18 выпущенных (20 записано), 19 ЭЭГ + ECG + 4 MISC, **фактически 250 Гц**, 690.8 с, 7 диапазонов сложности. 60 с baseline после `started_tutorial_artihmetic`, затем 70 вопросов (7 обучающих + 63 основных) | CC0 | Да, OpenNeuro S3 | **Включён**: 1 128 arithmetic + 270 rest; tutorial исключён, пробы с >35 drop исключены |
| 6 | **EEGMAT** ([PhysioNet 1.0.0](https://physionet.org/content/eegmat/1.0.0/)) | 36 здоровых, 19 каналов, 500 Гц, сегменты 60 с; арифметика vs фон | 36 участников, 19 ЭЭГ + A2-A1 + ECG + EDF Annotations, 500 Гц, 2 файла на участника: `_1` фон, `_2` арифметика. **Фоновые файлы длиннее 60 с** (например, Subject00_1 — 182 с), арифметические ~60 с. Данные прошли ICA и полосовую фильтрацию | ODC-BY-1.0 | Да, PhysioNet | **Включён**: 36 × 2 × 15 окон (ограничение 60 с на файл) |
| 7 | **Modified Flanker and Mental Rotation** (Harvard Dataverse DOI [10.7910/DVN/XHANW7](https://doi.org/10.7910/DVN/XHANW7)) | 20 чел., **59 каналов**, 500 Гц, мысленное вращение + фланкер | По статье Plewan et al., PLOS ONE 2016: 20 здоровых, **63 электрода**, 500 Гц, 2 задачи (фланкер и mental rotation), 8 блоков × 80 проб. Доступ к Dataverse из этой среды: HTTP 403/429, лицензия не проверена | не проверена | **Нет** (403/429) | **Не включён**: нет доступа. Это единственный источник класса `spatial`, кроме SAM 40 |
| 8 | **Emotional Word Association** ([OpenNeuro ds007955](https://openneuro.org/datasets/ds007955)) | 9 чел., 8 каналов; словесные ассоциации/генерация | 9 участников, 8 ЭЭГ-каналов, 250 Гц, ~188 с. Есть расхождение подписей каналов: BIDS `channels.tsv` — Fp1,Fp2,F3,F4,P7,P8,O1,O2; EEGLAB `chanlocs` в `.set` — FP1,FP2,C3,C4,T5,T6,O1,O2. Использованы имена из BIDS | CC0 | Да, OpenNeuro S3 | **Включён как расширение** (только verbal; нет central/temporal, нет rest; шумный) |

### Поправки к исходному ранжированию

- **ds007262**: не 500 Гц, а 250 Гц.
- **PROTEUS**: level-0 в NEMAR zarr — 250 Гц (исходные EDF 500 Гц); длина кю 8 с, а не 4 с.
- **Shin**: арифметических сессий три из шести; `left_hand/right_hand` относятся к сессиям моторного воображения.
- **Flanker/Rotation**: 63 электрода, а не 59 (по Methods PLOS ONE).
- **EEGMAT**: не все сегменты по 60 с; фоновые записи могут быть существенно длиннее.
- **BNCI**: лицензия CC-BY-NC-ND-4.0 — критично для любого объединённого производного датасета.

### Состояние исходных данных (source preprocessing)

Важно: **наборы не были одинаково сырыми**. Наш общий слой обработки (128 Гц, 1–45 Гц, CAR, Welch) применяется поверх того, что уже есть в источнике, и не может отменить исходную фильтрацию/ICA.

| Датасет | Что уже было в источнике | Что добавляет наш пайплайн |
|---|---|---|
| SAM 40 | Нефильтрованные сырые записи (NEMAR: «unfiltered raw .mat … preserving original signal values in microvolts») | 128 Гц, 1–45 Гц, CAR, окна 4 с |
| PROTEUS BCI | Сырые EDF+ (µV, per-file digital scaling); предобработка источником не заявлена | 128 Гц, 1–45 Гц, CAR, окна 4 с (из NEMAR zarr 250 Гц) |
| Shin 2017B | `Data preprocessed: True` (MATLAB; отфильтровано/обработано авторами) | 128 Гц, 1–45 Гц, CAR, окна 4 с |
| ds007262 | Сырой BrainVision из XDF; в README: «no epoch rejection was applied to this raw dataset» | 128 Гц, 1–45 Гц, CAR, окна 4 с |
| EEGMAT | Уже после ICA и полосовой фильтрации (50 Гц notch, высокочастотный/низкочастотный фильтр; данные «artifact-free segments») | 128 Гц, 1–45 Гц, CAR, окна 4 с; гамма-полоса может быть подавлена исходным фильтром |
| ds007955 | Сырые OpenBCI `.set`; фильтрация/ICA источником не заявлены | 128 Гц, 1–45 Гц, CAR, окна 4 с |
| BNCI (не включён) | Предобработан: 0.5–100 Гц, notch 50 Гц, artifact rejection | — |
| Flanker/Rotation (не включён) | По статье: offline FIR 0.5–25 Гц, сегментация 1000 мс, artifact rejection, ICA AMICA | Если добавлять — низкий low-pass 25 Гц ограничит beta/gamma |

---

## 2. Что вошло в объединённый датасет

| Датасет | arithmetic | spatial | verbal | rest | motor | Всего окон | Испытуемых | Записей | Каналов |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SAM40 | 720 | 720 | – | 720 | – | 2 160 | 40 | 360 | 32 |
| PROTEUS | 644 | – | 640 | 840 | 642 | 2 766 | 10 | 56 | 41 |
| Shin2017B | 580 | – | – | 580 | 1 160 | 2 320 | 29 | 58 | 30 |
| ds007262 | 1 128 | – | – | 270 | – | 1 398 | 18 | 18 | 19 |
| EEGMAT | 540 | – | – | 540 | – | 1 080 | 36 | 72 | 19 |
| ds007955 | – | – | 151 | – | – | 151 | 9 | 9 | 8 |
| **Итого** | **3 612** | **720** | **791** | **2 950** | **1 802** | **9 875** | **142** | **573** | — |

Покрытие классов теперь:

- `arithmetic` — 5 наборов;
- `rest` — 5 наборов;
- `motor` — **2 набора** (PROTEUS + Shin2017B; добавлена одна imagery-сессия Shin);
- `verbal` — 2 набора (PROTEUS, ds007955);
- `spatial` — только SAM40.

### Про отказ от `spatial` в основной задаче и выбор `motor`

`spatial` остаётся в полной таблице и в SAM40, но **не используется в основной задаче**:
он есть только в одном наборе, и любой классификатор легко выучит «spatial = SAM40»,
а не свойство задачи. Для основной задачи выбрана пара **arithmetic vs motor**:

- обе метки есть в двух независимых наборах (PROTEUS и Shin2017B);
- моторное воображение — классический пример **ERD/ERS** (event-related
  desynchronization/synchronization) в сенсомоторных областях, то есть задача,
  где синхронизация/десинхронизация ритмов является основным физиологическим
  феноменом; арифметика дополнительно даёт fronto-parietal theta/alpha-паттерны;
- `rest` можно использовать как третий класс (arithmetic / motor / rest), он есть
  в обоих наборах.

Ограничение: в Shin моторные пробы взяты из `ses-0imagery`, а arithmetic/rest —
из `ses-1arithmetic`, поэтому **класс в Shin частично конфаундирован с сессией**.
В PROTEUS `mi`/`sub`/`word` чередуются внутри одних и тех же Acquisition-ранов,
сессионного конфаунда нет.

---

## 3. Техники гармонизации

1. **Единый слой доступа.** Адаптеры под OpenNeuro S3 (BrainVision, EEGLAB `.set`), NEMAR zarr v3 (собственный минимальный reader для `sharding_indexed` + Blosc/zstd), PhysioNet EDF. Для каждого набора сохраняется исходный путь/URL в `unified_manifest.csv`.
2. **Единая временная сетка.** Полифазный ресемплинг до **128 Гц**; окна по **4 с** (512 отсчётов); для каждого окна — zero-phase Butterworth 1–45 Гц; общая средняя референция (CAR) по доступным каналам набора.
3. **Пространственная гармонизация.** Имена каналов приводятся к верхнему регистру, T3/T4/T5/T6 → T7/T8/P7/P8; вычисляются:
   - средние по 5 областям (`frontal`, `central`, `temporal`, `parietal`, `occipital`);
   - признаки 6 общих электродов (F3, F4, Cz, P3, Pz, P4);
   - **межобластная когерентность** (15 пар областей × 5 полос): magnitude-squared coherence — прокси синхронизации областей;
   - отсутствующие область/канал остаются `NaN`.
4. **Признаки (168):**
   - 25 `rel_<band>_<region>` — средняя относительная мощность полосы по областям;
   - 25 `logabs_<band>_<region>` — log10 абсолютной мощности (µV²/Гц), аппаратно-зависимо;
   - 30 `rel_<band>_ch_<channel>` — относительная мощность на 6 общих электродах;
   - 4 асимметрии (alpha/beta, frontal F4−F3 и parietal P4−P3);
   - 5 `global_rel_<band>`, `theta_beta_ratio`, `alpha_theta_ratio`, `spectral_entropy`, `total_log_power`;
   - **75 `coh_<band>_<region_pair>`** — средняя magnitude-squared coherence между каналами пары областей (5 внутриобластных + 10 межобластных пар × 5 полос). Это baseline-прокси синхронизации; когерентность чувствительна к объёмному проведению.
   Полное описание: [`results/feature_dictionary.csv`](results/feature_dictionary.csv).
5. **Гармонизация меток.** `task_family` ∈ {arithmetic, spatial, verbal, rest, motor}; исходная метка сохранена в `task_original`; дополнительные поля (`difficulty_band`, `difficulty`, `outcome`, `response_accuracy`, `new_word`, `eyes`) сохранены там, где применимы.
6. **Единицы.** Абсолютные мощности приведены к µV, но аппаратные коэффициенты усиления различаются: `total_log_power` в ds007262 медианно −0.57, в SAM40 2.25, в Shin 2.31. **Для кросс-датасетных моделей использовать `rel_*` и `coh_*`**, `logabs_*` — для внутридатасетных задач или после нормализации.
7. **Лицензии.** Колонка `license` по строкам. Компиляция объединяет CC0 (ds007262, ds007955), CC-BY-4.0 (SAM40, PROTEUS), ODC-BY-1.0 (EEGMAT) и GPL-3.0 (Shin по метаданным NEMAR). BNCI (CC-BY-NC-ND-4.0) исключён из-за NoDerivatives.

---

## 4. Проверка: работает ли объединённый признаковый датасет

Модель намеренно простая: median-impute → StandardScaler → L2 logistic regression; разбиение **always subject-disjoint** (LOSO / leave-one-dataset-out). Для кросс-датасетных оценок использовались scale-free признаки (`rel_*` по областям + глобальные + `coh_*`), без аппаратно-зависимых `logabs_*`.

### 4.1. Внутри датасета, LOSO, `arithmetic vs rest`

| Датасет | Окон | Macro-F1 | Balanced accuracy | AUC |
|---|---:|---:|---:|---:|
| SAM40 | 1 440 | 0.674 | 0.674 | 0.730 |
| PROTEUS | 1 484 | 0.756 | 0.758 | 0.846 |
| Shin2017B | 1 160 | 0.588 | 0.588 | 0.622 |
| EEGMAT | 1 080 | 0.687 | 0.687 | 0.746 |
| ds007262 | 1 398 | 0.527 | 0.586 | 0.659 |

### 4.2. Основная задача: `arithmetic vs motor` (PROTEUS + Shin2017B)

| Условие | Признаки | N | Macro-F1 | Balanced accuracy | AUC |
|---|---|---:|---:|---:|---:|
| PROTEUS, LOSO | power | 1 286 | 0.555 | 0.558 | 0.611 |
| PROTEUS, LOSO | **connectivity** | 1 286 | **0.600** | **0.601** | **0.625** |
| PROTEUS, LOSO | power + connectivity | 1 286 | 0.591 | 0.592 | 0.612 |
| Shin2017B, LOSO | power | 1 740 | 0.647 | 0.663 | 0.715 |
| Shin2017B, LOSO | **connectivity** | 1 740 | **0.658** | **0.674** | **0.741** |
| Shin2017B, LOSO | power + connectivity | 1 740 | 0.640 | 0.652 | 0.724 |
| LODO → PROTEUS | power | 1 286 | 0.531 | 0.545 | 0.579 |
| LODO → PROTEUS | connectivity | 1 286 | 0.571 | 0.579 | 0.619 |
| LODO → PROTEUS | power + connectivity | 1 286 | 0.566 | 0.567 | 0.589 |
| LODO → Shin2017B | power | 1 740 | 0.499 | 0.515 | 0.517 |
| LODO → Shin2017B | connectivity | 1 740 | 0.282 | 0.514 | 0.605 |
| LODO → Shin2017B | power + connectivity | 1 740 | 0.313 | 0.504 | 0.540 |

Интерпретация: внутри каждого из двух наборов `arithmetic vs motor` различимо
выше случайного; когерентностные признаки дают небольшой прирост к мощности.
Кросс-датасетный перенос слабый (AUC 0.52–0.62), особенно в сторону Shin;
на это влияют и сессионный конфаунд в Shin, и различия монтажей/референсов/задач.
LODO → Shin с `connectivity` имеет низкий macro-F1 (0.282) при balanced accuracy
0.514: модель сильно смещена к одному классу, что видно и по разнице macro-F1 и
balanced accuracy.

### 4.3. Три класса: `arithmetic / motor / rest`

| Условие | N | Macro-F1 | Balanced accuracy |
|---|---:|---:|---:|
| PROTEUS, LOSO | 2 126 | 0.479 | 0.487 |
| Shin2017B, LOSO | 2 320 | 0.445 | 0.457 |
| LODO → PROTEUS | 2 126 | 0.295 | 0.309 |
| LODO → Shin2017B | 2 320 | 0.294 | 0.318 |

Случайный уровень для трёх классов — macro-F1 ≈ 0.333. Кросс-датасетное
трёхклассовое разбиение в текущем виде **не работает**; внутридатасетное —
выше случайного, но слабее бинарного `arithmetic vs rest`.

### 4.4. Как считался ROC AUC и почему SMOTE не является решением

**ROC AUC — это метрика модели на отложенных данных, а не свойство датасета.**
В `analyze_unified.py`:

- `within_dataset_loso`: для каждого испытуемого модель обучается на всех
  остальных испытуемых этого набора; на отложенном испытуемом считается
  `predict_proba`; затем ROC AUC считается по объединённым out-of-fold
  вероятностям (`roc_auc_score(y_true, proba)`).
- `leave_one_dataset_out`: модель обучается на всех остальных наборах,
  проверяется на целиком отложенном наборе; AUC считается на его окнах.
- AUC не считался для многоклассовых задач (там только macro-F1 / balanced
  accuracy) и не считался «на датасете без обучения». Это метрика конкретной
  модели (logistic regression) при конкретном subject-disjoint split.
- Оговорка: AUC пулится по окнам, а окна одного испытуемого коррелированы;
  subject-disjoint split защищает от утечки испытуемого, но не делает окна
  независимыми. Поэтому это sanity check, а не бенчмарк.

**Эксперимент SMOTE** ([`smote_ablation.py`](smote_ablation.py),
[`results/smote_ablation.csv`](results/smote_ablation.csv)): SMOTE и random
oversampling применялись **только к обучающему фолду**, после impute/scale,
на 108 scale-free признаках (power + coherence), задача `arithmetic vs motor`.
Сравнение с `class_weight="balanced"` и без коррекции:

| Условие | Режим | Macro-F1 | Balanced acc | AUC | Brier |
|---|---|---:|---:|---:|---:|
| PROTEUS LOSO | none | 0.588 | 0.624 | 0.666 | 0.272 |
| PROTEUS LOSO | balanced | 0.587 | 0.624 | 0.666 | 0.272 |
| PROTEUS LOSO | SMOTE | 0.584 | 0.621 | 0.668 | 0.271 |
| PROTEUS LOSO | random oversample | 0.586 | 0.623 | 0.667 | 0.271 |
| Shin LOSO | none | 0.638 | 0.663 | 0.774 | 0.209 |
| Shin LOSO | balanced | 0.616 | 0.652 | 0.773 | 0.227 |
| Shin LOSO | SMOTE | 0.621 | 0.656 | 0.776 | 0.229 |
| Shin LOSO | random oversample | 0.619 | 0.655 | 0.775 | 0.231 |
| LODO → PROTEUS | none | 0.562 | 0.563 | 0.585 | 0.316 |
| LODO → PROTEUS | balanced | 0.566 | 0.567 | 0.589 | 0.317 |
| LODO → PROTEUS | SMOTE | 0.558 | 0.558 | 0.580 | 0.326 |
| LODO → Shin | none | 0.314 | 0.505 | 0.540 | 0.562 |
| LODO → Shin | SMOTE | 0.313 | 0.506 | 0.540 | 0.564 |

(В этой таблице метрики — средние по фолдам, поэтому они немного отличаются
от пулированных значений в §4.2.)

Вывод: на наших данных SMOTE **не даёт устойчивого выигрыша**; иногда хуже
(Shin LOSO, LODO → PROTEUS) и не улучшает кросс-датасетный перенос. Это
согласуется с литературой:

- Blagus & Lusa (BMC Bioinformatics 2013): в высокой размерности SMOTE
  уменьшает вариабельность, вносит корреляцию между синтетическими и
  исходными объектами, не устраняет смещение к большинству для большинства
  классификаторов (включая penalized logistic regression); польза в основном
  для kNN с отбором признаков.
- Idrees (PLOS ONE 2026): SMOTE до разбиения на фолды завышает метрики;
  повторные измерения одного человека должны оставаться в одном фолде;
  oversampling искажает вероятности/калибровку. SMOTE нужно применять только
  внутри обучающего фолда.
- Обзор Frontiers in Neuroscience 2026 по аугментации EEG: межсубъектная
  вариабельность и нестационарность — ключевые проблемы; sampling-методы
  целятся в дисбаланс, но добавляют мало разнообразия.
- Работы по synthetic EEG augmentation (2026) показывают, что синтетика
  может незаметно ухудшать subject-disjoint обобщение, если её не
  контролировать.

Почему для этого датасета SMOTE особенно сомнителен:

1. Дисбаланс не случайный, а связан с датасетом/сессией: ds007262 — 270 rest
   против 1 128 arithmetic; в Shin `motor` из `ses-0imagery`, а
   `arithmetic`/`rest` из `ses-1arithmetic`. SMOTE по пулу окон будет
   интерполировать между испытуемыми/сессиями/датасетами и может выучить
   не физиологию, а идентичность сессии/датасета.
2. Признаки субъект-специфичны и многомерны (168). Ближайшие соседи в
   признаковом пространстве часто из того же испытуемого/сессии; синтетика
   усиливает индивидуальный паттерн, а не добавляет новых испытуемых.
3. Окна одного испытуемого коррелированы; SMOTE увеличивает число строк, но
   не число независимых наблюдений. Оценка качества должна оставаться
   subject-disjoint.
4. Для основной задачи `arithmetic vs motor` дисбаланс умеренный
   (1 224 vs 1 802, ~1:1.47), поэтому SMOTE не нужен; cost-sensitive
   `class_weight="balanced"` уже используется и не создаёт синтетики.
5. Альтернативы: class weights / порог решения; балансировка на уровне
   испытуемых/окон (равное число окон на субъекта и класс); domain adaptation
   / subject-specific calibration; физиологически осмысленная аугментация
   (шум, time warping, channel dropout); генеративные модели с обязательной
   проверкой на subject-disjoint split; метрики balanced accuracy, macro-F1,
   PR-AUC и калибровка.

Если SMOTE всё же использовать: только внутри обучающего фолда, никогда на
тесте; лучше — субъект-осознанный (neighbors в пределах субъекта/страты);
обязательно сравнивать с class weighting на subject-disjoint CV и смотреть
на калибровку.

**Что известно про «лучший» oversampling для EEG.** Универсального победителя
нет; результаты зависят от задачи, монтажа и протокола валидации:

- Varotto et al., Frontiers in Neuroinformatics 2021: сравнение 5 oversampling
  (ADASYN, ADOMS, ROS, SPIDER, bSMOTE), 5 undersampling и 6 ансамблей на 10
  классификаторах для SEEG-локализации эпилептогенной зоны (10 пациентов,
  patient-disjoint 9:1). Среди oversampling лучшим был **ADASYN**, но
  undersampling (RUS) оказался устойчивее, а лучшим ансамблем — UNDERBag.
  Это интракраниальная ЭЭГ, не скальповая.
- Rommel et al., J Neural Eng 2022 (arXiv:2206.14483): систематическое
  сравнение 13 аугментаций на 2 задачах/датасетах/моделях. В low-data
  режиме прирост до 45%, но **единой лучшей аугментации нет** — выбор
  зависит от задачи.
- Wang et al., arXiv:2603.12296 (2026): обзор и бенчмарк генерации
  синтетических данных для BCI на 4 парадигмах и 11 датасетах. Для
  кросс-субъектного motor imagery лучшую среднюю точность дал **DWTaug**
  (дискретное вейвлет-преобразование и пересборка коэффициентов): SCNN
  72.41→76.30%, DCNN 73.54→77.21%. Но и здесь нет универсального метода:
  часть преобразований (FSurr, HS) ухудшала результат; для SSVEP/ESD/AAD
  выигрывают другие подходы. Простые преобразования часто не хуже сложных
  генеративных моделей; важно сохранять task-relevant ритмы/фазу/пространственную
  структуру.
- Lin et al., 2020 (arXiv:1906.02772): ASSOM-based oversampling (Kohonen
  Adaptive Subspace SOM) для дисбаланса; применялся к трём BCI-задачам
  (motor imagery, усталость водителя, мигрень). Это пример EEG-специфичного
  oversampling, но не независимый кросс-датасетный бенчмарк.
- Choi et al., npj Digital Medicine 2026 (TGA): не выбор oversampler, а
  контрольный слой для синтетической EEG-аугментации. Ungated синтетика
  вредила subject-disjoint обобщению в 56% парных прогонов (PainMunich,
  5% субъектов), TGA снизил harm rate до 24%; в BCI IV-2a (25% субъектов)
  TGA улучшил AUROC 0.679 vs 0.627 и снизил harm 0.16 vs 0.44. Вывод:
  синтетику нужно **гейтить** (label consistency + confidence teacher,
  fail-closed по validation AUROC), а не просто добавлять.

Практический вывод для нашего датасета: для основной задачи `arithmetic vs
motor` SMOTE не нужен (дисбаланс умеренный), а для кросс-субъектного
обобщения важнее class weights, subject-aware sampling/calibration и
task-preserving аугментация, чем синтетические интерполяции признаков.

### 4.5. Абляции и прочее

- `rel_only` vs `all_features` (band power, без coherence): разница в пределах 1–2 п.п. и нестабильна по знаку.
- ds007262, задача «высокая vs низкая сложность» (медиана difficulty): macro-F1 0.557/AUC 0.566 у `rel_only`, 0.571/0.590 у `all_features`.
- Многоклассовый LOSO: SAM40 (arithmetic/rest/spatial) macro-F1 0.476; PROTEUS (arithmetic/motor/rest/verbal) 0.384; Shin (arithmetic/motor/rest) 0.445.
- Per-dataset z-нормализация без меток: улучшила EEGMAT (0.508→0.643), ухудшила SAM40 (0.545→0.458); в датасет не включена.

Главный вывод: **датасет пригоден для внутридатасетных задач и для проверки методов
гармонизации, но кросс-датасетный перенос на текущих признаках и простой модели
пока слабый.** Это честный результат, а не аргумент против пайплайна.

---

## 5. Ограничения и что делать дальше

1. **Нет Flanker/Rotation** (Harvard Dataverse недоступен; 403/429) — класс `spatial` представлен только SAM40. Из основной задачи `spatial` исключён.
2. **BNCI не включён** из-за пациентов и лицензии ND. Если пациенты допустимы, его можно использовать только как отдельную внешнюю проверку.
3. **Shin: класс motor конфаундирован с сессией** (`ses-0imagery` vs `ses-1arithmetic`). В PROTEUS `mi`/`sub`/`word` идут в одних и тех же ранах. Для строгого вывода нужна отдельная проверка внутрисессионного контраста (только PROTEUS) или пересборка с балансировкой по сессиям.
4. **Когерентность — не доказательство связи**: magnitude-squared coherence чувствительна к объёмному проведению. Для направленной/устойчивой синхронизации нужны wPLI/PLI, imaginary coherence, Granger/transfer entropy.
5. **Разные референсы и монтажи** (linked ears, mastoid, average, Emotiv, OpenBCI). CAR и областные средние уменьшают проблему, но не устраняют её. Интерполяция в общий 19-канальный монтаж — следующий шаг.
6. **Нет ICA/ASR/autoreject** и интерполяции плохих каналов; есть только полосовая фильтрация 1–45 Гц и CAR.
7. **ds007955** — шумный, 8 каналов, нет central/temporal; подписи каналов в `.set` и BIDS расходятся. Оставлен как отдельное verbal-расширение (core-срез `views/unified_core.csv` исключает его; срез генерируется `analyze_unified.py` локально).
8. **ds007262** — амплитуды после фильтрации значительно ниже остальных (аппаратный масштаб), `logabs_*` несопоставимы; используйте `rel_*`/`coh_*`.
9. **EEGMAT** — данные уже после ICA и фильтрации; фоновые записи разной длины (ограничены 60 с).
10. **PROTEUS** — в zarr 250 Гц, исходные EDF 500 Гц; для полосы до 45 Гц достаточно, для гамма-анализа лучше исходный EDF.
11. **Shin2017B** — лицензия GPL-3.0 по метаданным NEMAR; требуется подтверждение у авторов.
12. **Модели** — один логистический классификатор; нет nested CV, permutation-тестов и проверки на уровне испытуемых. Результаты — sanity check, не бенчмарк.

---

## 6. Воспроизведение

```bash
pip install -r unified_eeg/requirements.txt
python unified_eeg/build_unified.py --datasets SAM40,PROTEUS,Shin2017B,ds007262,EEGMAT,ds007955
python unified_eeg/analyze_unified.py
```

Если сборка запускается по частям (удобно при обрывах загрузки):

```bash
python unified_eeg/build_unified.py --datasets SAM40 --out unified_eeg/results/parts/SAM40
# ... для PROTEUS, Shin2017B, ds007262, EEGMAT, ds007955
python unified_eeg/merge_parts.py
python unified_eeg/analyze_unified.py
```

В этой среде запуск шёл с `PYTHONPATH=<repo>/.deps` (пакеты распакованы в `.deps`, см. `_tools/wheel_install.py`).

Ключевые файлы:

- [`results/unified_dataset.csv`](results/unified_dataset.csv) — 9 875 строк × 191 столбец (23 метаданных + 168 признаков);
- [`results/unified_dataset.parquet`](results/unified_dataset.parquet);
- [`results/unified_manifest.csv`](results/unified_manifest.csv) — 573 исходные записи;
- [`results/dataset_summary.csv`](results/dataset_summary.csv) — counts by dataset × task_family;
- [`results/feature_dictionary.csv`](results/feature_dictionary.csv) — описание 168 признаков;
- [`results/classifier_results.csv`](results/classifier_results.csv) — все оценки;
- [`results/UNIFIED_DATASET_CARD.md`](results/UNIFIED_DATASET_CARD.md) — карточка датасета;
- срезы (генерируются `analyze_unified.py` локально, в git не входят): `results/views/arithmetic_vs_motor.csv` (3 026 окон), `arithmetic_motor_rest.csv` (4 446), `motor_vs_rest.csv` (3 222), `arithmetic_vs_rest.csv` (6 562), `four_class.csv` (8 073), `unified_core.csv` (9 724).

---

## 7. Источники

- SAM 40: [NEMAR nm001217](https://nemar.org/dataset/nm001217)
- PROTEUS BCI: [NEMAR nm000290](https://nemar.org/dataset/nm000290)
- Shin et al. 2017 (Experiment B): [NEMAR nm000268](https://nemar.org/dataset/nm000268)
- BNCI 2015-004: [NEMAR nm000144](https://nemar.org/dataset/nm000144)
- ds007262 v1.1.0: [OpenNeuro](https://openneuro.org/datasets/ds007262/versions/1.1.0)
- EEGMAT: [PhysioNet](https://physionet.org/content/eegmat/1.0.0/)
- Modified Flanker and Mental Rotation: [Plewan et al., PLOS ONE 2016](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0152864), [Harvard Dataverse DOI 10.7910/DVN/XHANW7](https://doi.org/10.7910/DVN/XHANW7)
- Emotional Word Association: [OpenNeuro ds007955](https://openneuro.org/datasets/ds007955)
- SMOTE и дисбаланс: [Idrees 2026, PLOS ONE](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0353226); [Blagus & Lusa 2013, BMC Bioinformatics](https://bmcbioinformatics.biomedcentral.com/articles/10.1186/1471-2105-14-106); [van den Goorbergh et al. 2022, JAMIA](https://pubmed.ncbi.nlm.nih.gov/35686364/)
- Аугментация EEG: [Zhu et al. 2026, Frontiers in Neuroscience](https://www.frontiersin.org/journals/neuroscience/articles/10.3389/fnins.2026.1789468/full); [Rommel et al. 2022, J Neural Eng](https://arxiv.org/abs/2206.14483); [Wang et al. 2026, Synthetic Data Generation for BCIs](https://arxiv.org/abs/2603.12296); [Lashgari et al. 2020, J Neurosci Methods](https://pubmed.ncbi.nlm.nih.gov/32745492/)
- EEG oversampling: [Varotto et al. 2021, Frontiers in Neuroinformatics](https://pmc.ncbi.nlm.nih.gov/articles/PMC8641296/); [Lin et al. 2020, ASSOM oversampling](https://arxiv.org/abs/1906.02772)
- Subject-disjoint и синтетика: [Choi et al. 2026, npj Digital Medicine](https://pmc.ncbi.nlm.nih.gov/articles/PMC13482338/)
