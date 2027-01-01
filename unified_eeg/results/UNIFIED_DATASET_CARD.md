# Unified EEG Task Dataset — карточка датасета (v0.2)

## Идентификация

- **Название:** MedCybernetics Unified EEG Task Dataset (harmonised feature table)
- **Версия:** 0.2 (2027-01-01)
- **Формат:** CSV/Parquet, одна строка = одно 4-секундное окно ЭЭГ
- **Размер:** 9 875 строк × 191 столбец; 168 признаков; 142 испытуемых; 573 исходные записи
- **Лицензия:** компиляция с по-строчными лицензиями источников (см. столбец `license`)
- **Код сборки:** `unified_eeg/build_unified.py`, `ueeg/`

## Состав

| Источник | Задач | Окон | Испытуемых | Записей | Лицензия |
|---|---:|---:|---:|---:|---|
| SAM 40 | arithmetic, spatial, rest | 2 160 | 40 | 360 | CC-BY-4.0 |
| PROTEUS BCI | arithmetic, verbal, rest, motor | 2 766 | 10 | 56 | CC-BY-4.0 |
| Shin 2017B | arithmetic, rest, motor | 2 320 | 29 | 58 | GPL-3.0 (по NEMAR; проверить) |
| OpenNeuro ds007262 | arithmetic, rest | 1 398 | 18 | 18 | CC0-1.0 |
| EEGMAT | arithmetic, rest | 1 080 | 36 | 72 | ODC-BY-1.0 |
| OpenNeuro ds007955 | verbal | 151 | 9 | 9 | CC0-1.0 |
| **Итого** | | **9 875** | **142** | **573** | |

## Основная задача

**`arithmetic vs motor`** на двух наборах, где присутствуют оба класса:
PROTEUS (10 испытуемых) и Shin2017B (29 испытуемых). `motor` — моторное
воображение (PROTEUS `mi`, Shin `left_hand`/`right_hand`), то есть задача с
ожидаемыми ERD/ERS и изменением синхронизации сенсомоторных ритмов.

Дополнительно:

- `arithmetic vs rest` — 5 наборов (SAM40, PROTEUS, Shin, ds007262, EEGMAT);
- `arithmetic / motor / rest` — 3 класса, PROTEUS + Shin2017B;
- `spatial` есть только в SAM40 и **не используется** в основной задаче;
- `verbal` — PROTEUS + ds007955 (ds007955 — шумное расширение).

## Схема строки

**Метаданные (23):** `window_id`, `recording_id`, `dataset`, `subject`, `subject_id`, `session`, `run`, `task_original`, `task_family`, `window_start_s`, `window_end_s`, `window_sec`, `fs_original`, `n_channels_source`, `n_channels_used`, `license`, а также ситуативные `difficulty_band`, `difficulty`, `outcome`, `response_accuracy`, `dropped_samples_calc`, `new_word`, `eyes`.

**Признаки (168):**

- 25 `rel_<band>_<region>` — средняя относительная мощность полосы по областям (5 полос × 5 областей);
- 25 `logabs_<band>_<region>` — средний log10 абсолютной мощности (µV²/Гц), **аппаратно-зависимо**;
- 30 `rel_<band>_ch_<channel>` — относительная мощность на 6 общих электродах (F3, F4, Cz, P3, Pz, P4);
- 4 `asym_<band>_<frontal|parietal>` — логарифмическая асимметрия (справа минус слева) для alpha/beta;
- 5 `global_rel_<band>`, `theta_beta_ratio`, `alpha_theta_ratio`, `spectral_entropy`, `total_log_power`;
- **75 `coh_<band>_<region_pair>`** — средняя magnitude-squared coherence между каналами пары областей (5 внутриобластных + 10 межобластных пар × 5 полос); прокси синхронизации областей.

Полное описание: `feature_dictionary.csv`.

## Препроцессинг

- Ресемплинг до 128 Гц (polyphase FIR).
- Окна 4 с; для каждого окна Butterworth 1–45 Гц zero-phase.
- Общая средняя референция по каналам, доступным в конкретном наборе.
- Welch PSD, nperseg=256, Hann, 50% overlap; полосы: delta 1–4, theta 4–8, alpha 8–13, beta 13–30, gamma 30–45 Гц.
- Когерентность: STFT (nperseg=256, overlap 50%), усреднение cross-spectrum по бинам полосы и сегментам.
- Имена каналов нормализованы; T3/T4/T5/T6 → T7/T8/P7/P8.
- Нет ICA/ASR/autoreject и интерполяции плохих каналов.

Важно: **исходные наборы не были одинаково сырыми**. SAM 40, PROTEUS, ds007262, ds007955 — сырые/нефильтрованные; Shin — предобработан авторами; EEGMAT — после ICA и фильтра. Наш общий слой применяется поверх этого.

## Разметка

| `task_family` | Как получено |
|---|---|
| `arithmetic` | SAM40 arithmetic; PROTEUS `sub` (8 с); Shin `subtraction` (10 с); ds007262 main arithmetic (последние 4 с 6-секундного окна перед кю); EEGMAT `_2` |
| `spatial` | SAM40 `mirror` (распознавание зеркальных изображений) |
| `verbal` | PROTEUS `word`; ds007955 word_selection/word_generation |
| `rest` | SAM40 `relax`; PROTEUS BaselineOE/CE; Shin `rest`; ds007262 60 с baseline после `started_tutorial_artihmetic`; EEGMAT `_1` |
| `motor` | PROTEUS `mi`; Shin `left_hand`/`right_hand` (одна imagery-сессия `ses-0imagery`) |

Исходная метка сохраняется в `task_original`; для ds007262 — диапазон сложности и середина диапазона.

## Назначение

- Проверка и сравнение методов гармонизации ЭЭГ-наборов.
- Внутри- и кросс-датасетное декодирование `arithmetic vs motor` (и `arithmetic vs rest`) с subject-disjoint split.
- Быстрые baseline-модели и ablation-исследования, в том числе с когерентностными признаками.
- Демонстрация пайплайна: от разных источников (OpenNeuro/NEMAR/PhysioNet) к одной таблице.

## Что датасет НЕ делает

- Не содержит сырых сигналов и не позволяет восстановить исходную ЭЭГ.
- Не предназначен для клинической диагностики.
- Не является сбалансированным многоклассовым бенчмарком: `spatial` — только SAM40, `verbal` — PROTEUS и ds007955.
- Не устраняет полностью различия референсов, монтажей, аппаратных усилений и исходной предобработки.
- Когерентность не доказывает направленную связь: нужны wPLI/PLI, imaginary coherence, Granger/transfer entropy.

## Ограничения

- `logabs_*` и `total_log_power` несопоставимы между наборами (особенно ds007262); для кросс-датасетных моделей используйте `rel_*` и `coh_*`.
- ds007955: 8 каналов, нет central/temporal, шумный, расхождение подписей каналов `.set` vs BIDS; оставлен как расширение.
- EEGMAT предобработан (ICA, фильтр); фоновые записи разной длины (ограничены 60 с).
- PROTEUS zarr — 250 Гц (исходные EDF 500 Гц).
- Shin2017B — GPL-3.0 по метаданным NEMAR; требует подтверждения.
- Shin: `motor` из `ses-0imagery`, `arithmetic`/`rest` из `ses-1arithmetic` — класс частично конфаундирован с сессией. В PROTEUS `mi`/`sub`/`word` чередуются внутри ранов.
- Flanker/Rotation и BNCI не включены (доступ / лицензия / пациенты).

## Валидация (коротко)

- Внутридатасетный LOSO `arithmetic vs rest`: macro-F1 0.527–0.756, AUC 0.622–0.846.
- `arithmetic vs motor`, LOSO:
  - PROTEUS: power 0.555 / connectivity 0.600 / combined 0.591 (AUC 0.625 у connectivity);
  - Shin: power 0.647 / connectivity 0.658 / combined 0.640 (AUC 0.741 у connectivity).
- `arithmetic vs motor`, leave-one-dataset-out: balanced accuracy 0.50–0.58, AUC 0.52–0.62.
- `arithmetic / motor / rest`, LOSO: PROTEUS 0.479, Shin 0.445 macro-F1; LODO ≈ 0.295 (уровень случая 0.333).
- 9 875 строк, 0 дубликатов `window_id`, 0 пропусков в `rel_*`/`coh_*` у пяти основных наборов (у ds007955 пропуски в отсутствующих областях).

## Лицензии и цитирование

- SAM 40 — CC-BY-4.0; PROTEUS — CC-BY-4.0; ds007262 — CC0-1.0; ds007955 — CC0-1.0; EEGMAT — ODC-BY-1.0; Shin2017B — GPL-3.0 (NEMAR).
- При использовании цитируйте первоисточники (см. `DATASET_ANALYSIS.md`, раздел «Источники»).
- Для публикации объединённой таблицы проверьте совместимость лицензий, особенно GPL-3.0 у Shin2017B.
