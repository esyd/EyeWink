# EyeWink — контекст для переходу в новий чат

**Версія:** v0.1
**Дата:** 2026-07-23
**Призначення:** завантажити або вставити цей файл у новий чат проєкту, щоб продовжити роботу без повторного відновлення контексту.

---

## 1. Загальна мета проєкту

EyeWink — дослідницький pipeline для аналізу зв’язків між:

1. окуломоторними показниками:
   - горизонтальна орієнтація очей;
   - вертикальна орієнтація очей;
   - моргання;

2. характеристиками змісту мовлення:
   - часовою орієнтацією;
   - модальністю висловлювання;
   - темпом мовлення та тривалістю сегмента.

Поточний етап — завершення технічного freeze, оновлення preregistration в OSF і підготовка до confirmatory обробки вибірки.

---

## 2. Дані та вибірка

### Джерело

Стандартизований німецькомовний talking-head корпус із Zenodo.

### Спікери

У confirmatory вибірці:

- 6 спікерів;
- 28 baseline recordings.

### Технічний пілот

```text
Subject_1_Take04
```

Цей запис використаний лише як технічний пілот:

```text
data\pilot_videos\pilot_008\
```

Він повністю виключений із confirmatory аналізу.

### Frozen confirmatory sample

Канонічний manifest:

```text
preregistration\freeze_v0_1\confirmatory_sample_manifest_v0_1.csv
```

Детермінований критерій включення:

```text
condition == baseline
AND matching_status == matched
AND recording_id != Subject_1_Take04
```

Розподіл 28 записів:

```text
Subject 1: 1
Subject 2: 4
Subject 3: 8
Subject 4: 3
Subject 5: 7
Subject 6: 5
```

Тривалість запису не є критерієм виключення. Аналізується повна доступна тривалість.

---

## 3. Confirmatory outcomes і тести

### Outcomes

1. `gaze_x`
2. `gaze_y`
3. `blink_count`

### Змістові контрасти

Temporal:

```text
past vs present_general
future_normative vs present_general
```

Modality:

```text
assumptions_recommendations vs real_events
```

### Фіксована сім’я тестів

3 контрасти × 3 outcomes = **9 confirmatory tests**.

### Support rule

Після outcome-specific QC:

- кожна порівнювана категорія повинна мати щонайменше 10 eligible segments;
- це має виконуватися щонайменше у 4 із 6 спікерів;
- кожна категорія має бути представлена щонайменше у 6 recordings;
- якщо support rule не виконано, тест отримує `p = 1` у фіксованій сім’ї.

### Multiple testing

```text
Global Holm correction across all 9 tests
```

### Permutation seed

Frozen planned seed:

```text
20260722
```

Перед OSF submission треба лише підтвердити його в остаточному тексті та config.

---

## 4. Confirmatory statistical models

### Gaze

Для кожної компоненти окремо:

```text
gaze_component
~ content_contrast
+ speech_rate_z
+ log_segment_duration_z
+ recording fixed effects
```

### Blink

```text
blink_count
~ content_contrast
+ speech_rate_z
+ recording fixed effects
+ offset(log(blink_observation_duration_sec_all))
```

Основна count-модель:

```text
Poisson
```

Якщо Pearson dispersion:

```text
> 1.5
```

тоді використовується negative binomial із frozen moment-based alpha.

### Permutation inference

- two-sided circular shifts;
- зсуви виконуються всередині recordings;
- 9999 valid permutations на тест;
- fixed seed.

### LOSO robustness

Для Holm-significant тестів:

- той самий знак коефіцієнта в усіх 6 leave-one-speaker-out fits;
- кожен абсолютний LOSO коефіцієнт має бути не менше 50% абсолютного full-sample коефіцієнта.

---

## 5. Frozen ocular pipeline

### Активні основні скрипти

```text
src/ocular/analyze_gaze_blinks_cli_v0_5.py
src/ocular/refine_blink_events_v0_6.py
src/ocular/align_segments_with_frame_metrics_v0_4.py
src/ocular/prepare_segment_level_features_v0_2.py
pilot_technical_diagnostics_v0_1.py
recombine_primary_two_eye_gaze_v0_1.py
```

У проєкті деякі з них існують і в корені, і в `src\`.

До завершення OSF freeze кореневі версії вважаються активними, оскільки останні команди запускалися з кореня.

Не переносити їх автоматично лише заради структури папок до завершення preregistration.

---

## 6. Frozen primary gaze rules

### Frame-level processing

- обробляється кожен frame;
- обчислюються normalized iris coordinates окремо для кожного ока;
- per-eye QC застосовується до об’єднання;
- primary frame valid лише коли обидва ока valid.

### Per-eye QC

```text
EAR >= 0.15
eye width >= 2 px
vertical aperture >= 1 px
normalized x and y in [0, 1]
```

### Two-eye combination

Коли обидва ока valid:

```text
combined gaze = arithmetic mean of the two eyes
```

Для двох значень це еквівалентно медіані.

### Segment aggregation

- segment value = median valid frame-level two-eye coordinates;
- використовується повний target segment;
- centering = віднімання recording-level median усіх valid combined frame values.

### Gaze segment inclusion

```text
nominal segment duration >= 1.0 s
valid two-eye gaze duration >= 1.0 s
valid two-eye gaze coverage >= 70%
finite segment medians
```

### Sensitivity only

- one-eye-or-two-eye gaze;
- speech-only interval;
- head-pose sensitivity.

Head pose не є primary exclusion criterion.

---

## 7. Frozen primary blink rules

### Parent candidate

```text
mean bilateral EAR < 0.20
for >= 2 consecutive full-rate frames
```

### Refinement parameters

```text
long parent minimum duration: 0.4 s
context before/after: 0.6 s
search pad: 0.12 s
close ratio: 0.78
reopen ratio: 0.88
minimum blink: 0.06 s
maximum single blink: 0.50 s
cluster gap: 0.25 s
minimum valid frames: 5
minimum baseline EAR: 0.08
maximum frame gap multiplier: 1.75
dedup tolerance: 0.04 s
dedup overlap fraction: 0.80
```

### Primary event types

```text
single_blink
blink_cluster_member
```

### Uncertain event types

```text
single_blink_candidate
blink_containing_episode
```

Uncertain event presence не виключає segment.

### Assignment

Події призначаються за start time до half-open intervals:

```text
[start, end)
```

### Blink segment inclusion

```text
nominal duration >= 1.0 s
blink valid observation duration >= 1.0 s
```

### Exposure

Primary exposure:

```text
blink_observation_duration_sec_all
```

Gaze і blink мають окремі outcome-specific QC datasets.

---

## 8. Результати технічного пілота

### Frame-level

```text
Total frames: 9771
face_ok: 100%
EAR valid: 100%
blink observation valid: 100%
head pose valid: 100%
```

Two-eye validity:

```text
both eyes valid: 7977 frames = 81.640%
exactly one eye valid: 175 frames = 1.791%
zero valid eyes: 1619 frames = 16.569%
```

### Segment retention

```text
Segments total: 58
Gaze eligible: 55/58 = 94.8%
Blink eligible: 57/58 = 98.3%
Joint exploratory eligible: 55/58 = 94.8%
```

### Blinks

- primary events assigned to segments: 296;
- primary events before segment assignment: 325;
- 29 events були поза сегментами або в міжсегментних проміжках;
- 30 uncertain long episodes виключено з primary count.

Manual blink QC sample:

```text
40 parent candidates
37 true blinks
1 unclear
1 tracking artifact
1 prolonged closure
weighted true-blink-containing estimate ≈ 96.7%
```

### Freeze decision

Технічні ocular definitions і QC thresholds вже заморожені.

**Не змінювати thresholds на основі pilot_008.**

---

## 9. Timeline-alignment rule

Recording вважається technically alignable, якщо:

1. усі parsed annotation onset/offset finite;
2. annotation onset не раніше `-0.05 s`;
3. maximum annotation offset не перевищує decoded video duration більш ніж на `0.50 s`;
4. derived segment intervals ordered і мають positive duration.

Decoded video може продовжуватися після останньої annotation event.

Absolute equality між video duration і final annotation offset не потрібна.

Технічне виключення не повинно використовувати content labels або ocular outcomes.

---

## 10. Content coding

Основні відомі файли:

```text
config\coding_rules_de_v0_1.yaml
config\coding_rules_de_v0_2.yaml
config\coding_rules_de_v0_3.yaml

config\coding_rules_v0_2.yaml
config\coding_rules_v0_3.yaml
config\coding_rules_v0_4.yaml

src\transcript\transcript_classifier_v0_3.py
src\transcript\stats_linguistic_features_v0_3.py
```

Категорії temporal orientation:

```text
past
present_general
future_normative
mixed_unclear
```

Категорії modality:

```text
real_events
assumptions_recommendations
```

Перед OSF submission потрібно остаточно зафіксувати:

- exact classifier filename/version;
- exact German coding-rule filename/version;
- SHA-256 цих файлів;
- manual-review procedure.

Не запускати confirmatory content–ocular association analyses до timestamp OSF.

---

## 11. Поточна структура preregistration

Канонічна frozen папка:

```text
preregistration\freeze_v0_1\
```

У ній:

```text
confirmatory_sample_manifest_v0_1.csv
confirmatory_sample_selection_v0_1.md
ocular_pipeline_config_frozen_v0_1.json
osf_secondary_data_preregistration_v0_4.md
preregistration_freeze_manifest_v0_2.csv
README_preregistration_freeze_scripts_v0_1.md
sample_exclusions_v0_1.csv
technical_freeze_decision_v0_2.md
```

Final package:

```text
preregistration\package_final\
preregistration\eyewink_preregistration_package_final.zip
```

Стара папка:

```text
preregistration_freeze\
```

створена старим `finalize...v0_1.ps1` і може бути видалена після перевірки нового package.

---

## 12. Стан файлів проєкту

Остання inventory без `.venv`, `.git` і `archive`:

```text
Total files: 966
Root files: 37
Total folders: 199
Total size: 19.98 GB
```

Основне:

```text
data\: 794 files, 19.96 GB
root: 37 files
preregistration\: 32 files
doc\: 26 files
preregistration_freeze\: 23 files
src\: 20 files
docs\: 8 files
tools\: 8 files
```

Відеофайли займають майже весь простір.

Копії відео користувач вирішив залишити.

Не видаляти:

```text
data\pilot_videos\pilot_008\video.mp4
data\zenodo\Video\Subject_1_Take04.mp4
```

навіть якщо hashes однакові.

---

## 13. Готові maintenance-скрипти

### File inventory

```text
tools\maintenance\build_project_file_tree_v0_2.ps1
```

Запуск:

```powershell
.\tools\maintenance\build_project_file_tree_v0_2.ps1
```

Створює:

```text
project_inventory\project_file_tree_ascii.txt
project_inventory\project_file_inventory.csv
project_inventory\project_file_summary.txt
```

### Archive old versions

```text
tools\maintenance\archive_obsolete_files_v0_2.ps1
```

Dry-run:

```powershell
.\tools\maintenance\archive_obsolete_files_v0_2.ps1
```

Execute:

```powershell
.\tools\maintenance\archive_obsolete_files_v0_2.ps1 -Scope All -Execute
```

### Final preregistration package

```text
tools\maintenance\finalize_preregistration_package_v0_2.ps1
```

Запуск:

```powershell
.\tools\maintenance\finalize_preregistration_package_v0_2.ps1
```

### GitHub push

```text
tools\maintenance\push_preregistration_freeze_to_github_v0_2.ps1
```

Запуск:

```powershell
.\tools\maintenance\push_preregistration_freeze_to_github_v0_2.ps1
```

Draft PR:

```powershell
.\tools\maintenance\push_preregistration_freeze_to_github_v0_2.ps1 -OpenDraftPR
```

### Remove redundant files

```text
tools\maintenance\remove_redundant_project_files_v0_1.ps1
```

За замовчуванням лише dry-run:

```powershell
.\tools\maintenance\remove_redundant_project_files_v0_1.ps1
```

Безпечні дублікати до Windows Recycle Bin:

```powershell
.\tools\maintenance\remove_redundant_project_files_v0_1.ps1 `
    -Scope SafeDuplicates `
    -Execute
```

Старі reports:

```powershell
.\tools\maintenance\remove_redundant_project_files_v0_1.ps1 `
    -Scope Reports `
    -Execute
```

Старий preregistration package:

```powershell
.\tools\maintenance\remove_redundant_project_files_v0_1.ps1 `
    -Scope LegacyFreeze `
    -Execute
```

Тестові root CSV:

```powershell
.\tools\maintenance\remove_redundant_project_files_v0_1.ps1 `
    -Scope TestArtifacts `
    -Execute
```

Скрипт не чіпає відео.

---

## 14. PowerShell особливості

Завантажені `.ps1` можуть бути заблоковані.

Розблокування:

```powershell
Get-ChildItem ".\tools\*.ps1" -Recurse | Unblock-File
```

Або для одного файла:

```powershell
Unblock-File ".\tools\maintenance\SCRIPT_NAME.ps1"
```

Якщо execution policy все одно блокує:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

Це діє лише в поточному PowerShell-вікні.

Команди локальних скриптів запускати з `.\`:

```powershell
.\tools\maintenance\script.ps1
```

---

## 15. GitHub safety

До GitHub не пушити:

```text
data\
*.mp4
.venv\
archive\
project_inventory\
cleanup_reports\
```

Поточний push-скрипт використовує explicit allowlist і не додає відео.

Перед push перевірити:

```powershell
git status
git diff --cached --name-status
```

Переконатися, що `.gitignore` виключає:

```gitignore
.venv/
venv/
env/
__pycache__/
*.pyc

data/
archive/
project_inventory/
cleanup_reports/

*.mp4
*.avi
*.mov
*.mkv

preregistration/package_final/
preregistration/*.zip
```

Питання про те, чи зберігати raw Zenodo metadata або невеликі manifests у Git, вирішувати окремо.

---

## 16. Що ще треба зробити до OSF submission

1. Перевірити `osf_secondary_data_preregistration_v0_4.md`.
2. Остаточно зафіксувати:
   - German coding rules version;
   - transcript classifier version;
   - manual-review workflow;
   - permutation seed `20260722`.
3. Зняти environment snapshot із активної `.venv`.
4. Обчислити project-local SHA-256 після остаточного очищення.
5. Перегенерувати final preregistration package.
6. Перевірити final ZIP.
7. Запушити frozen code/config у GitHub.
8. Timestamp OSF.
9. Лише після OSF timestamp:
   - запускати content coding confirmatory sample;
   - запускати ocular processing 28 recordings;
   - виконувати confirmatory association tests.

---

## 17. Найближча рекомендована послідовність

```text
1. Запустити cleanup dry-run.
2. Видалити SafeDuplicates до Windows Recycle Bin.
3. Видалити Reports.
4. Перебудувати project inventory.
5. Перевірити .gitignore.
6. Зафіксувати content-coding versions.
7. Оновити preregistration v0.4 до final.
8. Запустити finalize_preregistration_package_v0_2.ps1.
9. Перевірити hashes і ZIP.
10. GitHub push.
11. OSF submission/timestamp.
```

---

## 18. Методологічні заборони на поточному етапі

До OSF timestamp не можна:

- дивитися confirmatory content–ocular associations;
- змінювати gaze/blink thresholds за результатами pilot_008;
- виключати записи через незручні результати;
- змінювати fixed family із 9 тестів;
- змінювати support rule після перегляду confirmatory distributions;
- вибирати permutation seed на основі результатів;
- підміняти primary two-eye gaze sensitivity-варіантом.

Можна:

- перевіряти filenames, manifests, checksums;
- перевіряти software execution;
- перевіряти відсутність missing files;
- перевіряти timeline alignment технічними правилами;
- виправляти coding/runtime bugs, якщо це не залежить від confirmatory outcomes;
- архівувати та видаляти точні дублікати файлів.

---

## 19. Робочий стиль для нового чату

Потрібно:

- відповідати українською;
- давати точні PowerShell/Python команди;
- чітко розрізняти:
  - technical pilot;
  - exploratory checks;
  - confirmatory analysis;
- не пропонувати змінити статистичний план без прямого запиту;
- не повторювати вже frozen рішення;
- при створенні скриптів:
  - dry-run за замовчуванням;
  - explicit allowlist;
  - manifest/log;
  - hash verification;
  - не видаляти дані без перевірки;
- при невдалому запуску аналізувати конкретний traceback і випускати нову версію файла, а не давати лише загальні поради.

---

## 20. Стартова інструкція для нового чату

Після завантаження цього файла в новий чат написати:

```text
Продовжуємо EyeWink за завантаженим handoff-файлом.
Поточний етап: завершення OSF preregistration freeze.
Не змінюй уже frozen ocular і statistical decisions.
Спочатку перевір поточний статус очищення файлів, preregistration v0.4,
content-coding versions, environment snapshot і GitHub package.
```
