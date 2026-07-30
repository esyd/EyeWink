# Batch Pipeline Plan v0.1

Project: *Oculomotor and facial patterns in video monologues: associations with content characteristics and speech rate*

Purpose: prepare a reproducible batch workflow for processing 2–3 additional pilot videos outside the confirmatory sample.

---

## 1. Purpose of the batch pilot

The goal of the batch pilot is not confirmatory hypothesis testing.

The goal is to check whether the current v0.3 pipeline generalizes beyond one calibration video.

The batch pilot should answer:

```text
1. Does the pipeline run correctly on several videos?
2. Are transcript-aligned metrics generated consistently?
3. Are rule-based linguistic features extracted consistently?
4. Is the needs_review rate similar across videos?
5. Are marker distributions video-specific or relatively stable?
6. Do additional pilot videos suggest that coding_rules_v0_3.yaml is needed?
```

---

## 2. Pilot videos

Use 2–3 additional pilot videos.

Important rule:

```text
These videos must not be included in the confirmatory sample.
```

Recommended labels:

```text
pilot_001
pilot_002
pilot_003
```

The current Bryan Cranston / Big Think video can remain:

```text
pilot_bryan_cranston
```

or be renamed as:

```text
pilot_000
```

For clarity, recommended convention:

```text
pilot_000 = Bryan Cranston / Big Think calibration video
pilot_001 = additional pilot video 1
pilot_002 = additional pilot video 2
pilot_003 = additional pilot video 3
```

---

## 3. Recommended folder structure

Recommended structure:

```text
data/
|-- pilot_videos/
|   |-- pilot_000/
|   |   |-- video.mp4
|   |   |-- transcript.txt
|   |   |-- transcript_aligned_metrics.csv
|   |
|   |-- pilot_001/
|   |   |-- video.mp4
|   |   |-- transcript.txt
|   |   |-- transcript_aligned_metrics.csv
|   |
|   |-- pilot_002/
|   |   |-- video.mp4
|   |   |-- transcript.txt
|   |   |-- transcript_aligned_metrics.csv
|   |
|   `-- pilot_003/
|       |-- video.mp4
|       |-- transcript.txt
|       |-- transcript_aligned_metrics.csv
```

Alternative simpler structure for the current stage:

```text
pilot_data/
|-- pilot_000_transcript_aligned_metrics.csv
|-- pilot_001_transcript_aligned_metrics.csv
|-- pilot_002_transcript_aligned_metrics.csv
|-- pilot_003_transcript_aligned_metrics.csv
```

Recommended choice:

```text
data/pilot_videos/pilot_XXX/
```

Reason:

This structure will scale better when each video has a transcript, raw video, aligned metrics, and outputs.

---

## 4. Input files per video

Each pilot folder should contain:

```text
video.mp4
transcript.txt
transcript_aligned_metrics.csv
```

Minimum required file for the current v0.3 linguistic/statistical pipeline:

```text
transcript_aligned_metrics.csv
```

Required columns:

```text
t_start
t_end
text
frames
gaze_nx_mean
gaze_ny_mean
gaze_x_left_pct
gaze_x_center_pct
gaze_x_right_pct
gaze_y_up_pct
gaze_y_center_pct
gaze_y_down_pct
blink_count
```

Optional but useful later:

```text
speech_rate
words_per_sec
face_ok_pct
tracking_ok_pct
video_id
```

---

## 5. Output files per video

For each pilot video, create an output folder:

```text
data/pilot_videos/pilot_001/outputs/
```

Expected outputs:

```text
transcript_aligned_metrics_with_linguistic_features_v0_3.csv
segments_for_review_v0_3.csv
linguistic_features_summary_v0_3.csv
stats_confirmatory_categories_v0_3.csv
stats_exploratory_marker_scores_v0_3.csv
stats_linguistic_features_v0_3_summary.csv
stats_linguistic_features_v0_3.csv
```

---

## 6. Combined batch outputs

The batch script should also create a combined output folder:

```text
csv/batch_pilot_v0_1/
```

Expected combined files:

```text
batch_pilot_linguistic_features_v0_3.csv
batch_pilot_linguistic_summary_v0_3.csv
batch_pilot_needs_review_summary_v0_3.csv
batch_pilot_category_distribution_v0_3.csv
batch_pilot_stats_confirmatory_categories_v0_3.csv
batch_pilot_stats_exploratory_marker_scores_v0_3.csv
batch_pilot_processing_log_v0_1.csv
```

---

## 7. Processing sequence for each video

For each video:

```text
1. Read transcript_aligned_metrics.csv.
2. Add video_id.
3. Run transcript_classifier_v0_3.py.
4. Save linguistic-feature output.
5. Save segments_for_review output.
6. Save linguistic summary output.
7. Run stats_linguistic_features_v0_3.py.
8. Save video-level statistical outputs.
9. Append summary information to batch-level outputs.
```

---

## 8. Command pattern for one video

Example for `pilot_001`:

```powershell
python src\transcript\transcript_classifier_v0_3.py `
  --input data\pilot_videos\pilot_001\transcript_aligned_metrics.csv `
  --rules config\coding_rules_v0_2.yaml `
  --output data\pilot_videos\pilot_001\outputs\transcript_aligned_metrics_with_linguistic_features_v0_3.csv `
  --review-output data\pilot_videos\pilot_001\outputs\segments_for_review_v0_3.csv `
  --summary-output data\pilot_videos\pilot_001\outputs\linguistic_features_summary_v0_3.csv `
  --video-id pilot_001 `
  --add-gaze-majority
```

Then:

```powershell
python src\transcript\stats_linguistic_features_v0_3.py `
  --input data\pilot_videos\pilot_001\outputs\transcript_aligned_metrics_with_linguistic_features_v0_3.csv `
  --out-dir data\pilot_videos\pilot_001\outputs `
  --suffix pilot_001_v0_3
```

---

## 9. Batch script goal

Recommended future script:

```text
src/batch_process_pilot_videos_v0_1.py
```

The script should accept:

```text
--pilot-root data/pilot_videos
--rules config/coding_rules_v0_2.yaml
--out-dir csv/batch_pilot_v0_1
--suffix v0_3
```

Example:

```powershell
python src\batch_process_pilot_videos_v0_1.py `
  --pilot-root data\pilot_videos `
  --rules config\coding_rules_v0_2.yaml `
  --out-dir csv\batch_pilot_v0_1 `
  --suffix v0_3
```

---

## 10. Batch processing log

The batch script should save:

```text
batch_pilot_processing_log_v0_1.csv
```

Recommended columns:

```text
video_id
input_file
output_dir
n_segments
n_temporal_mixed_unclear
n_modality_mixed_unclear
n_needs_review
needs_review_pct
status
error_message
processed_at
```

This is important because some videos may fail due to transcript, alignment, or gaze-quality issues.

---

## 11. Batch summary metrics

The most important batch-level indicators:

```text
video_id
n_segments
needs_review_n
needs_review_pct
temporal_past_n
temporal_present_general_n
temporal_future_normative_n
temporal_mixed_unclear_n
modality_real_events_n
modality_assumptions_recommendations_n
modality_mixed_unclear_n
median_gaze_ny_mean
median_blink_count
```

The key diagnostic criterion:

```text
Is needs_review consistently too high?
```

Current reference value from `pilot_000`:

```text
82 / 127 = 64.6%
```

Target before scaling:

```text
25–40%
```

---

## 12. Decision rules after 2–3 additional pilots

### If needs_review remains high

If most videos have:

```text
needs_review > 50%
```

then prepare:

```text
config/coding_rules_v0_3.yaml
```

and refine linguistic markers before scaling.

### If needs_review decreases or is manageable

If most videos have:

```text
needs_review ≈ 25–40%
```

then proceed to:

```text
manual audit template
batch quality-control notebook
pre-confirmatory pipeline freeze
```

### If outputs vary strongly by video

If category distributions are extremely video-specific, keep this as a methodological note and avoid overinterpreting pilot-level statistics.

---

## 13. GitHub / data policy

Do not commit:

```text
data/pilot_videos/
*.mp4
large CSV outputs
manual review files
face_landmarker.task
```

Commit:

```text
src/batch_process_pilot_videos_v0_1.py
docs/batch_pipeline_plan_v0_1.md
config/coding_rules_v0_2.yaml
requirements.txt
```

Optional:

```text
csv/sample_batch_pilot_summary.csv
```

only if it contains no sensitive or large raw data.

---

## 14. Recommended immediate next step

Create the folder structure:

```powershell
mkdir data
mkdir data\pilot_videos
mkdir data\pilot_videos\pilot_000
mkdir data\pilot_videos\pilot_001
mkdir data\pilot_videos\pilot_002
mkdir data\pilot_videos\pilot_003
```

Then move or copy the current calibration input:

```powershell
Copy-Item csv\transcript_aligned_metrics.csv data\pilot_videos\pilot_000\transcript_aligned_metrics.csv
```

Later, add the same file type for `pilot_001`, `pilot_002`, and `pilot_003`.

---

## 15. Current recommended next code file

After this plan is accepted, create:

```text
src/batch_process_pilot_videos_v0_1.py
```

This script should run the current v0.3 classifier and statistics scripts for all folders inside:

```text
data/pilot_videos/
```

and generate combined batch summaries.
