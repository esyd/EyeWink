# Run pipeline v0.4 QC

## Purpose

This document describes the current reproducible pilot pipeline for the EyeWink project.

Pipeline version:

```text
v0.4 QC
```

Current core files:

```text
src/analyze_gaze_blinks_cli_v0_3.py
src/select_best_5min_window_v0_1.py
src/batch_process_pilot_videos_v0_1.py
config/coding_rules_v0_3.yaml
```

## Expected input structure

Each pilot video folder should follow this structure:

```text
data/
└── pilot_videos/
    └── pilot_XXX/
        ├── video.mp4
        ├── transcript.txt
        └── outputs/
```

For example:

```text
data\pilot_videos\pilot_002\video.mp4
data\pilot_videos\pilot_002\transcript.txt
data\pilot_videos\pilot_002\outputs\
```

The MediaPipe model should be available at:

```text
face_landmarker.task
```

## Activate environment

From the project root:

```powershell
.\.venv\Scripts\activate
```

Check that the virtual environment is active:

```powershell
python --version
where python
```

The first Python path should point to:

```text
Eyewink\.venv\Scripts\python.exe
```

## Step 1. Run gaze/blink extraction with QC

### pilot_002

```powershell
python src\analyze_gaze_blinks_cli_v0_3.py `
  --video data\pilot_videos\pilot_002\video.mp4 `
  --transcript data\pilot_videos\pilot_002\transcript.txt `
  --model face_landmarker.task `
  --frame-output data\pilot_videos\pilot_002\outputs\frame_metrics_full_qc_v0_3.csv `
  --blink-output data\pilot_videos\pilot_002\outputs\blink_events_full_qc_v0_3.csv `
  --aligned-output data\pilot_videos\pilot_002\transcript_aligned_metrics_full.csv `
  --metadata-output data\pilot_videos\pilot_002\outputs\processing_metadata_full_v0_3.csv `
  --sample-fps 5 `
  --progress-every 500
```

### pilot_003

```powershell
python src\analyze_gaze_blinks_cli_v0_3.py `
  --video data\pilot_videos\pilot_003\video.mp4 `
  --transcript data\pilot_videos\pilot_003\transcript.txt `
  --model face_landmarker.task `
  --frame-output data\pilot_videos\pilot_003\outputs\frame_metrics_full_qc_v0_3.csv `
  --blink-output data\pilot_videos\pilot_003\outputs\blink_events_full_qc_v0_3.csv `
  --aligned-output data\pilot_videos\pilot_003\transcript_aligned_metrics_full.csv `
  --metadata-output data\pilot_videos\pilot_003\outputs\processing_metadata_full_v0_3.csv `
  --sample-fps 5 `
  --progress-every 500
```

## Step 2. Select the best reproducible 5-minute window

### pilot_002

```powershell
python src\select_best_5min_window_v0_1.py `
  --input data\pilot_videos\pilot_002\transcript_aligned_metrics_full.csv `
  --output data\pilot_videos\pilot_002\transcript_aligned_metrics.csv `
  --summary-output data\pilot_videos\pilot_002\selected_window_summary_v0_1.csv `
  --candidates-output data\pilot_videos\pilot_002\candidate_windows_v0_1.csv `
  --video-id pilot_002
```

### pilot_003

```powershell
python src\select_best_5min_window_v0_1.py `
  --input data\pilot_videos\pilot_003\transcript_aligned_metrics_full.csv `
  --output data\pilot_videos\pilot_003\transcript_aligned_metrics.csv `
  --summary-output data\pilot_videos\pilot_003\selected_window_summary_v0_1.csv `
  --candidates-output data\pilot_videos\pilot_003\candidate_windows_v0_1.csv `
  --video-id pilot_003
```

## Step 3. Run batch linguistic classification and statistics

```powershell
python src\batch_process_pilot_videos_v0_1.py `
  --pilot-root data\pilot_videos `
  --rules config\coding_rules_v0_3.yaml `
  --out-dir csv\batch_pilot_v0_1_rules_v0_3_qc `
  --suffix v0_3_rules_qc
```

Expected combined outputs:

```text
csv\batch_pilot_v0_1_rules_v0_3_qc\batch_pilot_processing_log_v0_1.csv
csv\batch_pilot_v0_1_rules_v0_3_qc\batch_pilot_linguistic_summary_v0_3_rules_qc.csv
csv\batch_pilot_v0_1_rules_v0_3_qc\batch_pilot_needs_review_summary_v0_3_rules_qc.csv
csv\batch_pilot_v0_1_rules_v0_3_qc\batch_pilot_linguistic_features_v0_3_rules_qc.csv
csv\batch_pilot_v0_1_rules_v0_3_qc\batch_pilot_stats_confirmatory_categories_v0_3_rules_qc.csv
csv\batch_pilot_v0_1_rules_v0_3_qc\batch_pilot_stats_exploratory_marker_scores_v0_3_rules_qc.csv
```

## Step 4. Check summary

```powershell
python -c "import pandas as pd; df=pd.read_csv('csv/batch_pilot_v0_1_rules_v0_3_qc/batch_pilot_linguistic_summary_v0_3_rules_qc.csv'); print(df.to_string(index=False))"
```

Expected current pilot summary:

```text
pilot_000: 127 segments, 82 needs_review, 64.57%
pilot_002: 40 segments, 22 needs_review, 55.00%
pilot_003: 58 segments, 31 needs_review, 53.45%
```

## Step 5. Check gaze_ny outliers

```powershell
python -c "import pandas as pd; df=pd.read_csv('csv/batch_pilot_v0_1_rules_v0_3_qc/batch_pilot_linguistic_features_v0_3_rules_qc.csv'); bad=df[(df['gaze_ny_mean']<0)|(df['gaze_ny_mean']>1)]; print(bad[['video_id','segment_id','t_start','t_end','frames','valid_gaze_frames','valid_gaze_pct','gaze_ny_mean','text']].to_string(index=False))"
```

Expected result:

```text
Empty DataFrame
```

## Notes on gaze QC

The gaze extraction script uses the following validity rule for normalized gaze values:

```text
0.0 <= gaze_nx <= 1.0
0.0 <= gaze_ny <= 1.0
```

Transcript-level gaze summaries are computed only from frames where:

```text
gaze_valid == True
```

This prevents impossible normalized gaze values from distorting segment-level and video-level means.

## Notes on selected windows

Current selected pilot windows after QC:

```text
pilot_002: 290–590 sec
pilot_003: 180–480 sec
```

These windows were unchanged after gaze QC.

## Notes on rules

Current linguistic rule file:

```text
config/coding_rules_v0_3.yaml
```

The rule set improves coverage of:

```text
generic social/psychological generalizations
conceptual explanations
recommendation pathways
desired-response / conversation-need constructions
```

## Git checkpoint

Recommended milestone label:

```text
Pilot pipeline v0.4 QC completed
```

Recommended commit message:

```text
Complete pilot pipeline v0.4 with gaze QC
```
