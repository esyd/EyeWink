# Pilot pipeline status v0.4 QC

## Project

Oculomotor and facial patterns in video monologues: associations with content characteristics and speech rate.

## Status date

2026-07-04

## Current stable pilot pipeline

The current pilot pipeline uses:

- gaze/blink extraction script: `src/analyze_gaze_blinks_cli_v0_3.py`
- linguistic coding rules: `config/coding_rules_v0_3.yaml`
- window selection script: `src/select_best_5min_window_v0_1.py`
- batch processing script: `src/batch_process_pilot_videos_v0_1.py`

## Pilot videos

| video_id | role | status |
|---|---|---|
| pilot_000 | calibration video | processed |
| pilot_001 | empty/missing input | skipped |
| pilot_002 | additional pilot video | processed with QC |
| pilot_003 | additional pilot video | processed with QC |

## Gaze/blink extraction

The original gaze extraction pipeline produced a small number of invalid normalized vertical gaze values outside the expected 0–1 range.

Observed outliers before QC:

| video_id | problematic segments |
|---|---:|
| pilot_000 | 0 |
| pilot_002 | 1 |
| pilot_003 | 3 |

The gaze extraction script was updated to `analyze_gaze_blinks_cli_v0_3.py`.

### QC rule

Frame-level gaze values are treated as valid only if:

```text
0.0 <= gaze_nx <= 1.0
0.0 <= gaze_ny <= 1.0
```

Transcript-level gaze means are computed only from frames with `gaze_valid == True`.

The transcript-level output now includes:

```text
valid_gaze_frames
valid_gaze_pct
```

The frame-level output now includes:

```text
gaze_nx_valid
gaze_ny_valid
gaze_valid
```

## Processing metadata

The gaze extraction script now writes a processing metadata CSV, including:

```text
runtime_sec
runtime_min
video_fps
video_frame_count
video_duration_sec
frame_step
effective_sample_fps
processed_sampled_frames
frame_level_valid_gaze_frames
frame_level_valid_gaze_pct
software versions
output paths
```

Observed runtime:

| video_id | processed_sampled_frames | runtime_sec | runtime_min | effective_sample_fps |
|---|---:|---:|---:|---:|
| pilot_002 | 3193 | 426.06 | 7.10 | 4.795 |
| pilot_003 | 2889 | 336.34 | 5.61 | 4.795 |

For `pilot_003`, H.264 decoder warnings were observed:

```text
[h264] mmco: unref short failure
```

The warnings did not stop processing. Output files were created successfully.

## Selected 5-minute windows after QC

The QC update did not change the selected analysis windows.

| video_id | selected window | n_segments | word_count | words_per_min | frames_total | gaze_valid_pct | total_score |
|---|---:|---:|---:|---:|---:|---:|---:|
| pilot_002 | 290–590 sec | 40 | 718 | 143.6 | 806 | 80.000 | 0.555185 |
| pilot_003 | 180–480 sec | 58 | 1010 | 202.0 | 1032 | 82.759 | 0.599100 |

## Linguistic rules v0.3

`coding_rules_v0_3.yaml` was created to improve coverage of conceptual, explanatory, and recommendation-like speech in the additional Big Think pilot videos.

The main added coverage includes:

```text
generic social/psychological generalizations
conceptual explanations
recommendation pathways
desired-response / conversation-need constructions
```

## Batch results: rules v0.3 + gaze QC

| video_id | n_segments | needs_review | needs_review_pct | temporal_past | temporal_present_general | temporal_future_normative | temporal_mixed_unclear | modality_real_events | modality_assumptions_recommendations | modality_mixed_unclear |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| pilot_000 | 127 | 82 | 64.57 | 26 | 12 | 27 | 62 | 24 | 37 | 66 |
| pilot_002 | 40 | 22 | 55.00 | 0 | 12 | 10 | 18 | 0 | 22 | 18 |
| pilot_003 | 58 | 31 | 53.45 | 3 | 19 | 16 | 20 | 0 | 35 | 23 |

## Gaze metric after QC

The main gaze metric issue was fixed.

Before QC, `pilot_003` had a large divergence between mean and median vertical gaze:

```text
mean_gaze_ny_mean: 0.172770
median_gaze_ny_mean: 0.461920
```

After QC:

```text
mean_gaze_ny_mean: 0.467286
median_gaze_ny_mean: 0.471271
```

This indicates that invalid normalized gaze values no longer distort the mean.

## Current interpretation

The pilot pipeline is now technically functional and reproducible for:

```text
video processing
gaze/blink extraction with QC
automatic 5-minute window selection
rule-based linguistic classification
batch processing across pilot videos
```

The remaining limitation is that `needs_review` remains high, especially in conceptually dense talking-head monologues. This is acceptable for the pilot stage but should be reported as a limitation and tested on additional videos before confirmatory analysis.

## Current recommended files

```text
src/analyze_gaze_blinks_cli_v0_3.py
config/coding_rules_v0_3.yaml
src/select_best_5min_window_v0_1.py
src/batch_process_pilot_videos_v0_1.py
docs/pilot_pipeline_status_v0_4_qc.md
docs/coding_rules_refinement_log_v0_3.md
docs/methods_processing_note_v0_4_qc.md
```
