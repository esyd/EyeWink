# Methods processing note v0.4 QC

## Video processing and gaze/blink extraction

For each candidate video, gaze and blink metrics were extracted using a MediaPipe FaceLandmarker-based Python pipeline.

The current pilot implementation used:

```text
src/analyze_gaze_blinks_cli_v0_3.py
```

Videos were processed at an approximately fixed sampling rate:

```text
--sample-fps 5
```

Because the source videos had an FPS of approximately 23.976, the actual effective sampling rate was:

```text
effective_sample_fps: 4.795
frame_step: 5
```

## Gaze normalization and quality control

Horizontal and vertical gaze measures were computed from normalized iris positions relative to eye landmarks.

For quality control, normalized gaze values were treated as valid only when they were inside the expected normalized range:

```text
0.0 <= gaze_nx <= 1.0
0.0 <= gaze_ny <= 1.0
```

Transcript-level gaze summaries were computed only from frames passing this gaze-validity criterion.

The following variables were added to frame-level outputs:

```text
gaze_nx_valid
gaze_ny_valid
gaze_valid
```

The following variables were added to transcript-level outputs:

```text
valid_gaze_frames
valid_gaze_pct
```

Segments with no valid gaze frames receive missing gaze means.

## Rationale for gaze QC

During pilot processing, a small number of transcript segments contained impossible normalized vertical gaze values outside the expected 0–1 range. These values distorted segment-level and video-level means.

The QC step corrected this issue by excluding invalid normalized gaze frames from gaze summaries.

## Five-minute window selection

For each full video, a fixed 300-second analysis interval was selected using:

```text
src/select_best_5min_window_v0_1.py
```

Candidate windows were evaluated in 10-second steps using a reproducible technical-quality rule based on:

```text
transcript density
frame availability
valid gaze percentage
long transcript gaps
face tracking quality when available
```

The highest-scoring window was retained for subsequent linguistic-feature extraction and statistical analysis.

## Selected pilot windows after QC

| video_id | selected window | n_segments | word_count | words_per_min | frames_total | gaze_valid_pct |
|---|---:|---:|---:|---:|---:|---:|
| pilot_002 | 290–590 sec | 40 | 718 | 143.6 | 806 | 80.000 |
| pilot_003 | 180–480 sec | 58 | 1010 | 202.0 | 1032 | 82.759 |

The selected windows were unchanged after the gaze QC update.

## Linguistic feature extraction

Transcript segments were classified using predefined rule-based linguistic markers.

Current pilot rule file:

```text
config/coding_rules_v0_3.yaml
```

The preregistered variables `temporal_orientation` and `modality` were operationalized using rule-based linguistic markers extracted from transcript segments.

Adjacent transcript segments were not used in the automated classifier. Segments requiring adjacent context were flagged as `needs_review`.

## Operationalization note

The modality category `assumptions_recommendations` includes:

```text
hypothetical statements
recommendations
normative claims
conceptual-explanatory generalizations
```

The modality category `real_events` is reserved for concrete autobiographical or externally situated events.

## Runtime metadata

The gaze extraction script writes per-video processing metadata including:

```text
runtime_sec
runtime_min
video_fps
video_frame_count
video_duration_sec
processed_sampled_frames
effective_sample_fps
frame_level_valid_gaze_pct
software versions
```

Observed pilot runtimes:

| video_id | processed_sampled_frames | runtime_min |
|---|---:|---:|
| pilot_002 | 3193 | 7.10 |
| pilot_003 | 2889 | 5.61 |

Processing was performed locally in a Python virtual environment on the user's workstation. Hardware details should be added from the local machine specification before manuscript submission.
