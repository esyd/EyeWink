# v0.5 External Validation Notes

## Purpose

This note documents the v0.5 external validation step in the EyeWink pilot pipeline.

The purpose of v0.5 was to test whether the existing v0.4 QC pipeline and `coding_rules_v0_3.yaml` transferred to a new independently selected video (`pilot_004`) that was not used for the previous rule refinement.

## Main finding

`pilot_004` passed the technical gaze/blink processing and 5-minute window-selection criteria, but the initial linguistic classification produced an excessive review rate.

This revealed two issues:

```text
1. Caption-level transcript segmentation was too fine-grained for linguistic coding.
2. coding_rules_v0_3.yaml under-covered academic/explanatory and conflict-communication lecture discourse.
```

## Technical processing result for pilot_004

Initial gaze/blink extraction:

```text
video_id: pilot_004
video_duration_sec: 1436.727
processed_sampled_frames: 6889
effective_sample_fps: 4.795
runtime_min: 17.15
```

Selected 5-minute window:

```text
window_start: 760.0
window_end: 1060.0
window_seconds: 300.0
n_segments: 120
word_count: 822
words_per_min: 164.4
frames_total: 1227
gaze_valid_pct: 89.167
total_score: 0.670556
```

Gaze QC passed:

```text
gaze_ny outliers: 0
```

## Initial linguistic classification: raw caption-level segments + rules v0.3

Input:

```text
data\pilot_videos\pilot_004\transcript_aligned_metrics.csv
config\coding_rules_v0_3.yaml
```

Result:

```text
rows: 120
needs_review: 113 / 120
needs_review_pct: 94.17%

temporal_mixed_unclear: 94
modality_mixed_unclear: 104
```

Interpretation:

```text
The result was not caused by gaze QC failure. It was caused by overly short caption-level transcript segments and insufficient rule coverage for this discourse style.
```

Examples of overly short caption fragments:

```text
language. And then the next step, and
this is really easy to forget when
you're first learning, but really
important, is to check if you got it
```

These fragments are not adequate standalone units for content coding.

## Sentence-like merge

To address transcript fragmentation, a preprocessing step was introduced:

```text
src\transcript\merge_transcript_segments_v0_2.py
```

Recommended input/output for pilot_004:

```text
input:  data\pilot_videos\pilot_004\transcript_aligned_metrics.csv
output: data\pilot_videos\pilot_004\transcript_aligned_metrics_merged_v0_2_short.csv
```

Recommended parameters:

```text
min_words: 8
max_duration_sec: 8
max_source_segments: 4
```

The resulting merged units for `pilot_004`:

```text
rows: 34
median_source_segments_per_merged_row: 4.00
mean_source_segments_per_merged_row: 3.53
median_merged_word_count: 25.00
mean_merged_word_count: 24.18
median_merged_duration_sec: 9.00
mean_merged_duration_sec: 8.85
```

The unit of analysis for the merged pipeline is therefore:

```text
sentence-like transcript segment
```

not the original caption line.

## Intermediate test: merged short + rules v0.3

Input:

```text
data\pilot_videos\pilot_004\transcript_aligned_metrics_merged_v0_1_short.csv
config\coding_rules_v0_3.yaml
```

Result:

```text
rows: 34
needs_review: 30 / 34
needs_review_pct: 88.24%
```

Interpretation:

```text
Merging improved the unit structure but did not sufficiently solve the classification problem. Rule coverage also needed expansion.
```

## Rules v0.4

The new rule set was created with:

```text
src\update_coding_rules_to_v0_4.py
```

Input:

```text
config\coding_rules_v0_3.yaml
```

Output:

```text
config\coding_rules_v0_4.yaml
```

The v0.4 update expands rule coverage for:

```text
academic/explanatory discourse
research-based general claims
conflict-communication lecture style
active-listening recommendations
conflict understory explanations
belonging/respect/dignity generalizations
conditional problem-solving recommendations
```

Examples of newly covered constructions:

```text
what we found from the research is
what you find is
the power of X is that
people feel heard
people feel respected
you can figure out
you have to prove
we can try to figure out
we could have a shot at
the more I practice, the more easily I can
```

## Final v0.5 test: merge v0.2 + rules v0.4

Input:

```text
data\pilot_videos\pilot_004\transcript_aligned_metrics_merged_v0_2_short.csv
config\coding_rules_v0_4.yaml
```

Batch script:

```text
src\batch_process_pilot_videos_v0_2.py
```

Batch command:

```powershell
python src\batch_process_pilot_videos_v0_2.py `
  --pilot-root data\pilot_videos `
  --input-name transcript_aligned_metrics_merged_v0_2_short.csv `
  --rules config\coding_rules_v0_4.yaml `
  --out-dir csv\batch_pilot_v0_5_merged_rules_v0_4 `
  --suffix v0_5_merged_rules_v0_4 `
  --include pilot_004
```

Result:

```text
video_id: pilot_004
status: ok
n_segments: 34
n_needs_review: 21
needs_review_pct: 61.76
```

Temporal orientation:

```text
present_general: 12
mixed_unclear: 10
past: 7
future_normative: 5
```

Modality:

```text
assumptions_recommendations: 26
mixed_unclear: 5
real_events: 3
```

Merged gaze/blink summary:

```text
median_gaze_ny_mean: 0.416479
mean_gaze_ny_mean: 0.422717
median_gaze_nx_mean: 0.532838
mean_gaze_nx_mean: 0.535114
median_blink_count: 1.0
mean_blink_count: 0.911765
median_valid_gaze_pct: 89.74359
mean_valid_gaze_pct: 90.429301
```

Merged segment summary:

```text
median_merged_word_count: 25.0
mean_merged_word_count: 24.176471
median_merged_duration_sec: 9.0
mean_merged_duration_sec: 8.852941
median_n_source_segments: 4.0
mean_n_source_segments: 3.529412
```

Gaze outlier check:

```text
gaze_ny outliers: 0
```

## Summary of improvement

```text
raw caption-level + rules v0.3:
  rows = 120
  needs_review = 113 / 120
  needs_review_pct = 94.17%

merged short + rules v0.3:
  rows = 34
  needs_review = 30 / 34
  needs_review_pct = 88.24%

merged v0.2 + rules v0.4:
  rows = 34
  needs_review = 21 / 34
  needs_review_pct = 61.76%
```

Interpretation:

```text
Sentence-like merging was necessary but not sufficient. The combination of sentence-like merging and v0.4 rule expansion substantially improved transferability to the independent pilot_004 video.
```

## Current recommended external-validation pipeline

For videos with short caption-like transcript segmentation:

```text
1. analyze_gaze_blinks_cli_v0_3.py
2. select_best_5min_window_v0_1.py
3. merge_transcript_segments_v0_2.py
4. transcript_classifier_v0_3.py with coding_rules_v0_4.yaml
5. stats_linguistic_features_v0_3.py
6. batch_process_pilot_videos_v0_2.py
```

Current stable files:

```text
src\analyze_gaze_blinks_cli_v0_3.py
src\select_best_5min_window_v0_1.py
src\transcript\merge_transcript_segments_v0_2.py
src\transcript\transcript_classifier_v0_3.py
src\transcript\stats_linguistic_features_v0_3.py
src\batch_process_pilot_videos_v0_2.py
config\coding_rules_v0_4.yaml
```

## Methodological note

The v0.5 change is not interpreted as simple overfitting to `pilot_004`.

It is interpreted as:

```text
a controlled external-pilot adjustment after a new transcript/discourse type revealed systematic under-coverage of the previous rule set.
```

However, the v0.4 rules should now be tested on additional independently selected videos before being treated as stable confirmatory rules.

## Next step

The next recommended step is to process at least one additional legally downloadable video as:

```text
pilot_005
```

and test whether:

```text
merge_transcript_segments_v0_2.py + coding_rules_v0_4.yaml
```

keeps `needs_review_pct` in an acceptable range while preserving gaze QC.

Target external-validation criterion:

```text
needs_review_pct: approximately 50-70%
gaze_ny outliers: 0
valid_gaze_pct: >= 70%
batch status: ok
```
