# Final technical freeze decision

**Study:** EyeWink / Zenodo Study 1
**Freeze date:** 2026-07-23
**Technical pilot:** `Subject_1_Take04`
**Status:** Ocular outcome definitions and segment-level QC rules frozen.

## Validation result

The final two-eye technical check retained:

- 7,977/9,771 frames with valid two-eye gaze (**81.640%**);
- 55/58 segments for the primary gaze analyses (**94.8%**);
- 57/58 segments for the primary blink analyses (**98.3%**);
- 55/58 segments for joint exploratory analyses (**94.8%**).

The two-eye requirement therefore improves comparability between frames while preserving adequate pilot retention.

## Frozen primary gaze definition

1. Process every source-video frame.
2. Calculate normalized horizontal and vertical iris position separately for each eye.
3. Apply per-eye geometric, coordinate, and closure QC before combining the eyes.
4. A frame is valid for the primary gaze outcome only when **both eyes are valid**.
5. Per-eye QC requires:
   - EAR at least `0.15`;
   - eye width at least `2.0 px`;
   - vertical eye aperture at least `1.0 px`;
   - normalized horizontal and vertical coordinates in `[0, 1]`.
6. Combine the two valid per-eye coordinates by their arithmetic mean.
7. Define segment-level `gaze_x` and `gaze_y` as medians across valid frame-level values in the full target segment.
8. Center each segment value by subtracting the recording median across valid frame-level values.
9. Include a segment in a primary gaze analysis when:
   - nominal segment duration is at least `1.0 s`;
   - valid two-eye gaze duration is at least `1.0 s`;
   - valid two-eye gaze coverage is at least `70%`;
   - both segment-level gaze medians are finite.

Allowing one valid eye is a sensitivity analysis only.

## Frozen primary blink definition

1. Process every source-video frame.
2. Define a parent low-EAR candidate as mean bilateral EAR below `0.20` for at least two consecutive frames.
3. Refine candidates with:
   - local baseline context: `0.60 s` before and after;
   - search padding: `0.12 s`;
   - closing threshold: `0.78 × local baseline`;
   - reopening threshold: `0.88 × local baseline`;
   - minimum refined duration: `0.06 s`;
   - maximum single-blink duration: `0.50 s`;
   - cluster gap: `0.25 s`;
   - tracking-gap multiplier: `1.75`;
   - deduplication tolerance: `0.04 s`;
   - deduplication overlap fraction: `0.80`.
4. Primary accepted event types:
   - `single_blink`;
   - `blink_cluster_member`.
5. Primary counts exclude:
   - `single_blink_candidate`;
   - `blink_containing_episode`.
6. Assign an accepted event to a segment by event start time, using half-open intervals `[start, end)`.
7. Include a segment in a primary blink analysis when:
   - nominal segment duration is at least `1.0 s`;
   - valid blink-observation duration is at least `1.0 s`;
   - the primary blink count is nonnegative and estimable.
8. Model primary blink count with `offset(log(blink_observation_duration_sec_all))`.
9. Do not exclude a segment solely because it contains an uncertain blink event.

## Frozen shared rules

- Primary outcomes use the full target segment.
- Speech-only outcomes are sensitivity/exploratory.
- Gaze and blink use separate outcome-specific QC datasets.
- Head yaw, pitch, and roll are QC and sensitivity variables, not primary exclusion criteria.
- Content categories and content–ocular associations were not inspected when these rules were selected.

## What remains before OSF submission

The ocular definitions and QC thresholds are frozen. The remaining preregistration-package tasks are administrative or dataset-level:

1. freeze the exact 28-recording sample manifest;
2. state the deterministic video–annotation timeline mismatch tolerance;
3. archive software/environment versions;
4. archive code and configuration hashes;
5. insert the final classifier/coding-file versions;
6. submit the OSF registration before confirmatory processing.
