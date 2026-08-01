# EyeWink automated-only content-coding amendment: test record v0.1

## Scope

This record documents technical tests of the versioned amendment scripts introduced after removal of manual content review:

- `src/transcript/finalize_content_codes_automated_v0_1.py`
- `src/analysis/prepare_confirmatory_input_v0_2.py`
- `src/analysis/validate_confirmatory_input_v0_2.py`

The tests used the excluded technical pilot `Subject_1_Take04` (`pilot_008`) unless otherwise stated. The pilot remains excluded from the confirmatory sample.

## 1. Automated content finalization

### Positive test

Input: automated transcript-classifier output for one production recording (`Subject_1_Take03`).

Observed result:

- input rows: 207
- output rows: 207
- `needs_review=True` audit rows: 152
- every `temporal_orientation_final` value inherited `temporal_orientation_pred`
- every `modality_final` value inherited `modality_pred`
- output and metadata files were created successfully

Observed category counts:

- temporal: `mixed_unclear` 110; `past` 75; `present_general` 17; `future_normative` 5
- modality: `mixed_unclear` 135; `real_events` 54; `assumptions_recommendations` 18

### Negative tests

The script correctly failed closed for:

- an invalid `needs_review` value;
- a duplicate `(video_id, segment_id)` key;
- an invalid temporal label.

No output or metadata file was created in the failed runs.

## 2. Confirmatory input preparation

Script: `src/analysis/prepare_confirmatory_input_v0_2.py`

### Syntax and interface checks

- Python compilation: PASS
- `--help`: PASS
- `git diff --check`: PASS

### Positive excluded-pilot test

Inputs:

- ocular file: `data/pilot_videos/pilot_008/outputs/prepared_segment_features_two_eye_v0_2.csv`
- coding file: `data/pilot_videos/pilot_008/outputs/segment_content_codes_finalized_v0_1_TEST3.csv`
- manifest: `preregistration/freeze_v0_1/confirmatory_sample_manifest_v0_1.csv`
- mode: `excluded-pilot-test`

Observed result:

- ocular rows: 58
- coding rows: 58
- output rows: 58
- recordings: 1
- speakers: 1
- added coding columns: 50
- text mismatches: 0
- missing coding keys: 0
- unexpected coding keys: 0

The output and metadata files were created successfully.

## 3. Confirmatory input validation

Script: `src/analysis/validate_confirmatory_input_v0_2.py`

### Syntax and interface checks

- Python compilation: PASS
- `--help`: PASS
- `git diff --check`: PASS

### Positive excluded-pilot test

Input:

- `data/confirmatory/amendment_tests/prepare_v0_2/pilot_008/confirmatory_input_pilot_test_v0_2.csv`

Observed result:

- validation status: PASS
- rows: 58
- recordings: 1
- speakers: 1
- `needs_review=True` audit rows: 13
- gaze-eligible rows: 55
- blink-eligible rows: 57

The validation report and normalized output were created successfully.

### Negative inheritance test

One row was deliberately changed so that:

- `temporal_orientation_pred = mixed_unclear`
- `temporal_orientation_final = past`

Observed result:

- validation failed with an explicit automated-inheritance error;
- the offending recording and segment were reported (`Subject_1_Take04`, segment 1);
- no validation report was created;
- no normalized output was created.

This confirms fail-closed enforcement of the amendment rule that all final content labels must exactly inherit the automated predictions.

## Conclusion

The amendment pipeline passed the documented positive tests and the targeted fail-closed negative tests. The tests support the following implementation claims:

1. Manual review fields are not required for the amended pipeline.
2. `needs_review` is retained only as an audit/diagnostic flag.
3. Final temporal and modality labels must exactly inherit the corresponding automated predictions.
4. Existing ocular, timing, manifest, eligibility, and ordering checks remain active.
5. Failed validation does not produce a report or normalized output.

This record documents technical verification only. It does not change the frozen confirmatory ocular outcomes, contrasts, models, multiplicity correction, support rules, or LOSO criteria.
