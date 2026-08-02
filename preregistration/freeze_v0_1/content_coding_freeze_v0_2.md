# EyeWink content-coding freeze

**Version:** v0.2  
**Status:** Submission freeze for the revised initial preregistration.  
**Freeze scope:** confirmatory transcript segmentation, deterministic rule-based content coding, automated finalization without manual review, and fail-closed preparation and validation of the all-in-one confirmatory input.

## Relationship to v0.1

This document supersedes `content_coding_freeze_v0_1.md` for the resubmitted preregistration. The frozen category system, transcript classifier, German coding rules, segmentation procedure, and confirmatory contrasts are unchanged. The only substantive workflow change is removal of manual review and replacement by deterministic inheritance of automated predictions into final-label fields.

Historical v0.1 files are retained unchanged as an audit trail.

## Frozen files

| Relative path | Role | SHA-256 |
|---|---|---|
| `config/coding_rules_de_v0_3.yaml` | German content-coding rules | `F3F5140C5D0E2959663C7EB377A697AE65400C370A7A9449088C663C26C5F564` |
| `src/transcript_classifier_v0_3.py` | rule-based transcript classifier | `ABA7A6EC0EF15C9E2DB9ADAF1CE6FB33E464CF701B4A5AEC09BB576867BBE271` |
| `src/stats_linguistic_features_v0_3.py` | linguistic summary utility | `811BF80CF8724DA3112584EDEACAE592C964CE75B1955302AABE21F8CF0E696B` |
| `convert_unscripted_events_to_segments_v0_6.py` | German transcript segmentation | `BEA077D2068DAFE9AED7DAAF522BD0220C8185EB52D2E3B129AC2DD97F7B9CFD` |
| `merge_segment_features_with_content_codes_v0_2.py` | content/feature merge utility | `1A88A88BDF987AA92384AEE4355D9E50405D0E38126099F8583058CDCCF7F315` |
| `src/transcript/finalize_content_codes_automated_v0_1.py` | deterministic automated finalization | `A26F0D9B9ADD3CE5B696B32B4556005435152968A3D8AE6D479E558517F44732` |
| `src/analysis/prepare_confirmatory_input_v0_2.py` | manifest-based, fail-closed preparation of the all-in-one confirmatory input | `3ECA03A92E00CB68C0602C57BC03FC076D26312003CB899BF27962532DEB4F0F` |
| `src/analysis/validate_confirmatory_input_v0_2.py` | fail-closed validation before model fitting | `35BC2A6BD8EB1D23DA1B82AABA03D480CFB1956FC6FFE4B5EF1B22D32E4C258C` |
| `face_landmarker.task` | MediaPipe face-landmarker model used by the ocular extractor | `64184E229B263107BC2B804C6625DB1341FF2BB731874B0BCC2FE6544E0BC9FF` |

## Frozen content categories

### Temporal orientation

- `past`
- `present_general`
- `future_normative`
- `mixed_unclear`

Confirmatory contrasts:

- `past` versus `present_general`;
- `future_normative` versus `present_general`.

### Discourse modality

- `real_events`
- `assumptions_recommendations`
- `mixed_unclear`

Confirmatory contrast:

- `assumptions_recommendations` versus `real_events`.

For both variables, `mixed_unclear` is a valid coded category retained in the dataset but excluded from the named confirmatory contrasts.

## Segmentation

`convert_unscripted_events_to_segments_v0_6.py` is the frozen segmentation implementation. Confirmatory German transcripts must be processed with:

```text
--language de
```

The script's default English profile must not be used for the German confirmatory recordings.

## Automated classification

`src/transcript_classifier_v0_3.py` is run with:

```text
--rules config/coding_rules_de_v0_3.yaml
```

The frozen German rule file reports internal version `0.3.0`. The classifier retains automated predictions, scores, confidence values, matched-rule identifiers, review flags, review reasons, coding notes, and related diagnostics.

The classifier and rules are not modified during confirmatory processing.

## Automated-only finalization rule

No manual review is performed for confirmatory content coding.

For every segment:

- `temporal_orientation_final` must equal `temporal_orientation_pred`;
- `modality_final` must equal `modality_pred`.

`needs_review`, confidence values, scores, matched-rule identifiers, review reasons, coding notes, and other diagnostics are retained only as audit information. They do not trigger human relabeling and do not alter confirmatory predictors.

`src/transcript/finalize_content_codes_automated_v0_1.py` implements this rule. It validates required identifiers, unique segment keys, allowed category labels, and parseable audit flags before writing output. It preserves authoritative automated fields and records the finalization method and script version.

The finalizer fails closed and does not write an output dataset or metadata file when validation fails.

## Preparation of the confirmatory input

`src/analysis/prepare_confirmatory_input_v0_2.py` joins finalized content codes to the authoritative ocular segment-level table.

The preparation step requires:

- unique `(recording_id, segment_id)` keys;
- complete key correspondence between coding and ocular tables;
- exact transcript-text agreement;
- recording and speaker membership consistent with the frozen manifest;
- allowed prediction and final-label values;
- exact all-row inheritance from each prediction field to its corresponding final field;
- parseable `needs_review` values retained as audit data.

Manual-review fields are not required.

Existing ocular, timing, speech-rate, and QC columns remain authoritative and are not overwritten by content-coding data.

## Validation before model fitting

`src/analysis/validate_confirmatory_input_v0_2.py` validates the all-in-one confirmatory input before any confirmatory model is fitted.

It independently requires exact all-row inheritance:

- `temporal_orientation_final == temporal_orientation_pred`;
- `modality_final == modality_pred`.

It also retains the frozen manifest, timing, speech-rate, gaze-eligibility, blink-eligibility, count, exposure, key, speaker, and deterministic-order checks from the prior validator. `needs_review` contributes only to an audit count in the validation report.

Validation is fail closed. A failed validation produces neither a PASS report nor a normalized analysis input.

## Joining safeguards

Where `merge_segment_features_with_content_codes_v0_2.py` is used upstream, its default safeguards remain active:

- the current feature table is authoritative for behavioral, timing, QC, and rate fields;
- join keys must be unique;
- missing coded rows stop the merge;
- transcript-text mismatches stop the merge;
- existing feature columns are not overwritten.

The permissive flags `--allow-missing-codes` and `--allow-text-mismatch` are not used in the confirmatory pipeline.

## Separation from confirmatory outcomes

Content classification and automated finalization use transcript and classifier fields only. Ocular outcomes and content–ocular association results are not inputs to content labeling.

Before final resubmission, automated content-category counts for one production recording were inspected while testing the processing workflow. No manual labels were assigned, and no confirmatory content–ocular associations, confirmatory regression models, permutation tests, Holm-adjusted results, or leave-one-speaker-out results were inspected.

## Test record and implementation freeze

The implementation and tests are documented in:

- `amendment_automated_content_pipeline_test_record_v0_1.md`;
- `amendment_automated_content_implementation_freeze_v0_1.md`.

Positive pilot tests confirmed successful automated finalization, preparation, and validation. Negative tests confirmed fail-closed behavior for invalid Boolean values, duplicate keys, invalid labels, and prediction-to-final inheritance violations.
