# EyeWink content-coding freeze

**Version:** v0.5
**Freeze scope:** confirmatory transcript segmentation, rule-based automated content coding, deterministic automated finalization, and safe preparation of content labels for confirmatory analysis.

## Supersession

This document supersedes `content_coding_freeze_v0_4.md` for production use. Historical manual-review files remain unchanged in repository history as an audit trail, but manual review is no longer part of the confirmatory workflow.

## Frozen files

| Relative path | Role | SHA-256 |
|---|---|---|
| `config/coding_rules_de_v0_3.yaml` | German content-coding rules | `F3F5140C5D0E2959663C7EB377A697AE65400C370A7A9449088C663C26C5F564` |
| `src/transcript/transcript_classifier_v0_3.py` | rule-based transcript classifier | `ABA7A6EC0EF15C9E2DB9ADAF1CE6FB33E464CF701B4A5AEC09BB576867BBE271` |
| `src/transcript/stats_linguistic_features_v0_3.py` | linguistic summary utility | `811BF80CF8724DA3112584EDEACAE592C964CE75B1955302AABE21F8CF0E696B` |
| `src/transcript/convert_unscripted_events_to_segments_v0_6.py` | German transcript segmentation | `BEA077D2068DAFE9AED7DAAF522BD0220C8185EB52D2E3B129AC2DD97F7B9CFD` |
| `src/transcript/merge_segment_features_with_content_codes_v0_2.py` | content/feature merge utility retained as a historical component | `1A88A88BDF987AA92384AEE4355D9E50405D0E38126099F8583058CDCCF7F315` |
| `src/transcript/finalize_content_codes_automated_v0_1.py` | deterministic automated prediction-to-final inheritance | `A26F0D9B9ADD3CE5B696B32B4556005435152968A3D8AE6D479E558517F44732` |
| `src/analysis/prepare_confirmatory_input_v0_2.py` | automated-only confirmatory input preparation | `3ECA03A92E00CB68C0602C57BC03FC076D26312003CB899BF27962532DEB4F0F` |
| `src/analysis/validate_confirmatory_input_v0_2.py` | automated-only fail-closed input validation | `35BC2A6BD8EB1D23DA1B82AABA03D480CFB1956FC6FFE4B5EF1B22D32E4C258C` |
| `src/analysis/prepare_confirmatory_input_v0_1.py` | unchanged runtime dependency used by v0.2 preparation | `6AEF2D12099526D3B1346A890A31D07529C8434A8ABC4610C6A29A3B99F86CC7` |
| `src/analysis/validate_confirmatory_input_v0_1.py` | unchanged runtime validation engine used by v0.2 validation | `28435419B21ADC4B676B0D4476081030F9AB225DF699A8CFBDEC7D82C890B65B` |
| `face_landmarker.task` | MediaPipe face-landmarker model used by the ocular extractor | `64184E229B263107BC2B804C6625DB1341FF2BB731874B0BCC2FE6544E0BC9FF` |

The v0.1 preparation and validation files are runtime dependencies only. Their inclusion does not reinstate the superseded manual-review policy. The v0.2 wrappers impose the automated-only final-label contract.

## Historical correction record

Version v0.3 corrected a clerical SHA-256 transcription error for the historical manual-review finalizer `src/transcript/finalize_content_codes_v0_1.py`. That file and its correction record remain preserved in `content_coding_freeze_v0_4.md`, but the manual-review finalizer is not part of the current production workflow.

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

For both variables, `mixed_unclear` is retained in the coded dataset but excluded from the corresponding confirmatory contrasts.

## Segmentation

`src/transcript/convert_unscripted_events_to_segments_v0_6.py` is the frozen segmentation implementation. Confirmatory German transcripts must be processed with:

```text
--language de
```

The script's default English profile must not be used for the German confirmatory recordings.

## Automated classification

`src/transcript/transcript_classifier_v0_3.py` is run with:

```text
--rules config/coding_rules_de_v0_3.yaml
```

The frozen German rule file reports version `0.3.0`. The classifier retains automated predictions, scores, confidence values, matched-rule identifiers, review flags, review reasons, coding notes, and context-use diagnostics.

## Automated-only finalization

No manual content review is performed.

For every row, without exception:

- `temporal_orientation_final = temporal_orientation_pred`;
- `modality_final = modality_pred`.

The finalizer also writes:

- `content_finalization_method = automated_prediction_inherited_without_manual_review`;
- `content_finalization_script_version`.

`needs_review`, confidence values, scores, matched rules, review reasons, coding notes, and context-use diagnostics are retained only for audit and descriptive diagnostics. They do not trigger human adjudication and do not alter final labels.

The automated finalizer must fail without writing output or metadata if:

1. required identifier, transcript, prediction, or audit columns are absent;
2. `(recording_id, segment_id)` is duplicated;
3. `needs_review` cannot be parsed under the frozen Boolean policy;
4. a prediction is outside the frozen allowed categories;
5. finalization columns already exist and would be overwritten;
6. exact prediction-to-final inheritance cannot be verified.

## Confirmatory input preparation and validation

Production input must be prepared by `src/analysis/prepare_confirmatory_input_v0_2.py` and validated by `src/analysis/validate_confirmatory_input_v0_2.py`.

The ocular feature table is authoritative for behavioral, timing, gaze, blink, exposure, QC, and speech-rate fields. The finalized coding table may add coding-related columns only.

The workflow fails closed on duplicate keys, missing keys, unexpected keys, transcript-text mismatches, invalid labels, invalid finalization metadata, or any failure of exact inheritance. The permissive flags `--allow-missing-codes` and `--allow-text-mismatch` are not used in production.

The confirmatory analysis reads only `temporal_orientation_final` and `modality_final` as content predictors. Automated prediction fields remain preserved for audit.

## Excluded-pilot testing

The automated finalizer, v0.2 preparation script, and v0.2 validator were tested on excluded pilot `Subject_1_Take04`.

Positive tests confirmed:

- deterministic prediction-to-final inheritance;
- successful 58-row preparation with zero missing keys, zero unexpected keys, and zero text mismatches;
- successful validation with 55 gaze-eligible and 57 blink-eligible rows.

Negative tests confirmed fail-closed behavior for invalid `needs_review`, duplicate keys, invalid temporal labels, and altered final labels. Failed runs produced no finalized or normalized output.

The detailed test record is `amendment_automated_content_pipeline_test_record_v0_1.md`.

## Pre-submission disclosure

Before the corrected preregistration was resubmitted, automated content-category counts were inspected for one production recording. No manual labels were assigned, and no confirmatory content-ocular associations, confirmatory regression models, circular-shift permutation results, Holm-adjusted results, or leave-one-speaker-out results were examined.

No further confirmatory-sample processing or inspection is permitted until the corrected preregistration package is submitted and timestamped by OSF.

## Separation from confirmatory outcomes

Automated content coding and finalization are completed under the frozen rules. Confirmatory content-ocular association analyses begin only after the corrected OSF timestamp.