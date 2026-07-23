# EyeWink content-coding freeze

**Version:** v0.1
**Freeze scope:** confirmatory transcript segmentation, rule-based content coding,
manual review, and safe joining of content labels to ocular feature tables.

## Frozen files

| Relative path | Role | SHA-256 |
|---|---|---|
| `config/coding_rules_de_v0_3.yaml` | German content-coding rules | `F3F5140C5D0E2959663C7EB377A697AE65400C370A7A9449088C663C26C5F564` |
| `src/transcript_classifier_v0_3.py` | rule-based transcript classifier | `ABA7A6EC0EF15C9E2DB9ADAF1CE6FB33E464CF701B4A5AEC09BB576867BBE271` |
| `src/stats_linguistic_features_v0_3.py` | linguistic summary utility | `811BF80CF8724DA3112584EDEACAE592C964CE75B1955302AABE21F8CF0E696B` |
| `convert_unscripted_events_to_segments_v0_6.py` | German transcript segmentation | `BEA077D2068DAFE9AED7DAAF522BD0220C8185EB52D2E3B129AC2DD97F7B9CFD` |
| `merge_segment_features_with_content_codes_v0_2.py` | content/feature merge utility | `1A88A88BDF987AA92384AEE4355D9E50405D0E38126099F8583058CDCCF7F315` |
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

For both variables, `mixed_unclear` is retained in the coded dataset but excluded
from confirmatory contrasts.

## Segmentation

`convert_unscripted_events_to_segments_v0_6.py` is the frozen segmentation
implementation. Confirmatory German transcripts must be processed with:

```text
--language de
```

The script's default English profile must not be used for the German
confirmatory recordings.

## Automated classification

`src/transcript_classifier_v0_3.py` is run with:

```text
--rules config/coding_rules_de_v0_3.yaml
```

The frozen German rule file reports version `0.3.0`. The classifier retains
automated predictions, scores, confidence values, matched rule identifiers,
review flags, and review reasons.

## Manual-review workflow

1. Every row with `needs_review=True` is manually reviewed for both temporal
   orientation and discourse modality.
2. The target transcript segment is the unit being coded.
3. The immediately preceding and following transcript segments may be read only
   when needed to resolve an ambiguous pronoun, ellipsis, temporal reference, or
   other incomplete reference in the target segment.
4. Content from adjacent segments is not assigned to the target segment.
5. Manual review is performed on transcript and classifier fields only. Ocular
   outcomes, blink counts, gaze values, and content–ocular association results
   are not available to the reviewer.
6. Automated predictions and diagnostics are preserved. Manual final labels are
   stored in separate fields rather than overwriting automated fields.
7. If ambiguity remains after the permitted contextual check, the final label is
   `mixed_unclear`.
8. Rows not flagged for review retain their automated labels.
9. The frozen rule set and category system are not changed during confirmatory
   coding. Unexpected constructions are handled under the frozen categories or
   assigned `mixed_unclear`.

## Joining content and ocular data

`merge_segment_features_with_content_codes_v0_2.py` is the frozen join utility.

Default safeguards remain active:

- the current feature table is authoritative for behavioral, timing, QC, and
  rate fields;
- join keys must be unique;
- missing coded rows stop the merge;
- transcript-text mismatches stop the merge;
- existing feature columns are not overwritten.

The permissive flags `--allow-missing-codes` and `--allow-text-mismatch` are not
used in the confirmatory pipeline.

## Separation from confirmatory outcomes

Content classification and manual review are completed without access to ocular
outcomes or confirmatory association results. Confirmatory content–ocular
association analyses begin only after the OSF timestamp.
