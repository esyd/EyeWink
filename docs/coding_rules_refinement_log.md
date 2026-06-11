# Coding Rules Refinement Log

Project: *Oculomotor and facial patterns in video monologues: associations with content characteristics and speech rate*

File tracked: `coding_rules.yaml`

Purpose: document pilot-stage refinements of rule-based transcript classification rules for:

- `temporal_orientation`
- `modality`

This log is intended to preserve transparency and reproducibility. Refinements described here modify rule patterns and scoring behavior only. They do not modify the preregistered final coding categories.

---

## Confirmatory category structure

### temporal_orientation

Final categories:

- `past`
- `present_general`
- `future_normative`
- `mixed_unclear`

### modality

Final categories:

- `real_events`
- `assumptions_recommendations`
- `mixed_unclear`

No additional confirmatory categories were added during the refinements below.

---

## Context policy

Content codes are assigned to the target transcript segment.

Adjacent transcript segments may be used only to resolve ambiguous references such as:

- `this`
- `that`
- `it`
- `they`
- `then`
- `there`
- `because of that`
- `as I said`

Adjacent context must not introduce a new content code if the target segment itself does not support it.

---

## Treatment of `mixed_unclear`

Segments coded as `mixed_unclear` are retained in the dataset and reported descriptively.

They are excluded from confirmatory comparisons involving the corresponding content variable:

- `mixed_unclear` for `temporal_orientation` is excluded from confirmatory comparisons of temporal-orientation categories.
- `mixed_unclear` for `modality` is excluded from confirmatory comparisons of modality categories.

---

# Version log

## v0.1.0 — Initial rule-based version

### Status

Pilot rule-based classifier version.

### Input tested

Pilot transcript-aligned segment table:

- `transcript_aligned_metrics.csv`

### Main characteristics

The first version used broad regular-expression rules for:

- past-tense markers;
- future/normative markers;
- present/general markers;
- factual event markers;
- assumptions/recommendations markers.

The classifier returned:

- predicted category;
- confidence;
- matched rules;
- `needs_review`;
- coding notes.

### Main problem observed

The rule:

```yaml
\b\w+ed\b
```

was too broad for detecting past orientation.

It matched forms that did not necessarily indicate past-oriented content, including adjectival or non-event forms such as:

- `attuned`
- `used`

This produced false `past` classifications.

### Output distribution

#### temporal_orientation

| Category | Count |
|---|---:|
| `mixed_unclear` | 71 |
| `past` | 31 |
| `future_normative` | 18 |
| `present_general` | 7 |

#### modality

| Category | Count |
|---|---:|
| `mixed_unclear` | 101 |
| `assumptions_recommendations` | 14 |
| `real_events` | 12 |

#### needs_review

| Value | Count |
|---|---:|
| `True` | 117 |
| `False` | 10 |

### Interpretation

The classifier worked technically, but the high proportion of `mixed_unclear` and `needs_review` showed that the rule set was under-specified for short transcript segments.

This was expected because the pilot transcript is highly fragmented and many segments contain only parts of sentences.

---

## v0.2.0 — First pilot refinement

### Status

Pilot refinement after review of `segments_for_review.csv`.

### Scope of changes

Only rule patterns were refined.

No final category was added, removed, or renamed.

### Main changes

#### 1. Removed overly broad past-tense rule

Removed or disabled:

```yaml
\b\w+ed\b
```

### Reason

The pattern over-detected past orientation in words that were not reliable indicators of past-oriented content.

### Expected effect

Reduction of false `past` classifications.

---

#### 2. Added more specific `past` markers

Added or strengthened markers such as:

- `had just finished`
- `realized that`
- `hopped on`
- `took off`
- `had an epiphany`
- `in 1976`
- `during that trip`
- `in retrospect`

### Reason

These expressions are more directly linked to autobiographical recall or completed past events.

### Expected effect

More conservative and more interpretable detection of `past`.

---

#### 3. Added more specific `present_general` markers

Added or strengthened markers such as:

- `Americans have`
- `one of the`
- `a nation of`
- `work ethic`
- `I enjoy`
- `I love`
- `traveling forces`
- `traveling provides`

### Reason

Some general explanatory or evaluative statements were not captured by the initial rules.

### Expected effect

Improved classification of general present-oriented statements.

---

#### 4. Added more specific `future_normative` markers

Added or strengthened markers such as:

- `expect them to`
- `allow yourself to`
- `forces you to`
- `find yourself`
- `give them a break`
- `take a year off`
- `take two years off`
- `join the`
- `go figure things out`
- `get used to`
- `discover something about yourself`

### Reason

Normative, advisory, and future-oriented content in the pilot transcript often appeared without simple `will` or `should` markers.

### Expected effect

Improved classification of recommendation-like and future/normative content.

---

#### 5. Added more specific `real_events` markers

Added or strengthened markers such as:

- `in 1976`
- `had just finished`
- `hopped on`
- `had total freedom`
- `I was 19`
- `during that trip`
- `had an epiphany`

### Reason

Some concrete autobiographical reports were under-detected by the initial rules.

### Expected effect

Improved detection of factual or autobiographical event reporting.

---

#### 6. Added more specific `assumptions_recommendations` markers

Added or strengthened markers such as:

- `expect them to`
- `find yourself`
- `give them a break`
- `take a year off`
- `get used to`
- `discover something about yourself`
- `I think`
- `maybe`
- `it's like`

### Reason

Some recommendations, evaluations, and hypothetical/generalized statements were missed by the initial modality rules.

### Expected effect

Reduced false `mixed_unclear` for modality.

---

## v0.1.0 vs v0.2.0 comparison

### temporal_orientation

| Category | v0.1.0 | v0.2.0 |
|---|---:|---:|
| `mixed_unclear` | 71 | 62 |
| `past` | 31 | 26 |
| `future_normative` | 18 | 27 |
| `present_general` | 7 | 12 |

### modality

| Category | v0.1.0 | v0.2.0 |
|---|---:|---:|
| `mixed_unclear` | 101 | 66 |
| `assumptions_recommendations` | 14 | 37 |
| `real_events` | 12 | 24 |

### needs_review

| Version | Needs review |
|---|---:|
| v0.1.0 | 117 / 127 |
| v0.2.0 | 98 / 127 |

---

## Interpretation of v0.2.0

The v0.2.0 refinement improved coverage while preserving the original category system.

The largest improvement was observed for `modality`, where `mixed_unclear` decreased from 101 to 66 segments.

However, the review burden remains high because many transcript segments are short, fragmented, or dependent on neighboring segments for interpretation.

This suggests that further improvements should focus on:

- reference-resolution flags;
- short-segment handling;
- sentence-fragment patterns;
- review template design;
- possible aggregation of adjacent fragments for manual review only, without changing the segment-level coding unit.

---

# Rules for future refinements

Future changes to `coding_rules.yaml` should follow these constraints:

1. Do not change final confirmatory categories.
2. Do not introduce sensory modality into confirmatory analysis.
3. Do not use confirmatory sample data before ethics approval.
4. Test refinements only on pilot data.
5. Record every change in this log.
6. State whether the change affects:
   - regex pattern only;
   - score only;
   - confidence threshold;
   - review policy;
   - output columns.
7. Keep previous versions of `coding_rules.yaml`.

Recommended naming:

```text
coding_rules_v0_1.yaml
coding_rules_v0_2.yaml
coding_rules_v0_3.yaml
```

---

# Next planned step

Prepare a manual review workflow:

- `02_review_ambiguous_segments.ipynb`
- `manual_review_template.csv`
- optional `manual_review_template.xlsx`

The goal is to compare automatic labels with human-reviewed labels on pilot data and identify systematic rule errors before freezing the coding rules for later use.

---

## v0.3.0 — Linguistic-feature extraction layer

### Status

Pipeline-level refinement. Rule patterns were not treated as a new semantic coding system. The purpose of v0.3.0 is to make the operationalization more transparent by exporting feature scores and matched-rule counts in addition to derived categorical labels.

### Main change

`transcript_classifier_v0_3.py` exports both:

1. OSF-compatible derived categories:
   - `temporal_orientation_pred`
   - `modality_pred`
2. Rule-based linguistic feature columns:
   - `past_score`
   - `present_general_score`
   - `future_normative_score`
   - `real_event_score`
   - `assumptions_recommendations_score`
   - category-specific matched-rule counts
   - category-specific matched rule IDs and names
   - `matched_rule_ids_all`
   - `matched_rules_n_all`
   - `classification_basis`

### Conceptual clarification

The classifier does not infer the full psychological meaning of each transcript segment. It operationalizes the preregistered variables using predefined lexical, grammatical, and constructional markers.

Recommended wording:

> The preregistered variables `temporal_orientation` and `modality` were operationalized using predefined rule-based linguistic markers extracted from transcript segments.

### Pilot output with v0.3.0

Input:

- `transcript_aligned_metrics.csv`
- `coding_rules_v0_2.yaml`

Output:

- `transcript_aligned_metrics_with_linguistic_features_v0_3.csv`
- `segments_for_review_v0_3.csv`
- `linguistic_features_summary_v0_3.csv`

Distribution:

| Variable | Category | Count |
|---|---|---:|
| temporal_orientation | `mixed_unclear` | 62 |
| temporal_orientation | `future_normative` | 27 |
| temporal_orientation | `past` | 26 |
| temporal_orientation | `present_general` | 12 |
| modality | `mixed_unclear` | 66 |
| modality | `assumptions_recommendations` | 37 |
| modality | `real_events` | 24 |

Review burden:

| Version | Needs review |
|---|---:|
| v0.2.0 | 98 / 127 |
| v0.3.0 | 82 / 127 |

### Interpretation

The category distributions remained identical to v0.2.0 because the same rule file was used. However, `needs_review` decreased because v0.3.0 uses more explicit diagnostic criteria and separates marker extraction from category derivation.

### Methodological implication

From v0.3.0 onward, the project should be described as using rule-based linguistic marker operationalization rather than unrestricted semantic coding.

Manual review should be treated as an audit of rule-based operationalization, not as a replacement for the whole system.
