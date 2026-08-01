# EyeWink preregistration amendment: removal of manual content-code review

**Version:** v0.1
**Date:** 2026-08-01
**Status:** Draft prepared before continuation of confirmatory processing

## Reason for amendment

The registered preregistration required manual review of every transcript segment
with `needs_review=True`. During the first production workflow, it became clear that
the required qualified manual coding resources are not available and that this
procedure cannot be implemented as registered.

The manual-review requirement is therefore removed before confirmatory
content–ocular association analyses are conducted.

## Information inspected before this amendment

Before identifying the problem, the following production processing was completed
for `Subject_1_Take03`:

- frame-level ocular extraction;
- blink-event refinement;
- alignment of ocular measurements with transcript segments;
- preparation of segment-level ocular features;
- automated rule-based transcript classification;
- creation of an uncompleted blinded manual-review template.

No manual content labels were assigned.

No confirmatory content–ocular association models, permutation tests, Holm-adjusted
tests, or leave-one-speaker-out analyses were run.

The automated content-category counts for `Subject_1_Take03` were visible before
this amendment. No content–ocular associations were inspected.

## Amended content-coding procedure

Manual review is removed from the confirmatory workflow.

For every transcript segment:

- `temporal_orientation_pred` will be copied deterministically to
  `temporal_orientation_final`;
- `modality_pred` will be copied deterministically to `modality_final`;
- `needs_review`, confidence values, rule matches, coding notes, and other
  classifier diagnostics will be retained as audit fields only;
- no human reviewer will modify automated content labels;
- no adjacent transcript context will be manually consulted.

The frozen classifier and rule set remain unchanged:

- classifier: `src/transcript/transcript_classifier_v0_3.py`;
- rules: `config/coding_rules_de_v0_3.yaml`.

## Treatment of mixed_unclear

`mixed_unclear` remains a valid final automated category.

Segments classified as `mixed_unclear` will not contribute to contrasts that
compare two specifically named categories. They will not be reassigned,
manually adjudicated, or selectively excluded on the basis of ocular outcomes.

## Unchanged parts of the preregistration

This amendment does not change:

- the confirmatory sample;
- the ocular extraction and quality-control rules;
- the three confirmatory outcomes;
- the predefined temporal and modality contrasts;
- the regression specifications;
- the circular-shift permutation procedure;
- the global Holm correction family;
- the leave-one-speaker-out robustness criterion;
- the frozen permutation seed.

## Implementation update

The production content-finalization and confirmatory-input validation utilities
will be updated only as required to implement the deterministic automated-label
procedure described above.

Updated files will receive new version numbers and SHA-256 hashes. The original
registered files will remain unchanged in the historical preregistration package.

Confirmatory processing will resume only after:

1. the amended implementation has passed technical tests;
2. a new versioned freeze package has been created;
3. the amendment has received an OSF timestamp.
