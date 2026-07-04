# Coding rules refinement log v0.3

## Purpose

This document records the rationale and observed effect of updating the linguistic coding rules from `coding_rules_v0_2.yaml` to `coding_rules_v0_3.yaml`.

## Reason for update

The initial batch processing of additional pilot videos showed high `needs_review` rates:

| video_id | v0.2 needs_review |
|---|---:|
| pilot_002 | 35 / 40 = 87.50% |
| pilot_003 | 45 / 58 = 77.59% |

Manual diagnostic review of selected `segments_for_review_v0_3.csv` files showed that many segments were not truly ambiguous. Instead, they contained recurring conceptual, explanatory, and recommendation-like constructions not covered by the previous rule set.

## Main missed constructions

The following constructions were frequent in `pilot_002` and `pilot_003`:

```text
what we need
what we want
we feel
people appreciate
people listen
relationships often start
one of the things we know
the matching principle is a concept
successful communication requires
in general
the goal of conversation is
one way to
another way to
the best way to
what I want is
what I'm looking for is
you need to
```

## Added temporal rules

The following temporal-orientation rules were added:

```text
TEMP_PRESENT_006 — social_psychological_generalization
TEMP_PRESENT_007 — conceptual_explanation_statement
TEMP_PRESENT_008 — current_preference_or_conversation_need
TEMP_FUTURE_008 — recommendation_pathway_markers
```

These rules were designed to improve detection of:

```text
present-general conceptual statements
general psychological/social explanations
recommendation pathway constructions
current conversational needs or preferences
```

## Added modality rules

The following modality rules were added:

```text
MOD_ASSUMP_009 — conceptual_or_normative_explanation
MOD_ASSUMP_010 — recommendation_pathway_statement
MOD_ASSUMP_011 — desired_response_or_conversation_need
MOD_ASSUMP_012 — generalized_social_psychological_claim
```

These rules broaden `assumptions_recommendations` to include:

```text
hypothetical statements
recommendation-like statements
normative statements
generalized conceptual-explanatory claims
```

## Important methodological decision

The `assumptions_recommendations` category is treated as an operationalized content-modality category that includes:

```text
assumptions
recommendations
normative claims
conceptual-explanatory generalizations
```

The `real_events` category remains reserved for concrete autobiographical or externally situated events.

## Quantitative effect

| video_id | needs_review v0.2 | needs_review v0.3 |
|---|---:|---:|
| pilot_000 | 82 / 127 = 64.57% | 82 / 127 = 64.57% |
| pilot_002 | 35 / 40 = 87.50% | 22 / 40 = 55.00% |
| pilot_003 | 45 / 58 = 77.59% | 31 / 58 = 53.45% |

## Interpretation

The update improved coverage in the two additional pilot videos without changing the calibration video output.

This suggests that the added rules captured recurring linguistic patterns present in conceptually dense Big Think videos, rather than indiscriminately changing all classifications.

## Caution

The v0.3 rules should not be treated as final confirmatory rules yet. They should be tested on additional pilot or validation videos before use in a confirmatory sample.

Avoid further aggressive rule broadening unless new diagnostic evidence shows repeated, systematic false `mixed_unclear` classifications.
