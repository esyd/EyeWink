# EyeWink confirmatory automated-pipeline correction

**Version:** v0.1  
**Status:** Pre-analysis implementation correction record  
**Study:** Zenodo Study 1  
**Scope:** automated content finalization, confirmatory-input preparation and validation, and confirmatory-analysis entry-point compatibility

## 1. Reason for correction

A static audit identified an implementation incompatibility between the automated-only confirmatory-input validator and the confirmatory-analysis entry point. The automated-only validator report did not contain the superseded manual-review fields expected by `run_confirmatory_analysis_v0_3.py`. Consequently, a correctly validated production input could not be accepted by the registered analysis entry point.

The audit also identified four implementation and traceability issues:

1. the automated finalizer could overwrite pre-existing finalization columns;
2. finalization method and script-version provenance were not required downstream;
3. machine `test_id` values did not match the OSF numbering of tests 1 through 6;
4. two gaze-QC fields used by the analysis were not included in the analysis entry point's required-column set.

No confirmatory content–ocular association model, permutation test, Holm correction, or leave-one-speaker-out analysis was run while making these corrections.

## 2. Corrected entry points

| Path | Role | SHA-256 |
|---|---|---|
| `src/transcript/finalize_content_codes_automated_v0_2.py` | automated prediction-to-final inheritance with overwrite protection | `AD11F6F96D2AF9DD42ADAB6AE54443A67372542380C533D50FB7BC528ABE3EF6` |
| `src/analysis/prepare_confirmatory_input_v0_3.py` | confirmatory-input preparation with finalizer-provenance enforcement | `BA43BCC52BFBA7C185603A259AC92F574B1DD38951E468996B463CE1CB23B882` |
| `src/analysis/validate_confirmatory_input_v0_3.py` | automated-only fail-closed validator with provenance checks | `6D1775F03AE223E2821060EF8795CB7653F68A2EE72B3FE54A6B686C5FB5C6D4` |
| `src/analysis/run_confirmatory_analysis_v0_4.py` | confirmatory analysis compatible with the automated-only validator | `6D39ADBBE26505642E2C3BB5652FC7118A91F026CCCAC90BBEB91A6AC33461D9` |
| `tests/test_automated_confirmatory_compatibility_v0_1.py` | regression tests for the corrected compatibility contract | `B41F056E3DFA4A325CB0733EEE22E0C7984BD08EB80B22EED2F29AFAB954A3B8` |

The v0.2/v0.3/v0.4 files retain the earlier implementations as runtime dependencies where stated in their imports.

## 3. Frozen behavior after correction

### 3.1 Content finalization

For every segment:

- `temporal_orientation_final = temporal_orientation_pred`;
- `modality_final = modality_pred`;
- no manual review or manual relabeling is performed;
- `needs_review` remains audit-only;
- the finalizer refuses to overwrite any pre-existing finalization or provenance field.

The canonical row-level finalization method is:

`automated_prediction_inherited_without_manual_review`

The corrected finalizer version is:

`v0.2-automated`

### 3.2 Preparation and validation

Preparation and validation require the exact finalization method and script version. Missing or unexpected provenance values stop processing.

The automated-only validation report uses:

- `script_version = validate_confirmatory_input_v0_3_automated`;
- `needs_review_audit_count` as an audit count, without requiring it to equal zero;
- `content_finalization_method = automated_predictions_inherited_without_manual_review` in report metadata.

The underlying v0.1 validation engine remains responsible for manifest checks, timing checks, numerical eligibility checks, deterministic ordering, and fail-closed comparison of stored QC flags with independently recalculated gaze and blink eligibility.

### 3.3 Confirmatory analysis

The corrected analysis entry point accepts only a passing production report from `validate_confirmatory_input_v0_3.py`, verifies the normalized-input SHA-256 and frozen manifest SHA-256, and requires exactly 28 recordings and six speakers.

The OSF test-number mapping is corrected without changing the original execution order. Preserving the original tuple order preserves the previously frozen order in which the single seeded random-number generator is consumed across tests.

The mapping is:

1. `gaze_x_past_vs_present_general`;
2. `gaze_y_past_vs_present_general`;
3. `gaze_x_future_normative_vs_present_general`;
4. `gaze_y_future_normative_vs_present_general`;
5. `gaze_x_assumptions_recommendations_vs_real_events`;
6. `gaze_y_assumptions_recommendations_vs_real_events`;
7. `blink_count_past_vs_present_general`;
8. `blink_count_future_normative_vs_present_general`;
9. `blink_count_assumptions_recommendations_vs_real_events`.

Only the machine identifiers are remapped. The frozen test sequence, model formulas, support rules, model-family rule, covariate transformations, circular-shift procedure, seed, number of valid permutations, Holm family, and LOSO criteria are unchanged.

## 4. Automated verification

GitHub Actions workflow:

`.github/workflows/confirmatory-audit-tests.yml`

The successful CI run completed:

- Python compilation of all corrected entry points;
- five regression tests;
- a synthetic excluded-pilot end-to-end run through finalizer v0.2, preparer v0.3, and validator v0.3;
- verification that a `needs_review=True` row is retained as audit-only;
- verification of finalization provenance;
- SHA-256 calculation for all corrected scripts and tests.

The synthetic integration run produced one valid gaze-eligible and blink-eligible segment and a passing automated-only validation report.

## 5. Decisions not changed

This correction does not change:

- the 28-recording confirmatory sample;
- exclusion of `Subject_1_Take04`;
- transcript segmentation or classifier category definitions;
- automated classifier predictions;
- ocular processing or event-refinement procedures;
- definitions of `gaze_x`, `gaze_y`, or `blink_count`;
- the three content contrasts;
- the fixed family of nine tests;
- recording fixed effects or covariates;
- Poisson/negative-binomial selection or negative-binomial alpha rule;
- circular-shift permutation inference;
- permutation seed `20260722`;
- global Holm correction;
- leave-one-speaker-out robustness criteria.

## 6. Required downstream updates

Before OSF timestamping and production analysis:

1. update the preregistration text to name `run_confirmatory_analysis_v0_4.py` as the production analysis entry point;
2. update the documented finalizer, preparer, and validator versions and hashes;
3. include this correction record and the corrected files in the final freeze manifest;
4. regenerate the preregistration archive and record its new SHA-256;
5. merge the reviewed correction branch into `main`;
6. do not process or inspect additional confirmatory-sample recordings before OSF timestamping.
