# EyeWink confirmatory analysis implementation freeze v0.1

## Status

This document freezes the production implementation of the preregistered confirmatory statistical analysis before inspection of confirmatory content–ocular associations.

The frozen production entry point is:

- `src/analysis/run_confirmatory_analysis_v0_3.py`

The implementation depends on:

- `src/analysis/run_confirmatory_analysis_v0_2.py`;
- `src/analysis/run_confirmatory_analysis_v0_1.py`.

The complete dependency chain must be retained. Production execution must invoke `run_confirmatory_analysis_v0_3.py`, not the earlier entry points.

## Frozen production settings

- permutation seed: `20260722`;
- requested valid circular-shift permutations per estimable test: `9999`;
- maximum permutation attempts per estimable test: `999900`;
- global Holm family size: `9`;
- production output is written through an atomic staging directory;
- an existing final output directory is never overwritten;
- reduced permutation counts are permitted only with the explicit `--test-mode` flag on synthetic data or the excluded technical pilot.

The production entry point fails closed when the seed, requested permutation count, or maximum-attempt count differs from these frozen values and `--test-mode` is absent.

## Corrected implementation decisions

### Global Holm family

All nine preregistered tests remain in the global Holm family. Unsupported tests, non-estimable observed models, and failed permutation tests receive a conservative raw permutation p-value of `1.0` for multiplicity correction. They are not removed from the family.

### Blink model family and negative-binomial alpha

For each blink test, the reduced Poisson model is evaluated once on the observed eligible test dataset. The observed Pearson dispersion selects Poisson versus negative binomial. When negative binomial is selected, alpha is estimated once from the observed reduced model.

The selected family and alpha are then held fixed for:

- the observed full model;
- every circular-shift permutation fit;
- all six leave-one-speaker-out fits.

They are not reselected or re-estimated after shifting labels or omitting a speaker.

### Standardized covariates

Population means and standard deviations for `speech_rate_z` and, where applicable, `log_segment_duration_z` are calculated once on the observed eligible test dataset. The resulting standardized columns are retained during permutations and LOSO analyses and are not recomputed within resamples.

### LOSO

LOSO is evaluated only for tests meeting the frozen multiplicity-gated rule. Six additional models are fitted, each excluding all recordings from one frozen speaker. Sign and magnitude criteria are evaluated against the full-sample observed coefficient.

### Diagnostics

The implementation records model status, convergence, rank, failure reasons, warnings, permutation completion, LOSO results, and the frozen blink model context.

Required model-context audit files are:

- `confirmatory_permutation_model_context_audit_v0_1.csv`;
- `confirmatory_loso_model_context_audit_v0_1.csv`.

These files verify whether family and alpha remain identical to the observed model context.

## Required production outputs

At minimum, a successful production run must contain:

- `confirmatory_test_results_v0_1.csv`;
- `confirmatory_dataset_diagnostics_v0_1.csv`;
- `confirmatory_model_diagnostics_v0_1.csv`;
- `confirmatory_permutation_diagnostics_v0_1.csv`;
- `confirmatory_permutation_coefficients_v0_1.csv`;
- `confirmatory_permutation_model_context_audit_v0_1.csv`;
- `confirmatory_loso_results_v0_1.csv`;
- `confirmatory_loso_details_v0_1.csv`;
- `confirmatory_loso_model_context_audit_v0_1.csv`;
- `confirmatory_analysis_metadata_v0_1.json`.

Metadata records the implementation script hash, base-script hash, analysis-specification hash, input/configuration hashes available to the runner, Git commit, package versions, seed, frozen production settings, timestamps, and output-file hashes.

## Validation completed before freeze

The following tests used only synthetic data reproducing known structural properties or the excluded technical-pilot workspace. No confirmatory associations were inspected.

1. Fully supported synthetic dataset: all nine observed models estimable and all nine permutation tests completed.
2. Unsupported contrasts: unsupported tests received raw p-value `1.0` and remained in a Holm family of nine.
3. Constant gaze outcomes: valid zero coefficients and permutation p-values of `1.0` were handled correctly.
4. Rank-deficient design: supported but non-estimable tests were identified as `rank_deficient_design`, assigned raw p-value `1.0`, and retained in the Holm family.
5. Negative-binomial branch: dispersion exceeded `1.5`, positive finite alpha values were selected, and model convergence failure was detected where present.
6. Frozen permutation context: 199 valid permutation fits for tested blink contrasts produced zero family mismatches and zero alpha mismatches.
7. Frozen LOSO context: six LOSO fits for the multiplicity-gated negative-binomial blink test used the identical observed family and alpha.
8. Determinism: two identical fixed-seed runs produced byte-identical hashes for all nine statistical CSV outputs.
9. Atomic output: successful runs promoted a staging directory to the final output path; no staging directory remained after completion.

## Interpretation of implementation changes

The v0.2 and v0.3 entry points correct implementation inconsistencies discovered during pre-registration code audit. They do not introduce new hypotheses, outcomes, contrasts, multiplicity rules, or data-dependent analytical choices. The corrections make the executable implementation conform to the already frozen statistical specification.

## Production command pattern

```powershell
python ".\src\run_confirmatory_analysis_v0_3.py" `
  --input "<validated-confirmatory-input.csv>" `
  --validation-report "<validation-report.csv>" `
  --analysis-spec ".\preregistration\freeze_v0_1\confirmatory_analysis_spec_v0_1.md" `
  --output-dir "<new-empty-output-directory>" `
  --seed 20260722 `
  --permutations 9999 `
  --max-permutation-attempts 999900
```

The production command must not include `--test-mode`.
