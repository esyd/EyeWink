# EyeWink Fable-audit correction record

**Version:** v0.1  
**Status:** Pre-analysis implementation and documentation correction

## Scope

This record addresses implementation and documentation issues identified in an independent Fable audit after the automated-only pipeline correction. No confirmatory content–ocular association model, permutation test, Holm correction, or leave-one-speaker-out analysis was run while making these changes.

## Corrections

1. The production confirmatory entry point is advanced to `src/analysis/run_confirmatory_analysis_v0_5.py`.
2. Fallback paths for invalid permutation fits and invalid or zero-coefficient LOSO fits call saved v0.2 implementations rather than patched v0.3 functions, eliminating latent self-recursion.
3. Analysis metadata records the v0.5 script path and SHA-256 and separately records v0.4 and v0.3 runtime dependencies.
4. The frozen ocular configuration is checked at startup and must state `primary_required_valid_eyes = 2` and arithmetic-mean combination of the two valid eyes.
5. Primary gaze eligibility requires both centered segment-level gaze components to be finite, even when a single component is the outcome of the current test.
6. The preregistration no longer promises an unimplemented second model fit with stricter numerical convergence settings. A non-converged frozen model remains non-estimable under the fail-closed rule.
7. The frozen negative-binomial alpha implementation is documented as a moment estimate bounded to `[0.01, 5.0]`, with fallback `alpha = 0.1` when the frozen estimator's denominator is invalid.
8. Circular shifts are documented as non-identity shifts selected from `1, ..., n-1` for recordings with at least two eligible rows. A recording with one eligible row is unchanged.

## Two-eye verification

The frozen file `preregistration/freeze_v0_1/ocular_pipeline_config_frozen_v0_1.json` specifies:

- `primary_required_valid_eyes = 2`;
- `primary_eye_combination = arithmetic mean of left and right normalized coordinates when both eyes are valid`.

The general CLI default of one valid eye is not the frozen primary definition. One-eye-or-two-eye processing remains a sensitivity analysis only.

## Decisions unchanged

The following remain unchanged:

- the 28-recording confirmatory sample;
- exclusion of `Subject_1_Take04`;
- content categories and three contrasts;
- definitions of `gaze_x`, `gaze_y`, and `blink_count`;
- recording fixed effects and covariates;
- support rule;
- Poisson versus negative-binomial threshold;
- moment-based negative-binomial alpha procedure;
- circular-shift permutation principle;
- fixed seed `20260722`;
- 9,999 valid permutations and 999,900-attempt limit;
- global Holm family of nine tests;
- LOSO gating and robustness criteria.
