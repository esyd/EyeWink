# EyeWink final OSF text synchronization

**Version:** v0.1  
**Status:** Completed before OSF registration and before confirmatory association analysis

## Purpose

This record documents the final synchronization of the preregistration text with the already frozen production implementation.

## Corrections

The v0.10 preregistration text:

1. identifies `src/analysis/run_confirmatory_analysis_v0_6.py` as the production entry point;
2. records the SHA-256 calculated from the actual v0.6 file;
3. removes all remaining wording that promises a second model fit with altered convergence settings;
4. states that convergence failure under the single frozen fitting procedure is treated as non-estimable;
5. describes metadata provenance for runtime dependencies v0.5, v0.4, v0.3, and v0.2.

## Decisions unchanged

No hypothesis, sample rule, outcome definition, contrast, model formula, eligibility rule, support threshold, Poisson/negative-binomial rule, alpha rule, permutation statistic, permutation count, attempt limit, fixed seed, Holm family, or LOSO criterion is changed.

The fixed permutation seed remains `20260722`.

No confirmatory content–ocular association analysis was performed while making this text-only synchronization.
