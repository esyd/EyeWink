# EyeWink repeat-audit correction

**Version:** v0.1  
**Status:** Completed before OSF registration and before confirmatory association analysis

## Findings addressed

A repeat independent audit of preregistration package v0.8 confirmed that the statistical code and automated checks were functioning as intended. It identified two remaining preregistration-text inconsistencies and one metadata-provenance omission:

1. the preregistration text associated the v0.5 production entry point with the SHA-256 of v0.4;
2. one remaining sentence still promised a second fit with stricter convergence settings, although the frozen implementation performs no such refit;
3. v0.5 metadata did not explicitly preserve the path and SHA-256 of runtime dependency v0.2.

## Corrections

The production entry point is advanced to:

`src/analysis/run_confirmatory_analysis_v0_6.py`

v0.6 retains the v0.5 statistical behavior and adds complete metadata provenance for runtime dependencies v0.5, v0.4, v0.3, and v0.2.

The preregistration text is corrected to state that:

- one frozen fitting attempt is used for each model;
- convergence failure under that procedure is treated as non-estimable;
- no second fit with altered iteration limits or convergence tolerances is performed;
- the production-entry-point SHA-256 identifies the actual v0.6 file.

## Decisions unchanged

These corrections do not change:

- the 28-recording confirmatory sample;
- the six speakers;
- exclusion of `Subject_1_Take04`;
- content categories or contrasts;
- gaze or blink outcome definitions;
- two-eye primary gaze requirement;
- category-support rule;
- model formulas or covariates;
- Poisson/negative-binomial decision rule;
- negative-binomial alpha bounds or fallback;
- circular-shift permutation procedure;
- 9,999 valid permutations or 999,900-attempt limit;
- fixed seed `20260722`;
- global Holm correction;
- LOSO gating or robustness criteria.

No confirmatory content–ocular association analysis was performed while making these corrections.
