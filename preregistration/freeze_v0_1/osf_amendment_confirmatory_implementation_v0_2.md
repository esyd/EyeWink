# OSF amendment: confirmatory implementation correction

## Study

Associations between discourse content, relative eye orientation, and blinking in standardized video monologues.

## Amendment timing

This amendment was prepared after technical implementation testing and before inspection of confirmatory content labels, ocular outcomes, content–ocular associations, or confirmatory model results in the intended 28-recording sample.

The only real recording used during pipeline development remained the excluded technical pilot `Subject_1_Take04`. Additional statistical tests used synthetic datasets reproducing already known structural properties of the corpus.

## Reason for amendment

A pre-analysis audit of the executable confirmatory-analysis script identified implementation inconsistencies between the initial code and the already frozen statistical specification. The inconsistencies concerned:

1. treatment of unsupported or non-estimable tests in the global Holm family;
2. preservation of the observed blink-model family and negative-binomial alpha during circular-shift permutations and leave-one-speaker-out analyses;
3. required diagnostic output names and metadata;
4. explicit recording of model warnings and frozen model-context checks;
5. atomic publication of the complete output directory.

These issues were detected before confirmatory analysis. No hypotheses, outcomes, contrasts, eligibility rules, permutation rules, multiplicity rules, or robustness thresholds were changed.

## Frozen correction

The production analysis entry point is now:

- `src/analysis/run_confirmatory_analysis_v0_3.py`.

It uses `src/analysis/run_confirmatory_analysis_v0_2.py` and `src/analysis/run_confirmatory_analysis_v0_1.py` as retained implementation dependencies.

The corrected implementation enforces the following already specified decisions:

- all nine preregistered tests remain in one global Holm family;
- unsupported, non-estimable, or permutation-failed tests enter Holm correction with raw p-value `1.0`;
- each blink test selects Poisson versus negative binomial once from the observed reduced model;
- when negative binomial is selected, alpha is estimated once from the observed reduced model;
- the observed family and alpha are frozen for the observed full model, every permutation fit, and all six LOSO fits;
- covariate standardization is calculated once on the observed eligible test dataset and is not recomputed within permutations or LOSO subsets;
- production execution requires seed `20260722`, `9999` valid permutations, and at most `999900` attempts per estimable test;
- production outputs are written atomically and an existing output directory is not overwritten.

## Validation before confirmatory use

The corrected implementation was tested using synthetic data and the excluded technical-pilot workspace. The tests confirmed:

- correct completion when all nine tests are supported;
- correct retention of unsupported and non-estimable tests in a Holm family of nine with raw p-value `1.0`;
- correct detection of rank-deficient designs and model non-convergence;
- correct selection of the negative-binomial branch when Pearson dispersion exceeded `1.5`;
- zero family or alpha mismatches across tested permutation fits;
- identical observed family and alpha across all six LOSO fits for a multiplicity-gated negative-binomial test;
- byte-identical statistical CSV outputs across repeated fixed-seed runs;
- successful atomic output publication without leftover staging directories.

## Scope of amendment

This amendment documents a correction of the executable implementation so that it conforms to the frozen analysis plan. It does not represent a data-dependent analytical change and does not alter the substantive preregistered design.

The full technical record is provided in:

- `confirmatory_analysis_spec_v0_1.md`;
- `confirmatory_analysis_implementation_freeze_v0_1.md`;
- `confirmatory_input_contract_v0_1.md`.
