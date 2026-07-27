# EyeWink confirmatory analysis specification

**Version:** v0.1
**Status:** Pre-implementation freeze specification
**Study:** Zenodo Study 1
**Confirmatory sample:** 28 baseline recordings from 6 speakers
**Excluded technical pilot:** Subject_1_Take04
**Permutation seed:** 20260722

---

## 1. Purpose

This document defines the deterministic implementation rules for the EyeWink confirmatory statistical analysis.

The implementation must be completed, tested, hashed, committed, and archived before confirmatory-sample content coding, ocular-outcome extraction, or confirmatory association analysis begins.

The implementation must not be modified in response to results from the confirmatory sample.

---

## 2. Confirmatory test family

The confirmatory family contains exactly nine two-sided tests.

### Relative horizontal eye orientation

1. `past` versus `present_general` predicting `gaze_x`;
2. `future_normative` versus `present_general` predicting `gaze_x`;
3. `assumptions_recommendations` versus `real_events` predicting `gaze_x`.

### Relative vertical eye orientation

4. `past` versus `present_general` predicting `gaze_y`;
5. `future_normative` versus `present_general` predicting `gaze_y`;
6. `assumptions_recommendations` versus `real_events` predicting `gaze_y`.

### Blink occurrence

7. `past` versus `present_general` predicting `blink_count`;
8. `future_normative` versus `present_general` predicting `blink_count`;
9. `assumptions_recommendations` versus `real_events` predicting `blink_count`.

All nine tests remain in one global Holm family, including unsupported or non-estimable tests.

---

## 3. Reference categories

The reference category is:

- `present_general` for `past` versus `present_general`;
- `present_general` for `future_normative` versus `present_general`;
- `real_events` for `assumptions_recommendations` versus `real_events`.

The content coefficient therefore represents:

- `past - present_general`;
- `future_normative - present_general`;
- `assumptions_recommendations - real_events`.

Segments outside the two categories relevant to a particular test are excluded from that test.

Segments coded `mixed_unclear` are excluded from the corresponding confirmatory contrast.

---

## 4. Analysis datasets

A separate eligible analysis dataset is constructed for each of the nine tests.

Construction order:

1. restrict to the 28 recordings in the frozen confirmatory manifest;
2. exclude `Subject_1_Take04`;
3. retain only the two content categories relevant to the test;
4. apply outcome-specific eligibility criteria;
5. remove rows with non-finite required model variables;
6. sort rows deterministically by:
   - `recording_id`;
   - `segment_start`;
   - `segment_end`;
   - `segment_id`.

No recording is replaced by another recording outside the frozen manifest.

---

## 5. Support rule

A confirmatory test satisfies the support rule only if both conditions hold.

### Speaker-level support

Within each of at least four of the six speakers, each of the two compared categories must contain at least 10 eligible segments.

### Recording-level support

Each of the two compared categories must occur in at least six recordings.

Support is evaluated after content filtering and outcome-specific quality control for the specific test.

The support rule determines whether the complete test is sufficiently represented. It is not an additional post hoc rule for excluding individual recordings.

If the support rule is not satisfied:

- the test status is `unsupported`;
- the raw confirmatory p-value is set to `1.0`;
- the test remains in the global family of nine tests;
- the test is included in Holm adjustment.

---

## 6. Covariate construction

### 6.1 Speech rate

Segment-level speech rate is measured in words per minute:

`speech_rate = n_words / speech_duration_sec * 60`

The calculation requires:

- finite `n_words`;
- finite and positive `speech_duration_sec`;
- finite resulting `speech_rate`.

### 6.2 Segment duration

For gaze models:

`log_segment_duration = log(segment_duration_sec)`

The calculation requires finite and strictly positive `segment_duration_sec`.

### 6.3 Test-specific standardization

For each confirmatory test, standardization parameters are calculated once from the complete eligible observed dataset for that test.

For `speech_rate`:

`speech_rate_z = (speech_rate - mean_speech_rate) / sd_speech_rate`

For gaze tests:

`log_segment_duration_z = (log_segment_duration - mean_log_duration) / sd_log_duration`

The standard deviation is the population standard deviation with denominator `n`, equivalent to `ddof=0`.

The observed-data means and standard deviations are retained unchanged for every permutation and every leave-one-speaker-out fit for that test.

Covariates are not re-standardized during permutations or leave-one-speaker-out analyses.

If a required standard deviation is finite but equal to zero, the corresponding standardized covariate is set to zero for every row. This is equivalent to treating the constant covariate as having no estimable contribution. The condition is recorded in the model diagnostics.

If a required mean or standard deviation is non-finite, the test is `non_estimable`.

---

## 7. Gaze outcomes

For every valid frame, the horizontal and vertical coordinates from the two valid eyes are combined using their arithmetic mean.

For each eligible transcript segment:

- the uncentered `gaze_x` value is the median of valid combined horizontal frame values assigned to the full target segment;
- the uncentered `gaze_y` value is the median of valid combined vertical frame values assigned to the full target segment.

Each segment-level component is centered by subtracting the recording-level median of the corresponding valid combined frame-level values:

`centered segment gaze = segment median gaze - recording median frame-level gaze`

The centered values are the confirmatory `gaze_x` and `gaze_y` outcomes.

### Primary gaze eligibility

A segment is eligible for a primary gaze test only if:

- nominal segment duration is at least `1.0` second;
- valid two-eye gaze duration is at least `1.0` second;
- valid two-eye gaze coverage is at least `0.70`;
- the relevant centered segment-level gaze value is finite.

No trimming, winsorization, residual-based deletion, or influence-based deletion is performed.

---

## 8. Blink outcome

An accepted blink event is assigned to a transcript segment by event start time using half-open segment intervals:

`[segment_start, segment_end)`

Primary `blink_count` includes only events classified as:

- `single_blink`;
- `blink_cluster_member`.

Primary `blink_count` excludes events classified as:

- `single_blink_candidate`;
- `blink_containing_episode`.

An uncertain blink event does not by itself exclude a segment.

### Primary blink eligibility

A segment is eligible for a primary blink test only if:

- nominal segment duration is at least `1.0` second;
- `blink_observation_duration_sec_all` is finite and at least `1.0` second;
- `blink_count` is finite, nonnegative, integer-valued, and estimable;
- `speech_rate` is finite.

The blink exposure term is:

`offset(log(blink_observation_duration_sec_all))`

---

## 9. Gaze model

For each gaze outcome and each binary content contrast:

`gaze_component ~ content_contrast + speech_rate_z + log_segment_duration_z + recording fixed effects`

where `gaze_component` is `gaze_x` or `gaze_y`.

The model is a pooled segment-level ordinary least-squares regression with recording fixed-effect indicator variables.

The content coefficient is the single confirmatory effect estimate.

Separate recording-specific contrast coefficients are not estimated and are not combined in a second-stage procedure.

No separate between-speaker significance test is performed.

---

## 10. Blink reduced model

For each blink contrast, the reduced Poisson model excludes the content predictor:

`blink_count ~ speech_rate_z + recording fixed effects + offset(log(blink_observation_duration_sec_all))`

The reduced model is fitted once to the observed eligible dataset.

Its purpose is to select the confirmatory count-model family and, when required, estimate the frozen negative-binomial alpha.

The family is not selected using the significance, magnitude, or direction of the content coefficient.

---

## 11. Pearson dispersion

Pearson dispersion is calculated from the observed reduced Poisson model as:

`dispersion = sum((y_i - mu_i)^2 / mu_i) / residual_df`

where:

- `y_i` is the observed blink count;
- `mu_i` is the fitted Poisson mean;
- `residual_df = n_rows - rank(X_reduced)`.

The dispersion calculation is valid only if:

- all fitted means are finite and strictly positive;
- `residual_df > 0`;
- the resulting dispersion is finite and nonnegative.

Decision rule:

- if dispersion is less than or equal to `1.5`, use Poisson;
- if dispersion is greater than `1.5`, use negative binomial.

If the reduced model or dispersion is not estimable, the complete test is `non_estimable`.

---

## 12. Negative-binomial alpha

When Pearson dispersion is greater than `1.5`, alpha is estimated from the observed reduced Poisson model using:

`alpha_raw = sum((y_i - mu_i)^2 - mu_i) / sum(mu_i^2)`

If the denominator is finite and strictly positive:

`alpha = clip(alpha_raw, 0.01, 5.0)`

where `clip` restricts the result to the closed interval from `0.01` to `5.0`.

If the denominator is non-finite or less than or equal to zero, the deterministic fallback value is:

`alpha = 0.1`

Alpha is valid only if the resulting value is finite and strictly positive.

Alpha is estimated once from the observed reduced Poisson model.

The same frozen alpha is used for:

- the observed full negative-binomial model;
- every permutation model for that test;
- every leave-one-speaker-out model for that test.

Alpha is not re-estimated during permutations or leave-one-speaker-out analyses.

---

## 13. Blink full model

For each blink contrast:

`blink_count ~ content_contrast + speech_rate_z + recording fixed effects + offset(log(blink_observation_duration_sec_all))`

The family is the deterministically selected Poisson or negative-binomial family.

The content coefficient is the confirmatory effect estimate and is interpreted on the log-rate scale.

Exponentiating the coefficient gives the corresponding blink rate ratio.

No confirmatory model predicts blink count from gaze orientation.

---

## 14. Model estimability and validity

A model fit is valid only if all applicable conditions hold:

1. fitting finishes without an exception;
2. the design matrix has full column rank;
3. the content predictor contains both levels;
4. the content coefficient exists and is finite;
5. all fitted values are finite;
6. for count models, all fitted means are strictly positive;
7. the fitting procedure reports convergence where convergence status is available;
8. the coefficient is uniquely estimable under the model design.

If the observed full model is invalid:

- test status is `non_estimable`;
- raw confirmatory p-value is `1.0`;
- coefficient and model-dependent diagnostics are stored as missing where appropriate;
- the test remains in the global Holm family.

Warnings, exceptions, rank status, convergence status, and failure reasons must be written to the diagnostic output.

---

## 15. Circular-shift permutation procedure

Confirmatory inference uses two-sided circular-shift permutations within recordings.

For each recording in a test-specific eligible dataset:

1. sort segments by `segment_start`, `segment_end`, and `segment_id`;
2. preserve outcomes, covariates, timestamps, speaker IDs, recording IDs, exposure values, and segment order;
3. circularly shift only the binary `content_contrast` sequence.

Data are never permuted across recordings or speakers.

### Permissible shifts

For a recording containing `n > 1` eligible segments:

- permissible shift values are integers from `1` through `n - 1`;
- zero shift is not permitted.

For a recording containing `n <= 1` eligible segment, its content sequence remains unchanged. Such a recording does not by itself make the complete test non-estimable.

A shift is sampled independently for each eligible recording and each permutation attempt.

The same model family, covariate standardization parameters, offset, recording fixed effects, and negative-binomial alpha used for the observed test are used for every permutation.

---

## 16. Valid permutations

For each permutation attempt:

1. generate the within-recording circular shifts;
2. replace the observed content_contrast values with the shifted values;
3. refit the same full model used for the observed test;
4. extract the permuted content_contrast coefficient.

A permutation is valid only if:

- every recording with more than one eligible segment receives a permissible nonzero shift;
- the permuted content predictor retains both levels globally;
- the full design matrix has full column rank;
- full-model fitting succeeds;
- the model satisfies all validity criteria in Section 14;
- the permuted content coefficient is finite.

Invalid permutation attempts are discarded and do not count toward the required number of valid permutations.

The target is exactly:

`B = 9999 valid permutations per test`

The maximum number of attempted permutations is:

`999900`

If 9999 valid permutations are not obtained before reaching the maximum attempt count:

- test status is `permutation_failure`;
- raw confirmatory p-value is set to `1.0`;
- the test remains in the global Holm family.

The random-number generator is initialized once for the complete confirmatory analysis using:

`seed = 20260722`

Tests and permutations are processed in the fixed deterministic order defined in Section 2.

## 17. Permutation statistic and p-value

For every gaze and blink test, the observed statistic is the content_contrast coefficient from the observed full model.

For every valid permutation, the permutation statistic is the content_contrast coefficient from the corresponding refitted full model.

The two-sided permutation p-value is:

`p = (b + 1) / (B + 1)`

where:

- `B = 9999`;
- `b` is the number of valid permutation coefficients satisfying:

`abs(beta_permuted) >= abs(beta_observed)`

No score statistic, conventional Wald statistic, likelihood-ratio statistic, or asymptotic model p-value is used as the confirmatory permutation statistic.

---

## 18. Global Holm multiplicity correction

The raw permutation p-values from all nine confirmatory tests are adjusted jointly as one fixed family using the Holm step-down procedure.

No separate Holm correction is performed by hypothesis, predictor dimension, or outcome family.

Tests with status:

- `unsupported`;
- `non_estimable`;
- `permutation_failure`;

receive raw p-value `1.0` and remain in the family.

The family-wise threshold is:

`alpha = 0.05`

A test is classified as Holm-significant when:

`Holm-adjusted p <= 0.05`

---

## 19. Leave-one-speaker-out robustness

Leave-one-speaker-out analysis is performed only for tests classified as significant after global Holm correction.

For each such test, fit six additional models, each excluding all recordings belonging to one speaker.

The following quantities remain frozen from the full-sample analysis:

- model family;
- negative-binomial alpha, when applicable;
- covariate means and standard deviations;
- reference-category coding;
- model formula.

A result is robust only if all six leave-one-speaker-out fits:

1. are valid and estimable;
2. have a content coefficient with the same sign as the full-sample coefficient;
3. have an absolute content coefficient at least 50% of the absolute full-sample coefficient.

Formally:

`abs(beta_LOSO) >= 0.5 * abs(beta_full)`

If any required leave-one-speaker-out fit is invalid or non-estimable:

- `robust = false`;
- failure reason is `non_estimable_loso_fit`.

Failure of the robustness rule does not change the Holm-adjusted significance result.

---

## 20. Missing data

No missing-data imputation is performed.

Rows with missing or non-finite variables required for a specific test are ineligible for that test.

Outcome-specific eligibility is applied independently:

- exclusion from a gaze test does not automatically exclude a segment from a blink test;
- exclusion from a blink test does not automatically exclude a segment from a gaze test.

Unresolved content labels remain `mixed_unclear` and are excluded from the corresponding binary contrast.

---

## 21. Timeline-alignment eligibility

A recording is technically alignable only if:

- all parsed annotation onset and offset values are finite;
- no annotation onset is earlier than `-0.05` seconds;
- the maximum annotation offset does not exceed decoded video duration by more than `0.50` seconds;
- all derived segment intervals are ordered and have positive duration.

The decoded video may extend beyond the final annotated event.

Equality between decoded video duration and the final annotation offset is not required.

---

## 22. Deterministic output order

Tests must be written in the fixed order defined in Section 2.

Within diagnostic and result files, rows must use deterministic sorting.

Floating-point outputs must be written with sufficient precision to reproduce reported coefficients and p-values.

The script must record:

- script version;
- input file path and SHA-256;
- configuration path and SHA-256;
- Git commit, when available;
- seed;
- package versions;
- start and finish timestamps;
- eligible row counts;
- speaker and recording support counts;
- model family;
- Pearson dispersion;
- negative-binomial alpha;
- observed coefficient;
- number of attempted permutations;
- number of valid permutations;
- raw permutation p-value;
- Holm-adjusted p-value;
- test status;
- LOSO results and robustness status.

---

## 23. Required output files

The confirmatory script must create at least:

1. `confirmatory_test_results_v0_1.csv`
2. `confirmatory_model_diagnostics_v0_1.csv`
3. `confirmatory_permutation_diagnostics_v0_1.csv`
4. `confirmatory_loso_results_v0_1.csv`
5. `confirmatory_analysis_metadata_v0_1.json`

No output file may overwrite the frozen inputs.

---

## 24. Testing before registration

Before OSF registration, the implementation may be tested only using:

- synthetic datasets;
- explicitly constructed edge-case datasets;
- the excluded technical-pilot recording `Subject_1_Take04`.

Testing must not inspect or process content labels, derived ocular outcomes, or content–ocular associations from the 28 confirmatory recordings.

Tests must include:

- supported and unsupported contrasts;
- estimable and rank-deficient models;
- Poisson and negative-binomial selection;
- zero-variance covariates;
- recordings with fewer than two eligible segments;
- invalid and valid permutation attempts;
- failure to reach 9999 valid permutations under a reduced test configuration;
- Holm correction with p-values equal to 1;
- estimable and non-estimable LOSO fits;
- deterministic repeatability under a fixed seed.

---

## 25. Freeze requirement

The final confirmatory implementation must be:

- completed before confirmatory-sample processing;
- syntax checked;
- tested on permitted non-confirmatory data;
- included in the preregistration freeze manifest;
- assigned a SHA-256 hash;
- committed to Git;
- included in the final preregistration ZIP;
- referenced by exact filename, Git commit, and SHA-256 in the OSF preregistration.

Any later change must be documented as a deviation from the preregistered implementation.
