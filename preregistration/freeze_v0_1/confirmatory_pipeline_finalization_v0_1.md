# EyeWink confirmatory pipeline finalization

**Version:** v0.1  
**Status:** Repository-side implementation and package-generation checks completed before confirmatory association analysis

## Completed updates

The following implementation corrections have been completed:

- automated finalizer updated to `src/transcript/finalize_content_codes_automated_v0_2.py`;
- confirmatory input preparation updated to `src/analysis/prepare_confirmatory_input_v0_3.py`;
- confirmatory input validation updated to `src/analysis/validate_confirmatory_input_v0_3.py`;
- confirmatory statistical entry point updated to `src/analysis/run_confirmatory_analysis_v0_4.py`;
- machine test identifiers aligned with OSF tests 1 through 9 without changing the frozen execution order or random-number-generator consumption order;
- finalization provenance and overwrite protection enforced;
- validator-report compatibility corrected;
- required gaze-validity and provenance columns enforced at analysis entry.

## Automated verification

The final correction branch passed both GitHub Actions workflows:

1. `Confirmatory audit tests`
   - Python compilation passed;
   - five compatibility regression tests passed;
   - the synthetic excluded-pilot end-to-end finalizer/preparer/validator test passed.

2. `Build preregistration v0.7 package`
   - preregistration v0.7 generation passed;
   - input contract v0.5 generation passed;
   - content-coding freeze v0.6 generation passed;
   - package manifest generation passed;
   - ZIP generation and verification passed;
   - the generated preregistration text contains the v0.4 analysis entry point and corrected automated-only implementation paths;
   - superseded entry-point and approval wording checks passed.

## Confirmatory-analysis status

No confirmatory content–ocular association model, circular-shift permutation test, Holm correction, or leave-one-speaker-out analysis was run while making or verifying these corrections.

The frozen ocular definitions, content categories, contrasts, statistical models, support rule, permutation procedure, seed `20260722`, global Holm family, and LOSO criteria were not changed.

## Remaining external action

The generated package SHA-256 must be copied to the OSF record together with the generated v0.7 preregistration text before OSF timestamping. Confirmatory association analysis must not begin before that timestamp.
