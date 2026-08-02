# EyeWink automated-only content-coding amendment: implementation freeze v0.1

## Purpose

This record freezes the implementation files used to operationalize the OSF amendment that removes manual review from confirmatory transcript content coding.

Under this amendment:

- `temporal_orientation_pred` is inherited without modification as `temporal_orientation_final`;
- `modality_pred` is inherited without modification as `modality_final`;
- `needs_review`, confidence fields, diagnostics, and other classifier outputs are retained only for audit purposes;
- no manual content labels are introduced;
- `mixed_unclear` remains a valid final category but remains outside the named confirmatory contrasts;
- the frozen classifier and coding rules remain unchanged;
- the frozen ocular pipeline and confirmatory statistical plan remain unchanged.

## Frozen implementation files

| Role | Repository path | SHA-256 |
|---|---|---|
| Automated content finalization | `src/transcript/finalize_content_codes_automated_v0_1.py` | `A26F0D9B9ADD3CE5B696B32B4556005435152968A3D8AE6D479E558517F44732` |
| Confirmatory-input preparation | `src/analysis/prepare_confirmatory_input_v0_2.py` | `3ECA03A92E00CB68C0602C57BC03FC076D26312003CB899BF27962532DEB4F0F` |
| Confirmatory-input validation | `src/analysis/validate_confirmatory_input_v0_2.py` | `35BC2A6BD8EB1D23DA1B82AABA03D480CFB1956FC6FFE4B5EF1B22D32E4C258C` |
| Amendment pipeline test record | `preregistration/freeze_v0_1/amendment_automated_content_pipeline_test_record_v0_1.md` | `4E7D725EACDBCE9C148BE92DB2D4DCF3F28663637043061D82D9D670F858BA1E` |

## Verification status

The frozen implementation has been checked locally as follows:

1. Python syntax compilation succeeded for the new preparation and validation scripts.
2. Command-line help completed successfully for both scripts.
3. The preparation script completed a positive excluded-pilot test on `Subject_1_Take04` with 58 ocular rows, 58 coding rows, and 58 output rows.
4. The validator completed a positive excluded-pilot test with 58 rows, 13 `needs_review=True` audit rows, 55 gaze-eligible rows, and 57 blink-eligible rows.
5. A deliberately altered `temporal_orientation_final` value produced a fail-closed validation error.
6. The failed validation created neither a validation report nor a normalized output.

Detailed test evidence is recorded in `amendment_automated_content_pipeline_test_record_v0_1.md`.

## Scope boundary

This implementation freeze modifies only the content-code finalization and input-contract enforcement required by the amendment. It does not alter:

- the confirmatory sample;
- recording or speaker identifiers;
- transcript segmentation;
- the frozen temporal or modality category definitions;
- the classifier or coding-rule versions;
- ocular outcome construction;
- gaze or blink eligibility rules;
- confirmatory contrasts;
- regression specifications;
- permutation procedures;
- multiplicity correction;
- LOSO robustness criteria;
- the permutation seed.

## Operational rule

Production processing must use the exact files and hashes listed above, or a later explicitly documented amendment freeze. Historical frozen scripts remain preserved and must not be silently edited or substituted.
