# Frozen confirmatory sample selection

**Manifest:** `confirmatory_sample_manifest_v0_1.csv`
**Source inventory:** `zenodo_recording_inventory_v0_3.csv`
**Confirmatory recordings:** 28
**Technical pilot excluded:** `Subject_1_Take04`

## Deterministic selection rule

A recording enters the intended confirmatory sample when all conditions hold:

1. `condition == baseline`;
2. `matching_status == matched`;
3. the recording is not `Subject_1_Take04`.

No duration-based selection was applied. The full available recording is intended for analysis.

## Distribution by speaker

- Subject 1: 1
- Subject 2: 4
- Subject 3: 8
- Subject 4: 3
- Subject 5: 7
- Subject 6: 5

## Frozen recording IDs

- `Subject_1_Take03`
- `Subject_2_Take01`
- `Subject_2_Take03`
- `Subject_2_Take04`
- `Subject_2_Take05`
- `Subject_3_Take04`
- `Subject_3_Take07`
- `Subject_3_Take09`
- `Subject_3_Take10`
- `Subject_3_Take11`
- `Subject_3_Take12`
- `Subject_3_Take13`
- `Subject_3_Take14`
- `Subject_4_Take08`
- `Subject_4_Take09`
- `Subject_4_Take10`
- `Subject_5_Take01`
- `Subject_5_Take02`
- `Subject_5_Take03`
- `Subject_5_Take08`
- `Subject_5_Take09`
- `Subject_5_Take10`
- `Subject_5_Take11`
- `Subject_6_Take07`
- `Subject_6_Take08`
- `Subject_6_Take09`
- `Subject_6_Take10`
- `Subject_6_Take11`

## Timeline alignment rule

A recording passes the deterministic timeline check when:

- all parsed annotation onset and offset values are finite;
- no annotation onset is earlier than `-0.05 s`;
- the maximum annotation offset does not exceed decoded video duration by
  more than `0.50 s`;
- segment intervals remain ordered and have positive duration.

The decoded video may extend beyond the final annotated event because trailing
unannotated time does not imply misalignment. Therefore, absolute equality
between video duration and final annotation offset is not required.

A recording that fails this rule is excluded as technically non-alignable. The
rule is applied without inspecting content categories or ocular outcomes.
