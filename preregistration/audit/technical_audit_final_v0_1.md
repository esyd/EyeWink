# EyeWink Final Technical Audit v0.1

## Scope

This audit records the final technical integrity check of the EyeWink confirmatory workflow after completion of confirmatory processing and statistical analysis. The purpose is to verify that the production analysis can be traced to the frozen preregistered implementation and that post-freeze activity did not alter the confirmatory analytical logic.

## Frozen reference

- Repository: `esyd/EyeWink`
- Branch used for the confirmatory workflow: `main`
- Frozen Git commit: `cde5a25778c24de9950e0ff50db4811739b40d8b`
- Confirmatory sample: 28 recordings
- Confirmatory dataset after processing and validation: 1,441 transcript segments from 28 recordings and 6 speakers

## Repository integrity

The current `main` branch was compared with the frozen commit and was identical: no committed changes were present after the frozen commit.

Local Git checks showed no modified tracked files:

- `git status --short` showed only two untracked utility scripts.
- `git diff --name-status` was empty.
- `git diff --stat` was empty.

The two untracked files were:

- `check_frozen_hashes.py`
- `run_overnight_raw_ocular_queue_v0_4.ps1`

These were reviewed as post-freeze utilities rather than changes to the frozen confirmatory implementation.

## Hash integrity and line-ending normalization

A local hash check initially reported 31 SHA256 mismatches among frozen text files. Git, however, reported no tracked content changes.

A direct test on `src/ocular/analyze_gaze_blinks_cli_v0_5.py` showed that the raw Windows checkout hash differed from the frozen hash because of CRLF line endings. After normalizing CRLF to LF, the SHA256 exactly matched the Git blob and the expected frozen hash.

Therefore, the observed filesystem hash mismatches were attributed to Windows CRLF/LF normalization rather than content modification.

## Python environment

An accidental execution of:

`pip install -r requirements.txt`

was investigated.

The environment remained consistent with the archived environment record:

- Python version: 3.12.10
- current `pip freeze`: identical to `python_pip_freeze.txt`

No environment change relevant to the confirmatory analysis was detected.

## Post-freeze orchestration utility

`run_overnight_raw_ocular_queue_v0_4.ps1` was reviewed.

The wrapper invoked the frozen ocular extractor:

`src/ocular/analyze_gaze_blinks_cli_v0_5.py`

with the frozen confirmatory parameters, including:

- parent EAR threshold = 0.2
- minimum parent blink frames = 2
- minimum EAR for gaze = 0.15
- minimum eye width = 2.0 px
- minimum eye aperture = 1.0 px
- gaze x bounds = [0.0, 1.0]
- gaze y bounds = [0.0, 1.0]
- minimum valid eyes = 2

The wrapper added operational functionality only: batch execution, file-existence checks, logging, Windows sleep prevention, output verification, optional forced rerun, and summary generation.

It was classified as an allowed post-freeze orchestration utility and not as a modification of confirmatory analytical logic.

## Ocular output completeness

All 28 confirmatory recordings contained:

- `frame_metrics_v0_5.csv`
- `parent_blink_candidates_v0_5.csv`

All recordings also had downstream confirmatory processing products.

For `Subject_1_Take03` and `Subject_2_Take01`, the standalone raw-extraction metadata file `ocular_extraction_metadata_v0_5.json` was not present. However, both recordings had the raw ocular outputs and the downstream frozen processing products, including alignment, refined blink events, and segment-level features.

This was classified as a minor provenance-recording gap rather than a missing analysis output or methodological deviation.

## Final production analysis metadata

The final production run metadata recorded:

- analysis script version: `run_confirmatory_analysis_v0_6`
- frozen Git commit: `cde5a25778c24de9950e0ff50db4811739b40d8b`
- frozen analysis specification SHA256: `BA52592FB3EBD0571842B1DFAA7A8BA8A46C864F13DB626384327C8DD7668C3A`
- validated frozen manifest SHA256: `BDF9CD504321A8FA2CF3EE2E0528D5D29883DECD771739C36FDD5D32F60A4E22`
- validated normalized input SHA256: `3ED9727F7C04DE5CF884DE3B2107AF9F102AB22F0404322CA1042E07066A67A2`
- validation report SHA256: `6AF1EBC00ED0DED6686FE376420AA1969B4F828065950EE97B9B103803DB778F`
- randomization seed: `20260722`
- permutations: `9999`
- maximum permutation attempts: `999900`
- Holm family size: `9`
- `test_mode = false`
- `dataset_diagnostics_only = false`

The metadata also stored SHA256 hashes for the implementation scripts, runtime dependencies, validated input, validation report, and all final analysis output files.

The production metadata contained all nine preregistered confirmatory test definitions across:

- `gaze_x`
- `gaze_y`
- refined blink count

with the three registered contrasts:

- `past` vs `present_general`
- `future_normative` vs `present_general`
- `assumptions_recommendations` vs `real_events`

## Software provenance

The final production metadata recorded:

- NumPy 2.4.2
- pandas 3.0.1
- patsy 1.0.2
- SciPy 1.17.1
- statsmodels 0.14.6

Runtime dependency hashes were also retained.

## Audit conclusion

**Final technical audit status: PASS.**

The confirmatory analysis was executed from the frozen Git commit and validated frozen sample manifest, using the preregistered randomization seed, permutation count, nine-test Holm family, validated input dataset, and non-test production mode.

No tracked post-freeze code or configuration changes were detected. Apparent SHA256 mismatches in the Windows working tree were attributable to CRLF/LF line-ending normalization rather than content changes.

The only identified documentation/provenance limitation was the absence of standalone raw-extraction metadata JSON files for two early recordings (`Subject_1_Take03` and `Subject_2_Take01`). Because the corresponding raw ocular outputs and all downstream frozen processing products were present, this was classified as a minor provenance gap and not as a methodological deviation.

No technical finding from this audit was identified that would invalidate the confirmatory analysis.
