# OSF Secondary-Data Preregistration
## Associations between discourse content, relative eye orientation, and blinking in standardized video monologues

**Version:** v0.6
**Status:** Revised submission version. The statistical plan, ocular technical plan, intended 28-recording sample, timeline-alignment rule, automated-only content-coding implementation, and permutation seed are frozen. Exact environment and file hashes will be captured in the final preregistration package generated immediately before OSF resubmission.

---

## 1. Study aim

This study will test whether predefined discourse-content categories are associated with within-recording variation in:

1. video-derived two-dimensional relative eye orientation; and
2. blink intensity.

The study is an empirical proof-of-concept for a reproducible multimodal analysis pipeline. It is not designed to estimate population-level between-person effects or to provide formal criterion validation against expert manual coding.

---

## 2. Prior access to the dataset

The public dataset was accessed before registration.

Before registration, the researchers inspected:

- dataset and directory structure;
- recording identifiers and condition suffixes;
- numbers of speakers and recordings;
- availability of video and speech-event annotation files;
- recording and annotation durations;
- transcript-event structure;
- deterministic transcript-segmentation counts;
- technical pipeline output for one excluded pilot recording;
- automated content-category counts for one production recording.

`Subject_1_Take04` was used for technical pipeline development and will be excluded from all confirmatory analyses.

Before final submission of this preregistration, automated content-category counts were inspected for one production recording. No manual content labels were assigned, and no confirmatory ocular-content associations, confirmatory regression models, permutation tests, Holm-adjusted results, or leave-one-speaker-out results were examined.

Before registration, the researchers had not inspected in the confirmatory sample:

- confirmatory gaze outcomes in relation to content categories;
- confirmatory blink outcomes in relation to content categories;
- content–gaze or content–blink associations;
- confirmatory model results;
- permutation p-values;
- Holm-adjusted results;
- leave-one-speaker-out robustness results.

Synthetic datasets reproducing only already known structural features of the corpus were used to evaluate statistical decision rules. No real confirmatory content–ocular associations were used in those simulations.

---

## 3. Confirmatory sample

The intended confirmatory sample is frozen in
`confirmatory_sample_manifest_v0_1.csv`, generated deterministically from
`zenodo_recording_inventory_v0_3.csv`.

The manifest contains 28 baseline recordings from six speakers:

- Subject 1: 1 recording;
- Subject 2: 4 recordings;
- Subject 3: 8 recordings;
- Subject 4: 3 recordings;
- Subject 5: 7 recordings;
- Subject 6: 5 recordings.

The selection rule is:

1. `condition == baseline`;
2. `matching_status == matched`;
3. `recording_id != Subject_1_Take04`.

`Subject_1_Take04` is excluded because it was used as the technical pilot.
No duration-based selection was applied. The full available recording is
intended for analysis.

### Inclusion

A recording will be included if:

1. it is a baseline recording;
2. its video and speech-event annotation files are available;
3. the video can be decoded;
4. the video and annotation timelines can be aligned within the preregistered tolerance;
5. the recording passes preregistered landmark and valid-observation QC;
6. it was not used for pipeline development.

### Exclusion

A recording will be excluded only for:

- missing or corrupted required files;
- decoding failure;
- irreconcilable video–annotation timing;
- failure of preregistered technical QC;
- prior use for pipeline development.

Recording duration will not be an exclusion criterion. The full available duration of each included recording will be analyzed.

### Timeline-alignment rule

A recording is technically alignable when:

1. all parsed annotation onset and offset values are finite;
2. no annotation onset is earlier than `-0.05 s`;
3. the maximum annotation offset does not exceed decoded video duration by more than `0.50 s`;
4. derived segment intervals are ordered and have positive duration.

The decoded video may extend beyond the final annotated event. Therefore, absolute equality between video duration and final annotation offset is not required.

A recording failing this deterministic rule is excluded as technically non-alignable. This decision is made without inspecting discourse-content categories or ocular outcomes.

---

## 4. Unit of analysis

The observational unit is a transcript-derived speech segment.

Segments are nested within recordings, and recordings are nested within speakers. Segment-level observations will not be interpreted as independent participants.

The primary estimand is a pooled within-recording association. The six speakers will not be compared as independent groups.

---

## 5. Content predictors

### Temporal orientation

- `past`
- `present_general`
- `future_normative`
- `mixed_unclear`

`mixed_unclear` will be excluded from confirmatory contrasts and retained for descriptive and exploratory analyses.

The confirmatory temporal contrasts are:

- `past` versus `present_general`;
- `future_normative` versus `present_general`.

### Discourse modality

- `real_events`
- `assumptions_recommendations`
- `mixed_unclear`

The confirmatory modality contrast is:

- `assumptions_recommendations` versus `real_events`.

`mixed_unclear` will be excluded from the confirmatory modality contrast and retained for descriptive and exploratory analyses.

### Frozen automated-only content-coding implementation

The confirmatory content-coding implementation is frozen as follows:

- German transcript segmentation: `src/transcript/convert_unscripted_events_to_segments_v0_6.py`, invoked with the explicit argument `--language de`;
- German coding rules: `config/coding_rules_de_v0_3.yaml`, internal version `0.3.0`, SHA-256 `F3F5140C5D0E2959663C7EB377A697AE65400C370A7A9449088C663C26C5F564`;
- transcript classifier: `src/transcript/transcript_classifier_v0_3.py`, SHA-256 `ABA7A6EC0EF15C9E2DB9ADAF1CE6FB33E464CF701B4A5AEC09BB576867BBE271`;
- linguistic summary utility: `src/transcript/stats_linguistic_features_v0_3.py`, SHA-256 `811BF80CF8724DA3112584EDEACAE592C964CE75B1955302AABE21F8CF0E696B`;
- content/feature join utility: `src/transcript/merge_segment_features_with_content_codes_v0_2.py`, SHA-256 `1A88A88BDF987AA92384AEE4355D9E50405D0E38126099F8583058CDCCF7F315`;
- automated content finalizer: `src/transcript/finalize_content_codes_automated_v0_1.py`, SHA-256 `A26F0D9B9ADD3CE5B696B32B4556005435152968A3D8AE6D479E558517F44732`;
- confirmatory input preparation: `src/analysis/prepare_confirmatory_input_v0_2.py`, SHA-256 `3ECA03A92E00CB68C0602C57BC03FC076D26312003CB899BF27962532DEB4F0F`;
- confirmatory input validation: `src/analysis/validate_confirmatory_input_v0_2.py`, SHA-256 `35BC2A6BD8EB1D23DA1B82AABA03D480CFB1956FC6FFE4B5EF1B22D32E4C258C`;
- preparation runtime dependency: `src/analysis/prepare_confirmatory_input_v0_1.py`, SHA-256 `6AEF2D12099526D3B1346A890A31D07529C8434A8ABC4610C6A29A3B99F86CC7`;
- validation runtime dependency: `src/analysis/validate_confirmatory_input_v0_1.py`, SHA-256 `28435419B21ADC4B676B0D4476081030F9AB225DF699A8CFBDEC7D82C890B65B`.

The classifier will be applied to transcript-only inputs. No manual review or manual relabeling will be performed for confirmatory content coding. For every segment:

- `temporal_orientation_pred` will be copied without modification to `temporal_orientation_final`;
- `modality_pred` will be copied without modification to `modality_final`.

The fields `needs_review`, confidence values, matched-rule identifiers, coding notes, review reasons, and other classifier diagnostics will be preserved only as audit information. They will not trigger manual intervention and will not alter confirmatory labels.

`mixed_unclear` remains a valid final category. It is retained in the data but excluded from the three named confirmatory contrasts.

The automated finalizer and downstream validator operate fail-closed. Finalization or validation fails if:

- required keys are missing or duplicated;
- prediction labels are invalid;
- `needs_review` cannot be parsed as a Boolean audit field;
- `temporal_orientation_final` differs from `temporal_orientation_pred`;
- `modality_final` differs from `modality_pred`.

Confirmatory predictors will be read exclusively from `temporal_orientation_final` and `modality_final`, after successful automated inheritance validation. The frozen classifier, rules, and category system will not be modified during confirmatory processing.

The implementation change from manual review to automated inheritance was made before final preregistration submission because qualified manual coders were not available. The change does not alter the category definitions, contrasts, ocular pipeline, eligibility criteria, statistical models, permutation procedure, multiplicity correction, or robustness rules.

The current integrated freeze specifications and the implementation audit trail are stored in:

- `content_coding_freeze_v0_5.md`;
- `confirmatory_input_contract_v0_4.md`;

- `osf_amendment_remove_manual_review_v0_1.md`;
- `amendment_automated_content_implementation_freeze_v0_1.md`;
- `amendment_automated_content_pipeline_test_record_v0_1.md`;
- `amendment_package_manifest_v0_1.csv`.

---

## 6. Outcomes and technical operationalization

### 6.1 Relative eye orientation

The primary gaze outcomes are:

- normalized horizontal iris position, `gaze_x`;
- normalized vertical iris position, `gaze_y`.

These variables represent relative eye-in-head orientation in image coordinates. They are not interpreted as calibrated absolute three-dimensional gaze direction or as anatomical left/right without reference to image orientation.

Frame-level processing and QC are frozen as follows:

1. every source-video frame is processed;
2. normalized horizontal and vertical iris positions are calculated separately for each eye;
3. per-eye QC is applied before eye combination;
4. a primary gaze frame requires both eyes to be valid;
5. per-eye validity requires:
   - EAR at least `0.15`;
   - eye width at least `2.0 px`;
   - vertical eye aperture at least `1.0 px`;
   - normalized horizontal and vertical coordinates within `[0, 1]`;
6. the two valid per-eye coordinates are combined by arithmetic mean.

For each target segment, primary `gaze_x` and `gaze_y` are the medians across valid two-eye frame-level values in the full half-open segment interval `[start, end)`. Each segment value is centered by subtracting the recording median across all valid frame-level combined values.

A segment is eligible for a primary gaze analysis only when:

- nominal segment duration is at least `1.0 s`;
- valid two-eye gaze duration is at least `1.0 s`;
- valid two-eye gaze coverage is at least `70%`;
- both segment-level medians are finite.

Allowing one valid eye is a sensitivity analysis. Planar angle, eccentricity, categorical direction, and head pose are exploratory or sensitivity outcomes.

### 6.2 Blink intensity

The primary blink outcome is the count of accepted refined blink events assigned to each target segment.

A parent candidate is defined as mean bilateral EAR below `0.20` for at least two consecutive full-rate frames. Frozen refinement parameters are:

- local baseline context: `0.60 s` before and after;
- search padding: `0.12 s`;
- closing threshold: `0.78 × local baseline`;
- reopening threshold: `0.88 × local baseline`;
- minimum refined duration: `0.06 s`;
- maximum single-blink duration: `0.50 s`;
- cluster gap: `0.25 s`;
- minimum valid frames for refinement: `5`;
- minimum local baseline EAR: `0.08`;
- maximum frame-gap multiplier: `1.75`;
- deduplication tolerance: `0.04 s`;
- deduplication overlap fraction: `0.80`.

The primary accepted event types are:

- `single_blink`;
- `blink_cluster_member`.

`single_blink_candidate` and `blink_containing_episode` are excluded from the primary count and retained for descriptive or sensitivity analyses.

Events are assigned by event start time to half-open segment intervals `[start, end)`.

A segment is eligible for a primary blink analysis only when:

- nominal segment duration is at least `1.0 s`;
- valid blink-observation duration is at least `1.0 s`;
- the primary count is nonnegative and estimable.

The exposure is:

`offset(log(blink_observation_duration_sec_all))`

Gaze and blink eligibility are evaluated separately. A segment is not excluded from the blink dataset merely because gaze tracking is inadequate or because an uncertain event is present.

---

## 7. Confirmatory hypotheses

### H1: Content and relative eye orientation

Temporal orientation and discourse modality are associated with within-recording variation in video-derived two-dimensional relative eye orientation.

### H2: Content and blink intensity

Temporal orientation and discourse modality are associated with within-recording variation in blink intensity.

No confirmatory hypothesis models blink intensity as a function of eye orientation.

---

## 8. Fixed confirmatory test set

Nine confirmatory tests are defined.

### H1 tests

1. `past` versus `present_general` predicting `gaze_x`;
2. `past` versus `present_general` predicting `gaze_y`;
3. `future_normative` versus `present_general` predicting `gaze_x`;
4. `future_normative` versus `present_general` predicting `gaze_y`;
5. `assumptions_recommendations` versus `real_events` predicting `gaze_x`;
6. `assumptions_recommendations` versus `real_events` predicting `gaze_y`.

### H2 tests

7. `past` versus `present_general` predicting blink count;
8. `future_normative` versus `present_general` predicting blink count;
9. `assumptions_recommendations` versus `real_events` predicting blink count.

---

## 9. Category-support decision rule

A confirmatory contrast is estimable for a given outcome dataset only if:

1. each compared category has at least 10 eligible segments within each of at least 4 of the 6 speakers; and
2. each compared category occurs in at least 6 recordings.

The rule is applied after outcome-specific QC.

If the rule fails:

- the contrast is declared confirmatorily not estimable;
- categories are not merged;
- the test is assigned `p = 1` in the fixed multiplicity family;
- frequencies and descriptive estimates may be reported;
- any further analysis is explicitly exploratory.

---

## 10. Gaze model

For each binary content contrast and each gaze component:

`gaze_component ~ content_contrast + speech_rate_z + log_segment_duration_z + recording fixed effects`

The content coefficient is the effect estimate.

Recording fixed effects control stable speaker- and recording-specific baseline differences. No separate between-speaker significance test will be performed.

---

## 11. Blink model and distribution decision

For each binary content contrast:

`blink_count ~ content_contrast + speech_rate_z + recording fixed effects + offset(log(blink_observation_duration_sec_all))`

The distribution is selected deterministically from the reduced model without the content predictor:

1. fit a Poisson reduced model;
2. calculate Pearson dispersion;
3. if dispersion is `≤ 1.5`, retain Poisson;
4. if dispersion is `> 1.5`, use negative binomial;
5. estimate negative-binomial alpha using the frozen moment-based procedure implemented in the analysis code.

The model family will not be selected based on the significance or direction of the content coefficient.

---

## 12. Temporal dependence and permutation inference

Confirmatory p-values will use two-sided circular-shift permutation tests within recordings.

For each permutation, the category sequence will be circularly shifted independently within each recording. Data will never be permuted across recordings or speakers.

The procedure preserves category clustering and the temporal structure of the ocular outcomes better than unrestricted segment permutation.

The actual analysis will use:

- 9999 valid permutations per test;
- a maximum of 999900 attempted permutations per test;
- the preregistered random seed `20260722`;
- `p = (b + 1) / (B + 1)`.

The absolute observed statistic will be compared with the absolute permutation statistics. If the required number of valid permutations cannot be obtained within the attempt limit, the test will be classified as permutation-failed and assigned raw `p = 1`.

---

## 13. Multiple testing

Holm correction will be applied simultaneously to all nine confirmatory tests at familywise alpha `0.05`.

The family always contains nine tests. A test that fails the category-support rule, cannot be estimated under the frozen model, or fails the frozen permutation procedure receives raw `p = 1`.

Raw p-values, Holm-adjusted p-values, coefficients, and uncertainty estimates will all be reported.

---

## 14. Cross-speaker robustness

For every Holm-significant test, the model will be repeated six times, each time excluding one speaker.

A result is labeled **cross-speaker robust** only if:

1. all six leave-one-speaker-out fits are valid;
2. the coefficient has the same sign in all six models; and
3. every leave-one-speaker-out absolute coefficient is at least 50% of the full-sample absolute coefficient.

This rule is a robustness classification, not an additional significance test.

Interpretation:

- Holm-significant and robustness rule passed: association detected in the corpus and robust to exclusion of any single speaker;
- Holm-significant and robustness rule failed: association detected in the corpus, but cross-speaker robustness is limited;
- Holm non-significant: no confirmatory evidence of association.

Failure of the robustness rule will not be interpreted as evidence that the corpus-level coefficient equals zero.

---

## 15. Model failure

The frozen model will first be refitted with stricter numerical convergence settings without altering its variables.

If rank deficiency, non-identifiability, or persistent convergence failure remains:

- the test will be classified as not estimable;
- its confirmatory raw p-value will be set to `1`;
- descriptive results may be reported;
- no alternative model will be selected because it produces a more favorable result.

---

## 16. Exploratory analyses

Exploratory analyses may include:

- planar 0–360° relative eye-displacement angle;
- gaze eccentricity;
- eight-direction categorical eye orientation;
- head yaw, pitch, and roll;
- associations between eye orientation and blinking;
- temporal-orientation by modality interactions;
- speaker-specific coefficients;
- contrasts that fail the support rule;
- non-baseline recording conditions;
- alternative normalization or segmentation methods.

All exploratory results will be clearly separated from confirmatory results.

---

## 17. Interpretation limits

The study can support statements about associations observed in this standardized corpus.

It cannot establish:

- population-level generality;
- causal effects of discourse content;
- calibrated absolute three-dimensional gaze;
- formal validation against expert manual ocular coding;
- formal criterion validity of the automated content classifier against qualified human coders.

---

## 18. Processing order after registration

After the registration timestamp:

1. archive the frozen sample manifest, code, configurations, environment, and file hashes;
2. run the frozen transcript segmentation and content classifier;
3. finalize automated content labels by exact prediction inheritance;
4. validate automated inheritance and audit fields;
5. process gaze and blink outcomes;
6. apply preregistered recording- and segment-level QC;
7. merge content and ocular measures;
8. apply the outcome-specific category-support rule;
9. execute the nine confirmatory tests;
10. apply global Holm correction;
11. run leave-one-speaker-out robustness checks for significant results;
12. freeze confirmatory outputs;
13. conduct exploratory analyses.

No confirmatory association analysis will be run before the revised registration is submitted and approved.

---

## 19. Technical-pilot result and final pre-submission status

The ocular operationalization was finalized using only the excluded technical pilot `Subject_1_Take04`.

The final two-eye check retained:

- 7,977/9,771 valid two-eye gaze frames (`81.640%`);
- 55/58 segments for primary gaze analyses (`94.8%`);
- 57/58 segments for primary blink analyses (`98.3%`);
- 55/58 segments for joint exploratory analyses (`94.8%`).

The excluded technical pilot was also used to develop and test the transcript-content coding workflow and to run diagnostic content–ocular comparisons. These pilot-only comparisons included descriptive group summaries, diagnostic statistical tests, and effect-size calculations. They were used solely for pipeline development and technical decision-making; the pilot recording is excluded from the confirmatory sample.

For one production recording, deterministic transcript segments, automated content predictions, review flags, and automated category counts were inspected while testing the processing workflow. No manual labels were assigned, and no confirmatory ocular-content associations or confirmatory inferential results were inspected.

The intended sample, ocular operationalization, statistical plan, automated-only coding rule, and timeline rule are now frozen.

Immediately before OSF resubmission, the finalizer will capture the active virtual environment, Python and package versions, operating-system information, Git branch and commit, Git status, and SHA-256 hashes for the frozen scripts, configuration, model, coding files, and preregistration records.

These records will be stored in:

- `environment_summary.txt`;
- `python_platform.txt`;
- `python_pip_freeze.txt`;
- `git_status.txt`;
- a new versioned preregistration freeze manifest;
- `frozen_files_sha256.csv`;
- `freeze_metadata.json`.

The frozen transcript classifier is `src/transcript/transcript_classifier_v0_3.py`; the frozen German rule file is `config/coding_rules_de_v0_3.yaml`; the automated-only finalizer is `src/transcript/finalize_content_codes_automated_v0_1.py`; the confirmatory input preparation script is `src/analysis/prepare_confirmatory_input_v0_2.py`; the confirmatory input validator is `src/analysis/validate_confirmatory_input_v0_2.py`; and the permutation seed is `20260722`.

No confirmatory content–ocular associations, confirmatory regression models, permutation tests, Holm-adjusted results, or leave-one-speaker-out results will be inspected before the revised registration is submitted and approved.
