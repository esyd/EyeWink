from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


SCRIPT_VERSION = "validate_confirmatory_input_v0_1"

EXCLUDED_PILOT_RECORDING = "Subject_1_Take04"

ALLOWED_SPEAKERS = {
    "Subject_1",
    "Subject_2",
    "Subject_3",
    "Subject_4",
    "Subject_5",
    "Subject_6",
}

ALLOWED_TEMPORAL = {
    "past",
    "present_general",
    "future_normative",
    "mixed_unclear",
}

ALLOWED_MODALITY = {
    "real_events",
    "assumptions_recommendations",
    "mixed_unclear",
}

ALLOWED_MANUAL_CONTEXT = {
    "context_not_used",
    "context_used",
}

REQUIRED_COLUMNS = [
    "speaker_id",
    "recording_id",
    "segment_id",
    "t_start",
    "t_end",
    "text",
    "n_words",
    "segment_duration_sec",
    "speech_duration_sec",
    "speech_rate_words_per_min",
    "temporal_orientation_pred",
    "modality_pred",
    "needs_review",
    "temporal_orientation_final",
    "modality_final",
    "manual_review_completed",
    "manual_temporal_label",
    "manual_modality_label",
    "manual_review_notes",
    "manual_context_use_flag",
    "reviewer_id",
    "review_timestamp",
    "gaze_x_segment_median",
    "gaze_y_segment_median",
    "recording_gaze_x_median_valid_frames",
    "recording_gaze_y_median_valid_frames",
    "gaze_x_centered_frame_reference_all",
    "gaze_y_centered_frame_reference_all",
    "gaze_valid_duration_sec_all",
    "valid_gaze_pct_all",
    "qc_gaze_valid_duration_ok",
    "qc_gaze_valid_pct_ok",
    "qc_gaze_values_present",
    "qc_include_gaze",
    "refined_blink_count_all",
    "uncertain_blink_event_count_all",
    "blink_observation_duration_sec_all",
    "qc_blink_observation_duration_ok",
    "qc_blink_count_valid",
    "qc_include_blink",
]

NUMERIC_COLUMNS = [
    "segment_id",
    "t_start",
    "t_end",
    "n_words",
    "segment_duration_sec",
    "speech_duration_sec",
    "speech_rate_words_per_min",
    "gaze_x_segment_median",
    "gaze_y_segment_median",
    "recording_gaze_x_median_valid_frames",
    "recording_gaze_y_median_valid_frames",
    "gaze_x_centered_frame_reference_all",
    "gaze_y_centered_frame_reference_all",
    "gaze_valid_duration_sec_all",
    "valid_gaze_pct_all",
    "refined_blink_count_all",
    "uncertain_blink_event_count_all",
    "blink_observation_duration_sec_all",
]

COUNT_COLUMNS = [
    "n_words",
    "refined_blink_count_all",
    "uncertain_blink_event_count_all",
]

BOOLEAN_COLUMNS = [
    "needs_review",
    "manual_review_completed",
    "qc_gaze_valid_duration_ok",
    "qc_gaze_valid_pct_ok",
    "qc_gaze_values_present",
    "qc_include_gaze",
    "qc_blink_observation_duration_ok",
    "qc_blink_count_valid",
    "qc_include_blink",
]


class ValidationError(RuntimeError):
    pass


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest().upper()


def normalize_string(series: pd.Series) -> pd.Series:
    return series.fillna("").astype(str).str.strip()


def parse_bool_value(value: object) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)

    if value is None:
        raise ValueError("missing Boolean value")

    if isinstance(value, float) and math.isnan(value):
        raise ValueError("missing Boolean value")

    normalized = str(value).strip().lower()

    if normalized in {"true", "1", "yes", "y"}:
        return True

    if normalized in {"false", "0", "no", "n"}:
        return False

    raise ValueError(f"unparseable Boolean value: {value!r}")


def parse_bool_series(
    frame: pd.DataFrame,
    column: str,
) -> pd.Series:
    parsed: list[bool] = []
    failures: list[str] = []

    for index, value in frame[column].items():
        try:
            parsed.append(parse_bool_value(value))
        except ValueError as exc:
            failures.append(
                f"row={index}, column={column}, value={value!r}: {exc}"
            )
            parsed.append(False)

    if failures:
        preview = "\n".join(failures[:20])
        raise ValidationError(
            f"Invalid Boolean values in {column}:\n{preview}"
        )

    return pd.Series(
        parsed,
        index=frame.index,
        dtype=bool,
    )


def numeric_series(
    frame: pd.DataFrame,
    column: str,
) -> pd.Series:
    converted = pd.to_numeric(
        frame[column],
        errors="coerce",
    )

    original_nonmissing = frame[column].notna()
    invalid = original_nonmissing & converted.isna()

    if invalid.any():
        examples = frame.loc[
            invalid,
            ["recording_id", "segment_id", column],
        ].head(20)

        raise ValidationError(
            f"Non-numeric values in {column}:\n"
            f"{examples.to_string(index=False)}"
        )

    return converted.astype(float)


def require_finite(
    values: pd.Series,
    column: str,
    mask: pd.Series | None = None,
) -> None:
    active = (
        pd.Series(True, index=values.index)
        if mask is None
        else mask.astype(bool)
    )

    bad = active & ~np.isfinite(values)

    if bad.any():
        raise ValidationError(
            f"{column} contains non-finite values in "
            f"{int(bad.sum())} required row(s)"
        )


def require_integer_nonnegative(
    values: pd.Series,
    column: str,
) -> None:
    finite = np.isfinite(values)
    negative = finite & (values < 0)
    noninteger = finite & ~np.isclose(
        values,
        np.round(values),
        rtol=0.0,
        atol=1e-9,
    )

    if (~finite).any():
        raise ValidationError(
            f"{column} contains non-finite values"
        )

    if negative.any():
        raise ValidationError(
            f"{column} contains negative values"
        )

    if noninteger.any():
        raise ValidationError(
            f"{column} contains non-integer values"
        )


def validate_manifest(
    manifest: pd.DataFrame,
) -> dict[str, str]:
    required = {
        "recording_id",
        "subject_id",
    }

    missing = sorted(required - set(manifest.columns))

    if missing:
        raise ValidationError(
            f"Manifest missing columns: {missing}"
        )

    recording = normalize_string(
        manifest["recording_id"]
    )

    if recording.eq("").any():
        raise ValidationError(
            "Manifest contains empty recording_id"
        )

    if recording.duplicated().any():
        duplicates = sorted(
            recording[recording.duplicated(keep=False)]
            .unique()
            .tolist()
        )
        raise ValidationError(
            f"Manifest contains duplicate recordings: {duplicates}"
        )

    subject = pd.to_numeric(
        manifest["subject_id"],
        errors="coerce",
    )

    if subject.isna().any():
        raise ValidationError(
            "Manifest contains invalid subject_id"
        )

    if not np.isclose(
        subject,
        np.round(subject),
        rtol=0.0,
        atol=1e-9,
    ).all():
        raise ValidationError(
            "Manifest subject_id must be integer-valued"
        )

    subject_int = subject.astype(int)

    if not subject_int.isin(range(1, 7)).all():
        raise ValidationError(
            "Manifest subject_id values must be 1 through 6"
        )

    mapping = {
        rec: f"Subject_{subj}"
        for rec, subj in zip(
            recording,
            subject_int,
        )
    }

    if len(mapping) != 28:
        raise ValidationError(
            f"Expected 28 manifest recordings, found {len(mapping)}"
        )

    if EXCLUDED_PILOT_RECORDING in mapping:
        raise ValidationError(
            "Excluded pilot appears in confirmatory manifest"
        )

    return mapping


def compare_boolean_flag(
    frame: pd.DataFrame,
    observed: pd.Series,
    expected: pd.Series,
    flag_name: str,
) -> None:
    mismatch = observed.astype(bool) != expected.astype(bool)

    if mismatch.any():
        examples = frame.loc[
            mismatch,
            ["recording_id", "segment_id"],
        ].copy()

        examples["observed"] = observed[mismatch].to_numpy()
        examples["expected"] = expected[mismatch].to_numpy()

        raise ValidationError(
            f"{flag_name} disagrees with independently "
            f"recalculated eligibility in {int(mismatch.sum())} row(s):\n"
            f"{examples.head(20).to_string(index=False)}"
        )


def validate_input(
    frame: pd.DataFrame,
    manifest_mapping: dict[str, str],
    mode: str,
) -> tuple[pd.DataFrame, dict[str, object]]:
    missing = sorted(
        set(REQUIRED_COLUMNS) - set(frame.columns)
    )

    if missing:
        raise ValidationError(
            f"Input missing required columns: {missing}"
        )

    if frame.empty:
        raise ValidationError("Input contains zero rows")

    data = frame.copy()

    for column in (
        "speaker_id",
        "recording_id",
        "text",
        "temporal_orientation_pred",
        "modality_pred",
        "temporal_orientation_final",
        "modality_final",
        "manual_temporal_label",
        "manual_modality_label",
        "manual_review_notes",
        "manual_context_use_flag",
        "reviewer_id",
        "review_timestamp",
    ):
        data[column] = normalize_string(data[column])

    numeric: dict[str, pd.Series] = {}

    for column in NUMERIC_COLUMNS:
        numeric[column] = numeric_series(
            data,
            column,
        )
        data[column] = numeric[column]

    boolean: dict[str, pd.Series] = {}

    for column in BOOLEAN_COLUMNS:
        boolean[column] = parse_bool_series(
            data,
            column,
        )
        data[column] = boolean[column]

    if data[
        ["recording_id", "segment_id"]
    ].duplicated().any():
        duplicate_rows = data.loc[
            data[
                ["recording_id", "segment_id"]
            ].duplicated(keep=False),
            ["recording_id", "segment_id"],
        ].head(20)

        raise ValidationError(
            "Duplicate (recording_id, segment_id) keys:\n"
            f"{duplicate_rows.to_string(index=False)}"
        )

    recordings = set(
        data["recording_id"].unique()
    )

    if mode == "production":
        expected_recordings = set(manifest_mapping)

        missing_recordings = sorted(
            expected_recordings - recordings
        )
        unexpected_recordings = sorted(
            recordings - expected_recordings
        )

        if missing_recordings:
            raise ValidationError(
                "Manifest recordings absent from input: "
                f"{missing_recordings}"
            )

        if unexpected_recordings:
            raise ValidationError(
                "Unregistered recordings present in input: "
                f"{unexpected_recordings}"
            )

        if EXCLUDED_PILOT_RECORDING in recordings:
            raise ValidationError(
                "Excluded pilot is present in production input"
            )

        expected_speaker = data[
            "recording_id"
        ].map(manifest_mapping)

    else:
        if recordings != {EXCLUDED_PILOT_RECORDING}:
            raise ValidationError(
                "excluded-pilot-test mode permits only "
                f"{EXCLUDED_PILOT_RECORDING}; found "
                f"{sorted(recordings)}"
            )

        expected_speaker = pd.Series(
            "Subject_1",
            index=data.index,
        )

    invalid_speaker = ~data[
        "speaker_id"
    ].isin(ALLOWED_SPEAKERS)

    if invalid_speaker.any():
        raise ValidationError(
            "Invalid speaker_id values: "
            f"{sorted(data.loc[invalid_speaker, 'speaker_id'].unique())}"
        )

    mapping_mismatch = (
        data["speaker_id"] != expected_speaker
    )

    if mapping_mismatch.any():
        examples = data.loc[
            mapping_mismatch,
            ["recording_id", "speaker_id"],
        ].copy()

        examples["expected_speaker_id"] = (
            expected_speaker[mapping_mismatch].to_numpy()
        )

        raise ValidationError(
            "Input speaker mapping disagrees with manifest:\n"
            f"{examples.head(20).to_string(index=False)}"
        )

    per_recording_speakers = data.groupby(
        "recording_id",
        sort=False,
    )["speaker_id"].nunique()

    if (per_recording_speakers != 1).any():
        raise ValidationError(
            "At least one recording maps to more than one speaker"
        )

    t_start = numeric["t_start"]
    t_end = numeric["t_end"]
    segment_duration = numeric[
        "segment_duration_sec"
    ]
    speech_duration = numeric[
        "speech_duration_sec"
    ]
    n_words = numeric["n_words"]
    stored_speech_rate = numeric[
        "speech_rate_words_per_min"
    ]

    require_finite(t_start, "t_start")
    require_finite(t_end, "t_end")
    require_finite(
        segment_duration,
        "segment_duration_sec",
    )

    if (t_end <= t_start).any():
        raise ValidationError(
            "Every row must satisfy t_end > t_start"
        )

    if (segment_duration <= 0).any():
        raise ValidationError(
            "segment_duration_sec must be strictly positive"
        )

    derived_duration = t_end - t_start

    duration_mismatch = ~np.isclose(
        segment_duration,
        derived_duration,
        rtol=1e-7,
        atol=1e-6,
    )

    if duration_mismatch.any():
        raise ValidationError(
            "segment_duration_sec disagrees with t_end - t_start "
            f"in {int(duration_mismatch.sum())} row(s)"
        )

    require_integer_nonnegative(
        n_words,
        "n_words",
    )

    require_finite(
        speech_duration,
        "speech_duration_sec",
    )

    if (speech_duration <= 0).any():
        raise ValidationError(
            "speech_duration_sec must be strictly positive"
        )

    derived_speech_rate = (
        n_words / speech_duration * 60.0
    )

    require_finite(
        derived_speech_rate,
        "derived speech rate",
    )
    require_finite(
        stored_speech_rate,
        "speech_rate_words_per_min",
    )

    speech_rate_mismatch = ~np.isclose(
        stored_speech_rate,
        derived_speech_rate,
        rtol=1e-6,
        atol=1e-6,
    )

    if speech_rate_mismatch.any():
        raise ValidationError(
            "speech_rate_words_per_min disagrees with "
            "n_words / speech_duration_sec * 60 in "
            f"{int(speech_rate_mismatch.sum())} row(s)"
        )

    invalid_temporal_pred = ~data[
        "temporal_orientation_pred"
    ].isin(ALLOWED_TEMPORAL)

    invalid_temporal_final = ~data[
        "temporal_orientation_final"
    ].isin(ALLOWED_TEMPORAL)

    invalid_modality_pred = ~data[
        "modality_pred"
    ].isin(ALLOWED_MODALITY)

    invalid_modality_final = ~data[
        "modality_final"
    ].isin(ALLOWED_MODALITY)

    if invalid_temporal_pred.any():
        raise ValidationError(
            "Invalid temporal_orientation_pred values"
        )

    if invalid_temporal_final.any():
        raise ValidationError(
            "Invalid temporal_orientation_final values"
        )

    if invalid_modality_pred.any():
        raise ValidationError(
            "Invalid modality_pred values"
        )

    if invalid_modality_final.any():
        raise ValidationError(
            "Invalid modality_final values"
        )

    needs_review = boolean["needs_review"]
    review_completed = boolean[
        "manual_review_completed"
    ]

    incomplete_required = (
        needs_review & ~review_completed
    )

    if incomplete_required.any():
        raise ValidationError(
            "At least one needs_review=True row has "
            "manual_review_completed=False"
        )

    incorrectly_reviewed = (
        ~needs_review & review_completed
    )

    if incorrectly_reviewed.any():
        raise ValidationError(
            "At least one unflagged row has "
            "manual_review_completed=True"
        )

    unreviewed = ~needs_review

    temporal_inheritance_error = (
        unreviewed
        & (
            data["temporal_orientation_final"]
            != data["temporal_orientation_pred"]
        )
    )

    modality_inheritance_error = (
        unreviewed
        & (
            data["modality_final"]
            != data["modality_pred"]
        )
    )

    if temporal_inheritance_error.any():
        raise ValidationError(
            "Unreviewed rows must inherit "
            "temporal_orientation_pred"
        )

    if modality_inheritance_error.any():
        raise ValidationError(
            "Unreviewed rows must inherit modality_pred"
        )

    reviewed = needs_review & review_completed

    reviewed_missing_audit = (
        reviewed
        & (
            data["reviewer_id"].eq("")
            | data["review_timestamp"].eq("")
        )
    )

    if reviewed_missing_audit.any():
        raise ValidationError(
            "Reviewed rows require reviewer_id and review_timestamp"
        )

    invalid_context = (
        reviewed
        & ~data["manual_context_use_flag"].isin(
            ALLOWED_MANUAL_CONTEXT
        )
    )

    if invalid_context.any():
        raise ValidationError(
            "Reviewed rows contain invalid "
            "manual_context_use_flag values"
        )

    for column in COUNT_COLUMNS:
        require_integer_nonnegative(
            numeric[column],
            column,
        )

    gaze_valid_duration = numeric[
        "gaze_valid_duration_sec_all"
    ]
    valid_gaze_pct = numeric[
        "valid_gaze_pct_all"
    ]
    gaze_x = numeric[
        "gaze_x_centered_frame_reference_all"
    ]
    gaze_y = numeric[
        "gaze_y_centered_frame_reference_all"
    ]

    require_finite(
        gaze_valid_duration,
        "gaze_valid_duration_sec_all",
    )
    require_finite(
        valid_gaze_pct,
        "valid_gaze_pct_all",
    )

    if (gaze_valid_duration < 0).any():
        raise ValidationError(
            "gaze_valid_duration_sec_all contains negative values"
        )

    if (
        (valid_gaze_pct < 0)
        | (valid_gaze_pct > 100)
    ).any():
        raise ValidationError(
            "valid_gaze_pct_all must lie in [0, 100]"
        )

    expected_gaze_duration_ok = (
        gaze_valid_duration >= 1.0
    )
    expected_gaze_pct_ok = (
        valid_gaze_pct >= 70.0
    )

    expected_gaze_values_present = (
        np.isfinite(gaze_x)
        & np.isfinite(gaze_y)
    )

    expected_include_gaze = (
        (segment_duration >= 1.0)
        & expected_gaze_duration_ok
        & expected_gaze_pct_ok
        & expected_gaze_values_present
    )

    compare_boolean_flag(
        data,
        boolean["qc_gaze_valid_duration_ok"],
        expected_gaze_duration_ok,
        "qc_gaze_valid_duration_ok",
    )

    compare_boolean_flag(
        data,
        boolean["qc_gaze_valid_pct_ok"],
        expected_gaze_pct_ok,
        "qc_gaze_valid_pct_ok",
    )

    compare_boolean_flag(
        data,
        boolean["qc_gaze_values_present"],
        expected_gaze_values_present,
        "qc_gaze_values_present",
    )

    compare_boolean_flag(
        data,
        boolean["qc_include_gaze"],
        expected_include_gaze,
        "qc_include_gaze",
    )

    blink_count = numeric[
        "refined_blink_count_all"
    ]
    blink_exposure = numeric[
        "blink_observation_duration_sec_all"
    ]

    require_integer_nonnegative(
        blink_count,
        "refined_blink_count_all",
    )

    require_finite(
        blink_exposure,
        "blink_observation_duration_sec_all",
    )

    if (blink_exposure < 0).any():
        raise ValidationError(
            "blink_observation_duration_sec_all "
            "contains negative values"
        )

    expected_blink_duration_ok = (
        blink_exposure >= 1.0
    )

    expected_blink_count_valid = (
        np.isfinite(blink_count)
        & (blink_count >= 0)
        & np.isclose(
            blink_count,
            np.round(blink_count),
            rtol=0.0,
            atol=1e-9,
        )
    )

    expected_include_blink = (
        (segment_duration >= 1.0)
        & expected_blink_duration_ok
        & expected_blink_count_valid
        & np.isfinite(derived_speech_rate)
    )

    compare_boolean_flag(
        data,
        boolean[
            "qc_blink_observation_duration_ok"
        ],
        expected_blink_duration_ok,
        "qc_blink_observation_duration_ok",
    )

    compare_boolean_flag(
        data,
        boolean["qc_blink_count_valid"],
        expected_blink_count_valid,
        "qc_blink_count_valid",
    )

    compare_boolean_flag(
        data,
        boolean["qc_include_blink"],
        expected_include_blink,
        "qc_include_blink",
    )

    ordered = data.sort_values(
        [
            "recording_id",
            "t_start",
            "t_end",
            "segment_id",
        ],
        kind="mergesort",
    ).reset_index(drop=True)

    original_normalized = data.reset_index(drop=True)

    row_order_was_normalized = (
        original_normalized[
            [
                "recording_id",
                "t_start",
                "t_end",
                "segment_id",
            ]
        ].equals(
            ordered[
                [
                    "recording_id",
                    "t_start",
                    "t_end",
                    "segment_id",
                ]
            ]
        )
    )

    diagnostics = {
        "input_rows": int(len(data)),
        "recording_count": int(
            data["recording_id"].nunique()
        ),
        "speaker_count": int(
            data["speaker_id"].nunique()
        ),
        "duplicate_key_count": 0,
        "review_required_count": int(
            needs_review.sum()
        ),
        "review_completed_count": int(
            review_completed.sum()
        ),
        "gaze_eligible_count": int(
            expected_include_gaze.sum()
        ),
        "blink_eligible_count": int(
            expected_include_blink.sum()
        ),
        "row_order_was_normalized": bool(
            row_order_was_normalized
        ),
        "temporal_final_counts_json": json.dumps(
            data[
                "temporal_orientation_final"
            ].value_counts(dropna=False).to_dict(),
            sort_keys=True,
        ),
        "modality_final_counts_json": json.dumps(
            data[
                "modality_final"
            ].value_counts(dropna=False).to_dict(),
            sort_keys=True,
        ),
    }

    return ordered, diagnostics


def write_report(
    report_path: Path,
    values: Iterable[tuple[str, object]],
) -> None:
    report_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    report = pd.DataFrame(
        [
            {
                "key": key,
                "value": value,
            }
            for key, value in values
        ]
    )

    temporary = report_path.with_suffix(
        report_path.suffix + ".tmp"
    )

    report.to_csv(
        temporary,
        index=False,
        encoding="utf-8-sig",
    )

    temporary.replace(report_path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Fail-closed validation of the final EyeWink "
            "all-in-one confirmatory input CSV."
        )
    )

    parser.add_argument(
        "--mode",
        choices=[
            "production",
            "excluded-pilot-test",
        ],
        required=True,
    )

    parser.add_argument(
        "--input",
        required=True,
        type=Path,
    )

    parser.add_argument(
        "--manifest",
        required=True,
        type=Path,
    )

    parser.add_argument(
        "--report",
        required=True,
        type=Path,
    )

    parser.add_argument(
        "--normalized-output",
        type=Path,
        default=None,
        help=(
            "Optional deterministically sorted copy. "
            "The source input is never modified."
        ),
    )

    return parser


def main() -> int:
    args = build_parser().parse_args()

    started_utc = datetime.now(
        timezone.utc
    ).isoformat()

    if not args.input.is_file():
        raise ValidationError(
            f"Input file does not exist: {args.input}"
        )

    if not args.manifest.is_file():
        raise ValidationError(
            f"Manifest file does not exist: {args.manifest}"
        )

    if args.report.exists():
        raise ValidationError(
            f"Refusing to overwrite existing report: {args.report}"
        )

    if (
        args.normalized_output is not None
        and args.normalized_output.exists()
    ):
        raise ValidationError(
            "Refusing to overwrite existing normalized output: "
            f"{args.normalized_output}"
        )

    frame = pd.read_csv(
        args.input,
        encoding="utf-8-sig",
    )

    manifest = pd.read_csv(
        args.manifest,
        encoding="utf-8-sig",
    )

    manifest_mapping = validate_manifest(
        manifest
    )

    normalized, diagnostics = validate_input(
        frame=frame,
        manifest_mapping=manifest_mapping,
        mode=args.mode,
    )

    input_hash = sha256_file(args.input)
    manifest_hash = sha256_file(args.manifest)

    normalized_hash = ""

    if args.normalized_output is not None:
        args.normalized_output.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        temporary = args.normalized_output.with_suffix(
            args.normalized_output.suffix + ".tmp"
        )

        normalized.to_csv(
            temporary,
            index=False,
            encoding="utf-8-sig",
            float_format="%.17g",
        )

        temporary.replace(
            args.normalized_output
        )

        normalized_hash = sha256_file(
            args.normalized_output
        )

    finished_utc = datetime.now(
        timezone.utc
    ).isoformat()

    report_values: list[tuple[str, object]] = [
        ("script_version", SCRIPT_VERSION),
        ("validation_status", "PASS"),
        ("mode", args.mode),
        ("started_utc", started_utc),
        ("finished_utc", finished_utc),
        ("input_path", str(args.input)),
        ("input_sha256", input_hash),
        ("manifest_path", str(args.manifest)),
        ("manifest_sha256", manifest_hash),
        (
            "normalized_output_path",
            ""
            if args.normalized_output is None
            else str(args.normalized_output),
        ),
        (
            "normalized_output_sha256",
            normalized_hash,
        ),
    ]

    report_values.extend(
        diagnostics.items()
    )

    write_report(
        args.report,
        report_values,
    )

    print(f"Mode: {args.mode}")
    print(f"Validation status: PASS")
    print(
        f"Rows: {diagnostics['input_rows']}"
    )
    print(
        "Recordings: "
        f"{diagnostics['recording_count']}"
    )
    print(
        f"Speakers: {diagnostics['speaker_count']}"
    )
    print(
        "Gaze eligible rows: "
        f"{diagnostics['gaze_eligible_count']}"
    )
    print(
        "Blink eligible rows: "
        f"{diagnostics['blink_eligible_count']}"
    )
    print(
        "Input SHA-256: "
        f"{input_hash}"
    )
    print(f"Saved report: {args.report}")

    if args.normalized_output is not None:
        print(
            "Saved normalized output: "
            f"{args.normalized_output}"
        )

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except ValidationError as exc:
        print(
            f"VALIDATION FAILED: {exc}",
            file=sys.stderr,
        )
        raise SystemExit(1)
    except Exception as exc:
        print(
            f"UNEXPECTED ERROR: "
            f"{type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        raise SystemExit(1)
