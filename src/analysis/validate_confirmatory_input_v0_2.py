from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from validate_confirmatory_input_v0_1 import (
    ValidationError,
    sha256_file,
    validate_input as validate_input_v0_1,
    validate_manifest,
    write_report,
)


SCRIPT_VERSION = "validate_confirmatory_input_v0_2_amendment"

AUTOMATED_REQUIRED_COLUMNS = [
    "temporal_orientation_pred",
    "modality_pred",
    "needs_review",
    "temporal_orientation_final",
    "modality_final",
]

MANUAL_COMPATIBILITY_COLUMNS = [
    "manual_review_completed",
    "manual_temporal_label",
    "manual_modality_label",
    "manual_review_notes",
    "manual_context_use_flag",
    "reviewer_id",
    "review_timestamp",
]


def normalize_label(series: pd.Series) -> pd.Series:
    return series.fillna("").astype(str).str.strip()


def validate_automated_inheritance(frame: pd.DataFrame) -> None:
    missing = sorted(
        set(AUTOMATED_REQUIRED_COLUMNS) - set(frame.columns)
    )

    if missing:
        raise ValidationError(
            "Input missing automated-only amendment columns: "
            f"{missing}"
        )

    temporal_pred = normalize_label(
        frame["temporal_orientation_pred"]
    )
    temporal_final = normalize_label(
        frame["temporal_orientation_final"]
    )
    modality_pred = normalize_label(
        frame["modality_pred"]
    )
    modality_final = normalize_label(
        frame["modality_final"]
    )

    temporal_mismatch = temporal_final != temporal_pred
    modality_mismatch = modality_final != modality_pred

    if temporal_mismatch.any():
        preview_columns = [
            column
            for column in (
                "recording_id",
                "segment_id",
                "temporal_orientation_pred",
                "temporal_orientation_final",
            )
            if column in frame.columns
        ]
        preview = frame.loc[
            temporal_mismatch,
            preview_columns,
        ].head(20)
        raise ValidationError(
            "All temporal_orientation_final values must inherit "
            "temporal_orientation_pred under the automated-only "
            "amendment:\n"
            + preview.to_string(index=False)
        )

    if modality_mismatch.any():
        preview_columns = [
            column
            for column in (
                "recording_id",
                "segment_id",
                "modality_pred",
                "modality_final",
            )
            if column in frame.columns
        ]
        preview = frame.loc[
            modality_mismatch,
            preview_columns,
        ].head(20)
        raise ValidationError(
            "All modality_final values must inherit modality_pred "
            "under the automated-only amendment:\n"
            + preview.to_string(index=False)
        )


def add_internal_compatibility_fields(
    frame: pd.DataFrame,
) -> pd.DataFrame:
    """Add temporary fields required only by the frozen v0.1 QC engine.

    These fields do not represent manual review and are removed from any
    normalized output. They allow reuse of the unchanged ocular, timing,
    eligibility, manifest, and ordering validation implemented in v0.1.
    """

    data = frame.copy()

    needs_review_text = (
        data["needs_review"]
        .fillna("")
        .astype(str)
        .str.strip()
        .str.lower()
    )

    true_values = {"true", "1", "yes", "y"}
    false_values = {"false", "0", "no", "n"}
    invalid = sorted(
        set(needs_review_text) - true_values - false_values
    )

    if invalid:
        raise ValidationError(
            f"Invalid Boolean values in needs_review: {invalid}"
        )

    needs_review = needs_review_text.isin(true_values)

    data["manual_review_completed"] = needs_review
    data["manual_temporal_label"] = ""
    data["manual_modality_label"] = ""
    data["manual_review_notes"] = ""
    data["manual_context_use_flag"] = "context_not_used"
    data["reviewer_id"] = "automated-only-amendment"
    data["review_timestamp"] = "not-applicable"

    return data


def validate_input(
    frame: pd.DataFrame,
    manifest_mapping: dict[str, str],
    mode: str,
) -> tuple[pd.DataFrame, dict[str, object]]:
    validate_automated_inheritance(frame)

    compatibility_frame = add_internal_compatibility_fields(frame)

    normalized, diagnostics = validate_input_v0_1(
        frame=compatibility_frame,
        manifest_mapping=manifest_mapping,
        mode=mode,
    )

    normalized = normalized.drop(
        columns=[
            column
            for column in MANUAL_COMPATIBILITY_COLUMNS
            if column in normalized.columns
        ]
    )

    diagnostics.pop("review_required_count", None)
    diagnostics.pop("review_completed_count", None)
    diagnostics["needs_review_audit_count"] = int(
        compatibility_frame["manual_review_completed"].sum()
    )
    diagnostics["content_finalization_method"] = (
        "automated_predictions_inherited_without_manual_review"
    )

    return normalized, diagnostics


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Fail-closed validation of the final EyeWink confirmatory "
            "input under the automated-only content-coding amendment."
        )
    )

    parser.add_argument(
        "--mode",
        choices=["production", "excluded-pilot-test"],
        required=True,
    )
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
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
    started_utc = datetime.now(timezone.utc).isoformat()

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

    frame = pd.read_csv(args.input, encoding="utf-8-sig")
    manifest = pd.read_csv(args.manifest, encoding="utf-8-sig")
    manifest_mapping = validate_manifest(manifest)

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
        temporary.replace(args.normalized_output)
        normalized_hash = sha256_file(args.normalized_output)

    finished_utc = datetime.now(timezone.utc).isoformat()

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
        ("normalized_output_sha256", normalized_hash),
    ]
    report_values.extend(diagnostics.items())
    write_report(args.report, report_values)

    print(f"Mode: {args.mode}")
    print("Validation status: PASS")
    print(f"Rows: {diagnostics['input_rows']}")
    print(f"Recordings: {diagnostics['recording_count']}")
    print(f"Speakers: {diagnostics['speaker_count']}")
    print(
        "Needs-review audit rows: "
        f"{diagnostics['needs_review_audit_count']}"
    )
    print(
        "Gaze eligible rows: "
        f"{diagnostics['gaze_eligible_count']}"
    )
    print(
        "Blink eligible rows: "
        f"{diagnostics['blink_eligible_count']}"
    )
    print(f"Report: {args.report}")

    if args.normalized_output is not None:
        print(f"Normalized output: {args.normalized_output}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
