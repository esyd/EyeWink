#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Finalize EyeWink content codes after blinded manual review.

Version: v0.1

Modes
-----
create-template
    Create a blinded manual-review CSV containing only transcript and
    classifier fields for rows where needs_review is true.

finalize
    Validate a completed review CSV and create a finalized coding CSV with
    separate *_final columns while preserving automated predictions.

The script never requires or exports ocular outcomes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd


VERSION = "v0.1"

TEMPORAL_ALLOWED = {
    "past",
    "present_general",
    "future_normative",
    "mixed_unclear",
}

MODALITY_ALLOWED = {
    "real_events",
    "assumptions_recommendations",
    "mixed_unclear",
}

REVIEW_TEMPLATE_COLUMNS = [
    "recording_id",
    "video_id",
    "segment_id",
    "t_start",
    "t_end",
    "text",
    "previous_segment_text",
    "next_segment_text",
    "temporal_orientation_pred",
    "temporal_orientation_confidence",
    "modality_pred",
    "modality_confidence",
    "needs_review",
    "coding_notes",
    "context_use_flag",
    "manual_temporal_label",
    "manual_modality_label",
    "manual_review_notes",
    "manual_context_use_flag",
    "reviewer_id",
    "review_timestamp",
]

FINAL_AUDIT_COLUMNS = [
    "manual_review_completed",
    "manual_temporal_label",
    "manual_modality_label",
    "manual_review_notes",
    "manual_context_use_flag",
    "reviewer_id",
    "review_timestamp",
    "temporal_orientation_final",
    "modality_final",
]

IMMUTABLE_REVIEW_SOURCE_COLUMNS = [
    "temporal_orientation_pred",
    "temporal_orientation_confidence",
    "modality_pred",
    "modality_confidence",
    "needs_review",
    "coding_notes",
    "context_use_flag",
]

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create and finalize blinded manual review for EyeWink content codes."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    create = subparsers.add_parser(
        "create-template",
        help="Create a blinded review template for needs_review=True rows.",
    )
    create.add_argument("--input", required=True, help="Automated coded CSV.")
    create.add_argument("--output", required=True, help="Review-template CSV.")
    create.add_argument(
        "--metadata-output",
        default=None,
        help="Metadata CSV. Default: <output_stem>_metadata_v0_1.csv",
    )
    create.add_argument(
        "--recording-column",
        default=None,
        help=(
            "Recording identifier column. If omitted, recording_id is preferred; "
            "otherwise video_id is used."
        ),
    )

    finalize = subparsers.add_parser(
        "finalize",
        help="Validate completed reviews and create final coding CSV.",
    )
    finalize.add_argument("--input", required=True, help="Automated coded CSV.")
    finalize.add_argument("--review", required=True, help="Completed review CSV.")
    finalize.add_argument("--output", required=True, help="Finalized coding CSV.")
    finalize.add_argument(
        "--metadata-output",
        default=None,
        help="Metadata CSV. Default: <output_stem>_metadata_v0_1.csv",
    )
    finalize.add_argument(
        "--recording-column",
        default=None,
        help=(
            "Recording identifier column. If omitted, recording_id is preferred; "
            "otherwise video_id is used."
        ),
    )

    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def normalize_text(value: Any) -> str:
    if pd.isna(value):
        return ""
    return " ".join(str(value).strip().split())


def normalize_key(value: Any) -> str:
    if pd.isna(value):
        return ""
    text = str(value).strip()
    if text.endswith(".0"):
        head = text[:-2]
        if head.lstrip("-").isdigit():
            return head
    return text


def parse_bool_series(series: pd.Series, column_name: str) -> pd.Series:
    mapping = {
        True: True,
        False: False,
        1: True,
        0: False,
        "1": True,
        "0": False,
        "true": True,
        "false": False,
        "yes": True,
        "no": False,
        "y": True,
        "n": False,
    }

    parsed: list[bool] = []
    bad: list[Any] = []

    for value in series:
        key = value.strip().lower() if isinstance(value, str) else value
        if key not in mapping:
            bad.append(value)
            parsed.append(False)
        else:
            parsed.append(mapping[key])

    if bad:
        raise ValueError(
            f"Column {column_name!r} contains non-Boolean values. "
            f"Examples: {bad[:10]}"
        )

    return pd.Series(parsed, index=series.index, dtype=bool)


def choose_recording_column(frame: pd.DataFrame, requested: str | None) -> str:
    if requested:
        if requested not in frame.columns:
            raise ValueError(f"Requested recording column {requested!r} is missing.")
        return requested
    if "recording_id" in frame.columns:
        return "recording_id"
    if "video_id" in frame.columns:
        return "video_id"
    raise ValueError("Neither recording_id nor video_id is present.")


def require_columns(frame: pd.DataFrame, columns: list[str], label: str) -> None:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"{label} is missing required columns: {missing}")


def make_composite_key(frame: pd.DataFrame, recording_column: str) -> pd.Series:
    recording = frame[recording_column].map(normalize_key)
    segment = frame["segment_id"].map(normalize_key)
    empty = recording.eq("") | segment.eq("")
    if empty.any():
        preview = frame.loc[empty, [recording_column, "segment_id"]].head(10)
        raise ValueError("Empty review keys found:\n" + preview.to_string(index=False))
    return recording + "||" + segment

def review_source_values_equal(left: object, right: object) -> bool:
    """Compare immutable review-source values after CSV round-tripping."""

    if pd.isna(left) and pd.isna(right):
        return True

    if pd.isna(left) or pd.isna(right):
        return False

    try:
        left_number = float(left)
        right_number = float(right)

        return abs(left_number - right_number) <= 1e-12
    except (TypeError, ValueError):
        pass

    return str(left).strip() == str(right).strip()

def validate_unique_keys(frame: pd.DataFrame, recording_column: str, label: str) -> pd.Series:
    keys = make_composite_key(frame, recording_column)
    duplicated = keys.duplicated(keep=False)
    if duplicated.any():
        preview = frame.loc[duplicated, [recording_column, "segment_id"]].copy()
        preview["_key"] = keys.loc[duplicated].values
        raise ValueError(
            f"Duplicate keys in {label}:\n" + preview.head(20).to_string(index=False)
        )
    return keys


def add_adjacent_text(frame: pd.DataFrame, recording_column: str) -> pd.DataFrame:
    out = frame.copy()
    sort_columns = [recording_column]
    for candidate in ("t_start", "t_end", "segment_id"):
        if candidate in out.columns:
            sort_columns.append(candidate)
    out = out.sort_values(sort_columns, kind="mergesort").reset_index(drop=True)
    out["previous_segment_text"] = (
        out.groupby(recording_column, sort=False)["text"].shift(1).fillna("")
    )
    out["next_segment_text"] = (
        out.groupby(recording_column, sort=False)["text"].shift(-1).fillna("")
    )
    return out


def metadata_path_for(output_path: Path, explicit: str | None) -> Path:
    if explicit:
        return Path(explicit)
    return output_path.with_name(f"{output_path.stem}_metadata_v0_1.csv")


def write_metadata(path: Path, rows: list[tuple[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=["key", "value"]).to_csv(
        path, index=False, encoding="utf-8-sig"
    )


def create_template(args: argparse.Namespace) -> int:
    input_path = Path(args.input)
    output_path = Path(args.output)
    metadata_path = metadata_path_for(output_path, args.metadata_output)

    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    frame = pd.read_csv(input_path)
    recording_column = choose_recording_column(frame, args.recording_column)

    require_columns(
        frame,
        [
            recording_column,
            "segment_id",
            "text",
            "temporal_orientation_pred",
            "modality_pred",
            "needs_review",
        ],
        "Input coding file",
    )

    validate_unique_keys(frame, recording_column, "input coding file")
    needs_review = parse_bool_series(frame["needs_review"], "needs_review")

    context = add_adjacent_text(frame, recording_column)
    context_needs_review = parse_bool_series(context["needs_review"], "needs_review")
    review = context.loc[context_needs_review].copy()

    if "recording_id" not in review.columns:
        review["recording_id"] = review[recording_column]
    if "video_id" not in review.columns:
        review["video_id"] = review[recording_column]

    for column in (
        "t_start",
        "t_end",
        "temporal_orientation_confidence",
        "modality_confidence",
        "coding_notes",
        "context_use_flag",
    ):
        if column not in review.columns:
            review[column] = pd.NA

    review["manual_temporal_label"] = ""
    review["manual_modality_label"] = ""
    review["manual_review_notes"] = ""
    review["manual_context_use_flag"] = "context_not_used"
    review["reviewer_id"] = ""
    review["review_timestamp"] = ""

    review = review[REVIEW_TEMPLATE_COLUMNS]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    review.to_csv(output_path, index=False, encoding="utf-8-sig")

    write_metadata(
        metadata_path,
        [
            ("script_version", VERSION),
            ("command", "create-template"),
            ("created_utc", datetime.now(timezone.utc).isoformat()),
            ("input_path", str(input_path.resolve())),
            ("input_sha256", sha256_file(input_path)),
            ("output_path", str(output_path.resolve())),
            ("output_sha256", sha256_file(output_path)),
            ("recording_column", recording_column),
            ("input_rows", len(frame)),
            ("needs_review_rows", int(needs_review.sum())),
            ("output_rows", len(review)),
            ("python_version", sys.version),
            ("platform", platform.platform()),
            ("pandas_version", pd.__version__),
        ],
    )

    print(f"Input rows: {len(frame)}")
    print(f"Rows requiring review: {int(needs_review.sum())}")
    print(f"Template rows: {len(review)}")
    print(f"Saved review template: {output_path}")
    print(f"Saved metadata: {metadata_path}")
    return 0


def validate_label(value: Any, allowed: set[str], column_name: str) -> str:
    if pd.isna(value):
        raise ValueError(f"Missing value in {column_name}.")
    text = str(value).strip()
    if text not in allowed:
        raise ValueError(
            f"Invalid value {text!r} in {column_name}. Allowed: {sorted(allowed)}"
        )
    return text


def finalize_codes(args: argparse.Namespace) -> int:
    input_path = Path(args.input)
    review_path = Path(args.review)
    output_path = Path(args.output)
    metadata_path = metadata_path_for(output_path, args.metadata_output)

    for path, label in ((input_path, "Input"), (review_path, "Review")):
        if not path.exists():
            raise FileNotFoundError(f"{label} file not found: {path}")

    frame = pd.read_csv(input_path)
    review = pd.read_csv(review_path)

    recording_column = choose_recording_column(frame, args.recording_column)
    review_recording_column = (
        recording_column
        if recording_column in review.columns
        else choose_recording_column(review, args.recording_column)
    )

    require_columns(
        frame,
        [
            recording_column,
            "segment_id",
            "text",
            "temporal_orientation_pred",
            "modality_pred",
            "needs_review",
        ],
        "Input coding file",
    )
    require_columns(
        review,
        [
            review_recording_column,
            "segment_id",
            "text",
            "needs_review",
            "manual_temporal_label",
            "manual_modality_label",
            "manual_review_notes",
            "manual_context_use_flag",
            "reviewer_id",
            "review_timestamp",
        ],
        "Completed review file",
    )

    require_columns(
        frame,
        IMMUTABLE_REVIEW_SOURCE_COLUMNS,
        "Input coding file",
    )

    require_columns(
        review,
        IMMUTABLE_REVIEW_SOURCE_COLUMNS,
        "Completed review file",
    )

    input_keys = validate_unique_keys(frame, recording_column, "input coding file")
    review_keys = validate_unique_keys(review, review_recording_column, "review file")

    needs_review = parse_bool_series(frame["needs_review"], "needs_review")
    review_flags = parse_bool_series(review["needs_review"], "review.needs_review")
    if not review_flags.all():
        bad = review.loc[
            ~review_flags,
            [review_recording_column, "segment_id", "needs_review"],
        ].head(10)
        raise ValueError(
            "Review file contains rows not marked needs_review=True:\n"
            + bad.to_string(index=False)
        )

    required_keys = set(input_keys.loc[needs_review])
    supplied_keys = set(review_keys)
    missing = sorted(required_keys - supplied_keys)
    unexpected = sorted(supplied_keys - required_keys)

    if missing:
        raise ValueError(
            f"{len(missing)} required review rows are missing. First keys: {missing[:20]}"
        )
    if unexpected:
        raise ValueError(
            f"{len(unexpected)} unexpected review rows were supplied. First keys: {unexpected[:20]}"
        )

    input_index = pd.Series(frame.index, index=input_keys).to_dict()
    review_index = pd.Series(review.index, index=review_keys).to_dict()

    for key in sorted(required_keys):
        source_i = input_index[key]
        review_i = review_index[key]
        input_text = normalize_text(frame.at[source_i, "text"])
        review_text = normalize_text(review.at[review_i, "text"])
        if input_text != review_text:
            raise ValueError(
                f"Text mismatch for key {key}: input={input_text!r}, review={review_text!r}"
            )
        for column in IMMUTABLE_REVIEW_SOURCE_COLUMNS:
            input_value = frame.at[source_i, column]
            review_value = review.at[review_i, column]

            if not review_source_values_equal(
                input_value,
                review_value,
            ):
                raise ValueError(
                    f"Automated source-field mismatch for key {key}, "
                    f"column {column!r}: "
                    f"input={input_value!r}, "
                    f"review={review_value!r}"
                )

    final = frame.copy()
    for column in FINAL_AUDIT_COLUMNS:
        if column in final.columns:
            raise ValueError(
                f"Input already contains finalization column {column!r}; refusing to overwrite."
            )

    final["manual_review_completed"] = False
    final["manual_temporal_label"] = ""
    final["manual_modality_label"] = ""
    final["manual_review_notes"] = ""
    final["manual_context_use_flag"] = ""

    final["reviewer_id"] = ""
    final["review_timestamp"] = ""
    final["temporal_orientation_final"] = final["temporal_orientation_pred"].astype(str)
    final["modality_final"] = final["modality_pred"].astype(str)

    reviewed_count = 0
    context_used_count = 0

    for key in sorted(required_keys):
        target_i = input_index[key]
        review_i = review_index[key]

        temporal = validate_label(
            review.at[review_i, "manual_temporal_label"],
            TEMPORAL_ALLOWED,
            "manual_temporal_label",
        )
        modality = validate_label(
            review.at[review_i, "manual_modality_label"],
            MODALITY_ALLOWED,
            "manual_modality_label",
        )

        reviewer_id = str(review.at[review_i, "reviewer_id"]).strip()
        timestamp = str(review.at[review_i, "review_timestamp"]).strip()
        if not reviewer_id or reviewer_id.lower() == "nan":
            raise ValueError(f"Missing reviewer_id for key {key}.")
        if not timestamp or timestamp.lower() == "nan":
            raise ValueError(f"Missing review_timestamp for key {key}.")
        try:
            pd.Timestamp(timestamp)
        except Exception as exc:
            raise ValueError(
                f"Invalid review_timestamp {timestamp!r} for key {key}."
            ) from exc

        notes_value = review.at[review_i, "manual_review_notes"]
        notes = "" if pd.isna(notes_value) else str(notes_value).strip()
        context_flag = str(
            review.at[review_i, "manual_context_use_flag"]
        ).strip()

        if context_flag not in {"context_not_used", "context_used"}:
            raise ValueError(
                f"Invalid manual_context_use_flag {context_flag!r} "
                f"for key {key}."
            )

        final.at[target_i, "manual_review_completed"] = True
        final.at[target_i, "manual_temporal_label"] = temporal
        final.at[target_i, "manual_modality_label"] = modality
        final.at[target_i, "manual_review_notes"] = notes
        final.at[target_i, "manual_context_use_flag"] = context_flag
        final.at[target_i, "reviewer_id"] = reviewer_id
        final.at[target_i, "review_timestamp"] = timestamp
        final.at[target_i, "temporal_orientation_final"] = temporal
        final.at[target_i, "modality_final"] = modality

        if context_flag == "context_used":
            context_used_count += 1

        reviewed_count += 1

    if not final.loc[needs_review, "manual_review_completed"].all():
        raise RuntimeError("Some required reviews remain incomplete.")

    invalid_temporal = sorted(
        set(final["temporal_orientation_final"].dropna().astype(str))
        - TEMPORAL_ALLOWED
    )
    invalid_modality = sorted(
        set(final["modality_final"].dropna().astype(str)) - MODALITY_ALLOWED
    )
    if invalid_temporal:
        raise ValueError(f"Invalid final temporal labels: {invalid_temporal}")
    if invalid_modality:
        raise ValueError(f"Invalid final modality labels: {invalid_modality}")
    if len(final) != len(frame):
        raise RuntimeError("Finalization unexpectedly changed row count.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    final.to_csv(output_path, index=False, encoding="utf-8-sig")

    write_metadata(
        metadata_path,
        [
            ("script_version", VERSION),
            ("command", "finalize"),
            ("created_utc", datetime.now(timezone.utc).isoformat()),
            ("input_path", str(input_path.resolve())),
            ("input_sha256", sha256_file(input_path)),
            ("review_path", str(review_path.resolve())),
            ("review_sha256", sha256_file(review_path)),
            ("output_path", str(output_path.resolve())),
            ("output_sha256", sha256_file(output_path)),
            ("recording_column", recording_column),
            ("input_rows", len(frame)),
            ("required_review_rows", int(needs_review.sum())),
            ("completed_review_rows", reviewed_count),
            ("context_used_review_rows", context_used_count),
            ("output_rows", len(final)),
            (
                "temporal_final_counts_json",
                json.dumps(
                    final["temporal_orientation_final"]
                    .value_counts(dropna=False)
                    .to_dict(),
                    ensure_ascii=False,
                ),
            ),
            (
                "modality_final_counts_json",
                json.dumps(
                    final["modality_final"].value_counts(dropna=False).to_dict(),
                    ensure_ascii=False,
                ),
            ),
            ("python_version", sys.version),
            ("platform", platform.platform()),
            ("pandas_version", pd.__version__),
        ],
    )

    print(f"Input rows: {len(frame)}")
    print(f"Required review rows: {int(needs_review.sum())}")
    print(f"Completed review rows: {reviewed_count}")
    print(f"Output rows: {len(final)}")
    print(f"Saved finalized coding file: {output_path}")
    print(f"Saved metadata: {metadata_path}")

    print("\n=== temporal_orientation_final ===")
    print(final["temporal_orientation_final"].value_counts(dropna=False).to_string())
    print("\n=== modality_final ===")
    print(final["modality_final"].value_counts(dropna=False).to_string())
    return 0


def main() -> int:
    args = parse_args()
    if args.command == "create-template":
        return create_template(args)
    if args.command == "finalize":
        return finalize_codes(args)
    raise RuntimeError(f"Unsupported command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
