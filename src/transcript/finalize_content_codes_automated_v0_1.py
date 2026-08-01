#!/usr/bin/env python
"""Deterministically finalize EyeWink automated content codes.

This amendment-version utility performs no manual review. Automated classifier
labels are copied unchanged into the final confirmatory label columns.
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


VERSION = "v0.1-amendment"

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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Finalize EyeWink automated content labels without manual review."
        )
    )
    parser.add_argument("--input", required=True, help="Automated coded CSV.")
    parser.add_argument("--output", required=True, help="Finalized coding CSV.")
    parser.add_argument(
        "--metadata-output",
        default=None,
        help="Metadata CSV. Default: <output_stem>_metadata_v0_1.csv",
    )
    parser.add_argument(
        "--recording-column",
        default=None,
        help=(
            "Recording identifier column. If omitted, recording_id is "
            "preferred; otherwise video_id is used."
        ),
    )
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def require_columns(
    frame: pd.DataFrame,
    columns: list[str],
    label: str,
) -> None:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"{label} missing required columns: {missing}")


def choose_recording_column(
    frame: pd.DataFrame,
    requested: str | None,
) -> str:
    if requested:
        if requested not in frame.columns:
            raise ValueError(
                f"Requested recording column not found: {requested}"
            )
        return requested

    if "recording_id" in frame.columns:
        return "recording_id"

    if "video_id" in frame.columns:
        return "video_id"

    raise ValueError(
        "Input must contain recording_id or video_id, or use "
        "--recording-column."
    )


def normalize_key(value: Any) -> str:
    if pd.isna(value):
        return ""
    return str(value).strip()


def metadata_path_for(
    output_path: Path,
    explicit: str | None,
) -> Path:
    if explicit:
        return Path(explicit)

    return output_path.with_name(
        f"{output_path.stem}_metadata_v0_1.csv"
    )


def main() -> int:
    args = parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)
    metadata_path = metadata_path_for(
        output_path,
        args.metadata_output,
    )

    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    frame = pd.read_csv(input_path)

    recording_column = choose_recording_column(
        frame,
        args.recording_column,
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

    recording_keys = frame[recording_column].map(normalize_key)
    segment_keys = frame["segment_id"].map(normalize_key)

    if recording_keys.eq("").any():
        raise ValueError("Blank recording identifier detected.")

    if segment_keys.eq("").any():
        raise ValueError("Blank segment_id detected.")

    composite_keys = recording_keys + "::" + segment_keys
    duplicate_mask = composite_keys.duplicated(keep=False)

    if duplicate_mask.any():
        duplicates = frame.loc[
            duplicate_mask,
            [recording_column, "segment_id"],
        ].head(20)
        raise ValueError(
            "Duplicate recording/segment keys detected:\n"
            + duplicates.to_string(index=False)
        )

    temporal = (
        frame["temporal_orientation_pred"]
        .fillna("")
        .astype(str)
        .str.strip()
    )
    modality = (
        frame["modality_pred"]
        .fillna("")
        .astype(str)
        .str.strip()
    )

    invalid_temporal = sorted(set(temporal) - TEMPORAL_ALLOWED)
    invalid_modality = sorted(set(modality) - MODALITY_ALLOWED)

    if invalid_temporal:
        raise ValueError(
            f"Invalid temporal_orientation_pred values: "
            f"{invalid_temporal}"
        )

    if invalid_modality:
        raise ValueError(
            f"Invalid modality_pred values: {invalid_modality}"
        )

    final = frame.copy()

    final["temporal_orientation_final"] = temporal
    final["modality_final"] = modality
    final["content_finalization_method"] = (
        "automated_prediction_inherited_without_manual_review"
    )
    final["content_finalization_script_version"] = VERSION

    if len(final) != len(frame):
        raise RuntimeError("Finalization unexpectedly changed row count.")


    needs_review_text = (
        frame["needs_review"]
        .fillna("")
        .astype(str)
        .str.strip()
        .str.lower()
    )

    true_values = {"true", "1", "yes"}
    false_values = {"false", "0", "no"}
    invalid_boolean = sorted(
        set(needs_review_text) - true_values - false_values
    )

    if invalid_boolean:
        raise ValueError(
            f"Invalid needs_review values: {invalid_boolean}"
        )

    needs_review_count = int(
        needs_review_text.isin(true_values).sum()
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    final.to_csv(output_path, index=False, encoding="utf-8-sig")

    metadata_rows = [
        ("script_version", VERSION),
        (
            "finalization_method",
            "automated_predictions_inherited_without_manual_review",
        ),
        ("created_utc", datetime.now(timezone.utc).isoformat()),
        ("input_path", str(input_path.resolve())),
        ("input_sha256", sha256_file(input_path)),
        ("output_path", str(output_path.resolve())),
        ("output_sha256", sha256_file(output_path)),
        ("recording_column", recording_column),
        ("input_rows", len(frame)),
        ("output_rows", len(final)),
        ("needs_review_audit_rows", needs_review_count),
        (
            "temporal_final_counts_json",
            json.dumps(
                final["temporal_orientation_final"]
                .value_counts(dropna=False)
                .to_dict(),
                ensure_ascii=False,
                sort_keys=True,
            ),
        ),
        (
            "modality_final_counts_json",
            json.dumps(
                final["modality_final"]
                .value_counts(dropna=False)
                .to_dict(),
                ensure_ascii=False,
                sort_keys=True,
            ),
        ),
        ("python_version", sys.version),
        ("platform", platform.platform()),
        ("pandas_version", pd.__version__),
    ]

    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        metadata_rows,
        columns=["key", "value"],
    ).to_csv(
        metadata_path,
        index=False,
        encoding="utf-8-sig",
    )

    print(f"Input rows: {len(frame)}")
    print(f"Audit rows with needs_review=True: {needs_review_count}")
    print(f"Output rows: {len(final)}")
    print(f"Saved finalized coding file: {output_path}")
    print(f"Saved metadata: {metadata_path}")

    print("\n=== temporal_orientation_final ===")
    print(
        final["temporal_orientation_final"]
        .value_counts(dropna=False)
        .to_string()
    )

    print("\n=== modality_final ===")
    print(
        final["modality_final"]
        .value_counts(dropna=False)
        .to_string()
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
