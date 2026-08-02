#!/usr/bin/env python
"""Deterministically finalize EyeWink automated content codes.

This version preserves the automated-only policy, refuses to overwrite any
pre-existing finalization fields, and uses one canonical provenance value in
both row-level output and metadata.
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

VERSION = "v0.2-automated"
FINALIZATION_METHOD = "automated_prediction_inherited_without_manual_review"

TEMPORAL_ALLOWED = {
    "past", "present_general", "future_normative", "mixed_unclear"
}
MODALITY_ALLOWED = {
    "real_events", "assumptions_recommendations", "mixed_unclear"
}
OUTPUT_COLUMNS = {
    "temporal_orientation_final",
    "modality_final",
    "content_finalization_method",
    "content_finalization_script_version",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Finalize EyeWink automated labels without manual review."
    )
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--metadata-output", default=None)
    parser.add_argument("--recording-column", default=None)
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def normalize_key(value: Any) -> str:
    return "" if pd.isna(value) else str(value).strip()


def require_columns(frame: pd.DataFrame, columns: list[str]) -> None:
    missing = sorted(set(columns) - set(frame.columns))
    if missing:
        raise ValueError(f"Input missing required columns: {missing}")


def choose_recording_column(frame: pd.DataFrame, requested: str | None) -> str:
    if requested:
        if requested not in frame.columns:
            raise ValueError(f"Requested recording column not found: {requested}")
        return requested
    for candidate in ("recording_id", "video_id"):
        if candidate in frame.columns:
            return candidate
    raise ValueError("Input must contain recording_id or video_id.")


def metadata_path_for(output_path: Path, explicit: str | None) -> Path:
    if explicit:
        return Path(explicit)
    return output_path.with_name(f"{output_path.stem}_metadata_v0_2.csv")


def main() -> int:
    args = parse_args()
    input_path = Path(args.input)
    output_path = Path(args.output)
    metadata_path = metadata_path_for(output_path, args.metadata_output)

    if not input_path.is_file():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite output: {output_path}")
    if metadata_path.exists():
        raise FileExistsError(f"Refusing to overwrite metadata: {metadata_path}")

    frame = pd.read_csv(input_path)
    recording_column = choose_recording_column(frame, args.recording_column)
    require_columns(
        frame,
        [recording_column, "segment_id", "text", "temporal_orientation_pred",
         "modality_pred", "needs_review"],
    )

    pre_existing = sorted(OUTPUT_COLUMNS & set(frame.columns))
    if pre_existing:
        raise ValueError(
            "Refusing to overwrite pre-existing finalization columns: "
            f"{pre_existing}"
        )

    recording_keys = frame[recording_column].map(normalize_key)
    segment_keys = frame["segment_id"].map(normalize_key)
    if recording_keys.eq("").any() or segment_keys.eq("").any():
        raise ValueError("Blank recording or segment identifier detected.")
    composite_keys = recording_keys + "::" + segment_keys
    if composite_keys.duplicated(keep=False).any():
        raise ValueError("Duplicate recording/segment keys detected.")

    temporal = frame["temporal_orientation_pred"].fillna("").astype(str).str.strip()
    modality = frame["modality_pred"].fillna("").astype(str).str.strip()
    invalid_temporal = sorted(set(temporal) - TEMPORAL_ALLOWED)
    invalid_modality = sorted(set(modality) - MODALITY_ALLOWED)
    if invalid_temporal:
        raise ValueError(f"Invalid temporal predictions: {invalid_temporal}")
    if invalid_modality:
        raise ValueError(f"Invalid modality predictions: {invalid_modality}")

    needs_review_text = (
        frame["needs_review"].fillna("").astype(str).str.strip().str.lower()
    )
    true_values = {"true", "1", "yes", "y"}
    false_values = {"false", "0", "no", "n"}
    invalid_boolean = sorted(set(needs_review_text) - true_values - false_values)
    if invalid_boolean:
        raise ValueError(f"Invalid needs_review values: {invalid_boolean}")

    final = frame.copy()
    final["temporal_orientation_final"] = temporal
    final["modality_final"] = modality
    final["content_finalization_method"] = FINALIZATION_METHOD
    final["content_finalization_script_version"] = VERSION

    if not final["temporal_orientation_final"].equals(temporal):
        raise RuntimeError("Temporal inheritance verification failed.")
    if not final["modality_final"].equals(modality):
        raise RuntimeError("Modality inheritance verification failed.")
    if len(final) != len(frame):
        raise RuntimeError("Finalization changed row count.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    final.to_csv(output_path, index=False, encoding="utf-8-sig")

    metadata_rows = [
        ("script_version", VERSION),
        ("finalization_method", FINALIZATION_METHOD),
        ("created_utc", datetime.now(timezone.utc).isoformat()),
        ("input_path", str(input_path.resolve())),
        ("input_sha256", sha256_file(input_path)),
        ("output_path", str(output_path.resolve())),
        ("output_sha256", sha256_file(output_path)),
        ("recording_column", recording_column),
        ("input_rows", len(frame)),
        ("output_rows", len(final)),
        ("needs_review_audit_rows", int(needs_review_text.isin(true_values).sum())),
        ("temporal_final_counts_json", json.dumps(final["temporal_orientation_final"].value_counts(dropna=False).to_dict(), ensure_ascii=False, sort_keys=True)),
        ("modality_final_counts_json", json.dumps(final["modality_final"].value_counts(dropna=False).to_dict(), ensure_ascii=False, sort_keys=True)),
        ("python_version", sys.version),
        ("platform", platform.platform()),
        ("pandas_version", pd.__version__),
    ]
    pd.DataFrame(metadata_rows, columns=["key", "value"]).to_csv(
        metadata_path, index=False, encoding="utf-8-sig"
    )

    print(f"Output rows: {len(final)}")
    print(f"Saved finalized coding file: {output_path}")
    print(f"Saved metadata: {metadata_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
