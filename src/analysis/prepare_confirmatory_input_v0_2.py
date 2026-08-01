from __future__ import annotations

import argparse
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

try:
    from .prepare_confirmatory_input_v0_1 import (
        MODALITY_ALLOWED,
        TEMPORAL_ALLOWED,
        derive_manifest_mapping,
        normalize_key_value,
        normalize_text,
        parse_bool_series,
        prepare_identifiers,
        require_columns,
        sha256_file,
        validate_unique_keys,
        write_metadata,
    )
except ImportError:
    from prepare_confirmatory_input_v0_1 import (
        MODALITY_ALLOWED,
        TEMPORAL_ALLOWED,
        derive_manifest_mapping,
        normalize_key_value,
        normalize_text,
        parse_bool_series,
        prepare_identifiers,
        require_columns,
        sha256_file,
        validate_unique_keys,
        write_metadata,
    )


VERSION = "v0.2-amendment"

REQUIRED_CODING_COLUMNS = [
    "temporal_orientation_pred",
    "temporal_orientation_confidence",
    "modality_pred",
    "modality_confidence",
    "needs_review",
    "coding_notes",
    "context_use_flag",
    "temporal_orientation_final",
    "modality_final",
]

CODING_COLUMNS = [
    "temporal_orientation_pred",
    "temporal_orientation_confidence",
    "temporal_orientation_rules",
    "temporal_orientation_rule_names",
    "modality_pred",
    "modality_confidence",
    "modality_rules",
    "modality_rule_names",
    "temporal_classification_basis",
    "modality_classification_basis",
    "classification_basis",
    "past_score",
    "past_rules_n",
    "past_rule_ids",
    "past_rule_names",
    "present_general_score",
    "present_general_rules_n",
    "present_general_rule_ids",
    "present_general_rule_names",
    "future_normative_score",
    "future_normative_rules_n",
    "future_normative_rule_ids",
    "future_normative_rule_names",
    "temporal_mixed_unclear_score",
    "temporal_mixed_unclear_rules_n",
    "temporal_mixed_unclear_rule_ids",
    "temporal_mixed_unclear_rule_names",
    "real_event_score",
    "real_event_rules_n",
    "real_event_rule_ids",
    "real_event_rule_names",
    "assumptions_recommendations_score",
    "assumptions_recommendations_rules_n",
    "assumptions_recommendations_rule_ids",
    "assumptions_recommendations_rule_names",
    "modality_mixed_unclear_score",
    "modality_mixed_unclear_rules_n",
    "modality_mixed_unclear_rule_ids",
    "modality_mixed_unclear_rule_names",
    "matched_rule_ids_all",
    "matched_rules_n_all",
    "temporal_top_score_tie",
    "modality_top_score_tie",
    "temporal_close_score_margin",
    "modality_close_score_margin",
    "needs_review",
    "coding_notes",
    "context_use_flag",
    "temporal_orientation_final",
    "modality_final",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Prepare validated EyeWink segment-level input under the "
            "automated-only content-coding amendment."
        )
    )
    parser.add_argument(
        "--mode",
        required=True,
        choices=["production", "excluded-pilot-test"],
    )
    parser.add_argument("--ocular", required=True)
    parser.add_argument("--coding", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--metadata-output", default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    ocular_path = Path(args.ocular)
    coding_path = Path(args.coding)
    manifest_path = Path(args.manifest)
    output_path = Path(args.output)
    metadata_path = (
        Path(args.metadata_output)
        if args.metadata_output
        else output_path.with_name(f"{output_path.stem}_metadata_v0_2.csv")
    )

    for path, label in (
        (ocular_path, "Ocular"),
        (coding_path, "Coding"),
        (manifest_path, "Manifest"),
    ):
        if not path.exists():
            raise FileNotFoundError(f"{label} file not found: {path}")

    ocular = pd.read_csv(ocular_path)
    coding = pd.read_csv(coding_path)
    manifest = pd.read_csv(manifest_path)

    manifest_mapping = derive_manifest_mapping(manifest)
    ocular, coding = prepare_identifiers(
        mode=args.mode,
        ocular=ocular,
        coding=coding,
        manifest_mapping=manifest_mapping,
        output_path=output_path,
    )

    require_columns(coding, REQUIRED_CODING_COLUMNS, "Finalized coding source")

    ocular_keys = validate_unique_keys(ocular, "ocular source")
    coding_keys = validate_unique_keys(coding, "finalized coding source")

    ocular_key_set = set(ocular_keys)
    coding_key_set = set(coding_keys)
    missing_coding = sorted(ocular_key_set - coding_key_set)
    unexpected_coding = sorted(coding_key_set - ocular_key_set)

    if missing_coding:
        raise ValueError(
            f"{len(missing_coding)} ocular rows lack finalized content codes. "
            f"First keys: {missing_coding[:20]}"
        )
    if unexpected_coding:
        raise ValueError(
            f"{len(unexpected_coding)} unexpected coding rows found. "
            f"First keys: {unexpected_coding[:20]}"
        )

    coding_index = {key: index for index, key in coding_keys.items()}
    text_mismatches: list[dict[str, str]] = []

    for ocular_index, key in ocular_keys.items():
        coding_index_value = coding_index[key]
        ocular_text = normalize_text(ocular.at[ocular_index, "text"])
        coding_text = normalize_text(coding.at[coding_index_value, "text"])
        if ocular_text != coding_text:
            text_mismatches.append(
                {
                    "key": key,
                    "ocular_text": ocular_text,
                    "coding_text": coding_text,
                }
            )

    if text_mismatches:
        preview = pd.DataFrame(text_mismatches[:20]).to_string(index=False)
        raise ValueError(
            f"{len(text_mismatches)} text mismatches found:\n" + preview
        )

    selected_coding_columns = [
        column for column in CODING_COLUMNS if column in coding.columns
    ]
    missing_required = sorted(
        set(REQUIRED_CODING_COLUMNS) - set(selected_coding_columns)
    )
    if missing_required:
        raise ValueError(
            "Required coding columns were not selected: "
            f"{missing_required}"
        )

    overlapping = sorted(set(selected_coding_columns) & set(ocular.columns))
    if overlapping:
        raise ValueError(
            "Coding columns would overwrite authoritative ocular columns: "
            f"{overlapping}"
        )

    merged = ocular.copy()
    for column in selected_coding_columns:
        merged[column] = [
            coding.at[coding_index[key], column]
            for key in ocular_keys
        ]

    if len(merged) != len(ocular):
        raise RuntimeError("Output row count changed during merge.")

    expected_speakers = (
        merged["recording_id"].map(normalize_key_value).map(manifest_mapping)
        if args.mode == "production"
        else pd.Series("Subject_1", index=merged.index)
    )
    if not (merged["speaker_id"].astype(str) == expected_speakers.astype(str)).all():
        raise RuntimeError("speaker_id mapping changed unexpectedly.")

    final_temporal = set(
        merged["temporal_orientation_final"].dropna().astype(str)
    )
    final_modality = set(merged["modality_final"].dropna().astype(str))

    invalid_temporal = sorted(final_temporal - TEMPORAL_ALLOWED)
    invalid_modality = sorted(final_modality - MODALITY_ALLOWED)
    if invalid_temporal:
        raise ValueError(f"Invalid temporal final labels: {invalid_temporal}")
    if invalid_modality:
        raise ValueError(f"Invalid modality final labels: {invalid_modality}")

    needs_review = parse_bool_series(merged["needs_review"], "needs_review")

    temporal_inheritance_error = (
        merged["temporal_orientation_final"].astype(str)
        != merged["temporal_orientation_pred"].astype(str)
    )
    modality_inheritance_error = (
        merged["modality_final"].astype(str)
        != merged["modality_pred"].astype(str)
    )

    if temporal_inheritance_error.any():
        raise ValueError(
            "All temporal_orientation_final values must inherit "
            "temporal_orientation_pred under the automated-only amendment."
        )
    if modality_inheritance_error.any():
        raise ValueError(
            "All modality_final values must inherit modality_pred under the "
            "automated-only amendment."
        )

    merged = merged.sort_values(
        ["recording_id", "t_start", "t_end", "segment_id"],
        kind="mergesort",
    ).reset_index(drop=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(output_path, index=False, encoding="utf-8-sig")

    write_metadata(
        metadata_path,
        [
            ("script_version", VERSION),
            ("created_utc", datetime.now(timezone.utc).isoformat()),
            ("mode", args.mode),
            ("ocular_path", str(ocular_path.resolve())),
            ("ocular_sha256", sha256_file(ocular_path)),
            ("coding_path", str(coding_path.resolve())),
            ("coding_sha256", sha256_file(coding_path)),
            ("manifest_path", str(manifest_path.resolve())),
            ("manifest_sha256", sha256_file(manifest_path)),
            ("output_path", str(output_path.resolve())),
            ("output_sha256", sha256_file(output_path)),
            ("ocular_rows", len(ocular)),
            ("coding_rows", len(coding)),
            ("output_rows", len(merged)),
            ("recording_count", merged["recording_id"].nunique()),
            ("speaker_count", merged["speaker_id"].nunique()),
            (
                "added_coding_columns_json",
                json.dumps(selected_coding_columns, ensure_ascii=False),
            ),
            ("missing_coding_key_count", 0),
            ("unexpected_coding_key_count", 0),
            ("text_mismatch_count", 0),
            ("needs_review_audit_count", int(needs_review.sum())),
            (
                "content_finalization_method",
                "automated_predictions_inherited_without_manual_review",
            ),
            (
                "temporal_final_counts_json",
                json.dumps(
                    merged["temporal_orientation_final"]
                    .value_counts(dropna=False)
                    .to_dict(),
                    ensure_ascii=False,
                ),
            ),
            (
                "modality_final_counts_json",
                json.dumps(
                    merged["modality_final"]
                    .value_counts(dropna=False)
                    .to_dict(),
                    ensure_ascii=False,
                ),
            ),
            ("python_version", sys.version),
            ("platform", platform.platform()),
            ("pandas_version", pd.__version__),
        ],
    )

    print("Mode:", args.mode)
    print("Ocular rows:", len(ocular))
    print("Coding rows:", len(coding))
    print("Output rows:", len(merged))
    print("Recordings:", merged["recording_id"].nunique())
    print("Speakers:", merged["speaker_id"].nunique())
    print("Added coding columns:", len(selected_coding_columns))
    print("Text mismatches: 0")
    print("Missing coding keys: 0")
    print("Unexpected coding keys: 0")
    print(f"Saved output: {output_path}")
    print(f"Saved metadata: {metadata_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
