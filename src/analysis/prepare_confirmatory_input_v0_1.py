from __future__ import annotations

import argparse
import hashlib
import json
import platform
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


VERSION = "v0.1"

PRODUCTION_SPEAKERS = {
    "Subject_1",
    "Subject_2",
    "Subject_3",
    "Subject_4",
    "Subject_5",
    "Subject_6",
}

EXCLUDED_PILOT_RECORDING_ID = "Subject_1_Take04"
EXCLUDED_PILOT_VIDEO_ID = "pilot_008"
EXCLUDED_PILOT_SPEAKER_ID = "Subject_1"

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

REQUIRED_CODING_COLUMNS = [
    "temporal_orientation_pred",
    "temporal_orientation_confidence",
    "modality_pred",
    "modality_confidence",
    "needs_review",
    "coding_notes",
    "context_use_flag",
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Prepare validated EyeWink segment-level input by joining the "
            "authoritative ocular feature source with finalized content codes."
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


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest().upper()


def normalize_key_value(value: object) -> str:
    if pd.isna(value):
        return ""

    text = str(value).strip()

    if re.fullmatch(r"-?\d+\.0+", text):
        return text.split(".", 1)[0]

    return text


def normalize_text(value: object) -> str:
    if pd.isna(value):
        return ""

    return re.sub(r"\s+", " ", str(value).strip())


def parse_bool_series(series: pd.Series, column: str) -> pd.Series:
    mapping = {
        "true": True,
        "false": False,
        "1": True,
        "0": False,
        "yes": True,
        "no": False,
    }

    normalized = series.astype(str).str.strip().str.lower()
    parsed = normalized.map(mapping)

    if parsed.isna().any():
        invalid = sorted(normalized.loc[parsed.isna()].unique())
        raise ValueError(
            f"Invalid Boolean values in {column}: {invalid}"
        )

    return parsed.astype(bool)


def require_columns(
    frame: pd.DataFrame,
    columns: list[str],
    label: str,
) -> None:
    missing = [
        column
        for column in columns
        if column not in frame.columns
    ]

    if missing:
        raise ValueError(
            f"{label} is missing required columns: {missing}"
        )


def make_key_series(frame: pd.DataFrame) -> pd.Series:
    recording = frame["recording_id"].map(normalize_key_value)
    segment = frame["segment_id"].map(normalize_key_value)

    empty = recording.eq("") | segment.eq("")

    if empty.any():
        preview = frame.loc[
            empty,
            ["recording_id", "segment_id"],
        ].head(20)

        raise ValueError(
            "Empty merge keys found:\n"
            + preview.to_string(index=False)
        )

    return recording + "||" + segment


def validate_unique_keys(
    frame: pd.DataFrame,
    label: str,
) -> pd.Series:
    keys = make_key_series(frame)
    duplicated = keys.duplicated(keep=False)

    if duplicated.any():
        preview = frame.loc[
            duplicated,
            ["recording_id", "segment_id"],
        ].copy()

        preview["_key"] = keys.loc[duplicated].values

        raise ValueError(
            f"Duplicate keys in {label}:\n"
            + preview.head(20).to_string(index=False)
        )

    return keys


def derive_manifest_mapping(
    manifest: pd.DataFrame,
) -> dict[str, str]:
    require_columns(
        manifest,
        [
            "recording_id",
            "subject_id",
            "sample_role",
            "technical_pilot",
        ],
        "Manifest",
    )

    recording_ids = (
        manifest["recording_id"]
        .map(normalize_key_value)
    )

    if recording_ids.eq("").any():
        raise ValueError("Manifest contains empty recording_id values.")

    if recording_ids.duplicated().any():
        duplicates = sorted(
            recording_ids.loc[
                recording_ids.duplicated(keep=False)
            ].unique()
        )
        raise ValueError(
            f"Duplicate recording_id values in manifest: {duplicates}"
        )

    subject_numeric = pd.to_numeric(
        manifest["subject_id"],
        errors="coerce",
    )

    if subject_numeric.isna().any():
        raise ValueError(
            "Manifest contains non-numeric subject_id values."
        )

    if not subject_numeric.isin(range(1, 7)).all():
        invalid = sorted(
            subject_numeric.loc[
                ~subject_numeric.isin(range(1, 7))
            ].unique()
        )
        raise ValueError(
            f"Manifest subject_id values outside 1..6: {invalid}"
        )

    sample_roles = (
        manifest["sample_role"]
        .astype(str)
        .str.strip()
    )

    if not sample_roles.eq("confirmatory").all():
        raise ValueError(
            "Manifest contains sample_role values other than "
            "'confirmatory'."
        )

    technical = parse_bool_series(
        manifest["technical_pilot"],
        "manifest.technical_pilot",
    )

    if technical.any():
        raise ValueError(
            "Confirmatory manifest contains technical_pilot=True."
        )

    speakers = (
        "Subject_"
        + subject_numeric.astype("Int64").astype(str)
    )

    if set(speakers) != PRODUCTION_SPEAKERS:
        raise ValueError(
            "Manifest-derived speaker set is not exactly "
            "Subject_1 through Subject_6."
        )

    mapping = dict(zip(recording_ids, speakers))

    if EXCLUDED_PILOT_RECORDING_ID in mapping:
        raise ValueError(
            "Excluded technical pilot is present in the "
            "confirmatory manifest."
        )

    if len(mapping) != 28:
        raise ValueError(
            f"Expected 28 manifest recordings, found {len(mapping)}."
        )

    return mapping


def prepare_identifiers(
    mode: str,
    ocular: pd.DataFrame,
    coding: pd.DataFrame,
    manifest_mapping: dict[str, str],
    output_path: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    ocular = ocular.copy()
    coding = coding.copy()

    require_columns(
        ocular,
        ["recording_id", "segment_id", "text"],
        "Ocular source",
    )

    require_columns(
        coding,
        ["segment_id", "text"],
        "Finalized coding source",
    )

    if mode == "production":
        if "recording_id" not in coding.columns:
            raise ValueError(
                "Production finalized coding source must contain "
                "recording_id."
            )

        ocular_recordings = set(
            ocular["recording_id"]
            .map(normalize_key_value)
        )

        coding_recordings = set(
            coding["recording_id"]
            .map(normalize_key_value)
        )

        manifest_recordings = set(manifest_mapping)

        if ocular_recordings != manifest_recordings:
            missing = sorted(
                manifest_recordings - ocular_recordings
            )
            unexpected = sorted(
                ocular_recordings - manifest_recordings
            )
            raise ValueError(
                "Production ocular recording set differs from manifest. "
                f"Missing={missing}; unexpected={unexpected}"
            )

        if coding_recordings != manifest_recordings:
            missing = sorted(
                manifest_recordings - coding_recordings
            )
            unexpected = sorted(
                coding_recordings - manifest_recordings
            )
            raise ValueError(
                "Production coding recording set differs from manifest. "
                f"Missing={missing}; unexpected={unexpected}"
            )

        if EXCLUDED_PILOT_RECORDING_ID in ocular_recordings:
            raise ValueError(
                "Excluded pilot found in production ocular source."
            )

        ocular["speaker_id"] = (
            ocular["recording_id"]
            .map(normalize_key_value)
            .map(manifest_mapping)
        )

        coding["speaker_id"] = (
            coding["recording_id"]
            .map(normalize_key_value)
            .map(manifest_mapping)
        )

    else:
        output_name = output_path.name.lower()

        if (
            "pilot" not in output_name
            and "test" not in output_name
        ):
            raise ValueError(
                "excluded-pilot-test output filename must contain "
                "'pilot' or 'test'."
            )

        ocular_recordings = set(
            ocular["recording_id"]
            .map(normalize_key_value)
        )

        if ocular_recordings != {EXCLUDED_PILOT_RECORDING_ID}:
            raise ValueError(
                "excluded-pilot-test ocular source must contain only "
                f"{EXCLUDED_PILOT_RECORDING_ID}."
            )

        if "video_id" not in coding.columns:
            raise ValueError(
                "excluded-pilot-test coding source must contain video_id."
            )

        coding_video_ids = set(
            coding["video_id"]
            .map(normalize_key_value)
        )

        if coding_video_ids != {EXCLUDED_PILOT_VIDEO_ID}:
            raise ValueError(
                "excluded-pilot-test coding source must contain only "
                f"video_id={EXCLUDED_PILOT_VIDEO_ID}."
            )

        coding["recording_id"] = EXCLUDED_PILOT_RECORDING_ID
        ocular["speaker_id"] = EXCLUDED_PILOT_SPEAKER_ID
        coding["speaker_id"] = EXCLUDED_PILOT_SPEAKER_ID

    if ocular["speaker_id"].isna().any():
        raise ValueError(
            "Ocular source contains recording_id values that could "
            "not be mapped to speaker_id."
        )

    if coding["speaker_id"].isna().any():
        raise ValueError(
            "Coding source contains recording_id values that could "
            "not be mapped to speaker_id."
        )

    return ocular, coding


def write_metadata(
    path: Path,
    rows: list[tuple[str, object]],
) -> None:
    pd.DataFrame(
        rows,
        columns=["key", "value"],
    ).to_csv(
        path,
        index=False,
        encoding="utf-8-sig",
    )


def main() -> int:
    args = parse_args()

    ocular_path = Path(args.ocular)
    coding_path = Path(args.coding)
    manifest_path = Path(args.manifest)
    output_path = Path(args.output)

    metadata_path = (
        Path(args.metadata_output)
        if args.metadata_output
        else output_path.with_name(
            f"{output_path.stem}_metadata_v0_1.csv"
        )
    )

    for path, label in (
        (ocular_path, "Ocular"),
        (coding_path, "Coding"),
        (manifest_path, "Manifest"),
    ):
        if not path.exists():
            raise FileNotFoundError(
                f"{label} file not found: {path}"
            )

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

    require_columns(
        coding,
        REQUIRED_CODING_COLUMNS,
        "Finalized coding source",
    )

    ocular_keys = validate_unique_keys(
        ocular,
        "ocular source",
    )

    coding_keys = validate_unique_keys(
        coding,
        "finalized coding source",
    )

    ocular_key_set = set(ocular_keys)
    coding_key_set = set(coding_keys)

    missing_coding = sorted(
        ocular_key_set - coding_key_set
    )
    unexpected_coding = sorted(
        coding_key_set - ocular_key_set
    )

    if missing_coding:
        raise ValueError(
            f"{len(missing_coding)} ocular rows lack finalized "
            f"content codes. First keys: {missing_coding[:20]}"
        )

    if unexpected_coding:
        raise ValueError(
            f"{len(unexpected_coding)} unexpected coding rows found. "
            f"First keys: {unexpected_coding[:20]}"
        )

    coding_index = {
        key: index
        for index, key in coding_keys.items()
    }

    text_mismatches = []

    for ocular_index, key in ocular_keys.items():
        coding_index_value = coding_index[key]

        ocular_text = normalize_text(
            ocular.at[ocular_index, "text"]
        )
        coding_text = normalize_text(
            coding.at[coding_index_value, "text"]
        )

        if ocular_text != coding_text:
            text_mismatches.append(
                {
                    "key": key,
                    "ocular_text": ocular_text,
                    "coding_text": coding_text,
                }
            )

    if text_mismatches:
        preview = pd.DataFrame(
            text_mismatches[:20]
        ).to_string(index=False)

        raise ValueError(
            f"{len(text_mismatches)} text mismatches found:\n"
            + preview
        )

    selected_coding_columns = [
        column
        for column in CODING_COLUMNS
        if column in coding.columns
    ]

    missing_required = sorted(
        set(REQUIRED_CODING_COLUMNS)
        - set(selected_coding_columns)
    )

    if missing_required:
        raise ValueError(
            "Required coding columns were not selected: "
            f"{missing_required}"
        )

    overlapping = sorted(
        set(selected_coding_columns)
        & set(ocular.columns)
    )

    if overlapping:
        raise ValueError(
            "Coding columns would overwrite authoritative ocular "
            f"columns: {overlapping}"
        )

    merged = ocular.copy()

    for column in selected_coding_columns:
        merged[column] = [
            coding.at[coding_index[key], column]
            for key in ocular_keys
        ]

    if len(merged) != len(ocular):
        raise RuntimeError(
            "Output row count changed during merge."
        )

    if not (
        merged["speaker_id"].astype(str)
        == merged["recording_id"]
        .map(normalize_key_value)
        .map(
            manifest_mapping
            if args.mode == "production"
            else {
                EXCLUDED_PILOT_RECORDING_ID:
                    EXCLUDED_PILOT_SPEAKER_ID
            }
        )
        .astype(str)
    ).all():
        raise RuntimeError(
            "speaker_id mapping changed unexpectedly."
        )

    final_temporal = set(
        merged["temporal_orientation_final"]
        .dropna()
        .astype(str)
    )

    final_modality = set(
        merged["modality_final"]
        .dropna()
        .astype(str)
    )

    invalid_temporal = sorted(
        final_temporal - TEMPORAL_ALLOWED
    )
    invalid_modality = sorted(
        final_modality - MODALITY_ALLOWED
    )

    if invalid_temporal:
        raise ValueError(
            f"Invalid temporal final labels: {invalid_temporal}"
        )

    if invalid_modality:
        raise ValueError(
            f"Invalid modality final labels: {invalid_modality}"
        )

    needs_review = parse_bool_series(
        merged["needs_review"],
        "needs_review",
    )

    review_completed = parse_bool_series(
        merged["manual_review_completed"],
        "manual_review_completed",
    )

    if not review_completed.loc[needs_review].all():
        raise ValueError(
            "Some needs_review=True rows have incomplete manual review."
        )

    if review_completed.loc[~needs_review].any():
        raise ValueError(
            "Some unflagged rows are incorrectly marked as manually "
            "reviewed."
        )

    merged = merged.sort_values(
        [
            "recording_id",
            "t_start",
            "t_end",
            "segment_id",
        ],
        kind="mergesort",
    ).reset_index(drop=True)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    metadata_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    merged.to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig",
    )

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
            (
                "recording_count",
                merged["recording_id"].nunique(),
            ),
            (
                "speaker_count",
                merged["speaker_id"].nunique(),
            ),
            (
                "added_coding_columns_json",
                json.dumps(
                    selected_coding_columns,
                    ensure_ascii=False,
                ),
            ),
            ("missing_coding_key_count", 0),
            ("unexpected_coding_key_count", 0),
            ("text_mismatch_count", 0),
            (
                "completed_review_count",
                int(review_completed.sum()),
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
    print(
        "Recordings:",
        merged["recording_id"].nunique(),
    )
    print(
        "Speakers:",
        merged["speaker_id"].nunique(),
    )
    print(
        "Added coding columns:",
        len(selected_coding_columns),
    )
    print("Text mismatches: 0")
    print("Missing coding keys: 0")
    print("Unexpected coding keys: 0")
    print(f"Saved output: {output_path}")
    print(f"Saved metadata: {metadata_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
