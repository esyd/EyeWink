#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Merge current segment-level behavioral features with previously generated
content-coding columns.

Version: v0.2

Safety principles
-----------------
- The feature file is authoritative for all behavioral, timing, QC, and rate
  columns.
- The coded-source file is used only as a source of coding-related columns.
- Rows are matched by key columns (segment_id by default).
- Duplicate keys, missing coded rows, and text mismatches stop the merge unless
  explicitly allowed.
- Existing feature columns are never overwritten.

Typical use
-----------
python merge_segment_features_with_content_codes_v0_2.py \
    --features current_features.csv \
    --coded-source old_coded_features.csv \
    --output current_features_coded.csv \
    --metadata-output merge_metadata.csv
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Iterable

import pandas as pd


VERSION = "v0.2"


CODING_EXACT_COLUMNS = {
    "temporal_orientation",
    "temporal_orientation_pred",
    "modality",
    "modality_pred",
    "sensory_modality",
    "sensory_modality_pred",
    "needs_review",
    "review_required",
    "review_reason",
    "review_reasons",
    "context_use",
    "context_use_flag",
    "context_resolution",
    "classifier_version",
    "coding_rules_version",
    "rules_version",
    "language",
    "coding_language",
}

CODING_PREFIXES = (
    "temporal_",
    "modality_",
    "sensory_",
    "context_",
    "coding_",
    "classifier_",
    "review_",
    "manual_",
)

CODING_SUFFIXES = (
    "_pred",
    "_prediction",
    "_confidence",
    "_score",
    "_scores",
    "_scores_json",
    "_matched_rules",
    "_matched_rule_ids",
    "_rule_ids",
    "_review",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Merge current segment-level features with content-coding fields "
            "from an older coded file without overwriting current features."
        )
    )
    parser.add_argument("--features", required=True, help="Current feature CSV.")
    parser.add_argument(
        "--coded-source",
        required=True,
        help="Existing coded CSV containing content labels.",
    )
    parser.add_argument("--output", required=True, help="Merged output CSV.")
    parser.add_argument(
        "--metadata-output",
        default=None,
        help="Metadata CSV. Default: <output_stem>_metadata_v0_2.csv",
    )
    parser.add_argument(
        "--key-columns",
        nargs="+",
        default=["segment_id"],
        help="Join key columns. Default: segment_id",
    )
    parser.add_argument(
        "--text-column",
        default="text",
        help="Text column used for validation. Default: text",
    )
    parser.add_argument(
        "--column-mode",
        choices=["coding", "all-source-only"],
        default="coding",
        help=(
            "coding: add inferred coding fields only; "
            "all-source-only: add every source column absent from features."
        ),
    )
    parser.add_argument(
        "--code-columns",
        nargs="*",
        default=None,
        help=(
            "Explicit coding columns to add. When supplied, overrides "
            "--column-mode inference."
        ),
    )
    parser.add_argument(
        "--allow-missing-codes",
        action="store_true",
        help="Allow feature rows without a matching coded-source row.",
    )
    parser.add_argument(
        "--allow-text-mismatch",
        action="store_true",
        help="Allow mismatched text for matched keys.",
    )
    return parser.parse_args()


def normalize_key_value(value) -> str:
    if pd.isna(value):
        return ""
    text = str(value).strip()
    # Normalize numeric CSV keys such as 1.0 to 1.
    if re.fullmatch(r"-?\d+\.0+", text):
        text = text.split(".", 1)[0]
    return text


def make_key_series(df: pd.DataFrame, key_columns: list[str]) -> pd.Series:
    missing = [col for col in key_columns if col not in df.columns]
    if missing:
        raise ValueError(
            f"Missing key columns {missing}. Available columns: {df.columns.tolist()}"
        )

    normalized_parts = [
        df[col].map(normalize_key_value).rename(col)
        for col in key_columns
    ]

    key_frame = pd.concat(normalized_parts, axis=1)

    empty_mask = key_frame.eq("").any(axis=1)
    if empty_mask.any():
        bad_rows = df.loc[empty_mask, key_columns].head(10).to_dict("records")
        raise ValueError(f"Empty join-key values found: {bad_rows}")

    return key_frame.astype(str).agg("||".join, axis=1)


def find_duplicate_keys(
    df: pd.DataFrame,
    key_series: pd.Series,
    key_columns: list[str],
) -> pd.DataFrame:
    duplicated = key_series.duplicated(keep=False)
    if not duplicated.any():
        return pd.DataFrame(columns=key_columns)

    out = df.loc[duplicated, key_columns].copy()
    out["_normalized_key"] = key_series.loc[duplicated].values
    return out.sort_values("_normalized_key")


def normalize_text(value) -> str:
    if pd.isna(value):
        return ""
    return re.sub(r"\s+", " ", str(value).strip())


def is_coding_column(column: str) -> bool:
    lower = column.lower()

    if lower in CODING_EXACT_COLUMNS:
        return True

    if lower.startswith(CODING_PREFIXES):
        return True

    if lower.endswith(CODING_SUFFIXES):
        return True

    if "needs_review" in lower:
        return True

    if "matched_rule" in lower:
        return True

    return False


def choose_source_columns(
    features: pd.DataFrame,
    coded: pd.DataFrame,
    key_columns: list[str],
    text_column: str,
    column_mode: str,
    explicit_columns: list[str] | None,
) -> list[str]:
    feature_columns = set(features.columns)
    source_only = [
        col
        for col in coded.columns
        if col not in feature_columns
        and col not in key_columns
        and col != text_column
    ]

    if explicit_columns is not None:
        missing = [col for col in explicit_columns if col not in coded.columns]
        if missing:
            raise ValueError(
                f"Explicit code columns missing from coded source: {missing}"
            )
        overlapping = [col for col in explicit_columns if col in feature_columns]
        if overlapping:
            raise ValueError(
                "Explicit code columns already exist in feature file and would "
                f"overwrite current data: {overlapping}"
            )
        return list(dict.fromkeys(explicit_columns))

    if column_mode == "all-source-only":
        return source_only

    coding_columns = [col for col in source_only if is_coding_column(col)]
    return coding_columns


def write_metadata(
    path: Path,
    args: argparse.Namespace,
    features_path: Path,
    coded_path: Path,
    output_path: Path,
    features: pd.DataFrame,
    coded: pd.DataFrame,
    merged: pd.DataFrame,
    added_columns: list[str],
    missing_keys: list[str],
    text_mismatch_count: int,
) -> None:
    rows = [
        ("script_version", VERSION),
        ("features_path", str(features_path)),
        ("coded_source_path", str(coded_path)),
        ("output_path", str(output_path)),
        ("key_columns", "|".join(args.key_columns)),
        ("text_column", args.text_column),
        ("column_mode", args.column_mode),
        ("features_rows", len(features)),
        ("coded_source_rows", len(coded)),
        ("output_rows", len(merged)),
        ("added_column_count", len(added_columns)),
        ("added_columns_json", json.dumps(added_columns, ensure_ascii=False)),
        ("missing_key_count", len(missing_keys)),
        ("missing_keys_json", json.dumps(missing_keys, ensure_ascii=False)),
        ("text_mismatch_count", text_mismatch_count),
        ("allow_missing_codes", bool(args.allow_missing_codes)),
        ("allow_text_mismatch", bool(args.allow_text_mismatch)),
        (
            "authoritative_data_rule",
            "feature file authoritative; coded source cannot overwrite feature columns",
        ),
    ]
    pd.DataFrame(rows, columns=["key", "value"]).to_csv(
        path, index=False, encoding="utf-8-sig"
    )


def main() -> int:
    args = parse_args()

    features_path = Path(args.features)
    coded_path = Path(args.coded_source)
    output_path = Path(args.output)
    metadata_path = (
        Path(args.metadata_output)
        if args.metadata_output
        else output_path.with_name(f"{output_path.stem}_metadata_v0_2.csv")
    )

    for path, label in [
        (features_path, "Feature"),
        (coded_path, "Coded-source"),
    ]:
        if not path.exists():
            raise FileNotFoundError(f"{label} file not found: {path}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)

    features = pd.read_csv(features_path)
    coded = pd.read_csv(coded_path)

    feature_keys = make_key_series(features, args.key_columns)
    coded_keys = make_key_series(coded, args.key_columns)

    feature_duplicates = find_duplicate_keys(
        features, feature_keys, args.key_columns
    )
    coded_duplicates = find_duplicate_keys(
        coded, coded_keys, args.key_columns
    )

    if not feature_duplicates.empty:
        raise ValueError(
            "Duplicate keys in feature file:\n"
            + feature_duplicates.head(20).to_string(index=False)
        )

    if not coded_duplicates.empty:
        raise ValueError(
            "Duplicate keys in coded-source file:\n"
            + coded_duplicates.head(20).to_string(index=False)
        )

    coded_index = pd.Series(coded.index, index=coded_keys).to_dict()
    missing_keys = [
        key for key in feature_keys.tolist() if key not in coded_index
    ]

    if missing_keys and not args.allow_missing_codes:
        raise ValueError(
            f"{len(missing_keys)} feature rows have no coded-source match. "
            f"First keys: {missing_keys[:20]}"
        )

    text_mismatches: list[dict[str, object]] = []
    if (
        args.text_column in features.columns
        and args.text_column in coded.columns
    ):
        for feature_row_index, key in feature_keys.items():
            source_row_index = coded_index.get(key)
            if source_row_index is None:
                continue

            feature_text = normalize_text(
                features.at[feature_row_index, args.text_column]
            )
            coded_text = normalize_text(
                coded.at[source_row_index, args.text_column]
            )

            if feature_text != coded_text:
                text_mismatches.append(
                    {
                        "key": key,
                        "feature_text": feature_text,
                        "coded_text": coded_text,
                    }
                )

    if text_mismatches and not args.allow_text_mismatch:
        preview = pd.DataFrame(text_mismatches[:10]).to_string(index=False)
        raise ValueError(
            f"{len(text_mismatches)} text mismatches found:\n{preview}"
        )

    source_columns = choose_source_columns(
        features=features,
        coded=coded,
        key_columns=args.key_columns,
        text_column=args.text_column,
        column_mode=args.column_mode,
        explicit_columns=args.code_columns,
    )

    if not source_columns:
        source_only = [
            col for col in coded.columns if col not in features.columns
        ]
        raise ValueError(
            "No coding columns selected for merge. "
            f"Source-only columns were: {source_only}. "
            "Use --column-mode all-source-only or --code-columns explicitly."
        )

    merged = features.copy()

    for column in source_columns:
        values = []
        for key in feature_keys:
            source_row_index = coded_index.get(key)
            values.append(
                coded.at[source_row_index, column]
                if source_row_index is not None
                else pd.NA
            )
        merged[column] = values

    if len(merged) != len(features):
        raise RuntimeError(
            "Output row count changed unexpectedly during merge."
        )

    merged.to_csv(output_path, index=False, encoding="utf-8-sig")

    write_metadata(
        path=metadata_path,
        args=args,
        features_path=features_path,
        coded_path=coded_path,
        output_path=output_path,
        features=features,
        coded=coded,
        merged=merged,
        added_columns=source_columns,
        missing_keys=missing_keys,
        text_mismatch_count=len(text_mismatches),
    )

    print(f"Feature rows: {len(features)}")
    print(f"Coded-source rows: {len(coded)}")
    print(f"Output rows: {len(merged)}")
    print(f"Added coding columns: {len(source_columns)}")
    for column in source_columns:
        print(f"  - {column}")

    print(f"Missing coded keys: {len(missing_keys)}")
    print(f"Text mismatches: {len(text_mismatches)}")
    print(f"\nSaved merged file: {output_path}")
    print(f"Saved metadata: {metadata_path}")

    summary_columns = [
        col
        for col in [
            "temporal_orientation_pred",
            "modality_pred",
            "sensory_modality_pred",
            "needs_review",
        ]
        if col in merged.columns
    ]

    for column in summary_columns:
        print(f"\n=== {column} ===")
        print(merged[column].value_counts(dropna=False).to_string())

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
