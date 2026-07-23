from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


VERSION = "v0.1"


CONTENT_CODE_CANDIDATES = [
    "temporal_orientation_pred",
    "temporal_orientation",
    "modality_pred",
    "modality",
    "needs_review",
    "rule_confidence",
    "confidence",
    "matched_rules",
    "review_reason",
]


def load_csv(path: Path, label: str) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"{label} file not found: {path}")
    return pd.read_csv(path)


def normalize_segment_id(df: pd.DataFrame, label: str) -> pd.DataFrame:
    df = df.copy()

    if "segment_id" not in df.columns:
        for candidate in ["id", "seg_id", "segment", "segment_index"]:
            if candidate in df.columns:
                df["segment_id"] = df[candidate]
                break

    if "segment_id" not in df.columns:
        raise ValueError(
            f"{label} file has no segment_id column. "
            f"Available columns: {df.columns.tolist()}"
        )

    df["segment_id"] = pd.to_numeric(df["segment_id"], errors="coerce").astype("Int64")

    if df["segment_id"].isna().any():
        bad = df[df["segment_id"].isna()]
        raise ValueError(
            f"{label} file has rows with invalid segment_id. "
            f"Example rows: {bad.head(5).to_dict(orient='records')}"
        )

    return df


def choose_content_columns(content: pd.DataFrame) -> list[str]:
    cols = ["segment_id"]

    for col in CONTENT_CODE_CANDIDATES:
        if col in content.columns:
            cols.append(col)

    # Keep text from content file only if feature file does not already have it.
    for col in ["text", "segment_text"]:
        if col in content.columns and col not in cols:
            cols.append(col)

    return cols


def standardize_content_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Prefer final names without "_pred" for analysis.
    if "temporal_orientation" not in df.columns and "temporal_orientation_pred" in df.columns:
        df["temporal_orientation"] = df["temporal_orientation_pred"]

    if "modality" not in df.columns and "modality_pred" in df.columns:
        df["modality"] = df["modality_pred"]

    if "rule_confidence" not in df.columns and "confidence" in df.columns:
        df["rule_confidence"] = df["confidence"]

    if "needs_review" in df.columns:
        if df["needs_review"].dtype == object:
            df["needs_review"] = (
                df["needs_review"]
                .astype(str)
                .str.strip()
                .str.lower()
                .map({
                    "true": True,
                    "false": False,
                    "1": True,
                    "0": False,
                    "yes": True,
                    "no": False,
                    "nan": pd.NA,
                })
            )

    return df


def merge_features_with_codes(features: pd.DataFrame, content: pd.DataFrame) -> pd.DataFrame:
    features = normalize_segment_id(features, "features")
    content = normalize_segment_id(content, "content codes")
    content = standardize_content_columns(content)

    content_cols = choose_content_columns(content)
    content_small = content[content_cols].copy()

    duplicated = content_small["segment_id"].duplicated().sum()
    if duplicated:
        raise ValueError(f"Content-code file has duplicated segment_id values: {duplicated}")

    merged = features.merge(
        content_small,
        on="segment_id",
        how="left",
        suffixes=("", "_content"),
        validate="one_to_one",
    )

    if "text_content" in merged.columns and "text" in merged.columns:
        merged = merged.drop(columns=["text_content"])

    return merged


def add_analysis_flags(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    if "qc_include_primary" not in df.columns:
        df["qc_include_primary"] = True

    if "qc_include_strict" not in df.columns:
        df["qc_include_strict"] = df["qc_include_primary"]

    if "needs_review" not in df.columns:
        df["needs_review"] = pd.NA

    df["content_code_available"] = False

    if "temporal_orientation" in df.columns:
        df["content_code_available"] = df["content_code_available"] | df["temporal_orientation"].notna()

    if "modality" in df.columns:
        df["content_code_available"] = df["content_code_available"] | df["modality"].notna()

    # Main analysis: technically valid segment + content code available + not marked for review.
    needs_review_bool = df["needs_review"].fillna(False).astype(bool)

    df["analysis_include_primary"] = (
        df["qc_include_primary"].astype(bool)
        & df["content_code_available"].astype(bool)
        & ~needs_review_bool
    )

    df["analysis_include_strict"] = (
        df["qc_include_strict"].astype(bool)
        & df["content_code_available"].astype(bool)
        & ~needs_review_bool
    )

    return df


def write_metadata(
    path: Path,
    features_path: Path,
    content_path: Path,
    output_path: Path,
    df: pd.DataFrame,
) -> None:
    rows = [
        ("script_version", VERSION),
        ("features_path", str(features_path)),
        ("content_codes_path", str(content_path)),
        ("output_path", str(output_path)),
        ("rows", len(df)),
        ("content_code_available_n", int(df["content_code_available"].sum())),
        ("qc_include_primary_n", int(df["qc_include_primary"].sum())),
        ("qc_include_strict_n", int(df["qc_include_strict"].sum())),
        ("analysis_include_primary_n", int(df["analysis_include_primary"].sum())),
        ("analysis_include_strict_n", int(df["analysis_include_strict"].sum())),
        (
            "analysis_include_primary_rule",
            "qc_include_primary AND content_code_available AND NOT needs_review",
        ),
        (
            "analysis_include_strict_rule",
            "qc_include_strict AND content_code_available AND NOT needs_review",
        ),
    ]

    for col in ["temporal_orientation", "modality", "needs_review"]:
        if col in df.columns:
            rows.append((f"{col}_counts", df[col].value_counts(dropna=False).to_dict()))

    pd.DataFrame(rows, columns=["key", "value"]).to_csv(path, index=False, encoding="utf-8-sig")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", required=True, help="Segment-level features CSV.")
    parser.add_argument("--content-codes", required=True, help="Transcript content coding CSV.")
    parser.add_argument("--output", required=True, help="Merged output CSV.")
    parser.add_argument("--metadata-output", required=True, help="Metadata output CSV.")
    args = parser.parse_args()

    features_path = Path(args.features)
    content_path = Path(args.content_codes)
    output_path = Path(args.output)
    metadata_path = Path(args.metadata_output)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)

    features = load_csv(features_path, "features")
    content = load_csv(content_path, "content codes")

    merged = merge_features_with_codes(features, content)
    merged = add_analysis_flags(merged)

    merged.to_csv(output_path, index=False, encoding="utf-8-sig")

    write_metadata(
        path=metadata_path,
        features_path=features_path,
        content_path=content_path,
        output_path=output_path,
        df=merged,
    )

    print(f"Saved merged file: {output_path}")
    print(f"Saved metadata: {metadata_path}")

    print("\n=== Rows ===")
    print(len(merged))

    print("\n=== Content availability ===")
    print(merged["content_code_available"].value_counts(dropna=False).to_string())

    print("\n=== QC / analysis inclusion ===")
    print("qc_include_primary:", int(merged["qc_include_primary"].sum()))
    print("qc_include_strict:", int(merged["qc_include_strict"].sum()))
    print("analysis_include_primary:", int(merged["analysis_include_primary"].sum()))
    print("analysis_include_strict:", int(merged["analysis_include_strict"].sum()))

    for col in ["temporal_orientation", "modality", "needs_review"]:
        if col in merged.columns:
            print(f"\n=== {col} ===")
            print(merged[col].value_counts(dropna=False).to_string())

    print("\n=== Missing content codes ===")
    missing = merged[~merged["content_code_available"]]
    if len(missing) == 0:
        print("None")
    else:
        cols = [c for c in ["segment_id", "t_start", "t_end", "text"] if c in missing.columns]
        print(missing[cols].to_string(index=False))

    print("\n=== Included rows by content category ===")
    included = merged[merged["analysis_include_primary"]]
    if {"temporal_orientation", "modality"}.issubset(included.columns):
        print(pd.crosstab(included["temporal_orientation"], included["modality"], margins=True).to_string())


if __name__ == "__main__":
    main()