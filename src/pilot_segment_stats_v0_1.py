from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


VERSION = "v0.1"


OUTCOME_COLS = [
    "refined_blink_rate_per_min_all",
    "refined_blink_count_per_100_words",
    "gaze_nx_mean_all",
    "gaze_ny_mean_all",
    "ear_mean_all",
    "speech_rate_words_per_min",
    "valid_gaze_pct_all",
    "segment_duration_sec",
    "n_words",
]


def describe_by_group(df: pd.DataFrame, group_col: str, outcome_cols: list[str]) -> pd.DataFrame:
    rows = []

    for outcome in outcome_cols:
        if outcome not in df.columns:
            continue

        for group, g in df.groupby(group_col, dropna=False):
            x = pd.to_numeric(g[outcome], errors="coerce").dropna()

            rows.append(
                {
                    "grouping": group_col,
                    "group": group,
                    "outcome": outcome,
                    "n": len(x),
                    "mean": x.mean() if len(x) else pd.NA,
                    "sd": x.std(ddof=1) if len(x) > 1 else pd.NA,
                    "median": x.median() if len(x) else pd.NA,
                    "min": x.min() if len(x) else pd.NA,
                    "max": x.max() if len(x) else pd.NA,
                }
            )

    return pd.DataFrame(rows)


def make_analysis_flags(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df["analysis_include_primary_no_review"] = (
        df["qc_include_primary"].astype(bool)
        & (~df["needs_review"].astype(bool))
    )

    df["analysis_include_primary_clear_codes"] = (
        df["analysis_include_primary_no_review"]
        & (df["temporal_orientation_pred"] != "mixed_unclear")
        & (df["modality_pred"] != "mixed_unclear")
    )

    return df


def write_counts(df: pd.DataFrame, out_dir: Path) -> None:
    rows = []

    for flag in [
        "qc_include_primary",
        "qc_include_strict",
        "needs_review",
        "analysis_include_primary_no_review",
        "analysis_include_primary_clear_codes",
    ]:
        if flag in df.columns:
            counts = df[flag].value_counts(dropna=False)
            for value, n in counts.items():
                rows.append({"variable": flag, "value": value, "n": n})

    for col in ["temporal_orientation_pred", "modality_pred"]:
        counts = df[col].value_counts(dropna=False)
        for value, n in counts.items():
            rows.append({"variable": col, "value": value, "n": n})

    pd.DataFrame(rows).to_csv(out_dir / "pilot_segment_counts_v0_1.csv", index=False, encoding="utf-8-sig")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Coded segment-level feature CSV.")
    parser.add_argument("--out-dir", required=True, help="Output directory.")
    args = parser.parse_args()

    input_path = Path(args.input)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(input_path)
    df = make_analysis_flags(df)

    df.to_csv(out_dir / "pilot_segment_analysis_dataset_v0_1.csv", index=False, encoding="utf-8-sig")

    write_counts(df, out_dir)

    primary = df[df["analysis_include_primary_no_review"]].copy()
    clear = df[df["analysis_include_primary_clear_codes"]].copy()

    desc_temporal_primary = describe_by_group(
        primary,
        group_col="temporal_orientation_pred",
        outcome_cols=OUTCOME_COLS,
    )
    desc_modality_primary = describe_by_group(
        primary,
        group_col="modality_pred",
        outcome_cols=OUTCOME_COLS,
    )

    desc_temporal_clear = describe_by_group(
        clear,
        group_col="temporal_orientation_pred",
        outcome_cols=OUTCOME_COLS,
    )
    desc_modality_clear = describe_by_group(
        clear,
        group_col="modality_pred",
        outcome_cols=OUTCOME_COLS,
    )

    desc_temporal_primary.to_csv(
        out_dir / "descriptives_by_temporal_primary_no_review_v0_1.csv",
        index=False,
        encoding="utf-8-sig",
    )
    desc_modality_primary.to_csv(
        out_dir / "descriptives_by_modality_primary_no_review_v0_1.csv",
        index=False,
        encoding="utf-8-sig",
    )
    desc_temporal_clear.to_csv(
        out_dir / "descriptives_by_temporal_clear_codes_v0_1.csv",
        index=False,
        encoding="utf-8-sig",
    )
    desc_modality_clear.to_csv(
        out_dir / "descriptives_by_modality_clear_codes_v0_1.csv",
        index=False,
        encoding="utf-8-sig",
    )

    metadata = pd.DataFrame(
        [
            ("script_version", VERSION),
            ("input_path", str(input_path)),
            ("rows_total", len(df)),
            ("analysis_include_primary_no_review_n", len(primary)),
            ("analysis_include_primary_clear_codes_n", len(clear)),
            ("outcome_cols", "|".join(OUTCOME_COLS)),
        ],
        columns=["key", "value"],
    )
    metadata.to_csv(out_dir / "pilot_segment_stats_metadata_v0_1.csv", index=False, encoding="utf-8-sig")

    print("Saved outputs to:", out_dir)

    print("\n=== Total rows ===")
    print(len(df))

    print("\n=== Analysis samples ===")
    print("primary_no_review:", len(primary))
    print("clear_codes:", len(clear))

    print("\n=== Temporal counts, clear sample ===")
    print(clear["temporal_orientation_pred"].value_counts(dropna=False).to_string())

    print("\n=== Modality counts, clear sample ===")
    print(clear["modality_pred"].value_counts(dropna=False).to_string())

    print("\n=== Blink rate by temporal orientation, clear sample ===")
    tmp = desc_temporal_clear[
        desc_temporal_clear["outcome"] == "refined_blink_rate_per_min_all"
    ]
    print(tmp.to_string(index=False))

    print("\n=== Blink rate by modality, clear sample ===")
    tmp = desc_modality_clear[
        desc_modality_clear["outcome"] == "refined_blink_rate_per_min_all"
    ]
    print(tmp.to_string(index=False))


if __name__ == "__main__":
    main()