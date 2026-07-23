from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


EXPECTED_LABELS = [
    "true_blink",
    "prolonged_closure",
    "tracking_artifact",
    "unclear",
]


def load_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")

    df = pd.read_csv(path)

    required = {
        "qc_index",
        "stratum",
        "manual_label",
        "notes",
        "blink_start_sec",
        "blink_end_sec",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    df["manual_label"] = df["manual_label"].astype("string").str.strip()
    df["notes"] = df["notes"].astype("string").fillna("").str.strip()

    return df


def summarize_qc(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    label_counts = (
        df["manual_label"]
        .value_counts(dropna=False)
        .rename_axis("manual_label")
        .reset_index(name="n")
    )

    by_stratum = pd.crosstab(
        df["stratum"],
        df["manual_label"],
        margins=True,
    ).reset_index()

    proportions = (
        pd.crosstab(
            df["stratum"],
            df["manual_label"],
            normalize="index",
        )
        .round(4)
        .reset_index()
    )

    return label_counts, by_stratum, proportions


def estimate_full_candidates(
    qc_df: pd.DataFrame,
    full_blinks_path: Path | None,
) -> pd.DataFrame | None:
    if full_blinks_path is None:
        return None

    if not full_blinks_path.exists():
        raise FileNotFoundError(f"Full blink file not found: {full_blinks_path}")

    full = pd.read_csv(full_blinks_path)

    if "approx_frames" not in full.columns:
        if {"blink_start_sec", "blink_end_sec"}.issubset(full.columns):
            full["duration_sec"] = full["blink_end_sec"] - full["blink_start_sec"]
            full["approx_frames"] = (full["duration_sec"] * 25).round().astype(int)
        else:
            raise ValueError(
                "Full blink file needs either approx_frames or blink_start_sec/blink_end_sec."
            )

    def make_stratum(frames: int) -> str:
        if frames <= 3:
            return "2_3_frames"
        if frames <= 6:
            return "4_6_frames"
        if frames <= 10:
            return "7_10_frames"
        return "gt_10_frames"

    full["stratum"] = full["approx_frames"].astype(int).map(make_stratum)

    full_strata = (
        full["stratum"]
        .value_counts()
        .rename_axis("stratum")
        .reset_index(name="n_full_candidates")
    )

    qc_props = (
        pd.crosstab(
            qc_df["stratum"],
            qc_df["manual_label"],
            normalize="index",
        )
        .reset_index()
    )

    est = full_strata.merge(qc_props, on="stratum", how="left")

    for label in EXPECTED_LABELS:
        if label not in est.columns:
            est[label] = 0.0
        est[f"estimated_{label}_n"] = est["n_full_candidates"] * est[label]

    ordered_cols = [
        "stratum",
        "n_full_candidates",
        *EXPECTED_LABELS,
        *[f"estimated_{label}_n" for label in EXPECTED_LABELS],
    ]

    est = est[ordered_cols].sort_values("stratum").reset_index(drop=True)

    total = {
        "stratum": "TOTAL",
        "n_full_candidates": est["n_full_candidates"].sum(),
    }

    for label in EXPECTED_LABELS:
        total[f"estimated_{label}_n"] = est[f"estimated_{label}_n"].sum()
        total[label] = total[f"estimated_{label}_n"] / total["n_full_candidates"]

    est = pd.concat([est, pd.DataFrame([total])], ignore_index=True)

    return est.round(4)


def extract_note_flags(df: pd.DataFrame) -> pd.DataFrame:
    notes_lower = df["notes"].str.lower()

    out = df.copy()
    out["note_downward_gaze"] = notes_lower.str.contains(
        "downward|looking down|погляд вниз", regex=True, na=False
    )
    out["note_overextended"] = notes_lower.str.contains(
        "overextended|too long|merged|довг", regex=True, na=False
    )
    out["note_blink_cluster"] = notes_lower.str.contains(
        "cluster|two|double|послідов", regex=True, na=False
    )
    out["note_partial_or_half_lowered"] = notes_lower.str.contains(
        "partial|half|lowered|напів|частков", regex=True, na=False
    )

    flag_cols = [
        "note_downward_gaze",
        "note_overextended",
        "note_blink_cluster",
        "note_partial_or_half_lowered",
    ]

    summary = (
        out[flag_cols]
        .sum()
        .rename_axis("note_flag")
        .reset_index(name="n")
    )

    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--qc", required=True, help="Path to filled blink QC CSV.")
    parser.add_argument(
        "--full-blinks",
        default=None,
        help="Optional path to full blink candidate CSV.",
    )
    parser.add_argument("--out-dir", required=True, help="Output directory.")
    args = parser.parse_args()

    qc_path = Path(args.qc)
    full_blinks_path = Path(args.full_blinks) if args.full_blinks else None
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_csv(qc_path)

    missing = df[df["manual_label"].isna() | (df["manual_label"] == "")]
    if len(missing) > 0:
        print("\nWARNING: Missing manual labels:")
        print(
            missing[
                ["qc_index", "stratum", "blink_start_sec", "blink_end_sec"]
            ].to_string(index=False)
        )

    label_counts, by_stratum, proportions = summarize_qc(df)
    note_flags = extract_note_flags(df)
    full_estimate = estimate_full_candidates(df, full_blinks_path)

    label_counts.to_csv(out_dir / "blink_qc_label_counts_v0_1.csv", index=False)
    by_stratum.to_csv(out_dir / "blink_qc_by_stratum_v0_1.csv", index=False)
    proportions.to_csv(out_dir / "blink_qc_proportions_by_stratum_v0_1.csv", index=False)
    note_flags.to_csv(out_dir / "blink_qc_note_flags_v0_1.csv", index=False)

    if full_estimate is not None:
        full_estimate.to_csv(out_dir / "blink_qc_weighted_full_estimate_v0_1.csv", index=False)

    non_true = df[df["manual_label"] != "true_blink"]
    non_true.to_csv(out_dir / "blink_qc_non_true_cases_v0_1.csv", index=False)

    print("\n=== Manual label counts ===")
    print(label_counts.to_string(index=False))

    print("\n=== Manual label by stratum ===")
    print(by_stratum.to_string(index=False))

    print("\n=== Proportions by stratum ===")
    print(proportions.to_string(index=False))

    print("\n=== Note flags ===")
    print(note_flags.to_string(index=False))

    if full_estimate is not None:
        print("\n=== Weighted estimate for full candidate set ===")
        print(full_estimate.to_string(index=False))

    print("\nSaved outputs to:")
    print(out_dir)


if __name__ == "__main__":
    main()