from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, ttest_ind


OUTCOMES = [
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


def cohen_d(x: pd.Series, y: pd.Series) -> float:
    x = pd.to_numeric(x, errors="coerce").dropna()
    y = pd.to_numeric(y, errors="coerce").dropna()

    nx = len(x)
    ny = len(y)

    if nx < 2 or ny < 2:
        return np.nan

    sx = x.std(ddof=1)
    sy = y.std(ddof=1)

    pooled = np.sqrt(((nx - 1) * sx**2 + (ny - 1) * sy**2) / (nx + ny - 2))

    if pooled == 0 or not np.isfinite(pooled):
        return np.nan

    return (x.mean() - y.mean()) / pooled


def compare_two_groups(
    df: pd.DataFrame,
    group_col: str,
    group_a: str,
    group_b: str,
    outcome: str,
) -> dict:
    a = pd.to_numeric(df.loc[df[group_col] == group_a, outcome], errors="coerce").dropna()
    b = pd.to_numeric(df.loc[df[group_col] == group_b, outcome], errors="coerce").dropna()

    row = {
        "grouping": group_col,
        "group_a": group_a,
        "group_b": group_b,
        "outcome": outcome,
        "n_a": len(a),
        "n_b": len(b),
        "mean_a": a.mean() if len(a) else np.nan,
        "mean_b": b.mean() if len(b) else np.nan,
        "median_a": a.median() if len(a) else np.nan,
        "median_b": b.median() if len(b) else np.nan,
        "mean_diff_a_minus_b": a.mean() - b.mean() if len(a) and len(b) else np.nan,
        "cohen_d_a_minus_b": cohen_d(a, b),
        "ttest_p": np.nan,
        "mannwhitney_u": np.nan,
        "mannwhitney_p": np.nan,
    }

    if len(a) >= 2 and len(b) >= 2:
        try:
            t_res = ttest_ind(a, b, equal_var=False, nan_policy="omit")
            row["ttest_p"] = t_res.pvalue
        except Exception:
            pass

        try:
            u_res = mannwhitneyu(a, b, alternative="two-sided")
            row["mannwhitney_u"] = u_res.statistic
            row["mannwhitney_p"] = u_res.pvalue
        except Exception:
            pass

    return row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    input_path = Path(args.input)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(input_path)

    analysis = df[
        df["qc_include_primary"].astype(bool)
        & (~df["needs_review"].astype(bool))
        & (df["temporal_orientation_pred"] != "mixed_unclear")
        & (df["modality_pred"] != "mixed_unclear")
    ].copy()

    rows = []

    for outcome in OUTCOMES:
        if outcome not in analysis.columns:
            continue

        rows.append(
            compare_two_groups(
                analysis,
                group_col="temporal_orientation_pred",
                group_a="past",
                group_b="present_general",
                outcome=outcome,
            )
        )

        rows.append(
            compare_two_groups(
                analysis,
                group_col="modality_pred",
                group_a="real_events",
                group_b="assumptions_recommendations",
                outcome=outcome,
            )
        )

    results = pd.DataFrame(rows)
    results.to_csv(out_dir / "pilot_group_comparisons_v0_1.csv", index=False, encoding="utf-8-sig")

    analysis.to_csv(out_dir / "pilot_group_comparison_dataset_v0_1.csv", index=False, encoding="utf-8-sig")

    metadata = pd.DataFrame(
        [
            ("input_path", str(input_path)),
            ("rows_total", len(df)),
            ("rows_analysis", len(analysis)),
            ("temporal_comparison", "past vs present_general"),
            ("modality_comparison", "real_events vs assumptions_recommendations"),
            ("note", "Pilot descriptive comparison only; not intended as confirmatory inference."),
        ],
        columns=["key", "value"],
    )
    metadata.to_csv(out_dir / "pilot_group_comparisons_metadata_v0_1.csv", index=False, encoding="utf-8-sig")

    print("Saved outputs to:", out_dir)

    print("\n=== Analysis rows ===")
    print(len(analysis))

    print("\n=== Temporal counts ===")
    print(analysis["temporal_orientation_pred"].value_counts(dropna=False).to_string())

    print("\n=== Modality counts ===")
    print(analysis["modality_pred"].value_counts(dropna=False).to_string())

    print("\n=== Main comparisons: refined_blink_rate_per_min_all ===")
    main_res = results[results["outcome"] == "refined_blink_rate_per_min_all"]
    print(main_res.to_string(index=False))

    print("\n=== Main comparisons: gaze_ny_mean_all ===")
    gaze_res = results[results["outcome"] == "gaze_ny_mean_all"]
    print(gaze_res.to_string(index=False))


if __name__ == "__main__":
    main()