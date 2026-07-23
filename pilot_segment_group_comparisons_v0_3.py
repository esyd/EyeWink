#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Pilot-only segment-level group comparisons.

Version: v0.3

Purpose
-------
Diagnostic/descriptive comparison of coded segment-level features during
pipeline development. This script is NOT the confirmatory analysis.

Improvements over v0.1
----------------------
1. Temporal and modality analyses use separate hypothesis-specific datasets.
   A segment is not excluded from the temporal analysis merely because its
   modality code is mixed/uncertain, and vice versa.
2. H1 includes all three temporal categories:
   past, present_general, future_normative.
3. Primary-QC and strict-QC results are both produced.
4. Dimension-specific coding uncertainty is used when available.
5. Boolean columns are parsed safely.
6. Outputs explicitly label unadjusted tests as pilot-only diagnostics that
   ignore within-video clustering/repeated measures.
7. Dimension-specific review now applies all reconstructable YAML criteria:
   low confidence, score ties, close score margins, and mixed-marker evidence.
8. A combined needs_review flag is used only for residual dimension-neutral
   review cases, preventing uncertainty in one coding dimension from
   automatically excluding the other dimension.

Important
---------
Welch t tests and Mann-Whitney tests here are only technical pilot diagnostics.
They are not suitable as final confirmatory inference for the multi-video
within-speaker/repeated-measures design.
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, ttest_ind


VERSION = "v0.3"

TEMPORAL_GROUPS = [
    "past",
    "present_general",
    "future_normative",
]

MODALITY_GROUPS = [
    "real_events",
    "assumptions_recommendations",
]

OUTCOMES = [
    "gaze_ny_mean_all",
    "gaze_nx_mean_all",
    "refined_blink_rate_per_min_all",
    "refined_blink_count_per_100_words",
    "ear_mean_all",
    "speech_rate_words_per_min",
    "valid_gaze_pct_all",
    "segment_duration_sec",
    "n_words",
    "refined_blink_rate_per_min_speech",
    "refined_blink_rate_per_min_internal_pause",
]

PRIMARY_HYPOTHESES = [
    {
        "hypothesis": "H1",
        "grouping": "temporal_orientation_pred",
        "outcome": "gaze_ny_mean_all",
        "description": "Vertical gaze across temporal-orientation categories.",
    },
    {
        "hypothesis": "H2",
        "grouping": "modality_pred",
        "outcome": "gaze_ny_mean_all",
        "description": "Vertical gaze: real events vs assumptions/recommendations.",
    },
    {
        "hypothesis": "H3",
        "grouping": "modality_pred",
        "outcome": "refined_blink_rate_per_min_all",
        "description": "Blink rate: real events vs assumptions/recommendations.",
    },
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Pilot-only hypothesis-specific segment comparisons."
    )
    parser.add_argument("--input", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument(
        "--review-policy",
        choices=["dimension_specific", "combined", "none"],
        default="dimension_specific",
        help=(
            "dimension_specific: use temporal/modality uncertainty flags "
            "separately when available; combined: exclude needs_review=True "
            "for both analyses; none: ignore review flags but still exclude "
            "mixed_unclear categories."
        ),
    )
    parser.add_argument(
        "--min-test-n",
        type=int,
        default=2,
        help="Minimum observations per group for pilot diagnostic tests.",
    )
    parser.add_argument(
        "--confidence-threshold",
        type=float,
        default=0.5,
        help=(
            "Dimension-specific coding confidence below this value is "
            "review-excluded. Default: 0.5, matching the coding YAML."
        ),
    )
    return parser.parse_args()


def parse_bool_value(value) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if pd.isna(value):
        return False
    if isinstance(value, (int, float, np.integer, np.floating)):
        return bool(value)

    text = str(value).strip().lower()
    if text in {"true", "1", "yes", "y", "t"}:
        return True
    if text in {"false", "0", "no", "n", "f", "", "nan", "none"}:
        return False

    raise ValueError(f"Cannot parse boolean value: {value!r}")


def bool_series(df: pd.DataFrame, column: str, default: bool = False) -> pd.Series:
    if column not in df.columns:
        return pd.Series(default, index=df.index, dtype=bool)
    return df[column].map(parse_bool_value).astype(bool)


def require_columns(df: pd.DataFrame, columns: list[str]) -> None:
    missing = [col for col in columns if col not in df.columns]
    if missing:
        raise ValueError(
            f"Input is missing required columns: {missing}. "
            f"Available columns: {df.columns.tolist()}"
        )


def numeric_series(
    df: pd.DataFrame,
    column: str,
) -> pd.Series:
    if column not in df.columns:
        return pd.Series(np.nan, index=df.index, dtype=float)
    return pd.to_numeric(df[column], errors="coerce")


def dimension_review_evidence(
    df: pd.DataFrame,
    dimension: str,
    confidence_threshold: float,
) -> tuple[pd.Series, bool, dict[str, pd.Series]]:
    """
    Reconstruct dimension-specific review evidence from classifier outputs.

    The coding YAML requires review for low confidence, top-score ties,
    mixed markers, and short ambiguous segments. The current classifier output
    also exposes close-score-margin flags, which are treated as uncertainty.

    Short ambiguity has no dedicated dimension-specific output column. Residual
    combined needs_review cases not explained by either dimension are therefore
    treated as dimension-neutral in dimension_uncertain_mask().
    """
    if dimension == "temporal":
        confidence_col = "temporal_orientation_confidence"
        tie_col = "temporal_top_score_tie"
        close_col = "temporal_close_score_margin"
        mixed_score_cols = [
            "temporal_mixed_unclear_score",
            "temporal_mixed_unclear_rules_n",
        ]
    elif dimension == "modality":
        confidence_col = "modality_confidence"
        tie_col = "modality_top_score_tie"
        close_col = "modality_close_score_margin"
        mixed_score_cols = [
            "modality_mixed_unclear_score",
            "modality_mixed_unclear_rules_n",
        ]
    else:
        raise ValueError(f"Unknown dimension: {dimension}")

    evidence = pd.Series(False, index=df.index, dtype=bool)
    components: dict[str, pd.Series] = {}
    found_any = False

    if confidence_col in df.columns:
        confidence = numeric_series(df, confidence_col)
        low_confidence = confidence.isna() | (confidence < confidence_threshold)
        components["low_confidence"] = low_confidence
        evidence = evidence | low_confidence
        found_any = True
    else:
        components["low_confidence"] = pd.Series(
            False, index=df.index, dtype=bool
        )

    for label, column in [
        ("top_score_tie", tie_col),
        ("close_score_margin", close_col),
    ]:
        if column in df.columns:
            mask = bool_series(df, column, default=False)
            found_any = True
        else:
            mask = pd.Series(False, index=df.index, dtype=bool)
        components[label] = mask
        evidence = evidence | mask

    mixed_markers = pd.Series(False, index=df.index, dtype=bool)
    for column in mixed_score_cols:
        if column in df.columns:
            values = numeric_series(df, column).fillna(0)
            mixed_markers = mixed_markers | (values > 0)
            found_any = True

    components["mixed_markers"] = mixed_markers
    evidence = evidence | mixed_markers

    return evidence, found_any, components


def dimension_uncertain_mask(
    df: pd.DataFrame,
    dimension: str,
    policy: str,
    confidence_threshold: float,
) -> pd.Series:
    if policy == "none":
        return pd.Series(False, index=df.index, dtype=bool)

    combined_review = bool_series(df, "needs_review", default=False)

    if policy == "combined":
        return combined_review

    own_evidence, own_found, _ = dimension_review_evidence(
        df=df,
        dimension=dimension,
        confidence_threshold=confidence_threshold,
    )

    other_dimension = "modality" if dimension == "temporal" else "temporal"
    other_evidence, other_found, _ = dimension_review_evidence(
        df=df,
        dimension=other_dimension,
        confidence_threshold=confidence_threshold,
    )

    if not own_found:
        # Safe fallback when the coded file lacks dimension-specific evidence.
        return combined_review

    # A combined review flag that is explained only by the other coding
    # dimension must not exclude the current dimension. Residual review cases
    # unexplained by either dimension are treated as dimension-neutral
    # (for example, short ambiguous segments).
    if other_found:
        residual_neutral_review = (
            combined_review & ~own_evidence & ~other_evidence
        )
    else:
        residual_neutral_review = pd.Series(
            False, index=df.index, dtype=bool
        )

    return own_evidence | residual_neutral_review


def prepare_dataset(
    df: pd.DataFrame,
    dimension: str,
    qc_column: str,
    review_policy: str,
    confidence_threshold: float,
) -> pd.DataFrame:
    qc_mask = bool_series(df, qc_column, default=False)

    if dimension == "temporal":
        group_col = "temporal_orientation_pred"
        allowed = TEMPORAL_GROUPS
    elif dimension == "modality":
        group_col = "modality_pred"
        allowed = MODALITY_GROUPS
    else:
        raise ValueError(f"Unknown dimension: {dimension}")

    uncertain = dimension_uncertain_mask(
        df=df,
        dimension=dimension,
        policy=review_policy,
        confidence_threshold=confidence_threshold,
    )

    usable_category = df[group_col].isin(allowed)

    out = df.loc[qc_mask & usable_category & ~uncertain].copy()
    out["pilot_analysis_dimension"] = dimension
    out["pilot_qc_column"] = qc_column
    out["pilot_review_policy"] = review_policy
    out["pilot_confidence_threshold"] = confidence_threshold
    return out


def cohen_d(x: pd.Series, y: pd.Series) -> float:
    x = pd.to_numeric(x, errors="coerce").dropna()
    y = pd.to_numeric(y, errors="coerce").dropna()

    nx = len(x)
    ny = len(y)

    if nx < 2 or ny < 2:
        return np.nan

    sx = x.std(ddof=1)
    sy = y.std(ddof=1)

    pooled_variance = (
        ((nx - 1) * sx**2 + (ny - 1) * sy**2)
        / (nx + ny - 2)
    )
    if pooled_variance < 0 or not np.isfinite(pooled_variance):
        return np.nan

    pooled = np.sqrt(pooled_variance)
    if pooled == 0 or not np.isfinite(pooled):
        return np.nan

    return float((x.mean() - y.mean()) / pooled)


def hedges_g(x: pd.Series, y: pd.Series) -> float:
    d = cohen_d(x, y)
    nx = pd.to_numeric(x, errors="coerce").dropna().shape[0]
    ny = pd.to_numeric(y, errors="coerce").dropna().shape[0]

    if not np.isfinite(d) or nx + ny <= 3:
        return np.nan

    correction = 1 - 3 / (4 * (nx + ny) - 9)
    return float(d * correction)


def describe_groups(
    df: pd.DataFrame,
    grouping: str,
    groups: list[str],
    outcomes: list[str],
    qc_label: str,
) -> pd.DataFrame:
    rows: list[dict] = []

    for outcome in outcomes:
        if outcome not in df.columns:
            continue

        for group in groups:
            values = pd.to_numeric(
                df.loc[df[grouping] == group, outcome],
                errors="coerce",
            ).dropna()

            rows.append(
                {
                    "script_version": VERSION,
                    "qc_dataset": qc_label,
                    "grouping": grouping,
                    "group": group,
                    "outcome": outcome,
                    "n": int(len(values)),
                    "mean": values.mean() if len(values) else np.nan,
                    "sd": values.std(ddof=1) if len(values) >= 2 else np.nan,
                    "median": values.median() if len(values) else np.nan,
                    "q1": values.quantile(0.25) if len(values) else np.nan,
                    "q3": values.quantile(0.75) if len(values) else np.nan,
                    "min": values.min() if len(values) else np.nan,
                    "max": values.max() if len(values) else np.nan,
                }
            )

    return pd.DataFrame(rows)


def compare_pair(
    df: pd.DataFrame,
    grouping: str,
    group_a: str,
    group_b: str,
    outcome: str,
    qc_label: str,
    min_test_n: int,
) -> dict:
    a = pd.to_numeric(
        df.loc[df[grouping] == group_a, outcome],
        errors="coerce",
    ).dropna()
    b = pd.to_numeric(
        df.loc[df[grouping] == group_b, outcome],
        errors="coerce",
    ).dropna()

    row = {
        "script_version": VERSION,
        "qc_dataset": qc_label,
        "grouping": grouping,
        "group_a": group_a,
        "group_b": group_b,
        "outcome": outcome,
        "n_a": int(len(a)),
        "n_b": int(len(b)),
        "mean_a": a.mean() if len(a) else np.nan,
        "mean_b": b.mean() if len(b) else np.nan,
        "median_a": a.median() if len(a) else np.nan,
        "median_b": b.median() if len(b) else np.nan,
        "mean_diff_a_minus_b": (
            a.mean() - b.mean() if len(a) and len(b) else np.nan
        ),
        "median_diff_a_minus_b": (
            a.median() - b.median() if len(a) and len(b) else np.nan
        ),
        "cohen_d_a_minus_b": cohen_d(a, b),
        "hedges_g_a_minus_b": hedges_g(a, b),
        "welch_t": np.nan,
        "welch_df": np.nan,
        "welch_p": np.nan,
        "mannwhitney_u": np.nan,
        "mannwhitney_p": np.nan,
        "test_status": "insufficient_n",
        "inference_note": (
            "Pilot-only unadjusted segment-level diagnostic; "
            "ignores clustering/repeated measures."
        ),
    }

    if len(a) >= min_test_n and len(b) >= min_test_n:
        try:
            result = ttest_ind(
                a,
                b,
                equal_var=False,
                nan_policy="omit",
            )
            row["welch_t"] = float(result.statistic)
            row["welch_p"] = float(result.pvalue)

            # Welch-Satterthwaite df.
            va = a.var(ddof=1)
            vb = b.var(ddof=1)
            numerator = (va / len(a) + vb / len(b)) ** 2
            denominator = (
                (va / len(a)) ** 2 / (len(a) - 1)
                + (vb / len(b)) ** 2 / (len(b) - 1)
            )
            row["welch_df"] = (
                float(numerator / denominator)
                if denominator > 0
                else np.nan
            )
        except Exception:
            pass

        try:
            result = mannwhitneyu(
                a,
                b,
                alternative="two-sided",
            )
            row["mannwhitney_u"] = float(result.statistic)
            row["mannwhitney_p"] = float(result.pvalue)
        except Exception:
            pass

        row["test_status"] = "computed_pilot_diagnostic"

    return row


def pairwise_results(
    df: pd.DataFrame,
    grouping: str,
    groups: list[str],
    outcomes: list[str],
    qc_label: str,
    min_test_n: int,
) -> pd.DataFrame:
    rows: list[dict] = []

    for outcome in outcomes:
        if outcome not in df.columns:
            continue

        for group_a, group_b in itertools.combinations(groups, 2):
            rows.append(
                compare_pair(
                    df=df,
                    grouping=grouping,
                    group_a=group_a,
                    group_b=group_b,
                    outcome=outcome,
                    qc_label=qc_label,
                    min_test_n=min_test_n,
                )
            )

    return pd.DataFrame(rows)


def hypothesis_summary(
    pairwise: pd.DataFrame,
    descriptives: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[dict] = []

    for spec in PRIMARY_HYPOTHESES:
        grouping = spec["grouping"]
        outcome = spec["outcome"]

        for qc_label in ["primary", "strict"]:
            desc_subset = descriptives[
                (descriptives["qc_dataset"] == qc_label)
                & (descriptives["grouping"] == grouping)
                & (descriptives["outcome"] == outcome)
            ]
            pair_subset = pairwise[
                (pairwise["qc_dataset"] == qc_label)
                & (pairwise["grouping"] == grouping)
                & (pairwise["outcome"] == outcome)
            ]

            rows.append(
                {
                    "script_version": VERSION,
                    "hypothesis": spec["hypothesis"],
                    "description": spec["description"],
                    "qc_dataset": qc_label,
                    "grouping": grouping,
                    "outcome": outcome,
                    "group_descriptives_json": desc_subset[
                        ["group", "n", "mean", "sd", "median", "q1", "q3"]
                    ].to_json(orient="records", force_ascii=False),
                    "pairwise_results_json": pair_subset[
                        [
                            "group_a",
                            "group_b",
                            "n_a",
                            "n_b",
                            "mean_diff_a_minus_b",
                            "cohen_d_a_minus_b",
                            "hedges_g_a_minus_b",
                            "welch_p",
                            "mannwhitney_p",
                            "test_status",
                        ]
                    ].to_json(orient="records", force_ascii=False),
                    "interpretation_scope": (
                        "Pilot pipeline diagnostic only; not confirmatory inference."
                    ),
                }
            )

    return pd.DataFrame(rows)


def write_metadata(
    path: Path,
    args: argparse.Namespace,
    input_path: Path,
    df: pd.DataFrame,
    datasets: dict[str, pd.DataFrame],
) -> None:
    rows = [
        ("script_version", VERSION),
        ("input_path", str(input_path)),
        ("rows_total", len(df)),
        ("review_policy", args.review_policy),
        ("confidence_threshold", args.confidence_threshold),
        ("min_test_n", args.min_test_n),
        (
            "analysis_scope",
            "pilot descriptive/diagnostic only; not confirmatory inference",
        ),
        (
            "dependence_warning",
            "segment-level tests ignore within-video clustering and repeated measures",
        ),
        (
            "temporal_filter_rule",
            "QC pass + usable temporal category + confidence/tie/close-margin/mixed-marker temporal review pass + residual neutral review pass",
        ),
        (
            "modality_filter_rule",
            "QC pass + usable modality category + confidence/tie/close-margin/mixed-marker modality review pass + residual neutral review pass",
        ),
    ]

    for name, dataset in datasets.items():
        rows.append((f"rows_{name}", len(dataset)))

    pd.DataFrame(rows, columns=["key", "value"]).to_csv(
        path, index=False, encoding="utf-8-sig"
    )


def main() -> int:
    args = parse_args()
    input_path = Path(args.input)
    out_dir = Path(args.out_dir)

    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(input_path)

    require_columns(
        df,
        [
            "segment_id",
            "qc_include_primary",
            "qc_include_strict",
            "temporal_orientation_pred",
            "modality_pred",
        ],
    )

    datasets = {
        "temporal_primary": prepare_dataset(
            df,
            "temporal",
            "qc_include_primary",
            args.review_policy,
            args.confidence_threshold,
        ),
        "temporal_strict": prepare_dataset(
            df,
            "temporal",
            "qc_include_strict",
            args.review_policy,
            args.confidence_threshold,
        ),
        "modality_primary": prepare_dataset(
            df,
            "modality",
            "qc_include_primary",
            args.review_policy,
            args.confidence_threshold,
        ),
        "modality_strict": prepare_dataset(
            df,
            "modality",
            "qc_include_strict",
            args.review_policy,
            args.confidence_threshold,
        ),
    }

    for name, dataset in datasets.items():
        dataset.to_csv(
            out_dir / f"pilot_dataset_{name}_v0_3.csv",
            index=False,
            encoding="utf-8-sig",
        )

    descriptive_frames = []
    pairwise_frames = []

    for qc_label in ["primary", "strict"]:
        temporal = datasets[f"temporal_{qc_label}"]
        modality = datasets[f"modality_{qc_label}"]

        descriptive_frames.append(
            describe_groups(
                temporal,
                "temporal_orientation_pred",
                TEMPORAL_GROUPS,
                OUTCOMES,
                qc_label,
            )
        )
        descriptive_frames.append(
            describe_groups(
                modality,
                "modality_pred",
                MODALITY_GROUPS,
                OUTCOMES,
                qc_label,
            )
        )

        pairwise_frames.append(
            pairwise_results(
                temporal,
                "temporal_orientation_pred",
                TEMPORAL_GROUPS,
                OUTCOMES,
                qc_label,
                args.min_test_n,
            )
        )
        pairwise_frames.append(
            pairwise_results(
                modality,
                "modality_pred",
                MODALITY_GROUPS,
                OUTCOMES,
                qc_label,
                args.min_test_n,
            )
        )

    descriptives = pd.concat(descriptive_frames, ignore_index=True)
    pairwise = pd.concat(pairwise_frames, ignore_index=True)
    hypotheses = hypothesis_summary(pairwise, descriptives)

    descriptives.to_csv(
        out_dir / "pilot_group_descriptives_v0_3.csv",
        index=False,
        encoding="utf-8-sig",
    )
    pairwise.to_csv(
        out_dir / "pilot_pairwise_diagnostics_v0_3.csv",
        index=False,
        encoding="utf-8-sig",
    )
    hypotheses.to_csv(
        out_dir / "pilot_primary_hypothesis_summary_v0_3.csv",
        index=False,
        encoding="utf-8-sig",
    )

    write_metadata(
        out_dir / "pilot_group_comparisons_metadata_v0_3.csv",
        args=args,
        input_path=input_path,
        df=df,
        datasets=datasets,
    )

    print(f"Saved outputs to: {out_dir}")
    print(f"Review policy: {args.review_policy}\nConfidence threshold: {args.confidence_threshold}")

    print("\n=== Dataset rows ===")
    for name, dataset in datasets.items():
        print(f"{name}: {len(dataset)}")

    print("\n=== Primary temporal counts ===")
    print(
        datasets["temporal_primary"]["temporal_orientation_pred"]
        .value_counts(dropna=False)
        .reindex(TEMPORAL_GROUPS, fill_value=0)
        .to_string()
    )

    print("\n=== Primary modality counts ===")
    print(
        datasets["modality_primary"]["modality_pred"]
        .value_counts(dropna=False)
        .reindex(MODALITY_GROUPS, fill_value=0)
        .to_string()
    )

    print("\n=== Primary hypothesis diagnostics ===")
    display = pairwise[
        (
            (pairwise["grouping"] == "temporal_orientation_pred")
            & (pairwise["outcome"] == "gaze_ny_mean_all")
        )
        | (
            (pairwise["grouping"] == "modality_pred")
            & pairwise["outcome"].isin(
                ["gaze_ny_mean_all", "refined_blink_rate_per_min_all"]
            )
        )
    ].copy()

    print(
        display[
            [
                "qc_dataset",
                "grouping",
                "group_a",
                "group_b",
                "outcome",
                "n_a",
                "n_b",
                "mean_diff_a_minus_b",
                "hedges_g_a_minus_b",
                "welch_p",
                "mannwhitney_p",
                "test_status",
            ]
        ].to_string(index=False)
    )

    print(
        "\nNOTE: These are pilot-only unadjusted segment-level diagnostics. "
        "They are not confirmatory inference."
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
