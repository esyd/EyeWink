#!/usr/bin/env python
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import kruskal, chi2_contingency, spearmanr

CONTINUOUS_OUTCOMES = ["gaze_nx_mean", "gaze_ny_mean", "blink_count"]
MARKER_SCORES = [
    "past_score",
    "present_general_score",
    "future_normative_score",
    "real_event_score",
    "assumptions_recommendations_score",
    "matched_rules_n_all",
]


def add_gaze_y_majority(df: pd.DataFrame) -> pd.DataFrame:
    if "gaze_y_majority" in df.columns:
        return df
    cols = ["gaze_y_up_pct", "gaze_y_center_pct", "gaze_y_down_pct"]
    if not all(c in df.columns for c in cols):
        return df

    def majority_y(row):
        vals = {
            "up": float(row["gaze_y_up_pct"]),
            "center": float(row["gaze_y_center_pct"]),
            "down": float(row["gaze_y_down_pct"]),
        }
        return max(vals, key=vals.get)

    df["gaze_y_majority"] = df.apply(majority_y, axis=1)
    return df


def boolean_needs_review(series: pd.Series) -> pd.Series:
    return series.astype(str).str.lower().isin(["true", "1", "yes"])


def filter_category_data(
    df: pd.DataFrame,
    category_col: str,
    confidence_col: str,
    exclude_needs_review: bool = True,
    min_confidence: float | None = None,
) -> pd.DataFrame:
    out = df.copy()
    out = out[out[category_col].notna()]
    out = out[out[category_col] != "mixed_unclear"]

    if exclude_needs_review and "needs_review" in out.columns:
        out = out[~boolean_needs_review(out["needs_review"])]

    if min_confidence is not None and confidence_col in out.columns:
        conf = pd.to_numeric(out[confidence_col], errors="coerce")
        out = out[conf >= min_confidence]

    if "frames" in out.columns:
        frames = pd.to_numeric(out["frames"], errors="coerce")
        out = out[frames > 0]

    return out


def kruskal_result(df: pd.DataFrame, feature: str, variable: str) -> dict | None:
    if feature not in df.columns or variable not in df.columns:
        return None

    tmp = df[[feature, variable]].copy()
    tmp[variable] = pd.to_numeric(tmp[variable], errors="coerce")
    tmp = tmp.dropna()

    groups = []
    labels = []
    ns = []

    for label, sub in tmp.groupby(feature):
        vals = sub[variable].to_numpy(dtype=float)
        if len(vals) > 0:
            groups.append(vals)
            labels.append(str(label))
            ns.append(len(vals))

    if len(groups) < 2:
        return {
            "test": "kruskal",
            "feature": feature,
            "variable": variable,
            "status": "skipped_less_than_two_groups",
            "groups": "|".join(labels),
            "group_ns": "|".join(map(str, ns)),
            "n_total": int(sum(ns)),
        }

    try:
        h, p = kruskal(*groups)
        return {
            "test": "kruskal",
            "feature": feature,
            "variable": variable,
            "H": float(h),
            "p": float(p),
            "status": "ok",
            "groups": "|".join(labels),
            "group_ns": "|".join(map(str, ns)),
            "n_total": int(sum(ns)),
        }
    except Exception as e:
        return {
            "test": "kruskal",
            "feature": feature,
            "variable": variable,
            "status": "error",
            "error": str(e),
            "groups": "|".join(labels),
            "group_ns": "|".join(map(str, ns)),
            "n_total": int(sum(ns)),
        }


def chi_square_result(df: pd.DataFrame, feature: str, variable: str, out_dir: Path, suffix: str) -> dict | None:
    if feature not in df.columns or variable not in df.columns:
        return None

    tmp = df[[feature, variable]].dropna()
    if tmp[feature].nunique() < 2 or tmp[variable].nunique() < 2:
        return {
            "test": "chi2",
            "feature": feature,
            "variable": variable,
            "status": "skipped_less_than_two_levels",
            "n_total": int(len(tmp)),
        }

    ct = pd.crosstab(tmp[feature], tmp[variable])
    ct_path = out_dir / f"stats_ct_{feature}_vs_{variable}_{suffix}.csv"
    ct.to_csv(ct_path, encoding="utf-8")

    try:
        chi2, p, dof, expected = chi2_contingency(ct.to_numpy())
        return {
            "test": "chi2",
            "feature": feature,
            "variable": variable,
            "chi2": float(chi2),
            "dof": int(dof),
            "p": float(p),
            "status": "ok",
            "n_total": int(ct.to_numpy().sum()),
            "contingency_table": str(ct_path),
        }
    except Exception as e:
        return {
            "test": "chi2",
            "feature": feature,
            "variable": variable,
            "status": "error",
            "error": str(e),
            "n_total": int(ct.to_numpy().sum()),
            "contingency_table": str(ct_path),
        }


def spearman_result(df: pd.DataFrame, predictor: str, outcome: str) -> dict | None:
    if predictor not in df.columns or outcome not in df.columns:
        return None

    tmp = df[[predictor, outcome]].copy()
    tmp[predictor] = pd.to_numeric(tmp[predictor], errors="coerce")
    tmp[outcome] = pd.to_numeric(tmp[outcome], errors="coerce")
    tmp = tmp.dropna()

    if len(tmp) < 3:
        return None

    if tmp[predictor].nunique() < 2 or tmp[outcome].nunique() < 2:
        return {
            "test": "spearman",
            "predictor": predictor,
            "outcome": outcome,
            "status": "skipped_constant_input",
            "n": int(len(tmp)),
        }

    try:
        rho, p = spearmanr(tmp[predictor], tmp[outcome])
        return {
            "test": "spearman",
            "predictor": predictor,
            "outcome": outcome,
            "rho": float(rho),
            "p": float(p),
            "status": "ok",
            "n": int(len(tmp)),
        }
    except Exception as e:
        return {
            "test": "spearman",
            "predictor": predictor,
            "outcome": outcome,
            "status": "error",
            "error": str(e),
            "n": int(len(tmp)),
        }


def run_confirmatory(df: pd.DataFrame, out_dir: Path, suffix: str, include_reviewed: bool, min_confidence: float | None) -> pd.DataFrame:
    results = []
    specs = [
        ("temporal_orientation_pred", "temporal_orientation_confidence"),
        ("modality_pred", "modality_confidence"),
    ]

    for feature, conf_col in specs:
        if feature not in df.columns:
            continue

        sub = filter_category_data(
            df,
            category_col=feature,
            confidence_col=conf_col,
            exclude_needs_review=not include_reviewed,
            min_confidence=min_confidence,
        )

        vc = sub[feature].value_counts()
        results.append({
            "test": "analysis_set_size",
            "feature": feature,
            "variable": "n_segments_after_filtering",
            "status": "ok",
            "n_total": int(len(sub)),
            "groups": "|".join(map(str, vc.index.tolist())),
            "group_ns": "|".join(map(str, vc.tolist())),
            "filter_excluded_mixed_unclear": True,
            "filter_excluded_needs_review": not include_reviewed,
            "filter_min_confidence": "" if min_confidence is None else min_confidence,
        })

        for var in CONTINUOUS_OUTCOMES:
            res = kruskal_result(sub, feature, var)
            if res is not None:
                res["filter_excluded_mixed_unclear"] = True
                res["filter_excluded_needs_review"] = not include_reviewed
                res["filter_min_confidence"] = "" if min_confidence is None else min_confidence
                results.append(res)

        res = chi_square_result(sub, feature, "gaze_y_majority", out_dir, suffix)
        if res is not None:
            res["filter_excluded_mixed_unclear"] = True
            res["filter_excluded_needs_review"] = not include_reviewed
            res["filter_min_confidence"] = "" if min_confidence is None else min_confidence
            results.append(res)

    return pd.DataFrame(results)


def run_exploratory(df: pd.DataFrame) -> pd.DataFrame:
    outcomes = [
        "gaze_nx_mean",
        "gaze_ny_mean",
        "blink_count",
        "gaze_x_left_pct",
        "gaze_x_center_pct",
        "gaze_x_right_pct",
        "gaze_y_up_pct",
        "gaze_y_center_pct",
        "gaze_y_down_pct",
    ]

    rows = []
    for predictor in MARKER_SCORES:
        for outcome in outcomes:
            res = spearman_result(df, predictor, outcome)
            if res is not None:
                res["analysis_type"] = "exploratory_marker_score"
                rows.append(res)

    return pd.DataFrame(rows)


def make_summary(df: pd.DataFrame, confirmatory: pd.DataFrame, exploratory: pd.DataFrame) -> pd.DataFrame:
    rows = []

    def add(metric, value):
        rows.append({"metric": metric, "value": value})

    add("rows_total", len(df))

    if "needs_review" in df.columns:
        needs = boolean_needs_review(df["needs_review"])
        add("needs_review_count", int(needs.sum()))
        add("needs_review_pct", float(needs.mean()))

    for col in ["temporal_orientation_pred", "modality_pred"]:
        if col in df.columns:
            for label, count in df[col].value_counts(dropna=False).items():
                add(f"{col}:{label}", int(count))

    for col in MARKER_SCORES:
        if col in df.columns:
            vals = pd.to_numeric(df[col], errors="coerce")
            add(f"{col}:mean", float(vals.mean()))
            add(f"{col}:median", float(vals.median()))
            add(f"{col}:max", float(vals.max()))

    add("confirmatory_result_rows", len(confirmatory))
    add("exploratory_result_rows", len(exploratory))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--out-dir", default="csv")
    parser.add_argument("--suffix", default="v0_3")
    parser.add_argument("--include-reviewed", action="store_true")
    parser.add_argument("--min-confidence", type=float, default=None)
    args = parser.parse_args()

    input_path = Path(args.input)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(input_path)
    df = add_gaze_y_majority(df)

    confirmatory = run_confirmatory(
        df,
        out_dir=out_dir,
        suffix=args.suffix,
        include_reviewed=args.include_reviewed,
        min_confidence=args.min_confidence,
    )
    exploratory = run_exploratory(df)
    summary = make_summary(df, confirmatory, exploratory)

    confirmatory_path = out_dir / f"stats_confirmatory_categories_{args.suffix}.csv"
    exploratory_path = out_dir / f"stats_exploratory_marker_scores_{args.suffix}.csv"
    summary_path = out_dir / f"stats_linguistic_features_{args.suffix}_summary.csv"
    combined_path = out_dir / f"stats_linguistic_features_{args.suffix}.csv"

    confirmatory.to_csv(confirmatory_path, index=False, encoding="utf-8")
    exploratory.to_csv(exploratory_path, index=False, encoding="utf-8")
    summary.to_csv(summary_path, index=False, encoding="utf-8")

    blocks = []
    if not confirmatory.empty:
        c = confirmatory.copy()
        c["analysis_block"] = "confirmatory_categories"
        blocks.append(c)
    if not exploratory.empty:
        e = exploratory.copy()
        e["analysis_block"] = "exploratory_marker_scores"
        blocks.append(e)

    combined = pd.concat(blocks, ignore_index=True, sort=False) if blocks else pd.DataFrame()
    combined.to_csv(combined_path, index=False, encoding="utf-8")

    print("Saved:", confirmatory_path)
    print("Saved:", exploratory_path)
    print("Saved:", summary_path)
    print("Saved:", combined_path)
    print("Rows:", len(df))
    print("Confirmatory result rows:", len(confirmatory))
    print("Exploratory result rows:", len(exploratory))


if __name__ == "__main__":
    main()
