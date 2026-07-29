#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
transcript_classifier_v0_3.py

Rule-based transcript linguistic feature extractor and classifier.

Purpose:
    - Extract predefined rule-based linguistic markers from transcript segments.
    - Derive OSF-compatible operational categories:
        temporal_orientation:
            past / present_general / future_normative / mixed_unclear
        modality:
            real_events / assumptions_recommendations / mixed_unclear
    - Export both categorical predictions and transparent feature scores.

Important:
    This script does not claim to infer the full psychological meaning of a segment.
    It operationalizes transcript-content variables using predefined linguistic rules.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pandas as pd
import yaml


TEMPORAL_KEY = "temporal_orientation"
MODALITY_KEY = "modality"

TEMPORAL_CATEGORIES = ["past", "present_general", "future_normative", "mixed_unclear"]
MODALITY_CATEGORIES = ["real_events", "assumptions_recommendations", "mixed_unclear"]

TEMPORAL_FEATURE_ROOTS = {
    "past": "past",
    "present_general": "present_general",
    "future_normative": "future_normative",
    "mixed_unclear": "temporal_mixed_unclear",
}

MODALITY_FEATURE_ROOTS = {
    "real_events": "real_event",
    "assumptions_recommendations": "assumptions_recommendations",
    "mixed_unclear": "modality_mixed_unclear",
}


def load_yaml(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def normalize_text(text: Any, lowercase: bool = True) -> str:
    if pd.isna(text):
        return ""
    out = str(text)
    out = re.sub(r"\s+", " ", out).strip()
    if lowercase:
        out = out.lower()
    return out


def meaningful_word_count(text: str) -> int:
    words = re.findall(r"\b[a-zA-Z][a-zA-Z']*\b", text)
    return len(words)


def safe_patterns(rule: Dict[str, Any]) -> List[str]:
    patterns = rule.get("patterns", [])
    if patterns is None:
        return []
    return [str(p) for p in patterns]


def match_rule(text: str, rule: Dict[str, Any]) -> Tuple[bool, List[str]]:
    matched_patterns = []
    for pattern in safe_patterns(rule):
        try:
            if re.search(pattern, text, flags=re.IGNORECASE):
                matched_patterns.append(pattern)
        except re.error:
            continue
    return bool(matched_patterns), matched_patterns


def get_rules_for_variable(rules_cfg: Dict[str, Any], variable_key: str) -> Dict[str, List[Dict[str, Any]]]:
    var_cfg = rules_cfg.get(variable_key, {})
    rules = var_cfg.get("rules", {})
    if not isinstance(rules, dict):
        return {}
    out = {}
    for category, category_rules in rules.items():
        out[category] = category_rules if isinstance(category_rules, list) else []
    return out


def score_variable(text: str, rules_cfg: Dict[str, Any], variable_key: str, expected_categories: List[str]) -> Dict[str, Any]:
    variable_rules = get_rules_for_variable(rules_cfg, variable_key)

    scores = {cat: 0.0 for cat in expected_categories}
    rules_n = {cat: 0 for cat in expected_categories}
    matched_rule_ids_by_cat = {cat: [] for cat in expected_categories}
    matched_rule_names_by_cat = {cat: [] for cat in expected_categories}
    matched_patterns_by_cat = {cat: [] for cat in expected_categories}

    for category in expected_categories:
        for rule in variable_rules.get(category, []):
            ok, matched_patterns = match_rule(text, rule)
            if not ok:
                continue
            score = float(rule.get("score", 1))
            scores[category] += score
            rules_n[category] += 1
            rid = str(rule.get("rule_id", "UNKNOWN_RULE"))
            rname = str(rule.get("name", ""))
            matched_rule_ids_by_cat[category].append(rid)
            matched_rule_names_by_cat[category].append(rname)
            matched_patterns_by_cat[category].extend(matched_patterns)

    return {
        "scores": scores,
        "rules_n": rules_n,
        "matched_rule_ids_by_cat": matched_rule_ids_by_cat,
        "matched_rule_names_by_cat": matched_rule_names_by_cat,
        "matched_patterns_by_cat": matched_patterns_by_cat,
    }


def derive_prediction(scored: Dict[str, Any], rules_cfg: Dict[str, Any], variable_key: str, expected_categories: List[str], min_words: int, text: str) -> Dict[str, Any]:
    scores = scored["scores"]
    var_cfg = rules_cfg.get(variable_key, {})
    scoring_cfg = var_cfg.get("scoring", {})
    tie_label = scoring_cfg.get("tie_label", "mixed_unclear")
    no_match_label = scoring_cfg.get("no_match_label", "mixed_unclear")

    wc = meaningful_word_count(text)
    non_mixed_categories = [c for c in expected_categories if c != "mixed_unclear"]
    non_mixed_max = max([scores.get(c, 0.0) for c in non_mixed_categories] or [0.0])
    mixed_score = scores.get("mixed_unclear", 0.0)

    if wc < min_words and non_mixed_max < 3:
        pred = "mixed_unclear"
    else:
        max_score = max(scores.values()) if scores else 0.0
        if max_score <= 0:
            pred = no_match_label
        else:
            top = [c for c, s in scores.items() if s == max_score]
            pred = tie_label if len(top) > 1 else top[0]

    total_score = sum(max(v, 0.0) for v in scores.values())
    pred_score = max(scores.get(pred, 0.0), 0.0)

    if total_score <= 0:
        confidence = 0.0
    else:
        sorted_scores = sorted([max(v, 0.0) for v in scores.values()], reverse=True)
        margin = sorted_scores[0] - (sorted_scores[1] if len(sorted_scores) > 1 else 0.0)
        confidence = (pred_score / total_score) * 0.75 + (margin / total_score) * 0.25
    confidence = float(max(0.0, min(1.0, confidence)))

    matched_ids_all = []
    matched_names_all = []
    for cat in expected_categories:
        matched_ids_all.extend(scored["matched_rule_ids_by_cat"].get(cat, []))
        matched_names_all.extend(scored["matched_rule_names_by_cat"].get(cat, []))

    if matched_ids_all:
        basis = "predefined_rule_based_linguistic_markers"
    elif wc < min_words:
        basis = "short_or_fragmented_segment"
    else:
        basis = "no_predefined_marker_matched"

    top_scores = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    top_score = top_scores[0][1] if top_scores else 0.0
    second_score = top_scores[1][1] if len(top_scores) > 1 else 0.0
    top_tie = len([c for c, s in scores.items() if s == top_score and s > 0]) > 1
    close_margin = bool(top_score > 0 and (top_score - second_score) <= 1.0)

    return {
        "prediction": pred,
        "confidence": confidence,
        "matched_rule_ids_all": matched_ids_all,
        "matched_rule_names_all": matched_names_all,
        "classification_basis": basis,
        "word_count": wc,
        "top_tie": top_tie,
        "close_margin": close_margin,
        "mixed_score": mixed_score,
        "non_mixed_max": non_mixed_max,
    }


def review_decision(temporal_result: Dict[str, Any], modality_result: Dict[str, Any], rules_cfg: Dict[str, Any]) -> Tuple[bool, str]:
    global_cfg = rules_cfg.get("global_settings", {})
    review_cfg = global_cfg.get("review_policy", {})
    threshold = float(review_cfg.get("needs_review_if_confidence_below", 0.50))
    notes = []

    if temporal_result["confidence"] < threshold:
        notes.append("low_temporal_confidence")
    if modality_result["confidence"] < threshold:
        notes.append("low_modality_confidence")

    if review_cfg.get("needs_review_if_top_scores_tied", True):
        if temporal_result["top_tie"]:
            notes.append("temporal_top_score_tie")
        if modality_result["top_tie"]:
            notes.append("modality_top_score_tie")

    if review_cfg.get("needs_review_if_mixed_markers_present", True):
        if temporal_result["prediction"] == "mixed_unclear":
            notes.append("temporal_mixed_unclear")
        if modality_result["prediction"] == "mixed_unclear":
            notes.append("modality_mixed_unclear")

    if review_cfg.get("needs_review_if_short_ambiguous_segment", True):
        min_words = int(global_cfg.get("min_meaningful_words", 3))
        if temporal_result["word_count"] < min_words or modality_result["word_count"] < min_words:
            notes.append("short_segment")

    if temporal_result["close_margin"]:
        notes.append("temporal_close_score_margin")
    if modality_result["close_margin"]:
        notes.append("modality_close_score_margin")

    return bool(notes), ";".join(sorted(set(notes)))


def add_score_features(row: Dict[str, Any], prefix_map: Dict[str, str], scored: Dict[str, Any]) -> None:
    for category, root in prefix_map.items():
        row[f"{root}_score"] = scored["scores"].get(category, 0.0)
        row[f"{root}_rules_n"] = scored["rules_n"].get(category, 0)
        row[f"{root}_rule_ids"] = "|".join(scored["matched_rule_ids_by_cat"].get(category, []))
        row[f"{root}_rule_names"] = "|".join(scored["matched_rule_names_by_cat"].get(category, []))


def classify_dataframe(df: pd.DataFrame, rules_cfg: Dict[str, Any], video_id: str | None = None) -> pd.DataFrame:
    global_cfg = rules_cfg.get("global_settings", {})
    lowercase = bool(global_cfg.get("lowercase_text", True))
    min_words = int(global_cfg.get("min_meaningful_words", 3))
    out_rows = []

    for idx, original in df.iterrows():
        row = original.to_dict()
        if "segment_id" not in row or pd.isna(row.get("segment_id")):
            row["segment_id"] = idx + 1
        if "video_id" not in row or pd.isna(row.get("video_id")) or str(row.get("video_id", "")).strip() == "":
            if video_id:
                row["video_id"] = video_id

        text = normalize_text(row.get("text", ""), lowercase=lowercase)

        temporal_scored = score_variable(text, rules_cfg, TEMPORAL_KEY, TEMPORAL_CATEGORIES)
        modality_scored = score_variable(text, rules_cfg, MODALITY_KEY, MODALITY_CATEGORIES)

        temporal_result = derive_prediction(temporal_scored, rules_cfg, TEMPORAL_KEY, TEMPORAL_CATEGORIES, min_words, text)
        modality_result = derive_prediction(modality_scored, rules_cfg, MODALITY_KEY, MODALITY_CATEGORIES, min_words, text)
        needs_review, notes = review_decision(temporal_result, modality_result, rules_cfg)

        row["temporal_orientation_pred"] = temporal_result["prediction"]
        row["temporal_orientation_confidence"] = round(temporal_result["confidence"], 4)
        row["temporal_orientation_rules"] = "|".join(temporal_result["matched_rule_ids_all"])
        row["temporal_orientation_rule_names"] = "|".join(temporal_result["matched_rule_names_all"])

        row["modality_pred"] = modality_result["prediction"]
        row["modality_confidence"] = round(modality_result["confidence"], 4)
        row["modality_rules"] = "|".join(modality_result["matched_rule_ids_all"])
        row["modality_rule_names"] = "|".join(modality_result["matched_rule_names_all"])

        row["temporal_classification_basis"] = temporal_result["classification_basis"]
        row["modality_classification_basis"] = modality_result["classification_basis"]
        row["classification_basis"] = "rule_based_linguistic_marker_operationalization"
        row["word_count"] = temporal_result["word_count"]

        add_score_features(row, TEMPORAL_FEATURE_ROOTS, temporal_scored)
        add_score_features(row, MODALITY_FEATURE_ROOTS, modality_scored)

        all_ids = temporal_result["matched_rule_ids_all"] + modality_result["matched_rule_ids_all"]
        row["matched_rule_ids_all"] = "|".join(all_ids)
        row["matched_rules_n_all"] = len(all_ids)
        row["temporal_top_score_tie"] = bool(temporal_result["top_tie"])
        row["modality_top_score_tie"] = bool(modality_result["top_tie"])
        row["temporal_close_score_margin"] = bool(temporal_result["close_margin"])
        row["modality_close_score_margin"] = bool(modality_result["close_margin"])
        row["needs_review"] = bool(needs_review)
        row["coding_notes"] = notes
        row["context_use_flag"] = "context_not_used"
        out_rows.append(row)

    return pd.DataFrame(out_rows)


def add_gaze_majority(df: pd.DataFrame) -> pd.DataFrame:
    needed = ["gaze_y_up_pct", "gaze_y_center_pct", "gaze_y_down_pct"]
    if not all(c in df.columns for c in needed):
        return df

    def majority_y(r):
        vals = {
            "up": r.get("gaze_y_up_pct", 0),
            "center": r.get("gaze_y_center_pct", 0),
            "down": r.get("gaze_y_down_pct", 0),
        }
        try:
            vals = {k: float(v) for k, v in vals.items()}
        except Exception:
            return None
        return max(vals, key=vals.get)

    df["gaze_y_majority"] = df.apply(majority_y, axis=1)
    return df


def write_summary(df: pd.DataFrame, path: Path) -> None:
    rows = []

    def add_metric(metric: str, value: Any):
        rows.append({"metric": metric, "value": value})

    add_metric("rows", len(df))
    if "needs_review" in df.columns:
        add_metric("needs_review_count", int(df["needs_review"].sum()))
        add_metric("needs_review_pct", float(df["needs_review"].mean()))

    for col in ["temporal_orientation_pred", "modality_pred"]:
        if col in df.columns:
            for k, v in df[col].value_counts(dropna=False).items():
                add_metric(f"{col}:{k}", int(v))

    for col in [
        "past_score",
        "present_general_score",
        "future_normative_score",
        "real_event_score",
        "assumptions_recommendations_score",
        "matched_rules_n_all",
    ]:
        if col in df.columns:
            vals = pd.to_numeric(df[col], errors="coerce")
            add_metric(f"{col}:mean", float(vals.mean()))
            add_metric(f"{col}:median", float(vals.median()))
            add_metric(f"{col}:max", float(vals.max()))

    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Rule-based transcript linguistic feature extractor and OSF-compatible classifier.")
    parser.add_argument("--input", required=True, help="Input CSV with transcript segments and text column.")
    parser.add_argument("--rules", required=True, help="coding_rules.yaml path.")
    parser.add_argument("--output", required=True, help="Output CSV with categories and linguistic features.")
    parser.add_argument("--review-output", default=None, help="Output CSV with needs_review=True rows.")
    parser.add_argument("--summary-output", default=None, help="Output CSV summary.")
    parser.add_argument("--video-id", default=None, help="Optional video_id if not present in input.")
    parser.add_argument("--add-gaze-majority", action="store_true", help="Add gaze_y_majority if gaze percentages exist.")
    args = parser.parse_args()

    rules_cfg = load_yaml(Path(args.rules))
    df = pd.read_csv(args.input)
    out = classify_dataframe(df, rules_cfg, video_id=args.video_id)

    if args.add_gaze_majority:
        out = add_gaze_majority(out)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output_path, index=False, encoding="utf-8")

    if args.review_output:
        review_path = Path(args.review_output)
        review_path.parent.mkdir(parents=True, exist_ok=True)
        out[out["needs_review"] == True].to_csv(review_path, index=False, encoding="utf-8")

    if args.summary_output:
        summary_path = Path(args.summary_output)
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        write_summary(out, summary_path)

    print(f"Saved: {output_path}")
    if args.review_output:
        print(f"Saved: {args.review_output}")
    if args.summary_output:
        print(f"Saved: {args.summary_output}")
    print("\nRows:", len(out))
    print("\nTemporal orientation:")
    print(out["temporal_orientation_pred"].value_counts(dropna=False))
    print("\nModality:")
    print(out["modality_pred"].value_counts(dropna=False))
    print("\nNeeds review:")
    print(f"{int(out['needs_review'].sum())} / {len(out)}")


if __name__ == "__main__":
    main()
