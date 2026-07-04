#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Select the best 5-minute analysis window from transcript-aligned metrics.

Input:
    transcript_aligned_metrics_full.csv

Outputs:
    transcript_aligned_metrics.csv
    selected_window_summary_v0_1.csv
    candidate_windows_v0_1.csv

The script selects a technically suitable fixed-duration interval using
predefined reproducible criteria. It does not select the "most interesting"
content; it selects the technically best analysis interval.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd


REQUIRED_COLUMNS = ["t_start", "t_end", "text", "frames"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Select a reproducible fixed-duration analysis window."
    )
    parser.add_argument("--input", required=True, help="Full-video transcript-aligned metrics CSV.")
    parser.add_argument("--output", required=True, help="Selected-window output CSV.")
    parser.add_argument("--summary-output", default=None, help="Selected-window summary CSV.")
    parser.add_argument("--candidates-output", default=None, help="All candidate windows CSV.")
    parser.add_argument("--window-seconds", type=float, default=300.0, help="Window size in seconds.")
    parser.add_argument("--step-seconds", type=float, default=10.0, help="Sliding-window step in seconds.")
    parser.add_argument("--min-words", type=int, default=300, help="Minimum preferred words per window.")
    parser.add_argument("--target-words", type=int, default=550, help="Target words for transcript-density score.")
    parser.add_argument("--max-long-gap-seconds", type=float, default=10.0, help="Long transcript gap threshold.")
    parser.add_argument("--min-gaze-valid-pct", type=float, default=70.0, help="Preferred minimum gaze-valid percent.")
    parser.add_argument("--rebase-time", action="store_true", help="Replace t_start/t_end with window-relative time.")
    parser.add_argument("--video-id", default=None, help="Optional video_id to add to outputs.")
    parser.add_argument("--top-n", type=int, default=20, help="Number of top candidates to print.")
    return parser.parse_args()


def require_columns(df: pd.DataFrame, columns: List[str]) -> None:
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")


def count_words(text_series: pd.Series) -> int:
    text = " ".join(text_series.fillna("").astype(str).tolist())
    return len([w for w in text.split() if w.strip()])


def score_clip(value: float, low: float, high: float) -> float:
    if high <= low:
        return 0.0
    return float(np.clip((value - low) / (high - low), 0.0, 1.0))


def weighted_mean(values: pd.Series, weights: pd.Series) -> Optional[float]:
    v = pd.to_numeric(values, errors="coerce")
    w = pd.to_numeric(weights, errors="coerce").fillna(0)
    mask = v.notna() & (w > 0)
    if not mask.any():
        return None
    return float(np.average(v[mask], weights=w[mask]))


def window_metrics(
    df: pd.DataFrame,
    start: float,
    end: float,
    args: argparse.Namespace,
) -> Dict[str, object]:
    mid = (df["t_start"] + df["t_end"]) / 2.0
    wdf = df[(mid >= start) & (mid < end)].copy()

    n_segments = len(wdf)
    word_count = count_words(wdf["text"]) if n_segments else 0
    words_per_min = word_count / (args.window_seconds / 60.0) if args.window_seconds else 0
    frames_total = pd.to_numeric(wdf.get("frames", pd.Series(dtype=float)), errors="coerce").fillna(0).sum()

    if n_segments > 0:
        segment_starts = pd.to_numeric(wdf["t_start"], errors="coerce").to_numpy()
        segment_ends = pd.to_numeric(wdf["t_end"], errors="coerce").to_numpy()
        order = np.argsort(segment_starts)
        segment_starts = segment_starts[order]
        segment_ends = segment_ends[order]
        gaps = segment_starts[1:] - segment_ends[:-1] if n_segments > 1 else np.array([])
        max_gap = float(np.nanmax(gaps)) if len(gaps) else 0.0
        long_gap_count = int(np.sum(gaps > args.max_long_gap_seconds)) if len(gaps) else 0
    else:
        max_gap = math.nan
        long_gap_count = 0

    gaze_cols = [c for c in ["gaze_nx_mean", "gaze_ny_mean"] if c in wdf.columns]
    if gaze_cols and n_segments:
        valid_gaze = wdf[gaze_cols].notna().all(axis=1)
        gaze_valid_pct = float(valid_gaze.mean() * 100.0)
    else:
        gaze_valid_pct = math.nan

    face_ok_pct = None
    if "face_ok_pct" in wdf.columns and n_segments:
        face_ok_pct = weighted_mean(wdf["face_ok_pct"], wdf["frames"])
    elif "tracking_ok_pct" in wdf.columns and n_segments:
        face_ok_pct = weighted_mean(wdf["tracking_ok_pct"], wdf["frames"])

    transcript_density_score = score_clip(word_count, args.min_words, args.target_words)
    frames_score = score_clip(float(frames_total), 300.0, 3000.0)

    if math.isnan(gaze_valid_pct):
        gaze_valid_score = 0.5
    else:
        gaze_valid_score = score_clip(gaze_valid_pct, args.min_gaze_valid_pct, 100.0)

    if face_ok_pct is None or pd.isna(face_ok_pct):
        face_score = 0.5
    else:
        face_score = score_clip(float(face_ok_pct), 70.0, 95.0)

    long_gap_penalty = min(long_gap_count * 0.15, 0.60)

    total_score = (
        0.35 * transcript_density_score
        + 0.25 * frames_score
        + 0.25 * gaze_valid_score
        + 0.15 * face_score
        - long_gap_penalty
    )

    return {
        "window_start": round(start, 3),
        "window_end": round(end, 3),
        "window_seconds": round(end - start, 3),
        "n_segments": n_segments,
        "word_count": int(word_count),
        "words_per_min": round(words_per_min, 3),
        "frames_total": int(frames_total),
        "gaze_valid_pct": round(gaze_valid_pct, 3) if not math.isnan(gaze_valid_pct) else np.nan,
        "face_ok_pct": round(face_ok_pct, 3) if face_ok_pct is not None and not pd.isna(face_ok_pct) else np.nan,
        "max_gap_seconds": round(max_gap, 3) if not math.isnan(max_gap) else np.nan,
        "long_gap_count": long_gap_count,
        "transcript_density_score": round(transcript_density_score, 6),
        "frames_score": round(frames_score, 6),
        "gaze_valid_score": round(gaze_valid_score, 6),
        "face_score": round(face_score, 6),
        "long_gap_penalty": round(long_gap_penalty, 6),
        "total_score": round(float(total_score), 6),
    }


def make_candidates(df: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    t_min = float(pd.to_numeric(df["t_start"], errors="coerce").min())
    t_max = float(pd.to_numeric(df["t_end"], errors="coerce").max())

    if t_max - t_min < args.window_seconds:
        raise ValueError(
            f"Duration is shorter than window size: duration={t_max - t_min:.2f}s, "
            f"window={args.window_seconds:.2f}s"
        )

    starts = np.arange(t_min, t_max - args.window_seconds + 0.001, args.step_seconds)
    rows = [window_metrics(df, float(s), float(s + args.window_seconds), args) for s in starts]
    cand = pd.DataFrame(rows)

    cand = cand.sort_values(
        by=["total_score", "word_count", "gaze_valid_pct", "window_start"],
        ascending=[False, False, False, True],
        na_position="last",
    ).reset_index(drop=True)

    cand.insert(0, "rank", np.arange(1, len(cand) + 1))
    return cand


def select_window(df: pd.DataFrame, selected: pd.Series, rebase_time: bool) -> pd.DataFrame:
    start = float(selected["window_start"])
    end = float(selected["window_end"])

    mid = (df["t_start"] + df["t_end"]) / 2.0
    out = df[(mid >= start) & (mid < end)].copy()

    out.insert(0, "selected_window_start", start)
    out.insert(1, "selected_window_end", end)
    out.insert(2, "original_t_start", out["t_start"])
    out.insert(3, "original_t_end", out["t_end"])

    out["t_start_rel"] = out["original_t_start"] - start
    out["t_end_rel"] = out["original_t_end"] - start

    if rebase_time:
        out["t_start"] = out["t_start_rel"]
        out["t_end"] = out["t_end_rel"]

    return out.reset_index(drop=True)


def main() -> int:
    args = parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)
    summary_path = Path(args.summary_output) if args.summary_output else output_path.with_name("selected_window_summary_v0_1.csv")
    candidates_path = Path(args.candidates_output) if args.candidates_output else output_path.with_name("candidate_windows_v0_1.csv")

    df = pd.read_csv(input_path)
    require_columns(df, REQUIRED_COLUMNS)

    df["t_start"] = pd.to_numeric(df["t_start"], errors="coerce")
    df["t_end"] = pd.to_numeric(df["t_end"], errors="coerce")
    df = df.dropna(subset=["t_start", "t_end"]).sort_values("t_start").reset_index(drop=True)

    if args.video_id is not None and "video_id" not in df.columns:
        df.insert(0, "video_id", args.video_id)

    candidates = make_candidates(df, args)
    selected = candidates.iloc[0]
    selected_df = select_window(df, selected, rebase_time=args.rebase_time)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    candidates_path.parent.mkdir(parents=True, exist_ok=True)

    selected_df.to_csv(output_path, index=False, encoding="utf-8")
    candidates.to_csv(candidates_path, index=False, encoding="utf-8")

    summary = selected.to_frame().T.copy()
    summary.insert(0, "selection_rule", "max_total_score_reproducible_technical_quality_v0_1")
    if args.video_id is not None:
        summary.insert(1, "video_id", args.video_id)
    summary["input_file"] = str(input_path)
    summary["output_file"] = str(output_path)
    summary["window_seconds_requested"] = args.window_seconds
    summary["step_seconds"] = args.step_seconds
    summary["min_words"] = args.min_words
    summary["target_words"] = args.target_words
    summary["max_long_gap_seconds"] = args.max_long_gap_seconds
    summary["min_gaze_valid_pct"] = args.min_gaze_valid_pct
    summary["rebase_time"] = bool(args.rebase_time)
    summary.to_csv(summary_path, index=False, encoding="utf-8")

    print(f"Saved selected window: {output_path}")
    print(f"Saved selected-window summary: {summary_path}")
    print(f"Saved candidate windows: {candidates_path}")

    print("\nSelected window:")
    print(summary.T.to_string(header=False))

    print(f"\nTop {args.top_n} candidate windows:")
    display_cols = [
        "rank",
        "window_start",
        "window_end",
        "total_score",
        "word_count",
        "frames_total",
        "gaze_valid_pct",
        "face_ok_pct",
        "max_gap_seconds",
        "long_gap_count",
    ]
    print(candidates[display_cols].head(args.top_n).to_string(index=False))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
