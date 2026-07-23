#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Select a technically eligible fixed-duration analysis window.

Version: v0.2

Expected input:
    A full-video transcript-aligned CSV produced by
    align_segments_with_frame_metrics_v0_3.py.

Required information:
    - segment start/end times: t_start/t_end or start_sec/end_sec
    - frames_all
    - valid_gaze_frames_all or valid_gaze_pct_all
    - text or n_words

Selection procedure:
    1. Generate fixed-duration sliding candidate windows.
    2. Estimate metrics inside the exact window using segment-overlap weighting.
    3. Apply hard eligibility criteria.
    4. Select only among eligible windows, in this order:
         a. highest frame-weighted valid-gaze percentage;
         b. highest frame coverage;
         c. highest estimated word count;
         d. earliest window start.
    5. If no window is eligible, write selection_status=no_eligible_window
       instead of selecting the least unsuitable candidate.

Outputs:
    - selected-window segment CSV;
    - selected-window summary CSV;
    - all candidate windows CSV.

By default, only transcript segments fully contained inside the selected
window are written to the selected-window CSV. This prevents segment-level
metrics from including observations outside the selected interval.
"""

from __future__ import annotations

import argparse
import math
import re
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


VERSION = "v0.2"
SELECTION_RULE = (
    "hard_eligibility_then_max_valid_gaze_"
    "max_frame_coverage_max_words_earliest_v0_2"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Select a technically eligible fixed-duration analysis window "
            "from alignment-v0.3 segment metrics."
        )
    )
    parser.add_argument("--input", required=True, help="Full-video aligned segment CSV.")
    parser.add_argument("--output", required=True, help="Selected-window segment CSV.")
    parser.add_argument(
        "--summary-output",
        default=None,
        help="Selected-window summary CSV. Default: selected_window_summary_v0_2.csv",
    )
    parser.add_argument(
        "--candidates-output",
        default=None,
        help="Candidate-window CSV. Default: candidate_windows_v0_2.csv",
    )

    parser.add_argument("--window-seconds", type=float, default=300.0)
    parser.add_argument("--step-seconds", type=float, default=10.0)
    parser.add_argument("--fps", type=float, default=25.0)

    parser.add_argument("--min-words", type=int, default=300)
    parser.add_argument("--min-frame-coverage-pct", type=float, default=80.0)
    parser.add_argument("--min-gaze-valid-pct", type=float, default=70.0)
    parser.add_argument("--max-gap-seconds", type=float, default=10.0)

    parser.add_argument(
        "--rebase-time",
        action="store_true",
        help="Replace t_start/t_end with time relative to the selected window.",
    )
    parser.add_argument("--video-id", default=None)
    parser.add_argument("--top-n", type=int, default=20)
    return parser.parse_args()


def first_existing_column(df: pd.DataFrame, candidates: list[str]) -> str | None:
    for col in candidates:
        if col in df.columns:
            return col
    return None


def normalize_input(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    start_col = first_existing_column(out, ["t_start", "start_sec"])
    end_col = first_existing_column(out, ["t_end", "end_sec"])

    if start_col is None or end_col is None:
        raise ValueError(
            "Input must contain t_start/t_end or start_sec/end_sec columns."
        )

    out["t_start"] = pd.to_numeric(out[start_col], errors="coerce")
    out["t_end"] = pd.to_numeric(out[end_col], errors="coerce")

    if "frames_all" not in out.columns:
        legacy_hint = (
            " A legacy 'frames' column was found, but v0.2 intentionally "
            "requires frames_all from alignment v0.3."
            if "frames" in out.columns
            else ""
        )
        raise ValueError(
            "Input is missing required column 'frames_all'." + legacy_hint
        )

    out["frames_all"] = pd.to_numeric(out["frames_all"], errors="coerce")

    if "valid_gaze_frames_all" in out.columns:
        out["valid_gaze_frames_all"] = pd.to_numeric(
            out["valid_gaze_frames_all"], errors="coerce"
        )
    elif "valid_gaze_pct_all" in out.columns:
        gaze_pct = pd.to_numeric(out["valid_gaze_pct_all"], errors="coerce")
        out["valid_gaze_frames_all"] = out["frames_all"] * gaze_pct / 100.0
    else:
        raise ValueError(
            "Input must contain 'valid_gaze_frames_all' or "
            "'valid_gaze_pct_all'."
        )

    if "n_words" in out.columns:
        out["_segment_word_count"] = pd.to_numeric(
            out["n_words"], errors="coerce"
        ).fillna(0.0)
    elif "text" in out.columns:
        out["_segment_word_count"] = (
            out["text"].fillna("").astype(str).map(count_words_text).astype(float)
        )
    else:
        raise ValueError("Input must contain 'n_words' or 'text'.")

    out = out.dropna(subset=["t_start", "t_end", "frames_all"]).copy()
    out = out[out["t_end"] > out["t_start"]].copy()
    out["frames_all"] = out["frames_all"].clip(lower=0)
    out["valid_gaze_frames_all"] = (
        out["valid_gaze_frames_all"].fillna(0).clip(lower=0)
    )
    out["valid_gaze_frames_all"] = np.minimum(
        out["valid_gaze_frames_all"], out["frames_all"]
    )
    out["_segment_word_count"] = out["_segment_word_count"].clip(lower=0)

    out = out.sort_values(["t_start", "t_end"]).reset_index(drop=True)

    if out.empty:
        raise ValueError("No valid segment rows remain after input normalization.")

    return out


def count_words_text(text: str) -> int:
    return len(re.findall(r"\S+", text.strip())) if text.strip() else 0


def merge_intervals(
    intervals: Iterable[tuple[float, float]],
) -> list[tuple[float, float]]:
    clean = sorted(
        (float(start), float(end))
        for start, end in intervals
        if np.isfinite(start) and np.isfinite(end) and end > start
    )
    if not clean:
        return []

    merged: list[list[float]] = [[clean[0][0], clean[0][1]]]
    for start, end in clean[1:]:
        current = merged[-1]
        if start <= current[1]:
            current[1] = max(current[1], end)
        else:
            merged.append([start, end])

    return [(start, end) for start, end in merged]


def interval_coverage_and_gaps(
    intervals: list[tuple[float, float]],
    window_start: float,
    window_end: float,
    max_gap_seconds: float,
) -> dict[str, float | int]:
    merged = merge_intervals(intervals)

    if not merged:
        return {
            "transcript_coverage_sec": 0.0,
            "transcript_coverage_pct": 0.0,
            "max_gap_seconds": window_end - window_start,
            "long_gap_count": 1
            if (window_end - window_start) > max_gap_seconds
            else 0,
        }

    coverage = sum(end - start for start, end in merged)

    gaps: list[float] = []
    cursor = window_start
    for start, end in merged:
        if start > cursor:
            gaps.append(start - cursor)
        cursor = max(cursor, end)
    if cursor < window_end:
        gaps.append(window_end - cursor)

    max_gap = max(gaps) if gaps else 0.0
    long_gap_count = sum(gap > max_gap_seconds for gap in gaps)
    window_seconds = window_end - window_start

    return {
        "transcript_coverage_sec": coverage,
        "transcript_coverage_pct": (
            100.0 * coverage / window_seconds if window_seconds > 0 else np.nan
        ),
        "max_gap_seconds": max_gap,
        "long_gap_count": int(long_gap_count),
    }


def candidate_metrics(
    df: pd.DataFrame,
    window_start: float,
    window_end: float,
    args: argparse.Namespace,
) -> dict[str, object]:
    overlap_start = np.maximum(df["t_start"].to_numpy(), window_start)
    overlap_end = np.minimum(df["t_end"].to_numpy(), window_end)
    overlap_sec = np.maximum(0.0, overlap_end - overlap_start)

    mask = overlap_sec > 0
    wdf = df.loc[mask].copy()
    overlap_sec = overlap_sec[mask]

    if wdf.empty:
        return empty_candidate(window_start, window_end, args)

    segment_duration = (
        wdf["t_end"].to_numpy(dtype=float)
        - wdf["t_start"].to_numpy(dtype=float)
    )
    overlap_fraction = np.divide(
        overlap_sec,
        segment_duration,
        out=np.zeros_like(overlap_sec, dtype=float),
        where=segment_duration > 0,
    )

    frames_est = float(
        np.sum(wdf["frames_all"].to_numpy(dtype=float) * overlap_fraction)
    )
    valid_gaze_frames_est = float(
        np.sum(
            wdf["valid_gaze_frames_all"].to_numpy(dtype=float)
            * overlap_fraction
        )
    )
    word_count_est = float(
        np.sum(wdf["_segment_word_count"].to_numpy(dtype=float) * overlap_fraction)
    )

    expected_frames = args.window_seconds * args.fps
    frame_coverage_pct_raw = (
        100.0 * frames_est / expected_frames if expected_frames > 0 else np.nan
    )
    frame_coverage_pct = (
        min(frame_coverage_pct_raw, 100.0)
        if np.isfinite(frame_coverage_pct_raw)
        else np.nan
    )

    gaze_valid_pct = (
        100.0 * valid_gaze_frames_est / frames_est if frames_est > 0 else np.nan
    )
    if np.isfinite(gaze_valid_pct):
        gaze_valid_pct = float(np.clip(gaze_valid_pct, 0.0, 100.0))

    clipped_intervals = [
        (max(float(start), window_start), min(float(end), window_end))
        for start, end in zip(wdf["t_start"], wdf["t_end"])
        if min(float(end), window_end) > max(float(start), window_start)
    ]
    coverage = interval_coverage_and_gaps(
        clipped_intervals,
        window_start=window_start,
        window_end=window_end,
        max_gap_seconds=args.max_gap_seconds,
    )

    fully_within = (
        (wdf["t_start"] >= window_start) & (wdf["t_end"] <= window_end)
    )

    pass_min_words = word_count_est >= args.min_words
    pass_frame_coverage = (
        np.isfinite(frame_coverage_pct)
        and frame_coverage_pct >= args.min_frame_coverage_pct
    )
    pass_gaze_valid = (
        np.isfinite(gaze_valid_pct)
        and gaze_valid_pct >= args.min_gaze_valid_pct
    )
    pass_max_gap = coverage["long_gap_count"] == 0

    failures: list[str] = []
    if not pass_min_words:
        failures.append("min_words")
    if not pass_frame_coverage:
        failures.append("frame_coverage")
    if not pass_gaze_valid:
        failures.append("gaze_valid")
    if not pass_max_gap:
        failures.append("long_gap")

    eligible = not failures

    return {
        "window_start": round(window_start, 6),
        "window_end": round(window_end, 6),
        "window_seconds": round(window_end - window_start, 6),
        "n_segments_overlap": int(len(wdf)),
        "n_segments_fully_within": int(fully_within.sum()),
        "word_count_est": int(round(word_count_est)),
        "words_per_min_est": round(
            word_count_est / (args.window_seconds / 60.0), 6
        ),
        "frames_est": round(frames_est, 3),
        "expected_frames": round(expected_frames, 3),
        "frame_coverage_pct_raw": round(frame_coverage_pct_raw, 6),
        "frame_coverage_pct": round(frame_coverage_pct, 6),
        "valid_gaze_frames_est": round(valid_gaze_frames_est, 3),
        "gaze_valid_pct_frame_weighted": (
            round(gaze_valid_pct, 6) if np.isfinite(gaze_valid_pct) else np.nan
        ),
        "transcript_coverage_sec": round(
            float(coverage["transcript_coverage_sec"]), 6
        ),
        "transcript_coverage_pct": round(
            float(coverage["transcript_coverage_pct"]), 6
        ),
        "max_gap_seconds": round(float(coverage["max_gap_seconds"]), 6),
        "long_gap_count": int(coverage["long_gap_count"]),
        "pass_min_words": bool(pass_min_words),
        "pass_frame_coverage": bool(pass_frame_coverage),
        "pass_gaze_valid": bool(pass_gaze_valid),
        "pass_max_gap": bool(pass_max_gap),
        "criteria_passed": int(
            pass_min_words
            + pass_frame_coverage
            + pass_gaze_valid
            + pass_max_gap
        ),
        "eligible": bool(eligible),
        "eligibility_failures": "|".join(failures),
    }


def empty_candidate(
    window_start: float,
    window_end: float,
    args: argparse.Namespace,
) -> dict[str, object]:
    return {
        "window_start": round(window_start, 6),
        "window_end": round(window_end, 6),
        "window_seconds": round(window_end - window_start, 6),
        "n_segments_overlap": 0,
        "n_segments_fully_within": 0,
        "word_count_est": 0,
        "words_per_min_est": 0.0,
        "frames_est": 0.0,
        "expected_frames": round(args.window_seconds * args.fps, 3),
        "frame_coverage_pct_raw": 0.0,
        "frame_coverage_pct": 0.0,
        "valid_gaze_frames_est": 0.0,
        "gaze_valid_pct_frame_weighted": np.nan,
        "transcript_coverage_sec": 0.0,
        "transcript_coverage_pct": 0.0,
        "max_gap_seconds": round(window_end - window_start, 6),
        "long_gap_count": 1,
        "pass_min_words": False,
        "pass_frame_coverage": False,
        "pass_gaze_valid": False,
        "pass_max_gap": False,
        "criteria_passed": 0,
        "eligible": False,
        "eligibility_failures": (
            "min_words|frame_coverage|gaze_valid|long_gap"
        ),
    }


def make_candidates(df: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    t_min = float(df["t_start"].min())
    t_max = float(df["t_end"].max())
    available_duration = t_max - t_min

    if available_duration < args.window_seconds:
        raise ValueError(
            "Video-aligned duration is shorter than the requested window: "
            f"available={available_duration:.3f}s, "
            f"window={args.window_seconds:.3f}s."
        )

    last_start = t_max - args.window_seconds
    n_steps = int(math.floor((last_start - t_min) / args.step_seconds + 1e-9))
    starts = [t_min + i * args.step_seconds for i in range(n_steps + 1)]

    rows = [
        candidate_metrics(
            df,
            window_start=float(start),
            window_end=float(start + args.window_seconds),
            args=args,
        )
        for start in starts
    ]
    candidates = pd.DataFrame(rows)

    candidates = candidates.sort_values(
        by=[
            "eligible",
            "criteria_passed",
            "gaze_valid_pct_frame_weighted",
            "frame_coverage_pct",
            "word_count_est",
            "window_start",
        ],
        ascending=[False, False, False, False, False, True],
        na_position="last",
    ).reset_index(drop=True)

    candidates.insert(0, "rank", np.arange(1, len(candidates) + 1))
    candidates["eligible_rank"] = pd.Series(pd.NA, index=candidates.index, dtype="Int64")
    eligible_mask = candidates["eligible"].astype(bool)
    candidates.loc[eligible_mask, "eligible_rank"] = np.arange(
        1, int(eligible_mask.sum()) + 1
    )

    return candidates


def select_segments(
    df: pd.DataFrame,
    window_start: float,
    window_end: float,
    rebase_time: bool,
) -> tuple[pd.DataFrame, int]:
    overlap_mask = (df["t_end"] > window_start) & (df["t_start"] < window_end)
    full_mask = (df["t_start"] >= window_start) & (df["t_end"] <= window_end)

    boundary_excluded = int((overlap_mask & ~full_mask).sum())
    out = df.loc[full_mask].copy()

    internal_cols = [c for c in out.columns if c.startswith("_")]
    if internal_cols:
        out = out.drop(columns=internal_cols)

    out.insert(0, "selected_window_start", window_start)
    out.insert(1, "selected_window_end", window_end)
    out.insert(2, "original_t_start", out["t_start"])
    out.insert(3, "original_t_end", out["t_end"])

    out["t_start_rel"] = out["original_t_start"] - window_start
    out["t_end_rel"] = out["original_t_end"] - window_start

    if rebase_time:
        out["t_start"] = out["t_start_rel"]
        out["t_end"] = out["t_end_rel"]

    return out.reset_index(drop=True), boundary_excluded


def summary_row(
    args: argparse.Namespace,
    input_path: Path,
    output_path: Path,
    candidates: pd.DataFrame,
    selected: pd.Series | None,
    boundary_excluded: int,
) -> pd.DataFrame:
    base: dict[str, object] = {
        "script_version": VERSION,
        "selection_rule": SELECTION_RULE,
        "selection_status": (
            "selected" if selected is not None else "no_eligible_window"
        ),
        "video_id": args.video_id if args.video_id is not None else "",
        "input_file": str(input_path),
        "output_file": str(output_path),
        "candidate_count": int(len(candidates)),
        "eligible_count": int(candidates["eligible"].sum()),
        "window_seconds_requested": args.window_seconds,
        "step_seconds": args.step_seconds,
        "fps": args.fps,
        "min_words": args.min_words,
        "min_frame_coverage_pct": args.min_frame_coverage_pct,
        "min_gaze_valid_pct": args.min_gaze_valid_pct,
        "max_gap_seconds_allowed": args.max_gap_seconds,
        "selected_output_boundary_policy": "fully_contained_segments_only",
        "boundary_overlap_segments_excluded": boundary_excluded,
        "rebase_time": bool(args.rebase_time),
    }

    if selected is not None:
        for key, value in selected.to_dict().items():
            if key not in base:
                base[key] = value
    else:
        metric_cols = [
            "window_start",
            "window_end",
            "word_count_est",
            "frames_est",
            "frame_coverage_pct",
            "gaze_valid_pct_frame_weighted",
            "max_gap_seconds",
            "long_gap_count",
        ]
        for col in metric_cols:
            base[col] = np.nan

    return pd.DataFrame([base])


def write_empty_selected_output(
    df: pd.DataFrame,
    output_path: Path,
) -> None:
    out = df.iloc[0:0].copy()
    internal_cols = [c for c in out.columns if c.startswith("_")]
    if internal_cols:
        out = out.drop(columns=internal_cols)

    for position, col in enumerate(
        [
            "selected_window_start",
            "selected_window_end",
            "original_t_start",
            "original_t_end",
        ]
    ):
        out.insert(position, col, pd.Series(dtype=float))

    out["t_start_rel"] = pd.Series(dtype=float)
    out["t_end_rel"] = pd.Series(dtype=float)
    out.to_csv(output_path, index=False, encoding="utf-8-sig")


def validate_args(args: argparse.Namespace) -> None:
    positive = {
        "window_seconds": args.window_seconds,
        "step_seconds": args.step_seconds,
        "fps": args.fps,
    }
    for name, value in positive.items():
        if value <= 0:
            raise ValueError(f"--{name.replace('_', '-')} must be > 0.")

    pct_args = {
        "min_frame_coverage_pct": args.min_frame_coverage_pct,
        "min_gaze_valid_pct": args.min_gaze_valid_pct,
    }
    for name, value in pct_args.items():
        if not 0 <= value <= 100:
            raise ValueError(
                f"--{name.replace('_', '-')} must be between 0 and 100."
            )

    if args.min_words < 0:
        raise ValueError("--min-words must be >= 0.")
    if args.max_gap_seconds < 0:
        raise ValueError("--max-gap-seconds must be >= 0.")


def main() -> int:
    args = parse_args()
    validate_args(args)

    input_path = Path(args.input)
    output_path = Path(args.output)
    summary_path = (
        Path(args.summary_output)
        if args.summary_output
        else output_path.with_name("selected_window_summary_v0_2.csv")
    )
    candidates_path = (
        Path(args.candidates_output)
        if args.candidates_output
        else output_path.with_name("candidate_windows_v0_2.csv")
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    candidates_path.parent.mkdir(parents=True, exist_ok=True)

    raw = pd.read_csv(input_path)
    df = normalize_input(raw)

    if args.video_id is not None and "video_id" not in df.columns:
        df.insert(0, "video_id", args.video_id)

    candidates = make_candidates(df, args)
    candidates.to_csv(candidates_path, index=False, encoding="utf-8-sig")

    eligible = candidates[candidates["eligible"].astype(bool)]
    selected: pd.Series | None = None
    boundary_excluded = 0

    if not eligible.empty:
        selected = eligible.iloc[0]
        selected_df, boundary_excluded = select_segments(
            df=df,
            window_start=float(selected["window_start"]),
            window_end=float(selected["window_end"]),
            rebase_time=args.rebase_time,
        )
        selected_df.to_csv(output_path, index=False, encoding="utf-8-sig")
    else:
        write_empty_selected_output(df, output_path)

    summary = summary_row(
        args=args,
        input_path=input_path,
        output_path=output_path,
        candidates=candidates,
        selected=selected,
        boundary_excluded=boundary_excluded,
    )
    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")

    print(f"Saved candidate windows: {candidates_path}")
    print(f"Saved selected-window summary: {summary_path}")
    print(f"Saved selected-window data: {output_path}")
    print(f"Selection status: {summary.iloc[0]['selection_status']}")
    print(f"Eligible windows: {int(candidates['eligible'].sum())}/{len(candidates)}")

    if selected is not None:
        print("\nSelected window:")
        display = [
            "window_start",
            "window_end",
            "word_count_est",
            "frame_coverage_pct",
            "gaze_valid_pct_frame_weighted",
            "max_gap_seconds",
        ]
        print(selected[display].to_string())
    else:
        print(
            "\nNo candidate passed all hard eligibility criteria. "
            "No fallback window was selected."
        )

    print(f"\nTop {min(args.top_n, len(candidates))} candidates:")
    display_cols = [
        "rank",
        "eligible_rank",
        "eligible",
        "eligibility_failures",
        "window_start",
        "window_end",
        "word_count_est",
        "frame_coverage_pct",
        "gaze_valid_pct_frame_weighted",
        "max_gap_seconds",
    ]
    print(candidates[display_cols].head(args.top_n).to_string(index=False))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
