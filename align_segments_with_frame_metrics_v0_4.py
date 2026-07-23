#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Align transcript segments with frame metrics and refined blink events, v0.4.

Primary additions
-----------------
- explicit safe parsing of boolean CSV columns;
- time-based frame exposure intervals with tracking-gap caps;
- face-valid, gaze-valid, and blink-observation durations;
- segment-level median gaze outcomes;
- recording-level valid-frame gaze reference medians;
- primary blink counts exclude uncertain candidates/episodes;
- separate uncertain-event counts;
- dynamic boundary-window column names;
- full, speech-only, and internal-pause summaries.

Intervals use the half-open convention [start, end).
Blink events are assigned by event start time.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd


VERSION = "v0.4"

PRIMARY_BLINK_EVENT_TYPES = {
    "single_blink",
    "blink_cluster_member",
}
UNCERTAIN_BLINK_EVENT_TYPES = {
    "single_blink_candidate",
    "blink_containing_episode",
}


def parse_bool_series(series: pd.Series, name: str) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False).astype(bool)

    true_values = {"true", "1", "yes", "y", "t"}
    false_values = {"false", "0", "no", "n", "f", "", "nan", "none"}

    def parse(value: Any) -> bool:
        if pd.isna(value):
            return False
        text = str(value).strip().lower()
        if text in true_values:
            return True
        if text in false_values:
            return False
        raise ValueError(f"Unrecognized boolean in {name}: {value!r}")

    return series.map(parse).astype(bool)


def find_first_existing_column(
    frame: pd.DataFrame,
    candidates: list[str],
    label: str,
) -> str:
    for column in candidates:
        if column in frame.columns:
            return column
    raise ValueError(f"Could not find {label}. Tried: {candidates}")


def load_segments(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Segments file not found: {path}")

    segments = pd.read_csv(path)
    if "segment_id" not in segments.columns:
        segments["segment_id"] = range(1, len(segments) + 1)

    if {"t_start", "t_end"}.issubset(segments.columns):
        segments["start_sec"] = pd.to_numeric(
            segments["t_start"], errors="coerce"
        )
        segments["end_sec"] = pd.to_numeric(
            segments["t_end"], errors="coerce"
        )
    else:
        if "start_sec" not in segments.columns:
            start_column = find_first_existing_column(
                segments,
                [
                    "segment_start_sec",
                    "start_time_sec",
                    "onset",
                    "onset_sec",
                    "begin_sec",
                ],
                "segment start column",
            )
            segments["start_sec"] = pd.to_numeric(
                segments[start_column], errors="coerce"
            )

        if "end_sec" not in segments.columns:
            end_candidates = [
                "segment_end_sec",
                "end_time_sec",
                "offset",
                "offset_sec",
                "finish_sec",
            ]
            end_column = next(
                (
                    column
                    for column in end_candidates
                    if column in segments.columns
                ),
                None,
            )
            if end_column is not None:
                segments["end_sec"] = pd.to_numeric(
                    segments[end_column], errors="coerce"
                )
            else:
                duration_column = next(
                    (
                        column
                        for column in (
                            "duration",
                            "duration_sec",
                            "segment_duration_sec",
                        )
                        if column in segments.columns
                    ),
                    None,
                )
                if duration_column is None:
                    raise ValueError(
                        "Could not derive segment end time."
                    )
                segments["end_sec"] = (
                    segments["start_sec"]
                    + pd.to_numeric(
                        segments[duration_column],
                        errors="coerce",
                    )
                )

    if (
        segments["start_sec"].isna().any()
        or segments["end_sec"].isna().any()
    ):
        raise ValueError("Some segment timestamps are invalid.")
    if (segments["end_sec"] <= segments["start_sec"]).any():
        raise ValueError("Every segment must have end_sec > start_sec.")

    if "internal_pause_intervals_json" not in segments.columns:
        segments["internal_pause_intervals_json"] = "[]"

    return segments.sort_values(
        ["start_sec", "end_sec", "segment_id"]
    ).reset_index(drop=True)


def load_frames(
    path: Path,
    max_frame_gap_multiplier: float,
) -> tuple[pd.DataFrame, str, float, float]:
    if not path.exists():
        raise FileNotFoundError(f"Frame metrics file not found: {path}")

    frames = pd.read_csv(path)
    time_column = find_first_existing_column(
        frames,
        ["t_sec", "time_sec", "timestamp_sec", "frame_time_sec"],
        "frame time column",
    )
    frames[time_column] = pd.to_numeric(
        frames[time_column], errors="coerce"
    )
    if frames[time_column].isna().any():
        raise ValueError("Frame metrics contain invalid timestamps.")

    for column in ("ear", "gaze_x", "gaze_y", "gaze_nx", "gaze_ny"):
        if column in frames.columns:
            frames[column] = pd.to_numeric(
                frames[column], errors="coerce"
            )

    if "gaze_x" not in frames.columns:
        frames["gaze_x"] = (
            frames["gaze_nx"] if "gaze_nx" in frames.columns else np.nan
        )
    if "gaze_y" not in frames.columns:
        frames["gaze_y"] = (
            frames["gaze_ny"] if "gaze_ny" in frames.columns else np.nan
        )

    if "face_ok" not in frames.columns:
        frames["face_ok"] = frames.get("ear", pd.Series(np.nan, index=frames.index)).notna()
    else:
        frames["face_ok"] = parse_bool_series(frames["face_ok"], "face_ok")

    if "ear_valid" not in frames.columns:
        frames["ear_valid"] = (
            frames["face_ok"]
            & frames.get(
                "ear",
                pd.Series(np.nan, index=frames.index),
            ).notna()
        )
    else:
        frames["ear_valid"] = parse_bool_series(
            frames["ear_valid"], "ear_valid"
        )

    if "blink_observation_valid" not in frames.columns:
        frames["blink_observation_valid"] = frames["ear_valid"]
    else:
        frames["blink_observation_valid"] = parse_bool_series(
            frames["blink_observation_valid"],
            "blink_observation_valid",
        )

    if "gaze_valid" not in frames.columns:
        frames["gaze_valid"] = (
            frames["face_ok"]
            & frames["gaze_x"].notna()
            & frames["gaze_y"].notna()
        )
    else:
        frames["gaze_valid"] = parse_bool_series(
            frames["gaze_valid"], "gaze_valid"
        )
        frames["gaze_valid"] = (
            frames["gaze_valid"]
            & frames["gaze_x"].notna()
            & frames["gaze_y"].notna()
        )

    if "head_pose_valid" not in frames.columns:
        frames["head_pose_valid"] = False
    else:
        frames["head_pose_valid"] = parse_bool_series(
            frames["head_pose_valid"], "head_pose_valid"
        )
    for column in (
        "head_yaw_deg",
        "head_pitch_deg",
        "head_roll_deg",
        "ear",
    ):
        if column not in frames.columns:
            frames[column] = np.nan
        frames[column] = pd.to_numeric(
            frames[column], errors="coerce"
        )

    frames = frames.sort_values(time_column).reset_index(drop=True)
    timestamps = frames[time_column].to_numpy(dtype=float)
    positive_differences = np.diff(timestamps)
    positive_differences = positive_differences[
        positive_differences > 0
    ]
    median_interval = (
        float(np.median(positive_differences))
        if len(positive_differences)
        else 1.0 / 25.0
    )
    max_interval = max_frame_gap_multiplier * median_interval

    if len(frames):
        next_times = np.r_[timestamps[1:], timestamps[-1] + median_interval]
        raw_intervals = np.maximum(0.0, next_times - timestamps)
        capped_intervals = np.minimum(raw_intervals, max_interval)
        frames["_interval_start_sec"] = timestamps
        frames["_interval_end_sec"] = timestamps + capped_intervals
        frames["_frame_exposure_sec"] = capped_intervals
    else:
        frames["_interval_start_sec"] = []
        frames["_interval_end_sec"] = []
        frames["_frame_exposure_sec"] = []

    return frames, time_column, median_interval, max_interval


def load_events(path: Path | None) -> pd.DataFrame:
    if path is None:
        return pd.DataFrame(
            columns=[
                "blink_start_sec",
                "blink_end_sec",
                "event_type",
            ]
        )
    if not path.exists():
        raise FileNotFoundError(f"Blink file not found: {path}")

    events = pd.read_csv(path)
    if events.empty:
        return pd.DataFrame(
            columns=[
                "blink_start_sec",
                "blink_end_sec",
                "event_type",
            ]
        )

    start_column = find_first_existing_column(
        events,
        ["blink_start_sec", "start_sec", "event_start_sec"],
        "blink start column",
    )
    end_column = find_first_existing_column(
        events,
        ["blink_end_sec", "end_sec", "event_end_sec"],
        "blink end column",
    )

    events = events.copy()
    events["blink_start_sec"] = pd.to_numeric(
        events[start_column], errors="coerce"
    )
    events["blink_end_sec"] = pd.to_numeric(
        events[end_column], errors="coerce"
    )
    if (
        events["blink_start_sec"].isna().any()
        or events["blink_end_sec"].isna().any()
    ):
        raise ValueError("Blink file contains invalid timestamps.")

    if "event_type" not in events.columns:
        events["event_type"] = "single_blink_candidate"
    events["event_type"] = events["event_type"].astype(str).str.strip()

    return events.sort_values("blink_start_sec").reset_index(drop=True)


def parse_pause_intervals(value: Any) -> list[tuple[float, float]]:
    if pd.isna(value):
        return []
    if isinstance(value, list):
        raw = value
    else:
        text = str(value).strip()
        if not text or text.lower() in {"nan", "none"}:
            return []
        try:
            raw = json.loads(text)
        except json.JSONDecodeError:
            return []

    intervals: list[tuple[float, float]] = []
    for item in raw:
        if isinstance(item, dict):
            start = item.get(
                "start_sec",
                item.get("start", item.get("pause_start_sec")),
            )
            end = item.get(
                "end_sec",
                item.get("end", item.get("pause_end_sec")),
            )
        elif isinstance(item, (list, tuple)) and len(item) >= 2:
            start, end = item[0], item[1]
        else:
            continue

        try:
            start_value = float(start)
            end_value = float(end)
        except (TypeError, ValueError):
            continue
        if (
            math.isfinite(start_value)
            and math.isfinite(end_value)
            and end_value > start_value
        ):
            intervals.append((start_value, end_value))
    return merge_intervals(intervals)


def merge_intervals(
    intervals: Iterable[tuple[float, float]],
) -> list[tuple[float, float]]:
    ordered = sorted(intervals)
    merged: list[list[float]] = []
    for start, end in ordered:
        if not merged or start > merged[-1][1]:
            merged.append([start, end])
        else:
            merged[-1][1] = max(merged[-1][1], end)
    return [(start, end) for start, end in merged]


def clipped_intervals(
    intervals: Iterable[tuple[float, float]],
    start: float,
    end: float,
) -> list[tuple[float, float]]:
    clipped = []
    for interval_start, interval_end in intervals:
        left = max(start, interval_start)
        right = min(end, interval_end)
        if right > left:
            clipped.append((left, right))
    return merge_intervals(clipped)


def interval_total(
    intervals: Iterable[tuple[float, float]],
) -> float:
    return float(sum(end - start for start, end in intervals))


def overlap_lengths(
    interval_starts: np.ndarray,
    interval_ends: np.ndarray,
    target_start: float,
    target_end: float,
) -> np.ndarray:
    return np.maximum(
        0.0,
        np.minimum(interval_ends, target_end)
        - np.maximum(interval_starts, target_start),
    )


def exposure_in_intervals(
    frames: pd.DataFrame,
    target_intervals: list[tuple[float, float]],
    valid_mask: pd.Series | np.ndarray | None = None,
) -> float:
    if frames.empty or not target_intervals:
        return 0.0

    starts = frames["_interval_start_sec"].to_numpy(dtype=float)
    ends = frames["_interval_end_sec"].to_numpy(dtype=float)
    weights = np.zeros(len(frames), dtype=float)
    for target_start, target_end in target_intervals:
        weights += overlap_lengths(
            starts,
            ends,
            target_start,
            target_end,
        )

    if valid_mask is not None:
        mask = np.asarray(valid_mask, dtype=bool)
        weights = np.where(mask, weights, 0.0)
    return float(weights.sum())


def timestamp_mask(
    timestamps: pd.Series,
    intervals: list[tuple[float, float]],
) -> pd.Series:
    mask = pd.Series(False, index=timestamps.index)
    for start, end in intervals:
        mask |= (timestamps >= start) & (timestamps < end)
    return mask


def numeric_summary(
    values: pd.Series,
    prefix: str,
) -> dict[str, Any]:
    clean = pd.to_numeric(values, errors="coerce").dropna()
    if clean.empty:
        return {
            f"{prefix}_mean": np.nan,
            f"{prefix}_median": np.nan,
            f"{prefix}_sd": np.nan,
            f"{prefix}_iqr": np.nan,
        }
    return {
        f"{prefix}_mean": float(clean.mean()),
        f"{prefix}_median": float(clean.median()),
        f"{prefix}_sd": float(clean.std(ddof=1)) if len(clean) > 1 else 0.0,
        f"{prefix}_iqr": float(clean.quantile(0.75) - clean.quantile(0.25)),
    }


def summarize_interval_set(
    frames: pd.DataFrame,
    time_column: str,
    intervals: list[tuple[float, float]],
    suffix: str,
) -> dict[str, Any]:
    nominal_duration = interval_total(intervals)
    if not intervals:
        return {
            f"nominal_duration_sec_{suffix}": 0.0,
            f"frames_{suffix}": 0,
            f"observed_frame_duration_sec_{suffix}": 0.0,
            f"face_valid_duration_sec_{suffix}": 0.0,
            f"gaze_valid_duration_sec_{suffix}": 0.0,
            f"blink_observation_duration_sec_{suffix}": 0.0,
            f"valid_gaze_frames_{suffix}": 0,
            f"valid_gaze_frame_pct_{suffix}": np.nan,
            f"valid_gaze_pct_{suffix}": np.nan,
            **numeric_summary(pd.Series(dtype=float), f"gaze_x_{suffix}"),
            **numeric_summary(pd.Series(dtype=float), f"gaze_y_{suffix}"),
            **numeric_summary(pd.Series(dtype=float), f"ear_{suffix}"),
            **numeric_summary(pd.Series(dtype=float), f"head_yaw_deg_{suffix}"),
            **numeric_summary(pd.Series(dtype=float), f"head_pitch_deg_{suffix}"),
            **numeric_summary(pd.Series(dtype=float), f"head_roll_deg_{suffix}"),
        }

    in_timestamps = timestamp_mask(frames[time_column], intervals)
    subset = frames.loc[in_timestamps]
    gaze_subset = subset.loc[subset["gaze_valid"]]
    pose_subset = subset.loc[subset["head_pose_valid"]]

    observed_duration = exposure_in_intervals(frames, intervals)
    face_duration = exposure_in_intervals(
        frames,
        intervals,
        frames["face_ok"],
    )
    gaze_duration = exposure_in_intervals(
        frames,
        intervals,
        frames["gaze_valid"],
    )
    blink_duration = exposure_in_intervals(
        frames,
        intervals,
        frames["blink_observation_valid"],
    )

    frame_count = len(subset)
    valid_gaze_frames = len(gaze_subset)
    frame_pct = (
        100.0 * valid_gaze_frames / frame_count
        if frame_count
        else np.nan
    )
    duration_pct = (
        100.0 * gaze_duration / observed_duration
        if observed_duration > 0
        else np.nan
    )

    return {
        f"nominal_duration_sec_{suffix}": nominal_duration,
        f"frames_{suffix}": frame_count,
        f"observed_frame_duration_sec_{suffix}": observed_duration,
        f"face_valid_duration_sec_{suffix}": face_duration,
        f"gaze_valid_duration_sec_{suffix}": gaze_duration,
        f"blink_observation_duration_sec_{suffix}": blink_duration,
        f"valid_gaze_frames_{suffix}": valid_gaze_frames,
        f"valid_gaze_frame_pct_{suffix}": frame_pct,
        f"valid_gaze_pct_{suffix}": duration_pct,
        **numeric_summary(gaze_subset["gaze_x"], f"gaze_x_{suffix}"),
        **numeric_summary(gaze_subset["gaze_y"], f"gaze_y_{suffix}"),
        **numeric_summary(subset["ear"], f"ear_{suffix}"),
        **numeric_summary(
            pose_subset["head_yaw_deg"],
            f"head_yaw_deg_{suffix}",
        ),
        **numeric_summary(
            pose_subset["head_pitch_deg"],
            f"head_pitch_deg_{suffix}",
        ),
        **numeric_summary(
            pose_subset["head_roll_deg"],
            f"head_roll_deg_{suffix}",
        ),
    }


def count_events_by_start(
    events: pd.DataFrame,
    intervals: list[tuple[float, float]],
    allowed_types: set[str] | None,
) -> int:
    if events.empty or not intervals:
        return 0
    subset = events
    if allowed_types is not None:
        subset = subset[subset["event_type"].isin(allowed_types)]
    if subset.empty:
        return 0
    return int(
        timestamp_mask(
            subset["blink_start_sec"],
            intervals,
        ).sum()
    )


def boundary_event_counts(
    events: pd.DataFrame,
    boundary: float,
    window_sec: float,
    allowed_types: set[str],
) -> tuple[int, int]:
    subset = events[events["event_type"].isin(allowed_types)]
    starts = subset["blink_start_sec"]
    pre = int(
        (
            (starts >= boundary - window_sec)
            & (starts < boundary)
        ).sum()
    )
    post = int(
        (
            (starts >= boundary)
            & (starts < boundary + window_sec)
        ).sum()
    )
    return pre, post


def recording_reference_summary(
    frames: pd.DataFrame,
) -> dict[str, float]:
    valid = frames[frames["gaze_valid"]]
    return {
        "recording_gaze_x_median_valid_frames": (
            float(valid["gaze_x"].median()) if len(valid) else np.nan
        ),
        "recording_gaze_y_median_valid_frames": (
            float(valid["gaze_y"].median()) if len(valid) else np.nan
        ),
    }


def align(
    segments: pd.DataFrame,
    frames: pd.DataFrame,
    time_column: str,
    events: pd.DataFrame,
    boundary_window_sec: float,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    reference = recording_reference_summary(frames)
    boundary_label = f"{int(round(boundary_window_sec * 1000))}ms"

    for _, segment in segments.iterrows():
        start = float(segment["start_sec"])
        end = float(segment["end_sec"])
        all_intervals = [(start, end)]

        pauses = clipped_intervals(
            parse_pause_intervals(
                segment.get("internal_pause_intervals_json", "[]")
            ),
            start,
            end,
        )
        speech_intervals = subtract_intervals(
            all_intervals,
            pauses,
        )

        row = segment.to_dict()
        row["segment_duration_sec"] = end - start
        row["internal_pause_total_sec"] = interval_total(pauses)
        row["speech_duration_sec"] = interval_total(speech_intervals)

        row.update(
            summarize_interval_set(
                frames,
                time_column,
                all_intervals,
                "all",
            )
        )
        row.update(
            summarize_interval_set(
                frames,
                time_column,
                speech_intervals,
                "speech",
            )
        )
        row.update(
            summarize_interval_set(
                frames,
                time_column,
                pauses,
                "internal_pause",
            )
        )
        row.update(reference)

        for scope, intervals in (
            ("all", all_intervals),
            ("speech", speech_intervals),
            ("internal_pause", pauses),
        ):
            row[f"refined_blink_count_{scope}"] = (
                count_events_by_start(
                    events,
                    intervals,
                    PRIMARY_BLINK_EVENT_TYPES,
                )
            )
            row[f"uncertain_blink_event_count_{scope}"] = (
                count_events_by_start(
                    events,
                    intervals,
                    UNCERTAIN_BLINK_EVENT_TYPES,
                )
            )
            row[f"all_refined_event_rows_count_{scope}"] = (
                count_events_by_start(events, intervals, None)
            )

        for boundary_name, boundary in (
            ("start", start),
            ("end", end),
        ):
            pre, post = boundary_event_counts(
                events,
                boundary,
                boundary_window_sec,
                PRIMARY_BLINK_EVENT_TYPES,
            )
            row[
                f"primary_blink_count_pre_{boundary_name}_{boundary_label}"
            ] = pre
            row[
                f"primary_blink_count_post_{boundary_name}_{boundary_label}"
            ] = post

        row["gaze_x_centered_frame_reference_all"] = (
            row["gaze_x_all_median"]
            - reference["recording_gaze_x_median_valid_frames"]
            if math.isfinite(
                float(row["gaze_x_all_median"])
            )
            and math.isfinite(
                reference["recording_gaze_x_median_valid_frames"]
            )
            else np.nan
        )
        row["gaze_y_centered_frame_reference_all"] = (
            row["gaze_y_all_median"]
            - reference["recording_gaze_y_median_valid_frames"]
            if math.isfinite(
                float(row["gaze_y_all_median"])
            )
            and math.isfinite(
                reference["recording_gaze_y_median_valid_frames"]
            )
            else np.nan
        )
        rows.append(row)

    return pd.DataFrame(rows)


def subtract_intervals(
    base_intervals: list[tuple[float, float]],
    excluded_intervals: list[tuple[float, float]],
) -> list[tuple[float, float]]:
    result = merge_intervals(base_intervals)
    for excluded_start, excluded_end in merge_intervals(excluded_intervals):
        updated: list[tuple[float, float]] = []
        for start, end in result:
            if excluded_end <= start or excluded_start >= end:
                updated.append((start, end))
                continue
            if excluded_start > start:
                updated.append((start, excluded_start))
            if excluded_end < end:
                updated.append((excluded_end, end))
        result = updated
    return result


def write_metadata(
    path: Path,
    segments: pd.DataFrame,
    frames: pd.DataFrame,
    events: pd.DataFrame,
    output: pd.DataFrame,
    time_column: str,
    boundary_window_sec: float,
    median_frame_interval_sec: float,
    max_frame_interval_sec: float,
) -> None:
    event_type_counts = (
        events["event_type"].value_counts(dropna=False).to_dict()
        if len(events)
        else {}
    )
    rows = [
        ("script_version", VERSION),
        ("segments_rows", len(segments)),
        ("frame_rows", len(frames)),
        ("event_rows", len(events)),
        ("output_rows", len(output)),
        ("frame_time_column", time_column),
        ("median_frame_interval_sec", median_frame_interval_sec),
        ("max_counted_frame_interval_sec", max_frame_interval_sec),
        ("boundary_window_sec", boundary_window_sec),
        (
            "primary_blink_event_types",
            "|".join(sorted(PRIMARY_BLINK_EVENT_TYPES)),
        ),
        (
            "uncertain_blink_event_types",
            "|".join(sorted(UNCERTAIN_BLINK_EVENT_TYPES)),
        ),
        (
            "blink_assignment_rule",
            "event start time in half-open segment interval [start,end)",
        ),
        (
            "frame_exposure_rule",
            "each frame represents [t_i,min(t_next,t_i+gap_cap)); last frame uses median interval",
        ),
        (
            "valid_gaze_pct_rule",
            "gaze_valid_duration / observed_frame_duration * 100",
        ),
        (
            "recording_gaze_reference",
            "median across all valid frame-level combined gaze values",
        ),
        (
            "event_type_counts_json",
            json.dumps(event_type_counts, ensure_ascii=False),
        ),
    ]
    pd.DataFrame(rows, columns=["key", "value"]).to_csv(
        path,
        index=False,
        encoding="utf-8-sig",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--segments", required=True)
    parser.add_argument("--frames", required=True)
    parser.add_argument("--blinks", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--metadata-output", required=True)
    parser.add_argument("--boundary-window-sec", type=float, default=0.5)
    parser.add_argument(
        "--max-frame-gap-multiplier",
        type=float,
        default=1.75,
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.boundary_window_sec < 0:
        raise ValueError("boundary_window_sec must be non-negative.")
    if args.max_frame_gap_multiplier <= 0:
        raise ValueError(
            "max_frame_gap_multiplier must be positive."
        )

    segment_path = Path(args.segments)
    frame_path = Path(args.frames)
    blink_path = Path(args.blinks)
    output_path = Path(args.output)
    metadata_path = Path(args.metadata_output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)

    segments = load_segments(segment_path)
    frames, time_column, median_interval, max_interval = load_frames(
        frame_path,
        args.max_frame_gap_multiplier,
    )
    events = load_events(blink_path)

    aligned = align(
        segments,
        frames,
        time_column,
        events,
        args.boundary_window_sec,
    )
    aligned.to_csv(output_path, index=False, encoding="utf-8-sig")
    write_metadata(
        metadata_path,
        segments,
        frames,
        events,
        aligned,
        time_column,
        args.boundary_window_sec,
        median_interval,
        max_interval,
    )

    print(f"Saved aligned output: {output_path}")
    print(f"Saved metadata: {metadata_path}")
    print(f"Segments: {len(segments)}")
    print(f"Frames: {len(frames)}")
    print(f"Refined events: {len(events)}")
    print(
        "Primary blinks assigned:",
        int(aligned["refined_blink_count_all"].sum()),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
