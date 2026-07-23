#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""Outcome-blind technical diagnostics for the EyeWink pilot pipeline, v0.1."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

VERSION = "v0.1"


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


def numeric_quantiles(frame: pd.DataFrame, columns: list[str], group: str) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for column in columns:
        if column not in frame.columns:
            continue
        values = pd.to_numeric(frame[column], errors="coerce").dropna()
        if values.empty:
            continue
        rows.append({
            "group": group,
            "variable": column,
            "n": len(values),
            "missing_n": int(len(frame) - len(values)),
            "mean": float(values.mean()),
            "sd": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
            "min": float(values.min()),
            "p01": float(values.quantile(0.01)),
            "p05": float(values.quantile(0.05)),
            "p10": float(values.quantile(0.10)),
            "p25": float(values.quantile(0.25)),
            "median": float(values.median()),
            "p75": float(values.quantile(0.75)),
            "p90": float(values.quantile(0.90)),
            "p95": float(values.quantile(0.95)),
            "p99": float(values.quantile(0.99)),
            "max": float(values.max()),
        })
    return pd.DataFrame(rows)


def bool_summary(frame: pd.DataFrame, columns: list[str], group: str) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for column in columns:
        if column not in frame.columns:
            continue
        values = parse_bool_series(frame[column], column)
        rows.append({
            "group": group,
            "variable": column,
            "rows": len(values),
            "true_n": int(values.sum()),
            "false_n": int((~values).sum()),
            "true_pct": float(values.mean() * 100.0) if len(values) else np.nan,
        })
    return pd.DataFrame(rows)


def load_frames(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    if "t_sec" not in frame.columns:
        raise ValueError("Frames file must contain t_sec.")
    frame["t_sec"] = pd.to_numeric(frame["t_sec"], errors="coerce")
    if frame["t_sec"].isna().any():
        raise ValueError("Invalid frame timestamps.")
    return frame.sort_values("t_sec").reset_index(drop=True)


def load_events(path: Path) -> pd.DataFrame:
    events = pd.read_csv(path)
    if events.empty:
        return events
    required = {"event_type", "blink_start_sec", "blink_end_sec", "duration_sec"}
    missing = required - set(events.columns)
    if missing:
        raise ValueError(f"Refined event columns missing: {sorted(missing)}")
    for column in ("blink_start_sec", "blink_end_sec", "duration_sec"):
        events[column] = pd.to_numeric(events[column], errors="coerce")
    return events.sort_values("blink_start_sec").reset_index(drop=True)


def load_segments(path: Path) -> pd.DataFrame:
    segments = pd.read_csv(path)
    if "segment_id" not in segments.columns:
        segments["segment_id"] = range(1, len(segments) + 1)
    return segments


def frame_summaries(frames: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    bool_columns = [
        "face_ok", "ear_valid", "blink_observation_valid",
        "geometry_valid_left_eye", "geometry_valid_right_eye",
        "closure_valid_for_gaze_left_eye", "closure_valid_for_gaze_right_eye",
        "coordinate_valid_left_eye", "coordinate_valid_right_eye",
        "gaze_valid_left_eye", "gaze_valid_right_eye", "gaze_valid",
        "head_pose_valid",
    ]
    numeric_columns = [
        "ear_left", "ear_right", "ear",
        "eye_width_px_left_eye", "eye_width_px_right_eye",
        "eye_aperture_px_left_eye", "eye_aperture_px_right_eye",
        "horizontal_denominator_px_left_eye", "horizontal_denominator_px_right_eye",
        "vertical_denominator_px_left_eye", "vertical_denominator_px_right_eye",
        "gaze_x_left_eye", "gaze_x_right_eye", "gaze_y_left_eye", "gaze_y_right_eye",
        "gaze_x", "gaze_y", "n_valid_eyes",
        "head_yaw_deg", "head_pitch_deg", "head_roll_deg",
    ]
    return (
        bool_summary(frames, bool_columns, "frames"),
        numeric_quantiles(frames, numeric_columns, "frames"),
    )


def event_summaries(events: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    if events.empty:
        return pd.DataFrame(columns=["event_type", "n", "pct"]), pd.DataFrame()

    counts = events["event_type"].value_counts(dropna=False).rename_axis("event_type").reset_index(name="n")
    counts["pct"] = counts["n"] / len(events) * 100.0

    blocks = [numeric_quantiles(events, ["duration_sec", "min_ear", "baseline_context_ear", "relative_min_ear"], "all_events")]
    for event_type, group in events.groupby("event_type", dropna=False):
        blocks.append(numeric_quantiles(group, ["duration_sec", "min_ear", "baseline_context_ear", "relative_min_ear"], f"event_type={event_type}"))
    return counts, pd.concat(blocks, ignore_index=True)


def segment_quantiles(segments: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "segment_duration_sec", "speech_duration_sec", "internal_pause_total_sec",
        "observed_frame_duration_sec_all", "face_valid_duration_sec_all",
        "gaze_valid_duration_sec_all", "valid_gaze_pct_all",
        "blink_observation_duration_sec_all", "gaze_x_segment_median",
        "gaze_y_segment_median", "refined_blink_count_all",
        "refined_blink_rate_per_min_all", "uncertain_blink_event_count_all",
        "speech_rate_words_per_min",
    ]
    return numeric_quantiles(segments, columns, "segments")


def current_qc_summary(segments: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "qc_segment_duration_ok", "qc_gaze_valid_duration_ok",
        "qc_gaze_valid_pct_ok", "qc_gaze_values_present", "qc_include_gaze",
        "qc_blink_observation_duration_ok", "qc_blink_count_valid",
        "qc_include_blink", "qc_uncertain_blink_sensitivity_ok",
        "qc_include_blink_strict_sensitivity", "qc_include_joint_exploratory",
    ]
    return bool_summary(segments, columns, "segments")


def exclusion_table(segments: pd.DataFrame) -> pd.DataFrame:
    gaze_include = parse_bool_series(segments["qc_include_gaze"], "qc_include_gaze")
    blink_include = parse_bool_series(segments["qc_include_blink"], "qc_include_blink")
    excluded = segments.loc[~gaze_include | ~blink_include].copy()
    if excluded.empty:
        return excluded

    flags = [
        "qc_segment_duration_ok", "qc_gaze_valid_duration_ok",
        "qc_gaze_valid_pct_ok", "qc_gaze_values_present",
        "qc_blink_observation_duration_ok", "qc_blink_count_valid",
    ]
    for column in flags:
        if column in excluded.columns:
            excluded[column] = parse_bool_series(excluded[column], column)

    reasons = []
    for _, row in excluded.iterrows():
        current = []
        mapping = [
            ("qc_segment_duration_ok", "segment_duration"),
            ("qc_gaze_valid_duration_ok", "gaze_valid_duration"),
            ("qc_gaze_valid_pct_ok", "gaze_valid_pct"),
            ("qc_gaze_values_present", "gaze_values_missing"),
            ("qc_blink_observation_duration_ok", "blink_observation_duration"),
            ("qc_blink_count_valid", "blink_count_invalid"),
        ]
        for flag, label in mapping:
            if flag in excluded.columns and not bool(row[flag]):
                current.append(label)
        reasons.append("|".join(current))
    excluded["technical_exclusion_reasons"] = reasons

    preferred = [
        "recording_id", "segment_id", "start_sec", "end_sec", "t_start", "t_end",
        "segment_duration_sec", "gaze_valid_duration_sec_all", "valid_gaze_pct_all",
        "blink_observation_duration_sec_all", "gaze_x_segment_median",
        "gaze_y_segment_median", "refined_blink_count_all",
        "uncertain_blink_event_count_all", "qc_include_gaze", "qc_include_blink",
        "technical_exclusion_reasons", "text",
    ]
    columns = [column for column in preferred if column in excluded.columns]
    return excluded[columns].sort_values("segment_id")


def gaze_retention_grid(segments: pd.DataFrame) -> pd.DataFrame:
    durations = pd.to_numeric(segments["segment_duration_sec"], errors="coerce")
    valid_durations = pd.to_numeric(segments["gaze_valid_duration_sec_all"], errors="coerce")
    valid_pct = pd.to_numeric(segments["valid_gaze_pct_all"], errors="coerce")
    finite_gaze = (
        pd.to_numeric(segments["gaze_x_segment_median"], errors="coerce").notna()
        & pd.to_numeric(segments["gaze_y_segment_median"], errors="coerce").notna()
    )

    rows = []
    for min_segment in (1.0, 1.5, 2.0, 2.5, 3.0):
        for min_valid_duration in (0.5, 1.0, 1.5, 2.0):
            for min_pct in (50.0, 60.0, 70.0, 80.0, 90.0):
                include = (
                    (durations >= min_segment)
                    & (valid_durations >= min_valid_duration)
                    & (valid_pct >= min_pct)
                    & finite_gaze
                )
                rows.append({
                    "min_segment_duration_sec": min_segment,
                    "min_gaze_valid_duration_sec": min_valid_duration,
                    "min_valid_gaze_pct": min_pct,
                    "retained_n": int(include.sum()),
                    "excluded_n": int((~include).sum()),
                    "retained_pct": float(include.mean() * 100.0),
                })
    return pd.DataFrame(rows)


def blink_retention_grid(segments: pd.DataFrame) -> pd.DataFrame:
    durations = pd.to_numeric(segments["segment_duration_sec"], errors="coerce")
    exposure = pd.to_numeric(segments["blink_observation_duration_sec_all"], errors="coerce")
    counts = pd.to_numeric(segments["refined_blink_count_all"], errors="coerce")
    valid_count = counts.notna() & (counts >= 0)

    rows = []
    for min_segment in (1.0, 1.5, 2.0, 2.5, 3.0):
        for min_exposure in (0.5, 1.0, 1.5, 2.0):
            include = (
                (durations >= min_segment)
                & (exposure >= min_exposure)
                & valid_count
            )
            rows.append({
                "min_segment_duration_sec": min_segment,
                "min_blink_observation_duration_sec": min_exposure,
                "retained_n": int(include.sum()),
                "excluded_n": int((~include).sum()),
                "retained_pct": float(include.mean() * 100.0),
            })
    return pd.DataFrame(rows)


def valid_eye_count_summary(frames: pd.DataFrame) -> pd.DataFrame:
    if "n_valid_eyes" not in frames.columns:
        return pd.DataFrame(columns=["n_valid_eyes", "frames", "pct"])
    values = pd.to_numeric(frames["n_valid_eyes"], errors="coerce")
    output = values.value_counts(dropna=False).sort_index().rename_axis("n_valid_eyes").reset_index(name="frames")
    output["pct"] = output["frames"] / len(frames) * 100.0
    return output


def write_report(
    path: Path,
    recording_id: str,
    frames: pd.DataFrame,
    events: pd.DataFrame,
    segments: pd.DataFrame,
    frame_bool: pd.DataFrame,
    event_counts: pd.DataFrame,
    qc_summary: pd.DataFrame,
    exclusions: pd.DataFrame,
) -> None:
    def frame_pct(variable: str) -> float:
        selected = frame_bool.loc[frame_bool["variable"] == variable, "true_pct"]
        return float(selected.iloc[0]) if len(selected) else math.nan

    def qc_value(variable: str) -> tuple[int, float]:
        selected = qc_summary.loc[qc_summary["variable"] == variable]
        if selected.empty:
            return 0, math.nan
        row = selected.iloc[0]
        return int(row["true_n"]), float(row["true_pct"])

    gaze_n, gaze_pct = qc_value("qc_include_gaze")
    blink_n, blink_pct = qc_value("qc_include_blink")
    joint_n, joint_pct = qc_value("qc_include_joint_exploratory")

    event_lines = [
        f"- `{row.event_type}`: {int(row.n)} ({row.pct:.1f}%)"
        for row in event_counts.itertuples(index=False)
    ] or ["- No refined events."]

    if len(exclusions) and "technical_exclusion_reasons" in exclusions.columns:
        reason_counts = exclusions["technical_exclusion_reasons"].value_counts()
        exclusion_lines = [f"- `{reason}`: {int(count)}" for reason, count in reason_counts.items()]
    else:
        exclusion_lines = ["- No segment exclusions."]

    report = f"""# Pilot technical diagnostic report

**Version:** {VERSION}  
**Recording:** `{recording_id}`  
**Frame rows:** {len(frames)}  
**Refined event rows:** {len(events)}  
**Segment rows:** {len(segments)}

## Frame-level validity

- Face detected: {frame_pct('face_ok'):.2f}%
- Blink observation valid: {frame_pct('blink_observation_valid'):.2f}%
- Combined gaze valid: {frame_pct('gaze_valid'):.2f}%
- Left-eye gaze valid: {frame_pct('gaze_valid_left_eye'):.2f}%
- Right-eye gaze valid: {frame_pct('gaze_valid_right_eye'):.2f}%
- Head pose valid: {frame_pct('head_pose_valid'):.2f}%

## Refined blink events

{chr(10).join(event_lines)}

## Current segment QC

- Gaze dataset: {gaze_n}/{len(segments)} ({gaze_pct:.1f}%)
- Blink dataset: {blink_n}/{len(segments)} ({blink_pct:.1f}%)
- Joint exploratory dataset: {joint_n}/{len(segments)} ({joint_pct:.1f}%)

## Technical exclusion combinations

{chr(10).join(exclusion_lines)}

## Interpretation boundary

This report contains no discourse-content labels and no tests of content–gaze
or content–blink associations. Retention grids are technical sensitivity
summaries only. Thresholds remain candidates until explicitly frozen.
"""
    path.write_text(report, encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames", required=True)
    parser.add_argument("--refined-events", required=True)
    parser.add_argument("--prepared-segments", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--recording-id", default="technical_pilot")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    frames = load_frames(Path(args.frames))
    events = load_events(Path(args.refined_events))
    segments = load_segments(Path(args.prepared_segments))

    frame_bool, frame_numeric = frame_summaries(frames)
    event_counts, event_numeric = event_summaries(events)
    segment_numeric = segment_quantiles(segments)
    qc_summary = current_qc_summary(segments)
    exclusions = exclusion_table(segments)
    gaze_grid = gaze_retention_grid(segments)
    blink_grid = blink_retention_grid(segments)
    eye_counts = valid_eye_count_summary(frames)

    outputs = {
        "frame_boolean_summary_v0_1.csv": frame_bool,
        "frame_numeric_quantiles_v0_1.csv": frame_numeric,
        "valid_eye_count_summary_v0_1.csv": eye_counts,
        "blink_event_type_counts_v0_1.csv": event_counts,
        "blink_event_numeric_quantiles_v0_1.csv": event_numeric,
        "segment_numeric_quantiles_v0_1.csv": segment_numeric,
        "current_qc_summary_v0_1.csv": qc_summary,
        "segment_technical_exclusions_v0_1.csv": exclusions,
        "gaze_threshold_retention_grid_v0_1.csv": gaze_grid,
        "blink_threshold_retention_grid_v0_1.csv": blink_grid,
    }
    for filename, frame in outputs.items():
        frame.to_csv(output_dir / filename, index=False, encoding="utf-8-sig")

    write_report(
        output_dir / "pilot_technical_diagnostic_report_v0_1.md",
        args.recording_id,
        frames,
        events,
        segments,
        frame_bool,
        event_counts,
        qc_summary,
        exclusions,
    )

    metadata = pd.DataFrame([
        ("script_version", VERSION),
        ("recording_id", args.recording_id),
        ("frames_path", args.frames),
        ("refined_events_path", args.refined_events),
        ("prepared_segments_path", args.prepared_segments),
        ("frame_rows", len(frames)),
        ("refined_event_rows", len(events)),
        ("segment_rows", len(segments)),
        ("content_labels_read", False),
        ("association_tests_performed", False),
    ], columns=["key", "value"])
    metadata.to_csv(output_dir / "pilot_technical_diagnostics_metadata_v0_1.csv", index=False, encoding="utf-8-sig")

    print(f"Saved diagnostics: {output_dir}")
    print(f"Frames: {len(frames)}")
    print(f"Refined events: {len(events)}")
    print(f"Segments: {len(segments)}")
    print(f"Technical exclusions: {len(exclusions)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
