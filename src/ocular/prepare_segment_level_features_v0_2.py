#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Prepare outcome-specific segment-level features and QC flags, v0.2.

Primary changes from v0.1
-------------------------
- separate gaze and blink QC datasets;
- blink exposure uses valid blink-observation duration, not nominal duration;
- gaze coverage uses time-based valid duration;
- speech rate uses speech duration excluding annotated internal pauses;
- within-recording centering replaces global centering;
- preserves both frame-reference and segment-reference gaze centering variants;
- uncertain blink events do not automatically exclude primary blink data;
- raw frame-count thresholds are not required for primary QC.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


VERSION = "v0.2"


def safe_rate_per_min(
    count: pd.Series,
    duration_sec: pd.Series,
) -> pd.Series:
    counts = pd.to_numeric(count, errors="coerce")
    durations = pd.to_numeric(duration_sec, errors="coerce")
    output = pd.Series(np.nan, index=counts.index, dtype=float)
    valid = durations > 0
    output.loc[valid] = (
        counts.loc[valid] / durations.loc[valid] * 60.0
    )
    return output


def safe_log_duration(duration_sec: pd.Series) -> pd.Series:
    durations = pd.to_numeric(duration_sec, errors="coerce")
    output = pd.Series(np.nan, index=durations.index, dtype=float)
    valid = durations > 0
    output.loc[valid] = np.log(durations.loc[valid])
    return output


def ensure_recording_id(
    frame: pd.DataFrame,
    input_path: Path,
    recording_id: str | None,
) -> pd.DataFrame:
    output = frame.copy()
    if "recording_id" in output.columns:
        output["recording_id"] = output["recording_id"].astype(str)
        return output

    resolved = recording_id or input_path.stem
    output["recording_id"] = str(resolved)
    return output


def add_duration_columns(frame: pd.DataFrame) -> pd.DataFrame:
    output = frame.copy()

    if "segment_duration_sec" not in output.columns:
        if {"start_sec", "end_sec"}.issubset(output.columns):
            output["segment_duration_sec"] = (
                pd.to_numeric(output["end_sec"], errors="coerce")
                - pd.to_numeric(output["start_sec"], errors="coerce")
            )
        elif {"t_start", "t_end"}.issubset(output.columns):
            output["segment_duration_sec"] = (
                pd.to_numeric(output["t_end"], errors="coerce")
                - pd.to_numeric(output["t_start"], errors="coerce")
            )
        else:
            raise ValueError(
                "Need segment_duration_sec or start/end timestamp columns."
            )

    output["segment_duration_sec"] = pd.to_numeric(
        output["segment_duration_sec"], errors="coerce"
    )
    if (output["segment_duration_sec"] <= 0).any():
        raise ValueError("Every segment must have positive duration.")

    if "internal_pause_total_sec" not in output.columns:
        output["internal_pause_total_sec"] = 0.0
    output["internal_pause_total_sec"] = pd.to_numeric(
        output["internal_pause_total_sec"], errors="coerce"
    ).fillna(0.0)

    if "speech_duration_sec" not in output.columns:
        output["speech_duration_sec"] = (
            output["segment_duration_sec"]
            - output["internal_pause_total_sec"]
        )
    output["speech_duration_sec"] = pd.to_numeric(
        output["speech_duration_sec"], errors="coerce"
    ).clip(lower=0.0)

    output["segment_duration_min"] = (
        output["segment_duration_sec"] / 60.0
    )
    output["log_segment_duration_sec"] = safe_log_duration(
        output["segment_duration_sec"]
    )
    return output


def ensure_numeric_column(
    frame: pd.DataFrame,
    column: str,
    default: float = np.nan,
) -> None:
    if column not in frame.columns:
        frame[column] = default
    frame[column] = pd.to_numeric(frame[column], errors="coerce")


def add_speech_features(frame: pd.DataFrame) -> pd.DataFrame:
    output = frame.copy()
    ensure_numeric_column(output, "n_words")

    output["speech_rate_words_per_min"] = safe_rate_per_min(
        output["n_words"],
        output["speech_duration_sec"],
    )
    output["segment_words_per_min"] = safe_rate_per_min(
        output["n_words"],
        output["segment_duration_sec"],
    )
    return output


def add_blink_features(frame: pd.DataFrame) -> pd.DataFrame:
    output = frame.copy()

    scopes = ("all", "speech", "internal_pause")
    for scope in scopes:
        count_column = f"refined_blink_count_{scope}"
        uncertain_column = f"uncertain_blink_event_count_{scope}"
        exposure_column = f"blink_observation_duration_sec_{scope}"

        ensure_numeric_column(output, count_column, 0.0)
        ensure_numeric_column(output, uncertain_column, 0.0)
        ensure_numeric_column(output, exposure_column, 0.0)

        output[f"refined_blink_rate_per_min_{scope}"] = (
            safe_rate_per_min(
                output[count_column],
                output[exposure_column],
            )
        )
        output[f"uncertain_blink_event_rate_per_min_{scope}"] = (
            safe_rate_per_min(
                output[uncertain_column],
                output[exposure_column],
            )
        )
        output[
            f"log_blink_observation_duration_sec_{scope}"
        ] = safe_log_duration(output[exposure_column])

    if "n_words" in output.columns:
        words = pd.to_numeric(output["n_words"], errors="coerce")
        blinks = pd.to_numeric(
            output["refined_blink_count_all"], errors="coerce"
        )
        output["refined_blink_count_per_100_words"] = np.where(
            words > 0,
            blinks / words * 100.0,
            np.nan,
        )
    return output


def add_gaze_aliases(frame: pd.DataFrame) -> pd.DataFrame:
    output = frame.copy()

    # The alignment v0.4 naming convention.
    ensure_numeric_column(output, "gaze_x_all_median")
    ensure_numeric_column(output, "gaze_y_all_median")
    ensure_numeric_column(output, "gaze_valid_duration_sec_all", 0.0)
    ensure_numeric_column(output, "valid_gaze_pct_all", 0.0)

    # Explicit uncentered primary candidates.
    output["gaze_x_segment_median"] = output["gaze_x_all_median"]
    output["gaze_y_segment_median"] = output["gaze_y_all_median"]

    # Frame-reference centering is produced by alignment v0.4 when available.
    ensure_numeric_column(
        output,
        "gaze_x_centered_frame_reference_all",
    )
    ensure_numeric_column(
        output,
        "gaze_y_centered_frame_reference_all",
    )
    return output


def group_center_mean(
    frame: pd.DataFrame,
    column: str,
) -> pd.Series:
    numeric = pd.to_numeric(frame[column], errors="coerce")
    reference = numeric.groupby(frame["recording_id"]).transform("mean")
    return numeric - reference


def group_center_median(
    frame: pd.DataFrame,
    column: str,
) -> pd.Series:
    numeric = pd.to_numeric(frame[column], errors="coerce")
    reference = numeric.groupby(frame["recording_id"]).transform("median")
    return numeric - reference


def add_within_recording_features(
    frame: pd.DataFrame,
) -> pd.DataFrame:
    output = frame.copy()

    # Segment-reference alternatives for the pilot comparison.
    for column in (
        "gaze_x_segment_median",
        "gaze_y_segment_median",
    ):
        output[
            f"{column}_centered_recording_segment_median"
        ] = group_center_median(output, column)

    # Within-recording covariates.
    for column in (
        "segment_duration_sec",
        "log_segment_duration_sec",
        "n_words",
        "speech_rate_words_per_min",
        "segment_words_per_min",
        "valid_gaze_pct_all",
        "gaze_valid_duration_sec_all",
        "blink_observation_duration_sec_all",
    ):
        if column in output.columns:
            output[
                f"{column}_centered_recording_mean"
            ] = group_center_mean(output, column)

    return output


def add_qc_flags(
    frame: pd.DataFrame,
    *,
    min_segment_duration_sec: float,
    min_gaze_valid_duration_sec: float,
    min_valid_gaze_pct: float,
    min_blink_observation_duration_sec: float,
    max_uncertain_event_count_sensitivity: int,
) -> pd.DataFrame:
    output = frame.copy()

    ensure_numeric_column(output, "segment_duration_sec")
    ensure_numeric_column(output, "gaze_valid_duration_sec_all", 0.0)
    ensure_numeric_column(output, "valid_gaze_pct_all", 0.0)
    ensure_numeric_column(
        output,
        "blink_observation_duration_sec_all",
        0.0,
    )
    ensure_numeric_column(
        output,
        "uncertain_blink_event_count_all",
        0.0,
    )

    output["qc_segment_duration_ok"] = (
        output["segment_duration_sec"] >= min_segment_duration_sec
    )

    output["qc_gaze_valid_duration_ok"] = (
        output["gaze_valid_duration_sec_all"]
        >= min_gaze_valid_duration_sec
    )
    output["qc_gaze_valid_pct_ok"] = (
        output["valid_gaze_pct_all"] >= min_valid_gaze_pct
    )
    output["qc_gaze_values_present"] = (
        output["gaze_x_segment_median"].notna()
        & output["gaze_y_segment_median"].notna()
    )
    output["qc_include_gaze"] = (
        output["qc_segment_duration_ok"]
        & output["qc_gaze_valid_duration_ok"]
        & output["qc_gaze_valid_pct_ok"]
        & output["qc_gaze_values_present"]
    )

    output["qc_blink_observation_duration_ok"] = (
        output["blink_observation_duration_sec_all"]
        >= min_blink_observation_duration_sec
    )
    output["qc_blink_count_valid"] = (
        output["refined_blink_count_all"].notna()
        & (output["refined_blink_count_all"] >= 0)
    )
    output["qc_include_blink"] = (
        output["qc_segment_duration_ok"]
        & output["qc_blink_observation_duration_ok"]
        & output["qc_blink_count_valid"]
    )

    output["qc_uncertain_blink_sensitivity_ok"] = (
        output["uncertain_blink_event_count_all"]
        <= max_uncertain_event_count_sensitivity
    )
    output["qc_include_blink_strict_sensitivity"] = (
        output["qc_include_blink"]
        & output["qc_uncertain_blink_sensitivity_ok"]
    )

    output["qc_include_joint_exploratory"] = (
        output["qc_include_gaze"]
        & output["qc_include_blink"]
    )
    return output


def write_metadata(
    path: Path,
    input_path: Path,
    output_path: Path,
    frame: pd.DataFrame,
    args: argparse.Namespace,
) -> None:
    rows: list[tuple[str, Any]] = [
        ("script_version", VERSION),
        ("input_path", str(input_path)),
        ("output_path", str(output_path)),
        ("rows", len(frame)),
        ("recordings", frame["recording_id"].nunique()),
        (
            "min_segment_duration_sec",
            args.min_segment_duration_sec,
        ),
        (
            "min_gaze_valid_duration_sec",
            args.min_gaze_valid_duration_sec,
        ),
        ("min_valid_gaze_pct", args.min_valid_gaze_pct),
        (
            "min_blink_observation_duration_sec",
            args.min_blink_observation_duration_sec,
        ),
        (
            "max_uncertain_event_count_sensitivity",
            args.max_uncertain_event_count_sensitivity,
        ),
        (
            "qc_include_gaze_n",
            int(frame["qc_include_gaze"].sum()),
        ),
        (
            "qc_include_gaze_pct",
            float(frame["qc_include_gaze"].mean() * 100.0),
        ),
        (
            "qc_include_blink_n",
            int(frame["qc_include_blink"].sum()),
        ),
        (
            "qc_include_blink_pct",
            float(frame["qc_include_blink"].mean() * 100.0),
        ),
        (
            "qc_include_joint_exploratory_n",
            int(frame["qc_include_joint_exploratory"].sum()),
        ),
        (
            "gaze_qc_rule",
            "segment duration + gaze valid duration + time-based gaze coverage + finite median x/y",
        ),
        (
            "blink_qc_rule",
            "segment duration + blink observation duration + nonnegative primary blink count",
        ),
        (
            "primary_blink_exposure",
            "blink_observation_duration_sec_all",
        ),
        (
            "primary_speech_rate",
            "n_words / speech_duration_sec * 60",
        ),
        (
            "gaze_centering_candidates",
            "frame-level recording median reference and segment-median recording reference; final choice frozen after pilot",
        ),
        (
            "threshold_status",
            "pilot candidate values; not frozen until technical pilot review",
        ),
    ]
    pd.DataFrame(rows, columns=["key", "value"]).to_csv(
        path,
        index=False,
        encoding="utf-8-sig",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--metadata-output", required=True)
    parser.add_argument(
        "--recording-id",
        default=None,
        help="Used only if the input lacks recording_id.",
    )

    # Candidate pilot thresholds, intentionally CLI-visible.
    parser.add_argument(
        "--min-segment-duration-sec",
        type=float,
        default=2.0,
    )
    parser.add_argument(
        "--min-gaze-valid-duration-sec",
        type=float,
        default=1.0,
    )
    parser.add_argument(
        "--min-valid-gaze-pct",
        type=float,
        default=70.0,
    )
    parser.add_argument(
        "--min-blink-observation-duration-sec",
        type=float,
        default=1.0,
    )
    parser.add_argument(
        "--max-uncertain-event-count-sensitivity",
        type=int,
        default=1,
    )
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    for name in (
        "min_segment_duration_sec",
        "min_gaze_valid_duration_sec",
        "min_blink_observation_duration_sec",
    ):
        if getattr(args, name) < 0:
            raise ValueError(f"{name} must be non-negative.")
    if not 0 <= args.min_valid_gaze_pct <= 100:
        raise ValueError("min_valid_gaze_pct must be in [0, 100].")
    if args.max_uncertain_event_count_sensitivity < 0:
        raise ValueError(
            "max_uncertain_event_count_sensitivity must be non-negative."
        )


def main() -> int:
    args = parse_args()
    validate_args(args)

    input_path = Path(args.input)
    output_path = Path(args.output)
    metadata_path = Path(args.metadata_output)
    if not input_path.exists():
        raise FileNotFoundError(f"Input not found: {input_path}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)

    frame = pd.read_csv(input_path)
    frame = ensure_recording_id(
        frame,
        input_path,
        args.recording_id,
    )
    frame = add_duration_columns(frame)
    frame = add_speech_features(frame)
    frame = add_blink_features(frame)
    frame = add_gaze_aliases(frame)
    frame = add_within_recording_features(frame)
    frame = add_qc_flags(
        frame,
        min_segment_duration_sec=args.min_segment_duration_sec,
        min_gaze_valid_duration_sec=args.min_gaze_valid_duration_sec,
        min_valid_gaze_pct=args.min_valid_gaze_pct,
        min_blink_observation_duration_sec=(
            args.min_blink_observation_duration_sec
        ),
        max_uncertain_event_count_sensitivity=(
            args.max_uncertain_event_count_sensitivity
        ),
    )

    frame.to_csv(output_path, index=False, encoding="utf-8-sig")
    write_metadata(
        metadata_path,
        input_path,
        output_path,
        frame,
        args,
    )

    print(f"Saved prepared features: {output_path}")
    print(f"Saved metadata: {metadata_path}")
    print(f"Rows: {len(frame)}")
    print(f"qc_include_gaze: {int(frame['qc_include_gaze'].sum())}")
    print(f"qc_include_blink: {int(frame['qc_include_blink'].sum())}")
    print(
        "qc_include_joint_exploratory:",
        int(frame["qc_include_joint_exploratory"].sum()),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
