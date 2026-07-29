#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Recombine v0.5 per-eye frame metrics for the primary two-eye gaze rule, v0.1.

No video or MediaPipe rerun is required. The script reads the separate per-eye
coordinates and validity flags already stored by src/ocular/analyze_gaze_blinks_cli_v0_5.py.

Primary rule:
- both eyes must be valid;
- combined gaze_x and gaze_y are the arithmetic means of the two normalized
  per-eye coordinates (equivalent to the median for two values);
- all other frame-level columns are preserved.
"""

from __future__ import annotations

import argparse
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


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--metadata-output", required=True)
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)
    metadata_path = Path(args.metadata_output)

    if not input_path.exists():
        raise FileNotFoundError(f"Input not found: {input_path}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)

    frame = pd.read_csv(input_path)
    required = {
        "gaze_x_left_eye",
        "gaze_x_right_eye",
        "gaze_y_left_eye",
        "gaze_y_right_eye",
        "gaze_valid_left_eye",
        "gaze_valid_right_eye",
    }
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Input missing per-eye columns: {sorted(missing)}")

    left_valid = parse_bool_series(
        frame["gaze_valid_left_eye"],
        "gaze_valid_left_eye",
    )
    right_valid = parse_bool_series(
        frame["gaze_valid_right_eye"],
        "gaze_valid_right_eye",
    )

    for column in (
        "gaze_x_left_eye",
        "gaze_x_right_eye",
        "gaze_y_left_eye",
        "gaze_y_right_eye",
    ):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")

    both_valid = (
        left_valid
        & right_valid
        & frame["gaze_x_left_eye"].notna()
        & frame["gaze_x_right_eye"].notna()
        & frame["gaze_y_left_eye"].notna()
        & frame["gaze_y_right_eye"].notna()
    )

    frame["gaze_valid"] = both_valid
    frame["n_valid_eyes"] = np.where(both_valid, 2, 0)

    frame["gaze_x"] = np.where(
        both_valid,
        (
            frame["gaze_x_left_eye"]
            + frame["gaze_x_right_eye"]
        ) / 2.0,
        np.nan,
    )
    frame["gaze_y"] = np.where(
        both_valid,
        (
            frame["gaze_y_left_eye"]
            + frame["gaze_y_right_eye"]
        ) / 2.0,
        np.nan,
    )

    # Backward-compatible aliases used by some older scripts.
    frame["gaze_nx"] = frame["gaze_x"]
    frame["gaze_ny"] = frame["gaze_y"]

    frame.to_csv(output_path, index=False, encoding="utf-8-sig")

    rows = [
        ("script_version", VERSION),
        ("input_path", str(input_path)),
        ("output_path", str(output_path)),
        ("frame_rows", len(frame)),
        ("primary_required_valid_eyes", 2),
        ("primary_eye_combination", "arithmetic mean of two valid eyes"),
        ("gaze_valid_frames", int(both_valid.sum())),
        (
            "gaze_valid_pct",
            float(both_valid.mean() * 100.0) if len(frame) else np.nan,
        ),
        (
            "source_note",
            "per-eye metrics from analyze_gaze_blinks_cli_v0_5; no MediaPipe rerun",
        ),
    ]
    pd.DataFrame(rows, columns=["key", "value"]).to_csv(
        metadata_path,
        index=False,
        encoding="utf-8-sig",
    )

    print(f"Saved two-eye frame metrics: {output_path}")
    print(f"Saved metadata: {metadata_path}")
    print(f"Frames: {len(frame)}")
    print(f"Two-eye gaze valid: {int(both_valid.sum())}")
    print(f"Two-eye gaze valid pct: {both_valid.mean() * 100.0:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
