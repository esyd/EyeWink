#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Full-frame gaze/blink extraction for the EyeWink Zenodo study, v0.5.

Primary changes from v0.4
-------------------------
- stores left- and right-eye EAR, iris coordinates, eye width/aperture, and
  per-eye validity separately;
- combines eyes only after per-eye QC;
- excludes low-aperture / low-EAR closure frames from gaze validity;
- stores the number of valid eyes for each frame;
- requests MediaPipe facial transformation matrices and derives approximate
  yaw, pitch, and roll for QC/sensitivity analyses;
- writes explicit blink-observation validity;
- keeps all pilot-dependent thresholds as CLI parameters and metadata;
- processes all source frames by default.

The normalized eye coordinates are image-coordinate measures, not calibrated
absolute three-dimensional gaze.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import re
import sys
import time
from pathlib import Path
from typing import Any, Optional

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd


SCRIPT_VERSION = "v0.5"

L_EAR = [33, 133, 159, 145]
R_EAR = [362, 263, 386, 374]
L_IRIS = list(range(468, 473))
R_IRIS = list(range(473, 478))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Extract full-frame per-eye gaze geometry, EAR, head pose, and "
            "parent blink candidates."
        )
    )
    parser.add_argument("--video", required=True)
    parser.add_argument("--model", default="face_landmarker.task")
    parser.add_argument("--frame-output", default="frame_metrics_v0_5.csv")
    parser.add_argument("--blink-output", default="blink_parent_candidates_v0_5.csv")
    parser.add_argument("--metadata-output", required=True)

    # Retained for backward-compatible diagnostic alignment only.
    parser.add_argument("--transcript", default=None)
    parser.add_argument("--aligned-output", default=None)

    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--sample-fps", type=float, default=None)
    parser.add_argument("--start-sec", type=float, default=None)
    parser.add_argument("--end-sec", type=float, default=None)
    parser.add_argument("--progress-every", type=int, default=500)

    # Parent blink candidate extraction.
    parser.add_argument("--parent-ear-threshold", type=float, default=0.20)
    parser.add_argument("--min-parent-blink-frames", type=int, default=2)

    # Per-eye gaze QC. These remain pilot-selectable.
    parser.add_argument("--min-ear-for-gaze", type=float, default=0.15)
    parser.add_argument("--min-eye-width-px", type=float, default=2.0)
    parser.add_argument("--min-eye-aperture-px", type=float, default=1.0)
    parser.add_argument("--gaze-x-min", type=float, default=0.0)
    parser.add_argument("--gaze-x-max", type=float, default=1.0)
    parser.add_argument("--gaze-y-min", type=float, default=0.0)
    parser.add_argument("--gaze-y-max", type=float, default=1.0)
    parser.add_argument(
        "--min-valid-eyes",
        type=int,
        choices=(1, 2),
        default=1,
        help="Minimum number of per-eye valid estimates for combined gaze.",
    )
    return parser.parse_args()


def ensure_parent(path: str | Path | None) -> None:
    if path is None:
        return
    parent = Path(path).parent
    if str(parent) not in ("", "."):
        parent.mkdir(parents=True, exist_ok=True)


def dist(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def mean_point(
    pts: list[tuple[float, float]],
    indices: list[int],
) -> tuple[float, float]:
    return (
        float(np.mean([pts[index][0] for index in indices])),
        float(np.mean([pts[index][1] for index in indices])),
    )


def safe_float(value: Any) -> float:
    try:
        output = float(value)
    except (TypeError, ValueError):
        return math.nan
    return output if math.isfinite(output) else math.nan


def per_eye_metrics(
    pts: list[tuple[float, float]],
    iris_indices: list[int],
    eye_indices: list[int],
    *,
    min_ear_for_gaze: float,
    min_eye_width_px: float,
    min_eye_aperture_px: float,
    gaze_x_min: float,
    gaze_x_max: float,
    gaze_y_min: float,
    gaze_y_max: float,
) -> dict[str, Any]:
    corner_1 = pts[eye_indices[0]]
    corner_2 = pts[eye_indices[1]]
    upper = pts[eye_indices[2]]
    lower = pts[eye_indices[3]]
    iris = mean_point(pts, iris_indices)

    eye_width_px = dist(corner_1, corner_2)
    eye_aperture_px = dist(upper, lower)
    ear = eye_aperture_px / (eye_width_px + 1e-9)

    horizontal_denominator_px = abs(corner_2[0] - corner_1[0])
    vertical_denominator_px = abs(lower[1] - upper[1])

    gaze_x = (
        (iris[0] - min(corner_1[0], corner_2[0]))
        / (horizontal_denominator_px + 1e-9)
    )
    gaze_y = (
        (iris[1] - min(upper[1], lower[1]))
        / (vertical_denominator_px + 1e-9)
    )

    geometry_valid = (
        math.isfinite(eye_width_px)
        and math.isfinite(eye_aperture_px)
        and eye_width_px >= min_eye_width_px
        and eye_aperture_px >= min_eye_aperture_px
        and horizontal_denominator_px >= min_eye_width_px
        and vertical_denominator_px >= min_eye_aperture_px
    )
    closure_valid = math.isfinite(ear) and ear >= min_ear_for_gaze
    coordinate_valid = (
        math.isfinite(gaze_x)
        and math.isfinite(gaze_y)
        and gaze_x_min <= gaze_x <= gaze_x_max
        and gaze_y_min <= gaze_y <= gaze_y_max
    )
    gaze_valid = geometry_valid and closure_valid and coordinate_valid

    return {
        "ear": ear,
        "iris_x_px": iris[0],
        "iris_y_px": iris[1],
        "eye_width_px": eye_width_px,
        "eye_aperture_px": eye_aperture_px,
        "horizontal_denominator_px": horizontal_denominator_px,
        "vertical_denominator_px": vertical_denominator_px,
        "gaze_x": gaze_x,
        "gaze_y": gaze_y,
        "geometry_valid": geometry_valid,
        "closure_valid_for_gaze": closure_valid,
        "coordinate_valid": coordinate_valid,
        "gaze_valid": gaze_valid,
    }


def combine_valid_eye_values(
    left: dict[str, Any],
    right: dict[str, Any],
    key: str,
    min_valid_eyes: int,
) -> tuple[float, int]:
    values: list[float] = []
    if bool(left["gaze_valid"]):
        values.append(float(left[key]))
    if bool(right["gaze_valid"]):
        values.append(float(right[key]))

    if len(values) < min_valid_eyes:
        return math.nan, len(values)
    return float(np.median(values)), len(values)


def rotation_matrix_to_euler_degrees(
    matrix: Any,
) -> tuple[float, float, float, bool]:
    """
    Convert the 3x3 rotation block of a MediaPipe facial transformation matrix
    to approximate camera-coordinate yaw, pitch, and roll.

    Axis signs remain camera-coordinate conventions and are intended for QC and
    sensitivity analysis, not anatomical calibration.
    """
    try:
        array = np.asarray(matrix, dtype=float)
        if array.shape[0] < 3 or array.shape[1] < 3:
            return math.nan, math.nan, math.nan, False
        rotation = array[:3, :3]

        # Remove numerical scale/shear before Euler decomposition.
        u, _, vt = np.linalg.svd(rotation)
        rotation = u @ vt
        if np.linalg.det(rotation) < 0:
            u[:, -1] *= -1
            rotation = u @ vt

        sy = math.sqrt(rotation[0, 0] ** 2 + rotation[1, 0] ** 2)
        singular = sy < 1e-7

        if not singular:
            pitch_x = math.atan2(rotation[2, 1], rotation[2, 2])
            yaw_y = math.atan2(-rotation[2, 0], sy)
            roll_z = math.atan2(rotation[1, 0], rotation[0, 0])
        else:
            pitch_x = math.atan2(-rotation[1, 2], rotation[1, 1])
            yaw_y = math.atan2(-rotation[2, 0], sy)
            roll_z = 0.0

        pitch = math.degrees(pitch_x)
        yaw = math.degrees(yaw_y)
        roll = math.degrees(roll_z)
        valid = all(math.isfinite(value) for value in (yaw, pitch, roll))
        return yaw, pitch, roll, valid
    except Exception:
        return math.nan, math.nan, math.nan, False


def landmarker_create(model_path: str):
    BaseOptions = mp.tasks.BaseOptions
    FaceLandmarker = mp.tasks.vision.FaceLandmarker
    FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
    RunningMode = mp.tasks.vision.RunningMode

    options = FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model_path),
        running_mode=RunningMode.VIDEO,
        num_faces=1,
        output_facial_transformation_matrixes=True,
    )
    return FaceLandmarker.create_from_options(options)


def empty_frame_row(t_sec: float) -> dict[str, Any]:
    row: dict[str, Any] = {
        "t_sec": t_sec,
        "face_ok": False,
        "ear_left": math.nan,
        "ear_right": math.nan,
        "ear": math.nan,
        "ear_valid": False,
        "blink_observation_valid": False,
        "gaze_x_left_eye": math.nan,
        "gaze_y_left_eye": math.nan,
        "gaze_x_right_eye": math.nan,
        "gaze_y_right_eye": math.nan,
        "gaze_x": math.nan,
        "gaze_y": math.nan,
        # Backward-compatible aliases.
        "gaze_nx": math.nan,
        "gaze_ny": math.nan,
        "gaze_valid_left_eye": False,
        "gaze_valid_right_eye": False,
        "gaze_valid": False,
        "n_valid_eyes": 0,
        "head_yaw_deg": math.nan,
        "head_pitch_deg": math.nan,
        "head_roll_deg": math.nan,
        "head_pose_valid": False,
        "tracking_status": "no_face",
    }
    for side in ("left", "right"):
        for name in (
            "iris_x_px",
            "iris_y_px",
            "eye_width_px",
            "eye_aperture_px",
            "horizontal_denominator_px",
            "vertical_denominator_px",
        ):
            row[f"{name}_{side}_eye"] = math.nan
        row[f"geometry_valid_{side}_eye"] = False
        row[f"closure_valid_for_gaze_{side}_eye"] = False
        row[f"coordinate_valid_{side}_eye"] = False
    return row


def frame_row_from_result(
    result: Any,
    t_sec: float,
    width: int,
    height: int,
    args: argparse.Namespace,
) -> dict[str, Any]:
    if not result.face_landmarks:
        return empty_frame_row(t_sec)

    landmarks = result.face_landmarks[0]
    pts = [(landmark.x * width, landmark.y * height) for landmark in landmarks]

    left = per_eye_metrics(
        pts,
        L_IRIS,
        L_EAR,
        min_ear_for_gaze=args.min_ear_for_gaze,
        min_eye_width_px=args.min_eye_width_px,
        min_eye_aperture_px=args.min_eye_aperture_px,
        gaze_x_min=args.gaze_x_min,
        gaze_x_max=args.gaze_x_max,
        gaze_y_min=args.gaze_y_min,
        gaze_y_max=args.gaze_y_max,
    )
    right = per_eye_metrics(
        pts,
        R_IRIS,
        R_EAR,
        min_ear_for_gaze=args.min_ear_for_gaze,
        min_eye_width_px=args.min_eye_width_px,
        min_eye_aperture_px=args.min_eye_aperture_px,
        gaze_x_min=args.gaze_x_min,
        gaze_x_max=args.gaze_x_max,
        gaze_y_min=args.gaze_y_min,
        gaze_y_max=args.gaze_y_max,
    )

    gaze_x, n_valid_x = combine_valid_eye_values(
        left, right, "gaze_x", args.min_valid_eyes
    )
    gaze_y, n_valid_y = combine_valid_eye_values(
        left, right, "gaze_y", args.min_valid_eyes
    )
    n_valid_eyes = min(n_valid_x, n_valid_y)
    gaze_valid = (
        n_valid_eyes >= args.min_valid_eyes
        and math.isfinite(gaze_x)
        and math.isfinite(gaze_y)
    )

    ear_values = [
        float(value)
        for value in (left["ear"], right["ear"])
        if math.isfinite(float(value))
    ]
    ear = float(np.mean(ear_values)) if ear_values else math.nan
    ear_valid = len(ear_values) == 2 and math.isfinite(ear)

    yaw = pitch = roll = math.nan
    head_pose_valid = False
    matrices = getattr(result, "facial_transformation_matrixes", None)
    if matrices:
        yaw, pitch, roll, head_pose_valid = (
            rotation_matrix_to_euler_degrees(matrices[0])
        )

    row = {
        "t_sec": t_sec,
        "face_ok": True,
        "ear_left": left["ear"],
        "ear_right": right["ear"],
        "ear": ear,
        "ear_valid": ear_valid,
        "blink_observation_valid": ear_valid,
        "gaze_x_left_eye": left["gaze_x"],
        "gaze_y_left_eye": left["gaze_y"],
        "gaze_x_right_eye": right["gaze_x"],
        "gaze_y_right_eye": right["gaze_y"],
        "gaze_x": gaze_x,
        "gaze_y": gaze_y,
        "gaze_nx": gaze_x,
        "gaze_ny": gaze_y,
        "gaze_valid_left_eye": bool(left["gaze_valid"]),
        "gaze_valid_right_eye": bool(right["gaze_valid"]),
        "gaze_valid": gaze_valid,
        "n_valid_eyes": n_valid_eyes,
        "head_yaw_deg": yaw,
        "head_pitch_deg": pitch,
        "head_roll_deg": roll,
        "head_pose_valid": head_pose_valid,
        "tracking_status": "ok",
    }

    for side, metrics in (("left", left), ("right", right)):
        for name in (
            "iris_x_px",
            "iris_y_px",
            "eye_width_px",
            "eye_aperture_px",
            "horizontal_denominator_px",
            "vertical_denominator_px",
        ):
            row[f"{name}_{side}_eye"] = metrics[name]
        row[f"geometry_valid_{side}_eye"] = bool(metrics["geometry_valid"])
        row[f"closure_valid_for_gaze_{side}_eye"] = bool(
            metrics["closure_valid_for_gaze"]
        )
        row[f"coordinate_valid_{side}_eye"] = bool(
            metrics["coordinate_valid"]
        )
    return row


def detect_parent_blinks(
    frames: pd.DataFrame,
    ear_threshold: float,
    min_frames: int,
) -> pd.DataFrame:
    columns = [
        "parent_candidate_id",
        "blink_start_sec",
        "blink_end_sec",
        "duration_sec",
        "observed_low_ear_frames",
        "parent_ear_threshold",
    ]
    events: list[dict[str, Any]] = []
    in_candidate = False
    start_sec: float | None = None
    count = 0
    last_valid_t: float | None = None

    for row in frames.itertuples(index=False):
        t_sec = float(row.t_sec)
        observation_valid = bool(row.blink_observation_valid)
        ear = safe_float(row.ear)

        if not observation_valid or not math.isfinite(ear):
            if (
                in_candidate
                and count >= min_frames
                and start_sec is not None
                and last_valid_t is not None
            ):
                events.append(
                    {
                        "blink_start_sec": start_sec,
                        "blink_end_sec": last_valid_t,
                        "duration_sec": max(0.0, last_valid_t - start_sec),
                        "observed_low_ear_frames": count,
                        "parent_ear_threshold": ear_threshold,
                    }
                )
            in_candidate = False
            start_sec = None
            count = 0
            last_valid_t = None
            continue

        last_valid_t = t_sec
        if ear < ear_threshold:
            if not in_candidate:
                in_candidate = True
                start_sec = t_sec
                count = 1
            else:
                count += 1
        else:
            if in_candidate and count >= min_frames and start_sec is not None:
                events.append(
                    {
                        "blink_start_sec": start_sec,
                        "blink_end_sec": t_sec,
                        "duration_sec": max(0.0, t_sec - start_sec),
                        "observed_low_ear_frames": count,
                        "parent_ear_threshold": ear_threshold,
                    }
                )
            in_candidate = False
            start_sec = None
            count = 0

    if (
        in_candidate
        and count >= min_frames
        and start_sec is not None
        and last_valid_t is not None
    ):
        events.append(
            {
                "blink_start_sec": start_sec,
                "blink_end_sec": last_valid_t,
                "duration_sec": max(0.0, last_valid_t - start_sec),
                "observed_low_ear_frames": count,
                "parent_ear_threshold": ear_threshold,
            }
        )

    output = pd.DataFrame(events)
    if output.empty:
        return pd.DataFrame(columns=columns)

    output.insert(0, "parent_candidate_id", range(1, len(output) + 1))
    return output[columns]


def parse_timecode(value: str) -> float | None:
    match = re.match(
        r"^(\d+):([0-5]\d)(?::([0-5]\d))?$",
        value.strip(),
    )
    if not match:
        return None
    first, second, third = (
        int(match.group(1)),
        int(match.group(2)),
        match.group(3),
    )
    if third is None:
        return float(first * 60 + second)
    return float(first * 3600 + second * 60 + int(third))


def load_legacy_transcript(path: str) -> pd.DataFrame:
    segments: list[tuple[float, str]] = []
    current_time: float | None = None
    current_lines: list[str] = []

    with open(path, "r", encoding="utf-8", errors="ignore") as stream:
        for raw in stream:
            line = raw.rstrip("\n")
            time_value = parse_timecode(line)
            if time_value is not None:
                if current_time is not None:
                    segments.append(
                        (
                            current_time,
                            " ".join(
                                item.strip()
                                for item in current_lines
                                if item.strip()
                            ),
                        )
                    )
                current_time = time_value
                current_lines = []
            elif line.strip() and line.strip().lower() not in {
                "[music]",
                "пошук у відео",
            }:
                current_lines.append(line)

    if current_time is not None:
        segments.append(
            (
                current_time,
                " ".join(
                    item.strip() for item in current_lines if item.strip()
                ),
            )
        )

    rows: list[dict[str, Any]] = []
    for index, (start, text) in enumerate(segments):
        end = segments[index + 1][0] if index + 1 < len(segments) else math.nan
        rows.append({"t_start": start, "t_end": end, "text": text})
    return pd.DataFrame(rows)


def diagnostic_legacy_alignment(
    frames: pd.DataFrame,
    transcript_path: str,
    parent_blinks: pd.DataFrame,
) -> pd.DataFrame:
    segments = load_legacy_transcript(transcript_path)
    if segments.empty:
        raise ValueError(f"No transcript segments parsed from {transcript_path}")

    if segments["t_end"].isna().any():
        max_time = float(frames["t_sec"].max()) if len(frames) else 0.0
        segments.loc[segments["t_end"].isna(), "t_end"] = max_time + 1e-6

    rows: list[dict[str, Any]] = []
    for segment in segments.itertuples(index=False):
        subset = frames[
            (frames["t_sec"] >= segment.t_start)
            & (frames["t_sec"] < segment.t_end)
        ]
        valid = subset[subset["gaze_valid"].astype(bool)]
        blink_count = int(
            (
                (parent_blinks["blink_start_sec"] >= segment.t_start)
                & (parent_blinks["blink_start_sec"] < segment.t_end)
            ).sum()
        ) if len(parent_blinks) else 0

        rows.append(
            {
                "t_start": segment.t_start,
                "t_end": segment.t_end,
                "text": segment.text,
                "frames_all": len(subset),
                "valid_gaze_frames": len(valid),
                "gaze_x_median": valid["gaze_x"].median(),
                "gaze_y_median": valid["gaze_y"].median(),
                "parent_blink_candidate_count": blink_count,
                "diagnostic_only": True,
            }
        )
    return pd.DataFrame(rows)


def analyze_video(
    args: argparse.Namespace,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    if not os.path.exists(args.model):
        raise FileNotFoundError(f"Missing model: {args.model}")
    if not os.path.exists(args.video):
        raise FileNotFoundError(f"Missing video: {args.video}")

    capture = cv2.VideoCapture(args.video)
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {args.video}")

    fps = float(capture.get(cv2.CAP_PROP_FPS) or 25.0)
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration_sec = (
        frame_count / fps if fps > 0 and frame_count > 0 else math.nan
    )

    if args.sample_fps is not None and args.sample_fps > 0:
        frame_step = max(1, int(round(fps / args.sample_fps)))
    else:
        frame_step = 1

    processing_mode = "full_frame" if frame_step == 1 else "downsampled"
    effective_fps = fps / frame_step
    if frame_step > 1:
        print(
            "WARNING: downsampling is enabled. Primary blink extraction "
            "should use full-frame processing."
        )

    start_frame = int(round((args.start_sec or 0.0) * fps))
    if args.end_sec is not None:
        end_frame: int | None = int(round(args.end_sec * fps))
    else:
        end_frame = frame_count if frame_count > 0 else None

    if start_frame > 0:
        capture.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    rows: list[dict[str, Any]] = []
    frame_index = start_frame
    processed = 0

    print("Video metadata:")
    print(f"  fps: {fps:.6f}")
    print(f"  frame_count: {frame_count}")
    print(f"  duration_sec: {duration_sec}")
    print(f"  processing_mode: {processing_mode}")
    print(f"  effective_processing_fps: {effective_fps:.6f}")

    with landmarker_create(args.model) as landmarker:
        while True:
            if end_frame is not None and frame_index >= end_frame:
                break
            if args.max_frames is not None and processed >= args.max_frames:
                break

            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            ok, frame = capture.read()
            if not ok:
                break

            t_sec = frame_index / fps
            timestamp_ms = int(round(t_sec * 1000.0))
            height, width = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb,
            )
            result = landmarker.detect_for_video(mp_image, timestamp_ms)
            rows.append(
                frame_row_from_result(
                    result,
                    t_sec,
                    width,
                    height,
                    args,
                )
            )

            processed += 1
            if args.progress_every and processed % args.progress_every == 0:
                print(
                    f"  processed frames: {processed}; "
                    f"current time: {t_sec:.1f}s"
                )
            frame_index += frame_step

    capture.release()
    frames = pd.DataFrame(rows)

    metadata = {
        "script_version": SCRIPT_VERSION,
        "video_fps": fps,
        "video_frame_count": frame_count,
        "video_duration_sec": duration_sec,
        "frame_step": frame_step,
        "effective_processing_fps": effective_fps,
        "processing_mode": processing_mode,
        "full_frame_processing": frame_step == 1,
        "processed_frames": processed,
        "parent_ear_threshold": args.parent_ear_threshold,
        "min_parent_blink_frames": args.min_parent_blink_frames,
        "min_ear_for_gaze": args.min_ear_for_gaze,
        "min_eye_width_px": args.min_eye_width_px,
        "min_eye_aperture_px": args.min_eye_aperture_px,
        "gaze_x_min": args.gaze_x_min,
        "gaze_x_max": args.gaze_x_max,
        "gaze_y_min": args.gaze_y_min,
        "gaze_y_max": args.gaze_y_max,
        "min_valid_eyes": args.min_valid_eyes,
        "face_ok_frames": int(frames["face_ok"].sum()) if len(frames) else 0,
        "blink_observation_valid_frames": int(
            frames["blink_observation_valid"].sum()
        ) if len(frames) else 0,
        "gaze_valid_frames": int(frames["gaze_valid"].sum())
        if len(frames)
        else 0,
        "head_pose_valid_frames": int(frames["head_pose_valid"].sum())
        if len(frames)
        else 0,
    }
    return frames, metadata


def write_metadata(
    path: str | Path,
    args: argparse.Namespace,
    video_metadata: dict[str, Any],
    runtime_sec: float,
    parent_blinks: pd.DataFrame,
) -> None:
    row = {
        "script_name": Path(__file__).name,
        "script_version": SCRIPT_VERSION,
        "python_version": sys.version.replace("\n", " "),
        "platform": platform.platform(),
        "opencv_version": cv2.__version__,
        "mediapipe_version": getattr(mp, "__version__", ""),
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "video_path": args.video,
        "model_path": args.model,
        "frame_output": args.frame_output,
        "blink_output": args.blink_output,
        "sample_fps_requested": args.sample_fps,
        "start_sec": args.start_sec,
        "end_sec": args.end_sec,
        "max_frames": args.max_frames,
        "runtime_sec": runtime_sec,
        "runtime_min": runtime_sec / 60.0,
        "parent_blink_candidates": len(parent_blinks),
        "gaze_coordinate_interpretation": (
            "normalized image-coordinate eye-in-head position; "
            "not calibrated absolute 3D gaze"
        ),
        "head_pose_interpretation": (
            "approximate camera-coordinate Euler angles from MediaPipe "
            "facial transformation matrix; QC/sensitivity only"
        ),
    }
    row.update(video_metadata)
    pd.DataFrame([row]).to_csv(path, index=False, encoding="utf-8-sig")


def main() -> int:
    args = parse_args()
    for path in (
        args.frame_output,
        args.blink_output,
        args.metadata_output,
        args.aligned_output,
    ):
        ensure_parent(path)

    start_clock = time.perf_counter()
    frames, video_metadata = analyze_video(args)
    frames.to_csv(args.frame_output, index=False, encoding="utf-8-sig")
    print(f"Saved frame metrics: {args.frame_output}")

    parents = detect_parent_blinks(
        frames,
        ear_threshold=args.parent_ear_threshold,
        min_frames=args.min_parent_blink_frames,
    )
    parents.to_csv(args.blink_output, index=False, encoding="utf-8-sig")
    print(f"Saved parent blink candidates: {args.blink_output}")

    if args.transcript:
        if not args.aligned_output:
            raise ValueError(
                "--aligned-output is required when --transcript is supplied."
            )
        aligned = diagnostic_legacy_alignment(
            frames,
            args.transcript,
            parents,
        )
        aligned.to_csv(
            args.aligned_output,
            index=False,
            encoding="utf-8-sig",
        )
        print(
            "Saved diagnostic legacy alignment "
            f"(not primary pipeline): {args.aligned_output}"
        )

    runtime_sec = time.perf_counter() - start_clock
    write_metadata(
        args.metadata_output,
        args,
        video_metadata,
        runtime_sec,
        parents,
    )
    print(f"Saved metadata: {args.metadata_output}")
    print(f"Runtime min: {runtime_sec / 60.0:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
