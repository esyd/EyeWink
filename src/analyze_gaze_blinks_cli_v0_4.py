#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
CLI version of gaze/blink + transcript alignment analysis, v0.4.

Changes from v0.3:
- intended default workflow is full-frame processing for EAR/blink detection
  (omit --sample-fps; for a 25 fps source this processes all 25 fps);
- preserves the v0.3 gaze QC and transcript-alignment logic;
- records actual processing FPS and explicit full-frame/downsampled mode in metadata;
- warns when downsampling is requested because blink sensitivity may be reduced;
- fixes blink finalization when face tracking is lost;
- flushes a valid blink that is still open at end of file.

Recommended use:

python src/analyze_gaze_blinks_cli_v0_4.py ^
  --video data/pilot_videos/pilot_008/video.mp4 ^
  --model face_landmarker.task ^
  --frame-output data/pilot_videos/pilot_008/outputs/frame_metrics_full_25fps_v0_4.csv ^
  --blink-output data/pilot_videos/pilot_008/outputs/blink_events_full_25fps_v0_4.csv ^
  --metadata-output data/pilot_videos/pilot_008/outputs/processing_metadata_full_25fps_v0_4.csv

Important:
- omit --sample-fps to process every source-video frame;
- for the current 25 fps corpus, this gives approximately 25 fps processing.
"""

from __future__ import annotations

import argparse
import math
import os
import platform
import re
import sys
import time
from pathlib import Path
from typing import Optional

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd


SCRIPT_VERSION = "v0.4"

L_EAR = [33, 133, 159, 145]
R_EAR = [362, 263, 386, 374]
L_IRIS = list(range(468, 473))
R_IRIS = list(range(473, 478))

NX_L, NX_R = 0.42, 0.58
NY_U, NY_D = 0.42, 0.58
EAR_THR = 0.20
MIN_BLINK_FRAMES = 2

# QC thresholds for normalized gaze values.
# Values outside these bounds are treated as tracking/landmark artifacts.
GAZE_NX_MIN, GAZE_NX_MAX = 0.0, 1.0
GAZE_NY_MIN, GAZE_NY_MAX = 0.0, 1.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze gaze/blinks and align results to transcript segments with gaze QC."
    )
    parser.add_argument("--video", required=True, help="Path to input video file.")
    parser.add_argument("--transcript", default=None, help="Optional transcript TXT with timecodes.")
    parser.add_argument("--model", default="face_landmarker.task", help="Path to face_landmarker.task.")
    parser.add_argument("--frame-output", default="frame_metrics.csv", help="Frame-level metrics CSV.")
    parser.add_argument("--blink-output", default="blink_events.csv", help="Blink events CSV.")
    parser.add_argument("--aligned-output", default="transcript_aligned_metrics.csv", help="Transcript-aligned metrics CSV.")
    parser.add_argument("--metadata-output", default=None, help="Optional processing metadata CSV.")
    parser.add_argument("--semantic-clusters", default=None, help="Optional semantic clusters CSV. Reserved for compatibility.")
    parser.add_argument("--cluster-output", default=None, help="Optional cluster-level output CSV. Reserved for compatibility.")
    parser.add_argument("--max-frames", type=int, default=None, help="Optional debug limit.")
    parser.add_argument("--sample-fps", type=float, default=None, help="Optional downsampling target FPS. Omit for full-frame processing; recommended for blink extraction.")
    parser.add_argument("--start-sec", type=float, default=None, help="Optional start time in seconds.")
    parser.add_argument("--end-sec", type=float, default=None, help="Optional end time in seconds.")
    parser.add_argument("--progress-every", type=int, default=500, help="Print progress every N analyzed frames.")
    return parser.parse_args()


def dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def eye_ear(pts, eye_idx):
    p1, p2, p3, p4 = pts[eye_idx[0]], pts[eye_idx[1]], pts[eye_idx[2]], pts[eye_idx[3]]
    return dist(p3, p4) / (dist(p1, p2) + 1e-6)


def mean_point(pts, idxs):
    return (
        float(np.mean([pts[i][0] for i in idxs])),
        float(np.mean([pts[i][1] for i in idxs])),
    )


def parse_timecode(s: str):
    s = s.strip()
    m = re.match(r"^(\d+):([0-5]\d)(?::([0-5]\d))?$", s)
    if not m:
        return None
    a, b, c = int(m.group(1)), int(m.group(2)), m.group(3)
    if c is None:
        return a * 60 + b
    return a * 3600 + b * 60 + int(c)


def load_transcript(path: str):
    segments = []
    cur_t = None
    cur_lines = []

    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for raw in f:
            line = raw.rstrip("\n")
            tc = parse_timecode(line.strip())

            if tc is not None:
                if cur_t is not None:
                    segments.append((cur_t, " ".join(x.strip() for x in cur_lines if x.strip())))
                cur_t = tc
                cur_lines = []
            else:
                low = line.strip().lower()
                if low in ["пошук у відео", "[music]"] or low == "":
                    continue
                cur_lines.append(line)

    if cur_t is not None:
        segments.append((cur_t, " ".join(x.strip() for x in cur_lines if x.strip())))

    out = []
    for i, (t, text) in enumerate(segments):
        t_end = segments[i + 1][0] if i + 1 < len(segments) else None
        out.append({
            "t_start": float(t),
            "t_end": float(t_end) if t_end is not None else np.nan,
            "text": text,
        })

    return pd.DataFrame(out)


def landmarker_create(model_path: str):
    BaseOptions = mp.tasks.BaseOptions
    FaceLandmarker = mp.tasks.vision.FaceLandmarker
    FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
    RunningMode = mp.tasks.vision.RunningMode

    options = FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model_path),
        running_mode=RunningMode.VIDEO,
        num_faces=1,
    )
    return FaceLandmarker.create_from_options(options)


def classify_gaze(nx, ny):
    gx = "left" if nx < NX_L else "right" if nx > NX_R else "center"
    gy = "up" if ny < NY_U else "down" if ny > NY_D else "center"

    if gx == "center" and gy == "center":
        g9 = "center"
    elif gx == "center":
        g9 = gy
    elif gy == "center":
        g9 = gx
    else:
        g9 = f"{gy}_{gx}"

    return gx, gy, g9


def detect_blinks(df: pd.DataFrame) -> pd.DataFrame:
    """
    Detect blink events from consecutive low-EAR frames.

    Convention:
    - a blink starts when EAR falls below EAR_THR;
    - it is retained only if it spans at least MIN_BLINK_FRAMES valid frames;
    - loss of face tracking closes the current candidate without creating
      a blink unless the minimum-frame criterion was already met;
    - a valid open blink is flushed at end of file.

    For reliable blink extraction, process all source-video frames
    (omit --sample-fps).
    """
    blink = []
    in_blink = False
    start = None
    count = 0
    last_valid_t = None

    for _, r in df.iterrows():
        face_ok = bool(r["face_ok"])
        ear = r["ear"]
        t_sec = float(r["t_sec"])

        if not face_ok or pd.isna(ear):
            if in_blink and count >= MIN_BLINK_FRAMES and last_valid_t is not None:
                blink.append((start, last_valid_t))

            in_blink = False
            start = None
            count = 0
            last_valid_t = None
            continue

        last_valid_t = t_sec

        if ear < EAR_THR:
            if not in_blink:
                in_blink = True
                start = t_sec
                count = 1
            else:
                count += 1
        else:
            if in_blink and count >= MIN_BLINK_FRAMES:
                blink.append((start, t_sec))

            in_blink = False
            start = None
            count = 0

    if in_blink and count >= MIN_BLINK_FRAMES and last_valid_t is not None:
        blink.append((start, last_valid_t))

    return pd.DataFrame(
        blink,
        columns=["blink_start_sec", "blink_end_sec"],
    )


def ensure_parent(path: str | Path) -> None:
    parent = Path(path).parent
    if str(parent) not in ["", "."]:
        parent.mkdir(parents=True, exist_ok=True)


def add_gaze_qc(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df["gaze_nx_valid"] = (
        df["face_ok"]
        & df["gaze_nx"].notna()
        & (df["gaze_nx"] >= GAZE_NX_MIN)
        & (df["gaze_nx"] <= GAZE_NX_MAX)
    )

    df["gaze_ny_valid"] = (
        df["face_ok"]
        & df["gaze_ny"].notna()
        & (df["gaze_ny"] >= GAZE_NY_MIN)
        & (df["gaze_ny"] <= GAZE_NY_MAX)
    )

    df["gaze_valid"] = df["gaze_nx_valid"] & df["gaze_ny_valid"]

    return df


def analyze_video(
    video_path: str,
    model_path: str,
    max_frames: Optional[int] = None,
    sample_fps: Optional[float] = None,
    start_sec: Optional[float] = None,
    end_sec: Optional[float] = None,
    progress_every: int = 500,
):
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Missing model: {model_path}")
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Missing video: {video_path}")

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration = frame_count / fps if fps > 0 and frame_count > 0 else np.nan

    if sample_fps is not None and sample_fps > 0:
        frame_step = max(1, int(round(fps / sample_fps)))
    else:
        frame_step = 1

    effective_processing_fps = fps / frame_step
    processing_mode = "full_frame" if frame_step == 1 else "downsampled"

    if frame_step > 1:
        print(
            "WARNING: downsampling is enabled. Blink sensitivity may be reduced. "
            "For primary blink extraction, omit --sample-fps."
        )

    start_frame = int(round((start_sec or 0.0) * fps))
    end_frame = int(round(end_sec * fps)) if end_sec is not None else frame_count if frame_count else None

    print("Video metadata:")
    print(f"  fps: {fps:.3f}")
    print(f"  frame_count: {frame_count}")
    print(f"  duration_sec: {duration:.3f}" if not np.isnan(duration) else "  duration_sec: unknown")
    print(f"  frame_step: {frame_step}")
    print(f"  effective_sample_fps: {effective_processing_fps:.3f}")
    print(f"  processing_mode: {processing_mode}")
    print(f"  start_frame: {start_frame}")
    print(f"  end_frame: {end_frame if end_frame is not None else 'until EOF'}")

    if start_frame > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    rows = []
    processed = 0
    frame_idx = start_frame

    with landmarker_create(model_path) as landmarker:
        while True:
            if end_frame is not None and frame_idx >= end_frame:
                break
            if max_frames is not None and processed >= max_frames:
                break

            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ok, frame = cap.read()
            if not ok:
                break

            t = frame_idx / fps
            ts_ms = int(round(t * 1000.0))

            h, w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            res = landmarker.detect_for_video(mp_image, ts_ms)

            if not res.face_landmarks:
                rows.append([t, False, np.nan, np.nan, np.nan, None, None, "no_face"])
            else:
                lms = res.face_landmarks[0]
                pts = [(lm.x * w, lm.y * h) for lm in lms]

                ear_l = eye_ear(pts, L_EAR)
                ear_r = eye_ear(pts, R_EAR)
                ear = (ear_l + ear_r) / 2.0

                l_iris = mean_point(pts, L_IRIS)
                r_iris = mean_point(pts, R_IRIS)

                l_c1, l_c2 = pts[33], pts[133]
                r_c1, r_c2 = pts[362], pts[263]

                def norm_x(iris, c1, c2):
                    x1, x2 = c1[0], c2[0]
                    return (iris[0] - min(x1, x2)) / (abs(x2 - x1) + 1e-6)

                nx_l = norm_x(l_iris, l_c1, l_c2)
                nx_r = norm_x(r_iris, r_c1, r_c2)
                nx = (nx_l + nx_r) / 2.0

                l_up, l_lo = pts[159], pts[145]
                r_up, r_lo = pts[386], pts[374]

                def norm_y(iris, up, low):
                    y1, y2 = up[1], low[1]
                    return (iris[1] - min(y1, y2)) / (abs(y2 - y1) + 1e-6)

                ny_l = norm_y(l_iris, l_up, l_lo)
                ny_r = norm_y(r_iris, r_up, r_lo)
                ny = (ny_l + ny_r) / 2.0

                gx, gy, g9 = classify_gaze(nx, ny)
                rows.append([t, True, ear, nx, ny, gx, gy, g9])

            processed += 1
            if progress_every and processed % progress_every == 0:
                print(f"  processed sampled frames: {processed}; current time: {t:.1f}s")

            frame_idx += frame_step

    cap.release()

    print(f"Processed sampled frames: {processed}")

    df = pd.DataFrame(rows, columns=[
        "t_sec", "face_ok", "ear", "gaze_nx", "gaze_ny", "gaze_x", "gaze_y", "gaze_9"
    ])

    df = add_gaze_qc(df)

    video_meta = {
        "video_fps": fps,
        "video_frame_count": frame_count,
        "video_duration_sec": duration,
        "frame_step": frame_step,
        "effective_sample_fps": effective_processing_fps,
        "processing_mode": processing_mode,
        "full_frame_processing": frame_step == 1,
        "blink_detection_recommended_full_frame": True,
        "ear_threshold": EAR_THR,
        "min_blink_frames": MIN_BLINK_FRAMES,
        "start_frame": start_frame,
        "end_frame": end_frame,
        "processed_sampled_frames": processed,
        "frame_level_valid_gaze_frames": int(df["gaze_valid"].sum()),
        "frame_level_valid_gaze_pct": float(df["gaze_valid"].mean() * 100.0) if len(df) else np.nan,
        "frame_level_invalid_gaze_frames": int((~df["gaze_valid"]).sum()) if len(df) else 0,
    }

    return df, video_meta


def align_to_transcript(df: pd.DataFrame, transcript_path: str, blinks_df: pd.DataFrame) -> pd.DataFrame:
    if not os.path.exists(transcript_path):
        raise FileNotFoundError(f"Missing transcript: {transcript_path}")

    seg = load_transcript(transcript_path)
    if seg.empty:
        raise ValueError(f"No transcript segments parsed from: {transcript_path}")

    if seg["t_end"].isna().any():
        vid_len = float(df["t_sec"].max())
        seg.loc[seg["t_end"].isna(), "t_end"] = vid_len + 1e-3

    summaries = []

    for _, s in seg.iterrows():
        a, b = float(s["t_start"]), float(s["t_end"])

        sub_face = df[(df["t_sec"] >= a) & (df["t_sec"] < b) & (df["face_ok"])].copy()
        sub_gaze = sub_face[sub_face["gaze_valid"]].copy()

        frames = int(len(sub_face))
        valid_gaze_frames = int(len(sub_gaze))
        valid_gaze_pct = float(valid_gaze_frames / frames * 100.0) if frames > 0 else np.nan

        if frames == 0:
            summaries.append({
                "t_start": a,
                "t_end": b,
                "text": s["text"],
                "frames": 0,
                "valid_gaze_frames": 0,
                "valid_gaze_pct": np.nan,
                "gaze_nx_mean": np.nan,
                "gaze_ny_mean": np.nan,
                "gaze_x_left_pct": np.nan,
                "gaze_x_center_pct": np.nan,
                "gaze_x_right_pct": np.nan,
                "gaze_y_up_pct": np.nan,
                "gaze_y_center_pct": np.nan,
                "gaze_y_down_pct": np.nan,
                "blink_count": 0,
            })
            continue

        if valid_gaze_frames > 0:
            counts_x = sub_gaze["gaze_x"].value_counts(normalize=True)
            counts_y = sub_gaze["gaze_y"].value_counts(normalize=True)

            gaze_nx_mean = float(sub_gaze["gaze_nx"].mean())
            gaze_ny_mean = float(sub_gaze["gaze_ny"].mean())

            gaze_x_left_pct = float(counts_x.get("left", 0.0))
            gaze_x_center_pct = float(counts_x.get("center", 0.0))
            gaze_x_right_pct = float(counts_x.get("right", 0.0))
            gaze_y_up_pct = float(counts_y.get("up", 0.0))
            gaze_y_center_pct = float(counts_y.get("center", 0.0))
            gaze_y_down_pct = float(counts_y.get("down", 0.0))
        else:
            gaze_nx_mean = np.nan
            gaze_ny_mean = np.nan
            gaze_x_left_pct = np.nan
            gaze_x_center_pct = np.nan
            gaze_x_right_pct = np.nan
            gaze_y_up_pct = np.nan
            gaze_y_center_pct = np.nan
            gaze_y_down_pct = np.nan

        if len(blinks_df) > 0:
            blink_count = int(((blinks_df["blink_start_sec"] < b) & (blinks_df["blink_end_sec"] >= a)).sum())
        else:
            blink_count = 0

        summaries.append({
            "t_start": a,
            "t_end": b,
            "text": s["text"],
            "frames": frames,
            "valid_gaze_frames": valid_gaze_frames,
            "valid_gaze_pct": valid_gaze_pct,
            "gaze_nx_mean": gaze_nx_mean,
            "gaze_ny_mean": gaze_ny_mean,
            "gaze_x_left_pct": gaze_x_left_pct,
            "gaze_x_center_pct": gaze_x_center_pct,
            "gaze_x_right_pct": gaze_x_right_pct,
            "gaze_y_up_pct": gaze_y_up_pct,
            "gaze_y_center_pct": gaze_y_center_pct,
            "gaze_y_down_pct": gaze_y_down_pct,
            "blink_count": blink_count,
        })

    return pd.DataFrame(summaries)


def write_metadata(
    args: argparse.Namespace,
    video_meta: dict,
    runtime_sec: float,
    frame_output: str,
    blink_output: str,
    aligned_output: str,
    metadata_output: Optional[str],
) -> None:
    if not metadata_output:
        return

    ensure_parent(metadata_output)

    row = {
        "script_name": Path(__file__).name,
        "script_version": SCRIPT_VERSION,
        "python_version": sys.version.replace("\n", " "),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "opencv_version": cv2.__version__,
        "mediapipe_version": getattr(mp, "__version__", ""),
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "video_path": args.video,
        "transcript_path": args.transcript,
        "model_path": args.model,
        "sample_fps_requested": args.sample_fps,
        "sample_fps_omitted_means_full_frame": args.sample_fps is None,
        "start_sec": args.start_sec,
        "end_sec": args.end_sec,
        "max_frames": args.max_frames,
        "runtime_sec": runtime_sec,
        "runtime_min": runtime_sec / 60.0,
        "processing_sampled_frames_per_sec": (
            video_meta.get("processed_sampled_frames", np.nan) / runtime_sec
            if runtime_sec > 0 else np.nan
        ),
        "output_frame_metrics": frame_output,
        "output_blink_events": blink_output,
        "output_transcript_aligned_metrics": aligned_output,
    }

    row.update(video_meta)

    pd.DataFrame([row]).to_csv(metadata_output, index=False, encoding="utf-8")
    print(f"Saved: {metadata_output}")


def main() -> int:
    args = parse_args()
    t0 = time.perf_counter()

    ensure_parent(args.frame_output)
    ensure_parent(args.blink_output)
    ensure_parent(args.aligned_output)

    print(f"Video: {args.video}")
    print(f"Transcript: {args.transcript}")
    print(f"Model: {args.model}")
    print(f"Script version: {SCRIPT_VERSION}")

    df, video_meta = analyze_video(
        video_path=args.video,
        model_path=args.model,
        max_frames=args.max_frames,
        sample_fps=args.sample_fps,
        start_sec=args.start_sec,
        end_sec=args.end_sec,
        progress_every=args.progress_every,
    )

    df.to_csv(args.frame_output, index=False, encoding="utf-8")
    print(f"Saved: {args.frame_output}")

    blinks_df = detect_blinks(df)
    blinks_df.to_csv(args.blink_output, index=False, encoding="utf-8")
    print(f"Saved: {args.blink_output}")

    if args.transcript:
        aligned = align_to_transcript(df, args.transcript, blinks_df)
        aligned.to_csv(args.aligned_output, index=False, encoding="utf-8")
        print(f"Saved: {args.aligned_output}")

    runtime_sec = time.perf_counter() - t0
    print(f"Runtime sec: {runtime_sec:.2f}")
    print(f"Runtime min: {runtime_sec / 60.0:.2f}")

    write_metadata(
        args=args,
        video_meta=video_meta,
        runtime_sec=runtime_sec,
        frame_output=args.frame_output,
        blink_output=args.blink_output,
        aligned_output=args.aligned_output,
        metadata_output=args.metadata_output,
    )

    print("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
