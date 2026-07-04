#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
CLI version of gaze/blink + transcript alignment analysis, v0.2.

Changes from v0.1:
- progress printing during video processing;
- optional frame sampling via --sample-fps;
- optional --start-sec and --end-sec;
- video metadata printed before processing.

Main recommended use for pilot videos:

python src/analyze_gaze_blinks_cli_v0_2.py ^
  --video data/pilot_videos/pilot_002/video.mp4 ^
  --transcript data/pilot_videos/pilot_002/transcript.txt ^
  --model face_landmarker.task ^
  --sample-fps 5 ^
  --frame-output data/pilot_videos/pilot_002/outputs/frame_metrics_full.csv ^
  --blink-output data/pilot_videos/pilot_002/outputs/blink_events_full.csv ^
  --aligned-output data/pilot_videos/pilot_002/transcript_aligned_metrics_full.csv
"""

from __future__ import annotations

import argparse
import math
import os
import re
from pathlib import Path
from typing import Optional

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd


L_EAR = [33, 133, 159, 145]
R_EAR = [362, 263, 386, 374]
L_IRIS = list(range(468, 473))
R_IRIS = list(range(473, 478))

NX_L, NX_R = 0.42, 0.58
NY_U, NY_D = 0.42, 0.58
EAR_THR = 0.20
MIN_BLINK_FRAMES = 2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze gaze/blinks and align results to transcript segments."
    )
    parser.add_argument("--video", required=True, help="Path to input video file.")
    parser.add_argument("--transcript", default=None, help="Optional transcript TXT with timecodes.")
    parser.add_argument("--model", default="face_landmarker.task", help="Path to face_landmarker.task.")
    parser.add_argument("--frame-output", default="frame_metrics.csv", help="Frame-level metrics CSV.")
    parser.add_argument("--blink-output", default="blink_events.csv", help="Blink events CSV.")
    parser.add_argument("--aligned-output", default="transcript_aligned_metrics.csv", help="Transcript-aligned metrics CSV.")
    parser.add_argument("--semantic-clusters", default=None, help="Optional semantic clusters CSV.")
    parser.add_argument("--cluster-output", default=None, help="Optional cluster-level output CSV.")
    parser.add_argument("--max-frames", type=int, default=None, help="Optional debug limit.")
    parser.add_argument("--sample-fps", type=float, default=None, help="Analyze at approximately this FPS, e.g. 5.")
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
    return (float(np.mean([pts[i][0] for i in idxs])), float(np.mean([pts[i][1] for i in idxs])))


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
        out.append({"t_start": float(t), "t_end": float(t_end) if t_end is not None else np.nan, "text": text})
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


def detect_blinks(df):
    blink = []
    in_blink = False
    start = None
    count = 0

    for i, r in df.iterrows():
        if not r["face_ok"] or np.isnan(r["ear"]):
            if in_blink:
                in_blink = False
                blink.append((start, df.loc[i - 1, "t_sec"]))
            continue

        if r["ear"] < EAR_THR:
            if not in_blink:
                in_blink = True
                start = r["t_sec"]
                count = 1
            else:
                count += 1
        else:
            if in_blink and count >= MIN_BLINK_FRAMES:
                blink.append((start, df.loc[i - 1, "t_sec"]))
            in_blink = False

    return pd.DataFrame(blink, columns=["blink_start_sec", "blink_end_sec"])


def ensure_parent(path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)


def analyze_video(
    video_path: str,
    model_path: str,
    max_frames: Optional[int] = None,
    sample_fps: Optional[float] = None,
    start_sec: Optional[float] = None,
    end_sec: Optional[float] = None,
    progress_every: int = 500,
) -> pd.DataFrame:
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

    start_frame = int(round((start_sec or 0.0) * fps))
    end_frame = int(round(end_sec * fps)) if end_sec is not None else frame_count if frame_count else None

    print("Video metadata:")
    print(f"  fps: {fps:.3f}")
    print(f"  frame_count: {frame_count}")
    print(f"  duration_sec: {duration:.3f}" if not np.isnan(duration) else "  duration_sec: unknown")
    print(f"  frame_step: {frame_step}")
    print(f"  effective_sample_fps: {fps / frame_step:.3f}")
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

    return pd.DataFrame(rows, columns=[
        "t_sec", "face_ok", "ear", "gaze_nx", "gaze_ny", "gaze_x", "gaze_y", "gaze_9"
    ])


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
        sub = df[(df["t_sec"] >= a) & (df["t_sec"] < b) & (df["face_ok"])].copy()

        if len(sub) == 0:
            summaries.append({
                "t_start": a, "t_end": b, "text": s["text"], "frames": 0,
                "gaze_nx_mean": np.nan, "gaze_ny_mean": np.nan,
                "gaze_x_left_pct": np.nan, "gaze_x_center_pct": np.nan, "gaze_x_right_pct": np.nan,
                "gaze_y_up_pct": np.nan, "gaze_y_center_pct": np.nan, "gaze_y_down_pct": np.nan,
                "blink_count": 0,
            })
            continue

        counts_x = sub["gaze_x"].value_counts(normalize=True)
        counts_y = sub["gaze_y"].value_counts(normalize=True)

        if len(blinks_df) > 0:
            blink_count = int(((blinks_df["blink_start_sec"] < b) & (blinks_df["blink_end_sec"] >= a)).sum())
        else:
            blink_count = 0

        summaries.append({
            "t_start": a, "t_end": b, "text": s["text"],
            "frames": int(len(sub)),
            "gaze_nx_mean": float(sub["gaze_nx"].mean()),
            "gaze_ny_mean": float(sub["gaze_ny"].mean()),
            "gaze_x_left_pct": float(counts_x.get("left", 0.0)),
            "gaze_x_center_pct": float(counts_x.get("center", 0.0)),
            "gaze_x_right_pct": float(counts_x.get("right", 0.0)),
            "gaze_y_up_pct": float(counts_y.get("up", 0.0)),
            "gaze_y_center_pct": float(counts_y.get("center", 0.0)),
            "gaze_y_down_pct": float(counts_y.get("down", 0.0)),
            "blink_count": blink_count,
        })

    return pd.DataFrame(summaries)


def main() -> int:
    args = parse_args()

    ensure_parent(args.frame_output)
    ensure_parent(args.blink_output)
    ensure_parent(args.aligned_output)

    print(f"Video: {args.video}")
    print(f"Transcript: {args.transcript}")
    print(f"Model: {args.model}")

    df = analyze_video(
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

    print("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
