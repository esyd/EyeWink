#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
CLI version of gaze/blink + transcript alignment analysis, v0.1.

This script is adapted from the original analyze_gaze_blinks.py, but replaces
hardcoded output filenames with command-line arguments.

Main purpose:
    Generate transcript_aligned_metrics_full.csv for each pilot video.

Example:

python src/analyze_gaze_blinks_cli_v0_1.py ^
  --video data/pilot_videos/pilot_002/video.mp4 ^
  --transcript data/pilot_videos/pilot_002/transcript.txt ^
  --model face_landmarker.task ^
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


# FaceMesh topology indices: 478 landmarks
L_EAR = [33, 133, 159, 145]
R_EAR = [362, 263, 386, 374]

L_IRIS = list(range(468, 473))
R_IRIS = list(range(473, 478))

# Thresholds
NX_L, NX_R = 0.42, 0.58
NY_U, NY_D = 0.42, 0.58
EAR_THR = 0.20
MIN_BLINK_FRAMES = 2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze gaze/blinks and align results to transcript segments."
    )

    parser.add_argument(
        "--video",
        required=True,
        help="Path to input video file.",
    )

    parser.add_argument(
        "--transcript",
        default=None,
        help="Optional transcript TXT with timecodes.",
    )

    parser.add_argument(
        "--model",
        default="face_landmarker.task",
        help="Path to MediaPipe face_landmarker.task model.",
    )

    parser.add_argument(
        "--frame-output",
        default="frame_metrics.csv",
        help="Output CSV for frame-level metrics.",
    )

    parser.add_argument(
        "--blink-output",
        default="blink_events.csv",
        help="Output CSV for blink events.",
    )

    parser.add_argument(
        "--aligned-output",
        default="transcript_aligned_metrics.csv",
        help="Output CSV for transcript-aligned metrics.",
    )

    parser.add_argument(
        "--semantic-clusters",
        default=None,
        help="Optional transcript_semantic_clusters.csv for cluster-level aggregation.",
    )

    parser.add_argument(
        "--cluster-output",
        default=None,
        help="Optional output CSV for cluster-level metrics.",
    )

    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Optional debug limit for number of video frames.",
    )

    return parser.parse_args()


def dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def eye_ear(pts, eye_idx):
    p1 = pts[eye_idx[0]]
    p2 = pts[eye_idx[1]]
    p3 = pts[eye_idx[2]]
    p4 = pts[eye_idx[3]]
    return dist(p3, p4) / (dist(p1, p2) + 1e-6)


def mean_point(pts, idxs):
    xs = [pts[i][0] for i in idxs]
    ys = [pts[i][1] for i in idxs]
    return (float(np.mean(xs)), float(np.mean(ys)))


def parse_timecode(s: str):
    s = s.strip()
    m = re.match(r"^(\d+):([0-5]\d)(?::([0-5]\d))?$", s)
    if not m:
        return None

    a = int(m.group(1))
    b = int(m.group(2))
    c = m.group(3)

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
                    text = " ".join(x.strip() for x in cur_lines if x.strip())
                    segments.append((cur_t, text))
                cur_t = tc
                cur_lines = []
            else:
                low = line.strip().lower()
                if low in ["пошук у відео", "[music]"] or low == "":
                    continue
                cur_lines.append(line)

    if cur_t is not None:
        text = " ".join(x.strip() for x in cur_lines if x.strip())
        segments.append((cur_t, text))

    out = []
    for i, (t, text) in enumerate(segments):
        t_end = segments[i + 1][0] if i + 1 < len(segments) else None
        out.append({
            "t_start": float(t),
            "t_end": float(t_end) if t_end is not None else np.nan,
            "text": text,
        })

    return pd.DataFrame(out)


def load_semantic_clusters(path: Optional[str]):
    if not path:
        return None
    if not os.path.exists(path):
        return None
    return pd.read_csv(path).sort_values("t_start_sec").reset_index(drop=True)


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
    if nx < NX_L:
        gx = "left"
    elif nx > NX_R:
        gx = "right"
    else:
        gx = "center"

    if ny < NY_U:
        gy = "up"
    elif ny > NY_D:
        gy = "down"
    else:
        gy = "center"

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


def analyze_video(video_path: str, model_path: str, max_frames: Optional[int] = None) -> pd.DataFrame:
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Missing model: {model_path}")

    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Missing video: {video_path}")

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0

    rows = []
    with landmarker_create(model_path) as landmarker:
        frame_idx = 0

        while True:
            if max_frames is not None and frame_idx >= max_frames:
                break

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
                frame_idx += 1
                continue

            lms = res.face_landmarks[0]
            pts = [(lm.x * w, lm.y * h) for lm in lms]

            ear_l = eye_ear(pts, L_EAR)
            ear_r = eye_ear(pts, R_EAR)
            ear = (ear_l + ear_r) / 2.0

            l_iris = mean_point(pts, L_IRIS)
            r_iris = mean_point(pts, R_IRIS)

            l_c1 = pts[33]
            l_c2 = pts[133]
            r_c1 = pts[362]
            r_c2 = pts[263]

            def norm_x(iris, c1, c2):
                x1, x2 = c1[0], c2[0]
                return (iris[0] - min(x1, x2)) / (abs(x2 - x1) + 1e-6)

            nx_l = norm_x(l_iris, l_c1, l_c2)
            nx_r = norm_x(r_iris, r_c1, r_c2)
            nx = (nx_l + nx_r) / 2.0

            l_up = pts[159]
            l_lo = pts[145]
            r_up = pts[386]
            r_lo = pts[374]

            def norm_y(iris, up, low):
                y1, y2 = up[1], low[1]
                return (iris[1] - min(y1, y2)) / (abs(y2 - y1) + 1e-6)

            ny_l = norm_y(l_iris, l_up, l_lo)
            ny_r = norm_y(r_iris, r_up, r_lo)
            ny = (ny_l + ny_r) / 2.0

            gx, gy, g9 = classify_gaze(nx, ny)

            rows.append([t, True, ear, nx, ny, gx, gy, g9])
            frame_idx += 1

    cap.release()

    return pd.DataFrame(rows, columns=[
        "t_sec",
        "face_ok",
        "ear",
        "gaze_nx",
        "gaze_ny",
        "gaze_x",
        "gaze_y",
        "gaze_9",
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
                "t_start": a,
                "t_end": b,
                "text": s["text"],
                "frames": 0,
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

        counts_x = sub["gaze_x"].value_counts(normalize=True)
        counts_y = sub["gaze_y"].value_counts(normalize=True)

        blink_count = int(
            ((blinks_df["blink_start_sec"] < b) & (blinks_df["blink_end_sec"] >= a)).sum()
        )

        summaries.append({
            "t_start": a,
            "t_end": b,
            "text": s["text"],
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


def make_cluster_metrics(out: pd.DataFrame, semantic_clusters_path: Optional[str]) -> Optional[pd.DataFrame]:
    cl = load_semantic_clusters(semantic_clusters_path)

    if cl is None or len(out) == 0:
        return None

    agg_rows = []

    for r in cl.itertuples():
        a, b = float(r.t_start_sec), float(r.t_end_sec)
        sub = out[(out["t_start"] >= a) & (out["t_end"] <= b)].copy()

        if len(sub) == 0:
            continue

        w = sub["frames"].astype(float)
        wsum = float(np.sum(w)) if float(np.sum(w)) > 0 else np.nan

        def wavg(col):
            x = sub[col].astype(float).to_numpy()
            ww = w.to_numpy()
            if not np.isfinite(wsum):
                return np.nan
            return float(np.nansum(x * ww) / (wsum + 1e-12))

        agg_rows.append({
            "cluster_id": r.cluster_id,
            "title": r.title,
            "time_orientation": r.time_orientation,
            "modality": r.modality,
            "frames": int(np.nansum(sub["frames"])),
            "gaze_nx_mean": wavg("gaze_nx_mean"),
            "gaze_ny_mean": wavg("gaze_ny_mean"),
            "gaze_x_left_pct": wavg("gaze_x_left_pct"),
            "gaze_x_center_pct": wavg("gaze_x_center_pct"),
            "gaze_x_right_pct": wavg("gaze_x_right_pct"),
            "gaze_y_up_pct": wavg("gaze_y_up_pct"),
            "gaze_y_center_pct": wavg("gaze_y_center_pct"),
            "gaze_y_down_pct": wavg("gaze_y_down_pct"),
            "blink_count": int(np.nansum(sub["blink_count"])),
        })

    if not agg_rows:
        return None

    return pd.DataFrame(agg_rows).sort_values("cluster_id")


def main() -> int:
    args = parse_args()

    frame_output = Path(args.frame_output)
    blink_output = Path(args.blink_output)
    aligned_output = Path(args.aligned_output)

    ensure_parent(frame_output)
    ensure_parent(blink_output)
    ensure_parent(aligned_output)

    print(f"Video: {args.video}")
    print(f"Transcript: {args.transcript}")
    print(f"Model: {args.model}")

    df = analyze_video(
        video_path=args.video,
        model_path=args.model,
        max_frames=args.max_frames,
    )

    df.to_csv(frame_output, index=False, encoding="utf-8")
    print(f"Saved: {frame_output}")

    blinks_df = detect_blinks(df)
    blinks_df.to_csv(blink_output, index=False, encoding="utf-8")
    print(f"Saved: {blink_output}")

    if args.transcript:
        aligned = align_to_transcript(df, args.transcript, blinks_df)
        aligned.to_csv(aligned_output, index=False, encoding="utf-8")
        print(f"Saved: {aligned_output}")

        if args.semantic_clusters:
            cluster_metrics = make_cluster_metrics(aligned, args.semantic_clusters)
            if cluster_metrics is not None:
                cluster_output = Path(args.cluster_output) if args.cluster_output else aligned_output.with_name("cluster_level_metrics.csv")
                ensure_parent(cluster_output)
                cluster_metrics.to_csv(cluster_output, index=False, encoding="utf-8")
                print(f"Saved: {cluster_output}")

    print("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
