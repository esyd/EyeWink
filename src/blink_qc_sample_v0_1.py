#!/usr/bin/env python
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import math
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


SCRIPT_VERSION = "v0.1"

BLINK_START_CANDIDATES = [
    "blink_start_sec",
    "start_sec",
    "start_time",
    "t_start",
    "start",
]

BLINK_END_CANDIDATES = [
    "blink_end_sec",
    "end_sec",
    "end_time",
    "t_end",
    "end",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create stratified blink-QC clips and a manual-labeling CSV."
    )

    parser.add_argument("--video", required=True)
    parser.add_argument("--blinks", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--csv-output", required=True)

    parser.add_argument("--per-stratum", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pre-sec", type=float, default=1.0)
    parser.add_argument("--post-sec", type=float, default=1.0)
    parser.add_argument("--fps", type=float, default=None)
    parser.add_argument("--codec", default="mp4v")

    return parser.parse_args()


def pick_column(df: pd.DataFrame, candidates: list[str], required: bool = True):
    for col in candidates:
        if col in df.columns:
            return col

    if required:
        raise ValueError(
            f"None of the expected columns were found: {candidates}. "
            f"Available columns: {list(df.columns)}"
        )

    return None


def assign_stratum(approx_frames: int) -> str:
    if approx_frames <= 3:
        return "2_3_frames"
    if approx_frames <= 6:
        return "4_6_frames"
    if approx_frames <= 10:
        return "7_10_frames"
    return "gt_10_frames"


def read_video_metadata(video_path: Path) -> dict:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    cap.release()

    if fps <= 0:
        raise RuntimeError(f"Could not determine a valid FPS from video: {video_path}")

    duration_sec = frame_count / fps if frame_count > 0 else np.nan

    return {
        "fps": fps,
        "frame_count": frame_count,
        "width": width,
        "height": height,
        "duration_sec": duration_sec,
    }


def stratified_sample(df: pd.DataFrame, per_stratum: int, seed: int) -> pd.DataFrame:
    sampled_parts = []

    strata_order = [
        "2_3_frames",
        "4_6_frames",
        "7_10_frames",
        "gt_10_frames",
    ]

    for i, stratum in enumerate(strata_order):
        sub = df[df["stratum"] == stratum].copy()

        if sub.empty:
            continue

        n = min(per_stratum, len(sub))
        sampled = sub.sample(n=n, random_state=seed + i, replace=False)
        sampled_parts.append(sampled)

    if not sampled_parts:
        return pd.DataFrame(columns=df.columns)

    sampled = pd.concat(sampled_parts, ignore_index=True)

    return sampled.sort_values(
        ["stratum", "blink_start_sec"],
        kind="stable",
    ).reset_index(drop=True)


def extract_clip(
    video_path: Path,
    clip_path: Path,
    clip_start_sec: float,
    clip_end_sec: float,
    source_fps: float,
    codec: str,
) -> dict:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

    if width <= 0 or height <= 0:
        cap.release()
        raise RuntimeError(f"Invalid source-video dimensions: {width}x{height}")

    start_frame = max(0, int(math.floor(clip_start_sec * source_fps)))
    end_frame = max(start_frame + 1, int(math.ceil(clip_end_sec * source_fps)))

    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    clip_path.parent.mkdir(parents=True, exist_ok=True)

    fourcc = cv2.VideoWriter_fourcc(*codec)
    writer = cv2.VideoWriter(
        str(clip_path),
        fourcc,
        source_fps,
        (width, height),
    )

    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Could not create output clip: {clip_path}")

    frames_written = 0
    frame_idx = start_frame

    while frame_idx < end_frame:
        ok, frame = cap.read()
        if not ok:
            break

        writer.write(frame)
        frames_written += 1
        frame_idx += 1

    writer.release()
    cap.release()

    return {
        "clip_start_frame": start_frame,
        "clip_end_frame_exclusive": end_frame,
        "clip_frames_written": frames_written,
    }


def main() -> int:
    args = parse_args()

    video_path = Path(args.video)
    blinks_path = Path(args.blinks)
    output_dir = Path(args.output_dir)
    csv_output = Path(args.csv_output)

    if not video_path.exists():
        raise FileNotFoundError(f"Missing video: {video_path}")

    if not blinks_path.exists():
        raise FileNotFoundError(f"Missing blink CSV: {blinks_path}")

    output_dir.mkdir(parents=True, exist_ok=True)
    csv_output.parent.mkdir(parents=True, exist_ok=True)

    meta = read_video_metadata(video_path)
    source_fps = float(args.fps) if args.fps is not None else float(meta["fps"])

    blinks = pd.read_csv(blinks_path)

    start_col = pick_column(blinks, BLINK_START_CANDIDATES, required=True)
    end_col = pick_column(blinks, BLINK_END_CANDIDATES, required=True)

    blinks = blinks.copy()
    blinks["blink_start_sec"] = pd.to_numeric(blinks[start_col], errors="coerce")
    blinks["blink_end_sec"] = pd.to_numeric(blinks[end_col], errors="coerce")

    blinks = blinks.dropna(subset=["blink_start_sec", "blink_end_sec"]).copy()
    blinks = blinks[
        blinks["blink_end_sec"] >= blinks["blink_start_sec"]
    ].copy()

    blinks = blinks.reset_index(drop=False).rename(
        columns={"index": "source_event_index"}
    )

    blinks["event_id"] = [
        f"blink_{i + 1:04d}"
        for i in range(len(blinks))
    ]

    blinks["duration_sec"] = (
        blinks["blink_end_sec"] - blinks["blink_start_sec"]
    )

    blinks["approx_frames"] = (
        blinks["duration_sec"] * source_fps
    ).round().astype(int).clip(lower=1)

    blinks["stratum"] = blinks["approx_frames"].apply(assign_stratum)

    sampled = stratified_sample(
        df=blinks,
        per_stratum=args.per_stratum,
        seed=args.seed,
    )

    if sampled.empty:
        raise ValueError("No valid blink events were available for QC sampling.")

    records = []

    video_duration = (
        float(meta["duration_sec"])
        if not pd.isna(meta["duration_sec"])
        else None
    )

    for qc_index, (_, row) in enumerate(sampled.iterrows(), start=1):
        blink_start = float(row["blink_start_sec"])
        blink_end = float(row["blink_end_sec"])

        clip_start = max(0.0, blink_start - args.pre_sec)
        clip_end = blink_end + args.post_sec

        if video_duration is not None:
            clip_end = min(clip_end, video_duration)

        clip_name = (
            f"qc_{qc_index:03d}_"
            f"{row['event_id']}_"
            f"{row['stratum']}.mp4"
        )

        clip_path = output_dir / clip_name

        clip_meta = extract_clip(
            video_path=video_path,
            clip_path=clip_path,
            clip_start_sec=clip_start,
            clip_end_sec=clip_end,
            source_fps=source_fps,
            codec=args.codec,
        )

        record = {
            "qc_index": qc_index,
            "event_id": row["event_id"],
            "source_event_index": int(row["source_event_index"]),
            "blink_start_sec": blink_start,
            "blink_end_sec": blink_end,
            "duration_sec": float(row["duration_sec"]),
            "approx_frames": int(row["approx_frames"]),
            "stratum": row["stratum"],
            "clip_start_sec": clip_start,
            "clip_end_sec": clip_end,
            "clip_path": str(clip_path),
            "source_video_fps": source_fps,
            "pre_sec": args.pre_sec,
            "post_sec": args.post_sec,
            "manual_label": "",
            "notes": "",
        }

        record.update(clip_meta)
        records.append(record)

        print(
            f"[{qc_index}/{len(sampled)}] "
            f"{row['event_id']} | "
            f"{row['stratum']} | "
            f"{row['approx_frames']} frames | "
            f"{clip_name}"
        )

    qc = pd.DataFrame(records)

    qc.to_csv(
        csv_output,
        index=False,
        encoding="utf-8-sig",
    )

    print("\nVideo metadata:")
    print(f"  fps: {meta['fps']:.3f}")
    print(f"  frame_count: {meta['frame_count']}")
    print(f"  duration_sec: {meta['duration_sec']:.3f}")

    print("\nAvailable candidate events by stratum:")
    print(
        blinks["stratum"]
        .value_counts()
        .reindex(
            [
                "2_3_frames",
                "4_6_frames",
                "7_10_frames",
                "gt_10_frames",
            ],
            fill_value=0,
        )
        .to_string()
    )

    print("\nSampled events by stratum:")
    print(
        qc["stratum"]
        .value_counts()
        .reindex(
            [
                "2_3_frames",
                "4_6_frames",
                "7_10_frames",
                "gt_10_frames",
            ],
            fill_value=0,
        )
        .to_string()
    )

    print(f"\nClips saved to: {output_dir}")
    print(f"QC CSV saved to: {csv_output}")
    print(f"Script version: {SCRIPT_VERSION}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
