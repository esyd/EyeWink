#!/usr/bin/env python
# -*- coding: utf-8 -*-

r"""
Batch fixed-window selection using actual per-video FPS from processing metadata.

Version: v0.2

This script is intended to replace the window-selection stage in the older
batch pipeline. It does not assume 25 fps.

For each matching video directory it:
1. finds one aligned segment CSV;
2. finds one processing metadata CSV;
3. reads and validates video_fps;
4. calls select_best_5min_window_v0_4.py with --processing-metadata;
5. skips or fails videos with missing prerequisites according to --missing-policy;
6. writes a batch processing log.

Example:
python batch_select_5min_windows_v0_2.py ^
  --videos-root data\pilot_videos ^
  --video-glob "pilot_*" ^
  --selector select_best_5min_window_v0_4.py
"""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd


VERSION = "v0.2"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--videos-root", required=True)
    parser.add_argument("--video-glob", default="pilot_*")
    parser.add_argument(
        "--selector",
        default="select_best_5min_window_v0_4.py",
    )
    parser.add_argument(
        "--aligned-glob",
        default=(
            "transcript_aligned_metrics_from_events_v0_6_"
            "alignment_v0_3_refined_blinks.csv"
        ),
    )
    parser.add_argument(
        "--metadata-glob",
        default="processing_metadata_full*_v0_4.csv",
    )
    parser.add_argument(
        "--output-name",
        default="transcript_aligned_metrics_selected_window_v0_4.csv",
    )
    parser.add_argument(
        "--summary-name",
        default="selected_window_summary_v0_4.csv",
    )
    parser.add_argument(
        "--candidates-name",
        default="candidate_windows_v0_4.csv",
    )
    parser.add_argument(
        "--log-output",
        default=None,
        help="Default: <videos-root>/batch_window_selection_log_v0_1.csv",
    )
    parser.add_argument(
        "--missing-policy",
        choices=["skip", "fail"],
        default="skip",
        help=(
            "How to handle a video missing the required aligned input or "
            "processing metadata. Default: skip. Use fail for strict "
            "confirmatory batch validation."
        ),
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--window-seconds", type=float, default=300.0)
    parser.add_argument("--step-seconds", type=float, default=10.0)
    parser.add_argument("--grid-origin-sec", type=float, default=0.0)
    parser.add_argument("--min-words", type=int, default=300)
    parser.add_argument(
        "--min-analyzable-coverage-pct",
        type=float,
        default=80.0,
    )
    parser.add_argument("--min-gaze-valid-pct", type=float, default=70.0)
    parser.add_argument("--max-gap-seconds", type=float, default=10.0)
    return parser.parse_args()


def read_video_fps(path: Path) -> float:
    meta = pd.read_csv(path)
    value = None

    if "video_fps" in meta.columns and len(meta):
        value = meta.iloc[0]["video_fps"]
    elif {"key", "value"}.issubset(meta.columns):
        hit = meta.loc[
            meta["key"].astype(str).str.strip().eq("video_fps"),
            "value",
        ]
        if not hit.empty:
            value = hit.iloc[0]

    fps = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
    if not np.isfinite(fps) or float(fps) <= 0:
        raise ValueError(f"Invalid or missing video_fps in {path}")
    return float(fps)


def find_input(
    directory: Path,
    pattern: str,
    label: str,
) -> tuple[Path | None, str | None]:
    matches = sorted(directory.glob(pattern))

    if len(matches) == 1:
        return matches[0], None

    if len(matches) == 0:
        return None, (
            f"Missing {label}: no file matching {pattern!r} in {directory}"
        )

    raise ValueError(
        f"Ambiguous {label}: expected exactly one file matching "
        f"{pattern!r} in {directory}; found {len(matches)}: "
        f"{[p.name for p in matches]}"
    )


def main() -> int:
    args = parse_args()

    videos_root = Path(args.videos_root)
    selector = Path(args.selector)
    log_output = (
        Path(args.log_output)
        if args.log_output
        else videos_root / "batch_window_selection_log_v0_2.csv"
    )

    if not videos_root.exists():
        raise FileNotFoundError(f"Videos root not found: {videos_root}")
    if not selector.exists():
        raise FileNotFoundError(f"Selector not found: {selector}")

    video_dirs = sorted(
        path for path in videos_root.glob(args.video_glob) if path.is_dir()
    )
    if not video_dirs:
        raise ValueError(
            f"No video directories matched {args.video_glob!r} in {videos_root}"
        )

    rows: list[dict[str, object]] = []

    for video_dir in video_dirs:
        video_id = video_dir.name
        outputs_dir = video_dir / "outputs"
        output = video_dir / args.output_name
        summary = video_dir / args.summary_name
        candidates = video_dir / args.candidates_name

        row: dict[str, object] = {
            "script_version": VERSION,
            "video_id": video_id,
            "video_dir": str(video_dir),
            "status": "",
            "missing_policy": args.missing_policy,
            "fps": "",
            "aligned_input": "",
            "processing_metadata": "",
            "selected_output": str(output),
            "summary_output": str(summary),
            "candidates_output": str(candidates),
            "message": "",
        }

        try:
            aligned, aligned_issue = find_input(
                video_dir, args.aligned_glob, "aligned input"
            )
            metadata, metadata_issue = find_input(
                outputs_dir, args.metadata_glob, "processing metadata"
            )

            missing_issues = [
                issue
                for issue in [aligned_issue, metadata_issue]
                if issue is not None
            ]

            if missing_issues:
                message = " | ".join(missing_issues)

                if args.missing_policy == "skip":
                    row["status"] = "skipped_missing_prerequisite"
                    row["message"] = message
                    rows.append(row)
                    print(f"[SKIP] {video_id}: {message}")
                    continue

                raise FileNotFoundError(message)

            assert aligned is not None
            assert metadata is not None

            fps = read_video_fps(metadata)

            row["fps"] = fps
            row["aligned_input"] = str(aligned)
            row["processing_metadata"] = str(metadata)

            if output.exists() and not args.overwrite:
                row["status"] = "skipped_output_exists"
                row["message"] = "Use --overwrite to rerun."
                rows.append(row)
                print(f"[SKIP] {video_id}: output exists")
                continue

            command = [
                sys.executable,
                str(selector),
                "--input", str(aligned),
                "--output", str(output),
                "--summary-output", str(summary),
                "--candidates-output", str(candidates),
                "--processing-metadata", str(metadata),
                "--video-id", video_id,
                "--window-seconds", str(args.window_seconds),
                "--step-seconds", str(args.step_seconds),
                "--grid-origin-sec", str(args.grid_origin_sec),
                "--min-words", str(args.min_words),
                "--min-analyzable-coverage-pct",
                str(args.min_analyzable_coverage_pct),
                "--min-gaze-valid-pct", str(args.min_gaze_valid_pct),
                "--max-gap-seconds", str(args.max_gap_seconds),
            ]

            print(f"[RUN] {video_id}: fps={fps:.6g}")
            if args.dry_run:
                print(" ".join(f'"{item}"' if " " in item else item for item in command))
                row["status"] = "dry_run"
            else:
                subprocess.run(command, check=True)
                row["status"] = "completed"

        except Exception as exc:
            row["status"] = "failed"
            row["message"] = str(exc)
            print(f"[FAIL] {video_id}: {exc}")

        rows.append(row)

    log_output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(
        log_output, index=False, encoding="utf-8-sig"
    )

    completed = sum(row["status"] == "completed" for row in rows)
    skipped_existing = sum(
        row["status"] == "skipped_output_exists" for row in rows
    )
    skipped_missing = sum(
        row["status"] == "skipped_missing_prerequisite" for row in rows
    )
    dry_run = sum(row["status"] == "dry_run" for row in rows)
    failed = sum(row["status"] == "failed" for row in rows)

    print(f"\nSaved batch log: {log_output}")
    print(f"Completed: {completed}")
    print(f"Skipped, output exists: {skipped_existing}")
    print(f"Skipped, missing prerequisite: {skipped_missing}")
    print(f"Dry run: {dry_run}")
    print(f"Failed: {failed}")

    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
