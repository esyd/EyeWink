#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Batch processing for pilot videos, v0.1.

This script runs the existing v0.3 transcript classifier and statistics scripts
for all pilot folders inside data/pilot_videos/.

Expected folder structure:

data/
└── pilot_videos/
    ├── pilot_000/
    │   └── transcript_aligned_metrics.csv
    ├── pilot_001/
    │   └── transcript_aligned_metrics.csv
    └── pilot_002/
        └── transcript_aligned_metrics.csv

For each pilot folder, outputs are saved to:

data/pilot_videos/pilot_XXX/outputs/

Batch-level summaries are saved to:

csv/batch_pilot_v0_1/
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run v0.3 linguistic-feature and statistics pipeline for pilot videos."
    )

    parser.add_argument(
        "--pilot-root",
        default="data/pilot_videos",
        help="Root folder containing pilot_XXX folders.",
    )

    parser.add_argument(
        "--rules",
        default="config/coding_rules_v0_2.yaml",
        help="Path to coding rules YAML file.",
    )

    parser.add_argument(
        "--out-dir",
        default="csv/batch_pilot_v0_1",
        help="Folder for combined batch outputs.",
    )

    parser.add_argument(
        "--suffix",
        default="v0_3",
        help="Suffix used in output filenames.",
    )

    parser.add_argument(
        "--classifier-script",
        default="src/transcript_classifier_v0_3.py",
        help="Path to transcript classifier script.",
    )

    parser.add_argument(
        "--stats-script",
        default="src/stats_linguistic_features_v0_3.py",
        help="Path to statistics script.",
    )

    parser.add_argument(
        "--input-name",
        default="transcript_aligned_metrics.csv",
        help="Input CSV filename expected inside each pilot folder.",
    )

    parser.add_argument(
        "--include-reviewed",
        action="store_true",
        help="Pass --include-reviewed to stats script.",
    )

    parser.add_argument(
        "--min-confidence",
        type=float,
        default=None,
        help="Optional minimum confidence passed to stats script.",
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print commands without executing them.",
    )

    return parser.parse_args()


def run_command(cmd: List[str], dry_run: bool = False) -> subprocess.CompletedProcess:
    print("\n" + " ".join(cmd))
    if dry_run:
        return subprocess.CompletedProcess(cmd, returncode=0, stdout="", stderr="")

    return subprocess.run(
        cmd,
        text=True,
        capture_output=True,
        check=False,
    )


def ensure_exists(path: Path, label: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"{label} not found: {path}")


def count_bool_true(series: pd.Series) -> int:
    return int(series.astype(str).str.lower().isin(["true", "1", "yes"]).sum())


def summarize_linguistic_output(path: Path, video_id: str) -> Dict[str, object]:
    df = pd.read_csv(path)

    summary: Dict[str, object] = {
        "video_id": video_id,
        "n_segments": len(df),
        "status": "ok",
    }

    if "needs_review" in df.columns:
        n_needs = count_bool_true(df["needs_review"])
        summary["n_needs_review"] = n_needs
        summary["needs_review_pct"] = round((n_needs / len(df)) * 100, 2) if len(df) else None
    else:
        summary["n_needs_review"] = None
        summary["needs_review_pct"] = None

    if "temporal_orientation_pred" in df.columns:
        vc = df["temporal_orientation_pred"].value_counts(dropna=False)
        for key in ["past", "present_general", "future_normative", "mixed_unclear"]:
            summary[f"temporal_{key}_n"] = int(vc.get(key, 0))

    if "modality_pred" in df.columns:
        vc = df["modality_pred"].value_counts(dropna=False)
        for key in ["real_events", "assumptions_recommendations", "mixed_unclear"]:
            summary[f"modality_{key}_n"] = int(vc.get(key, 0))

    for col in ["gaze_ny_mean", "blink_count", "gaze_nx_mean"]:
        if col in df.columns:
            summary[f"median_{col}"] = df[col].median()
            summary[f"mean_{col}"] = df[col].mean()

    return summary


def read_optional_csv(path: Path, video_id: str) -> Optional[pd.DataFrame]:
    if not path.exists():
        return None
    df = pd.read_csv(path)
    if "video_id" not in df.columns:
        df.insert(0, "video_id", video_id)
    return df


def main() -> int:
    args = parse_args()

    project_root = Path(".").resolve()
    pilot_root = Path(args.pilot_root)
    rules_path = Path(args.rules)
    out_dir = Path(args.out_dir)
    classifier_script = Path(args.classifier_script)
    stats_script = Path(args.stats_script)

    ensure_exists(pilot_root, "Pilot root")
    ensure_exists(rules_path, "Rules file")
    ensure_exists(classifier_script, "Classifier script")
    ensure_exists(stats_script, "Stats script")

    out_dir.mkdir(parents=True, exist_ok=True)

    pilot_dirs = sorted(
        p for p in pilot_root.iterdir()
        if p.is_dir() and p.name.startswith("pilot_")
    )

    if not pilot_dirs:
        print(f"No pilot folders found in: {pilot_root}")
        return 1

    processing_log: List[Dict[str, object]] = []
    summaries: List[Dict[str, object]] = []
    all_features: List[pd.DataFrame] = []
    all_confirmatory: List[pd.DataFrame] = []
    all_exploratory: List[pd.DataFrame] = []

    for pilot_dir in pilot_dirs:
        video_id = pilot_dir.name
        input_file = pilot_dir / args.input_name
        video_out = pilot_dir / "outputs"
        video_out.mkdir(parents=True, exist_ok=True)

        feature_output = video_out / f"transcript_aligned_metrics_with_linguistic_features_{args.suffix}.csv"
        review_output = video_out / f"segments_for_review_{args.suffix}.csv"
        linguistic_summary_output = video_out / f"linguistic_features_summary_{args.suffix}.csv"

        stats_suffix = f"{video_id}_{args.suffix}"

        log_row: Dict[str, object] = {
            "video_id": video_id,
            "input_file": str(input_file),
            "output_dir": str(video_out),
            "status": None,
            "error_message": "",
            "processed_at": datetime.now().isoformat(timespec="seconds"),
        }

        print("\n" + "=" * 80)
        print(f"Processing {video_id}")

        if not input_file.exists():
            msg = f"Missing input file: {input_file}"
            print(msg)
            log_row["status"] = "missing_input"
            log_row["error_message"] = msg
            processing_log.append(log_row)
            continue

        classifier_cmd = [
            sys.executable,
            str(classifier_script),
            "--input",
            str(input_file),
            "--rules",
            str(rules_path),
            "--output",
            str(feature_output),
            "--review-output",
            str(review_output),
            "--summary-output",
            str(linguistic_summary_output),
            "--video-id",
            video_id,
            "--add-gaze-majority",
        ]

        classifier_result = run_command(classifier_cmd, dry_run=args.dry_run)

        if classifier_result.returncode != 0:
            log_row["status"] = "classifier_failed"
            log_row["error_message"] = classifier_result.stderr[-2000:]
            print(classifier_result.stdout)
            print(classifier_result.stderr)
            processing_log.append(log_row)
            continue

        print(classifier_result.stdout)
        if classifier_result.stderr:
            print(classifier_result.stderr)

        stats_cmd = [
            sys.executable,
            str(stats_script),
            "--input",
            str(feature_output),
            "--out-dir",
            str(video_out),
            "--suffix",
            stats_suffix,
        ]

        if args.include_reviewed:
            stats_cmd.append("--include-reviewed")

        if args.min_confidence is not None:
            stats_cmd.extend(["--min-confidence", str(args.min_confidence)])

        stats_result = run_command(stats_cmd, dry_run=args.dry_run)

        if stats_result.returncode != 0:
            log_row["status"] = "stats_failed"
            log_row["error_message"] = stats_result.stderr[-2000:]
            print(stats_result.stdout)
            print(stats_result.stderr)
            processing_log.append(log_row)
            continue

        print(stats_result.stdout)
        if stats_result.stderr:
            print(stats_result.stderr)

        try:
            summary_row = summarize_linguistic_output(feature_output, video_id)
            summaries.append(summary_row)

            features_df = pd.read_csv(feature_output)
            if "video_id" not in features_df.columns:
                features_df.insert(0, "video_id", video_id)
            all_features.append(features_df)

            confirmatory_file = video_out / f"stats_confirmatory_categories_{stats_suffix}.csv"
            exploratory_file = video_out / f"stats_exploratory_marker_scores_{stats_suffix}.csv"

            confirmatory_df = read_optional_csv(confirmatory_file, video_id)
            exploratory_df = read_optional_csv(exploratory_file, video_id)

            if confirmatory_df is not None:
                all_confirmatory.append(confirmatory_df)
            if exploratory_df is not None:
                all_exploratory.append(exploratory_df)

            log_row.update(summary_row)
            log_row["status"] = "ok"

        except Exception as exc:
            log_row["status"] = "postprocess_failed"
            log_row["error_message"] = repr(exc)

        processing_log.append(log_row)

    log_df = pd.DataFrame(processing_log)
    log_path = out_dir / "batch_pilot_processing_log_v0_1.csv"
    log_df.to_csv(log_path, index=False, encoding="utf-8")
    print(f"\nSaved: {log_path}")

    if summaries:
        summary_df = pd.DataFrame(summaries)
        summary_path = out_dir / f"batch_pilot_linguistic_summary_{args.suffix}.csv"
        summary_df.to_csv(summary_path, index=False, encoding="utf-8")
        print(f"Saved: {summary_path}")

        needs_cols = [
            c for c in [
                "video_id",
                "n_segments",
                "n_needs_review",
                "needs_review_pct",
                "temporal_mixed_unclear_n",
                "modality_mixed_unclear_n",
            ]
            if c in summary_df.columns
        ]
        needs_path = out_dir / f"batch_pilot_needs_review_summary_{args.suffix}.csv"
        summary_df[needs_cols].to_csv(needs_path, index=False, encoding="utf-8")
        print(f"Saved: {needs_path}")

    if all_features:
        features_all = pd.concat(all_features, ignore_index=True)
        features_path = out_dir / f"batch_pilot_linguistic_features_{args.suffix}.csv"
        features_all.to_csv(features_path, index=False, encoding="utf-8")
        print(f"Saved: {features_path}")

    if all_confirmatory:
        confirmatory_all = pd.concat(all_confirmatory, ignore_index=True)
        confirmatory_path = out_dir / f"batch_pilot_stats_confirmatory_categories_{args.suffix}.csv"
        confirmatory_all.to_csv(confirmatory_path, index=False, encoding="utf-8")
        print(f"Saved: {confirmatory_path}")

    if all_exploratory:
        exploratory_all = pd.concat(all_exploratory, ignore_index=True)
        exploratory_path = out_dir / f"batch_pilot_stats_exploratory_marker_scores_{args.suffix}.csv"
        exploratory_all.to_csv(exploratory_path, index=False, encoding="utf-8")
        print(f"Saved: {exploratory_path}")

    print("\nBatch processing complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
