#!/usr/bin/env python
# -*- coding: utf-8 -*-

r"""
batch_process_pilot_videos_v0_2.py

Batch-process pilot videos using a configurable transcript input filename.

Purpose
-------
v0.1 assumed a fixed input file name:

    transcript_aligned_metrics.csv

v0.2 adds:

    --input-name

so the same batch pipeline can process merged sentence-like transcript units, e.g.:

    transcript_aligned_metrics_merged_v0_2_short.csv

This allows comparing:
- raw caption-level coding;
- sentence-like merged coding;
- different rule sets.

Example: merged v0.2 + rules v0.4
---------------------------------
python src\batch_process_pilot_videos_v0_2.py `
  --pilot-root data\pilot_videos `
  --input-name transcript_aligned_metrics_merged_v0_2_short.csv `
  --rules config\coding_rules_v0_4.yaml `
  --out-dir csv\batch_pilot_v0_5_merged_rules_v0_4 `
  --suffix v0_5_merged_rules_v0_4

Example: original behavior
--------------------------
python src\batch_process_pilot_videos_v0_2.py `
  --pilot-root data\pilot_videos `
  --input-name transcript_aligned_metrics.csv `
  --rules config\coding_rules_v0_3.yaml `
  --out-dir csv\batch_pilot_v0_5_raw_rules_v0_3 `
  --suffix v0_5_raw_rules_v0_3
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from typing import Any

import pandas as pd


SCRIPT_VERSION = "v0.2"


def run_command(cmd: list[str]) -> tuple[int, str, str]:
    """Run a subprocess and capture stdout/stderr."""
    completed = subprocess.run(
        cmd,
        text=True,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
    )
    return completed.returncode, completed.stdout, completed.stderr


def read_csv_if_exists(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    try:
        return pd.read_csv(path)
    except Exception:
        return None


def summarize_linguistic_output(video_id: str, summary_path: Path, coded_path: Path) -> dict[str, Any]:
    """Build one row for the combined batch summary."""
    row: dict[str, Any] = {"video_id": video_id, "status": "ok"}

    coded = read_csv_if_exists(coded_path)
    summary = read_csv_if_exists(summary_path)

    if coded is None:
        row["status"] = "missing_coded_output"
        return row

    row["n_segments"] = int(len(coded))

    if "needs_review" in coded.columns:
        needs = coded["needs_review"]
        if needs.dtype == bool:
            n_needs = int(needs.sum())
        else:
            n_needs = int(needs.astype(str).str.lower().isin(["true", "1", "yes"]).sum())
        row["n_needs_review"] = n_needs
        row["needs_review_pct"] = round(n_needs / len(coded) * 100, 2) if len(coded) else 0.0

    if "temporal_orientation_pred" in coded.columns:
        counts = coded["temporal_orientation_pred"].value_counts(dropna=False).to_dict()
        for key, val in counts.items():
            row[f"temporal_{key}_n"] = int(val)

    if "modality_pred" in coded.columns:
        counts = coded["modality_pred"].value_counts(dropna=False).to_dict()
        for key, val in counts.items():
            row[f"modality_{key}_n"] = int(val)

    for col in [
        "gaze_ny_mean",
        "gaze_nx_mean",
        "blink_count",
        "valid_gaze_pct",
        "merged_word_count",
        "merged_duration_sec",
        "n_source_segments",
    ]:
        if col in coded.columns:
            numeric = pd.to_numeric(coded[col], errors="coerce")
            row[f"median_{col}"] = numeric.median()
            row[f"mean_{col}"] = numeric.mean()

    if summary is not None and "metric" in summary.columns and "value" in summary.columns:
        # Preserve compact key metrics from classifier summary where possible.
        for metric in [
            "rows",
            "needs_review_count",
            "needs_review_pct",
            "matched_rules_n_all:mean",
            "matched_rules_n_all:median",
        ]:
            vals = summary.loc[summary["metric"] == metric, "value"]
            if len(vals):
                row[f"classifier_{metric}"] = vals.iloc[0]

    return row


def collect_stats_outputs(video_id: str, stats_confirmatory_path: Path, stats_exploratory_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    confirmatory = read_csv_if_exists(stats_confirmatory_path)
    exploratory = read_csv_if_exists(stats_exploratory_path)

    if confirmatory is None:
        confirmatory = pd.DataFrame()
    if exploratory is None:
        exploratory = pd.DataFrame()

    if not confirmatory.empty:
        confirmatory.insert(0, "video_id", video_id)
    if not exploratory.empty:
        exploratory.insert(0, "video_id", video_id)

    return confirmatory, exploratory


def discover_pilot_dirs(pilot_root: Path, include: list[str] | None = None) -> list[Path]:
    if include:
        return [pilot_root / name for name in include]

    return sorted(
        [p for p in pilot_root.iterdir() if p.is_dir() and p.name.startswith("pilot_")]
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Batch process pilot transcript files with configurable input name.")
    parser.add_argument("--pilot-root", required=True, help="Root folder containing pilot_XXX folders.")
    parser.add_argument("--input-name", default="transcript_aligned_metrics.csv", help="Transcript input filename inside each pilot folder.")
    parser.add_argument("--rules", required=True, help="Coding rules YAML.")
    parser.add_argument("--out-dir", required=True, help="Output directory for combined batch CSVs.")
    parser.add_argument("--suffix", required=True, help="Suffix used for per-pilot and combined outputs.")
    parser.add_argument("--classifier-script", default="src/transcript/transcript_classifier_v0_3.py", help="Classifier script path.")
    parser.add_argument("--stats-script", default="src/transcript/stats_linguistic_features_v0_3.py", help="Stats script path.")
    parser.add_argument("--include", nargs="*", default=None, help="Optional pilot IDs to include, e.g. pilot_000 pilot_004.")
    parser.add_argument("--skip-stats", action="store_true", help="Run classifier only, skip stats script.")
    parser.add_argument("--no-add-gaze-majority", action="store_true", help="Do not pass --add-gaze-majority to classifier.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    pilot_root = Path(args.pilot_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rules_path = Path(args.rules)
    classifier_script = Path(args.classifier_script)
    stats_script = Path(args.stats_script)

    if not pilot_root.exists():
        raise FileNotFoundError(f"Missing pilot root: {pilot_root}")
    if not rules_path.exists():
        raise FileNotFoundError(f"Missing rules file: {rules_path}")
    if not classifier_script.exists():
        raise FileNotFoundError(f"Missing classifier script: {classifier_script}")
    if not args.skip_stats and not stats_script.exists():
        raise FileNotFoundError(f"Missing stats script: {stats_script}")

    pilot_dirs = discover_pilot_dirs(pilot_root, args.include)

    processing_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    all_features: list[pd.DataFrame] = []
    all_confirmatory: list[pd.DataFrame] = []
    all_exploratory: list[pd.DataFrame] = []

    for pilot_dir in pilot_dirs:
        video_id = pilot_dir.name
        print("\n" + "=" * 80)
        print(f"Processing {video_id}")

        input_path = pilot_dir / args.input_name
        outputs_dir = pilot_dir / "outputs"
        outputs_dir.mkdir(parents=True, exist_ok=True)

        coded_path = outputs_dir / f"transcript_aligned_metrics_with_linguistic_features_{args.suffix}.csv"
        review_path = outputs_dir / f"segments_for_review_{args.suffix}.csv"
        summary_path = outputs_dir / f"linguistic_features_summary_{args.suffix}.csv"

        processing_row: dict[str, Any] = {
            "video_id": video_id,
            "input_file": str(input_path),
            "rules_file": str(rules_path),
            "coded_output": str(coded_path),
            "review_output": str(review_path),
            "summary_output": str(summary_path),
            "status": "",
            "classifier_returncode": None,
            "stats_returncode": None,
        }

        if not input_path.exists():
            print(f"Missing input file: {input_path}")
            processing_row["status"] = "missing_input"
            processing_rows.append(processing_row)
            continue

        classifier_cmd = [
            sys.executable,
            str(classifier_script),
            "--input",
            str(input_path),
            "--rules",
            str(rules_path),
            "--output",
            str(coded_path),
            "--review-output",
            str(review_path),
            "--summary-output",
            str(summary_path),
            "--video-id",
            video_id,
        ]

        if not args.no_add_gaze_majority:
            classifier_cmd.append("--add-gaze-majority")

        print("\n" + " ".join(classifier_cmd))
        rc, stdout, stderr = run_command(classifier_cmd)
        processing_row["classifier_returncode"] = rc
        processing_row["classifier_stdout"] = stdout
        processing_row["classifier_stderr"] = stderr

        if stdout:
            print(stdout)
        if stderr:
            print(stderr)

        if rc != 0:
            processing_row["status"] = "classifier_failed"
            processing_rows.append(processing_row)
            continue

        stats_confirmatory_path = outputs_dir / f"stats_confirmatory_categories_{video_id}_{args.suffix}.csv"
        stats_exploratory_path = outputs_dir / f"stats_exploratory_marker_scores_{video_id}_{args.suffix}.csv"

        if not args.skip_stats:
            stats_cmd = [
                sys.executable,
                str(stats_script),
                "--input",
                str(coded_path),
                "--out-dir",
                str(outputs_dir),
                "--suffix",
                f"{video_id}_{args.suffix}",
            ]

            print("\n" + " ".join(stats_cmd))
            rc_stats, stdout_stats, stderr_stats = run_command(stats_cmd)
            processing_row["stats_returncode"] = rc_stats
            processing_row["stats_stdout"] = stdout_stats
            processing_row["stats_stderr"] = stderr_stats

            if stdout_stats:
                print(stdout_stats)
            if stderr_stats:
                print(stderr_stats)

            if rc_stats != 0:
                processing_row["status"] = "stats_failed"
            else:
                processing_row["status"] = "ok"
        else:
            processing_row["status"] = "ok"

        processing_rows.append(processing_row)

        summary_rows.append(summarize_linguistic_output(video_id, summary_path, coded_path))

        features = read_csv_if_exists(coded_path)
        if features is not None:
            if "video_id" not in features.columns:
                features.insert(0, "video_id", video_id)
            all_features.append(features)

        if not args.skip_stats:
            confirmatory, exploratory = collect_stats_outputs(video_id, stats_confirmatory_path, stats_exploratory_path)
            if not confirmatory.empty:
                all_confirmatory.append(confirmatory)
            if not exploratory.empty:
                all_exploratory.append(exploratory)

    processing_df = pd.DataFrame(processing_rows)
    summary_df = pd.DataFrame(summary_rows)

    processing_out = out_dir / "batch_pilot_processing_log_v0_2.csv"
    summary_out = out_dir / f"batch_pilot_linguistic_summary_{args.suffix}.csv"
    review_summary_out = out_dir / f"batch_pilot_needs_review_summary_{args.suffix}.csv"
    features_out = out_dir / f"batch_pilot_linguistic_features_{args.suffix}.csv"
    confirmatory_out = out_dir / f"batch_pilot_stats_confirmatory_categories_{args.suffix}.csv"
    exploratory_out = out_dir / f"batch_pilot_stats_exploratory_marker_scores_{args.suffix}.csv"

    processing_df.to_csv(processing_out, index=False, encoding="utf-8-sig")
    summary_df.to_csv(summary_out, index=False, encoding="utf-8-sig")

    if not summary_df.empty and {"video_id", "n_segments", "n_needs_review", "needs_review_pct"}.issubset(summary_df.columns):
        summary_df[["video_id", "n_segments", "n_needs_review", "needs_review_pct"]].to_csv(
            review_summary_out, index=False, encoding="utf-8-sig"
        )
    else:
        pd.DataFrame().to_csv(review_summary_out, index=False, encoding="utf-8-sig")

    if all_features:
        pd.concat(all_features, ignore_index=True).to_csv(features_out, index=False, encoding="utf-8-sig")
    else:
        pd.DataFrame().to_csv(features_out, index=False, encoding="utf-8-sig")

    if all_confirmatory:
        pd.concat(all_confirmatory, ignore_index=True).to_csv(confirmatory_out, index=False, encoding="utf-8-sig")
    else:
        pd.DataFrame().to_csv(confirmatory_out, index=False, encoding="utf-8-sig")

    if all_exploratory:
        pd.concat(all_exploratory, ignore_index=True).to_csv(exploratory_out, index=False, encoding="utf-8-sig")
    else:
        pd.DataFrame().to_csv(exploratory_out, index=False, encoding="utf-8-sig")

    print("\nSaved:", processing_out)
    print("Saved:", summary_out)
    print("Saved:", review_summary_out)
    print("Saved:", features_out)
    print("Saved:", confirmatory_out)
    print("Saved:", exploratory_out)
    print("\nBatch processing complete.")
    print(f"Script version: {SCRIPT_VERSION}")


if __name__ == "__main__":
    main()
