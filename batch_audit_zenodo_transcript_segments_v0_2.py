#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Batch outcome-blind transcript segmentation audit for the Zenodo corpus.

Version: v0.2

This wrapper:
- reads zenodo_recording_inventory_v0_3.csv;
- selects matched baseline recordings;
- excludes explicitly listed technical-pilot recordings;
- locates each local *_events.tsv file;
- calls src/transcript/convert_unscripted_events_to_segments_v0_6.py;
- summarizes only structural segmentation information.

It does NOT run:
- gaze extraction;
- blink detection/refinement;
- temporal-orientation coding;
- modality coding;
- hypothesis tests.

Outputs
-------
1. zenodo_transcript_segmentation_audit_v0_2.csv
2. zenodo_transcript_segmentation_issues_v0_2.csv
3. zenodo_transcript_segmentation_summary_v0_2.csv
4. Per-recording segment and metadata CSV files under segments/
"""

from __future__ import annotations

import argparse
import csv
import math
import re
import subprocess
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


VERSION = "v0.2"

RECORDING_RE = re.compile(
    r"(?:Subject|Subjcet)[_\-\s]?(?P<subject>\d+)"
    r"[_\-\s]?Take[_\-\s]?(?P<take>\d+)"
    r"(?:[_\-\s]?(?P<feature>MG|BR|LS))?",
    flags=re.IGNORECASE,
)


@dataclass(frozen=True, order=True)
class RecordingKey:
    subject_id: int
    take_id: int
    feature: str = ""

    @property
    def condition(self) -> str:
        return self.feature if self.feature else "baseline"

    @property
    def recording_id(self) -> str:
        suffix = f"_{self.feature}" if self.feature else ""
        return f"Subject_{self.subject_id}_Take{self.take_id:02d}{suffix}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Batch-run deterministic transcript segmentation for matched "
            "Zenodo recordings and create an outcome-blind audit."
        )
    )
    parser.add_argument(
        "--inventory",
        required=True,
        help="Path to zenodo_recording_inventory_v0_3.csv.",
    )
    parser.add_argument(
        "--transcript-dir",
        required=True,
        help="Root directory containing local Zenodo speech files.",
    )
    parser.add_argument(
        "--converter",
        required=True,
        help="Path to src/transcript/convert_unscripted_events_to_segments_v0_6.py.",
    )
    parser.add_argument(
        "--output-dir",
        default="data/zenodo_transcript_audit",
    )
    parser.add_argument(
        "--language",
        default="de",
    )
    parser.add_argument(
        "--condition",
        default="baseline",
        choices=["baseline", "MG", "BR", "LS", "ALL"],
    )
    parser.add_argument(
        "--pilot-recording",
        action="append",
        default=[],
        help=(
            "Recording excluded because it was used for pipeline development, "
            "e.g. Subject_1_Take04. May be supplied more than once."
        ),
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-run converter even when outputs already exist.",
    )
    return parser.parse_args()


def parse_int(value: Any) -> int | None:
    try:
        return int(float(str(value).strip()))
    except (TypeError, ValueError):
        return None


def parse_float(value: Any) -> float | None:
    try:
        number = float(str(value).strip())
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def parse_key(text: str) -> RecordingKey | None:
    normalized = str(text).replace("\\", "/")
    match = RECORDING_RE.search(normalized)
    if not match:
        return None
    return RecordingKey(
        subject_id=int(match.group("subject")),
        take_id=int(match.group("take")),
        feature=(match.group("feature") or "").upper(),
    )


def key_from_inventory(row: dict[str, str]) -> RecordingKey:
    subject_id = parse_int(row.get("subject_id"))
    take_id = parse_int(row.get("take_id"))
    if subject_id is None or take_id is None:
        raise ValueError(
            f"Invalid subject/take in inventory row: {row!r}"
        )
    feature = str(row.get("feature_code") or "").strip().upper()
    if feature.lower() == "nan":
        feature = ""
    return RecordingKey(subject_id, take_id, feature)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8-sig")
        return

    fields: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for field in row:
            if field not in seen:
                fields.append(field)
                seen.add(field)

    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def find_event_files(root: Path) -> tuple[
    dict[RecordingKey, list[Path]],
    list[dict[str, Any]],
]:
    index: dict[RecordingKey, list[Path]] = defaultdict(list)
    issues: list[dict[str, Any]] = []

    for path in root.rglob("*"):
        if not path.is_file():
            continue

        lower = path.name.lower()
        if not lower.endswith("_events.tsv"):
            continue
        if lower.endswith("_hed_events.tsv"):
            continue

        key = parse_key(path.name)
        if key is None:
            issues.append(
                {
                    "issue_type": "unparsed_events_filename",
                    "recording_id": "",
                    "path": str(path),
                    "details": "",
                }
            )
            continue

        index[key].append(path.resolve())

    return dict(index), issues


def parse_metadata(path: Path) -> dict[str, str]:
    if not path.exists() or path.stat().st_size == 0:
        return {}

    rows = read_csv(path)
    if not rows:
        return {}

    fields = set(rows[0])
    if {"key", "value"}.issubset(fields):
        return {
            str(row.get("key", "")).strip():
            str(row.get("value", "")).strip()
            for row in rows
            if str(row.get("key", "")).strip()
        }

    # Fall back to one-row wide metadata.
    if len(rows) == 1:
        return {
            str(key): str(value)
            for key, value in rows[0].items()
        }

    return {}


def detect_column(
    fieldnames: list[str],
    candidates: Iterable[str],
) -> str | None:
    lower_map = {
        field.lower(): field
        for field in fieldnames
    }
    for candidate in candidates:
        if candidate.lower() in lower_map:
            return lower_map[candidate.lower()]
    return None


def summarize_segments(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {
            "segment_count": "",
            "segment_columns": "",
            "total_segment_duration_sec": "",
            "median_segment_duration_sec": "",
            "min_segment_duration_sec": "",
            "max_segment_duration_sec": "",
            "total_segment_words": "",
            "median_words_per_segment": "",
        }

    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        rows = list(reader)
        fieldnames = reader.fieldnames or []

    duration_col = detect_column(
        fieldnames,
        (
            "duration_sec",
            "segment_duration_sec",
            "duration",
        ),
    )
    start_col = detect_column(
        fieldnames,
        (
            "t_start",
            "start_sec",
            "segment_start_sec",
            "onset",
        ),
    )
    end_col = detect_column(
        fieldnames,
        (
            "t_end",
            "end_sec",
            "segment_end_sec",
            "offset_sec",
        ),
    )
    words_col = detect_column(
        fieldnames,
        (
            "word_count",
            "n_words",
            "words",
        ),
    )

    durations: list[float] = []
    word_counts: list[float] = []

    for row in rows:
        duration = None
        if duration_col:
            duration = parse_float(row.get(duration_col))
        elif start_col and end_col:
            start = parse_float(row.get(start_col))
            end = parse_float(row.get(end_col))
            if start is not None and end is not None:
                duration = end - start

        if duration is not None and duration >= 0:
            durations.append(duration)

        if words_col:
            words = parse_float(row.get(words_col))
            if words is not None and words >= 0:
                word_counts.append(words)

    def median(values: list[float]) -> float | str:
        if not values:
            return ""
        ordered = sorted(values)
        n = len(ordered)
        mid = n // 2
        if n % 2:
            return round(ordered[mid], 6)
        return round((ordered[mid - 1] + ordered[mid]) / 2, 6)

    return {
        "segment_count": len(rows),
        "segment_columns": "|".join(fieldnames),
        "total_segment_duration_sec": (
            round(sum(durations), 6) if durations else ""
        ),
        "median_segment_duration_sec": median(durations),
        "min_segment_duration_sec": (
            round(min(durations), 6) if durations else ""
        ),
        "max_segment_duration_sec": (
            round(max(durations), 6) if durations else ""
        ),
        "total_segment_words": (
            int(sum(word_counts)) if word_counts else ""
        ),
        "median_words_per_segment": median(word_counts),
    }


def run_converter(
    python_executable: str,
    converter: Path,
    input_path: Path,
    output_path: Path,
    metadata_path: Path,
    language: str,
) -> subprocess.CompletedProcess[str]:
    command = [
        python_executable,
        str(converter),
        "--input", str(input_path),
        "--output", str(output_path),
        "--metadata-output", str(metadata_path),
        "--language", language,
    ]
    return subprocess.run(
        command,
        capture_output=True,
        text=True,
    )


def main() -> int:
    args = parse_args()

    inventory_path = Path(args.inventory).expanduser().resolve()
    transcript_root = Path(args.transcript_dir).expanduser().resolve()
    converter = Path(args.converter).expanduser().resolve()
    output_root = Path(args.output_dir).expanduser().resolve()

    if not inventory_path.exists():
        raise FileNotFoundError(f"Inventory not found: {inventory_path}")
    if not transcript_root.is_dir():
        raise NotADirectoryError(
            f"Transcript directory not found: {transcript_root}"
        )
    if not converter.exists():
        raise FileNotFoundError(f"Converter not found: {converter}")

    output_root.mkdir(parents=True, exist_ok=True)
    segments_root = output_root / "segments"
    segments_root.mkdir(parents=True, exist_ok=True)

    inventory_rows = read_csv(inventory_path)
    event_index, issues = find_event_files(transcript_root)

    pilots = {
        key
        for value in args.pilot_recording
        if (key := parse_key(value)) is not None
    }

    selected_rows: list[tuple[RecordingKey, dict[str, str]]] = []
    for row in inventory_rows:
        key = key_from_inventory(row)
        condition = str(row.get("condition") or key.condition)
        if str(row.get("matching_status")) != "matched":
            continue
        if args.condition != "ALL" and condition != args.condition:
            continue
        if key in pilots:
            continue
        selected_rows.append((key, row))

    audit_rows: list[dict[str, Any]] = []

    for index, (key, inventory_row) in enumerate(
        sorted(selected_rows, key=lambda item: item[0]),
        start=1,
    ):
        candidates = event_index.get(key, [])

        if len(candidates) != 1:
            issue_type = (
                "missing_events_tsv"
                if len(candidates) == 0
                else "ambiguous_events_tsv"
            )
            issues.append(
                {
                    "issue_type": issue_type,
                    "recording_id": key.recording_id,
                    "path": " | ".join(str(path) for path in candidates),
                    "details": f"candidate_count={len(candidates)}",
                }
            )
            audit_rows.append(
                {
                    "audit_version": VERSION,
                    "recording_id": key.recording_id,
                    "subject_id": key.subject_id,
                    "take_id": key.take_id,
                    "condition": key.condition,
                    "status": issue_type,
                    "events_tsv": "",
                    "segment_csv": "",
                    "metadata_csv": "",
                    "converter_returncode": "",
                    "converter_stdout": "",
                    "converter_stderr": "",
                    "annotation_duration_sec": inventory_row.get(
                        "annotation_duration_sec", ""
                    ),
                    "word_event_count": inventory_row.get(
                        "word_event_count", ""
                    ),
                    "pause_event_count": inventory_row.get(
                        "pause_event_count", ""
                    ),
                    "phoneme_event_count": inventory_row.get(
                        "phoneme_event_count", ""
                    ),
                    "segment_count": "",
                }
            )
            continue

        input_path = candidates[0]
        recording_dir = segments_root / key.recording_id
        recording_dir.mkdir(parents=True, exist_ok=True)

        segment_path = (
            recording_dir
            / f"{key.recording_id}_segments_v0_6.csv"
        )
        metadata_path = (
            recording_dir
            / f"{key.recording_id}_segments_v0_6_metadata.csv"
        )

        reused = (
            segment_path.exists()
            and metadata_path.exists()
            and not args.overwrite
        )

        if reused:
            result_returncode = 0
            result_stdout = "reused_existing_outputs"
            result_stderr = ""
        else:
            result = run_converter(
                python_executable=sys.executable,
                converter=converter,
                input_path=input_path,
                output_path=segment_path,
                metadata_path=metadata_path,
                language=args.language,
            )
            result_returncode = result.returncode
            result_stdout = result.stdout.strip()
            result_stderr = result.stderr.strip()

        if result_returncode != 0:
            status = "converter_failed"
            issues.append(
                {
                    "issue_type": status,
                    "recording_id": key.recording_id,
                    "path": str(input_path),
                    "details": result_stderr[-2000:],
                }
            )
            segment_summary = {
                "segment_count": "",
                "segment_columns": "",
                "total_segment_duration_sec": "",
                "median_segment_duration_sec": "",
                "min_segment_duration_sec": "",
                "max_segment_duration_sec": "",
                "total_segment_words": "",
                "median_words_per_segment": "",
            }
            metadata = {}
        else:
            status = "success_reused" if reused else "success"
            segment_summary = summarize_segments(segment_path)
            metadata = parse_metadata(metadata_path)

        audit_rows.append(
            {
                "audit_version": VERSION,
                "recording_id": key.recording_id,
                "subject_id": key.subject_id,
                "take_id": key.take_id,
                "condition": key.condition,
                "status": status,
                "events_tsv": str(input_path),
                "segment_csv": str(segment_path),
                "metadata_csv": str(metadata_path),
                "converter_returncode": result_returncode,
                "converter_stdout": result_stdout,
                "converter_stderr": result_stderr,
                "annotation_duration_sec": inventory_row.get(
                    "annotation_duration_sec", ""
                ),
                "word_event_count": inventory_row.get(
                    "word_event_count", ""
                ),
                "pause_event_count": inventory_row.get(
                    "pause_event_count", ""
                ),
                "phoneme_event_count": inventory_row.get(
                    "phoneme_event_count", ""
                ),
                **segment_summary,
                "converter_script_version": metadata.get(
                    "script_version", ""
                ),
                "converter_language_profile": metadata.get(
                    "language_profile", ""
                ),
                "initial_segment_count_metadata": metadata.get(
                    "initial_segments", ""
                ),
                "final_segment_count_metadata": metadata.get(
                    "final_segments", ""
                ),
                "merged_away_metadata": metadata.get(
                    "segments_merged_away", ""
                ),
            }
        )

        print(
            f"[{index}/{len(selected_rows)}] "
            f"{key.recording_id}: {status}; "
            f"segments={segment_summary.get('segment_count', '')}"
        )

    successful = [
        row for row in audit_rows
        if str(row.get("status", "")).startswith("success")
    ]

    segment_counts = [
        parse_int(row.get("segment_count"))
        for row in successful
    ]
    segment_counts = [
        value for value in segment_counts
        if value is not None
    ]

    subject_counts: dict[int, int] = defaultdict(int)
    subject_segments: dict[int, int] = defaultdict(int)
    for row in successful:
        subject_id = parse_int(row.get("subject_id"))
        segment_count = parse_int(row.get("segment_count"))
        if subject_id is None:
            continue
        subject_counts[subject_id] += 1
        if segment_count is not None:
            subject_segments[subject_id] += segment_count

    summary_rows: list[dict[str, Any]] = [
        {
            "audit_version": VERSION,
            "scope": "ALL",
            "subject_id": "ALL",
            "selected_recordings": len(selected_rows),
            "successful_recordings": len(successful),
            "failed_or_missing_recordings": (
                len(selected_rows) - len(successful)
            ),
            "total_segments": sum(segment_counts),
            "min_segments_per_recording": (
                min(segment_counts) if segment_counts else ""
            ),
            "median_segments_per_recording": (
                sorted(segment_counts)[len(segment_counts) // 2]
                if segment_counts else ""
            ),
            "max_segments_per_recording": (
                max(segment_counts) if segment_counts else ""
            ),
        }
    ]

    for subject_id in sorted(subject_counts):
        summary_rows.append(
            {
                "audit_version": VERSION,
                "scope": "SUBJECT",
                "subject_id": subject_id,
                "selected_recordings": sum(
                    1 for key, _ in selected_rows
                    if key.subject_id == subject_id
                ),
                "successful_recordings": subject_counts[subject_id],
                "failed_or_missing_recordings": (
                    sum(
                        1 for key, _ in selected_rows
                        if key.subject_id == subject_id
                    )
                    - subject_counts[subject_id]
                ),
                "total_segments": subject_segments[subject_id],
                "min_segments_per_recording": "",
                "median_segments_per_recording": "",
                "max_segments_per_recording": "",
            }
        )

    audit_path = (
        output_root
        / "zenodo_transcript_segmentation_audit_v0_2.csv"
    )
    issues_path = (
        output_root
        / "zenodo_transcript_segmentation_issues_v0_2.csv"
    )
    summary_path = (
        output_root
        / "zenodo_transcript_segmentation_summary_v0_2.csv"
    )

    write_csv(audit_path, audit_rows)
    write_csv(issues_path, issues)
    write_csv(summary_path, summary_rows)

    print("")
    print(f"Selected recordings: {len(selected_rows)}")
    print(f"Successful recordings: {len(successful)}")
    print(f"Total segments: {sum(segment_counts)}")
    print(f"Issues: {len(issues)}")
    print(f"Saved: {audit_path}")
    print(f"Saved: {issues_path}")
    print(f"Saved: {summary_path}")

    return 1 if len(successful) != len(selected_rows) else 0


if __name__ == "__main__":
    raise SystemExit(main())
