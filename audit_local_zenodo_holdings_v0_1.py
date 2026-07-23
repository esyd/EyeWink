#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Audit locally downloaded Zenodo audiovisual recordings and transcript/
annotation files against zenodo_recording_inventory_v0_3.csv.

Version: v0.1

The script does not modify or download any dataset files.

Outputs
-------
1. zenodo_local_holdings_v0_1.csv
2. zenodo_missing_videos_v0_1.csv
3. zenodo_unrecognized_local_files_v0_1.csv
4. zenodo_duplicate_local_matches_v0_1.csv
5. zenodo_local_audit_summary_v0_1.csv
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import math
import re
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


VERSION = "v0.1"

VIDEO_EXTENSIONS = {
    ".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"
}
TEXT_EXTENSIONS = {
    ".txt", ".tsv", ".csv", ".json", ".srt", ".vtt", ".textgrid"
}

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


@dataclass(frozen=True)
class LocalFile:
    path: Path
    root: Path
    relative_path: str
    size_bytes: int
    extension: str
    file_kind: str
    key: RecordingKey | None
    parse_note: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Audit local Zenodo video and transcript holdings against an "
            "inventory CSV."
        )
    )
    parser.add_argument(
        "--inventory",
        required=True,
        help="Path to zenodo_recording_inventory_v0_3.csv.",
    )
    parser.add_argument(
        "--video-dir",
        action="append",
        default=[],
        help=(
            "Root directory containing downloaded videos. May be supplied "
            "more than once."
        ),
    )
    parser.add_argument(
        "--transcript-dir",
        action="append",
        default=[],
        help=(
            "Root directory containing transcripts or annotation files. "
            "May be supplied more than once."
        ),
    )
    parser.add_argument(
        "--output-dir",
        default="data/zenodo_local_audit",
    )
    parser.add_argument(
        "--pilot-recording",
        action="append",
        default=[],
        help=(
            "Recording used in technical pilot work, e.g. "
            "Subject_1_Take04. May be supplied more than once."
        ),
    )
    parser.add_argument(
        "--verify-md5",
        action="store_true",
        help=(
            "Calculate MD5 for exact matched videos. This can take substantial "
            "time for large files."
        ),
    )
    parser.add_argument(
        "--minimum-duration-sec",
        type=float,
        default=180.0,
        help=(
            "Duration threshold used only for audit eligibility summaries. "
            "Default: 180 seconds."
        ),
    )
    parser.add_argument(
        "--primary-condition",
        default="baseline",
        choices=["baseline", "ALL", "MG", "BR", "LS"],
        help=(
            "Condition used only for the provisional eligibility summary. "
            "Default: baseline."
        ),
    )
    return parser.parse_args()


def normalize_bool(value: Any) -> bool | None:
    text = str(value or "").strip().lower()
    if text in {"true", "1", "yes"}:
        return True
    if text in {"false", "0", "no"}:
        return False
    return None


def parse_int(value: Any) -> int | None:
    try:
        return int(float(str(value).strip()))
    except (TypeError, ValueError):
        return None


def parse_float(value: Any) -> float | None:
    try:
        result = float(str(value).strip())
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def parse_recording_key(text: str) -> tuple[RecordingKey | None, str]:
    normalized = str(text).replace("\\", "/")
    match = RECORDING_RE.search(normalized)
    if not match:
        return None, "recording_id_not_found"

    feature = (match.group("feature") or "").upper()
    key = RecordingKey(
        subject_id=int(match.group("subject")),
        take_id=int(match.group("take")),
        feature=feature,
    )

    note = ""
    if "subjcet" in normalized.lower():
        note = "recognized_dataset_typo:Subjcet"
    return key, note


def key_from_inventory_row(row: dict[str, str]) -> RecordingKey:
    subject_id = parse_int(row.get("subject_id"))
    take_id = parse_int(row.get("take_id"))
    if subject_id is None or take_id is None:
        raise ValueError(
            "Inventory row has invalid subject_id/take_id: "
            f"{row.get('recording_id')!r}"
        )

    feature = str(row.get("feature_code") or "").strip().upper()
    if feature.lower() == "nan":
        feature = ""

    return RecordingKey(subject_id, take_id, feature)


def load_inventory(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"Inventory not found: {path}")

    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        rows = list(reader)

    required = {
        "recording_id",
        "subject_id",
        "take_id",
        "condition",
        "video_filename",
        "video_size_bytes",
        "video_checksum",
        "video_download_url",
        "annotation_event_file",
        "annotation_duration_sec",
        "matching_status",
    }
    missing = sorted(required.difference(reader.fieldnames or []))
    if missing:
        raise ValueError(
            "Inventory CSV is missing required columns: "
            + ", ".join(missing)
        )
    return rows


def resolve_roots(values: Iterable[str], label: str) -> list[Path]:
    roots: list[Path] = []
    for value in values:
        root = Path(value).expanduser().resolve()
        if not root.exists():
            raise FileNotFoundError(f"{label} directory not found: {root}")
        if not root.is_dir():
            raise NotADirectoryError(f"{label} is not a directory: {root}")
        roots.append(root)
    return roots


def classify_extension(path: Path) -> str:
    extension = path.suffix.lower()
    if extension in VIDEO_EXTENSIONS:
        return "video"
    if extension in TEXT_EXTENSIONS:
        return "transcript_or_annotation"
    return "other"


def scan_roots(
    roots: list[Path],
    allowed_kinds: set[str],
) -> list[LocalFile]:
    result: list[LocalFile] = []
    seen_absolute: set[Path] = set()

    for root in roots:
        for path in root.rglob("*"):
            if not path.is_file():
                continue

            resolved = path.resolve()
            if resolved in seen_absolute:
                continue
            seen_absolute.add(resolved)

            file_kind = classify_extension(path)
            if file_kind not in allowed_kinds:
                continue

            relative = str(path.relative_to(root))
            key, parse_note = parse_recording_key(relative)

            try:
                size_bytes = path.stat().st_size
            except OSError:
                size_bytes = -1

            result.append(
                LocalFile(
                    path=resolved,
                    root=root,
                    relative_path=relative,
                    size_bytes=size_bytes,
                    extension=path.suffix.lower(),
                    file_kind=file_kind,
                    key=key,
                    parse_note=parse_note,
                )
            )

    return sorted(result, key=lambda item: str(item.path).lower())


def md5_file(path: Path, chunk_size: int = 4 * 1024 * 1024) -> str:
    digest = hashlib.md5()
    with path.open("rb") as stream:
        while True:
            chunk = stream.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def normalized_inventory_checksum(value: Any) -> str:
    text = str(value or "").strip().lower()
    if ":" in text:
        _, text = text.split(":", 1)
    return text


def choose_primary_match(
    candidates: list[LocalFile],
    expected_filename: str,
    expected_size: int | None,
) -> tuple[LocalFile | None, str]:
    if not candidates:
        return None, "missing"

    exact_name = [
        item
        for item in candidates
        if item.path.name.lower() == expected_filename.lower()
    ]

    if len(exact_name) == 1:
        return exact_name[0], "exact_filename"

    if len(exact_name) > 1 and expected_size is not None:
        exact_size = [
            item for item in exact_name
            if item.size_bytes == expected_size
        ]
        if len(exact_size) == 1:
            return exact_size[0], "exact_filename_and_size"

    if len(candidates) == 1:
        return candidates[0], "recording_id"

    if expected_size is not None:
        size_matches = [
            item for item in candidates
            if item.size_bytes == expected_size
        ]
        if len(size_matches) == 1:
            return size_matches[0], "recording_id_and_size"

    return None, "ambiguous_multiple_matches"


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


def pilot_keys(values: Iterable[str]) -> set[RecordingKey]:
    result: set[RecordingKey] = set()
    for value in values:
        key, _ = parse_recording_key(value)
        if key is None:
            raise ValueError(
                f"Invalid --pilot-recording value: {value!r}"
            )
        result.add(key)
    return result


def main() -> int:
    args = parse_args()

    if args.minimum_duration_sec <= 0:
        raise ValueError("--minimum-duration-sec must be positive.")

    if not args.video_dir and not args.transcript_dir:
        raise ValueError(
            "Supply at least one --video-dir or --transcript-dir."
        )

    inventory_path = Path(args.inventory).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    inventory_rows = load_inventory(inventory_path)
    videos = scan_roots(
        resolve_roots(args.video_dir, "Video"),
        {"video"},
    )
    transcripts = scan_roots(
        resolve_roots(args.transcript_dir, "Transcript"),
        {"transcript_or_annotation"},
    )

    videos_by_key: dict[RecordingKey, list[LocalFile]] = defaultdict(list)
    transcripts_by_key: dict[RecordingKey, list[LocalFile]] = defaultdict(list)

    for item in videos:
        if item.key is not None:
            videos_by_key[item.key].append(item)

    for item in transcripts:
        if item.key is not None:
            transcripts_by_key[item.key].append(item)

    pilots = pilot_keys(args.pilot_recording)

    holdings: list[dict[str, Any]] = []
    missing_videos: list[dict[str, Any]] = []
    duplicate_matches: list[dict[str, Any]] = []
    recognized_local_paths: set[Path] = set()
    inventory_keys: set[RecordingKey] = set()

    for source_row in inventory_rows:
        key = key_from_inventory_row(source_row)
        inventory_keys.add(key)

        expected_video_filename = str(
            source_row.get("video_filename") or ""
        ).strip()
        expected_video_size = parse_int(
            source_row.get("video_size_bytes")
        )
        expected_md5 = normalized_inventory_checksum(
            source_row.get("video_checksum")
        )

        video_candidates = videos_by_key.get(key, [])
        transcript_candidates = transcripts_by_key.get(key, [])

        selected_video, video_match_method = choose_primary_match(
            video_candidates,
            expected_video_filename,
            expected_video_size,
        )

        if selected_video is not None:
            recognized_local_paths.add(selected_video.path)

        for item in transcript_candidates:
            recognized_local_paths.add(item.path)

        local_video_exists = selected_video is not None
        local_video_size = (
            selected_video.size_bytes
            if selected_video is not None
            else None
        )
        size_matches_inventory = (
            local_video_exists
            and expected_video_size is not None
            and local_video_size == expected_video_size
        )

        md5_status = "not_requested"
        local_md5 = ""
        if args.verify_md5 and selected_video is not None:
            local_md5 = md5_file(selected_video.path)
            if expected_md5:
                md5_status = (
                    "match" if local_md5 == expected_md5 else "mismatch"
                )
            else:
                md5_status = "inventory_checksum_missing"

        duration_sec = parse_float(
            source_row.get("annotation_duration_sec")
        )
        condition = str(source_row.get("condition") or key.condition)
        pilot_status = (
            "technical_pilot" if key in pilots else "not_marked"
        )

        eligible_by_metadata = (
            str(source_row.get("matching_status")) == "matched"
            and duration_sec is not None
            and duration_sec >= args.minimum_duration_sec
            and (
                args.primary_condition == "ALL"
                or condition == args.primary_condition
            )
            and key not in pilots
        )

        eligible_and_local = eligible_by_metadata and local_video_exists

        row = {
            "audit_version": VERSION,
            "recording_id": key.recording_id,
            "subject_id": key.subject_id,
            "take_id": key.take_id,
            "condition": condition,
            "pilot_status": pilot_status,
            "inventory_matching_status": source_row.get(
                "matching_status", ""
            ),
            "annotation_duration_sec": (
                duration_sec if duration_sec is not None else ""
            ),
            "minimum_duration_sec": args.minimum_duration_sec,
            "primary_condition": args.primary_condition,
            "eligible_by_inventory_metadata": eligible_by_metadata,
            "eligible_and_local": eligible_and_local,
            "expected_video_filename": expected_video_filename,
            "expected_video_size_bytes": (
                expected_video_size
                if expected_video_size is not None
                else ""
            ),
            "local_video_exists": local_video_exists,
            "local_video_path": (
                str(selected_video.path)
                if selected_video is not None
                else ""
            ),
            "local_video_relative_path": (
                selected_video.relative_path
                if selected_video is not None
                else ""
            ),
            "local_video_size_bytes": (
                local_video_size if local_video_size is not None else ""
            ),
            "video_size_matches_inventory": (
                size_matches_inventory if local_video_exists else ""
            ),
            "video_match_method": video_match_method,
            "video_candidate_count": len(video_candidates),
            "md5_status": md5_status,
            "local_md5": local_md5,
            "expected_md5": expected_md5,
            "local_transcript_or_annotation_exists": (
                len(transcript_candidates) > 0
            ),
            "local_transcript_or_annotation_count": len(
                transcript_candidates
            ),
            "local_transcript_or_annotation_paths": " | ".join(
                str(item.path) for item in transcript_candidates
            ),
            "inventory_annotation_event_file": source_row.get(
                "annotation_event_file", ""
            ),
            "video_download_url": source_row.get(
                "video_download_url", ""
            ),
        }
        holdings.append(row)

        if expected_video_filename and not local_video_exists:
            missing_videos.append(
                {
                    "recording_id": key.recording_id,
                    "subject_id": key.subject_id,
                    "take_id": key.take_id,
                    "condition": condition,
                    "eligible_by_inventory_metadata": (
                        eligible_by_metadata
                    ),
                    "expected_video_filename": expected_video_filename,
                    "expected_video_size_bytes": (
                        expected_video_size
                        if expected_video_size is not None
                        else ""
                    ),
                    "video_download_url": source_row.get(
                        "video_download_url", ""
                    ),
                    "video_match_method": video_match_method,
                }
            )

        if len(video_candidates) > 1:
            for candidate in video_candidates:
                duplicate_matches.append(
                    {
                        "recording_id": key.recording_id,
                        "file_kind": "video",
                        "candidate_path": str(candidate.path),
                        "candidate_size_bytes": candidate.size_bytes,
                        "selected": (
                            selected_video is not None
                            and candidate.path == selected_video.path
                        ),
                    }
                )

        if len(transcript_candidates) > 1:
            for candidate in transcript_candidates:
                duplicate_matches.append(
                    {
                        "recording_id": key.recording_id,
                        "file_kind": "transcript_or_annotation",
                        "candidate_path": str(candidate.path),
                        "candidate_size_bytes": candidate.size_bytes,
                        "selected": "",
                    }
                )

    unrecognized: list[dict[str, Any]] = []

    for item in videos + transcripts:
        reason = ""
        if item.key is None:
            reason = item.parse_note
        elif item.key not in inventory_keys:
            reason = "recording_id_not_in_inventory"
        elif item.path not in recognized_local_paths:
            reason = "additional_or_ambiguous_match"
        else:
            continue

        unrecognized.append(
            {
                "file_kind": item.file_kind,
                "absolute_path": str(item.path),
                "root": str(item.root),
                "relative_path": item.relative_path,
                "size_bytes": item.size_bytes,
                "extension": item.extension,
                "parsed_recording_id": (
                    item.key.recording_id if item.key is not None else ""
                ),
                "reason": reason,
                "parse_note": item.parse_note,
            }
        )

    total_expected_videos = sum(
        bool(str(row.get("video_filename") or "").strip())
        for row in inventory_rows
    )
    local_video_count = sum(
        row["local_video_exists"] for row in holdings
    )
    eligible_metadata = [
        row for row in holdings
        if row["eligible_by_inventory_metadata"]
    ]
    eligible_local = [
        row for row in holdings
        if row["eligible_and_local"]
    ]

    missing_bytes = sum(
        parse_int(row.get("expected_video_size_bytes")) or 0
        for row in missing_videos
    )
    eligible_missing = [
        row for row in missing_videos
        if row["eligible_by_inventory_metadata"]
    ]
    eligible_missing_bytes = sum(
        parse_int(row.get("expected_video_size_bytes")) or 0
        for row in eligible_missing
    )

    summary = [
        {
            "audit_version": VERSION,
            "metric": "inventory_recording_rows",
            "value": len(inventory_rows),
        },
        {
            "audit_version": VERSION,
            "metric": "expected_video_files",
            "value": total_expected_videos,
        },
        {
            "audit_version": VERSION,
            "metric": "local_matched_video_files",
            "value": local_video_count,
        },
        {
            "audit_version": VERSION,
            "metric": "missing_video_files",
            "value": len(missing_videos),
        },
        {
            "audit_version": VERSION,
            "metric": "missing_video_size_gb",
            "value": round(missing_bytes / (1024 ** 3), 6),
        },
        {
            "audit_version": VERSION,
            "metric": "recognized_local_transcript_or_annotation_files",
            "value": sum(
                row["local_transcript_or_annotation_count"]
                for row in holdings
            ),
        },
        {
            "audit_version": VERSION,
            "metric": "inventory_eligible_recordings",
            "value": len(eligible_metadata),
        },
        {
            "audit_version": VERSION,
            "metric": "eligible_recordings_available_locally",
            "value": len(eligible_local),
        },
        {
            "audit_version": VERSION,
            "metric": "eligible_recordings_missing_locally",
            "value": len(eligible_missing),
        },
        {
            "audit_version": VERSION,
            "metric": "eligible_missing_video_size_gb",
            "value": round(
                eligible_missing_bytes / (1024 ** 3),
                6,
            ),
        },
        {
            "audit_version": VERSION,
            "metric": "eligible_local_subject_count",
            "value": len(
                {
                    row["subject_id"]
                    for row in eligible_local
                }
            ),
        },
        {
            "audit_version": VERSION,
            "metric": "duplicate_match_rows",
            "value": len(duplicate_matches),
        },
        {
            "audit_version": VERSION,
            "metric": "unrecognized_local_files",
            "value": len(unrecognized),
        },
    ]

    holdings_path = output_dir / "zenodo_local_holdings_v0_1.csv"
    missing_path = output_dir / "zenodo_missing_videos_v0_1.csv"
    unrecognized_path = (
        output_dir / "zenodo_unrecognized_local_files_v0_1.csv"
    )
    duplicates_path = (
        output_dir / "zenodo_duplicate_local_matches_v0_1.csv"
    )
    summary_path = output_dir / "zenodo_local_audit_summary_v0_1.csv"

    write_csv(holdings_path, holdings)
    write_csv(missing_path, missing_videos)
    write_csv(unrecognized_path, unrecognized)
    write_csv(duplicates_path, duplicate_matches)
    write_csv(summary_path, summary)

    print(f"Audit version: {VERSION}")
    print(f"Inventory rows: {len(inventory_rows)}")
    print(f"Local video files scanned: {len(videos)}")
    print(
        "Local transcript/annotation files scanned: "
        f"{len(transcripts)}"
    )
    print(f"Matched local videos: {local_video_count}")
    print(f"Missing videos: {len(missing_videos)}")
    print(
        "Provisional eligible recordings in inventory: "
        f"{len(eligible_metadata)}"
    )
    print(
        "Provisional eligible recordings available locally: "
        f"{len(eligible_local)}"
    )
    print(
        "Provisional eligible recordings missing locally: "
        f"{len(eligible_missing)}"
    )
    print(f"Unrecognized local files: {len(unrecognized)}")
    print(f"Duplicate/ambiguous match rows: {len(duplicate_matches)}")
    print(f"Saved: {holdings_path}")
    print(f"Saved: {missing_path}")
    print(f"Saved: {unrecognized_path}")
    print(f"Saved: {duplicates_path}")
    print(f"Saved: {summary_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
