#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Create an outcome-blind inventory of the linked Zenodo audiovisual and
speech-annotation datasets without downloading the large video files.

Version: v0.3

Default Zenodo records
----------------------
Audiovisual recordings:
    10.5281/zenodo.8082844
Speech annotations:
    10.5281/zenodo.17578693

Outputs
-------
1. zenodo_recording_inventory_v0_3.csv
2. zenodo_inventory_summary_v0_3.csv
3. zenodo_file_matching_issues_v0_3.csv
4. raw Zenodo metadata JSON files for auditability

The script downloads only the annotation archive. Video information is read
from the Zenodo record metadata API.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import shutil
import urllib.error
import urllib.request
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


VERSION = "v0.3"

DEFAULT_VIDEO_RECORD_ID = "8082844"
DEFAULT_ANNOTATION_RECORD_ID = "17578693"

RECORDING_RE = re.compile(
    r"^Subject_(?P<subject>\d+)_Take(?P<take>\d+)"
    r"(?:_(?P<feature>MG|LS|BR))?$",
    flags=re.IGNORECASE,
)

KNOWN_SERVICE_SUFFIXES = (
    "_events",
    "_event",
    "_HED",
)


@dataclass(frozen=True)
class RecordingKey:
    subject_id: int
    take_id: int
    feature: str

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
            "Build an outcome-blind inventory from Zenodo metadata and "
            "time-aligned annotation TSV files."
        )
    )
    parser.add_argument(
        "--video-record-id",
        default=DEFAULT_VIDEO_RECORD_ID,
    )
    parser.add_argument(
        "--annotation-record-id",
        default=DEFAULT_ANNOTATION_RECORD_ID,
    )
    parser.add_argument(
        "--work-dir",
        default="data/zenodo_inventory_work",
        help=(
            "Cache for metadata, annotation ZIP, and extracted annotations."
        ),
    )
    parser.add_argument(
        "--output-dir",
        default="data/zenodo_inventory",
    )
    parser.add_argument(
        "--annotation-filename",
        default=None,
        help=(
            "Exact annotation archive filename. If omitted, the script "
            "requires exactly one ZIP file in the annotation record."
        ),
    )
    parser.add_argument(
        "--force-download",
        action="store_true",
        help="Redownload the annotation archive even if cached.",
    )
    parser.add_argument(
        "--force-extract",
        action="store_true",
        help="Re-extract the annotation archive even if already extracted.",
    )
    parser.add_argument(
        "--timeout-sec",
        type=float,
        default=120.0,
    )
    parser.add_argument(
        "--pilot-recording",
        action="append",
        default=[],
        help=(
            "Recording used in technical pilot work, written as "
            "Subject_#_Take##_FEATURE or Subject_#_Take##. "
            "May be supplied more than once."
        ),
    )
    parser.add_argument(
        "--video-metadata-json",
        default=None,
        help=(
            "Optional local Zenodo API JSON for offline/reproducibility use."
        ),
    )
    parser.add_argument(
        "--annotation-metadata-json",
        default=None,
        help=(
            "Optional local Zenodo API JSON for offline/reproducibility use."
        ),
    )
    return parser.parse_args()


def request_json(url: str, timeout_sec: float) -> dict[str, Any]:
    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": (
                "EyeWink-Zenodo-Inventory/0.1 "
                "(research metadata inventory)"
            )
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout_sec) as response:
            return json.load(response)
    except urllib.error.HTTPError as exc:
        raise RuntimeError(
            f"Zenodo API returned HTTP {exc.code} for {url}"
        ) from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Could not access {url}: {exc}") from exc


def load_record_metadata(
    record_id: str,
    local_json: str | None,
    cache_path: Path,
    timeout_sec: float,
) -> dict[str, Any]:
    if local_json:
        source = Path(local_json)
        if not source.exists():
            raise FileNotFoundError(f"Metadata JSON not found: {source}")
        metadata = json.loads(source.read_text(encoding="utf-8"))
    else:
        url = f"https://zenodo.org/api/records/{record_id}"
        metadata = request_json(url, timeout_sec)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return metadata


def normalize_checksum(value: Any) -> tuple[str | None, str | None]:
    text = str(value or "").strip()
    if not text:
        return None, None
    if ":" in text:
        algorithm, digest = text.split(":", 1)
        return algorithm.lower(), digest.lower()
    return None, text.lower()


def zenodo_files(metadata: dict[str, Any]) -> list[dict[str, Any]]:
    files = metadata.get("files")
    if not isinstance(files, list):
        raise ValueError("Zenodo metadata does not contain a files list.")

    normalized: list[dict[str, Any]] = []
    for item in files:
        if not isinstance(item, dict):
            continue

        filename = (
            item.get("key")
            or item.get("filename")
            or item.get("name")
        )
        links = item.get("links") or {}
        download_url = (
            links.get("content")
            or links.get("self")
            or links.get("download")
        )
        size = item.get("size")
        checksum = item.get("checksum")

        normalized.append(
            {
                "filename": str(filename or ""),
                "size_bytes": int(size) if size is not None else None,
                "checksum": str(checksum or ""),
                "download_url": str(download_url or ""),
                "raw": item,
            }
        )

    return normalized


def strip_service_suffixes(name: str) -> str:
    base = Path(name).stem
    changed = True
    while changed:
        changed = False
        for suffix in KNOWN_SERVICE_SUFFIXES:
            if base.lower().endswith(suffix.lower()):
                base = base[: -len(suffix)]
                changed = True
                break
    return base


def parse_recording_key(name: str) -> RecordingKey | None:
    normalized = strip_service_suffixes(Path(name).name)
    match = RECORDING_RE.fullmatch(normalized)
    if not match:
        return None

    feature = (match.group("feature") or "").upper()
    return RecordingKey(
        subject_id=int(match.group("subject")),
        take_id=int(match.group("take")),
        feature=feature,
    )


def md5_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.md5()
    with path.open("rb") as stream:
        while True:
            block = stream.read(chunk_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def download_file(
    url: str,
    destination: Path,
    expected_checksum: str,
    timeout_sec: float,
    force: bool,
) -> None:
    algorithm, digest = normalize_checksum(expected_checksum)

    if destination.exists() and not force:
        if algorithm == "md5" and digest:
            current = md5_file(destination)
            if current == digest:
                print(f"Using cached annotation archive: {destination}")
                return
            print(
                "Cached annotation archive failed MD5 verification; "
                "redownloading."
            )
        else:
            print(f"Using cached annotation archive: {destination}")
            return

    if not url:
        raise ValueError("Annotation archive has no download URL in metadata.")

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".part")

    request = urllib.request.Request(
        url,
        headers={"User-Agent": "EyeWink-Zenodo-Inventory/0.1"},
    )

    try:
        with urllib.request.urlopen(
            request,
            timeout=timeout_sec,
        ) as response, temporary.open("wb") as target:
            shutil.copyfileobj(response, target)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise

    temporary.replace(destination)

    if algorithm == "md5" and digest:
        current = md5_file(destination)
        if current != digest:
            destination.unlink(missing_ok=True)
            raise ValueError(
                "Downloaded annotation archive failed MD5 verification: "
                f"expected {digest}, got {current}"
            )


def directory_contains_files(
    root: Path,
    *,
    exclude_names: set[str] | None = None,
) -> bool:
    if not root.exists():
        return False

    excluded = exclude_names or set()
    return any(
        path.is_file() and path.name not in excluded
        for path in root.rglob("*")
    )


def extract_zip_safely(
    archive_path: Path,
    destination: Path,
) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    destination_resolved = destination.resolve()

    with zipfile.ZipFile(archive_path) as archive:
        for member in archive.infolist():
            member_path = (destination / member.filename).resolve()
            try:
                member_path.relative_to(destination_resolved)
            except ValueError as exc:
                raise ValueError(
                    f"Unsafe path in ZIP archive: {member.filename}"
                ) from exc
        archive.extractall(destination)


def extract_nested_zip_files(root: Path) -> list[Path]:
    """
    Extract nested ZIP files when the deposited archive is a ZIP-of-ZIPs.
    Existing nested extraction folders are reused.
    """
    extracted_roots: list[Path] = []

    for nested_zip in sorted(
        path
        for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() == ".zip"
    ):
        destination = nested_zip.with_name(
            nested_zip.stem + "_extracted"
        )
        marker = destination / ".extraction_complete"

        if (
            marker.exists()
            and directory_contains_files(
                destination,
                exclude_names={marker.name},
            )
        ):
            extracted_roots.append(destination)
            continue

        if destination.exists():
            shutil.rmtree(destination)

        extract_zip_safely(nested_zip, destination)
        marker.write_text("ok\n", encoding="utf-8")
        extracted_roots.append(destination)

    return extracted_roots


def safe_extract_zip(
    archive_path: Path,
    destination: Path,
    force: bool,
) -> None:
    marker = destination / ".extraction_complete"

    cache_is_valid = (
        destination.exists()
        and marker.exists()
        and directory_contains_files(
            destination,
            exclude_names={marker.name},
        )
    )

    if cache_is_valid and not force:
        print(f"Using extracted annotations: {destination}")
        extract_nested_zip_files(destination)
        return

    if destination.exists():
        if marker.exists() and not force:
            print(
                "Extraction cache is incomplete or empty; "
                "re-extracting annotations."
            )
        shutil.rmtree(destination)

    extract_zip_safely(archive_path, destination)
    extract_nested_zip_files(destination)
    marker.write_text("ok\n", encoding="utf-8")


def find_annotation_event_files(root: Path) -> list[Path]:
    """
    Find non-HED event tables case-insensitively.

    The deposited corpus currently uses the BIDS-style plural suffix
    ``_events.tsv``. The singular ``_event.tsv`` form is also accepted for
    backward compatibility with earlier pilot exports.
    """
    matches: list[Path] = []

    accepted_suffixes = (
        "_events.tsv",
        "_event.tsv",
    )

    for path in root.rglob("*"):
        if not path.is_file():
            continue

        lower = path.name.lower()
        if not lower.endswith(".tsv"):
            continue
        if lower.endswith("_hed.tsv") or lower.endswith("_hed_event.tsv"):
            continue
        if not lower.endswith(accepted_suffixes):
            continue

        matches.append(path)

    return sorted(set(matches))


def archive_member_examples(
    archive_path: Path,
    limit: int = 30,
) -> list[str]:
    with zipfile.ZipFile(archive_path) as archive:
        return [member.filename for member in archive.infolist()[:limit]]


def extracted_file_examples(
    root: Path,
    limit: int = 30,
) -> list[str]:
    examples: list[str] = []
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        examples.append(str(path.relative_to(root)))
        if len(examples) >= limit:
            break
    return examples


def parse_float(value: Any) -> float | None:
    try:
        number = float(str(value).strip())
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def normalize_event_type(value: Any) -> str:
    return str(value or "").strip().lower()


def inspect_event_tsv(path: Path) -> dict[str, Any]:
    counts: Counter[str] = Counter()
    total_rows = 0
    valid_timing_rows = 0
    max_end: float | None = None
    first_onset: float | None = None
    issues: list[str] = []

    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        fieldnames = reader.fieldnames or []

        required = {"onset", "duration", "event_type"}
        missing = sorted(required.difference(fieldnames))
        if missing:
            issues.append("missing_columns:" + ",".join(missing))

        for row in reader:
            total_rows += 1
            event_type = normalize_event_type(row.get("event_type"))
            counts[event_type or "unknown"] += 1

            onset = parse_float(row.get("onset"))
            duration = parse_float(row.get("duration"))

            if onset is None or duration is None or duration < 0:
                continue

            valid_timing_rows += 1
            end = onset + duration
            max_end = end if max_end is None else max(max_end, end)
            first_onset = onset if first_onset is None else min(first_onset, onset)

    duration_sec = max_end if max_end is not None else None

    return {
        "annotation_total_rows": total_rows,
        "annotation_valid_timing_rows": valid_timing_rows,
        "annotation_duration_sec": duration_sec,
        "annotation_first_onset_sec": first_onset,
        "word_event_count": counts.get("word", 0),
        "pause_event_count": counts.get("pause", 0),
        "phoneme_event_count": counts.get("phoneme", 0),
        "unknown_event_count": counts.get("unknown", 0),
        "has_300sec_annotation": (
            duration_sec is not None and duration_sec >= 300.0
        ),
        "annotation_schema_issues": "|".join(issues),
    }


def choose_annotation_archive(
    files: list[dict[str, Any]],
    explicit_filename: str | None,
) -> dict[str, Any]:
    zip_files = [
        item
        for item in files
        if item["filename"].lower().endswith(".zip")
    ]

    if explicit_filename:
        matches = [
            item
            for item in zip_files
            if item["filename"] == explicit_filename
        ]
        if len(matches) != 1:
            raise ValueError(
                f"Could not identify exactly one annotation archive named "
                f"{explicit_filename!r}; found {len(matches)}."
            )
        return matches[0]

    if len(zip_files) != 1:
        raise ValueError(
            "Expected exactly one ZIP file in annotation record; found "
            f"{len(zip_files)}: {[item['filename'] for item in zip_files]}. "
            "Use --annotation-filename to select one."
        )
    return zip_files[0]


def make_video_index(
    files: list[dict[str, Any]],
) -> tuple[
    dict[RecordingKey, list[dict[str, Any]]],
    list[dict[str, Any]],
]:
    index: dict[RecordingKey, list[dict[str, Any]]] = defaultdict(list)
    parse_issues: list[dict[str, Any]] = []

    for item in files:
        filename = item["filename"]
        if not filename.lower().endswith(".mp4"):
            continue

        key = parse_recording_key(filename)
        if key is None:
            parse_issues.append(
                {
                    "issue_type": "unparsed_video_filename",
                    "filename": filename,
                    "details": "Filename does not match expected dataset convention.",
                }
            )
            continue

        index[key].append(item)

    return dict(index), parse_issues


def make_annotation_index(
    event_files: list[Path],
    extraction_root: Path,
) -> tuple[
    dict[RecordingKey, list[dict[str, Any]]],
    list[dict[str, Any]],
]:
    index: dict[RecordingKey, list[dict[str, Any]]] = defaultdict(list)
    parse_issues: list[dict[str, Any]] = []

    for path in event_files:
        key = parse_recording_key(path.name)
        if key is None:
            parse_issues.append(
                {
                    "issue_type": "unparsed_annotation_filename",
                    "filename": str(path.relative_to(extraction_root)),
                    "details": "Filename does not match expected dataset convention.",
                }
            )
            continue

        inspection = inspect_event_tsv(path)
        index[key].append(
            {
                "path": path,
                "relative_path": str(path.relative_to(extraction_root)),
                **inspection,
            }
        )

    return dict(index), parse_issues


def pilot_keys(values: Iterable[str]) -> set[RecordingKey]:
    keys: set[RecordingKey] = set()
    for value in values:
        key = parse_recording_key(value)
        if key is None:
            raise ValueError(f"Invalid --pilot-recording value: {value!r}")
        keys.add(key)
    return keys


def build_inventory(
    video_index: dict[RecordingKey, list[dict[str, Any]]],
    annotation_index: dict[RecordingKey, list[dict[str, Any]]],
    pilots: set[RecordingKey],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    inventory: list[dict[str, Any]] = []
    issues: list[dict[str, Any]] = []

    all_keys = sorted(
        set(video_index).union(annotation_index),
        key=lambda key: (key.subject_id, key.take_id, key.feature),
    )

    for key in all_keys:
        videos = video_index.get(key, [])
        annotations = annotation_index.get(key, [])

        if len(videos) == 1 and len(annotations) == 1:
            matching_status = "matched"
        elif len(videos) == 0 and len(annotations) >= 1:
            matching_status = "annotation_only"
        elif len(videos) >= 1 and len(annotations) == 0:
            matching_status = "video_only"
        else:
            matching_status = "ambiguous_duplicate"

        video = videos[0] if len(videos) == 1 else {}
        annotation = annotations[0] if len(annotations) == 1 else {}

        checksum_algorithm, checksum_digest = normalize_checksum(
            video.get("checksum")
        )

        row = {
            "inventory_version": VERSION,
            "recording_id": key.recording_id,
            "subject_id": key.subject_id,
            "take_id": key.take_id,
            "condition": key.condition,
            "feature_code": key.feature,
            "pilot_status": (
                "technical_pilot" if key in pilots else "not_marked"
            ),
            "matching_status": matching_status,
            "video_filename": video.get("filename", ""),
            "video_size_bytes": video.get("size_bytes", ""),
            "video_size_gb": (
                round(float(video["size_bytes"]) / (1024 ** 3), 6)
                if video.get("size_bytes") is not None
                else ""
            ),
            "video_checksum_algorithm": checksum_algorithm or "",
            "video_checksum": checksum_digest or "",
            "video_download_url": video.get("download_url", ""),
            "annotation_event_file": annotation.get("relative_path", ""),
            "annotation_total_rows": annotation.get(
                "annotation_total_rows", ""
            ),
            "annotation_valid_timing_rows": annotation.get(
                "annotation_valid_timing_rows", ""
            ),
            "annotation_first_onset_sec": annotation.get(
                "annotation_first_onset_sec", ""
            ),
            "annotation_duration_sec": annotation.get(
                "annotation_duration_sec", ""
            ),
            "word_event_count": annotation.get("word_event_count", ""),
            "pause_event_count": annotation.get("pause_event_count", ""),
            "phoneme_event_count": annotation.get("phoneme_event_count", ""),
            "unknown_event_count": annotation.get("unknown_event_count", ""),
            "has_300sec_annotation": annotation.get(
                "has_300sec_annotation", ""
            ),
            "annotation_schema_issues": annotation.get(
                "annotation_schema_issues", ""
            ),
            "video_file_count_for_key": len(videos),
            "annotation_file_count_for_key": len(annotations),
        }
        inventory.append(row)

        if matching_status != "matched":
            issues.append(
                {
                    "issue_type": matching_status,
                    "recording_id": key.recording_id,
                    "filename": "",
                    "details": (
                        f"video_count={len(videos)}; "
                        f"annotation_count={len(annotations)}"
                    ),
                }
            )

        schema_issue = row["annotation_schema_issues"]
        if schema_issue:
            issues.append(
                {
                    "issue_type": "annotation_schema_issue",
                    "recording_id": key.recording_id,
                    "filename": row["annotation_event_file"],
                    "details": schema_issue,
                }
            )

    return inventory, issues


def numeric_sum(rows: list[dict[str, Any]], field: str) -> float:
    total = 0.0
    for row in rows:
        value = row.get(field)
        if value in ("", None):
            continue
        total += float(value)
    return total


def build_summary(
    inventory: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    summary: list[dict[str, Any]] = []
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)

    for row in inventory:
        groups[(str(row["subject_id"]), str(row["condition"]))].append(row)
        groups[(str(row["subject_id"]), "ALL")].append(row)
        groups[("ALL", str(row["condition"]))].append(row)
        groups[("ALL", "ALL")].append(row)

    for (subject_id, condition), rows in sorted(groups.items()):
        matched = [
            row for row in rows if row["matching_status"] == "matched"
        ]
        summary.append(
            {
                "inventory_version": VERSION,
                "subject_id": subject_id,
                "condition": condition,
                "recording_count": len(rows),
                "matched_recording_count": len(matched),
                "recordings_with_300sec_annotation": sum(
                    row.get("has_300sec_annotation") is True
                    for row in matched
                ),
                "technical_pilot_recording_count": sum(
                    row.get("pilot_status") == "technical_pilot"
                    for row in rows
                ),
                "total_video_size_bytes": int(
                    numeric_sum(rows, "video_size_bytes")
                ),
                "total_video_size_gb": round(
                    numeric_sum(rows, "video_size_bytes") / (1024 ** 3),
                    6,
                ),
                "total_annotation_duration_sec": round(
                    numeric_sum(matched, "annotation_duration_sec"),
                    6,
                ),
                "total_word_events": int(
                    numeric_sum(matched, "word_event_count")
                ),
                "total_pause_events": int(
                    numeric_sum(matched, "pause_event_count")
                ),
            }
        )

    return summary


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    if not rows:
        path.write_text("", encoding="utf-8-sig")
        return

    fieldnames: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for field in row:
            if field not in seen:
                seen.add(field)
                fieldnames.append(field)

    with path.open(
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=fieldnames,
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    args = parse_args()

    if args.timeout_sec <= 0:
        raise ValueError("--timeout-sec must be positive.")

    work_dir = Path(args.work_dir)
    output_dir = Path(args.output_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    video_metadata = load_record_metadata(
        record_id=args.video_record_id,
        local_json=args.video_metadata_json,
        cache_path=work_dir / (
            f"zenodo_record_{args.video_record_id}_metadata.json"
        ),
        timeout_sec=args.timeout_sec,
    )
    annotation_metadata = load_record_metadata(
        record_id=args.annotation_record_id,
        local_json=args.annotation_metadata_json,
        cache_path=work_dir / (
            f"zenodo_record_{args.annotation_record_id}_metadata.json"
        ),
        timeout_sec=args.timeout_sec,
    )

    video_files = zenodo_files(video_metadata)
    annotation_files = zenodo_files(annotation_metadata)

    archive = choose_annotation_archive(
        annotation_files,
        args.annotation_filename,
    )

    archive_path = work_dir / archive["filename"]
    download_file(
        url=archive["download_url"],
        destination=archive_path,
        expected_checksum=archive["checksum"],
        timeout_sec=args.timeout_sec,
        force=args.force_download,
    )

    extraction_root = work_dir / "annotations_extracted"
    safe_extract_zip(
        archive_path=archive_path,
        destination=extraction_root,
        force=args.force_extract,
    )

    event_files = find_annotation_event_files(extraction_root)

    if not event_files and not args.force_extract:
        print(
            "No event TSV files found in cached extraction; "
            "performing one automatic clean re-extraction."
        )
        safe_extract_zip(
            archive_path=archive_path,
            destination=extraction_root,
            force=True,
        )
        event_files = find_annotation_event_files(extraction_root)

    if not event_files:
        members = archive_member_examples(archive_path)
        extracted = extracted_file_examples(extraction_root)

        raise ValueError(
            "No non-HED *_events.tsv or *_event.tsv files were found after clean "
            f"re-extraction under {extraction_root}.\n"
            f"ZIP member examples: {members}\n"
            f"Extracted file examples: {extracted}"
        )

    video_index, video_parse_issues = make_video_index(video_files)
    annotation_index, annotation_parse_issues = make_annotation_index(
        event_files,
        extraction_root,
    )

    inventory, matching_issues = build_inventory(
        video_index=video_index,
        annotation_index=annotation_index,
        pilots=pilot_keys(args.pilot_recording),
    )
    summary = build_summary(inventory)
    issues = video_parse_issues + annotation_parse_issues + matching_issues

    inventory_path = (
        output_dir / "zenodo_recording_inventory_v0_3.csv"
    )
    summary_path = (
        output_dir / "zenodo_inventory_summary_v0_3.csv"
    )
    issues_path = (
        output_dir / "zenodo_file_matching_issues_v0_3.csv"
    )

    write_csv(inventory_path, inventory)
    write_csv(summary_path, summary)
    write_csv(issues_path, issues)

    matched = sum(
        row["matching_status"] == "matched" for row in inventory
    )
    eligible_300 = sum(
        row["matching_status"] == "matched"
        and row["has_300sec_annotation"] is True
        for row in inventory
    )

    print(f"Script version: {VERSION}")
    print(f"Video record: {args.video_record_id}")
    print(f"Annotation record: {args.annotation_record_id}")
    print(f"Video files in metadata: {len(video_files)}")
    print(f"Annotation event TSV files: {len(event_files)}")
    print(f"Inventory recording keys: {len(inventory)}")
    print(f"Matched video/annotation keys: {matched}")
    print(f"Matched keys with >=300 s annotations: {eligible_300}")
    print(f"Issues: {len(issues)}")
    print(f"Saved inventory: {inventory_path}")
    print(f"Saved summary: {summary_path}")
    print(f"Saved issues: {issues_path}")

    return 1 if issues else 0


if __name__ == "__main__":
    raise SystemExit(main())
