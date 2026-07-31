#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Create the frozen confirmatory-sample manifest from Zenodo inventory v0.3.

Selection rule:
- condition == baseline
- matching_status == matched
- recording_id != Subject_1_Take04 (technical pilot)
- exactly 28 confirmatory recordings are required

This script uses only file/inventory metadata and does not inspect discourse
content, ocular outcomes, or content–ocular associations.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


VERSION = "v0.1"
TECHNICAL_PILOT_ID = "Subject_1_Take04"
EXPECTED_CONFIRMATORY_N = 28


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inventory", required=True)
    parser.add_argument("--manifest-output", required=True)
    parser.add_argument("--exclusions-output", required=True)
    args = parser.parse_args()

    inventory_path = Path(args.inventory)
    manifest_path = Path(args.manifest_output)
    exclusions_path = Path(args.exclusions_output)

    frame = pd.read_csv(inventory_path)
    required = {
        "recording_id",
        "subject_id",
        "take_id",
        "condition",
        "matching_status",
        "video_filename",
        "video_checksum_algorithm",
        "video_checksum",
        "annotation_event_file",
    }
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Inventory missing columns: {sorted(missing)}")

    confirmatory = frame[
        (frame["condition"] == "baseline")
        & (frame["matching_status"] == "matched")
        & (frame["recording_id"] != TECHNICAL_PILOT_ID)
    ].copy()

    if len(confirmatory) != EXPECTED_CONFIRMATORY_N:
        raise ValueError(
            f"Expected {EXPECTED_CONFIRMATORY_N} confirmatory recordings, "
            f"found {len(confirmatory)}."
        )

    confirmatory = confirmatory.sort_values(
        ["subject_id", "take_id", "recording_id"]
    ).reset_index(drop=True)

    manifest = pd.DataFrame(
        {
            "manifest_version": VERSION,
            "sample_role": "confirmatory",
            "recording_id": confirmatory["recording_id"],
            "subject_id": confirmatory["subject_id"],
            "take_id": confirmatory["take_id"],
            "condition": confirmatory["condition"],
            "matching_status": confirmatory["matching_status"],
            "video_filename": confirmatory["video_filename"],
            "video_size_bytes": confirmatory.get("video_size_bytes"),
            "video_checksum_algorithm": confirmatory[
                "video_checksum_algorithm"
            ],
            "video_checksum": confirmatory["video_checksum"],
            "annotation_event_file": confirmatory["annotation_event_file"],
            "annotation_valid_timing_rows": confirmatory.get(
                "annotation_valid_timing_rows"
            ),
            "annotation_first_onset_sec": confirmatory.get(
                "annotation_first_onset_sec"
            ),
            "annotation_duration_sec": confirmatory.get(
                "annotation_duration_sec"
            ),
            "word_event_count": confirmatory.get("word_event_count"),
            "pause_event_count": confirmatory.get("pause_event_count"),
            "phoneme_event_count": confirmatory.get("phoneme_event_count"),
            "intended_analysis_duration": "full available recording",
            "technical_pilot": False,
            "selection_rule": (
                "baseline AND matched video/events annotation "
                "AND not Subject_1_Take04"
            ),
        }
    )

    exclusions = frame[
        ~frame["recording_id"].isin(confirmatory["recording_id"])
    ].copy()

    def exclusion_reason(row: pd.Series) -> str:
        reasons: list[str] = []
        if row["recording_id"] == TECHNICAL_PILOT_ID:
            reasons.append("technical_pilot")
        if row["condition"] != "baseline":
            reasons.append(f"nonbaseline_condition:{row['condition']}")
        if row["matching_status"] != "matched":
            reasons.append(f"matching_status:{row['matching_status']}")
        return "|".join(reasons) or "not_selected"

    exclusions["exclusion_reason"] = exclusions.apply(
        exclusion_reason, axis=1
    )
    exclusion_columns = [
        "recording_id",
        "subject_id",
        "take_id",
        "condition",
        "matching_status",
        "video_filename",
        "annotation_event_file",
        "exclusion_reason",
    ]
    exclusions = exclusions[exclusion_columns].sort_values(
        ["subject_id", "take_id", "recording_id"]
    )

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    exclusions_path.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(manifest_path, index=False, encoding="utf-8-sig")
    exclusions.to_csv(exclusions_path, index=False, encoding="utf-8-sig")

    print(f"Saved confirmatory manifest: {manifest_path}")
    print(f"Confirmatory recordings: {len(manifest)}")
    print(
        "Recordings by speaker:",
        manifest.groupby("subject_id").size().to_dict(),
    )
    print(f"Saved exclusions: {exclusions_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
