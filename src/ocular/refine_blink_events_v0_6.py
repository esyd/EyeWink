#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Refine parent low-EAR candidates into accepted and uncertain blink events, v0.6.

Primary accepted event types
----------------------------
- single_blink
- blink_cluster_member

Uncertain event types
---------------------
- single_blink_candidate
- blink_containing_episode

Changes from v0.5
-----------------
- uses long_parent_min_duration_sec in the actual fallback decision;
- splits refinement at face/EAR tracking gaps;
- performs global deduplication across overlapping padded parent windows;
- marks clusters globally after deduplication;
- preserves all source parent candidate IDs;
- safely writes a schema-correct empty output;
- exposes all pilot-dependent thresholds through CLI and metadata.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


VERSION = "v0.6"
PRIMARY_EVENT_TYPES = {"single_blink", "blink_cluster_member"}
UNCERTAIN_EVENT_TYPES = {
    "single_blink_candidate",
    "blink_containing_episode",
}


@dataclass(frozen=True)
class RefineConfig:
    fps: float = 25.0
    long_parent_min_duration_sec: float = 0.40
    context_before_sec: float = 0.60
    context_after_sec: float = 0.60
    search_pad_sec: float = 0.12
    close_ratio: float = 0.78
    reopen_ratio: float = 0.88
    min_blink_duration_sec: float = 0.06
    max_single_blink_duration_sec: float = 0.50
    cluster_gap_sec: float = 0.25
    min_valid_frames_for_refinement: int = 5
    min_baseline_ear: float = 0.08
    max_frame_gap_multiplier: float = 1.75
    dedup_tolerance_sec: float = 0.04
    dedup_overlap_fraction: float = 0.80


OUTPUT_COLUMNS = [
    "refined_event_id",
    "event_type",
    "blink_start_sec",
    "blink_end_sec",
    "duration_sec",
    "approx_frames",
    "min_ear",
    "baseline_context_ear",
    "relative_min_ear",
    "is_primary_blink",
    "is_uncertain",
    "is_cluster_member",
    "source_parent_ids_json",
    "source_parent_count",
    "parent_blink_start_min_sec",
    "parent_blink_end_max_sec",
    "parent_duration_max_sec",
    "notes_auto",
]


def parse_bool_series(series: pd.Series, name: str) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False).astype(bool)

    true_values = {"true", "1", "yes", "y", "t"}
    false_values = {"false", "0", "no", "n", "f", "", "nan", "none"}

    def parse(value: Any) -> bool:
        if pd.isna(value):
            return False
        text = str(value).strip().lower()
        if text in true_values:
            return True
        if text in false_values:
            return False
        raise ValueError(f"Unrecognized boolean in {name}: {value!r}")

    return series.map(parse).astype(bool)


def read_frames(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Frame file not found: {path}")

    frame = pd.read_csv(path)
    required = {"t_sec", "ear"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(
            f"Frame file missing required columns: {sorted(missing)}"
        )

    frame = frame.copy()
    frame["t_sec"] = pd.to_numeric(frame["t_sec"], errors="coerce")
    frame["ear"] = pd.to_numeric(frame["ear"], errors="coerce")
    if frame["t_sec"].isna().any():
        raise ValueError("Frame file contains invalid t_sec values.")

    if "face_ok" not in frame.columns:
        frame["face_ok"] = frame["ear"].notna()
    else:
        frame["face_ok"] = parse_bool_series(frame["face_ok"], "face_ok")

    if "blink_observation_valid" not in frame.columns:
        frame["blink_observation_valid"] = (
            frame["face_ok"] & frame["ear"].notna()
        )
    else:
        frame["blink_observation_valid"] = parse_bool_series(
            frame["blink_observation_valid"],
            "blink_observation_valid",
        )

    return frame.sort_values("t_sec").reset_index(drop=True)


def read_parent_blinks(path: Path, fps: float) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Parent blink file not found: {path}")

    parents = pd.read_csv(path)
    if parents.empty:
        return pd.DataFrame(
            columns=[
                "parent_candidate_id",
                "blink_start_sec",
                "blink_end_sec",
                "parent_duration_sec",
                "approx_frames",
            ]
        )

    required = {"blink_start_sec", "blink_end_sec"}
    missing = required - set(parents.columns)
    if missing:
        raise ValueError(
            f"Parent blink file missing columns: {sorted(missing)}"
        )

    parents = parents.copy()
    if "parent_candidate_id" not in parents.columns:
        parents["parent_candidate_id"] = range(1, len(parents) + 1)

    parents["blink_start_sec"] = pd.to_numeric(
        parents["blink_start_sec"], errors="coerce"
    )
    parents["blink_end_sec"] = pd.to_numeric(
        parents["blink_end_sec"], errors="coerce"
    )
    if (
        parents["blink_start_sec"].isna().any()
        or parents["blink_end_sec"].isna().any()
    ):
        raise ValueError("Parent blink file contains invalid timestamps.")

    parents["parent_duration_sec"] = (
        parents["blink_end_sec"] - parents["blink_start_sec"]
    )
    if (parents["parent_duration_sec"] < 0).any():
        raise ValueError("A parent blink ends before it starts.")

    if "approx_frames" not in parents.columns:
        parents["approx_frames"] = (
            parents["parent_duration_sec"] * fps
        ).round().astype("Int64")

    return parents.sort_values("blink_start_sec").reset_index(drop=True)


def robust_local_baseline_ear(
    frames: pd.DataFrame,
    start_sec: float,
    end_sec: float,
    cfg: RefineConfig,
) -> float:
    context = frames[
        (frames["t_sec"] >= max(0.0, start_sec - cfg.context_before_sec))
        & (frames["t_sec"] <= end_sec + cfg.context_after_sec)
        & frames["blink_observation_valid"]
        & frames["ear"].notna()
    ]

    if context.empty:
        return math.nan

    baseline = float(context["ear"].quantile(0.75))
    if not math.isfinite(baseline) or baseline < cfg.min_baseline_ear:
        baseline = float(context["ear"].median())
    return baseline


def fallback_parent_event(
    parent: pd.Series,
    local_valid: pd.DataFrame,
    baseline_ear: float,
    cfg: RefineConfig,
    reason: str,
) -> dict[str, Any]:
    duration = float(parent["parent_duration_sec"])
    if duration < cfg.long_parent_min_duration_sec:
        event_type = "single_blink_candidate"
    else:
        event_type = "blink_containing_episode"

    min_ear = (
        float(local_valid["ear"].min())
        if not local_valid.empty
        else math.nan
    )
    relative_min = (
        min_ear / baseline_ear
        if math.isfinite(min_ear)
        and math.isfinite(baseline_ear)
        and baseline_ear > 0
        else math.nan
    )
    parent_id = int(parent["parent_candidate_id"])

    return {
        "event_type": event_type,
        "blink_start_sec": float(parent["blink_start_sec"]),
        "blink_end_sec": float(parent["blink_end_sec"]),
        "duration_sec": duration,
        "approx_frames": int(round(duration * cfg.fps)),
        "min_ear": min_ear,
        "baseline_context_ear": baseline_ear,
        "relative_min_ear": relative_min,
        "is_cluster_member": False,
        "source_parent_ids": [parent_id],
        "parent_blink_start_min_sec": float(parent["blink_start_sec"]),
        "parent_blink_end_max_sec": float(parent["blink_end_sec"]),
        "parent_duration_max_sec": duration,
        "notes_auto": reason,
    }


def contiguous_valid_runs(
    local: pd.DataFrame,
    cfg: RefineConfig,
) -> list[pd.DataFrame]:
    if local.empty:
        return []

    max_gap_sec = cfg.max_frame_gap_multiplier / cfg.fps
    runs: list[list[int]] = []
    current: list[int] = []
    previous_time: float | None = None

    for index, row in local.iterrows():
        valid = (
            bool(row["blink_observation_valid"])
            and math.isfinite(float(row["ear"]))
        )
        current_time = float(row["t_sec"])

        gap_break = (
            previous_time is not None
            and current_time - previous_time > max_gap_sec
        )
        if not valid or gap_break:
            if current:
                runs.append(current)
                current = []
            previous_time = current_time if valid else None
            if not valid:
                continue

        current.append(index)
        previous_time = current_time

    if current:
        runs.append(current)

    return [local.loc[indices].copy() for indices in runs]


def build_subevent(
    times: np.ndarray,
    ears: np.ndarray,
    start_index: int,
    end_index: int,
    parent: pd.Series,
    baseline_ear: float,
    cfg: RefineConfig,
) -> dict[str, Any] | None:
    start_sec = float(times[start_index])
    end_sec = float(times[end_index])
    duration = max(0.0, end_sec - start_sec)
    if duration < cfg.min_blink_duration_sec:
        return None

    segment_ear = ears[start_index : end_index + 1]
    min_ear = float(np.nanmin(segment_ear))
    relative_min = (
        min_ear / baseline_ear
        if baseline_ear > 0 and math.isfinite(baseline_ear)
        else math.nan
    )

    event_type = (
        "single_blink"
        if duration <= cfg.max_single_blink_duration_sec
        else "blink_containing_episode"
    )
    parent_id = int(parent["parent_candidate_id"])

    return {
        "event_type": event_type,
        "blink_start_sec": start_sec,
        "blink_end_sec": end_sec,
        "duration_sec": duration,
        "approx_frames": int(round(duration * cfg.fps)),
        "min_ear": min_ear,
        "baseline_context_ear": baseline_ear,
        "relative_min_ear": relative_min,
        "is_cluster_member": False,
        "source_parent_ids": [parent_id],
        "parent_blink_start_min_sec": float(parent["blink_start_sec"]),
        "parent_blink_end_max_sec": float(parent["blink_end_sec"]),
        "parent_duration_max_sec": float(parent["parent_duration_sec"]),
        "notes_auto": "relative-threshold refined event",
    }


def events_from_run(
    run: pd.DataFrame,
    parent: pd.Series,
    baseline_ear: float,
    cfg: RefineConfig,
) -> list[dict[str, Any]]:
    if len(run) < cfg.min_valid_frames_for_refinement:
        return []

    close_threshold = baseline_ear * cfg.close_ratio
    reopen_threshold = baseline_ear * cfg.reopen_ratio

    times = run["t_sec"].to_numpy(dtype=float)
    ears = run["ear"].to_numpy(dtype=float)
    events: list[dict[str, Any]] = []

    in_event = False
    start_index: int | None = None
    for index, ear in enumerate(ears):
        if not in_event:
            if ear <= close_threshold:
                in_event = True
                start_index = index
        elif ear >= reopen_threshold:
            if start_index is not None:
                event = build_subevent(
                    times,
                    ears,
                    start_index,
                    index,
                    parent,
                    baseline_ear,
                    cfg,
                )
                if event is not None:
                    events.append(event)
            in_event = False
            start_index = None

    if in_event and start_index is not None:
        event = build_subevent(
            times,
            ears,
            start_index,
            len(times) - 1,
            parent,
            baseline_ear,
            cfg,
        )
        if event is not None:
            events.append(event)

    return events


def refine_parent(
    frames: pd.DataFrame,
    parent: pd.Series,
    cfg: RefineConfig,
) -> list[dict[str, Any]]:
    parent_start = float(parent["blink_start_sec"])
    parent_end = float(parent["blink_end_sec"])
    search_start = max(0.0, parent_start - cfg.search_pad_sec)
    search_end = parent_end + cfg.search_pad_sec

    local = frames[
        (frames["t_sec"] >= search_start)
        & (frames["t_sec"] <= search_end)
    ].copy()
    local_valid = local[
        local["blink_observation_valid"] & local["ear"].notna()
    ]
    baseline_ear = robust_local_baseline_ear(
        frames,
        parent_start,
        parent_end,
        cfg,
    )

    if (
        not math.isfinite(baseline_ear)
        or baseline_ear < cfg.min_baseline_ear
    ):
        return [
            fallback_parent_event(
                parent,
                local_valid,
                baseline_ear,
                cfg,
                "uncertain: invalid local open-eye baseline",
            )
        ]

    runs = contiguous_valid_runs(local, cfg)
    events: list[dict[str, Any]] = []
    for run in runs:
        events.extend(
            events_from_run(
                run,
                parent,
                baseline_ear,
                cfg,
            )
        )

    if not events:
        return [
            fallback_parent_event(
                parent,
                local_valid,
                baseline_ear,
                cfg,
                "uncertain: no valid refined subevent",
            )
        ]

    return events


def event_priority(event_type: str) -> int:
    return {
        "single_blink": 4,
        "blink_cluster_member": 4,
        "single_blink_candidate": 2,
        "blink_containing_episode": 1,
    }.get(event_type, 0)


def same_underlying_event(
    first: dict[str, Any],
    second: dict[str, Any],
    cfg: RefineConfig,
) -> bool:
    start_close = (
        abs(first["blink_start_sec"] - second["blink_start_sec"])
        <= cfg.dedup_tolerance_sec
    )
    end_close = (
        abs(first["blink_end_sec"] - second["blink_end_sec"])
        <= cfg.dedup_tolerance_sec
    )

    overlap = max(
        0.0,
        min(first["blink_end_sec"], second["blink_end_sec"])
        - max(first["blink_start_sec"], second["blink_start_sec"]),
    )
    minimum_duration = max(
        min(first["duration_sec"], second["duration_sec"]),
        1e-9,
    )
    overlap_fraction = overlap / minimum_duration
    return (start_close and end_close) or (
        overlap_fraction >= cfg.dedup_overlap_fraction
    )


def choose_better_event(
    first: dict[str, Any],
    second: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    first_score = (
        event_priority(first["event_type"]),
        -safe_relative_min(first),
        -abs(first["duration_sec"] - 0.15),
    )
    second_score = (
        event_priority(second["event_type"]),
        -safe_relative_min(second),
        -abs(second["duration_sec"] - 0.15),
    )
    return (first, second) if first_score >= second_score else (second, first)


def safe_relative_min(event: dict[str, Any]) -> float:
    value = event.get("relative_min_ear", math.nan)
    return float(value) if math.isfinite(float(value)) else 999.0


def merge_event_provenance(
    keep: dict[str, Any],
    discard: dict[str, Any],
) -> dict[str, Any]:
    merged = dict(keep)
    merged["source_parent_ids"] = sorted(
        set(keep["source_parent_ids"]) | set(discard["source_parent_ids"])
    )
    merged["parent_blink_start_min_sec"] = min(
        keep["parent_blink_start_min_sec"],
        discard["parent_blink_start_min_sec"],
    )
    merged["parent_blink_end_max_sec"] = max(
        keep["parent_blink_end_max_sec"],
        discard["parent_blink_end_max_sec"],
    )
    merged["parent_duration_max_sec"] = max(
        keep["parent_duration_max_sec"],
        discard["parent_duration_max_sec"],
    )
    merged["notes_auto"] = (
        f"{keep['notes_auto']}; globally deduplicated overlapping parent result"
    )
    return merged


def deduplicate_events(
    events: list[dict[str, Any]],
    cfg: RefineConfig,
) -> list[dict[str, Any]]:
    if not events:
        return []

    ordered = sorted(events, key=lambda event: (
        event["blink_start_sec"],
        event["blink_end_sec"],
    ))
    deduplicated: list[dict[str, Any]] = []

    for event in ordered:
        matching_index: int | None = None
        for index in range(len(deduplicated) - 1, -1, -1):
            existing = deduplicated[index]
            if (
                event["blink_start_sec"]
                - existing["blink_end_sec"]
                > cfg.dedup_tolerance_sec
            ):
                break
            if same_underlying_event(existing, event, cfg):
                matching_index = index
                break

        if matching_index is None:
            deduplicated.append(dict(event))
        else:
            keep, discard = choose_better_event(
                deduplicated[matching_index],
                event,
            )
            deduplicated[matching_index] = merge_event_provenance(
                keep,
                discard,
            )

    return sorted(
        deduplicated,
        key=lambda event: (
            event["blink_start_sec"],
            event["blink_end_sec"],
        ),
    )


def mark_global_clusters(
    events: list[dict[str, Any]],
    cfg: RefineConfig,
) -> list[dict[str, Any]]:
    output = [dict(event) for event in events]
    accepted_indices = [
        index
        for index, event in enumerate(output)
        if event["event_type"] == "single_blink"
    ]

    for previous_index, next_index in zip(
        accepted_indices,
        accepted_indices[1:],
    ):
        gap = (
            output[next_index]["blink_start_sec"]
            - output[previous_index]["blink_end_sec"]
        )
        if 0.0 <= gap <= cfg.cluster_gap_sec:
            for index in (previous_index, next_index):
                output[index]["is_cluster_member"] = True
                output[index]["event_type"] = "blink_cluster_member"
                output[index]["notes_auto"] += "; global close temporal neighbor"
    return output


def finalize_output(events: list[dict[str, Any]]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for event_id, event in enumerate(events, start=1):
        event_type = str(event["event_type"])
        parent_ids = sorted(set(event["source_parent_ids"]))
        rows.append(
            {
                "refined_event_id": event_id,
                "event_type": event_type,
                "blink_start_sec": event["blink_start_sec"],
                "blink_end_sec": event["blink_end_sec"],
                "duration_sec": event["duration_sec"],
                "approx_frames": event["approx_frames"],
                "min_ear": event["min_ear"],
                "baseline_context_ear": event["baseline_context_ear"],
                "relative_min_ear": event["relative_min_ear"],
                "is_primary_blink": event_type in PRIMARY_EVENT_TYPES,
                "is_uncertain": event_type in UNCERTAIN_EVENT_TYPES,
                "is_cluster_member": bool(event["is_cluster_member"]),
                "source_parent_ids_json": json.dumps(parent_ids),
                "source_parent_count": len(parent_ids),
                "parent_blink_start_min_sec": event[
                    "parent_blink_start_min_sec"
                ],
                "parent_blink_end_max_sec": event[
                    "parent_blink_end_max_sec"
                ],
                "parent_duration_max_sec": event[
                    "parent_duration_max_sec"
                ],
                "notes_auto": event["notes_auto"],
            }
        )
    return pd.DataFrame(rows, columns=OUTPUT_COLUMNS)


def refine_events(
    frames: pd.DataFrame,
    parents: pd.DataFrame,
    cfg: RefineConfig,
) -> pd.DataFrame:
    raw_events: list[dict[str, Any]] = []
    for _, parent in parents.iterrows():
        raw_events.extend(refine_parent(frames, parent, cfg))

    deduplicated = deduplicate_events(raw_events, cfg)
    clustered = mark_global_clusters(deduplicated, cfg)
    return finalize_output(clustered)


def write_metadata(
    path: Path,
    cfg: RefineConfig,
    frames: pd.DataFrame,
    parents: pd.DataFrame,
    refined: pd.DataFrame,
) -> None:
    rows: list[tuple[str, Any]] = [
        ("script_version", VERSION),
        ("input_frame_rows", len(frames)),
        ("input_parent_candidates", len(parents)),
        ("output_refined_events", len(refined)),
        (
            "primary_event_types",
            "|".join(sorted(PRIMARY_EVENT_TYPES)),
        ),
        (
            "uncertain_event_types",
            "|".join(sorted(UNCERTAIN_EVENT_TYPES)),
        ),
        (
            "primary_event_count",
            int(refined["is_primary_blink"].sum()) if len(refined) else 0,
        ),
        (
            "uncertain_event_count",
            int(refined["is_uncertain"].sum()) if len(refined) else 0,
        ),
    ]
    rows.extend(asdict(cfg).items())
    pd.DataFrame(rows, columns=["key", "value"]).to_csv(
        path,
        index=False,
        encoding="utf-8-sig",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames", required=True)
    parser.add_argument("--parents", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--metadata-output", required=True)

    parser.add_argument("--fps", type=float, default=25.0)
    parser.add_argument(
        "--long-parent-min-duration-sec",
        type=float,
        default=0.40,
    )
    parser.add_argument("--context-before-sec", type=float, default=0.60)
    parser.add_argument("--context-after-sec", type=float, default=0.60)
    parser.add_argument("--search-pad-sec", type=float, default=0.12)
    parser.add_argument("--close-ratio", type=float, default=0.78)
    parser.add_argument("--reopen-ratio", type=float, default=0.88)
    parser.add_argument(
        "--min-blink-duration-sec",
        type=float,
        default=0.06,
    )
    parser.add_argument(
        "--max-single-blink-duration-sec",
        type=float,
        default=0.50,
    )
    parser.add_argument("--cluster-gap-sec", type=float, default=0.25)
    parser.add_argument(
        "--min-valid-frames-for-refinement",
        type=int,
        default=5,
    )
    parser.add_argument("--min-baseline-ear", type=float, default=0.08)
    parser.add_argument(
        "--max-frame-gap-multiplier",
        type=float,
        default=1.75,
    )
    parser.add_argument(
        "--dedup-tolerance-sec",
        type=float,
        default=0.04,
    )
    parser.add_argument(
        "--dedup-overlap-fraction",
        type=float,
        default=0.80,
    )
    return parser.parse_args()


def validate_config(cfg: RefineConfig) -> None:
    if cfg.fps <= 0:
        raise ValueError("fps must be positive.")
    if not 0 < cfg.close_ratio < cfg.reopen_ratio:
        raise ValueError(
            "Require 0 < close_ratio < reopen_ratio."
        )
    if cfg.min_blink_duration_sec <= 0:
        raise ValueError("min_blink_duration_sec must be positive.")
    if (
        cfg.max_single_blink_duration_sec
        < cfg.min_blink_duration_sec
    ):
        raise ValueError(
            "max_single_blink_duration_sec must be >= minimum."
        )
    if not 0 <= cfg.dedup_overlap_fraction <= 1:
        raise ValueError("dedup_overlap_fraction must be in [0, 1].")


def main() -> int:
    args = parse_args()
    cfg = RefineConfig(
        fps=args.fps,
        long_parent_min_duration_sec=args.long_parent_min_duration_sec,
        context_before_sec=args.context_before_sec,
        context_after_sec=args.context_after_sec,
        search_pad_sec=args.search_pad_sec,
        close_ratio=args.close_ratio,
        reopen_ratio=args.reopen_ratio,
        min_blink_duration_sec=args.min_blink_duration_sec,
        max_single_blink_duration_sec=args.max_single_blink_duration_sec,
        cluster_gap_sec=args.cluster_gap_sec,
        min_valid_frames_for_refinement=(
            args.min_valid_frames_for_refinement
        ),
        min_baseline_ear=args.min_baseline_ear,
        max_frame_gap_multiplier=args.max_frame_gap_multiplier,
        dedup_tolerance_sec=args.dedup_tolerance_sec,
        dedup_overlap_fraction=args.dedup_overlap_fraction,
    )
    validate_config(cfg)

    frame_path = Path(args.frames)
    parent_path = Path(args.parents)
    output_path = Path(args.output)
    metadata_path = Path(args.metadata_output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)

    frames = read_frames(frame_path)
    parents = read_parent_blinks(parent_path, cfg.fps)
    refined = refine_events(frames, parents, cfg)

    refined.to_csv(output_path, index=False, encoding="utf-8-sig")
    write_metadata(metadata_path, cfg, frames, parents, refined)

    print(f"Saved refined events: {output_path}")
    print(f"Saved metadata: {metadata_path}")
    print(f"Parent candidates: {len(parents)}")
    print(f"Refined events: {len(refined)}")
    if len(refined):
        print(refined["event_type"].value_counts().to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
