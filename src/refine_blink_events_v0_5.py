from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


VERSION = "v0.5"


@dataclass(frozen=True)
class RefineConfig:
    fps: float = 25.0

    # A v0.4 parent candidate longer than this is treated as a low-EAR episode
    # that may contain one or more blink-like subevents.
    long_parent_min_duration_sec: float = 0.40

    # Context around each parent candidate used for local baseline estimation.
    context_before_sec: float = 0.60
    context_after_sec: float = 0.60

    # Search padding inside/around parent event.
    search_pad_sec: float = 0.12

    # Relative thresholds. These are intentionally conservative.
    close_ratio: float = 0.78
    reopen_ratio: float = 0.88

    # Duration rules for refined subevents.
    min_blink_duration_sec: float = 0.06
    max_single_blink_duration_sec: float = 0.50

    # If two blink-like troughs are separated by <= this gap, mark as cluster.
    cluster_gap_sec: float = 0.25

    # Guardrails.
    min_valid_frames_for_refinement: int = 5
    min_baseline_ear: float = 0.08


def read_frames(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)

    required = {"t_sec", "ear"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Frame file missing required columns: {sorted(missing)}")

    if "face_ok" not in df.columns:
        df["face_ok"] = True

    if "gaze_valid" not in df.columns:
        df["gaze_valid"] = True

    df = df.sort_values("t_sec").reset_index(drop=True)
    df["ear"] = pd.to_numeric(df["ear"], errors="coerce")
    df["t_sec"] = pd.to_numeric(df["t_sec"], errors="coerce")
    return df


def read_parent_blinks(path: Path, fps: float) -> pd.DataFrame:
    df = pd.read_csv(path)

    required = {"blink_start_sec", "blink_end_sec"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Blink file missing required columns: {sorted(missing)}")

    df = df.copy()
    df["parent_candidate_id"] = np.arange(1, len(df) + 1)
    df["blink_start_sec"] = pd.to_numeric(df["blink_start_sec"], errors="coerce")
    df["blink_end_sec"] = pd.to_numeric(df["blink_end_sec"], errors="coerce")
    df["parent_duration_sec"] = df["blink_end_sec"] - df["blink_start_sec"]

    if "approx_frames" not in df.columns:
        df["approx_frames"] = (df["parent_duration_sec"] * fps).round().astype("Int64")

    return df


def robust_local_baseline_ear(
    frames: pd.DataFrame,
    start_sec: float,
    end_sec: float,
    cfg: RefineConfig,
) -> float:
    context_start = max(0.0, start_sec - cfg.context_before_sec)
    context_end = end_sec + cfg.context_after_sec

    context = frames[
        (frames["t_sec"] >= context_start)
        & (frames["t_sec"] <= context_end)
        & (frames["face_ok"].astype(bool))
        & (frames["ear"].notna())
    ]

    if len(context) == 0:
        return np.nan

    # Use high-percentile EAR as "open-eye local baseline".
    baseline = float(context["ear"].quantile(0.75))

    if not np.isfinite(baseline) or baseline < cfg.min_baseline_ear:
        baseline = float(context["ear"].median())

    return baseline


def classify_parent_without_refinement(
    parent: pd.Series,
    frames_slice: pd.DataFrame,
    baseline_ear: float,
    cfg: RefineConfig,
) -> dict:
    duration = float(parent["parent_duration_sec"])
    min_ear = float(frames_slice["ear"].min()) if len(frames_slice) else np.nan

    if duration <= cfg.max_single_blink_duration_sec:
        event_type = "single_blink_candidate"
        notes_auto = "short parent candidate retained as single blink candidate"
    else:
        event_type = "blink_containing_episode"
        notes_auto = "long parent candidate retained; insufficient data for subevent refinement"

    return {
        "event_type": event_type,
        "blink_start_sec": float(parent["blink_start_sec"]),
        "blink_end_sec": float(parent["blink_end_sec"]),
        "duration_sec": duration,
        "approx_frames": int(round(duration * cfg.fps)),
        "min_ear": min_ear,
        "baseline_context_ear": baseline_ear,
        "is_cluster_member": False,
        "parent_event_duration_sec": duration,
        "notes_auto": notes_auto,
    }


def find_blink_like_subevents(
    frames: pd.DataFrame,
    parent: pd.Series,
    baseline_ear: float,
    cfg: RefineConfig,
) -> list[dict]:
    parent_start = float(parent["blink_start_sec"])
    parent_end = float(parent["blink_end_sec"])
    parent_duration = float(parent["parent_duration_sec"])

    search_start = max(0.0, parent_start - cfg.search_pad_sec)
    search_end = parent_end + cfg.search_pad_sec

    local = frames[
        (frames["t_sec"] >= search_start)
        & (frames["t_sec"] <= search_end)
        & (frames["face_ok"].astype(bool))
        & (frames["ear"].notna())
    ].copy()

    if len(local) < cfg.min_valid_frames_for_refinement:
        return [
            classify_parent_without_refinement(
                parent=parent,
                frames_slice=local,
                baseline_ear=baseline_ear,
                cfg=cfg,
            )
        ]

    if not np.isfinite(baseline_ear) or baseline_ear < cfg.min_baseline_ear:
        return [
            classify_parent_without_refinement(
                parent=parent,
                frames_slice=local,
                baseline_ear=baseline_ear,
                cfg=cfg,
            )
        ]

    close_thr = baseline_ear * cfg.close_ratio
    reopen_thr = baseline_ear * cfg.reopen_ratio

    local = local.sort_values("t_sec").reset_index(drop=True)
    t = local["t_sec"].to_numpy()
    ear = local["ear"].to_numpy()

    events: list[dict] = []
    in_event = False
    start_idx: int | None = None

    for i, value in enumerate(ear):
        if not in_event:
            if value <= close_thr:
                in_event = True
                start_idx = i
        else:
            if value >= reopen_thr:
                end_idx = i
                if start_idx is not None:
                    ev = build_subevent(
                        t=t,
                        ear=ear,
                        start_idx=start_idx,
                        end_idx=end_idx,
                        parent=parent,
                        baseline_ear=baseline_ear,
                        cfg=cfg,
                    )
                    if ev is not None:
                        events.append(ev)
                in_event = False
                start_idx = None

    if in_event and start_idx is not None:
        ev = build_subevent(
            t=t,
            ear=ear,
            start_idx=start_idx,
            end_idx=len(t) - 1,
            parent=parent,
            baseline_ear=baseline_ear,
            cfg=cfg,
        )
        if ev is not None:
            events.append(ev)

    if not events:
        return [
            classify_parent_without_refinement(
                parent=parent,
                frames_slice=local,
                baseline_ear=baseline_ear,
                cfg=cfg,
            )
        ]

    events = mark_clusters(events, cfg)

    # If the parent was short and produced exactly one subevent, this is clean.
    # If the parent was long and produced subevents, we keep only subevents,
    # but retain parent duration and parent id.
    return events


def build_subevent(
    t: np.ndarray,
    ear: np.ndarray,
    start_idx: int,
    end_idx: int,
    parent: pd.Series,
    baseline_ear: float,
    cfg: RefineConfig,
) -> dict | None:
    start_sec = float(t[start_idx])
    end_sec = float(t[end_idx])
    duration = max(0.0, end_sec - start_sec)

    if duration < cfg.min_blink_duration_sec:
        return None

    segment_ear = ear[start_idx : end_idx + 1]
    min_ear = float(np.nanmin(segment_ear))

    parent_duration = float(parent["parent_duration_sec"])

    if duration <= cfg.max_single_blink_duration_sec:
        event_type = "single_blink"
        notes_auto = "refined blink-like subevent"
    else:
        event_type = "blink_containing_episode"
        notes_auto = "refined event remains longer than single-blink maximum"

    return {
        "event_type": event_type,
        "blink_start_sec": start_sec,
        "blink_end_sec": end_sec,
        "duration_sec": duration,
        "approx_frames": int(round(duration * cfg.fps)),
        "min_ear": min_ear,
        "baseline_context_ear": baseline_ear,
        "is_cluster_member": False,
        "parent_event_duration_sec": parent_duration,
        "notes_auto": notes_auto,
    }


def mark_clusters(events: list[dict], cfg: RefineConfig) -> list[dict]:
    if len(events) <= 1:
        return events

    events = sorted(events, key=lambda x: x["blink_start_sec"])

    for i in range(len(events) - 1):
        gap = events[i + 1]["blink_start_sec"] - events[i]["blink_end_sec"]
        if gap <= cfg.cluster_gap_sec:
            events[i]["is_cluster_member"] = True
            events[i + 1]["is_cluster_member"] = True

    for ev in events:
        if ev["is_cluster_member"] and ev["event_type"] == "single_blink":
            ev["event_type"] = "blink_cluster_member"
            ev["notes_auto"] = ev["notes_auto"] + "; close temporal neighbor"

    return events


def refine_events(
    frames: pd.DataFrame,
    parents: pd.DataFrame,
    cfg: RefineConfig,
) -> pd.DataFrame:
    rows: list[dict] = []
    refined_event_id = 1

    for _, parent in parents.iterrows():
        parent_start = float(parent["blink_start_sec"])
        parent_end = float(parent["blink_end_sec"])

        baseline_ear = robust_local_baseline_ear(
            frames=frames,
            start_sec=parent_start,
            end_sec=parent_end,
            cfg=cfg,
        )

        parent_duration = float(parent["parent_duration_sec"])

        # Short candidates are mostly reliable according to QC.
        # Still pass through refinement; it usually returns one clean subevent.
        subevents = find_blink_like_subevents(
            frames=frames,
            parent=parent,
            baseline_ear=baseline_ear,
            cfg=cfg,
        )

        for ev in subevents:
            row = {
                "refined_event_id": refined_event_id,
                "parent_candidate_id": int(parent["parent_candidate_id"]),
                "parent_blink_start_sec": parent_start,
                "parent_blink_end_sec": parent_end,
                "parent_duration_sec": parent_duration,
                **ev,
            }
            rows.append(row)
            refined_event_id += 1

    out = pd.DataFrame(rows)

    # Stable column order.
    cols = [
        "refined_event_id",
        "parent_candidate_id",
        "event_type",
        "blink_start_sec",
        "blink_end_sec",
        "duration_sec",
        "approx_frames",
        "min_ear",
        "baseline_context_ear",
        "is_cluster_member",
        "parent_blink_start_sec",
        "parent_blink_end_sec",
        "parent_duration_sec",
        "parent_event_duration_sec",
        "notes_auto",
    ]
    return out[cols]


def write_metadata(path: Path, cfg: RefineConfig, frames: pd.DataFrame, parents: pd.DataFrame, refined: pd.DataFrame) -> None:
    rows = [
        ("script_version", VERSION),
        ("fps", cfg.fps),
        ("input_frame_rows", len(frames)),
        ("input_parent_candidates", len(parents)),
        ("output_refined_events", len(refined)),
        ("long_parent_min_duration_sec", cfg.long_parent_min_duration_sec),
        ("context_before_sec", cfg.context_before_sec),
        ("context_after_sec", cfg.context_after_sec),
        ("search_pad_sec", cfg.search_pad_sec),
        ("close_ratio", cfg.close_ratio),
        ("reopen_ratio", cfg.reopen_ratio),
        ("min_blink_duration_sec", cfg.min_blink_duration_sec),
        ("max_single_blink_duration_sec", cfg.max_single_blink_duration_sec),
        ("cluster_gap_sec", cfg.cluster_gap_sec),
        ("min_valid_frames_for_refinement", cfg.min_valid_frames_for_refinement),
        ("min_baseline_ear", cfg.min_baseline_ear),
    ]
    pd.DataFrame(rows, columns=["key", "value"]).to_csv(path, index=False, encoding="utf-8-sig")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames", required=True, help="Frame metrics CSV from v0.4.")
    parser.add_argument("--parents", required=True, help="Parent blink candidate CSV from v0.4.")
    parser.add_argument("--output", required=True, help="Refined blink events CSV.")
    parser.add_argument("--metadata-output", required=True, help="Metadata CSV.")
    parser.add_argument("--fps", type=float, default=25.0)

    parser.add_argument("--close-ratio", type=float, default=0.78)
    parser.add_argument("--reopen-ratio", type=float, default=0.88)
    parser.add_argument("--max-single-blink-duration-sec", type=float, default=0.50)
    parser.add_argument("--cluster-gap-sec", type=float, default=0.25)

    args = parser.parse_args()

    cfg = RefineConfig(
        fps=args.fps,
        close_ratio=args.close_ratio,
        reopen_ratio=args.reopen_ratio,
        max_single_blink_duration_sec=args.max_single_blink_duration_sec,
        cluster_gap_sec=args.cluster_gap_sec,
    )

    frame_path = Path(args.frames)
    parent_path = Path(args.parents)
    output_path = Path(args.output)
    metadata_path = Path(args.metadata_output)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)

    frames = read_frames(frame_path)
    parents = read_parent_blinks(parent_path, fps=cfg.fps)

    refined = refine_events(frames=frames, parents=parents, cfg=cfg)
    refined.to_csv(output_path, index=False, encoding="utf-8-sig")

    write_metadata(metadata_path, cfg=cfg, frames=frames, parents=parents, refined=refined)

    print(f"Saved refined events: {output_path}")
    print(f"Saved metadata: {metadata_path}")

    print("\n=== Parent candidates ===")
    print(len(parents))

    print("\n=== Refined events ===")
    print(len(refined))

    print("\n=== Event type counts ===")
    print(refined["event_type"].value_counts(dropna=False).to_string())

    print("\n=== Cluster membership ===")
    print(refined["is_cluster_member"].value_counts(dropna=False).to_string())

    print("\n=== Duration summary ===")
    print(refined["duration_sec"].describe().to_string())


if __name__ == "__main__":
    main()