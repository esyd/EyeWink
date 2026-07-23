from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


VERSION = "v0.3"


BLINK_LIKE_EVENT_TYPES = {
    "single_blink",
    "blink_cluster_member",
    "single_blink_candidate",
}

UNCERTAIN_EVENT_TYPES = {
    "blink_containing_episode",
}


def find_first_existing_column(df: pd.DataFrame, candidates: list[str], label: str) -> str:
    for col in candidates:
        if col in df.columns:
            return col
    raise ValueError(f"Could not find {label} column. Tried: {candidates}")


def load_segments(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Segments file not found: {path}")

    df = pd.read_csv(path)

    if "segment_id" not in df.columns:
        df["segment_id"] = range(1, len(df) + 1)

    # Normalize segment start/end column names.
    if "t_start" in df.columns and "t_end" in df.columns:
        df["start_sec"] = pd.to_numeric(df["t_start"], errors="coerce")
        df["end_sec"] = pd.to_numeric(df["t_end"], errors="coerce")
    else:
        if "start_sec" not in df.columns:
            for candidate in [
                "segment_start_sec",
                "start_time_sec",
                "onset",
                "onset_sec",
                "begin_sec",
            ]:
                if candidate in df.columns:
                    df["start_sec"] = pd.to_numeric(df[candidate], errors="coerce")
                    break

        if "end_sec" not in df.columns:
            for candidate in [
                "segment_end_sec",
                "end_time_sec",
                "offset",
                "offset_sec",
                "finish_sec",
            ]:
                if candidate in df.columns:
                    df["end_sec"] = pd.to_numeric(df[candidate], errors="coerce")
                    break

        # If only onset/start + duration are available, compute end_sec.
        if "end_sec" not in df.columns and "start_sec" in df.columns:
            for duration_col in ["duration", "duration_sec", "segment_duration_sec"]:
                if duration_col in df.columns:
                    df["end_sec"] = pd.to_numeric(
                        df["start_sec"], errors="coerce"
                    ) + pd.to_numeric(
                        df[duration_col], errors="coerce"
                    )
                    break

    required = {"segment_id", "start_sec", "end_sec"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"Segments file missing required columns after normalization: {sorted(missing)}. "
            f"Available columns: {df.columns.tolist()}"
        )

    if df["start_sec"].isna().any() or df["end_sec"].isna().any():
        bad = df[df["start_sec"].isna() | df["end_sec"].isna()]
        raise ValueError(
            "Some segment start/end times could not be parsed. "
            f"Bad rows: {bad[['segment_id', 'start_sec', 'end_sec']].head(10).to_dict(orient='records')}"
        )

    if "internal_pause_intervals_json" not in df.columns:
        df["internal_pause_intervals_json"] = "[]"

    return df


def load_frames(path: Path) -> tuple[pd.DataFrame, str]:
    if not path.exists():
        raise FileNotFoundError(f"Frame metrics file not found: {path}")

    df = pd.read_csv(path)

    time_col = find_first_existing_column(
        df,
        ["t_sec", "time_sec", "timestamp_sec", "frame_time_sec"],
        "frame time",
    )

    df[time_col] = pd.to_numeric(df[time_col], errors="coerce")

    if "ear" not in df.columns:
        df["ear"] = np.nan
    else:
        df["ear"] = pd.to_numeric(df["ear"], errors="coerce")

    if "gaze_valid" not in df.columns:
        df["gaze_valid"] = True
    else:
        df["gaze_valid"] = df["gaze_valid"].astype(bool)

    if "gaze_nx" not in df.columns:
        df["gaze_nx"] = np.nan
    else:
        df["gaze_nx"] = pd.to_numeric(df["gaze_nx"], errors="coerce")

    if "gaze_ny" not in df.columns:
        df["gaze_ny"] = np.nan
    else:
        df["gaze_ny"] = pd.to_numeric(df["gaze_ny"], errors="coerce")

    df = df.sort_values(time_col).reset_index(drop=True)

    return df, time_col


def load_blinks(path: Path | None) -> pd.DataFrame:
    if path is None:
        return pd.DataFrame()

    if not path.exists():
        raise FileNotFoundError(f"Blink/refined-events file not found: {path}")

    df = pd.read_csv(path)

    start_col = find_first_existing_column(
        df,
        ["blink_start_sec", "start_sec", "event_start_sec"],
        "blink start",
    )
    end_col = find_first_existing_column(
        df,
        ["blink_end_sec", "end_sec", "event_end_sec"],
        "blink end",
    )

    df = df.copy()
    df["blink_start_sec"] = pd.to_numeric(df[start_col], errors="coerce")
    df["blink_end_sec"] = pd.to_numeric(df[end_col], errors="coerce")

    if "event_type" not in df.columns:
        df["event_type"] = "legacy_blink_candidate"

    df["event_type"] = df["event_type"].astype(str).str.strip()

    if "duration_sec" not in df.columns:
        df["duration_sec"] = df["blink_end_sec"] - df["blink_start_sec"]

    return df


def parse_internal_pause_intervals(value) -> list[tuple[float, float]]:
    if pd.isna(value):
        return []

    if isinstance(value, list):
        raw = value
    else:
        text = str(value).strip()
        if not text or text.lower() == "nan":
            return []

        try:
            raw = json.loads(text)
        except json.JSONDecodeError:
            return []

    intervals: list[tuple[float, float]] = []

    for item in raw:
        if isinstance(item, dict):
            start = item.get("start_sec", item.get("start", item.get("pause_start_sec")))
            end = item.get("end_sec", item.get("end", item.get("pause_end_sec")))
        elif isinstance(item, (list, tuple)) and len(item) >= 2:
            start, end = item[0], item[1]
        else:
            continue

        try:
            start_f = float(start)
            end_f = float(end)
        except (TypeError, ValueError):
            continue

        if np.isfinite(start_f) and np.isfinite(end_f) and end_f > start_f:
            intervals.append((start_f, end_f))

    return intervals


def mask_interval(times: pd.Series, start: float, end: float) -> pd.Series:
    return (times >= start) & (times < end)


def mask_intervals(times: pd.Series, intervals: list[tuple[float, float]]) -> pd.Series:
    if not intervals:
        return pd.Series(False, index=times.index)

    out = pd.Series(False, index=times.index)
    for start, end in intervals:
        out = out | mask_interval(times, start, end)
    return out


def summarize_frames(frames: pd.DataFrame, time_col: str, start: float, end: float, pause_intervals: list[tuple[float, float]]) -> dict:
    in_all = mask_interval(frames[time_col], start, end)
    in_pause = in_all & mask_intervals(frames[time_col], pause_intervals)
    in_speech = in_all & ~in_pause

    return {
        **summarize_frame_subset(frames.loc[in_all], "all"),
        **summarize_frame_subset(frames.loc[in_speech], "speech"),
        **summarize_frame_subset(frames.loc[in_pause], "internal_pause"),
    }


def summarize_frame_subset(df: pd.DataFrame, suffix: str) -> dict:
    n = len(df)

    if n == 0:
        return {
            f"frames_{suffix}": 0,
            f"valid_gaze_frames_{suffix}": 0,
            f"valid_gaze_pct_{suffix}": np.nan,
            f"gaze_nx_mean_{suffix}": np.nan,
            f"gaze_ny_mean_{suffix}": np.nan,
            f"ear_mean_{suffix}": np.nan,
            f"ear_sd_{suffix}": np.nan,
        }

    valid_gaze = df["gaze_valid"].astype(bool) & df["gaze_nx"].notna() & df["gaze_ny"].notna()
    valid_n = int(valid_gaze.sum())

    return {
        f"frames_{suffix}": int(n),
        f"valid_gaze_frames_{suffix}": valid_n,
        f"valid_gaze_pct_{suffix}": 100.0 * valid_n / n if n else np.nan,
        f"gaze_nx_mean_{suffix}": df.loc[valid_gaze, "gaze_nx"].mean() if valid_n else np.nan,
        f"gaze_ny_mean_{suffix}": df.loc[valid_gaze, "gaze_ny"].mean() if valid_n else np.nan,
        f"ear_mean_{suffix}": df["ear"].mean(),
        f"ear_sd_{suffix}": df["ear"].std(ddof=1),
    }


def count_events_by_start(events: pd.DataFrame, start: float, end: float, pause_intervals: list[tuple[float, float]], allowed_types: set[str] | None) -> dict:
    if events.empty:
        return {
            "count_all": 0,
            "count_speech": 0,
            "count_internal_pause": 0,
        }

    ev = events.copy()

    if allowed_types is not None:
        ev = ev[ev["event_type"].isin(allowed_types)]

    if ev.empty:
        return {
            "count_all": 0,
            "count_speech": 0,
            "count_internal_pause": 0,
        }

    starts = ev["blink_start_sec"]
    in_all = (starts >= start) & (starts < end)

    in_pause = pd.Series(False, index=ev.index)
    for p_start, p_end in pause_intervals:
        in_pause = in_pause | ((starts >= p_start) & (starts < p_end))

    in_pause = in_all & in_pause
    in_speech = in_all & ~in_pause

    return {
        "count_all": int(in_all.sum()),
        "count_speech": int(in_speech.sum()),
        "count_internal_pause": int(in_pause.sum()),
    }


def count_boundary_events(events: pd.DataFrame, boundary: float, window_sec: float, allowed_types: set[str] | None) -> tuple[int, int]:
    if events.empty:
        return 0, 0

    ev = events.copy()

    if allowed_types is not None:
        ev = ev[ev["event_type"].isin(allowed_types)]

    if ev.empty:
        return 0, 0

    starts = ev["blink_start_sec"]

    pre = ((starts >= boundary - window_sec) & (starts < boundary)).sum()
    post = ((starts >= boundary) & (starts < boundary + window_sec)).sum()

    return int(pre), int(post)


def prefix_counts(prefix: str, counts: dict) -> dict:
    return {
        f"{prefix}_count_all": counts["count_all"],
        f"{prefix}_count_speech": counts["count_speech"],
        f"{prefix}_count_internal_pause": counts["count_internal_pause"],
    }


def align(
    segments: pd.DataFrame,
    frames: pd.DataFrame,
    time_col: str,
    events: pd.DataFrame,
    boundary_window_sec: float,
) -> pd.DataFrame:
    rows: list[dict] = []

    for _, seg in segments.iterrows():
        start = float(seg["start_sec"])
        end = float(seg["end_sec"])
        pause_intervals = parse_internal_pause_intervals(seg.get("internal_pause_intervals_json", "[]"))

        frame_summary = summarize_frames(
            frames=frames,
            time_col=time_col,
            start=start,
            end=end,
            pause_intervals=pause_intervals,
        )

        # Legacy-compatible total count of all event rows.
        all_event_counts = count_events_by_start(
            events=events,
            start=start,
            end=end,
            pause_intervals=pause_intervals,
            allowed_types=None,
        )

        refined_blink_counts = count_events_by_start(
            events=events,
            start=start,
            end=end,
            pause_intervals=pause_intervals,
            allowed_types=BLINK_LIKE_EVENT_TYPES,
        )

        uncertain_episode_counts = count_events_by_start(
            events=events,
            start=start,
            end=end,
            pause_intervals=pause_intervals,
            allowed_types=UNCERTAIN_EVENT_TYPES,
        )

        pre_start, post_start = count_boundary_events(
            events=events,
            boundary=start,
            window_sec=boundary_window_sec,
            allowed_types=BLINK_LIKE_EVENT_TYPES,
        )

        pre_end, post_end = count_boundary_events(
            events=events,
            boundary=end,
            window_sec=boundary_window_sec,
            allowed_types=BLINK_LIKE_EVENT_TYPES,
        )

        uncertain_pre_start, uncertain_post_start = count_boundary_events(
            events=events,
            boundary=start,
            window_sec=boundary_window_sec,
            allowed_types=UNCERTAIN_EVENT_TYPES,
        )

        uncertain_pre_end, uncertain_post_end = count_boundary_events(
            events=events,
            boundary=end,
            window_sec=boundary_window_sec,
            allowed_types=UNCERTAIN_EVENT_TYPES,
        )

        row = seg.to_dict()
        row.update(frame_summary)

        # Backward-compatible columns. In v0.3 these represent all event rows
        # in the supplied blink/refined-event file.
        row.update({
            "blink_count_all": all_event_counts["count_all"],
            "blink_count_speech": all_event_counts["count_speech"],
            "blink_count_internal_pause": all_event_counts["count_internal_pause"],
        })

        # Preferred refined columns for v0.5 refined blink events.
        row.update(prefix_counts("refined_blink", refined_blink_counts))
        row.update(prefix_counts("blink_containing_episode", uncertain_episode_counts))

        row.update({
            "refined_blink_count_pre_start_500ms": pre_start,
            "refined_blink_count_post_start_500ms": post_start,
            "refined_blink_count_pre_end_500ms": pre_end,
            "refined_blink_count_post_end_500ms": post_end,
            "blink_containing_episode_count_pre_start_500ms": uncertain_pre_start,
            "blink_containing_episode_count_post_start_500ms": uncertain_post_start,
            "blink_containing_episode_count_pre_end_500ms": uncertain_pre_end,
            "blink_containing_episode_count_post_end_500ms": uncertain_post_end,
        })

        rows.append(row)

    return pd.DataFrame(rows)


def write_metadata(path: Path, segments: pd.DataFrame, frames: pd.DataFrame, events: pd.DataFrame, output: pd.DataFrame, time_col: str, boundary_window_sec: float) -> None:
    event_type_counts = {}
    if not events.empty and "event_type" in events.columns:
        event_type_counts = events["event_type"].value_counts(dropna=False).to_dict()

    rows = [
        ("script_version", VERSION),
        ("segments_rows", len(segments)),
        ("frame_rows", len(frames)),
        ("event_rows", len(events)),
        ("frame_time_column", time_col),
        ("boundary_window_sec", boundary_window_sec),
        ("blink_like_event_types", "|".join(sorted(BLINK_LIKE_EVENT_TYPES))),
        ("uncertain_event_types", "|".join(sorted(UNCERTAIN_EVENT_TYPES))),
        ("output_rows", len(output)),
        ("event_type_counts_json", json.dumps(event_type_counts, ensure_ascii=False)),
        ("blink_assignment_rule", "events assigned to segment by event start time"),
        ("boundary_window_note", "boundary-window counts may overlap between adjacent segments"),
    ]

    pd.DataFrame(rows, columns=["key", "value"]).to_csv(path, index=False, encoding="utf-8-sig")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--segments", required=True, help="Transcript segment CSV.")
    parser.add_argument("--frames", required=True, help="Frame metrics CSV.")
    parser.add_argument("--blinks", required=True, help="Refined blink events CSV.")
    parser.add_argument("--output", required=True, help="Aligned output CSV.")
    parser.add_argument("--metadata-output", required=True, help="Metadata output CSV.")
    parser.add_argument("--boundary-window-sec", type=float, default=0.5)

    args = parser.parse_args()

    segments_path = Path(args.segments)
    frames_path = Path(args.frames)
    blinks_path = Path(args.blinks)
    output_path = Path(args.output)
    metadata_path = Path(args.metadata_output)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)

    segments = load_segments(segments_path)
    frames, time_col = load_frames(frames_path)
    events = load_blinks(blinks_path)

    print("\nSegment time check:")
    print(segments[["segment_id", "start_sec", "end_sec"]].head(5).to_string(index=False))
    print("Segment time min/max:", segments["start_sec"].min(), segments["end_sec"].max())
    print("Frame time min/max:", frames[time_col].min(), frames[time_col].max())
    aligned = align(
        segments=segments,
        frames=frames,
        time_col=time_col,
        events=events,
        boundary_window_sec=args.boundary_window_sec,
    )

    aligned.to_csv(output_path, index=False, encoding="utf-8-sig")

    write_metadata(
        path=metadata_path,
        segments=segments,
        frames=frames,
        events=events,
        output=aligned,
        time_col=time_col,
        boundary_window_sec=args.boundary_window_sec,
    )

    print(f"Segments: {len(segments)}")
    print(f"Frames: {len(frames)}")
    print(f"Frame time column: {time_col}")
    print(f"Events: {len(events)}")

    print("\nEvent type counts:")
    print(events["event_type"].value_counts(dropna=False).to_string())

    print(f"\nSaved aligned output: {output_path}")
    print(f"Saved metadata: {metadata_path}")

    print("\nSpeech/pause frame counts:")
    print(aligned[["frames_all", "frames_speech", "frames_internal_pause"]].mean().to_string())
    print("max frames_internal_pause", aligned["frames_internal_pause"].max())

    print("\nValid gaze percentage:")
    print(aligned[["valid_gaze_pct_all", "valid_gaze_pct_speech", "valid_gaze_pct_internal_pause"]].mean().to_string())

    print("\nRefined blink counts:")
    print(aligned[["refined_blink_count_all", "refined_blink_count_speech", "refined_blink_count_internal_pause"]].mean().to_string())

    print("\nBlink-containing episode counts:")
    print(aligned[["blink_containing_episode_count_all", "blink_containing_episode_count_speech", "blink_containing_episode_count_internal_pause"]].mean().to_string())

    print("\nTotal assigned refined blinks:")
    print(int(aligned["refined_blink_count_all"].sum()))

    print("\nTotal assigned blink-containing episodes:")
    print(int(aligned["blink_containing_episode_count_all"].sum()))


if __name__ == "__main__":
    main()
