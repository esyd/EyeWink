import argparse
from pathlib import Path

import pandas as pd


def pick_time_column(df: pd.DataFrame) -> str:
    candidates = ["t_sec", "t", "time", "time_sec", "timestamp", "timestamp_sec", "video_time_sec"]
    for c in candidates:
        if c in df.columns:
            return c

    # fallback: columns containing time/sec
    for c in df.columns:
        lc = c.lower()
        if "time" in lc and ("sec" in lc or lc == "time"):
            return c

    raise ValueError(
        "Could not find frame time column. "
        f"Available columns: {df.columns.tolist()}"
    )


def count_blinks_in_segment(blinks: pd.DataFrame, t_start: float, t_end: float) -> int:
    if blinks.empty:
        return 0

    start_candidates = ["t_start", "start_time", "start_sec", "blink_start", "blink_start_sec"]
    end_candidates = ["t_end", "end_time", "end_sec", "blink_end", "blink_end_sec"]

    start_col = next((c for c in start_candidates if c in blinks.columns), None)
    end_col = next((c for c in end_candidates if c in blinks.columns), None)

    if start_col is None:
        # fallback: any column with start
        start_col = next((c for c in blinks.columns if "start" in c.lower()), None)

    if end_col is None:
        # fallback: any column with end
        end_col = next((c for c in blinks.columns if "end" in c.lower()), None)

    if start_col is None:
        return 0

    # Count blinks whose start falls within segment
    starts = pd.to_numeric(blinks[start_col], errors="coerce")
    return int(((starts >= t_start) & (starts < t_end)).sum())


def summarize_segment_frames(frames: pd.DataFrame, time_col: str, t_start: float, t_end: float) -> dict:
    seg = frames[(frames[time_col] >= t_start) & (frames[time_col] < t_end)].copy()

    out = {
        "frames": int(len(seg)),
    }

    if len(seg) == 0:
        return {
            **out,
            "valid_gaze_frames": 0,
            "valid_gaze_pct": 0.0,
            "gaze_nx_mean": None,
            "gaze_ny_mean": None,
            "gaze_nx_sd": None,
            "gaze_ny_sd": None,
            "ear_mean": None,
            "ear_sd": None,
        }

    if "gaze_valid" in seg.columns:
        valid = seg["gaze_valid"].astype(bool)
    else:
        valid = pd.Series([True] * len(seg), index=seg.index)

    valid_seg = seg[valid].copy()

    out["valid_gaze_frames"] = int(len(valid_seg))
    out["valid_gaze_pct"] = float(len(valid_seg) / len(seg) * 100) if len(seg) else 0.0

    for col in ["gaze_nx", "gaze_ny"]:
        if col in valid_seg.columns and len(valid_seg):
            out[f"{col}_mean"] = float(pd.to_numeric(valid_seg[col], errors="coerce").mean())
            out[f"{col}_sd"] = float(pd.to_numeric(valid_seg[col], errors="coerce").std())
        else:
            out[f"{col}_mean"] = None
            out[f"{col}_sd"] = None

    for col in ["ear"]:
        if col in seg.columns and len(seg):
            out[f"{col}_mean"] = float(pd.to_numeric(seg[col], errors="coerce").mean())
            out[f"{col}_sd"] = float(pd.to_numeric(seg[col], errors="coerce").std())
        else:
            out[f"{col}_mean"] = None
            out[f"{col}_sd"] = None

    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--segments", required=True)
    parser.add_argument("--frames", required=True)
    parser.add_argument("--blinks", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    segments_path = Path(args.segments)
    frames_path = Path(args.frames)
    blinks_path = Path(args.blinks)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    segments = pd.read_csv(segments_path)
    frames = pd.read_csv(frames_path)
    blinks = pd.read_csv(blinks_path) if blinks_path.exists() else pd.DataFrame()

    time_col = pick_time_column(frames)
    frames[time_col] = pd.to_numeric(frames[time_col], errors="coerce")

    rows = []
    for _, row in segments.iterrows():
        t_start = float(row["t_start"])
        t_end = float(row["t_end"])

        metrics = summarize_segment_frames(frames, time_col, t_start, t_end)
        blink_count = count_blinks_in_segment(blinks, t_start, t_end)

        duration = max(t_end - t_start, 0.001)

        out = row.to_dict()
        out.update(metrics)
        out["blink_count"] = blink_count
        out["blink_rate_per_min"] = float(blink_count / duration * 60.0)
        rows.append(out)

    aligned = pd.DataFrame(rows)
    aligned.to_csv(output_path, index=False, encoding="utf-8-sig")

    print(f"Segments: {len(segments)}")
    print(f"Frames: {len(frames)}")
    print(f"Frame time column: {time_col}")
    print(f"Blinks: {len(blinks)}")
    print(f"Saved: {output_path}")

    print("\nSegment valid_gaze_pct:")
    print(aligned["valid_gaze_pct"].describe().to_string())

    print("\nBlink count:")
    print(aligned["blink_count"].describe().to_string())

    low = aligned[aligned["valid_gaze_pct"] < 50]
    print(f"\nSegments with valid_gaze_pct < 50%: {len(low)}")
    if len(low):
        print(low[["segment_id", "t_start", "t_end", "n_words", "valid_gaze_pct", "text"]].head(20).to_string(index=False))


if __name__ == "__main__":
    main()