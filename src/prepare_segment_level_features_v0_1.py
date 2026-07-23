from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


VERSION = "v0.1"


def safe_rate_per_min(count: pd.Series, duration_sec: pd.Series) -> pd.Series:
    duration_sec = pd.to_numeric(duration_sec, errors="coerce")
    count = pd.to_numeric(count, errors="coerce")

    out = np.where(
        duration_sec > 0,
        count / duration_sec * 60.0,
        np.nan,
    )
    return pd.Series(out, index=count.index)


def add_duration_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    if "segment_duration_sec" not in df.columns:
        if {"start_sec", "end_sec"}.issubset(df.columns):
            df["segment_duration_sec"] = df["end_sec"] - df["start_sec"]
        elif {"t_start", "t_end"}.issubset(df.columns):
            df["segment_duration_sec"] = df["t_end"] - df["t_start"]
        else:
            raise ValueError(
                "Could not compute segment_duration_sec. "
                "Need segment_duration_sec or start/end time columns."
            )

    df["segment_duration_sec"] = pd.to_numeric(df["segment_duration_sec"], errors="coerce")
    df["segment_duration_min"] = df["segment_duration_sec"] / 60.0

    return df


def add_rate_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    count_duration_pairs = [
        ("refined_blink_count_all", "segment_duration_sec", "refined_blink_rate_per_min_all"),
        ("refined_blink_count_speech", "speech_duration_sec", "refined_blink_rate_per_min_speech"),
        (
            "refined_blink_count_internal_pause",
            "internal_pause_total_sec",
            "refined_blink_rate_per_min_internal_pause",
        ),
        (
            "blink_containing_episode_count_all",
            "segment_duration_sec",
            "blink_containing_episode_rate_per_min_all",
        ),
        (
            "blink_containing_episode_count_speech",
            "speech_duration_sec",
            "blink_containing_episode_rate_per_min_speech",
        ),
        (
            "blink_containing_episode_count_internal_pause",
            "internal_pause_total_sec",
            "blink_containing_episode_rate_per_min_internal_pause",
        ),
    ]

    if "speech_duration_sec" not in df.columns:
        if "internal_pause_total_sec" in df.columns:
            df["speech_duration_sec"] = df["segment_duration_sec"] - pd.to_numeric(
                df["internal_pause_total_sec"], errors="coerce"
            ).fillna(0.0)
        else:
            df["speech_duration_sec"] = df["segment_duration_sec"]

    for count_col, duration_col, rate_col in count_duration_pairs:
        if count_col in df.columns and duration_col in df.columns:
            df[rate_col] = safe_rate_per_min(df[count_col], df[duration_col])
        else:
            df[rate_col] = np.nan

    return df


def add_qc_flags(
    df: pd.DataFrame,
    min_duration_sec: float,
    min_frames_all: int,
    min_valid_gaze_pct: float,
    max_uncertain_episode_count: int,
) -> pd.DataFrame:
    df = df.copy()

    if "frames_all" not in df.columns:
        df["frames_all"] = np.nan

    if "valid_gaze_pct_all" not in df.columns:
        df["valid_gaze_pct_all"] = np.nan

    if "blink_containing_episode_count_all" not in df.columns:
        df["blink_containing_episode_count_all"] = 0

    df["qc_duration_ok"] = df["segment_duration_sec"] >= min_duration_sec
    df["qc_frames_ok"] = pd.to_numeric(df["frames_all"], errors="coerce") >= min_frames_all
    df["qc_gaze_ok"] = pd.to_numeric(df["valid_gaze_pct_all"], errors="coerce") >= min_valid_gaze_pct
    df["qc_uncertain_blink_episode_ok"] = (
        pd.to_numeric(df["blink_containing_episode_count_all"], errors="coerce").fillna(0)
        <= max_uncertain_episode_count
    )

    df["qc_include_primary"] = (
        df["qc_duration_ok"]
        & df["qc_frames_ok"]
        & df["qc_gaze_ok"]
    )

    df["qc_include_strict"] = (
        df["qc_include_primary"]
        & df["qc_uncertain_blink_episode_ok"]
    )

    return df


def add_basic_normalized_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    if {"refined_blink_count_all", "n_words"}.issubset(df.columns):
        words = pd.to_numeric(df["n_words"], errors="coerce")
        blinks = pd.to_numeric(df["refined_blink_count_all"], errors="coerce")
        df["refined_blink_count_per_100_words"] = np.where(
            words > 0,
            blinks / words * 100.0,
            np.nan,
        )
    else:
        df["refined_blink_count_per_100_words"] = np.nan

    if {"n_words", "segment_duration_sec"}.issubset(df.columns):
        words = pd.to_numeric(df["n_words"], errors="coerce")
        duration = pd.to_numeric(df["segment_duration_sec"], errors="coerce")
        df["speech_rate_words_per_min"] = np.where(
            duration > 0,
            words / duration * 60.0,
            np.nan,
        )
    else:
        df["speech_rate_words_per_min"] = np.nan

    return df


def add_centered_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    to_center = [
        "segment_duration_sec",
        "n_words",
        "speech_rate_words_per_min",
        "valid_gaze_pct_all",
        "gaze_nx_mean_all",
        "gaze_ny_mean_all",
        "ear_mean_all",
        "refined_blink_rate_per_min_all",
        "refined_blink_count_per_100_words",
        "blink_containing_episode_rate_per_min_all",
    ]

    for col in to_center:
        if col in df.columns:
            numeric = pd.to_numeric(df[col], errors="coerce")
            df[f"{col}_centered"] = numeric - numeric.mean(skipna=True)

    return df


def write_metadata(
    path: Path,
    input_path: Path,
    output_path: Path,
    df: pd.DataFrame,
    min_duration_sec: float,
    min_frames_all: int,
    min_valid_gaze_pct: float,
    max_uncertain_episode_count: int,
) -> None:
    rows = [
        ("script_version", VERSION),
        ("input_path", str(input_path)),
        ("output_path", str(output_path)),
        ("rows", len(df)),
        ("min_duration_sec", min_duration_sec),
        ("min_frames_all", min_frames_all),
        ("min_valid_gaze_pct", min_valid_gaze_pct),
        ("max_uncertain_episode_count", max_uncertain_episode_count),
        ("qc_include_primary_n", int(df["qc_include_primary"].sum())),
        ("qc_include_primary_pct", float(df["qc_include_primary"].mean() * 100.0)),
        ("qc_include_strict_n", int(df["qc_include_strict"].sum())),
        ("qc_include_strict_pct", float(df["qc_include_strict"].mean() * 100.0)),
        (
            "primary_qc_rule",
            "segment_duration_sec >= min_duration_sec AND frames_all >= min_frames_all AND valid_gaze_pct_all >= min_valid_gaze_pct",
        ),
        (
            "strict_qc_rule",
            "primary_qc_rule AND blink_containing_episode_count_all <= max_uncertain_episode_count",
        ),
    ]

    pd.DataFrame(rows, columns=["key", "value"]).to_csv(path, index=False, encoding="utf-8-sig")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Aligned segment-level CSV.")
    parser.add_argument("--output", required=True, help="Prepared segment-level feature CSV.")
    parser.add_argument("--metadata-output", required=True, help="Metadata CSV.")

    parser.add_argument("--min-duration-sec", type=float, default=2.0)
    parser.add_argument("--min-frames-all", type=int, default=50)
    parser.add_argument("--min-valid-gaze-pct", type=float, default=70.0)
    parser.add_argument("--max-uncertain-episode-count", type=int, default=1)

    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)
    metadata_path = Path(args.metadata_output)

    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(input_path)

    df = add_duration_columns(df)
    df = add_rate_columns(df)
    df = add_basic_normalized_features(df)
    df = add_qc_flags(
        df,
        min_duration_sec=args.min_duration_sec,
        min_frames_all=args.min_frames_all,
        min_valid_gaze_pct=args.min_valid_gaze_pct,
        max_uncertain_episode_count=args.max_uncertain_episode_count,
    )
    df = add_centered_features(df)

    df.to_csv(output_path, index=False, encoding="utf-8-sig")

    write_metadata(
        path=metadata_path,
        input_path=input_path,
        output_path=output_path,
        df=df,
        min_duration_sec=args.min_duration_sec,
        min_frames_all=args.min_frames_all,
        min_valid_gaze_pct=args.min_valid_gaze_pct,
        max_uncertain_episode_count=args.max_uncertain_episode_count,
    )

    print(f"Saved prepared features: {output_path}")
    print(f"Saved metadata: {metadata_path}")

    print("\n=== Rows ===")
    print(len(df))

    print("\n=== QC counts ===")
    print("qc_include_primary:", int(df["qc_include_primary"].sum()))
    print("qc_include_strict:", int(df["qc_include_strict"].sum()))

    print("\n=== QC exclusions ===")
    print("duration failed:", int((~df["qc_duration_ok"]).sum()))
    print("frames failed:", int((~df["qc_frames_ok"]).sum()))
    print("gaze failed:", int((~df["qc_gaze_ok"]).sum()))
    print("uncertain episode failed:", int((~df["qc_uncertain_blink_episode_ok"]).sum()))

    print("\n=== Main feature summary ===")
    summary_cols = [
        "segment_duration_sec",
        "n_words",
        "speech_rate_words_per_min",
        "valid_gaze_pct_all",
        "refined_blink_count_all",
        "refined_blink_rate_per_min_all",
        "refined_blink_count_per_100_words",
        "blink_containing_episode_count_all",
        "blink_containing_episode_rate_per_min_all",
    ]
    existing = [c for c in summary_cols if c in df.columns]
    print(df[existing].describe().round(3).to_string())

    print("\n=== Segments excluded by primary QC ===")
    excluded = df[~df["qc_include_primary"]].copy()
    cols = [
        "segment_id",
        "segment_duration_sec",
        "frames_all",
        "valid_gaze_pct_all",
        "refined_blink_count_all",
        "text",
    ]
    existing_cols = [c for c in cols if c in excluded.columns]
    if len(excluded) == 0:
        print("None")
    else:
        print(excluded[existing_cols].to_string(index=False))


if __name__ == "__main__":
    main()