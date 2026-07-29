#!/usr/bin/env python
# -*- coding: utf-8 -*-

r"""
merge_transcript_segments_v0_2.py

Merge short transcript/caption segments into sentence-like units before linguistic coding.

Changes from v0.1
-----------------
1. Uses a raw docstring to avoid Windows-path SyntaxWarning.
2. Improves text cleanup around quotes and punctuation.
3. Adds conservative repair for missing spaces after transcript joining artifacts
   such as "moreof", "tryingto", "prayeror", "let megive".
4. Keeps v0.1 logic stable: this is still a preprocessing script, not a classifier.

Recommended pilot_004 test
--------------------------
python src\merge_transcript_segments_v0_2.py `
  --input data\pilot_videos\pilot_004\transcript_aligned_metrics.csv `
  --output data\pilot_videos\pilot_004\transcript_aligned_metrics_merged_v0_2_short.csv `
  --min-words 8 `
  --max-duration-sec 8 `
  --max-source-segments 4
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


SCRIPT_VERSION = "v0.2"

END_PUNCT_RE = re.compile(r'[.!?]["”’\')\]]*\s*$')
WORD_RE = re.compile(r"\b[\w']+\b", flags=re.UNICODE)


# Conservative repairs for missing-space artifacts observed after caption merging.
# These are intentionally narrow to avoid damaging ordinary words.
MISSING_SPACE_REPAIRS = [
    (re.compile(r"\bmoreof\b", flags=re.IGNORECASE), "more of"),
    (re.compile(r"\blikewhat\b", flags=re.IGNORECASE), "like what"),
    (re.compile(r"\bbutthey\b", flags=re.IGNORECASE), "but they"),
    (re.compile(r"\btheperson\b", flags=re.IGNORECASE), "the person"),
    (re.compile(r"\btryingto\b", flags=re.IGNORECASE), "trying to"),
    (re.compile(r"\bprayeror\b", flags=re.IGNORECASE), "prayer or"),
    (re.compile(r"\boverand\b", flags=re.IGNORECASE), "over and"),
    (re.compile(r"\bneedand\b", flags=re.IGNORECASE), "need and"),
    (re.compile(r"\bwhenthere\b", flags=re.IGNORECASE), "when there"),
    (re.compile(r"\bandshe\b", flags=re.IGNORECASE), "and she"),
    (re.compile(r"\bletme\b", flags=re.IGNORECASE), "let me"),
    (re.compile(r"\beasilyget\b", flags=re.IGNORECASE), "easily get"),
    (re.compile(r"\bwhatthat\b", flags=re.IGNORECASE), "what that"),
    (re.compile(r"\bthisis\b", flags=re.IGNORECASE), "this is"),
    (re.compile(r"\ballhave\b", flags=re.IGNORECASE), "all have"),
    (re.compile(r"\btheydrop\b", flags=re.IGNORECASE), "they drop"),
    (re.compile(r"\bcalleda\b", flags=re.IGNORECASE), "called a"),
    (re.compile(r"\bthatcan\b", flags=re.IGNORECASE), "that can"),
]


def word_count(text: Any) -> int:
    if pd.isna(text):
        return 0
    return len(WORD_RE.findall(str(text)))


def repair_missing_spaces(text: str) -> str:
    out = text
    for pattern, replacement in MISSING_SPACE_REPAIRS:
        out = pattern.sub(replacement, out)
    return out


def clean_join_text(parts: list[str]) -> str:
    """Join caption fragments while avoiding obvious spacing artifacts."""
    cleaned = []
    for part in parts:
        if part is None:
            continue
        s = str(part).strip()
        if not s:
            continue
        cleaned.append(s)

    if not cleaned:
        return ""

    text = " ".join(cleaned)

    # Normalize whitespace.
    text = re.sub(r"\s+", " ", text)

    # Remove spaces before punctuation.
    text = re.sub(r"\s+([,.!?;:])", r"\1", text)

    # Ensure one space after sentence punctuation if followed by a word/quote.
    text = re.sub(r"([.!?])([A-Za-z])", r"\1 \2", text)
    text = re.sub(r"([.!?])([\"“])", r"\1 \2", text)

    # Normalize spacing around quotes.
    text = re.sub(r',\s*"', ',"', text)
    text = re.sub(r'\?"\s*And\b', '?" And', text, flags=re.IGNORECASE)
    text = re.sub(r'\."\s*Then\b', '." Then', text, flags=re.IGNORECASE)

    # Repair narrow observed missing-space artifacts.
    text = repair_missing_spaces(text)

    # Final whitespace normalization.
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def has_sentence_end(text: str) -> bool:
    return bool(END_PUNCT_RE.search(text.strip()))


def weighted_mean(values: pd.Series, weights: pd.Series) -> float:
    vals = pd.to_numeric(values, errors="coerce")
    w = pd.to_numeric(weights, errors="coerce").fillna(0)

    mask = vals.notna() & (w > 0)
    if not mask.any():
        return float(vals.mean()) if vals.notna().any() else np.nan

    return float(np.average(vals[mask], weights=w[mask]))


def first_non_null(series: pd.Series) -> Any:
    non_null = series.dropna()
    if len(non_null) == 0:
        return np.nan
    return non_null.iloc[0]


def aggregate_chunk(chunk: pd.DataFrame, text_col: str) -> dict[str, Any]:
    out: dict[str, Any] = {}

    out["t_start"] = float(pd.to_numeric(chunk["t_start"], errors="coerce").min())
    out["t_end"] = float(pd.to_numeric(chunk["t_end"], errors="coerce").max())
    out["merged_duration_sec"] = out["t_end"] - out["t_start"]

    merged_text = clean_join_text(chunk[text_col].astype(str).tolist())
    out[text_col] = merged_text
    out["merged_word_count"] = word_count(merged_text)

    if "segment_id" in chunk.columns:
        ids = [str(x) for x in chunk["segment_id"].tolist()]
    else:
        ids = [str(i) for i in chunk.index.tolist()]

    out["source_segment_ids"] = "|".join(ids)
    out["n_source_segments"] = int(len(chunk))

    for col in ["frames", "valid_gaze_frames", "blink_count", "word_count", "n_words"]:
        if col in chunk.columns:
            out[col] = pd.to_numeric(chunk[col], errors="coerce").fillna(0).sum()

    if "frames" in out and "valid_gaze_frames" in out and out["frames"] > 0:
        out["valid_gaze_pct"] = float(out["valid_gaze_frames"] / out["frames"] * 100.0)
    elif "valid_gaze_pct" in chunk.columns:
        out["valid_gaze_pct"] = pd.to_numeric(chunk["valid_gaze_pct"], errors="coerce").mean()

    if "valid_gaze_frames" in chunk.columns:
        gaze_weight_col = "valid_gaze_frames"
    elif "frames" in chunk.columns:
        gaze_weight_col = "frames"
    else:
        gaze_weight_col = None

    mean_like_cols = [
        c for c in chunk.columns
        if c.endswith("_mean") or c in {"gaze_nx", "gaze_ny", "ear", "yaw", "pitch", "roll"}
    ]

    for col in mean_like_cols:
        if col in out:
            continue
        if gaze_weight_col is not None:
            out[col] = weighted_mean(chunk[col], chunk[gaze_weight_col])
        else:
            out[col] = pd.to_numeric(chunk[col], errors="coerce").mean()

    for col in ["gaze_valid", "gaze_nx_valid", "gaze_ny_valid", "face_ok"]:
        if col in chunk.columns and col not in out:
            vals = chunk[col]
            if vals.dtype == bool:
                out[col] = bool(vals.mean() >= 0.5)
            else:
                numeric = pd.to_numeric(vals, errors="coerce")
                out[col] = bool(numeric.mean() >= 0.5) if numeric.notna().any() else first_non_null(vals)

    preserve_first_cols = [
        "video_id",
        "selection_rule",
        "input_file",
        "output_file",
        "window_seconds_requested",
        "step_seconds",
        "min_words",
        "target_words",
        "max_long_gap_seconds",
        "min_gaze_valid_pct",
        "rebase_time",
    ]

    for col in preserve_first_cols:
        if col in chunk.columns and col not in out:
            out[col] = first_non_null(chunk[col])

    skip = set(out.keys()) | {text_col}
    for col in chunk.columns:
        if col in skip:
            continue

        if pd.api.types.is_numeric_dtype(chunk[col]):
            continue

        out[col] = first_non_null(chunk[col])

    return out


def should_flush(
    current_text: str,
    current_words: int,
    current_duration: float,
    n_source_segments: int,
    min_words: int,
    max_duration_sec: float,
    max_source_segments: int,
) -> tuple[bool, str]:
    if current_duration >= max_duration_sec:
        return True, "max_duration_sec"

    if n_source_segments >= max_source_segments:
        return True, "max_source_segments"

    if current_words >= min_words and has_sentence_end(current_text):
        return True, "sentence_end"

    return False, ""


def merge_segments(
    df: pd.DataFrame,
    text_col: str,
    min_words: int,
    max_duration_sec: float,
    max_source_segments: int,
) -> pd.DataFrame:
    required = {"t_start", "t_end", text_col}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    df = df.copy()
    df["t_start"] = pd.to_numeric(df["t_start"], errors="coerce")
    df["t_end"] = pd.to_numeric(df["t_end"], errors="coerce")
    df = df.dropna(subset=["t_start", "t_end"]).sort_values(["t_start", "t_end"]).reset_index(drop=True)

    chunks: list[dict[str, Any]] = []
    buffer_indices: list[int] = []

    for idx, _row in df.iterrows():
        buffer_indices.append(idx)
        chunk = df.loc[buffer_indices]
        merged_text = clean_join_text(chunk[text_col].astype(str).tolist())
        current_words = word_count(merged_text)
        current_duration = float(chunk["t_end"].max() - chunk["t_start"].min())
        n_source_segments = len(buffer_indices)

        flush, reason = should_flush(
            current_text=merged_text,
            current_words=current_words,
            current_duration=current_duration,
            n_source_segments=n_source_segments,
            min_words=min_words,
            max_duration_sec=max_duration_sec,
            max_source_segments=max_source_segments,
        )

        if flush:
            out = aggregate_chunk(chunk, text_col=text_col)
            out["merge_reason"] = reason
            chunks.append(out)
            buffer_indices = []

    if buffer_indices:
        chunk = df.loc[buffer_indices]
        out = aggregate_chunk(chunk, text_col=text_col)
        out["merge_reason"] = "end_of_file"
        chunks.append(out)

    merged = pd.DataFrame(chunks)
    merged.insert(0, "merged_segment_id", range(1, len(merged) + 1))

    if "segment_id" in merged.columns:
        merged = merged.drop(columns=["segment_id"])
    merged.insert(0, "segment_id", merged["merged_segment_id"])

    return merged


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Merge short transcript segments into sentence-like coding units."
    )
    parser.add_argument("--input", required=True, help="Input transcript_aligned_metrics CSV.")
    parser.add_argument("--output", required=True, help="Output merged CSV.")
    parser.add_argument("--text-col", default="text", help="Text column name. Default: text.")
    parser.add_argument("--min-words", type=int, default=8, help="Minimum words before sentence-end flush.")
    parser.add_argument("--max-duration-sec", type=float, default=8.0, help="Maximum merged segment duration.")
    parser.add_argument("--max-source-segments", type=int, default=4, help="Maximum number of source segments per merged segment.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(input_path)
    merged = merge_segments(
        df=df,
        text_col=args.text_col,
        min_words=args.min_words,
        max_duration_sec=args.max_duration_sec,
        max_source_segments=args.max_source_segments,
    )

    merged.to_csv(output_path, index=False, encoding="utf-8-sig")

    print(f"Script version: {SCRIPT_VERSION}")
    print(f"Input: {input_path}")
    print(f"Output: {output_path}")
    print(f"Input rows: {len(df)}")
    print(f"Merged rows: {len(merged)}")
    if len(merged) > 0:
        print(f"Median source segments per merged row: {merged['n_source_segments'].median():.2f}")
        print(f"Mean source segments per merged row: {merged['n_source_segments'].mean():.2f}")
        print(f"Median merged word count: {merged['merged_word_count'].median():.2f}")
        print(f"Mean merged word count: {merged['merged_word_count'].mean():.2f}")
        print(f"Median duration sec: {merged['merged_duration_sec'].median():.2f}")
        print(f"Mean duration sec: {merged['merged_duration_sec'].mean():.2f}")

    print("Done.")


if __name__ == "__main__":
    main()
