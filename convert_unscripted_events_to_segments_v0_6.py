#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Convert word/pause events from an unscripted transcript into analysis segments.

Version: v0.6

Key conventions
---------------
1. Every valid pause interval is preserved:
   - pauses that trigger a segment boundary are stored as following/preceding
     boundary pauses;
   - pauses that do not trigger a boundary are stored as internal pauses.
2. A pause occurring after a max-word or max-duration flush is attached to the
   already completed left segment and to the next segment as a boundary pause.
3. Initial segmentation is based on pauses, word count, and duration.
4. Optional conservative lexical merging is language-specific.
5. Exact internal pause intervals are retained for later speech/pause-specific
   behavioral alignment.

Default profile
---------------
The default lexical profile is English ("en"). Use --language de for the
German pilot rules, or --language none to disable lexical merging.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Iterable

import pandas as pd


VERSION = "v0.6"
REQUIRED_COLUMNS = {"event_type", "onset", "duration"}


LANGUAGE_PATTERNS: dict[str, dict[str, list[str]]] = {
    "en": {
        "strong_trailing": [
            r"\bbecause\s*$",
            r"\bthat\s*$",
            r"\bif\s*$",
            r"\bwhen\s*$",
            r"\bwhile\s*$",
            r"\balthough\s*$",
            r"\bthough\s*$",
            r"\bunless\s*$",
            r"\bwhereas\s*$",
            r"\bthan\s*$",
            r"\bto\s*$",
            r"\bof\s*$",
            r"\bfor\s*$",
            r"\bwith\s*$",
            r"\bfrom\s*$",
            r"\bin\s*$",
            r"\bon\s*$",
            r"\bat\s*$",
            r"\bby\s*$",
            r"\bas\s*$",
            r"\ba\s*$",
            r"\ban\s*$",
            r"\bthe\s*$",
            r"\bi\s*$",
            r"\byou\s*$",
            r"\bhe\s*$",
            r"\bshe\s*$",
            r"\bwe\s*$",
            r"\bthey\s*$",
        ],
        "weak_trailing": [
            r"\band\s*$",
            r"\bbut\s*$",
            r"\bor\s*$",
            r"\bthen\s*$",
            r"\balso\s*$",
            r"\bso\s*$",
        ],
        "leading_continuation": [
            r"^\s*because\b",
            r"^\s*that\b",
            r"^\s*if\b",
            r"^\s*when\b",
            r"^\s*while\b",
            r"^\s*although\b",
            r"^\s*though\b",
            r"^\s*unless\b",
            r"^\s*whereas\b",
            r"^\s*and\b",
            r"^\s*but\b",
            r"^\s*or\b",
            r"^\s*so\b",
            r"^\s*then\b",
            r"^\s*to\b",
        ],
    },
    "de": {
        "strong_trailing": [
            r"\bweil\s*$",
            r"\bdass\s*$",
            r"\bwenn\s*$",
            r"\bsondern\s*$",
            r"\bin\s*$",
            r"\bzu\s*$",
            r"\bmit\s*$",
            r"\bvon\s*$",
            r"\bfür\s*$",
            r"\bauf\s*$",
            r"\bwo\s*$",
            r"\bals\s*$",
            r"\ban der\s*$",
            r"\bauf dem\s*$",
            r"\bmit dem\s*$",
            r"\bein\s*$",
            r"\beine\s*$",
            r"\beinen\s*$",
            r"\beinem\s*$",
            r"\bder\s*$",
            r"\bdie\s*$",
            r"\bdas\s*$",
            r"\bich\s*$",
            r"\bman\s*$",
            r"\bdu\s*$",
        ],
        "weak_trailing": [
            r"\bund\s*$",
            r"\baber\s*$",
            r"\boder\s*$",
            r"\bdann\s*$",
            r"\bauch\s*$",
        ],
        "leading_continuation": [
            r"^\s*bisschen\b",
            r"^\s*so viel\b",
            r"^\s*sehr schnell\b",
            r"^\s*du halt\b",
            r"^\s*halt\b",
            r"^\s*zu bleiben\b",
            r"^\s*zu gehen\b",
            r"^\s*weil\b",
            r"^\s*dass\b",
            r"^\s*wenn\b",
            r"^\s*sondern\b",
        ],
    },
    "none": {
        "strong_trailing": [],
        "weak_trailing": [],
        "leading_continuation": [],
    },
}


def clean_word(value) -> str:
    if pd.isna(value):
        return ""
    text = str(value).strip()
    if text.lower() in {"nan", "<nan>"}:
        return ""
    return text


def json_dumps_compact(value) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def parse_json_list(value) -> list:
    if isinstance(value, list):
        return value
    if pd.isna(value):
        return []

    text = str(value).strip()
    if not text:
        return []

    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, list) else []
    except (json.JSONDecodeError, TypeError, ValueError):
        return []


def validate_events(events: pd.DataFrame) -> None:
    missing = REQUIRED_COLUMNS - set(events.columns)
    if missing:
        raise ValueError(f"Events file missing required columns: {sorted(missing)}")

    word_rows = events["event_type"].astype(str).str.strip().str.lower().eq("word")
    if word_rows.any() and "ort" not in events.columns:
        raise ValueError("Events file contains word rows but is missing column 'ort'.")


def make_pause(start, end, duration=None) -> dict | None:
    try:
        start_f = float(start)
        end_f = float(end)
    except (TypeError, ValueError):
        return None

    if pd.isna(start_f) or pd.isna(end_f) or end_f <= start_f:
        return None

    if duration is None or pd.isna(duration):
        duration_f = end_f - start_f
    else:
        try:
            duration_f = float(duration)
        except (TypeError, ValueError):
            duration_f = end_f - start_f

    if duration_f <= 0:
        duration_f = end_f - start_f

    return {
        "start": start_f,
        "end": end_f,
        "duration": duration_f,
    }


def normalize_pause_intervals(pauses: Iterable[dict]) -> list[dict]:
    """
    Sort pauses and merge overlapping/touching intervals to avoid double-counting.
    """
    clean: list[dict] = []
    for item in pauses:
        if not isinstance(item, dict):
            continue
        pause = make_pause(
            item.get("start", item.get("start_sec")),
            item.get("end", item.get("end_sec")),
            item.get("duration"),
        )
        if pause is not None:
            clean.append(pause)

    clean.sort(key=lambda item: (item["start"], item["end"]))
    if not clean:
        return []

    merged = [clean[0].copy()]
    for pause in clean[1:]:
        previous = merged[-1]
        if pause["start"] <= previous["end"]:
            previous["end"] = max(previous["end"], pause["end"])
            previous["duration"] = previous["end"] - previous["start"]
        else:
            merged.append(pause.copy())

    return merged


def combine_boundary_pauses(first: dict | None, second: dict | None) -> dict | None:
    pauses = normalize_pause_intervals(
        [pause for pause in [first, second] if pause is not None]
    )
    if not pauses:
        return None

    # With no intervening word event, treat multiple pause annotations as one
    # boundary span from the earliest start to the latest end.
    start = min(item["start"] for item in pauses)
    end = max(item["end"] for item in pauses)
    return {
        "start": start,
        "end": end,
        "duration": end - start,
    }


def pause_columns(prefix: str, pause: dict | None) -> dict:
    return {
        f"{prefix}_pause_sec": float(pause["duration"]) if pause else 0.0,
        f"{prefix}_pause_start_sec": float(pause["start"]) if pause else None,
        f"{prefix}_pause_end_sec": float(pause["end"]) if pause else None,
    }


def internal_pause_columns(pauses: Iterable[dict]) -> dict:
    normalized = normalize_pause_intervals(pauses)
    durations = [float(item["duration"]) for item in normalized]
    return {
        "internal_pause_count": len(normalized),
        "internal_pause_total_sec": float(sum(durations)),
        "internal_pause_max_sec": float(max(durations)) if durations else 0.0,
        "internal_pause_durations_sec": json_dumps_compact(durations),
        "internal_pause_intervals_json": json_dumps_compact(normalized),
    }


def build_initial_segments(
    events: pd.DataFrame,
    min_words: int = 6,
    max_words: int = 25,
    max_duration_sec: float = 8.0,
    pause_break_sec: float = 0.7,
    hard_pause_break_sec: float = 1.2,
) -> pd.DataFrame:
    """
    Build initial segments from word and pause events.

    Methodological conventions:
    - a hard pause always flushes a non-empty current segment;
    - a medium pause flushes when the current segment has at least min_words;
    - every non-boundary pause inside a segment is retained as an internal pause;
    - a pause after a max-word/max-duration flush is attached retrospectively
      to the completed left segment and prospectively to the next segment;
    - max_duration_sec is a soft upper bound checked after adding a word;
    - short fragments are retained for explicit later QC.
    """
    validate_events(events)

    work = events.copy()
    work["_source_order"] = range(len(work))
    work["event_type"] = (
        work["event_type"].astype(str).str.strip().str.lower()
    )
    work["onset"] = pd.to_numeric(work["onset"], errors="coerce")
    work["duration"] = pd.to_numeric(work["duration"], errors="coerce")
    work["end"] = work["onset"] + work["duration"]
    work = work.sort_values(
        ["onset", "_source_order"], kind="stable", na_position="last"
    ).reset_index(drop=True)

    rows: list[dict] = []
    current_words: list[str] = []
    current_internal_pauses: list[dict] = []
    segment_start = None
    segment_end = None
    token_start = None
    token_end = None
    pending_preceding_pause: dict | None = None

    def flush(reason: str, following_pause: dict | None = None) -> None:
        nonlocal current_words, current_internal_pauses
        nonlocal segment_start, segment_end, token_start, token_end
        nonlocal pending_preceding_pause

        if not current_words:
            return

        base_segment_id = len(rows) + 1
        row = {
            "segment_id": base_segment_id,
            "base_segment_ids": str(base_segment_id),
            "n_source_segments": 1,
            "t_start": float(segment_start),
            "t_end": float(segment_end),
            "text": " ".join(current_words),
            "n_words": len(current_words),
            "segment_duration_sec": float(segment_end - segment_start),
            "source_token_start": token_start,
            "source_token_end": token_end,
            "segment_reason": reason,
            **pause_columns("preceding", pending_preceding_pause),
            **pause_columns("following", following_pause),
            **internal_pause_columns(current_internal_pauses),
        }
        rows.append(row)

        current_words = []
        current_internal_pauses = []
        segment_start = None
        segment_end = None
        token_start = None
        token_end = None
        pending_preceding_pause = (
            following_pause.copy() if following_pause else None
        )

    def register_pause_between_segments(pause: dict) -> None:
        """
        Preserve a pause encountered while no current word segment is open.

        This occurs, for example, after a max_words/max_duration flush.
        """
        nonlocal pending_preceding_pause

        combined = combine_boundary_pauses(pending_preceding_pause, pause)
        pending_preceding_pause = combined

        if rows:
            existing = make_pause(
                rows[-1].get("following_pause_start_sec"),
                rows[-1].get("following_pause_end_sec"),
                rows[-1].get("following_pause_sec"),
            )
            combined_left = combine_boundary_pauses(existing, pause)
            rows[-1].update(pause_columns("following", combined_left))

    for _, event in work.iterrows():
        event_type = event.get("event_type")

        if event_type == "pause":
            pause = make_pause(
                event.get("onset"),
                event.get("end"),
                event.get("duration"),
            )
            if pause is None:
                continue

            if not current_words:
                register_pause_between_segments(pause)
                continue

            if pause["duration"] >= hard_pause_break_sec:
                flush(
                    reason=f"hard_pause_{pause['duration']:.2f}s",
                    following_pause=pause,
                )
            elif (
                pause["duration"] >= pause_break_sec
                and len(current_words) >= min_words
            ):
                flush(
                    reason=f"pause_{pause['duration']:.2f}s",
                    following_pause=pause,
                )
            else:
                current_internal_pauses.append(pause)

            continue

        if event_type != "word":
            continue

        word = clean_word(event.get("ort"))
        if not word:
            continue

        onset = event.get("onset")
        end = event.get("end")
        token = event.get("token")

        if pd.isna(onset) or pd.isna(end):
            continue

        if not current_words:
            segment_start = float(onset)
            token_start = token

        current_words.append(word)
        segment_end = float(end)
        token_end = token

        duration_now = float(segment_end - segment_start)

        if len(current_words) >= max_words:
            flush("max_words", following_pause=None)
        elif (
            duration_now >= max_duration_sec
            and len(current_words) >= min_words
        ):
            flush("max_duration", following_pause=None)

    flush("end_of_file", following_pause=None)
    return pd.DataFrame(rows)


def matches_any(text: str, patterns: list[str]) -> bool:
    normalized = str(text).strip().lower()
    return any(re.search(pattern, normalized) for pattern in patterns)


def lexical_flags(text: str, language: str) -> tuple[bool, bool, bool]:
    patterns = LANGUAGE_PATTERNS[language]
    return (
        matches_any(text, patterns["strong_trailing"]),
        matches_any(text, patterns["weak_trailing"]),
        matches_any(text, patterns["leading_continuation"]),
    )


def boundary_pause_from_segments(left: dict, right: dict) -> dict | None:
    left_pause = make_pause(
        left.get("following_pause_start_sec"),
        left.get("following_pause_end_sec"),
        left.get("following_pause_sec"),
    )
    right_pause = make_pause(
        right.get("preceding_pause_start_sec"),
        right.get("preceding_pause_end_sec"),
        right.get("preceding_pause_sec"),
    )
    return combine_boundary_pauses(left_pause, right_pause)


def merge_two_segments(left: dict, right: dict, reason: str) -> dict:
    merged = left.copy()

    left_internal = parse_json_list(
        left.get("internal_pause_intervals_json", "[]")
    )
    right_internal = parse_json_list(
        right.get("internal_pause_intervals_json", "[]")
    )
    boundary_pause = boundary_pause_from_segments(left, right)

    all_internal = list(left_internal)
    if boundary_pause is not None:
        all_internal.append(boundary_pause)
    all_internal.extend(right_internal)
    all_internal = normalize_pause_intervals(all_internal)

    merged["t_start"] = float(left["t_start"])
    merged["t_end"] = float(right["t_end"])
    merged["text"] = (
        f"{str(left['text']).strip()} {str(right['text']).strip()}"
    ).strip()
    merged["n_words"] = int(left["n_words"]) + int(right["n_words"])
    merged["segment_duration_sec"] = (
        float(right["t_end"]) - float(left["t_start"])
    )
    merged["source_token_start"] = left["source_token_start"]
    merged["source_token_end"] = right["source_token_end"]

    left_ids = str(left.get("base_segment_ids", left.get("segment_id", "")))
    right_ids = str(right.get("base_segment_ids", right.get("segment_id", "")))
    merged["base_segment_ids"] = f"{left_ids}|{right_ids}"
    merged["n_source_segments"] = (
        int(left.get("n_source_segments", 1))
        + int(right.get("n_source_segments", 1))
    )

    merged.update(
        pause_columns(
            "preceding",
            make_pause(
                left.get("preceding_pause_start_sec"),
                left.get("preceding_pause_end_sec"),
                left.get("preceding_pause_sec"),
            ),
        )
    )
    merged.update(
        pause_columns(
            "following",
            make_pause(
                right.get("following_pause_start_sec"),
                right.get("following_pause_end_sec"),
                right.get("following_pause_sec"),
            ),
        )
    )
    merged.update(internal_pause_columns(all_internal))

    left_reason = str(left.get("segment_reason", ""))
    right_reason = str(right.get("segment_reason", ""))
    merged["segment_reason"] = f"{left_reason}|{right_reason}|{reason}"
    return merged


def should_merge(
    current: dict,
    next_seg: dict,
    language: str,
    short_segment_words: int,
    weak_pair_max_words: int,
    max_merged_words: int,
    max_merged_duration_sec: float,
    max_merge_boundary_pause_sec: float,
) -> tuple[bool, str | None]:
    current_text = str(current["text"])
    next_text = str(next_seg["text"])

    current_words = int(current["n_words"])
    next_words = int(next_seg["n_words"])
    proposed_words = current_words + next_words
    proposed_duration = float(next_seg["t_end"]) - float(current["t_start"])

    if proposed_words > max_merged_words:
        return False, None
    if proposed_duration > max_merged_duration_sec:
        return False, None

    boundary_pause = boundary_pause_from_segments(current, next_seg)
    boundary_pause_sec = (
        float(boundary_pause["duration"])
        if boundary_pause is not None
        else 0.0
    )
    if boundary_pause_sec > max_merge_boundary_pause_sec:
        return False, None

    if language == "none":
        return False, None

    current_strong, current_weak, _ = lexical_flags(
        current_text, language
    )
    _, _, next_continuation = lexical_flags(next_text, language)

    if current_strong:
        return True, "merge_strong_trailing_incomplete"

    if next_continuation and (
        current_words < short_segment_words
        or next_words < short_segment_words
        or proposed_words <= weak_pair_max_words
    ):
        return True, "merge_leading_continuation"

    if current_weak and (
        current_words < short_segment_words
        or next_words < short_segment_words
        or proposed_words <= weak_pair_max_words
    ):
        return True, "merge_weak_trailing_incomplete"

    return False, None


def merge_fragmented_segments_iteratively(
    segments: pd.DataFrame,
    language: str = "en",
    short_segment_words: int = 10,
    weak_pair_max_words: int = 30,
    max_merged_words: int = 40,
    max_merged_duration_sec: float = 14.0,
    max_merge_boundary_pause_sec: float = 0.9,
    max_passes: int = 4,
) -> pd.DataFrame:
    records = segments.to_dict("records")

    if not records:
        return segments.copy()

    for pass_no in range(1, max_passes + 1):
        output: list[dict] = []
        merges_this_pass = 0
        index = 0

        while index < len(records):
            current = records[index]

            if index == len(records) - 1:
                output.append(current)
                index += 1
                continue

            next_seg = records[index + 1]
            merge_ok, merge_reason = should_merge(
                current=current,
                next_seg=next_seg,
                language=language,
                short_segment_words=short_segment_words,
                weak_pair_max_words=weak_pair_max_words,
                max_merged_words=max_merged_words,
                max_merged_duration_sec=max_merged_duration_sec,
                max_merge_boundary_pause_sec=max_merge_boundary_pause_sec,
            )

            if merge_ok:
                output.append(
                    merge_two_segments(
                        current,
                        next_seg,
                        f"{merge_reason}_pass{pass_no}",
                    )
                )
                merges_this_pass += 1
                index += 2
            else:
                output.append(current)
                index += 1

        records = output
        if merges_this_pass == 0:
            break

    result = pd.DataFrame(records)
    if result.empty:
        return result

    result = result.reset_index(drop=True)
    result["segment_id"] = range(1, len(result) + 1)
    return result


def write_metadata(
    path: Path,
    args: argparse.Namespace,
    input_rows: int,
    initial: pd.DataFrame,
    merged: pd.DataFrame,
) -> None:
    rows = [
        ("script_version", VERSION),
        ("language", args.language),
        ("input_event_rows", input_rows),
        ("initial_segments", len(initial)),
        ("final_segments", len(merged)),
        ("segments_merged_away", len(initial) - len(merged)),
        ("min_words", args.min_words),
        ("max_words", args.max_words),
        ("max_duration_sec", args.max_duration_sec),
        ("pause_break_sec", args.pause_break_sec),
        ("hard_pause_break_sec", args.hard_pause_break_sec),
        ("short_segment_words", args.short_segment_words),
        ("weak_pair_max_words", args.weak_pair_max_words),
        ("max_merged_words", args.max_merged_words),
        ("max_merged_duration_sec", args.max_merged_duration_sec),
        ("max_merge_boundary_pause_sec", args.max_merge_boundary_pause_sec),
        ("max_merge_passes", args.max_merge_passes),
        (
            "pause_preservation_rule",
            "all valid pauses preserved as boundary or internal intervals",
        ),
    ]
    pd.DataFrame(rows, columns=["key", "value"]).to_csv(
        path, index=False, encoding="utf-8-sig"
    )


def validate_args(args: argparse.Namespace) -> None:
    if args.min_words < 1:
        raise ValueError("--min-words must be >= 1.")
    if args.max_words < args.min_words:
        raise ValueError("--max-words must be >= --min-words.")
    if args.max_duration_sec <= 0:
        raise ValueError("--max-duration-sec must be > 0.")
    if args.pause_break_sec < 0 or args.hard_pause_break_sec < 0:
        raise ValueError("Pause thresholds must be >= 0.")
    if args.hard_pause_break_sec < args.pause_break_sec:
        raise ValueError(
            "--hard-pause-break-sec must be >= --pause-break-sec."
        )
    if args.max_merged_words < args.max_words:
        raise ValueError(
            "--max-merged-words must be >= --max-words."
        )
    if args.max_merged_duration_sec < args.max_duration_sec:
        raise ValueError(
            "--max-merged-duration-sec must be >= --max-duration-sec."
        )
    if args.max_merge_boundary_pause_sec < 0:
        raise ValueError("--max-merge-boundary-pause-sec must be >= 0.")
    if args.max_merge_passes < 0:
        raise ValueError("--max-merge-passes must be >= 0.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--metadata-output", default=None)

    parser.add_argument(
        "--language",
        choices=sorted(LANGUAGE_PATTERNS),
        default="en",
        help="Lexical merge profile. Default: en.",
    )

    parser.add_argument("--min-words", type=int, default=6)
    parser.add_argument("--max-words", type=int, default=25)
    parser.add_argument("--max-duration-sec", type=float, default=8.0)
    parser.add_argument("--pause-break-sec", type=float, default=0.7)
    parser.add_argument("--hard-pause-break-sec", type=float, default=1.2)

    parser.add_argument("--short-segment-words", type=int, default=10)
    parser.add_argument("--weak-pair-max-words", type=int, default=30)
    parser.add_argument("--max-merged-words", type=int, default=40)
    parser.add_argument("--max-merged-duration-sec", type=float, default=14.0)
    parser.add_argument("--max-merge-boundary-pause-sec", type=float, default=0.9)
    parser.add_argument("--max-merge-passes", type=int, default=4)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    validate_args(args)

    input_path = Path(args.input)
    output_path = Path(args.output)
    metadata_path = (
        Path(args.metadata_output)
        if args.metadata_output
        else output_path.with_name(
            f"{output_path.stem}_metadata_v0_6.csv"
        )
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)

    events = pd.read_csv(input_path, sep="\t")
    initial = build_initial_segments(
        events=events,
        min_words=args.min_words,
        max_words=args.max_words,
        max_duration_sec=args.max_duration_sec,
        pause_break_sec=args.pause_break_sec,
        hard_pause_break_sec=args.hard_pause_break_sec,
    )
    merged = merge_fragmented_segments_iteratively(
        segments=initial,
        language=args.language,
        short_segment_words=args.short_segment_words,
        weak_pair_max_words=args.weak_pair_max_words,
        max_merged_words=args.max_merged_words,
        max_merged_duration_sec=args.max_merged_duration_sec,
        max_merge_boundary_pause_sec=args.max_merge_boundary_pause_sec,
        max_passes=args.max_merge_passes,
    )

    merged.to_csv(output_path, index=False, encoding="utf-8-sig")
    write_metadata(
        path=metadata_path,
        args=args,
        input_rows=len(events),
        initial=initial,
        merged=merged,
    )

    print(f"Input events: {len(events)}")
    print(f"Initial segments: {len(initial)}")
    print(f"Final merged segments: {len(merged)}")
    print(f"Merged away: {len(initial) - len(merged)}")
    print(f"Language profile: {args.language}")

    if len(merged):
        print("\nWords per segment:")
        print(merged["n_words"].describe().to_string())

        print("\nDuration per segment:")
        print(merged["segment_duration_sec"].describe().to_string())

        reasons = merged["segment_reason"].astype(str).str.contains("merge_")
        print("\nMerge reasons:")
        print(f"Segments involving merge: {int(reasons.sum())}")

        print("\nInternal pauses preserved:")
        print(
            "Segments with internal pauses: "
            f"{int((merged['internal_pause_count'] > 0).sum())}"
        )
        print(
            "Total preserved internal pauses: "
            f"{int(merged['internal_pause_count'].sum())}"
        )
        print(
            "Maximum preserved internal pause: "
            f"{merged['internal_pause_max_sec'].max():.3f} sec"
        )

    print(f"\nSaved segments: {output_path}")
    print(f"Saved metadata: {metadata_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
