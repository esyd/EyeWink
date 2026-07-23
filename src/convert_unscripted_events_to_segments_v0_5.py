import argparse
import json
import re
from pathlib import Path

import pandas as pd


def clean_word(x):
    if pd.isna(x):
        return ""
    x = str(x).strip()
    if x.lower() in {"nan", "<nan>"}:
        return ""
    return x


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
    - hard pauses always flush the current segment;
    - max_duration_sec is a soft upper bound checked after adding a word;
    - short fragments are retained and can be filtered later by explicit QC;
    - exact pause intervals are preserved for later linguistic merging and
      speech-only/pause-only behavioral alignment.
    """
    events = events.copy()
    events["onset"] = pd.to_numeric(events["onset"], errors="coerce")
    events["duration"] = pd.to_numeric(events["duration"], errors="coerce")
    events["end"] = events["onset"] + events["duration"]
    events = events.sort_values(["onset", "event_type"]).reset_index(drop=True)

    rows = []
    current_words = []
    segment_start = None
    segment_end = None
    token_start = None
    token_end = None

    pending_preceding_pause = None

    def flush(reason, following_pause=None):
        nonlocal current_words, segment_start, segment_end
        nonlocal token_start, token_end, pending_preceding_pause

        if not current_words:
            return

        base_segment_id = len(rows) + 1

        preceding_pause_sec = (
            float(pending_preceding_pause["duration"])
            if pending_preceding_pause
            else 0.0
        )
        preceding_pause_start_sec = (
            float(pending_preceding_pause["start"])
            if pending_preceding_pause
            else None
        )
        preceding_pause_end_sec = (
            float(pending_preceding_pause["end"])
            if pending_preceding_pause
            else None
        )

        following_pause_sec = (
            float(following_pause["duration"])
            if following_pause
            else 0.0
        )
        following_pause_start_sec = (
            float(following_pause["start"])
            if following_pause
            else None
        )
        following_pause_end_sec = (
            float(following_pause["end"])
            if following_pause
            else None
        )

        rows.append(
            {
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

                "preceding_pause_sec": preceding_pause_sec,
                "preceding_pause_start_sec": preceding_pause_start_sec,
                "preceding_pause_end_sec": preceding_pause_end_sec,

                "following_pause_sec": following_pause_sec,
                "following_pause_start_sec": following_pause_start_sec,
                "following_pause_end_sec": following_pause_end_sec,

                "internal_pause_count": 0,
                "internal_pause_total_sec": 0.0,
                "internal_pause_max_sec": 0.0,
                "internal_pause_durations_sec": "[]",
                "internal_pause_intervals_json": "[]",
            }
        )

        current_words = []
        segment_start = None
        segment_end = None
        token_start = None
        token_end = None
        pending_preceding_pause = following_pause.copy() if following_pause else None

    for _, row in events.iterrows():
        etype = row.get("event_type")

        if etype == "pause":
            pause_dur = row["duration"]
            pause_start = row["onset"]
            pause_end = row["end"]

            if (
                current_words
                and pd.notna(pause_dur)
                and pd.notna(pause_start)
                and pd.notna(pause_end)
            ):
                pause = {
                    "start": float(pause_start),
                    "end": float(pause_end),
                    "duration": float(pause_dur),
                }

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

            continue

        if etype != "word":
            continue

        word = clean_word(row.get("ort"))
        if not word:
            continue

        onset = row["onset"]
        end = row["end"]
        token = row.get("token")

        if pd.isna(onset) or pd.isna(end):
            continue

        if not current_words:
            segment_start = onset
            token_start = token

        current_words.append(word)
        segment_end = end
        token_end = token

        duration_now = segment_end - segment_start

        if len(current_words) >= max_words:
            flush("max_words", following_pause=None)
        elif duration_now >= max_duration_sec and len(current_words) >= min_words:
            flush("max_duration", following_pause=None)

    flush("end_of_file", following_pause=None)

    return pd.DataFrame(rows)


STRONG_TRAILING_PATTERNS = [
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
]

WEAK_TRAILING_PATTERNS = [
    r"\bund\s*$",
    r"\baber\s*$",
    r"\boder\s*$",
    r"\bdann\s*$",
    r"\bauch\s*$",
]

LEADING_CONTINUATION_PATTERNS = [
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
]


def matches_any(text: str, patterns: list[str]) -> bool:
    text = str(text).strip().lower()
    return any(re.search(pattern, text) for pattern in patterns)


def ends_with_strong_incomplete(text: str) -> bool:
    return matches_any(text, STRONG_TRAILING_PATTERNS)


def ends_with_weak_incomplete(text: str) -> bool:
    return matches_any(text, WEAK_TRAILING_PATTERNS)


def starts_as_continuation(text: str) -> bool:
    return matches_any(text, LEADING_CONTINUATION_PATTERNS)


def boundary_pause_from_segments(left: dict, right: dict):
    """
    Recover the exact pause interval between adjacent source segments.

    Preference:
    1. left following-pause interval,
    2. right preceding-pause interval.

    Returns None when the boundary was created by max_words/max_duration
    rather than by a pause.
    """
    left_duration = float(left.get("following_pause_sec", 0.0) or 0.0)
    left_start = left.get("following_pause_start_sec")
    left_end = left.get("following_pause_end_sec")

    if (
        left_duration > 0
        and pd.notna(left_start)
        and pd.notna(left_end)
    ):
        return {
            "start": float(left_start),
            "end": float(left_end),
            "duration": left_duration,
        }

    right_duration = float(right.get("preceding_pause_sec", 0.0) or 0.0)
    right_start = right.get("preceding_pause_start_sec")
    right_end = right.get("preceding_pause_end_sec")

    if (
        right_duration > 0
        and pd.notna(right_start)
        and pd.notna(right_end)
    ):
        return {
            "start": float(right_start),
            "end": float(right_end),
            "duration": right_duration,
        }

    return None


def merge_two_segments(left: dict, right: dict, reason: str) -> dict:
    """
    Merge two linguistic segments while preserving exact internal pause
    intervals for later behavioral alignment.
    """
    merged = left.copy()

    left_internal = parse_json_list(
        left.get("internal_pause_intervals_json", "[]")
    )
    right_internal = parse_json_list(
        right.get("internal_pause_intervals_json", "[]")
    )

    boundary_pause = boundary_pause_from_segments(left, right)

    internal_pauses = list(left_internal)
    if boundary_pause is not None:
        internal_pauses.append(boundary_pause)
    internal_pauses.extend(right_internal)

    internal_pauses = sorted(
        internal_pauses,
        key=lambda x: float(x["start"]),
    )

    internal_durations = [
        float(item["duration"])
        for item in internal_pauses
    ]

    merged["t_start"] = float(left["t_start"])
    merged["t_end"] = float(right["t_end"])
    merged["text"] = (
        f"{str(left['text']).strip()} {str(right['text']).strip()}"
    ).strip()

    merged["n_words"] = int(left["n_words"]) + int(right["n_words"])
    merged["segment_duration_sec"] = float(right["t_end"]) - float(left["t_start"])
    merged["source_token_start"] = left["source_token_start"]
    merged["source_token_end"] = right["source_token_end"]

    left_ids = str(left.get("base_segment_ids", left.get("segment_id", "")))
    right_ids = str(right.get("base_segment_ids", right.get("segment_id", "")))
    merged["base_segment_ids"] = f"{left_ids}|{right_ids}"
    merged["n_source_segments"] = (
        int(left.get("n_source_segments", 1))
        + int(right.get("n_source_segments", 1))
    )

    merged["preceding_pause_sec"] = float(
        left.get("preceding_pause_sec", 0.0) or 0.0
    )
    merged["preceding_pause_start_sec"] = left.get(
        "preceding_pause_start_sec"
    )
    merged["preceding_pause_end_sec"] = left.get(
        "preceding_pause_end_sec"
    )

    merged["following_pause_sec"] = float(
        right.get("following_pause_sec", 0.0) or 0.0
    )
    merged["following_pause_start_sec"] = right.get(
        "following_pause_start_sec"
    )
    merged["following_pause_end_sec"] = right.get(
        "following_pause_end_sec"
    )

    merged["internal_pause_count"] = len(internal_pauses)
    merged["internal_pause_total_sec"] = float(sum(internal_durations))
    merged["internal_pause_max_sec"] = (
        float(max(internal_durations))
        if internal_durations
        else 0.0
    )
    merged["internal_pause_durations_sec"] = json_dumps_compact(
        internal_durations
    )
    merged["internal_pause_intervals_json"] = json_dumps_compact(
        internal_pauses
    )

    left_reason = str(left.get("segment_reason", ""))
    right_reason = str(right.get("segment_reason", ""))
    merged["segment_reason"] = f"{left_reason}|{right_reason}|{reason}"

    return merged


def should_merge(
    current: dict,
    next_seg: dict,
    short_segment_words: int,
    weak_pair_max_words: int,
    max_merged_words: int,
    max_merged_duration_sec: float,
    max_merge_boundary_pause_sec: float,
):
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

    current_strong = ends_with_strong_incomplete(current_text)
    current_weak = ends_with_weak_incomplete(current_text)
    next_continuation = starts_as_continuation(next_text)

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
        output = []
        merges_this_pass = 0
        i = 0

        while i < len(records):
            current = records[i]

            if i == len(records) - 1:
                output.append(current)
                i += 1
                continue

            next_seg = records[i + 1]

            merge_ok, merge_reason = should_merge(
                current=current,
                next_seg=next_seg,
                short_segment_words=short_segment_words,
                weak_pair_max_words=weak_pair_max_words,
                max_merged_words=max_merged_words,
                max_merged_duration_sec=max_merged_duration_sec,
                max_merge_boundary_pause_sec=max_merge_boundary_pause_sec,
            )

            if merge_ok:
                merged = merge_two_segments(
                    current,
                    next_seg,
                    f"{merge_reason}_pass{pass_no}",
                )
                output.append(merged)
                merges_this_pass += 1
                i += 2
            else:
                output.append(current)
                i += 1

        records = output

        if merges_this_pass == 0:
            break

    result = pd.DataFrame(records)

    if result.empty:
        return result

    result = result.reset_index(drop=True)
    result["segment_id"] = range(1, len(result) + 1)

    return result


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)

    parser.add_argument("--min-words", type=int, default=6)
    parser.add_argument("--max-words", type=int, default=25)
    parser.add_argument("--max-duration-sec", type=float, default=8.0)
    parser.add_argument("--pause-break-sec", type=float, default=0.7)
    parser.add_argument("--hard-pause-break-sec", type=float, default=1.2)

    parser.add_argument("--short-segment-words", type=int, default=10)
    parser.add_argument("--weak-pair-max-words", type=int, default=30)
    parser.add_argument("--max-merged-words", type=int, default=40)
    parser.add_argument("--max-merged-duration-sec", type=float, default=14.0)

    parser.add_argument(
        "--max-merge-boundary-pause-sec",
        type=float,
        default=0.9,
        help=(
            "Do not merge adjacent segments when the exact pause between "
            "them exceeds this threshold. Default: 0.9 sec."
        ),
    )

    parser.add_argument("--max-merge-passes", type=int, default=4)

    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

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
        short_segment_words=args.short_segment_words,
        weak_pair_max_words=args.weak_pair_max_words,
        max_merged_words=args.max_merged_words,
        max_merged_duration_sec=args.max_merged_duration_sec,
        max_merge_boundary_pause_sec=args.max_merge_boundary_pause_sec,
        max_passes=args.max_merge_passes,
    )

    merged.to_csv(output_path, index=False, encoding="utf-8-sig")

    print(f"Input events: {len(events)}")
    print(f"Initial segments: {len(initial)}")
    print(f"Final merged segments: {len(merged)}")
    print(f"Merged away: {len(initial) - len(merged)}")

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

        still_strong = merged["text"].astype(str).apply(
            ends_with_strong_incomplete
        )
        still_weak = merged["text"].astype(str).apply(
            ends_with_weak_incomplete
        )

        print(
            "\nSegments still ending in strong incomplete marker: "
            f"{int(still_strong.sum())}"
        )
        print(
            "Segments still ending in weak incomplete marker: "
            f"{int(still_weak.sum())}"
        )

        print(f"\nSaved: {output_path}")


if __name__ == "__main__":
    main()
