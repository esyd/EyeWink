import argparse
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


def build_initial_segments(
    events: pd.DataFrame,
    min_words: int = 6,
    max_words: int = 25,
    max_duration_sec: float = 8.0,
    pause_break_sec: float = 0.7,
    hard_pause_break_sec: float = 1.2,
) -> pd.DataFrame:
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

    def flush(reason):
        nonlocal current_words, segment_start, segment_end, token_start, token_end

        if not current_words:
            return

        rows.append(
            {
                "segment_id": len(rows) + 1,
                "t_start": float(segment_start),
                "t_end": float(segment_end),
                "text": " ".join(current_words),
                "n_words": len(current_words),
                "segment_duration_sec": float(segment_end - segment_start),
                "source_token_start": token_start,
                "source_token_end": token_end,
                "segment_reason": reason,
            }
        )

        current_words = []
        segment_start = None
        segment_end = None
        token_start = None
        token_end = None

    for _, row in events.iterrows():
        etype = row.get("event_type")

        if etype == "pause":
            pause_dur = row["duration"]

            if current_words and pd.notna(pause_dur):
                if pause_dur >= hard_pause_break_sec:
                    flush(f"hard_pause_{pause_dur:.2f}s")
                elif pause_dur >= pause_break_sec and len(current_words) >= min_words:
                    flush(f"pause_{pause_dur:.2f}s")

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
            flush("max_words")
        elif duration_now >= max_duration_sec and len(current_words) >= min_words:
            flush("max_duration")

    flush("end_of_file")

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


def merge_two_segments(left: dict, right: dict, reason: str) -> dict:
    merged = left.copy()

    merged["t_start"] = float(left["t_start"])
    merged["t_end"] = float(right["t_end"])
    merged["text"] = (
        f"{str(left['text']).strip()} {str(right['text']).strip()}"
    ).strip()

    merged["n_words"] = int(left["n_words"]) + int(right["n_words"])
    merged["segment_duration_sec"] = float(right["t_end"]) - float(left["t_start"])
    merged["source_token_start"] = left["source_token_start"]
    merged["source_token_end"] = right["source_token_end"]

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
):
    current_text = str(current["text"])
    next_text = str(next_seg["text"])

    current_words = int(current["n_words"])
    next_words = int(next_seg["n_words"])

    proposed_words = current_words + next_words
    proposed_duration = float(next_seg["t_end"]) - float(current["t_start"])

    if proposed_words > max_merged_words or proposed_duration > max_merged_duration_sec:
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

        still_strong = merged["text"].astype(str).apply(ends_with_strong_incomplete)
        still_weak = merged["text"].astype(str).apply(ends_with_weak_incomplete)

        print(f"Segments still ending in strong incomplete marker: {int(still_strong.sum())}")
        print(f"Segments still ending in weak incomplete marker: {int(still_weak.sum())}")

        print(f"\nSaved: {output_path}")


if __name__ == "__main__":
    main()
