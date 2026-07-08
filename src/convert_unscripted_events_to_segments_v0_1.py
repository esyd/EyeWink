import argparse
from pathlib import Path

import pandas as pd


def clean_word(x):
    if pd.isna(x):
        return ""
    x = str(x).strip()
    if x.lower() in {"nan", "<nan>"}:
        return ""
    return x


def build_segments(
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
    last_word_end = None

    def flush(reason):
        nonlocal current_words, segment_start, segment_end, token_start, token_end, last_word_end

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
        last_word_end = None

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
        last_word_end = end

        duration_now = segment_end - segment_start

        if len(current_words) >= max_words:
            flush("max_words")
        elif duration_now >= max_duration_sec and len(current_words) >= min_words:
            flush("max_duration")

    flush("end_of_file")

    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Path to *_events.tsv")
    parser.add_argument("--output", required=True, help="Output CSV path")
    parser.add_argument("--min-words", type=int, default=6)
    parser.add_argument("--max-words", type=int, default=25)
    parser.add_argument("--max-duration-sec", type=float, default=8.0)
    parser.add_argument("--pause-break-sec", type=float, default=0.7)
    parser.add_argument("--hard-pause-break-sec", type=float, default=1.2)
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    events = pd.read_csv(input_path, sep="\t")

    segments = build_segments(
        events,
        min_words=args.min_words,
        max_words=args.max_words,
        max_duration_sec=args.max_duration_sec,
        pause_break_sec=args.pause_break_sec,
        hard_pause_break_sec=args.hard_pause_break_sec,
    )

    segments.to_csv(output_path, index=False, encoding="utf-8-sig")

    print(f"Input events: {len(events)}")
    print(f"Output segments: {len(segments)}")
    if len(segments):
        print("Words per segment:")
        print(segments["n_words"].describe().to_string())
        print("\nDuration per segment:")
        print(segments["segment_duration_sec"].describe().to_string())
        print("\nSegment reasons:")
        print(segments["segment_reason"].value_counts().to_string())
        print(f"\nSaved: {output_path}")


if __name__ == "__main__":
    main()