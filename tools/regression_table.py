"""Build the per-utterance table for the WER regression over cross-validation folds.

One row per test utterance of every fold: its error counts (the outcome), and the predictors
that need nothing beyond files already on disk -- no audio processing and no language model.

- **Outcome**: substitutions, deletions, insertions, their sum `errors`, `ref_words` (the
  offset), and the character-level `char_edits` / `ref_chars`.
- **Utterance**: duration, speech rate (reference words per second), the segment's index in
  its recording, and whether it is a long-span piece cut by forced alignment
  (`{recording}_{segment}_{piece}.wav`).
- **Vocabulary**: out-of-vocabulary tokens against the fold's *training* references, so a
  test utterance is scored only against what its own model trained on.
- **Recording / session** (from the metadata): session, dyad (`conversation`), speakers,
  transcriber, batch, date, chunk, and the recording's sample rate from the WAV headers.
- **Exposure**: hours of the utterance's dyad and transcriber in the fold's training split,
  and the dyad's and session's total hours, so exposure can be separated from size.
- **LM scores** (optional, `--lm-scores`): the per-fold n-gram scores from
  `tools/fold_lm_scores.py`, joined by example.

Training references come from the folds' test predictions themselves: the folds partition
the corpus, so every training example of one fold is a test example of another. Examples a
fold never tested (dropped by a length filter) are left out of training vocabulary and
exposure alike, which matches what training saw, since the same filters drop them there.

Usage:
    python tools/regression_table.py \\
        --fold 0 outputs/test_predictions/sesscv-f0.jsonl outputs/splits/sesscv-f0.csv \\
        ... (one --fold per fold) \\
        --metadata data/zulu/metadata.csv \\
        --headers outputs/zulu_wav_headers.csv \\
        --durations outputs/zulu_v2_examples.csv \\
        --output outputs/regression/utterances.csv
"""

import argparse
import csv
import json
import os
import re
import sys
from collections import defaultdict

EXAMPLE_PATTERN = re.compile(r"^([0-9a-f]{32})_(\d+)(?:_(\d+))?\.wav$")

COLUMNS = [
    "fold",
    "example",
    "recording",
    "segment_index",
    "piece_index",
    "is_long_span_piece",
    "session",
    "dyad",
    "speakers",
    "transcriber",
    "batch",
    "date",
    "chunk",
    "sample_rate",
    "duration_s",
    "ref_words",
    "ref_chars",
    "substitutions",
    "deletions",
    "insertions",
    "errors",
    "char_edits",
    "speech_rate_wps",
    "oov_tokens",
    "oov_rate",
    "dyad_train_hours",
    "dyad_total_hours",
    "transcriber_train_hours",
    "session_hours",
    "fold_train_hours",
]


def parse_example(name: str) -> tuple[str, int, int | None]:
    """Split an example file name into its recording, segment index and piece index.

    Args:
        name: Audio basename, `{recording}_{segment}.wav` or `{recording}_{segment}_{piece}.wav`.

    Returns:
        The recording id, the segment index, and the piece index (None for an uncut segment).

    Raises:
        ValueError: If the name does not follow either pattern.
    """
    match = EXAMPLE_PATTERN.match(name)
    if match is None:
        raise ValueError(f"Unexpected example name: {name!r}")
    piece = match.group(3)
    return match.group(1), int(match.group(2)), None if piece is None else int(piece)


def read_jsonl(path: str) -> list[dict]:
    """Read a JSON Lines file."""
    with open(path, encoding="utf-8") as jsonl_file:
        return [json.loads(line) for line in jsonl_file if line.strip()]


def read_csv_rows(path: str) -> list[dict]:
    """Read a CSV file into a list of row dicts."""
    with open(path, newline="", encoding="utf-8") as csv_file:
        return list(csv.DictReader(csv_file))


def build_rows(
    folds: list[tuple[str, list[dict], list[dict]]],
    metadata: dict[str, dict],
    sample_rates: dict[str, str],
    durations: dict[str, float],
) -> list[dict]:
    """Assemble one row per test utterance of every fold.

    Args:
        folds: Per fold, its name, its test prediction records and its assignment rows
            (`example`, `split`).
        metadata: Metadata rows keyed by recording id.
        sample_rates: Sample rate keyed by recording id.
        durations: Audio duration in seconds keyed by example name.

    Returns:
        The rows, with the keys in `COLUMNS`, in fold then prediction-file order.

    Raises:
        ValueError: If an example is tested by two folds, or a fold's test prediction is not
            assigned to that fold's test split.
    """
    # the folds partition the corpus, so their test references cover every example
    reference_of: dict[str, str] = {}
    for _, predictions, _ in folds:
        for record in predictions:
            if record["example"] in reference_of:
                raise ValueError(f"{record['example']} is tested by more than one fold")
            reference_of[record["example"]] = record["reference"]

    def dyad_of(example: str) -> str:
        return metadata[parse_example(example)[0]]["conversation"]

    def transcriber_of(example: str) -> str:
        return metadata[parse_example(example)[0]]["transcriber"]

    def session_of(example: str) -> str:
        return metadata[parse_example(example)[0]]["session"]

    dyad_total_hours: dict[str, float] = defaultdict(float)
    session_hours: dict[str, float] = defaultdict(float)
    for example in reference_of:
        dyad_total_hours[dyad_of(example)] += durations[example] / 3600.0
        session_hours[session_of(example)] += durations[example] / 3600.0

    rows = []
    for fold_name, predictions, assignment in folds:
        split_of = {row["example"]: row["split"] for row in assignment}
        # examples the fold's model trained on; ones no fold tested were filtered out
        train_examples = [
            example
            for example, split in split_of.items()
            if split == "train" and example in reference_of
        ]
        dropped = sum(
            1
            for example, split in split_of.items()
            if split == "train" and example not in reference_of
        )
        if dropped:
            print(
                f"Fold {fold_name}: {dropped} training example(s) have no reference "
                f"(filtered out); left out of vocabulary and exposure",
                file=sys.stderr,
            )

        vocabulary = set()
        dyad_train_hours: dict[str, float] = defaultdict(float)
        transcriber_train_hours: dict[str, float] = defaultdict(float)
        for example in train_examples:
            vocabulary.update(reference_of[example].split())
            dyad_train_hours[dyad_of(example)] += durations[example] / 3600.0
            transcriber_train_hours[transcriber_of(example)] += durations[example] / 3600.0
        fold_train_hours = sum(durations[example] for example in train_examples) / 3600.0

        for record in predictions:
            example = record["example"]
            if split_of.get(example) != "test":
                raise ValueError(
                    f"Fold {fold_name}: {example} is predicted but assigned to "
                    f"{split_of.get(example)!r}, not test"
                )
            recording, segment_index, piece_index = parse_example(example)
            meta = metadata[recording]
            tokens = record["reference"].split()
            oov_tokens = sum(1 for token in tokens if token not in vocabulary)
            duration = durations[example]
            errors = record["substitutions"] + record["deletions"] + record["insertions"]
            rows.append({
                "fold": fold_name,
                "example": example,
                "recording": recording,
                "segment_index": segment_index,
                "piece_index": "" if piece_index is None else piece_index,
                "is_long_span_piece": int(piece_index is not None),
                "session": meta["session"],
                "dyad": meta["conversation"],
                "speakers": meta["speakers"],
                "transcriber": meta["transcriber"],
                "batch": meta["batch"],
                "date": meta["date"],
                "chunk": meta["chunk"],
                "sample_rate": sample_rates.get(recording, ""),
                "duration_s": round(duration, 3),
                "ref_words": record["ref_words"],
                "ref_chars": record["ref_chars"],
                "substitutions": record["substitutions"],
                "deletions": record["deletions"],
                "insertions": record["insertions"],
                "errors": errors,
                "char_edits": record["char_edits"],
                "speech_rate_wps": round(record["ref_words"] / duration, 4) if duration else "",
                "oov_tokens": oov_tokens,
                "oov_rate": round(oov_tokens / len(tokens), 4) if tokens else "",
                "dyad_train_hours": round(dyad_train_hours[meta["conversation"]], 4),
                "dyad_total_hours": round(dyad_total_hours[meta["conversation"]], 4),
                "transcriber_train_hours": round(transcriber_train_hours[meta["transcriber"]], 4),
                "session_hours": round(session_hours[meta["session"]], 4),
                "fold_train_hours": round(fold_train_hours, 4),
            })
    return rows


def join_columns(rows: list[dict], extra_rows: list[dict]) -> list[str]:
    """Add another table's columns to `rows`, matched by `example`, in place.

    Args:
        rows: The regression rows.
        extra_rows: Rows with an `example` key and further columns; a `fold` column, if
            present, must agree with the regression row's.

    Returns:
        The added column names, in `extra_rows`' order.

    Raises:
        ValueError: If an example has no extra row, or the folds disagree.
    """
    extra_of = {row["example"]: row for row in extra_rows}
    added = [column for column in extra_rows[0] if column not in ("example", "fold")]
    for row in rows:
        extra = extra_of.get(row["example"])
        if extra is None:
            raise ValueError(f"No extra row for {row['example']}")
        if "fold" in extra and str(extra["fold"]) != str(row["fold"]):
            raise ValueError(
                f"{row['example']}: fold {extra['fold']} in the extra table, "
                f"{row['fold']} in the regression table"
            )
        for column in added:
            row[column] = extra[column]
    return added


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--fold",
        nargs=3,
        action="append",
        required=True,
        metavar=("NAME", "PREDICTIONS", "ASSIGNMENT"),
        help="A fold's name, its test_predictions.jsonl and its split assignment.csv",
    )
    parser.add_argument("--metadata", default="data/zulu/metadata.csv")
    parser.add_argument("--headers", default="outputs/zulu_wav_headers.csv")
    parser.add_argument("--durations", default="outputs/zulu_v2_examples.csv")
    parser.add_argument(
        "--lm-scores",
        default=None,
        help="Optional CSV from tools/fold_lm_scores.py, joined by example",
    )
    parser.add_argument("--output", default="outputs/regression/utterances.csv")
    return parser.parse_args()


def main() -> None:
    """Write the regression table."""
    args = parse_args()
    metadata = {row["recording"]: row for row in read_csv_rows(args.metadata)}
    sample_rates = {row["recording"]: row["sample_rate"] for row in read_csv_rows(args.headers)}
    durations = {
        row["example"]: float(row["duration"]) for row in read_csv_rows(args.durations)
    }
    folds = [
        (name, read_jsonl(predictions_path), read_csv_rows(assignment_path))
        for name, predictions_path, assignment_path in args.fold
    ]

    rows = build_rows(folds, metadata, sample_rates, durations)
    columns = list(COLUMNS)
    if args.lm_scores:
        columns += join_columns(rows, read_csv_rows(args.lm_scores))

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {args.output}", file=sys.stderr)


if __name__ == "__main__":
    main()
