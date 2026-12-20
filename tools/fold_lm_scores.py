"""Score each fold's test references with n-gram LMs trained on that fold's training references.

A perplexity predictor for the per-utterance WER regression. For every cross-validation fold,
two KenLM models are estimated on the references the fold's ASR model trained on, and each of
the fold's test utterances is scored by both:

- **pieces**: the fold's own subword tokenizer (for a FOCUS run, the vocabulary learned from
  that fold's training transcripts, as saved in its best-checkpoint), so the LM sees text cut
  the way the ASR decoder cuts it;
- **chars**: characters, with word boundaries as a symbol of their own -- the same text,
  independent of any tokenizer, as a robustness check.

Training on the fold's own training references keeps the LM from ever seeing a test session,
exactly as the ASR model never did. The references come from the folds' test predictions
(normalized, exactly as trained on): the folds partition the corpus, so a fold's training
examples are other folds' test examples.

A sentence's log-probability depends on how finely it is cut, so per-token perplexity is not
comparable between the two units. The scores are therefore normalized by the reference's
characters (bits per character, spaces included) and by its words (bits per word). Both
leave out the end-of-sentence prediction: that one fixed-cost term would otherwise dominate the
rate of a short utterance (it made bits per character fall with duration, rho -0.22). The
`*_log10prob` columns keep the whole sentence, `</s>` included, and `*_eos_log10prob` is the
`</s>` term alone, so the two can be recombined.

Run where KenLM's `lmplz` is installed (circ: `~/bin/lmplz`, see workflows.md). It needs the
`kenlm` Python module and, for the piece models, `transformers`.

Usage:
    python tools/fold_lm_scores.py \\
        --fold 0 <run dir>/test_predictions.jsonl <split dir>/assignment.csv \\
            <run dir>/best-checkpoint \\
        ... (one --fold per fold) \\
        --work-dir outputs/fold_lms --output outputs/regression/lm_scores.csv
"""

import argparse
import csv
import math
import os
import subprocess
import sys

from tools.regression_table import read_csv_rows, read_jsonl

WORD_BOUNDARY = "▁"

LOG2_OF_10 = math.log2(10.0)

COLUMNS = [
    "example",
    "fold",
    "piece_tokens",
    "piece_unk",
    "piece_log10prob",
    "piece_eos_log10prob",
    "piece_bits_per_char",
    "piece_bits_per_word",
    "char_unk",
    "char_log10prob",
    "char_eos_log10prob",
    "char_bits_per_char",
    "char_bits_per_word",
]


def to_characters(text: str) -> str:
    """Render a transcript as space-separated characters, word boundaries as `WORD_BOUNDARY`.

    Args:
        text: A normalized transcript.

    Returns:
        The character sequence KenLM reads, one token per character.
    """
    return " ".join(WORD_BOUNDARY if character == " " else character for character in text)


def to_pieces(text: str, tokenizer) -> str:
    """Render a transcript as its tokenizer ids, each as a KenLM token like `p123`.

    Ids rather than piece strings, so that no piece can collide with KenLM's reserved
    `<s>`, `</s>` and `<unk>` or contain whitespace.

    Args:
        text: A normalized transcript.
        tokenizer: The fold's tokenizer.

    Returns:
        The piece sequence KenLM reads.
    """
    ids = tokenizer(text, add_special_tokens=False).input_ids
    return " ".join(f"p{token_id}" for token_id in ids)


def training_references(
    assignment: list[dict],
    reference_of: dict[str, str],
) -> list[str]:
    """Return the non-empty references of a fold's training examples.

    Args:
        assignment: The fold's assignment rows (`example`, `split`).
        reference_of: Every tested example's normalized reference.

    Returns:
        The references, in assignment order. Training examples no fold tested (filtered
        out by length) and empty references are left out, as training left them out.
    """
    references = []
    for row in assignment:
        if row["split"] != "train":
            continue
        reference = reference_of.get(row["example"], "")
        if reference.strip():
            references.append(reference)
    return references


def bits_per_unit(log10_probability: float, units: int) -> float | str:
    """Convert a sentence's log10 probability to bits per unit (character or word)."""
    if units <= 0:
        return ""
    return round(-log10_probability * LOG2_OF_10 / units, 4)


def estimate_lm(
    lines: list[str],
    order: int,
    arpa_path: str,
    lmplz: str,
    memory: str,
) -> None:
    """Estimate a modified Kneser-Ney ARPA model with KenLM's `lmplz`.

    `--discount_fallback` is passed because a few hundred thousand tokens can leave the
    count-of-counts statistics too sparse for lmplz's discount estimates.
    """
    os.makedirs(os.path.dirname(arpa_path) or ".", exist_ok=True)
    text_path = f"{arpa_path}.txt"
    with open(text_path, "w", encoding="utf-8") as text_file:
        text_file.write("\n".join(lines) + "\n")
    with open(text_path, encoding="utf-8") as text_file, open(arpa_path, "w") as arpa_file:
        subprocess.run(
            [
                lmplz, "-o", str(order), "--discount_fallback",
                "-S", memory, "-T", os.path.dirname(arpa_path) or ".",
            ],
            stdin=text_file,
            stdout=arpa_file,
            check=True,
        )
    os.remove(text_path)


def score(model, line: str) -> tuple[float, float, int]:
    """Score a token line, conditioned on `<s>`, with its `</s>` term kept apart.

    Args:
        model: A `kenlm.Model`.
        line: Space-separated tokens.

    Returns:
        A tuple of (log10 probability of the tokens, log10 probability of `</s>` after them,
        number of unknown tokens).
    """
    # full_scores yields one entry per token, then one for </s>
    scores = list(model.full_scores(line, bos=True, eos=True))
    token_scores = scores[:-1]
    eos_log10_probability = scores[-1][0]
    tokens_log10_probability = 0.0
    unknown = 0
    for log10_probability, _, is_oov in token_scores:
        tokens_log10_probability += log10_probability
        unknown += int(is_oov)
    return tokens_log10_probability, eos_log10_probability, unknown


def score_fold(
    fold_name: str,
    predictions: list[dict],
    assignment: list[dict],
    reference_of: dict[str, str],
    tokenizer,
    args: argparse.Namespace,
) -> list[dict]:
    """Train the fold's piece and character LMs and score its test references."""
    import kenlm

    references = training_references(assignment, reference_of)
    print(
        f"Fold {fold_name}: training LMs on {len(references)} references",
        file=sys.stderr,
    )
    piece_arpa = os.path.join(args.work_dir, f"fold{fold_name}_pieces_{args.piece_order}gram.arpa")
    char_arpa = os.path.join(args.work_dir, f"fold{fold_name}_chars_{args.char_order}gram.arpa")
    estimate_lm(
        [to_pieces(reference, tokenizer) for reference in references],
        args.piece_order, piece_arpa, args.lmplz, args.memory,
    )
    estimate_lm(
        [to_characters(reference) for reference in references],
        args.char_order, char_arpa, args.lmplz, args.memory,
    )
    piece_model = kenlm.Model(piece_arpa)
    char_model = kenlm.Model(char_arpa)

    rows = []
    for record in predictions:
        reference = record["reference"]
        row = {"example": record["example"], "fold": fold_name}
        if not reference.strip():
            # an empty reference has nothing to score; the regression drops these rows
            rows.append({**row, **{column: "" for column in COLUMNS[2:]}})
            continue
        pieces = to_pieces(reference, tokenizer)
        piece_log10, piece_eos_log10, piece_unknown = score(piece_model, pieces)
        char_log10, char_eos_log10, char_unknown = score(char_model, to_characters(reference))
        characters = len(reference)
        words = len(reference.split())
        rows.append({
            **row,
            "piece_tokens": len(pieces.split()),
            "piece_unk": piece_unknown,
            "piece_log10prob": round(piece_log10 + piece_eos_log10, 4),
            "piece_eos_log10prob": round(piece_eos_log10, 4),
            "piece_bits_per_char": bits_per_unit(piece_log10, characters),
            "piece_bits_per_word": bits_per_unit(piece_log10, words),
            "char_unk": char_unknown,
            "char_log10prob": round(char_log10 + char_eos_log10, 4),
            "char_eos_log10prob": round(char_eos_log10, 4),
            "char_bits_per_char": bits_per_unit(char_log10, characters),
            "char_bits_per_word": bits_per_unit(char_log10, words),
        })
    return rows


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--fold",
        nargs=4,
        action="append",
        required=True,
        metavar=("NAME", "PREDICTIONS", "ASSIGNMENT", "TOKENIZER"),
        help="A fold's name, test_predictions.jsonl, assignment.csv and tokenizer directory",
    )
    parser.add_argument("--piece-order", type=int, default=4)
    # the PyPI `kenlm` module is compiled with KENLM_MAX_ORDER=6 and cannot load a 7-gram
    parser.add_argument("--char-order", type=int, default=6)
    parser.add_argument("--lmplz", default="lmplz", help="Path to KenLM's lmplz binary")
    parser.add_argument("--memory", default="4G", help="lmplz -S memory budget")
    parser.add_argument("--work-dir", default="outputs/fold_lms", help="Where ARPA files go")
    parser.add_argument("--output", default="outputs/regression/lm_scores.csv")
    return parser.parse_args()


def main() -> None:
    """Train and score every fold, then write one row per test utterance."""
    from transformers import AutoTokenizer

    args = parse_args()
    folds = [
        (name, read_jsonl(predictions), read_csv_rows(assignment), tokenizer_dir)
        for name, predictions, assignment, tokenizer_dir in args.fold
    ]
    reference_of = {
        record["example"]: record["reference"]
        for _, predictions, _, _ in folds
        for record in predictions
    }

    rows = []
    for name, predictions, assignment, tokenizer_dir in folds:
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir)
        rows.extend(score_fold(name, predictions, assignment, reference_of, tokenizer, args))

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {args.output}", file=sys.stderr)


if __name__ == "__main__":
    main()
