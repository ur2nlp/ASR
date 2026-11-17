"""Which errors does training on transcriber T remove? Matched-pair LOTO error analysis.

For each held-out transcriber T, the with-T and without-T runs decode the same test
utterances (T's own transcriptions), so their errors can be compared utterance by utterance.
Reads the per-utterance `test_predictions.jsonl` of each run (fetched into
`--predictions-dir` as `{experiment_id}.jsonl`) and asks three questions:

1. **What kind of errors go away?** Each hypothesis is aligned to its reference at the word
   level (Levenshtein, stdlib) and consecutive edits are grouped into *error regions*. Each
   region is classified, first match wins:

   - `spacing`: same letters, different word boundaries (`kodwa ke` / `kodwake`)
   - `filler`: every word on both sides is a filler/backchannel (`FILLERS`)
   - `spelling`: a near miss -- character edit distance of the space-free strings at most
     `--near-miss` of the longer one (`koda` / `kodwa`, `hayi` / `ayi`, `ngyabonga`)
   - `deletion`, `insertion`, `substitution`: everything else, by which side is empty

   A region's edit count is its contribution to the WER numerator, so the per-class
   differences (with-T minus without-T, per 100 reference words) sum exactly to the WER gap.
   A region mixing a near miss with an unrelated word is classed by the whole region.

2. **Are T's distinctive words the ones fixed?** Reference tokens are binned by T's
   weighted log-odds z from `transcriber_terms.py --text label` (`--terms`): `T-favored`
   (z >= `--z-threshold`), `T-avoided` (z <= -threshold), `neutral`, and `rare for T` (not
   in T's rows: used in too few of T's sessions). Token error rate (a token is an error when
   it is not aligned as a match) is compared between the arms per bin.

3. **Are T's sub-word habits the ones fixed?** For T's top character 4-gram groups from
   `--char-ngrams 4 --text label` (`--ngrams`), the error rate of reference tokens containing
   the group's top n-gram, with and without T.

Confidence intervals resample T's test *sessions* (from `--metadata`) with replacement:
utterances in a session share speakers and topic, so they are not independent.

Caveat: the term scores were computed over each transcriber's whole corpus, test sessions
included, so T's test set helped define "T-favored"; T's test half is ~5 h of 9-46 h.

Results go to stdout and to CSVs in `--output-dir`. Standard library only.

With `--rules`, references and hypotheses are first rewritten by a variant-rule file
(`tools/find_variants.py`), so the same tables can be read after normalization.

Usage:
    python tools/loto_error_analysis.py
    python tools/loto_error_analysis.py --suffix=-nofocus --output-dir outputs/loto_errors_nofocus
"""

import argparse
import csv
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from src.variant_rules import VariantRules
from tools.transcriber_terms import word_ngrams

# hand-made from the label-level filler spellings in .claude/zulu_loto.md
FILLERS = {
    "a",
    "aa",
    "ah",
    "ahh",
    "e",
    "ee",
    "eeh",
    "eh",
    "ehe",
    "ehh",
    "ehhe",
    "hm",
    "hmm",
    "hhe",
    "m",
    "mh",
    "mhh",
    "mhm",
    "mm",
    "mmh",
    "mmhm",
    "oh",
    "ohh",
    "ohho",
    "uh",
    "uhm",
    "um",
    "ya",
    "yah",
    "yeah",
    "yha",
}

CLASSES = ["spacing", "filler", "spelling", "deletion", "insertion", "substitution"]
Z_BINS = ["T-favored", "neutral", "T-avoided", "rare for T"]
ARMS = ["wo", "w"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--predictions-dir", type=Path, default=Path("outputs/test_predictions"))
    parser.add_argument("--prefix", default="loto2", help="experiment id prefix of the grid")
    parser.add_argument(
        "--suffix",
        default="",
        help="experiment id suffix selecting the pair, e.g. '' (FOCUS) or '-nofocus'",
    )
    parser.add_argument("--metadata", type=Path, default=Path("data/zulu/metadata.csv"))
    parser.add_argument(
        "--terms",
        type=Path,
        default=Path("outputs/transcriber_terms_label.csv"),
    )
    parser.add_argument(
        "--ngrams",
        type=Path,
        default=Path("outputs/transcriber_ngrams4_label.csv"),
    )
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/loto_errors"))
    parser.add_argument("--near-miss", type=float, default=0.25)
    parser.add_argument("--z-threshold", type=float, default=2.0)
    parser.add_argument("--ngram-groups", type=int, default=12)
    parser.add_argument("--top-words", type=int, default=15)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument(
        "--rules",
        type=Path,
        default=None,
        help="variant-rule JSON (src/variant_rules.py) applied to references and hypotheses",
    )
    return parser.parse_args()


def align_words(
    reference: list[str],
    hypothesis: list[str],
) -> list[tuple[str, str | None, str | None]]:
    """Align two word sequences with unit-cost Levenshtein edits.

    Ties in the backtrace prefer a diagonal step (match or substitution), then a deletion,
    then an insertion; the edit count is the same for every optimal path.

    Returns:
        A list of `(op, ref_word, hyp_word)` in order, `op` one of `match`, `sub`, `del`,
        `ins`; the absent side of a deletion or insertion is None.
    """
    num_ref = len(reference)
    num_hyp = len(hypothesis)
    # cost[i][j]: edits turning reference[:i] into hypothesis[:j]
    cost = [[0] * (num_hyp + 1) for _ in range(num_ref + 1)]
    for i in range(1, num_ref + 1):
        cost[i][0] = i
    for j in range(1, num_hyp + 1):
        cost[0][j] = j
    for i in range(1, num_ref + 1):
        for j in range(1, num_hyp + 1):
            diagonal = cost[i - 1][j - 1]
            if reference[i - 1] != hypothesis[j - 1]:
                diagonal += 1
            cost[i][j] = min(diagonal, cost[i - 1][j] + 1, cost[i][j - 1] + 1)

    ops = []
    i = num_ref
    j = num_hyp
    while i > 0 or j > 0:
        if i > 0 and j > 0:
            same = reference[i - 1] == hypothesis[j - 1]
            diagonal = cost[i - 1][j - 1] + (0 if same else 1)
            if cost[i][j] == diagonal:
                ops.append(("match" if same else "sub", reference[i - 1], hypothesis[j - 1]))
                i -= 1
                j -= 1
                continue
        if i > 0 and cost[i][j] == cost[i - 1][j] + 1:
            ops.append(("del", reference[i - 1], None))
            i -= 1
        else:
            ops.append(("ins", None, hypothesis[j - 1]))
            j -= 1
    ops.reverse()
    return ops


def char_distance(first: str, second: str) -> int:
    """Levenshtein distance between two strings."""
    previous = list(range(len(second) + 1))
    for i, first_char in enumerate(first, start=1):
        current = [i]
        for j, second_char in enumerate(second, start=1):
            substitution = previous[j - 1] + (first_char != second_char)
            current.append(min(substitution, previous[j] + 1, current[j - 1] + 1))
        previous = current
    return previous[-1]


def error_regions(
    ops: list[tuple[str, str | None, str | None]],
) -> list[tuple[list[str], list[str], int]]:
    """Group consecutive non-match ops into regions of `(ref_words, hyp_words, edits)`."""
    regions = []
    ref_words: list[str] = []
    hyp_words: list[str] = []
    edits = 0
    for op, ref_word, hyp_word in ops + [("match", None, None)]:
        if op == "match":
            if edits > 0:
                regions.append((ref_words, hyp_words, edits))
            ref_words = []
            hyp_words = []
            edits = 0
            continue
        edits += 1
        if ref_word is not None:
            ref_words.append(ref_word)
        if hyp_word is not None:
            hyp_words.append(hyp_word)
    return regions


def classify_region(ref_words: list[str], hyp_words: list[str], near_miss: float) -> str:
    """Name the error class of one region (see the module docstring for the order)."""
    ref_joined = "".join(ref_words)
    hyp_joined = "".join(hyp_words)
    if ref_words and hyp_words and ref_joined == hyp_joined:
        return "spacing"
    all_fillers = True
    for word in ref_words + hyp_words:
        if word not in FILLERS:
            all_fillers = False
    if all_fillers:
        return "filler"
    if ref_words and hyp_words:
        longer = max(len(ref_joined), len(hyp_joined))
        if char_distance(ref_joined, hyp_joined) <= near_miss * longer:
            return "spelling"
        return "substitution"
    if ref_words:
        return "deletion"
    return "insertion"


def read_predictions(path: Path) -> dict[str, dict]:
    """Read one run's predictions, keyed by example file name."""
    records = {}
    with open(path) as predictions_file:
        for line in predictions_file:
            record = json.loads(line)
            records[record["example"]] = record
    return records


def read_sessions(metadata_path: Path) -> dict[str, str]:
    """Map recording id to session id."""
    with open(metadata_path) as metadata_file:
        return {row["recording"]: row["session"] for row in csv.DictReader(metadata_file)}


def read_term_z(terms_path: Path, transcriber: str) -> dict[str, float]:
    """T's log-odds z per term (words only; annotations never reach the labels)."""
    z_by_term = {}
    with open(terms_path) as terms_file:
        for row in csv.DictReader(terms_file):
            if row["transcriber"] == transcriber and row["annotation"] == "False":
                z_by_term[row["term"]] = float(row["log_odds_z"])
    return z_by_term


def read_top_ngram_groups(ngrams_path: Path, transcriber: str, limit: int) -> list[dict]:
    """T's best-ranked n-gram of each of its first `limit` groups, in rank order."""
    groups: dict[str, dict] = {}
    with open(ngrams_path) as ngrams_file:
        rows = [row for row in csv.DictReader(ngrams_file) if row["transcriber"] == transcriber]
    rows.sort(key=lambda row: int(row["rank"]))
    for row in rows:
        if row["group"] not in groups:
            groups[row["group"]] = row
        if len(groups) == limit:
            break
    return list(groups.values())


def z_bin(word: str, z_by_term: dict[str, float], threshold: float) -> str:
    if word not in z_by_term:
        return "rare for T"
    z_score = z_by_term[word]
    if z_score >= threshold:
        return "T-favored"
    if z_score <= -threshold:
        return "T-avoided"
    return "neutral"


def token_errors(ops: list[tuple[str, str | None, str | None]]) -> list[tuple[str, bool]]:
    """Each reference token with whether it was mis-recognized."""
    tokens = []
    for op, ref_word, _ in ops:
        if ref_word is not None:
            tokens.append((ref_word, op != "match"))
    return tokens


def analyze_pair(
    transcriber: str,
    runs: dict[str, dict[str, dict]],
    sessions: dict[str, str],
    z_by_term: dict[str, float],
    ngram_groups: list[dict],
    args: argparse.Namespace,
) -> dict[str, dict[str, Counter]]:
    """Tally per-session counts for every statistic of one transcriber's w/wo pair.

    Returns:
        `{session: {table: Counter}}`; every table is a Counter of `(key, arm)` -> count,
        plus `ref_words` and, per arm, the reported edit total for a consistency check.
    """
    per_session: dict[str, dict[str, Counter]] = defaultdict(lambda: defaultdict(Counter))
    examples = sorted(runs["w"])
    if set(examples) != set(runs["wo"]):
        sys.exit(f"{transcriber}: with-T and without-T runs decoded different utterances")

    rules = VariantRules.from_json(args.rules) if args.rules else None
    for example in examples:
        reference = runs["w"][example]["reference"].split()
        if rules is not None:
            reference = rules.apply(reference)
        # skip empty references, as the WER metric does (src/metrics.py)
        if not reference:
            continue
        recording = example.split("_")[0]
        session = sessions[recording]
        tables = per_session[session]
        tables["size"]["ref_words"] += len(reference)
        for arm in ARMS:
            record = runs[arm][example]
            hypothesis = record["hypothesis"].split()
            if rules is not None:
                hypothesis = rules.apply(hypothesis)
            ops = align_words(reference, hypothesis)
            tables["size"][("reported_edits", arm)] += (
                record["substitutions"] + record["deletions"] + record["insertions"]
            )

            for ref_words, hyp_words, edits in error_regions(ops):
                region_class = classify_region(ref_words, hyp_words, args.near_miss)
                tables["class_edits"][(region_class, arm)] += edits
                tables["class_regions"][(region_class, arm)] += 1
                if region_class == "spacing":
                    direction = "ref joined, hyp split"
                    if len(ref_words) > len(hyp_words):
                        direction = "ref split, hyp joined"
                    tables["spacing"][(direction, arm)] += edits

            for op, ref_word, hyp_word in ops:
                if op == "sub":
                    tables["replacements"][((ref_word, hyp_word), arm)] += 1
                elif op == "del":
                    tables["replacements"][((ref_word, "<deleted>"), arm)] += 1

            for word, is_error in token_errors(ops):
                word_bin = z_bin(word, z_by_term, args.z_threshold)
                tables["bin_tokens"][(word_bin, arm)] += 1
                tables["bin_errors"][(word_bin, arm)] += int(is_error)
                tables["word_tokens"][(word, arm)] += 1
                tables["word_errors"][(word, arm)] += int(is_error)
                word_grams = set(word_ngrams(word, 4))
                for group in ngram_groups:
                    if group["ngram"] in word_grams:
                        tables["ngram_tokens"][(group["ngram"], arm)] += 1
                        tables["ngram_errors"][(group["ngram"], arm)] += int(is_error)
    return per_session


def total(per_session: dict[str, dict[str, Counter]], table: str, chosen: list[str]) -> Counter:
    """Sum one table over the chosen sessions (repeats count once per draw)."""
    summed: Counter = Counter()
    for session in chosen:
        summed.update(per_session[session][table])
    return summed


def bootstrap_interval(
    per_session: dict[str, dict[str, Counter]],
    statistic,
    num_draws: int,
    rng: random.Random,
) -> tuple[float, float]:
    """95% percentile interval of `statistic(chosen_sessions)` over session resamples."""
    session_ids = sorted(per_session)
    values = []
    for _ in range(num_draws):
        chosen = rng.choices(session_ids, k=len(session_ids))
        values.append(statistic(chosen))
    values.sort()
    low = values[int(0.025 * (num_draws - 1))]
    high = values[int(0.975 * (num_draws - 1))]
    return low, high


def class_delta(per_session, region_class: str, chosen: list[str]) -> float:
    """With-T minus without-T edits of one class, per 100 reference words."""
    edits = total(per_session, "class_edits", chosen)
    ref_words = total(per_session, "size", chosen)["ref_words"]
    return 100 * (edits[(region_class, "w")] - edits[(region_class, "wo")]) / ref_words


def bin_relative_change(per_session, word_bin: str, chosen: list[str]) -> float:
    """Relative change of a bin's token error rate, with-T vs. without-T."""
    tokens = total(per_session, "bin_tokens", chosen)
    errors = total(per_session, "bin_errors", chosen)
    rate_w = errors[(word_bin, "w")] / max(tokens[(word_bin, "w")], 1)
    rate_wo = errors[(word_bin, "wo")] / max(tokens[(word_bin, "wo")], 1)
    return (rate_w - rate_wo) / rate_wo if rate_wo > 0 else 0.0


def report_pair(
    transcriber: str,
    per_session: dict[str, dict[str, Counter]],
    z_by_term: dict[str, float],
    ngram_groups: list[dict],
    args: argparse.Namespace,
    rng: random.Random,
) -> dict[str, list[dict]]:
    """Print one transcriber's tables and return their rows for the CSVs."""
    all_sessions = sorted(per_session)
    size = total(per_session, "size", all_sessions)
    ref_words = size["ref_words"]
    class_edits = total(per_session, "class_edits", all_sessions)
    class_regions = total(per_session, "class_regions", all_sessions)

    # check the alignment against the edit counts the run itself reported (unnormalized only)
    for arm in ARMS if args.rules is None else []:
        aligned = sum(class_edits[(name, arm)] for name in CLASSES)
        reported = size[("reported_edits", arm)]
        if aligned != reported:
            print(
                f"warning: {transcriber} {arm}: {aligned} aligned edits vs {reported} reported",
                file=sys.stderr,
            )

    wer = {arm: sum(class_edits[(name, arm)] for name in CLASSES) / ref_words for arm in ARMS}
    print(
        f"\n=== T = {transcriber}: {len(all_sessions)} sessions, {ref_words:,} ref words, "
        f"WER without T {100 * wer['wo']:.1f} -> with T {100 * wer['w']:.1f} "
        f"({100 * (wer['w'] - wer['wo']):+.1f})"
    )

    rows: dict[str, list[dict]] = defaultdict(list)
    print(
        "\n  error class    edits/100w wo   w    delta  [95% CI]       "
        "share of gap  regions wo/w"
    )
    gap = wer["w"] - wer["wo"]
    for name in CLASSES:
        per_100_wo = 100 * class_edits[(name, "wo")] / ref_words
        per_100_w = 100 * class_edits[(name, "w")] / ref_words
        delta = per_100_w - per_100_wo
        low, high = bootstrap_interval(
            per_session,
            lambda chosen, name=name: class_delta(per_session, name, chosen),
            args.bootstrap,
            rng,
        )
        share = delta / (100 * gap) if gap != 0 else float("nan")
        print(
            f"  {name:<13} {per_100_wo:>12.2f} {per_100_w:>5.2f} {delta:>+7.2f}  "
            f"[{low:+.2f}, {high:+.2f}]  {100 * share:>9.0f}%    "
            f"{class_regions[(name, 'wo')]}/{class_regions[(name, 'w')]}"
        )
        rows["classes"].append(
            {
                "transcriber": transcriber,
                "class": name,
                "edits_per_100_wo": round(per_100_wo, 3),
                "edits_per_100_w": round(per_100_w, 3),
                "delta": round(delta, 3),
                "ci_low": round(low, 3),
                "ci_high": round(high, 3),
                "share_of_gap": round(share, 3),
                "regions_wo": class_regions[(name, "wo")],
                "regions_w": class_regions[(name, "w")],
            }
        )

    spacing = total(per_session, "spacing", all_sessions)
    for direction in ("ref joined, hyp split", "ref split, hyp joined"):
        print(
            f"    spacing, {direction}: {spacing[(direction, 'wo')]} -> "
            f"{spacing[(direction, 'w')]} edits"
        )

    bin_tokens = total(per_session, "bin_tokens", all_sessions)
    bin_errors = total(per_session, "bin_errors", all_sessions)
    print(
        f"\n  T's log-odds bin (|z| >= {args.z_threshold})  tokens   err wo    err w   "
        "rel. change [95% CI]"
    )
    for word_bin in Z_BINS:
        tokens = bin_tokens[(word_bin, "w")]
        if tokens == 0:
            continue
        rate_wo = bin_errors[(word_bin, "wo")] / tokens
        rate_w = bin_errors[(word_bin, "w")] / tokens
        change = (rate_w - rate_wo) / rate_wo if rate_wo > 0 else 0.0
        low, high = bootstrap_interval(
            per_session,
            lambda chosen, word_bin=word_bin: bin_relative_change(per_session, word_bin, chosen),
            args.bootstrap,
            rng,
        )
        print(
            f"  {word_bin:<32} {tokens:>7,} {100 * rate_wo:>7.1f}% {100 * rate_w:>7.1f}% "
            f"{100 * change:>+8.0f}% [{100 * low:+.0f}%, {100 * high:+.0f}%]"
        )
        rows["bins"].append(
            {
                "transcriber": transcriber,
                "bin": word_bin,
                "tokens": tokens,
                "error_rate_wo": round(rate_wo, 4),
                "error_rate_w": round(rate_w, 4),
                "relative_change": round(change, 4),
                "ci_low": round(low, 4),
                "ci_high": round(high, 4),
            }
        )

    word_tokens = total(per_session, "word_tokens", all_sessions)
    word_errors = total(per_session, "word_errors", all_sessions)
    word_rows = []
    for (word, arm), tokens in word_tokens.items():
        if arm != "w":
            continue
        errors_wo = word_errors[(word, "wo")]
        errors_w = word_errors[(word, "w")]
        word_rows.append(
            {
                "transcriber": transcriber,
                "word": word,
                "tokens": tokens,
                "errors_wo": errors_wo,
                "errors_w": errors_w,
                "net_fixed": errors_wo - errors_w,
                "log_odds_z": z_by_term.get(word),
            }
        )
    word_rows.sort(key=lambda row: row["net_fixed"], reverse=True)

    # most frequent without-T output in place of each word (substitution or deletion)
    replacements = total(per_session, "replacements", all_sessions)
    top_replacement: dict[str, tuple[str, int]] = {}
    for ((ref_word, hyp_word), arm), count in replacements.items():
        if arm != "wo":
            continue
        if ref_word not in top_replacement or count > top_replacement[ref_word][1]:
            top_replacement[ref_word] = (hyp_word, count)
    for row in word_rows:
        hyp_word, count = top_replacement.get(row["word"], ("", 0))
        row["top_wo_replacement"] = hyp_word
        row["top_wo_replacement_count"] = count

    rows["words"].extend(word_rows)
    print(
        "\n  words with the most net fixes      tokens  errors wo -> w   T's z  "
        "usual without-T output"
    )
    for row in word_rows[: args.top_words]:
        z_text = "rare" if row["log_odds_z"] is None else f"{row['log_odds_z']:+.1f}"
        print(
            f"  {row['word']:<32} {row['tokens']:>7} {row['errors_wo']:>6} -> {row['errors_w']:<5} "
            f"{z_text:>6}  {row['top_wo_replacement']} ({row['top_wo_replacement_count']})"
        )
    fixes_from_favored = 0
    total_fixed = 0
    for row in word_rows:
        total_fixed += row["net_fixed"]
        if row["log_odds_z"] is not None and row["log_odds_z"] >= args.z_threshold:
            fixes_from_favored += row["net_fixed"]
    favored_tokens = bin_tokens[("T-favored", "w")]
    if total_fixed > 0:
        print(
            f"  T-favored words: {100 * favored_tokens / ref_words:.0f}% of tokens, "
            f"{100 * fixes_from_favored / total_fixed:.0f}% of net token fixes"
        )

    ngram_tokens = total(per_session, "ngram_tokens", all_sessions)
    ngram_errors = total(per_session, "ngram_errors", all_sessions)
    if ngram_groups:
        print("\n  T's top 4-gram groups (top word)   T's z  tokens   err wo    err w")
    for group in ngram_groups:
        ngram = group["ngram"]
        tokens = ngram_tokens[(ngram, "w")]
        if tokens == 0:
            continue
        rate_wo = ngram_errors[(ngram, "wo")] / tokens
        rate_w = ngram_errors[(ngram, "w")] / tokens
        label = f"{ngram} ({group['top_word']})"
        print(
            f"  {label:<32} {float(group['log_odds_z']):>6.1f} {tokens:>7} "
            f"{100 * rate_wo:>7.1f}% {100 * rate_w:>7.1f}%"
        )
        rows["ngrams"].append(
            {
                "transcriber": transcriber,
                "ngram": ngram,
                "top_word": group["top_word"],
                "log_odds_z": group["log_odds_z"],
                "effective_words": group["effective_words"],
                "tokens": tokens,
                "error_rate_wo": round(rate_wo, 4),
                "error_rate_w": round(rate_w, 4),
            }
        )
    return rows


def find_pairs(predictions_dir: Path, prefix: str, suffix: str) -> dict[str, dict[str, Path]]:
    """Map each transcriber to its with-T and without-T prediction files."""
    pattern = re.compile(rf"{re.escape(prefix)}-([0-9a-f]+)-(w|wo){re.escape(suffix)}")
    pairs: dict[str, dict[str, Path]] = defaultdict(dict)
    for path in sorted(predictions_dir.glob("*.jsonl")):
        match = pattern.fullmatch(path.stem)
        if match:
            pairs[match.group(1)][match.group(2)] = path
    complete = {}
    for transcriber, arms in pairs.items():
        if set(arms) == set(ARMS):
            complete[transcriber] = arms
        else:
            print(f"skip {transcriber}: only {sorted(arms)}", file=sys.stderr)
    return complete


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with open(path, "w", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {path}", file=sys.stderr)


def main() -> None:
    args = parse_args()
    rng = random.Random(args.seed)
    sessions = read_sessions(args.metadata)
    pairs = find_pairs(args.predictions_dir, args.prefix, args.suffix)
    if not pairs:
        sys.exit("no complete with-T / without-T pairs found")

    all_rows: dict[str, list[dict]] = defaultdict(list)
    for transcriber, paths in sorted(pairs.items()):
        runs = {arm: read_predictions(paths[arm]) for arm in ARMS}
        z_by_term = read_term_z(args.terms, transcriber)
        ngram_groups = read_top_ngram_groups(args.ngrams, transcriber, args.ngram_groups)
        per_session = analyze_pair(transcriber, runs, sessions, z_by_term, ngram_groups, args)
        rows = report_pair(transcriber, per_session, z_by_term, ngram_groups, args, rng)
        for table, table_rows in rows.items():
            all_rows[table].extend(table_rows)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for table, table_rows in all_rows.items():
        write_csv(args.output_dir / f"{table}.csv", table_rows)


if __name__ == "__main__":
    main()
