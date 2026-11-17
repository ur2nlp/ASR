"""How much does variant normalization change the LOTO result, and how stable are its rules?

Three analyses of `tools/find_variants.py` against the matched-pair test predictions
(`outputs/test_predictions/{prefix}-{T}-{w,wo}{suffix}.jsonl`):

1. **Sweep.** Rule sets from strict to aggressive (`SETTINGS`), each scored on every pair:
   the with-T minus without-T WER gap before and after normalization, and the share of the
   gap closed. If the share closed levels off as the rules get more aggressive, errors in
   any particular rule set cannot change the conclusion much.

2. **Per-rule attribution.** Each rule of the default set applied alone. Only utterances
   whose reference or hypothesis contains the rule's source are rescored. Reported per rule
   and pair: the change in edits in each arm, and the change in the gap in WER points (per
   100 unnormalized reference words). Rules never overlap, so the single-rule effects should
   add up to the full set's effect; the sum is checked and printed.

3. **Replication.**
   - *Split-half:* for `--splits` random splits of every transcriber's sessions into two
     halves, rules are mined on each half and compared, as merges (the unordered pair of
     forms, or the deleted form) regardless of which form became the norm. Mining on half
     the data loses power, so these rates understate the rules' reliability.
   - *Held-out mining:* for each held-out transcriber T, rules are mined without T's test
     sessions and used to rescore T's pair, so the test set no longer helps choose the
     rules it is scored with.

Usage:
    python -m tools.variant_sensitivity
"""

import argparse
import csv
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

from src.variant_rules import VariantRules
from tools.find_variants import Corpus, generate_rules, read_lines
from tools.find_variants import parse_args as variant_args
from tools.loto_error_analysis import align_words, find_pairs, read_predictions, read_sessions

# overrides of the find_variants defaults, from strict to aggressive
SETTINGS = {
    "strict": {
        "family_z": 6.0,
        "min_transcriber_share": 0.5,
        "min_context": 0.3,
        "delete_ratio": 50.0,
    },
    "default": {},
    "default, no deletions": {"delete_ratio": float("inf")},
    "no context filter": {"min_context": -1.0},
    "no context or session filter": {
        "min_context": -1.0,
        "min_transcriber_share": -1.0,
        "min_sessions_used": 0,
    },
    "aggressive": {
        "min_context": -1.0,
        "min_transcriber_share": -1.0,
        "min_sessions_used": 0,
        "seed_z": 2.0,
        "family_z": 2.0,
        "max_edit_ratio": 0.5,
        "delete_ratio": 10.0,
        "delete_spread": 0.3,
    },
}

PAIR_SUFFIXES = {"FOCUS": "", "pretrained": "-nofocus"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--lines",
        type=Path,
        default=Path("data/zulu/derived/label_lines.jsonl"),
    )
    parser.add_argument("--predictions-dir", type=Path, default=Path("outputs/test_predictions"))
    parser.add_argument("--prefix", default="loto2")
    parser.add_argument("--metadata", type=Path, default=Path("data/zulu/metadata.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/variant_sensitivity"))
    parser.add_argument("--splits", type=int, default=5)
    parser.add_argument("--seed", type=int, default=1)
    return parser.parse_args()


def settings_args(overrides: dict) -> argparse.Namespace:
    args = variant_args([])
    for key, value in overrides.items():
        setattr(args, key, value)
    return args


def merges(rules: list[dict]) -> set:
    """Rules as merges: the unordered pair of forms, or the deleted form alone."""
    found = set()
    for rule in rules:
        if rule["target"]:
            found.add(frozenset((rule["source"], rule["target"])))
        else:
            found.add(frozenset((rule["source"],)))
    return found


# --- scoring --------------------------------------------------------------------------


class Pair:
    """One matched pair's test utterances with their unnormalized edit counts."""

    def __init__(self, name: str, transcriber: str, paths: dict[str, Path]) -> None:
        self.name = name
        self.transcriber = transcriber
        runs = {arm: read_predictions(paths[arm]) for arm in ("wo", "w")}
        self.utterances = []
        for example in sorted(runs["w"]):
            reference = runs["w"][example]["reference"].split()
            hypotheses = {arm: runs[arm][example]["hypothesis"].split() for arm in runs}
            base = {
                arm: sum(op != "match" for op, _, _ in align_words(reference, hypotheses[arm]))
                for arm in runs
            }
            words = set(reference) | set(hypotheses["wo"]) | set(hypotheses["w"])
            self.utterances.append(
                {
                    "example": example,
                    "reference": reference,
                    "hypotheses": hypotheses,
                    "base": base,
                    "words": words,
                }
            )
        self.recordings = {example.split("_")[0] for example in runs["w"]}

    def score(self, rules: VariantRules | None, only_words: set[str] | None = None) -> dict:
        """Edits per arm and reference words, with `rules` applied to every utterance.

        Args:
            rules: Rules to apply, or None for the unnormalized score.
            only_words: If given, rescore only utterances containing one of these words and
                keep the stored edit counts for the rest (exact when `rules` can only touch
                such utterances).
        """
        edits = Counter()
        ref_words = 0
        for utterance in self.utterances:
            touched = rules is not None and (
                only_words is None or bool(only_words & utterance["words"])
            )
            if not touched:
                if utterance["reference"]:
                    ref_words += len(utterance["reference"])
                    for arm in ("wo", "w"):
                        edits[arm] += utterance["base"][arm]
                continue
            reference = rules.apply(utterance["reference"])
            if not reference:
                continue
            ref_words += len(reference)
            for arm in ("wo", "w"):
                hypothesis = rules.apply(utterance["hypotheses"][arm])
                edits[arm] += sum(op != "match" for op, _, _ in align_words(reference, hypothesis))
        return {"wo": edits["wo"], "w": edits["w"], "ref_words": ref_words}


def gap(score: dict) -> float:
    """With-T minus without-T WER, in points."""
    return 100 * (score["w"] - score["wo"]) / score["ref_words"]


def load_pairs(args: argparse.Namespace) -> list[Pair]:
    pairs = []
    for vocabulary, suffix in PAIR_SUFFIXES.items():
        found = find_pairs(args.predictions_dir, args.prefix, suffix)
        for transcriber, paths in sorted(found.items()):
            pairs.append(Pair(f"{transcriber} {vocabulary}", transcriber, paths))
    return pairs


def write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {path}", file=sys.stderr)


# --- analyses -------------------------------------------------------------------------


def run_sweep(corpus: Corpus, pairs: list[Pair], base: dict[str, dict]) -> list[dict]:
    rows = []
    print("\n== 1. Sweep: share of the with-T gap closed by each rule set")
    header = "  setting                        rules (sp/spc/del)  " + "  ".join(
        f"{pair.name:>20}" for pair in pairs
    )
    print(header)
    for name, overrides in SETTINGS.items():
        rules, _ = generate_rules(corpus, settings_args(overrides), verbose=False)
        kinds = Counter(rule["kind"] for rule in rules)
        compiled = VariantRules(rules)
        cells = []
        row = {
            "setting": name,
            "spelling": kinds["spelling"],
            "spacing": kinds["spacing"],
            "deletion": kinds["deletion"],
        }
        for pair in pairs:
            raw_gap = gap(base[pair.name])
            new_gap = gap(pair.score(compiled))
            closed = 1 - new_gap / raw_gap
            row[f"{pair.name} gap"] = round(new_gap, 2)
            row[f"{pair.name} closed"] = round(closed, 3)
            cells.append(f"{raw_gap:+5.1f}->{new_gap:+5.1f} {100 * closed:3.0f}%")
        counts = f"{kinds['spelling']}/{kinds['spacing']}/{kinds['deletion']}"
        print(f"  {name:<30} {counts:>18}  " + "  ".join(f"{cell:>20}" for cell in cells))
        rows.append(row)
    return rows


def run_attribution(
    rules: list[dict],
    pairs: list[Pair],
    base: dict[str, dict],
    replication: dict[frozenset, float],
) -> list[dict]:
    full = VariantRules(rules)
    rows = []
    sums = defaultdict(Counter)
    for rule in rules:
        single = VariantRules([rule])
        source_words = set(rule["source"].split())
        row = {
            "source": rule["source"],
            "target": rule["target"],
            "kind": rule["kind"],
            "split_half_replication": replication.get(merges([rule]).pop(), 0.0),
        }
        total_effect = 0.0
        for pair in pairs:
            score = pair.score(single, only_words=source_words)
            delta_wo = score["wo"] - base[pair.name]["wo"]
            delta_w = score["w"] - base[pair.name]["w"]
            sums[pair.name]["wo"] += delta_wo
            sums[pair.name]["w"] += delta_w
            delta_gap = 100 * (delta_w - delta_wo) / base[pair.name]["ref_words"]
            row[f"{pair.name} d_wo"] = delta_wo
            row[f"{pair.name} d_w"] = delta_w
            row[f"{pair.name} d_gap"] = round(delta_gap, 3)
            total_effect += abs(delta_gap)
        row["total_abs_gap_effect"] = round(total_effect, 3)
        rows.append(row)
    rows.sort(key=lambda row: -row["total_abs_gap_effect"])

    print("\n== 2. Per-rule attribution (default rules, each applied alone)")
    print("  additivity: single-rule edit changes summed vs. the full rule set")
    for pair in pairs:
        full_score = pair.score(full)
        print(
            f"    {pair.name:<22} wo {sums[pair.name]['wo']:+6d} vs "
            f"{full_score['wo'] - base[pair.name]['wo']:+6d}   w {sums[pair.name]['w']:+6d} vs "
            f"{full_score['w'] - base[pair.name]['w']:+6d}"
        )
    grand_total = sum(row["total_abs_gap_effect"] for row in rows)
    print(f"  rules ranked by summed |gap change| over all pairs (total {grand_total:.2f} pts)")
    cumulative = 0.0
    for rank, row in enumerate(rows[:30], start=1):
        cumulative += row["total_abs_gap_effect"]
        effects = " ".join(f"{row[f'{pair.name} d_gap']:+.2f}" for pair in pairs)
        target = row["target"] or "(delete)"
        print(
            f"  {rank:>3} {row['source']:>14} -> {target:<14} {row['kind']:<9} "
            f"rep {row['split_half_replication']:.1f}  cum {100 * cumulative / grand_total:3.0f}%  "
            f"{effects}"
        )
    for share in (0.5, 0.8, 0.9):
        needed = 0
        running = 0.0
        for row in rows:
            running += row["total_abs_gap_effect"]
            needed += 1
            if running >= share * grand_total:
                break
        print(f"  {needed} rules carry {100 * share:.0f}% of the total effect")
    return rows


def split_lines(lines: list[dict], seed: int) -> tuple[list[dict], list[dict]]:
    """Split every group's sessions at random into two halves."""
    sessions_by_group = defaultdict(set)
    for line in lines:
        sessions_by_group[line["group"]].add(line["session"])
    rng = random.Random(seed)
    first_half = set()
    for group in sorted(sessions_by_group):
        sessions = sorted(sessions_by_group[group])
        rng.shuffle(sessions)
        first_half.update(sessions[: len(sessions) // 2])
    first = [line for line in lines if line["session"] in first_half]
    second = [line for line in lines if line["session"] not in first_half]
    return first, second


def run_split_half(
    lines: list[dict],
    full_rules: list[dict],
    splits: int,
    seed: int,
) -> tuple[list[dict], dict[frozenset, float]]:
    full_merges = merges(full_rules)
    found_in_halves: Counter = Counter()
    rows = []
    print(
        f"\n== 3a. Split-half replication ({splits} random splits of each transcriber's sessions)"
    )
    print("  split  rules A  rules B  A in B   B in A  Jaccard  full-set rules found per half")
    for split in range(splits):
        first, second = split_lines(lines, seed + split)
        rules_a, _ = generate_rules(Corpus(first), variant_args([]), verbose=False)
        rules_b, _ = generate_rules(Corpus(second), variant_args([]), verbose=False)
        merges_a = merges(rules_a)
        merges_b = merges(rules_b)
        for half in (merges_a, merges_b):
            for merge in half & full_merges:
                found_in_halves[merge] += 1
        shared = merges_a & merges_b
        row = {
            "split": split + 1,
            "rules_a": len(merges_a),
            "rules_b": len(merges_b),
            "a_in_b": round(len(shared) / len(merges_a), 3),
            "b_in_a": round(len(shared) / len(merges_b), 3),
            "jaccard": round(len(shared) / len(merges_a | merges_b), 3),
            "full_in_a": round(len(merges_a & full_merges) / len(full_merges), 3),
            "full_in_b": round(len(merges_b & full_merges) / len(full_merges), 3),
        }
        rows.append(row)
        print(
            f"  {row['split']:>5} {row['rules_a']:>8} {row['rules_b']:>8} "
            f"{100 * row['a_in_b']:6.0f}% {100 * row['b_in_a']:7.0f}% {row['jaccard']:8.2f}  "
            f"{100 * row['full_in_a']:.0f}% / {100 * row['full_in_b']:.0f}%"
        )
    replication = {merge: found_in_halves[merge] / (2 * splits) for merge in full_merges}
    by_kind = defaultdict(list)
    for rule in full_rules:
        by_kind[rule["kind"]].append(replication[merges([rule]).pop()])
    for kind, values in sorted(by_kind.items()):
        mean = sum(values) / len(values)
        always = sum(1 for value in values if value == 1.0)
        never = sum(1 for value in values if value == 0.0)
        print(
            f"  {kind:<9} {len(values):>3} full-set rules: found in {100 * mean:.0f}% of halves "
            f"on average; in every half {always}, in none {never}"
        )
    return rows, replication


def run_heldout(
    lines: list[dict],
    pairs: list[Pair],
    base: dict[str, dict],
    full_rules: list[dict],
    recording_session: dict[str, str],
) -> list[dict]:
    full = VariantRules(full_rules)
    rows = []
    print("\n== 3b. Held-out mining: rules mined without T's test sessions")
    print(
        "  pair                   raw gap   full-corpus rules   held-out rules   "
        "rules (held-out)"
    )
    rules_by_transcriber = {}
    for pair in pairs:
        if pair.transcriber not in rules_by_transcriber:
            test_sessions = {recording_session[recording] for recording in pair.recordings}
            kept = [line for line in lines if line["session"] not in test_sessions]
            rules, _ = generate_rules(Corpus(kept), variant_args([]), verbose=False)
            rules_by_transcriber[pair.transcriber] = rules
        heldout_rules = rules_by_transcriber[pair.transcriber]
        raw_gap = gap(base[pair.name])
        full_gap = gap(pair.score(full))
        heldout_gap = gap(pair.score(VariantRules(heldout_rules)))
        overlap = len(merges(heldout_rules) & merges(full_rules)) / len(merges(full_rules))
        row = {
            "pair": pair.name,
            "raw_gap": round(raw_gap, 2),
            "full_corpus_gap": round(full_gap, 2),
            "full_corpus_closed": round(1 - full_gap / raw_gap, 3),
            "heldout_gap": round(heldout_gap, 2),
            "heldout_closed": round(1 - heldout_gap / raw_gap, 3),
            "heldout_rules": len(heldout_rules),
            "share_of_full_rules": round(overlap, 3),
        }
        rows.append(row)
        print(
            f"  {pair.name:<22} {raw_gap:+7.1f}   {full_gap:+6.1f} "
            f"({100 * row['full_corpus_closed']:3.0f}%)"
            f"      {heldout_gap:+6.1f} ({100 * row['heldout_closed']:3.0f}%)"
            f"   {len(heldout_rules)} ({100 * overlap:.0f}% of full set)"
        )
    return rows


def main() -> None:
    args = parse_args()
    lines = read_lines(args.lines)
    corpus = Corpus(lines)
    pairs = load_pairs(args)
    base = {pair.name: pair.score(None) for pair in pairs}
    sessions = read_sessions(args.metadata)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    sweep_rows = run_sweep(corpus, pairs, base)
    full_rules, _ = generate_rules(corpus, variant_args([]), verbose=False)
    split_rows, replication = run_split_half(lines, full_rules, args.splits, args.seed)
    heldout_rows = run_heldout(lines, pairs, base, full_rules, sessions)
    attribution_rows = run_attribution(full_rules, pairs, base, replication)

    write_csv(args.output_dir / "sweep.csv", sweep_rows)
    write_csv(args.output_dir / "split_half.csv", split_rows)
    write_csv(args.output_dir / "heldout.csv", heldout_rows)
    write_csv(args.output_dir / "attribution.csv", attribution_rows)
    with open(args.output_dir / "settings.json", "w") as settings_file:
        json.dump(SETTINGS, settings_file, indent=1, default=str)


if __name__ == "__main__":
    main()
