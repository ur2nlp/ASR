"""Mine variant-normalization rules from transcripts grouped by transcriber.

Input is one JSON object per transcript line, `{"group", "session", "words"}`, where `group`
is the transcriber (`tools/transcriber_terms.py --export-lines PATH --text label` writes
it). Output is a JSON rule file for `src/variant_rules.py`, with the evidence for every rule,
plus a CSV of every candidate considered and why it was kept or dropped.

There are no hand-written patterns. Every rule comes from the steps below, and every
threshold is a command-line parameter recorded in the output.

1. **Seeds.** Weighted log-odds z of each word, transcriber vs. all others (Monroe et al.
   2008; the same score as `transcriber_terms.py`), counting a word for a transcriber only
   if it occurs in `--min-sessions` of their sessions. A word with |z| >= `--seed-z` for
   some transcriber is a seed.

2. **Candidate pairs**, each containing a seed:
   - spacing: an adjacent word pair `a b` whose concatenation `ab` is a seed word;
   - spelling: two words one character edit apart (substitution, insertion or deletion),
     with the edit at most `--max-edit-ratio` of the longer word.

3. **Transcriber dependence.** Holding the pair fixed, each transcriber's rate of form A vs.
   form B is compared with everyone else's (log-odds z, the pair's pooled rate as prior with
   `--family-prior` pseudo-uses). Kept if some transcriber's |z| >= `--family-z`, at least
   `--min-users` transcribers use the pair `--min-user-uses` times, and it has
   `--min-family` uses in all.

4. **Consistency across sessions.** Over sessions using the pair `--session-min-uses` times,
   the share of the variance in "form A's share" that lies between transcribers rather than
   between sessions of one transcriber (eta squared of a one-way ANOVA on sessions grouped
   by transcriber). A spelling convention follows the transcriber across all of their
   sessions; two different words (`wakhe` / `wakho`, his / your) vary with who is speaking
   in each session. Kept if eta squared >= `--min-transcriber-share`.

5. **Same contexts.** Neighbours within `--window` words on each side at each form's actual
   occurrences (a two-word form's neighbours are those of the two words occurring together),
   weighted by positive pointwise mutual information with context-distribution smoothing
   (`--ppmi-alpha`; Levy, Goldberg & Dagan 2015), over context words seen
   `--min-context-count` times. Kept if the cosine of the two vectors is >= `--min-context`.
   This is a weak filter on its own: in conversation, different particles and fillers also
   share contexts.

6. **Families and norms.** Kept pairs are joined into families (connected components). In
   each family, every transcriber who uses it `--min-user-uses` times votes for the member
   they write most; the member with most votes is the norm (ties: the more frequent one).
   Each member *paired directly with the norm* gets a rule member -> norm. Members linked to
   the norm only through another member get none, so no rule ever feeds another; the same
   goes for a rule that would break `VariantRules` validation (taken strongest family first).

7. **Deletions.** A *unit* is a family from step 6 (all members, norm included) or a seed
   word in no family. A unit is deleted, every member, if its combined rate per 10k words
   differs across the large transcribers (>= `--delete-min-tokens` words) by a factor of at
   least `--delete-ratio` (the lowest rate floored at `--rate-floor`), and the transcriber
   who writes it most does so in at least `--delete-spread` of their sessions (a habit, not a
   topic). A seed word is never deleted if it has a *reliable* variant partner, one that
   passed steps 3 and 4 and is a spacing pair or a spelling pair whose edit is at most
   `--guard-edit-ratio` of the word: it is a variant of something, not an omission, even if
   its pair failed the context test. For short words one edit says little (`eh` / `ke`), so
   short partners do not protect; that is what lets fillers be deleted.

Usage:
    python -m tools.find_variants --lines data/zulu/derived/label_lines.jsonl \\
        --output configs/normalization/zulu_variants.json \\
        --report outputs/variant_candidates.csv
"""

import argparse
import csv
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

from src.variant_rules import VariantRules
from tools.transcriber_terms import log_odds_scores, split_log_odds

Form = tuple[str, ...]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line options; `parse_args([])` gives the defaults."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--lines",
        type=Path,
        default=Path("data/zulu/derived/label_lines.jsonl"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("configs/normalization/zulu_variants.json"),
    )
    parser.add_argument("--report", type=Path, default=Path("outputs/variant_candidates.csv"))
    # step 1
    parser.add_argument("--min-sessions", type=int, default=3)
    parser.add_argument("--prior-strength", type=float, default=10000.0)
    parser.add_argument("--seed-z", type=float, default=3.0)
    # step 2
    parser.add_argument("--min-form-count", type=int, default=5)
    parser.add_argument("--max-edit-ratio", type=float, default=0.34)
    # step 3
    parser.add_argument("--family-prior", type=float, default=10.0)
    parser.add_argument("--family-z", type=float, default=3.0)
    parser.add_argument("--min-family", type=int, default=20)
    parser.add_argument("--min-users", type=int, default=2)
    parser.add_argument("--min-user-uses", type=int, default=5)
    # step 4
    parser.add_argument("--session-min-uses", type=int, default=3)
    parser.add_argument("--min-sessions-used", type=int, default=5)
    parser.add_argument("--min-transcriber-share", type=float, default=0.3)
    # step 5
    parser.add_argument("--window", type=int, default=1)
    parser.add_argument("--min-context-count", type=int, default=50)
    parser.add_argument("--ppmi-alpha", type=float, default=0.75)
    parser.add_argument("--min-context", type=float, default=0.2)
    # step 7
    parser.add_argument("--delete-min-tokens", type=int, default=20000)
    parser.add_argument("--delete-ratio", type=float, default=20.0)
    parser.add_argument("--delete-spread", type=float, default=0.5)
    parser.add_argument("--rate-floor", type=float, default=0.5)
    parser.add_argument("--guard-edit-ratio", type=float, default=0.2)
    return parser.parse_args(argv)


# --- corpus ---------------------------------------------------------------------------


class Corpus:
    """Word and adjacent-pair counts per group and per session."""

    def __init__(self, lines: list[dict]) -> None:
        self.lines = lines
        self.session_group: dict[str, str] = {}
        self.session_counts: dict[str, Counter] = defaultdict(Counter)
        for line in lines:
            session = line["session"]
            self.session_group[session] = line["group"]
            words = line["words"]
            counts = self.session_counts[session]
            for word in words:
                counts[(word,)] += 1
            for pair in zip(words, words[1:]):
                counts[pair] += 1

        self.group_counts: dict[str, Counter] = defaultdict(Counter)
        self.group_sessions: dict[str, list[str]] = defaultdict(list)
        for session, counts in self.session_counts.items():
            group = self.session_group[session]
            self.group_counts[group].update(counts)
            self.group_sessions[group].append(session)
        self.groups = sorted(self.group_counts)
        self.totals: Counter = Counter()
        for counts in self.group_counts.values():
            self.totals.update(counts)
        self.group_tokens = {
            group: sum(count for form, count in counts.items() if len(form) == 1)
            for group, counts in self.group_counts.items()
        }

    def count(self, group: str, form: Form) -> int:
        return self.group_counts[group][form]

    def sessions_with(self, group: str, form: Form) -> set[str]:
        return {
            session
            for session in self.group_sessions[group]
            if self.session_counts[session][form]
        }

    def word_counts(self) -> Counter:
        return Counter({form[0]: count for form, count in self.totals.items() if len(form) == 1})


def read_lines(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as lines_file:
        return [json.loads(line) for line in lines_file]


def text(form: Form) -> str:
    return " ".join(form)


# --- step 1: seeds --------------------------------------------------------------------


def seed_scores(corpus: Corpus, min_sessions: int, prior_strength: float) -> dict[str, float]:
    """Largest |log-odds z| of each word over the groups it is eligible for."""
    word_counts = {}
    eligible = {}
    for group in corpus.groups:
        word_counts[group] = Counter(
            {form[0]: count for form, count in corpus.group_counts[group].items() if len(form) == 1}
        )
        session_uses: Counter = Counter()
        for session in corpus.group_sessions[group]:
            for form in corpus.session_counts[session]:
                if len(form) == 1:
                    session_uses[form[0]] += 1
        eligible[group] = {word for word, uses in session_uses.items() if uses >= min_sessions}
    scores = log_odds_scores(word_counts, eligible, prior_strength)
    best: dict[str, float] = {}
    for group_scores in scores.values():
        for word, z_score in group_scores.items():
            best[word] = max(best.get(word, 0.0), abs(z_score))
    return best


# --- step 2: candidate pairs ----------------------------------------------------------


def one_edit_apart(first: str, second: str) -> bool:
    """True if one substitution, insertion or deletion turns one word into the other."""
    if first == second or abs(len(first) - len(second)) > 1:
        return False
    if len(first) > len(second):
        first, second = second, first
    index = 0
    while index < len(first) and first[index] == second[index]:
        index += 1
    if len(first) == len(second):
        return first[index + 1 :] == second[index + 1 :]
    return first[index:] == second[index + 1 :]


def spacing_candidates(corpus: Corpus, seeds: dict[str, float], seed_z: float) -> list[tuple]:
    """`((a, b), (ab,))` for attested adjacent pairs whose concatenation is a seed word."""
    candidates = []
    for form in corpus.totals:
        if len(form) != 2:
            continue
        joined = form[0] + form[1]
        if corpus.totals[(joined,)] and seeds.get(joined, 0.0) >= seed_z:
            candidates.append((form, (joined,)))
    return candidates


def spelling_candidates(
    corpus: Corpus,
    seeds: dict[str, float],
    seed_z: float,
    min_count: int,
    max_edit_ratio: float,
) -> list[tuple]:
    """`((a,), (b,))` for words one edit apart, one of them a seed, edit ratio in bounds.

    Pairs are found through deletion neighbourhoods: two words one edit apart share a string
    obtained by deleting at most one character from each.
    """
    words = [word for word, count in corpus.word_counts().items() if count >= min_count]
    neighbourhoods: dict[str, set] = defaultdict(set)
    for word in words:
        neighbourhoods[word].add(word)
        for index in range(len(word)):
            neighbourhoods[word[:index] + word[index + 1 :]].add(word)
    pairs = set()
    for members in neighbourhoods.values():
        if len(members) < 2:
            continue
        ordered = sorted(members)
        for position, first in enumerate(ordered):
            for second in ordered[position + 1 :]:
                if not one_edit_apart(first, second):
                    continue
                if max(seeds.get(first, 0.0), seeds.get(second, 0.0)) < seed_z:
                    continue
                if 1 / max(len(first), len(second)) > max_edit_ratio:
                    continue
                pairs.add(((first,), (second,)))
    return sorted(pairs)


# --- steps 3 and 4: transcriber dependence and consistency ----------------------------


def transcriber_dependence(
    corpus: Corpus,
    form_a: Form,
    form_b: Form,
    prior: float,
    min_user_uses: int,
) -> dict:
    """Per-group counts, the groups using the pair, and the largest |z| of choosing A over B."""
    per_group = {
        group: (corpus.count(group, form_a), corpus.count(group, form_b))
        for group in corpus.groups
    }
    total_a = sum(count_a for count_a, _ in per_group.values())
    total_b = sum(count_b for _, count_b in per_group.values())
    users = [group for group, counts in per_group.items() if sum(counts) >= min_user_uses]
    max_z = 0.0
    for group in users:
        own_a, own_b = per_group[group]
        z_score = split_log_odds(own_a, own_b, total_a - own_a, total_b - own_b, prior)
        max_z = max(max_z, abs(z_score))
    return {
        "per_group": per_group,
        "total_a": total_a,
        "total_b": total_b,
        "users": users,
        "max_z": max_z,
    }


def transcriber_share(
    corpus: Corpus,
    form_a: Form,
    form_b: Form,
    min_uses: int,
) -> tuple[float | None, int]:
    """Eta squared of form A's per-session share, sessions grouped by transcriber.

    Returns:
        `(eta_squared, sessions)`; eta squared is None when no session uses the pair.
    """
    shares_by_group: dict[str, list[float]] = defaultdict(list)
    for session, counts in corpus.session_counts.items():
        uses = counts[form_a] + counts[form_b]
        if uses >= min_uses:
            shares_by_group[corpus.session_group[session]].append(counts[form_a] / uses)
    all_shares = [share for shares in shares_by_group.values() for share in shares]
    if not all_shares:
        return None, 0
    grand_mean = sum(all_shares) / len(all_shares)
    between = 0.0
    within = 0.0
    for shares in shares_by_group.values():
        group_mean = sum(shares) / len(shares)
        between += len(shares) * (group_mean - grand_mean) ** 2
        within += sum((share - group_mean) ** 2 for share in shares)
    if between + within == 0:
        return 0.0, len(all_shares)
    return between / (between + within), len(all_shares)


# --- step 5: contexts -----------------------------------------------------------------


def context_counts(lines: list[dict], forms: set[Form], window: int) -> dict[Form, Counter]:
    """Side-marked neighbour counts (`L:w`, `R:w`) at every actual occurrence of each form."""
    contexts: dict[Form, Counter] = defaultdict(Counter)
    lengths = sorted({len(form) for form in forms})
    for line in lines:
        words = line["words"]
        for start in range(len(words)):
            for length in lengths:
                form = tuple(words[start : start + length])
                if len(form) != length or form not in forms:
                    continue
                vector = contexts[form]
                for word in words[max(0, start - window) : start]:
                    vector["L:" + word] += 1
                for word in words[start + length : start + length + window]:
                    vector["R:" + word] += 1
    return contexts


class PPMI:
    """PPMI weighting of context counts against a smoothed unigram context distribution."""

    def __init__(self, word_counts: Counter, alpha: float, min_count: int) -> None:
        features = {word: count for word, count in word_counts.items() if count >= min_count}
        smoothed_total = sum(count**alpha for count in features.values())
        self.log_prior = {
            word: math.log(count**alpha / smoothed_total) for word, count in features.items()
        }

    def weigh(self, counts: Counter) -> dict[str, float]:
        """PPMI weights of one form's context counts, over feature context words only."""
        kept = {
            context: count for context, count in counts.items() if context[2:] in self.log_prior
        }
        total = sum(kept.values())
        weights = {}
        for context, count in kept.items():
            value = math.log(count / total) - self.log_prior[context[2:]]
            if value > 0:
                weights[context] = value
        return weights


def cosine(first: dict[str, float], second: dict[str, float]) -> float:
    if len(first) > len(second):
        first, second = second, first
    dot = sum(value * second[key] for key, value in first.items() if key in second)
    first_norm = math.sqrt(sum(value * value for value in first.values()))
    second_norm = math.sqrt(sum(value * value for value in second.values()))
    if first_norm == 0 or second_norm == 0:
        return 0.0
    return dot / (first_norm * second_norm)


# --- step 6: families -----------------------------------------------------------------


def families_of(pairs: list[tuple[Form, Form]]) -> list[set[Form]]:
    """Connected components of the pair graph."""
    parent: dict[Form, Form] = {}

    def find(form: Form) -> Form:
        while parent.setdefault(form, form) != form:
            parent[form] = parent[parent[form]]
            form = parent[form]
        return form

    for form_a, form_b in pairs:
        parent[find(form_a)] = find(form_b)
    components: dict[Form, set[Form]] = defaultdict(set)
    for form in list(parent):
        components[find(form)].add(form)
    return list(components.values())


def choose_norm(corpus: Corpus, members: set[Form], min_user_uses: int) -> tuple[Form, Counter]:
    """The member most transcribers write most often; ties go to the more frequent member."""
    votes: Counter = Counter()
    for group in corpus.groups:
        counts = {member: corpus.count(group, member) for member in members}
        if sum(counts.values()) < min_user_uses:
            continue
        votes[max(sorted(counts), key=counts.get)] += 1
    norm = max(sorted(members), key=lambda member: (votes[member], corpus.totals[member]))
    return norm, votes


# --- step 7: deletions ----------------------------------------------------------------


def unit_rates(corpus: Corpus, forms: set[Form]) -> dict[str, float]:
    """Combined rate per 10k words of a set of forms, per group."""
    return {
        group: 1e4 * sum(corpus.count(group, form) for form in forms) / corpus.group_tokens[group]
        for group in corpus.groups
    }


def deletion_evidence(corpus: Corpus, forms: set[Form], args: argparse.Namespace) -> dict:
    """Rate ratio across the large groups and the top group's session spread for one unit."""
    large = [g for g in corpus.groups if corpus.group_tokens[g] >= args.delete_min_tokens]
    rates = unit_rates(corpus, forms)
    top_group = max(large, key=lambda group: rates[group])
    lowest = min(rates[group] for group in large)
    ratio = rates[top_group] / max(lowest, args.rate_floor)
    top_sessions = set()
    for form in forms:
        top_sessions |= corpus.sessions_with(top_group, form)
    spread = len(top_sessions) / len(corpus.group_sessions[top_group])
    return {
        "ratio": ratio,
        "spread": spread,
        "top_group": top_group,
        "rates": {group: round(rates[group], 1) for group in large},
    }


# --- main -----------------------------------------------------------------------------


def generate_rules(
    corpus: Corpus,
    args: argparse.Namespace,
    verbose: bool = True,
) -> tuple[list[dict], list[dict]]:
    """Run steps 1-7 on a corpus.

    Args:
        corpus: The transcripts.
        args: Options as from `parse_args`; only the step parameters are used.
        verbose: Print candidate counts to stderr.

    Returns:
        `(rules, report)`: the validated rule list and one report row per candidate.
    """
    seeds = seed_scores(corpus, args.min_sessions, args.prior_strength)
    seed_words = {word for word, z_score in seeds.items() if z_score >= args.seed_z}

    candidates = [("spacing", a, b) for a, b in spacing_candidates(corpus, seeds, args.seed_z)]
    candidates += [
        ("spelling", a, b)
        for a, b in spelling_candidates(
            corpus, seeds, args.seed_z, args.min_form_count, args.max_edit_ratio
        )
    ]
    if verbose:
        print(
            f"{len(seed_words):,} seed words, {len(candidates):,} candidate pairs",
            file=sys.stderr,
        )

    # steps 3 and 4
    report: list[dict] = []
    dependent = []
    variant_words: set[str] = set()
    for kind, form_a, form_b in candidates:
        dependence = transcriber_dependence(
            corpus, form_a, form_b, args.family_prior, args.min_user_uses
        )
        row = {
            "kind": kind,
            "form_a": text(form_a),
            "form_b": text(form_b),
            "count_a": dependence["total_a"],
            "count_b": dependence["total_b"],
            "family_z": round(dependence["max_z"], 2),
            "transcriber_share": None,
            "context": None,
            "norm": "",
            "status": "",
        }
        report.append(row)
        total = dependence["total_a"] + dependence["total_b"]
        if total < args.min_family or min(dependence["total_a"], dependence["total_b"]) == 0:
            row["status"] = "too rare"
            continue
        if len(dependence["users"]) < args.min_users:
            row["status"] = "too few users"
            continue
        if dependence["max_z"] < args.family_z:
            row["status"] = "not transcriber-dependent"
            continue
        share, sessions = transcriber_share(corpus, form_a, form_b, args.session_min_uses)
        row["transcriber_share"] = None if share is None else round(share, 3)
        # no session uses the pair enough to measure it: passes only a disabled filter
        share = 0.0 if share is None else share
        if sessions < args.min_sessions_used or share < args.min_transcriber_share:
            row["status"] = "varies by session, not transcriber"
            continue
        # a word with a reliable variant partner is a variant, never an omission
        longer = max(len(text(form_a)), len(text(form_b)))
        if kind == "spacing" or 1 / longer <= args.guard_edit_ratio:
            variant_words.update(form_a + form_b)
        dependent.append((kind, form_a, form_b, dependence, share, row))

    # step 5
    forms = {form for _, form_a, form_b, *_ in dependent for form in (form_a, form_b)}
    ppmi = PPMI(corpus.word_counts(), args.ppmi_alpha, args.min_context_count)
    vectors = {
        form: ppmi.weigh(counts)
        for form, counts in context_counts(corpus.lines, forms, args.window).items()
    }
    kept = {}
    for kind, form_a, form_b, dependence, share, row in dependent:
        similarity = cosine(vectors.get(form_a, {}), vectors.get(form_b, {}))
        row["context"] = round(similarity, 3)
        if similarity < args.min_context:
            row["status"] = "contexts differ"
            continue
        kept[(form_a, form_b)] = (kind, dependence, share, similarity, row)

    # step 6
    rules: list[dict] = []
    families = families_of(list(kept))
    families.sort(key=lambda members: -max(
        kept[pair][1]["max_z"] for pair in kept if pair[0] in members
    ))
    family_units = []
    for members in families:
        norm, votes = choose_norm(corpus, members, args.min_user_uses)
        family_units.append(members)
        for (form_a, form_b), (kind, dependence, share, similarity, row) in kept.items():
            if form_a not in members:
                continue
            row["norm"] = text(norm)
            if norm not in (form_a, form_b):
                row["status"] = "not paired with the family norm"
                continue
            variant = form_b if norm == form_a else form_a
            rule = {
                "source": text(variant),
                "target": text(norm),
                "kind": kind,
                "family": sorted(text(member) for member in members),
                "family_z": round(dependence["max_z"], 2),
                "transcriber_share": round(share, 3),
                "context": round(similarity, 3),
                "norm_votes": votes[norm],
                "count_source": corpus.totals[variant],
                "count_target": corpus.totals[norm],
            }
            try:
                VariantRules(rules + [rule])
            except ValueError:
                row["status"] = "conflicts with a stronger rule"
                continue
            rules.append(rule)
            row["status"] = "rule"

    # step 7
    units = [(members, "family") for members in family_units]
    family_words = {word for members in family_units for member in members for word in member}
    for word in sorted(seed_words - variant_words - family_words):
        units.append(({(word,)}, "word"))
    deletions = []
    for members, unit_kind in units:
        evidence = deletion_evidence(corpus, members, args)
        row = {
            "kind": f"deletion ({unit_kind})",
            "form_a": " | ".join(sorted(text(member) for member in members)),
            "form_b": "",
            "count_a": sum(corpus.totals[member] for member in members),
            "count_b": "",
            "family_z": round(evidence["ratio"], 1),
            "transcriber_share": round(evidence["spread"], 2),
            "context": None,
            "norm": "",
            "status": "",
        }
        report.append(row)
        if evidence["ratio"] < args.delete_ratio:
            row["status"] = "written by every transcriber"
            continue
        if evidence["spread"] < args.delete_spread:
            row["status"] = "topic-like (low session spread)"
            continue
        if any(len(member) > 1 for member in members):
            row["status"] = "has a two-word member"
            continue
        row["status"] = "rule"
        for member in sorted(members):
            deletions.append(
                {
                    "source": text(member),
                    "target": "",
                    "kind": "deletion",
                    "unit": sorted(text(m) for m in members),
                    "rate_ratio": round(evidence["ratio"], 1),
                    "top_group": evidence["top_group"],
                    "top_group_session_share": round(evidence["spread"], 2),
                    "rates_per_10k": evidence["rates"],
                }
            )

    # a deleted family replaces its replacement rules
    deleted = {rule["source"] for rule in deletions}
    final_rules = [
        rule for rule in rules if rule["source"] not in deleted and rule["target"] not in deleted
    ]
    for rule in deletions:
        try:
            VariantRules(final_rules + [rule])
        except ValueError:
            continue
        final_rules.append(rule)
    VariantRules(final_rules)
    return final_rules, report


def main() -> None:
    args = parse_args()
    corpus = Corpus(read_lines(args.lines))
    print(
        f"{len(corpus.lines):,} lines, {sum(corpus.group_tokens.values()):,} words, "
        f"{len(corpus.groups)} groups",
        file=sys.stderr,
    )
    final_rules, report = generate_rules(corpus, args)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    params = {
        key: (str(value) if isinstance(value, Path) else value) for key, value in vars(args).items()
    }
    with open(args.output, "w", encoding="utf-8") as output_file:
        json.dump(
            {"generated_by": "tools/find_variants.py", "params": params, "rules": final_rules},
            output_file,
            ensure_ascii=False,
            indent=1,
        )
        output_file.write("\n")

    args.report.parent.mkdir(parents=True, exist_ok=True)
    with open(args.report, "w", encoding="utf-8", newline="") as report_file:
        writer = csv.DictWriter(report_file, fieldnames=list(report[0]))
        writer.writeheader()
        writer.writerows(report)

    kinds = Counter(rule["kind"] for rule in final_rules)
    print(f"wrote {len(final_rules)} rules to {args.output}: {dict(kinds)}")
    print(f"wrote {len(report):,} candidates to {args.report}", file=sys.stderr)


if __name__ == "__main__":
    main()
