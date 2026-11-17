"""Word-level variant rules: replace or delete word sequences in a single pass.

A rule rewrites one word sequence (its `source`, one or more words) as another (its
`target`, zero or more words; zero words deletes the source). Rules live in a JSON file,
so the full list is readable and editable without touching code:

    {"rules": [
        {"source": "koda", "target": "kodwa"},
        {"source": "kodwake", "target": "kodwa ke"},
        {"source": "mhm", "target": ""}
    ]}

Any other keys on a rule (evidence, scores) are kept for reading and ignored here.

Application is one left-to-right pass over the words, and output is never re-scanned, so
one rule's output never feeds another. Loading validates that the result cannot depend on
rule order or on where the scan starts:

- every source is unique;
- no word of a multi-word source is itself a source, and no two sources overlap (a suffix of
  one equal to a prefix of another), so source matches in a text never compete;
- no target contains a source, so applying the rules twice gives the same text as once.

A text where deleting a word brings two others together that form a source is still
rewritten only once; that is the one case the single pass leaves as is.
"""

import json
from pathlib import Path


class VariantRules:
    """A validated set of word-sequence rewrite rules.

    Args:
        rules: Dicts with a `source` and a `target`, each a space-separated word string;
            an empty target deletes the source.

    Raises:
        ValueError: If the rules break any of the conditions in the module docstring.
    """

    def __init__(self, rules: list[dict]) -> None:
        self.rules = rules
        self.table: dict[tuple[str, ...], tuple[str, ...]] = {}
        for rule in rules:
            source = tuple(rule["source"].split())
            target = tuple(rule["target"].split())
            if not source:
                raise ValueError(f"rule with an empty source: {rule}")
            if source in self.table:
                raise ValueError(f"duplicate source: {' '.join(source)!r}")
            self.table[source] = target
        self.lengths = sorted({len(source) for source in self.table}, reverse=True)
        self._validate()

    @classmethod
    def from_json(cls, path: str | Path) -> "VariantRules":
        """Load rules from a JSON file with a top-level `rules` list."""
        with open(path, encoding="utf-8") as rules_file:
            return cls(json.load(rules_file)["rules"])

    def __len__(self) -> int:
        return len(self.table)

    def _validate(self) -> None:
        problems = []
        single_sources = {source[0] for source in self.table if len(source) == 1}
        multi_sources = [source for source in self.table if len(source) > 1]

        # a word inside a multi-word source must not have a rule of its own
        for source in multi_sources:
            for word in source:
                if word in single_sources:
                    problems.append(f"{word!r} is a source and part of {' '.join(source)!r}")

        # two multi-word sources must not overlap: a suffix of one equal to a prefix of another
        for first in multi_sources:
            for second in multi_sources:
                if first == second:
                    continue
                for size in range(1, min(len(first), len(second))):
                    if first[-size:] == second[:size]:
                        problems.append(
                            f"{' '.join(first)!r} overlaps {' '.join(second)!r}"
                        )

        # targets must be fixed points: no target contains a source
        for source, target in self.table.items():
            for length in self.lengths:
                for start in range(len(target) - length + 1):
                    if target[start : start + length] in self.table:
                        problems.append(
                            f"target of {' '.join(source)!r} contains source "
                            f"{' '.join(target[start : start + length])!r}"
                        )

        if problems:
            listed = "\n  ".join(problems)
            raise ValueError(f"invalid variant rules:\n  {listed}")

    def apply(self, words: list[str]) -> list[str]:
        """Rewrite a word list in one left-to-right pass.

        Args:
            words: Words of one utterance.

        Returns:
            The rewritten words; deleted sources leave nothing behind.
        """
        output: list[str] = []
        index = 0
        while index < len(words):
            for length in self.lengths:
                candidate = tuple(words[index : index + length])
                if len(candidate) == length and candidate in self.table:
                    output.extend(self.table[candidate])
                    index += length
                    break
            else:
                output.append(words[index])
                index += 1
        return output

    def apply_text(self, text: str) -> str:
        """Rewrite a whitespace-separated string; whitespace is normalized to single spaces."""
        return " ".join(self.apply(text.split()))
