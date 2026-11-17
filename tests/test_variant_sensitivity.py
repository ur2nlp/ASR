"""Tests for tools/variant_sensitivity.py."""

import json

import pytest

from src.variant_rules import VariantRules
from tools.variant_sensitivity import Pair, gap, merges, split_lines


def test_merges_ignore_norm_direction():
    forward = merges([{"source": "koda", "target": "kodwa"}, {"source": "mhm", "target": ""}])
    backward = merges([{"source": "kodwa", "target": "koda"}, {"source": "mhm", "target": ""}])
    assert forward == backward
    assert frozenset(("mhm",)) in forward


def test_split_lines_splits_each_group_by_session():
    lines = [
        {"group": group, "session": f"{group}{index}", "words": ["x"]}
        for group in ("A", "B")
        for index in range(4)
    ]
    first, second = split_lines(lines, seed=1)
    for group in ("A", "B"):
        first_sessions = {line["session"] for line in first if line["group"] == group}
        second_sessions = {line["session"] for line in second if line["group"] == group}
        assert len(first_sessions) == len(second_sessions) == 2
        assert not first_sessions & second_sessions


def test_gap_is_with_minus_without_in_points():
    assert gap({"wo": 50, "w": 40, "ref_words": 100}) == pytest.approx(-10.0)


@pytest.fixture
def pair(tmp_path):
    records = {
        "wo": [
            {"example": "r1_000.wav", "reference": "koda yebo", "hypothesis": "kodwa yebo"},
            {"example": "r1_001.wav", "reference": "sawubona", "hypothesis": "sawubona"},
        ],
        "w": [
            {"example": "r1_000.wav", "reference": "koda yebo", "hypothesis": "koda yebo"},
            {"example": "r1_001.wav", "reference": "sawubona", "hypothesis": "sawubona"},
        ],
    }
    paths = {}
    for arm, rows in records.items():
        path = tmp_path / f"loto2-t-{arm}.jsonl"
        path.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
        paths[arm] = path
    return Pair("t FOCUS", "t", paths)


def test_pair_scores_before_and_after_rules(pair):
    base = pair.score(None)
    assert (base["wo"], base["w"], base["ref_words"]) == (1, 0, 3)
    rules = VariantRules([{"source": "koda", "target": "kodwa"}])
    assert pair.score(rules)["wo"] == 0


def test_pair_rescoring_only_touched_utterances_matches_full(pair):
    rules = VariantRules([{"source": "koda", "target": "kodwa"}])
    assert pair.score(rules, only_words={"koda"}) == pair.score(rules)
