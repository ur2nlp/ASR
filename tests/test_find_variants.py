"""Tests for tools/find_variants.py."""

from collections import Counter

import pytest

from tools.find_variants import (
    PPMI,
    Corpus,
    choose_norm,
    cosine,
    families_of,
    one_edit_apart,
    spacing_candidates,
    transcriber_share,
)


def corpus_from(sessions: dict[tuple[str, str], list[str]]) -> Corpus:
    """Build a corpus from `{(group, session): [line, ...]}`."""
    lines = []
    for (group, session), texts in sessions.items():
        for line in texts:
            lines.append({"group": group, "session": session, "words": line.split()})
    return Corpus(lines)


class TestOneEditApart:
    def test_substitution_insertion_deletion(self):
        assert one_edit_apart("koda", "kodw")
        assert one_edit_apart("koda", "kodwa")
        assert one_edit_apart("kodwa", "koda")

    def test_not_one_edit(self):
        assert not one_edit_apart("koda", "koda")
        assert not one_edit_apart("koud", "kodwa")
        assert not one_edit_apart("ab", "ba")


def test_corpus_counts_words_and_pairs():
    corpus = corpus_from({("A", "s1"): ["kodwa ke yebo", "kodwa ke"]})
    assert corpus.count("A", ("kodwa",)) == 2
    assert corpus.count("A", ("kodwa", "ke")) == 2
    assert corpus.group_tokens["A"] == 5


def test_spacing_candidates_need_attested_joined_seed():
    corpus = corpus_from({("A", "s1"): ["kodwa ke", "kodwake"], ("B", "s2"): ["yebo ke"]})
    found = spacing_candidates(corpus, {"kodwake": 5.0}, seed_z=3.0)
    assert found == [(("kodwa", "ke"), ("kodwake",))]


class TestTranscriberShare:
    def test_convention_follows_transcriber(self):
        # A always writes koda, B always kodwa, in every session
        sessions = {}
        for index in range(3):
            sessions[("A", f"a{index}")] = ["koda koda koda"]
            sessions[("B", f"b{index}")] = ["kodwa kodwa kodwa"]
        corpus = corpus_from(sessions)
        share, used = transcriber_share(corpus, ("koda",), ("kodwa",), min_uses=3)
        assert used == 6
        assert share == pytest.approx(1.0)

    def test_choice_varying_by_session_not_transcriber(self):
        # both transcribers mix the two words the same way across their sessions
        sessions = {
            ("A", "a0"): ["wakhe wakhe wakhe"],
            ("A", "a1"): ["wakho wakho wakho"],
            ("B", "b0"): ["wakhe wakhe wakhe"],
            ("B", "b1"): ["wakho wakho wakho"],
        }
        corpus = corpus_from(sessions)
        share, _ = transcriber_share(corpus, ("wakhe",), ("wakho",), min_uses=3)
        assert share == pytest.approx(0.0)


def test_families_are_connected_components():
    pairs = [(("a",), ("b",)), (("b",), ("c",)), (("x",), ("y",))]
    families = sorted(sorted(family) for family in families_of(pairs))
    assert families == [[("a",), ("b",), ("c",)], [("x",), ("y",)]]


def test_norm_is_the_majority_vote_not_the_largest_count():
    # one large transcriber writes hlampe; two smaller ones write mhlampe
    corpus = corpus_from(
        {
            ("A", "a"): ["hlampe"] * 100,
            ("B", "b"): ["mhlampe"] * 10,
            ("C", "c"): ["mhlampe"] * 10,
        }
    )
    norm, votes = choose_norm(corpus, {("hlampe",), ("mhlampe",)}, min_user_uses=5)
    assert norm == ("mhlampe",)
    assert votes[("mhlampe",)] == 2


def test_ppmi_drops_rare_context_features_and_cosine_is_bounded():
    word_counts = Counter({"a": 100, "b": 100, "rare": 1})
    ppmi = PPMI(word_counts, alpha=0.75, min_count=50)
    weights = ppmi.weigh(Counter({"L:a": 5, "R:rare": 5}))
    assert "R:rare" not in weights
    assert cosine(weights, weights) == pytest.approx(1.0)
    assert cosine(weights, {}) == 0.0
