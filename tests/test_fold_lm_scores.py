"""Tests for tools/fold_lm_scores.py and the LM-score join in tools/regression_table.py."""

import math

import pytest

from tools.fold_lm_scores import (
    WORD_BOUNDARY,
    bits_per_unit,
    score,
    to_characters,
    to_pieces,
    training_references,
)
from tools.regression_table import join_columns


class FakeTokenizer:
    """Map each word to a fixed id, standing in for a subword tokenizer."""

    class Encoding:
        def __init__(self, input_ids):
            self.input_ids = input_ids

    def __call__(self, text, add_special_tokens=True):
        assert add_special_tokens is False
        return self.Encoding([len(word) for word in text.split()])


class TestUnits:
    def test_characters_mark_word_boundaries(self):
        assert to_characters("ab c") == f"a b {WORD_BOUNDARY} c"

    def test_pieces_are_id_tokens_without_special_tokens(self):
        assert to_pieces("sawubona baba", FakeTokenizer()) == "p8 p4"


class TestTrainingReferences:
    def test_only_nonempty_training_references(self):
        assignment = [
            {"example": "a", "split": "train"},
            {"example": "b", "split": "test"},
            {"example": "c", "split": "train"},
            {"example": "d", "split": "dev"},
            {"example": "e", "split": "train"},
            {"example": "f", "split": "train"},
        ]
        reference_of = {"a": "yebo", "b": "cha", "c": "", "d": "kahle", "f": "baba"}
        # c is empty, e was never tested (filtered out)
        assert training_references(assignment, reference_of) == ["yebo", "baba"]


class TestBitsPerUnit:
    def test_converts_log10_to_bits(self):
        # probability 1/8 over 3 units is 1 bit per unit
        assert bits_per_unit(math.log10(1 / 8), 3) == pytest.approx(1.0)

    def test_zero_units_gives_blank(self):
        assert bits_per_unit(-1.0, 0) == ""


class FakeModel:
    """Stand in for `kenlm.Model.full_scores`: one fixed score per token, then `</s>`."""

    def full_scores(self, line, bos=True, eos=True):
        assert bos and eos
        for token in line.split():
            yield (-1.0, 2, token == "zz")
        yield (-3.0, 2, False)


class TestScore:
    def test_keeps_end_of_sentence_apart(self):
        tokens_log10, eos_log10, unknown = score(FakeModel(), "a b zz")
        assert tokens_log10 == pytest.approx(-3.0)
        assert eos_log10 == pytest.approx(-3.0)
        assert unknown == 1


class TestJoinColumns:
    def test_adds_columns_by_example(self):
        rows = [{"example": "a", "fold": "0"}, {"example": "b", "fold": "1"}]
        extra = [
            {"example": "b", "fold": "1", "char_bits_per_char": "2.0"},
            {"example": "a", "fold": "0", "char_bits_per_char": "3.0"},
        ]
        assert join_columns(rows, extra) == ["char_bits_per_char"]
        assert rows[0]["char_bits_per_char"] == "3.0"

    def test_missing_example_is_an_error(self):
        with pytest.raises(ValueError, match="No extra row"):
            join_columns([{"example": "a", "fold": "0"}], [{"example": "b", "fold": "0", "x": 1}])

    def test_fold_disagreement_is_an_error(self):
        with pytest.raises(ValueError, match="fold"):
            join_columns([{"example": "a", "fold": 0}], [{"example": "a", "fold": "1", "x": 1}])
