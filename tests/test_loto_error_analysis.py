"""Tests for tools/loto_error_analysis.py."""

from tools.loto_error_analysis import (
    align_words,
    char_distance,
    classify_region,
    error_regions,
    token_errors,
    z_bin,
)


class TestAlignWords:
    def test_identical(self):
        ops = align_words(["a", "b"], ["a", "b"])
        assert [op for op, _, _ in ops] == ["match", "match"]

    def test_edit_count_is_levenshtein(self):
        ops = align_words(["a", "b", "c", "d"], ["a", "x", "d", "e"])
        edits = [op for op, _, _ in ops if op != "match"]
        assert len(edits) == 3

    def test_empty_sides(self):
        assert align_words([], ["a"]) == [("ins", None, "a")]
        assert align_words(["a"], []) == [("del", "a", None)]

    def test_ops_reconstruct_both_sides(self):
        reference = ["uma", "ngabe", "ke", "yebo"]
        hypothesis = ["umangabe", "ke", "ya", "yebo"]
        ops = align_words(reference, hypothesis)
        assert [ref for _, ref, _ in ops if ref is not None] == reference
        assert [hyp for _, _, hyp in ops if hyp is not None] == hypothesis


def test_char_distance():
    assert char_distance("kodwa", "koda") == 1
    assert char_distance("", "abc") == 3
    assert char_distance("same", "same") == 0


def test_error_regions_group_consecutive_edits():
    ops = align_words(["a", "b", "c", "d", "e"], ["a", "x", "y", "d", "z"])
    regions = error_regions(ops)
    assert regions == [(["b", "c"], ["x", "y"], 2), (["e"], ["z"], 1)]


class TestClassifyRegion:
    def test_spacing(self):
        assert classify_region(["kodwa", "ke"], ["kodwake"], 0.25) == "spacing"

    def test_filler(self):
        assert classify_region(["mhm"], [], 0.25) == "filler"
        assert classify_region(["yeah"], ["ya"], 0.25) == "filler"

    def test_spelling_near_miss(self):
        assert classify_region(["kodwa"], ["koda"], 0.25) == "spelling"

    def test_unrelated_substitution(self):
        assert classify_region(["ngake"], ["umuntu"], 0.25) == "substitution"

    def test_deletion_and_insertion(self):
        assert classify_region(["umuntu"], [], 0.25) == "deletion"
        assert classify_region([], ["umuntu"], 0.25) == "insertion"

    def test_filler_mixed_with_content_is_not_filler(self):
        assert classify_region(["mhm", "umuntu"], [], 0.25) == "deletion"


def test_token_errors_marks_non_matches():
    ops = align_words(["a", "b", "c"], ["a", "x"])
    assert token_errors(ops) == [("a", False), ("b", True), ("c", True)]


def test_z_bin():
    z_by_term = {"uma": 40.0, "ukuthi": -3.0, "khona": 0.5}
    assert z_bin("uma", z_by_term, 2.0) == "T-favored"
    assert z_bin("ukuthi", z_by_term, 2.0) == "T-avoided"
    assert z_bin("khona", z_by_term, 2.0) == "neutral"
    assert z_bin("absent", z_by_term, 2.0) == "rare for T"
