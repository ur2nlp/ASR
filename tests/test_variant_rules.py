"""Tests for src/variant_rules.py."""

import json

import pytest

from src.variant_rules import VariantRules


def make(*pairs: tuple[str, str]) -> VariantRules:
    return VariantRules([{"source": source, "target": target} for source, target in pairs])


class TestApply:
    def test_replace_join_split_delete(self):
        rules = make(("koda", "kodwa"), ("kodwa ke", "kodwake"), ("mhm", ""))
        words = "mhm koda ngiyabona kodwa ke yebo".split()
        assert rules.apply(words) == ["kodwa", "ngiyabona", "kodwake", "yebo"]

    def test_split_one_word_into_two(self):
        rules = make(("ayingeke", "ayi ngeke"))
        assert rules.apply_text("ayingeke ngithi") == "ayi ngeke ngithi"

    def test_untouched_words_pass_through(self):
        rules = make(("koda", "kodwa"))
        assert rules.apply_text("  yebo   kahle ") == "yebo kahle"

    def test_partial_multiword_match_at_end(self):
        rules = make(("kodwa ke", "kodwake"))
        assert rules.apply_text("yebo kodwa") == "yebo kodwa"

    def test_output_is_not_rescanned(self):
        rules = make(("mhm", ""), ("ya ke", "yake"))
        # deleting mhm brings "ya ke" together, but the pass has already moved on
        assert rules.apply_text("ya mhm ke") == "ya ke"

    def test_idempotent(self):
        rules = make(("koda", "kodwa"), ("kodwake", "kodwa ke"), ("mhm", ""))
        once = rules.apply_text("koda mhm kodwake")
        assert rules.apply_text(once) == once


class TestValidation:
    def test_duplicate_source(self):
        with pytest.raises(ValueError, match="duplicate"):
            make(("koda", "kodwa"), ("koda", "kodwa2"))

    def test_word_of_multiword_source_with_own_rule(self):
        with pytest.raises(ValueError, match="part of"):
            make(("ke", ""), ("kodwa ke", "kodwake"))

    def test_overlapping_sources(self):
        with pytest.raises(ValueError, match="overlaps"):
            make(("a b", "ab"), ("b c", "bc"))

    def test_target_containing_a_source(self):
        with pytest.raises(ValueError, match="contains source"):
            make(("hlampe", "mhlampe"), ("mhlampe", "mhlambe"))

    def test_split_target_containing_a_source(self):
        with pytest.raises(ValueError, match="contains source"):
            make(("kodwake", "kodwa ke"), ("ke", ""))

    def test_empty_source(self):
        with pytest.raises(ValueError, match="empty source"):
            make(("", "x"))


def test_from_json_ignores_extra_keys(tmp_path):
    path = tmp_path / "rules.json"
    rules = [{"source": "koda", "target": "kodwa", "kind": "spelling", "max_z": 29.5}]
    path.write_text(json.dumps({"params": {}, "rules": rules}))
    loaded = VariantRules.from_json(path)
    assert len(loaded) == 1
    assert loaded.apply_text("koda") == "kodwa"
