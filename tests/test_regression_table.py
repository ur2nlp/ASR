"""Tests for tools/regression_table.py."""

import pytest

from tools.regression_table import build_rows, parse_example

RECORDING_A = "a" * 32
RECORDING_B = "b" * 32
RECORDING_C = "c" * 32

METADATA = {
    RECORDING_A: {
        "recording": RECORDING_A, "session": "s1", "conversation": "D1", "speakers": "X;Y",
        "transcriber": "T1", "batch": "1", "date": "2024-01-01", "chunk": "1",
    },
    RECORDING_B: {
        "recording": RECORDING_B, "session": "s2", "conversation": "D1", "speakers": "X;Y",
        "transcriber": "T2", "batch": "1", "date": "2024-01-02", "chunk": "1",
    },
    RECORDING_C: {
        "recording": RECORDING_C, "session": "s3", "conversation": "D2", "speakers": "Z;W",
        "transcriber": "T1", "batch": "2", "date": "2024-01-03", "chunk": "2",
    },
}
SAMPLE_RATES = {RECORDING_A: "32000", RECORDING_B: "44100", RECORDING_C: "48000"}
DURATIONS = {
    f"{RECORDING_A}_000.wav": 3600.0,
    f"{RECORDING_B}_000.wav": 1800.0,
    f"{RECORDING_C}_000_01.wav": 900.0,
}


def _record(example: str, reference: str, errors: tuple[int, int, int] = (1, 0, 0)) -> dict:
    substitutions, deletions, insertions = errors
    return {
        "example": example, "reference": reference, "hypothesis": "",
        "ref_words": len(reference.split()), "ref_chars": len(reference),
        "substitutions": substitutions, "deletions": deletions, "insertions": insertions,
        "char_edits": 2,
    }


def _folds():
    """Fold 0 tests A and trains on B, C; fold 1 tests B, C and trains on A."""
    example_a, example_b, example_c = DURATIONS
    fold_0 = (
        "0",
        [_record(example_a, "sawubona baba")],
        [
            {"example": example_a, "split": "test"},
            {"example": example_b, "split": "train"},
            {"example": example_c, "split": "train"},
        ],
    )
    fold_1 = (
        "1",
        [_record(example_b, "baba yebo"), _record(example_c, "ngiyabonga kakhulu", (0, 1, 2))],
        [
            {"example": example_a, "split": "train"},
            {"example": example_b, "split": "test"},
            {"example": example_c, "split": "test"},
        ],
    )
    return [fold_0, fold_1]


def _rows():
    rows = build_rows(_folds(), METADATA, SAMPLE_RATES, DURATIONS)
    return {row["example"]: row for row in rows}


class TestParseExample:
    def test_plain_segment(self):
        assert parse_example(f"{RECORDING_A}_007.wav") == (RECORDING_A, 7, None)

    def test_long_span_piece(self):
        assert parse_example(f"{RECORDING_A}_007_03.wav") == (RECORDING_A, 7, 3)

    def test_unexpected_name_is_an_error(self):
        with pytest.raises(ValueError, match="Unexpected"):
            parse_example("short_001.wav")


class TestBuildRows:
    def test_one_row_per_tested_utterance(self):
        assert len(_rows()) == 3

    def test_dyad_exposure_counts_only_the_fold_training_split(self):
        rows = _rows()
        # fold 0 trains on B (dyad D1, 0.5 h) and C (D2); A's own session is test
        assert rows[f"{RECORDING_A}_000.wav"]["dyad_train_hours"] == 0.5
        # fold 1 trains on A only (D1, 1 h); C's dyad D2 is unseen
        assert rows[f"{RECORDING_B}_000.wav"]["dyad_train_hours"] == 1.0
        assert rows[f"{RECORDING_C}_000_01.wav"]["dyad_train_hours"] == 0.0

    def test_totals_and_transcriber_exposure(self):
        row = _rows()[f"{RECORDING_A}_000.wav"]
        assert row["dyad_total_hours"] == 1.5
        assert row["session_hours"] == 1.0
        # fold 0 trains on C (T1, 0.25 h) and B (T2)
        assert row["transcriber_train_hours"] == 0.25
        assert row["fold_train_hours"] == 0.75

    def test_oov_is_against_the_fold_training_references(self):
        rows = _rows()
        # fold 0's training vocabulary: baba yebo ngiyabonga kakhulu
        assert rows[f"{RECORDING_A}_000.wav"]["oov_tokens"] == 1
        assert rows[f"{RECORDING_A}_000.wav"]["oov_rate"] == 0.5
        # fold 1's training vocabulary: sawubona baba
        assert rows[f"{RECORDING_C}_000_01.wav"]["oov_rate"] == 1.0

    def test_utterance_fields(self):
        row = _rows()[f"{RECORDING_C}_000_01.wav"]
        assert row["errors"] == 3
        assert row["is_long_span_piece"] == 1
        assert row["piece_index"] == 1
        assert row["sample_rate"] == "48000"
        assert row["speech_rate_wps"] == round(2 / 900.0, 4)

    def test_example_tested_twice_is_an_error(self):
        folds = _folds()
        folds[1][1].append(_record(f"{RECORDING_A}_000.wav", "sawubona"))
        with pytest.raises(ValueError, match="more than one fold"):
            build_rows(folds, METADATA, SAMPLE_RATES, DURATIONS)

    def test_prediction_outside_the_test_split_is_an_error(self):
        folds = _folds()
        folds[0][2][0]["split"] = "dev"
        with pytest.raises(ValueError, match="not test"):
            build_rows(folds, METADATA, SAMPLE_RATES, DURATIONS)
