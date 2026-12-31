"""Tests for tools/regression_frame.py."""

import math
import statistics

import pytest

from tools.regression_frame import (
    STANDARDIZED_COLUMNS,
    add_exposure_split,
    cap_column,
    bandwidth_class,
    build_frame,
    session_bandwidth_classes,
)


def table_row(example, dyad, session, hours, ref_words=10, errors=5, speech_rate=2.0):
    """Return a utterance-table row as read from CSV (all strings)."""
    row = {
        "example": example,
        "fold": "0",
        "session": session,
        "dyad": dyad,
        "recording": example.split("_")[0],
        "transcriber": "t1",
        "batch": "1",
        "sample_rate": "32000",
        "errors": str(errors),
        "substitutions": str(errors),
        "deletions": "0",
        "insertions": "0",
        "ref_words": str(ref_words),
        "ref_chars": str(5 * ref_words),
        "char_edits": str(2 * errors),
        "dyad_train_hours": str(hours),
        "is_long_span_piece": "0",
    }
    for column in STANDARDIZED_COLUMNS:
        row[column] = str(speech_rate)
    return row


class TestExposureSplit:
    def test_within_averages_zero_per_dyad_and_between_is_centered(self):
        rows = [
            {"dyad": "A", "dyad_train_hours": 1.0},
            {"dyad": "A", "dyad_train_hours": 2.0},
            {"dyad": "A", "dyad_train_hours": 3.0},
            {"dyad": "B", "dyad_train_hours": 4.0},
        ]
        add_exposure_split(rows)
        # dyad means 2 and 4; utterance-weighted grand mean 2.5
        assert [row["exposure_within"] for row in rows] == [-1.0, 0.0, 1.0, 0.0]
        assert [row["exposure_between"] for row in rows] == [-0.5, -0.5, -0.5, 1.5]
        assert statistics.fmean(row["exposure_between"] for row in rows) == pytest.approx(0.0)


class TestBandwidth:
    @pytest.mark.parametrize(
        "rolloff, expected",
        [(8000.0, "bw7k"), (9900.0, "bw10k"), (13000.0, "bw10k"), (16280.0, "bw16k")],
    )
    def test_classes(self, rolloff, expected):
        assert bandwidth_class(rolloff) == expected

    def test_session_median_decides(self):
        bandwidth_rows = [
            {"recording": "r1", "rolloff_60db_hz": "9700"},
            {"recording": "r2", "rolloff_60db_hz": "16000"},
            {"recording": "r3", "rolloff_60db_hz": "9800"},
        ]
        session_of = {"r1": "s", "r2": "s", "r3": "s"}
        assert session_bandwidth_classes(bandwidth_rows, session_of) == {"s": "bw10k"}


class TestBuildFrame:
    def test_constant_covariate_is_an_error(self):
        table = [table_row("r1_000.wav", "A", "s1", 1.0), table_row("r1_001.wav", "A", "s1", 1.0)]
        with pytest.raises(ValueError, match="constant"):
            build_frame(table)

    def test_drops_empty_references_and_standardizes(self):
        table = [
            table_row("r1_000.wav", "A", "s1", 1.0, speech_rate=1.0),
            table_row("r1_001.wav", "A", "s1", 1.0, speech_rate=3.0),
            table_row("r1_002.wav", "A", "s1", 1.0, ref_words=0, errors=0),
        ]
        rows, scales = build_frame(table)
        assert [row["example"] for row in rows] == ["r1_000.wav", "r1_001.wav"]
        assert scales["speech_rate_wps"]["mean"] == pytest.approx(2.0)
        assert [row["z_speech_rate_wps"] for row in rows] == pytest.approx([-0.7071, 0.7071],
                                                                           abs=1e-4)
        assert isinstance(rows[0]["errors"], int)

    def test_joins_snr_and_bandwidth(self):
        table = [
            table_row("r1_000.wav", "A", "s1", 1.0, speech_rate=1.0),
            table_row("r1_001.wav", "A", "s1", 1.0, speech_rate=2.0),
        ]
        snr = [
            {"example": "r1_000.wav", "floor_snr_db": "40.0", "clipping_share": "0.0",
             "active_level_dbfs": "-20.0", "active_fraction": "0.5"},
            {"example": "r1_001.wav", "floor_snr_db": "", "clipping_share": "0.001",
             "active_level_dbfs": "-26.0", "active_fraction": "1.0"},
        ]
        bandwidth = [{"recording": "r1", "rolloff_60db_hz": "9900"}]
        rows, _ = build_frame(table, bandwidth_rows=bandwidth, snr_rows=snr)
        assert [row["floor_snr_db"] for row in rows] == ["40.0", ""]
        assert {row["bandwidth_class"] for row in rows} == {"bw10k"}
        # session mean -23 dB: one segment 3 dB louder, one 3 dB quieter
        assert [row["level_within_db_raw"] for row in rows] == pytest.approx([3.0, -3.0])
        assert rows[1]["clipping_share"] == pytest.approx(0.001)
        # every capped covariate keeps its uncapped value
        for column in ("z_piece_bits_per_char", "level_within_db", "log_char_rate"):
            assert f"{column}_raw" in rows[0]
        # 50 chars each; 1 s at half activity (100 per active s) and 2 s at full activity
        # (25 per active s): median 62.5
        assert [row["log_char_rate_raw"] for row in rows] == pytest.approx(
            [math.log(100 / 62.5), math.log(25 / 62.5)]
        )

    def test_missing_snr_row_is_an_error(self):
        table = [
            table_row("r1_000.wav", "A", "s1", 1.0, speech_rate=1.0),
            table_row("r1_001.wav", "A", "s1", 1.0, speech_rate=2.0),
        ]
        with pytest.raises(ValueError, match="No SNR row"):
            build_frame(table, snr_rows=[{"example": "r1_000.wav", "floor_snr_db": "40.0"}])


def test_log_length_is_centered_at_the_median():
    table = [
        table_row("r1_000.wav", "A", "s1", 1.0, ref_words=5, speech_rate=1.0),
        table_row("r1_001.wav", "A", "s1", 1.0, ref_words=10, speech_rate=2.0),
        table_row("r1_002.wav", "A", "s1", 1.0, ref_words=40, speech_rate=3.0),
    ]
    rows, scales = build_frame(table)
    assert scales["ref_words"]["median"] == 10
    assert [row["log_length"] for row in rows] == pytest.approx([-0.6931, 0.0, 1.3863], abs=1e-4)


def test_cap_column_winsorizes_at_quantiles():
    rows = [{"x": float(value)} for value in range(101)]
    caps = cap_column(rows, "x", "x_capped", (0.1, 0.9))
    assert caps == pytest.approx([10.0, 90.0])
    assert rows[0]["x_capped"] == pytest.approx(10.0)
    assert rows[50]["x_capped"] == 50.0
    assert rows[100]["x_capped"] == pytest.approx(90.0)
    # the source column is untouched
    assert rows[0]["x"] == 0.0


def test_runaway_repetition_flag():
    table = [
        table_row("r1_000.wav", "A", "s1", 1.0, ref_words=10, errors=20, speech_rate=1.0),
        table_row("r1_001.wav", "A", "s1", 1.0, ref_words=10, errors=21, speech_rate=2.0),
    ]
    rows, _ = build_frame(table)
    # exactly twice as many errors as words is not runaway; more than twice is
    assert [row["is_runaway_repetition"] for row in rows] == [0, 1]


def test_character_outcome_and_log_length():
    table = [
        table_row("r1_000.wav", "A", "s1", 1.0, ref_words=10, errors=3, speech_rate=1.0),
        table_row("r1_001.wav", "A", "s1", 1.0, ref_words=40, errors=4, speech_rate=2.0),
    ]
    rows, scales = build_frame(table)
    # 50 and 200 reference characters: median 125
    assert scales["ref_chars"]["median"] == 125
    assert [row["log_char_length"] for row in rows] == pytest.approx(
        [math.log(50 / 125), math.log(200 / 125)]
    )
    assert [row["char_edits"] for row in rows] == [6, 8]
