"""Tests for tools/snr_estimates.py."""

import math

import numpy as np
import pytest

from tools.snr_estimates import (
    FLOOR_SNR_MINIMUM_DB,
    TARGET_SAMPLING_RATE,
    active_level,
    clipping,
    floor_snr_db,
    frame_powers,
    noise_floor,
    noise_frame_powers,
    wada_snr_db,
    wada_table,
)


@pytest.fixture(scope="module")
def table():
    return wada_table(samples=200_000)


class TestFramePowers:
    def test_constant_signal(self):
        powers = frame_powers(np.full(TARGET_SAMPLING_RATE, 0.5))
        # 1 s at a 10 ms hop with 25 ms frames
        assert powers.shape == (98,)
        assert powers == pytest.approx(0.25)

    def test_short_signal_is_one_frame(self):
        assert frame_powers(np.full(100, 0.5)) == pytest.approx([0.25])


class TestNoiseFloor:
    def test_uses_trimmed_no_speech_spans_only(self):
        waveform = np.full(4 * TARGET_SAMPLING_RATE, 0.1)
        # speech everywhere but 1-3 s, and loud spill at the noise span's edges
        waveform[: TARGET_SAMPLING_RATE] = 0.9
        waveform[3 * TARGET_SAMPLING_RATE:] = 0.9
        waveform[TARGET_SAMPLING_RATE:int(1.2 * TARGET_SAMPLING_RATE)] = 0.9
        spans = [(0.0, 1.0, "sawubona"), (1.0, 3.0, "<no-speech>"), (3.0, 4.0, "yebo")]
        powers = noise_frame_powers(waveform, spans, trim_seconds=0.25, min_seconds=0.5)
        power, seconds, silent = noise_floor(powers)
        assert power == pytest.approx(0.01)
        assert seconds == pytest.approx(1.5, abs=0.03)
        assert silent == 0.0

    def test_short_spans_are_skipped(self):
        spans = [(0.0, 0.8, "<no-speech>")]
        powers = noise_frame_powers(np.ones(TARGET_SAMPLING_RATE), spans, 0.25, 0.5)
        assert powers.size == 0
        assert noise_floor(powers) == (None, 0.0, 0.0)

    def test_pooled_recordings_share_one_floor(self):
        span = [(0.0, 1.0, "<no-speech>")]
        quiet = noise_frame_powers(np.full(TARGET_SAMPLING_RATE, 0.1), span, 0.1, 0.3)
        loud = noise_frame_powers(np.full(TARGET_SAMPLING_RATE, 0.3), span, 0.1, 0.3)
        # three times as much quiet audio: the pooled median is the quiet level
        power, _, _ = noise_floor(np.concatenate([quiet, quiet, quiet, loud]))
        assert power == pytest.approx(0.01)

    def test_digital_silence_is_reported(self):
        waveform = np.zeros(2 * TARGET_SAMPLING_RATE)
        powers = noise_frame_powers(waveform, [(0.0, 2.0, "<NO-SPEECH>")], 0.25, 0.5)
        power, _, silent = noise_floor(powers)
        assert power == 0.0
        assert silent == 1.0


class TestFloorSnr:
    def test_known_ratio(self):
        # speech power 0.99 above a 0.01 floor: 99x
        assert floor_snr_db(1.0, 0.01) == pytest.approx(10 * math.log10(99))

    def test_clamped_when_not_louder_than_noise(self):
        assert floor_snr_db(0.01, 0.01) == FLOOR_SNR_MINIMUM_DB


class TestWada:
    def test_table_is_increasing(self, table):
        statistics, snrs = table
        assert np.all(np.diff(statistics) > 0)
        assert np.all(np.diff(snrs) > 0)

    @pytest.mark.parametrize("snr", [0.0, 10.0, 20.0, 40.0])
    def test_recovers_simulated_snr(self, table, snr):
        generator = np.random.default_rng(7)
        speech = generator.gamma(0.4, 1.0, 160_000) * generator.choice([-1.0, 1.0], 160_000)
        noise = generator.standard_normal(160_000)
        speech *= math.sqrt(10 ** (snr / 10) * np.mean(noise**2) / np.mean(speech**2))
        assert wada_snr_db(speech + noise, table) == pytest.approx(snr, abs=1.5)


class TestActiveLevel:
    def test_pauses_do_not_lower_the_level(self):
        # 1 s of steady speech-level signal, then 1 s of near silence
        speech = np.full(TARGET_SAMPLING_RATE, 0.1)
        waveform = np.concatenate([speech, np.full(TARGET_SAMPLING_RATE, 1e-4)])
        power, share = active_level(waveform)
        assert power == pytest.approx(0.01, rel=0.02)
        assert share == pytest.approx(0.5, abs=0.02)
        # the plain mean is about 3 dB lower
        assert np.mean(waveform**2) == pytest.approx(0.005, rel=0.02)

    def test_steady_signal_is_all_active(self):
        power, share = active_level(np.full(TARGET_SAMPLING_RATE, 0.2))
        assert power == pytest.approx(0.04)
        assert share == 1.0

    def test_digital_silence(self):
        assert active_level(np.zeros(TARGET_SAMPLING_RATE)) == (0.0, 0.0)


class TestClipping:
    def test_counts_full_scale_samples(self):
        waveform = np.array([0.1, -0.5, 32767 / 32768, -1.0, 0.99])
        share, peak = clipping(waveform)
        assert share == pytest.approx(2 / 5)
        assert peak == pytest.approx(0.0)

    def test_unclipped_peak(self):
        share, peak = clipping(np.array([0.5, -0.25]))
        assert share == 0.0
        assert peak == pytest.approx(20 * math.log10(0.5))
