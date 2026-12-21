"""Tests for tools/recording_bandwidth.py."""

import numpy as np
import pytest

from tools.recording_bandwidth import bandwidth_row

SAMPLE_RATE = 48000


def pink_noise(samples: int, generator: np.random.Generator) -> np.ndarray:
    """Return noise whose power falls with frequency, like speech's long-term spectrum."""
    spectrum = np.fft.rfft(generator.standard_normal(samples))
    frequencies = np.fft.rfftfreq(samples, 1.0 / SAMPLE_RATE)
    spectrum[1:] /= np.sqrt(frequencies[1:] / 1000.0)
    return np.fft.irfft(spectrum, samples)


def low_pass(waveform: np.ndarray, cutoff_hz: float) -> np.ndarray:
    """Remove everything above `cutoff_hz`, like an upsampled or codec-limited recording."""
    spectrum = np.fft.rfft(waveform)
    frequencies = np.fft.rfftfreq(waveform.size, 1.0 / SAMPLE_RATE)
    spectrum[frequencies > cutoff_hz] = 0.0
    filtered = np.fft.irfft(spectrum, waveform.size)
    # quantize to 16 bits, as the recordings are
    return np.round(filtered / np.abs(filtered).max() * 0.5 * 32767) / 32767


@pytest.fixture
def full_band():
    noise = pink_noise(SAMPLE_RATE * 20, np.random.default_rng(1))
    return np.round(noise / np.abs(noise).max() * 0.5 * 32767) / 32767


def test_full_band_reaches_nyquist(full_band):
    row = bandwidth_row(full_band, SAMPLE_RATE)
    assert row["rolloff_40db_hz"] > 20000
    assert row["band_above_12k_db"] > -20


def test_hard_cutoff_puts_every_rolloff_at_it(full_band):
    row = bandwidth_row(low_pass(full_band, 8000.0), SAMPLE_RATE)
    for drop in (40, 60, 80):
        assert row[f"rolloff_{drop}db_hz"] == pytest.approx(8000, abs=400)
    assert row["band_above_12k_db"] < -60


def test_bands_above_nyquist_are_blank():
    noise = pink_noise(16000 * 20, np.random.default_rng(1))
    row = bandwidth_row(noise, 16000)
    assert row["band_8_12k_db"] == ""
    assert row["band_above_12k_db"] == ""
