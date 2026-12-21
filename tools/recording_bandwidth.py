"""Measure each raw recording's effective audio bandwidth at its native sample rate.

A recording's nominal sample rate need not be its real bandwidth: phone and app pipelines often
upsample, so a 48 kHz file may hold 16 kHz audio (nothing above 8 kHz) or codec output (cut
near 7 or 12 kHz). The model only ever sees 0-8 kHz (prepared audio is resampled to 16 kHz), but
the transcribers heard the full band, where fricatives (s / sh / hl / dl) and click bursts carry
energy, so the real bandwidth is the variable for any effect through transcription quality.

From the long-term average spectrum (Welch) of the recording's speech spans, smoothed over
`SMOOTHING_HZ`:

- `rolloff_{40,60,80}db_hz`: the highest frequency whose level is within 40 / 60 / 80 dB of the
  speech band's (`SPEECH_BAND_HZ`) median level. Natural speech fades gradually, so the three
  spread apart; a hard cutoff (upsampling, a codec low-pass) puts all three at the cutoff.
- `band_8_12k_db`, `band_above_12k_db`: median level in those bands relative to the speech
  band (blank above the recording's Nyquist frequency).

Only the transcript's speech spans are used: the `<no-speech>` spans sit near digital silence in
this corpus. Run on circ as a CPU job (`-p standard`): it decodes every raw recording. Reads only
`{recording}.wav` / `.txt` pairs (never other files in the raw directory).

Usage:
    python tools/recording_bandwidth.py --raw-dir data/zulu/raw \\
        --output outputs/regression/recording_bandwidth.csv
"""

import argparse
import csv
import glob
import os
import sys

import numpy as np

from tools.prepare_zulu import is_no_speech, parse_spans

SPEECH_BAND_HZ = (300.0, 3000.0)
SMOOTHING_HZ = 200.0
WELCH_SEGMENT_SECONDS = 0.05
ROLLOFF_DROPS_DB = (40, 60, 80)

COLUMNS = [
    "recording",
    "sample_rate",
    "speech_seconds",
    "rolloff_40db_hz",
    "rolloff_60db_hz",
    "rolloff_80db_hz",
    "band_8_12k_db",
    "band_above_12k_db",
]


def average_spectrum_db(waveform: np.ndarray, sample_rate: int) -> tuple[np.ndarray, np.ndarray]:
    """Return a waveform's long-term average power spectrum in dB, median-smoothed.

    Args:
        waveform: Audio samples. (num_samples,)
        sample_rate: Samples per second.

    Returns:
        The bin frequencies in Hz and the smoothed levels in dB. (num_bins,) each
    """
    from scipy.signal import medfilt, welch

    segment_samples = int(WELCH_SEGMENT_SECONDS * sample_rate)
    frequencies, power = welch(waveform, fs=sample_rate, nperseg=segment_samples)
    levels = 10.0 * np.log10(np.maximum(power, 1e-30))
    bin_hz = frequencies[1] - frequencies[0]
    # medfilt needs an odd window
    window = 2 * int(SMOOTHING_HZ / bin_hz / 2) + 1
    return frequencies, medfilt(levels, window)


def band_level(frequencies: np.ndarray, levels: np.ndarray, low: float, high: float) -> float:
    """Return the median level over [low, high) Hz, or NaN if no bin falls there."""
    in_band = (frequencies >= low) & (frequencies < high)
    if not in_band.any():
        return float("nan")
    return float(np.median(levels[in_band]))


def bandwidth_row(waveform: np.ndarray, sample_rate: int) -> dict:
    """Measure one recording's bandwidth from its speech audio.

    Args:
        waveform: The recording's concatenated speech spans. (num_samples,)
        sample_rate: Samples per second.

    Returns:
        The `COLUMNS` values except `recording`; band columns are blank above Nyquist.
    """
    frequencies, levels = average_spectrum_db(waveform, sample_rate)
    reference = band_level(frequencies, levels, *SPEECH_BAND_HZ)
    row = {
        "sample_rate": sample_rate,
        "speech_seconds": round(waveform.size / sample_rate, 1),
    }
    for drop in ROLLOFF_DROPS_DB:
        above = frequencies[levels >= reference - drop]
        row[f"rolloff_{drop}db_hz"] = round(float(above.max()))
    nyquist = sample_rate / 2
    for column, low, high in (
        ("band_8_12k_db", 8000.0, 12000.0),
        ("band_above_12k_db", 12000.0, nyquist),
    ):
        if low >= nyquist:
            row[column] = ""
            continue
        level = band_level(frequencies, levels, low, high)
        row[column] = "" if np.isnan(level) else round(level - reference, 1)
    return row


def speech_audio(raw_dir: str, recording: str) -> tuple[np.ndarray, int]:
    """Load a raw recording at its native rate and keep only its speech spans.

    Args:
        raw_dir: Directory of raw `{recording}.wav` / `.txt` pairs.
        recording: The recording id.

    Returns:
        The concatenated speech spans (first channel) and the native sample rate.
    """
    import soundfile

    # audio: (num_samples, num_channels)
    audio, sample_rate = soundfile.read(
        os.path.join(raw_dir, f"{recording}.wav"), always_2d=True
    )
    mono = audio[:, 0]
    pieces = []
    for start, end, text in parse_spans(os.path.join(raw_dir, f"{recording}.txt")):
        if not text or is_no_speech(text):
            continue
        pieces.append(mono[int(start * sample_rate):int(end * sample_rate)])
    if not pieces:
        return np.zeros(0), sample_rate
    return np.concatenate(pieces), sample_rate


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--raw-dir", default="data/zulu/raw")
    parser.add_argument("--output", default="outputs/regression/recording_bandwidth.csv")
    return parser.parse_args()


def main() -> None:
    """Measure every raw recording with a transcript and write one row per recording."""
    args = parse_args()
    recordings = sorted(
        os.path.basename(path)[: -len(".wav")]
        for path in glob.glob(os.path.join(args.raw_dir, "*.wav"))
        if os.path.exists(path[: -len(".wav")] + ".txt")
    )
    print(f"{len(recordings)} recordings", file=sys.stderr)

    rows = []
    for index, recording in enumerate(recordings):
        waveform, sample_rate = speech_audio(args.raw_dir, recording)
        if waveform.size < int(WELCH_SEGMENT_SECONDS * sample_rate):
            print(f"Warning: {recording} has no speech audio; skipped", file=sys.stderr)
            continue
        rows.append({"recording": recording, **bandwidth_row(waveform, sample_rate)})
        if (index + 1) % 50 == 0:
            print(f"{index + 1}/{len(recordings)} recordings", file=sys.stderr)

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {args.output}", file=sys.stderr)


if __name__ == "__main__":
    main()
