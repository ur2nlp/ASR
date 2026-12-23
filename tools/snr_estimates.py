"""Estimate each prepared segment's signal-to-noise ratio, two ways, for the WER regression.

Both estimates are computed on 16 kHz mono audio, the signal the ASR model was given. At the
recordings' native rates (16-48 kHz) the band above 8 kHz would enter the noise estimate, and
SNR would partly measure sample rate, itself a predictor in the regression.

- **Noise floor** (`floor_snr_db`): the segment's mean power against its *session's* noise
  power, estimated from the transcribers' `<no-speech>` spans: the median 25 ms frame power
  over those spans in all of the session's recordings, each span trimmed by `--trim-seconds`
  at both ends so that speech around an imprecise timestamp stays out. Pooled by session
  because many 5-minute recordings have no long enough `<no-speech>` span of their own, and
  the noise level is a property of the session (one device, one room): over the corpus,
  between-session sd 17.4 dB against a typical within-session sd of 1.1 dB.
  `recording_noise_dbfs` is the recording's own estimate, where it has one, for checking.
  SNR = 10 log10((P_segment - P_noise) / P_noise), clamped at `FLOOR_SNR_MINIMUM_DB` where
  the segment is no louder than the noise. Its weak points:
  the `<no-speech>` spans can hold laughter, the other speaker or untranscribed noise, and the
  segment's mean power includes its pauses. Where the median noise frame is digital silence
  (exact zeros: a gated or muted recording), the noise power is 0 and `floor_snr_db` is
  blank; `noise_silent_fraction` is the share of such frames in the session's noise spans.
- **WADA-SNR** (`wada_snr_db`; Kim & Stern, "Robust signal-to-noise ratio estimation based on
  waveform amplitude distribution analysis", Interspeech 2008): blind, from the segment alone.
  It models clean speech amplitude as gamma-distributed (shape 0.4) and the noise as
  Gaussian, and maps the statistic G = log E|x| - E log|x| to an SNR through a lookup table.
  Here the table is simulated (`wada_table`) rather than copied from the reference
  implementation. Biased for non-stationary noise (babble, music), and range-limited to
  `WADA_SNR_RANGE_DB`.

Level and clipping, per segment:

- **Active-speech level** (`active_level_dbfs`, on the 16 kHz input): the mean power of the
  segment's 25 ms frames that lie within `ACTIVE_THRESHOLD_DB` (15.9 dB, the ITU-T P.56
  margin) of the active level itself, found by fixed-point iteration from the plain mean. A
  simplified P.56 (frame-based, no envelope smoothing or hangover); unlike `segment_dbfs` it
  is not pulled down by pauses, and it needs no noise floor. `active_fraction` is the share
  of frames counted as active.
- **Clipping** (`clipping_share`, `peak_dbfs`, on the raw audio at its native rate): the share
  of samples within `CLIPPING_MARGIN` of full scale, and the peak level. Measured on the raw
  recording over the segment's times (long-span pieces from `--long-span-manifest`, as
  `tools/prepare_zulu.py` cut them), because resampling to 16 kHz rings past the original
  peaks: prepared clips show near-full-scale samples where the raw audio has none. A device
  limiter that clips below full scale is not detected.

Segments are read from the prepared corpus (exactly the clips the model saw); each raw
recording is loaded at 16 kHz the way `tools/prepare_zulu.py` loads it, for its noise spans
only. Sessions come from the corpus metadata (`--metadata`). Run on circ as a CPU job
(`-p standard`): it decodes the whole corpus.

Usage:
    python tools/snr_estimates.py --raw-dir data/zulu/raw \\
        --prepared-dir data/zulu/prepared_v2 --metadata data/zulu/metadata.csv \\
        --long-span-manifest outputs/long_span_alignment/manifest.csv \\
        --output outputs/regression/snr.csv
"""

import argparse
import csv
import glob
import math
import os
import sys
from collections import defaultdict

import numpy as np

from tools.prepare_zulu import (
    TARGET_SAMPLING_RATE,
    is_no_speech,
    load_long_span_manifest,
    parse_spans,
    plan_recording,
)
from tools.regression_table import parse_example

FRAME_SAMPLES = 400
HOP_SAMPLES = 160

FLOOR_SNR_MINIMUM_DB = -30.0

WADA_SPEECH_GAMMA_SHAPE = 0.4
WADA_SNR_RANGE_DB = (-20.0, 100.0)
WADA_TABLE_STEP_DB = 0.5

ACTIVE_THRESHOLD_DB = 15.9
ACTIVE_MAX_ITERATIONS = 50
ACTIVE_TOLERANCE_DB = 0.01

# samples within this fraction of full scale (1.0) count as clipped: int16 full scale is
# 32767 / 32768, so this admits the top two codes
CLIPPING_MARGIN = 2.0 / 32768.0

# floor for |x| before taking logs: quantized clips contain exact zeros
AMPLITUDE_FLOOR = 1e-10

COLUMNS = [
    "example",
    "segment_dbfs",
    "active_level_dbfs",
    "active_fraction",
    "clipping_share",
    "peak_dbfs",
    "recording_noise_dbfs",
    "noise_dbfs",
    "noise_seconds",
    "noise_silent_fraction",
    "floor_snr_db",
    "wada_snr_db",
]


def frame_powers(waveform: np.ndarray) -> np.ndarray:
    """Return the mean power of each 25 ms frame (10 ms hop).

    Args:
        waveform: Audio samples. (num_samples,)

    Returns:
        Per-frame mean squared amplitude; one frame if the waveform is shorter than a frame.
        (num_frames,)
    """
    if waveform.size < FRAME_SAMPLES:
        return np.array([np.mean(waveform**2)])
    # (num_frames, FRAME_SAMPLES)
    frames = np.lib.stride_tricks.sliding_window_view(waveform, FRAME_SAMPLES)[::HOP_SAMPLES]
    return np.mean(frames**2, axis=1)


def noise_frame_powers(
    waveform: np.ndarray,
    spans: list[tuple[float, float, str]],
    trim_seconds: float,
    min_seconds: float,
) -> np.ndarray:
    """Return the frame powers of a recording's usable `<no-speech>` audio.

    Args:
        waveform: The recording at 16 kHz. (num_samples,)
        spans: The recording's (start, end, raw_text) spans, from `parse_spans`.
        trim_seconds: Seconds dropped at each end of every `<no-speech>` span.
        min_seconds: Trimmed spans shorter than this are skipped.

    Returns:
        The frame powers of every usable span, concatenated (empty if none). (num_frames,)
    """
    powers = []
    for start, end, text in spans:
        if not is_no_speech(text):
            continue
        trimmed_start = start + trim_seconds
        trimmed_end = end - trim_seconds
        if trimmed_end - trimmed_start < min_seconds:
            continue
        clip = waveform[
            int(trimmed_start * TARGET_SAMPLING_RATE):int(trimmed_end * TARGET_SAMPLING_RATE)
        ]
        if clip.size == 0:
            continue
        powers.append(frame_powers(clip))
    if not powers:
        return np.zeros(0)
    return np.concatenate(powers)


def noise_floor(powers: np.ndarray) -> tuple[float | None, float, float]:
    """Summarize noise frame powers as a noise floor.

    Args:
        powers: Frame powers from `noise_frame_powers`, possibly pooled. (num_frames,)

    Returns:
        The median frame power (None if there are no frames), the seconds of audio the frames
        span (at the 10 ms hop), and the share of frames that are digital silence.
    """
    if powers.size == 0:
        return None, 0.0, 0.0
    seconds = powers.size * HOP_SAMPLES / TARGET_SAMPLING_RATE
    return float(np.median(powers)), seconds, float(np.mean(powers == 0.0))


def active_level(waveform: np.ndarray) -> tuple[float, float]:
    """Return a waveform's active-speech power and the share of its frames that are active.

    Frames count as active when their power is within `ACTIVE_THRESHOLD_DB` of the active
    power; the active power is the mean over the active frames. Iterated from the mean over
    all frames, which is a lower bound, so the level rises monotonically to the fixed point.

    Args:
        waveform: Audio samples at 16 kHz. (num_samples,)

    Returns:
        The active power (mean squared amplitude) and the active frame share.
    """
    powers = frame_powers(waveform)
    level = float(np.mean(powers))
    if level == 0.0:
        return 0.0, 0.0
    margin = 10.0 ** (-ACTIVE_THRESHOLD_DB / 10.0)
    active = powers >= level * margin
    for _ in range(ACTIVE_MAX_ITERATIONS):
        active = powers >= level * margin
        new_level = float(np.mean(powers[active]))
        converged = abs(10.0 * math.log10(new_level / level)) < ACTIVE_TOLERANCE_DB
        level = new_level
        if converged:
            break
    return level, float(np.mean(active))


def clipping(waveform: np.ndarray) -> tuple[float, float]:
    """Return the share of samples at full scale and the peak level in dBFS.

    Args:
        waveform: Audio samples scaled to [-1, 1], at the native rate. (num_samples,)

    Returns:
        The clipped-sample share and the peak in dBFS (0 dBFS = full scale).
    """
    magnitudes = np.abs(waveform)
    share = float(np.mean(magnitudes >= 1.0 - CLIPPING_MARGIN))
    peak = float(magnitudes.max())
    return share, 20.0 * math.log10(max(peak, AMPLITUDE_FLOOR))


def segment_times(
    recording: str,
    raw_dir: str,
    min_seconds: float,
    long_span_pieces: dict[int, list[dict]] | None,
) -> dict[str, tuple[float, float]]:
    """Return each planned segment's (start, end) seconds, keyed by its `.wav` file name.

    Args:
        recording: The recording id.
        raw_dir: Directory of raw `{recording}.txt` transcripts.
        min_seconds: The minimum segment length `tools/prepare_zulu.py` was run with.
        long_span_pieces: The recording's spans from the long-span manifest, if any.

    Returns:
        File name to (start, end), as `tools/prepare_zulu.py` cut the recording.
    """
    planned = plan_recording(
        recording, os.path.join(raw_dir, f"{recording}.txt"), min_seconds, long_span_pieces
    )
    return {f"{stem}.wav": (start, end) for stem, start, end, _ in planned}


def floor_snr_db(segment_power: float, noise_power: float) -> float:
    """Return the SNR of a segment over a noise floor, clamped at `FLOOR_SNR_MINIMUM_DB`."""
    minimum_ratio = 10.0 ** (FLOOR_SNR_MINIMUM_DB / 10.0)
    ratio = (segment_power - noise_power) / noise_power
    return 10.0 * math.log10(max(ratio, minimum_ratio))


def wada_statistic(waveform: np.ndarray) -> float:
    """Return WADA's G = log E|x| - E log|x| for a waveform."""
    amplitudes = np.maximum(np.abs(waveform), AMPLITUDE_FLOOR)
    return float(np.log(np.mean(amplitudes)) - np.mean(np.log(amplitudes)))


def wada_table(samples: int = 1_000_000, seed: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Simulate the lookup table from WADA's statistic G to SNR.

    Clean speech is drawn as gamma-distributed amplitudes (shape 0.4) with random signs and
    the noise as standard Gaussian; G is computed for every SNR on a grid. The same draws are
    reused at every SNR, so G is smooth in SNR. Below about -10 dB G barely moves from its
    pure-noise value, so estimates there are coarse.

    Args:
        samples: Draws of speech and of noise.
        seed: Random seed.

    Returns:
        The G values (increasing) and their SNRs in dB, for use with `np.interp`.
    """
    generator = np.random.default_rng(seed)
    speech = generator.gamma(WADA_SPEECH_GAMMA_SHAPE, 1.0, samples)
    speech *= generator.choice([-1.0, 1.0], samples)
    noise = generator.standard_normal(samples)
    speech_power = np.mean(speech**2)
    noise_power = np.mean(noise**2)

    low, high = WADA_SNR_RANGE_DB
    snrs = np.arange(low, high + WADA_TABLE_STEP_DB / 2, WADA_TABLE_STEP_DB)
    statistics = []
    for snr in snrs:
        scale = math.sqrt(10.0 ** (snr / 10.0) * noise_power / speech_power)
        statistics.append(wada_statistic(scale * speech + noise))
    # G is flat near its Gaussian value at the lowest SNRs, where sampling noise breaks
    # monotonicity: keep only the points where it strictly increases
    kept_statistics = []
    kept_snrs = []
    for snr, statistic in zip(snrs, statistics):
        if not kept_statistics or statistic > kept_statistics[-1]:
            kept_statistics.append(statistic)
            kept_snrs.append(snr)
    return np.array(kept_statistics), np.array(kept_snrs)


def wada_snr_db(waveform: np.ndarray, table: tuple[np.ndarray, np.ndarray]) -> float:
    """Estimate a waveform's SNR with WADA, clipped to the table's range.

    Args:
        waveform: Audio samples. (num_samples,)
        table: `wada_table()`'s output.

    Returns:
        The SNR in dB.
    """
    statistics, snrs = table
    return float(np.interp(wada_statistic(waveform), statistics, snrs))


def to_dbfs(power: float) -> float:
    """Return a mean power in dB relative to full scale (a full-scale square wave is 0)."""
    return 10.0 * math.log10(max(power, AMPLITUDE_FLOOR**2))


def estimate_session(
    examples_of: dict[str, list[str]],
    raw_dir: str,
    prepared_dir: str,
    table: tuple[np.ndarray, np.ndarray],
    trim_seconds: float,
    min_noise_seconds: float,
    min_segment_seconds: float,
    manifest: dict[str, dict[int, list[dict]]],
) -> list[dict]:
    """Estimate SNR, level and clipping for every prepared segment of one session's recordings.

    Args:
        examples_of: The session's recording ids (raw file stems), each with its prepared
            segment file names.
        raw_dir: Directory of raw `{recording}.wav` / `.txt` pairs.
        prepared_dir: Directory of prepared segment `.wav` files.
        table: `wada_table()`'s output.
        trim_seconds: See `noise_frame_powers`.
        min_noise_seconds: See `noise_frame_powers` (`min_seconds`).
        min_segment_seconds: See `segment_times` (`min_seconds`).
        manifest: `load_long_span_manifest()`'s output (empty without a manifest).

    Returns:
        One row per example, in `COLUMNS`' keys; noise-floor columns are blank when the
        session has no usable `<no-speech>` span or its noise floor is digital silence.
    """
    import librosa
    import soundfile

    recording_powers = {}
    native_audio = {}
    for recording in examples_of:
        spans = parse_spans(os.path.join(raw_dir, f"{recording}.txt"))
        # recording: (num_samples,) at 16 kHz mono, as tools/prepare_zulu.py loads it
        recording_waveform, _ = librosa.load(
            os.path.join(raw_dir, f"{recording}.wav"), sr=TARGET_SAMPLING_RATE, mono=True
        )
        recording_powers[recording] = noise_frame_powers(
            recording_waveform, spans, trim_seconds, min_noise_seconds
        )
        # native: (num_samples, num_channels); the raw recordings are mono, so the first
        # channel is the whole signal
        native, native_rate = soundfile.read(
            os.path.join(raw_dir, f"{recording}.wav"), always_2d=True
        )
        native_audio[recording] = (native[:, 0], native_rate)
    noise_power, noise_seconds, noise_silent_fraction = noise_floor(
        np.concatenate(list(recording_powers.values()))
    )
    has_noise_floor = noise_power is not None and noise_power > 0.0

    rows = []
    for recording, examples in examples_of.items():
        recording_noise_power, _, _ = noise_floor(recording_powers[recording])
        recording_noise_dbfs = ""
        if recording_noise_power is not None and recording_noise_power > 0.0:
            recording_noise_dbfs = round(to_dbfs(recording_noise_power), 3)
        times = segment_times(
            recording, raw_dir, min_segment_seconds, manifest.get(recording)
        )
        native, native_rate = native_audio[recording]
        for example in examples:
            if example not in times:
                raise ValueError(
                    f"{example} is not in {recording}'s segmentation plan: check "
                    f"--long-span-manifest and --min-segment-seconds"
                )
            # segment: (num_samples,)
            segment, sampling_rate = soundfile.read(os.path.join(prepared_dir, example))
            if sampling_rate != TARGET_SAMPLING_RATE:
                raise ValueError(
                    f"{example}: {sampling_rate} Hz, expected {TARGET_SAMPLING_RATE}"
                )
            segment_power = float(np.mean(segment**2))
            active_power, active_share = active_level(segment)
            start, end = times[example]
            clipped_share, peak_dbfs = clipping(
                native[int(start * native_rate):int(end * native_rate)]
            )
            row = {
                "example": example,
                "segment_dbfs": round(to_dbfs(segment_power), 3),
                "active_level_dbfs": round(to_dbfs(active_power), 3),
                "active_fraction": round(active_share, 4),
                "clipping_share": round(clipped_share, 6),
                "peak_dbfs": round(peak_dbfs, 3),
                "recording_noise_dbfs": recording_noise_dbfs,
                "noise_dbfs": "",
                "noise_seconds": round(noise_seconds, 2),
                "noise_silent_fraction": round(noise_silent_fraction, 4),
                "floor_snr_db": "",
                "wada_snr_db": round(wada_snr_db(segment, table), 3),
            }
            if has_noise_floor:
                row["noise_dbfs"] = round(to_dbfs(noise_power), 3)
                row["floor_snr_db"] = round(floor_snr_db(segment_power, noise_power), 3)
            rows.append(row)
    return rows


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--raw-dir", default="data/zulu/raw")
    parser.add_argument("--prepared-dir", default="data/zulu/prepared_v2")
    parser.add_argument(
        "--trim-seconds",
        type=float,
        default=0.1,
        help="Seconds dropped at each end of a <no-speech> span",
    )
    parser.add_argument(
        "--min-noise-seconds",
        type=float,
        default=0.3,
        help="Trimmed <no-speech> spans shorter than this are not used",
    )
    parser.add_argument(
        "--metadata",
        default="data/zulu/metadata.csv",
        help="Corpus metadata with `recording` and `session` columns",
    )
    parser.add_argument(
        "--long-span-manifest",
        default=None,
        help="manifest.csv from tools/align_long_spans.py, as given to prepare_zulu.py",
    )
    parser.add_argument(
        "--min-segment-seconds",
        type=float,
        default=0.4,
        help="The --min-seconds prepare_zulu.py was run with",
    )
    parser.add_argument("--output", default="outputs/regression/snr.csv")
    return parser.parse_args()


def main() -> None:
    """Estimate every prepared segment's SNR and write one row per segment."""
    args = parse_args()
    with open(args.metadata, newline="", encoding="utf-8") as metadata_file:
        session_of = {row["recording"]: row["session"] for row in csv.DictReader(metadata_file)}

    # session -> recording -> example file names
    sessions: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    for path in sorted(glob.glob(os.path.join(args.prepared_dir, "*.wav"))):
        example = os.path.basename(path)
        recording, _, _ = parse_example(example)
        sessions[session_of[recording]][recording].append(example)
    print(
        f"{sum(len(recordings) for recordings in sessions.values())} recordings "
        f"in {len(sessions)} sessions",
        file=sys.stderr,
    )

    manifest = {}
    if args.long_span_manifest:
        manifest = load_long_span_manifest(args.long_span_manifest)
    table = wada_table()
    rows = []
    without_noise = 0
    for index, (session, examples_of) in enumerate(sorted(sessions.items())):
        session_rows = estimate_session(
            examples_of,
            args.raw_dir,
            args.prepared_dir,
            table,
            args.trim_seconds,
            args.min_noise_seconds,
            args.min_segment_seconds,
            manifest,
        )
        if session_rows and session_rows[0]["floor_snr_db"] == "":
            without_noise += 1
        rows.extend(session_rows)
        if (index + 1) % 25 == 0:
            print(f"{index + 1}/{len(sessions)} sessions", file=sys.stderr)
    if without_noise:
        print(
            f"Warning: {without_noise} session(s) have no usable <no-speech> span or a "
            f"digitally silent noise floor; their floor_snr_db is blank",
            file=sys.stderr,
        )

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {args.output}", file=sys.stderr)


if __name__ == "__main__":
    main()
