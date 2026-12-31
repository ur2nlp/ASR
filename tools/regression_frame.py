"""Build the analysis frame for the per-utterance WER regression from the utterance table.

Reads `tools/regression_table.py`'s output and writes the frame `tools/fit_regression.R` fits:
the outcome (`errors`) and offset (`ref_words`), the grouping and factor columns, and these
derived predictors:

- **Dyad exposure, within/between** (Mundlak decomposition): `exposure_between` is the dyad's
  mean `dyad_train_hours` over its utterances, centered at the utterance-weighted grand mean;
  `exposure_within` is the fold's deviation from that dyad mean. Within a dyad, exposure
  varies only through which of its sessions were randomly held out, so the within coefficient
  is the exposure effect; the between coefficient also carries whatever makes some dyads
  heavily recorded.
- **Log length** (`log_length`): log(ref_words / median ref_words), for a free length
  coefficient (`length: predictor` in a fit_regression.R spec); centered so the intercept is a
  median-length utterance's expected errors. The median is in the JSON sidecar. The
  character-level counterpart, for the `char_edits` outcome (character substitutions,
  deletions and insertions, spaces included, as jiwer counts them), is `log_char_length`:
  log(ref_chars / median ref_chars).
- **Standardized utterance covariates**: `z_<column>` = (value - mean) / sd over the frame, for
  `STANDARDIZED_COLUMNS`. The means and sds go to a JSON sidecar for back-transforming.
- **Bandwidth class** (optional, `--bandwidth`): the session's median 60 dB rolloff
  (`tools/recording_bandwidth.py`) binned at `BANDWIDTH_CLASS_EDGES_HZ`; per session because
  the per-recording measure depends on content.
- **SNR and level** (optional, `--snr`): from `tools/snr_estimates.py`, `floor_snr_db` (blank
  where the session has no noise floor), `clipping_share`, and `level_within_db`: the
  segment's active-speech level minus its session's mean active level (mean of the dB values,
  over the frame's rows), so 0 is the session's average loudness, negative quieter, positive
  louder. Centering within session keeps device gain, which differs between sessions, out of
  the coefficient. Fit a curve as `level_within_db + I(level_within_db^2)`. Also
  `log_char_rate`: log(characters per active second / median), an articulation rate
  (pauses excluded); its median is in the JSON sidecar.
- **Caps**: the model's continuous covariates in `CAPPED_COLUMNS` are capped (winsorized) at
  their 1st and 99th percentiles over the frame (`CAP_QUANTILES`); the uncapped values are
  kept as `<column>_raw` and the caps go to the JSON sidecar. The tails are measurement
  failures more than signal: near-silent or mis-cut segments (level down to -35 dB, which a
  quadratic would let drive the curve), 1-2 word utterances with unstable LM scores (bits per
  char up to 13 sd), and bad timestamps (rates up to 275 characters per active second). A
  capped z-score no longer has mean exactly 0.

`is_runaway_repetition` (0/1) flags utterances with more than `RUNAWAY_ERROR_RATIO` times as
many errors as reference words: almost all insertions, from Whisper repeating itself (worst:
220 errors on 18 words). A generation failure rather than recognition error, kept in the
confirmatory fit and excluded in a sensitivity fit (`exclude: {is_runaway_repetition: [1]}`).

Rows with no reference words are dropped (the offset would be log 0).

`--simulate` replaces `errors` with draws from a negative binomial with known parameters
(`SIMULATION_TRUTH`, written to a JSON sidecar), to check that the fitting pipeline recovers
them without fitting the real outcome.

Usage:
    python -m tools.regression_frame --table outputs/regression/utterances.csv \\
        --bandwidth outputs/regression/recording_bandwidth.csv \\
        --snr outputs/regression/snr_session.csv --output outputs/regression/frame.csv
"""

import argparse
import csv
import json
import math
import os
import statistics
import sys
from collections import defaultdict

import numpy as np

from tools.regression_table import read_csv_rows

KEPT_COLUMNS = [
    "example",
    "fold",
    "session",
    "dyad",
    "recording",
    "transcriber",
    "batch",
    "sample_rate",
    "errors",
    "substitutions",
    "deletions",
    "insertions",
    "ref_words",
    "ref_chars",
    "char_edits",
    "dyad_train_hours",
    "is_long_span_piece",
]

RUNAWAY_ERROR_RATIO = 2.0

CAP_QUANTILES = (0.01, 0.99)
CAPPED_COLUMNS = ["z_piece_bits_per_char", "level_within_db", "log_char_rate"]

STANDARDIZED_COLUMNS = [
    "duration_s",
    "speech_rate_wps",
    "oov_rate",
    "piece_bits_per_char",
    "char_bits_per_char",
]

BANDWIDTH_CLASS_EDGES_HZ = [(8500.0, "bw7k"), (13000.0, "bw10k"), (math.inf, "bw16k")]

SIMULATION_TRUTH = {
    "intercept": math.log(0.5),
    "exposure_within": -0.1,
    "z_speech_rate_wps": 0.15,
    "dyad_sd": 0.3,
    "session_sd": 0.2,
    "theta": 3.0,
}


def add_exposure_split(rows: list[dict]) -> None:
    """Add `exposure_between` and `exposure_within` to every row, in place.

    Args:
        rows: Frame rows with `dyad` and numeric `dyad_train_hours`.
    """
    hours_of_dyad: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        hours_of_dyad[row["dyad"]].append(row["dyad_train_hours"])
    dyad_mean = {dyad: statistics.fmean(hours) for dyad, hours in hours_of_dyad.items()}
    grand_mean = statistics.fmean(row["dyad_train_hours"] for row in rows)
    for row in rows:
        row["exposure_between"] = dyad_mean[row["dyad"]] - grand_mean
        row["exposure_within"] = row["dyad_train_hours"] - dyad_mean[row["dyad"]]


def add_level_within_session(rows: list[dict]) -> None:
    """Add `level_within_db`, active level minus the session's mean active level, in place.

    Args:
        rows: Frame rows with `session` and numeric `active_level_dbfs`.
    """
    levels_of_session: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        levels_of_session[row["session"]].append(row["active_level_dbfs"])
    session_mean = {
        session: statistics.fmean(levels) for session, levels in levels_of_session.items()
    }
    for row in rows:
        row["level_within_db"] = row["active_level_dbfs"] - session_mean[row["session"]]


def cap_column(
    rows: list[dict],
    source: str,
    target: str,
    quantiles: tuple[float, float],
) -> list[float]:
    """Write `source` capped at its quantiles over the frame to `target`, in place.

    Args:
        rows: Frame rows with numeric `source`.
        source: Column to cap.
        target: Column to write.
        quantiles: Lower and upper quantiles (e.g. 0.01, 0.99).

    Returns:
        The lower and upper caps.
    """
    values = np.array([row[source] for row in rows])
    lower, upper = (float(value) for value in np.quantile(values, quantiles))
    for row in rows:
        row[target] = min(max(row[source], lower), upper)
    return [lower, upper]


def add_log_char_rate(rows: list[dict]) -> float:
    """Add `log_char_rate`, log(characters per active second / median), in place.

    Active seconds are the segment's duration times its active frame share
    (`tools/snr_estimates.py`), so pauses at the recording's quiet floor do not slow the rate.
    Characters are the reference's, spaces included.

    Args:
        rows: Frame rows with `ref_chars`, `duration_s` and `active_fraction`.

    Returns:
        The median rate, in characters per active second.

    Raises:
        ValueError: If a segment has no active speech (the rate is undefined).
    """
    rates = []
    for row in rows:
        active_seconds = row["duration_s"] * row["active_fraction"]
        if active_seconds <= 0.0:
            raise ValueError(f"{row['example']} has no active speech; its rate is undefined")
        rates.append(row["ref_chars"] / active_seconds)
    median_rate = statistics.median(rates)
    for row, rate in zip(rows, rates):
        row["log_char_rate"] = math.log(rate / median_rate)
    return median_rate


def standardize(rows: list[dict], columns: list[str]) -> dict[str, dict[str, float]]:
    """Add a `z_<column>` z-score for each column, in place.

    Args:
        rows: Frame rows with numeric values in `columns`.
        columns: Columns to standardize.

    Returns:
        Each column's mean and sd, for back-transforming coefficients.
    """
    scales = {}
    for column in columns:
        values = [row[column] for row in rows]
        mean = statistics.fmean(values)
        sd = statistics.stdev(values)
        if sd == 0.0:
            raise ValueError(f"{column} is constant over the frame; it cannot be standardized")
        scales[column] = {"mean": mean, "sd": sd}
        for row in rows:
            row[f"z_{column}"] = (row[column] - mean) / sd
    return scales


def bandwidth_class(rolloff_hz: float) -> str:
    """Bin a 60 dB rolloff frequency into a bandwidth class."""
    for edge, label in BANDWIDTH_CLASS_EDGES_HZ:
        if rolloff_hz <= edge:
            return label
    raise ValueError(f"Unbinnable rolloff {rolloff_hz}")


def session_bandwidth_classes(
    bandwidth_rows: list[dict],
    session_of: dict[str, str],
) -> dict[str, str]:
    """Return each session's bandwidth class from its recordings' median 60 dB rolloff.

    Args:
        bandwidth_rows: `tools/recording_bandwidth.py` rows.
        session_of: Recording id to session.

    Returns:
        Session to bandwidth class, for every session with a measured recording.
    """
    rolloffs: dict[str, list[float]] = defaultdict(list)
    for row in bandwidth_rows:
        session = session_of.get(row["recording"])
        if session is not None:
            rolloffs[session].append(float(row["rolloff_60db_hz"]))
    classes = {}
    for session, values in rolloffs.items():
        classes[session] = bandwidth_class(statistics.median(values))
    return classes


def simulate_errors(rows: list[dict], seed: int) -> None:
    """Replace `errors` with negative binomial draws from `SIMULATION_TRUTH`, in place.

    log mu = log(ref_words) + intercept + effects + dyad and session random intercepts; the
    count is Poisson(mu * gamma) with gamma ~ Gamma(theta, 1 / theta), i.e. NB2 with variance
    mu + mu^2 / theta.

    Args:
        rows: Frame rows with the predictors `SIMULATION_TRUTH` names, after standardizing.
        seed: Random seed.
    """
    generator = np.random.default_rng(seed)
    truth = SIMULATION_TRUTH
    dyad_effect = {
        dyad: generator.normal(0.0, truth["dyad_sd"])
        for dyad in sorted({row["dyad"] for row in rows})
    }
    session_effect = {
        session: generator.normal(0.0, truth["session_sd"])
        for session in sorted({row["session"] for row in rows})
    }
    for row in rows:
        linear = (
            truth["intercept"]
            + truth["exposure_within"] * row["exposure_within"]
            + truth["z_speech_rate_wps"] * row["z_speech_rate_wps"]
            + dyad_effect[row["dyad"]]
            + session_effect[row["session"]]
        )
        mean = row["ref_words"] * math.exp(linear)
        multiplier = generator.gamma(truth["theta"], 1.0 / truth["theta"])
        row["errors"] = int(generator.poisson(mean * multiplier))


def build_frame(
    table_rows: list[dict],
    bandwidth_rows: list[dict] | None = None,
    snr_rows: list[dict] | None = None,
) -> tuple[list[dict], dict[str, dict[str, float]]]:
    """Build the analysis frame from utterance-table rows.

    Args:
        table_rows: `tools/regression_table.py` rows (strings, as read from CSV).
        bandwidth_rows: Optional `tools/recording_bandwidth.py` rows.
        snr_rows: Optional `tools/snr_estimates.py` rows.

    Returns:
        The frame rows and the standardization scales.
    """
    rows = []
    for table_row in table_rows:
        if int(table_row["ref_words"]) == 0:
            continue
        row = {column: table_row[column] for column in KEPT_COLUMNS}
        for column in (
            "errors",
            "substitutions",
            "deletions",
            "insertions",
            "ref_words",
            "ref_chars",
            "char_edits",
        ):
            row[column] = int(row[column])
        row["dyad_train_hours"] = float(row["dyad_train_hours"])
        for column in STANDARDIZED_COLUMNS:
            row[column] = float(table_row[column])
        rows.append(row)

    for row in rows:
        row["is_runaway_repetition"] = int(row["errors"] > RUNAWAY_ERROR_RATIO * row["ref_words"])
    add_exposure_split(rows)
    median_words = statistics.median(row["ref_words"] for row in rows)
    for row in rows:
        row["log_length"] = math.log(row["ref_words"] / median_words)
    median_chars = statistics.median(row["ref_chars"] for row in rows)
    for row in rows:
        row["log_char_length"] = math.log(row["ref_chars"] / median_chars)
    scales = standardize(rows, STANDARDIZED_COLUMNS)

    if bandwidth_rows is not None:
        session_of = {row["recording"]: row["session"] for row in rows}
        classes = session_bandwidth_classes(bandwidth_rows, session_of)
        for row in rows:
            row["bandwidth_class"] = classes.get(row["session"], "")
    if snr_rows is not None:
        snr_of = {row["example"]: row for row in snr_rows}
        missing = [row["example"] for row in rows if row["example"] not in snr_of]
        if missing:
            raise ValueError(f"No SNR row for {missing[0]} ({len(missing)} missing)")
        for row in rows:
            snr_row = snr_of[row["example"]]
            row["floor_snr_db"] = snr_row["floor_snr_db"]
            row["clipping_share"] = float(snr_row["clipping_share"])
            row["active_level_dbfs"] = float(snr_row["active_level_dbfs"])
            row["active_fraction"] = float(snr_row["active_fraction"])
        add_level_within_session(rows)
        scales["char_rate"] = {"median": add_log_char_rate(rows)}
    scales["ref_words"] = {"median": median_words}
    scales["ref_chars"] = {"median": median_chars}

    scales["caps"] = {}
    for column in CAPPED_COLUMNS:
        if column not in rows[0]:
            continue
        for row in rows:
            row[f"{column}_raw"] = row[column]
        scales["caps"][column] = cap_column(rows, f"{column}_raw", column, CAP_QUANTILES)
    return rows, scales


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--table", default="outputs/regression/utterances.csv")
    parser.add_argument("--bandwidth", default=None, help="recording_bandwidth.py CSV")
    parser.add_argument("--snr", default=None, help="snr_estimates.py CSV")
    parser.add_argument("--output", default="outputs/regression/frame.csv")
    parser.add_argument(
        "--simulate",
        action="store_true",
        help="Replace errors with draws from a known model (pipeline check)",
    )
    parser.add_argument("--seed", type=int, default=1)
    return parser.parse_args()


def main() -> None:
    """Write the analysis frame and its sidecar JSON."""
    args = parse_args()
    bandwidth_rows = read_csv_rows(args.bandwidth) if args.bandwidth else None
    snr_rows = read_csv_rows(args.snr) if args.snr else None
    rows, scales = build_frame(read_csv_rows(args.table), bandwidth_rows, snr_rows)

    # JSON has no infinity: the last class's open upper edge is written as null
    edges = [
        [edge if math.isfinite(edge) else None, label] for edge, label in BANDWIDTH_CLASS_EDGES_HZ
    ]
    sidecar = {"scales": scales, "bandwidth_class_edges_hz": edges}
    if args.simulate:
        simulate_errors(rows, args.seed)
        sidecar["simulation_truth"] = SIMULATION_TRUTH
        sidecar["simulation_seed"] = args.seed
        print("Warning: errors are SIMULATED (--simulate)", file=sys.stderr)

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    sidecar_path = os.path.splitext(args.output)[0] + ".json"
    with open(sidecar_path, "w", encoding="utf-8") as sidecar_file:
        json.dump(sidecar, sidecar_file, indent=2)
    print(f"Wrote {len(rows)} rows to {args.output} (+ {sidecar_path})", file=sys.stderr)


if __name__ == "__main__":
    main()
