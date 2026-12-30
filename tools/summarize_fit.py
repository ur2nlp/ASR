"""Write a Markdown summary of a `tools/fit_regression.R` output directory.

Reads the fit's `summary.json`, `coefficients.csv`, `random_effects.csv` and `lrt.csv` and
writes `results.md` beside them: model statistics, fixed effects (estimate, SE, rate ratio,
95% Wald CI, p), the vertex of any quadratic term, likelihood-ratio tests, random-effect
standard deviations, and the DHARMa residual checks.

Usage:
    python -m tools.summarize_fit outputs/regression/fits/<spec>
"""

import argparse
import csv
import json
import math
import re
import sys
from pathlib import Path

# DHARMa's dispersion and zero-inflation tests are simulation-based (fit_regression.R: 250 sims)
SIMULATED_P_TESTS = ("dispersion_p", "zero_inflation_p")

QUADRATIC_TERM = re.compile(r"^I\((?P<base>.+)\^2\)$")


def read_csv(path: Path) -> list[dict]:
    """Read a CSV file into a list of row dicts."""
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


def to_float(value: str) -> float:
    """Convert an R CSV value to a float, with NA and blanks as NaN."""
    if value in ("", "NA", "NaN"):
        return math.nan
    return float(value)


def format_p(p: float, simulations: int | None = None) -> str:
    """Format a p value for a table.

    Args:
        p: The p value (NaN if missing).
        simulations: For a simulation-based p, the number of simulations; a p of 0 is then
            shown as below its floor, 1 / simulations.

    Returns:
        The formatted p value.
    """
    if math.isnan(p):
        return "n/a"
    if p == 0:
        if simulations is not None:
            return f"< {1 / simulations:.2g}"
        return "< 1e-300"
    if p < 0.001:
        return f"{p:.1e}"
    return f"{p:.3f}"


def reduced_fit_status(row: dict) -> str:
    """Describe an LRT's reduced fit from its lrt.csv row (blank for older outputs)."""
    if "reduced_converged" not in row:
        return ""
    if row["reduced_converged"] != "TRUE":
        return "did not converge"
    if row["reduced_pd_hessian"] != "TRUE":
        return "non-PD Hessian"
    return "ok"


def quadratic_vertices(coefficients: list[dict]) -> list[tuple[str, float]]:
    """Find the vertex of each quadratic term whose linear term is also in the model.

    Args:
        coefficients: Rows of coefficients.csv.

    Returns:
        (base term, vertex) pairs, the vertex being -b1 / (2 b2) in the base term's units.
    """
    estimate_of = {row["term"]: to_float(row["estimate"]) for row in coefficients}
    vertices = []
    for term, curvature in estimate_of.items():
        match = QUADRATIC_TERM.match(term)
        if match is None or match["base"] not in estimate_of or curvature == 0:
            continue
        vertices.append((match["base"], -estimate_of[match["base"]] / (2 * curvature)))
    return vertices


def render(
    summary: dict,
    coefficients: list[dict],
    random_effects: list[dict],
    lrt: list[dict],
    simulations: int,
) -> str:
    """Render a fit's outputs as Markdown.

    Args:
        summary: Parsed summary.json.
        coefficients: Rows of coefficients.csv.
        random_effects: Rows of random_effects.csv.
        lrt: Rows of lrt.csv.
        simulations: Number of DHARMa simulations, for the floor of simulated p values.

    Returns:
        The Markdown document.
    """
    lines = [f"# {summary['name']}", "", "```", summary["formula"], "```", ""]

    lines += ["| statistic | value |", "|---|---|"]
    lines.append(f"| family | {summary['family']} |")
    lines.append(f"| length | {summary.get('length', '')} |")
    lines.append(f"| rows | {summary['rows']:,} |")
    lines.append(f"| log-likelihood | {summary['log_likelihood']:,.2f} |")
    lines.append(f"| AIC | {summary['aic']:,.2f} |")
    lines.append(f"| BIC | {summary['bic']:,.2f} |")
    lines.append(f"| θ | {summary['theta']:.3f} |")
    lines.append(f"| converged | {summary['converged']} |")
    lines.append(f"| positive-definite Hessian | {summary['positive_definite_hessian']} |")
    lines.append(f"| fit seconds | {summary['fit_seconds']:.0f} |")
    lines.append(f"| glmmTMB | {summary['glmmtmb_version']} |")
    lines.append("")

    lines += ["## Fixed effects", ""]
    lines.append("| term | β | SE | z | p | rate ratio | 95% CI |")
    lines.append("|---|---:|---:|---:|---:|---:|---|")
    for row in coefficients:
        lines.append(
            f"| `{row['term']}` | {to_float(row['estimate']):.4f} "
            f"| {to_float(row['std_error']):.4f} | {to_float(row['z']):.2f} "
            f"| {format_p(to_float(row['p']))} | {to_float(row['rate_ratio']):.3f} "
            f"| {to_float(row['rate_ratio_lower']):.3f} – "
            f"{to_float(row['rate_ratio_upper']):.3f} |"
        )
    lines.append("")

    vertices = quadratic_vertices(coefficients)
    if vertices:
        lines += ["| quadratic in | vertex |", "|---|---:|"]
        for base, vertex in vertices:
            lines.append(f"| `{base}` | {vertex:.3g} |")
        lines.append("")

    lines += ["## Likelihood-ratio tests", ""]
    if lrt:
        lines += [
            "| term dropped | df | χ² | p | reduced fit |",
            "|---|---:|---:|---:|---|",
        ]
        for row in lrt:
            chisq = to_float(row["chisq"])
            chisq_text = "n/a" if math.isnan(chisq) else f"{chisq:.2f}"
            lines.append(
                f"| `{row['term']}` | {row['df']} | {chisq_text} "
                f"| {format_p(to_float(row['p']))} | {reduced_fit_status(row)} |"
            )
    else:
        lines.append("None.")
    lines.append("")

    lines += ["## Random effects", ""]
    lines += ["| group | term | sd | exp(±sd) |", "|---|---|---:|---|"]
    for row in random_effects:
        sd = to_float(row["sd"])
        lines.append(
            f"| `{row['group']}` | `{row['term']}` | {sd:.3g} "
            f"| {math.exp(-sd):.3f} – {math.exp(sd):.3f} |"
        )
    lines.append("")

    dharma = summary.get("dharma")
    if dharma:

        def dharma_p(key: str) -> str:
            simulated = simulations if key in SIMULATED_P_TESTS else None
            return format_p(dharma[key], simulated)

        lines += [f"## Residual checks (DHARMa, {simulations} simulations)", ""]
        lines += ["| check | value | p |", "|---|---:|---:|"]
        lines.append(f"| uniformity (KS) | | {dharma_p('uniformity_ks_p')} |")
        lines.append(
            f"| dispersion ratio | {dharma['dispersion_ratio']:.3f} | {dharma_p('dispersion_p')} |"
        )
        lines.append(
            f"| zero inflation (observed / expected zeros) | {dharma['zero_inflation_ratio']:.3f} "
            f"| {dharma_p('zero_inflation_p')} |"
        )
        lines.append(
            f"| outlier frequency (observed / expected) | {dharma['outlier_frequency']:.4f} / "
            f"{dharma['outlier_frequency_expected']:.4f} | {dharma_p('outliers_p')} |"
        )
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    """Parse arguments and write results.md into the fit directory."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("fit_dir", type=Path, help="A fit_regression.R output directory.")
    parser.add_argument(
        "--simulations",
        type=int,
        default=250,
        help="DHARMa simulations the fit used (fit_regression.R's default).",
    )
    args = parser.parse_args()

    summary = json.loads((args.fit_dir / "summary.json").read_text())
    document = render(
        summary,
        read_csv(args.fit_dir / "coefficients.csv"),
        read_csv(args.fit_dir / "random_effects.csv"),
        read_csv(args.fit_dir / "lrt.csv"),
        args.simulations,
    )
    output = args.fit_dir / "results.md"
    output.write_text(document)
    print(f"Wrote {output}", file=sys.stderr)


if __name__ == "__main__":
    main()
