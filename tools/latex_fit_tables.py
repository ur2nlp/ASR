"""Write LaTeX booktabs tables of a `tools/fit_regression.R` output directory.

The LaTeX counterpart of `tools/summarize_fit.py`, with the same contents: model statistics,
fixed effects (estimate, SE, z, p, rate ratio, 95% Wald CI), the vertex of any quadratic term,
likelihood-ratio tests, random-effect standard deviations, and the DHARMa residual checks. Each
is a `table` environment with a caption and a label (`tab:<spec name>-<table>`) below the
tabular, written to
`results.tex` beside the fit's outputs, for `\\input{}` into a document that loads `booktabs`.

Terms, groups and factor levels are shown by their labels in a YAML file (default
`configs/regression/labels.yaml`; see its header for the format); anything without a label is
shown as its escaped R name in `\\texttt`. `--labels none` shows every name raw.

Terms with p below `--bold-below` (default 0.05; 0 turns it off) have their estimate and p set
in bold, in the fixed-effects table (β, p and rate ratio) and the likelihood-ratio table (χ²
and p).

Usage:
    python -m tools.latex_fit_tables outputs/regression/fits/<spec> \\
        [--labels configs/regression/labels.yaml]
"""

import argparse
import json
import math
import re
import sys
from pathlib import Path

import yaml

from tools.summarize_fit import (
    SIMULATED_P_TESTS,
    format_p,
    quadratic_vertices,
    read_csv,
    reduced_fit_status,
    to_float,
)

LATEX_SPECIAL_CHARACTERS = {
    "\\": r"\textbackslash{}",
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
    "~": r"\textasciitilde{}",
    "^": r"\^{}",
}

DEFAULT_LABELS = Path("configs/regression/labels.yaml")

DEFAULT_BOLD_BELOW = 0.05

SCIENTIFIC = re.compile(r"(?P<mantissa>-?\d+(?:\.\d+)?)e(?P<exponent>[+-]?\d+)")


def escape(text: str) -> str:
    """Escape LaTeX's special characters in plain text."""
    return "".join(LATEX_SPECIAL_CHARACTERS.get(character, character) for character in text)


def code(text: str) -> str:
    r"""Set a term or group name in \texttt, escaped."""
    return rf"\texttt{{{escape(text)}}}"


class Labeller:
    """Map R term, group and factor-level names to LaTeX labels.

    Args:
        labels: Parsed labels YAML with optional `terms`, `factors` and `levels` mappings (see
            configs/regression/labels.yaml). Empty means every name is shown raw.
    """

    def __init__(self, labels: dict | None = None) -> None:
        labels = labels or {}
        self.terms = labels.get("terms") or {}
        self.factors = labels.get("factors") or {}
        self.levels = labels.get("levels") or {}

    def __call__(self, name: str) -> str:
        """Return the LaTeX label for a name, or the raw name in \\texttt if it has none.

        Exact term labels come first; then a factor's own name (an LRT of the whole factor);
        then a factor's level term, `<factor><level>`, as "<factor label>: <level label>".
        The longest matching factor name wins, so `fold` cannot claim a `foldx` factor's terms.
        """
        if name in self.terms:
            return self.terms[name]
        if name in self.factors:
            return self.factors[name]
        for factor in sorted(self.factors, key=len, reverse=True):
            if name.startswith(factor) and len(name) > len(factor):
                level = name[len(factor):]
                level_label = (self.levels.get(factor) or {}).get(level, escape(level))
                return f"{self.factors[factor]}: {level_label}"
        return code(name)


def load_labels(path: Path | None) -> Labeller:
    """Load a labels YAML file; None gives a labeller that shows every name raw."""
    if path is None:
        return Labeller()
    return Labeller(yaml.safe_load(path.read_text()))


def bold(cell: str) -> str:
    """Set a table cell in bold, math included (\\boldmath is scoped to the cell)."""
    if cell == "---":
        return cell
    return rf"\boldmath{cell}" if cell.startswith("$") else rf"\textbf{{{cell}}}"


def number(text: str) -> str:
    """Convert a formatted number to LaTeX math: minus signs, x 10^n, and < bounds.

    Args:
        text: A number as formatted for the Markdown summary, e.g. "-0.0095", "3.2e-06",
            "< 1e-300", "< 0.004" or "n/a".

    Returns:
        The LaTeX rendering; "n/a" becomes an em dash.
    """
    if text == "n/a":
        return "---"
    prefix = ""
    if text.startswith("< "):
        prefix = "<"
        text = text[2:]
    match = SCIENTIFIC.fullmatch(text)
    if match is not None:
        exponent = int(match["exponent"])
        mantissa = float(match["mantissa"])
        if mantissa == 1.0:
            body = rf"10^{{{exponent}}}"
        else:
            body = rf"{match['mantissa']} \times 10^{{{exponent}}}"
    else:
        body = text
    return f"${prefix}{body}$"


def table(
    label: str,
    caption: str,
    column_spec: str,
    header: list[str],
    rows: list[list[str]],
) -> str:
    """Render one booktabs table environment.

    Args:
        label: The \\label key.
        caption: The caption, already LaTeX.
        column_spec: The tabular column specification, e.g. "lrr".
        header: Header cells, already LaTeX.
        rows: Body rows of cells, already LaTeX.

    Returns:
        The table environment.
    """
    lines = [
        r"\begin{table}[ht]",
        r"\centering",
        rf"\begin{{tabular}}{{{column_spec}}}",
        r"\toprule",
        " & ".join(header) + r" \\",
        r"\midrule",
    ]
    for row in rows:
        lines.append(" & ".join(row) + r" \\")
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        r"\end{table}",
        "",
    ]
    return "\n".join(lines)


def render(
    summary: dict,
    coefficients: list[dict],
    random_effects: list[dict],
    lrt: list[dict],
    simulations: int,
    label: Labeller | None = None,
    bold_below: float = DEFAULT_BOLD_BELOW,
) -> str:
    """Render a fit's outputs as LaTeX booktabs tables.

    Args:
        summary: Parsed summary.json.
        coefficients: Rows of coefficients.csv.
        random_effects: Rows of random_effects.csv.
        lrt: Rows of lrt.csv.
        simulations: Number of DHARMa simulations, for the floor of simulated p values.
        label: Maps term and group names to LaTeX labels (default: every name raw).
        bold_below: Set a term's estimate, p and rate ratio in bold when p is below this
            (0: never).

    Returns:
        The LaTeX source: a comment with the formula, then one table environment per table.
    """
    label = label or Labeller()

    def emphasize(cells: list[str], p: float) -> list[str]:
        # NaN compares False, so a missing p is never bold
        if p < bold_below:
            return [bold(cell) for cell in cells]
        return cells

    name = summary["name"]
    label_prefix = f"tab:{re.sub(r'[^A-Za-z0-9]+', '-', name)}"
    caption_name = code(name)
    parts = [
        f"% Tables for fit {name}; requires \\usepackage{{booktabs}}.",
        f"% Formula: {summary['formula']}",
        "",
    ]

    statistics_rows = [
        ["Family", code(summary["family"])],
        ["Length", escape(str(summary.get("length", "")))],
        ["Rows", f"{summary['rows']:,}".replace(",", "{,}")],
        ["Log-likelihood", number(f"{summary['log_likelihood']:.2f}")],
        ["AIC", number(f"{summary['aic']:.2f}")],
        ["BIC", number(f"{summary['bic']:.2f}")],
        [r"$\theta$", number(f"{summary['theta']:.3f}")],
        ["Converged", str(summary["converged"])],
        ["Positive-definite Hessian", str(summary["positive_definite_hessian"])],
        ["glmmTMB", escape(summary["glmmtmb_version"])],
    ]
    parts.append(
        table(
            f"{label_prefix}-model",
            f"Model statistics, {caption_name}.",
            "lr",
            ["Statistic", "Value"],
            statistics_rows,
        )
    )

    fixed_rows = []
    for row in coefficients:
        lower = to_float(row["rate_ratio_lower"])
        upper = to_float(row["rate_ratio_upper"])
        p = to_float(row["p"])
        estimate, p_cell, rate_ratio = emphasize(
            [
                number(f"{to_float(row['estimate']):.4f}"),
                number(format_p(p)),
                number(f"{to_float(row['rate_ratio']):.3f}"),
            ],
            p,
        )
        fixed_rows.append(
            [
                label(row["term"]),
                estimate,
                number(f"{to_float(row['std_error']):.4f}"),
                number(f"{to_float(row['z']):.2f}"),
                p_cell,
                rate_ratio,
                f"${lower:.3f}$--${upper:.3f}$",
            ]
        )
    parts.append(
        table(
            f"{label_prefix}-fixed",
            f"Fixed effects, {caption_name}: rate ratios $e^\\beta$ with 95\\% Wald intervals.",
            "lrrrrrc",
            ["Term", r"$\beta$", "SE", "$z$", "$p$", "Rate ratio", r"95\% CI"],
            fixed_rows,
        )
    )

    vertices = quadratic_vertices(coefficients)
    if vertices:
        parts.append(
            table(
                f"{label_prefix}-vertices",
                f"Vertices of quadratic terms, {caption_name}.",
                "lr",
                ["Quadratic in", "Vertex"],
                [[label(base), number(f"{vertex:.3g}")] for base, vertex in vertices],
            )
        )

    if lrt:
        lrt_rows = []
        for row in lrt:
            chisq = to_float(row["chisq"])
            p = to_float(row["p"])
            chisq_cell, p_cell = emphasize(
                [number("n/a" if math.isnan(chisq) else f"{chisq:.2f}"), number(format_p(p))], p
            )
            lrt_rows.append(
                [
                    label(row["term"]),
                    number(row["df"]),
                    chisq_cell,
                    p_cell,
                    escape(reduced_fit_status(row)),
                ]
            )
        parts.append(
            table(
                f"{label_prefix}-lrt",
                f"Likelihood-ratio tests, {caption_name}: "
                "each term dropped and the model refitted.",
                "lrrrl",
                ["Term dropped", "df", r"$\chi^2$", "$p$", "Reduced fit"],
                lrt_rows,
            )
        )

    random_rows = []
    for row in random_effects:
        sd = to_float(row["sd"])
        random_rows.append(
            [
                label(row["group"]),
                label(row["term"]),
                number(f"{sd:.3g}"),
                f"${math.exp(-sd):.3f}$--${math.exp(sd):.3f}$",
            ]
        )
    parts.append(
        table(
            f"{label_prefix}-random",
            f"Random-effect standard deviations (log scale), {caption_name}.",
            "llrc",
            ["Group", "Term", "SD", r"$e^{\pm \mathrm{SD}}$"],
            random_rows,
        )
    )

    dharma = summary.get("dharma")
    if dharma:

        def dharma_p(key: str) -> str:
            simulated = simulations if key in SIMULATED_P_TESTS else None
            return number(format_p(dharma[key], simulated))

        dharma_rows = [
            ["Uniformity (KS)", "", dharma_p("uniformity_ks_p")],
            ["Dispersion ratio", number(f"{dharma['dispersion_ratio']:.3f}"),
             dharma_p("dispersion_p")],
            ["Zero inflation (observed / expected zeros)",
             number(f"{dharma['zero_inflation_ratio']:.3f}"), dharma_p("zero_inflation_p")],
            ["Outlier frequency (observed / expected)",
             f"${dharma['outlier_frequency']:.4f}$ / ${dharma['outlier_frequency_expected']:.4f}$",
             dharma_p("outliers_p")],
        ]
        parts.append(
            table(
                f"{label_prefix}-dharma",
                f"Simulated-residual checks (DHARMa, {simulations} simulations), {caption_name}.",
                "lrr",
                ["Check", "Value", "$p$"],
                dharma_rows,
            )
        )
    return "\n".join(parts)


def main() -> None:
    """Parse arguments and write results.tex into the fit directory."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("fit_dir", type=Path, help="A fit_regression.R output directory.")
    parser.add_argument(
        "--simulations",
        type=int,
        default=250,
        help="DHARMa simulations the fit used (fit_regression.R's default).",
    )
    parser.add_argument(
        "--labels",
        default=str(DEFAULT_LABELS),
        help="Labels YAML for terms and groups, or 'none' to show the R names.",
    )
    parser.add_argument(
        "--bold-below",
        type=float,
        default=DEFAULT_BOLD_BELOW,
        help="Bold the estimate, p and rate ratio of terms with p below this; 0 turns it off.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Where to write the tables (default: results.tex in the fit directory).",
    )
    args = parser.parse_args()

    summary = json.loads((args.fit_dir / "summary.json").read_text())
    document = render(
        summary,
        read_csv(args.fit_dir / "coefficients.csv"),
        read_csv(args.fit_dir / "random_effects.csv"),
        read_csv(args.fit_dir / "lrt.csv"),
        args.simulations,
        load_labels(None if args.labels == "none" else Path(args.labels)),
        args.bold_below,
    )
    output = args.output or args.fit_dir / "results.tex"
    output.write_text(document)
    print(f"Wrote {output}", file=sys.stderr)


if __name__ == "__main__":
    main()
