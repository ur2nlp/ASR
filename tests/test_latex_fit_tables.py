"""Tests for tools/latex_fit_tables.py."""

import math
from pathlib import Path

from tools.latex_fit_tables import (
    DEFAULT_LABELS,
    Labeller,
    code,
    escape,
    load_labels,
    number,
    render,
)

REPOSITORY = Path(__file__).resolve().parents[1]


class TestNumber:
    def test_plain_and_negative(self):
        assert number("0.970") == "$0.970$"
        assert number("-0.0095") == "$-0.0095$"

    def test_scientific(self):
        assert number("3.2e-06") == r"$3.2 \times 10^{-6}$"

    def test_bounds(self):
        assert number("< 1e-300") == "$<10^{-300}$"
        assert number("< 0.004") == "$<0.004$"

    def test_missing(self):
        assert number("n/a") == "---"


def test_escape_term_names():
    assert escape("level_within_db") == r"level\_within\_db"
    assert code("I(level_within_db^2)") == r"\texttt{I(level\_within\_db\^{}2)}"
    assert escape("95%") == r"95\%"


def test_render_tables():
    summary = {
        "name": "confirmatory",
        "formula": "errors ~ x + I(x^2) + (1 | g)",
        "family": "nbinom2",
        "length": "predictor",
        "rows": 42805,
        "log_likelihood": -106206.45,
        "aic": 212456.9,
        "bic": 212647.5,
        "theta": 30.42,
        "converged": True,
        "positive_definite_hessian": True,
        "fit_seconds": 134.0,
        "glmmtmb_version": "1.1.14",
    }
    coefficients = [
        {
            "term": term,
            "estimate": str(estimate),
            "std_error": "0.001",
            "z": "2.0",
            "p": "0",
            "rate_ratio": str(math.exp(estimate)),
            "rate_ratio_lower": "1.0",
            "rate_ratio_upper": "1.1",
        }
        for term, estimate in (("x", 0.002), ("I(x^2)", 0.0005))
    ]
    lrt = [
        {"term": "x + I(x^2)", "df": "2", "chisq": "NA", "p": "NA",
         "reduced_converged": "TRUE", "reduced_pd_hessian": "FALSE"},
    ]
    random_effects = [{"group": "session:fold:dyad", "term": "(Intercept)", "sd": "0.12"}]
    document = render(summary, coefficients, random_effects, lrt, simulations=250)

    # one booktabs table per section; no DHARMa section without DHARMa results
    assert document.count(r"\begin{table}") == 5
    assert document.count(r"\toprule") == document.count(r"\bottomrule") == 5
    assert r"\label{tab:confirmatory-fixed}" in document
    assert r"Rows & 42{,}805 \\" in document
    assert r"\texttt{I(x\^{}2)} & $0.0005$" in document
    assert r"$<10^{-300}$" in document
    assert r"\texttt{x + I(x\^{}2)} & $2$ & --- & --- & non-PD Hessian \\" in document
    assert r"\texttt{session:fold:dyad}" in document
    # the vertex: -0.002 / (2 * 0.0005)
    assert r"\texttt{x} & $-2$ \\" in document


class TestLabeller:
    labeller = Labeller(
        {
            "terms": {"(Intercept)": "Intercept", "x + I(x^2)": "Level (linear + quadratic)"},
            "factors": {"fold": "Fold", "transcriber": "Transcriber", "sample_rate": "Rate"},
            "levels": {"sample_rate": {"44100": "44.1 kHz"}},
        }
    )

    def test_exact_term(self):
        assert self.labeller("(Intercept)") == "Intercept"
        assert self.labeller("x + I(x^2)") == "Level (linear + quadratic)"

    def test_factor_and_levels(self):
        assert self.labeller("transcriber") == "Transcriber"
        assert self.labeller("transcriber3d116106") == "Transcriber: 3d116106"
        assert self.labeller("sample_rate44100") == "Rate: 44.1 kHz"
        assert self.labeller("fold2") == "Fold: 2"

    def test_unlabelled_falls_back_to_code(self):
        assert self.labeller("I(z^2)") == r"\texttt{I(z\^{}2)}"
        assert Labeller()("transcriber3d116106") == r"\texttt{transcriber3d116106}"


def test_shipped_labels_cover_the_confirmatory_terms():
    label = load_labels(REPOSITORY / DEFAULT_LABELS)
    terms = [
        "(Intercept)", "log_length", "exposure_within", "exposure_between",
        "transcriber38f6f23e", "sample_rate44100", "z_piece_bits_per_char",
        "level_within_db", "I(level_within_db^2)", "log_char_rate",
        "level_within_db + I(level_within_db^2)", "fold", "dyad", "fold:dyad",
        "session:fold:dyad",
    ]
    for term in terms:
        assert not label(term).startswith(r"\texttt"), term
