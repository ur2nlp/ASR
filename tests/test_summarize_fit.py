"""Tests for tools/summarize_fit.py."""

import math

import pytest

from tools.summarize_fit import format_p, quadratic_vertices, render


def coefficient(term: str, estimate: float) -> dict:
    return {
        "term": term,
        "estimate": str(estimate),
        "std_error": "0.1",
        "z": "1.0",
        "p": "NA",
        "rate_ratio": str(math.exp(estimate)),
        "rate_ratio_lower": "1.0",
        "rate_ratio_upper": "1.0",
    }


class TestFormatP:
    def test_missing(self):
        assert format_p(math.nan) == "n/a"

    def test_zero_analytic(self):
        assert format_p(0.0) == "< 1e-300"

    def test_zero_simulated_shows_floor(self):
        assert format_p(0.0, simulations=250) == "< 0.004"

    def test_small_and_ordinary(self):
        assert format_p(2.5e-6) == "2.5e-06"
        assert format_p(0.0291) == "0.029"


def test_quadratic_vertex():
    rows = [
        coefficient("(Intercept)", 2.0),
        coefficient("level", 0.002),
        coefficient("I(level^2)", 0.0005),
        # a squared term without its linear term has no reported vertex
        coefficient("I(other^2)", 0.1),
    ]
    vertices = quadratic_vertices(rows)
    assert len(vertices) == 1
    assert vertices[0][0] == "level"
    assert vertices[0][1] == pytest.approx(-2.0)


def test_render_marks_missing_lrt_and_simulated_p():
    summary = {
        "name": "spec",
        "formula": "errors ~ x + (1 | g)",
        "family": "nbinom2",
        "length": "predictor",
        "rows": 1000,
        "log_likelihood": -10.0,
        "aic": 26.0,
        "bic": 30.0,
        "theta": 3.0,
        "converged": True,
        "positive_definite_hessian": True,
        "fit_seconds": 2.0,
        "glmmtmb_version": "1.1.14",
        "dharma": {
            "uniformity_ks_p": 0.5,
            "dispersion_ratio": 1.1,
            "dispersion_p": 0.0,
            "zero_inflation_ratio": 1.0,
            "zero_inflation_p": 0.4,
            "outliers_p": 0.0,
            "outlier_frequency": 0.005,
            "outlier_frequency_expected": 0.007,
        },
    }
    lrt = [
        {"term": "x", "df": "1", "chisq": "NA", "p": "NA",
         "reduced_converged": "FALSE", "reduced_pd_hessian": "FALSE"},
        {"term": "y", "df": "2", "chisq": "11.35", "p": "0.0034",
         "reduced_converged": "TRUE", "reduced_pd_hessian": "FALSE"},
    ]
    random_effects = [{"group": "g", "term": "(Intercept)", "sd": "0.2"}]
    document = render(summary, [coefficient("x", 0.1)], random_effects, lrt, simulations=250)
    assert "| `x` | 1 | n/a | n/a | did not converge |" in document
    assert "| `y` | 2 | 11.35 | 0.003 | non-PD Hessian |" in document
    assert "| dispersion ratio | 1.100 | < 0.004 |" in document
    # the outlier test is a binomial test, not simulation-based
    assert "0.0050 / 0.0070 | < 1e-300 |" in document
    assert "0.819 – 1.221" in document
