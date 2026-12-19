"""Tests for the diagnostic-accuracy helpers in eda.py — 2×2 metrics and Wilson CIs."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from heavy_machinery.eda import YlivertainenEDA
from heavy_machinery.inferential_multivariate import ModelValidation
from library_of_stones.end_schema import ColSpec


def _tiny_binary_df() -> pd.DataFrame:
    return pd.DataFrame({
        "high_stage": [True, True, False, False, True, False],
        "necrosis": [True, False, True, False, False, False],
        "age": [50.0, 60.0, 70.0, 80.0, 55.0, 65.0],
        "location": [
            "peripheral", "central", "peripheral",
            "central", "peripheral", "central",
        ],
        "sex": ["male", "female", "male", "female", "male", "female"],
    })


def _tiny_schema() -> dict[str, ColSpec]:
    return {
        "high_stage": ColSpec("high_stage", "binary"),
        "necrosis": ColSpec("necrosis", "binary"),
        "age": ColSpec("age", "continuous"),
        "location": ColSpec("location", "nominal"),
        "sex": ColSpec("sex", "nominal"),
    }


def test_binary_diagnostic_metrics_counts():
    df = _tiny_binary_df()
    m = YlivertainenEDA._diagnostic_accuracy_binary_diagnostic_metrics(df, "high_stage", "necrosis", positive_class=True)
    assert m["n_used"] == 6
    assert m["TP"] == 1
    assert m["FP"] == 1
    assert m["FN"] == 2
    assert m["TN"] == 2
    assert m["sensitivity"] == 1 / 3
    assert m["specificity"] == 2 / 3
    assert "AUC" not in m
    assert not {"p", "test", "accuracy", "accuracy_lo", "accuracy_hi"} & set(m)
    assert 0 <= m["sensitivity_lo"] <= m["sensitivity_hi"] <= 1
    assert m["OR"] == pytest.approx((1 * 2) / (1 * 2))
    assert m["OR_lo"] < m["OR"] < m["OR_hi"]


def test_odds_ratio_matches_the_hand_calculation():
    """The effect size the literature quotes for a dichotomised feature, so it
    has to be the plain (TP·TN)/(FP·FN) a reader can check on the 2×2."""
    out = ModelValidation.accuracy_2x2(tp=40, fp=60, fn=20, tn=80)
    odds_ratio, lo, hi = out["or"], out["or_lo"], out["or_hi"]
    assert odds_ratio == pytest.approx((40 * 80) / (60 * 20))
    assert lo < odds_ratio < hi
    assert lo > 1  # this table separates, and the interval says so


def test_odds_ratio_is_missing_with_an_empty_cell():
    """A zero cell makes the true OR infinite: no corrected number is made up."""
    out = ModelValidation.accuracy_2x2(tp=10, fp=0, fn=5, tn=20)
    odds_ratio, lo, hi = out["or"], out["or_lo"], out["or_hi"]
    assert np.isnan(odds_ratio) and np.isnan(lo) and np.isnan(hi)


def test_odds_ratio_is_missing_when_a_margin_is_empty():
    """No events at all — there is no ratio to report, and 0 or inf would both
    read as a number."""
    assert np.isnan(ModelValidation.accuracy_2x2(tp=0, fp=10, fn=0, tn=20)["or"])


def test_binary_diagnostic_metrics_dropna():
    df = _tiny_binary_df()
    df["necrosis"] = df["necrosis"].astype(object)
    df.loc[0, "necrosis"] = np.nan
    m = YlivertainenEDA._diagnostic_accuracy_binary_diagnostic_metrics(df, "high_stage", "necrosis", positive_class=True)
    assert m["n_used"] == 5


def test_a_predictor_that_flags_nobody_returns_metrics_instead_of_raising():
    """An AND of two rare signs can flag zero patients; the counts and
    specificity are still real numbers and the caller needs them."""
    df = pd.DataFrame({
        "flag": pd.array([False] * 8, dtype="boolean"),
        "high_stage": pd.array([True, True, True, False, False, False, False, False],
                               dtype="boolean"),
    })
    row = YlivertainenEDA._diagnostic_accuracy_binary_diagnostic_metrics(df, "high_stage", "flag", positive_class=True)
    assert row["TP"] == 0
    assert row["FP"] == 0
    assert row["specificity"] == 1.0
