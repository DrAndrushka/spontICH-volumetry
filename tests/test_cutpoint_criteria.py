"""Step 3 — accuracy at a cut-point, and the three criteria that pick one."""
from __future__ import annotations

import numpy as np
import pytest


from heavy_machinery import cutpoint as ac
from heavy_machinery import cutpoint as cr
from heavy_machinery import cutpoint as ms

TARGETS = {cr.RULE_OUT: 0.90, cr.RULE_IN: 0.90}


# --- flagging --------------------------------------------------------------
def test_flagging_is_inclusive_and_follows_the_direction():
    """The rule reads 'density of 0.72 or below', so 0.72 must be caught."""
    assert ac.YlivertainenCutpoint._accuracy_flag(np.array([0.72]), 0.72, ms.LOWER)[0]
    assert ac.YlivertainenCutpoint._accuracy_flag(np.array([3.81]), 3.81, ms.HIGHER)[0]

    x = np.array([0.5, 1.5])
    assert list(ac.YlivertainenCutpoint._accuracy_flag(x, 1.0, ms.LOWER)) == [True, False]
    assert list(ac.YlivertainenCutpoint._accuracy_flag(x, 1.0, ms.HIGHER)) == [False, True]


# --- the four counts and what follows -------------------------------------
def test_each_proportion_comes_from_its_own_denominator_with_an_interval():
    y = np.array([1, 1, 0, 0])
    assert ac.YlivertainenCutpoint._accuracy_confusion(y, np.array([True, False, True, False])) == {
        "tp": 1, "fp": 1, "fn": 1, "tn": 1}

    out = ac.YlivertainenCutpoint._accuracy_metrics_from_counts(tp=8, fp=5, fn=2, tn=15)
    assert out["sensitivity"] == pytest.approx(8 / 10)
    assert out["specificity"] == pytest.approx(15 / 20)
    assert out["ppv"] == pytest.approx(8 / 13)
    assert out["npv"] == pytest.approx(15 / 17)
    for stem in ("sensitivity", "specificity", "ppv", "npv"):
        assert out[f"{stem}_lo"] <= out[stem] <= out[f"{stem}_hi"]

    # The reason Wilson is used rather than the textbook formula.
    out = ac.YlivertainenCutpoint._accuracy_metrics_from_counts(tp=5, fp=0, fn=5, tn=40)
    assert out["specificity"] == 1.0
    assert out["specificity_hi"] <= 1.0


# --- likelihood ratios -----------------------------------------------------
def test_likelihood_ratios_and_their_log_scale_intervals():
    out = ac.YlivertainenCutpoint._accuracy_metrics_from_counts(tp=8, fp=5, fn=2, tn=15)
    assert out["lr_pos"] == pytest.approx(0.8 / 0.25)
    assert out["lr_neg"] == pytest.approx(0.2 / 0.75)

    assert (out["lr_pos_hi"] - out["lr_pos"]) > (out["lr_pos"] - out["lr_pos_lo"])

    # Perfect specificity: LR+ is infinite, so it is blank, as in EDA (no made-up corrected number).
    zero = ac.YlivertainenCutpoint._accuracy_metrics_from_counts(tp=5, fp=0, fn=5, tn=40)
    assert np.isnan(zero["lr_pos"]) and np.isnan(zero["lr_pos_lo"]) and np.isnan(zero["lr_pos_hi"])

    # An empty arm blanks rather than raising.
    assert np.isnan(ac.YlivertainenCutpoint._accuracy_metrics_from_counts(tp=0, fp=0, fn=0, tn=10)["lr_pos"])


# --- the sweep -------------------------------------------------------------
def _data(seed: int = 0, n: int = 300):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    return y, rng.normal(y * 0.9, 1.0)


def test_the_sweep_visits_every_observed_value_and_nothing_else():
    y = np.array([0, 1, 0, 1])
    x = np.array([1.0, 2.0, 2.0, 4.0])
    assert list(cr.YlivertainenCutpoint._criteria_sweep(y, x, ms.HIGHER)["cutoff"]) == [1.0, 2.0, 4.0]

    assert cr.YlivertainenCutpoint._criteria_sweep(np.ones(5, dtype=int), np.arange(5.0), ms.HIGHER).empty

    y, x = _data()
    table = cr.YlivertainenCutpoint._criteria_sweep(y, x, ms.HIGHER)
    assert table["youden_j"].to_numpy() == pytest.approx(
        (table["sensitivity"] + table["specificity"] - 1).to_numpy())


# --- the criteria ----------------------------------------------------------
def test_youden_picks_the_maximum_of_its_own_column_and_ties_break_the_same_way():
    y, x = _data()
    table = cr.YlivertainenCutpoint._criteria_sweep(y, x, ms.HIGHER)
    chosen = cr.YlivertainenCutpoint._criteria_select(table, cr.YOUDEN)
    assert table.loc[table["cutoff"] == chosen, "youden_j"].iloc[0] == pytest.approx(
        table["youden_j"].max())

    y, x = _data(seed=3)
    table = cr.YlivertainenCutpoint._criteria_sweep(y, x, ms.HIGHER)
    assert cr.YlivertainenCutpoint._criteria_select(table, cr.YOUDEN) == cr.YlivertainenCutpoint._criteria_select(table.iloc[::-1].copy(),
                                                    cr.YOUDEN)


def test_the_fixed_rules_are_constraints_not_a_smallest_value():
    """A rule written in terms of the axis silently inverts for density."""
    y, x = _data()
    table = cr.YlivertainenCutpoint._criteria_sweep(y, x, ms.HIGHER)
    chosen = cr.YlivertainenCutpoint._criteria_select(table, cr.RULE_IN, TARGETS)
    row = table.loc[table["cutoff"] == chosen].iloc[0]
    assert row["specificity"] >= 0.90
    assert row["sensitivity"] == table.loc[
        table["specificity"] >= 0.90, "sensitivity"].max()

    for direction in (ms.HIGHER, ms.LOWER):
        table = cr.YlivertainenCutpoint._criteria_sweep(y, x, direction)
        chosen = cr.YlivertainenCutpoint._criteria_select(table, cr.RULE_IN, TARGETS)
        assert table.loc[table["cutoff"] == chosen, "specificity"].iloc[0] >= 0.90
        chosen = cr.YlivertainenCutpoint._criteria_select(table, cr.RULE_OUT, TARGETS)
        assert table.loc[table["cutoff"] == chosen, "sensitivity"].iloc[0] >= 0.90

    # An unsatisfiable constraint returns blank, not the nearest miss.
    y = np.array([1, 1, 0, 0])
    x = np.array([1.0, 2.0, 3.0, 4.0])       # perfectly anti-predictive
    assert np.isnan(cr.YlivertainenCutpoint._criteria_select(cr.YlivertainenCutpoint._criteria_sweep(y, x, ms.HIGHER), cr.RULE_IN, TARGETS))


def test_unknown_criteria_are_refused():
    y, x = _data()
    table = cr.YlivertainenCutpoint._criteria_sweep(y, x, ms.HIGHER)
    with pytest.raises(KeyError, match="Unknown criterion"):
        cr.YlivertainenCutpoint._criteria_select(table, "eyeball")


# --- usability -------------------------------------------------------------
@pytest.mark.parametrize(
    ("metrics", "usable", "why"),
    [
        ({"sensitivity": 1.0, "specificity": 0.0, "lr_pos": 1.0,
          "youden_j": 0.0}, False, "flags every patient"),
        ({"sensitivity": 0.0, "specificity": 1.0, "lr_pos": np.nan,
          "youden_j": 0.0}, False, "flags no patient"),
        ({"sensitivity": 0.05, "specificity": 0.92, "lr_pos": 0.6,
          "youden_j": -0.03}, False, "coin flip"),
        ({"sensitivity": 0.35, "specificity": 0.88, "lr_pos": 3.0,
          "youden_j": 0.23}, True, ""),
    ],
)
def test_usability_rejects_a_rule_that_says_nothing(metrics, usable, why):
    ok, reason = cr.YlivertainenCutpoint._criteria_usability(metrics)
    assert bool(ok) is usable
    assert reason == "" if usable else why in reason
