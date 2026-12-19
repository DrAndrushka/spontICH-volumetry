"""Step 1 and the settings: the gate reads EDA's answer; the method numbers come from the caller."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from heavy_machinery import cutpoint as cp
from heavy_machinery.cutpoint import YlivertainenCutpoint

SETTINGS = dict(rule_out_sensitivity=0.90, rule_in_specificity=0.90, zero_share=0.10)
COLUMNS = ["marker_low", "marker_high", "piled", "noise"]
ROWS = {"marker_low": dict(p=0.001, p_holm=0.004, in_holm_family=True),
        "marker_high": dict(p=0.0001, p_holm=0.0005, in_holm_family=True),
        "piled": dict(p=0.002, p_holm=0.006, in_holm_family=True),
        "noise": dict(p=0.60, p_holm=1.0, in_holm_family=True),
        "unlisted": dict(p=0.70, p_holm=1.0, in_holm_family=True)}


def cohort(n: int = 300, seed: int = 3) -> pd.DataFrame:
    """Made-up patients: a low-is-worse marker, a high-is-worse marker, a zero pile, and noise."""
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.3).astype(int)
    present = rng.random(n) < np.where(y == 1, 0.8, 0.45)
    return pd.DataFrame({
        "relapse": y.astype(bool),
        "marker_low": rng.normal(1.0 - 0.25 * y, 0.15),
        "marker_high": rng.lognormal(2.0 + 0.7 * y, 0.6),
        "piled": np.where(present, rng.uniform(1, 50, n), 0.0),
        "noise": rng.normal(0, 1, n),
        "unlisted": rng.normal(0, 1, n),
    })


def fake_eda(target="relapse", rows=None, kind="continuous"):
    """What the gate reads from EDA: its target, and one results row per tested predictor."""
    rows = ROWS if rows is None else rows
    frame = pd.DataFrame([{"target": target, "predictor": name, "table_kind": kind,
                           "OR": 1.5, "OR_lo": 1.1, "OR_hi": 2.0, **values} for name, values in rows.items()])
    return SimpleNamespace(target=target, results=frame)


def stage(df=None, columns=COLUMNS, eda=None, **settings):
    df = cohort() if df is None else df
    return YlivertainenCutpoint(df, target="relapse", columns=columns, eda=fake_eda() if eda is None else eda,
                                **(SETTINGS | settings))


# --- settings -------------------------------------------------------------------
def test_the_settings_are_required_and_checked():
    with pytest.raises(TypeError):
        YlivertainenCutpoint(cohort(), target="relapse", columns=COLUMNS, eda=fake_eda())
    for bad in (dict(rule_out_sensitivity=1.0), dict(rule_in_specificity=0.0),
                dict(zero_share=0.0), dict(zero_share=1.0)):
        with pytest.raises(ValueError, match=next(iter(bad))):
            stage(**bad)


def test_the_targets_move_the_cut_offs():
    df = cohort()
    sweep = YlivertainenCutpoint._criteria_sweep(df.relapse.astype(int).to_numpy(), df.marker_high.to_numpy(), cp.HIGHER)
    pick = lambda rule, se, sp: YlivertainenCutpoint._criteria_select(sweep, rule, {cp.RULE_OUT: se, cp.RULE_IN: sp})
    assert pick(cp.RULE_OUT, 0.85, 0.90) > pick(cp.RULE_OUT, 0.90, 0.90)   # looser Se target: flag fewer
    assert pick(cp.RULE_IN, 0.90, 0.80) < pick(cp.RULE_IN, 0.90, 0.90)     # looser Sp target: flag more
    with pytest.raises(ValueError, match="target"):
        YlivertainenCutpoint._criteria_select(sweep, cp.RULE_IN, None)
    for gone in ("FIXED_SP90", "FIXED_SP80", "FIXED_SE90", "ZERO_PILE_FLOOR_PCT"):
        assert not hasattr(cp, gone), gone


def test_only_the_listed_columns_are_used_in_their_order():
    linked = stage(columns=["noise", "marker_low"]).check_linked()
    assert list(linked["col"]) == ["noise", "marker_low"]


# --- step 1: linked to the outcome? -------------------------------------------------
def test_inside_the_holm_family_the_holm_p_decides():
    eda = fake_eda(rows=ROWS | {"marker_low": dict(p=0.01, p_holm=0.08, in_holm_family=True)})
    linked = stage(eda=eda).check_linked().set_index("col")
    assert not linked.loc["marker_low", "linked"]                # raw 0.01 is not enough inside the family
    assert linked.loc["marker_high", "linked"] and not linked.loc["marker_high", "exploratory"]
    assert not linked.loc["noise", "linked"]
    assert linked.loc["marker_low", "p_gate"] == 0.08


def test_outside_the_family_raw_p_decides_and_the_column_is_exploratory():
    eda = fake_eda(rows=ROWS | {"piled": dict(p=0.03, p_holm=np.nan, in_holm_family=False),
                                "noise": dict(p=0.45, p_holm=np.nan, in_holm_family=False)})
    linked = stage(eda=eda).check_linked().set_index("col")
    assert linked.loc["piled", "linked"] and linked.loc["piled", "exploratory"]
    assert linked.loc["piled", "measurement"] == "Piled (exploratory)"
    assert not linked.loc["noise", "linked"] and linked.loc["noise", "exploratory"]
    assert "0.45" in linked.loc["noise", "reason"] and "outside the Holm family" in linked.loc["noise", "reason"]


def test_every_listed_column_goes_on_and_a_column_eda_did_not_link_is_exploratory():
    eda = fake_eda(rows=ROWS | {"marker_low": dict(p=0.01, p_holm=0.08, in_holm_family=True)})
    analysis = stage(eda=eda)
    linked = analysis.check_linked().set_index("col")
    assert analysis._linked_cols() == COLUMNS                     # the list decides, not the P
    assert linked.loc["marker_low", "exploratory"] and not linked.loc["marker_high", "exploratory"]
    assert linked.loc["marker_low", "measurement"] == "Marker low (exploratory)"
    assert "carried as exploratory" in linked.loc["marker_low", "reason"]


def test_a_column_eda_never_tested_stops_the_run():
    eda = fake_eda(rows={k: v for k, v in ROWS.items() if k != "noise"})
    with pytest.raises(ValueError, match="noise: EDA never tested it"):
        stage(eda=eda).check_linked()


def test_a_column_eda_tested_as_a_yes_no_is_refused():
    with pytest.raises(ValueError, match="marker_low: EDA tested it as binary"):
        stage(eda=fake_eda(kind="binary")).check_linked()


def test_eda_on_another_outcome_is_refused():
    with pytest.raises(ValueError, match="EDA ran on 'death'"):
        stage(eda=fake_eda(target="death"))
