"""Steps 5 to 8: usable rules, whether cutting is worth it, the zones for readers, and the flow."""
import re

import numpy as np
import pandas as pd
import pytest

from heavy_machinery import cutpoint as cp
from heavy_machinery.cutpoint import YlivertainenCutpoint
from test_cutpoint_cutoffs import _toy
from test_cutpoint_gate import COLUMNS, ROWS, SETTINGS, cohort, fake_eda, stage

STEPS = ("zeros", "cutoffs", "stability", "usable", "worth", "zones", "flow")


@pytest.fixture(scope="module")
def ran():
    """The whole stage on made-up patients, the pile carried as exploratory."""
    eda = fake_eda(rows=ROWS | {"piled": dict(p=0.03, p_holm=np.nan, in_holm_family=False)})
    analysis = stage(eda=eda)
    df = cohort()
    tables = analysis.run(imputed_frames=[df.copy(), df.copy()], n_boot=60, max_threshold=0.60)
    return analysis, tables


# --- step 5: usable? ------------------------------------------------------------------
def test_a_rule_is_usable_only_when_its_likelihood_ratio_ci_excludes_one():
    usable = YlivertainenCutpoint._usable
    rule_in = dict(sensitivity=0.27, specificity=0.92, youden_j=0.19, lr_pos=3.39, lr_pos_lo=1.93, lr_pos_hi=5.95)
    rule_out = dict(sensitivity=0.91, specificity=0.15, youden_j=0.05, lr_neg=0.64, lr_neg_lo=0.32, lr_neg_hi=1.30)
    assert usable(cp.RULE_IN, rule_in)[:4] == (3.39, 1.93, 5.95, True)
    assert usable(cp.RULE_OUT, rule_out)[3] is False and "crosses 1" in usable(cp.RULE_OUT, rule_out)[4]
    everyone = dict(sensitivity=1.0, specificity=0.0, youden_j=0.0, lr_neg=np.nan, lr_neg_lo=np.nan, lr_neg_hi=np.nan)
    assert usable(cp.RULE_OUT, everyone)[3] is False and usable(cp.RULE_OUT, everyone)[4] == "flags every patient"


def test_every_measurement_gets_a_rule_in_and_a_rule_out_row(ran):
    analysis, tables = ran
    usable = analysis.raw_tables["usable"]
    for col, sub in usable.groupby("col", sort=False):
        assert list(sub["role"]) == [cp.RULE_IN, cp.RULE_OUT], col
    piled = usable.query("col == 'piled'")
    assert list(piled["result"]) == ["> 0", "0"] and (piled["rule"] == cp.ANY).all()
    assert set(tables["df_cutpoint_usable"]["Usable?"].str.split(" ").str[0]) <= {"yes", "no"}


# --- step 6: worth cutting? ------------------------------------------------------------
def _smooth(n=400, seed=2):
    """Risk that climbs steadily with the number: no single cut-off can keep up."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, 10, n)
    y = rng.random(n) < 1 / (1 + np.exp(-(-3.0 + 0.55 * x)))
    return pd.DataFrame({"relapse": y, "marker": x})


def _one(df):
    eda = fake_eda(rows={"marker": dict(p=0.001, p_holm=0.001, in_holm_family=True)})
    analysis = YlivertainenCutpoint(df, target="relapse", columns=["marker"], eda=eda, **SETTINGS)
    analysis.run(n_boot=100, max_threshold=0.60)
    return analysis


def test_youden_is_dropped_when_the_number_does_better_at_the_cohort_rate(monkeypatch):
    # At the cohort rate a smooth number and its Youden cut-off flag nearly the same patients, so the
    # number is lifted by 0.01 here: the test is about the drop rule, not about which one wins.
    real = cp.YlivertainenCutpoint._decision_curve_corrected_curves
    def number_ahead(*args, **kwargs):
        out = real(*args, **kwargs)
        return {**out, "model_corrected": out["model_corrected"] + 0.01}
    monkeypatch.setattr(cp.YlivertainenCutpoint, "_decision_curve_corrected_curves", staticmethod(number_ahead))
    worth = _one(_smooth()).raw_tables["worth"].iloc[0]
    assert worth["rule"] == cp.YOUDEN and worth["number_beats_rule"] and not worth["youden_kept"]
    assert worth["nb_number"] > worth["nb_rule"] + cp.NEGLIGIBLE
    assert worth["auc_lost_lo"] <= worth["auc_lost"] <= worth["auc_lost_hi"]
    assert worth["auc_lost"] == pytest.approx(worth["auc_number"] - worth["auc_rule"])


def test_any_versus_none_is_reported_and_has_no_optimism_to_remove(ran):
    analysis, tables = ran
    worth = analysis.raw_tables["worth"].set_index("col")
    assert worth.loc["piled", "rule"] == cp.ANY and pd.isna(worth.loc["piled", "youden_kept"])
    curves = analysis.decision_curves["piled"]
    assert np.allclose(curves["rule_corrected"], curves["rule"])
    assert set(analysis.decision_curves) == {"marker_low", "marker_high", "piled", "noise"}
    assert tables["df_cutpoint_worth"].loc["Piled (exploratory)", "Youden"] == "no Youden: any vs none"


def test_every_cut_off_gets_its_own_corrected_curve_and_ranges(ran):
    """Rule-out, Youden and rule-in each carry a curve, where they beat both defaults, and where they beat the number."""
    analysis, _ = ran
    curves = analysis.decision_curves["marker_low"]
    t, rules = curves["thresholds"], curves["rules"]
    assert list(rules) == [cp.RULE_OUT, cp.YOUDEN, cp.RULE_IN]
    assert np.allclose(rules[cp.YOUDEN]["corrected"], curves["rule_corrected"])
    for rule, r in rules.items():
        assert r["corrected"].shape == t.shape and np.isfinite(r["corrected"]).all(), rule
        assert len(r["useful"]) == 2
        for lo, hi in r["beats_number"]:
            inside = (t >= lo) & (t <= hi)
            assert (r["corrected"][inside] > curves["model_corrected"][inside] + cp.NEGLIGIBLE).all(), rule
            assert (r["corrected"][inside] > curves["treat_all"][inside] + cp.NEGLIGIBLE).all(), rule
    cut = analysis.raw_tables["cutoffs"].query("col == 'marker_low'").set_index("rule")
    assert rules[cp.RULE_IN]["label"] == cut.loc[cp.RULE_IN, "positive_if"]
    assert rules[cp.RULE_OUT]["label"].startswith(">") and cut.loc[cp.RULE_OUT, "positive_if"].startswith("\u2264")
    assert list(analysis.decision_curves["piled"]["rules"]) == [cp.ANY]


# --- step 7: zones for readers ---------------------------------------------------------
def test_the_zones_hold_every_patient_once(ran):
    analysis, _ = ran
    zones = analysis.raw_tables["zones"]
    measured = {col: int(analysis.raw_tables["cutoffs"].query("col == @col")["n"].iloc[0]) for col in zones["col"].unique()}
    assert (zones.groupby("col", sort=False)["n"].sum() == pd.Series(measured)).all()
    assert list(zones.query("col == 'marker_low'")["zone"]) == [cp.RULE_IN, cp.GREY, cp.RULE_OUT]
    assert list(zones.query("col == 'piled'")["zone"]) == ["none", cp.ANY]
    assert ((zones["rate_lo"] <= zones["rate"]) & (zones["rate"] <= zones["rate_hi"])).all()


def test_ten_patients_split_two_six_two():
    eda = fake_eda(rows={"marker": dict(p=0.01, p_holm=0.01, in_holm_family=True)})
    analysis = YlivertainenCutpoint(_toy(), target="relapse", columns=["marker"], eda=eda, **SETTINGS)
    analysis.run(n_boot=20, max_threshold=0.60)
    assert analysis.raw_tables["zones"]["n"].tolist() == [2, 6, 2]


def test_the_risk_curve_is_kept_for_each_amount(ran):
    analysis, _ = ran
    assert set(analysis.risk_curves) == {"marker_low", "marker_high", "noise"}
    curve = analysis.risk_curves["marker_high"]
    assert (np.diff(curve["grid"]) > 0).all()
    assert ((curve["risk_lo"] <= curve["risk"]) & (curve["risk"] <= curve["risk_hi"])).all()
    assert curve["risk"][-1] > curve["risk"][0]                                # higher is worse


# --- step 8: the flow -----------------------------------------------------------------
def test_every_listed_column_appears_once_with_where_it_stopped(ran):
    analysis, tables = ran
    flow = analysis.raw_tables["flow"].set_index("col")
    assert list(flow.index) == COLUMNS
    assert pd.isna(flow.loc["noise", "left_at"]) and "not linked" in flow.loc["noise", "step1"] and flow.loc["noise", "final"]
    assert flow.loc["piled", "final"].startswith("none: ") and " · any: " in flow.loc["piled", "final"]
    assert pd.isna(flow.loc["marker_low", "left_at"]) and flow.loc["marker_low", "final"]
    assert list(tables["df_cutpoint_flow"].index) == ["Marker low", "Marker high", "Piled (exploratory)", "Noise (exploratory)"]


# --- across the tables ------------------------------------------------------------------
def test_an_exploratory_measurement_says_so_in_all_seven_tables(ran):
    _, tables = ran
    for step in STEPS:
        labels = tables[f"df_cutpoint_{step}"].index.get_level_values("Measurement")
        assert "Piled (exploratory)" in labels and "Piled" not in labels, step
        assert "Noise (exploratory)" in labels, step


def test_no_p_value_after_step_one(ran):
    _, tables = ran
    for step in STEPS:
        assert not [c for c in tables[f"df_cutpoint_{step}"].columns if re.search(r"(^|\W)P(\W|$)", c)], step


def test_run_leaves_the_cohort_it_was_given_alone():
    df = cohort()
    before = df.copy(deep=True)
    stage(df).run(n_boot=20, max_threshold=0.60)
    pd.testing.assert_frame_equal(df, before)


# --- on the real cohort ------------------------------------------------------------------


def test_run_computes_the_decision_curves_up_to_the_risk_it_is_given():
    eda = fake_eda(rows={"marker": dict(p=0.001, p_holm=0.001, in_holm_family=True)})
    analysis = YlivertainenCutpoint(_smooth(), target="relapse", columns=["marker"], eda=eda, **SETTINGS)
    analysis.run(n_boot=20, max_threshold=0.65)
    assert analysis.decision_curves["marker"]["thresholds"].max() == pytest.approx(0.65)
    analysis.run(n_boot=20, max_threshold=0.60)
    assert analysis.decision_curves["marker"]["thresholds"].max() == pytest.approx(0.60)


def test_a_pile_where_none_is_worse_flips_every_side():
    """Zero is the warning sign here: 'none' is the positive result, so the rule-in is '0' and the zones swap."""
    rng = np.random.default_rng(5)
    n = 300
    y = (rng.random(n) < 0.3).astype(int)
    present = rng.random(n) < np.where(y == 1, 0.25, 0.7)         # the sign is rarer in the worse group
    df = pd.DataFrame({"relapse": y.astype(bool), "piled": np.where(present, rng.uniform(1, 50, n), 0.0)})
    eda = fake_eda(rows={"piled": dict(p=0.001, p_holm=0.001, in_holm_family=True)})
    analysis = YlivertainenCutpoint(df, target="relapse", columns=["piled"], eda=eda, **SETTINGS)
    analysis.run(n_boot=40, max_threshold=0.60)
    zeros = analysis.raw_tables["zeros"].iloc[0]
    assert zeros["positive"] == "none" and zeros["rate_none"] > zeros["rate_any"]
    usable = analysis.raw_tables["usable"].set_index("role")
    assert usable.loc[cp.RULE_IN, "result"] == "0" and usable.loc[cp.RULE_OUT, "result"] == "> 0"
    assert usable.loc[cp.RULE_IN, "lr"] > 1 > usable.loc[cp.RULE_OUT, "lr"]
    zones = analysis.raw_tables["zones"]
    worse = zones.loc[zones["rate"].idxmax()]
    assert worse["zone"] in ("none", cp.RULE_IN)


def test_likelihood_ratios_come_from_the_corrected_sensitivity_and_specificity(ran):
    """A2: the LR step 5 reports and judges is the expected Se and Sp's, so it matches step 4; the found one stays."""
    analysis, tables = ran
    stab = analysis.raw_tables["stability"].set_index(["col", "rule"])
    cut = analysis.raw_tables["cutoffs"].set_index(["col", "rule"])
    for _, r in analysis.raw_tables["usable"].iterrows():
        s, c = stab.loc[(r["col"], r["rule"])], cut.loc[(r["col"], r["rule"])]
        se, sp = s["se_expected"], s["sp_expected"]
        expected = se / (1 - sp) if r["role"] == cp.RULE_IN else (1 - se) / sp
        found = c["lr_pos"] if r["role"] == cp.RULE_IN else c["lr_neg"]
        assert r["lr"] == pytest.approx(expected, nan_ok=True), (r["col"], r["role"])
        assert r["lr_found"] == pytest.approx(found, nan_ok=True)
        if r["rule"] != cp.ANY and np.isfinite(r["lr"]):
            assert r["lr_lo"] <= r["lr"] <= r["lr_hi"]
    assert "LR found" in tables["df_cutpoint_usable"].columns
