"""Steps 2 and 3: any versus none first, then three cut-offs and the grey zone between them."""
import numpy as np
import pandas as pd
import pytest

from heavy_machinery import cutpoint as cp
from heavy_machinery.cutpoint import YlivertainenCutpoint
from test_cutpoint_gate import SETTINGS, cohort, fake_eda, stage


def through(analysis, *steps, n_boot=20):
    """Run step 1 and then the named steps, as run() would."""
    analysis.check_linked()
    for step in steps:
        method = getattr(analysis, step)
        method(n_boot=n_boot) if step in ("find_cutoffs", "check_stability", "check_worth") else method()
    return analysis


# --- step 2: many zeros? ------------------------------------------------------------
def test_a_pile_whose_amount_adds_nothing_goes_on_as_any_versus_none():
    zeros = through(stage(), "check_zeros").raw_tables["zeros"].set_index("col")
    piled = zeros.loc["piled"]
    assert piled["zero_heavy"] and piled["form"] == cp.ANY
    assert piled["auc_amount_lo"] < 0.5 < piled["auc_amount_hi"]
    assert piled["or_any"] > 1 and piled["n_none"] + piled["n_any"] == piled["n"]
    assert not zeros.loc["marker_low", "zero_heavy"] and zeros.loc["marker_low", "form"] == "amount"
    assert "noise" in zeros.index                           # every listed column goes on


def test_a_pile_whose_amount_separates_is_searched_as_an_amount():
    df = cohort()
    present = df["piled"] > 0
    df.loc[present, "piled"] = np.random.default_rng(8).gamma(2, 3, present.sum()) + 15 * df.loc[present, "relapse"]
    zeros = through(stage(df), "check_zeros").raw_tables["zeros"].set_index("col")
    assert zeros.loc["piled", "zero_heavy"] and zeros.loc["piled", "form"] == "amount"
    assert zeros.loc["piled", "auc_amount_lo"] > 0.5


def test_the_zero_share_setting_decides_what_counts_as_a_pile():
    df = cohort()
    df.loc[df.index[:15], "marker_high"] = 0.0                                  # 5% at exactly 0
    heavy = lambda share: through(stage(df, zero_share=share), "check_zeros").raw_tables["zeros"] \
        .set_index("col").loc["marker_high", "zero_heavy"]
    assert not heavy(0.10) and heavy(0.04)


def test_none_and_the_thirds_of_the_amount_cover_every_patient():
    analysis = through(stage(), "check_zeros")
    groups = analysis.zero_groups["piled"]
    assert list(groups["kind"]) == ["none", "third", "third", "third"]
    assert groups["n"].sum() == analysis.raw_tables["zeros"].set_index("col").loc["piled", "n"]
    assert ((groups["rate_lo"] <= groups["rate"]) & (groups["rate"] <= groups["rate_hi"])).all()
    assert "marker_low" not in analysis.zero_groups


def test_the_zeros_table_has_one_row_per_linked_measurement():
    table = through(stage(), "check_zeros").tables["df_cutpoint_zeros"]
    assert list(table.index) == ["Marker low", "Marker high", "Piled", "Noise (exploratory)"]
    assert table.loc["Piled", "Goes on as"] == "any vs none"
    assert table.loc["Marker low", "Goes on as"] == "amount"


# --- step 3: three cut-offs -----------------------------------------------------------
def _toy() -> pd.DataFrame:
    """Ten patients, counted by hand: rule-out ≥ 3 (Se 100%), rule-in ≥ 9 (Sp 100%), Youden ≥ 6 (J 0.6)."""
    return pd.DataFrame({"relapse": [0, 0, 1, 0, 0, 1, 1, 0, 1, 1],
                         "marker": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]})


def test_ten_patients_counted_by_hand():
    eda = fake_eda(rows={"marker": dict(p=0.01, p_holm=0.01, in_holm_family=True)})
    analysis = YlivertainenCutpoint(_toy(), target="relapse", columns=["marker"], eda=eda, **SETTINGS)
    cut = through(analysis, "check_zeros", "find_cutoffs").raw_tables["cutoffs"].set_index("rule")
    assert cut.loc[cp.RULE_OUT, ["cutoff", "sensitivity", "specificity"]].tolist() == [3, 1.0, 0.4]
    assert cut.loc[cp.RULE_IN, ["cutoff", "sensitivity", "specificity"]].tolist() == [9, 0.4, 1.0]
    assert cut.loc[cp.YOUDEN, "cutoff"] == 6 and cut.loc[cp.YOUDEN, "youden_j"] == pytest.approx(0.6)
    # Ten patients cannot be resampled (too few per arm), so the grey zone is the span between the rules.
    assert (cut["grey_lo"] == 3).all() and (cut["grey_hi"] == 9).all() and (cut["n_grey"] == 6).all()


def test_the_rule_out_setting_moves_the_rule_out_cut_off():
    def rule_out(se):
        cut = through(stage(rule_out_sensitivity=se), "check_zeros", "find_cutoffs").raw_tables["cutoffs"]
        return cut.query("col == 'marker_high' and rule == @cp.RULE_OUT")["cutoff"].iloc[0]
    assert rule_out(0.85) > rule_out(0.90)


def test_the_grey_zone_is_the_wider_of_the_rules_span_and_the_youden_range():
    zone = YlivertainenCutpoint._grey_zone
    assert zone(0.70, 1.00, 0.69, 0.85, cp.LOWER)[:2] == (0.70, 1.00)
    assert zone(0.70, 1.00, 0.65, 0.98, cp.LOWER)[:2] == (0.65, 0.98)
    # Rules that cross (a marker good enough to rule in and out at once) leave the Youden range alone.
    assert zone(1.00, 0.70, 0.80, 0.85, cp.LOWER)[:2] == (0.80, 0.85)
    assert zone(6.2, 2.5, np.nan, np.nan, cp.HIGHER)[:2] == (2.5, 6.2)


def test_a_pile_with_nothing_in_its_amount_has_one_yes_no():
    analysis = through(stage(), "check_zeros", "find_cutoffs")
    piled = analysis.raw_tables["cutoffs"].query("col == 'piled'")
    assert list(piled["rule"]) == [cp.ANY] and piled["positive_if"].iloc[0] == "> 0"
    df = cohort()
    has = df["piled"] > 0
    assert piled["sensitivity"].iloc[0] == pytest.approx(has[df.relapse].mean())
    assert piled["specificity"].iloc[0] == pytest.approx((~has[~df.relapse]).mean())
    assert "piled" not in analysis.sweeps and list(analysis.sweeps["marker_low"].columns) == \
        ["cutoff", "sensitivity", "specificity"]


def test_the_cutoffs_table_reads_three_rules_and_the_grey_zone():
    table = through(stage(), "check_zeros", "find_cutoffs").tables["df_cutpoint_cutoffs"]
    assert list(table.loc["Marker low"].index) == ["Rule-out", "Rule-in", "Youden", "Grey zone"]
    assert table.loc[("Marker low", "Rule-in"), "Positive if"].startswith("≤ ")
    assert table.loc[("Marker high", "Rule-in"), "Positive if"].startswith("≥ ")
    assert list(table.loc["Piled"].index) == ["Any vs none"]


def test_the_cut_offs_follow_the_targets_positive_class():
    """With positive_class False the event is the 0/False patients, the same class EDA analyses."""
    flipped = _toy().assign(relapse=lambda d: 1 - d["relapse"])
    eda = fake_eda(rows={"marker": dict(p=0.01, p_holm=0.01, in_holm_family=True)})
    eda.positive_class = 0
    analysis = YlivertainenCutpoint(flipped, target="relapse", columns=["marker"], eda=eda, **SETTINGS)
    cut = through(analysis, "check_zeros", "find_cutoffs").raw_tables["cutoffs"].set_index("rule")
    # The 0-coded patients are the hand-counted relapses, so the hand-counted cut-offs come back.
    assert cut.loc[cp.RULE_OUT, ["cutoff", "sensitivity", "specificity"]].tolist() == [3, 1.0, 0.4]
    assert cut.loc[cp.RULE_IN, ["cutoff", "sensitivity", "specificity"]].tolist() == [9, 0.4, 1.0]


def test_a_text_target_is_read_through_its_positive_class():
    text = _toy().assign(relapse=lambda d: d["relapse"].map({1: "yes", 0: "no"}))
    eda = fake_eda(rows={"marker": dict(p=0.01, p_holm=0.01, in_holm_family=True)})
    eda.positive_class = "yes"
    analysis = YlivertainenCutpoint(text, target="relapse", columns=["marker"], eda=eda, **SETTINGS)
    cut = through(analysis, "check_zeros", "find_cutoffs").raw_tables["cutoffs"].set_index("rule")
    assert cut.loc[cp.YOUDEN, "cutoff"] == 6
