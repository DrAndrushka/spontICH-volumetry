"""Step 4: how far each cut-off moves under the bootstrap and under MICE, and how optimistic Se and Sp are."""
import numpy as np
import pandas as pd

from heavy_machinery import cutpoint as cp
from heavy_machinery.cutpoint import YlivertainenCutpoint
from test_cutpoint_cutoffs import _toy, through
from test_cutpoint_gate import SETTINGS, cohort, fake_eda, stage


def stability(analysis, frames=None, seed=cp.SEED, n_boot=200):
    through(analysis, "check_zeros")
    analysis.find_cutoffs(n_boot=n_boot, seed=seed)
    return analysis.check_stability(imputed_frames=frames, n_boot=n_boot, seed=seed)


def test_each_range_brackets_its_cut_off_and_follows_the_seed():
    table = stability(stage()).query("col == 'marker_high'").set_index("rule")
    assert list(table.index) == list(cp.CUTOFFS)
    assert ((table["boot_lo"] <= table["cutoff"]) & (table["cutoff"] <= table["boot_hi"])).all()
    assert (table["n_valid"] > 150).all()
    again = stability(stage()).query("col == 'marker_high'").set_index("rule")
    other = stability(stage(), seed=11).query("col == 'marker_high'").set_index("rule")
    pd.testing.assert_frame_equal(table, again)
    assert not np.allclose(table[["boot_lo", "boot_hi"]], other[["boot_lo", "boot_hi"]])


def test_a_youden_cut_off_found_on_noise_is_expected_to_do_worse():
    df = cohort()
    df["marker_high"] = np.random.default_rng(4).normal(size=len(df))       # no signal left
    youden = stability(stage(df)).query("col == 'marker_high' and rule == @cp.YOUDEN").iloc[0]
    assert youden["se_expected"] + youden["sp_expected"] < youden["se_found"] + youden["sp_found"] - 0.05


def test_identical_imputed_datasets_give_one_value_and_the_same_cut_off():
    df = cohort()
    table = stability(stage(df), frames=[df.copy(), df.copy()]).query("rule != @cp.ANY")
    assert (table["mice_min"] == table["mice_max"]).all() and (table["mice_min"] == table["cutoff"]).all()
    assert (table["mice_n"] == 2).all() and not table["moves_with_mice"].any()


def test_the_joint_range_carries_the_spread_between_imputed_datasets():
    df = cohort()
    shifted = df.copy()
    shifted["marker_high"] = shifted["marker_high"] * 1.5
    table = stability(stage(df), frames=[df.copy(), shifted]).query("col == 'marker_high'").set_index("rule")
    assert ((table["joint_hi"] - table["joint_lo"]) > (table["boot_hi"] - table["boot_lo"])).all()
    assert (table["mice_max"] > table["mice_min"]).all()


def test_without_imputed_datasets_the_mice_columns_are_blank():
    table = stability(stage())
    assert table[["mice_min", "mice_max", "joint_lo", "joint_hi"]].isna().all().all()
    assert "Range across imputed datasets" in stage().run(n_boot=20, max_threshold=0.60)["df_cutpoint_stability"]


def test_a_cohort_too_small_to_resample_keeps_its_cut_offs_and_blanks_the_rest():
    eda = fake_eda(rows={"marker": dict(p=0.01, p_holm=0.01, in_holm_family=True)})
    table = stability(YlivertainenCutpoint(_toy(), target="relapse", columns=["marker"], eda=eda, **SETTINGS))
    assert table["cutoff"].tolist() == [3, 9, 6]
    assert (table["n_valid"] == 0).all() and table[["boot_lo", "se_expected"]].isna().all().all()


def test_any_versus_none_is_a_fixed_rule_with_nothing_searched():
    table = stability(stage()).query("col == 'piled'")
    assert list(table["rule"]) == [cp.ANY]
    row = table.iloc[0]
    assert row["se_expected"] == row["se_found"] and np.isnan(row["boot_lo"])


def test_the_stability_table_reads_found_to_expected():
    df = cohort()
    table = stage(df).run(imputed_frames=[df.copy(), df.copy()], n_boot=40, max_threshold=0.60)["df_cutpoint_stability"]
    assert list(table.loc["Marker low"].index) == ["Rule-out", "Rule-in", "Youden"]
    assert " → " in table.loc[("Marker low", "Youden"), "Sensitivity: found → expected"]
    assert table.loc[("Marker low", "Youden"), "Range across imputed datasets"].endswith("in all 2")
    assert table.loc[("Piled", "Any vs none"), "Bootstrap 95% range"] == "fixed rule"


def test_expected_sensitivity_and_specificity_carry_a_shifted_bootstrap_interval():
    raw = stability(stage()).query("col == 'marker_high'").set_index("rule")
    youden = raw.loc[cp.YOUDEN]
    for m in ("se", "sp"):
        assert ((raw[f"{m}_expected_lo"] >= 0) & (raw[f"{m}_expected_hi"] <= 1)).all()
        assert youden[f"{m}_expected_lo"] < youden[f"{m}_expected"] < youden[f"{m}_expected_hi"]
    fixed = stability(stage()).query("col == 'piled'").iloc[0]
    assert np.isnan(fixed["se_expected_lo"])
    df = cohort()
    shown = stage(df).run(imputed_frames=[df.copy(), df.copy()], n_boot=40, max_threshold=0.60)["df_cutpoint_stability"]
    assert "(" in shown.loc[("Marker low", "Youden"), "Sensitivity: found → expected"]
