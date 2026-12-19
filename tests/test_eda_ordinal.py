"""EDA with an ordered multi-level target (e.g. GCS mild < moderate < severe)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from heavy_machinery.eda import YlivertainenEDA as EDA
from library_of_stones.end_schema import ColSpec

LEVELS = ["mild", "moderate", "severe"]


@pytest.fixture
def eda(monkeypatch):
    from library_of_stones import models
    rng = np.random.default_rng(12)
    n = 150
    grade = rng.choice(3, n, p=[.5, .25, .25])
    frame = pd.DataFrame({
        "grade": pd.Categorical.from_codes(grade, LEVELS, ordered=True),
        "volume": np.exp(rng.normal(2 + 0.9 * grade, 0.6)),        # rises with grade
        "noise": rng.normal(size=n),                               # unrelated
        "ivh": rng.uniform(size=n) < np.array([.2, .4, .8])[grade],  # more often in severe
    })
    schema = {"grade": ColSpec("grade", "ordinal", ordered_levels=LEVELS),
              "volume": ColSpec("volume", "continuous"), "noise": ColSpec("noise", "continuous"),
              "ivh": ColSpec("ivh", "binary")}
    monkeypatch.setattr(models, "EDA_PREDICTORS", [
        EDA.PREDICTOR("volume", log_transform=True), EDA.PREDICTOR("noise", log_transform=False),
        EDA.PREDICTOR("ivh", positive_class=True)])
    engine = EDA(SimpleNamespace(df_postderivation=frame, schema_derived=schema), target="grade", positive_class=None)
    engine.run()
    return engine


def _row(eda, name):
    return eda.results.set_index("predictor").loc[name]


def test_a_predictor_rising_across_groups_is_found(eda):
    r = _row(eda, "volume")
    assert r.test == "Kruskal–Wallis" and r.p < 0.001
    assert r.OR > 1 and r.OR_lo > 1 and r.p_or < 0.001
    assert "mild–severe" in r.pairwise
    assert _row(eda, "noise").p > 0.05


def test_group_summaries_and_chi_square_for_a_yes_no_predictor(eda):
    r = _row(eda, "ivh")
    assert r.test == "χ²" and r.p < 0.001
    frame = eda.df_preeda
    severe = frame[frame.grade == "severe"]
    assert r["n_severe"] == len(severe) and r["k_severe"] == int(severe.ivh.sum())


def test_display_tables_have_one_column_per_group_and_holm(eda):
    cont = eda.continuous
    assert {"grade: Mild median [IQR]", "grade: Moderate median [IQR]", "grade: Severe median [IQR]"} <= set(cont)
    assert {"Test", "p", "Holm P", "Pairwise p (Bonferroni)", "Ordinal OR per SD (95% CI)"} <= set(cont)
    assert "grade: Severe n/N (%)" in eda.binary
    assert eda.results.p_holm.notna().all()


def _texts(ax):
    return [t.get_text() for t in ax.get_yticklabels() + ax.get_xticklabels()] + \
           ([t.get_text() for t in ax.get_legend().get_texts()] if ax.get_legend() else [])


def test_the_predictor_graph_for_a_number_shows_every_group_and_each_step(eda):
    from heavy_machinery.design import YlivertainenPlotStyle
    fig = YlivertainenPlotStyle().plot_eda(eda, predictor="volume")
    groups, curves, roc = fig.axes
    assert [t.split("\n")[0].lower() for t in _texts(groups)[-3:]] == ["grade: mild", "grade: moderate", "grade: severe"]
    assert [s["step"] for s in eda.splits] == [True, True, False]                            # first vs rest is no step
    assert len([ln for ln in curves.get_lines() if len(ln.get_xdata()) > 50]) == 2         # one chance curve per step
    assert sum("AUC" in t for t in _texts(roc)) == 2                                          # one ROC per step
    assert any("moderate or severe vs mild" in t for t in _texts(roc))


def test_the_predictor_graph_for_a_yes_no_sign_shows_every_group_and_split(eda, monkeypatch):
    from heavy_machinery.design import YlivertainenPlotStyle
    fig = YlivertainenPlotStyle().plot_eda(eda, predictor="ivh")
    share, stacked, diagnostic, lr = fig.axes
    assert len([p for p in share.patches if p.get_height() > 0]) == 3                       # one bar per group
    assert len(_texts(lr)) >= 2 * len(eda.splits) and any("severe vs mild or moderate" in t for t in _texts(lr))
    four = _four_level_eda(monkeypatch)
    fig4 = YlivertainenPlotStyle().plot_eda(four, predictor="ivh")
    assert len([p for p in fig4.axes[0].patches if p.get_height() > 0]) == 4


def test_a_sign_seen_in_one_group_only_gets_no_or_and_a_note(monkeypatch):
    from library_of_stones import models
    grade = pd.Categorical.from_codes([0] * 40 + [1] * 20 + [2] * 20, LEVELS, ordered=True)
    rare = np.r_[np.ones(3), np.zeros(77)].astype(bool)          # 3 cases, all mild
    frame = pd.DataFrame({"grade": grade, "rare": rare})
    schema = {"grade": ColSpec("grade", "ordinal", ordered_levels=LEVELS), "rare": ColSpec("rare", "binary")}
    monkeypatch.setattr(models, "EDA_PREDICTORS", [EDA.PREDICTOR("rare", positive_class=True)])
    engine = EDA(SimpleNamespace(df_postderivation=frame, schema_derived=schema), target="grade", positive_class=None)
    engine.run()
    r = _row(engine, "rare")
    assert np.isnan(r.OR) and "no ordinal OR" in r.note
    assert engine.binary.loc[0, "grade: Mild n/N (%)"] == "3/40 (8%)"


# --- Cell 30: LR+ / LR− for each split of an ordered target ---------------------------------------

def _four_level_eda(monkeypatch):
    from library_of_stones import models
    rng = np.random.default_rng(3)
    n = 400
    grade = rng.choice(4, n)
    levels = ["A", "B", "C", "D"]
    frame = pd.DataFrame({"grade": pd.Categorical.from_codes(grade, levels, ordered=True),
                          "ivh": rng.uniform(size=n) < np.array([.2, .3, .5, .7])[grade]})
    schema = {"grade": ColSpec("grade", "ordinal", ordered_levels=levels), "ivh": ColSpec("ivh", "binary")}
    monkeypatch.setattr(models, "EDA_PREDICTORS", [EDA.PREDICTOR("ivh", positive_class=True)])
    engine = EDA(SimpleNamespace(df_postderivation=frame, schema_derived=schema), target="grade", positive_class=None)
    engine.run()
    return engine


def test_splits_are_each_step_plus_the_first_group_against_the_rest(eda, monkeypatch):
    assert [s["label"] for s in eda.splits] == [
        "moderate or severe vs mild", "severe vs mild or moderate", "mild vs moderate or severe"]
    four = _four_level_eda(monkeypatch)
    assert [s["label"] for s in four.splits] == ["B, C or D vs A", "C or D vs A or B", "D vs A, B or C", "A vs B, C or D"]


def test_each_split_equals_a_yes_no_eda_on_that_split(eda, monkeypatch):
    from library_of_stones import models
    split = eda.splits[1]                                                   # severe vs mild or moderate
    frame = eda.df_preeda.assign(severe=eda.df_preeda.grade.isin(split["positive"]))
    schema = {**eda.schema, "severe": ColSpec("severe", "binary")}
    monkeypatch.setattr(models, "EDA_PREDICTORS", [EDA.PREDICTOR("ivh", positive_class=True)])
    plain = EDA(SimpleNamespace(df_postderivation=frame.drop(columns="grade"), schema_derived=schema),
                target="severe", positive_class=True)
    plain.run()
    got = split["eda"].results.set_index("predictor").loc["ivh"]
    want = plain.results.set_index("predictor").loc["ivh"]
    for key in ("TP", "FP", "FN", "TN", "lr_pos", "lr_neg", "sensitivity"):
        assert got[key] == pytest.approx(want[key])


def test_the_lr_graph_has_a_row_per_split_named_in_words(eda, monkeypatch):
    from heavy_machinery.design import YlivertainenPlotStyle
    fig, title, legend = YlivertainenPlotStyle().plot_lr_forest(eda)
    assert len(fig.axes) == 2 * len(eda.splits)                             # LR+ and LR− for each split
    for split in eda.splits:
        assert split["label"] in legend
    labels = " ".join(t.get_text() for ax in fig.axes for t in ax.texts)
    assert "moderate or severe vs mild" in labels                            # the split is named on its row
    four = _four_level_eda(monkeypatch)
    fig4, _, _ = YlivertainenPlotStyle().plot_lr_forest(four)
    assert len(fig4.axes) == 8
