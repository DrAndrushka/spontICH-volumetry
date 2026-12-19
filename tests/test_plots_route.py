"""Every graph is drawn by the notebook's `plots` object; the stages only calculate."""
from __future__ import annotations

from heavy_machinery import REPO_ROOT
import matplotlib.figure
from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest

from heavy_machinery.design import YlivertainenPlotStyle

PLOTS = YlivertainenPlotStyle(profile="general")


def _gappy(tmp_path, monkeypatch):
    from heavy_machinery.missingness import YlivertainenMissingness
    df = pd.DataFrame({"a": [1.0, np.nan, 3.0, np.nan], "b": [np.nan, 2.0, 3.0, np.nan], "c": [1, 2, 3, 4]})
    monkeypatch.chdir(tmp_path)
    stage = YlivertainenMissingness(df)
    stage.analyze_missingness()
    return stage


def test_missingness_stage_calculates_but_draws_and_writes_nothing(tmp_path, monkeypatch):
    stage = _gappy(tmp_path, monkeypatch)
    assert not any(isinstance(v, matplotlib.figure.Figure) for v in vars(stage).values())
    assert not list(tmp_path.rglob("*"))


def test_plots_draws_both_missingness_figures(tmp_path, monkeypatch):
    bar, patterns = PLOTS.plot_missingness(_gappy(tmp_path, monkeypatch))
    assert isinstance(bar, matplotlib.figure.Figure) and isinstance(patterns, matplotlib.figure.Figure)
    labels = [t.get_text() for t in bar.axes[0].get_yticklabels()]
    assert set(labels) == {"a", "b"}


def test_inference_no_longer_draws_and_gives_its_table_separately():
    from heavy_machinery.inferential_multivariate import YlivertainenInferenceMultivariate as Inf
    assert not hasattr(Inf, "plot_model") and not hasattr(Inf, "plot_overview")
    obj = Inf([], {}, target='high_stage', resamples=1000)
    with pytest.raises(ValueError, match="load"):
        obj.model_table("one")
    obj.results = pd.DataFrame({"target": ["high_stage"] * 2, "model_id": ["one", "two"], "or": [1.23456, 9.0], "p": [.0500123, .1]})
    table = obj.model_table("one")
    assert len(table) == 1 and table.iloc[0]["or"] == "1.23"


def test_plots_draws_the_forest_plot_from_the_loaded_results(monkeypatch):
    from heavy_machinery.inferential_multivariate import YlivertainenInferenceMultivariate as Inf
    obj = Inf([], {}, target='high_stage', resamples=1000)
    obj.results = pd.DataFrame({"target": ["high_stage"] * 2, "model_id": ["one", "two"], "or": [1.2, 9.0]})
    monkeypatch.setattr(obj, "run", lambda **k: pytest.fail("calculation"))
    seen = {}

    def forest(self, data, *, target, model_id=""):
        seen.update(target=target, model_id=model_id, rows=len(data)); return "figure"
    monkeypatch.setattr(type(PLOTS), "plot_inferential", forest)  # PLOTS' own class: another test may clear the class cache
    assert PLOTS.plot_model(obj, model_id="one") == "figure"
    assert seen == {"target": "high_stage", "model_id": "one", "rows": 2}
    with pytest.raises(ValueError, match="No saved results"):
        PLOTS.plot_model(obj, model_id="missing")


def _fake_mice(tmp_path):
    """A loaded YlivertainenMICE: 2 completed datasets, one measurement and one yes/no finding imputed."""
    from heavy_machinery.mice import YlivertainenMICE
    pre = pd.DataFrame({"size": [1.0, np.nan, 3.0, np.nan, 5.0],
                        "flag": pd.array([True, False, None, True, False], dtype="boolean"),
                        "age": [50.0, 60.0, 70.0, 80.0, 90.0]})
    frames = []
    for k in (1, 2):
        f = pre.copy(); f.loc[[1, 3], "size"] = [10.0 * k, 20.0 * k]; f.loc[2, "flag"] = bool(k % 2); frames.append(f)
    mice = object.__new__(YlivertainenMICE)
    mice.df_premice, mice.imputed_frames, mice.output_root = pre, frames, tmp_path
    mice.missingness = SimpleNamespace(imputation_mask=pre.isna())
    folder = tmp_path / "missingness" / "mice"; folder.mkdir(parents=True)
    rows = [dict(variable=v, iteration=i, imputation=m, statistic=s, value=(np.nan if v == "age" else i + m))
            for v in ("size", "flag", "age") for i in (1, 2, 3) for m in (1, 2) for s in ("mean", "variance")]
    pd.DataFrame(rows).to_csv(folder / "chain_diagnostics.csv", index=False)
    return mice


def test_mice_chains_show_imputed_measurements_and_name_the_yes_no_findings(tmp_path):
    fig, title, legend = PLOTS.plot_mice_chains(_fake_mice(tmp_path))
    titles = sorted(ax.get_title() for ax in fig.axes)
    assert titles == ["Size: mean", "Size: variance"]      # 'age' had nothing imputed; 'flag' is yes/no
    colours = {line.get_color() for ax in fig.axes for line in ax.lines}
    assert colours == {"#7a7a7a"}
    assert "2 chains" in legend and "$" not in title
    assert "few missing values each (Flag 1)" in legend and "not shown" in legend


def test_mice_imputed_compares_observed_with_imputed_cells_only(tmp_path):
    mice = _fake_mice(tmp_path)
    cells = mice.imputed_cells()
    assert sorted(cells) == ["flag", "size"]
    observed, imputed = cells["size"]
    assert sorted(observed) == [1.0, 3.0, 5.0]                          # complete cells only
    assert [sorted(x) for x in imputed] == [[10.0, 20.0], [20.0, 40.0]]  # missing cells only, per dataset
    fig, title, legend = PLOTS.plot_mice_imputed(mice)
    assert len(fig.axes) == 2 and "observed" in legend.lower()


def test_mice_chains_label_a_panel_with_nothing_to_draw(tmp_path):
    mice = _fake_mice(tmp_path)
    path = tmp_path / "missingness" / "mice" / "chain_diagnostics.csv"
    chains = pd.read_csv(path)
    chains.loc[(chains.variable == "size") & (chains.statistic == "variance"), "value"] = np.nan
    chains.to_csv(path, index=False)
    fig, _, _ = PLOTS.plot_mice_chains(mice)
    panel = next(ax for ax in fig.axes if ax.get_title() == "Size: variance")
    assert any("Not defined" in t.get_text() for t in panel.texts)


def test_stage_modules_keep_no_module_level_aliases():
    """Code calls Class._method directly; no second name at the bottom of the file."""
    import pathlib, re
    for module in ("cutpoint", "mice", "inferential_multivariate", "eda"):
        text = pathlib.Path(REPO_ROOT, "heavy_machinery", f"{module}.py").read_text()
        assert not re.findall(r"^\w+ = [A-Z]\w*\.\w+$", text, re.M), module


def test_text_levels_are_not_a_yes_no_finding():
    """A category column's levels are text; the chain plot must not try to read them as numbers."""
    from heavy_machinery.design.missingness.general import _is_yes_no
    assert _is_yes_no([True, False, 1, 0])
    assert not _is_yes_no(["lvo_60_plus", "no_lvo"])


def test_imputed_values_plot_names_category_columns_instead_of_plotting_them(tmp_path):
    """Category levels are text: they get no number panel, and the legend says they are left out."""
    mice = _fake_mice(tmp_path)
    mice.imputed_cells = lambda: {"size": ([1.0, 3.0], [[10.0], [20.0]]),
                                  "stroke_type": (["lvo", "no_lvo"], [["lvo"], ["no_lvo"]])}
    fig, _, legend = PLOTS.plot_mice_imputed(mice)
    assert [ax.get_ylabel() for ax in fig.axes] == ["Size"]
    assert "Stroke type" in legend


def test_missingness_plot_says_when_there_is_nothing_missing():
    """Complete data (RPE) is a valid study: a note in place of the bars, no pattern grid."""
    from heavy_machinery.missingness import YlivertainenMissingness
    missingness = YlivertainenMissingness(pd.DataFrame({"age": [50.0, 60.0, 70.0]}))
    missingness.analyze_missingness()
    bar, patterns = PLOTS.plot_missingness(missingness)
    assert patterns is None
    assert any("No missing values (n = 3)" in t.get_text() for ax in bar.axes for t in ax.texts)
