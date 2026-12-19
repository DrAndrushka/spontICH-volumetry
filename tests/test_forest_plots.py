"""Banded forest look on the general profile: the LR+/LR− forest and the model OR forest."""
import pandas as pd
import pytest
from matplotlib.colors import to_rgb
from heavy_machinery.design import YlivertainenPlotStyle
from heavy_machinery.design.general import ProfileStyle
from tests.test_eda_plots import engine  # noqa: F401  (fixture)

OAT = to_rgb(ProfileStyle.ROLES[3])


def banded_rows(ax):
    """Row labels, top to bottom, and the set of labels that sit on an oat band."""
    ticks = sorted(zip(ax.get_yticks(), (t.get_text() for t in ax.get_yticklabels())), reverse=True)
    bands = {round(p.get_y() + p.get_height() / 2) for p in ax.patches if to_rgb(p.get_facecolor()) == OAT}
    return [label for _, label in ticks], {label for y, label in ticks if round(y) in bands}


def column(ax, header):
    """Texts of the column under ``header``, keyed by row label."""
    head = next(t for t in ax.texts if t.get_text() == header)
    by_y = {round(y): label for y, label in zip(ax.get_yticks(), (t.get_text() for t in ax.get_yticklabels()))}
    return {by_y[round(t.get_position()[1])]: t.get_text() for t in ax.texts
            if t is not head and t.get_position()[0] == head.get_position()[0] and round(t.get_position()[1]) in by_y}


def rows(ax, headers):
    """Each row top to bottom: its label and the text under each header ('' where empty)."""
    xs = [next(t for t in ax.texts if t.get_text() == h).get_position()[0] for h in headers]
    out = []
    for y, label in sorted(zip(ax.get_yticks(), (t.get_text() for t in ax.get_yticklabels())), reverse=True):
        cells = {round(t.get_position()[0], 3): t.get_text() for t in ax.texts if round(t.get_position()[1], 3) == round(y, 3)}
        out.append((label, *[cells.get(round(x, 3), "") for x in xs]))
    return out


def test_association_forest_one_row_per_predictor_on_its_declared_scale(engine):  # noqa: F811
    fig, title, legend = YlivertainenPlotStyle(profile="general").plot_association(engine)
    ax = fig.axes[0]
    assert not fig.texts and not ax.get_title() and title and legend         # title/legend never drawn
    assert ax.get_xscale() == "log"
    table = rows(ax, ["OR (95% CI)", "Raw P", "Holm P"])
    labels = [r[0] for r in table]
    assert len(labels) == 3 + 2                                                # 3 signs + 2 measurements, one row each
    r = engine.results.set_index("predictor")
    fmt = engine._display_number
    for res in engine.results.itertuples():
        if res.predictor in ("value", "count"):
            row = next(t for t in table if t[0] == engine._feature_label(res))
            assert row[2:] == (fmt(res.p, p_value=True), fmt(res.p_holm, p_value=True))
    assert any(label.startswith("Value (") and "log scale, per doubling" in label for label in labels)
    outside = next(row for row in table if row[0].endswith("†"))
    assert outside[3] == "–" and outside[2] == fmt(r.loc["binary", "p"], p_value=True)
    assert "4 tests" in legend and "†" in legend                               # 2 signs + 2 measurements, one test each


def test_association_table_is_the_graph_row_for_row(engine):  # noqa: F811
    style = YlivertainenPlotStyle(profile="general")
    fig, _, _ = style.plot_association(engine)
    drawn = rows(fig.axes[0], ["OR (95% CI)", "Raw P", "Holm P"])
    table = style.table_association(engine)
    assert list(table.columns) == ["Predictor", "OR (95% CI)", "Raw P", "Holm P"]
    assert [tuple(r) for r in table.itertuples(index=False)] == drawn


@pytest.fixture
def lr_engine(engine):  # noqa: F811
    r = engine.results.set_index("predictor")
    r.loc["nominal", "p_holm"], r.loc["ordinal", "p_holm"], r.loc["binary", "p"] = .01, .5, .03
    engine.results = r.reset_index()
    return engine


def test_lr_forest_layout(lr_engine):
    fig, title, legend = YlivertainenPlotStyle(profile="general").plot_lr_forest(lr_engine)
    assert isinstance(title, str) and title and isinstance(legend, str) and legend
    assert not fig.texts and all(not ax.get_title() for ax in fig.axes)       # title/legend never drawn
    assert len(fig.axes) == 2 and all(ax.get_xscale() == "log" for ax in fig.axes)
    for ax in fig.axes:
        labels, banded = banded_rows(ax)
        assert len(labels) == 3                                               # continuous/count left out
        assert banded == {"Nominal: B", "Binary: False"}                      # p < .05 (Holm, or raw if redundant)
        assert set(labels[:2]) == banded                                       # significant first
        assert any(t.get_text() == "pHolm" for t in ax.texts)
        assert "95% CIs are unadjusted" in legend


@pytest.mark.parametrize("panel,key", [(0, "lr_pos"), (1, "lr_neg")])
def test_lr_forest_sorts_each_panel_by_its_own_lr(lr_engine, panel, key):
    fig, _, _ = YlivertainenPlotStyle(profile="general").plot_lr_forest(lr_engine)
    labels, banded = banded_rows(fig.axes[panel])
    r = lr_engine.results.set_index("predictor")
    value = {"Nominal: B": r.loc["nominal", key], "Binary: False": r.loc["binary", key], "Ordinal: High": r.loc["ordinal", key]}
    significant = [value[x] for x in labels if x in banded]
    assert significant == sorted(significant, reverse=True)


def test_lr_forest_p_column_matches_results(lr_engine):
    fig, _, legend = YlivertainenPlotStyle(profile="general").plot_lr_forest(lr_engine)
    for ax in fig.axes:
        p = column(ax, "pHolm")
        assert p == {"Nominal: B": "0.01", "Ordinal: High": "0.50", "Binary: False": "0.03†"}
    assert "†" in legend


def test_lr_forest_does_not_refit_or_mutate(lr_engine, monkeypatch):
    import heavy_machinery.inferential_multivariate as helpers
    monkeypatch.setattr(helpers.YlivertainenInferenceMultivariate, "_fit_logit_robust",
                        staticmethod(lambda *a, **k: pytest.fail("display refitted model")))
    before = lr_engine.results.copy(deep=True)
    YlivertainenPlotStyle(profile="general").plot_lr_forest(lr_engine)
    pd.testing.assert_frame_equal(before, lr_engine.results)


@pytest.fixture
def model_rows():
    return pd.DataFrame({
        "target": "high_stage", "model_id": "m", "predictor_col": ["alpha", "beta", "gamma", "delta"],
        "or": [3.0, 1.2, 0.4, 2.0], "or_ci_lo": [1.5, 0.8, 0.2, 0.9], "or_ci_hi": [6.0, 1.8, 0.8, 4.4],
        "p": [.0005, .4, .01, .08], "contrast": ""})


def test_model_forest_banded_on_general(model_rows):
    fig = YlivertainenPlotStyle(profile="general").plot_inferential(model_rows, target="high_stage", model_id="m")
    labels, banded = banded_rows(fig.axes[0])
    assert banded == {"Alpha", "Gamma"}                                       # CI excludes 1
    assert labels == ["Alpha", "Gamma", "Delta", "Beta"]                      # significant first, then OR descending
    assert column(fig.axes[0], "p") == {"Alpha": "< 0.001", "Beta": "0.40", "Gamma": "0.01", "Delta": "0.08"}
