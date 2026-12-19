"""DDA tables and graphs on synthetic data, checked against the original calculations."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from heavy_machinery.dda import YlivertainenDDA
from library_of_stones.end_schema import ColSpec


@pytest.fixture(autouse=True)
def isolated_output(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)


def test_tables_selection_and_no_saved_output():
    frame = pd.DataFrame({
        "id": ["a", "b", "c"], "value": [1., 2., None], "count": [1, 2, 2],
        "category": pd.Categorical(["a", "b", None], categories=["a", "b"], ordered=True),
        "flag": pd.Series([True, False, None], dtype="boolean"),
        "date": pd.to_datetime(["2020-01-01", "2020-01-03", None]),
        "duration": pd.to_timedelta(["1 day", "3 days", None]),
        "source": [1, 2, 3], "model_only": [True, False, True], "dda_derived": [2, 4, 6],
    })
    kinds = ["id", "continuous", "count", "ordinal", "binary", "datetime", "timedelta",
             "continuous", "binary", "continuous"]
    schema = {name: ColSpec(name, kind, keep=name not in {"source", "model_only"}) for name, kind in zip(frame, kinds)}
    dda = YlivertainenDDA(SimpleNamespace(
        df_postderivation=frame, schema_derived=schema,
        derived_dependencies=["model_only", "dda_derived"],
        derivation_columns={"dda": ["dda_derived"]},
        hidden_sources=["source"],
    ))
    dda.generate_tables()
    tables = dda.raw_tables
    assert set(tables) == {"continuous", "categorical", "binary", "datetime", "timedelta"}
    assert list(dda.df_dda) == ["value", "count", "category", "flag", "date", "duration", "dda_derived"]
    assert tables["continuous"].column.tolist() == ["value", "count", "dda_derived"]
    count_row = tables["continuous"].set_index("column").loc["count"]
    assert count_row["kind"] == "count"
    assert count_row["mean"] == pytest.approx(5 / 3)
    assert dda.tables["continuous"].set_index("column").loc["count", "mean"] == "1.67"
    assert schema["count"].kind == "count"
    assert tables["timedelta"].iloc[0]["median"] == 2
    assert tables["timedelta"].iloc[0]["unit"] == "days"
    assert tables["continuous"].iloc[0]["n_missing"] == 1
    assert not Path("OUTPUT_THAT_WORKS").exists()  # DDA writes no files
    assert "source" in frame


@pytest.mark.parametrize("name,series,args", [
    ("_stats_continuous", pd.Series([1., 2., 3., 4., 5., None]), ()),
    ("_stats_categorical", pd.Series(pd.Categorical(["a", "b", "a", None], categories=["a", "b"], ordered=True)), (True,)),
    ("_stats_binary", pd.Series([True, False, True, None], dtype="boolean"), ()),
    ("_stats_datetime", pd.Series(pd.to_datetime(["2020-01-01", "2020-01-03", None])), ()),
])
def test_statistics_match_legacy(name, series, args):
    reference = Path(__file__).parent / "fixtures/dda_statistics.json"
    expected = {key: np.nan if value is None else value
                for key, value in json.loads(reference.read_text())[name].items()}
    if name == "_stats_datetime":
        expected = {key: pd.Timestamp(value) if isinstance(value, str) else value
                    for key, value in expected.items()}
    actual = getattr(YlivertainenDDA, name)(series, *args)
    pd.testing.assert_series_equal(pd.Series(actual), pd.Series(expected))


def test_stats_categorical():
    stats = YlivertainenDDA._stats_categorical(pd.Series(["a", "a", "b"]), ordered=False)
    assert stats["first_mode"] == "a"
    assert pd.isna(stats["median_category"])
    assert pd.isna(stats["second_mode"])
    assert pd.isna(stats["second_mode_pct"])
    assert stats["rarest_pct"] == round(100 / 3, 2)

    stats = YlivertainenDDA._stats_categorical(pd.Series(["a", "a", "a", "b", "c"]), ordered=False)
    assert stats["second_mode"] == "b"
    assert stats["second_mode_pct"] == 20.0
    assert stats["rarest_pct"] == 20.0

    ordinal = pd.Series(pd.Categorical(["a", "b", "a"], categories=["a", "b"],
                                       ordered=True))
    assert YlivertainenDDA._stats_categorical(ordinal, ordered=True)["median_category"] == "a"


def test_run_dda_records_declared_positive_class():
    df = pd.DataFrame({
        "side": ["left", "right", "left", "midline"] * 5,
        "flag": [True, False, True, False] * 5,
    })
    schema = {
        "side": ColSpec("side", "nominal", positive_class="right"),
        "flag": ColSpec("flag", "binary", positive_class=True),
    }
    analysis = YlivertainenDDA(SimpleNamespace(
        df_postderivation=df, schema_derived=schema,
        derived_dependencies={},
        derivation_columns={"dda": []},
        hidden_sources=[],
    ))
    analysis.generate_tables()
    tables = analysis.raw_tables
    cat = tables["categorical"]
    assert cat.loc[cat["column"] == "side", "positive_class"].iloc[0] == "right"
    binary = tables["binary"]
    assert "positive_class" not in binary
    assert "positive_class" not in analysis._column_stats("flag")[1]
    assert schema["flag"].positive_class is True


def test_empty_tables_have_headers():
    dda = YlivertainenDDA(SimpleNamespace(
        df_postderivation=pd.DataFrame(), schema_derived={},
        derived_dependencies={},
        derivation_columns={"dda": []},
        hidden_sources=[],
    ))
    dda.generate_tables()
    tables = dda.tables
    assert set(tables) == {"continuous", "categorical", "binary", "datetime", "timedelta"}
    for name, table in tables.items():
        assert table.empty
        assert len(table.columns) > 0


@pytest.fixture
def distributions():
    frame = pd.DataFrame({"density": [0., 0., 1., 1., 2., 2., None, 4.],
                          "grade": [False, False, True, True, False, True, True, None],
                          "sex": ["F", "M", "F", "M", "F", "M", "F", "M"]})
    schema = {"density": ColSpec("density", "continuous"), "grade": ColSpec("grade", "binary"),
              "sex": ColSpec("sex", "nominal")}
    return YlivertainenDDA(SimpleNamespace(
        df_postderivation=frame, schema_derived=schema,
        derived_dependencies={},
        derivation_columns={"dda": []},
        hidden_sources=[],
    ))


def distribution_sources(plot):
    return [part for _, part in plot._dda_distribution.groupby(['panel', 'group'], sort=False)]


def test_graphs_normalize_within_each_group_and_share_bins(distributions):
    from heavy_machinery.design import YlivertainenPlotStyle
    renderer = YlivertainenPlotStyle()
    plots = [renderer.plot_univariate(distributions, 'density', bins=2),
             renderer.plot_bivariate(distributions, 'density', 'grade', bins=2),
             renderer.plot_trivariate(distributions, 'density', 'grade', 'sex', bins=2)]
    for plot in plots:
        sources = distribution_sources(plot)
        for source in sources:
            assert source.proportion.sum() == pytest.approx(1.)
            assert source['count'].sum() == source.denominator.iloc[0]
            assert source.left.tolist() == sources[0].left.tolist()
        plot.draw_without_rendering()
    assert len(distribution_sources(plots[1])) == 2
    assert len(distribution_sources(plots[2])) == 4
    assert sorted(s.denominator.iloc[0] for s in distribution_sources(plots[2])) == [1, 1, 2, 2]


def test_categorical_graph_and_empty_input(distributions):
    from heavy_machinery.design import YlivertainenPlotStyle
    renderer = YlivertainenPlotStyle()
    plot = renderer.plot_bivariate(distributions, 'sex', 'grade')
    assert all(s.proportion.sum() == pytest.approx(1.) for s in distribution_sources(plot))
    distributions.df_dda['density'] = np.nan
    with pytest.raises(ValueError, match='No complete'):
        renderer.plot_univariate(distributions, 'density')


def test_hover_uses_one_visible_bar_and_decimal_proportions(distributions):
    # Preserve the overlap regression: static figures have no hover boxes at all.
    from matplotlib.figure import Figure
    from heavy_machinery.design import YlivertainenPlotStyle
    fig = YlivertainenPlotStyle().plot_bivariate(distributions, 'density', 'grade', bins=2)
    assert isinstance(fig, Figure)
    fig.draw_without_rendering()
    assert all('%' not in tick.get_text() for tick in fig.axes[1].get_yticklabels())
    assert fig.axes[1].yaxis.get_major_formatter()(0.25) == '0.25'
    assert len(fig.axes[1].lines) == 2
    assert fig.axes[1].lines[0].get_linestyle() != fig.axes[1].lines[1].get_linestyle()


def test_graphs_respect_exclusions_and_group_types(distributions):
    from heavy_machinery.design import YlivertainenPlotStyle
    renderer = YlivertainenPlotStyle()
    with pytest.raises(ValueError, match='DDA'):
        renderer.plot_univariate(distributions, 'unknown')
    with pytest.raises(ValueError, match='categorical'):
        renderer.plot_bivariate(distributions, 'sex', 'density')


def test_notebook_display_has_explicit_height(distributions):
    # The former clipped-frame regression now checks full static panel sizing.
    from heavy_machinery.design import YlivertainenPlotStyle
    renderer = YlivertainenPlotStyle()
    plot = renderer.plot_univariate(distributions, 'density')
    assert plot.get_figheight() == pytest.approx(3.4)
    distributions.df_dda = pd.concat([
        distributions.df_dda.assign(sex=label) for label in ['A', 'B', 'C']
    ], ignore_index=True)
    grid = renderer.plot_trivariate(distributions, 'density', 'grade', 'sex')
    assert grid.get_figheight() == pytest.approx(4.2)
    assert sum(ax.get_visible() for ax in grid.axes) == 3
    grid.draw_without_rendering()


def test_restored_distribution_layout_and_theme_isolation():
    import matplotlib as mpl
    from heavy_machinery.design import YlivertainenPlotStyle
    values = np.random.default_rng(7).lognormal(-.2, .25, 150)
    frame = pd.DataFrame({"density": values})
    analysis = YlivertainenDDA(SimpleNamespace(
        df_postderivation=frame, schema_derived={"density": ColSpec("density", "continuous")},
        derived_dependencies={},
        derivation_columns={"dda": []},
        hidden_sources=[],
    ))
    with mpl.rc_context({"axes.facecolor": "black", "text.color": "white"}):
        figure = YlivertainenPlotStyle().plot_univariate(analysis, "density")
        assert mpl.rcParams["axes.facecolor"] == "black"
    assert len(figure.axes) == 2
    violin, cumulative = figure.axes
    assert violin.get_ylabel() == "Density"
    assert cumulative.get_xlabel() == "Density"
    assert violin.get_facecolor() == (1., 1., 1., 1.)
    assert cumulative.get_ylabel() == "Cumulative proportion"
    assert cumulative.lines and cumulative.collections  # Step curve and CI band.
    assert len(violin.collections) == 2  # Violin and individual observations.
    assert violin.get_position().x0 < cumulative.get_position().x0
    assert figure._dda_distribution.proportion.sum() == pytest.approx(1.)
    figure.draw_without_rendering()


def test_bivariate_raincloud_bounds_and_group_ecdfs(distributions):
    from heavy_machinery.design import YlivertainenPlotStyle
    from statsmodels.stats.proportion import proportion_confint
    source = distributions.df_dda.copy(deep=True)
    fig = YlivertainenPlotStyle().plot_bivariate(distributions, 'density', 'grade', bins=2)
    assert len(fig.axes) == 2
    left, right = fig.axes
    assert 'raincloud' in left.get_title().lower()
    assert 'Cumulative' in right.get_title()
    complete = source[['density', 'grade']].dropna()
    for cloud in (c for c in left.collections if c.get_gid()):
        group = cloud.get_gid().split(':', 1)[1]
        expected = complete.loc[complete.grade.astype(str).eq(group), 'density']
        vertices = cloud.get_paths()[0].vertices
        assert vertices[:, 1].min() == pytest.approx(expected.min())
        assert vertices[:, 1].max() == pytest.approx(expected.max())
    assert sum(c.get_gid() is not None for c in left.collections) == 2
    for group, data in fig._dda_cumulative.groupby('group', sort=False):
        expected = complete.loc[complete.grade.astype(str).eq(group), 'density'].sort_values()
        assert data['count'].iloc[-1] == len(expected)
        assert data.proportion.iloc[-1] == 1
        lo, hi = proportion_confint(data['count'], len(expected), method='wilson')
        np.testing.assert_allclose(data.ci_low, lo)
        np.testing.assert_allclose(data.ci_high, hi)
    assert 'n=3' in left.get_xticklabels()[0].get_text()
    pd.testing.assert_frame_equal(distributions.df_dda, source)
    fig.draw_without_rendering()


def test_bivariate_raincloud_singletons_constants_and_nonfinite(distributions):
    from heavy_machinery.design import YlivertainenPlotStyle
    distributions.df_dda = pd.DataFrame({'density': [1., 1., 2., np.inf, np.nan],
                                         'grade': [False, False, True, True, False]})
    fig = YlivertainenPlotStyle().plot_bivariate(distributions, 'density', 'grade')
    assert len(fig.axes) == 2
    assert not any(c.get_gid() for c in fig.axes[0].collections)
    assert fig._dda_cumulative.groupby('group')['count'].max().to_dict() == {'False': 2, 'True': 1}
    fig.draw_without_rendering()


def numeric_pair(x, y):
    return YlivertainenDDA(SimpleNamespace(
        df_postderivation=pd.DataFrame({'x': x, 'y': y}),
        schema_derived={name: ColSpec(name, 'continuous') for name in ('x', 'y')},
        derived_dependencies={}, derivation_columns={'dda': []}, hidden_sources=[]))


def test_continuous_pair_scatter_preserves_complete_observations():
    from heavy_machinery.design import YlivertainenPlotStyle
    x = np.r_[np.linspace(0, 3, 30), np.nan, np.inf, 2]
    y = np.r_[np.linspace(0, 3, 30)**2, 1, 2, np.inf]
    dda = numeric_pair(x, y)
    before = dda.df_dda.copy(deep=True)
    fig = YlivertainenPlotStyle().plot_bivariate(dda, 'x', 'y')
    ax = fig.axes[0]
    assert len(fig.axes) == 3
    np.testing.assert_allclose(ax.collections[0].get_offsets(), np.c_[x[:30], y[:30]])
    assert 'n = 30' in ax.get_title()
    assert ax.get_xlabel() and ax.get_ylabel()
    assert len(ax.lines) == 1
    assert '95%' in ax.get_legend().get_texts()[-1].get_text()
    assert ax.lines[0].get_xdata().min() >= 0
    assert ax.lines[0].get_xdata().max() <= 3
    pd.testing.assert_frame_equal(dda.df_dda, before)
    fig.draw_without_rendering()


@pytest.mark.parametrize('x,y', [([1], [2]), ([1]*10, list(range(10))),
                                (list(range(10)), [2]*10)])
def test_continuous_pair_degenerate_inputs(x, y):
    from heavy_machinery.design import YlivertainenPlotStyle
    fig = YlivertainenPlotStyle().plot_bivariate(numeric_pair(x, y), 'x', 'y')
    assert len(fig.axes[0].collections[0].get_offsets()) == len(x)
    fig.draw_without_rendering()


def test_continuous_pair_rejects_empty_or_excluded_columns():
    from heavy_machinery.design import YlivertainenPlotStyle
    plots = YlivertainenPlotStyle()
    dda = numeric_pair([np.inf, np.nan], [1, 2])
    with pytest.raises(ValueError, match='finite'):
        plots.plot_bivariate(dda, 'x', 'y')
    with pytest.raises(ValueError, match='DDA'):
        plots.plot_bivariate(dda, 'x', 'absent')
    with pytest.raises(ValueError, match='different'):
        plots.plot_bivariate(dda, 'x', 'x')


def test_binary_pair_mosaic_areas_and_conditional_intervals():
    from heavy_machinery.design import YlivertainenPlotStyle
    from statsmodels.stats.proportion import proportion_confint
    dda = numeric_pair([1]*3+[0]*7+[1]*2+[0]*3+[None], [1]*10+[0]*5+[1])
    dda.schema = {name: ColSpec(name, 'binary') for name in ('x', 'y')}
    fig = YlivertainenPlotStyle().plot_bivariate(dda, 'x', 'y')
    assert len(fig.axes) == 2
    left, right = fig.axes
    assert [p.get_height() for p in left.patches] == pytest.approx([.3, .4])
    areas = [p.get_width()*p.get_height() for p in right.patches]
    assert areas == pytest.approx(np.array([3, 7, 2, 3])/15)
    table = fig._dda_binary
    assert table.denominator.tolist() == [10,5]
    lo,hi = proportion_confint([3,2],[10,5],method='wilson')
    np.testing.assert_allclose(table.ci_low,lo)
    np.testing.assert_allclose(table.ci_high,hi)
    assert 'n = 15' in left.get_title()
    fig.draw_without_rendering()


def test_binary_pair_absent_class_does_not_invent_observations():
    from heavy_machinery.design import YlivertainenPlotStyle
    dda = numeric_pair([1]*5,[0]*5)
    dda.schema = {name: ColSpec(name, 'binary') for name in ('x', 'y')}
    fig = YlivertainenPlotStyle().plot_bivariate(dda, 'x', 'y')
    assert len(fig.axes) == 2
    assert fig._dda_binary.denominator.tolist() == [0,5]
    assert np.isnan(fig._dda_binary.proportion.iloc[0])
    assert len(fig.axes[1].patches) == 1
    rectangle = fig.axes[1].patches[0]
    assert rectangle.get_width()*rectangle.get_height() == 1
    fig.draw_without_rendering()


def test_numeric_three_panels_use_same_pairs_and_observed_bin_summaries():
    from heavy_machinery.design import YlivertainenPlotStyle
    from heavy_machinery.design.general import lowess_curve
    xs = np.repeat(np.arange(10, dtype=float), 3)
    ys = xs**2 + np.tile([-1., 0., 1.], 10)
    fig = YlivertainenPlotStyle().plot_bivariate(numeric_pair(xs, ys), 'x', 'y')
    assert len(fig.axes) == 3
    scatter, residual, summary = fig.axes
    tx, ty = lowess_curve(xs, ys)
    expected = ys - np.interp(xs, tx, ty)
    np.testing.assert_allclose(residual.collections[0].get_offsets(), np.c_[xs, expected])
    bins = fig._dda_bin_summary
    assert bins['n'].sum() == len(xs)
    for _, row in bins.iterrows():
        mask = (xs >= row.x_low) & (xs <= row.x_high)
        assert mask.sum() == row['n']
        assert row.y_median == np.median(ys[mask])
        assert row.y_q1 == np.quantile(ys[mask], .25)
        assert row.y_q3 == np.quantile(ys[mask], .75)
        assert row.ci_low <= row.ci_high
    assert scatter.get_position().x0 < residual.get_position().x0
    assert residual.get_position().x0 < summary.get_position().x0
    assert residual.get_position().y0 == pytest.approx(summary.get_position().y0)
    assert all('n = 30' in ax.get_title() for ax in fig.axes)
    fig.draw_without_rendering()


def test_numeric_three_panels_do_not_split_ties_or_invent_sparse_trend():
    from heavy_machinery.design import YlivertainenPlotStyle
    fig = YlivertainenPlotStyle().plot_bivariate(numeric_pair([1]*10, range(10)), 'x', 'y')
    assert len(fig._dda_bin_summary) == 1
    assert fig._dda_bin_summary['n'].iloc[0] == 10
    assert fig._dda_residuals is None
    assert not fig.axes[1].collections
    single = YlivertainenPlotStyle().plot_bivariate(numeric_pair([1], [2]), 'x', 'y')
    assert np.isnan(single._dda_bin_summary.ci_low.iloc[0])
    single.draw_without_rendering()


def test_trivariate_raincloud_medians_and_sparse_groups(distributions):
    from heavy_machinery.design import YlivertainenPlotStyle
    original = distributions.df_dda.copy(deep=True)
    fig = YlivertainenPlotStyle().plot_trivariate(distributions, 'density', 'grade', 'sex')
    summary = fig._dda_medians
    assert summary.n.sum() == 6
    assert len(fig.axes) == 3
    for _, part in fig._dda_cumulative.groupby(["panel", "group"]):
        assert part.proportion.iloc[-1] == 1
        assert part["count"].iloc[-1] == part.denominator.iloc[-1]
    for row in summary.itertuples():
        values = original.loc[original.sex.eq(row.panel) & original.grade.eq(row.group), 'density'].dropna()
        assert row.n == len(values)
        assert row.median == np.median(values)
        if len(values) == 1:
            assert np.isnan(row.ci_low) and np.isnan(row.ci_high)
        else:
            assert values.min() <= row.ci_low <= row.ci_high <= values.max()
    for artist in fig.axes[0].collections:
        if (artist.get_gid() or '').startswith('raincloud:'):
            _, panel, group = artist.get_gid().split(':')
            values = original.loc[original.sex.eq(panel) & original.grade.eq(group == 'True'), 'density'].dropna()
            vertices = artist.get_paths()[0].vertices[:, 1]
            assert vertices.min() >= values.min()
            assert vertices.max() <= values.max()
    fig.draw_without_rendering()
    assert fig.axes[0].get_position().x1 < fig.axes[1].get_position().x0
    assert fig.axes[1].get_position().x1 < fig.axes[2].get_position().x0
    pd.testing.assert_frame_equal(original, distributions.df_dda)
    distributions.df_dda = original.loc[~(original.sex.eq('F') & original.grade.eq(True))].copy()
    sparse = YlivertainenPlotStyle().plot_trivariate(distributions, 'density', 'grade', 'sex')
    assert len(sparse._dda_medians) == 3
    sparse.draw_without_rendering()

@pytest.mark.parametrize('kinds', [('continuous','continuous','binary'), ('continuous','continuous','continuous'), ('binary','nominal','binary'), ('nominal','nominal','binary')])
def test_remaining_trivariate_combinations(kinds):
    from heavy_machinery.design import YlivertainenPlotStyle
    rng = np.random.default_rng(90)
    frame = pd.DataFrame({name: (rng.normal(size=60) if kind == 'continuous' else
                                 rng.choice([False, True], 60) if kind == 'binary' else
                                 rng.choice(['A','B','C'], 60)) for name,kind in zip(['x','y','z'], kinds)})
    dda = YlivertainenDDA(SimpleNamespace(df_postderivation=frame,
        schema_derived={name: ColSpec(name,kind) for name,kind in zip(frame,kinds)},
        derived_dependencies={}, derivation_columns={'dda':[]}, hidden_sources=[]))
    before = dda.df_dda.copy(deep=True)
    fig = YlivertainenPlotStyle().plot_trivariate(dda,'x','y','z')
    assert len(fig._dda_main_axes) == 2
    if kinds[1] == 'continuous':
        assert fig._dda_summary.n.sum() == 60
        assert len(fig._dda_pairs) == 60
        if kinds[2] == 'binary':
            edges = np.unique(np.quantile(before.x, np.linspace(0,1,5)))
            assignments = np.searchsorted(edges[1:-1], before.x, side='right')
            for row in fig._dda_summary.itertuples():
                values = before.loc[before.z.eq(row.group) & (assignments == row.bin), 'y']
                assert row.n == len(values)
                assert row.median == np.median(values)
                assert values.min() <= row.ci_low <= row.ci_high <= values.max()
        else:
            xe = np.histogram_bin_edges(before.x, bins=4)
            ye = np.histogram_bin_edges(before.y, bins=4)
            xb = np.searchsorted(xe[1:-1], before.x)
            yb = np.searchsorted(ye[1:-1], before.y)
            for row in fig._dda_summary.itertuples():
                values = before.loc[(xb == row.x_bin) & (yb == row.y_bin), 'z']
                assert row.n == len(values)
                assert row.median == np.median(values)
    else:
        assert fig._dda_summary['count'].sum() == 60
        assert fig._dda_summary.groupby(['panel','group']).proportion.sum().eq(1).all()
    fig.draw_without_rendering()
    pd.testing.assert_frame_equal(before, dda.df_dda)
    # Input roles are selected by kind; categorical-first ordering must also work.
    reordered = YlivertainenPlotStyle().plot_trivariate(dda,'z','x','y')
    reordered.draw_without_rendering()
    # Complete-case filtering applies to every numerical dimension.
    if kinds[0] == 'continuous':
        extra = before.iloc[:2].copy()
        extra.iloc[0, 0] = np.inf
        extra.iloc[1, 1] = np.nan
        dda.df_dda = pd.concat([before, extra], ignore_index=True)
        filtered = YlivertainenPlotStyle().plot_trivariate(dda,'x','y','z')
        assert len(filtered._dda_pairs) == 60
    # Constant and singleton numeric groups must remain drawable.
    dda.df_dda = before.iloc[:1].copy()
    sparse = YlivertainenPlotStyle().plot_trivariate(dda,'x','y','z')
    sparse.draw_without_rendering()


def test_binary_axes_identify_measured_variable():
    from heavy_machinery.design import YlivertainenPlotStyle
    dda = numeric_pair([1,1,0,1], [1,0,1,0])
    dda.df_dda.columns = ['sign_n','sign_m']
    dda.schema = {name: ColSpec(name,'binary') for name in dda.df_dda}
    dda.columns = list(dda.df_dda)
    fig = YlivertainenPlotStyle().plot_bivariate(dda,*dda.columns)
    assert fig.axes[0].get_ylabel() == 'Proportion with Sign N'
    assert 'Sign M' in fig.axes[0].get_xlabel()
    assert 'Sign N' in fig.axes[1].get_ylabel()
    assert all('Sign M' in tick.get_text() for tick in fig.axes[0].get_xticklabels())


@pytest.mark.parametrize('binary', [True, False])
def test_bivariate_multicategory_proportions_and_mosaic(binary):
    from heavy_machinery.design import YlivertainenPlotStyle
    rng = np.random.default_rng(55)
    frame = pd.DataFrame({'feature':rng.choice([True,False] if binary else ['Smooth','Lobulated','Irregular'],80),
                          'location':rng.choice(['A','B','C'],80)})
    dda=YlivertainenDDA(SimpleNamespace(df_postderivation=frame,
        schema_derived={'feature':ColSpec('feature','binary' if binary else 'nominal'),
                        'location':ColSpec('location','nominal')},
        derived_dependencies={},derivation_columns={'dda':[]},hidden_sources=[]))
    fig=YlivertainenPlotStyle().plot_bivariate(dda,'feature','location')
    assert len(fig.axes)==2
    summary=fig._dda_summary
    assert summary['count'].sum()==80
    assert sum(p.get_width()*p.get_height() for p in fig.axes[1].patches)==pytest.approx(1)
    for row in summary.itertuples():
        values=frame.loc[frame.location.eq(row.group),'feature']
        assert row.proportion==pytest.approx(values.eq(row.level).mean())
    assert len(fig.axes[0].patches)==(3 if binary else 9)
    fig.draw_without_rendering()
    if binary:
        reverse=YlivertainenPlotStyle().plot_bivariate(dda,'location','feature')
        assert reverse._dda_summary.equals(summary)
    dda.df_dda=frame.iloc[:1].copy()
    YlivertainenPlotStyle().plot_bivariate(dda,'feature','location').draw_without_rendering()


def test_continuous_table_has_quartiles_around_the_median():
    s = pd.Series([3., 1., 7., 2., 10., 4., None])
    stats = YlivertainenDDA._stats_continuous(s)
    assert stats["q1"] == pytest.approx(s.quantile(0.25)) and stats["q3"] == pytest.approx(s.quantile(0.75))
    assert stats["q3"] - stats["q1"] == pytest.approx(stats["iqr"])
    keys = list(stats)
    assert keys.index("q1") == keys.index("median") - 1 and keys.index("q3") == keys.index("median") + 1
    assert set(YlivertainenDDA._stats_continuous(pd.Series([], dtype=float))) == set(stats)


def test_relations_table_gives_spearman_for_numbers_and_medians_for_groups():
    rng = np.random.default_rng(0)
    a = rng.normal(size=200)
    frame = pd.DataFrame({"a": a, "same": 2 * a + 1, "noise": rng.normal(size=200),
                          "sex": pd.Categorical(np.where(np.arange(200) % 2, "male", "female"))})
    frame.loc[0, "a"] = np.nan
    schema = {"a": ColSpec("a", "continuous"), "same": ColSpec("same", "continuous"),
              "noise": ColSpec("noise", "continuous"), "sex": ColSpec("sex", "nominal")}
    dda = YlivertainenDDA(SimpleNamespace(df_postderivation=frame, schema_derived=schema))
    table = dda.table_relations(["a", "same"], ["same", "noise", "sex"])
    raw = dda.raw_tables["relations"].set_index(["measurement", "against", "level"])
    same, noise = raw.loc[("a", "same", "")], raw.loc[("a", "noise", "")]
    assert same.rho == pytest.approx(1) and same.n == 199
    assert noise.ci_lo < 0 < noise.ci_hi and noise.ci_lo < noise.rho < noise.ci_hi
    women = frame.loc[frame.sex.eq("female"), "a"]
    assert raw.loc[("a", "sex", "female")].center == pytest.approx(women.median())
    assert raw.loc[("a", "sex", "female")].q1 == pytest.approx(women.quantile(0.25))
    assert ("same", "same", "") not in raw.index                    # a measurement is not related to itself
    assert table.shape == (2, 5) and table.iloc[1, 1] == ""          # measurement, 2 numbers, 2 sex levels
    assert "(" in table.iloc[0, 1] and "n = 199" not in table.iloc[0, 1]


def test_relations_medians_share_one_decimal_count_per_measurement():
    """Supp Table 3: '25.5 (7.67–65)' mixed decimals; each row now keeps one count, trailing zeros included."""
    import re
    frame = pd.DataFrame({"volume": [4.38, 11.29, 28.12, 7.67, 25.5, 65.0, 1.0, 3.0],
                          "index": [0.0, 0.13, 0.85, 0.0, 0.53, 1.39, 0.2, 0.4],
                          "sex": pd.Categorical(["female"] * 3 + ["male"] * 3 + ["female", "male"])})
    schema = {"volume": ColSpec("volume", "continuous"), "index": ColSpec("index", "continuous"),
              "sex": ColSpec("sex", "nominal")}
    dda = YlivertainenDDA(SimpleNamespace(df_postderivation=frame, schema_derived=schema))
    table = dda.table_relations(["volume", "index"], ["sex"])
    for row, decimals in zip(table.itertuples(index=False), (1, 2)):
        numbers = [n for cell in row[1:] for n in re.findall(r"\d+(?:\.\d+)?", cell)]
        assert len(numbers) == 6 and all(len(n.split(".")[1]) == decimals if "." in n else False for n in numbers), numbers


@pytest.mark.parametrize('outcome', [[True, False], ['Home', 'Rehab', 'Died']])
def test_mosaic_narrow_columns_keep_axis_labels_apart(outcome):
    from heavy_machinery.design import YlivertainenPlotStyle
    sizes = {'A': 530, 'B': 40, 'C': 80, 'D': 30, 'E': 610}
    groups = [g for g, n in sizes.items() for _ in range(n)]
    rng = np.random.default_rng(7)
    frame = pd.DataFrame({'outcome': rng.choice(outcome, len(groups)), 'diagnosis': groups})
    dda = YlivertainenDDA(SimpleNamespace(df_postderivation=frame,
        schema_derived={'outcome': ColSpec('outcome', 'binary' if len(outcome) == 2 else 'nominal'), 'diagnosis': ColSpec('diagnosis', 'nominal')},
        derived_dependencies={}, derivation_columns={'dda': []}, hidden_sources=[]))
    fig = YlivertainenPlotStyle().plot_bivariate(dda, 'outcome', 'diagnosis')
    fig.draw_without_rendering()
    boxes = [t.get_window_extent() for t in fig.axes[1].get_xticklabels() if t.get_text()]
    assert len(boxes) == 5
    assert not any(a.overlaps(b) for i, a in enumerate(boxes) for b in boxes[i+1:])


def test_table_scales_suggests_log_from_skew_and_flags_a_mismatch(monkeypatch):
    """The scale is suggested from the distribution only (skewness > 1 → log); the outcome enters
    only the check-only linearity P, on the declared scale."""
    from scipy.stats import skew
    from library_of_stones import models
    from heavy_machinery.eda import YlivertainenEDA
    rng = np.random.default_rng(5)
    n = 200
    frame = pd.DataFrame({"skewed": rng.lognormal(1, 1, n), "normal": rng.normal(50, 10, n),
                          "mismatch": rng.lognormal(0, 1, n), "outcome": rng.integers(0, 2, n).astype(bool)})
    frame.loc[:9, "skewed"] = 0.0
    schema = {c: ColSpec(c, "binary" if c == "outcome" else "continuous") for c in frame}
    monkeypatch.setattr(models, "EDA_PREDICTORS", [
        YlivertainenEDA.PREDICTOR("skewed", log_transform=True), YlivertainenEDA.PREDICTOR("normal", log_transform=False),
        YlivertainenEDA.PREDICTOR("mismatch", log_transform=False)])
    dda = YlivertainenDDA(SimpleNamespace(df_postderivation=frame, schema_derived=schema, derived_dependencies=[],
                                          derivation_columns={"dda": []}, hidden_sources=[]))
    table = dda.table_scales(target="outcome")
    raw = dda.raw_tables["scales"].set_index("measurement")
    assert raw.index.tolist() == ["skewed", "normal", "mismatch"]
    assert raw.loc["skewed", "zeros"] == pytest.approx(10 / n)
    assert raw.loc["skewed", "skew_raw"] == pytest.approx(skew(frame.skewed))
    assert raw.loc["skewed", "skew_log"] == pytest.approx(skew(np.log1p(frame.skewed)))      # zeros: log(1 + x)
    assert raw.loc["mismatch", "skew_log"] == pytest.approx(skew(np.log(frame.mismatch)))    # no zeros: log
    assert raw.suggested.tolist() == ["log", "original", "log"]
    assert raw.declared.tolist() == ["log1p", "original", "original"]
    assert raw.agrees.tolist() == [True, True, False]
    assert raw.linearity_p.between(0, 1).all()
    assert table.columns[-1].startswith("Linearity P") and len(table) == 3
    assert not any(c.startswith("Linearity") for c in dda.table_scales().columns)          # no target, no check
