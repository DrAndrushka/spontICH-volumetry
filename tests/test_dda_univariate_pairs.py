from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest
from heavy_machinery.dda import YlivertainenDDA
from heavy_machinery.design import YlivertainenPlotStyle
from library_of_stones.end_schema import ColSpec

def analysis(values, kind, **kwargs):
    return YlivertainenDDA(SimpleNamespace(
        df_postderivation=pd.DataFrame({'x': values}),
        schema_derived={'x': ColSpec('x', kind, **kwargs)},
        derived_dependencies={}, derivation_columns={'dda': []}, hidden_sources=[]))

@pytest.mark.parametrize('kind,values', [
    ('continuous', [1., 2., 2., 4., np.nan, np.inf]),
    ('count', [1, 2, 2, 4, None]),
    ('timedelta', pd.to_timedelta(['1D', '2D', '2D', '4D', None])),
    ('datetime', pd.to_datetime(['2020-01-01','2020-01-02','2020-01-02','2020-01-04',None])),
])
def test_numeric_pairs_and_cumulative_counts(kind, values):
    fig = YlivertainenPlotStyle().plot_univariate(analysis(values, kind), 'x', bins=3)
    assert len(fig.axes) == 2
    assert fig.axes[0].get_position().x0 < fig.axes[1].get_position().x0
    assert all('n = 4' in ax.get_title() for ax in fig.axes)
    cumulative = fig._dda_cumulative
    assert cumulative['count'].tolist() == [1,3,4]
    assert cumulative.proportion.tolist() == [.25,.75,1.]
    assert (cumulative.ci_low <= cumulative.proportion).all()
    assert (cumulative.ci_high >= cumulative.proportion - 1e-12).all()
    assert not any('missing' in t.get_text().lower() for ax in fig.axes for t in ax.texts)
    fig.draw_without_rendering()

def test_unordered_uses_dots_and_wilson_intervals():
    fig = YlivertainenPlotStyle().plot_univariate(analysis(['B']*4+['A']*6+[None], 'nominal'), 'x')
    assert fig.axes[1].get_title().startswith('Category proportions')
    assert fig._dda_cumulative is None
    data = fig._dda_distribution
    assert data['count'].tolist() == [4,6]
    assert [bar.get_height() for bar in fig.axes[0].patches] == pytest.approx([.4, .6])
    assert fig.axes[0].get_ylabel() == 'Proportion'
    assert all('%' not in t.get_text() for ax in fig.axes for t in ax.texts)
    assert data.ci_low.iloc[0] == pytest.approx(.1681803297)
    assert data.ci_high.iloc[0] == pytest.approx(.6873262303)
    assert len(fig.axes[0].containers) >= 2
    assert fig.axes[1].containers
    fig.draw_without_rendering()

def test_ordinal_preserves_declared_order_and_empty_levels():
    dda = analysis(['high','low','high',None], 'ordinal', ordered_levels=['low','middle','high'])
    fig = YlivertainenPlotStyle().plot_univariate(dda, 'x')
    assert fig._dda_distribution.interval.tolist() == ['low','middle','high']
    assert fig._dda_cumulative['count'].tolist() == [1,1,3]
    fig.draw_without_rendering()

@pytest.mark.parametrize('values', [[2.], [2.,2.,2.]])
def test_constant_violin_falls_back_to_points(values):
    fig = YlivertainenPlotStyle().plot_univariate(analysis(values, 'continuous'), 'x')
    assert fig.axes[0].collections
    assert fig._dda_cumulative.proportion.tolist() == [1.]
    assert fig.axes[1].containers  # CI remains visible for a single unique value.
    fig.draw_without_rendering()

def test_binary_table_has_no_positive_class(tmp_path):
    dda = analysis([True,False,True,None], 'binary')
    dda.output_root = tmp_path
    dda.generate_tables()
    assert 'positive_class' not in dda.tables['binary']
    assert not (tmp_path/'dda').exists()
    assert len(dda._univariate_data('x', 15)) == 4  # distribution, values, cumulative, kind
    fig = YlivertainenPlotStyle().plot_univariate(dda, 'x')
    assert fig._dda_cumulative is None
    assert fig._dda_distribution['count'].sum() == 3
    fig.draw_without_rendering()


def test_date_bin_labels_do_not_overlap():
    values = pd.to_datetime('2020-01-01') + pd.to_timedelta(np.random.default_rng(42).integers(0, 1825, 100), unit='D')
    fig = YlivertainenPlotStyle().plot_univariate(analysis(values, 'datetime'), 'x')
    fig.draw_without_rendering()
    boxes = [text.get_window_extent() for text in fig.axes[0].texts]
    assert all(not a.overlaps(b) for i,a in enumerate(boxes) for b in boxes[i+1:])


@pytest.mark.parametrize('yes,total', [(0,10),(10,10),(1,100),(105,352),(1,3000)])
def test_binary_dot_grid_counts_and_intervals(yes,total):
    dda=analysis([False]*(total-yes)+[True]*yes+[None], 'binary')
    fig=YlivertainenPlotStyle().plot_univariate(dda,'x')
    bars,dots=fig.axes
    assert [p.get_height() for p in bars.patches] == pytest.approx([yes/total,1-yes/total])
    assert len(dots.collections[0].get_offsets()) + len(dots.collections[1].get_offsets()) == 100
    assert abs(len(dots.collections[0].get_offsets())/100 - yes/total) <= .005
    assert fig._dda_distribution['count'].tolist()==[yes,total-yes]
    assert bars.containers[-1].has_yerr
    assert 'rounded' in dots.get_xlabel()
    assert dots.spines['left'].get_visible() and dots.spines['bottom'].get_visible()
    fig.draw_without_rendering()
    assert dots.get_position().x0 - bars.get_position().x1 > .08


@pytest.mark.parametrize('dpi',[110,220])
def test_binary_grid_labels_fit_with_long_class_names(dpi):
    # Preserve the long-class-label clipping regression for the replacement layout.
    dda=analysis([True]*105+[False]*247,'binary')
    dda.df_dda=dda.df_dda.rename(columns={'x':'high_stage'})
    dda.columns=['high_stage']
    dda.schema={'high_stage':ColSpec('high_stage','binary')}
    fig=YlivertainenPlotStyle().plot_univariate(dda,'high_stage')
    fig.set_dpi(dpi)
    fig.draw_without_rendering()
    dots=fig.axes[1]
    assert len(fig.axes)==2
    legend=dots.get_legend()
    box=legend.get_window_extent()
    assert box.x0 >= dots.bbox.x0
    assert box.x1 <= dots.bbox.x1
    bounds=[t.get_window_extent() for t in legend.texts]
    assert not bounds[0].overlaps(bounds[1])
    assert [t.get_text() for t in legend.texts]==['High stage · n=105','Low stage · n=247']
