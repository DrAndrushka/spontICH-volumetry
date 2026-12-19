import numpy as np
import pandas as pd
import pytest
from types import SimpleNamespace
from heavy_machinery.eda import YlivertainenEDA as EDA
from heavy_machinery.design import YlivertainenPlotStyle
from library_of_stones.end_schema import ColSpec

@pytest.fixture
def engine(monkeypatch,tmp_path):
    from library_of_stones import models
    rng=np.random.default_rng(82)
    n=160
    x=rng.lognormal(1,.7,n)
    frame=pd.DataFrame({'target':rng.random(n)<1/(1+np.exp(-(np.log1p(x)-1.4))),
        'value':x,'count':rng.integers(1,6,n),'binary':rng.random(n)<.4,
        'nominal':rng.choice(['a','b','c'],n),'ordinal':rng.choice(['low','medium','high'],n)})
    schema={k:ColSpec(k,kind,**({'ordered_levels':['low','medium','high']} if k=='ordinal' else {})) for k,kind in [('target','binary'),('value','continuous'),('count','count'),('binary','binary'),('nominal','nominal'),('ordinal','ordinal')]}
    monkeypatch.setattr(models,'EDA_PREDICTORS',[EDA.PREDICTOR('value',log_transform=True),EDA.PREDICTOR('count',log_transform=False),EDA.PREDICTOR('binary',positive_class=False,redundant=True),EDA.PREDICTOR('nominal',positive_class='b'),EDA.PREDICTOR('ordinal',positive_class='high')])
    e=EDA(SimpleNamespace(df_postderivation=frame,schema_derived=schema),target='target',positive_class=True)
    e.run();return e

@pytest.mark.parametrize('name,panels',[('value',3),('count',3),('binary',4),('nominal',4),('ordinal',4)])
def test_layout_and_labels(engine,name,panels):
    fig=YlivertainenPlotStyle().plot_eda(engine,predictor=name)
    fig.draw_without_rendering()
    assert len(fig.axes)==panels
    assert len({round(ax.get_position().y0,3) for ax in fig.axes})==1
    assert all(ax.get_xlabel() and ax.get_ylabel() for ax in fig.axes)
    texts=' '.join(t.get_text() for ax in fig.axes for t in ax.texts)
    assert ('p (unadjusted)' if name=='binary' else 'pHolm') in texts
    if panels==4: assert fig.axes[-1].get_xscale()=='log'
    if name=='ordinal': assert [t.get_text().split('\n')[0] for t in fig.axes[0].get_xticklabels()]==['Low','Medium','High']
    assert 'unadjusted' in fig._ylivertainen_legend['note']

def test_curve_is_same_fit_and_transform(engine):
    d=engine.plot_data['value'];curve=d['probability'];u=np.log1p(d['pair'].x)
    _,fit=EDA._logit_or_ci(d['pair'].y,(u-u.mean())/u.std(ddof=1))
    z=(np.log1p(curve.x)-u.mean())/u.std(ddof=1)
    assert np.allclose(curve.probability,fit.predict(pd.DataFrame({'const':1.,'x':z})))
    row=engine.results.set_index('predictor').loc['value']
    assert row.OR==pytest.approx(np.exp(fit.params['x']*np.log(2)/u.std(ddof=1)))  # the same fit, per doubling
    assert np.all(curve.lower<=curve.probability)
    assert np.all(curve.upper>=curve.probability)

def test_display_does_not_refit(engine,monkeypatch):
    import heavy_machinery.inferential_multivariate as helpers
    def forbidden(*a,**k):raise AssertionError('display refitted model')
    monkeypatch.setattr(helpers.YlivertainenInferenceMultivariate, '_fit_logit_robust', staticmethod(forbidden))
    for name in engine.results.predictor:YlivertainenPlotStyle().plot_eda(engine,predictor=name)

def test_unknown_predictor(engine):
    with pytest.raises(ValueError,match='run EDA'):YlivertainenPlotStyle().plot_eda(engine,predictor='unknown')

@pytest.mark.parametrize('name,value',[('value',1.),('value',np.nan),('binary',True),('nominal','b')])
def test_sparse_predictors_render(engine,name,value):
    engine.df_preeda[name]=value
    engine.run()
    fig=YlivertainenPlotStyle().plot_eda(engine,predictor=name)
    fig.draw_without_rendering()
    assert len(fig.axes)==(3 if name=='value' else 4)


def test_counts_have_no_density_and_plot_does_not_mutate(engine):
    import matplotlib.collections as collections
    before=engine.results.copy(deep=True)
    fig=YlivertainenPlotStyle().plot_eda(engine,predictor='count')
    assert not any(isinstance(c,collections.PolyCollection) for c in fig.axes[0].collections)
    pd.testing.assert_frame_equal(before,engine.results)


def test_counts_draw_back_to_back_shares_per_value(engine):
    from matplotlib.collections import PathCollection
    pair=engine.plot_data['count']['pair']
    left=YlivertainenPlotStyle().plot_eda(engine,predictor='count').axes[0]
    widths={}
    for bar in left.patches:widths.setdefault(bar.get_width()>0,{})[round(bar.get_y()+bar.get_height()/2)]=abs(bar.get_width())
    for group,side in ((0,False),(1,True)):  # outcome 0 to the left, outcome 1 to the right, % within group
        share=pair.loc[pair.y.eq(group),'x'].value_counts(normalize=True)
        assert {v:pytest.approx(widths[side][v]) for v in share.index}==share.to_dict()
    assert not any(isinstance(c,PathCollection) for c in left.collections)  # no dot strip


def test_bars_follow_selected_positive_class(engine):
    row=engine.results.set_index('predictor').loc['binary']
    fig=YlivertainenPlotStyle().plot_eda(engine,predictor='binary')
    assert [b.get_height() for b in fig.axes[0].patches]==pytest.approx([row.FP/row.n_negative,row.TP/row.n_positive])
    assert [b.get_height() for b in fig.axes[1].patches]==pytest.approx([row.FN/(row.FN+row.TN),row.TP/(row.TP+row.FP)])


@pytest.mark.parametrize('name', ['value', 'binary'])
def test_the_p_on_the_graph_follows_the_p_rule(engine, name):
    import re
    fig = YlivertainenPlotStyle().plot_eda(engine, predictor=name)
    texts = ' '.join(t.get_text() for ax in fig.axes for t in ax.texts)
    row = engine.results.set_index('predictor').loc[name]
    p = YlivertainenPlotStyle().fmt_p(row.p_holm if row.in_holm_family else row.p)
    assert re.search(r'(?:pHolm|p \(unadjusted\)) ' + re.escape(p if p[0] in '<>' else f'= {p}'), texts), texts
    assert '= <' not in texts and '= >' not in texts


def test_the_diagnostic_panel_reads_in_percent_like_the_table(engine):
    style = YlivertainenPlotStyle()
    fig = style.plot_eda(engine, predictor='binary')
    fig.draw_without_rendering()
    panel = fig.axes[2]
    assert all(t.get_text().endswith('%') for t in panel.get_xticklabels() if t.get_text())
    row = engine.results.set_index('predictor').loc['binary']
    expected = f'{style.fmt_pct(row.sensitivity)} ({style.fmt_pct(row.sensitivity_lo)}–{style.fmt_pct(row.sensitivity_hi)})'
    assert expected in [t.get_text() for t in panel.texts]


def test_a_bound_p_reads_without_an_equals_sign(engine):
    engine.results.loc[engine.results.predictor.eq('value'), ['p', 'p_holm']] = 1e-5
    fig = YlivertainenPlotStyle().plot_eda(engine, predictor='value')
    texts = ' '.join(t.get_text() for ax in fig.axes for t in ax.texts)
    assert 'pHolm < 0.001' in texts and '= <' not in texts, texts
