"""Class interfaces preserve current policy and separate drawing from calculation."""
import numpy as np
import pandas as pd
import pytest
from library_of_stones.end_schema import ColSpec
from heavy_machinery.eda import YlivertainenEDA
from heavy_machinery.inferential_multivariate import YlivertainenInferenceMultivariate


def test_notebook_model_selection_uses_winner(monkeypatch):
    from heavy_machinery.inferential_multivariate import VariableSelection
    frame = pd.DataFrame({'high_stage': [True, False]*5, **{f'x{i}': range(10) for i in range(6)}, 'sex': range(10)})
    schema = {c: ColSpec(c, "binary" if c == "high_stage" else "continuous") for c in frame}
    engine = YlivertainenInferenceMultivariate([frame], schema, resamples=1000)
    selected = [f'x{i}' for i in range(6)]
    def select(frames, y, candidates, **kwargs):
        assert candidates == selected
        assert kwargs['k'] == 6 and kwargs['rho_max'] == .8
        return selected, []
    monkeypatch.setattr(VariableSelection, 'select_variables_imputed', select)
    variants, _ = engine._select_notebook_models([], [], selected, 'high_stage')
    assert variants[0].predictors == ('x0',)
    assert variants[1].predictors == tuple(selected)


def test_eda_cleaning_defaults_match_explicit_calls(tmp_path, monkeypatch):
    engine = _eda_engine(tmp_path, monkeypatch, predictors=[YlivertainenEDA.PREDICTOR('sign')])
    original = engine.df_preeda.copy(deep=True)
    engine.run()
    assert set(engine.results.target) == {'outcome'}
    pd.testing.assert_frame_equal(engine.df_preeda, original)
    from heavy_machinery.design import YlivertainenPlotStyle
    figure = YlivertainenPlotStyle(profile='general').plot_eda(engine,predictor='sign')
    assert len(figure.axes) == 4


def test_eda_log_settings_match_report_and_allow_override(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from library_of_stones import models
    import statsmodels.api as sm
    assert {p.name for p in models.EDA_PREDICTORS if p.log_transform} == {'lesion_volume','halo_volume_cm3','halo_index'}
    rng = np.random.default_rng(71)
    frame = pd.DataFrame({'outcome':rng.integers(0,2,100).astype(bool),'lesion_volume':rng.lognormal(2,1.4,100)})
    schema = {'outcome':ColSpec('outcome','binary'),'lesion_volume':ColSpec('lesion_volume','continuous')}
    cleaning = SimpleNamespace(df_postderivation=frame,schema_derived=schema,derived_dependencies={},derivation_columns={'eda':set()},hidden_sources=set())
    effects=[]
    for flag in (True,False):
        monkeypatch.setattr(models,'EDA_PREDICTORS',[YlivertainenEDA.PREDICTOR('lesion_volume',log_transform=flag)])
        engine=YlivertainenEDA(cleaning,target='outcome',positive_class=True)
        engine.run()
        u=np.log1p(frame.lesion_volume) if flag else frame.lesion_volume
        z=(u-u.mean())/u.std(ddof=1)
        fitted=sm.Logit(frame.outcome.astype(float),sm.add_constant(z)).fit(disp=False)
        # The same fit, shown per doubling of 1 + volume when logged, per SD when not.
        per_unit = np.log(2) / u.std(ddof=1) if flag else 1.0
        assert engine.results.iloc[0].OR == pytest.approx(np.exp(fitted.params['lesion_volume'] * per_unit))
        effects.append(engine.results.iloc[0].OR)
    assert effects[0] != effects[1]


def _eda_engine(tmp_path, monkeypatch, *, predictors):
    from types import SimpleNamespace
    from library_of_stones import models
    frame=pd.DataFrame({'outcome':[True]*10+[False]*10,'sign':[True]*8+[False]*2+[True]*3+[False]*7})
    schema={n:ColSpec(n,'binary') for n in frame}
    cleaning=SimpleNamespace(df_postderivation=frame,schema_derived=schema,derived_dependencies={},derivation_columns={'eda':set()},hidden_sources=set())
    monkeypatch.setattr(models,'EDA_PREDICTORS',predictors)
    return YlivertainenEDA(cleaning,target='outcome',positive_class=True)
