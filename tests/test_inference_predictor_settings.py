"""Shared predictor definitions must reach fitting, selection and validation."""
from dataclasses import replace
import numpy as np
import pandas as pd
import pytest
from library_of_stones import models
from library_of_stones.end_schema import ColSpec
from heavy_machinery import inferential_multivariate as inf
from heavy_machinery.inferential_multivariate import ModelValidation


@pytest.fixture
def configured(monkeypatch):
    rng = np.random.default_rng(102)
    frame = pd.DataFrame({'outcome': rng.integers(0, 2, 180),
        'value': rng.lognormal(size=180), 'sign': rng.integers(0, 2, 180).astype(bool),
        'location': rng.choice(['a', 'b', 'c'], 180),
        'model_only': rng.integers(0, 2, 180).astype(bool)})
    schema = {c: ColSpec(c, 'continuous' if c == 'value' else 'nominal' if c == 'location' else 'binary') for c in frame}
    settings = [models.PREDICTOR('value', log_transform=True),
        models.PREDICTOR('sign', positive_class=False),
        models.PREDICTOR('location', positive_class='b'),
        models.PREDICTOR('model_only', positive_class=False, skip_eda_and_selection=True)]
    monkeypatch.setattr(models, 'EDA_PREDICTORS', settings)
    return frame, schema, settings


def test_design_obeys_shared_settings(configured):
    frame, schema, _ = configured
    X, mapping, params = inf.YlivertainenInferenceMultivariate._build_design(frame, schema, ['value','sign','location','model_only'])
    logged = np.log1p(frame.value)
    np.testing.assert_allclose(X.value, (logged-logged.mean())/logged.std())
    np.testing.assert_array_equal(X.sign, ~frame.sign)
    np.testing.assert_array_equal(X.location, frame.location.eq('b'))
    np.testing.assert_array_equal(X.model_only, ~frame.model_only)
    assert mapping['location'] == ['location'] and params['value']['log']
    validation, cols = ModelValidation.build_complete_case_frame(frame, schema, list(X), 'outcome', vif_threshold=100)
    pd.testing.assert_frame_equal(validation[cols], X)


def test_log_switch_and_missing_category_values(configured, monkeypatch):
    frame, schema, settings = configured
    monkeypatch.setattr(models, 'EDA_PREDICTORS', [replace(settings[0], log_transform=False), *settings[1:]])
    frame.loc[0,'location'] = None
    X, _, params = inf.YlivertainenInferenceMultivariate._build_design(frame, schema, ['value','location'])
    np.testing.assert_allclose(X.value, (frame.value-frame.value.mean())/frame.value.std())
    assert not params['value']['log'] and np.isnan(X.location.iloc[0])


def test_selection_uses_same_design_and_excludes_model_only(configured):
    frame, schema, settings = configured
    names = [s.name for s in settings]
    X, _, _ = inf.YlivertainenInferenceMultivariate._build_design(frame, schema, names)
    selected = inf.YlivertainenInferenceMultivariate._selection_frame(frame, schema, names)
    pd.testing.assert_frame_equal(selected, X.drop(columns='model_only'))


def test_pooled_labels_preserve_contrasts(configured):
    frame, schema, _ = configured
    names = ['value','sign','location']
    pooled, _ = inf.YlivertainenInferenceMultivariate._fit_multivariable_logistic([frame, frame.copy()], schema, 'outcome', names, vif_threshold=100)
    by_name = pooled.set_index('predictor_col')
    assert by_name.loc['value','z_log']
    assert inf.YlivertainenInferenceMultivariate._predictor_label(pooled.iloc[0]) == 'Value (log scale, per doubling)'
    assert by_name.loc['sign','contrast'] == 'False vs True'
    assert by_name.loc['location','contrast'] == 'b vs all others'


def test_configured_search_receives_encoded_candidates(configured, monkeypatch):
    frame, schema, settings = configured
    from heavy_machinery.inferential_multivariate import VariableSelection
    def select(datasets, y, candidates, **kwargs):
        (data,) = datasets
        assert candidates == ['value', 'sign', 'location']
        assert data.location.eq(frame.location.eq('b')).all()
        assert data.sign.eq(~frame.sign).all()
        expected, _, _ = inf.YlivertainenInferenceMultivariate._build_design(frame, schema, candidates)
        pd.testing.assert_frame_equal(data, expected)
        return ['value', 'sign'], []
    monkeypatch.setattr(VariableSelection, 'select_variables_imputed', select)
    engine = inf.YlivertainenInferenceMultivariate([frame], schema, target='high_stage', resamples=1000)
    engine._select_notebook_models([], [], [s.name for s in settings], 'outcome')


def test_positive_class_flip_changes_coefficient_sign(configured, monkeypatch):
    frame, schema, settings = configured
    negative, _ = inf.YlivertainenInferenceMultivariate._fit_multivariable_logistic([frame], schema, 'outcome', ['sign'])
    monkeypatch.setattr(models, 'EDA_PREDICTORS', [replace(settings[1], positive_class=True)])
    positive, _ = inf.YlivertainenInferenceMultivariate._fit_multivariable_logistic([frame], schema, 'outcome', ['sign'])
    assert negative.coef.iloc[0] == pytest.approx(-positive.coef.iloc[0])
    assert negative['or'].iloc[0] == pytest.approx(1/positive['or'].iloc[0])


def test_saved_contrasts_and_plot_ignore_later_display_settings(configured, monkeypatch, tmp_path):
    frame, schema, settings = configured
    engine = inf.YlivertainenInferenceMultivariate([frame], schema, target='high_stage', resamples=1000)
    engine.output_root = tmp_path
    def calculate(**kwargs):
        result, _ = inf.YlivertainenInferenceMultivariate._fit_multivariable_logistic([frame], schema, 'outcome', ['value','sign','location'])
        result['model_id'] = 'fixture'
        return result
    monkeypatch.setattr(engine, '_calculate', calculate)
    result = engine.run()
    loaded = engine.load()
    pd.testing.assert_frame_equal(result, loaded)
    # Saved label metadata is authoritative even when the current settings change.
    monkeypatch.setattr(models, 'EDA_PREDICTORS', [replace(settings[0], log_transform=False), *settings[1:]])
    from heavy_machinery.design import YlivertainenPlotStyle
    plot = YlivertainenPlotStyle(profile='general').plot_model(engine, model_id='fixture', target='outcome')
    table = engine.model_table('fixture', target='outcome')
    text = ' '.join(t.get_text() for ax in plot.axes for t in [*ax.texts, *ax.get_yticklabels()])
    assert 'log scale, per doubling' in text and 'False vs True' in text and 'b vs all others' in text
    assert set(table.contrast) == {'log scale, per doubling','False vs True','b vs all others'}
    with pytest.raises(ValueError, match='outdated: request'):
        engine.load()
