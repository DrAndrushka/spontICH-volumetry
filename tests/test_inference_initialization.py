from types import SimpleNamespace
import pandas as pd
import pytest
from heavy_machinery.inferential_multivariate import YlivertainenInferenceMultivariate as Inference
from library_of_stones import models


def test_cleaning_schema_and_configured_run(monkeypatch, tmp_path):
    frames = [pd.DataFrame({'high_stage': [True, False]})]
    schema = {'high_stage': object()}
    engine = Inference(frames, cleaning=SimpleNamespace(schema_derived=schema), target='high_stage', resamples=1000)
    engine.output_root = tmp_path
    assert engine.schema == schema and engine.schema is not schema
    assert engine.imputed_frames is frames
    seen = {}
    def select(literature, experimental, candidates, target, k=None):
        # Copies of the declared models with the notebook target filled in.
        assert [v['id'] for v in literature] == [v['id'] for v in models.LITERATURE_MODEL_VARIANTS]
        assert [v['id'] for v in experimental] == [v['id'] for v in models.EXPERIMENTAL_MODEL_VARIANTS]
        assert {v['target'] for v in [*literature, *experimental]} <= {'high_stage'}
        assert candidates == models.MODEL_SELECTION_CANDIDATES
        assert target == 'high_stage'
        return [SimpleNamespace(target=target)], candidates
    monkeypatch.setattr(engine, '_select_notebook_models', select)
    result = pd.DataFrame({'coef': [0.5]})
    def stage(**kwargs):
        seen.update(kwargs)
        assert kwargs['schema'] == schema
        return result
    monkeypatch.setattr(engine, '_run_inferential', stage)
    pd.testing.assert_frame_equal(engine.run(), result)
    pd.testing.assert_frame_equal(engine.results, result)
    assert seen['targets'] == ['high_stage']
    assert seen['imputed_frames'] is frames
    assert 'draw_figures' not in seen


def test_target_comes_from_the_notebook_only(tmp_path):
    # One place for the outcome: the notebook TARGET; models.py names none.
    assert not hasattr(models, 'MODEL_SELECTION_TARGET')
    assert all('target' not in v for v in [*models.LITERATURE_MODEL_VARIANTS, *models.EXPERIMENTAL_MODEL_VARIANTS])
    engine = Inference([pd.DataFrame({'high_stage': [True, False]})],
                       cleaning=SimpleNamespace(schema_derived={'high_stage': object()}), resamples=1000)
    engine.output_root = tmp_path
    with pytest.raises(ValueError, match='target=TARGET'):
        engine.run()


def test_schema_readiness():
    with pytest.raises(ValueError, match='schema'):
        Inference([], cleaning=SimpleNamespace(schema_derived=None), resamples=1000)


def test_positional_cleaning_and_schema_dict():
    schema = {'x': object()}
    obj = Inference([], SimpleNamespace(schema_derived=schema), resamples=1000)
    assert obj.schema == schema and obj.schema is not schema
    assert Inference([], schema, resamples=1000).schema == schema
