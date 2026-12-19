import numpy as np
import pandas as pd
import pytest
from library_of_stones.end_schema import ColSpec
from heavy_machinery.inferential_multivariate import YlivertainenInferenceMultivariate as Inf
from heavy_machinery.inferential_multivariate import ModelComparison
def sample():
    rng = np.random.default_rng(134)
    y = rng.integers(0, 2, 160)
    frame = pd.DataFrame({'event': y, 'diameter': y*.8+rng.normal(size=len(y)),
                          'volume': rng.normal(size=len(y))})
    schema = {c: ColSpec(c, 'binary' if c == 'event' else 'continuous') for c in frame}
    return frame, schema


def test_notebook_selection_accepts_a_new_winner(monkeypatch):
    frame, schema = sample()
    obj = Inf([frame, frame.copy()], schema, resamples=1000)
    variants, _ = obj._select_notebook_models([], [], ['diameter', 'volume'], 'event')
    assert next(v for v in variants if v.model_id == 'top_1_variable').predictors == ('diameter',)


def test_saved_reference_names_the_actual_selected_model(tmp_path, monkeypatch):
    frame, schema = sample()
    variants = [dict(model_id='top_1_variable', predictors=['diameter']),
                dict(model_id='pair', predictors=['diameter', 'volume'])]
    out = ModelComparison.run_comparison_stage(frame, schema, variants, 'event', tmp_path,
        frames=[frame, frame.copy()], candidates=['diameter', 'volume'],
        k_top=2, n_bootstrap=8, selected_model_ids={'top_1_variable'})
    table = out['model_overview'].set_index('model_id')
    assert table.loc['pair', 'reference'] == 'diameter'
    assert table.loc['pair', 'reference_auc_corrected'] == table.loc['top_1_variable', 'auc_corrected']
    saved = pd.read_parquet(tmp_path/'model_overview.parquet')
    assert saved.loc[saved.model_id.eq('pair'), 'reference'].item() == 'diameter'


def test_mismatched_selected_model_is_still_rejected(tmp_path):
    frame, schema = sample()
    with pytest.raises(ValueError, match='selected reference model'):
        ModelComparison.run_comparison_stage(frame, schema,
            [dict(model_id='top_1_variable', predictors=['volume'])], 'event', tmp_path,
            candidates=['diameter', 'volume'], n_bootstrap=2, k_top=2)
