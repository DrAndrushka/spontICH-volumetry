"""Keep scientific validation when retiring the calculator export path."""
import json
from pathlib import Path
import pandas as pd
import pytest
from test_imputed_validation import frames
from library_of_stones.end_schema import ColSpec
from heavy_machinery.inferential_multivariate import ModelValidation
from heavy_machinery.inferential_multivariate import YlivertainenInferenceMultivariate as Inf


@pytest.mark.parametrize('count', [1, 2])
@pytest.mark.parametrize('selected', [False, True])
def test_direct_validation_preserves_reference_metrics(count, selected):
    data = frames()[:count]
    schema = {c: ColSpec(c, 'binary' if c == 'y' else 'continuous') for c in data[0]}
    variants = [Inf.InferentialModelVariant('pair', 'Pair', '', 'y', ('x', 'z'), True)]
    got = ModelValidation.validate_model_variants(data, schema, variants, n_bootstrap=8,
        selection_candidates=['x', 'z'], selected_model_ids={'pair'} if selected else set())['y/pair']
    reference = json.loads((Path(__file__).parent / 'fixtures/validation_reference.json').read_text())[f'{count}_{selected}']
    pd.testing.assert_frame_equal(pd.DataFrame(got['metrics']), pd.DataFrame(reference['metrics']))
    assert got['successful_bootstraps'] == reference['successful_bootstraps']
    if selected:
        assert got['selection_counts'] == reference['selection_counts']
    assert got['n'] == len(data[0])
    assert not any(k.startswith('_') for k in got)


def test_inference_saves_validation_without_calculator_and_reuses_it(tmp_path, monkeypatch):
    data = frames()
    schema = {c: ColSpec(c, 'binary' if c == 'y' else 'continuous') for c in data[0]}
    obj = Inf(data, schema, resamples=8, target='high_stage'); obj.output_root = tmp_path
    pair = Inf.InferentialModelVariant('pair', 'pair', '', 'y', ('x', 'z'))
    monkeypatch.setattr(obj, '_select_notebook_models', lambda *a, **k: ([pair], None))
    with pytest.warns(UserWarning, match='selection_candidates'):
        original = obj.run()
    assert obj.validation_results['y/pair']['imputations'] == 2
    assert (tmp_path / 'inferential/tables/validation_by_model.json').exists()
    assert not list((tmp_path / 'inferential').rglob('*calculator*'))
    assert not (tmp_path / 'inferential/model_artifacts').exists()
    other = Inf(data, schema, resamples=8, target='high_stage'); other.output_root = tmp_path
    monkeypatch.setattr(other, '_run_inferential', lambda *a, **kw: pytest.fail('recalculated'))
    restored = other.load()
    pd.testing.assert_frame_equal(original, restored)
    assert other.validation_results == obj.validation_results
