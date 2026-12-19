import numpy as np
import pandas as pd
import pytest
from heavy_machinery.inferential_multivariate import ModelValidation
from heavy_machinery.inferential_multivariate import VariableSelection
def frames():
    rng = np.random.default_rng(49)
    y = rng.integers(0, 2, 151)
    a = pd.DataFrame({'y': y, 'x': y * .7 + rng.normal(size=len(y)),
                      'z': rng.normal(size=len(y))}, index=np.arange(500, 651))
    b = a.copy()
    b['x'] = y * 1.4 + rng.normal(size=len(y))
    return [a, b]


def validate(data, **kwargs):
    return ModelValidation.validate_imputed_frames(data, 'y', ['x'], n_bootstrap=8, **kwargs)


def test_all_imputations_contribute_and_order_does_not_matter():
    data = frames()
    out = validate(data)
    assert out['imputations'] == 2
    singles = []
    for frame in data:
        ModelValidation.clear_validation_cache()
        singles.append(validate([frame]))
    for metric in out['metrics']:
        sources = [next(m for m in single['metrics'] if m['metric'] == metric['metric']) for single in singles]
        assert metric['apparent'] == pytest.approx(np.mean([m['apparent'] for m in sources]))
        assert metric['optimism_corrected'] == pytest.approx(np.mean([m['optimism_corrected'] for m in sources]))
    reverse = validate(data[::-1])
    for a, b in zip(out['metrics'], reverse['metrics']):
        assert a['optimism_corrected'] == pytest.approx(b['optimism_corrected'])
    changed = [data[0], data[0].copy()]
    assert validate(changed)['metrics'][0]['apparent'] != out['metrics'][0]['apparent']


def test_identical_imputations_reproduce_single_dataset_metrics():
    a = frames()[0]
    out = validate([a, a.copy()])
    ModelValidation.clear_validation_cache()
    single = validate([a])
    for combined, reference in zip(out['metrics'], single['metrics']):
        assert combined['apparent'] == pytest.approx(reference['apparent'])
        assert combined['optimism_corrected'] == pytest.approx(reference['optimism_corrected'])


@pytest.mark.parametrize('change', ['outcome', 'missing'])
def test_imputation_alignment_rejects_mismatches(change):
    data = frames()
    if change == 'outcome': data[1].iloc[0, 0] = 1 - data[1].iloc[0, 0]
    if change == 'missing': data[1].iloc[0, 1] = np.nan
    with pytest.raises(ValueError): validate(data)


def test_shared_selection_uses_later_imputations_and_is_order_invariant():
    data = frames()
    y = data[0].y.to_numpy()
    data[0]['x'] = y
    data[0]['z'] = np.random.default_rng(1).normal(size=len(y))
    data[1]['x'] = np.random.default_rng(2).normal(size=len(y))
    data[1]['z'] = y
    # Two copies of the second imputation outweigh draw one's winner.
    multi = [data[0], data[1], data[1].copy()]
    args = dict(k=1, vif_max=float('inf'))
    picked, audit = VariableSelection.select_variables_imputed(multi, y, ['x', 'z'], **args)
    assert picked == ['z']
    assert VariableSelection.select_variables_imputed(multi[::-1], y, ['x', 'z'], **args)[0] == picked
    assert audit[0]['imputations'] == 3


def test_shared_selection_is_repeated_for_each_patient_draw(monkeypatch):
    data = frames()
    calls = []
    real = VariableSelection.select_variables_imputed
    def record(datasets, y, candidates, **kwargs):
        assert len(datasets) == 2
        assert datasets[0].index.equals(datasets[1].index)
        calls.append(len(y))
        return real(datasets, y, candidates, **kwargs)
    monkeypatch.setattr(VariableSelection, 'select_variables_imputed', record)
    out = validate(data, candidates=['x', 'z'], selection_k=1)
    assert len(calls) == 8
    assert out['selection_resamples'] == 8
    assert sum(out['selection_counts'].values()) == 8


def test_comparison_routes_all_imputations_and_returns_diagnostics(tmp_path):
    from heavy_machinery.inferential_multivariate import ModelComparison
    from library_of_stones.end_schema import ColSpec
    data = frames()
    schema = {c: ColSpec(c, 'binary' if c == 'y' else 'continuous') for c in data[0]}
    out = ModelComparison.run_comparison_stage(data[0], schema,
        [{'model_id': 'pair', 'predictors': ['x', 'z']}], 'y', tmp_path,
        frames=data, candidates=['x', 'z'], n_bootstrap=8, k_top=2, assert_reference=False)
    model = out['validation']['y/pair']
    assert model['imputations'] == 2
    overview = out['model_overview'].iloc[0]
    assert overview.auc_corrected == model['metrics'][0]['optimism_corrected']
    assert '_predictions' not in model


def test_failed_fit_rejects_same_draw_in_every_imputation(monkeypatch):
    data = frames()
    real = ModelValidation._quiet_logit_fit
    calls = [0]
    def fail(y, X, **kwargs):
        # First two calls are apparent models; next two are bootstrap draw zero.
        calls[0] += 1
        if calls[0] == 4:
            raise np.linalg.LinAlgError('synthetic failure in imputation two')
        return real(y, X, **kwargs)
    monkeypatch.setattr(ModelValidation, '_quiet_logit_fit', fail)
    with pytest.warns(UserWarning, match='excluded from all'):
        out = validate(data, calibration=False)
    assert out['resample_ids'] == list(range(1, 8))
    assert out['successful_bootstraps'] == 7
    failure = out['failed_bootstraps'][0]
    assert failure['resample'] == 0
    assert failure['imputation'] == 2
    assert failure['stage'] == 'model_fit'
    assert failure['predictors'] == ['x']
    assert failure['message'] == 'synthetic failure in imputation two'


@pytest.mark.parametrize("count", [1, 2])
def test_validation_and_comparison_share_metrics(tmp_path, count):
    from heavy_machinery.inferential_multivariate import ModelComparison
    from heavy_machinery.inferential_multivariate import YlivertainenInferenceMultivariate as Inf
    from library_of_stones.end_schema import ColSpec
    data = frames()[:count]
    schema = {c: ColSpec(c, 'binary' if c == 'y' else 'continuous') for c in data[0]}
    variants = [Inf.InferentialModelVariant('selected', 'Selected', '', 'y', ('x','z'), True)]
    direct = ModelValidation.validate_model_variants(data, schema, variants, n_bootstrap=8,
        selection_candidates=['x', 'z'], selected_model_ids={'selected'})['y/selected']
    tabs = tmp_path / 'inferential/tables'
    out = ModelComparison.run_comparison_stage(data[0], schema, [dict(model_id='selected', predictors=['x', 'z'])],
        'y', tabs, frames=data, candidates=['x', 'z'], n_bootstrap=8, k_top=2,
        assert_reference=False, selected_model_ids={'selected'})
    assert direct['metrics'][0]['optimism_corrected'] == out['model_overview'].iloc[0].auc_corrected
    assert '_predictions' not in direct


def test_later_imputation_changes_invalidate_validation_memo():
    data = frames()
    original = validate(data)
    data[1]['x'] = np.random.default_rng(832).normal(size=len(data[1]))
    revised = validate(data)
    assert revised['metrics'][0] != original['metrics'][0]


def test_fixed_draws_do_not_repeat_selection(monkeypatch):
    monkeypatch.setattr(VariableSelection, 'select_variables_imputed', lambda *a, **k: pytest.fail('selection ran for fixed model'))
    assert validate(frames())['imputations'] == 2


def test_disagreement_between_imputation_designs_is_reported(monkeypatch):
    data = frames()
    calls = [0]
    def fake(frame, schema, predictors, target, **kwargs):
        calls[0] += 1
        cols = ['x'] if calls[0] == 1 else ['z']
        return frame[[target, *cols]], cols
    monkeypatch.setattr(ModelValidation, 'build_complete_case_frame', fake)
    with pytest.raises(ValueError, match='design differs'):
        ModelValidation.prepare_imputed_validation(data, {}, ['x', 'z'], 'y')


def test_nonconverged_calibration_fit_rejects_draw_across_imputations(monkeypatch):
    real = ModelValidation._quiet_logit_fit
    calls = [0]
    def fail(y, X, **kwargs):
        calls[0] += 1
        fitted = real(y, X, **kwargs)
        # Two apparent fits with slope/intercept checks, then bootstrap fit and slope.
        if calls[0] == 8:
            fitted.mle_retvals['converged'] = False
        return fitted
    monkeypatch.setattr(ModelValidation, '_quiet_logit_fit', fail)
    with pytest.warns(UserWarning, match='excluded from all'):
        out = validate(frames())
    assert out['resample_ids'] == list(range(1, 8))


def test_results_carry_no_report_chart_keys():
    out = validate(frames())
    assert not {'auc_chart', 'interpretation'} & set(out)
    assert 'title' not in out['roc_curves'] and 'title' not in out['decision_curve']
    assert all(set(curve) == {'auc', 'fpr', 'tpr'} for curve in out['roc_curves']['curves'])
    assert not hasattr(ModelValidation, '_APPARENT_COLOR')


def test_one_dataset_goes_through_the_imputed_path():
    from library_of_stones.end_schema import ColSpec
    from heavy_machinery.inferential_multivariate import YlivertainenInferenceMultivariate as Inf
    frame = frames()[0]
    schema = {'y': ColSpec('y', 'binary'), 'x': ColSpec('x', 'continuous'), 'z': ColSpec('z', 'continuous')}
    variant = Inf.InferentialModelVariant('m', 'm', '', 'y', ('x', 'z'))
    out = ModelValidation.validate_model_variants([frame], schema, [variant], n_bootstrap=8)
    assert out['y/m']['imputations'] == 1
    picked, audit = VariableSelection.select_variables_imputed([frame[['x', 'z']]], frame['y'].to_numpy(),
                                                               ['x', 'z'], k=1, rho_max=.8)
    assert picked and all(row['imputations'] == 1 for row in audit)


def test_decision_curve_is_corrected_by_the_same_draws_and_noise_loses_its_net_benefit():
    rng = np.random.default_rng(7)
    noise = pd.DataFrame({'y': (rng.uniform(size=200) < .3).astype(int), **{c: rng.normal(size=200) for c in 'abcdef'}})
    ModelValidation.clear_validation_cache()
    out = ModelValidation.validate_imputed_frames([noise], 'y', list('abcdef'), n_bootstrap=40)
    curve = out['decision_curve']
    apparent, corrected = np.array(curve['model']), np.array(curve['model_corrected'])
    assert len(corrected) == len(curve['thresholds'])
    best_default = np.maximum(np.array(curve['treat_all']), 0)
    near_rate = (np.array(curve['thresholds']) >= .25) & (np.array(curve['thresholds']) <= .40)
    assert (apparent - best_default)[near_rate].mean() > 0          # flattering on its own patients
    assert (corrected - best_default)[near_rate].mean() < (apparent - best_default)[near_rate].mean() / 2
    signal = frames()
    ModelValidation.clear_validation_cache()
    kept = validate(signal)['decision_curve']
    i = kept['thresholds'].index(.5)
    assert kept['model_corrected'][i] > .5 * kept['model'][i] > 0   # a real predictor keeps most of it
