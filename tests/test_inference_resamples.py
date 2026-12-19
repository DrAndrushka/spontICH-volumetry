import pytest
from heavy_machinery.inferential_multivariate import YlivertainenInferenceMultivariate as Inf
from test_inference_reuse import setup  # noqa: F401  (pytest fixture, used by name)

@pytest.mark.parametrize('value', [0, True, 1.5])
def test_invalid_count(value):
    with pytest.raises(ValueError, match='positive integer'):
        Inf([], {}, resamples=value)

def test_count_reaches_calculation_and_cache(setup, monkeypatch):
    obj, engine, raw = setup
    obj = Inf(obj.imputed_frames, obj.schema, resamples=37, target='high_stage')
    obj.output_root = engine().output_root
    from types import SimpleNamespace
    monkeypatch.setattr(obj, '_select_notebook_models', lambda *a, **k: ([SimpleNamespace(target='high_stage')], ['x']))
    calls = []
    def stage(*args, **kwargs):
        calls.append(kwargs['n_bootstrap'])
        return raw.copy()
    monkeypatch.setattr(obj, '_run_inferential', stage)
    obj.run()
    assert calls == [37]
    other = Inf(obj.imputed_frames, obj.schema, resamples=37, target='high_stage')
    other.output_root = obj.output_root
    other.load()
    other.resamples = 38
    with pytest.raises(ValueError, match='request'):
        other.load()

def test_same_count_reaches_both_validation_stages(setup, monkeypatch):
    obj, _, raw = setup
    from heavy_machinery.inferential_multivariate import ModelValidation, ModelComparison
    # Stop at the second expensive entry point; no bootstrap fitting is needed.
    calls = []
    def validation(frames, schema, variants, **k):
        calls.append(('validation', k['n_bootstrap']))
        return {f'{v.target}/{v.model_id}': dict(bootstrap_resamples=k['n_bootstrap'], failed_bootstraps=[],
                                                 successful_bootstraps=k['n_bootstrap'], metrics=[])
                for v in variants}
    def comparison(*a, **k):
        calls.append(('comparison', k['n_bootstrap']))
        raise RuntimeError('both reached')
    monkeypatch.setattr(ModelValidation, 'validate_model_variants', validation)
    monkeypatch.setattr(ModelComparison, 'run_comparison_stage', comparison)
    import heavy_machinery.inferential_multivariate as module
    cases = raw.assign(n_complete_cases=2, n_outcome_events=1, n_design_columns=1, epv=1.0)
    monkeypatch.setattr(module.YlivertainenInferenceMultivariate, '_summarize_multivariable_cases', staticmethod(lambda *a, **k: cases.copy()))
    pooled = raw.assign(predictor_col='x', coef=.1, se=.2, or_ci_lo=.8, or_ci_hi=1.5)
    import pandas as pd
    vif = pd.DataFrame({'predictor': ['x'], 'vif': [1.0]})
    monkeypatch.setattr(module.YlivertainenInferenceMultivariate, '_fit_multivariable_logistic', staticmethod(lambda *a, **k: (pooled.copy(), vif.copy())))
    with pytest.raises(RuntimeError, match='both reached'):
        Inf._run_inferential(schema=obj.schema, imputed_frames=obj.imputed_frames,
            targets=['high_stage'], predictors=['x'], selection_candidates=['x'],
            output_root=obj.output_root, n_bootstrap=37)
    # Models are validated (and switched to Firth where needed) before the comparison stage reuses them.
    assert calls == [('validation',37), ('comparison',37)]
