from types import SimpleNamespace
from pathlib import Path
import pandas as pd
import pytest
from heavy_machinery.inferential_multivariate import YlivertainenInferenceMultivariate as Inf
from library_of_stones.end_schema import ColSpec

@pytest.fixture
def setup(tmp_path, monkeypatch):
    frame=pd.DataFrame({'high_stage':[True,False], 'x':[1.,2.]})
    schema={c:ColSpec(c,'binary' if c=='high_stage' else 'continuous') for c in frame}
    def engine():
        obj=Inf([frame.copy()], schema, target='high_stage', resamples=1000)
        obj.output_root=tmp_path
        return obj
    obj=engine()
    def select(*a, **k):
        return [SimpleNamespace(target='high_stage')], ['x']
    monkeypatch.setattr(obj,'_select_notebook_models',select)
    raw=pd.DataFrame({'target':['high_stage'], 'model_id':['one'], 'or':[1.23456789], 'p':[.0500123], 'df':[12.0]})
    def stage(*a, **kw):
        folder=Path(kw['output_root'])/'inferential'/'tables'
        folder.mkdir(parents=True)
        (folder/'support.csv').write_text('value\n1.23456789\n')
        return raw.copy()
    monkeypatch.setattr(obj,'_run_inferential',stage)
    return obj,engine,raw

def test_roundtrip_without_calculation(setup,monkeypatch):
    obj,engine,raw=setup
    obj.run()
    other=engine()
    monkeypatch.setattr(other,'_select_notebook_models',lambda *a, **k:pytest.fail('selection ran'))
    monkeypatch.setattr(other,'_run_inferential',lambda *a,**k:pytest.fail('fit ran'))
    loaded=other.load()
    pd.testing.assert_frame_equal(loaded,raw)
    assert other.table.loc[0,'or']=='1.23'
    assert other.table.loc[0,'p']=='0.05001'
    assert other.table.loc[0,'df']=='12'
    assert other.results.loc[0,'or']==1.23456789

def test_changed_data_and_models(setup,monkeypatch):
    obj,engine,_=setup
    obj.run()
    other=engine(); other.imputed_frames[0].loc[0,'x']=9
    with pytest.raises(ValueError,match='data'): other.load()
    changed=engine(); changed.target='other'
    with pytest.raises(ValueError,match='request'): changed.load()

def test_missing_and_corrupt(setup):
    obj,engine,_=setup
    with pytest.raises(FileNotFoundError,match='run'): obj.load()
    obj.run()
    p=Path(obj.output_root)/'inferential'/'tables'/'support.csv'
    p.write_text('corrupt')
    with pytest.raises(ValueError,match='support.csv'): engine().load()

def test_failed_run_preserves_previous(setup,monkeypatch):
    obj,engine,raw=setup
    obj.run()
    root=Path(obj.output_root)/'inferential'
    before={p.relative_to(root):p.read_bytes() for p in root.rglob('*') if p.is_file()}
    monkeypatch.setattr(obj,'_run_inferential',lambda *a,**k:(_ for _ in ()).throw(RuntimeError('failed')))
    with pytest.raises(RuntimeError,match='failed'): obj.run()
    assert before=={p.relative_to(root):p.read_bytes() for p in root.rglob('*') if p.is_file()}
    pd.testing.assert_frame_equal(engine().load(),raw)


def test_formatting_changes_do_not_invalidate_cache(setup, monkeypatch):
    from heavy_machinery.design.general import ProfileStyle
    obj, engine, raw = setup
    obj.run()
    monkeypatch.setattr(ProfileStyle, '_format_display_value', staticmethod(lambda value, **kw: 'new style'))
    other = engine()
    pd.testing.assert_frame_equal(other.load(), raw)
    assert other.table.loc[0, 'or'] == 'new style'


def test_success_keeps_reference_results(setup):
    obj, engine, raw = setup
    root = Path(obj.output_root)
    (root/'inferential').mkdir()
    (root/'inferential'/'reference.tif').write_bytes(b'reference figure')
    obj.run()
    backups = list((root/'inferential_history').glob('*/reference.tif'))
    assert len(backups) == 1 and backups[0].read_bytes() == b'reference figure'
    pd.testing.assert_frame_equal(engine().load(), raw)


def test_history_keeps_only_the_three_newest_runs(setup):
    obj, engine, raw = setup
    root = Path(obj.output_root)
    for i in range(4):
        obj.run()
        (root/'inferential'/'marker.txt').write_text(str(i))
    obj.run()   # fifth run: four backups exist, the oldest is dropped
    kept = sorted((p/'marker.txt').read_text() for p in (root/'inferential_history').iterdir())
    assert kept == ['1', '2', '3']
    pd.testing.assert_frame_equal(engine().load(), raw)


def test_publish_failure_restores_saved_set(setup, monkeypatch):
    obj, engine, raw = setup
    obj.run()
    root = Path(obj.output_root)/'inferential'
    before = (root/'checkpoint.json').read_bytes()
    rename = Path.rename
    def fail_stage(source, target):
        if source.name == 'inferential' and source.parent.name.startswith('.inference-stage-'):
            raise OSError('publish failed')
        return rename(source, target)
    monkeypatch.setattr(Path, 'rename', fail_stage)
    with pytest.raises(OSError, match='publish failed'): obj.run()
    assert (root/'checkpoint.json').read_bytes() == before
    pd.testing.assert_frame_equal(engine().load(), raw)


def test_a_real_selection_audit_survives_parquet():
    """Audit rows mix kept/not-kept, NaN AUCs and an optional VIF; the saved table must hold them all."""
    import numpy as np
    from heavy_machinery.inferential_multivariate import VariableSelection
    rng = np.random.default_rng(123)
    frame = pd.DataFrame({'x': rng.normal(size=40), 'x_twin': 0.0, 'category': ['a', 'b'] * 20})
    frame['x_twin'] = frame['x'] + rng.normal(scale=.01, size=40)
    _, audit = VariableSelection.select_variables_imputed([frame], np.array([0, 1] * 20), list(frame), k=1, vif_max=5)
    table = pd.DataFrame(audit)
    assert any(row['variable'] == 'category' for row in audit)
    import io
    buffer = io.BytesIO(); table.to_parquet(buffer, index=False)
    pd.testing.assert_frame_equal(pd.read_parquet(io.BytesIO(buffer.getvalue())), table)


def test_run_and_load_print_unique_model_ids(setup, capsys):
    obj, engine, raw = setup
    raw.loc[1] = raw.iloc[0]
    raw.loc[2] = raw.iloc[0]
    raw.loc[2, 'model_id'] = 'two'
    obj.run()
    output = capsys.readouterr().out
    assert output.split('Available model IDs:\n')[1].splitlines() == ['one', 'two']
    engine().load()
    output = capsys.readouterr().out
    assert output.split('Available model IDs:\n')[1].splitlines() == ['one', 'two']


def test_support_table_run_load_and_display_without_refitting(setup, monkeypatch):
    obj, engine, raw = setup
    support = pd.DataFrame({'model_id':['one'], 'single_predictor':['x'],
        'additional_terms':[2], 'imputations':[20], 'p':[.0500123], 'status':['Exploratory']})
    original = obj._run_inferential
    def stage(*a, **kwargs):
        result = original(*a, **kwargs)
        folder = Path(kwargs['output_root'])/'inferential'/'tables'
        support.to_parquet(folder/'model_fit_comparison.parquet',index=False)
        return result
    monkeypatch.setattr(obj, '_run_inferential', stage)
    obj.run()
    assert obj.model_fit_comparison.loc[0,'p'] == '0.05001'
    other = engine()
    from functools import wraps
    monkeypatch.setattr(other, '_calculate', wraps(other._calculate)(lambda *a, **k: pytest.fail('calculation ran')))
    other.load()
    pd.testing.assert_frame_equal(other.model_fit_comparison, obj.model_fit_comparison)
    assert other._model_fit_results.loc[0,'p'] == .0500123


def test_support_table_missing_results_message(setup):
    obj, engine, _ = setup
    obj.run()
    with pytest.raises(ValueError, match='model-fit comparison'):
        obj.model_fit_comparison


def test_validation_details_roundtrip_without_fitting(setup, monkeypatch):
    import json
    obj, engine, raw = setup
    original = obj._run_inferential
    details = {'high_stage/one': {'imputations': 2, 'metrics': [
        {'metric': 'AUC', 'apparent': .674612345, 'optimism_corrected': .6544321}],
        'per_imputation': [{'imputation': 1}, {'imputation': 2}]}}
    def stage(*args, **kwargs):
        result = original(*args, **kwargs)
        path = Path(kwargs['output_root'])/'inferential'/'tables'/'validation_by_model.json'
        path.write_text(json.dumps(details))
        return result
    monkeypatch.setattr(obj, '_run_inferential', stage)
    obj.run()
    assert obj.validation_results == details
    restored = engine()
    monkeypatch.setattr(restored, '_run_inferential', lambda *a, **k: pytest.fail('unexpected fit'))
    restored.load()
    assert restored.validation_results == details


def test_check_tables_roundtrip_without_fitting(setup, monkeypatch):
    obj, engine, raw = setup
    original = obj._run_inferential
    tables = {'model_checks': pd.DataFrame({'model_id': ['one'], 'predictors': [2], 'epv': [12.5], 'max_vif': [1.8]}),
              'selection': pd.DataFrame({'variable': ['x'], 'auc_mean': [.6], 'auc_min': [.58], 'auc_max': [.62],
                                         'discrimination_mean': [.6], 'discrimination_min': [.58],
                                         'discrimination_max': [.62], 'kept': [True], 'rank': [1],
                                         'exclusion_reason': [''], 'imputations': [2],
                                         'resample_selection_count': [40], 'resample_selection_total': [50]}),
              'single_predictors': pd.DataFrame({'predictor': ['x'], 'auc_corrected': [.61234]}),
              'model_vs_singles': pd.DataFrame({'model_id': ['one'], 'single': ['x'], 'auc_model_corrected': [.7],
                                                'auc_single_corrected': [.65], 'delta_auc_corrected': [.05],
                                                'delta_ci_lo_corrected': [.01], 'delta_ci_hi_corrected': [.09],
                                                'd2_p': [.03], 'd2_p_holm': [.03]})}
    def stage(*args, **kwargs):
        result = original(*args, **kwargs)
        for name, table in tables.items():
            table.to_parquet(Path(kwargs['output_root'])/'inferential'/'tables'/f'{name}.parquet', index=False)
        return result
    monkeypatch.setattr(obj, '_run_inferential', stage)
    obj.run()
    restored = engine()
    monkeypatch.setattr(restored, '_run_inferential', lambda *a, **k: pytest.fail('unexpected fit'))
    restored.load()
    assert restored.model_checks.loc[0, 'epv'] == '12.50'
    assert restored.selection.loc[0, 'Predictor'] == 'X'
    assert restored.single_predictors.loc[0, 'predictor'] == 'x'
    assert restored.model_vs_singles('one').loc[0, 'single'] == 'x'


def test_check_tables_before_loading_say_load_first():
    engine = Inf([], {}, target='high_stage', resamples=1000)
    for name in ('model_checks', 'selection', 'single_predictors'):
        with pytest.raises(ValueError, match='load'):
            getattr(engine, name)
    with pytest.raises(ValueError, match='load'):
        engine.model_vs_singles('one')


def test_each_run_reports_what_moved_since_the_previous_run(setup, capsys):
    obj, engine, raw = setup
    obj.run()
    assert "nothing to compare" in capsys.readouterr().out
    obj.run()
    assert "No numbers changed since the previous run" in capsys.readouterr().out
    raw.loc[0, 'or'] = 1.5
    obj.run()
    output = capsys.readouterr().out
    assert "1 number changed since the previous run" in output and "or: 1.23457 → 1.5" in output


def test_a_seed_edit_in_settings_makes_saved_inference_outdated(setup, monkeypatch):
    from library_of_stones import settings
    obj, engine, _ = setup
    obj.run()
    monkeypatch.setattr(settings, 'VALIDATION_SEED', settings.VALIDATION_SEED + 1)
    with pytest.raises(ValueError, match='request'):
        engine().load()
