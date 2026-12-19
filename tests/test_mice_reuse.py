"""Saved MICE lifecycle, using synthetic data and a deterministic R stand-in."""
import json
from pathlib import Path
from types import SimpleNamespace
import pandas as pd
import pytest
from heavy_machinery import mice
from tests.test_mice_class import fixture_policy


def engine_at(tmp_path, monkeypatch):
    table, schema, policy = fixture_policy(tmp_path)
    def fake_r(executable, run_dir):
        spec = json.loads((run_dir / 'mice_spec.json').read_text())
        raw = pd.read_csv(run_dir / 'input.csv')
        where = pd.read_csv(run_dir / 'where.csv')
        raw.loc[where.x, 'x'] = 2.
        for i in range(1, spec['m'] + 1):
            raw.to_csv(run_dir / f'imputed_{i:03d}.csv', index=False)
        pd.DataFrame(columns=['it', 'im', 'dep', 'meth', 'out']).to_csv(run_dir / 'logged_events.csv', index=False)
        (run_dir / 'r_session.json').write_text(json.dumps({'r_version': 'fake R', 'mice_version': '0.0.0'}))
    monkeypatch.setattr(mice.YlivertainenMICE, '_check_r_environment', staticmethod(lambda: 'fake'))
    monkeypatch.setattr(mice.YlivertainenMICE, '_run_r_mice', staticmethod(fake_r))
    engine = mice.YlivertainenMICE(table, schema, policy, m=20, max_iter=20)
    engine.output_root = tmp_path / 'output'
    return engine


def snapshot(root):
    return {str(p.relative_to(root)): p.read_bytes() for p in Path(root).rglob('*') if p.is_file()}


def test_missing_cache_never_recomputes(tmp_path, monkeypatch):
    engine = engine_at(tmp_path, monkeypatch)
    monkeypatch.setattr(mice.YlivertainenMICE, '_check_r_environment', staticmethod(lambda: pytest.fail('loading launched R')))
    with pytest.raises(FileNotFoundError, match='recompute|run'):
        engine.load()


@pytest.mark.parametrize('change', ['settings', 'file', 'legacy'])
def test_stale_or_damaged_cache_is_rejected(tmp_path, monkeypatch, change):
    engine = engine_at(tmp_path, monkeypatch)
    engine.run(m=2, max_iter=1)
    folder = mice.YlivertainenMICE._mice_dataset_dir(engine.output_root)
    if change == 'settings': engine.settings['random_state'] = 7
    if change == 'file': (folder / 'imputed_001.parquet').write_bytes(b'broken')
    if change == 'legacy':
        manifest = json.loads((folder / 'manifest.json').read_text())
        manifest.pop('reuse_signature')
        (folder / 'manifest.json').write_text(json.dumps(manifest))
    with pytest.raises((ValueError, FileNotFoundError), match='changed|outdated|incomplete|recompute|run'):
        engine.load()


def test_failed_validation_preserves_all_saved_outputs(tmp_path, monkeypatch):
    engine = engine_at(tmp_path, monkeypatch)
    engine.run(m=2, max_iter=1)
    before = snapshot(engine.output_root)
    def reject(frames): raise ValueError('validation rejected')
    monkeypatch.setattr(engine, '_validate_completed', reject)
    with pytest.raises(ValueError, match='validation rejected'):
        engine.run(m=3, max_iter=1)
    assert snapshot(engine.output_root) == before


def test_success_replaces_complete_set(tmp_path, monkeypatch):
    engine = engine_at(tmp_path, monkeypatch)
    engine.run(m=3, max_iter=1)
    engine.run(m=2, max_iter=1)
    assert len(engine.load()) == 2
    assert len(list(mice.YlivertainenMICE._mice_dataset_dir(engine.output_root).glob('imputed_*.parquet'))) == 2


def test_cleaning_initialization_supplies_project_defaults(tmp_path):
    table, schema, policy = fixture_policy(tmp_path)
    cleaning = SimpleNamespace(df_postderivation=table, schema_derived=schema)
    engine = mice.YlivertainenMICE(cleaning, missingness=policy, target='relapse', m=20, max_iter=20)
    assert engine.settings['m'] == 20
    assert engine.settings['max_iter'] == 20
    assert engine.settings['random_state'] == 42
    assert engine.settings['analysis_outcome'] == 'relapse'
    assert engine.validation_schema is not None
    with pytest.raises(ValueError, match='TARGET'):
        mice.YlivertainenMICE(cleaning, missingness=policy, m=20, max_iter=20)


def test_failed_r_preserves_saved_outputs(tmp_path, monkeypatch):
    engine = engine_at(tmp_path, monkeypatch)
    engine.run(m=2, max_iter=1)
    before = snapshot(engine.output_root)
    def fail(*args): raise RuntimeError('R failed')
    monkeypatch.setattr(mice.YlivertainenMICE, '_run_r_mice', staticmethod(fail))
    with pytest.raises(RuntimeError, match='R failed'):
        engine.run(m=3)
    assert snapshot(engine.output_root) == before
    assert len(engine.load()) == 2


def test_publish_failure_rolls_back_both_directories(tmp_path, monkeypatch):
    engine = engine_at(tmp_path, monkeypatch)
    engine.run(m=2, max_iter=1)
    before = snapshot(engine.output_root)
    rename = Path.rename
    def fail_second_publish(path, target):
        if path.name == 'datasets' and path.parent.name.startswith('.mice-stage-'):
            raise OSError('publish interrupted')
        return rename(path, target)
    monkeypatch.setattr(Path, 'rename', fail_second_publish)
    with pytest.raises(OSError, match='publish interrupted'):
        engine.run(m=3)
    assert snapshot(engine.output_root) == before
    assert len(engine.load()) == 2


def test_mnar_prints_and_leaves_saved_set_untouched(tmp_path, monkeypatch, capsys):
    engine = engine_at(tmp_path, monkeypatch)
    engine.run(m=2, max_iter=1)
    before = snapshot(engine.output_root)
    engine.missingness.policy['mnar'] = ['x']
    monkeypatch.setattr(mice.YlivertainenMICE, '_check_r_environment', staticmethod(lambda: pytest.fail('MNAR launched R')))
    for action in (engine.load, engine.run):
        with pytest.raises(NotImplementedError, match='MNAR FUNCTIONALITY HAS TO BE ADDED'):
            action()
    output = capsys.readouterr().out
    assert '🛑🔥 MNAR DETECTED — IMPUTATION STOPPED 🔥🛑' in output
    assert 'AFFECTED COLUMNS: X' in output
    assert snapshot(engine.output_root) == before


def test_twenty_frames_reload_in_new_instance(tmp_path, monkeypatch):
    engine = engine_at(tmp_path, monkeypatch)
    engine.run()
    expected = engine.imputed_frames
    other = mice.YlivertainenMICE(engine.df_premice, engine.schema, engine.missingness, m=20, max_iter=20)
    other.output_root = engine.output_root
    monkeypatch.setattr(mice.YlivertainenMICE, '_check_r_environment', staticmethod(lambda: pytest.fail('load launched R')))
    assert len(other.load()) == 20
    for a, b in zip(other.imputed_frames, expected):
        pd.testing.assert_frame_equal(a, b)


def test_pandera_rejection_prevents_publication(tmp_path, monkeypatch):
    import pandera.pandas as pa
    engine = engine_at(tmp_path, monkeypatch)
    engine.run(m=2, max_iter=1)
    before = snapshot(engine.output_root)
    engine.validation_schema = pa.DataFrameSchema({'x': pa.Column(float, pa.Check.gt(100), nullable=True)})
    with pytest.raises(pa.errors.SchemaErrors):
        engine.run()
    assert snapshot(engine.output_root) == before


@pytest.mark.parametrize("derived,classified", [(False, True), (True, False)])
def test_project_initialization_rejects_incomplete_setup(tmp_path, derived, classified):
    table, schema, policy = fixture_policy(tmp_path)
    cleaning = SimpleNamespace(df_postderivation=table if derived else None, schema_derived=schema)
    if not classified:
        policy.ready_for_mice = False
        policy.policy = None
    with pytest.raises(ValueError, match="Complete derivation and missingness classification first"):
        mice.YlivertainenMICE(cleaning, missingness=policy, m=20, max_iter=20)


def test_constructor_accepts_imputation_settings(tmp_path):
    table,schema,policy=fixture_policy(tmp_path)
    engine=mice.YlivertainenMICE(table,schema,policy,m=7,max_iter=11)
    assert engine.settings['m']==7
    assert engine.settings['max_iter']==11
    assert engine.settings['random_state']==42


def test_check_state_reports_counts_without_running_or_writing(tmp_path,monkeypatch,capsys):
    engine=engine_at(tmp_path,monkeypatch)
    before=snapshot(tmp_path)
    monkeypatch.setattr(engine, '_iteration_guidance', lambda eligible: (50, 'Trial recommendation', 'saved traces'))
    engine.check_state()
    out=capsys.readouterr().out
    assert '4 rows × 2 columns' in out
    assert 'Missing cells: 2' in out
    assert 'Structural gaps: 1' in out
    assert '1 / 4 rows (25.0%)' in out
    assert 'm = 25' in out
    assert 'max_iter = 20' in out
    assert 'Suggested max_iter = 50' in out
    assert 'SAVED RESULTS' not in out
    assert snapshot(tmp_path)==before


def test_complete_cases_are_the_rows_with_nothing_to_impute(tmp_path, monkeypatch):
    engine = engine_at(tmp_path, monkeypatch)
    before = snapshot(tmp_path)
    where, parts = engine._setup()
    complete = engine.complete_cases
    assert len(complete) == 3 and len(engine.df_premice) == 4             # the one row with a cell for R is dropped
    assert not where[parts["r_columns"]].any(axis=1).loc[complete.index].any()
    assert snapshot(tmp_path) == before


def test_check_state_empty_frame(tmp_path,monkeypatch,capsys):
    engine=engine_at(tmp_path,monkeypatch)
    engine.df_premice=engine.df_premice.iloc[:0]
    import pytest
    with pytest.raises(ValueError,match='empty'):
        engine.check_state()


def test_check_state_matching_cache_and_diagnostics(tmp_path, monkeypatch, capsys):
    engine = engine_at(tmp_path, monkeypatch)
    engine.run(m=2, max_iter=1)
    folder = mice.YlivertainenMICE._mice_dataset_dir(engine.output_root)
    (folder / "chain_diagnostics.csv").write_text("variable,iteration,imputation,value,statistic\nx,1,Chain 1,2,mean\n")
    capsys.readouterr()
    before = snapshot(engine.output_root)
    # A matching but one-iteration trace must not produce a convergence claim.
    engine.check_state()
    output = capsys.readouterr().out
    assert "Suggested max_iter = not estimable" in output
    assert "SAVED RESULTS" not in output
    assert "chain_diagnostics.csv" not in output
    assert snapshot(engine.output_root) == before


def test_check_state_stale_cache_does_not_claim_matching_diagnostics(tmp_path, monkeypatch, capsys):
    engine = engine_at(tmp_path, monkeypatch)
    engine.run(m=2, max_iter=1)
    (mice.YlivertainenMICE._mice_dataset_dir(engine.output_root) / "chain_diagnostics.csv").write_text("old data")
    engine.settings["random_state"] = 123
    capsys.readouterr()
    engine.check_state()
    output = capsys.readouterr().out
    assert "R PILOT" not in output  # Stale traces never trigger another R run.
    assert "Suggested max_iter = not estimable" in output
    assert "screen passed" not in output


def test_check_state_excludes_derived_counts(tmp_path, monkeypatch, capsys):
    from library_of_stones.derivations import DERIVE
    from library_of_stones.end_schema import ColSpec
    engine = engine_at(tmp_path, monkeypatch)
    engine.df_premice['twice_x'] = engine.df_premice.x * 2
    engine.schema['twice_x'] = ColSpec('twice_x', 'continuous')
    engine.settings['derivations'] = [DERIVE('twice_x', ['x'], lambda d: d.x*2, 'x*2', 'continuous')]
    monkeypatch.setattr(engine, '_iteration_guidance', lambda eligible: (50, 'Trial recommendation', 'saved traces'))
    engine.check_state()
    output = capsys.readouterr().out
    assert '4 rows × 2 columns' in output
    assert 'derived columns excluded' in output
    assert 'Missing cells: 2 (25.0% of original cells)' in output
    assert 'will be left unfilled' in output


def test_loading_without_a_manifest_names_the_manifest(tmp_path):
    with pytest.raises(FileNotFoundError, match='No MICE manifest'):
        mice.YlivertainenMICE._load_imputed_frames(tmp_path)


def _write_traces(engine):
    folder = mice.YlivertainenMICE._mice_dataset_dir(engine.output_root)
    pd.DataFrame([dict(variable='x', iteration=1, imputation=1, statistic='mean', value=1.0)]
                 ).to_csv(folder / 'chain_diagnostics.csv', index=False)


def test_imputed_cells_needs_the_saved_traces(tmp_path, monkeypatch):
    engine = engine_at(tmp_path, monkeypatch)
    engine.run(m=2, max_iter=1)
    engine.load()
    with pytest.raises(FileNotFoundError, match='chain diagnostics'):
        engine.imputed_cells()


def test_imputed_cells_skip_structural_gaps(tmp_path, monkeypatch):
    engine = engine_at(tmp_path, monkeypatch)    # x: 'b' structural, 'c' imputed
    engine.run(m=2, max_iter=1)
    _write_traces(engine)
    engine.load()
    observed, imputed = engine.imputed_cells()['x']
    assert observed == [1.0, 4.0]
    assert imputed == [[2.0], [2.0]]


def test_rerun_leaves_no_stale_file_in_datasets(tmp_path, monkeypatch):
    engine = engine_at(tmp_path, monkeypatch)
    engine.run(m=2, max_iter=1)
    stale = Path(engine.output_root) / 'datasets' / 'stale.parquet'
    stale.write_bytes(b'old')
    engine.run(m=2, max_iter=1)
    assert not stale.exists()


def test_run_writes_no_single_imputed_copy(tmp_path, monkeypatch):
    engine = engine_at(tmp_path, monkeypatch)
    engine.run(m=2, max_iter=1)
    datasets = Path(engine.output_root) / 'datasets'
    assert sorted(p.name for p in datasets.iterdir()) == ['manifest.json', 'unimputed_df.parquet']
    manifest = json.loads((datasets / 'manifest.json').read_text())
    assert not {'imputation_method', 'modeling_dataset'} & set(manifest)


def test_run_writes_no_cell_variation_file(tmp_path, monkeypatch):
    engine = engine_at(tmp_path, monkeypatch)
    engine.run(m=2, max_iter=1)
    folder = mice.YlivertainenMICE._mice_dataset_dir(engine.output_root)
    assert not (folder / 'imputed_cell_variation.csv').exists()
    assert 'cell_variation_file' not in json.loads((folder / 'manifest.json').read_text())


@pytest.mark.parametrize('incomplete, expected', [(5, 20), (30, 30), (100, 100)])
def test_suggested_m_is_the_incomplete_row_percentage_at_least_20(incomplete, expected):
    eligible = pd.DataFrame({'x': [True] * incomplete + [False] * (100 - incomplete)})
    assert mice.YlivertainenMICE._suggested_m(eligible) == expected


def test_setup_returns_the_cells_and_columns_sent_to_r(tmp_path, monkeypatch):
    engine = engine_at(tmp_path, monkeypatch)
    where, parts = engine._setup()
    assert parts['r_columns'] == ['x', 'z']
    assert where['x'].tolist() == [False, False, True, False]


@pytest.mark.parametrize('damage', ['broken r_session', 'no r_session', 'broken logged_events'])
def test_unreadable_r_logs_stop_the_run(tmp_path, monkeypatch, damage):
    engine = engine_at(tmp_path, monkeypatch)
    fake = mice.YlivertainenMICE._run_r_mice
    def damaged(executable, run_dir):
        fake(executable, run_dir)
        if damage == 'broken r_session': (run_dir / 'r_session.json').write_text('{broken')
        if damage == 'no r_session': (run_dir / 'r_session.json').unlink()
        if damage == 'broken logged_events': (run_dir / 'logged_events.csv').write_text('"it","im"\n1,"2\n')
    monkeypatch.setattr(mice.YlivertainenMICE, '_run_r_mice', staticmethod(damaged))
    with pytest.raises(Exception, match='r_session|logged_events|EOF|JSON|Expecting'):
        engine.run(m=2, max_iter=1)
    assert not (mice.YlivertainenMICE._mice_dataset_dir(engine.output_root) / 'manifest.json').exists()


def test_check_state_names_what_made_the_saved_set_outdated(tmp_path, monkeypatch, capsys):
    engine = engine_at(tmp_path, monkeypatch)
    engine.run(m=2, max_iter=1)
    engine.settings['random_state'] += 1
    capsys.readouterr()
    engine.check_state()
    assert 'outdated: changed settings.random_state' in capsys.readouterr().out


@pytest.mark.parametrize('name', ['_proper_mice_impute', '_frames_from_r', '_policy_where'])
def test_editing_the_r_setup_code_makes_the_saved_set_outdated(tmp_path, monkeypatch, name):
    """These choose the predictors, the cells to fill and what is re-derived; an edit must force a rerun."""
    engine = engine_at(tmp_path, monkeypatch)
    before = engine._reuse_components()
    original = getattr(mice.YlivertainenMICE, name)
    def edited(*args, **kwargs):
        return original(*args, **kwargs)
    monkeypatch.setattr(mice.YlivertainenMICE, name, edited)
    assert engine._reuse_components()['python_code'] != before['python_code']


def test_a_lambda_edit_changes_the_fingerprint_on_any_python():
    """Only a real docstring is ignored: a lambda's first constant is its first literal on Python 3.14."""
    code = mice.YlivertainenMICE._signature_value
    assert code(lambda d: d['age'] >= 75) != code(lambda d: d['sex'] >= 75)
    def make(doc):
        namespace = {}
        exec(f'def f(d):\n    """{doc}"""\n    return d', namespace)
        return namespace['f']
    assert code(make('One text.')) == code(make('Another text.'))


def test_a_string_first_constant_that_is_not_a_docstring_is_kept():
    blank = mice.YlivertainenMICE._calculation_code
    first = (lambda d: d['age']).__code__.replace(co_consts=('age',))
    second = (lambda d: d['age']).__code__.replace(co_consts=('sex',))
    assert blank(first) != blank(second)


def test_the_code_fingerprint_is_stable_within_and_across_runs(tmp_path, monkeypatch):
    """A big function's fingerprint must not move during a run (marshal output does, with reference counts)."""
    engine = engine_at(tmp_path, monkeypatch)
    before = engine._reuse_components()
    engine.run(m=2, max_iter=1)
    assert engine._reuse_components()['python_code'] == before['python_code']
    assert len(engine.load()) == 2


def test_moving_the_repo_keeps_saved_mice_valid(tmp_path, monkeypatch):
    # the output folder is where results go, not how they are calculated: it stays out of the fingerprint
    engine = engine_at(tmp_path, monkeypatch)
    payload = json.dumps([mice.YlivertainenMICE._signature_value(f) for f in engine._value_functions()], default=str)
    assert str(mice.OUTPUT_ROOT) not in payload
