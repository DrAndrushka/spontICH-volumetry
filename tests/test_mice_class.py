"""Policy-to-R boundary checks on synthetic data only."""
import json
import numpy as np
import pandas as pd
import pytest
from library_of_stones.end_schema import ColSpec
from library_of_stones.derivations import DERIVE
from heavy_machinery.missingness import YlivertainenMissingness
from heavy_machinery import mice


def write_r_logs(run_dir):
    """The two audit files every real R run writes."""
    pd.DataFrame(columns=['it', 'im', 'dep', 'meth', 'out']).to_csv(run_dir / 'logged_events.csv', index=False)
    (run_dir / 'r_session.json').write_text(json.dumps({'r_version': 'fake R', 'mice_version': '0.0.0'}))


def fixture_policy(tmp_path):
    table = pd.DataFrame({'x': [1., np.nan, np.nan, 4.], 'z': [2., 3., 4., 5.]}, index=['a', 'b', 'c', 'd'])
    policy = YlivertainenMissingness(table)
    policy.apply_missingness_policy(['x'], {}, [], {'x': lambda d: pd.Series([False, True, False, False], index=d.index)})
    schema = {c: ColSpec(c, 'continuous') for c in table}
    return table, schema, policy


def test_policy_classifies_structural_and_ordinary_gaps(tmp_path):
    table, schema, policy = fixture_policy(tmp_path)
    assert policy.ready_for_mice
    assert policy.structural_mask.x.tolist() == [False, True, False, False]
    assert policy.imputation_mask.x.tolist() == [False, False, True, False]


def test_policy_writes_no_files(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    fixture_policy(tmp_path)
    assert not list(tmp_path.rglob("*"))


def test_guide_still_renders():
    assert "MNAR" in YlivertainenMissingness(pd.DataFrame({'x': [1.]})).guide().text


def test_mnar_stops_with_multiline_caps_and_invalidates_readiness(tmp_path):
    table, schema, policy = fixture_policy(tmp_path)
    with pytest.raises(NotImplementedError, match='MNAR FUNCTIONALITY HAS TO BE ADDED') as caught:
        policy.apply_missingness_policy([], {}, ['x'], {})
    assert str(caught.value).count('\n') >= 5
    assert 'AFFECTED COLUMNS: X' in str(caught.value)
    assert not policy.ready_for_mice


def test_r_receives_where_and_preserves_structural_cells(tmp_path, monkeypatch):
    table, schema, policy = fixture_policy(tmp_path)
    def fake_run(executable, run_dir):
        spec = json.loads((run_dir / 'mice_spec.json').read_text())
        where = pd.read_csv(run_dir / 'where.csv')
        assert where.x.tolist() == [False, False, True, False]
        assert spec['incomplete_predictor_exclusions'] == ['x']
        raw = pd.read_csv(run_dir / 'input.csv')
        raw.loc[where.x, 'x'] = 2.
        for i in (1, 2): raw.to_csv(run_dir / f'imputed_{i:03d}.csv', index=False)
        write_r_logs(run_dir)
    monkeypatch.setattr(mice.YlivertainenMICE, '_check_r_environment', staticmethod(lambda: 'fake'))
    monkeypatch.setattr(mice.YlivertainenMICE, '_run_r_mice', staticmethod(fake_run))
    engine = mice.YlivertainenMICE(table, schema, policy, m=20, max_iter=20)
    engine.output_root = tmp_path
    engine.run(m=2, max_iter=1)
    frames = engine.imputed_frames
    for frame in frames:
        assert pd.isna(frame.loc['b', 'x'])
        assert frame.loc['c', 'x'] == 2.
        pd.testing.assert_series_equal(frame.z, table.z)


def test_changed_data_rejects_stale_policy_before_r(tmp_path, monkeypatch):
    table, schema, policy = fixture_policy(tmp_path)
    table.loc['a', 'z'] = 99
    monkeypatch.setattr(mice.YlivertainenMICE, '_check_r_environment', staticmethod(lambda: pytest.fail('R must not start')))
    engine = mice.YlivertainenMICE(table, schema, policy, m=20, max_iter=20)
    engine.output_root = tmp_path
    with pytest.raises(ValueError, match='changed'):
        engine.run(m=2, max_iter=1)


def test_native_derivations_replayed_in_order_for_each_draw(tmp_path, monkeypatch):
    table, schema, policy = fixture_policy(tmp_path)
    definitions = [
        DERIVE('twice_x', ['x'], lambda d: d.x * 2, 'x * 2', 'continuous'),
        DERIVE('plus_one', ['twice_x'], lambda d: d.twice_x + 1, 'twice_x + 1', 'continuous'),
    ]
    for definition in definitions:
        table[definition.name] = definition.formula(table)
        schema[definition.name] = ColSpec(definition.name, 'continuous')
    def fake_run(executable, run_dir):
        raw = pd.read_csv(run_dir / 'input.csv')
        assert 'twice_x' not in raw and 'plus_one' not in raw
        where = pd.read_csv(run_dir / 'where.csv')
        for i in (1, 2):
            completed = raw.copy()
            completed.loc[where.x, 'x'] = float(i + 1)
            completed.to_csv(run_dir / f'imputed_{i:03d}.csv', index=False)
        write_r_logs(run_dir)
    monkeypatch.setattr(mice.YlivertainenMICE, '_check_r_environment', staticmethod(lambda: 'fake'))
    monkeypatch.setattr(mice.YlivertainenMICE, '_run_r_mice', staticmethod(fake_run))
    engine = mice.YlivertainenMICE(table, schema, policy, m=20, max_iter=20)
    engine.output_root = tmp_path
    engine.run(m=2, max_iter=1, derivations=definitions)
    for i, completed in enumerate(engine.imputed_frames, 1):
        assert completed.loc['c', 'twice_x'] == 2 * (i + 1)
        assert completed.loc['c', 'plus_one'] == 2 * (i + 1) + 1
        assert completed.loc['b', ['x', 'twice_x', 'plus_one']].isna().all()


def test_mnar_mutated_after_classification_stops_before_r(tmp_path, monkeypatch):
    table, schema, policy = fixture_policy(tmp_path)
    policy.policy['mnar'] = ['x']
    monkeypatch.setattr(mice.YlivertainenMICE, '_check_r_environment', staticmethod(lambda: pytest.fail('R must not start')))
    engine = mice.YlivertainenMICE(table, schema, policy, m=20, max_iter=20)
    engine.output_root = tmp_path
    with pytest.raises(NotImplementedError, match='MNAR FUNCTIONALITY HAS TO BE ADDED'):
        engine.run(m=2, max_iter=1)
