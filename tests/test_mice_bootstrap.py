"""Bootstrap imputation sets for nested validation: saved once, reused, refused when stale."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from heavy_machinery import mice
from heavy_machinery.inferential_multivariate import ModelValidation
from tests.test_mice_class import fixture_policy


def engine_at(tmp_path, monkeypatch, **nested):
    table, schema, policy = fixture_policy(tmp_path)

    def fake_r(executable, run_dir):
        spec = json.loads((run_dir / 'mice_spec.json').read_text())
        raw = pd.read_csv(run_dir / 'input.csv')
        where = pd.read_csv(run_dir / 'where.csv')
        raw.loc[where.x, 'x'] = 2.
        if 'bootstrap' in spec:
            index = np.loadtxt(run_dir / 'boot_index.csv', delimiter=',', dtype=int, ndmin=2)
            for b, rows in enumerate(index, start=1):
                sample = raw.iloc[rows].assign(**{mice.MICE_ROW_ID: range(len(rows))})
                for i in range(1, spec['bootstrap']['m'] + 1):
                    sample.to_csv(run_dir / f'boot_{b:04d}_{i:03d}.csv', index=False)
            pd.DataFrame({'resample': range(1, len(index) + 1), 'ok': True, 'reason': '',
                          'logged_events': 0}).to_csv(run_dir / 'boot_status.csv', index=False)
            return
        for i in range(1, spec['m'] + 1):
            raw.to_csv(run_dir / f'imputed_{i:03d}.csv', index=False)
        pd.DataFrame(columns=['it', 'im', 'dep', 'meth', 'out']).to_csv(run_dir / 'logged_events.csv', index=False)
        (run_dir / 'r_session.json').write_text(json.dumps({'r_version': 'fake R', 'mice_version': '0.0.0'}))

    monkeypatch.setattr(mice.YlivertainenMICE, '_check_r_environment', staticmethod(lambda: 'fake'))
    monkeypatch.setattr(mice.YlivertainenMICE, '_run_r_mice', staticmethod(fake_r))
    engine = mice.YlivertainenMICE(table, schema, policy, **{'m': 20, 'max_iter': 20, **nested})
    engine.output_root = tmp_path / 'output'
    return engine


def test_saved_bootstrap_set_loads_back_identically(tmp_path, monkeypatch):
    engine = engine_at(tmp_path, monkeypatch)
    engine.run(m=2, max_iter=1)
    saved = engine.run_bootstrap(3, m=2, max_iter=1, cores=1)
    loaded = engine.load_bootstrap()
    assert sorted(loaded['frames']) == [1, 2, 3] and loaded['settings'] == saved['settings']
    draws = ModelValidation._resample_indices(len(engine.df_premice), 3)
    for b in (1, 2, 3):
        assert len(loaded['frames'][b]) == 2
        for original, restored in zip(saved['frames'][b], loaded['frames'][b]):
            pd.testing.assert_frame_equal(original, restored)
        expected = engine.df_premice.iloc[draws[b - 1]].reset_index(drop=True)
        assert (loaded['frames'][b][0]['x'][expected['x'].notna()] == expected['x'].dropna()).all()
    assert loaded['settings'] == {'resamples': 3, 'm': 2, 'max_iter': 1,
                                  'bootstrap_seed': ModelValidation.BOOTSTRAP_SEED}


def test_no_saved_set_loads_as_none(tmp_path, monkeypatch, capsys):
    engine = engine_at(tmp_path, monkeypatch)
    engine.run(m=2, max_iter=1)
    assert engine.load_bootstrap() is None
    assert 'RUN_MICE' in capsys.readouterr().out


def test_a_new_main_imputation_makes_the_bootstrap_set_stale(tmp_path, monkeypatch):
    engine = engine_at(tmp_path, monkeypatch)
    engine.run(m=2, max_iter=1)
    engine.run_bootstrap(2, m=2, max_iter=1, cores=1)
    engine.run(m=3, max_iter=1)
    with pytest.raises(ValueError, match='outdated'):
        engine.load_bootstrap()


def test_a_set_saved_with_other_settings_is_refused(tmp_path, monkeypatch):
    engine = engine_at(tmp_path, monkeypatch)
    engine.run(m=2, max_iter=1)
    engine.run_bootstrap(2, m=2, max_iter=1, cores=1)
    assert engine.load_bootstrap(2, m=2, max_iter=1) is not None
    with pytest.raises(ValueError, match='settings'):
        engine.load_bootstrap(3, m=2, max_iter=1)


def test_run_makes_both_sets_and_load_returns_both(tmp_path, monkeypatch):
    engine = engine_at(tmp_path, monkeypatch, nested_resamples=2, nested_m=2, nested_iter=1, cores=1)
    engine.run(m=2, max_iter=1)
    fresh = mice.YlivertainenMICE(engine.df_premice, engine.schema, engine.missingness, m=2, max_iter=1,
                                  nested_resamples=2, nested_m=2, nested_iter=1)
    fresh.output_root = engine.output_root
    frames = fresh.load()
    assert len(frames) == 2
    assert sorted(fresh.nested_imputations['frames']) == [1, 2]
    assert fresh.nested_imputations['settings']['m'] == 2


def test_changing_a_nested_setting_makes_load_refuse(tmp_path, monkeypatch):
    engine = engine_at(tmp_path, monkeypatch, nested_resamples=2, nested_m=2, nested_iter=1, cores=1)
    engine.run(m=2, max_iter=1)
    engine.nested['resamples'] = 3
    with pytest.raises(ValueError, match='settings'):
        engine.load()


def test_zero_resamples_skips_the_nested_set(tmp_path, monkeypatch):
    engine = engine_at(tmp_path, monkeypatch)
    engine.run(m=2, max_iter=1)
    engine.load()
    assert engine.nested_imputations is None
    assert not engine._bootstrap_dir().exists()


def test_run_ends_with_how_long_each_step_took(tmp_path, monkeypatch, capsys):
    engine = engine_at(tmp_path, monkeypatch, nested_resamples=2, nested_m=2, nested_iter=1, cores=1)
    engine.run(m=2, max_iter=1)
    out = capsys.readouterr().out
    summary = out[out.rindex("⏱️ MICE TIMING"):]
    for step in ("Main imputation", "Nested imputation", "Nested save", "Total"):
        assert step in summary
    assert summary.count(" s") >= 4 and "-" * 20 in out[:out.rindex("⏱️ MICE TIMING")][-200:]


def test_without_the_nested_check_the_timing_has_one_step(tmp_path, monkeypatch, capsys):
    engine = engine_at(tmp_path, monkeypatch)
    engine.run(m=2, max_iter=1)
    summary = capsys.readouterr().out.split("⏱️ MICE TIMING")[-1]
    assert "Main imputation" in summary and "Nested" not in summary


def test_column_types_are_restored_once_for_the_whole_set(tmp_path, monkeypatch):
    """Restoring types piece by piece took 14 s for 5000 frames; once for the stack is the same result."""
    engine = engine_at(tmp_path, monkeypatch)
    engine.run(m=2, max_iter=1)
    saved = engine.run_bootstrap(3, m=2, max_iter=1, cores=1)
    calls = []
    original = mice.YlivertainenMICE._apply_dtype_manifest
    monkeypatch.setattr(mice.YlivertainenMICE, '_apply_dtype_manifest',
                        staticmethod(lambda df, spec: calls.append(len(df)) or original(df, spec)))
    loaded = engine.load_bootstrap()
    assert len(calls) == 1
    for b in saved['frames']:
        for original_frame, restored in zip(saved['frames'][b], loaded['frames'][b]):
            pd.testing.assert_frame_equal(original_frame, restored, check_exact=True)


def test_nested_printout_names_its_own_settings_and_no_temporary_file(tmp_path, monkeypatch, capsys):
    engine = engine_at(tmp_path, monkeypatch, nested_resamples=2, nested_m=1, nested_iter=1, cores=1)
    engine.run(m=2, max_iter=3)
    nested = capsys.readouterr().out.split("Saved 2 imputed frames")[-1]
    assert "m=1, maxit=1" in nested and "m=2, maxit=1" not in nested
    assert "Saved unimputed cohort" not in nested


def test_a_set_drawn_with_another_bootstrap_seed_is_refused(tmp_path, monkeypatch):
    """Nested and ordinary validation must use the same patients in each resample."""
    engine = engine_at(tmp_path, monkeypatch)
    engine.run(m=2, max_iter=1)
    engine.run_bootstrap(2, m=2, max_iter=1, cores=1)
    monkeypatch.setattr(ModelValidation, 'BOOTSTRAP_SEED', ModelValidation.BOOTSTRAP_SEED + 1)
    with pytest.raises(ValueError, match='resamples'):
        engine.load_bootstrap()


def test_a_crash_while_saving_keeps_the_previous_set(tmp_path, monkeypatch):
    engine = engine_at(tmp_path, monkeypatch)
    engine.run(m=2, max_iter=1)
    engine.run_bootstrap(2, m=2, max_iter=1, cores=1)
    def disk_full(*args, **kwargs):
        raise OSError('disk full')
    monkeypatch.setattr(pd.DataFrame, 'to_parquet', disk_full)
    with pytest.raises(OSError):
        engine.run_bootstrap(2, m=2, max_iter=1, cores=1)
    monkeypatch.undo()
    monkeypatch.setattr(mice.YlivertainenMICE, '_check_r_environment', staticmethod(lambda: 'fake'))
    assert sorted(engine.load_bootstrap()['frames']) == [1, 2]
    assert not list(engine.output_root.glob('**/.mice-boot*'))


def test_resample_files_are_staged_inside_the_output_folder(tmp_path, monkeypatch):
    """Patient rows never go to the system temp folder, where a crash would leave them behind."""
    engine = engine_at(tmp_path, monkeypatch)
    engine.run(m=2, max_iter=1)
    stages = []
    real = mice.YlivertainenMICE._proper_mice_impute
    def spy(*args, output_root, **kwargs):
        stages.append(Path(output_root))
        return real(*args, output_root=output_root, **kwargs)
    monkeypatch.setattr(mice.YlivertainenMICE, '_proper_mice_impute', staticmethod(spy))
    engine.bootstrap_imputations(2, m=2, max_iter=1, cores=1)
    assert stages and Path(engine.output_root).resolve() in stages[0].resolve().parents


def test_interrupting_mice_stops_r(tmp_path, monkeypatch):
    """A stopped notebook cell must not leave R running on every core under the next run."""
    import subprocess, sys
    started = []
    real_popen = subprocess.Popen
    def slow_r(args, **kwargs):
        script = "import time; print('step 1', flush=True); time.sleep(60)"
        proc = real_popen([sys.executable, '-c', script], **kwargs)
        started.append(proc)
        return proc
    monkeypatch.setattr(mice.subprocess, 'Popen', slow_r)
    monkeypatch.setattr(mice, '_R_SCRIPT', tmp_path / 'run_mice.R')
    (tmp_path / 'run_mice.R').write_text('')
    def interrupt(message, **kwargs):
        raise KeyboardInterrupt
    monkeypatch.setattr(mice.YlivertainenMICE, '_report', staticmethod(interrupt))
    with pytest.raises(KeyboardInterrupt):
        mice.YlivertainenMICE._run_r_mice('Rscript', tmp_path)
    assert started[0].poll() is not None
