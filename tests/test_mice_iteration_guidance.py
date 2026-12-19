import numpy as np
import pandas as pd
from heavy_machinery.mice import YlivertainenMICE

def traces(drift=False,constant=False):
    rng=np.random.default_rng(123)
    values=rng.normal(size=(100,20))
    if drift: values+=np.arange(100)[:,None]*.2
    if constant: values[:]=1
    return pd.DataFrame([{'variable':'x','statistic':'mean','iteration':i+1,'imputation':f'Chain {j+1}','value':v} for i,row in enumerate(values) for j,v in enumerate(row)])

def test_stable_screen():
    number,detail=YlivertainenMICE._screen_iterations(traces(),{'x':1})
    assert 20<=number<=100
    assert 'screen passed' in detail

def test_drift_screen():
    number,detail=YlivertainenMICE._screen_iterations(traces(drift=True),{'x':1})
    assert number is None
    assert 'inspect' in detail
    assert '200' not in detail

def test_constant_is_not_success():
    number,detail=YlivertainenMICE._screen_iterations(traces(constant=True),{'x':1})
    assert number is None

import json
import pytest
from heavy_machinery import mice
from tests.test_mice_reuse import engine_at, snapshot


def setup_run(tmp_path, monkeypatch):
    engine = engine_at(tmp_path, monkeypatch)
    run_r = mice.YlivertainenMICE._run_r_mice
    calls = []
    def with_traces(executable, run_dir):
        calls.append(run_dir)
        run_r(executable, run_dir)
        spec = json.loads((run_dir / 'mice_spec.json').read_text())
        data = traces()
        data = data[(data.iteration <= spec['max_iter']) & data.imputation.isin([f'Chain {i+1}' for i in range(spec['m'])])]
        data.to_csv(run_dir / 'chain_diagnostics.csv', index=False)
    monkeypatch.setattr(mice.YlivertainenMICE, '_run_r_mice', staticmethod(with_traces))
    return engine, calls


def test_run_advice_reuses_diagnostics_without_another_r_call(tmp_path, monkeypatch, capsys):
    engine, calls = setup_run(tmp_path, monkeypatch)
    engine.run(m=20, max_iter=50)
    output = capsys.readouterr().out
    assert output.index('Formal MICE complete') < output.index('SETTINGS · AFTER THIS RUN')
    assert 'Consider m = 25' in output
    assert 'Rough max_iter estimate' in output
    before = snapshot(engine.output_root)
    settings = dict(engine.settings)
    eligible = engine._check_policy()[['x','z']]
    number, detail, source = engine._iteration_guidance(eligible)
    assert len(calls) == 1 and source == 'completed run'
    assert number is not None
    assert engine.settings == settings
    assert snapshot(engine.output_root) == before
    engine._iteration_guidance(eligible)
    assert len(calls) == 1
    engine.settings['random_state'] = 123
    assert engine._iteration_guidance(eligible)[0] is None
    assert len(calls) == 1
    assert snapshot(engine.output_root) == before


def test_corrupt_run_diagnostics_are_not_reused_or_recomputed(tmp_path, monkeypatch):
    engine, calls = setup_run(tmp_path, monkeypatch)
    engine.run(m=20, max_iter=50)
    eligible = engine._check_policy()[['x','z']]
    cache = mice.YlivertainenMICE._mice_dataset_dir(engine.output_root)/'chain_diagnostics.csv'
    cache.write_text('broken')
    before = snapshot(engine.output_root)
    assert engine._iteration_guidance(eligible)[0] is None
    assert len(calls) == 1
    assert snapshot(engine.output_root) == before


def test_failed_run_preserves_study_outputs_without_success_advice(tmp_path, monkeypatch, capsys):
    engine, calls = setup_run(tmp_path, monkeypatch)
    engine.run(m=20, max_iter=50)
    before = snapshot(engine.output_root)
    capsys.readouterr()
    def fail(*args): raise RuntimeError('run failed')
    monkeypatch.setattr(mice.YlivertainenMICE, '_run_r_mice', staticmethod(fail))
    with pytest.raises(RuntimeError, match='run failed'):
        engine.run()
    assert 'SETTINGS · AFTER THIS RUN' not in capsys.readouterr().out
    assert snapshot(engine.output_root) == before


def test_short_passing_history_does_not_claim_failure(monkeypatch):
    monkeypatch.setattr(YlivertainenMICE, '_chain_rhat', staticmethod(lambda values: 1.0))
    number, detail = YlivertainenMICE._screen_iterations(traces().query('iteration <= 20'), {'x': 1})
    assert number is None
    assert 'Latest check passed' in detail
    assert 'Not stable' not in detail


def test_estimate_requires_sustained_agreement(monkeypatch):
    monkeypatch.setattr(YlivertainenMICE, '_chain_rhat', staticmethod(
        lambda values: 1.02 if len(values) < 33 else 1.0))
    number, detail = YlivertainenMICE._screen_iterations(traces(), {'x': 1})
    assert number == 40
    assert '37' in detail
