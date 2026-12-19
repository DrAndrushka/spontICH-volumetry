"""Calculation identity is independent of display code and source locations."""
import json
from pathlib import Path
import pytest
from heavy_machinery import mice
from tests.test_mice_reuse import engine_at, snapshot


def test_reporting_and_python_file_edits_allow_load(tmp_path, monkeypatch):
    engine = engine_at(tmp_path, monkeypatch)
    engine.run(m=2, max_iter=1)
    before = snapshot(engine.output_root)
    read = Path.read_bytes
    def no_python_hash(path):
        if path.suffix == '.py':
            pytest.fail('reuse must not fingerprint entire Python files')
        return read(path)
    monkeypatch.setattr(Path, 'read_bytes', no_python_hash)
    monkeypatch.setattr(engine, '_report', lambda *args, **kwargs: None)
    monkeypatch.setattr(engine, '_screen_iterations', lambda *args: (None, 'different advice'))
    monkeypatch.setattr(mice.YlivertainenMICE, '_check_r_environment', staticmethod(lambda: pytest.fail('loading launched R')))
    assert len(engine.load()) == 2
    assert snapshot(engine.output_root) == before


@pytest.mark.parametrize('change,label', [
    ('seed','settings.random_state'), ('m','settings.m'), ('iterations','settings.max_iter'),
    ('data','input'), ('schema','schema'), ('mask','imputation_mask'),
    ('structural','structural_mask'), ('policy','policy'), ('predictors','settings.predictor_exclusions'),
    ('version','calculation_version'), ('r','r_script'), ('formula','settings.post_impute_transform'),
    ('code','python_code')])
def test_changed_components_named(tmp_path, monkeypatch, change, label):
    engine = engine_at(tmp_path, monkeypatch)
    engine.run(m=2, max_iter=1)
    if change == 'seed': engine.settings['random_state'] += 1
    if change == 'm': engine.settings['m'] += 1
    if change == 'iterations': engine.settings['max_iter'] += 1
    if change == 'data': engine.df_premice.loc['a','x'] += 1
    if change == 'schema': engine.schema.pop('z')
    if change == 'mask': engine.missingness.imputation_mask.loc['c','x'] = False
    if change == 'structural': engine.missingness.structural_mask.loc['b','x'] = False
    if change == 'policy': engine.missingness.policy['mar'] = {'x':['z']}
    if change == 'predictors': engine.settings['predictor_exclusions'] = ('z',)
    if change == 'version': monkeypatch.setattr(mice, 'MICE_CALCULATION_VERSION', 999)
    if change == 'r':
        script = tmp_path/'run_mice.R'; script.write_text('changed calculation')
        monkeypatch.setattr(mice, '_R_SCRIPT', script)
    if change == 'formula': engine.settings['post_impute_transform'] = lambda frame: frame * 2
    if change == 'code': monkeypatch.setattr(mice.YlivertainenMICE, '_r_token', staticmethod(lambda value: 'changed'))
    manifest = json.loads((mice.YlivertainenMICE._mice_dataset_dir(engine.output_root)/'manifest.json').read_text())
    with pytest.raises(ValueError, match=label): engine._check_saved_signature(manifest)


def test_callable_signature_ignores_locations_and_docstrings():
    def create(source, filename):
        ns={}; exec(compile(source, filename, 'exec'), ns); return ns['f']
    a=create('def f(x):\n "old help"\n return (lambda y: y*2)(x)\n','old.py')
    b=create('\n\n# comment\ndef f(x):\n "new help"\n return (lambda y: y*2)(x)\n','new.py')
    c=create('def f(x):\n return (lambda y: y*3)(x)\n','new.py')
    signature=mice.YlivertainenMICE._signature_value
    assert signature(a) == signature(b)
    assert signature(a) != signature(c)


def test_metadata_contains_components_and_rejects_tampering(tmp_path,monkeypatch):
    engine=engine_at(tmp_path,monkeypatch); engine.run(m=2,max_iter=1)
    path=mice.YlivertainenMICE._mice_dataset_dir(engine.output_root)/'manifest.json'
    manifest=json.loads(path.read_text())
    assert manifest['reuse_format']==2
    assert 'settings.random_state' in manifest['reuse_components']
    manifest['reuse_components']['input']='tampered'
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError,match='integrity'): engine.load()
