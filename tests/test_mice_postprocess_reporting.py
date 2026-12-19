from heavy_machinery import OUTPUT_ROOT
import pandas as pd
import pandera.pandas as pa
from tests.test_mice_reuse import engine_at
from library_of_stones.derivations import DERIVE
from library_of_stones.end_schema import ColSpec

def test_derivation_then_pandera_reporting(tmp_path,monkeypatch,capsys):
    engine=engine_at(tmp_path,monkeypatch)
    engine.df_premice['twice_x']=engine.df_premice.x*2
    engine.schema['twice_x']=ColSpec('twice_x','continuous')
    engine.settings['derivations']=[DERIVE('twice_x',['x'],lambda d:d.x*2,'x*2','continuous')]
    engine.validation_schema=pa.DataFrameSchema(checks=pa.Check(lambda d:(d.twice_x.dropna()==2*d.x.dropna()).all()))
    from heavy_machinery.validation import YlivertainenValidation
    original = YlivertainenValidation.validate_imputed_frames
    validation_calls = []
    def tracked_validation(self, schema, frames, **kwargs):
        validation_calls.append(len(frames))
        return original(self, schema, frames, **kwargs)
    monkeypatch.setattr(YlivertainenValidation, 'validate_imputed_frames', tracked_validation)
    capsys.readouterr()
    result=engine.run(m=2,max_iter=1)
    frames=engine.imputed_frames
    assert result is None
    assert validation_calls == [2, 2]
    assert frames[0].loc['c','twice_x']==4
    assert pd.isna(frames[0].loc['b','twice_x'])
    out=capsys.readouterr().out
    assert 'Recalculated 1 derived column(s) in 2 imputed datasets' in out
    assert out.index('DERIVED COLUMNS') < out.index('PANDERA VALIDATION') < out.index('SETTINGS · AFTER THIS RUN')
    assert out.count('✅ Pandera validated 2 imputed frames.') == 1
    assert '\n\n' not in out
    assert '.mice-stage-' not in out
    assert 'GENERATE NEW DATASETS' not in out
    assert 'Replaced saved MICE set' not in out
    assert 'Used the same derivation' not in out
    assert 'rule of thumb' in out
    assert '💾 Saved unimputed cohort →\n' in out


def test_report_path_uses_final_relative_destination():
    from heavy_machinery.mice import YlivertainenMICE
    path = OUTPUT_ROOT / '.mice-stage-example/datasets/unimputed_df.parquet'
    assert YlivertainenMICE._report_path(path) == 'OUTPUT_THAT_WORKS/datasets/unimputed_df.parquet'
