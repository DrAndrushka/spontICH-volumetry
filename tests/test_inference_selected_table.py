import pandas as pd
from heavy_machinery.inferential_multivariate import YlivertainenInferenceMultivariate as Inf


import pytest
from heavy_machinery.design import YlivertainenPlotStyle

def test_method_selects_formats_without_calculation(monkeypatch):
    frame=pd.DataFrame({'target':['high_stage']*2,'model_id':['one','two'],'or':[1.23456,9.],'p':[.0500123,.1]})
    obj=Inf([], {}, target='high_stage', resamples=1000)
    monkeypatch.setattr(obj,'run',lambda **k:pytest.fail('calculation'))
    def plot(self,data,**kwargs):
        assert data is frame
        assert kwargs == {'target':'high_stage','model_id':'one'}
        return 'figure'
    monkeypatch.setattr(type(YlivertainenPlotStyle(profile='general')), 'plot_inferential',plot)
    obj.results = frame
    fig = YlivertainenPlotStyle(profile='general').plot_model(obj, model_id='one')
    table = obj.model_table('one')
    assert fig=='figure' and len(table)==1
    assert table.iloc[0]['or']=='1.23' and table.iloc[0]['p']=='0.05001'
    assert frame.iloc[0]['or']==1.23456
    with pytest.raises(ValueError,match='No saved results'):
        obj.model_table('missing')
