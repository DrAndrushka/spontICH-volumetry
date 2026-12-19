import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from heavy_machinery.inferential_multivariate import ModelValidation
from heavy_machinery.inferential_multivariate import DeLong, VariableSelection
from statsmodels.stats.outliers_influence import variance_inflation_factor


def make_case(case):
    rng=np.random.default_rng(902)
    y=rng.integers(0,2,153)
    base=pd.DataFrame({'y':y,'a':y*.6+rng.normal(size=len(y)),
                      'b':y*.4+rng.normal(size=len(y)),'c':rng.normal(size=len(y)),
                      'd':rng.normal(size=len(y))})
    if case=='identical': return [base.copy() for _ in range(20)]
    frames=[]
    for _ in range(3):
        f=base.copy();f['c']+=rng.normal(0,.3,len(y));frames.append(f)
    return frames


def assert_same(actual, expected):
    if isinstance(expected,dict):
        for k,v in expected.items(): assert_same(actual[k],v)
    elif isinstance(expected,list):
        assert len(actual)==len(expected)
        for a,b in zip(actual,expected): assert_same(a,b)
    elif isinstance(expected,float):
        assert actual == pytest.approx(expected,rel=1e-10,abs=1e-12,nan_ok=True)
    else: assert actual == expected


@pytest.mark.parametrize('case',['identical','fixed','selected_one','selected_two'])
def test_matches_pre_optimisation_reference(case):
    reference=json.loads((Path(__file__).parent/'fixtures/imputed_validation_before_optimisation.json').read_text())
    k=1 if case=='selected_one' else 2 if case=='selected_two' else None
    cols=['a'] if k==1 else ['a','b']
    out=ModelValidation.validate_imputed_frames(make_case(case),'y',cols,n_bootstrap=10,
        candidates=['a','b','c','d'] if k else None,selection_k=k)
    assert_same(out,reference[case])


def test_identical_imputations_are_fitted_once_per_draw(monkeypatch):
    real=ModelValidation._quiet_logit_fit
    calls=[]
    def record(*args,**kwargs):
        calls.append(1)
        return real(*args,**kwargs)
    monkeypatch.setattr(ModelValidation,'_quiet_logit_fit',record)
    data=make_case('identical')
    out=ModelValidation.validate_imputed_frames(data,'y',['a','b'],n_bootstrap=4)
    assert out['imputations']==20
    assert len(out['roc_curves']['curves'])==20
    assert all(len(p)==len(data[0]) for p in out['_predictions'])   # no stacking of patients
    assert out['successful_bootstraps']==4
    assert len(calls)==3+6*4   # per draw: 5 refit/test fits + 1 fixed-model slope for the CI


def test_model_arrays_are_not_rebuilt_inside_each_draw(monkeypatch):
    data=make_case('identical')
    real=pd.DataFrame.__getitem__
    reads=[]
    def record(frame,key):
        if isinstance(key,list) and key==['a','b']: reads.append(1)
        return real(frame,key)
    monkeypatch.setattr(pd.DataFrame,'__getitem__',record)
    ModelValidation.validate_imputed_frames(data,'y',['a','b'],n_bootstrap=8)
    assert len(reads)<=2*len(data)


def test_top_one_and_top_many_share_screening(monkeypatch):
    data=make_case('fixed'); y=data[0].y.to_numpy()
    calls=[];real=DeLong.roc_auc
    def record(*args):
        calls.append(1);return real(*args)
    monkeypatch.setattr(DeLong,'roc_auc',record)
    one,_=VariableSelection.select_variables_imputed(data,y,['a','b','c','d'],k=1)
    before=len(calls)
    many,_=VariableSelection.select_variables_imputed(data,y,['a','b','c','d'],k=3)
    assert one==many[:1]
    assert before>0 and len(calls)==before


def test_batch_vif_matches_separate_regressions():
    rng=np.random.default_rng(50)
    x=rng.normal(size=(151,6))
    x[:,3]+=.8*x[:,0]
    full=np.column_stack([np.ones(len(x)),x])
    expected=[variance_inflation_factor(full,i) for i in range(1,7)]
    np.testing.assert_allclose(VariableSelection._vif_batch(x,5.),expected,rtol=1e-11,atol=1e-12)


def test_batch_vif_retains_singular_fallback():
    x=np.arange(50,dtype=float)
    with pytest.warns(Warning):  # statsmodels ≥0.15 warns UserWarning, older RuntimeWarning
        result=VariableSelection._vif_batch(np.column_stack([x,x]),5.)
    assert (result > 1e10).all()  # inf before statsmodels 0.15, ~1e15 since; both far above any VIF limit


def test_selection_cache_changes_with_data_and_preserves_audit(monkeypatch):
    data=make_case('fixed'); y=data[0].y.to_numpy(); candidates=['a','b','c','d']
    one,audit=VariableSelection.select_variables_imputed(data,y,candidates,k=1)
    audit[0]['reason']='user edit'
    assert VariableSelection.select_variables_imputed(data,y,candidates,k=1)[1][0]['reason']!='user edit'
    calls=[];real=DeLong.roc_auc
    def record(*args):calls.append(1);return real(*args)
    monkeypatch.setattr(DeLong,'roc_auc',record)
    data[-1].loc[0,'a']+=3
    VariableSelection.select_variables_imputed(data,y,candidates,k=1)
    assert calls


def test_vif_near_cutoff_uses_original_regressions(monkeypatch):
    import heavy_machinery.inferential_multivariate as oi
    rng=np.random.default_rng(2)
    x=rng.normal(size=(200,2));x-=x.mean(axis=0)
    q,_=np.linalg.qr(x)
    rho=np.sqrt(.8)
    values=np.column_stack([q[:,0],rho*q[:,0]+np.sqrt(1-rho*rho)*q[:,1]])
    count=[];real=oi.variance_inflation_factor
    def record(*args):count.append(1);return real(*args)
    monkeypatch.setattr(oi,'variance_inflation_factor',record)
    got=VariableSelection._vif_batch(values,5.)
    assert len(count)==2
    np.testing.assert_allclose(got,[5.,5.],rtol=1e-12)


def test_ranking_keeps_each_imputations_weight_when_reusing_duplicates():
    from sklearn.metrics import roc_auc_score
    data=make_case('fixed');data[1]['a']=-data[0]['a']
    y=data[0].y.to_numpy()
    weighted=[data[0],data[0],data[1]]
    _,audit=VariableSelection.select_variables_imputed(weighted,y,['a'],k=1)
    expected=np.mean([roc_auc_score(y,f.a) for f in weighted])
    assert audit[0]['auc']==pytest.approx(expected,abs=1e-15)


def test_fit_deduplication_never_merges_different_patients(monkeypatch):
    data=make_case('identical')[:2]
    data[1]=data[1].iloc[::-1]
    monkeypatch.setattr(ModelValidation,'_quiet_logit_fit',lambda *a,**k:pytest.fail('fit before identity check'))
    with pytest.raises(ValueError,match='same patients'):
        ModelValidation.validate_imputed_frames(data,'y',['a','b'],n_bootstrap=2)
