"""Explicit predictor selection is independent of DDA visibility and provenance."""
from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest
from statsmodels.stats.multitest import multipletests
from heavy_machinery.eda import YlivertainenEDA as EDA
from library_of_stones.end_schema import ColSpec


def test_list_membership_and_redundancy_control_eda(tmp_path, monkeypatch):
    from library_of_stones import models
    from dataclasses import fields
    assert 'active' not in {f.name for f in fields(EDA.PREDICTOR)}
    rng=np.random.default_rng(39)
    frame=pd.DataFrame({n:rng.integers(0,2,90).astype(bool) for n in ['outcome','source','derived','redundant','off']})
    cleaning=SimpleNamespace(df_postderivation=frame,schema_derived={n:ColSpec(n,'binary') for n in frame},
        derived_dependencies={'derived':['source'],'redundant':['source']},
        derivation_columns={'dda':[]},hidden_sources=['source'])
    monkeypatch.setattr(models,'EDA_PREDICTORS',[
        EDA.PREDICTOR('source'),EDA.PREDICTOR('derived'),
        EDA.PREDICTOR('redundant',redundant=True)])
    engine=EDA(cleaning,target='outcome',positive_class=True);engine.run()
    result=engine.results.set_index('predictor')
    assert set(result.index)=={'source','derived','redundant'}
    assert result.loc[['source','derived'],'p_holm'].to_numpy()==pytest.approx(multipletests(result.loc[['source','derived'],'p'],method='holm')[1])
    assert pd.isna(result.loc['redundant','p_holm']) and pd.notna(result.loc['redundant','p'])
    assert 'Family' not in engine.binary.columns
    assert 'family' not in engine.results.columns


def test_halo_index_is_inside_the_holm_family():
    """Decided 2026-11-11: it asks its own question (halo for the lesion size) and is shown with a P."""
    from library_of_stones import models
    family = [p.name for p in models.EDA_PREDICTORS if not p.redundant and not p.skip_eda_and_selection]
    assert "halo_index" in family and len(family) == 27


def test_an_empty_p_is_announced_with_the_smaller_family_size(capsys):
    """A missing P drops out of m and makes every other Holm P smaller; that must never be silent."""
    out = pd.DataFrame({"target": ["y", "y", "y"], "predictor": ["a", "b", "c"],
                        "p": [0.01, float("nan"), 0.04]})
    done = EDA._apply_holm(out, holm_family=["a", "b", "c"])
    assert "no P for b, so m = 2 instead of 3" in capsys.readouterr().out
    assert done["p_holm"].dropna().tolist() == pytest.approx([0.02, 0.04])
    EDA._apply_holm(out.drop(index=1), holm_family=["a", "c"])
    assert capsys.readouterr().out == ""
