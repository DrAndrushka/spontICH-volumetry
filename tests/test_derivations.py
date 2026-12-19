"""Tests for the derived columns declared in library_of_stones/derivations.py."""

from __future__ import annotations

import pandas as pd
from library_of_stones.end_schema import ColSpec


def test_derivations_export_audit_without_obsolete_group_lists(tmp_path):
    from heavy_machinery.cleaning import YlivertainenCleaning as Cleaning
    cleaning = object.__new__(Cleaning)
    cleaning.output_root = tmp_path
    cleaning.df_rowfiltered = pd.DataFrame({'x': [1., 2.]})
    cleaning.schema_finalized = {'x': ColSpec('x', 'continuous')}
    from library_of_stones.derivations import DERIVE
    spec = DERIVE(name='twice', sources=['x'], formula=lambda df: df.x * 2,
                          formula_text='x * 2', kind='continuous')
    out = cleaning.apply_derivations([spec])
    assert out.twice.tolist() == [2., 4.]
    assert 'twice' in cleaning.schema_derived
    assert cleaning.derivation_log.name.tolist() == ['twice']
    assert (tmp_path / 'cleaning' / 'derivation_log.csv').exists()
