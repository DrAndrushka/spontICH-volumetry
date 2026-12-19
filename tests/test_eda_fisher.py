"""Small counts get an exact test automatically: Fisher (2×2) or Fisher–Freeman–Halton (2 × k groups)."""

from __future__ import annotations

from math import comb
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact

from heavy_machinery.eda import YlivertainenEDA as EDA
from library_of_stones.end_schema import ColSpec


def _eda(monkeypatch, target_values, target_spec, positive):
    from library_of_stones import models
    rare = np.r_[np.ones(3), np.zeros(len(target_values) - 3)].astype(bool)
    common = np.arange(len(target_values)) % 2 == 0
    frame = pd.DataFrame({"t": target_values, "rare": rare, "common": common})
    schema = {"t": target_spec, "rare": ColSpec("rare", "binary"), "common": ColSpec("common", "binary")}
    monkeypatch.setattr(models, "EDA_PREDICTORS", [EDA.PREDICTOR("rare", positive_class=True),
                                                   EDA.PREDICTOR("common", positive_class=True)])
    engine = EDA(SimpleNamespace(df_postderivation=frame, schema_derived=schema), target="t", positive_class=positive)
    engine.run()
    return engine.results.set_index("predictor")


def test_yes_no_target_uses_fisher_when_counts_are_small(monkeypatch):
    died = np.r_[np.zeros(3), np.ones(52), np.zeros(69)].astype(bool)   # rare sign: 0 of 3 died
    rows = _eda(monkeypatch, died, ColSpec("t", "binary"), True)
    expected = fisher_exact([[0, 3], [52, 69]])[1]
    assert abs(rows.loc["rare", "p"] - expected) < 1e-9
    assert "Fisher" in rows.loc["rare", "note"]
    assert "Fisher" not in rows.loc["common", "note"]


def _ffh_exact(cases, groups):
    """Exact Fisher–Freeman–Halton p for `cases` positives spread over groups of the given sizes."""
    n = sum(groups)
    def prob(split):
        out = comb(n, cases) ** -1
        for k, g in zip(split, groups):
            out *= comb(g, k)
        return out
    splits = [(a, b, cases - a - b) for a in range(cases + 1) for b in range(cases + 1 - a)]
    observed = prob((cases, 0, 0))
    return sum(prob(s) for s in splits if prob(s) <= observed * (1 + 1e-9))


def test_ordinal_target_uses_fisher_freeman_halton_when_counts_are_small(monkeypatch):
    levels = ["mild", "moderate", "severe"]
    codes = np.r_[np.zeros(66), np.ones(23), np.full(35, 2)].astype(int)   # 3 rare cases, all mild
    grade = pd.Categorical.from_codes(codes, levels, ordered=True)
    rows = _eda(monkeypatch, grade, ColSpec("t", "ordinal", ordered_levels=levels), None)
    assert rows.loc["rare", "test"] == "Fisher–Freeman–Halton"
    assert abs(rows.loc["rare", "p"] - _ffh_exact(3, [66, 23, 35])) < 0.01
    assert rows.loc["common", "test"] == "χ²"
