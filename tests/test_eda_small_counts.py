"""Small counts in the EDA yes/no tables: exact P and exact OR interval, no OR from an empty cell."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact
from scipy.stats.contingency import odds_ratio

from heavy_machinery.eda import YlivertainenEDA as EDA
from library_of_stones.end_schema import ColSpec


def _run(monkeypatch, target, sign):
    from library_of_stones import models
    common = np.arange(len(target)) % 2 == 0
    frame = pd.DataFrame({"t": target, "sign": sign, "common": common})
    schema = {"t": ColSpec("t", "binary"), "sign": ColSpec("sign", "binary"), "common": ColSpec("common", "binary")}
    monkeypatch.setattr(models, "EDA_PREDICTORS", [EDA.PREDICTOR("sign", positive_class=True),
                                                   EDA.PREDICTOR("common", positive_class=True)])
    engine = EDA(SimpleNamespace(df_postderivation=frame, schema_derived=schema), target="t", positive_class=True)
    engine.run()
    return engine


def _small(tp=4, fp=2, fn=48, tn=70):
    """A rare sign (6 patients): expected count with the sign and the outcome below 5, no zero cell."""
    target = np.r_[np.ones(tp), np.zeros(fp), np.ones(fn), np.zeros(tn)].astype(bool)
    sign = np.r_[np.ones(tp + fp), np.zeros(fn + tn)].astype(bool)
    return target, sign


def _central_fisher(tp, fp, fn, tn):
    table = [[tp, fp], [fn, tn]]
    return min(1.0, 2 * min(fisher_exact(table, alternative="less")[1], fisher_exact(table, alternative="greater")[1]))


def test_small_expected_count_gives_exact_p_and_exact_or_interval(monkeypatch):
    rows = _run(monkeypatch, *_small()).results.set_index("predictor")
    r = rows.loc["sign"]
    exact = odds_ratio([[4, 2], [48, 70]], kind="conditional")
    assert r.p_test == "Fisher"
    assert abs(r.p - _central_fisher(4, 2, 48, 70)) < 1e-12
    assert abs(r.OR - exact.statistic) < 1e-9
    assert abs(r.OR_lo - exact.confidence_interval().low) < 1e-9
    assert abs(r.OR_hi - exact.confidence_interval().high) < 1e-9
    assert rows.loc["common", "p_test"] == "Wald"


def test_exact_p_and_exact_interval_always_agree_about_crossing_one():
    rng = np.random.default_rng(7)
    for _ in range(300):
        tp, fp, fn, tn = (int(v) for v in rng.integers(1, 12, 4))
        p, (lo, hi) = EDA._exact_or(tp, fp, fn, tn)[2], EDA._exact_or(tp, fp, fn, tn)[1]
        assert (p < 0.05) == (lo > 1 or hi < 1), (tp, fp, fn, tn, p, lo, hi)


def test_an_empty_cell_shows_no_or_or_lr_but_keeps_the_proportions(monkeypatch):
    engine = _run(monkeypatch, *_small(tp=0, fp=3, fn=52, tn=69))
    r = engine.results.set_index("predictor").loc["sign"]
    assert np.isnan(r.OR) and np.isnan(r.OR_lo) and np.isnan(r.lr_pos) and np.isnan(r.lr_neg)
    assert r.sensitivity == 0 and np.isfinite(r.specificity)
    # No OR or CI to agree with: the usual two-sided Fisher P, as R's fisher.test() prints.
    assert r.p_test == "Fisher" and abs(r.p - fisher_exact([[0, 3], [52, 69]])[1]) < 1e-12
    assert abs(r.p - _central_fisher(0, 3, 52, 69)) > 1e-6
    row = engine.binary.set_index("Feature").loc["Sign"]
    assert row["OR (95% CI)"] == "— (0 of 3 t)"
    assert row["LR+ (95% CI)"] == "—" and row["LR− (95% CI)"] == "—"
    assert row["Raw P"].endswith("(Fisher)")
    assert row["Notes"].startswith("No OR or LR: 0 of 3 t. Se, Sp, PPV and NPV are valid. P: Fisher's exact test.")
    assert "+0.5" not in row["Notes"]


def test_small_count_note_and_p_cell(monkeypatch):
    row = _run(monkeypatch, *_small()).binary.set_index("Feature").loc["Sign"]
    assert row["Raw P"].endswith("(Fisher)")
    assert row["Notes"].startswith("Few patients: P and OR CI from Fisher's exact test.")
    common = _run(monkeypatch, *_small()).binary.set_index("Feature").loc["Common"]
    assert "(Fisher)" not in common["Raw P"]
