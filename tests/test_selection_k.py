"""The top-k model size comes from models.py (MODEL_SELECTION_K); 6 when it is not set."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from heavy_machinery.inferential_multivariate import YlivertainenInferenceMultivariate as Inf
from library_of_stones.end_schema import ColSpec

CANDIDATES = ["a", "b", "c", "d", "e"]


def _engine():
    rng = np.random.default_rng(4)
    n = 120
    frame = pd.DataFrame({c: rng.normal(size=n) for c in CANDIDATES})
    risk = frame["a"] * 1.2 + frame["b"] * 0.8 + frame["c"] * 0.5
    frame["event"] = rng.uniform(size=n) < 1 / (1 + np.exp(-risk))
    schema = {"event": ColSpec("event", "binary"), **{c: ColSpec(c, "continuous") for c in CANDIDATES}}
    return Inf([frame], schema, resamples=20, target="event")


def test_top_k_model_takes_its_size_and_name_from_k():
    variants, _ = _engine()._select_notebook_models([], [], CANDIDATES, "event", True, k=3)
    top = next(v for v in variants if v.model_id.startswith("top_") and v.model_id != Inf.TOP_1_ID)
    assert top.model_id == "top_3_variables" and len(top.predictors) == 3


def test_without_a_setting_the_top_k_model_stays_six():
    variants, _ = _engine()._select_notebook_models([], [], CANDIDATES, "event", True)
    assert "top_6_variables" in {v.model_id for v in variants}


def test_any_top_n_model_is_reselected_inside_every_draw(tmp_output):
    engine = _engine()
    variants, candidates = engine._select_notebook_models([], [], CANDIDATES, "event", True, k=3)
    Inf._run_inferential(engine.imputed_frames, engine.schema, targets=["event"], variants=variants,
                         positive_class={"event": True}, output_root=tmp_output, n_bootstrap=20,
                         selection_candidates=candidates)
    saved = json.loads((tmp_output / "inferential" / "tables" / "validation_by_model.json").read_text())
    assert "selection_counts" in saved["event/top_3_variables"]
    assert "selection_counts" in saved["event/top_1_variable"]


def test_fingerprint_covers_k(monkeypatch):
    from library_of_stones import models
    engine = Inf([pd.DataFrame({"x": [1.0]})], {}, target="x", resamples=1000)
    monkeypatch.setattr(models, "MODEL_SELECTION_K", 3, raising=False)
    before = engine._cache_components()
    monkeypatch.setattr(models, "MODEL_SELECTION_K", 4)
    assert engine._cache_components()["request"] != before["request"]


def test_models_py_keeps_six():
    from library_of_stones import models
    assert models.MODEL_SELECTION_K == 6


def test_a_fixed_k_wins_over_the_riley_maximum(monkeypatch):
    """A sensitivity analysis (complete case) refits the main analysis' top-k model, not one sized for its subset."""
    from library_of_stones import models
    monkeypatch.setattr(models, "RILEY_ANTICIPATED_C", 0.71, raising=False)
    engine = _engine()
    riley = Inf._selection_k(engine.imputed_frames[0]["event"])
    assert riley != 3
    fixed = Inf(engine.imputed_frames, engine.schema, resamples=20, target="event", selection_k=3)
    variants, _ = fixed._select_notebook_models([], [], CANDIDATES, "event", True, k=None)
    assert "top_3_variables" in {v.model_id for v in variants}


def test_a_k_of_one_adds_no_second_top_1_model():
    variants, _ = _engine()._select_notebook_models([], [], CANDIDATES, "event", True, k=1)
    tops = [v.model_id for v in variants if v.model_id.startswith("top_")]
    assert tops == [Inf.TOP_1_ID]


def test_the_top_k_of_saved_results_and_the_fixed_k_in_the_fingerprint():
    engine = Inf([pd.DataFrame({"x": [1.0]})], {}, target="x", resamples=1000)
    engine.results = pd.DataFrame({"model_id": ["top_1_variable", "top_3_variables", "spille_2020"]})
    assert engine.top_k == 3
    fixed = Inf([pd.DataFrame({"x": [1.0]})], {}, target="x", resamples=1000, selection_k=3)
    assert fixed._cache_components()["request"] != engine._cache_components()["request"]
