"""Predictors built from the target, the target itself and outcome columns leave EDA and inference."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from heavy_machinery.cleaning import leaky_predictors
from heavy_machinery.eda import YlivertainenEDA as EDA
from heavy_machinery.inferential_multivariate import YlivertainenInferenceMultivariate as Inf
from library_of_stones.end_schema import ColSpec

LOG = pd.DataFrame({"name": ["grp", "severe", "event"],
                    "sources": [["gcs"], ["gcs"], ["discharge"]]})


def _settings():
    return [EDA.PREDICTOR("vol", log_transform=False), EDA.PREDICTOR("gcs", log_transform=False),
            EDA.PREDICTOR("severe", positive_class=True, redundant=True),
            EDA.PREDICTOR("score", log_transform=False, built_from=["age", "gcs", "vol"])]


def test_leaky_predictors_follow_sources_siblings_and_built_from():
    assert leaky_predictors("grp", LOG, _settings()) == {"gcs", "severe", "score"}
    assert leaky_predictors("event", LOG, _settings()) == {"discharge"}
    assert leaky_predictors("vol", None, _settings()) == {"score"}


def _cleaning(n=80):
    rng = np.random.default_rng(3)
    gcs = rng.integers(3, 16, n).astype(float)
    frame = pd.DataFrame({"vol": rng.gamma(2, 10, n), "gcs": gcs, "severe": gcs <= 8,
                          "score": rng.integers(0, 5, n).astype(float),
                          "event": rng.uniform(size=n) < 0.4, "discharge": gcs})
    schema = {"vol": ColSpec("vol", "continuous"), "gcs": ColSpec("gcs", "continuous"),
              "severe": ColSpec("severe", "binary"), "score": ColSpec("score", "continuous"),
              "event": ColSpec("event", "binary"), "discharge": ColSpec("discharge", "continuous")}
    return SimpleNamespace(df_postderivation=frame, schema_derived=schema, derivation_log=LOG)


def test_eda_leaves_out_predictors_built_from_the_target(monkeypatch, capsys):
    from library_of_stones import models
    monkeypatch.setattr(models, "EDA_PREDICTORS", _settings())
    eda = EDA(_cleaning(), target="severe", positive_class=True)
    eda.run()
    assert {"gcs", "score"}.isdisjoint(set(eda.results.predictor))
    assert "vol" in set(eda.results.predictor)
    out = capsys.readouterr().out
    assert "🚫" in out and "gcs" in out and "score" in out


def test_inference_drops_whole_models_and_candidates_that_leak(monkeypatch, capsys):
    from library_of_stones import models
    monkeypatch.setattr(models, "EDA_PREDICTORS", _settings())
    monkeypatch.setattr(models, "LITERATURE_MODEL_VARIANTS", [])
    monkeypatch.setattr(models, "EXPERIMENTAL_MODEL_VARIANTS", [
        dict(id="clean", predictors=["vol"]), dict(id="leaks", predictors=["vol", "gcs"])])
    monkeypatch.setattr(models, "MODEL_SELECTION_CANDIDATES", ["vol", "gcs", "score"])
    cleaning = _cleaning()
    engine = Inf([cleaning.df_postderivation], cleaning, resamples=10, target="severe")
    seen = {}

    def select(literature, experimental, candidates, target, positive_class=None, k=None):
        seen.update(experimental=experimental, candidates=candidates, target=target)
        return [], []
    monkeypatch.setattr(engine, "_select_notebook_models", select)
    monkeypatch.setattr(engine, "_run_inferential", lambda **kw: pd.DataFrame())
    engine._calculate()
    assert [v["id"] for v in seen["experimental"]] == ["clean"]
    assert seen["experimental"][0]["target"] == "severe"
    assert seen["candidates"] == ["vol"] and seen["target"] == "severe"
    out = capsys.readouterr().out
    assert "🚫" in out and "leaks" in out and "gcs" in out


def test_the_notebook_target_is_part_of_the_saved_results_check():
    cleaning = _cleaning()
    a = Inf([cleaning.df_postderivation], cleaning, target="severe", resamples=1000)._cache_components()
    b = Inf([cleaning.df_postderivation], cleaning, target="event", resamples=1000)._cache_components()
    assert a["request"] != b["request"]


def test_the_target_is_never_its_own_predictor(monkeypatch, capsys):
    from library_of_stones import models
    monkeypatch.setattr(models, "EDA_PREDICTORS", [*_settings(), EDA.PREDICTOR("event", positive_class=True)])
    monkeypatch.setattr(models, "LITERATURE_MODEL_VARIANTS", [])
    monkeypatch.setattr(models, "EXPERIMENTAL_MODEL_VARIANTS", [dict(id="circular", predictors=["vol", "event"])])
    monkeypatch.setattr(models, "MODEL_SELECTION_CANDIDATES", ["vol", "event"])
    cleaning = _cleaning()
    engine = Inf([cleaning.df_postderivation], cleaning, resamples=10, target="event")
    seen = {}
    monkeypatch.setattr(engine, "_select_notebook_models",
                        lambda lit, exp, cand, target, positive_class=None, k=None: (seen.update(exp=exp, cand=cand), ([], []))[1])
    monkeypatch.setattr(engine, "_run_inferential", lambda **kw: pd.DataFrame())
    engine._calculate()
    assert seen["exp"] == [] and seen["cand"] == ["vol"]
    out = capsys.readouterr().out
    assert "circular dropped" in out and "event" in out


def _with_outcome():
    return [*_settings(), EDA.PREDICTOR("event", positive_class=True, outcome=True)]


def test_an_outcome_column_leaves_eda_for_every_other_target(monkeypatch, capsys):
    from library_of_stones import models
    monkeypatch.setattr(models, "EDA_PREDICTORS", _with_outcome())
    eda = EDA(_cleaning(), target="severe", positive_class=True)
    eda.run()
    assert "event" not in set(eda.results.predictor) and "vol" in set(eda.results.predictor)
    assert "🚫 EDA left out event: an outcome, not a predictor." in capsys.readouterr().out


def test_an_outcome_column_is_never_a_predictor_in_inference(monkeypatch, capsys):
    from library_of_stones import models
    monkeypatch.setattr(models, "EDA_PREDICTORS", _with_outcome())
    monkeypatch.setattr(models, "LITERATURE_MODEL_VARIANTS", [])
    monkeypatch.setattr(models, "EXPERIMENTAL_MODEL_VARIANTS", [
        dict(id="clean", predictors=["vol"]), dict(id="uses_outcome", predictors=["vol", "event"])])
    monkeypatch.setattr(models, "MODEL_SELECTION_CANDIDATES", ["vol", "event"])
    cleaning = _cleaning()
    seen = {}
    for target in ("severe", "event"):
        engine = Inf([cleaning.df_postderivation], cleaning, resamples=10, target=target)
        monkeypatch.setattr(engine, "_select_notebook_models",
                            lambda lit, exp, cand, t, positive_class=None, k=None: (seen.update({t: (exp, cand)}), ([], []))[1])
        monkeypatch.setattr(engine, "_run_inferential", lambda **kw: pd.DataFrame())
        engine._calculate()
    assert [v["id"] for v in seen["severe"][0]] == ["clean"] and seen["severe"][1] == ["vol"]
    assert seen["event"][1] == ["vol"]                      # as the target it is the outcome, not a predictor
    out = capsys.readouterr().out
    assert "🚫 Model uses_outcome dropped: event (an outcome)." in out


def test_lab_columns_are_outcomes():
    # A lab result is known only after the outcome: listed, it must never predict the stage.
    from library_of_stones import models
    text = Path(models.__file__).read_text()
    for name in ("lab_pct", "lab_invasion", "lab_necrosis"):
        line = next(l for l in text.splitlines() if f"PREDICTOR('{name}'" in l)
        assert "outcome=True" in line, line
