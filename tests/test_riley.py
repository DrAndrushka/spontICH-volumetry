"""Riley minimum sample size for a binary prediction model: the Python result equals R pmsampsize."""
import json
import shutil
import subprocess

import pandas as pd
import pytest

from heavy_machinery.inferential_multivariate import RileySampleSize as Riley

GRID = [(c, prev, p) for c in (0.65, 0.71, 0.80) for prev in (0.10, 79 / 310, 0.5) for p in (1, 3, 9, 27)]


def _pmsampsize(grid):
    """pmsampsize's criteria for every (C, prevalence, parameters), or skip when R or the package is missing."""
    if shutil.which("Rscript") is None:
        pytest.skip("needs R")
    rows = ";".join(f"c({c},{prev},{p})" for c, prev, p in grid)
    code = ("suppressMessages(library(pmsampsize)); out <- lapply(list(" + rows.replace(";", ",") + "), function(g) {"
            "r <- pmsampsize(type='b', cstatistic=g[1], parameters=g[3], prevalence=g[2]);"
            "c(r$results_table[1:4,1], r$rsquared)}); cat(jsonlite::toJSON(out, digits=NA))")
    run = subprocess.run(["Rscript", "-e", code], capture_output=True, text=True)
    if run.returncode != 0 and "pmsampsize" in run.stderr:
        pytest.skip("needs the R package pmsampsize (renv.lock)")
    assert run.returncode == 0, run.stderr
    return json.loads(run.stdout)


def test_matches_pmsampsize():
    """Given pmsampsize's R², every criterion's sample size is the same. Its R² is a one-million-patient
    simulation whose 4th decimal moves with the seed (0.0256–0.0262 for C 0.65, prevalence 0.10); ours is
    the exact value it estimates, so it agrees within that noise."""
    for (c, prev, p), (n1, n2, n3, n, r2) in zip(GRID, _pmsampsize(GRID)):
        ours = Riley.required(p, prev, r2)
        assert (ours["n_shrinkage"], ours["n_optimism"], ours["n_intercept"], ours["n"]) == (n1, n2, n3, n), (c, prev, p)
        assert Riley.r2_from_c(c, prev) == pytest.approx(r2, abs=8e-4), (c, prev)


def test_max_parameters_is_the_largest_that_fits():
    r2 = Riley.r2_from_c(0.71, 79 / 310)
    p = Riley.max_parameters(310, 79 / 310, 0.71)
    assert Riley.required(p, 79 / 310, r2)["n"] <= 310 < Riley.required(p + 1, 79 / 310, r2)["n"]
    assert Riley.max_parameters(100, 0.25, 0.71) == 0           # too small for even the intercept criterion


def test_model_checks_mark_models_over_the_riley_limit(monkeypatch):
    from library_of_stones import models
    from heavy_machinery.inferential_multivariate import YlivertainenInferenceMultivariate
    monkeypatch.setattr(models, "RILEY_ANTICIPATED_C", 0.71, raising=False)
    engine = YlivertainenInferenceMultivariate.__new__(YlivertainenInferenceMultivariate)
    from heavy_machinery.design import YlivertainenPlotStyle
    engine.plots = YlivertainenPlotStyle(profile="general")
    engine._tables = {"model_checks": pd.DataFrame({"target": ["y", "y"], "model_id": ["small", "big"],
                                                    "n": [310, 310], "events": [79, 79], "predictors": [3, 9],
                                                    "epv": [26.3, 8.8], "max_vif": [1.2, 2.0],
                                                    "max_vif_predictor": ["a", "b"]})}
    table = engine.model_checks
    assert "epv" not in table.columns
    assert table["riley_max_predictors"].tolist() == [str(Riley.max_parameters(310, 79 / 310, 0.71))] * 2
    assert table["within_riley"].tolist() == ["Yes", "No ⚠️"]
    monkeypatch.setattr(models, "RILEY_ANTICIPATED_C", None)
    assert "epv" in engine.model_checks.columns                 # no anticipated C declared: EPV as before


def test_selection_k_is_the_riley_maximum_whenever_c_is_set(monkeypatch):
    from library_of_stones import models
    from heavy_machinery.inferential_multivariate import YlivertainenInferenceMultivariate as Inf
    y = pd.Series([1] * 79 + [0] * 231)
    riley = Riley.max_parameters(310, 79 / 310, 0.80)
    monkeypatch.setattr(models, "RILEY_ANTICIPATED_C", 0.80, raising=False)
    assert Inf._selection_k(y) == riley
    with pytest.warns(UserWarning, match="Riley"):
        assert Inf._selection_k(y, riley + 3) == riley           # a different MODEL_SELECTION_K follows Riley
    monkeypatch.setattr(models, "RILEY_ANTICIPATED_C", None)
    assert Inf._selection_k(y) == 6 and Inf._selection_k(y, 4) == 4   # no Riley: the setting, else 6


def test_table_is_pmsampsize_results_table_at_the_maximum():
    """The Methods numbers: pmsampsize's results table for the most parameters this cohort supports."""
    table = Riley.table(310, 79, 0.71)
    p = Riley.max_parameters(310, 79 / 310, 0.71)
    assert table.index.tolist() == ["Shrinkage ≥ 0.9", "Optimism in R² ≤ 0.05", "Overall risk ± 0.05", "Final"]
    assert (table["Parameters"] == p).all() and table.loc["Final", "Required n"] <= 310
    assert table.loc["Final", "Required n"] == table["Required n"].iloc[:3].max()


def test_flow_prices_each_rule_and_names_the_one_that_decides():
    """The flowchart's numbers: each rule's patients per parameter, the fixed floor, and which rule binds."""
    f = Riley.flow(310, 79, 0.71)
    assert f["max_parameters"] == 3 and round(f["explained_share"], 2) == .15
    assert round(f["per_parameter"]["shrinkage"]) == 81 and round(f["per_parameter"]["optimism"]) == 27
    assert f["floor"] == 292
    rows = {r["parameters"]: r for r in f["rows"]}
    assert (rows[3]["shrinkage"], rows[3]["optimism"], rows[3]["intercept"], rows[3]["decides"]) == (245, 83, 292, "intercept")
    assert (rows[4]["shrinkage"], rows[4]["optimism"], rows[4]["n"], rows[4]["decides"]) == (326, 110, 326, "shrinkage")
    assert [r["parameters"] for r in Riley.flow(100, 25, 0.71)["rows"]] == [1]   # not even one parameter fits


def test_sample_size_draws_the_flowchart_of_what_each_number_means(monkeypatch):
    from library_of_stones import models
    from heavy_machinery.inferential_multivariate import YlivertainenInferenceMultivariate
    from heavy_machinery.design import YlivertainenPlotStyle
    monkeypatch.setattr(models, "RILEY_ANTICIPATED_C", 0.71, raising=False)
    engine = YlivertainenInferenceMultivariate.__new__(YlivertainenInferenceMultivariate)
    engine.plots = YlivertainenPlotStyle(profile="general")
    engine.imputed_frames = [pd.DataFrame({"y": [1] * 79 + [0] * 231})]
    engine._outcome = lambda: "y"
    fig = engine.sample_size
    texts = " ".join(t.get_text() for t in fig.findobj(lambda a: hasattr(a, "get_text")) if t.get_text())
    for part in ("310 patients", "81 patients", "27 patients", "292", "326", "110", "Most your data support: 3 parameters"):
        assert part in texts, part
    import matplotlib.pyplot as plt
    plt.close(fig)
