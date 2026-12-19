"""S3: fit on the earlier patients, test the frozen model once on the later ones."""
import numpy as np
import pandas as pd
from heavy_machinery.design import YlivertainenPlotStyle
from heavy_machinery.inferential_multivariate import ModelValidation, YlivertainenInferenceMultivariate as Inf


def _cohort(n=400, seed=0):
    rng = np.random.default_rng(seed)
    year = np.repeat([2018, 2019, 2020, 2021], n // 4)
    x, noise = rng.normal(size=n), rng.normal(size=n)
    shift = np.where(year >= 2020, -1.0, 0.0)          # fewer events later: a prevalence drop
    y = (rng.random(n) < 1 / (1 + np.exp(-(-.5 + 1.2 * x + shift)))).astype(int)
    frame = pd.DataFrame({"y": y, "x": x, "noise": noise, "year": year})
    return [frame, frame.assign(noise=noise * .9)]


def test_frozen_model_keeps_ranking_but_overpredicts_after_a_prevalence_drop():
    frames = _cohort()
    t = ModelValidation.temporal_validation(frames, frames, ["x"], "y", ("year", 2020))
    assert (t["n_fit"], t["n_test"]) == (200, 200) and t["predictors"] == ["x"]
    assert .7 < t["auc"] < 1 and t["auc_ci"][0] < t["auc"] < t["auc_ci"][1]
    assert t["expected"] > t["observed"] and t["citl"] < 0


def test_too_few_events_in_a_period_is_skipped_with_the_reason():
    frames = [f.assign(y=np.where(f.year >= 2020, 0, f.y)).assign(y=lambda d: d.y.where(~((d.year >= 2020) & (d.index % 50 == 0)), 1))
              for f in _cohort()]
    t = ModelValidation.temporal_validation(frames, frames, ["x"], "y", ("year", 2020))
    assert "skipped" in t and "events" in t["skipped"]


def test_a_missing_split_column_is_skipped_not_raised():
    frames = _cohort()
    t = ModelValidation.temporal_validation(frames, frames, ["x"], "y", ("visit_year", 2020))
    assert "visit_year" in t["skipped"]


def test_selected_models_choose_their_predictors_on_the_earlier_patients_only():
    frames = _cohort()
    t = ModelValidation.temporal_validation(frames, frames, ["noise"], "y", ("year", 2020), candidates=["x", "noise"], k=1)
    assert t["predictors"] == ["x"]


def test_table_shows_each_models_later_period_performance():
    obj = Inf.__new__(Inf)
    obj.plots = YlivertainenPlotStyle(profile="general")
    frames = _cohort()
    obj.validation_results = {"y/one": {"temporal": ModelValidation.temporal_validation(frames, frames, ["x"], "y", ("year", 2020))},
                              "y/old": {"metrics": []}}
    table = obj.temporal
    assert list(table.Model) == ["one"]
    assert list(table.columns) == ["Model", "Fit", "Test", "AUC (95% CI)", "Calibration slope",
                                   "Calibration-in-the-large", "Observed / expected events"]
    assert table.loc[0, "Fit"] == "year < 2020: 200 patients, " + str(int(frames[0].y[frames[0].year < 2020].sum())) + " events"
