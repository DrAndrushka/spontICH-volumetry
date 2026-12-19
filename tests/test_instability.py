"""F4: prediction instability (Riley & Collins 2023): each patient's risk from the 1,000 bootstrap models."""
import numpy as np
import pandas as pd
from heavy_machinery.design import YlivertainenPlotStyle
from heavy_machinery.inferential_multivariate import ModelValidation, YlivertainenInferenceMultivariate as Inf


def test_summary_gives_each_patients_bootstrap_range_and_mean_absolute_prediction_error():
    original = np.array([.2, .5])
    draws = np.array([[.1, .5], [.3, .6], [.2, .4], [.2, .5]])
    s = ModelValidation._instability_summary(original, draws)
    assert np.allclose(s["mape"], [.05, .05]) and np.isclose(s["mape_mean"], .05)
    assert np.allclose(s["lo"], np.percentile(draws, 2.5, axis=0)) and np.allclose(s["hi"], np.percentile(draws, 97.5, axis=0))
    assert s["original"] == [.2, .5]


def test_validation_saves_every_patients_instability():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"x": rng.normal(size=200), "z": rng.normal(size=200)})
    df["y"] = (rng.random(200) < 1 / (1 + np.exp(-df.x))).astype(int)
    res = ModelValidation.validate_imputed_frames([df], "y", ["x", "z"], n_bootstrap=40)
    s = res["instability"]
    assert len(s["original"]) == len(s["lo"]) == len(s["mape"]) == 200
    assert np.allclose(s["original"], res["_predictions"][0]) and 0 < s["mape_mean"] < s["mape_p90"]


def _inference(models):
    obj = Inf.__new__(Inf)
    obj.plots = YlivertainenPlotStyle(profile="general")
    obj._outcome = lambda: "y"
    rng = np.random.default_rng(1)
    obj.validation_results = {}
    for name, spread in models.items():
        original = rng.uniform(.05, .8, 120)
        draws = np.clip(original + rng.normal(0, spread, (200, 120)), 0, 1)
        obj.validation_results[f"y/{name}"] = dict(n=120, events=30, imputations=2, bootstrap_resamples=200,
            metrics=[dict(metric="AUC", apparent=.7, optimism_corrected=.68)],
            instability=ModelValidation._instability_summary(original, draws))
    return obj


def test_table_gives_mean_and_90th_percentile_mape_per_model():
    table = _inference({"steady": .02, "shaky": .1}).instability.set_index("Model")
    assert list(table.columns) == ["MAPE", "MAPE 90th percentile"]
    assert float(table.loc["shaky", "MAPE"]) > float(table.loc["steady", "MAPE"])


def test_plot_draws_one_panel_per_model_with_n_and_mape():
    fig, title, legend = _inference({"steady": .02, "shaky": .1}).plots.plot_instability(_inference({"steady": .02, "shaky": .1}))
    axes = [ax for ax in fig.axes if ax.has_data()]
    assert len(axes) == 2 and title and "MAPE" in legend
    titles = [ax.get_title() for ax in axes]
    assert all("n = 120" in t and "MAPE" in t for t in titles)
