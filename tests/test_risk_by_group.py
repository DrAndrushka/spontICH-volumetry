"""F3: each model's predicted risk split by a column of the cohort (e.g. WHO grade 1 / 2 / 3)."""
import numpy as np
import pandas as pd
import pytest
from heavy_machinery.design import YlivertainenPlotStyle
from heavy_machinery.inferential_multivariate import ModelValidation, YlivertainenInferenceMultivariate as Inf


def _inference(n=60):
    obj = Inf.__new__(Inf)
    obj.plots = YlivertainenPlotStyle(profile="general")
    obj._outcome = lambda: "y"
    grade = pd.Series(["1"] * (n - 15) + ["2"] * 12 + ["3"] * 3)
    obj.imputed_frames = [pd.DataFrame({"who_grade": grade})]
    risk = grade.map({"1": .1, "2": .4, "3": .7}).to_numpy() + np.linspace(-.05, .05, n)
    obj.validation_results = {f"y/{m}": dict(n=n, events=15, metrics=[dict(metric="AUC", apparent=.7, optimism_corrected=a)],
                                             instability=ModelValidation._instability_summary(risk, np.tile(risk, (5, 1))))
                              for m, a in (("first", .7), ("second", .65))}
    return obj


def test_table_gives_median_and_iqr_risk_per_group_with_n():
    table = _inference().risk_by("who_grade").set_index("Model")
    assert list(table.columns) == ["who_grade 1 (n = 45)", "who_grade 2 (n = 12)", "who_grade 3 (n = 3)"]
    low, high = (float(table.loc["first", c].split()[0]) for c in ("who_grade 1 (n = 45)", "who_grade 3 (n = 3)"))
    assert low < .15 and high > .6


def test_risks_saved_for_other_patients_are_refused():
    obj = _inference()
    obj.imputed_frames = [obj.imputed_frames[0].iloc[:-1]]
    with pytest.raises(ValueError, match="patients"):
        obj.risk_by("who_grade")


def test_plot_shows_every_patient_per_group_with_n_under_each_group():
    obj = _inference()
    fig, title, legend = obj.plots.plot_risk_by(obj, "who_grade")
    axes = [ax for ax in fig.axes if ax.has_data()]
    assert len(axes) == 2 and title and "median" in legend
    labels = [t.get_text() for t in axes[0].get_xticklabels()]
    assert labels == ["1\nn = 45", "2\nn = 12", "3\nn = 3"]
    assert sum(len(c.get_offsets()) for c in axes[0].collections) == 60


def test_performance_by_group_gives_auc_with_ci_and_observed_over_expected():
    obj = _inference(200)
    rng = np.random.default_rng(5)
    frame = obj.imputed_frames[0]
    risk = np.asarray(obj.validation_results["y/first"]["instability"]["original"])
    frame["y"] = rng.random(200) < risk
    frame["sex"] = np.where(np.arange(200) % 2, "female", "male")
    frame["age"] = np.linspace(30, 90, 200)
    table = obj.performance_by("sex")
    assert list(table.columns) == ["Model", "Group", "Patients", "Events", "AUC (95% CI)", "Observed / expected"]
    first = table[table.Model == "first"].set_index("Group")
    assert list(first.index) == ["sex female", "sex male"] and first.Patients.tolist() == [100, 100]
    events = int(frame.y[frame.sex == "female"].sum())
    assert first.loc["sex female", "Events"] == events
    assert first.loc["sex female", "Observed / expected"] == f"{events} / {risk[frame.sex.eq('female').to_numpy()].sum():.1f}"
    ages = obj.performance_by("age", cut=65)
    assert list(ages[ages.Model == "first"].Group) == ["age < 65", "age ≥ 65"]
