"""Inference with an ordered multi-level target: pooled proportional-odds ORs and the Brant test."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit
from statsmodels.miscmodels.ordinal_model import OrderedModel

from heavy_machinery.inferential_multivariate import YlivertainenInferenceMultivariate as Inf
from library_of_stones.end_schema import ColSpec

LEVELS = ["mild", "moderate", "severe"]


def _ordinal_frame(n=400, seed=21, proportional=True):
    rng = np.random.default_rng(seed)
    x, noise = rng.normal(size=n), rng.normal(size=n)
    flag = rng.uniform(size=n) < 0.4
    if proportional:   # one latent scale cut twice: the same effect at both steps
        latent = 1.2 * x + 0.8 * flag + rng.logistic(size=n)
        codes = np.digitize(latent, [0.0, 1.5])
    else:              # x matters only for the upper step
        up1 = rng.uniform(size=n) < expit(0.3 + 0.0 * x)
        up2 = up1 & (rng.uniform(size=n) < expit(-0.2 + 2.0 * x))
        codes = up1.astype(int) + up2.astype(int)
    return pd.DataFrame({"grade": pd.Categorical.from_codes(codes, LEVELS, ordered=True),
                         "x": x, "noise": noise, "flag": flag})


SCHEMA = {"grade": ColSpec("grade", "ordinal", ordered_levels=LEVELS), "x": ColSpec("x", "continuous"),
          "noise": ColSpec("noise", "continuous"), "flag": ColSpec("flag", "binary")}


def test_pooled_ordinal_or_matches_a_direct_proportional_odds_fit():
    frame = _ordinal_frame()
    pooled, _ = Inf._fit_multivariable_ordinal([frame], SCHEMA, "grade", ["x", "flag"])
    X = Inf._build_design(frame, SCHEMA, ["x", "flag"])[0]
    direct = OrderedModel(frame.grade.cat.codes, X, distr="logit").fit(method="bfgs", disp=False, maxiter=1000)
    got = pooled.set_index("predictor_col")
    for col in X.columns:
        assert got.loc[col, "or"] == pytest.approx(np.exp(direct.params[col]), rel=1e-4)
    assert got.loc["x", "or"] > 1 and got.loc["x", "p"] < 0.001


def test_brant_test_passes_equal_steps_and_flags_unequal_ones():
    for proportional, check in ((True, lambda p: p > 0.05), (False, lambda p: p < 0.001)):
        frame = _ordinal_frame(proportional=proportional)
        X = Inf._build_design(frame, SCHEMA, ["x"])[0]
        result = Inf._brant_test(frame.grade.cat.codes.to_numpy(), X)
        assert check(result["per_predictor"]["x"]["p"]), (proportional, result)
        assert result["omnibus"]["df"] == 1


def test_or_per_step_equals_the_single_or_when_steps_are_equal_and_splits_when_not():
    same = Inf._fit_multivariable_ordinal([_ordinal_frame()], SCHEMA, "grade", ["x"])[0].iloc[0]
    for step in ("or_ge_moderate", "or_ge_severe"):
        assert same[step] == pytest.approx(same["or"], rel=0.15)
        assert same[f"{step}_ci_lo"] < same[step] < same[f"{step}_ci_hi"]
    split = Inf._fit_multivariable_ordinal([_ordinal_frame(proportional=False)], SCHEMA, "grade", ["x"])[0].iloc[0]
    assert 0.75 < split["or_ge_moderate"] < 1.33 and split["or_ge_severe"] > 2 and split["or_ge_severe_ci_lo"] > 1


def test_adjacent_ors_compare_each_level_with_the_one_below():
    same = Inf._fit_multivariable_ordinal([_ordinal_frame()], SCHEMA, "grade", ["x"])[0].iloc[0]
    assert same["or_moderate_vs_mild"] > 1.5 and same["or_severe_vs_moderate"] > 1.5
    rng = np.random.default_rng(4)                            # adjacent-category data: log P(k)/P(k−1) = a_k + b_k·x
    x = rng.normal(size=3000)
    weights = np.column_stack([np.ones_like(x), np.exp(0.0 * x), np.exp(0.0 * x + 1.0 * x)])   # b1 = 0, b2 = 1 per SD
    codes = (rng.uniform(size=len(x))[:, None] > np.cumsum(weights / weights.sum(1, keepdims=True), 1)).sum(1)
    frame = pd.DataFrame({"grade": pd.Categorical.from_codes(codes, LEVELS, ordered=True), "x": x})
    split = Inf._fit_multivariable_ordinal([frame], SCHEMA, "grade", ["x"])[0].iloc[0]
    assert 0.85 < split["or_moderate_vs_mild"] < 1.18       # x does not move mild → moderate
    assert split["or_severe_vs_moderate"] > 2 and split["or_severe_vs_moderate_ci_lo"] > 1

def test_the_run_log_and_table_show_or_per_step(tmp_output, capsys):
    Inf._run_inferential([_ordinal_frame(proportional=False)], SCHEMA, targets=["grade"],
                         variants=[dict(id="m", target="grade", predictors=["x", "flag"])],
                         output_root=tmp_output, n_bootstrap=20)
    log = capsys.readouterr().out
    assert "x: ⚠️ effect differs between steps" in log
    assert "↳ OR per step:" in log and "(≥ moderate)" in log and "(≥ severe)" in log
    assert log.count("↳ OR per step:") == 1           # only for the predictor failing Brant
    assert log.count("↳ OR adjacent:") == 1 and "(severe vs moderate)" in log
    po = pd.read_parquet(tmp_output / "inferential" / "tables" / "proportional_odds.parquet").set_index("predictor")
    assert {"or", "or_ge_moderate", "or_ge_severe", "or_ge_severe_ci_lo"} <= set(po.columns)
    assert po.loc["x", "or_ge_severe"] > 2 > po.loc["x", "or_ge_moderate"]

def _run(tmp_output):
    return Inf._run_inferential([_ordinal_frame()], SCHEMA, targets=["grade"],
                                variants=[dict(id="m", target="grade", predictors=["x", "noise", "flag"])],
                                output_root=tmp_output, n_bootstrap=20)


def test_run_inferential_fits_and_validates_ordinal_models(tmp_output, capsys):
    out = _run(tmp_output)
    assert set(out.estimator) == {"ordinal"}
    assert out.set_index("predictor_col").loc["x", "or"] > 1
    log = capsys.readouterr().out
    assert "same effect at every step" in log and "C-index" in log and "⏳" not in log
    po = pd.read_parquet(tmp_output / "inferential" / "tables" / "proportional_odds.parquet")
    assert {"model_id", "predictor", "chi2", "df", "p"} <= set(po.columns)
    checks = pd.read_parquet(tmp_output / "inferential" / "tables" / "model_checks.parquet")
    assert checks.events.iloc[0] == _ordinal_frame().grade.value_counts().min()
    saved = json.loads((tmp_output / "inferential" / "tables" / "validation_by_model.json").read_text())
    assert list(saved) == ["grade/m"] and saved["grade/m"]["estimator"] == "ordinal"


def test_run_and_load_round_trip_with_the_proportional_odds_table(tmp_path, monkeypatch):
    from library_of_stones import models
    monkeypatch.setattr(models, "LITERATURE_MODEL_VARIANTS", [])
    monkeypatch.setattr(models, "EXPERIMENTAL_MODEL_VARIANTS", [dict(id="m", predictors=["x", "flag"])])
    monkeypatch.setattr(models, "MODEL_SELECTION_CANDIDATES", ["x", "flag"])
    frame = _ordinal_frame()
    cleaning = SimpleNamespace(schema_derived=SCHEMA, df_postderivation=frame)
    engine = Inf([frame], cleaning, resamples=10, target="grade")
    engine.output_root = tmp_path
    engine.run()
    again = Inf([frame], cleaning, resamples=10, target="grade")
    again.output_root = tmp_path
    again.load()
    table = again.proportional_odds
    assert "x" in " ".join(table.astype(str).to_numpy().ravel())
    assert {"or (95% CI)", "or_ge_moderate (95% CI)", "or_ge_severe (95% CI)",
            "or_moderate_vs_mild (95% CI)", "or_severe_vs_moderate (95% CI)"} <= set(table.columns)
    assert not any(c.endswith(("_ci_lo", "_ci_hi")) for c in table.columns)
    assert "(" in table["or_ge_severe (95% CI)"].iloc[0]       # "OR (lo–hi)" in one cell
    assert "brant_p" in table.columns and "p" not in table.columns
    saved = again._tables["proportional_odds"]
    order = saved.sort_values(["target", "model_id", "p"], ignore_index=True)["predictor"].tolist()
    assert table["predictor"].tolist() == order                  # target → model → Brant p, most unequal first


def test_brant_falls_back_to_a_bootstrap_variance_and_never_gives_a_negative_chi2():
    frame = _ordinal_frame()
    X = Inf._build_design(frame, SCHEMA, ["x", "noise"])[0]
    codes = frame.grade.cat.codes.to_numpy()
    formula = Inf._brant_test(codes, X)
    boot = Inf._brant_test(codes, X, force_bootstrap=True)
    assert formula["per_predictor"]["x"]["method"] == "Brant"
    assert boot["per_predictor"]["x"]["method"] == "Brant, bootstrap variance"
    assert boot["per_predictor"]["x"]["p"] > 0.05                          # equal steps still pass
    unequal = _ordinal_frame(proportional=False)
    boot_bad = Inf._brant_test(unequal.grade.cat.codes.to_numpy(),
                               Inf._build_design(unequal, SCHEMA, ["x"])[0], force_bootstrap=True)
    assert boot_bad["per_predictor"]["x"]["p"] < 0.001
    for result in (formula, boot, boot_bad):
        assert all(v["chi2"] >= 0 for v in result["per_predictor"].values())


# --- Goal 8: ordinal validation -------------------------------------------------------------------

from heavy_machinery.inferential_multivariate import ModelValidation


def _strong_frame(n=300, seed=5, slope=3.0):
    rng = np.random.default_rng(seed)
    x, noise = rng.normal(size=n), rng.normal(size=n)
    codes = np.digitize(slope * x + rng.logistic(size=n), [-1.0, 1.0])
    return pd.DataFrame({"grade": pd.Categorical.from_codes(codes, LEVELS, ordered=True), "x": x, "noise": noise,
                         "flag": rng.uniform(size=n) < 0.4})


def _validate(frame, predictors, n_bootstrap=60):
    variant = Inf._normalize_inferential_variants(None, [dict(id="m", target="grade", predictors=predictors)])[0]
    from dataclasses import replace
    return ModelValidation.validate_ordinal_variants([frame], SCHEMA, [replace(variant, target="grade")],
                                                     n_bootstrap=n_bootstrap)["grade/m"]


def _metric(result, name):
    return next(m for m in result["metrics"] if m["metric"] == name)


def test_c_index_counts_pairs_with_different_outcomes():
    codes = np.array([0, 0, 1, 2])
    assert ModelValidation._c_index(codes, np.array([0.1, 0.2, 0.3, 0.4])) == 1.0
    assert ModelValidation._c_index(codes, np.array([0.4, 0.3, 0.2, 0.1])) == 0.0
    assert ModelValidation._c_index(codes, np.zeros(4)) == 0.5          # ties count half


def test_strong_predictor_validates_high_and_noise_near_half():
    strong = _validate(_strong_frame(), ["x"])
    noise = _validate(_strong_frame(), ["noise"])
    assert _metric(strong, "C-index")["optimism_corrected"] > 0.8
    assert 0.4 < _metric(noise, "C-index")["optimism_corrected"] < 0.6
    c = _metric(noise, "C-index")
    assert c["optimism_corrected"] < c["apparent"]                       # optimism is removed
    assert {m["metric"] for m in strong["metrics"]} == {
        "C-index", "AUC ≥ moderate", "AUC ≥ severe", "Calibration slope ≥ moderate", "Calibration slope ≥ severe",
        "Calibration intercept ≥ moderate", "Calibration intercept ≥ severe"}
    for step in ("moderate", "severe"):                                   # equal steps: right risks at each step
        assert 0.85 < _metric(strong, f"Calibration slope ≥ {step}")["apparent"] < 1.15
        assert abs(_metric(strong, f"Calibration intercept ≥ {step}")["apparent"]) < 0.15


def test_calibration_per_step_puts_risk_groups_on_the_diagonal():
    frame = _strong_frame()
    result = _validate(frame, ["x"])
    steps = result["calibration"]["steps"]
    assert [s["level"] for s in steps] == ["moderate", "severe"]
    codes = frame.grade.cat.codes.to_numpy()
    for j, step in enumerate(steps, 1):
        assert len(step["bins"]) == 5 and sum(b["n"] for b in step["bins"]) == len(frame)
        assert np.mean([b["observed"] for b in step["bins"]]) == pytest.approx((codes >= j).mean(), abs=0.01)
        for b in step["bins"]:
            assert b["predicted"] == pytest.approx(b["observed"], abs=0.12)
        assert step["slope_corrected"] == _metric(result, f"Calibration slope ≥ {step['level']}")["optimism_corrected"]
    assert result["n"] == len(frame) and result["events"] == frame.grade.value_counts().min()


def test_a_too_extreme_model_has_calibration_slopes_near_half():
    frame = _strong_frame(n=2000)
    codes = frame.grade.cat.codes.to_numpy()
    X = frame[["x"]].to_numpy()
    beta, cuts, _ = ModelValidation._fit_ordinal(codes, X)
    right = ModelValidation._step_calibration(codes, X @ beta, cuts)
    extreme = ModelValidation._step_calibration(codes, 2 * (X @ beta), 2 * cuts)
    assert right["slope"] == pytest.approx([1.0, 1.0], abs=0.1)
    assert extreme["slope"] == pytest.approx([0.5, 0.5], abs=0.06)


def test_draws_missing_a_level_are_skipped_with_a_reason():
    frame = _strong_frame(n=60, seed=1, slope=1.0)
    codes = frame.grade.cat.codes.to_numpy().copy()
    codes[:] = 0
    codes[:2], codes[2:4] = 2, 1                                          # two rare levels: some draws miss one
    frame["grade"] = pd.Categorical.from_codes(codes, LEVELS, ordered=True)
    with pytest.warns(UserWarning):
        result = _validate(frame, ["x"], n_bootstrap=40)
    reasons = {f["reason"] for f in result["failed_bootstraps"]}
    assert "outcome level missing" in reasons
    assert result["successful_bootstraps"] + len(result["failed_bootstraps"]) == 40


# --- Goal 9: ordinal selection and comparison ------------------------------------------------------

from heavy_machinery.inferential_multivariate import VariableSelection


def _three_frame(n=300, seed=7):
    rng = np.random.default_rng(seed)
    x, noise = rng.normal(size=n), rng.normal(size=n)
    flag = rng.uniform(size=n) < 0.5
    codes = np.digitize(2.0 * x + 1.5 * flag + rng.logistic(size=n), [0.0, 2.0])
    return pd.DataFrame({"grade": pd.Categorical.from_codes(codes, LEVELS, ordered=True), "x": x, "noise": noise,
                         "flag": flag})


def test_selection_ranks_candidates_by_c_index_for_an_ordinal_target():
    frame = _three_frame()
    codes = frame.grade.cat.codes.to_numpy()
    sel = Inf._selection_frame(frame, SCHEMA, ["noise", "flag", "x"])
    picked, audit = VariableSelection.select_variables_imputed([sel], codes, ["noise", "flag", "x"], k=2)
    assert picked == ["x", "flag"]
    assert audit[0]["auc"] == pytest.approx(ModelValidation._c_index(codes, sel["x"].to_numpy()))


def _compare(tmp_output):
    variants = [dict(id="top_1_variable", target="grade", predictors=["x"]),
                dict(id="x_flag", target="grade", predictors=["x", "flag"]),
                dict(id="x_noise", target="grade", predictors=["x", "noise"])]
    Inf._run_inferential([_three_frame()], SCHEMA, targets=["grade"], variants=variants, output_root=tmp_output,
                         n_bootstrap=100, selection_candidates=["x", "flag", "noise"])
    return tmp_output / "inferential" / "tables"


def test_model_vs_singles_shows_a_real_gain_and_no_gain_from_noise(tmp_output):
    tables = _compare(tmp_output)
    vs = pd.read_parquet(tables / "model_vs_singles.parquet").set_index(["model_id", "single"])
    assert "delta_c_index_corrected" in vs and not any("auc" in c for c in vs.columns)
    gain = vs.loc[("x_flag", "x")]
    assert gain.delta_c_index_corrected > 0 and gain.delta_ci_lo_corrected > 0 and gain.d2_p < 0.001
    none = vs.loc[("x_noise", "x")]
    assert abs(none.delta_c_index_corrected) < 0.02 and none.d2_p > 0.05
    overview = pd.read_parquet(tables / "model_overview.parquet").set_index("model_id")
    assert overview.loc["x_flag", "delta_ref_corrected"] > 0
    selection = pd.read_parquet(tables / "selection.parquet")
    assert selection.variable.iloc[0] == "x" and "c_index_mean" in selection


def test_ordinal_engine_selects_and_shows_the_comparison_tables(tmp_path, monkeypatch, capsys):
    from library_of_stones import models
    monkeypatch.setattr(models, "LITERATURE_MODEL_VARIANTS", [])
    monkeypatch.setattr(models, "EXPERIMENTAL_MODEL_VARIANTS", [dict(id="x_flag", predictors=["x", "flag"])])
    monkeypatch.setattr(models, "MODEL_SELECTION_CANDIDATES", ["x", "flag", "noise"])
    monkeypatch.setattr(models, "MODEL_SELECTION_K", 2, raising=False)
    frame = _three_frame()
    engine = Inf([frame], SimpleNamespace(schema_derived=SCHEMA, df_postderivation=frame), resamples=50, target="grade")
    engine.output_root = tmp_path
    engine.run()
    assert "⏳" not in capsys.readouterr().out
    assert set(engine.results.model_id) == {"x_flag", "top_1_variable", "top_2_variables"}
    comparison = engine.model_comparison
    assert {"c_index_apparent", "c_index_corrected", "auc_ge_severe_corrected",
            "calibration_slope_ge_moderate_corrected", "calibration_slope_ge_severe_corrected"} <= set(comparison.columns)
    assert "calibration_slope_corrected" not in comparison.columns
    assert "delta_ref_corrected" in engine.model_gain
    vs = engine.model_vs_singles("x_flag")
    assert list(vs.columns) == ["single", "c_index_model_corrected", "c_index_single_corrected",
                                "delta_c_index_corrected", "d2_p", "d2_p_holm"] and len(vs) == 2
    assert "c_index_corrected" in engine.single_predictors
    assert "Single-predictor C-index" in engine.selection and "Single-predictor AUC" not in engine.selection


@pytest.mark.parametrize("seed, n_levels, k", [(1, 3, 5), (2, 4, 2), (3, 3, 1)])
def test_the_fast_bootstrap_fit_equals_statsmodels_without_calling_it(monkeypatch, seed, n_levels, k):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(124, k))
    codes = np.digitize(X @ rng.uniform(0.2, 1.0, k) + rng.logistic(size=124), np.linspace(-0.5, 1.5, n_levels - 1))
    ref = np.asarray(OrderedModel(codes, X, distr="logit").fit(method="bfgs", disp=False, maxiter=1000).params)
    import statsmodels.miscmodels.ordinal_model as om
    monkeypatch.setattr(om, "OrderedModel", None)        # the bootstrap fit must not need it
    slopes, cuts, params = ModelValidation._fit_ordinal(codes, X)
    assert params == pytest.approx(ref, abs=1e-4)
    assert slopes == pytest.approx(ref[:k], abs=1e-4) and np.all(np.diff(cuts) > 0)


def _engine_with_plots(tmp_path, monkeypatch):
    from library_of_stones import models
    from heavy_machinery.design.style import YlivertainenPlotStyle
    monkeypatch.setattr(models, "LITERATURE_MODEL_VARIANTS", [])
    monkeypatch.setattr(models, "EXPERIMENTAL_MODEL_VARIANTS", [dict(id="x_flag", predictors=["x", "flag"])])
    monkeypatch.setattr(models, "MODEL_SELECTION_CANDIDATES", ["x", "flag", "noise"])
    monkeypatch.setattr(models, "MODEL_SELECTION_K", 2, raising=False)
    frame = _three_frame()
    plots = YlivertainenPlotStyle(profile="general")
    engine = Inf([frame], SimpleNamespace(schema_derived=SCHEMA, df_postderivation=frame), resamples=30,
                 target="grade", plots=plots)
    engine.output_root = tmp_path
    engine.run()
    return engine, plots


def test_every_inference_graph_works_for_an_ordinal_target(tmp_path, monkeypatch):
    import matplotlib.figure
    engine, plots = _engine_with_plots(tmp_path, monkeypatch)
    for call in (lambda: plots.plot_model(engine, model_id="x_flag"),
                 lambda: plots.plot_roc(engine, model_id="x_flag"),
                 lambda: plots.plot_calibration(engine, model_id="x_flag"),
                 lambda: plots.plot_overview(engine, "model_comparison"),
                 lambda: plots.plot_overview(engine, "model_gain")):
        out = call()
        fig = out[0] if isinstance(out, tuple) else out
        assert isinstance(fig, matplotlib.figure.Figure)
    fig, title, legend = plots.plot_decision_curve(engine, model_id="x_flag")
    assert isinstance(fig, matplotlib.figure.Figure)


def test_roc_per_step_legend_shows_each_curves_apparent_auc_and_caption_the_corrected(tmp_path, monkeypatch):
    engine, plots = _engine_with_plots(tmp_path, monkeypatch)
    fig, title, legend = plots.plot_roc(engine, model_id="x_flag")
    metrics = engine.validation_results["grade/x_flag"]["metrics"]
    apparent = {m["metric"]: m["apparent"] for m in metrics}
    corrected = {m["metric"]: m["optimism_corrected"] for m in metrics}
    labels = [t.get_text() for t in fig.axes[0].get_legend().get_texts()]
    for level in ("moderate", "severe"):
        assert any(f"≥ {level}" in t and f"{apparent[f'AUC ≥ {level}']:.3f}" in t for t in labels), labels
        assert f"{corrected[f'AUC ≥ {level}']:.3f}" in legend
    assert len([ln for ln in fig.axes[0].get_lines() if ln.get_linestyle() != ":"]) == 2


def test_calibration_per_level_draws_predicted_and_observed_for_each_level(tmp_path, monkeypatch):
    engine, plots = _engine_with_plots(tmp_path, monkeypatch)
    fig, title, legend = plots.plot_calibration(engine, model_id="x_flag")
    assert len(fig.axes) == 2                                            # one panel per step
    assert [ax.get_title().split(" · ")[0] for ax in fig.axes] == ["≥ moderate", "≥ severe"]
    saved = engine.validation_results["grade/x_flag"]["calibration"]["steps"]
    for ax, step in zip(fig.axes, saved):
        assert f"slope {step['slope_corrected']:.2f}" in ax.get_title()      # each step's slope on its panel


def test_ordinal_graphs_use_generic_outcome_wording(tmp_path, monkeypatch):
    from test_performance_figures import STUDY_WORDS, _all_text
    engine, plots = _engine_with_plots(tmp_path, monkeypatch)
    for out in (plots.plot_model(engine, model_id="x_flag"), plots.plot_roc(engine, model_id="x_flag"),
                plots.plot_calibration(engine, model_id="x_flag")):
        text = _all_text(out).replace("(grade)", "").replace("of grade", "")   # this test's target is called "grade"
        assert not [w for w in STUDY_WORDS if w in text], text
        assert "outcome" in text or "≥ moderate" in text


def test_decision_curve_per_step_saves_net_benefit_for_each_step():
    frame = _strong_frame()
    result = _validate(frame, ["x"])
    codes = frame.grade.cat.codes.to_numpy()
    steps = result["decision_curve"]["steps"]
    assert [s["level"] for s in steps] == ["moderate", "severe"]
    for j, step in enumerate(steps, 1):
        prevalence = (codes >= j).mean()
        assert step["prevalence"] == pytest.approx(prevalence)
        assert step["treat_all"][0] == pytest.approx(prevalence, abs=0.02)        # threshold 1%: nearly everyone a case
        nb, treat_all = np.array(step["model"]), np.array(step["treat_all"])
        assert (nb <= prevalence + 1e-9).all()                                   # never more than finding every case
        assert (nb > np.maximum(treat_all, 0) + 0.01).any()                       # a strong predictor beats both defaults


def test_decision_curve_per_step_draws_one_panel_per_step(tmp_path, monkeypatch):
    engine, plots = _engine_with_plots(tmp_path, monkeypatch)
    fig, title, legend = plots.plot_decision_curve(engine, model_id="x_flag")
    assert [ax.get_title().split(" · ")[0] for ax in fig.axes] == ["≥ moderate", "≥ severe"]
    assert all(f"n={engine.validation_results['grade/x_flag']['n']}" in ax.get_title() for ax in fig.axes)  # n on every panel
    labels = " ".join(t.get_text() for t in fig.legends[0].get_texts())       # one key under the panels
    assert "Treat all" in labels and "Treat none" in labels
    saved = engine.validation_results["grade/x_flag"]["decision_curve"]["steps"]
    assert fig.axes[0].get_ylim()[1] > max(max(s["model"]) for s in saved)       # no curve cut off
    assert not any(ax.patches for ax in fig.axes) and "beats" not in legend           # no wins band (S5)
