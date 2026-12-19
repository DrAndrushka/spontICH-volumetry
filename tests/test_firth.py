"""Firth's penalised logistic regression and the automatic ML → Firth switch."""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm

from heavy_machinery.inferential_multivariate import ModelValidation, firth_logit_fit


def _two_by_two(tp, fp, fn, tn):
    """Rows for a 2×2 table: x = exposure, y = outcome."""
    x = [1] * (tp + fp) + [0] * (fn + tn)
    y = [1] * tp + [0] * fp + [1] * fn + [0] * tn
    return np.array(y, dtype=float), np.column_stack([np.ones(len(x)), x]).astype(float)


def test_firth_on_a_two_by_two_equals_the_zero_cell_corrected_log_or():
    """Known exact result: one yes/no predictor, Firth = +0.5 in every cell (Haldane–Anscombe)."""
    tp, fp, fn, tn = 0, 3, 52, 69  # a zero cell
    y, X = _two_by_two(tp, fp, fn, tn)
    fit = firth_logit_fit(y, X)
    haldane = np.log(((tp + .5) * (tn + .5)) / ((fp + .5) * (fn + .5)))
    assert fit.mle_retvals["converged"]
    assert abs(fit.params[1] - haldane) < 1e-6


def test_firth_gives_finite_estimates_under_complete_separation():
    x = np.arange(20, dtype=float)
    y = (x >= 10).astype(float)
    X = np.column_stack([np.ones(20), x])
    fit = firth_logit_fit(y, X)
    assert fit.mle_retvals["converged"]
    assert np.isfinite(fit.params).all() and np.isfinite(fit.bse).all()


def test_firth_matches_ml_in_a_large_clean_sample():
    rng = np.random.default_rng(3)
    x = rng.normal(size=20000)
    y = (rng.uniform(size=20000) < 1 / (1 + np.exp(-(0.4 + 0.8 * x)))).astype(float)
    X = np.column_stack([np.ones(len(x)), x])
    ml = sm.Logit(y, X).fit(disp=False)
    fit = firth_logit_fit(y, X)
    assert np.allclose(fit.params, ml.params, atol=0.01)
    assert np.allclose(fit.bse, ml.bse, atol=0.01)


def test_flic_predictions_average_to_the_observed_event_rate():
    """FLIC refits the intercept so mean predicted risk = observed rate (plain Firth pulls it to 1/2)."""
    rng = np.random.default_rng(5)
    x = rng.normal(size=60)
    y = (rng.uniform(size=60) < 0.15).astype(float)
    X = np.column_stack([np.ones(60), x])
    fit = firth_logit_fit(y, X)
    assert abs(fit.predict(X).mean() - y.mean()) < 1e-8


def test_firth_keeps_pandas_labels():
    y, X = _two_by_two(5, 10, 8, 30)
    Xdf = pd.DataFrame(X, columns=["const", "flag"])
    fit = firth_logit_fit(pd.Series(y), Xdf)
    assert list(fit.params.index) == ["const", "flag"]
    assert list(fit.bse.index) == ["const", "flag"]


def _nearly_separated(n=80, seed=11):
    """A rare yes/no sign where 9 of 10 carriers have the event: resamples that miss
    the one exception are completely separated, so ML fails there."""
    rng = np.random.default_rng(seed)
    flag = np.r_[np.ones(10), np.zeros(n - 10)]
    event = np.r_[np.ones(9), 0, (rng.uniform(size=n - 10) < 0.3)].astype(int)
    return pd.DataFrame({"event": event, "flag": flag, "age": rng.normal(0, 1, n)})


def test_bootstrap_fits_fail_under_ml_and_succeed_under_firth():
    df = _nearly_separated()
    ml = ModelValidation.validate_imputed_frames([df], "event", ["flag", "age"], n_bootstrap=200)
    ModelValidation.clear_validation_cache()
    firth = ModelValidation.validate_imputed_frames([df], "event", ["flag", "age"], n_bootstrap=200,
                                                    estimator="firth")
    assert ml["estimator"] == "ml" and firth["estimator"] == "firth"
    assert len(ml["failed_bootstraps"]) > 10
    assert firth["failed_bootstraps"] == []


def test_robust_fit_uses_firth_when_asked():
    from heavy_machinery.inferential_multivariate import YlivertainenInferenceMultivariate as Inf
    df = _nearly_separated()
    df.loc[9, "event"] = 1  # the one exception removed: complete separation
    Xc = sm.add_constant(df[["flag", "age"]])
    ml = Inf._fit_logit_robust(df["event"], Xc)
    assert ml is None or abs(ml.params["flag"]) > 10  # ML runs off towards infinity
    fit = Inf._fit_logit_robust(df["event"], Xc, estimator="firth")
    assert list(fit.params.index) == ["const", "flag", "age"]
    assert np.isfinite(fit.params).all() and abs(fit.params["flag"]) < 10


def _run(frame, variants, tmp_output):
    from heavy_machinery.inferential_multivariate import YlivertainenInferenceMultivariate as Inf
    from library_of_stones.end_schema import ColSpec
    schema = {"event": ColSpec("event", "binary"), "flag": ColSpec("flag", "binary"),
              "age": ColSpec("age", "continuous")}
    frame = frame.assign(event=frame["event"].astype(bool), flag=frame["flag"].astype(bool))
    return Inf._run_inferential([frame], schema, targets=["event"], variants=variants,
                                positive_class={"event": True}, output_root=tmp_output, n_bootstrap=200)


def test_a_model_switches_to_firth_when_more_than_5_percent_of_ml_fits_fail(tmp_output):
    import json
    from heavy_machinery.inferential_multivariate import YlivertainenInferenceMultivariate as Inf
    assert Inf.FIRTH_FAILURE_SHARE == 0.05
    out = _run(_nearly_separated(), [dict(id="sep", target="event", predictors=["flag", "age"]),
                                     dict(id="clean", target="event", predictors=["age"])], tmp_output)
    by_model = out.groupby("model_id")[["estimator", "ml_failed_share"]].first()
    assert by_model.loc["sep", "estimator"] == "firth" and by_model.loc["sep", "ml_failed_share"] > 0.05
    assert by_model.loc["clean", "estimator"] == "ml" and by_model.loc["clean", "ml_failed_share"] <= 0.05
    saved = json.loads((tmp_output / "inferential" / "tables" / "validation_by_model.json").read_text())
    assert saved["event/sep"]["estimator"] == "firth" and saved["event/sep"]["failed_bootstraps"] == []
    assert saved["event/sep"]["ml_failed_share"] > 0.05
    assert saved["event/clean"]["estimator"] == "ml"


def test_a_model_whose_main_ml_fit_fails_is_fitted_with_firth(tmp_output):
    df = _nearly_separated()
    df.loc[9, "event"] = 1  # complete separation in the full data
    df["flag"] = df["flag"] * 0 + (df["event"] == 1) * (df.index < 30)  # flag=1 ⇒ event, many carriers
    out = _run(df, [dict(id="sep", target="event", predictors=["flag", "age"])], tmp_output)
    assert set(out["estimator"]) == {"firth"}
    assert np.isfinite(out["or"]).all()


def _schematic(results):
    from heavy_machinery.design import YlivertainenPlotStyle
    from heavy_machinery.inferential_multivariate import YlivertainenInferenceMultivariate as Inf
    inference = object.__new__(Inf)
    inference.plots = YlivertainenPlotStyle(profile="general")
    inference.validation_results = results
    return inference.validation_failure_schematic


def test_schematic_says_when_and_why_a_model_was_refitted_with_firth():
    text = _schematic({
        "high_stage/paper_model": dict(bootstrap_resamples=1000, failed_bootstraps=[], estimator="firth",
                                    ml_failed_share=0.538, ml_failed_bootstraps=538),
        "high_stage/broken": dict(bootstrap_resamples=1000, failed_bootstraps=[], estimator="firth",
                            ml_failed_share=1.0, ml_failed_bootstraps=None),
        "high_stage/clean": dict(bootstrap_resamples=1000, failed_bootstraps=[], estimator="ml",
                           ml_failed_share=0.0, ml_failed_bootstraps=0)})
    assert "paper_model: ML fits failed in 538 of 1000 resamples (53.8%) > 5% → refitted with Firth" in text
    assert "broken: ML fit failed on the full data (separation or no convergence) → fitted with Firth" in text
    assert "clean" not in text


def test_switched_model_reports_its_ml_failure_count(tmp_output):
    import json
    _run(_nearly_separated(), [dict(id="sep", target="event", predictors=["flag", "age"])], tmp_output)
    saved = json.loads((tmp_output / "inferential" / "tables" / "validation_by_model.json").read_text())
    assert saved["event/sep"]["ml_failed_bootstraps"] == round(saved["event/sep"]["ml_failed_share"] * 200)


def test_fingerprint_covers_the_firth_code_and_the_switch_share(monkeypatch):
    import ast
    import heavy_machinery.inferential_multivariate as inf
    engine = inf.YlivertainenInferenceMultivariate([pd.DataFrame({"x": [1.0]})], {}, target="high_stage", resamples=1000)
    before = engine._cache_components()
    monkeypatch.setattr(inf.YlivertainenInferenceMultivariate, "FIRTH_FAILURE_SHARE", 0.10)
    assert engine._cache_components() != before
    monkeypatch.setattr(inf.YlivertainenInferenceMultivariate, "FIRTH_FAILURE_SHARE", 0.05)
    real_dump = ast.dump
    monkeypatch.setattr(ast, "dump", lambda node, **k: real_dump(node, **k) + (
        "edited" if getattr(node, "name", "") in ("firth_logit_fit", "FirthFit") else ""))
    assert engine._cache_components()["calculation"] != before["calculation"]


def test_run_prints_the_process_step_by_step(tmp_output, capsys):
    _run(_nearly_separated(), [dict(id="sep", target="event", predictors=["flag", "age"]),
                               dict(id="clean", target="event", predictors=["age"])], tmp_output)
    lines = capsys.readouterr().out.splitlines()
    steps = [i for i, line in enumerate(lines) if line[:3] in ("1/3", "2/3", "3/3")]
    assert [lines[i][:3] for i in steps] == ["1/3", "2/3", "3/3"]
    assert "    sep ✅" in lines[steps[0]:steps[1]]
    assert any(line.startswith("    sep: ") and "/200 fits failed" in line for line in lines[steps[1]:steps[2]])
    switched = next(line for line in lines[steps[2]:] if line.startswith("    sep: "))
    assert "> 5% → refitting with Firth … ✅ 200/200 draws used, AUC" in switched
    kept = next(line for line in lines[steps[2]:] if line.startswith("    clean: "))
    assert "≤ 5% → stays ML ✅" in kept


def test_calculate_hides_numeric_and_draw_warnings(monkeypatch):
    import warnings
    from heavy_machinery.inferential_multivariate import YlivertainenInferenceMultivariate as Inf
    engine = object.__new__(Inf)
    engine.schema, engine.imputed_frames, engine.output_root = {}, [], None
    engine.resamples, engine.plots, engine.measured = 10, None, None
    monkeypatch.setattr(engine, "_leak_free_models", lambda: ([], [], [], "event"))
    monkeypatch.setattr(engine, "_select_notebook_models", lambda *a, **k: ([], []))
    def noisy(**kwargs):
        warnings.warn("overflow encountered in exp", RuntimeWarning)
        warnings.warn("180 of 1000 draws excluded from all imputations; see failed_bootstraps.", UserWarning)
        return pd.DataFrame()
    monkeypatch.setattr(engine, "_run_inferential", noisy)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        engine._calculate()
    assert caught == []


def _run_with_selection(frame, variants, tmp_output):
    """As the notebook runs it: the comparison stage and selection on."""
    from heavy_machinery.inferential_multivariate import YlivertainenInferenceMultivariate as Inf
    from library_of_stones.end_schema import ColSpec
    schema = {"event": ColSpec("event", "binary"), "flag": ColSpec("flag", "binary"),
              "age": ColSpec("age", "continuous")}
    frame = frame.assign(event=frame["event"].astype(bool), flag=frame["flag"].astype(bool))
    return Inf._run_inferential([frame], schema, targets=["event"], variants=variants,
                                positive_class={"event": True}, output_root=tmp_output, n_bootstrap=200,
                                selection_candidates=["flag", "age"])


def test_with_selection_a_firth_model_shows_its_own_numbers_in_every_table(tmp_output):
    import json
    _run_with_selection(_nearly_separated(), [dict(id="sep", target="event", predictors=["flag", "age"]),
                                              dict(id="clean", target="event", predictors=["age"])], tmp_output)
    tables = tmp_output / "inferential" / "tables"
    saved = json.loads((tables / "validation_by_model.json").read_text())["event/sep"]
    assert saved["estimator"] == "firth"
    corrected = next(m for m in saved["metrics"] if m["metric"] == "AUC")["optimism_corrected"]
    overview = pd.read_parquet(tables / "model_overview.parquet").set_index("model_id")
    assert overview.loc["sep", "auc_corrected"] == corrected
    singles = pd.read_parquet(tables / "model_vs_singles.parquet")
    assert (singles.loc[singles["model_id"].eq("sep"), "auc_model_corrected"] == corrected).all()


def test_with_selection_a_model_whose_ml_fit_fails_is_fitted_with_firth(tmp_output):
    df = _nearly_separated()
    df.loc[9, "event"] = 1
    df["flag"] = df["flag"] * 0 + (df["event"] == 1) * (df.index < 30)
    out = _run_with_selection(df, [dict(id="sep", target="event", predictors=["flag", "age"])], tmp_output)
    assert set(out["estimator"]) == {"firth"}
    singles = pd.read_parquet(tmp_output / "inferential" / "tables" / "single_predictors.parquet")
    assert set(singles["predictor"]) == {"flag", "age"}


def test_firth_keeps_its_own_apparent_calibration_and_ml_uses_slope_1_intercept_0():
    """Slope 1 and intercept 0 on the development data hold exactly for ML only; Firth shrinks, so its slope is above 1."""
    df = _nearly_separated()
    def apparent(estimator):
        ModelValidation.clear_validation_cache()
        result = ModelValidation.validate_imputed_frames([df], "event", ["flag", "age"], n_bootstrap=50,
                                                         estimator=estimator)
        return {m["metric"]: m["apparent"] for m in result["metrics"]}
    ml, firth = apparent("ml"), apparent("firth")
    assert ml["Calibration slope"] == 1.0 and ml["Calibration intercept"] == 0.0
    assert firth["Calibration slope"] > 1.05


def test_nested_validation_uses_the_same_apparent_calibration_rule():
    from library_of_stones.end_schema import ColSpec
    df = _nearly_separated().assign(event=lambda d: d["event"].astype(bool), flag=lambda d: d["flag"].astype(bool))
    schema = {"event": ColSpec("event", "binary"), "flag": ColSpec("flag", "binary"),
              "age": ColSpec("age", "continuous")}
    draws = ModelValidation._resample_indices(len(df), 5)
    resamples = {b + 1: [df.iloc[rows].reset_index(drop=True)] for b, rows in enumerate(draws)}
    def apparent(estimator):
        result = ModelValidation.validate_nested([df], resamples, schema, ["flag", "age"], "event",
                                                 estimator=estimator)
        return {m["metric"]: m["apparent"] for m in result["metrics"]}
    assert apparent("ml")["Calibration slope"] == 1.0 and apparent("ml")["Calibration intercept"] == 0.0
    assert apparent("firth")["Calibration slope"] > 1.05


def test_nested_selection_counts_only_the_resamples_that_succeeded(monkeypatch):
    """A failed resample is not in the denominator, so its picks must not be in the counts either."""
    from library_of_stones.end_schema import ColSpec
    df = _nearly_separated().assign(event=lambda d: d["event"].astype(bool), flag=lambda d: d["flag"].astype(bool))
    schema = {"event": ColSpec("event", "binary"), "flag": ColSpec("flag", "binary"),
              "age": ColSpec("age", "continuous")}
    grid = ModelValidation._net_benefit_thresholds()
    outcomes = [("ok", (np.zeros(4), np.zeros(len(grid))), ["age"]),
                ("failed", dict(resample=2, reason="single outcome class"), ["age"])]
    monkeypatch.setattr(ModelValidation, "_map", staticmethod(lambda fn, items: iter(outcomes)))
    result = ModelValidation.validate_nested([df], {1: [df], 2: [df]}, schema, ["age"], "event",
                                             candidates=["flag", "age"], selection_k=1)
    assert result["selection_resamples"] == 1
    assert result["selection_counts"] == {"age": 1}
