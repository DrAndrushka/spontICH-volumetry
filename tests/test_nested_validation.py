"""Nested (bootstrap-then-impute) validation: with nothing to impute it equals the ordinary bootstrap."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from heavy_machinery.inferential_multivariate import ModelValidation as MV
from library_of_stones.end_schema import ColSpec

N, B = 160, 30


def _frame(seed=3):
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame({"a": rng.normal(size=N), "b": rng.normal(size=N), "c": rng.normal(size=N),
                          "flag": rng.uniform(size=N) < .3})
    risk = 1.1 * frame.a + .6 * frame.b + .8 * frame.flag - .5
    frame["event"] = rng.uniform(size=N) < 1 / (1 + np.exp(-risk))
    return frame


SCHEMA = {"event": ColSpec("event", "binary"), "flag": ColSpec("flag", "binary"),
          **{c: ColSpec(c, "continuous") for c in "abc"}}


def _resamples(frames, m=2):
    """What bootstrap imputation returns when no cell is missing: each resample's rows, m times."""
    draws = MV._resample_indices(N, B)
    return {b: [frames[0].iloc[idx].reset_index(drop=True)] * m for b, idx in enumerate(draws, start=1)}


def _ordinary(frames, predictors, **kw):
    prepared, cols = MV.prepare_imputed_validation(frames, SCHEMA, predictors, "event", candidates=kw.get("candidates"))
    return MV.validate_imputed_frames(prepared, "event", cols, n_bootstrap=B, **kw)


def _value(result, metric):
    return next(m for m in result["metrics"] if m["metric"] == metric)


@pytest.mark.parametrize("metric", ["AUC", "Brier score", "Calibration slope"])
def test_without_missing_values_nested_equals_ordinary_bootstrap(metric):
    frames = [_frame()] * 3
    nested = MV.validate_nested(frames, _resamples(frames), SCHEMA, ["a", "b", "flag"], "event")
    ordinary = _ordinary(frames, ["a", "b", "flag"])
    assert nested["successful_bootstraps"] == ordinary["successful_bootstraps"] == B
    for field in ("apparent", "optimism_corrected"):
        assert _value(nested, metric)[field] == pytest.approx(_value(ordinary, metric)[field], abs=1e-8)


def test_without_missing_values_the_nested_decision_curve_equals_the_ordinary_one():
    frames = [_frame()] * 3
    nested = MV.validate_nested(frames, _resamples(frames), SCHEMA, ["a", "b", "flag"], "event")["decision_curve"]
    ordinary = _ordinary(frames, ["a", "b", "flag"])["decision_curve"]
    assert nested["thresholds"] == ordinary["thresholds"]
    for field in ("model", "model_corrected"):
        assert nested[field] == pytest.approx(ordinary[field], abs=1e-8)


def test_without_missing_values_reselection_matches_too():
    frames = [_frame()] * 2
    kw = dict(candidates=["a", "b", "c", "flag"], selection_k=2)
    nested = MV.validate_nested(frames, _resamples(frames), SCHEMA, ["a", "b"], "event", **kw)
    ordinary = _ordinary(frames, ["a", "b"], **kw)
    assert nested["selection_counts"] == ordinary["selection_counts"]
    assert _value(nested, "AUC")["optimism_corrected"] == pytest.approx(
        _value(ordinary, "AUC")["optimism_corrected"], abs=1e-8)


def test_reports_monte_carlo_error_and_is_repeatable():
    frames = [_frame(), _frame()]
    noisy = {b: [f.assign(c=f.c + .01 * k) for k, f in enumerate(fs)] for b, fs in _resamples(frames).items()}
    first = MV.validate_nested(frames, noisy, SCHEMA, ["a", "c"], "event")
    second = MV.validate_nested(frames, noisy, SCHEMA, ["a", "c"], "event")
    assert first == second
    auc = _value(first, "AUC")
    assert 0 < auc["mc_se"] < .02 and auc["optimism_corrected"] < auc["apparent"]
    assert first["inner_imputations"] == 2 and first["method"] == "bootstrap-then-impute"


def test_a_resample_with_one_outcome_class_is_left_out():
    frames = [_frame()]
    resamples = _resamples(frames)
    resamples[1] = [resamples[1][0].assign(event=False)]
    result = MV.validate_nested(frames, resamples, SCHEMA, ["a", "b"], "event")
    assert result["successful_bootstraps"] == B - 1
    assert result["failed_bootstraps"] == [dict(resample=1, reason="single outcome class")]


def _inference_run(tmp_output, nested=True, m=2, uneven=False):
    import json
    from heavy_machinery.inferential_multivariate import YlivertainenInferenceMultivariate as Inf
    frame = _frame().assign(event=lambda f: f.event.astype(bool), flag=lambda f: f.flag.astype(bool))
    engine = Inf([frame], SCHEMA, resamples=B, target="event")
    variants, candidates = engine._select_notebook_models([], [], ["a", "b", "c", "flag"], "event", True, k=2)
    Inf._run_inferential([frame], SCHEMA, targets=["event"], variants=variants, positive_class={"event": True},
                         output_root=tmp_output, n_bootstrap=B, selection_candidates=candidates,
                         nested_resamples=(_uneven_resamples if uneven else _resamples)([frame], m) if nested else None)
    return json.loads((tmp_output / "inferential" / "tables" / "validation_by_model.json").read_text())


def test_inference_saves_the_nested_result_beside_the_ordinary_one(tmp_output):
    saved = _inference_run(tmp_output)
    for key in ("event/top_1_variable", "event/top_2_variables"):
        ordinary, nested = _value(saved[key], "AUC"), _value(saved[key]["nested"], "AUC")
        assert nested["optimism_corrected"] == pytest.approx(ordinary["optimism_corrected"], abs=1e-8)
        assert saved[key]["nested"]["inner_imputations"] == 2


def test_without_a_bootstrap_set_nothing_nested_is_saved(tmp_output):
    assert all("nested" not in v for v in _inference_run(tmp_output, nested=False).values())


def test_nested_comparison_table_puts_both_methods_side_by_side(tmp_output):
    from heavy_machinery.inferential_multivariate import YlivertainenInferenceMultivariate as Inf
    engine = Inf([_frame()], SCHEMA, target="event", resamples=1000)
    engine.validation_results = _inference_run(tmp_output)
    table = engine.nested_comparison
    assert list(table.columns[:3]) == ["Model", "AUC, current", "AUC, nested"]
    assert "Slope, nested MC SE" in table.columns and len(table) == 2
    # The decision curve too: net benefit at the cohort's rate by both methods, and the widest gap between the curves.
    rate = f"{round(_frame().event.mean(), 2):.0%}"
    current, nested, gap = (table[c] for c in (f"Net benefit at {rate}, current", f"Net benefit at {rate}, nested",
                                                "Net benefit, largest gap"))
    saved = engine.validation_results["event/" + table.Model[0]]["decision_curve"]
    at = saved["thresholds"].index(round(_frame().event.mean(), 2))
    assert current[0] == f"{saved['model_corrected'][at]:.3f}"
    assert list(current) == list(nested) and set(gap) == {"0.000"}          # nothing imputed: the methods agree
    engine.validation_results = _inference_run(tmp_output, nested=False)
    with pytest.raises(ValueError, match="nested_resamples"):
        engine.nested_comparison


def _uneven_resamples(frames, m=3):
    """Resamples whose imputations differ from one another (noise on one predictor), as real imputation gives."""
    rng = np.random.default_rng(11)
    out = {}
    for b, idx in enumerate(MV._resample_indices(N, B), start=1):
        base = frames[0].iloc[idx].reset_index(drop=True)
        out[b] = [base.assign(b=base.b + rng.normal(scale=.5, size=N)) for _ in range(m)]
    return out


def test_a_nested_set_with_several_imputations_is_also_validated_with_only_the_first(tmp_output):
    """m = 1 beside the m that was run, both from the same nested set: no second run, nothing kept from earlier ones."""
    from heavy_machinery.inferential_multivariate import YlivertainenInferenceMultivariate as Inf
    engine = Inf([_frame()], SCHEMA, target="event", resamples=1000)
    engine.validation_results = _inference_run(tmp_output, m=1)
    assert all("nested_m1" not in v for v in engine.validation_results.values())
    with pytest.raises(ValueError, match="nested_m above 1"):            # one imputation per resample: nothing to compare
        engine.nested_m_comparison
    engine.validation_results = _inference_run(tmp_output, m=3, uneven=True)
    saved = engine.validation_results["event/top_1_variable"]
    assert saved["nested"]["inner_imputations"] == 3 and saved["nested_m1"]["inner_imputations"] == 1
    assert saved["nested_m1"]["bootstrap_resamples"] == saved["nested"]["bootstrap_resamples"] == B
    one, all3 = (_value(saved[k], "AUC")["optimism_corrected"] for k in ("nested_m1", "nested"))
    assert one != all3                                                   # imputations differ, so m matters here
    table = engine.nested_m_comparison
    assert list(table.columns[:3]) == ["Model", "AUC, m = 1", "AUC, m = 3"]
    assert list(table.Model) == ["top_1_variable", "top_2_variables", "Largest difference"]
    assert (table.loc[0, "AUC, m = 1"], table.loc[0, "AUC, m = 3"]) == (f"{one:.3f}", f"{all3:.3f}")
    assert any(c.startswith("Net benefit at") for c in table.columns) and "Slope, m = 1" in table.columns
    assert "AUC, MC SE, m = 1" in table.columns and "AUC, MC SE, m = 3" in table.columns
    gaps = [abs(_value(v["nested_m1"], "AUC")["optimism_corrected"] - _value(v["nested"], "AUC")["optimism_corrected"])
            for v in engine.validation_results.values() if "nested" in v]
    assert table.iloc[-1]["AUC, m = 1"] == f"{max(gaps):.3f}"


def test_missing_data_comparison_sets_complete_case_beside_every_imputation_method(tmp_output):
    """Supplement table: complete case, MI as fitted, nested MI with m = 1 and with the m that was run."""
    from heavy_machinery.inferential_multivariate import YlivertainenInferenceMultivariate as Inf
    engine = Inf([_frame()] * 2, SCHEMA, target="event", resamples=1000)
    engine.validation_results = _inference_run(tmp_output, m=3, uneven=True)
    complete = Inf([_frame().iloc[:120]], SCHEMA, target="event", resamples=1000)
    complete.validation_results = _inference_run(tmp_output / "cc", nested=False)
    table = engine.missing_data_comparison(complete)
    methods = [f"Complete case (n = 120)", f"MI, m = 2 (n = {N})", "Nested MI, m = 1", "Nested MI, m = 3"]
    assert list(table.columns) == ["Model", *(f"{m}: {s}" for m in methods for s in ("AUC", "Brier", "Slope"))]
    assert list(table.Model) == ["top_1_variable", "top_2_variables"]
    saved, cc = engine.validation_results["event/top_1_variable"], complete.validation_results["event/top_1_variable"]
    expected = [_value(r, "AUC")["optimism_corrected"] for r in (cc, saved, saved["nested_m1"], saved["nested"])]
    assert [table.loc[0, f"{m}: AUC"] for m in methods] == [f"{x:.3f}" for x in expected]
    # One imputation per resample: the nested set is the m = 1 column itself.
    engine.validation_results = _inference_run(tmp_output, m=1)
    assert [c for c in engine.missing_data_comparison(complete).columns if c.endswith("AUC")][-1] == "Nested MI, m = 1: AUC"


def test_fingerprint_covers_the_bootstrap_set():
    from heavy_machinery.inferential_multivariate import YlivertainenInferenceMultivariate as Inf
    plain = Inf([_frame()], SCHEMA, target="event", resamples=1000)._cache_components()["request"]
    one = Inf([_frame()], SCHEMA, target="event", nested={"frames": {}, "settings": {"resamples": 5}, "signature": "x"}, resamples=1000)
    two = Inf([_frame()], SCHEMA, target="event", nested={"frames": {}, "settings": {"resamples": 5}, "signature": "y"}, resamples=1000)
    assert len({plain, one._cache_components()["request"], two._cache_components()["request"]}) == 3
