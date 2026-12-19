"""Tests for ModelValidation — bootstrap shrinkage."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from heavy_machinery.inferential_multivariate import ModelValidation


@pytest.fixture
def tiny_model_df() -> tuple[pd.DataFrame, list[str], dict]:
    rng = np.random.default_rng(0)
    n = 80
    df = pd.DataFrame({
        "event": rng.integers(0, 2, n),
        "age": rng.normal(60, 10, n),
        "flag": rng.integers(0, 2, n),
    })
    design_cols = ["age", "flag"]
    coefficients = {"const": -0.5, "age": 0.05, "flag": 0.4}
    return df, design_cols, coefficients


@pytest.fixture
def separable_model_df() -> tuple[pd.DataFrame, list[str], dict]:
    """A frame where the predictor genuinely carries signal, unlike pure noise."""
    rng = np.random.default_rng(7)
    n = 300
    score = rng.normal(0, 1, n)
    event = (rng.uniform(size=n) < 1 / (1 + np.exp(-(score * 1.5 - 0.8)))).astype(int)
    df = pd.DataFrame({"event": event, "score": score})
    return df, ["score"], {"const": -0.8, "score": 1.5}


def validate(df, target, cols, **kwargs):
    """One completed dataset through the shared (multiple-imputation) validation."""
    ModelValidation.clear_validation_cache()
    return ModelValidation.validate_imputed_frames([df], target, cols, **kwargs)


def test_calibration_and_decision_curve_on_a_model_with_real_signal(
    separable_model_df,
):
    """LOWESS robustness iterations flatten a binary outcome to zero — it=0 — and
    correcting only the slope reports half the calibration."""
    df, design_cols, _ = separable_model_df
    out = validate(df, "event", design_cols, n_bootstrap=60)

    cal = out["calibration"]
    assert sum(b["n"] for b in cal["bins"]) == len(df)
    assert all(0.0 <= b["observed"] <= 1.0 for b in cal["bins"])
    assert all(b["events"] <= b["n"] for b in cal["bins"])
    assert cal["slope_apparent"] == 1.0
    assert "slope_corrected" in cal and "intercept_apparent" in cal

    observed = [b["observed"] for b in cal["bins"]]
    # A model with real signal must not calibrate to a flat line at zero.
    assert max(observed) > 0.4 and observed[-1] > observed[0]

    assert np.isfinite(cal["intercept_corrected"])
    # Apparent calibration-in-the-large on the development sample is 0 by
    # construction; the corrected value is what the model would do elsewhere.
    assert cal["intercept_apparent"] == pytest.approx(0.0, abs=0.01)

    row = next(m for m in out["metrics"] if m["metric"] == "Calibration intercept")
    assert row["optimism_corrected"] == cal["intercept_corrected"]
    assert row["apparent"] == cal["intercept_apparent"]

    dca = out["decision_curve"]
    assert len(dca["thresholds"]) == len(dca["model"]) == len(dca["treat_all"])
    prevalence = float(df["event"].mean())
    assert dca["prevalence"] == pytest.approx(prevalence, abs=5e-4)
    # Treat-all is prevalence − (1 − prevalence)·odds(t), by definition.
    t = dca["thresholds"][9]
    expected = prevalence - (1 - prevalence) * (t / (1 - t))
    assert dca["treat_all"][9] == pytest.approx(expected, abs=1e-3)
    # At a threshold below every predicted risk, the model equals treat-all.
    assert dca["model"][0] == pytest.approx(dca["treat_all"][0], abs=0.02)


def test_validation_reports_four_metrics_and_a_roc(tiny_model_df):
    df, design_cols, _ = tiny_model_df
    out = validate(df, "event", design_cols, n_bootstrap=30)
    assert [m["metric"] for m in out["metrics"]] == [
        "AUC", "Brier score", "Calibration slope", "Calibration intercept"]
    assert out["roc_curves"]["curves"][0]["fpr"]


def test_an_overfitted_model_loses_both_slope_and_intercept():
    """Eight noise predictors on 90 patients: the slope must fall well short of 1."""
    rng = np.random.default_rng(23)
    n, k = 90, 8
    noise = {f"z{i}": rng.normal(size=n) for i in range(k)}
    df = pd.DataFrame({**noise, "event": rng.integers(0, 2, n)})
    out = validate(df, "event", list(noise), n_bootstrap=60)
    cal = out["calibration"]
    assert cal["slope_corrected"] < 0.8
    assert np.isfinite(cal["intercept_corrected"])
    # The calibration line drawn with the corrected slope needs the intercept fitted
    # together with that slope, not the slope-1 offset intercept.
    assert cal["intercept_joint_apparent"] == 0.0
    assert np.isfinite(cal["intercept_joint_corrected"])
    assert cal["intercept_joint_corrected"] != pytest.approx(cal["intercept_corrected"], abs=1e-6)


def test_bootstrap_default_is_1000():
    import inspect
    for fn in (ModelValidation.validate_imputed_frames,):
        sig = inspect.signature(fn)
        assert sig.parameters["n_bootstrap"].default == 1000


# ---------------------------------------------------------------------------
# Master bootstrap seed and per-resample AUC vector
# ---------------------------------------------------------------------------
# Later phases difference two models' AUCs resample-by-resample, which is only
# a paired difference if both models were refit on the same index sets.

def test_resample_indices_is_a_deterministic_pure_function_of_shape():
    """``_resample_indices`` takes only ``(n_rows, n_bootstrap)`` — nothing
    else can influence it. This is the primitive the pairing guarantee (below)
    rests on, so it gets its own direct test rather than being inferred from
    a downstream AUC."""
    from heavy_machinery.inferential_multivariate import ModelValidation
    m1 = ModelValidation._resample_indices(157, 40)
    m2 = ModelValidation._resample_indices(157, 40)
    assert np.array_equal(m1, m2)
    assert m1.shape == (40, 157)
    assert m1.min() >= 0
    assert m1.max() < 157
    # A different shape must not silently collide with the one above.
    m3 = ModelValidation._resample_indices(157, 41)
    assert m3.shape == (41, 157)


def _two_column_frame():
    rng = np.random.RandomState(0)
    n = 200
    df = pd.DataFrame({
        "y": rng.binomial(1, 0.3, n).astype(float),
        "a": rng.normal(size=n),
        "b": rng.normal(size=n),
    })
    df["y"] = (df["a"] * 0.9 + rng.normal(size=n) > 0).astype(float)
    return df


def test_resample_aucs_are_returned_and_paired_across_models():
    """Two models validated on the same frame must use the same resample
    indices, or their AUC difference is not a paired difference."""
    df = _two_column_frame()
    out_a = validate(df, "y", ["a"], n_bootstrap=50)
    out_b = validate(df, "y", ["a", "b"], n_bootstrap=50)
    assert len(out_a["resample_aucs"]) == len(out_b["resample_aucs"]) == 50
    assert out_a["resample_ids"] == out_b["resample_ids"]
    # Same seed -> same index sets -> a rerun reproduces exactly.
    again = validate(df, "y", ["a"], n_bootstrap=50)
    assert out_a["resample_aucs"] == again["resample_aucs"]


def test_two_models_actually_call_resample_indices_with_the_same_arguments(
    monkeypatch,
):
    """It is not enough that ``_resample_indices(same shape)`` returns the same
    matrix in isolation — validation must actually call it that way for both
    models, so a change that seeded by design columns or call order fails here."""
    real_resample_indices = ModelValidation._resample_indices
    calls: list[tuple[int, int, np.ndarray]] = []

    def spy(n_rows, n_bootstrap):
        matrix = real_resample_indices(n_rows, n_bootstrap)
        calls.append((n_rows, n_bootstrap, matrix.copy()))
        return matrix

    monkeypatch.setattr(ModelValidation, "_resample_indices", spy)
    df = _two_column_frame()
    validate(df, "y", ["a"], n_bootstrap=50)
    validate(df, "y", ["a", "b"], n_bootstrap=50)
    assert len(calls) == 2
    (n_rows_a, n_boot_a, matrix_a), (n_rows_b, n_boot_b, matrix_b) = calls
    assert (n_rows_a, n_boot_a) == (n_rows_b, n_boot_b) == (200, 50)
    assert np.array_equal(matrix_a, matrix_b)


def test_bootstrap_seed_is_the_pipeline_seed():
    from heavy_machinery.inferential_multivariate import ModelValidation
    assert ModelValidation.BOOTSTRAP_SEED == 20260801


def test_reselected_resamples_are_scored_on_their_own_columns(monkeypatch):
    """Selection alternates between two DISJOINT columns whose associations run
    in opposite directions, so a bug that scored a resample against the
    full-cohort columns instead of the ones chosen in that resample shows up.
    ``resample_aucs`` is checked against hand-computed values: fit on the chosen
    column over the RESAMPLED rows, predict on that column over the ORIGINAL
    rows, AUC against the original y."""
    import statsmodels.api as sm
    from heavy_machinery.inferential_multivariate import DeLong, VariableSelection

    rng = np.random.RandomState(11)
    n = 150
    y = rng.binomial(1, 0.4, n)
    df = pd.DataFrame({
        "y": y.astype(float),
        "pos": y * 1.4 + rng.normal(size=n),      # positively associated
        "neg": -(y * 1.4) + rng.normal(size=n),   # negatively associated
    })
    y_arr = df["y"].astype(int).to_numpy()
    n_bootstrap = 10
    call_count = {"i": 0}

    def alternating_select(frames, y_boot, candidates, **kwargs):
        col = "pos" if call_count["i"] % 2 == 0 else "neg"
        call_count["i"] += 1
        return [col], []

    monkeypatch.setattr(VariableSelection, "select_variables_imputed", alternating_select)
    out = validate(df, "y", ["pos"], n_bootstrap=n_bootstrap,
                   candidates=["pos", "neg"], selection_k=1)

    idx_matrix = ModelValidation._resample_indices(n, n_bootstrap)
    expected = []
    for i in range(n_bootstrap):
        col = "pos" if i % 2 == 0 else "neg"
        idx = idx_matrix[i]
        X_boot = np.column_stack([np.ones(n), df[col].to_numpy(float)[idx]])
        X_score = np.column_stack([np.ones(n), df[col].to_numpy(float)])
        fit = sm.Logit(y_arr[idx], X_boot).fit(disp=False)
        expected.append(float(DeLong.roc_auc(y_arr, np.asarray(fit.predict(X_score), dtype=float))))

    assert out["resample_aucs"] == pytest.approx(expected)
    assert out["selection_counts"] == {"pos": 5, "neg": 5}
    assert len(set(np.round(expected, 6))) > 1


def test_bootstrap_does_not_leak_raw_statsmodels_convergence_warnings():
    """Validation silences statsmodels' ConvergenceWarnings itself, so the guard
    travels with the code that emits them rather than with the caller."""
    import warnings as _w
    import numpy as np, pandas as pd
    from statsmodels.tools.sm_exceptions import ConvergenceWarning
    rng = np.random.default_rng(3)
    n = 60
    x = rng.normal(size=n)
    y = ((x + rng.normal(scale=.15, size=n)) > 0).astype(int)   # nearly separable -> some resamples fail
    df = pd.DataFrame({"x": x, "y": y})
    with _w.catch_warnings(record=True) as caught:
        _w.simplefilter("always")
        out = validate(df, "y", ["x"], n_bootstrap=40)
    raw = [c for c in caught if issubclass(c.category, ConvergenceWarning)]
    assert not raw, f"{len(raw)} raw ConvergenceWarning(s) escaped"
    assert out["failed_bootstraps"], "the data must make some resamples fail for this to mean anything"
