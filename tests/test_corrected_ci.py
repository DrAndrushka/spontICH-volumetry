"""CIs for the optimism-corrected AUC / C-index, and the ordinal cut-points saved with validation.

The CI resamples patients against the FIXED apparent model (same draws as the optimism
bootstrap), takes the percentile interval, and shifts it by the optimism — the method the
Methods already use for the change in AUC. It must not move any existing number.
"""
import numpy as np
import pandas as pd

from heavy_machinery.inferential_multivariate import DeLong, ModelValidation


def binary_frame():
    rng = np.random.default_rng(7)
    x = rng.normal(size=120)
    y = (x + rng.normal(size=120) > 0).astype(int)
    return pd.DataFrame({"y": y, "x": x, "z": rng.normal(size=120)})


def ordinal_frame():
    rng = np.random.default_rng(11)
    x = rng.normal(size=150)
    latent = 1.2 * x + rng.logistic(size=150)
    y = np.digitize(latent, [-0.7, 0.9])
    return pd.DataFrame({"g": y, "x": x, "z": rng.normal(size=150)})


def metric(result, name):
    return next(m for m in result["metrics"] if m["metric"] == name)


def test_binary_corrected_auc_ci_is_shifted_fixed_model_percentile():
    df = binary_frame()
    res = ModelValidation.validate_imputed_frames([df], "y", ["x", "z"], n_bootstrap=60)
    p = np.asarray(res["_predictions"][0])
    y = df["y"].to_numpy()
    draws = ModelValidation._resample_indices(len(y), 60)
    fixed = [DeLong.roc_auc(y[draws[i]], p[draws[i]]) for i in res["resample_ids"]]
    auc = metric(res, "AUC")
    optimism = auc["apparent"] - auc["optimism_corrected"]
    lo, hi = np.percentile(fixed, [2.5, 97.5]) - optimism
    assert np.allclose(res["auc_ci_corrected"], [lo, hi])
    assert res["auc_ci_corrected"][0] < auc["optimism_corrected"] < res["auc_ci_corrected"][1]


def test_binary_corrected_brier_and_slope_cis_are_shifted_fixed_model_percentiles():
    df = binary_frame()
    res = ModelValidation.validate_imputed_frames([df], "y", ["x", "z"], n_bootstrap=60)
    p = np.asarray(res["_predictions"][0])
    y = df["y"].to_numpy()
    draws = ModelValidation._resample_indices(len(y), 60)
    for name, key, score in (
            ("Brier score", "brier_ci_corrected", lambda d: ModelValidation._brier(y[d], p[d])),
            ("Calibration slope", "slope_ci_corrected",
             lambda d: ModelValidation._quiet_logit_fit(
                 y[d], np.column_stack([np.ones(len(d)), ModelValidation._logit_clipped(p[d])])).params[1])):
        m = metric(res, name)
        fixed = [score(draws[i]) for i in res["resample_ids"]]
        lo, hi = np.percentile(fixed, [2.5, 97.5]) - (m["apparent"] - m["optimism_corrected"])
        assert np.allclose(res[key], [lo, hi])
        assert res[key][0] < m["optimism_corrected"] < res[key][1]


def test_binary_existing_metrics_unchanged_by_ci():
    df = binary_frame()
    ModelValidation._VALIDATION_CACHE.clear()
    res = ModelValidation.validate_imputed_frames([df], "y", ["x", "z"], n_bootstrap=60)
    # Pinned before the CI was added: the CI must not consume random draws or alter metrics.
    assert np.isclose(metric(res, "AUC")["optimism_corrected"], BINARY_CORRECTED_AUC, atol=1e-12)


def test_ordinal_corrected_c_index_ci_and_cut_points():
    df = ordinal_frame()
    res = ModelValidation.validate_ordinal_frames([df], "g", ["x", "z"], levels=["mild", "moderate", "severe"],
                                                  n_bootstrap=60)
    y = df["g"].to_numpy()
    eta = np.asarray(res["_predictions"][0])
    draws = ModelValidation._resample_indices(len(y), 60)
    fixed = [ModelValidation._c_index(y[draws[i]], eta[draws[i]]) for i in res["resample_ids"]]
    c = metric(res, "C-index")
    lo, hi = np.percentile(fixed, [2.5, 97.5]) - (c["apparent"] - c["optimism_corrected"])
    assert np.allclose(res["c_index_ci_corrected"], [lo, hi])
    assert res["c_index_ci_corrected"][0] < c["optimism_corrected"] < res["c_index_ci_corrected"][1]
    # Full specification: coefficients and cut-points of the apparent fit, cut-points increasing.
    beta, cuts, _ = ModelValidation._fit_ordinal(y, df[["x", "z"]].to_numpy(dtype=float))
    assert np.allclose(res["cut_points"], cuts)
    assert np.allclose([res["coefficients"][k] for k in ("x", "z")], beta)
    assert len(res["cut_points"]) == 2 and res["cut_points"][0] < res["cut_points"][1]
    assert np.allclose(eta, df[["x", "z"]].to_numpy() @ beta)


def test_ordinal_existing_metrics_unchanged_by_ci():
    df = ordinal_frame()
    res = ModelValidation.validate_ordinal_frames([df], "g", ["x", "z"], levels=["mild", "moderate", "severe"],
                                                  n_bootstrap=60)
    assert np.isclose(metric(res, "C-index")["optimism_corrected"], ORDINAL_CORRECTED_C, atol=1e-12)


BINARY_CORRECTED_AUC = 0.8191994582279591
ORDINAL_CORRECTED_C = 0.7028326429980432
