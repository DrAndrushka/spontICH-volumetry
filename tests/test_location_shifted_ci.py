"""AUC-gain intervals follow Noma et al 2021: refit in every draw, percentiles, shift by the optimism."""
import numpy as np
import pandas as pd
import pytest

from heavy_machinery.inferential_multivariate import DeLong
from heavy_machinery.inferential_multivariate import ModelComparison as MC
from heavy_machinery.inferential_multivariate import ModelValidation as MV

N, B = 150, 40


def _frames(seed=7, noise=0):
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame({"a": rng.normal(size=N), "b": rng.normal(size=N)})
    for j in range(noise):
        frame[f"n{j}"] = rng.normal(size=N)
    frame["event"] = (rng.uniform(size=N) < 1 / (1 + np.exp(-(frame.a + .5 * frame.b - .7)))).astype(int)
    return [frame, frame.assign(b=frame.b + .05)]


def test_each_draw_keeps_the_refitted_models_own_auc():
    """The AUC of the model refit on draw i, scored on draw i's patients, averaged over imputations."""
    frames = _frames()
    result = MV.validate_imputed_frames(frames, "event", ["a", "b"], n_bootstrap=B, calibration=False)
    y = frames[0]["event"].to_numpy()
    expected = []
    for idx in MV._resample_indices(N, B):
        aucs = []
        for f in frames:
            X = np.column_stack([np.ones(N), f[["a", "b"]].to_numpy(float)])[idx]
            aucs.append(DeLong.roc_auc(y[idx], MV._quiet_logit_fit(y[idx], X).predict(X)))
        expected.append(np.mean(aucs))
    assert result["resample_ids"] == list(range(B))
    assert result["resample_train_aucs"] == pytest.approx(expected, abs=1e-12)


def test_interval_is_the_shifted_percentiles_of_paired_refitted_differences():
    model = dict(resample_ids=[0, 1, 2, 3, 4], resample_train_aucs=[.80, .82, .78, .81, .79])
    single = dict(resample_ids=[0, 1, 3, 4], resample_train_aucs=[.70, .69, .72, .71])  # draw 2 failed
    lo, hi, n = MC.location_shifted_ci(model, single, corrected_delta=.07, apparent_delta=.09)
    diff = np.array([.10, .13, .09, .08])
    want = np.percentile(diff, [2.5, 97.5]) + (.07 - .09)
    assert (lo, hi, n) == (pytest.approx(want[0]), pytest.approx(want[1]), 4)


def test_refitting_widens_an_overfit_models_interval():
    """Twelve noise predictors: refitting in each draw shows the wobble a fixed model hides."""
    frames = [_frames(noise=12)[0]]
    cols = ["a", "b"] + [f"n{j}" for j in range(12)]
    big = MV.validate_imputed_frames(frames, "event", cols, n_bootstrap=B, calibration=False)
    one = MV.validate_imputed_frames(frames, "event", ["a"], n_bootstrap=B, calibration=False)
    get = lambda r, f: next(m for m in r["metrics"] if m["metric"] == "AUC")[f]
    lo, hi, _ = MC.location_shifted_ci(big, one, corrected_delta=get(big, "optimism_corrected") - get(one, "optimism_corrected"),
                                       apparent_delta=get(big, "apparent") - get(one, "apparent"))
    y = frames[0]["event"].to_numpy()
    fixed = [DeLong.roc_auc(y[i], np.asarray(big["_predictions"][0])[i]) - DeLong.roc_auc(y[i], np.asarray(one["_predictions"][0])[i])
             for i in MV._resample_indices(N, B)]
    f_lo, f_hi = np.percentile(fixed, [2.5, 97.5])
    assert hi - lo > f_hi - f_lo
