"""S4: smooth calibration curve (lowess) with ICI, E50 and E90, optimism-corrected as rms::calibrate does.

The apparent curve is the final model on its own patients. Each bootstrap draw refits the model and
smooths it on the draw (train) and on the cohort (test); the corrected curve is the apparent curve minus
the mean train − test gap. ICI, E50 and E90 are |predicted − corrected curve| at each patient's own
prediction: mean, median, 90th percentile. No CI (rms gives none).
"""
import numpy as np
import pandas as pd

from heavy_machinery.inferential_multivariate import ModelValidation


def test_well_calibrated_risk_has_a_small_ici_and_a_miscalibrated_one_a_large_ici():
    rng = np.random.default_rng(3)
    risk = rng.uniform(.05, .8, 4000)
    y = (rng.random(4000) < risk).astype(int)
    (ici, e50, e90), curve = ModelValidation._smooth_calibration(y, risk)
    assert ici < .02 and e50 <= e90
    over = np.sqrt(risk)                      # predictions too high everywhere
    (ici_over, _, _), curve_over = ModelValidation._smooth_calibration(y, over)
    assert abs(ici_over - np.mean(over - risk)) < .02
    grid = ModelValidation.CALIBRATION_GRID
    assert curve.shape == grid.shape and np.nanmax(np.abs(curve - grid)[(grid > .1) & (grid < .75)]) < .05


def binary_frame():
    rng = np.random.default_rng(7)
    x = rng.normal(size=150)
    y = (x + rng.normal(size=150) > 0).astype(int)
    return pd.DataFrame({"y": y, "x": x, "z": rng.normal(size=150)})


def test_validation_saves_both_curves_and_ici_read_off_the_corrected_curve():
    df = binary_frame()
    res = ModelValidation.validate_imputed_frames([df, df.assign(z=df.z * .9)], "y", ["x", "z"], n_bootstrap=40)
    smooth = res["calibration"]["smooth"]
    y = df["y"].to_numpy()
    direct = np.mean([ModelValidation._smooth_calibration(y, np.asarray(p))[0] for p in res["_predictions"]], axis=0)
    assert np.allclose([smooth["apparent"][k] for k in ("ICI", "E50", "E90")], direct)
    grid = np.asarray(smooth["predicted"])
    corrected = np.asarray(smooth["corrected"], dtype=float)
    ok = np.isfinite(corrected)
    gaps = []
    for p in map(np.asarray, res["_predictions"]):
        g = np.abs(p - np.interp(p, grid[ok], corrected[ok], left=np.nan, right=np.nan))
        gaps.append(g[np.isfinite(g)])
    assert np.isclose(smooth["ICI"], np.mean([g.mean() for g in gaps]))
    assert np.isclose(smooth["E90"], np.mean([np.quantile(g, .9) for g in gaps]))
    curve = np.asarray(smooth["observed"], dtype=float)
    assert len(curve) == len(grid) == len(corrected) == len(smooth["lo"]) == len(smooth["hi"])
    inside = ~np.isnan(curve)
    assert (np.asarray(smooth["lo"])[inside] <= curve[inside] + 1e-12).all()
    hist = smooth["histogram"]
    assert np.isclose(sum(hist["events"]), y.sum()) and np.isclose(sum(hist["non_events"]), (1 - y).sum())


def test_an_overfitted_model_has_a_larger_corrected_ici_than_its_apparent_one():
    rng = np.random.default_rng(11)
    df = pd.DataFrame(rng.normal(size=(80, 7)), columns=[f"v{j}" for j in range(7)])
    df["y"] = (df.v0 + rng.normal(size=80) > 0).astype(int)
    smooth = ModelValidation.validate_imputed_frames([df], "y", [f"v{j}" for j in range(7)],
                                                     n_bootstrap=60)["calibration"]["smooth"]
    assert smooth["ICI"] > smooth["apparent"]["ICI"] + .01
    assert not isinstance(smooth["ICI"], list)                 # a number, no interval


def test_tied_predictions_smooth_without_a_warning():
    """A yes/no-predictor model gives most patients one risk; lowess's 0/0 there is handled, so stay quiet."""
    rng = np.random.default_rng(1)
    p = np.where(rng.random(258) < .85, .2, .6)
    y = (rng.random(258) < p).astype(int)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        stats, _ = ModelValidation._smooth_calibration(y, p)
    assert np.isfinite(stats).all()
