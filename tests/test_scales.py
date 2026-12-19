"""Every phase standardises on the same scale, and says so where it prints.

These tests exist because of a real defect: the modelling phase standardised
lesion volume on the raw scale while the cut-point phase used log1p, so the same
329 patients were published as OR 1.73 in ``report.html`` and OR 1.96 in
``cutpoint_report.html``, with nothing on either page naming the scale. Both
numbers were arithmetically correct, which is why nothing caught it.

The scale reaches EDA odds ratios, the multivariable design matrix, and
figure footnotes. Each has a test here. A fix that mends one and misses another
puts two scales on the same page, one section apart, which is the same defect
wearing different clothes.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


from heavy_machinery.inferential_multivariate import ModelScale
from test_cutpoint_measurements import FIVE


# --------------------------------------------------------------------------
# One declaration
# --------------------------------------------------------------------------


def test_models_py_declares_a_scale_for_all_five_manuscript_measurements():
    assert all(ModelScale.declared_log_transform(c) is not None for c in FIVE)


# --------------------------------------------------------------------------
# One implementation
# --------------------------------------------------------------------------
def _skewed_cohort() -> pd.DataFrame:
    rng = np.random.default_rng(20260815)
    n = 240
    vol = rng.lognormal(mean=2.5, sigma=1.1, size=n)
    logit = -1.4 + 0.9 * (np.log1p(vol) - np.log1p(vol).mean())
    y = rng.random(n) < 1 / (1 + np.exp(-logit))
    return pd.DataFrame({"lesion_volume": vol, "high_stage": y})


def test_the_raw_scale_would_give_a_visibly_different_answer():
    """Guards the guard: the test above is only meaningful if the scales differ."""
    df = _skewed_cohort()
    y = df["high_stage"].to_numpy(dtype=float)
    x = df["lesion_volume"].to_numpy(dtype=float)
    import statsmodels.api as sm
    def per_sd_or(z):
        return float(np.exp(sm.Logit(y, sm.add_constant(z)).fit(disp=0).params[1]))
    logged = per_sd_or(ModelScale.standardise(x, log_x=True))
    raw = per_sd_or(ModelScale.standardise(x, log_x=False))
    assert abs(logged - raw) > 0.1


def test_standardise_uses_the_sample_sd_so_both_phases_round_alike():
    x = np.array([1.0, 2.0, 4.0, 8.0, 16.0])
    z = ModelScale.standardise(x, log_x=False)
    assert float(np.std(z, ddof=ModelScale.SD_DDOF)) == pytest.approx(1.0)


def test_zero_survives_the_log_transform():
    """A third of this cohort has no halo; plain log would drop exactly them."""
    x = np.array([0.0, 0.0, 1.0, 10.0, 100.0])
    assert np.isfinite(ModelScale.to_model_scale(x, log_x=True)).all()


def test_plain_log_is_declared_with_log_and_drops_nonpositive_values():
    from heavy_machinery.inferential_multivariate import ModelScale
    x = np.array([0.0, 1.0, np.e])
    assert np.isnan(ModelScale.to_model_scale(x, 'log')[0])
    assert ModelScale.to_model_scale(x, 'log')[1:] == pytest.approx([0.0, 1.0])
    assert ModelScale.to_model_scale(x, True) == pytest.approx(np.log1p(x))


def test_a_log_step_is_worded_and_re_expressed_once():
    """'Per doubling' and 'per 10% decrease' are the same log-scale fit, each OR raised to log(step) / SD."""
    from heavy_machinery.inferential_multivariate import ModelScale
    assert ModelScale.step_words(2) == 'per doubling'
    assert ModelScale.step_words(0.9) == 'per 10% decrease'
    assert ModelScale.step_words(1.1) == 'per 10% increase'
    beta, sd = 0.8, 0.2
    est, lo, hi = ModelScale.per_step(np.exp([beta, beta - .3, beta + .3]), sd, 0.9)
    assert est == pytest.approx(np.exp(beta * np.log(0.9) / sd))
    assert lo < est < hi                       # a step below 1 flips the interval; it comes back ordered


def test_a_measurement_is_named_with_its_scale():
    from heavy_machinery.inferential_multivariate import ModelScale
    assert ModelScale.name('Max diameter (cm)', sd='1.75') == 'Max diameter (per SD = 1.75 cm)'
    assert ModelScale.name('Age', sd='12.8') == 'Age (per SD = 12.8)'
    assert ModelScale.name('Tumor volume (cm³)', step=2) == 'Tumor volume (cm³; log scale, per doubling)'
    assert ModelScale.name('ADC value', step=0.9) == 'ADC value (log scale, per 10% decrease)'


@pytest.fixture
def clean_scales(monkeypatch):
    from heavy_machinery.inferential_multivariate import ModelScale
    monkeypatch.delenv(ModelScale.SCALES_ENV, raising=False)   # restored after the test
    return ModelScale


def test_notebook_scales_set_transform_and_step(clean_scales):
    """SCALES in the notebook: (transform, step) per column; log1p only with zeros, plain log only without."""
    ModelScale = clean_scales
    frame = pd.DataFrame({"zeros": [0.0, 1.0, 5.0, np.nan], "positive": [0.5, 1.0, 5.0, 2.0],
                          "flat": [1.0, 2.0, 3.0, 4.0], "adc": [0.6, 0.8, 1.1, 0.9]})
    ModelScale.declare({"zeros": ("log1p", 2.0), "positive": ("log", 2.0), "flat": ("raw", "sd"),
                        "adc": ("log", 0.8)}, frame)
    assert ModelScale.log_transform("zeros") is True
    assert ModelScale.log_transform("positive") == "log" and ModelScale.log_step("positive") == 2.0
    assert ModelScale.log_transform("flat") is False
    assert ModelScale.log_transform("adc") == "log" and ModelScale.log_step("adc") == 0.8


def test_notebook_scales_refuse_bad_entries(clean_scales):
    ModelScale = clean_scales
    frame = pd.DataFrame({"neg": [-1.0, 2.0], "x": [1.0, 2.0], "z": [0.0, 2.0]})
    for entry, message in ((("log", 2.0), "below zero"),):
        with pytest.raises(ValueError, match=message):
            ModelScale.declare({"neg": entry}, frame)
    for col, entry, message in (("x", ("sqrt", 2.0), "'raw', 'log' or 'log1p'"), ("x", ("raw", 0.8), "'sd'"),
                                ("x", ("log", "sd"), "'sd'"), ("x", "log", r"\(transform, step\)"),
                                ("z", ("log", 2.0), "has zeros"), ("x", ("log1p", 2.0), "no zeros"),
                                ("missing", ("log", 2.0), "not in the data")):
        with pytest.raises(ValueError, match=message):
            ModelScale.declare({col: entry}, frame)


def test_notebook_scales_and_models_py_cannot_both_declare(clean_scales, monkeypatch):
    from library_of_stones import models
    from heavy_machinery.eda import YlivertainenEDA
    ModelScale = clean_scales
    monkeypatch.setattr(models, "EDA_PREDICTORS", [YlivertainenEDA.PREDICTOR("x", log_transform=True)])
    with pytest.raises(ValueError, match="models.py"):
        ModelScale.declare({"x": ("log", 2.0)}, pd.DataFrame({"x": [1.0, 2.0]}))


def test_notebook_scales_reach_a_spawned_worker(clean_scales):
    """Validation runs in spawned processes: they must read the same declaration."""
    import os, subprocess, sys
    ModelScale = clean_scales
    ModelScale.declare({"positive": ("log", 2.0)}, pd.DataFrame({"positive": [0.5, 1.0]}))
    code = ("from heavy_machinery.inferential_multivariate import ModelScale; "
            "print(ModelScale.log_transform('positive'))")
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path))   # the worker finds the study like the parent
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert out.stdout.strip() == "log", out.stderr
