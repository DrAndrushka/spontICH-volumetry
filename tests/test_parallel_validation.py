"""Validation draws spread over worker processes give exactly the serial result."""
import json

import numpy as np

from heavy_machinery.inferential_multivariate import ModelValidation as MV
from heavy_machinery.inferential_multivariate import YlivertainenInferenceMultivariate as Inf
from tests.test_nested_validation import SCHEMA, _frame, _inference_run, _resamples


def _same(a, b):
    return json.dumps(a, sort_keys=False, default=float) == json.dumps(b, sort_keys=False, default=float)


def _ordinary(frames, **kw):
    prepared, cols = MV.prepare_imputed_validation(frames, SCHEMA, ["a", "b", "flag"], "event",
                                                   candidates=kw.get("candidates"))
    return MV.validate_imputed_frames(prepared, "event", cols, n_bootstrap=40, **kw)


def test_ordinary_validation_is_identical_on_workers():
    frames = [_frame(), _frame().assign(c=lambda f: f.c + .1)]
    kw = dict(candidates=["a", "b", "c", "flag"], selection_k=2)
    MV._VALIDATION_CACHE.clear()
    serial = _ordinary(frames, **kw)
    MV._VALIDATION_CACHE.clear()
    with MV.parallel(2):
        spread = _ordinary(frames, **kw)
    assert _same(serial, spread)


def test_nested_validation_is_identical_on_workers():
    frames = [_frame(), _frame()]
    resamples = _resamples(frames)
    resamples[3] = [resamples[3][0].assign(event=False)] * 2  # one failed resample keeps its place
    serial = MV.validate_nested(frames, resamples, SCHEMA, ["a", "b"], "event",
                                candidates=["a", "b", "c", "flag"], selection_k=2)
    with MV.parallel(2):
        spread = MV.validate_nested(frames, resamples, SCHEMA, ["a", "b"], "event",
                                    candidates=["a", "b", "c", "flag"], selection_k=2)
    assert _same(serial, spread) and serial["failed_bootstraps"][0]["resample"] == 3


def test_inference_ends_with_how_long_each_step_took(tmp_output, capsys):
    _inference_run(tmp_output)
    summary = capsys.readouterr().out.split("⏱️ INFERENCE TIMING")[-1]
    for step in ("Model fits", "Bootstrap validation", "ML or Firth", "Nested validation", "Total"):
        assert step in summary


def test_the_number_of_cores_does_not_change_the_saved_results_fingerprint():
    one = Inf([_frame()], SCHEMA, target="event", resamples=1000)._cache_components()
    eight = Inf([_frame()], SCHEMA, target="event", cores=8, resamples=1000)._cache_components()
    assert one == eight and np.isfinite(len(one))
