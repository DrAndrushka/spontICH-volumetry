"""Failed bootstrap resamples carry their cause, and the workspace draws them as a flow."""
import numpy as np
import pandas as pd
import pytest
from heavy_machinery.inferential_multivariate import ModelValidation, YlivertainenInferenceMultivariate


def rare_marker_frames():
    """``m`` is 'yes' for 30 low-grade patients and a single high stage one (row 0)."""
    rng = np.random.default_rng(7)
    y = np.array([1] + [0] * 75 + [1] * 75)
    m = np.zeros(len(y))
    m[0] = 1
    m[1:31] = 1
    frame = pd.DataFrame({'y': y, 'x': y * .8 + rng.normal(size=len(y)), 'm': m})
    return [frame, frame.copy()]


def test_failed_resample_names_the_separating_predictor():
    frames = rare_marker_frames()
    with pytest.warns(UserWarning):
        out = ModelValidation.validate_imputed_frames(frames, 'y', ['x', 'm'], n_bootstrap=30, calibration=False)
    failed = [f for f in out['failed_bootstraps'] if f.get('stage') == 'model_fit']
    assert failed
    draws = ModelValidation._resample_indices(len(frames[0]), 30)
    for failure in failed:
        assert 0 not in draws[failure['resample']]  # the one high stage 'yes' patient was not drawn
        assert failure['separating'] == [dict(predictor='m', value=1.0, outcome=0)]


def inference_with(failures, *, total=1000, selection=True):
    from heavy_machinery.design import YlivertainenPlotStyle
    inference = object.__new__(YlivertainenInferenceMultivariate)
    inference.plots = YlivertainenPlotStyle(profile="general")
    result = dict(bootstrap_resamples=total, failed_bootstraps=failures)
    if selection:
        result['selection_counts'] = {}
    inference.validation_results = {'high_stage/top_6_variables': result,
                                    'high_stage/top_1_variable': dict(bootstrap_resamples=total, failed_bootstraps=[])}
    return inference


def midline_failure(resample):
    return dict(resample=resample, imputation=1, stage='model_fit', reason='RuntimeError',
                message='Model did not converge after 35 iterations.', predictors=['midline_positioning'],
                separating=[dict(predictor='midline_positioning', value=1.0, outcome=0)])


def test_schematic_draws_the_flow():
    schematic = inference_with([midline_failure(132), midline_failure(285)]).validation_failure_schematic
    assert schematic == "\n".join([
        "Bootstrap resamples                1000",
        "  │",
        "  ├─✖ excluded: did not converge      2  (0.2%)",
        "  │     #132, #285",
        "  │     selected: midline positioning",
        "  │     cause: 0 patients (high stage) with midline positioning",
        "  │            → complete separation",
        "  ▼",
        "Used for optimism correction        998"])


def test_schematic_when_every_resample_converged():
    assert inference_with([]).validation_failure_schematic == "\n".join([
        "Bootstrap resamples                1000",
        "  ▼",
        "Used for optimism correction       1000"])


def test_schematic_when_the_cause_was_not_identified():
    schematic = inference_with([midline_failure(9) | dict(separating=[])], selection=False).validation_failure_schematic
    assert "included" not in schematic and "selected" not in schematic
    assert "  │     cause: not identified as separation" in schematic
