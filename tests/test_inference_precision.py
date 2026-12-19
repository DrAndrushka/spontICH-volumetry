import numpy as np
import pandas as pd
from heavy_machinery.inferential_multivariate import ModelValidation
from heavy_machinery.inferential_multivariate import YlivertainenInferenceMultivariate as Inf


def test_display_rounds_one_way_without_changing_order_or_raw_data():
    raw = pd.DataFrame({'auc': [.6746, .6744, .6744, .8, np.nan],
                        'p': [.0500123, .001, .2, .3, np.nan]})
    before = raw.copy(deep=True)
    shown = Inf([], {}, resamples=1000)._display_table(raw)
    assert shown.auc.tolist()[:4] == ['0.67', '0.67', '0.67', '0.80']
    assert shown.p.iloc[0] == '0.05001'
    pd.testing.assert_frame_equal(raw, before)


def test_validation_preserves_metric_and_resample_precision(monkeypatch):
    rng = np.random.default_rng(2026)
    frame = pd.DataFrame({'x': rng.normal(size=81), 'y': rng.integers(0, 2, 81)})
    ModelValidation._VALIDATION_CACHE.clear()
    measured = []
    from heavy_machinery.inferential_multivariate import DeLong
    original = DeLong.roc_auc
    def record(y, p):
        value = original(y, p)
        measured.append(value)
        return value
    monkeypatch.setattr(DeLong, 'roc_auc', record)
    out = ModelValidation.validate_imputed_frames([frame], 'y', ['x'], n_bootstrap=8, calibration=False)
    auc = out['metrics'][0]
    # Every stored AUC is a value the AUC function returned, unrounded.
    assert auc['apparent'] in measured
    assert len(out['resample_aucs']) == 8
    assert all(value in measured for value in out['resample_aucs'])
