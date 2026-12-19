"""The one LR+/LR− function (EDA and cut-point): Katz interval; a ratio a zero cell makes infinite or zero is blank."""
import numpy as np
import pytest
from heavy_machinery.inferential_multivariate import ModelValidation

def test_likelihood_ratio_negative():
    """The same 2×2 read the other way: what does *not* seeing the sign mean?

    LR- = (1 - sens) / spec = (78/105) / (224/247). Same Katz construction as
    LR+, with the miss column standing where the hit column stood.
    """
    out = ModelValidation.likelihood_ratios(tp=27, fp=23, fn=78, tn=224)
    assert out["lr_neg"] == pytest.approx(0.8191, abs=1e-4)
    assert out["lr_neg_lo"] == pytest.approx(0.7269, abs=1e-3)
    assert out["lr_neg_hi"] == pytest.approx(0.9230, abs=1e-3)

    # A sign present in every high-stage spartan has FN = 0, so LR- is zero and its interval undefined: blank.
    out = ModelValidation.likelihood_ratios(tp=100, fp=3, fn=0, tn=247)
    assert np.isnan(out["lr_neg"]) and np.isfinite(out["lr_pos"])

    # No high stage patients at all: nothing to compute, and no crash.
    out = ModelValidation.likelihood_ratios(tp=0, fp=3, fn=0, tn=40)
    assert np.isnan(out["lr_neg"])


def test_likelihood_ratio_positive():
    """27 of 105 high stage flagged, 23 of 247 benign flagged.

    sens = 27/105 = 0.2571, spec = 224/247 = 0.9069, LR+ = sens / (1 - spec).
    Katz log-scale interval: exp(log LR+ ± 1.96 * sqrt(1/TP - 1/(TP+FN) + 1/FP - 1/(FP+TN))).
    """
    out = ModelValidation.likelihood_ratios(tp=27, fp=23, fn=78, tn=224)
    assert out["lr_pos"] == pytest.approx(2.7615, abs=1e-4)
    assert out["lr_pos_lo"] == pytest.approx(1.6631, abs=1e-3)
    assert out["lr_pos_hi"] == pytest.approx(4.5854, abs=1e-3)
    assert set(out) == {"lr_pos", "lr_pos_lo", "lr_pos_hi", "lr_neg", "lr_neg_lo", "lr_neg_hi"}

    # A sign that fires equally often in both groups carries no information.
    out = ModelValidation.likelihood_ratios(tp=20, fp=45, fn=85, tn=202)
    assert out["lr_pos_lo"] < 1.0 < out["lr_pos_hi"]

    # lab_invasion-shaped: never seen in a stage 1 spartan, so FP = 0 and LR+ is infinite: blank.
    out = ModelValidation.likelihood_ratios(tp=5, fp=0, fn=100, tn=247)
    assert np.isnan(out["lr_pos"]) and np.isnan(out["lr_pos_lo"]) and np.isfinite(out["lr_neg"])

    # No high stage patients at all: nothing to compute, and no crash.
    out = ModelValidation.likelihood_ratios(tp=0, fp=3, fn=0, tn=40)
    assert np.isnan(out["lr_pos"])


def test_a_ratio_with_no_data_behind_it_is_blank():
    """A rule that flags everyone has no negative results, so LR− is 0/0: blank, not a corrected number."""
    out = ModelValidation.likelihood_ratios(tp=40, fp=60, fn=0, tn=0)
    assert np.isnan(out["lr_neg"]) and np.isnan(out["lr_neg_lo"]) and np.isnan(out["lr_neg_hi"])
    assert out["lr_pos"] == pytest.approx(1.0)
    # A rule that flags no one has no positive results, so LR+ is 0/0.
    out = ModelValidation.likelihood_ratios(tp=0, fp=0, fn=40, tn=60)
    assert np.isnan(out["lr_pos"])
    assert out["lr_neg"] == pytest.approx(1.0)


def test_one_2x2_helper_serves_eda_and_cut_point():
    """The same four counts give the same Se, Sp, PPV, NPV, LR and OR in both stages."""
    import pandas as pd
    from heavy_machinery.cutpoint import YlivertainenCutpoint
    from heavy_machinery.eda import YlivertainenEDA
    shared = ModelValidation.accuracy_2x2(27, 23, 78, 224)
    cut = YlivertainenCutpoint._accuracy_metrics_from_counts(27, 23, 78, 224)
    y = pd.Series([1] * 27 + [0] * 23 + [1] * 78 + [0] * 224)
    x = pd.Series([1] * 50 + [0] * 302)
    eda = YlivertainenEDA._diagnostic_accuracy_binary_diagnostic_metrics(
        pd.DataFrame({"y": y, "x": x}), "y", "x", positive_class=1)
    for key, eda_key in [("sensitivity", "sensitivity"), ("specificity_lo", "specificity_lo"), ("ppv", "PPV"),
                         ("npv_hi", "NPV_hi"), ("lr_pos", "lr_pos"), ("lr_neg_lo", "lr_neg_lo"), ("or", "OR")]:
        assert cut[key] == shared[key] == eda[eda_key], key
    assert shared["or"] == pytest.approx(27 * 224 / (23 * 78))


def test_a_zero_cell_blanks_or_and_both_lrs_in_both_stages():
    """A zero cell makes the OR 0 or infinite: any number would come from a correction, not from patients."""
    from heavy_machinery.cutpoint import YlivertainenCutpoint
    for counts in [(5, 0, 100, 247), (100, 3, 0, 247)]:
        for out in (ModelValidation.accuracy_2x2(*counts), YlivertainenCutpoint._accuracy_metrics_from_counts(*counts)):
            assert all(np.isnan(out[k]) for k in ("or", "or_lo", "or_hi", "lr_pos", "lr_pos_hi", "lr_neg", "lr_neg_lo"))
            assert np.isfinite(out["sensitivity"]) and np.isfinite(out["specificity"])
