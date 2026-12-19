"""Step 6 — the DeLong comparison and the odds ratio behind "worth cutting?"."""
from __future__ import annotations

import numpy as np
import pytest


from heavy_machinery.inferential_multivariate import DeLong


def _paired(seed: int = 0, n: int = 400):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    return y, rng.normal(y * 0.9, 1.0)


# --- paired AUC comparison -------------------------------------------------
def test_delong_compares_two_scores_on_the_same_patients():
    y, x = _paired()

    # A score compared with itself has no difference at all.
    out = DeLong.delong_compare(y, x, x)
    assert out["difference"] == pytest.approx(0.0)
    assert out["difference_lo"] == pytest.approx(0.0)
    assert out["difference_hi"] == pytest.approx(0.0)

    noise = np.random.default_rng(1).normal(size=len(y))
    out = DeLong.delong_compare(y, x, noise)
    assert out["difference"] == pytest.approx(out["auc_a"] - out["auc_b"])

    assert DeLong.delong_compare(
        y, x, np.random.default_rng(2).normal(size=len(y)))["p"] < 0.01

    # Swapping the arguments flips the sign and leaves the p value alone.
    noise = np.random.default_rng(4).normal(size=len(y))
    forward = DeLong.delong_compare(y, x, noise)
    backward = DeLong.delong_compare(y, noise, x)
    assert forward["difference"] == pytest.approx(-backward["difference"])
    assert forward["p"] == pytest.approx(backward["p"])


def test_correlated_scores_get_a_narrower_interval_than_independence_implies():
    """Two scores on one cohort agree; ignoring that overstates the difference."""
    y, x = _paired()
    almost = x + np.random.default_rng(3).normal(scale=0.01, size=len(y))
    paired = DeLong.delong_compare(y, x, almost)
    a = DeLong.auc_with_ci(y, x, "higher")
    b = DeLong.auc_with_ci(y, almost, "higher")
    naive = float(np.sqrt(a["auc_var"] + b["auc_var"])) * 1.96
    assert (paired["difference_hi"] - paired["difference"]) < naive


# --- the comparison --------------------------------------------------------
