"""Shared publication-plotting primitives in plot_style.

These guard the properties the DDA/EDA figures rely on for correctness:
reproducible jitter, intervals that stay inside [0, 1], integer-aligned
histogram bins, and an AUC that agrees with sklearn.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest

from heavy_machinery.inferential_multivariate import DeLong, ModelValidation
from heavy_machinery.design import general as style  # the general profile's look and helpers


# ---------------------------------------------------------------------------
# Labels
# ---------------------------------------------------------------------------

def test_prettify_level():
    assert style.prettify_level(True, "high_stage") == "High stage"
    assert style.prettify_level(False, "high_stage") == "Low stage"
    # Unregistered boolean columns fall back to a neutral yes/no.
    assert style.prettify_level(True, "sign_f") == "Yes"
    # Ranges and thresholds are already readable, so they pass through.
    for raw in ("60-69", "80+", "<50", ">=3.64"):
        assert style.prettify_level(raw) == raw
    # Comparator tokens expand.
    assert style.prettify_level("low_le_4") == "Low ≤ 4"
    assert style.prettify_level("intermediate_5_9") == "Intermediate 5–9"


def test_prettify_label():
    assert style.prettify_label("halo_volume_ge3.64") == "Halo volume ≥ 3.64"
    assert style.prettify_label("diameter_cm_gt6") == "Max diameter (cm) > 6"
    assert style.prettify_label("age_bins_10") == "Age group"


# ---------------------------------------------------------------------------
# Statistical primitives
# ---------------------------------------------------------------------------

def test_labels_come_from_the_study_settings(monkeypatch):
    """Column and level names are study values: each study's settings.py gives them, the machinery only reads."""
    from library_of_stones import settings
    monkeypatch.setattr(settings, "COLUMN_LABELS", {"gcs_admission": "GCS on admission"}, raising=False)
    monkeypatch.setattr(settings, "BOOL_LEVEL_LABELS", {"died": ("Survived", "Died")}, raising=False)
    monkeypatch.setattr(settings, "LEVEL_LABELS", {"route": {"tp": "Transperineal"}}, raising=False)
    assert style.prettify_label("gcs_admission") == "GCS on admission"
    assert style.prettify_level(True, "died") == "Died"
    assert style.prettify_level("tp", "route") == "Transperineal"


def test_deterministic_rng_is_stable_across_calls():
    a = style.deterministic_rng("dda", "age", "sex").uniform(size=5)
    b = style.deterministic_rng("dda", "age", "sex").uniform(size=5)
    c = style.deterministic_rng("dda", "age", "side").uniform(size=5)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


def test_wilson_ci_brackets_the_estimate_and_stays_in_unit_range():
    lo, hi = ModelValidation.wilson_ci(5, 20)
    assert 0.0 <= lo < 0.25 < hi <= 1.0
    # Boundary counts must not produce an interval outside [0, 1].
    lo0, hi0 = ModelValidation.wilson_ci(0, 10)
    assert lo0 == 0.0 and 0.0 < hi0 < 1.0
    lo1, hi1 = ModelValidation.wilson_ci(10, 10)
    assert hi1 == pytest.approx(1.0) and 0.0 < lo1 < 1.0

    # More patients, a narrower interval.
    small = ModelValidation.wilson_ci(1, 2)
    large = ModelValidation.wilson_ci(100, 200)
    assert (large[1] - large[0]) < (small[1] - small[0])

    # Nothing observed at all is nan, not a crash.
    lo, hi = ModelValidation.wilson_ci(0, 0)
    assert np.isnan(lo) and np.isnan(hi)

    assert (style.errorbar_lengths([0.5, 0.2], [0.6, 0.1], [0.4, 0.3]) >= 0).all()


def test_wilson_ci_is_the_statsmodels_wilson_interval():
    from statsmodels.stats.proportion import proportion_confint
    for k, n in [(0, 10), (1, 3), (9, 10), (20, 20), (37, 105), (224, 247)]:
        lo, hi = proportion_confint(k, n, method="wilson")
        assert ModelValidation.wilson_ci(k, n) == (max(lo, 0.0), min(hi, 1.0))
    assert ModelValidation.wilson_ci(40, 40)[1] == 1.0  # statsmodels gives 1.0000000000000002
    lo, hi = ModelValidation.wilson_ci(np.array([0, 3]), np.array([0, 10]))
    assert np.isnan(lo[0]) and np.isnan(hi[0])
    assert (lo[1], hi[1]) == proportion_confint(3, 10, method="wilson")


def test_histogram_bin_edges_suit_integer_and_continuous_data():
    edges = style.histogram_bin_edges(np.array([1, 1, 2, 3, 6], dtype=float))
    assert edges[0] == pytest.approx(0.5)
    assert np.allclose(np.diff(edges), 1.0)

    rng = np.random.default_rng(1)
    values = rng.normal(size=300)
    edges = style.histogram_bin_edges(values)
    assert edges[0] == pytest.approx(values.min())
    assert edges[-1] == pytest.approx(values.max())

    assert style.freedman_diaconis_bins([1.0, 2.0, 3.0]) <= 3


def test_lowess_degenerate_cases():
    assert style.lowess_curve([1.0] * 20, [1.0] * 20) is None
    assert style.lowess_curve([1.0, 2.0], [1.0, 2.0]) is None


# ---------------------------------------------------------------------------
# Fast ROC AUC
# ---------------------------------------------------------------------------
# roc_auc replaces sklearn's roc_auc_score inside the bootstrap loops, so the
# published optimism-corrected numbers depend on the two agreeing. These pin
# that down, including the tie handling that is the only place they could part.

@pytest.mark.parametrize("tied", [False, True])
def test_roc_auc_matches_sklearn(tied):
    """Ties are the only place a rank-based AUC could disagree with the ROC."""
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(12 if tied else 11)
    for _ in range(200):
        n = int(rng.integers(20, 400))
        y = rng.integers(0, 2, n)
        if y.sum() in (0, n):
            continue
        score = (rng.integers(0, 3, n).astype(float) if tied
                 else rng.normal(size=n))
        assert DeLong.roc_auc(y, score) == pytest.approx(
            roc_auc_score(y, score), abs=1e-12
        )


def test_roc_auc_degenerate_cases():
    assert DeLong.roc_auc([0, 1, 0, 1], [2.0, 2.0, 2.0, 2.0]) == 0.5
    # AUC is undefined with one class; callers skip those resamples.
    assert np.isnan(DeLong.roc_auc([1, 1, 1], [0.1, 0.2, 0.3]))
    assert np.isnan(DeLong.roc_auc([0, 0, 0], [0.1, 0.2, 0.3]))
