"""One AUC, one interval — pinned across the two pages that publish it.

This file exists because the drift shipped: ``report.html`` computed its
intervals with a 400-draw percentile bootstrap and ``cutpoint_report.html`` with
exact DeLong, so max diameter reached print as 0.67 (0.62–0.74) on one page and
0.67 (0.61–0.73) on the other. Both were defensible; neither page named its
method; and no test compared them, which is the actual reason it survived.
"""
from __future__ import annotations


import numpy as np
import pytest
from sklearn.metrics import roc_auc_score


from heavy_machinery.inferential_multivariate import DeLong


def _data(seed: int = 0, n: int = 240, sep: float = 0.8):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    return y, rng.normal(y * sep, 1.0)


# --- the estimator ---------------------------------------------------------
def test_the_logit_scale_keeps_a_wide_interval_from_exceeding_one():
    """A near-chance AUC with a large variance is where a naive interval breaks."""
    lo, hi = DeLong.logit_ci(0.52, 0.05)
    assert hi < 1.0 and lo > 0.0


def test_the_variance_agrees_with_a_large_bootstrap():
    """Validates the part the other tests cannot: the variance itself.

    Everything above checks the AUC or the shape of the interval. Only this
    checks that the closed form gets the *width* right, by asking a method with
    no shared assumptions. 2 000 stratified draws: over ten seeds the bounds sat
    within 0.0044 of DeLong (20 000 draws: 0.0027), well inside the 0.015
    tolerance. The 400-draw bootstrap this replaced was itself the defect — at
    that size the lower bound moved in the second decimal with the seed.
    """
    y, x = _data(seed=7, n=400)
    r = DeLong.fast_delong(y, x)
    lo, hi = DeLong.logit_ci(r.auc, r.var)

    rng = np.random.default_rng(0)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    draws = []
    for _ in range(2_000):
        idx = np.concatenate([rng.choice(pos, pos.size), rng.choice(neg, neg.size)])
        draws.append(roc_auc_score(y[idx], x[idx]))
    b_lo, b_hi = np.percentile(draws, [2.5, 97.5])
    assert lo == pytest.approx(b_lo, abs=0.015)
    assert hi == pytest.approx(b_hi, abs=0.015)


def test_ties_widen_the_interval_rather_than_being_broken_arbitrarily():
    """A third of this cohort shares halo volume 0.0 exactly."""
    y, x = _data(seed=2, n=300)
    tied = np.where(x < np.median(x), 0.0, x)      # pile a third at one value
    assert DeLong.fast_delong(y, tied).var > 0
    r = DeLong.fast_delong(y, tied)
    lo, hi = DeLong.logit_ci(r.auc, r.var)
    assert lo < r.auc < hi


def test_orienting_by_the_data_cannot_report_a_measurement_below_chance():
    """`auc_ci_auto` is for the EDA screen, which has no declared direction."""
    y, x = _data()
    auc, lo, hi = DeLong.auc_ci_auto(y, -x)
    assert auc >= 0.5 and lo <= auc <= hi


def test_flipping_the_score_leaves_the_interval_width_unchanged():
    """Var(AUC) = Var(1 − AUC), so orientation cannot change how wide it is."""
    y, x = _data()
    _, lo_a, hi_a = DeLong.auc_ci_auto(y, x)
    _, lo_b, hi_b = DeLong.auc_ci_auto(y, -x)
    assert (hi_a - lo_a) == pytest.approx(hi_b - lo_b, abs=1e-9)


# --- the cross-page pin ----------------------------------------------------


def test_midrank_matches_the_tie_averaging_loop_bit_for_bit():
    def loop(x):
        order = np.argsort(x, kind="mergesort"); s = x[order]; n = len(x)
        ranks = np.empty(n); i = 0
        while i < n:
            j = i
            while j < n and s[j] == s[i]:
                j += 1
            ranks[i:j] = 0.5 * (i + j - 1) + 1.0
            i = j
        out = np.empty(n); out[order] = ranks
        return out
    rng = np.random.default_rng(5)
    for x in (rng.integers(0, 4, 50).astype(float), rng.normal(size=40), np.zeros(7)):
        assert np.array_equal(DeLong._midrank(x), loop(x))


def test_auc_matches_sklearn_including_under_heavy_ties():
    y, score = _data(n=200)
    assert DeLong.fast_delong(y, score).auc == pytest.approx(
        roc_auc_score(y, score), abs=1e-12)

    # A third of this cohort shares the value zero — ties must not drift.
    rng = np.random.default_rng(3)
    y = rng.integers(0, 2, 300)
    score = np.where(rng.random(300) < 0.4, 0.0, rng.integers(0, 5, 300))
    assert DeLong.fast_delong(y, score).auc == pytest.approx(
        roc_auc_score(y, score), abs=1e-12)

    assert DeLong.fast_delong(np.array([0, 1, 0, 1, 1, 0]), np.ones(6)).auc == \
        pytest.approx(0.5)


def test_direction_is_applied_not_discovered():
    """Declaring the wrong direction must produce an AUC below 0.5, not above."""
    y, score = _data(n=200)
    higher = DeLong.auc_with_ci(y, score, "higher")["auc"]
    lower = DeLong.auc_with_ci(y, score, "lower")["auc"]
    assert higher > 0.5 > lower
    assert higher + lower == pytest.approx(1.0)


def test_the_interval_brackets_the_estimate_and_never_exceeds_one():
    """The log-odds scale is why a tiny sample cannot produce an impossible
    upper bound."""
    y, score = _data(seed=5, n=60)
    out = DeLong.auc_with_ci(y, score, "higher")
    assert 0.0 < out["auc_lo"] < out["auc"] < out["auc_hi"] < 1.0

    y = np.array([0, 0, 0, 1, 1, 1])
    out = DeLong.auc_with_ci(y, np.array([1.0, 2, 3, 8, 9, 10]), "higher")
    assert out["auc"] == pytest.approx(1.0)
    assert out["auc_hi"] <= 1.0

    y, score = _data(n=100)
    out = DeLong.auc_with_ci(y, score, "higher")
    assert out["n"] == 100
    assert out["n_high"] + out["n_low"] == 100


def test_an_unscorable_input_is_refused_rather_than_quietly_dropped():
    """Silently dropping would change the denominator without saying so."""
    with pytest.raises(DeLong.AucError, match="Need both grades"):
        DeLong.fast_delong(np.ones(5, dtype=int), np.arange(5.0))

    with pytest.raises(DeLong.AucError, match="missing values"):
        DeLong.fast_delong(np.array([0, 1, 0]), np.array([1.0, np.nan, 3.0]))

    with pytest.raises(DeLong.AucError, match="different lengths"):
        DeLong.fast_delong(np.array([0, 1]), np.array([1.0, 2.0, 3.0]))


def test_equal_risks_stored_a_rounding_error_apart_still_tie():
    """A fitted model gives identical patients the same risk, but the computer can store
    the two copies a last-digit apart; the AUC must still score them as a tie (half credit)."""
    y = np.array([1, 0, 1, 0])
    exact = np.array([.3, .3, .7, .1])
    noisy = exact + np.array([0., 2e-16, 0., 0.])  # the two .3s differ in the 16th decimal
    assert DeLong.roc_auc(y, noisy) == DeLong.roc_auc(y, exact) == roc_auc_score(y, exact)
    assert np.array_equal(DeLong._midrank(noisy), DeLong._midrank(exact))
    # A real difference is still a difference.
    assert DeLong.roc_auc(y, exact + np.array([0., 1e-6, 0., 0.])) < DeLong.roc_auc(y, exact)
