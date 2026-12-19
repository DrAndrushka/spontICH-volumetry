"""Step 6 — net benefit: is the rule worth following, and is the number better?"""
from __future__ import annotations

import numpy as np
import pytest
import statsmodels.api as sm


from heavy_machinery import cutpoint as cr
from heavy_machinery import cutpoint as dc
from heavy_machinery import cutpoint as ms


def _data(seed: int = 0, n: int = 300, sep: float = 0.9):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    return y, rng.normal(y * sep, 1.0)


# --- the arithmetic --------------------------------------------------------
def test_net_benefit_matches_the_formula_by_hand():
    """20 true positives, 10 false, 100 patients, threshold 0.2 → 0.2 − 0.1×0.25."""
    assert dc.YlivertainenCutpoint._decision_curve_net_benefit(20, 10, 100, np.array([0.2]))[0] == pytest.approx(
        0.20 - 0.10 * 0.25)

    # At a threshold near zero, flagging everyone costs nothing and finds all;
    # at t = prevalence, treating everyone breaks even.
    y = np.array([1] * 30 + [0] * 70)
    assert dc.YlivertainenCutpoint._decision_curve_treat_all_curve(y, np.array([1e-9]))[0] == pytest.approx(0.30, abs=1e-6)
    assert dc.YlivertainenCutpoint._decision_curve_treat_all_curve(y, np.array([0.30]))[0] == pytest.approx(0.0, abs=1e-9)


def test_the_extreme_rules_land_where_theory_says_they_must():
    # No false positives means nothing to charge for, at any threshold.
    y = np.array([1] * 40 + [0] * 60)
    x = np.array([10.0] * 40 + [0.0] * 60)
    assert np.allclose(dc.YlivertainenCutpoint._decision_curve_rule_curve(y, x, 5.0, ms.HIGHER, dc.YlivertainenCutpoint._decision_curve_threshold_grid(max_threshold=0.60)), 0.40)

    y, x = _data()
    t = dc.YlivertainenCutpoint._decision_curve_threshold_grid(max_threshold=0.60)
    flags_everyone = float(np.min(x) - 1.0)
    assert np.allclose(dc.YlivertainenCutpoint._decision_curve_rule_curve(y, x, flags_everyone, ms.HIGHER, t),
                       dc.YlivertainenCutpoint._decision_curve_treat_all_curve(y, t))

    # t/(1−t) is undefined at 1 and enormous just below it.
    t = dc.YlivertainenCutpoint._decision_curve_threshold_grid(0.99)
    assert t.max() < 1.0 and t.min() >= dc.MIN_THRESHOLD


# --- the fitter ------------------------------------------------------------
def test_the_hand_rolled_fit_matches_statsmodels():
    """It exists only for speed, so it has to agree with the reference."""
    y, x = _data(seed=3)
    mine = dc.YlivertainenCutpoint._decision_curve_irls(y.astype(float), x)
    reference = sm.Logit(y, sm.add_constant(x.reshape(-1, 1))).fit(disp=0).params
    assert mine == pytest.approx(tuple(reference), abs=1e-6)

    assert dc.YlivertainenCutpoint._decision_curve_irls(np.ones(50), np.arange(50.0)) is None

    # A logged measurement is fitted on the log scale, or the same column would
    # carry two different models in one report.
    x = np.array([0.0, 1.0, np.e - 1.0])
    from heavy_machinery.inferential_multivariate import ModelScale
    assert ModelScale.to_model_scale(x, True) == pytest.approx([0.0, np.log(2.0), 1.0])
    assert ModelScale.to_model_scale(x, False) == pytest.approx(x)


# --- optimism --------------------------------------------------------------
def test_correction_never_flatters_a_rule_chosen_on_noise():
    """On pure noise the apparent curve is all luck, so the correction bites."""
    rng = np.random.default_rng(11)
    y = rng.integers(0, 2, 250)
    x = rng.normal(0.0, 1.0, 250)
    grid = dc.YlivertainenCutpoint._decision_curve_threshold_grid(0.4)
    out = dc.YlivertainenCutpoint._decision_curve_corrected_curves(y, x, ms.HIGHER, False, grid, n_boot=150)
    assert dc.YlivertainenCutpoint._decision_curve_at_threshold(out["rule_corrected"], grid, 0.3) < dc.YlivertainenCutpoint._decision_curve_at_threshold(
        out["rule"], grid, 0.3)

    y, x = _data()
    a = dc.YlivertainenCutpoint._decision_curve_corrected_curves(y, x, ms.HIGHER, False, grid, n_boot=80, seed=5)
    b = dc.YlivertainenCutpoint._decision_curve_corrected_curves(y, x, ms.HIGHER, False, grid, n_boot=80, seed=5)
    assert np.allclose(a["rule_corrected"], b["rule_corrected"])

    y = np.array([1] + [0] * 60)
    out = dc.YlivertainenCutpoint._decision_curve_corrected_curves(y, np.arange(61.0), ms.HIGHER, False,
                              dc.YlivertainenCutpoint._decision_curve_threshold_grid(max_threshold=0.60), n_boot=10)
    assert np.isnan(out["rule"]).all() and out["n_valid"] == 0


def test_the_curve_scores_the_published_cut_point_not_a_re_derived_one():
    """Table S4 has to describe the same rule as every other table in the phase.

    The criterion's own optimum is an unrounded float; the manuscript prints a
    rounded one. On the halo index those differ by 0.0000155 with one
    high stage patient between them, which moved the published net benefit by
    0.003 and made S2 and S4 quietly describe two different rules.
    """
    y, x = _data()
    t = dc.YlivertainenCutpoint._decision_curve_threshold_grid(0.4)
    derived = cr.YlivertainenCutpoint._criteria_select(cr.YlivertainenCutpoint._criteria_sweep(y, x, ms.HIGHER), cr.YOUDEN)
    published = round(float(derived), 2)
    assert published != derived, "fixture must actually exercise the rounding"
    out = dc.YlivertainenCutpoint._decision_curve_corrected_curves(y, x, ms.HIGHER, False, t, cutoff=published,
                              n_boot=40)
    assert out["cutpoint"] == pytest.approx(published)
    assert out["derived_cutpoint"] == pytest.approx(derived)
    assert np.allclose(out["rule"], dc.YlivertainenCutpoint._decision_curve_rule_curve(y, x, published, ms.HIGHER, t))


# --- reading the curves ----------------------------------------------------
def test_useful_range_takes_the_widest_contiguous_run():
    """A rule useful at 10% and again at 40% but not between is not one rule."""
    t = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    curve = np.array([1.0, 0.0, 1.0, 1.0, 1.0, 0.0])
    assert dc.YlivertainenCutpoint._decision_curve_useful_range(curve, np.zeros_like(t), t) == (0.3, 0.5)

    t = np.array([0.1, 0.2, 0.3])
    assert np.isnan(dc.YlivertainenCutpoint._decision_curve_useful_range(np.zeros(3), np.ones(3), t)).all()


def test_runs_list_every_stretch_where_a_rule_beats_everything_else():
    """Each stretch is reported, a single step included: nothing is bridged and nothing is hidden."""
    t = np.round(np.arange(0.10, 0.20, 0.01), 2)
    treat_all = np.full(t.shape, 0.01)
    number = np.full(t.shape, 0.05)
    rule = np.array([0.06, 0.06, 0.05, 0.06, 0.00, 0.00, 0.06, 0.06, 0.06, 0.04])
    runs = dc.YlivertainenCutpoint._decision_curve_beats_runs(rule, t, treat_all, number)
    assert runs == [(0.10, 0.11), (0.13, 0.13), (0.16, 0.18)]
    assert dc.YlivertainenCutpoint._decision_curve_beats_runs(rule - 1, t, treat_all, number) == []


def test_step_6_optimism_scores_each_resample_on_the_whole_cohort(monkeypatch):
    """Harrell, as step 4 and the models: the rule and model found in a resample are scored on all patients."""
    y, x = _data()
    seen = []
    real_rule, real_model = cr.YlivertainenCutpoint._decision_curve_rule_curve, cr.YlivertainenCutpoint._decision_curve_model_curve
    def rule(y_s, x_s, *args):
        seen.append(len(y_s))
        return real_rule(y_s, x_s, *args)
    def model(y_s, x_s, log_x, t, *, coefficients=None, score_on=None):
        seen.append(len((score_on or (y_s, x_s))[0]))
        return real_model(y_s, x_s, log_x, t, coefficients=coefficients, score_on=score_on)
    monkeypatch.setattr(cr.YlivertainenCutpoint, "_decision_curve_rule_curve", staticmethod(rule))
    monkeypatch.setattr(cr.YlivertainenCutpoint, "_decision_curve_model_curve", staticmethod(model))
    grid = cr.YlivertainenCutpoint._decision_curve_threshold_grid(0.6)
    out = cr.YlivertainenCutpoint._decision_curve_corrected_curves(y, x, cr.HIGHER, False, grid, n_boot=20)
    assert out["n_valid"] > 0 and set(seen) == {len(y)}
