"""Known-answer checks for the formulas behind the paper's agreement, cut-off and p-value numbers."""
import numpy as np
import pytest
from scipy.stats import fisher_exact

from awesome_recode import EnhancedTemporary, IchAnalyses, ManuscriptFigures, _p, _p3


def test_icc21_matches_shrout_fleiss_1979():
    # Shrout and Fleiss (1979), Table 2: 6 targets rated by 4 judges; ICC(2,1) = 0.29.
    x = np.array([[9, 2, 5, 8], [6, 1, 3, 2], [8, 4, 6, 8], [7, 1, 2, 6], [10, 5, 6, 9], [6, 2, 4, 7]], dtype=float)
    assert EnhancedTemporary._icc21(x) == pytest.approx(0.29, abs=0.005)


def test_ba_ratio_is_mean_and_limits_of_the_log_ratio():
    r = np.array([-0.1, 0.0, 0.1, 0.2])
    abc2 = np.array([10.0, 20.0, 30.0, 40.0, 0.0])          # the 0 mL patient is left out
    semi = np.append(abc2[:4] * np.exp(r), 5.0)
    ba = IchAnalyses._ba_ratio(abc2, semi)
    m, sd = r.mean(), r.std(ddof=1)
    assert ba["n"] == 4
    assert ba["mean"][0] == pytest.approx(np.exp(m))
    assert ba["lower"][0] == pytest.approx(np.exp(m - 1.96 * sd))
    assert ba["upper"][0] == pytest.approx(np.exp(m + 1.96 * sd))
    for key in ("mean", "lower", "upper"):
        est, lo, hi = ba[key]
        assert lo < est < hi


def test_youden_picks_the_cut_off_that_separates_the_groups():
    assert IchAnalyses._youden([0, 0, 1, 1], [1, 2, 3, 4]) == (1.0, 3.0, 1.0, 1.0)


def test_exact_rxc_equals_fisher_on_a_2x2_table():
    table = [[3, 7], [9, 2]]
    assert IchAnalyses._exact_rxc(table) == pytest.approx(fisher_exact(table)[1])


@pytest.mark.parametrize("p, holm, model", [(0.0004, "< 0.001", "< 0.001"), (0.004, "0.004", "0.004"),
                                            (0.177, "0.18", "0.177"), (0.048, "0.048", "0.048"), (0.5, "0.50", "0.500")])
def test_p_formats(p, holm, model):
    assert _p(p) == holm and _p3(p) == model


def test_brant_label_and_wording_follow_both_models():
    assert ManuscriptFigures._brant([{"brant_p": "<0.001"}, {"brant_p": "< 0.001"}]) == {"brant": "< 0.001", "brant_violated": True}
    assert ManuscriptFigures._brant([{"brant_p": "0.002"}, {"brant_p": "0.31"}]) == {"brant": "0.002 / 0.31", "brant_violated": False}


def test_boot_p_is_two_sided_and_capped():
    from awesome_recode import _boot_p
    assert _boot_p(np.array([1.0, 2.0, 3.0, -1.0])) == 0.5      # 1 of 4 draws at or below 0 → 2 × 0.25
    assert _boot_p(np.zeros(5)) == 1.0                          # no difference at all → p capped at 1


def test_ba_ratio_limit_cis_match_the_noncentral_t():
    # Carkeet (2015): limit CI = mean r ± SD r · q/√n, q the 2.5% and 97.5% points of nct(n − 1, 1.96·√n).
    from scipy.stats import nct
    r = np.array([-0.2, -0.05, 0.0, 0.1, 0.15, 0.3])
    ba = IchAnalyses._ba_ratio(np.ones(6), np.exp(r))
    n, m, sd = 6, r.mean(), r.std(ddof=1)
    q = nct.ppf([0.025, 0.975], n - 1, 1.96 * np.sqrt(n)) * sd / np.sqrt(n)
    assert ba["upper"][1:] == pytest.approx((np.exp(m + q[0]), np.exp(m + q[1])))
    assert ba["lower"][1:] == pytest.approx((np.exp(m - q[1]), np.exp(m - q[0])))


def test_bootstrap_results_are_computed_once_per_object(monkeypatch):
    # Tables 2a and 2b read the same bootstrap: the second call must reuse it, not draw again.
    import pandas as pd
    calls = []
    stub = dict(groups=None, pair_rows=[], rho=None, n_draws=0, frame=None, levels=[], n=0)
    monkeypatch.setattr(IchAnalyses, "_by_severity", lambda self, *a: calls.append(a) or stub)
    a = IchAnalyses(pd.DataFrame({"x": [1]}), "x")
    assert a.marker_by_severity() is a.marker_by_severity()
    assert len(calls) == 1


def _interaction_data(ordinal=False, n=400):
    import pandas as pd
    rng = np.random.default_rng(1)
    vol, ivh = rng.gamma(2.0, 10.0, n), rng.random(n) < 0.4
    lin = -2 + 0.05 * vol + 0.8 * ivh + 0.02 * vol * ivh
    if ordinal:
        latent = lin + rng.logistic(size=n)
        y = pd.Categorical(np.select([latent < 0, latent < 1.5], ["mild", "moderate"], "severe"),
                           categories=["mild", "moderate", "severe"], ordered=True)
    else:
        y = rng.random(n) < 1 / (1 + np.exp(-lin))
    return pd.DataFrame({"y": y, "vol": vol, "IVH": ivh})


def test_ivh_interaction_ors_are_the_logit_coefficients():
    # OR without IVH = exp(10·b1), with IVH = exp(10·(b1 + b3)), interaction = their ratio; p = LR test of b3.
    import statsmodels.api as sm
    from scipy.stats import chi2
    df = _interaction_data()
    r = IchAnalyses(df, "y")._ivh_numbers("vol", "IVH", "raw")
    X = sm.add_constant(df[["vol"]].assign(_m=df["IVH"].astype(float), _vm=df["vol"] * df["IVH"]))
    full, main = sm.Logit(df["y"].astype(float), X).fit(disp=0), sm.Logit(df["y"].astype(float), X.drop(columns="_vm")).fit(disp=0)
    b = full.params.to_numpy()
    assert r["method"] == "ML" and r["n"] == len(df)
    assert r["without"][0] == pytest.approx(np.exp(10 * b[1]))
    assert r["within"][0] == pytest.approx(np.exp(10 * (b[1] + b[3])))
    assert r["inter"][0] == pytest.approx(r["within"][0] / r["without"][0])
    assert r["p"] == pytest.approx(chi2.sf(2 * (full.llf - main.llf), 1))


def test_ordinal_ivh_interaction_matches_a_direct_proportional_odds_fit():
    from statsmodels.miscmodels.ordinal_model import OrderedModel
    df = _interaction_data(ordinal=True)
    a = IchAnalyses(df, "y")
    frame, _, _ = a._interaction_inputs("vol", "IVH")
    b, cov, p, method = a._interaction_fit(frame, "vol")
    X = frame[["vol", "_m"]].assign(_vm=frame["vol"] * frame["_m"])
    direct = OrderedModel(frame["_y"].astype(int), X, distr="logit").fit(method="bfgs", disp=False, maxiter=2000)
    assert method == "ordinal ML" and np.isnan(b[0])
    assert b[1:] == pytest.approx(direct.params[:3].to_numpy(), rel=1e-4)
    assert 0 <= p <= 1


def test_c_index_boot_of_identical_scores_has_no_difference():
    y = np.repeat([0, 1, 2], 20)
    x = np.arange(60, dtype=float)
    r = IchAnalyses._c_index_boot(y, x, x.copy(), [0, 1, 2])
    assert r["c"]["ABC/2"] == r["c"]["semi-auto"] == pytest.approx(1.0)
    assert r["d_ci"] == (0.0, 0.0) and r["p"] == 1.0


def test_corrected_scale_ci_shifts_by_the_optimism_difference_once():
    from awesome_recode import corrected_scale_ci
    # apparent Δ = 0.90 − 0.85 = 0.05; corrected Δ = 0.86 − 0.83 = 0.03 → the interval moves by −0.02
    assert corrected_scale_ci(0.01, 0.09, apparent_combined=0.90, corrected_combined=0.86,
                              apparent_single=0.85, corrected_single=0.83) == pytest.approx((-0.01, 0.07))
