"""Rubin's rules with the Barnard–Rubin small-sample degrees of freedom, checked against R mice's pool.scalar."""
import numpy as np
import pytest

from heavy_machinery.inferential_multivariate import YlivertainenInferenceMultivariate as Inf

THETAS = np.array([0.41, 0.38, 0.47, 0.35, 0.44, 0.40, 0.39, 0.46, 0.37, 0.43])
SES = np.array([0.20, 0.21, 0.19, 0.22, 0.20, 0.21, 0.20, 0.19, 0.22, 0.21])


# R's answer for these inputs, pasted so the test needs no R launch. Produced on 2026-10-29 with
# R 4.6.1 and mice 3.19.0 (same to the last digit with mice 3.20.0, 2026-12-05) by:
#   r <- mice::pool.scalar(Q = THETAS, U = SES^2, n = 352, k = 7); r$qbar; r$t; r$df
R_POOL_SCALAR = {"qbar": 0.40999999999999998, "t": 0.043841111111111108, "df": 312.21030928419441}


def test_pooling_matches_r_mice_pool_scalar():
    pooled = Inf._rubin_pool(THETAS, SES, 352 - 7)
    assert pooled["coef"] == pytest.approx(R_POOL_SCALAR["qbar"], rel=1e-12)
    assert pooled["se"] ** 2 == pytest.approx(R_POOL_SCALAR["t"], rel=1e-12)
    assert pooled["df"] == pytest.approx(R_POOL_SCALAR["df"], rel=1e-10)


def test_df_is_finite_and_below_the_complete_data_df():
    pooled = Inf._rubin_pool(THETAS, SES, 345)
    assert np.isfinite(pooled["df"]) and pooled["df"] < 345


def test_no_between_imputation_variance_gives_the_observed_data_df():
    pooled = Inf._rubin_pool(np.full(5, 0.4), np.full(5, 0.2), 345)
    assert pooled["df"] == pytest.approx(345 * 346 / 348, rel=1e-3)


def test_one_dataset_uses_the_complete_data_df():
    assert Inf._rubin_pool(np.array([0.4]), np.array([0.2]), 345)["df"] == 345
