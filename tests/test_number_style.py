"""Each profile's NUMBER_STYLE block is the one place its table numbers are decided."""
import pytest
from heavy_machinery.design import general

# general follows the ICH paper (leading zero, "< 0.001", no top bound) and keeps a third decimal on either side of .05.
P_CASES = {
    general.ProfileStyle: [(0.0537, "0.054"), (0.0468, "0.047"), (0.05, "0.05"), (0.05001, "0.05001"),
                           (0.30, "0.30"), (0.0042, "0.004"), (0.0004, "< 0.001"), (0.9999, "1.00")],
}
PROFILES = [general.ProfileStyle]


@pytest.mark.parametrize("style, p, text", [(s, p, t) for s, cases in P_CASES.items() for p, t in cases])
def test_p_follows_the_profiles_rule(style, p, text):
    assert style.fmt_p(p) == text


@pytest.mark.parametrize("style", PROFILES)
def test_estimates_keep_two_decimals(style):
    assert style.fmt_est(0.7412) == "0.74"
    assert style.fmt_est(0.80) == "0.80"
    assert style.fmt_est_ci(0.68, 0.61, 0.70) == "0.68 (0.61–0.70)"


def test_table_cells_use_estimate_and_percent_decimals():
    fmt = general.ProfileStyle._format_display_value
    assert fmt(0.80) == "0.80"
    assert fmt(12.345, column="missing_pct") == "12.3"
    assert fmt(12, column="n_used") == "12"


@pytest.mark.parametrize("style", PROFILES)
def test_percent_has_one_decimal(style):
    assert style.fmt_pct(0.189) == "18.9%"


@pytest.mark.parametrize("style", PROFILES)
def test_settings_are_live(style, monkeypatch):
    monkeypatch.setitem(style.NUMBER_STYLE, "estimate_decimals", 3)
    lead = not style.NUMBER_STYLE["p_leading_zero"]
    monkeypatch.setitem(style.NUMBER_STYLE, "p_leading_zero", lead)
    monkeypatch.setitem(style.NUMBER_STYLE, "percent_decimals", 0)
    assert style.fmt_est(0.7412) == "0.741"
    assert style.fmt_p(0.31) == ("0.31" if lead else ".31")
    assert style.fmt_pct(0.189) == "19%"


# --- second pass: counts, signed zero, zero, measurements --------------------------------------
G = general.ProfileStyle


def test_any_n_column_is_a_whole_count():
    assert G._format_display_value(1000.0, column="delta_ref_n_paired") == "1000"
    assert G.fmt_count(16.0) == "16"


@pytest.mark.parametrize("style", PROFILES)
def test_a_rounded_away_negative_has_no_sign(style):
    assert style.fmt_est(-0.001) == "0.00"
    assert style.fmt_est_ci(-0.001, -0.03, 0.03).startswith("0.00 (")


def test_zero_takes_its_columns_decimals():
    assert G._format_display_value(0.0, column="missing_pct") == "0.0"
    assert G._format_display_value(0, column="missing_pct") == "0.0"
    assert G._format_display_value(0.0, column="skewness") == "0.00"
    assert G.fmt_est(0) == "0.00"


def test_measurements_print_at_their_own_precision():
    assert G.fmt_value(2018.0) == "2018"
    assert G.fmt_value(15.10) == "15.1"
    assert G.fmt_value(0.72) == "0.72"
    assert G.fmt_value(0.0042) == "0.0042"
    assert G.fmt_value(0.0) == "0"
    assert G._format_display_value(2018.0, column="min") == "2018"
    assert G._format_display_value(12.68, column="std") == "12.68"
    assert G._format_display_value(-0.2, column="skewness") == "-0.20"
    assert G._format_display_value(0.2, column="cv") == "0.20"


def test_inference_display_keeps_one_precision_per_column():
    import pandas as pd
    from heavy_machinery.inferential_multivariate import YlivertainenInferenceMultivariate as Inf
    shown = Inf([], {}, resamples=1000)._display_table(pd.DataFrame({"auc": [.6746, .6744, .8], "vif": [1.1452951, 1.15, 1.2]}))
    assert shown.auc.tolist() == ["0.67", "0.67", "0.80"]
    assert shown.vif.tolist() == ["1.15", "1.15", "1.20"]


def test_risk_thresholds_are_whole_percents():
    from heavy_machinery.cutpoint import CutpointTables
    assert CutpointTables._risk_range(0.27, 0.51, fmt=G) == "27%–51%"


def test_a_numeric_mode_is_a_measurement_and_a_text_mode_stays_text():
    assert G._format_display_value(2025.0, column="mode") == "2025"
    assert G._format_display_value("female", column="first_mode") == "female"
    assert G._format_display_value(69.0, column="first_mode_pct") == "69.0"
