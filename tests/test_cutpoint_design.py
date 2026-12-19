"""General cut-point design: table numbers in the workspace's own style, and one graph per step."""
import numpy as np
import pytest

from heavy_machinery.design import YlivertainenPlotStyle

G = YlivertainenPlotStyle(profile="general")


def test_a_missing_p_is_blank():
    """The P values themselves are checked per profile in test_number_style.py."""
    assert G.fmt_p(np.nan) == ""


def test_estimates_and_intervals_keep_their_decimals():
    assert G.fmt_est(1.84) == "1.84"
    assert G.fmt_est(0.80) == "0.80"
    assert G.fmt_est(0.050, 3) == "0.050"
    assert G.fmt_est_ci(1.84, 1.32, 2.57) == "1.84 (1.32\u20132.57)"
    assert G.fmt_est_ci(1.84, np.nan, 2.57) == "1.84"
    assert G.fmt_value(15.1, 1) == "15.1" and G.fmt_value(0.0617, 4) == "0.0617"
    assert G.fmt_span(0.65, 0.80, 2) == "0.65\u20130.8"


def test_signed_values_use_a_plain_minus_and_blanks_are_empty():
    assert G.fmt_signed(-3.2, 1) == "-3.2"
    assert G.fmt_signed(-0.04, 1) == "0.0"
    assert G.fmt_signed(0.057, 3) == "0.057"
    assert G.BLANK == ""
    for fn in (G.fmt_est, G.fmt_signed):
        assert fn(None) == ""
    assert G.fmt_span(np.nan, 1, 1) == ""


# --- the seven step graphs ------------------------------------------------------------
STEPS = ("zeros", "cutoffs", "stability", "usable", "worth", "zones", "flow")


@pytest.fixture(scope="module")
def ran():
    from test_cutpoint_gate import cohort, stage
    analysis = stage()
    analysis.run(imputed_frames=[cohort(), cohort()], n_boot=40, max_threshold=0.60)
    return analysis


@pytest.mark.parametrize("step", STEPS)
def test_every_step_returns_a_graph_a_title_and_a_legend(ran, step):
    import matplotlib.figure
    fig, title, legend = G.plot_cutpoint(ran, step)
    assert isinstance(fig, matplotlib.figure.Figure) and fig.axes
    assert title and legend and title != legend
    drawn = [t.get_text() for ax in fig.axes for t in ax.texts] + [t.get_text() for t in fig.texts]
    assert fig._suptitle is None and title not in drawn and legend not in drawn


def test_the_worth_graph_draws_every_cut_off_and_says_where_each_beats_the_number(ran):
    fig, _, legend = G.plot_cutpoint(ran, "worth")
    panels = [ax for ax in fig.axes if ax.axison]
    assert len(panels) == len(ran.decision_curves)
    for ax, col in zip(panels, ran.decision_curves):
        words = " ".join(t.get_text() for t in ax.texts)
        assert "Beats the continuous measurement at" in words
        for rule, r in ran.decision_curves[col]["rules"].items():
            assert f"{G.CUTPOINT_RULES[rule]} {r['label']}" in words, (col, rule)
        if "rule_in" in ran.decision_curves[col]["rules"]:
            triangles = [l for l in ax.lines if l.get_marker() == "^"]
            assert len(triangles) == 1 and triangles[0].get_linestyle() == "None"
    assert "whole percent" in legend


def test_a_step_that_does_not_exist_or_has_not_run_is_refused(ran):
    from test_cutpoint_gate import stage
    with pytest.raises(ValueError, match="step must be one of"):
        G.plot_cutpoint(ran, "breakpoint")
    with pytest.raises(RuntimeError, match="run"):
        G.plot_cutpoint(stage(), "zeros")


def test_the_usable_forest_has_a_rule_in_and_a_rule_out_panel(ran):
    fig, _, _ = G.plot_cutpoint(ran, "usable")
    assert [ax.get_xlabel() for ax in fig.axes] == ["LR+ (95% CI)", "LR− (95% CI)"]
