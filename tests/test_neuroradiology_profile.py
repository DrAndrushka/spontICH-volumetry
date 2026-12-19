"""The neuroradiology profile: Springer Neuroradiology's figure rules on top of a copy of general.

Width 84 or 174 mm, height at most 234 mm, lettering 8–12 pt at that size, lines at least 0.3 pt,
panels lettered a, b, c (Neuroradiology submission guidelines, artwork section).
"""
import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.text import Text

from heavy_machinery.design import YlivertainenPlotStyle, style
from test_performance_figures import inference, paired  # noqa: F401  saved-validation fixtures

NR = YlivertainenPlotStyle(profile="neuroradiology")
MM = 25.4


def _saved_mm(fig):
    with NR.style_context():
        bb = fig.get_tightbbox(fig.canvas.get_renderer())
    return bb.width * MM, bb.height * MM


def _texts(fig):
    return [t for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip()]


def test_neuroradiology_is_a_profile_next_to_general():
    assert style.profiles() == ["general", "neuroradiology"]


def test_lettering_and_lines_follow_the_journal():
    with NR.style_context():
        import matplotlib as mpl
        sizes = [mpl.rcParams[k] for k in ("font.size", "axes.labelsize", "axes.titlesize",
                                           "xtick.labelsize", "ytick.labelsize", "legend.fontsize")]
        assert all(8 <= s <= 12 for s in sizes), sizes
        assert min(mpl.rcParams["lines.linewidth"], mpl.rcParams["axes.linewidth"]) >= .3


def test_column_widths_are_the_journals():
    assert NR.WIDTHS["single"] * MM == pytest.approx(84) and NR.WIDTHS["double"] * MM == pytest.approx(174)


@pytest.mark.parametrize("size", [(3.0, 2.4), (5.2, 3.7), (11.5, 6.4)])
def test_a_drawn_figure_ends_at_a_journal_column_with_journal_lettering(size):
    """Narrow, middling and far too wide figures all land on 84 or 174 mm without shrinking the text."""
    @style.templated
    def draw(self):
        with self.style_context():
            fig, ax = plt.subplots(figsize=size)
            ax.plot([0, 1], [0, 1])
            ax.set_xlabel("Risk")
            ax.set_ylabel("Net benefit")
        return fig
    fig = draw(NR)
    width, height = _saved_mm(fig)
    assert min(abs(width - 84), abs(width - 174)) <= 2, width
    assert height <= 234
    assert all(8 <= t.get_fontsize() <= 12 for t in _texts(fig))
    plt.close(fig)


def test_a_real_profile_figure_meets_the_rules(inference):  # noqa: F811
    fig = NR.plot_roc(inference, model_id="delta_2023")[0]
    width, height = _saved_mm(fig)
    assert min(abs(width - 84), abs(width - 174)) <= 2 and height <= 234
    assert all(8 <= t.get_fontsize() <= 12 for t in _texts(fig))
    widths = [np.min(np.atleast_1d(a.get_linewidth())) for a in fig.findobj(lambda a: hasattr(a, "get_linewidth"))
              if np.size(a.get_linewidth()) and np.min(np.atleast_1d(a.get_linewidth())) > 0]
    assert min(widths) >= .3
    plt.close(fig)


def test_panels_are_lettered_a_b_c_and_side_axes_are_not():
    @style.templated
    def draw(self):
        with self.style_context():
            fig, axes = plt.subplots(1, 3, figsize=(7, 2.5))
            axes[2].set_label("<side>")          # a side histogram belongs to the panel next to it
            for ax in axes:
                ax.plot([0, 1], [0, 1])
        return fig
    fig = draw(NR)
    letters = sorted(t.get_text() for t in _texts(fig) if t.get_text() in {"a", "b", "c"})
    assert letters == ["a", "b"]
    plt.close(fig)


def test_a_single_panel_gets_no_letter():
    @style.templated
    def draw(self):
        with self.style_context():
            fig, ax = plt.subplots(figsize=(3, 2.4))
            ax.plot([0, 1], [0, 1])
        return fig
    fig = draw(NR)
    assert not [t for t in _texts(fig) if t.get_text() == "a"]
    plt.close(fig)


def test_general_is_unchanged():
    general = YlivertainenPlotStyle(profile="general")
    assert general.WIDTHS == {"single": 3.6, "medium": 5.2, "double": 7.2}
    assert general.GENERAL["xtick.labelsize"] == 7


def test_light_lettering_is_darkened_to_4_5_to_1_and_dark_lettering_kept():
    import matplotlib.colors as mcolors
    @style.templated
    def draw(self):
        with self.style_context():
            fig, ax = plt.subplots(figsize=(3, 2.4))
            ax.text(.2, .2, "pale", color="#C4CDB4")
            ax.text(.6, .6, "dark", color="#7A6352")
        return fig
    fig = draw(NR)
    colour = {t.get_text(): mcolors.to_hex(t.get_color()) for t in _texts(fig)}
    lum = lambda h: sum(w * ((c / 12.92) if c <= .03928 else ((c + .055) / 1.055) ** 2.4)
                        for w, c in zip((.2126, .7152, .0722), mcolors.to_rgb(h)))
    assert 1.05 / (lum(colour["pale"]) + .05) >= 4.5
    assert colour["dark"] == "#7a6352"
    plt.close(fig)


def test_a_titled_panel_carries_its_letter_in_the_title():
    @style.templated
    def draw(self):
        with self.style_context():
            fig, axes = plt.subplots(1, 2, figsize=(7, 2.5))
            for ax, name in zip(axes, ("Clinical model", "Peng et al")):
                ax.plot([0, 1], [0, 1])
                ax.set_title(name)
        return fig
    fig = draw(NR)
    assert [ax.get_title(loc="left") for ax in fig.axes] == ["$\\bf{a}$  Clinical model", "$\\bf{b}$  Peng et al"]
    assert all(ax.get_title() == "" for ax in fig.axes)
    plt.close(fig)


HUES = ("latte", "lake", "sage", "mauve", "birch", "cacao", "teal", "rust", "plum", "gold", "espresso")


def _treat_all_styles(fig):
    """Line styles of every line drawn with the treat-all colour (lake), keys included."""
    import matplotlib.colors as mcolors
    lake = mcolors.to_hex(NR.ROLES[1])
    return {ln.get_linestyle() for ln in fig.findobj(plt.Line2D) if mcolors.to_hex(ln.get_color()) == lake}


def test_decision_curves_survive_black_and_white_print(paired):  # noqa: F811
    """Journal: the main information stays visible in black and white, and captions name no colour."""
    fig, _, legend = NR.plot_decision_curves(paired, max_threshold=.65)
    assert _treat_all_styles(fig) == {"-."}, "treat all is a dash-dot line, never a second solid line"
    assert not [h for h in HUES if h in legend.lower()]
    plt.close(fig)


def test_cutpoint_worth_and_zones_survive_black_and_white_print():
    from test_cutpoint_design import ran
    analysis = ran.__wrapped__()
    fig, _, legend = NR.plot_cutpoint(analysis, "worth")
    assert _treat_all_styles(fig) == {"-."}
    assert not [h for h in HUES if h in legend.lower()]
    plt.close(fig)
    fig, _, legend = NR.plot_cutpoint(analysis, "zones")
    assert not [h for h in HUES if h in legend.lower()] and "{" not in legend
    plt.close(fig)


def test_a_long_range_list_breaks_only_between_whole_ranges():
    runs = [(.29, .30), (.33, .33), (.36, .36), (.38, .38), (.41, .42)]
    lines = NR._runs_lines("number", runs)
    assert lines == ["number 29–30%, 33%, 36%, 38%,", "       41–42%"]
    assert NR._runs_lines("number", [(.15, .15)]) == ["number 15%"]
    assert NR._runs_lines("number", []) == ["number never"]


@pytest.mark.parametrize("step", ["usable", "flow"])
def test_cutpoint_forest_and_flowchart_fit_the_page_without_collisions(step):
    """Long cut-off names, the value column and the side boxes stay inside 174 mm, nothing touching."""
    import overlap_check
    from test_cutpoint_design import ran
    fig, _, _ = NR.plot_cutpoint(ran.__wrapped__(), step)
    with NR.style_context():
        renderer = fig.canvas.get_renderer()
        inside = fig.bbox.expanded(1.01, 1.01)
        hidden = {id(t) for ax in fig.axes if not ax.axison for t in ax.get_xticklabels() + ax.get_yticklabels()}
        spills = [t.get_text() for t in _texts(fig)
                  if id(t) not in hidden and not inside.contains(*t.get_window_extent(renderer).p1)]
        spills += [p for ax in fig.axes for p in ax.patches if p.get_window_extent(renderer).x1 > inside.x1]
    assert _saved_mm(fig)[0] <= 176 and not spills and not overlap_check.report(fig)
    plt.close(fig)


FLOW_STEPS = [("Identification", "Patients identified", []),
              ("Screening", "Records screened for eligibility", ["in brain"]),
              ("Screening", "Eligible patients", ["has grade"]),
              ("Included", "Final study cohort", [])]


def test_flowchart_follows_the_steps_with_cohort_and_notes(cleaning_obj):
    """Fig 1 in the manuscript's layout: phase bars, a box per step, each step's exclusions beside it, side panels."""
    import pandas as pd
    import overlap_check
    from test_cleaning import _flow_log
    from heavy_machinery.design import YlivertainenPlotStyle
    cleaning_obj.row_filter_log = _flow_log()
    cleaning_obj.df_rowfiltered = pd.DataFrame({"sex": ["female"] * 60 + ["male"] * 28, "age": range(20, 108)})
    fig, title, legend = YlivertainenPlotStyle(profile="neuroradiology").plot_flowchart(
        cleaning_obj, steps=FLOW_STEPS, cohort={"sex": "", "age": "Age"}, notes={"Imaging review": ["Two readers", "Consensus"]})
    words = [t.get_text() for t in fig.axes[0].texts]
    joined = " ".join(words)
    assert joined.count("(n = 100)") == 2 and "(n = 90)" in joined and "(n = 88)" in joined
    assert "Excluded (n = 10)" in words and "Excluded (n = 2)" in words
    assert {"Identification", "Screening", "Included"} <= set(words)
    assert "Final cohort (n = 88)" in words and "Male: 28/88 (31.8%)" in words and "Median age: 63.5 (IQR, 41.8–85.2)" in words
    assert {"Imaging review", "Two readers", "Consensus"} <= set(words)
    assert fig.get_figwidth() * 25.4 <= 176 and not overlap_check.report(fig) and title and legend


def test_flowchart_refuses_steps_that_leave_out_an_exclusion(cleaning_obj):
    import pytest
    from test_cleaning import _flow_log
    from heavy_machinery.design import YlivertainenPlotStyle
    cleaning_obj.row_filter_log = _flow_log()
    with pytest.raises(ValueError, match="has grade"):
        YlivertainenPlotStyle(profile="neuroradiology").plot_flowchart(cleaning_obj, steps=FLOW_STEPS[:2] + FLOW_STEPS[3:])
