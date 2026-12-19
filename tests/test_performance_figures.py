"""plots.plot_roc / plot_calibration / plot_decision_curve: drawn from saved validation only."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pytest

from heavy_machinery.design import YlivertainenPlotStyle
from heavy_machinery.inferential_multivariate import YlivertainenInferenceMultivariate as Inf
from heavy_machinery.design.inferential.general import InferentialDesign

PLOTS = YlivertainenPlotStyle(profile="general")
T = np.round(np.arange(.01, .81, .01), 2).tolist()


def _validation(shift):
    fpr = [0, .2, .5, 1]
    return {
        "n": 352, "events": 105, "imputations": 20, "bootstrap_resamples": 1000,
        "metrics": [{"metric": "AUC", "apparent": .70 + shift, "optimism_corrected": .69 + shift},
                    {"metric": "Brier score", "apparent": .19, "optimism_corrected": .192}],
        "roc_curves": {"curves": [{"fpr": fpr, "tpr": [0, .4 + shift, .7, 1], "auc": .7},
                                  {"fpr": fpr, "tpr": [0, .5 + shift, .8, 1], "auc": .72}]},
        "calibration": {"bins": [{"predicted": p, "observed": p + .02, "n": 35, "events": 10} for p in (.1, .3, .5)],
                        "slope_apparent": 1.0, "slope_corrected": .96, "intercept_apparent": 0.0, "intercept_corrected": .002,
                        "intercept_joint_apparent": 0.0, "intercept_joint_corrected": -.09,
                        "smooth": {"predicted": [.1, .3, .5, .7], "observed": [.12, .3, .52, None],
                                   "lo": [.05, .2, .4, None], "hi": [.2, .4, .6, None],
                                   "corrected": [.14, .3, .48, None],
                                   "ICI": .031, "E50": .024, "E90": .071,
                                   "apparent": {"ICI": .012, "E50": .01, "E90": .02},
                                   "histogram": {"edges": [0, .25, .5, .75, 1], "events": [10, 30, 40, 25],
                                                 "non_events": [120, 90, 30, 7]}}},
        "decision_curve": {"thresholds": T, "prevalence": .3,
                           "model": [max(.3 - t * (.6 - shift), 0) + .01 for t in T],
                           "model_corrected": [max(.3 - t * (.6 - shift), 0) for t in T],
                           "treat_all": [.3 - .7 * t / (1 - t) for t in T]},
    }


@pytest.fixture
def inference():
    obj = Inf([], {}, target='high_stage', resamples=1000)
    obj.validation_results = {"high_stage/delta_2023": _validation(0), "high_stage/experimental_model_1": _validation(.05),
                              "high_stage/single:age": _validation(-.1)}
    return obj


def test_roc_legend_shows_the_auc_of_the_curve_drawn_and_the_caption_the_corrected_auc(inference):
    """The curves are the apparent ROC, so their legend AUC is apparent; the corrected AUC and CI go in the caption."""
    inference.validation_results["high_stage/delta_2023"]["auc_ci_corrected"] = [.62, .76]
    fig, title, legend = PLOTS.plot_roc(inference, model_id="delta_2023")
    labels = " ".join(t.get_text() for t in fig.axes[0].get_legend().get_texts())
    assert "AUC 0.70" in labels and "0.69" not in labels
    assert "0.75" in labels                                   # the other model's apparent AUC
    assert "0.69 (0.62–0.76)" in legend and "apparent" in legend
    plt.close(fig)


def test_figures_refuse_before_results_are_loaded():
    for draw in (PLOTS.plot_roc, PLOTS.plot_calibration, PLOTS.plot_decision_curve):
        with pytest.raises(ValueError, match="load"):
            draw(Inf([], {}, target='high_stage', resamples=1000), model_id="delta_2023")


def test_roc_draws_the_model_over_the_others_without_resampling(inference, monkeypatch):
    fig, title, legend = PLOTS.plot_roc(inference, model_id="delta_2023")
    ax = fig.axes[0]
    black = [l for l in ax.lines if l.get_linewidth() > 2]
    assert len(black) == 1
    assert np.interp(.2, black[0].get_xdata(), black[0].get_ydata()) == pytest.approx(.45)   # mean of the two saved curves
    assert len([l for l in ax.lines if l.get_color() == InferentialDesign._OTHER]) == 1                        # one other model; singles excluded
    assert "Delta et al$^{10}$" in " ".join(t.get_text() for t in ax.get_legend().get_texts())
    assert "Delta et al¹⁰" in title and "$" not in title + legend
    assert not fig._suptitle and not ax.get_title()
    plt.close(fig)


def test_calibration_draws_the_smooth_curve_over_risk_groups_and_the_risk_spread_below(inference):
    """Variant D (picked 2026-12-15): curve + band + risk groups on top; mirrored histogram by outcome below."""
    fig, title, legend = PLOTS.plot_calibration(inference, model_id="delta_2023")
    top, below = fig.axes
    circles = [l for l in top.lines if l.get_marker() == "o" and l.get_linestyle() == "None"]
    assert sum(len(l.get_xdata()) for l in circles) == 3
    curve = [l for l in top.lines if l.get_color() == InferentialDesign._INK and l.get_linestyle() == "-"]
    assert len(curve) == 1 and np.allclose(curve[0].get_ydata()[:3], [.12, .3, .52])
    corrected = [l for l in top.lines if l.get_color() == InferentialDesign.COLORS[4]]
    assert len(corrected) == 1 and np.allclose(corrected[0].get_ydata()[:3], [.14, .3, .48])
    dashed = [l for l in top.lines if l.get_linestyle() == "--"]             # corrected recalibration, inside the groups
    assert min(dashed[0].get_xdata()) == pytest.approx(.1) and max(dashed[0].get_xdata()) == pytest.approx(.5)
    heights = [p.get_height() for p in below.patches]
    assert sum(h for h in heights if h > 0) == 105 and -sum(h for h in heights if h < 0) == 247
    texts = " ".join(t.get_text() for ax in fig.axes for t in ax.texts + (ax.get_legend().get_texts() if ax.get_legend() else []))
    assert "n = 352" in texts and "ICI 0.03" in texts and "E90 0.07" in texts
    assert "lowess" in legend.lower() and "apparent" in legend and "rms" in legend and "$" not in title + legend
    plt.close(fig)


def test_decision_curve_draws_the_curves_without_a_wins_band(inference):
    """S5: no shading or label claiming where the model 'beats' the defaults (point estimate, no uncertainty)."""
    fig, title, legend = PLOTS.plot_decision_curve(inference, model_id="delta_2023")
    ax = fig.axes[0]
    t = np.array(T); m = np.array(_validation(0)["decision_curve"]["model_corrected"])
    assert not ax.patches and not ax.texts and "beats" not in legend and "shading" not in legend.lower()
    assert len([l for l in ax.lines if l.get_color() == InferentialDesign._OTHER]) == 1
    black = [l for l in ax.lines if l.get_linewidth() > 2]
    assert np.allclose(black[0].get_ydata(), m[t <= .6]) and "optimism" in legend.lower()   # the corrected curve, said so
    plt.close(fig)


@pytest.fixture
def paired(inference, monkeypatch):
    """Two models, each with its own best single predictor, best model first."""
    import pandas as pd
    order = pd.DataFrame({"model_id": ["experimental_model_1", "delta_2023", "top_1_variable"],
                          "best_own_single": ["age", "age", None]})
    monkeypatch.setattr(inference, "_overview_frame", lambda target=None: order)
    return inference


def test_ranges_table_lists_where_each_model_beats_the_defaults_and_its_best_single(paired):
    table = paired.decision_curve_ranges(max_threshold=.65)
    assert list(table.iloc[:, 0]) == ["experimental_model_1", "delta_2023"]            # no partner, no row
    t = np.array(T); keep = (t >= .10) & (t <= .65)
    curve = lambda key: np.array(paired.validation_results[key]["decision_curve"]["model_corrected"])
    model, single = curve("high_stage/delta_2023"), curve("high_stage/single:age")
    base = np.maximum(np.array(_validation(0)["decision_curve"]["treat_all"]), 0)
    wins = t[keep & (model > np.maximum(base, single) + .001)]
    row = table.iloc[1]
    assert row["Best single predictor"] == "age"
    assert row.iloc[-1] == f"{wins.min():.0%}\u2013{wins.max():.0%}"
    assert "\u2013" in row.iloc[-2]


def test_decision_curve_grid_has_one_panel_per_model_with_its_partner_and_ranges(paired):
    fig, title, legend = PLOTS.plot_decision_curves(paired, max_threshold=.65)
    panels = [ax for ax in fig.axes if ax.get_visible() and ax.axison]
    assert [ax.get_title() for ax in panels] == ["Experimental model 1", "Delta et al$^{10}$"]
    table = paired.decision_curve_ranges(max_threshold=.65)
    for ax, (_, row) in zip(panels, table.iterrows()):
        words = " ".join(x.get_text() for x in ax.texts)
        assert row.iloc[-1] in words and row.iloc[-2] in words and "age" in words.lower()
        assert ax.get_xlim() == pytest.approx((.10, .65))
        model = max(ax.lines, key=lambda l: l.get_zorder())
        assert model.get_linestyle() == "-" and len(ax.lines) >= 4          # model, partner, treat all, treat none
    assert not fig._suptitle and "optimism" in legend.lower() and "$" not in title + legend
    plt.close(fig)


def test_calibration_grid_has_one_panel_per_model_with_its_corrected_slope(inference):
    fig, title, legend = PLOTS.plot_calibrations(inference)
    panels = [ax for ax in fig.axes if ax.axison]
    assert len(panels) == 2                                                # singles excluded
    for ax in panels:
        assert sum(len(l.get_xdata()) for l in ax.lines if l.get_marker() == "o") == 3
        assert "0.96" in " ".join(x.get_text() for x in ax.texts)
    assert "$" not in title + legend
    plt.close(fig)


def test_roc_legend_auc_uses_the_table_decimals(inference):
    import re
    fig, title, legend = PLOTS.plot_roc(inference, model_id="delta_2023")
    labels = " ".join(t.get_text() for t in fig.axes[0].get_legend().get_texts())
    assert re.findall(r"AUC (\d\.\d+)", labels) and all(len(a) == 4 for a in re.findall(r"(\d\.\d+)", labels.split("AUC", 1)[1]))
    plt.close(fig)


STUDY_WORDS = ("grade", "tumour", "tumor", "meningioma", "scan ", "work-up")


def _all_text(out):
    fig, *strings = out if isinstance(out, tuple) else (out,)
    from heavy_machinery.design.general import _LEGEND_ATTR
    texts = [*strings, *getattr(fig, _LEGEND_ATTR, {}).values()]
    texts += [t.get_text() for t in fig.findobj(plt.Text)]
    return " ".join(map(str, texts)).lower()


def test_no_study_words_and_a_generic_outcome_in_the_graphs(inference):
    import pandas as pd
    obj = Inf([], {}, target="died", resamples=1000)
    obj.validation_results = {f"died/{k.split('/')[1]}": v for k, v in inference.validation_results.items()}
    pooled = pd.DataFrame({"target": "died", "model_id": "m", "predictor_col": ["age", "IVH"], "or": [1.5, 3.0],
                           "or_ci_lo": [1.1, 1.5], "or_ci_hi": [2.0, 6.0], "p": [.01, .002],
                           "contrast": ["per 1 SD, original scale", ""], "z_sd": [12.0, np.nan]})
    outputs = {"forest": PLOTS.plot_inferential(pooled, target="died", model_id="m"),
               "roc": PLOTS.plot_roc(obj, model_id="delta_2023"),
               "calibration": PLOTS.plot_calibration(obj, model_id="delta_2023"),
               "decision": PLOTS.plot_decision_curve(obj, model_id="delta_2023")}
    for name, out in outputs.items():
        text = _all_text(out)
        assert not [w for w in STUDY_WORDS if w in text], (name, [w for w in STUDY_WORDS if w in text])
        assert "outcome (died)" in text, name
    assert "treat all" in _all_text(outputs["decision"]) and "treat none" in _all_text(outputs["decision"])
    plt.close("all")


def test_recalibration_lines_use_the_intercept_estimated_with_the_slope(inference):
    """The slope's own (joint) intercept, not the calibration-in-the-large one: slope .96 with -.09 puts 30% at 27.8%."""
    expected = 1 / (1 + np.exp(-(-.09 + .96 * np.log(.3 / .7))))
    one, _, legend = PLOTS.plot_calibration(inference, model_id="delta_2023")
    grid, _, _ = PLOTS.plot_calibrations(inference)
    for ax in [one.axes[0], *[a for a in grid.axes if a.axison]]:
        dashed = next(l for l in ax.lines if l.get_linestyle() == "--")
        assert np.interp(.3, dashed.get_xdata(), dashed.get_ydata()) == pytest.approx(expected, abs=1e-4)
    assert "\u22120.09" in legend or "-0.09" in legend
    plt.close("all")
