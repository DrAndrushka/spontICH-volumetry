"""Design profiles: every look lives in its profile's files; style.py only picks them.

``design/<profile>.py`` holds a profile's own palette, fonts, words and number style;
``design/<section>/<profile>.py`` its graphs. Nothing is shared between profiles.
"""
import re
import sys
from pathlib import Path

import pytest

from heavy_machinery.design import YlivertainenPlotStyle, style

DESIGN = Path(style.__file__).parent
SECTION_PLOTS = {"dda": "plot_univariate", "missingness": "plot_missingness", "eda": "plot_eda",
                 "inferential": "plot_model", "cutpoint": "plot_cutpoint"}


def test_general_and_neuroradiology_are_the_profiles():
    assert style.profiles() == ["general", "neuroradiology"]


def test_general_has_every_section():
    plots = YlivertainenPlotStyle(profile="general")
    for method in SECTION_PLOTS.values():
        assert callable(getattr(plots, method))


def test_style_py_holds_no_look():
    """No colour, no matplotlib setting, no words, no number style: only the picker."""
    source = Path(style.__file__).read_text()
    assert not re.search(r"#[0-9A-Fa-f]{6}\b", source)
    for word in ("rcParams", "rc_context", "font", "prettify", "COLUMN_LABELS", "_format_display_value",
                 "COLORS", "Arial"):
        assert word not in source, word


def test_init_only_re_exports():
    code = [line for line in (DESIGN / "__init__.py").read_text().splitlines()
            if line.startswith(("from ", "import ", "class ", "def "))]
    assert code == ["from heavy_machinery.design.style import YlivertainenPlotStyle  # noqa: F401"]


@pytest.fixture
def probe(monkeypatch):
    """A new profile the documented way, in memory: its own class plus one class per section, each from general."""
    import importlib, types
    def make(sections):
        monkeypatch.setattr(style, "profiles", lambda: ["general", "zz_probe"])
        general = importlib.import_module("heavy_machinery.design.general").ProfileStyle
        root = types.ModuleType("heavy_machinery.design.zz_probe")
        root.ProfileStyle = type("ProfileStyle", (general,), {"PROBE": True})
        monkeypatch.setitem(sys.modules, root.__name__, root)
        for section in sections:
            name = style.SECTIONS[section]
            base = getattr(importlib.import_module(f"heavy_machinery.design.{section}.general"), name)
            module = types.ModuleType(f"heavy_machinery.design.{section}.zz_probe")
            setattr(module, name, type(name, (base,), {}))
            monkeypatch.setitem(sys.modules, module.__name__, module)
        monkeypatch.setattr(style, "_COMPOSED", {})
    return make


def test_a_new_profile_copied_from_general_is_picked_up(probe):
    probe(style.SECTIONS)
    plots = YlivertainenPlotStyle(profile="zz_probe")
    assert plots.PROBE is True and callable(plots.plot_eda)


def test_a_profile_missing_a_section_file_stops_and_names_the_file_to_copy(probe):
    probe([s for s in style.SECTIONS if s != "eda"])
    with pytest.raises(FileNotFoundError, match=r"design/eda/zz_probe\.py.*copy .*design/eda/general\.py"):
        YlivertainenPlotStyle(profile="zz_probe")


def test_an_unknown_profile_names_the_valid_ones():
    with pytest.raises(ValueError, match="general"):
        YlivertainenPlotStyle(profile="nope")


def test_general_palette_is_the_agreed_cacao_espresso_set():
    from heavy_machinery.design import general as g
    assert g.ProfileStyle.COLORS == ("#CFA94F", "#7A6352", "#4F7270", "#C4CDB4",
                                     "#A8664A", "#BCCBD6", "#6F5A73", "#E1D2AE")
    assert (g.HG, g.G1, g.NS) == ("#CFA94F", "#7A6352", "#DAD4C6")
    assert len(set(map(str, g.ProfileStyle.DASHES))) == 8  # every colour gets its own dash


def test_greyed_text_stays_readable():
    from heavy_machinery.design import general as g
    assert g.NS_TEXT == "#8C8273"  # NS (#DAD4C6) is for lines; on white it is too faint for text


def _forest_line_colours(ax):
    import matplotlib.colors as mc
    return [mc.to_hex(l.get_color()).upper() for l in ax.lines if len(l.get_xdata()) == 2 and l.get_transform() == ax.transData]  # CI lines, not ref/separator lines


def test_forest_plots_draw_significant_rows_in_cacao_and_the_rest_in_grey():
    import matplotlib.pyplot as plt
    from heavy_machinery.design.style import YlivertainenPlotStyle
    from heavy_machinery.design.inferential.general import InferentialDesign
    plots = YlivertainenPlotStyle(profile="general")
    with plots.style_context():
        fig, (a, b) = plt.subplots(1, 2, figsize=(9, 2.5), layout="constrained")
        plots._forest_banded(a, ["sig", "ns"], [3.0, 1.2], [1.5, .5], [6.0, 3.0], [True, False],
                             accent=plots.COLORS[0], xlabel="OR", value_header="OR")
        InferentialDesign._forest_lr(["sig", "ns"], [3.0, 1.2], [1.5, .5], [6.0, 3.0], ax=b)
    for ax in (a, b):
        assert sorted(set(_forest_line_colours(ax))) == ["#CFA94F", "#DAD4C6"]
    plt.close(fig)


def test_forest_log_axis_shows_only_plain_number_ticks():
    import matplotlib.pyplot as plt
    from heavy_machinery.design.style import YlivertainenPlotStyle
    from heavy_machinery.design.inferential.general import InferentialDesign
    plots = YlivertainenPlotStyle(profile="general")
    with plots.style_context():
        fig, (a, b) = plt.subplots(1, 2, figsize=(9, 2.5), layout="constrained")
        # Under one decade wide: the range where matplotlib labels the log minor ticks.
        plots._forest_banded(a, ["x", "y"], [1.6, 2.4], [.8, 1.2], [3.3, 4.9], [False, True],
                             accent=plots.COLORS[0], xlabel="OR", value_header="OR")
        InferentialDesign._forest_lr(["x", "y"], [1.6, 2.4], [.8, 1.2], [3.3, 4.9], ax=b)
        fig.canvas.draw()
    for ax in (a, b):
        minor = [t.get_text() for t in ax.get_xticklabels(minor=True) if t.get_text()]
        assert minor == []  # no "4×10⁻¹" minor labels piling onto the major ones
        major = [t.get_text() for t in ax.get_xticklabels() if t.get_text()]
        assert major and all("10" not in t and "$" not in t for t in major), major
    plt.close(fig)
