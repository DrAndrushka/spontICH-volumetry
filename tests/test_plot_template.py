"""The profile="general" figure template: SciencePlots + Arial, closed box, applied only locally."""
from __future__ import annotations

from heavy_machinery import REPO_ROOT
import json
import subprocess
import sys

import matplotlib as mpl

from heavy_machinery.design import YlivertainenPlotStyle
from heavy_machinery import STUDY_ROOT


def test_general_profile_is_scienceplots_with_arial_and_a_closed_box():
    with YlivertainenPlotStyle(profile="general").style_context():
        rc = dict(mpl.rcParams)
    assert rc["font.sans-serif"][0] == "Arial"
    assert rc["mathtext.rm"] == "Arial"
    assert rc["xtick.direction"] == "in" and rc["ytick.direction"] == "in"
    assert rc["axes.spines.top"] and rc["axes.spines.right"]
    assert rc["xtick.top"] and rc["ytick.right"]
    assert rc["xtick.minor.visible"] and rc["ytick.minor.visible"]      # SciencePlots' minor ticks
    assert rc["pdf.fonttype"] == 42 and rc["ps.fonttype"] == 42           # fonts embedded


def test_importing_the_pipeline_never_changes_matplotlib_globally():
    """One clean interpreter for every import-time check (each extra one costs a Python start).

    Also: missingness.py must not load marimo, and mice.py must not load sklearn or joblib.
    Order matters: each module is checked right after it is the first one imported.
    """
    code = (
        "import json, sys, matplotlib as mpl\n"
        "before = {k: repr(v) for k, v in mpl.rcParams.items()}\n"
        "import heavy_machinery.missingness\n"
        "marimo = 'marimo' in sys.modules\n"
        "import heavy_machinery.mice\n"
        "ml = sorted(m for m in ('sklearn', 'joblib') if m in sys.modules)\n"
        "import heavy_machinery.design\n"
        "import heavy_machinery.inferential_multivariate, heavy_machinery.cutpoint, heavy_machinery.eda, heavy_machinery.dda\n"
        "after = {k: repr(v) for k, v in mpl.rcParams.items()}\n"
        "print(json.dumps(dict(marimo=marimo, ml=ml, rc=sorted(k for k in before if before[k] != after[k]))))\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                         cwd=STUDY_ROOT)  # a study must be active
    seen = json.loads(out.stdout.strip().splitlines()[-1])
    assert seen["marimo"] is False, "importing heavy_machinery.missingness loaded marimo"
    assert seen["ml"] == [], "importing heavy_machinery.mice loaded sklearn or joblib"
    assert seen["rc"] == [], "importing the pipeline changed matplotlib rcParams globally"


def test_drawing_code_never_hides_frame_edges():
    """The closed box is the template's call, so no drawing method may switch an edge off."""
    import re
    offenders = []
    for path in (REPO_ROOT / "heavy_machinery" / "design").rglob("*.py"):
        for i, line in enumerate(path.read_text().splitlines(), 1):
            if re.search(r"despine\(|spines\[[^\]]*\]\.set_visible\(False\)", line):
                offenders.append(f"{path}:{i}")
    assert offenders == []


def test_category_axes_get_no_minor_ticks_and_numeric_axes_keep_them():
    import matplotlib.pyplot as plt
    from matplotlib.ticker import NullLocator
    from heavy_machinery.design.style import templated

    class Demo:
        profile = "general"
        style_context = YlivertainenPlotStyle(profile="general").style_context
        template_rules = staticmethod(YlivertainenPlotStyle(profile="general").template_rules)

        @templated
        def plot_bars(self):
            with self.style_context():
                fig, ax = plt.subplots()
                ax.bar(["low", "high"], [3, 5])
            return fig

    fig = Demo().plot_bars()
    ax = fig.axes[0]
    assert isinstance(ax.xaxis.get_minor_locator(), NullLocator)       # category axis
    assert not isinstance(ax.yaxis.get_minor_locator(), NullLocator)   # numeric axis keeps minor ticks
    plt.close(fig)


def test_every_public_plot_method_is_templated():
    missing = [name for name in dir(YlivertainenPlotStyle)
               if name.startswith("plot_") and not getattr(getattr(YlivertainenPlotStyle, name), "_templated", False)]
    assert missing == []


def test_a_figure_renders_in_its_template_even_when_shown_later():
    """Fonts and mathtext are resolved at render time, so the figure must carry its style."""
    import matplotlib.pyplot as plt
    from matplotlib.artist import Artist
    from heavy_machinery.design.style import templated

    seen = {}

    class Probe(Artist):
        def draw(self, renderer):
            seen["font"] = mpl.rcParams["font.sans-serif"][0]
            seen["math"] = mpl.rcParams["mathtext.rm"]

    class Demo:
        profile = "general"
        style_context = YlivertainenPlotStyle(profile="general").style_context
        template_rules = staticmethod(YlivertainenPlotStyle(profile="general").template_rules)

        @templated
        def plot_probe(self):
            with self.style_context():
                fig, ax = plt.subplots()
                ax.add_artist(Probe())
            return fig

    fig = Demo().plot_probe()
    fig.draw_without_rendering()                      # rendered outside any style context, as marimo does
    assert seen == {"font": "Arial", "math": "Arial"}
    plt.close(fig)
