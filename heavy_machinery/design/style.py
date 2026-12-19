"""The profile picker. It holds no look: every colour, typeface, word and number style lives in
``design/<profile>.py`` and each section's graphs in ``design/<section>/<profile>.py``.

``YlivertainenPlotStyle(profile=…)`` is the picked profile: the profile's own file plus its file
in each section folder, joined into one object. A new profile is a copy of every ``general`` file;
one missing a section file stops when it is picked, naming the file to copy.
"""
from __future__ import annotations
import functools
import importlib
from pathlib import Path
import matplotlib.figure


def _figures_in(result):
    """Every matplotlib Figure a plot method returned, however it was packaged."""
    if isinstance(result, matplotlib.figure.Figure):
        return [result]
    if isinstance(result, dict):
        result = list(result.values())
    if isinstance(result, (list, tuple)):
        return [f for item in result for f in _figures_in(item)]
    return []


def _render_in_style(fig, style):
    """Make ``fig`` render inside the profile's ``style_context()`` whenever it is shown or saved.

    Text settings are resolved when a figure is rendered, not when it is drawn, and a
    notebook renders figures later, outside the drawing method. Without this the figure
    falls back to matplotlib's defaults at display time.
    """
    if getattr(fig, "_ylivertainen_styled", False):
        return
    draw, tightbbox = fig.draw, fig.get_tightbbox

    def draw_in_style(renderer):
        with style.style_context():
            return draw(renderer)

    def tightbbox_in_style(*args, **kwargs):
        with style.style_context():
            return tightbbox(*args, **kwargs)

    fig.draw, fig.get_tightbbox, fig._ylivertainen_styled = draw_in_style, tightbbox_in_style, True


def templated(method):
    """Mark a public ``plot_*`` method: its figures follow the profile's template rules."""
    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        result = method(self, *args, **kwargs)
        for fig in _figures_in(result):
            self.template_rules(fig)
            _render_in_style(fig, self)
        return result

    wrapper._templated = True
    return wrapper


SECTIONS = {
    "cleaning": "CleaningDesign",
    "dda": "DDADesign",
    "missingness": "MissingnessDesign",
    "eda": "EDADesign",
    "inferential": "InferentialDesign",
    "cutpoint": "CutpointDesign",
}
_DESIGN_DIR = Path(__file__).parent
_COMPOSED: dict = {}


def profiles() -> list[str]:
    """Every profile name: one ``design/<profile>.py`` file each."""
    return sorted(p.stem for p in _DESIGN_DIR.glob("*.py") if p.stem not in {"__init__", "style"})


def compose(profile: str, base: type) -> type:
    """``base`` joined with the profile's own class and its class in each section folder."""
    if profile not in profiles():
        raise ValueError(f"profile must be one of {profiles()}, not {profile!r}")
    if (profile, base) not in _COMPOSED:
        root = importlib.import_module(f"heavy_machinery.design.{profile}").ProfileStyle
        classes = []
        for section, name in SECTIONS.items():
            try:
                module = importlib.import_module(f"heavy_machinery.design.{section}.{profile}")
            except ModuleNotFoundError:
                raise FileNotFoundError(f"heavy_machinery/design/{section}/{profile}.py is missing — "
                                        f"copy heavy_machinery/design/{section}/general.py to start.") from None
            classes.append(getattr(module, name))
        _COMPOSED[(profile, base)] = type(f"{base.__name__}_{profile}", (base, *classes, root),
                                          {"__module__": base.__module__})
    return _COMPOSED[(profile, base)]


class YlivertainenPlotStyle:
    """The picked profile: ``YlivertainenPlotStyle(profile="general")``."""

    def __new__(cls, profile="general"):
        if cls is YlivertainenPlotStyle:
            cls = compose(profile, YlivertainenPlotStyle)
        return super().__new__(cls)
