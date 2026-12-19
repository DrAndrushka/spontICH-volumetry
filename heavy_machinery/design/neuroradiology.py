"""The neuroradiology profile: a copy of general set to Springer Neuroradiology's artwork rules.

Width 84 or 174 mm, height at most 234 mm, Arial lettering 8–12 pt at that size, lines at least 0.3 pt,
panels lettered a, b, c (submission guidelines, artwork section). Numbers and words are general's: the
journal sets no number style. Nothing here is shared with another profile; ``design/<section>/neuroradiology.py``
builds the graphs on it.
Importing does not change matplotlib settings.
"""
from __future__ import annotations
import hashlib
import math
import re
from decimal import Decimal
import matplotlib as mpl
import matplotlib.figure
import matplotlib.text
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd



def _missing(value) -> bool:
    try:
        return value is None or not math.isfinite(float(value))
    except (TypeError, ValueError):
        return True


def _trim(text: str) -> str:
    """Drop trailing zeros (``0.80`` → ``0.8``); a rounded-away negative is plain ``0``."""
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return "0" if text in ("-0", "") else text


class ProfileStyle:
    """The neuroradiology profile's look: general's palette, words and numbers at the journal's sizes.

    Each section's graphs are built on it in ``design/<section>/neuroradiology.py``.
    """

    def __init__(self, profile="neuroradiology"):
        self.profile = profile
    # Agreed 2026-12-08: cacao pod, espresso, dark teal, pale sage, rust, pale blue, plum, sand.
    # Light and dark alternate so neighbouring series stay apart in greyscale.
    COLORS = ("#CFA94F", "#7A6352", "#4F7270", "#C4CDB4",
              "#A8664A", "#BCCBD6", "#6F5A73", "#E1D2AE")
    # The drawing code names colours by role. Old role name → colour in this palette:
    # latte→cacao, lake→dark teal, sage→pale sage, oat→sand (bands), mist→pale blue,
    # mauve→plum, birch→warm grey, espresso→espresso (dark ink).
    ROLES = ("#CFA94F", "#4F7270", "#C4CDB4", "#E1D2AE",
             "#BCCBD6", "#6F5A73", "#DAD4C6", "#7A6352")
    DASHES = ("-", (0, (4, 1.4)), (0, (1, 1.2)), (0, (5, 1.2, 1, 1.2)),
              (0, (3, 1, 1, 1, 1, 1)), (0, (8, 2)), (0, (1, 2.5)), (0, (3, 1.2, 3, 1.2, 1, 1.2)))
    # The journal's column widths (84 and 174 mm); medium is a drawing width that lands on 174 mm.
    WIDTHS = {"single": 84 / 25.4, "medium": 129 / 25.4, "double": 174 / 25.4}
    MAX_HEIGHT = 234 / 25.4
    LETTERING = (8, 10)   # the journal allows 8–12 pt but asks for minimal variance within a figure
    BASE = {
        "axes.prop_cycle": mpl.cycler(color=COLORS), "image.cmap": "Greys",
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "mathtext.fontset": "custom", "mathtext.default": "regular",
        "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": 0.8, "axes.grid": False,
        "axes.facecolor": "white", "axes.edgecolor": "black",
        "axes.labelcolor": "black", "text.color": "black",
        "xtick.color": "black", "ytick.color": "black",
        "xtick.direction": "out", "ytick.direction": "out",
        "legend.frameon": False, "figure.dpi": 110,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
        "savefig.facecolor": "white", "figure.facecolor": "white",
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    }
    GENERAL = {
        "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
        "lines.linewidth": 1.0, "lines.markersize": 4,
    }
    # profile="general": SciencePlots ("science" + "nature") in Arial with a closed
    # box. Its own serif font and LaTeX are replaced: both journals ask for
    # Helvetica/Arial, and mathtext in Arial sets superscripts (et al$^{10}$) in
    # the body face, which a Unicode superscript in Arial cannot do.
    SCIENCE = {
        "text.usetex": False,
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "mathtext.fontset": "custom", "mathtext.default": "regular",
        "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold",
        "axes.spines.top": True, "axes.spines.right": True,
        "xtick.top": True, "ytick.right": True,
        "xtick.direction": "in", "ytick.direction": "in",
        # Wider than the default 3.5 pt so the x and y labels at the corner (0, 0) never touch.
        "xtick.major.pad": 7, "ytick.major.pad": 6, "xtick.minor.pad": 7, "ytick.minor.pad": 6,
        "axes.facecolor": "white",
    }
    _BASE_KEPT = ("axes.prop_cycle", "image.cmap", "legend.frameon", "figure.facecolor",
                  "savefig.bbox", "savefig.pad_inches", "savefig.facecolor",
                  "pdf.fonttype", "ps.fonttype", "svg.fonttype")
    def template_rules(self, fig):
        """General's tick rule, then the journal's: lettering 8–12 pt, panels a, b, c, a column width."""
        self._minor_ticks(fig)
        if getattr(fig, "_journal_fitted", False):   # a plot method that wraps another is fitted once
            return
        fig._journal_fitted = True
        low, high = self.LETTERING
        for text in fig.findobj(matplotlib.text.Text):
            text.set_fontsize(min(max(text.get_fontsize(), low), high))
        self._readable_text(fig)
        self._panel_letters(fig)
        self._fit_to_column(fig)

    @staticmethod
    def _panel_letters(fig):
        """Bold a, b, c above the top-left corner of each panel, row by row; one panel gets none.

        Colour bars and axes labelled ``<side>`` (a histogram that belongs to the panel beside it) are not panels.
        """
        panels = [ax for ax in fig.axes if ax.get_visible() and ax.axison and ax.get_label() not in ("<colorbar>", "<side>")]
        if len(panels) < 2:
            return
        place = lambda ax: (-round(ax.get_position().y1, 2), round(ax.get_position().x0, 2))
        for letter, ax in zip("abcdefghijklmnopqrstuvwxyz", sorted(panels, key=place)):
            title, size = ax.get_title(), ax.title.get_fontsize()
            if title:   # a titled panel: the letter leads its title, so the two never collide
                ax.set_title("")
                ax.set_title(f"$\\bf{{{letter}}}$  {title}", loc="left", fontsize=size)
            else:
                ax.annotate(letter, xy=(0, 1), xycoords="axes fraction", xytext=(-3, 3), textcoords="offset points",
                            ha="right", va="bottom", fontweight="bold", fontsize=9)

    @staticmethod
    def _readable_text(fig, ratio=4.5):
        """Lettering at least 4.5:1 against white (journal accessibility rule): a lighter text colour is darkened."""
        import matplotlib.colors as mcolors
        def contrast(rgb):
            lin = [c / 12.92 if c <= .03928 else ((c + .055) / 1.055) ** 2.4 for c in rgb]
            return 1.05 / (.2126 * lin[0] + .7152 * lin[1] + .0722 * lin[2] + .05)
        for text in fig.findobj(matplotlib.text.Text):
            rgb = np.array(mcolors.to_rgb(text.get_color()))
            while contrast(rgb) < ratio:
                rgb = rgb * .92
            text.set_color(tuple(rgb))

    def _fit_to_column(self, fig):
        """Resize so the saved figure is 84 or 174 mm wide (at most 234 mm high); text keeps its point size.

        Up to about 105 mm the figure goes to one column, wider to two.
        """
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        if not hasattr(fig.canvas, "get_renderer"):
            FigureCanvasAgg(fig)
        single, double = self.WIDTHS["single"], self.WIDTHS["double"]
        with self.style_context():
            for _ in range(8):   # the tight box is not linear in the figure size; a few passes settle it
                fig.draw_without_rendering()   # re-run the layout engine at this size before measuring
                box = fig.get_tightbbox(fig.canvas.get_renderer())
                column = single if box.width <= 1.25 * single else double
                scale = min(column / box.width, self.MAX_HEIGHT / box.height)
                if abs(scale - 1) < .005:
                    break
                width, height = fig.get_size_inches()
                fig.set_size_inches(width * scale, height * scale)

    @staticmethod
    def _minor_ticks(fig):
        """A category axis (fixed tick positions) carries no minor ticks."""
        from matplotlib.category import StrCategoryLocator
        from matplotlib.ticker import FixedLocator, NullLocator
        for ax in fig.axes:
            if not ax.axison or ax.get_label() == "<colorbar>":
                continue
            for axis in (ax.xaxis, ax.yaxis):
                if isinstance(axis.get_major_locator(), (FixedLocator, StrCategoryLocator)):
                    axis.set_minor_locator(NullLocator())
    # Every number in this profile's tables follows these settings; change one and every table follows.
    # P: two decimals from 0.01 up, three below, "< 0.001" at the floor, no top bound
    # (1.00), and a third decimal when two would round onto a threshold, so 0.047 and 0.054 do not both
    # print as 0.05.
    NUMBER_STYLE = {
        "p_leading_zero": True,         # 0.054, not .054
        "p_bound_space": True,          # "< 0.001", not "<0.001"
        "p_floor": 0.001,               # below it: < 0.001
        "p_ceiling": None,              # no top bound: 0.995 prints 1.00
        "p_two_decimals_from": 0.01,    # P >= 0.01: 0.31; below: 0.004
        "p_keep_third_near": (0.05,),   # 0.047 / 0.054 stay readable
        "estimate_decimals": 2,         # OR, AUC, Brier, LR, CI ends, skewness
        "measurement_decimals": 2,      # at most; trailing zeros dropped: 2018, 15.1, 0.72 (medians, cut-points)
        "small_value_sig_figs": 2,      # a non-P value below 0.01 keeps 2 significant figures: 0.0042
        "percent_decimals": 1,          # 36.0%
        "trim_trailing_zeros": False,   # 0.80, not 0.8
    }
    BLANK = ""
    EN_DASH = "–"

    @staticmethod
    def _decimal_text(value: float, decimals: int, *, trim: bool | None = None) -> str:
        text = f"{float(value):.{decimals}f}"
        if float(text) == 0:
            text = text.lstrip("-")  # a rounded-away negative has no sign: 0.00, not -0.00
        trim = ProfileStyle.NUMBER_STYLE["trim_trailing_zeros"] if trim is None else trim
        return _trim(text) if trim else text
    @staticmethod
    def fmt_count(value) -> str:
        """A count, always whole: ``16``."""
        return "" if _missing(value) else str(int(round(float(value))))
    @staticmethod
    def fmt_p(p) -> str:
        """``0.31``, ``0.004``, ``0.047``, ``< 0.001``; the same text the EDA and inference tables print."""
        return "" if _missing(p) else ProfileStyle._format_display_value(float(p), p_value=True)
    @staticmethod
    def fmt_est(value, decimals: int | None = None) -> str:
        if _missing(value):
            return ""
        return ProfileStyle._decimal_text(value, ProfileStyle.NUMBER_STYLE["estimate_decimals"]
                                          if decimals is None else decimals)
    @staticmethod
    def fmt_ci(lo, hi, decimals: int | None = None) -> str:
        if _missing(lo) or _missing(hi):
            return ""
        return f"{ProfileStyle.fmt_est(lo, decimals)}{ProfileStyle.EN_DASH}{ProfileStyle.fmt_est(hi, decimals)}"
    @staticmethod
    def fmt_est_ci(value, lo, hi, decimals: int | None = None) -> str:
        """``1.84 (1.32–2.57)``; the estimate alone when its interval is missing."""
        if _missing(value):
            return ""
        interval = ProfileStyle.fmt_ci(lo, hi, decimals)
        estimate = ProfileStyle.fmt_est(value, decimals)
        return f"{estimate} ({interval})" if interval else estimate
    @staticmethod
    def fmt_pct(fraction, decimals: int | None = None) -> str:
        """A proportion as a percentage: ``0.189`` → ``18.9%``."""
        if _missing(fraction):
            return ""
        d = ProfileStyle.NUMBER_STYLE["percent_decimals"] if decimals is None else decimals
        return f"{ProfileStyle._decimal_text(100 * float(fraction), d)}%"
    @staticmethod
    def fmt_value(value, decimals: int | None = None) -> str:
        """A measurement in its own units: ``2018``, ``15.1``, ``0.72``, ``0.0042``."""
        if _missing(value):
            return ""
        if decimals is None:
            return ProfileStyle._measurement_text(float(value))
        return f"{round(float(value), decimals):g}"
    @staticmethod
    def _measurement_text(value: float) -> str:
        style = ProfileStyle.NUMBER_STYLE
        if value != 0 and abs(value) < 0.01:
            return _trim(format(Decimal(f"{value:.{style['small_value_sig_figs']}g}"), "f"))
        return ProfileStyle._decimal_text(value, style["measurement_decimals"], trim=True)
    @staticmethod
    def fmt_span(lo, hi, decimals: int | None = None) -> str:
        if _missing(lo) or _missing(hi):
            return ""
        return f"{ProfileStyle.fmt_value(lo, decimals)}{ProfileStyle.EN_DASH}{ProfileStyle.fmt_value(hi, decimals)}"
    @staticmethod
    def fmt_signed(value, decimals: int | None = None) -> str:
        """A value that can be negative, with a plain minus: ``-3.2``."""
        if _missing(value):
            return ""
        text = ProfileStyle._decimal_text(value, ProfileStyle.NUMBER_STYLE["estimate_decimals"]
                                          if decimals is None else decimals)
        return text.lstrip("-") if float(text) == 0 else text  # a rounded-away negative has no sign

    def style_context(self):
        """Apply this profile's look locally, restoring settings on exit."""
        import scienceplots  # noqa: F401  registers the "science" styles
        rc = {}
        for name in ("science", "nature"):
            rc.update(mpl.style.library[name])
        rc.update({k: self.BASE[k] for k in self._BASE_KEPT})
        rc.update(self.SCIENCE)
        rc.update(self.GENERAL)
        return mpl.rc_context(rc)
    def series_style(self, index):
        return {"color": self.COLORS[index % len(self.COLORS)],
                "linestyle": self.DASHES[index % len(self.DASHES)]}
    def _forest_banded(self, ax, labels, est, lo, hi, significant, *, accent, xlabel,
                       value_header, p_text=None, p_header="p", p_x=1.50, ref=1.0):
        """General-profile forest: significant rows first on an oat band, the rest hollow.

        Within each group rows run by the estimate, descending. Returns the row order (top first).
        """
        est, lo, hi = (np.asarray(v, dtype=float) for v in (est, lo, hi))
        significant = np.asarray(significant, dtype=bool)
        order = np.lexsort((-est, ~significant))
        rows = [dict(label=labels[i], est=est[i], lo=lo[i], hi=hi[i], band=significant[i], filled=significant[i],
                     texts=[self._forest_ci(est[i], lo[i], hi[i])] + ([p_text[i]] if p_text is not None else []))
                for i in order]
        columns = [(1.02, value_header)] + ([(p_x, p_header)] if p_text is not None else [])
        self._forest_rows(ax, rows, columns, accent=accent, xlabel=xlabel, ref=ref)
        return order
    @staticmethod
    def _log_ticks(ax, low, high):
        """Plain-number ticks on a log axis between low and high; no minor tick labels."""
        from matplotlib.ticker import FixedFormatter, FixedLocator, NullLocator
        ticks = [t for t in (.01, .025, .05, .1, .25, .5, 1, 2, 4, 8, 16, 32, 64) if low <= t <= high]
        if len(ticks) > 4:   # a narrow journal panel: every other tick, keeping 1
            ticks = [t for t in ticks if (ticks.index(t) - ticks.index(1)) % 2 == 0] if 1 in ticks else ticks[::2]
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.xaxis.set_major_formatter(FixedFormatter([f"{t:g}" for t in ticks]))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xlim(low, high)
    @staticmethod
    def _forest_ci(est, lo, hi) -> str:
        return f"{est:.2f} ({lo:.2f}–{hi:.2f})"
    def _forest_rows(self, ax, rows, columns, *, accent, xlabel, ref=1.0):
        """Draw forest rows, already in order top first, in the banded look; every forest uses it.

        ``band`` puts a row on the oat band (banded rows come first); ``filled`` gives it the solid
        line and dot and black ink, else hollow and grey. A row whose estimate is missing is a
        name line only; ``sub`` rows are set in italics under it. ``texts`` fill ``columns``,
        each an (x, header) pair beside the axes.
        """
        latte, lake, sage, oat, mist, mauve, birch, espresso = self.ROLES
        del latte, lake, sage, mauve, birch
        k, n_band = len(rows), sum(bool(r["band"]) for r in rows)
        y = np.arange(k)[::-1]
        size = mpl.rcParams["ytick.labelsize"]
        # Columns sit in points right of the plot, each as wide as its widest entry, so a figure shrunk onto
        # the journal's column width keeps them apart.
        from matplotlib.font_manager import FontProperties
        from matplotlib.textpath import TextPath
        width = lambda s, bold=False: TextPath((0, 0), s, size=size, prop=FontProperties(
            family=mpl.rcParams["font.family"], weight="bold" if bold else "normal")).get_extents().width
        starts, x = [], 4.0
        for j, (_, head) in enumerate(columns):
            starts.append(x)
            x += max([width(head, True)] + [width(r["texts"][j]) for r in rows
                                            if j < len(r["texts"]) and r["texts"][j]]) + 8
        at = lambda j: dict(xy=(1, 0), xycoords=ax.get_yaxis_transform(), xytext=(starts[j], 0),
                            textcoords="offset points")
        for yy, r in zip(y, rows):
            if r["band"]:
                ax.axhspan(yy - .5, yy + .5, color=oat, alpha=.28, lw=0, zorder=0)
            if np.isfinite(r["est"]):
                if r["filled"]:
                    ax.plot([r["lo"], r["hi"]], [yy, yy], color=accent, lw=2.2, solid_capstyle="round", zorder=2)
                    ax.plot([r["est"]], [yy], "o", ms=4.5, color=espresso, zorder=3)
                else:
                    ax.plot([r["lo"], r["hi"]], [yy, yy], color=NS, lw=1.2, solid_capstyle="round", zorder=2)
                    ax.plot([r["est"]], [yy], "o", ms=4.5, mfc="white", mec=NS, mew=.8, zorder=3)
            for j, text in enumerate(r["texts"][:len(columns)]):
                if text:
                    ax.annotate(text, **{**at(j), "xy": (1, yy)}, va="center", ha="left",
                                fontsize=size, color="black" if r["filled"] else NS_TEXT, annotation_clip=False)
        for j, (_, head) in enumerate(columns):
            ax.annotate(head, **{**at(j), "xy": (1, k - .15)}, va="center", ha="left",
                        fontweight="bold", fontsize=size, annotation_clip=False)
        if 0 < n_band < k:
            ax.axhline(k - n_band - .5, color=espresso, lw=.6, alpha=.6)
        ax.axvline(ref, color=espresso, lw=.8, ls="--", zorder=1)
        ax.set_xscale("log")
        lo, hi = (np.array([r[key] for r in rows], dtype=float) for key in ("lo", "hi"))
        low, high = np.nanmin(np.r_[lo, ref]) / 1.3, np.nanmax(np.r_[hi, ref]) * 1.3
        self._log_ticks(ax, low, high)
        ax.set_yticks(y, [r["label"] for r in rows])
        for tick, r in zip(ax.get_yticklabels(), rows):
            tick.set_color("black" if r["filled"] else NS_TEXT)
            if r.get("sub"):
                tick.set_fontstyle("italic")
                tick.set_fontsize(size - .5)
        ax.set_ylim(-.7, k - .3)
        ax.tick_params(axis="y", length=0)
        ax.set_xlabel(xlabel)
    @staticmethod
    def _panel_label(ax, letter, dx=-0.10, dy=1.04):
        pass
        ax.text(dx, dy, letter, transform=ax.transAxes, fontweight="bold",
                fontsize=mpl.rcParams["axes.titlesize"] + 1, va="bottom", ha="left")
    @staticmethod
    def _classify_column(name: str) -> str:
        """Return the rule key for a column name. Falls back to 'default'."""
        n = name.lower()

        # 1. p-value (exact / suffix)
        if n in ("p", "p_holm", "p_value", "pvalue") or n.endswith(("_p", "_pvalue", "_p_holm")):
            return "pvalue"

        # 2. count (whole-word / boundary based, not substring — avoids 'continuous'->count)
        count_exact = {"n", "df", "n_rows", "n_cols", "n_cols_analysed", "n_unique",
                       "n_used", "n_models", "n_nonmissing", "n_missing", "count"}
        if n in count_exact or "n" in n.split("_") or n.endswith("_count"):
            return "count"

        # 3. entropy / balance / imbalance (BEFORE central so 'max_class_imbalance' wins)
        for tok in ("entropy", "imbalance", "balance"):
            if tok in n:
                return "entropy"

        # 4. percent
        for tok in ("pct", "percent"):
            if tok in n:
                return "percent"

        # 5. effect / stat / OR / CI
        effect_tokens = ("or_ci_lo", "or_ci_hi", "ci_lo", "ci_hi",
                         "coef", "vif", "r2", "auc", "effect", "stat")
        if n in ("or", "hr", "rr", "se"):
            return "effect"
        for tok in effect_tokens:
            if tok in n:
                return "effect"

        # 6. central tendency / spread, in the measurement's own units. A mode is a measurement when it
        # is a number; a text or True/False mode never reaches a number rule. cv, skewness and kurtosis
        # have no units and print as estimates.
        for tok in ("cv", "skew", "kurt"):
            if tok in n:
                return "effect"
        central_tokens = ("trimmed_mean", "mean", "median", "std", "sd",
                          "iqr", "q1", "q3", "min", "max", "p_5th", "p_95th")
        for tok in central_tokens:
            if tok in n:
                return "central"
        if "mode" in n.split("_"):  # a whole word, so 'model_id' is not a mode
            return "central"

        return "default"
    @staticmethod
    def _format_display_value(value, *, p_value=False, column=None):
        """Format display text without rounding the underlying analysis values."""
        if value is None or value is pd.NA or value is pd.NaT:
            return ""
        if isinstance(value, (bool, np.bool_)):
            return value
        if p_value and isinstance(value, str):
            try:
                value = float(value)
            except ValueError:
                return value
        if not isinstance(value, (int, float, np.integer, np.floating)):
            return value
        if pd.isna(value):
            return ""
        if not np.isfinite(value):
            return "−∞" if value < 0 else "∞"
        if p_value:
            if not 0 <= value <= 1:
                raise ValueError("P-values must be between 0 and 1")
            return ProfileStyle._p_text(value)
        style = ProfileStyle.NUMBER_STYLE
        rule = None if column is None else ProfileStyle._classify_column(str(column))
        if rule == "count":
            return ProfileStyle.fmt_count(value)
        if rule == "percent":
            return ProfileStyle._decimal_text(value, style["percent_decimals"])
        if rule == "central":
            return ProfileStyle._measurement_text(float(value))
        if isinstance(value, (int, np.integer)):
            return str(value)
        if value != 0 and abs(value) < 0.01:
            return _trim(format(Decimal(f"{value:.{style['small_value_sig_figs']}g}"), "f"))
        return ProfileStyle._decimal_text(value, style["estimate_decimals"])
    @staticmethod
    def _p_text(p: float) -> str:
        """P in the journal rule set by ``NUMBER_STYLE``."""
        style = ProfileStyle.NUMBER_STYLE
        lead = (lambda t: t) if style["p_leading_zero"] else (lambda t: t.lstrip("0") or "0")
        gap = " " if style["p_bound_space"] else ""
        if p < style["p_floor"]:
            return f"<{gap}" + lead(f"{style['p_floor']:g}")
        if style["p_ceiling"] is not None and p > style["p_ceiling"]:
            return f">{gap}" + lead(f"{style['p_ceiling']:g}")
        near = any(round(p, 2) == alpha and p != alpha for alpha in style["p_keep_third_near"])
        decimals = 3 if p < style["p_two_decimals_from"] or near else 2
        # 0.05001 would still print as 0.050: add digits until the side of the threshold shows.
        while near and decimals < 18 and float(f"{p:.{decimals}f}") in style["p_keep_third_near"]:
            decimals += 1
        return lead(f"{p:.{decimals}f}")


#🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧


# The general profile's labels, statistical drawing helpers and figure metadata.
# Nature typography without requiring a LaTeX install.

# Palette names over the coffee and Finnish lake swatches.
_Plots = ProfileStyle

CATEGORICAL_COLORS: tuple[str, ...] = _Plots.COLORS
OKABE = {
    "black": "#000000", "orange": CATEGORICAL_COLORS[0], "skyblue": CATEGORICAL_COLORS[5],
    "green": CATEGORICAL_COLORS[3], "yellow": CATEGORICAL_COLORS[7], "blue": CATEGORICAL_COLORS[1],
    "vermilion": CATEGORICAL_COLORS[0], "purple": CATEGORICAL_COLORS[6], "grey": "#DAD4C6",
    "lightgrey": "#D9D9D9",
}
G1 = OKABE["blue"]
HG = OKABE["vermilion"]
NS = OKABE["grey"]
NS_TEXT = "#8C8273"  # darker warm grey: NS is too faint for text

# Tokens that should keep a fixed casing/spelling when prettifying.
_ACRONYMS = {
    "who": "WHO", "mri": "MRI", "ct": "CT", "dwi": "DWI", "adc": "ADC",
    "flair": "FLAIR", "iv": "IV", "t1": "T1", "t2": "T2",
    "ppv": "PPV", "npv": "NPV", "auc": "AUC", "roc": "ROC", "vif": "VIF",
    "epv": "EPV", "fdr": "FDR", "ci": "CI", "or": "OR", "sd": "SD",
    "iqr": "IQR", "cv": "CV", "id": "ID", "fpr": "FPR", "tpr": "TPR",
}

# Comparison suffixes/tokens used by threshold derivations and their levels.
_COMPARATORS = {"ge": "≥", "gt": ">", "le": "≤", "lt": "<", "eq": "="}

# Names every study shares. A study's own column and level names live in its
# library_of_stones/settings.py (COLUMN_LABELS, BOOL_LEVEL_LABELS, LEVEL_LABELS) and win over these.
COLUMN_LABELS = {
    "id": "ID",
    "patient_code": "Patient code",
    "entry_year": "Entry year",
    "age": "Age",
    "age_bins": "Age group",
    "sex": "Sex",
}

# Display names for the two states of a boolean column: {column: (False, True)}.
BOOL_LEVEL_LABELS: dict[str, tuple[str, str]] = {}

# Display names for individual levels of a categorical column: {column: {level: label}}.
LEVEL_LABELS: dict[str, dict] = {}


def _study_labels(name: str, base: dict) -> dict:
    """The machinery's shared names, overridden by the active study's settings.py."""
    from library_of_stones import settings as study_settings
    return {**base, **getattr(study_settings, name, {})}


# Figure-type suffixes in file stems → descriptive phrases.
_FIG_SUFFIX = {
    "hist": "distribution",
    "distribution": "distribution",
    "box": "box plot",
    "bar": "distribution",
    "timeline": "records over time",
    "forest": "forest plot",
    "vif": "collinearity (VIF)",
    "multivariable": "multivariable model",
    "roc": "ROC curve",
    "calibration": "calibration",
    "decision_curve": "decision curve",
    "model_comparison": "model comparison",
}

# Whole-stem overrides for standalone figures.
_STEM_OVERRIDES = {
    "missing_per_column": "Missing values per column",
    "co_missingness_heatmap": "Co-missingness overlap (Jaccard)",
    "chain_diagnostics": "MICE chain diagnostics",
}


def prettify_label(name: str) -> str:
    """Turn a single machine name (``entry_year``) into a clean label.

    Uses the study's and the shared ``COLUMN_LABELS`` first, then falls back to
    sentence-case with acronym fixes (``adc_value`` → ``ADC value``).
    """
    if name is None:
        return ""
    raw = str(name).strip()
    if not raw:
        return ""
    labels = _study_labels("COLUMN_LABELS", COLUMN_LABELS)
    if raw in labels:
        return labels[raw]

    # Threshold-flag derivations ("volume_ge3.64") read as the comparison
    # they encode rather than as a machine suffix.
    threshold = re.fullmatch(
        r"(?P<base>.+?)_(?P<op>ge|gt|le|lt|eq)_?(?P<num>\d+(?:\.\d+)?)", raw,
    )
    if threshold:
        # Three significant figures, the same as the cut-point phase prints on
        # its own axes and in its own prose. Formatting the number here rather
        # than echoing the column name is what stops the same cut-point from
        # reading differently in two sections of the same manuscript.
        return (
            f"{prettify_label(threshold.group('base'))} "
            f"{_COMPARATORS[threshold.group('op')]} "
            f"{float(threshold.group('num')):.3g}"
        )

    # Binned derivations ("age_bins_10") are groups of their base variable; the
    # bin edges are already spelled out on the category axis.
    binned = re.fullmatch(r"(?P<base>.+?)_bins?(?:_\d+)?", raw)
    if binned:
        return f"{prettify_label(binned.group('base'))} group"

    tokens = raw.replace("-", "_").split("_")
    out: list[str] = []
    for i, tok in enumerate(tokens):
        low = tok.lower()
        if low in _ACRONYMS:
            out.append(_ACRONYMS[low])
        elif low == "pct":
            out.append("(%)")
        elif tok.isdigit():
            out.append(tok)
        elif tok.isupper() or (len(tok) <= 2 and tok.isalpha()):
            out.append(tok.upper())  # keep category codes like M / L / R
        elif i == 0:
            out.append(tok[:1].upper() + tok[1:].lower())
        else:
            out.append(tok.lower())
    return " ".join(t for t in out if t)


def prettify_level(value, column: str | None = None) -> str:
    """Human-readable label for one *level* of a categorical column.

    Resolution order: explicit ``LEVEL_LABELS[column][value]`` →
    ``BOOL_LEVEL_LABELS[column]`` for booleans → generic ``Yes``/``No`` →
    sentence-cased tokens with acronym fixes (``non_base_level`` → ``Non base
    level``). Values that already carry their own formatting (``≥ 3.6``,
    ``60–69``) pass through untouched.
    """
    if value is None:
        return ""
    if isinstance(value, float) and np.isnan(value):
        return ""

    col = str(column) if column else ""
    overrides = _study_labels("LEVEL_LABELS", LEVEL_LABELS).get(col) if col else None
    if overrides:
        try:
            if value in overrides:
                return str(overrides[value])
        except TypeError:  # unhashable level
            pass

    bool_pair = _study_labels("BOOL_LEVEL_LABELS", BOOL_LEVEL_LABELS).get(col) if col else None
    is_bool = isinstance(value, (bool, np.bool_))
    if bool_pair is not None and (is_bool or value in (0, 1)):
        return bool_pair[1] if bool(value) else bool_pair[0]
    if is_bool:
        return "Yes" if bool(value) else "No"

    text = str(value).strip()
    if not text:
        return ""
    # Only reshape machine-style tokens; leave hand-written labels alone.
    # Hyphens are never treated as separators — bin labels ("60-69") and
    # threshold labels must survive verbatim.
    if not re.fullmatch(r"[A-Za-z0-9.\-]+([_\s][A-Za-z0-9.\-]+)*", text):
        return text
    if text.isupper() and len(text) <= 4:
        return text  # category codes (L / R / NOS)

    tokens = re.split(r"[_\s]+", text)
    out: list[str] = []
    for i, tok in enumerate(tokens):
        low = tok.lower()
        if low in _ACRONYMS:
            out.append(_ACRONYMS[low])
        elif low in _COMPARATORS:
            out.append(_COMPARATORS[low])
        elif tok.isdigit() or not tok.isalpha():
            out.append(tok)
        elif i == 0:
            out.append(tok[:1].upper() + tok[1:].lower())
        else:
            out.append(tok.lower())
    return " ".join(_join_numeric_ranges(out))


def _join_numeric_ranges(tokens: list[str]) -> list[str]:
    """``["Intermediate", "5", "9"]`` → ``["Intermediate", "5–9"]``.

    Level names generated from bin edges arrive as separate numeric tokens;
    joining them keeps the range readable as a range.
    """
    merged: list[str] = []
    for tok in tokens:
        if (
            merged
            and _is_number(tok)
            and _is_number(merged[-1].split("–")[-1])
            and "–" not in merged[-1]
        ):
            merged[-1] = f"{merged[-1]}–{tok}"
        else:
            merged.append(tok)
    return [t for t in merged if t]


def _is_number(text: str) -> bool:
    try:
        float(text)
    except (TypeError, ValueError):
        return False
    return True



def _wrap_label(label: str, width: int) -> str:
    """Soft-wrap a tick label on spaces so long level names stay legible."""
    if len(label) <= width or " " not in label:
        return label
    words, lines, current = label.split(" "), [], ""
    for word in words:
        candidate = f"{current} {word}".strip()
        if len(candidate) > width and current:
            lines.append(current)
            current = word
        else:
            current = candidate
    if current:
        lines.append(current)
    return "\n".join(lines)


def categorical_palette(n: int) -> list[str]:
    """Cycle Okabe–Ito colours to length ``n``."""
    n = max(int(n), 1)
    base = list(CATEGORICAL_COLORS)
    if n <= len(base):
        return base[:n]
    return [base[i % len(base)] for i in range(n)]


# ---------------------------------------------------------------------------
# Publication figure geometry
# ---------------------------------------------------------------------------

# Journal column widths in inches; every figure size is derived from these
# rather than from per-plot magic numbers.
FIG_WIDTH_SINGLE = 84 / 25.4
FIG_WIDTH_MEDIUM = 129 / 25.4
FIG_WIDTH_DOUBLE = 174 / 25.4
_GOLDEN = 0.618





# ---------------------------------------------------------------------------
# Statistical drawing primitives
# ---------------------------------------------------------------------------

def deterministic_rng(*keys) -> np.random.Generator:
    """Seeded generator so jittered figures are byte-reproducible across runs.

    ``hash()`` is salted per interpreter process, which silently makes jittered
    point clouds differ between runs of the same pipeline.
    """
    material = "|".join(str(k) for k in keys).encode("utf-8")
    seed = int.from_bytes(hashlib.blake2b(material, digest_size=8).digest(), "big")
    return np.random.default_rng(seed)


def errorbar_lengths(values, lo, hi) -> np.ndarray:
    """Non-negative ``yerr``/``xerr`` pairs from point estimates and CI bounds."""
    v = np.asarray(values, dtype=float)
    lo_a = np.asarray(lo, dtype=float)
    hi_a = np.asarray(hi, dtype=float)
    return np.vstack([
        np.nan_to_num(np.maximum(0.0, v - lo_a)),
        np.nan_to_num(np.maximum(0.0, hi_a - v)),
    ])


def freedman_diaconis_bins(
    values, *, minimum: int = 6, maximum: int = 40,
) -> int:
    """Bin count from the Freedman–Diaconis rule, capped for print legibility.

    Never exceeds the number of distinct values, so discrete/count variables do
    not get empty bins between their support points.
    """
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    n = v.size
    n_unique = int(np.unique(v).size)
    if n < 2 or n_unique < 2:
        return max(int(minimum), 1)

    spread = float(v.max() - v.min())
    q1, q3 = np.percentile(v, [25, 75])
    iqr = float(q3 - q1)
    if iqr > 0 and spread > 0:
        width = 2.0 * iqr / np.cbrt(n)
        bins = int(np.ceil(spread / width)) if width > 0 else int(np.ceil(np.sqrt(n)))
    else:
        bins = int(np.ceil(np.sqrt(n)))

    bins = min(bins, n_unique, int(maximum))
    return int(max(bins, min(int(minimum), n_unique)))


def histogram_bin_edges(values, *, max_discrete_levels: int = 25) -> np.ndarray:
    """Bin edges for a histogram, integer-aware.

    Counts and other integer variables get unit-wide bins centred on their
    values. Freedman–Diaconis edges land between integers, which shifts every
    bar half a unit off the value it represents and merges adjacent counts.
    """
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return np.asarray([0.0, 1.0])
    lo, hi = float(v.min()), float(v.max())
    if hi <= lo:
        return np.asarray([lo - 0.5, lo + 0.5])

    n_unique = int(np.unique(v).size)
    integral = bool(np.all(np.isclose(v, np.round(v))))
    if integral and n_unique <= int(max_discrete_levels):
        return np.arange(np.floor(lo) - 0.5, np.ceil(hi) + 1.5, 1.0)
    return np.linspace(lo, hi, freedman_diaconis_bins(v) + 1)



def lowess_curve(x, y, *, frac: float = 0.6, min_points: int = 8):
    """Non-parametric LOESS trend, or ``None`` when the fit is not meaningful.

    Used instead of an OLS line wherever the accompanying test is rank-based:
    drawing a straight-line fit next to a Spearman statistic implies a linear
    model that was never assumed or checked.
    """
    from statsmodels.nonparametric.smoothers_lowess import lowess

    xs = np.asarray(x, dtype=float)
    ys = np.asarray(y, dtype=float)
    ok = np.isfinite(xs) & np.isfinite(ys)
    xs, ys = xs[ok], ys[ok]
    if xs.size < int(min_points) or float(np.std(xs)) <= 0:
        return None
    smoothed = lowess(ys, xs, frac=float(np.clip(frac, 0.15, 1.0)), return_sorted=True)
    return smoothed[:, 0], smoothed[:, 1]



def boxplot_orientation(vertical: bool) -> dict:
    """``Axes.boxplot`` orientation kwarg, tolerant of the ``vert`` deprecation."""
    import inspect

    params = inspect.signature(plt.Axes.boxplot).parameters
    if "orientation" in params:
        return {"orientation": "vertical" if vertical else "horizontal"}
    return {"vert": bool(vertical)}





_LEGEND_ATTR = "_ylivertainen_legend"


_LEGEND_FIELDS = ("title", "plain", "note")


def set_figure_legend(fig: plt.Figure, *, title: str = "", plain: str = "",
                      note: str = "") -> None:
    """Attach a figure's title and its two explanations to it as *text*.

    Nothing is drawn; the notebook shows the text beside the figure.

    The two explanations answer different questions and are not shortened
    versions of each other:

    - ``plain`` — how to read the picture, in one or two sentences of ordinary
      words. What the marks are, which direction is better. No title, no
      statistics vocabulary, nothing a reader has to already know.
    - ``note`` — the ``Note:—`` block as the journal sets it: definitions,
      abbreviations, cohort, and the caveats a reviewer needs.

    Words belong in the page, not in the pixels: kept out of the image they stay
    selectable, searchable and re-wrappable at any width, and a saved figure
    carries no legend burnt into it. Panel letters (A, B, C) are the exception and stay
    drawn, because they are positional: they label a place in the image and mean
    nothing detached from it.
    """
    values = {"title": title, "plain": plain, "note": note}
    setattr(fig, _LEGEND_ATTR,
            {k: (values[k] or "").strip() for k in _LEGEND_FIELDS})


# ---------------------------------------------------------------------------
# Figure builders
# ---------------------------------------------------------------------------



def forest_row_order(est, lo=None, hi=None, *, ref=1.0) -> np.ndarray:
    """Row order for a forest: all rows together, estimate descending."""
    del lo, hi, ref
    return np.argsort(-np.asarray(est, dtype=float))


# The general profile's words, reachable from the profile object (``plots.prettify_label``).
ProfileStyle.prettify_label = staticmethod(prettify_label)
ProfileStyle.prettify_level = staticmethod(prettify_level)
