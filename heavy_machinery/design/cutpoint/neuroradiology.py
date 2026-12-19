"""General profile, cut-point: one graph per step of the cut-point search, drawn from the stage's results.

Palette, fonts and the table number style come from the neuroradiology profile, ``design/neuroradiology.py``: a copy of general
sized for Springer Neuroradiology (84 or 174 mm wide, lettering 8–10 pt, panels a, b, c).
"""
from __future__ import annotations
import math
import textwrap
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.transforms import offset_copy
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
from heavy_machinery.design.style import templated
from heavy_machinery.design.neuroradiology import ProfileStyle


ZONE_NAMES = {"rule_out": "Rule-out", "grey": "Gray", "rule_in": "Rule-in"}   # zones, not the cut-offs (Fig 7)


class CutpointDesign(ProfileStyle):
    CUTPOINT_STEPS = ("zeros", "cutoffs", "stability", "usable", "worth", "zones", "flow")
    # The words a rule goes by in the graphs, keyed by the stage's rule names.
    CUTPOINT_RULES = {"rule_out": "Rule-out", "rule_in": "Rule-in", "youden": "Youden", "any": "Any vs none"}
    # Zone shading, light enough to read a line over: rule-in latte, grey birch, rule-out sage.
    ZONE_ALPHA = {"rule_in": 0.28, "grey": 0.38, "rule_out": 0.32}

    def cutpoint_data_checks(self, analysis) -> str:
        """Step 1 and what the cut-point read from the data: linked or not, zero piles, direction."""
        ms, outcome = list(analysis.measurements.values()), self.prettify_label(analysis.target)
        linked = analysis.raw_tables["linked"].set_index("col")
        width = max(len(m.label) for m in ms)
        lines = [f"🔪 Cut-point data checks — {len(ms)} measurements, outcome: {outcome}",
                 "", "1️⃣ Linked to the outcome (EDA; ✅ Holm family, 🔬 exploratory: outside it or not linked):"]
        for m in ms:
            r = linked.loc[m.col]
            mark = "🔬" if r["exploratory"] else "✅"
            lines.append(f"  {mark} {r['measurement']:<{width + 14}}  {r['reason']}")
        floor = analysis.ZERO_PILE_FLOOR_PCT
        lines += ["", f"0️⃣ Zero-inflation (≥{floor:g}% of patients at exactly 0):"]
        for m in sorted(ms, key=lambda m: -m.zero_pct):
            pct = f"{self._format_display_value(round(m.zero_pct, 1))}%"
            lines.append(f"  {'🟠' if m.zero_pct >= floor else '➖'} {m.label:<{width}}  {pct:>6}")
        lines += ["", f"🧭 Direction of {outcome} (observed):"]
        for m in ms:
            arrow = "⬇️" if m.direction == "lower" else "⬆️"
            lines.append(f"  {arrow} {m.label:<{width}}  {m.direction:<6}   (AUC {self._format_display_value(m.auc)})")
        return "\n".join(lines)

    @templated
    def plot_cutpoint(self, analysis, step: str):
        """One step's graph, from the results ``run()`` keeps: (figure, title, legend)."""
        if step not in self.CUTPOINT_STEPS:
            raise ValueError(f"step must be one of {', '.join(self.CUTPOINT_STEPS)}, not {step!r}")
        if step not in analysis.raw_tables:
            raise RuntimeError("Nothing to draw yet: run cutpoint_search.run() first.")
        with self.style_context():
            fig, title, legend = getattr(self, f"_cutpoint_{step}")(analysis)
            plt.close(fig)
        return fig, title, legend

    #🟧🟧🟧 HELPERS

    def _zone_colour(self, zone: str) -> str:
        latte, lake, sage, oat, mist, mauve, birch, espresso = self.ROLES
        return {"rule_in": latte, "grey": birch, "rule_out": sage}[zone]

    @staticmethod
    def _zone_spans(lo: float, hi: float, direction: str, left: float, right: float) -> list[tuple[str, float, float]]:
        """The three zones along the axis, left to right, cut to what is drawn."""
        order = ("rule_in", "grey", "rule_out") if direction == "lower" else ("rule_out", "grey", "rule_in")
        edges = (left, max(left, min(lo, right)), max(left, min(hi, right)), right)
        return [(zone, a, b) for zone, a, b in zip(order, edges[:-1], edges[1:]) if b > a]

    @staticmethod
    def _percent_axis(axis) -> None:
        axis.set_major_formatter(FuncFormatter(lambda v, _: f"{100 * v:.0f}%"))

    @staticmethod
    def _log_axis(ax, lo: float, hi: float) -> None:
        """A log x axis with plain ticks: 1, 3, 10, 30, 100."""
        ax.set_xscale("log")
        ticks = [t for t in (0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100, 300, 1000, 3000) if lo <= t <= hi]
        if len(ticks) < 3:   # a narrow range (ADC 0.6–1.3) shows one or two: finer steps instead
            dense = [t for t in sorted(round(m * 10.0 ** k, 6) for k in range(-3, 4)
                                       for m in (1, 1.2, 1.5, 2, 3, 4, 5, 6, 7, 8)) if lo <= t <= hi]
            ticks = dense[::max(1, math.ceil(len(dense) / 5))]
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_locator(NullLocator())

    @staticmethod
    def _shown_range(values, log_x: bool) -> tuple[float, float]:
        """The middle 98% of the candidate cut-offs, positive only on a log axis."""
        values = np.asarray(values, dtype=float)
        values = values[np.isfinite(values) & (values > 0)] if log_x else values[np.isfinite(values)]
        return tuple(float(v) for v in np.quantile(values, (0.01, 0.99)))

    def _note_figure(self, text: str):
        """A figure that says why there is nothing to draw."""
        fig, ax = plt.subplots(figsize=(self.WIDTHS["double"], 0.8))
        ax.set_axis_off()
        ax.text(0.5, 0.5, text, ha="center", va="center", transform=ax.transAxes)
        return fig

    def _key(self, fig, handles, *, ncol: int, height: float = 0.1) -> None:
        """The key, below the panels and outside every data area."""
        fig.legend(handles=handles, loc="lower center", ncol=ncol, frameon=False, bbox_to_anchor=(0.5, 0.0),
                   handlelength=1.8, columnspacing=1.4)
        fig.tight_layout(rect=(0, height, 1, 1))

    def _grid(self, n: int, ncols: int, height: float, *, sharey: bool = True, width: float | None = None):
        nrows = math.ceil(n / ncols)
        fig, axes = plt.subplots(nrows, ncols, figsize=(width or self.WIDTHS["double"], height * nrows + 0.55),
                                 sharey=sharey, squeeze=False)
        for ax in axes.flat[n:]:
            ax.set_visible(False)   # hidden, so its default ticks cannot sit under a neighbour's labels
        return fig, axes.flat[:n]

    #🟧🟧🟧 2. MANY ZEROS?

    def _cutpoint_zeros(self, analysis):
        latte, lake, sage, oat, mist, mauve, birch, espresso = self.ROLES
        raw = analysis.raw_tables["zeros"]
        cols = [c for c in raw.loc[raw["zero_heavy"].astype(bool), "col"] if c in analysis.zero_groups] if not raw.empty else []
        outcome, floor = self.prettify_label(analysis.target), self.fmt_pct(analysis.zero_share, 0)
        title = f"{outcome} rate with none and across thirds of the amount, for each measurement piled at zero"
        legend = (f"One panel per measurement with at least {floor} of its patients at exactly 0. Bars, the share "
                  f"with {outcome.lower()} among patients at 0 (none) and in each third of the amount among patients "
                  "with any; whiskers, Wilson 95% CIs; dashed line, the rate across all patients with the "
                  "measurement. Under each panel, the rate among all patients with any. The amount goes on only "
                  "if its AUC among patients with any excludes 0.50; otherwise the measurement is used as any "
                  "versus none.")
        if not cols:
            return self._note_figure(f"No measurement has {floor} or more of its patients at exactly 0."), title, legend
        fig, axes = self._grid(len(cols), min(len(cols), 3), 2.3, sharey=False,
                               width=self.WIDTHS["medium"] if len(cols) == 1 else None)
        by_col = raw.set_index("col")
        for i, (ax, col) in enumerate(zip(axes, cols)):
            g, r = analysis.zero_groups[col], by_col.loc[col]
            x = np.arange(len(g))
            ax.bar(x, g["rate"], width=0.55, color=[sage if k == "none" else latte for k in g["kind"]], zorder=2)
            ax.errorbar(x, g["rate"], yerr=[g["rate"] - g["rate_lo"], g["rate_hi"] - g["rate"]], fmt="none",
                        ecolor=espresso, elinewidth=0.8, capsize=2.5, zorder=3)
            for xi, rate in zip(x, g["rate"]):
                ax.text(xi + 0.31, rate, self.fmt_pct(rate, 0), ha="left", va="center", fontsize=6.5,
                        bbox=dict(fc="white", ec="none", pad=0.6), zorder=4)
            ax.axhline((r["events_none"] + r["events_any"]) / r["n"], color=espresso, lw=0.9, ls=(0, (4, 2)), zorder=1)
            ax.set_xticks(x, [f"{'None' if k == 'none' else label}\nn = {self.fmt_count(n)}"
                              for k, label, n in zip(g["kind"], g["label"], g["n"])])
            ax.tick_params(axis="x", length=0)
            ax.set_xlim(-0.6, len(g) - 0.25)
            ax.set_ylim(0, float(np.nanmax(g["rate_hi"])) * 1.15)
            self._percent_axis(ax.yaxis)
            ax.set_title(r["measurement"])
            ax.set_xlabel(f"Any (n = {self.fmt_count(r['n_any'])}): {self.fmt_pct(r['rate_any'], 0)}")
            if i == 0:
                ax.set_ylabel(outcome)
        self._key(fig, [Patch(color=sage, label="None (at exactly 0)"), Patch(color=latte, label="Any, by thirds of the amount"),
                        Line2D([], [], color=espresso, lw=0.9, ls=(0, (4, 2)), label="All patients"),
                        Line2D([], [], color=espresso, lw=0.8, marker="|", ms=6, ls="none", label="95% CI")], ncol=4, height=0.12)
        return fig, title, legend

    #🟧🟧🟧 3. THREE CUT-OFFS

    def _cutpoint_cutoffs(self, analysis):
        latte, lake, sage, oat, mist, mauve, birch, espresso = self.ROLES
        cut = analysis.raw_tables["cutoffs"]
        cols = [c for c in dict.fromkeys(cut["col"]) if c in analysis.sweeps] if not cut.empty else []
        outcome = self.prettify_label(analysis.target).lower()
        se, sp = analysis.targets["rule_out"], analysis.targets["rule_in"]
        title = "Sensitivity and specificity across every cut-off, with the rule-in, gray and rule-out zones"
        legend = (f"One panel per measurement searched as an amount. Solid line, sensitivity (the share with "
                  f"{outcome} that a cut-off flags); dashed line, specificity (the share without it that it clears); "
                  f"dotted lines, the targets: rule-out sensitivity at least {self.fmt_pct(se, 0)}, rule-in "
                  f"specificity at least {self.fmt_pct(sp, 0)}. Shading marks the rule-in, gray "
                  "and rule-out zones; the gray zone is the wider of the span between the two rules and the "
                  "Youden cut-off's bootstrap 95% range (Cannesson et al. 2011). Triangle, the Youden cut-off. Under "
                  "each panel, the three rules; a log axis marks a measurement analysed on the log scale.")
        if not cols:
            return self._note_figure("No measurement was searched as an amount."), title, legend
        fig, axes = self._grid(len(cols), min(len(cols), 3), 2.4)
        for i, (ax, col) in enumerate(zip(axes, cols)):
            m, sweep, rows = analysis.measurements[col], analysis.sweeps[col], cut[cut["col"] == col].set_index("rule")
            lo, hi = self._shown_range(sweep["cutoff"], m.log_x)
            first = rows.iloc[0]
            for zone, a, b in self._zone_spans(first["grey_lo"], first["grey_hi"], m.direction, lo, hi):
                ax.axvspan(a, b, color=self._zone_colour(zone), alpha=self.ZONE_ALPHA[zone], lw=0, zorder=0)
            for target in sorted({se, sp}):
                ax.axhline(target, color="0.45", lw=0.6, ls=(0, (1, 1.5)), zorder=1)
            ax.plot(sweep["cutoff"], sweep["sensitivity"], color=espresso, lw=1.3, zorder=3)
            ax.plot(sweep["cutoff"], sweep["specificity"], color=lake, lw=1.3, ls=(0, (4, 1.6)), zorder=3)
            ax.plot([rows.loc["youden", "cutoff"]], [0], marker="^", ms=6, color=mauve, ls="none", clip_on=False, zorder=4)
            if m.log_x:
                self._log_axis(ax, lo, hi)
            ax.set_xlim(lo, hi)
            ax.set_ylim(0, 1)
            ax.yaxis.set_major_locator(FixedLocator(sorted({0.0, 0.5, se, sp, 1.0})))
            self._percent_axis(ax.yaxis)
            ax.set_title(rows.iloc[0]["measurement"])
            ax.set_xlabel(f"Rule-in {rows.loc['rule_in', 'positive_if']}\nRule-out {rows.loc['rule_out', 'negative_if']}\n"
                          f"Youden {rows.loc['youden', 'positive_if']}")
            if i == 0:
                ax.set_ylabel("Share")
        self._key(fig, [Line2D([], [], color=espresso, lw=1.3, label="Sensitivity"),
                        Line2D([], [], color=lake, lw=1.3, ls=(0, (4, 1.6)), label="Specificity"),
                        Patch(color=latte, alpha=0.6, label="Rule-in zone"), Patch(color=birch, alpha=0.75, label="Gray zone"),
                        Patch(color=sage, alpha=0.6, label="Rule-out zone"),
                        Line2D([], [], color=mauve, marker="^", ms=6, ls="none", label="Youden")], ncol=6, height=0.08)
        return fig, title, legend

    #🟧🟧🟧 4. STABLE? OPTIMISTIC?

    def _cutpoint_stability(self, analysis):
        latte, lake, sage, oat, mist, mauve, birch, espresso = self.ROLES
        st = analysis.raw_tables["stability"]
        st = st[st["rule"] != "any"] if not st.empty else st
        cols = list(dict.fromkeys(st["col"])) if not st.empty else []
        n_boot = max((int(b["n_valid"]) + int(b["n_skipped"]) for boots in analysis.bootstraps.values()
                      for b in boots.values()), default=0)
        n_sets = int(st["mice_n"].max()) if not st.empty else 0
        title = "How far each cut-off moves, and how much its sensitivity and specificity drop in new patients"
        legend = (f"A, each cut-off (dot) with its {n_boot}-resample bootstrap 95% range (thick line)"
                  + (f" and its range when found again in each of {n_sets} imputed datasets (thin line)" if n_sets else "")
                  + ". B, optimism: sensitivity and specificity found on this cohort minus those expected in new "
                  "patients, from Harrell's bootstrap (each cut-off found again in a resample, scored on the cohort), "
                  "in percentage points. Reported only: nothing is excluded at this step. Any versus none is a fixed "
                  "rule and is not shown.")
        if not cols:
            return self._note_figure("No cut-off was searched."), title, legend
        colour = {"rule_in": latte, "youden": mauve, "rule_out": sage}
        heights = [0.75] * len(cols) + [0.24 * len(st) + 0.5]
        fig = plt.figure(figsize=(self.WIDTHS["double"], sum(heights) + 0.6))
        grid = fig.add_gridspec(len(heights), 1, height_ratios=heights, hspace=0.62)
        for i, col in enumerate(cols):
            ax, rows = fig.add_subplot(grid[i]), st[st["col"] == col].set_index("rule")
            m = analysis.measurements[col]
            for y, rule in enumerate(("rule_out", "youden", "rule_in")):
                r = rows.loc[rule]
                ax.plot([r["boot_lo"], r["boot_hi"]], [y, y], color=colour[rule], lw=3, solid_capstyle="round", zorder=2)
                if r["mice_n"]:
                    ax.plot([r["mice_min"], r["mice_max"]], [y - 0.3, y - 0.3], color=espresso, lw=0.9, marker="|",
                            ms=4, zorder=2)
                ax.plot([r["cutoff"]], [y], "o", ms=5, color=colour[rule], mec="white", mew=0.8, zorder=3)
            values = rows[["boot_lo", "boot_hi", "mice_min", "mice_max", "cutoff"]].to_numpy(dtype=float)
            values = values[np.isfinite(values)]
            lo, hi = values.min(), values.max()
            if m.log_x and lo > 0:
                pad = (hi / lo) ** 0.08
                self._log_axis(ax, lo / pad, hi * pad)
                ax.set_xlim(lo / pad, hi * pad)
            else:
                pad = 0.08 * (hi - lo) or 0.1
                ax.set_xlim(lo - pad, hi + pad)
            ax.set_yticks([0, 1, 2], ["Rule-out", "Youden", "Rule-in"])
            ax.set_ylim(-0.6, 2.5)
            ax.tick_params(axis="y", length=0)
            ax.set_title(rows.iloc[0]["measurement"], loc="left")
        ax = fig.add_subplot(grid[-1])
        labels, y = [], np.arange(len(st))[::-1]
        for yy, r in zip(y, st.itertuples()):
            if yy % 2 == 0:
                ax.axhspan(yy - 0.5, yy + 0.5, color=birch, alpha=0.18, lw=0, zorder=0)
            se, sp = 100 * (r.se_found - r.se_expected), 100 * (r.sp_found - r.sp_expected)
            ax.barh(yy + 0.17, se, height=0.3, color=espresso, zorder=2)
            ax.barh(yy - 0.17, sp, height=0.3, color=lake, zorder=2)
            if np.isfinite(se) and np.isfinite(sp):
                one = lambda v: f"{v:.1f}".replace("-0.0", "0.0")
                ax.text(1.01, yy, f"Se {one(se)} · Sp {one(sp)}", transform=ax.get_yaxis_transform(), va="center",
                        ha="left", fontsize=6.5, clip_on=False)
            labels.append(f"{r.measurement}: {self.CUTPOINT_RULES[r.rule]}")
        ax.set_yticks(y, labels)
        ax.set_ylim(-0.6, len(st) - 0.4)
        ax.axvline(0, color="0.45", lw=0.6)
        ax.tick_params(axis="y", length=0)
        ax.set_xlabel("Drop from found to expected (percentage points)")
        fig.legend(handles=[Line2D([], [], color="0.4", lw=3, label="Bootstrap 95% range"),
                            Line2D([], [], color=espresso, lw=0.9, marker="|", ms=4, label="Range across imputed datasets"),
                            Patch(color=espresso, label="Sensitivity drop"), Patch(color=lake, label="Specificity drop")],
                   loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.0))  # below the axis label
        fig.subplots_adjust(left=0.3, right=0.86, top=0.97, bottom=0.12)
        return fig, title, legend

    #🟧🟧🟧 5. USABLE?

    def _cutpoint_usable(self, analysis):
        latte, lake, sage, oat, mist, mauve, birch, espresso = self.ROLES
        usable = analysis.raw_tables["usable"]
        outcome = self.prettify_label(analysis.target).lower()
        title = "Likelihood ratios of each rule-in and rule-out result"
        legend = (f"a, LR+: how much a positive rule-in result raises the odds of {outcome}. b, LR−: how much a "
                  "negative rule-out result lowers them. A rule is usable only when its 95% CI excludes 1 (listed "
                  "first, shaded); a hollow marker is a rule that cannot be used. Any versus none appears in both: "
                  "any as the positive result, none as the negative. Ratios are expected in new patients: computed from "
                  "the optimism-corrected sensitivity and specificity, with location-shifted bootstrap 95% CIs (any "
                  "versus none: nothing searched, so the found ratio with its Katz log 95% CI); unadjusted, step 1's "
                  "Holm P is the only test.")
        if usable.empty:
            return self._note_figure("No measurement was linked to the outcome."), title, legend
        largest = max(int((usable["role"] == role).sum()) for role in ("rule_in", "rule_out"))
        height = max(1.8, 0.26 * largest + 1.0)
        # One panel above the other at 174 mm: long cut-off names and the value column both fit.
        fig, axes = plt.subplots(2, 1, figsize=(self.WIDTHS["double"], 2 * height), layout="constrained")
        for ax, role, name, accent in ((axes[0], "rule_in", "LR+", latte), (axes[1], "rule_out", "LR−", sage)):
            rows = usable[(usable["role"] == role) & np.isfinite(usable["lr"].astype(float))]
            labels = [f"{r.measurement}: {'any' if r.result == '> 0' else 'none'}" if r.rule == "any"
                      else f"{r.measurement} {r.result}" for r in rows.itertuples()]
            self._forest_banded(ax, labels, rows["lr"], rows["lr_lo"], rows["lr_hi"], rows["usable"].to_numpy(dtype=bool),
                                accent=accent, xlabel=f"{name} (95% CI)", value_header=f"{name} (95% CI)")
        return fig, title, legend

    #🟧🟧🟧 6. WORTH CUTTING?

    # Step 6's lines: each cut-off keeps its zone colour and gets its own pattern, so the graph also reads in grey.
    WORTH_LINES = {"rule_out": dict(ls=(0, (5, 2.5)), lw=2.0), "youden": dict(ls=(0, (1, 1.6)), lw=2.3),
                   "any": dict(ls=(0, (1, 1.6)), lw=2.3), "rule_in": dict(ls="none", marker="^", ms=4.6, mew=0)}
    WORTH_SIGNS = {"rule_out": "\u2013 \u2013", "youden": "\u00b7 \u00b7 \u00b7", "any": "\u00b7 \u00b7 \u00b7", "rule_in": "\u25b2"}

    def _risk_runs(self, runs) -> str:
        """``27–37%, 39–50%``: every stretch as computed, a single step as one value; short, so a list fits one line."""
        return ", ".join(self.fmt_pct(lo, 0) if lo == hi else f"{self.fmt_pct(lo, 0)[:-1]}\u2013{self.fmt_pct(hi, 0)}"
                         for lo, hi in runs) or "never"

    def _runs_lines(self, label, runs, width=30):
        """``label 27–37%, 39–50%`` on one line; a list too long for a 58 mm panel breaks between whole ranges."""
        parts, lines = self._risk_runs(runs).split(", "), [label]
        for part in parts:
            joined = f"{lines[-1]}{',' if lines[-1] != label else ''} {part}"
            if len(joined) > width and lines[-1] != label:
                lines[-1] += ","
                lines.append(" " * (len(label) + 1) + part)
            else:
                lines[-1] = joined
        return lines

    def _cutpoint_worth(self, analysis):
        latte, lake, sage, oat, mist, mauve, birch, espresso = self.ROLES
        colour = {"rule_out": sage, "youden": mauve, "any": mauve, "rule_in": latte}
        worth = analysis.raw_tables["worth"]
        cols = [c for c in worth["col"] if c in analysis.decision_curves] if not worth.empty else []
        outcome = self.prettify_label(analysis.target).lower()
        title = "Net benefit of each measurement as a number and as each cut-off, optimism-corrected"
        legend = ("One panel per measurement. Solid line, the measurement as a number (risk from a univariable "
                  "logistic model); dashed line, the rule-out cut-off; dotted line, the Youden cut-off, or any "
                  "versus none; triangles, the rule-in cut-off; dash-dot line, treating everyone; the zero "
                  "line, treating no one; vertical dotted line, the cohort's rate. Curves are corrected for optimism "
                  "by the bootstrap; any versus none is a fixed rule and keeps its apparent curve. Under each panel, "
                  "each cut-off with the range of risks at which it gives more net benefit than both treating everyone "
                  "and treating no one (all/none), and the risks at which it also gives more net benefit than the "
                  "measurement as a number (number). Net benefit was computed at every whole percent of risk from 1% upward, "
                  "so a range is the run of whole-percent steps at which the cut-off was ahead: a single value means "
                  "it was ahead at that step only, and two ranges mean it fell behind at the steps between them.")
        if not cols:
            return self._note_figure("No measurement reached step 6."), title, legend
        ncols = min(len(cols), 3)
        fig, axes = self._grid(len(cols), ncols, 3.6)
        small, step = mpl.rcParams["font.size"] * 0.85, mpl.rcParams["font.size"] * 1.15
        lengths = []   # each panel's list, in lines: a row's longest sizes the gap under it
        for i, (ax, col) in enumerate(zip(axes, cols)):
            below = []
            e = analysis.decision_curves[col]
            t = np.asarray(e["thresholds"], dtype=float)
            show = t >= 0.10
            ax.axhline(0, color="0.75", lw=0.8, zorder=1)
            ax.plot(t[show], np.asarray(e["treat_all"], dtype=float)[show], color=lake, lw=1.0, ls="-.", zorder=2)   # not solid: print is grey
            for k, (rule, r) in enumerate(e["rules"].items()):
                name = f"{self.WORTH_SIGNS[rule]}  {self.CUTPOINT_RULES[rule]}"
                ax.plot(t[show], np.asarray(r["corrected"], dtype=float)[show], color=colour[rule], zorder=3,
                        markevery=2, **self.WORTH_LINES[rule])
                lo, hi = r["useful"]
                useful = self._risk_runs([(lo, hi)]) if np.isfinite(lo) else "never"
                # At 58 mm a panel has no free corner: the cut-off, both ranges and the key all go under it.
                below += [(f"{name} {r['label']}", colour[rule], "bold"),   # one line each, never wrapped
                          (f"all/none {useful}", espresso, "normal"),
                          *[(line, espresso, "normal") for line in self._runs_lines("number", r["beats_number"])]]
            for k, (words, tint, weight) in enumerate(below):   # in points, so spacing holds at any panel height
                ax.annotate(words, (0, 0), xycoords="axes fraction", xytext=(0, -22 - step * k),
                            textcoords="offset points", color=tint, fontweight=weight, ha="left", va="top",
                            fontsize=small)
            lengths.append(len(below))
            # The number last, so no cut-off covers it.
            ax.plot(t[show], np.asarray(e["model_corrected"], dtype=float)[show], color=espresso, lw=1.5, zorder=5)
            ax.axvline(float(e["prevalence"]), color="0.6", lw=0.7, ls=(0, (1, 2)), zorder=1)
            ax.set_xlim(0.10, float(t.max()))
            ax.set_ylim(-0.04, 0.24)
            self._percent_axis(ax.xaxis)
            ax.set_title(textwrap.fill(e["measurement"], 34))
            if i % ncols == 0:
                ax.set_ylabel("Net benefit")
        self._key(fig, [Line2D([], [], color=espresso, lw=1.5, label="As a number"),
                        Line2D([], [], color=sage, label="Rule-out", **self.WORTH_LINES["rule_out"]),
                        Line2D([], [], color=mauve, label="Youden / any vs none", **self.WORTH_LINES["youden"]),
                        Line2D([], [], color=latte, label="Rule-in", **self.WORTH_LINES["rule_in"]),
                        Line2D([], [], color=lake, lw=1.0, ls="-.", label="Treat all"),
                        Line2D([], [], color="0.75", lw=0.8, label="Treat none"),
                        Line2D([], [], color="0.6", lw=0.7, ls=(0, (1, 2)), label="Cohort rate")], ncol=4, height=0.13)
        # After the layout, in inches: room under each panel for its list, a title above the next row,
        # then the axis title and the key at the bottom.
        nrows, height = math.ceil(len(cols) / ncols), fig.get_figheight()
        under = lambda lines: (26 + step * max(lines)) / 72
        rows = [lengths[r * ncols:(r + 1) * ncols] for r in range(nrows)]
        row_title, top = 0.3, 0.3
        gap = max([under(r) for r in rows[:-1]], default=0) + row_title
        panel = (height - under(lengths) - 0.85 - top - gap * (nrows - 1)) / nrows
        bottom = under(rows[-1]) + 0.85   # only the last row's list, then the axis title and the two-row key
        height = top + panel * nrows + gap * (nrows - 1) + bottom
        fig.set_figheight(height)
        fig.subplots_adjust(bottom=bottom / height, top=1 - top / height, hspace=gap / panel)
        fig.supxlabel("Threshold probability", fontsize=mpl.rcParams["axes.labelsize"], y=0.55 / height)
        return fig, title, legend

    #🟧🟧🟧 7. FOR READERS

    def _cutpoint_zones(self, analysis):
        latte, lake, sage, oat, mist, mauve, birch, espresso = self.ROLES
        zones = analysis.raw_tables["zones"]
        cols = [c for c in dict.fromkeys(zones["col"]) if c in analysis.risk_curves] if not zones.empty else []
        outcome = self.prettify_label(analysis.target)
        knots = sorted({c["n_knots"] for c in analysis.risk_curves.values()})
        title = f"Risk of {outcome.lower()} across each measurement, with the rule-in, gray and rule-out zones"
        legend = (f"One panel per measurement searched as an amount. Solid line, the risk of {outcome.lower()} from a "
                  f"restricted cubic spline ({' or '.join(map(str, knots))} knots at Harrell's quantiles; straight "
                  "where it says 0) with its 95% band, over the middle 95% of observed values; dotted line, the "
                  "cohort's rate. Shading marks the rule-in, gray and rule-out zones. Under each panel, each zone's "
                  f"cut-off and the share with {outcome.lower()} among its "
                  "patients (events/patients). A log axis marks a measurement analysed on the log scale.")
        if not cols:
            return self._note_figure("No measurement has a risk curve to draw."), title, legend
        ncols = 2 if len(cols) in (2, 4) else min(len(cols), 3)   # four panels as 2 x 2: 87 mm each, lines fit
        fig, axes = self._grid(len(cols), ncols, 2.9)   # room for the three zone lines
        top = max(float(np.nanmax(analysis.risk_curves[c]["risk_hi"])) for c in cols)
        for i, (ax, col) in enumerate(zip(axes, cols)):
            curve = analysis.risk_curves[col]
            grid = np.asarray(curve["grid"], dtype=float)
            spans = list(self._zone_spans(curve["grey_lo"], curve["grey_hi"], curve["direction"], grid.min(), grid.max()))
            for zone, a, b in spans:
                ax.axvspan(a, b, color=self._zone_colour(zone), alpha=self.ZONE_ALPHA[zone], lw=0, zorder=0)
            # Each zone's cut-off and share under the panel, one line per zone, left to right as drawn:
            # a narrow zone has no room for its number inside the panel.
            by_zone = zones[zones["col"] == col].set_index("zone")
            for k, (zone, _, _) in enumerate(spans):
                r, y = by_zone.loc[zone], -20 - k * mpl.rcParams["font.size"] * 1.5
                # a marker, not a text glyph: the zone colour stays as drawn (text may be darkened for contrast)
                ax.plot([0], [0], marker="s", ms=6, mfc=self._zone_colour(zone), mec=espresso, mew=0.4, clip_on=False,
                        transform=offset_copy(ax.transAxes, fig=ax.figure, x=3, y=y - mpl.rcParams["font.size"] * 0.55,
                                              units="points"))
                ax.annotate(f"{ZONE_NAMES[zone]} {r['values']}: {self.fmt_pct(r['rate'])} ({r['events']}/{r['n']})",
                            (0, 0), xycoords="axes fraction", xytext=(mpl.rcParams["font.size"] * 1.3, y), textcoords="offset points",
                            ha="left", va="top", color=espresso)
            ax.fill_between(grid, curve["risk_lo"], curve["risk_hi"], color=espresso, alpha=0.18, lw=0, zorder=1)
            ax.plot(grid, curve["risk"], color=espresso, lw=1.4, zorder=3)
            ax.axhline(curve["prevalence"], color=espresso, lw=1.0, ls=(0, (1, 2)), zorder=2)
            if curve["log_x"] and grid.min() > 0:
                self._log_axis(ax, grid.min(), grid.max())
            ax.set_xlim(grid.min(), grid.max())
            ax.set_ylim(0, min(1.0, top * 1.05))
            self._percent_axis(ax.yaxis)
            ax.set_title(curve["measurement"])
            if i % ncols == 0:
                ax.set_ylabel(f"Risk of {outcome.lower()}")
        self._key(fig, [Line2D([], [], color=espresso, lw=1.4, label="Spline risk"),
                        Patch(color=espresso, alpha=0.18, label="95% band"),
                        Line2D([], [], color=espresso, lw=1.0, ls=(0, (1, 2)), label="Cohort rate"),
                        Patch(color=latte, alpha=0.6, label="Rule-in zone"), Patch(color=birch, alpha=0.75, label="Gray zone"),
                        Patch(color=sage, alpha=0.6, label="Rule-out zone")], ncol=6,
                  height=0.45 / fig.get_figheight())   # in inches: a taller grid keeps a tight key
        return fig, title, legend

    #🟧🟧🟧 8. THE FLOW

    @staticmethod
    def _flow_lines(lines, width: float) -> list[str]:
        """Wrapped to the box: about 14 characters per inch at the journal's 8 pt."""
        return [part for line in lines if line for part in textwrap.wrap(str(line), max(12, int(width * 14)))]

    FLOW_LINE = 0.16   # inches per 8 pt line

    def _flow_height(self, lines, width: float, title: str = "") -> float:
        heads = max(1, len(self._flow_lines([title], width - .1)))
        return 0.2 + self.FLOW_LINE * (heads + len(self._flow_lines(lines, width)))

    def _flow_box(self, ax, x, top, width, title, lines, colour, *, dashed=False) -> float:
        """A rounded box with a bold first line (wrapped when long); returns where it ends."""
        height = self._flow_height(lines, width, title)
        heads = self._flow_lines([title], width - .1) or [""]
        ax.add_patch(FancyBboxPatch((x, top - height), width, height, boxstyle="round,pad=0,rounding_size=0.06",
                                    fc=mpl.colors.to_rgba(colour, 0.35), ec=colour, lw=0.7, ls="--" if dashed else "-"))
        for k, line in enumerate(heads + self._flow_lines(lines, width)):
            ax.text(x + width / 2, top - 0.1 - self.FLOW_LINE * k, line, ha="center", va="top", fontsize=8,
                    fontweight="bold" if k < len(heads) else "normal")
        return top - height

    @staticmethod
    def _flow_arrow(ax, start, end) -> None:
        ax.annotate("", xy=end, xytext=start, arrowprops=dict(arrowstyle="-|>", color="0.35", lw=0.7,
                                                              shrinkA=0, shrinkB=0, mutation_scale=7))

    def _flow_steps(self, analysis) -> list[tuple[str, str, list]]:
        """The questions in order, each with the boxes beside it: what left or changed there."""
        latte, lake, sage, oat, mist, mauve, birch, espresso = self.ROLES
        raw, outcome = analysis.raw_tables, self.prettify_label(analysis.target).lower()
        linked, zeros, usable, worth = (raw[k] for k in ("linked", "zeros", "usable", "worth"))
        out = [(r.measurement, [r.reason], mauve) for r in linked.itertuples() if r.exploratory]
        piles = [] if zeros.empty else [
            (f"{r.measurement} → {'any vs none' if r.form == 'any' else 'amount'}",
             [f"{self.fmt_pct(r.zero_pct / 100, 0)} at 0 · the amount "
              + ("adds nothing" if r.form == "any" else "separates")], sage)
            for r in zeros.itertuples() if r.zero_heavy]
        dropped = [] if usable.empty else [
            (f"{r.measurement} {self.CUTPOINT_RULES[r.role].lower()}: dropped",
             [f"{'LR+' if r.role == 'rule_in' else 'LR−'} {self.fmt_est_ci(r.lr, r.lr_lo, r.lr_hi)}"], latte)
            for r in usable.itertuples() if not r.usable]
        youden = [] if worth.empty else [r.measurement for r in worth.itertuples() if r.rule == "youden" and not r.youden_kept]
        cut_words = [("Youden yes/no: dropped", [", ".join(youden), "the number does better at the cohort rate"], latte)] if youden else []
        return [(f"1. Linked to {outcome}?", "EDA P, Holm-corrected in its family", out),
                ("2. Many zeros?", "any vs none, then the amount", piles),
                ("3. Three cut-offs", "rule-out, rule-in, Youden", []),
                ("4. Stable? Optimistic?", "reported, nothing excluded", []),
                ("5. Usable?", "LR 95% CI excludes 1", dropped),
                ("6. Worth cutting?", "decision curve against the number", cut_words)]

    def _cutpoint_flow(self, analysis):
        latte, lake, sage, oat, mist, mauve, birch, espresso = self.ROLES
        flow, outcome = analysis.raw_tables["flow"], self.prettify_label(analysis.target).lower()
        width = self.WIDTHS["double"]
        left, step_w, right, gap = 0.15, 2.9, 3.35, 0.24
        side_w = width - right - 0.1   # the side boxes end inside the 174 mm
        names = ", ".join(m.label for m in analysis.measurements.values())
        steps = self._flow_steps(analysis)
        ends = list(flow.itertuples())
        final_w = (width - 0.7) / 2
        final_x = (0.3, 0.4 + final_w)
        # Measure once to size the figure, then draw at the same positions.
        rows = [max(self._flow_height([sub], step_w, title),
                    sum(self._flow_height(lines, side_w, side) + 0.08 for side, lines, _ in sides) - 0.08 if sides else 0)
                for title, sub, sides in steps]
        finals = [max(self._flow_height([a.final], final_w, a.measurement),
                      self._flow_height([b.final], final_w, b.measurement) if b else 0)
                  for a, b in zip(ends[::2], ends[1::2] + [None] * (len(ends) % 2))]
        height = (0.15 + self._flow_height([names], step_w, "measurements") + gap + sum(rows) + gap * len(rows)
                  + 0.45 + sum(finals) + 0.12 * len(finals) + 0.25)
        fig = plt.figure(figsize=(width, height))
        ax = fig.add_axes((0, 0, 1, 1))
        ax.set_xlim(0, width)
        ax.set_ylim(-height, 0)
        ax.set_axis_off()
        middle = left + step_w / 2
        y = start = self._flow_box(ax, left, -0.15, step_w, f"{len(analysis.measurements)} measurements", [names], birch)
        for (title, sub, sides), row in zip(steps, rows):
            top = y - gap
            self._flow_arrow(ax, (middle, start), (middle, top))
            bottom = self._flow_box(ax, left, top, step_w, title, [sub], birch)
            side_top = top
            for k, (side_title, lines, colour) in enumerate(sides):
                if k == 0:
                    self._flow_arrow(ax, (left + step_w, top - 0.2), (right, top - 0.2))
                side_top = self._flow_box(ax, right, side_top, side_w, side_title, lines, colour) - 0.08
            y, start = min(bottom, top - row), bottom
        self._flow_arrow(ax, (middle, start), (middle, y - gap))
        frame_top = y - gap
        frame_bottom = frame_top - (0.45 + sum(finals) + 0.12 * len(finals))
        ax.add_patch(FancyBboxPatch((0.15, frame_bottom), width - 0.3, frame_top - frame_bottom,
                                    boxstyle="round,pad=0,rounding_size=0.1", fc="none", ec="0.5", lw=0.6, ls="--"))
        ax.text(0.3, frame_top - 0.12, f"Final cut-offs · share with {outcome} in that zone", ha="left", va="top", fontsize=8)
        y = frame_top - 0.4
        for row_height, pair in zip(finals, zip(ends[::2], ends[1::2] + [None] * (len(ends) % 2))):
            for k, r in enumerate(pair):
                if r is not None:
                    self._flow_box(ax, final_x[k], y, final_w, r.measurement, [r.final], sage)
            y -= row_height + 0.12
        title = "How each measurement went through the cut-off search"
        legend = (f"Boxes on the left, the questions in order; boxes beside them, what left, changed, was dropped or "
                  f"was carried as exploratory at that step, with the reason. The dashed frame lists what each measurement ends with: its usable rule-out and "
                  f"rule-in results and a kept Youden cut-off, each with the share of patients with {outcome} in that "
                  "zone. Only step 1 removes a whole measurement; step 4 removes nothing.")
        return fig, title, legend
