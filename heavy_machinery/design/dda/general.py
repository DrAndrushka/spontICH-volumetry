"""DDA figures — the one place this section's graphs are built.

Palette, fonts, words and number style come from the general profile, ``design/general.py``.
"""
from __future__ import annotations
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.ticker import FormatStrFormatter
import numpy as np
import pandas as pd
import seaborn as sns
from heavy_machinery.design.style import templated
from heavy_machinery.design.general import (
    ProfileStyle,
)


class DDADesign(ProfileStyle):
    def _distribution_plot(self, dda, x, y=None, groupby=None, bins=15):
        from heavy_machinery.design.general import (prettify_label, prettify_level)
        data, categorical, label, excluded = dda._distribution_data(x, y, groupby, bins)
        label = prettify_label(x) + (" (days)" if dda.schema[x].kind == "timedelta" else "")
        def level_label(value, column):
            value = {"True": True, "False": False}.get(value, value)
            return prettify_level(value, column=column)
        panels = list(data.groupby("panel", sort=False))
        groups = data.group.unique().tolist()
        ncols = min(2, len(panels))
        nrows = (len(panels) + ncols - 1) // ncols
        palette = {g: self.series_style(i)["color"] for i, g in enumerate(groups)}
        with self.style_context():
            fig, axes = plt.subplots(nrows, ncols, squeeze=False, sharex=True, sharey=True,
                                     figsize=(self.WIDTHS["double"], 3.4 * nrows), layout="constrained")
            for ax, (panel, part) in zip(axes.flat, panels):
                if categorical:
                    sns.barplot(data=part, x="interval", y="proportion", hue="group",
                                order=data.interval.unique(), hue_order=groups, palette=palette,
                                errorbar=None, ax=ax)
                else:
                    for i, group in enumerate(groups):
                        subset = part.loc[part.group.eq(group)]
                        if subset.empty:
                            continue
                        edges = np.r_[subset.left.to_numpy(), subset.right.iloc[-1]]
                        centres = (edges[:-1] + edges[1:]) / 2
                        if dda.schema[x].kind == "datetime":
                            edges = mdates.date2num(pd.to_datetime(edges, unit="ms"))
                            centres = (edges[:-1] + edges[1:]) / 2
                            ax.xaxis_date()
                        # The weights are the already computed within-group proportions.
                        sns.histplot(x=centres, weights=subset.proportion.to_numpy(), bins=edges.tolist(),
                                     stat="count", element="step", fill=False, ax=ax,
                                     label=f"{level_label(group, y)} (n={int(subset.denominator.iloc[0])})",
                                     **self.series_style(i))
                ax.set_xlabel(label)
                ax.set_ylabel("Proportion within group" if y else "Proportion")
                ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
                ax.set_ylim(0, min(1, float(data.proportion.max()) * 1.12))
                if groupby:
                    ax.set_title(f"{prettify_label(groupby)}: {level_label(panel, groupby)}", loc="left")
                if y:
                    handles, labels = ax.get_legend_handles_labels()
                    if categorical:
                        labels = [level_label(value, y) for value in labels]
                    ax.legend(handles, labels, title=prettify_label(y), loc="upper center",
                              bbox_to_anchor=(.5, 1.32 if groupby else 1.18), ncol=min(3, len(groups)))
                elif ax.get_legend() is not None:
                    ax.get_legend().remove()
            for ax in list(axes.flat)[len(panels):]:
                ax.set_visible(False)
            fig._dda_distribution = data
            fig._ylivertainen_legend = {"title": f"{x} distribution", "plain": "",
                                   "note": f"{excluded} missing/nonfinite rows excluded overall."}
            plt.close(fig)
        return fig
    def _binary_dot_grid(self, data, labels, label):
        """Binary bars with Wilson intervals beside a normalized 100-dot grid."""
        yes = data.iloc[0]
        n = int(yes.denominator)
        colors = [self.series_style(i)["color"] for i in range(2)]
        with self.style_context():
            fig = plt.figure(figsize=(self.WIDTHS["double"], 3.4), layout="constrained")
            grid = fig.add_gridspec(1, 2, wspace=.28)
            bars = fig.add_subplot(grid[0])
            strip = fig.add_subplot(grid[1])
            shares = data.proportion.to_numpy()
            lows, highs = data.ci_low.to_numpy(), data.ci_high.to_numpy()
            positions = np.arange(2)
            bars.bar(positions, shares, width=.65, color=colors[0])
            bars.errorbar(positions, shares, yerr=np.maximum(0, [shares-lows, highs-shares]),
                          fmt="none", ecolor="black", capsize=3, linewidth=1)
            for pos, upper, count in zip(positions, highs, data["count"]):
                bars.annotate(f"n={count}", (pos, upper), xytext=(0, 4),
                              textcoords="offset points", ha="center", va="bottom", fontsize=7)
            bars.set_xticks(positions, labels)
            bars.set(xlabel=label, ylabel="Proportion", ylim=(0, max(highs) + .22),
                     title=f"Distribution · 95% CI\nn = {n}")
            strip.set_title(f"{label} distribution\nn = {n}")
            dot_total = 100
            yes_dots = int(np.floor(float(yes.proportion) * dot_total + .5))
            xx, yy = np.meshgrid(np.arange(10), np.arange(10))
            xx, yy = xx.ravel(), yy.ravel()
            for i, (begin, end) in enumerate([(0, yes_dots), (yes_dots, dot_total)]):
                strip.scatter(xx[begin:end], yy[begin:end], s=34, color=colors[i],
                              edgecolors="none", label=f"{labels[i]} · n={int(data.iloc[i]['count'])}")
            strip.set(xlim=(-.8, 9.8), ylim=(9.8, -.8), xticks=[], yticks=[],
                      xlabel="1 dot = 0.01 of observations (rounded)")
            strip.xaxis.labelpad = 28
            strip.legend(loc="upper center", bbox_to_anchor=(.5, -.02), ncol=2,
                         frameon=False, fontsize=6.5, handletextpad=.4, columnspacing=1)
            fig._dda_dot_counts = (yes_dots, dot_total - yes_dots)
            fig._dda_distribution = data
            fig._dda_cumulative = None
            fig._ylivertainen_legend = {
                "title": f"{label} distribution", "plain": f"n = {n}",
                "note": "Wilson 95% intervals on bars. Each dot represents 0.01 of nonmissing observations, rounded; labels show actual counts.",
            }
            plt.close(fig)
        return fig
    @templated
    def plot_univariate(self, dda, x, *, bins=15):
        """Binary bars and dot grid, or paired distribution and cumulative/category panels."""
        from heavy_machinery.design.general import (prettify_label, prettify_level)

        data, values, cumulative, kind = dda._univariate_data(x, bins)
        n = len(values)
        label = prettify_label(x) + (" (days)" if kind == "timedelta" else "")
        color = self.series_style(0)["color"]
        comparison_color = self.series_style(1)["color"]
        categorical = kind in {"nominal", "ordinal", "binary"}
        labels = [prettify_level({"True": True, "False": False}.get(v, v), column=x)
                  for v in data.interval] if categorical else None
        if kind == "binary":
            return self._binary_dot_grid(data, labels, label)
        height = max(3.4, .24 * len(data) + 1.5) if kind in {"nominal", "binary"} else 3.4
        with self.style_context():
            fig, (left, right) = plt.subplots(1, 2, figsize=(self.WIDTHS["double"], height), layout="constrained")
            if kind in {"continuous", "timedelta"}:
                if n > 1 and np.ptp(values) > 0:
                    violin = left.violinplot(values, positions=[0], widths=.75, showextrema=False)
                    for body in violin["bodies"]:
                        body.set_facecolor(color)
                        body.set_edgecolor(color)
                        body.set_alpha(.2)
                jitter = np.random.default_rng(42).uniform(-.13, .13, n)
                left.scatter(jitter, values, s=7, color=color, alpha=.5, edgecolors="none")
                left.set(xlim=(-.5, .5), xticks=[], ylabel=label,
                         title=f"Distribution\nn = {n}")
            else:
                proportions = data.proportion.to_numpy()
                lo, hi = data.ci_low.to_numpy(), data.ci_high.to_numpy()
                if kind == "datetime":
                    edges = mdates.date2num(pd.to_datetime(np.r_[data.left, data.right.iloc[-1]], unit="ms"))
                    positions, widths = (edges[:-1] + edges[1:]) / 2, np.diff(edges) * .9
                elif kind == "count":
                    positions, widths = data.left.to_numpy(dtype=float), .7
                else:
                    positions, widths = np.arange(len(data)), .65
                left.bar(positions, proportions, width=widths, color=color)
                left.errorbar(positions, proportions, yerr=np.maximum(0, np.array([proportions-lo, hi-proportions])),
                              fmt="none", ecolor="#000000", capsize=3, linewidth=1)
                for pos, upper, count in zip(positions, hi, data["count"]):
                    text = f"n={count}"
                    left.annotate(text, (pos, upper), xytext=(0, 4), textcoords="offset points",
                                  ha="center", va="bottom", fontsize=6,
                                  rotation=90 if kind == "datetime" else 0)
                left.set(ylabel="Proportion", xlabel=label, ylim=(0, max(hi) + .22),
                         title=f"Distribution · 95% CI\nn = {n}")
                if categorical:
                    left.set_xticks(positions, labels, rotation=35 if len(labels) > 4 else 0)
                if kind == "datetime":
                    locator = mdates.AutoDateLocator(minticks=3, maxticks=5)
                    left.xaxis.set_major_locator(locator)
                    left.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))

            if cumulative is None:
                positions = np.arange(len(data))
                right.errorbar(proportions, positions, xerr=np.maximum(0, np.array([proportions-lo, hi-proportions])),
                               fmt="o", color=comparison_color, ecolor="black", capsize=3, markersize=4, linewidth=1)
                for pos, upper, proportion, count in zip(positions, hi, proportions, data["count"]):
                    right.annotate(f"{self._format_display_value(proportion)} (n={count})",
                                   (upper, pos), xytext=(5, 0), textcoords="offset points",
                                   va="center", fontsize=6)
                right.set_yticks(positions, labels)
                # Keep small category sets together instead of stretching rows.
                padding = max(0, (5 - len(data)) / 2)
                right.set_ylim(len(data) - .5 + padding, -.5 - padding)
                right.set(xlabel="Proportion", ylabel=label, xlim=(0, max(hi) + .35),
                          title=f"Category proportions · 95% CI\nn = {n}")
            else:
                positions = cumulative.value.to_numpy()
                if kind == "datetime":
                    positions = mdates.date2num(pd.to_datetime(positions, unit="ms"))
                proportions = cumulative.proportion.to_numpy()
                lo, hi = cumulative.ci_low.to_numpy(), cumulative.ci_high.to_numpy()
                right.step(positions, proportions, where="post", color=comparison_color, linewidth=1.3)
                right.fill_between(positions, lo, hi, step="post", color=comparison_color, alpha=.18,
                                   label="Pointwise 95% CI")
                if len(positions) == 1:
                    # A zero-width confidence band is invisible; draw its interval.
                    right.errorbar(positions, proportions, yerr=np.maximum(0, np.array([proportions-lo, hi-proportions])),
                                   fmt="o", color=comparison_color, ecolor="black", capsize=3, markersize=4)
                if len(positions) <= 15:
                    right.scatter(positions, proportions, color=comparison_color, s=12, zorder=3)
                    if kind in {"ordinal", "count"}:
                        for pos, upper, proportion, count in zip(positions, hi, proportions, cumulative["count"]):
                            right.annotate(f"{self._format_display_value(proportion)}\n(n={count})",
                                           (pos, upper), xytext=(0, 4), textcoords="offset points",
                                           ha="center", va="bottom", fontsize=6)
                right.set(xlabel=label, ylabel="Cumulative proportion", ylim=(0, 1.2),
                          yticks=[0, .25, .5, .75, 1], title=f"Cumulative distribution\nn = {n}")
                right.margins(x=.12)
                if kind == "ordinal":
                    right.set_xticks(positions, labels, rotation=35 if len(labels) > 4 else 0)
                if kind == "datetime":
                    locator = mdates.AutoDateLocator(minticks=3, maxticks=5)
                    right.xaxis.set_major_locator(locator)
                    right.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
                right.legend(loc="lower right", frameon=False, fontsize=6)
            fig._dda_distribution = data
            fig._dda_cumulative = cumulative
            fig._ylivertainen_legend = {"title": f"{label} distribution", "plain": f"n = {n}",
                                   "note": "Wilson 95% confidence intervals; cumulative intervals are pointwise."}
            plt.close(fig)
        return fig
    def _numeric_bivariate(self, dda, x, y):
        """Observed numeric pairs with a descriptive smooth and pointwise bootstrap CI."""
        from heavy_machinery.design.general import (prettify_label, lowess_curve)

        frame = dda.df_dda[[x, y]].dropna().copy()
        labels = {}
        for name in (x, y):
            duration = dda.schema[name].kind == "timedelta"
            frame[name] = frame[name].dt.total_seconds() / 86400 if duration else frame[name].astype(float)
            labels[name] = prettify_label(name) + (" (days)" if duration else "")
        frame = frame.loc[np.isfinite(frame[x]) & np.isfinite(frame[y])]
        if frame.empty:
            raise ValueError("No complete, finite observations for this graph")
        xs, ys = frame[x].to_numpy(), frame[y].to_numpy()
        n = len(frame)
        with self.style_context():
            fig, (ax, residual_ax, summary_ax) = plt.subplots(
                1, 3, figsize=(12, 3.8), layout="constrained", gridspec_kw={"wspace": .18})
            ax.scatter(xs, ys, s=14, alpha=.55, color=self.series_style(0)["color"], edgecolors="none")
            trend = lowess_curve(xs, ys) if len(np.unique(xs)) >= 4 and np.ptp(ys) > 0 else None
            band = None
            if trend is not None:
                tx, ty = trend
                finite = np.isfinite(tx) & np.isfinite(ty)
                tx, indices = np.unique(tx[finite], return_index=True)
                ty = ty[finite][indices]
                ax.plot(tx, ty, color=self.series_style(1)["color"], linewidth=1.5, label="Smooth trend")
                grid = np.linspace(xs.min(), xs.max(), 80)
                rng = np.random.default_rng(42)
                curves = []
                for _ in range(200):
                    indices = rng.integers(0, n, n)
                    if len(np.unique(xs[indices])) < 4:
                        continue
                    fitted = lowess_curve(xs[indices], ys[indices])
                    bx, by = fitted
                    good = np.isfinite(bx) & np.isfinite(by)
                    bx, unique = np.unique(bx[good], return_index=True)
                    by = by[good][unique]
                    if len(bx) >= 2:
                        curves.append(np.interp(grid, bx, by, left=np.nan, right=np.nan))
                if len(curves) >= 160:
                    curves = np.asarray(curves)
                    # Avoid extending resampled fits beyond their observed x support.
                    supported = np.isfinite(curves).sum(axis=0) >= 160
                    if supported.any():
                        lo, hi = np.nanquantile(curves[:, supported], [.025, .975], axis=0)
                        band = pd.DataFrame({"x": grid[supported], "ci_low": lo, "ci_high": hi})
                        ax.fill_between(band.x, band.ci_low, band.ci_high,
                                        color=self.series_style(1)["color"], alpha=.18,
                                        label="Pointwise bootstrap 95% CI")
                ax.legend(frameon=False, fontsize=6)
            ax.set(xlabel=labels[x], ylabel=labels[y], title=f"Observed relationship\nn = {n}")
            ax.margins(.06)
            residuals = None
            if trend is not None:
                residuals = ys - np.interp(xs, tx, ty)
                residual_ax.scatter(xs, residuals, s=12, alpha=.55,
                                    color=self.series_style(0)["color"], edgecolors="none")
                residual_ax.axhline(0, color="black", linewidth=.8, linestyle="--")
            else:
                residual_ax.text(.5, .5, "Smooth trend unavailable\n(insufficient variation or observations)",
                                 transform=residual_ax.transAxes, ha="center", va="center", fontsize=7)
            residual_ax.set(xlabel=labels[x], ylabel=f"{labels[y]} − smooth trend",
                            title=f"Distance from the trend\nn = {n}")
            residual_ax.set_xlim(ax.get_xlim())

            # Quantile boundaries retain tied X values in the same bin.
            edges = np.unique(np.quantile(xs, np.linspace(0, 1, 6)))
            membership = np.searchsorted(edges[1:-1], xs, side="right")
            rows = []
            bin_rng = np.random.default_rng(42)
            for group in np.unique(membership):
                bx, by = xs[membership == group], ys[membership == group]
                lo = hi = np.nan
                if len(by) >= 2:
                    # Bound memory for large cohorts while keeping 2,000 resamples.
                    medians = np.concatenate([
                        np.median(bin_rng.choice(by, (min(100, 2000-start), len(by))), axis=1)
                        for start in range(0, 2000, 100)])
                    lo, hi = np.quantile(medians, [.025, .975])
                rows.append({"x_low": bx.min(), "x_high": bx.max(), "x_median": np.median(bx),
                             "n": len(by), "y_median": np.median(by),
                             "y_q1": np.quantile(by, .25), "y_q3": np.quantile(by, .75),
                             "ci_low": lo, "ci_high": hi})
            summary = pd.DataFrame(rows)
            summary_ax.fill_between(summary.x_median, summary.y_q1, summary.y_q3,
                                    color=self.series_style(1)["color"], alpha=.22,
                                    label="Middle 50% of observations")
            if len(summary) == 1:
                summary_ax.vlines(summary.x_median, summary.y_q1, summary.y_q3,
                                  color=self.series_style(1)["color"], linewidth=6, alpha=.4)
            summary_ax.plot(summary.x_median, summary.y_median, "o-",
                            color=self.series_style(0)["color"], markersize=4, label="Median")
            valid = summary.ci_low.notna()
            summary_ax.vlines(summary.loc[valid, "x_median"], summary.loc[valid, "ci_low"],
                              summary.loc[valid, "ci_high"], color="black", linewidth=1,
                              label="Bootstrap 95% CI of median")
            for column in ("ci_low", "ci_high"):
                summary_ax.plot(summary.loc[valid, "x_median"], summary.loc[valid, column],
                                "_", color="black", markersize=5)
            for row in summary.itertuples():
                top = max(row.y_q3, row.ci_high) if np.isfinite(row.ci_high) else row.y_q3
                summary_ax.annotate(f"n={row.n}", (row.x_median, top), xytext=(0, 5),
                                    textcoords="offset points", ha="center", fontsize=6)
            summary_ax.set(xlabel=f"{labels[x]} (bin median)", ylabel=labels[y],
                           title=f"Binned median and spread\nn = {n} · {len(summary)} X ranges")
            summary_ax.set_xlim(ax.get_xlim())
            lower, upper = summary_ax.get_ylim()
            span = max(upper-lower, .01)
            summary_ax.set_ylim(lower, upper + span*.3)
            summary_ax.legend(loc="upper left", frameon=False, fontsize=6)
            fig._dda_residuals = residuals
            fig._dda_bin_summary = summary
            fig._dda_pairs = frame
            fig._dda_trend_ci = band
            fig._ylivertainen_legend = {"title": ax.get_title(), "plain": f"n = {n}",
                                   "note": "Descriptive LOWESS, fraction 0.6. Pointwise percentile CI from "
                                           "200 paired bootstrap resamples (seed 42); not a prediction interval. "
                                           "Residuals use the displayed smooth. X bins use quantile boundaries without splitting ties. "
                                           "Median CIs use 2,000 within-bin bootstrap resamples (seed 42); shading is the IQR."}
            plt.close(fig)
        return fig
    def _binary_bivariate(self, dda, x, y, bins):
        """Conditional true-class proportions beside a joint-count mosaic."""
        from matplotlib.patches import Rectangle
        from statsmodels.stats.proportion import proportion_confint
        from heavy_machinery.design.general import (prettify_label, prettify_level)

        distribution, _, _, _ = dda._distribution_data(x, y, None, bins)
        frame = dda.df_dda[[x, y]].dropna().copy()
        if not frame.isin([True, False]).all().all():
            raise ValueError("Binary DDA requires cleaned boolean or 0/1 values")
        frame = frame.astype(bool)
        levels = [True, False]
        counts = pd.crosstab(frame[y], frame[x]).reindex(index=levels, columns=levels, fill_value=0)
        totals = counts.sum(axis=1).to_numpy()
        successes = counts[True].to_numpy()
        valid = totals > 0
        proportions = np.divide(successes, totals, out=np.full(2, np.nan), where=valid)
        low, high = np.full(2, np.nan), np.full(2, np.nan)
        low[valid], high[valid] = proportion_confint(successes[valid], totals[valid], method="wilson")
        group_labels = [prettify_level(v, column=y) for v in levels]
        class_labels = [prettify_level(v, column=x) for v in levels]
        positive_label = (f"Proportion with {prettify_label(x)}" if class_labels[0] == "Yes"
                          else f"Proportion: {class_labels[0]}")
        group_labels = [f"{prettify_label(y)}: {v}" if v in {"Yes", "No"} else v for v in group_labels]
        class_labels = [f"{prettify_label(x)}\n{v}" if v in {"Yes", "No"} else v for v in class_labels]
        colors = [self.series_style(i)["color"] for i in range(2)]
        n = len(frame)
        with self.style_context():
            fig, (left, right) = plt.subplots(1, 2, figsize=(self.WIDTHS["double"], 3.8),
                                             layout="constrained", gridspec_kw={"wspace": .28})
            positions = np.flatnonzero(valid)
            left.bar(positions, proportions[valid], width=.6, color=colors[0])
            left.errorbar(positions, proportions[valid],
                          yerr=np.maximum(0, [proportions[valid]-low[valid], high[valid]-proportions[valid]]),
                          fmt="none", ecolor="black", capsize=3, linewidth=1)
            for i in range(2):
                left.annotate(f"n={successes[i]}" if valid[i] else "No observations",
                              (i, high[i] if valid[i] else 0), xytext=(0, 5),
                              textcoords="offset points", ha="center", fontsize=6)
            left.set(xticks=[0,1], xticklabels=[f"{label}\nn={total}" for label,total in zip(group_labels,totals)],
                     xlim=(-.6,1.6), ylim=(0,1.16), yticks=[0,.25,.5,.75,1],
                     xlabel=prettify_label(y), ylabel=positive_label,
                     title=f"Proportion · 95% CI\nn = {n}")
            start = 0
            centers, labels, fitted_labels = [], [], []
            for i, level in enumerate(levels):
                if not valid[i]:
                    continue
                width = totals[i] / n
                bottom = 0
                for j, state in enumerate(levels):
                    count = int(counts.loc[level,state])
                    height = count / totals[i]
                    if count:
                        rectangle = Rectangle((start,bottom),width,height,facecolor=colors[j],edgecolor="none")
                        right.add_patch(rectangle)
                        text = right.text(start+width/2,bottom+height/2,f"{class_labels[j]}\nn={count}",
                                          ha="center",va="center",fontsize=7)
                        fitted_labels.append((text,rectangle,count))
                    bottom += height
                centers.append(start+width/2)
                labels.append(f"{group_labels[i]}\nn={totals[i]}")
                start += width
            right.set(xlim=(-.025,1.025),ylim=(-.025,1.025),xticks=centers,xticklabels=labels,
                      yticks=[],xlabel=f"{prettify_label(y)} · width = group size",ylabel=f"{prettify_label(x)} · proportion within group",
                      title=f"Joint distribution · area = proportion\nn = {n}")
            fig.draw_without_rendering()
            for text, rectangle, count in fitted_labels:
                bounds = rectangle.get_window_extent()
                for size in (7,6,5):
                    text.set_fontsize(size)
                    box = text.get_window_extent()
                    if box.width <= bounds.width-10 and box.height <= bounds.height-8:
                        break
                else:
                    # Very small cells retain their color and count in a compact legend.
                    text.set_visible(False)
                    right.annotate(f"n={count}", (rectangle.get_x()+rectangle.get_width()/2,
                                                  rectangle.get_y()+rectangle.get_height()/2),
                                   xytext=(4,0),textcoords="offset points",fontsize=5,va="center")
            fig._dda_distribution = distribution
            fig._dda_binary = pd.DataFrame({"group":levels,"count":successes,"denominator":totals,
                                            "proportion":proportions,"ci_low":low,"ci_high":high})
            fig._dda_mosaic = counts
            fig._ylivertainen_legend = {"title": f"{prettify_label(x)} by {prettify_label(y)}", "plain": f"n = {n}",
                                   "note": "Bars show the true-class proportion within each group, with Wilson 95% CIs. "
                                           "Mosaic width is group size; height is conditional class proportion; area is joint proportion."}
            plt.close(fig)
        return fig
    @templated
    def plot_bivariate(self, dda, x, y, *, bins=15):
        """Scatter for numeric pairs; paired rainclouds for numeric-by-category data."""
        from scipy.stats import gaussian_kde
        from statsmodels.stats.proportion import proportion_confint
        from heavy_machinery.design.general import (prettify_label, prettify_level)

        if x == y:
            raise ValueError("Choose different columns for x and y")
        for name in (x, y):
            if name not in dda.columns:
                raise ValueError(f"Column {name!r} is unavailable or excluded from DDA")
        if not isinstance(bins, int) or isinstance(bins, bool) or bins < 1:
            raise ValueError("bins must be a positive integer")
        if dda.schema[x].kind == dda.schema[y].kind == "binary":
            return self._binary_bivariate(dda, x, y, bins)
        categorical = {"binary", "nominal", "ordinal"}
        if dda.schema[x].kind in categorical and dda.schema[y].kind in categorical:
            if dda.schema[y].kind == "binary" and dda.schema[x].kind != "binary":
                x, y = y, x
            return self._categorical_distribution(dda, x, y, None, bins)
        numeric = {"continuous", "count", "timedelta"}
        if dda.schema[x].kind in numeric and dda.schema[y].kind in numeric:
            return self._numeric_bivariate(dda, x, y)

        # Reuse DDA validation and complete-case denominators before drawing.
        distribution, _, _, _ = dda._distribution_data(x, y, None, bins)
        kind = dda.schema[x].kind
        if kind not in {"continuous", "count", "timedelta"}:
            return self._distribution_plot(dda, x, y=y, bins=bins)
        frame = dda.df_dda[[x, y]].dropna().copy()
        frame[x] = (frame[x].dt.total_seconds() / 86400 if kind == "timedelta"
                    else frame[x].astype(float))
        frame = frame.loc[np.isfinite(frame[x])]
        levels = dda._levels(frame[y])
        label = prettify_label(x) + (" (days)" if kind == "timedelta" else "")
        groups = [frame.loc[frame[y].eq(level), x].to_numpy() for level in levels]
        labels = [prettify_level(level, column=y) for level in levels]
        minimum, maximum = frame[x].min(), frame[x].max()
        pad = max((maximum - minimum) * .05, abs(minimum) * .01, .01)
        limits = (minimum - pad, maximum + pad)
        cumulative = []
        rng = np.random.default_rng(42)
        with self.style_context():
            fig, (left, right) = plt.subplots(
                1, 2, figsize=(max(self.WIDTHS["double"], 3.6 + .9 * len(groups)), 3.8),
                layout="constrained", gridspec_kw={"wspace": .28})
            for i, (level, values, group_label) in enumerate(zip(levels, groups, labels)):
                style = self.series_style(i)
                color, n = style["color"], len(values)
                if n > 1 and np.ptp(values) > 0:
                    # Evaluate only inside observed support: no density tails outside it.
                    grid = np.linspace(values.min(), values.max(), 160)
                    density = gaussian_kde(values)(grid)
                    cloud = left.fill_betweenx(grid, i + .08, i + .08 + .35 * density / density.max(),
                                               color=color, alpha=.3)
                    cloud.set_gid(f"raincloud:{level}")
                left.boxplot(values, positions=[i], widths=.12, showfliers=False,
                             patch_artist=True, manage_ticks=False,
                             boxprops={"facecolor": "white", "edgecolor": "black"},
                             medianprops={"color": "black"},
                             whiskerprops={"color": "black"}, capprops={"color": "black"})
                left.scatter(i - .24 + rng.uniform(-.08, .08, n), values,
                             s=8, color=color, alpha=.5, edgecolors="none")
                positions, counts = np.unique(values, return_counts=True)
                counts = counts.cumsum()
                proportions = counts / n
                low, high = proportion_confint(counts, n, method="wilson")
                cumulative.append(pd.DataFrame({"group": str(level), "value": positions,
                                                "count": counts, "denominator": n,
                                                "proportion": proportions, "ci_low": low, "ci_high": high}))
                right.step(np.r_[limits[0], positions, limits[1]], np.r_[0, proportions, 1],
                           where="post", label=f"{group_label} · n={n}", **style)
                right.fill_between(positions, low, high, step="post", color=color, alpha=.16)
                if len(positions) == 1:
                    right.errorbar(positions, proportions,
                                   yerr=np.maximum(0, [proportions-low, high-proportions]),
                                   fmt="o", color=color, ecolor="black", capsize=3)
            left.set(xticks=range(len(groups)),
                     xticklabels=[f"{name}\nn={len(values)}" for name, values in zip(labels, groups)],
                     xlim=(-.55, len(groups)-.45), ylim=limits,
                     xlabel=prettify_label(y), ylabel=label, title=f"Distribution · rainclouds\nn = {len(frame)}")
            right.set(xlim=limits, ylim=(-.025, 1.05), yticks=[0, .25, .5, .75, 1],
                      xlabel=label, ylabel="Cumulative proportion",
                      title=f"Cumulative distribution · pointwise 95% CI\nn = {len(frame)}")
            right.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
            right.legend(title=prettify_label(y), title_fontsize=6, loc="lower right", frameon=False, fontsize=6)
            fig._dda_distribution = distribution
            fig._dda_cumulative = pd.concat(cumulative, ignore_index=True)
            fig._ylivertainen_legend = {
                "title": f"{label} by {prettify_label(y)}", "plain": f"n = {len(frame)}",
                "note": "Raincloud densities stop at each group's observed minimum and maximum. "
                        "Boxes show quartiles and 1.5-IQR whiskers; cumulative bands are pointwise Wilson 95% CIs."}
            plt.close(fig)
        return fig
    @staticmethod
    def _median_interval(values, rng):
        if len(values) < 2:
            return np.nan, np.nan
        draws = np.concatenate([np.median(rng.choice(values, (100, len(values))), axis=1)
                                for _ in range(20)])
        return np.quantile(draws, [.025, .975])
    def _numeric_trivariate(self, dda, x, y, z, grouped):
        from matplotlib.colors import LinearSegmentedColormap
        from heavy_machinery.design.general import (prettify_label, prettify_level, lowess_curve)
        frame = dda.df_dda[[x, y, z]].dropna().copy()
        labels = {}
        for name in ([x, y] if grouped else [x, y, z]):
            duration = dda.schema[name].kind == 'timedelta'
            frame[name] = frame[name].dt.total_seconds()/86400 if duration else frame[name].astype(float)
            frame = frame.loc[np.isfinite(frame[name])]
            labels[name] = prettify_label(name) + (' (days)' if duration else '')
        if frame.empty:
            raise ValueError('No complete, finite observations for this graph')
        rng = np.random.default_rng(42)
        rows, bands = [], []
        with self.style_context():
            fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4.2), layout='constrained',
                                             gridspec_kw={'wspace': .22})
            if grouped:
                edges = np.unique(np.quantile(frame[x], np.linspace(0, 1, 5)))
                assignments = np.searchsorted(edges[1:-1], frame[x], side='right')
                for g, level in enumerate(dda._levels(frame[z])):
                    mask = frame[z].eq(level).to_numpy()
                    xs, ys = frame.loc[mask, x].to_numpy(), frame.loc[mask, y].to_numpy()
                    style = self.series_style(g)
                    name = f'{prettify_level(level, column=z)} · n={len(xs)}'
                    marker = ['o','s','^','D'][g % 4]
                    left.scatter(xs, ys, color=style['color'], marker=marker, s=13, alpha=.6,
                                 edgecolors='none', label=name)
                    if len(xs) >= 8 and len(np.unique(xs)) >= 4 and np.ptp(ys) > 0:
                        fit = lowess_curve(xs, ys)
                        if fit is not None:
                            left.plot(*fit, **style)
                            grid = np.linspace(xs.min(), xs.max(), 70)
                            curves = []
                            for _ in range(200):
                                ids = rng.integers(0, len(xs), len(xs))
                                if len(np.unique(xs[ids])) < 4:
                                    continue
                                boot = lowess_curve(xs[ids], ys[ids])
                                if boot is None:
                                    continue
                                bx, by = boot
                                good = np.isfinite(bx) & np.isfinite(by)
                                bx, unique = np.unique(bx[good], return_index=True)
                                if len(bx) > 1:
                                    curves.append(np.interp(grid, bx, by[good][unique], left=np.nan, right=np.nan))
                            if len(curves) >= 160:
                                curves = np.asarray(curves)
                                supported = np.isfinite(curves).sum(axis=0) >= 160
                                if supported.any():
                                    lo, hi = np.nanquantile(curves[:, supported], [.025,.975], axis=0)
                                    left.fill_between(grid[supported], lo, hi, color=style['color'], alpha=.16)
                                    bands.append(pd.DataFrame({'group': level, 'x': grid[supported],
                                                               'ci_low': lo, 'ci_high': hi}))
                    positions, medians = [], []
                    for b in range(max(1, len(edges)-1)):
                        part = frame.loc[mask & (assignments == b)]
                        if part.empty:
                            # A gap must not imply a trend through an unobserved bin.
                            positions.append(np.nan); medians.append(np.nan)
                            continue
                        values = part[y].to_numpy()
                        xp, median = part[x].median(), float(np.median(values))
                        lo, hi = self._median_interval(values, rng)
                        rows.append({'group': level, 'bin': b, 'n': len(values), 'x_median': xp,
                                     'median': median, 'ci_low': lo, 'ci_high': hi})
                        positions.append(xp); medians.append(median)
                        if np.isfinite(lo):
                            right.vlines(xp, lo, hi, color='black', linewidth=1)
                            cap = max(np.ptp(frame[x])*.008, .005)
                            right.hlines([lo,hi], xp-cap, xp+cap, color='black', linewidth=1)
                        # n in a strip along the top, one row per group, so it never sits on a bar or line.
                        right.text(xp, .97 - .06 * g, f'n={len(values)}', transform=right.get_xaxis_transform(),
                                   ha='center', va='top', fontsize=6, color=style.get('color', 'black'))
                    right.plot(positions, medians, marker=marker, label=name, **style)
                for ax in (left, right):
                    ax.set(xlabel=labels[x], ylabel=labels[y])
                    ax.margins(x=.12, y=.28)
                low, high = right.get_ylim()
                right.set_ylim(low, high + (high - low) * .25)  # headroom for the n strip
                left.legend(title=prettify_label(z), fontsize=6, title_fontsize=6, loc='upper right')
                right.legend(title=prettify_label(z), fontsize=6, title_fontsize=6, loc='upper left',
                             bbox_to_anchor=(1.01, 1), borderaxespad=0)  # beside the plot, clear of the n strip
                # Keep the same horizontal domain in both panels.
                right.set_xlim(left.get_xlim())
                left.set_title(f'Grouped scatter + LOESS · pointwise 95% CI\nn = {len(frame)}')
                right.set(xlabel=f"{labels[x]} (bin median)", ylabel=f"Median {labels[y]}")
                right.set_title(f'Binned medians · bootstrap 95% CI\nn = {len(frame)}')
                note = ('LOESS intervals use 200 paired bootstrap resamples; supported points require 160 fits. '
                        'Four shared quantile bins with tied edges merged; median CIs use 2,000 within-bin '
                        'resamples, seed 42. No median CI for n=1; sparse groups retain observations without a smooth.')
            else:
                palette = ['#E4D7C9', self.COLORS[0], '#789DB8', '#45677E']
                cmap = LinearSegmentedColormap.from_list('dda_numeric', palette)
                vmin, vmax = frame[z].min(), frame[z].max()
                if vmin == vmax:
                    pad = max(abs(vmin)*.01, .01); vmin -= pad; vmax += pad
                norm = mpl.colors.Normalize(vmin, vmax)
                points = left.scatter(frame[x], frame[y], c=frame[z], cmap=cmap, norm=norm,
                                      s=17, alpha=.9, edgecolors='none')
                xe, ye = np.histogram_bin_edges(frame[x], bins=4), np.histogram_bin_edges(frame[y], bins=4)
                xb, yb = np.searchsorted(xe[1:-1], frame[x]), np.searchsorted(ye[1:-1], frame[y])
                medians = np.full((4,4), np.nan)
                for i in range(4):
                    for j in range(4):
                        values = frame.loc[(xb == j) & (yb == i), z].to_numpy()
                        if not len(values):
                            continue
                        median = float(np.median(values)); medians[i,j] = median
                        rows.append({'x_bin':j, 'y_bin':i, 'n':len(values), 'median':median})
                        right.text((xe[j]+xe[j+1])/2, (ye[i]+ye[i+1])/2,
                                   f'{self._format_display_value(median)}\nn={len(values)}', ha='center', va='center', fontsize=7,
                                   color='white' if norm(median) > .6 else 'black')
                mesh = right.pcolormesh(xe, ye, np.ma.masked_invalid(medians), cmap=cmap, norm=norm)
                fig.colorbar(points, ax=left, label=labels[z], shrink=.85)
                fig.colorbar(mesh, ax=right, label=f'Median {labels[z]}', shrink=.85)
                for ax in (left,right):
                    ax.set(xlabel=labels[x], ylabel=labels[y],
                           xlim=(xe[0]-.025*np.ptp(xe),xe[-1]+.025*np.ptp(xe)),
                           ylim=(ye[0]-.025*np.ptp(ye),ye[-1]+.025*np.ptp(ye)))
                left.set_title(f'Individual observations · colour = {labels[z]}\nn = {len(frame)}')
                right.set_title(f'Median {labels[z]} within bins\nn = {len(frame)}')
                note = 'Four equal-width bins on each axis; empty cells remain blank. Both panels use the same colour scale.'
            fig._dda_main_axes = (left,right)
            fig._dda_pairs = frame
            fig._dda_summary = pd.DataFrame(rows)
            fig._dda_trend_ci = pd.concat(bands, ignore_index=True) if bands else pd.DataFrame()
            fig._ylivertainen_legend = {'title': 'Trivariate distribution', 'plain': f'n = {len(frame)}', 'note': note}
            plt.close(fig)
        return fig
    def _categorical_distribution(self, dda, x, y, z, bins):
        from matplotlib.patches import Rectangle
        from statsmodels.stats.proportion import proportion_confint
        from heavy_machinery.design.general import (prettify_label, prettify_level)
        distribution, _, _, _ = dda._distribution_data(x,y,z,bins)
        frame = dda.df_dda[[x,y] + ([z] if z is not None else [])].dropna()
        axis_label = f"{prettify_label(z)} × {prettify_label(y)}" if z is not None else prettify_label(y)
        def subset(panel, group):
            mask = frame[y].eq(group)
            return mask & frame[z].eq(panel) if z is not None else mask
        levels = dda._levels(frame[x])
        # A binary plot shows True; multicategory plots show every level.
        shown = [True] if dda.schema[x].kind == 'binary' else levels
        combos = [(p,g) for p in (dda._levels(frame[z]) if z is not None else [None])
                  for g in dda._levels(frame[y]) if subset(p,g).any()]
        rows = []; cursor = 0; ticks = []; names = []; bar_notes = []
        with self.style_context():
            fig,(left,right) = plt.subplots(1,2,figsize=(max(10, len(combos)*1.3+4),4.2),
                                            layout='constrained',gridspec_kw={'wspace':.22})
            for i,(panel,group) in enumerate(combos):
                values = frame.loc[subset(panel,group),x]
                n = len(values); width = n/len(frame); bottom = 0
                prefix = f"{prettify_level(panel,column=z)}\n" if z is not None else ""
                names.append(f'{prefix}{prettify_level(group,column=y)}\nn={n}')
                ticks.append(cursor+width/2)
                for k,level in enumerate(levels):
                    count = int(values.eq(level).sum()); proportion = count/n
                    lo,hi = proportion_confint(count,n,method='wilson')
                    rows.append({'panel':panel,'group':group,'level':level,'count':count,'n':n,
                                 'proportion':proportion,'ci_low':lo,'ci_high':hi})
                    color = self.series_style(k)['color']
                    right.add_patch(Rectangle((cursor,bottom),width,proportion,facecolor=color))
                    if count:
                        text = right.text(cursor+width/2,bottom+proportion/2,
                                          f'{prettify_level(level,column=x)}\nn={count}',
                                          ha='center',va='center',fontsize=7)
                        text._dda_cell = (width,proportion)
                    bottom += proportion
                for k,level in enumerate(shown):
                    count = int(values.eq(level).sum()); proportion = count/n
                    lo,hi = proportion_confint(count,n,method='wilson')
                    pos = i+(k-(len(shown)-1)/2)*.8/len(shown)
                    color = self.series_style(levels.index(level) if level in levels else 0)['color']
                    left.bar(pos,proportion,width=.7/len(shown),color=color,
                             label=prettify_level(level,column=x) if i==0 else None)
                    left.errorbar(pos,proportion,yerr=np.maximum(0, [[proportion-lo],[hi-proportion]]),fmt='none',ecolor='black',capsize=3)
                    bar_notes.append(left.annotate(f'n={count}',(pos,hi),xytext=(0,5),textcoords='offset points',ha='center',fontsize=6))
                cursor += width
            left.set(xticks=range(len(combos)),xticklabels=names,ylim=(0,1.16),yticks=[0,.25,.5,.75,1],
                     ylabel=f'Proportion with {prettify_label(x)}' if dda.schema[x].kind == 'binary' else f'Proportion by {prettify_label(x)}',
                     title=f'Proportions · Wilson 95% CI\nn = {len(frame)}')
            left.legend(title=prettify_label(x), title_fontsize=6, fontsize=6)
            right.set(xticks=ticks,xticklabels=names,xlim=(0,1),ylim=(0,1),ylabel=f'{prettify_label(x)} · proportion within group',
                      title=f'Mosaic · area = number of observations\nn = {len(frame)}')
            for ax in (left,right):
                ax.set_xlabel(axis_label)
                ax.tick_params(axis='x',labelsize=6)
            right.set_xlabel(f'{axis_label} · width = group size')
            fig.draw_without_rendering()
            # Narrow mosaic columns: drop a colliding tick label onto the first lower row where it fits.
            rows_end = []; pad = None
            for tick, label in zip(right.xaxis.get_major_ticks(), right.get_xticklabels()):
                box = label.get_window_extent(); pad = pad or tick.get_pad()
                row = next((r for r, end in enumerate(rows_end) if box.x0 > end + 2), len(rows_end))
                rows_end[row:row+1] = [box.x1]
                tick.set_pad(pad + row*(box.height*72/fig.dpi + 2))
            if len(rows_end) > 1:
                fig.draw_without_rendering()
            # Bar counts that touch an earlier one move up a step until they are clear.
            placed = []
            for note in bar_notes:
                while any(note.get_window_extent().padded(2).overlaps(box) for box in placed):
                    note.xyann = (0, note.xyann[1] + 7)
                placed.append(note.get_window_extent())
            for text in right.texts:
                width,height = text._dda_cell
                for size in [7,6,5]:
                    text.set_fontsize(size)
                    box = text.get_window_extent()
                    # Keep at least 3 px clear of the cell edges, so thin cells never touch their neighbours.
                    if (box.width <= min(width*right.bbox.width*.88, width*right.bbox.width-6)
                            and box.height <= min(height*right.bbox.height*.85, height*right.bbox.height-6)):
                        break
                else:
                    text.set_text('')
            fig._dda_main_axes=(left,right)
            fig._dda_distribution=distribution
            fig._dda_summary=pd.DataFrame(rows)
            fig._ylivertainen_legend={'title':'Categorical distribution','plain':f'n = {len(frame)}',
                                 'note':'Wilson 95% CIs. Mosaic width is subgroup n / total n; height is within-subgroup proportion. Tiny-cell labels omitted.'}
            plt.close(fig)
        return fig
    @templated
    def plot_trivariate(self, dda, x, y, groupby, *, bins=15):
        """Grouped rainclouds, median intervals, and cumulative distributions."""
        from scipy.stats import gaussian_kde
        from statsmodels.stats.proportion import proportion_confint
        from heavy_machinery.design.general import (prettify_label, prettify_level)

        names = [x, y, groupby]
        if len(set(names)) != 3:
            raise ValueError("Choose different columns for x, y, and groupby")
        for name in names:
            if name not in dda.columns:
                raise ValueError(f"Column {name!r} is unavailable or excluded from DDA")
        if not isinstance(bins, int) or isinstance(bins, bool) or bins < 1:
            raise ValueError("bins must be a positive integer")
        numeric = [name for name in names if dda.schema[name].kind in {"continuous","count","timedelta"}]
        categorical = [name for name in names if dda.schema[name].kind in {"binary","nominal","ordinal"}]
        if len(numeric) == 3:
            return self._numeric_trivariate(dda, *numeric, grouped=False)
        if len(numeric) == 2 and len(categorical) == 1:
            return self._numeric_trivariate(dda, *numeric, categorical[0], grouped=True)
        if len(categorical) == 3:
            return self._categorical_distribution(dda, x, y, groupby, bins)
        if len(numeric) == 1 and len(categorical) == 2:
            x, y, groupby = numeric[0], *categorical

        distribution, _, _, _ = dda._distribution_data(x, y, groupby, bins)
        kind = dda.schema[x].kind
        if kind not in {"continuous", "count", "timedelta"}:
            return self._distribution_plot(dda, x, y=y, groupby=groupby, bins=bins)
        frame = dda.df_dda[[x, y, groupby]].dropna().copy()
        frame[x] = (frame[x].dt.total_seconds() / 86400 if kind == "timedelta"
                    else frame[x].astype(float))
        frame = frame.loc[np.isfinite(frame[x])]
        panels, groups = dda._levels(frame[groupby]), dda._levels(frame[y])
        label = prettify_label(x) + (" (days)" if kind == "timedelta" else "")
        minimum, maximum = frame[x].min(), frame[x].max()
        pad = max((maximum - minimum) * .05, abs(minimum) * .01, .01)
        limits = (minimum - pad, maximum + pad)
        rng, jitter = np.random.default_rng(42), np.random.default_rng(42)
        summaries, cumulative = [], []
        width = .8 / len(groups)
        with self.style_context():
            fig, (left, middle, right) = plt.subplots(
                1, 3, figsize=(max(12, 6 + len(panels) * len(groups)), 4.2),
                layout="constrained", gridspec_kw={"wspace": .22})
            for g, group in enumerate(groups):
                color = self.series_style(g)["color"]
                group_label = prettify_level(group, column=y)
                positions, medians = [], []
                for i, panel in enumerate(panels):
                    values = frame.loc[frame[groupby].eq(panel) & frame[y].eq(group), x].to_numpy()
                    pos = i + (g - (len(groups) - 1) / 2) * width
                    positions.append(pos)
                    if not len(values):
                        medians.append(np.nan)
                        continue
                    n, median = len(values), float(np.median(values))
                    medians.append(median)
                    low = high = np.nan
                    if n > 1:
                        # Bounded batches keep resampling memory independent of 2,000 draws.
                        boot = np.concatenate([np.median(rng.choice(values, (100, n)), axis=1)
                                               for _ in range(20)])
                        low, high = np.quantile(boot, [.025, .975])
                        middle.vlines(pos, low, high, color="black", linewidth=1)
                        middle.hlines([low, high], pos-width*.08, pos+width*.08, color="black", linewidth=1)
                    summaries.append({"panel": panel, "group": group, "n": n,
                                      "median": median, "ci_low": low, "ci_high": high})
                    if n > 1 and np.ptp(values) > 0:
                        grid = np.linspace(values.min(), values.max(), 160)
                        density = gaussian_kde(values)(grid)
                        cloud = left.fill_betweenx(grid, pos+width*.08,
                                                   pos+width*.08+width*.35*density/density.max(),
                                                   color=color, alpha=.3)
                        cloud.set_gid(f"raincloud:{panel}:{group}")
                    left.boxplot(values, positions=[pos], widths=width*.15, showfliers=False,
                                 patch_artist=True, manage_ticks=False,
                                 boxprops={"facecolor": "white", "edgecolor": "black"},
                                 medianprops={"color": "black"},
                                 whiskerprops={"color": "black"}, capprops={"color": "black"})
                    left.scatter(pos-width*.24+jitter.uniform(-width*.08, width*.08, n), values,
                                 s=8, color=color, alpha=.5, edgecolors="none")
                    left.text(pos, minimum-pad*1.35, f"n={n}", ha="center", va="top", fontsize=6)
                    middle.annotate(f"n={n}" + ("*" if n == 1 else ""),
                                    (pos, high if n > 1 else median), xytext=(0, 6),
                                    textcoords="offset points", ha="center", fontsize=6)
                    xx, counts = np.unique(values, return_counts=True)
                    counts = counts.cumsum()
                    proportions = counts / n
                    ci_low, ci_high = proportion_confint(counts, n, method="wilson")
                    cumulative.append(pd.DataFrame({"panel": panel, "group": group, "value": xx,
                                                    "count": counts, "denominator": n,
                                                    "proportion": proportions,
                                                    "ci_low": ci_low, "ci_high": ci_high}))
                    right.step(np.r_[limits[0], xx, limits[1]], np.r_[0, proportions, 1],
                               where="post", color=color, linestyle=self.DASHES[i % len(self.DASHES)],
                               label=f"{prettify_level(panel, column=groupby)} · {group_label} · n={n}")
                    right.fill_between(xx, ci_low, ci_high, step="post", color=color, alpha=.1)
                middle.plot(positions, medians, color=color, marker="o" if g % 2 == 0 else "s",
                            linestyle=self.DASHES[g % len(self.DASHES)], label=group_label)
                left.plot([], [], color=color, marker="o", linestyle="none", label=group_label)
            summary = pd.DataFrame(summaries)
            for ax in (left, middle):
                ax.set(xticks=range(len(panels)),
                       xticklabels=[prettify_level(v, column=groupby) for v in panels],
                       xlim=(-.6, len(panels)-.4), xlabel=prettify_label(groupby))
                ax.legend(title=prettify_label(y), title_fontsize=6, loc="upper right", fontsize=6)
            left.set(ylim=(minimum-pad*2.6, maximum+pad*2), ylabel=label,
                     title=f"Grouped rainclouds\nn = {len(frame)}")
            bounds = summary[["median", "ci_low", "ci_high"]].to_numpy()
            lower, upper = np.nanmin(bounds), np.nanmax(bounds)
            margin = max((upper-lower)*.3, abs(lower)*.03, .03)
            middle.set(ylim=(lower-margin*.5, upper+margin*1.8), ylabel=f"Median {label}",
                       title=f"Group medians · bootstrap 95% CI\nn = {len(frame)}")
            if summary.n.eq(1).any():
                middle.text(.02, .02, "* n=1: CI unavailable", transform=middle.transAxes, fontsize=6)
            right.set(xlim=limits, ylim=(-.025, 1.05), xlabel=label, ylabel="Cumulative proportion",
                      title=f"Cumulative curves · pointwise 95% CI\nn = {len(frame)}")
            right.legend(title=f"{prettify_label(groupby)} · {prettify_label(y)}", title_fontsize=6, loc="lower right", fontsize=6)
            fig._dda_distribution = distribution
            fig._dda_medians = summary
            fig._dda_cumulative = pd.concat(cumulative, ignore_index=True)
            fig._ylivertainen_legend = {
                "title": f"{label} by {prettify_label(y)} and {prettify_label(groupby)}",
                "plain": f"n = {len(frame)}",
                "note": "Densities stop at each subgroup's observed minimum and maximum. "
                        "Boxes show quartiles and 1.5-IQR whiskers. Median intervals use 2,000 "
                        "within-subgroup percentile bootstrap resamples (seed 42); no CI for n=1. "
                        "Cumulative bands are pointwise Wilson 95% CIs."}
            plt.close(fig)
        return fig
