"""Missingness figures — the one place this section's graphs are built.

Palette, fonts, words and number style come from the neuroradiology profile, ``design/neuroradiology.py``: a copy of general
sized for Springer Neuroradiology (84 or 174 mm wide, lettering 8–10 pt, panels a, b, c).
"""
from __future__ import annotations
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from heavy_machinery.design.style import templated
from heavy_machinery.design.neuroradiology import (
    ProfileStyle,
    prettify_label,
)


class MissingnessDesign(ProfileStyle):
    @templated
    def plot_missingness(self, missingness):
        """The missing-values bar chart and the pattern grid, from a ``YlivertainenMissingness``."""
        if missingness.bar_data is None or missingness.patterns_data is None:
            return self._nothing_missing(len(missingness.df_premissingness)), None
        return (self.missingness_bar(**missingness.bar_data),
                self.missingness_patterns(**missingness.patterns_data))

    def _nothing_missing(self, n):
        with self.style_context():
            fig, ax = plt.subplots(figsize=(3.6, 1.2))
            ax.text(.5, .5, f"No missing values (n = {n})", ha="center", va="center", transform=ax.transAxes)
            ax.set_axis_off()
            plt.close(fig)
            return fig

    def missingness_bar(self, rows, alone, shared):
        with self.style_context():
            fig, ax = plt.subplots(figsize=(7.2, max(3.4, len(rows) * .28)))
            ax.barh(rows["column"], shared, color=self.COLORS[1], label="Missing alongside another variable")
            ax.barh(rows["column"], alone, left=shared, color=self.COLORS[0], label="Only missing value for that patient")
            for i, (_, row) in enumerate(rows.iterrows()):  # counts in a column right of the plot, clear of the bars
                ax.text(1.01, i, f'{int(row["n missing"])} ({row["% missing"]:.1f}%)', va="center",
                        transform=ax.get_yaxis_transform(), clip_on=False)
            ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncols=2, borderaxespad=.3)  # above the bars
            ax.margins(x=.05)
            ax.invert_yaxis()
            ax.set_xlabel("Missing cells")
            fig.tight_layout()
            plt.close(fig)
            return fig
    def missingness_patterns(self, patterns, columns, counts):
        with self.style_context():
            fig, ax = plt.subplots(figsize=(7.2, max(3.4, len(patterns) * .2)))
            sns.heatmap(patterns[columns].astype(int), cmap=["#eeeeee", "#333333"], vmin=0, vmax=1,
                        cbar=False, linewidths=1, linecolor="white", ax=ax)
            ax.set_yticklabels(patterns["n_patients"], rotation=0)
            ax.set_ylabel("Patients")
            ax.set_xlabel("")
            right_ax = ax.twinx()
            right_ax.set_ylim(ax.get_ylim())
            right_ax.set_yticks(ax.get_yticks())
            right_ax.set_yticklabels(patterns["n_gaps"], rotation=0)
            right_ax.set_ylabel("Gaps")
            top_ax = ax.twiny()
            top_ax.set_xlim(ax.get_xlim())
            top_ax.set_xticks(ax.get_xticks())
            top_ax.set_xticklabels(counts)
            top_ax.set_xlabel("Missing cells")
            plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
            fig.tight_layout()
            plt.close(fig)
            return fig
    @templated
    def plot_mice_chains(self, mice):
        """MICE convergence: mean and variance of each imputed variable per chain, in grey."""
        chains = mice.chain_diagnostics()
        cells = mice.imputed_cells()
        # Yes/no findings with a handful of imputed cells only flip between two values;
        # their traces carry no convergence information, so they are named, not drawn.
        skipped = {c: len(v[1][0]) for c, v in cells.items() if _is_yes_no(v[0])}
        variables = [v for v in dict.fromkeys(chains.variable) if v not in skipped]
        n_chains = chains.imputation.nunique()
        with self.style_context():
            fig, axes = plt.subplots(max(1, len(variables)), 2, squeeze=False,
                                     figsize=(7.2, max(2.0, len(variables) * 1.35)), constrained_layout=True)
            for row, variable in enumerate(variables):
                for col, statistic in enumerate(("mean", "variance")):
                    ax = axes[row, col]
                    data = chains[(chains.variable == variable) & (chains.statistic == statistic)]
                    if data.value.notna().sum() == 0:
                        ax.text(.5, .5, "Not defined: a single imputed cell has no variance",
                                transform=ax.transAxes, ha="center", va="center", fontsize="small", color="#555555")
                        ax.set_xticks([]); ax.set_yticks([])
                    for _, chain in data.groupby("imputation"):
                        chain = chain.sort_values("iteration")
                        ax.plot(chain.iteration, chain.value, color="#7a7a7a", lw=.5, alpha=.7)
                    ax.set_title(f"{prettify_label(variable)}: {statistic}")
                    ax.set_ylabel(statistic)
                    ax.set_xlabel("Iteration" if row == len(variables) - 1 else "")
        title = "Convergence of the multiple imputation chains"
        legend = (f"Mean and variance of the imputed values of each of the {len(variables)} imputed measurements at "
                  f"every iteration, one grey line per chain ({n_chains} chains). Chains that overlap and show no "
                  "trend indicate convergence; variables with nothing to impute are not shown.")
        if skipped:
            listed = ", ".join(f"{prettify_label(c)} {n}" for c, n in skipped.items())
            legend += (f" The {len(skipped)} imputed yes/no findings had few missing values each ({listed}); "
                       "their traces only alternate between two values, were inspected, and are not shown.")
        plt.close(fig)
        return fig, title, legend

    @templated
    def plot_mice_imputed(self, mice):
        """Observed versus imputed values of each imputed variable, across the completed datasets."""
        cells = mice.imputed_cells()
        yes_no = {k: v for k, v in cells.items() if _is_yes_no(v[0])}
        numeric = {k: v for k, v in cells.items() if k not in yes_no and _is_number(v[0])}
        categories = [k for k in cells if k not in yes_no and k not in numeric]  # text levels: named in the legend
        n_sets = len(next(iter(cells.values()))[1]) if cells else 0
        panels = len(numeric) + (1 if yes_no else 0)
        rng = np.random.default_rng(20260801)
        with self.style_context():
            fig, axes = plt.subplots(1, max(1, panels), squeeze=False, figsize=(max(3.6, 2.4 * panels), 3.0),
                                     constrained_layout=True)
            axes = list(axes[0])
            for ax, (col, (observed, imputed)) in zip(axes, numeric.items()):
                ax.scatter(rng.uniform(-.25, .25, len(observed)), observed, s=4, color="#1a1a1a", lw=0, label="Observed")
                for k, values in enumerate(imputed, 1):
                    ax.scatter(k + rng.uniform(-.25, .25, len(values)), values, s=6, color="#8a8a8a", lw=0)
                ax.set_xticks([0, *range(5, n_sets + 1, 5)], ["Obs", *range(5, n_sets + 1, 5)])
                ax.set(xlabel="Imputed dataset", ylabel=prettify_label(col), xlim=(-.8, n_sets + .8))
                if min(observed, default=1) >= 0 and max(observed, default=0) > 50 * max(np.median(observed), 1e-9):
                    ax.set_yscale("symlog", linthresh=1)
                    ax.set_ylim(bottom=0)   # no negative values: no "−10⁰" tick
                    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))   # 1, 10, 100, not 10⁰
            if yes_no:
                ax = axes[-1]
                names = list(yes_no)
                for i, col in enumerate(names):
                    observed, imputed = yes_no[col]
                    ax.plot(np.mean(observed), i, "D", color="#1a1a1a", ms=5)
                    rates = [np.mean(v) for v in imputed if len(v)]
                    ax.plot(rates, [i + .15] * len(rates), "o", ls="none", color="#8a8a8a", ms=3, alpha=.7)
                ax.set_yticks(range(len(names)), [f"{prettify_label(c)} (n={len(yes_no[c][1][0])})" for c in names])
                ax.set(xlim=(0, 1), xlabel="Proportion positive")
                ax.invert_yaxis()
        title = "Observed and imputed values of the imputed variables"
        legend = (f"Each measurement panel shows the observed values (Obs, black) beside the values filled into the "
                  f"missing cells in each of the {n_sets} completed datasets (grey). The last panel compares the "
                  "observed proportion positive (black diamond) with the proportion among imputed cells in each "
                  "dataset (grey); n is the number of imputed cells. Imputed values should look like plausible "
                  "observed values.")
        if categories:
            legend += (" Imputed category variables are not shown: "
                       + ", ".join(prettify_label(c) for c in categories) + ".")
        plt.close(fig)
        return fig, title, legend


def _is_number(values) -> bool:
    """Every observed value reads as a number (a measurement, not a category level)."""
    try:
        [float(v) for v in values]
        return True
    except (TypeError, ValueError):
        return False


def _is_yes_no(values) -> bool:
    """A yes/no finding: every observed value is True/False (or 0/1)."""
    try:
        return len(values) > 0 and set(map(float, values)) <= {0.0, 1.0}
    except (TypeError, ValueError):  # text levels of a category column
        return False
