"""Inferential figures — the one place this section's graphs are built.

Palette, fonts, words and number style come from the neuroradiology profile, ``design/neuroradiology.py``: a copy of general
sized for Springer Neuroradiology (84 or 174 mm wide, lettering 8–10 pt, panels a, b, c).
"""
from __future__ import annotations
import re
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from heavy_machinery.design.style import templated
from heavy_machinery.design.neuroradiology import (
    ProfileStyle,
    FIG_WIDTH_MEDIUM,
    prettify_label,
    NS,
    NS_TEXT,
    OKABE,
    forest_row_order,
    set_figure_legend,
)


class InferentialDesign(ProfileStyle):
    @staticmethod
    def _forest_lr(labels, est, lo, hi, *, n_hg=None, n_g1=None, ref=1.0,
                  xlabel="Positive likelihood ratio (95% CI)", value_header="LR+ (95% CI)",
                  title=None, width=7.0, row_h=0.30, log=True, ax=None, ns=None,
                  order=None, open_marker=False, show_labels=True):
        """Forest plot for LR+ or OR. Rows whose CI crosses ``ref`` are drawn grey. All rows share one ranking by the estimate, descending."""
        from heavy_machinery.design.neuroradiology import (mpl, np, plt)
        del n_hg, n_g1
        order = (forest_row_order(est, lo, hi, ref=ref) if order is None
                 else np.asarray(order, dtype=int))
        labels = [labels[i] for i in order]
        est = np.asarray(est, dtype=float)[order]
        lo = np.asarray(lo, dtype=float)[order]
        hi = np.asarray(hi, dtype=float)[order]
        ns = None if ns is None else np.asarray(ns, dtype=bool)[order]
        k = len(labels)
        if ax is None:
            fig, ax = plt.subplots(figsize=(width, max(2.2, row_h * k + 1.0)))
        else:
            fig = ax.figure
        y = np.arange(k)[::-1]
        crosses = (lo <= ref) & (hi >= ref)
        if ns is not None:
            crosses = crosses | ns

        ms = mpl.rcParams["lines.markersize"]
        for i, yy in enumerate(y):
            c = NS if crosses[i] else ProfileStyle.COLORS[0]
            ax.plot([lo[i], hi[i]], [yy, yy], color=c, lw=1.1,
                    solid_capstyle="butt", zorder=2)
            if open_marker:
                ax.plot([est[i]], [yy], marker="s", ms=ms, mfc="white", mec=c,
                        mew=1.1, ls="none", zorder=3)
            else:
                ax.plot([est[i]], [yy], marker="s", ms=ms, color=c, zorder=3)
            if crosses[i]:
                ax.axhspan(yy - 0.5, yy + 0.5, color=OKABE["lightgrey"], alpha=0.35, zorder=0)

        ax.axvline(ref, color=OKABE["black"], lw=0.8, ls="--", zorder=1)
        if log:
            ax.set_xscale("log")
            ProfileStyle._log_ticks(ax, np.nanmin(np.r_[lo, ref]) / 1.3, np.nanmax(np.r_[hi, ref]) * 1.3)
        ax.set_yticks(y)
        ax.set_yticklabels(labels if show_labels else [""] * k)
        ax.set_ylim(-0.7, k - 0.3)
        ax.set_xlabel(xlabel)
        ax.tick_params(axis="y", length=0)

        for i, yy in enumerate(y):
            ax.text(1.02, yy, f"{est[i]:.2f} ({lo[i]:.2f}\u2013{hi[i]:.2f})",
                    transform=ax.get_yaxis_transform(), va="center", ha="left",
                    fontsize=mpl.rcParams["ytick.labelsize"],
                    color=NS_TEXT if crosses[i] else OKABE["black"], clip_on=False)
        ax.text(1.02, k - 0.15, value_header, transform=ax.get_yaxis_transform(),
                va="center", ha="left", fontweight="bold",
                fontsize=mpl.rcParams["ytick.labelsize"], clip_on=False)
        return fig, ax
    @templated
    def plot_model_overview(self, data, *, name, n_text=None):
        """Draw saved estimates and return external manuscript caption strings."""
        titles = {
            "model_comparison": "Model discrimination, prediction error, and calibration",
            "model_gain": "Gain in discrimination over individual predictors",
        }
        if name not in titles or data.empty:
            raise ValueError("Choose a nonempty model_comparison or model_gain overview.")
        if name == "model_gain":
            relevant = data.reindex(columns=["delta_own_corrected", "delta_ref_corrected"]).notna().any(axis=1)
            data = data.loc[relevant]
            if data.empty:
                raise ValueError("No model gain comparisons are available.")
        data = data.reset_index(drop=True)
        target = str(data.target.iloc[0])
        ordinal = "c_index_corrected" in data
        if ordinal and name == "model_comparison":
            titles[name] = "Model discrimination and calibration"
        title = f"{titles[name]} for {target}"
        slope_cols = sorted(c.removesuffix("_corrected") for c in data if c.startswith("calibration_slope_ge_")
                            and c.endswith("_corrected"))
        count = (1 + len(slope_cols) if ordinal else 3) if name == "model_comparison" else 2
        labels = [_overview_label(r.model_id, int(r.n_predictors)) for r in data.itertuples()]
        if name == "model_gain":
            labels = [label + (f"\nOwn best predictor: {_plain_name(r.best_own_single)}"
                               if pd.notna(getattr(r, "best_own_single", None)) else "")
                      for label, r in zip(labels, data.itertuples())]
            references = data["reference"].dropna() if "reference" in data else pd.Series(dtype=object)
            reference = _plain_name(references.iloc[0]) if len(references) else "the selected single predictor"
        y = np.arange(len(data))
        with self.style_context():
            fig, axes = plt.subplots(1, count, sharey=True, squeeze=False,
                                     figsize=(self.WIDTHS["double"], max(2.6, .30 * len(data) + 1.0)), layout="constrained")
            axes = axes[0]
            for ax in axes:
                for i, row in data.iterrows():
                    if row.group == "Published models, refitted":
                        ax.axhspan(i - .48, i + .48, color=self.ROLES[4], alpha=.15, zorder=0)
                ax.set_yticks(y, labels)
                ax.set_ylim(len(data) - .5, -.5)
                ax.grid(axis="x", alpha=.15)
                ax.set_axisbelow(True)
            if name == "model_gain":
                score = "C-index" if ordinal else "AUC"
                for ax, key, label in zip(axes, ("own", "ref"),
                                         (f"Versus the model’s own predictor\nwith the highest {score}",
                                          f"Versus {reference}\n(highest single-predictor\n{score} in this cohort)")):
                    for i, row in data.iterrows():
                        estimate = row.get(f"delta_{key}_corrected", np.nan)
                        if not pd.notna(estimate):
                            continue
                        low, high = (row.get(f"delta_{key}_ci_{bound}_corrected", np.nan) for bound in ("lo", "hi"))
                        if pd.notna(low) and pd.notna(high):
                            # Draw actual bounds; a valid interval need not contain its estimate.
                            ax.plot([low, high], [i, i], color=self._NONE, lw=1.2)
                            ax.plot([low, high], [i, i], "|", color=self._NONE, ms=6)
                        ax.plot(estimate, i, "o", color=self.COLORS[0 if key == "own" else 1], ms=6)
                    ax.axvline(0, color=NS_TEXT, ls="--", lw=.9)
                    ax.set(xlabel=f"Difference in\noptimism-corrected {score}", title=label)
            else:
                metrics = ([("c_index", "C-index", .5), *[(c, "Calibration slope ≥ " + c.removeprefix("calibration_slope_ge_"), 1.)
                                                           for c in slope_cols]] if ordinal else
                           [("auc", "AUC", .5), ("brier", "Brier score", None),
                            ("calibration_slope", "Calibration slope", 1.)])
                for ax, (metric, label, reference) in zip(axes, metrics):
                    a, c = data[f"{metric}_apparent"], data[f"{metric}_corrected"]
                    ax.hlines(y, a, c, color=NS_TEXT, lw=.8)
                    ax.plot(a, y, "o", mfc="white", mec=self.COLORS[1], ms=6, label="Apparent")
                    ax.plot(c, y, "s", color=self.COLORS[0], ms=5, label="Optimism corrected")
                    if reference is not None:
                        ax.axvline(reference, color=NS_TEXT, ls="--", lw=.9)
                    ax.set_xlabel(label)
                # a panel can hold points in all four corners: the key goes under the panels
                fig.legend(*axes[-1].get_legend_handles_labels(), loc="outside lower center", ncols=2, frameon=False)
            if ordinal and n_text:   # every panel shows n
                for ax in axes:
                    ax.set_title(f"{ax.get_title()}\n{n_text}" if ax.get_title() else n_text)
            from matplotlib.ticker import MaxNLocator
            for ax in axes:
                ax.xaxis.set_major_locator(MaxNLocator(nbins=5, prune="both"))
                ax.title.set_fontsize(plt.rcParams["axes.titlesize"])
        m = sorted(set(int(x) for x in data.imputations.dropna()))
        b = sorted(set(int(x) for x in data.bootstrap_resamples.dropna()))
        main = "C-index" if ordinal else "AUC"
        legend = (f"Models are ordered by unrounded optimism-corrected {main}. Brackets give the number of predictors; superscripts are reference numbers. "
                  "Shaded rows identify published models refitted in this cohort. "
                  f"Performance is averaged over {', '.join(map(str, m))} saved imputations; "
                  f"{', '.join(map(str, b)) if b else 'an unrecorded number of'} bootstrap resamples were requested per model. "
                  "The same patients and matched resamples are used across imputations. "
                  "Predictor selection is repeated during validation for data-selected models. "
                  "These estimates describe separately fitted imputation models. ")
        if "n" in data and data.n.notna().all() and data.n.nunique() == 1:
            legend += f"The analysis contains {int(data.n.iloc[0])} patients. "
        if name == "model_comparison":
            legend += ("Open circles show apparent performance and filled squares show corrected performance. " +
                       ("Higher C-index is better; calibration slope should be near 1. "
                        "Calibration slope is shown per step (that level or worse). "
                        "Dashed lines mark C-index 0.5 and calibration slope 1." if ordinal else
                        "Higher AUC and lower Brier score are better; calibration slope should be near 1. "
                        "Dashed lines mark AUC 0.5 and calibration slope 1."))
        else:
            refs = data.get("reference", pd.Series(dtype=str)).dropna().unique()
            legend += ("Panel A compares each combination with its own predictor with the highest AUC. "
                       "Panel B compares it with the single predictor with the highest AUC in this cohort" +
                       (f" ({', '.join(_plain_name(r) for r in refs)})" if len(refs) else "") +
                       ", whose selection is repeated in every bootstrap resample. "
                       "Positive differences favour the combination; the dashed line marks no gain. "
                       "Self-comparisons and inapplicable own-single comparisons are omitted. "
                       "Intervals are location-shifted bootstrap 95% CIs (Noma et al 2021): both models are refitted in every resample. ")
            legend += "Model-fit p-values in the separate supporting table do not test AUC gain."
        return fig, title, legend
    @staticmethod
    def _forest_plot(
        pooled: pd.DataFrame,
        target: str,
        *,
        model_id: str = "",
        style=None,
    ):
        """Rubin-pooled adjusted odds ratios for one model variant."""
        from heavy_machinery.inferential_multivariate import YlivertainenInferenceMultivariate
        from heavy_machinery.design.neuroradiology import FIG_WIDTH_MEDIUM
        plot_df = YlivertainenInferenceMultivariate._per_step(pooled.dropna(subset=["or"]))
        if plot_df.empty:
            return
        labels = [YlivertainenInferenceMultivariate._predictor_label(r, plots=style) for _, r in plot_df.iterrows()]
        if style is not None:
            # Banded look: CI excluding 1 marks a row significant; p is Rubin-pooled and unadjusted.
            est, lo, hi = (plot_df[c].to_numpy(dtype=float) for c in ("or", "or_ci_lo", "or_ci_hi"))
            fig, ax = plt.subplots(figsize=(FIG_WIDTH_MEDIUM, max(2.2, 0.30 * len(plot_df) + 1.0)))
            style._forest_banded(
                ax, labels, est, lo, hi, (lo > 1) | (hi < 1), accent=style.COLORS[0],
                xlabel="Adjusted odds ratio (95% CI)", value_header="OR (95% CI)",
                p_text=[style._format_display_value(v, p_value=True) or "NA" for v in plot_df["p"]],
                p_header="p", p_x=1.24)
            set_figure_legend(fig, plain=(
                f"One row per predictor: adjusted odds ratio of {_outcome(target, style)}. "
                "Shaded rows have a 95% CI that excludes 1 and come first; within each group, "
                "rows run by odds ratio, descending. p is Rubin-pooled and unadjusted."))
            plt.close(fig)
            return fig
        fig, ax = InferentialDesign._forest_lr(
            labels,
            plot_df["or"].to_numpy(dtype=float),
            plot_df["or_ci_lo"].to_numpy(dtype=float),
            plot_df["or_ci_hi"].to_numpy(dtype=float),
            ref=1.0,
            xlabel="Adjusted odds ratio (95% CI)",
            value_header="OR (95% CI)",
            width=FIG_WIDTH_MEDIUM,
        )
        del ax
        set_figure_legend(fig, plain=(
            f"One row per predictor. Squares right of the line raise the odds of {_outcome(target)}, "
            "left of it lower them — and if the bar touches the line, it may do nothing at all."))
        plt.close(fig)
        return fig
    # Performance figures for one model, drawn from the saved validation only.
    # Focus model cacao, other models warm grey, treat-all dark teal, chance/perfect line grey-brown, treat-none espresso.
    _INK, _OTHER, _DEFAULT, _CHANCE, _NONE = "#CFA94F", "#DAD4C6", "#4F7270", "#8C8273", "#7A6352"

    @staticmethod
    def _metric(validation, name, kind="optimism_corrected"):
        return next(m[kind] for m in validation["metrics"] if m["metric"] == name)

    @staticmethod
    def _mean_roc(validation, grid=np.linspace(0, 1, 201)):
        curves = validation["roc_curves"]["curves"]
        return grid, np.mean([np.interp(grid, c["fpr"], c["tpr"]) for c in curves], axis=0)

    @templated
    def plot_roc(self, inference, *, model_id, target=None):
        """ROC of one model in cacao over every other model in grey: (figure, title, legend).

        Ordinal target: one curve per step (that level or worse vs better) of the one model.
        """
        target, own, others = inference._validation_for(model_id, target)
        name = _model_name(model_id)
        if "levels" in own:
            return self._plot_roc_ordinal(own, name, target)
        with self.style_context():
            fig, ax = plt.subplots(figsize=(FIG_WIDTH_MEDIUM * .72, FIG_WIDTH_MEDIUM * .64))
            for other in others.values():
                ax.plot(*self._mean_roc(other), color=self._OTHER, lw=1)
            ax.plot([0, 1], [0, 1], color=self._CHANCE, lw=1, ls=":")
            ax.plot(*self._mean_roc(own), color=self._INK, lw=2.2)
            # The curves drawn are the apparent ROC, so the legend gives their apparent AUC; corrected in the caption.
            aucs = [self._metric(v, "AUC", "apparent") for v in others.values()]
            handles = [Line2D([], [], color=self._INK, lw=2.2,
                              label=f"{name}, AUC {self.fmt_est(self._metric(own, 'AUC', 'apparent'))}")]
            if aucs:
                handles.append(Line2D([], [], color=self._OTHER, lw=1,
                                      label=f"{len(aucs)} other models, AUC {self.fmt_ci(min(aucs), max(aucs))}"))
            handles.append(Line2D([], [], color=self._CHANCE, lw=1, ls=":", label=f"Chance, AUC {self.fmt_est(0.5)} (coin flip)"))
            ax.legend(handles=handles, loc="lower right", frameon=True, framealpha=.92, edgecolor="none")
            ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="1 − specificity", ylabel="Sensitivity")
            ax.set_aspect("equal")
        title = _plain(f"Discrimination of {name} among all refitted and selected models")
        legend = _plain(
            f"ROC curves for {_outcome(target, self)} in {own['n']} patients ({own['events']} with it), each averaged over "
            f"{own['imputations']} imputations. Thick line: {name}. Thin lines: the {len(others)} other models, for "
            f"comparison. Curves and their AUCs are apparent (the model scored on the patients it was fitted to); "
            f"optimism-corrected AUC of {name} ({own['bootstrap_resamples']} bootstrap resamples): "
            f"{self.fmt_est_ci(self._metric(own, 'AUC'), *own.get('auc_ci_corrected', [None, None]))}. Dotted "
            "diagonal: no discrimination (AUC 0.5), where a patient without the outcome is as likely to be ranked "
            "above one with it as the reverse; the further a curve bows above it, the better.")
        return fig, title, legend

    def _plot_roc_ordinal(self, own, name, target):
        grid = np.linspace(0, 1, 201)
        with self.style_context():
            fig, ax = plt.subplots(figsize=(FIG_WIDTH_MEDIUM * .72, FIG_WIDTH_MEDIUM * .64))
            ax.plot([0, 1], [0, 1], color=self._CHANCE, lw=1, ls=":")
            handles = []
            for step, ls in zip(own["roc_curves"]["steps"], ("-", "--", "-.", (0, (1, 1)))):
                tpr = np.mean([np.interp(grid, c["fpr"], c["tpr"]) for c in step["curves"]], axis=0)
                ax.plot(grid, tpr, color=self._INK, lw=2.2, ls=ls)
                auc = self._metric(own, f"AUC ≥ {step['level']}", "apparent")
                handles.append(Line2D([], [], color=self._INK, lw=2.2, ls=ls, label=f"≥ {step['level']}, AUC {auc:.3f}"))
            handles.append(Line2D([], [], color=self._CHANCE, lw=1, ls=":", label="Chance, AUC 0.5 (coin flip)"))
            ax.legend(handles=handles, loc="lower right", frameon=True, framealpha=.92, edgecolor="none")
            ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="1 − specificity", ylabel="Sensitivity", title=f"n={own['n']}")
            ax.set_aspect("equal")
        steps = ", ".join(f"≥ {s['level']}" for s in own["roc_curves"]["steps"])
        corrected = ", ".join(f"≥ {s['level']} {self._metric(own, 'AUC ≥ ' + s['level']):.3f}"
                              for s in own["roc_curves"]["steps"])
        title = _plain(f"Discrimination of {name} at each step of {target}")
        legend = _plain(
            f"ROC curves of one ordinal model in {own['n']} patients, one per step ({steps}: that level or worse "
            f"against the levels below), each averaged over {own['imputations']} imputations. Curves and their AUCs "
            f"are apparent; optimism corrected ({own['bootstrap_resamples']} bootstrap resamples): {corrected}; "
            f"the overall C-index is {self._metric(own, 'C-index'):.3f}. Dotted diagonal: no discrimination (AUC 0.5).")
        return fig, title, legend

    def _plot_calibration_ordinal(self, own, name, target):
        steps = own["calibration"]["steps"]
        top = max(.7, max(max(b["predicted"], b["observed"]) for s in steps for b in s["bins"]) + .05)
        with self.style_context():
            fig, axes = plt.subplots(1, len(steps), figsize=(FIG_WIDTH_MEDIUM * .5 * len(steps), FIG_WIDTH_MEDIUM * .5),
                                     sharey=True, squeeze=False, layout="constrained")
            for ax, step in zip(axes[0], steps):
                predicted = np.array([b["predicted"] for b in step["bins"]])
                observed = np.array([b["observed"] for b in step["bins"]])
                p = np.linspace(max(predicted.min(), 1e-3), min(predicted.max(), 1 - 1e-3), 200)
                recal = 1 / (1 + np.exp(-(step["intercept_corrected"] + step["slope_corrected"] * np.log(p / (1 - p)))))
                ax.plot([0, top], [0, top], color=self._CHANCE, lw=1, ls=":", label="Perfect")
                ax.plot(p, recal, color=self._INK, lw=2, ls="--", label="Corrected recalibration")
                ax.plot(predicted, observed, "o", ls="none", mfc="white", mec=self._INK, mew=1.5, ms=7,
                        label=f"Observed, {len(predicted)} equal-size risk groups")
                ax.set(xlim=(0, top), ylim=(0, top), title=f"≥ {step['level']} · slope {step['slope_corrected']:.2f} · n={own['n']}",
                       xlabel=f"Predicted probability of {step['level']} or worse")
                ax.set_aspect("equal")
            axes[0][0].set_ylabel("Observed proportion")
            # one key under the panels, as in the binary calibration: no empty corner fits it in every panel
            fig.legend(*axes[0][0].get_legend_handles_labels(), loc="outside lower center", ncols=3, frameon=False)
        detail = "; ".join(f"≥ {s['level']}: slope {s['slope_corrected']:.2f}, intercept {s['intercept_corrected']:.2f}"
                           for s in steps)
        title = _plain(f"Calibration of {name} at each step of {target}")
        legend = _plain(
            f"One panel per step: predicted probability of that level or worse against the observed proportion, in "
            f"{len(steps[0]['bins'])} equal-size risk groups ({own['n']} patients, averaged over {own['imputations']} "
            f"imputations). Dashed line: logistic recalibration per step with the optimism-corrected slope and "
            f"intercept ({own['bootstrap_resamples']} bootstrap resamples; {detail}); a line flatter than the diagonal "
            "means predictions are too extreme. Dotted line: perfect calibration.")
        return fig, title, legend

    def _plot_decision_curve_ordinal(self, own, others, name, target, max_threshold):
        steps = own["decision_curve"]["steps"]
        with self.style_context():
            fig, axes = plt.subplots(1, len(steps), figsize=(FIG_WIDTH_MEDIUM * .5 * len(steps), FIG_WIDTH_MEDIUM * .5),
                                     sharey=True, squeeze=False, layout="constrained")
            for k, (ax, d) in enumerate(zip(axes[0], steps)):
                t = np.asarray(d["thresholds"], float); nb = np.asarray(d["model"], float)
                treat_all = np.asarray(d["treat_all"], float); keep = t <= max_threshold
                for other in others.values():
                    od = other.get("decision_curve", {}).get("steps", [])
                    if k < len(od):
                        ot = np.asarray(od[k]["thresholds"], float)
                        ax.plot(ot[ot <= max_threshold], np.asarray(od[k]["model"], float)[ot <= max_threshold],
                                color=self._OTHER, lw=1)
                ax.axhline(0, color=self._INK, lw=1.2)
                shown = keep & (treat_all >= -.05)
                ax.plot(t[shown], treat_all[shown], color=self._DEFAULT, lw=1.6, ls="--")
                ax.plot(t[keep], nb[keep], color=self._INK, lw=2.2)
                ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0%}"))
                ax.set(xlim=(0, max_threshold), title=f"≥ {d['level']} · n={own['n']}", xlabel="Threshold probability")
            handles = [Line2D([], [], color=self._INK, lw=2.2, label=name)]
            if others:
                handles.append(Line2D([], [], color=self._OTHER, lw=1, label=f"{len(others)} other models"))
            handles += [Line2D([], [], color=self._DEFAULT, lw=1.6, ls="--", label="Treat all"),
                        Line2D([], [], color=self._INK, lw=1.2, label="Treat none")]
            top = max(max(max(d["model"][:int(round(max_threshold * 100))]), d["prevalence"]) for d in steps)
            axes[0][0].set(ylim=(-.05, top + .03), ylabel="Net benefit")        # shared y: room for every step
            fig.legend(handles=handles, loc="outside lower center", ncols=len(handles), frameon=False)  # clear of every panel
        prevalence = "; ".join(f"≥ {d['level']} {d['prevalence']:.1%}" for d in steps)
        title = _plain(f"Net benefit of {name} at each step of {_outcome(target, self)}")
        legend = _plain(
            f"One panel per step: acting when the predicted probability of that level or worse exceeds the threshold "
            f"({own['n']} patients; prevalence {prevalence}), apparent performance in the development sample, averaged "
            f"over {own['imputations']} imputations. Net benefit is true positives minus false positives weighted by "
            f"the threshold odds, per patient. Gray: the other models.")
        return fig, title, legend

    @templated
    def plot_sample_size(self, flow):
        """Riley's minimum sample size as a flowchart of meanings (``RileySampleSize.flow``): three worries, each
        priced in patients per parameter, the strictest setting the count: (figure, title, legend)."""
        from matplotlib.patches import FancyBboxPatch
        n, rows, p = flow["n"], flow["rows"], flow["max_parameters"]
        teal, rust, sand, blue, ink = self.COLORS[2], self.COLORS[4], self.COLORS[7], self.COLORS[5], self.COLORS[1]
        plural = lambda k: f"{k} parameter" + ("" if k == 1 else "s")
        def colour(key, row):   # the rule that decides a row: teal where it fits, rust where it does not
            return (teal if row["n"] <= n else rust) if row["decides"] == key else blue
        height = 530 + 76 * len(rows)   # the last box ends 20 above
        with self.style_context():
            fig, ax = plt.subplots(figsize=(FIG_WIDTH_MEDIUM, FIG_WIDTH_MEDIUM * height / 680))
            ax.set(xlim=(0, 680), ylim=(height, 0), xticks=[], yticks=[]); ax.set_axis_off()
            fig.subplots_adjust(0, 0, 1, 1)
            def box(x, y, w, h, title, *subs, edge=sand):
                ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=8", lw=.8,
                                            ec=edge, fc=edge + "40"))
                lines = [title, *subs]
                step = min(19, (h - 24) / max(len(lines) - 1, 1))   # three lines still clear a short box's edge
                for i, text in enumerate(lines):
                    ax.text(x + w / 2, y + h / 2 + (i - (len(lines) - 1) / 2) * step, text, ha="center", va="center",
                            fontsize=8 if i == 0 else 7, fontweight="bold" if i == 0 else "normal")
            def arrow(x, y0, y1):
                ax.annotate("", (x, y1), (x, y0), arrowprops=dict(arrowstyle="-|>", lw=.8, color=ink,
                                                                   shrinkA=0, shrinkB=0, mutation_scale=7))
            def bus(y, xs, top):
                for x in xs:
                    ax.plot([x, x], [top, y], color=ink, lw=.8)
                ax.plot([min(xs), max(xs)], [y, y], color=ink, lw=.8)
            cols = (130, 340, 550)
            box(140, 30, 400, 56, "Your study", f"{n} patients, {flow['events']} with the outcome ({flow['prevalence']:.1%})")
            arrow(340, 86, 104)
            box(140, 106, 400, 56, f"What a model with C {flow['c']:.2f} can do",
                f"explains about {flow['explained_share']:.0%} of what is explainable")
            bus(178, cols, 162)
            for x in cols:
                arrow(x, 178, 196)
            price = flow["per_parameter"]
            box(40, 198, 180, 56, "Worry 1: overfitting", "too extreme by ≤ 10%")
            box(250, 198, 180, 56, "Worry 2: flattery", "R² looks better by ≤ 0.05")
            box(460, 198, 180, 56, "Worry 3: base risk", f"{flow['prevalence']:.1%} known ± 5 points")
            for x in cols:
                arrow(x, 254, 272)
            box(40, 274, 180, 56, f"Price: {price['shrinkage']:.0f} patients", "per parameter")
            box(250, 274, 180, 56, f"Price: {price['optimism']:.0f} patients", "per parameter")
            box(460, 274, 180, 56, "Fixed floor", "parameters don't matter")
            for x in cols:
                arrow(x, 330, 348)
            y = 350
            for row in rows:
                for x0, key in ((40, "shrinkage"), (250, "optimism")):
                    strict = ": strictest" if row["decides"] == key else ""
                    box(x0, y, 180, 56, plural(row["parameters"]), f"need {row[key]} patients{strict}",
                        edge=colour(key, row))
                    if row is not rows[-1]:
                        arrow(x0 + 90, y + 56, y + 74)
                y += 76
            floor_edge = next((colour("intercept", r) for r in rows if r["decides"] == "intercept"), blue)
            box(460, 350, 180, 76 * len(rows) - 20, "Any model", f"needs {flow['floor']} patients",
                *(["strictest at " + str(r["parameters"]) for r in rows if r["decides"] == "intercept"][:1]), edge=floor_edge)
            y += -20
            bus(y + 16, cols, y)
            centres = (200, 480) if len(rows) == 2 else (340,)
            for xc, row in zip(centres, rows):
                arrow(xc, y + 16, y + 38)
                fits = row["n"] <= n
                box(xc - 120, y + 40, 240, 56, f"{plural(row['parameters'])}: need {row['n']}",
                    f"have {n}: " + ("all worries met" if fits else "too few"), edge=teal if fits else rust)
            arrow(centres[0], y + 96, y + 122)
            box(140, y + 124, 400, 56, f"Most your data support: {plural(p)}" if p else "Too few patients for any parameter",
                "the strictest worry sets the patient count", edge=teal if p else rust)
        title = _plain(f"Minimum sample size for a prediction model (Riley et al.): at most {plural(p)}")
        legend = _plain(
            f"{n} patients, {flow['events']} with the outcome; anticipated C {flow['c']:.2f} (Cox–Snell R² {flow['r2']:.3f}). "
            "Each worry about a small sample sets a minimum number of patients: overfitting (expected shrinkage at least "
            "0.9), a flattering R² (optimism in Nagelkerke R² at most 0.05) and the overall risk (within ± 0.05). The "
            "strictest one sets the count; each box says whether the patients available meet it. A categorical "
            "predictor with k levels counts k − 1 parameters.")
        return fig, title, legend

    @templated
    def plot_calibration(self, inference, *, model_id, target=None):
        """Smooth (lowess) calibration curve with its 95% band over the risk groups, and below it the spread of
        predicted risk by outcome (variant D, picked 2026-12-15): (figure, title, legend).

        Ordinal target: predicted vs observed share of patients at each level, slope in the legend.
        """
        target, own, _ = inference._validation_for(model_id, target)
        if "levels" in own:
            return self._plot_calibration_ordinal(own, _model_name(model_id), target)
        name, cal = _model_name(model_id), own["calibration"]
        smooth = cal.get("smooth")
        if not smooth:
            raise ValueError("No smooth calibration saved for this model: set RUN_INFERENCE = True and rerun.")
        bins = cal["bins"]
        predicted = np.array([b["predicted"] for b in bins]); observed = np.array([b["observed"] for b in bins])
        x = np.asarray(smooth["predicted"], dtype=float)
        curve, lo, hi = (np.asarray(smooth[k], dtype=float) for k in ("observed", "lo", "hi"))
        top = min(1., max(.7, float(np.nanmax(np.r_[predicted, observed, curve])) + .05))
        hist = smooth["histogram"]; edges = np.asarray(hist["edges"]); mids = (edges[:-1] + edges[1:]) / 2
        events, non_events = np.asarray(hist["events"], dtype=float), np.asarray(hist["non_events"], dtype=float)
        outcome = _outcome(target, self)
        summary = "Corrected " + ", ".join(f"{k} {self.fmt_est(smooth[k])}" for k in ("ICI", "E50", "E90"))
        with self.style_context():
            fig, (ax, hx) = plt.subplots(2, 1, figsize=(FIG_WIDTH_MEDIUM * .72, FIG_WIDTH_MEDIUM), sharex=True,
                                         height_ratios=[3, 1], layout="constrained")
            ax.plot([0, top], [0, top], color=self._CHANCE, lw=1, ls=":", label="Perfect")
            ax.fill_between(x, lo, hi, color=self._INK, alpha=.25, lw=0, label="95% CI")
            ax.plot(x, curve, color=self._INK, lw=2, label="Lowess, apparent")
            ax.plot(x, np.asarray(smooth["corrected"], dtype=float), color=self.COLORS[4], lw=1.4,
                    label="Lowess, corrected")
            # The one optimism-corrected element: the curve and the circles are apparent.
            p = np.linspace(predicted.min(), predicted.max(), 200)
            ax.plot(p, 1 / (1 + np.exp(-(cal["intercept_joint_corrected"] + cal["slope_corrected"] * np.log(p / (1 - p))))),
                    color=self._NONE, lw=1.2, ls="--", label=f"Recalibrated (slope {cal['slope_corrected']:.2f})")
            ax.plot(predicted, observed, "o", ls="none", mfc="white", mec=self._NONE, mew=1.3, ms=5,
                    label=f"{len(bins)} risk groups")
            ax.text(.03, .97, f"n = {own['n']} ({own['events']} with the outcome)\n{summary}", transform=ax.transAxes,
                    va="top", ha="left", fontsize=7)
            ax.set(xlim=(-.02, top + .02), ylim=(-.02, top + .02), ylabel="Observed proportion")
            width = float(edges[1] - edges[0])
            up = hx.bar(mids, events, width=width, color=self._DEFAULT)
            down = hx.bar(mids, -non_events, width=width, color=self.COLORS[3])
            hx.axhline(0, color=self._CHANCE, lw=.6)
            hx.yaxis.set_major_formatter(plt.FuncFormatter(lambda t, _: f"{abs(t):.0f}"))
            handles, labels = ax.get_legend_handles_labels()
            fig.legend(handles + [up, down], labels + [f"With the outcome (n = {round(events.sum())})",
                       f"Without it (n = {round(non_events.sum())})"], loc="outside lower center", ncols=2,
                       frameon=False, fontsize=7)   # one key under the figure: curves, band and bars fill the panels
            hx.set(ylabel="Patients", xlabel="Predicted probability of the outcome")
        title = _plain(f"Calibration of {name}")
        legend = _plain(
            f"Top: smooth calibration curve (lowess, span 2/3) of {name} with its 95% band, apparent (the model on the "
            f"{own['n']} patients it was fitted to, {own['events']} with {outcome}), averaged over {own['imputations']} "
            f"imputations; the band is the same model on {own['bootstrap_resamples']} bootstrap resamples. Thin line: the "
            f"optimism-corrected curve (apparent minus the bootstrap optimism, as rms::calibrate). Circles: observed "
            f"proportion in {len(bins)} equal-size risk groups. Dotted line: perfect calibration; a curve below it means "
            f"predicted risks are too high. ICI, E50 and E90: mean, median and 90th percentile of the gap between each "
            f"patient's predicted risk and the corrected curve. Bottom: predicted risks of patients with {outcome} (up) and without "
            f"it (down). Dashed line: logistic recalibration with the optimism-corrected slope ({cal['slope_corrected']:.2f}) and "
            f"intercept ({cal['intercept_joint_corrected']:.2f}), drawn over the range of the risk groups; flatter than the "
            "diagonal means predictions are too extreme.")
        return fig, title, legend

    @templated
    def plot_decision_curve(self, inference, *, model_id, target=None, max_threshold=.6):
        """Net benefit against both defaults, other models faded: (figure, title, legend)."""
        target, own, others = inference._validation_for(model_id, target)
        if "levels" in own:
            return self._plot_decision_curve_ordinal(own, others, _model_name(model_id), target, max_threshold)
        name, d = _model_name(model_id), own["decision_curve"]
        t = np.asarray(d["thresholds"], float); nb = np.asarray(d["model_corrected"], float); treat_all = np.asarray(d["treat_all"], float)
        keep = t <= max_threshold
        with self.style_context():
            fig, ax = plt.subplots(figsize=(FIG_WIDTH_MEDIUM * .82, FIG_WIDTH_MEDIUM * .6))
            for other in others.values():
                od = other["decision_curve"]; ot = np.asarray(od["thresholds"], float)
                ax.plot(ot[ot <= max_threshold], np.asarray(od["model_corrected"], float)[ot <= max_threshold], color=self._OTHER, lw=1)
            ax.axhline(0, color=self._NONE, lw=1.2)
            shown = keep & (treat_all >= -.05)
            ax.plot(t[shown], treat_all[shown], color=self._DEFAULT, lw=1.6, ls="--")
            ax.plot(t[keep], nb[keep], color=self._INK, lw=2.2)
            handles = [Line2D([], [], color=self._INK, lw=2.2, label=name)]
            if others:
                handles.append(Line2D([], [], color=self._OTHER, lw=1, label=f"{len(others)} other models"))
            handles += [Line2D([], [], color=self._DEFAULT, lw=1.6, ls="--", label="Treat all"),
                        Line2D([], [], color=self._NONE, lw=1.2, label="Treat none")]
            ax.legend(handles=handles, loc="upper right", bbox_to_anchor=(1, .93), frameon=True, framealpha=.92, edgecolor="none")
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0%}"))
            ax.set(xlim=(0, max_threshold), ylim=(-.05, max(float(nb[keep].max()), .3) + .02),
                   xlabel="Threshold probability", ylabel="Net benefit")
        title = _plain(f"Net benefit of {name} across decision thresholds")
        legend = _plain(
            f"Decision curve for {_outcome(target, self)} in {own['n']} patients (prevalence {d['prevalence']:.1%}), averaged "
            f"over {own['imputations']} imputations and corrected for optimism ({own['bootstrap_resamples']} bootstrap "
            "resamples). Net benefit is "
            "true positives minus false positives weighted by the threshold odds, per patient. Gray: the other "
            f"models, for comparison.")
        return fig, title, legend

    def _model_grid(self, n, ncols, height, *, sharey):
        nrows = -(-n // ncols)
        fig, axes = plt.subplots(nrows, ncols, figsize=(self.WIDTHS["double"], height * nrows), sharey=sharey,
                                 squeeze=False, layout="constrained")  # makes room for notes, label and key
        for ax in axes.flat[n:]:
            ax.set_axis_off()
        return fig, list(axes.flat[:n])

    @templated
    def plot_decision_curves(self, inference, *, target=None, max_threshold=.65):
        """One panel per model against its own best single predictor, optimism-corrected: (figure, title, legend)."""
        import matplotlib as mpl
        target, panels = inference._decision_curve_panels(target, max_threshold=max_threshold)
        latte, lake, sage, oat, mist, mauve, birch, espresso = self.ROLES
        dashed = (0, (5, 2.5))
        # "13–20%", not "13%–20%": four ranges then fit one line of a 58 mm panel
        runs = lambda found: ", ".join(self.fmt_pct(lo, 0) if lo == hi else f"{self.fmt_pct(lo, 0)[:-1]}\u2013{self.fmt_pct(hi, 0)}"
                                       for lo, hi in found) or "never"
        with self.style_context():
            small = mpl.rcParams["font.size"] * 0.85
            ncols = min(len(panels), 3)   # 58 mm a panel at 174 mm
            fig, axes = self._model_grid(len(panels), ncols, 2.2, sharey=True)   # four rows fit 234 mm
            for i, (ax, p) in enumerate(zip(axes, panels)):
                t = p["thresholds"]
                ax.axhline(0, color=NS, lw=0.8, zorder=1)
                ax.plot(t, p["treat_all"], color=lake, lw=1.0, ls="-.", zorder=2)   # not solid: same grey as the model in print
                ax.plot(t, p["single_curve"], color=sage, lw=2.0, ls=dashed, zorder=3)
                ax.plot(t, p["model"], color=espresso, lw=1.5, zorder=5)   # the model last, so nothing covers it
                ax.axvline(p["prevalence"], color=NS_TEXT, lw=0.7, ls=(0, (1, 2)), zorder=1)
                # At 58 mm a panel has no free corner: the predictor's name and both ranges go under it,
                # in points, so the notes clear the 8 pt tick labels at any panel height.
                # One line each, never wrapped: a name line, then its ranges in regular weight (narrower than bold).
                lines = (("all/none", espresso, "bold"), (runs(p["beats_defaults"]), espresso, "normal"),
                         (f"\u2013 \u2013 {_plain_name(p['single'])}", sage, "bold"), (runs(p["beats_single"]), sage, "normal"))
                for k, (words, colour, weight) in enumerate(lines):
                    ax.annotate(words, xy=(0, 0), xycoords="axes fraction", xytext=(0, -20 - k * self.LETTERING[0] * 1.3),
                                textcoords="offset points", color=colour, fontweight=weight, ha="left", va="top",
                                fontsize=small)
                ax.set_xlim(float(t.min()), float(t.max()))
                ax.set_ylim(-0.04, 0.24)
                ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0%}"))
                ax.set_title(_model_name(p["model_id"]))
                if i % ncols == 0:
                    ax.set_ylabel("Net benefit")
            fig.legend(handles=[Line2D([], [], color=espresso, lw=1.5, label="Model"),
                                Line2D([], [], color=sage, lw=2.0, ls=dashed, label="Its best single predictor"),
                                Line2D([], [], color=lake, lw=1.0, ls="-.", label="Treat all"),
                                Line2D([], [], color=NS, lw=0.8, label="Treat none"),
                                Line2D([], [], color=NS_TEXT, lw=0.7, ls=(0, (1, 2)), label="Cohort rate")],
                       loc="outside upper center", ncol=5, frameon=False)  # top: the axis label owns the bottom
            fig.supxlabel("Threshold probability",
                          fontsize=mpl.rcParams["axes.labelsize"])
        any_model = inference.validation_results[f"{target}/{panels[0]['model_id']}"] if panels else {}
        title = "Net benefit of each model against its own best single predictor, optimism-corrected"
        legend = _plain(
            f"One panel per model, best optimism-corrected AUC first, for {_outcome(target, self)} in {any_model.get('n')} "
            f"patients, averaged over {any_model.get('imputations')} imputations. Solid line, the model; dashed line, the "
            "single predictor of that model with the highest AUC, named under the panel; dash-dot line, treating everyone; the "
            "zero line, treating no one; vertical dotted line, the cohort's rate. Every curve is corrected for optimism "
            f"by the bootstrap ({any_model.get('bootstrap_resamples')} resamples). Under each panel, the risks at which the "
            "model gives more net benefit than both treating everyone and treating no one (all/none), then, after the "
            "predictor's name, the risks at which it also gives more than that predictor. Net benefit was computed at every whole percent of risk, so "
            "a range is the run of whole-percent steps at which the model was ahead: a single value means it was ahead at "
            "that step only, and two ranges mean it fell behind at the steps between them.")
        return fig, title, legend

    @templated
    def plot_risk_by(self, inference, column, *, label=None, target=None):
        """Each patient's predicted risk per group of ``column`` (e.g. WHO grade), one panel per model, best corrected
        AUC first; a bar marks each group's median: (figure, title, legend)."""
        import matplotlib as mpl
        target, groups, models, _ = inference._risk_groups(column, target)
        label = label or column.replace("_", " ")
        rng = np.random.default_rng(0)   # fixed jitter: the same figure on every run
        with self.style_context():
            ncols = min(len(models), 4)   # 43 mm a panel at 174 mm
            fig, axes = self._model_grid(len(models), ncols, 1.95, sharey=True)
            for i, (ax, (model_id, risks)) in enumerate(zip(axes, models.items())):
                for j, r in enumerate(risks):
                    ax.scatter(j + rng.uniform(-.18, .18, len(r)), r, s=6, color=self._INK, alpha=.6, lw=0, zorder=3)
                    if len(r):
                        ax.plot([j - .3, j + .3], [np.median(r)] * 2, color=self._NONE, lw=1.6)
                ax.set_xticks(range(len(groups)), [f"{level}\nn = {n}" for level, n in groups])
                ax.set(xlim=(-.6, len(groups) - .4), ylim=(0, 1))
                ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0%}"))
                ax.set_title(_model_name(model_id))
                if i % ncols == 0:
                    ax.set_ylabel("Predicted risk")
            fig.legend(handles=[Line2D([], [], color=self._INK, marker="o", ms=3, ls="none", label="One patient"),
                                Line2D([], [], color=self._NONE, lw=1.6, label="Group median")],
                       loc="outside upper center", ncol=2, frameon=False)
            fig.supxlabel(label, fontsize=mpl.rcParams["axes.labelsize"])
        n = sum(k for _, k in groups)
        title = f"Predicted risk of each model by {label}"
        legend = _plain(
            f"One panel per model, best optimism-corrected AUC first. Dots: each of {n} patients' predicted risk of "
            f"{_outcome(target, self)} from the model fitted on all patients, averaged over imputations, in each "
            f"{label} group (n under each); bar: the group median. Descriptive, no test.")
        return fig, title, legend

    @templated
    def plot_instability(self, inference, *, target=None):
        """Prediction instability (Riley & Collins 2023), one panel per model, best corrected AUC first: each
        patient's original risk against the 95% range of the bootstrap models' risks: (figure, title, legend)."""
        import matplotlib as mpl
        if target is None:
            target = inference._outcome()
        models = {k.split("/", 1)[1]: v for k, v in (inference.validation_results or {}).items()
                  if k.startswith(f"{target}/") and "/single:" not in k and v.get("instability")}
        if not models:
            raise ValueError("No instability saved yet: set RUN_INFERENCE = True in the 🎛️ run-settings cell.")
        ids = sorted(models, key=lambda m: -self._metric(models[m], "AUC"))
        with self.style_context():
            ncols = min(len(ids), 4)   # 43 mm a panel at 174 mm
            fig, axes = self._model_grid(len(ids), ncols, 1.95, sharey=True)
            for i, (ax, model_id) in enumerate(zip(axes, ids)):
                s = models[model_id]["instability"]
                x = np.asarray(s["original"])
                ax.vlines(x, s["lo"], s["hi"], color=self._INK, lw=.4, alpha=.6)
                ax.plot([0, 1], [0, 1], color=self._CHANCE, lw=1, ls=":")
                ax.set(xlim=(0, 1), ylim=(0, 1))
                ax.set_aspect("equal")
                ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0%}"))
                ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0%}"))
                # MAPE and n in the title: patient lines can reach any corner of the panel.
                ax.set_title(f"{_model_name(model_id)}\nMAPE {self.fmt_est(s['mape_mean'])}, n = {models[model_id]['n']}")
                if i % ncols == 0:
                    ax.set_ylabel("Risk from bootstrap models")
            fig.legend(handles=[Line2D([], [], color=self._INK, lw=1, label="95% range of the bootstrap models' risk, one line per patient"),
                                Line2D([], [], color=self._CHANCE, lw=1, ls=":", label="Same risk as the original model")],
                       loc="outside upper center", ncol=2, frameon=False)
            fig.supxlabel("Risk from the original model", fontsize=mpl.rcParams["axes.labelsize"])
        first = models[ids[0]]
        title = "Prediction instability of each model"
        legend = _plain(
            f"One panel per model, best optimism-corrected AUC first. Each vertical line is one of {first['n']} patients: "
            f"their predicted risk of {_outcome(target, self)} from the model fitted on all patients (x) and the 2.5th–97.5th "
            f"percentile of the risks from the models refitted in {first['bootstrap_resamples']} bootstrap resamples (y), "
            f"averaged over {first['imputations']} imputations (Riley and Collins 2023). MAPE: mean absolute prediction "
            "error, the average distance between a patient's bootstrap risks and their original risk; longer lines and a "
            "larger MAPE mean a less stable model. Dotted line: identical risk.")
        return fig, title, legend

    @templated
    def plot_calibrations(self, inference, *, target=None):
        """One calibration panel per model, best corrected AUC first: (figure, title, legend)."""
        import matplotlib as mpl
        if not inference.validation_results:
            raise ValueError("No validation results yet; call inference.load() (or inference.run()) first.")
        if target is None:
            target = inference._outcome()
        models = {k.split("/", 1)[1]: v for k, v in inference.validation_results.items()
                  if k.startswith(f"{target}/") and "/single:" not in k}
        ids = sorted(models, key=lambda m: -self._metric(models[m], "AUC"))
        top = max(.7, max(max(b["predicted"], b["observed"]) for m in ids for b in models[m]["calibration"]["bins"]) + .05)
        with self.style_context():
            small = mpl.rcParams["font.size"] * 0.85
            ncols = min(len(ids), 4)   # 43 mm a panel at 174 mm
            fig, axes = self._model_grid(len(ids), ncols, 1.95, sharey=True)
            for i, (ax, model_id) in enumerate(zip(axes, ids)):
                cal = models[model_id]["calibration"]
                predicted = np.array([b["predicted"] for b in cal["bins"]]); observed = np.array([b["observed"] for b in cal["bins"]])
                p = np.linspace(predicted.min(), predicted.max(), 200)
                recal = 1 / (1 + np.exp(-(cal["intercept_joint_corrected"] + cal["slope_corrected"] * np.log(p / (1 - p)))))
                ax.plot([0, top], [0, top], color=self._CHANCE, lw=1, ls=":")
                ax.plot(p, recal, color=self._INK, lw=1.6, ls="--")
                ax.plot(predicted, observed, "o", ls="none", mfc="white", mec=self._NONE, mew=1.2, ms=5)
                ax.text(0.05, 0.95, f"Slope {cal['slope_corrected']:.2f}", transform=ax.transAxes, ha="left", va="top", fontsize=small)
                ax.set(xlim=(0, top), ylim=(0, top))
                ax.set_aspect("equal")
                ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0%}"))
                ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0%}"))
                ax.set_title(_model_name(model_id))
                if i % ncols == 0:
                    ax.set_ylabel("Observed proportion")
            fig.legend(handles=[Line2D([], [], color=self._NONE, marker="o", mfc="white", mew=1.2, ms=5, ls="none", label="Observed, equal-size risk groups"),
                                Line2D([], [], color=self._INK, lw=1.6, ls="--", label="Optimism-corrected recalibration"),
                                Line2D([], [], color=self._CHANCE, lw=1, ls=":", label="Perfect")],
                       loc="outside upper center", ncol=3, frameon=False)  # top: the axis label owns the bottom
            fig.supxlabel("Predicted probability of the outcome", fontsize=mpl.rcParams["axes.labelsize"])
        first = models[ids[0]]
        title = "Calibration of each model after optimism correction"
        legend = _plain(
            f"One panel per model, best optimism-corrected AUC first. Circles: observed proportion with {_outcome(target, self)} "
            f"in {len(first['calibration']['bins'])} equal-size risk groups ({first['n']} patients, {first['events']} with the "
            f"outcome), averaged over {first['imputations']} imputations. Dashed line: logistic recalibration with the "
            f"optimism-corrected slope, printed in each panel, and intercept from {first['bootstrap_resamples']} bootstrap "
            "resamples, drawn over the range of predicted risks; a line flatter than the diagonal means predictions are "
            "too extreme. Dotted line: perfect calibration.")
        return fig, title, legend

    @templated
    def plot_model(self, inference, *, model_id, target=None):
        """One model's forest plot, from the results ``inference.load()`` verified."""
        target, _ = inference._model_rows(model_id, target)
        return self.plot_inferential(inference.results, target=target, model_id=model_id)

    @templated
    def plot_overview(self, inference, name, *, target=None):
        """Comparison or gain overview across models: (figure, title, legend)."""
        inference._overview_table(name, target)  # validates the request before drawing
        data = inference._overview_frame(target)
        ns = sorted({(inference.validation_results.get(f"{t}/{m}") or {}).get("n") for t, m in zip(data.target, data.model_id)} - {None})
        n_text = (f"n={ns[0]}" if len(ns) == 1 else f"n={ns[0]}–{ns[-1]}") if ns else None
        return self.plot_model_overview(data, name=name, n_text=n_text)

    @templated
    def plot_inferential(self, results, *, target, model_id=""):
        selected = results.loc[results.target.eq(target)]
        if "model_id" in selected:
            selected = selected.loc[selected.model_id.eq(model_id)]
        with self.style_context():
            return self._forest_plot(selected, target, model_id=model_id, style=self)










# ---------------------------------------------------------------------------
# Model-performance figures from a validation artifact (formerly performance_plots.py).
#
# Model-performance figures rendered from a validation artifact.
#
# One implementation shared by the HTML report, the SVG exports under
# ``OUTPUT_THAT_WORKS/inferential/figures/``, so a ROC curve
# looks the same wherever it appears.
#
# Every figure here is drawn from the *development sample*, which is optimistic by
# construction. Each one says so, and quotes the optimism-corrected statistic
# next to the apparent one rather than showing the apparent value alone.
#
# Three per-model figures answer three different questions:
#
# - ROC — can the model rank patients? (discrimination)
# - Calibration — is a stated 30% risk really 30%? (accuracy of the number)
# - Decision curve — is acting on it better than treating all or treating none?
#
# plus one across-model figure that ranks the variants side by side.
# ---------------------------------------------------------------------------




import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter



# The literature models' citations and their reference numbers in our paper,
# declared on each LITERATURE_MODEL_VARIANTS block in library_of_stones/models.py.
def _published_models() -> dict[str, dict]:
    from library_of_stones import models
    return {v["id"]: v for v in models.LITERATURE_MODEL_VARIANTS if v.get("citation")}

# Apparent (in-sample) vs optimism-corrected, used consistently everywhere.
# Nothing here is distinguished by hue: filled/hollow and shade carry the
# meaning, so the figure survives greyscale printing and colour blindness.






# ---------------------------------------------------------------------------
# Per-model figures
# ---------------------------------------------------------------------------







# ---------------------------------------------------------------------------
# Across-model comparison
# ---------------------------------------------------------------------------

# (metric name in the validation table, axis label, reference line, better direction)


# What each dashed line marks, spelled out for the footnote rather than
# crammed into a legend entry.


# The outcome in print is generic ("the outcome") plus the target's own label, so no study wording is declared.
def _outcome(target, style=None) -> str:
    """``the outcome (High grade)``."""
    return f"the outcome ({(style or _general_plots_style()).prettify_label(str(target))})"


def _general_plots_style():
    from heavy_machinery.design.style import YlivertainenPlotStyle
    return YlivertainenPlotStyle(profile="neuroradiology")




# ---------------------------------------------------------------------------
# All variants against the single best variable
# ---------------------------------------------------------------------------



def _surname(person: str) -> str:
    """``De la Garza Ramos R`` -> ``De la Garza Ramos``: drop trailing initials."""
    return re.sub(r"\s+[A-Z]{1,3}$", "", str(person).strip())


def _author_short(citation: str) -> str | None:
    """How the running text names a paper (AMA style): ``Spille et al``.

    AMA names one author, two joined by "and", and three
    or more as the first plus "et al" with no comma before it. There is no year:
    the superscript reference number is the citation. Derived from the stored
    citation rather than stored a second time, so correcting a citation cannot
    leave a stale label behind it.
    """
    head = str(citation or "").split(". ")[0].strip()
    if not head:
        return None
    if "et al" in head:
        return f"{_surname(head.split(',')[0])} et al"
    names = [_surname(part) for part in head.split(",") if part.strip()]
    if not names:
        return None
    if len(names) == 1:
        return names[0]
    if len(names) == 2:
        return f"{names[0]} and {names[1]}"
    return f"{names[0]} et al"


def _citation_label(model_id: str, published: dict[str, dict]) -> str | None:
    """``Spille et al$^{7}$`` — the name, then the reference number in superscript.

    Mathtext rather than the Unicode superscript characters: Arial carries only
    U+00B9/B2/B3, so "et al\u2077" prints a tofu box where the 7 should be.
    ``design/style.py`` points mathtext at the body font, so the digits come out
    in the same face as the name beside them.
    """
    entry = published.get(str(model_id))
    if not entry:
        return None
    name = _author_short(entry.get("citation", ""))
    if not name:
        return None
    number = entry.get("ReferenceNumInOurPaper")
    if number is None:
        return name
    return f"{name}$^{{{int(number)}}}$"


_SUPERSCRIPT = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")


def _plain(text: str) -> str:
    """Title/legend text for outside the image: mathtext superscripts become Unicode (et al¹⁰)."""
    return re.sub(r"\$\^\{(\d+)\}\$", lambda m: m.group(1).translate(_SUPERSCRIPT), text)


def _wrapped(text: str, width: int) -> str:
    """A list of ranges broken over lines at its commas."""
    import textwrap
    return "\n".join(textwrap.wrap(text, width))


def _model_name(model_id: str) -> str:
    """How a model is named inside a figure: cited if published, else its readable id."""
    return _citation_label(model_id, _published_models()) or str(model_id).replace("_", " ").capitalize()


def _plain_name(column: str) -> str:
    """A predictor name for running text: ``volume_ge36`` → "volume ≥36 cm³".

    The label map's unit in brackets is dropped, or moved after a threshold, and the first
    letter is lowered unless it starts an acronym (ADC, DWI).
    """
    label = prettify_label(column)
    threshold = re.fullmatch(r"(.+?) \((.+?)\) ([≥≤<>=]) ?(\S+)", label)
    label = (f"{threshold[1]} {threshold[3]}{threshold[4]} {threshold[2]}" if threshold
             else re.sub(r"\s*\([^)]*\)$", "", label))
    return label[0].lower() + label[1:] if len(label) > 1 and label[1].islower() else label


def _overview_label(model_id: str, n_predictors: int) -> str:
    """Row label in the comparison and gain overviews.

    A published model is named as cited (``Funari et al$^{10}$ [3]``); another is its
    readable id with its predictor count, except the selected ``top_*`` models, whose
    name already says how many predictors they hold.
    """
    cited = _citation_label(model_id, _published_models())
    if cited:
        return f"{cited} [{n_predictors}]"
    readable = str(model_id).replace("_", " ").capitalize()
    return readable if str(model_id).startswith("top_") else f"{readable} [{n_predictors}]"







# 174 mm — the journal's double-column measure, and the width the figures
# reworked for submission are drawn at. Deliberately local to these two plates
# rather than pushed into ``plot_style.FIG_WIDTH_DOUBLE`` (7.2 in = 183 mm),
# which every already-exported figure is built on: moving that constant would
# silently redraw all of them.












