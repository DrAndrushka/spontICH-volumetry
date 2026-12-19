"""EDA figures — the one place this section's graphs are built.

Palette, fonts, words and number style come from the neuroradiology profile, ``design/neuroradiology.py``: a copy of general
sized for Springer Neuroradiology (84 or 174 mm wide, lettering 8–10 pt, panels a, b, c).
"""
from __future__ import annotations
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from heavy_machinery.design.style import templated
from heavy_machinery.design.neuroradiology import (
    ProfileStyle,
)


class EDADesign(ProfileStyle):
    @templated
    def plot_eda(self, eda, *, predictor):
        """Render one predictor's saved EDA comparison in a horizontal row."""
        from scipy.stats import gaussian_kde
        from matplotlib.ticker import FuncFormatter, MaxNLocator
        from heavy_machinery.design.neuroradiology import (prettify_label)
        import textwrap

        if predictor not in eda.results.get('predictor', pd.Series(dtype=str)).values:
            raise ValueError(f'{predictor}: run EDA with this predictor first')
        if len(getattr(eda, 'levels', None) or []) > 2:
            return self._plot_eda_ordinal(eda, predictor)
        row = eda.results.set_index('predictor').loc[predictor]
        data = eda.plot_data[predictor]
        numeric = row.table_kind == 'continuous'
        pair = data['pair']
        fmt = eda._display_number
        label = prettify_label(predictor) + (' (days)' if row.kind == 'timedelta' else '')
        target = prettify_label(eda.target)
        outcomes = [f'{target}: {eda._level_label(v)}' for v in (eda.negative_class, eda.positive_class)]
        colors = [self.series_style(i)['color'] for i in (1, 0)]
        wrap = lambda value: textwrap.fill(str(value), 22)   # sized for the journal's 174 mm
        probability_label = wrap(f'Proportion {target}: {eda._level_label(eda.positive_class)}')
        p_label = 'pHolm' if row.in_holm_family else 'p (unadjusted)'
        p_shown = fmt(row.p_holm if row.in_holm_family else row.p, p_value=True) or "unavailable"
        p_text = f'{p_label} {p_shown}' if p_shown[0] in '<>' else f'{p_label} = {p_shown}'  # p < 0.001, not p = < 0.001
        if numeric:
            p_text += ' (OR model)'
        elif row.kind in ('nominal', 'ordinal'):
            p_text += '\n' + wrap(row.comparison)

        def annotate(ax, text):   # a panel title: the profile's letter leads it, so the two never collide
            ax.set_title(text, fontsize=8)

        def bars(ax, counts, totals, labels, ylabel):
            from statsmodels.stats.proportion import proportion_confint
            for i, (k, n) in enumerate(zip(counts, totals)):
                if n:
                    p = k / n
                    lo, hi = proportion_confint(k, n, method='wilson')
                    ax.bar(i, p, width=.55, color=colors[i % 2])
                    ax.errorbar(i, p, yerr=[[max(0,p-lo)], [max(0,hi-p)]], fmt='none', color='black', capsize=3)
                    ax.text(i, hi+.04, f'n/N={int(k)}/{int(n)}', ha='center', fontsize=8)
                else:
                    ax.text(i, .1, 'Unavailable\nn/N=0/0', ha='center', fontsize=8)
            ax.set(xticks=range(len(labels)), xticklabels=[wrap(s) for s in labels],
                   ylabel=ylabel, ylim=(0, 1.18), xlim=(-.6, len(labels)-.4))
            ax.set_yticks([0,.25,.5,.75,1])

        def interval_panel(ax, keys, labels, log=False):
            finite_bounds = [1.]
            for i, key in enumerate(keys):
                value, lo, hi = [row.get(key+suffix, np.nan) for suffix in ('','_lo','_hi')]
                if np.isfinite(value) and (not log or value > 0):
                    ax.plot(value, i, 'o', color=colors[1])
                    if np.isfinite(lo) and np.isfinite(hi) and (not log or lo > 0):
                        ax.errorbar(value, i, xerr=[[max(0,value-lo)],[max(0,hi-value)]], fmt='none', color='black', capsize=3)
                        finite_bounds.extend([lo, hi])
                    finite_bounds.append(value)
                show = fmt if log else self.fmt_pct  # Se, Sp, PPV and NPV in %, as the table prints them
                text = f'{show(value)} ({show(lo)}–{show(hi)})' if np.isfinite(value) else 'Unavailable'
                if log and np.isfinite(value) and value <= 0:
                    text += ' · off log axis'
                ax.text(.98, i-.24, text, transform=ax.get_yaxis_transform(), ha='right', fontsize=8)
            ax.set(yticks=range(len(keys)), yticklabels=labels, ylim=(len(keys)-.5,-.65))
            if log:
                ax.set_xscale('log')
                ax.axvline(1, color='.45', linestyle='--', linewidth=.8)
                self._log_ticks(ax, min(finite_bounds)/1.5, max(finite_bounds)*1.5)   # plain numbers, not 4×10⁻¹
                ax.set(xlabel='Likelihood ratio · 95% CI', ylabel='Diagnostic evidence')
            else:
                ax.set(xlim=(0,1.03), xlabel='Estimate · 95% CI', ylabel='Diagnostic measure')
                ax.xaxis.set_major_formatter(mpl.ticker.PercentFormatter(1, decimals=0))

        groups = [f'{eda._level_label(v)}\nn={int(pair.y.eq(i).sum())}' for i, v in
                  enumerate((eda.negative_class, eda.positive_class))]
        # Drawn at the journal's 174 mm in the profile's own sizes: 3 panels in a row, or 2 × 2.
        with self.style_context(), mpl.rc_context({'lines.markersize': 4}):
            fig, axes = plt.subplots(1 if numeric else 2, 3 if numeric else 2, layout='constrained',
                                     figsize=(self.WIDTHS['double'], 2.6 if numeric else 4.6))
            axes = axes.ravel()
            for ax in axes:
                ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f'{x:g}'))
                ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f'{x:g}'))
            if numeric:
                left, middle, right = axes
                rng = np.random.default_rng(20260923)
                if row.kind == 'count':
                    self._eda_count_back_to_back(left, pair, data['medians'], colors, outcomes, label, wrap)
                for group in ((0,1) if row.kind != 'count' else ()):
                    values = pair.loc[pair.y.eq(group),'x'].to_numpy(dtype=float)
                    if not len(values):
                        continue
                    if row.kind != 'count' and len(values)>1 and np.ptp(values)>0:
                        grid = np.linspace(values.min(), values.max(), 200)
                        density = gaussian_kde(values)(grid)
                        left.fill_betweenx(grid, group, group+.3*density/density.max(), color=colors[group], alpha=.4)
                    left.scatter(group-rng.uniform(.04,.25,len(values)), values, s=9, color=colors[group], alpha=.65)
                    median, lo, hi = data['medians'][group]
                    left.errorbar(group, median, yerr=[[median-lo],[hi-median]], fmt='o', color='black', capsize=3)
                if row.kind != 'count':
                    left.set(xticks=[0,1],xticklabels=groups, xlabel=target, ylabel=label, xlim=(-.5,1.5))
                annotate(left,p_text)
                curve = data['probability']
                if not curve.empty:
                    middle.plot(curve.x,curve.probability,color=colors[1])
                    middle.fill_between(curve.x,curve.lower,curve.upper,color=colors[1],alpha=.22)
                else:
                    middle.text(.5,.5,'Model unavailable',ha='center',transform=middle.transAxes)
                for group in (0,1):
                    values=pair.loc[pair.y.eq(group),'x']
                    middle.plot(values,np.full(len(values),.02 if group==0 else .98),'|',color=colors[group],alpha=.45)
                middle.set(xlabel=label,ylabel='Estimated probability',ylim=(0,1))
                if row.kind=='count':middle.xaxis.set_major_locator(MaxNLocator(integer=True))
                annotate(middle,f'{target}: {eda._level_label(eda.positive_class)} · n={len(pair)}\nmodel scale: {row.transformation}')
                if data['roc'] is not None:
                    right.plot(*data['roc'],color=colors[0])
                else:
                    right.text(.5,.75,'ROC unavailable',ha='center',transform=right.transAxes)  # clear of the diagonal
                right.plot([0,1],[0,1],color='.65',linestyle='--',linewidth=.8)
                right.set(xlabel='False-positive rate',ylabel='Sensitivity',xlim=(0,1),ylim=(0,1.02))
                annotate(right,f'AUC {fmt(row.AUC) or "unavailable"} (95% CI {fmt(row.AUC_lo)}–{fmt(row.AUC_hi)})\n{row.auc_direction} · n={len(pair)}')
            else:
                left, comparison, diagnostic, lr = axes
                selected = eda._level_label(row.positive_class)
                if row.kind=='binary':
                    bars(left,[row.FP,row.TP],[row.n_negative,row.n_positive],[g.split('\n')[0] for g in groups],
                         wrap(f'Proportion {label}: {selected}'))
                    left.set_xlabel(target)
                else:
                    from statsmodels.stats.proportion import proportion_confint
                    levels = data['levels']
                    categories = data['categories']
                    for group in (0,1):
                        values=categories.loc[categories.y.eq(group),'x'];n=len(values)
                        counts=np.array([values.eq(level).sum() for level in levels])
                        positions=np.arange(len(levels))+(group-.5)*.34
                        if n:
                            proportions=counts/n;lo,hi=proportion_confint(counts,n,method='wilson')
                            left.bar(positions,proportions,width=.32,color=colors[group],label=wrap(outcomes[group])+f' · n={n}')
                            left.errorbar(positions,proportions,yerr=[np.maximum(0,proportions-lo),np.maximum(0,hi-proportions)],fmt='none',color='black',capsize=2)
                    left.set(xticks=range(len(levels)),xticklabels=[wrap(eda._level_label(v)) for v in levels],
                             xlabel=label,ylabel='Proportion within outcome group',ylim=(0,1.3))
                    left.set_yticks([0,.25,.5,.75,1]);left.legend(fontsize=8,loc='upper right')
                    if len(levels)>4:left.tick_params(axis='x',labelrotation=45)
                annotate(left,p_text)
                others = [v for v in data['levels'] if v != row.positive_class]
                other_label=eda._level_label(others[0]) if len(others)==1 else 'All other categories'
                bars(comparison,[row.FN,row.TP],[row.FN+row.TN,row.TP+row.FP],[other_label,selected],probability_label)
                comparison.set_xlabel(label);annotate(comparison,p_text)
                interval_panel(diagnostic,['sensitivity','specificity','PPV','NPV'],['Sensitivity','Specificity','PPV','NPV'])
                interval_panel(lr,['lr_pos','lr_neg'],['LR+','LR−'],log=True)
                for ax in (diagnostic,lr):annotate(ax,f'{label}: {selected} · n={int(row.n_used)}')
            fig._ylivertainen_legend={'title':f'{label} and {target}', 'plain':f'n={len(pair)} complete observations.',
                'note':'All 95% confidence intervals are unadjusted for multiple testing. '
                'pHolm is the table’s Holm-adjusted OR-model p-value; redundant predictors show raw p. '
                + ('Bars show the % of each outcome group at each value. ' if row.kind == 'count' else '')
                + ('Median intervals use 2,000 fixed-seed percentile bootstrap samples. Probability bands are pointwise model-based intervals; the model uses the table’s transformation. ROC direction and AUC CI match the table.' if numeric else 'Proportion and diagnostic probability intervals use Wilson intervals. LR intervals match the table; a zero count leaves OR and LR empty. The selected category is compared with all others; no overall category or ordinal-trend test is shown.')}
            plt.close(fig)
        return fig

    @staticmethod
    def _eda_count_back_to_back(ax, pair, medians, colors, outcomes, label, wrap):
        """Counts: % of each outcome group at every whole value, group 0 to the left and group 1 to the right.

        A dot strip piles tied whole values into solid rows, so the number at each value is unreadable.
        """
        from matplotlib.ticker import FuncFormatter, MaxNLocator
        widest = 0.
        for group, sign in ((0, -1), (1, 1)):
            values = pair.loc[pair.y.eq(group), 'x']
            if not len(values):
                continue
            share = values.value_counts(normalize=True)
            ax.barh(share.index.to_numpy(dtype=float), sign * share.to_numpy(), height=.8, color=colors[group])
            widest = max(widest, share.max())
            median, lo, hi = medians[group]
            ax.errorbar(sign * .02, median, yerr=[[median - lo], [hi - median]], fmt='D', color='white',
                        mec='black', ecolor='black', capsize=3, zorder=3)
            ax.annotate(wrap(outcomes[group]) + f'\nn={len(values)}', (0 if group == 0 else 1, 0), xycoords='axes fraction',
                        xytext=(0, -18), textcoords='offset points', ha='left' if group == 0 else 'right', va='top')
        span = widest * 1.15 or 1.
        low, high = pair.x.min(), pair.x.max()
        ax.axvline(0, color='black', linewidth=.6)
        ax.set(xlim=(-span, span), ylim=(low - .7, high + .7), ylabel=label, xlabel='% within group')
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f'{abs(x) * 100:g}%'))

    @templated
    def _plot_eda_ordinal(self, eda, predictor):
        """One predictor against an ordered target: every group side by side, and each split's yes/no view.

        Number: values per group (dots, density, median and IQR) · chance of each "that group or worse" step
        along the predictor · ROC per step. Yes/no sign: share with the sign per group · groups among patients
        with and without the sign · sensitivity, specificity, PPV, NPV and LR+ / LR− per split. The split
        numbers come from ``eda.splits`` (complete yes/no EDAs on the same patients).
        """
        import textwrap
        from scipy.stats import gaussian_kde
        from statsmodels.stats.proportion import proportion_confint
        from heavy_machinery.design.neuroradiology import prettify_label
        row = eda.results.set_index('predictor').loc[predictor]
        splits = [(sp['label'], sp['step'], sp['eda'].results.set_index('predictor').loc[predictor],
                   sp['eda'].plot_data.get(predictor)) for sp in eda.splits]
        steps = [sp for sp in splits if sp[1]]
        levels, fmt = eda.levels, eda._display_number
        label, target = prettify_label(predictor), prettify_label(eda.target)
        group_names = [f'{target}: {eda._level_label(v)}' for v in levels]
        colors = [self.series_style(i)['color'] for i in range(len(levels))]
        wrap = lambda value: textwrap.fill(str(value), 22)
        numeric = row.table_kind == 'continuous'
        p_label = 'pHolm' if row.in_holm_family else 'p (unadjusted)'
        p_text = f'{p_label} = {fmt(row.p_holm if row.in_holm_family else row.p, p_value=True) or "unavailable"} ({row.test})'
        frame = eda.df_preeda[[predictor, eda.target]].dropna()

        def annotate(ax, text):
            ax.text(.5, 1.02, text, transform=ax.transAxes, ha='center', va='bottom', fontsize=10)

        def intervals(ax, items, log=False):
            """items: (row label, value, lo, hi), drawn top to bottom."""
            bounds = [1.]
            for i, (name, value, lo, hi) in enumerate(items):
                if np.isfinite(value) and (not log or value > 0):
                    ax.plot(value, i, 'o', color=colors[-1])
                    if np.isfinite(lo) and np.isfinite(hi) and (not log or lo > 0):
                        ax.errorbar(value, i, xerr=[[max(0, value - lo)], [max(0, hi - value)]], fmt='none', color='black', capsize=3)
                        bounds += [lo, hi]
                    bounds.append(value)
                ax.text(.98, i - .28, f'{fmt(value)} ({fmt(lo)}–{fmt(hi)})' if np.isfinite(value) else 'Unavailable',
                        transform=ax.get_yaxis_transform(), ha='right', fontsize=8)
            ax.set(yticks=range(len(items)), yticklabels=[n for n, *_ in items], ylim=(len(items) - .5, -.65))
            if log:
                ax.set_xscale('log')
                ax.axvline(1, color='.45', linestyle='--', linewidth=.8)
                self._log_ticks(ax, min(bounds) / 1.5, max(bounds) * 1.5)   # plain numbers, no crowded minor labels
                ax.set_xlabel('Likelihood ratio · 95% CI')
            else:
                ax.set(xlim=(0, 1.03), xlabel='Estimate · 95% CI')

        with self.style_context(), mpl.rc_context({'font.size': 10, 'axes.labelsize': 10,
                                                    'xtick.labelsize': 9, 'ytick.labelsize': 9}):
            if numeric:
                fig, (groups, curves, roc) = plt.subplots(1, 3, figsize=(17, 5.2))
                rng = np.random.default_rng(20260923)
                x = pd.to_numeric(frame[predictor], errors='coerce')
                for i, level in enumerate(levels):
                    values = x[frame[eda.target].eq(level)].dropna().to_numpy(dtype=float)
                    if not len(values):
                        continue
                    if row.kind != 'count' and len(values) > 1 and np.ptp(values) > 0:
                        grid = np.linspace(values.min(), values.max(), 200)
                        density = gaussian_kde(values)(grid)
                        groups.fill_betweenx(grid, i, i + .3 * density / density.max(), color=colors[i], alpha=.4)
                    groups.scatter(i - rng.uniform(.04, .25, len(values)), values, s=9, color=colors[i], alpha=.65)
                    q1, median, q3 = np.quantile(values, [.25, .5, .75])
                    groups.errorbar(i, median, yerr=[[median - q1], [q3 - median]], fmt='o', color='black', capsize=3)
                groups.set(xticks=range(len(levels)), xlim=(-.5, len(levels) - .5), ylabel=label, xlabel='Outcome group',
                           xticklabels=[wrap(g) + f"\nn={int(row[f'n_{lv}'])}" for g, lv in zip(group_names, levels)])
                annotate(groups, p_text)
                for k, (name, _, _, data) in enumerate(steps):
                    curve = data['probability'] if data else pd.DataFrame()
                    if not curve.empty:
                        style = self.series_style(k)
                        curves.plot(curve.x, curve.probability, color=style['color'], linestyle=style['linestyle'], label=name)
                        curves.fill_between(curve.x, curve.lower, curve.upper, color=style['color'], alpha=.18)
                curves.set(xlabel=label, ylabel='Estimated probability', ylim=(0, 1))
                curves.legend(fontsize=8, loc='best')
                annotate(curves, f'One curve per step · n={len(frame)} · model scale: {row.transformation}')
                for k, (name, _, split_row, data) in enumerate(steps):
                    if data and data['roc'] is not None:
                        style = self.series_style(k)
                        roc.plot(*data['roc'], color=style['color'], linestyle=style['linestyle'],
                                 label=f"{name}: AUC {fmt(split_row.AUC)} ({fmt(split_row.AUC_lo)}–{fmt(split_row.AUC_hi)})")
                roc.plot([0, 1], [0, 1], color='.65', linestyle='--', linewidth=.8)
                roc.set(xlabel='False-positive rate', ylabel='Sensitivity', xlim=(0, 1), ylim=(0, 1.02),
                        xticks=[.2, .4, .6, .8, 1])   # the y axis already labels the 0.0 corner
                roc.legend(fontsize=8, loc='lower right')
                annotate(roc, f'ROC per step · n={len(frame)}')
            else:
                fig, (share, stacked, diagnostic, lr) = plt.subplots(1, 4, figsize=(26, max(5.2, .5 * 4 * len(splits) + 1.5)),
                                                                   gridspec_kw={'width_ratios': [1, .8, 1.2, 1.2]})
                selected = eda._level_label(row.positive_class)
                for i, (level, name) in enumerate(zip(levels, group_names)):
                    k, n = int(row[f'k_{level}']), int(row[f'n_{level}'])
                    if n:
                        lo, hi = proportion_confint(k, n, method='wilson')
                        share.bar(i, k / n, width=.55, color=colors[i])
                        share.errorbar(i, k / n, yerr=[[k / n - lo], [hi - k / n]], fmt='none', color='black', capsize=3)
                        share.text(i, hi + .04, f'{k}/{n}', ha='center', fontsize=9)
                share.set(xticks=range(len(levels)), xticklabels=[wrap(g) for g in group_names], ylim=(0, 1.18),
                          ylabel=wrap(f'Proportion {label}: {selected}'), xlabel='Outcome group')
                annotate(share, p_text)
                present = frame[predictor].eq(row.positive_class)
                for j, (has, name) in enumerate(((False, f'{label}: not {selected}'), (True, f'{label}: {selected}'))):
                    sub = frame.loc[present.eq(has), eda.target]
                    bottom = 0.
                    for i, level in enumerate(levels):
                        part = float(sub.eq(level).mean()) if len(sub) else 0.
                        stacked.bar(j, part, bottom=bottom, width=.55, color=colors[i],
                                    label=eda._level_label(level) if j == 0 else None)
                        if part > .06:
                            stacked.text(j, bottom + part / 2, f'{part:.0%}', ha='center', va='center', fontsize=9)
                        bottom += part
                stacked.set(xticks=[0, 1], xticklabels=[wrap(f'not {selected}') + f'\nn={int((~present).sum())}',
                                                        wrap(selected) + f'\nn={int(present.sum())}'],
                            ylim=(0, 1), ylabel=f'Share of each {target} group', xlabel=label)
                stacked.legend(fontsize=8, loc='upper left', bbox_to_anchor=(1.01, 1), title=target, title_fontsize=8)
                measures = [('sensitivity', 'Sens.'), ('specificity', 'Spec.'), ('PPV', 'PPV'), ('NPV', 'NPV')]
                intervals(diagnostic, [(f'{short}\n{name}', r[key], r[key + '_lo'], r[key + '_hi'])
                                       for name, _, r, _ in splits for key, short in measures])
                intervals(lr, [(f'{short}\n{name}', r[key], r[key + '_lo'], r[key + '_hi'])
                               for name, _, r, _ in splits for key, short in (('lr_pos', 'LR+'), ('lr_neg', 'LR−'))], log=True)
                annotate(diagnostic, f'{label}: {selected}, per split · n={len(frame)}')
                annotate(lr, f'{label}: {selected}, per split · n={len(frame)}')
            fig.subplots_adjust(left=.06, right=.99, bottom=.2, top=.88, wspace=.45 if numeric else 1.0)
            fig._ylivertainen_legend = {
                'title': f'{label} across the groups of {target}', 'plain': f'n={len(frame)} complete observations.',
                'note': ('Groups in their order (' + ' < '.join(map(eda._level_label, levels)) + '). '
                         + ('Black dot and bar: median and interquartile range. Curves and ROC: one per step (that group '
                            'or worse vs the groups below), each from its own yes/no model on the table’s scale.'
                            if numeric else
                            'Wilson 95% intervals for proportions and diagnostic measures; LR intervals match the LR '
                            'graph. Each split treats the first named groups as the outcome.')
                         + ' pHolm is the table’s group test (' + str(row.test) + '); intervals are unadjusted.')}
            plt.close(fig)
        return fig

    def _lr_rows(self, eda):
        """Binary/categorical predictors with usable LRs, their labels, p shown and Holm flag; plus those left out."""
        from heavy_machinery.design.neuroradiology import prettify_label
        keys = ['lr_pos', 'lr_pos_lo', 'lr_pos_hi', 'lr_neg', 'lr_neg_lo', 'lr_neg_hi']
        rows = eda.results.loc[eda.results.table_kind.isin(['binary', 'categorical'])]
        usable = rows[keys].apply(np.isfinite).all(axis=1)
        missing, rows = rows.loc[~usable, 'predictor'].tolist(), rows.loc[usable]
        labels = [prettify_label(r.predictor) + ('' if r.kind == 'binary' and r.positive_class is True
                  else f': {eda._level_label(r.positive_class)}') for r in rows.itertuples()]
        # One test per predictor (the EDA OR test), so both panels share it; redundant rows keep raw p.
        family = rows.in_holm_family.to_numpy(dtype=bool)
        p = np.where(family, rows.p_holm, rows.p).astype(float)
        p_text = [(eda._display_number(v, p_value=True) or 'NA') + ('' if f else '†') for v, f in zip(p, family)]
        return rows, labels, p < .05, p_text, family, missing

    @templated
    def plot_lr_forest(self, eda):
        """LR+ (A) and LR− (B) for every binary/categorical EDA predictor: (figure, title, legend).

        Ordered target with 3+ groups: one row of LR+ / LR− per split (each "that group or worse" step, then the
        first group vs the rest), the split named on its row; same predictors and tests as a yes/no target.
        """
        from heavy_machinery.design.neuroradiology import FIG_WIDTH_DOUBLE, prettify_label
        splits = getattr(eda, 'splits', None) if len(getattr(eda, 'levels', None) or []) > 2 else None
        panels = [(s['eda'], s['label']) for s in splits] if splits else [(eda, None)]
        prepared = [(sub, label, *self._lr_rows(sub)) for sub, label in panels]
        if all(rows.empty for _, _, rows, *_ in prepared):
            raise ValueError('No binary or categorical EDA predictor has likelihood ratios to plot')
        # LR+ above LR−, each the full 174 mm: side by side, names and value columns left the data a thin strip.
        height = min(9.1, sum(2 * max(1.8, .2 * len(rows) + .8) for _, _, rows, *_ in prepared))   # 9.1 in: the page's 234 mm
        with self.style_context():   # panel letters a, b come from the profile's template
            fig, axes = plt.subplots(2 * len(prepared), 1, squeeze=False, figsize=(FIG_WIDTH_DOUBLE, height),
                                     gridspec_kw={'height_ratios': [max(1, len(r)) for _, _, r, *_ in prepared
                                                                    for _ in range(2)]},
                                     layout='constrained')
            axes = axes.reshape(len(prepared), 2)
            for row_axes, (sub, label, rows, labels, significant, p_text, family, missing) in zip(axes, prepared):
                for ax, key, name, accent in ((row_axes[0], 'lr_pos', 'LR+', self.COLORS[0]),
                                              (row_axes[1], 'lr_neg', 'LR−', self.COLORS[1])):
                    if rows.empty:
                        ax.axis('off')
                        continue
                    est, lo, hi = (rows[key + s].to_numpy(dtype=float) for s in ('', '_lo', '_hi'))
                    self._forest_banded(ax, labels, est, lo, hi, significant, accent=accent,
                                        xlabel=f'{name} (95% CI)', value_header=f'{name} (95% CI)',
                                        p_text=p_text, p_header='pHolm')
                if label:   # short split label on the row, so each row says which outcome it is about
                    row_axes[0].text(.02, 1.02, label, transform=row_axes[0].transAxes, ha='left', va='bottom',
                                     fontstyle='italic')
            plt.close(fig)
        target = prettify_label(eda.target)
        title = f'Positive and negative likelihood ratios of each binary and categorical predictor for {target}'
        legend = ('a, LR+: how much a present sign raises the odds of the outcome. b, LR−: how much an absent sign '
                  'changes them. Each panel lists significant predictors first (pHolm < 0.05, shaded), then the rest; '
                  'within each group rows are sorted by that panel’s LR, descending. pHolm is the EDA OR test, '
                  'Holm adjusted across the predictor family; it is one test per predictor, so both '
                  'panels show the same value. Crude (unadjusted) LRs from complete cases per predictor; categorical '
                  'rows compare the named category with all others. Katz log 95% CIs; a predictor with a zero count has '
                  'no LR. 95% CIs are unadjusted for multiple testing.')
        if splits:
            pairs = [f"{a}–{b}" for a, b in zip('ACEGIKMOQSUWY', 'BDFHJLNPRTVXZ')]
            legend = (f'{target} has {len(eda.levels)} ordered groups, so each row treats one split as the yes/no '
                      'outcome (the first named groups = yes): ' + '; '.join(
                          f'{pair}, {label}' for pair, (_, label, *_) in zip(pairs, prepared)) + '. ' +
                      legend.replace('A, LR+', 'Left, LR+').replace('B, LR−', 'Right, LR−'))
        if not all(f.all() for *_, f, _ in prepared):
            legend += ' † Outside the Holm family (redundant predictor): raw p.'
        missing = sorted({m for *_, ms in prepared for m in ms})
        if missing:
            legend += ' Not shown, LR unavailable: ' + ', '.join(map(prettify_label, missing)) + '.'
        return fig, title, legend

    @templated
    def _association_rows(self, eda):
        """The association graph's rows, top first, its test count, and the predictors it cannot show.

        One builder for the graph and its table, so the two never disagree. Every predictor is one
        row and one test; a measurement on the scale ``models.py`` declares, named in brackets.
        Nothing is refitted.
        """
        res = eda.results
        if res.empty:
            raise ValueError('EDA has no results to plot: run eda.run() first')
        def p_text(value):
            return eda._display_number(value, p_value=True) or 'NA'
        blocks, missing, n_tests = [], [], 0
        for r in res.itertuples():
            family = bool(r.in_holm_family)
            label = eda._feature_label(r)
            label += '' if family else '†'
            if not np.isfinite(r.OR):
                missing.append(label)
                continue
            n_tests += family and np.isfinite(r.p)
            passed = bool((r.p_holm if family else r.p) < .05)
            blocks.append((0 if passed else 2, r.OR, [dict(label=label, est=r.OR, lo=r.OR_lo, hi=r.OR_hi, band=passed,
                filled=passed, texts=[self._forest_ci(r.OR, r.OR_lo, r.OR_hi), p_text(r.p),
                                      p_text(r.p_holm) if family else '–'])]))
        blocks.sort(key=lambda b: (b[0], -b[1]))
        return [row for _, _, block in blocks for row in block], n_tests, missing

    @templated
    def plot_association(self, eda):
        """Direction and size of every predictor's univariable association: (figure, title, legend).

        One banded forest of odds ratios, one row and one test per predictor; a measurement on its
        declared scale, named in brackets. A row is filled and banded when its Holm P < 0.05.
        Nothing is refitted.
        """
        from heavy_machinery.design.neuroradiology import FIG_WIDTH_DOUBLE, prettify_label
        rows, n_tests, missing = self._association_rows(eda)
        target = prettify_label(eda.target)
        with self.style_context():
            fig, ax = plt.subplots(figsize=(FIG_WIDTH_DOUBLE, max(2.4, .235 * len(rows) + .9)))
            self._forest_rows(ax, rows, [(1.02, 'OR (95% CI)'), (1.42, 'Raw P'), (1.68, 'Holm P')],
                              accent=self.COLORS[0], xlabel=f'Odds ratio for {target.lower()} (95% CI, log scale)')
            fig.subplots_adjust(left=.30, right=.62)
            plt.close(fig)
        title = f'Direction and size of each predictor’s association with {target.lower()}'
        legend = (f'Odds ratio with 95% CI from univariable logistic regression, log scale; above 1, '
                  f'{target.lower()} is more likely. Signs: present vs absent; a category: the named one vs all '
                  f'others. Measurements: one test each, on the scale named in brackets: per SD of the '
                  f'measured value, or on the log scale per doubling (of 1 + the value where the log is of '
                  f'1 + the value) or per the stated percentage change. Holm P corrects across all {n_tests} '
                  f'tests. Significant rows come first (Holm P < 0.05: filled and shaded), then the rest, '
                  f'each group by odds ratio, descending. 95% CIs are unadjusted for multiple testing.')
        if not eda.results.in_holm_family.all():
            legend += ' † Outside the Holm family (redundant predictor): raw P only.'
        if missing:
            legend += ' Not shown, no odds ratio: ' + ', '.join(missing) + '.'
        return fig, title, legend

    def table_association(self, eda):
        """The association graph as a table, row for row: predictor, OR (95% CI), raw P and Holm P.

        Same rows, labels and order as ``plot_association`` (a measurement's name line is blank);
        nothing is refitted.
        """
        rows, _, _ = self._association_rows(eda)
        return pd.DataFrame([[row['label'], *row['texts']] for row in rows],
                            columns=['Predictor', 'OR (95% CI)', 'Raw P', 'Holm P'])
