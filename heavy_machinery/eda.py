"""Single-target EDA: three tables and reusable predictor-specific plot data.

Predictors come from models.EDA_PREDICTORS. Nothing is written to disk; the tables live in the workspace.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence


import re
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from library_of_stones import settings as study_settings

_PRESENT_VALUES = {True, 1, 1.0, "True", "true", "1", "yes", "Yes", "Y", "y"}
_Z95 = 1.959963984540054  # probability-band interval; the OR intervals use 1.96


_REDUNDANT_UNSET = object()


class YlivertainenEDA:
    def __init__(self, cleaning, *, target, positive_class, plots=None):
        # The design profile writes the table words and numbers; general by default.
        if plots is None:
            from heavy_machinery.design import YlivertainenPlotStyle
            plots = YlivertainenPlotStyle(profile="general")
        self.plots = plots
        self.df_preeda = cleaning.df_postderivation.copy()
        self.schema = dict(cleaning.schema_derived)
        self.derivation_log = getattr(cleaning, "derivation_log", None)
        from heavy_machinery.cleaning import require_supported_target
        require_supported_target(self.df_preeda[target], target, self.schema.get(target))
        self.target = target
        self.positive_class = positive_class
        self.results = pd.DataFrame()
        self.raw_tables = {}
        self.continuous = pd.DataFrame()
        self.binary = pd.DataFrame()
        self.categorical = pd.DataFrame()


    @staticmethod
    def _apply_holm(out: pd.DataFrame, *, holm_family: Sequence[str]) -> pd.DataFrame:
        """Holm within one explicitly selected family per outcome.

        One test per predictor (``p``). A measurement counts once, on the scale ``models.py``
        declares; its other scale is shown aside (``scale_table``) and never enters the family.
        """
        from heavy_machinery.inferential_multivariate import ModelComparison
        out = out.copy()
        out["in_holm_family"] = out["predictor"].isin(set(holm_family))
        out["p_holm"] = np.nan
        for target in out["target"].unique():
            rows = out.index[out["target"].eq(target) & out["in_holm_family"]]
            empty = [str(out.at[i, "predictor"]) for i in rows if pd.isna(out.at[i, "p"])]
            if empty:
                # holm() leaves a missing P out of m, which makes every other Holm P smaller: say so.
                print(f"⚠️ Holm family of {target}: no P for {', '.join(empty)}, so m = "
                      f"{len(rows) - len(empty)} instead of {len(rows)}; every other Holm P is smaller.")
            if len(rows):
                out.loc[rows, "p_holm"] = ModelComparison.holm(out.loc[rows, "p"].reset_index(drop=True)).to_numpy()
        return out


    @staticmethod
    def _encode_binary_target(y: pd.Series, positive_class) -> pd.Series:
        """Map a binary target to {0,1} with `positive_class` -> 1. Returns float dtype with NaN preserved."""
        return pd.Series(np.where(y.isna(), np.nan, (y == positive_class).astype(float)), index=y.index)


    @staticmethod
    def _exact_or(tp: int, fp: int, fn: int, tn: int) -> tuple[float, tuple[float, float], float]:
        """Conditional (exact) OR, its exact 95% CI and the matching Fisher's exact P.

        P is the central two-sided Fisher P (twice the smaller one-sided P, at most 1),
        the test the exact CI inverts, so P < 0.05 exactly when the CI excludes 1.
        """
        from scipy.stats import fisher_exact
        from scipy.stats.contingency import odds_ratio
        table = [[int(tp), int(fp)], [int(fn), int(tn)]]
        exact = odds_ratio(table, kind="conditional")
        ci = exact.confidence_interval(confidence_level=0.95)
        p = min(1.0, 2 * min(fisher_exact(table, alternative="less")[1],
                             fisher_exact(table, alternative="greater")[1]))
        return float(exact.statistic), (float(ci.low), float(ci.high)), float(p)


    def _zero_count_text(self, tp, fp, fn, tn):
        """The zero count, short: e.g. "0 of 3 high grade" (patients with the sign), from the target label."""
        label = self.plots.prettify_label(self.target)
        y = label[:1].lower() + label[1:]
        if tp == 0 or fp == 0:
            return f'{tp} of {tp + fp} {y}'
        return f'{fn} of {fn + tn} without it {y}'


    @staticmethod
    def _diagnostic_accuracy_encode_feature_present(x: pd.Series) -> pd.Series:
        """Map predictor to 1 = feature present, 0 = absent; preserve NaN."""
        if pd.api.types.is_bool_dtype(x):
            return x.astype(float)
        out = pd.Series(np.nan, index=x.index, dtype=float)
        mask = x.notna()
        if not mask.any():
            return out
        out.loc[mask] = x[mask].isin(_PRESENT_VALUES).astype(float)
        return out


    @staticmethod
    def _diagnostic_accuracy_binary_diagnostic_metrics(
        df: pd.DataFrame,
        target: str,
        predictor: str,
        *,
        positive_class=None,
        predictor_series: pd.Series | None = None,
    ) -> dict:
        """
        Diagnostic accuracy for one binary target × one binary predictor.

        Parameters
        ----------
        df               : analysis-ready dataframe.
        target           : binary outcome column name.
        predictor        : label for the predictor row (may be a derived contrast name).
        positive_class   : value coded as outcome-positive (1).
        predictor_series : optional 0/1 (or boolean) series when ``predictor`` is derived.

        Returns
        -------
        dict with keys: predictor, n_used, TP, FP, FN, TN, sensitivity, specificity,
        PPV, NPV, OR, note.
        """
        from heavy_machinery.inferential_multivariate import ModelValidation
        y_enc = YlivertainenEDA._encode_binary_target(df[target], positive_class)
        x_raw = predictor_series if predictor_series is not None else df[predictor]
        x_enc = YlivertainenEDA._diagnostic_accuracy_encode_feature_present(x_raw)

        pair = pd.concat([y_enc.rename("_y"), x_enc.rename("_x")], axis=1).dropna()
        n_used = len(pair)
        if n_used == 0:
            return YlivertainenEDA._diagnostic_accuracy_empty_metrics(predictor, note="No complete cases")

        y = pair["_y"].astype(int)
        x = pair["_x"].astype(int)

        tp = int(((x == 1) & (y == 1)).sum())
        fp = int(((x == 1) & (y == 0)).sum())
        fn = int(((x == 0) & (y == 1)).sum())
        tn = int(((x == 0) & (y == 0)).sum())

        # The pipeline's one 2×2 rule (cut-point uses it too); EDA's tables spell PPV, NPV and OR in capitals.
        out = ModelValidation.accuracy_2x2(tp, fp, fn, tn)
        for low, up in (("ppv", "PPV"), ("npv", "NPV"), ("or", "OR")):
            for end in ("", "_lo", "_hi"):
                out[up + end] = out.pop(low + end)
        return {"predictor": predictor, "n_used": n_used, "TP": tp, "FP": fp, "FN": fn, "TN": tn, **out, "note": ""}


    @staticmethod
    def _diagnostic_accuracy_empty_metrics(predictor: str, *, note: str = "") -> dict:
        nan_cols = (
            "sensitivity", "sensitivity_lo", "sensitivity_hi",
            "specificity", "specificity_lo", "specificity_hi",
            "PPV", "PPV_lo", "PPV_hi",
            "NPV", "NPV_lo", "NPV_hi",
            "OR", "OR_lo", "OR_hi",
        )
        row = {
            "predictor": predictor,
            "n_used": 0,
            "TP": 0,
            "FP": 0,
            "FN": 0,
            "TN": 0,
            "note": note,
        }
        for col in nan_cols:
            row[col] = np.nan
        return row


    @staticmethod
    def _logit_or_ci(y: pd.Series, x: pd.Series):
        """Univariate logit OR + 95% CI + Wald p for a numeric predictor, and the fitted model."""
        import statsmodels.api as sm
        from heavy_machinery.inferential_multivariate import YlivertainenInferenceMultivariate
        pair = pd.concat([
            pd.to_numeric(y, errors="coerce").rename("y"),
            pd.to_numeric(x, errors="coerce").rename("x"),
        ], axis=1).dropna()
        if len(pair) < 5 or pair["y"].nunique() < 2 or pair["x"].nunique() < 2:
            return (np.nan, np.nan, np.nan, np.nan), None
        yv = pair["y"].astype(float)
        xv = pair[["x"]].astype(float)
        Xc = sm.add_constant(xv, has_constant="add")
        model = YlivertainenInferenceMultivariate._fit_logit_robust(yv, Xc)
        if model is None or "x" not in getattr(model, "params", pd.Series(dtype=float)).index:
            return (np.nan, np.nan, np.nan, np.nan), None
        beta = float(model.params["x"])
        se = float(model.bse["x"]) if "x" in model.bse.index else np.nan
        p = float(model.pvalues["x"]) if "x" in model.pvalues.index else np.nan
        if not np.isfinite(se) or se <= 0:
            return (float(np.exp(beta)), np.nan, np.nan, p), model
        return (
            float(np.exp(beta)),
            float(np.exp(beta - 1.96 * se)),
            float(np.exp(beta + 1.96 * se)),
            p,
        ), model


    @staticmethod
    def _both_scales(pair: pd.DataFrame, log, step: float, declared: tuple) -> dict:
        """A measurement on both scales: per SD of the value (``sd``), and on the log scale (``log``).

        The scale models.py declares is the test already fitted (``declared``: OR, CI, P) and is
        only re-expressed here, per ``step`` on the log scale (2: per doubling). The other scale is
        refitted for the supplement only; Holm never counts it. A measurement on the original scale
        is shown per doubling of the value, or of 1 + the value when it has zeros; a value below
        zero cannot double.
        """
        from heavy_machinery.inferential_multivariate import ModelScale
        x = pair.x.to_numpy(dtype=float)
        empty = (np.nan, np.nan, np.nan, np.nan)
        def keyed(scale, values):
            return dict(zip((f'OR_{scale}', f'OR_{scale}_lo', f'OR_{scale}_hi', f'p_{scale}'), values))
        def fitted(u):
            return YlivertainenEDA._logit_or_ci(pair.y, pd.Series(u, index=pair.index))[0]
        words = ModelScale.step_words(step if log else 2)
        out = {'sd': ModelScale.z_params(x, False)[1], 'model_scale': words if log else 'per SD',
               'log_words': words, 'log_step': step if log else 2.0}
        if log:
            shown = ModelScale.per_step(declared[:3], ModelScale.z_params(x, log)[1], step)
            out.update(keyed('log', [*shown, declared[3]]))
            out.update(keyed('sd', fitted(ModelScale.standardise(x, False))))
        else:
            out.update(keyed('sd', declared))
            if (x < 0).any():
                out.update(keyed('log', empty))
            else:
                out.update(keyed('log', fitted(np.log2(x) if (x > 0).all() else np.log1p(x) / np.log(2))))
        return out


    @dataclass(frozen=True, init=False)
    class PREDICTOR:
        """Shared predictor settings; skip_eda_and_selection entries bypass EDA and automatic selection."""
        name: str
        redundant: bool = False
        positive_class: Any = None
        log_transform: bool | str | None = None
        # A log-scale OR is shown per this change in the value: 2 = per doubling, 0.9 = per 10% decrease.
        log_step: float = 2.0
        skip_eda_and_selection: bool = False
        # Columns this predictor is calculated from (e.g. a clinical score); it leaves any analysis whose target is one of them.
        built_from: tuple = ()
        # Known only after the outcome (e.g. histology): a possible TARGET, never a predictor of another target.
        outcome: bool = False

        def __init__(self, name, redundant=_REDUNDANT_UNSET, positive_class=None,
                     log_transform=None, *, log_step=2.0, skip_eda_and_selection=False, built_from=(), outcome=False):
            if skip_eda_and_selection and redundant is not _REDUNDANT_UNSET:
                raise ValueError("Do not specify redundant with skip_eda_and_selection=True; redundant applies only to EDA.")
            if log_step != 2.0 and not (log_transform is True or log_transform == 'log'):
                raise ValueError(f"{name}: log_step applies only to a log-scale measurement (log_transform=True or 'log').")
            if not (np.isfinite(log_step) and log_step > 0 and log_step != 1):
                raise ValueError(f"{name}: log_step must be a positive change other than 1.")
            object.__setattr__(self, 'name', name)
            object.__setattr__(self, 'redundant', False if redundant is _REDUNDANT_UNSET else redundant)
            object.__setattr__(self, 'positive_class', positive_class)
            object.__setattr__(self, 'log_transform', log_transform)
            object.__setattr__(self, 'log_step', float(log_step))
            object.__setattr__(self, 'skip_eda_and_selection', skip_eda_and_selection)
            object.__setattr__(self, 'built_from', tuple(built_from or ()))
            object.__setattr__(self, 'outcome', bool(outcome))


    def _display_number(self, value, *, p_value=False):
        return self.plots._format_display_value(value, p_value=p_value)


    @staticmethod
    def _level_label(value):
        return str(value).replace('_', ' ').capitalize()


    def _group_label(self, value):
        """A target group as the profile words it ('High grade'); a bare Yes/No gets the target's name."""
        word = getattr(self.plots, 'prettify_level', None)
        level = word(value, column=self.target) if word else self._level_label(value)
        return f'{self.plots.prettify_label(self.target)}: {level}' if level in ('Yes', 'No') else level


    @staticmethod
    def _transformation(log):
        return 'log' if isinstance(log, str) else 'log1p' if log else 'original'


    def _feature_label(self, row):
        """A predictor's name as the tables and the association graph print it; a category adds its level,
        a measurement its declared scale ('Max diameter (per SD = 1.75 cm)', 'Edema index (log scale, per doubling)')."""
        label = self.plots.prettify_label(row.predictor)
        if row.table_kind == 'continuous' and isinstance(getattr(row, 'model_scale', None), str):
            return self._scale_name(label, row, declared=True)
        if row.table_kind != 'continuous' and not (row.kind == 'binary' and row.positive_class is True):
            label += f': {self._level_label(row.positive_class)}'
        return label


    def _scale_name(self, label, row, *, declared):
        """``label`` with the declared scale (``declared=True``) or the other one, in brackets."""
        from heavy_machinery.inferential_multivariate import ModelScale
        on_log = (row.model_scale != 'per SD') == declared
        return ModelScale.name(label, step=row.log_step) if on_log else ModelScale.name(label, sd=self.plots.fmt_value(row.sd))


    def scale_table(self):
        """Supplement: each measurement on both scales. The declared one (Used: Yes) is the test the
        tables and graphs show, with its Holm P; the other is a raw P only, outside the Holm family."""
        fmt = lambda p: self._display_number(p, p_value=True) if pd.notna(p) else ''
        rows = []
        for r in self.results.itertuples():
            if r.table_kind != 'continuous' or not isinstance(getattr(r, 'model_scale', None), str):
                continue
            first = 'sd' if r.model_scale == 'per SD' else 'log'
            for scale in (first, 'log' if first == 'sd' else 'sd'):
                est, lo, hi, p = (getattr(r, f'{key}_{scale}{end}') for key, end in
                                  (('OR', ''), ('OR', '_lo'), ('OR', '_hi'), ('p', '')))
                named = self._scale_name('', r, declared=scale == first)
                rows.append({'Measurement': self.plots.prettify_label(r.predictor) if scale == first else '',
                             'Scale': named.strip()[1:-1], 'Used': 'Yes' if scale == first else 'No',
                             'OR (95% CI)': self.plots.fmt_est_ci(est, lo, hi) if np.isfinite(est) else '',
                             'Raw P': fmt(p),
                             'Holm P': fmt(r.p_holm) if scale == first and r.in_holm_family else ''})
        return pd.DataFrame(rows, columns=['Measurement', 'Scale', 'Used', 'OR (95% CI)', 'Raw P', 'Holm P'])


    def _display_results(self, raw, table_kind):
        """One readable table per kind with every statistic the stage has, ranked by Holm P as ``raw`` is.

        Signs and categories: counts, the OR test (raw and Holm P), then diagnostic accuracy. Measurements:
        one line each (counts, medians by group, AUC and its direction, and the test on the declared
        scale, named in brackets). Words and numbers come from the profile; empty cells are blank.
        """
        plots = self.plots
        negative, positive = self._group_label(self.negative_class), self._group_label(self.positive_class)
        def p_text(value):
            return self._display_number(value, p_value=True) if pd.notna(value) else ''
        def notes(row, *first):
            return ' '.join([*first, str(row.get('note', '') or '').strip()]).strip()
        rows = []
        if table_kind == 'continuous':
            columns = ['Measurement', f'No. ({positive})', f'{negative}, median (IQR)', f'{positive}, median (IQR)',
                       'AUC (95% CI)', 'Direction', 'OR (95% CI)', 'Raw P', 'Holm P', 'Notes']
            for _, r in raw.iterrows():
                def median(group):
                    value = plots.fmt_value(r[f'median_{group}'])
                    return f"{value} ({plots.fmt_span(r[f'q1_{group}'], r[f'q3_{group}'])})" if value else ''
                direction = str(r.get('auc_direction', '') or '').split(' ')[0]
                rows.append({'Measurement': self._feature_label(r),
                             f'No. ({positive})': f'{plots.fmt_count(r.n_used)} ({plots.fmt_count(r.n_positive)})',
                             f'{negative}, median (IQR)': median('negative'),
                             f'{positive}, median (IQR)': median('positive'),
                             'AUC (95% CI)': plots.fmt_est_ci(r.AUC, r.AUC_lo, r.AUC_hi),
                             'Direction': f'{direction} in {positive}' if direction in ('Higher', 'Lower') else direction,
                             'OR (95% CI)': plots.fmt_est_ci(r.OR, r.OR_lo, r.OR_hi), 'Raw P': p_text(r.p),
                             'Holm P': p_text(r.p_holm) if r.in_holm_family else '',
                             'Notes': notes(r)})
        else:
            columns = ['Feature', 'Present, n/N (%)', f'{negative}, n/N (%)', f'{positive}, n/N (%)',
                       'OR (95% CI)', 'Raw P', 'Holm P', 'Sensitivity (95% CI)', 'Specificity (95% CI)',
                       'PPV (95% CI)', 'NPV (95% CI)', 'LR+ (95% CI)', 'LR− (95% CI)', 'Notes']
            def share(k, n):
                return f'{plots.fmt_count(k)}/{plots.fmt_count(n)} ({plots.fmt_pct(k / n)})' if n else '0/0'
            def percent(row, key):
                value, lo, hi = (plots.fmt_pct(row.get(key + end)) for end in ('', '_lo', '_hi'))
                return f'{value} ({lo}–{hi})' if value and lo and hi else value
            for _, r in raw.iterrows():
                compared = [f'{r.comparison}.'] if table_kind == 'categorical' and isinstance(r.get('comparison'), str) else []
                d = {'Feature': self._feature_label(r), 'Present, n/N (%)': share(r.TP + r.FP, r.n_used),
                     f'{negative}, n/N (%)': share(r.FP, r.n_negative), f'{positive}, n/N (%)': share(r.TP, r.n_positive),
                     'OR (95% CI)': plots.fmt_est_ci(r.OR, r.OR_lo, r.OR_hi), 'Raw P': p_text(r.p),
                     'Holm P': p_text(r.p_holm) if r.in_holm_family else '',
                     'LR+ (95% CI)': plots.fmt_est_ci(r.lr_pos, r.lr_pos_lo, r.lr_pos_hi),
                     'LR− (95% CI)': plots.fmt_est_ci(r.lr_neg, r.lr_neg_lo, r.lr_neg_hi),
                     'Notes': notes(r, *compared)}
                for label, key in (('Sensitivity', 'sensitivity'), ('Specificity', 'specificity'),
                                   ('PPV', 'PPV'), ('NPV', 'NPV')):
                    d[f'{label} (95% CI)'] = percent(r, key)
                zero = r.get('zero_count')
                if isinstance(zero, str):
                    d['OR (95% CI)'], d['LR+ (95% CI)'], d['LR− (95% CI)'] = f'— ({zero})', '—', '—'
                if r.get('p_test') == 'Fisher' and d['Raw P']:
                    d['Raw P'] += ' (Fisher)'
                rows.append(d)
        return pd.DataFrame(rows, columns=columns).fillna('')


    _LETTERS = 'ᵃᵇᶜᵈᵉᶠᵍʰⁱʲᵏˡᵐⁿᵒᵖʳˢᵗᵘᵛʷˣʸᶻ'   # superscript footnote letters (no superscript q)

    @property
    def table_binary(self):
        """Table A, the journal layout: binary features by raw P; Holm-significant rows bold; notes as footnote letters."""
        return self._report_html(*self._report_table('binary'))

    @property
    def table_measurements(self):
        """Table B, the journal layout: measurements by raw P with their scale and unit in their own column."""
        return self._report_html(*self._report_table('continuous'))

    def _report_table(self, table_kind):
        """The journal table for ``table_kind``: (table, bold rows, footnote text).

        The full tables (``self.binary``, ``self.continuous``) keep every statistic, for the supplement.
        """
        raw = self.raw_tables.get(table_kind) if hasattr(self, 'raw_tables') else None
        if raw is None or 'n_positive' not in raw:   # an ordinal target has no yes/no groups
            raise ValueError('No yes/no-target EDA results yet: run eda.run() with a binary target first.')
        raw = raw.sort_values('p', kind='stable', na_position='last').reset_index(drop=True)
        full = self._display_results(raw, table_kind)
        plots = self.plots
        negative, positive = self._group_label(self.negative_class), self._group_label(self.positive_class)
        footnotes = {}
        def mark(text, note):
            if note not in footnotes:
                footnotes[note] = self._LETTERS[len(footnotes)]
            return f'{text}{footnotes[note]}'
        def percent(value):
            return plots._decimal_text(100 * float(value), 1) if pd.notna(value) else ''
        def share(k, n):
            return f'{plots.fmt_count(k)}/{plots.fmt_count(n)} ({percent(k / n)})' if n else '0/0'
        def with_ci(r, key):
            value, lo, hi = (percent(r.get(key + end)) for end in ('', '_lo', '_hi'))
            return f'{value} ({lo}–{hi})' if value and lo and hi else value
        rows = []
        for (_, r), (_, shown) in zip(raw.iterrows(), full.iterrows()):
            p = shown['Raw P'].removesuffix(' (Fisher)')
            if not r.in_holm_family:
                p = mark(p, 'Outside the Holm family (redundant with another feature); raw P only.')
            if table_kind == 'binary':
                odds = shown['OR (95% CI)']
                if isinstance(r.get('zero_count'), str):
                    odds = mark('—', f"No OR or LR: {r.zero_count}. P from Fisher's exact test.")
                elif r.get('p_test') == 'Fisher':
                    p = mark(p, "Few patients (expected count < 5): P and OR 95% CI from Fisher's exact test.")
                rows.append({'Feature': self._feature_label(r),
                             f'{negative}, n/N (%)': share(r.FP, r.n_negative),
                             f'{positive}, n/N (%)': share(r.TP, r.n_positive),
                             'Sensitivity, % (95% CI)': with_ci(r, 'sensitivity'),
                             'Specificity, % (95% CI)': with_ci(r, 'specificity'),
                             'LR+ (95% CI)': shown['LR+ (95% CI)'], 'LR− (95% CI)': shown['LR− (95% CI)'],
                             'OR (95% CI)': odds, 'P': p, 'Holm P': shown['Holm P']})
            else:
                name, scale = re.match(r'^(.*?)\s*\(([^()]*)\)\s*$', self._feature_label(r)).groups()
                note = str(r.get('note', '') or '').replace('Outside Holm family; raw p only.', '').strip()
                rows.append({'Measurement': mark(name, note) if note else name, 'Scale and unit': scale,
                             f'{negative}, median (IQR)': shown[f'{negative}, median (IQR)'],
                             f'{positive}, median (IQR)': shown[f'{positive}, median (IQR)'],
                             'OR (95% CI)': shown['OR (95% CI)'], 'P': p, 'Holm P': shown['Holm P']})
        bold = (raw.in_holm_family & raw.p_holm.lt(.05)).to_numpy()
        text = ' '.join([f'{letter} {note}' for note, letter in footnotes.items()]
                        + ['Bold: significant after Holm adjustment (P < 0.05).'])
        return pd.DataFrame(rows), bold, text

    @staticmethod
    def _report_html(table, bold, footnotes):
        """The table as HTML: bold rows in <b>, the rest plain (never faded); footnotes under it."""
        import html
        import marimo as mo
        shown = table.map(html.escape)
        shown.loc[bold] = shown.loc[bold].map(lambda cell: f'<b>{cell}</b>' if cell else cell)
        return mo.Html(shown.to_html(index=False, escape=False) + f'<p>{html.escape(footnotes)}</p>')


    @staticmethod
    def _numeric_plot_data(pair, model, log):
        """Prepare inference once during run(); rendering never refits or bootstraps."""
        from scipy.special import expit
        from sklearn.metrics import roc_curve
        from heavy_machinery.inferential_multivariate import ModelScale
        data = {'pair': pair.copy(), 'probability': pd.DataFrame(), 'roc': None, 'medians': {}}
        rng = np.random.default_rng(study_settings.EDA_MEDIAN_SEED)
        for group in (0, 1):
            values = pair.loc[pair.y.eq(group), 'x'].to_numpy(dtype=float)
            if len(values):
                draws = np.concatenate([np.median(rng.choice(values, (100, len(values))), axis=1)
                                        for _ in range(20)])
                data['medians'][group] = (float(np.median(values)), *np.quantile(draws, [.025, .975]))
        if pair.y.nunique() == 2 and len(pair):
            direction = -1 if roc_auc_score(pair.y, pair.x) < .5 else 1
            fpr, tpr, _ = roc_curve(pair.y, direction * pair.x)
            data['roc'] = (fpr, tpr)
        if model is not None and pair.x.nunique() > 1:
            mean, sd = ModelScale.z_params(pair.x.to_numpy(), log)
            grid = np.linspace(pair.x.min(), pair.x.max(), 200)
            z = (ModelScale.to_model_scale(grid, log) - mean) / sd
            design = np.column_stack([np.ones(len(grid)), z])
            beta = np.asarray(model.params, dtype=float)
            eta = design @ beta
            covariance = np.asarray(model.cov_params(), dtype=float)
            se = np.sqrt(np.maximum(0, np.einsum('ij,jk,ik->i', design, covariance, design)))
            data['probability'] = pd.DataFrame({'x': grid, 'probability': expit(eta),
                'lower': expit(eta - _Z95 * se),
                'upper': expit(eta + _Z95 * se)})
        return data


    def _eda_settings(self):
        """EDA_PREDICTORS for this target: no duplicates, no skip_eda_and_selection, nothing built from the target."""
        from library_of_stones import models
        from heavy_machinery.cleaning import leaky_predictors
        settings = list(models.EDA_PREDICTORS)
        names = [s.name for s in settings]
        if len(names) != len(set(names)):
            raise ValueError('EDA predictors must not contain duplicate names')
        settings = [s for s in settings if not s.skip_eda_and_selection]
        leaky = leaky_predictors(self.target, self.derivation_log, models.EDA_PREDICTORS)
        left_out = [s.name for s in settings if s.name in leaky]
        if left_out:
            print(f"🚫 EDA left out {', '.join(left_out)}: built from the target {self.target}.")
        outcomes = [s.name for s in settings if s.outcome and s.name != self.target and s.name not in leaky]
        if outcomes:
            print(f"🚫 EDA left out {', '.join(outcomes)}: an outcome, not a predictor.")
        return [s for s in settings if s.name not in leaky and s.name not in outcomes]

    def run(self):
        """Calculate one binary outcome and expose three display tables."""
        from heavy_machinery.inferential_multivariate import DeLong, ModelScale
        from scipy.stats import norm

        frame = self.df_preeda
        if not isinstance(self.target, str) or self.target not in frame:
            raise ValueError('Specify one available binary target column')
        target_spec = self.schema.get(self.target)
        levels = list(frame[self.target].dropna().unique())
        if target_spec is not None and target_spec.kind == 'ordinal' and len(levels) > 2:
            return self._run_ordinal()
        if target_spec is None or target_spec.kind != 'binary' or len(levels) != 2:
            raise ValueError(f'{self.target}: EDA requires a binary target with two observed classes')
        if self.positive_class not in levels:
            raise ValueError(f'{self.target}: positive_class must identify an observed target class')
        self.negative_class = next(v for v in levels if v != self.positive_class)
        y = frame[self.target].eq(self.positive_class).astype(float).where(frame[self.target].notna())
        settings = self._eda_settings()
        rows = []
        plot_data = {}
        for item in settings:
            name = item.name
            if name == self.target:
                continue
            if name not in frame or name not in self.schema:
                raise ValueError(f'{name}: predictor is not available in the cleaned data/schema')
            spec = self.schema[name]
            if not spec.keep:
                continue
            kind = spec.kind
            if kind not in {'continuous','count','timedelta','binary','nominal','ordinal'}:
                raise ValueError(f'{name}: {kind} is not supported by the EDA tables')
            numeric = kind in {'continuous','count','timedelta'}
            if item.log_transform is not None and (not numeric or not (isinstance(item.log_transform,bool) or item.log_transform == 'log')):
                raise ValueError(f"{name}: log_transform must be True, False or 'log' for a numeric predictor")
            r = {'target': self.target, 'predictor': name, 'kind': kind,
                 'table_kind': 'continuous' if numeric else 'binary' if kind == 'binary' else 'categorical',
                 'note': ''}
            if numeric:
                if item.positive_class is not None:
                    raise ValueError(f'{name}: numeric predictors do not have a positive_class')
                x = (pd.to_timedelta(frame[name]).dt.total_seconds()/86400 if kind == 'timedelta'
                     else pd.to_numeric(frame[name], errors='coerce'))
                x = x.replace([np.inf,-np.inf],np.nan)
                log = ModelScale.log_transform(name) if item.log_transform is None else item.log_transform
                if log and (x.dropna() < 0).any():
                    raise ValueError(f'{name}: log1p requires nonnegative measurements')
                if log == 'log' and (x.dropna() <= 0).any():
                    raise ValueError(f'{name}: plain log requires positive measurements')
                pair = pd.DataFrame({'x':x,'y':y}).dropna()
                r.update(n_used=len(pair), n_negative=int(pair.y.eq(0).sum()), n_positive=int(pair.y.eq(1).sum()),
                         transformation=self._transformation(log), positive_class=None)
                if kind == 'timedelta':
                    r['note'] = 'Duration in days.'
                for g,v in [('negative',0),('positive',1)]:
                    values = pair.loc[pair.y.eq(v),'x']
                    r.update({f'median_{g}':values.median(), f'q1_{g}':values.quantile(.25), f'q3_{g}':values.quantile(.75)})
                z = pd.Series(ModelScale.standardise(pair.x.to_numpy(),log), index=pair.index) if len(pair) else pd.Series(dtype=float)
                estimates, fit = self._logit_or_ci(pair.y,z)
                r['OR'],r['OR_lo'],r['OR_hi'],r['p'] = estimates
                r.update(self._both_scales(pair, log, ModelScale.log_step(name), estimates))
                # OR is shown per step (doubling) or per SD, as declared; never per SD of the log. P is the same test.
                scale = 'log' if log else 'sd'
                r['OR'],r['OR_lo'],r['OR_hi'] = r[f'OR_{scale}'],r[f'OR_{scale}_lo'],r[f'OR_{scale}_hi']
                plot_data[name] = self._numeric_plot_data(pair, fit, log)
                r['AUC'],r['AUC_lo'],r['AUC_hi'] = DeLong.auc_ci_auto(pair.y.to_numpy(),pair.x.to_numpy())
                r['auc_direction'] = ''
                if np.isfinite(r['AUC']):
                    auc_raw = roc_auc_score(pair.y,pair.x)
                    r['auc_direction'] = ('Higher' if auc_raw > .5 else 'Lower' if auc_raw < .5 else 'Neither') + ' (observed)'
                if not np.isfinite(r['p']):
                    r['note'] += ' OR inference unavailable: insufficient variation or model fit.'
            else:
                selected = item.positive_class if item.positive_class is not None else spec.positive_class
                if selected is None and kind == 'binary':
                    selected = True
                observed = list(frame[name].dropna().unique())
                known = observed + list(spec.ordered_levels or [])
                if kind == 'binary':
                    if not isinstance(selected,(bool,np.bool_)):
                        raise ValueError(f'{name}: binary positive_class must be True or False')
                elif selected is None or selected not in known:
                    raise ValueError(f'{name}: specify a valid positive_class category in EDA_PREDICTORS')
                x = frame[name].eq(selected).astype(float).where(frame[name].notna())
                pair = pd.DataFrame({'x':x,'y':y}).dropna()
                categories = pd.DataFrame({'x':frame[name], 'y':y}).dropna()
                order = list(spec.ordered_levels or []) if kind == 'ordinal' else []
                order += [v for v in observed if v not in order]
                plot_data[name] = {'pair':pair.copy(), 'categories':categories, 'levels':order}
                others = [v for v in observed if v != selected]
                other_label = self._level_label(others[0]) if len(others)==1 else 'all other categories'
                r.update(self._diagnostic_accuracy_binary_diagnostic_metrics(frame,self.target,name,
                    positive_class=self.positive_class,predictor_series=x))
                tp,fp,fn,tn = r['TP'],r['FP'],r['FN'],r['TN']
                r.update(n_negative=fp+tn,n_positive=tp+fn,
                         positive_class=selected, comparison=f'{self._level_label(selected)} vs {other_label}',
                         p=np.nan)
                valid = all(v > 0 for v in [tp+fn,fp+tn,tp+fp,fn+tn])
                r['p_test'] = 'Wald'
                if valid:
                    cells = np.array([tp,fp,fn,tn],dtype=float)
                    table = cells.reshape(2, 2)
                    expected = table.sum(1, keepdims=True) * table.sum(0, keepdims=True) / table.sum()
                    from scipy.stats import fisher_exact
                    if (cells == 0).any():
                        # The true OR is 0 or infinite: any number would come from a correction, not
                        # from the patients, so OR and LR stay empty; the count and Fisher's P say why.
                        zero = self._zero_count_text(tp, fp, fn, tn)
                        r.update(OR=np.nan, OR_lo=np.nan, OR_hi=np.nan, zero_count=zero,
                                 p=float(fisher_exact(table.astype(int))[1]), p_test='Fisher',  # usual two-sided Fisher P: no CI to match
                                 note=f"No OR or LR: {zero}. Se, Sp, PPV and NPV are valid. P: Fisher's exact test.")
                    elif (expected < 5).any():
                        # Few patients: the Wald P and CI are unreliable; exact OR, CI and P agree with each other.
                        estimate, (lo, hi), p = self._exact_or(tp, fp, fn, tn)
                        r.update(OR=estimate, OR_lo=lo, OR_hi=hi, p=p, p_test='Fisher',
                                 note="Few patients: P and OR CI from Fisher's exact test.")
                    else:
                        se = np.sqrt((1/cells).sum())
                        r['p'] = float(2*norm.sf(abs(np.log(r['OR'])/se)))
                else:
                    r.update(OR=np.nan, OR_lo=np.nan, OR_hi=np.nan, note='OR inference unavailable: only one observed group.')
            rows.append(r)
        columns = ['target','predictor','kind','table_kind','p','note']
        result = pd.DataFrame(rows) if rows else pd.DataFrame(columns=columns)
        family = [s.name for s in settings if not s.redundant]
        result = self._apply_holm(result,holm_family=family)
        redundant = ~result.in_holm_family
        result.loc[redundant,'note'] = result.loc[redundant,'note'] + ' Outside Holm family; raw p only.'
        # Publish completed results only after every predictor has validated and calculated.
        self.results = result
        self.plot_data = plot_data
        self.raw_tables = {k:result.loc[result.table_kind.eq(k)].sort_values(
                               'p_holm', kind='stable', na_position='last').reset_index(drop=True).copy()
                           for k in ('continuous','binary','categorical')}
        self.continuous = self._display_results(self.raw_tables['continuous'],'continuous')
        self.binary = self._display_results(self.raw_tables['binary'],'binary')
        self.categorical = self._display_results(self.raw_tables['categorical'],'categorical')

    #🟧🟧🟧 ORDERED MULTI-LEVEL TARGET (e.g. mild < moderate < severe)

    @staticmethod
    def _ordinal_or(codes: np.ndarray, x: np.ndarray):
        """Proportional-odds logistic regression on one predictor: OR for one level higher, 95% CI, p.

        P(target ≤ j) = logistic(θ_j − β·x); OR = exp(β) = odds of a HIGHER target level per unit of x,
        the same at every step (proportional-odds assumption).
        """
        from statsmodels.miscmodels.ordinal_model import OrderedModel
        try:
            fit = OrderedModel(codes, x.reshape(-1, 1), distr='logit').fit(method='bfgs', disp=False, maxiter=500)
            b, se = float(fit.params[0]), float(fit.bse[0])
            # An SE this large on the log-odds scale means separation (e.g. every case in one group): no usable OR.
            if not np.isfinite(se) or se <= 0 or se > 5:
                raise ValueError
        except Exception:
            return np.nan, np.nan, np.nan, np.nan
        from scipy.stats import norm
        return float(np.exp(b)), float(np.exp(b - 1.96 * se)), float(np.exp(b + 1.96 * se)), float(2 * norm.sf(abs(b / se)))

    @staticmethod
    def _ffh_p(table, n_draws: int = 20000, seed: int = 20260801) -> float:
        """Fisher–Freeman–Halton exact test for an r × c table, by Monte Carlo (fixed seed).

        Shuffles the column labels, keeping both margins; p = share of tables at most as likely as the
        observed one under the hypergeometric distribution: (count + 1) / (draws + 1).
        """
        from scipy.special import gammaln
        table = np.asarray(table, dtype=int)
        rows, cols = np.repeat(np.arange(table.shape[0]), table.sum(1)), np.repeat(np.arange(table.shape[1]), table.sum(0))

        def log_prob(t):
            return -gammaln(t + 1).sum()     # margins are fixed, so only the cell term changes
        observed = log_prob(table)
        rng = np.random.default_rng(seed)
        hits = 0
        for _ in range(n_draws):
            t = np.zeros_like(table)
            np.add.at(t, (rows, rng.permutation(cols)), 1)
            hits += log_prob(t) <= observed + 1e-9
        return float((hits + 1) / (n_draws + 1))

    def _run_ordinal(self):
        """Group summaries, an omnibus test, Bonferroni pairwise tests and an ordinal OR per predictor."""
        from itertools import combinations
        from scipy.stats import chi2_contingency, fisher_exact, kruskal, mannwhitneyu
        from heavy_machinery.inferential_multivariate import ModelScale

        frame, spec = self.df_preeda, self.schema[self.target]
        observed = set(frame[self.target].dropna())
        levels = [v for v in (spec.ordered_levels or []) if v in observed]
        levels += [v for v in (frame[self.target].cat.categories if hasattr(frame[self.target], 'cat') else sorted(observed))
                   if v in observed and v not in levels]
        self.levels = levels
        self.positive_class = self.negative_class = None
        target = frame[self.target]
        pairs = list(combinations(levels, 2))
        rows = []
        settings = self._eda_settings()
        for item in settings:
            name = item.name
            if name == self.target or name not in frame or name not in self.schema or not self.schema[name].keep:
                continue
            kind = self.schema[name].kind
            if kind not in {'continuous', 'count', 'timedelta', 'binary', 'nominal', 'ordinal'}:
                raise ValueError(f'{name}: {kind} is not supported by the EDA tables')
            numeric = kind in {'continuous', 'count', 'timedelta'}
            r = {'target': self.target, 'predictor': name, 'kind': kind, 'note': '',
                 'table_kind': 'continuous' if numeric else 'binary' if kind == 'binary' else 'categorical'}
            if numeric:
                x = (pd.to_timedelta(frame[name]).dt.total_seconds() / 86400 if kind == 'timedelta'
                     else pd.to_numeric(frame[name], errors='coerce')).replace([np.inf, -np.inf], np.nan)
                pair = pd.DataFrame({'x': x, 'y': target}).dropna()
                groups = {lv: pair.loc[pair.y.eq(lv), 'x'] for lv in levels}
                for lv, g in groups.items():
                    r.update({f'n_{lv}': len(g), f'median_{lv}': g.median(), f'q1_{lv}': g.quantile(.25), f'q3_{lv}': g.quantile(.75)})
                usable = [g for g in groups.values() if len(g) > 0]
                r['test'], r['p'] = 'Kruskal–Wallis', float(kruskal(*usable).pvalue) if len(usable) > 1 else np.nan
                pairwise = {f'{a}–{b}': mannwhitneyu(groups[a], groups[b]).pvalue
                            for a, b in pairs if len(groups[a]) and len(groups[b])}
                log = ModelScale.log_transform(name) if item.log_transform is None else item.log_transform
                r['transformation'] = self._transformation(log)
                xs = ModelScale.standardise(pair.x.to_numpy(), log)
            else:
                selected = item.positive_class if item.positive_class is not None else True if kind == 'binary' else None
                if selected is None:
                    raise ValueError(f'{name}: specify a valid positive_class category in EDA_PREDICTORS')
                present = frame[name].eq(selected).astype(float).where(frame[name].notna())
                pair = pd.DataFrame({'x': present, 'y': target}).dropna()
                for lv in levels:
                    g = pair.loc[pair.y.eq(lv), 'x']
                    r.update({f'n_{lv}': len(g), f'k_{lv}': int(g.sum())})
                table = pd.crosstab(pair.x, pair.y).reindex(index=[0.0, 1.0], columns=levels, fill_value=0)
                if (table.sum(axis=1) == 0).any():
                    r['test'], r['p'] = 'χ²', np.nan
                    r['note'] = 'Only one observed group of the predictor.'
                else:
                    chi = chi2_contingency(table.to_numpy())
                    r['test'], r['p'] = 'χ²', float(chi.pvalue)
                    if (chi.expected_freq < 5).any():
                        r['test'], r['p'] = 'Fisher–Freeman–Halton', self._ffh_p(table.to_numpy())
                        r['note'] = 'Expected count < 5: exact test.'
                pairwise = {f'{a}–{b}': fisher_exact(table[[a, b]].to_numpy())[1] for a, b in pairs}
                r['comparison'] = f'{self._level_label(selected)} vs other' if kind != 'binary' else 'Present vs absent'
                r['positive_class'] = selected
                xs = pair.x.to_numpy()
            r['pairwise'] = '; '.join(f'{k} {self._display_number(min(1.0, v * len(pairs)), p_value=True)}'
                                      for k, v in pairwise.items())
            codes = pd.Categorical(pair.y, categories=levels, ordered=True).codes
            r['OR'], r['OR_lo'], r['OR_hi'], r['p_or'] = self._ordinal_or(codes, np.asarray(xs, dtype=float))
            if not np.isfinite(r['OR']):
                r['note'] = (r['note'] + ' Cases missing from some groups (separation): no ordinal OR.').strip()
            rows.append(r)
        result = pd.DataFrame(rows) if rows else pd.DataFrame(columns=['target', 'predictor', 'kind', 'table_kind', 'p', 'note'])
        result = self._apply_holm(result, holm_family=[s.name for s in settings if not s.redundant])
        redundant = ~result.in_holm_family
        result.loc[redundant, 'note'] = result.loc[redundant, 'note'] + ' Outside the Holm family; raw p only.'
        self.results = result
        self.plot_data = {}
        self.raw_tables = {k: result.loc[result.table_kind.eq(k)].sort_values('p_holm', kind='stable', na_position='last')
                           .reset_index(drop=True).copy() for k in ('continuous', 'binary', 'categorical')}
        self.continuous, self.binary, self.categorical = (self._display_ordinal(self.raw_tables[k], k)
                                                          for k in ('continuous', 'binary', 'categorical'))
        self.splits = self._ordinal_splits(levels, settings)
        print(f"ℹ️ {self.target} has {len(levels)} ordered groups ({' < '.join(map(str, levels))}): "
              "group comparison, Bonferroni pairs, and an ordinal OR (odds of a higher group; "
              "assumes the same effect at every step).")

    @staticmethod
    def _join_levels(levels) -> str:
        """``mild``; ``mild or moderate``; ``A, B or C``."""
        names = [str(v) for v in levels]
        return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " or " + names[-1]

    def _ordinal_splits(self, levels, settings):
        """Yes/no versions of an ordered target: each "that group or worse" step, then the first group vs the rest.

        Each split is a complete yes/no EDA (sensitivity, specificity, LR+, LR−, p and Holm P as for a yes/no
        target) on the same patients and predictors, so LR graphs and per-split panels read straight from it.
        Returns [{label, positive, eda}], e.g. label "severe vs mild or moderate", positive ["severe"].
        """
        import contextlib
        import copy
        import io
        from library_of_stones.end_schema import ColSpec
        frame, target = self.df_preeda, self.df_preeda[self.target]
        cuts = [(levels[j:], levels[:j]) for j in range(1, len(levels))] + [(levels[:1], levels[1:])]
        splits = []
        for positive, negative in cuts:
            column = f"_{self.target}_split"
            sub = copy.copy(self)
            sub.df_preeda = frame.assign(**{column: target.isin(positive).astype("boolean").where(target.notna())})
            sub.schema = {**self.schema, column: ColSpec(column, "binary")}
            sub.target, sub.positive_class = column, True
            sub._eda_settings = lambda settings=settings: settings     # same predictors as the ordered target
            with contextlib.redirect_stdout(io.StringIO()):
                sub.run()
            label = f"{self._join_levels(positive)} vs {self._join_levels(negative)}"
            sub.split_label = label
            splits.append({"label": label, "positive": list(positive), "eda": sub,
                           "step": len(splits) < len(levels) - 1})       # "that group or worse"; the last is first vs rest
        return splits

    def _display_ordinal(self, raw, table_kind):
        fmt = self._display_number

        def interval(row):
            value, lo, hi = fmt(row.get('OR')), fmt(row.get('OR_lo')), fmt(row.get('OR_hi'))
            return f'{value} ({lo}–{hi})' if value and lo and hi else value
        heads = {lv: f'{self.target}: {self._level_label(lv)}' for lv in self.levels}
        numeric = table_kind == 'continuous'
        group_cols = [f'{h} median [IQR]' if numeric else f'{h} n/N (%)' for h in heads.values()]
        or_col = 'Ordinal OR per SD (95% CI)' if numeric else 'Ordinal OR (95% CI)'
        columns = (['Variable'] + ([] if numeric else ['Comparison']) + group_cols
                   + ['Test', 'p', 'Holm P', 'Pairwise p (Bonferroni)'] + (['OR scale'] if numeric else [])
                   + [or_col, 'p (OR)', 'Notes'])
        rows = []
        for _, r in raw.iterrows():
            d = {'Variable': r.predictor, 'Test': r.test, 'p': fmt(r.p, p_value=True), 'Holm P': fmt(r.p_holm, p_value=True),
                 'Pairwise p (Bonferroni)': r.pairwise, or_col: interval(r), 'p (OR)': fmt(r.p_or, p_value=True),
                 'Notes': r.get('note', '')}
            for lv, h in heads.items():
                if numeric:
                    median = fmt(r[f'median_{lv}'])
                    d[f'{h} median [IQR]'] = f"{median} [{fmt(r[f'q1_{lv}'])}–{fmt(r[f'q3_{lv}'])}]" if median else ''
                else:
                    k, n = int(r[f'k_{lv}']), int(r[f'n_{lv}'])
                    d[f'{h} n/N (%)'] = f'{k}/{n} ({k / n:.0%})' if n else '0/0'
            if numeric:
                d['OR scale'] = r.transformation
            else:
                d['Comparison'] = r.comparison
            rows.append(d)
        return pd.DataFrame(rows, columns=columns)
