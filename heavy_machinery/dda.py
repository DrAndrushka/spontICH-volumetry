'''Descriptive tables and distribution data for the Marimo notebook.'''
import numpy as np
import pandas as pd
from scipy.stats import skew, kurtosis, trim_mean


class YlivertainenDDA:
    def __init__(self, cleaning, *, plots=None):
        # The design profile writes the table words and numbers; general by default.
        if plots is None:
            from heavy_machinery.design import YlivertainenPlotStyle
            plots = YlivertainenPlotStyle(profile="general")
        self.plots = plots
        table = cleaning.df_postderivation
        schema = cleaning.schema_derived
        self.schema = schema
        self.columns = [
            name for name, spec in schema.items()
            if name in table and spec.keep and spec.kind not in {"id", "text", "skip"}
        ]
        self.df_dda = table.loc[:, self.columns].copy()
        self.raw_tables = {}
        self.tables = {}

    #🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧
    #🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧 UNIVARIATE TABLES
    #🟧🟧🟧 HELPERS

    @staticmethod
    def _stats_continuous(s: pd.Series) -> dict:
        nn = s.dropna()
        n = len(nn)
        if n == 0:
            return {"n": 0, "n_unique": 0, "missing_pct": 100.0,
                    "min": np.nan, "p_5th": np.nan, "q1": np.nan, "median": np.nan, "q3": np.nan,
                    "mean": np.nan, "trimmed_mean": np.nan, "p_95th": np.nan,
                    "max": np.nan, "mode": np.nan, "std": np.nan, "cv": np.nan,
                    "iqr": np.nan, "skewness": np.nan, "kurtosis": np.nan}
    
        q1, q3 = float(nn.quantile(0.25)), float(nn.quantile(0.75))
        mean = float(nn.mean())
        std = float(nn.std(ddof=1)) if n > 1 else np.nan
        cv = float(std / mean) if (std == std and abs(mean) > 1e-12) else np.nan
        mode_vals = nn.mode()
        return {
            "n": int(n),
            "n_unique": int(nn.nunique()),
            "missing_pct": round(s.isna().mean() * 100, 2),
            "min": float(nn.min()),
            "p_5th": float(nn.quantile(0.05)),
            "q1": q1,
            "median": float(nn.median()),
            "q3": q3,
            "mean": mean,
            "trimmed_mean": float(trim_mean(nn, 0.1)) if n >= 5 else np.nan,
            "p_95th": float(nn.quantile(0.95)),
            "max": float(nn.max()),
            "mode": float(mode_vals.iloc[0]) if len(mode_vals) == 1 else np.nan,
            "std": std,
            "cv": cv,
            "iqr": q3 - q1,
            "skewness": float(skew(nn)) if n > 2 else np.nan,
            "kurtosis": float(kurtosis(nn, fisher=True)) if n > 3 else np.nan,
        }

    @staticmethod
    def _stats_categorical(s: pd.Series, ordered: bool) -> dict:
        """Shared stats for ordinal and nominal columns.
    
        median_category is the middle level when ``ordered=True``; empty for nominal.
        second_mode / second_mode_pct are filled only when there are 3+ distinct values.
        """
        nn = s.dropna()
        n = int(nn.size)
        base = {
            "n": n,
            "n_unique": int(nn.nunique()),
            "missing_pct": round(s.isna().mean() * 100, 2),
            "ordered": ordered,
            "first_mode": np.nan, "first_mode_pct": np.nan,
            "second_mode": np.nan, "second_mode_pct": np.nan,
            "rarest": np.nan, "rarest_pct": np.nan, "max_class_imbalance": np.nan,
            "median_category": np.nan,
            "balance": np.nan, "entropy_bin": np.nan,
        }
        if n == 0:
            return base
    
        vc = nn.value_counts()  # sorted descending
        base["first_mode"] = vc.index[0]
        base["first_mode_pct"] = round(float(vc.iloc[0] / n * 100), 2)
        if len(vc) > 2:
            base["second_mode"] = vc.index[1]
            base["second_mode_pct"] = round(float(vc.iloc[1] / n * 100), 2)
        base["rarest"] = vc.index[-1]
        rarest_count = int(vc.iloc[-1])
        base["rarest_pct"] = round(float(rarest_count / n * 100), 2)
        base["max_class_imbalance"] = (round(float(vc.iloc[0] / rarest_count), 2)
                                       if rarest_count > 0 else np.nan)
    
        # Shannon entropy in bits + normalized balance
        p = vc.values / n
        p = p[p > 0]
        H_bits = float(-(p * np.log2(p)).sum())
        base["entropy_bin"] = round(H_bits, 4)
        k = int((vc > 0).sum())
        base["balance"] = round(H_bits / np.log2(k), 4) if k > 1 else np.nan
    
        # Median category — only for ordinal (always an ordered categorical after cleaning)
        if ordered:
            cats = list(s.cat.categories)
            codes = pd.Series(pd.Categorical(nn, categories=cats, ordered=True).codes)
            med_code = codes.median()
            if pd.notna(med_code):
                idx = int(np.floor(med_code))
                idx = max(0, min(idx, len(cats) - 1))
                base["median_category"] = cats[idx]
        return base

    @staticmethod
    def _stats_binary(s: pd.Series) -> dict:
        """Stats for binary columns (mode/rarest; no second_mode or median_category)."""
        nn = s.dropna()
        n = int(nn.size)
        base = {
            "n": n,
            "n_unique": int(nn.nunique()),
            "missing_pct": round(s.isna().mean() * 100, 2),
            "ordered": False,
            "mode": np.nan, "mode_pct": np.nan,
            "rarest": np.nan, "rarest_pct": np.nan,
            "max_class_imbalance": np.nan,
            "balance": np.nan, "entropy_bin": np.nan,
        }
        if n == 0:
            return base
    
        vc = nn.value_counts()
        mode_count = int(vc.iloc[0])
        rarest_count = int(vc.iloc[-1])
        base["mode"] = vc.index[0]
        base["mode_pct"] = round(float(mode_count / n * 100), 2)
        base["rarest"] = vc.index[-1]
        base["rarest_pct"] = round(float(rarest_count / n * 100), 2)
        base["max_class_imbalance"] = (
            round(float(mode_count / rarest_count), 2) if rarest_count > 0 else np.nan
        )
    
        p = vc.values / n
        p = p[p > 0]
        H_bits = float(-(p * np.log2(p)).sum())
        base["entropy_bin"] = round(H_bits, 4)
        k = int((vc > 0).sum())
        base["balance"] = round(H_bits / np.log2(k), 4) if k > 1 else np.nan
        return base

    @staticmethod
    def _stats_datetime(s: pd.Series) -> dict:
        nn = pd.to_datetime(s, errors="coerce").dropna()
        return {
            "n": int(nn.size),
            "missing_pct": round(s.isna().mean() * 100, 2),
            "min": nn.min() if len(nn) else pd.NaT,
            "max": nn.max() if len(nn) else pd.NaT,
            "span_days": (nn.max() - nn.min()).days if len(nn) else np.nan,
        }

    def _column_stats(self, name):
        series = self.df_dda[name]
        spec = self.schema[name]
        row = {"column": name, "kind": spec.kind}
        if spec.kind in {"continuous", "count", "timedelta"}:
            if spec.kind == "timedelta":
                series = series.dt.total_seconds() / 86400
                row["unit"] = "days"
            row.update(self._stats_continuous(series))
            table = "continuous" if spec.kind == "count" else spec.kind
        elif spec.kind == "binary":
            row.update(self._stats_binary(series))
            table = "binary"
        elif spec.kind in {"nominal", "ordinal"}:
            row["positive_class"] = spec.positive_class
            row.update(self._stats_categorical(series, spec.kind == "ordinal"))
            table = "categorical"
        elif spec.kind == "datetime":
            row.update(self._stats_datetime(series))
            table = "datetime"
        else:
            raise ValueError(f"Unsupported DDA kind: {spec.kind!r} ({name})")
        row["n_missing"] = int(series.isna().sum())
        return table, row

    #🟧🟧🟧 FUNCTIONALITY

    def generate_tables(self):
        numeric = ["column", "kind", "n", "n_unique", "n_missing", "missing_pct",
                   "min", "p_5th", "q1", "median", "q3", "mean", "trimmed_mean", "p_95th", "max",
                   "mode", "std", "cv", "iqr", "skewness", "kurtosis"]
        categorical = ["column", "kind", "ordered", "positive_class", "n", "n_unique",
                       "n_missing", "missing_pct", "first_mode", "first_mode_pct",
                       "second_mode", "second_mode_pct", "rarest", "rarest_pct",
                       "max_class_imbalance", "median_category", "balance", "entropy_bin"]
        binary = ["column", "kind", "ordered", "n", "n_unique",
                  "n_missing", "missing_pct", "mode", "mode_pct", "rarest", "rarest_pct",
                  "max_class_imbalance", "balance", "entropy_bin"]
        columns = {
            "continuous": numeric, "categorical": categorical,
            "binary": binary,
            "datetime": ["column", "kind", "n", "n_missing", "missing_pct", "min", "max", "span_days"],
            "timedelta": ["unit", *numeric],
        }
        rows = {name: [] for name in columns}
        for name in self.columns:
            table, row = self._column_stats(name)
            rows[table].append(row)
        self.raw_tables = {name: pd.DataFrame(rows[name], columns=fields)
                           for name, fields in columns.items()}
        # Format display copies; raw_tables retain full precision.
        self.tables = {
            name: table.apply(lambda col: col.map(lambda v, c=col.name: self.plots._format_display_value(v, column=c)))
            for name, table in self.raw_tables.items()
        }
        return

    def table_relations(self, measurements, against):
        """How each measurement relates to other variables, described only: no outcome and no tests.

        Against a number: Spearman ρ with a 95% CI (Fisher z, Bonett–Wright standard error), on the patients
        with both values. Against a grouping: the median and quartiles of the measurement in each group.
        The numbers are kept in ``raw_tables["relations"]``; the returned table is the display copy.
        """
        from heavy_machinery.design.general import prettify_level
        rows, display = [], []
        for m in measurements:
            line = {"Measurement": self.plots.prettify_label(m)}
            x = self.df_dda[m].astype(float)
            # One decimal count per measurement, from its median's size, so a row reads 25.5 (7.7–65.0).
            typical = abs(float(x.median())) if x.notna().any() else 1.0
            places = 2 if typical < 1 else 1 if typical < 100 else 0
            fixed = lambda v: self.plots._decimal_text(v, places, trim=False)
            for other in against:
                label = self.plots.prettify_label(other)
                if self.schema[other].kind in {"continuous", "count"}:
                    column = f"{label}, ρ (95% CI)"
                    pair = pd.DataFrame({"x": x, "y": self.df_dda[other].astype(float)}).dropna()
                    if other == m or len(pair) < 4:
                        line[column] = ""
                        continue
                    rho = float(pair.x.corr(pair.y, method="spearman"))
                    half = 1.959964 * np.sqrt((1 + rho ** 2 / 2) / (len(pair) - 3))
                    lo, hi = (rho, rho) if abs(rho) >= 1 else (float(np.tanh(np.arctanh(rho) - half)),
                                                               float(np.tanh(np.arctanh(rho) + half)))
                    rows.append({"measurement": m, "against": other, "level": "", "n": len(pair),
                                 "rho": rho, "ci_lo": lo, "ci_hi": hi})
                    f = self.plots.fmt_signed
                    line[column] = f"{f(rho)} ({f(lo)} to {f(hi)})"
                else:
                    for level in self._levels(self.df_dda[other]):
                        values = x[self.df_dda[other].eq(level).fillna(False)].dropna()
                        q1, center, q3 = (float(values.quantile(q)) for q in (0.25, 0.5, 0.75))
                        rows.append({"measurement": m, "against": other, "level": str(level), "n": len(values),
                                     "center": center, "q1": q1, "q3": q3})
                        line[f"{prettify_level(level, column=other)}, median (IQR)"] = (
                            f"{fixed(center)} ({fixed(q1)}{self.plots.EN_DASH}{fixed(q3)})")
            display.append(line)
        self.raw_tables["relations"] = pd.DataFrame(rows, columns=["measurement", "against", "level", "n", "rho",
                                                                   "ci_lo", "ci_hi", "center", "q1", "q3"])
        self.tables["relations"] = pd.DataFrame(display).fillna("")
        return self.tables["relations"]

    def table_scales(self, measurements=None, *, target=None):
        """Which scale each measurement should be analysed on, from its distribution alone.

        Suggested scale: log when the skewness of the value is above ``ModelScale.SKEW_FOR_LOG`` (1),
        else original; the log is of 1 + the value when it has zeros. ``models.py`` keeps the
        decision (the notebook's ``SCALES`` or ``log_transform``); this table only says whether the declaration agrees. With a
        ``target``, a last column checks linearity on the declared scale (restricted cubic spline vs
        straight line, likelihood-ratio P): a check of the chosen scale, not a reason to choose it.
        Measurements default to every one with a declared scale (the notebook's ``SCALES`` or ``models.py``).
        """
        from scipy.stats import chi2
        from library_of_stones import models
        from heavy_machinery.inferential_multivariate import ModelScale
        from heavy_machinery.cutpoint import YlivertainenCutpoint as cut
        if measurements is None:
            declared = [p.name for p in models.EDA_PREDICTORS] + list(ModelScale._notebook_scales())
            measurements = [c for c in dict.fromkeys(declared)
                            if c in self.df_dda and ModelScale.declared_log_transform(c) is not None]
        words = {"log1p": "log (1 + value)", "log": "log", "original": "original"}
        rows, display = [], []
        for m in measurements:
            x = self.df_dda[m].astype(float).replace([np.inf, -np.inf], np.nan).dropna()
            positive = bool((x > 0).all())
            logged = np.log(x) if positive else np.log1p(x)
            declared = ModelScale.log_transform(m)
            declared_word = "log" if isinstance(declared, str) else "log1p" if declared else "original"
            row = {"measurement": m, "n": len(x), "zeros": float(x.eq(0).mean()), "median": float(x.median()),
                   "max_over_median": float(x.max() / x.median()) if x.median() > 0 else np.nan,
                   "skew_raw": float(skew(x)), "skew_log": float(skew(logged)) if (x >= 0).all() else np.nan}
            row["suggested"] = "log" if row["skew_raw"] > ModelScale.SKEW_FOR_LOG else "original"
            row["declared"] = declared_word
            row["agrees"] = (row["suggested"] == "log") == (declared_word != "original")
            if target is not None:
                pair = pd.DataFrame({"x": self.df_dda[m].astype(float), "y": self.df_dda[target].astype(float)}).dropna()
                u = ModelScale.to_model_scale(pair.x.to_numpy(), declared)
                knots = cut._nonlinearity_default_knots(u)
                fits = [cut._nonlinearity_fit_glm(cut._nonlinearity_design(u, knots, linear_only=linear), pair.y.to_numpy())
                        for linear in (False, True)] if knots.size >= 3 else [None, None]
                row["linearity_p"] = (float(chi2.sf(2 * (fits[0].llf - fits[1].llf), knots.size - 2))
                                      if None not in fits else np.nan)
            rows.append(row)
            f = self.plots.fmt_value
            line = {"Measurement": self.plots.prettify_label(m), "n": str(row["n"]),
                    "Zeros": self.plots.fmt_pct(row["zeros"]), "Median": f(row["median"]),
                    "Max ÷ median": f(row["max_over_median"]), "Skewness": f(row["skew_raw"]),
                    "Skewness on log": f(row["skew_log"]), "Suggested": words["original" if row["suggested"] == "original"
                                              else "log" if positive else "log1p"], "Declared": words[declared_word],
                    "Agrees": "Yes" if row["agrees"] else "No ⚠️"}
            if target is not None:
                line["Linearity P on declared scale (check only)"] = self.plots._format_display_value(row["linearity_p"], p_value=True)
            display.append(line)
        self.raw_tables["scales"] = pd.DataFrame(rows)
        self.tables["scales"] = pd.DataFrame(display).fillna("")
        return self.tables["scales"]

    #🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧
    #🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧 DISTRIBUTION DATA
    #🟧🟧🟧 HELPERS

    @staticmethod
    def _levels(series):
        if isinstance(series.dtype, pd.CategoricalDtype):
            return [level for level in series.cat.categories if series.eq(level).any()]
        return list(series.dropna().unique())

    def _univariate_data(self, x, bins):
        """Observed distributions and pointwise Wilson intervals, without formatting."""
        from statsmodels.stats.proportion import proportion_confint

        distribution, categorical, _, _ = self._distribution_data(x, None, None, bins)
        kind = self.schema[x].kind
        values = self.df_dda[x].dropna()
        if kind == "timedelta":
            values = values.dt.total_seconds() / 86400
        elif kind == "datetime":
            values = values.astype("datetime64[ns]").astype("int64") / 1e6
        if not categorical:
            values = values.astype(float)
            values = values[np.isfinite(values)]
        n = len(values)
        if categorical or kind == "count":
            if kind == "binary":
                if not values.isin([True, False]).all():
                    raise ValueError("Binary DDA requires cleaned boolean or 0/1 values")
                # Include the absent class and always put Yes first.
                values = values.astype(bool)
                levels = [True, False]
            elif kind == "ordinal":
                levels = self.schema[x].ordered_levels
                if levels is None and isinstance(values.dtype, pd.CategoricalDtype) and values.cat.ordered:
                    levels = list(values.cat.categories)
                if levels is None:
                    raise ValueError("Declare ordered_levels before plotting an ordinal cumulative curve")
                if not values.isin(levels).all():
                    raise ValueError("Observed ordinal values are outside ordered_levels")
            else:
                levels = sorted(values.unique()) if kind == "count" else self._levels(values)
            counts = values.value_counts().reindex(levels, fill_value=0).to_numpy()
            distribution = pd.DataFrame({
                "panel": "All", "group": "All", "interval": [str(v) for v in levels],
                "count": counts, "denominator": n, "proportion": counts / n,
                "left": levels if kind == "count" else None,
                "right": levels if kind == "count" else None,
            })
        lo, hi = proportion_confint(distribution["count"].to_numpy(), n, method="wilson")
        distribution["ci_low"], distribution["ci_high"] = lo, hi
        cumulative = None
        if kind not in {"nominal", "binary"}:
            if kind == "ordinal":
                positions = np.arange(len(distribution))
                counts = distribution["count"].to_numpy().cumsum()
            else:
                positions, counts = np.unique(values.to_numpy(), return_counts=True)
                counts = counts.cumsum()
            lo, hi = proportion_confint(counts, n, method="wilson")
            if kind == "ordinal":
                # The last declared category exhausts the possible categories.
                lo[-1] = hi[-1] = 1.0
            cumulative = pd.DataFrame({"value": positions, "count": counts,
                                       "proportion": counts / n, "ci_low": lo, "ci_high": hi})
        return distribution, values.to_numpy(), cumulative, kind

    def _distribution_data(self, x, y, groupby, bins):
        names = [name for name in (x, y, groupby) if name is not None]
        if len(set(names)) != len(names):
            raise ValueError("Choose different columns for x, y, and groupby")
        for name in names:
            if name not in self.columns:
                raise ValueError(f"Column {name!r} is unavailable or excluded from DDA")
        for name in (y, groupby):
            if name is not None and self.schema[name].kind not in {"nominal", "ordinal", "binary"}:
                raise ValueError(f"Grouping column {name!r} must be categorical or binary")
        if not isinstance(bins, int) or isinstance(bins, bool) or bins < 1:
            raise ValueError("bins must be a positive integer")
        frame = self.df_dda[names].dropna().copy()
        kind = self.schema[x].kind
        categorical = kind in {"nominal", "ordinal", "binary"}
        axis_label = x
        if not categorical:
            if kind == "timedelta":
                frame[x] = frame[x].dt.total_seconds() / 86400
                axis_label += " (days)"
            elif kind == "datetime":
                frame[x] = frame[x].astype("datetime64[ns]").astype("int64") / 1e6
            frame[x] = frame[x].astype(float)
            frame = frame.loc[np.isfinite(frame[x])]
        if frame.empty:
            raise ValueError("No complete, finite observations for this graph")
        levels = self._levels(frame[x]) if categorical else None
        edges = None if categorical else np.histogram_bin_edges(frame[x], bins=bins)
        groups = self._levels(frame[y]) if y else [None]
        panels = self._levels(frame[groupby]) if groupby else [None]
        rows = []
        for panel in panels:
            panel_frame = frame.loc[frame[groupby].eq(panel)] if groupby else frame
            for group in groups:
                values = panel_frame.loc[panel_frame[y].eq(group), x] if y else panel_frame[x]
                if values.empty:
                    continue
                counts = (values.value_counts().reindex(levels, fill_value=0).to_numpy()
                          if categorical else np.histogram(values, bins=edges)[0])
                for i, count in enumerate(counts):
                    if categorical:
                        interval = str(levels[i])
                    elif kind == "datetime":
                        interval = f"{pd.to_datetime(edges[i], unit='ms')} – {pd.to_datetime(edges[i + 1], unit='ms')}"
                    else:
                        interval = f"{edges[i]:.4g} – {edges[i + 1]:.4g}"
                    rows.append({
                        "panel": str(panel) if groupby else "All",
                        "group": str(group) if y else "All",
                        "interval": interval, "count": int(count),
                        "denominator": len(values), "proportion": float(count / len(values)),
                        "left": None if categorical else edges[i],
                        "right": None if categorical else edges[i + 1],
                    })
        return pd.DataFrame(rows), categorical, axis_label, len(self.df_dda) - len(frame)


#🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧
