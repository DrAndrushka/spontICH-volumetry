"""ICH analyses that the shared pipeline (heavy_machinery) does not do.

- IchAnalyses: neurological severity groups, correlations, the death and severity models' tables, added
  value of D-dimer, discrimination of each volume alone, agreement between the methods, IVH.
- EnhancedTemporary: Table 1, the patient flow (Figure 1) and inter-reader agreement (Table S3, Figure S1).
- ManuscriptFigures: Figures 4 to 11 as printed in the paper.

The twin models without D-dimer (ADDED_VALUE_OF) are declared in library_of_stones/models.py and paired by
added_value_pairs below. Holm families (which tests are adjusted together) are declared in models.py's HOLM_FAMILIES.
"""
import contextlib
import textwrap

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

from heavy_machinery.dda import YlivertainenDDA


BOOT_DRAWS = 1000   # every bootstrap here except inter-reader agreement (q2_readers: 2000 draws, seed 20261207, as Table S3)

def added_value_pairs(inference) -> list[tuple[str, str]]:
    """(model, its twin without models.ADDED_VALUE_OF) for every pair this inference fitted."""
    from library_of_stones import models
    fitted = set(inference.results["model_id"])
    suffix = f"_without_{models.ADDED_VALUE_OF}"
    return [(m.removesuffix(suffix), m) for m in sorted(fitted) if m.endswith(suffix) and m.removesuffix(suffix) in fitted]


def bootstrap_auc_vector(y, scores, n_bootstrap: int = BOOT_DRAWS) -> np.ndarray:
    """AUC (two outcome levels) or Harrell's C-index (ordered, three or more) of FIXED scores on each bootstrap
    patient draw. The draws are the machinery's (seeded), so two calls on the same patients are paired.
    A draw with a single outcome level gives NaN."""
    from sklearn.metrics import roc_auc_score
    from heavy_machinery.inferential_multivariate import ModelValidation
    y, scores = np.asarray(y), np.asarray(scores, dtype=float)
    ordinal = len(np.unique(y)) > 2
    draws = ModelValidation._resample_indices(len(y), n_bootstrap)

    def one(i):
        if len(np.unique(y[i])) < 2:
            return np.nan
        return ModelValidation._c_index(y[i], scores[i]) if ordinal else roc_auc_score(y[i], scores[i])
    return np.array([one(i) for i in draws])


def paired_delta_auc(auc_with: np.ndarray, auc_without: np.ndarray) -> dict:
    """95% percentile interval of the per-draw difference with − without (draws missing in either left out)."""
    diff = np.asarray(auc_with) - np.asarray(auc_without)
    lo, hi = np.nanpercentile(diff, [2.5, 97.5])
    return {"ci_lo": float(lo), "ci_hi": float(hi)}


def corrected_scale_ci(ci_lo, ci_hi, *, apparent_combined, corrected_combined, apparent_single, corrected_single):
    """Shift an apparent-scale interval ONCE by the optimism difference: (corrected Δ) − (apparent Δ)."""
    shift = (corrected_combined - corrected_single) - (apparent_combined - apparent_single)
    return ci_lo + shift, ci_hi + shift



#🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧 IchAnalyses


def _once(method):
    """Cache a seeded bootstrap result per object and arguments, so Tables 2a and 2b, or a table and its figure,
    share the same draws."""
    import functools

    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        memo = self.__dict__.setdefault("_memo", {})
        key = (method.__name__, args, tuple(sorted(kwargs.items())))
        if key not in memo:
            memo[key] = method(self, *args, **kwargs)
        return memo[key]
    return wrapper


LABELS = {"age": "Age, per SD", "male": "Male sex", "GCS_admission": "GCS on admission, per SD",
          "ICH_score_admission": "ICH score, per SD", "volume_abc2_cm3": "Hematoma volume, ABC/2, per SD (log)",
          "volume_semiauto_cm3": "Hematoma volume, semi-automatic, per SD (log)", "IVH": "Intraventricular hemorrhage",
          "d_dimer_admission": "D-dimer, per SD (log)"}   # row labels of Tables 3a, 3b, S2 and Figures 7, 9


class IchAnalyses:
    """The paper's study-specific analyses on the cleaned, derived dataframe; target = the outcome column."""

    def __init__(self, df: pd.DataFrame, target: str, plots=None):
        self.df = df
        self.target = target
        self.plots = plots   # the workspace's YlivertainenPlotStyle; without it no figures are drawn

    #🟧🟧🟧 ADDED VALUE — does a marker (D-dimer) add anything to a model? (notebook 3.4 and 3.6, text)
    def _pairs(self, inference, with_model=None, without_model=None):
        """The pair asked for, or every (model, twin without models.ADDED_VALUE_OF) of this target."""
        if with_model or without_model:
            return [(with_model, without_model)]
        pairs = added_value_pairs(inference)
        if not pairs:
            raise ValueError(f"No with/without pair for {self.target!r}: set ADDED_VALUE_OF in models.py and run inference.run().")
        return pairs


    def added_value(self, inference, with_model: str | None = None, without_model: str | None = None) -> pd.DataFrame:
        # Without model names: every with/without pair of this target, one row per pair.
        # Holm p: within the families declared in models.HOLM_FAMILIES (row key = the model with the marker).
        rows, lr = [], {}
        for w, wo in self._pairs(inference, with_model, without_model):
            n = self._added_value_numbers(inference, w, wo)
            lr[w] = n["lr_p"]
            rows.append({"model": w, "added": ", ".join(n["added"]), "metric": n["metric"],
                         "without": f"{n['without']:.3f}", "with": f"{n['with']:.3f}",
                         "Δ (95% CI)": self._est(n["delta"], n["lo"], n["hi"], sign=True),
                         "LR p": self._p(n["lr_p"])})
        return self._with_holm(rows, list(lr), self._holm_column("added_value", lr))


    def _added_value_numbers(self, inference, with_model: str, without_model: str) -> dict:
        # Reads the saved, validated inference results: no new bootstrap.
        # ΔAUC = AUC(with) − AUC(without), optimism-corrected. 95% CI: _delta_ci (fixed fits, patients resampled, shifted once by the optimism difference).
        # Likelihood-ratio test: χ² = 2·(logL with − logL without), df = number of added terms;
        #   pooled across imputations with Rubin's D2 (one dataset here ⇒ plain χ² test).
        from heavy_machinery.inferential_multivariate import ModelComparison

        full, reduced, added, a, b = self._added_value_inputs(inference, with_model, without_model)
        metric = "C-index" if "levels" in a else "AUC"          # ordinal target: the C-index plays the AUC's part
        auc = {name: next(m for m in res["metrics"] if m["metric"] == metric) for name, res in (("with", a), ("without", b))}
        delta = auc["with"]["optimism_corrected"] - auc["without"]["optimism_corrected"]
        fits = self._added_value_fits(inference, full, reduced)
        lo, hi = self._delta_ci([f["codes"] for f in fits], [f["risk_with"] for f in fits],
                                [f["risk_without"] for f in fits], auc["with"], auc["without"])
        chi2s = [max(0.0, 2.0 * (f["with"].llf - f["without"].llf)) for f in fits]
        k = fits[0]["k"]
        lr_p = ModelComparison.d2_pool(chi2s, k)["p"]
        return dict(reduced=reduced, added=added, metric=metric, without=auc["without"]["optimism_corrected"],
                    delta=delta, lo=lo, hi=hi, lr_p=lr_p, k=k,
                    **{"with": auc["with"]["optimism_corrected"]})

    @staticmethod
    def _delta_ci(codes, scores_with, scores_without, auc_with, auc_without):
        """95% CI of the corrected Δ: both full-cohort fits held FIXED, the same patient draws for both
        (bootstrap_auc_vector, averaged over imputations), then shifted ONCE by the optimism
        difference. The saved resample_aucs must not be used here: they are refitted models already scored on
        the original patients, so shifting them would subtract the optimism twice."""
        boot = lambda scores: np.mean([bootstrap_auc_vector(y, s) for y, s in zip(codes, scores)], axis=0)
        paired = paired_delta_auc(boot(scores_with), boot(scores_without))
        return corrected_scale_ci(
            paired["ci_lo"], paired["ci_hi"],
            apparent_combined=auc_with["apparent"], corrected_combined=auc_with["optimism_corrected"],
            apparent_single=auc_without["apparent"], corrected_single=auc_without["optimism_corrected"])

    def _added_value_inputs(self, inference, with_model, without_model):
        """Predictor lists from models.py and the two models' saved validation (same bootstrap draws)."""
        from library_of_stones import models
        variants = [*models.LITERATURE_MODEL_VARIANTS, *models.EXPERIMENTAL_MODEL_VARIANTS]
        declared = {v["id"]: v["predictors"] for v in variants}
        for model_id in (with_model, without_model):
            if model_id not in declared:
                raise ValueError(f"{model_id!r} is not declared in library_of_stones/models.py (nor a twin of one).")
        full, reduced = declared[with_model], declared[without_model]
        if not set(reduced) < set(full):
            raise ValueError(f"{without_model!r} must contain only predictors of {with_model!r}, minus at least one.")
        added = [p for p in full if p not in reduced]
        saved = inference.validation_results
        a, b = saved.get(f"{self.target}/{with_model}"), saved.get(f"{self.target}/{without_model}")
        if a is None or b is None:
            raise ValueError("Both models need saved validation: run inference.run() after adding them to models.py.")
        a, b = self._on_shared_draws(a, b)
        return full, reduced, added, a, b

    @staticmethod
    def _on_shared_draws(a, b):
        """Both validations restricted to the bootstrap draws that finished for BOTH models: the AUC (C-index)
        optimism is re-averaged over those draws, so ΔAUC compares the two models on the same draws."""
        if a["resample_ids"] == b["resample_ids"]:
            return a, b
        shared = sorted(set(a["resample_ids"]) & set(b["resample_ids"]))

        def optimism_per_draw(res):
            # Saved directly (ordinal target), or train AUC minus test AUC of each draw's model (yes/no target).
            if "resample_optimism" in res:
                return res["resample_optimism"]
            if "resample_train_aucs" in res and "resample_aucs" in res:
                return [tr - te for tr, te in zip(res["resample_train_aucs"], res["resample_aucs"])]
            raise ValueError("The two models finished different bootstrap draws and the saved results have no "
                             "per-draw optimism; rerun inference.run().")

        def restrict(res):
            per_draw = dict(zip(res["resample_ids"], optimism_per_draw(res)))
            optimism = float(np.mean([per_draw[i] for i in shared]))
            metrics = [dict(m, optimism_corrected=m["apparent"] - optimism) if m["metric"] in ("AUC", "C-index") else m
                       for m in res["metrics"]]
            return {**res, "metrics": metrics, "resample_ids": shared,
                    "resample_optimism": [per_draw[i] for i in shared]}
        return restrict(a), restrict(b)

    def _added_value_fits(self, inference, full, reduced):
        """Both models refitted on each dataset inference used, with the same design and patients.

        Ordinal target: proportional-odds fits; ``risk_*`` is P(top group) and ``y`` is 1 for the top group.
        """
        import statsmodels.api as sm
        from heavy_machinery.inferential_multivariate import ModelValidation, YlivertainenInferenceMultivariate as Inf
        if self._ordinal(inference):
            return self._added_value_fits_ordinal(inference, full, reduced)
        fits = []
        for frame in inference.imputed_frames:
            frame = frame.copy()
            frame[self.target], _ = Inf._encode_target(frame[self.target], None)
            df_full, cols_full = ModelValidation.build_complete_case_frame(frame, inference.schema, full, self.target)
            df_red, cols_red = ModelValidation.build_complete_case_frame(frame, inference.schema, reduced, self.target)
            if not df_full.index.equals(df_red.index):
                raise ValueError("The two models use different patients; they must be compared on the same ones.")
            y = df_full[self.target].astype(int).to_numpy()
            x_full = sm.add_constant(df_full[cols_full].astype(float), has_constant="add")
            x_red = sm.add_constant(df_red[cols_red].astype(float), has_constant="add")
            fit_full, fit_red = sm.Logit(y, x_full).fit(disp=False), sm.Logit(y, x_red).fit(disp=False)
            fits.append({"y": y, "codes": y, "with": fit_full, "without": fit_red, "k": len(cols_full) - len(cols_red),
                         "risk_with": fit_full.predict(x_full), "risk_without": fit_red.predict(x_red)})
        return fits

    def _added_value_fits_ordinal(self, inference, full, reduced):
        from statsmodels.miscmodels.ordinal_model import OrderedModel
        from heavy_machinery.inferential_multivariate import ModelValidation, YlivertainenInferenceMultivariate as Inf
        fits = []
        for frame in inference.imputed_frames:
            frame = frame.copy()
            frame[self.target] = Inf._ordinal_codes(frame[self.target], inference.schema.get(self.target))
            df_full, cols_full = ModelValidation.build_complete_case_frame(frame, inference.schema, full, self.target)
            df_red, cols_red = ModelValidation.build_complete_case_frame(frame, inference.schema, reduced, self.target)
            if not df_full.index.equals(df_red.index):
                raise ValueError("The two models use different patients; they must be compared on the same ones.")
            y = df_full[self.target].astype(int).to_numpy()
            fitted = [OrderedModel(y, d[c].astype(float), distr="logit").fit(method="bfgs", disp=False, maxiter=1000)
                      for d, c in ((df_full, cols_full), (df_red, cols_red))]
            fits.append({"y": (y == y.max()).astype(int), "codes": y, "with": fitted[0], "without": fitted[1],
                         "k": len(cols_full) - len(cols_red),
                         "risk_with": fitted[0].predict()[:, -1], "risk_without": fitted[1].predict()[:, -1]})
        return fits

    def _ordinal(self, inference):
        from heavy_machinery.inferential_multivariate import YlivertainenInferenceMultivariate as Inf
        return Inf._target_is_ordinal(inference.imputed_frames[0][self.target], inference.schema.get(self.target))


    #🟧🟧🟧 TABLE AND GRAPH HELPERS — shared by the paper cells
    @staticmethod
    def _est(est, lo, hi, d=3, sign=False):
        """'0.880 (0.809–0.927)'; a signed difference reads '+0.034 (+0.008 to +0.059)' so minus signs stay clear."""
        f = (lambda v: f"{v:+.{d}f}") if sign else (lambda v: f"{v:.{d}f}")
        return f"{f(est)} ({f(lo)} to {f(hi)})" if sign else f"{f(est)} ({f(lo)}–{f(hi)})"

    _p = staticmethod(lambda p: _p3(p))   # three decimals: model, discrimination, added-value, agreement and IVH p and their Holm p (Tables 3b, 4, 5, text);
                                          #   Tables 2a, 2b and 3a print their Holm p with the module _p

    def _holm_column(self, kind, own_p, modifier="IVH"):
        """Holm-adjusted p for this table's rows that belong to a family in models.HOLM_FAMILIES.

        own_p: {row key: p} of this table. A family member of another target is recomputed here
        (roc, ivh; added value needs that target's inference, so its families stay within one target).
        Returns {row key: (Holm p, family name)}; rows in no family are left out (sensitivity and secondary rows).
        """
        from statsmodels.stats.multitest import multipletests
        from library_of_stones import models
        out = {}
        for name, members in getattr(models, "HOLM_FAMILIES", {}).items():
            members = [(self.target if t is None else t, k, key) for t, k, key in members]   # None: any target
            if not any(t == self.target and k == kind for t, k, _ in members):
                continue
            ps = [own_p[key] if (t, k) == (self.target, kind) else self._member_p(t, k, key, modifier)
                  for t, k, key in members]
            for (t, k, key), adjusted in zip(members, multipletests(ps, method="holm")[1]):
                if (t, k) == (self.target, kind):
                    out[key] = (self._p(adjusted), name)
        return out

    def _member_p(self, target, kind, key, modifier):
        """Raw p of a family member from another target or table."""
        other = IchAnalyses(self.df, target, self.plots)
        if kind == "roc":
            return next(r["p"] for r in other._roc_rows("volume_abc2_cm3", "volume_semiauto_cm3") if r["measure"] == key)
        if kind == "ivh":
            volume, scale = key.split(" · ")
            return other._ivh_numbers(volume, modifier, scale)["p"]
        raise ValueError(f"Holm family member {(target, kind, key)} needs another table's saved results; "
                         "keep added-value families within one target.")

    @staticmethod
    def _with_holm(rows, keys, holm):
        """Append 'Holm p' and 'Holm family' to each table row ('—' outside every family)."""
        for row, key in zip(rows, keys):
            row["Holm p"], row["Holm family"] = holm.get(key, ("—", "—"))
        return pd.DataFrame(rows)

    #🟧🟧🟧 DEATH — which admission findings go with in-hospital death? (notebook 3.4: Tables 3a and 3b)
    DEATH_ROWS = [(c, LABELS[c]) for c in ("age", "male", "GCS_admission", "ICH_score_admission", "volume_abc2_cm3",
                                           "volume_semiauto_cm3", "IVH", "d_dimer_admission")]
    DEATH_LOG = {"volume_abc2_cm3", "volume_semiauto_cm3", "d_dimer_admission"}
    SAVED_AS = {"volume_abc2_log": "volume_abc2_cm3", "volume_semiauto_log": "volume_semiauto_cm3"}

    def section_inference(self, cleaning, run: bool = False, resamples: int = 1000):
        # This section's own checkpoint: OUTPUT_THAT_WORKS/sections/<target>, so death (notebook 3.4) and GCS group (3.6)
        #   do not overwrite each other or the notebook's TARGET checkpoint. run=True recalculates, else load()
        #   (which refuses stale results). MICE is off: one complete dataset.
        from heavy_machinery.inferential_multivariate import YlivertainenInferenceMultivariate as Inf
        inference = Inf([self.df], cleaning, resamples=resamples, plots=self.plots, target=self.target)
        inference.output_root = f"OUTPUT_THAT_WORKS/sections/{self.target}"
        inference.run() if run else inference.load()
        return inference

    @staticmethod
    def paper_models(table: pd.DataFrame, models) -> pd.DataFrame:
        """Rows of a saved inference table for the paper's two models only. The checkpoint also holds the raw-mL
        sensitivity models, the twins without D-dimer and the pipeline's own selection models (top_k)."""
        return table[table["model_id"].isin(models)].reset_index(drop=True)

    def model_specification(self, inference, models) -> pd.DataFrame:
        """Supplementary Table S1: each term's coefficient per SD of its scaled value, with the mean and SD used to
        standardize it (z = (x − mean) / SD, after ln(x + 1) where z_log). Logistic models add their intercept.
        Proportional-odds models add their cut-points θ: the saved results keep no thresholds, so each model is
        refitted on the same standardized terms, which must give back the saved coefficients."""
        from statsmodels.miscmodels.ordinal_model import OrderedModel
        spec = self.paper_models(inference.results, models)[["model_id", "predictor_col", "coef", "intercept_coef",
                                                             "z_mu", "z_sd", "z_log"]]
        target = self.df[self.target]
        if not (isinstance(target.dtype, pd.CategoricalDtype) and target.cat.ordered):
            return spec
        levels, rows = list(target.cat.categories), []
        for m, terms in spec.groupby("model_id", sort=False):
            X = pd.DataFrame({t.predictor_col: (np.log1p(self.df[t.predictor_col].astype(float)) if t.z_log
                                                 else self.df[t.predictor_col].astype(float))
                              for t in terms.itertuples()})
            for t in terms.itertuples():
                if not np.isnan(t.z_mu):
                    X[t.predictor_col] = (X[t.predictor_col] - t.z_mu) / t.z_sd
            fit = OrderedModel(target.cat.codes, X, distr="logit").fit(method="bfgs", disp=False, maxiter=2000)
            k = X.shape[1]
            assert np.allclose(fit.params[:k].to_numpy(), terms["coef"].to_numpy(), atol=1e-3), f"{m}: refit differs"
            raw = fit.params[k:].to_numpy()
            theta = np.cumsum(np.r_[raw[0], np.exp(raw[1:])])   # statsmodels stores θ2 − θ1 on the log scale
            rows += [{"model_id": m, "predictor_col": f"cut-point θ{j + 1} ({levels[j]} | {levels[j + 1]})", "coef": float(v)}
                     for j, v in enumerate(theta)]
        return pd.concat([pd.DataFrame(rows), spec], ignore_index=True)

    # Supplementary Table S2: each finding alone against the ordered GCS group (GCS itself defines the outcome).
    SEVERITY_UNIVARIABLE_ROWS = [(c, LABELS[c]) for c in ("age", "male", "volume_abc2_cm3", "volume_semiauto_cm3", "IVH",
                                                          "d_dimer_admission")]

    def severity_univariable_table(self) -> pd.DataFrame:
        """Supplementary Table S2: OR (95% CI) of each finding alone. Infratentorial hemorrhage has a zero cell against the GCS groups,
        so it gets no fit and is listed as not estimable."""
        fitted = {r["col"]: f"{r['or']:.2f} ({r['lo']:.2f}–{r['hi']:.2f})" for r in self._univariable_rows(self.SEVERITY_UNIVARIABLE_ROWS)}
        empty = (pd.crosstab(self.df["infratentorial_location_ICH"], self.df[self.target]) == 0).any().any()
        assert empty, "infratentorial hemorrhage is estimable now: add it to SEVERITY_UNIVARIABLE_ROWS"
        rows = [(label, fitted[col]) for col, label in self.SEVERITY_UNIVARIABLE_ROWS]
        rows.insert(5, ("Infratentorial hemorrhage", "not estimable"))
        return pd.DataFrame(rows, columns=["Characteristic", "OR (95% CI)"])

    def _univariable_rows(self, row_spec=None):
        # Each finding alone: logistic regression of the target on it, or proportional-odds regression when the
        #   target is an ordered category. Continuous: per SD of the value (after ln(value + 1) for volumes and
        #   D-dimer, as in the models); yes/no: present vs absent. Holm across the rows.
        import statsmodels.api as sm
        from statsmodels.miscmodels.ordinal_model import OrderedModel
        from statsmodels.stats.multitest import multipletests
        from heavy_machinery.inferential_multivariate import YlivertainenInferenceMultivariate as Inf
        target = self.df[self.target]
        ordinal = isinstance(target.dtype, pd.CategoricalDtype) and target.cat.ordered
        y = target.cat.codes if ordinal else Inf._encode_target(target, None)[0]
        rows = []
        for col, label in row_spec or self.DEATH_ROWS:
            x = self.df[col]
            if x.dtype == bool or set(x.dropna().unique()) <= {0, 1, True, False}:
                x = x.astype(float)
            else:
                x = np.log1p(x.astype(float)) if col in self.DEATH_LOG else x.astype(float)
                x = (x - x.mean()) / x.std()
            f = pd.DataFrame({"y": np.asarray(y), "x": np.asarray(x)}).dropna()
            if ordinal:
                fit, k = OrderedModel(f["y"].astype(int), f[["x"]], distr="logit").fit(method="bfgs", disp=False), 0
            else:
                fit, k = sm.Logit(f["y"].astype(float), sm.add_constant(f["x"])).fit(disp=0), 1
            lo, hi = np.asarray(fit.conf_int())[k]
            rows.append(dict(col=col, label=label, **{"or": float(np.exp(np.asarray(fit.params)[k]))},
                             lo=float(np.exp(lo)), hi=float(np.exp(hi)), p=float(np.asarray(fit.pvalues)[k])))
        for row, q in zip(rows, multipletests([r["p"] for r in rows], method="holm")[1]):
            row["holm"] = q
        return rows

    # The two main death models (log volume, models.py) — ABC/2 first; the checkpoint also holds sensitivity pairs.
    DEATH_MODELS = ("mortality_abc2_log", "mortality_semiauto_log")      # the paper's models (Tables 3b, S1 A)
    SEVERITY_MODELS = ("severity_abc2_log", "severity_semiauto_log")    # Tables 4, S1 B; Figure 9

    def _death_models(self, inference):
        """The two main models with the marker (ABC/2 first) and their twins without it."""
        pairs = dict(added_value_pairs(inference))
        missing = [m for m in self.DEATH_MODELS if m not in pairs]
        if missing:
            raise ValueError(f"No with/without D-dimer pair for {missing}: check models.py and rerun section_inference(run=True).")
        return [(m, pairs[m]) for m in self.DEATH_MODELS]

    def death_table(self, inference) -> pd.DataFrame:
        # Tables 3a and 3b: each finding alone (_univariable_rows) and adjusted in the two models with D-dimer (saved,
        #   validated inference results; Wald p within the model). Each volume sits only in its own model.
        est = lambda o, lo, hi: f"{o:.2f} ({lo:.2f}–{hi:.2f})"
        adjusted = {}
        pairs = self._death_models(inference)
        for w, _ in pairs:
            r = inference.results[inference.results.model_id.eq(w)]
            adjusted[w] = {self.SAVED_AS.get(c, c): row for c, row in zip(r["predictor_col"], r.to_dict("records"))}
        (m_a, _), (m_s, _) = pairs
        rows = []
        for u in self._univariable_rows():
            row = {"Characteristic": u["label"], "Alone: OR (95% CI)": est(u["or"], u["lo"], u["hi"]), "Holm p": _p(u["holm"])}
            for name, m in (("ABC/2 model", m_a), ("Semi-automatic model", m_s)):
                a = adjusted[m].get(u["col"])
                row[f"{name}: adjusted OR (95% CI)"] = est(a["or"], a["or_ci_lo"], a["or_ci_hi"]) if a else "—"
                row[f"{name}: p"] = self._p(a["p"]) if a else "—"   # Table 3b prints model p to 3 decimals
            rows.append(row)
        return pd.DataFrame(rows)

    def death_added_value_table(self, inference) -> pd.DataFrame:
        # Added value of D-dimer (text): each death model without vs with D-dimer (_added_value_numbers: optimism-corrected AUC,
        #   ΔAUC with its 95% CI, likelihood-ratio p); Holm across the two models.
        import re
        from statsmodels.stats.multitest import multipletests
        pairs = self._death_models(inference)
        nums = [self._added_value_numbers(inference, w, wo) for w, wo in pairs]
        holm = multipletests([n["lr_p"] for n in nums], method="holm")[1]
        return pd.DataFrame([{"Model": name, "AUC without D-dimer": f"{n['without']:.3f}", "AUC with D-dimer": f"{n['with']:.3f}",
                              "ΔAUC (95% CI)": re.sub(r"[+-]0\.000\b", "0.000",
                                                      self._est(n["delta"], n["lo"], n["hi"], sign=True)).replace("-", "−"),
                              "LR p": _p(n["lr_p"]), "Holm p": _p(h)}
                             for name, n, h in zip(("ABC/2 model", "Semi-automatic model"), nums, holm)])

    def _death_texts(self, inference):
        """Titles and full legends of Tables 3a and 3b and of the D-dimer added-value table (abbreviations last)."""
        y = self.df[self.target].astype(bool)
        n, k = len(y), int(y.sum())
        infra_mask = self.df["infratentorial_location_ICH"].astype(bool)
        infra, infra_died = int(infra_mask.sum()), int(y[infra_mask].sum())
        models = ("age, sex, admission GCS, hematoma volume (ABC/2 in one model, semi-automatic in the other), "
                  "intraventricular hemorrhage and D-dimer")
        table = (f"All {n} patients, {k} of whom died in hospital. Alone: univariable logistic regression, one finding at "
                 "a time; Holm p adjusts across its rows. Adjusted: two multivariable logistic models that differ only in "
                 f"the volume method ({models}); each OR is adjusted for the other predictors in its model, p from the "
                 "Wald test. Continuous findings are per SD; hematoma volume and D-dimer after ln(value + 1). An OR above 1 "
                 "means higher odds of death. —, not in that model: each volume enters only its own model, and the ICH "
                 "score is built from the model's predictors. Infratentorial hemorrhage "
                 f"({infra} patients, {infra_died} died) was not modelled. CI, confidence interval; GCS, Glasgow Coma Scale; ICH, intracerebral hemorrhage; OR, odds "
                 "ratio; SD, standard deviation.")
        added = (f"All {n} patients, {k} deaths. Each death model of Table 3b fitted without and with admission D-dimer. AUC: "
                 "optimism-corrected with 1000 bootstrap resamples, each pair on the draws in which both models "
                 "converged (higher is better). ΔAUC: with minus without, 95% CI "
                 "from resampling the patients with both fitted models held fixed, shifted by the difference in optimism; a CI that includes 0 means no detectable gain. "
                 "LR p: likelihood-ratio test of adding D-dimer, the primary test; Holm p adjusts it across the two "
                 "models. AUC, area under the receiver operating characteristic curve; CI, confidence interval; LR, "
                 "likelihood ratio.")
        return {"table": ("Tables 3a and 3b. Admission findings and in-hospital death, alone (3a) and adjusted (3b).", table),
                "added": ("Added value of D-dimer for predicting in-hospital death (reported in the text).", added)}

    def death_table_show(self, inference):
        return EnhancedTemporary._show(self.death_table(inference), *self._death_texts(inference)["table"])

    def death_added_value_show(self, inference):
        return EnhancedTemporary._show(self.death_added_value_table(inference), *self._death_texts(inference)["added"])



    #🟧🟧🟧 ROC COMPARISON — how well does each volume alone predict the outcome, and which is better? (notebook 3.7: Table 5)
    def _target_levels(self):
        """Levels of an ordered target with 3+ observed groups (lowest first), else None (a yes/no target)."""
        y = self.df[self.target]
        if isinstance(y.dtype, pd.CategoricalDtype) and y.dtype.ordered:
            levels = [v for v in y.cat.categories if v in set(y.dropna())]
            return levels if len(levels) > 2 else None
        return None

    def _roc_inputs_ordinal(self, manual, semiauto):
        """Target as 0, 1, 2 … in its order and both volumes, patients with all three values only."""
        from heavy_machinery.inferential_multivariate import YlivertainenInferenceMultivariate as Inf
        codes = Inf._ordinal_codes(self.df[self.target], None)
        frame = self.df[[manual, semiauto]].astype(float).assign(_y=codes).dropna()
        return frame["_y"].to_numpy(dtype=int), frame[manual].to_numpy(), frame[semiauto].to_numpy()

    @staticmethod
    def _c_index_boot(y, x_abc2, x_semi, levels):
        """C-index of each method, 95% CIs and the paired difference from 1000 bootstrap draws (the same draws for
        both methods, seed as inference; draws missing a group are skipped). p: two-sided bootstrap p."""
        from heavy_machinery.inferential_multivariate import ModelValidation
        draws = [idx for idx in ModelValidation._resample_indices(len(y), BOOT_DRAWS) if np.unique(y[idx]).size == len(levels)]
        c = {name: ModelValidation._c_index(y, x) for name, x in (("ABC/2", x_abc2), ("semi-auto", x_semi))}
        boot = np.array([[ModelValidation._c_index(y[i], x_abc2[i]), ModelValidation._c_index(y[i], x_semi[i])] for i in draws])
        diff = boot[:, 1] - boot[:, 0]
        return dict(c=c, ci={name: np.percentile(boot[:, k], [2.5, 97.5]) for k, name in enumerate(("ABC/2", "semi-auto"))},
                    d_ci=tuple(np.percentile(diff, [2.5, 97.5])), p=_boot_p(diff),
                    n=len(draws))

    def _roc_rows(self, manual, semiauto):
        """One row per measure: AUC (yes/no target), or C-index + AUC per step (ordered target).
        a, s, d = (estimate, 95% CI low, high) for ABC/2, semi-auto and semi-auto − ABC/2."""
        from heavy_machinery.inferential_multivariate import DeLong
        levels, rows = self._target_levels(), []
        if levels:
            y, x_abc2, x_semi = self._roc_inputs_ordinal(manual, semiauto)
            b = self._c_index_boot(y, x_abc2, x_semi, levels)
            rows.append(dict(measure="C-index", n=len(y), a=(b["c"]["ABC/2"], *b["ci"]["ABC/2"]),
                             s=(b["c"]["semi-auto"], *b["ci"]["semi-auto"]),
                             d=(b["c"]["semi-auto"] - b["c"]["ABC/2"], *b["d_ci"]), p=b["p"],
                             test=f"paired bootstrap ({b['n']} draws)"))
            steps = [(f"AUC step ≥ {level}", (y >= j).astype(int)) for j, level in enumerate(levels[1:], 1)]
        else:
            y, x_abc2, x_semi, _ = self._roc_inputs(manual, semiauto)
            steps = [("AUC", y)]
        for measure, yy in steps:
            a, s = DeLong.auc_with_ci(yy, x_abc2, "higher"), DeLong.auc_with_ci(yy, x_semi, "higher")
            cmp = DeLong.delong_compare(yy, x_semi, x_abc2)
            rows.append(dict(measure=measure, n=len(yy), a=(a["auc"], a["auc_lo"], a["auc_hi"]),
                             s=(s["auc"], s["auc_lo"], s["auc_hi"]),
                             d=(cmp["difference"], cmp["difference_lo"], cmp["difference_hi"]), p=cmp["p"], test="DeLong"))
        return rows

    def roc_compare(self, manual: str = "volume_abc2_cm3", semiauto: str = "volume_semiauto_cm3") -> pd.DataFrame:
        # One row per measure: each volume alone, 95% CIs, the paired difference and its test.
        # Holm p: within the families declared in models.HOLM_FAMILIES (e.g. "Methods compared").
        rows = self._roc_rows(manual, semiauto)
        holm = self._holm_column("roc", {r["measure"]: r["p"] for r in rows})
        return self._with_holm([{"measure": r["measure"], "n": r["n"],
                                 "ABC/2 (95% CI)": self._est(*r["a"]), "semi-auto (95% CI)": self._est(*r["s"]),
                                 "semi-auto − ABC/2 (95% CI)": self._est(*r["d"], sign=True),
                                 "p": self._p(r["p"]), "test": r["test"]} for r in rows],
                               [r["measure"] for r in rows], holm)

    def roc_cutoffs(self, manual: str = "volume_abc2_cm3", semiauto: str = "volume_semiauto_cm3") -> pd.DataFrame:
        # Youden cut-off per method (and per step for an ordered target): the volume with the best
        #   sensitivity + specificity; Wilson 95% CIs for both at that cut-off. Chosen on these patients, so
        #   optimistic: its own 95% CI re-picks the cut-off in 1000 bootstrap draws (_youden_ci).
        from statsmodels.stats.proportion import proportion_confint
        levels = self._target_levels()
        if levels:
            y, x_abc2, x_semi = self._roc_inputs_ordinal(manual, semiauto)
            steps = [(f"≥ {level}", (y >= j).astype(int)) for j, level in enumerate(levels[1:], 1)]
        else:
            y, x_abc2, x_semi, positive = self._roc_inputs(manual, semiauto)
            steps = [(f"{self.target} = {positive}", y)]

        def share(k, n):
            lo, hi = proportion_confint(k, n, method="wilson")
            return f"{k / n:.0%} ({lo:.0%}–{hi:.0%})"
        rows = []
        for step, yy in steps:
            n_pos, n_neg = int(yy.sum()), int((yy == 0).sum())
            for name, x in (("ABC/2", x_abc2), ("semi-auto", x_semi)):
                _, t, sens, spec = self._youden(yy, x)
                lo, hi = self._youden_ci(yy, x)
                rows.append({"step": step, "method": name, "cut-off (mL)": f"≥ {t:.1f}",
                             "cut-off 95% CI (bootstrap)": f"{lo:.1f}–{hi:.1f}",
                             "sensitivity (95% CI)": share(round(sens * n_pos), n_pos),
                             "specificity (95% CI)": share(round(spec * n_neg), n_neg)})
        return pd.DataFrame(rows)



    def _roc_inputs(self, manual, semiauto):
        """Target as 0/1 and both volumes, patients with all three values only (DeLong needs the same patients)."""
        from heavy_machinery.inferential_multivariate import YlivertainenInferenceMultivariate as Inf
        y, positive = Inf._encode_target(self.df[self.target], None)
        frame = self.df[[manual, semiauto]].astype(float).assign(_y=y).dropna()
        return frame["_y"].to_numpy(dtype=int), frame[manual].to_numpy(), frame[semiauto].to_numpy(), positive

    @staticmethod
    def _youden(y, x):
        """Cut-off t maximising J = sensitivity + specificity − 1, with 'positive' meaning x ≥ t."""
        # All candidate cut-offs at once; ties go to the lowest cut-off. Returns (J, cut-off, sensitivity, specificity).
        y, x = np.asarray(y), np.asarray(x, dtype=float)
        ts = np.unique(x)
        sens = (x[y == 1][:, None] >= ts).mean(axis=0)
        spec = (x[y == 0][:, None] < ts).mean(axis=0)
        k = int(np.argmax(sens + spec - 1))
        return float(sens[k] + spec[k] - 1), float(ts[k]), float(sens[k]), float(spec[k])

    @staticmethod
    def _youden_ci(y, x):
        """95% CI of the Youden cut-off: re-picked in each of 1000 bootstrap draws (seed as inference), percentiles."""
        from heavy_machinery.inferential_multivariate import ModelValidation
        y, x = np.asarray(y), np.asarray(x, dtype=float)
        cuts = [IchAnalyses._youden(y[i], x[i])[1]
                for i in ModelValidation._resample_indices(len(y), BOOT_DRAWS) if 0 < y[i].sum() < len(i)]
        return tuple(np.percentile(cuts, [2.5, 97.5]))

    #🟧🟧🟧 IVH INTERACTION — does IVH change how strongly volume predicts the outcome? (notebook 3.8, text)
    def _interaction_inputs(self, volume, modifier):
        """Target and modifier as 0/1, volume in mL; patients with all three values only."""
        from heavy_machinery.inferential_multivariate import YlivertainenInferenceMultivariate as Inf
        levels = self._target_levels()
        if levels:   # ordered target: 0, 1, 2 … ; "positive" names the order
            y, positive = Inf._ordinal_codes(self.df[self.target], None), " < ".join(map(str, levels))
        else:
            y, positive = Inf._encode_target(self.df[self.target], None)
        m, m_level = Inf._encode_target(self.df[modifier], None)
        frame = self.df[[volume]].astype(float).assign(_y=y, _m=m).dropna()
        return frame, positive, m_level


    def _interaction_fit_ordinal(self, frame, volume):
        """Proportional odds: logit P(y > j) = b1·volume + b2·modifier + b3·volume×modifier − θ_j (statsmodels OrderedModel).

        Returned like the yes/no fit: b[0] empty, then b1, b2, b3, their covariance, the p and the fit name.
        p: likelihood-ratio test of the interaction term (1 df).
        """
        from scipy.stats import chi2
        from statsmodels.miscmodels.ordinal_model import OrderedModel
        X = frame[[volume, "_m"]].assign(_vm=frame[volume] * frame["_m"]).astype(float)
        y = frame["_y"].to_numpy(dtype=int)
        full = OrderedModel(y, X, distr="logit").fit(method="bfgs", disp=False, maxiter=2000)
        main = OrderedModel(y, X.drop(columns="_vm"), distr="logit").fit(method="bfgs", disp=False, maxiter=2000)
        b = np.r_[np.nan, full.params[:3].to_numpy()]
        cov = np.zeros((4, 4))
        cov[1:, 1:] = full.cov_params().to_numpy()[:3, :3]
        return b, cov, float(chi2.sf(max(0.0, 2 * (full.llf - main.llf)), 1)), "ordinal ML"

    def _interaction_fit(self, frame, volume):
        """logit P(y = 1) = b0 + b1·volume + b2·modifier + b3·volume×modifier; Firth when ML does not converge or gives a non-finite SE."""
        import statsmodels.api as sm
        if self._target_levels():
            return self._interaction_fit_ordinal(frame, volume)
        from heavy_machinery.inferential_multivariate import firth_logit_fit
        X = sm.add_constant(frame[[volume, "_m"]].assign(_vm=frame[volume] * frame["_m"]), has_constant="add")
        X_main = X.drop(columns="_vm")
        y = frame["_y"].to_numpy(dtype=int)
        try:
            full = sm.Logit(y, X).fit(disp=False)
            main = sm.Logit(y, X_main).fit(disp=False)
            ok = full.mle_retvals["converged"] and main.mle_retvals["converged"] and np.isfinite(full.bse).all()
        except Exception:
            ok = False
        if ok:
            from scipy.stats import chi2
            return full.params.to_numpy(), full.cov_params().to_numpy(), float(chi2.sf(2 * (full.llf - main.llf), 1)), "ML"
        fit = firth_logit_fit(y, X.to_numpy(dtype=float))
        from scipy.stats import norm
        p_wald = float(2 * norm.sf(abs(fit.params[3] / fit.bse[3])))
        cov = np.linalg.inv(np.diag(1 / np.asarray(fit.bse) ** 2))  # diagonal approximation for the derived ORs
        return np.asarray(fit.params), cov, p_wald, "Firth"

    def _ivh_numbers(self, volume, modifier, scale):
        """One volume on one scale: OR without / with the modifier, their ratio (interaction OR), interaction p.
        raw: volume in mL, OR per 10 mL. log: ln(1 + mL) as in models.py, OR per doubling of (volume + 1 mL)."""
        frame, _, _ = self._interaction_inputs(volume, modifier)
        if scale == "log":
            frame = frame.assign(**{volume: np.log1p(frame[volume])})
        b, cov, p, method = self._interaction_fit(frame, volume)
        unit = 10.0 if scale == "raw" else np.log(2)

        def or_ci(est, var):
            half = 1.96 * np.sqrt(var)
            return tuple(float(v) for v in np.exp(unit * np.array([est, est - half, est + half])))
        return dict(without=or_ci(b[1], cov[1, 1]), within=or_ci(b[1] + b[3], cov[1, 1] + cov[3, 3] + 2 * cov[1, 3]),
                    inter=or_ci(b[3], cov[3, 3]), p=p, method=method, n=len(frame))

    def _ivh_group_discrimination(self, volume, modifier):
        """AUC (DeLong 95% CI) or C-index (no CI) of volume alone within each modifier group; rank-based, so one per volume."""
        from heavy_machinery.inferential_multivariate import DeLong, ModelValidation
        frame, _, _ = self._interaction_inputs(volume, modifier)
        ordinal, out = bool(self._target_levels()), {}
        for level, label in ((0, f"without {modifier}"), (1, f"with {modifier}")):
            g = frame[frame["_m"] == level]
            yy, x = g["_y"].to_numpy(dtype=int), g[volume].to_numpy()
            name = f"{'C-index' if ordinal else 'AUC'} {label}"
            if len(g) < 5 or len(np.unique(yy)) < 2:
                out[name] = "too few"
            elif ordinal:
                out[name] = f"{ModelValidation._c_index(yy, x):.3f}"
            else:
                a = DeLong.auc_with_ci(yy, x, "higher")
                out[name] = self._est(a["auc"], a["auc_lo"], a["auc_hi"])
        return out

    def ivh_interaction(self, volumes=("volume_abc2_cm3", "volume_semiauto_cm3"), modifier: str = "IVH",
                        volume: str | None = None) -> pd.DataFrame:
        # One row per volume × scale (raw mL and log), from logit P(outcome) = b0 + b1·volume + b2·IVH + b3·volume×IVH
        #   (ordered target: proportional odds). OR without IVH = exp(b1), with IVH = exp(b1 + b3), ratio = exp(b3);
        #   raw rows per 10 mL, log rows per doubling of (volume + 1 mL). Interaction p: likelihood-ratio test (Firth fit: Wald).
        # Holm p: within the families declared in models.HOLM_FAMILIES (row key 'volume · scale').
        volumes = (volume,) if volume else volumes
        rows, raw_p = [], {}
        for v in volumes:
            groups = self._ivh_group_discrimination(v, modifier)
            for scale in ("raw", "log"):
                n = self._ivh_numbers(v, modifier, scale)
                raw_p[f"{v} · {scale}"] = n["p"]
                rows.append({"volume": v, "scale": scale, "OR per": "10 mL" if scale == "raw" else "doubling",
                             f"OR without {modifier} (95% CI)": self._est(*n["without"], d=2),
                             f"OR with {modifier} (95% CI)": self._est(*n["within"], d=2),
                             "interaction OR (95% CI)": self._est(*n["inter"], d=2),
                             "interaction p": self._p(n["p"]), "fit": n["method"], **groups})
        return self._with_holm(rows, list(raw_p), self._holm_column("ivh", raw_p, modifier))


    #🟧🟧🟧 AGREEMENT CHECK — do ABC/2 and semi-automatic volumes agree? (notebook 3.5: Figure 8, text)
    def agreement_check(self, manual: str = "volume_abc2_cm3", semiauto: str = "volume_semiauto_cm3") -> pd.DataFrame:
        # One row: both volumes, Wilcoxon signed-rank, Spearman ρ, ρ of |difference| with mean volume, ratio Bland–Altman,
        #   ρ of ln ratio with mean volume.
        abc2, semi = self.df[manual].astype(float), self.df[semiauto].astype(float)
        d, size = semi - abc2, (semi + abc2) / 2
        positive = (abc2 > 0) & (semi > 0)
        r = np.log(semi[positive] / abc2[positive])
        gap_rho, gap_p = spearmanr(d.abs(), size)
        tilt_rho, tilt_p = spearmanr(r, size[positive])
        ba = self._ba_ratio(abc2, semi)
        iqr = lambda v: f"{v.median():.1f} ({v.quantile(.25):.1f}–{v.quantile(.75):.1f})"
        return pd.DataFrame([{
            "n": len(d), "ABC/2 median (IQR), mL": iqr(abc2), "semi-auto median (IQR), mL": iqr(semi),
            "median difference (semi − ABC/2), mL": f"{d.median():+.2f}",
            "Wilcoxon p": self._p(wilcoxon(semi, abc2).pvalue),
            "Spearman ρ": f"{spearmanr(semi, abc2).statistic:.3f}",
            "gap vs size ρ (p)": f"{gap_rho:.2f} ({self._p(gap_p)})",
            **{col: self._est(*ba[key], d=2) for col, key in (("Bland–Altman mean ratio (95% CI)", "mean"),
                                                               ("lower limit (95% CI)", "lower"),
                                                               ("upper limit (95% CI)", "upper"))},
            "ratio tilt ρ (p)": f"{tilt_rho:.2f} ({self._p(tilt_p)})"}])

    #🟧🟧🟧 VOLUME BY SEVERITY — does hematoma volume track neurological severity? (notebook 3.2: Tables 2a and 2b)
    SEVERITY_LABELS = {"mild": "Mild, GCS ≥ 13", "moderate": "Moderate, GCS 9–12", "severe": "Severe, GCS ≤ 8"}
    METHOD_LABELS = {"volume_abc2_cm3": "ABC/2", "volume_semiauto_cm3": "Semi-automatic"}

    MARKER_LABELS = {"d_dimer_admission": "D-dimer, mg/L"}

    def _by_severity(self, group, columns, labels, first_col, decimals):
        # Shared by the volume rows and the D-dimer row of Tables 2a and 2b; fixed to the ordered GCS group, whatever TARGET is.
        # groups: median (IQR) per group; Kruskal–Wallis, Holm across the columns ("p" when there is only one).
        # pairs: Mann–Whitney for each pair of groups, Holm across all columns × 3 pairs.
        # rho: Spearman ρ of each column with the group (mild 0, moderate 1, severe 2); 95% CI from 1000 bootstrap
        #   draws (seed as inference), the same draws for every column so differences are paired.
        import itertools
        from scipy.stats import kruskal, mannwhitneyu
        from statsmodels.stats.multitest import multipletests
        from heavy_machinery.inferential_multivariate import ModelValidation
        frame = self.df[[group, *columns]].dropna()
        levels = [lv for lv in frame[group].cat.categories if lv in set(frame[group])]
        by = {lv: frame[frame[group] == lv] for lv in levels}
        iqr = lambda v: f"{v.median():.{decimals}f} ({v.quantile(.25):.{decimals}f}–{v.quantile(.75):.{decimals}f})"
        cols = {lv: f"{self.SEVERITY_LABELS.get(lv, lv)} (n = {len(by[lv])})" for lv in levels}

        kw = [kruskal(*[by[lv][c] for lv in levels]).pvalue for c in columns]
        p_name = "Holm p" if len(columns) > 1 else "p"
        kw = multipletests(kw, method="holm")[1] if len(columns) > 1 else kw
        groups = pd.DataFrame([{"Characteristic": labels[c], **{cols[lv]: iqr(by[lv][c].astype(float)) for lv in levels},
                                p_name: _p(p)} for c, p in zip(columns, kw)])

        pairs = list(itertools.combinations(levels, 2))
        holm = iter(multipletests([mannwhitneyu(by[a][c], by[b][c]).pvalue for c in columns for a, b in pairs],
                                  method="holm")[1])
        pair_cols = [f"{a.capitalize()} vs {b}, Holm p" for a, b in pairs]
        pair_rows = [{first_col: labels[c].split(",")[0] if first_col == "Characteristic" else self.METHOD_LABELS.get(c, c),
                      **{pc: _p(next(holm)) for pc in pair_cols}} for c in columns]

        y = frame[group].cat.codes.to_numpy()
        x = {c: frame[c].to_numpy(dtype=float) for c in columns}
        rho = lambda idx, c: spearmanr(y[idx], x[c][idx]).statistic
        draws = [i for i in ModelValidation._resample_indices(len(y), BOOT_DRAWS) if np.unique(y[i]).size > 1]
        boot = np.array([[rho(i, c) for c in columns] for i in draws])
        point = [rho(np.arange(len(y)), c) for c in columns]
        ci = lambda est, b: (float(est), *(float(q) for q in np.percentile(b, [2.5, 97.5])))
        rho_ci = {c: ci(point[k], boot[:, k]) for k, c in enumerate(columns)}
        for row, c in zip(pair_rows, columns):
            row["Spearman ρ with severity (95% CI)"] = self._est(*rho_ci[c], d=2)
        return dict(groups=groups, pair_rows=pair_rows, pair_cols=pair_cols, rho=rho_ci, boot=boot, point=point,
                    n_draws=len(draws), frame=frame, levels=levels, group=group, n=len(frame))

    @_once
    def volume_by_severity(self, group: str = "GCS_group_admission", manual: str = "volume_abc2_cm3",
                           semiauto: str = "volume_semiauto_cm3") -> dict:
        # Volume rows of Tables 2a and 2b (_by_severity), plus ρ(semi) − ρ(ABC/2): its 95% CI and two-sided p from the same
        #   paired bootstrap draws.
        volumes = (manual, semiauto)
        labels = {v: f"Hematoma volume, {self.METHOD_LABELS.get(v, v).replace('Semi', 'semi')}, mL" for v in volumes}
        r = self._by_severity(group, volumes, labels, "Volume", 1)
        diff = r["boot"][:, 1] - r["boot"][:, 0]
        d = (float(r["point"][1] - r["point"][0]), *(float(q) for q in np.percentile(diff, [2.5, 97.5])))
        rho_out = dict(abc2=r["rho"][manual], semi=r["rho"][semiauto], diff=d,
                       p=_boot_p(diff), n=r["n_draws"])
        pair_rows = r["pair_rows"] + [{"Volume": "Semi-automatic − ABC/2", **{c: "" for c in r["pair_cols"]},
                                       "Spearman ρ with severity (95% CI)":
                                           f"{self._est(*d, d=2, sign=True)}; p = {_p(rho_out['p'])}".replace("p = < ", "p < ")}]
        return dict(groups=r["groups"], pairs=pd.DataFrame(pair_rows), rho=rho_out, frame=r["frame"],
                    levels=r["levels"], group=group, volumes=volumes, n=r["n"])

    @_once
    def marker_by_severity(self, column: str = "d_dimer_admission", group: str = "GCS_group_admission") -> dict:
        # The D-dimer rows of Tables 2a and 2b: one marker across the GCS groups, the same tests as the volumes (_by_severity).
        r = self._by_severity(group, (column,), {column: self.MARKER_LABELS.get(column, column)}, "Characteristic", 2)
        return dict(groups=r["groups"], pairs=pd.DataFrame(r["pair_rows"]), rho=r["rho"], n_draws=r["n_draws"],
                    frame=r["frame"], levels=r["levels"], group=group, column=column, n=r["n"])

    @staticmethod
    def _exact_rxc(table) -> float:
        # Fisher–Freeman–Halton exact p for a 2 × k table: every table with the same margins, summed where its
        #   probability is ≤ the observed one. Enumerates the first row, so only for a small first-row total.
        import itertools
        from scipy.stats import multivariate_hypergeom
        t = np.asarray(table, dtype=int)
        cols, k = t.sum(axis=0), int(t[0].sum())
        prob = lambda row: multivariate_hypergeom.pmf(row, cols, k)
        p_obs = prob(t[0])
        tables = (r for r in itertools.product(*[range(min(c, k) + 1) for c in cols]) if sum(r) == k)
        return float(min(1.0, sum(p for p in map(prob, tables) if p <= p_obs * (1 + 1e-7))))

    SEVERITY_ROWS = [("age", "Age, years"), ("male", "Male sex"), ("IVH", "Intraventricular hemorrhage"),
                     ("infratentorial_location_ICH", "Infratentorial hemorrhage"), ("died", "In-hospital mortality")]

    def characteristics_by_severity(self, group: str = "GCS_group_admission") -> dict:
        # The other rows of Tables 2a and 2b. Age: median (IQR), Kruskal–Wallis, pairs Mann–Whitney.
        #   Yes/no: n (%), Pearson χ² without continuity correction, or, when any expected count is < 5, Fisher's exact (2 × 2) or
        #   Fisher–Freeman–Halton (_exact_rxc, 2 × k).
        #   Overall p Holm-adjusted across the characteristics except mortality (an outcome); pairs Holm across
        #   the three pairs of each row, as for D-dimer.
        import itertools
        from scipy.stats import chi2_contingency, fisher_exact, kruskal, mannwhitneyu
        from statsmodels.stats.multitest import multipletests
        frame = self.df[[group, *[c for c, _ in self.SEVERITY_ROWS]]].dropna()
        levels = [lv for lv in frame[group].cat.categories if lv in set(frame[group])]
        by = {lv: frame[frame[group] == lv] for lv in levels}
        cols = {lv: f"{self.SEVERITY_LABELS.get(lv, lv)} (n = {len(by[lv])})" for lv in levels}
        pairs = list(itertools.combinations(levels, 2))

        def binary_p(a):
            t = np.array([[int(by[lv][a].astype(bool).sum()) for lv in levels],
                          [int((~by[lv][a].astype(bool)).sum()) for lv in levels]])
            t = t[:, t.sum(axis=0) > 0]
            if t[0].sum() == 0:
                return 1.0
            small = (np.outer(t.sum(axis=1), t.sum(axis=0)) / t.sum() < 5).any()
            return (fisher_exact(t).pvalue if t.shape[1] == 2 else self._exact_rxc(t)) if small \
                else chi2_contingency(t, correction=False).pvalue

        rows, pair_rows, overall = [], [], []
        for c, label in self.SEVERITY_ROWS:
            if c == "age":
                v = {lv: by[lv][c].astype(float) for lv in levels}
                cells = {lv: f"{x.median():.0f} ({x.quantile(.25):.1f}–{x.quantile(.75):.1f})".replace(".0)", ")")
                                .replace(".0–", "–") for lv, x in v.items()}
                p = kruskal(*v.values()).pvalue
                pp = [mannwhitneyu(v[a], v[b]).pvalue for a, b in pairs]
            else:
                cells = {lv: f"{int(by[lv][c].astype(bool).sum())} ({100 * by[lv][c].astype(bool).mean():.0f})"
                         for lv in levels}
                p = binary_p(c)
                pp = [self._pair_binary(by[a][c], by[b][c]) for a, b in pairs]
            rows.append({"Characteristic": label, **{cols[lv]: cells[lv] for lv in levels}, "p": p})
            overall.append(c != "died")
            pair_rows.append({"Characteristic": label.split(",")[0],
                              **{f"{a.capitalize()} vs {b}, Holm p": _p(q)
                                 for (a, b), q in zip(pairs, multipletests(pp, method="holm")[1])}})
        adj = iter(multipletests([r["p"] for r, o in zip(rows, overall) if o], method="holm")[1])
        for r, o in zip(rows, overall):
            r["p"] = _p(next(adj) if o else r["p"])
        return dict(groups=pd.DataFrame(rows), pairs=pd.DataFrame(pair_rows), n=len(frame), levels=levels)

    @staticmethod
    def _pair_binary(a, b) -> float:
        from scipy.stats import fisher_exact
        a, b = a.astype(bool), b.astype(bool)
        return float(fisher_exact([[int(a.sum()), int(b.sum())], [int((~a).sum()), int((~b).sum())]]).pvalue)

    def _severity_texts(self, r):
        """Titles and full legends of the hematoma volume rows of Tables 2a and 2b (abbreviations last)."""
        n, sizes = r["n"], ", ".join(f"{lv} n = {len(r['frame'][r['frame'][r['group']] == lv])}" for lv in r["levels"])
        rho = r["rho"]
        groups = (f"All {n} patients, grouped by admission GCS as mild (≥ 13), moderate (9–12) or severe (≤ 8); {sizes}. "
                  "Both volumes were measured on the same admission CT. Values are median (interquartile range) in mL. "
                  "Holm p: Kruskal–Wallis test across the three groups, Holm-adjusted across the two methods. "
                  "Pairwise comparisons are in Table 2b. CT, computed tomography; GCS, Glasgow Coma Scale.")
        pairs = (f"All {n} patients; groups as in Table 2a. Pair columns: Mann–Whitney U test between two GCS groups, "
                 "Holm-adjusted across all six comparisons (two methods × three pairs). Spearman ρ: how strongly each volume "
                 "rises with the ordered GCS group, from mild to moderate to severe (1 = perfectly in step). Last row: ρ of "
                 "semi-automatic minus ρ of ABC/2, the direct test of whether one method tracks neurological severity "
                 f"better; above 0 favours semi-automatic. 95% CIs and p from {rho['n']} paired bootstrap resamples of "
                 "the patients (the same resamples for both methods); a CI that includes 0 means no detectable "
                 "difference between the methods. A significant pair for one method and not the other is not a "
                 "comparison of the methods. CI, confidence interval; GCS, Glasgow Coma Scale.")
        return {"groups": ("Table 2a, hematoma volume rows. Hematoma volume by neurological severity on admission.", groups),
                "pairs": ("Table 2b, hematoma volume rows. Pairwise comparisons of hematoma volume between neurological severity groups, "
                          "and how closely each method tracks severity.", pairs)}

    def volume_by_severity_table(self, group: str = "GCS_group_admission"):
        r = self.volume_by_severity(group)
        return EnhancedTemporary._show(r["groups"], *self._severity_texts(r)["groups"])

    def volume_by_severity_pairs(self, group: str = "GCS_group_admission"):
        r = self.volume_by_severity(group)
        return EnhancedTemporary._show(r["pairs"], *self._severity_texts(r)["pairs"])


    #🟧🟧🟧 MARKER BY SEVERITY — is D-dimer higher with worse neurological severity? (notebook 3.2: Tables 2a and 2b)
    def _marker_texts(self, r):
        """Titles and full legends of the D-dimer rows of Tables 2a and 2b (abbreviations last)."""
        f, g = r["frame"], r["group"]
        n, sizes = r["n"], ", ".join(f"{lv} n = {(f[g] == lv).sum()}" for lv in r["levels"])
        groups = (f"All {n} patients, grouped by admission GCS as mild (≥ 13), moderate (9–12) or severe (≤ 8); {sizes}. "
                  "D-dimer was measured on admission (laboratory normal range 0–0.5 mg/L FEU). Values are median "
                  "(interquartile range). p: Kruskal–Wallis test across the three groups. Pairwise comparisons are in "
                  "Table 2b. FEU, fibrinogen-equivalent units; GCS, Glasgow Coma Scale.")
        pairs = (f"All {n} patients; groups as in Table 2a. Pair columns: Mann–Whitney U test between two GCS groups, "
                 "Holm-adjusted across the three comparisons. Spearman ρ: how strongly D-dimer rises with the ordered "
                 "GCS group, from mild to moderate to severe (1 = perfectly in step); 95% CI from "
                 f"{r['n_draws']} bootstrap resamples of the patients. A non-significant pair means no difference was "
                 "detected, not that the groups are alike. CI, confidence interval; GCS, Glasgow Coma Scale.")
        return {"groups": ("Table 2a, D-dimer row. D-dimer by neurological severity on admission.", groups),
                "pairs": ("Table 2b, D-dimer rows. Pairwise comparisons of D-dimer between neurological severity groups, and how "
                          "closely D-dimer tracks severity.", pairs)}

    def marker_by_severity_table(self, column: str = "d_dimer_admission"):
        r = self.marker_by_severity(column)
        return EnhancedTemporary._show(r["groups"], *self._marker_texts(r)["groups"])

    def marker_by_severity_pairs(self, column: str = "d_dimer_admission"):
        r = self.marker_by_severity(column)
        return EnhancedTemporary._show(r["pairs"], *self._marker_texts(r)["pairs"])


    #🟧🟧🟧 CORRELATIONS — what is D-dimer (models.ADDED_VALUE_OF) linked to at admission? (notebook 3.3: Figure 6)
    CORRELATION_LABELS = {"volume_abc2_cm3": "Hematoma volume, ABC/2", "volume_semiauto_cm3": "Hematoma volume, semi-automatic",
                          "GCS_admission": "GCS on admission (lower = worse)", "ICH_score_admission": "ICH score",
                          "age": "Age"}

    @_once
    def _correlations(self, marker, others):
        # Spearman ρ (rank correlation), patients with every value. 95% CI: 1000 bootstrap draws (seed as
        #   inference; the same draws for every row), percentiles. Holm p: Spearman's p, Holm across the rows.
        from statsmodels.stats.multitest import multipletests
        from heavy_machinery.inferential_multivariate import ModelValidation
        from library_of_stones import models
        marker = marker or models.ADDED_VALUE_OF
        f = self.df[[marker, *others]].astype(float).dropna()
        draws = ModelValidation._resample_indices(len(f), BOOT_DRAWS)
        rows = []
        for col in others:
            a, b = f[marker].to_numpy(), f[col].to_numpy()
            rho, p = spearmanr(a, b)
            boot = [spearmanr(a[i], b[i]).statistic for i in draws]
            rows.append(dict(col=col, rho=float(rho), lo=float(np.nanpercentile(boot, 2.5)),
                             hi=float(np.nanpercentile(boot, 97.5)), p=p))
        for row, q in zip(rows, multipletests([r["p"] for r in rows], method="holm")[1]):
            row["holm"] = q
        return dict(marker=marker, rows=rows, n=len(f), n_draws=len(draws))

    def correlations(self, marker: str | None = None,
                     others=("volume_abc2_cm3", "volume_semiauto_cm3", "GCS_admission", "ICH_score_admission", "age")):
        r = self._correlations(marker, others)
        return pd.DataFrame([{"Characteristic": self.CORRELATION_LABELS.get(x["col"], x["col"]),
                              "Spearman ρ (95% CI)": self._est(x["rho"], x["lo"], x["hi"], d=2, sign=True).replace("-", "−"),
                              "Holm p": _p(x["holm"])} for x in r["rows"]])

    def _correlation_texts(self, r):
        """Title and full legend of the values behind Figure 6 (abbreviations last)."""
        n, k = r["n"], len(r["rows"])
        common = (f"All {n} patients. Spearman ρ between admission D-dimer and each variable: above 0, D-dimer is higher "
                  "when the variable is higher; GCS is lower in worse neurological status, so a negative ρ means higher "
                  f"D-dimer with worse status. 95% CI from {r['n_draws']} bootstrap resamples of the patients. Holm p: "
                  f"Spearman test, Holm-adjusted across the {k} correlations. Hematoma volume by ABC/2 and by "
                  "semi-automatic segmentation on the admission CT; the ICH score includes GCS, hematoma volume, IVH, infratentorial origin "
                  "and age, so it overlaps the other rows. CI, confidence interval; CT, computed "
                  "tomography; GCS, Glasgow Coma Scale; ICH, intracerebral hemorrhage; IVH, intraventricular hemorrhage.")
        return {"table": ("Values of Figure 6. Correlation of D-dimer with hematoma volume, neurological status and age.", common)}

    def correlations_table(self, marker: str | None = None,
                           others=("volume_abc2_cm3", "volume_semiauto_cm3", "GCS_admission", "ICH_score_admission", "age")):
        return EnhancedTemporary._show(self.correlations(marker, others),
                                       *self._correlation_texts(self._correlations(marker, others))["table"])



    #🟧🟧🟧 IVH AND AGREEMENT — do the two methods disagree more when blood is in the ventricles? (notebook 3.8: Figure 11)
    def _ivh_agreement_frame(self, manual, semiauto, modifier):
        """ABC/2, semi-auto, modifier 0/1, log ratio r = ln(semi / ABC2) and log mean volume; both volumes > 0."""
        from heavy_machinery.inferential_multivariate import YlivertainenInferenceMultivariate as Inf
        m, _ = Inf._encode_target(self.df[modifier], None)
        f = pd.DataFrame({"a": self.df[manual].astype(float), "s": self.df[semiauto].astype(float), "m": m}).dropna()
        f = f[(f["a"] > 0) & (f["s"] > 0)]
        return f.assign(r=np.log(f["s"] / f["a"]), size=np.log((f["s"] + f["a"]) / 2))

    def ivh_agreement(self, manual: str = "volume_abc2_cm3", semiauto: str = "volume_semiauto_cm3",
                      modifier: str = "IVH") -> pd.DataFrame:
        # Rows 1–2: ratio Bland–Altman (_ba_ratio) within each modifier group.
        # Mean: linear regression r = b0 + b1·modifier + b2·ln(mean volume); exp(b1) = how many times larger the
        #   semi/ABC2 ratio is with the modifier, at the same hematoma volume (IVH hematomas are larger, a confounder).
        # Spread: Brown–Forsythe test (Levene, group medians) on the residuals of r ~ ln(mean volume); effect =
        #   SD of those residuals with / without, > 1 = the methods disagree more with the modifier.
        # Holm p: within the families declared in models.HOLM_FAMILIES (row keys 'mean', 'spread').
        import statsmodels.api as sm
        from scipy.stats import levene
        f = self._ivh_agreement_frame(manual, semiauto, modifier)
        rows = []
        for level, label in ((0, f"without {modifier}"), (1, f"with {modifier}")):
            g = f[f["m"] == level]
            ba = self._ba_ratio(g["a"], g["s"])
            rows.append({"comparison": label, "n": len(g), "mean ratio (95% CI)": self._est(*ba["mean"], d=2),
                         "lower limit (95% CI)": self._est(*ba["lower"], d=2),
                         "upper limit (95% CI)": self._est(*ba["upper"], d=2), "effect (95% CI)": "—", "p": "—"})
        fit = sm.OLS(f["r"], sm.add_constant(f[["m", "size"]])).fit()
        lo, hi = fit.conf_int().loc["m"]
        resid = sm.OLS(f["r"], sm.add_constant(f[["size"]])).fit().resid
        with_, without = resid[f["m"] == 1], resid[f["m"] == 0]
        p = {"mean": float(fit.pvalues["m"]), "spread": float(levene(with_, without, center="median").pvalue)}
        sd_ratio = with_.std(ddof=1) / without.std(ddof=1)
        rows += [{"comparison": f"mean ratio, with vs without {modifier} (size-adjusted)", "n": len(f),
                  "effect (95% CI)": self._est(np.exp(fit.params["m"]), np.exp(lo), np.exp(hi), d=2), "p": self._p(p["mean"])},
                 {"comparison": f"spread of the ratio, with vs without {modifier}", "n": len(f),
                  "effect (95% CI)": f"SD × {sd_ratio:.2f}", "p": self._p(p["spread"])}]
        rows = [{"comparison": r["comparison"], "n": r["n"], "mean ratio (95% CI)": "—", "lower limit (95% CI)": "—",
                 "upper limit (95% CI)": "—", **r} for r in rows]
        holm = self._holm_column("ivh_agreement", p, modifier)
        return self._with_holm(rows, ["", "", "mean", "spread"], holm)


    @staticmethod
    def _ba_ratio(abc2, semi):
        """Ratio Bland–Altman (semi / ABC/2), patients with 0 mL left out; each value (estimate, 95% CI low, high), plus n.
        One formula for Figures 8, 11 and S1 and the agreement tables.

        r = ln(semi / ABC/2). Mean ratio exp(mean r), CI from the t distribution. Limits exp(mean r ± 1.96·SD r),
        exact CI (Carkeet 2015): mean r ± SD r · q/√n, q the 2.5% and 97.5% points of the noncentral t
        (n − 1 df, noncentrality 1.96·√n). Back-transformed from the log scale.
        """
        from scipy.stats import nct, t
        abc2, semi = np.asarray(abc2, dtype=float), np.asarray(semi, dtype=float)
        keep = (abc2 > 0) & (semi > 0)
        r = np.log(semi[keep] / abc2[keep])
        n, m, sd = len(r), r.mean(), r.std(ddof=1)
        half = t.ppf(0.975, n - 1) * sd / np.sqrt(n)
        q = nct.ppf([0.025, 0.975], n - 1, 1.96 * np.sqrt(n)) * sd / np.sqrt(n)
        e = lambda *v: tuple(float(np.exp(x)) for x in v)
        return {"mean": e(m, m - half, m + half), "lower": e(m - 1.96 * sd, m - q[1], m - q[0]),
                "upper": e(m + 1.96 * sd, m + q[0], m + q[1]), "n": n}

#🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧 EnhancedTemporary

# Style of Supplementary Figure S1 (not the pipeline profile): frameless, light grid, grey axis text.
# ManuscriptFigures sets its own.
BLUE, ORANGE = "#4C78A8", "#E08A2C"
GRID, AXIS_TEXT, REFERENCE = "#E8E8E8", "#555555", "#999999"


def _num(value, decimals) -> str:
    """Fixed decimals; "auto" drops a trailing .0 (GCS 13, ICH score 1.5)."""
    if decimals == "auto":
        return f"{value:.1f}".removesuffix(".0")
    return f"{value:.{decimals}f}".replace("-", "−")


def _p(p) -> str:
    """p as Tables 2a, 2b and 3a print it: 0.20 (two decimals from 0.01), 0.004 (three below 0.01), < 0.001. Kept at three decimals just
    under 0.05 (0.048, not 0.05), so a significant p never prints as the threshold itself."""
    if p < 0.001:
        return "< 0.001"
    return f"{p:.3f}" if p < 0.01 or 0.045 <= p < 0.05 else f"{p:.2f}"


def _boot_p(diff) -> float:
    """Two-sided paired bootstrap p: twice the smaller share of draws on either side of 0, at most 1."""
    return float(min(1.0, 2 * min((diff <= 0).mean(), (diff >= 0).mean())))


def _p3(p) -> str:
    """Model and discrimination p as Tables 3b, 4 and 5 print it: three decimals, < 0.001."""
    return "< 0.001" if p < 0.001 else f"{p:.3f}"



def _est(est, lo, hi, decimals=2) -> str:
    sep = " to " if lo < 0 else "–"                     # "−0.10–0.10" would read as a range from minus
    return f"{_num(est, decimals)} ({_num(lo, decimals)}{sep}{_num(hi, decimals)})"





def _unify(ax, xgrid=False):
    """Frameless axes, no tick marks, light grid (both axes for scatter plots), grey axis text."""
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(which="both", length=0, colors=AXIS_TEXT)
    ax.grid(axis="y", color=GRID, lw=0.7)
    if xgrid:
        ax.grid(axis="x", color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    ax.xaxis.label.set_color(AXIS_TEXT)
    ax.yaxis.label.set_color(AXIS_TEXT)


def _log_ticks(axis, ticks, lo=0.0, hi=float("inf")):
    """Plain-number ticks (0.1, 1, 10) on a log axis; with lo and hi, only those near the data range."""
    from matplotlib.ticker import FixedFormatter, FixedLocator, NullLocator
    ticks = [t for t in ticks if lo / 1.5 <= t <= hi * 1.5]
    axis.set_major_locator(FixedLocator(ticks))
    axis.set_major_formatter(FixedFormatter([f"{t:g}" for t in ticks]))
    axis.set_minor_locator(NullLocator())


class EnhancedTemporary:
    """Table 1, the patient flow (Figure 1) and inter-reader agreement (Supplementary Table S3, Figure S1)."""

    def __init__(self, df: pd.DataFrame, plots=None):
        self.df = df
        self.plots = plots   # the workspace's YlivertainenPlotStyle; without it figures use matplotlib defaults

    @staticmethod
    def _show(obj, title, caption):
        """The object, then its bold title and caption below it, as one notebook output."""
        import marimo as mo
        return mo.vstack([obj, mo.md(f"**{title}**\n\n{caption}")])

    def _style(self):
        """The profile's SciencePlots context (fonts, sizes); plain matplotlib without plots."""
        return self.plots.style_context() if self.plots is not None else contextlib.nullcontext()

    def _finish(self, fig):
        """Keep the profile's style when the notebook renders the figure later; close it so it shows once."""
        import matplotlib.pyplot as plt
        from heavy_machinery.design.style import _render_in_style
        if self.plots is not None:
            _render_in_style(fig, self.plots)
        plt.close(fig)
        return fig

    #🟧🟧🟧 COHORT — who is in the cohort? (notebook 3.1: Table 1, Figure 1)
    # Table 1 rows (each label names its own format): (label, column, how it is summarised, decimals, short name for the missing-data sentence).
    # "section" rows are headers; "levels" splits an ordered column into one n (%) row per group.
    Q1_ROWS = [
        ("Demographics", None, "section", None, None),
        ("  Age, years, mean ± SD", "age", "mean_sd", 1, "age"),
        ("  Male sex, n (%)", "male", "n_pct", None, "sex"),
        ("Clinical presentation", None, "section", None, None),
        ("  GCS on admission, median (IQR)", "GCS_admission", "median_iqr", "auto", "GCS"),
        ("GCS_group_admission", "GCS_group_admission", "levels", None, None),
        ("  ICH score, median (IQR)", "ICH_score_admission", "median_iqr", "auto", "ICH score"),
        ("Admission CT", None, "section", None, None),
        ("  Hematoma volume, ABC/2, mL, median (IQR); range", "volume_abc2_cm3", "median_iqr_range", 1, "ABC/2 volume"),
        ("  Hematoma volume, semi-automatic, mL, median (IQR); range", "volume_semiauto_cm3", "median_iqr_range", 1, "semi-automatic volume"),
        ("  Intraventricular hemorrhage, n (%)", "IVH", "n_pct", None, "IVH"),
        ("  Infratentorial hemorrhage, n (%)", "infratentorial_location_ICH", "n_pct", None, "infratentorial location"),
        ("Laboratory", None, "section", None, None),
        ("  D-dimer, mg/L, median (IQR)", "d_dimer_admission", "median_iqr", 2, "D-dimer"),
        ("Outcome", None, "section", None, None),
        ("  In-hospital death, n (%)", "died", "n_pct", None, "death"),
    ]
    Q1_GCS_LEVELS = {"mild": "    Mild impairment (≥ 13), n (%)", "moderate": "    Moderate impairment (9–12), n (%)",
                     "severe": "    Severe impairment (≤ 8), n (%)"}

    @staticmethod
    def q1_selection(excluded: pd.DataFrame, volumes=("AxBxC/2 ml", "semi automatic bez IVH"),
                     admission=("D dimēri iestājoties", "GKS iestājoties")) -> list[tuple[str, int]]:
        """Exclusions before the data file, from the excluded-patients sheet: each patient counted once, in order.

        No volume → volumetry not done; a volume but D-dimer or GCS missing → not recorded. The third count is the
        remainder: patients with a volume and complete admission data who are still on the excluded sheet. The sheet
        has no reason column; the manuscript reports them as traumatic hemorrhage.
        """
        has_volume = excluded[list(volumes)].notna().any(axis=1)
        complete = excluded[list(admission)].notna().all(axis=1)
        return [("CT volumetry not performed", int((~has_volume).sum())),
                ("Admission D-dimer or GCS not recorded", int((has_volume & ~complete).sum())),
                ("Traumatic hemorrhage on record and CT review", int((has_volume & complete).sum()))]

    def q1(self, row_filter_log: pd.DataFrame, selection: list[tuple[str, int]] | None = None):
        """Table 1 (overall) and the patient flow: ``selection`` (exclusions before the data file, see
        ``q1_selection``) and then the cleaning row-filter log."""
        df = self.df
        n = len(df)
        rows, missing = [], []
        for label, col, how, decimals, short in self.Q1_ROWS:
            if how == "section":
                rows.append((label, ""))
                continue
            s = df[col]
            if short and s.isna().any():
                missing.append(f"{short} {int(s.isna().sum())}")
            s = s.dropna()
            if how == "levels":
                for level, level_label in self.Q1_GCS_LEVELS.items():
                    k = int((s == level).sum())
                    rows.append((level_label, f"{k} ({k / len(s) * 100:.1f})"))
            elif how == "n_pct":
                k = int(s.astype(bool).sum())
                rows.append((label, f"{k} ({k / len(s) * 100:.1f})"))
            elif how == "mean_sd":
                st = YlivertainenDDA._stats_continuous(s.astype(float))
                rows.append((label, f"{_num(st['mean'], decimals)} ± {_num(st['std'], decimals)}"))
            else:
                st = YlivertainenDDA._stats_continuous(s.astype(float))
                text = f"{_num(st['median'], decimals)} ({_num(st['q1'], decimals)}–{_num(st['q3'], decimals)})"
                if how == "median_iqr_range":
                    lo = _num(st["min"], 2 if st["min"] < 1 else decimals)
                    text += f"; range {lo}–{_num(st['max'], decimals)}"
                rows.append((label, text))
        years = f"{int(df['year'].min())}–{int(df['year'].max())}"
        missing_text = f"Missing values: {', '.join(missing)}." if missing else "No variable had missing values."

        log = row_filter_log.loc[row_filter_log["active"].astype(bool)]
        flow = pd.DataFrame({"Step": log["name"].to_numpy(), "n before": log["rows_before"].astype(int).to_numpy(),
                             "Excluded": log["rows_removed"].astype(int).to_numpy(),
                             "n after": log["rows_after"].astype(int).to_numpy(), "Criterion": log["note"].to_numpy()})
        selection = [(reason, k) for reason, k in (selection or []) if k > 0]
        exclusions = selection + [(r["Criterion"] or r["Step"], int(r["Excluded"])) for _, r in flow.iterrows()
                                  if r["Excluded"] > 0]
        identified = (int(flow["n before"].iloc[0]) if len(flow) else n) + sum(k for _, k in selection)

        self.q1_results = {
            "cohort": pd.DataFrame(rows, columns=["Characteristic", f"n = {n}"]),
            "cohort_title": f"Table 1. Baseline characteristics of the study population (n = {n}).",
            "cohort_caption": (f"All {n} adults with spontaneous intracerebral hemorrhage admitted {years} and included "
                               "in the analysis. Each row names its own summary; the two hematoma volumes also show "
                               "the full range (minimum–maximum), and percentages are of all "
                               f"{n} patients. GCS groups: mild, "
                               "≥ 13; moderate, 9–12; severe, ≤ 8. Hematoma volume was measured on the admission CT "
                               "with the ABC/2 formula and with semi-automatic segmentation; GCS, ICH score and D-dimer "
                               f"were recorded on admission. {missing_text} "
                               "CT, computed tomography; GCS, Glasgow Coma Scale; ICH, intracerebral hemorrhage; "
                               "IQR, interquartile range; SD, standard deviation."),
            "flow_identified": identified,
            "flow_exclusions": exclusions,
            "flow_title": "Figure 1. Flow of patients through the study.",
            "flow_caption": ("Selection of the study population, following STROBE. Top box: all patients with "
                             f"spontaneous ICH admitted {years} "
                             + ("identified from hospital records (ICD-10 I61–I62)" if selection else "in the data file")
                             + f" (n = {identified}). "
                             + ("Side box: each exclusion with its count, in the order the criteria were applied. "
                                if exclusions else "No patient was excluded by the current criteria. ") +
                             f"Bottom box: the {n} patients included in every analysis. "
                             "ICH, intracerebral hemorrhage; STROBE, Strengthening the Reporting of Observational "
                             "Studies in Epidemiology."),
        }
        self.q1_results["flow_figure"] = self._q1_flow_figure(identified, exclusions, n, years)

    # Flow chart stages: the box drawn after an exclusion (left label, box text). Exclusions not listed here are
    #   merged into one side box before the final "Included" box.
    FLOW_STAGES = {"CT volumetry not performed": ("Measurement", "CT hematoma volumetry performed\n(ABC/2 and semi-automatic)"),
                   "Admission D-dimer or GCS not recorded": ("Eligibility", "Complete admission data")}

    FLOW_SHORT = {"Traumatic hemorrhage on record and CT review": "Traumatic hemorrhage",
                  "Repeat admission of an included patient": "Repeat admission"}

    def _q1_flow_figure(self, identified, exclusions, included, years):
        """STROBE flow chart: one stage per exclusion (stage label left, exclusion box right), the included cohort
        highlighted, then survived / died in hospital when the data has a `died` column."""
        import matplotlib.pyplot as plt
        from matplotlib.patches import FancyBboxPatch
        light, dark, edge = "#EEF2F5", "#91AEC4", "black"
        stages = [("Identification", f"Patients admitted with spontaneous ICH\n(ICD-10 I61–I62), {years}", identified, [])]
        remaining, pending = identified, []
        for reason, k in exclusions:
            remaining -= k
            pending.append((reason, k))
            if reason in self.FLOW_STAGES:
                label, text = self.FLOW_STAGES[reason]
                stages.append((label, text, remaining, pending))
                pending = []
        stages.append(("Analysis", "Included in the analysis", included, pending))
        died = self.df["died"].astype(bool) if "died" in self.df else None
        low = lambda r: r[0].lower() + r[1:] if r[1:2].islower() else r   # "CT ..." keeps its capitals
        step, line = 1.5, 0.24
        height = lambda text: 0.16 + line * (text.count("\n") + 1)
        rows = len(stages) + (died is not None)
        extra = 0.85   # each further exclusion at one stage gets its own side box, one below the other
        ys_main = [step * (rows - 1) + extra * sum(max(len(e) - 1, 0) for *_, e in stages)]
        for *_, e in stages[1:]:
            ys_main.append(ys_main[-1] - step - extra * max(len(e) - 1, 0))
        # balanced wrap: the narrowest width that still needs as few lines as width 30 ("Excluded: CT volumetry / not performed")
        wrap = lambda t: min((textwrap.wrap(t, w) for w in range(30, 10, -1)), key=lambda ls: (len(ls), max(map(len, ls))))
        with self._style():
            top, base = ys_main[0] + 0.45, -0.4
            fig, ax = plt.subplots(figsize=(5.4, 5.4 * (top - base) / 10))   # at this width the 8 pt text fills the boxes
            fig.subplots_adjust(0, 0, 1, 1)
            ax.set_axis_off()
            ax.set_xlim(0, 10)
            ax.set_ylim(base, top)
            arrow = {"arrowstyle": "-|>", "linewidth": 1.0, "color": edge, "shrinkA": 0, "shrinkB": 0, "mutation_scale": 9}

            def box(x, y, w, text, face, bold_first=False):
                h = height(text)
                ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.08",
                                            facecolor=face, edgecolor=edge, linewidth=1.0))
                first, *rest = text.split("\n")
                if bold_first:
                    ax.text(x, y + line / 2, first, ha="center", va="center", fontweight="bold")
                    ax.text(x, y - line / 2, "\n".join(rest), ha="center", va="center")
                else:
                    ax.text(x, y, text, ha="center", va="center", linespacing=1.25)
                return h

            xm, wm, xs, ws = 3.55, 4.1, 8.0, 3.6
            bottom = None
            for i, (label, text, n, excl) in enumerate(stages):
                y = ys_main[i]
                last = i == len(stages) - 1
                h = box(xm, y, wm, f"{text}\nn = {n}", dark if last else light, bold_first=last)
                ax.text(0.1, y, label, ha="left", va="center", style="italic", color="#555555")
                if bottom is not None:
                    ax.annotate("", xy=(xm, y + h / 2), xytext=(xm, bottom), arrowprops=arrow)
                    short = lambda r: low(self.FLOW_SHORT.get(r, r))
                    mid, span = (bottom + y + h / 2) / 2, extra * (len(excl) - 1)
                    for j, (r, k) in enumerate(excl):   # one exclusion reason per side box
                        ys = mid + span / 2 - j * extra
                        ax.annotate("", xy=(xs - ws / 2, ys), xytext=(xm, ys), arrowprops=arrow)
                        box(xs, ys, ws, "\n".join(wrap("Excluded: " + short(r))) + f"\nn = {k}", "white")
                bottom = y - h / 2
            if died is not None:
                k = int(died.sum()); m = len(died) - k
                for x, text in ((xm - wm / 4 - 0.07, f"Survived\nn = {m} ({100 * m / len(died):.0f}%)"),
                                (xm + wm / 4 + 0.07, f"Died in hospital\nn = {k} ({100 * k / len(died):.0f}%)")):
                    h = box(x, 0, wm / 2 - 0.14, text, "white")
                    ax.annotate("", xy=(x, h / 2), xytext=(xm, bottom), arrowprops=arrow)
        return self._finish(fig)

    def q1_table_cohort(self):
        r = self.q1_results
        return self._show(r["cohort"], r["cohort_title"], r["cohort_caption"])


    def q1_plot_flow(self):
        r = self.q1_results
        return self._show(r["flow_figure"], r["flow_title"], r["flow_caption"])

    #🟧🟧🟧 RATIO BLAND–ALTMAN — same formula as Figures 8 and 11; this panel draws Figure S1
    _ba_ratio = staticmethod(IchAnalyses._ba_ratio)   # one formula: IchAnalyses._ba_ratio



    @staticmethod
    def _ratio_panel(ax, size, ratio, ba, ylabel):
        """One ratio Bland–Altman panel: dots, mean and limits with CI bands, values at the right, log axes."""
        ax.scatter(size, ratio, s=11, color=BLUE, edgecolor="none", alpha=0.85, zorder=3)
        ax.set_xscale("log")
        ax.set_yscale("log")
        _log_ticks(ax.xaxis, [0.01, 0.1, 1, 10, 100, 1000], size.min(), size.max())
        lo_y = min(ratio.min(), ba["lower"][1])
        hi_y = max(ratio.max(), ba["upper"][2])
        _log_ticks(ax.yaxis, [0.125, 0.25, 0.5, 1, 2, 4, 8], lo_y, hi_y)
        ax.axhline(1, color=REFERENCE, lw=0.9, ls=":")
        for key in ("mean", "lower", "upper"):
            est, lo, hi = ba[key]
            is_mean = key == "mean"
            ax.axhspan(lo, hi, color="#D9D9D9" if is_mean else "#FBE3C8", alpha=0.7, lw=0, zorder=1)
            ax.axhline(est, color="black" if is_mean else ORANGE, lw=1.1, ls="-" if is_mean else "--", zorder=2)
            ax.text(1.02, est, f"{est:.2f}\n({lo:.2f}–{hi:.2f})", transform=ax.get_yaxis_transform(),
                    va="center", fontsize=6.5, color=AXIS_TEXT)
        ax.set_xlabel("Mean of the two volumes, mL (log axis)")
        ax.set_ylabel(ylabel)


    #🟧🟧🟧 READERS — do two readers measure the same volume? (notebook 3.5: Supplementary Table S3, Figure S1)
    @staticmethod
    def _icc21(x):
        """ICC(2,1): two-way random effects, absolute agreement, single rater (Shrout and Fleiss, 1979).
        x is patients × readers."""
        n, k = x.shape
        m = x.mean()
        ms_rows = k * ((x.mean(1) - m) ** 2).sum() / (n - 1)
        ms_cols = n * ((x.mean(0) - m) ** 2).sum() / (k - 1)
        ms_err = ((x - x.mean(1, keepdims=True) - x.mean(0, keepdims=True) + m) ** 2).sum() / ((n - 1) * (k - 1))
        return float((ms_rows - ms_err) / (ms_rows + (k - 1) * ms_err + k * (ms_cols - ms_err) / n))

    READER_PAIRS = {"ABC/2": ("volume_abc2_cm3", "volume_abc2_r2_cm3"),
                    "Semi-automatic": ("volume_semiauto_cm3", "volume_semiauto_r2_cm3")}

    def q2_readers(self, pairs: dict | None = None, n_boot: int = 2000, seed: int = 20261207):
        """Inter-reader agreement per method: ICC(2,1) on log and on mL volume (percentile bootstrap 95% CI over
        patients) and ratio Bland–Altman, reader 2 / reader 1, with the same exact limits as the method comparison."""
        pairs = pairs or self.READER_PAIRS
        rng = np.random.default_rng(seed)
        raw = {}
        for method, (c1, c2) in pairs.items():
            x = self.df[[c1, c2]].astype(float).to_numpy()
            x = x[(x > 0).all(axis=1)]
            idx = rng.integers(0, len(x), (n_boot, len(x)))
            icc = {}
            for scale, v in (("log", np.log(x)), ("ml", x)):
                draws = [self._icc21(v[i]) for i in idx]
                icc[scale] = (self._icc21(v), *np.percentile(draws, [2.5, 97.5]))
            raw[method] = {"n": len(x), "icc_log": icc["log"], "icc_ml": icc["ml"],
                           "ba": self._ba_ratio(x[:, 0], x[:, 1]), "size": x.mean(axis=1), "ratio": x[:, 1] / x[:, 0]}
        ici = lambda v: f"{v[0]:.3f} ({v[1]:.3f}–{v[2]:.3f})"
        rows = [("n", *(str(r["n"]) for r in raw.values())),
                ("Reliability", "", ""),
                ("  ICC(2,1), log volume (95% CI)", *(ici(r["icc_log"]) for r in raw.values())),
                ("  ICC(2,1), mL (95% CI)", *(ici(r["icc_ml"]) for r in raw.values())),
                ("Ratio Bland–Altman, reader 2 / reader 1", "", ""),
                ("  Mean ratio (95% CI)", *(_est(*r["ba"]["mean"]) for r in raw.values())),
                ("  Lower limit of agreement (95% CI)", *(_est(*r["ba"]["lower"]) for r in raw.values())),
                ("  Upper limit of agreement (95% CI)", *(_est(*r["ba"]["upper"]) for r in raw.values()))]
        n = max(r["n"] for r in raw.values())
        readers = ("Reader 1 made the measurements used in every other analysis; reader 2, an experienced "
                   "radiologist, measured the same admission CTs independently, blinded to reader 1. ")
        self.q2r_results = {
            "raw": raw,
            "readers": pd.DataFrame(rows, columns=["Measure", *raw]),
            "readers_title": f"Supplementary Table S3. Inter-reader agreement of hematoma volume (n = {n}).",
            "readers_caption": (f"All {n} patients, each measured twice with each method. {readers}ICC(2,1): "
                                "two-way random effects, absolute agreement, single reader (Shrout and Fleiss, 1979; "
                                "Koo and Li, 2016); 1 = identical volumes. It is shown on the log scale, where the "
                                "disagreement does not grow with hematoma size, and in mL; 95% CIs from a percentile "
                                f"bootstrap over patients ({n_boot} resamples). Ratio Bland–Altman as in the method "
                                "comparison: the mean ratio, reader 2 / reader 1, with a t-based 95% CI, and the 95% "
                                "limits of agreement with exact 95% CIs (Carkeet, 2015). A ratio of 1 means both "
                                "readers give the same volume. CI, confidence interval; ICC, intraclass correlation "
                                "coefficient."),
            "figure_title": "Supplementary Figure S1. Inter-reader agreement of hematoma volume for each method.",
            "figure_caption": (f"All {n} patients; each dot is one patient. Ratio Bland–Altman plots of reader 2 / "
                               "reader 1 against the mean of the two readers' volumes: (a) ABC/2, (b) semi-automatic "
                               f"segmentation. {readers}Solid line, mean ratio; dashed orange lines, 95% limits of "
                               "agreement; shaded bands, their 95% CIs (mean ratio, t distribution; limits, exact "
                               "method of Carkeet); dotted line, perfect agreement (ratio 1). Values at the right are "
                               "estimates (95% CI). All axes are logarithmic. CI, confidence interval."),
        }
        self.q2r_results["figure"] = self._q2_readers_figure(raw)

    def _q2_readers_figure(self, raw):
        import matplotlib.pyplot as plt
        with self._style():
            fig, axes = plt.subplots(1, len(raw), figsize=(7.2, 3.0), gridspec_kw={"wspace": 0.5})
            for ax, (method, r), letter in zip(axes, raw.items(), "ab"):
                self._ratio_panel(ax, r["size"], r["ratio"], r["ba"], f"{method}, reader 2 / reader 1 (log axis)")
                _unify(ax, xgrid=True)
                ax.text(-0.2, 1.03, letter, transform=ax.transAxes, fontweight="bold")
            # one scale for both methods, so the readers' spread can be compared by eye
            lims = [(min(a.get_xlim()[0] for a in axes), max(a.get_xlim()[1] for a in axes)),
                    (min(a.get_ylim()[0] for a in axes), max(a.get_ylim()[1] for a in axes))]
            for ax in axes:
                ax.set_xlim(*lims[0]); ax.set_ylim(*lims[1])
                _log_ticks(ax.xaxis, [0.01, 0.1, 1, 10, 100, 1000], *lims[0])
                _log_ticks(ax.yaxis, [0.125, 0.25, 0.5, 1, 2, 4, 8], *lims[1])
        return self._finish(fig)

    def q2_table_readers(self):
        r = self.q2r_results
        return self._show(r["readers"], r["readers_title"], r["readers_caption"])

    def q2_plot_readers(self):
        r = self.q2r_results
        return self._show(r["figure"], r["figure_title"], r["figure_caption"])


#🟧🟧🟧 MANUSCRIPT FIGURES — Figures 4–11 of the Diagnostics paper (n = 123).
class ManuscriptFigures:
    """Each figure_N() returns the matplotlib figure of the paper's Figure N; nothing is written to disk.
    The forests (Figures 7 and 9) take the same saved, validated results the tables use."""
    BLUE, ORANGE, GREY, PURPLE, NAVY = "#2F6DB5", "#E08A2E", "#A3A7AE", "#7B5EA7", "#1F3F8F"
    INK, SOFT, GRID = "#222222", "#5A5A5A", "#E6E6E6"
    GREEN_BG, RED_BG, GREEN_TX, RED_TX = "#EAF4EA", "#FBEAE8", "#2E7D32", "#B3261E"
    LEVELS = ("mild", "moderate", "severe")
    RC = {"font.family": ["Arial", "DejaVu Sans"], "font.size": 10, "axes.edgecolor": "#888888", "axes.linewidth": 0.8,
          "xtick.color": SOFT, "ytick.color": SOFT, "axes.labelcolor": SOFT, "svg.fonttype": "none"}

    def __init__(self, df: pd.DataFrame):
        self.df = df
        self.death = IchAnalyses(df, "died")
        self.gcs = IchAnalyses(df, "GCS_group_admission")
        self.group = df["GCS_group_admission"].astype(str)
        self.names = [f"{lvl.capitalize()} (n = {(self.group == lvl).sum()})" for lvl in self.LEVELS]

    # ---- shared drawing pieces
    _p = staticmethod(_p3)

    @staticmethod
    def _clean(ax, left=True):
        for side in ("top", "right") + (() if left else ("left",)):
            ax.spines[side].set_visible(False)
        ax.tick_params(length=0)

    @staticmethod
    def _strip_box(ax, x, values, colour, marker, rng, w=0.32):
        # Box = IQR, thick line = median, every patient as a jittered point.
        import matplotlib.pyplot as plt
        v = np.asarray(values, dtype=float)
        v = v[~np.isnan(v)]
        q1, med, q3 = np.percentile(v, [25, 50, 75])
        ax.add_patch(plt.Rectangle((x - w / 2, q1), w, q3 - q1, facecolor=colour, alpha=0.18, edgecolor=colour, lw=1))
        ax.hlines(med, x - w / 2, x + w / 2, color=colour, lw=2)
        ax.scatter(x + rng.uniform(-w / 2, w / 2, len(v)), v, s=14, color=colour, marker=marker, alpha=0.85, lw=0, zorder=3)

    def _legend_below(self, fig, handles, labels, y=-0.02, x=0.06):
        fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(x, y), ncol=len(handles), frameon=False,
                   handletextpad=0.5, columnspacing=1.6, fontsize=9, labelcolor=self.INK)

    def _figure(self, draw):
        import matplotlib.pyplot as plt
        with plt.rc_context(self.RC):
            fig = draw()
        plt.close(fig)   # returned for display, not left open in pyplot
        return fig

    # ---- Figure 4: hematoma volume by GCS group
    def figure_4(self):
        def draw():
            import matplotlib.pyplot as plt
            from matplotlib.lines import Line2D
            rng = np.random.default_rng(7)
            fig, ax = plt.subplots(figsize=(7.6, 3.6))
            for i, lvl in enumerate(self.LEVELS):
                sub = self.df[self.group == lvl]
                self._strip_box(ax, i - 0.2, sub["volume_abc2_cm3"].clip(lower=0.05), self.BLUE, "o", rng)
                self._strip_box(ax, i + 0.2, sub["volume_semiauto_cm3"].clip(lower=0.05), self.ORANGE, "^", rng)
            ax.set_yscale("log"); _log_ticks(ax.yaxis, [0.1, 1, 10, 100]); ax.set_ylim(0.05, 250)
            ax.set_xticks(range(3), self.names); ax.set_xlim(-0.6, 2.6)
            ax.set_ylabel("Volume, mL (log axis)"); ax.grid(axis="y", color=self.GRID); ax.set_axisbelow(True)
            self._clean(ax, left=False)
            self._legend_below(fig, [Line2D([], [], marker="o", ls="", color=self.BLUE),
                                     Line2D([], [], marker="^", ls="", color=self.ORANGE)], ["ABC/2", "Semi-automatic"])
            return fig
        return self._figure(draw)

    # ---- Figure 5: D-dimer by GCS group
    def figure_5(self):
        def draw():
            import matplotlib.pyplot as plt
            from matplotlib.lines import Line2D
            rng = np.random.default_rng(7)
            rng.uniform(size=2 * len(self.df))   # the paper drew Figure 4's jitter from the same stream first
            fig, ax = plt.subplots(figsize=(7.6, 3.6))
            for i, lvl in enumerate(self.LEVELS):
                self._strip_box(ax, i, self.df.loc[self.group == lvl, "d_dimer_admission"].astype(float), self.PURPLE,
                                "o", rng, w=0.45)
            ax.set_yscale("log"); _log_ticks(ax.yaxis, [0.2, 0.5, 1, 2, 5, 10, 20, 50, 100]); ax.set_ylim(0.17, 120)
            ax.set_xticks(range(3), self.names); ax.set_xlim(-0.6, 2.6)
            ax.set_ylabel("D-dimer, mg/L (log axis)"); ax.grid(axis="y", color=self.GRID); ax.set_axisbelow(True)
            self._clean(ax, left=False)
            self._legend_below(fig, [Line2D([], [], marker="o", ls="", color=self.PURPLE)], ["D-dimer"])
            return fig
        return self._figure(draw)

    # ---- Figure 6: Spearman ρ of D-dimer with each finding
    SHORT_LABELS = {"volume_abc2_cm3": "ABC/2 volume", "volume_semiauto_cm3": "Semi-automatic volume",
                          "GCS_admission": "GCS on admission", "ICH_score_admission": "ICH score", "age": "Age"}

    def figure_6(self):
        rows = self.gcs._correlations(None, tuple(self.SHORT_LABELS))["rows"]

        def draw():
            import matplotlib.pyplot as plt
            from matplotlib.lines import Line2D
            fig, ax = plt.subplots(figsize=(7.2, 3.3))
            for i, r in enumerate(rows):
                ax.hlines(-i, r["lo"], r["hi"], color=self.PURPLE, lw=1.6)
                ax.plot(r["rho"], -i, "o", color=self.PURPLE, ms=8)
                ax.text(1.03, -i, _p(r["holm"]), transform=ax.get_yaxis_transform(), va="center", color=self.INK)
            ax.text(1.03, 0.7, "Holm p", transform=ax.get_yaxis_transform(), va="center", color=self.INK, fontsize=9,
                    fontweight="bold")
            ax.axvline(0, color="#999999", lw=1)
            ax.set_yticks([-i for i in range(len(rows))], [self.SHORT_LABELS[r["col"]] for r in rows])
            ax.tick_params(axis="y", labelcolor=self.INK)
            ax.set_ylim(-len(rows) + 0.5, 0.9); ax.set_xlim(-0.6, 0.6); ax.set_xticks([-0.6, -0.3, 0, 0.3, 0.6])
            ax.set_xlabel("Spearman ρ with D-dimer (95% CI)"); ax.grid(axis="x", color=self.GRID); ax.set_axisbelow(True)
            self._clean(ax, left=False)
            self._legend_below(fig, [Line2D([], [], marker="o", ls="", color=self.PURPLE)], ["Spearman ρ with D-dimer"], x=0.0)
            return fig
        return self._figure(draw)

    # ---- Figures 7 and 9: adjusted odds ratios, one marker per volume model
    def _model_rows(self, inference, models, order):
        fitted = []
        for m in models:
            r = inference.results[inference.results.model_id.eq(m)]
            fitted.append({IchAnalyses.SAVED_AS.get(c, c): row for c, row in zip(r["predictor_col"], r.to_dict("records"))})
        rows = []
        for col, label in order:
            a, s = fitted[0].get(col), fitted[1].get(col) or (fitted[1].get("volume_semiauto_cm3") if col == "volume_abc2_cm3" else None)
            if a and s:
                rows.append((label, [(x["or"], x["or_ci_lo"], x["or_ci_hi"], x["p"]) for x in (a, s)]))
        return rows

    @staticmethod
    def _brant(dd):
        """Brant p of D-dimer in both models: one value when they print the same, else 'ABC/2 / semi-automatic'."""
        import re
        texts = [re.sub(r"<\s*", "< ", r["brant_p"]) for r in dd]
        nums = [0.0 if t.startswith("<") else float(t) for t in texts]
        return {"brant": texts[0] if texts[0] == texts[1] else " / ".join(texts), "brant_violated": max(nums) < 0.05}

    def _forest(self, rows, *, xmin, xmax, ticks, outcome, xlabel, steps=None, brant=None, brant_violated=True):
        """rows: (label, [(OR, lo, hi, p) ABC/2, semi-automatic]); steps: (label, [(OR, lo, hi) ABC/2, semi])."""
        import matplotlib.pyplot as plt
        from matplotlib.legend_handler import HandlerTuple
        from matplotlib.lines import Line2D
        n = len(rows) + (len(steps) if steps else 0)
        fig = plt.figure(figsize=(8.53, 1.35 + 0.427 * n + (0.45 if steps else 0)))
        ax = fig.add_axes([0.27, 0.2, 0.595, 0.65])
        lx, rx = np.log2(xmin), np.log2(xmax)
        ax.axvspan(lx, 0, color=self.GREEN_BG, zorder=0); ax.axvspan(0, rx, color=self.RED_BG, zorder=0)
        for t in ticks:
            ax.axvline(np.log2(t), color="#DADADA", lw=0.7, zorder=1)
        ax.axvline(0, color="#555555", lw=1.6, zorder=2)
        allrows = [(lab, marks, False) for lab, marks in rows] + [(lab, marks, True) for lab, marks in (steps or [])]
        ys, y = [], 0.0
        for k, (_, _, is_step) in enumerate(allrows):
            if is_step and k == len(rows):
                y -= 0.35
            ys.append(y); y -= 1
        yax = ax.get_yaxis_transform()
        for (lab, marks, is_step), y in zip(allrows, ys):
            sig = all(m[1] > 1 or m[2] < 1 for m in marks)
            for (est, lo, hi, *p), colour, mk, dy in zip(marks, (self.BLUE, self.ORANGE), ("s", "o"), (0.14, -0.14)):
                crosses = not (lo > 1 or hi < 1)
                col = self.GREY if crosses else colour
                ax.hlines(y + dy, np.log2(max(lo, xmin)), np.log2(min(hi, xmax)), color=col, lw=1.6, zorder=3)
                ax.plot(np.log2(est), y + dy, mk, color=col, ms=8, zorder=4)
                if p:
                    ax.text(1.03, y + dy, self._p(p[0]), transform=yax, va="center", fontsize=10,
                            color=self.SOFT if crosses else self.INK, fontweight="normal" if crosses else "bold")
            weight, colour = ("bold", self.INK) if sig else ("normal", self.SOFT)
            if is_step:
                ax.text(-0.42, y, "↳ " + lab, transform=yax, va="center", color=colour, fontweight=weight, fontsize=11)
            else:
                main, *sub = lab.split("\n")
                ax.text(-0.45, y + (0.1 if sub else 0), main, transform=yax, va="center", color=colour, fontweight=weight,
                        fontsize=11)
                if sub:
                    ax.text(-0.45, y - 0.22, sub[0], transform=yax, va="center", color=self.SOFT, fontsize=8.5)
        if steps:
            ysep = ys[len(rows) - 1] - 0.62
            ax.plot([-0.45, 1.13], [ysep, ysep], transform=yax, color="#999999", lw=0.8, ls=(0, (3, 2)), clip_on=False)
            ax.text(-0.45, ysep - 0.2, f"D-dimer by step (proportional odds {'violated' if brant_violated else 'not rejected'})", transform=yax, va="center",
                    color=self.SOFT, fontsize=9)
            yb = (ys[len(rows)] + ys[-1]) / 2
            ax.text(1.03, yb + 0.25, "Brant", transform=yax, va="center", color=self.SOFT, fontsize=10)
            ax.text(1.03, yb - 0.15, brant, transform=yax, va="center", color=self.INK, fontweight="bold")
        ax.set_xlim(lx, rx); ax.set_ylim(ys[-1] - 0.6, 0.6)
        ax.set_xticks([np.log2(t) for t in ticks], [f"{t:g}" for t in ticks]); ax.set_yticks([])
        ax.set_xlabel(xlabel, color=self.INK, fontsize=10.5)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.tick_params(length=0, labelsize=10)
        tr = ax.transAxes
        size = 10.5 if len(outcome) < 10 else 9.5   # the longer GCS heading must not run into its partner
        ax.text(0, 1.1, f"← Lower odds of {outcome}", transform=tr, color=self.GREEN_TX, fontsize=size, fontweight="bold")
        ax.text(0, 1.04, "OR < 1", transform=tr, color=self.GREEN_TX, fontsize=9.5)
        ax.text(1, 1.1, f"Higher odds of {outcome} →", transform=tr, color=self.RED_TX, fontsize=size, fontweight="bold",
                ha="right")
        ax.text(1, 1.04, "OR > 1", transform=tr, color=self.RED_TX, fontsize=9.5, ha="right")
        ax.text(1.03, 1.04, "p", transform=tr, color=self.INK, fontweight="bold")
        handles = [Line2D([], [], marker="s", ls="", color=self.BLUE, ms=8), Line2D([], [], marker="o", ls="", color=self.ORANGE, ms=8),
                   (Line2D([], [], marker="s", ls="", color=self.GREY, ms=8), Line2D([], [], marker="o", ls="", color=self.GREY, ms=8))]
        fig.legend(handles, ["ABC/2 model", "Semi-automatic model", "95% CI crosses 1"], loc="upper left", ncol=3,
                   bbox_to_anchor=(0.03, 0.06), frameon=False, handler_map={tuple: HandlerTuple(ndivide=None, pad=0.6)},
                   fontsize=10.5, columnspacing=1.8)
        return fig

    VOLUME_ROW = ("volume_abc2_cm3", "Hematoma volume, per SD (log)")   # one row, each model's own volume
    DEATH_ORDER = [(c, LABELS[c]) for c in ("age", "male", "GCS_admission")] + [VOLUME_ROW] + \
                  [(c, LABELS[c]) for c in ("IVH", "d_dimer_admission")]

    def figure_7(self, inference):
        """inference: the saved death models (section_inference on "died")."""
        rows = self._model_rows(inference, IchAnalyses.DEATH_MODELS, self.DEATH_ORDER)
        return self._figure(lambda: self._forest(
            rows, xmin=0.125, xmax=16, ticks=[0.125, 0.25, 0.5, 1, 2, 4, 8, 16], outcome="death",
            xlabel="Adjusted odds ratio for in-hospital death (log scale, 95% CI)"))

    SEVERITY_ORDER = [(c, LABELS[c]) for c in ("age", "male")] + [VOLUME_ROW] + \
                     [("IVH", LABELS["IVH"]), ("d_dimer_admission", LABELS["d_dimer_admission"] + "\ncommon OR across both steps")]

    def figure_9(self, inference):
        """inference: the saved GCS-group models (section_inference on "GCS_group_admission")."""
        import re
        po = inference.proportional_odds
        dd = [po[po.model_id.eq(m) & po.predictor.eq("d_dimer_admission")].iloc[0] for m in IchAnalyses.SEVERITY_MODELS]
        parse = lambda s: tuple(map(float, re.match(r"([\d.]+) \(([\d.]+)–([\d.]+)\)", s).groups()))
        steps = [("mild → moderate or severe", [parse(r["or_ge_moderate (95% CI)"]) for r in dd]),
                 ("mild or moderate → severe", [parse(r["or_ge_severe (95% CI)"]) for r in dd])]
        rows = self._model_rows(inference, IchAnalyses.SEVERITY_MODELS, self.SEVERITY_ORDER)
        return self._figure(lambda: self._forest(
            rows, xmin=0.25, xmax=16, ticks=[0.25, 0.5, 1, 2, 4, 8, 16], outcome="a worse GCS group",
            xlabel="Adjusted odds ratio for a worse GCS group (log scale, 95% CI)", steps=steps,
            **self._brant(dd)))

    # ---- Figure 8: ratio Bland–Altman, all patients
    def figure_8(self):
        def draw():
            import matplotlib.pyplot as plt
            from matplotlib.lines import Line2D
            from matplotlib.patches import Patch
            a, s = self.df["volume_abc2_cm3"].astype(float), self.df["volume_semiauto_cm3"].astype(float)
            keep = (a > 0) & (s > 0)
            ba = IchAnalyses._ba_ratio(a, s)
            fig, ax = plt.subplots(figsize=(7.6, 3.4))
            ax.scatter((a[keep] + s[keep]) / 2, s[keep] / a[keep], s=12, color=self.BLUE, alpha=0.85, lw=0, zorder=3)
            ax.axhspan(ba["mean"][1], ba["mean"][2], color="#D9D9D9", alpha=0.7, zorder=1)
            ax.axhline(ba["mean"][0], color=self.INK, lw=1.3, zorder=2)
            ax.axhline(1, color="#999999", lw=0.9, ls=":", zorder=2)
            for k in ("lower", "upper"):
                ax.axhspan(ba[k][1], ba[k][2], color="#F8DCC4", alpha=0.6, zorder=1)
                ax.axhline(ba[k][0], color="#C98A5A", lw=1, ls="--", zorder=2)
            ax.set_xscale("log"); ax.set_yscale("log")
            _log_ticks(ax.xaxis, [0.1, 1, 10, 100]); _log_ticks(ax.yaxis, [0.25, 0.5, 1, 2, 4])
            ax.set_ylim(0.25, 5); ax.set_xlim(0.05, 250)
            ax.set_xlabel("Mean of ABC/2 and semi-automatic volume (mL, log axis)")
            ax.set_ylabel("Semi-automatic / ABC/2 (log axis)")
            ax.grid(color=self.GRID); ax.set_axisbelow(True); self._clean(ax)
            for k, title, face in (("upper", "Upper limit of agreement", "#FBE3CF"), ("mean", "Mean ratio", "#EFEFEF"),
                                   ("lower", "Lower limit of agreement", "#FBE3CF")):
                e, lo, hi = ba[k]
                ax.annotate(f"$\\bf{{{title.replace(' ', '~')}~=~{e:.2f}}}$\n(95% CI {lo:.2f} – {hi:.2f})", xy=(1.02, e),
                            xycoords=("axes fraction", "data"), va="center", fontsize=7.5, color=self.INK,
                            bbox=dict(boxstyle="square,pad=0.5", fc=face, ec="#CCCCCC" if k == "mean" else face))
            self._legend_below(fig, [Line2D([], [], marker="o", ls="", color=self.BLUE, ms=5), Line2D([], [], color=self.INK, lw=1.3),
                                     Line2D([], [], color="#999999", ls=":"), Line2D([], [], color="#C98A5A", ls="--"),
                                     Patch(color="#F8DCC4")],
                               ["Patient", "Mean ratio", "Perfect agreement (1.0)", "95% limits of agreement", "95% CI bands"], x=0.0)
            return fig
        return self._figure(draw)

    # ---- Figure 10: discrimination of each volume alone
    def figure_10(self):
        from matplotlib.ticker import FuncFormatter
        roc_d = self.death._roc_rows("volume_abc2_cm3", "volume_semiauto_cm3")
        roc_g = self.gcs._roc_rows("volume_abc2_cm3", "volume_semiauto_cm3")
        rows = [("In-hospital mortality, AUC", True, roc_d[0]), ("GCS group, C-index", True, roc_g[0]),
                ("GCS ≤ 12, AUC", False, roc_g[1]), ("GCS ≤ 8, AUC", False, roc_g[2])]

        def draw():
            import matplotlib.pyplot as plt
            from matplotlib.lines import Line2D
            fig, ax = plt.subplots(figsize=(7.4, 3.2))
            yax = ax.get_yaxis_transform()
            for i, (lab, bold, r) in enumerate(rows):
                for key, colour, dy in (("a", self.BLUE, 0.13), ("s", self.ORANGE, -0.13)):
                    est, lo, hi = r[key]
                    ax.hlines(-i + dy, lo, hi, color=colour, lw=1.4)
                    ax.plot(est, -i + dy, "o", color=colour, ms=7)
                ax.text(-0.42, -i, lab, transform=yax, va="center", color=self.INK, fontweight="bold" if bold else "normal")
                ax.text(1.03, -i, self._p(r["p"]), transform=yax, va="center", color=self.INK)
            ax.text(1.03, 0.75, "p", transform=yax, va="center", color=self.INK, fontweight="bold")
            assert all(0.70 <= r[k][1] and r[k][2] <= 0.95 for _, _, r in rows for k in ("a", "s")), "a CI leaves the 0.70–0.95 axis"
            ax.set_ylim(-3.6, 0.9); ax.set_yticks([]); ax.set_xlim(0.70, 0.95)
            ax.set_xticks([0.70, 0.75, 0.80, 0.85, 0.90, 0.95])
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.2f}"))
            ax.set_xlabel("Discrimination of volume alone (95% CI)"); ax.grid(axis="x", color=self.GRID); ax.set_axisbelow(True)
            self._clean(ax); ax.spines["left"].set_color("#999999")
            self._legend_below(fig, [Line2D([], [], marker="o", ls="", color=self.BLUE),
                                     Line2D([], [], marker="o", ls="", color=self.ORANGE)], ["ABC/2", "Semi-automatic"], x=0.0)
            return fig
        return self._figure(draw)

    # ---- Figure 11: ratio agreement without and with IVH
    def figure_11(self):
        frame = self.death._ivh_agreement_frame("volume_abc2_cm3", "volume_semiauto_cm3", "IVH")
        groups = [(0, "Without IVH", self.NAVY, self.NAVY, "#DDE3F2", "s"),
                  (1, "With IVH", self.ORANGE, "#B8641E", "#FBE3CF", "o")]

        def draw():
            import matplotlib.pyplot as plt
            from matplotlib.lines import Line2D
            from matplotlib.patches import Patch
            fig, ax = plt.subplots(figsize=(7.5, 2.7))
            fig.subplots_adjust(left=0.17, right=0.58, top=0.9, bottom=0.3)
            yax = ax.get_yaxis_transform()
            for i, (lvl, lab, colour, text_colour, face, mk) in enumerate(groups):
                sub = frame[frame["m"] == lvl]
                b, y = IchAnalyses._ba_ratio(sub["a"], sub["s"]), -i
                lo, hi = b["lower"][0], b["upper"][0]
                ax.add_patch(plt.Rectangle((lo, y - 0.28), hi - lo, 0.56, facecolor=face, edgecolor="none", zorder=1))
                ax.vlines([lo, hi], y - 0.28, y + 0.28, color=colour, lw=2, zorder=2)
                ax.errorbar(b["mean"][0], y, xerr=[[b["mean"][0] - b["mean"][1]], [b["mean"][2] - b["mean"][0]]],
                            fmt=mk, color=colour, ms=8, elinewidth=2.5, capsize=4, capthick=2, zorder=4)
                ax.text(-0.02, y + 0.12, lab, transform=yax, ha="right", va="center", color=text_colour, fontsize=14,
                        fontweight="bold")
                ax.text(-0.02, y - 0.17, f"n = {len(sub)}", transform=yax, ha="right", va="center", color=text_colour, fontsize=11)
                ax.text(1.03, y, f"{b['mean'][0]:.2f} ({b['mean'][1]:.2f}–{b['mean'][2]:.2f})", transform=yax,
                        va="center", color=self.INK, fontsize=11)
                ax.text(1.55, y, f"{lo:.2f}–{hi:.2f}", transform=yax, va="center", color=self.INK, fontsize=11)
            ax.text(1.03, 0.55, "Mean ratio (95% CI)", transform=yax, va="center", color=self.INK, fontsize=11, fontweight="bold")
            ax.text(1.55, 0.55, "95% LoA", transform=yax, va="center", color=self.INK, fontsize=11, fontweight="bold")
            ax.axvline(1, color="#888888", lw=1.2, ls=(0, (2, 2)), zorder=3)
            ax.set_xscale("log"); _log_ticks(ax.xaxis, [0.5, 0.75, 1, 1.5, 2]); ax.set_xlim(0.46, 2.08)
            ax.set_ylim(-1.55, 0.6); ax.set_yticks([]); ax.grid(axis="x", color=self.GRID); ax.set_axisbelow(True)
            ax.set_xlabel("Semi-automatic / ABC/2 volume ratio (log scale)", color=self.INK, fontsize=11)
            self._clean(ax, left=False)
            fig.legend([Line2D([], [], marker="s", ls="", color=self.NAVY, ms=9),
                        Line2D([], [], marker="o", ls="", color=self.ORANGE, ms=9),
                        Line2D([], [], color="#5A5A5A", lw=4), Patch(facecolor="#EEEEEE", edgecolor="#5A5A5A")],
                       ["Without IVH", "With IVH", "Mean ratio, 95% CI", "95% limits of agreement"],
                       loc="upper left", bbox_to_anchor=(0.15, 0.08), ncol=4, frameon=False, fontsize=10, columnspacing=1.6)
            return fig
        return self._figure(draw)
