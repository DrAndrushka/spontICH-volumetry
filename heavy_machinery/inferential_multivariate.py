"""Rubin-pooled multivariable models, shared validation, and saved results."""

from __future__ import annotations

from heavy_machinery import OUTPUT_ROOT
from heavy_machinery.compare_runs import report
import copy
import functools
import re
import warnings
import json
import os
import ast
import hashlib
import shutil
import tempfile
import time
import uuid
import fcntl
from contextlib import contextmanager
from dataclasses import asdict, is_dataclass, replace
from dataclasses import dataclass
from collections import OrderedDict
from collections.abc import Mapping
from pathlib import Path
from typing import Any, NamedTuple, Sequence

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.special import expit
from scipy.stats import norm, t as t_dist
from sklearn.metrics import roc_curve
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tools.sm_exceptions import ConvergenceWarning

from library_of_stones.end_schema import ColSpec
from library_of_stones import settings as study_settings


# Saved by run() next to results.parquet and shown by the properties of the same name.
_CHECK_TABLES = ("model_checks", "selection", "single_predictors", "model_vs_singles", "proportional_odds")

_INFERENTIAL_COLS = [
    "target", "model_id", "model_title", "model_link", "predictor_col", "or", "or_ci_lo", "or_ci_hi",
    "coef", "se", "p", "df", "vif", "n_models",
    "intercept_coef", "intercept_or", "z_mu", "z_sd", "z_log", "z_step", "contrast", "estimator", "ml_failed_share",
]


class FirthFit:
    """What callers read from a statsmodels fit: ``params``, ``bse``, ``mle_retvals``, ``predict``."""

    def __init__(self, params, bse, converged, iterations, names):
        wrap = (lambda a: pd.Series(a, index=names)) if names is not None else (lambda a: a)
        self.params, self.bse = wrap(params), wrap(bse)
        self.mle_retvals = {"converged": bool(converged), "iterations": int(iterations)}

    def predict(self, X):
        return expit(np.asarray(X, dtype=float) @ np.asarray(self.params, dtype=float))


def firth_logit_fit(y, X, *, maxiter: int = 100, max_step: float = 5.0) -> FirthFit:
    """Firth's penalised-likelihood logistic regression with the FLIC intercept.

    Firth (1993), Heinze & Schemper (2002): the log-likelihood gets the penalty
    ½·log|I(β)|, which keeps every estimate finite under separation and removes the
    small-sample bias of ML. Newton–Raphson on the penalised likelihood with step
    halving; steps are capped at ``max_step`` as in R's ``logistf``. SEs come from
    the inverse information at the solution (Wald), which Rubin pooling needs.

    FLIC (Puhr et al. 2017): Firth pulls predicted risks towards ½, so the intercept
    is refitted by ML with the Firth slopes held fixed. Mean predicted risk then
    equals the observed event rate. Slopes, and so the ORs, are untouched.
    """
    names = list(X.columns) if isinstance(X, pd.DataFrame) else None
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)

    def penalised(beta):
        eta = X @ beta
        p = expit(eta)
        w = p * (1 - p)
        info = X.T @ (X * w[:, None])
        sign, logdet = np.linalg.slogdet(info)
        value = (y @ eta - np.logaddexp(0, eta).sum() + 0.5 * logdet) if sign > 0 else -np.inf
        return value, p, w, info

    beta = np.zeros(X.shape[1])
    value, p, w, info = penalised(beta)
    converged, iterations = False, 0
    for iterations in range(1, maxiter + 1):
        cov = np.linalg.inv(info)
        h = w * np.einsum("ij,jk,ik->i", X, cov, X)
        score = X.T @ (y - p + h * (0.5 - p))
        step = cov @ score
        # Converged when the score is ~0 or the full Newton step no longer moves β
        # (stricter than logistf's defaults, xconv 1e-4 and gconv 1e-5).
        if np.abs(score).max() < 1e-8 or np.abs(step).max() < 1e-6:
            converged = True
            break
        biggest = np.abs(step).max()
        if biggest > max_step:
            step *= max_step / biggest
        for _ in range(30):
            trial = penalised(beta + step)
            if trial[0] >= value:
                break
            step /= 2
        else:
            break
        beta = beta + step
        value, p, w, info = trial
    bse = np.sqrt(np.diag(np.linalg.inv(info)))

    const = [j for j in range(X.shape[1]) if np.all(X[:, j] == 1)]
    if converged and const and 0 < y.mean() < 1:
        c = const[0]
        offset = X @ beta - beta[c]
        for _ in range(100):
            q = expit(beta[c] + offset)
            change = (y - q).sum() / (q * (1 - q)).sum()
            beta[c] += change
            if abs(change) < 1e-12:
                break
    return FirthFit(beta, bse, converged, iterations, names)




def _general_plots():
    """The general profile, for tables built without one."""
    from heavy_machinery.design import YlivertainenPlotStyle
    return YlivertainenPlotStyle(profile="general")

class YlivertainenInferenceMultivariate:
    # VIF limit for pruning a model's own design (published, experimental and selected models).
    MODEL_VIF_MAX: float = study_settings.MODEL_VIF_MAX
    # A model is refitted with Firth's penalised likelihood (pooled ORs and validation)
    # when its ML fit fails, or when more than this share of its ML bootstrap fits fail.
    # Pre-specified; no published cut-off exists (Heinze & Schemper 2002 for Firth itself).
    FIRTH_FAILURE_SHARE: float = study_settings.FIRTH_FAILURE_SHARE
    HISTORY_KEEP: int = 3  # previous runs kept in inferential_history; older ones are deleted
    # The single data-selected model; top_<k>_variables (k = MODEL_SELECTION_K in models.py) is the other.
    TOP_1_ID = "top_1_variable"

    @staticmethod
    def _selected_model_ids(variants) -> frozenset:
        """The data-selected models (``top_1_variable``, ``top_<k>_variables``): re-picked in every draw."""
        return frozenset(v.model_id for v in variants if re.fullmatch(r"top_\d+_variables?", str(v.model_id)))
    # Methods whose code decides the saved numbers; editing one makes load() refuse old results.
    _FINGERPRINTED = frozenset({
        "_predictor_settings", "_selection_frame", "_build_design", "_prune_by_vif", "_rubin_pool",
        "_target_is_binary", "_encode_target", "_logit_converged", "_fit_logit_robust",
        "_fit_multivariable_logistic", "_summarize_multivariable_cases", "_select_notebook_models",
        "_calculate", "_leak_free_models", "_outcome", "_run_inferential", "_normalize_inferential_variants", "_variant_targets",
        "_safe_z_denominator", "_slug_model_id", "_selected_model_ids"})

    def __init__(self, imputed_frames, cleaning=None, *, resamples, plots=None, target=None, nested=None,
                 cores=None, selection_k=None):
        # ``cleaning`` may also be a plain schema dict (tests build one by hand).
        schema = None
        if cleaning is not None:
            schema = cleaning if isinstance(cleaning, Mapping) else cleaning.schema_derived
        if schema is None:
            raise ValueError("Complete derivation first: inference needs the derived schema.")
        from numbers import Integral
        if isinstance(resamples, bool) or not isinstance(resamples, Integral) or resamples < 1:
            raise ValueError("resamples must be a positive integer.")
        self.resamples = int(resamples)
        # The design profile writes the table words and numbers; general by default.
        self.plots = plots if plots is not None else _general_plots()
        self.imputed_frames = imputed_frames
        self.schema = dict(schema)
        # Measured values before imputation: the one per-SD ruler for every imputed dataset.
        self.measured = None if isinstance(cleaning, Mapping) else getattr(cleaning, "df_postderivation", None)
        # The outcome comes from the notebook TARGET, nowhere else.
        self.target = target
        self.derivation_log = None if isinstance(cleaning, Mapping) else getattr(cleaning, "derivation_log", None)
        # Bootstrap imputation set (mice.load_bootstrap()); when given, run() adds nested validation.
        self.nested = nested
        # Worker processes for the bootstrap draws (results do not depend on it, so not fingerprinted).
        self.cores = cores
        self.output_root = OUTPUT_ROOT
        self.results = None
        # A sensitivity analysis passes the main analysis' k (its ``top_k``), so it refits the same model.
        self.selection_k = None if selection_k is None else int(selection_k)
        self._model_fit_results = None
        self.validation_results = {}
        self._overview_results = None
        self._tables = {}

    #🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧 INFERENTIAL AND MULTIVARIATE
    #🟧🟧🟧 HELPERS

    @dataclass(frozen=True)
    class InferentialModelVariant:
        """One multivariable model specification (outcome, predictor set, title and source link)."""

        model_id: str
        title: str
        link: str
        target: str
        predictors: tuple[str, ...]
        experimental: bool = False

    @staticmethod
    def _slug_model_id(model_id: str) -> str:
        s = re.sub(r"[^a-zA-Z0-9_]+", "_", model_id.strip().lower()).strip("_")
        if not s:
            raise ValueError(f"Invalid model id: {model_id!r}")
        return s

    @staticmethod
    def _variant_targets(
        variant: InferentialModelVariant,
        fallback_targets: Sequence[str],
    ) -> list[str]:
        """Outcome column(s) to fit for one variant."""
        if variant.target:
            return [variant.target]
        return list(fallback_targets)

    @staticmethod
    def _normalize_inferential_variants(
        predictors: Sequence[str] | None = None,
        variants: Sequence[InferentialModelVariant | dict] | None = None,
    ) -> list[YlivertainenInferenceMultivariate.InferentialModelVariant]:
        """
        Build variant list from either ``variants=`` (multi-model) or ``predictors=`` (single).

        ``variants`` entries are ``InferentialModelVariant`` objects or dicts
        ``{"id": ..., "title": ..., "link": ..., "target": ..., "predictors": [...]}``.
        """
        if variants is not None:
            out: list[YlivertainenInferenceMultivariate.InferentialModelVariant] = []
            for v in variants:
                if isinstance(v, YlivertainenInferenceMultivariate.InferentialModelVariant):
                    out.append(v)
                elif isinstance(v, dict):
                    out.append(YlivertainenInferenceMultivariate.InferentialModelVariant(
                        model_id=YlivertainenInferenceMultivariate._slug_model_id(str(v["id"])),
                        title=str(v.get("title") or v["id"]).strip(),
                        link=str(v.get("link") or "").strip(),
                        target=str(v.get("target") or "").strip(),
                        predictors=tuple(v["predictors"]),
                        experimental=bool(v.get("experimental", False)),
                    ))
                else:
                    raise ValueError(
                        'Each model must be a dict with "id" and "predictors" (optional "title", "link", '
                        f'"target", "experimental"), as in library_of_stones/models.py; got {v!r}.'
                    )
            if not out:
                raise ValueError("variants= must contain at least one model.")
            return out
        if predictors is not None:
            return [YlivertainenInferenceMultivariate.InferentialModelVariant("", "", "", "", tuple(predictors))]
        raise ValueError("Provide predictors= or variants=.")

    @staticmethod
    def _safe_z_denominator(sd: float) -> float:
        """Return sd when finite and positive; otherwise 1.0 (no scaling)."""
        if pd.isna(sd) or not np.isfinite(sd) or sd == 0:
            return 1.0
        return float(sd)

    @staticmethod
    def _ensure_dirs(root: Path) -> Path:
        tabs = root / "inferential" / "tables"
        tabs.mkdir(parents=True, exist_ok=True)
        return tabs

    @staticmethod
    def _predictor_settings():
        from library_of_stones import models
        settings = {item.name: item for item in models.EDA_PREDICTORS}
        if len(settings) != len(models.EDA_PREDICTORS):
            raise ValueError("Predictor settings contain duplicate names")
        return settings

    @staticmethod
    def _build_design(df, schema, predictors, *, ruler=None):
        """Encode shared contrasts and standardise declared continuous scales.

        ``ruler`` maps a column to the (mean, SD) to standardise with; others use this frame's own.
        """
        settings = YlivertainenInferenceMultivariate._predictor_settings()
        pieces, mapping, metadata = [], {}, {}
        for p in predictors:
            spec, values = schema[p], df[p]
            item = settings.get(p)
            positive = getattr(item, 'positive_class', None)
            if positive is None:
                positive = getattr(spec, 'positive_class', None)
            log = getattr(item, 'log_transform', None)
            if spec.kind in ('continuous', 'count'):
                if positive is not None:
                    raise ValueError(f'{p}: numeric predictors do not have a positive_class')
                log = ModelScale.log_transform(p) if log is None else log
                raw = values.to_numpy(dtype=float, na_value=np.nan)
                if log and (raw[np.isfinite(raw)] < 0).any():
                    raise ValueError(f'{p}: log1p requires nonnegative measurements')
                if log == 'log' and (raw[np.isfinite(raw)] <= 0).any():
                    raise ValueError(f'{p}: plain log requires positive measurements')
                mu, sd = ruler[p] if ruler and p in ruler else ModelScale.z_params(raw, log)
                encoded = pd.Series((ModelScale.to_model_scale(raw, log) - mu) / YlivertainenInferenceMultivariate._safe_z_denominator(sd), index=df.index, name=p)
                step = ModelScale.log_step(p) if log else np.nan
                metadata[p] = {'mu': float(mu), 'sd': float(sd), 'log': bool(log), 'step': step,
                               'contrast': f'log scale, {ModelScale.step_words(step)}' if log else 'per 1 SD, original scale'}
            elif spec.kind == 'binary' or (spec.kind in ('nominal', 'ordinal') and positive is not None):
                if log is not None:
                    raise ValueError(f'{p}: log_transform applies only to continuous/count predictors')
                if positive is None:
                    positive = True
                if spec.kind == 'binary' and not isinstance(positive, (bool, np.bool_)):
                    raise ValueError(f'{p}: binary positive_class must be True or False')
                levels = list(values.dropna().unique())
                known = levels + list(getattr(spec, 'ordered_levels', None) or [])
                if spec.kind != 'binary' and positive not in known:
                    raise ValueError(f'{p}: positive_class {positive!r} is not a known category')
                encoded = values.eq(positive).astype(float).where(values.notna()).rename(p)
                contrast = f'{bool(positive)} vs {not bool(positive)}' if spec.kind == 'binary' else f'{positive} vs all others'
                metadata[p] = {'log': False, 'positive_class': positive, 'contrast': contrast}
            elif spec.kind == 'ordinal':
                cats = pd.Categorical(values, categories=spec.ordered_levels or None, ordered=True)
                encoded = pd.Series(cats.codes.astype(float), index=df.index, name=p).replace(-1, np.nan)
                metadata[p] = {'log': False, 'contrast': 'per ordered category step'}
            elif spec.kind == 'nominal':
                dummies = pd.get_dummies(values, prefix=p, drop_first=True, dtype=float)
                dummies.loc[values.isna(), :] = np.nan
                reference = str(pd.Categorical(values).categories[0])
                pieces.append(dummies)
                mapping[p] = list(dummies.columns)
                for col in dummies:
                    metadata[col] = {'log': False, 'contrast': f'{col[len(p)+1:]} vs {reference}'}
                continue
            else:
                raise ValueError(f'{p}: kind {spec.kind!r} cannot be a model predictor '
                                 '(continuous, count, binary, ordinal or nominal only)')
            pieces.append(encoded)
            mapping[p] = [p]
        X = pd.concat(pieces, axis=1) if pieces else pd.DataFrame(index=df.index)
        return X.astype('float64'), mapping, metadata

    @staticmethod
    def _selection_frame(df, schema, candidates):
        """Single-column model inputs for selection; explicit-model-only entries stay out."""
        settings = YlivertainenInferenceMultivariate._predictor_settings()
        names = [c for c in candidates if c in df and c in schema
                 and not getattr(settings.get(c), 'skip_eda_and_selection', False)]
        X, mapping, _ = YlivertainenInferenceMultivariate._build_design(df, schema, names)
        # Unspecified multi-category contrasts cannot be ranked as one variable.
        return X[[c for c in names if mapping.get(c) == [c]]]

    @staticmethod
    def _prune_by_vif(X: pd.DataFrame, threshold: float = MODEL_VIF_MAX) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Iteratively drop the column with the highest VIF until all <= threshold."""
        cols = list(X.columns)
        if not cols:
            return X, pd.DataFrame(columns=["predictor", "vif"])

        # VIF requires a complete numeric design (same rows as logistic .dropna()).
        X_fit = X.dropna()
        if len(X_fit) < max(3, len(cols) + 1):
            return X, pd.DataFrame({"predictor": cols, "vif": np.nan})

        vif_df = pd.DataFrame({"predictor": cols, "vif": np.nan})
        while cols:
            Xc = sm.add_constant(X_fit[cols], has_constant="add")
            vifs = []
            for i, c in enumerate(Xc.columns):
                if c == "const":
                    continue
                try:
                    v = variance_inflation_factor(Xc.values, i)
                except Exception:
                    v = np.nan
                vifs.append((c, v))
            vif_df = pd.DataFrame(vifs, columns=["predictor", "vif"])
            worst = vif_df.loc[vif_df["vif"].idxmax()] if vif_df["vif"].notna().any() else None
            if worst is None or worst["vif"] <= threshold or pd.isna(worst["vif"]):
                break
            cols.remove(worst["predictor"])
        return X[cols], vif_df

    @staticmethod
    def _rubin_pool(thetas: np.ndarray, ses: np.ndarray, n_com: float) -> dict[str, float]:
        """
        Rubin's rules pooling for a single coefficient across m imputations, with the
        Barnard–Rubin (1999) small-sample degrees of freedom exactly as R ``mice::pool``.
        thetas, ses: length-m arrays. n_com: complete-data degrees of freedom
        (patients − estimated parameters; ``np.inf`` for a normal-theory estimate).
        """
        m = len(thetas)
        theta_bar = float(np.mean(thetas))
        within = float(np.mean(ses ** 2))
        between = float(np.var(thetas, ddof=1)) if m > 1 else 0.0
        total = within + (1 + 1 / m) * between
        se = float(np.sqrt(total))
        if m == 1:
            df = float(n_com)
        else:
            lam = max((1 + 1 / m) * between / total, 1e-4) if total > 0 else 1e-4
            df_old = (m - 1) / lam ** 2
            if np.isinf(n_com):
                df = df_old
            else:
                df_obs = (n_com + 1) / (n_com + 3) * n_com * (1 - lam)
                df = df_old * df_obs / (df_old + df_obs)
        if df == np.inf:
            z = theta_bar / se if se > 0 else np.nan
            p = float(2 * (1 - norm.cdf(abs(z)))) if se > 0 else np.nan
            crit = norm.ppf(0.975)
        else:
            tstat = theta_bar / se if se > 0 else np.nan
            p = float(2 * (1 - t_dist.cdf(abs(tstat), df))) if se > 0 else np.nan
            crit = t_dist.ppf(0.975, df)
        ci_lo = theta_bar - crit * se
        ci_hi = theta_bar + crit * se
        return {"coef": theta_bar, "se": se, "df": df, "p": p,
                "ci_lo": ci_lo, "ci_hi": ci_hi,
                "or": float(np.exp(theta_bar)),
                "or_ci_lo": float(np.exp(ci_lo)),
                "or_ci_hi": float(np.exp(ci_hi))}

    @staticmethod
    def _target_is_binary(y: pd.Series, spec: ColSpec | None) -> bool:
        """Logistic regression requires a two-level outcome."""
        nn = y.dropna()
        if int(nn.nunique()) != 2:
            return False
        if spec is not None and spec.kind in ("continuous", "count"):
            return False
        return True

    @staticmethod
    def _target_is_ordinal(y: pd.Series, spec: ColSpec | None) -> bool:
        """An ordered target with more than two observed levels (e.g. mild < moderate < severe)."""
        return spec is not None and spec.kind == "ordinal" and int(y.dropna().nunique()) > 2

    @staticmethod
    def _ordinal_levels(y: pd.Series, spec: ColSpec | None) -> list:
        """The observed levels in the declared order (lowest first)."""
        observed = set(y.dropna())
        levels = [v for v in (getattr(spec, "ordered_levels", None) or []) if v in observed]
        cats = list(y.cat.categories) if isinstance(y.dtype, pd.CategoricalDtype) else sorted(observed)
        return levels + [v for v in cats if v in observed and v not in levels]

    @staticmethod
    def _ordinal_codes(y: pd.Series, spec: ColSpec | None) -> pd.Series:
        """0, 1, 2 … in the declared order (lowest level = 0); missing stays missing."""
        levels = YlivertainenInferenceMultivariate._ordinal_levels(y, spec)
        codes = pd.Categorical(y, categories=levels, ordered=True).codes.astype(float)
        return pd.Series(np.where(codes < 0, np.nan, codes), index=y.index, name=y.name)

    @staticmethod
    def _brant_test(codes, X, *, force_bootstrap: bool = False, n_bootstrap: int = 200) -> dict:
        """Brant (1990) test of the proportional-odds assumption: is each predictor's effect the same at every step?

        One binary logit per cut (target ≥ level j). Their slopes should be equal; the Wald test of the
        differences uses the joint covariance Var(β_j, β_l) = I_j⁻¹ (X'W_jl X) I_l⁻¹, W_jl = diag(π_l − π_j π_l)
        for j ≤ l. Returns the overall test and one per predictor (χ², df, p, method).

        In small samples that formula can give a negative variance for a difference (the step models'
        risks cross for some patients). Then, or with ``force_bootstrap``, the variance of the slopes comes
        from refitting the step models on ``n_bootstrap`` resamples (seed ModelValidation.BOOTSTRAP_SEED),
        labelled "Brant, bootstrap variance".
        """
        from scipy.stats import chi2 as chi2_dist
        codes = np.asarray(codes, dtype=float)
        names = list(X.columns) if hasattr(X, "columns") else [f"x{i}" for i in range(np.shape(X)[1])]
        Xc = sm.add_constant(np.asarray(X, dtype=float), has_constant="add")
        n_par = Xc.shape[1] - 1
        cuts = sorted(np.unique(codes))[1:]

        def step_fits(rows):
            out = []
            for cut in cuts:
                fit = sm.Logit((codes[rows] >= cut).astype(float), Xc[rows]).fit(disp=False, maxiter=200)
                if not fit.mle_retvals.get("converged", False) or not np.isfinite(fit.params).all():
                    raise ValueError("A cut-point logit did not converge (separation); no Brant test.")
                out.append(fit)
            return out
        fits = step_fits(np.arange(len(codes)))
        betas = [np.asarray(f.params) for f in fits]
        pis = [np.asarray(f.predict(Xc)) for f in fits]
        J = len(cuts)
        inv_info = [np.linalg.inv(Xc.T @ (Xc * (pi * (1 - pi))[:, None])) for pi in pis]
        V = np.zeros((J * n_par, J * n_par))
        for a in range(J):
            for b in range(a, J):
                w = pis[b] - pis[a] * pis[b]
                block = (inv_info[a] @ (Xc.T @ (Xc * w[:, None])) @ inv_info[b])[1:, 1:]
                V[a * n_par:(a + 1) * n_par, b * n_par:(b + 1) * n_par] = block
                V[b * n_par:(b + 1) * n_par, a * n_par:(a + 1) * n_par] = block.T
        beta = np.concatenate([bt[1:] for bt in betas])
        boot_V = None

        def bootstrap_V():
            rng = np.random.RandomState(ModelValidation.BOOTSTRAP_SEED)
            draws = []
            for _ in range(n_bootstrap):
                rows = rng.randint(0, len(codes), len(codes))
                try:
                    draws.append(np.concatenate([np.asarray(f.params)[1:] for f in step_fits(rows)]))
                except (ValueError, np.linalg.LinAlgError):
                    continue
            return np.cov(np.array(draws), rowvar=False)

        def wald(rows):
            nonlocal boot_V
            D = np.array(rows, dtype=float)
            d = D @ beta
            method, cov = "Brant", D @ V @ D.T
            if force_bootstrap or np.linalg.eigvalsh(np.atleast_2d(cov)).min() <= 0:
                if boot_V is None:
                    boot_V = bootstrap_V()
                method, cov = "Brant, bootstrap variance", D @ boot_V @ D.T
            stat = float(d @ np.linalg.pinv(np.atleast_2d(cov)) @ d)
            return {"chi2": stat, "df": len(rows), "p": float(chi2_dist.sf(stat, len(rows))), "method": method}

        def contrast(k, j):
            row = np.zeros(J * n_par)
            row[k], row[j * n_par + k] = 1.0, -1.0
            return row
        return {"omnibus": wald([contrast(k, j) for j in range(1, J) for k in range(n_par)]),
                "per_predictor": {names[k]: wald([contrast(k, j) for j in range(1, J)]) for k in range(n_par)}}

    @staticmethod
    def _encode_target(y: pd.Series, positive_class) -> tuple[pd.Series, object]:
        if positive_class is None:
            nn = y.dropna().unique()
            if len(nn) != 2:
                raise ValueError(f"Target '{y.name}' not binary; values={nn}")
            positive_class = (
                True if True in nn
                else 1 if 1 in nn
                else y.dropna().value_counts().idxmin()  # rarer class
            )
        if positive_class not in y.dropna().unique():
            raise ValueError(f"Target '{y.name}': positive_class must identify an observed class.")
        out = pd.Series(
            np.where(y.isna(), np.nan, (y == positive_class).astype(float)),
            index=y.index,
            dtype=float,
        )
        return out, positive_class

    @staticmethod
    def _logit_converged(model: Any) -> bool:
        mle = getattr(model, "mle_retvals", None)
        if not isinstance(mle, dict):
            params = getattr(model, "params", None)
            return params is not None and np.all(np.isfinite(params))
        return bool(mle.get("converged", False))

    @staticmethod
    def _fit_logit_robust(y: pd.Series, Xc: pd.DataFrame, estimator: str = "ml") -> Any | None:
        """
        Fit binary logistic regression with convergence-aware retries.

        ``estimator="ml"`` tries Newton, then BFGS for the same unpenalized likelihood; never
        changes the estimator. Suppresses ``ConvergenceWarning`` while retrying alternative
        optimizers. ``estimator="firth"`` fits Firth's penalised likelihood instead.
        """
        if estimator == "firth":
            model = firth_logit_fit(y, Xc)
            usable = (model.mle_retvals["converged"] and np.isfinite(model.params).all()
                      and np.isfinite(model.bse).all() and (model.bse > 0).all())
            return model if usable else None
        logit = sm.Logit(y, Xc)
        strategies: list[dict[str, Any]] = [
            {"disp": False, "method": "newton", "maxiter": 200},
            {"disp": False, "method": "bfgs", "maxiter": 500},
        ]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            for kwargs in strategies:
                try:
                    model = logit.fit(**kwargs)
                except Exception:
                    continue
                if (YlivertainenInferenceMultivariate._logit_converged(model) and np.isfinite(model.params).all()
                        and np.isfinite(model.bse).all() and (model.bse > 0).all()):
                    return model
        return None

    @staticmethod
    def _fit_multivariable_logistic(
        imputed_frames: list[pd.DataFrame],
        schema: dict[str, ColSpec],
        target: str,
        predictors: Sequence[str],
        *,
        positive_class=None,
        vif_threshold: float = MODEL_VIF_MAX,
        measured: pd.DataFrame | None = None,
        estimator: str = "ml",
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """
        Run logistic regression on each imputed frame, then Rubin-pool.

        ``estimator`` is ``"ml"`` or ``"firth"`` (see ``firth_logit_fit``).

        ``measured`` (the cohort before imputation) gives every imputation the same per-SD
        ruler, so each pooled coefficient is per one measured SD; without it each frame uses its own.

        Returns
        -------
        pooled_df : per predictor (column-in-X), OR with 95% CI and p.
        vif_df    : VIF table from the first imputation after pruning.
        """
        # 1. Build X for each imputation, using the SAME columns (use first imp to set design).
        ruler = None
        if measured is not None:
            measured_meta = YlivertainenInferenceMultivariate._build_design(measured, schema, predictors)[2]
            ruler = {c: (meta["mu"], meta["sd"]) for c, meta in measured_meta.items() if "sd" in meta}
        X0, mapping, design_metadata = YlivertainenInferenceMultivariate._build_design(
            imputed_frames[0], schema, predictors, ruler=ruler)
        X0_pruned, vif_df = YlivertainenInferenceMultivariate._prune_by_vif(X0, threshold=vif_threshold)
        keep_cols = list(X0_pruned.columns)
        zscore_cols = {
            c for c in keep_cols
            if c in schema and schema[c].kind in ("continuous", "count")
        }

        coefs_by_col: dict[str, list[float]] = {c: [] for c in keep_cols}
        ses_by_col: dict[str, list[float]] = {c: [] for c in keep_cols}
        mus_by_col: dict[str, list[float]] = {c: [] for c in zscore_cols}
        sds_by_col: dict[str, list[float]] = {c: [] for c in zscore_cols}
        intercept_thetas: list[float] = []
        intercept_ses: list[float] = []
        n_rows: list[int] = []

        for imputation, frame in enumerate(imputed_frames, 1):
            X, _, z_params = YlivertainenInferenceMultivariate._build_design(frame, schema, predictors, ruler=ruler)
            for c in zscore_cols:
                if c in z_params:
                    mus_by_col[c].append(z_params[c]["mu"])
                    sds_by_col[c].append(z_params[c]["sd"])
            X = X.reindex(columns=keep_cols, fill_value=0.0)
            y_enc, _ = YlivertainenInferenceMultivariate._encode_target(frame[target], positive_class)
            sub = pd.concat([y_enc.rename("_y"), X], axis=1).dropna()
            if len(sub) < max(20, X.shape[1] + 5):
                raise ValueError(f"{target}: imputation {imputation} has too few complete rows; no coefficients pooled.")
            if estimator == "ml":
                # A yes/no predictor whose one value has one outcome only: ML does not fail
                # loudly there, it returns an OR that runs towards 0 or infinity.
                for c in keep_cols:
                    groups = sub.groupby(sub[c])["_y"].nunique()
                    if len(groups) == 2 and (groups == 1).any():
                        raise ValueError(f"{target}: imputation {imputation} is separated by {c}; ML fitting not used.")
            Xc = sm.add_constant(sub[keep_cols], has_constant="add")
            model = YlivertainenInferenceMultivariate._fit_logit_robust(sub["_y"], Xc, estimator)
            if model is None:
                raise ValueError(f"{target}: imputation {imputation} failed {estimator} fitting; no coefficients pooled.")
            required = ["const", *keep_cols]
            if (not set(required).issubset(model.params.index)
                    or not set(required).issubset(model.bse.index)
                    or not np.isfinite(model.params[required]).all()
                    or not np.isfinite(model.bse[required]).all()
                    or (model.bse[required] <= 0).any()):
                raise ValueError(f"{target}: imputation {imputation} has unusable coefficients or standard errors; no coefficients pooled.")
            for c in keep_cols:
                coefs_by_col[c].append(float(model.params[c]))
                ses_by_col[c].append(float(model.bse[c]))
            intercept_thetas.append(float(model.params["const"]))
            intercept_ses.append(float(model.bse["const"]))
            n_rows.append(len(sub))

        n_com = min(n_rows) - (len(keep_cols) + 1)
        intercept_coef = float(YlivertainenInferenceMultivariate._rubin_pool(
            np.array(intercept_thetas), np.array(intercept_ses), n_com)["coef"])
        intercept_or = float(np.exp(intercept_coef))

        rows = []
        for c in keep_cols:
            thetas = np.array(coefs_by_col[c])
            ses = np.array(ses_by_col[c])
            z_mu = float(np.mean(mus_by_col[c])) if mus_by_col.get(c) else np.nan
            z_sd = float(np.mean(sds_by_col[c])) if sds_by_col.get(c) else np.nan
            pooled = YlivertainenInferenceMultivariate._rubin_pool(thetas, ses, n_com)
            rows.append({"predictor_col": c, **pooled, "n_models": len(thetas),
                         "intercept_coef": intercept_coef, "intercept_or": intercept_or,
                         "z_mu": z_mu, "z_sd": z_sd,
                         "z_log": design_metadata.get(c, {}).get("log", False),
                         "z_step": design_metadata.get(c, {}).get("step", np.nan),
                         "contrast": design_metadata.get(c, {}).get("contrast", "")})
        pooled_df = pd.DataFrame(rows)
        pooled_df["target"] = target
        return pooled_df, vif_df

    @staticmethod
    def _fit_multivariable_ordinal(
        imputed_frames: list[pd.DataFrame],
        schema: dict[str, ColSpec],
        target: str,
        predictors: Sequence[str],
        *,
        vif_threshold: float = MODEL_VIF_MAX,
        measured: pd.DataFrame | None = None,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Proportional-odds logistic regression on each imputed frame, then Rubin-pool.

        logit P(target ≤ j) = θ_j − β·x, so OR = exp(β) = odds of a HIGHER target level per unit of x,
        the same at every step. Design, per-SD ruler and VIF pruning are those of the logistic fit, so the
        rows have the same columns (intercept columns are empty: an ordinal model has one cut-point per step).
        Adds the pooled Brant test per predictor in ``proportional_odds_*`` columns, and the OR per step
        (``or_ge_<level>``, CI in ``_ci_lo`` / ``_ci_hi``): a yes/no logit of target ≥ level with the same
        columns, Rubin-pooled. Equal steps → each step OR ≈ the single OR; NaN when a step logit fails.
        Also the adjacent-category OR (``or_<level>_vs_<level below>``): the same yes/no logit on the patients
        of those two levels only, per SD of all patients.
        """
        from statsmodels.miscmodels.ordinal_model import OrderedModel
        ruler = None
        if measured is not None:
            measured_meta = YlivertainenInferenceMultivariate._build_design(measured, schema, predictors)[2]
            ruler = {c: (meta["mu"], meta["sd"]) for c, meta in measured_meta.items() if "sd" in meta}
        X0, _, design_metadata = YlivertainenInferenceMultivariate._build_design(
            imputed_frames[0], schema, predictors, ruler=ruler)
        X0_pruned, vif_df = YlivertainenInferenceMultivariate._prune_by_vif(X0, threshold=vif_threshold)
        keep_cols = list(X0_pruned.columns)
        coefs = {c: [] for c in keep_cols}
        ses = {c: [] for c in keep_cols}
        mus, sds = {c: [] for c in keep_cols}, {c: [] for c in keep_cols}
        brant = {c: [] for c in keep_cols}
        methods = {c: set() for c in keep_cols}
        levels = YlivertainenInferenceMultivariate._ordinal_levels(imputed_frames[0][target], schema.get(target))
        names = [f"or_ge_{lvl}" for lvl in levels[1:]] + [f"or_{hi}_vs_{lo}" for lo, hi in zip(levels, levels[1:])]
        steps = {name: {c: ([], []) for c in keep_cols} for name in names}
        n_rows, n_cuts = [], 0
        for imputation, frame in enumerate(imputed_frames, 1):
            X, _, z_params = YlivertainenInferenceMultivariate._build_design(frame, schema, predictors, ruler=ruler)
            for c in keep_cols:
                if c in z_params and "sd" in z_params[c]:
                    mus[c].append(z_params[c]["mu"])
                    sds[c].append(z_params[c]["sd"])
            codes = YlivertainenInferenceMultivariate._ordinal_codes(frame[target], schema.get(target))
            sub = pd.concat([codes.rename("_y"), X.reindex(columns=keep_cols, fill_value=0.0)], axis=1).dropna()
            if len(sub) < max(20, len(keep_cols) + 5):
                raise ValueError(f"{target}: imputation {imputation} has too few complete rows; no coefficients pooled.")
            fit = OrderedModel(sub["_y"].astype(int), sub[keep_cols].astype(float), distr="logit").fit(
                method="bfgs", disp=False, maxiter=1000)
            if (not fit.mle_retvals.get("converged", False) or not np.isfinite(fit.params[keep_cols]).all()
                    or not np.isfinite(fit.bse[keep_cols]).all() or (fit.bse[keep_cols] <= 0).any()):
                raise ValueError(f"{target}: imputation {imputation} failed ordinal fitting; no coefficients pooled.")
            for c in keep_cols:
                coefs[c].append(float(fit.params[c]))
                ses[c].append(float(fit.bse[c]))
            try:
                po = YlivertainenInferenceMultivariate._brant_test(sub["_y"].to_numpy(), sub[keep_cols])
                for c in keep_cols:
                    brant[c].append(po["per_predictor"][c]["chi2"])
                    methods[c].add(po["per_predictor"][c]["method"])
            except (ValueError, np.linalg.LinAlgError):
                pass
            Xc = sm.add_constant(sub[keep_cols].astype(float), has_constant="add")
            yes_no = {}
            for code, (lo, hi) in enumerate(zip(levels, levels[1:]), 1):
                yes_no[f"or_ge_{hi}"] = (sub["_y"] >= code, slice(None))
                yes_no[f"or_{hi}_vs_{lo}"] = (sub["_y"] == code, sub["_y"].isin([code - 1, code]))
            for name, (outcome, rows) in yes_no.items():
                step = YlivertainenInferenceMultivariate._fit_logit_robust(outcome[rows].astype(float), Xc[rows], "ml")
                if (step is None or not np.isfinite(step.params[keep_cols]).all()
                        or not np.isfinite(step.bse[keep_cols]).all() or (step.bse[keep_cols] <= 0).any()):
                    continue
                for c in keep_cols:
                    steps[name][c][0].append(float(step.params[c]))
                    steps[name][c][1].append(float(step.bse[c]))
            n_rows.append(len(sub))
            n_cuts = int(sub["_y"].nunique()) - 1
        n_com = min(n_rows) - (len(keep_cols) + n_cuts)
        rows = []
        for c in keep_cols:
            pooled = YlivertainenInferenceMultivariate._rubin_pool(np.array(coefs[c]), np.array(ses[c]), n_com)
            po_p, po_df = np.nan, n_cuts - 1
            if len(brant[c]) == len(imputed_frames) and po_df >= 1:
                po_p = ModelComparison.d2_pool(brant[c], po_df)["p"]
            per_step = {}
            for name, by_col in steps.items():
                b, se = by_col[c]
                step = (YlivertainenInferenceMultivariate._rubin_pool(np.array(b), np.array(se), n_com)
                        if len(b) == len(imputed_frames) else {"or": np.nan, "or_ci_lo": np.nan, "or_ci_hi": np.nan})
                per_step.update({name: step["or"], f"{name}_ci_lo": step["or_ci_lo"], f"{name}_ci_hi": step["or_ci_hi"]})
            rows.append({"predictor_col": c, **pooled, "n_models": len(coefs[c]),
                         "intercept_coef": np.nan, "intercept_or": np.nan,
                         "z_mu": float(np.mean(mus[c])) if mus[c] else np.nan,
                         "z_sd": float(np.mean(sds[c])) if sds[c] else np.nan,
                         "z_log": design_metadata.get(c, {}).get("log", False),
                         "z_step": design_metadata.get(c, {}).get("step", np.nan),
                         "contrast": design_metadata.get(c, {}).get("contrast", ""),
                         "proportional_odds_chi2": float(np.mean(brant[c])) if brant[c] else np.nan,
                         "proportional_odds_p": po_p, "proportional_odds_df": po_df,
                         "proportional_odds_method": " / ".join(sorted(methods[c])), **per_step})
        pooled_df = pd.DataFrame(rows)
        pooled_df["target"] = target
        return pooled_df, vif_df

    @staticmethod
    def _predictor_label(row: pd.Series, *, plots=None) -> str:
        """Predictor name plus the contrast its odds ratio actually describes.

        Continuous predictors are z-standardised before fitting, so their OR is per
        one standard deviation, not per natural unit. Without saying so, a column
        labelled "Volume (cm³)" invites the reader to take an OR of 1.17 as
        per-cm³ and dismiss what may be the strongest continuous effect in the model.

        An original-scale measurement names its SD ("per SD = 0.17"). A log-scaled one is shown
        per its step (``_per_step``), never per SD in log units — "1.16" would read as 1.16 cm³.
        The words come from the saved contrast and step, so later settings never relabel a result.
        """
        label = (plots or _general_plots()).prettify_label(row["predictor_col"])
        contrast = row.get("contrast")
        if not isinstance(contrast, str) or not contrast:
            return label
        sd, step = row.get("z_sd"), row.get("z_step")
        if contrast.startswith("log scale") and isinstance(step, (int, float, np.number)) and np.isfinite(step):
            return ModelScale.name(label, step=float(step))
        if contrast == "per 1 SD, original scale":
            finite = isinstance(sd, (int, float, np.number)) and np.isfinite(sd) and sd > 0
            return ModelScale.name(label, sd=f"{sd:.{0 if abs(sd) >= 10 else 2}f}" if finite else None)
        return f"{label} ({contrast})"

    @staticmethod
    def _per_step(rows: pd.DataFrame) -> pd.DataFrame:
        """Log-scale rows re-expressed from per SD of the log to per their saved step (per doubling)."""
        rows = rows.copy()
        if not {"z_log", "z_sd", "z_step", "or", "or_ci_lo", "or_ci_hi"} <= set(rows):
            return rows
        cols = ["or", "or_ci_lo", "or_ci_hi"]
        for i in rows.index[rows["z_log"].astype(bool) & rows["z_step"].notna()]:
            rows.loc[i, cols] = ModelScale.per_step(rows.loc[i, cols].to_numpy(dtype=float),
                                                    float(rows.at[i, "z_sd"]), float(rows.at[i, "z_step"]))
        return rows


    @staticmethod
    def _empty_inferential_df() -> pd.DataFrame:
        return pd.DataFrame(columns=_INFERENTIAL_COLS)

    @staticmethod
    def _summarize_multivariable_cases(
        df: pd.DataFrame,
        schema: dict[str, ColSpec],
        targets: Sequence[str],
        predictors: Sequence[str] | None = None,
        *,
        variants: Sequence[InferentialModelVariant | dict] | None = None,
        positive_class: dict | None = None,
        vif_threshold: float = MODEL_VIF_MAX,
    ) -> pd.DataFrame:
        """Complete-case counts for multivariable logistic (design + VIF prune + dropna)."""
        positive_class = positive_class or {}
        model_variants = YlivertainenInferenceMultivariate._normalize_inferential_variants(predictors, variants)
        rows: list[dict] = []
        n_total = len(df)

        for variant in model_variants:
            for target in YlivertainenInferenceMultivariate._variant_targets(variant, targets):
                if target not in df.columns:
                    continue
                ordinal = YlivertainenInferenceMultivariate._target_is_ordinal(df[target], schema.get(target))
                if not ordinal and not YlivertainenInferenceMultivariate._target_is_binary(df[target], schema.get(target)):
                    continue
                X, _, _ = YlivertainenInferenceMultivariate._build_design(df, schema, variant.predictors)
                Xp, _ = YlivertainenInferenceMultivariate._prune_by_vif(X, threshold=vif_threshold)
                # Ordinal: "events" = patients in the smallest group, the limiting count for EPV.
                y_enc = (YlivertainenInferenceMultivariate._ordinal_codes(df[target], schema.get(target)) if ordinal
                         else YlivertainenInferenceMultivariate._encode_target(df[target], positive_class.get(target))[0])
                sub = pd.concat([y_enc.rename("_y"), Xp], axis=1).dropna()
                n_used = len(sub)
                # EPV power uses the minority class count, not the encoded positive class.
                if n_used:
                    y_counts = sub["_y"].value_counts()
                    n_events = int(y_counts.min()) if len(y_counts) >= 2 else 0
                else:
                    n_events = 0
                n_params = len(Xp.columns)
                rows.append({
                    "target": target,
                    "model_id": variant.model_id,
                    "model_title": variant.title,
                    "model_link": variant.link,
                    "experimental": variant.experimental,
                    "n_rows_total": n_total,
                    "n_complete_cases": n_used,
                    "n_rows_dropped": n_total - n_used,
                    "n_outcome_events": n_events,
                    "n_design_columns": n_params,
                    "epv": round(n_events / n_params, 1) if n_params else np.nan,
                })
        return pd.DataFrame(rows)

    @staticmethod
    def _run_inferential(
        imputed_frames: list[pd.DataFrame],
        schema: dict[str, ColSpec],
        *,
        targets: Sequence[str],
        predictors: Sequence[str] | None = None,
        variants: Sequence[InferentialModelVariant | dict] | None = None,
        positive_class: dict | None = None,
        vif_threshold: float = MODEL_VIF_MAX,
        output_root: Path | str = OUTPUT_ROOT,
        selection_candidates: Sequence[str] | None = None,
        n_bootstrap: int | None = None,
        nested_resamples=None,
        measured: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        """
        Run multivariable logistic regression per target × model variant with Rubin
        pooling over the MICE imputations. Returns combined long-format results and
        writes the checkpoint tables (model checks, comparison, selection, validation)
        under ``<output_root>/inferential/tables/``.

        Pass ``predictors=`` for a single model, or ``variants=`` for multiple named
        predictor sets (e.g. literature-based models). Each variant may set its own
        ``target``; otherwise all ``targets=`` are fit.

        ``imputed_frames`` are the completed datasets from ``mice.load()``.

        ``selection_candidates`` is the EDA predictor pool handed to
        ``ModelComparison.run_comparison_stage`` for its own top-k variable
        selection (combined-vs-single comparison tables). It is independent of
        ``predictors=``/``variants=``, which choose the multivariable models
        actually fitted here.
        """
        if n_bootstrap is None:
            raise ValueError("Set the number of bootstrap resamples (the 🎛️ run-settings cell).")
        output_root = Path(output_root)
        if imputed_frames is None:
            raise ValueError("Pass the imputed frames from mice.load().")

        tabs_dir = YlivertainenInferenceMultivariate._ensure_dirs(output_root)
        positive_class = positive_class or {}
        model_variants = YlivertainenInferenceMultivariate._normalize_inferential_variants(predictors, variants)
        target_classes = {}
        imputed_frames = [frame.copy() for frame in imputed_frames]
        from heavy_machinery.cleaning import require_supported_target
        for target in dict.fromkeys(t for variant in model_variants for t in YlivertainenInferenceMultivariate._variant_targets(variant, targets)):
            if target in imputed_frames[0]:
                require_supported_target(imputed_frames[0][target], target, schema.get(target))
            if target not in imputed_frames[0] or not YlivertainenInferenceMultivariate._target_is_binary(imputed_frames[0][target], schema.get(target)):
                continue
            _, selected_class = YlivertainenInferenceMultivariate._encode_target(imputed_frames[0][target], positive_class.get(target))
            target_classes[target] = selected_class
            for frame in imputed_frames:
                frame[target], _ = YlivertainenInferenceMultivariate._encode_target(frame[target], selected_class)
        positive_class = {target: 1 for target in target_classes}

        # Patients, events and EPV per variant, shown by ``inference.model_checks``.
        cases_df = YlivertainenInferenceMultivariate._summarize_multivariable_cases(
            imputed_frames[0], schema,
            targets=targets,
            variants=model_variants,
            positive_class=positive_class,
            vif_threshold=vif_threshold,
        )

        clock = [("start", time.perf_counter())]
        print("1/3 Fitting models with ML", flush=True)
        all_rows = {}
        validation_variants = []
        vif_by_model = {}
        ml_broken = set()  # models whose full-data ML fit failed: Firth without an ML validation
        po_rows = []  # proportional-odds (Brant) test per predictor of each ordinal model
        ordinal_variants = []

        def fit_pooled(variant, target, estimator):
            pooled_df, vif_df = YlivertainenInferenceMultivariate._fit_multivariable_logistic(
                imputed_frames, schema, target, variant.predictors,
                positive_class=positive_class.get(target),
                vif_threshold=vif_threshold, measured=measured, estimator=estimator,
            )
            pooled_df = pooled_df.merge(vif_df.rename(columns={"predictor": "predictor_col"}),
                                        on="predictor_col", how="left")
            pooled_df["target_positive_class"] = target_classes.get(target)
            pooled_df["model_id"] = variant.model_id
            pooled_df["model_title"] = variant.title
            pooled_df["model_link"] = variant.link
            pooled_df["experimental"] = variant.experimental
            pooled_df["estimator"] = estimator
            return pooled_df, vif_df
        for variant in model_variants:
            for target in YlivertainenInferenceMultivariate._variant_targets(variant, targets):
                if target not in imputed_frames[0].columns:
                    continue
                spec = schema.get(target)
                if YlivertainenInferenceMultivariate._target_is_ordinal(imputed_frames[0][target], spec):
                    key = f"{target}/{variant.model_id}"
                    pooled_df, vif_df = YlivertainenInferenceMultivariate._fit_multivariable_ordinal(
                        imputed_frames, schema, target, variant.predictors, vif_threshold=vif_threshold, measured=measured)
                    print(f"    {variant.model_id} ✅ (ordinal)", flush=True)
                    step_all = [c for c in pooled_df.columns if c.startswith("or_") and c not in ("or_ci_lo", "or_ci_hi")]
                    step_cols = [c for c in step_all if c.startswith("or_ge_") and not c.endswith(("_ci_lo", "_ci_hi"))]
                    adjacent_cols = [c for c in step_all if "_vs_" in c and not c.endswith(("_ci_lo", "_ci_hi"))]
                    for _, row in pooled_df.iterrows():
                        if np.isfinite(row["proportional_odds_p"]):
                            mark = "✅ same effect at every step" if row["proportional_odds_p"] >= 0.05 else "⚠️ effect differs between steps"
                            via = "" if row["proportional_odds_method"] == "Brant" else ", bootstrap variance"
                            print(f"        {row['predictor_col']}: {mark} (Brant p = {row['proportional_odds_p']:.3f}{via})", flush=True)
                            if row["proportional_odds_p"] < 0.05:
                                print("          ↳ OR per step: " + ", ".join(
                                    f"{row[c]:.2f} (≥ {c[len('or_ge_'):]})" for c in step_cols), flush=True)
                                print("          ↳ OR adjacent: " + ", ".join(
                                    f"{row[c]:.2f} ({c[len('or_'):].replace('_vs_', ' vs ')})" for c in adjacent_cols), flush=True)
                        else:
                            print(f"        {row['predictor_col']}: proportional-odds test not available (separation)", flush=True)
                    po_rows.extend({"target": target, "model_id": variant.model_id, "predictor": r["predictor_col"],
                                    "chi2": r["proportional_odds_chi2"], "df": r["proportional_odds_df"],
                                    "p": r["proportional_odds_p"], "method": r["proportional_odds_method"],
                                    "or": r["or"], "or_ci_lo": r["or_ci_lo"], "or_ci_hi": r["or_ci_hi"],
                                    **{c: r[c] for c in step_all}}
                                   for _, r in pooled_df.iterrows())
                    vif_by_model[(target, variant.model_id)] = vif_df
                    pooled_df = pooled_df.drop(columns=["proportional_odds_chi2", "proportional_odds_p", "proportional_odds_df",
                                                        "proportional_odds_method", *step_all])
                    pooled_df = pooled_df.merge(vif_df.rename(columns={"predictor": "predictor_col"}), on="predictor_col", how="left")
                    pooled_df["target_positive_class"] = None
                    pooled_df["model_id"], pooled_df["model_title"] = variant.model_id, variant.title
                    pooled_df["model_link"], pooled_df["experimental"] = variant.link, variant.experimental
                    pooled_df["estimator"] = "ordinal"
                    all_rows[key] = pooled_df
                    ordinal_variants.append(replace(variant, target=target))
                    continue
                if not YlivertainenInferenceMultivariate._target_is_binary(imputed_frames[0][target], spec):
                    warnings.warn(
                        f"Inferential skipped for '{target}' / '{variant.model_id or 'default'}': "
                        f"multivariable logistic requires a binary outcome "
                        f"(got kind={getattr(spec, 'kind', '?')}).",
                        stacklevel=2,
                    )
                    continue
                key = f"{target}/{variant.model_id}"
                try:
                    pooled_df, vif_df = fit_pooled(variant, target, "ml")
                except ValueError:
                    pooled_df, vif_df = fit_pooled(variant, target, "firth")
                    ml_broken.add(key)
                print(f"    {variant.model_id} ✅" if key not in ml_broken else
                      f"    {variant.model_id}: ML fit failed (separation or no convergence) → Firth ✅", flush=True)
                declared = YlivertainenInferenceMultivariate._build_design(
                    imputed_frames[0], schema, variant.predictors)[0].columns
                dropped = [c for c in declared if c not in set(pooled_df["predictor_col"])]
                if dropped:
                    warnings.warn(
                        f"Model {variant.model_id!r}: VIF above {vif_threshold} removed "
                        f"{', '.join(dropped)}; it is fitted without them.",
                        stacklevel=2,
                    )
                vif_by_model[(target, variant.model_id)] = vif_df
                all_rows[key] = pooled_df
                validation_variants.append(replace(variant, target=target))

        if not all_rows:
            return YlivertainenInferenceMultivariate._empty_inferential_df()

        # Per model: patients, events, predictors, events per predictor, and the
        # highest VIF left in its design (shown by inference.model_checks).
        def highest_vif(target, model_id):
            vif = vif_by_model.get((target, model_id))
            if vif is None or not vif["vif"].notna().any():
                return np.nan, None
            row = vif.loc[vif["vif"].idxmax()]
            return float(row["vif"]), str(row["predictor"])
        checks = cases_df.rename(columns={"n_complete_cases": "n", "n_outcome_events": "events",
                                          "n_design_columns": "predictors"})
        worst = [highest_vif(t, m) for t, m in zip(checks["target"], checks["model_id"])]
        checks["max_vif"] = [v for v, _ in worst]
        checks["max_vif_predictor"] = [c for _, c in worst]
        checks[["target", "model_id", "n", "events", "predictors", "epv", "max_vif", "max_vif_predictor"]].to_parquet(
            tabs_dir / "model_checks.parquet", index=False)
        if po_rows:
            pd.DataFrame(po_rows).to_parquet(tabs_dir / "proportional_odds.parquet", index=False)
        ordinal_results = {}
        if ordinal_variants:
            print(f"2/3 Bootstrap validation, ordinal ({n_bootstrap} draws per model)", flush=True)
            if selection_candidates is not None:
                o_target = ordinal_variants[0].target
                o_spec = schema.get(o_target)
                levels = YlivertainenInferenceMultivariate._ordinal_levels(imputed_frames[0][o_target], o_spec)
                coded = [f.assign(**{o_target: YlivertainenInferenceMultivariate._ordinal_codes(f[o_target], o_spec)})
                         for f in imputed_frames]
                sizes = [int(m.group(1)) for v in ordinal_variants
                         if (m := re.fullmatch(r"top_(\d+)_variables", str(v.model_id)))]
                ordinal_results = ModelComparison.run_comparison_stage(
                    coded[0], schema, ordinal_variants, o_target, tabs_dir, frames=coded, n_bootstrap=n_bootstrap,
                    vif_threshold=vif_threshold, candidates=selection_candidates, k_top=sizes[0] if sizes else None,
                    selected_model_ids=YlivertainenInferenceMultivariate._selected_model_ids(ordinal_variants),
                    levels=levels)["validation"]
            for v in ordinal_variants:
                key = f"{v.target}/{v.model_id}"
                if key not in ordinal_results:
                    ordinal_results.update(ModelValidation.validate_ordinal_variants(
                        imputed_frames, schema, [v], n_bootstrap=n_bootstrap, vif_threshold=vif_threshold))
                result = ordinal_results[key]
                c = next(m for m in result["metrics"] if m["metric"] == "C-index")
                slopes = ", ".join(f"≥ {s['level']} {s['slope_corrected']:.2f}" for s in result["calibration"]["steps"])
                print(f"    {v.model_id}: ✅ {result['successful_bootstraps']}/{n_bootstrap} draws used, "
                      f"C-index {c['apparent']:.2f} (corrected {c['optimism_corrected']:.2f}), "
                      f"calibration slope {slopes}", flush=True)
                all_rows[f"{v.target}/{v.model_id}"]["ml_failed_share"] = np.nan
            print("3/3 ML or Firth: ordinal models stay ML (no Firth version for ordinal models)", flush=True)
        if not validation_variants:
            (tabs_dir / "validation_by_model.json").write_text(json.dumps(ordinal_results, indent=2))
            combined = pd.concat(all_rows.values(), ignore_index=True)
            return combined[[c for c in [*_INFERENTIAL_COLS, "target_positive_class"] if c in combined.columns]]

        # Every model is validated with ML, then switched to Firth where ML fails; only then does the
        # comparison stage run, reusing these results, so every table shows the saved estimator.
        clock.append(("Model fits", time.perf_counter()))
        print(f"2/3 Bootstrap validation with ML ({n_bootstrap} draws per model)", flush=True)
        sizes = [int(m.group(1)) for v in model_variants
                 if (m := re.fullmatch(r"top_(\d+)_variables", str(v.model_id)))]
        k_top = sizes[0] if sizes else None
        from library_of_stones import models as study_models
        validation_options = dict(
            n_bootstrap=n_bootstrap, vif_threshold=vif_threshold, selection_candidates=selection_candidates,
            selected_model_ids=YlivertainenInferenceMultivariate._selected_model_ids(model_variants),
            temporal_split=getattr(study_models, "TEMPORAL_SPLIT", None))
        validated = {}
        for v in validation_variants:
            key = f"{v.target}/{v.model_id}"
            if key in ml_broken:
                continue
            try:
                validated.update(ModelValidation.validate_model_variants(imputed_frames, schema, [v], **validation_options))
            except (ValueError, RuntimeError, np.linalg.LinAlgError):
                ml_broken.add(key)  # the apparent (full-data) ML fit failed inside validation
        # Models in declaration order, then the comparison's single-predictor entries.
        validation_results = {key: validated.get(key)
                              for key in (f"{v.target}/{v.model_id}" for v in validation_variants)}
        validation_results.update(ordinal_results)

        def fit_failures(result):
            return round(ModelValidation.fit_failure_share(result) * result["bootstrap_resamples"])
        for v in validation_variants:
            key = f"{v.target}/{v.model_id}"
            result = validation_results.get(key)
            if key in ml_broken or result is None:
                print(f"    {v.model_id}: not validated with ML (its ML fit failed)", flush=True)
            else:
                n = fit_failures(result)
                total = result["bootstrap_resamples"]
                print(f"    {v.model_id}: {n}/{total} fits failed ({100 * n / total:.1f}%)", flush=True)

        def outcome(result):
            auc = next((m for m in result.get("metrics", []) if m["metric"] == "AUC"), None)
            used = f"✅ {result['successful_bootstraps']}/{result['bootstrap_resamples']} draws used"
            return used + (f", AUC {auc['apparent']:.2f} (corrected {auc['optimism_corrected']:.2f})" if auc else "")

        # ML → Firth: a model whose ML fit failed, or whose ML bootstrap fits failed in more
        # than FIRTH_FAILURE_SHARE of draws, is refitted and revalidated with Firth.
        # Draws with one outcome class or no selected predictor are not fit failures.
        limit = YlivertainenInferenceMultivariate.FIRTH_FAILURE_SHARE
        clock.append(("Bootstrap validation", time.perf_counter()))
        print(f"3/3 ML or Firth (Firth when more than {limit:.0%} of ML fits fail)", flush=True)
        for v in validation_variants:
            key = f"{v.target}/{v.model_id}"
            result = validation_results.get(key)
            n_failed = None  # None: the full-data ML fit itself failed
            if key in ml_broken or result is None:
                share = 1.0 if key in ml_broken else np.nan
            else:
                n_failed = fit_failures(result)
                share = n_failed / result["bootstrap_resamples"]
            if share > limit:
                reason = "ML fit failed" if key in ml_broken else f"{share:.1%} > {limit:.0%}"
                print(f"    {v.model_id}: {reason} → refitting with Firth … ", end="", flush=True)
                if key not in ml_broken:
                    all_rows[key], vif_by_model[(v.target, v.model_id)] = fit_pooled(v, v.target, "firth")
                result = ModelValidation.validate_model_variants(
                    imputed_frames, schema, [v], estimator="firth", **validation_options)[key]
                validation_results[key] = result
                print(outcome(result), flush=True)
            elif result is not None:
                print(f"    {v.model_id}: {share:.1%} ≤ {limit:.0%} → stays ML {outcome(result)}", flush=True)
            if result is not None:
                result.update(ml_failed_share=share, ml_failed_bootstraps=n_failed)
            all_rows[key]["ml_failed_share"] = share

        if selection_candidates is None:
            warnings.warn(
                "No selection_candidates given — the combined-vs-single comparison "
                "stage is skipped and its tables are not written.",
                stacklevel=2,
            )
        else:
            validation_results.update(ModelComparison.run_comparison_stage(
                imputed_frames[0], schema, model_variants, targets[0], tabs_dir,
                frames=imputed_frames,
                n_bootstrap=n_bootstrap,
                vif_threshold=vif_threshold,
                candidates=selection_candidates,
                selected_model_ids=YlivertainenInferenceMultivariate._selected_model_ids(model_variants),
                k_top=k_top,
                validated={k: v for k, v in validation_results.items() if v is not None},
            )["validation"])

        # Nested (bootstrap-then-impute) validation beside the ordinary one: same draws,
        # imputation repeated inside each resample, same estimator as the saved model.
        clock.append(("ML or Firth", time.perf_counter()))
        if nested_resamples:
            selected_ids = YlivertainenInferenceMultivariate._selected_model_ids(model_variants)
            inner = len(next(iter(nested_resamples.values())))
            print(f"Nested validation: {len(nested_resamples)} resamples x {inner} imputations each", flush=True)
            for v in validation_variants:
                key = f"{v.target}/{v.model_id}"
                if validation_results.get(key) is None:
                    continue
                pick = v.model_id in selected_ids and selection_candidates
                nested = ModelValidation.validate_nested(
                    imputed_frames, nested_resamples, schema, list(v.predictors), v.target,
                    candidates=selection_candidates if pick else None,
                    selection_k=len(v.predictors) if pick else None,
                    estimator=str(all_rows[key]["estimator"].iloc[0]), vif_threshold=vif_threshold)
                validation_results[key]["nested"] = nested
                if inner > 1:
                    # The same set with only the first imputation of every resample: what m = 1 would have given.
                    validation_results[key]["nested_m1"] = ModelValidation.validate_nested(
                        imputed_frames, {b: list(found)[:1] for b, found in nested_resamples.items()}, schema,
                        list(v.predictors), v.target, candidates=selection_candidates if pick else None,
                        selection_k=len(v.predictors) if pick else None,
                        estimator=str(all_rows[key]["estimator"].iloc[0]), vif_threshold=vif_threshold)
                auc = next(m for m in nested["metrics"] if m["metric"] == "AUC")
                print(f"    {v.model_id}: corrected AUC {auc['optimism_corrected']:.3f} "
                      f"(MC SE {auc['mc_se']:.4f}), {nested['successful_bootstraps']} resamples used", flush=True)
        (tabs_dir / "validation_by_model.json").write_text(json.dumps(validation_results, indent=2))
        if nested_resamples:
            clock.append(("Nested validation", time.perf_counter()))
        steps = [(name, t - clock[i][1]) for i, (name, t) in enumerate(clock[1:])]
        steps.append(("Total", time.perf_counter() - clock[0][1]))
        show = lambda sec: f"{int(sec // 60)} min {sec % 60:.0f} s" if sec >= 60 else f"{sec:.1f} s"
        print("-" * 64 + "\n⏱️ INFERENCE TIMING\n" + "\n".join(f"   {name:<20} {show(sec)}" for name, sec in steps), flush=True)

        combined = pd.concat(all_rows.values(), ignore_index=True)
        return combined[[c for c in [*_INFERENTIAL_COLS, "target_positive_class"] if c in combined.columns]]


    @staticmethod
    def _selection_k(y: pd.Series, k=None) -> int:
        """The Riley maximum for this outcome whenever ``RILEY_ANTICIPATED_C`` is set (a different ``k`` follows
        it, with a warning); otherwise ``k`` as set, else 6."""
        from library_of_stones import models
        c = getattr(models, "RILEY_ANTICIPATED_C", None)
        y = y.dropna()
        minority = int(y.value_counts().min()) if y.nunique() == 2 else 0
        if c is None or not minority:
            return VariableSelection.SELECTION_K if k is None else int(k)
        riley = max(1, RileySampleSize.max_parameters(len(y), minority / len(y), c))
        if k is not None and int(k) != riley:
            warnings.warn(f"MODEL_SELECTION_K = {k} differs from the Riley maximum ({riley} at C {c}); "
                          f"the top-k model takes {riley}.", UserWarning, stacklevel=2)
        return riley

    def _select_notebook_models(self, literature, experimental, candidates, selection_target, positive_class=None,
                                k=None):
        """``k`` predictors for the top-k model: the Riley maximum when ``RILEY_ANTICIPATED_C`` is set in
        models.py, else ``MODEL_SELECTION_K``, else 6."""
        frame = self.imputed_frames[0]
        fixed = getattr(self, "selection_k", None)
        k = fixed if fixed is not None else self._selection_k(frame[selection_target], k)
        candidates = [col for col in candidates if col in frame]
        variants = resolve_inferential_variants(frame, literature, experimental)
        outcome = selection_target
        y = frame[outcome].to_numpy()
        for other in self.imputed_frames:
            ModelComparison._require_same_patients(frame.index, y, other.index, other[outcome].to_numpy(),
                                   comparison='Model selection across imputations')
        spec = self.schema.get(outcome)
        if self._target_is_ordinal(frame[outcome], spec):
            y = self._ordinal_codes(frame[outcome], spec).to_numpy()
        else:
            y, _ = YlivertainenInferenceMultivariate._encode_target(frame[outcome], positive_class)
        selection_frames = [self._selection_frame(f, self.schema, candidates) for f in self.imputed_frames]
        candidates = [c for c in candidates if all(c in f for f in selection_frames)]
        selected, _ = VariableSelection.select_variables_imputed(
            selection_frames, y, candidates, k=k,
            rho_max=VariableSelection.SELECTION_RHO_MAX,
        )
        if not selected:
            raise ValueError("No predictor survived selection; no reference model can be built.")
        variants.append(YlivertainenInferenceMultivariate.InferentialModelVariant(
            self.TOP_1_ID, f"Top 1 variable by discrimination | {outcome}", "", outcome, (selected[0],), True))
        if k > 1:  # k = 1 is the top 1 model already
            variants.append(YlivertainenInferenceMultivariate.InferentialModelVariant(
                f"top_{k}_variables", f"Top {len(selected)} variables by discrimination | {outcome}", "", outcome, tuple(selected), True))
        return variants, candidates

    @property
    def top_k(self):
        """k of the saved best-AUC model (``top_<k>_variables``); None before results or when k was 1."""
        ids = [] if self.results is None else self.results["model_id"].astype(str)
        return next((int(m.group(1)) for i in ids if (m := re.fullmatch(r"top_(\d+)_variables", i))), None)

    #🟧🟧🟧 FUNCTIONALITY

    def _outcome(self):
        """The notebook TARGET; inference has no other source for it."""
        if getattr(self, "target", None) is None:
            raise ValueError("No target: pass target=TARGET to YlivertainenInferenceMultivariate.")
        return self.target

    def _leak_free_models(self):
        """Declared models and selection candidates minus anything that would predict the target by construction.

        Left out, with a 🚫 line naming the reason: the target itself, outcome columns
        (``PREDICTOR(outcome=True)``) and predictors built from the target. A model holding one
        is dropped whole. Models without their own ``target`` take the notebook's.
        """
        from library_of_stones import models
        from heavy_machinery.cleaning import leaky_predictors
        target = self._outcome()
        built = leaky_predictors(target, getattr(self, "derivation_log", None), models.EDA_PREDICTORS)
        outcomes = {s.name for s in models.EDA_PREDICTORS if getattr(s, "outcome", False)} - {target}
        leaky = built | outcomes | {target}

        def describe(names):
            return ", ".join(n + (" (the target itself)" if n == target else " (an outcome)" if n in outcomes
                                  else f" (built from the target {target})") for n in names)
        kept = {}
        for group in ("LITERATURE_MODEL_VARIANTS", "EXPERIMENTAL_MODEL_VARIANTS"):
            kept[group] = []
            for variant in getattr(models, group):
                variant = {**variant, "target": variant.get("target") or target}
                bad = [p for p in variant["predictors"] if p in leaky]
                if variant["target"] == target and bad:
                    print(f"🚫 Model {variant['id']} dropped: {describe(bad)}.")
                    continue
                kept[group].append(variant)
        candidates = [c for c in models.MODEL_SELECTION_CANDIDATES if c not in leaky]
        left_out = [c for c in models.MODEL_SELECTION_CANDIDATES if c in leaky]
        if left_out:
            print(f"🚫 Selection left out {describe(left_out)}.")
        return kept["LITERATURE_MODEL_VARIANTS"], kept["EXPERIMENTAL_MODEL_VARIANTS"], candidates, target

    def _calculate(self):
        """Fit the models declared in library_of_stones/models.py, plus the two selected ones."""
        literature, experimental, candidates, target = self._leak_free_models()
        from library_of_stones import models
        variants, selection_candidates = self._select_notebook_models(
            literature,
            experimental,
            candidates,
            target,
            k=getattr(models, "MODEL_SELECTION_K", None),
        )
        targets = list(dict.fromkeys(item.target for item in variants))
        # Non-convergence is counted and reported by validation; statsmodels' own
        # warnings would only repeat it on the console.
        # Overflow/divide-by-zero from ML fits under separation, and the per-model count of
        # excluded draws, are shown by the step-by-step printout and the failure schematic.
        with warnings.catch_warnings(), np.errstate(over="ignore", divide="ignore"):
            warnings.simplefilter("ignore", ConvergenceWarning)
            warnings.filterwarnings("ignore", message="overflow encountered", category=RuntimeWarning)
            warnings.filterwarnings("ignore", message="divide by zero encountered", category=RuntimeWarning)
            warnings.filterwarnings("ignore", message=r"\d+ of \d+ draws excluded", category=UserWarning)
            with ModelValidation.parallel(getattr(self, "cores", None)):
                self.results = self._run_inferential(
                    schema=self.schema, imputed_frames=self.imputed_frames, targets=targets,
                    variants=variants, selection_candidates=selection_candidates,
                    output_root=self.output_root, n_bootstrap=self.resamples,
                    measured=self.measured,
                    nested_resamples=(getattr(self, "nested", None) or {}).get("frames"),
                )
        return self.results

    @property
    def table(self):
        """Formatted view; numeric results remain available for calculations and plots."""
        if self.results is None:
            raise ValueError("Run or load inference before displaying its table.")
        return self._display_table(self.results)

    def _check_table(self, name):
        if name not in self._tables:
            raise ValueError(f"No {name} table yet; call inference.load() (or inference.run()) first.")
        return self._display_table(self._tables[name])

    @property
    def proportional_odds(self):
        """Ordinal targets: per model and predictor, the Brant test — is the effect the same at every step?

        p ≥ 0.05: the single ordinal OR describes every step. p < 0.05: the effect differs between steps,
        so the OR is an average of unequal effects; read ``or_ge_<level>`` instead: the OR of reaching that
        level or worse (a yes/no model per step), with its 95% CI.
        """
        self._check_table("proportional_odds")
        saved = self._tables["proportional_odds"].sort_values(["target", "model_id", "p"], ignore_index=True)
        table = self._display_table(saved.rename(columns={"p": "brant_p"}))
        for col in [c for c in saved.columns if f"{c}_ci_lo" in saved.columns]:   # "or", "or_ge_<level>"
            table[col] = [self.plots.fmt_est_ci(e, lo, hi) for e, lo, hi in zip(
                saved[col], saved[f"{col}_ci_lo"], saved[f"{col}_ci_hi"])]
            table = table.drop(columns=[f"{col}_ci_lo", f"{col}_ci_hi"]).rename(columns={col: f"{col} (95% CI)"})
        return table

    @property
    def sample_size(self):
        """Riley's minimum sample size (pmsampsize) for the target at ``RILEY_ANTICIPATED_C`` in models.py, as a
        flowchart of what each number means: the most predictor parameters these patients and events support.
        The numbers alone: ``RileySampleSize.table``."""
        from library_of_stones import models
        c = getattr(models, "RILEY_ANTICIPATED_C", None)
        if c is None:
            raise ValueError("Set RILEY_ANTICIPATED_C in models.py: the C-statistic expected from prior studies.")
        y = self.imputed_frames[0][self._outcome()].dropna()
        return self.plots.plot_sample_size(RileySampleSize.flow(len(y), int(y.value_counts().min()), c))[0]

    @property
    def model_checks(self):
        """Per model: patients, high-grade events, predictor parameters, highest VIF, and the most parameters
        Riley's criteria allow for that model's patients and events (``RILEY_ANTICIPATED_C`` in models.py),
        with ⚠️ on a model over it. Without an anticipated C, events per predictor (EPV) as before."""
        from library_of_stones import models
        self._check_table("model_checks")
        saved = self._tables["model_checks"].copy()
        c = getattr(models, "RILEY_ANTICIPATED_C", None)
        if c is None or not {"n", "events", "predictors"} <= set(saved):
            return self._display_table(saved)
        saved["riley_max_predictors"] = [RileySampleSize.max_parameters(int(n), e / n, c) if n else 0
                                         for n, e in zip(saved["n"], saved["events"])]
        table = self._display_table(saved.drop(columns="epv", errors="ignore"))
        table["within_riley"] = ["Yes" if p <= m else "No ⚠️" for p, m in zip(saved["predictors"], saved["riley_max_predictors"])]
        return table

    @property
    def selection(self):
        """How the top-k model picked its predictors: one readable row per candidate, most often picked first.

        Picked in resamples: how often the same walk chose it across the bootstrap resamples.
        Single-predictor AUC: direction-corrected (ADC 0.39 reads 0.61), mean over the imputations.
        """
        if "selection" not in self._tables:
            raise ValueError("No selection table yet; call inference.load() (or inference.run()) first.")
        saved = self._tables["selection"].sort_values(
            ["resample_selection_count", "discrimination_mean", "variable"], ascending=[False, False, True],
            na_position="last", ignore_index=True)
        label = self.plots.prettify_label
        names = sorted(saved["variable"], key=len, reverse=True)

        def why(text):
            for name in names:  # longest first, so volume_cm3 is not caught by a shorter name
                pretty = label(name)
                text = text.replace(name, pretty if pretty[:2].isupper() else pretty[:1].lower() + pretty[1:])
            text = text.replace(">", "> ")
            return text[:1].upper() + text[1:] if text[:1].isascii() else text

        def picked(count, total):
            if pd.isna(total) or not total:
                return ""
            return f"{int(count)}/{int(total)} ({self.plots.fmt_pct(count / total, decimals=0)})"

        return pd.DataFrame({
            "Predictor": saved["variable"].map(label),
            "Picked in resamples": [picked(c, t) for c, t in zip(saved["resample_selection_count"],
                                                                 saved["resample_selection_total"])],
            "In final model": saved["kept"].map({True: "✅", False: "—"}),
            f"Single-predictor {'C-index' if self._metric_name(saved) == 'c_index' else 'AUC'}": saved["discrimination_mean"].map(
                lambda v: "" if pd.isna(v) else self.plots.fmt_est(v)),
            "Why left out": saved["exclusion_reason"].fillna("").map(why),
        })

    def model_vs_singles(self, model_id):
        """One model against each of its own predictors: both AUCs, the gain (95% CI) and the model-fit p.

        The gain and its interval are optimism-corrected and printed as one value, so they share decimals.
        Strongest single predictor first.
        """
        if "model_vs_singles" not in self._tables or "model_checks" not in self._tables:
            raise ValueError("No model_vs_singles table yet; call inference.load() (or inference.run()) first.")
        checks = self._tables["model_checks"]
        known = checks.loc[checks["model_id"].eq(model_id)]
        if known.empty:
            raise ValueError(f"No model {model_id!r}; choose one of: " + ", ".join(checks["model_id"]))
        if int(known["predictors"].iloc[0]) == 1:
            return f"{model_id} has one predictor, nothing to compare."
        vs = self._tables["model_vs_singles"]
        m = self._metric_name(vs)
        rows = vs.loc[vs["model_id"].eq(model_id)].sort_values(
            [f"{m}_single_corrected", "single"], ascending=[False, True], ignore_index=True)
        fmt = self.plots
        return pd.DataFrame({
            "single": rows["single"],
            f"{m}_model_corrected": rows[f"{m}_model_corrected"].map(fmt.fmt_est),
            f"{m}_single_corrected": rows[f"{m}_single_corrected"].map(fmt.fmt_est),
            f"delta_{m}_corrected": [fmt.fmt_est_ci(e, lo, hi) for e, lo, hi in zip(
                rows[f"delta_{m}_corrected"], rows["delta_ci_lo_corrected"], rows["delta_ci_hi_corrected"])],
            "d2_p": self._display_table(rows[["d2_p"]])["d2_p"],
            "d2_p_holm": self._display_table(rows[["d2_p_holm"]])["d2_p_holm"],
        })

    @property
    def single_predictors(self):
        """Each predictor on its own: patients, events, apparent and optimism-corrected AUC; strongest first."""
        if "single_predictors" not in self._tables:
            raise ValueError("No single_predictors table yet; call inference.load() (or inference.run()) first.")
        table = self._tables["single_predictors"]
        return self._display_table(table.sort_values(
            [f"{self._metric_name(table)}_corrected", "predictor"], ascending=[False, True], ignore_index=True))

    @staticmethod
    def _metric_name(table):
        """'c_index' when the saved table is from an ordinal target, else 'auc'."""
        return "c_index" if any(c.startswith(("c_index", "delta_c_index")) for c in table.columns) else "auc"

    @property
    def model_fit_comparison(self):
        """Supporting model-fit tests; display only, with shared number formatting."""
        if self._model_fit_results is None:
            raise ValueError("No model-fit comparison results. Run configured inference models, then run or load their saved results.")
        table = self._model_fit_results.drop(columns="status", errors="ignore")
        return self._display_table(table)

    @property
    def validation_failures(self):
        records = [dict(model=key, **failure) for key, value in self.validation_results.items()
                   for failure in value.get("failed_bootstraps", [])]
        return pd.DataFrame(records, columns=["model", "resample", "imputation", "stage", "reason", "message", "predictors"])

    def _failure_summaries(self):
        """Per model with failed resamples: counts, why it failed, and the single separating predictor if there is one."""
        summaries = {}
        for key, result in self.validation_results.items():
            failed = result.get("failed_bootstraps")
            if not failed:
                continue
            causes = {tuple((s["predictor"], s["value"], s["outcome"]) for s in f.get("separating") or []) for f in failed}
            cause = next(iter(causes)) if len(causes) == 1 else ()
            converge = all(str(f.get("message", "")).startswith("Model did not converge") for f in failed)
            summaries[key.split("/")[-1]] = dict(
                target=key.split("/")[0], n=len(failed), total=result["bootstrap_resamples"],
                resamples=[f["resample"] for f in failed],
                converge=converge, selection="selection_counts" in result,
                cause=cause[0] if len(cause) == 1 else None)
        return summaries

    @property
    def validation_failure_schematic(self):
        """Excluded bootstrap resamples drawn as a flow: resamples in, exclusions with their cause, resamples used."""
        if not self.validation_results:
            raise ValueError("No validation results yet; call inference.load() (or inference.run()) first.")
        width = 34
        share = f"{self.FIRTH_FAILURE_SHARE:.0%}"
        firth = []
        for key, result in self.validation_results.items():
            if result.get("estimator") != "firth":
                continue
            n, total = result.get("ml_failed_bootstraps"), result["bootstrap_resamples"]
            firth.append(f"{key.split('/')[-1]}: ML fit failed on the full data (separation or no convergence) → fitted with Firth"
                         if n is None else
                         f"{key.split('/')[-1]}: ML fits failed in {n} of {total} resamples ({100 * n / total:.1f}%) > {share} → refitted with Firth")
        firth = "\n".join(firth)
        summaries = self._failure_summaries()
        if not summaries:
            total = next(iter(self.validation_results.values()))["bootstrap_resamples"]
            flow = "\n".join(["Bootstrap resamples".ljust(width) + f"{total:>5}", "  ▼",
                              "Used for optimism correction".ljust(width) + f"{total:>5}"])
            return "\n\n".join(filter(None, [firth, flow]))
        blocks = []
        for model, s in summaries.items():
            n, total = s["n"], s["total"]
            why = "did not converge" if s["converge"] else "could not be fitted"
            lines = ["Bootstrap resamples".ljust(width) + f"{total:>5}", "  │",
                     f"  ├─✖ excluded: {why}".ljust(width) + f"{n:>5}  ({100 * n / total:.1f}%)",
                     "  │     " + ", ".join(f"#{r}" for r in s["resamples"])]
            if s["cause"]:
                predictor, value, outcome = s["cause"]
                label = self.plots.prettify_label(predictor).lower()
                group = self.plots.prettify_level(outcome == 0, s["target"])  # the study's own name for the target group
                if group in ("Yes", "No"):
                    group = f"{self.plots.prettify_label(s["target"]).lower()} = {group.lower()}"
                lines += [f"  │     {'selected' if s['selection'] else 'model included'}: {label}",
                          f"  │     cause: 0 patients ({group.lower()}) {'with' if value else 'without'} {label}",
                          "  │            → complete separation"]
            else:
                lines.append("  │     cause: not identified as separation")
            lines += ["  ▼", "Used for optimism correction".ljust(width) + f"{total - n:>5}"]
            blocks.append("\n".join(lines if len(summaries) == 1 else [model, *lines]))
        return "\n\n".join(filter(None, [firth, *blocks]))


    def _overview_frame(self, target=None):
        """Join verified saved estimates; never fit or read unverified files here."""
        if self._overview_results is None or self.results is None:
            raise ValueError("No model overview results. Run or load inference first.")
        overview = self._overview_results.copy()
        targets = list(overview.target.unique())
        if target is None:
            if len(targets) != 1:
                raise ValueError("Specify target for a multi-target model overview.")
            target = targets[0]
        overview = overview.loc[overview.target.eq(target)].copy()
        expected = set(self.results.loc[self.results.target.eq(target), "model_id"])
        if overview.empty or overview.model_id.duplicated().any() or set(overview.model_id) != expected:
            raise ValueError("Incomplete or ambiguous model overview; recalculate inference.")
        specs = self.results.loc[self.results.target.eq(target)].drop_duplicates("model_id").set_index("model_id")
        for i, row in overview.iterrows():
            validation = self.validation_results.get(f"{target}/{row.model_id}")
            if not validation:
                raise ValueError(f"Missing validation results for {row.model_id}.")
            for metric, prefix in self._overview_metrics(validation):
                matches = [m for m in validation.get("metrics", []) if m["metric"] == metric]
                if len(matches) != 1:
                    raise ValueError(f"Missing or ambiguous {metric} for {row.model_id}.")
                for field, suffix in (("apparent", "apparent"), ("optimism_corrected", "corrected")):
                    value = matches[0][field]
                    if value is None or not np.isfinite(value):
                        raise ValueError(f"Invalid {metric} for {row.model_id}.")
                    name = f"{prefix}_{suffix}"
                    if name in overview and pd.notna(row.get(name)) and not np.isclose(row[name], value, rtol=1e-12, atol=1e-14):
                        raise ValueError(f"Overview and validation disagree for {row.model_id}: {name}.")
                    overview.loc[i, name] = value
            link = specs.loc[row.model_id].get("model_link", "")
            overview.loc[i, "group"] = "Published models, refitted" if pd.notna(link) and str(link).strip() else "Models developed here"
            overview.loc[i, "n"] = validation.get("n", np.nan)
            overview.loc[i, "imputations"] = validation.get("imputations", 1)
            overview.loc[i, "bootstrap_resamples"] = validation.get("bootstrap_resamples", np.nan)
            overview.loc[i, "successful_bootstraps"] = validation.get("successful_bootstraps", np.nan)
        main = "c_index_corrected" if "c_index_corrected" in overview else "auc_corrected"
        return overview.sort_values([main, "model_id"], ascending=[False, True], kind="stable").reset_index(drop=True)

    @staticmethod
    def _overview_metrics(validation):
        """(metric name, column prefix) shown in the model comparison: AUC/Brier/slope, or for an ordered
        target the C-index, AUC per step and calibration slope per step."""
        names = [m["metric"] for m in validation.get("metrics", [])]
        if "C-index" not in names:
            return (("AUC", "auc"), ("Brier score", "brier"), ("Calibration slope", "calibration_slope"))
        def per_step(prefix, column):
            return [(n, column + "_ge_" + re.sub(r"\W+", "_", n.removeprefix(prefix)).strip("_").lower())
                    for n in names if n.startswith(prefix)]
        return (("C-index", "c_index"), *per_step("AUC ≥ ", "auc"), *per_step("Calibration slope ≥ ", "calibration_slope"))

    def _overview_table(self, name, target=None):
        raw = self._overview_frame(target)
        base = ["target", "model_id", "group", "n_predictors"]
        if name == "model_comparison":
            first = self.validation_results[f"{raw.target.iloc[0]}/{raw.model_id.iloc[0]}"]
            columns = base + [f"{prefix}_{kind}" for _, prefix in self._overview_metrics(first)
                              for kind in ("apparent", "corrected")]
        elif name == "model_gain":
            columns = base + [c for c in raw if c.startswith(("best_own_", "delta_", "reference"))]
        else:
            raise ValueError("Choose model_comparison or model_gain.")
        return raw.reindex(columns=columns)


    @property
    def nested_comparison(self):
        """Optimism-corrected AUC, Brier score and calibration slope: current method beside nested
        (imputation repeated inside every resample), with the nested Monte Carlo SE. Then the
        optimism-corrected decision curve by both methods: net benefit at the cohort's rate, and the
        largest gap between the two curves at any whole percent of risk."""
        rows, benefit = [], []
        for key, result in (getattr(self, "validation_results", None) or {}).items():
            if not isinstance(result, dict) or "nested" not in result:
                continue
            row = {"Model": key.split("/", 1)[1]}
            for metric, label in (("AUC", "AUC"), ("Brier score", "Brier"), ("Calibration slope", "Slope")):
                now = next(m for m in result["metrics"] if m["metric"] == metric)
                nest = next(m for m in result["nested"]["metrics"] if m["metric"] == metric)
                row.update({f"{label}, current": now["optimism_corrected"], f"{label}, nested": nest["optimism_corrected"],
                            f"{label}, nested MC SE": nest["mc_se"]})
            row["Resamples used"] = result["nested"]["successful_bootstraps"]
            rows.append(row)
            curve = result["decision_curve"]
            now, nest = (np.asarray(c["model_corrected"], dtype=float) for c in (curve, result["nested"]["decision_curve"]))
            at = int(np.argmin(np.abs(np.asarray(curve["thresholds"]) - curve["prevalence"])))
            rate = f"{curve['thresholds'][at]:.0%}"
            benefit.append({f"Net benefit at {rate}, current": f"{now[at]:.3f}", f"Net benefit at {rate}, nested": f"{nest[at]:.3f}",
                            "Net benefit, largest gap": f"{np.max(np.abs(now - nest)):.3f}"})
        if not rows:
            raise ValueError("No nested validation yet: set nested_resamples > 0 and RUN_MICE and RUN_INFERENCE = True in the 🎛️ run-settings cell.")
        # Net benefit keeps three decimals: the two methods differ in the third.
        return pd.concat([self._display_table(pd.DataFrame(rows)), pd.DataFrame(benefit)], axis=1)

    def _decision_curve_panels(self, target=None, *, min_threshold=.10, max_threshold=.65):
        """Per model with a best single predictor of its own, best corrected AUC first: both optimism-corrected
        decision curves between the two risks, and the runs of whole-percent steps at which the model has more
        net benefit than treating all and none (``beats_defaults``) and than its single predictor too
        (``beats_single``). Read from saved validation; never refits or resamples."""
        if not self.validation_results:
            raise ValueError("No validation results yet; call inference.load() (or inference.run()) first.")
        if target is None:
            target = self._outcome()
        order = self._overview_frame(target)
        margin, panels = ModelValidation.NET_BENEFIT_MARGIN, []

        def runs(ok, t):
            edges = np.flatnonzero(np.diff(np.concatenate([[False], ok, [False]]).astype(int)))
            return [(float(t[a]), float(t[b - 1])) for a, b in zip(edges[::2], edges[1::2])]

        for row in order.loc[order.best_own_single.notna()].itertuples():
            own = self.validation_results[f"{target}/{row.model_id}"]["decision_curve"]
            one = self.validation_results[f"{target}/single:{row.best_own_single}"]["decision_curve"]
            t = np.asarray(own["thresholds"], dtype=float)
            keep = (t >= min_threshold - 1e-9) & (t <= max_threshold + 1e-9)
            t, model = t[keep], np.asarray(own["model_corrected"], dtype=float)[keep]
            single, treat_all = np.asarray(one["model_corrected"], dtype=float)[keep], np.asarray(own["treat_all"], dtype=float)[keep]
            base = np.maximum(treat_all, 0)
            panels.append(dict(model_id=row.model_id, single=row.best_own_single, thresholds=t, model=model,
                               single_curve=single, treat_all=treat_all, prevalence=float(own["prevalence"]),
                               beats_defaults=runs(model > base + margin, t),
                               beats_single=runs(model > np.maximum(base, single) + margin, t)))
        return target, panels

    def decision_curve_ranges(self, *, max_threshold=.65, target=None):
        """Where each model's optimism-corrected decision curve is ahead: one row per model."""
        show = lambda found: ", ".join(f"{lo:.0%}" if lo == hi else f"{lo:.0%}\u2013{hi:.0%}" for lo, hi in found) or "never"
        _, panels = self._decision_curve_panels(target, max_threshold=max_threshold)
        return pd.DataFrame([{"Model": p["model_id"], "Best single predictor": p["single"],
                              "Beats treating all and none at": show(p["beats_defaults"]),
                              "Also beats its best single predictor at": show(p["beats_single"])} for p in panels])

    def missing_data_comparison(self, complete_case):
        """Optimism-corrected AUC, Brier score and calibration slope by every way of handling the missing
        values: complete case (``complete_case``, an inference run on the complete rows), MI as fitted
        (bootstrap of the imputed datasets), nested MI with 1 imputation per resample and with the m
        that was run. Read from saved validation; never refits."""
        current = {k: v for k, v in (self.validation_results or {}).items() if isinstance(v, dict) and "nested" in v}
        if not current:
            raise ValueError("No nested validation yet: set nested_resamples > 0 and RUN_MICE and RUN_INFERENCE = True in the 🎛️ run-settings cell.")
        rows_in = lambda engine: len(engine.imputed_frames[0])
        methods = [(f"Complete case (n = {rows_in(complete_case)})", lambda key, r: complete_case.validation_results.get(key)),
                   (f"MI, m = {len(self.imputed_frames)} (n = {rows_in(self)})", lambda key, r: r)]
        first = next(iter(current.values()))
        if "nested_m1" in first:
            methods.append(("Nested MI, m = 1", lambda key, r: r["nested_m1"]))
        methods.append((f"Nested MI, m = {first['nested']['inner_imputations']}", lambda key, r: r["nested"]))
        rows = []
        for key, result in current.items():
            row = {"Model": key.split("/", 1)[1]}
            for label, pick in methods:
                found = pick(key, result)
                for metric, short in (("AUC", "AUC"), ("Brier score", "Brier"), ("Calibration slope", "Slope")):
                    value = None if found is None else next(m for m in found["metrics"] if m["metric"] == metric)
                    row[f"{label}: {short}"] = "" if value is None else f"{value['optimism_corrected']:.3f}"
            rows.append(row)
        return pd.DataFrame(rows)

    @property
    def nested_m_comparison(self):
        """Nested validation with 1 imputation per resample beside all of them (m): optimism-corrected
        AUC, Brier score, calibration slope and net benefit at the cohort's rate, the nested Monte
        Carlo SE of the AUC, then the largest difference. Both come from the same nested set: m = 1
        uses only the first imputation of every resample."""
        current = {k: v for k, v in (self.validation_results or {}).items() if isinstance(v, dict) and "nested" in v}
        if not current:
            raise ValueError("No nested validation yet: set nested_resamples > 0 and RUN_MICE and RUN_INFERENCE = True in the 🎛️ run-settings cell.")
        if not all("nested_m1" in v for v in current.values()):
            raise ValueError("The nested set has 1 imputation per resample, so there is nothing to compare: "
                             "set nested_m above 1 and RUN_MICE and RUN_INFERENCE = True in the 🎛️ run-settings cell.")
        value = lambda nested, metric: next(x for x in nested["metrics"] if x["metric"] == metric)
        rows, spread = [], {}
        for key, result in current.items():
            pair = {1: result["nested_m1"], result["nested"]["inner_imputations"]: result["nested"]}
            curve = result["decision_curve"]
            at = int(np.argmin(np.abs(np.asarray(curve["thresholds"]) - curve["prevalence"])))
            benefit = f"Net benefit at {curve['thresholds'][at]:.0%}"
            row, numbers = {"Model": key.split("/", 1)[1]}, {}
            for metric, label in (("AUC", "AUC"), ("Brier score", "Brier"), ("Calibration slope", "Slope")):
                numbers[label] = [value(nested, metric)["optimism_corrected"] for nested in pair.values()]
            numbers[benefit] = [nested["decision_curve"]["model_corrected"][at] for nested in pair.values()]
            for label, found in numbers.items():
                row.update({f"{label}, m = {m}": f"{x:.3f}" for m, x in zip(pair, found)})
                spread[label] = max(spread.get(label, 0.0), abs(found[1] - found[0]))
            row.update({f"AUC, MC SE, m = {m}": f"{value(nested, 'AUC')['mc_se']:.4f}" for m, nested in pair.items()})
            rows.append(row)
        last = {column: "" for column in rows[0]}
        last.update({"Model": "Largest difference", **{f"{label}, m = 1": f"{gap:.3f}" for label, gap in spread.items()}})
        return pd.DataFrame([*rows, last])

    @property
    def model_comparison(self):
        """Corrected AUC, Brier score and slope with their 95% CI in one column (``0.67 (0.60–0.74)``)."""
        raw = self._overview_table("model_comparison")
        table = self._display_table(raw)
        for column, key in (("auc_corrected", "auc_ci_corrected"), ("brier_corrected", "brier_ci_corrected"),
                            ("calibration_slope_corrected", "slope_ci_corrected")):
            if column not in raw:
                continue
            for i, row in raw.iterrows():
                ci = self.validation_results[f"{row.target}/{row.model_id}"].get(key)
                if ci is not None:
                    table.loc[i, column] = self.plots.fmt_est_ci(row[column], *ci)
        return table

    @property
    def calibration(self):
        """Smooth (lowess) calibration per model: optimism-corrected ICI, E50 and E90 (Austin & Steyerberg 2019;
        corrected as rms::calibrate, which gives no CI)."""
        rows = []
        for key, result in (getattr(self, "validation_results", None) or {}).items():
            smooth = (result.get("calibration") or {}).get("smooth") if isinstance(result, dict) else None
            if smooth:
                rows.append({"Model": key.split("/", 1)[1],
                             **{name: self.plots.fmt_est(smooth[name]) for name in ("ICI", "E50", "E90")}})
        if not rows:
            raise ValueError("No smooth calibration saved yet: set RUN_INFERENCE = True in the 🎛️ run-settings cell.")
        return pd.DataFrame(rows)

    @property
    def shrunken(self):
        """Each model's ORs shrunk by its own optimism-corrected calibration slope (uniform shrinkage; Harrell,
        Steyerberg), with the intercept refitted so the average predicted risk stays the observed one. The
        formula to apply to new patients; shrunk ORs carry no CI or P (those stay with the fitted model)."""
        if self.results is None or not self.validation_results:
            raise ValueError("No inference results yet; call inference.load() (or inference.run()) first.")
        rows_out = []
        for key, result in self.validation_results.items():
            target, model_id = key.split("/", 1)
            slope = {m["metric"]: m for m in result.get("metrics", [])}.get("Calibration slope")
            if "/single:" in key or slope is None:
                continue
            rows = self.results[self.results.target.eq(target) & self.results.model_id.eq(model_id)]
            if rows.empty or "or_ge_" in "".join(rows.columns[rows.notna().any()]):
                continue
            s = float(slope["optimism_corrected"])
            cols = rows.predictor_col.tolist()
            sources = list(dict.fromkeys(c if c in self.schema else next(p for p in self.schema if c.startswith(p + "_"))
                                         for c in cols))
            ruler = {c: (mu, sd) for c, mu, sd in zip(cols, rows.z_mu, rows.z_sd) if np.isfinite(mu)}
            Zs, ys = [], []
            for frame in self.imputed_frames:
                Zs.append(self._build_design(frame, self.schema, sources, ruler=ruler)[0].reindex(columns=cols).to_numpy(float))
                ys.append(self._encode_target(frame[target], rows.target_positive_class.iloc[0])[0].to_numpy(float))
            intercept = ModelValidation.shrunk_intercept(Zs, ys, rows.coef.to_numpy(float), s)
            for _, row in self._per_step(rows.reset_index(drop=True)).iterrows():
                rows_out.append({"Model": model_id, "Predictor": self._predictor_label(row, plots=self.plots),
                                 "OR": self.plots.fmt_est(row["or"]), "OR shrunk": self.plots.fmt_est(row["or"] ** s),
                                 "Shrinkage": self.plots.fmt_est(s), "Intercept shrunk": self.plots.fmt_est(intercept)})
        if not rows_out:
            raise ValueError("No binary model with a corrected calibration slope saved yet: set RUN_INFERENCE = True.")
        return pd.DataFrame(rows_out)

    def _risk_groups(self, column, target=None, *, cut=None):
        """Each model's saved per-patient risk (F4's ``instability``, averaged over imputations), split by a cohort
        column (or by ``cut`` on a number: below / at or above): (target, groups as (level, n), {model: [risks per
        group]}, [patient mask per group]), best corrected AUC first."""
        target = target or self._outcome()
        values = self.imputed_frames[0][column]
        if cut is not None:
            values = pd.Series(np.where(values.isna(), None, np.where(values >= cut, f"≥ {cut}", f"< {cut}")),
                               index=values.index)
        levels = sorted(values.dropna().unique(), key=lambda v: (str(type(v)), v))
        out = {}
        for key, result in (getattr(self, "validation_results", None) or {}).items():
            if not key.startswith(f"{target}/") or "/single:" in key or not result.get("instability"):
                continue
            risk = np.asarray(result["instability"]["original"])
            if len(risk) != len(values):
                raise ValueError(f"{key}: risks saved for {len(risk)} patients, the cohort has {len(values)}; rerun inference.")
            out[key.split("/", 1)[1]] = (self.plots._metric(result, "AUC"), [risk[(values == level).to_numpy()] for level in levels])
        if not out:
            raise ValueError("No per-patient risks saved yet: set RUN_INFERENCE = True in the 🎛️ run-settings cell.")
        order = sorted(out, key=lambda m: -out[m][0])
        return (target, [(level, int((values == level).sum())) for level in levels], {m: out[m][1] for m in order},
                [(values == level).to_numpy() for level in levels])

    def risk_by(self, column, *, target=None):
        """Median (IQR) predicted risk of each model in each group of ``column`` (e.g. WHO grade), with n per group.
        Descriptive: apparent risks from the model fitted on all patients, no test."""
        _, groups, models, _ = self._risk_groups(column, target)
        fmt = self.plots.fmt_est
        return pd.DataFrame([{"Model": model, **{f"{column} {level} (n = {n})":
                    f"{fmt(np.median(r))} ({fmt(np.quantile(r, .25))}–{fmt(np.quantile(r, .75))})"
                    for (level, n), r in zip(groups, risks)}} for model, risks in models.items()])

    @property
    def temporal(self):
        """Temporal validation per model (``TEMPORAL_SPLIT`` in models.py): fitted on the earlier patients, tested
        once on the later ones."""
        rows, fmt = [], self.plots.fmt_est
        for key, r in (getattr(self, "validation_results", None) or {}).items():
            t = r.get("temporal") if isinstance(r, dict) else None
            if not t:
                continue
            row = {"Model": key.split("/", 1)[1],
                   "Fit": f"{t['split_column']} < {t['split_value']}: {t['n_fit']} patients, {t['events_fit']} events",
                   "Test": f"{t['split_column']} ≥ {t['split_value']}: {t['n_test']} patients, {t['events_test']} events"}
            if "skipped" in t:
                row["AUC (95% CI)"] = f"not done: {t['skipped']}"
            else:
                row.update({"AUC (95% CI)": self.plots.fmt_est_ci(t["auc"], *t["auc_ci"]),
                            "Calibration slope": fmt(t["slope"]), "Calibration-in-the-large": fmt(t["citl"]),
                            "Observed / expected events": f"{t['observed']} / {t['expected']:.1f}"})
            rows.append(row)
        if not rows:
            raise ValueError("No temporal validation saved: set TEMPORAL_SPLIT in models.py, then RUN_INFERENCE = True.")
        return pd.DataFrame(rows).reindex(columns=["Model", "Fit", "Test", "AUC (95% CI)", "Calibration slope",
                                                   "Calibration-in-the-large", "Observed / expected events"])

    def performance_by(self, column, *, cut=None, target=None):
        """Each model's apparent AUC (DeLong 95% CI) and observed / expected events in each group of ``column`` (or
        below / at or above ``cut``), from the saved per-patient risks: TRIPOD+AI 23a subgroups. Descriptive."""
        target, groups, models, masks = self._risk_groups(column, target, cut=cut)
        y = self._encode_target(self.imputed_frames[0][target], None)[0].to_numpy(dtype=int)
        rows = []
        for model, risks in models.items():
            for (level, n), r, mask in zip(groups, risks, masks):
                yg = y[mask]
                auc = "—"
                if 0 < yg.sum() < len(yg):
                    roc = DeLong.fast_delong(yg, r)
                    auc = self.plots.fmt_est_ci(roc.auc, *DeLong.logit_ci(roc.auc, roc.var))
                rows.append({"Model": model, "Group": f"{column} {level}", "Patients": n, "Events": int(yg.sum()),
                             "AUC (95% CI)": auc, "Observed / expected": f"{int(yg.sum())} / {r.sum():.1f}"})
        return pd.DataFrame(rows)

    @property
    def instability(self):
        """Prediction instability per model: mean and 90th-percentile MAPE of each patient's risk across the
        bootstrap models (Riley & Collins 2023); the plot is ``plots.plot_instability``."""
        rows = [{"Model": key.split("/", 1)[1], "MAPE": self.plots.fmt_est(r["instability"]["mape_mean"]),
                 "MAPE 90th percentile": self.plots.fmt_est(r["instability"]["mape_p90"])}
                for key, r in (getattr(self, "validation_results", None) or {}).items()
                if isinstance(r, dict) and r.get("instability") and "/single:" not in key]
        if not rows:
            raise ValueError("No instability saved yet: set RUN_INFERENCE = True in the 🎛️ run-settings cell.")
        return pd.DataFrame(rows)

    @property
    def model_gain(self):
        """Each gain with its 95% CI as one column (``0.06 (0.01–0.11)``); the graph reads the unjoined numbers."""
        raw = self._overview_table("model_gain")
        table = self._display_table(raw)
        for estimate, lo, hi in (("delta_own_corrected", "delta_own_ci_lo_corrected", "delta_own_ci_hi_corrected"),
                                 ("delta_own_apparent", "delta_own_ci_lo", "delta_own_ci_hi"),
                                 ("delta_ref_corrected", "delta_ref_ci_lo_corrected", "delta_ref_ci_hi_corrected")):
            if {estimate, lo, hi} <= set(raw):
                table[estimate] = [self.plots.fmt_est_ci(e, a, b) for e, a, b in zip(raw[estimate], raw[lo], raw[hi])]
                table = table.drop(columns=[lo, hi])
        return table

    def _display_table(self, results):
        out = results.copy()
        for col in out:
            is_p = self.plots._classify_column(str(col)) == "pvalue"
            out[col] = out[col].map(lambda value, c=col, p=is_p: self.plots._format_display_value(
                value, p_value=p, column=None if p else c))
        return out

    def _model_rows(self, model_id, target=None):
        """The saved rows of one model; plots.plot_model draws them, model_table formats them."""
        if self.results is None:
            raise ValueError("No inference results yet; call inference.load() (or inference.run()) first.")
        if target is None:
            target = self._outcome()
        selected = self.results.target.eq(target) & self.results.model_id.eq(model_id)
        if not selected.any():
            raise ValueError(f"No saved results for target {target!r}, model {model_id!r}.")
        return target, self.results.loc[selected].reset_index(drop=True)

    def _validation_for(self, model_id, target=None):
        """Saved validation of one model and of every other model of its target (singles excluded).

        Read from what ``load()``/``run()`` verified; never refits or resamples.
        """
        if not self.validation_results:
            raise ValueError("No validation results yet; call inference.load() (or inference.run()) first.")
        if target is None:
            target = self._outcome()
        key = f"{target}/{model_id}"
        if key not in self.validation_results:
            raise ValueError(f"No saved validation for target {target!r}, model {model_id!r}.")
        others = {k.split("/", 1)[1]: v for k, v in self.validation_results.items()
                  if k.startswith(f"{target}/") and k != key and "/single:" not in k}
        return target, self.validation_results[key], others

    def model_table(self, model_id, *, target=None):
        """One model's formatted results table, without recalculating anything; OR and its CI as one column."""
        rows = self._per_step(self._model_rows(model_id, target)[1])
        table = self._display_table(rows)
        if {"or", "or_ci_lo", "or_ci_hi"} <= set(rows):
            table["or"] = [self.plots.fmt_est_ci(e, lo, hi) for e, lo, hi in zip(rows["or"], rows["or_ci_lo"], rows["or_ci_hi"])]
            table = table.drop(columns=["or_ci_lo", "or_ci_hi"]).rename(columns={"or": "or (95% CI)"})
        return table

    @staticmethod
    def _cache_digest(value):
        def encode(item):
            if is_dataclass(item):
                return asdict(item)
            if isinstance(item, (set, frozenset)):
                return sorted(item, key=str)
            return str(item)
        return hashlib.sha256(json.dumps(value, sort_keys=True, default=encode).encode()).hexdigest()

    def _cache_components(self):
        from library_of_stones import models
        from importlib.metadata import version
        if not self.imputed_frames:
            raise ValueError("Load the imputed datasets before running or loading inference.")
        data = []
        for frame in self.imputed_frames:
            digest = hashlib.sha256(pd.util.hash_pandas_object(frame, index=True).values.tobytes()).hexdigest()
            data.append((list(frame.columns), [str(d) for d in frame.dtypes],
                         [repr(frame[c].dtype) for c in frame], list(frame.index.names), digest))
        inputs = {"resamples": self.resamples, "predictor_settings": models.EDA_PREDICTORS,
                  "scales": ModelScale._notebook_scales(),
                  "study_settings": {k: v for k, v in vars(study_settings).items() if k.isupper()},
                  "firth_failure_share": self.FIRTH_FAILURE_SHARE,
                  "model_vif_max": self.MODEL_VIF_MAX,
                  "nested_bootstrap": None if getattr(self, "nested", None) is None
                  else [self.nested.get("settings"), self.nested.get("signature")],
                  "derivation_sources": None if getattr(self, "derivation_log", None) is None
                  else [[r["name"], list(r["sources"] or [])] for _, r in self.derivation_log.iterrows()],
                  "saved_columns": list(_INFERENTIAL_COLS),
                  "configured_models": [models.LITERATURE_MODEL_VARIANTS, models.EXPERIMENTAL_MODEL_VARIANTS,
                                        models.MODEL_SELECTION_CANDIDATES, self._outcome(),
                                        getattr(models, "MODEL_SELECTION_K", None),
                                        getattr(models, "RILEY_ANTICIPATED_C", None), getattr(self, "selection_k", None),
                                        getattr(models, "TEMPORAL_SPLIT", None),
                                        models.EDA_PREDICTORS]}
        # Fingerprint calculation code, excluding table/figure formatting and cache plumbing.
        source = Path(__file__)
        tree = ast.parse(source.read_text())
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == type(self).__name__)
        names = YlivertainenInferenceMultivariate._FINGERPRINTED
        code = [ast.dump(n, include_attributes=False) for n in cls.body
                if isinstance(n, ast.FunctionDef) and n.name in names]
        code += [ast.dump(n, include_attributes=False) for n in tree.body
                 if isinstance(n, (ast.FunctionDef, ast.ClassDef))
                 and n.name in ("resolve_inferential_variants", "firth_logit_fit", "FirthFit",
                                "_DrawWork", "_NestedWork", "_run_chunk")]
        components = {"data": self._cache_digest(data), "schema": self._cache_digest(self.schema),
                      "request": self._cache_digest(inputs), "calculation": self._cache_digest(code)}
        for helper in (ModelComparison, ModelValidation, VariableSelection, ModelScale, DeLong):
            node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == helper.__name__)
            components[helper.__name__] = self._cache_digest(ast.dump(node, include_attributes=False))
        manifest = Path(self.output_root) / "missingness" / "mice" / "manifest.json"
        components["measured"] = self._cache_digest(None if self.measured is None else hashlib.sha256(
            pd.util.hash_pandas_object(self.measured, index=True).values.tobytes()).hexdigest())
        components["mice_manifest"] = self._cache_digest(manifest.read_text() if manifest.exists() else None)
        components["packages"] = self._cache_digest({name: version(name) for name in
            ("numpy", "pandas", "scipy", "statsmodels", "scikit-learn")})
        return components

    @contextmanager
    def _saved_results_lock(self):
        root = Path(self.output_root)
        root.mkdir(parents=True, exist_ok=True)
        with (root / ".inferential.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RuntimeError("Another inference run/load is using the saved results.") from None
            try:
                yield root
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)

    def _read_checkpoint(self, folder, components):
        path = folder / "checkpoint.json"
        if not path.exists():
            raise FileNotFoundError("No reusable inference checkpoint. Set RUN_INFERENCE = True in the 🎛️ run-settings cell once to create it.")
        try:
            meta = json.loads(path.read_text())
            if meta.get("version") != 1:
                raise ValueError("Unsupported inference checkpoint; run inference.run() again.")
            saved = meta["components"]
            changed = sorted(k for k in components.keys() | saved.keys() if components.get(k) != saved.get(k))
            if changed:
                raise ValueError("Saved inference is outdated: " + ", ".join(changed) + ". Set RUN_INFERENCE = True in the 🎛️ run-settings cell.")
            files = meta["files"]
            if "results.parquet" not in files:
                raise ValueError("Incomplete inference checkpoint; run inference.run() again.")
            for name, digest in files.items():
                file = folder / name
                if not file.resolve().is_relative_to(folder.resolve()) or not file.is_file():
                    raise ValueError(f"Missing/invalid saved inference file: {name}. Run inference.run().")
                if hashlib.sha256(file.read_bytes()).hexdigest() != digest:
                    raise ValueError(f"Damaged saved inference file: {name}. Run inference.run().")
            results = pd.read_parquet(folder / "results.parquet")
            if results.empty:
                raise ValueError("Empty inference checkpoint; run inference.run() again.")
            tables = {name: pd.read_parquet(folder / f"tables/{name}.parquet")
                      for name in _CHECK_TABLES if f"tables/{name}.parquet" in files}
            support_path = "tables/model_fit_comparison.parquet"
            support = pd.read_parquet(folder / support_path) if support_path in files else None
            validation = {}
            path = 'tables/validation_by_model.json'
            if path in files:
                validation.update(json.loads((folder / path).read_text()))
            overview = None
            if "tables/model_overview.parquet" in files:
                overview = pd.read_parquet(folder / "tables/model_overview.parquet")
            return results, tables, support, validation, overview
        except (KeyError, json.JSONDecodeError) as exc:
            raise ValueError("Invalid inference checkpoint; run inference.run() again.") from exc

    def _print_model_ids(self):
        print("Available model IDs:")
        ids = self.results.get("model_id", pd.Series(dtype=str)).dropna().drop_duplicates()
        for model_id in ids:
            print(str(model_id))

    def _prune_history(self, history: Path) -> None:
        """Keep the newest ``HISTORY_KEEP`` previous runs, dated by their checkpoint file."""
        def saved_at(run: Path) -> float:
            checkpoint = run / "checkpoint.json"
            return (checkpoint if checkpoint.exists() else run).stat().st_mtime
        runs = sorted((p for p in history.iterdir() if p.is_dir()), key=saved_at, reverse=True)
        for old in runs[self.HISTORY_KEEP:]:
            shutil.rmtree(old)

    def run(self):
        """Calculate into staging, then publish a complete, verified result set."""
        with self._saved_results_lock() as root:
            components = self._cache_components()
            previous_results = self.results
            previous_support = self._model_fit_results
            previous_validation = self.validation_results
            previous_overview = self._overview_results
            previous_tables = self._tables
            original_root = self.output_root
            try:
                with tempfile.TemporaryDirectory(prefix=".inference-stage-", dir=root) as temporary:
                    stage = Path(temporary)
                    self.output_root = stage
                    results = self._calculate()
                    self.output_root = original_root
                    if not isinstance(results, pd.DataFrame) or results.empty:
                        raise ValueError("No model results were produced; saved inference was not replaced.")
                    folder = stage / "inferential"
                    folder.mkdir(exist_ok=True)
                    results.to_parquet(folder / "results.parquet", index=True)
                    if self._cache_components() != components:
                        raise ValueError("Inference inputs changed during calculation; saved results were not replaced.")
                    files = {str(f.relative_to(folder)): hashlib.sha256(f.read_bytes()).hexdigest()
                             for f in folder.rglob("*") if f.is_file()}
                    (folder / "checkpoint.json").write_text(json.dumps(
                        {"version": 1, "components": components, "files": files}, indent=2))
                    restored, tables, support, validation, overview = self._read_checkpoint(folder, components)
                    pd.testing.assert_frame_equal(results, restored)
                    final = root / "inferential"
                    backup = None
                    if final.exists():
                        history = root / "inferential_history"
                        history.mkdir(exist_ok=True)
                        backup = history / uuid.uuid4().hex
                        final.rename(backup)
                    try:
                        folder.rename(final)
                    except Exception:
                        if backup is not None:
                            backup.rename(final)
                        raise
                    changes = report(backup, final)  # before pruning: the previous run is backup itself
                    if backup is not None:
                        self._prune_history(backup.parent)
                    self.results, self._tables = restored, tables
                    self._model_fit_results = support
                    self.validation_results = validation
                    self._overview_results = overview
            except Exception:
                self.results, self._tables = previous_results, previous_tables
                self._model_fit_results = previous_support
                self.validation_results = previous_validation
                self._overview_results = previous_overview
                raise
            finally:
                self.output_root = original_root
        print(f"✅ Saved inference results. The last {self.HISTORY_KEEP} previous runs are kept in inferential_history.")
        print(changes)
        self._print_model_ids()
        return self.results

    def load(self):
        """Restore verified numeric results without selection, fitting or resampling."""
        with self._saved_results_lock() as root:
            results, tables, support, validation, overview = self._read_checkpoint(root / "inferential", self._cache_components())
            self.results, self._tables = results, tables
            self._model_fit_results = support
            self.validation_results = validation
            self._overview_results = overview
        print("✅ Loaded saved inference results — no model fitting or resampling.")
        self._print_model_ids()
        return self.results


class ModelComparison:
    """Combined-versus-single model comparison for the multivariable phase.

    Every model is compared against each single predictor it is built from, on the
    optimism-corrected scale, as some published papers report a combined model against
    its own single predictors.

    Differences are paired. Two models validated in the same run see the same
    bootstrap index sets (``ModelValidation.BOOTSTRAP_SEED``), so their AUCs can be
    differenced within each resample. Comparing two independent CIs by eye instead
    overstates how different two models are, because a patient who is easy to
    classify is easy for both.
    """

    @staticmethod
    def _require_same_patients(left_index, left_y, right_index, right_y, *, comparison):
        """Check original cohort row identity and outcomes; never align or drop rows."""

        if left_index is None or right_index is None:
            raise ValueError(f"{comparison}: patient identity is missing; cannot verify a paired comparison.")
        left = left_index if isinstance(left_index, pd.Index) else pd.Index(left_index)
        right = right_index if isinstance(right_index, pd.Index) else pd.Index(right_index)
        for index in (left, right):
            if not index.is_unique or index.to_frame(index=False).isna().to_numpy().any():
                raise ValueError(f"{comparison}: patient row identifiers must be unique and nonmissing.")
        a, b = np.asarray(left_y), np.asarray(right_y)
        if (a.ndim != 1 or b.ndim != 1 or len(left) != len(a) or len(right) != len(b)
                or not left.equals(right) or not np.array_equal(a, b)):
            raise ValueError(
                f"{comparison}: paired comparisons require the same patients in the same order "
                "and matching outcomes. No patients were dropped or reordered."
            )

    @staticmethod
    def location_shifted_ci(model, comparator, *, corrected_delta, apparent_delta):
        """95% CI for an optimism-corrected AUC difference (Noma et al 2021, location-shifted).

        ``model`` and ``comparator`` are validation results: in every draw each was refit (and
        re-selected, for a data-selected model) and scored on the draw's own patients
        (``resample_train_aucs``). The 2.5th/97.5th percentiles of the paired differences are
        shifted by corrected minus apparent difference, so the interval carries the sampling
        and model-fitting variability and sits on the corrected scale. Paired on the draw id,
        never on list position: a draw either arm skipped is left out.

        Returns ``(ci_lo, ci_hi, n_paired)``.
        """
        b_by_id = dict(zip(comparator["resample_ids"], comparator["resample_train_aucs"]))
        diff = np.asarray([a - b_by_id[i] for i, a in zip(model["resample_ids"], model["resample_train_aucs"])
                           if i in b_by_id], dtype=float)
        if diff.size == 0:
            raise RuntimeError("No draw was completed by both models, so their difference has no interval.")
        lo, hi = np.percentile(diff, [2.5, 97.5])
        shift = float(corrected_delta) - float(apparent_delta)
        return float(lo + shift), float(hi + shift), int(diff.size)

    # The model id whose bootstrap re-runs the k=1 selection, and so carries the
    # cost of having searched for the best single predictor. Declared here rather
    # than passed in: the overview's shared comparator and this id are the same
    # decision, and splitting them across a parameter is how they drift apart.
    SELECTED_REFERENCE_MODEL_ID = YlivertainenInferenceMultivariate.TOP_1_ID

    @staticmethod
    def selected_reference_ci(
        mat: dict[str, Any],
        ref_model: dict[str, Any],
    ) -> tuple[float, float, int]:
        """Location-shifted CI for a model's gain over the SELECTED single predictor.

        The comparator re-runs its selection in every draw, so the paired refitted AUCs
        carry the "which variable won this draw" error as well as sampling and fitting.
        """
        ModelComparison._require_same_patients(mat.get("patient_index"), mat.get("y"),
                               ref_model.get("patient_index"), ref_model.get("y"),
                               comparison="Model vs selected reference")
        return ModelComparison.location_shifted_ci(
            mat, ref_model, corrected_delta=float(mat["auc_corrected"]) - float(ref_model["auc_corrected"]),
            apparent_delta=float(mat["auc_apparent"]) - float(ref_model["auc_apparent"]))

    @staticmethod
    def holm(p: pd.Series) -> pd.Series:
        """Holm-adjusted P over one family: the chance of even one false positive stays under alpha.

        Step-down: sort ascending, multiply the i-th smallest by (m − i + 1), keep the running maximum,
        cap at 1. A missing P stays missing and is not counted in m.
        """
        p = pd.Series(p, dtype=float)
        valid = p.notna()
        values = p[valid].to_numpy()
        out = p.copy()
        if len(values):
            order = np.argsort(values, kind="stable")
            scaled = values[order] * (len(values) - np.arange(len(values)))
            adjusted = np.empty_like(values)
            adjusted[order] = np.minimum(np.maximum.accumulate(scaled), 1.0)
            out[valid] = adjusted
        return out

    @staticmethod
    def d2_pool(chi2_stats: Sequence[float], k: int) -> dict[str, Any]:
        """Pool ``m`` chi-square statistics across imputations — Rubin's D2.

        Li KH, Meng XL, Raghunathan TE, Rubin DB. Significance levels from repeated
        p-values with multiply-imputed data. Statistica Sinica 1991;1:65-92.

        A likelihood-ratio test run separately on each of the 20 MICE draws gives 20
        chi-square statistics that cannot simply be averaged: doing so ignores the
        between-draw variance and reports a test that is too confident. D2 combines
        them with a variance correction. It is the cheap, standard alternative to
        Meng-Rubin D3, which needs the per-draw likelihoods rather than the
        statistics alone.

        ``k`` is the number of parameters being tested — for a combined model
        against one of its own predictors, the count of the extra terms.
        """
        from scipy.stats import f as f_dist

        d = np.asarray(chi2_stats, dtype=float)
        d = d[np.isfinite(d)]
        if d.size == 0:
            raise ValueError("d2_pool needs at least one chi-square statistic.")
        if k < 1:
            raise ValueError("d2_pool needs k >= 1 parameters under test.")
        m = d.size
        d_bar = float(np.mean(d))
        # Relative increase in variance due to nonresponse, on the sqrt scale the
        # D2 derivation works on.
        r = (1.0 + 1.0 / m) * float(np.var(np.sqrt(d), ddof=1)) if m > 1 else 0.0
        stat = (d_bar / k - (m + 1.0) / (m - 1.0) * r) / (1.0 + r) if m > 1 else d_bar / k
        stat = max(stat, 0.0)
        df_den = k ** (-3.0 / m) * (m - 1) * (1.0 + 1.0 / r) ** 2 if (m > 1 and r > 0) else 1e6
        p = float(f_dist.sf(stat, k, df_den))
        return {
            "statistic": float(stat),
            "df_num": int(k),
            "df_den": float(df_den),
            "p": p,
            "m": int(m),
            "method": "D2 (Li, Meng, Raghunathan & Rubin 1991)",
        }

    @staticmethod
    def fit_single_predictors(
        frames,
        schema,
        predictors: Sequence[str],
        target: str,
        *,
        n_bootstrap: int | None = None,
        vif_threshold: float = YlivertainenInferenceMultivariate.MODEL_VIF_MAX,
        levels: Sequence | None = None,
    ) -> dict[str, dict[str, Any]]:
        """Fit and bootstrap-validate each predictor on its own (ordinal model and C-index when ``levels`` is given).

        These exist only to supply the yardstick a combined model is measured
        against, so they emit AUC and nothing else — no forest plot, no VIF table,
        no standalone model output of their own.
        """
        if n_bootstrap is None:
            raise ValueError("Set the number of bootstrap resamples (the 🎛️ run-settings cell).")
        out = {}
        for pred in predictors:
            prepared, cols = ModelValidation.prepare_imputed_validation(frames, schema, [pred], target, vif_threshold=vif_threshold)
            if levels is not None:
                val = ModelValidation.validate_ordinal_frames(prepared, target, cols, levels=levels, n_bootstrap=n_bootstrap)
            else:
                # The models' rule: Firth when the ML fit fails or more than FIRTH_FAILURE_SHARE of ML draws fail.
                try:
                    val = ModelValidation.validate_imputed_frames(prepared, target, cols, n_bootstrap=n_bootstrap, calibration=False)
                    share = ModelValidation.fit_failure_share(val)
                except (ValueError, RuntimeError, np.linalg.LinAlgError):
                    share = 1.0
                if share > YlivertainenInferenceMultivariate.FIRTH_FAILURE_SHARE:
                    val = ModelValidation.validate_imputed_frames(prepared, target, cols, n_bootstrap=n_bootstrap,
                                                                  calibration=False, estimator="firth")
            y = prepared[0][target].astype(int).to_numpy()
            metric = val['metrics'][0]
            out[pred] = dict(auc_apparent=metric['apparent'], auc_corrected=metric['optimism_corrected'],
                n=len(y), events=int(y.sum() if levels is None else np.bincount(y).min()), y=y.tolist(), patient_index=prepared[0].index.copy(),
                validation=val)
        return out

    class _InvalidModelComparison(ValueError):
        """A model-fit p-value cannot be calculated for this pair."""

    @staticmethod
    def _nested_chi2_per_imputation(
        frames, schema, target: str, full_cols: Sequence[str], single: str, *, vif_threshold: float = YlivertainenInferenceMultivariate.MODEL_VIF_MAX,
        ordinal: bool = False,
    ) -> tuple[list[float], int]:
        """Test the same genuinely nested models in every imputed dataset (proportional-odds fits if ``ordinal``)."""
        from statsmodels.tools.sm_exceptions import PerfectSeparationError

        stats, expected_terms, expected_k = [], None, None
        for frame in frames:
            try:
                df_full, cols_full = ModelValidation.build_complete_case_frame(frame, schema, list(full_cols), target, vif_threshold=vif_threshold)
                df_red, cols_red = ModelValidation.build_complete_case_frame(frame, schema, [single], target, vif_threshold=vif_threshold)
            except (ValueError, RuntimeError) as exc:
                raise ModelComparison._InvalidModelComparison(f"Model design unavailable: {exc}") from exc
            # A patient mismatch remains a fatal error, not a missing p-value.
            ModelComparison._require_same_patients(df_full.index, df_full[target], df_red.index, df_red[target],
                                   comparison=f"Full model vs {single} in an imputed dataset")
            if not set(cols_red).issubset(cols_full):
                raise ModelComparison._InvalidModelComparison("Single-predictor terms are not contained in the fitted larger model.")
            if not np.allclose(df_full[cols_red], df_red[cols_red], rtol=1e-10, atol=1e-12):
                raise ModelComparison._InvalidModelComparison("Shared predictor terms use different encodings.")
            terms = (tuple(cols_full), tuple(cols_red))
            if expected_terms is not None and terms != expected_terms:
                raise ModelComparison._InvalidModelComparison("Fitted model terms change across imputations.")
            X_full = sm.add_constant(df_full[cols_full].astype(float), has_constant="add")
            X_red = sm.add_constant(df_red[cols_red].astype(float), has_constant="add")
            rank_full, rank_red = np.linalg.matrix_rank(X_full), np.linalg.matrix_rank(X_red)
            k = int(rank_full - rank_red)
            if k <= 0:
                raise ModelComparison._InvalidModelComparison("There are no additional independent model terms to test.")
            if rank_full != X_full.shape[1] or rank_red != X_red.shape[1]:
                raise ModelComparison._InvalidModelComparison("Model terms are not independently estimable.")
            if expected_k is not None and k != expected_k:
                raise ModelComparison._InvalidModelComparison("The number of additional model terms changes across imputations.")
            y = df_full[target].astype(int).to_numpy()
            try:
                if ordinal:   # the cut-points replace the intercept
                    from statsmodels.miscmodels.ordinal_model import OrderedModel
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        full = OrderedModel(y, X_full.iloc[:, 1:], distr="logit").fit(method="bfgs", disp=False, maxiter=1000)
                        reduced = OrderedModel(y, X_red.iloc[:, 1:], distr="logit").fit(method="bfgs", disp=False, maxiter=1000)
                else:
                    full = sm.Logit(y, X_full).fit(disp=False)
                    reduced = sm.Logit(y, X_red).fit(disp=False)
            except (ValueError, np.linalg.LinAlgError, PerfectSeparationError) as exc:
                raise ModelComparison._InvalidModelComparison("A model fit failed; no partial-imputation p-value was pooled.") from exc
            if not full.mle_retvals.get("converged", False) or not reduced.mle_retvals.get("converged", False):
                raise ModelComparison._InvalidModelComparison("A model did not converge in every imputation.")
            difference = 2.0 * (full.llf - reduced.llf)
            tolerance = 1e-8 * max(1.0, abs(full.llf), abs(reduced.llf))
            if not np.isfinite(difference) or difference < -tolerance:
                raise ModelComparison._InvalidModelComparison("Model likelihoods do not support a valid nested comparison.")
            stats.append(float(max(0.0, difference)))  # Only round-off may be clipped.
            expected_terms, expected_k = terms, k
        if not stats:
            raise ModelComparison._InvalidModelComparison("No imputed datasets were available for the model-fit comparison.")
        return stats, expected_k

    @staticmethod
    def run_comparison_stage(
        cohort_df,
        schema,
        variants: Sequence[Any],
        target: str,
        tabs_dir,
        *,
        n_bootstrap: int | None = None,
        candidates: Sequence[str] | None = None,
        k_top: int | None = None,
        frames: Sequence[Any] | None = None,
        assert_reference: bool = True,
        selected_model_ids: set[str] | None = None,
        vif_threshold: float = YlivertainenInferenceMultivariate.MODEL_VIF_MAX,
        validated: dict | None = None,
        levels: Sequence | None = None,
    ):
        """Fit the singles, difference every model against its own; save the overview, model-fit,
        selection and single-predictor tables and return them with the validation results.

        ``validated`` holds each model's final validation (ML or Firth), keyed ``target/model_id``;
        a model found there is not validated again, so every table shows the estimator it was saved with.

        ``levels`` (an ordered target coded 0, 1, 2 …): proportional-odds models, scored with the C-index
        instead of the AUC; the saved columns say ``c_index`` where they would say ``auc``.
        """
        ordinal = levels is not None
        main_metric = "C-index" if ordinal else "AUC"
        validate = (functools.partial(ModelValidation.validate_ordinal_frames, levels=levels) if ordinal
                    else ModelValidation.validate_imputed_frames)


        if k_top is None:
            k_top = VariableSelection.SELECTION_K
        if n_bootstrap is None:
            raise ValueError("Set the number of bootstrap resamples (the 🎛️ run-settings cell).")
        tabs_dir = Path(tabs_dir)
        tabs_dir.mkdir(parents=True, exist_ok=True)
        frames = list(frames) if frames is not None else [cohort_df]

        def _pred(v):
            return list(v["predictors"] if isinstance(v, dict) else v.predictors)

        def _mid(v):
            return str(v["model_id"] if isinstance(v, dict) else v.model_id)

        singles = sorted({p for v in variants for p in _pred(v)})
        # ``candidates`` is the selection pool and is NOT the literature union: the
        # six that win include adc_value and cystic_component, which appear in no
        # literature model. The pool is models.MODEL_SELECTION_CANDIDATES.
        fitted = ModelComparison.fit_single_predictors(
            frames, schema, singles, target, n_bootstrap=n_bootstrap, vif_threshold=vif_threshold, levels=levels)

        single_tbl = pd.DataFrame([
            {"predictor": p, "n": d["n"], "events": d["events"],
             "auc_apparent": float(d["auc_apparent"]),
             "auc_corrected": float(d["auc_corrected"])}
            for p, d in sorted(fitted.items())
        ])
        single_tbl.to_parquet(tabs_dir / "single_predictors.parquet", index=False)

        y_all = cohort_df[target].astype(int).to_numpy()
        cand = list(candidates) if candidates is not None else singles
        selection_frame = YlivertainenInferenceMultivariate._selection_frame(cohort_df, schema, cand)
        cand = [c for c in cand if c in selection_frame]
        selection_frames = [YlivertainenInferenceMultivariate._selection_frame(frame, schema, cand) for frame in frames]
        for frame in frames:
            ModelComparison._require_same_patients(cohort_df.index, y_all, frame.index, frame[target].to_numpy(),
                                   comparison='Selection across imputations')
        picked, _ = VariableSelection.select_variables_imputed(
            selection_frames, y_all, cand, k=k_top,
            rho_max=VariableSelection.SELECTION_RHO_MAX)
        if not picked:
            raise ValueError('No predictor survived selection; no reference model can be built.')
        reference_variants = [v for v in variants if _mid(v) == ModelComparison.SELECTED_REFERENCE_MODEL_ID]
        if len(reference_variants) > 1:
            raise ValueError('Duplicate selected reference model IDs.')
        if assert_reference and reference_variants and _pred(reference_variants[0]) != [picked[0]]:
            raise ValueError('The selected reference model must contain the current top-ranked predictor: '
                             + picked[0])
        # The selection table is written after the per-variant loop below: that
        # loop's bootstrap re-runs this selection and tallies how often each
        # variable won (`resample_selection_count`).

        validation_results = {f'{target}/single:{name}': item['validation']
                              for name, item in fitted.items() if 'validation' in item}
        rows = []
        overview_material: dict[str, dict] = {}
        # How often each candidate was re-picked across the data-selected model's
        # bootstrap resamples (see the loop below). Stays {} if no model in this
        # run is in `selected_model_ids` (or the one that is fails to fit), and
        # every count then defaults to 0 below — a stable column, not a schema
        # that only appears for runs that happen to have a selected model.
        resample_selection_counts: dict[str, int] = {}
        # Denominator for `resample_selection_count`, from the SAME selection
        # bootstrap loop that produced `resample_selection_counts` above — never
        # the comparison table's `n_resamples`, which counts a different thing
        # (patient resamples that kept both outcome classes, from the paired
        # delta-AUC loop below) with different drop rules. Stays ``None`` if no
        # model in this run is data-selected, matching `resample_selection_counts`
        # staying empty.
        resample_selection_total: int | None = None
        for v in variants:
            mid, preds = _mid(v), _pred(v)
            try:
                model_df, design_cols = ModelValidation.build_complete_case_frame(
                    cohort_df, schema, preds, target, vif_threshold=vif_threshold)
            except (ValueError, RuntimeError):
                continue
            # A data-selected model re-runs its own selection inside every
            # resample, so its optimism covers the picking and not just the
            # fitting. ``validate_imputed_frames`` re-runs ``select_variables_imputed``
            # in every resample, the same rule as the full-cohort selection.
            #
            # ``k`` comes from the model itself, not from a parameter. A model that
            # was built by picking N variables must re-pick N inside each resample,
            # and deriving it here means the number cannot drift out of step with
            # the model the way a separately-declared default could.
            selector = bool(selected_model_ids and mid in selected_model_ids)
            prepared, design_cols = ModelValidation.prepare_imputed_validation(frames, schema, preds, target,
                                                               candidates=cand if selector else None, vif_threshold=vif_threshold)
            if validated and f'{target}/{mid}' in validated:
                val = validated[f'{target}/{mid}']
            else:
                val = validate(prepared, target, design_cols, n_bootstrap=n_bootstrap,
                    candidates=cand if selector else None, selection_k=len(design_cols) if selector else None)
            model_df = prepared[0]
            outcome_counts = model_df[target].astype(int).value_counts()
            val.update(n=len(model_df), events=int(outcome_counts.min() if ordinal else model_df[target].sum()))
            validation_results[f'{target}/{mid}'] = val
            if selector and len(design_cols) == k_top:
                # The selection table audits ONE walk: the full-cohort
                # k=k_top selection above. Its resample-count column must therefore
                # come from the model that re-picks that same k, not from another
                # data-selected model picking a different number — a k=1 model's
                # counts describe a different question ("which single variable
                # wins?") and would silently overwrite the k=k_top tally.
                resample_selection_counts = val.get("selection_counts", {})
                resample_selection_total = val.get("selection_resamples")
            combined_auc = next(
                m for m in val["metrics"] if m["metric"] == main_metric)["optimism_corrected"]
            y_full = model_df[target].astype(int).to_numpy()
            auc_model_apparent = next(
                m for m in val["metrics"] if m["metric"] == main_metric)["apparent"]
            # Kept for the overview table built after this loop: it compares every
            # model against a SHARED reference single as well as against its own
            # best ingredient, and a model that does not contain the reference
            # (most of them) has no row in the per-model comparison above to
            # derive that from.
            overview_material[mid] = {
                "preds": list(preds),
                "n_predictors": len(design_cols),
                "auc_apparent": float(auc_model_apparent),
                "auc_corrected": float(combined_auc),
                "patient_index": model_df.index.copy(),
                "y": y_full.copy(),
                # Per-resample AUC of the model refit on that draw and scored on
                # the full sample, plus the draw each one came from. The shared
                # comparator below is a SELECTED variable, so its interval has to
                # be built from vectors where the choosing happened inside the
                # draw; these are those vectors.
                "resample_ids": list(val.get("resample_ids") or []),
                "resample_train_aucs": list(val.get("resample_train_aucs") or []),
            }
            if len(preds) == 1:
                # A one-predictor model IS its own only single, so the comparison
                # is the model against itself: delta exactly 0, a zero-width
                # interval and p=1. That row answers nothing and occupies space in
                # the headline table, so it is not written. Its single still has a
                # row in the single-predictor table, and still serves as a
                # yardstick for every combined model that contains it.
                continue
            for single in preds:
                if single not in fitted:
                    warnings.warn(
                        f"No single-predictor fit for {single!r}; the "
                        f"{mid} vs {single} comparison row is missing.",
                        stacklevel=2,
                    )
                    continue
                ModelComparison._require_same_patients(model_df.index, y_full,
                                       fitted[single].get("patient_index"), fitted[single]["y"],
                                       comparison=f"{mid} vs {single}")
                apparent_delta = auc_model_apparent - fitted[single]["auc_apparent"]
                lo_c, hi_c, n_paired = ModelComparison.location_shifted_ci(
                    val, fitted[single]["validation"], apparent_delta=apparent_delta,
                    corrected_delta=combined_auc - fitted[single]["auc_corrected"])
                d = dict(ci_lo=lo_c - (combined_auc - fitted[single]["auc_corrected"]) + apparent_delta,
                         ci_hi=hi_c - (combined_auc - fitted[single]["auc_corrected"]) + apparent_delta,
                         n_resamples=n_paired)
                try:
                    chi2s, k = ModelComparison._nested_chi2_per_imputation(frames, schema, target, preds, single,
                                                                           vif_threshold=vif_threshold, ordinal=ordinal)
                    p = ModelComparison.d2_pool(chi2s, k)["p"]
                    fit_status, n_imputations = "Available", len(chi2s)
                except ModelComparison._InvalidModelComparison as exc:
                    p, k, n_imputations = float("nan"), None, None
                    fit_status = "Not calculated: " + str(exc)
                # Two deltas on purpose, each meaning what it says. The corrected
                # one is the point estimate and is exactly the difference of the
                # two corrected AUC columns, so a reader can check the arithmetic.
                # The apparent one is what the confidence interval is centred on,
                # because the interval measures sampling error, not optimism.
                rows.append({
                    "model_id": mid, "single": single,
                    "auc_model_corrected": float(combined_auc),
                    "auc_single_corrected": float(fitted[single]["auc_corrected"]),
                    "delta_auc_corrected": float(combined_auc - fitted[single]["auc_corrected"]),
                    "delta_auc_apparent": float(auc_model_apparent - fitted[single]["auc_apparent"]),
                    "delta_ci_lo": float(d["ci_lo"]),
                    "delta_ci_hi": float(d["ci_hi"]),
                    "delta_ci_lo_corrected": float(lo_c),
                    "delta_ci_hi_corrected": float(hi_c),
                    "n_resamples": d["n_resamples"],
                    "d2_p": p,
                    "d2_additional_terms": k,
                    "d2_imputations": n_imputations,
                    "d2_status": fit_status,
                })
        vs_tbl = pd.DataFrame(rows)
        # Holm within each model: its own predictors are one family of tests.
        if not vs_tbl.empty:
            vs_tbl["d2_p_holm"] = vs_tbl.groupby("model_id")["d2_p"].transform(ModelComparison.holm)
        vs_tbl.to_parquet(tabs_dir / "model_vs_singles.parquet", index=False)

        # ---- Overview: one row per model, two comparators ------------------------
        #
        # The per-model table above answers "did combining THESE variables help?" —
        # each model against its own best ingredient, which is the comparison Zhang
        # 2020 and Peng 2021 published. It cannot answer "is this model worth more
        # than the single best variable in the cohort?", because most models do not
        # contain that variable and so have no row for it.
        #
        # Use the actual selected single model as comparator and label source.
        # Its validation repeats selection. Gain intervals reuse saved draws and are
        # approximate; they do not fully capture own-best comparator selection.
        ref_model = overview_material.get(ModelComparison.SELECTED_REFERENCE_MODEL_ID)
        if ref_model is not None and len(ref_model['preds']) != 1:
            raise ValueError('The selected reference model must contain exactly one predictor.')
        reference = ref_model['preds'][0] if ref_model is not None else None
        ov_rows = []
        for mid, mat in overview_material.items():
            row = {
                "model_id": mid,
                "n_predictors": mat["n_predictors"],
                "auc_apparent": float(mat["auc_apparent"]),
                "auc_corrected": float(mat["auc_corrected"]),
            }
            # --- against the model's own strongest ingredient ---
            own = [(s, fitted[s]) for s in mat["preds"] if s in fitted]
            if len(mat["preds"]) > 1 and own:
                best, bf = max(own, key=lambda kv: kv[1]["auc_corrected"])
                ModelComparison._require_same_patients(mat.get("patient_index"), mat["y"],
                                       bf.get("patient_index"), bf["y"],
                                       comparison=f"{mid} vs strongest individual predictor {best}")
                # Shifted from the unrounded AUCs, never from the rounded delta
                # columns beside it: rounding twice would leave the interval
                # disagreeing with its own point estimate in the third decimal.
                apparent_delta = mat["auc_apparent"] - bf["auc_apparent"]
                corrected_delta = mat["auc_corrected"] - bf["auc_corrected"]
                lo_c, hi_c, _ = ModelComparison.location_shifted_ci(
                    mat, bf["validation"], corrected_delta=corrected_delta, apparent_delta=apparent_delta)
                d = dict(ci_lo=lo_c - corrected_delta + apparent_delta, ci_hi=hi_c - corrected_delta + apparent_delta)
                row.update({
                    "best_own_single": best,
                    "best_own_auc_corrected": float(bf["auc_corrected"]),
                    "delta_own_corrected": float(mat["auc_corrected"] - bf["auc_corrected"]),
                    "delta_own_ci_lo_corrected": float(lo_c),
                    "delta_own_ci_hi_corrected": float(hi_c),
                    "delta_own_apparent": float(mat["auc_apparent"] - bf["auc_apparent"]),
                    "delta_own_ci_lo": float(d["ci_lo"]),
                    "delta_own_ci_hi": float(d["ci_hi"]),
                })
            # A one-predictor model has no combination to test, so the own-single
            # half is genuinely empty rather than zero — see the skip above.
            # --- against the shared reference single ---
            is_reference_model = mid == ModelComparison.SELECTED_REFERENCE_MODEL_ID
            if ref_model is not None and not is_reference_model:
                lo_c, hi_c, n_paired = ModelComparison.selected_reference_ci(mat, ref_model)
                row.update({
                    "reference": reference,
                    "reference_selection": "selected",
                    "reference_auc_corrected": float(ref_model["auc_corrected"]),
                    "delta_ref_corrected": float(mat["auc_corrected"] - ref_model["auc_corrected"]),
                    "delta_ref_ci_lo_corrected": float(lo_c),
                    "delta_ref_ci_hi_corrected": float(hi_c),
                    "delta_ref_apparent": float(mat["auc_apparent"] - ref_model["auc_apparent"]),
                    "delta_ref_n_paired": n_paired,
                })
            ov_rows.append(row)
        ov_tbl = pd.DataFrame(ov_rows).sort_values(
            "auc_corrected", ascending=False, ignore_index=True)
        ov_tbl["target"] = target
        ov_tbl.to_parquet(tabs_dir / "model_overview.parquet", index=False)

        # Optional supporting table: same own-predictor comparator as the gain overview.
        # This p-value tests additional terms, not the corrected AUC difference.
        support_rows = []
        for row in ov_rows:
            single = row.get("best_own_single")
            if single is None:
                continue
            matches = [r for r in rows if r["model_id"] == row["model_id"] and r["single"] == single]
            if len(matches) != 1:
                raise RuntimeError(f"Missing/ambiguous model-fit comparison for {row['model_id']}.")
            fit = matches[0]
            status = fit["d2_status"]
            if status == "Available":
                status = "Exploratory: comparator selected using these data."
            support_rows.append({"model_id": row["model_id"], "single_predictor": single,
                                 "additional_terms": fit["d2_additional_terms"],
                                 "imputations": fit["d2_imputations"], "p": fit["d2_p"],
                                 "status": status})
        support = pd.DataFrame(support_rows, columns=["model_id", "single_predictor",
                               "additional_terms", "imputations", "p", "status"])
        # Holm across the models: each row asks the same question of a different model.
        support.insert(support.columns.get_loc("p") + 1, "p_holm", ModelComparison.holm(support["p"]))
        support.to_parquet(tabs_dir / "model_fit_comparison.parquet", index=False)


        # Every candidate, with its AUC spread over the imputations. A candidate
        # no resample picked counts 0 (evaluated and lost every time), not blank.
        # ``None`` total (no data-selected model this run) stays blank rather
        # than a fabricated 0.
        sel_tbl = VariableSelection.candidate_auc_summary(selection_frames, y_all, cand)
        sel_tbl["kept"] = sel_tbl["variable"].isin(picked)
        sel_tbl = sel_tbl.merge(VariableSelection.selection_reasons(
            selection_frames, y_all, cand, picked, k=k_top,
            rho_max=VariableSelection.SELECTION_RHO_MAX), on="variable", how="left")
        sel_tbl["imputations"] = len(selection_frames)
        sel_tbl["resample_selection_count"] = (
            sel_tbl["variable"].map(resample_selection_counts).fillna(0).astype(int))
        sel_tbl["resample_selection_total"] = resample_selection_total
        sel_tbl = sel_tbl.sort_values(["kept", "discrimination_mean", "variable"],
                                      ascending=[False, False, True], na_position="last",
                                      ignore_index=True)
        sel_tbl.to_parquet(tabs_dir / "selection.parquet", index=False)

        if ordinal:   # same tables, honestly named: the discrimination measure is the C-index
            single_tbl, vs_tbl, ov_tbl, sel_tbl = (
                t.rename(columns=lambda c: c.replace("auc", "c_index")) for t in (single_tbl, vs_tbl, ov_tbl, sel_tbl))
            for t, name in ((single_tbl, "single_predictors"), (vs_tbl, "model_vs_singles"),
                            (ov_tbl, "model_overview"), (sel_tbl, "selection")):
                t.to_parquet(tabs_dir / f"{name}.parquet", index=False)

        # Full-precision summaries and draw diagnostics, without patient-level predictions.
        saved_validation = {key: {k: v for k, v in value.items() if not k.startswith('_')}
                            for key, value in validation_results.items()}
        return {"validation": saved_validation,
                "model_fit_comparison": support,
                "single_predictor_reference": single_tbl,
                "model_overview": ov_tbl,
                "model_vs_single_auc": vs_tbl,
                "top_variable_selection": sel_tbl}


class _DrawWork:
    """One model's bootstrap draws for ``ModelValidation.validate_imputed_frames``.

    Holds what every draw needs, so a draw can run in a worker process; the design cache
    is rebuilt there rather than copied.
    """

    def __init__(self, frames, y, used, design_cols, candidates, selection_k, calibration, estimator):
        self.frames, self.y, self.used, self.design_cols = frames, y, used, design_cols
        self.candidates, self.selection_k, self.calibration, self.estimator = candidates, selection_k, calibration, estimator
        self.numeric = [frame[used].to_numpy(dtype=float) for frame in frames]
        self.positions = {name: i for i, name in enumerate(used)}
        self.designs = OrderedDict()
        self.context = {"stage": None}

    def __getstate__(self):
        state = dict(self.__dict__)
        state.update(designs=OrderedDict(), context={"stage": None})
        return state

    def design_matrices(self, cols):
        names = tuple(cols)
        if names not in self.designs:
            take = [self.positions[c] for c in cols]
            built = [np.column_stack([np.ones(len(self.y)), array[:, take]]) for array in self.numeric]
            self.designs[names] = [(X, X.tobytes()) for X in built]
            if len(self.designs) > 64:
                self.designs.popitem(last=False)
        self.designs.move_to_end(names)
        return self.designs[names]

    def fit_predict(self, outcome, X, score):
        self.context["stage"] = "model_fit"
        fit = (firth_logit_fit(outcome, X) if self.estimator == "firth"
               else ModelValidation._quiet_logit_fit(outcome, X))
        if not fit.mle_retvals.get('converged', True):
            raise RuntimeError(f"Model did not converge after {fit.mle_retvals.get('iterations')} iterations.")
        return np.asarray(fit.predict(X)), np.asarray(fit.predict(score))

    def metrics(self, outcome, p, sample="apparent"):
        context = self.context
        context["stage"] = f"{sample}_metrics"
        slope = intercept = joint = np.nan
        if self.calibration:
            logits = ModelValidation._logit_clipped(p)
            context["stage"] = f"{sample}_calibration_slope"
            slope_fit = ModelValidation._quiet_logit_fit(outcome, np.column_stack([np.ones(len(outcome)), logits]))
            if not slope_fit.mle_retvals.get("converged", True):
                raise RuntimeError("Calibration slope did not converge.")
            context["stage"] = f"{sample}_calibration_intercept"
            intercept_fit = ModelValidation._quiet_logit_fit(outcome, np.ones((len(outcome), 1)), offset=logits)
            if not all(f.mle_retvals.get('converged', True) for f in (slope_fit, intercept_fit)):
                raise RuntimeError('Calibration fit did not converge.')
            # ``joint`` is the slope fit's own intercept: the line drawn with the slope needs it.
            slope, intercept, joint = (float(slope_fit.params[1]), float(intercept_fit.params[0]),
                                       float(slope_fit.params[0]))
        return np.array([DeLong.roc_auc(outcome, p), ModelValidation._brier(outcome, p), slope, intercept, joint])

    def draw(self, item):
        """("ok", (i, optimism, test AUCs, refitted AUCs; per imputation, net-benefit optimism), selected) or ("failed", record, selected).

        Net-benefit optimism is the decision curve of the draw's model on its own patients minus on the
        cohort, at every threshold, averaged over the imputations.

        The refitted AUC is the draw's model scored on the draw's own patients: the bootstrap
        apparent AUC that the location-shifted interval (Noma et al 2021) takes percentiles of.
        """
        i, idx = item
        y = self.y
        y_boot = y[idx]
        if np.unique(y_boot).size != 2:
            return "failed", dict(resample=i, reason='single outcome class'), None
        cols, selected = self.design_cols, None
        if self.selection_k is not None:
            cols, _ = VariableSelection.select_variables_imputed([f.iloc[idx] for f in self.frames], y_boot,
                self.candidates or [], k=self.selection_k, rho_max=VariableSelection.SELECTION_RHO_MAX)
            if not cols:
                return "failed", dict(resample=i, reason='no predictors selected'), None
            selected = list(cols)
        delta, scores, trains, benefit, curves, risks = [], [], [], [], [], []
        draw_fits = {}
        grid = ModelValidation._net_benefit_thresholds()
        try:
            for imputation, (X, identity) in enumerate(self.design_matrices(cols), 1):
                self.context["imputation"] = imputation
                if identity not in draw_fits:
                    p_boot, p_test = self.fit_predict(y_boot, X[idx], X)
                    train, test = self.metrics(y_boot, p_boot, "train"), self.metrics(y, p_test, "test")
                    required = slice(None) if self.calibration else slice(0, 2)
                    if not np.isfinite(train[required]).all() or not np.isfinite(test[required]).all():
                        raise ValueError('Nonfinite performance measure.')
                    gap = (ModelValidation._net_benefit_curve(y_boot, p_boot, grid)
                           - ModelValidation._net_benefit_curve(y, p_test, grid))
                    # Smooth-curve optimism as rms::calibrate: the draw's curve on its own patients minus on the cohort.
                    curve = (ModelValidation._smooth_calibration(y_boot, p_boot)[1]
                             - ModelValidation._smooth_calibration(y, p_test)[1]) if self.calibration else None
                    draw_fits[identity] = train - test, float(test[0]), float(train[0]), gap, curve, p_test
                difference, score, refitted, gap, curve, risk = draw_fits[identity]
                risks.append(risk)
                delta.append(difference)
                scores.append(score)
                trains.append(refitted)
                benefit.append(gap)
                curves.append(curve)
        except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
            X, _ = self.design_matrices(cols)[self.context.get("imputation", 1) - 1]
            return "failed", dict(resample=i, reason=type(exc).__name__, message=str(exc),
                                  predictors=list(cols), **self.context,
                                  separating=ModelValidation._separating_predictors(X[:, 1:], cols, idx, y)), selected
        return "ok", (i, delta, scores, trains, np.mean(benefit, axis=0),
                      ModelValidation._nanmean(curves) if self.calibration else None, np.mean(risks, axis=0)), selected


class _NestedWork:
    """One model's resamples for ``ModelValidation.validate_nested``, runnable in a worker process.

    Every design uses the first main dataset's mean and SD (the ruler), so a model fitted on a
    resample is applied to the main data on the same scale.
    """

    def __init__(self, frames, schema, predictors, target, design_cols, pool, selection_k, estimator):
        self.schema, self.predictors, self.target = schema, list(predictors), target
        self.design_cols, self.pool, self.selection_k, self.estimator = design_cols, pool, selection_k, estimator
        build = YlivertainenInferenceMultivariate._build_design
        meta = build(frames[0], schema, list(dict.fromkeys([*self.predictors, *pool])))[2]
        self.ruler = {c: (m['mu'], m['sd']) for c, m in meta.items() if 'sd' in m}
        self.y = self.outcome(frames[0])
        self.main = [self.used_frame(f) for f in frames]

    def used_frame(self, frame):
        build = YlivertainenInferenceMultivariate._build_design
        X = build(frame, self.schema, self.predictors, ruler=self.ruler)[0][self.design_cols]
        if self.selection_k is None:
            return X
        S, mapping, _ = build(frame, self.schema, self.pool, ruler=self.ruler)
        S = S[[c for c in self.pool if mapping.get(c) == [c]]]
        return pd.concat([X, S[[c for c in S if c not in X]]], axis=1)

    def outcome(self, frame):
        y = frame[self.target].to_numpy()
        if not np.isin(y, [0, 1]).all():
            raise ValueError('Validation requires a binary outcome.')
        return y.astype(int)

    def fit(self, y, X):
        Xc = np.column_stack([np.ones(len(y)), X])
        model = (firth_logit_fit(y, Xc) if self.estimator == "firth" else ModelValidation._quiet_logit_fit(y, Xc))
        if not model.mle_retvals.get('converged', True):
            raise RuntimeError(f"Model did not converge after {model.mle_retvals.get('iterations')} iterations.")
        return lambda Z: np.asarray(model.predict(np.column_stack([np.ones(len(Z)), Z])))

    @staticmethod
    def score(y, p):
        logits = ModelValidation._logit_clipped(p)
        slope = ModelValidation._quiet_logit_fit(y, np.column_stack([np.ones(len(y)), logits]))
        intercept = ModelValidation._quiet_logit_fit(y, np.ones((len(y), 1)), offset=logits)
        if not all(f.mle_retvals.get('converged', True) for f in (slope, intercept)):
            raise RuntimeError('Calibration fit did not converge.')
        return np.array([DeLong.roc_auc(y, p), ModelValidation._brier(y, p),
                         float(slope.params[1]), float(intercept.params[0])])

    def resample(self, item):
        """("ok", (mean optimism, mean net-benefit optimism), selected) or ("failed", record, selected) for resample b."""
        n, b, boot = item
        inner, y, main = len(boot), self.y, self.main
        y_boot = self.outcome(boot[0])
        if np.unique(y_boot).size != 2:
            return "failed", dict(resample=b, reason='single outcome class'), None
        used = [self.used_frame(f) for f in boot]
        cols, selected = self.design_cols, None
        if self.selection_k is not None:
            cols, _ = VariableSelection.select_variables_imputed(
                used, y_boot, [c for c in self.pool if c in used[0]], k=self.selection_k,
                rho_max=VariableSelection.SELECTION_RHO_MAX)
            if not cols:
                return "failed", dict(resample=b, reason='no predictors selected'), None
            selected = list(cols)
        try:
            delta, benefit = [], []
            grid = ModelValidation._net_benefit_thresholds()
            for k, X in enumerate(used):
                test = main[(n * inner + k) % len(main)][cols].to_numpy()
                predict = self.fit(y_boot, X[cols].to_numpy())
                p_boot, p_test = predict(X[cols].to_numpy()), predict(test)
                delta.append(self.score(y_boot, p_boot) - self.score(y, p_test))
                benefit.append(ModelValidation._net_benefit_curve(y_boot, p_boot, grid)
                               - ModelValidation._net_benefit_curve(y, p_test, grid))
            if not np.isfinite(delta).all():
                raise ValueError('Nonfinite performance measure.')
        except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
            return "failed", dict(resample=b, reason=type(exc).__name__, message=str(exc)), selected
        return "ok", (np.mean(delta, axis=0), np.mean(benefit, axis=0)), selected


def _quiet_worker():
    """Worker processes hide the same fit warnings inference hides; validation counts the failures."""
    np.seterr(over="ignore", divide="ignore")
    warnings.simplefilter("ignore", ConvergenceWarning)
    warnings.filterwarnings("ignore", message="overflow encountered", category=RuntimeWarning)
    warnings.filterwarnings("ignore", message="divide by zero encountered", category=RuntimeWarning)


def _run_chunk(task, items):
    """Worker-process entry: one task over a block of items, in order."""
    return [task(item) for item in items]


class ModelValidation:
    """Shared internal validation for fitted models and performance comparisons.
    """

    @staticmethod
    def build_complete_case_frame(
        df: pd.DataFrame,
        schema: dict[str, ColSpec],
        predictors: Sequence[str],
        target: str,
        *,
        vif_threshold: float = YlivertainenInferenceMultivariate.MODEL_VIF_MAX,
    ) -> tuple[pd.DataFrame, list[str]]:
        """Complete-case modeling frame with the same design matrix as inferential."""

        X, _, _ = YlivertainenInferenceMultivariate._build_design(df, schema, predictors)
        Xp, _ = YlivertainenInferenceMultivariate._prune_by_vif(X, threshold=vif_threshold)
        design_cols = list(Xp.columns)
        if not design_cols:
            raise ValueError("No design columns available for validation")
        out = pd.concat([df[[target]], Xp], axis=1).dropna()
        if out.empty:
            raise ValueError("No complete cases available for validation")
        return out, design_cols


    # ---------------------------------------------------------------------------
    # Inner-loop primitives
    # ---------------------------------------------------------------------------
    # Everything below runs ~1000 times per model. The pandas/sklearn wrappers cost
    # far more than the arithmetic at this sample size, so the loop works on plain
    # float64 arrays. The numbers are unchanged: statsmodels unwraps a DataFrame to
    # the same ndarray before fitting, and ``DeLong.roc_auc``/``_brier`` are the closed
    # forms of the sklearn metrics they replace (``DeLong.roc_auc`` is checked against
    # sklearn in test_delong.py).

    @staticmethod
    def _brier(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Mean squared error of the predicted risk — ``brier_score_loss`` verbatim."""
        return float(np.mean((y_pred - y_true) ** 2))

    @staticmethod
    def _logit_clipped(y_pred: np.ndarray) -> np.ndarray:
        """Log-odds of a predicted risk, clipped off 0 and 1 so the log is finite."""
        eps = 1e-6
        p = np.clip(np.asarray(y_pred, dtype=float), eps, 1 - eps)
        return np.log(p / (1 - p))

    @staticmethod
    def _quiet_logit_fit(y, X, **kwargs):
        """``sm.Logit(y, X).fit()`` with ConvergenceWarning silenced at the source.

        Every validation-loop fit goes through here, so the warning filter travels
        with the code that emits the warnings rather than with whoever called it.
        Non-convergence is still *observable*: callers read
        ``mle_retvals["converged"]`` on the returned fit, and validation counts and
        reports the excluded resamples.
        """
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            # check_rank=False skips the QR-based rank check statsmodels runs in
            # every model constructor. At the ~200k fits a pipeline run makes, that
            # check cost more than the Newton iterations it guards, and the fitted
            # params are bit-for-bit the same with it off.
            return sm.Logit(y, X, check_rank=False, **kwargs).fit(disp=False)

    @staticmethod
    def _net_benefit_data(
        y_true: np.ndarray, y_pred: np.ndarray, *, max_threshold: float = 0.8,
    ) -> dict[str, Any]:
        """Decision-curve net benefit for the model, treat-all, and treat-none.

        Net benefit = TP/n − FP/n · t/(1−t): the share of true positives found,
        penalised by false positives at the exchange rate a clinician implies by
        acting at threshold ``t``.
        """
        y = np.asarray(y_true, dtype=float)
        prevalence = float(y.mean())
        thresholds = ModelValidation._net_benefit_thresholds(max_threshold)
        odds = thresholds / (1.0 - thresholds)
        return {
            "thresholds": [float(t) for t in thresholds],
            "model": ModelValidation._net_benefit_curve(y, y_pred, thresholds).tolist(),
            "treat_all": [float(prevalence - (1.0 - prevalence) * w) for w in odds],
            "prevalence": float(prevalence),
        }

    # A rule is "ahead" only by more than this: the cut-point stage's margin, so both stages read alike.
    NET_BENEFIT_MARGIN: float = 0.001

    @staticmethod
    def _net_benefit_thresholds(max_threshold: float = 0.8) -> np.ndarray:
        """Every whole percent of risk from 1% to ``max_threshold``."""
        return np.round(np.arange(0.01, float(max_threshold) + 1e-9, 0.01), 4)

    @staticmethod
    def _net_benefit_curve(y_true, y_pred, thresholds) -> np.ndarray:
        """Net benefit of flagging predicted risk >= t, at every t in ``thresholds``."""
        y = np.asarray(y_true, dtype=float)
        p = np.asarray(y_pred, dtype=float)
        n = int(y.size)
        flagged = p[None, :] >= np.asarray(thresholds, dtype=float)[:, None]
        tp = (flagged & (y == 1)).sum(axis=1).astype(float)
        fp = (flagged & (y == 0)).sum(axis=1).astype(float)
        return tp / n - (fp / n) * (thresholds / (1.0 - thresholds))



    # One run asks for the same model's bootstrap more than once: direct model
    # validation and the combined-vs-single comparison
    # (``ModelComparison.run_comparison_stage``) validate the same 11 models, from
    # the same frame, on the same pre-drawn resample indices. The second answer is
    # the first answer recomputed a thousand logistic fits at a time.
    #
    # Keyed on everything the result depends on — outcome, design columns, the
    # bytes of the frame those columns are read from, the resample count, the
    # selector, and whether calibration was asked for — so a hit is the object the
    # recomputation would have produced. ``coefficients`` is deliberately not in
    # the key: it is an unused parameter (the function refits the apparent model
    # from the data), and keying on it would miss every legitimate hit.
    _VALIDATION_CACHE: dict[Any, dict[str, Any]] = {}
    _POOL = None  # worker processes while ``parallel`` is active
    _WORKERS = 1

    @staticmethod
    @contextmanager
    def parallel(workers):
        """Run bootstrap draws on ``workers`` processes inside this block (1 or None: in this process)."""
        if not workers or int(workers) < 2:
            yield
            return
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(int(workers), mp_context=multiprocessing.get_context("spawn"),
                                 initializer=_quiet_worker) as pool:
            ModelValidation._POOL, ModelValidation._WORKERS = pool, int(workers)
            try:
                yield
            finally:
                ModelValidation._POOL, ModelValidation._WORKERS = None, 1

    @staticmethod
    def _map(task, items):
        """``[task(item) for item in items]``, split into ordered blocks over the worker processes."""
        pool, workers = ModelValidation._POOL, ModelValidation._WORKERS
        if pool is None or len(items) < 2 * workers:
            return [task(item) for item in items]
        blocks = [list(block) for block in np.array_split(np.arange(len(items)), 2 * workers) if len(block)]
        futures = [pool.submit(_run_chunk, task, [items[j] for j in block]) for block in blocks]
        return [result for future in futures for result in future.result()]

    @staticmethod
    def clear_validation_cache() -> None:
        """Empty the memo. For tests, and for a caller that mutates a frame in place."""
        ModelValidation._VALIDATION_CACHE.clear()
        VariableSelection.clear_imputed_selection_cache()

    @staticmethod
    def _validation_key(
        model_df: pd.DataFrame,
        target: str,
        design_cols: Sequence[str],
        *,
        n_bootstrap: int,
        calibration: bool,
    ):
        digest = hashlib.sha256(
            pd.util.hash_pandas_object(model_df[[target, *design_cols]], index=True).values.tobytes()
        ).hexdigest()
        return (target, tuple(design_cols), int(n_bootstrap), digest, bool(calibration))




    # ---------------------------------------------------------------------------
    # One master seed for every bootstrap in the modelling phase
    # ---------------------------------------------------------------------------
    # Matches the cut-point phase's ``SEED``. Every model validated in a
    # run draws its resamples from the same index matrix, so two models' AUCs at
    # resample i come from the same patients and their difference is a paired
    # difference rather than noise from two unrelated resamplings.

    BOOTSTRAP_SEED: int = study_settings.VALIDATION_SEED

    @staticmethod
    def _resample_indices(n_rows: int, n_bootstrap: int) -> np.ndarray:
        """``n_bootstrap`` x ``n_rows`` index matrix, fixed by ``BOOTSTRAP_SEED``."""
        rng = np.random.RandomState(ModelValidation.BOOTSTRAP_SEED)
        return rng.choice(n_rows, size=(n_bootstrap, n_rows), replace=True)


    # ---------------------------------------------------------------------------
    @staticmethod
    def prepare_imputed_validation(frames, schema, predictors, target, *, candidates=None,
                                   vif_threshold=YlivertainenInferenceMultivariate.MODEL_VIF_MAX):
        """Build every design and refuse silently different models or patient subsets."""
        prepared, columns = [], None
        for frame in frames:
            model, cols = ModelValidation.build_complete_case_frame(frame, schema, predictors, target,
                                                    vif_threshold=vif_threshold)
            if columns is not None and cols != columns:
                raise ValueError('Validation design differs across imputations after VIF pruning.')
            columns = cols
            if candidates:
                extra = YlivertainenInferenceMultivariate._selection_frame(frame, schema, [c for c in candidates if c not in model])
                model = pd.concat([model, extra.loc[model.index]], axis=1)
            prepared.append(model)
        if not prepared:
            raise ValueError('Load imputed datasets before validation.')
        return prepared, columns

    @staticmethod
    def shrunk_intercept(designs, outcomes, coefs, shrinkage):
        """Intercept refitted with the shrunk linear predictor as offset, averaged over imputations: with every
        coefficient multiplied by ``shrinkage`` the average predicted risk still equals the observed one."""
        fits = [sm.GLM(y, np.ones(len(y)), family=sm.families.Binomial(),
                       offset=shrinkage * (np.asarray(Z) @ np.asarray(coefs))).fit().params[0]
                for Z, y in zip(designs, outcomes)]
        return float(np.mean(fits))

    @staticmethod
    def validate_imputed_frames(frames, target, design_cols, *, n_bootstrap=1000,
                                candidates=None, selection_k=None, calibration=True, estimator="ml"):
        """MI-then-bootstrap point estimates with common draws and shared selection.

        Metrics are averaged across imputations, not across stacked patients or
        averaged predictions. This does not supply a pooled confidence interval.
        A failed/nonconverged fit rejects that draw from every imputation.
        ``estimator="firth"`` fits every model (apparent and per draw) with Firth's
        penalised likelihood; the calibration fits stay ML.
        """
        frames = list(frames)
        if not frames or n_bootstrap < 1:
            raise ValueError('Validation requires datasets and at least one bootstrap draw.')
        y = frames[0][target].to_numpy()
        if not np.isin(y, [0, 1]).all() or np.unique(y).size != 2:
            raise ValueError('Validation requires observed binary outcomes with both classes.')
        used = list(dict.fromkeys([*design_cols, *(candidates or [])]))
        for frame in frames:
            ModelComparison._require_same_patients(frames[0].index, y, frame.index, frame[target].to_numpy(),
                                   comparison='Validation across imputations')
            if not np.isfinite(frame[used].to_numpy(dtype=float)).all():
                raise ValueError('Validation predictors must be complete in every imputation.')
        key = ('MI_boot', tuple(design_cols), ModelValidation.BOOTSTRAP_SEED, VariableSelection.SELECTION_VIF_MAX,
               tuple(ModelValidation._validation_key(f, target, used, n_bootstrap=n_bootstrap,
                  calibration=calibration) for f in frames), tuple(candidates or []), selection_k, estimator)
        if key in ModelValidation._VALIDATION_CACHE:
            return copy.deepcopy(ModelValidation._VALIDATION_CACHE[key])
        y = y.astype(int)
        work = _DrawWork(frames, y, used, design_cols, candidates, selection_k, calibration, estimator)
        predictions, apparent = [], []
        apparent_fits = {}
        for X, identity in work.design_matrices(design_cols):
            if identity not in apparent_fits:
                p, _ = work.fit_predict(y, X, X)
                scores = work.metrics(y, p)
                if calibration and estimator == "ml":
                    # Exact for ML on its own data: slope 1, both intercepts 0. Firth shrinks, so its own values stay.
                    scores[2], scores[3], scores[4] = 1., 0., 0.
                apparent_fits[identity] = p, scores
            p, scores = apparent_fits[identity]
            # Keep original order and multiplicity when averaging imputations.
            predictions.append(p)
            apparent.append(scores)
        apparent = np.asarray(apparent)
        draws = ModelValidation._resample_indices(len(y), n_bootstrap)
        differences, rescored, refitted, ids, failed, counts, benefit, curve_gaps = [], [], [], [], [], {}, [], []
        draw_risks = []   # each draw's model applied to the cohort, averaged over imputations (instability)
        selection_resamples = 0
        # Draws are independent; on workers they come back in draw order, so the result is the same.
        for status, payload, selected in ModelValidation._map(work.draw, list(enumerate(draws))):
            if selected is not None:
                selection_resamples += 1
                for c in selected:
                    counts[c] = counts.get(c, 0) + 1
            if status == "failed":
                failed.append(payload)
                continue
            i, delta, scores, trains, gap, curve_gap, risk = payload
            draw_risks.append(risk)
            ids.append(i)
            curve_gaps.append(curve_gap)
            benefit.append(gap)
            differences.append(delta)
            rescored.append(scores)
            refitted.append(float(np.mean(trains)))
        if not ids:
            raise RuntimeError('No bootstrap draw succeeded in every imputation.')
        corrected = apparent - np.mean(np.asarray(differences), axis=0)
        # CI of the corrected AUC: the FIXED apparent model scored on the same patient draws, percentile
        # interval shifted by the optimism (as for the change in AUC). Optimism treated as known: a lower bound.
        fixed_auc = [np.mean([DeLong.roc_auc(y[draws[i]], p[draws[i]]) for p in predictions]) for i in ids]
        fixed_brier = [np.mean([ModelValidation._brier(y[draws[i]], p[draws[i]]) for p in predictions]) for i in ids]
        def fixed_slope(d, p):
            fit = ModelValidation._quiet_logit_fit(y[d], np.column_stack([np.ones(len(d)), ModelValidation._logit_clipped(p[d])]))
            return float(fit.params[1]) if fit.mle_retvals.get("converged", True) else np.nan
        def draw_slopes(d):   # identical imputations share one prediction array: fit it once per draw
            once = {}
            for p in predictions:
                if p.tobytes() not in once:
                    once[p.tobytes()] = fixed_slope(d, p)
            return np.mean([once[p.tobytes()] for p in predictions])
        fixed_slopes = [draw_slopes(draws[i]) for i in ids] if calibration else []
        names = ['AUC', 'Brier score', 'Calibration slope', 'Calibration intercept']
        def rows(a, c):
            return [dict(metric=name, apparent=float(a[j]), optimism_corrected=float(c[j]))
                    for j, name in enumerate(names)]  # the joint intercept is reported with calibration
        app, corr = apparent.mean(axis=0), corrected.mean(axis=0)
        # Curves show each imputation; do not label a first-dataset curve as combined.
        roc = []
        rescored = np.asarray(rescored)
        for j, p in enumerate(predictions):
            fpr, tpr, _ = roc_curve(y, p)
            roc.append(dict(auc=float(apparent[j, 0]), fpr=fpr.tolist(), tpr=tpr.tolist()))
        dc = [ModelValidation._net_benefit_data(y, p) for p in predictions]
        decision = copy.deepcopy(dc[0])
        decision['model'] = np.mean([d['model'] for d in dc], axis=0).tolist()
        # Same recipe as the AUC: the apparent curve minus the mean optimism of the draws.
        decision['model_corrected'] = (np.asarray(decision['model']) - np.mean(benefit, axis=0)).tolist()
        # Existing calibration plotting accepts quantile bins. Average within each
        # rank bin across imputations, never pretend 20 copies are extra patients.
        cal = {}
        if calibration:
            rank_bins = [[idx for idx in np.array_split(np.argsort(p, kind='stable'), min(10, len(y)))]
                         for p in predictions]
            cal['bins'] = [dict(
                predicted=float(np.mean([p[groups[i]].mean() for p, groups in zip(predictions, rank_bins)])),
                observed=float(np.mean([y[groups[i]].mean() for groups in rank_bins])),
                n=len(rank_bins[0][i]),
                events=float(np.mean([y[groups[i]].sum() for groups in rank_bins])))
                for i in range(len(rank_bins[0]))]
            cal['bin_method'] = 'Mean equal-size risk-rank groups across imputations'
            cal['observed_rate'] = float(y.mean())
            cal['smooth'] = ModelValidation._smooth_summary(y, predictions, [draws[i] for i in ids],
                                                            ModelValidation._nanmean(curve_gaps))
        cal.update(slope_apparent=float(app[2]), slope_corrected=float(corr[2]),
                   intercept_apparent=float(app[3]), intercept_corrected=float(corr[3]),
                   intercept_joint_apparent=float(app[4]), intercept_joint_corrected=float(corr[4]))
        result = dict(method='MI_boot: mean performance across saved imputations',
            performance_scope='Mean performance of per-imputation fitted models',
            imputations=len(frames), estimator=estimator,
            bootstrap_resamples=n_bootstrap, successful_bootstraps=len(ids),
            failed_bootstraps=failed, metrics=rows(app, corr),
            resample_ids=ids, resample_aucs=rescored.mean(axis=1).tolist(), resample_train_aucs=refitted,
            corrected_calibration_slope=float(corr[2]), baseline_brier=float(np.mean((y-y.mean())**2)),
            auc_ci_corrected=(np.percentile(fixed_auc, [2.5, 97.5]) - (app[0] - corr[0])).tolist(),
            brier_ci_corrected=(np.percentile(fixed_brier, [2.5, 97.5]) - (app[1] - corr[1])).tolist(),
            # A draw whose slope fit fails is left out of the interval only.
            slope_ci_corrected=((np.nanpercentile(fixed_slopes, [2.5, 97.5]) - (app[2] - corr[2])).tolist()
                                if calibration else None),
            roc_curves=dict(curves=roc),
            calibration=cal, decision_curve=decision,
            instability=ModelValidation._instability_summary(np.mean(predictions, axis=0), np.asarray(draw_risks)),
            _predictions=[p.tolist() for p in predictions])
        if selection_k is not None:
            result.update(selection_counts=counts, selection_resamples=selection_resamples)
        if failed:
            warnings.warn(f'{len(failed)} of {n_bootstrap} draws excluded from all imputations; see failed_bootstraps.', stacklevel=2)
        ModelValidation._VALIDATION_CACHE[key] = copy.deepcopy(result)
        return result



    TEMPORAL_MIN_EVENTS = 10   # fewer events or non-events in either period: no temporal validation

    @staticmethod
    def temporal_validation(frames, prepared, columns, target, split, *, candidates=None, k=None):
        """Fit on the patients before ``split`` = (column, first later value), test the frozen model once on the
        later ones. Per imputation an ML fit on the earlier patients (a selected model re-selects its ``k``
        predictors there); later risks averaged over imputations, then AUC (DeLong, logit CI), calibration slope,
        calibration-in-the-large and observed / expected events. No bootstrap: one fixed split."""
        column, value = split
        if column not in frames[0]:   # skipped, not raised: the run reads a ValueError as a failed ML fit
            return dict(split_column=column, split_value=value, skipped=f"column {column!r} is not in the imputed data")
        later = (frames[0].loc[prepared[0].index, column] >= value).to_numpy()
        y = prepared[0][target].to_numpy(dtype=int)
        out = dict(split_column=column, split_value=value, n_fit=int((~later).sum()), events_fit=int(y[~later].sum()),
                   n_test=int(later.sum()), events_test=int(y[later].sum()))
        for part in (~later, later):
            if min(y[part].sum(), (1 - y[part]).sum()) < ModelValidation.TEMPORAL_MIN_EVENTS:
                return {**out, "skipped": f"fewer than {ModelValidation.TEMPORAL_MIN_EVENTS} events or non-events in a period"}
        cols = list(columns)
        if k:
            cols, _ = VariableSelection.select_variables_imputed([f[~later] for f in prepared], y[~later], candidates or [],
                                                                 k=k, rho_max=VariableSelection.SELECTION_RHO_MAX)
        risks, y_test = [], y[later]
        try:   # a failed fit skips this model's temporal check, never the whole run
            for f in prepared:
                X = sm.add_constant(f[cols].to_numpy(dtype=float), has_constant="add")
                risks.append(ModelValidation._quiet_logit_fit(y[~later], X[~later]).predict(X[later]))
            p = np.mean(risks, axis=0)
            roc = DeLong.fast_delong(y_test, p)
            lp = ModelValidation._logit_clipped(p)
            slope = ModelValidation._quiet_logit_fit(y_test, np.column_stack([np.ones(len(lp)), lp])).params[1]
            citl = sm.GLM(y_test, np.ones(len(lp)), family=sm.families.Binomial(), offset=lp).fit().params[0]
        except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
            return {**out, "predictors": list(cols), "skipped": f"fit failed ({type(exc).__name__})"}
        return {**out, "predictors": list(cols), "auc": float(roc.auc), "auc_ci": list(DeLong.logit_ci(roc.auc, roc.var)),
                "slope": float(slope), "citl": float(citl), "observed": int(y_test.sum()), "expected": float(p.sum())}

    @staticmethod
    def _instability_summary(original, draws):
        """Prediction instability (Riley & Collins 2023): per patient, the original risk, the 2.5th–97.5th
        percentile of the bootstrap models' risks and the mean absolute prediction error (MAPE) between them."""
        original, draws = np.asarray(original, dtype=float), np.asarray(draws, dtype=float)
        mape = np.abs(draws - original).mean(axis=0)
        lo, hi = np.percentile(draws, [2.5, 97.5], axis=0)
        return dict(original=original.tolist(), lo=lo.tolist(), hi=hi.tolist(), mape=mape.tolist(),
                    mape_mean=float(mape.mean()), mape_p90=float(np.quantile(mape, .9)))

    CALIBRATION_GRID = np.linspace(.01, .99, 99)
    SMOOTH_SPAN = 2 / 3   # rms::calibrate's lowess default, so Methods can cite it as is

    @staticmethod
    def _nanmean(curves):
        """Mean curve over draws or imputations; a grid point none of them reaches stays blank."""
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            return np.nanmean(curves, axis=0)

    @staticmethod
    def _smooth_calibration(y, p):
        """Lowess of the outcome on predicted risk (span 2/3, no robustness steps, as rms::calibrate):
        ((ICI, E50, E90) of |smoothed − predicted|, the smoothed curve on ``CALIBRATION_GRID``, blank
        outside the observed risks)."""
        from statsmodels.nonparametric.smoothers_lowess import lowess
        p = np.asarray(p, dtype=float)
        # A locally linear fit can run past 0 or 1 at the ends; an observed proportion cannot.
        with warnings.catch_warnings():
            # Over 2/3 of patients on one risk (a yes/no-predictor model) gives a 0/0 statsmodels handles itself.
            warnings.filterwarnings('ignore', message='invalid value encountered in divide', category=RuntimeWarning)
            fitted = np.clip(lowess(np.asarray(y, dtype=float), p, frac=ModelValidation.SMOOTH_SPAN, it=0,
                                    return_sorted=False), 0, 1)
        gap = np.abs(fitted - p)
        order = np.argsort(p, kind='stable')
        curve = np.interp(ModelValidation.CALIBRATION_GRID, p[order], fitted[order], left=np.nan, right=np.nan)
        return np.array([gap.mean(), np.median(gap), np.quantile(gap, .9)]), curve

    @staticmethod
    def _corrected_errors(p, corrected):
        """(ICI, E50, E90) of |predicted − corrected curve| at each patient's own prediction, as
        rms::calibrate prints them; patients outside the curve's range are left out."""
        grid, ok = ModelValidation.CALIBRATION_GRID, np.isfinite(corrected)
        if not ok.any():
            return np.full(3, np.nan)
        gap = np.abs(p - np.interp(p, grid[ok], corrected[ok], left=np.nan, right=np.nan))
        gap = gap[np.isfinite(gap)]
        if not gap.size:   # every prediction falls between two grid points (a near-constant model)
            return np.full(3, np.nan)
        return np.array([gap.mean(), np.median(gap), np.quantile(gap, .9)])

    @staticmethod
    def _smooth_summary(y, predictions, draws, optimism):
        """Smooth calibration averaged over imputations (identical ones smoothed once): the apparent curve
        with a 95% band (the final model on the bootstrap draws), the optimism-corrected curve (apparent
        minus ``optimism``, the draws' mean train − test curve), and ICI, E50 and E90 read off the
        corrected curve; the apparent ones are kept beside them. No CI: rms::calibrate gives none."""
        def averaged(rows):
            once = {}
            for p in predictions:
                if p.tobytes() not in once:
                    once[p.tobytes()] = ModelValidation._smooth_calibration(y[rows], p[rows])
            return (np.mean([once[p.tobytes()][0] for p in predictions], axis=0),
                    ModelValidation._nanmean([once[p.tobytes()][1] for p in predictions]))
        stats, curve = averaged(np.arange(len(y)))
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            band = np.nanpercentile([c for _, c in (averaged(d) for d in draws)], [2.5, 97.5], axis=0)
        band[:, np.isnan(curve)] = np.nan
        corrected = np.clip(curve - optimism, 0, 1)
        once = {p.tobytes(): ModelValidation._corrected_errors(p, corrected) for p in predictions}
        errors = np.mean([once[p.tobytes()] for p in predictions], axis=0)
        edges = np.linspace(0, 1, 51)   # predicted-risk spread per outcome, for the plot: mean count per imputation
        counts = {k: np.mean([np.histogram(p[y == v], edges)[0] for p in predictions], axis=0).tolist()
                  for k, v in (('events', 1), ('non_events', 0))}
        names = ('ICI', 'E50', 'E90')
        return dict(method='Lowess (span 2/3, iter 0); optimism-corrected as rms::calibrate; band: final model on '
                           'the bootstrap draws',
                    predicted=ModelValidation.CALIBRATION_GRID.tolist(), observed=curve.tolist(),
                    corrected=corrected.tolist(), lo=band[0].tolist(), hi=band[1].tolist(),
                    histogram=dict(edges=edges.tolist(), **counts),
                    apparent={n: float(stats[j]) for j, n in enumerate(names)},
                    **{n: float(errors[j]) for j, n in enumerate(names)})

    @staticmethod
    def _separating_predictors(X, cols, idx, y):
        """Yes/no predictors whose patients with one value share one outcome in the resample (complete separation)."""
        found = []
        for j, col in enumerate(cols):
            values = np.unique(X[:, j])
            if values.size != 2:
                continue
            for value in values:
                outcomes = np.unique(y[idx][X[idx, j] == value])
                if outcomes.size == 1:
                    found.append(dict(predictor=col, value=float(value), outcome=int(outcomes[0])))
        return found

    @staticmethod
    def validate_nested(frames, resamples, schema, predictors, target, *, candidates=None, selection_k=None,
                        estimator="ml", vif_threshold=YlivertainenInferenceMultivariate.MODEL_VIF_MAX):
        """Bootstrap-then-impute optimism (Wahl et al 2016) for AUC, Brier score, calibration and the decision curve.

        ``frames`` are the main completed datasets; ``resamples`` maps resample b to its own
        completed datasets (``YlivertainenMICE.bootstrap_imputations``), so imputation is
        repeated inside every resample. Each model is fitted on every imputation of the
        resample (predictors re-selected there when ``selection_k`` is set) and tested on one
        main dataset, cycling through them; optimism is train minus test, averaged over the
        imputations, then over resamples. Apparent performance is the main datasets' mean.
        Every design uses the first main dataset's mean and SD, so a model fitted on a
        resample is applied to the main data on the same scale. ``mc_se`` is the Monte Carlo
        standard error of the corrected value: SD of the resample optimisms / sqrt(count).
        """
        frames = list(frames)
        if not frames or not resamples:
            raise ValueError('Nested validation requires datasets and at least one resample.')
        _, design_cols = ModelValidation.prepare_imputed_validation(frames, schema, predictors, target,
                                                                    vif_threshold=vif_threshold)
        settings = YlivertainenInferenceMultivariate._predictor_settings()
        pool = [c for c in candidates or [] if c in frames[0] and c in schema
                and not getattr(settings.get(c), 'skip_eda_and_selection', False)]
        work = _NestedWork(frames, schema, predictors, target, design_cols, pool, selection_k, estimator)
        y, main = work.y, work.main
        apparent, curves = [], []
        grid = ModelValidation._net_benefit_thresholds()
        for X in main:
            p = work.fit(y, X[design_cols].to_numpy())(X[design_cols].to_numpy())
            scores = work.score(y, p)
            if estimator == "ml":
                scores[2], scores[3] = 1., 0.  # Exact for ML on its own data; Firth keeps its own values.
            apparent.append(scores)
            curves.append(ModelValidation._net_benefit_curve(y, p, grid))
        apparent, curve = np.mean(apparent, axis=0), np.mean(curves, axis=0)

        optimism, benefit, failed, counts = [], [], [], {}
        items = [(n, b, list(resamples[b])) for n, b in enumerate(sorted(resamples))]
        inner = len(items[-1][2])
        # Resamples are independent; on workers they come back in order, so the result is the same.
        for status, payload, selected in ModelValidation._map(work.resample, items):
            if status == "failed":
                failed.append(payload)
            else:
                # Counted with the successful resamples only: they are the denominator.
                for c in selected or []:
                    counts[c] = counts.get(c, 0) + 1
                optimism.append(payload[0])
                benefit.append(payload[1])
        if not optimism:
            raise RuntimeError('No resample succeeded in every imputation.')
        optimism = np.asarray(optimism)
        corrected = apparent - optimism.mean(axis=0)
        mc_se = optimism.std(axis=0, ddof=1) / np.sqrt(len(optimism)) if len(optimism) > 1 else np.full(4, np.nan)
        names = ['AUC', 'Brier score', 'Calibration slope', 'Calibration intercept']
        result = dict(
            metrics=[dict(metric=name, apparent=float(apparent[j]), optimism_corrected=float(corrected[j]),
                          mc_se=float(mc_se[j])) for j, name in enumerate(names)],
            method='bootstrap-then-impute', bootstrap_resamples=len(resamples),
            successful_bootstraps=len(optimism), inner_imputations=inner, failed_bootstraps=failed,
            n=len(y), events=int(y.sum()), design_cols=list(design_cols),
            decision_curve=dict(thresholds=[float(t) for t in grid], model=curve.tolist(),
                                model_corrected=(curve - np.mean(benefit, axis=0)).tolist()))
        if selection_k is not None:
            result.update(selection_counts=counts, selection_resamples=len(optimism))
        return result

    @staticmethod
    def fit_failure_share(result) -> float:
        """Share of bootstrap draws whose fit failed; one-class draws and empty selections are not fit failures."""
        failed = sum(f.get("reason") not in ("single outcome class", "no predictors selected")
                     for f in result.get("failed_bootstraps", []))
        return failed / result["bootstrap_resamples"]

    @staticmethod
    def _c_index(codes: np.ndarray, score: np.ndarray) -> float:
        """Ordinal C-index (Harrell): of all patient pairs with different outcome levels, the share where the
        worse patient has the higher score. Ties in score count half. 0.5 = chance, 1 = perfect ranking."""
        codes, score = np.asarray(codes, dtype=float), np.asarray(score, dtype=float)
        worse = codes[:, None] > codes[None, :]
        higher = np.sign(score[:, None] - score[None, :])
        return float(((higher[worse] + 1) / 2).mean())

    @staticmethod
    def _fit_ordinal(codes, X, start=None):
        """Proportional-odds fit; returns (slopes, cut-points, params) or raises RuntimeError when it does not converge.

        The same likelihood and parameters as statsmodels ``OrderedModel(distr="logit")`` (slopes, first
        cut-point, log gaps between cut-points), maximised with BFGS and the exact gradient: about 15× faster
        than OrderedModel's numerical one, which matters for thousands of bootstrap fits. Same estimates
        (test: within 1e-4). The reported ORs and CIs still come from OrderedModel.
        """
        from scipy.optimize import minimize
        from scipy.special import expit
        X = np.asarray(X, dtype=float)
        y = np.unique(np.asarray(codes, dtype=int), return_inverse=True)[1]
        n, k = X.shape
        J = int(y.max())
        if J < 1:
            raise RuntimeError("Model did not converge (ordinal fit): one outcome level only.")
        if start is None:
            share = np.clip(np.cumsum(np.bincount(y, minlength=J + 1))[:-1] / n, 1e-6, 1 - 1e-6)
            first = np.log(share / (1 - share))
            start = np.concatenate([np.zeros(k), first[:1], np.log(np.maximum(np.diff(first), 1e-3))])
        upper_ok, lower_ok = y < J, y > 0
        onehot_up = (y[:, None] == np.arange(J)[None, :]).astype(float)        # cut-point j is the upper edge of level j
        onehot_lo = (y[:, None] == np.arange(1, J + 1)[None, :]).astype(float)  # … and the lower edge of level j + 1

        def nll(p):
            cuts = np.concatenate([[p[k]], p[k] + np.cumsum(np.exp(p[k + 1:]))])
            eta = X @ p[:k]
            F_up = np.where(upper_ok, expit(cuts[np.minimum(y, J - 1)] - eta), 1.0)
            F_lo = np.where(lower_ok, expit(cuts[np.maximum(y - 1, 0)] - eta), 0.0)
            prob = np.maximum(F_up - F_lo, 1e-300)
            f_up = np.where(upper_ok, F_up * (1 - F_up), 0.0)
            f_lo = np.where(lower_ok, F_lo * (1 - F_lo), 0.0)
            grad_beta = X.T @ ((f_up - f_lo) / prob)
            grad_cuts = -((onehot_up * f_up[:, None] - onehot_lo * f_lo[:, None]) / prob[:, None]).sum(axis=0)
            tail = np.cumsum(grad_cuts[::-1])[::-1]                            # d cut_m / d raw: 1 for the first, exp(gap) for later gaps
            grad_raw = np.concatenate([[tail[0]], tail[1:] * np.exp(p[k + 1:])])
            return -np.log(prob).sum(), np.concatenate([grad_beta, grad_raw])

        with np.errstate(over="ignore"):
            fit = minimize(nll, np.asarray(start, dtype=float), jac=True, method="BFGS",
                           options={"maxiter": 1000, "gtol": 1e-5})
        params = np.asarray(fit.x, dtype=float)
        if not np.isfinite(params).all() or not (fit.success or np.abs(fit.jac).max() < 1e-4):
            raise RuntimeError("Model did not converge (ordinal fit).")
        cuts = np.concatenate([[params[k]], params[k] + np.cumsum(np.exp(params[k + 1:]))])
        return params[:k], cuts, params

    @staticmethod
    def _ordinal_probabilities(eta, cuts):
        """P(level = j) for each patient from the linear predictor and the cut-points."""
        from scipy.special import expit
        below = expit(np.asarray(cuts)[None, :] - np.asarray(eta)[:, None])
        below = np.column_stack([np.zeros(len(eta)), below, np.ones(len(eta))])
        return np.diff(below, axis=1)

    @staticmethod
    def _step_calibration(codes, eta, cuts):
        """Calibration at each step (Edlinger et al. 2022): for target ≥ level j, a yes/no logistic recalibration
        on the logit of the predicted P(≥ level j) = expit(η − θ_{j−1}).

        Returns ``slope`` (1 = right spread of risks, below 1 = too extreme) and ``intercept`` (calibration in
        the large, slope fixed at 1: 0 = right average risk), one value per step.
        """
        codes, eta = np.asarray(codes), np.asarray(eta, dtype=float)
        slopes, intercepts = [], []
        for j, cut in enumerate(np.asarray(cuts), 1):
            outcome = (codes >= j).astype(float)
            logits = eta - cut
            slope_fit = ModelValidation._quiet_logit_fit(outcome, np.column_stack([np.ones(len(outcome)), logits]))
            intercept_fit = ModelValidation._quiet_logit_fit(outcome, np.ones((len(outcome), 1)), offset=logits)
            if not all(f.mle_retvals.get("converged", True) for f in (slope_fit, intercept_fit)):
                raise RuntimeError("Calibration fit did not converge.")
            slopes.append(float(slope_fit.params[1]))
            intercepts.append(float(intercept_fit.params[0]))
        return {"slope": slopes, "intercept": intercepts}

    @staticmethod
    def validate_ordinal_frames(frames, target, design_cols, *, levels, n_bootstrap=1000, candidates=None,
                                selection_k=None, calibration=True):
        """Bootstrap validation of a proportional-odds model, on the same draws as the binary models.

        Per imputation: the apparent C-index, AUC per step (``AUC ≥ level``: that level or worse vs better) and
        calibration slope and intercept per step (``_step_calibration``); each draw refits on the resample and
        scores on the original patients; corrected = apparent − mean(train − test). Averaged across imputations.
        No single ordinal calibration slope: it assumes equal steps (Edlinger et al. 2022). The calibration
        plot data are 5 equal-size groups by predicted P(≥ level), per step. A draw missing a level is skipped.
        With ``selection_k`` the predictors are re-picked from ``candidates`` in every draw (as for binary).
        ``calibration`` is accepted for the binary signature; the slope is always computed.
        """
        frames = list(frames)
        y = frames[0][target].to_numpy(dtype=float)
        if not np.isfinite(y).all() or np.unique(y).size < 3:
            raise ValueError("Ordinal validation requires an observed target with at least three levels.")
        y = y.astype(int)
        J = int(y.max()) + 1
        steps = [str(levels[j]) for j in range(1, J)]
        names = ["C-index", *[f"AUC ≥ {s}" for s in steps], *[f"Calibration slope ≥ {s}" for s in steps],
                 *[f"Calibration intercept ≥ {s}" for s in steps]]

        def scores(outcome, eta, cuts):
            cal = ModelValidation._step_calibration(outcome, eta, cuts)
            return np.array([ModelValidation._c_index(outcome, eta),
                             *[DeLong.roc_auc((outcome >= j).astype(int), eta) for j in range(1, J)],
                             *cal["slope"], *cal["intercept"]])

        apparent, starts, etas, step_risks, betas, cut_points = [], [], [], [], [], []
        for frame in frames:
            X = frame[list(design_cols)].to_numpy(dtype=float)
            beta, cuts, params = ModelValidation._fit_ordinal(y, X)
            betas.append(beta)
            cut_points.append(cuts)
            eta = X @ beta
            apparent.append(scores(y, eta, cuts))
            starts.append(params)
            etas.append(eta)
            step_risks.append(1 - expit(cuts[None, :] - eta[:, None]))       # P(≥ level j), one column per step
        apparent = np.asarray(apparent)
        draws = ModelValidation._resample_indices(len(y), n_bootstrap)
        differences, rescored, refitted, ids, failed, counts = [], [], [], [], [], {}
        selection_resamples = 0
        for i, idx in enumerate(draws):
            if np.unique(y[idx]).size < J:
                failed.append(dict(resample=i, reason="outcome level missing"))
                continue
            cols = list(design_cols)
            if selection_k is not None:
                cols, _ = VariableSelection.select_variables_imputed([f.iloc[idx] for f in frames], y[idx],
                    candidates or [], k=selection_k, rho_max=VariableSelection.SELECTION_RHO_MAX)
                if not cols:
                    failed.append(dict(resample=i, reason="no predictors selected"))
                    continue
                selection_resamples += 1
                for c in cols:
                    counts[c] = counts.get(c, 0) + 1
            delta, test_c, train_c = [], [], []
            try:
                for imputation, (frame, start) in enumerate(zip(frames, starts), 1):
                    X = frame[cols].to_numpy(dtype=float)
                    beta, cuts, _ = ModelValidation._fit_ordinal(y[idx], X[idx], start if cols == list(design_cols) else None)
                    train, test = scores(y[idx], X[idx] @ beta, cuts), scores(y, X @ beta, cuts)
                    delta.append(train - test)
                    test_c.append(test[0])
                    train_c.append(train[0])
            except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
                failed.append(dict(resample=i, reason=type(exc).__name__, message=str(exc), imputation=imputation,
                                   stage="model_fit", predictors=list(cols)))
                continue
            ids.append(i)
            differences.append(delta)
            rescored.append(float(np.mean(test_c)))
            refitted.append(float(np.mean(train_c)))  # paired comparisons (location_shifted_ci)
        if not ids:
            raise RuntimeError("No bootstrap draw succeeded in every imputation.")
        corrected = apparent - np.mean(np.asarray(differences), axis=0)
        app, corr = apparent.mean(axis=0), corrected.mean(axis=0)
        calibration = dict(steps=[], bin_method="5 equal-size groups by predicted P(≥ level), averaged across imputations")
        for j, step in enumerate(steps):
            groups = [np.array_split(np.argsort(r[:, j], kind="stable"), 5) for r in step_risks]
            bins = [dict(predicted=float(np.mean([r[g[b], j].mean() for r, g in zip(step_risks, groups)])),
                         observed=float(np.mean([(y[g[b]] >= j + 1).mean() for g in groups])), n=len(groups[0][b]))
                    for b in range(5)]
            s, i = 1 + (J - 1) + j, 1 + 2 * (J - 1) + j
            calibration["steps"].append(dict(level=step, bins=bins, slope_apparent=float(app[s]),
                                             slope_corrected=float(corr[s]), intercept_apparent=float(app[i]),
                                             intercept_corrected=float(corr[i])))
        decision = dict(steps=[])                  # net benefit of acting on P(≥ level), apparent, per step
        for j, step in enumerate(steps):
            curves = [ModelValidation._net_benefit_data((y >= j + 1).astype(float), r[:, j]) for r in step_risks]
            decision["steps"].append(dict(curves[0], level=step,
                                          model=np.mean([c["model"] for c in curves], axis=0).tolist()))
        if failed:
            warnings.warn(f"{len(failed)} of {n_bootstrap} draws excluded from all imputations; see failed_bootstraps.",
                          stacklevel=2)
        result = dict(method="MI_boot ordinal: mean performance across saved imputations", imputations=len(frames),
                      estimator="ordinal", bootstrap_resamples=n_bootstrap, successful_bootstraps=len(ids),
                      failed_bootstraps=failed, resample_ids=ids, resample_aucs=rescored, resample_train_aucs=refitted,
                      levels=[str(v) for v in levels],
                      # Same shifted fixed-model interval as the binary AUC (see validate_imputed_frames).
                      c_index_ci_corrected=(np.percentile(
                          [np.mean([ModelValidation._c_index(y[draws[i]], e[draws[i]]) for e in etas]) for i in ids],
                          [2.5, 97.5]) - (app[0] - corr[0])).tolist(),
                      # Full specification on the validation design: logit P(target ≤ j) = cut_j − Σ coef·x.
                      coefficients=dict(zip(design_cols, np.mean(betas, axis=0).tolist())),
                      cut_points=np.mean(cut_points, axis=0).tolist(),
                      metrics=[dict(metric=name, apparent=float(app[j]), optimism_corrected=float(corr[j]))
                               for j, name in enumerate(names)],
                      calibration=calibration, decision_curve=decision,
                      roc_curves=dict(steps=[dict(level=str(levels[j]), curves=[
                          dict(zip(("fpr", "tpr"), (v.tolist() for v in roc_curve((y >= j).astype(int), e)[:2])))
                          for e in etas]) for j in range(1, J)]),
                      _predictions=[e.tolist() for e in etas])
        if selection_k is not None:
            result.update(selection_counts=counts, selection_resamples=selection_resamples)
        return result

    @staticmethod
    def validate_ordinal_variants(frames, schema, variants, *, n_bootstrap=None,
                                  vif_threshold=YlivertainenInferenceMultivariate.MODEL_VIF_MAX):
        """``validate_ordinal_frames`` for each variant, on the same complete-case design as the ordinal fit."""
        if n_bootstrap is None:
            n_bootstrap = 1000
        results = {}
        for variant in variants:
            target = variant.target
            spec = schema.get(target)
            levels = YlivertainenInferenceMultivariate._ordinal_levels(frames[0][target], spec)
            prepared, columns = [], None
            for frame in frames:
                coded = frame.copy()
                coded[target] = YlivertainenInferenceMultivariate._ordinal_codes(frame[target], spec)
                model, cols = ModelValidation.build_complete_case_frame(coded, schema, variant.predictors, target,
                                                                        vif_threshold=vif_threshold)
                if columns is not None and cols != columns:
                    raise ValueError("Validation design differs across imputations after VIF pruning.")
                columns = cols
                prepared.append(model)
            result = ModelValidation.validate_ordinal_frames(prepared, target, columns, levels=levels,
                                                             n_bootstrap=n_bootstrap)
            result = {k: v for k, v in result.items() if not k.startswith("_")}
            counts = prepared[0][target].value_counts()
            result.update(n=len(prepared[0]), events=int(counts.min()))
            results[f"{target}/{variant.model_id}"] = result
        return results

    @staticmethod
    def validate_model_variants(frames, schema, variants, *, n_bootstrap=None,
                                vif_threshold=YlivertainenInferenceMultivariate.MODEL_VIF_MAX, selection_candidates=None,
                                selected_model_ids=None, estimator="ml", temporal_split=None):
        """Validate fitted variants directly, without exporting a prediction tool.

        ``temporal_split`` (column, first later value) adds a temporal validation (``temporal_validation``).

        Every variant goes through ``validate_imputed_frames``, one completed dataset or many.
        Returned values contain full-precision metrics, not patient predictions.
        """
        if n_bootstrap is None:
            raise ValueError("Set the number of bootstrap resamples (the 🎛️ run-settings cell).")
        results = {}
        for variant in variants:
            selected = bool(selected_model_ids and variant.model_id in selected_model_ids
                            and selection_candidates)
            prepared, columns = ModelValidation.prepare_imputed_validation(
                frames, schema, variant.predictors, variant.target,
                candidates=selection_candidates if selected else None, vif_threshold=vif_threshold)
            candidates = ([c for c in selection_candidates if all(c in f for f in prepared)]
                          if selected else None)
            validation = ModelValidation.validate_imputed_frames(prepared, variant.target, columns,
                n_bootstrap=n_bootstrap, candidates=candidates,
                selection_k=len(columns) if selected else None, estimator=estimator)
            validation = {k: v for k, v in validation.items() if not k.startswith('_')}
            validation.update(n=len(prepared[0]), events=int(prepared[0][variant.target].sum()))
            if temporal_split:
                validation["temporal"] = ModelValidation.temporal_validation(frames, prepared, columns, variant.target,
                    temporal_split, candidates=candidates, k=len(columns) if selected else None)
            results[f'{variant.target}/{variant.model_id}'] = validation
        return results

    @staticmethod
    def wilson_ci(k, n, *, alpha: float = 0.05):
        """Wilson score interval for a binomial proportion (scalar or array); nan where n = 0.

        The one Wilson interval of the pipeline (EDA, cut-point): statsmodels'
        ``proportion_confint(method="wilson")``, clipped to [0, 1] (at k = n it can land a
        rounding error above 1). Preferred over the Wald interval: it stays inside [0, 1] and
        behaves at small denominators.
        """
        from statsmodels.stats.proportion import proportion_confint

        k_a = np.asarray(k, dtype=float)
        n_a = np.asarray(n, dtype=float)
        lo, hi = proportion_confint(k_a, np.where(n_a > 0, n_a, 1.0), alpha=alpha, method="wilson")
        lo = np.where(n_a > 0, np.clip(lo, 0.0, 1.0), np.nan)
        hi = np.where(n_a > 0, np.clip(hi, 0.0, 1.0), np.nan)
        if np.ndim(k) == 0 and np.ndim(n) == 0:
            return float(lo), float(hi)
        return lo, hi

    @staticmethod
    def likelihood_ratios(tp, fp, fn, tn, *, alpha: float = 0.05) -> dict:
        """LR+ and LR− of a 2×2 with Katz log-scale intervals; the one rule for EDA and cut-point.

        ``LR+ = sensitivity / (1 − specificity)``: an LR+ of 10 means a positive sign makes the
        outcome ten times more likely. ``LR− = (1 − sensitivity) / specificity``: what a negative
        sign is worth. A ratio that a zero cell makes infinite or zero, or that has no data behind
        it, is blank: any number would come from a correction, not from the patients.
        """
        import math

        z = float(norm.ppf(1 - alpha / 2))
        tp, fp, fn, tn = (int(tp), int(fp), int(fn), int(tn))
        out = {"lr_pos": np.nan, "lr_pos_lo": np.nan, "lr_pos_hi": np.nan,
               "lr_neg": np.nan, "lr_neg_lo": np.nan, "lr_neg_hi": np.nan}
        if tp > 0 and fp > 0:
            lr = (tp / (tp + fn)) / (fp / (fp + tn))
            se = math.sqrt(1.0 / tp - 1.0 / (tp + fn) + 1.0 / fp - 1.0 / (fp + tn))
            out.update(lr_pos=float(lr), lr_pos_lo=float(math.exp(math.log(lr) - z * se)),
                       lr_pos_hi=float(math.exp(math.log(lr) + z * se)))
        if fn > 0 and tn > 0:
            lr = (fn / (tp + fn)) / (tn / (fp + tn))
            se = math.sqrt(1.0 / fn - 1.0 / (tp + fn) + 1.0 / tn - 1.0 / (fp + tn))
            out.update(lr_neg=float(lr), lr_neg_lo=float(math.exp(math.log(lr) - z * se)),
                       lr_neg_hi=float(math.exp(math.log(lr) + z * se)))
        return out

    @staticmethod
    def accuracy_2x2(tp, fp, fn, tn, *, alpha: float = 0.05) -> dict:
        """Every 2×2 measure of the pipeline (EDA and cut-point): Se, Sp, PPV, NPV with Wilson
        intervals, LR+ and LR− with Katz intervals, and the OR with a Woolf interval.

        A zero cell makes the OR 0 or infinite, so OR and both LRs are blank; Se, Sp, PPV and NPV stay.
        """
        tp, fp, fn, tn = (int(tp), int(fp), int(fn), int(tn))
        out = {}
        for name, k, n in (("sensitivity", tp, tp + fn), ("specificity", tn, fp + tn),
                           ("ppv", tp, tp + fp), ("npv", tn, fn + tn)):
            lo, hi = ModelValidation.wilson_ci(k, n, alpha=alpha)
            out.update({name: float(k / n) if n else np.nan, f"{name}_lo": float(lo), f"{name}_hi": float(hi)})
        out.update(ModelValidation.likelihood_ratios(tp, fp, fn, tn, alpha=alpha))
        out.update({"or": np.nan, "or_lo": np.nan, "or_hi": np.nan})
        if min(tp, fp, fn, tn) > 0:
            z = float(norm.ppf(1 - alpha / 2))
            log_or = np.log(tp * tn / (fp * fn))
            se = np.sqrt(1 / tp + 1 / fp + 1 / fn + 1 / tn)
            out.update({"or": float(np.exp(log_or)), "or_lo": float(np.exp(log_or - z * se)),
                        "or_hi": float(np.exp(log_or + z * se))})
        else:
            out.update({k: np.nan for k in ("lr_pos", "lr_pos_lo", "lr_pos_hi", "lr_neg", "lr_neg_lo", "lr_neg_hi")})
        return out


class VariableSelection:
    """Pick the k best predictors by discrimination, with two guards.

    ``top_1_variable`` and ``top_6_variables`` are chosen from the same cohort they
    are then fitted on. That is defensible only if the rule is written down, applied
    mechanically, and auditable — which is what this module is.

    Ranking is by *discrimination*, ``max(auc, 1 - auc)``, not raw AUC. A protective
    predictor scores below 0.5 by construction: ADC is 0.370 in this cohort, which
    is 0.630 the other way round and the second-strongest variable available.
    Ranking on raw AUC would silently discard every protective finding.

    The steps, in order (every imputation counts):

    1. **Ranking** by mean discrimination across the imputations.
    2. **Walk down the ranking.** A candidate correlated above ``rho_max`` with
       something already picked is skipped; so is one that pushes any VIF of the
       picked set above ``SELECTION_VIF_MAX`` in an imputation (an overlap no single
       pair shows). The next candidate that clears is taken. Six variables chosen on
       discrimination alone can be four size measurements in different costumes.
    3. **Stop at k.** ``top_1_variable`` is therefore always the strongest candidate.

    Derived cut-points never compete: they are left out upstream in models.py
    (commented out, or ``skip_eda_and_selection=True``). The continuous parent
    carries more information, and a threshold stacks its own optimism on the model's.

    Every skip is recorded with its reason. A selection nobody can see is a
    selection nobody can check.

    A candidate that cannot be coerced to a single numeric vector — a categorical
    column such as ``location`` or ``sex`` — is set aside before ranking even
    starts, rather than crashing the whole selection. This is a real modelling
    limit, not just a type mismatch: a multi-level nominal variable has no single
    AUC to rank on, and giving it one would mean one-hot encoding it first, which is
    out of scope here. It still gets its own audit row, because a reader who knows
    the column exists should be able to see why it never competed, not just that it
    is absent from the results.
    """

    # Maximum VIF in the selection pool.
    SELECTION_VIF_MAX: float = 5.0
    # How many predictors the top-k model takes, and the pairwise rho limit between picks.
    SELECTION_K: int = 6
    SELECTION_RHO_MAX: float = 0.8



    class _NotNumeric(Exception):
        """Internal signal: a candidate column could not be coerced to float.

        Caught by ``select_variables_imputed``, which leaves the column out of the
        ranking and writes an audit row saying why.
        """

    @staticmethod
    def score(y, x) -> float:
        """AUC for a yes/no outcome (0/1); the ordinal C-index for an ordered one coded 0, 1, 2 …"""
        y = np.asarray(y)
        return ModelValidation._c_index(y, x) if y.max() > 1 else DeLong.roc_auc(y, x)

    @staticmethod
    def discrimination(auc: float) -> float:
        """How well a variable separates, regardless of direction."""
        return float(max(auc, 1.0 - auc))

    @staticmethod
    def _max_rho(vecs_a, vecs_b) -> float:
        """Largest |Spearman ρ| between two columns over the imputations (identical pairs counted once)."""
        unique = {}
        for a, b in zip(vecs_a, vecs_b):
            unique.setdefault((a.tobytes(), b.tobytes()), (a, b))
        return max(abs(float(pd.Series(a).corr(pd.Series(b), method='spearman'))) for a, b in unique.values())

    @staticmethod
    def _max_vif(columns, limit) -> float:
        """Largest VIF among ``columns`` (each a list of per-imputation vectors) over the imputations."""
        matrices = {}
        for j in range(len(columns[0])):
            X = np.column_stack([column[j] for column in columns])
            matrices.setdefault(X.tobytes(), X)
        worst = max(float(np.max(np.where(np.isfinite(b), b, np.inf)))
                    for b in (VariableSelection._vif_batch(X, limit) for X in matrices.values()))
        return worst

    @staticmethod
    def selection_reasons(frames, y, candidates, picked, *, k, rho_max=None, vif_max=None) -> pd.DataFrame:
        """Why each unpicked candidate is out, as the selection walk saw it.

        Replays the walk: a candidate it reached names the check that stopped it (ρ with an
        earlier pick, else VIF with the picks so far). One ranked below the k-th pick was never
        reached; it says so, plus any ρ clash with a final pick. Only the limit is named, never
        the value. ``picked`` comes from ``select_variables_imputed`` on the same data.
        """
        limit = VariableSelection.SELECTION_VIF_MAX if vif_max is None else vif_max
        rho_max = VariableSelection.SELECTION_RHO_MAX if rho_max is None else rho_max
        summary = VariableSelection.candidate_auc_summary(frames, y, candidates).set_index("variable")
        usable = list(summary.index[summary["auc_mean"].notna()])
        ranked = sorted(usable, key=lambda c: (-summary.loc[c, "discrimination_mean"], c))
        rank = {c: i + 1 for i, c in enumerate(ranked)}
        cut = rank[picked[-1]] if len(picked) == k else None
        vectors = {c: [VariableSelection._column_vector(f, c) for f in frames] for c in usable}

        def clashes(col, picks):
            return [o for o in picks if VariableSelection._max_rho(vectors[col], vectors[o]) > rho_max]

        rows = []
        for col in summary.index:
            if col not in vectors:
                rows.append(dict(variable=col, rank=np.nan, exclusion_reason="not usable in every imputation"))
                continue
            if col in picked:
                rows.append(dict(variable=col, rank=rank[col], exclusion_reason=""))
                continue
            if cut is not None and rank[col] > cut:
                reason = f"not reached ({k} picked)"
                if found := clashes(col, picked):
                    reason += "; also " + ", ".join(f"ρ >{rho_max:g} with {o}" for o in found)
            elif found := clashes(col, [o for o in picked if rank[o] < rank[col]])[:1]:
                reason = f"skipped: ρ >{rho_max:g} with {found[0]}"
            else:
                reason = f"skipped: VIF >{limit:g}"
            rows.append(dict(variable=col, rank=rank[col], exclusion_reason=reason))
        return pd.DataFrame(rows, columns=["variable", "rank", "exclusion_reason"])

    @staticmethod
    def candidate_auc_summary(frames, y, candidates) -> pd.DataFrame:
        """Each candidate's AUC and discrimination: mean, min and max over the imputations.

        Blank for a candidate that is not numeric with two distinct values in every imputation.
        """
        y = np.asarray(y)
        rows = []
        for col in dict.fromkeys(candidates):
            try:
                vecs = [VariableSelection._column_vector(f, col) for f in frames]
                usable = all(np.isfinite(v).all() and not VariableSelection._fewer_than_two_distinct(v) for v in vecs)
            except (KeyError, VariableSelection._NotNumeric):
                usable = False
            aucs = np.array([VariableSelection.score(y, v) for v in vecs] if usable else [np.nan])
            disc = np.array([VariableSelection.discrimination(a) for a in aucs])
            rows.append(dict(variable=col,
                             auc_mean=float(aucs.mean()), auc_min=float(aucs.min()), auc_max=float(aucs.max()),
                             discrimination_mean=float(disc.mean()), discrimination_min=float(disc.min()),
                             discrimination_max=float(disc.max())))
        return pd.DataFrame(rows, columns=["variable", "auc_mean", "auc_min", "auc_max",
                                           "discrimination_mean", "discrimination_min", "discrimination_max"])

    @staticmethod
    def _column_vector(df: pd.DataFrame, col: str) -> np.ndarray:
        # No log1p here, even for columns models.py declares log_transform=True. The
        # consumers are the AUC ranking, the Spearman collinearity guard and the VIF
        # guard, and selection frames are already on the model scale
        # (``_selection_frame`` calls ``_build_design``, which log1p's and z-scores).
        # Re-applying log1p to an already mean-centred column would clip every
        # below-mean patient's negative z-score to a tied 0.0 — silently corrupting
        # the ranking for roughly half the cohort. Return the column exactly as given.
        try:
            x = df[col].astype(float).to_numpy()
        except (TypeError, ValueError) as exc:
            raise VariableSelection._NotNumeric(col) from exc
        return x

    @staticmethod
    def _fewer_than_two_distinct(x: np.ndarray) -> bool:
        """``np.unique(x).size < 2`` without building the unique array.

        np.unique sorts the whole column; inside a bootstrap this ran once per
        candidate per resample and cost more than the AUC it guards. NaN is
        treated the way np.unique treats it — every NaN collapses to one value.
        """
        if x.size < 2:
            return True
        first = x[0]
        if first != first:                      # NaN
            return bool(np.isnan(x).all())
        return bool((x == first).all())



    # Store summaries, not patient matrices. Shared by k=1 and k=6 on the same draw.
    _IMPUTED_SELECTION_CACHE = OrderedDict()
    _IMPUTED_SELECTION_CACHE_SIZE = 2048

    @staticmethod
    def clear_imputed_selection_cache():
        VariableSelection._IMPUTED_SELECTION_CACHE.clear()

    @staticmethod
    def _vif_batch(values, limit):
        """All VIFs from the inverse correlation matrix, with guarded OLS fallback."""
        values = np.asarray(values, dtype=float)
        centered = values - values.mean(axis=0)
        norms = np.sqrt(np.sum(centered * centered, axis=0))
        if np.all(norms > 0):
            z = centered / norms
            correlation = z.T @ z
            try:
                if np.linalg.cond(correlation) < 1e8:
                    result = np.diag(np.linalg.inv(correlation)).copy()
                    if (np.isfinite(result).all() and np.all(result >= 1 - 1e-10)
                            and not np.any(np.isclose(result, limit, rtol=1e-8, atol=1e-10))):
                        return result
            except np.linalg.LinAlgError:
                pass
        full = np.column_stack([np.ones(len(values)), values])
        result = np.array([variance_inflation_factor(full, i) for i in range(1, full.shape[1])])
        result[result >= 1e12] = np.inf  # statsmodels >=0.15 clips R² below 1, so exact collinearity gives ~1e15
        return result

    @staticmethod
    def select_variables_imputed(frames, y, candidates, *, k, rho_max=None, vif_max=None):
        """One shared list: mean discrimination, with collinearity guards in every draw.

        Cache screening/ranking independently of k; keep every imputation's weight.
        """
        frames = list(frames)
        if not frames:
            raise ValueError('No imputed datasets for predictor selection.')
        if any(not f.index.equals(frames[0].index) for f in frames):
            raise ValueError('Selection requires the same patient order across imputations.')
        y = np.asarray(y)
        if len(y) != len(frames[0]) or not (np.isfinite(y).all() and (y >= 0).all() and (y == np.round(y)).all()):
            raise ValueError('Selection requires an observed outcome coded 0/1 (or 0, 1, 2 … if ordered) for every patient.')
        if np.unique(y).size < 2:
            return [], []
        limit = VariableSelection.SELECTION_VIF_MAX if vif_max is None else vif_max
        rho_max = VariableSelection.SELECTION_RHO_MAX if rho_max is None else rho_max
        columns = list(dict.fromkeys(candidates))
        vectors, audit = {}, []
        for col in columns:
            try:
                vecs = [VariableSelection._column_vector(f, col) for f in frames]
                usable = all(np.isfinite(v).all() and not VariableSelection._fewer_than_two_distinct(v) for v in vecs)
            except (KeyError, VariableSelection._NotNumeric):
                usable = False
            if usable:
                vectors[col] = vecs
            else:
                audit.append(dict(variable=col, auc=float('nan'), discrimination=float('nan'),
                                  kept=False, reason='not usable in every imputation', imputations=len(frames)))
        key = (tuple(columns), len(frames), y.astype(np.int8).tobytes(),
               tuple((c, tuple(hashlib.sha256(v.tobytes()).digest()
               for v in vectors[c])) for c in columns if c in vectors))
        state = VariableSelection._IMPUTED_SELECTION_CACHE.get(key)
        if state is None:
            scores, auc_by_vector = {}, {}
            for c in columns:
                if c not in vectors:
                    continue
                scores[c] = []
                for v in vectors[c]:
                    identity = v.tobytes()
                    if identity not in auc_by_vector:
                        auc_by_vector[identity] = VariableSelection.score(y, v)
                    scores[c].append(auc_by_vector[identity])
            ranked = sorted(scores, key=lambda c: (-np.mean([VariableSelection.discrimination(a) for a in scores[c]]), c))
            state = dict(scores=scores, ranked=ranked, audit=audit, correlations={}, vifs={})
            VariableSelection._IMPUTED_SELECTION_CACHE[key] = state
            if len(VariableSelection._IMPUTED_SELECTION_CACHE) > VariableSelection._IMPUTED_SELECTION_CACHE_SIZE:
                VariableSelection._IMPUTED_SELECTION_CACHE.popitem(last=False)
        VariableSelection._IMPUTED_SELECTION_CACHE.move_to_end(key)
        scores, ranked = state['scores'], state['ranked']
        # Strongest first; a candidate is refused when it is too correlated with a
        # pick (ρ) or makes any VIF of the picked set exceed the limit in any imputation.
        picked, ranked_audit = [], []
        for col in ranked:
            if len(picked) == k:
                break
            reason = ''
            for other in picked:
                pair = (col, other)
                if pair not in state['correlations']:
                    state['correlations'][pair] = VariableSelection._max_rho(vectors[col], vectors[other])
                rho = state['correlations'][pair]
                if rho > rho_max:
                    reason = f'max rho={rho:.2f} with {other}'
                    break
            if not reason and picked:
                trial = (*picked, col)
                if (trial, limit) not in state['vifs']:
                    state['vifs'][(trial, limit)] = VariableSelection._max_vif([vectors[c] for c in trial], limit)
                worst = state['vifs'][(trial, limit)]
                if worst > limit:
                    reason = f'max VIF={worst:.2f} with the picked set'
            if not reason:
                picked.append(col)
            ranked_audit.append(dict(variable=col, auc=float(np.mean(scores[col])),
                                    discrimination=float(np.mean([VariableSelection.discrimination(a) for a in scores[col]])),
                                    kept=not bool(reason), reason=reason, imputations=len(frames)))
        return picked, ranked_audit + copy.deepcopy(state['audit'])


class ModelScale:
    """Which measurements are analysed on a log scale, and the rescaling itself.

    The scale is declared once per study: either in the notebook's ``SCALES`` (:meth:`declare`;
    'log1p' when the column has zeros, plain 'log' when it has none) or as
    ``log_transform`` on a numeric ``PREDICTOR`` in ``library_of_stones/models.py``: False
    (original scale), True (``log1p``) or ``'log'`` (plain log). Never both for one column. EDA, inference and the cut-point phase all read it through
    :meth:`log_transform`, so the same cohort can never publish two odds ratios for one
    variable on two scales.

    ``log1p`` for a volume or an index that can be legitimately zero: ``log(0)`` is undefined,
    so plain log would drop exactly the patients whose *absence* of the finding is the finding.
    Plain ``'log'`` for a strictly positive value where a percentage change has to mean one
    (ADC per 10% decrease).

    Fitted per 1 SD on the log scale; shown per ``log_step`` (2: per doubling) via :meth:`per_step`.
    """

    # Sample SD (divide by n-1), not population SD. One convention for the whole
    # pipeline, so a measurement cannot read 1.85 in one table and 1.86 in another.
    SD_DDOF = 1

    # The notebook's SCALES, resolved, as JSON in the environment so spawned validation workers read it too.
    SCALES_ENV = "YLIVERTAINEN_SCALES"

    # A measurement whose skewness is above this is suggested for the log scale (DDA ``table_scales``).
    SKEW_FOR_LOG = 1.0

    @staticmethod
    def _declared(col: str):
        from library_of_stones import models
        return next((item for item in models.EDA_PREDICTORS if item.name == str(col)), None)

    @staticmethod
    def declare(scales: dict, frame: pd.DataFrame) -> dict:
        """Set the study's scales from the notebook: ``{column: (transform, step)}``.

        transform: 'raw' (original scale, step 'sd': per SD), 'log' (plain log; the column has no zeros)
        or 'log1p' (log of 1 + the value; the column has zeros). step for a log: the change the OR is
        shown per (2.0: per doubling; 0.8: per 20% decrease). Replaces any earlier declaration and
        returns the resolved ``{column: (log, step)}``.
        """
        from library_of_stones import models
        resolved = {}
        for col, entry in scales.items():
            if not (isinstance(entry, tuple) and len(entry) == 2):
                raise ValueError(f"{col}: give (transform, step), e.g. ('raw', 'sd') or ('log', 2.0)")
            transform, step = entry
            if transform not in ('raw', 'log', 'log1p'):
                raise ValueError(f"{col}: transform must be 'raw', 'log' or 'log1p', not {transform!r}")
            if (transform == 'raw') != (step == 'sd'):
                raise ValueError(f"{col}: step 'sd' goes with 'raw'; a log takes a number (2.0 = per doubling)")
            if transform != 'raw' and not (isinstance(step, (int, float)) and np.isfinite(step) and step > 0 and step != 1):
                raise ValueError(f"{col}: the step must be a positive change other than 1")
            if col not in frame:
                raise ValueError(f"{col}: not in the data")
            if getattr(next((p for p in models.EDA_PREDICTORS if p.name == col), None), 'log_transform', None) is not None:
                raise ValueError(f"{col}: models.py already declares log_transform; declare the scale in one place")
            x = pd.to_numeric(frame[col], errors='coerce').dropna()
            if transform != 'raw' and (x < 0).any():
                raise ValueError(f"{col}: has values below zero, which have no log")
            zeros = bool((x == 0).any())
            if transform == 'log' and zeros:
                raise ValueError(f"{col}: has zeros, so use 'log1p' (log of 1 + the value)")
            if transform == 'log1p' and not zeros:
                raise ValueError(f"{col}: has no zeros, so use plain 'log'")
            resolved[col] = ({'raw': False, 'log': 'log', 'log1p': True}[transform], 2.0 if step == 'sd' else float(step))
        os.environ[ModelScale.SCALES_ENV] = json.dumps(resolved)
        return resolved

    @staticmethod
    def _notebook_scales() -> dict:
        return {k: tuple(v) for k, v in json.loads(os.environ.get(ModelScale.SCALES_ENV) or '{}').items()}

    @staticmethod
    def declared_log_transform(col: str) -> bool | str | None:
        """The declared scale of ``col`` (False, True or 'log'): the notebook's SCALES, else ``models.py``;
        None if neither declares one."""
        declared = ModelScale._notebook_scales().get(str(col))
        if declared:
            return declared[0]
        value = getattr(ModelScale._declared(col), 'log_transform', None)
        return value if isinstance(value, bool) or value == 'log' else None

    @staticmethod
    def log_transform(col: str) -> bool | str:
        """The declared log (True: log1p, 'log': plain log), else False."""
        value = ModelScale.declared_log_transform(col)
        return value if value is True or value == 'log' else False

    @staticmethod
    def log_step(col: str) -> float:
        """The change a log-scale OR is shown per: 2 (per doubling) unless ``models.py`` says otherwise."""
        declared = ModelScale._notebook_scales().get(str(col))
        return declared[1] if declared else float(getattr(ModelScale._declared(col), 'log_step', 2.0))

    @staticmethod
    def step_words(step: float) -> str:
        """'per doubling' for 2; 'per 10% decrease' for 0.9; 'per 10% increase' for 1.1."""
        if step == 2:
            return 'per doubling'
        pct = round((step - 1) * 100)
        return f"per {abs(pct)}% {'increase' if pct > 0 else 'decrease'}"

    @staticmethod
    def per_step(values, sd_log: float, step: float):
        """ORs per 1 SD on the log scale, shown per ``step``: OR ** (ln step / SD). A step below 1
        flips an interval, so a (estimate, low, high) triple comes back ordered low to high."""
        k = np.log(step) / sd_log if np.isfinite(sd_log) and sd_log > 0 else np.nan
        out = np.asarray(values, dtype=float) ** k
        if out.shape == (3,) and k < 0:
            out = out[[0, 2, 1]]
        return out

    @staticmethod
    def name(label: str, *, sd: str | None = None, step: float | None = None) -> str:
        """A measurement as every table and graph names it, its scale in brackets:
        'Max diameter (per SD = 1.75 cm)' or 'Tumor volume (cm³; log scale, per doubling)'."""
        found = re.match(r'^(.*?)\s*\(([^()]*)\)\s*$', label)
        base, unit = (found.group(1), found.group(2)) if found else (label, '')
        if step is not None:
            return f"{base} ({unit + '; ' if unit else ''}log scale, {ModelScale.step_words(step)})"
        return f"{base} (per SD = {sd}{' ' + unit if unit else ''})" if sd else f"{base} (per SD{', ' + unit if unit else ''})"

    @staticmethod
    def to_model_scale(x, log_x: bool) -> np.ndarray:
        """Apply the declared transform, without centring or scaling.

        Values of −1 or below would make ``log1p`` undefined and become NaN. Every
        measurement declared here is a volume or a ratio of volumes and cannot be
        negative (``_build_design`` refuses negative measurements before this runs).
        """
        u = np.asarray(x, dtype=float)
        if not log_x:
            return u
        if isinstance(log_x, str) and log_x == 'log':
            return np.log(np.where(u > 0.0, u, np.nan))
        return np.log1p(np.where(u > -1.0, u, np.nan))

    @staticmethod
    def z_params(x, log_x: bool) -> tuple[float, float]:
        """Mean and SD on the modelling scale, ignoring missing values.

        Returned separately because the multivariable model has to store them: a
        model validation converts raw measurements into model units with them,
        and for a logged measurement that conversion has to log first.
        """
        u = ModelScale.to_model_scale(x, log_x)
        if not np.any(np.isfinite(u)):
            return float("nan"), float("nan")
        return float(np.nanmean(u)), float(np.nanstd(u, ddof=ModelScale.SD_DDOF))

    @staticmethod
    def standardise(x, log_x: bool) -> np.ndarray:
        """Centre and scale so one unit is one SD, log-transforming where declared."""
        u = ModelScale.to_model_scale(x, log_x)
        mu, sd = ModelScale.z_params(x, log_x)
        if not np.isfinite(sd) or sd <= 0:
            return np.zeros_like(u)
        return (u - mu) / sd


class RileySampleSize:
    """Minimum sample size for a binary-outcome prediction model (Riley et al. BMJ 2020), as R ``pmsampsize``.

    Three criteria, each a sample size; the largest wins: (1) expected uniform shrinkage ≥ 0.9,
    (2) optimism in Nagelkerke R² ≤ 0.05, (3) the overall risk estimated within ± 0.05. The anticipated
    Cox–Snell R² comes from an anticipated C-statistic (Riley et al. 2021): pmsampsize simulates a
    million patients; this computes the same quantity exactly, then rounds it to 4 decimals as pmsampsize does.
    Replaces the events-per-variable rule.
    """

    SHRINKAGE = 0.9

    @staticmethod
    def r2_from_c(c: float, prevalence: float) -> float:
        """Cox–Snell R² of a logistic model with C-statistic ``c``: the binormal model pmsampsize simulates
        (linear predictor N(0, 1) in one group, N(√2·Φ⁻¹(c), 1) in the other), solved exactly."""
        from scipy.integrate import quad
        from scipy.special import expit
        from scipy.stats import norm
        mu, phi = np.sqrt(2) * norm.ppf(c), prevalence
        def entropy(q):
            return -(q * np.log(q) + (1 - q) * np.log1p(-q)) if 0 < q < 1 else 0.0
        def conditional(x):   # H(Y | LP = x) times the mixture density of LP
            density = phi * norm.pdf(x, mu) + (1 - phi) * norm.pdf(x)
            return entropy(expit(np.log(phi / (1 - phi)) + mu * x - mu * mu / 2)) * density
        info = entropy(phi) - quad(conditional, -12, 12 + mu, limit=200)[0]
        return round(float(1 - np.exp(-2 * info)), 4)

    @staticmethod
    def required(parameters: int, prevalence: float, r2: float, shrinkage: float = SHRINKAGE) -> dict:
        """The three criteria's sample sizes for ``parameters`` predictor parameters, and the largest (``n``)."""
        n1 = int(np.ceil(parameters / ((shrinkage - 1) * np.log(1 - r2 / shrinkage))))
        max_r2 = 1 - np.exp(2 * (prevalence * np.log(prevalence) + (1 - prevalence) * np.log(1 - prevalence)))
        small = r2 / (r2 + 0.05 * max_r2)
        n2 = int(np.ceil(parameters / ((small - 1) * np.log(1 - r2 / small))))
        n3 = int(np.ceil((1.96 / 0.05) ** 2 * prevalence * (1 - prevalence)))
        n = max(n1, n2, n3)
        return {"n_shrinkage": n1, "n_optimism": n2, "n_intercept": n3, "n": n, "events": n * prevalence,
                "r2_cs": r2, "max_r2_cs": float(max_r2), "shrinkage": max(shrinkage, small)}

    @staticmethod
    def max_parameters(n: int, prevalence: float, c: float) -> int:
        """The most predictor parameters ``n`` patients support at this prevalence and anticipated C (0: none)."""
        r2 = RileySampleSize.r2_from_c(c, prevalence)
        p = 0
        while RileySampleSize.required(p + 1, prevalence, r2)["n"] <= n:
            p += 1
        return p

    @staticmethod
    def flow(n: int, events: int, c: float) -> dict:
        """What the flowchart shows: each rule's price in patients per parameter (rule 3 is a fixed floor), the
        share of the explainable the anticipated C promises, and per row (the maximum and one more; 1 when none
        fits) every rule's required n and the rule that decides."""
        prevalence = events / n
        r2 = RileySampleSize.r2_from_c(c, prevalence)
        p = RileySampleSize.max_parameters(n, prevalence, c)
        rows = []
        for k in ([p, p + 1] if p else [1]):
            r = RileySampleSize.required(k, prevalence, r2)
            need = {"shrinkage": r["n_shrinkage"], "optimism": r["n_optimism"], "intercept": r["n_intercept"]}
            rows.append(dict(parameters=k, n=r["n"], decides=max(need, key=need.get), **need))
        r = RileySampleSize.required(1, prevalence, r2)
        price = lambda s: 1 / ((s - 1) * np.log(1 - r2 / s))   # patients per parameter at shrinkage s
        return dict(n=n, events=events, prevalence=prevalence, c=c, r2=r2, max_parameters=p,
                    explained_share=r2 / r["max_r2_cs"], floor=r["n_intercept"], rows=rows,
                    per_parameter={"shrinkage": price(RileySampleSize.SHRINKAGE),
                                   "optimism": price(r2 / (r2 + 0.05 * r["max_r2_cs"]))})

    @staticmethod
    def table(n: int, events: int, c: float, parameters: int | None = None) -> pd.DataFrame:
        """pmsampsize's results table for ``parameters`` (default: the most this cohort supports)."""
        prevalence = events / n
        p = RileySampleSize.max_parameters(n, prevalence, c) if parameters is None else parameters
        r = RileySampleSize.required(max(p, 1), prevalence, RileySampleSize.r2_from_c(c, prevalence))
        sizes = [r["n_shrinkage"], r["n_optimism"], r["n_intercept"], r["n"]]
        return pd.DataFrame({"Required n": sizes, "Events": [round(s * prevalence, 1) for s in sizes],
                             "Parameters": p, "Anticipated C": c, "Cox–Snell R²": r["r2_cs"],
                             "Max R²": round(r["max_r2_cs"], 3), "Available n": n},
                            index=["Shrinkage ≥ 0.9", "Optimism in R² ≤ 0.05", "Overall risk ± 0.05", "Final"])


class DeLong:
    """The one place that turns a score into an AUC and a 95% interval.

    Two phases publish the same univariate AUC for the same five measurements — the
    EDA screening table and the cut-point vs-continuous table. While each computed
    its own interval the reader got max diameter as 0.67 (0.62–0.74) in one and
    0.67 (0.61–0.73) in the other, with nothing in either naming the method.
    Both were arithmetically defensible, which is why nothing caught it. The
    estimator is now declared once, here, and both phases read it — the same
    arrangement ``ModelScale`` uses for the log scale.

    **DeLong**, computed exactly rather than by resampling. Resampling an AUC gives
    a slightly different answer every run: the 400-draw percentile bootstrap this
    replaced moved max diameter's lower bound between 0.61 and 0.62 on the random
    seed alone, and only converged on the DeLong interval past ~20 000 draws.
    DeLong is a closed formula, so the same data always yields the same interval,
    and it produces the pieces needed to compare two AUCs measured on the same
    patients — which is what the cut-point vs-continuous comparison does with them.

    *The interval is built on the logit scale.* An AUC near 0.5 with a wide interval
    can otherwise be reported as reaching above 1.0, which is not a possible value.
    Working on the log-odds scale and transforming back keeps both ends inside
    [0, 1] without distorting the middle.

    Orientation is the one thing this module does not decide. The cut-point phase
    declares a direction per measurement and passes it in; the EDA screen runs over
    whatever the associations table holds and has no such declaration to read, so it
    calls :func:`auc_ci_auto` and takes the orientation from the data.
    """

    # Scores closer than this (relative) are one tied value; see _midrank.
    TIE_TOLERANCE = 1e-12

    class AucError(Exception):
        """The AUC cannot be computed from what was passed in."""


    class DelongResult(NamedTuple):
        """An AUC, its variance, and the per-patient pieces that variance is made of.

        ``v_pos`` and ``v_neg`` are kept because comparing two AUCs on the same
        patients needs their covariance, and that is built from these.
        """

        auc: float
        var: float
        v_pos: np.ndarray
        v_neg: np.ndarray
        n_pos: int
        n_neg: int

    @staticmethod
    def oriented_score(x: np.ndarray, direction: str) -> np.ndarray:
        """Flip the measurement so that larger always means more suspicious."""
        x = np.asarray(x, dtype=float)
        return -x if direction == "lower" else x

    @staticmethod
    def _midrank(x: np.ndarray) -> np.ndarray:
        """Ranks with ties sharing their average — the tie handling DeLong needs.

        Many patients can share a value exactly (a volume of 0.0 above all), and
        breaking those ties arbitrarily would understate the variance. Values within
        ``TIE_TOLERANCE`` (relative, at least absolute below 1) count as equal: a model
        gives identical patients the same risk, but the stored copies can differ in the
        last digit, which would otherwise break the tie by row position.
        """
        order = np.argsort(x, kind="mergesort")
        ordered = x[order]
        n = ordered.size
        gap = np.diff(ordered) > DeLong.TIE_TOLERANCE * np.maximum(1.0, np.abs(ordered[1:]))
        starts = np.flatnonzero(np.r_[True, gap])
        bounds = np.r_[starts, n]
        # Average rank shared by each run of equal values, 1-based.
        group_rank = (bounds[:-1] + bounds[1:] + 1) / 2.0
        ranks = np.empty(n, dtype=float)
        ranks[order] = np.repeat(group_rank, np.diff(bounds))
        return ranks

    @staticmethod
    def fast_delong(y: np.ndarray, score: np.ndarray) -> DeLong.DelongResult:
        """AUC and its variance by the Sun & Xu (2014) closed form.

        ``y`` is 1 for high grade, 0 for low grade; ``score`` is already oriented so
        that larger means more suspicious.
        """
        y = np.asarray(y).astype(int)
        score = np.asarray(score, dtype=float)
        if len(y) != len(score):
            raise DeLong.AucError("Outcome and score have different lengths.")
        if np.isnan(score).any():
            raise DeLong.AucError("Score contains missing values — subset before scoring.")

        pos, neg = score[y == 1], score[y == 0]
        m, n = len(pos), len(neg)
        if m == 0 or n == 0:
            raise DeLong.AucError(
                f"Need both grades to compute an AUC — got {m} high, {n} low.")

        t_pos = DeLong._midrank(pos)
        t_neg = DeLong._midrank(neg)
        t_all = DeLong._midrank(np.concatenate([pos, neg]))
        auc = (t_all[:m].sum() / m - (m + 1) / 2) / n

        v_pos = (t_all[:m] - t_pos) / n
        v_neg = 1.0 - (t_all[m:] - t_neg) / m
        var = (v_pos.var(ddof=1) / m if m > 1 else 0.0) + \
              (v_neg.var(ddof=1) / n if n > 1 else 0.0)
        return DeLong.DelongResult(float(auc), float(var), v_pos, v_neg, m, n)

    @staticmethod
    def logit_ci(auc: float, var: float, *, alpha: float = 0.05
                 ) -> tuple[float, float]:
        """DeLong interval carried through the log-odds scale and back.

        ``Var(logit AUC) = Var(AUC) / [AUC·(1−AUC)]²`` — the variance is transformed
        too, not just the estimate. Transforming only the point estimate is a common
        slip and produces an interval that is not the one it claims to be.
        """
        if not np.isfinite(auc) or not np.isfinite(var) or var < 0:
            return float("nan"), float("nan")
        if auc <= 0 or auc >= 1 or var == 0:
            return float(auc), float(auc)
        z = float(norm.ppf(1 - alpha / 2))
        eta = np.log(auc / (1 - auc))
        se_eta = np.sqrt(var) / (auc * (1 - auc))
        lo, hi = eta - z * se_eta, eta + z * se_eta
        return float(1 / (1 + np.exp(-lo))), float(1 / (1 + np.exp(-hi)))

    @staticmethod
    def auc_with_ci(y: np.ndarray, x: np.ndarray, direction: str, *,
                    alpha: float = 0.05) -> dict[str, float]:
        """AUC, its 95% interval, and the counts it rests on."""
        result = DeLong.fast_delong(y, DeLong.oriented_score(x, direction))
        lo, hi = DeLong.logit_ci(result.auc, result.var, alpha=alpha)
        return {
            "auc": result.auc,
            "auc_lo": lo,
            "auc_hi": hi,
            "n": result.n_pos + result.n_neg,
            "n_high": result.n_pos,
            "n_low": result.n_neg,
            "auc_var": result.var,
        }

    @staticmethod
    def auc_ci_auto(y: np.ndarray, scores: np.ndarray, *, alpha: float = 0.05
                    ) -> tuple[float, float, float]:
        """AUC and DeLong interval when no direction has been declared.

        The EDA screening table runs over every predictor in the
        associations screen, not only the five measurements the cut-point phase
        declares a direction for, so the orientation has to come from the data:
        an AUC below 0.5 is reported as 1 − AUC. That floors an uninformative
        predictor at 0.50, which is acceptable in a screen where the sign is read
        off the odds ratio in the next column and never acceptable as a published
        claim of separation — which is why :func:`auc_with_ci`, the one the
        cut-point phase publishes through, takes the direction as an argument.

        Flipping the estimate leaves the variance alone: negating the score negates
        ``v_pos``/``v_neg`` about their means, so ``Var(AUC)`` is unchanged and the
        logit interval simply mirrors about 0.5.

        Missing values are dropped pairwise. Returns three NaNs when fewer than five
        patients or only one grade survive, where an AUC means nothing.
        """
        y = np.asarray(y, dtype=float)
        scores = np.asarray(scores, dtype=float)
        mask = np.isfinite(y) & np.isfinite(scores)
        y, scores = y[mask], scores[mask]
        if len(y) < 5 or len(np.unique(y)) < 2:
            return float("nan"), float("nan"), float("nan")
        result = DeLong.fast_delong(y, scores)
        auc = result.auc if result.auc >= 0.5 else 1.0 - result.auc
        lo, hi = DeLong.logit_ci(auc, result.var, alpha=alpha)
        return float(auc), lo, hi

    @staticmethod
    def delong_compare(y: np.ndarray, score_a: np.ndarray, score_b: np.ndarray, *,
                       alpha: float = 0.05) -> dict[str, float]:
        """Compare two AUCs measured on the *same* patients.

        Two scores on one cohort are not independent — a patient who is easy to
        classify is easy for both. Comparing their intervals by eye, or with a test
        that assumes independence, overstates how different they are. DeLong uses
        the per-patient pieces from each score to work out how much they agree, and
        subtracts that shared agreement from the variance of the difference.

        Both scores must already be oriented so larger means more suspicious.
        """
        y = np.asarray(y).astype(int)
        a = DeLong.fast_delong(y, np.asarray(score_a, dtype=float))
        b = DeLong.fast_delong(y, np.asarray(score_b, dtype=float))
        m, n = a.n_pos, a.n_neg

        def _cov(u: np.ndarray, v: np.ndarray) -> float:
            return float(np.cov(u, v, ddof=1)[0, 1]) if u.size > 1 else 0.0

        var = ((a.v_pos.var(ddof=1) - 2 * _cov(a.v_pos, b.v_pos)
                + b.v_pos.var(ddof=1)) / m if m > 1 else 0.0) + \
              ((a.v_neg.var(ddof=1) - 2 * _cov(a.v_neg, b.v_neg)
                + b.v_neg.var(ddof=1)) / n if n > 1 else 0.0)
        diff = a.auc - b.auc
        # Not ``var <= 0``: two identical scores leave a variance of order 1e-19
        # rather than exactly zero, which would otherwise be reported as an interval
        # a billionth of a point wide instead of no interval at all. AUC variances
        # in this phase are of order 1e-4, so this floor cannot swallow a real one.
        if not np.isfinite(var) or var <= 1e-16:
            return {"auc_a": a.auc, "auc_b": b.auc, "difference": float(diff),
                    "difference_lo": float(diff), "difference_hi": float(diff),
                    "z": np.nan, "p": np.nan}
        z = float(norm.ppf(1 - alpha / 2))
        se = float(np.sqrt(var))
        stat = diff / se
        return {"auc_a": a.auc, "auc_b": b.auc, "difference": float(diff),
                "difference_lo": float(diff - z * se),
                "difference_hi": float(diff + z * se),
                "z": stat, "p": float(2 * norm.sf(abs(stat)))}

    @staticmethod
    def roc_auc(y_true, y_score) -> float:
        """ROC AUC for a binary label, via the Mann-Whitney statistic.

        Equivalent to ``sklearn.metrics.roc_auc_score`` — tied scores take the
        mid-rank, which is exactly the half-credit the trapezoidal ROC gives them —
        but without sklearn's per-call input validation. That validation dominates
        the cost inside a bootstrap loop, where this is called thousands of times
        on arrays that are already clean.

        Returns NaN when one class is absent, where AUC is undefined.
        """
        y_true = np.asarray(y_true)
        y_score = np.asarray(y_score, dtype=float)
        ranks = DeLong._midrank(y_score)
        n = ranks.size

        pos = y_true == 1
        n_pos = int(pos.sum())
        n_neg = n - n_pos
        if n_pos == 0 or n_neg == 0:
            return float("nan")
        return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))



#🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧


def resolve_inferential_variants(
    df: pd.DataFrame,
    literature: list,
    experimental: list | None = None,
) -> list[YlivertainenInferenceMultivariate.InferentialModelVariant]:
    """Keep only targets present in ``df``; a predictor missing from ``df`` is an error.

    Literature vs experimental grouping follows which list each variant came from,
    not the model id string.
    """
    resolved: list[YlivertainenInferenceMultivariate.InferentialModelVariant] = []

    def _resolve_one(variants: list, *, is_experimental: bool) -> None:
        if not variants:
            return
        for var in YlivertainenInferenceMultivariate._normalize_inferential_variants(variants=variants):
            if var.target and var.target not in df.columns:
                continue
            # A name that matches nothing is a typo or a rename nobody followed
            # through. It used to be dropped in silence: two published models were
            # fitted with five predictors instead of seven and read as replications
            # of the papers they named.
            unknown = [c for c in var.predictors if c not in df.columns]
            if unknown:
                raise KeyError(
                    f"Model {var.model_id!r} names predictor(s) that are not in "
                    f"the cohort: {', '.join(unknown)}. Rename them or remove them — "
                    "a model quietly fitted on fewer predictors than it declares is "
                    "not the model it says it is."
                )
            preds = tuple(var.predictors)
            resolved.append(YlivertainenInferenceMultivariate.InferentialModelVariant(
                var.model_id, var.title, var.link, var.target, preds,
                experimental=is_experimental,
            ))

    _resolve_one(literature, is_experimental=False)
    _resolve_one(experimental or [], is_experimental=True)
    resolved.sort(
        key=lambda var: (1 if var.experimental else 0, var.model_id),
    )
    return resolved
