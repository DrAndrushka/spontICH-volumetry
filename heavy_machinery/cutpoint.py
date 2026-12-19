"""Cut-point search in eight steps, on observed data, with a MICE check.

1. Linked to the outcome? EDA's answer, read rather than tested again.
2. Many zeros? Any versus none first, then the amount.
3. Three cut-offs: rule-out, rule-in and Youden, with the grey zone between.
4. Stable? Optimistic? Reported, nothing excluded.
5. Usable? A rule's likelihood ratio must move the odds.
6. Worth cutting? The number against the yes/no.
7. For readers: the risk curve and the zones.
8. The flow: who left at which step, and why.
"""
from __future__ import annotations

import pandas as pd
import numpy as np

from library_of_stones import settings as study_settings
import statsmodels.api as sm
from scipy.special import expit
from scipy.stats import norm
from typing import Mapping, NamedTuple, Sequence, Callable
from heavy_machinery.inferential_multivariate import DeLong, ModelScale, ModelValidation


# ──────────────────────────────────────────────────────────────────────
# measurements
# ──────────────────────────────────────────────────────────────────────

HIGHER = "higher"
LOWER = "lower"



class Measurement(NamedTuple):
    """One measurement searched for a cut-point, as the cohort describes it.

    Nothing here is declared by hand: the direction and the share of zeros are
    read from the data, the scale from ``log_transform`` in ``models.py``, and the
    label from the design profile (``YlivertainenCutpoint._measurements_from_data``).
    """

    col: str
    target: str
    label: str
    direction: str
    log_x: bool | str
    zero_pct: float
    auc: float


class MeasurementError(Exception):
    """A measurement is not a column of the cohort."""


class CohortError(Exception):
    """The cohort cannot support the proportions this phase reports."""


# ──────────────────────────────────────────────────────────────────────
# step 1 — linked to the outcome?
# ──────────────────────────────────────────────────────────────────────
# The answer EDA already gave, read rather than tested again: inside the Holm
# family the Holm P decides; outside it (a redundant predictor) the raw P does.
# Every listed column goes on: one EDA did not link inside the Holm family is
# carried as exploratory to the end, so the notebook's list decides, not the P.

ALPHA = 0.05
EXPLORATORY = "exploratory"


# ──────────────────────────────────────────────────────────────────────
# step 3 — three cut-offs
# ──────────────────────────────────────────────────────────────────────
# Rule-out catches at least the set share of the outcome (sensitivity) and clears
# as many others as it can; rule-in clears at least the set share of the rest
# (specificity) and catches as many as it can; Youden maximises Se + Sp − 1. The
# two shares are the caller's: nothing in this module fixes them.

RULE_OUT = "rule_out"
RULE_IN = "rule_in"
YOUDEN = "youden"
CUTOFFS = (RULE_OUT, RULE_IN, YOUDEN)
# A zero-heavy measurement whose amount adds nothing has a single yes/no: any versus none.
ANY = "any"
AMOUNT = "amount"

# Cannesson et al. 2011: the grey zone is the wider of the span between the two rules
# and the Youden cut-off's bootstrap 95% range; inside it a result decides nothing.
GREY_RULES = "between the rules"
GREY_YOUDEN = "Youden 95% range"
GREY = "grey"


# ──────────────────────────────────────────────────────────────────────
# step 7 — the risk curve
# ──────────────────────────────────────────────────────────────────────

# Harrell, *Regression Modeling Strategies*, Table 2.3 — knot quantiles that put
# the knots where the data are, not where the axis is.
KNOT_QUANTILES: dict[int, tuple[float, ...]] = {
    3: (0.10, 0.50, 0.90),
    4: (0.05, 0.35, 0.65, 0.95),
    5: (0.05, 0.275, 0.50, 0.725, 0.95),
}

DEFAULT_N_KNOTS = 3
MIN_PATIENTS = 20
MIN_PER_ARM = 5


# ──────────────────────────────────────────────────────────────────────
# step 4 — resampling
# ──────────────────────────────────────────────────────────────────────

# Shared with every other phase in this project so the resampling lines up.
SEED = study_settings.CUTPOINT_SEED

# A resample with too few held-out patients, or too few of either grade, cannot
# score a cut-point honestly. Skipped rather than counted, and the skips are
# reported so a run that quietly lost half its replicates is visible.
MIN_HELD_OUT = 20


# ──────────────────────────────────────────────────────────────────────
# step 6 — decision curves
# ──────────────────────────────────────────────────────────────────────

# Above roughly twice the prevalence nothing in this cohort stays above treat-all,
# and the curves are drawn where a clinician might plausibly sit rather than out
# to a threshold no one holds. 1% is the lowest the grid can carry: t/(1−t) at
# t = 0 is zero, which makes every rule look free.
MIN_THRESHOLD = 0.01
GRID_STEP = 0.01

# Net benefit differences smaller than this are noise on 352 patients: it is one
# extra true positive in a thousand, and the third decimal of a net benefit is
# not something this cohort can resolve.
NEGLIGIBLE = 0.001


class YlivertainenCutpoint:
    def __init__(self, table, *, target, columns, eda, rule_out_sensitivity, rule_in_specificity, zero_share,
                 plots=None):
        # The design profile writes the table text (labels, P values, intervals, blanks); general by default.
        if plots is None:
            from heavy_machinery.design import YlivertainenPlotStyle
            plots = YlivertainenPlotStyle(profile="general")
        self.plots = plots
        if not columns:
            raise ValueError("Select at least one cutpoint column.")
        for name, value in (("rule_out_sensitivity", rule_out_sensitivity),
                            ("rule_in_specificity", rule_in_specificity), ("zero_share", zero_share)):
            if not 0 < float(value) < 1:
                raise ValueError(f"{name} must lie between 0 and 1, both excluded, not {value!r}.")
        from heavy_machinery.cleaning import require_supported_target
        require_supported_target(table[target], target)
        if getattr(eda, "target", None) != target:
            raise ValueError(f"EDA ran on {getattr(eda, 'target', None)!r}, the cut-point search on {target!r} — "
                             "run both on the same TARGET.")
        self.target = target
        self.eda = eda
        # The event is the target's positive class, as in EDA; every step then reads it as 1/0.
        self.positive_class = getattr(eda, "positive_class", True)
        table = self._encode_outcome(table)
        # The method numbers, from the notebook: the rule-out sensitivity, the rule-in specificity, the zero share.
        self.targets = {RULE_OUT: float(rule_out_sensitivity), RULE_IN: float(rule_in_specificity)}
        self.zero_share = float(zero_share)
        self.df_precutpoint = table.copy(deep=True)
        # Direction, zeros and scale read from the cohort and models.py; labels from the profile.
        self.measurements = self._measurements_from_data(self.df_precutpoint, columns, target, label=plots.prettify_label)
        self.exploratory: set[str] = set()
        self.tables = {}
        self.raw_tables = {}
        # What the graphs draw besides the tables: none and thirds of each zero pile, each sweep of
        # Se and Sp, each bootstrap of the three cut-offs, each decision curve and risk curve.
        self.zero_groups, self.sweeps, self.bootstraps = {}, {}, {}
        self.decision_curves, self.risk_curves = {}, {}

    #🟧🟧🟧 HELPERS

    def _record(self, step: str, raw: pd.DataFrame, display: pd.DataFrame | None = None) -> pd.DataFrame:
        """Keep a step's numbers for the graphs and its readable table for the notebook cell."""
        self.raw_tables[step] = raw
        if display is not None:
            self.tables[f"df_cutpoint_{step}"] = display
        return raw

    @property
    def ZERO_PILE_FLOOR_PCT(self) -> float:
        """The zero share as a percentage, the way the data checks print it."""
        return 100 * self.zero_share

    @property
    def data_checks(self) -> str:
        """Step 1 and what was read from the data: who is linked, zero piles, direction (printed by the build cell)."""
        self._require("linked")
        return self.plots.cutpoint_data_checks(self)

    def _require(self, *steps):
        missing = [step for step in steps if step not in self.raw_tables]
        if missing:
            raise RuntimeError("Run the earlier cut-point steps first (run() does them in order): " + ", ".join(missing))

    def _label(self, col: str) -> str:
        """A measurement's name in every table and graph; an exploratory column says so wherever it appears."""
        label = self.measurements[col].label
        return f"{label} ({EXPLORATORY})" if col in self.exploratory else label

    def _base(self, col: str) -> dict:
        """The columns every step's table starts with."""
        return {"col": col, "measurement": self._label(col), "exploratory": col in self.exploratory}

    @property
    def _outcome(self) -> str:
        return self.plots.prettify_label(self.target)

    def _side(self, cutoff: float, direction: str, *, positive: bool) -> str:
        """``≤ 0.72`` for a positive result where low values are suspicious, ``> 0.72`` for its negative."""
        if not np.isfinite(cutoff):
            return self.plots.BLANK
        sign = {(LOWER, True): "≤", (LOWER, False): ">", (HIGHER, True): "≥", (HIGHER, False): "<"}[(direction, positive)]
        return f"{sign} {self.plots.fmt_value(cutoff)}"


    #🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧
    #🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧 MEASUREMENTS AND ACCURACY
    #🟧🟧🟧 HELPERS

    @staticmethod
    def _loading_check_outcome_complete(df: pd.DataFrame, target: str) -> None:
        """Raise unless every patient has a known outcome."""
        if target not in df.columns:
            raise CohortError(f'No {target!r} column — cannot score any cut-point.')
        unknown = int(df[target].isna().sum())
        if unknown:
            raise CohortError(f'{unknown} patient(s) have no {target}. Exclude them in cleaning so one denominator holds across the whole phase.')

    def _encode_outcome(self, df: pd.DataFrame) -> pd.DataFrame:
        """``df`` with the target as 1.0 (positive class), 0.0 (any other level) or missing."""
        out = df.copy()
        known = out[self.target].notna()
        out[self.target] = np.where(known, (out[self.target] == self.positive_class).astype(float), np.nan)
        return out

    @staticmethod
    def _measurements_from_data(df: pd.DataFrame, columns: Sequence[str], target: str, *, label: Callable[[str], str]=str) -> dict[str, Measurement]:
        """Each column's cut-point settings, read rather than declared.

        - direction: the side high values of the outcome sit on (AUC below 0.5 → lower);
        - zero share: the percentage of measured values at exactly zero;
        - scale: ``log_transform`` in ``models.py``, the one declaration every phase reads.
        """
        YlivertainenCutpoint._loading_check_outcome_complete(df, target)
        y_all = pd.to_numeric(df[target], errors='coerce')
        out = {}
        for col in dict.fromkeys(columns):
            if col not in df.columns:
                raise MeasurementError(f'{col}: not a column in the cohort.')
            x = pd.to_numeric(df[col], errors='coerce')
            observed = x.dropna()
            zero_pct = 100 * float((observed == 0).mean()) if len(observed) else 0.0
            ok = x.notna() & y_all.notna()
            y = y_all[ok].astype(int).to_numpy()
            auc = DeLong.roc_auc(y, x[ok].to_numpy(dtype=float)) if 0 < y.sum() < y.size else float('nan')
            direction = LOWER if np.isfinite(auc) and auc < 0.5 else HIGHER
            out[col] = Measurement(col, target, label(col), direction, ModelScale.log_transform(col), zero_pct, float(auc))
        return out

    @staticmethod
    def _observed(df: pd.DataFrame, m: Measurement) -> tuple[np.ndarray, np.ndarray]:
        """Outcome and measurement for the patients who have the measurement, as arrays.

        An unmeasured value is dropped, never read as zero: unmeasured is not measured-and-absent.
        """
        y = pd.to_numeric(df[m.target], errors='coerce').to_numpy(dtype=float)
        x = pd.to_numeric(df[m.col], errors='coerce').to_numpy(dtype=float)
        ok = np.isfinite(x) & np.isfinite(y)
        return y[ok].astype(int), x[ok]

    @staticmethod
    def _accuracy_flag(x: np.ndarray, cutoff: float, direction: str) -> np.ndarray:
        """Which patients this cut-point calls suspicious.

        The comparison is inclusive on the suspicious side — ``<=`` for a
        measurement where low values are suspicious, ``>=`` otherwise — so a patient
        sitting exactly on the cut-point is flagged. That matches how the rule reads
        in a sentence ("ADC of 0.72 or below") and keeps the sweep consistent with
        the rule it prints.
        """
        x = np.asarray(x, dtype=float)
        return x <= cutoff if direction == LOWER else x >= cutoff

    @staticmethod
    def _accuracy_confusion(y: np.ndarray, flagged: np.ndarray) -> dict[str, int]:
        """The four counts everything else is computed from."""
        y = np.asarray(y).astype(bool)
        flagged = np.asarray(flagged).astype(bool)
        return {'tp': int(np.sum(flagged & y)), 'fp': int(np.sum(flagged & ~y)), 'fn': int(np.sum(~flagged & y)), 'tn': int(np.sum(~flagged & ~y))}

    @staticmethod
    def _accuracy_metrics_from_counts(tp: int, fp: int, fn: int, tn: int, *, alpha: float=0.05) -> dict[str, float]:
        """Every accuracy measure this phase reports, each with its interval (the pipeline's one 2×2 rule)."""
        out = ModelValidation.accuracy_2x2(tp, fp, fn, tn, alpha=alpha)
        se, sp = out['sensitivity'], out['specificity']
        return {'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn, 'n': tp + fp + fn + tn, 'n_high': tp + fn, 'n_low': fp + tn,
                'n_flagged': tp + fp, **out,
                'youden_j': se + sp - 1.0 if np.isfinite(se) and np.isfinite(sp) else float('nan')}

    @staticmethod
    def _accuracy_accuracy_at(y: np.ndarray, x: np.ndarray, cutoff: float, direction: str, *, alpha: float=0.05) -> dict[str, float]:
        """Performance of one cut-point, on the patients who have the measurement.

        Rows missing either the measurement or the outcome are dropped, and the
        surviving count is reported as ``n`` — so a denominator that shrank is
        visible in the table rather than inferred.
        """
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        ok = np.isfinite(x) & np.isfinite(y)
        counts = YlivertainenCutpoint._accuracy_confusion(y[ok].astype(int), YlivertainenCutpoint._accuracy_flag(x[ok], cutoff, direction))
        out = YlivertainenCutpoint._accuracy_metrics_from_counts(**counts, alpha=alpha)
        out['cutoff'] = float(cutoff)
        return out


    #🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧
    #🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧 1. LINKED TO THE OUTCOME?
    #🟧🟧🟧 HELPERS

    def _linked_reason(self, r, *, in_family: bool, p_gate: float, linked: bool) -> str:
        """Step 1's answer in a few words, with the P that decided it."""
        fmt = self.plots
        if not np.isfinite(p_gate):
            return "not linked: EDA gave no P; carried as exploratory"
        which = "Holm P" if in_family else "P"
        outside = "" if in_family else ", outside the Holm family"
        if linked:
            return f"linked{'' if in_family else ', exploratory'}: {which} {fmt.fmt_p(p_gate)}{outside}"
        odds = fmt.fmt_est_ci(r.get("OR", np.nan), r.get("OR_lo", np.nan), r.get("OR_hi", np.nan))
        return f"not linked: {'OR ' + odds + ', ' if odds else ''}{which} {fmt.fmt_p(p_gate)}{outside}; carried as exploratory"

    #🟧🟧🟧 FUNCTIONALITY

    def check_linked(self) -> pd.DataFrame:
        """Step 1: EDA's P for each listed column; any column not linked inside the Holm family is exploratory."""
        results = getattr(self.eda, "results", None)
        if results is None or results.empty:
            raise RuntimeError("Run eda.run() first: step 1 reads EDA's P values.")
        if "target" in results:
            results = results[results["target"].eq(self.target)]
        rows = []
        for col, m in self.measurements.items():
            found = results[results["predictor"].eq(col)]
            if found.empty:
                raise ValueError(f"{col}: EDA never tested it — add it to models.py, or remove it from CUTPOINT_COLUMNS.")
            r = found.iloc[0]
            if r["table_kind"] != "continuous":
                raise ValueError(f"{col}: EDA tested it as {r['table_kind']}, not as a number — "
                                 "a cut-point needs a continuous column.")
            in_family = bool(r["in_holm_family"])
            p_gate = float(r["p_holm"] if in_family else r["p"])
            linked = bool(np.isfinite(p_gate) and p_gate < ALPHA)
            rows.append({"col": col, "measurement": m.label, "or": float(r.get("OR", np.nan)),
                         "or_lo": float(r.get("OR_lo", np.nan)), "or_hi": float(r.get("OR_hi", np.nan)),
                         "p": float(r["p"]), "p_holm": float(r["p_holm"]), "in_holm_family": in_family,
                         "p_gate": p_gate, "linked": linked, "exploratory": not (linked and in_family),
                         "reason": self._linked_reason(r, in_family=in_family, p_gate=p_gate, linked=linked)})
        table = pd.DataFrame(rows)
        self.exploratory = set(table.loc[table["exploratory"], "col"])
        table["measurement"] = [self._label(col) for col in table["col"]]
        return self._record("linked", table)

    def _linked_cols(self) -> list[str]:
        """Every listed column, in the listed order, once step 1 has labelled them."""
        self._require("linked")
        return list(self.raw_tables["linked"]["col"])


    #🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧
    #🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧 2. MANY ZEROS?
    #🟧🟧🟧 HELPERS

    @staticmethod
    def _zeros_rate(events: int, n: int) -> dict[str, float]:
        """The outcome rate in a group, with its Wilson interval."""
        lo, hi = ModelValidation.wilson_ci(events, n) if n else (np.nan, np.nan)
        return {"n": int(n), "events": int(events), "rate": events / n if n else np.nan, "rate_lo": lo, "rate_hi": hi}

    @staticmethod
    def _zeros_groups(y: np.ndarray, x: np.ndarray, *, fmt) -> pd.DataFrame:
        """The outcome rate with none, then across thirds of the amount among the patients with any."""
        none = x <= 0
        rows = [{"kind": "none", "label": "none", **YlivertainenCutpoint._zeros_rate(int(y[none].sum()), int(none.sum()))}]
        amount, y_any = x[~none], y[~none]
        if amount.size >= 3:
            q1, q2 = np.quantile(amount, [1 / 3, 2 / 3])
            for label, inside in ((f"≤ {fmt.fmt_value(q1)}", amount <= q1), (fmt.fmt_span(q1, q2), (amount > q1) & (amount <= q2)),
                                  (f"> {fmt.fmt_value(q2)}", amount > q2)):
                rows.append({"kind": "third", "label": label,
                             **YlivertainenCutpoint._zeros_rate(int(y_any[inside].sum()), int(inside.sum()))})
        return pd.DataFrame(rows)

    def _zeros_reason(self, r) -> str:
        """Step 2's answer in a few words."""
        fmt = self.plots
        pct = fmt.fmt_pct(r["zero_pct"] / 100, 0)
        if not r["zero_heavy"]:
            return f"{pct} at 0, under the {fmt.fmt_pct(self.zero_share, 0)} share: searched as an amount"
        auc = fmt.fmt_est_ci(r["auc_amount"], r["auc_amount_lo"], r["auc_amount_hi"])
        if r["form"] == ANY:
            return f"{pct} at 0; the amount adds nothing among those with any (AUC {auc}): any vs none"
        return f"{pct} at 0; the amount separates among those with any (AUC {auc}): searched as an amount"

    #🟧🟧🟧 FUNCTIONALITY

    def check_zeros(self) -> pd.DataFrame:
        """Step 2: a measurement piled at zero is asked any versus none first, and its amount only after.

        The amount goes on only when its AUC among the patients with any excludes 0.50
        on the measurement's own side; otherwise the measurement's yes/no is any versus none.
        """
        floor = self.ZERO_PILE_FLOOR_PCT
        blank = dict.fromkeys(("n_none", "events_none", "rate_none", "rate_none_lo", "rate_none_hi", "n_any", "events_any",
                               "rate_any", "rate_any_lo", "rate_any_hi", "or_any", "or_any_lo", "or_any_hi",
                               "auc_amount", "auc_amount_lo", "auc_amount_hi", "n_amount"), np.nan)
        rows, self.zero_groups = [], {}
        for col in self._linked_cols():
            m = self.measurements[col]
            y, x = self._observed(self.df_precutpoint, m)
            zero_pct = 100 * float((x == 0).mean()) if x.size else np.nan
            row = {**self._base(col), "n": int(y.size), "zero_pct": zero_pct, "zero_heavy": bool(zero_pct >= floor),
                   **blank, "form": AMOUNT, "positive": ""}
            if row["zero_heavy"]:
                has = x > 0
                none, some = (self._zeros_rate(int(y[g].sum()), int(g.sum())) for g in (~has, has))
                odds = ModelValidation.accuracy_2x2(int((has & (y == 1)).sum()), int((has & (y == 0)).sum()),
                                                    int((~has & (y == 1)).sum()), int((~has & (y == 0)).sum()))
                try:
                    amount = DeLong.auc_with_ci(y[has], x[has], m.direction)
                except DeLong.AucError:
                    amount = {"auc": np.nan, "auc_lo": np.nan, "auc_hi": np.nan}
                separates = bool(np.isfinite(amount["auc_lo"]) and amount["auc_lo"] > 0.5)
                row.update(n_none=none["n"], events_none=none["events"], rate_none=none["rate"], rate_none_lo=none["rate_lo"],
                           rate_none_hi=none["rate_hi"], n_any=some["n"], events_any=some["events"], rate_any=some["rate"],
                           rate_any_lo=some["rate_lo"], rate_any_hi=some["rate_hi"], or_any=odds["or"], or_any_lo=odds["or_lo"],
                           or_any_hi=odds["or_hi"], auc_amount=amount["auc"], auc_amount_lo=amount["auc_lo"],
                           auc_amount_hi=amount["auc_hi"], n_amount=int(has.sum()), form=AMOUNT if separates else ANY,
                           # The yes/no's positive side: any, unless the patients with none fare worse.
                           positive="none" if none["rate"] > some["rate"] else ANY)
                self.zero_groups[col] = self._zeros_groups(y, x, fmt=self.plots)
            row["reason"] = self._zeros_reason(row)
            rows.append(row)
        raw = pd.DataFrame(rows)
        return self._record("zeros", raw, CutpointTables.zeros(raw, fmt=self.plots, outcome=self._outcome))


    #🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧
    #🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧 3. THREE CUT-OFFS
    #🟧🟧🟧 HELPERS

    @staticmethod
    def _criteria_sweep(y: np.ndarray, x: np.ndarray, direction: str) -> pd.DataFrame:
        """Every observed value as a candidate cut-point, with its performance.

        Only observed values are candidates. A cut-point falling between two
        measurements no patient has is not a rule anyone can apply, and including
        such points would let a criterion pick a number the cohort cannot support.
        """
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        ok = np.isfinite(x) & np.isfinite(y)
        x, y = (x[ok], y[ok].astype(int))
        columns = ['cutoff', 'sensitivity', 'specificity', 'youden_j', 'tp', 'fp', 'fn', 'tn']
        if not x.size or y.sum() == 0 or y.sum() == y.size:
            return pd.DataFrame(columns=columns)
        candidates = np.unique(x)
        pos = np.sort(x[y == 1])
        neg = np.sort(x[y == 0])
        n_pos, n_neg = (pos.size, neg.size)
        if direction == LOWER:
            tp = np.searchsorted(pos, candidates, side='right')
            fp = np.searchsorted(neg, candidates, side='right')
        else:
            tp = n_pos - np.searchsorted(pos, candidates, side='left')
            fp = n_neg - np.searchsorted(neg, candidates, side='left')
        fn, tn = (n_pos - tp, n_neg - fp)
        se = tp / n_pos if n_pos else np.full(candidates.shape, np.nan)
        sp = tn / n_neg if n_neg else np.full(candidates.shape, np.nan)
        return pd.DataFrame({'cutoff': candidates.astype(float), 'sensitivity': se, 'specificity': sp, 'youden_j': se + sp - 1.0, 'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn}, columns=columns)

    @staticmethod
    def _criteria_pick(table: pd.DataFrame, score: np.ndarray, *, largest: bool=True) -> int | None:
        """Index of the best candidate, ties broken deterministically.

        Ties are common — many candidates share a sensitivity and specificity — so
        the tie-break must not depend on row order or floating-point noise. Highest
        Youden J first, then the smallest cut-point value, which is reproducible
        across runs and across machines.
        """
        score = np.asarray(score, dtype=float)
        if not np.isfinite(score).any():
            return None
        best = np.nanmax(score) if largest else np.nanmin(score)
        tied = np.flatnonzero(np.isclose(score, best, equal_nan=False))
        if tied.size == 1:
            return int(tied[0])
        sub = table.iloc[tied]
        order = sub.sort_values(['youden_j', 'cutoff'], ascending=[False, True]).index[0]
        return int(table.index.get_loc(order))

    @staticmethod
    def _criteria_pick_constrained(table: pd.DataFrame, constrained: str, floor: float, maximise: str) -> int | None:
        """Best ``maximise`` among candidates meeting ``constrained >= floor``.

        Phrased as a constraint rather than as "the smallest cut-point", because
        which end of the scale is *smallest* depends on the measurement's direction
        — and a rule written in terms of the axis silently inverts for ADC.
        """
        eligible = table[table[constrained] >= floor]
        if eligible.empty:
            return None
        idx = YlivertainenCutpoint._criteria_pick(eligible, eligible[maximise].to_numpy(), largest=True)
        return None if idx is None else int(table.index.get_loc(eligible.index[idx]))

    @staticmethod
    def _criteria_select(table: pd.DataFrame, criterion: str, targets: Mapping[str, float] | None=None) -> float:
        """The cut-point one criterion picks, or ``nan`` if none can satisfy it.

        Rule-out and rule-in need their target from ``targets`` (the rule-out
        sensitivity, the rule-in specificity); Youden needs none.
        """
        if criterion in (RULE_OUT, RULE_IN) and not (targets and criterion in targets):
            raise ValueError(f"{criterion} needs its target: the rule-out sensitivity or the rule-in specificity.")
        pickers: dict[str, Callable[[], int | None]] = {
            YOUDEN: lambda: YlivertainenCutpoint._criteria_pick(table, table['youden_j'].to_numpy()),
            RULE_OUT: lambda: YlivertainenCutpoint._criteria_pick_constrained(table, 'sensitivity', targets[RULE_OUT], 'specificity'),
            RULE_IN: lambda: YlivertainenCutpoint._criteria_pick_constrained(table, 'specificity', targets[RULE_IN], 'sensitivity')}
        if criterion not in pickers:
            raise KeyError(f'Unknown criterion {criterion!r}; expected one of {sorted(pickers)}.')
        if table.empty:
            return float('nan')
        idx = pickers[criterion]()
        return float('nan') if idx is None else float(table.iloc[idx]['cutoff'])

    @staticmethod
    def _criteria_usability(row: dict) -> tuple[bool, str]:
        """Is this cut-point usable at all, and if not, why not.

        A criterion can be *satisfied* and still produce something nobody should
        apply. On a measurement where a third of the cohort sits at exactly zero,
        "sensitivity at least 90%" is met by a cut-point of 0, which flags everyone
        and has zero specificity: the constraint is satisfied, the rule is empty.
        Youden J at or below zero (LR+ at or below 1) means a positive result makes
        the outcome no more likely.
        """
        code = YlivertainenCutpoint._criteria_unusable(row.get('sensitivity'), row.get('specificity'), row.get('youden_j', np.nan))
        return (code is None, {None: '', 'none': 'no cut-point satisfies this criterion', 'flags_everyone': 'flags every patient',
                               'flags_no_one': 'flags no patient', 'chance': 'Youden J at or below zero — no better than a coin flip'}[code])

    @staticmethod
    def _criteria_unusable(se: float, sp: float, j: float) -> str | None:
        """Why a scored rule cannot be used, as a short code, or None when it can."""
        if not (np.isfinite(se) and np.isfinite(sp)):
            return 'none'
        if sp <= 0:
            return 'flags_everyone'
        if se <= 0:
            return 'flags_no_one'
        if np.isfinite(j) and j <= 0:
            return 'chance'
        return None

    @staticmethod
    def _grey_zone(rule_in: float, rule_out: float, youden_lo: float, youden_hi: float, direction: str) -> tuple[float, float, str]:
        """Cannesson's grey zone: the wider of the span between the two rules and the Youden 95% range.

        Rules that cross (rule-in on the reassuring side of rule-out, possible only for a
        marker strong enough to rule in and out at one value) span nothing, and the
        Youden range stands alone.
        """
        spans = []
        crossed = rule_in > rule_out if direction == LOWER else rule_in < rule_out
        if np.isfinite(rule_in) and np.isfinite(rule_out) and not crossed:
            spans.append((float(min(rule_in, rule_out)), float(max(rule_in, rule_out)), GREY_RULES))
        if np.isfinite(youden_lo) and np.isfinite(youden_hi):
            spans.append((float(youden_lo), float(youden_hi), GREY_YOUDEN))
        if not spans:
            return (np.nan, np.nan, "")
        return max(spans, key=lambda span: span[1] - span[0])

    @staticmethod
    def _zone_masks(x: np.ndarray, grey_lo: float, grey_hi: float, direction: str) -> dict[str, np.ndarray]:
        """Which patients sit in the rule-in zone, the grey zone and the rule-out zone.

        The rule-in zone starts at the grey zone's suspicious edge, inclusive, as a
        rule-in result does; the rule-out zone is everything past its reassuring edge.
        """
        x = np.asarray(x, dtype=float)
        suspicious, reassuring = (grey_lo, grey_hi) if direction == LOWER else (grey_hi, grey_lo)
        rule_in = YlivertainenCutpoint._accuracy_flag(x, suspicious, direction)
        rule_out = ~YlivertainenCutpoint._accuracy_flag(x, reassuring, direction)
        return {RULE_IN: rule_in, GREY: ~rule_in & ~rule_out, RULE_OUT: rule_out}

    #🟧🟧🟧 FUNCTIONALITY

    def find_cutoffs(self, *, n_boot, seed=SEED) -> pd.DataFrame:
        """Step 3: rule-out, rule-in and Youden on the patients who have the measurement, and the grey zone.

        A measurement that goes on as any versus none has that one yes/no instead.
        The bootstrap behind the Youden range also gives step 4 its ranges and optimism.
        """
        self._require("zeros")
        zeros = self.raw_tables["zeros"].set_index("col")
        rows, self.sweeps, self.bootstraps = [], {}, {}
        empty = {k: np.nan for k in self._accuracy_metrics_from_counts(0, 0, 0, 0)}
        for col in self._linked_cols():
            m = self.measurements[col]
            y, x = self._observed(self.df_precutpoint, m)
            base = {**self._base(col), "direction": m.direction}
            if zeros.loc[col, "form"] == ANY:
                some = zeros.loc[col, "positive"] == ANY
                counts = self._accuracy_confusion(y, x > 0 if some else x <= 0)
                metrics = self._accuracy_metrics_from_counts(**counts)
                rows.append({**base, "rule": ANY, "cutoff": 0.0, "positive_if": "> 0" if some else "0",
                             "negative_if": "0" if some else "> 0", **metrics,
                             **{f"{k}_expected{e}": metrics[k + e] for k in ("lr_pos", "lr_neg") for e in ("", "_lo", "_hi")},
                             "grey_lo": np.nan, "grey_hi": np.nan, "grey_source": "", "n_grey": np.nan})
                continue
            sweep = self._criteria_sweep(y, x, m.direction)
            self.sweeps[col] = sweep[["cutoff", "sensitivity", "specificity"]].reset_index(drop=True)
            boot = self.bootstraps[col] = self._stability_bootstrap(y, x, m.direction, self.targets, n_boot=n_boot, seed=seed)
            grey_lo, grey_hi, source = self._grey_zone(boot[RULE_IN]["cutoff"], boot[RULE_OUT]["cutoff"],
                                                       boot[YOUDEN]["ci_lo"], boot[YOUDEN]["ci_hi"], m.direction)
            n_grey = int(self._zone_masks(x, grey_lo, grey_hi, m.direction)[GREY].sum()) if np.isfinite(grey_lo) else np.nan
            for rule in CUTOFFS:
                cutoff = boot[rule]["cutoff"]
                metrics = self._accuracy_accuracy_at(y, x, cutoff, m.direction) if np.isfinite(cutoff) else empty
                rows.append({**base, "rule": rule, **metrics, "cutoff": cutoff,
                             **{k: v for k, v in boot[rule].items() if k.startswith("lr_")},
                             "positive_if": self._side(cutoff, m.direction, positive=True),
                             "negative_if": self._side(cutoff, m.direction, positive=False),
                             "grey_lo": grey_lo, "grey_hi": grey_hi, "grey_source": source, "n_grey": n_grey})
        raw = pd.DataFrame(rows)
        return self._record("cutoffs", raw, CutpointTables.cutoffs(raw, fmt=self.plots))


    #🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧
    #🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧 4. STABLE? OPTIMISTIC?
    #🟧🟧🟧 HELPERS

    @staticmethod
    def _resample_usable(y: np.ndarray, idx: np.ndarray) -> bool:
        """Steps 4 and 6 use the same resamples: enough of each outcome drawn, and enough left out of the bag."""
        n, drawn = y.size, y[idx]
        held = np.ones(n, dtype=bool)
        held[idx] = False
        return bool(held.sum() >= MIN_HELD_OUT and MIN_PER_ARM <= drawn.sum() <= n - MIN_PER_ARM
                    and 0 < y[held].sum() < held.sum())

    @staticmethod
    def _lr_from_se_sp(se: float, sp: float) -> tuple[float, float]:
        """LR+ = Se / (1 − Sp) and LR− = (1 − Se) / Sp; blank where a zero makes either infinite or zero."""
        pos = se / (1 - sp) if 0 < se and sp < 1 else np.nan
        neg = (1 - se) / sp if se < 1 and 0 < sp else np.nan
        return (float(pos), float(neg))

    @staticmethod
    def _stability_bootstrap(y: np.ndarray, x: np.ndarray, direction: str, targets: Mapping[str, float], *,
                             n_boot: int, seed: int=SEED, alpha: float=0.05) -> dict[str, dict]:
        """Re-find all three cut-offs in each resample: their 95% ranges, and how optimistic Se and Sp are.

        One loop and one seed, so the three ranges come from the same resampled cohorts.
        Optimism follows Harrell: a cut-off found in a resample scores better on that
        resample than on the cohort it was drawn from, and the average gap is taken off
        the sensitivity and specificity found on the cohort ("found → expected").
        The expected values get a location-shifted 95% CI (Noma et al 2021), as the AUC
        differences do: the percentiles of each resample's own sensitivity and specificity,
        moved down by the same average gap.
        A resample is skipped when it leaves too few patients out of the bag or too few
        of either outcome; ``n_skipped`` counts it, with any resample a rule found nothing in.
        """
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        ok = np.isfinite(x) & np.isfinite(y)
        x, y = (x[ok], y[ok].astype(int))
        n, n_pos = (y.size, int(y.sum()))
        sweep = YlivertainenCutpoint._criteria_sweep(y, x, direction)
        found = {c: YlivertainenCutpoint._criteria_select(sweep, c, targets) for c in CUTOFFS}

        def scored(table: pd.DataFrame, cutoff: float) -> tuple[float, float]:
            if not np.isfinite(cutoff):
                return (np.nan, np.nan)
            i = int(np.searchsorted(table['cutoff'].to_numpy(), cutoff))
            return (float(table['sensitivity'].iloc[i]), float(table['specificity'].iloc[i]))
        apparent = {c: scored(sweep, found[c]) for c in CUTOFFS}
        draws, gaps, own = ({c: [] for c in CUTOFFS}, {c: [] for c in CUTOFFS}, {c: [] for c in CUTOFFS})
        if n and MIN_PER_ARM <= n_pos <= n - MIN_PER_ARM:
            rng = np.random.default_rng(seed)
            for _ in range(int(n_boot)):
                idx = rng.integers(0, n, n)
                y_in, x_in = (y[idx], x[idx])
                if not YlivertainenCutpoint._resample_usable(y, idx):
                    continue
                sweep_b = YlivertainenCutpoint._criteria_sweep(y_in, x_in, direction)
                for c in CUTOFFS:
                    c_b = YlivertainenCutpoint._criteria_select(sweep_b, c, targets)
                    if not np.isfinite(c_b):
                        continue
                    draws[c].append(float(c_b))
                    flagged = YlivertainenCutpoint._accuracy_flag(x, c_b, direction)
                    on_cohort = (float((flagged & (y == 1)).sum()) / n_pos, float((~flagged & (y == 0)).sum()) / (n - n_pos))
                    own[c].append(scored(sweep_b, c_b))
                    gaps[c].append(np.subtract(own[c][-1], on_cohort))
        out = {}
        for c in CUTOFFS:
            arr = np.asarray(draws[c], dtype=float)
            se, sp = apparent[c]
            gap = np.mean(gaps[c], axis=0) if gaps[c] else (np.nan, np.nan)
            # Percentiles of the resamples' own Se and Sp, shifted by the optimism, kept inside 0–1.
            (se_lo, sp_lo), (se_hi, sp_hi) = (np.clip(np.percentile(own[c], q, axis=0) - gap, 0, 1) if own[c] else (np.nan, np.nan)
                                              for q in (100 * alpha / 2, 100 * (1 - alpha / 2)))
            # LR+ and LR− of the expected pair; the interval from each resample's own pair moved by the same gap.
            shifted = np.clip(np.asarray(own[c], dtype=float) - gap, 0, 1) if own[c] else np.empty((0, 2))
            lr = YlivertainenCutpoint._lr_from_se_sp
            lrs = {k: lr(se - gap[0], sp - gap[1])[i] for i, k in enumerate(("lr_pos", "lr_neg"))}
            for i, k in enumerate(("lr_pos", "lr_neg")):
                vals = np.array([lr(a, b)[i] for a, b in shifted])
                vals = vals[np.isfinite(vals)]
                lrs[f"{k}_expected_lo"], lrs[f"{k}_expected_hi"] = (
                    (float(np.percentile(vals, 100 * q)) for q in (alpha / 2, 1 - alpha / 2)) if vals.size else (np.nan, np.nan))
            out[c] = {'lr_pos_expected': lrs["lr_pos"], 'lr_neg_expected': lrs["lr_neg"],
                      **{k: v for k, v in lrs.items() if k.endswith(("_lo", "_hi"))},
                      'cutoff': found[c], 'ci_lo': float(np.percentile(arr, 100 * alpha / 2)) if arr.size else np.nan,
                      'ci_hi': float(np.percentile(arr, 100 * (1 - alpha / 2))) if arr.size else np.nan,
                      'n_valid': int(arr.size), 'n_skipped': int(n_boot) - int(arr.size), 'se_found': se, 'sp_found': sp,
                      'se_expected': se - gap[0], 'sp_expected': sp - gap[1],
                      'se_expected_lo': float(se_lo), 'se_expected_hi': float(se_hi),
                      'sp_expected_lo': float(sp_lo), 'sp_expected_hi': float(sp_hi), 'draws': arr}
        return out

    @staticmethod
    def _imputation_cutpoint_in(frame: pd.DataFrame, m: Measurement, criterion: str, targets: Mapping[str, float] | None=None) -> float:
        """The cut-point one criterion picks in one imputed dataset."""
        y, x = YlivertainenCutpoint._observed(frame, m)
        if y.sum() < MIN_PER_ARM or y.size - y.sum() < MIN_PER_ARM:
            return float('nan')
        return YlivertainenCutpoint._criteria_select(YlivertainenCutpoint._criteria_sweep(y, x, m.direction), criterion, targets)

    @staticmethod
    def _imputation_joint_bootstrap(draws: Sequence[pd.DataFrame], m: Measurement, *, criterion: str, targets: Mapping[str, float] | None=None, n_boot: int, seed: int=SEED, alpha: float=0.05) -> dict[str, object]:
        """Resample patients *and* the imputation together, in the same replicate.

        Drawing an imputation index alongside the patient sample propagates both
        sources of uncertainty into one interval. Picking a single "representative"
        draw and bootstrapping inside it would discard the between-imputation
        variance entirely — and it is exactly the quantity this check exists to
        measure.
        """
        prepared = [YlivertainenCutpoint._observed(frame, m) for frame in draws]
        prepared = [(y, x) for y, x in prepared if y.size]
        if not prepared:
            return {'ci_lo': np.nan, 'ci_hi': np.nan, 'n_valid': 0, 'n_skipped': int(n_boot), 'draws': np.array([], dtype=float)}
        rng = np.random.default_rng(seed)
        picks, skipped = ([], 0)
        for _ in range(int(n_boot)):
            y_all, x_all = prepared[rng.integers(0, len(prepared))]
            n = y_all.size
            idx = rng.integers(0, n, n)
            y_b, x_b = (y_all[idx], x_all[idx])
            if y_b.sum() < MIN_PER_ARM or n - y_b.sum() < MIN_PER_ARM:
                skipped += 1
                continue
            c_b = YlivertainenCutpoint._criteria_select(YlivertainenCutpoint._criteria_sweep(y_b, x_b, m.direction), criterion, targets)
            if np.isfinite(c_b):
                picks.append(float(c_b))
            else:
                skipped += 1
        if not picks:
            return {'ci_lo': np.nan, 'ci_hi': np.nan, 'n_valid': 0, 'n_skipped': skipped, 'draws': np.array([], dtype=float)}
        arr = np.asarray(picks, dtype=float)
        return {'ci_lo': float(np.percentile(arr, 100 * alpha / 2)), 'ci_hi': float(np.percentile(arr, 100 * (1 - alpha / 2))), 'n_valid': int(arr.size), 'n_skipped': int(skipped), 'draws': arr}

    #🟧🟧🟧 FUNCTIONALITY

    def check_stability(self, *, imputed_frames=None, n_boot, seed=SEED) -> pd.DataFrame:
        """Step 4: how far each cut-off moves, and how much its Se and Sp drop in new patients. Nothing is excluded.

        The bootstrap range and the found → expected optimism come from step 3's resamples.
        With ``imputed_frames`` each cut-off is also found again in every imputed dataset
        (the range across them), and patients and datasets are resampled together (the
        joint range). Any versus none is a fixed rule: nothing was searched, so nothing moves.
        """
        self._require("cutoffs")
        frames = [self._encode_outcome(f) for f in imputed_frames] if imputed_frames is not None else []
        rows = []
        for _, c in self.raw_tables["cutoffs"].iterrows():
            col, rule, m = c["col"], c["rule"], self.measurements[c["col"]]
            row = {**self._base(col), "rule": rule, "cutoff": c["cutoff"], "positive_if": c["positive_if"],
                   "boot_lo": np.nan, "boot_hi": np.nan, "n_valid": 0, "n_skipped": 0,
                   "se_found": c["sensitivity"], "sp_found": c["specificity"],
                   "se_expected": c["sensitivity"], "sp_expected": c["specificity"],
                   "se_expected_lo": np.nan, "se_expected_hi": np.nan, "sp_expected_lo": np.nan, "sp_expected_hi": np.nan,
                   "mice_min": np.nan, "mice_max": np.nan, "mice_n": 0, "joint_lo": np.nan, "joint_hi": np.nan,
                   "moves_with_mice": False}
            if rule != ANY:
                b = self.bootstraps[col][rule]
                row.update(boot_lo=b["ci_lo"], boot_hi=b["ci_hi"], n_valid=b["n_valid"], n_skipped=b["n_skipped"],
                           **{k: b[k] for k in b if "_expected" in k})
            if rule != ANY and frames:
                found = np.array([self._imputation_cutpoint_in(f, m, rule, self.targets) for f in frames], dtype=float)
                found = found[np.isfinite(found)]
                if found.size:
                    row.update(mice_min=float(found.min()), mice_max=float(found.max()), mice_n=int(found.size),
                               moves_with_mice=bool(c["cutoff"] < found.min() or c["cutoff"] > found.max()))
                joint = self._imputation_joint_bootstrap(frames, m, criterion=rule, targets=self.targets, n_boot=n_boot, seed=seed)
                row.update(joint_lo=joint["ci_lo"], joint_hi=joint["ci_hi"])
            rows.append(row)
        raw = pd.DataFrame(rows)
        return self._record("stability", raw, CutpointTables.stability(raw, fmt=self.plots))


    #🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧
    #🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧 5. USABLE?
    #🟧🟧🟧 HELPERS

    @staticmethod
    def _usable(role: str, r) -> tuple[float, float, float, bool, str]:
        """A rule-in needs an LR+ whose 95% CI sits above 1; a rule-out needs an LR− whose CI sits below 1.

        Returns the likelihood ratio, its interval, whether the rule is usable, and why not. The ratio is the
        expected one (from step 4's optimism-corrected Se and Sp) when the row has it, else the found one.
        A rule that flags every patient or none cannot do either, whatever its interval.
        """
        key, name = ("lr_pos", "LR+") if role == RULE_IN else ("lr_neg", "LR−")
        if key + "_expected" in r:
            key += "_expected"
        lr, lo, hi = (float(r.get(key + suffix, np.nan)) for suffix in ("", "_lo", "_hi"))
        code = YlivertainenCutpoint._criteria_unusable(r.get("sensitivity", np.nan), r.get("specificity", np.nan), r.get("youden_j", np.nan))
        if code in ("none", "flags_everyone", "flags_no_one"):
            return (lr, lo, hi, False, YlivertainenCutpoint._criteria_usability(r)[1])
        if not (np.isfinite(lo) and np.isfinite(hi)):
            return (lr, lo, hi, False, f"{name} has no interval")
        moves = bool(lo > 1) if role == RULE_IN else bool(hi < 1)
        return (lr, lo, hi, moves, "" if moves else f"{name} CI crosses 1")

    #🟧🟧🟧 FUNCTIONALITY

    def check_usable(self) -> pd.DataFrame:
        """Step 5: can each rule-in raise the odds and each rule-out lower them? Youden waits for step 6.

        Any versus none plays both parts: a positive result (any) as the rule-in, a
        negative one (none) as the rule-out.
        """
        self._require("cutoffs")
        cut, rows = self.raw_tables["cutoffs"], []
        for col, sub in (cut.groupby("col", sort=False) if not cut.empty else []):
            by_rule = sub.set_index("rule")
            for role in (RULE_IN, RULE_OUT):
                rule = ANY if ANY in by_rule.index else role
                r = by_rule.loc[rule]
                lr, lo, hi, usable, why = self._usable(role, r)
                rows.append({**self._base(col), "rule": rule, "role": role,
                             "result": r["positive_if"] if role == RULE_IN else r["negative_if"],
                             "lr": lr, "lr_lo": lo, "lr_hi": hi, "lr_found": float(r["lr_pos" if role == RULE_IN else "lr_neg"]),
                             "usable": usable, "reason": why})
        raw = pd.DataFrame(rows)
        return self._record("usable", raw, CutpointTables.usable(raw, fmt=self.plots))


    #🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧
    #🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧 6. WORTH CUTTING?
    #🟧🟧🟧 HELPERS

    @staticmethod
    def _decision_curve_threshold_grid(max_threshold: float) -> np.ndarray:
        """The threshold probabilities the curves are evaluated at."""
        return np.round(np.arange(MIN_THRESHOLD, float(max_threshold) + 1e-09, GRID_STEP), 4)

    @staticmethod
    def _decision_curve_net_benefit(tp: float, fp: float, n: int, thresholds: np.ndarray) -> np.ndarray:
        """``TP/n − (FP/n)·t/(1−t)`` — the share of true positives, minus the price.

        Reported per patient in the cohort, not per positive, so the three lines on
        one plot share a denominator and can be read against each other.
        """
        t = np.asarray(thresholds, dtype=float)
        if n <= 0:
            return np.full(t.shape, np.nan)
        return tp / n - fp / n * (t / (1.0 - t))

    @staticmethod
    def _decision_curve_treat_all_curve(y: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
        """Flag every patient: catches everything, pays for every negative patient."""
        y = np.asarray(y, dtype=int)
        return YlivertainenCutpoint._decision_curve_net_benefit(float(y.sum()), float((1 - y).sum()), int(y.size), thresholds)

    @staticmethod
    def _decision_curve_rule_curve(y: np.ndarray, x: np.ndarray, cutoff: float, direction: str, thresholds: np.ndarray) -> np.ndarray:
        """Net benefit of one fixed yes/no rule across every threshold."""
        if not np.isfinite(cutoff) or y.size == 0:
            return np.full(np.shape(thresholds), np.nan)
        k = YlivertainenCutpoint._accuracy_confusion(np.asarray(y, dtype=int), YlivertainenCutpoint._accuracy_flag(x, cutoff, direction))
        return YlivertainenCutpoint._decision_curve_net_benefit(float(k['tp']), float(k['fp']), int(y.size), thresholds)

    @staticmethod
    def _decision_curve_irls(y: np.ndarray, x: np.ndarray, *, max_iter: int=40, tol: float=1e-10) -> tuple[float, float] | None:
        """Univariable logistic fit by iteratively reweighted least squares.

        Two parameters and a 2×2 solve per iteration, which is the whole reason it
        exists: the bootstrap refits this thousands of times, and a general-purpose
        fitter spends most of its time on machinery a one-predictor model does not
        need. Returns ``(intercept, slope)``, or None if it fails to converge or the
        data separate perfectly.
        """
        y = np.asarray(y, dtype=float)
        x = np.asarray(x, dtype=float)
        if y.size < 10 or y.sum() == 0 or y.sum() == y.size:
            return None
        b = np.zeros(2)
        design = np.column_stack([np.ones_like(x), x])
        for _ in range(max_iter):
            eta = np.clip(design @ b, -30.0, 30.0)
            p = 1.0 / (1.0 + np.exp(-eta))
            w = p * (1.0 - p)
            if not np.all(np.isfinite(w)) or w.sum() < 1e-12:
                return None
            hessian = design.T @ (design * w[:, None])
            gradient = design.T @ (y - p)
            try:
                step = np.linalg.solve(hessian, gradient)
            except np.linalg.LinAlgError:
                return None
            b = b + step
            if np.max(np.abs(step)) < tol:
                return (float(b[0]), float(b[1]))
        return None

    @staticmethod
    def _decision_curve_model_curve(y: np.ndarray, x: np.ndarray, log_x: bool, thresholds: np.ndarray, *, coefficients: tuple[float, float] | None=None, score_on: tuple[np.ndarray, np.ndarray] | None=None) -> np.ndarray:
        """Net benefit of using the measurement as a number rather than a cut-point.

        The number is turned into a risk by univariable logistic regression, and a
        patient is flagged when that risk reaches ``t``. This is the honest
        comparator for a cut-point: both arms then answer the same clinical question
        on the same scale, and the difference between the lines is exactly what
        dichotomising costs a decision rather than what it costs an AUC.

        ``coefficients`` and ``score_on`` exist for the bootstrap: fit on the
        patients drawn, score on the patients left out.
        """
        t = np.asarray(thresholds, dtype=float)
        fitted = coefficients if coefficients is not None else YlivertainenCutpoint._decision_curve_irls(np.asarray(y, dtype=float), ModelScale.to_model_scale(x, log_x))
        if fitted is None:
            return np.full(t.shape, np.nan)
        b0, b1 = fitted
        y_s, x_s = score_on if score_on is not None else (y, x)
        y_s = np.asarray(y_s, dtype=int)
        if y_s.size == 0:
            return np.full(t.shape, np.nan)
        p = 1.0 / (1.0 + np.exp(-np.clip(b0 + b1 * ModelScale.to_model_scale(x_s, log_x), -30.0, 30.0)))
        return ModelValidation._net_benefit_curve(y_s, p, t)

    @staticmethod
    def _decision_curve_corrected_curves(y: np.ndarray, x: np.ndarray, direction: str, log_x: bool, thresholds: np.ndarray, *, cutoff: float | None=None, fixed: bool=False, extra: Mapping[str, float] | None=None, targets: Mapping[str, float] | None=None, n_boot: int, seed: int=SEED) -> dict[str, object]:
        """Apparent and optimism-corrected net benefit for the rule and the number.

        In each replicate the cut-point is re-derived and the logistic model refitted
        on the patients drawn, then both are scored on the drawn patients and on the whole
        cohort (Harrell, as step 4 and the models). The average gap between the two is the
        optimism, and it is subtracted from the apparent curve threshold by threshold
        — the flattery is not the same size at every ``t``, so a single scalar
        correction would misstate the ends of the curve.

        ``cutoff`` is the Youden cut-point. The apparent curve is scored at exactly
        that value so this curve describes the same rule as every other table; the
        resamples still re-derive their own, because the optimism being measured is
        the optimism of *having chosen* it. A ``fixed`` rule (any versus none) was not
        chosen on these patients, so it keeps its apparent curve; only the number's
        fitted model is corrected.

        ``extra`` names further cut-offs to draw beside it (rule-out, rule-in), each with
        the value found on all patients. They are corrected the same way and in the same
        resamples: each resample re-derives the cut-off by that rule's own criterion, for
        which ``targets`` gives the rule-out sensitivity and the rule-in specificity.
        """
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        ok = np.isfinite(x) & np.isfinite(y)
        x, y = (x[ok], y[ok].astype(int))
        n = y.size
        t = np.asarray(thresholds, dtype=float)
        blank = {'rule': np.full(t.shape, np.nan), 'rule_corrected': np.full(t.shape, np.nan), 'model': np.full(t.shape, np.nan), 'model_corrected': np.full(t.shape, np.nan), 'treat_all': np.full(t.shape, np.nan), 'extra': {}, 'cutpoint': np.nan, 'derived_cutpoint': np.nan, 'n': int(n), 'n_valid': 0, 'n_skipped': int(n_boot), 'prevalence': np.nan}
        if n == 0 or y.sum() < MIN_PER_ARM or n - y.sum() < MIN_PER_ARM:
            return blank
        derived = float(cutoff) if fixed else YlivertainenCutpoint._criteria_select(YlivertainenCutpoint._criteria_sweep(y, x, direction), YOUDEN)
        if not np.isfinite(derived):
            return blank
        observed = float(cutoff) if cutoff is not None and np.isfinite(cutoff) else derived
        apparent_rule = YlivertainenCutpoint._decision_curve_rule_curve(y, x, observed, direction, t)
        apparent_model = YlivertainenCutpoint._decision_curve_model_curve(y, x, log_x, t)
        rng = np.random.default_rng(seed)
        rule_gaps, model_gaps = ([], [])
        extra = {} if fixed else {k: float(v) for k, v in (extra or {}).items() if np.isfinite(v)}
        extra_gaps = {k: [] for k in extra}
        skipped = 0
        for _ in range(int(n_boot)):
            idx = rng.integers(0, n, n)
            y_in, x_in = (y[idx], x[idx])
            if not YlivertainenCutpoint._resample_usable(y, idx):
                skipped += 1
                continue
            sweep_in = None if fixed else YlivertainenCutpoint._criteria_sweep(y_in, x_in, direction)
            c_b = np.nan if fixed else YlivertainenCutpoint._criteria_select(sweep_in, YOUDEN, targets)
            for k in extra:
                c_k = YlivertainenCutpoint._criteria_select(sweep_in, k, targets)
                if np.isfinite(c_k):
                    gap = YlivertainenCutpoint._decision_curve_rule_curve(y_in, x_in, c_k, direction, t) - YlivertainenCutpoint._decision_curve_rule_curve(y, x, c_k, direction, t)
                    if np.all(np.isfinite(gap)):
                        extra_gaps[k].append(gap)
            if np.isfinite(c_b):
                gap = YlivertainenCutpoint._decision_curve_rule_curve(y_in, x_in, c_b, direction, t) - YlivertainenCutpoint._decision_curve_rule_curve(y, x, c_b, direction, t)
                if np.all(np.isfinite(gap)):
                    rule_gaps.append(gap)
            fitted = YlivertainenCutpoint._decision_curve_irls(y_in.astype(float), ModelScale.to_model_scale(x_in, log_x))
            if fitted is not None:
                gap = YlivertainenCutpoint._decision_curve_model_curve(y_in, x_in, log_x, t, coefficients=fitted) - YlivertainenCutpoint._decision_curve_model_curve(y_in, x_in, log_x, t, coefficients=fitted, score_on=(y, x))
                if np.all(np.isfinite(gap)):
                    model_gaps.append(gap)

        def _corrected(apparent: np.ndarray, gaps: list) -> np.ndarray:
            if not gaps:
                return np.full(t.shape, np.nan)
            return apparent - np.mean(np.vstack(gaps), axis=0)
        extra_curves = {}
        for k, c_k in extra.items():
            apparent = YlivertainenCutpoint._decision_curve_rule_curve(y, x, c_k, direction, t)
            extra_curves[k] = {'apparent': apparent, 'corrected': _corrected(apparent, extra_gaps[k])}
        return {'extra': extra_curves, 'rule': apparent_rule, 'rule_corrected': apparent_rule.copy() if fixed else _corrected(apparent_rule, rule_gaps), 'model': apparent_model, 'model_corrected': _corrected(apparent_model, model_gaps), 'treat_all': YlivertainenCutpoint._decision_curve_treat_all_curve(y, t), 'cutpoint': float(observed), 'derived_cutpoint': float(derived), 'n': int(n), 'n_valid': len(model_gaps if fixed else rule_gaps), 'n_skipped': int(skipped), 'prevalence': float(y.mean())}

    @staticmethod
    def _decision_curve_useful_range(curve: np.ndarray, treat_all: np.ndarray, thresholds: np.ndarray) -> tuple[float, float]:
        """The span of thresholds where a rule beats both treating all and none.

        The widest *contiguous* run, not every threshold that happens to qualify: a
        rule useful at 10% and again at 40% but not between is not a rule anyone can
        follow, and reporting "10% to 40%" would hide that.
        """
        ok = (np.asarray(curve) > np.asarray(treat_all) + NEGLIGIBLE) & (np.asarray(curve) > NEGLIGIBLE)
        runs = YlivertainenCutpoint._decision_curve_runs(ok, thresholds)
        if not runs:
            return (np.nan, np.nan)
        return max(runs, key=lambda run: round((run[1] - run[0]) / GRID_STEP))

    @staticmethod
    def _decision_curve_runs(ok: np.ndarray, thresholds: np.ndarray) -> list[tuple[float, float]]:
        """Every unbroken stretch of thresholds where ``ok`` holds, as (first, last)."""
        t = np.asarray(thresholds, dtype=float)
        runs, start = [], None
        for i, good in enumerate(list(np.asarray(ok, dtype=bool)) + [False]):
            if good and start is None:
                start = i
            elif not good and start is not None:
                runs.append((float(t[start]), float(t[i - 1])))
                start = None
        return runs

    @staticmethod
    def _decision_curve_beats_runs(curve: np.ndarray, thresholds: np.ndarray, treat_all: np.ndarray, number: np.ndarray) -> list[tuple[float, float]]:
        """The thresholds where a cut-off beats treating all, treating none and the number.

        Every stretch is kept as computed, a single grid step included: the curves are
        evaluated at each whole percent, so a stretch is the run of steps at which the
        cut-off was ahead. Nothing is bridged and nothing is hidden.
        """
        curve = np.asarray(curve, dtype=float)
        ok = (curve > np.asarray(treat_all) + NEGLIGIBLE) & (curve > NEGLIGIBLE) & (curve > np.asarray(number) + NEGLIGIBLE)
        return YlivertainenCutpoint._decision_curve_runs(ok, thresholds)

    @staticmethod
    def _decision_curve_at_threshold(curve: np.ndarray, thresholds: np.ndarray, target: float) -> float:
        """The curve's value at the grid point nearest ``target``."""
        t = np.asarray(thresholds, dtype=float)
        if t.size == 0 or not np.isfinite(target):
            return np.nan
        return float(np.asarray(curve)[int(np.argmin(np.abs(t - target)))])

    @staticmethod
    def _worth_auc(y: np.ndarray, x: np.ndarray, flagged: np.ndarray, direction: str, *, alpha: float=0.05) -> dict[str, float]:
        """AUC of the number, of the yes/no, and what cutting loses, all with DeLong intervals."""
        number = DeLong.auc_with_ci(y, x, direction, alpha=alpha)
        rule = DeLong.auc_with_ci(y, flagged.astype(float), HIGHER, alpha=alpha)
        lost = DeLong.delong_compare(y, DeLong.oriented_score(x, direction), flagged.astype(float), alpha=alpha)
        return {'auc_number': number['auc'], 'auc_number_lo': number['auc_lo'], 'auc_number_hi': number['auc_hi'],
                'auc_rule': rule['auc'], 'auc_rule_lo': rule['auc_lo'], 'auc_rule_hi': rule['auc_hi'],
                'auc_lost': lost['difference'], 'auc_lost_lo': lost['difference_lo'], 'auc_lost_hi': lost['difference_hi']}

    #🟧🟧🟧 FUNCTIONALITY

    def check_worth(self, *, n_boot, seed=SEED, max_threshold) -> pd.DataFrame:
        """Step 6: is a yes/no worth having instead of the number?

        The AUC the yes/no loses is reported; the decision rests on the optimism-corrected
        decision curves. Where the number gives more net benefit at the cohort's own
        rate, the Youden yes/no is dropped. Any versus none is reported beside its number,
        never dropped: step 2 already chose it.
        """
        self._require("cutoffs")
        t = self._decision_curve_threshold_grid(max_threshold)
        cut, rows, self.decision_curves = self.raw_tables["cutoffs"], [], {}
        for col, sub in (cut.groupby("col", sort=False) if not cut.empty else []):
            m = self.measurements[col]
            y, x = self._observed(self.df_precutpoint, m)
            by_rule = sub.set_index("rule")
            fixed = ANY in by_rule.index
            r = by_rule.loc[ANY if fixed else YOUDEN]
            if fixed:
                # Any versus none as a cut-off: at or above the smallest amount, or at or below zero.
                cutoff, direction = (float(x[x > 0].min()), HIGHER) if r["positive_if"] == "> 0" else (0.0, LOWER)
            else:
                cutoff, direction = float(r["cutoff"]), m.direction
            others = {} if fixed else {k: float(by_rule.loc[k, "cutoff"]) for k in (RULE_OUT, RULE_IN) if k in by_rule.index}
            out = self._decision_curve_corrected_curves(y, x, direction, m.log_x, t, cutoff=cutoff, fixed=fixed,
                                                        extra=others, targets=self.targets,
                                                        n_boot=n_boot, seed=seed)
            prevalence = out['prevalence']
            rule_lo, rule_hi = self._decision_curve_useful_range(out['rule_corrected'], out['treat_all'], t)
            number_lo, number_hi = self._decision_curve_useful_range(out['model_corrected'], out['treat_all'], t)
            starts = [v for v in (rule_lo, number_lo) if np.isfinite(v)]
            lo, hi = (min(starts), np.nanmax([rule_hi, number_hi])) if starts else (np.nan, np.nan)
            out.update(thresholds=t, measurement=self._label(col), rule_name=ANY if fixed else YOUDEN,
                       decidable=(t >= lo) & (t <= hi) if np.isfinite(lo) else np.zeros(t.shape, dtype=bool))
            # Every cut-off beside the number: its curve, where it beats both defaults, where it also beats the number.
            main = ANY if fixed else YOUDEN
            drawn = {main: (out['rule_corrected'], r["positive_if"])}
            for k, e in out['extra'].items():
                # A rule-out is read on its negative side (> 1 clears), as in step 5.
                side = self._side(others[k], m.direction, positive=False) if k == RULE_OUT else by_rule.loc[k, "positive_if"]
                drawn[k] = (e['corrected'], side)
            out['rules'] = {k: {"corrected": drawn[k][0], "label": drawn[k][1],
                                "useful": self._decision_curve_useful_range(drawn[k][0], out['treat_all'], t),
                                "beats_number": self._decision_curve_beats_runs(drawn[k][0], t, out['treat_all'], out['model_corrected'])}
                            for k in (RULE_OUT, main, RULE_IN) if k in drawn}
            self.decision_curves[col] = out
            nb_rule = self._decision_curve_at_threshold(out['rule_corrected'], t, prevalence)
            nb_number = self._decision_curve_at_threshold(out['model_corrected'], t, prevalence)
            beats = bool(np.isfinite(nb_rule) and np.isfinite(nb_number) and nb_number > nb_rule + NEGLIGIBLE)
            flagged = self._accuracy_flag(x, cutoff, direction) if np.isfinite(cutoff) else np.zeros(x.shape, dtype=bool)
            rows.append({**self._base(col), "rule": ANY if fixed else YOUDEN, "positive_if": r["positive_if"],
                         "cutoff": r["cutoff"], "n": out['n'], "prevalence": prevalence,
                         **self._worth_auc(y, x, flagged, m.direction),
                         "rule_useful_from": rule_lo, "rule_useful_to": rule_hi,
                         "number_useful_from": number_lo, "number_useful_to": number_hi,
                         "nb_rule": nb_rule, "nb_number": nb_number,
                         "nb_treat_all": self._decision_curve_at_threshold(out['treat_all'], t, prevalence),
                         "number_beats_rule": beats,
                         "youden_kept": np.nan if fixed else bool(np.isfinite(cutoff) and not beats),
                         "n_valid": out['n_valid'], "n_skipped": out['n_skipped']})
        raw = pd.DataFrame(rows)
        return self._record("worth", raw, CutpointTables.worth(raw, fmt=self.plots))


    #🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧
    #🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧 7. FOR READERS
    #🟧🟧🟧 HELPERS

    @staticmethod
    def _nonlinearity_default_knots(x: np.ndarray, n_knots: int=DEFAULT_N_KNOTS) -> np.ndarray:
        """Harrell's quantile knots, reduced until they are distinct.

        A zero-inflated measurement collapses the lower quantiles onto the same
        value, which makes the basis rank-deficient. Dropping to fewer knots is the
        graceful failure; the caller finds out through ``n_knots``.
        """
        x = np.asarray(x, dtype=float)
        x = x[np.isfinite(x)]
        for k in range(int(n_knots), 2, -1):
            qs = KNOT_QUANTILES.get(k)
            if qs is None:
                continue
            knots = np.unique(np.quantile(x, qs))
            if knots.size == k:
                return knots
        return np.array([], dtype=float)

    @staticmethod
    def _nonlinearity_rcs_basis(x: np.ndarray, knots: np.ndarray) -> np.ndarray:
        """Restricted cubic spline basis with ``len(knots) - 1`` columns.

        Column 0 is ``x`` itself, so dropping the rest gives exactly the straight
        model.
        """
        x = np.asarray(x, dtype=float)
        knots = np.asarray(knots, dtype=float)
        k = knots.size
        if k < 3:
            return x.reshape(-1, 1)
        t_last, t_prev, t_first = (knots[-1], knots[-2], knots[0])
        denom = t_last - t_prev
        scale = (t_last - t_first) ** 2
        if denom <= 0 or scale <= 0:
            return x.reshape(-1, 1)

        def cube_plus(v: np.ndarray) -> np.ndarray:
            return np.where(v > 0, v ** 3, 0.0)
        cols = [x]
        for j in range(k - 2):
            tj = knots[j]
            term = cube_plus(x - tj) - cube_plus(x - t_prev) * (t_last - tj) / denom + cube_plus(x - t_last) * (t_prev - tj) / denom
            cols.append(term / scale)
        return np.column_stack(cols)

    @staticmethod
    def _nonlinearity_design(x: np.ndarray, knots: np.ndarray, *, linear_only: bool=False) -> np.ndarray:
        basis = x.reshape(-1, 1) if linear_only else YlivertainenCutpoint._nonlinearity_rcs_basis(x, knots)
        return sm.add_constant(basis, has_constant='add')

    @staticmethod
    def _nonlinearity_fit_glm(design: np.ndarray, y: np.ndarray):
        """Binomial GLM, or None when it will not converge."""
        if not np.all(np.isfinite(design)):
            return None
        try:
            if np.linalg.matrix_rank(design) < design.shape[1]:
                return None
        except np.linalg.LinAlgError:
            return None
        try:
            return sm.GLM(y, design, family=sm.families.Binomial()).fit()
        except Exception:
            return None

    @staticmethod
    def _zones_risk_curve(y: np.ndarray, x: np.ndarray, log_x: bool, *, n_grid: int=100, alpha: float=0.05) -> dict | None:
        """The outcome's risk across the measurement, from a restricted cubic spline, with its 95% band.

        Fitted on the scale ``models.py`` declares (log1p for True, plain log for 'log'), drawn on the
        original one, over the middle 95% of observed values. Too few knots, or a spline
        that will not fit, falls back to a straight logistic line.
        """
        y, x = np.asarray(y, dtype=int), np.asarray(x, dtype=float)
        if y.size < MIN_PATIENTS or y.sum() < MIN_PER_ARM or y.size - y.sum() < MIN_PER_ARM:
            return None
        log_fit = log_x if log_x and x.min() > (0 if log_x == 'log' else -1) else False
        u = ModelScale.to_model_scale(x, log_fit)
        knots = YlivertainenCutpoint._nonlinearity_default_knots(u)
        linear = knots.size < 3
        fit = None if linear else YlivertainenCutpoint._nonlinearity_fit_glm(YlivertainenCutpoint._nonlinearity_design(u, knots), y)
        if fit is None:
            linear = True
            fit = YlivertainenCutpoint._nonlinearity_fit_glm(YlivertainenCutpoint._nonlinearity_design(u, knots, linear_only=True), y)
        lo, hi = np.quantile(x, (0.025, 0.975))
        if fit is None or not hi > lo:
            return None
        grid = np.linspace(lo, hi, n_grid)
        design = YlivertainenCutpoint._nonlinearity_design(ModelScale.to_model_scale(grid, log_fit), knots, linear_only=linear)
        eta = design @ np.asarray(fit.params)
        se = np.sqrt(np.einsum("ij,jk,ik->i", design, np.asarray(fit.cov_params()), design))
        z = float(norm.ppf(1 - alpha / 2))
        return {"grid": grid, "risk": expit(eta), "risk_lo": expit(eta - z * se), "risk_hi": expit(eta + z * se),
                "prevalence": float(y.mean()), "log_x": log_fit, "n_knots": 0 if linear else int(knots.size)}

    #🟧🟧🟧 FUNCTIONALITY

    def build_zones(self) -> pd.DataFrame:
        """Step 7: the patients and the outcome rate in the rule-in, grey and rule-out zones.

        The zones come from step 3's grey zone, whatever step 5 said, so a reader sees
        what an unusable rule would have meant; each zone says whether its rule is usable.
        Any versus none has two zones, none and any.
        """
        self._require("cutoffs", "usable")
        usable = self.raw_tables["usable"].set_index(["col", "role"])["usable"] if not self.raw_tables["usable"].empty else {}
        cut, rows, self.risk_curves = self.raw_tables["cutoffs"], [], {}
        for col, sub in (cut.groupby("col", sort=False) if not cut.empty else []):
            m = self.measurements[col]
            y, x = self._observed(self.df_precutpoint, m)
            first = sub.iloc[0]
            if first["rule"] == ANY:
                some = first["positive_if"] == "> 0"
                has = x > 0
                negative, positive = (RULE_OUT, RULE_IN) if some else (RULE_IN, RULE_OUT)
                zones = [("none", ~has, "0", usable[(col, negative)]), (ANY, has, "> 0", usable[(col, positive)])]
            elif np.isfinite(first["grey_lo"]):
                lo, hi = first["grey_lo"], first["grey_hi"]
                masks = self._zone_masks(x, lo, hi, m.direction)
                suspicious, reassuring = (lo, hi) if m.direction == LOWER else (hi, lo)
                zones = [(RULE_IN, masks[RULE_IN], self._side(suspicious, m.direction, positive=True), usable[(col, RULE_IN)]),
                         (GREY, masks[GREY], self.plots.fmt_span(lo, hi), np.nan),
                         (RULE_OUT, masks[RULE_OUT], self._side(reassuring, m.direction, positive=False), usable[(col, RULE_OUT)])]
                curve = self._zones_risk_curve(y, x, m.log_x)
                if curve is not None:
                    self.risk_curves[col] = curve | {"measurement": self._label(col), "direction": m.direction,
                                                     "grey_lo": lo, "grey_hi": hi}
            else:
                zones = []
            for zone, inside, values, ok in zones:
                rows.append({**self._base(col), "zone": zone, "values": values,
                             **self._zeros_rate(int(y[inside].sum()), int(inside.sum())),
                             "share": float(inside.mean()), "usable": ok})
        raw = pd.DataFrame(rows)
        return self._record("zones", raw, CutpointTables.zones(raw, fmt=self.plots, outcome=self._outcome))


    #🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧
    #🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧 8. THE FLOW
    #🟧🟧🟧 HELPERS

    def _flow_final(self, col: str, form: str, zones: pd.DataFrame, youden: str) -> str:
        """The rules a column ends with, each with its zone's outcome rate: ``< 2.5: 13% · ≥ 6.2: 52%``."""
        fmt, mine = self.plots, zones[zones["col"] == col].set_index("zone")
        rate = lambda zone: f"{mine.loc[zone, 'values']}: {fmt.fmt_pct(mine.loc[zone, 'rate'], 0)}"
        if form == ANY:
            return f"none: {fmt.fmt_pct(mine.loc['none', 'rate'], 0)} · any: {fmt.fmt_pct(mine.loc[ANY, 'rate'], 0)}" \
                if mine["usable"].astype(bool).any() else "no usable cut-off"
        parts = [rate(zone) for zone in (RULE_OUT, RULE_IN) if zone in mine.index and bool(mine.loc[zone, "usable"])]
        parts += [f"Youden {youden}"] if youden else []
        return " · ".join(parts) or "no usable cut-off"

    #🟧🟧🟧 FUNCTIONALITY

    def build_flow(self) -> pd.DataFrame:
        """Step 8: where each listed column stopped and why, and what it ends with.

        No step removes a whole column (step 1 only labels it). Later steps can drop a rule (step 5: not usable;
        step 6: the number does better than Youden); stability and optimism remove nothing.
        """
        self._require("linked", "zeros", "usable", "worth", "zones")
        linked, zeros = self.raw_tables["linked"].set_index("col"), self.raw_tables["zeros"]
        usable, worth, zones = self.raw_tables["usable"], self.raw_tables["worth"], self.raw_tables["zones"]
        zeros = zeros.set_index("col") if not zeros.empty else zeros
        worth = worth.set_index("col") if not worth.empty else worth
        rows = []
        for col in self.measurements:
            link = linked.loc[col]
            row = {**self._base(col), "linked": bool(link["linked"]), "left_at": np.nan,
                   "step1": link["reason"], "form": "", "step2": "", "step5": "", "step6": "", "final": ""}
            z, w = zeros.loc[col], worth.loc[col]
            dropped = usable[(usable["col"] == col) & ~usable["usable"]]
            kept_youden = w["rule"] == YOUDEN and bool(w["youden_kept"])
            row.update(form=z["form"], step2=z["reason"] if z["zero_heavy"] else "",
                       step5="; ".join(f"{CutpointTables.RULES[d.role].lower()} {d.result} dropped: {d.reason}"
                                       for d in dropped.itertuples()),
                       step6="" if w["rule"] == ANY else ("Youden kept" if kept_youden
                                                          else "Youden dropped: the number does better at the cohort rate"),
                       final=self._flow_final(col, z["form"], zones, w["positive_if"] if kept_youden else ""))
            rows.append(row)
        raw = pd.DataFrame(rows)
        return self._record("flow", raw, CutpointTables.flow(raw, fmt=self.plots))


    #🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧
    #🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧 NOTEBOOK WORKFLOW

    def run(self, *, imputed_frames=None, n_boot, seed=SEED, max_threshold):
        """Every step in order, on the observed cohort; ``imputed_frames`` adds the MICE check to step 4.

        ``max_threshold`` is the highest risk step 6 computes and draws its decision curves to.
        """
        self.tables.clear()
        self.raw_tables.clear()
        self.check_linked()
        self.check_zeros()
        self.find_cutoffs(n_boot=n_boot, seed=seed)
        self.check_stability(imputed_frames=imputed_frames, n_boot=n_boot, seed=seed)
        self.check_usable()
        self.check_worth(n_boot=n_boot, seed=seed, max_threshold=max_threshold)
        self.build_zones()
        self.build_flow()
        return dict(self.tables)


class CutpointTables:
    """Each step's readable table, one workspace cell each.

    Every value is read from the step's numbers; nothing here fits or resamples. Rows
    follow ``CUTPOINT_COLUMNS``; an exploratory measurement carries the word in its name.
    """

    RULES = {RULE_OUT: "Rule-out", RULE_IN: "Rule-in", YOUDEN: "Youden", ANY: "Any vs none"}
    FORMS = {AMOUNT: "amount", ANY: "any vs none"}

    @staticmethod
    def _frame(rows: list[dict], index: list[str]) -> pd.DataFrame:
        if not rows:
            return pd.DataFrame(index=pd.MultiIndex.from_tuples([], names=index) if len(index) > 1
                                else pd.Index([], name=index[0]))
        return pd.DataFrame(rows).set_index(index)

    @staticmethod
    def _pct_ci(value, lo, hi, *, fmt) -> str:
        if not np.isfinite(value):
            return fmt.BLANK
        return f"{fmt.fmt_pct(value)} ({fmt.fmt_pct(lo)}{fmt.EN_DASH}{fmt.fmt_pct(hi)})"

    @staticmethod
    def _share(k, n, *, fmt) -> str:
        """``43 of 309 (13.9%)``."""
        if not (np.isfinite(k) and np.isfinite(n) and n):
            return fmt.BLANK
        return f"{fmt.fmt_count(k)} of {fmt.fmt_count(n)} ({fmt.fmt_pct(k / n)})"

    @staticmethod
    def _rate(events, n, *, fmt) -> str:
        """``19/122 (15.6%)``."""
        if not (np.isfinite(events) and np.isfinite(n) and n):
            return fmt.BLANK
        return f"{fmt.fmt_count(events)}/{fmt.fmt_count(n)} ({fmt.fmt_pct(events / n)})"

    @staticmethod
    def zeros(raw: pd.DataFrame, *, fmt, outcome: str) -> pd.DataFrame:
        """Step 2: how many sit at exactly 0, the outcome with none and with any, and what goes on."""
        rows = []
        for _, r in raw.iterrows():
            heavy = bool(r["zero_heavy"])
            rows.append({
                "Measurement": r["measurement"],
                "n": int(r["n"]),
                "At exactly 0": fmt.fmt_pct(r["zero_pct"] / 100),
                f"None: {outcome}": CutpointTables._rate(r["events_none"], r["n_none"], fmt=fmt) if heavy else fmt.BLANK,
                f"Any: {outcome}": CutpointTables._rate(r["events_any"], r["n_any"], fmt=fmt) if heavy else fmt.BLANK,
                "Any vs none OR (95% CI)": fmt.fmt_est_ci(r["or_any"], r["or_any_lo"], r["or_any_hi"]) if heavy else fmt.BLANK,
                "Amount AUC, if any (95% CI)": (fmt.fmt_est_ci(r["auc_amount"], r["auc_amount_lo"], r["auc_amount_hi"])
                                                if heavy else fmt.BLANK),
                "Goes on as": CutpointTables.FORMS[r["form"]],
            })
        return CutpointTables._frame(rows, ["Measurement"])

    @staticmethod
    def cutoffs(raw: pd.DataFrame, *, fmt) -> pd.DataFrame:
        """Step 3: each cut-off with its sensitivity, specificity and the patients it flags; then the grey zone."""
        rows = []
        for _, sub in (raw.groupby("col", sort=False) if not raw.empty else []):
            for _, r in sub.iterrows():
                rows.append({
                    "Measurement": r["measurement"], "Cut-off": CutpointTables.RULES[r["rule"]],
                    "Positive if": r["positive_if"],
                    "Sensitivity (95% CI)": CutpointTables._pct_ci(r["sensitivity"], r["sensitivity_lo"], r["sensitivity_hi"], fmt=fmt),
                    "Specificity (95% CI)": CutpointTables._pct_ci(r["specificity"], r["specificity_lo"], r["specificity_hi"], fmt=fmt),
                    "Patients flagged": CutpointTables._share(r["n_flagged"], r["n"], fmt=fmt),
                })
            first = sub.iloc[0]
            if np.isfinite(first["grey_lo"]):
                rows.append({
                    "Measurement": first["measurement"], "Cut-off": "Grey zone",
                    "Positive if": f"{fmt.fmt_span(first['grey_lo'], first['grey_hi'])} ({first['grey_source']})",
                    "Sensitivity (95% CI)": fmt.BLANK, "Specificity (95% CI)": fmt.BLANK,
                    "Patients flagged": f"in the zone: {CutpointTables._share(first['n_grey'], first['n'], fmt=fmt)}",
                })
        return CutpointTables._frame(rows, ["Measurement", "Cut-off"])

    @staticmethod
    def _found_expected(found, expected, lo=np.nan, hi=np.nan, *, fixed: bool, fmt) -> str:
        """``35.4% → 33.5% (24.4%–43.1%)``: on this cohort, then expected in new patients with its 95% CI."""
        if not np.isfinite(found):
            return fmt.BLANK
        if fixed:
            return f"{fmt.fmt_pct(found)} (nothing searched)"
        if not np.isfinite(expected):
            return fmt.fmt_pct(found)
        ci = f" ({fmt.fmt_pct(lo)}{fmt.EN_DASH}{fmt.fmt_pct(hi)})" if np.isfinite(lo) and np.isfinite(hi) else ""
        return f"{fmt.fmt_pct(found)} → {fmt.fmt_pct(expected)}{ci}"

    @staticmethod
    def _imputed_range(r, *, fmt) -> str:
        if not r["mice_n"]:
            return fmt.BLANK
        if r["mice_min"] == r["mice_max"]:
            return f"{fmt.fmt_value(r['mice_min'])} in all {int(r['mice_n'])}"
        return f"{fmt.fmt_span(r['mice_min'], r['mice_max'])} ({int(r['mice_n'])} datasets)"

    @staticmethod
    def stability(raw: pd.DataFrame, *, fmt) -> pd.DataFrame:
        """Step 4: the bootstrap and imputation ranges of each cut-off, and Se and Sp found → expected."""
        rows = []
        for _, r in raw.iterrows():
            fixed = r["rule"] == ANY
            rows.append({
                "Measurement": r["measurement"], "Cut-off": CutpointTables.RULES[r["rule"]],
                "Positive if": r["positive_if"],
                "Bootstrap 95% range": "fixed rule" if fixed else fmt.fmt_span(r["boot_lo"], r["boot_hi"]),
                "Range across imputed datasets": CutpointTables._imputed_range(r, fmt=fmt),
                "95% range with imputation": fmt.fmt_span(r["joint_lo"], r["joint_hi"]),
                "Sensitivity: found → expected": CutpointTables._found_expected(r["se_found"], r["se_expected"], r["se_expected_lo"], r["se_expected_hi"], fixed=fixed, fmt=fmt),
                "Specificity: found → expected": CutpointTables._found_expected(r["sp_found"], r["sp_expected"], r["sp_expected_lo"], r["sp_expected_hi"], fixed=fixed, fmt=fmt),
            })
        return CutpointTables._frame(rows, ["Measurement", "Cut-off"])

    @staticmethod
    def usable(raw: pd.DataFrame, *, fmt) -> pd.DataFrame:
        """Step 5: each rule-in's LR+ and each rule-out's LR−, and whether the rule is usable.

        The LR and its CI are expected (optimism corrected, as step 4's Se and Sp); "LR found" is the cohort's own.
        """
        rows = []
        for _, r in raw.iterrows():
            positive = r["role"] == RULE_IN
            name = "LR+" if positive else "LR−"
            rows.append({
                "Measurement": r["measurement"], "Cut-off": CutpointTables.RULES[r["role"]],
                "Result": f"{r['result']} ({'positive' if positive else 'negative'})",
                "LR (95% CI)": f"{name} {fmt.fmt_est_ci(r['lr'], r['lr_lo'], r['lr_hi'])}" if np.isfinite(r["lr"]) else fmt.BLANK,
                "LR found": fmt.fmt_est(r["lr_found"]) if np.isfinite(r["lr_found"]) else fmt.BLANK,
                "Usable?": "yes" if r["usable"] else f"no — {r['reason']}",
            })
        return CutpointTables._frame(rows, ["Measurement", "Cut-off"])

    @staticmethod
    def _risk_range(lo, hi, *, fmt) -> str:
        # Whole percents: the decision-curve threshold grid steps in 1%.
        return f"{fmt.fmt_pct(lo, 0)}{fmt.EN_DASH}{fmt.fmt_pct(hi, 0)}" if np.isfinite(lo) and np.isfinite(hi) else "none"

    @staticmethod
    def worth(raw: pd.DataFrame, *, fmt) -> pd.DataFrame:
        """Step 6: the number against its yes/no, by AUC and by net benefit, and what happens to Youden."""
        rows = []
        for _, r in raw.iterrows():
            fixed = r["rule"] == ANY
            youden = ("no Youden: any vs none" if fixed else "kept" if r["youden_kept"]
                      else "dropped: the number does better")
            rows.append({
                "Measurement": r["measurement"],
                "Yes/no": f"{CutpointTables.RULES[r['rule']]} {r['positive_if']}",
                "AUC as number (95% CI)": fmt.fmt_est_ci(r["auc_number"], r["auc_number_lo"], r["auc_number_hi"]),
                "AUC as yes/no (95% CI)": fmt.fmt_est_ci(r["auc_rule"], r["auc_rule_lo"], r["auc_rule_hi"]),
                "AUC lost (95% CI)": fmt.fmt_est_ci(r["auc_lost"], r["auc_lost_lo"], r["auc_lost_hi"]),
                "Yes/no useful at risk": CutpointTables._risk_range(r["rule_useful_from"], r["rule_useful_to"], fmt=fmt),
                "Number useful at risk": CutpointTables._risk_range(r["number_useful_from"], r["number_useful_to"], fmt=fmt),
                "Net benefit at the cohort rate: yes/no": fmt.fmt_est(r["nb_rule"], 3),
                "number": fmt.fmt_est(r["nb_number"], 3),
                "treat all": fmt.fmt_est(r["nb_treat_all"], 3),
                "Youden": youden,
            })
        return CutpointTables._frame(rows, ["Measurement"])

    ZONES = {RULE_IN: "Rule-in zone", GREY: "Grey zone", RULE_OUT: "Rule-out zone", "none": "None", ANY: "Any"}

    @staticmethod
    def zones(raw: pd.DataFrame, *, fmt, outcome: str) -> pd.DataFrame:
        """Step 7: each zone's values, its patients, the outcome rate inside it, and whether its rule is usable."""
        rows = []
        for _, r in raw.iterrows():
            ok = r["usable"]
            rows.append({
                "Measurement": r["measurement"], "Zone": CutpointTables.ZONES[r["zone"]], "Values": r["values"],
                "Patients": f"{fmt.fmt_count(r['n'])} ({fmt.fmt_pct(r['share'])})",
                f"{outcome} (95% CI)": CutpointTables._pct_ci(r["rate"], r["rate_lo"], r["rate_hi"], fmt=fmt),
                "Rule usable?": fmt.BLANK if pd.isna(ok) else ("yes" if ok else "no"),
            })
        return CutpointTables._frame(rows, ["Measurement", "Zone"])

    @staticmethod
    def flow(raw: pd.DataFrame, *, fmt) -> pd.DataFrame:
        """Step 8: every listed measurement, where it stopped or what it ends with."""
        rows = [{
            "Measurement": r["measurement"],
            "1. Linked?": r["step1"],
            "2. Zeros": r["step2"] or fmt.BLANK,
            "5. Dropped as unusable": r["step5"] or "none",
            "6. Youden": r["step6"] or fmt.BLANK,
            "Final cut-offs: outcome rate in the zone": r["final"] or fmt.BLANK,
        } for _, r in raw.iterrows()]
        return CutpointTables._frame(rows, ["Measurement"])
