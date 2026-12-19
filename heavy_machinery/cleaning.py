'''
This is a module for cleaning.
Contains the whole workflow of the cleaning until handoff to the dda, eda, and other analysis methods
'''

#🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧
from heavy_machinery import OUTPUT_ROOT, STUDY_ROOT
import pandas as pd
import numpy as np
from dataclasses import dataclass
import json
from pathlib import Path
import re
import unicodedata

from library_of_stones.end_schema import ColSpec, end_schema, Kind, ID_COLS
from library_of_stones.derivations import DERIVE
from typing import Any, Sequence, Callable
#🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧


def require_supported_target(values: pd.Series, target: str, spec: ColSpec | None = None) -> None:
    """Stop on an unordered target with more than two levels: no stage handles one yet.

    Binary targets pass. Without a stop, the stages would quietly analyse
    one level against all the others.
    """
    kind = getattr(spec, "kind", None)
    unordered = kind == "nominal" or (
        kind is None and isinstance(values.dtype, pd.CategoricalDtype) and not values.dtype.ordered)
    levels = list(pd.Series(values).dropna().unique())
    if unordered and len(levels) > 2:
        raise NotImplementedError(
            f"⚠️ Target '{target}' is an unordered multi-level category ({len(levels)} levels: "
            f"{', '.join(map(str, levels))}). There is NO pipeline for unordered multi-level targets "
            f"(multinomial is not built). Use a binary target."
        )


def leaky_predictors(target: str, derivation_log, predictor_settings) -> set[str]:
    """Columns built from the target (or from what the target is built from): they would predict it by construction.

    Starts from the target and the columns it was derived from (``derivation_log`` sources), then adds every
    derived column sharing those sources and every predictor whose ``built_from`` names one of them, until
    nothing new is added. The target itself is not returned.
    """
    sources = {}
    if derivation_log is not None and len(derivation_log):
        sources = {row["name"]: set(row["sources"] or []) for _, row in derivation_log.iterrows()}
    for item in predictor_settings or []:
        if getattr(item, "built_from", None):
            sources.setdefault(item.name, set()).update(item.built_from)
    seed = {target} | sources.get(target, set())
    while True:
        grown = seed | {name for name, used in sources.items() if used & seed}
        if grown == seed:
            break
        seed = grown
    return seed - {target}


class YlivertainenCleaning:
    
    def __init__(self, table):

        self.df_precleaning = self.load_raw(table)

        self.df_postrename = None        
        
        self.schema_log = None
        self.schema_inferred = None
        self.schema_finalized = dict(end_schema)  # own copy: apply_schema rewrites entries
        self.ID_COLS = ID_COLS
        self.df_postschema = None        

        self.drop_log = None
        self.df_deduplicated = None
        self.dupes = None

        self.df_rule_violations = None
        self.df_postrules = None
        self.assert_rules_log = None

        self.cohort_year_log = None
        self.df_yearfiltered = None
        
        self.df_rowfiltered = None
        self.row_filter_log = None

        self.df_postderivation = None
        self.schema_derived = None
        self.derivation_log = None

        self.output_root = OUTPUT_ROOT

    #🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧
    #🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧 LOAD RAW TABLE

    #🟧🟧🟧 HELPERS
        #   None

    #🟧🟧🟧 FUNCTIONALITY
    def load_raw(self, table: str) -> pd.DataFrame:
        readers = {".csv": pd.read_csv, ".xlsx": pd.read_excel}
        reader = readers.get(Path(table).suffix)
        if reader is None:
            raise ValueError("❌ Unknown File Format (not .xlsx, not .csv)")
        df_precleaning = reader(STUDY_ROOT / table)  # an absolute path stays as given
        df_precleaning.attrs["source_files"] = [str(table)]
        print(f"Loaded: {df_precleaning.shape[0]} rows × {df_precleaning.shape[1]} columns\nFile: {table} ")
        return df_precleaning


    #🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧
    #🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧 COLUMN RENAMING
    
    #🟧🟧🟧 HELPERS
        #   None
    
    #🟧🟧🟧 FUNCTIONALITY
    def column_rename_template(self) -> None:
        template = {col: "" for col in self.df_precleaning.columns}
        print(json.dumps(template, indent=4, ensure_ascii=False))

    def apply_rename(self) -> pd.DataFrame:
        with open(STUDY_ROOT / "library_of_stones" / "column_rename_map.json", encoding="utf-8") as _file:
            COLUMN_RENAME_MAP = json.load(_file)
        for key,value in COLUMN_RENAME_MAP.items():
            if key not in self.df_precleaning.columns:
                raise ValueError(f"❌ Incorrect names for the columns ==> {key}")
            if re.fullmatch(pattern=" *", string=value):
                raise ValueError(f"❌ Missing the rename for {key}")
        self.df_postrename = self.df_precleaning.rename(columns=COLUMN_RENAME_MAP)
        return self.df_postrename

    #🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧
    #🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧 SCHEMA - building
        
    #🟧🟧🟧 HELPERS
    _TRUE_LV = {"ja", "jā", "pozitīvs", "pozitivs", "poz"}
    _FALSE_LV = {"ne", "nē", "negatīvs", "negativs", "neg"}
    _TRUE_ENG = {"true", "t", "yes", "y", "positive", "pos", }
    _FALSE_ENG = {"false", "f", "no", "n", "negative", "neg",}
    
    _TRUE_UNIVERSAL = {"1", "1.0",}
    _FALSE_UNIVERSAL = {"0", "0.0",}

    _BINARY_TRUE = _TRUE_LV | _TRUE_ENG | _TRUE_UNIVERSAL
    _BINARY_FALSE = _FALSE_LV | _FALSE_ENG | _FALSE_UNIVERSAL

    def _normalize_latvian(self, s: str):
        normalized = unicodedata.normalize('NFKD', str(s))
        no_diacritics = ''.join(c for c in normalized if not unicodedata.combining(c))
        return no_diacritics.strip().lower()


    def _looks_binary(self, s: pd.Series) -> bool:
        """Robust binary detection for bilingual (LV/EN) clinical flags."""
        vals = s.dropna().unique()
        if len(vals) != 2:
            return False
        as_str = {self._normalize_latvian(v) for v in vals}
        if as_str <= (self._BINARY_TRUE | self._BINARY_FALSE):
            return True
        return set(vals) <= {0, 1} or set(vals) <= {True, False}

    def _looks_datetime(self, s: pd.Series) -> bool:
        if pd.api.types.is_datetime64_any_dtype(s):
            return True
        if not (pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s)):
            return False
        sample = s.dropna().astype(str).str.strip(" .").str.replace(",", ".", regex=False).head(50)
        if sample.empty:
            return False
        parsed = pd.to_datetime(sample, errors="coerce", format="mixed", dayfirst=True)
        return parsed.notna().mean() > 0.9

    def _looks_id(self, s: pd.Series, n_rows: int) -> bool:
        nu = s.nunique(dropna=True)
        if nu < 0.95 * n_rows:
            return False
        name = (s.name or "").lower()
        return bool(re.search(r"(^|_)(id|pk|uuid|guid|code|nr|num|no)(_|$)", name))

    def _looks_numeric(self, s: pd.Series) -> bool:
        if pd.api.types.is_numeric_dtype(s):
            return True
        if not (pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s)):
            return False
        sample = s.dropna().astype(str).str.strip(" .").str.replace(",", ".", regex=False).head(50)
        if sample.empty:
            return False
        parsed = pd.to_numeric(sample, errors="coerce")
        return parsed.notna().mean() > 0.9

    def _infer_one(self, s: pd.Series, n_rows: int, ordinal_max_levels: int) -> Kind:
        if pd.api.types.is_timedelta64_dtype(s):
            return "timedelta"
        nn = s.dropna()
        if nn.empty:
            return "skip"
        if self._looks_id(s, n_rows):
            return "id"
        if self._looks_datetime(s):
            return "datetime"
        if self._looks_binary(s):
            return "binary"
        if self._looks_numeric(s):
            numeric_like = pd.to_numeric(nn, errors="coerce").dropna()
            numeric_nunique = numeric_like.nunique()
            if numeric_nunique == 2:
                return "binary"
            is_int = pd.api.types.is_integer_dtype(numeric_like) or (numeric_like % 1 == 0).all()
            if is_int and numeric_nunique <= ordinal_max_levels and numeric_like.min() >= 0:
                return "count"
            return "continuous"

        if isinstance(s.dtype, pd.CategoricalDtype):
            return "ordinal" if s.dtype.ordered else "nominal"

        return "nominal" if nn.nunique() > ordinal_max_levels else "text"
        
    #🟧🟧🟧 FUNCTIONALITY
    def infer_schema(
        self,
        *,
        ordinal_max_levels: int = 15,
        overrides: dict[str, Kind] | None = None,
        ) -> dict[str, ColSpec]:
        overrides = overrides or {}
        out: dict[str, ColSpec] = {}
        n_rows = len(self.df_postrename)
        for col in self.df_postrename.columns:
            kind = overrides.get(col) or self._infer_one(self.df_postrename[col], n_rows, ordinal_max_levels)
            spec = ColSpec(name=col, kind=kind)
            if kind == "ordinal":
                s = self.df_postrename[col]
                if isinstance(s.dtype, pd.CategoricalDtype) and s.dtype.ordered:
                    spec.ordered_levels = list(s.cat.categories)
                else:
                    try:
                        spec.ordered_levels = sorted(s.dropna().unique().tolist())
                    except TypeError:
                        spec.ordered_levels = list(s.dropna().unique())
            out[col] = spec
        return out

    
    #🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧
    #🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧 SCHEMA - print schema template
        
    #🟧🟧🟧 HELPERS    
        #   None

    #🟧🟧🟧 FUNCTIONALITY
    def _inferred_schema(self) -> dict[str, ColSpec]:
        # Inferred on demand: only the two setup printers read it.
        if self.schema_inferred is None:
            self.schema_inferred = self.infer_schema()
        return self.schema_inferred

    def print_schema_template(self) -> None:
        
        lines = ["end_schema = {"]
        for col, spec in self._inferred_schema().items():
            extras = []
            if spec.ordered_levels is not None and spec.kind == "ordinal":
                extras.append(f"ordered_levels={spec.ordered_levels!r}")
            if spec.nulls:
                extras.append(f"nulls={spec.nulls!r}")
            if spec.replace:
                extras.append(f"replace={spec.replace!r}")
            if not spec.keep:
                extras.append("keep=False")
            if spec.datetime_bin:
                extras.append(f"datetime_bin={spec.datetime_bin!r}")
            if spec.timedelta_unit:
                extras.append(f"timedelta_unit={spec.timedelta_unit!r}")
            if spec.positive_class is not None:
                extras.append(f"positive_class={spec.positive_class!r}")
            extras_str = (", " + ", ".join(extras)) if extras else ""
            lines.append(f'    {col!r}: ColSpec(name={col!r}, kind={spec.kind!r}{extras_str}),')
        lines.append("}")
        print("\n".join(lines))
    
    
    #🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧
    #🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧 SCHEMA - print uniques (dirty but efficient)
        
    #🟧🟧🟧 HELPERS
    def _fmt_val(self, v: Any) -> str:
        if pd.isna(v):
            return "∅"
        return repr(v)

    def _sort_vals(self, vals) -> list:
        def key(v):
            if pd.isna(v):
                return (1, "")
            return (0, str(v))
        return sorted(vals, key=key)

    def continuous_print(self, s: pd.Series, n_miss: int) -> None:
        nn = s.dropna()
        if nn.empty:
            print("  · (all missing)\n")
            return
        print(f"  · {nn.nunique()} unique · {nn.min()} … {nn.max()}")
        if n_miss:
            print(f"  · ∅ → {n_miss}")
        print()
        return

    def id_text_datetime_print(self, s: pd.Series, n_miss: int) -> None:
        nu = s.nunique(dropna=True)
        print(f"  · {nu} unique", end="")
        if n_miss:
            print(f" · ∅ → {n_miss}", end="")
        print()
        top_n = min(8, nu + (1 if n_miss else 0))
        for val, cnt in s.value_counts(dropna=False).head(top_n).items():
            print(f"  · {self._fmt_val(val)} → {int(cnt)}")
        if nu > 8:
            print(f"  · … {nu - 8} more values")
        print()
    
    #🟧🟧🟧 FUNCTIONALITY
    def print_column_uniques(
        self,
        *,
        max_levels: int = 25,
        ) -> None:
        print("📋 Column uniques — for nulls=() and replace={} in library_of_stones/end_schema.py\n")

        for col in self.df_postrename.columns:
            spec = self._inferred_schema().get(col)
            kind = spec.kind if spec else "?"
            s = self.df_postrename[col]
            n_miss = int(s.isna().sum())

            print(f"▸ {col} · {kind}")

            if kind == "continuous":
                self.continuous_print(s, n_miss)
                continue

            if kind in ("id", "text", "datetime", "timedelta"):
                self.id_text_datetime_print(s, n_miss)
                continue

            vals = self._sort_vals(s.unique())
            if len(vals) > max_levels:
                head, tail = vals[:max_levels], vals[max_levels:]
                for val in head:
                    cnt = int(s.isna().sum()) if pd.isna(val) else int((s == val).sum())
                    print(f"  · {self._fmt_val(val)} → {cnt}")
                print(f"  · … {len(tail)} more levels")
            else:
                for val in vals:
                    cnt = int(s.isna().sum()) if pd.isna(val) else int((s == val).sum())
                    print(f"  · {self._fmt_val(val)} → {cnt}")
            print()
    

    #🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧
    #🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧 SCHEMA - commit
        
    #🟧🟧🟧 HELPERS
    _DATETIME_BINS = ("year", "month", "day", "hour", "full")
    _TIME_RE = re.compile(
        r"(?:T|\s)\d{1,2}:\d{2}(?::\d{2})?(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?",
        re.IGNORECASE)
    _DATE_STYLE_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
        (re.compile(r"^\d{1,2}\.\d{1,2}\.\d{4}\.$"), "DD.MM.YYYY."),
        (re.compile(r"^\d{1,2}\.\d{1,2}\.\d{4}$"), "DD.MM.YYYY"),
        (re.compile(r"^\d{1,2}/\d{1,2}/\d{4}$"), "DD/MM/YYYY"),
        (re.compile(r"^\d{4}-\d{2}-\d{2}$"), "YYYY-MM-DD"),
        (re.compile(r"^\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}(?::\d{2})?"), "YYYY-MM-DD HH:MM:SS"),
        (re.compile(r"^\d{4}$"), "YYYY"),)
    _COERCION_COLUMNS = ("column", "kind", "value_before", "value_after", "n", "n_after")
    _NUMERIC_COERCION_KINDS = frozenset({"continuous", "count"})

    @staticmethod
    def bin_datetime(s: pd.Series, *, unit: str = "year") -> pd.Series:
        """Extract a coarse calendar unit; ``full`` returns the series unchanged."""
        s = pd.to_datetime(s, errors="coerce")
        if unit == "full":
            return s
        if unit == "year":
            return s.dt.year
        if unit == "month":
            return s.dt.month
        if unit == "day":
            return s.dt.strftime("%Y-%m-%d")
        if unit == "hour":
            return s.dt.hour
        if unit == "quarter":
            return s.dt.to_period("Q").astype("string")
        if unit == "week":
            return s.dt.isocalendar().week.astype("Int64")
        if unit == "weekday":
            return s.dt.day_name()
        raise ValueError(f"unknown unit: {unit}")

    @staticmethod
    def _coerce_timedelta(s: pd.Series, unit=None, errors="coerce") -> pd.Series:
        if unit is not None and unit not in {"W", "D", "h", "m", "s", "ms", "us", "ns"}:
            raise ValueError(f"Unsupported timedelta unit: {unit!r}")
        if pd.api.types.is_timedelta64_dtype(s):
            return s.copy()
        if pd.api.types.is_datetime64_any_dtype(s) or pd.api.types.is_bool_dtype(s):
            raise ValueError("Durations require elapsed times, not dates or booleans")
        numeric = pd.to_numeric(s, errors="coerce")
        if unit is not None:
            return pd.to_timedelta(pd.to_numeric(s, errors=errors), unit=unit, errors=errors)
        if numeric.notna().any():
            raise ValueError("Numeric durations require an explicit timedelta_unit")
        return pd.to_timedelta(s, errors=errors)

    def _coerce_binary(self, s: pd.Series) -> pd.Series:
        """Map a 2-value column to nullable boolean."""
    
        def _to_bool(v):
            if pd.isna(v):
                return pd.NA
            if isinstance(v, (bool, np.bool_)):
                return bool(v)
            if isinstance(v, (int, float, np.integer, np.floating)):
                if v == 1:
                    return True
                if v == 0:
                    return False
                return pd.NA
            key = str(v).strip().lower()
            if key in self._BINARY_TRUE:
                return True
            if key in self._BINARY_FALSE:
                return False
            return pd.NA

        return s.map(_to_bool).astype("boolean")

    def _fmt_coercion_value(self, v: Any) -> str:
        """Stable display token for coercion audit rows (missing → ``(missing)``)."""
        if v is None:
            return "(missing)"
        try:
            if pd.isna(v):
                return "(missing)"
        except (TypeError, ValueError):
            pass
        if isinstance(v, (bool, np.bool_)):
            return "True" if bool(v) else "False"
        if isinstance(v, pd.Timestamp):
            return v.isoformat(sep=" ")
        if isinstance(v, (float, np.floating)):
            fv = float(v)
            if fv == int(fv) and abs(fv) < 1e15:
                return str(int(fv))
            return str(fv)
        return str(v)
    
    def _coercion_style_token(self, v: Any) -> str:
        """Map a value to a datetime/format style label (or keep literal / missing)."""
        if v is None:
            return "(missing)"
        try:
            if pd.isna(v):
                return "(missing)"
        except (TypeError, ValueError):
            pass
        if isinstance(v, pd.Timestamp):
            if (
                v.hour == 0 and v.minute == 0 and v.second == 0
                and getattr(v, "microsecond", 0) == 0
            ):
                return "YYYY-MM-DD 00:00:00"
            return "YYYY-MM-DD HH:MM:SS"
        if isinstance(v, (bool, np.bool_)):
            return "True" if bool(v) else "False"
        if isinstance(v, (int, np.integer)) and 1900 <= int(v) <= 2100:
            return "YYYY"
        if isinstance(v, (float, np.floating)) and float(v).is_integer():
            iv = int(v)
            if 1900 <= iv <= 2100:
                return "YYYY"
        text = str(v).strip()
        for rx, label in self._DATE_STYLE_PATTERNS:
            if rx.match(text):
                return label
        return text

    def _coercion_changes(
        self,
        column: str,
        kind: str,
        before: pd.Series,
        after: pd.Series,
        *,
        style_collapse: bool = False,
        ) -> list[dict[str, Any]]:
        """Count ``value_before → value_after`` transitions (changed cells only).

        When ``style_collapse`` is True (datetime columns), concrete timestamps /
        date strings are bucketed into format styles so hundreds of
        ``05.09.2024. → 2024-09-05 …`` rows become one
        ``DD.MM.YYYY. → YYYY-MM-DD 00:00:00`` row. Non-date literals (e.g. sentinels)
        stay as-is.

        ``n_after`` is filled later in ``write_schema_coercion_table`` as a
        within-column running non-null count (starts at pre-coercion non-nulls,
        decreases only on transitions to ``(missing)``).
        """
        fmt = self._coercion_style_token if style_collapse else self._fmt_coercion_value
        b = before.map(fmt)
        a = after.map(fmt)
        changed = b != a
        if not bool(changed.any()):
            return []
        n_nonnull_before = int(before.notna().sum())
        counts = (
            pd.DataFrame({"value_before": b[changed], "value_after": a[changed]})
            .value_counts()
            .reset_index(name="n")
        )
        return [
            {
                "column": column,
                "kind": kind,
                "value_before": row.value_before,
                "value_after": row.value_after,
                "n": int(row.n),
                "n_after": n_nonnull_before,  # start; rewritten as decreasing running total
            }
            for row in counts.itertuples(index=False)
        ]

    def _datetime_has_time(self, raw: pd.Series, parsed: pd.Series) -> bool:
        """True when any non-null value carries hours/minutes/seconds (not date-only)."""
        nn = parsed.dropna()
        if not nn.empty:
            t = nn.dt
            if ((t.hour != 0) | (t.minute != 0) | (t.second != 0) | (t.microsecond != 0)).any():
                return True

        if pd.api.types.is_datetime64_any_dtype(raw):
            return False

        raw_str = raw.astype("string").str.strip()
        mask = raw_str.notna() & ~raw_str.isin(["<NA>", "nan", "NaT", ""])
        if not mask.any():
            return False
        return bool(raw_str[mask].str.contains(self._TIME_RE, regex=True).any())

    def _datetime_bin_levels(self, unit: str, s: pd.Series) -> list[Any]:
        if unit == "month":
            return list(range(1, 13))
        if unit == "hour":
            return list(range(24))
        return sorted(s.dropna().unique().tolist())

    def collapse_id_coercion_rows(self, table: pd.DataFrame) -> pd.DataFrame:
        """Keep id → ``(missing)`` rows; fold other id coercions into one summary row.

        ``astype("string")`` on id columns creates one before→after row per distinct
        identifier. Those are noise in the audit unless the value became missing.
        """
        is_id = table["kind"].astype(str).eq("id")
        if not bool(is_id.any()):
            return table

        to_missing = table["value_after"].astype(str).eq("(missing)")
        keep = table.loc[~is_id | to_missing].copy()
        fold = table.loc[is_id & ~to_missing]
        if fold.empty:
            return keep.reset_index(drop=True)

        cols = sorted({str(c) for c in fold["column"].tolist() if str(c).strip()})
        row = {c: "" for c in table.columns}
        row["column"] = ", ".join(cols)
        row["kind"] = "id"
        row["value_before"] = "(various)"
        row["value_after"] = "(string)"
        row["n"] = int(pd.to_numeric(fold["n"], errors="coerce").fillna(0).sum())
        row["n_after"] = ""  # not meaningful once multiple columns are merged
        return pd.concat([keep, pd.DataFrame([row], columns=table.columns)], ignore_index=True)

    def _parse_audit_number(self, token: Any) -> float | None:
        """Parse an audit display token as float (comma decimals allowed)."""
        if token is None:
            return None
        text = str(token).strip()
        if not text or text.startswith("(") and text.endswith(")"):
            return None
        try:
            return float(text.replace(",", "."))
        except (TypeError, ValueError):
            return None

    def _numerically_equivalent_audit(self, before: Any, after: Any) -> bool:
        """True when before/after tokens are the same number (format-only change)."""
        left = self._parse_audit_number(before)
        right = self._parse_audit_number(after)
        if left is None or right is None:
            return False
        return bool(left == right)

    def _numeric_format_style(self, token: Any) -> str:
        """Label the written form of a numeric audit token."""
        text = str(token).strip()
        if re.search(r",\d", text) or ("," in text and "." not in text):
            return "comma decimal"
        if re.fullmatch(r"-?0\d+", text):
            return "leading-zero integer"
        if re.fullmatch(r"-?0\d+\.\d+", text):
            return "leading-zero decimal"
        if re.fullmatch(r"-?\d+\.0+", text) or re.fullmatch(r"-?\d+\.\d*0+", text):
            return "trailing-zero decimal"
        if re.fullmatch(r"-?\d+", text):
            return "integer"
        if re.fullmatch(r"-?\d+\.\d+", text):
            return "dot decimal"
        return "numeric text"

    def collapse_numeric_format_coercion_rows(self, table: pd.DataFrame) -> pd.DataFrame:
        """Fold continuous/count format-only changes by style (``01→1``, ``1.10→1.1``).

        Losses to ``(missing)`` and true value remaps stay as individual rows.
        Format-equivalent rows collapse into one summary per
        ``(before_style → after_style)`` with total ``n`` and an example.
        """
        is_num = table["kind"].astype(str).isin(self._NUMERIC_COERCION_KINDS)
        if not bool(is_num.any()):
            return table

        to_missing = table["value_after"].astype(str).eq("(missing)")
        format_only = pd.Series(
            [
                self._numerically_equivalent_audit(b, a)
                for b, a in zip(table["value_before"], table["value_after"])
            ],
            index=table.index,
        )
        fold_mask = is_num & ~to_missing & format_only
        fold = table.loc[fold_mask].copy()
        if fold.empty:
            return table.reset_index(drop=True)

        keep = table.loc[~fold_mask].copy()
        fold["_before_style"] = fold["value_before"].map(self._numeric_format_style)
        fold["_after_style"] = fold["value_after"].map(self._numeric_format_style)

        summary_rows: list[dict[str, Any]] = []
        group_cols = ["_before_style", "_after_style"]
        for (before_style, after_style), grp in fold.groupby(group_cols, sort=True):
            cols = sorted({str(c) for c in grp["column"].tolist() if str(c).strip()})
            kinds = sorted({str(k) for k in grp["kind"].tolist() if str(k).strip()})
            # Prefer the most common concrete example in this style bucket.
            ex = (
                grp.assign(_n=pd.to_numeric(grp["n"], errors="coerce").fillna(0))
                .sort_values("_n", ascending=False)
                .iloc[0]
            )
            row = {c: "" for c in table.columns}
            row["column"] = ", ".join(cols)
            row["kind"] = "/".join(kinds) if kinds else "continuous"
            row["value_before"] = f"{before_style} (e.g. {ex['value_before']})"
            row["value_after"] = f"{after_style} (e.g. {ex['value_after']})"
            row["n"] = int(pd.to_numeric(grp["n"], errors="coerce").fillna(0).sum())
            row["n_after"] = ""
            summary_rows.append(row)

        return pd.concat(
            [keep, pd.DataFrame(summary_rows, columns=table.columns)],
            ignore_index=True,
        )

    def collapse_coercion_audit_rows(self, table: pd.DataFrame) -> pd.DataFrame:
        """Apply id + numeric-format collapses for the coerced-value audit."""
        return self.collapse_numeric_format_coercion_rows(self.collapse_id_coercion_rows(table))

    def write_schema_coercion_table(
        self,
        rows: list[dict[str, Any]],
        ) -> Path:
        """Write ``OUTPUT_THAT_WORKS/cleaning/schema_coercion.csv`` (before→after value counts)."""
        out_dir = Path(self.output_root) / "cleaning"
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / "schema_coercion.csv"
        table = pd.DataFrame(rows, columns=list(self._COERCION_COLUMNS))
        if not table.empty:
            # Losses first so the running non-null count steps down, then other changes.
            table["_to_missing"] = table["value_after"].eq("(missing)")
            table = table.sort_values(
                ["column", "_to_missing", "n", "value_before", "value_after"],
                ascending=[True, False, False, True, True],
            ).reset_index(drop=True)
            out_parts: list[pd.DataFrame] = []
            for _, grp in table.groupby("column", sort=False):
                g = grp.copy()
                running = int(g["n_after"].iloc[0])  # pre-coercion non-null start
                vals: list[int] = []
                for to_miss, n in zip(g["_to_missing"], g["n"]):
                    if to_miss:
                        running -= int(n)
                    vals.append(running)
                g["n_after"] = vals
                out_parts.append(g)
            table = pd.concat(out_parts, ignore_index=True).drop(columns=["_to_missing"])
            table = self.collapse_coercion_audit_rows(table)
        table.to_csv(path, index=False)
        return path

    #🟧🟧🟧 FUNCTIONALITY
    def apply_schema(self) -> pd.DataFrame:
        self.schema_log = []
        out = self.df_postrename.copy()
        coercion_rows: list[dict[str, Any]] = []

        for col, spec in self.schema_finalized.items():
            if col not in out.columns:
                self.schema_log.append({
                    "step": "apply_schema",
                    "column": col,
                    "action": "not_in_data",
                    "kind": spec.kind,
                })
                continue

            before = out[col].copy()
            orig_kind = spec.kind
            actions: list[str] = []
            # Typed text varies by stray spaces (' 2'); matching is exact, so strip them first.
            out[col] = out[col].map(lambda v: v.strip() if isinstance(v, str) else v)
            keys = [*(spec.ordered_levels or [1]), *(spec.replace or {}), *(spec.nulls or ())]
            if spec.kind == "ordinal" and all(isinstance(v, str) for v in keys):
                # Excel gives 2.0 where the level (or a replace/nulls key) is the text "2"
                out[col] = out[col].map(lambda v: str(int(v)) if isinstance(v, (int, float)) and float(v).is_integer() else v)
            declared_nulls = out[col].isin(spec.nulls or ()) & out[col].notna()
            if spec.replace:
                out[col] = out[col].replace(spec.replace)
                actions.append("replace")
            if spec.nulls:
                out[col] = out[col].replace({v: pd.NA for v in spec.nulls})
                actions.append("nulls")

            s = out[col]
            if spec.kind == "binary":
                out[col] = self._coerce_binary(s)
            elif spec.kind == "ordinal":
                if spec.ordered_levels is not None:
                    levels = spec.ordered_levels
                elif isinstance(s.dtype, pd.CategoricalDtype) and s.dtype.ordered:
                    levels = list(s.cat.categories)
                else:
                    raise ValueError(
                        f"Column '{col}': ordinal kind requires spec.ordered_levels "
                        f"or an ordered categorical dtype with declared order."
                    )
                out[col] = pd.Categorical(s, categories=levels, ordered=True)
            elif spec.kind == "nominal":
                out[col] = pd.Categorical(s, ordered=False)
            elif spec.kind == "continuous":
                out[col] = pd.to_numeric(s.astype('string').str.replace(",", ".", regex=False), errors="coerce").astype('Float64')
            elif spec.kind == "count":
                out[col] = pd.to_numeric(s.astype('string').str.replace(",", ".", regex=False), errors="coerce").astype('Int64')
            elif spec.kind == "timedelta":
                out[col] = self._coerce_timedelta(s, spec.timedelta_unit)
            elif spec.kind == "datetime":
                if spec.datetime_bin and spec.datetime_bin not in self._DATETIME_BINS:
                    raise ValueError(
                        f"Column '{col}': datetime_bin must be one of "
                        f"{', '.join(repr(u) for u in self._DATETIME_BINS)} "
                        f"(got {spec.datetime_bin!r})"
                    )
                if pd.api.types.is_datetime64_any_dtype(s):
                    # Already parsed upstream — don't re-stringify (that would force
                    # an ISO round-trip and mis-apply dayfirst).
                    out[col] = pd.to_datetime(s, errors="coerce")
                else:
                    # Raw source strings are day-first (e.g. 27.06.2025); ISO dates (2025-06-27) are not.
                    text = s.astype("string").str.strip(" .").str.replace(",", ".", regex=False)
                    iso = text.str.match(r"\d{4}-\d{1,2}-\d{1,2}").fillna(False).astype(bool)
                    out[col] = pd.to_datetime(text.where(~iso), format="mixed", dayfirst=True, errors="coerce")
                    out.loc[iso, col] = pd.to_datetime(text[iso], format="mixed", errors="coerce")
                if spec.datetime_bin and spec.datetime_bin != "full":
                    binned = self.bin_datetime(out[col], unit=spec.datetime_bin)
                    levels = self._datetime_bin_levels(spec.datetime_bin, binned)
                    out[col] = pd.Categorical(
                        binned,
                        categories=levels,
                        ordered=True,
                    )
                    self.schema_finalized[col] = ColSpec(
                        name=spec.name,
                        kind="ordinal",
                        ordered_levels=levels,
                        nulls=spec.nulls,
                        replace=spec.replace,
                        keep=spec.keep,
                        datetime_bin=spec.datetime_bin,
                        note=spec.note,
                    )
                    actions.append(f"datetime_bin_{spec.datetime_bin}")
                elif spec.datetime_bin == "full":
                    if self._datetime_has_time(s, out[col]):
                        actions.append("datetime_bin_full")
                    else:
                        # Dates only: drop the (empty) time-of-day but keep a true
                        # datetime dtype so it is analysed as a datetime
                        # (min/max/span) rather than as hundreds of ordinal
                        # date categories.
                        out[col] = out[col].dt.normalize()
                        self.schema_finalized[col] = ColSpec(
                            name=spec.name,
                            kind="datetime",
                            nulls=spec.nulls,
                            replace=spec.replace,
                            keep=spec.keep,
                            datetime_bin=spec.datetime_bin,
                            note=spec.note,
                        )
                        actions.append("datetime_bin_full_day")
            elif spec.kind == "text":
                out[col] = s.astype("string")
            elif spec.kind == "id":
                out[col] = s.astype("string")
            actions.append(f"coerce_{spec.kind}")

            coercion_rows.extend(
                self._coercion_changes(
                    col, self.schema_finalized[col].kind, before, out[col],
                    style_collapse=(orig_kind == "datetime"),
                )
            )

            lost = int((before.notna() & out[col].isna() & ~declared_nulls).sum())
            if lost and spec.kind not in {"skip", "id", "text"}:
                print(f"⚠️ {col}: {lost} value(s) became missing without being a declared null "
                      f"(see schema_coercion.csv)")

            if spec.kind != "skip":
                if not spec.keep:
                    actions.append("excluded_keep_false")
                self.schema_log.append({
                    "step": "apply_schema",
                    "column": col,
                    "action": ",".join(actions),
                    "kind": self.schema_finalized[col].kind,
                })

        drop_cols = [c for c, sp in self.schema_finalized.items() if sp.kind == "skip" and c in out.columns]
        if drop_cols:
            out = out.drop(columns=drop_cols)
            for c in drop_cols:
                self.schema_log.append({
                    "step": "apply_schema",
                    "column": c,
                    "action": "dropped_skip",
                    "kind": "skip",
                })

        self.write_schema_coercion_table(coercion_rows)

        self.df_postschema = out
        return out


    #🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧
    #🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧 DUPLICATE AUDIT
        
    #🟧🟧🟧 HELPERS
        #   None
    
    #🟧🟧🟧 FUNCTIONALITY
    def audit_duplicates(
        self,
        *,
        include_first: bool = True,
        drop: bool = False,
        ) -> None:
        """
        Find duplicates by `self.ID_COLS` (string-normalized) and set:
        `self.dupes` (the duplicate rows) and `self.df_deduplicated`.

        - include_first=True : `dupes` holds every row in a duplicate group.
        - drop=True          : remove duplicates from df_deduplicated (keep first).
        """
        missing = [c for c in self.ID_COLS if c not in self.df_postschema.columns]
        if missing:
            raise ValueError(f"self.ID_COLS not in dataframe: {missing}")

        key = self.df_postschema[list(self.ID_COLS)].copy()
        for c in self.ID_COLS:
            if pd.api.types.is_object_dtype(key[c]) or pd.api.types.is_string_dtype(key[c]):
                key[c] = key[c].astype("string").str.strip().str.lower().replace("", pd.NA)

        complete = key.notna().all(axis=1)
        keep_kind = False if include_first else "first"
        dup_mask = complete & key.duplicated(keep=keep_kind)

        self.dupes = self.df_postschema.loc[dup_mask].copy().sort_values(by=list(self.ID_COLS))

        self.df_deduplicated = self.df_postschema.copy()
        if drop:
            self.df_deduplicated = self.df_deduplicated.loc[~(complete & key.duplicated(keep="first"))].reset_index(drop=True)

    
    #🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧
    #🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧 ASSERT DATASET IS ACTUALLY LOGICAL
    
    #🟧🟧🟧 HELPERS
    @dataclass
    class DatasetRule:
        column_label: str
        formula: Callable[[pd.DataFrame], pd.Series]
        # A single value, or a formula giving the expected value per row.
        expected_value: Any
        note: str
        active: bool = True
        # Allowed absolute difference when comparing numbers.
        tolerance: float = 0

    def _rule_mask(self, df, rule):
        # Validate the rule and return the rows it selects.
        if rule.column_label not in df.columns:
            raise ValueError(f"❌ Unknown rule column: {rule.column_label!r}")

        if not callable(rule.expected_value) and not pd.api.types.is_scalar(rule.expected_value):
            raise ValueError("❌ expected_value must be a single value or a per-row formula.")

        mask = rule.formula(df)

        if (
            not isinstance(mask, pd.Series)
            or not mask.index.equals(df.index)
            or not pd.api.types.is_bool_dtype(mask.dtype)
        ):
            raise ValueError(
                f"❌ Rule for {rule.column_label!r} must return a Boolean Series "
                "with the same index as the dataframe."
            )

        if mask.isna().any():
            raise ValueError(
                f"❌ Rule for {rule.column_label!r} returned missing conditions; "
                "resolve them explicitly in the formula."
            )

        return mask

    def _find_rule_violations(self, df, rule, mask):
        column = rule.column_label
        before = df[column].copy()

        if callable(rule.expected_value):
            expected = rule.expected_value(df)
            if pd.api.types.is_bool_dtype(before) or pd.api.types.is_bool_dtype(expected):
                differs = before.ne(expected).fillna(True)  # yes/no: equal or not; booleans cannot be subtracted
            else:
                differs = (before - expected).abs().gt(rule.tolerance).fillna(True)
            changed = mask & (before.isna() | expected.isna() | differs)
        elif pd.isna(rule.expected_value):
            changed = mask & before.notna()
        elif rule.tolerance:
            changed = mask & (
                before.isna()
                | (before - rule.expected_value).abs().gt(rule.tolerance).fillna(True)
            )
        else:
            changed = mask & (
                before.isna()
                | before.ne(rule.expected_value).fillna(False)
            )
        
        df_rule_violations = df.loc[changed].copy()
        
        return df_rule_violations

    #🟧🟧🟧 FUNCTIONALITY
    def assert_rules(self, rules):
        if self.df_deduplicated is None:
            raise ValueError("❌ Run audit_duplicates() before assert_rules().")

        df = self.df_deduplicated.copy()
        log = []
        summaries = []
        rule_rows = []

        for rule in rules:
            row = {
                "step": "assert_rules",
                "column": rule.column_label,
                "action": "checked" if rule.active else "skipped",
                "expected_value": "per-row formula" if callable(rule.expected_value) else repr(rule.expected_value),
                "criterion": rule.note,
            }
            rule_rows.append(row)
            if not rule.active:
                summaries.append(f"⏸ {rule.column_label} · skipped")
                continue

            # Evaluate the condition once, then pass its result to the helper.
            mask = self._rule_mask(df, rule)
            entries = self._find_rule_violations(df, rule, mask)
            log.append(entries)

            matched = int(mask.sum())
            changed = len(entries)
            row.update(n_matched=matched, n_correct=matched - changed, n_violations=changed)

            target = "per-row formula" if callable(rule.expected_value) else repr(rule.expected_value)
            if rule.tolerance:
                target += f" (±{rule.tolerance:g})"
            summaries.append(
                f"▸ {rule.column_label} → {target}\n"
                f"  {rule.note}\n"
                f"  Checked          {matched:>6,}\n"
                f"  Already correct  {matched - changed:>6,}\n"
                f"  Violations       {changed:>6,}\n"
                f"  Corrected        {0:>6,}   (rules only report; fix violations in the source file)\n"
            )

        self.df_postrules = df
        self.assert_rules_log = rule_rows
        self.df_rule_violations = pd.concat(log) if log else df.iloc[0:0].copy()

        print("\n\n".join(summaries))
        print(f"{len(self.df_rule_violations):,} rule violations · no values changed · {len(df):,} rows retained")


    #🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧
    #🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧 YEAR FILTER
        
    #🟧🟧🟧 HELPERS
    def _fmt_year_list(self, years) -> str:
        return "[" + ", ".join(str(int(y)) for y in years) + "]"    

    #🟧🟧🟧 FUNCTIONALITY
    def apply_cohort_year_filter(
        self,
        year_column: str,
        analysis_years: list[int] | None,
        ) -> pd.DataFrame:
        """Year subset filter plus a one-row log compatible with ``row_filters`` / drop_log."""
        if analysis_years is not None and len(analysis_years) == 0:
            raise ValueError("❌ ANALYSIS_YEARS is []; use None for all years or e.g. [2025]")

        if self.df_postrules is None:
            raise ValueError("❌ Run assert_rules() before the year filter.")

        df = self.df_postrules

        n_before = len(df)
        # a date column (e.g. call time) gives its year; anything else is read as a year number
        s = df[year_column]
        year = s.dt.year if pd.api.types.is_datetime64_any_dtype(s) else pd.to_numeric(s, errors="coerce")

        if analysis_years is not None:
            self.df_yearfiltered = df.loc[year.isin(analysis_years)].copy()
            if self.df_yearfiltered.empty:
                raise ValueError(f"❌ No rows with {year_column} in {analysis_years!r}")
            years_label = self._fmt_year_list(analysis_years)
            note = f"{year_column} ∈ {years_label}"
            print(
                f"📅 Cohort filter · {note}\n"
                f"{len(self.df_yearfiltered)} rows kept · {n_before - len(self.df_yearfiltered)} dropped"
            )
        else:
            years = sorted(year.dropna().astype(int).unique())
            years_label = self._fmt_year_list(years)
            note = f"all years in {year_column}: {years_label}"
            print(
                f"📅 Cohort · all years in {year_column}\n"
                f"{years_label}\n"
                f"{n_before} rows"
            )
            self.df_yearfiltered = df

        self.cohort_year_log = pd.DataFrame([{
            "name": "cohort year",
            "active": True,
            "rows_before": n_before,
            "rows_after": len(self.df_yearfiltered),
            "rows_removed": n_before - len(self.df_yearfiltered),
            "note": note,
        }])
        return self.df_yearfiltered


    #🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧
    #🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧 ROW FILTERS
        
    #🟧🟧🟧 HELPERS
    _SUMMARY_COLUMNS = ["step", "detail", "n_rows", "n_columns", "criterion"]
    
    def _build_cleaning_summary(
        self,
        *,
        source_files: Sequence[str] | None = None,
        n_rows_final: int,
        n_columns_raw: int,
        n_columns_after_schema: int,
        ) -> pd.DataFrame:
        n_skip = sum(1 for sp in self.schema_finalized.values() if sp.kind == "skip")
        n_excluded = sum(1 for sp in self.schema_finalized.values() if not sp.keep and sp.kind != "skip")
        apply_detail = "coerced dtypes"
        if n_skip:
            apply_detail += f"; dropped {n_skip} skip column(s)"
        if n_excluded:
            apply_detail += f"; excluded {n_excluded} keep=False column(s) from cleaned.csv"
        rows: list[dict[str, Any]] = [
            {
                "step": "raw_data",
                "detail": "rows in source file",
                "n_rows": len(self.df_precleaning),
                "n_columns": n_columns_raw,
                # Keep private source directories out of the saved audit.
                "criterion": "; ".join(
                    Path(str(p)).name for p in (source_files or [])),
            },
            {
                "step": "apply_schema",
                "detail": apply_detail,
                "n_rows": len(self.df_postschema),
                "n_columns": n_columns_after_schema,
                "criterion": "",
            },
        ]
        n_dup = 0 if self.dupes is None else len(self.dupes)
        rows.append({
            "step": "duplicate_audit",
            # Include the duplicate audit even when no duplicates were found.
            "detail": (
                f"{n_dup} row(s) in duplicate ID groups (flagged, not removed)"
                if n_dup else "no duplicates found"
            ),
            "n_rows": len(self.df_postschema),
            "n_columns": n_columns_after_schema,
            "criterion": "",
        })
        for entry in self.drop_log or []:
            rows.append({
                "step": "drop_rows",
                "detail": entry.get("reason", ""),
                "n_rows": entry.get("n_remaining"),
                "n_columns": n_columns_after_schema,
                "criterion": entry.get("criterion", ""),
            })
        rows.append({
            "step": "final",
            "detail": "rows entering DDA / downstream analysis",
            "n_rows": n_rows_final,
            "n_columns": n_columns_after_schema,
            "criterion": "",
        })
        return pd.DataFrame(rows, columns=self._SUMMARY_COLUMNS)

    def _build_cleaning_log(self) -> pd.DataFrame:
        parts: list[pd.DataFrame] = []
        if self.schema_log:
            parts.append(pd.DataFrame(self.schema_log))
        if self.assert_rules_log:
            parts.append(pd.DataFrame(self.assert_rules_log))
        if self.drop_log:
            dl = pd.DataFrame(self.drop_log)
            dl.insert(0, "step", "drop_rows")
            parts.append(dl)
        if self.dupes is not None and not self.dupes.empty:
            d = self.dupes.copy()
            d.insert(0, "step", "duplicate_audit")
            parts.append(d)
        if not parts:
            return pd.DataFrame()
        return pd.concat(parts, ignore_index=True, sort=False)

    def _export_cleaning_artifacts(self) -> None:
        """Preserve the cleaned dataset and the existing cleaning audit files."""
        out_dir = Path(self.output_root) / "cleaning"
        out_dir.mkdir(parents=True, exist_ok=True)
        df = self.df_rowfiltered
        export_cols = [
            col for col in df.columns
            if (spec := self.schema_finalized.get(col)) is None
            or (spec.keep and spec.kind != "skip")
        ]
        df.loc[:, export_cols].to_csv(out_dir / "cleaned.csv", index=False)

        summary = self._build_cleaning_summary(
            source_files=self.df_precleaning.attrs.get("source_files"),
            n_rows_final=len(df),
            n_columns_raw=self.df_precleaning.shape[1],
            n_columns_after_schema=df.shape[1],
        )
        summary.to_csv(out_dir / "cleaning_summary.csv", index=False)
        log = self._build_cleaning_log()
        if not log.empty:
            log.to_csv(out_dir / "cleaning_log.csv", index=False)

    def _drop_log_for_export(self) -> list[dict]:
        """Map row-filter counts to the existing cleaning audit format."""
        entries: list[dict] = []
        for _, row in self.row_filter_log.iterrows():
            entries.append({
                "reason": row["name"],
                "criterion": row["note"],
                "n_before": int(row["rows_before"]),
                "n_dropped": int(row["rows_removed"]),
                "n_remaining": int(row["rows_after"]),
            })
        return entries

    def _apply_row_filter(
        self,
        df: pd.DataFrame,
        log: list[dict],
        row_filter: "RowFilter",
        ) -> pd.DataFrame:
        """Apply one active rule and log its effect, including skipped rules."""
        rows_before = len(df)
        if row_filter.active:
            mask = row_filter.keep(df)
            if len(mask) != rows_before:
                raise ValueError(
                    f"RowFilter {row_filter.name!r}: keep mask length {len(mask)} "
                    f"!= len(df) {rows_before}"
                )
            df = df.loc[mask].copy()
            for col in df.select_dtypes(include="category").columns:
                df[col] = df[col].cat.remove_unused_categories()

        log.append({
            "name": row_filter.name,
            "active": bool(row_filter.active),
            "rows_before": rows_before,
            "rows_after": len(df),
            "rows_removed": rows_before - len(df),
            "note": row_filter.note,
        })
        return df

    def _record_row_filters(self, log: list[dict]) -> None:
        """Combine year and row filters for display and the saved audit."""
        self.row_filter_log = pd.concat(
            [self.cohort_year_log, pd.DataFrame(log)], ignore_index=True,
        )
        self.drop_log = self._drop_log_for_export()

    #🟧🟧🟧 FUNCTIONALITY
    @dataclass
    class RowFilter:
        """Keep rows where ``keep(df)`` is True. Set ``active=False`` to skip."""

        name: str
        keep: Callable[[pd.DataFrame], pd.Series]
        note: str  # human-readable rule text for audit logs
        active: bool = True

    def apply_row_filters(self, filters: list[RowFilter]):
        """Apply notebook rules in order, record their effects, and save results."""
        df = self.df_yearfiltered
        log: list[dict] = []
        for row_filter in filters:
            df = self._apply_row_filter(df, log, row_filter)
        self.df_rowfiltered = df
        self._record_row_filters(log)
        self._export_cleaning_artifacts()
        return

    def _flow(self) -> dict:
        """Patient flow from the active row filters: records in, each exclusion with its criterion, patients kept."""
        if self.row_filter_log is None:
            raise ValueError("No row filters yet; call apply_row_filters() first.")
        log = self.row_filter_log.loc[self.row_filter_log["active"].astype(bool)]
        return {"identified": int(log["rows_before"].iloc[0]), "included": int(log["rows_after"].iloc[-1]),
                "exclusions": [(str(note or name), int(removed)) for name, note, removed
                               in zip(log["name"], log["note"], log["rows_removed"]) if removed > 0]}

    @property
    def flowchart(self):
        """The patient flowchart in the general profile; ``plots.plot_flowchart(cleaning)`` also gives title and legend."""
        from heavy_machinery.design import YlivertainenPlotStyle
        return YlivertainenPlotStyle(profile="general").plot_flowchart(self)[0]


    #🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧 DERIVATION

    #🟧🟧🟧 HELPERS
    _DERIVATION_LOG_COLUMNS = [
        "name", "sources", "formula", "kind", "note", "levels",
        "ordered", "status", "rows_missing", "error",
        ]

    def _validate_derivation(self, spec, df, duplicate_names) -> None:
        if not spec.name or spec.name in duplicate_names:
            raise ValueError("Column name must be nonempty and unique among definitions")
        if spec.name in df.columns:
            raise ValueError("Column already exists; derivations must create new columns")
        missing = [col for col in spec.sources if col not in df.columns]
        if missing:
            raise ValueError(f"Missing source columns: {missing}")
        if not callable(spec.formula):
            raise TypeError("Formula must be callable")
        if not spec.formula_text.strip():
            raise ValueError("formula_text is required for the audit")
        if spec.kind not in {"continuous", "count", "binary", "nominal", "ordinal", "datetime", "timedelta", "text"}:
            raise ValueError(f"Unsupported derived column kind: {spec.kind}")
        if spec.kind == "ordinal" and (not spec.ordered or spec.levels is None):
            raise ValueError("Ordinal columns require levels and ordered=True")
        if spec.ordered and spec.kind != "ordinal":
            raise ValueError("ordered=True requires kind='ordinal'")
        if spec.levels is not None and spec.kind not in {"nominal", "ordinal"}:
            raise ValueError("levels applies to nominal and ordinal columns only")

    def _calculate_derivation(self, spec, df) -> pd.Series:
        # A copy prevents a formula from modifying its source dataframe in place.
        result = spec.formula(df.copy(deep=True))
        if not isinstance(result, pd.Series) or not result.index.equals(df.index):
            raise ValueError("Formula must return a Series with the same index as the input")
        if spec.kind in {"nominal", "ordinal"}:
            if spec.levels is not None:
                if result.dropna().isin(spec.levels).eq(False).any():
                    raise ValueError("Formula returned values outside the declared levels")
            dtype = pd.CategoricalDtype(categories=spec.levels, ordered=spec.ordered)
            return result.astype(dtype)
        if spec.kind in {"continuous", "count"}:
            result = pd.to_numeric(result, errors="raise")
            if not np.isfinite(result.dropna()).all():
                raise ValueError("Formula returned infinite values")
            return result.astype("Float64" if spec.kind == "continuous" else "Int64")
        if spec.kind == "datetime":
            return pd.to_datetime(result, errors="raise")
        if spec.kind == "timedelta":
            return self._coerce_timedelta(result, errors="raise")
        return result.astype("boolean" if spec.kind == "binary" else "string")

    def _run_derivation(self, spec, df, schema, duplicate_names) -> dict:
        entry = {
            "name": spec.name, "sources": list(spec.sources),
            "formula": spec.formula_text, "kind": spec.kind, "note": spec.note,
            "levels": spec.levels, "ordered": spec.ordered,
            "status": "skipped",
            "rows_missing": pd.NA, "error": "",
        }
        try:
            self._validate_derivation(spec, df, duplicate_names)
            result = self._calculate_derivation(spec, df)
            df[spec.name] = result
            schema[spec.name] = ColSpec(
                name=spec.name, kind=spec.kind, note=spec.note,
                ordered_levels=spec.levels if spec.ordered else None,
            )
            entry.update(status="created", rows_missing=int(result.isna().sum()))
        except Exception as error:
            # Record each user formula's failure so later definitions are checked too.
            entry.update(status="error", error=f"{type(error).__name__}: {error}")
        return entry

    def _save_derivation_log(self, entries) -> None:
        self.derivation_log = pd.DataFrame(entries, columns=self._DERIVATION_LOG_COLUMNS)
        self.derivation_log["rows_missing"] = self.derivation_log["rows_missing"].astype("Int64")
        saved = self.derivation_log.copy()
        for col in ("sources", "levels"):
            saved[col] = saved[col].map(lambda value: json.dumps(value, ensure_ascii=False))
        directory = Path(self.output_root) / "cleaning"
        directory.mkdir(parents=True, exist_ok=True)
        saved.to_csv(directory / "derivation_log.csv", index=False)

    #🟧🟧🟧 FUNCTIONALITY
    def apply_derivations(self, derivations: list[DERIVE]) -> pd.DataFrame:
        """Derive from row-filtered data, saving the full audit."""
        self.df_postderivation = None
        self.schema_derived = None
        if self.df_rowfiltered is None:
            raise ValueError("Run row filtering first")
        out = self.df_rowfiltered.copy(deep=True)
        schema = dict(self.schema_finalized)
        names = [spec.name for spec in derivations]
        duplicates = {name for name in names if names.count(name) > 1}
        entries = [self._run_derivation(spec, out, schema, duplicates) for spec in derivations]
        self._save_derivation_log(entries)
        failures = self.derivation_log.status.eq("error")
        if failures.any():
            raise ValueError("Derivation errors; inspect cleaning.derivation_log or derivation_log.csv")
        self.df_postderivation, self.schema_derived = out, schema
        return out


#🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧
