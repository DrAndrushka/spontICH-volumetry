"""Fill the gaps in the cohort with formal multiple imputation (R ``mice``).

``YlivertainenMICE(cleaning, missingness=...)``: ``run()`` hands the table to
``scripts/run_mice.R`` and saves ``m`` completed datasets plus diagnostics in
``OUTPUT_THAT_WORKS/missingness/mice/``; ``load()`` reuses a saved set only when it
matches the current inputs, settings and code. The models pool the ``m`` datasets
with Rubin's rules.
"""

from __future__ import annotations

from heavy_machinery import OUTPUT_ROOT, STUDY_ROOT
from library_of_stones import settings as study_settings
import hashlib
import dataclasses
from types import CodeType
import tempfile
import time
from contextlib import contextmanager
import json
import os
import signal
import platform
import shutil
import subprocess
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd

from library_of_stones.end_schema import ColSpec



UNIMPUTED_DATASET_NAME = "unimputed_df.parquet"
DATASETS_MANIFEST_NAME = "manifest.json"

# ---------------------------------------------------------------------------
# Formal mixed-type MICE (R ``mice`` engine)
# ---------------------------------------------------------------------------
#
# Each incomplete variable receives a model appropriate to its declared kind:
#     continuous -> pmm        count   -> pmm        binary  -> logreg
#     nominal    -> polyreg    ordinal -> polr
# mice() runs ``m`` chains in parallel, one per completed dataset; the spread
# between them carries the imputation uncertainty into Rubin pooling.
# The numeric algorithm lives entirely in ``scripts/run_mice.R``; Python only
# orchestrates the exchange, restoration, validation, and manifest.

_MICE_METHOD_BY_KIND: dict[str, str] = {
    "continuous": "pmm",
    "count": "pmm",
    "binary": "logreg",
    "nominal": "polyreg",
    "ordinal": "polr",
}
_MICE_IMPUTABLE_KINDS = frozenset(_MICE_METHOD_BY_KIND)
_MICE_EXCLUDED_KINDS = frozenset({"id", "text", "datetime", "timedelta", "skip"})

MICE_ROW_ID = "__mice_row_id__"
_R_SCRIPT = Path(__file__).resolve().parent / "scripts" / "run_mice.R"
_RENV_LOCK = Path(__file__).resolve().parent.parent / "renv.lock"
_MICE_RUN_SUBDIR = "r_run"
# Bump for changes to module constants that change completed values. The code of the
# functions in _value_functions(), inputs, settings, formulas and the R script are
# fingerprinted separately; reporting/diagnostics need no bump.
MICE_CALCULATION_VERSION = 1



class YlivertainenMICE:
    def __init__(self, table, schema=None, missingness=None, *, m, max_iter,
                 nested_resamples=0, nested_m=None, nested_iter=None, cores=None, target=None, positive_when=None):
        # sizes come from the notebook's 🎛️ run-settings cell; no study defaults here
        if nested_resamples and (nested_m is None or nested_iter is None):
            raise ValueError("Nested MICE needs nested_m and nested_iter (set them in the 🎛️ run-settings cell).")
        project_input = hasattr(table, "df_postderivation")
        self.validation_schema = None
        self.settings = dict(m=m, max_iter=max_iter, random_state=study_settings.MICE_SEED,
                             analysis_outcome=None, derivations=None,
                             post_impute_transform=None, predictor_exclusions=(), positive_when=positive_when)
        if project_input:
            if (table.df_postderivation is None or table.schema_derived is None
                    or not getattr(missingness, "ready_for_mice", False)
                    or getattr(missingness, "policy", None) is None):
                raise ValueError("Complete derivation and missingness classification first.")
            from library_of_stones.derivations import DERIVATIONS
            from library_of_stones.pandera_valid import schema as validation_schema
            self.validation_schema = validation_schema
            if not target:
                raise ValueError("Pass target=TARGET: the analysis outcome stays in the imputation model.")
            self.settings.update(analysis_outcome=target, derivations=DERIVATIONS)
            schema = table.schema_derived
            table = table.df_postderivation
        if schema is None or missingness is None:
            raise ValueError("Supply cleaning and missingness, or table, schema and missingness.")
        self.df_premice = table.copy()
        self.schema = dict(schema)
        self.missingness = missingness
        self.output_root = OUTPUT_ROOT
        self.imputed_frames = None
        # Nested check: run() also imputes every validation resample; 0 resamples skips it.
        self.nested = dict(resamples=int(nested_resamples), m=nested_m and int(nested_m),
                           max_iter=nested_iter and int(nested_iter), cores=cores)
        self.nested_imputations = None

    #🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧 R MICE
    #🟧🟧🟧 HELPERS




    @staticmethod
    def _mice_dataset_dir(output_root: Path | str) -> Path:
        return Path(output_root) / "missingness" / "mice"

    @staticmethod
    def _datasets_dir(output_root: Path | str) -> Path:
        return Path(output_root) / "datasets"

    @staticmethod
    def _prepare_datasets_dir(output_root: Path | str) -> Path:
        """Reset ``OUTPUT_THAT_WORKS/datasets/`` (delete if present, then recreate)."""
        datasets_dir = YlivertainenMICE._datasets_dir(output_root)
        if datasets_dir.exists():
            shutil.rmtree(datasets_dir)
        datasets_dir.mkdir(parents=True, exist_ok=True)
        return datasets_dir

    @staticmethod
    def _write_datasets_manifest(output_root: Path | str, manifest: dict[str, Any]) -> None:
        manifest_path = YlivertainenMICE._datasets_dir(output_root) / DATASETS_MANIFEST_NAME
        manifest_path.write_text(
            json.dumps(manifest, indent=2, default=str),
            encoding="utf-8",
        )

    @staticmethod
    def _save_dataset_parquet(
        df: pd.DataFrame,
        path: Path,
        *,
        dtype_reference: pd.DataFrame | None = None,
        ) -> None:
        """Write parquet and assert column dtypes survive the roundtrip."""
        label = path.name
        if dtype_reference is not None:
            YlivertainenMICE._assert_frame_dtypes_match(
                dtype_reference, df, context=f"{label} pre-save",
            )

        dtype_spec = YlivertainenMICE._dtype_manifest(df)
        df.to_parquet(path, index=False, engine="pyarrow")
        roundtrip = YlivertainenMICE._apply_dtype_manifest(
            pd.read_parquet(path, engine="pyarrow"),
            dtype_spec,
        )
        YlivertainenMICE._assert_frame_dtypes_match(
            df, roundtrip, context=f"{label} parquet roundtrip",
        )

    @staticmethod
    def _stage_unimputed_dataset(df: pd.DataFrame, output_root: Path | str) -> Path:
        """Wipe ``OUTPUT_THAT_WORKS/datasets/`` and write ``unimputed_df.parquet`` (the unimputed cohort snapshot read by the real-data tests)."""
        datasets_dir = YlivertainenMICE._prepare_datasets_dir(output_root)
        path = datasets_dir / UNIMPUTED_DATASET_NAME
        YlivertainenMICE._save_dataset_parquet(df, path)
        YlivertainenMICE._write_datasets_manifest(output_root, {
            "saved_at": datetime.now(UTC).isoformat(),
            "unimputed": UNIMPUTED_DATASET_NAME,
            "dtypes": YlivertainenMICE._dtype_manifest(df),
        })
        YlivertainenMICE._report(f"💾 Saved unimputed cohort →\n{YlivertainenMICE._report_path(path)}")
        return path

    @staticmethod
    def _serialize_category(value: Any) -> Any:
        if pd.isna(value):
            return {"__dtype__": "null"}
        if isinstance(value, bool):
            return {"__dtype__": "bool", "value": value}
        if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
            return {"__dtype__": "int", "value": int(value)}
        if isinstance(value, (float, np.floating)):
            return {"__dtype__": "float", "value": float(value)}
        if isinstance(value, (pd.Timestamp, np.datetime64)):
            ts = pd.Timestamp(value)
            return {"__dtype__": "datetime", "value": ts.isoformat()}
        return {"__dtype__": "str", "value": str(value)}

    @staticmethod
    def _deserialize_category(item: Any) -> Any:
        if not isinstance(item, dict) or "__dtype__" not in item:
            return item
        kind = item["__dtype__"]
        if kind == "null":
            return pd.NA
        if kind == "bool":
            return bool(item["value"])
        if kind == "int":
            return int(item["value"])
        if kind == "float":
            return float(item["value"])
        if kind == "datetime":
            return pd.Timestamp(item["value"])
        return str(item["value"])

    @staticmethod
    def _serialize_categories(categories: Sequence[Any]) -> list[Any]:
        return [YlivertainenMICE._serialize_category(c) for c in categories]

    @staticmethod
    def _deserialize_categories(items: Sequence[Any]) -> list[Any]:
        return [YlivertainenMICE._deserialize_category(item) for item in items]

    @staticmethod
    def _datetime_unit(dtype: Any) -> str:
        unit, _count = np.datetime_data(dtype)
        return str(unit)

    @staticmethod
    def _dtype_manifest(df: pd.DataFrame) -> dict[str, Any]:
        spec: dict[str, Any] = {}
        for col in df.columns:
            dt = df[col].dtype
            if isinstance(dt, pd.CategoricalDtype):
                spec[col] = {
                    "kind": "categorical",
                    "categories": YlivertainenMICE._serialize_categories(dt.categories),
                    "ordered": bool(dt.ordered),
                }
            elif dt == "boolean" or str(dt) == "boolean":
                spec[col] = {"kind": "boolean"}
            elif isinstance(dt, pd.Float64Dtype) or str(dt) == "Float64":
                spec[col] = {"kind": "Float64"}
            elif isinstance(dt, pd.Int64Dtype) or str(dt) == "Int64":
                spec[col] = {"kind": "Int64"}
            elif pd.api.types.is_datetime64_any_dtype(dt):
                spec[col] = {"kind": "datetime64", "unit": YlivertainenMICE._datetime_unit(dt)}
            elif pd.api.types.is_string_dtype(dt):
                spec[col] = {"kind": "string"}
            elif dt == np.dtype("bool"):
                spec[col] = {"kind": "boolean"}
            else:
                spec[col] = {"kind": str(dt)}

        return spec

    @staticmethod
    def _apply_dtype_manifest(df: pd.DataFrame, spec: dict[str, Any]) -> pd.DataFrame:
        out = df.copy()
        for col, info in spec.items():
            if col not in out.columns:
                continue
            kind = info.get("kind") if isinstance(info, dict) else info
            if kind == "categorical":
                cats = YlivertainenMICE._deserialize_categories(info["categories"])
                out[col] = pd.Categorical(
                    out[col],
                    categories=cats,
                    ordered=bool(info.get("ordered", False)),
                )
            elif kind == "Float64":
                out[col] = out[col].astype("Float64")
            elif kind == "Int64":
                out[col] = out[col].astype("Int64")
            elif kind == "boolean":
                out[col] = out[col].astype("boolean")
            elif kind == "datetime64":
                unit = info.get("unit", "ns")
                out[col] = pd.to_datetime(out[col]).astype(f"datetime64[{unit}]")
            elif kind == "string":
                out[col] = out[col].astype("string")
            elif kind in ("int64", "int32", "int16", "int8", "uint64", "uint32", "uint16", "uint8"):
                out[col] = out[col].astype(kind)
            elif kind == "float64":
                out[col] = out[col].astype("float64")
            elif kind == "object":
                out[col] = out[col].astype("object")   
        return out

    @staticmethod
    def _dtypes_equivalent(expected: Any, actual: Any) -> bool:
        if isinstance(expected, pd.CategoricalDtype) and isinstance(actual, pd.CategoricalDtype):
            return (
                expected.ordered == actual.ordered
                and len(expected.categories) == len(actual.categories)
                and all(
                    (pd.isna(e) and pd.isna(a)) or e == a
                    for e, a in zip(expected.categories, actual.categories)
                )
            )
        if pd.api.types.is_string_dtype(expected) and pd.api.types.is_string_dtype(actual):
            return True
        if expected == np.dtype("bool") or isinstance(expected, pd.BooleanDtype):
            return actual == np.dtype("bool") or isinstance(actual, pd.BooleanDtype)
        if pd.api.types.is_datetime64_any_dtype(expected) and pd.api.types.is_datetime64_any_dtype(actual):
            return YlivertainenMICE._datetime_unit(expected) == YlivertainenMICE._datetime_unit(actual)
        return expected == actual

    @staticmethod
    def _assert_frame_dtypes_match(
        reference: pd.DataFrame,
        frame: pd.DataFrame,
        *,
        context: str = "",
        ) -> None:
        """Assert every column dtype matches ``reference`` (for multivariate safety)."""
        prefix = f"{context}: " if context else ""
        assert list(frame.columns) == list(reference.columns), (
            f"{prefix}column order mismatch"
        )
        mismatches: list[str] = []
        for col in reference.columns:
            expected = reference[col].dtype
            actual = frame[col].dtype
            if not YlivertainenMICE._dtypes_equivalent(expected, actual):
                mismatches.append(f"{col}: expected {expected!r}, got {actual!r}")
        assert not mismatches, f"{prefix}dtype mismatch — " + "; ".join(mismatches)

    @staticmethod
    def _dtype_template(columns: Sequence[str], spec: dict[str, Any]) -> pd.DataFrame:
        """Empty frame carrying the manifest dtypes for post-load validation."""
        data: dict[str, pd.Series] = {}
        for col in columns:
            info = spec.get(col)
            if not isinstance(info, dict):
                data[col] = pd.Series([], dtype="object")
                continue
            kind = info.get("kind")
            if kind == "categorical":
                data[col] = pd.Categorical(
                    [],
                    categories=YlivertainenMICE._deserialize_categories(info["categories"]),
                    ordered=bool(info.get("ordered", False)),
                )
            elif kind == "Float64":
                data[col] = pd.Series([], dtype="Float64")
            elif kind == "Int64":
                data[col] = pd.Series([], dtype="Int64")
            elif kind == "boolean":
                data[col] = pd.Series([], dtype="boolean")
            elif kind == "datetime64":
                unit = info.get("unit", "ns")
                data[col] = pd.Series([], dtype=f"datetime64[{unit}]")
            elif kind == "string":
                data[col] = pd.Series([], dtype="string")
            else:
                data[col] = pd.Series([], dtype=kind)
        return pd.DataFrame(data)

    @staticmethod
    def _save_imputed_frames(
        frames: Sequence[pd.DataFrame],
        output_root: Path | str = OUTPUT_ROOT,
        *,
        metadata: dict[str, Any] | None = None,
        ) -> Path:
        """Save all the filled copies (one parquet each) plus the manifest receipt."""
        if not frames:
            raise ValueError("MICE: no frames to save")

        mice_dir = YlivertainenMICE._mice_dataset_dir(output_root)
        mice_dir.mkdir(parents=True, exist_ok=True)

        reference = frames[0]
        dtype_spec = YlivertainenMICE._dtype_manifest(reference)
        frame_names: list[str] = []
        for i, frame in enumerate(frames, start=1):
            name = f"imputed_{i:03d}.parquet"
            path = mice_dir / name
            YlivertainenMICE._save_dataset_parquet(
                frame,
                path,
                dtype_reference=reference,
            )
            frame_names.append(name)

        manifest: dict[str, Any] = {
            "saved_at": datetime.now(UTC).isoformat(),
            "m": len(frames),
            "n_rows": len(frames[0]),
            "columns": list(frames[0].columns),
            "frames": frame_names,
            "dtypes": dtype_spec,
        }
        if metadata:
            manifest.update(metadata)

        (mice_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2, default=str),
            encoding="utf-8",
        )
        YlivertainenMICE._report(f"💾 Saved {len(frames)} imputed frames →\n{YlivertainenMICE._report_path(mice_dir)}")
        return mice_dir

    @staticmethod
    def _load_imputed_frames(output_root: Path | str = OUTPUT_ROOT) -> list[pd.DataFrame]:
        """Re-load all the filled copies from disk, with original column types intact."""
        mice_dir = YlivertainenMICE._mice_dataset_dir(output_root)
        manifest_path = mice_dir / "manifest.json"

        if not manifest_path.exists():
            raise FileNotFoundError(f"No MICE manifest at {manifest_path}. Run mice.run() first.")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        frame_names = manifest.get("frames") or []
        dtype_spec = manifest.get("dtypes") or {}
        columns = manifest.get("columns") or []

        if not frame_names:
            raise FileNotFoundError(
                f"No MICE parquet dataset at {mice_dir}. Run mice.run() first."
            )
        if not dtype_spec:
            raise FileNotFoundError(
                f"Missing dtype manifest at {manifest_path}. Re-run mice.run()."
            )

        dtype_template = YlivertainenMICE._dtype_template(columns or list(dtype_spec), dtype_spec)
        frames: list[pd.DataFrame] = []
        for name in frame_names:
            path = mice_dir / name
            if not path.exists():
                raise FileNotFoundError(f"Missing imputed frame: {path}")
            frame = YlivertainenMICE._apply_dtype_manifest(
                pd.read_parquet(path, engine="pyarrow"),
                dtype_spec,
            )
            YlivertainenMICE._assert_frame_dtypes_match(dtype_template, frame, context=f"{name} post-load")
            frames.append(frame)

        return frames

    @staticmethod
    def _read_mice_manifest(output_root: Path | str = OUTPUT_ROOT) -> dict[str, Any]:
        """Read the little receipt saved next to the imputed data (empty if none).

        The manifest records how the data was filled — which method, how many copies,
        and whether it's valid for pooling.
        """
        manifest_path = YlivertainenMICE._mice_dataset_dir(output_root) / "manifest.json"
        if not manifest_path.exists():
            return {}
        try:
            return json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            return {}

    @staticmethod
    def _mice_method_for_kind(kind: str) -> str:
        """Pick the right fill-in model for a field type (continuous → pmm, etc.)."""
        try:
            return _MICE_METHOD_BY_KIND[kind]
        except KeyError as exc:
            raise ValueError(
                f"No formal-MICE method for kind {kind!r}; expected one of "
                f"{sorted(_MICE_IMPUTABLE_KINDS)}"
            ) from exc

    @staticmethod
    def _declared_levels(series: pd.Series, spec: ColSpec) -> list[Any]:
        """Declared category levels for a binary/nominal/ordinal column."""
        dtype = series.dtype
        if isinstance(dtype, pd.CategoricalDtype):
            return list(dtype.categories)
        if spec.ordered_levels:
            return list(spec.ordered_levels)
        observed = series.dropna().unique().tolist()
        if spec.kind == "binary" and all(isinstance(v, (bool, np.bool_)) for v in observed):
            return [False, True]  # both levels, even when the kept rows show one (R then drops it as constant)
        try:
            return sorted(observed)
        except TypeError:
            return list(observed)

    @staticmethod
    def _r_token(value: Any) -> str:
        """String token written to CSV / declared as an R factor level."""
        if isinstance(value, bool):
            return "True" if value else "False"
        return str(value)

    @staticmethod
    def _classify_mice_columns(
        df: pd.DataFrame,
        schema: dict[str, ColSpec],
        *,
        analysis_outcome: str | None,
        derived_dependencies: Mapping[str, Sequence[str]],
        predictor_exclusions: Sequence[str],
    ) -> dict[str, Any]:
        """Partition columns into the R imputation matrix vs reattached extras.

        Returns a dict describing which columns go to R, which are dropped and
        reattached afterward, and the analysis-outcome source columns excluded as
        duplicate predictors.
        """
        derived_cols = [c for c in derived_dependencies if c in df.columns]
        non_outcome_derived = [c for c in derived_cols if c != analysis_outcome]

        outcome_source_cols: list[str] = []
        if analysis_outcome and analysis_outcome in derived_dependencies:
            outcome_source_cols = [
                c for c in derived_dependencies[analysis_outcome] if c in df.columns
            ]

        structural_excluded = [
            c for c, spec in schema.items()
            if spec.kind in _MICE_EXCLUDED_KINDS and c in df.columns
        ]
        # Columns dropped before R and reattached unchanged afterwards.
        dropped = []
        for col in df.columns:
            if (
                col in non_outcome_derived
                or col in outcome_source_cols
                or col in structural_excluded
            ):
                dropped.append(col)
        r_columns = [c for c in df.columns if c not in dropped]

        excl = [c for c in predictor_exclusions if c in r_columns]
        non_predictor_cols = [MICE_ROW_ID, *excl]

        return {
            "non_outcome_derived": non_outcome_derived,
            "outcome_source_cols": outcome_source_cols,
            "dropped": dropped,
            "r_columns": r_columns,
            "non_predictor_cols": non_predictor_cols,
        }

    @staticmethod
    def _build_mice_spec(
        df: pd.DataFrame,
        schema: dict[str, ColSpec],
        parts: dict[str, Any],
        *,
        m: int,
        max_iter: int,
        random_state: int,
        analysis_outcome: str | None,
        derived_dependencies: Mapping[str, Sequence[str]],
        where: pd.DataFrame | None = None,
    ) -> dict[str, Any]:
        """Assemble the JSON specification consumed by ``run_mice.R``.

        ``where`` marks the cells to fill (the missingness policy); without it every gap is one.
        A column gets a method only when it has cells to fill.
        """
        r_columns: list[str] = parts["r_columns"]
        kinds: dict[str, str] = {}
        r_types: dict[str, str] = {}
        levels: dict[str, list[str]] = {}
        methods: dict[str, str] = {}
        vars_with_missing: list[str] = []
        for col in r_columns:
            spec = schema.get(col)
            kind = spec.kind if spec else "continuous"
            kinds[col] = kind
            has_missing = bool(where[col].any() if where is not None else df[col].isna().any())

            if kind in ("continuous", "count"):
                r_types[col] = "numeric"
            elif kind == "binary":
                r_types[col] = "factor"
                levels[col] = [YlivertainenMICE._r_token(v) for v in YlivertainenMICE._declared_levels(df[col], spec)]
            elif kind == "nominal":
                r_types[col] = "factor"
                levels[col] = [YlivertainenMICE._r_token(v) for v in YlivertainenMICE._declared_levels(df[col], spec)]
            elif kind == "ordinal":
                r_types[col] = "ordered"
                levels[col] = [YlivertainenMICE._r_token(v) for v in YlivertainenMICE._declared_levels(df[col], spec)]
            else:
                # Defensive: any non-imputable kind that slipped through stays inert.
                r_types[col] = "numeric"

            # Method: empty for complete columns, the analysis outcome (never
            # imputed), and the row id; otherwise mapped from the declared kind.
            if col == MICE_ROW_ID or col == analysis_outcome or not has_missing:
                methods[col] = ""
            elif kind in _MICE_IMPUTABLE_KINDS:
                methods[col] = YlivertainenMICE._mice_method_for_kind(kind)
                vars_with_missing.append(col)
            else:
                methods[col] = ""
            if has_missing and not methods[col] and where is not None:
                raise ValueError(f"No imputation method for classified cells: {col}")

        return {
            "row_id_col": MICE_ROW_ID,
            "columns": r_columns,
            "kinds": kinds,
            "r_types": r_types,
            "levels": levels,
            "methods": methods,
            "vars_with_missing": vars_with_missing,
            "non_predictor_cols": parts["non_predictor_cols"],
            "derived_dependencies": {k: list(v) for k, v in derived_dependencies.items()},
            "m": int(m),
            "max_iter": int(max_iter),
            "seed": int(random_state),
        }

    @staticmethod
    def _write_r_input_csv(df: pd.DataFrame, r_columns: list[str], path: Path) -> str:
        """Write the R imputation matrix to CSV; return its sha256 hex digest."""
        out = df[r_columns].copy()
        out.insert(0, MICE_ROW_ID, np.arange(len(out), dtype="int64"))
        # Booleans must serialize as the declared factor tokens "True"/"False".
        for col in out.columns:
            if isinstance(out[col].dtype, pd.BooleanDtype) or out[col].dtype == bool:
                out[col] = out[col].map(
                    lambda v: ("" if pd.isna(v) else ("True" if bool(v) else "False"))
                )
        out.to_csv(path, index=False, na_rep="")
        return hashlib.sha256(path.read_bytes()).hexdigest()

    @staticmethod
    def _find_rscript() -> str | None:
        """Resolve Rscript; tolerate stale PATH (common on Windows after R install)."""
        env = os.environ.get("RSCRIPT")
        if env:
            path = Path(env)
            if path.is_file():
                return str(path)

        found = shutil.which("Rscript")
        if found:
            return found

        if platform.system() == "Windows":
            for base in (
                Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "R",
                Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / "R",
            ):
                if not base.is_dir():
                    continue
                for candidate in sorted(base.glob("R-*/bin/Rscript.exe"), reverse=True):
                    return str(candidate)
        return None

    @staticmethod
    def _check_r_environment(lock: Path = _RENV_LOCK) -> str:
        """Verify Rscript + ``mice`` + ``jsonlite``, and that mice and R match ``renv.lock``; return Rscript path."""
        rscript = YlivertainenMICE._find_rscript()
        install_hint = (
            "\n\nFormal MICE requires R and the R packages mice and jsonlite.\n\n"
            "Install in R:\n"
            'install.packages(c("mice", "jsonlite"))'
        )
        if rscript is None:
            raise RuntimeError("Rscript was not found on PATH." + install_hint)

        probe = (
            'ok <- all(c('
            'requireNamespace("mice", quietly=TRUE), '
            'requireNamespace("jsonlite", quietly=TRUE)));'
            'cat(if (ok) paste("OK", getRversion(), packageVersion("mice")) else "MISSING")'
        )
        result = subprocess.run(
            [rscript, "-e", probe],
            capture_output=True, text=True,
        )
        if "OK" not in (result.stdout or ""):
            raise RuntimeError(
                "Required R packages are missing (mice / jsonlite)."
                + install_hint
                + f"\n\nRscript stdout:\n{result.stdout}\nRscript stderr:\n{result.stderr}"
            )
        # Another mice version gives other imputations from the same seed; R's minor version can change glm.
        r_found, mice_found = result.stdout.split("OK", 1)[1].split()
        locked = json.loads(Path(lock).read_text(encoding="utf-8"))
        r_want, mice_want = locked["R"]["Version"], locked["Packages"]["mice"]["Version"]
        if mice_found != mice_want or r_found.split(".")[:2] != r_want.split(".")[:2]:
            raise RuntimeError(
                f"R {r_found} with mice {mice_found} found, but renv.lock pins R {r_want} with mice {mice_want}.\n"
                "Install the locked versions (in R, from the repo root: renv::restore()) and run again."
            )
        return rscript

    @staticmethod
    def _frames_from_r(paths, df, r_columns, parts, post_impute_transform, spec, derived_dependencies, where):
        """Typed, checked completed frames from R's CSVs, rows aligned to ``df``."""
        # Reattach only columns that never went to R and are not recomputed:
        # structural (id/text/datetime/skip) and the analysis outcome's source
        # columns. Non-outcome derived columns are recomputed by the DERIVE replay
        # (or ``post_impute_transform`` for tables without DERIVE); with neither,
        # they are reattached unchanged so the frame stays complete.
        reattach_cols: list[str] = [
            c for c in parts["dropped"] if c not in parts["non_outcome_derived"]
        ]
        if post_impute_transform is None:
            reattach_cols = list(parts["dropped"])
        frames: list[pd.DataFrame] = []
        for path in paths:
            raw = YlivertainenMICE._read_r_csv(path)
            if MICE_ROW_ID not in raw.columns:
                raise RuntimeError(f"{path.name}: missing {MICE_ROW_ID} column")
            raw[MICE_ROW_ID] = raw[MICE_ROW_ID].astype(int)
            raw = raw.sort_values(MICE_ROW_ID).reset_index(drop=True)
            order = raw[MICE_ROW_ID].to_numpy()
            raw = raw.drop(columns=[MICE_ROW_ID])
            frame = YlivertainenMICE._restore_r_frame(raw, df, r_columns)
            frame.index = df.index[order]
            # Reattach columns that never went to R, aligned by original row order.
            # Use the original Series (re-indexed positionally) so categorical /
            # Int64 / boolean / datetime dtypes survive — .to_numpy() would flatten
            # categoricals to plain str and break Pandera/dtype checks.
            for col in reattach_cols:
                reattached = df[col].iloc[order].copy()
                reattached.index = frame.index
                frame[col] = reattached
            frame = frame.reindex(columns=[c for c in df.columns if c in frame.columns])
            if post_impute_transform is not None:
                frame = post_impute_transform(frame)
            frame = frame.reindex(columns=df.columns)
            frames.append(frame)

        for idx, frame in enumerate(frames, start=1):
            YlivertainenMICE._validate_proper_mice_frame(
                df, frame, idx=idx,
                r_columns=r_columns,
                vars_with_missing=spec["vars_with_missing"],
                derived_dependencies=derived_dependencies,
                where=where,
            )
        return frames

    @staticmethod
    def _run_r_mice(rscript: str, run_dir: Path) -> None:
        """Invoke ``run_mice.R`` on ``run_dir``, streaming its progress live.

        R writes per-step progress to stderr (unbuffered) and a final summary to
        stdout; both are merged and printed line by line so the notebook shows each
        phase in real time. UTF-8 decoding keeps the emoji/em-dash glyphs intact.
        """
        if not _R_SCRIPT.exists():
            raise FileNotFoundError(f"Missing R engine script: {_R_SCRIPT}")
        proc = subprocess.Popen(
            [rscript, str(_R_SCRIPT), str(run_dir)],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            start_new_session=True,  # its own process group, so a kill also reaches R's parallel workers
        )
        captured: list[str] = []
        assert proc.stdout is not None
        try:
            for raw_line in proc.stdout:
                line = raw_line.rstrip("\n")
                captured.append(line)
                if line.strip():
                    YlivertainenMICE._report(f"   {line}")
        except BaseException:
            # A stopped cell must not leave R running on every core under the next run.
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
            raise
        returncode = proc.wait()
        if returncode != 0:
            raise RuntimeError(
                f"run_mice.R failed (exit {returncode}).\n\n--- output ---\n"
                + "\n".join(captured)
            )

    @staticmethod
    def _restore_r_frame(
        frame: pd.DataFrame,
        original: pd.DataFrame,
        r_columns: list[str],
    ) -> pd.DataFrame:
        """Restore Python dtypes for columns returned by R (string tokens → typed)."""
        out = frame.copy()
        for col in r_columns:
            if col not in out.columns:
                continue
            odt = original[col].dtype
            s = out[col]
            if isinstance(odt, pd.CategoricalDtype):
                cats = list(odt.categories)
                token_map = {YlivertainenMICE._r_token(c): c for c in cats}
                mapped = s.map(lambda v: token_map.get(YlivertainenMICE._r_token(v), pd.NA)
                               if not pd.isna(v) else pd.NA)
                out[col] = pd.Categorical(mapped, categories=cats, ordered=odt.ordered)
            elif isinstance(odt, pd.BooleanDtype) or odt == bool:
                out[col] = s.map(YlivertainenMICE._to_bool).astype("boolean")
            elif isinstance(odt, pd.Int64Dtype):
                out[col] = pd.to_numeric(s, errors="coerce").round().astype("Int64")
            elif isinstance(odt, pd.Float64Dtype):
                out[col] = pd.to_numeric(s, errors="coerce").astype("Float64")
            elif pd.api.types.is_float_dtype(odt):
                out[col] = pd.to_numeric(s, errors="coerce").astype(odt)
            elif pd.api.types.is_integer_dtype(odt):
                out[col] = pd.to_numeric(s, errors="coerce").round().astype(odt)
        return out

    @staticmethod
    def _read_r_csv(path: Path) -> pd.DataFrame:
        """Read R's output as text (like R's colClasses='character'); only empty fields are NA.

        Letting pandas guess types would turn a category label "2" into 2.0, which then
        matches no declared level and silently becomes NA.
        """
        return pd.read_csv(path, dtype=str, keep_default_na=False, na_values=[""])

    @staticmethod
    def _to_bool(value: Any) -> Any:
        if pd.isna(value):
            return pd.NA
        if isinstance(value, (bool, np.bool_)):
            return bool(value)
        token = str(value).strip().lower()
        if token in ("true", "1", "1.0", "yes"):
            return True
        if token in ("false", "0", "0.0", "no"):
            return False
        return pd.NA

    @staticmethod
    def _validate_proper_mice_frame(
        original: pd.DataFrame,
        frame: pd.DataFrame,
        *,
        idx: int,
        r_columns: list[str],
        vars_with_missing: list[str],
        derived_dependencies: Mapping[str, Sequence[str]],
        where: pd.DataFrame,
    ) -> None:
        """Structural checks per completed frame (Pandera is run separately)."""
        tag = f"proper MICE frame {idx}"
        assert list(frame.columns) == list(original.columns), f"{tag}: column mismatch"
        assert len(frame) == len(original), f"{tag}: row count mismatch"
        assert frame.index.equals(original.index), f"{tag}: row identity changed"

        # Observed values unchanged; intended missing cells filled.
        for col in r_columns:
            observed = original[col].notna()
            if isinstance(original[col].dtype, pd.CategoricalDtype):
                same = (frame.loc[observed, col].astype("object")
                        .reset_index(drop=True)
                        .equals(original.loc[observed, col].astype("object")
                                .reset_index(drop=True)))
                assert same, f"{tag}, {col}: observed categorical values modified"
            else:
                o = original.loc[observed, col]
                f = frame.loc[observed, col]
                if pd.api.types.is_numeric_dtype(o):
                    assert np.allclose(
                        pd.to_numeric(o, errors="coerce").astype(float),
                        pd.to_numeric(f, errors="coerce").astype(float),
                        equal_nan=True,
                    ), f"{tag}, {col}: observed numeric values modified"
                else:
                    assert f.astype("object").reset_index(drop=True).equals(
                        o.astype("object").reset_index(drop=True)
                    ), f"{tag}, {col}: observed values modified"
            if col in vars_with_missing:
                assert not frame.loc[where[col], col].isna().any(), (
                    f"{tag}, {col}: imputable column still has missing cells"
                )

        for col in r_columns:
            structural = original[col].isna() & ~where[col]
            assert frame.loc[structural, col].isna().all(), f"{tag}, {col}: structural gaps filled"

        # Continuous/float values finite where present.
        for col in r_columns:
            if pd.api.types.is_float_dtype(frame[col].dtype) or isinstance(
                frame[col].dtype, pd.Float64Dtype
            ):
                vals = pd.to_numeric(frame[col], errors="coerce").dropna()
                assert np.isfinite(vals.astype(float)).all(), (
                    f"{tag}, {col}: non-finite imputed value"
                )

        # Derived columns must be internally consistent with their sources: the
        # callback must have (re)computed a value wherever every source is present.
        # A stale or un-recreated derived column would leave gaps here.
        for col, sources in derived_dependencies.items():
            if col not in frame.columns:
                continue
            present_sources = [s for s in sources if s in frame.columns]
            if not present_sources:
                continue
            sources_known = frame[present_sources].notna().all(axis=1)
            derived_missing = frame[col].isna() & sources_known
            assert not derived_missing.any(), (
                f"{tag}, {col}: derived value missing where sources "
                f"{present_sources} are present (not recreated from imputed source)"
            )

    @staticmethod
    def _one_value_overview(df: pd.DataFrame, columns: list[str], outcome: str | None) -> str:
        """The stop message for columns with gaps to fill but one observed value: counts overall and by outcome."""
        from heavy_machinery.design.general import prettify_label, prettify_level
        n = len(df)
        lines = [f"❌ MICE stopped: {len(columns)} column(s) to fill have one observed value, so R cannot impute them.",
                 "   Choose for each: fill its gaps in the study's awesome_recode.py, or set its kind to \"skip\" in",
                 "   end_schema.py so the study leaves the column out.", ""]
        for col in columns:
            s = df[col]
            observed, gaps = s.dropna(), int(s.isna().sum())
            level = prettify_level(observed.iloc[0], col) if len(observed) else "(none)"
            lines += [f"   {prettify_label(col)} ({col})",
                      f"     observed  {level}  {len(observed)} of {n} ({len(observed) / n:.0%})",
                      f"     missing      {gaps} of {n} ({gaps / n:.0%})"]
            if outcome:
                lines.append(f"     by {prettify_label(outcome)}:")
                for group in sorted(df[outcome].dropna().unique()):
                    rows = s[df[outcome] == group]
                    lines.append(f"       {prettify_level(group, outcome):<11} {level} {int(rows.notna().sum())}"
                                 f" · missing {int(rows.isna().sum())}")
            lines.append("")
        return "\n".join(lines)

    @staticmethod
    def _proper_mice_impute(
        df: pd.DataFrame,
        schema: dict[str, ColSpec],
        *,
        m: int,
        max_iter: int,
        random_state: int,
        output_root: Path | str | None = None,   # None = OUTPUT_ROOT; kept out of the default so moving the repo keeps the fingerprint
        analysis_outcome: str | None = None,
        derivations: list | None = None,
        post_impute_transform: Callable[[pd.DataFrame], pd.DataFrame] | None = None,
        predictor_exclusions: Sequence[str] = (),
        missingness,
        bootstrap: Mapping[str, Any] | None = None,
        positive_when: Mapping[str, str] | None = None,
    ) -> list[pd.DataFrame]:
        """★ The proper way to fill the blanks (formal MICE, run in R).

        Think of it as filling the table several times over. Each blank is estimated
        from the other columns, using the right tool for that kind of field:

            continuous / count  →  pmm      (borrow a real value from a similar patient)
            yes / no            →  logreg   (logistic regression)
            ``positive_when``   →  pmm among donors above 0 (a column that is 0 exactly when
                                    its yes/no sign is no, e.g. a volume and the finding present)
            unordered category  →  polyreg
            ordered grade       →  polr     (ordinal regression)

        It cycles through the incomplete fields ``max_iter`` times and produces ``m``
        completed tables. Where the tables disagree = the honest uncertainty, which
        the model later pools with Rubin's rules. This is the version valid for
        publication.

            df ─► write CSV+spec ─► Rscript run_mice.R ─► m filled tables
                                                           ─► restore types ─► recreate
                                                              derived cols ─► validate

        Needs R with the ``mice`` and ``jsonlite`` packages; Python calls it for you.

        Note: for analysis, the known outcome (the study's TARGET) is allowed to help
        predict missing findings. This must NOT be reused unchanged for a deployment
        calculator, where the outcome is exactly what's unknown.

        Returns the list of ``m`` completed dataframes.

        ``bootstrap`` = {"indices": B x n row positions, "m": draws, "cores": n} instead
        imputes every resample of the raw rows (same methods, predictors and mask; resample
        b seeded with ``random_state + b``) and returns {"frames": {b: [frames]}, "status": df},
        each frame indexed 0..n-1 in resample order. Nothing is saved; the caller saves.
        """
        output_root = OUTPUT_ROOT if output_root is None else output_root
        if df.empty:
            raise ValueError("MICE: input dataframe is empty")
        if m < 1 or max_iter < 1:
            raise ValueError("MICE: m and max_iter must be >= 1")
        if analysis_outcome is not None and analysis_outcome not in df.columns:
            raise ValueError(
                f"MICE: analysis_outcome {analysis_outcome!r} not in df"
            )

        # The ordered DERIVE definitions are replayed after each completed draw.
        replaying_formulas = bool(derivations) and post_impute_transform is None
        built = [item for item in derivations or [] if item.name in df.columns]
        derived_dependencies = {item.name: list(item.sources) for item in built}
        if replaying_formulas:
            post_impute_transform = partial(
                YlivertainenMICE._rederive, derivations=built,
                analysis_outcome=analysis_outcome,
            )

        where = YlivertainenMICE._policy_where(df, missingness, derived_dependencies)
        parts = YlivertainenMICE._classify_mice_columns(
            df, schema,
            analysis_outcome=analysis_outcome,
            derived_dependencies=derived_dependencies,
            predictor_exclusions=predictor_exclusions,
        )
        r_columns: list[str] = parts["r_columns"]
        if not r_columns:
            raise ValueError("MICE: no columns left for the R matrix")

        if analysis_outcome and df[analysis_outcome].isna().any():
            raise ValueError("The analysis outcome must be observed; it is never imputed.")
        if bootstrap is None:  # the nested run works in a temporary folder; no snapshot there
            YlivertainenMICE._stage_unimputed_dataset(df, output_root)
        mice_dir = YlivertainenMICE._mice_dataset_dir(output_root)
        mice_dir.mkdir(parents=True, exist_ok=True)
        run_dir = mice_dir / _MICE_RUN_SUBDIR
        if run_dir.exists():
            shutil.rmtree(run_dir)
        run_dir.mkdir(parents=True, exist_ok=True)

        input_path = run_dir / "input.csv"
        input_sha256 = YlivertainenMICE._write_r_input_csv(df, r_columns, input_path)

        spec = YlivertainenMICE._build_mice_spec(
            df, schema, parts,
            m=m, max_iter=max_iter, random_state=random_state,
            analysis_outcome=analysis_outcome,
            derived_dependencies=derived_dependencies,
            where=where[r_columns],
        )
        one_value = [col for col in spec["vars_with_missing"] if df[col].dropna().nunique() < 2]
        if one_value:  # R skips a constant column and leaves its gaps empty: the study decides instead
            raise ValueError(YlivertainenMICE._one_value_overview(df, one_value, analysis_outcome))
        where_r = where[r_columns].copy()
        excluded = [col for col in r_columns if (df[col].isna() & ~where_r[col]).any()]
        for target, drivers in missingness.policy["mar"].items():
            invalid = [col for col in drivers if col not in r_columns or col in excluded or col in predictor_exclusions]
            if target in r_columns and invalid:
                raise ValueError(f"MAR {target}: unavailable predictor columns: {invalid}")
        spec["incomplete_predictor_exclusions"] = excluded
        spec["missingness_policy"] = missingness.policy
        spec["where_file"] = "where.csv"
        where_r.insert(0, MICE_ROW_ID, np.arange(len(df)))
        where_r.to_csv(run_dir / "where.csv", index=False)
        spec["where_sha256"] = hashlib.sha256((run_dir / "where.csv").read_bytes()).hexdigest()
        if bootstrap is not None:
            indices = np.asarray(bootstrap["indices"], dtype=int)
            if indices.ndim != 2 or indices.shape[1] != len(df) or indices.min() < 0 or indices.max() >= len(df):
                raise ValueError("Bootstrap indices must be a B x n matrix of row positions.")
            np.savetxt(run_dir / "boot_index.csv", indices, fmt="%d", delimiter=",")
            spec["bootstrap"] = {"index_file": "boot_index.csv", "m": int(bootstrap["m"]),
                                 "cores": int(bootstrap.get("cores") or 1)}
        for col, sign in (positive_when or {}).items():
            if col not in r_columns or sign not in df.columns:
                raise ValueError(f"positive_when: {col} or {sign} is not in the data sent to R.")
            if not spec["methods"][col]:
                continue  # nothing to fill in this column
            yes = df[sign]
            if spec["methods"][col] != "pmm" or yes.isna().any():
                raise ValueError(f"positive_when: {col} must be a number filled by pmm and {sign} a complete yes/no.")
            if (where_r[col] & ~yes.astype(bool)).any():
                raise ValueError(f"positive_when: {col} has cells to fill where {sign} is not yes.")
            spec["methods"][col] = "pmm_positive"
        (run_dir / "mice_spec.json").write_text(
            json.dumps(spec, indent=2, default=str), encoding="utf-8",
        )

        rscript = YlivertainenMICE._check_r_environment()
        YlivertainenMICE._report(
            f"🧬 Formal mixed-type MICE (R mice) — m={m if bootstrap is None else int(bootstrap['m'])}, maxit={max_iter}, "
            f"{len(spec['vars_with_missing'])} incomplete variables…"
        )
        YlivertainenMICE._run_r_mice(rscript, run_dir)

        if bootstrap is not None:
            status = pd.read_csv(run_dir / "boot_status.csv", keep_default_na=False)
            resamples = {}
            for b, idx in enumerate(indices, start=1):
                if not bool(status.loc[status["resample"] == b, "ok"].iloc[0]):
                    continue
                rows = df.iloc[idx].reset_index(drop=True)
                rows_where = where.iloc[idx].reset_index(drop=True)
                paths = [run_dir / f"boot_{b:04d}_{i:03d}.csv" for i in range(1, int(bootstrap["m"]) + 1)]
                resamples[b] = YlivertainenMICE._frames_from_r(
                    paths, rows, r_columns, parts, post_impute_transform, spec, derived_dependencies, rows_where)
            return {"frames": resamples, "status": status}

        # --- reload completed datasets -----------------------------------------
        imputed_paths = sorted(run_dir.glob("imputed_*.csv"))
        if len(imputed_paths) != m:
            raise RuntimeError(
                f"MICE: expected {m} imputed CSVs, found "
                f"{len(imputed_paths)} in {run_dir}"
            )

        frames = YlivertainenMICE._frames_from_r(
            imputed_paths, df, r_columns, parts, post_impute_transform, spec, derived_dependencies, where)

        if replaying_formulas:
            rebuilt = [item.name for item in built if item.name != analysis_outcome]
            YlivertainenMICE._report(
                "🧮 DERIVED COLUMNS\n"
                f"✅ Recalculated {len(rebuilt)} derived column(s) in {len(frames)} imputed datasets")
        elif post_impute_transform is not None:
            YlivertainenMICE._report(
                f"🧮 POST-IMPUTATION PROCESSING\n✅ Applied the configured transformation to {len(frames)} datasets.")


        # --- diagnostics --------------------------------------------------------
        for artifact in ("logged_events.csv", "r_session.json"):
            if not (run_dir / artifact).exists():
                raise RuntimeError(f"MICE: R wrote no {artifact}; the run cannot be audited.")
        for artifact in (
            "methods.csv", "predictor_matrix.csv", "logged_events.csv",
            "chain_diagnostics.csv", "r_session.json",
        ):
            src = run_dir / artifact
            if src.exists():
                shutil.copy2(src, mice_dir / artifact)
        logged_path = mice_dir / "logged_events.csv"
        logged_events_count = int(len(pd.read_csv(logged_path)))
        if logged_events_count:
            YlivertainenMICE._report(
                f"⚠️  R mice recorded {logged_events_count} logged event(s) — "
                f"see {logged_path}"
            )

        r_session = json.loads((mice_dir / "r_session.json").read_text(encoding="utf-8"))

        # --- save + manifest ----------------------------------------------------
        metadata = {
            "method": "mice_fcs_mixed_type_r",
            "engine": "R mice",
            "proper_multiple_imputation": True,
            "rubin_pooling_supported": True,
            "assumption": "MAR conditional on included predictors",
            "methods_by_column": spec["methods"],
            "derived_dependencies": spec["derived_dependencies"],
            "analysis_outcome": analysis_outcome,
            "predictor_matrix_file": "predictor_matrix.csv",
            "m": m,
            "max_iter": max_iter,
            "seed": random_state,
            "r_version": r_session.get("r_version"),
            "mice_version": r_session.get("mice_version"),
            "jsonlite_version": r_session.get("jsonlite_version"),
            "input_sha256": input_sha256,
            "missingness_policy": spec.get("missingness_policy"),
            "where_sha256": spec.get("where_sha256"),
            "incomplete_predictor_exclusions": spec.get("incomplete_predictor_exclusions", []),
            "logged_events_count": logged_events_count,
        }
        YlivertainenMICE._save_imputed_frames(frames, output_root, metadata=metadata)
        YlivertainenMICE._report(
            f"🏁 Formal MICE complete — {len(frames)} completed datasets, "
            f"diagnostics in:\n{YlivertainenMICE._report_path(mice_dir)}"
        )
        return frames


    @staticmethod
    def _policy_where(df, missingness, derived_dependencies):
        from heavy_machinery.missingness import YlivertainenMissingness
        policy = getattr(missingness, "policy", None)
        YlivertainenMissingness._reject_mnar((policy or {}).get("mnar", []))
        if not missingness.ready_for_mice or policy is None:
            raise ValueError("Apply a valid missingness policy before running R MICE.")
        original = missingness._validated_frame
        if not original.index.equals(df.index) or any(col not in df for col in original):
            raise ValueError("Data changed since missingness validation; classify again.")
        if not original.equals(df[original.columns]):
            raise ValueError("Data changed since missingness validation; classify again.")
        unclassified = [col for col in df if col not in original and col not in derived_dependencies and df[col].isna().any()]
        if unclassified:
            raise ValueError(f"Unclassified missing columns: {unclassified}")
        return missingness.imputation_mask.reindex(columns=df.columns, fill_value=False).copy()

    @staticmethod
    def _rederive(frame, *, derivations, analysis_outcome):
        from heavy_machinery.cleaning import YlivertainenCleaning
        # Reuse the same type conversion without rerunning cleaning or rewriting its audit.
        calculator = object.__new__(YlivertainenCleaning)
        result = frame.copy()
        for item in derivations:
            if item.name != analysis_outcome:
                result[item.name] = calculator._calculate_derivation(item, result)
        return result



    #🟧🟧🟧 FUNCTIONALITY

    def _dependencies(self):
        return {d.name: list(d.sources) for d in self.settings["derivations"] or []
                if d.name in self.df_premice}

    @staticmethod
    def _calculation_code(code, doc=None):
        """Ignore source positions and help text, including nested function positions."""
        constants = tuple(YlivertainenMICE._calculation_code(item)
                          if isinstance(item, CodeType) else item for item in code.co_consts)
        # Only the function's own docstring is blanked: on Python 3.14 a lambda's first constant is its first literal.
        if constants and doc is not None and constants[0] == doc:
            constants = (None, *constants[1:])
        # Sets are sorted so string hashing cannot reorder them between processes.
        constants = tuple(tuple(sorted(map(repr, item))) if isinstance(item, frozenset) else item
                          for item in constants)
        return (code.co_code, constants, code.co_names, code.co_varnames, code.co_freevars, code.co_cellvars,
                code.co_argcount, code.co_posonlyargcount, code.co_kwonlyargcount, code.co_flags)

    @staticmethod
    def _signature_value(value):
        """Stable calculation descriptions without source positions or display notes."""
        if dataclasses.is_dataclass(value):
            return {f.name: YlivertainenMICE._signature_value(getattr(value, f.name))
                    for f in dataclasses.fields(value) if f.name not in {"note", "formula_text"}}
        if isinstance(value, dict):
            return {str(k): YlivertainenMICE._signature_value(v) for k, v in value.items()}
        if isinstance(value, (tuple, list)):
            return [YlivertainenMICE._signature_value(v) for v in value]
        if isinstance(value, partial):
            return [YlivertainenMICE._signature_value(value.func),
                    YlivertainenMICE._signature_value(value.args),
                    YlivertainenMICE._signature_value(value.keywords)]
        if callable(value):
            if not hasattr(value, "__code__"):
                raise ValueError("Cannot fingerprint this callback; use a Python function.")
            return {"code": hashlib.sha256(repr(
                        YlivertainenMICE._calculation_code(value.__code__, value.__doc__)).encode()).hexdigest(),
                    "defaults": YlivertainenMICE._signature_value(value.__defaults__),
                    "kwdefaults": YlivertainenMICE._signature_value(value.__kwdefaults__),
                    "closure": [YlivertainenMICE._signature_value(c.cell_contents)
                                for c in value.__closure__ or ()]}
        return value

    @staticmethod
    def _signature_digest(value):
        return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()

    @staticmethod
    def _value_functions():
        """Python functions that shape the completed values; editing one makes load() refuse."""
        from heavy_machinery.cleaning import YlivertainenCleaning
        mice = YlivertainenMICE
        return [mice._write_r_input_csv, mice._read_r_csv, mice._restore_r_frame, mice._to_bool, mice._r_token,
                mice._declared_levels, mice._classify_mice_columns, mice._build_mice_spec,
                mice._mice_method_for_kind, mice._rederive, YlivertainenCleaning._calculate_derivation,
                mice._proper_mice_impute, mice._frames_from_r, mice._policy_where]

    def _reuse_components(self):
        """Fingerprint calculation inputs; always validate loaded frames separately."""
        def frame_signature(frame):
            return {"values": hashlib.sha256(pd.util.hash_pandas_object(
                frame, index=True).values.tobytes()).hexdigest(),
                    "columns": list(frame.columns), "dtypes": YlivertainenMICE._dtype_manifest(frame)}
        payload = {"calculation_version": MICE_CALCULATION_VERSION,
                   "input": frame_signature(self.df_premice),
                   "schema": self._signature_value(self.schema),
                   "policy": self.missingness.policy,
                   "imputation_mask": frame_signature(self.missingness.imputation_mask),
                   "structural_mask": frame_signature(self.missingness.structural_mask),
                   "r_script": hashlib.sha256(_R_SCRIPT.read_bytes()).hexdigest(),
                   "python_code": [self._signature_value(f) for f in self._value_functions()]}
        payload.update({f"settings.{name}": self._signature_value(value)
                        for name, value in self.settings.items()})
        return {name: self._signature_digest(value) for name, value in payload.items()}

    def _reuse_metadata(self):
        components = self._reuse_components()
        return {"reuse_format": 2, "reuse_components": components,
                "reuse_signature": self._signature_digest(components)}

    def _check_saved_signature(self, manifest):
        if manifest.get("reuse_format") != 2 or not isinstance(manifest.get("reuse_components"), dict):
            raise ValueError("Saved MICE metadata uses an old or incomplete format; "
                             "verified migration or mice.run() is required.")
        saved = manifest["reuse_components"]
        if manifest.get("reuse_signature") != self._signature_digest(saved):
            raise ValueError("Saved MICE metadata integrity check failed; recompute with mice.run().")
        current = self._reuse_components()
        changed = sorted(name for name in saved.keys() | current.keys()
                         if saved.get(name) != current.get(name))
        if changed:
            raise ValueError("Saved MICE results are outdated: changed " + ", ".join(changed)
                             + ". Set RUN_MICE = True in the 🎛️ run-settings cell to recompute.")

    @staticmethod
    def _report_path(path):
        """Display the published destination; keep staging paths for actual writes."""
        destination = Path(*(part for part in Path(path).resolve().parts
                             if not part.startswith(".mice-stage-")))
        try:
            return str(destination.relative_to(STUDY_ROOT))
        except ValueError:
            return str(destination)

    @staticmethod
    def _report(message, *, start=False):
        """Stream one report block, sharing its closing divider with the next block."""
        divider = "-" * 64
        prefix = divider + "\n" if start else ""
        print(f"{prefix}{message}\n{divider}", flush=True)

    @staticmethod
    def _chain_rhat(values):
        """Rank-normalized and folded split R-hat (Vehtari et al., 2021).

        Rows are iterations; columns are independent imputation chains.
        Constant or incomplete traces are unassessable, never a convergence pass.
        """
        from scipy.stats import norm, rankdata
        values = np.asarray(values, dtype=float)
        if values.ndim != 2 or values.shape[0] < 8 or values.shape[1] < 4 or not np.isfinite(values).all():
            return float('nan')
        half = values.shape[0] // 2
        split = np.concatenate([values[:half], values[-half:]], axis=1)
        def score(draws):
            ranks = rankdata(draws, method='average').reshape(draws.shape)
            z = norm.ppf((ranks - 0.375) / (draws.size + 0.25))
            within = np.var(z, axis=0, ddof=1).mean()
            if within <= 0:
                return float('nan')
            between = half * np.var(z.mean(axis=0), ddof=1)
            return float(np.sqrt(((half - 1) * within + between) / (half * within)))
        scores = [score(split), score(np.abs(split - np.median(split)))]
        return max(scores) if np.isfinite(scores).all() else float('nan')

    @classmethod
    def _screen_iterations(cls, chains, missing_counts):
        """Conservative planning screen, not a validated automatic stopping rule.

        Require five consecutive prefix checks below 1.01, with no later failures,
        across means and (where at least two cells are missing) standard deviations.
        Round the resulting suggestion up to ten cycles, with a floor of twenty.
        """
        traces = []
        required = {'variable', 'statistic', 'iteration', 'imputation', 'value'}
        if not required.issubset(chains.columns) or not missing_counts:
            return None, 'Iteration traces are missing or incomplete.'
        try:
            for variable, count in missing_counts.items():
                for statistic in ('mean', 'variance') if count > 1 else ('mean',):
                    rows = chains[(chains.variable == variable) & (chains.statistic == statistic)]
                    wide = rows.pivot(index='iteration', columns='imputation', values='value').sort_index()
                    if len(wide) < 20 or wide.shape[1] < 4 or list(wide.index) != list(range(1, len(wide) + 1)):
                        return None, 'At least 20 recorded cycles and four complete chains are needed.'
                    values = wide.to_numpy(dtype=float)
                    if statistic == 'variance':
                        values = np.sqrt(values)
                    if not np.isfinite(values).all():
                        return None, f'{variable}: incomplete chain measurements; inspect the imputation model.'
                    traces.append(values)
        except (ValueError, TypeError):
            return None, 'Iteration traces are malformed.'
        lengths = {len(values) for values in traces}
        if len(lengths) != 1:
            return None, 'Iteration traces have inconsistent lengths.'
        total = lengths.pop()
        passing = []
        worst = None
        for end in range(20, total + 1):
            scores = [cls._chain_rhat(values[:end]) for values in traces]
            if not np.isfinite(scores).all():
                return None, 'Some chains have no measurable variation; inspect the imputation model.'
            worst = max(scores)
            passing.append(worst < 1.01)
        # Every prefix after the candidate must also pass; transient crossing is insufficient.
        last_failure = max((i for i, passed in enumerate(passing) if not passed), default=-1)
        stable_start = last_failure + 1
        if len(passing) - stable_start >= 5:
            candidate = 20 + stable_start + 4
            suggestion = int(np.ceil(candidate / 10) * 10)
            return suggestion, (f'Chain-agreement screen passed by cycle {candidate}, with no later failures '
                                f'through {total} (final worst R-hat {worst:.3f}); retrospective estimate, not a proven minimum.')
        if passing[-1]:
            return None, (f'Latest check passed (worst R-hat {worst:.3f}), but too few consecutive '
                          'passing checks to estimate a cycle count; inspect the traces.')
        return None, (f'Chain-agreement screen flagged differences after {total} cycles '
                      f'(worst R-hat {worst:.3f}); inspect the traces and imputation model. '
                      'The required number of additional cycles cannot be inferred.')

    def _iteration_guidance(self, eligible):
        """Inspect saved diagnostics only; never launch a second R calculation."""
        missing_counts = eligible.sum()[eligible.any()].astype(int).to_dict()
        folder = YlivertainenMICE._mice_dataset_dir(self.output_root)
        try:
            manifest = json.loads((folder / 'manifest.json').read_text())
        except (OSError, ValueError):
            return None, 'No readable saved MICE set yet.', 'saved traces'
        try:
            self._check_saved_signature(manifest)
        except ValueError as exc:
            return None, str(exc), 'saved traces'
        try:
            path = folder / 'chain_diagnostics.csv'
            expected = manifest.get('diagnostics_sha256')
            if not expected or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                return None, 'Iteration diagnostics are missing or unverified.', 'saved traces'
            result = self._screen_iterations(pd.read_csv(path), missing_counts)
            return (*result, 'completed run')
        except (OSError, ValueError, TypeError, AttributeError):
            return None, 'Iteration diagnostics are unavailable or malformed.', 'saved traces'

    def _report_settings_advice(self):
        """Post-run suggestions do not change settings or repeat imputation."""
        where, parts = self._setup()
        eligible = where[parts['r_columns']]
        suggested_m = self._suggested_m(eligible)
        m_note = (f"⬆️ Consider m = {suggested_m} (currently {self.settings['m']})."
                  if self.settings['m'] < suggested_m else
                  f"✅ m = {self.settings['m']} meets the incomplete-row guideline.")
        m_note = m_note.rstrip(".") + " (rule of thumb: round the percentage of rows with eligible missing values up; minimum 20)."
        suggestion, detail, _ = self._iteration_guidance(eligible)
        if suggestion is None:
            iteration_note = f"⚠️ max_iter: no reliable suggestion. {detail}"
        else:
            iteration_note = f"✅ Rough max_iter estimate ≈ {suggestion} from this run. {detail}"
        self._report("📋 SETTINGS · AFTER THIS RUN\n"
                     f"   {m_note}\n   {iteration_note}")

    def check_state(self):
        """Report original-column missingness and inspect existing diagnostics without running R."""
        frame = self.df_premice
        if frame.empty:
            raise ValueError("The MICE input dataset is empty.")
        for name in ("m", "max_iter"):
            value = self.settings[name]
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
                raise ValueError(f"{name} must be a positive integer.")
        where, parts = self._setup()
        original = frame.drop(columns=list(self._dependencies()), errors="ignore")
        eligible = where[parts["r_columns"]]
        incomplete = int(eligible.any(axis=1).sum())
        percentage = 100 * incomplete / len(frame)
        structural = int(self.missingness.structural_mask.reindex(
            columns=original.columns, fill_value=False).to_numpy().sum())
        gaps = int(original.isna().to_numpy().sum())
        pct = lambda number: f"{number:.1f}"  # one decimal, as the tables print percentages
        self._report("🧬 MICE · CURRENT SETUP\n\n"
            f"📋 Dataset: cleaning.df_postderivation — derived columns excluded\n"
            f"   {len(original):,} rows × {len(original.columns):,} columns\n"
            f"   Missing cells: {gaps:,} ({pct(100 * gaps / original.size) if original.size else pct(0)}% of original cells)\n"
            f"   Structural gaps: {structural:,} — will be left unfilled\n"
            f"   Eligible for R imputation: {int(eligible.to_numpy().sum()):,} cells in {int(eligible.any().sum())} columns\n"
            f"   Incomplete: {incomplete:,} / {len(frame):,} rows ({pct(percentage)}%)", start=True)
        if not incomplete:
            self._report("✅ No eligible missing cells — no imputation needed.")
            return
        suggested_m = self._suggested_m(eligible)
        self._report("⚙️ SETTINGS\n"
            f"   Current: m = {self.settings['m']}, max_iter = {self.settings['max_iter']}, seed = {self.settings['random_state']}\n"
            f"   Suggested starting m = {suggested_m} — incomplete-row percentage rounded up, minimum 20.")
        suggestion, detail, source = self._iteration_guidance(eligible)
        number = str(suggestion) if suggestion is not None else "not estimable"
        self._report(f"📈 ITERATION GUIDANCE · {source}\n"
            f"   Suggested max_iter = {number}\n   {detail}\n"
            "   Saved study imputations and current settings are unchanged.")

    def _check_policy(self):
        return self._policy_where(self.df_premice, self.missingness, self._dependencies())

    @property
    def complete_cases(self):
        """The rows with no cell for R to fill: the complete-case sensitivity dataset (runs nothing)."""
        where, parts = self._setup()
        return self.df_premice.loc[~where[parts["r_columns"]].any(axis=1)]

    def _setup(self):
        """The cells R must fill (``where``) and the column split sent to R (``parts``)."""
        where = self._check_policy()
        parts = self._classify_mice_columns(
            self.df_premice, self.schema, analysis_outcome=self.settings["analysis_outcome"],
            derived_dependencies=self._dependencies(),
            predictor_exclusions=self.settings["predictor_exclusions"])
        return where, parts

    @staticmethod
    def _suggested_m(eligible):
        """Rule of thumb: m = percentage of rows with a cell to impute, rounded up, at least 20."""
        return max(20, int(np.ceil(100 * eligible.any(axis=1).mean())))

    def _validate_completed(self, frames, *, report=True):
        if len(frames) != self.settings["m"]:
            raise ValueError("Incomplete MICE set; recompute with mice.run().")
        dependencies = self._dependencies()
        where, parts = self._setup()
        for i, frame in enumerate(frames, 1):
            self._validate_proper_mice_frame(
                self.df_premice, frame, idx=i, r_columns=parts["r_columns"],
                vars_with_missing=[c for c in parts["r_columns"] if where[c].any()],
                derived_dependencies=dependencies, where=where)
        if self.validation_schema is not None:
            from heavy_machinery.validation import YlivertainenValidation
            YlivertainenValidation().validate_imputed_frames(
                self.validation_schema, frames,
                reporter=lambda message: self._report("🛡️ PANDERA VALIDATION\n" + message) if report else None)

    @contextmanager
    def _saved_set_lock(self):
        root = Path(self.output_root)
        root.mkdir(parents=True, exist_ok=True)
        lock = root / ".mice.lock"
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError:
            raise RuntimeError("MICE save/load is already running, or a previous run was interrupted. "
                               "Inspect .mice.lock and any .mice-stage-* directory before recovery.") from None
        try:
            os.close(fd)
            yield
        finally:
            lock.unlink()

    def _load_saved(self, root, *, report_validation=True):
        folder = YlivertainenMICE._mice_dataset_dir(root)
        manifest_path = folder / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError("No saved MICE set. Set RUN_MICE = True in the 🎛️ run-settings cell to recompute.")
        try:
            manifest = json.loads(manifest_path.read_text())
            self._check_saved_signature(manifest)
            names = [f"imputed_{i:03d}.parquet" for i in range(1, self.settings["m"] + 1)]
            if manifest.get("frames") != names or manifest.get("m") != len(names):
                raise ValueError("Incomplete saved MICE set; recompute with mice.run().")
            if sorted(p.name for p in folder.glob("imputed_*.parquet")) != names:
                raise ValueError("Incomplete saved MICE set; recompute with mice.run().")
            for name in names:
                if hashlib.sha256((folder / name).read_bytes()).hexdigest() != manifest.get("file_hashes", {}).get(name):
                    raise ValueError("Saved MICE file changed or is incomplete; recompute with mice.run().")
            frames = self._load_imputed_frames(root)
            # Parquet exports omit the index; provenance and file hashes establish row order.
            for frame in frames:
                if len(frame) != len(self.df_premice):
                    raise ValueError("Saved MICE row count changed; recompute with mice.run().")
                frame.index = self.df_premice.index.copy()
            self._validate_completed(frames, report=report_validation)
            return frames
        except (KeyError, OSError, json.JSONDecodeError) as exc:
            raise ValueError("Saved MICE set is incomplete; recompute with mice.run().") from exc

    def _require_loaded(self):
        if self.imputed_frames is None:
            raise ValueError("No MICE results yet; call mice.load() (or mice.run()) first.")

    def chain_diagnostics(self):
        """Saved convergence traces of the imputed variables only; plots.plot_mice_chains draws them."""
        self._require_loaded()
        path = Path(self.output_root) / "missingness" / "mice" / "chain_diagnostics.csv"
        if not path.exists():
            raise FileNotFoundError(f"No chain diagnostics at {path}; rerun mice.run().")
        chains = pd.read_csv(path)
        return chains.loc[chains.variable.isin(self._imputed_variables(chains))].reset_index(drop=True)

    @staticmethod
    def _imputed_variables(chains):
        """Variables R imputed: those whose traces carry values (the rest are recorded empty)."""
        return list(dict.fromkeys(chains.dropna(subset=["value"]).variable))

    def imputed_cells(self):
        """Per imputed variable: observed values, and each dataset's values in the cells R imputed (structural gaps excluded)."""
        variables = dict.fromkeys(self.chain_diagnostics().variable)
        imputed = self.missingness.imputation_mask.reindex(
            index=self.df_premice.index, columns=self.df_premice.columns, fill_value=False)
        cells = {}
        for col in variables:
            if col not in self.df_premice or not all(col in f for f in self.imputed_frames):
                continue
            missing = imputed[col].astype(bool)
            cells[col] = (self.df_premice.loc[~missing, col].dropna().tolist(),
                          [frame.loc[missing, col].tolist() for frame in self.imputed_frames])
        return cells

    def load(self):
        """Reuse only a complete, validated set matching the current inputs and settings."""
        self._check_policy()
        self._report("📂 MICE · LOAD SAVED DATASETS", start=True)
        with self._saved_set_lock():
            frames = self._load_saved(self.output_root)
        self.imputed_frames = frames
        YlivertainenMICE._report(f"✅ Loaded {len(frames)} validated MICE datasets from disk — no additional imputation.")
        if self.nested["resamples"]:
            self.nested_imputations = self.load_bootstrap(
                self.nested["resamples"], m=self.nested["m"], max_iter=self.nested["max_iter"])
        return frames

    def _publish_saved(self, stage):
        """Replace both MICE outputs with rollback on a failed filesystem operation."""
        root = Path(self.output_root)
        replacements = [Path("missingness/mice"), Path("datasets")]
        moved_old, moved_new = [], []
        try:
            for relative in replacements:
                destination = root / relative
                backup = stage / "previous" / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                if destination.exists():
                    backup.parent.mkdir(parents=True, exist_ok=True)
                    destination.rename(backup)
                    moved_old.append(relative)
                (stage / relative).rename(destination)
                moved_new.append(relative)
        except BaseException:
            for relative in reversed(moved_new):
                (root / relative).rename(stage / relative)
            for relative in reversed(moved_old):
                (stage / "previous" / relative).rename(root / relative)
            raise

    def bootstrap_imputations(self, n_boot, *, m, max_iter, cores=None, offset=0):
        """Impute each of the first ``n_boot`` validation resamples of the raw rows ``m`` times.

        The resamples are ``ModelValidation._resample_indices`` (the draws validation uses), so
        nested and ordinary validation see the same patients. Returns {"frames": {b: [frames]},
        "status": df, "indices": B x n}; nothing is written outside a temporary folder. ``offset``
        skips that many draws first, for an independent repeat of the same settings.
        """
        from heavy_machinery.inferential_multivariate import ModelValidation
        self._check_policy()
        indices = ModelValidation._resample_indices(len(self.df_premice), int(offset) + int(n_boot))[int(offset):]
        settings = dict(self.settings, max_iter=int(max_iter))
        root = Path(self.output_root)
        root.mkdir(parents=True, exist_ok=True)
        # Inside the git-ignored output folder: a crash must not leave patient rows in the system temp folder.
        stage = Path(tempfile.mkdtemp(prefix=".mice-boot-", dir=root))
        try:
            result = self._proper_mice_impute(
                self.df_premice, self.schema, **settings, output_root=stage, missingness=self.missingness,
                bootstrap={"indices": indices, "m": int(m), "cores": int(cores or os.cpu_count() or 1)})
        finally:
            shutil.rmtree(stage, ignore_errors=True)
        result["indices"] = indices
        return result

    def _bootstrap_dir(self):
        return Path(self.output_root) / "missingness" / "mice_bootstrap"

    def run_bootstrap(self, n_boot, *, m, max_iter, cores=None):
        """Recalculate and save the bootstrap imputation set that nested validation reads."""
        from heavy_machinery.inferential_multivariate import ModelValidation
        main = YlivertainenMICE._read_mice_manifest(self.output_root)
        started = time.perf_counter()
        result = self.bootstrap_imputations(n_boot, m=m, max_iter=max_iter, cores=cores)
        imputed = time.perf_counter()
        pieces = [frame.assign(__resample__=b, __imputation__=i, __row__=np.arange(len(frame)))
                  for b, frames in result["frames"].items() for i, frame in enumerate(frames, start=1)]
        if not pieces:
            raise RuntimeError("No bootstrap resample was imputed; see the R status.")
        stacked = pd.concat(pieces, ignore_index=True)
        folder = self._bootstrap_dir()
        folder.parent.mkdir(parents=True, exist_ok=True)
        # Written beside the saved set, then swapped in: an interrupted save keeps the previous set.
        new = Path(tempfile.mkdtemp(prefix=".mice-boot-new-", dir=folder.parent))
        try:
            stacked.to_parquet(new / "frames.parquet", index=False)
            result["status"].to_csv(new / "status.csv", index=False)
            settings = {"resamples": int(n_boot), "m": int(m), "max_iter": int(max_iter),
                        "bootstrap_seed": ModelValidation.BOOTSTRAP_SEED}
            manifest = {"settings": settings, "main_reuse_signature": main.get("reuse_signature"),
                        "indices_sha256": self._indices_digest(result["indices"]),
                        "dtypes": YlivertainenMICE._dtype_manifest(pieces[0].drop(
                            columns=["__resample__", "__imputation__", "__row__"])),
                        "frames_sha256": hashlib.sha256((new / "frames.parquet").read_bytes()).hexdigest()}
            (new / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
            with self._saved_set_lock():
                old = folder.with_name(".mice-boot-old")
                if folder.exists():
                    folder.rename(old)
                new.rename(folder)
                shutil.rmtree(old, ignore_errors=True)
        finally:
            shutil.rmtree(new, ignore_errors=True)
        failed = int((~result["status"]["ok"].astype(bool)).sum())
        YlivertainenMICE._report(f"🏁 Bootstrap MICE saved — {len(result['frames'])} of {n_boot} resamples "
                                 f"x {m} imputations ({failed} failed) in {YlivertainenMICE._report_path(folder)}")
        self._bootstrap_seconds = (imputed - started, time.perf_counter() - imputed)
        return {"frames": result["frames"], "settings": settings}

    @staticmethod
    def _indices_digest(indices):
        return hashlib.sha256(np.ascontiguousarray(indices, dtype=np.int64).tobytes()).hexdigest()

    def load_bootstrap(self, n_boot=None, *, m=None, max_iter=None):
        """The saved bootstrap set, or None (with a note) when none has been calculated.

        Given the settings the notebook asks for, a set saved with other settings is refused.
        """
        folder = self._bootstrap_dir()
        if not (folder / "manifest.json").exists():
            print("ℹ️ No nested (bootstrap) imputation set yet — set RUN_MICE = True in the 🎛️ run-settings cell to calculate it.")
            return None
        manifest = json.loads((folder / "manifest.json").read_text())
        wanted = {"resamples": n_boot, "m": m, "max_iter": max_iter}
        differ = [f"{k} {manifest['settings'][k]} saved, {v} asked" for k, v in wanted.items()
                  if v is not None and manifest["settings"][k] != int(v)]
        if differ:
            raise ValueError("Saved bootstrap imputations have other settings (" + "; ".join(differ)
                             + "). Set RUN_MICE = True in the 🎛️ run-settings cell to recompute.")
        main = YlivertainenMICE._read_mice_manifest(self.output_root)
        if manifest.get("main_reuse_signature") != main.get("reuse_signature"):
            raise ValueError("Saved bootstrap imputations are outdated: the main imputation changed. "
                             "Set RUN_MICE = True in the 🎛️ run-settings cell to recompute.")
        from heavy_machinery.inferential_multivariate import ModelValidation
        draws = ModelValidation._resample_indices(len(self.df_premice), int(manifest["settings"]["resamples"]))
        if manifest.get("indices_sha256") != self._indices_digest(draws):
            raise ValueError("Saved bootstrap imputations used other resamples than validation draws now "
                             "(the bootstrap seed or draw code changed). Set RUN_MICE = True in the 🎛️ run-settings cell to recompute.")
        if hashlib.sha256((folder / "frames.parquet").read_bytes()).hexdigest() != manifest.get("frames_sha256"):
            raise ValueError("Saved bootstrap imputations are damaged; set RUN_MICE = True in the 🎛️ run-settings cell.")
        # Types are restored once for the whole stack, then cut per resample and imputation.
        keys = ["__resample__", "__imputation__", "__row__"]
        stacked = pd.read_parquet(folder / "frames.parquet").sort_values(keys, kind="stable")
        ids = stacked[keys[:2]].to_numpy()
        whole = YlivertainenMICE._apply_dtype_manifest(stacked.drop(columns=keys).reset_index(drop=True),
                                                       manifest["dtypes"])
        starts = np.flatnonzero(np.r_[True, (ids[1:] != ids[:-1]).any(axis=1)])
        frames = {}
        for start, end in zip(starts, np.r_[starts[1:], len(ids)]):
            frames.setdefault(int(ids[start, 0]), []).append(whole.iloc[start:end].reset_index(drop=True).copy())
        return {"frames": frames, "settings": manifest["settings"], "signature": manifest["frames_sha256"]}

    def run(self, **settings):
        """Explicitly recompute; publish only after calculation, validation and reload succeed."""
        unknown = set(settings) - set(self.settings)
        if unknown:
            raise TypeError(f"Unknown MICE settings: {sorted(unknown)}")
        print("-" * 64, flush=True)
        started = time.perf_counter()
        previous_settings = dict(self.settings)
        self.settings.update(settings)
        stage = None
        try:
            self._check_policy()
            reuse_metadata = self._reuse_metadata()
            with self._saved_set_lock():
                stage = Path(tempfile.mkdtemp(prefix=".mice-stage-", dir=self.output_root))
                frames = self._proper_mice_impute(
                    self.df_premice, self.schema, **self.settings,
                    output_root=stage, missingness=self.missingness)
                self._validate_completed(frames)
                folder = YlivertainenMICE._mice_dataset_dir(stage)
                path = folder / "manifest.json"
                manifest = json.loads(path.read_text())
                manifest.update(**reuse_metadata, file_hashes={
                    name: hashlib.sha256((folder / name).read_bytes()).hexdigest()
                    for name in manifest["frames"]})
                diagnostics = folder / "chain_diagnostics.csv"
                if diagnostics.exists():
                    manifest['diagnostics_sha256'] = hashlib.sha256(diagnostics.read_bytes()).hexdigest()
                path.write_text(json.dumps(manifest, indent=2, default=str))
                loaded = self._load_saved(stage, report_validation=False)
                for original, restored in zip(frames, loaded):
                    pd.testing.assert_frame_equal(original, restored)
                self._publish_saved(stage)
                shutil.rmtree(stage, ignore_errors=True)
                stage = None
        except BaseException:
            self.settings = previous_settings
            if stage is not None:
                # Keep backups if rollback itself failed; never delete the last saved set.
                if (stage / "previous").exists() and any((stage / "previous").rglob("manifest.json")):
                    YlivertainenMICE._report(f"🚨 RECOVERY FILES PRESERVED AT {stage}")
                else:
                    shutil.rmtree(stage)
            raise
        self.imputed_frames = frames
        self._report_settings_advice()
        steps = [("Main imputation", time.perf_counter() - started)]
        if self.nested["resamples"]:
            self.nested_imputations = self.run_bootstrap(
                self.nested["resamples"], m=self.nested["m"], max_iter=self.nested["max_iter"],
                cores=self.nested["cores"])
            steps += [("Nested imputation", self._bootstrap_seconds[0]), ("Nested save", self._bootstrap_seconds[1])]
        steps.append(("Total", time.perf_counter() - started))
        clock = lambda s: f"{int(s // 60)} min {s % 60:.0f} s" if s >= 60 else f"{s:.1f} s"
        print("-" * 64 + "\n⏱️ MICE TIMING\n" + "\n".join(f"   {name:<20} {clock(s)}" for name, s in steps), flush=True)
        # Keep notebook output limited to the report; load() returns the saved frames.



#🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧🟧
