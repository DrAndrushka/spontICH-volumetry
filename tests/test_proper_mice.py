"""Tests for formal mixed-type MICE (proper_mice_impute) and the RF relabel.

The Python unit tests never require R: the R subprocess is replaced by a fake
runner that fills missing cells deterministically, so the full Python
orchestration (restore, reattach, callback, validation, diagnostics, manifest)
is exercised offline. One real-R integration smoke test runs only when Rscript
and the ``mice`` package are available.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import heavy_machinery.mice as mr
from heavy_machinery.mice import YlivertainenMICE
from library_of_stones.derivations import DERIVE
from library_of_stones.end_schema import ColSpec


# ---------------------------------------------------------------------------
# Fixtures: a small mixed-type cohort with derived columns + analysis outcome
# ---------------------------------------------------------------------------

def _derivations() -> list[DERIVE]:
    """The two derived columns of the toy cohort, as the notebook declares them."""
    return [
        DERIVE(
            name="high_stage",
            sources=["stage"],
            formula=lambda d: pd.to_numeric(d["stage"].astype("object"), errors="coerce")
            .pipe(lambda x: (x == 2) | (x == 3)).astype("boolean"),
            formula_text="stage in {2, 3}",
            kind="binary",
        ),
        DERIVE(
            name="age_bins",
            sources=["age"],
            formula=lambda d: pd.cut(pd.to_numeric(d["age"], errors="coerce").astype(float),
                                     [-np.inf, 50, np.inf], labels=["<50", "50+"], right=False),
            formula_text="age < 50 / age >= 50",
            kind="ordinal",
            levels=["<50", "50+"],
            ordered=True,
        ),
    ]


def _make_cohort() -> tuple[pd.DataFrame, dict[str, ColSpec], dict, object, list]:
    df = pd.DataFrame({
        "id": ["p0", "p1", "p2", "p3", "p4", "p5"],
        "age": pd.array([45.0, 55.0, np.nan, 65.0, np.nan, 50.0], dtype="Float64"),
        "sex": pd.Categorical(
            ["male", "female", None, "male", "female", None],
            categories=["female", "male"], ordered=False,
        ),
        "grade": pd.Categorical(
            ["1", "2", "1", None, "3", "2"],
            categories=["1", "2", "3"], ordered=True,
        ),
        "event": pd.array([True, False, None, True, None, False], dtype="boolean"),
        "stage": pd.Categorical(
            ["1", "2", "3", "1", "2", "3"],
            categories=["1", "2", "3"], ordered=True,
        ),
        "high_stage": pd.array(
            [False, True, True, False, True, True], dtype="boolean"
        ),
        "age_bins": pd.Categorical(
            ["<50", "50+", None, "50+", None, "50+"],
            categories=["<50", "50+"], ordered=True,
        ),
    })
    df.index = [f"row{i}" for i in range(len(df))]

    schema = {
        "id": ColSpec("id", "id", keep=False),
        "age": ColSpec("age", "continuous"),
        "sex": ColSpec("sex", "nominal"),
        "grade": ColSpec("grade", "ordinal", ordered_levels=["1", "2", "3"]),
        "event": ColSpec("event", "binary"),
        "stage": ColSpec("stage", "ordinal", ordered_levels=["1", "2", "3"]),
        "high_stage": ColSpec("high_stage", "binary"),
        "age_bins": ColSpec("age_bins", "ordinal", ordered_levels=["<50", "50+"]),
    }
    deps = {"high_stage": ["stage"], "age_bins": ["age"]}
    derivations = _derivations()

    def transform(frame: pd.DataFrame) -> pd.DataFrame:
        out = frame.copy()
        age = pd.to_numeric(out["age"], errors="coerce").astype(float)
        bins = pd.cut(age, [-np.inf, 50, np.inf], labels=["<50", "50+"], right=False)
        out["age_bins"] = pd.Categorical(
            bins, categories=["<50", "50+"], ordered=True,
        )
        if "high_stage" not in out.columns:
            wg = pd.to_numeric(out["stage"].astype("object"), errors="coerce")
            out["high_stage"] = ((wg == 2) | (wg == 3)).astype("boolean")
        return out

    return df, schema, deps, transform, derivations


def _fake_r_run(rscript: str, run_dir: Path) -> None:
    """Stand-in for run_mice.R: fill missing cells, write the same artifacts."""
    run_dir = Path(run_dir)
    spec = json.loads((run_dir / "mice_spec.json").read_text())
    raw = pd.read_csv(run_dir / "input.csv", dtype=str)
    cols = spec["columns"]
    m = spec["m"]
    for d in range(1, m + 1):
        out = raw.copy()
        for col in spec["vars_with_missing"]:
            kind = spec["kinds"][col]
            mask = out[col].isna()
            if not mask.any():
                continue
            if kind in ("continuous", "count"):
                obs = pd.to_numeric(out[col], errors="coerce").dropna()
                out.loc[mask, col] = str(float(obs.mean()) if len(obs) else 0.0)
            elif kind == "binary":
                levels = spec["levels"][col]
                out.loc[mask, col] = levels[d % len(levels)]
            else:
                out.loc[mask, col] = spec["levels"][col][0]
        out.to_csv(run_dir / f"imputed_{d:03d}.csv", index=False)

    pd.DataFrame({
        "column": cols, "method": [spec["methods"][c] for c in cols],
    }).to_csv(run_dir / "methods.csv", index=False)
    pd.DataFrame({"_": []}).to_csv(run_dir / "predictor_matrix.csv", index=False)
    pd.DataFrame(columns=["it", "im", "dep", "meth", "out"]).to_csv(
        run_dir / "logged_events.csv", index=False,
    )
    (run_dir / "r_session.json").write_text(json.dumps({
        "r_version": "fake R", "mice_version": "0.0.0", "logged_events_count": 0,
    }))


def _policy(df, deps):
    """Every gap in a non-derived column is an ordinary (MCAR) gap R should fill."""
    from heavy_machinery.missingness import YlivertainenMissingness
    table = df.drop(columns=[c for c in deps if c in df])
    policy = YlivertainenMissingness(table)
    policy.apply_missingness_policy([c for c in table if table[c].isna().any()], {}, [], {})
    return policy


@pytest.fixture
def fake_r(monkeypatch):
    monkeypatch.setattr(mr.YlivertainenMICE, "_check_r_environment", staticmethod(lambda: "Rscript"))
    monkeypatch.setattr(mr.YlivertainenMICE, "_run_r_mice", staticmethod(_fake_r_run))


# ---------------------------------------------------------------------------
# 1. Method mapping
# ---------------------------------------------------------------------------

def test_method_mapping_by_kind():
    assert YlivertainenMICE._mice_method_for_kind("continuous") == "pmm"
    assert YlivertainenMICE._mice_method_for_kind("count") == "pmm"
    assert YlivertainenMICE._mice_method_for_kind("binary") == "logreg"
    assert YlivertainenMICE._mice_method_for_kind("nominal") == "polyreg"
    assert YlivertainenMICE._mice_method_for_kind("ordinal") == "polr"
    with pytest.raises(ValueError):
        YlivertainenMICE._mice_method_for_kind("id")


# ---------------------------------------------------------------------------
# 2-5. Column classification + spec serialization (no R needed)
# ---------------------------------------------------------------------------

def test_a_yes_no_column_with_one_observed_value_still_declares_both_levels():
    """A row-filter flag is True for every kept patient. R needs two declared levels to accept the column
    (it then drops it as constant); declaring only the observed one stopped the whole run.
    """
    from dataclasses import replace
    df, schema, deps, _, _ = _make_cohort()
    df = df.assign(filter_flag=pd.array([True] * len(df), dtype="boolean"))
    schema = {**schema, "filter_flag": replace(schema["sex"], name="filter_flag", kind="binary", keep=False)}
    parts = mr.YlivertainenMICE._classify_mice_columns(
        df, schema, analysis_outcome="high_stage", derived_dependencies=deps, predictor_exclusions=())
    assert "filter_flag" in parts["r_columns"]  # keep=False columns may still help impute (a study's choice)
    spec = mr.YlivertainenMICE._build_mice_spec(
        df, schema, parts, m=3, max_iter=5, random_state=42, analysis_outcome="high_stage", derived_dependencies=deps)
    assert spec["levels"]["filter_flag"] == ["False", "True"]


def test_classification_excludes_derived_and_duplicate_source():
    df, schema, deps, _, _ = _make_cohort()
    parts = mr.YlivertainenMICE._classify_mice_columns(
        df, schema, analysis_outcome="high_stage",
        derived_dependencies=deps, predictor_exclusions=(),
    )
    # non-outcome derived excluded from R matrix
    assert "age_bins" not in parts["r_columns"]
    assert "age_bins" in parts["non_outcome_derived"]
    # duplicate source of the derived analysis outcome excluded
    assert "stage" not in parts["r_columns"]
    assert "stage" in parts["outcome_source_cols"]
    # structural id excluded
    assert "id" not in parts["r_columns"]
    # analysis outcome retained AND usable as a predictor
    assert "high_stage" in parts["r_columns"]
    assert "high_stage" not in parts["non_predictor_cols"]


def test_spec_serializes_methods_and_dependencies():
    df, schema, deps, _, _ = _make_cohort()
    parts = mr.YlivertainenMICE._classify_mice_columns(
        df, schema, analysis_outcome="high_stage",
        derived_dependencies=deps, predictor_exclusions=(),
    )
    spec = mr.YlivertainenMICE._build_mice_spec(
        df, schema, parts, m=3, max_iter=5, random_state=42,
        analysis_outcome="high_stage", derived_dependencies=deps,
    )
    assert spec["methods"]["age"] == "pmm"
    assert spec["methods"]["sex"] == "polyreg"
    assert spec["methods"]["grade"] == "polr"
    assert spec["methods"]["event"] == "logreg"
    assert spec["methods"]["high_stage"] == ""  # outcome never imputed
    assert spec["derived_dependencies"] == {
        "high_stage": ["stage"], "age_bins": ["age"],
    }
    assert not {"missing_counts", "analysis_outcome", "predictor_exclusions", "input_sha256"} & set(spec)
    assert not {"derived_cols", "structural_excluded"} & set(parts)
    assert set(spec["vars_with_missing"]) == {"age", "sex", "grade", "event"}
    # round-trips through JSON
    assert json.loads(json.dumps(spec))["methods"]["age"] == "pmm"


# ---------------------------------------------------------------------------
# 6-13. Full orchestration via the fake R runner
# ---------------------------------------------------------------------------

def test_proper_mice_callback_called_once_per_frame(fake_r, tmp_output):
    df, schema, deps, transform, derivations = _make_cohort()
    calls = {"n": 0}

    def counting(frame):
        calls["n"] += 1
        return transform(frame)

    frames = YlivertainenMICE._proper_mice_impute(
        df, schema, missingness=_policy(df, deps), m=3, max_iter=5, output_root=tmp_output,
        analysis_outcome="high_stage", derivations=derivations,
        post_impute_transform=counting,
    random_state=42)
    assert len(frames) == 3
    assert calls["n"] == 3


def test_proper_mice_observed_unchanged_and_missing_filled(fake_r, tmp_output):
    df, schema, deps, transform, derivations = _make_cohort()
    frames = YlivertainenMICE._proper_mice_impute(
        df, schema, missingness=_policy(df, deps), m=2, max_iter=5, output_root=tmp_output,
        analysis_outcome="high_stage", derivations=derivations,
        post_impute_transform=transform,
    random_state=42)
    for frame in frames:
        # imputable columns fully filled
        for col in ("age", "sex", "grade", "event"):
            assert frame[col].isna().sum() == 0
        # observed cells preserved
        obs = df["age"].notna()
        assert np.allclose(
            frame.loc[obs, "age"].astype(float),
            df.loc[obs, "age"].astype(float),
        )
        assert frame.loc[df["sex"].notna(), "sex"].astype("object").tolist() == \
            df.loc[df["sex"].notna(), "sex"].astype("object").tolist()


def test_proper_mice_dtype_and_row_identity(fake_r, tmp_output):
    df, schema, deps, transform, derivations = _make_cohort()
    frames = YlivertainenMICE._proper_mice_impute(
        df, schema, missingness=_policy(df, deps), m=2, max_iter=5, output_root=tmp_output,
        analysis_outcome="high_stage", derivations=derivations,
        post_impute_transform=transform,
    random_state=42)
    frame = frames[0]
    assert list(frame.columns) == list(df.columns)
    assert frame.index.equals(df.index)
    assert isinstance(frame["age"].dtype, pd.Float64Dtype)
    assert isinstance(frame["sex"].dtype, pd.CategoricalDtype)
    assert frame["grade"].dtype.ordered
    assert frame["event"].dtype == "boolean"
    assert frame["age_bins"].dtype.ordered
    # stage is reattached (bypasses R as the outcome's source) — its
    # categorical dtype must survive reattachment, not flatten to str.
    assert isinstance(frame["stage"].dtype, pd.CategoricalDtype)
    assert frame["stage"].dtype.ordered
    assert list(frame["stage"].cat.categories) == ["1", "2", "3"]


def test_proper_mice_derived_consistency(fake_r, tmp_output):
    df, schema, deps, transform, derivations = _make_cohort()
    frames = YlivertainenMICE._proper_mice_impute(
        df, schema, missingness=_policy(df, deps), m=2, max_iter=5, output_root=tmp_output,
        analysis_outcome="high_stage", derivations=derivations,
        post_impute_transform=transform,
    random_state=42)
    for frame in frames:
        age = frame["age"].astype(float)
        expected = pd.cut(age, [-np.inf, 50, np.inf], labels=["<50", "50+"], right=False)
        assert frame["age_bins"].astype("object").tolist() == \
            pd.Series(expected).astype("object").tolist()


def test_proper_mice_manifest_fields(fake_r, tmp_output):
    df, schema, deps, transform, derivations = _make_cohort()
    YlivertainenMICE._proper_mice_impute(
        df, schema, missingness=_policy(df, deps), m=2, max_iter=5, output_root=tmp_output,
        analysis_outcome="high_stage", derivations=derivations,
        post_impute_transform=transform,
    random_state=42)
    manifest = mr.YlivertainenMICE._read_mice_manifest(tmp_output)
    assert manifest["method"] == "mice_fcs_mixed_type_r"
    assert manifest["engine"] == "R mice"
    assert manifest["proper_multiple_imputation"] is True
    assert manifest["rubin_pooling_supported"] is True
    assert manifest["analysis_outcome"] == "high_stage"
    # Each derived column's dependencies are its ``DERIVE.sources``.
    assert manifest["derived_dependencies"] == {"high_stage": ["stage"], "age_bins": ["age"]}
    assert manifest["methods_by_column"]["age"] == "pmm"
    assert "input_sha256" in manifest


# ---------------------------------------------------------------------------
# Real-R integration smoke test (skipped if R / mice unavailable)
# ---------------------------------------------------------------------------

def _r_available() -> bool:
    rscript = mr.YlivertainenMICE._find_rscript()
    if rscript is None:
        return False
    try:
        probe = (
            'cat(if (all(c(requireNamespace("mice", quietly=TRUE), '
            'requireNamespace("jsonlite", quietly=TRUE)))) "OK" else "NO")'
        )
        out = subprocess.run([rscript, "-e", probe], capture_output=True, text=True)
        return "OK" in (out.stdout or "")
    except Exception:
        return False


#: Probed once at import: each probe starts Rscript (~0.6 s).
R_AVAILABLE = _r_available()


def _make_cohort_large(n: int = 60) -> tuple[pd.DataFrame, dict[str, ColSpec], dict, object]:
    """Realistically-sized cohort so real mice() converges (toy 6-row data can't).

    One incomplete variable per kind (continuous, binary, nominal, ordinal) plus
    a derived column and a derived analysis outcome.
    """
    rng = np.random.default_rng(0)
    who = rng.integers(1, 4, n)

    def _blank(values, frac=0.12):
        out = list(values)
        for i in rng.choice(n, size=int(n * frac), replace=False):
            out[i] = None
        return out

    df = pd.DataFrame({
        "id": [f"p{i:03d}" for i in range(n)],
        "age": pd.array(_blank(rng.normal(60, 10, n).round(1)), dtype="Float64"),
        "sex": pd.Categorical(
            _blank(rng.choice(["male", "female"], n)),
            categories=["female", "male"], ordered=False,
        ),
        "grade": pd.Categorical(
            _blank(rng.integers(1, 4, n).astype(str)),
            categories=["1", "2", "3"], ordered=True,
        ),
        "event": pd.array(
            _blank(rng.choice([True, False], n)), dtype="boolean",
        ),
        "stage": pd.Categorical(
            who.astype(str), categories=["1", "2", "3"], ordered=True,
        ),
        "high_stage": pd.array(who >= 2, dtype="boolean"),
        "age_bins": pd.Categorical(
            [None] * n, categories=["<50", "50+"], ordered=True,
        ),
    })
    df.index = [f"row{i}" for i in range(n)]

    schema = {
        "id": ColSpec("id", "id", keep=False),
        "age": ColSpec("age", "continuous"),
        "sex": ColSpec("sex", "nominal"),
        "grade": ColSpec("grade", "ordinal", ordered_levels=["1", "2", "3"]),
        "event": ColSpec("event", "binary"),
        "stage": ColSpec("stage", "ordinal", ordered_levels=["1", "2", "3"]),
        "high_stage": ColSpec("high_stage", "binary"),
        "age_bins": ColSpec("age_bins", "ordinal", ordered_levels=["<50", "50+"]),
    }
    deps = {"high_stage": ["stage"], "age_bins": ["age"]}
    derivations = _derivations()

    def transform(frame: pd.DataFrame) -> pd.DataFrame:
        out = frame.copy()
        age = pd.to_numeric(out["age"], errors="coerce").astype(float)
        out["age_bins"] = pd.Categorical(
            pd.cut(age, [-np.inf, 50, np.inf], labels=["<50", "50+"], right=False),
            categories=["<50", "50+"], ordered=True,
        )
        if "high_stage" not in out.columns:
            wg = pd.to_numeric(out["stage"].astype("object"), errors="coerce")
            out["high_stage"] = ((wg == 2) | (wg == 3)).astype("boolean")
        return out

    return df, schema, deps, transform, derivations


@pytest.mark.skipif(
    not R_AVAILABLE,
    reason="Formal MICE requires R with the mice and jsonlite packages installed.",
)
def test_proper_mice_real_r_smoke(tmp_output):
    df, schema, deps, transform, derivations = _make_cohort_large(60)
    frames = YlivertainenMICE._proper_mice_impute(
        df, schema, missingness=_policy(df, deps), m=3, max_iter=5, output_root=tmp_output,
        analysis_outcome="high_stage", derivations=derivations,
        post_impute_transform=transform,
    random_state=42)
    assert len(frames) == 3
    for frame in frames:
        for col in ("age", "sex", "grade", "event"):
            assert frame[col].isna().sum() == 0
        assert frame.index.equals(df.index)
    mice_dir = tmp_output / "missingness" / "mice"
    for artifact in (
        "methods.csv", "predictor_matrix.csv", "logged_events.csv",
        "chain_diagnostics.csv", "r_session.json",
    ):
        assert (mice_dir / artifact).exists(), artifact


@pytest.mark.skipif(
    not R_AVAILABLE,
    reason="Formal MICE requires R with the mice and jsonlite packages installed.",
)
def test_r_stops_when_polr_silently_falls_back_to_multinom(tmp_output, monkeypatch):
    """mice() swaps a failed polr fit for multinom without a warning; the script must stop."""
    def run_with_broken_polr(rscript, run_dir):
        code = ('loadNamespace("MASS"); '
                'assignInNamespace("polr", function(...) stop("forced polr failure"), "MASS"); '
                f'commandArgs <- function(trailingOnly = FALSE) "{run_dir}"; '
                f'source("{mr._R_SCRIPT}")')
        out = subprocess.run([rscript, "-e", code], capture_output=True, text=True)
        if out.returncode:
            raise RuntimeError(out.stdout + out.stderr)
    monkeypatch.setattr(mr.YlivertainenMICE, "_run_r_mice", staticmethod(run_with_broken_polr))
    df, schema, deps, transform, derivations = _make_cohort_large(60)
    with pytest.raises(RuntimeError, match="polr falls back to multinom"):
        YlivertainenMICE._proper_mice_impute(
            df, schema, missingness=_policy(df, deps), m=2, max_iter=2, output_root=tmp_output,
            analysis_outcome="high_stage", derivations=derivations, random_state=42)


def test_proper_mice_requires_a_missingness_policy(fake_r, tmp_output):
    df, schema, deps, transform, derivations = _make_cohort()
    with pytest.raises(TypeError, match="missingness"):
        YlivertainenMICE._proper_mice_impute(
            df, schema, m=2, max_iter=5, output_root=tmp_output,
            analysis_outcome="high_stage", derivations=derivations, random_state=42)


def test_r_output_keeps_numeric_looking_category_labels(tmp_path):
    path = tmp_path / "imputed_001.csv"
    path.write_text('"__mice_row_id__","grade"\n0,"2"\n1,\n2,"10"\n')   # R's write.csv, na = ""
    raw = YlivertainenMICE._read_r_csv(path)
    original = pd.DataFrame({"grade": pd.Categorical(["2", None, "10"], categories=["2", "10"])})
    restored = YlivertainenMICE._restore_r_frame(raw.drop(columns=[mr.MICE_ROW_ID]), original, ["grade"])
    assert restored["grade"].astype(object).tolist() == ["2", np.nan, "10"]
    assert raw[mr.MICE_ROW_ID].astype(int).tolist() == [0, 1, 2]


def test_the_spec_takes_its_methods_from_the_cells_to_fill():
    """One place decides each column's method: a column with gaps but no cells to fill gets none."""
    df, schema, deps, _, _ = _make_cohort()
    parts = mr.YlivertainenMICE._classify_mice_columns(
        df, schema, analysis_outcome="high_stage", derived_dependencies=deps, predictor_exclusions=())
    where = df[parts["r_columns"]].isna()
    where["age"] = False                     # e.g. structural gaps: missing, but not to be imputed
    spec = mr.YlivertainenMICE._build_mice_spec(
        df, schema, parts, m=3, max_iter=5, random_state=42,
        analysis_outcome="high_stage", derived_dependencies=deps, where=where)
    assert spec["methods"]["age"] == "" and "age" not in spec["vars_with_missing"]
    assert spec["methods"]["sex"] == "polyreg" and "sex" in spec["vars_with_missing"]
    where["high_stage"] = True
    with pytest.raises(ValueError, match="No imputation method for classified cells: high_stage"):
        mr.YlivertainenMICE._build_mice_spec(
            df, schema, parts, m=3, max_iter=5, random_state=42,
            analysis_outcome="high_stage", derived_dependencies=deps, where=where)


@pytest.mark.skipif(
    not R_AVAILABLE,
    reason="Formal MICE requires R with the mice and jsonlite packages installed.",
)
def test_nested_resamples_are_imputed_by_real_r_on_the_drawn_rows(tmp_output):
    """The R bootstrap branch (mclapply, the 0→1 row shift, per-resample seeds): each resample comes back
    with the drawn patients, observed values untouched, every gap filled."""
    from heavy_machinery.inferential_multivariate import ModelValidation
    df, schema, deps, transform, derivations = _make_cohort_large(60)
    indices = ModelValidation._resample_indices(len(df), 3)
    out = YlivertainenMICE._proper_mice_impute(
        df, schema, missingness=_policy(df, deps), m=5, max_iter=5, output_root=tmp_output,
        analysis_outcome="high_stage", derivations=derivations, post_impute_transform=transform,
        bootstrap={"indices": indices, "m": 2, "cores": 2}, random_state=42)
    assert sorted(out["frames"]) == [1, 2, 3] and out["status"]["ok"].astype(bool).all()
    for b, frames in out["frames"].items():
        drawn = df.iloc[indices[b - 1]]
        assert len(frames) == 2
        for frame in frames:
            assert len(frame) == len(drawn) and not frame[["age", "sex", "grade", "event"]].isna().any().any()
            seen = drawn["age"].notna().to_numpy()
            assert np.allclose(frame["age"].to_numpy(dtype=float)[seen], drawn["age"].to_numpy(dtype=float)[seen])


def _halo_like(n=80, seed=4):
    """A volume that is 0 exactly when its yes/no sign is no, with gaps only where the sign is yes."""
    rng = np.random.default_rng(seed)
    flag = rng.random(n) < 0.5
    vol = np.where(flag, rng.lognormal(0, 2, n), 0.0)  # skewed like halo volume: plain pmm then picks zeros
    gaps = rng.choice(np.flatnonzero(flag), size=8, replace=False)
    vol[gaps] = np.nan
    df = pd.DataFrame({"flag": pd.array(flag, dtype="boolean"), "vol": pd.array(vol, dtype="Float64"),
                       "age": pd.array(rng.normal(60, 10, n).round(1), dtype="Float64")},
                      index=[f"row{i}" for i in range(n)])
    schema = {"flag": ColSpec("flag", "binary"), "vol": ColSpec("vol", "continuous"), "age": ColSpec("age", "continuous")}
    return df, schema, gaps


def test_a_positive_when_column_is_filled_by_pmm_among_positive_donors(fake_r, tmp_output):
    df, schema, _ = _halo_like()
    YlivertainenMICE._proper_mice_impute(df, schema, missingness=_policy(df, {}), m=2, max_iter=1,
                                         output_root=tmp_output, positive_when={"vol": "flag"}, random_state=42)
    spec = json.loads((mr.YlivertainenMICE._mice_dataset_dir(tmp_output) / "r_run" / "mice_spec.json").read_text())
    assert spec["methods"]["vol"] == "pmm_positive" and spec["methods"]["age"] == ""


def test_positive_when_refuses_a_gap_where_the_sign_is_not_yes(fake_r, tmp_output):
    df, schema, _ = _halo_like()
    df.loc[df.index[~df["flag"].to_numpy(dtype=bool)][0], "vol"] = None
    with pytest.raises(ValueError, match="positive_when.*vol.*flag"):
        YlivertainenMICE._proper_mice_impute(df, schema, missingness=_policy(df, {}), m=2, max_iter=1,
                                             output_root=tmp_output, positive_when={"vol": "flag"}, random_state=42)


@pytest.mark.skipif(not R_AVAILABLE, reason="Formal MICE requires R with the mice and jsonlite packages installed.")
def test_real_r_never_fills_a_zero_where_the_sign_is_yes(tmp_output):
    df, schema, gaps = _halo_like()
    frames = YlivertainenMICE._proper_mice_impute(df, schema, missingness=_policy(df, {}), m=10, max_iter=5,
                                                  output_root=tmp_output, positive_when={"vol": "flag"}, random_state=42)
    for frame in frames:
        filled = frame["vol"].to_numpy(dtype=float)[gaps]
        assert (filled > 0).all()
        seen = df["vol"].notna().to_numpy()
        assert np.allclose(frame["vol"].to_numpy(dtype=float)[seen], df["vol"].to_numpy(dtype=float)[seen])


@pytest.mark.skipif(not R_AVAILABLE, reason="Needs R with mice and jsonlite installed.")
def test_r_check_refuses_a_mice_version_other_than_the_lock(tmp_path):
    """Imputations change with the mice version; renv.lock is the one allowed version."""
    lock = json.loads(mr._RENV_LOCK.read_text())
    lock["Packages"]["mice"]["Version"] = "0.0.1"
    fake = tmp_path / "renv.lock"
    fake.write_text(json.dumps(lock))
    with pytest.raises(RuntimeError, match=r"mice 0\.0\.1"):
        YlivertainenMICE._check_r_environment(lock=fake)
    assert YlivertainenMICE._check_r_environment()  # the real lock matches this machine


@pytest.mark.skipif(
    not R_AVAILABLE,
    reason="Formal MICE requires R with the mice and jsonlite packages installed.",
)
def test_complete_data_runs_through_mice_unchanged(tmp_output):
    """A study with no missing values (RPE) takes the normal path: R fills nothing, every set is the data."""
    from heavy_machinery.missingness import YlivertainenMissingness
    rng = np.random.default_rng(0)
    table = pd.DataFrame({"x": pd.array(rng.normal(size=40), dtype="Float64"),
                          "y": pd.array(rng.normal(size=40), dtype="Float64")})
    policy = YlivertainenMissingness(table)
    policy.apply_missingness_policy([], {}, [], {})
    assert policy.ready_for_mice
    engine = YlivertainenMICE(table, {c: ColSpec(c, "continuous") for c in table}, policy, m=2, max_iter=2)
    engine.output_root = tmp_output
    engine.run()
    frames = engine.load()
    assert len(frames) == 2
    for frame in frames:
        pd.testing.assert_frame_equal(frame[["x", "y"]], table)


def test_a_column_with_one_observed_value_and_gaps_stops_with_an_overview(tmp_output, fake_r):
    """R skips a constant column and leaves its gaps empty. Stop before R, show the counts, let the user choose."""
    df, schema, deps, transform, derivations = _make_cohort()
    df["event"] = pd.array([False, False, None, False, None, False], dtype="boolean")  # 4 observed, all "no"
    with pytest.raises(ValueError) as stop:
        YlivertainenMICE._proper_mice_impute(
            df, schema, missingness=_policy(df, deps), m=2, max_iter=2, output_root=tmp_output,
            analysis_outcome="high_stage", derivations=derivations, post_impute_transform=transform, random_state=42)
    text = str(stop.value)
    assert "one observed value" in text and "Event" in text
    assert "observed  No  4 of 6 (67%)" in text and "missing      2 of 6 (33%)" in text
    assert "Low stage   No 2 · missing 0" in text and "High stage  No 2 · missing 2" in text
    assert not (tmp_output / "missingness" / "mice" / "imputed_001.parquet").exists()
