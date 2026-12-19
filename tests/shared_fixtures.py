"""Shared pytest fixtures: the machinery tests (``tests/``) and each study's own tests import them all through their conftest.

Tiny dataframe + schema for cleaning/modelling tests; ``tmp_output`` as a stand-in
for repo-root ``OUTPUT_THAT_WORKS/``.
"""

from __future__ import annotations

__all__ = ['_clear_validation_memo', 'tiny_df', 'tiny_schema', 'tmp_output', 'pytest_collection_modifyitems', 'real_cohort', 'current_eda', 'cleaning_obj', '_real_outputs_untouched', '_no_overlapping_figure_parts']  # underscore fixtures too, so `import *` brings every one

import os

# Windows defaults to cp1252 stdout; MICE progress prints use emoji.
os.environ.setdefault("PYTHONIOENCODING", "utf-8")
os.environ.setdefault("PYTHONUTF8", "1")

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest

from library_of_stones.end_schema import ColSpec


@pytest.fixture(autouse=True)
def _clear_validation_memo():
    """Empty ``model_validation._VALIDATION_CACHE`` around every test.

    The memo is process-global on purpose — it is what stops one pipeline run
    bootstrapping the same model twice. Inside pytest that means one test can
    be served an answer another test computed, which hides exactly the calls a
    test like ``test_two_models_actually_call_resample_indices_with_the_same_arguments``
    exists to observe. Cleared before and after, so no test can lean on it.
    """
    from heavy_machinery.inferential_multivariate import ModelValidation
    ModelValidation.clear_validation_cache()
    yield
    ModelValidation.clear_validation_cache()


@pytest.fixture
def tiny_df() -> pd.DataFrame:
    return pd.DataFrame({
        "id": ["a", "b", "c", "d"],
        "age": [45.0, 55.0, 65.0, np.nan],
        "sex": ["M", "F", "M", "F"],
        "grade": [1, 2, 1, 2],
        "event": [True, False, True, False],
        "entry_year": pd.to_datetime(["2018-01-01", "2019-06-01", "2020-03-01", "2021-01-01"]),
        "note": ["x", "y", "z", "w"],
    })


@pytest.fixture
def tiny_schema(tiny_df) -> dict[str, ColSpec]:
    return {
        "id": ColSpec("id", "id", keep=False),
        "age": ColSpec("age", "continuous"),
        "sex": ColSpec("sex", "nominal"),
        "grade": ColSpec("grade", "ordinal", ordered_levels=[1, 2, 3]),
        "event": ColSpec("event", "binary"),
        "entry_year": ColSpec("entry_year", "datetime"),
        "note": ColSpec("note", "text"),
    }


@pytest.fixture
def tmp_output(tmp_path: Path) -> Path:
    out = tmp_path / "output"
    out.mkdir()
    return out


from heavy_machinery import STUDY_ROOT  # noqa: E402

_REAL_COHORT = STUDY_ROOT / "OUTPUT_THAT_WORKS" / "datasets" / "unimputed_df.parquet"


def pytest_collection_modifyitems(items):
    """Tests that read the real cohort get the `realdata` marker, so `-m "not realdata"` leaves them out."""
    for item in items:
        if "real_cohort" in getattr(item, "fixturenames", ()):
            item.add_marker(pytest.mark.realdata)


@pytest.fixture(scope="session")
def real_cohort() -> pd.DataFrame:
    """The actual cleaned cohort, for tests that freeze a published number.

    Skipped rather than failed when ``OUTPUT_THAT_WORKS/`` has not been built. A fresh
    clone has no cohort to read, and a test that cannot run is not a test that
    failed — but on a machine that *has* run the workspace, a frozen
    number that moves must be loud.
    """
    if not _REAL_COHORT.exists():
        pytest.skip("needs patient data: OUTPUT_THAT_WORKS/datasets/unimputed_df.parquet is not here (run the workspace on the real cohort)")
    return pd.read_parquet(_REAL_COHORT)


@pytest.fixture
def current_eda(monkeypatch, tmp_path):
    """Run the current EDA path for cross-phase statistical regression checks."""
    from types import SimpleNamespace
    from heavy_machinery.eda import YlivertainenEDA
    from library_of_stones import models
    declared = {p.name: p.log_transform for p in models.EDA_PREDICTORS}
    def calculate(frame, columns, target='high_grade'):
        schema = {name: ColSpec(name, 'continuous') for name in columns}
        schema[target] = ColSpec(target, 'binary')
        monkeypatch.setattr(models, 'EDA_PREDICTORS', [
            YlivertainenEDA.PREDICTOR(name, log_transform=declared.get(name)) for name in columns])
        engine = YlivertainenEDA(SimpleNamespace(df_postderivation=frame, schema_derived=schema),
                                target=target, positive_class=True)
        engine.run()
        return engine.results.set_index('predictor')
    return calculate


@pytest.fixture
def cleaning_obj(tmp_path):
    """A ``YlivertainenCleaning`` on a throwaway CSV, writing under ``tmp_path``.

    Tests set the stage attribute they need (``df_postrename``,
    ``df_postschema``, ``df_postrules`` …) and their own ``schema_finalized``.
    """
    from heavy_machinery.cleaning import YlivertainenCleaning
    source = tmp_path / "source.csv"
    pd.DataFrame({"x": [1]}).to_csv(source, index=False)
    obj = YlivertainenCleaning(source)
    obj.output_root = tmp_path
    obj.schema_finalized = {}
    return obj


@pytest.fixture(scope="session", autouse=True)
def _real_outputs_untouched():
    """Fail the run if any test changed a file in the real OUTPUT_THAT_WORKS/ (paths are absolute since R13)."""
    from heavy_machinery import OUTPUT_ROOT

    def stamp():
        return {p: p.stat().st_mtime_ns for p in OUTPUT_ROOT.rglob("*") if p.is_file()} if OUTPUT_ROOT.exists() else {}

    before = stamp()
    yield
    changed = sorted(str(p) for p, t in stamp().items() if before.get(p) != t)
    assert not changed, f"Tests wrote into the real outputs: {changed[:5]}"


@pytest.fixture(autouse=True)
def _no_overlapping_figure_parts(monkeypatch):
    """Fail a test whose figure has overlapping text, keys or labels (see ``overlap_check.py``).

    Every figure is checked when the test closes it, or at teardown if it stays open.
    """
    import matplotlib.pyplot as plt
    from overlap_check import report

    found = {}
    real_close = plt.close

    def check(fig):
        if fig.number not in found and fig.axes:
            found[fig.number] = report(fig)
            dump = os.environ.get("OVERLAP_DUMP")  # folder to save flagged figures in (all with OVERLAP_DUMP_ALL=1)
            if dump and (found[fig.number] or os.environ.get("OVERLAP_DUMP_ALL")):
                name = os.environ["PYTEST_CURRENT_TEST"].split(" ")[0].replace("/", "_").replace("::", "__")
                fig.savefig(Path(dump) / f"{name}_{fig.number}.png", dpi=110)

    def close(fig=None):
        targets = ([plt.figure(n) for n in plt.get_fignums()] if fig in (None, "all")
                   else [fig] if hasattr(fig, "axes") else [])
        for f in targets:
            check(f)
        return real_close(fig)

    monkeypatch.setattr(plt, "close", close)
    yield
    for n in plt.get_fignums():
        check(plt.figure(n))
    real_close("all")
    bad = {n: p for n, p in found.items() if p}
    assert not bad, "Figure parts overlap:\n" + "\n".join(f"  figure {n}: {p}" for n, p in bad.items())
