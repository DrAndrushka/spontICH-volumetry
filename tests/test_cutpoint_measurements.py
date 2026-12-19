"""Each measurement's settings are read from the data, models.py and the design profile."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
import pytest


from heavy_machinery import cutpoint as ms
from heavy_machinery.cutpoint import YlivertainenCutpoint

FIVE = ["density", "lesion_volume", "halo_volume_cm3", "halo_index", "diameter_cm"]


def measures(df: pd.DataFrame, columns=None, target: str = "high_stage") -> dict:
    """The measurement settings the stage would build, for tests that call its helpers."""
    from heavy_machinery.design.general import prettify_label
    columns = [c for c in FIVE if c in df.columns] if columns is None else columns
    return YlivertainenCutpoint._measurements_from_data(df, columns, target, label=prettify_label)


def _frame() -> pd.DataFrame:
    return pd.DataFrame({
        "high_stage": [1, 0, 1, 0],
        "density": [0.6, 0.9, 0.5, None],
        "lesion_volume": [30.0, 20.0, 40.0, 10.0],
        "halo_volume_cm3": [3.0, 0.0, 4.0, 0.0],
        "halo_index": [0.1, 0.0, 0.1, 0.0],
        "diameter_cm": [5.0, 4.0, 6.0, 3.0],
    })


def _cohort(n: int = 200, seed: int = 1) -> pd.DataFrame:
    """Made-up names on purpose: nothing in the stage may know this study's columns."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    pile = rng.random(n) < 0.2
    return pd.DataFrame({
        "relapse": y,
        "marker_low": rng.normal(1.0 - 0.3 * y, 0.3),
        "marker_high": rng.normal(10 + 3 * y, 3.0),
        "piled": np.where(pile, 0.0, rng.gamma(2, 3, n) + 2 * y),
        "few_zeros": np.where(rng.random(n) < 0.05, 0.0, rng.gamma(2, 3, n) + y),
    })


# --- read from the data ------------------------------------------------------
def test_direction_and_zero_share_are_read_from_the_data():
    m = measures(_frame())
    assert m["density"].direction == ms.LOWER
    assert {c for c, v in m.items() if v.direction == ms.HIGHER} == set(FIVE) - {"density"}
    assert m["halo_volume_cm3"].zero_pct == pytest.approx(50.0)
    assert m["density"].zero_pct == 0.0


def test_the_log_scale_is_models_py_and_nothing_else():
    from heavy_machinery.inferential_multivariate import ModelScale
    m = measures(_frame())
    assert {c: v.log_x for c, v in m.items()} == {c: ModelScale.log_transform(c) for c in FIVE}


def test_an_absent_column_or_outcome_is_refused():
    with pytest.raises(ms.MeasurementError, match="not a column"):
        measures(_frame(), ["density", "nowhere"])
    with pytest.raises(ms.CohortError, match="relapse"):
        measures(_frame(), ["density"], target="relapse")


def test_the_labels_come_from_the_label_rule_given():
    m = YlivertainenCutpoint._measurements_from_data(_frame(), ["halo_volume_cm3"], "high_stage",
                                                     label=str.upper)
    assert m["halo_volume_cm3"].label == "HALO_VOLUME_CM3"


def test_nothing_study_specific_is_left_in_the_module():
    """Names and strings the code runs on; comments and docstrings may still give examples."""
    import ast
    tree = ast.parse(open(ms.__file__, encoding="utf-8").read())
    docstrings = {id(n.body[0].value) for n in ast.walk(tree)
                  if isinstance(n, (ast.Module, ast.ClassDef, ast.FunctionDef)) and n.body
                  and isinstance(n.body[0], ast.Expr) and isinstance(n.body[0].value, ast.Constant)}
    used = [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)
            and id(n) not in docstrings]
    used += [n.id for n in ast.walk(tree) if isinstance(n, ast.Name)]
    for word in ["high_stage", "density", "tumor", "halo", "diameter", "MEASUREMENTS", "OUTCOME"]:
        assert not [u for u in used if word in u.lower() or word in u], word


# --- the whole stage on made-up names -----------------------------------------
def _stage(columns, rows):
    from test_cutpoint_gate import SETTINGS, fake_eda
    return YlivertainenCutpoint(_cohort(), target="relapse", columns=columns, eda=fake_eda(rows=rows), **SETTINGS)


def test_the_stage_runs_on_any_outcome_and_columns():
    cols = ["marker_low", "marker_high", "piled", "few_zeros"]
    analysis = _stage(cols, {c: dict(p=0.001, p_holm=0.004, in_holm_family=True) for c in cols})
    analysis.run(n_boot=20, max_threshold=0.60)
    assert analysis.measurements["marker_low"].direction == ms.LOWER
    assert list(analysis.raw_tables["linked"]["col"]) == cols


def test_the_data_checks_text_lists_the_gate_zero_piles_and_direction():
    analysis = _stage(["marker_low", "piled", "few_zeros"],
                      {"marker_low": dict(p=0.001, p_holm=0.003, in_holm_family=True),
                       "piled": dict(p=0.02, p_holm=np.nan, in_holm_family=False),
                       "few_zeros": dict(p=0.4, p_holm=0.8, in_holm_family=True)})
    with pytest.raises(RuntimeError, match="Run"):
        analysis.data_checks
    analysis.run(n_boot=20, max_threshold=0.60)
    text = analysis.data_checks
    assert "outcome: Relapse" in text and "3 measurements" in text
    gate = text[text.index("Linked"):text.index("Zero-inflation")]
    assert re.search(r"✅ Marker low +linked: Holm P 0.003", gate)
    assert re.search(r"🔬 Piled \(exploratory\) +linked, exploratory: P 0.02, outside the Holm family", gate)
    assert re.search(r"🔬 Few zeros \(exploratory\) +not linked: .*carried as exploratory", gate)
    zeros = text[text.index("Zero-inflation"):text.index("Direction")]
    assert "🟠 Piled" in zeros and "➖ Marker low" in zeros and "➖ Few zeros" in zeros
    assert zeros.index("Piled") < zeros.index("Few zeros")          # most zeros first
    assert "Direction of Relapse" in text and re.search(r"⬇️ Marker low +lower", text)


# --- missing values -------------------------------------------------------------
def test_a_missing_value_is_dropped_not_read_as_zero():
    """Unmeasured is not the same claim as measured-and-absent."""
    df = _frame()
    df["halo_volume_cm3"] = [0.0, None, 3.0, 4.0]
    halo = measures(_frame())["halo_volume_cm3"]
    y, x = ms.YlivertainenCutpoint._observed(df, halo)
    assert x.tolist() == [0.0, 3.0, 4.0] and len(y) == 3
