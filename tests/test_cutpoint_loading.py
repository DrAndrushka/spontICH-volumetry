"""Step 1 — the cohort loads, and a cohort that would break the bootstrap does not."""
from __future__ import annotations

import pandas as pd
import pytest


from heavy_machinery import cutpoint as ld
from heavy_machinery.cutpoint import YlivertainenCutpoint


def _frame(**overrides) -> pd.DataFrame:
    df = pd.DataFrame({
        "id": [1, 2, 3, 4],
        "high_stage": [0, 1, 0, 1],
        "density": [0.9, 0.6, 0.8, 0.5],
    })
    for col, values in overrides.items():
        df[col] = values
    return df


def test_missing_outcome_is_rejected():
    with pytest.raises(ld.CohortError, match="no high_stage"):
        YlivertainenCutpoint._loading_check_outcome_complete(_frame(high_stage=[0, 1, None, 1]), "high_stage")


def test_absent_outcome_column_is_rejected():
    with pytest.raises(ld.CohortError, match="cannot score"):
        YlivertainenCutpoint._loading_check_outcome_complete(_frame().drop(columns=["high_stage"]), "high_stage")

