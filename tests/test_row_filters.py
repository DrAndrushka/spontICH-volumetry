"""Tests for YlivertainenCleaning.apply_row_filters — cohort inclusion rules."""

from __future__ import annotations

import pandas as pd

from heavy_machinery.cleaning import YlivertainenCleaning

RowFilter = YlivertainenCleaning.RowFilter


def test_apply_row_filters_active_and_inactive(cleaning_obj):
    df = pd.DataFrame({"stage": [1, None, 2], "sex": ["male", "female", "unknown"]})
    filters = [
        RowFilter(
            name="stage present",
            keep=lambda d: d["stage"].notna(),
            note="Keep rows where stage is not missing",
            active=True,
        ),
        RowFilter(
            name="sex known",
            keep=lambda d: d["sex"] != "unknown",
            note="Keep rows where sex is known",
            active=False,
        ),
    ]
    cleaning_obj.df_postrules = df
    cleaning_obj.apply_cohort_year_filter("stage", None)
    cleaning_obj.df_postschema = df
    cleaning_obj.apply_row_filters(filters)
    out = cleaning_obj.df_rowfiltered
    log = cleaning_obj.row_filter_log.iloc[1:].reset_index(drop=True)  # row 0 is the year filter
    assert len(out) == 2
    assert log.iloc[0]["rows_before"] == 3
    assert log.iloc[0]["rows_after"] == 2
    assert log.iloc[0]["rows_removed"] == 1
    assert log.iloc[1]["active"] == False
    assert log.iloc[1]["rows_removed"] == 0


def test_drop_log_for_export(cleaning_obj):
    cleaning_obj.row_filter_log = pd.DataFrame([{
        "name": "stage present",
        "active": True,
        "rows_before": 10,
        "rows_after": 8,
        "rows_removed": 2,
        "note": "Keep rows where stage is not missing",
    }])
    drop_log = cleaning_obj._drop_log_for_export()
    assert drop_log[0]["n_before"] == 10
    assert drop_log[0]["n_remaining"] == 8
    assert drop_log[0]["n_dropped"] == 2
