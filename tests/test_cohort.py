"""Tests for YlivertainenCleaning.apply_cohort_year_filter — year subset + log."""

from __future__ import annotations

import pandas as pd
import pytest


def _year_filter(obj, df, years):
    obj.df_postrules = df
    out = obj.apply_cohort_year_filter("entry_year", years)
    return out, obj.cohort_year_log


def test_apply_cohort_year_filter_subset_logs_drops(cleaning_obj):
    df = pd.DataFrame({"entry_year": [2024, 2025, 2025, 2026], "id": [1, 2, 3, 4]})
    out, log = _year_filter(cleaning_obj, df, [2025])
    assert len(out) == 2
    assert list(out["id"]) == [2, 3]
    assert len(log) == 1
    assert log.iloc[0]["name"] == "cohort year"
    assert log.iloc[0]["rows_before"] == 4
    assert log.iloc[0]["rows_after"] == 2
    assert log.iloc[0]["rows_removed"] == 2
    assert "entry_year ∈" in log.iloc[0]["note"]


def test_apply_cohort_year_filter_all_years_zero_drops(cleaning_obj):
    df = pd.DataFrame({"entry_year": [2024, 2025], "id": [1, 2]})
    out, log = _year_filter(cleaning_obj, df, None)
    assert len(out) == 2
    assert log.iloc[0]["rows_removed"] == 0
    assert "all years" in log.iloc[0]["note"]


def test_apply_cohort_year_filter_empty_list_raises(cleaning_obj):
    df = pd.DataFrame({"entry_year": [2025], "id": [1]})
    with pytest.raises(ValueError, match="ANALYSIS_YEARS is"):
        _year_filter(cleaning_obj, df, [])


def test_apply_cohort_year_filter_reads_year_from_a_date_column(cleaning_obj):
    df = pd.DataFrame({
        "call": pd.to_datetime(["2022-03-01 10:15", "2022-12-31 23:50", "2023-01-01 00:05", None]),
        "id": [1, 2, 3, 4],
    })
    cleaning_obj.df_postrules = df
    out = cleaning_obj.apply_cohort_year_filter("call", [2022])
    assert list(out["id"]) == [1, 2]

    cleaning_obj.apply_cohort_year_filter("call", None)
    assert "[2022, 2023]" in cleaning_obj.cohort_year_log.iloc[0]["note"]
