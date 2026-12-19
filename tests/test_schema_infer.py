"""Tests for YlivertainenCleaning schema inference."""

from __future__ import annotations

import numpy as np
import pandas as pd

from library_of_stones.end_schema import ColSpec


def _inferred(obj, df):
    obj.df_postrename = df
    obj.schema_inferred = obj.infer_schema()
    return obj.schema_inferred


def test_looks_binary(cleaning_obj):
    assert cleaning_obj._looks_binary(pd.Series([True, False, True]))
    assert not cleaning_obj._looks_binary(pd.Series([1, 2, 3]))


def test_looks_datetime(cleaning_obj):
    s = pd.Series(pd.date_range("2018-01-01", periods=20, freq="ME"))
    assert cleaning_obj._looks_datetime(s)


def test_looks_id(cleaning_obj):
    s = pd.Series([f"id{i}" for i in range(100)], name="patient_id")
    assert cleaning_obj._looks_id(s, 100)
    assert not cleaning_obj._looks_id(pd.Series([1, 1, 2, 2]), 4)


def test_infer_one(cleaning_obj):
    assert cleaning_obj._infer_one(pd.Series(np.arange(20, dtype=float)), 20, 15) == "continuous"
    assert cleaning_obj._infer_one(pd.Series([True, False]), 2, 15) == "binary"


def test_infer_schema_preserves_ordered_categorical_levels(cleaning_obj):
    df = pd.DataFrame({
        "age_bins": pd.Categorical(
            ["60-69", "<50", "80+"],
            categories=["<50", "50-59", "60-69", "70-79", "80+"],
            ordered=True,
        ),
        "lab_pct_group": pd.Categorical(
            ["high_ge_10", "low_le_4", "low_le_4"],
            categories=["low_le_4", "intermediate_5_9", "high_ge_10"],
            ordered=True,
        ),
    })
    schema = _inferred(cleaning_obj, df)
    assert schema["age_bins"].ordered_levels == ["<50", "50-59", "60-69", "70-79", "80+"]
    assert schema["lab_pct_group"].ordered_levels == [
        "low_le_4", "intermediate_5_9", "high_ge_10",
    ]


def test_infer_schema(cleaning_obj, tiny_df):
    schema = _inferred(cleaning_obj, tiny_df)
    assert "age" in schema
    assert schema["event"].kind == "binary"


def test_print_schema_template(cleaning_obj, tiny_df, capsys):
    _inferred(cleaning_obj, tiny_df)
    cleaning_obj.print_schema_template()
    text = capsys.readouterr().out
    assert "ColSpec" in text
    assert text.startswith("end_schema = {")  # the name end_schema.py defines


def test_print_column_uniques(cleaning_obj, tiny_df, capsys):
    _inferred(cleaning_obj, tiny_df)
    cleaning_obj.print_column_uniques()
    text = capsys.readouterr().out
    assert "Column uniques" in text
    assert "event" in text


def test_print_schema_template_includes_positive_class(cleaning_obj, capsys):
    cleaning_obj.schema_inferred = {
        "side": ColSpec("side", "nominal", positive_class="right"),
    }
    cleaning_obj.print_schema_template()
    text = capsys.readouterr().out
    assert "positive_class='right'" in text


def test_rename_template_is_valid_json(cleaning_obj, capsys):
    import json
    cleaning_obj.df_precleaning = pd.DataFrame(columns=["Vecums", "Dzimums"])
    cleaning_obj.column_rename_template()
    assert json.loads(capsys.readouterr().out) == {"Vecums": "", "Dzimums": ""}
