"""Display precision must not change the numeric analysis tables."""
import pandas as pd

from heavy_machinery.design.general import ProfileStyle as Style


def test_general_numbers_and_original_precision():
    table = pd.DataFrame({"estimate": [1.2, 1.23456, 0.000314, 0.0050, -0.000314, 0.0]})
    original = table.copy(deep=True)
    shown = table.map(Style._format_display_value)
    assert shown.estimate.tolist() == ["1.20", "1.23", "0.00031", "0.005", "-0.00031", "0.00"]
    pd.testing.assert_frame_equal(table, original)


def test_p_values_preserve_threshold_side():
    column = "p"
    table = pd.DataFrame({column: [0.00031, 0.04726, 0.05004, 0.04996, 0.05, 0.1, 1.0, 0.0]})
    assert table[column].map(lambda value: Style._format_display_value(value, p_value=True)).tolist() == [
        "< 0.001", "0.047", "0.05004", "0.04996", "0.05", "0.10", "1.00", "< 0.001",
    ]


def test_percentiles_are_not_p_values_and_labels_are_preserved():
    table = pd.DataFrame({"p_5th": [0.000314], "flag": [True], "label": ["WHO 2"],
                          "missing": [float('nan')], "date": [pd.Timestamp('2020-01-01')]})
    shown = table.map(Style._format_display_value)
    assert shown.p_5th.iloc[0] == "0.00031"
    assert shown.flag.iloc[0] == True
    assert shown.label.iloc[0] == "WHO 2"
    assert shown.missing.iloc[0] == ""
    assert shown.date.iloc[0] == table.date.iloc[0]


def test_integer_and_nullable_p_values():
    table = pd.DataFrame({"p": pd.Series([0, 1, None], dtype="Int64")})
    assert table.p.map(lambda value: Style._format_display_value(value, p_value=True)).tolist() == ["< 0.001", "1.00", ""]
