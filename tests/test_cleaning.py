"""Tests for YlivertainenCleaning — schema application, audits, export."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from heavy_machinery.cleaning import YlivertainenCleaning
from heavy_machinery.design.general import ProfileStyle as ps
from library_of_stones.end_schema import ColSpec
from heavy_machinery import STUDY_ROOT


def _schema_applied(obj, df, schema):
    obj.df_postrename = df
    obj.schema_finalized = schema
    return obj.apply_schema()


def test_number_and_table_formatting():
    assert ps._classify_column("p_value") == "pvalue"
    assert ps._classify_column("n_rows") == "count"
    assert ps._classify_column("missing_pct") == "percent"
    assert ps._classify_column("mean_age") == "central"
    assert ps._classify_column("other") == "default"

    df = pd.DataFrame({"a": [1.0, np.nan], "b": ["x", None]})
    out = df.map(ps._format_display_value)
    assert out.loc[1, "a"] == ""
    assert out.loc[1, "b"] == ""


def test_apply_schema(cleaning_obj, tiny_df, tiny_schema):
    out = _schema_applied(cleaning_obj, tiny_df, dict(tiny_schema))
    log = cleaning_obj.schema_log
    assert "note" in out.columns
    assert pd.api.types.is_float_dtype(out["age"])
    id_row = next(r for r in log if r["column"] == "id")
    assert "excluded_keep_false" in id_row["action"]

    assert cleaning_obj._coerce_binary(pd.Series(["yes", "no", "1", "0"])).tolist() == [
        True, False, True, False]


def test_schema_coercion_table(cleaning_obj, tmp_path):
    df = pd.DataFrame({
        "vol": ["1.5", "not measured", "2,1", None, "3"],
        "flag": ["yes", "no", "maybe", "1", "0"],
    })
    schema = {
        "vol": ColSpec("vol", "continuous"),
        "flag": ColSpec("flag", "binary"),
    }
    out = _schema_applied(cleaning_obj, df, schema)
    path = tmp_path / "cleaning" / "schema_coercion.csv"
    assert path.exists()
    table = pd.read_csv(path)
    assert list(table.columns) == [
        "column", "kind", "value_before", "value_after", "n", "n_after",
    ]
    # sentinel → missing (kept as its own row)
    nav = table[
        (table["column"] == "vol")
        & (table["value_before"] == "not measured")
        & (table["value_after"] == "(missing)")
    ]
    assert len(nav) == 1 and int(nav.iloc[0]["n"]) == 1
    # comma decimal folds into a style summary row
    folded = table[table["value_before"].astype(str).str.startswith("comma decimal")]
    assert len(folded) == 1
    assert "vol" in str(folded.iloc[0]["column"])
    assert "dot decimal" in str(folded.iloc[0]["value_after"])
    assert int(folded.iloc[0]["n"]) >= 1
    # binary unknown → missing
    maybe = table[(table["column"] == "flag") & (table["value_before"] == "maybe")]
    assert maybe["value_after"].tolist() == ["(missing)"]
    assert out["vol"].isna().sum() == 2  # sentinel + None


def test_schema_coercion_datetime_style_collapse(cleaning_obj, tmp_path):
    df = pd.DataFrame({
        "visit_date": [
            "05.09.2024.", "05.09.2024.", "13.02.2018", "no visit", None,
        ],
    })
    schema = {"visit_date": ColSpec("visit_date", "datetime", datetime_bin="full")}
    _schema_applied(cleaning_obj, df, schema)
    table = pd.read_csv(tmp_path / "cleaning" / "schema_coercion.csv")
    # Many concrete dates collapse to style → style
    dotted = table[
        (table["value_before"] == "DD.MM.YYYY.")
        & (table["value_after"] == "YYYY-MM-DD 00:00:00")
    ]
    assert len(dotted) == 1 and int(dotted.iloc[0]["n"]) == 2
    plain = table[
        (table["value_before"] == "DD.MM.YYYY")
        & (table["value_after"] == "YYYY-MM-DD 00:00:00")
    ]
    assert len(plain) == 1 and int(plain.iloc[0]["n"]) == 1
    # Sentinels stay literal
    nav = table[
        (table["value_before"] == "no visit")
        & (table["value_after"] == "(missing)")
    ]
    assert len(nav) == 1
    # Not one row per concrete timestamp
    assert len(table) <= 3


def test_schema_coercion_collapses_numeric_and_id_formats(cleaning_obj, tmp_path):
    numeric_root = tmp_path / "numeric"
    df = pd.DataFrame({
        "vol": ["01", "1.10", "2,50", "bad", "3.0"],
        "n_lesions": ["02", "3", "04", "1", "05"],
    })
    schema = {
        "vol": ColSpec("vol", "continuous"),
        "n_lesions": ColSpec("n_lesions", "count"),
    }
    cleaning_obj.output_root = numeric_root
    _schema_applied(cleaning_obj, df, schema)
    table = pd.read_csv(numeric_root / "cleaning" / "schema_coercion.csv")
    miss = table[
        (table["column"] == "vol") & (table["value_after"] == "(missing)")
    ]
    assert len(miss) == 1
    assert miss.iloc[0]["value_before"] == "bad"

    leading = table[table["value_before"].astype(str).str.startswith("leading-zero integer")]
    assert len(leading) == 1
    assert "integer" in str(leading.iloc[0]["value_after"])
    assert "e.g." in str(leading.iloc[0]["value_before"])
    assert int(leading.iloc[0]["n"]) >= 2

    trailing = table[table["value_before"].astype(str).str.startswith("trailing-zero decimal")]
    assert len(trailing) >= 1
    assert "e.g." in str(trailing.iloc[0]["value_after"])

    comma = table[table["value_before"].astype(str).str.startswith("comma decimal")]
    assert len(comma) == 1
    assert "dot decimal" in str(comma.iloc[0]["value_after"])

    # No leftover raw per-value format rows for these columns
    leftover = table[
        table["column"].isin(["vol", "n_lesions"])
        & ~table["value_after"].eq("(missing)")
        & ~table["value_before"].astype(str).str.contains(r"e\.g\.", regex=True)
    ]
    assert leftover.empty

    id_root = tmp_path / "ids"
    df = pd.DataFrame({
        "pid": [1.0, 2.0, "NAV", 3.0],
        "sid": [10.0, 20.0, 30.0, 40.0],
    })
    schema = {
        "pid": ColSpec("pid", "id", nulls=["NAV"]),
        "sid": ColSpec("sid", "id"),
    }
    cleaning_obj.output_root = id_root
    _schema_applied(cleaning_obj, df, schema)
    table = pd.read_csv(id_root / "cleaning" / "schema_coercion.csv")
    id_miss = table[
        (table["kind"] == "id") & (table["value_after"] == "(missing)")
    ]
    assert len(id_miss) == 1
    assert id_miss.iloc[0]["column"] == "pid"
    assert id_miss.iloc[0]["value_before"] == "NAV"
    folded = table[
        (table["kind"] == "id")
        & (table["value_before"] == "(various)")
        & (table["value_after"] == "(string)")
    ]
    assert len(folded) == 1
    assert "pid" in folded.iloc[0]["column"]
    assert "sid" in folded.iloc[0]["column"]
    assert int(folded.iloc[0]["n"]) >= 1
    # No per-id value rows left (only missing + one fold row)
    assert len(table[table["kind"] == "id"]) == 2


def test_column_helpers(cleaning_obj):
    cleaning_obj.ID_COLS = ["id"]
    cleaning_obj.df_postschema = pd.DataFrame({"id": ["A", "A", "B"], "v": [1, 2, 3]})
    cleaning_obj.audit_duplicates()
    assert len(cleaning_obj.dupes) == 2
    assert len(cleaning_obj.df_deduplicated) == 3

    s = pd.Series(pd.to_datetime(["2018-03-01", "2019-07-15"]))
    assert YlivertainenCleaning.bin_datetime(s, unit="year").tolist() == [2018, 2019]
    assert YlivertainenCleaning.bin_datetime(s, unit="day").tolist() == ["2018-03-01", "2019-07-15"]


def test_the_study_keys_patients_by_study_id_not_personal_code(cleaning_obj):
    import json
    from library_of_stones.end_schema import ID_COLS, end_schema
    from library_of_stones.pandera_valid import schema as pandera_schema
    rename = json.load(open(STUDY_ROOT / "library_of_stones" / "column_rename_map.json", encoding="utf-8"))
    assert rename["Study ID"] == "study_id" and "Personas kods" not in rename
    assert "patient_code" not in end_schema and "patient_code" not in pandera_schema.columns
    assert end_schema["study_id"].kind == "id" and end_schema["study_id"].keep
    assert pandera_schema.columns["study_id"].unique
    # The same patient entered twice under different Nr. is a duplicate.
    cleaning_obj.ID_COLS = ID_COLS
    cleaning_obj.df_postschema = pd.DataFrame(
        {"id": ["17", "203", "5"], "study_id": ["SPA-017", "SPA-017", "SPA-005"], "entry_year": [2024, 2024, 2025]})
    cleaning_obj.audit_duplicates()
    assert len(cleaning_obj.dupes) == 2


def test_apply_schema_datetime_bin(cleaning_obj, tiny_df):
    schema = {
        "entry_year": ColSpec("entry_year", "datetime", keep=False, datetime_bin="year"),
    }
    out = _schema_applied(cleaning_obj, tiny_df[["entry_year"]].copy(), schema)
    assert list(out.columns) == ["entry_year"]
    assert out["entry_year"].tolist() == [2018, 2019, 2020, 2021]
    assert schema["entry_year"].kind == "ordinal"
    assert schema["entry_year"].ordered_levels == [2018, 2019, 2020, 2021]

    schema = {
        "entry_year": ColSpec("entry_year", "datetime", datetime_bin="full"),
    }
    out = _schema_applied(cleaning_obj, tiny_df[["entry_year"]].copy(), schema)
    assert list(out.columns) == ["entry_year"]
    # Dates-only 'full' keeps a true datetime dtype (analysed as datetime,
    # not demoted to ordinal date categories); time-of-day is stripped.
    assert schema["entry_year"].kind == "datetime"
    assert pd.api.types.is_datetime64_any_dtype(out["entry_year"])
    assert out["entry_year"].dt.strftime("%Y-%m-%d").tolist() == [
        "2018-01-01", "2019-06-01", "2020-03-01", "2021-01-01",
    ]
    assert (out["entry_year"].dt.normalize() == out["entry_year"]).all()

    df = pd.DataFrame({"visit_date": ["2018-03-01 14:30:00", "2019-07-15 09:00:00"]})
    schema = {"visit_date": ColSpec("visit_date", "datetime", datetime_bin="full")}
    out = _schema_applied(cleaning_obj, df, schema)
    assert pd.api.types.is_datetime64_any_dtype(out["visit_date"])
    assert schema["visit_date"].kind == "datetime"
    assert out["visit_date"].dt.hour.tolist() == [14, 9]


def _summary_state(obj, schema, *, drop_log, dupes):
    obj.df_precleaning = pd.DataFrame({"x": range(10)})
    obj.df_postschema = pd.DataFrame({"x": range(10)})
    obj.schema_finalized = dict(schema)
    obj.drop_log = drop_log
    obj.dupes = dupes


def test_build_cleaning_summary(cleaning_obj, tiny_schema):
    _summary_state(
        cleaning_obj, tiny_schema,
        drop_log=[{"reason": "test", "criterion": "x", "n_before": 10, "n_remaining": 9, "n_dropped": 1}],
        dupes=None,
    )
    tbl = cleaning_obj._build_cleaning_summary(
        n_rows_final=9,
        n_columns_raw=5,
        n_columns_after_schema=4,
    )
    assert list(tbl.columns) == ["step", "detail", "n_rows", "n_columns", "criterion"]
    assert tbl.iloc[-1]["step"] == "final"
    drop_row = tbl.loc[tbl["step"] == "drop_rows"].iloc[0]
    assert drop_row["n_rows"] == 9
    assert drop_row["n_columns"] == 4
    assert drop_row["criterion"] == "x"
    assert "n_rows_before" not in tbl.columns
    assert "n_dropped" not in tbl.columns


@pytest.mark.parametrize("dupes, expected", [
    (None, "no duplicates found"),
    (pd.DataFrame({"id": [1, 1]}), "2 row(s) in duplicate ID groups (flagged, not removed)"),
])
def test_build_cleaning_summary_duplicate_row_always_present(cleaning_obj, tiny_schema, dupes, expected):
    _summary_state(cleaning_obj, tiny_schema, drop_log=None, dupes=dupes)
    tbl = cleaning_obj._build_cleaning_summary(
        n_rows_final=10,
        n_columns_raw=5,
        n_columns_after_schema=4,
    )
    dup_row = tbl.loc[tbl["step"] == "duplicate_audit"]
    assert len(dup_row) == 1
    assert dup_row.iloc[0]["detail"] == expected


def test_the_cleaned_export_keeps_analysis_columns_and_drops_ids(
    cleaning_obj, tiny_df, tiny_schema, tmp_path,
):
    with_derived = tiny_df.copy()
    with_derived["derived"] = 1
    _summary_state(cleaning_obj, tiny_schema, drop_log=None, dupes=None)
    cleaning_obj.df_rowfiltered = with_derived
    cleaning_obj.schema_log = []
    cleaning_obj._export_cleaning_artifacts()

    assert (tmp_path / "cleaning" / "cleaning_summary.csv").exists()
    saved = pd.read_csv(tmp_path / "cleaning" / "cleaned.csv")
    assert "id" not in saved.columns
    assert "age" in saved.columns
    assert "derived" in saved.columns


def test_each_cleaning_object_gets_its_own_schema(tmp_path, monkeypatch):
    # apply_schema rewrites a year-binned date into an ordinal spec; that rewrite
    # must not leak into the shared schema, or a second run in the same session
    # reads raw dates as ordinal years and blanks the whole column.
    import heavy_machinery.cleaning as cleaning_module
    shared = {"visit": ColSpec("visit", "datetime", datetime_bin="year")}
    monkeypatch.setattr(cleaning_module, "end_schema", shared)
    source = tmp_path / "source.csv"
    pd.DataFrame({"x": [1]}).to_csv(source, index=False)
    raw = pd.DataFrame({"visit": ["27.06.2025", "01.02.2024"]})

    for _ in range(2):
        obj = YlivertainenCleaning(source)
        obj.output_root = tmp_path
        obj.df_postrename = raw
        out = obj.apply_schema()
        assert out["visit"].tolist() == [2025, 2024]
    assert shared["visit"].kind == "datetime"


def test_numeric_coercion_matches_the_kind_exactly(cleaning_obj):
    # "nt" is a piece of "continuous"; it must not be treated as continuous.
    out = _schema_applied(cleaning_obj, pd.DataFrame({"v": ["1,5"]}), {"v": ColSpec("v", "nt")})
    assert out["v"].tolist() == ["1,5"]


def test_rule_checks_are_written_to_the_cleaning_log(cleaning_obj):
    cleaning_obj.df_deduplicated = pd.DataFrame({
        "halo": [0, 0, 1, 0], "volume": [0.0, 2.5, 3.0, np.nan]})
    rules = [
        YlivertainenCleaning.DatasetRule(
            column_label="volume",
            formula=lambda d: d["halo"].eq(0),
            expected_value=0,
            note="no halo means zero volume",
        ),
        YlivertainenCleaning.DatasetRule(
            column_label="halo", formula=lambda d: d["halo"].eq(1),
            expected_value=1, note="parked rule", active=False,
        ),
    ]
    cleaning_obj.assert_rules(rules)
    log = cleaning_obj._build_cleaning_log()
    rows = log[log["step"] == "assert_rules"].set_index("column")
    checked = rows.loc["volume"]
    assert checked["action"] == "checked"
    assert checked["criterion"] == "no halo means zero volume"
    assert (checked["n_matched"], checked["n_correct"], checked["n_violations"]) == (3, 1, 2)
    assert rows.loc["halo", "action"] == "skipped"


def test_rule_checks_each_row_against_its_own_expected_value(cleaning_obj, capsys):
    # The stored volume must equal a*b*c/2 on that row; row 2 is a typo.
    cleaning_obj.df_deduplicated = pd.DataFrame({
        "a": [2.0, 3.0, 4.0], "b": [1.0, 1.0, 1.0], "c": [1.0, 2.0, 1.0],
        "volume": [1.004, 9.0, 2.0]})
    rule = YlivertainenCleaning.DatasetRule(
        column_label="volume",
        formula=lambda d: d[["a", "b", "c", "volume"]].notna().all(axis=1),
        expected_value=lambda d: d["a"] * d["b"] * d["c"] / 2,
        tolerance=0.01,
        note="stored volume equals a*b*c/2",
    )
    cleaning_obj.assert_rules([rule])
    out = capsys.readouterr().out
    assert cleaning_obj.df_rule_violations.index.tolist() == [1]
    assert (cleaning_obj.assert_rules_log[0]["n_matched"],
            cleaning_obj.assert_rules_log[0]["n_correct"],
            cleaning_obj.assert_rules_log[0]["n_violations"]) == (3, 2, 1)
    assert "per-row formula (±0.01)" in out
    counts = " ".join(out.split())
    for line in ("Checked 3", "Already correct 2", "Violations 1", "Corrected 0"):
        assert line in counts
    assert cleaning_obj.df_postrules["volume"].tolist() == [1.004, 9.0, 2.0]
    assert cleaning_obj.assert_rules_log[0]["expected_value"] == "per-row formula"


def test_rule_on_a_yes_no_column_compares_values_not_differences(cleaning_obj):
    # A yes/no column checked against a per-row yes/no formula: row 1 disagrees. Subtracting booleans crashed.
    cleaning_obj.df_deduplicated = pd.DataFrame({
        "gg": [1.0, 3.0, 2.0], "flag": pd.array([False, False, False], dtype="boolean")})
    rule = YlivertainenCleaning.DatasetRule(
        column_label="flag", formula=lambda d: d["gg"].notna(),
        expected_value=lambda d: (d["gg"] >= 3).astype("boolean"), note="flag means grade group 3 or more")
    cleaning_obj.assert_rules([rule])
    assert cleaning_obj.df_rule_violations.index.tolist() == [1]


def test_excel_and_csv_load_the_same_table(tmp_path):
    table = pd.DataFrame({"Vecums": [45, 61], "Dzimums": ["M", "F"]})
    table.to_csv(tmp_path / "raw.csv", index=False)
    table.to_excel(tmp_path / "raw.xlsx", index=False)
    from_csv = YlivertainenCleaning(tmp_path / "raw.csv").df_precleaning
    from_xlsx = YlivertainenCleaning(tmp_path / "raw.xlsx").df_precleaning
    pd.testing.assert_frame_equal(from_csv, from_xlsx)
    assert from_xlsx.attrs["source_files"] == [str(tmp_path / "raw.xlsx")]
    with pytest.raises(ValueError, match="Unknown File Format"):
        YlivertainenCleaning(tmp_path / "raw.txt")


def test_schema_is_inferred_only_when_a_template_needs_it(cleaning_obj, tiny_df, capsys):
    cleaning_obj.df_postrename = tiny_df
    assert cleaning_obj.schema_inferred is None
    cleaning_obj.print_schema_template()
    assert "'note': ColSpec(name='note', kind='text')" in capsys.readouterr().out
    assert cleaning_obj.schema_inferred["event"].kind == "binary"


def test_apply_schema_stores_its_result(cleaning_obj, tiny_df, tiny_schema):
    out = _schema_applied(cleaning_obj, tiny_df, dict(tiny_schema))
    assert cleaning_obj.df_postschema is out


def _flow_log():
    rows = [("cohort year", True, 100, 100, "all years"),
            ("in brain", True, 100, 90, "Inside the region"),
            ("switched off", False, 90, 90, "Not applied"),
            ("has grade", True, 90, 88, "Grade recorded")]
    return pd.DataFrame([{"name": n, "active": a, "rows_before": b, "rows_after": e, "rows_removed": b - e, "note": t}
                         for n, a, b, e, t in rows])


def test_flowchart_counts_come_from_the_row_filter_log(cleaning_obj):
    cleaning_obj.row_filter_log = _flow_log()
    assert cleaning_obj._flow() == {"identified": 100, "included": 88,
                                    "exclusions": [("Inside the region", 10), ("Grade recorded", 2)]}


def test_flowchart_is_drawn_with_every_count(cleaning_obj):
    import matplotlib.figure
    from heavy_machinery.design import YlivertainenPlotStyle
    cleaning_obj.row_filter_log = _flow_log()
    fig, title, legend = YlivertainenPlotStyle(profile="general").plot_flowchart(cleaning_obj)
    words = " ".join(t.get_text() for t in fig.axes[0].texts)
    for part in ("n = 100", "n = 88", "Excluded (n = 12)", "(n = 10)", "(n = 2)"):
        assert part in words
    assert "Not applied" not in words and title and legend
    assert isinstance(cleaning_obj.flowchart, matplotlib.figure.Figure)


def test_iso_dates_keep_their_month_and_dotted_dates_are_day_first(cleaning_obj):
    df = pd.DataFrame({"visit_date": ["2024-09-05", "05.09.2024.", "05.09.2024", "2024-09-05 10:00"]})
    schema = {"visit_date": ColSpec("visit_date", "datetime", datetime_bin="full")}
    out = _schema_applied(cleaning_obj, df, schema)
    assert out["visit_date"].dt.strftime("%Y-%m-%d").tolist() == ["2024-09-05"] * 4


def test_a_stray_space_does_not_turn_a_category_into_missing(cleaning_obj, capsys):
    """' 2' in Stage is grade 2, so the patient is not silently excluded as 'no Stage'."""
    df = pd.DataFrame({"stage": ["1", " 2", "3 ", "x"], "sign_a": [" ja", "nē ", "1", "0"]})
    schema = {"stage": ColSpec("stage", "ordinal", ordered_levels=["1", "2", "3"]),
              "sign_a": ColSpec("sign_a", "binary")}
    out = _schema_applied(cleaning_obj, df, schema)
    assert out["stage"].astype(object).where(out["stage"].notna(), None).tolist() == ["1", "2", "3", None]
    assert out["sign_a"].tolist() == [True, False, True, False]
    printed = capsys.readouterr().out
    assert "stage: 1 value(s) became missing" in printed
    assert "sign_a" not in printed




def test_numbers_from_excel_match_text_ordinal_levels(cleaning_obj):
    # Excel gives grade group 2 as the number 2.0; the declared levels are "1".."5". RPE lost every value.
    out = _schema_applied(cleaning_obj, pd.DataFrame({"gg": [2.0, 1, None, "3"]}),
                          {"gg": ColSpec("gg", "ordinal", ordered_levels=["1", "2", "3"])})
    assert out["gg"].astype(object).tolist() == ["2", "1", np.nan, "3"]


def test_a_number_from_excel_meets_a_text_replace_key(cleaning_obj):
    out = _schema_applied(cleaning_obj, pd.DataFrame({"p": [0, 3.0]}),
                          {"p": ColSpec("p", "ordinal", replace={"0": "none"}, ordered_levels=["none", "3"])})
    assert out["p"].astype(object).tolist() == ["none", "3"]


def test_number_replace_keys_still_match_numbers(cleaning_obj):
    # A sheet may code FAST as 1..5 and maps the numbers to text levels; they must stay numbers until replaced.
    out = _schema_applied(cleaning_obj, pd.DataFrame({"fast": [1, 2, 5]}),
                          {"fast": ColSpec("fast", "ordinal", nulls=(5,), replace={1: "negative", 2: "lvo"},
                                           ordered_levels=["negative", "lvo"])})
    assert out["fast"].astype(object).tolist() == ["negative", "lvo", np.nan]
