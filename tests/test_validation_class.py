"""Class-based Pandera validation, using synthetic data only."""

from heavy_machinery import OUTPUT_ROOT
import pandas as pd
import pandera.pandas as pa
import pytest

from heavy_machinery.validation import YlivertainenValidation


def test_default_report_goes_to_the_repo_outputs():
    assert YlivertainenValidation().output_path == OUTPUT_ROOT / "cleaning" / "schema_validation.json"


def test_validates_saves_and_checks_category_order(tmp_path):
    validator = YlivertainenValidation()
    validator.output_path = tmp_path / "schema_validation.json"
    schema = pa.DataFrameSchema({
        "grade": pa.Column("category", checks=list(validator.category_validation(
            ("low", "high"), ordered=True))),
    }, strict=True)
    df = pd.DataFrame({"grade": pd.Categorical(["low", "high"],
                                             categories=["low", "high"], ordered=True)})
    validator.pandera_validate(schema, df)
    assert validator.output_path.exists()
    assert validator.failure_cases.empty
    bad = df.copy()
    bad["grade"] = bad.grade.cat.reorder_categories(["high", "low"])
    with pytest.raises(pa.errors.SchemaErrors):
        validator.pandera_validate(schema, bad)


def test_collects_failures_raises_and_does_not_save(tmp_path):
    validator = YlivertainenValidation()
    validator.output_path = tmp_path / "schema_validation.json"
    schema = pa.DataFrameSchema({"age": pa.Column("int64", checks=pa.Check.ge(18))}, strict=True)
    with pytest.raises(pa.errors.SchemaErrors):
        validator.pandera_validate(schema, pd.DataFrame({"age": [2, 3]}))
    assert len(validator.failure_cases) == 2
    assert not validator.output_path.exists()
    validator.pandera_validate(schema, pd.DataFrame({"age": [20]}))
    assert validator.failure_cases.empty


def test_every_imputed_frame_is_checked(tmp_path):
    validator = YlivertainenValidation()
    schema = pa.DataFrameSchema({"x": pa.Column("int64")}, strict=True)
    valid = pd.DataFrame({"x": [1]})
    validator.validate_imputed_frames(schema, [valid, valid.copy()])
    with pytest.raises(pa.errors.SchemaErrors):
        validator.validate_imputed_frames(schema, [valid, valid.assign(extra=2)])


def test_generated_template_executes_and_preserves_dtypes(tmp_path, capsys):
    validator = YlivertainenValidation()
    df = pd.DataFrame({
        "count": pd.Series([1, None], dtype="Int64"),
        "flag": pd.Series([True, None], dtype="boolean"),
        "amount": pd.Series([1.5, None], dtype="Float64"),
        "label": pd.Series(["a", "b"], dtype="string"),
        "date": pd.to_datetime(["2020-01-01", None]),
        "category": pd.Categorical(["a", "b"], categories=["a", "b"], ordered=True),
    })
    validator.pandera_template(df)
    namespace = {}
    exec(capsys.readouterr().out, namespace)
    schema = namespace["schema"]  # the name pandera_valid.py defines
    schema(df, lazy=True)
    assert str(schema.columns["count"].dtype) == "Int64"
    assert schema.columns["category"].checks[0].statistics["ordered"] is True


def test_project_schema_imports_without_changing_rules():
    from library_of_stones.pandera_valid import schema
    assert schema.strict
    assert not schema.columns["stage"].nullable
    assert schema.columns["id"].unique
    assert len(schema.columns["age"].checks) == 2


@pytest.mark.parametrize("column, bad, smallest_ok", [
    ("lesion_volume", 0.0, 0.3),
    ("diameter_cm", 0.0, 0.2),
    ("halo_volume_cm3", -1.0, 0.0),
])
def test_project_schema_rejects_impossible_sizes(column, bad, smallest_ok):
    from library_of_stones.pandera_valid import schema
    rule = schema.columns[column]
    rule.validate(pd.DataFrame({column: pd.array([smallest_ok, None], dtype="Float64")}))
    with pytest.raises(pa.errors.SchemaError):
        rule.validate(pd.DataFrame({column: pd.array([bad], dtype="Float64")}))
