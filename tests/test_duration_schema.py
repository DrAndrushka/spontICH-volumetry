"""Duration support without changing the clinical schema."""
from typing import get_args

import pandas as pd
import pytest

from library_of_stones.derivations import DERIVE
from heavy_machinery.validation import YlivertainenValidation
from library_of_stones.end_schema import ColSpec, Kind


def test_duration_kind_and_inference(cleaning_obj):
    assert "timedelta" in get_args(Kind)
    for values in (["1 day", "2 days", None], [None, None, None]):
        series = pd.Series(pd.to_timedelta(values))
        assert cleaning_obj._infer_one(series, len(series), 10) == "timedelta"


@pytest.mark.parametrize("values,unit", [([1, 2, None], "D"), (["1", "2", None], "D"),
                                        (["1 day", "2 days", "bad"], None)])
def test_schema_converts_and_audits_durations(cleaning_obj, values, unit):
    cleaning_obj.df_postrename = pd.DataFrame({"duration": values})
    cleaning_obj.schema_finalized = {"duration": ColSpec("duration", "timedelta", timedelta_unit=unit)}
    result = cleaning_obj.apply_schema()
    assert result.duration.iloc[0] == pd.Timedelta(days=1)
    assert result.duration.iloc[1] == pd.Timedelta(days=2)
    assert pd.isna(result.duration.iloc[2])
    assert (cleaning_obj.output_root / "cleaning" / "schema_coercion.csv").exists()


def test_numeric_duration_requires_unit(cleaning_obj):
    cleaning_obj.df_postrename = pd.DataFrame({"duration": [1, 2, None]})
    cleaning_obj.schema_finalized = {"duration": ColSpec("duration", "timedelta")}
    with pytest.raises(ValueError, match="unit"):
        cleaning_obj.apply_schema()


def test_derived_duration_and_validation_template(cleaning_obj, capsys):
    cleaning_obj.df_rowfiltered = pd.DataFrame({"start": pd.to_datetime(["2020-01-01", None]),
                                           "end": pd.to_datetime(["2020-01-03", None])})
    cleaning_obj.schema_finalized = {}
    result = cleaning_obj.apply_derivations([DERIVE(
        "duration", ["start", "end"], lambda d: d.end - d.start,
        "end - start", "timedelta")])
    assert result.duration.iloc[0] == pd.Timedelta(days=2)
    assert cleaning_obj.schema_derived["duration"].kind == "timedelta"
    capsys.readouterr()
    YlivertainenValidation().pandera_template(result[["duration"]])
    namespace = {}
    exec(capsys.readouterr().out, namespace)
    # Repeated durations are valid; duration columns must not inherit unique=True.
    namespace["schema"](pd.concat([result[["duration"]]] * 2), lazy=True)


def test_schema_template_retains_duration_unit(cleaning_obj, capsys):
    cleaning_obj.schema_inferred = {"duration": ColSpec("duration", "timedelta", timedelta_unit="h")}
    capsys.readouterr()
    cleaning_obj.print_schema_template()
    assert "timedelta_unit='h'" in capsys.readouterr().out
