"""Synthetic checks for the class-based derivation workflow."""

import json

import pandas as pd
import pytest

from library_of_stones.derivations import DERIVE
from library_of_stones.end_schema import ColSpec


@pytest.fixture
def cleaning(cleaning_obj):
    cleaning_obj.df_rowfiltered = pd.DataFrame({"x": [1.0, None, 3.0]})
    cleaning_obj.schema_finalized = {"x": ColSpec("x", "continuous")}
    return cleaning_obj


def rule(name="double", **changes):
    values = dict(name=name, sources=["x"], formula=lambda d: d.x * 2,
                  formula_text="x * 2", kind="continuous", note="Double x.")
    values.update(changes)
    return DERIVE(**values)


def test_sequential_results_and_csv(cleaning):
    assert cleaning.df_postderivation is None
    definitions = [
        rule(),
        rule("next", sources=["double"], formula=lambda d: d.double + 1,
             formula_text="double + 1"),
        rule("off"),
    ]
    out = cleaning.apply_derivations(definitions)
    log = cleaning.derivation_log
    assert cleaning.df_postderivation is out
    assert out["next"].tolist()[0] == 3
    assert out["next"].isna().sum() == 1
    assert "off" in out
    assert log.status.tolist() == ["created", "created", "created"]
    assert log.rows_missing.iloc[:2].tolist() == [1, 1]
    from heavy_machinery.dda import YlivertainenDDA
    assert list(YlivertainenDDA(cleaning).df_dda) == ["x", "double", "next", "off"]
    assert "double" in cleaning.schema_derived
    assert "double" not in cleaning.schema_finalized
    saved = pd.read_csv(cleaning.output_root / "cleaning" / "derivation_log.csv")
    assert json.loads(saved.sources[1]) == ["double"]
    assert "use_in" not in saved.columns
    assert saved.formula[0] == "x * 2"
    assert saved.note[0] == "Double x."
    assert saved.error.isna().all()


def test_rerun_rebuilds_columns_and_replaces_audit(cleaning):
    cleaning.apply_derivations([rule()])
    out = cleaning.apply_derivations([rule()])
    log = cleaning.derivation_log
    assert list(out) == ["x", "double"]
    assert len(log) == 1
    assert "double" in cleaning.schema_derived
    cleaning.apply_derivations([])
    assert list(cleaning.df_postderivation) == ["x"]
    saved = pd.read_csv(cleaning.output_root / "cleaning" / "derivation_log.csv")
    assert saved.empty and "status" in saved


@pytest.mark.parametrize("changes", [
    {"formula": lambda d: pd.Series([1, 2, 3], index=[3, 4, 5])},
    {"sources": ["missing"]},
    {"formula": lambda d: d["missing"]},
    {"formula": "not callable"},
    {"kind": "count", "formula": lambda d: d.x / 2},
    {"name": "x"},
    {"kind": "ordinal", "levels": [1, 3], "ordered": False},
    {"kind": "nominal", "levels": [1], "formula": lambda d: d.x},
])
def test_failures_saved_without_publishing_partial_data(cleaning, changes):
    cleaning.apply_derivations([rule()])
    with pytest.raises(ValueError, match="Derivation"):
        cleaning.apply_derivations([rule(**changes), rule("valid")])
    assert cleaning.df_postderivation is None
    assert cleaning.schema_derived is None
    assert cleaning.derivation_log.status.tolist() == ["error", "created"]
    saved = pd.read_csv(cleaning.output_root / "cleaning" / "derivation_log.csv")
    assert saved.error.notna().iloc[0]
    assert list(cleaning.df_rowfiltered) == ["x"]


def test_categorical_levels(cleaning):
    definition = rule("category", formula=lambda d: d.x,
                      formula_text="x", kind="ordinal", levels=[1, 3], ordered=True)
    out = cleaning.apply_derivations([definition])
    assert out.category.cat.categories.tolist() == [1, 3]
    assert out.category.cat.ordered


def test_duplicate_names_rejected(cleaning):
    with pytest.raises(ValueError, match="Derivation"):
        cleaning.apply_derivations([rule(), rule()])
    assert cleaning.derivation_log.status.tolist() == ["error", "error"]


def test_derivation_definition_and_validation_coverage():
    from dataclasses import fields
    from library_of_stones.derivations import DERIVATIONS
    from library_of_stones.pandera_valid import schema
    assert not {'active', 'hide_sources', 'use_in'} & {f.name for f in fields(DERIVE)}
    names = {spec.name for spec in DERIVATIONS}
    assert names <= set(schema.columns)
    assert not {'lab_pct_mid', 'lab_pct_group'} & names


