"""Stages take their table words and numbers from the profile they are given (general by default)."""
from types import SimpleNamespace

import pandas as pd

from heavy_machinery.dda import YlivertainenDDA
from heavy_machinery.design.general import ProfileStyle
from heavy_machinery.eda import YlivertainenEDA
from heavy_machinery.inferential_multivariate import YlivertainenInferenceMultivariate as Inf
from library_of_stones.end_schema import ColSpec


class Marked(ProfileStyle):
    """A profile whose words and numbers are recognisable."""
    _format_display_value = staticmethod(lambda value, *, p_value=False, column=None: "X")
    prettify_label = staticmethod(lambda name: "LBL")


def _dda(plots=None):
    frame = pd.DataFrame({"value": [1., 2., 4.], "flag": pd.Series([True, False, True], dtype="boolean")})
    schema = {"value": ColSpec("value", "continuous"), "flag": ColSpec("flag", "binary")}
    return YlivertainenDDA(SimpleNamespace(df_postderivation=frame, schema_derived=schema, derived_dependencies=[],
                                           derivation_columns={}, hidden_sources=[]), plots=plots)


def test_dda_tables_use_the_given_profile(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    dda = _dda(Marked())
    dda.generate_tables()
    shown = dda.tables["continuous"].drop(columns=["column"], errors="ignore").to_numpy().ravel()
    assert set(shown) == {"X"}


def test_dda_defaults_to_general(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert _dda().plots.profile == "general"


def test_eda_display_numbers_use_the_given_profile():
    cleaning = SimpleNamespace(df_postderivation=pd.DataFrame({"outcome": [True, False]}),
                               schema_derived={"outcome": ColSpec("outcome", "binary")})
    eda = YlivertainenEDA(cleaning, target="outcome", positive_class=True, plots=Marked())
    assert eda._display_number(0.1234) == "X"
    assert YlivertainenEDA(cleaning, target="outcome", positive_class=True).plots.profile == "general"


def test_inference_tables_and_labels_use_the_given_profile():
    engine = Inf([pd.DataFrame({"high_stage": [True, False]})], {}, plots=Marked(), resamples=1000)
    shown = engine._display_table(pd.DataFrame({"or": [1.234], "p": [0.01]}))
    assert set(shown.to_numpy().ravel()) == {"X"}
    row = pd.Series({"predictor_col": "density", "contrast": ""})
    assert Inf._predictor_label(row, plots=Marked()) == "LBL"
    assert Inf([pd.DataFrame()], {}, resamples=1000).plots.profile == "general"
