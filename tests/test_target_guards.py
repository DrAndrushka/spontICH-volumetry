"""Target safety guards: unsupported targets stop with a clear message."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from heavy_machinery.cutpoint import YlivertainenCutpoint
from heavy_machinery.eda import YlivertainenEDA
from heavy_machinery.inferential_multivariate import YlivertainenInferenceMultivariate as Inf
from library_of_stones.end_schema import ColSpec


def _frame():
    rng = np.random.default_rng(1)
    n = 60
    return pd.DataFrame({
        "location": pd.Categorical(rng.choice(["convexity", "central", "falx"], n)),
        "high_stage": rng.uniform(size=n) < 0.4,
        "volume": rng.gamma(2, 10, n),
    })


def _schema():
    return {"location": ColSpec("location", "nominal"), "high_stage": ColSpec("high_stage", "binary"),
            "volume": ColSpec("volume", "continuous")}


def _cleaning():
    return SimpleNamespace(df_postderivation=_frame(), schema_derived=_schema())


def test_eda_stops_on_an_unordered_multilevel_target():
    with pytest.raises(NotImplementedError, match="unordered multi-level"):
        YlivertainenEDA(_cleaning(), target="location", positive_class="falx")


def test_cutpoint_stops_on_an_unordered_multilevel_target():
    with pytest.raises(NotImplementedError, match="unordered multi-level"):
        YlivertainenCutpoint(_frame(), target="location", columns=["volume"], eda=SimpleNamespace(target="location"),
                             rule_out_sensitivity=0.9, rule_in_specificity=0.9, zero_share=0.1)


def test_inference_stops_on_an_unordered_multilevel_target(tmp_output):
    with pytest.raises(NotImplementedError, match="unordered multi-level"):
        Inf._run_inferential([_frame()], _schema(), targets=["location"],
                             variants=[dict(id="m", target="location", predictors=["volume"])],
                             output_root=tmp_output, n_bootstrap=10)


def test_binary_target_passes_the_check():
    YlivertainenEDA(_cleaning(), target="high_stage", positive_class=True)
