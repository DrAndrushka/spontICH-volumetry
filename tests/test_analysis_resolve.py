"""resolve_inferential_variants refuses unknown predictors."""

from __future__ import annotations

import pandas as pd
import pytest

from heavy_machinery.inferential_multivariate import resolve_inferential_variants


def test_a_predictor_that_matches_nothing_is_refused(tmp_path):
    """Two published models were fitted with five predictors instead of seven.

    A rename nobody followed through used to vanish in silence: the model kept
    its title and its citation, printed its own EPV and AUC, and read as a
    replication of the paper it named.
    """
    df = pd.DataFrame({"high_stage": [True, False], "male": [True, False]})
    variants = [dict(id="m", target="high_stage", predictors=["male", "irregular_margin"])]
    with pytest.raises(KeyError, match="not the model it says it is"):
        resolve_inferential_variants(df, variants)


