"""D-dimer added value (reported in the text): each death and severity model has a twin without D-dimer, paired by name."""
from types import SimpleNamespace

import pandas as pd

from library_of_stones import models


def test_every_model_with_the_marker_has_a_twin_without_it():
    variants = {v["id"]: v["predictors"] for v in models.EXPERIMENTAL_MODEL_VARIANTS}
    with_marker = [m for m, p in variants.items() if models.ADDED_VALUE_OF in p]
    assert "mortality_abc2_log" in with_marker and "mortality_semiauto_log" in with_marker
    for m in with_marker:
        twin = variants[f"{m}_without_{models.ADDED_VALUE_OF}"]
        assert twin == [p for p in variants[m] if p != models.ADDED_VALUE_OF]


def test_pairs_come_only_from_fitted_models():
    from awesome_recode import added_value_pairs
    fitted = ["mortality_abc2_log", "mortality_abc2_log_without_d_dimer_admission",
              "mortality_semiauto_log", "top_1_variable", "severity_abc2_without_d_dimer_admission"]
    inference = SimpleNamespace(results=pd.DataFrame({"model_id": fitted + fitted}))
    assert added_value_pairs(inference) == [("mortality_abc2_log", "mortality_abc2_log_without_d_dimer_admission")]


def test_delta_auc_helpers_pair_the_same_patient_draws():
    import numpy as np
    from awesome_recode import bootstrap_auc_vector, corrected_scale_ci, paired_delta_auc
    rng = np.random.default_rng(1)
    y = np.r_[np.ones(40), np.zeros(60)].astype(int)
    good, noise = y + rng.normal(0, 0.8, 100), rng.normal(0, 1, 100)
    a, b = bootstrap_auc_vector(y, good), bootstrap_auc_vector(y, noise)
    assert a.shape == (1000,) and np.array_equal(a, bootstrap_auc_vector(y, good))   # fixed draws
    same = paired_delta_auc(a, a)
    assert same["ci_lo"] == same["ci_hi"] == 0.0                                       # paired: no spread vs itself
    gain = paired_delta_auc(a, b)
    assert 0 < gain["ci_lo"] < gain["ci_hi"]
    # shifted once by (corrected Δ − apparent Δ): here 0.02 lower
    assert np.allclose(corrected_scale_ci(0.10, 0.30, apparent_combined=0.90, corrected_combined=0.87,
                                          apparent_single=0.80, corrected_single=0.79), (0.08, 0.28))


def test_shared_draws_use_train_minus_test_auc_when_no_optimism_is_saved():
    from awesome_recode import IchAnalyses
    a = {"resample_ids": [0, 1, 2], "resample_train_aucs": [0.95, 0.90, 0.99], "resample_aucs": [0.90, 0.88, 0.80],
         "metrics": [{"metric": "AUC", "apparent": 0.93, "optimism_corrected": 0.0}]}
    b = {"resample_ids": [0, 2], "resample_train_aucs": [0.90, 0.92], "resample_aucs": [0.88, 0.90],
         "metrics": [{"metric": "AUC", "apparent": 0.91, "optimism_corrected": 0.0}]}
    a2, b2 = IchAnalyses._on_shared_draws(a, b)
    assert a2["resample_ids"] == b2["resample_ids"] == [0, 2]                  # draw 1 left out of both
    assert abs(a2["metrics"][0]["optimism_corrected"] - (0.93 - (0.05 + 0.19) / 2)) < 1e-12
    assert abs(b2["metrics"][0]["optimism_corrected"] - (0.91 - (0.02 + 0.02) / 2)) < 1e-12


def test_bootstrap_uses_the_ordinal_c_index_for_three_levels():
    import numpy as np
    from awesome_recode import bootstrap_auc_vector
    from heavy_machinery.inferential_multivariate import ModelValidation
    rng = np.random.default_rng(2)
    codes = rng.integers(0, 3, 90)
    score = codes + rng.normal(0, 1, 90)
    vec = bootstrap_auc_vector(codes, score)
    draws = ModelValidation._resample_indices(90, 1000)
    assert not np.isnan(vec).any()
    assert vec[0] == ModelValidation._c_index(codes[draws[0]], score[draws[0]])
