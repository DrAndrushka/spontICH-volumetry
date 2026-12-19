"""Tests for ModelComparison — paired delta-AUC and D2 pooling."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from heavy_machinery.inferential_multivariate import DeLong, ModelComparison
def test_d2_pool_is_significant_for_large_consistent_chi_squares():
    out = ModelComparison.d2_pool([30.0] * 20, k=1)
    assert out["p"] < 0.001


def test_d2_pool_is_not_significant_for_small_chi_squares():
    out = ModelComparison.d2_pool([0.1] * 20, k=1)
    assert out["p"] > 0.5


def test_d2_pool_rejects_an_empty_set():
    with pytest.raises(ValueError, match="at least one"):
        ModelComparison.d2_pool([], k=1)


def test_d2_pool_matches_the_r_reference_implementation():
    """Pins the formula against miceadds::micombine.chisquare (R), which
    implements Li, Meng, Raghunathan & Rubin 1991 directly. These numbers
    are external ground truth — if this test fails, the formula changed,
    not the reference."""
    out = ModelComparison.d2_pool([5.0, 12.0, 3.0, 20.0, 7.0], k=3)
    assert out["statistic"] == pytest.approx(0.4324380610, rel=1e-6)
    assert out["df_den"] == pytest.approx(6.089180, rel=1e-6)
    assert out["p"] == pytest.approx(0.7374592858, rel=1e-6)
    assert out["df_num"] == 3


def test_fit_single_predictors_returns_one_entry_per_predictor():
    import numpy as np, pandas as pd
    from library_of_stones.end_schema import ColSpec
    rng = np.random.RandomState(11)
    n = 200
    y = rng.binomial(1, 0.35, n)
    df = pd.DataFrame({
        "event": y.astype(bool),
        "a": y * 1.1 + rng.normal(size=n),
        "b": rng.normal(size=n),
    })
    schema = {"event": ColSpec("event", "binary"),
              "a": ColSpec("a", "continuous"), "b": ColSpec("b", "continuous")}
    out = ModelComparison.fit_single_predictors([df], schema, ["a", "b"], "event", n_bootstrap=30)
    assert set(out) == {"a", "b"}
    assert out["a"]["auc_corrected"] > out["b"]["auc_corrected"]
    assert len(out["a"]["validation"]["resample_train_aucs"]) == 30
    assert out["a"]["n"] == n
    assert len(out["a"]["y"]) == n
    assert set(out["a"]["y"]) <= {0, 1}


def test_run_comparison_stage_writes_all_three_tables(tmp_path):
    import numpy as np, pandas as pd
    from library_of_stones.end_schema import ColSpec
    rng = np.random.RandomState(5)
    n = 220
    y = rng.binomial(1, 0.35, n)
    df = pd.DataFrame({
        "event": y.astype(bool),
        "a": y * 1.2 + rng.normal(size=n),
        "b": y * 0.5 + rng.normal(size=n),
        "c": rng.normal(size=n),
    })
    schema = {"event": ColSpec("event", "binary"),
              **{k: ColSpec(k, "continuous") for k in ("a", "b", "c")}}
    variants = [{"model_id": "m1", "predictors": ["a", "b"]}]
    out = ModelComparison.run_comparison_stage(
        df, schema, variants, "event", tmp_path,
        n_bootstrap=30, candidates=["a", "b", "c"], k_top=2,
        assert_reference=False)
    assert not list(tmp_path.glob("*.csv"))
    pd.testing.assert_frame_equal(pd.read_parquet(tmp_path / "single_predictors.parquet"),
                                  out["single_predictor_reference"])
    pd.testing.assert_frame_equal(pd.read_parquet(tmp_path / "selection.parquet"),
                                  out["top_variable_selection"])
    # Comparison estimates retain precision before numeric ranking/display.
    assert any(v != round(v, 3) for v in out["model_vs_single_auc"].auc_model_corrected)
    vs_tbl = out["model_vs_single_auc"]
    assert set(vs_tbl["single"]) == {"a", "b"}
    assert {"delta_auc_corrected", "delta_auc_apparent", "delta_ci_lo",
            "delta_ci_hi", "n_resamples", "d2_p", "d2_p_holm"} <= set(vs_tbl.columns)
    # Holm within each model: one family per model, over its own predictors.
    from statsmodels.stats.multitest import multipletests
    for _, rows in vs_tbl.groupby("model_id"):
        assert rows["d2_p_holm"].to_numpy() == pytest.approx(multipletests(rows["d2_p"], method="holm")[1])
    # The published AUC columns must subtract to the published point estimate.
    row = vs_tbl.iloc[0]
    assert row["delta_auc_corrected"] == pytest.approx(
        row["auc_model_corrected"] - row["auc_single_corrected"], abs=1e-9)
    # No model here is in selected_model_ids (default None), so nothing
    # re-runs selection inside its bootstrap. The column must still be
    # present with a stable schema -- all zeros, not absent -- because a
    # reader (or a downstream loader) should never see the column vanish
    # just because this run happened not to have a data-selected model.
    sel_tbl = out["top_variable_selection"]
    assert "resample_selection_count" in sel_tbl.columns
    assert (sel_tbl["resample_selection_count"] == 0).all()


SELECTION_COLUMNS = ["variable", "auc_mean", "auc_min", "auc_max",
                     "discrimination_mean", "discrimination_min", "discrimination_max",
                     "kept", "rank", "exclusion_reason", "imputations", "resample_selection_count",
                     "resample_selection_total"]


def test_selection_table_lists_every_candidate_with_its_auc_spread(tmp_path, monkeypatch):
    """Every candidate gets a row with mean (min–max) AUC and discrimination over
    the imputations — including one the walk never reached and one no resample
    picked. Kept rows come first, then strongest discrimination."""
    import numpy as np, pandas as pd
    from library_of_stones.end_schema import ColSpec
    from heavy_machinery.inferential_multivariate import ModelValidation
    rng = np.random.RandomState(11)
    n = 200
    y = rng.binomial(1, 0.4, n)
    df = pd.DataFrame({
        "event": y.astype(bool),
        "a": y * 1.4 + rng.normal(size=n),   # clear full-cohort winner
        "b": -(y * 0.6) + rng.normal(size=n),  # protective: AUC below 0.5
        "c": rng.normal(size=n),
    })
    schema = {"event": ColSpec("event", "binary"),
              **{k: ColSpec(k, "continuous") for k in ("a", "b", "c")}}
    variants = [{"model_id": "sel", "predictors": ["a"]}]
    real = ModelValidation.validate_imputed_frames

    def fake(frames, target, design_cols, **kwargs):
        result = real(frames, target, design_cols, **kwargs)
        if kwargs.get("selection_k") is not None:
            result["selection_counts"] = {"a": 35, "b": 5}
        return result

    monkeypatch.setattr(ModelValidation, "validate_imputed_frames", fake)
    out = ModelComparison.run_comparison_stage(
        df, schema, variants, "event", tmp_path,
        n_bootstrap=40, candidates=["a", "b", "c"], k_top=1,
        assert_reference=False, selected_model_ids={"sel"})

    sel_tbl = out["top_variable_selection"]
    assert list(sel_tbl.columns) == SELECTION_COLUMNS
    assert list(sel_tbl["variable"]) == ["a", "b", "c"]
    assert sel_tbl["kept"].tolist() == [True, False, False]
    assert sel_tbl["exclusion_reason"].tolist() == ["", "not reached (1 picked)", "not reached (1 picked)"]
    assert sel_tbl["resample_selection_count"].tolist() == [35, 5, 0]
    assert (sel_tbl["imputations"] == 1).all()
    for stat in ("auc", "discrimination"):
        assert sel_tbl[f"{stat}_mean"].notna().all()
        assert (sel_tbl[f"{stat}_min"] <= sel_tbl[f"{stat}_mean"]).all()
        assert (sel_tbl[f"{stat}_mean"] <= sel_tbl[f"{stat}_max"]).all()
    b = sel_tbl.set_index("variable").loc["b"]
    assert b["auc_mean"] < 0.5
    assert b["discrimination_mean"] == pytest.approx(1 - b["auc_mean"])
    assert b["auc_mean"] == pytest.approx(
        DeLong.roc_auc(y, df["b"].to_numpy(float)))
    pd.testing.assert_frame_equal(pd.read_parquet(tmp_path / "selection.parquet"), sel_tbl)


def test_selection_auc_spread_is_over_the_imputations():
    """Two imputations that differ in one patient give a real min–max spread;
    the mean is the mean of the two AUCs."""
    import numpy as np, pandas as pd
    from heavy_machinery.inferential_multivariate import VariableSelection
    rng = np.random.RandomState(3)
    n = 120
    y = rng.binomial(1, 0.4, n)
    one = pd.DataFrame({"a": y * 1.0 + rng.normal(size=n)})
    two = one.copy()
    two.iloc[:20, 0] = rng.normal(size=20) + 3
    summary = VariableSelection.candidate_auc_summary([one, two], y, ["a"]).set_index("variable")
    aucs = [DeLong.roc_auc(y, f["a"].to_numpy(float)) for f in (one, two)]
    assert summary.loc["a", "auc_min"] == pytest.approx(min(aucs))
    assert summary.loc["a", "auc_max"] == pytest.approx(max(aucs))
    assert summary.loc["a", "auc_mean"] == pytest.approx(np.mean(aucs))
    assert summary.loc["a", "auc_min"] < summary.loc["a", "auc_max"]


def test_the_selected_models_validation_sees_every_candidate(tmp_path, monkeypatch):
    """The one model in ``selected_model_ids`` re-runs selection inside every
    bootstrap resample, so the frames its validation gets must hold the whole
    candidate pool, not just its own columns -- otherwise it chooses k out of k,
    a no-op that silently drops the optimism correction to fit-only."""
    import numpy as np, pandas as pd
    from library_of_stones.end_schema import ColSpec
    from heavy_machinery.inferential_multivariate import ModelValidation
    rng = np.random.RandomState(7)
    n = 200
    y = rng.binomial(1, 0.4, n)
    df = pd.DataFrame({
        "event": y.astype(bool),
        "a": y * 1.1 + rng.normal(size=n),
        "b": y * 0.6 + rng.normal(size=n),
        "c": y * 0.9 + rng.normal(size=n),
        "d": rng.normal(size=n),
    })
    schema = {"event": ColSpec("event", "binary"),
              **{k: ColSpec(k, "continuous") for k in ("a", "b", "c", "d")}}
    variants = [{"model_id": "sel", "predictors": ["a", "b"]}]

    seen_columns = {}
    real = ModelValidation.validate_imputed_frames

    def spy(frames, target, design_cols, **kwargs):
        if kwargs.get("selection_k") is not None:
            seen_columns["cols"] = set(frames[0].columns)
        return real(frames, target, design_cols, **kwargs)

    monkeypatch.setattr(ModelValidation, "validate_imputed_frames", spy)
    ModelComparison.run_comparison_stage(
        df, schema, variants, "event", tmp_path,
        n_bootstrap=15, candidates=["a", "b", "c", "d"], k_top=2,
        assert_reference=False, selected_model_ids={"sel"})

    assert seen_columns, "the selected model was never validated with re-selection"
    assert seen_columns["cols"] >= {"event", "a", "b", "c", "d"}


def _toy_cohort(n=220, seed=5):
    """Three continuous predictors of decreasing strength, plus the outcome."""
    import numpy as np, pandas as pd
    from library_of_stones.end_schema import ColSpec
    rng = np.random.RandomState(seed)
    y = rng.binomial(1, 0.35, n)
    df = pd.DataFrame({
        "event": y.astype(bool),
        "a": y * 1.2 + rng.normal(size=n),
        "b": y * 0.5 + rng.normal(size=n),
        "c": rng.normal(size=n),
    })
    schema = {"event": ColSpec("event", "binary"),
              **{k: ColSpec(k, "continuous") for k in ("a", "b", "c")}}
    return df, schema


def test_a_one_predictor_model_gets_no_self_comparison_row():
    """A model with a single predictor IS that predictor, so comparing the two
    yields delta exactly 0, a zero-width interval and p=1 -- a tautology in the
    headline table. It must not be written. The multi-predictor model beside it
    still gets its rows, so this is a targeted skip, not a broken loop."""
    import tempfile
    from pathlib import Path
    df, schema = _toy_cohort()
    variants = [{"model_id": "solo", "predictors": ["a"]},
                {"model_id": "pair", "predictors": ["a", "b"]}]
    with tempfile.TemporaryDirectory() as d:
        out = ModelComparison.run_comparison_stage(
            df, schema, variants, "event", Path(d),
            n_bootstrap=30, candidates=["a", "b", "c"], k_top=2,
            assert_reference=False)
    vs_tbl = out["model_vs_single_auc"]
    assert "solo" not in set(vs_tbl["model_id"])
    assert set(vs_tbl[vs_tbl.model_id == "pair"]["single"]) == {"a", "b"}
    # The skipped model's predictor is still a yardstick everywhere else.
    assert "a" in set(out["single_predictor_reference"]["predictor"])


def test_selector_k_comes_from_the_model_not_from_k_top(monkeypatch):
    """Two data-selected models of different sizes must each re-pick their OWN
    number of variables inside the bootstrap. Deriving k from the model (rather
    than from the k_top parameter, which belongs to the full-cohort audit walk)
    is what lets a 1-variable and a 6-variable model share one code path."""
    import tempfile
    from pathlib import Path
    from heavy_machinery.inferential_multivariate import ModelValidation
    seen = set()
    real = ModelValidation.validate_imputed_frames

    def spy(frames, target, design_cols, **kwargs):
        if kwargs.get("selection_k") is not None:
            seen.add(kwargs["selection_k"])
        return real(frames, target, design_cols, **kwargs)

    monkeypatch.setattr(ModelValidation, "validate_imputed_frames", spy)
    df, schema = _toy_cohort()
    variants = [{"model_id": "solo", "predictors": ["a"]},
                {"model_id": "pair", "predictors": ["a", "b"]}]
    with tempfile.TemporaryDirectory() as d:
        ModelComparison.run_comparison_stage(
            df, schema, variants, "event", Path(d),
            n_bootstrap=20, candidates=["a", "b", "c"], k_top=2,
            selected_model_ids={"solo", "pair"}, assert_reference=False)
    # k=1 for the one-predictor model, k=2 for the two-predictor one. If k came
    # from k_top both would be 2 and this would show a single key.
    assert seen == {1, 2}, seen


@pytest.mark.parametrize('right_ids,right_y', [
    ([11, 12, 14], [0, 1, 0]),
    ([13, 12, 11], [0, 1, 0]),
    ([11, 12, 13], [1, 1, 0]),
])
def test_patient_pairing_rejects_changed_ids_order_or_outcomes(right_ids, right_y):
    with pytest.raises(ValueError, match='same patients.*same order'):
        ModelComparison._require_same_patients([11, 12, 13], [0, 1, 0], right_ids, right_y,
                                  comparison='model vs single')


@pytest.mark.parametrize('ids', [[11, 11, 13], [11, None, 13]])
def test_patient_pairing_rejects_ambiguous_identity(ids):
    with pytest.raises(ValueError, match='unique.*nonmissing'):
        ModelComparison._require_same_patients(ids, [0, 1, 0], ids, [0, 1, 0], comparison='model vs single')


def test_patient_pairing_accepts_matching_nonconsecutive_indices():
    ModelComparison._require_same_patients([11, 25, 98], [0, 1, 0], [11, 25, 98], [0, 1, 0],
                              comparison='model vs single')


def test_comparison_stage_rejects_reordered_single_patients(tmp_path, monkeypatch):
    df, schema = _toy_cohort(n=150)
    original = ModelComparison.fit_single_predictors
    def reordered(*args, **kwargs):
        result = original(*args, **kwargs)
        for item in result.values():
            item['patient_index'] = df.index[::-1].copy()
        return result
    monkeypatch.setattr(ModelComparison, 'fit_single_predictors', reordered)
    with pytest.raises(ValueError, match='same patients.*same order'):
        ModelComparison.run_comparison_stage(df, schema,
            [{'model_id':'pair', 'predictors':['a','b']}], 'event', tmp_path,
            n_bootstrap=10, candidates=['a','b','c'], k_top=2, assert_reference=False)


def test_selected_reference_rejects_same_size_different_patients():
    mat = {'patient_index':[10,20,30], 'y':[0,1,0], 'auc_corrected':.7,
           'resample_ids':[0,1,2], 'resample_aucs':[.7,.71,.72]}
    ref = {**mat, 'patient_index':[10,20,40]}
    with pytest.raises(ValueError, match='same patients.*same order'):
        ModelComparison.selected_reference_ci(mat, ref)


def test_selected_reference_keeps_resample_id_alignment_for_matching_patients():
    mat = {'patient_index':[10,20,30], 'y':[0,1,0], 'auc_corrected':.75, 'auc_apparent':.78,
           'resample_ids':[0,2,3], 'resample_train_aucs':[.7,.74,.76]}
    ref = {'patient_index':[10,20,30], 'y':[0,1,0], 'auc_corrected':.65, 'auc_apparent':.66,
           'resample_ids':[0,1,3], 'resample_train_aucs':[.6,.64,.63]}
    lo, hi, n = ModelComparison.selected_reference_ci(mat, ref)
    diffs = np.array([.7-.6, .76-.63])  # draws 0 and 3: the only ones both arms finished
    expected = np.percentile(diffs,[2.5,97.5]) + ((.75-.65) - (.78-.66))
    assert n == 2
    np.testing.assert_allclose([lo,hi], expected)


@pytest.mark.parametrize('full,single,reason', [
    (['a'], 'a', 'no additional'),
    (['b','c'], 'a', 'not contained'),
])
def test_nested_fit_test_rejects_invalid_model_pairs(full, single, reason):
    df, schema = _toy_cohort(n=150)
    with pytest.raises(ValueError, match=reason):
        ModelComparison._nested_chi2_per_imputation([df, df.copy()], schema, 'event', full, single)


def test_nested_fit_test_requires_same_terms_across_imputations(monkeypatch):
    from heavy_machinery.inferential_multivariate import ModelValidation
    df, schema = _toy_cohort(n=150)
    other = df.copy(); other.attrs['second'] = True
    real = ModelValidation.build_complete_case_frame
    def changing(frame, schema, predictors, target, **kwargs):
        if frame.attrs.get('second') and len(predictors)>1:
            predictors = ['a','c']
        return real(frame, schema, predictors, target, **kwargs)
    monkeypatch.setattr(ModelValidation, 'build_complete_case_frame', changing)
    with pytest.raises(ValueError, match='change across imputations'):
        ModelComparison._nested_chi2_per_imputation([df, other], schema, 'event', ['a','b'], 'a')


def test_model_fit_support_table_matches_comparison_and_saves_precision(tmp_path):
    import pandas as pd
    df, schema = _toy_cohort(n=150)
    result = ModelComparison.run_comparison_stage(df, schema,
        [{'model_id':'pair','predictors':['a','b']}], 'event', tmp_path,
        n_bootstrap=10, candidates=['a','b','c'], k_top=2, assert_reference=False,
        frames=[df,df.copy()])
    table = result['model_fit_comparison']
    assert len(table) == 1
    row = table.iloc[0]
    assert row['additional_terms'] == 1 and row['imputations'] == 2
    source = result['model_vs_single_auc'].set_index('single').loc[row['single_predictor']]
    assert row['p'] == source.d2_p
    assert row['p_holm'] == pytest.approx(row['p'])  # one model: a family of one
    assert row['status'] == 'Exploratory: comparator selected using these data.'
    pd.testing.assert_frame_equal(table, pd.read_parquet(tmp_path/'model_fit_comparison.parquet'))


def test_invalid_fit_test_leaves_blank_p_with_reason(tmp_path, monkeypatch):
    df, schema = _toy_cohort(n=150)
    def invalid(*a, **kw):
        raise ModelComparison._InvalidModelComparison('Single-predictor terms are not contained in the fitted larger model.')
    monkeypatch.setattr(ModelComparison, '_nested_chi2_per_imputation', invalid)
    result = ModelComparison.run_comparison_stage(df, schema,
        [{'model_id':'pair','predictors':['a','b']}], 'event', tmp_path,
        n_bootstrap=10, candidates=['a','b','c'], k_top=2, assert_reference=False)
    row = result['model_fit_comparison'].iloc[0]
    assert np.isnan(row['p'])
    assert 'not contained' in row['status']
    assert result['model_vs_single_auc'].d2_p.isna().all()


def test_vif_removal_can_invalidate_nested_fit_test():
    from library_of_stones.end_schema import ColSpec
    df, schema = _toy_cohort(n=150)
    df['duplicate'] = df.a
    schema['duplicate'] = ColSpec('duplicate', 'continuous')
    with pytest.raises(ValueError, match='not contained|no additional'):
        ModelComparison._nested_chi2_per_imputation([df], schema, 'event', ['a','duplicate'], 'a')


def test_holm_matches_statsmodels_and_leaves_missing_p_blank():
    from statsmodels.stats.multitest import multipletests
    p = pd.Series([0.01, np.nan, 0.04, 0.03, 0.2, 0.0001])
    out = ModelComparison.holm(p)
    valid = p.notna()
    assert out[valid].to_numpy() == pytest.approx(multipletests(p[valid], method="holm")[1])
    assert np.isnan(out[1]) and list(out.index) == list(p.index)
    assert ModelComparison.holm(pd.Series([np.nan])).isna().all()
