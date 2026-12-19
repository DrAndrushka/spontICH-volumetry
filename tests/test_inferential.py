"""Tests for inferential.py — Rubin pooling, variants, artifact cleanup."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from statsmodels.tools.sm_exceptions import ConvergenceWarning

import heavy_machinery.inferential_multivariate as inf
from types import SimpleNamespace
from heavy_machinery.inferential_multivariate import ModelComparison, ModelValidation
from heavy_machinery.inferential_multivariate import YlivertainenInferenceMultivariate
from library_of_stones.end_schema import ColSpec


def test_safe_z_denominator():
    assert YlivertainenInferenceMultivariate._safe_z_denominator(0.0) == 1.0


def test_build_design_and_prune_by_vif(tiny_df, tiny_schema):
    X, mapping, z_params = inf.YlivertainenInferenceMultivariate._build_design(tiny_df, tiny_schema, ["age", "sex"])
    assert "age" in mapping
    assert not X.empty
    assert "age" in z_params
    assert "mu" in z_params["age"] and "sd" in z_params["age"]

    X, _, _ = inf.YlivertainenInferenceMultivariate._build_design(tiny_df, tiny_schema, ["age"])
    pruned, vif_df = inf.YlivertainenInferenceMultivariate._prune_by_vif(X, threshold=5.0)
    assert list(pruned.columns) == list(X.columns)
    assert "vif" in vif_df.columns
    assert vif_df["vif"].notna().all()

    # VIF must use complete cases when the design matrix has NaN (e.g. an
    # unimputed binary).
    holey = pd.DataFrame({
        "a": [1.0, 2.0, 3.0, np.nan],
        "b": [1.0, 0.0, 1.0, 1.0],
    })
    _, vif_df = inf.YlivertainenInferenceMultivariate._prune_by_vif(holey, threshold=5.0)
    assert vif_df["vif"].notna().all()
    assert (vif_df["vif"] >= 1.0).all()


def test_target_encoding():
    y = pd.Series([True, False, True], dtype="boolean")
    assert inf.YlivertainenInferenceMultivariate._target_is_binary(y, ColSpec("event", "binary"))

    enc, pos = inf.YlivertainenInferenceMultivariate._encode_target(pd.Series([True, False, True]), True)
    assert pos is True
    assert enc.iloc[0] == 1.0

    # With nothing declared, the rarer class becomes the event.
    y = pd.Series(["benign", "benign", "benign", "atypical", "benign"])
    enc, pos = inf.YlivertainenInferenceMultivariate._encode_target(y, None)
    assert pos == "atypical"
    assert enc.tolist() == [0.0, 0.0, 0.0, 1.0, 0.0]


def test_epv_uses_minority_count_when_positive_class_is_majority():
    rng = np.random.default_rng(0)
    n_pos, n_neg = 80, 20
    y = pd.Series([True] * n_pos + [False] * n_neg)
    _, pos = inf.YlivertainenInferenceMultivariate._encode_target(y, None)
    assert pos is True

    df = pd.DataFrame({
        "event": y,
        "age": rng.normal(60.0, 10.0, size=n_pos + n_neg),
    })
    schema = {
        "event": ColSpec("event", "binary"),
        "age": ColSpec("age", "continuous"),
    }
    summary = inf.YlivertainenInferenceMultivariate._summarize_multivariable_cases(
        df, schema, targets=["event"], predictors=["age"],
    )
    assert summary.iloc[0]["n_outcome_events"] == n_neg
    assert summary.iloc[0]["epv"] == round(n_neg / summary.iloc[0]["n_design_columns"], 1)


def _make_imputed(tiny_df, tiny_schema):
    # Artifact tests need an estimable model, not four silently skipped rows.
    rng = np.random.default_rng(42)
    df = pd.concat([tiny_df] * 20, ignore_index=True)
    df["age"] = rng.normal(60, 10, len(df))
    df["sex"] = rng.choice(["M", "F"], len(df))
    df["event"] = rng.random(len(df)) < 0.45
    schema = {k: v for k, v in tiny_schema.items() if k in df.columns}
    return [df], schema


def test_fit_logit_robust_converges_and_retries_a_stalled_newton(tiny_df):
    sub = tiny_df.dropna(subset=["age", "event"])
    Xc = sm.add_constant(sub[["age"]].astype(float), has_constant="add")
    model = inf.YlivertainenInferenceMultivariate._fit_logit_robust(sub["event"].astype(float), Xc)
    assert model is not None
    assert inf.YlivertainenInferenceMultivariate._logit_converged(model)

    y = pd.Series([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
    Xc = sm.add_constant(pd.DataFrame({"x": [10.0, 10.0, 10.0, -10.0, -10.0, -10.0]}))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = inf.YlivertainenInferenceMultivariate._fit_logit_robust(y, Xc)
    assert model is not None
    assert not any(
        issubclass(w.category, ConvergenceWarning) for w in caught
    )


def test_summarize_multivariable_cases(tiny_df, tiny_schema):
    frames, schema = _make_imputed(tiny_df, tiny_schema)
    summary = inf.YlivertainenInferenceMultivariate._summarize_multivariable_cases(
        frames[0], schema, targets=["event"], predictors=["age"],
        positive_class={"event": True},
    )
    assert summary.iloc[0]["n_complete_cases"] == len(frames[0])
    assert summary.iloc[0]["n_outcome_events"] >= 1

    variants = [
        inf.YlivertainenInferenceMultivariate.InferentialModelVariant(
            "lit", "Literature", "", "event", ("age",), experimental=False,
        ),
        inf.YlivertainenInferenceMultivariate.InferentialModelVariant(
            "try_hard_model", "Try hard", "", "event", ("sex",), experimental=True,
        ),
    ]
    summary = inf.YlivertainenInferenceMultivariate._summarize_multivariable_cases(
        frames[0], schema, targets=["event"], variants=variants,
        positive_class={"event": True},
    )
    by_id = dict(zip(summary["model_id"], summary["experimental"]))
    assert by_id["lit"] is False
    assert by_id["try_hard_model"] is True


def test_normalize_inferential_variants():
    vars_ = YlivertainenInferenceMultivariate._normalize_inferential_variants(
        variants=[dict(id="bondo_et_al", title="Bondo et al.", link="https://example.com/bondo",
                       target="high_stage", predictors=["age", "sex"])],
    )
    assert vars_[0].model_id == "bondo_et_al"
    assert vars_[0].title == "Bondo et al."
    assert vars_[0].target == "high_stage"
    assert vars_[0].link == "https://example.com/bondo"


def test_run_inferential_variants_write_one_artifact_set_per_variant(
    tiny_df, tiny_schema, tmp_output,
):
    frames, schema = _make_imputed(tiny_df, tiny_schema)
    tables = tmp_output / "inferential" / "tables"

    # A variant declares its own target, so the other target is not modelled.
    out = YlivertainenInferenceMultivariate._run_inferential(
        frames, schema,
        targets=["event", "grade"],
        variants=[dict(id="sex_only", title="Sex only", target="event", predictors=["sex"])],
        positive_class={"event": True},
        output_root=tmp_output, n_bootstrap=3,
    )
    assert set(out["target"].unique()) == {"event"}
    assert set(pd.read_parquet(tables / "model_checks.parquet")["target"]) == {"event"}

    out = YlivertainenInferenceMultivariate._run_inferential(
        frames, schema,
        targets=["event"],
        variants=[
            dict(id="full", title="Full model", target="event", predictors=["age"]),
            dict(id="sex_only", title="Sex only", target="event", predictors=["sex"]),
        ],
        positive_class={"event": True},
        output_root=tmp_output, n_bootstrap=3,
    )
    assert set(out["model_id"].unique()) == {"full", "sex_only"}
    checks = pd.read_parquet(tables / "model_checks.parquet")
    assert set(checks["model_id"]) == {"full", "sex_only"}


def test_run_inferential(tiny_df, tiny_schema, tmp_output):
    """Writes the check tables and validation details, draws no figures folder,
    and warns (not silently skips) when ``selection_candidates`` is omitted."""
    frames, schema = _make_imputed(tiny_df, tiny_schema)
    with pytest.warns(UserWarning, match="selection_candidates"):
        out = YlivertainenInferenceMultivariate._run_inferential(
            frames, schema,
            targets=["event"], predictors=["age"],
            positive_class={"event": True},
            output_root=tmp_output, n_bootstrap=3,
        )
    assert "target" in out.columns
    checks = pd.read_parquet(tmp_output / "inferential" / "tables" / "model_checks.parquet")
    assert "epv" in checks.columns
    assert (tmp_output / "inferential" / "tables" / "validation_by_model.json").exists()
    assert not (tmp_output / "inferential" / "figures").exists()


# ---------------------------------------------------------------------------
# Forest plot
# ---------------------------------------------------------------------------

def _pooled(**overrides) -> pd.DataFrame:
    base = pd.DataFrame([
        {"predictor_col": "sign_j", "or": 2.31,
         "or_ci_lo": 1.38, "or_ci_hi": 3.89, "z_sd": np.nan},
        {"predictor_col": "density", "or": 0.61,
         "or_ci_lo": 0.46, "or_ci_hi": 0.82, "z_sd": 0.17},
        {"predictor_col": "sign_e", "or": 1.05,
         "or_ci_lo": 0.60, "or_ci_hi": 1.84, "z_sd": np.nan},
    ])
    for key, val in overrides.items():
        base[key] = val
    return base


def test_predictor_label_names_the_sd_for_an_original_scale_measurement():
    row = _pooled().iloc[1].copy()          # density, z_sd = 0.17
    row["contrast"] = "per 1 SD, original scale"
    assert inf.YlivertainenInferenceMultivariate._predictor_label(row).endswith("(per SD = 0.17)")


def test_predictor_label_gives_the_log_step_not_an_sd_on_the_log_scale():
    row = _pooled().iloc[1].copy()
    row["contrast"], row["z_sd"], row["z_step"] = "log scale, per doubling", 1.16, 2.0
    assert inf.YlivertainenInferenceMultivariate._predictor_label(row).endswith("(log scale, per doubling)")


def test_model_table_shows_a_log_row_per_step():
    """Stored per SD of the log scale; shown per doubling: OR ** (ln 2 / SD)."""
    rows = _pooled().iloc[[1]].copy()
    rows["z_log"], rows["z_sd"], rows["z_step"] = True, 0.5, 2.0
    shown = inf.YlivertainenInferenceMultivariate._per_step(rows)
    k = np.log(2) / 0.5
    assert shown[["or", "or_ci_lo", "or_ci_hi"]].iloc[0].tolist() == pytest.approx(
        (rows[["or", "or_ci_lo", "or_ci_hi"]].iloc[0] ** k).tolist())


def test_predictor_label_shows_a_binary_contrast_and_nothing_without_one():
    row = _pooled().iloc[0].copy()
    row["contrast"] = "True vs False"
    assert inf.YlivertainenInferenceMultivariate._predictor_label(row).endswith("(True vs False)")
    row["contrast"], row["z_sd"] = "", 0.17
    assert "(" not in inf.YlivertainenInferenceMultivariate._predictor_label(row)


def test_insufficient_rows_do_not_produce_pooled_coefficients(tiny_df, tiny_schema):
    with pytest.raises(ValueError, match="imputation 1.*too few complete rows"):
        YlivertainenInferenceMultivariate._fit_multivariable_logistic([tiny_df], tiny_schema, "event", ["age"], positive_class=True)


def test_run_inferential_requires_the_mice_frames(tiny_schema, tmp_output):
    with pytest.raises(ValueError, match=r"mice\.load\(\)"):
        YlivertainenInferenceMultivariate._run_inferential(
            None, tiny_schema, targets=["event"], output_root=tmp_output, n_bootstrap=1000)


def test_model_and_selection_settings_live_in_one_place():
    """The model VIF limit, selection k and rho limit are constants, never repeated literals."""
    import ast
    from pathlib import Path
    tree = ast.parse(Path(inf.__file__).read_text())
    names = {"vif_threshold", "threshold", "k", "k_top", "rho_max"}
    literals = []
    for node in ast.walk(tree):
        if isinstance(node, ast.keyword) and node.arg in names and isinstance(node.value, ast.Constant):
            literals.append((node.arg, node.value.value, node.value.lineno))
        if isinstance(node, (ast.FunctionDef,)):
            args = node.args.args + node.args.kwonlyargs
            defaults = [None] * (len(node.args.args) - len(node.args.defaults)) + node.args.defaults + node.args.kw_defaults
            for arg, default in zip(args, defaults):
                if arg.arg in names and isinstance(default, ast.Constant) and default.value is not None:
                    literals.append((arg.arg, default.value, default.lineno))
    assert not literals, literals
    assert inf.YlivertainenInferenceMultivariate.MODEL_VIF_MAX == 5.0
    assert (inf.VariableSelection.SELECTION_K, inf.VariableSelection.SELECTION_RHO_MAX) == (6, 0.8)


def test_each_model_is_validated_once_per_run(tiny_df, tiny_schema, tmp_output, monkeypatch):
    from collections import Counter
    frames, schema = _make_imputed(tiny_df, tiny_schema)
    calls = Counter()
    real = inf.ModelValidation.validate_imputed_frames

    def count(prepared, target, design_cols, **kwargs):
        calls[(tuple(design_cols), kwargs.get("selection_k"), kwargs.get("calibration", True))] += 1
        return real(prepared, target, design_cols, **kwargs)

    monkeypatch.setattr(inf.ModelValidation, "validate_imputed_frames", count)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        YlivertainenInferenceMultivariate._run_inferential(
            frames, schema, targets=["event"],
            variants=[dict(id="pair", target="event", predictors=["age", "sex"])],
            positive_class={"event": True}, output_root=tmp_output, n_bootstrap=3,
            selection_candidates=["age", "sex"])
    assert calls and max(calls.values()) == 1, calls


def test_a_predictor_of_a_non_model_kind_is_an_error():
    frame = pd.DataFrame({"note": ["a", "b"], "x": [1.0, 2.0]})
    schema = {"note": ColSpec("note", "text"), "x": ColSpec("x", "continuous")}
    with pytest.raises(ValueError, match="note.*text"):
        YlivertainenInferenceMultivariate._build_design(frame, schema, ["x", "note"])


def test_vif_pruning_warns_when_it_drops_a_declared_predictor(tmp_output):
    rng = np.random.default_rng(4)
    n = 120
    a = rng.normal(size=n)
    frame = pd.DataFrame({"event": rng.integers(0, 2, n).astype(bool), "a": a,
                          "a_twin": a + rng.normal(scale=.01, size=n), "b": rng.normal(size=n)})
    schema = {"event": ColSpec("event", "binary"), **{c: ColSpec(c, "continuous") for c in ("a", "a_twin", "b")}}
    with pytest.warns(UserWarning, match=r"twins.*VIF.*a_twin|twins.*VIF.*\ba\b"):
        YlivertainenInferenceMultivariate._run_inferential(
            [frame], schema, targets=["event"],
            variants=[dict(id="twins", target="event", predictors=["a", "a_twin", "b"])],
            output_root=tmp_output, n_bootstrap=3)


def test_failure_schematic_without_results_says_load_first():
    with pytest.raises(ValueError, match="load"):
        YlivertainenInferenceMultivariate([], {}, target='high_stage', resamples=1000).validation_failure_schematic


def test_fingerprint_covers_model_ids_and_saved_columns(monkeypatch):
    engine = YlivertainenInferenceMultivariate([pd.DataFrame({"x": [1.0]})], {}, target='high_stage', resamples=1000)
    assert "_slug_model_id" in YlivertainenInferenceMultivariate._FINGERPRINTED
    before = engine._cache_components()
    monkeypatch.setattr(inf, "_INFERENTIAL_COLS", [*inf._INFERENTIAL_COLS, "extra"])
    assert engine._cache_components() != before


@pytest.mark.parametrize("name", ["_DrawWork", "_NestedWork", "_run_chunk"])
def test_fingerprint_covers_the_bootstrap_draw_code(monkeypatch, name):
    """They compute every optimism draw, so an edit to them must make load() refuse old results."""
    import ast
    engine = YlivertainenInferenceMultivariate([pd.DataFrame({"x": [1.0]})], {}, target='high_stage', resamples=1000)
    before = engine._cache_components()
    real_dump = ast.dump
    monkeypatch.setattr(ast, "dump", lambda node, **k: real_dump(node, **k) + (
        "edited" if getattr(node, "name", "") == name else ""))
    assert engine._cache_components() != before


def test_fingerprint_covers_the_model_vif_limit(monkeypatch):
    engine = YlivertainenInferenceMultivariate([pd.DataFrame({"x": [1.0]})], {}, target='high_stage', resamples=1000)
    before = engine._cache_components()
    monkeypatch.setattr(YlivertainenInferenceMultivariate, "MODEL_VIF_MAX", 10.0)
    assert engine._cache_components() != before


def test_a_run_writes_no_csv_and_saves_the_check_tables(tiny_df, tiny_schema, tmp_output):
    frames, schema = _make_imputed(tiny_df, tiny_schema)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = YlivertainenInferenceMultivariate._run_inferential(
            frames, schema, targets=["event"],
            variants=[dict(id="pair", target="event", predictors=["age", "sex"])],
            positive_class={"event": True}, output_root=tmp_output, n_bootstrap=3,
            selection_candidates=["age", "sex"])
    assert not list(tmp_output.rglob("*.csv"))
    tables = tmp_output / "inferential" / "tables"
    checks = pd.read_parquet(tables / "model_checks.parquet")
    assert {"model_id", "n", "events", "predictors", "epv", "max_vif", "max_vif_predictor"} <= set(checks)
    assert {"variable", "kept", "resample_selection_count"} <= set(pd.read_parquet(tables / "selection.parquet"))
    assert {"predictor", "auc_corrected"} <= set(pd.read_parquet(tables / "single_predictors.parquet"))
    vs = pd.read_parquet(tables / "model_vs_singles.parquet")
    assert {"model_id", "single", "delta_auc_corrected", "delta_ci_lo", "delta_ci_hi",
            "delta_ci_lo_corrected", "delta_ci_hi_corrected", "d2_p"} <= set(vs)
    shift = vs["delta_auc_corrected"] - vs["delta_auc_apparent"]
    assert np.allclose(vs["delta_ci_lo_corrected"], vs["delta_ci_lo"] + shift)
    assert set(vs["single"]) == {"age", "sex"}
    assert "vif" in out.columns and out["vif"].notna().all()


def test_selection_display_is_one_readable_row_per_candidate_sorted_by_how_often_picked():
    engine = YlivertainenInferenceMultivariate([pd.DataFrame({"x": [1.0]})], {}, target='high_stage', resamples=1000)
    engine._tables["selection"] = pd.DataFrame({
        "variable": ["diameter_cm", "density", "lesion_volume", "male"],
        "auc_mean": [0.68, 0.39, 0.67, 0.59], "auc_min": [0.68, 0.36, 0.66, 0.59], "auc_max": [0.68, 0.41, 0.68, 0.59],
        "discrimination_mean": [0.6767, 0.6147, 0.6706, 0.5853], "discrimination_min": [0.68, 0.59, 0.66, 0.59],
        "discrimination_max": [0.68, 0.64, 0.68, 0.59],
        "kept": [True, True, False, False], "rank": [1, 3, 2, 4],
        "exclusion_reason": ["", "", "skipped: ρ >0.8 with diameter_cm", "not reached (2 picked)"],
        "imputations": [20] * 4,
        "resample_selection_count": [661, 755, 335, 386], "resample_selection_total": [1000] * 4})
    shown = engine.selection
    assert list(shown.columns) == ["Predictor", "Picked in resamples", "In final model",
                                   "Single-predictor AUC", "Why left out"]
    assert list(shown["Predictor"]) == ["Density", "Max diameter (cm)", "Male", "Lesion volume (cm³)"]
    assert list(shown["Picked in resamples"]) == ["755/1000 (76%)", "661/1000 (66%)", "386/1000 (39%)", "335/1000 (34%)"]
    assert list(shown["In final model"]) == ["✅", "✅", "—", "—"]
    assert list(shown["Single-predictor AUC"]) == ["0.61", "0.68", "0.59", "0.67"]
    assert shown.iloc[3]["Why left out"] == "Skipped: ρ > 0.8 with max diameter (cm)"
    assert shown.iloc[2]["Why left out"] == "Not reached (2 picked)"


def _engine_with_vs_tables():
    engine = YlivertainenInferenceMultivariate([pd.DataFrame({"x": [1.0]})], {}, target='high_stage', resamples=1000)
    engine._tables["model_checks"] = pd.DataFrame({"model_id": ["pair", "solo"], "predictors": [2, 1]})
    engine._tables["model_vs_singles"] = pd.DataFrame({
        "model_id": ["pair", "pair", "other"], "single": ["age", "sex", "age"],
        "auc_model_corrected": [0.7123, 0.7123, 0.8], "auc_single_corrected": [0.6512, 0.58, 0.6],
        "delta_auc_corrected": [0.0611, 0.1323, 0.2], "delta_ci_lo_corrected": [0.012, 0.05, 0.1],
        "delta_ci_hi_corrected": [0.1101, 0.2, 0.3], "d2_p": [0.0312, 0.0004, 0.5],
        "d2_p_holm": [0.0312, 0.0008, 0.5]})
    return engine


def test_model_vs_singles_shows_only_that_models_predictors():
    shown = _engine_with_vs_tables().model_vs_singles("pair")
    assert list(shown.columns) == ["single", "auc_model_corrected", "auc_single_corrected",
                                   "delta_auc_corrected", "d2_p", "d2_p_holm"]
    assert list(shown["single"]) == ["age", "sex"]
    assert shown.iloc[0]["delta_auc_corrected"] == "0.06 (0.01–0.11)"
    assert shown.iloc[0]["auc_model_corrected"] == "0.71"
    assert shown.iloc[1]["d2_p"] == "< 0.001"
    assert shown.iloc[1]["d2_p_holm"] == "< 0.001" and shown.iloc[0]["d2_p_holm"] == "0.03"


def test_model_vs_singles_says_a_one_predictor_model_has_nothing_to_compare():
    assert _engine_with_vs_tables().model_vs_singles("solo") == "solo has one predictor, nothing to compare."


def test_model_vs_singles_refuses_an_unknown_model():
    with pytest.raises(ValueError, match="nope.*pair"):
        _engine_with_vs_tables().model_vs_singles("nope")


def test_single_predictors_display_is_sorted_by_corrected_auc():
    engine = YlivertainenInferenceMultivariate([pd.DataFrame({"x": [1.0]})], {}, target='high_stage', resamples=1000)
    engine._tables["single_predictors"] = pd.DataFrame({
        "predictor": ["age", "density", "size"], "n": [10, 10, 10], "events": [4, 4, 4],
        "auc_apparent": [0.6, 0.66, 0.7], "auc_corrected": [0.58, 0.64, 0.61]})
    assert list(engine.single_predictors["predictor"]) == ["density", "size", "age"]


def test_model_table_shows_the_or_with_its_ci_in_one_column():
    engine = YlivertainenInferenceMultivariate([pd.DataFrame({"x": [1.0]})], {}, target='high_stage', resamples=1000)
    engine.results = pd.DataFrame({
        "target": ["high_stage"] * 2, "model_id": ["one", "one"], "predictor_col": ["a", "b"],
        "or": [2.6, 1.33], "or_ci_lo": [1.38, 0.96], "or_ci_hi": [4.92, 1.84], "p": [0.003, 0.09]})
    table = engine.model_table("one", target="high_stage")
    assert list(table.columns) == ["target", "model_id", "predictor_col", "or (95% CI)", "p"]
    assert list(table["or (95% CI)"]) == ["2.60 (1.38–4.92)", "1.33 (0.96–1.84)"]


def test_model_vs_singles_is_sorted_by_the_single_predictors_auc():
    engine = _engine_with_vs_tables()
    vs = engine._tables["model_vs_singles"]
    engine._tables["model_vs_singles"] = pd.concat([vs, vs.iloc[[0]].assign(single="size", auc_single_corrected=0.69)])
    assert list(engine.model_vs_singles("pair")["single"]) == ["size", "age", "sex"]


def test_per_sd_scale_is_one_ruler_from_the_measured_values():
    """Every imputation is standardised with the measured (unimputed) mean and SD, so each pooled
    coefficient is per the same SD in all datasets."""
    rng = np.random.default_rng(3)
    n = 300
    measured = pd.DataFrame({"age": rng.normal(60, 10, n), "event": rng.random(n) < 0.4})
    measured.loc[:59, "age"] = np.nan
    frames = []
    for shift in (0.0, 15.0, 30.0):
        frame = measured.copy()
        frame.loc[:59, "age"] = rng.normal(60 + shift, 10, 60)
        frames.append(frame)
    schema = {"age": ColSpec("age", "continuous"), "event": ColSpec("event", "binary")}
    pooled, _ = inf.YlivertainenInferenceMultivariate._fit_multivariable_logistic(
        frames, schema, "event", ["age"], positive_class=True, measured=measured)
    observed = measured["age"].dropna()
    assert pooled.loc[0, "z_mu"] == pytest.approx(observed.mean(), rel=1e-12)
    assert pooled.loc[0, "z_sd"] == pytest.approx(observed.std(ddof=inf.ModelScale.SD_DDOF), rel=1e-12)
    # Without the measured values each dataset used its own SD, and the average differs.
    old, _ = inf.YlivertainenInferenceMultivariate._fit_multivariable_logistic(
        frames, schema, "event", ["age"], positive_class=True)
    assert old.loc[0, "z_mu"] != pytest.approx(pooled.loc[0, "z_mu"], rel=1e-3)


def test_inference_keeps_the_measured_values_from_cleaning():
    from types import SimpleNamespace
    measured = pd.DataFrame({"age": [1.0, np.nan]})
    cleaning = SimpleNamespace(schema_derived={"age": ColSpec("age", "continuous")}, df_postderivation=measured)
    assert YlivertainenInferenceMultivariate([measured], cleaning, target='high_stage', resamples=1000).measured is measured


def test_fingerprint_covers_the_measured_values():
    from types import SimpleNamespace
    measured = pd.DataFrame({"age": [1.0, np.nan]})
    cleaning = SimpleNamespace(schema_derived={"age": ColSpec("age", "continuous")}, df_postderivation=measured)
    engine = YlivertainenInferenceMultivariate([measured.fillna(2.0)], cleaning, target='high_stage', resamples=1000)
    before = engine._cache_components()["measured"]
    measured.loc[0, "age"] = 5.0
    assert engine._cache_components()["measured"] != before


# ---------------------------------------------------------------------------
# Pooling guards and settings reaching validation / comparison
# ---------------------------------------------------------------------------

def _correlated_frames():
    rng=np.random.default_rng(43)
    x=rng.normal(size=100); z=.6*x+rng.normal(size=100)
    y=rng.binomial(1, 1/(1+np.exp(-(.3+.5*x+.2*z)))).astype(bool)
    frame=pd.DataFrame(dict(event=y,x=x,z=z))
    schema={c:ColSpec(c,'binary' if c=='event' else 'continuous') for c in frame}
    return [frame,frame.copy()],schema


def test_unusable_imputation_cannot_be_silently_pooled(monkeypatch):
    frames,schema=_correlated_frames();real=inf.YlivertainenInferenceMultivariate._fit_logit_robust;calls=[]
    def fit(y,X,estimator="ml"):
        calls.append(1)
        return real(y,X,estimator) if len(calls)==1 else None
    monkeypatch.setattr(inf.YlivertainenInferenceMultivariate, '_fit_logit_robust', staticmethod(fit))
    with pytest.raises(ValueError,match='imputation 2'):
        inf.YlivertainenInferenceMultivariate._fit_multivariable_logistic(frames,schema,'event',['x'])


def test_no_silent_penalized_fallback(monkeypatch):
    frames,_=_correlated_frames(); penalized=[]
    class Fake:
        def __init__(self,*a,**k): pass
        def fit(self,**k): raise np.linalg.LinAlgError('singular')
        def fit_regularized(self,**k):
            penalized.append(True)
            return SimpleNamespace(params=np.array([1.,2.]))
    monkeypatch.setattr(inf.sm,'Logit',Fake)
    assert inf.YlivertainenInferenceMultivariate._fit_logit_robust(frames[0].event,frames[0][['x']]) is None
    assert not penalized


def test_outcome_coding_reaches_validation_and_comparisons(tmp_path,monkeypatch):
    frames,schema=_correlated_frames();seen=[]
    def artifacts(*a,**kw):
        seen.append(a[0][0].event.to_numpy())
        return {}
    def comparisons(frame,*a,**kw):
        seen.append(frame.event.to_numpy())
        return {'validation':{}}
    monkeypatch.setattr(ModelValidation,'validate_model_variants',artifacts)
    monkeypatch.setattr(ModelComparison,'run_comparison_stage',comparisons)
    inf.YlivertainenInferenceMultivariate._run_inferential(frames,schema,targets=['event'],variants=[dict(id='one',target='event',predictors=['x'])],
        positive_class={'event':False},selection_candidates=['x'],output_root=tmp_path,n_bootstrap=2)
    assert len(seen)==2
    for y in seen:np.testing.assert_array_equal(y,~frames[0].event.to_numpy())


def test_vif_setting_reaches_comparison_from_inference(tmp_path,monkeypatch):
    frames,schema=_correlated_frames();seen=[]
    monkeypatch.setattr(ModelValidation,'validate_model_variants',lambda *a,**kw:{})
    monkeypatch.setattr(ModelComparison,'run_comparison_stage',lambda *a,**kw:seen.append(kw.get('vif_threshold')) or {'validation':{}})
    inf.YlivertainenInferenceMultivariate._run_inferential(frames,schema,targets=['event'],variants=[dict(id='one',target='event',predictors=['x'])],
        selection_candidates=['x'],vif_threshold=12.,output_root=tmp_path,n_bootstrap=2)
    assert seen==[12.]


def test_comparison_uses_requested_vif_in_every_design(tmp_path,monkeypatch):
    frames,schema=_correlated_frames(); real=ModelValidation.build_complete_case_frame;seen=[]
    def design(*args,**kw):
        seen.append(kw.get('vif_threshold',5.))
        return real(*args,**kw)
    monkeypatch.setattr(ModelValidation,'build_complete_case_frame',design)
    ModelComparison.run_comparison_stage(frames[0],schema,[dict(model_id='two',predictors=['x','z'])], 'event',tmp_path,
        frames=frames,n_bootstrap=3,candidates=['x','z'],vif_threshold=12.)
    assert seen and all(v==12. for v in seen)


def test_a_wrongly_shaped_model_names_only_the_shapes_that_work():
    """The message must not suggest a tuple form that the code then rejects too."""
    normalize = YlivertainenInferenceMultivariate._normalize_inferential_variants
    with pytest.raises(ValueError) as error:
        normalize(variants=[("m1", "title", ["age"])])
    message = str(error.value)
    assert "(id" not in message and "legacy" not in message
    assert 'dict with "id" and "predictors"' in message
    assert normalize(variants=[{"id": "m1", "predictors": ["age"]}])[0].predictors == ("age",)
