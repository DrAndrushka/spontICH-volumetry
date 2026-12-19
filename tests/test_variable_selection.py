"""Tests for VariableSelection — AUC ranking and the two guards."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from heavy_machinery.inferential_multivariate import DeLong, VariableSelection


def select(df, y, candidates, **kwargs):
    """One completed dataset through the shared (multiple-imputation) selection."""
    return VariableSelection.select_variables_imputed([df], y, candidates, **kwargs)


def ranking(df, y, candidates):
    """Candidates by discrimination, best first (the order selection walks)."""
    scored = {c: VariableSelection.discrimination(DeLong.roc_auc(y, df[c].to_numpy(float))) for c in candidates}
    return sorted(scored, key=scored.get, reverse=True)


@pytest.fixture
def toy():
    rng = np.random.RandomState(7)
    n = 300
    y = rng.binomial(1, 0.4, n)
    size = y * 1.2 + rng.normal(size=n)
    return pd.DataFrame({
        "size": size,
        "size_copy": size + rng.normal(scale=0.05, size=n),   # rho ~ 0.99
        "size_ge0": (size >= 0).astype(float),                 # cut-point child
        "halo": y * 0.6 + rng.normal(size=n),
        "protective": -(y * 0.9) + rng.normal(size=n),
        "noise": rng.normal(size=n),
    }), y


def test_discrimination_flips_a_protective_auc():
    assert VariableSelection.discrimination(0.37) == pytest.approx(0.63)
    assert VariableSelection.discrimination(0.68) == pytest.approx(0.68)


def test_protective_variable_is_ranked_on_discrimination_not_raw_auc(toy):
    df, y = toy
    picked, audit = select(df, y, ["protective", "noise"], k=1, rho_max=0.8)
    assert picked == ["protective"]
    row = next(r for r in audit if r["variable"] == "protective")
    assert row["auc"] < 0.5          # raw AUC really is below 0.5


def test_collinear_candidate_is_dropped_and_the_next_one_taken(toy):
    df, y = toy
    picked, audit = select(
        df, y, ["size", "size_copy", "halo", "noise"], k=2, rho_max=0.8)
    assert picked == ["size", "halo"]
    dropped = {r["variable"]: r["reason"] for r in audit if not r["kept"]}
    assert "size_copy" in dropped
    # Ranking comes first, so an exact duplicate meets the ρ guard against its
    # already-picked twin before any VIF check.
    assert "rho" in dropped["size_copy"]


def test_audit_records_every_candidate_considered(toy):
    df, y = toy
    picked, audit = select(df, y, list(df.columns), k=2, rho_max=0.8)
    assert len(picked) == 2
    assert {r["variable"] for r in audit} <= set(df.columns)
    # Every row carries the common fields; a row dropped by the VIF prune also
    # carries the VIF that dropped it.
    common = {"variable", "auc", "discrimination", "kept", "reason", "imputations"}
    assert all(common <= set(r) for r in audit)
    assert all(set(r) <= common | {"vif"} for r in audit)
    # A candidate ranked below the k-th pick is never reached by the walk, and
    # "not reached" must mean "not audited" — otherwise the audit trail claims
    # to have considered variables it never actually looked at.
    rank_order = ranking(df, y, list(df.columns))
    audited = {r["variable"] for r in audit}
    last_reached = max(rank_order.index(v) for v in audited)
    never_reached = rank_order[last_reached + 1:]
    assert never_reached, "toy fixture must leave something unreached for this to mean anything"
    assert audited.isdisjoint(never_reached)


def test_categorical_candidate_is_skipped_and_recorded_as_not_usable(toy):
    df, y = toy
    df = df.assign(location=(["central", "convexity", "parasagittal"] * 100))
    picked, audit = select(
        df, y, ["size", "location", "noise"], k=2, rho_max=0.8)
    assert "location" not in picked
    row = next(r for r in audit if r["variable"] == "location")
    assert row["kept"] is False
    assert "not usable" in row["reason"]
    assert np.isnan(row["auc"])
    assert np.isnan(row["discrimination"])


def test_absent_and_constant_candidates_are_recorded_and_not_picked(toy):
    df, y = toy
    df = df.assign(constant_col=1.0)
    picked, audit = select(
        df, y, ["size", "halo", "missing_column", "constant_col"],
        k=2, rho_max=0.8)
    assert picked == ["size", "halo"]
    unusable = {r["variable"]: r for r in audit if r["variable"] in ("missing_column", "constant_col")}
    assert all(not r["kept"] and "not usable" in r["reason"] for r in unusable.values())


def test_selection_gives_the_same_auc_whether_a_log_scaled_column_is_raw_or_already_model_scaled():
    """The regression test for Finding 4. Selection (and therefore
    the collinearity guard, which reads from the same ``_column_vector``)
    must agree on a log-scaled column's AUC whether it is handed the raw
    measurement or that same measurement already log1p'd-and-z-scored, the
    way a modelling-phase design matrix carries it — because AUC and Spearman
    rho are both rank-based and log1p is a strictly monotone transform, so it
    can never change either. That invariant is exactly what broke when
    ``_column_vector`` re-applied log1p (via ``clip(x, 0, None)``) to input
    that was already on the model scale.
    """
    rng = np.random.RandomState(11)
    n = 250
    y = rng.binomial(1, 0.4, n)
    # A real lesion_volume is strictly positive, as scales.to_model_scale requires.
    raw = y * 3.0 + rng.normal(scale=2.0, size=n) + 10.0
    assert (raw > -1.0).all()

    noise = rng.normal(size=n)
    df_raw = pd.DataFrame({"lesion_volume": raw, "noise": noise})

    log_scaled = np.log1p(raw)
    z = (log_scaled - log_scaled.mean()) / log_scaled.std(ddof=1)
    df_model_scale = pd.DataFrame({"lesion_volume": z, "noise": noise})

    def auc(frame):
        _, audit = select(frame, y, ["lesion_volume", "noise"], k=1, rho_max=0.8)
        return next(r["auc"] for r in audit if r["variable"] == "lesion_volume")
    auc_raw, auc_model_scale = auc(df_raw), auc(df_model_scale)
    assert auc_raw == pytest.approx(auc_model_scale)
    # Sanity: a real, non-degenerate signal either way, not a coincidental tie.
    assert 0.5 < auc_raw < 1.0


def _reasons_cohort():
    """a: strong; a2: near-copy of a (VIF); b: ρ ≈ 0.85 with a, VIF < 5; c, d: weaker; e: constant."""
    rng = np.random.RandomState(5)
    n = 400
    a = rng.normal(size=n)
    y = (a + rng.normal(size=n) > 0).astype(int)
    frame = pd.DataFrame({
        "a": a, "a2": a + 0.05 * rng.normal(size=n), "b": a + 0.6 * rng.normal(size=n),
        "c": y * 0.5 + rng.normal(size=n), "d": y * 0.25 + rng.normal(size=n), "e": np.ones(n)})
    return [frame, frame.copy()], y


def test_selection_reasons_say_what_the_walk_did():
    """A reached candidate names the check that stopped it; one past the k-th pick says it was not reached."""
    frames, y = _reasons_cohort()
    candidates = ["a", "a2", "b", "c", "d", "e"]
    picked, audit = VariableSelection.select_variables_imputed(frames, y, candidates, k=2)
    reasons = VariableSelection.selection_reasons(frames, y, candidates, picked, k=2).set_index("variable")
    assert set(reasons.index) == set(candidates)
    strong = picked[0]
    dropped = ({"a", "a2"} - {strong}).pop()
    assert picked == [strong, "c"]
    assert reasons.loc[strong, "exclusion_reason"] == ""
    assert reasons.loc["c", "exclusion_reason"] == ""
    assert reasons.loc[dropped, "exclusion_reason"] == f"skipped: ρ >0.8 with {strong}"
    assert reasons.loc["b", "exclusion_reason"] == f"skipped: ρ >0.8 with {strong}"
    assert reasons.loc["d", "exclusion_reason"] == "not reached (2 picked)"
    assert reasons.loc["e", "exclusion_reason"] == "not usable in every imputation"
    assert reasons.loc[dropped, "rank"] == 2 and reasons.loc["b", "rank"] == 3
    assert pd.isna(reasons.loc["e", "rank"])


def test_a_candidate_not_reached_still_names_its_rho_clash():
    frames, y = _reasons_cohort()
    candidates = ["a", "a2", "b", "c", "d"]
    picked, _ = VariableSelection.select_variables_imputed(frames, y, candidates, k=1)
    reasons = VariableSelection.selection_reasons(frames, y, candidates, picked, k=1).set_index("variable")
    strong = picked[0]
    assert reasons.loc["b", "exclusion_reason"] == f"not reached (1 picked); also ρ >0.8 with {strong}"
    assert reasons.loc["d", "exclusion_reason"] == "not reached (1 picked)"


def test_a_vif_skip_is_named_when_no_pair_is_above_rho():
    """s = a + b: each pair ρ ≈ 0.7, but a, b and s together are collinear."""
    rng = np.random.RandomState(8)
    n = 400
    a, b = rng.normal(size=n), rng.normal(size=n)
    y = (a + b + rng.normal(size=n) > 0).astype(int)
    frame = pd.DataFrame({"s": a + b + 0.05 * rng.normal(size=n), "a": a, "b": b})
    picked, _ = VariableSelection.select_variables_imputed([frame], y, ["s", "a", "b"], k=3)
    reasons = VariableSelection.selection_reasons([frame], y, ["s", "a", "b"], picked, k=3).set_index("variable")
    skipped = ({"s", "a", "b"} - set(picked)).pop()
    assert len(picked) == 2
    assert reasons.loc[skipped, "exclusion_reason"] == "skipped: VIF >5"


def test_selection_reasons_rank_matches_the_selection_walk():
    frames, y = _reasons_cohort()
    candidates = ["a", "a2", "b", "c", "d", "e"]
    picked, audit = VariableSelection.select_variables_imputed(frames, y, candidates, k=4)
    walked = [row["variable"] for row in audit if "auc" in row and not pd.isna(row["auc"])]
    reasons = VariableSelection.selection_reasons(frames, y, candidates, picked, k=4)
    ranked = reasons.dropna(subset=["rank"]).sort_values("rank")["variable"].tolist()
    assert ranked[:len(walked)] == walked


# ---- H: rank first, then guard against the picked set ---------------------------

def _twins_cohort():
    """a and z_twin measure the same thing (r ≈ 0.93, VIF > 5); z_twin is the less noisy, stronger one."""
    rng = np.random.RandomState(21)
    n = 400
    u = rng.normal(size=n)
    y = (u + 0.8 * rng.normal(size=n) > 0).astype(int)
    frame = pd.DataFrame({"a": u + 0.3 * rng.normal(size=n), "z_twin": u + 0.1 * rng.normal(size=n),
                          "c": y * 0.4 + rng.normal(size=n)})
    return [frame, frame.copy()], y


def test_rank_first_keeps_the_stronger_twin():
    frames, y = _twins_cohort()
    auc = {c: VariableSelection.discrimination(DeLong.roc_auc(y, frames[0][c].to_numpy(float))) for c in ("a", "z_twin")}
    assert auc["z_twin"] > auc["a"]
    picked, _ = VariableSelection.select_variables_imputed(frames, y, ["a", "z_twin", "c"], k=2)
    assert picked == ["z_twin", "c"]
    # Alone together the twins tie on VIF; the stronger one must still win.
    top1, audit = VariableSelection.select_variables_imputed(frames, y, ["z_twin", "a"], k=1)
    assert top1 == ["z_twin"]


def test_a_three_way_overlap_no_pair_shows_is_caught_by_vif():
    """c = a + b: c's ρ with a or b alone is about 0.7 (passes), but a, b and c together are collinear."""
    rng = np.random.RandomState(4)
    n = 500
    a, b = rng.normal(size=n), rng.normal(size=n)
    y = (a + b + 0.7 * rng.normal(size=n) > 0).astype(int)
    frame = pd.DataFrame({"a": a, "b": b, "c": a + b + 0.1 * rng.normal(size=n),
                          "d": y * 0.3 + rng.normal(size=n)})
    picked, audit = VariableSelection.select_variables_imputed([frame], y, ["a", "b", "c", "d"], k=3)
    assert picked[0] == "c"
    assert len(picked) == 3 and "d" in picked
    rejected = [row for row in audit if row["variable"] in {"a", "b"} and not row["kept"]]
    assert len(rejected) == 1 and "VIF" in rejected[0]["reason"]


def test_exact_collinearity_gives_an_infinite_vif():
    """statsmodels 0.15 clips R² below 1, so a column that is the sum of two others came back as ~1e15."""
    rng = np.random.default_rng(1)
    a, b = rng.normal(size=40), rng.normal(size=40)
    vifs = VariableSelection._vif_batch(np.column_stack([a, b, a + b]), limit=5)
    assert np.isinf(vifs).all(), vifs
