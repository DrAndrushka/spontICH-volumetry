"""Compare a run's saved results with the previous run: every number that moved, old → new."""
import json

import pandas as pd

from heavy_machinery.compare_runs import compare


def _results(folder, auc=0.71, odds=1.42):
    (folder / "tables").mkdir(parents=True)
    pd.DataFrame({"model_id": ["m1", "m1"], "predictor_col": ["density", "age"], "or": [odds, 1.01]}).to_parquet(
        folder / "results.parquet")
    (folder / "tables" / "validation_by_model.json").write_text(json.dumps(
        {"high_stage/m1": {"metrics": [{"metric": "auc", "corrected": auc}], "n": 310}}))
    return folder


def test_unchanged_results_say_so(tmp_path):
    assert compare(_results(tmp_path / "old"), _results(tmp_path / "new")) == []


def test_each_moved_number_is_listed_with_old_and_new(tmp_path):
    moved = compare(_results(tmp_path / "old"), _results(tmp_path / "new", auc=0.69, odds=1.40))
    assert len(moved) == 2
    assert any("m1 · density" in line and "or" in line and "1.42 → 1.4" in line for line in moved)
    assert any("metrics.auc.corrected" in line and "0.71 → 0.69" in line for line in moved)


def test_a_missing_result_file_is_reported(tmp_path):
    old, new = _results(tmp_path / "old"), _results(tmp_path / "new")
    (new / "results.parquet").unlink()
    assert any("results.parquet" in line and "missing" in line for line in compare(old, new))
