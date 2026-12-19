"""The machinery reads and writes inside the active study's folder, never the repo root."""
import importlib
import importlib.util
from pathlib import Path

import heavy_machinery


def test_study_root_is_the_folder_holding_the_active_library_of_stones():
    stones = Path(importlib.util.find_spec("library_of_stones").origin).parent
    assert heavy_machinery.STUDY_ROOT == stones.parent
    assert heavy_machinery.STUDY_ROOT != heavy_machinery.REPO_ROOT


def test_outputs_default_to_the_study_folder(monkeypatch):
    monkeypatch.delenv("YLIVERTAINEN_OUTPUT_ROOT", raising=False)
    try:
        module = importlib.reload(heavy_machinery)
        assert module.OUTPUT_ROOT == module.STUDY_ROOT / "OUTPUT_THAT_WORKS"
    finally:
        monkeypatch.undo()
        importlib.reload(heavy_machinery)
