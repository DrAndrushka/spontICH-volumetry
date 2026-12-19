"""Paths come from the active study, not from the folder Python was started in."""
import inspect
import os
import subprocess
import sys

from heavy_machinery import STUDY_ROOT


def _run(cwd):
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    return subprocess.run([sys.executable, "-c", "import heavy_machinery, library_of_stones.models"],
                          cwd=cwd, env=env, capture_output=True, text=True)


def test_package_imports_from_a_study_folder():
    """Installed once (`uv sync`), the machinery imports from any study folder; that study is the active one."""
    out = _run(STUDY_ROOT)
    assert out.returncode == 0, out.stderr


def test_outside_a_study_it_says_so(tmp_path):
    out = _run(tmp_path)
    assert out.returncode != 0 and "No study is active" in out.stderr


def test_outputs_and_study_files_resolve_into_the_study(monkeypatch, tmp_path):
    from heavy_machinery import OUTPUT_ROOT
    from heavy_machinery.mice import YlivertainenMICE
    from heavy_machinery.validation import YlivertainenValidation
    monkeypatch.chdir(tmp_path)
    assert OUTPUT_ROOT == STUDY_ROOT / "OUTPUT_THAT_WORKS"
    assert YlivertainenValidation().output_path == OUTPUT_ROOT / "cleaning" / "schema_validation.json"
    assert inspect.signature(YlivertainenMICE._load_imputed_frames).parameters["output_root"].default == OUTPUT_ROOT
