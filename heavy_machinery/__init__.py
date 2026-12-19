"""Heavy machinery — the shared research pipeline of Ylivertainen.

Each study lives in ``studies/<name>/`` with its own Marimo workspace, its own ``library_of_stones/``
(schema, derivations, models, settings) and its own ``OUTPUT_THAT_WORKS/``. The machinery imports
``library_of_stones`` by name, so whichever study's folder is on the path is the active study.

- Root modules — one stage class each: cleaning, missingness, validation, DDA, EDA, MICE, inference
  (with ModelComparison, ModelValidation, VariableSelection, ModelScale, DeLong), cut-points
- ``design/`` — appearance only: ``style.py`` plus one ``<section>/general.py`` per stage (rules in ``DESIGN.md``)
- ``scripts/run_mice.R`` — formal mixed-type MICE engine (R subprocess)
"""

import importlib.util
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
_stones = importlib.util.find_spec("library_of_stones")
if _stones is None:
    raise ImportError("No study is active: run from a study folder (studies/<name>/) so its library_of_stones is importable.")
# The active study: the folder that holds its library_of_stones. Its data and outputs live there.
STUDY_ROOT = Path(_stones.origin).resolve().parent.parent
# YLIVERTAINEN_OUTPUT_ROOT sends a run's outputs elsewhere (the fake-cohort runner); unset = the study's folder.
OUTPUT_ROOT = Path(os.environ.get("YLIVERTAINEN_OUTPUT_ROOT") or STUDY_ROOT / "OUTPUT_THAT_WORKS")
